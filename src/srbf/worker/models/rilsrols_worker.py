"""The RILS-ROLS worker: rils-rols 1.6.7 in its first author's benchmark configuration.

Runs in the environment ``scripts/envs/build_rilsrols_env.sh`` builds: RILS-ROLS (Kartelj and Djukanovic, Journal of
Big Data 10:71, 2023; github.com/kartelj/rils-rols, MIT), iterated local search over expression trees with the
linear coefficients fitted by ordinary least squares, release 1.6.7 (the one its authors submitted to SRBench),
Python 3.12. Imports ``rils_rols``, sympy and numpy only.

The configuration is the one RILS-ROLS's first author committed for running it as a benchmark baseline (his
SRBench submission, cavalab/srbench srbench_2025 commit bf17345, experiment/methods/rils-rols/regressor.py):
``max_complexity=50, sample_size=0`` (the sample size chosen by the method; on up to 10,000 points it takes them
all), the size penalty at its default 0.001, without the hyperparameter grid that the benchmark's maintainers
later searched around it. His ``verbose=True`` only prints progress and is off. srbf sets only what it sets for every
method: the budget, a count of fitness evaluations; the wall-clock limit is his paper's hour, a guard that only a few
fits at the ladder's largest budgets reach. srbf passes no seed, so every fit runs on the package's default,
``random_state=0``. RILS-ROLS's operators are fixed in its C++ core and cannot be set: ``+ - * /``, ``sin cos exp`` and
the natural ``log``, ``sqrt`` and the square, all among the benchmark's operators. See docs/models.md.

``options`` (from the config's ``model_adapter`` block):

* ``max_fit_calls`` (int, 1,000,000, the author's value): the budget, the compute axis of the scaling sweeps.
  RILS-ROLS counts one call per fitness evaluation of a whole expression, those of its local search included, and
  stops at the first check after the budget is spent (a call or two over it). Its only other stopping rule is the
  wall-clock limit: a fit goes on until one of the two is reached, also after it has fit the data exactly.
* ``threads`` (int or ``"all"``, 1): accepted so that every method's benchmark config can give it the whole machine
  (``threads: all``, owner 2026-09-30); RILS-ROLS has no parallelism (its C++ core runs on one thread, without
  OpenMP), so a fit runs on one thread whatever it says, and ``extra["threads"]`` records 1. The worker caps no
  library's thread pool.
* ``config`` (dict, none): settings that replace the author configuration's. For side experiments only; a config
  that sets it is ``harness_tuned``, and published results never set it.

One patch, applied when the environment is built (``scripts/envs/patch_rilsrols.py``): RILS-ROLS prints the
constants of its model with six decimals (``std::to_string``), so that 6.674e-11 reads as 0. The patch prints the
final model's constants with every digit (``%.17g``), keeping the method's rule that writes a constant within 1e-12
of a nonzero integer as that integer. The search itself keys candidates by the same printed strings, so the patch
changes only the string of the final model, not what the search compares.

The answer is the method's own: the expression its search ends with, as its ``model_string()`` returns it (the
printed model after sympy's ``simplify`` with ratio 1, which the method gives two seconds and otherwise skips; a
fit whose ``fit_time`` exceeds the search's ``total_time`` by two seconds took that path), written in the
benchmark's syntax with every constant at full precision (``repr`` of the double) and in the variable names srbf
handed over. When that simplified form holds a function the benchmark's operators cannot state, the unsimplified
form (what the method returns when it skips simplification) is written instead (``answer_form``). RILS-ROLS
evaluates without protected operators, so the string computes what the method computed; ``extra`` records the
largest deviation of the string from the method's own predictions on the support points (``string_deviation``),
the fitness evaluations used, the method's own model string, and whether the time guard stopped the run.

``predict`` is the fitted regressor's own, which evaluates the model before the simplification: srbf scores what it gives.
The child stays after it has sent the answer and predicts there, once srbf has it. Its values on the support points also
come with the answer, for ``string_deviation``.

RILS-ROLS gives sympy two seconds to simplify its model and then takes the unsimplified form. The limit cannot interrupt a
computation inside sympy that never returns to Python in between, such as testing a very large number for being prime. A
few formulas lead there, and the fit then goes on for minutes to hours after the search has ended, or to srbf's limit. A
fit without an answer by then counts as failed. The digits of the constants can be the reason: the patch prints them all,
and with the six decimals RILS-ROLS prints by itself sympy can finish the same model within a minute.

Every fit runs in a child process forked for it: the method's two-second timeout for sympy leaves the thread that
simplifies running when it passes, the C++ core exits the process on some errors, and its caches grow with the
search, all of which stay in the child. The child dies with its parent. The returned ``fit_time`` is the method's
fit (search and simplification), measured in the child.

RILS-ROLS ends with one model and returns it alone, without ``candidates``: in srbf's candidate store the answer is
the problem's only candidate.
"""
import ctypes
import multiprocessing
import os
import signal
import sys
import time
import traceback

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # srbf_worker_helpers.py
from srbf_worker_helpers import PredictorDied, on_arrays  # noqa: E402

VERSION = "1.6.7"

# The wall-clock limit, in seconds: the hour of the author's paper (SRBench 2.0 ran the same). A guard: only a
# few fits at the ladder's largest budgets reach it (``hit_time_guard``).
TIME_GUARD = 3600
#: The most input columns RILS-ROLS reads (``max_feat = 200``, ``rils_rols_cpp.cpp:92``): with more, it gives each column
#: an R^2 with the column as the truth and the target, unfitted, as its prediction, and keeps the 200 with the highest
#: (``rils_rols_cpp.cpp:757-768``). The row records that it read 200 (``n_inputs_used``) but not which, since the method
#: does not report its choice.
MAX_INPUTS = 200

# The first author's benchmark configuration (SRBench submission, cavalab/srbench bf17345) on top of the
# package's defaults, written out in full so that no default can change the method silently. The budget and the time
# guard are set per fit; random_state stays at the package's default (0).
AUTHOR_CONFIG = {"max_complexity": 50, "sample_size": 0, "complexity_penalty": 0.001, "verbose": False}
SET_PER_FIT = ("max_fit_calls", "max_time")

# Seconds after which the worker stops a fit's child, whatever it does: srbf's own limit, so that no fit is ended for being
# slow. The method's guard ends the search; writing the model down comes after it (see the docstring).
PROCESS_LIMIT = 88200

# The functions a sympy expression may hold for the benchmark to read it (docs/adapters.md): RILS-ROLS's own are
# exp, log, sin and cos (sqrt and the square are powers); simplification can rewrite them into the others.
STATED_FUNCTIONS = {"exp", "log", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh",
                    "acosh", "atanh", "Abs"}

# The check fit of ``load``: a constant that six decimals print as 0.
_CHECK_CONSTANT = 6.674e-11


def _require_rilsrols():
    try:
        from rils_rols.rils_rols import RILSROLSRegressor
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("rils_rols is required in the worker's environment: build it with "
                          "scripts/envs/build_rilsrols_env.sh") from exc
    return RILSROLSRegressor


def build_params(max_fit_calls, config=None):
    config = dict(config or {})
    unknown = sorted(set(config) - set(AUTHOR_CONFIG))
    fixed = sorted(set(config) & set(SET_PER_FIT))
    if unknown or fixed:
        raise ValueError("config may replace %s; not %s" % (", ".join(sorted(AUTHOR_CONFIG)), ", ".join(unknown + fixed)))
    if not 0 < int(max_fit_calls) < 2 ** 31:
        raise ValueError("max_fit_calls must be in [1, 2**31), got %r" % max_fit_calls)
    return {**AUTHOR_CONFIG, **config, "max_fit_calls": int(max_fit_calls), "max_time": TIME_GUARD}


# -- the answer in the benchmark's syntax -------------------------------------------------------------------------

def benchmark_string(expression, names):
    """A sympy expression of RILS-ROLS's model (variables ``x0, x1, ...``) in the benchmark's syntax: variables
    renamed to ``names``, every Float written as ``repr`` of its double. Raises ValueError for what the benchmark's
    operators cannot state."""
    import sympy
    from sympy.printing.str import StrPrinter

    class _Printer(StrPrinter):
        def _print_Float(self, expr):
            return repr(float(expr))

    symbols = {sympy.Symbol("x%d" % i): sympy.Symbol(name) for i, name in enumerate(names)}
    stray = sorted(str(s) for s in expression.free_symbols if s not in symbols)
    if stray:
        raise ValueError("RILS-ROLS's model uses %s, but the problem has %d variables" % (", ".join(stray), len(names)))
    unstated = sorted({type(f).__name__ for f in expression.atoms(sympy.Function)} - STATED_FUNCTIONS)
    if unstated:
        raise ValueError("the benchmark's operators cannot state %s" % ", ".join(unstated))
    if expression.has(sympy.I, sympy.oo, -sympy.oo, sympy.zoo, sympy.nan):
        raise ValueError("RILS-ROLS's model is not a finite real expression: %s" % expression)
    for number in expression.atoms(sympy.Float):
        if not np.isfinite(float(number)):
            raise ValueError("RILS-ROLS's model holds a non-finite constant %s" % number)
    return _Printer().doprint(expression.xreplace(symbols))


_NAMESPACE = {"sqrt": np.sqrt, "exp": np.exp, "log": np.log, "sin": np.sin, "cos": np.cos, "tan": np.tan,
              "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "sinh": np.sinh, "cosh": np.cosh,
              "tanh": np.tanh, "asinh": np.arcsinh, "acosh": np.arccosh, "atanh": np.arctanh, "Abs": np.abs,
              "E": np.e, "pi": np.pi}


def string_deviation(expression, names, X, reference):
    """The largest deviation of the written expression from RILS-ROLS's own values on X, relative to the largest of
    those values (laws of the catalogs reach 1e-30), or None when it cannot be evaluated here (a variable name that is
    no Python identifier)."""
    try:
        namespace = dict(_NAMESPACE)
        namespace.update({name: X[:, i] for i, name in enumerate(names)})
        with np.errstate(all="ignore"):
            values = np.broadcast_to(np.asarray(eval(expression, {"__builtins__": {}}, namespace), dtype=np.float64),
                                     (X.shape[0],))
        reference = np.asarray(reference, dtype=np.float64).ravel()
        both = np.isfinite(values) & np.isfinite(reference)
        if not np.array_equal(both, np.isfinite(reference)) or not both.any():
            return None if not both.any() else float("inf")
        scale = float(np.max(np.abs(reference[both]))) or 1.0
        return float(np.max(np.abs(values[both] - reference[both])) / scale)
    except Exception:  # noqa: BLE001 - a diagnostic, never a failure
        return None


def answer(model, names):
    """The expression srbf judges from a fitted ``RILSROLSRegressor``, as ``(string, form)``: its simplified model
    (``model_string()``) or, when that cannot be stated, the model as printed (``model``)."""
    import sympy

    try:
        return benchmark_string(model.model_string(), names), "simplified"
    except ValueError as simplified_error:
        try:
            return benchmark_string(sympy.sympify(model.model), names), "unsimplified"
        except ValueError:
            raise simplified_error from None


# -- one fit, in a child process ---------------------------------------------------------------------------------

def _die_with_parent(parent):
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(1, signal.SIGKILL)            # PR_SET_PDEATHSIG
    except Exception:  # noqa: BLE001 - best effort off Linux
        pass
    if os.getppid() != parent:
        os._exit(1)


def _fit_in_child(connection, parent, X, Y, names, params):
    try:
        _die_with_parent(parent)
        RILSROLSRegressor = _require_rilsrols()
        model = RILSROLSRegressor(**params)
        started = time.perf_counter()
        model.fit(X, Y)
        seconds = time.perf_counter() - started
        report = {"seconds": seconds, "model": str(model.model), "fit_calls": int(model.fit_calls),
                  "total_time": float(model.total_time), "best_time": float(model.best_time),
                  "predict": np.asarray(model.predict(X), dtype=np.float64).ravel()}
        try:
            report["expression"], report["answer_form"] = answer(model, names)
        except ValueError as exc:
            report["error"] = str(exc)
        connection.send(report)
        while "error" not in report:                 # until the parent ends this process
            points = connection.recv()
            try:
                after = {"predict": np.asarray(model.predict(points), dtype=np.float64).ravel()}
            except Exception as exc:  # noqa: BLE001 - the parent raises it again
                after = {"error": "%s: %s" % (type(exc).__name__, exc)}
            connection.send(after)
    except BaseException:  # noqa: BLE001 - the parent reports it as this problem's error
        connection.send({"error": traceback.format_exc(limit=12)})
    finally:
        connection.close()


def run_method(X, Y, names, params, wait):
    """RILS-ROLS's fit in a child process forked for it. First the child's report, or an ``error`` entry; then, for points
    handed to ``send``, what ``predict`` gives on them, or RuntimeError where it gives nothing. The child ends with this
    generator."""
    context = multiprocessing.get_context("fork")
    receiver, sender = context.Pipe()
    child = context.Process(target=_fit_in_child, args=(sender, os.getpid(), X, Y, list(names), params), daemon=True)
    child.start()
    sender.close()
    try:
        if not receiver.poll(wait):
            report = {"error": "RILS-ROLS did not return within %d s" % wait}
        else:
            try:
                report = receiver.recv()
            except EOFError:
                child.join(5)
                report = {"error": "RILS-ROLS's process ended without a result (exit code %s)" % child.exitcode,
                          "exit_code": child.exitcode}
        points = yield report
        while True:
            try:
                receiver.send(points)
                after = receiver.recv()
            except (EOFError, OSError):
                child.join(5)
                raise PredictorDied("RILS-ROLS", child.exitcode) from None
            if "error" in after:
                raise RuntimeError("RILS-ROLS's predict raised " + after["error"])
            points = yield after["predict"]
    finally:
        if child.is_alive():
            child.kill()
        child.join(5)
        receiver.close()


def check_full_precision():
    """Fit ``y = 6.674e-11 * x`` and require the constant back in full: the environment carries the patch."""
    X = np.linspace(1.0, 2.0, 32).reshape(-1, 1)
    report = next(run_method(X, _CHECK_CONSTANT * X[:, 0], ["v1"], build_params(200), wait=120))
    if "error" in report:
        raise RuntimeError("the check fit failed: %s" % report["error"])
    import sympy

    constants = [float(c) for c in sympy.sympify(report["model"]).atoms(sympy.Float)]
    if not any(abs(c / _CHECK_CONSTANT - 1) < 1e-9 for c in constants):
        raise RuntimeError("rils-rols prints its constants rounded (%r): build the environment with "
                           "scripts/envs/build_rilsrols_env.sh, which applies the full-precision patch" % report["model"])


def resolve_threads(value):
    """The ``threads`` option as a count: an int >= 1, or ``"all"`` = the CPUs this process may run on."""
    if value == "all":
        try:
            return len(os.sched_getaffinity(0))
        except AttributeError:   # no affinity call on this platform
            return os.cpu_count() or 1
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("threads must be an int >= 1 or 'all', got %r" % (value,))
    return value


def load(options):
    resolve_threads(options.get("threads", 1))      # validated; RILS-ROLS has no parallelism to give it to
    state = {"max_fit_calls": int(options.get("max_fit_calls", 1_000_000)),
             "config": dict(options.get("config") or {})}
    build_params(state["max_fit_calls"], state["config"])      # a bad option fails at start, not per problem
    _require_rilsrols()   # imported once here, so every fit's child inherits it
    import sympy  # noqa: F401 - likewise
    check_full_precision()
    return state


def info(state):
    try:
        from importlib.metadata import version as _version
        version = _version("rils-rols")
        sympy_version = _version("sympy")
    except Exception:  # noqa: BLE001
        version = sympy_version = "?"
    return {"worker": "rilsrols", "rils-rols": version, "sympy": sympy_version, "full_precision_patch": True}


def fit(x, y, *, x_val, variables, meta, options, state):
    def points(rows):
        return np.ascontiguousarray(np.asarray(rows, dtype=np.float64))

    X = points(x)
    Y = np.ascontiguousarray(np.asarray(y, dtype=np.float64).ravel())
    names = list(variables)
    params = build_params(state["max_fit_calls"], state.get("config"))
    extra = {"max_fit_calls": state["max_fit_calls"], "threads": 1}
    if X.ndim == 2 and X.shape[1] > MAX_INPUTS:
        extra["n_inputs_used"] = MAX_INPUTS          # its own choice of columns, not named
    run = run_method(X, Y, names, params, wait=max(PROCESS_LIMIT, params["max_time"]))
    report = next(run)
    for key in ("model", "fit_calls", "total_time", "best_time", "answer_form"):
        if key in report:
            extra["model_string" if key == "model" else key] = report[key]
    if "fit_calls" in report:
        extra["hit_time_guard"] = bool(report["fit_calls"] < params["max_fit_calls"])
    if "error" in report:
        return {"error": report["error"], "exit_code": report.get("exit_code"), "extra": extra}
    extra["string_deviation"] = string_deviation(report["expression"], names, X, report["predict"])
    return {"expression": report["expression"], "fit_time": report["seconds"], "extra": extra,
            "predict": on_arrays(lambda _, given: run.send(given), points)}
