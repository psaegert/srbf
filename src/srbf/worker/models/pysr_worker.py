"""The PySR worker: PySRRegressor at its upstream defaults over the operators of the families that cover the benchmarks.

Runs in whichever interpreter has ``pysr`` (and its Julia backend); imports pysr, its sympy and numpy only.

The operators: PySR takes any Julia function as an operator, so srbf gives it every operator of the covering
families (``srbf_worker_operators.py``, the one list, with the rule): ``+ - * / ^ rootn max min besselj bessely
besseli besselk`` and ``neg inv abs exp log sin cos tan asin acos atan sinh cosh tanh erf erfc harmonic``. ``rootn``
is defined below, ``harmonic`` and the Bessel functions (order first) in ``srbf_worker_operators.JULIA_MODULE``; the
others are Julia's or PySR's own. PySR searches in Float32; the Julia definitions compute in Float64 and round once.

``options`` (from the config's ``model_adapter`` block):

* ``niterations`` (int, 100): the search budget, the compute axis of the scaling sweeps.
* ``timeout_in_seconds`` (int, 86,400): PySR's own limit of time, 24 hours, so that no search is ended for being slow. PySR
  returns the best equations it has so far when it passes.
* ``maxsize``, ``parsimony`` (None = PySR's own defaults; see docs/fairness.md), ``model_selection`` ('best' = PySR's default).
* ``warmup`` (True): pay the one-off Julia compilation on a throwaway fit in ``setup``, before the
  clock, so the first timed fit starts warm. It is skipped when srbf's own warm-up problem follows
  (``runner.warmup: true``): that is a fit at the run's own options, which compiles the same code.
* ``threads`` (int or ``"all"``, ``"all"``): the threads Julia starts with, a resource, not a setting of the method.
  PySR searches its populations on Julia's threads (its default ``parallelism``, multithreading). ``"all"`` is every
  CPU this process may run on (its affinity mask, which a job's allocation or a ``taskset`` sets), so one config gives
  a whole machine its cores and a packed lane its own. The worker sets Julia's threads itself before PySR imports
  juliacall (PySR's own default, Julia's ``auto``, is left to Julia's reading of the machine), checks the count Julia
  started with, and records it in every row (``extra["julia_threads"]``).

The result carries PySR's own predictions (``y_pred``/``y_pred_val`` from ``predict``), which are the scored values, the best
equation as ``expression`` (in the variable names srbf handed over), PySR's hall of fame (its
Pareto front of loss against complexity, ``equations_``) as ``candidates``, which srbf judges and
stores, and the hall of fame with PySR's own measures under ``extra["equations"]``. Where ``predict`` raises, the
problem has failed, and ``extra["own_values_error"]`` names the cause, which PySR's own message in ``error`` does not.

``fit_time`` is PySR's ``fit``. That includes PySR writing its hall of fame inside the fit (``get_hof``: each
equation's string, its sympy form and a compiled function), which the worker cannot separate from the search without
changing PySR. The predictions the worker asks of PySR for srbf (``predict`` on the support and validation
points) and the copies of the equations' strings come after the clock.
"""
import os
import sys
import time
import traceback
import warnings

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # srbf_worker_operators.py
import srbf_worker_operators as operators  # noqa: E402


def _require_pysr():
    try:
        from pysr import PySRRegressor
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("pysr is required in the worker's environment: pip install pysr") from exc
    return PySRRegressor


# IEEE-754 rootn, matching simplipy.operators.rootn's table: odd integer index = signed root
# (total on R), even = principal (NaN on negatives), negative index = reciprocal (via the
# negative exponent), index 0 or non-integer = NaN.
# `abs(n) < 2^53`: every float beyond that is "an integer", and `Int(abs(n))` overflows Int64 for
# |n| >= 2^63 (InexactError) -- a GP mutation or a seed can put 1e33 into the index slot.
ROOTN_JULIA = (
    r"rootn(x::T, n::T) where {T} = (isfinite(n) && n == round(n) && n != 0 && abs(n) < 9.007199254740992e15) ? "
    r"((x >= 0) ? abs(x)^(one(T)/n) : (isodd(Int(abs(n))) ? -abs(x)^(one(T)/n) : T(NaN))) : T(NaN)"
)
# PySR's names of the operators, where they are not the engine's. Each is a Julia function's; start_julia defines rootn.
PYSR_NAMES = {"pow": "^"}
UNARY_OPERATORS = [PYSR_NAMES.get(name, name) for name in operators.UNARY_OPERATORS]
BINARY_OPERATORS = [PYSR_NAMES.get(name, name) for name in operators.BINARY_OPERATORS]
# The operators whose formula PySR's export hands to SymPy as a plain named function that calls the Julia one.
EXPORTED_AS_JULIA = ("max", "min", "erf", "erfc") + operators.JULIA_OPERATORS


def sympy_mappings():
    """What PySR's export writes for the operators in :data:`EXPORTED_AS_JULIA`: a function SymPy leaves as it is, which
    evaluates as the search did.

    PySR turns every equation of its hall of fame into SymPy inside its fit and predicts from that. SymPy's own
    functions of these names rewrite their arguments, and the formula then is another one than the search's: ``max`` and
    ``min`` raise when SymPy finds an argument complex (``max(rootn(-8.0, 3.0), x1)``, -2 in the search), which ends the
    fit; ``besselj(0.5, -x1)`` becomes a product of powers that is NaN at every x1 but 0."""
    from pysr.julia_import import jl
    from sympy.utilities.lambdify import implemented_function

    return {name: implemented_function(name, operators.julia_function(jl, name)) for name in EXPORTED_AS_JULIA}


def create_model(*, timeout_in_seconds, niterations, maxsize=None, model_selection="best", parsimony=None,
                 guesses=None):
    """A PySRRegressor over the operators of the covering families. maxsize/parsimony are forwarded only when
    set; None = PySR's own (version-dependent) defaults, never hardcoded here."""
    PySRRegressor = _require_pysr()
    optional = {}
    if maxsize is not None:
        optional["maxsize"] = int(maxsize)
    if parsimony is not None:
        optional["parsimony"] = float(parsimony)
    if guesses:
        # initial guesses (PySR >= 2.0): the flash-ansr -> PySR seeding bridge hands Julia-syntax infix
        # strings in the fit's variable names; PySR parses them into its initial populations
        optional["guesses"] = [str(g) for g in guesses]
    return PySRRegressor(
        temp_equation_file=True,
        delete_tempfiles=True,
        timeout_in_seconds=int(timeout_in_seconds),
        niterations=int(niterations),
        model_selection=model_selection,
        unary_operators=list(UNARY_OPERATORS),
        binary_operators=list(BINARY_OPERATORS),
        # principal branch on export, the convention for fractional powers
        extra_sympy_mappings={"rootn": lambda x, n: x ** (1 / n), **sympy_mappings()},
        **optional,
    )


def _model_kwargs(options):
    return dict(
        timeout_in_seconds=options.get("timeout_in_seconds", 86400),
        niterations=options.get("niterations", 100),
        maxsize=options.get("maxsize"),
        model_selection=options.get("model_selection", "best"),
        parsimony=options.get("parsimony"),
    )


def warmup_fit(options):
    """Pay SymbolicRegression.jl's compile cost OUTSIDE timing: a throwaway minimal fit. Returns None, or why it failed:
    the worker goes on without it, and srbf warns and records the reason."""
    kwargs = _model_kwargs(options)
    kwargs["niterations"] = 1
    model = create_model(**kwargs)
    x = np.linspace(-1.0, 1.0, 32).reshape(-1, 1)
    y = 2.0 * x[:, 0] + 1.0
    try:
        model.fit(x, y, variable_names=["x0"])
    except Exception as exc:  # noqa: BLE001 - never blocks evaluation
        return "%s: %s" % (type(exc).__name__, exc)
    return None


def resolve_threads(value):
    """The ``threads`` option as a count: an int >= 1, or ``"all"`` = the CPUs this process may run on."""
    if value == "all":
        try:
            return len(os.sched_getaffinity(0))
        except AttributeError:  # pragma: no cover - no affinity mask on this platform
            return os.cpu_count() or 1
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("threads must be an int >= 1 or 'all', got %r" % (value,))
    return value


def start_julia(threads):
    """Start Julia, through PySR's import of juliacall, with ``threads`` threads, and define the operators Julia lacks;
    return the count it started with."""
    if "juliacall" in sys.modules:
        raise RuntimeError("juliacall was imported before the PySR worker set Julia's threads")
    for key in ("PYTHON_JULIACALL_THREADS", "JULIA_NUM_THREADS"):
        preset = os.environ.get(key, "auto")
        if preset not in ("auto", str(int(threads))):
            raise ValueError("%s=%s in the worker's environment, but its threads option gives %d: set the threads "
                             "option, not the variable" % (key, preset, int(threads)))
    os.environ["PYTHON_JULIACALL_THREADS"] = str(int(threads))
    os.environ["JULIA_NUM_THREADS"] = str(int(threads))
    with warnings.catch_warnings():
        # PySR warns when the variable is not "auto"; the worker sets it on purpose
        warnings.filterwarnings("ignore", message="PYTHON_JULIACALL_THREADS environment variable")
        _require_pysr()
    from pysr.julia_import import jl

    started = int(jl.seval("Threads.nthreads()"))
    if started != int(threads):
        raise RuntimeError("Julia started with %d threads, not %d" % (started, int(threads)))
    # Once, here, and not in every fit, as PySR does with an operator given as a definition
    jl.seval(ROOTN_JULIA)
    jl.seval(operators.JULIA_MODULE)
    jl.seval("using .SrbfOperators")
    return started


def load(options):
    julia_threads = start_julia(resolve_threads(options.get("threads", "all")))
    return {"model": create_model(**_model_kwargs(options)), "julia_threads": julia_threads}


def setup(state, options, *, warmup):
    """Before the clock: the throwaway fit (``options.warmup``), unless srbf's warm-up problem follows (``warmup``)."""
    if bool(options.get("warmup", True)) and not warmup:
        state["throwaway_fit_error"] = warmup_fit(options)


def info(state):
    try:
        import pysr
        version = getattr(pysr, "__version__", "?")
    except Exception:  # noqa: BLE001
        version = "?"
    out = {"worker": "pysr", "pysr": version, "julia_threads": state.get("julia_threads")}
    if "throwaway_fit_error" in state:
        out["throwaway_fit_error"] = state["throwaway_fit_error"]
    return out


def fit(x, y, *, x_val, variables, meta, options, state):
    model = state["model"]
    # per-problem overrides ride in `meta` (a caller of the adapter may set them): seeds and the iteration
    # budget of THIS fit. A fresh regressor is built for them; the warm Julia session is shared.
    meta = meta or {}
    overrides = {k: meta[k] for k in ("guesses", "niterations", "timeout_in_seconds") if meta.get(k) is not None}
    if overrides:
        kwargs = _model_kwargs(options)
        kwargs.update(overrides)
        model = create_model(**kwargs)
    X = np.asarray(x, dtype=float)
    X_val = np.asarray(x_val, dtype=float).reshape(-1, X.shape[1]) if x_val else np.empty((0, X.shape[1]))
    target = np.asarray(y, dtype=float).ravel()
    started = time.perf_counter()
    model.fit(X, target, variable_names=list(variables))
    fit_time = time.perf_counter() - started   # PySR's fit; the predictions for srbf and copying its strings are not timed
    extra = {"julia_threads": state["julia_threads"]}
    try:
        y_pred = np.asarray(model.predict(X), dtype=float).ravel()
        y_pred_val = np.asarray(model.predict(X_val), dtype=float).ravel() if X_val.shape[0] else []
    except Exception as exc:  # noqa: BLE001 - these values are the scored ones: without them the problem has failed
        cause = exc.__cause__ or exc           # PySR wraps the error of its SymPy form in one that is always the same
        extra["own_values_error"] = "%s: %s" % (type(cause).__name__, cause)
        return {"error": traceback.format_exc(limit=12), "extra": extra}
    candidates = None
    try:
        hof = model.equations_
        candidates = [str(equation) for equation in hof["equation"]]
        extra["equations"] = hof[["complexity", "loss", "score", "equation"]].to_dict("records")
    except Exception:  # noqa: BLE001 - persistence is best-effort
        pass
    if overrides:
        extra["n_guesses"] = len(overrides.get("guesses") or [])
        extra["niterations_used"] = int(overrides.get("niterations", options.get("niterations", 100)))
    best = model.get_best()
    return {"expression": str(best["equation"]), "candidates": candidates, "y_pred": y_pred, "y_pred_val": y_pred_val,
            "fit_time": fit_time, "extra": extra}
