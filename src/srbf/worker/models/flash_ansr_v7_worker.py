"""Flash-ANSR v7.0 (the master's thesis model, Hugging Face psaegert/flash-ansr-v7.0) as a worker, run as published.

v7.0 is served by the flash-ansr commit its weights were uploaded with (6453f75, 2025-02-15; inference identical to the
thesis evaluation commit 166d028) and by the operators package of that repository (nsrops). This worker runs in an
environment of its own with that stack (Python 3.12.8, packages as of 2025-01-24). It never imports srbf; srbf judges
the answers with its own engine.

Options (the thesis's evaluation settings are the defaults):

* ``model_path``: the checkpoint directory (``nsr.yaml``, ``expression_space.yaml``, ``state_dict.pt``), e.g. the
  Hugging Face snapshot of ``psaegert/flash-ansr-v7.0``.
* ``beam_width`` (32): the budget, beams per problem.
* ``max_len`` (32), ``equivalence_pruning`` (on), ``n_restarts`` (8), ``refiner_method`` (``curve_fit_lm``),
  ``p0_noise`` (``uniform``), ``p0_noise_kwargs`` (``{low: -5, high: 5}``), ``numeric_head`` (off), ``parsimony``
  (0): the beam search, the constant fits and the ranking (FVU + parsimony * length). The class's own defaults
  differ from the thesis's; the thesis's are passed explicitly.
* ``device``: where the model runs.
* ``threads`` (int, or ``"all"``, the default): torch's threads, set before the first fit. ``"all"`` is the CPUs this
  worker may run on (its affinity mask, which a job's allocation or a lane's ``taskset`` sets), so the same config gives
  a fit every core of a machine of its own and a fit sharing a node its own CPUs. Every row records them
  (``extra.torch_threads``, and ``extra.omp_num_threads``, the environment's OpenMP and BLAS threads).
srbf passes no seed. The beam search is deterministic; the starting values of the constant fits come from numpy's
generator (``np.random.uniform``), which the process seeds from fresh entropy.

Inference is fp32, as in the thesis. Beam search is equivalence-pruned, passed explicitly (the thesis's "32
equivalence-pruned beams"). The decode cap ``max_len`` 32 is at least the longest training expression (21 tokens,
``skeleton_pool_train.yaml`` ``max_length``), as the decode-cap rule asks.

Points: the model reads its training points only (srbf's fitting points; validation points never reach it), the way
a user calls ``fit``, and all of them: v7 trained on 16 to 512 support points, its encoder has no input-length cap
(``nsr.yaml`` ``max_input_length: null``) and the class subsamples nothing, so a larger training set goes in whole.
That is the v23 policy (flash-ansr 0.4.5's ``fit`` also hands every row to the model).
``extra.n_points`` records how many it read.

Columns: the encoder takes 3 input columns. The class's own ``fit`` keeps the first 3 of a wider problem
(``_truncate_input``, with a warning): the method's rule, reported as ``extra.inputs_used`` (those first indices; srbf
records ``inputs_cut_by: method``). A narrower problem is zero-padded, and a variable the model writes beyond the
problem's columns gets a name no column has (``srbf_worker_helpers.variable_names``).

Identity with the class, measured 2026-12-07 on 200 problems from the four test sets the thesis code evaluates on (the
first 50 of each of Feynman, SOOSE-NC, Nguyen and ``pool_15``, each on its 512 fit points; every run seeded Python's,
numpy's and torch's generators once before loading, each in its own process; srbf's worker seeds nothing). Two runs
of the class itself (its own ``fit``, called as the thesis code calls it) agree on the answer, its score and the
number of kept beams
on 199 to 200 of 200, and on every candidate string on 171 to 173 of 200; the rest differ in constants the data do not
pin down (candidate skeletons agree on 187 to 191). The worker against the class: 197 to 199 of 200 on answers, 154 to
158 on candidates; the worker against itself (a second run; its counting wrappers on vs off): 199 and 165. The worker
equals the class within the run-to-run variation the class shows on its own. Answers changed between runs only on
three instances where two answers fit to machine precision: Feynman #5 (relative score gap 8.6e-7), Feynman #9
(1.3e-10) and Nguyen #12 (the same expression with other constants, 2.0e-10). The global random states (numpy, torch,
CUDA) on entry to and exit from the class's fit were equal in the worker and the class on all 200; the variation
stays with ``PYTHONHASHSEED`` fixed and with torch's deterministic kernels, so its source lies inside the class's fit
(not isolated further), and a seed leaves it in place: it is part of the method's. The board does not switch
to float32: handing the class float32 arrays agreed with it no better (158 of 200).

The answer is the class's own: its best-scored beam (``get_expression()``'s ``nth_best_beam=0``). ``candidates`` are
every beam it kept, in the class's order, each an infix string in the problem's column names with its best
constants at full precision. ``extra`` counts every beam: decoded (``n_beams``), dropped by the class before fitting
(``n_beams_invalid``: not a valid expression) or while fitting (``n_beams_not_converged``: its fit raised), and kept
(``n_candidates_fitted``). A kept beam whose fit failed (every restart of its constant fit ended with loss inf or NaN;
the class gives it score inf and ranks it last) has no constants and is sent as a missing candidate
(``n_candidates_fit_failed``), as is one that cannot be written (``n_candidates_unwritable``, each reason with its
count in ``candidates_unwritable_reasons``); srbf counts both among the dropped candidates. An answer the worker
cannot write is the row's error, srbf's and not the method's (the worker raises ``Unwritable``, which the
runner records in ``error_class: infra``): the model answered, srbf could not write it down. When every kept beam failed, the class's answer is one of them and its ``predict`` raises; the
worker reports that as the row's error, as a user gets it. v7's operators are written with the semantics they have in
v7 (nsrops, numpy): ``pow1_2``..``pow1_5`` as ``x**(1/2)``..``x**(1/5)``, real powers that are NaN for x < 0 (never
a real root such as rootn: srbf scores what the user's v7 expression computes); ``inv`` as ``1/x``; ``neg`` as
``-x``; ``pow2``..``pow5`` as ``x**2``..``x**5``. ``fit_time`` is measured with ``time.perf_counter`` around the
class's ``fit``; loading the model is ``load``'s work, before the clock.

``predict`` is the class's ``predict`` with the beam's rank (``nth_best_beam``): srbf scores what it gives. It evaluates a
beam in double precision on the columns the model reads, padded with zeros to the model's width as in the fit, so a variable
the model writes beyond the problem's columns counts as 0. A candidate's ``form`` holds the tokens and the constants its
refiner predicts with, from which :func:`stored` makes that refiner again, so a run may leave its candidates to
``srbf rejudge``.
"""
import hashlib
import os
import time

THESIS = {"beam_width": 32, "max_len": 32, "equivalence_pruning": True, "n_restarts": 8,
          "refiner_method": "curve_fit_lm", "p0_noise": "uniform", "p0_noise_kwargs": {"low": -5.0, "high": 5.0},
          "numeric_head": False, "parsimony": 0.0}

BINARY = {"+", "-", "*", "/"}
UNARY = {
    "neg": "(-{0})", "abs": "abs({0})", "inv": "(1/{0})",
    "pow2": "({0})**2", "pow3": "({0})**3", "pow4": "({0})**4", "pow5": "({0})**5",
    "pow1_2": "({0})**(1/2)", "pow1_3": "({0})**(1/3)", "pow1_4": "({0})**(1/4)", "pow1_5": "({0})**(1/5)",
    "sin": "sin({0})", "cos": "cos({0})", "tan": "tan({0})",
    "asin": "asin({0})", "acos": "acos({0})", "atan": "atan({0})",
    "exp": "exp({0})", "log": "log({0})",
}


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infix(prefix, names):
    """v7's prefix (``x1..x3``, its 23 operators, numbers in place of ``<num>``) as infix in the problem's column
    names, every operation parenthesized. An unknown token raises ValueError."""
    tokens = [str(t) for t in prefix]

    def walk(i):
        if i >= len(tokens):
            raise ValueError("prefix ends early: %r" % (tokens,))
        t = tokens[i]
        if t in BINARY:
            a, i = walk(i + 1)
            b, i = walk(i)
            return "(%s %s %s)" % (a, t, b), i
        if t in UNARY:
            a, i = walk(i + 1)
            return UNARY[t].format(a), i
        if t in names:
            return names[t], i + 1
        try:
            return "(%r)" % float(t), i + 1
        except ValueError:
            raise ValueError("token %r is not one of v7's operators, variables or numbers" % (t,)) from None

    out, end = walk(0)
    if end != len(tokens):
        raise ValueError("prefix has %d tokens after its expression: %r" % (len(tokens) - end, tokens))
    return out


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


def load(options):
    """Load the checkpoint with the thesis's settings and move it to its device: before the clock."""
    import torch
    from flash_ansr import FlashANSR

    torch.set_num_threads(resolve_threads(options.get("threads", "all")))

    model_path = os.path.expanduser(str(options["model_path"]))
    device = str(options.get("device", "cpu"))
    settings = dict(THESIS)
    settings.update({k: options[k] for k in THESIS if k in options})
    settings["beam_width"] = int(settings["beam_width"])
    model = FlashANSR.load(model_path, beam_width=settings["beam_width"], n_restarts=int(settings["n_restarts"]),
                           max_len=int(settings["max_len"]), equivalence_pruning=bool(settings["equivalence_pruning"]),
                           refiner_method=str(settings["refiner_method"]), p0_noise=settings["p0_noise"],
                           p0_noise_kwargs=dict(settings["p0_noise_kwargs"]),
                           numeric_head=bool(settings["numeric_head"]), parsimony=float(settings["parsimony"]))
    model.to(device)
    weights = os.path.join(model_path, "state_dict.pt")
    counts = {"beams": 0, "invalid": 0}
    transformer, space = model.flash_ansr_transformer, model.expression_space
    beam_search, is_valid = transformer.beam_search, space.is_valid

    # Counting what the class drops without changing what it does: the instance's own beam search and validity
    # check, wrapped (production code untouched).
    def counted_beam_search(*args, **kwargs):
        beams, log_probs = beam_search(*args, **kwargs)
        counts["beams"] += len(beams)
        return beams, log_probs

    def counted_is_valid(*args, **kwargs):
        ok = is_valid(*args, **kwargs)
        counts["invalid"] += not ok
        return ok

    transformer.beam_search, space.is_valid = counted_beam_search, counted_is_valid
    return {"model": model, "device": device, "settings": settings, "model_path": model_path,
            "model_sha256": _sha256(weights) if os.path.isfile(weights) else None, "counts": counts}


def code_sha256(package_dir):
    """The model code's identity: SHA-256 over every .py file of the package (relative path and bytes, sorted). The
    thesis stack runs flash-ansr from an exported commit on PYTHONPATH, which has no version to report."""
    digest = hashlib.sha256()
    for root, dirs, files in os.walk(package_dir):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(f for f in files if f.endswith(".py")):
            path = os.path.join(root, name)
            digest.update(os.path.relpath(path, package_dir).encode() + b"\0")
            with open(path, "rb") as fh:
                digest.update(fh.read() + b"\0")
    return digest.hexdigest()


def _form(refiner):
    """What a beam's refiner predicts with: its tokens and, behind a bar, its best constants at full precision."""
    return " ".join([*map(str, refiner.input_expression), "|",
                     *(repr(float(v)) for v in refiner._all_constants_values[0][0])])


def stored(options):
    """The prediction with a stored candidate: the package's own refiner, given the candidate's tokens and constants through
    the steps with which its ``fit`` turns tokens into a function (this version has no call of its own for that), with the
    checkpoint's expression space and width (its ``nsr.yaml``). The weights are not read."""
    import numpy as np
    import yaml
    from flash_ansr.expressions.expression_space import ExpressionSpace
    from flash_ansr.refine import Refiner, codify, num_to_constants

    model_path = os.path.expanduser(str(options["model_path"]))
    with open(os.path.join(model_path, "nsr.yaml"), encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    space = str(config["expression_space"])
    space = ExpressionSpace.from_config(os.path.join(model_path, space) if space.startswith(".") else space)
    width = int(config["encoder_max_n_variables"]) - 1

    def of_form(form):
        tokens = form.split()
        bar = tokens.index("|")
        constants = np.array([float(v) for v in tokens[bar + 1:]])
        refiner = Refiner(expression_space=space)
        refiner.input_expression = tokens[:bar]
        refiner.prefix_expression_with_constants, refiner.constants_symbols = num_to_constants(refiner.input_expression)
        refiner.code_string = space.prefix_to_infix(refiner.prefix_expression_with_constants, realization=True)
        refiner.expression_code = codify(code_string=refiner.code_string,
                                         variables=space.variables + refiner.constants_symbols)
        refiner.expression_lambda = space.code_to_lambda(refiner.expression_code)
        refiner._all_constants_values, refiner.constants_values = [(constants, None, 0.0)], constants

        def predict(rows):
            x = np.asarray(rows, dtype=float)[:, :width]
            return refiner.predict(np.pad(x, ((0, 0), (0, width - x.shape[1])), mode="constant", constant_values=0))

        return predict

    return of_form


def info(state):
    import importlib.metadata as md
    import sys

    import flash_ansr
    import torch

    model = state["model"]
    package = os.path.dirname(os.path.abspath(flash_ansr.__file__))
    return {
        "flash_ansr_path": package,
        "flash_ansr_code_sha256": code_sha256(package),
        "worker_sha256": _sha256(os.path.abspath(__file__)),   # this file: the gate checks the exact worker runs
        "nsrops": md.version("nsrops"),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "device": state["device"],
        "model_path": state["model_path"],
        "model_sha256": state["model_sha256"],
        "n_variables": int(model.flash_ansr_transformer.encoder_max_n_variables) - 1,
        "settings": state["settings"],
        "inference_precision": "fp32",
        "ranking": {"score": "the class's own: FVU on the fitting points + parsimony x length, best first",
                    "parsimony": float(state["settings"]["parsimony"])},
    }


def _candidate(refiner, meta, names):
    """A fitted beam as infix with its best constants at full precision; None when its fit failed."""
    if not refiner._all_constants_values:
        return None, None
    values = [float(v) for v in refiner._all_constants_values[0][0]]
    tokens, k = [], 0
    for token in meta["expression"]:
        if str(token) == "<num>":
            if k >= len(values):
                return None, None
            tokens.append(repr(values[k]))
            k += 1
        else:
            tokens.append(str(token))
    if k != len(values):
        return None, None
    return infix(tokens, names), values


def fit(x, y, *, x_val, variables, meta, options, state):
    import numpy as np
    import torch
    from flash_ansr.refine import ConvergenceError
    from srbf_worker_helpers import on_arrays, variable_names

    model, counts = state["model"], state["counts"]
    X = np.asarray(x, dtype=float)
    Y = np.asarray(y, dtype=float).reshape(-1)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n_model = int(model.flash_ansr_transformer.encoder_max_n_variables) - 1
    used = {"inputs_used": list(range(min(int(X.shape[1]), n_model))),   # the class keeps the first columns
            "n_points": int(X.shape[0]),   # every training point goes in (v7 trained on 16-512)
            "torch_threads": torch.get_num_threads(), "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}
    names = variable_names(variables, n_model)
    counts["beams"] = counts["invalid"] = 0
    started = time.perf_counter()
    try:
        model.fit(X, Y)   # the class's defaults, as a user calls it: it reads both as float32 tensors
    except ConvergenceError as exc:
        # the class keeps no beam (every valid beam raised in its constant fit): the counts are complete
        return {"error": "%s: %s" % (type(exc).__name__, exc), "fit_time": time.perf_counter() - started,
                "extra": {**used, "n_beams": counts["beams"], "n_beams_invalid": counts["invalid"],
                          "n_beams_not_converged": counts["beams"] - counts["invalid"], "n_candidates_fitted": 0,
                          "n_candidates_fit_failed": 0, "n_candidates_unwritable": 0,
                          "candidates_unwritable_reasons": {},
                          "inference_precision": "fp32"}}
    except (OverflowError, TypeError, ValueError) as exc:
        # raised part way: the counts would be partial, so none is reported
        return {"error": "%s: %s" % (type(exc).__name__, exc), "fit_time": time.perf_counter() - started,
                "extra": {**used, "inference_precision": "fp32"}}
    fit_time = time.perf_counter() - started

    results = list(model._results)
    candidates, forms, best_constants, unwritable, fit_failed = [], [], None, 0, 0
    reasons, best_unwritable = {}, None
    for rank, (refiner, beam) in enumerate(results):
        if refiner.constants_values is None:
            # the class keeps a beam whose constant fit failed, with score inf (last): it has no constants to write
            text, constants = None, None
            fit_failed += 1
        else:
            try:
                text, constants = _candidate(refiner, beam, names)
                reason = "its fitted constants do not fill its placeholders"
            except ValueError as exc:
                # the beam holds a token the worker cannot write: the worker's failure, not the model's
                text, constants, reason = None, None, str(exc)
                if rank == 0:
                    best_unwritable = reason
            if text is None:
                unwritable += 1
                reasons[reason] = reasons.get(reason, 0) + 1
        candidates.append(text)
        forms.append(None if text is None else _form(refiner))
        if rank == 0:
            best_constants = constants

    def number(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    extra = {
        **used,
        "n_beams": counts["beams"],
        "n_beams_invalid": counts["invalid"],
        "n_beams_not_converged": counts["beams"] - counts["invalid"] - len(results),
        "n_candidates_fitted": len(results),
        "n_candidates_fit_failed": fit_failed,
        "n_candidates_unwritable": unwritable,
        "candidates_unwritable_reasons": reasons,
        "predicted_score": number(results[0][1].get("score")) if results else None,
        "predicted_log_prob": number(results[0][1].get("log_prob")) if results else None,
        "predicted_prefix_v7": [str(t) for t in results[0][1]["expression"]] if results else None,
        "inference_precision": "fp32",
    }
    if results and results[0][0].constants_values is None:
        return {"error": "the class's answer has no fitted constants: every restart of its constant fit ended with "
                         "loss inf or NaN (its predict raises): %r" % (extra["predicted_prefix_v7"],),
                "fit_time": fit_time, "extra": extra}
    if best_unwritable is not None:
        # the model holds an answer that srbf cannot write down: srbf's failure, never the method's
        from srbf_worker_helpers import Unwritable

        raise Unwritable("the best candidate cannot be written as infix (%s): %r"
                         % (best_unwritable, extra["predicted_prefix_v7"]), fit_time=fit_time, extra=extra)
    if not results or candidates[0] is None:
        return {"error": "the class's answer could not be written: %r" % (extra["predicted_prefix_v7"],),
                "fit_time": fit_time, "extra": extra}
    return {"expression": candidates[0], "candidates": candidates, "candidate_extras": {"form": forms},
            "constants": best_constants,
            "fit_time": fit_time, "extra": extra,
            "predict": on_arrays(lambda rank, points: model.predict(points, nth_best_beam=rank or 0),
                                 lambda rows: np.asarray(rows, dtype=float).reshape(-1, X.shape[1]))}
