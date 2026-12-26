"""Flash-ANSR v23 (the ICML 2026 paper's models) as a worker, run exactly as published.

A v23 checkpoint is served only by the flash-ansr line it was released with: flash-ansr 0.13 and later refuse
pre-v24 checkpoints, and SimpliPy 0.12 and later refuse its engine (``dev_7-3``, the retired hyper-operator
vocabulary). This worker runs in an environment of its own with the paper's stack: flash-ansr 0.4.5, SimpliPy
0.2.12, the checkpoint's own ``dev_7-3``. It never imports srbf; srbf judges the answers with its own engine.

Options (the paper's settings are the defaults):

* ``model_path``: the checkpoint directory (``model.yaml``, ``tokenizer.yaml``, ``state_dict.pt``), e.g. the
  Hugging Face snapshot of ``psaegert/flash-ansr-v23.0-120M``.
* ``choices``: the draw budget (softmax samples per problem).
* ``generation``: overrides of the other softmax-sampling settings (paper: ``top_k`` 0, ``top_p`` 1, ``max_len``
  64, ``batch_size`` 128, ``temperature`` 1, ``valid_only``, ``simplify`` and ``unique`` on).
* ``n_restarts`` (8), ``refiner_method`` (``curve_fit_lm``), ``refiner_p0_noise`` (``normal``),
  ``refiner_p0_noise_kwargs`` (``{loc: 0, scale: 5}``), ``parsimony`` (0.05): the refiner and the ranking
  (``log10 FVU + parsimony * length``).
* ``device``: where the model runs.
* ``refiner_workers`` (int, or ``"all"``, the default): processes for the constant fits. ``"all"`` is the CPUs this
  worker may run on (its affinity mask, which a job's allocation or a lane's ``taskset`` sets): on a machine of its own
  that is every core, the paper's default, and a fit sharing a node with others takes only its own CPUs. srbf's configs
  give each refiner process one thread (``OMP_NUM_THREADS`` 1 in the adapter's ``env``). Every row records the count
  (``extra.refiner_workers``) and the threads (``extra.omp_num_threads``, ``extra.torch_threads``).
srbf passes no seed. The draws come from torch's generator, which the process seeds from fresh entropy, and with more
than one refiner process flash-ansr 0.4.5 seeds each fit's process from fresh entropy (``np.random.SeedSequence()``)
and collects the fits in the order they finish, as the paper ran it.

Inference is fp32 (flash-ansr 0.4.5 has no other mode). The model reads the first ``n_variables`` input columns
its encoder was trained on and drops the rest (``extra.n_inputs_used``); it sees a problem with fewer columns
zero-padded, so a variable it writes beyond the problem's columns is written as 0.

The answer is the model's best candidate; ``candidates`` are every candidate it fitted, best first. Each is an
infix string in the problem's column names with its fitted constants at full precision. The checkpoint writes
v23's operators (``pow2``, ``pow1_3``, ``mult4``, ``div2``, ...); they are respelled into the current vocabulary
(``x**2``, ``rootn(x, 3)``, ``4*x``, ``x/2``) by ``srbf_worker_helpers``, which computes the same values (odd
roots of negative numbers are real in both). ``fit_time`` is measured with ``time.perf_counter`` around the model's fit;
loading the model is ``load``'s work, before the clock.

srbf evaluates the string and scores it. ``own_values`` and ``own_values_val`` call the fitted model's ``predict``, which
evaluates the best candidate in double precision on the columns the model reads: srbf records the error of what it gives.
"""
import hashlib
import os
import time

PAPER_GENERATION = {"top_k": 0, "top_p": 1.0, "max_len": 64, "batch_size": 128, "temperature": 1.0,
                    "valid_only": True, "simplify": True, "unique": True}
PAPER_REFINER = {"n_restarts": 8, "refiner_method": "curve_fit_lm", "refiner_p0_noise": "normal",
                 "refiner_p0_noise_kwargs": {"loc": 0.0, "scale": 5.0}, "parsimony": 0.05}


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_threads(value):
    """A thread or process count: an int >= 1, or ``"all"`` = the CPUs this process may run on."""
    if value == "all":
        try:
            return len(os.sched_getaffinity(0))
        except AttributeError:  # pragma: no cover - no affinity mask on this platform
            return os.cpu_count() or 1
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("refiner_workers must be an int >= 1 or 'all', got %r" % (value,))
    return value


def load(options):
    """Load the checkpoint with the paper's settings and move it to its device: before the clock."""
    import yaml
    from flash_ansr import FlashANSR, SoftmaxSamplingConfig

    model_path = os.path.expanduser(str(options["model_path"]))
    device = str(options.get("device", "cpu"))
    generation = dict(PAPER_GENERATION)
    generation.update(dict(options.get("generation") or {}))
    generation["choices"] = int(options["choices"])
    refiner = dict(PAPER_REFINER)
    refiner.update({k: options[k] for k in PAPER_REFINER if k in options})
    workers = resolve_threads(options.get("refiner_workers", "all"))
    model = FlashANSR.load(directory=model_path, generation_config=SoftmaxSamplingConfig(**generation),
                           n_restarts=int(refiner["n_restarts"]), refiner_method=str(refiner["refiner_method"]),
                           refiner_p0_noise=refiner["refiner_p0_noise"],
                           refiner_p0_noise_kwargs=dict(refiner["refiner_p0_noise_kwargs"]),
                           parsimony=float(refiner["parsimony"]), device=device,
                           refiner_workers=workers)
    model.to(device).eval()
    with open(os.path.join(model_path, "model.yaml"), encoding="utf-8") as fh:
        engine_name = (yaml.safe_load(fh) or {}).get("simplipy_engine")
    weights = os.path.join(model_path, "state_dict.pt")
    return {
        "model": model,
        "device": device,
        "generation": generation,
        "refiner": refiner,
        "model_path": model_path,
        "model_sha256": _sha256(weights) if os.path.isfile(weights) else None,
        "simplipy_engine": None if engine_name is None else str(engine_name),
    }


def info(state):
    import importlib.metadata as md

    import torch

    return {
        "flash_ansr": md.version("flash-ansr"),
        "simplipy": md.version("simplipy"),
        "simplipy_engine": state["simplipy_engine"],
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "device": state["device"],
        "model_path": state["model_path"],
        "model_sha256": state["model_sha256"],
        "n_variables": int(state["model"].n_variables),
        "refiner_workers": int(state["model"].refiner_workers),
        "generation": state["generation"],
        "refiner": state["refiner"],
        "inference_precision": "fp32",
    }


def _with_constants(entry):
    """A fitted candidate's prefix with its best constants written in at full precision (``Refiner.transform``
    without its rounding)."""
    refiner = entry["refiner"]
    values = [repr(float(v)) for v in list(refiner._all_constants_values[0][0])]
    symbols = set(getattr(refiner, "constants_symbols", None) or ())
    out, k = [], 0
    for token in entry["expression"]:
        token = str(token)
        if (token == "<constant>" or token.startswith("C_") or token in symbols) and k < len(values):
            out.append(values[k])
            k += 1
        else:
            out.append(token)
    return out, [float(v) for v in values]


def _infix(prefix, names):
    """v23's prefix (``x1, x2, ...``, hyper-operators) as current-vocabulary infix in the problem's column names
    (``srbf_worker_helpers`` sits next to the runner, which puts it on the path)."""
    from srbf_worker_helpers import prefix_to_infix, respell_legacy_prefix

    return prefix_to_infix(respell_legacy_prefix(prefix, names), names)


def fit(x, y, *, x_val, variables, meta, options, state):
    import numpy as np
    import torch
    from flash_ansr.refine import ConvergenceError

    model = state["model"]
    X = np.asarray(x, dtype=float)
    Y = np.asarray(y, dtype=float).reshape(-1)
    n_columns = X.shape[1] if X.ndim == 2 else 1
    used = {"n_inputs_used": min(int(n_columns), int(model.n_variables)),
            "refiner_workers": int(model.refiner_workers), "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "torch_threads": torch.get_num_threads()}
    # The model reads its input zero-padded to n_variables columns, so a variable beyond the problem's columns is
    # the constant 0 in the function it fitted: written as 0, the answer is that function on the problem's inputs.
    names = {"x%d" % (i + 1): (str(variables[i]) if i < len(variables) else "0")
             for i in range(max(len(variables), int(model.n_variables)))}
    started = time.perf_counter()
    try:
        model.fit(X, Y, variable_names=None, converge_error="ignore")
    except (ConvergenceError, OverflowError, TypeError, ValueError) as exc:
        return {"error": str(exc), "extra": used}
    fit_time = time.perf_counter() - started

    results = list(model._results)
    if not results:
        return {"error": "Model produced no results.", "fit_time": fit_time, "extra": used}
    candidates, best_constants, unwritable, best_reason = [], None, {}, None
    for rank, entry in enumerate(results):
        try:
            prefix, constants = _with_constants(entry)
            candidates.append(_infix(prefix, names))
        except (ValueError, IndexError, KeyError) as exc:
            # counted among the dropped candidates by the protocol, with the reason it cannot be written
            candidates.append(None)
            constants = None
            reason = "%s: %s" % (type(exc).__name__, exc)
            unwritable[reason] = unwritable.get(reason, 0) + 1
            if rank == 0:
                best_reason = reason
        if rank == 0:
            best_constants = constants
    best = results[0]
    if candidates[0] is None:
        # the model holds an answer that srbf cannot write down: srbf's failure, never the method's
        from srbf_worker_helpers import Unwritable

        raise Unwritable("the best candidate cannot be written as infix (%s): %r" % (best_reason, best["expression"]),
                         fit_time=fit_time,
                         extra={**used, "n_candidates_fitted": len(results),
                                "n_candidates_unwritable": sum(unwritable.values()),
                                "candidates_unwritable_reasons": unwritable})

    def number(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    return {
        "expression": candidates[0],
        "candidates": candidates,
        "constants": best_constants,
        "fit_time": fit_time,
        "extra": {
            **used,
            "n_candidates_fitted": len(results),
            "n_candidates_unwritable": sum(unwritable.values()),
            "candidates_unwritable_reasons": unwritable,
            "predicted_score": number(best.get("score")),
            "predicted_fvu": number(best.get("fvu")),
            "predicted_log_prob": number(best.get("log_prob")),
            "predicted_prefix_v23": [str(t) for t in best["expression"]],
            "inference_precision": "fp32",
        },
        "own_values": lambda: model.predict(X),
        "own_values_val": lambda: model.predict(np.asarray(x_val, dtype=float)),
    }
