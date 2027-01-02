"""Flash-ANSR as a worker: a checkpoint run by a flash-ansr and a SimpliPy that load it, in ITS OWN interpreter.

A Flash-ANSR checkpoint is tied to a flash-ansr and a SimpliPy that share its vocabulary, canonical forms and engine. A
checkpoint from before srbf's SimpliPy runs here, in an environment of its own (flash-ansr 0.19 brings SimpliPy 0.14),
and srbf judges its answers with srbf's engine. The adapter type ``flash_ansr_worker`` (srbf.config) resolves the keys
of a config into the options below; nothing here imports srbf.

Options:

* ``model_path``: the checkpoint directory (``model.yaml``, ``tokenizer.yaml``, ``model.safetensors``).
* ``generation``: ``{"method": ..., "kwargs": {...}}`` for flash-ansr's ``create_generation_config`` (the draw
  budget and the emission format among the kwargs).
* ``refine``, ``compute``: flash-ansr's refiner and compute settings (``refine`` in flash-ansr's own field names, which
  this flash-ansr checks). ``compute.workers`` (int >= 0, or ``"all"``;
  ``None``, the default, is ``"all"``) is the processes of the constant fits, 0 none: ``"all"`` is the CPUs this
  process may run on (its affinity mask: a cluster job's allocation, a packed lane's share). The worker always gives
  flash-ansr a number, so the pool does not follow the library's default (0.19 sizes it by every core of the machine,
  ``os.cpu_count()``; 0.20 by the process's), and records it in every row (``extra.refiner_workers``).
  ``compute.precision`` (``auto``, ``bf16``,
  ``fp32``) is the transformer's arithmetic at inference. A flash-ansr that knows the key (0.20) applies it itself;
  for an older one the worker runs the fit under bf16 autocast as 0.20 runs its inference: ``auto`` is bf16 on a CUDA
  device with native bf16 (compute capability 8.0 or newer) and fp32 elsewhere, ``bf16`` demands it. Without the
  key the installed flash-ansr's own default holds (fp32 before 0.20).
* ``ranking``: the ``ranking:`` block (``mode`` and its knobs), resolved by this flash-ansr.
* ``complexity``: ``none``, a number, or a list (its first entry is used).
* ``device``: where the model runs.

The answer is the model's best candidate. ``candidates`` are every candidate it fitted, best first, each an infix
string in the problem's column names with its fitted constants at full precision, in the spelling SimpliPy 0.14 and
0.15 both read (``srbf_worker_helpers.prefix_to_infix``). ``fit_time`` is measured around the model's fit;
loading the model is ``load``'s work, before the clock.

``predict`` is ``predict`` of the fit's result with the candidate's rank: srbf scores what it gives. It evaluates a candidate
in double precision on the columns the model reads, padded with zeros to the model's width as in the fit, so a variable the
model writes beyond the problem's columns counts as 0; the string keeps it as written, and srbf cannot evaluate it.
A candidate's ``form`` is its prefix as flash-ansr holds it, and :func:`stored` evaluates it with the function that
``predict`` calls (``evaluate_prefix``), so a run may leave its candidates to ``srbf rejudge``.
"""
import hashlib
import os
import time
from contextlib import nullcontext

PRECISIONS = ("auto", "bf16", "fp32")


def refiner_workers(value):
    """``compute.workers`` as flash-ansr takes it: an int >= 0 as given, ``None`` or ``"all"`` = the CPUs this process
    may run on."""
    if value is None or value == "all":
        try:
            return len(os.sched_getaffinity(0))
        except AttributeError:  # pragma: no cover - no affinity mask on this platform
            return os.cpu_count() or 1
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("compute.workers must be an int >= 0 or 'all', got %r" % (value,))
    return value


def native_bf16(device):
    """Whether ``device`` is a CUDA device with native bf16 arithmetic (compute capability 8.0 or newer)."""
    import torch

    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(dev)
    return major >= 8


def resolve_precision(precision, device):
    """``bf16`` or ``fp32``, what inference runs in on ``device`` under the setting ``precision`` (flash-ansr 0.20's
    rule); None when the setting is None."""
    if precision is None:
        return None
    if precision not in PRECISIONS:
        raise ValueError("compute.precision must be one of %s, got %r" % (PRECISIONS, precision))
    native = native_bf16(device)
    if precision == "bf16" and not native:
        raise ValueError("precision 'bf16' needs a CUDA device with native bf16 (compute capability >= 8.0); %r has "
                         "none. Use 'auto' or 'fp32'." % (device,))
    return "bf16" if precision == "bf16" or (precision == "auto" and native) else "fp32"


def _ranking(block):
    """The ``ranking:`` block resolved by this flash-ansr (srbf has checked its keys)."""
    from flash_ansr.scoring import resolve_ranking

    weights = block.get("weights")
    metrics = block.get("metrics")
    return resolve_ranking(
        str(block["mode"]),
        mdl_strength=None if block.get("mdl_strength") is None else float(block["mdl_strength"]),
        weights=None if weights is None else {str(k): float(v) for k, v in dict(weights).items()},
        metrics=None if metrics is None else tuple(str(m) for m in metrics),
        tie_break=None if block.get("tie_break") is None else str(block["tie_break"]),
    )


def _complexity(value):
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    if value is None or value == "none":
        return None
    if isinstance(value, (int, float)):
        return value
    raise ValueError("complexity must be 'none', a number or a list, got %r" % (value,))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prior_with_versions(model_path, pools):
    """The training prior beside the checkpoint (``catalog_train.yaml``) with its held-out catalogs read at the versions
    `pools` names (``name@version``). `pools` has to name the catalogs the prior holds out, each once and with a version."""
    import yaml

    with open(os.path.join(model_path, "catalog_train.yaml"), encoding="utf-8") as fh:
        catalog = yaml.safe_load(fh)
    held_out = sorted(str(pool).partition("@")[0] for pool in catalog.get("holdout_pools") or [])
    if sorted(pool.partition("@")[0] for pool in pools) != held_out or not all(pool.partition("@")[2] for pool in pools):
        raise ValueError(f"holdout_pools has to name each catalog the training prior holds out once, with its version "
                         f"(name@version): the prior holds out {held_out}, the config names {list(pools)}")
    return {**catalog, "holdout_pools": list(pools)}


def load(options):
    """Load the checkpoint with its policy and move it to its device: before the clock, once per worker process."""
    from dataclasses import fields

    import yaml
    from flash_ansr.estimator_config import ComputeConfig
    from flash_ansr.flash_ansr import FlashANSR
    from flash_ansr.utils.generation import create_generation_config

    model_path = os.path.expanduser(str(options["model_path"]))
    device = str(options.get("device", "cpu"))
    compute = dict(options.get("compute") or {})
    compute["workers"] = refiner_workers(compute.get("workers"))
    precision = compute.pop("precision", None)
    native = "precision" in {f.name for f in fields(ComputeConfig)}
    if precision is not None and native:
        compute["precision"] = str(precision)
    generation = dict(options["generation"])
    kwargs = dict(generation.get("kwargs") or {})
    if generation.get("holdout_pools"):
        kwargs["catalog"] = _prior_with_versions(model_path, generation["holdout_pools"])
    generation_config = create_generation_config(method=str(generation["method"]), **kwargs)
    model = FlashANSR.load(directory=model_path, generation_config=generation_config, refine=options.get("refine"),
                           ranking=_ranking(dict(options["ranking"])), compute=compute)
    model.to(device).eval()
    if native:
        in_force, autocast = getattr(model, "precision", None), False
    else:
        in_force = resolve_precision(None if precision is None else str(precision), device)
        autocast = in_force == "bf16"
    weights = os.path.join(model_path, "model.safetensors")
    with open(os.path.join(model_path, "model.yaml"), encoding="utf-8") as fh:
        engine_name = (yaml.safe_load(fh) or {}).get("simplipy_engine")
    return {
        "model": model,
        "device": device,
        "precision": in_force,
        "autocast": autocast,
        "refiner_workers": int(compute["workers"]),
        "complexity": _complexity(options.get("complexity", "none")),
        "model_path": model_path,
        "model_sha256": _sha256(weights) if os.path.isfile(weights) else None,
        "simplipy_engine": None if engine_name is None else str(engine_name),
    }


def stored(options):
    """The prediction with a stored candidate: flash-ansr's own function on its prefix, with the checkpoint's engine and
    width (its ``model.yaml``). The weights are not read."""
    import numpy as np
    import yaml
    from flash_ansr.inference import evaluate_prefix
    from simplipy import SimpliPyEngine

    model_path = os.path.expanduser(str(options["model_path"]))
    with open(os.path.join(model_path, "model.yaml"), encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    engine = str(config["simplipy_engine"])
    engine = SimpliPyEngine.load(os.path.join(model_path, engine) if engine.startswith(".") else engine, install=True)
    width = int(config["encoder_max_n_variables"]) - 1
    return lambda form: lambda x: evaluate_prefix(engine, form.split(), np.asarray(x, dtype=float), n_variables=width)


def _ranking_dict(model):
    ranking = getattr(model, "ranking", None)
    as_dict = getattr(ranking, "as_dict", None)
    return dict(as_dict()) if callable(as_dict) else None


def _refine_dict(model):
    """The refiner settings this flash-ansr resolved (its ``RefineConfig`` as a dict); None where the model has none."""
    from dataclasses import asdict, is_dataclass

    refine = getattr(model, "refine", None)
    return asdict(refine) if is_dataclass(refine) and not isinstance(refine, type) else None


def _generation_dict(model):
    """The generation settings this flash-ansr resolved: the method and its keyword arguments as the model holds them
    (defaults filled in); None where the model has none."""
    config = getattr(model, "generation_config", None)
    as_dict = getattr(config, "as_dict", None)
    if not callable(as_dict):
        return None
    return {"method": getattr(config, "method", None), "kwargs": dict(as_dict())}


def info(state):
    import flash_ansr
    import simplipy
    import torch

    return {
        "flash_ansr": getattr(flash_ansr, "__version__", None),
        "flash_ansr_path": os.path.dirname(os.path.abspath(flash_ansr.__file__)),
        "simplipy": getattr(simplipy, "__version__", None),
        "simplipy_engine": state["simplipy_engine"],      # the checkpoint's engine (its model.yaml)
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "refiner_workers": state["refiner_workers"],
        "device": state["device"],
        "model_path": state["model_path"],
        "model_sha256": state["model_sha256"],
        "ranking": _ranking_dict(state["model"]),
        # the settings as applied, beside the run's configuration as written: what a field not forwarded would miss
        "refine": _refine_dict(state["model"]),
        "generation": _generation_dict(state["model"]),
        "inference_precision": state["precision"],
        # whether the QK-norms ran fused (flash-ansr reads it from the modules; None for a model without QK-norm
        # or a flash-ansr without the switch): bf16 draws differ across it, as across the precision
        "inference_fused_qk_norm": getattr(state["model"], "fused_qk_norm", None),
    }


def _infix(prefix, names):
    """A candidate's prefix (``x1, x2, ...``) as infix in the problem's column names (``srbf_worker_helpers`` sits next
    to the runner, which puts it on the path)."""
    from srbf_worker_helpers import prefix_to_infix

    return prefix_to_infix([str(t) for t in prefix], names)


def _candidate_infix(prefix, names, unwritable):
    """A candidate as infix, or None (counted among the dropped candidates by the protocol) with the reason it cannot
    be written counted in ``unwritable``."""
    try:
        return _infix(prefix, names)
    except ValueError as exc:
        unwritable[str(exc)] = unwritable.get(str(exc), 0) + 1
        return None


def inputs_used(model, n_columns):
    """The row's report of the input columns the model reads: flash-ansr keeps the first ``n_variables`` (the most
    its encoder was trained on) and drops the rest, so the report names those first columns. Empty where the model
    does not say how many it reads."""
    n = getattr(model, "n_variables", None)
    try:
        return {"inputs_used": list(range(min(int(n_columns), int(n))))}
    except (TypeError, ValueError):
        return {}


def fit(x, y, *, x_val, variables, meta, options, state):
    import numpy as np
    import torch
    from flash_ansr.refine import ConvergenceError
    from srbf_worker_helpers import on_arrays, variable_names

    model = state["model"]
    X = np.asarray(x, dtype=float)
    Y = np.asarray(y, dtype=float).reshape(-1, 1)
    used = {**inputs_used(model, X.shape[1] if X.ndim == 2 else 1), "refiner_workers": state["refiner_workers"]}
    # the model may write any of its variables on any problem: one beyond the columns gets a name no column has
    names = variable_names(variables, getattr(model, "n_variables", None) or 0)
    numpy_errors = getattr(model, "numpy_errors", None)
    precision = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if state["autocast"] else nullcontext()
    started = time.perf_counter()
    try:
        with np.errstate(all=numpy_errors) if numpy_errors is not None else nullcontext(), precision:
            result = model.fit(X, Y, variable_names=list(variables) if variables else "auto",
                               complexity=state["complexity"])
    except (ConvergenceError, OverflowError, TypeError, ValueError) as exc:
        return {"error": str(exc), "extra": used}
    fit_time = time.perf_counter() - started

    best = result.best
    if best is None:
        return {"error": "Model produced no results.", "fit_time": fit_time, "extra": used}
    try:
        expression = _infix(best.expression_prefix, names)
    except ValueError as exc:
        # the model holds an answer that srbf cannot write down: srbf's failure, never the method's
        from srbf_worker_helpers import Unwritable

        raise Unwritable("the best candidate cannot be written as infix: %s" % exc, fit_time=fit_time,
                         extra=used) from exc
    unwritable = {}
    candidates = [expression] + [_candidate_infix(c.expression_prefix, names, unwritable)
                                 for c in result.candidates[1:]]
    mdl = getattr(best, "mdl", None)
    return {
        "expression": expression,
        "candidates": candidates,
        "candidate_extras": {"form": [" ".join(map(str, c.expression_prefix)) for c in result.candidates]},
        "constants": [float(c) for c in best.constants] if best.constants is not None else None,
        "fit_time": fit_time,
        "extra": {
            **used,
            "n_candidates_unwritable": sum(unwritable.values()),
            "candidates_unwritable_reasons": unwritable,
            "ranking": _ranking_dict(model),
            "inference_precision": state["precision"],
            "inference_fused_qk_norm": getattr(model, "fused_qk_norm", None),
            "generation_time": result.generation_time,
            "refinement_time": result.refinement_time,
            "predicted_score": best.score,
            "predicted_log_prob": best.log_prob,
            # flash-ansr prices in thousandths of a bit; srbf states every description length in bits
            "predicted_mdl": None if mdl is None else float(mdl) / 1000.0,
            "predicted_n_nodes": best.n_nodes,
            "predicted_pareto_rank": best.pareto_rank,
            "predicted_typed_frozen": int(getattr(best, "typed_frozen", 0) or 0),
            "predicted_typed_thaw": getattr(best, "typed_thaw", None),
            "predicted_spelling": getattr(best, "spelling", None),
        },
        "predict": on_arrays(lambda rank, points: result.predict(points, rank=rank or 0),
                             lambda rows: np.asarray(rows, dtype=float)),
    }
