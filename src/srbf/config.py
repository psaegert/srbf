"""Config -> components for a `Benchmark` run.

This is the config layer `Benchmark.from_config` builds on: it parses a unified run config
(``run.data_source`` / ``run.model_adapter`` / ``run.runner``, with optional ``experiments``),
builds the ``CatalogSource`` (over a ``symbolic_data`` catalog) and the model adapter, and exposes the
resume/limit helpers. It replaces ``run_config.build_evaluation_run`` -- the orchestration (resume
math, completed no-op, build-source-then-adapter-LAST ordering) lives on ``Benchmark.from_config``;
here are the pure builders + parsing utilities it calls.

The data source is now ALWAYS a catalog (``symbolic_data``): the old ``type: skeleton_dataset`` /
``type: fastsrb`` split is gone (FastSRB is the ``fastsrb`` catalog; the v23 val set is the frozen
``v23-val`` catalog). Adapters no longer borrow a SimpliPy engine off a loaded dataset -- flash_ansr
gets its engine from the loaded model; the other adapters require an explicit ``simplipy_engine``.
"""
from __future__ import annotations

import importlib
import os
import copy
import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, MutableMapping, Sequence, cast

from simplipy import SimpliPyEngine

from srbf.data_sources import CatalogSource
from srbf.model_adapters import (
    BruteForceAdapter,
    E2EAdapter,
    FlashANSRAdapter,
    FlashANSRHybridAdapter,
    LampleChartonAdapter,
    NeSymReSAdapter,
    OracleAdapter,
)
from srbf.subprocess_adapter import BUILTIN_WORKERS, SubprocessAdapter
from srbf.paths import load_config, substitute_root_path

if TYPE_CHECKING:
    from flash_ansr.scoring import RankingConfig


def require_flash_ansr(what: str) -> None:
    """Raise a clear error when flash-ansr, an optional install, is missing: srbf itself never needs it, only
    the adapters built on it (``flash_ansr``, ``flash_ansr_hybrid``) and the two baselines that fit their constants
    with its refiner (``lample_charton``, ``brute_force``)."""
    try:
        import flash_ansr  # noqa: F401
    except ImportError as exc:
        raise ImportError(f"{what} needs flash-ansr, which srbf does not install by default: "
                          f"pip install 'srbf[flash-ansr]'") from exc


# ---------------------------------------------------------------------------
# Data source

def build_catalog_source(
    config: Mapping[str, Any],
    *,
    target_size: int | None,
    skip: int,
    shard: tuple[int, int] | None = None,
) -> CatalogSource:
    """Build a `CatalogSource` (over a `symbolic_data` catalog) from a ``data_source`` config.

    Schema::

        data_source:
          catalog: v23-val            # a catalog name/ref, an HF ``user/repo@version`` ref, or an inline config
          sampling:                   # symbolic_data ProblemSource usage policy (all optional)
            n_support: 512
            n_validation: 1024
            noise: 0.0
            problems_per_expression: 10
            method: iterate            # frozen catalog -> set mode; open generative -> 'procedural'
          holdouts:                   # optional decontamination / filters
            - exclude: lample-charton-v23
            - filter: {finite: true}
          target_size: 1000           # cap (also honoured as the run total_limit upstream)
          draws:                      # optional: read the catalog's frozen draws instead of drawing (srbf.frozen_draws)
            root: '{{ROOT}}/data/draws'
            repeat: 1

    ``target_size`` / ``skip`` are the resume-aware bounds the runner computes; they override any
    ``data_source.target_size`` here. ``shard`` = (index, count) keeps every count-th problem
    from index (``srbf run --shard``).
    """
    catalog = config.get("catalog")
    if catalog is None:
        raise ValueError(
            "data_source.catalog is required (a catalog name/ref, an HF 'user/repo@version' ref, "
            "or an inline catalog config)."
        )
    return CatalogSource.from_catalog(
        catalog=os.path.expanduser(_substitute_root(catalog)) if isinstance(catalog, str) else _substitute_root(catalog),
        sampling=config.get("sampling"),
        holdouts=_substitute_root(config.get("holdouts")),
        target_size=target_size,
        skip=skip,
        tokenizer_oov=str(config.get("tokenizer_oov", "unk")),
        shard=shard,
        draws=_draws_config(config.get("draws")),
    )


def _draws_config(value: Any) -> Any:
    """``data_source.draws`` with ``{{ROOT}}`` and ``~`` expanded in its root (other values pass to the reader's checks)."""
    if isinstance(value, Mapping) and isinstance(value.get("root"), str):
        return {**value, "root": os.path.expanduser(substitute_root_path(value["root"]))}
    return value


def _substitute_root(value: Any) -> Any:
    """``{{ROOT}}`` replaced in every string of a nested config value (mappings, lists, strings)."""
    if isinstance(value, str):
        return substitute_root_path(value)
    if isinstance(value, Mapping):
        return {key: _substitute_root(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_substitute_root(item) for item in value]
    return value


# ---------------------------------------------------------------------------
# Model adapters

AdapterBuilder = Callable[[Mapping[str, Any]], Any]

# Config provenance: who chose this configuration (docs/fairness.md). DECLARED by the config
# author, unlike the MEASURED run provenance in provenance.py; travels into __meta__.
CONFIG_PROVENANCE_VALUES = ("upstream_default", "author_blessed", "harness_tuned")


def coerce_config_provenance(value: Any, field_name: str = "model_adapter.config_provenance") -> str:
    """Validate a ``config_provenance`` label, raising ``ValueError`` naming ``field_name``.

    ``None`` (key absent) resolves to ``'harness_tuned'``: an unlabeled configuration was, by
    definition, chosen by whoever assembled the config, and the conservative reading of that is
    "tuned by the evaluators". Shipped configs declare the key explicitly (test-gated)."""
    if value is None:
        return "harness_tuned"
    if isinstance(value, str) and value in CONFIG_PROVENANCE_VALUES:
        return value
    raise ValueError(
        f"{field_name} must be one of {', '.join(CONFIG_PROVENANCE_VALUES)} (got {value!r})"
    )


def build_model_adapter(config: Mapping[str, Any]) -> Any:
    """Build the model adapter for a ``model_adapter`` config, dispatching on its ``type`` field."""
    declared = str(config.get("type", "flash_ansr"))
    coerce_config_provenance(config.get("config_provenance"))  # reject invalid labels early
    if ":" in declared:
        # An adapter from another package: `type: mypackage.adapters:build` names a function that takes
        # the model_adapter block and returns the adapter. Nothing in srbf has to be edited for it.
        module_name, _, function_name = declared.partition(":")
        try:
            builder = getattr(importlib.import_module(module_name), function_name)
        except (ImportError, AttributeError) as exc:
            raise ValueError(f"model_adapter.type {declared!r}: cannot import {function_name!r} from {module_name!r} ({exc})") from exc
        return builder(config)
    builder = _ADAPTER_REGISTRY.get(declared.lower())
    if builder is None:
        raise ValueError(f"Unsupported model adapter type: {declared.lower()}; the built-in types are "
                         f"{', '.join(sorted(_ADAPTER_REGISTRY))}, and 'package.module:function' names a builder of your own")
    return builder(config)


def flash_ansr_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """A ``flash_ansr`` block resolved into Flash-ANSR's policy, as plain data and without importing flash-ansr.

    Returns ``model_path`` (``{{ROOT}}`` replaced), ``generation`` (``method`` and ``kwargs``, the overrides merged and
    the emission format set), ``refine``, ``compute`` (the keys of flash-ansr's config objects), ``ranking`` (the
    ``ranking:`` block, checked for its keys but not resolved), ``ranking_where`` (where the block came from, for
    messages), ``complexity`` and ``device`` (the device the adapter moves the model to). The in-process builder loads
    the model with them; the ``flash_ansr_worker`` type hands them to the worker, whose own flash-ansr resolves them."""
    model_path = config.get("model_path")
    eval_config_payload = config.get("evaluation_config")
    if model_path is None or eval_config_payload is None:
        raise ValueError("flash_ansr adapter requires model_path and evaluation_config")

    if isinstance(eval_config_payload, Mapping):
        eval_cfg = dict(eval_config_payload)
    else:
        eval_cfg = load_config(substitute_root_path(str(eval_config_payload)))

    if "evaluation" in eval_cfg:
        eval_cfg = eval_cfg["evaluation"]

    emission = str(config.get("emission", "fittable"))
    evaluation_overrides = config.get("evaluation_overrides")
    if evaluation_overrides is not None:
        if not isinstance(evaluation_overrides, Mapping):
            raise ValueError("evaluation_overrides must be a mapping")
        eval_cfg = merge_mappings(eval_cfg, evaluation_overrides)

    generation_section = eval_cfg.get("generation_config")
    if not isinstance(generation_section, Mapping):
        raise ValueError("evaluation.generation_config must be provided in the evaluation config")

    generation_overrides = config.get("generation_overrides")
    if generation_overrides is not None:
        if not isinstance(generation_overrides, Mapping):
            raise ValueError("generation_overrides must be a mapping")
        generation_section = merge_mappings(generation_section, generation_overrides)

    # A retired ranking key in EITHER layer would be silently ignored and the run would rank at the
    # default -- the defect that left every srbf run to date at penalty 0.0. Check both, then
    # check the REQUIRED `ranking` block (resolved by flash-ansr, before the model loads).
    reject_retired_ranking_keys(config, where="model_adapter (flash_ansr)", retired=_RETIRED_FLASH_ANSR_RANKING_KEYS)
    reject_retired_ranking_keys(eval_cfg, where="model_adapter.evaluation_config (flash_ansr)", retired=_RETIRED_FLASH_ANSR_RANKING_KEYS)
    ranking_block, ranking_where = ranking_block_of(config, eval_cfg)

    generation_kwargs = dict(generation_section.get("kwargs", {}))
    if "choices" in generation_kwargs:
        raise ValueError(
            "generation_config.kwargs.choices was renamed to `draws` (flash-ansr 0.17 / srbf 0.19): "
            "the number of expressions drawn from the model per problem. Rename the key (and the "
            "`choices` ladder in generation_overrides).")
    method = str(generation_section["method"])
    if method == "oracle":
        raise ValueError("generation_config.method: oracle: the oracle is an adapter of its own, model_adapter.type: "
                         "oracle (docs/models.md), which fits the ground truth without a checkpoint, a tokenizer or a "
                         "vocabulary")
    if method == "softmax_sampling":
        # The emission FORMAT is a sampling policy of the decoder (flash-ansr 0.17): 'fittable'
        # (default) spells the typed literals and leaves every fittable constant to the refiner.
        generation_kwargs.setdefault("emission", emission)

    # The estimator's policy in flash-ansr's config objects (0.17): the refiner, the ranking (resolved
    # by flash-ansr, knob by knob for ITS mode), the compute. Keys keep srbf's spelling in the YAML.
    refine: dict[str, Any] = {
        "n_restarts": eval_cfg["n_restarts"],
        "method": eval_cfg.get("refiner_method", "curve_fit_lm"),
        "p0_noise": eval_cfg["refiner_p0_noise"],
        "p0_noise_kwargs": eval_cfg.get("refiner_p0_noise_kwargs"),
        # Which literals the refiner may move: 'fittable' (default; typed literals -- pow
        # exponents, rootn indices -- stay as the model spelled them), 'placeholders' (only the
        # <constant> slots) or 'all' (every literal).
        "scope": config.get("refine_scope", eval_cfg.get("refine_scope", "fittable")),
        "prune_constant_budget": eval_cfg.get("prune_constant_budget", 0),
    }
    if "refine_typed_spans" in config or "refine_typed_spans" in eval_cfg:
        refine["typed_spans"] = config.get("refine_typed_spans", eval_cfg.get("refine_typed_spans"))
    # The constant ladder: forwarded only when the config says something, so an absent key leaves
    # flash-ansr's own default (on) in force; `false` turns it off.
    if "constant_ladder" in config:
        refine["constant_ladder"] = config["constant_ladder"]
    elif "constant_ladder" in eval_cfg:
        refine["constant_ladder"] = eval_cfg["constant_ladder"]
    if "numpy_errors" in eval_cfg:
        refine["numpy_errors"] = eval_cfg["numpy_errors"]

    compute = {
        "device": eval_cfg.get("device", config.get("device", "cpu")),
        "workers": config.get("refiner_workers", eval_cfg.get("refiner_workers")),
        # A persistent fork pool (forked pre-CUDA) lets the model overlap generation(N+1) with constant
        # refinement(N) inside its own per-problem inference. Self-degrades to fully-serial inference if
        # fork is unavailable or workers <= 1, so default-on is safe (quality unchanged). The benchmark
        # driver stays a plain serial loop regardless -- the overlap is the MODEL's, not ours.
        "persistent_pool": bool(config.get("persistent_refine_pool", eval_cfg.get("persistent_refine_pool", True))),
    }
    # The transformer's inference precision (flash-ansr 0.20: 'auto' = bf16 where the GPU has it natively, 'bf16',
    # 'fp32'). Forwarded only when the config names it, so a flash-ansr without the key keeps loading; either way the
    # precision in force is recorded with every result (FlashANSRAdapter.inference_precision).
    precision = config.get("precision", eval_cfg.get("precision"))
    if precision is not None:
        compute["precision"] = str(precision)

    return {
        "model_path": substitute_root_path(str(model_path)),
        "generation": {"method": method, "kwargs": generation_kwargs},
        "refine": refine,
        "compute": compute,
        "ranking": dict(ranking_block),
        "ranking_where": ranking_where,
        "complexity": config.get("complexity", eval_cfg.get("complexity", "none")),
        "device": config.get("device", eval_cfg.get("device", "cpu")),
    }


def _build_flash_ansr_adapter(config: Mapping[str, Any]) -> FlashANSRAdapter:
    require_flash_ansr("the flash_ansr adapter")
    from flash_ansr.flash_ansr import FlashANSR
    from flash_ansr.utils.generation import create_generation_config

    settings = flash_ansr_settings(config)
    ranking = resolve_ranking_mapping(settings["ranking"], where=settings["ranking_where"])
    generation_config = create_generation_config(method=settings["generation"]["method"],
                                                 **settings["generation"]["kwargs"])

    model = FlashANSR.load(
        directory=settings["model_path"],
        generation_config=generation_config,
        refine=settings["refine"],
        ranking=ranking,
        compute=settings["compute"],
    )

    return FlashANSRAdapter(
        model,
        device=settings["device"],
        complexity=settings["complexity"],
        # substitute_root_path like every other path field (output/model_path/...); without it a
        # {{ROOT}}-relative candidate_store_dir silently writes to a literal "{{ROOT}}/" dir (the capture
        # is best-effort/error-swallowing). Production used an absolute SCRATCH path so never hit this.
        candidate_store_dir=(
            substitute_root_path(str(_csd)) if (_csd := config.get("candidate_store_dir")) is not None else None
        ),
        seed=None if config.get("seed") is None else coerce_int(config["seed"], "model_adapter.seed"),
    )


def _build_flash_ansr_worker_adapter(config: Mapping[str, Any]) -> SubprocessAdapter:
    """A ``flash_ansr`` block run by the shipped Flash-ANSR worker (``srbf/worker/models/flash_ansr_worker.py``) in the
    interpreter ``python`` names: a checkpoint that needs another flash-ansr and SimpliPy than srbf's runs there, its
    answers judged by srbf's ``simplipy_engine``. The block's keys are the in-process adapter's (resolved by
    :func:`flash_ansr_settings`), plus the subprocess keys (``python``, ``env``, ``timeout``, ``worker_log``, ...).
    What needs a problem's ground truth on the method's side (``complexity: ground_truth``) and the in-process candidate
    ledger (``candidate_store_dir``) are refused: the ground truth never reaches a worker."""
    if not config.get("python"):
        raise ValueError("flash_ansr_worker requires 'python': the interpreter of the environment that has the "
                         "checkpoint's flash-ansr and SimpliPy")
    if config.get("candidate_store_dir") is not None:
        raise ValueError("flash_ansr_worker: candidate_store_dir is the in-process adapter's ledger; a worker's "
                         "candidates are judged and stored by the run (runner.candidates)")
    settings = flash_ansr_settings(config)
    complexity = settings["complexity"]
    if complexity == "ground_truth":
        raise ValueError("flash_ansr_worker: complexity: ground_truth needs each problem's ground truth, which never "
                         "reaches a worker; give a number or 'none'")
    if isinstance(complexity, str) and complexity != "none":
        raise ValueError(f"complexity string must be 'none' (or pass an int/float/list); got {complexity!r}")
    common = _subprocess_common_kwargs(config)
    common["options"] = {
        "model_path": settings["model_path"],
        "generation": settings["generation"],
        "refine": settings["refine"],
        "ranking": settings["ranking"],
        "compute": settings["compute"],
        "complexity": complexity,
        "device": settings["device"],
        **common["options"],
    }
    return SubprocessAdapter(
        worker="flash_ansr",
        simplipy_engine=resolve_simplipy_engine(config, adapter_name="flash_ansr_worker"),
        **common,
    )


def _subprocess_common_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    """The keys every worker-backed adapter shares: where and how the worker process runs."""
    python = config.get("python")
    options = config.get("options") or {}
    if not isinstance(options, Mapping):
        raise ValueError("model_adapter.options must be a mapping of worker options")
    timeout = config.get("timeout")
    env = config.get("env") or {}
    if not isinstance(env, Mapping):
        raise ValueError("model_adapter.env must be a mapping of environment variables")
    cwd = config.get("cwd")
    worker_log = config.get("worker_log")
    return dict(
        python=substitute_root_path(str(python)) if python else None,
        options=_substitute_root(dict(options)),
        timeout=None if timeout is None else coerce_float(timeout, "model_adapter.timeout"),
        startup_timeout=coerce_float(config.get("startup_timeout", 600), "model_adapter.startup_timeout"),
        env={str(k): substitute_root_path(str(v)) for k, v in env.items()},
        cwd=substitute_root_path(str(cwd)) if cwd else None,
        drop_unused_variables=False,   # accepted in configs, ignored (see SubprocessAdapter)
        max_restarts=coerce_int(config.get("max_restarts", 1), "model_adapter.max_restarts"),
        worker_log=substitute_root_path(str(worker_log)) if worker_log else None,
        hang_after_idle_s=None if config.get("hang_after_idle_s") is None
        else coerce_float(config["hang_after_idle_s"], "model_adapter.hang_after_idle_s"),
        hang_idle_cpu_s=coerce_float(config.get("hang_idle_cpu_s", 1.0), "model_adapter.hang_idle_cpu_s"),
        hang_overdue_factor=None if config.get("hang_overdue_factor") is None
        else coerce_float(config["hang_overdue_factor"], "model_adapter.hang_overdue_factor"),
        hang_overdue_floor_s=coerce_float(config.get("hang_overdue_floor_s", 60.0), "model_adapter.hang_overdue_floor_s"),
        hang_overdue_min_history=int(config.get("hang_overdue_min_history", 10)),
        hang_log=substitute_root_path(str(config["hang_log"])) if config.get("hang_log") else None,
        selection=config.get("selection"),
    )


def _resolve_worker_ref(worker: Any) -> str:
    """A built-in worker name stays a name; anything else is a path with ``{{ROOT}}`` substituted."""
    name = str(worker)
    return name if name in BUILTIN_WORKERS else substitute_root_path(name)


def _build_subprocess_adapter(config: Mapping[str, Any]) -> SubprocessAdapter:
    worker = config.get("worker")
    if worker is None:
        raise ValueError(
            "subprocess adapter requires 'worker': a worker script path or a built-in name "
            f"({', '.join(sorted(BUILTIN_WORKERS))})")
    return SubprocessAdapter(
        worker=_resolve_worker_ref(worker),
        simplipy_engine=resolve_simplipy_engine(config, adapter_name="subprocess"),
        **_subprocess_common_kwargs(config),
    )


def _build_pysr_adapter(config: Mapping[str, Any]) -> SubprocessAdapter:
    """The PySR baseline as a worker (``worker: pysr``, see srbf/worker/models/pysr_worker.py). The
    historical keys map onto the worker's options; ``python``, ``env``, ``timeout`` and
    ``worker_log`` place it in its own environment (see docs/models.md)."""
    if bool(config.get("use_mult_div_operators", False)):
        raise ValueError(
            "model_adapter.use_mult_div_operators: the hyper-operator families were "
            "removed (they existed only for parity with the pre-v24 flash-ansr "
            "vocabulary); the PySR operator set is now flash-ansr v24.0's, fixed")
    # Panel/side-experiment knobs (docs/fairness.md): None/'best' = upstream defaults. Setting
    # maxsize or parsimony makes a config harness_tuned; headline baselines never set them.
    parsimony = config.get("parsimony")
    options = {
        "timeout_in_seconds": coerce_int(config.get("timeout_in_seconds", 60), "model_adapter.timeout_in_seconds"),
        "niterations": coerce_int(config.get("niterations", 100), "model_adapter.niterations"),
        "maxsize": coerce_optional_int(config.get("maxsize"), "model_adapter.maxsize"),
        "parsimony": None if parsimony is None else coerce_float(parsimony, "model_adapter.parsimony"),
        "model_selection": str(config.get("model_selection", "best")),
        "warmup": bool(config.get("warmup", True)),
    }
    common = _subprocess_common_kwargs(config)
    common["options"] = {**options, **common["options"]}
    # `padding` and `drop_unused_variables` are accepted and ignored: every method sees every column.
    return SubprocessAdapter(
        worker="pysr",
        simplipy_engine=resolve_simplipy_engine(config, adapter_name="pysr"),
        **common,
    )


def _build_nesymres_adapter(config: Mapping[str, Any]) -> NeSymReSAdapter:
    from srbf.compat.nesymres import load_nesymres

    eq_setting_path = config.get("eq_setting_path")
    config_path = config.get("config_path")
    weights_path = config.get("weights_path")
    simplipy_engine_path = config.get("simplipy_engine")
    if not all([eq_setting_path, config_path, weights_path, simplipy_engine_path]):
        raise ValueError("nesymres adapter requires eq_setting_path, config_path, weights_path, and simplipy_engine")

    beam_width = coerce_optional_int(config.get("beam_width"), "model_adapter.beam_width")
    n_restarts = coerce_optional_int(config.get("n_restarts"), "model_adapter.n_restarts")
    device = str(config.get("device", "cpu"))

    model, fitfunc = load_nesymres(
        eq_setting_path=substitute_root_path(str(eq_setting_path)),
        config_path=substitute_root_path(str(config_path)),
        weights_path=substitute_root_path(str(weights_path)),
        beam_size=beam_width,
        n_restarts=n_restarts,
        device=device,
    )

    simplipy_engine = SimpliPyEngine.load(substitute_root_path(str(simplipy_engine_path)), install=True)

    return NeSymReSAdapter(
        model=model,
        fitfunc=fitfunc,
        simplipy_engine=simplipy_engine,
        device=device,
        beam_width=beam_width,     # `remove_padding` is accepted and ignored: every method sees every column
    )


def _build_e2e_adapter(config: Mapping[str, Any]) -> E2EAdapter:
    simplipy_engine = resolve_simplipy_engine(config, adapter_name="e2e")

    model_path = config.get("model_path")
    if model_path is None:
        raise ValueError("e2e adapter requires model_path")

    candidates_per_bag = coerce_int(config.get("candidates_per_bag", 1), "model_adapter.candidates_per_bag")
    max_input_points = coerce_int(config.get("max_input_points", 200), "model_adapter.max_input_points")
    max_generated_output_len = coerce_int(
        config.get("max_generated_output_len", 200), "model_adapter.max_generated_output_len"
    )

    max_number_bags = coerce_optional_int(config.get("max_number_bags"), "model_adapter.max_number_bags")
    if max_number_bags is None:
        max_number_bags = 10

    n_trees_to_refine = coerce_int(config.get("n_trees_to_refine", 10), "model_adapter.n_trees_to_refine")
    rescale = bool(config.get("rescale", True))

    return E2EAdapter(
        model_path=substitute_root_path(str(model_path)),
        simplipy_engine=simplipy_engine,
        device=str(config.get("device", "cpu")),
        candidates_per_bag=candidates_per_bag,
        max_input_points=max_input_points,
        max_number_bags=max_number_bags,
        n_trees_to_refine=n_trees_to_refine,
        rescale=rescale,
        max_generated_output_len=max_generated_output_len,
    )


def _build_lample_charton_adapter(config: Mapping[str, Any]) -> LampleChartonAdapter:
    require_flash_ansr("the lample_charton adapter")
    from srbf.baselines import LampleChartonModel

    reject_retired_ranking_keys(config, where="model_adapter (lample_charton)")
    simplipy_engine = resolve_simplipy_engine(config, adapter_name="lample_charton")

    catalog = _resolve_catalog_ref(config, adapter_name="lample_charton")
    model = LampleChartonModel(
        simplipy_engine=simplipy_engine,
        catalog=catalog,
        samples=coerce_int(config.get("samples", 32), "model_adapter.samples"),
        unique=bool(config.get("unique", True)),
        ignore_holdouts=bool(config.get("ignore_holdouts", True)),
        seed=coerce_optional_int(config.get("seed"), "model_adapter.seed"),
        n_restarts=coerce_int(config.get("n_restarts", 8), "model_adapter.n_restarts"),
        refiner_method=cast(Any, str(config.get("refiner_method", "curve_fit_lm"))),  # config-driven Literal
        refiner_p0_noise=config.get("refiner_p0_noise", "normal"),
        refiner_p0_noise_kwargs=config.get("refiner_p0_noise_kwargs", "default"),
        numpy_errors=config.get("numpy_errors", "ignore"),
        node_penalty=coerce_float(config.get("node_penalty", 0.05), "model_adapter.node_penalty"),
        constants_penalty=coerce_float(config.get("constants_penalty", 0.0), "model_adapter.constants_penalty"),
        likelihood_penalty=coerce_float(config.get("likelihood_penalty", 0.0), "model_adapter.likelihood_penalty"),
    )
    return LampleChartonAdapter(model)


#: The keys of a ``type: oracle`` block besides ``type``, ``config_provenance`` and ``simplipy_engine``, and the
#: flash-ansr ``RefineConfig`` field each refinement key sets.
_ORACLE_REFINE_KEYS = {"n_restarts": "n_restarts", "refiner_method": "method", "refiner_p0_noise": "p0_noise",
                       "refiner_p0_noise_kwargs": "p0_noise_kwargs", "refine_scope": "scope",
                       "refine_typed_spans": "typed_spans", "constant_ladder": "constant_ladder",
                       "numpy_errors": "numpy_errors"}
_ORACLE_KEYS = ("type", "config_provenance", "simplipy_engine", "ranking", "seed", *_ORACLE_REFINE_KEYS)


def _build_oracle_adapter(config: Mapping[str, Any]) -> OracleAdapter:
    """The oracle (``srbf.oracle``): each problem's ground truth with its constants refitted by flash-ansr's candidate
    path. Needs the engine (``simplipy_engine``) and the ranking (``ranking``); the refinement keys keep the spelling of
    a ``flash_ansr`` block and default to flash-ansr's own values (8 restarts, ``curve_fit_lm``, N(0, 5^2) starting
    values, the fittable scope, the constant ladder)."""
    require_flash_ansr("the oracle")
    from srbf.oracle import refine_config

    unknown = sorted(set(config) - set(_ORACLE_KEYS))
    if unknown:
        raise ValueError(f"model_adapter (oracle): unknown keys {unknown}; allowed: {sorted(_ORACLE_KEYS)}")
    reject_retired_ranking_keys(config, where="model_adapter (oracle)", retired=_RETIRED_FLASH_ANSR_RANKING_KEYS)
    block, where = ranking_block_of(config, {})
    settings = {field: config[key] for key, field in _ORACLE_REFINE_KEYS.items() if key in config}
    if "n_restarts" in settings:
        settings["n_restarts"] = coerce_int(settings["n_restarts"], "model_adapter.n_restarts")
    try:
        refine = refine_config(settings)
    except ValueError as exc:
        raise ValueError(f"model_adapter (oracle): {exc}") from exc
    return OracleAdapter(
        resolve_simplipy_engine(config, adapter_name="oracle"),
        refine=refine,
        ranking=resolve_ranking_mapping(block, where=where),
        seed=coerce_optional_int(config.get("seed"), "model_adapter.seed"),
    )


def _build_brute_force_adapter(config: Mapping[str, Any]) -> BruteForceAdapter:
    require_flash_ansr("the brute_force adapter")
    from srbf.baselines import BruteForceModel

    reject_retired_ranking_keys(config, where="model_adapter (brute_force)")
    simplipy_engine = resolve_simplipy_engine(config, adapter_name="brute_force")

    catalog = _resolve_catalog_ref(config, adapter_name="brute_force")
    model = BruteForceModel(
        simplipy_engine=simplipy_engine,
        catalog=catalog,
        max_expressions=coerce_int(config.get("max_expressions", 10000), "model_adapter.max_expressions"),
        max_length=coerce_optional_int(config.get("max_length"), "model_adapter.max_length"),
        include_constant_token=bool(config.get("include_constant_token", True)),
        ignore_holdouts=bool(config.get("ignore_holdouts", True)),
        n_restarts=coerce_int(config.get("n_restarts", 8), "model_adapter.n_restarts"),
        refiner_method=cast(Any, str(config.get("refiner_method", "curve_fit_lm"))),  # config-driven Literal
        refiner_p0_noise=config.get("refiner_p0_noise", "normal"),
        refiner_p0_noise_kwargs=config.get("refiner_p0_noise_kwargs", "default"),
        numpy_errors=config.get("numpy_errors", "ignore"),
        node_penalty=coerce_float(config.get("node_penalty", 0.05), "model_adapter.node_penalty"),
        constants_penalty=coerce_float(config.get("constants_penalty", 0.0), "model_adapter.constants_penalty"),
        likelihood_penalty=coerce_float(config.get("likelihood_penalty", 0.0), "model_adapter.likelihood_penalty"),
    )
    return BruteForceAdapter(model)


#: Keys that a ranking config must NOT carry any more, and where their meaning went. They are
#: silent-default hazards: a config carrying one would be ignored and the run would rank at
#: whatever the default happens to be -- which is exactly how every srbf run to date came to rank
#: at penalty 0.0 (`parsimony` was never read by the flash_ansr adapter at all; it is a PySR key).
#: Refuse them loudly instead. The refiner baselines (lample_charton, brute_force) keep their own
#: `node_penalty` / `constants_penalty` / `likelihood_penalty` knobs; only the two never-read
#: spellings are retired there.
_RETIRED_BASELINE_RANKING_KEYS = {
    "length_penalty": "node_penalty",
    "parsimony": "node_penalty",
}
#: On a flash_ansr adapter every loose penalty is retired: the ranking is the `ranking:` block.
_RETIRED_FLASH_ANSR_RANKING_KEYS = {
    "length_penalty": "ranking.weights.n_nodes (with ranking.mode: weighted)",
    "parsimony": "ranking.weights.n_nodes (with ranking.mode: weighted)",
    "node_penalty": "ranking.weights.n_nodes (with ranking.mode: weighted)",
    "constants_penalty": "ranking.weights.n_constants (with ranking.mode: weighted)",
    "likelihood_penalty": "ranking.weights.neg_log_prob (with ranking.mode: weighted)",
    "mdl_penalty": "ranking.mdl_strength (with ranking.mode: mdl)",
}

#: The keys a `ranking:` block may carry (flash-ansr's RankingConfig surface). `mode` is required.
_RANKING_BLOCK_KEYS = ("mode", "mdl_strength", "weights", "metrics", "tie_break")


def reject_retired_ranking_keys(
        config: Mapping[str, Any], *, where: str,
        retired: Mapping[str, str] = _RETIRED_BASELINE_RANKING_KEYS) -> None:
    """Raise if ``config`` carries a retired ranking key. Clean break: no alias, no warning."""
    for dead, replacement in retired.items():
        if dead in config:
            raise ValueError(
                f"{where}: '{dead}' is not a key of this adapter; the key is '{replacement}'. "
                f"Leaving it in place would silently rank at the default instead of your value. "
                f"Say it as '{replacement}'."
            )


def resolve_ranking_block(config: Mapping[str, Any], eval_cfg: Mapping[str, Any]) -> "RankingConfig":
    """Resolve the REQUIRED ``ranking:`` block of a flash_ansr adapter into flash-ansr's RankingConfig.

    Read from ``model_adapter.ranking``; when absent, from ``evaluation_config.ranking``. When BOTH
    carry one the adapter's block REPLACES the evaluation config's outright (no merge: a partial
    merge across modes would combine the knobs of two modes, which the library refuses). Strict
    inside: unknown keys raise, retired keys raise, ``mode`` is required (:func:`ranking_block_of`).
    Vocabulary validation is flash-ansr's own ``resolve_ranking`` -- never a second copy of the tuples.

    The block is required, not defaulted, on purpose: a run must SAY how it ranks, and a value stated
    under a key that nothing reads would otherwise rank at the default without a word.
    """
    block, where = ranking_block_of(config, eval_cfg)
    return resolve_ranking_mapping(block, where=where)


def ranking_block_of(config: Mapping[str, Any], eval_cfg: Mapping[str, Any]) -> tuple[Mapping[str, Any], str]:
    """The ``ranking:`` block of a flash_ansr adapter and where it was found, checked for its keys (no flash-ansr
    needed): the adapter's block, else the evaluation config's; retired and unknown keys raise, ``mode`` is required."""
    if "ranking" in config:
        block, where = config["ranking"], "model_adapter.ranking"
    elif "ranking" in eval_cfg:
        block, where = eval_cfg["ranking"], "model_adapter.evaluation_config.ranking"
    else:
        raise ValueError(
            "model_adapter.ranking is required for a flash_ansr adapter and neither the adapter nor "
            "its evaluation_config carries one. State the candidate ranking, e.g. "
            "`ranking: {mode: mdl}` (the library default: log10(FVU) + 1e-2 per bit of the refined "
            "expression's description length), `ranking: {mode: weighted, weights: {n_nodes: 0.05}}` "
            "(the pre-0.14 length penalty) or `ranking: {mode: pareto, metrics: [fvu, n_nodes]}`. "
            "The historical effective value of every srbf flash_ansr run was penalty 0.0.")
    if not isinstance(block, Mapping):
        raise ValueError(f"{where} must be a mapping; got {type(block).__name__}")
    reject_retired_ranking_keys(block, where=where, retired=_RETIRED_FLASH_ANSR_RANKING_KEYS)
    unknown = sorted(set(block) - set(_RANKING_BLOCK_KEYS))
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}; allowed: {list(_RANKING_BLOCK_KEYS)}")
    if "mode" not in block:
        raise ValueError(f"{where}: 'mode' is required (one of mdl, weighted, pareto)")
    return block, where


def resolve_ranking_mapping(block: Mapping[str, Any], *, where: str) -> "RankingConfig":
    """A checked ``ranking:`` block (:func:`ranking_block_of`) resolved by flash-ansr's own ``resolve_ranking``."""
    require_flash_ansr("a flash_ansr ranking block")
    from flash_ansr.scoring import resolve_ranking as _resolve
    try:
        return _resolve(
            str(block["mode"]),
            mdl_strength=(None if block.get("mdl_strength") is None
                          else coerce_float(block["mdl_strength"], f"{where}.mdl_strength")),
            weights=(None if block.get("weights") is None
                     else {str(k): coerce_float(v, f"{where}.weights.{k}") for k, v in dict(block["weights"]).items()}),
            metrics=(None if block.get("metrics") is None else tuple(str(m) for m in block["metrics"])),
            tie_break=(None if block.get("tie_break") is None else str(block["tie_break"])),
        )
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from exc


def resolve_simplipy_engine(config: Mapping[str, Any], *, adapter_name: str) -> SimpliPyEngine:
    """Load the adapter's SimpliPy engine from an explicit ``model_adapter.simplipy_engine`` path.

    Unlike the pre-0.5.0 path, there is no dataset to borrow an engine from (the data source is a
    catalog now), so non-flash_ansr adapters MUST set ``simplipy_engine`` explicitly.
    """
    engine_override = config.get("simplipy_engine")
    if engine_override is None:
        raise ValueError(
            f"{adapter_name} adapter requires a SimpliPy engine; set model_adapter.simplipy_engine "
            f"to an engine config/path."
        )
    return SimpliPyEngine.load(substitute_root_path(str(engine_override)), install=True)


def _resolve_catalog_ref(config: Mapping[str, Any], *, adapter_name: str) -> str | dict[str, Any]:
    """The catalog the sampling/brute-force baseline draws skeletons from (``model_adapter.catalog``)."""
    catalog = config.get("catalog")
    if catalog is None:
        raise ValueError(f"{adapter_name} adapter requires a 'catalog' (a catalog name/ref or inline config)")
    if isinstance(catalog, str):
        return substitute_root_path(catalog)
    return dict(catalog)


def _build_flash_ansr_hybrid_adapter(config: Mapping[str, Any]) -> FlashANSRHybridAdapter:
    """Flash-ANSR seeding PySR (flash-ansr >= 0.19, ``pip install srbf[hybrid]``). Blocks: ``flash_ansr:`` (a full
    flash_ansr adapter block: the model, its refinement and ranking settings, the device), ``hybrid:`` (the fields of
    flash-ansr's ``HybridConfig`` -- by work ``draws`` / ``niterations`` / ``rungs``, or by the clock ``budget_s`` /
    ``ratio`` / ``ratios``, and ``k_seeds`` -- plus ``snapshot_dir``, the per-problem generation cache) and optionally
    ``pysr:`` (its ``PySRSettings``: ``maxsize``, ``parsimony``, ``model_selection``, ``warmup``, further
    ``PySRRegressor`` kwargs)."""
    flash_cfg = config.get("flash_ansr")
    hybrid = config.get("hybrid")
    pysr_cfg = config.get("pysr") or {}
    if not isinstance(flash_cfg, Mapping) or not isinstance(hybrid, Mapping) or not isinstance(pysr_cfg, Mapping):
        raise ValueError("flash_ansr_hybrid needs 'flash_ansr' and 'hybrid' mappings (and an optional 'pysr' mapping)")
    try:
        from flash_ansr.hybrid import HybridConfig, HybridRegressor
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("the flash_ansr_hybrid adapter needs flash-ansr >= 0.19 with PySR: pip install srbf[hybrid]") from exc
    options = dict(hybrid)
    snapshot_dir = options.pop("snapshot_dir", None)
    flash = _build_flash_ansr_adapter(flash_cfg)
    # The emission format is a sampling policy read from the flash_ansr block (flash-ansr 0.17); the adapter does not
    # keep it, so take it from the same place the flash_ansr builder does.
    options.setdefault("emission", str(flash_cfg.get("emission", "fittable")))
    regressor = HybridRegressor(
        flash.model, HybridConfig.from_mapping({**options, "pysr": dict(pysr_cfg)}),
        snapshot_dir=substitute_root_path(str(snapshot_dir)) if snapshot_dir else None)
    return FlashANSRHybridAdapter(flash, regressor)


_ADAPTER_REGISTRY: dict[str, AdapterBuilder] = {
    "flash_ansr": _build_flash_ansr_adapter,
    "flash_ansr_worker": _build_flash_ansr_worker_adapter,
    "flash_ansr_hybrid": _build_flash_ansr_hybrid_adapter,
    "pysr": _build_pysr_adapter,
    "subprocess": _build_subprocess_adapter,
    "nesymres": _build_nesymres_adapter,
    "lample_charton": _build_lample_charton_adapter,
    "brute_force": _build_brute_force_adapter,
    "e2e": _build_e2e_adapter,
    "oracle": _build_oracle_adapter,
}


# ---------------------------------------------------------------------------
# Config parsing utilities

def extract_run_section(config: Mapping[str, Any]) -> MutableMapping[str, Any]:
    """Return the run section, accepting a top-level ``run``/``evaluation_run`` key or a bare run mapping."""
    if "run" in config:
        return dict(config["run"])
    if "evaluation_run" in config:
        return dict(config["evaluation_run"])
    return dict(config)


def load_run_config(config: "str | Mapping[str, Any]") -> dict[str, Any]:
    """Load a run config (a path; a mapping is taken as is) and expand the ``suite:`` shorthand.

    The ``!sweep`` tag is registered first, so a path loads with its sweeps intact; see
    :mod:`srbf.suites` for the shorthand.
    """
    from srbf.suites import expand_suite
    from srbf.sweep import register_sweep_yaml

    register_sweep_yaml()
    raw = load_config(config) if isinstance(config, str) else dict(config)
    if not isinstance(raw, Mapping):
        raise ValueError("a run config must be a mapping")
    return expand_suite(raw)


def select_experiment(config: Mapping[str, Any], experiment: str | None) -> MutableMapping[str, Any]:
    """Return the named (or ``default_experiment``) entry from ``config.experiments``, else the config itself."""
    experiments = config.get("experiments")
    if not experiments:
        return dict(config)
    if not isinstance(experiments, Mapping):
        raise ValueError("config.experiments must be a mapping")

    chosen = experiment or config.get("default_experiment")
    if chosen is None:
        available = ", ".join(str(key) for key in experiments.keys()) or "<none>"
        raise ValueError(f"Config defines experiments ({available}) but no experiment name was provided")
    if chosen not in experiments:
        available = ", ".join(str(key) for key in experiments.keys())
        raise KeyError(f"Experiment '{chosen}' not found. Available experiments: {available}")

    selection = experiments[chosen]
    if not isinstance(selection, Mapping):
        raise ValueError("Each experiment entry must be a mapping containing a run section")
    return dict(selection)


def merge_mappings(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overrides`` onto a deep copy of ``base`` (nested mappings merge, others replace)."""
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in overrides.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = merge_mappings(current, value)
        else:
            merged[key] = value
    return merged


def coerce_int(value: Any, field_name: str) -> int:
    """Coerce ``value`` to ``int``, raising ``ValueError`` naming ``field_name`` if it is None or invalid."""
    if value is None:
        raise ValueError(f"{field_name} must be provided")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise ValueError(f"{field_name} must be an integer") from exc


def coerce_float(value: Any, field_name: str) -> float:
    """Coerce ``value`` to ``float``, raising ``ValueError`` naming ``field_name`` if it is None or invalid."""
    if value is None:
        raise ValueError(f"{field_name} must be provided")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise ValueError(f"{field_name} must be a float") from exc


def coerce_optional_int(value: Any, field_name: str) -> int | None:
    """Coerce ``value`` to ``int`` or pass ``None`` through, raising ``ValueError`` naming ``field_name`` if invalid."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise ValueError(f"{field_name} must be an integer or null") from exc


def load_existing_meta(path: str) -> dict[str, Any]:
    """The ``__meta__`` of the result file at ``path`` (what the run that wrote it recorded), or ``{}`` when the file
    is absent or records none."""
    resolved = Path(substitute_root_path(path))
    if not resolved.exists():
        return {}
    with resolved.open("rb") as handle:
        payload = pickle.load(handle)
    meta = payload.get("__meta__") if isinstance(payload, Mapping) else None
    return dict(meta) if isinstance(meta, Mapping) else {}


def load_existing_results(path: str) -> Mapping[str, Sequence[Any]] | None:
    """Load a pickled results mapping for resume (stripping the ``__meta__`` key), or ``None`` if absent."""
    resolved = Path(substitute_root_path(path))
    if not resolved.exists():
        return None
    with resolved.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, Mapping):  # pragma: no cover - defensive
        raise ValueError("Stored evaluation results must be a mapping")
    if "__meta__" in payload:  # provenance is a non-list key; strip before the row-store sees it
        payload = {k: v for k, v in payload.items() if k != "__meta__"}
    return payload  # type: ignore[return-value]


__all__ = [
    "build_catalog_source",
    "build_model_adapter",
    "flash_ansr_settings",
    "resolve_simplipy_engine",
    "extract_run_section",
    "select_experiment",
    "merge_mappings",
    "coerce_int",
    "coerce_float",
    "coerce_optional_int",
    "load_existing_meta",
    "load_existing_results",
]
