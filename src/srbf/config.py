"""Config -> components for a `Benchmark` run.

This is the config layer `Benchmark.from_config` builds on: it parses a unified run config
(``run.data_source`` / ``run.model_adapter`` / ``run.runner``, with optional ``experiments``),
builds the ``CatalogSource`` (over a ``symbolic_data`` catalog) and the model adapter, and exposes the
resume/limit helpers. It replaces ``run_config.build_evaluation_run`` -- the orchestration (resume
math, completed no-op, build-source-then-adapter-LAST ordering) lives on ``Benchmark.from_config``;
here are the pure builders + parsing utilities it calls.

The data source is now ALWAYS a catalog (``symbolic_data``): the old ``type: skeleton_dataset`` /
``type: fastsrb`` split is gone (FastSRB is the ``fastsrb`` catalog; the v23 val set is the frozen
``v23-val`` catalog). Adapters no longer borrow a SimpliPy engine off a loaded dataset: each names its engine
(``simplipy_engine``), the engine the judge reads its answers with.

srbf never imports flash-ansr. A Flash-ANSR checkpoint runs as a worker (``type: flash_ansr_worker``) in an environment
of its own, which has the flash-ansr and SimpliPy the checkpoint needs.
"""
from __future__ import annotations

import importlib
import os
import copy
import pickle
from pathlib import Path
from typing import Any, Callable, Mapping, MutableMapping, Sequence, cast

from simplipy import SimpliPyEngine

from srbf.data_sources import CatalogSource, OrderSource
from srbf.fit_memory import CARD_MEMORY_GIB, FIT_MEMORY_GIB
from srbf.model_adapters import (
    BruteForceAdapter,
    E2EAdapter,
    LampleChartonAdapter,
    NeSymReSAdapter,
    OracleAdapter,
)
from srbf.model_pins import DEFAULT_PINS, check_model, resolve_pin
from srbf.subprocess_adapter import (BUILTIN_WORKERS, FIT_LIMIT_S, IDLE_S, OVERDUE_FACTOR, OVERDUE_FLOOR_S,
                                     SubprocessAdapter)
from srbf.paths import load_config, substitute_root_path


# ---------------------------------------------------------------------------
# Data source

def build_catalog_source(
    config: Mapping[str, Any],
    *,
    target_size: int | None,
    skip: int,
    shard: tuple[int, int] | None = None,
) -> CatalogSource | OrderSource:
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
          select:                     # optional, with draws only: read only the problems a file names (by eq_id)
            file: '{{ROOT}}/selections/problems.csv'
            sha256: <the file's sha256>   # srbf.data_sources.read_selection

    or, for a run that times a budget on the timing order of a suite (scripts/run_timing_ladder.py writes it)::

        data_source:
          timing_order: {file: ..., sha256: ...}   # the order (scripts/build_timing_order.py)
          plan: '{{ROOT}}/...'                     # the parts of the order to run (srbf.data_sources.write_plan)
          catalogs: {nguyen: {catalog: ..., sampling: ..., draws: ...}, ...}   # each catalog's data_source, as above

    ``target_size`` / ``skip`` are the resume-aware bounds the runner computes; they override any
    ``data_source.target_size`` here. ``shard`` = (index, count) keeps every count-th problem
    from index (``srbf run --shard``); a run on a timing order takes none, since its fits are timed one at a time.
    """
    if "timing_order" in config:
        if shard is not None:
            raise ValueError("a run on a timing order cannot be sharded: its fits are timed one at a time on one machine")
        return OrderSource.from_config(_substitute_root(config), skip=skip, target_size=target_size,
                                       source_of=lambda block: _catalog_source(block, target_size=None, skip=0))
    return _catalog_source(config, target_size=target_size, skip=skip, shard=shard)


def _catalog_source(config: Mapping[str, Any], *, target_size: int | None, skip: int,
                    shard: tuple[int, int] | None = None) -> CatalogSource:
    """The source of a ``data_source`` that names one catalog (:func:`build_catalog_source`)."""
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
        select=_select_config(config.get("select")),
    )


def _draws_config(value: Any) -> Any:
    """``data_source.draws`` with ``{{ROOT}}`` and ``~`` expanded in its root (other values pass to the reader's checks)."""
    if isinstance(value, Mapping) and isinstance(value.get("root"), str):
        return {**value, "root": os.path.expanduser(substitute_root_path(value["root"]))}
    return value


def _select_config(value: Any) -> Any:
    """``data_source.select`` with ``{{ROOT}}`` and ``~`` expanded in its file (other values pass to the reader's checks)."""
    if isinstance(value, Mapping) and isinstance(value.get("file"), str):
        return {**value, "file": os.path.expanduser(substitute_root_path(value["file"]))}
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
    """Build the model adapter for a ``model_adapter`` config, dispatching on its ``type`` field (required)."""
    if config.get("type") is None:
        raise ValueError("model_adapter.type is required: name the adapter, e.g. `type: pysr`, "
                         "`type: flash_ansr_worker` or `type: oracle` (docs/models.md)")
    declared = str(config["type"])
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
    retired = _RETIRED_ADAPTER_TYPES.get(declared.lower())
    if retired is not None:
        raise ValueError(f"model_adapter.type {declared.lower()!r} was removed: {retired}")
    builder = _ADAPTER_REGISTRY.get(declared.lower())
    if builder is None:
        raise ValueError(f"Unsupported model adapter type: {declared.lower()}; the built-in types are "
                         f"{', '.join(sorted(_ADAPTER_REGISTRY))}, and 'package.module:function' names a builder of your own")
    if declared.lower() not in SEEDED_ADAPTER_TYPES:
        refuse_seed_keys(config, adapter_name=declared.lower())
    return builder(config)


#: Keys that would seed a method. srbf seeds no method: each runs on its library's own default, as a user of the
#: library gets it (docs/models.md, Repeatability).
SEED_KEYS = frozenset({"seed", "random_state", "random_seed"})

#: The adapter types whose block may carry a seed, and why.
SEEDED_ADAPTER_TYPES = {
    "oracle": "the ground truth with its constants refitted; the frozen draws' acceptance (srbf.draw_acceptance) "
              "fits it from seeded starting values to check the data, and no protocol config gives it a seed",
    "lample_charton": "a sampling reference that no protocol config runs",
}


def seed_key_paths(block: Any, where: str = "model_adapter") -> list[str]:
    """Every place in a ``model_adapter`` block (its options, a side experiment's ``config``, anything nested) that
    holds one of :data:`SEED_KEYS`, as a dotted path."""
    if isinstance(block, Mapping):
        found = []
        for key, value in block.items():
            path = f"{where}.{key}"
            if str(key) in SEED_KEYS:
                found.append(path)
            found.extend(seed_key_paths(value, path))
        return found
    if isinstance(block, (list, tuple)):
        return [path for index, item in enumerate(block) for path in seed_key_paths(item, f"{where}[{index}]")]
    return []


def refuse_seed_keys(block: Mapping[str, Any], *, adapter_name: str) -> None:
    """Refuse a block that would seed its method: srbf seeds no method, and a config cannot make it."""
    found = seed_key_paths(block)
    if found:
        raise ValueError(f"{adapter_name}: srbf seeds no method, each runs on its library's own default "
                         f"(docs/models.md, Repeatability); remove {', '.join(found)}")


#: The srbf-spelled key (in a Flash-ANSR block or its evaluation config) that sets each field of flash-ansr's
#: ``RefineConfig``. A block's ``refine:`` mapping names the fields themselves.
_FLASH_ANSR_REFINE_KEYS = {"n_restarts": "n_restarts", "refiner_method": "method", "refiner_p0_noise": "p0_noise",
                           "refiner_p0_noise_kwargs": "p0_noise_kwargs", "refine_scope": "scope",
                           "prune_constant_budget": "prune_constant_budget", "refine_typed_spans": "typed_spans",
                           "constant_ladder": "constant_ladder", "numpy_errors": "numpy_errors"}


def _refine_mapping(config: Mapping[str, Any], eval_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """A Flash-ANSR block's ``refine:`` mapping: fields of flash-ansr's ``RefineConfig`` in flash-ansr's own spelling,
    forwarded to the worker as written, so a refiner option srbf has no key for reaches it unchanged. Empty for a block
    without one. A field the block also sets through srbf's key is refused by name, and so is the mapping in the
    evaluation config, where it would be read by nothing; a field the installed flash-ansr does not know is refused by
    flash-ansr when the worker loads the checkpoint."""
    where = "model_adapter (flash_ansr_worker)"
    if "refine" in eval_cfg:
        raise ValueError(f"{where}: `refine:` belongs in the model_adapter block itself, not in its evaluation config")
    block = config.get("refine")
    if block is None:
        return {}
    if not isinstance(block, Mapping):
        raise ValueError(f"{where}: `refine:` must be a mapping of flash-ansr's RefineConfig fields, got {block!r}")
    both = sorted(f"{key} and refine.{field}" for key, field in _FLASH_ANSR_REFINE_KEYS.items()
                  if field in block and (key in config or key in eval_cfg))
    if both:
        raise ValueError(f"{where}: a refiner field is set twice ({'; '.join(both)}); name each field once")
    return {str(field): value for field, value in block.items()}


def flash_ansr_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """A Flash-ANSR worker's block resolved into Flash-ANSR's policy, as plain data and without importing flash-ansr.

    Returns ``model_path`` (``{{ROOT}}`` replaced), ``generation`` (``method`` and ``kwargs``, the overrides merged and
    the emission format set where the block names one), ``refine`` (the block's ``refine:`` mapping over srbf's keys),
    ``compute`` (the keys of flash-ansr's config objects), ``ranking`` (the
    ``ranking:`` block, checked for its keys but not resolved), ``ranking_where`` (where the block came from, for
    messages), ``complexity`` and ``device`` (the device the worker moves the model to). The ``flash_ansr_worker`` type
    hands them to the worker, whose own flash-ansr resolves them."""
    model_path = config.get("model_path")
    eval_config_payload = config.get("evaluation_config")
    if model_path is None or eval_config_payload is None:
        raise ValueError("flash_ansr_worker requires model_path and evaluation_config")

    if isinstance(eval_config_payload, Mapping):
        eval_cfg = dict(eval_config_payload)
    else:
        eval_cfg = load_config(substitute_root_path(str(eval_config_payload)))
        refuse_seed_keys(eval_cfg, adapter_name=f"flash_ansr_worker, evaluation_config {eval_config_payload}")

    if "evaluation" in eval_cfg:
        eval_cfg = eval_cfg["evaluation"]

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
    # check the REQUIRED `ranking` block (resolved by the worker's flash-ansr when it loads the checkpoint).
    reject_retired_ranking_keys(config, where="model_adapter (flash_ansr_worker)",
                                retired=_RETIRED_FLASH_ANSR_RANKING_KEYS)
    reject_retired_ranking_keys(eval_cfg, where="model_adapter.evaluation_config (flash_ansr_worker)",
                                retired=_RETIRED_FLASH_ANSR_RANKING_KEYS)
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
    if method == "softmax_sampling" and config.get("emission") is not None:
        # The emission FORMAT is a sampling policy of the decoder (flash-ansr 0.17 to 0.20; 'fittable' spells the typed
        # literals and leaves every fittable constant to the refiner). Forwarded only when the block names it: a block
        # without the key, or with `emission: null` (which names none), leaves the installed flash-ansr's own default
        # in force ('fittable' in 0.17 to 0.20), and a flash-ansr that has no such option is never handed one.
        generation_kwargs.setdefault("emission", str(config["emission"]))
    generation: dict[str, Any] = {"method": method, "kwargs": generation_kwargs}
    # The training prior's held-out catalogs at the versions the checkpoint was trained with: the catalog beside the
    # checkpoint names them without a version, and an unversioned name reads whatever version is the newest today.
    holdout_pools = generation_section.get("holdout_pools")
    if holdout_pools is not None:
        if method != "prior_sampling":
            raise ValueError(f"generation_config.holdout_pools is for method: prior_sampling, not {method}")
        generation["holdout_pools"] = [str(pool) for pool in holdout_pools]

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
    refine.update(_refine_mapping(config, eval_cfg))

    compute = {
        "device": eval_cfg.get("device", config.get("device", "cpu")),
        # The constant fits' processes: an int, or "all" (and unset) = the CPUs the worker may run on, which the worker
        # resolves in its own process; never the library's default (flash-ansr 0.19: every core of the machine).
        "workers": config.get("refiner_workers", eval_cfg.get("refiner_workers")),
        # A persistent fork pool (forked pre-CUDA) lets the model overlap generation(N+1) with constant
        # refinement(N) inside its own per-problem inference. Self-degrades to fully-serial inference if
        # fork is unavailable or workers <= 1, so default-on is safe (quality unchanged). The benchmark
        # driver stays a plain serial loop regardless -- the overlap is the MODEL's, not ours.
        "persistent_pool": bool(config.get("persistent_refine_pool", eval_cfg.get("persistent_refine_pool", True))),
    }
    # The transformer's inference precision (flash-ansr 0.20: 'auto' = bf16 where the GPU has it natively, 'bf16',
    # 'fp32'). Forwarded only when the config names it, so a flash-ansr without the key keeps loading; either way the
    # precision in force is recorded with every result (the worker's `inference_precision`).
    precision = config.get("precision", eval_cfg.get("precision"))
    if precision is not None:
        compute["precision"] = str(precision)

    return {
        "model_path": substitute_root_path(str(model_path)),
        "generation": generation,
        "refine": refine,
        "compute": compute,
        "ranking": dict(ranking_block),
        "ranking_where": ranking_where,
        "complexity": config.get("complexity", eval_cfg.get("complexity", "none")),
        "device": config.get("device", eval_cfg.get("device", "cpu")),
    }


def _build_flash_ansr_worker_adapter(config: Mapping[str, Any]) -> SubprocessAdapter:
    """A Flash-ANSR checkpoint run by the shipped worker (``srbf/worker/models/flash_ansr_worker.py``) in the interpreter
    ``python`` names, the environment with the flash-ansr and SimpliPy the checkpoint needs; its answers are judged by
    srbf's ``simplipy_engine``. The block's Flash-ANSR keys are resolved by :func:`flash_ansr_settings`; the subprocess
    keys (``python``, ``env``, ``timeout``, ``worker_log``, ...) are every worker's. What needs a problem's ground truth
    on the method's side (``complexity: ground_truth``) is refused, since the ground truth never reaches a worker, and so
    is ``candidate_store_dir``: the run judges and stores a worker's candidates itself."""
    if not config.get("python"):
        raise ValueError("flash_ansr_worker requires 'python': the interpreter of the environment that has the "
                         "checkpoint's flash-ansr and SimpliPy")
    if config.get("candidate_store_dir") is not None:
        raise ValueError("flash_ansr_worker: candidate_store_dir is not a key of a worker; a worker's candidates are "
                         "judged and stored by the run (runner.candidates)")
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
        model_pin=resolve_pin(config.get("model")),
        model_location=settings["model_path"],
        **common,
    )


def _subprocess_common_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    """The keys every worker-backed adapter shares: where and how the worker process runs."""
    python = config.get("python")
    options = config.get("options") or {}
    if not isinstance(options, Mapping):
        raise ValueError("model_adapter.options must be a mapping of worker options")

    def number(key: str, default: float) -> float | None:      # absent: srbf's own; null: no such limit
        value = config.get(key, default)
        return None if value is None else coerce_float(value, f"model_adapter.{key}")

    env = config.get("env") or {}
    if not isinstance(env, Mapping):
        raise ValueError("model_adapter.env must be a mapping of environment variables")
    cwd = config.get("cwd")
    worker_log = config.get("worker_log")
    return dict(
        python=substitute_root_path(str(python)) if python else None,
        options=_substitute_root(dict(options)),
        timeout=number("timeout", FIT_LIMIT_S),
        startup_timeout=coerce_float(config.get("startup_timeout", 600), "model_adapter.startup_timeout"),
        env={str(k): substitute_root_path(str(v)) for k, v in env.items()},
        cwd=substitute_root_path(str(cwd)) if cwd else None,
        drop_unused_variables=False,   # accepted in configs, ignored (see SubprocessAdapter)
        max_restarts=coerce_int(config.get("max_restarts", 100), "model_adapter.max_restarts"),
        worker_log=substitute_root_path(str(worker_log)) if worker_log else None,
        hang_after_idle_s=number("hang_after_idle_s", IDLE_S),
        hang_idle_cpu_s=coerce_float(config.get("hang_idle_cpu_s", 1.0), "model_adapter.hang_idle_cpu_s"),
        fit_memory_gib=number("fit_memory_gib", FIT_MEMORY_GIB),
        card_memory_gib=number("card_memory_gib", CARD_MEMORY_GIB),
        hang_overdue_factor=number("hang_overdue_factor", OVERDUE_FACTOR),
        hang_overdue_floor_s=coerce_float(config.get("hang_overdue_floor_s", OVERDUE_FLOOR_S), "model_adapter.hang_overdue_floor_s"),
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
    common = _subprocess_common_kwargs(config)
    pin = resolve_pin(config.get("model"))
    location = common["options"].get("model_path")
    if pin is not None and location is None:
        raise ValueError("subprocess: 'model' pins the checkpoint the worker reads from options.model_path, and the "
                         "block gives no options.model_path")
    return SubprocessAdapter(
        worker=_resolve_worker_ref(worker),
        simplipy_engine=resolve_simplipy_engine(config, adapter_name="subprocess"),
        model_pin=pin,
        model_location=None if location is None else str(location),
        **common,
    )


def _build_pysr_adapter(config: Mapping[str, Any]) -> SubprocessAdapter:
    """The PySR baseline as a worker (``worker: pysr``, see srbf/worker/models/pysr_worker.py). The
    historical keys map onto the worker's options; ``python``, ``env``, ``timeout`` and
    ``worker_log`` place it in its own environment (see docs/models.md)."""
    if bool(config.get("use_mult_div_operators", False)):
        raise ValueError(
            "model_adapter.use_mult_div_operators: the hyper-operator families were "
            "removed (they existed only for parity with the pre-v24 flash-ansr "
            "vocabulary); PySR's operators are those of srbf/worker/srbf_worker_operators.py")
    # Panel/side-experiment knobs (docs/fairness.md): None/'best' = upstream defaults. Setting
    # maxsize or parsimony makes a config harness_tuned; headline baselines never set them.
    parsimony = config.get("parsimony")
    options = {
        "timeout_in_seconds": coerce_int(config.get("timeout_in_seconds", 86_400), "model_adapter.timeout_in_seconds"),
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
    eq_setting_path = config.get("eq_setting_path")
    config_path = config.get("config_path")
    weights_path = config.get("weights_path")
    simplipy_engine_path = config.get("simplipy_engine")
    if not all([eq_setting_path, config_path, weights_path, simplipy_engine_path]):
        raise ValueError("nesymres adapter requires eq_setting_path, config_path, weights_path, and simplipy_engine")

    beam_width = coerce_optional_int(config.get("beam_width"), "model_adapter.beam_width")
    n_restarts = coerce_optional_int(config.get("n_restarts"), "model_adapter.n_restarts")
    device = str(config.get("device", "cpu"))

    paths = {"eq_setting_path": substitute_root_path(str(eq_setting_path)),
             "config_path": substitute_root_path(str(config_path)),
             "weights_path": substitute_root_path(str(weights_path))}
    # The checkpoint is checked against its pin before it is loaded (srbf.model_pins; by default NeSymReS's published
    # 100M, srbf/models.json `nesymres/100M`): loading it unpickles the file, and a file that differs moves the answers.
    pin = resolve_pin(config.get("model"), default=DEFAULT_PINS["nesymres"])
    assert pin is not None
    checkpoint = pin.record(check_model(pin, list(paths.values())))

    from srbf.compat.nesymres import load_nesymres

    model, fitfunc = load_nesymres(
        **paths,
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
        checkpoint=checkpoint,
    )


def _build_e2e_adapter(config: Mapping[str, Any]) -> E2EAdapter:
    simplipy_engine = resolve_simplipy_engine(config, adapter_name="e2e")

    model_path = config.get("model_path")
    if model_path is None:
        raise ValueError("e2e adapter requires model_path")
    if "model_sha256" in config:
        raise ValueError("e2e: 'model_sha256' is not a key of this adapter; the checkpoint's pin is 'model': a pin of "
                         "srbf/models.json (default e2e/model1, the published model1.pt) or an inline pin "
                         "{files: {model1.pt: <sha256>}}")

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
        model=config.get("model"),
    )


def _build_lample_charton_adapter(config: Mapping[str, Any]) -> LampleChartonAdapter:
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
#: ``srbf.fit.RefineConfig`` field each refinement key sets.
_ORACLE_REFINE_KEYS = {"n_restarts": "n_restarts", "refiner_method": "method", "refiner_p0_noise": "p0_noise",
                       "refiner_p0_noise_kwargs": "p0_noise_kwargs", "refine_scope": "scope",
                       "refine_typed_spans": "typed_spans", "constant_ladder": "constant_ladder",
                       "numpy_errors": "numpy_errors"}
_ORACLE_KEYS = ("type", "config_provenance", "simplipy_engine", "ranking", "seed", *_ORACLE_REFINE_KEYS)


def _oracle_ranking(block: Mapping[str, Any], where: str) -> dict[str, Any]:
    """The oracle's ``ranking:`` block checked: the two-part code (``mode: mdl``), the one order its fitter has."""
    from srbf.oracle import two_part_ranking

    try:
        return two_part_ranking(block)
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from exc


def _build_oracle_adapter(config: Mapping[str, Any]) -> OracleAdapter:
    """The oracle (``srbf.oracle``): each problem's ground truth with its constants refitted by srbf's fitter
    (:mod:`srbf.fit`). Needs the engine (``simplipy_engine``) and the ranking (``ranking: {mode: mdl}``, the two-part
    code, the only one the oracle orders by); the refinement keys keep the spelling of a Flash-ANSR block and
    default to the fitter's values (8 restarts, ``curve_fit_lm``, N(0, 5^2) starting values, the fittable scope, the
    constant ladder)."""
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
        ranking=_oracle_ranking(block, where),
        seed=coerce_optional_int(config.get("seed"), "model_adapter.seed"),
    )


def _build_brute_force_adapter(config: Mapping[str, Any]) -> BruteForceAdapter:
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
#: at penalty 0.0 (`parsimony` was never read by the Flash-ANSR adapter at all; it is a PySR key).
#: Refuse them loudly instead. The refiner baselines (lample_charton, brute_force) keep their own
#: `node_penalty` / `constants_penalty` / `likelihood_penalty` knobs; only the two never-read
#: spellings are retired there.
_RETIRED_BASELINE_RANKING_KEYS = {
    "length_penalty": "node_penalty",
    "parsimony": "node_penalty",
}
#: On a Flash-ANSR worker (and the oracle) every loose penalty is retired: the ranking is the `ranking:` block.
_RETIRED_FLASH_ANSR_RANKING_KEYS = {
    "length_penalty": "ranking.weights.n_nodes (with ranking.mode: weighted)",
    "parsimony": "ranking.weights.n_nodes (with ranking.mode: weighted)",
    "node_penalty": "ranking.weights.n_nodes (with ranking.mode: weighted)",
    "constants_penalty": "ranking.weights.n_constants (with ranking.mode: weighted)",
    "likelihood_penalty": "ranking.weights.neg_log_prob (with ranking.mode: weighted)",
    "mdl_penalty": "ranking.mdl_strength (with ranking.mode: mdl)",
}

#: The keys a Flash-ANSR `ranking:` block may carry. `mode` is required. srbf checks the keys only; the worker's
#: flash-ansr resolves the block when it loads the checkpoint, and refuses a value it does not know.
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


def ranking_block_of(config: Mapping[str, Any], eval_cfg: Mapping[str, Any]) -> tuple[Mapping[str, Any], str]:
    """The ``ranking:`` block of a Flash-ANSR worker and where it was found, checked for its keys: the adapter's block,
    else the evaluation config's (the adapter's REPLACES the evaluation config's outright, no merge); retired and
    unknown keys raise, ``mode`` is required. The block is required, not defaulted: a run must say how it ranks."""
    if "ranking" in config:
        block, where = config["ranking"], "model_adapter.ranking"
    elif "ranking" in eval_cfg:
        block, where = eval_cfg["ranking"], "model_adapter.evaluation_config.ranking"
    else:
        raise ValueError(
            "model_adapter.ranking is required for a Flash-ANSR worker and neither the adapter nor "
            "its evaluation_config carries one. State the candidate ranking, e.g. "
            "`ranking: {mode: mdl}` (the library default: the two-part code, (N/2) log2 FVU + the refined "
            "expression's description length in bits), `ranking: {mode: weighted, weights: {n_nodes: 0.05}}` "
            "(the pre-0.14 length penalty) or `ranking: {mode: pareto, metrics: [fvu, n_nodes]}`. "
            "The historical effective value of every srbf Flash-ANSR run before the block was penalty 0.0.")
    if not isinstance(block, Mapping):
        raise ValueError(f"{where} must be a mapping; got {type(block).__name__}")
    reject_retired_ranking_keys(block, where=where, retired=_RETIRED_FLASH_ANSR_RANKING_KEYS)
    unknown = sorted(set(block) - set(_RANKING_BLOCK_KEYS))
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}; allowed: {list(_RANKING_BLOCK_KEYS)}")
    if "mode" not in block:
        raise ValueError(f"{where}: 'mode' is required (one of mdl, weighted, pareto)")
    return block, where


def resolve_simplipy_engine(config: Mapping[str, Any], *, adapter_name: str) -> SimpliPyEngine:
    """Load the adapter's SimpliPy engine from an explicit ``model_adapter.simplipy_engine`` path.

    There is no dataset to borrow an engine from (the data source is a catalog), so every adapter that judges
    expressions sets ``simplipy_engine`` explicitly.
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


_ADAPTER_REGISTRY: dict[str, AdapterBuilder] = {
    "flash_ansr_worker": _build_flash_ansr_worker_adapter,
    "pysr": _build_pysr_adapter,
    "subprocess": _build_subprocess_adapter,
    "nesymres": _build_nesymres_adapter,
    "lample_charton": _build_lample_charton_adapter,
    "brute_force": _build_brute_force_adapter,
    "e2e": _build_e2e_adapter,
    "oracle": _build_oracle_adapter,
}

#: Adapter types srbf no longer has, and how to say the same run now.
_RETIRED_ADAPTER_TYPES = {
    "flash_ansr": ("srbf no longer imports flash-ansr. Run the checkpoint in an environment of its own: set "
                   "`type: flash_ansr_worker` and `python:` to that environment's interpreter "
                   "(scripts/envs/build_flash_ansr_env.sh builds one); the rest of the block stays as it is "
                   "(docs/models.md)"),
    "flash_ansr_hybrid": ("srbf no longer imports flash-ansr, and the hybrid has no worker; run it with "
                          "flash-ansr's own `flash_ansr.hybrid`"),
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
