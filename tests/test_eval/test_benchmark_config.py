"""Benchmark.from_config: config -> components, resume math, completed no-op, adapter builders.

Hermetic -- the source/adapter builders are monkeypatched (or fed fakes), so no HF download, no
model load. This is the 0.5.0 replacement for the old run_config.build_evaluation_run tests; the
old `type: skeleton_dataset`/`type: fastsrb`/skeleton-pin behaviours are gone (the data source is a
`symbolic_data` catalog now), so only the still-relevant behaviours are ported.
"""
import hashlib
import pickle
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from srbf.benchmark import Benchmark
from srbf.provenance import run_record, run_settings
from srbf.result_checks import OtherRun
from srbf import config as run_config


def _write_results(path, length: int, **payload: Any) -> None:
    payload.update(expression=list(range(length)), y_pred=list(range(length)))
    with path.open("wb") as handle:
        pickle.dump(payload, handle)


# --- resume / completed / remaining math -------------------------------------------------

def test_from_config_short_circuits_when_limit_completed(tmp_path, monkeypatch):
    results_path = tmp_path / "existing.pkl"
    _write_results(results_path, length=3)

    flags = {"data": False, "adapter": False}

    def fake_build_catalog_source(*args, **kwargs):  # pragma: no cover - must NOT run when complete
        flags["data"] = True
        return object()

    def fake_build_model_adapter(*args, **kwargs):  # pragma: no cover - must NOT run when complete
        flags["adapter"] = True
        return object()

    monkeypatch.setattr(run_config, "build_catalog_source", fake_build_catalog_source)
    monkeypatch.setattr(run_config, "build_model_adapter", fake_build_model_adapter)

    bench = Benchmark.from_config(
        {
            "run": {
                "data_source": {"catalog": "v23-val"},
                "model_adapter": {"type": "flash_ansr_worker"},
                "runner": {"limit": 3, "output": str(results_path), "resume": True},
            }
        }
    )

    assert bench.completed is True
    assert bench.source is None and bench.model_adapter is None
    assert bench.existing_results == 3
    assert flags == {"data": False, "adapter": False}  # neither builder ran (no model load on a done run)


def test_from_config_builds_with_remaining(tmp_path, monkeypatch):
    results_path = tmp_path / "partial.pkl"
    _write_results(results_path, length=2)

    fake_source = object()
    fake_adapter = object()
    captured: dict[str, Any] = {}

    def fake_build_catalog_source(config, *, target_size, skip):
        captured["data_cfg"] = config
        captured["target_size"] = target_size
        captured["skip"] = skip
        return fake_source

    def fake_build_model_adapter(config):
        captured["adapter_cfg"] = config
        return fake_adapter

    monkeypatch.setattr(run_config, "build_catalog_source", fake_build_catalog_source)
    monkeypatch.setattr(run_config, "build_model_adapter", fake_build_model_adapter)

    bench = Benchmark.from_config(
        {
            "run": {
                "data_source": {"catalog": "v23-val", "target_size": 99},
                "model_adapter": {"type": "flash_ansr_worker", "extra": True},
                "runner": {"limit": 5, "save_every": 2, "output": str(results_path), "resume": True},
            }
        }
    )

    assert bench.completed is False
    assert bench.limit == 3                      # runner.limit (5) wins over data_source.target_size; 5 - 2 existing
    assert bench.save_every == 2
    assert bench.total_limit == 5
    assert bench.source is fake_source and bench.model_adapter is fake_adapter
    assert bench.result_store.size == 2
    assert captured["target_size"] == 3 and captured["skip"] == 2
    assert captured["adapter_cfg"]["extra"] is True


def test_from_config_infers_remaining_from_size_hint(tmp_path, monkeypatch):
    results_path = tmp_path / "partial.pkl"
    _write_results(results_path, length=4)

    class DummySource:
        def __init__(self, pending):
            self._pending = pending

        def size_hint(self):
            return self._pending

    captured: dict[str, Any] = {}

    def fake_build_catalog_source(config, *, target_size, skip):
        captured["target_size"] = target_size
        captured["skip"] = skip
        return DummySource(2)   # 2 problems remain in the (frozen) catalog after skip

    monkeypatch.setattr(run_config, "build_catalog_source", fake_build_catalog_source)
    monkeypatch.setattr(run_config, "build_model_adapter", lambda config: object())

    bench = Benchmark.from_config(
        {
            "run": {
                "data_source": {"catalog": "v23-val"},     # no target_size; no runner.limit
                "model_adapter": {"type": "flash_ansr_worker"},
                "runner": {"output": str(results_path), "resume": True},
            }
        }
    )

    assert bench.completed is False
    assert bench.total_limit == 6                # existing 4 + pending 2
    assert bench.limit == 2                       # remaining inferred from size_hint
    assert captured["target_size"] is None and captured["skip"] == 4


def test_from_config_completed_when_size_hint_exhausted(tmp_path, monkeypatch):
    results_path = tmp_path / "existing.pkl"
    _write_results(results_path, length=6)

    adapter_built = {"flag": False}

    def fake_build_catalog_source(config, *, target_size, skip):
        return SimpleNamespace(size_hint=lambda: 0)  # nothing left after skip

    def fake_build_model_adapter(config):  # pragma: no cover - must NOT run
        adapter_built["flag"] = True
        return object()

    monkeypatch.setattr(run_config, "build_catalog_source", fake_build_catalog_source)
    monkeypatch.setattr(run_config, "build_model_adapter", fake_build_model_adapter)

    bench = Benchmark.from_config(
        {
            "run": {
                "data_source": {"catalog": "v23-val"},
                "model_adapter": {"type": "flash_ansr_worker"},
                "runner": {"output": str(results_path), "resume": True},
            }
        }
    )

    assert bench.completed is True
    assert adapter_built["flag"] is False        # model not loaded once the source is exhausted


def test_completed_benchmark_run_is_a_noop(tmp_path, monkeypatch):
    from srbf.subprocess_adapter import BUILTIN_WORKERS

    results_path = tmp_path / "existing.pkl"
    worker = hashlib.sha256(BUILTIN_WORKERS["flash_ansr"].read_bytes()).hexdigest()
    run = {"data_source": {"catalog": "v23-val"}, "model_adapter": {"type": "flash_ansr_worker"},
           "runner": {"limit": 3, "output": str(results_path), "resume": True}}
    meta = {"worker": {"worker_sha256": worker}, "run": run_record(run_settings(run))}      # this config's worker and run
    _write_results(results_path, length=3, __meta__=meta)
    monkeypatch.setattr(run_config, "build_catalog_source", lambda *a, **k: object())
    monkeypatch.setattr(run_config, "build_model_adapter", lambda *a, **k: object())

    snapshot = Benchmark.from_config({"run": run}).run(verbose=False, progress=False)
    assert snapshot["expression"] == list(range(3))  # the loaded results, unchanged

    del meta["run"]                                  # a file that does not say which run wrote it is nobody's result
    _write_results(results_path, length=3, __meta__=meta)
    with pytest.raises(OtherRun, match="--allow-differing run.sha256"):
        Benchmark.from_config({"run": run}).run(verbose=False, progress=False)
    allowed = Benchmark.from_config({"run": run}, allow_differing=["run.sha256"]).run(verbose=False, progress=False)
    assert allowed["expression"] == list(range(3))


# --- experiment selection ----------------------------------------------------------------

def test_from_config_selects_named_experiment(monkeypatch):
    captured: dict[str, Any] = {}

    def fake_build_catalog_source(config, *, target_size, skip):
        captured["data_cfg"] = config
        return object()

    def fake_build_model_adapter(config):
        captured["adapter_cfg"] = config
        return object()

    monkeypatch.setattr(run_config, "build_catalog_source", fake_build_catalog_source)
    monkeypatch.setattr(run_config, "build_model_adapter", fake_build_model_adapter)

    bench = Benchmark.from_config(
        {
            "default_experiment": "fast",
            "experiments": {
                "fast": {"run": {"data_source": {"catalog": "cat_a", "target_size": 5},
                                 "model_adapter": {"type": "flash_ansr_worker", "alpha": 1},
                                 "runner": {"limit": 2}}},
                "slow": {"run": {"data_source": {"catalog": "cat_b"}, "model_adapter": {"type": "flash_ansr_worker"}}},
            },
        },
        experiment="fast",
    )

    assert bench.source is not None
    assert captured["data_cfg"]["catalog"] == "cat_a"
    assert captured["adapter_cfg"]["alpha"] == 1


def test_every_shard_writes_its_own_logs(tmp_path, monkeypatch):
    """Shards run at the same time, often on different nodes: a worker or hang log they shared would be written by all."""
    built: list[dict[str, Any]] = []
    monkeypatch.setattr(run_config, "build_catalog_source", lambda *args, **kwargs: object())
    monkeypatch.setattr(run_config, "build_model_adapter", lambda config: built.append(dict(config)) or object())
    block = {"type": "flash_ansr_worker", "worker_log": "logs/choices_8.worker.log", "hang_log": "logs/choices_8.hangs.jsonl"}
    config = {"run": {"data_source": {"catalog": "v23-val", "target_size": 9}, "model_adapter": block,
                      "runner": {"output": str(tmp_path / "choices_8.pkl")}}}

    runs = [Benchmark.from_config(config, shard=shard) for shard in ((0, 2), (1, 2), None)]
    first, second, unsharded = built
    assert first == {**block, "worker_log": "logs/choices_8.worker.shard-0-of-2.log",
                     "hang_log": "logs/choices_8.hangs.shard-0-of-2.jsonl"}
    assert not {first["worker_log"], first["hang_log"]} & {second["worker_log"], second["hang_log"]}
    assert unsharded == block
    # what the shards record of their configuration stays the run's own, so that they merge as one run
    assert all(run.run_section["model_adapter"] == block for run in runs)

    Benchmark.from_config({"run": {**config["run"], "model_adapter": {"type": "flash_ansr_worker", "worker_log": None}}}, shard=(0, 2))
    assert built[-1] == {"type": "flash_ansr_worker", "worker_log": None}      # a log that is off stays off


def test_from_config_requires_experiment_name():
    with pytest.raises(ValueError):
        Benchmark.from_config(
            {"experiments": {"only": {"run": {"data_source": {"catalog": "cat_a"},
                                              "model_adapter": {"type": "flash_ansr_worker"}}}}}
        )


# --- adapter builders (config.py) --------------------------------------------------------

def _worker(monkeypatch, **block):
    """A Flash-ANSR worker adapter built from ``block`` (no engine download, no worker started: the adapter only
    holds the options it will hand the worker)."""
    monkeypatch.setattr(run_config, "resolve_simplipy_engine", lambda cfg, adapter_name: object())
    return run_config.build_model_adapter({"type": "flash_ansr_worker", "python": "/env/bin/python", **block})


def test_build_flash_ansr_worker_generation_overrides(tmp_path, monkeypatch):
    eval_cfg = {"evaluation": {
        "n_restarts": 1, "refiner_method": "curve_fit_lm", "refiner_p0_noise": "normal",
        "refiner_p0_noise_kwargs": {"loc": 0.0, "scale": 1.0},
        "ranking": {"mode": "weighted", "weights": {"n_nodes": 0.2, "n_constants": 0.01}},
        "device": "cuda", "refiner_workers": None,
        "generation_config": {"method": "softmax_sampling", "kwargs": {"draws": 8, "max_len": 16}}}}
    eval_path = tmp_path / "evaluation.yaml"
    with eval_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(eval_cfg, handle)

    adapter = _worker(monkeypatch, model_path=str(tmp_path), evaluation_config=str(eval_path),
                      generation_overrides={"kwargs": {"draws": 2}})

    # the block names no emission, so none is sent (the worker's flash-ansr keeps its own default)
    assert adapter.options["generation"] == {"method": "softmax_sampling", "kwargs": {"draws": 2, "max_len": 16}}
    # the ranking block reaches the worker as written; the worker's flash-ansr resolves it when it loads the model
    assert adapter.options["ranking"] == {"mode": "weighted", "weights": {"n_nodes": 0.2, "n_constants": 0.01}}


def test_a_block_that_would_seed_its_method_is_refused(monkeypatch):
    """srbf seeds no method: a seed key anywhere in a block (the block, its options, a side experiment's config) is
    refused, for every adapter type but the two that name why they take one."""
    inline_cfg = {"n_restarts": 2, "refiner_method": "curve_fit_lm", "refiner_p0_noise": "normal",
                  "ranking": {"mode": "mdl"}, "generation_config": {"method": "softmax_sampling", "kwargs": {"draws": 4}}}
    block = {"model_path": "./m", "evaluation_config": inline_cfg}
    assert "seed" not in _worker(monkeypatch, **block).options
    for extra, where in (({"seed": 5}, "model_adapter.seed"), ({"options": {"seed": 5}}, "model_adapter.options.seed"),
                         ({"options": {"config": {"random_state": 1}}}, "model_adapter.options.config.random_state")):
        with pytest.raises(ValueError, match=f"srbf seeds no method.*remove {where}$"):
            _worker(monkeypatch, **block, **extra)
    for kind in ("subprocess", "pysr", "e2e", "nesymres"):
        with pytest.raises(ValueError, match="srbf seeds no method"):
            run_config.build_model_adapter({"type": kind, "options": {"random_seed": 3}})
    from srbf.config import SEEDED_ADAPTER_TYPES, seed_key_paths
    assert set(SEEDED_ADAPTER_TYPES) == {"oracle", "lample_charton"}
    assert seed_key_paths({"a": [{"seed": 1}], "random_state": 0}) == ["model_adapter.a[0].seed", "model_adapter.random_state"]


def test_build_flash_ansr_worker_inline_evaluation_config(monkeypatch):
    inline_cfg = {
        "n_restarts": 2, "refiner_method": "curve_fit_lm", "refiner_p0_noise": "normal",
        "refiner_p0_noise_kwargs": {"loc": 0.0, "scale": 1.0},
        "ranking": {"mode": "weighted", "weights": {"n_nodes": 0.15}}, "device": "cuda",
        "generation_config": {"method": "softmax_sampling", "kwargs": {"draws": 4, "max_len": 16}}}

    adapter = _worker(monkeypatch, model_path="./models/v23", evaluation_config=inline_cfg,
                      complexity="none", device="cuda")

    assert adapter.options["generation"]["kwargs"]["draws"] == 4
    assert adapter.options["refine"]["n_restarts"] == 2
    assert adapter.options["ranking"] == {"mode": "weighted", "weights": {"n_nodes": 0.15}}
    assert adapter.options["device"] == "cuda" and adapter.options["complexity"] == "none"


def _inline_eval_cfg(**extra):
    cfg = {"n_restarts": 2, "refiner_method": "curve_fit_lm", "refiner_p0_noise": "normal",
           "refiner_p0_noise_kwargs": {"loc": 0.0, "scale": 1.0}, "device": "cpu",
           "generation_config": {"method": "softmax_sampling", "kwargs": {"draws": 4, "max_len": 16}}}
    cfg.update(extra)
    return cfg


def test_a_settings_file_that_would_seed_its_method_is_refused(monkeypatch, tmp_path):
    """``evaluation_config`` may be a file, whose keys are read as the block's own are."""
    settings = {"n_restarts": 2, "refiner_method": "curve_fit_lm", "refiner_p0_noise": "normal", "ranking": {"mode": "mdl"},
                "generation_config": {"method": "softmax_sampling", "kwargs": {"draws": 4}}}
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(settings))
    assert _worker(monkeypatch, model_path="./m", evaluation_config=str(path)).options["generation"]["kwargs"]["draws"] == 4
    settings["generation_config"]["kwargs"]["seed"] = 7
    path.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError, match="settings.yaml: srbf seeds no method.*generation_config.kwargs.seed$"):
        _worker(monkeypatch, model_path="./m", evaluation_config=str(path))


def test_flash_ansr_ranking_block_is_required(monkeypatch):
    with pytest.raises(ValueError, match="model_adapter.ranking is required"):
        _worker(monkeypatch, model_path="./m", evaluation_config=_inline_eval_cfg())


@pytest.mark.parametrize("dead", ["parsimony", "length_penalty", "node_penalty", "constants_penalty",
                                  "likelihood_penalty", "mdl_penalty"])
@pytest.mark.parametrize("layer", ["adapter", "evaluation_config", "ranking"])
def test_flash_ansr_loose_penalties_raise_at_every_layer(monkeypatch, dead, layer):
    """The historical doctrine configs set `parsimony: 0.05` INSIDE the evaluation config while the
    adapter read another key: every run ranked at 0.0. Every loose penalty now raises wherever it sits."""
    block = {"model_path": "./m", "evaluation_config": _inline_eval_cfg(ranking={"mode": "mdl"})}
    if layer == "adapter":
        block[dead] = 0.05
    elif layer == "evaluation_config":
        block["evaluation_config"][dead] = 0.05
    else:
        block["ranking"] = {"mode": "mdl", dead: 0.05}
    with pytest.raises(ValueError, match=dead):
        _worker(monkeypatch, **block)


def test_flash_ansr_adapter_ranking_block_replaces_the_evaluation_configs(monkeypatch):
    adapter = _worker(monkeypatch, model_path="./m",
                      evaluation_config=_inline_eval_cfg(ranking={"mode": "weighted", "weights": {"n_nodes": 0.05}}),
                      ranking={"mode": "pareto", "metrics": ["fvu", "mdl"], "tie_break": "n_nodes"})
    assert adapter.options["ranking"] == {"mode": "pareto", "metrics": ["fvu", "mdl"], "tie_break": "n_nodes"}


def test_flash_ansr_ranking_block_is_strict(monkeypatch):
    """srbf checks the block's keys; the values (which knob belongs to which mode, a strength that is not a number)
    are the worker's flash-ansr's to check, when it loads the checkpoint."""
    base = {"model_path": "./m", "evaluation_config": _inline_eval_cfg()}
    with pytest.raises(ValueError, match="unknown keys"):
        _worker(monkeypatch, **base, ranking={"mode": "mdl", "strength": 1e-3})
    with pytest.raises(ValueError, match="'mode' is required"):
        _worker(monkeypatch, **base, ranking={"mdl_strength": 1e-3})
    with pytest.raises(ValueError, match="must be a mapping"):
        _worker(monkeypatch, **base, ranking="mdl")


def test_build_pysr_adapter_requires_explicit_engine(monkeypatch):
    class DummyEngineLoader:
        @staticmethod
        def load(path, install=True):
            return SimpleNamespace(name="engine", path=path)

    class DummyAdapter:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(run_config, "SimpliPyEngine", DummyEngineLoader)
    monkeypatch.setattr(run_config, "SubprocessAdapter", DummyAdapter)

    adapter = run_config.build_model_adapter({"type": "pysr", "niterations": 2, "simplipy_engine": "dev_7-3"})
    assert isinstance(adapter, DummyAdapter)
    assert adapter.kwargs["simplipy_engine"].path == "dev_7-3"

    with pytest.raises(ValueError):  # no dataset to borrow an engine from anymore -> must be explicit
        run_config.build_model_adapter({"type": "pysr", "niterations": 1})


def test_build_pysr_adapter_panel_knobs_and_defaults(monkeypatch):
    # type: pysr builds the worker-backed adapter; the historical keys land in its options.
    class DummyEngineLoader:
        @staticmethod
        def load(path, install=True):
            return SimpleNamespace(name="engine", path=path)

    class DummyAdapter:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(run_config, "SimpliPyEngine", DummyEngineLoader)
    monkeypatch.setattr(run_config, "SubprocessAdapter", DummyAdapter)

    # defaults: upstream everything (None/None/'best'), warmup on
    plain = run_config.build_model_adapter({"type": "pysr", "niterations": 2, "simplipy_engine": "dev_7-3"})
    assert plain.kwargs["options"]["maxsize"] is None
    assert plain.kwargs["options"]["parsimony"] is None
    assert plain.kwargs["options"]["model_selection"] == "best"
    assert plain.kwargs["options"]["warmup"] is True

    # panel knobs plumbed through; parsimony coerced to float
    panel = run_config.build_model_adapter({
        "type": "pysr", "niterations": 2, "simplipy_engine": "dev_7-3",
        "maxsize": 45, "parsimony": "0.0032", "model_selection": "accuracy", "warmup": False,
    })
    assert panel.kwargs["options"]["maxsize"] == 45
    assert panel.kwargs["options"]["parsimony"] == 0.0032
    assert panel.kwargs["options"]["model_selection"] == "accuracy"
    assert panel.kwargs["options"]["warmup"] is False

    with pytest.raises(ValueError, match="model_adapter.parsimony"):
        run_config.build_model_adapter({
            "type": "pysr", "niterations": 2, "simplipy_engine": "dev_7-3", "parsimony": "high",
        })


# --- end-to-end wiring smoke -------------------------------------------------------------

def test_from_config_end_to_end_through_catalog_source(monkeypatch):
    """The one smoke exercising the REAL chain build_catalog_source -> CatalogSource.from_catalog ->
    ProblemSource -> Benchmark.run -> store (build_catalog_source NOT mocked; only the model adapter
    is faked, since a real one needs a model and its environment). Catches any schema mismatch in the
    `{catalog, sampling, holdouts}` wrapping that the mocked from_config tests structurally cannot.

    Hermetic via a FROZEN in-memory catalog (no HF, no skeleton realization): freeze 3 inline problems
    into a ProblemCatalog and feed it as the data_source `catalog:`.
    """
    import numpy as np
    from symbolic_data import Problem, ProblemSource

    def _p(i: int) -> Problem:
        x = np.arange(8, dtype=np.float64).reshape(8, 1)
        y = (x * i).astype(np.float64)
        return Problem(
            x_support=x, y_support=y, y_support_noisy=y.copy(),
            x_validation=x[:2], y_validation=y[:2], y_validation_noisy=y[:2].copy(),
            skeleton=["*", "x1", "c"], expression=["*", "x1", str(i)], constants=[float(i)],
            variables=["x1"], complexity=3, eq_id=f"E{i}",
        )

    catalog = ProblemSource({"problems": [_p(i).to_dict() for i in (1, 2, 3)]}).to_catalog(name="smoke")

    class _FakeAdapter:
        def prepare(self, *, data_source=None):
            return None

        def evaluate_sample(self, sample):
            return {**sample.clone_metadata(), "prediction_success": True}

    monkeypatch.setattr(run_config, "build_model_adapter", lambda cfg: _FakeAdapter())

    bench = Benchmark.from_config({
        "run": {
            "data_source": {"catalog": catalog},
            "model_adapter": {"type": "flash_ansr_worker"},
            "runner": {},
        }
    })
    snapshot = bench.run(verbose=False, progress=False)
    assert bench.result_store.size == 3
    assert snapshot["prediction_success"] == [True, True, True]
    assert sorted(snapshot["benchmark_eq_id"]) == ["E1", "E2", "E3"]


# --- config_provenance: validation, capture, persistence into __meta__ -------------------

def test_coerce_config_provenance_accepts_labels_and_defaults():
    for value in run_config.CONFIG_PROVENANCE_VALUES:
        assert run_config.coerce_config_provenance(value) == value
    assert run_config.coerce_config_provenance(None) == "harness_tuned"
    with pytest.raises(ValueError, match="model_adapter.config_provenance"):
        run_config.coerce_config_provenance("tuned")
    with pytest.raises(ValueError, match="upstream_default"):
        run_config.coerce_config_provenance(True)


def test_from_config_captures_and_validates_config_provenance(tmp_path, monkeypatch):
    results_path = tmp_path / "existing.pkl"
    _write_results(results_path, length=3)
    base = {
        "run": {
            "data_source": {"catalog": "v23-val"},
            "model_adapter": {"type": "flash_ansr_worker", "config_provenance": "upstream_default"},
            "runner": {"limit": 3, "output": str(results_path), "resume": True},
        }
    }
    # captured even on the completed short-circuit (the adapter builder never runs there)
    bench = Benchmark.from_config(base)
    assert bench.completed is True
    assert bench.config_provenance == "upstream_default"
    # and an invalid label surfaces on that same path
    bad = {"run": {**base["run"], "model_adapter": {"type": "flash_ansr_worker", "config_provenance": "best"}}}
    with pytest.raises(ValueError, match="config_provenance"):
        Benchmark.from_config(bad)


def test_run_persists_config_provenance_into_meta(tmp_path, monkeypatch):
    import numpy as np
    from symbolic_data import Problem, ProblemSource

    x = np.arange(8, dtype=np.float64).reshape(8, 1)
    y = x.astype(np.float64)
    problem = Problem(
        x_support=x, y_support=y, y_support_noisy=y.copy(),
        x_validation=x[:2], y_validation=y[:2], y_validation_noisy=y[:2].copy(),
        skeleton=["x1"], expression=["x1"], constants=[],
        variables=["x1"], complexity=1, eq_id="E1",
    )
    catalog = ProblemSource({"problems": [problem.to_dict()]}).to_catalog(name="meta-smoke")

    class _FakeAdapter:
        def evaluate_sample(self, sample):
            return {**sample.clone_metadata(), "prediction_success": True}

    monkeypatch.setattr(run_config, "build_model_adapter", lambda cfg: _FakeAdapter())
    out = tmp_path / "run.pkl"
    bench = Benchmark.from_config({
        "run": {
            "data_source": {"catalog": catalog},
            "model_adapter": {"type": "flash_ansr_worker", "config_provenance": "author_blessed"},
            "runner": {"output": str(out), "candidates": False},
        }
    })
    caller_meta = {"config_provenance": "harness_tuned", "extra": "kept"}
    bench.run(verbose=False, progress=False, meta=caller_meta)
    with out.open("rb") as handle:
        snapshot = pickle.load(handle)
    # the declared label wins over the caller-supplied duplicate; other meta keys survive;
    # the caller's dict is not mutated
    assert snapshot["__meta__"]["config_provenance"] == "author_blessed"
    assert snapshot["__meta__"]["extra"] == "kept"
    assert caller_meta == {"config_provenance": "harness_tuned", "extra": "kept"}

    # the library path (direct construction, no from_config): a caller-supplied meta label is
    # validated and respected; with no label anywhere the conservative default lands
    from srbf.data_sources import CatalogSource
    out2 = tmp_path / "run2.pkl"
    bench2 = Benchmark(CatalogSource.from_catalog(catalog), _FakeAdapter(), candidates=False)
    bench2.run(verbose=False, progress=False, output_path=str(out2), save_every=1,
               meta={"config_provenance": "upstream_default"})
    with out2.open("rb") as handle:
        assert pickle.load(handle)["__meta__"]["config_provenance"] == "upstream_default"
    bench3 = Benchmark(CatalogSource.from_catalog(catalog), _FakeAdapter())
    with pytest.raises(ValueError, match="config_provenance"):
        bench3.run(verbose=False, progress=False, meta={"config_provenance": "best"})


# --- runs_from_config: experiments map + inline !sweep -----------------------------------

def test_runs_from_config_expands_named_sweep(monkeypatch):
    from srbf.sweep import Sweep
    captured: list[dict[str, Any]] = []

    def fake_src(cfg, *, target_size, skip):
        captured.append(cfg)
        return SimpleNamespace(size_hint=lambda: 4)

    monkeypatch.setattr(run_config, "build_catalog_source", fake_src)
    monkeypatch.setattr(run_config, "build_model_adapter", lambda cfg: object())

    cfg = {"run": {
        "data_source": {"catalog": "v23-val", "problems_per_expression": Sweep([10, 5], name="L")},
        "model_adapter": {"type": "flash_ansr_worker", "draws": Sweep([16, 256], name="L")},
        "runner": {},
    }}
    benches = Benchmark.runs_from_config(cfg)
    assert len(benches) == 2                                  # zipped on "L", not a 2x2 grid
    assert [c["problems_per_expression"] for c in captured] == [10, 5]   # matched to the rung

    # --sweep-filter selects one rung, named by its budget (draws), not by the first-declared member of the axis
    one = Benchmark.runs_from_config(cfg, sweep_filter={"L": 256})
    assert len(one) == 1 and one[0].label == {"L": 256}
    # a filter that matches no rung is an error naming the rungs, never zero runs
    from srbf.sweep import SweepFilterError
    with pytest.raises(SweepFilterError, match=r"--sweep-filter L=5 matches no rung; the rungs are L=16, 256"):
        Benchmark.runs_from_config(cfg, sweep_filter={"L": 5})
    with pytest.raises(SweepFilterError, match="ladder=16 matches no rung"):
        Benchmark.runs_from_config(cfg, sweep_filter={"ladder": 16})       # an axis the config does not have
    assert len(Benchmark.runs_from_config(cfg, sweep_filter=None)) == 2   # no filter: every rung


def test_runs_from_config_expands_experiments(monkeypatch):
    monkeypatch.setattr(run_config, "build_catalog_source",
                        lambda cfg, *, target_size, skip: SimpleNamespace(size_hint=lambda: 3))
    monkeypatch.setattr(run_config, "build_model_adapter", lambda cfg: object())

    cfg = {"experiments": {
        "a": {"run": {"data_source": {"catalog": "v23-val"}, "model_adapter": {"type": "flash_ansr_worker"}, "runner": {}}},
        "b": {"run": {"data_source": {"catalog": "fastsrb"}, "model_adapter": {"type": "flash_ansr_worker"}, "runner": {}}},
    }}
    benches = Benchmark.runs_from_config(cfg)
    assert len(benches) == 2
    assert {b.label["experiment"] for b in benches} == {"a", "b"}

    only = Benchmark.runs_from_config(cfg, experiment="b")
    assert len(only) == 1 and only[0].label["experiment"] == "b"


def test_build_flash_ansr_worker_defaults_follow_the_doctrine(monkeypatch):
    # The default: fittable refine scope unless a config says otherwise; the emission format is the installed
    # flash-ansr's own default unless the block names one, so none is sent.
    adapter = _worker(monkeypatch, model_path="/nowhere", evaluation_config={
        "n_restarts": 1, "refiner_p0_noise": "normal", "ranking": {"mode": "mdl"},
        "generation_config": {"method": "softmax_sampling", "kwargs": {}}})
    assert "emission" not in adapter.options["generation"]["kwargs"]
    assert adapter.options["ranking"] == {"mode": "mdl"}       # flash-ansr's two-part code (mdl without a fixed weight)
    assert adapter.options["refine"]["scope"] == "fittable"
