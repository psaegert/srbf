"""The adapter type ``flash_ansr_worker``: a Flash-ANSR checkpoint run by the shipped worker
(srbf/worker/models/flash_ansr_worker.py) in an environment of its own. The config resolves the block into the
worker's options without flash-ansr; the helpers spell every answer so that the judge reads it. The worker itself
needs flash-ansr, so its tests run in the worker's environment, by hand: scripts/smoke_worker_env.sh
(scripts/smoke/, docs/adapters.md)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import srbf.config as run_config
from srbf.worker import srbf_worker_helpers as helpers

ROOT = Path(__file__).resolve().parents[2]


def _block(**extra):
    """A flash_ansr block as the scaling configs write it."""
    block = {
        "type": "flash_ansr_worker", "config_provenance": "author_blessed",
        "python": "{{ROOT}}/envs/flash-ansr-0.19/bin/python", "simplipy_engine": "acj-4-llm_0.15",
        "model_path": "{{ROOT}}/models/psaegert/flash-ansr-v25.0-T8-3M",
        "emission": "fittable", "refine_scope": "fittable", "constant_ladder": True, "complexity": "none", "device": "cuda",
        "evaluation_config": {
            "n_support": 512, "n_restarts": 8, "refiner_method": "curve_fit_lm", "refiner_p0_noise": "normal",
            "refiner_p0_noise_kwargs": {"loc": 0.0, "scale": 5}, "ranking": {"mode": "mdl"}, "prune_constant_budget": 0,
            "generation_config": {"method": "softmax_sampling", "kwargs": {"draws": 1024, "top_k": 0, "max_len": 160}},
            "device": "cuda"},
        "generation_overrides": {"kwargs": {"draws": 64}},
    }
    block.update(extra)
    return block


@pytest.fixture
def no_engine_download(monkeypatch):
    monkeypatch.setattr(run_config, "resolve_simplipy_engine", lambda cfg, adapter_name: object())
    monkeypatch.setenv("SRBF_ROOT", "/bench")


# -- the adapter type -----------------------------------------------------------------------------------------------
def test_the_block_resolves_into_the_workers_options(no_engine_download):
    adapter = run_config.build_model_adapter(_block(precision="bf16", refiner_workers=16, options={"seed": 3}))
    assert adapter.worker.name == "flash_ansr_worker.py" and adapter.python == "/bench/envs/flash-ansr-0.19/bin/python"
    options = adapter.options
    assert options["model_path"] == "/bench/models/psaegert/flash-ansr-v25.0-T8-3M"
    assert options["generation"] == {"method": "softmax_sampling", "kwargs": {
        "draws": 64, "top_k": 0, "max_len": 160, "emission": "fittable"}}
    assert options["refine"] == {"n_restarts": 8, "method": "curve_fit_lm", "p0_noise": "normal",
                                 "p0_noise_kwargs": {"loc": 0.0, "scale": 5}, "scope": "fittable",
                                 "prune_constant_budget": 0, "constant_ladder": True}
    assert options["compute"] == {"device": "cuda", "workers": 16, "persistent_pool": True, "precision": "bf16"}
    assert options["ranking"] == {"mode": "mdl"} and options["complexity"] == "none" and options["device"] == "cuda"
    assert options["seed"] == 3                                   # the block's own `options` ride along
    json.dumps(options)                                           # the protocol carries JSON


@pytest.mark.parametrize("extra, message", [
    ({"python": None}, "requires 'python'"),
    ({"candidate_store_dir": "/x"}, "candidate_store_dir"),
    ({"complexity": "ground_truth"}, "ground truth"),
    ({"complexity": "auto"}, "complexity string"),
    ({"evaluation_config": {**_block()["evaluation_config"], "generation_config": {"method": "oracle"}},
      "generation_overrides": None}, "type: oracle"),
    ({"ranking": {"mode": "mdl", "penalty": 1}}, "unknown keys"),
    ({"node_penalty": 0.1}, "node_penalty"),
])
def test_what_needs_the_ground_truth_or_a_candidate_store_is_refused(no_engine_download, extra, message):
    with pytest.raises(ValueError, match=message):
        run_config.build_model_adapter(_block(**extra))


def test_the_type_needs_no_flash_ansr_in_srbfs_environment():
    script = (
        "import sys\n"
        "sys.modules['flash_ansr'] = None\n"
        "import srbf.config as c\n"
        "c.resolve_simplipy_engine = lambda cfg, adapter_name: object()\n"
        f"block = {_block()!r}\n"
        "print(type(c.build_model_adapter(block)).__name__)\n")
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300,
                          env={**os.environ, "SRBF_ROOT": "/bench",
                               "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")]))})
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "SubprocessAdapter"


def test_the_retired_in_process_types_say_how_to_run_the_checkpoint_now(no_engine_download):
    with pytest.raises(ValueError, match="type: flash_ansr_worker` and `python:"):
        run_config.build_model_adapter({**_block(), "type": "flash_ansr"})
    with pytest.raises(ValueError, match="flash_ansr_hybrid' was removed"):
        run_config.build_model_adapter({"type": "flash_ansr_hybrid"})
    with pytest.raises(ValueError, match="model_adapter.type is required"):
        run_config.build_model_adapter({k: v for k, v in _block().items() if k != "type"})


# -- the helpers ----------------------------------------------------------------------------------------------------
def test_prefix_to_infix_renames_leaves_and_spells_constants_and_signs():
    tokens = ["+", "*", "-1.5", "x1", "-", "pow", "x2", "-0.5", "*", "np.pi", "sin", "x1"]
    assert helpers.prefix_to_infix(tokens, {"x1": "v1", "x2": "v2"}) == \
        "(((-1.5) * v1) + ((v2)**((-0.5)) - (pi * sin(v1))))"
    assert helpers.prefix_to_infix(["*", "np.e", "x1"]) == "(e * x1)"
    with pytest.raises(ValueError, match="substitute placeholders first"):
        helpers.prefix_to_infix(["*", "<constant>", "x1"])
    with pytest.raises(ValueError, match="trailing tokens"):
        helpers.prefix_to_infix(["x1", "x2"])


def test_prefix_to_infix_round_trips_through_the_judge():
    from simplipy import SimpliPyEngine
    engine = SimpliPyEngine.load("acj-4-llm_0.15", install=True)
    for tokens in (["+", "*", "-1.5", "x1", "-", "pow", "x2", "-0.5", "*", "np.pi", "sin", "x1"],
                   ["rootn", "abs", "neg", "x1", "3"], ["/", "inv", "x2", "-", "x1", "-2.5e-17"],
                   ["exp", "*", "np.e", "atanh", "tanh", "x1"]):
        assert engine.read_infix(helpers.prefix_to_infix(tokens)) == tokens


def test_the_worker_names_the_first_columns_the_encoder_reads():
    from types import SimpleNamespace

    from srbf.worker.models import flash_ansr_worker as worker

    assert worker.inputs_used(SimpleNamespace(n_variables=3), 5) == {"inputs_used": [0, 1, 2]}
    assert worker.inputs_used(SimpleNamespace(n_variables=10), 2) == {"inputs_used": [0, 1]}
    assert worker.inputs_used(SimpleNamespace(), 5) == {}                   # a model that does not say: nothing
