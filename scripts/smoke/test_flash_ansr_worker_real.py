"""A real Flash-ANSR checkpoint answers through srbf's subprocess adapter, in its own interpreter: srbf's side runs in
srbf's environment, the worker in the worker environment. Part of the manual smoke (scripts/smoke_worker_env.sh),
which sets SMOKE_WORKER_PYTHON (the worker environment's interpreter), SMOKE_MODEL (the checkpoint directory) and
SMOKE_FLASH_ANSR (the flash-ansr version the recipe pins)."""
import os

import numpy as np

import srbf.config as run_config
from srbf.subprocess_adapter import SubprocessAdapter
from srbf.warmup import warmup_sample


def test_the_real_checkpoint_answers_in_its_own_interpreter():
    python, model, version = os.environ["SMOKE_WORKER_PYTHON"], os.environ["SMOKE_MODEL"], os.environ["SMOKE_FLASH_ANSR"]
    from simplipy import SimpliPyEngine

    block = {
        "type": "flash_ansr_worker", "python": python, "simplipy_engine": "acj-4-llm_0.15", "model_path": model,
        "emission": "fittable", "refine_scope": "fittable", "constant_ladder": True, "complexity": "none",
        "device": "cpu", "refiner_workers": 2,
        "evaluation_config": {
            "n_support": 512, "n_restarts": 8, "refiner_method": "curve_fit_lm", "refiner_p0_noise": "normal",
            "refiner_p0_noise_kwargs": {"loc": 0.0, "scale": 5}, "ranking": {"mode": "mdl"}, "prune_constant_budget": 0,
            "generation_config": {"method": "softmax_sampling", "kwargs": {"draws": 64, "top_k": 0, "max_len": 160}},
            "device": "cpu"},
    }
    options = run_config.flash_ansr_settings(block)
    adapter = SubprocessAdapter(worker="flash_ansr", python=python,
                                simplipy_engine=SimpliPyEngine.load("acj-4-llm_0.15", install=True),
                                options={k: options[k] for k in ("model_path", "generation", "refine", "ranking", "compute",
                                                                 "complexity", "device")} | {"seed": 0},
                                env={"CUDA_VISIBLE_DEVICES": ""})
    adapter.prepare()
    try:
        assert adapter.warm_up(warmup_sample())["warmup_error"] is None
        record = adapter.evaluate_sample(warmup_sample()).to_mapping()
        assert record["prediction_success"] is True, record.get("error")
        assert np.isfinite(record["support_fvu"]) and record["candidate_prediction"] == 0
        assert len(record["candidate_expressions"]) > 1 and record["candidates_dropped"] == 0
        info = adapter.worker_info()
        assert info["flash_ansr"] == version, info
        assert info["simplipy"] and info["torch"] and info["model_sha256"]
    finally:
        adapter.close()
