"""flash-ansr 0.20's inference precision: srbf forwards a configured `precision` into the compute settings it hands
the Flash-ANSR worker (and nothing when the config is silent, so a flash-ansr without the key keeps its own default).
The worker applies it and records the precision in force with every result (scripts/smoke/, run in the worker's
environment)."""
import srbf.config as cfg_mod


def _compute(monkeypatch, config_extra: dict, eval_extra: dict | None = None) -> dict:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(cfg_mod, "resolve_simplipy_engine", lambda cfg, adapter_name: object())
    eval_cfg = {"n_restarts": 2, "refiner_p0_noise": "normal", "ranking": {"mode": "mdl"},
                "generation_config": {"method": "softmax", "kwargs": {}}}
    eval_cfg.update(eval_extra or {})
    config = {"type": "flash_ansr_worker", "python": "/env/bin/python", "model_path": "/nowhere",
              "evaluation_config": eval_cfg}
    config.update(config_extra)
    return cfg_mod.build_model_adapter(config).options["compute"]


def test_silent_config_forwards_no_precision(monkeypatch):
    assert "precision" not in _compute(monkeypatch, {})


def test_adapter_and_evaluation_config_set_the_precision(monkeypatch):
    assert _compute(monkeypatch, {"precision": "fp32"})["precision"] == "fp32"
    assert _compute(monkeypatch, {}, {"precision": "bf16"})["precision"] == "bf16"
    assert _compute(monkeypatch, {"precision": "fp32"}, {"precision": "bf16"})["precision"] == "fp32"
