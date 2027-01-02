"""The Flash-ANSR worker (src/srbf/worker/models/flash_ansr_worker.py) inside its own environment, against that
environment's flash-ansr: its own FitResult and Candidate objects, its ComputeConfig and ranking. The worker returns
the answer and every fitted candidate in a spelling the judge reads, reports failures, the inputs the model read
and the precision in force; it passes the fit no seed. Part of the manual smoke (scripts/smoke_worker_env.sh), which runs this file with
the worker environment's interpreter; srbf's own suite never imports flash-ansr."""
import dataclasses
import json

import numpy as np
import pytest

from srbf.worker import RUNNER_PATH
from srbf.worker.models import flash_ansr_worker as w


@pytest.fixture
def worker_env(monkeypatch, tmp_path):
    """The worker against this environment's flash-ansr, its model replaced by a stand-in that returns flash-ansr's
    own FitResult and Candidate objects."""
    import flash_ansr.flash_ansr
    from flash_ansr.inference import Candidate, FitResult
    from flash_ansr.scoring import resolve_ranking

    monkeypatch.syspath_prepend(str(RUNNER_PATH.parent))        # where the runner puts srbf_worker_helpers
    (tmp_path / "model.yaml").write_text("simplipy_engine: acj-4-llm_0.15\n")
    (tmp_path / "model.safetensors").write_bytes(b"weights")

    def candidate(prefix, constants, rank, mdl=32170.0, **provenance):
        # the typed-span fields exist from flash-ansr 0.20 on; an older Candidate does not take them
        known = {f.name for f in dataclasses.fields(Candidate)}
        return Candidate(raw_beam=[1, 2], expression=list(prefix), slots=[], expression_prefix=list(prefix),
                         expression_infix="", skeleton_prefix=list(prefix), constants=list(constants),
                         constants_emitted=None, log_prob=-1.5, score=-30.0 + rank, fvu=1e-30, n_nodes=len(prefix),
                         mu=None, mdl=mdl, constant_count=len(constants), pruned_variant=False, pareto_rank=-1,
                         rank=rank, **{"spelling": None, **{k: v for k, v in provenance.items() if k in known}})

    class _Model:
        numpy_errors = "ignore"
        simplipy_engine = object()
        calls: list = []
        provenance: dict = {}

        def __init__(self, ranking, **kwargs):
            self.ranking = ranking
            self.kwargs = kwargs
            self.outcome = "fit"

        def to(self, device):
            self.device = device
            return self

        def eval(self):
            return self

        def fit(self, X, y, variable_names="auto", *, complexity=None, seed=None, **kwargs):
            _Model.calls.append({"X": X, "y": y, "variable_names": variable_names, "complexity": complexity,
                                 "seed": seed, "errstate": np.geterr()["divide"]})
            if self.outcome == "raise":
                raise ValueError("X carries non-finite values")
            candidates = [] if self.outcome == "empty" else [
                candidate(["+", "*", "*", "1.4999999999999998", "x1", "sin", "x2", "-0.5"], [1.4999999999999998, -0.5], 0,
                          **_Model.provenance),
                candidate(["*", "np.pi", "x2"], [], 1, mdl=None),
                candidate(["*", "<constant>", "x1"], [], 2)]
            return FitResult(candidates=candidates, ledger=None, generation_time=0.25, refinement_time=0.5,
                             ranking=self.ranking, n_variables=2)

    def load(directory, *, generation_config=None, refine=None, ranking=None, compute=None):
        model = _Model(ranking, directory=directory, generation_config=generation_config, refine=refine, compute=compute)
        _Model.last = model
        return model

    _Model.calls = []
    _Model.provenance = {}
    monkeypatch.setattr(flash_ansr.flash_ansr.FlashANSR, "load", staticmethod(load))
    options = {"model_path": str(tmp_path), "device": "cpu", "ranking": {"mode": "mdl"}, "complexity": [7, 9],
               "generation": {"method": "softmax_sampling", "kwargs": {"draws": 8}},
               "refine": {"n_restarts": 2}, "compute": {"device": "cpu", "workers": 0}}
    return {"options": options, "model": _Model, "resolve_ranking": resolve_ranking, "candidate_class": Candidate}


def test_the_worker_returns_the_answer_and_every_candidate(worker_env):
    state = w.load(worker_env["options"])
    model = worker_env["model"].last
    assert model.kwargs["refine"] == {"n_restarts": 2} and model.device == "cpu"
    assert state["precision"] is None and state["autocast"] is False      # silent config, pre-0.20 flash-ansr
    x = [[0.5, 1.0], [1.5, -2.0]]
    out = w.fit(x, [1.0, 2.0], x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)
    call = worker_env["model"].calls[-1]
    assert call["X"].shape == (2, 2) and call["y"].shape == (2, 1) and call["variable_names"] == ["v1", "v2"]
    assert call["complexity"] == 7 and call["seed"] is None and call["errstate"] == "ignore"
    assert out["expression"] == "(((1.4999999999999998 * v1) * sin(v2)) + (-0.5))"
    assert out["candidates"] == [out["expression"], "(pi * v2)", None]       # an unfilled slot is dropped, not sent
    assert out["constants"] == [1.4999999999999998, -0.5] and out["fit_time"] >= 0.0
    extra = out["extra"]
    assert extra["predicted_mdl"] == pytest.approx(32.17) and extra["ranking"]["mode"] == "mdl"
    assert extra["generation_time"] == 0.25 and extra["refinement_time"] == 0.5 and extra["predicted_n_nodes"] == 8
    info = w.info(state)
    assert info["simplipy_engine"] == "acj-4-llm_0.15" and info["model_sha256"] and info["inference_precision"] is None
    # the stand-in model has no fused_qk_norm, as a flash-ansr without the switch: recorded as None, in both places
    assert info["inference_fused_qk_norm"] is None and extra["inference_fused_qk_norm"] is None
    json.dumps({**out, "info": info})


def test_the_answers_provenance_reaches_the_row(worker_env):
    """Where the rank-0 answer came from: how many predicted typed literals it kept frozen, which typed token indices
    a thawed duplicate re-fitted, and the constant ladder's re-spelling. Without them a run cannot attribute its own
    answers. A flash-ansr without typed spans reports none frozen and no thaw."""
    state = w.load(worker_env["options"])
    x = [[0.5, 1.0], [1.5, -2.0]]
    extra = w.fit(x, [1.0, 2.0], x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)["extra"]
    assert (extra["predicted_typed_frozen"], extra["predicted_typed_thaw"], extra["predicted_spelling"]) == (0, None, None)
    worker_env["model"].provenance = {"typed_frozen": 1, "typed_thaw": "2", "spelling": "c0=/ 231 100"}
    extra = w.fit(x, [1.0, 2.0], x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)["extra"]
    assert extra["predicted_spelling"] == "c0=/ 231 100"
    if "typed_thaw" in {f.name for f in dataclasses.fields(worker_env["candidate_class"])}:
        assert (extra["predicted_typed_frozen"], extra["predicted_typed_thaw"]) == (1, "2")


def test_the_worker_reports_failures(worker_env):
    state = w.load(worker_env["options"])
    state["model"].outcome = "raise"
    assert w.fit([[1.0, 2.0]], [1.0], x_val=[], variables=["x1", "x2"], meta={}, options={}, state=state) == \
        {"error": "X carries non-finite values", "extra": {}}   # the fake model names no n_variables: no columns reported
    state["model"].outcome = "empty"
    out = w.fit([[1.0, 2.0]], [1.0], x_val=[], variables=["x1", "x2"], meta={}, options={}, state=state)
    assert out["error"] == "Model produced no results."


def test_the_worker_names_the_inputs_the_model_reads(worker_env):
    """flash-ansr reads at most as many input columns as its encoder was trained on (n_variables), the first ones, and
    drops the rest; the row names the columns it read (``inputs_used``, their indices), whatever the outcome, and
    nothing where the model does not say. srbf derives the count and who cut the rest (srbf.benchmark.record_inputs)."""
    state = w.load(worker_env["options"])
    x = [[1.0, 2.0, 3.0]]
    assert "inputs_used" not in w.fit(x, [1.0], x_val=[], variables=["x1", "x2", "x3"], meta={}, options={}, state=state)["extra"]
    state["model"].n_variables = 2
    out = w.fit(x, [1.0], x_val=[], variables=["x1", "x2", "x3"], meta={}, options={}, state=state)
    assert out["extra"]["inputs_used"] == [0, 1]
    assert w.fit([[1.0]], [1.0], x_val=[], variables=["x1"], meta={}, options={}, state=state)["extra"]["inputs_used"] == [0]
    state["model"].outcome = "raise"
    assert w.fit(x, [1.0], x_val=[], variables=["x1", "x2", "x3"], meta={}, options={}, state=state)["extra"] == {"inputs_used": [0, 1]}
    assert w.inputs_used(object(), 5) == {}


def _flash_ansr_generation(monkeypatch, model, precision_key: bool) -> None:
    """Make the worker meet a flash-ansr with (0.20) or without (before 0.20) ``ComputeConfig.precision``, whichever is
    installed. The worker tells them apart by that field alone, so it reads a ComputeConfig with the installed one's
    fields, ``precision`` among them or not. A flash-ansr with the key resolves it itself and reports the arithmetic in
    force as ``model.precision``; the stand-in model does so by flash-ansr 0.20's rule (the installed ComputeConfig's,
    where it has the key, else the worker's copy of the rule)."""
    import flash_ansr.estimator_config as estimator_config

    installed = estimator_config.ComputeConfig
    has_key = "precision" in {f.name for f in dataclasses.fields(installed)}
    names = [f.name for f in dataclasses.fields(installed) if f.name != "precision"] + (["precision"] if precision_key else [])
    monkeypatch.setattr(estimator_config, "ComputeConfig",
                        dataclasses.make_dataclass("ComputeConfig", [(name, object, dataclasses.field(default=None)) for name in names]))
    if precision_key:
        def resolved(self):
            asked = (self.kwargs.get("compute") or {}).get("precision", "auto")     # 0.20's default is auto
            if has_key:
                return installed(device=self.device, precision=asked).resolved_precision
            return w.resolve_precision(asked, self.device)

        monkeypatch.setattr(model, "precision", property(resolved), raising=False)


@pytest.mark.parametrize("precision_key", [False, True], ids=["flash-ansr-before-0.20", "flash-ansr-0.20"])
def test_the_precision_follows_flash_ansr_0_20s_rule_on_the_cpu(worker_env, monkeypatch, precision_key):
    """Both flash-ansr generations, whichever is installed. Without the key the worker resolves the setting itself
    (and reports None when none is given: the installed flash-ansr's own default holds); with it, the key reaches
    flash-ansr, and the worker reports what the model says is in force. On the CPU that is fp32, and nothing autocasts."""
    assert w.resolve_precision(None, "cpu") is None
    assert w.resolve_precision("auto", "cpu") == "fp32" and w.resolve_precision("fp32", "cpu") == "fp32"
    with pytest.raises(ValueError, match="native bf16"):
        w.resolve_precision("bf16", "cpu")
    with pytest.raises(ValueError, match="must be one of"):
        w.resolve_precision("fp16", "cpu")
    _flash_ansr_generation(monkeypatch, worker_env["model"], precision_key)
    for asked in (None, "auto", "fp32"):
        compute = {"device": "cpu", "workers": 0, **({} if asked is None else {"precision": asked})}
        state = w.load({**worker_env["options"], "compute": compute})
        expected = "fp32" if precision_key or asked is not None else None
        assert state["precision"] == expected and state["autocast"] is False
        assert w.info(state)["inference_precision"] == expected
        # the key reaches flash-ansr only where it knows it
        assert worker_env["model"].last.kwargs["compute"].get("precision") == (asked if precision_key else None)
