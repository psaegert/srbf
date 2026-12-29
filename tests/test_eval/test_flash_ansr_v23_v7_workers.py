"""The v23 and v7 workers (src/srbf/worker/models/flash_ansr_v23_worker.py, flash_ansr_v7_worker.py) run in the
paper's and the thesis's environments; here a stand-in for their flash-ansr checks what the workers add around the
model: srbf passes no seed, so a fit draws from the generators as the process has them; the processes and threads
come from the CPUs the worker may run on, and every row records them."""
import functools
import os
import random
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from own_values_checks import check_the_score_does_not_depend_on_predict

from srbf.worker.models import flash_ansr_v7_worker as v7
from srbf.worker.models import flash_ansr_v23_worker as v23

X = np.linspace(-1.0, 1.0, 30).reshape(10, 3)
Y = X[:, 0] * 2.0 + X[:, 1] ** 2


class _Model:
    """A model whose fit records what it drew from the global generators and keeps no candidate."""

    def __init__(self, **kwargs):
        self.kwargs, self.draws, self._results = kwargs, [], []
        self.n_variables = 3
        self.refiner_workers = kwargs.get("refiner_workers")
        self.flash_ansr_transformer = SimpleNamespace(encoder_max_n_variables=4, beam_search=lambda *a, **k: ([], []))
        self.expression_space = SimpleNamespace(is_valid=lambda *a, **k: True)

    def to(self, device):
        return self

    def eval(self):
        return self

    def fit(self, *args, **kwargs):
        self.draws.append((random.random(), float(np.random.rand()), float(torch.rand(1).item())))


@pytest.fixture
def flash_ansr(monkeypatch):
    """flash_ansr, as both workers import it: ``FlashANSR.load`` returns a :class:`_Model` and remembers it. torch's
    thread count, which v7's load sets, is put back after the test."""
    loaded = []

    def load(*args, **kwargs):
        loaded.append(_Model(**kwargs))
        return loaded[-1]

    package = types.ModuleType("flash_ansr")
    package.FlashANSR = SimpleNamespace(load=load)
    package.SoftmaxSamplingConfig = lambda **kwargs: kwargs
    refine = types.ModuleType("flash_ansr.refine")
    refine.ConvergenceError = type("ConvergenceError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "flash_ansr", package)
    monkeypatch.setitem(sys.modules, "flash_ansr.refine", refine)
    monkeypatch.setattr(v23, "_sha256", lambda path: None)
    monkeypatch.setattr(v7, "_sha256", lambda path: None)
    threads = torch.get_num_threads()
    yield loaded
    torch.set_num_threads(threads)


@pytest.fixture
def checkpoint(tmp_path):
    """A checkpoint directory as v23's load reads it: its model config names the checkpoint's engine."""
    (tmp_path / "model.yaml").write_text("simplipy_engine: dev_7-3\n")
    return str(tmp_path)


def _fit(worker, state, y=Y):
    return worker.fit(X, y, x_val=X[:2], variables=["a", "b", "c"], meta={}, options={}, state=state)


@pytest.mark.parametrize("worker", [v23, v7], ids=["v23", "v7"])
def test_srbf_passes_no_seed(worker, flash_ansr, checkpoint):
    """The worker leaves the generators as the process has them: each fit draws what they give next, and no row
    records a seed. (The test fixes the generators' start to compare the draws; the worker sets nothing.)"""
    state = worker.load({"model_path": checkpoint, "choices": 8})
    random.seed(1), np.random.seed(1), torch.manual_seed(1)
    rows = [_fit(worker, state), _fit(worker, state)]
    random.seed(1), np.random.seed(1), torch.manual_seed(1)
    expected = [(random.random(), float(np.random.rand()), float(torch.rand(1).item())) for _ in range(2)]
    assert flash_ansr[0].draws == expected and expected[0] != expected[1]
    assert all("error" in row and "seed" not in row["extra"] for row in rows)       # the stand-in keeps no candidate


def test_v23_refines_in_a_process_per_cpu_it_may_run_on_and_records_it(flash_ansr, checkpoint, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    state = v23.load({"model_path": checkpoint, "choices": 8})
    assert flash_ansr[-1].kwargs["refiner_workers"] == len(os.sched_getaffinity(0))
    extra = _fit(v23, state)["extra"]
    assert extra["refiner_workers"] == len(os.sched_getaffinity(0)) and extra["omp_num_threads"] == "1"
    assert extra["torch_threads"] == torch.get_num_threads()
    v23.load({"model_path": checkpoint, "choices": 8, "refiner_workers": 3})
    assert flash_ansr[-1].kwargs["refiner_workers"] == 3
    with pytest.raises(ValueError, match="refiner_workers must be an int >= 1 or 'all'"):
        v23.load({"model_path": checkpoint, "choices": 8, "refiner_workers": 0})


def test_v7_runs_torch_on_every_cpu_it_may_run_on_and_records_it(flash_ansr, checkpoint):
    state = v7.load({"model_path": checkpoint})
    assert torch.get_num_threads() == len(os.sched_getaffinity(0))
    assert _fit(v7, state)["extra"]["torch_threads"] == len(os.sched_getaffinity(0))
    v7.load({"model_path": checkpoint, "threads": 2})
    assert torch.get_num_threads() == 2
    with pytest.raises(ValueError, match="threads must be an int >= 1 or 'all'"):
        v7.load({"model_path": checkpoint, "threads": "some"})


# -- what the workers cannot write ------------------------------------------------------------------------------------
def test_v23_writes_every_operator_and_counts_what_it_cannot_write(flash_ansr, checkpoint, monkeypatch):
    from srbf.worker import RUNNER_PATH

    monkeypatch.syspath_prepend(str(RUNNER_PATH.parent))       # where the runner puts srbf_worker_helpers
    state = v23.load({"model_path": checkpoint, "choices": 8})
    refiner = SimpleNamespace(_all_constants_values=[[[2.0]]], constants_symbols=None)

    def entry(expression):
        return {"refiner": refiner, "expression": expression, "score": 0.1, "fvu": 0.01, "log_prob": -1.0}

    flash_ansr[-1]._results = [entry(["*", "<constant>", "floor", "x1"]), entry(["gamma", "x1"]),
                               entry(["max", "x1", "mult2", "x2"])]
    out = _fit(v23, state)
    assert out["candidates"] == ["(2.0 * floor(a))", None, "max(a, (2 * b))"]
    assert out["extra"]["n_candidates_unwritable"] == 1
    assert list(out["extra"]["candidates_unwritable_reasons"]) == [
        "ValueError: unknown token 'gamma': no operator, variable, number or constant the renderer knows"]
    flash_ansr[-1]._results = [entry(["gamma", "x1"]), entry(["sin", "x1"])]
    from srbf_worker_helpers import Unwritable

    with pytest.raises(Unwritable, match=r"^the best candidate cannot be written as infix \(ValueError: unknown token 'gamma'"
                       ) as got:
        _fit(v23, state)
    assert got.value.fit_time >= 0.0 and got.value.extra["n_candidates_unwritable"] == 1


def test_v7_counts_what_it_cannot_write_and_never_drops_its_answer(flash_ansr, checkpoint, monkeypatch):
    from srbf.worker import RUNNER_PATH

    monkeypatch.syspath_prepend(str(RUNNER_PATH.parent))       # where the runner puts srbf_worker_helpers
    from srbf_worker_helpers import Unwritable

    state = v7.load({"model_path": checkpoint})

    def beam(expression):
        values = [2.0] * expression.count("<num>")
        refiner = SimpleNamespace(constants_values=values, _all_constants_values=[[values]])
        return refiner, {"expression": expression, "score": 0.1, "log_prob": -1.0}

    flash_ansr[-1]._results = [beam(["*", "<num>", "x1"]), beam(["floor", "x1"]), beam(["sin", "x2"])]
    out = _fit(v7, state)
    assert out["candidates"] == ["((2.0) * a)", None, "sin(b)"]
    assert out["extra"]["n_candidates_unwritable"] == 1
    assert out["extra"]["candidates_unwritable_reasons"] == {
        "token 'floor' is not one of v7's operators, variables or numbers": 1}
    flash_ansr[-1]._results = [beam(["floor", "x1"]), beam(["sin", "x2"])]
    with pytest.raises(Unwritable, match=r"^the best candidate cannot be written as infix \(token 'floor' is not one of v7's"
                       ) as got:
        _fit(v7, state)
    assert got.value.fit_time >= 0.0 and got.value.extra["n_candidates_unwritable"] == 1


# -- the model's own values -------------------------------------------------------------------------------------------

def _v23_answer(model):
    refiner = SimpleNamespace(_all_constants_values=[[[2.0]]], constants_symbols=None)
    model._results = [{"refiner": refiner, "expression": expression, "score": 0.1, "fvu": 0.01, "log_prob": -1.0}
                      for expression in (["*", "<constant>", "x1"], ["sin", "x2"])]


def _v7_answer(model):
    refiner = SimpleNamespace(constants_values=[2.0], _all_constants_values=[[[2.0]]])
    model._results = [(refiner, {"expression": ["*", "<num>", "x1"], "score": 0.1, "log_prob": -1.0}),
                      (SimpleNamespace(constants_values=[], _all_constants_values=[[[]]]),
                       {"expression": ["sin", "x2"], "score": 0.2, "log_prob": -2.0})]


@pytest.mark.parametrize("worker, answer", [(v23, _v23_answer), (v7, _v7_answer)], ids=["v23", "v7"])
def test_the_score_does_not_depend_on_the_models_own_values(worker, answer, flash_ansr, checkpoint, monkeypatch):
    """The fitted model's ``predict`` gives them, on both sets of points."""
    from srbf.worker import RUNNER_PATH

    monkeypatch.syspath_prepend(str(RUNNER_PATH.parent))       # where the runner puts srbf_worker_helpers
    state = worker.load({"model_path": checkpoint, "choices": 8})
    answer(flash_ansr[-1])
    check_the_score_does_not_depend_on_predict(
        lambda x, y, **rest: worker.fit(x, y, **{**rest, "state": state}), functools.partial(setattr, flash_ansr[-1], "predict"),
        X, Y, ["a", "b", "c"])
