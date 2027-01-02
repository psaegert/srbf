import hashlib
import time

import numpy as np
import pytest
from simplipy import SimpliPyEngine

from e2e_nesymres_standins import E2ERegressor, nesymres_output
from symbolic_data import LampleChartonCatalog
from srbf.core import EvaluationSample
from srbf import config as run_config
import srbf.model_adapters as model_adapters
from srbf.model_adapters import (BruteForceAdapter, E2EAdapter, LampleChartonAdapter,
                                 NeSymReSAdapter, _evaluate_refiner_baseline)


def _flash_ansr_worker(monkeypatch, complexity):
    monkeypatch.setattr(run_config, "resolve_simplipy_engine", lambda cfg, adapter_name: object())
    return run_config.build_model_adapter({
        "type": "flash_ansr_worker", "python": "/env/bin/python", "model_path": "./m", "complexity": complexity,
        "evaluation_config": {"n_restarts": 1, "refiner_p0_noise": "normal", "ranking": {"mode": "mdl"},
                              "generation_config": {"method": "softmax_sampling", "kwargs": {"draws": 4}}}})


@pytest.mark.parametrize("complexity", ["not-a-mode", "ground_truth"])
def test_flash_ansr_worker_rejects_a_complexity_it_cannot_serve(monkeypatch, complexity) -> None:
    # An invalid complexity mode must fail when the config is built, not lazily on the first problem; the ground
    # truth never reaches a worker.
    with pytest.raises(ValueError, match="complexity"):
        _flash_ansr_worker(monkeypatch, complexity)


@pytest.mark.parametrize("complexity", ["none", 3, 4.0, [7]])
def test_flash_ansr_worker_accepts_valid_complexity(monkeypatch, complexity) -> None:
    # The documented mode / numeric / list forms build and reach the worker as given.
    assert _flash_ansr_worker(monkeypatch, complexity).options["complexity"] == complexity


@pytest.fixture(scope="module")
def simplipy_engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("acj-4-llm_0.15", install=True)


def _build_toy_pool(engine: SimpliPyEngine) -> LampleChartonCatalog:
    sample_strategy = {
        "n_operator_distribution": "equiprobable_lengths",
        "min_operators": 0,
        "max_operators": 0,
        "power": 1,
        "max_length": 4,
        "max_tries": 1,
        "independent_dimensions": True,
    }

    support_sampler_config = {
        "support_prior": {
            "name": "uniform",
            "kwargs": {"low": -1, "high": 1, "min_value": -1, "max_value": 1},
        },
        "n_support_prior": {
            "name": "uniform",
            "kwargs": {"low": 6, "high": 6, "min_value": 6, "max_value": 6},
        },
    }

    pool = LampleChartonCatalog.from_dict(
        skeletons={("x1",)},
        simplipy_engine=engine,
        sample_strategy=sample_strategy,
        literal_prior={"name": "normal", "kwargs": {"loc": 0, "scale": 1}},
        variables=["x1"],
        support_sampler_config=support_sampler_config,
    )

    pool.skeletons = {("x1",)}
    return pool


def _build_sample() -> EvaluationSample:
    x_support = np.linspace(-1.0, 1.0, 6).reshape(-1, 1)
    y_support = x_support.copy()
    x_validation = np.linspace(-0.5, 0.5, 2).reshape(-1, 1)
    y_validation = x_validation.copy()

    metadata = {
        "skeleton": ["x1"],
        "variables": ["x1"],
        "variable_names": ["x1"],
        "complexity": 1,
    }

    return EvaluationSample(
        x_support=x_support,
        y_support=y_support,
        x_validation=x_validation,
        y_validation=y_validation,
        metadata=metadata,
    )


class _FittedPool:
    """A baseline once it has fitted its skeletons: the prefixes it holds, best first, in its pool's variables x1, x2,
    x3, and the values ``predict`` gives for the best (srbf/baselines/_base.py: columns it lacks are zeros)."""

    n_variables = 3

    def __init__(self, engine, *prefixes):
        self.simplipy_engine, self._results = engine, [{"expression": p.split()} for p in prefixes]

    def fit(self, X, y):
        return self

    def get_expression(self, nth_best=0, return_prefix=False, precision=None):
        prefix = self._results[nth_best]["expression"]
        return list(prefix) if return_prefix else self.simplipy_engine.prefix_to_infix(prefix)

    def predict(self, X, nth_best=0):
        from srbf.candidates import evaluate_prefix

        padded = np.hstack([X, np.zeros((len(X), self.n_variables - X.shape[1]))])
        return evaluate_prefix(self.simplipy_engine, self._results[nth_best]["expression"], ["x1", "x2", "x3"], padded)[0]


def _named_sample(columns) -> EvaluationSample:
    x = np.random.default_rng(0).uniform(0.5, 3.0, (24, len(columns)))
    y = x.sum(axis=1, keepdims=True)
    return EvaluationSample(x_support=x[:16], y_support=y[:16], x_validation=x[16:], y_validation=y[16:],
                            metadata={"variables": list(columns), "variable_names": list(columns), "eval_row_index": 0})


@pytest.mark.parametrize("columns, second, third", [(("v1", "v2"), "x2", "x3"), (("x1", "x3"), "x3", "x4")])
def test_a_baseline_answers_in_the_problems_names(simplipy_engine: SimpliPyEngine, columns, second, third) -> None:
    """The pool's x2 is the problem's second column, whatever its number, and a variable of the pool beyond the
    problem's columns gets a name no column has."""
    model = _FittedPool(simplipy_engine, "+ x1 x2", "* x2 x3")
    values = _evaluate_refiner_baseline(model, _named_sample(columns), every=True).to_mapping()
    assert values["prediction_success"] is True, values.get("error")
    assert values["predicted_expression_prefix"] == ["+", "x1", second]
    assert values["predicted_expression"] == model.get_expression().replace("x2", second)
    assert values["candidate_expressions"] == [f"+ x1 {second}", f"* {second} {third}"]
    # The second expression multiplies by a missing column, which the pool fills with zeros.
    first, other = values["candidate_predictions"]
    assert np.all(first.fit > 0) and np.all(first.val > 0)
    np.testing.assert_array_equal(other.fit, np.zeros(16))
    np.testing.assert_array_equal(other.val, np.zeros(8))


def test_lample_charton_adapter_identity(simplipy_engine: SimpliPyEngine) -> None:
    pool = _build_toy_pool(simplipy_engine)
    from srbf.baselines import LampleChartonModel

    model = LampleChartonModel(
        simplipy_engine=simplipy_engine,
        catalog=pool,
        samples=1,
        unique=True,
        ignore_holdouts=True,
        seed=0,
        n_restarts=1,
        refiner_p0_noise=None,
    )

    adapter = LampleChartonAdapter(model)
    adapter.prepare()
    sample = _build_sample()

    result = adapter.evaluate_sample(sample)
    values = result.to_mapping()

    assert values["prediction_success"] is True
    np.testing.assert_allclose(values["y_pred"].squeeze(), sample.y_support.squeeze(), atol=1e-3)
    np.testing.assert_allclose(values["y_pred_val"].squeeze(), sample.y_validation.squeeze(), atol=1e-3)
    assert values["predicted_expression"]
    assert values["predicted_skeleton_prefix"] is not None


def test_brute_force_adapter_identity(simplipy_engine: SimpliPyEngine) -> None:
    pool = _build_toy_pool(simplipy_engine)
    from srbf.baselines import BruteForceModel

    model = BruteForceModel(
        simplipy_engine=simplipy_engine,
        catalog=pool,
        max_expressions=16,
        max_length=2,
        include_constant_token=False,
        ignore_holdouts=True,
        n_restarts=1,
        refiner_p0_noise=None,
    )

    adapter = BruteForceAdapter(model)
    adapter.prepare()
    sample = _build_sample()

    result = adapter.evaluate_sample(sample)
    values = result.to_mapping()

    assert values["prediction_success"] is True
    np.testing.assert_allclose(values["y_pred"].squeeze(), sample.y_support.squeeze(), atol=1e-3)
    np.testing.assert_allclose(values["y_pred_val"].squeeze(), sample.y_validation.squeeze(), atol=1e-3)
    assert values["predicted_expression"]
    assert values["predicted_skeleton_prefix"] is not None
    # every expression it fitted goes to the run as a candidate, constants at full precision, the best first
    assert len(values["candidate_expressions"]) == len(model._results) >= 1
    assert values["candidate_notation"] == "prefix" and values["candidate_prediction"] == 0
    assert values["candidate_expressions"][0].split() == list(model.get_expression(nth_best=0, return_prefix=True, precision=None))


@pytest.mark.parametrize("which", ["brute_force", "lample_charton"])
def test_the_recorded_answer_carries_its_constants_at_full_precision(simplipy_engine: SimpliPyEngine, which) -> None:
    """The answer the table prices and judges is the formula behind y_pred: its constants are written at full float64
    precision, not rounded to two decimals (1.23456789 * x1 recorded as 1.23 * x1 would be judged as another law)."""
    from srbf.baselines import BruteForceModel, LampleChartonModel
    from srbf.candidates import evaluate_prefix

    pool = _build_toy_pool(simplipy_engine)
    pool.skeletons = {("*", "<constant>", "x1")}
    if which == "brute_force":
        model = BruteForceModel(simplipy_engine=simplipy_engine, catalog=pool, max_expressions=512, max_length=3,
                                include_constant_token=True, ignore_holdouts=True, n_restarts=1, refiner_p0_noise=None)
        adapter = BruteForceAdapter(model)
    else:
        model = LampleChartonModel(simplipy_engine=simplipy_engine, catalog=pool, samples=1, unique=True,
                                   ignore_holdouts=True, seed=0, n_restarts=1, refiner_p0_noise=None)
        adapter = LampleChartonAdapter(model)
    x = np.linspace(-1.0, 1.0, 16).reshape(-1, 1)
    sample = EvaluationSample(x_support=x, y_support=1.23456789 * x, x_validation=np.linspace(-0.5, 0.5, 4).reshape(-1, 1),
                              y_validation=1.23456789 * np.linspace(-0.5, 0.5, 4).reshape(-1, 1),
                              metadata={"skeleton": ["*", "<constant>", "x1"], "variables": ["x1"], "variable_names": ["x1"]})
    values = adapter.evaluate_sample(sample).to_mapping()
    assert values["prediction_success"] is True, values.get("error")
    prefix = list(values["predicted_expression_prefix"])
    (constant,) = [float(t) for t in prefix if t not in ("*", "x1")]
    assert constant == values["predicted_constants"][0] and abs(constant - 1.23456789) < 1e-6     # not 1.23
    (y_answer,) = evaluate_prefix(simplipy_engine, prefix, ["x1"], sample.x_support)
    np.testing.assert_array_equal(y_answer.ravel(), np.asarray(values["y_pred"], dtype=float).ravel())
    assert repr(constant) in values["predicted_expression"]
    assert values["candidate_expressions"][0].split() == [str(t) for t in model.get_expression(nth_best=0, return_prefix=True)]


# ---- a failed fit is NOT a timed fit -----------------------------------------------------------------------------
# Failures do not count towards the time. The compute axis is the cost of the problems a method
# actually answers; a row that raised carries no fit_time, so the read-out drops it and the published seconds are the
# mean over answered problems. This is a deliberate choice, not an oversight -- these tests pin it, so that "a failed
# fit still spent the time" is not silently reintroduced as a bug fix. (Method failures are already counted where
# they belong: on the y axis, where every error is a miss.) The upstream defects that produce those failures stay
# unpatched for the same reason: baselines are benchmarked as they ship.


def _toy_sample() -> EvaluationSample:
    x = np.linspace(-1.0, 1.0, 8).reshape(-1, 1)
    return EvaluationSample(x_support=x, y_support=(2.0 * x).reshape(-1, 1),
                            x_validation=np.empty((0, 1)), y_validation=np.empty((0, 1)),
                            metadata={"benchmark_eq_id": "toy"})


class _RaisingModel:
    """A model whose fit burns a measurable slice of time and then raises, like NeSymReS on a wide support box."""

    def fit(self, *args, **kwargs):
        time.sleep(0.01)
        raise ValueError("upstream blew up")

    def __call__(self, *args, **kwargs):     # the NeSymReS adapter calls a fitfunc, not a .fit
        return self.fit(*args, **kwargs)


def _failed(values) -> None:
    assert values["prediction_success"] is False and "upstream blew up" in values["error"]
    assert values.get("fit_time") is None, "a failed fit must carry no time"
    # the whole traceback, down to the line in the method that raised
    assert values["error_detail"].startswith("Traceback") and "in fit" in values["error_detail"]
    assert values["error_detail"].rstrip().endswith("ValueError: upstream blew up")


def test_refiner_baseline_does_not_time_a_failed_fit() -> None:
    _failed(_evaluate_refiner_baseline(_RaisingModel(), _toy_sample(), every=True).values)


def test_e2e_adapter_does_not_time_a_failed_fit() -> None:
    # The constructor imports torch and the upstream package; only the fit path is under test, so build the shell.
    adapter = E2EAdapter.__new__(E2EAdapter)
    adapter._estimator = _RaisingModel()
    adapter.debug = False
    _failed(adapter.evaluate_sample(_toy_sample()).values)


#: SHA-256 of model1.pt as facebookresearch/symbolicregression publishes it (374,775,977 bytes).
PUBLISHED_MODEL1 = "169569a0648ae1a4f1ac2bbb376fa5ebb70ebce4bfcf23d6666323596990ff91"


class _E2EStub:
    """E2E's regressor without its package (no CI leg installs it): keeps the model it is handed."""

    def __init__(self, model, **kwargs) -> None:
        self.model = model
        self.kwargs = kwargs


def test_e2e_loads_a_pickled_checkpoint_whose_hash_it_was_given(monkeypatch, tmp_path) -> None:
    # E2E's checkpoint is a pickled module, which torch >= 2.6 refuses under its default weights_only=True; the adapter
    # loads it with weights_only=False once the file's SHA-256 is the one it was given.
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(model_adapters, "_require_e2e_regressor", lambda: _E2EStub)
    path = tmp_path / "model1.pt"
    torch.save(torch.nn.Linear(2, 1), path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    adapter = E2EAdapter(model_path=str(path), simplipy_engine=object(), model={"files": {"model1.pt": sha}})
    adapter.prepare()
    assert isinstance(adapter._estimator.model, torch.nn.Linear)
    assert adapter.checkpoint == {"name": "inline", "source": None, "revision": None, "files": {"model1.pt": sha}}


def test_e2e_and_nesymres_get_24_gib_of_a_card(monkeypatch, tmp_path) -> None:
    # As a worker does: once the model lies on the card, so that it is the card the model lies on.
    steps = []

    class _Model:
        def to(self, device):
            steps.append(device)
            return self

        def eval(self):
            return self

    class _Torch:
        def load(self, *args, **kwargs):
            return _Model()

        def device(self, name):
            return name

    monkeypatch.setattr(model_adapters, "_require_torch", lambda: _Torch())
    monkeypatch.setattr(model_adapters, "_require_e2e_regressor", lambda: _E2EStub)
    monkeypatch.setattr(model_adapters, "_HAVE_NESYMRES", True)
    monkeypatch.setattr(model_adapters, "limit_card_memory", steps.append)
    path = tmp_path / "model1.pt"
    path.write_bytes(b"E2E's checkpoint")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    E2EAdapter(model_path=str(path), simplipy_engine=object(), device="cpu",
               model={"files": {"model1.pt": sha}}).prepare()
    assert steps == ["cpu", 24.0]
    steps.clear()
    NeSymReSAdapter(model=_Model(), fitfunc=lambda X, y: None, simplipy_engine=object(), device="cpu").prepare()
    assert steps == ["cpu", 24.0]


def test_e2e_refuses_a_checkpoint_that_is_not_the_pinned_file(monkeypatch, tmp_path) -> None:
    # Loading runs code from the file: a file whose hash differs is refused before torch reads it.
    loads = []

    class _Torch:
        def load(self, *args, **kwargs):
            loads.append(args)
            raise AssertionError("the checkpoint was loaded")

        def device(self, name):
            return name

    monkeypatch.setattr(model_adapters, "_require_torch", lambda: _Torch())
    monkeypatch.setattr(model_adapters, "_require_e2e_regressor", lambda: _E2EStub)
    path = tmp_path / "model1.pt"
    path.write_bytes(b"not E2E's checkpoint")
    adapter = E2EAdapter(model_path=str(path), simplipy_engine=object())
    with pytest.raises(ValueError, match="model1.pt: SHA-256 [0-9a-f]{64}, pinned " + PUBLISHED_MODEL1):
        adapter.prepare()
    assert not loads


def test_e2e_config_pins_the_published_checkpoint(monkeypatch) -> None:
    # The default pin is model1.pt as facebookresearch/symbolicregression publishes it (srbf/models.json e2e/model1);
    # a config may name another pin, inline or of the table. The key of 0.23's development, model_sha256, is refused.
    monkeypatch.setattr(run_config, "resolve_simplipy_engine", lambda cfg, adapter_name: object())
    default = run_config.build_model_adapter({"type": "e2e", "model_path": "m.pt"})
    given = run_config.build_model_adapter({"type": "e2e", "model_path": "m.pt",
                                            "model": {"files": {"model1.pt": "ab" * 32}}})
    assert default.model_pin.name == "e2e/model1" and default.model_pin.files == {"model1.pt": PUBLISHED_MODEL1}
    assert given.model_pin.files == {"model1.pt": "ab" * 32}
    with pytest.raises(ValueError, match="'model_sha256' is not a key of this adapter"):
        run_config.build_model_adapter({"type": "e2e", "model_path": "m.pt", "model_sha256": "ab" * 32})


def test_nesymres_adapter_does_not_time_a_failed_fit() -> None:
    adapter = NeSymReSAdapter.__new__(NeSymReSAdapter)
    adapter.model = _RaisingModel()
    adapter.fitfunc = _RaisingModel()
    adapter.remove_padding = False
    adapter.debug = False
    adapter._max_variables = None
    adapter._warned_feature_mismatch = False
    _failed(adapter.evaluate_sample(_toy_sample()).values)


def test_a_baseline_reads_as_many_columns_as_its_pool_has_variables() -> None:
    """srbf's own baselines read the first ``n_variables`` columns (their pool's width); the row says which."""
    model = _RaisingModel()
    model.n_variables = 2
    x = np.ones((8, 3))
    wide = EvaluationSample(x_support=x, y_support=np.ones((8, 1)), x_validation=np.empty((0, 3)),
                            y_validation=np.empty((0, 1)), metadata={"benchmark_eq_id": "wide"})
    assert _evaluate_refiner_baseline(model, wide, every=True).values["inputs_used"] == [0, 1]
    assert "inputs_used" not in _evaluate_refiner_baseline(model, _toy_sample(), every=True).values   # one column: all read


class _SteppedWallClock:
    """``time.time`` for a machine whose wall clock is stepped back an hour mid-fit, as an NTP correction can."""

    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


class _ClockSteppingModel:
    """A model whose fit takes 10 ms, during which the wall clock is stepped back an hour, and returns nothing usable."""

    generation_config = None
    _results: list = []

    def __init__(self, clock: _SteppedWallClock) -> None:
        self.clock = clock

    def fit(self, *args, **kwargs):
        self.clock.now -= 3600.0
        time.sleep(0.01)

    def predict(self, *args, **kwargs):
        raise ValueError("nothing to predict with")


@pytest.fixture
def stepped_clock(monkeypatch) -> _SteppedWallClock:
    clock = _SteppedWallClock()
    monkeypatch.setattr(time, "time", clock)
    return clock


def _timed(values) -> None:
    # the fit returned, so it is timed, and its time is the 10 ms it took, not the hour the wall clock moved
    assert values.get("fit_time") is not None, values.get("error")
    assert 0.005 <= values["fit_time"] < 60.0, values["fit_time"]


def test_refiner_baseline_times_a_fit_on_the_monotonic_clock(stepped_clock) -> None:
    _timed(_evaluate_refiner_baseline(_ClockSteppingModel(stepped_clock), _toy_sample(), every=True).values)


def test_e2e_adapter_times_a_fit_on_the_monotonic_clock(stepped_clock) -> None:
    class Regressor(E2ERegressor):
        def fit(self, *args, **kwargs):
            _ClockSteppingModel(stepped_clock).fit()
            super().fit(*args, **kwargs)

    adapter = E2EAdapter.__new__(E2EAdapter)
    adapter._estimator = Regressor(None)                    # E2E decoded no formula
    adapter.debug = False
    _timed(adapter.evaluate_sample(_toy_sample()).values)


def test_nesymres_adapter_times_a_fit_on_the_monotonic_clock(stepped_clock) -> None:
    def fitfunc(*args, **kwargs):
        _ClockSteppingModel(stepped_clock).fit()
        return nesymres_output(["(x_1)"], [float("nan")])   # one hypothesis, and no finite fit of it

    adapter = NeSymReSAdapter.__new__(NeSymReSAdapter)
    adapter.model, adapter.fitfunc, adapter.simplipy_engine = _ClockSteppingModel(stepped_clock), fitfunc, None
    adapter.remove_padding = False
    adapter.debug = False
    adapter._max_variables = None
    adapter._warned_feature_mismatch = False
    _timed(adapter.evaluate_sample(_toy_sample()).values)


def test_no_fit_time_in_srbf_is_read_off_the_wall_clock() -> None:
    # The Flash-ANSR and oracle adapters and the workers need their methods to run; this reads every fit time srbf
    # computes, in process or in a worker, and finds none that calls time.time().
    import ast
    from pathlib import Path

    import srbf

    root = Path(srbf.__file__).resolve().parent
    found = []
    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Assign):
                continue
            names = {t.id if isinstance(t, ast.Name) else
                     t.slice.value if isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant) else None
                     for t in node.targets}
            if "fit_time" in names and any(
                    isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "time"
                    and isinstance(c.func.value, ast.Name) and c.func.value.id == "time" for c in ast.walk(node.value)):
                found.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not found, f"fit times read off the wall clock: {found}"
