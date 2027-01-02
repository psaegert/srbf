"""The Operon worker (srbf/worker/models/operon_worker.py) without pyoperon: a stand-in regressor with the
attributes pyoperon 0.6.1's SymbolicRegressor has after fit (model_, pareto_front_ entries, stats_,
get_model_string(model, precision, names), predict(X))."""
import os
import time

import numpy as np
import pytest
from own_prediction_checks import check_the_own_prediction_is_scored, judged, row

from srbf.metrics.numeric import fvu
from srbf.worker.models import operon_worker as w


class _Regressor:
    """pyoperon 0.6.1's fitted surface (pyoperon/sklearn.py: fit -> model_, pareto_front_, stats_)."""
    instances: list = []

    def __init__(self, **params):
        self.params = params
        _Regressor.instances.append(self)

    def fit(self, X, y):
        tree = "T0"
        self.model_ = tree
        self.pareto_front_ = [{"tree": tree, "length": 7, "complexity": 9, "mean_squared_error": 1e-6,
                               "minimum_description_length": -120.0, "bayesian_information_criterion": -90.0,
                               "akaike_information_criterion": -95.0},
                              {"tree": "T1", "length": 1, "complexity": 1, "mean_squared_error": 0.5,
                               "minimum_description_length": -20.0, "bayesian_information_criterion": -20.0,
                               "akaike_information_criterion": -20.0}]
        self.stats_ = {"model_length": 7, "model_complexity": 9, "generations": 3, "evaluation_count": 4096,
                       "residual_evaluations": 3000, "jacobian_evaluations": 1000}
        return self

    def get_model_string(self, model, precision=3, names=None):
        assert precision == 40 and names is not None
        if model == "T1":
            return names[0]
        return f"(0.5 + (2.0 * cbrt(({names[0]} * {names[1]}))))"

    def predict(self, X):
        return self.evaluate_model(self.model_, X)

    def evaluate_model(self, model, X):     # float32 in and out, one value per row
        points = np.asarray(X, dtype=np.float32)
        if model == "T1":
            return points[:, 0]
        return np.float32(0.5) + np.float32(2.0) * np.cbrt(points[:, 0] * points[:, 1])


@pytest.fixture
def fake_operon(monkeypatch):
    _Regressor.instances = []
    monkeypatch.setattr(w, "_require_operon", lambda: _Regressor)
    return _Regressor


def _data():
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 2, size=(64, 2))
    return X, X[:, 0] * X[:, 1]


def test_the_author_configuration_the_vocabulary_and_the_budget_reach_the_regressor(fake_operon):
    X, y = _data()
    state = w.load({"max_evaluations": 4096})
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)
    params = fake_operon.instances[-1].params
    assert params["objectives"] == ["r2", "length"] and params["optimizer_iterations"] == 1
    assert params["population_size"] == 1000 and params["max_length"] == 50 and params["max_depth"] == 10
    assert params["model_selection_criterion"] == "minimum_description_length"
    assert params["n_threads"] == 1 and params["max_time"] == 86400
    assert params["max_evaluations"] == 4096
    assert params["uncertainty"] == [out["extra"]["sigma"]] and out["extra"]["sigma"] >= 0
    symbols = params["allowed_symbols"].split(",")
    assert {"cbrt", "sqrt", "exp", "log", "asin", "tanh"} <= set(symbols)
    assert {"fmin", "fmax"} <= set(symbols)          # both or neither: pyoperon 0.6.1 binds the two names crosswise
    assert not {"aq", "logabs", "sqrtabs", "powabs", "ceil", "floor"} & set(symbols)


def test_the_answer_is_spelled_in_the_benchmark_vocabulary_and_carries_the_front(fake_operon):
    X, y = _data()
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=w.load({}))
    assert out["expression"] == "(0.5 + (2.0 * rootn((v1 * v2), 3)))"
    assert "y_pred" not in out and callable(out["predict"]) and out["predict_in_fork"] is True
    extra = out["extra"]
    assert extra["generations"] == 3 and extra["evaluation_count"] == 4096 and not extra["hit_generation_cap"]
    assert extra["front"][0]["expression"].startswith("(0.5") and extra["front"][0]["length"] == 7
    # the whole front goes to srbf as the candidates, written like the answer, which is among them
    assert out["candidates"] == [m["expression"] for m in extra["front"]] and out["expression"] in out["candidates"]


def test_operon_is_scored_by_its_own_values_which_are_in_single_precision(fake_operon):
    X, y = _data()
    new, names = X[:5] + 0.25, ["v1", "v2"]
    found = row(lambda x, y, **rest: w.fit(x, y, **{**rest, "state": w.load({})}), X, y, new, y[:5], names)
    for values, points in ((found["y_pred"], X), (found["y_pred_val"], new)):
        exact = 0.5 + 2.0 * np.cbrt(points[:, 0] * points[:, 1])
        assert values.ravel().tolist() == _Regressor.evaluate_model(None, "T0", points).astype(float).tolist() != exact.tolist()
        assert np.allclose(values.ravel(), exact, rtol=1e-6)
    by = judged(found, X, y, new, y[:5], names)
    assert by.fvu_val.tolist() == [found["validation_fvu"], fvu(y[:5], np.float32(new[:, 0]))] and by.fvu_val[0] != by.fvu_val[1]


def test_the_score_is_that_of_operons_evaluation(fake_operon, monkeypatch):
    X, y = _data()
    monkeypatch.setattr(w, "noise_level", lambda x, y, n_jobs=1: 0.05)   # the forest's estimate differs from fit to fit
    check_the_own_prediction_is_scored(
        lambda x, y, **rest: w.fit(x, y, **{**rest, "state": w.load({})}),
        lambda call: monkeypatch.setattr(_Regressor, "evaluate_model", lambda self, model, X: call(X)), X, y)


def test_a_tree_that_ends_the_process_costs_only_this_member_of_the_front(fake_operon, monkeypatch):
    """Operon ends the whole process on a tree it cannot evaluate. The calls are made in a copy of it."""
    evaluate, X = _Regressor.evaluate_model, _data()[0]
    monkeypatch.setattr(_Regressor, "fit", _with_three_members(_Regressor.fit))
    monkeypatch.setattr(_Regressor, "evaluate_model",
                        lambda self, model, X: os.abort() if model == "T1" else evaluate(self, "T0" if model == "T2" else model, X))
    y = X[:, 0]
    found = row(lambda x, y, **rest: w.fit(x, y, **{**rest, "state": w.load({})}), X, y, X[:5], y[:5], ["v1", "v2"])
    own = found["candidate_predictions"]
    assert found["prediction_success"] is True and [one.error is None for one in own] == [True, False, True]
    assert "signal 6" in own[1].error and own[1].lost is False and np.array_equal(own[2].fit, own[0].fit)


def _with_three_members(fit):
    def longer(self, X, y):
        fit(self, X, y)
        self.pareto_front_.append({**self.pareto_front_[1], "tree": "T2"})
        return self

    return longer


def test_the_libraries_are_loaded_with_the_worker_not_in_a_fit(monkeypatch):
    """Loading pyoperon and scikit-learn takes longer than a small search and says nothing about the data."""
    loaded = []
    monkeypatch.setattr(w, "_require_operon", lambda: loaded.append("pyoperon") or _Regressor)
    monkeypatch.setattr(w, "_require_forest", lambda: loaded.append("scikit-learn"))
    w.load({})
    assert sorted(loaded) == ["pyoperon", "scikit-learn"]


def test_srbf_passes_no_seed(fake_operon, monkeypatch):
    """srbf seeds no method: pyoperon draws its own seed (``random_state=None``) and the noise estimate's forest is
    unseeded, as in the author's wrapper; the row records no seed."""
    ensemble = pytest.importorskip("sklearn.ensemble")
    forests, real = [], ensemble.RandomForestRegressor

    def forest(**kwargs):
        forests.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(ensemble, "RandomForestRegressor", forest)
    X, y = _data()
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=w.load({}))
    assert "random_state" not in fake_operon.instances[-1].params and "seed" not in out["extra"]
    assert forests == [{"n_jobs": 1}]


def test_a_side_experiment_replaces_settings_and_the_default_leaves_them(fake_operon):
    X, y = _data()
    w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=w.load({}))
    assert fake_operon.instances[-1].params["optimizer_iterations"] == 1
    srbench_2021 = {"objectives": ["r2"], "optimizer_iterations": 5, "population_size": 500, "pool_size": 500,
                    "allowed_symbols": "add,sub,mul,div,exp,log,sin,cos,sqrt,square,constant,variable"}
    w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=w.load({"config": srbench_2021}))
    params = fake_operon.instances[-1].params
    assert params["objectives"] == ["r2"] and params["optimizer_iterations"] == 5 and params["pool_size"] == 500
    assert "square" in params["allowed_symbols"] and params["max_length"] == 50


def test_nested_cube_roots_are_rewritten_inside_out():
    assert w.rootn_spelling("cbrt((x1 + cbrt(x2)))") == "rootn((x1 + rootn(x2, 3)), 3)"
    assert w.rootn_spelling("sqrt(x1)") == "sqrt(x1)"
    with pytest.raises(ValueError, match="unbalanced"):
        w.rootn_spelling("cbrt((x1)")


def test_the_configuration_names_only_arguments_the_real_regressor_takes():
    pyoperon_sklearn = pytest.importorskip("pyoperon.sklearn")
    import inspect

    accepted = set(inspect.signature(pyoperon_sklearn.SymbolicRegressor.__init__).parameters)
    assert set(w.AUTHOR_CONFIG) | {"allowed_symbols", "max_evaluations", "uncertainty", "random_state"} <= accepted


def test_threads_are_a_resource_default_one_and_all_means_every_cpu(fake_operon):
    import os
    X, y = _data()
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=w.load({}))
    assert fake_operon.instances[-1].params["n_threads"] == 1 and out["extra"]["threads"] == 1
    state = w.load({"threads": "all", "config": {"optimizer_iterations": 5}})
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)
    params = fake_operon.instances[-1].params
    assert params["n_threads"] == len(os.sched_getaffinity(0)) == out["extra"]["threads"]
    assert params["optimizer_iterations"] == 5 and params["population_size"] == 1000
    assert w.load({"threads": 8})["threads"] == 8
    for bad in (0, -1, "many", 2.5, True):
        with pytest.raises(ValueError, match="threads"):
            w.load({"threads": bad})


def test_the_generation_limit_never_ends_a_search_before_the_evaluation_budget(fake_operon):
    """The author's 1,000 generations are a backstop, not a budget: below his 10^6 evaluations the limit is his, above
    it the limit grows so that the evaluation count stays the only budget."""
    assert w.AUTHOR_CONFIG["generations"] == 1000
    for k in range(10, 28):
        budget = 2 ** k
        limit = w.generation_limit(budget)
        assert limit >= 1000
        assert limit * w.AUTHOR_CONFIG["population_size"] > budget      # each generation costs >= population_size
    assert w.generation_limit(999_000) == 1000                           # the author's own budget: his limit
    assert w.generation_limit(2 ** 23) == 8390                           # where 1,000 used to end every search
    assert w.generation_limit(2 ** 23, {"pool_size": 500}) == 16779      # the pool, not the population, sets the cost
    assert w.generation_limit(2 ** 23, {"generations": 50}) == 50        # a config that sets it keeps it
    X, y = _data()
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=w.load({"max_evaluations": 2 ** 23}))
    assert fake_operon.instances[-1].params["generations"] == 8390
    assert out["extra"]["generation_limit"] == 8390 and not out["extra"]["hit_generation_cap"]


def test_the_worker_times_the_search_and_not_the_writing_of_its_models(fake_operon, monkeypatch):
    """``fit_time`` is the noise estimate and Operon's fit; writing the answer and the front member as text comes
    after the clock."""
    delay, write = 0.2, _Regressor.get_model_string

    def slow(self, *args, **kwargs):
        time.sleep(delay)
        return write(self, *args, **kwargs)

    monkeypatch.setattr(_Regressor, "get_model_string", slow)
    X, y = _data()
    started = time.perf_counter()
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=w.load({}))
    elapsed = time.perf_counter() - started
    assert 0 < out["fit_time"] and elapsed - out["fit_time"] >= 2 * delay
