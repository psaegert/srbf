import numpy as np
import pytest
from simplipy import SimpliPyEngine

from symbolic_data import LampleChartonCatalog
from srbf.baselines.lample_charton_model import LampleChartonModel  # noqa: E402


@pytest.fixture(scope="module")
def simplipy_engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("acj-4-llm_0.15", install=True)


def _build_toy_pool(engine: SimpliPyEngine) -> LampleChartonCatalog:
    # Deterministic pool with a single variable skeleton to keep the test fast and stable.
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
            "kwargs": {"low": 4, "high": 4, "min_value": 4, "max_value": 4},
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

    # Pre-populate the cached skeletons so sampling is deterministic.
    pool.skeletons = {("x1",)}
    return pool


def _build_multivar_pool(engine: SimpliPyEngine) -> LampleChartonCatalog:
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
            "kwargs": {"low": 4, "high": 4, "min_value": 4, "max_value": 4},
        },
    }

    pool = LampleChartonCatalog.from_dict(
        skeletons={("x1",)},
        simplipy_engine=engine,
        sample_strategy=sample_strategy,
        literal_prior={"name": "normal", "kwargs": {"loc": 0, "scale": 1}},
        variables=["x1", "x2", "x3"],
        support_sampler_config=support_sampler_config,
    )

    pool.skeletons = {("x1",)}
    return pool


def test_fit_and_predict_identity(simplipy_engine: SimpliPyEngine) -> None:
    pool = _build_toy_pool(simplipy_engine)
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

    X = np.linspace(-1.0, 1.0, 8).reshape(-1, 1)
    y = X.copy()

    model.fit(X, y)

    assert len(model._results) == 1
    preds = model.predict(X)
    np.testing.assert_allclose(preds.squeeze(), y.squeeze(), atol=1e-3)
    # Ensure we can recover the expression string for user display.
    expr = model.get_expression()
    assert expr in (["x1"], "x1")


def test_truncates_extra_columns(simplipy_engine: SimpliPyEngine) -> None:
    pool = _build_toy_pool(simplipy_engine)
    model = LampleChartonModel(
        simplipy_engine=simplipy_engine,
        catalog=pool,
        samples=1,
        unique=True,
        ignore_holdouts=True,
        seed=1,
        n_restarts=1,
        refiner_p0_noise=None,
    )

    x_primary = np.linspace(-1.0, 1.0, 6)
    noise = np.random.RandomState(1).normal(scale=0.25, size=x_primary.shape)
    X = np.stack([x_primary, noise], axis=1)
    y = x_primary.reshape(-1, 1)

    model.fit(X, y)

    preds = model.predict(X)
    np.testing.assert_allclose(preds.squeeze(), y.squeeze(), atol=1e-3)


def test_pads_missing_columns(simplipy_engine: SimpliPyEngine) -> None:
    pool = _build_multivar_pool(simplipy_engine)
    model = LampleChartonModel(
        simplipy_engine=simplipy_engine,
        catalog=pool,
        samples=1,
        unique=True,
        ignore_holdouts=True,
        seed=2,
        n_restarts=1,
        refiner_p0_noise=None,
    )

    X = np.linspace(-1.0, 1.0, 6).reshape(-1, 1)
    y = X.copy()

    model.fit(X, y)

    preds = model.predict(X)
    np.testing.assert_allclose(preds.squeeze(), y.squeeze(), atol=1e-3)


def test_zero_samples_returns_empty(simplipy_engine: SimpliPyEngine) -> None:
    pool = _build_toy_pool(simplipy_engine)
    model = LampleChartonModel(
        simplipy_engine=simplipy_engine,
        catalog=pool,
        samples=0,
        unique=True,
        ignore_holdouts=True,
        seed=0,
        n_restarts=1,
        refiner_p0_noise=None,
    )

    X = np.zeros((3, 1))
    y = np.zeros((3, 1))

    model.fit(X, y)

    assert model._results == []
    with pytest.raises(ValueError):
        model.predict(X)


def test_unique_sampling_uses_cached_pool(simplipy_engine: SimpliPyEngine) -> None:
    pool = _build_toy_pool(simplipy_engine)
    pool.skeletons = {("x1",), ("<constant>",)}

    model = LampleChartonModel(
        simplipy_engine=simplipy_engine,
        catalog=pool,
        samples=2,
        unique=True,
        ignore_holdouts=True,
        seed=42,
        n_restarts=1,
        refiner_p0_noise=None,
    )

    X = np.linspace(-1.0, 1.0, 5).reshape(-1, 1)
    y = X.copy()

    model.fit(X, y)

    used = {tuple(result["expression"]) for result in model._results}
    assert used == {("x1",), ("<constant>",)}
    with pytest.raises(IndexError):
        model.predict(X, nth_best=5)


def test_a_seeded_sample_is_the_same_in_every_process() -> None:
    """The pool keeps its skeletons in a set, ordered by the interpreter's hash seed; a seeded sample must not follow
    that order, or the same seed samples (and fits) other skeletons in another process."""
    import json
    import os
    import subprocess
    import sys

    code = (
        "import json, types\n"
        "from srbf.baselines.lample_charton_model import LampleChartonModel\n"
        "m = LampleChartonModel.__new__(LampleChartonModel)\n"
        "m.samples, m.seed, m.unique, m.ignore_holdouts = 6, 7, True, True\n"
        "m._pool = types.SimpleNamespace(skeletons={(op, 'x1', f'x{i}') for op in ('+', '*', '-') for i in range(1, 15)})\n"
        "print(json.dumps(m._sample_skeletons()))\n"
    )
    samples = []
    for hash_seed in ("0", "1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        samples.append(json.loads(out.stdout.strip().splitlines()[-1]))
    assert all(sample == samples[0] for sample in samples), samples
    assert len({tuple(s) for s in samples[0]}) == 6
