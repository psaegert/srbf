"""srbf's fitter, rule by rule: what the golden fixtures (tests/test_fit_fixtures.py) do not state on their own."""
from __future__ import annotations

import math

import numpy as np
import pytest

from srbf.fit import (ConstantLadderConfig, RefineConfig, Refiner, candidate_refine_seed, compute_fvu, count_constants,
                      is_constant_token, order_rows, score_from_fvu, two_part_strength)
from srbf.fit.scoring import RankingError


@pytest.fixture(scope="module")
def engine():
    from simplipy import SimpliPyEngine

    return SimpliPyEngine.load("acj-4-llm_0.15", install=True)


def test_a_seeded_generator_draws_what_the_seeded_global_stream_draws():
    """The port's premise: RandomState(s) draws what np.random draws after np.random.seed(s), call for call."""
    state = np.random.get_state()
    try:
        np.random.seed(12345)
        expected = [np.random.normal(size=3, loc=0, scale=5), np.random.uniform(size=2, low=-1, high=2),
                    np.random.standard_cauchy(size=2), np.random.choice([-1.0, 1.0], size=4)]
    finally:
        np.random.set_state(state)
    rng = np.random.RandomState(12345)
    drawn = [rng.normal(size=3, loc=0, scale=5), rng.uniform(size=2, low=-1, high=2), rng.standard_cauchy(size=2),
             rng.choice([-1.0, 1.0], size=4)]
    for x, y in zip(drawn, expected):
        assert np.array_equal(x, y)


def test_a_seeded_fit_leaves_numpys_global_stream_alone(engine):
    X = np.linspace(0.5, 3.0, 40).reshape(-1, 1)
    y = 2.5 * X[:, 0] + 0.75
    before = np.random.get_state()[1].copy()
    refiner = Refiner(simplipy_engine=engine, n_variables=1)
    refiner.fit(["+", "*", "<constant>", "x1", "<constant>"], X, y, n_restarts=3, rng=np.random.RandomState(7))
    assert np.array_equal(np.random.get_state()[1], before)
    assert refiner.valid_fit and refiner.loss < 1e-20
    assert np.allclose(sorted(refiner.all_constants_values[0][0]), [0.75, 2.5])


@pytest.mark.parametrize("noise, kwargs", [(5, {}), (1.5, {}), (["normal"], {}), ("bogus", {}),
                                           ("normal", {"type": "shift"})])
def test_an_invalid_noise_raises_before_anything_is_drawn(engine, noise, kwargs):
    """flash-ansr 0.20.1 fitted from an unperturbed start when the noise was not a string; the fitter refuses it, and
    every invalid noise raises before the generator is touched."""
    X = np.linspace(0.5, 3.0, 20).reshape(-1, 1)
    rng = np.random.RandomState(11)
    before = rng.get_state()[1].copy()
    with pytest.raises(ValueError, match="Invalid option for p0_noise"):
        refiner = Refiner(simplipy_engine=engine, n_variables=1)
        refiner.fit(["*", "<constant>", "x1"], X, 2.5 * X[:, 0], n_restarts=1, p0_noise=noise, p0_noise_kwargs=kwargs,
                    rng=rng)
    assert np.array_equal(rng.get_state()[1], before)


def test_the_same_seed_gives_the_same_fit_bit_for_bit(engine):
    """Every restart, its covariance and its loss; which starting values a seed draws is checked by the fixtures."""
    X = np.linspace(-2.0, 2.0, 30).reshape(-1, 1)
    y = np.sin(1.3 * X[:, 0]) + 0.1 * X[:, 0] ** 2
    runs = []
    for _ in range(2):
        refiner = Refiner(simplipy_engine=engine, n_variables=1)
        refiner.fit(["+", "sin", "*", "<constant>", "x1", "*", "<constant>", "pow", "x1", "2"], X, y, n_restarts=3,
                    rng=np.random.RandomState(3))
        runs.append([(c.tobytes(), np.asarray(cov).tobytes(), float(loss)) for c, cov, loss in refiner.all_constants_values])
    assert runs[0] == runs[1] and len(runs[0]) == 3


def test_stage_seeds_depend_on_the_tokens_not_on_the_pool():
    assert candidate_refine_seed(5, ("ladder", "x1")) == candidate_refine_seed(5, ["ladder", "x1"])
    assert candidate_refine_seed(5, ("ladder", "x1")) != candidate_refine_seed(5, ("canonical", "x1"))
    assert candidate_refine_seed(5, ("ladder", "x1")) != candidate_refine_seed(6, ("ladder", "x1"))
    assert 0 <= candidate_refine_seed(5, ("thaw", "3")) < 2 ** 32


def test_fvu_has_no_variance_floor_and_a_constant_target_is_exact_or_infinite():
    assert compute_fvu(2.0, 10, 4.0) == 0.5
    assert compute_fvu(2e-30, 10, 4e-30) == 0.5            # scale-invariant: no floor under a tiny variance
    assert compute_fvu(0.0, 10, 0.0) == 0.0
    assert compute_fvu(1e-300, 10, 0.0) == math.inf
    assert compute_fvu(float("nan"), 10, 1.0) == math.inf
    assert compute_fvu(3.0, 1, float("nan")) == 3.0         # one point: the raw loss


def test_score_floors_a_perfect_fit_and_refuses_an_unpriced_row_under_a_price_weight():
    eps = float(np.finfo(np.float64).eps)
    assert score_from_fvu(0.0, 3, 1, None, 0.0, 0.0, 0.0) == pytest.approx(math.log10(eps))
    assert score_from_fvu(1.0, 3, 1, None, 0.0, 0.0, 0.0, mdl=None, mdl_penalty=0.1) == math.inf
    assert score_from_fvu(1.0, 3, 1, None, 0.0, 0.0, 0.0, mdl=2000.0, mdl_penalty=0.1) == pytest.approx(0.2)
    assert two_part_strength(512) == pytest.approx(2 / (512 * math.log2(10)))
    with pytest.raises(RankingError):
        two_part_strength(0)


def test_constant_tokens():
    for token in ("<constant>", "C_3", "0", "1", "(-1)", "np.pi", "2.5", "-3", "<ieee754>"):
        assert is_constant_token(token), token
    for token in ("x1", "C_x", "</ieee754>", "<b0f>", "pow", "+"):
        assert not is_constant_token(token), token
    assert count_constants(["*", "<constant>", "pow", "x1", "2"]) == 2
    assert count_constants(None) == 0


def test_the_two_part_order_ranks_by_score_then_length_then_tokens():
    rows = [{"expression": ["+", "x1", "<constant>"], "fvu": 1e-3, "mdl": 9000.0, "score": 0.0},
            {"expression": ["x1"], "fvu": 1e-3, "mdl": 1000.0, "score": 0.0},
            {"expression": ["x2"], "fvu": float("nan"), "mdl": 1000.0, "score": 0.0}]
    ordered = order_rows(rows, 512)
    assert [r["expression"] for r in ordered] == [["x1"], ["+", "x1", "<constant>"], ["x2"]]
    assert all(r["pareto_rank"] == -1 for r in ordered)
    with pytest.raises(RankingError):
        order_rows([{"expression": ["x1"], "fvu": 1.0, "mdl": None, "score": 0.0}], 512)


def test_refine_config_checks_its_settings_and_reads_the_ladder():
    config = RefineConfig()
    assert (config.method, config.n_restarts, config.p0_noise, config.scope) == ("curve_fit_lm", 8, "normal", "fittable")
    assert config.p0_noise_kwargs == {"loc": 0.0, "scale": 5.0}
    assert isinstance(config.ladder, ConstantLadderConfig)
    assert RefineConfig(constant_ladder=False).ladder is None
    assert RefineConfig(scope="all").typed_spans == "refine"
    assert RefineConfig.from_mapping({"n_restarts": 3}).n_restarts == 3
    for bad in ({"method": "adam"}, {"n_restarts": 0}, {"p0_noise": "laplace"}, {"restarts": 3},
                {"constant_ladder": {"digits_max": 3}}):
        with pytest.raises((ValueError, TypeError)):
            RefineConfig.from_mapping(bad)


def test_the_fitter_imports_no_flash_ansr_and_its_sources_no_torch():
    import subprocess
    import sys
    from pathlib import Path

    import srbf.fit

    code = "import sys; sys.modules['flash_ansr'] = None; import srbf.fit; from srbf.fit import refine_candidate"
    subprocess.run([sys.executable, "-c", code], check=True)
    for path in Path(srbf.fit.__file__).parent.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "import torch" not in text and "flash_ansr import" not in text, path.name
