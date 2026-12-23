"""The fitter's Levenberg-Marquardt search (``srbf.fit.refiner``), its derivatives (``srbf.fit.derivatives``), the unit
its errors are squared in, and the constants the ladder leaves alone."""
from __future__ import annotations

import math

import numpy as np
import pytest
from simplipy import SimpliPyEngine

from srbf.fit import ConstantLadderConfig, Refiner, derivatives, target_variance
from srbf.fit import refiner as refiner_module
from srbf.fit.derivatives import Derivatives
from srbf.fit.refiner import literal_value
from srbf.fit.scoring import FLOAT64_EPS, error_unit
from srbf.fit.spelling import short_spellings

X = np.linspace(0.3, 2.7, 40).reshape(-1, 1)
#: Arguments inside each operator's domain, where they are not all of 0.2 .. 0.8.
BINARY_ARGUMENTS = {"pow": (1.7, 2.3), "rootn": (1.7, 3.0), "logn": (2.5, 1.3)}


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("acj-4-llm_0.15", install=True)


def _fit(engine: SimpliPyEngine, tokens: list[str], y: np.ndarray, start: list[float] | None, X: np.ndarray = X) -> Refiner:
    return Refiner(simplipy_engine=engine, n_variables=X.shape[1]).fit(
        tokens, X, y.reshape(-1, 1), p0=None if start is None else np.asarray(start), p0_noise=None, n_restarts=1,
        method="curve_fit_lm", converge_error="ignore", refine_scope="placeholders")


def _slope_errors(tokens: list[str], constants: list[float]) -> np.ndarray:
    """The largest relative gap between each derivative and its central difference."""
    names = [t for t in tokens if t.startswith("c") and t[1:].isdigit()]
    found = Derivatives.of(tokens, names, literal_value)
    assert found is not None
    at = np.asarray(constants, dtype=float)
    columns, _ = found(X, at)
    gaps = []
    for k in range(len(at)):
        step = np.zeros_like(at)
        step[k] = 1e-6 * max(1.0, abs(at[k]))
        central = (found(X, at + step)[1] - found(X, at - step)[1]) / (2 * step[k])
        gaps.append(np.max(np.abs(columns[:, k] - central) / (1e-3 + np.abs(central))))
    return np.asarray(gaps)


@pytest.mark.parametrize("operator", sorted(derivatives._UNARY))
def test_an_operator_of_one_argument_has_its_derivative(operator):
    # the argument c0 * x1 + c1 covers 0.26 .. 0.74
    assert np.all(_slope_errors([operator, "+", "*", "c0", "x1", "c1"], [0.2, 0.2]) < 1e-5)


@pytest.mark.parametrize("operator", sorted(derivatives._BINARY))
def test_an_operator_of_two_arguments_has_its_derivatives(operator):
    first, second = BINARY_ARGUMENTS.get(operator, (0.6, 0.4))
    if operator == "rootn":     # the index is an integer: only the radicand is fitted
        assert np.all(_slope_errors([operator, "*", "c0", "x1", "3"], [first]) < 1e-5)
    else:
        assert np.all(_slope_errors([operator, "+", "c0", "*", "0.1", "x1", "+", "c1", "*", "0.1", "x1"], [first, second]) < 1e-5)


def test_the_check_of_the_derivatives_sees_a_wrong_one(monkeypatch):
    monkeypatch.setitem(derivatives._UNARY, "sin", (np.sin, lambda a, v: np.sin(a)))
    assert np.any(_slope_errors(["sin", "+", "*", "c0", "x1", "c1"], [0.2, 0.2]) > 0.1)


@pytest.mark.parametrize("tokens", [[op, "+", "*", "<constant>", "x1", "0.2"] for op in sorted(derivatives._UNARY)]
                         + [["pow", "*", "<constant>", "x1", "3"], ["rootn", "*", "<constant>", "x1", "3"],
                            ["logn", "2.5", "*", "<constant>", "x1"], ["/", "x1", "<constant>"]], ids=" ".join)
@pytest.mark.parametrize("constant", [0.2, -0.05])
def test_the_values_beside_the_derivatives_are_the_engine_s(engine, tokens, constant):
    refiner = _fit(engine, tokens, X[:, 0], [0.2])
    with np.errstate(all="ignore"):
        expected = np.broadcast_to(np.asarray(refiner.expression_lambda(X[:, 0], constant), dtype=float), len(X))
        found = refiner._derivatives(X, np.asarray([constant]))[1]
    np.testing.assert_allclose(found, expected, rtol=1e-14)


def test_an_operator_without_a_derivative_is_fitted_with_numerical_differences(engine):
    tokens = ["*", "<constant>", "erfc", "*", "<constant>", "x1"]
    y = 1.5 * np.asarray([math.erfc(0.8 * x) for x in X[:, 0]])
    found = _fit(engine, tokens, y, [1.0, 1.0])
    assert found._derivatives is None
    np.testing.assert_allclose(found.all_constants_values[0][0], [1.5, 0.8], rtol=1e-6)


def test_a_fit_is_solved_to_round_off(engine):
    y = 3.25 * np.exp(-1.75 * X[:, 0]) + 0.125
    found = _fit(engine, ["+", "*", "<constant>", "exp", "*", "<constant>", "x1", "<constant>"], y, [1.0, -1.0, 0.0])
    np.testing.assert_allclose(found.all_constants_values[0][0], [3.25, -1.75, 0.125], rtol=1e-12)


def test_a_search_that_cannot_improve_any_more_is_not_a_failure(engine):
    """``x1 / c`` from the wrong side ends on a plateau: no step changes the error by more than round-off. With ``ftol``
    exactly 0, MINPACK reports such an end as a failure."""
    for start in np.random.default_rng(0).normal(0.0, 5.0, 60):
        assert _fit(engine, ["/", "x1", "<constant>"], X[:, 0] / 2.0, [start]).valid_fit


def test_a_constant_that_starts_at_zero_moves(engine):
    """At 0 the test step is relative to 1: relative to the constant it would be 0, and the constant would stay."""
    found = _fit(engine, ["+", "x1", "<constant>"], X[:, 0] + 0.75, [0.0])
    np.testing.assert_allclose(found.all_constants_values[0][0], [0.75], rtol=1e-12)


def test_a_derivative_too_small_to_show_counts_as_zero(engine):
    """``c1`` adds 1e-30 to values around 1e3: no step of it changes a prediction, so the search leaves it where it is."""
    y = 1e3 * X[:, 0]
    found = _fit(engine, ["+", "*", "<constant>", "x1", "*", "1e-30", "<constant>"], y, [1.5, 2.0])
    assert found.all_constants_values[0][0][1] == 2.0
    np.testing.assert_allclose(found.all_constants_values[0][0][0], 1e3, rtol=1e-12)


def test_the_best_point_is_kept_when_the_evaluations_run_out(engine, monkeypatch):
    """A search that has used up its evaluations returns the best constants it has seen, with no covariance."""
    seen: list[float] = []

    def endless(errors, p0, Dfun=None, maxfev=0, **options):
        """A search that comes close to the solution once, moves away and never ends."""
        for k in range(maxfev + 1):
            at = np.asarray([2.001 if k == 7 else 5.0 + k])
            seen.append(float(np.sum(errors(at) ** 2)))
        raise AssertionError("the limit was not applied")

    monkeypatch.setattr(refiner_module, "leastsq", endless)
    found = _fit(engine, ["*", "<constant>", "x1"], 2.0 * X[:, 0], [1.0])
    constants, covariance, _ = found.all_constants_values[0]
    assert constants == [2.001] and np.all(np.isinf(covariance))
    assert len(seen) == 200 * (1 + 1)       # 200 (k + 1) evaluations for one constant


def test_a_set_of_derivatives_counts_as_one_evaluation_per_constant(engine, monkeypatch):
    calls = []

    def endless(errors, p0, Dfun=None, maxfev=0, **options):
        while True:
            errors(p0)
            Dfun(p0)
            calls.append(1)

    monkeypatch.setattr(refiner_module, "leastsq", endless)
    assert _fit(engine, ["+", "*", "<constant>", "x1", "<constant>"], 2.0 * X[:, 0], [1.0, 1.0]).valid_fit
    assert len(calls) == 200        # 200 (2 + 1) evaluations: one for the errors, two for the derivatives, 200 times


def test_a_search_that_never_saw_a_finite_error_fails(engine, monkeypatch):
    def endless(errors, p0, Dfun=None, maxfev=0, **options):
        for _ in range(maxfev + 1):
            errors(np.asarray([np.nan]))
        raise AssertionError("the limit was not applied")

    monkeypatch.setattr(refiner_module, "leastsq", endless)
    assert not _fit(engine, ["*", "<constant>", "x1"], 2.0 * X[:, 0], [1.0]).valid_fit


@pytest.mark.parametrize("y, unit", [([0.3, -0.7], 1.0), ([1.0, 1.0], 2.0), ([5.0, -9.0], 16.0), ([0.0, 0.0], 1.0),
                                     ([np.nan, np.inf, 3.0], 4.0), ([], 1.0), ([1.7e308], 2.0 ** 1023), ([1e-300], 2.0 ** -996)])
def test_the_error_unit_is_the_power_of_two_above_the_largest_target(y, unit):
    assert error_unit(np.asarray(y)) == unit


@pytest.mark.parametrize("exponent", [-140, 0, 150, 160, 290])
def test_the_size_of_the_targets_does_not_change_the_fit(engine, exponent):
    """At 1e160 the square of an error of the targets' size is beyond the largest float."""
    size = 10.0 ** exponent
    y = size * (3.0 * X[:, 0] + 2.0)
    found = _fit(engine, ["+", "*", "<constant>", "x1", "*", "<constant>", repr(size)], y, [1.0, 1.0], X=size * X)
    constants, _, loss = found.all_constants_values[0]
    np.testing.assert_allclose(constants, [3.0, 2.0], rtol=1e-12)
    assert loss / target_variance(y) < 1e-25


def test_the_fvu_does_not_depend_on_the_unit():
    y = np.asarray([3.0, 5.0, 11.0, 2.0])
    error = np.asarray([0.1, -0.2, 0.05, 0.3])
    assert np.mean((error / error_unit(y)) ** 2) / target_variance(y) == pytest.approx(np.mean(error ** 2) / np.var(y), rel=1e-15)


def test_short_constants_are_the_ones_their_rounding_reaches():
    config = ConstantLadderConfig()
    found = short_spellings([0.6834, 0.1 + 0.2, 3.0, 6.67408e-11, math.pi, 123456789.0, -2.5e10], config)
    assert {i: s.tokens for i, s in found.items()} == {0: ("0.6834",), 2: ("3",), 3: ("6.67408e-11",), 6: ("-25000000000.0",)}
    assert all(s.value == v for s, v in zip(found.values(), (0.6834, 3.0, 6.67408e-11, -2.5e10)))
    assert short_spellings([0.5], ConstantLadderConfig(digits=())) == {}


def test_the_floor_of_the_tests_is_the_scorer_s():
    assert FLOAT64_EPS == np.finfo(float).eps
