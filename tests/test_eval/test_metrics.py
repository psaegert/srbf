"""Unit tests for evaluation metric helpers."""
from __future__ import annotations

import random

import numpy as np
import pytest
import zss

from srbf.metrics.bootstrap import bootstrapped_metric_ci
from srbf.metrics.numeric import fvu, is_perfect_fit
from srbf.metrics.symbolic import total_nestedness
from srbf.metrics.zss import build_tree, zss_tree_edit_distance


def test_fvu_perfect_fit_is_zero() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert fvu(y, y) == 0.0
    assert bool(is_perfect_fit(y, y))


def test_fvu_moderate_bad_fit_is_finite_and_not_perfect() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    yp = np.array([1.0, 2.0, 3.0, 4.0, 500.0])
    val = fvu(y, yp)
    assert np.isfinite(val) and val > 0.0
    assert not is_perfect_fit(y, yp)


def test_fvu_non_finite_prediction_is_inf() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert fvu(y, np.array([1.0, 2.0, 3.0, 4.0, np.inf])) == np.inf
    assert not is_perfect_fit(y, np.array([1.0, 2.0, 3.0, 4.0, np.inf]))


def test_fvu_divergent_finite_prediction_does_not_spuriously_perfect_fit() -> None:
    # Regression: a finite-but-divergent prediction whose squared residual overflows
    # float64 used to collapse to fvu == 0.0 (spurious is_perfect_fit) via the 1/ss_res
    # rescale. It must report a terrible fit, not a perfect one.
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    yp = np.array([1.0, 2.0, 3.0, 4.0, 1e167])
    assert fvu(y, yp) > np.finfo(np.float32).eps
    assert not is_perfect_fit(y, yp)


def test_fvu_large_magnitude_good_fit_still_recovers() -> None:
    # The overflow fallback must NOT punish a genuinely good fit on large-magnitude data
    # (where the squared residual can overflow even though the relative error is tiny).
    y = np.array([1e160, 2e160, 3e160, 4e160, 5e160])
    yp = y * (1.0 + 1e-9)
    assert bool(is_perfect_fit(y, yp))


class _FixedIndices:
    """Generator-like stub: returns a fixed index matrix from ``integers`` (duck-typed rng)."""

    def __init__(self, indices: np.ndarray, expected_size: tuple[int, int] | None = None) -> None:
        self.indices = indices
        self.expected_size = expected_size

    def integers(self, low: int, high: int, size: tuple[int, int]) -> np.ndarray:
        if self.expected_size is not None:
            assert size == self.expected_size
        return self.indices


def test_bootstrap_returns_constant_interval_when_samples_identical() -> None:
    data = np.array([1.0, 2.0, 3.0], dtype=float)
    repeats = 5
    indices = np.tile(np.arange(len(data)), (repeats, 1))

    median, lower, upper = bootstrapped_metric_ci(
        data, np.mean, n=repeats, interval=0.9,
        rng=_FixedIndices(indices, expected_size=(repeats, len(data))))
    expected_mean = float(np.mean(data))

    assert median == pytest.approx(expected_mean)
    assert lower == pytest.approx(expected_mean)
    assert upper == pytest.approx(expected_mean)


def test_bootstrap_handles_percentage_interval_and_nd_samples() -> None:
    data = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=float)
    n_samples = 4
    indices = np.array([
        [0, 0],
        [1, 1],
        [0, 1],
        [1, 0],
    ])

    def test_metric(sample) -> np.ndarray:
        return float(sample[0, 0])

    median, lower, upper = bootstrapped_metric_ci(
        data, test_metric, n=n_samples, interval=80,
        rng=_FixedIndices(indices, expected_size=(n_samples, len(data))))

    assert median == pytest.approx(1.0)
    assert lower == pytest.approx(0.0)
    assert upper == pytest.approx(2.0)


def test_bootstrap_is_bit_reproducible_with_int_seed() -> None:
    data = np.random.default_rng(3).normal(size=50)
    a = bootstrapped_metric_ci(data, np.mean, n=200, rng=7)
    b = bootstrapped_metric_ci(data, np.mean, n=200, rng=7)
    assert a == b
    c = bootstrapped_metric_ci(data, np.mean, n=200, rng=np.random.default_rng(7))
    assert a == c


def test_bootstrap_unseeded_default_still_estimates() -> None:
    data = np.random.default_rng(4).normal(loc=2.0, size=200)
    median, lower, upper = bootstrapped_metric_ci(data, np.mean, n=500)
    assert lower <= median <= upper
    assert median == pytest.approx(2.0, abs=0.5)


def test_build_tree_converts_prefix_to_expected_structure() -> None:
    operators = {"+": 2, "*": 2}
    tree = build_tree(["+", "x1", "*", "x2", "x3"], operators)

    assert tree.label == "+"
    left, right = tree.children
    assert left.label == "x1"
    assert right.label == "*"

    mul_left, mul_right = right.children
    assert mul_left.label == "x2"
    assert mul_right.label == "x3"


def test_zss_tree_edit_distance_is_zero_for_identical_trees() -> None:
    operators = {"+": 2, "*": 2}
    expression = ["+", "x1", "*", "x2", "x3"]

    distance = zss_tree_edit_distance(expression, list(expression), operators)

    assert distance == pytest.approx(0.0)


def test_zss_tree_edit_distance_detects_label_changes() -> None:
    operators = {"+": 2, "*": 2}

    distance = zss_tree_edit_distance(["+", "x", "y"], ["*", "x", "y"], operators)

    assert distance == pytest.approx(1.0)


def test_zss_tree_edit_distance_detects_structural_changes() -> None:
    operators = {"+": 2, "*": 2}

    distance = zss_tree_edit_distance(["+", "x", "y"], ["+", "x", "*", "y", "z"], operators)

    assert distance > 1.0


TREE_OPERATORS = {"+": 2, "*": 2, "pow": 2, "sin": 1, "neg": 1, "sqrt": 1}
TREE_LEAVES = ("x1", "x2", "x13", "<constant>", "2", "-3.75")


def _random_formula(rng: random.Random, size: int, shape: str) -> list[str]:
    """A prefix expression of ``size`` tokens: with long left arms, with long right arms, or mixed."""
    if size == 1:
        return [rng.choice(TREE_LEAVES)]
    if size == 2 or rng.random() < 0.25:
        return [rng.choice(("sin", "neg", "sqrt"))] + _random_formula(rng, size - 1, shape)
    left = {"left": size - 2, "right": 1, "mixed": rng.randint(1, size - 2)}[shape if rng.random() < 0.8 else "mixed"]
    return [rng.choice(("+", "*", "pow"))] + _random_formula(rng, left, shape) + _random_formula(rng, size - 1 - left, shape)


def _package_distance(a: list[str], b: list[str]) -> float:
    """The distance as the zss package computes it, node by node."""
    return float(zss.simple_distance(build_tree(a, TREE_OPERATORS), build_tree(b, TREE_OPERATORS)))


def _pairs() -> list[tuple[list[str], list[str]]]:
    rng = random.Random(20261223)
    sizes, shapes = (1, 2, 3, 5, 8, 13, 21, 34), ("left", "right", "mixed")
    return [(_random_formula(rng, rng.choice(sizes), rng.choice(shapes)), _random_formula(rng, rng.choice(sizes), rng.choice(shapes)))
            for _ in range(200)]


@pytest.mark.parametrize("entries", [2 ** 25, 300])            # all subtrees in one block; and in many
def test_the_tree_edit_distance_is_the_zss_package_s(monkeypatch, entries) -> None:
    monkeypatch.setattr("srbf.metrics.zss.TABLE_ENTRIES", entries)
    for a, b in _pairs():
        assert zss_tree_edit_distance(a, b, TREE_OPERATORS) == _package_distance(a, b), (a, b)


def test_the_comparison_with_the_zss_package_sees_another_cost(monkeypatch) -> None:
    monkeypatch.setattr("srbf.metrics.zss.editdistance.eval", lambda a, b: int(a != b))
    assert any(zss_tree_edit_distance(a, b, TREE_OPERATORS) != _package_distance(a, b) for a, b in _pairs())


def test_an_empty_expression_is_a_tree_of_one_node() -> None:
    empty = ["<EMPTY>"]
    for a, b in (([], ["x1"]), (["+", "x1", "x2"], []), ([], [])):
        assert zss_tree_edit_distance(a, b, TREE_OPERATORS) == _package_distance(a or empty, b or empty)


@pytest.mark.parametrize("arm", ["left", "right"])
def test_the_tree_edit_distance_of_long_formulas(arm) -> None:
    """Sums of 400 terms: ten renamed variables cost one character each, and a missing term its two labels."""
    def total(leaves: list[str]) -> list[str]:
        if arm == "left":
            return ["+"] * (len(leaves) - 1) + leaves
        return [token for leaf in leaves[:-1] for token in ("+", leaf)] + leaves[-1:]

    leaves = [f"x{i % 9 + 1}" for i in range(400)]
    renamed = ["y" + leaf[1:] if i % 40 == 7 else leaf for i, leaf in enumerate(leaves)]
    assert zss_tree_edit_distance(total(leaves), total(renamed), TREE_OPERATORS) == 10
    assert zss_tree_edit_distance(total(leaves), total(leaves[:200] + leaves[201:]), TREE_OPERATORS) == len("+") + len("x1")


# --- WP1: bootstrap_band (shape-agnostic sibling of bootstrapped_metric_ci) ---

def test_bootstrap_band_scalar_matches_bootstrapped_metric_ci():
    from srbf.metrics.bootstrap import bootstrap_band
    data = np.random.default_rng(5).normal(size=40)
    rng_a = np.random.default_rng(11)
    rng_b = np.random.default_rng(11)
    est, lo, hi = bootstrap_band(data, np.nanmean, n=300, rng=rng_a)
    m, l, u = bootstrapped_metric_ci(data, np.nanmean, n=300, rng=rng_b)
    assert (float(est), float(lo), float(hi)) == (m, l, u)


def test_bootstrap_band_profile_rows_give_pointwise_bands():
    from srbf.metrics.bootstrap import bootstrap_band
    rng = np.random.default_rng(6)
    # 60 rows x 4-point profiles with column means ~ [0, 1, 2, 3]
    data = rng.normal(loc=[0.0, 1.0, 2.0, 3.0], scale=0.5, size=(60, 4))
    est, lo, hi = bootstrap_band(data, np.nanmean, n=500, rng=0)
    assert est.shape == lo.shape == hi.shape == (4,)
    assert np.all(lo <= est) and np.all(est <= hi)
    np.testing.assert_allclose(est, [0.0, 1.0, 2.0, 3.0], atol=0.3)


NESTING_ARITY = {"+": 2, "-": 2, "*": 2, "/": 2, "pow": 2, "rootn": 2,
                 "sin": 1, "cos": 1, "exp": 1, "log": 1, "abs": 1, "neg": 1, "inv": 1}


@pytest.mark.parametrize("prefix, depth", [
    (["x1"], 0),
    (["sin", "x1"], 1),
    (["+", "sin", "x1", "cos", "x1"], 1),
    (["sin", "cos", "x1"], 2),
    (["sin", "+", "x1", "cos", "x2"], 2),                        # a binary operator does not break the nesting
    (["exp", "+", "sin", "x1", "cos", "x1"], 2),
    (["+", "x1", "neg", "x2"], 0),                               # x1 - x2, as SimpliPy spells it
    (["*", "x1", "inv", "x2"], 0),                               # x1 / x2
    (["neg", "sin", "cos", "x1"], 2),
    (["rootn", "x1", "<constant>"], 0),                          # roots and powers are binary operators
    (["sin", "pow", "exp", "x1", "<constant>"], 2),
    (["*", "<constant>", "abs", "log", "x1"], 2),
])
def test_function_nesting_is_the_most_functions_on_a_path_to_a_leaf(prefix, depth) -> None:
    """Owner 2026-10-09: nesting counts the functions applied, sin(x) = 1 and sin(cos(x)) = 2, as the deepest
    stack of them; neg and inv spell subtraction and division and do not count."""
    assert total_nestedness(prefix, NESTING_ARITY) == depth


@pytest.mark.parametrize("prefix", [["sin"], ["+", "x1"], ["x1", "x2"], []])
def test_function_nesting_needs_one_expression_tree(prefix) -> None:
    with pytest.raises(ValueError):
        total_nestedness(prefix, NESTING_ARITY)
