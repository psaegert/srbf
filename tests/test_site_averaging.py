"""The design-based average the results site and srbf analyze use (owner 2026-11-28; docs/averaging.md): benchmark
weights sqrt(n_b) / sum sqrt(n_b) from the problem counts alone, every problem of a benchmark the same, the stratified
variance with the subsets as strata (single-problem subsets collapsed, the pooled variance for a one-problem benchmark),
t on the Welch-Satterthwaite degrees of freedom; a rate's interval is Korn and Graubard's as R survey's svyciprop
computes it (reference values from survey 4.5, R 4.5.3, 2026-11-28)."""
import importlib.util
import json
import math
import os
import sys

import numpy as np
import pytest
from scipy import stats

_SPEC = importlib.util.spec_from_file_location(
    "site_averaging", os.path.join(os.path.dirname(__file__), "..", "scripts", "site_averaging.py"))
av = importlib.util.module_from_spec(_SPEC)
sys.modules["site_averaging"] = av   # its dataclasses look themselves up there
_SPEC.loader.exec_module(av)


def S(vals):
    vals = [float(v) for v in vals]
    return av.SetStat(len(vals), sum(vals), sum(v * v for v in vals))


@pytest.mark.parametrize("df", [1, 2, 5, 28, 200, 3.7])
def test_the_t_distribution_is_students(df):
    assert av.t_ppf(0.975, df) == pytest.approx(stats.t.ppf(0.975, df), abs=1e-9)
    for t in (-3.1, 0.2, 1.7):
        assert av.t_cdf(t, df) == pytest.approx(stats.t.cdf(t, df), abs=1e-12)


@pytest.mark.parametrize("q, a, b", [(1.0, 0.2, 2.0), (0.5, 0.5, 1.5), (3.0, 0.99, 1.01)])
def test_the_beta_quantile(q, a, b):
    assert av.beta_ppf(q / 4, a, b) == pytest.approx(stats.beta.ppf(q / 4, a, b), abs=1e-12)


def test_the_weights_are_square_roots_of_the_problem_counts():
    assert av.design_weights([100, 25, 1]) == pytest.approx([10 / 16, 5 / 16, 1 / 16])
    assert av.design_weights([100, 25, 1], q=0) == pytest.approx([1 / 3] * 3)       # each benchmark equal
    assert av.design_weights([100, 25, 1], q=1) == pytest.approx([100 / 126, 25 / 126, 1 / 126])   # each problem equal


def test_the_average_and_its_stratified_interval_by_hand():
    rng = np.random.default_rng(3)
    data = [[rng.normal(0, 1, 12), rng.normal(1, 2, 5)], [rng.normal(-1, 1, 30)], [rng.normal(2, 1, 4), rng.normal(0, 3, 9)]]
    c = av.combine_nested([[S(x) for x in g] for g in data])
    nb = np.array([sum(x.size for x in g) for g in data], float)
    w = np.sqrt(nb) / np.sqrt(nb).sum()
    mu = sum(wb * np.concatenate(g).mean() for wb, g in zip(w, data))
    terms = [(wb ** 2 * (x.size / n) ** 2 * x.var(ddof=1) / x.size, x.size - 1) for wb, g, n in zip(w, data, nb) for x in g]
    var = sum(t for t, _ in terms)
    df = var ** 2 / sum(t * t / d for t, d in terms)
    half = stats.t.ppf(0.975, df) * math.sqrt(var)
    assert (c.mu, c.se, c.df) == pytest.approx((mu, math.sqrt(var), df), rel=1e-12)
    assert (c.lo, c.hi) == pytest.approx((mu - half, mu + half), rel=1e-9)
    assert c.weights == pytest.approx(list(w)) and (c.S, c.U, c.n) == (3, 5, float(nb.sum()))
    assert c.p == pytest.approx(2 * stats.t.sf(abs(mu) / math.sqrt(var), df), rel=1e-9)


def test_one_set_is_its_mean_with_the_t_interval_over_its_problems():
    x = np.array([1.0, 2.5, 0.5, 4.0, 3.0])
    c = av.combine([S(x)])
    half = stats.t.ppf(0.975, 4) * x.std(ddof=1) / math.sqrt(5)
    assert (c.mu, c.lo, c.hi, c.df) == pytest.approx((x.mean(), x.mean() - half, x.mean() + half, 4.0), rel=1e-9)


def test_single_problem_subsets_collapse_and_a_one_problem_benchmark_takes_the_pooled_variance():
    g = [S([1.0, 3.0, 2.0]), S([5.0]), S([7.0])]
    assert av.strata(g) == [(3.0, 6.0, 14.0), (2.0, 12.0, 74.0)]          # the two single problems: one stratum
    assert av.strata([S([1.0, 3.0, 2.0]), S([5.0])]) == [(4.0, 11.0, 39.0)]   # one single problem joins the largest
    # a benchmark of one problem: w^2 times the pooled within-subset variance, on its degrees of freedom
    groups = [[S([1.0, 2.0, 4.0])], [S([10.0, 12.0])], [S([6.0])]]
    w = av.design_weights([3, 2, 1])
    pooled = (np.var([1, 2, 4], ddof=1) * 2 + np.var([10, 12], ddof=1)) / 3
    var, df, H = av.stratified(groups, w)
    want = [w[0] ** 2 * np.var([1, 2, 4], ddof=1) / 3, w[1] ** 2 * np.var([10, 12], ddof=1) / 2, w[2] ** 2 * pooled]
    assert var == pytest.approx(sum(want), rel=1e-12) and H == 3
    assert df == pytest.approx(sum(want) ** 2 / (want[0] ** 2 / 2 + want[1] ** 2 / 1 + want[2] ** 2 / 3), rel=1e-12)


def test_problems_without_a_value_count_in_the_weights_not_in_the_mean():
    groups = [[S([1.0, 1.0, 1.0, 1.0])], [S([0.0])]]
    c = av.combine_nested(groups, sizes=[4, 9])               # the second benchmark has 9 problems, one with a value
    assert c.weights == pytest.approx([2 / 5, 3 / 5]) and c.mu == pytest.approx(0.4)


def test_a_rate_matches_r_surveys_svyciprop_beta():
    # three benchmarks, subsets [5, 3], [8] and [2, 1, 1] (its two single problems form one stratum), problem weights
    # w_b / n_b; svymean and svyciprop(method = "beta") in R survey 4.5 on the same design
    groups = [[S([1, 0, 0, 1, 0]), S([0, 0, 1])], [S([0, 0, 0, 1, 0, 0, 0, 0.5])], [S([1, 0]), S([1]), S([0])]]
    c = av.combine_nested(groups, "rate")
    assert c.mu == pytest.approx(0.338388347648318, abs=1e-14)
    assert c.se == pytest.approx(0.127354827607855, abs=1e-14)
    assert (c.lo, c.hi) == pytest.approx((0.111208881643478, 0.639169947703677), abs=1e-12)


def test_a_rate_at_0_or_100_percent_takes_kishs_effective_size():
    groups = [[S([0] * 20)], [S([0] * 5)]]
    c = av.combine_nested(groups, "rate")
    w = av.design_weights([20, 5])
    kish = 1 / (w[0] ** 2 / 20 + w[1] ** 2 / 5)
    neff = kish * (stats.t.ppf(0.975, 24) / stats.t.ppf(0.975, 23)) ** 2
    assert (c.mu, c.lo) == (0.0, 0.0) and c.hi == pytest.approx(stats.beta.ppf(0.975, 1, neff), abs=1e-12)
    up = av.combine_nested([[S([1] * 20)], [S([1] * 5)]], "rate")
    assert (up.mu, up.hi) == (1.0, 1.0) and up.lo == pytest.approx(1 - c.hi, abs=1e-12)


def test_sensitivity_weights_and_the_marks():
    groups = [[S(np.linspace(0, 1, 400))], [S([3.0, 3.5, 2.5])]]
    eq, des, pr = (av.combine_nested(groups, q=q) for q in (0.0, 0.5, 1.0))
    assert eq.weights == pytest.approx([0.5, 0.5]) and pr.weights == pytest.approx([400 / 403, 3 / 403])
    assert eq.mu > des.mu > pr.mu
    marks = av.depends_on_weighting({0.0: [(1.0, True), (0.2, True), (0.5, False)], 0.5: [(0.5, True), (-0.1, True), (0.4, False)],
                                     1.0: [(0.1, True), (0.3, True), (0.3, True)]})
    assert marks == [False, True, True]


def test_holm():
    assert av.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_the_sites_parity_cases_are_current():
    spec = importlib.util.spec_from_file_location(
        "site_averaging_fixture", os.path.join(os.path.dirname(__file__), "..", "scripts", "site_averaging_fixture.py"))
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    with open(fixture.OUT) as fh:
        assert json.load(fh) == json.loads(json.dumps(fixture.cases())), "regenerate: python scripts/site_averaging_fixture.py"
    with open(fixture.OUT_NESTED) as fh:
        assert json.load(fh) == json.loads(json.dumps(fixture.nested_cases())), "regenerate: python scripts/site_averaging_fixture.py"
    with open(fixture.OUT_TYPED) as fh:
        assert json.load(fh) == json.loads(json.dumps(fixture.typed_cases())), "regenerate: python scripts/site_averaging_fixture.py"
