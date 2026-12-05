"""Averages over benchmarks > subsets > problems (srbf.aggregate.combine_nested): the design-based average.

The structure is fixed in advance (a problem's subset, else its catalog). Benchmark weights sqrt(n_b) come from the
problem counts alone; within a benchmark every problem weighs the same, so its subsets weigh their share of its
problems; the interval is the stratified variance with the subsets as strata (docs/averaging.md)."""
import json
import math
import os
import time

import numpy as np
import pytest
from scipy import stats

from srbf import aggregate as ag


def _set(n, mean, var):
    """A subset of n problems with this mean and (sample) variance."""
    return ag.SetStat(n, n * mean, (n - 1) * var + n * mean * mean)


@pytest.mark.parametrize("scale", ["normal", "rate"])
def test_benchmarks_of_one_subset_are_the_sets_combined(scale):
    rng = np.random.default_rng(3)
    for _ in range(20):
        sets = []
        for n in rng.choice([1, 2, 5, 40, 300], int(rng.choice([1, 2, 3, 8, 29]))):
            if scale == "rate":
                k = float(rng.binomial(n, rng.uniform()))
                sets.append(ag.SetStat(int(n), k, k))
            else:
                x = rng.normal(rng.normal(0, 2), 1.5, n)
                sets.append(ag.SetStat(int(n), float(x.sum()), float((x * x).sum())))
        a, b = ag.combine(sets, scale), ag.combine_nested([[s] for s in sets], scale)
        assert (a.mu, a.lo, a.hi, a.weights, a.p) == (b.mu, b.lo, b.hi, b.weights, b.p)
        assert [x for g in b.subset_weights for x in g] == pytest.approx(b.weights, rel=1e-15)


def test_means_by_hand():
    # benchmark A: subsets of 10 problems (mean 1, variance 1) and 30 (mean 3, variance 4); benchmark B: 9 problems
    # (mean 7, variance 2). Weights sqrt(40) : sqrt(9); A's mean is its problems' mean, (10 + 90) / 40 = 2.5.
    c = ag.combine_nested([[_set(10, 1.0, 1.0), _set(30, 3.0, 4.0)], [_set(9, 7.0, 2.0)]])
    wa, wb = math.sqrt(40) / (math.sqrt(40) + 3), 3 / (math.sqrt(40) + 3)
    assert c.mu == pytest.approx(wa * 2.5 + wb * 7.0, rel=1e-12)
    terms = [(wa ** 2 * (10 / 40) ** 2 * 1.0 / 10, 9), (wa ** 2 * (30 / 40) ** 2 * 4.0 / 30, 29), (wb ** 2 * 2.0 / 9, 8)]
    var = sum(t for t, _ in terms)
    assert c.se == pytest.approx(math.sqrt(var), rel=1e-12)
    assert c.df == pytest.approx(var ** 2 / sum(t * t / d for t, d in terms), rel=1e-12)
    assert [x for g in c.subset_weights for x in g] == pytest.approx([wa * 0.25, wa * 0.75, wb])


def test_a_subsets_weight_is_its_share_of_its_benchmarks_problems():
    # however different a benchmark's subsets are, they weigh their share of its problems: the publication's parts
    # cannot change a benchmark's weight, nor a subset's within it
    alike = ag.combine_nested([[_set(40, 1.0, 1.0), _set(10, 1.0, 1.0)], [_set(50, 0.0, 1.0)]])
    apart = ag.combine_nested([[_set(40, 1.0, 1.0), _set(10, 9.0, 1.0)], [_set(50, 0.0, 1.0)]])
    assert alike.weights == apart.weights == pytest.approx([0.5, 0.5])
    assert apart.subset_weights[0] == pytest.approx([0.4, 0.1])


def test_splitting_a_benchmark_into_subsets_changes_only_the_variance():
    a, b = _set(25, 1.0, 1.0), _set(25, 3.0, 1.0)
    whole = ag.combine_nested([[ag.SetStat(50, a.s1 + b.s1, a.s2 + b.s2)], [_set(20, 0.0, 1.0)]])
    split = ag.combine_nested([[a, b], [_set(20, 0.0, 1.0)]])
    assert split.mu == pytest.approx(whole.mu, rel=1e-12) and split.weights == pytest.approx(whole.weights)
    assert split.se < whole.se      # the strata take out the difference between the subsets


def test_the_mean_interval_covers_these_benchmarks():
    rng = np.random.default_rng(11)
    sizes = [[30, 5], [200], [8, 8, 1], [60]]
    mus = [[rng.normal(), rng.normal()], [rng.normal()], [rng.normal(), rng.normal(), rng.normal()], [rng.normal()]]
    nb = np.array([sum(g) for g in sizes], float)
    w = np.sqrt(nb) / np.sqrt(nb).sum()
    truth = sum(wb * sum(n * m for n, m in zip(g, ms)) / sum(g) for wb, g, ms in zip(w, sizes, mus))
    hits = 0
    for _ in range(2000):
        groups = [[ag.SetStat(n, float(x.sum()), float((x * x).sum())) for n, x in
                   ((n, rng.normal(m, 1.5, n)) for n, m in zip(g, ms))] for g, ms in zip(sizes, mus)]
        c = ag.combine_nested(groups)
        hits += c.lo <= truth <= c.hi
    assert 0.93 < hits / 2000 < 0.97


@pytest.mark.parametrize("p", [0.01, 0.3, 0.97])
def test_the_rate_interval_covers_these_benchmarks_near_0_and_100_percent_too(p):
    rng = np.random.default_rng(int(1000 * p))
    sizes = [[400, 30], [120], [60, 4], [800]]
    nb = np.array([sum(g) for g in sizes], float)
    w = np.sqrt(nb) / np.sqrt(nb).sum()
    rates = [[min(0.999, max(0.001, p * f)) for f in rng.uniform(0.5, 1.5, len(g))] for g in sizes]
    truth = sum(wb * sum(n * r for n, r in zip(g, rs)) / sum(g) for wb, g, rs in zip(w, sizes, rates))
    hits = 0
    for _ in range(500):
        groups = [[ag.SetStat(n, float(k), float(k)) for n, k in zip(g, rng.binomial(g, rs))] for g, rs in zip(sizes, rates)]
        c = ag.combine_nested(groups, "rate")
        assert 0.0 <= c.lo <= c.mu <= c.hi <= 1.0
        hits += c.lo <= truth <= c.hi
    assert hits / 500 > 0.92


def test_without_any_subset_of_two_problems_the_variance_is_unknown():
    c = ag.combine_nested([[ag.SetStat(1, 2.0, 4.0)], [ag.SetStat(1, 3.0, 9.0)]])
    assert c.mu == 2.5 and (c.lo, c.hi) == (-math.inf, math.inf) and c.p == 1.0
    r = ag.combine_nested([[ag.SetStat(1, 1.0, 1.0)], [ag.SetStat(1, 0.0, 0.0)]], "rate")
    assert (r.mu, r.lo, r.hi) == (0.5, 0.0, 1.0)


def test_an_average_over_the_next_releases_benchmarks_is_quick():
    """113 benchmarks of 201 subsets (the next release, scripts/averaging_structure.json): a mean and a rate in well
    under a tenth of a second each."""
    path = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "averaging_structure.json")
    sizes = json.load(open(path))["real"]
    assert (len(sizes), sum(map(len, sizes))) == (113, 201)
    rng = np.random.default_rng(5)
    means = [[_set(n, rng.normal(0, 1), 1.0) if n > 1 else ag.SetStat(1, 0.5, 0.25) for n in g] for g in sizes]
    rates = [[ag.SetStat(n, float(k), float(k)) for n, k in zip(g, rng.binomial(g, rng.uniform(0, 1, len(g))))] for g in sizes]
    t0 = time.perf_counter()
    ag.combine_nested(means, "normal")
    t1 = time.perf_counter()
    c = ag.combine_nested(rates, "rate")
    t2 = time.perf_counter()
    assert c.lo < c.mu < c.hi
    assert t1 - t0 < 0.1 and t2 - t1 < 0.1
    # the t quantile is Student's
    assert ag.t_ppf(0.975, c.df) == pytest.approx(stats.t.ppf(0.975, c.df), abs=1e-9)
