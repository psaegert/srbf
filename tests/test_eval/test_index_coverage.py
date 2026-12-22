"""The index's interval on simulated suites (docs/headline.md, How sure is the index?): over many suites whose problems are
drawn anew, it covers the index a full timing gives as often as it says, and its standard error is the estimates' spread.
A reduced version of the simulation the design was chosen with. Four wrong versions of the interval or the estimate have
to fail the same bounds, or the bounds check nothing. Where many fits fail, one of them, the interval centred on the
budget's time, is too wide by too little to be told apart (its standard error is 1.11 times the spread, 1.29 times
without failures)."""
import math
from typing import NamedTuple

import numpy as np
import pytest

from srbf import aggregate as ag
from srbf import headline as hl
from srbf import timing_order as to

TYPES = ("synthetic", "scientific", "handcrafted", "measured")
#: log10 seconds of the method's seven budgets: from every problem timed down to 16 of them.
CENTRES = np.array([-2.4, -1.5, -0.6, 0.3, 1.2, 2.1, 2.7])
BUDGETS = list(range(1, CENTRES.size + 1))
#: How much slower than the average each type is, in log10 seconds. Stored timings of three of the types lie closer
#: together (a standard deviation of 0.06 between them in the median over 320 budgets): further apart here, so that an
#: interval centred on the budget's time instead of the type's shows its error.
APART = {"synthetic": -0.3, "scientific": -0.1, "handcrafted": 0.1, "measured": 0.3}
#: The share of failed fits per type: none, or that of the method that fails most.
FAIL = {"no failures": dict.fromkeys(TYPES, 0.0),
        "many failures": {"handcrafted": 0.09, "measured": 0.46, "scientific": 0.33, "synthetic": 0.33}}
REPEATS = 300
MUTANTS = ("areas only", "1 / lambda only", "not expanded", "centred on the budget")
CAUGHT = {"no failures": set(MUTANTS), "many failures": set(MUTANTS) - {"centred on the budget"}}


class Suite(NamedTuple):
    """48 benchmarks of 4 to 200 problems, 12 of each type, with effects of their own that every replicate keeps."""
    keys: list
    kind: np.ndarray
    bench: np.ndarray
    weight: np.ndarray
    problems: list
    meta: dict
    slow: np.ndarray
    hard: np.ndarray
    fail: np.ndarray


def _suite(scenario):
    rng = np.random.default_rng(20261222)
    sizes = {f"b{i:02d}": int(n) for i, n in enumerate(np.round(np.geomspace(4, 200, 48)))}
    kinds = {c: TYPES[i % 4] for i, c in enumerate(sizes)}
    own = {c: c for c in sizes}
    weights = ag.problem_weights({c: [[1.0]] * n for c, n in sizes.items()}, benchmarks=own, types={c: [kinds[c]] * n for c, n in sizes.items()})
    keys = [(c, i) for c, n in sizes.items() for i in range(n)]
    v = np.array([weights[c][i] for c, i in keys])
    rate = np.array([FAIL[scenario][kinds[c]] for c in sizes])
    fail = np.where(rate > 0, rng.beta(np.maximum(rate, 1e-9) * 2, (1 - rate) * 2), 0.0)
    return Suite(keys, np.array([kinds[c] for c, _ in keys]), np.repeat(np.arange(len(sizes)), list(sizes.values())), v / v.sum(),
                 to.suite_problems(sizes, benchmarks=own, subsets={}, types=kinds),
                 dict(benchmarks=own, subsets=None, types={c: {i: kinds[c] for i in range(n)} for c, n in sizes.items()}),
                 0.4 * rng.normal(size=len(sizes)) + np.array([APART[kinds[c]] for c in sizes]), 0.7 * rng.normal(size=len(sizes)), fail)


def _coefficients(tau):
    """The index and its derivatives by the budgets' log10 times, for a front area of 1 at one budget and 0 elsewhere."""
    unit, seconds = np.eye(len(tau)), 10.0 ** np.asarray(tau)
    return (np.array([hl.time_index(BUDGETS, seconds, e) for e in unit]), np.array([hl.time_index_gradient(BUDGETS, seconds, e) for e in unit]))


def _average(s, z):
    out = {}
    for (c, _), x in zip(s.keys, z.tolist()):
        out.setdefault(c, []).append(x)
    return hl.average_over_problems(out, benchmarks=s.meta["benchmarks"], subsets=None,
                                    types={c: list(t.values()) for c, t in s.meta["types"].items()})


def _mutant(s, order, m, area, times, which):
    """The estimate and its interval as :func:`srbf.headline.index_over_problems` would give them with one mistake (or
    none: ``which=None``): no time error; the times weighted by 1 / lambda; the residuals without 1 / lambda; the
    residuals from the budget's time instead of the type's."""
    at = {k: i for i, k in enumerate(s.keys)}
    share = {t: float(s.weight[s.kind == t].sum()) for t in TYPES}
    tau, parts = [], []
    for timed, t_b in zip(m.timing, times):
        types = {}
        for t in t_b.counted:
            size = (s.kind == t).sum() if timed.sample is None else timed.sample.sizes[t]
            rows = to.type_prefix(order, t, int(size))
            lam = to.inclusion(order["types"][t]["weight"], int(size))[:len(rows)]
            answered = np.array([timed.fits[p] is not None for p in rows])
            i, y = np.array([at[p] for p in rows])[answered], np.log10([timed.fits[p] for p in rows if timed.fits[p] is not None])
            lam = np.asarray(lam)[answered]
            c = (1.0 if which == "1 / lambda only" else s.weight[i]) / lam
            types[t] = (i, y, lam, c, float(c @ y / c.sum()), size == (s.kind == t).sum())
        parts.append(types)
        tau.append(sum(share[t] * x[4] for t, x in types.items()) / sum(share[t] for t in types))
    value, slope = _coefficients(tau)
    z, g = area @ value, s.weight @ area @ slope
    for b, types in enumerate(() if which == "areas only" else parts):
        for t, (i, y, lam, c, mean, full) in types.items():
            k, n = i.size, int((s.kind == t).sum())
            a = 1.0 if full else math.sqrt(k * (n - 1) / ((k - 1) * n))
            away = y - (tau[b] if which == "centred on the budget" else mean)
            z[i] += g[b] * share[t] / sum(share[u] for u in types) * a * away / ((1.0 if which == "not expanded" else lam) * c.sum())
    return _average(s, z)


def _simulate(scenario, repeats=REPEATS, mutants=MUTANTS):
    """Per replicate the index with every problem timed, and the estimate, standard error and interval of the code and of
    every mutant: ``{name: array of (value, se, lo, hi)}`` and the truth, the mean of the full timing's index."""
    s, rng = _suite(scenario), np.random.default_rng(7)
    n, full, got = len(s.keys), [], {name: [] for name in ("srbf", *mutants)}
    for r in range(repeats):
        slow = 0.25 * rng.standard_t(4, n)
        hard = 0.5 * (0.5 * slow / 0.35 + math.sqrt(0.75) * rng.normal(size=n))           # slower problems are harder
        y = CENTRES + (s.slow[s.bench] + slow)[:, None] + 0.08 * rng.normal(size=(n, CENTRES.size))
        ok = rng.random(n) >= s.fail[s.bench]
        area = np.where(ok[:, None], 0.85 / (1 + np.exp(-1.6 * (CENTRES - 0.5 - (s.hard[s.bench] + hard)[:, None]))), 0.0)
        tau = [np.mean([np.average(y[pick, b], weights=s.weight[pick]) for t in TYPES for pick in [ok & (s.kind == t)]])
               for b in range(CENTRES.size)]                                               # the four types weigh the same
        full.append(float(s.weight @ (area @ _coefficients(tau)[0])))

        order = to.build_order(s.problems, int(rng.integers(2 ** 32)))
        timing = []
        for b in range(CENTRES.size):
            seconds = dict(zip(s.keys, np.where(ok, 10.0 ** y[:, b], np.nan).tolist()))
            fits = {}
            while (step := to.next_step(order, fits)).outcome is None:
                fits.update({p: None if math.isnan(seconds[p]) else seconds[p] for p in step.missing})
            timing.append(hl.Timed(fits, step.outcome))
        areas = {}
        for (c, i), a in zip(s.keys, area.tolist()):
            areas.setdefault(c, {})[i] = a
        m = hl.Measurements(BUDGETS, areas, timing, order)
        index = hl.index_over_problems(m, **s.meta)
        got["srbf"].append((index.value, index.se, index.lo, index.hi))
        times = hl.budget_times(m, **s.meta)
        if r == 0:                                       # without a mistake, the mutants' code is srbf's
            same = _mutant(s, order, m, area, times, None)
            assert (same.value, same.se, same.lo, same.hi) == pytest.approx(got["srbf"][0], rel=1e-9)
        for name in mutants:
            x = _mutant(s, order, m, area, times, name)
            got[name].append((x.value, x.se, x.lo, x.hi))
    return {name: np.array(rows) for name, rows in got.items()}, float(np.mean(full))


def _readout(rows, truth):
    value, se, lo, hi = rows.T
    sd = value.std(ddof=1)
    return {"coverage": float(np.mean((lo <= truth) & (truth <= hi))), "se/sd": float(math.sqrt(np.mean(se ** 2)) / sd),
            "bias/sd": float((value.mean() - truth) / sd), "rmse/sd": float(math.sqrt(np.mean((value - truth) ** 2)) / sd)}


def _passes(x):
    """Coverage within three Monte Carlo standard errors of 0.95 (300 replicates: 0.0126 each)."""
    return (0.915 <= x["coverage"] <= 0.985 and 0.8 <= x["se/sd"] <= 1.25 and abs(x["bias/sd"]) <= 0.5
            and x["rmse/sd"] <= 1.15)


@pytest.mark.parametrize("scenario", list(FAIL))
def test_the_interval_covers_the_index_of_a_full_timing(scenario):
    got, truth = _simulate(scenario)
    out = {name: _readout(rows, truth) for name, rows in got.items()}
    assert _passes(out["srbf"]), out
    assert CAUGHT[scenario] <= {name for name in MUTANTS if not _passes(out[name])}, out
