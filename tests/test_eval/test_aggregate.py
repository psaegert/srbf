"""srbf.aggregate.average: averages over problem sets from per-problem run values, for each kind of value."""
import math

import numpy as np
import pytest

from srbf import aggregate as ag


def test_a_problems_value_is_the_mean_of_its_runs():
    assert ag.problem_value([1.0, 3.0]) == 2.0
    assert ag.problem_value([1.0, math.inf, None, float("nan")]) == 1.0      # only finite values count
    assert ag.problem_value([math.inf, None]) is None
    assert ag.problem_value([True, False, None], "rate") == pytest.approx(1 / 2)   # a run without a value is undefined
    assert ag.problem_value([None, float("nan")], "rate") is None                 # undefined for every run: no value
    assert ag.problem_value([False, False], "rate") == 0.0                        # a failed run is a miss
    assert ag.problem_value([4.0, 0.25], "ratio") == 0.0                      # log2: the geometric mean is 1


def test_a_mean_is_the_design_average_of_the_sets_means():
    problems = {"a": [[1.0, 1.0], [3.0, math.inf]], "b": [[10.0], [12.0], [14.0]], "c": [[math.inf]]}
    got = ag.average(problems, "mean")
    want = ag.combine([ag.SetStat(2, 4.0, 10.0), ag.SetStat(3, 36.0, 440.0)], "normal")   # c has no finite value
    assert (got.value, got.lo, got.hi) == pytest.approx((want.mu, want.lo, want.hi))
    assert got.n_sets == 2 and got.n_problems == 5


def test_a_rate_is_the_design_average_with_korn_graubards_interval():
    problems = {"a": [[1, 1]] * 8, "b": [[0, 0]] * 8, "c": [[1, 0], [1, 1], [0, 0], [1, 1]]}
    got = ag.average(problems, "rate")
    want = ag.combine([ag.SetStat(8, 8.0, 8.0), ag.SetStat(8, 0.0, 0.0), ag.SetStat(4, 2.5, 2.25)], "rate")
    assert (got.value, got.lo, got.hi) == pytest.approx((want.mu, want.lo, want.hi))
    one = ag.average({"a": [[1, 1]] * 8}, "rate")
    assert one.value == 1.0 == one.hi and 0.5 < one.lo < 1.0     # one set: its plain rate


def test_a_ratio_is_a_geometric_mean():
    got = ag.average({"a": [[2.0], [4.0]], "b": [[0.5], [0.25]]}, "ratio")
    assert got.value == pytest.approx(1.0) and got.lo < 1.0 < got.hi


def test_a_median_weighs_each_problem_as_the_average_does():
    # a set of 1,000 problems near 0 and two of 20 near 10 and 20: weights sqrt(1000) : sqrt(20) : sqrt(20), every
    # problem of a set the same, so the median is the weighted median of the problems
    problems = {"big": [[0.001 * i] for i in range(1000)], "mid": [[10.0 + 0.01 * i] for i in range(20)],
                "far": [[20.0 + 0.01 * i] for i in range(20)]}
    got = ag.average(problems, "median")
    w = ag.design_weights([1000, 20, 20])
    assert list(got.weights.values()) == pytest.approx(w)
    pts = sorted([(x[0], w[0] / 1000) for x in problems["big"]] + [(x[0], w[1] / 20) for x in problems["mid"]]
                 + [(x[0], w[2] / 20) for x in problems["far"]])
    cum = np.cumsum([p[1] for p in pts])
    assert got.value == pts[int(np.searchsorted(cum, 0.5 - 1e-12))][0]
    assert got.lo <= got.value <= got.hi
    # a non-finite value counts at its end of the scale
    worst = ag.average({"a": [[1.0], [2.0], [-math.inf]]}, "median")
    assert worst.value == 1.0


def test_an_unknown_kind_is_refused_and_no_values_give_nothing():
    with pytest.raises(ValueError):
        ag.average({"a": [[1.0]]}, "mode")
    assert ag.average({"a": [[None]]}, "mean") is None


# ---- benchmarks > subsets: the catalogs of one benchmark are its subsets --------------------------------------------
# A benchmark split over several catalogs for hosting or format reasons (a licence repository, fixed-point companions,
# its formulas and its data) has them as subsets: problems within subsets within benchmarks; every problem counts once,
# the benchmark weighs the square root of all its problems, and the weights are keyed by benchmark.
_SPLIT = {"feynman": [[1.0, 1.0], [3.0, 2.0], [0.5]], "feynman-restricted": [[7.0], [9.0, 8.0]],
          "feynman-points": [[2.0], [2.5]], "nguyen": [[10.0], [12.0], [14.0], [11.0]],
          "keijzer": [[0.25, 0.5], [4.0]]}
_RATES = {"feynman": [[1, 1], [0, 1], [0, 0]], "feynman-restricted": [[1], [1, 1]], "feynman-points": [[0], [0]],
          "nguyen": [[1], [0], [1], [1]], "keijzer": [[0, 0], [1]]}
_BENCHMARKS = {"feynman": "feynman", "feynman-restricted": "feynman", "feynman-points": "feynman"}


def _fields(a):
    return (a.value, a.lo, a.hi, a.n_problems, a.n_sets, a.weights)


def _stat(problems, kind="mean"):
    vals = [ag.problem_value(runs, kind) for runs in problems]
    vals = [v for v in vals if v is not None]
    return ag.SetStat(len(vals), float(sum(vals)), float(sum(v * v for v in vals)))


@pytest.mark.parametrize("kind", ag.KINDS)
def test_the_catalogs_of_one_benchmark_are_its_subsets(kind):
    problems = _RATES if kind == "rate" else _SPLIT
    got = ag.average(problems, kind, benchmarks=_BENCHMARKS)
    assert got.n_sets == 3 and got.n_subsets == 5 and set(got.weights) == {"feynman", "nguyen", "keijzer"}
    assert set(got.subset_weights["feynman"]) == {"feynman", "feynman-restricted", "feynman-points"}
    assert got.n_problems == 13     # every problem once, whichever catalog it is in
    for bench, w in got.weights.items():
        assert sum(got.subset_weights[bench].values()) == pytest.approx(w)
    assert sum(got.weights.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("kind", ["mean", "rate", "ratio"])
def test_a_split_benchmark_is_the_hand_nested_computation(kind):
    """The groups combine_nested() is given, built by hand: one group per benchmark, one SetStat per catalog."""
    problems = _RATES if kind == "rate" else _SPLIT
    groups = [[_stat(problems[c], kind) for c in ("feynman", "feynman-restricted", "feynman-points")],
              [_stat(problems["nguyen"], kind)], [_stat(problems["keijzer"], kind)]]
    want = ag.combine_nested(groups, "rate" if kind == "rate" else "normal")
    got = ag.average(problems, kind, benchmarks=_BENCHMARKS)
    back = (lambda x: 2.0 ** x) if kind == "ratio" else (lambda x: x)
    assert (got.value, got.lo, got.hi) == (back(want.mu), back(want.lo), back(want.hi))
    assert list(got.weights.values()) == want.weights
    assert ag.nest_sets({c: _stat(p, kind) for c, p in problems.items()}, _BENCHMARKS) == groups


def test_a_catalog_without_a_benchmark_is_a_benchmark_of_its_own():
    got = ag.average(_SPLIT, "mean", benchmarks={"feynman-points": "feynman"})
    assert set(got.weights) == {"feynman", "feynman-restricted", "nguyen", "keijzer"}
    assert set(got.subset_weights["feynman"]) == {"feynman", "feynman-points"}
    assert ag.by_benchmark(_SPLIT, {"feynman-points": "feynman"})["feynman"] == _SPLIT["feynman"] + _SPLIT["feynman-points"]
    assert list(ag.merge_sets({c: _stat(p) for c, p in _SPLIT.items()}, _BENCHMARKS)) == ["feynman", "nguyen", "keijzer"]


def test_problems_carry_their_own_subsets():
    """A problem's subset is named per problem (the authors' part of the benchmark); a catalog without names, or a
    problem with an empty one, is in the subset named after its catalog, and one subset name in two catalogs of a
    benchmark is one subset."""
    nested = ag.nest({"srsd": [[1.0], [2.0], [3.0], [4.0]], "srsd-points": [[5.0]], "other": [[6.0]]},
                     {"srsd": "srsd", "srsd-points": "srsd"},
                     {"srsd": ["easy", "hard", None, "easy"], "srsd-points": ["hard"]})
    assert nested == {"srsd": {"easy": [[1.0], [4.0]], "hard": [[2.0], [5.0]], "srsd": [[3.0]]}, "other": {"other": [[6.0]]}}
    with pytest.raises(ValueError, match="2 subsets for 3 problems"):
        ag.nest({"a": [[1.0], [2.0], [3.0]]}, None, {"a": ["x", "y"]})
    got = ag.average({"a": [[1.0], [2.0], [9.0], [10.0]]}, "mean", subsets={"a": ["lo", "lo", "hi", "hi"]})
    assert got.n_sets == 1 and got.n_subsets == 2 and set(got.subset_weights["a"]) == {"lo", "hi"}


def test_problems_without_a_value_still_count_in_their_benchmarks_weight():
    """A benchmark's weight comes from all its problems, with a value or not: the same for every method and metric."""
    got = ag.average({"a": [[1.0]] * 16, "b": [[2.0]] + [[None]] * 8}, "mean")
    assert got.weights == pytest.approx({"a": 4 / 7, "b": 3 / 7}) and got.value == pytest.approx(4 / 7 + 6 / 7)
    assert got.n_problems == 17


def test_the_sensitivity_weightings():
    problems = {"a": [[float(i)] for i in range(100)], "b": [[0.0], [1.0], [2.0], [3.0]]}
    eq, des, pr = (ag.average(problems, "mean", q=q) for q in (0.0, 0.5, 1.0))
    assert (eq.weights["a"], des.weights["a"], pr.weights["a"]) == pytest.approx((0.5, 10 / 12, 100 / 104))
    assert eq.value < des.value < pr.value and des.q == 0.5


@pytest.mark.parametrize("kind", ag.KINDS)
def test_every_catalog_its_own_benchmark_changes_nothing(kind):
    problems = _RATES if kind == "rate" else _SPLIT
    plain = ag.average(problems, kind)
    assert _fields(ag.average(problems, kind, benchmarks={c: c for c in problems})) == _fields(plain)
    assert _fields(ag.average(problems, kind, benchmarks={})) == _fields(plain)
    stats = {c: ag.SetStat(len(p), float(len(p)), float(len(p))) for c, p in problems.items()}
    assert ag.merge_sets(stats, {}) == stats


@pytest.mark.parametrize("typed", [True, False])
def test_problem_weights_are_the_averages_own(typed):
    """problem_weights gives every problem its weight in average(kind="mean"): weighted by them the values sum to the
    average's value, under every weighting, typed or not, and problems without a value weigh 0."""
    import random
    rng = random.Random(7 if typed else 8)
    checked = 0
    for _ in range(150):
        problems, benchmarks, subsets, types = {}, {}, {}, {}
        for c in range(rng.randint(1, 6)):
            k = rng.randint(1, 7)
            problems[f"c{c}"] = [[rng.random()] if rng.random() > 0.2 else [None] for _ in range(k)]
            benchmarks[f"c{c}"] = f"b{rng.randint(0, 3)}"
            subsets[f"c{c}"] = [rng.choice(["s1", "s2", None]) for _ in range(k)]
            types[f"c{c}"] = [rng.choice(["synthetic", "measured", "scientific", None]) for _ in range(k)]
        for q in (0.0, 0.5, 1.0):
            for split in ag.SPLIT_RULES:
                kw = dict(benchmarks=benchmarks, subsets=subsets, q=q, types=types if typed else None, split=split)
                avg = ag.average(problems, "mean", **kw)
                w = ag.problem_weights(problems, **kw)
                values = {c: [ag.problem_value(r, "mean") for r in rows] for c, rows in problems.items()}
                assert all(x == 0.0 for c in w for x, v in zip(w[c], values[c]) if v is None)
                if avg is None:
                    assert all(x == 0.0 for ws in w.values() for x in ws)
                    continue
                assert math.fsum(x * v for c in w for x, v in zip(w[c], values[c]) if v is not None) == \
                    pytest.approx(avg.value, abs=1e-13)
                checked += 1
    assert checked > 500
