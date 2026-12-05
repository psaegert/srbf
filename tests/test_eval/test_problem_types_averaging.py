"""The four problem types counted equally (owner, 2026-12-01; docs/averaging.md): within a type, every problem of
benchmark b weighs 1 / sqrt(n_b), n_b all of b's problems in the average, normalised to 1/C per type present (T4b, the
headline); the strata are the subsets within (benchmark, type); a missing type is one untyped group, and with one type
or none the average is srbf's untyped square-root average, to the last bit (against 103c0f90b's estimator)."""
import importlib.util
import math
import os
import random
import subprocess
import sys

import numpy as np
import pytest

from srbf import aggregate as ag

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def S(vals):
    vals = [float(v) for v in vals]
    return ag.SetStat(len(vals), sum(vals), sum(v * v for v in vals))


def _estimator_at_103c0f90b():
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", "103c0f90b:src/srbf/aggregate.py"], capture_output=True,
                             text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git history with 103c0f90b is not available")
    spec = importlib.util.spec_from_loader("aggregate_103c0f90b", loader=None)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod.__name__] = mod
    exec(compile(src, "103c0f90b:src/srbf/aggregate.py", "exec"), mod.__dict__)
    return mod


def test_without_types_or_with_one_the_average_is_103c0f90b_s_to_the_last_bit():
    old = _estimator_at_103c0f90b()
    rng = random.Random(3)
    for _ in range(200):
        cats, bench, subs, one, none = {}, {}, {}, {}, {}
        for c in range(rng.choice([1, 2, 5, 12])):
            n = rng.choice([1, 2, 3, 8, 40])
            cats[f"c{c}"] = [[rng.choice([None, rng.random(), rng.gauss(0, 3), math.inf])] if rng.random() < 0.9 else []
                             for _ in range(n)]
            bench[f"c{c}"], subs[f"c{c}"] = f"b{c % 4}", [rng.choice(["x", "y", None]) for _ in range(n)]
            one[f"c{c}"], none[f"c{c}"] = ["scientific"] * n, [None] * n
        for kind in ag.KINDS:
            probs = {c: [[abs(v) if kind == "ratio" and v is not None else v for v in r] for r in rr] for c, rr in cats.items()}
            if kind == "rate":   # a rate's run without a value is undefined since 2026-12-02 (test_aggregate), a miss in
                probs = {c: [[0.0 if v is None else v for v in r] for r in rr] for c, rr in probs.items()}   # 103c0f90b
            want = old.average(probs, kind, benchmarks=bench, subsets=subs)
            for types in (None, one, none):
                got = ag.average(probs, kind, benchmarks=bench, subsets=subs, types=types)
                if want is None:
                    assert got is None
                    continue
                fields = lambda a: (a.value, a.lo, a.hi, a.weights, a.subset_weights, a.n_problems, a.n_sets)   # noqa: E731
                assert repr(fields(got)) == repr(fields(want))
    groups = [[S([1, 2, 3]), S([4])], [S([0, 5])]]
    assert ag.combine_nested(groups, types=[["measured", "measured"], ["measured"]]) == ag.combine_nested(groups)


def test_the_weights_by_hand():
    # benchmark a: 9 synthetic problems; b: 16 problems, 4 synthetic and 12 measured; c: 4 measured
    # synthetic: a 9 / 3 = 3, b 4 / 4 = 1 -> 3/4 and 1/4 of the type's 1/2; measured: b 12 / 4 = 3, c 4 / 2 = 2
    groups = [[S(np.arange(9))], [S([1, 2, 3, 4]), S(np.arange(12))], [S([0, 1, 2, 3])]]
    types = [["synthetic"], ["synthetic", "measured"], ["measured"]]
    c = ag.combine_nested(groups, types=types)
    assert c.weights == pytest.approx([0.5 * 3 / 4, 0.5 * 1 / 4 + 0.5 * 3 / 5, 0.5 * 2 / 5])
    assert c.type_shares == pytest.approx({"synthetic": 0.5, "measured": 0.5})
    want = 0.375 * 4.0 + 0.125 * 2.5 + 0.3 * 5.5 + 0.2 * 1.5
    assert c.mu == pytest.approx(want, rel=1e-12)
    # the split rule "part": each part a benchmark of its own size, sqrt(9) : sqrt(4) and sqrt(12) : sqrt(4)
    p = ag.combine_nested(groups, types=types, split="part")
    assert p.weights == pytest.approx([0.5 * 3 / 5, 0.5 * 2 / 5 + 0.5 * math.sqrt(12) / (math.sqrt(12) + 2), 0.5 * 2 / (math.sqrt(12) + 2)])
    # splitting earns nothing: under "total", b's weight in a type is its problem share of its sqrt(n_b) budget
    w = ag.type_weights([("a", "t", 9, 9), ("b", "t", 4, 16), ("b", "u", 12, 16), ("c", "u", 4, 4)])
    assert w == pytest.approx([0.5 * 3 / 4, 0.5 / 4, 0.5 * 3 / 5, 0.5 * 2 / 5])


def test_problems_without_a_value_count_in_the_weights_and_a_type_without_values_drops_out():
    groups = [[S([1.0]), ag.SetStat(0, 0.0, 0.0)], [S([3.0, 5.0])]]
    c = ag.combine_nested(groups, types=[["synthetic", "measured"], ["synthetic"]], part_sizes=[[1, 15], [4]])
    # benchmark 0 has 16 problems in all: its synthetic part weighs 1 / 4 against benchmark 1's 4 / 2; measured has no value
    assert c.weights == pytest.approx([(1 / 4) / (1 / 4 + 2), 2 / (1 / 4 + 2)])


def test_a_one_problem_unit_takes_its_types_pooled_variance():
    groups = [[S([10.0])], [S([1.0, 2.0, 4.0])], [S([100.0, 120.0])]]
    types = [["measured"], ["measured"], ["synthetic"]]
    c = ag.combine_nested(groups, types=types)
    w = ag.type_weights([(0, "measured", 1, 1), (1, "measured", 3, 3), (2, "synthetic", 2, 2)])
    pooled_measured = np.var([1, 2, 4], ddof=1)
    terms = [w[0] ** 2 * pooled_measured, w[1] ** 2 * np.var([1, 2, 4], ddof=1) / 3, w[2] ** 2 * np.var([100, 120], ddof=1) / 2]
    assert c.se ** 2 == pytest.approx(sum(terms), rel=1e-12)


def test_missing_types_form_one_untyped_group():
    groups = [[S([1, 2])], [S([5, 6])], [S([9, 9.5])]]
    c = ag.combine_nested(groups, types=[["scientific"], [None], [""]])
    assert c.type_shares == pytest.approx({"scientific": 0.5, ag.UNTYPED: 0.5})
    got = ag.average({"a": [[1], [2]], "b": [[5], [6]]}, "mean", types={"a": ["scientific", "scientific"]})
    assert got.type_shares == pytest.approx({"scientific": 0.5, ag.UNTYPED: 0.5}) and got.value == pytest.approx(3.5)


def test_a_subset_spanning_two_types_is_split_into_its_parts():
    got = ag.average({"cat": [[1.0], [2.0], [10.0], [12.0]]}, "mean", subsets={"cat": ["s", "s", "s", "s"]},
                     types={"cat": ["synthetic", "synthetic", "measured", "measured"]})
    assert got.value == pytest.approx(0.5 * 1.5 + 0.5 * 11.0) and got.n_subsets == 2
    assert got.subset_weights == {"cat": {"s": pytest.approx(1.0)}}


def test_rates_and_medians_with_types():
    probs = {"a": [[1], [1], [0], [1]], "b": [[0], [0], [1]], "c": [[1], [0]]}
    types = {"a": ["synthetic"] * 4, "b": ["measured"] * 3, "c": ["measured", "synthetic"]}
    r = ag.average(probs, "rate", types=types)
    assert 0.0 <= r.lo <= r.value <= r.hi <= 1.0 and r.type_shares == pytest.approx({"synthetic": 0.5, "measured": 0.5})
    m = ag.average({"a": [[float(i)] for i in range(10)], "b": [[100.0], [101.0]]}, "median",
                   types={"a": ["synthetic"] * 10, "b": ["measured"] * 2})
    assert m.weights == pytest.approx({"a": 0.5, "b": 0.5}) and m.lo <= m.value <= m.hi
