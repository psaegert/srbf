"""The timing order (srbf.timing_order): sequential Poisson keys per problem type, the interleaving that makes the
prefixes nest, the inclusion probabilities, and the gate that refuses an order that is not exactly the one
its problems and seed give (each of its checks shown failing on a tampered manifest)."""
from __future__ import annotations

import copy
import random

import numpy as np
import pytest

from srbf import timing_order as to
from srbf.aggregate import problem_weights

# the release suite's problems per type (2026-12): the interleaving must give the counts the design note states
RELEASE_COUNTS = {"handcrafted": 696, "measured": 314, "scientific": 3087, "synthetic": 10164}


def _suite(sizes_by_type: dict[str, int], seed: int = 0):
    """A small typed suite: benchmarks of mixed sizes, some split into subsets, each catalog one type."""
    rng = random.Random(seed)
    sizes, bench, subs, types = {}, {}, {}, {}
    k = 0
    for t, total in sizes_by_type.items():
        left = total
        while left:
            n = min(left, rng.choice([1, 1, 2, 3, 5, 8, 13, 40]))
            c = f"cat{k:03d}"
            sizes[c], types[c] = n, t
            bench[c] = f"bench{k // 2:03d}"            # two catalogs per benchmark, so benchmarks span types
            subs[c] = [f"s{i % 2}" for i in range(n)] if n > 3 else None
            left -= n
            k += 1
    return dict(sizes=sizes, benchmarks=bench, subsets=subs, types=types)


@pytest.fixture(scope="module")
def suite():
    return _suite({"handcrafted": 40, "measured": 20, "scientific": 150, "synthetic": 400})


@pytest.fixture(scope="module")
def manifest(suite):
    return to.build_order(to.suite_problems(**suite), seed=7, source="test")


def test_inclusion_sums_to_m_caps_at_one_and_is_proportional_below():
    rng = np.random.default_rng(1)
    w = rng.lognormal(0, 1.5, 300)
    for m in (0, 1, 4, 32, 150, 299, 300, 400):
        lam = to.inclusion(w, m)
        assert lam.sum() == pytest.approx(min(m, w.size), abs=1e-9)
        assert (lam <= 1 + 1e-12).all() and (lam >= 0).all()
        free = lam < 1 - 1e-12
        if free.sum() > 1:                              # below the cap, proportional to the weight
            ratio = lam[free] / w[free]
            assert ratio.max() - ratio.min() <= 1e-9 * ratio.max()
        if (~free).any() and free.any():                # certainty goes to the largest weights
            assert w[~free].min() >= w[free].max() * (1 - 1e-12)
    with pytest.raises(ValueError):
        to.inclusion([1.0, 0.0], 1)
    with pytest.raises(ValueError):
        to.inclusion([1.0, 2.0], -1)


def test_inclusion_matches_the_frequencies_of_sequential_poisson_sampling():
    """The first m problems by U / w are included with probability close to lambda (Ohlsson 1998: approximately)."""
    rng = np.random.default_rng(2)
    w = rng.lognormal(0, 0.8, 200)
    m, reps = 20, 4000
    hits = np.zeros(w.size)
    for _ in range(reps):
        hits[np.argsort(rng.random(w.size) / w)[:m]] += 1
    lam = to.inclusion(w, m)
    assert np.abs(hits / reps - lam).max() < 0.05
    assert np.abs(hits / reps - lam).mean() < 0.01


def test_interleaving_gives_ten_per_type_at_40_and_exhausts_the_small_types_at_8192():
    want = {40: 10, 128: 32, 1024: 256}
    for m, each in want.items():
        assert to.type_counts(RELEASE_COUNTS, m) == {t: each for t in to.INTERLEAVE}
    at_8192 = {"handcrafted": 696, "measured": 314, "scientific": 3087, "synthetic": 4095}
    assert to.type_counts(RELEASE_COUNTS, 8192) == at_8192
    assert to.type_counts(RELEASE_COUNTS, 14261) == RELEASE_COUNTS
    assert to.interleave(RELEASE_COUNTS, 8)[:4] == list(to.INTERLEAVE)


def test_every_prefix_gives_each_type_its_quarter_or_all_its_problems():
    """The share every prefix holds by construction (the gate checks a manifest's counts against this function): m / 4
    per type, a type that has run out all of its problems and its turns to the others, m in all."""
    rng = random.Random(3)
    for _ in range(300):
        counts = {t: rng.choice([1, 2, 3, 4, 5, 17, 100, 700]) for t in to.INTERLEAVE}
        m = rng.randrange(0, sum(counts.values()) + 3)
        got = to.type_counts(counts, m)
        assert sum(got.values()) == min(m, sum(counts.values()))
        for t, n in counts.items():
            assert min(n, m // len(to.INTERLEAVE)) <= got[t] <= n, (counts, m, got)


def test_every_prefix_contains_every_smaller_one(manifest):
    full = to.prefix(manifest, manifest["suite_size"])
    assert len(full) == len(set(full)) == manifest["suite_size"]
    type_of = {x: t for t, d in manifest["types"].items() for x in to.type_prefix(manifest, t, len(d["row"]))}
    previous: list = []
    for m in manifest["prefixes"]:
        p = to.prefix(manifest, m)
        assert p[:len(previous)] == previous
        assert len(p) == min(m, manifest["suite_size"])
        counts = {t: sum(1 for x in p if type_of[x] == t) for t in manifest["types"]}
        assert counts == manifest["per_prefix"][str(m)]
        previous = p


def test_a_short_type_extends_along_its_own_order(manifest):
    t = "scientific"
    ten = to.type_prefix(manifest, t, 10)
    assert to.type_prefix(manifest, t, 19)[:10] == ten
    in_40 = [x for x in to.prefix(manifest, 40) if x in set(to.type_prefix(manifest, t, 150))]
    assert in_40 == ten


def test_the_order_is_fixed_for_a_fixed_seed_and_independent_of_the_listing(suite):
    problems = to.suite_problems(**suite)
    a = to.build_order(problems, seed=7)
    shuffled = list(problems)
    random.Random(3).shuffle(shuffled)
    assert to.build_order(shuffled, seed=7) == a
    b = to.build_order(problems, seed=8)
    assert b["types"]["synthetic"]["row"] != a["types"]["synthetic"]["row"] or \
        b["types"]["synthetic"]["catalog"] != a["types"]["synthetic"]["catalog"]


def test_weights_are_srbf_design_weights_with_equal_type_shares(suite, manifest):
    shares = {t: sum(d["weight"]) for t, d in manifest["types"].items()}
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-12)
    assert all(s == pytest.approx(0.25, abs=1e-12) for s in shares.values())
    assert to.check_order(manifest, weights_from=suite) == []


def _without(suite, share=0.1):
    rng = random.Random(5)
    return {c: [i for i in range(n) if rng.random() < share] for c, n in suite["sizes"].items()}


def test_a_problem_without_an_index_is_not_in_the_order_and_counts_in_its_benchmark(suite):
    """The weights are the index's own: srbf.headline gives a problem whose front area is undefined no weight and keeps
    it in the size its benchmark's weight is taken from."""
    without = _without(suite)
    problems = to.suite_problems(**suite, without_index=without)
    order = to.build_order(problems, seed=7)
    gone = {(c, i) for c, rows in without.items() for i in rows}
    assert len(gone) > 20 and {(p.catalog, p.row) for p in problems if p.weight == 0} == gone
    listed = set(to.prefix(order, order["suite_size"]))
    assert listed.isdisjoint(gone) and len(listed) == order["suite_size"] == sum(suite["sizes"].values()) - len(gone)
    assert {c: e["without_index"] for c, e in order["catalogs"].items()} == without
    assert {c: e["size"] for c, e in order["catalogs"].items()} == suite["sizes"]
    assert to.check_order(order, weights_from={**suite, "without_index": without}) == []
    areas = {c: {i: None if i in without[c] else 1.0 for i in range(n)} for c, n in suite["sizes"].items()}
    design = {"benchmarks": suite["benchmarks"], "types": {c: [t] * suite["sizes"][c] for c, t in suite["types"].items()},
              "subsets": {c: s for c, s in suite["subsets"].items() if s is not None}}
    own = problem_weights({c: [[v] for v in rows.values()] for c, rows in areas.items()}, **design)
    assert all(p.weight == own[p.catalog][p.row] for p in problems)


def test_a_catalog_whose_problems_all_lack_an_index_stays_named(suite):
    c = next(c for c, n in suite["sizes"].items() if n > 1)
    order = to.build_order(to.suite_problems(**suite, without_index={c: range(suite["sizes"][c])}), seed=7)
    assert order["catalogs"][c]["without_index"] == list(range(suite["sizes"][c]))
    assert all(name != c for name, _ in to.prefix(order, order["suite_size"])) and to.check_order(order) == []
    with pytest.raises(ValueError, match="without an index"):
        to.suite_problems(**suite, without_index={c: [suite["sizes"][c]]})


def test_the_gate_refuses_an_order_that_leaves_out_another_problem(suite, manifest):
    """Both ways: a problem with an index that the order leaves out, and one without that it holds."""
    c = next(c for c, n in suite["sizes"].items() if n > 1)
    fewer = to.build_order(to.suite_problems(**suite, without_index={c: [1]}), seed=7)
    assert to.check_order(fewer) == []
    assert any("1 problem(s) with an index are not in the order" in p for p in to.check_order(fewer, weights_from=suite))
    assert any("problem_weights" in p for p in to.check_order(manifest, weights_from={**suite, "without_index": {c: [1]}}))


def test_suite_problems_refuses_untyped_or_unknown_types(suite):
    bad = copy.deepcopy(suite)
    c = next(iter(bad["sizes"]))
    bad["types"][c] = None
    with pytest.raises(ValueError, match="problem types"):
        to.suite_problems(**bad)
    bad["types"][c] = "physics"
    with pytest.raises(ValueError, match="problem types"):
        to.suite_problems(**bad)


def _swap_first_two(d):
    """Swap a type's first two problems in every list of its entry: each key stays U / w of its own problem and each
    lambda its own inclusion probability, so only the order is wrong."""
    for k in ("catalog", "row", "subset", "weight", "key"):
        d[k][0], d[k][1] = d[k][1], d[k][0]
    for lam in d["lambda"].values():
        lam[0], lam[1] = lam[1], lam[0]


def _tampered(manifest, change):
    m = copy.deepcopy(manifest)
    change(m)
    return m


@pytest.mark.parametrize("change, message", [
    (lambda m: m["per_prefix"]["40"].update({"handcrafted": 20, "measured": 0}), "prefix 40"),
    (lambda m: m.update({"interleave": list(reversed(to.INTERLEAVE))}), "interleave"),
    (lambda m: m["types"]["measured"]["key"].reverse(), "U / w"),
    (lambda m: _swap_first_two(m["types"]["measured"]), "ascending order"),
    (lambda m: m["types"]["synthetic"]["lambda"]["128"].__setitem__(0, 0.5), "lambda"),
    (lambda m: m.update({"seed": m["seed"] + 1}), "U / w"),
    (lambda m: m.update({"format": "srbf timing order 0"}), "format"),
    (lambda m: [m["types"]["synthetic"][k].pop() for k in ("catalog", "row", "subset", "weight", "key")], "rows"),
    (lambda m: m["types"].pop("measured"), "no problems"),
])
def test_the_gate_refuses_a_tampered_order(manifest, change, message):
    assert to.check_order(manifest) == []
    problems = to.check_order(_tampered(manifest, change))
    assert problems and any(message in p for p in problems), problems


def test_the_gate_refuses_weights_that_are_not_the_design_weights(suite, manifest):
    def scale(m):
        d = m["types"]["scientific"]
        d["weight"] = [w * 1.000001 for w in d["weight"]]
        d["key"] = [k / 1.000001 for k in d["key"]]
    problems = to.check_order(_tampered(manifest, scale), weights_from=suite)
    assert any("problem_weights" in p for p in problems), problems
    assert any("sum to" in p for p in problems), problems


def test_the_gate_refuses_an_order_whose_prefix_misses_a_type(suite):
    """A suite without measured problems gives an order whose prefixes miss a type: refused."""
    keep = {c for c, t in suite["types"].items() if t != "measured"}
    partial = {k: {c: v for c, v in d.items() if c in keep} for k, d in suite.items()}
    problems = to.check_order(to.build_order(to.suite_problems(**partial), seed=7))
    assert any("measured" in p for p in problems), problems


def test_labels_follow_the_catalog_row_each_render_row_reads():
    """A render may hold a sample of its catalog's rows: render row i takes the label of catalog row rows[i], not of
    catalog row i."""
    labels = ["synthetic", "scientific", "measured", "handcrafted"]
    assert to.labels_of_rows(labels, [3, 1], 2, catalog="c") == ["handcrafted", "scientific"]
    assert to.labels_of_rows(labels, None, 4, catalog="c") == labels
    assert to.labels_of_rows("scientific", [5, 21], 2, catalog="c") == "scientific"
    assert to.labels_of_rows(None, [5, 21], 2, catalog="c") is None


@pytest.mark.parametrize("labels, rows, size, message", [
    (["a", "b", "c"], None, 2, "3 labels for 2 problems"),
    (["a", "b", "c"], [0, 3], 2, "beyond its 3 labels"),
    (["a", "b", "c"], [0, 1, 2], 2, "3 catalog rows for 2 problems"),
])
def test_labels_of_rows_refuses_rows_it_cannot_label(labels, rows, size, message):
    with pytest.raises(ValueError, match=message):
        to.labels_of_rows(labels, rows, size, catalog="c")


# ---------------------------------------------------------------------------------------------------------------------
# the rule that times a budget (next_step)

def _sample_size(manifest, fits, problem_type, m):
    order = to.type_prefix(manifest, problem_type, m)
    return sum(fits[p] is not None for p in order)


def _run(manifest, seconds, at_least=(), fits=None, left_out=()):
    """A budget run to its end under the rule: ``seconds(problem)`` is a fit's time, None where it fails. Returns the
    outcome and the problems in the order they were fitted. ``fits``: those of an earlier call, in their order."""
    fits = dict(fits or {})
    ran = list(fits)
    for _ in range(200):
        step = to.next_step(manifest, fits, at_least, left_out)
        rows = [p for p in to.segment_rows(manifest, step.segments) if p not in step.left_out]
        if step.outcome is not None:
            assert not step.missing and rows == ran
            return step.outcome, ran
        assert rows == ran + list(step.missing) or ran == rows[:len(ran)], "a step only adds problems at the end"
        ran += step.missing
        fits.update({p: seconds(p) for p in step.missing})
    raise AssertionError("the rule did not end")


def _by_hand(manifest, seconds):
    """The rule written a second time, one problem at a time and without the module's own steps: (prefix, sizes, log10
    time or None)."""
    orders = {t: to.type_prefix(manifest, t, 10**9) for t in manifest["types"]}
    counts = {t: len(o) for t, o in orders.items()}
    suite = sum(counts.values())
    levels = [m for m in (40, 128, 1024, 8192) if m < suite] + [suite]
    for level, size in enumerate(levels):
        sizes, caps = to.type_counts(counts, size), to.type_counts(counts, levels[min(level + 1, len(levels) - 1)])
        num = den = 0.0
        for t, order in orders.items():
            k = sum(seconds(p) is not None for p in order[:sizes[t]])
            while k < 4 and sizes[t] < caps[t]:
                k += seconds(order[sizes[t]]) is not None
                sizes[t] += 1
            if k < 4:
                continue
            w = np.array(manifest["types"][t]["weight"])
            lam = to.inclusion(w, sizes[t])
            ok = [i for i in range(sizes[t]) if seconds(order[i]) is not None]
            y = np.array([np.log10(seconds(order[i])) for i in ok])
            num += w.sum() * float(np.average(y, weights=(w / lam)[ok]))
            den += w.sum()
        if not den:
            return size, sizes, None
        if size == suite or num / den >= np.log10((64, 8, 1, 1 / 8)[level]):
            return size, sizes, num / den
    raise AssertionError


@pytest.fixture(scope="module")
def large():
    """A suite beyond the 8,192 prefix, so that every band has its prefix."""
    return to.build_order(to.suite_problems(**_suite({"handcrafted": 300, "measured": 150, "scientific": 2000,
                                                      "synthetic": 6500}, seed=3)), seed=11)


@pytest.mark.parametrize("seconds, prefix", [(500.0, 40), (64.0, 40), (63.9, 128), (8.0, 128), (7.9, 1024), (1.0, 1024),
                                             (0.99, 8192), (0.125, 8192), (0.124, 8950), (1e-3, 8950)])
def test_a_budget_ends_on_the_prefix_of_its_time_band(large, seconds, prefix):
    outcome, ran = _run(large, lambda p: seconds)
    assert outcome.prefix == prefix == len(ran)
    assert outcome.seconds == pytest.approx(seconds) and outcome.label is None
    assert outcome.sizes == large["per_prefix"][str(prefix)] == outcome.answered
    assert ran[:40] == to.prefix(large, 40), "every budget starts on the same 40 problems"


@pytest.mark.parametrize("seed", range(40))
def test_the_rule_stops_where_one_problem_at_a_time_would(manifest, seed):
    """Random times and failures, some types failing often: the steps end on the same prefix and samples, with the same
    time, as the rule applied problem by problem (_by_hand), and fit no problem beyond those samples."""
    rng = np.random.default_rng(seed)
    centre = rng.uniform(-2, 2.5)
    failing = {t: rng.choice([0.0, 0.3, 0.8, 0.97]) for t in manifest["types"]}
    kind = {p: t for t in manifest["types"] for p in to.type_prefix(manifest, t, 10**9)}
    times = {p: None if rng.random() < failing[t] else float(10 ** (centre + 0.4 * rng.standard_normal()))
             for p, t in sorted(kind.items())}
    outcome, ran = _run(manifest, times.get)
    size, sizes, time = _by_hand(manifest, times.get)
    assert (outcome.prefix, outcome.sizes) == (size, sizes)
    assert (outcome.log10_time is None) == (time is None)
    if time is not None:
        assert outcome.log10_time == pytest.approx(time, abs=1e-12)
    assert len(set(ran)) == len(ran)
    assert set(ran) == set(to.prefix(manifest, size)) | {p for t, m in sizes.items() for p in to.type_prefix(manifest, t, m)}
    assert outcome.answered == {t: _sample_size(manifest, times, t, m) for t, m in sizes.items()}


def test_a_short_type_goes_on_along_its_own_order_and_no_other_does(manifest):
    """The first eight measured problems fail: measured goes on until it has 4 answered fits, the other types stay."""
    lost = set(to.type_prefix(manifest, "measured", 8))
    outcome, ran = _run(manifest, lambda p: None if p in lost else 100.0)
    assert outcome.prefix == 40 and outcome.sizes == {"handcrafted": 10, "measured": 12, "scientific": 10, "synthetic": 10}
    assert ran[40:] == to.type_prefix(manifest, "measured", 12)[10:]
    assert outcome.answered["measured"] == 4 and outcome.label is None


def test_a_type_still_short_at_the_next_prefix_is_left_out_of_the_time_and_named(manifest):
    """Case 1: no measured problem is answered. Its sample ends at its part of the 128 prefix (all of its 20 problems),
    the time is the other three types', and the label says so."""
    kind = {p: t for t in manifest["types"] for p in to.type_prefix(manifest, t, 10**9)}
    seconds = {"handcrafted": 100.0, "measured": None, "scientific": 1000.0, "synthetic": 10000.0}
    outcome, _ = _run(manifest, lambda p: seconds[kind[p]])
    assert outcome.prefix == 40 and outcome.sizes["measured"] == manifest["per_prefix"]["128"]["measured"] == 20
    assert outcome.counted == ("handcrafted", "scientific", "synthetic")
    assert outcome.log10_time == pytest.approx(3.0)            # the types weigh the same: the mean of 2, 3 and 4
    assert outcome.label == "timed on 3 of 4 types"


def test_a_budget_without_enough_answered_fits_has_no_time(manifest):
    """Case 2: three answered fits per type at most, so no type counts: no time, no move to a larger prefix."""
    answered = {p for t in manifest["types"] for p in to.type_prefix(manifest, t, 3)}
    outcome, _ = _run(manifest, lambda p: 1e-3 if p in answered else None)
    assert outcome.seconds is None and outcome.log10_time is None and outcome.counted == ()
    assert outcome.prefix == 40 and outcome.sizes == manifest["per_prefix"]["128"]
    assert outcome.label == "could not be timed, too few answered fits"


def test_further_problems_are_added_where_the_rule_stops(manifest):
    """At 100 s the rule stops on the first 40. Further problems, by number and by type, follow in the order given; what
    the budget has already run is not run again, and a number that asks for nothing new changes nothing."""
    seconds = dict.fromkeys(to.prefix(manifest, 10**9), 100.0).get
    plain, ran = _run(manifest, seconds)
    assert _run(manifest, seconds, [40, 16, ("measured", 10)]) == (plain, ran)
    outcome, more = _run(manifest, seconds, [("measured", 16), 72, ("scientific", 5)])
    assert outcome.prefix == 40 and outcome.sizes == {"handcrafted": 18, "measured": 18, "scientific": 18, "synthetic": 18}
    assert more[:40] == ran and more[40:46] == to.type_prefix(manifest, "measured", 16)[10:] and len(more) == 72
    outcome, _ = _run(manifest, seconds, [("measured", 10**6)])
    assert outcome.sizes == {"handcrafted": 10, "measured": 20, "scientific": 10, "synthetic": 10}


def test_a_budget_does_not_move_again_for_its_further_problems(manifest):
    """The further problems are fast enough to pull the time below 64 s: it is their time that counts, on this prefix."""
    first = set(to.prefix(manifest, 40))
    outcome, ran = _run(manifest, lambda p: 100.0 if p in first else 0.01, [400])
    assert outcome.prefix == 40 and len(ran) == 400 and outcome.seconds < 1


@pytest.mark.parametrize("at_least", [[200], [("measured", 17)], [("measured", 17), 200, ("synthetic", 90)]])
def test_a_stopped_budget_ends_on_the_sample_of_one_run_in_one_go(manifest, at_least):
    """Stopped after any number of problems and called again: the same problems in the same order, the same chances and
    the same time."""
    rng = np.random.default_rng(5)
    times = {p: None if rng.random() < 0.3 else float(10 ** rng.normal(2.2, 0.3)) for p in to.prefix(manifest, 10**9)}
    whole, ran = _run(manifest, times.get, at_least)
    assert whole.prefix == 40 and len(ran) > 40
    for stopped in range(len(ran)):
        assert _run(manifest, times.get, at_least, {p: times[p] for p in ran[:stopped]}) == (whole, ran)


def test_a_budget_is_not_timed_on_fewer_problems_than_it_ran(manifest):
    fits = dict.fromkeys(to.prefix(manifest, 200), 100.0)
    assert to.next_step(manifest, fits, [200]).outcome.sizes["synthetic"] == 70
    with pytest.raises(ValueError, match=r"160 fit\(s\) of problems that neither the rule nor at_least names"):
        to.next_step(manifest, fits)


@pytest.mark.parametrize("at_least", [[], [200], [("measured", 17)]])
def test_a_problem_left_out_is_not_run_and_counts_like_one_without_an_answer(manifest, at_least):
    """Five of the first 12 measured problems, one of the first 40 of another type, and one that the budget never reaches:
    the budget ends as if their fits had failed, on the same samples, and has run every other problem of them. Also when it
    was stopped after any number of problems."""
    rng = np.random.default_rng(8)
    times = {p: None if rng.random() < 0.2 else float(10 ** rng.normal(2.2, 0.3)) for p in to.prefix(manifest, 10**9)}
    measured, last = to.type_prefix(manifest, "measured", 12), to.prefix(manifest, 10**9)[-1]
    out = [*measured[1:10:2], to.type_prefix(manifest, "synthetic", 3)[2], last]
    failed, asked = _run(manifest, {**times, **dict.fromkeys(out)}.get, at_least)
    outcome, ran = _run(manifest, times.get, at_least, left_out=out)
    assert outcome == failed and outcome.sizes["measured"] > outcome.answered["measured"]
    assert ran == [p for p in asked if p not in out] and len(ran) == len(asked) - 6 and last not in asked
    for stopped in range(len(ran)):
        assert _run(manifest, times.get, at_least, {p: times[p] for p in ran[:stopped]}, out) == (outcome, ran)


def test_a_problem_with_a_fit_is_not_left_out(manifest):
    """The fit was made before the problem was named: it counts, and the step says that the problem is not left out."""
    fits = dict.fromkeys(to.prefix(manifest, 40), 100.0)
    first, later = to.prefix(manifest, 41)[0], to.prefix(manifest, 41)[40]
    step = to.next_step(manifest, fits, left_out=[first, later])
    assert step.left_out == (later,) and step.outcome == to.next_step(manifest, fits).outcome


@pytest.mark.parametrize("at_least", [[800], [("measured", 200)]])
def test_a_budget_with_further_problems_estimates_the_time_over_the_whole_suite(at_least, monkeypatch):
    """In every type 4 problems of large weight take about 1,000 s, 40 of medium weight 300 s and 400 of small weight 100 s.
    Over the orders of many seeds the budget's log10 time averages to the time over all problems. With the chances of the
    rule's own 40 problems it does not: a heavy problem that is one of a few drawn there is certain in the larger sample."""
    sizes = {f"{t}-{n}": n for t in to.INTERLEAVE for n in (4, 40, 400)}
    problems = to.suite_problems(sizes, benchmarks={c: c for c in sizes}, subsets={c: None for c in sizes},
                                 types={c: c.split("-")[0] for c in sizes})
    rng, centre = np.random.default_rng(1), {4: 3.0, 40: 2.5, 400: 2.0}
    seconds = {(c, i): float(10 ** rng.normal(centre[n], 0.2)) for c, n in sizes.items() for i in range(n)}.get
    orders = [to.build_order(problems, seed) for seed in range(200)]
    whole = _run(orders[0], seconds, [sum(sizes.values())])[0].log10_time

    def miss():
        """How many standard errors the mean over the orders lies from the time over all problems."""
        got = np.array([_run(order, seconds, at_least)[0].log10_time for order in orders])
        return abs(got.mean() - whole) / (got.std(ddof=1) / len(got) ** 0.5)
    assert miss() < 3
    chances = to.inclusion
    monkeypatch.setattr(to, "inclusion", lambda weights, m: chances(weights, 10))
    assert miss() > 4


def test_a_types_time_weighs_each_fit_by_its_weight_over_its_chance_of_being_drawn():
    """Weights 8, 1, 1, 1, 1 at a sample of 3: the heavy problem is drawn for certain (lambda 1), a light one with
    probability 2/4. So the weights are 8 and 1 / (1/2) = 2; a failed fit leaves them as they are."""
    w = [8.0, 1.0, 1.0, 1.0, 1.0]
    assert to.type_log10_time(w, [1.0, 10.0, 100.0]) == pytest.approx((8 * 0 + 2 * 1 + 2 * 2) / 12)
    assert to.type_log10_time(w, [1.0, None, 100.0]) == pytest.approx((8 * 0 + 2 * 2) / 10)
    assert to.type_log10_time(w, [1.0, 10.0, 100.0, 10.0, 10.0]) == pytest.approx((0 + 1 + 2 + 1 + 1) / 12)   # timed in full
    with pytest.raises(ValueError, match="no answered fit"):
        to.type_log10_time(w, [None, None])


def test_timed_fits_reads_failures_as_everywhere_and_refuses_what_is_not_the_methods():
    rows = {"catalog": ["a"] * 5 + ["b"], "eval_row_index": [0, 1, 2, 3, 4, 0], "fit_time": [2.0, 3.0, 4.0, None, 5.0, 1.0],
            "error": [None, "no result", None, None, None, None], "prediction_success": [True, False, False, True, True, True],
            "error_class": [None, "method", "timeout", "method", None, None]}
    assert to.timed_fits(rows) == {("a", 0): 2.0, ("a", 1): None, ("a", 2): None, ("a", 3): None, ("a", 4): 5.0, ("b", 0): 1.0}
    assert to.timed_fits({}) == {}
    with pytest.raises(ValueError, match=r"1 row\(s\) failed outside the method \(error_class infra\), first \('a', 1\)\. "
                                         r"Fix the cause, move each file and its directory <name>\.candidates/ aside"):
        to.timed_fits({**rows, "error_class": [None, "infra", None, None, None, None]})
    with pytest.raises(ValueError, match=r"\('a', 0\) is listed twice"):
        to.timed_fits({**rows, "catalog": ["a"] * 6})
    with pytest.raises(ValueError, match="name no catalog"):
        to.timed_fits({k: v for k, v in rows.items() if k != "catalog"})
    with pytest.raises(ValueError, match="answered in 0.0 s"):
        to.timed_fits({**rows, "fit_time": [0.0, 3.0, 4.0, None, 5.0, 1.0]})
