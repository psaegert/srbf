"""srbf.headline: the front area of a run, the time index over a method's budgets, and their averages."""
import inspect
import math

import numpy as np
import pytest

from srbf import aggregate as ag
from srbf import headline as hl
from srbf import timing_order as to

EPS = np.finfo(np.float64).eps
#: No metadata: every catalog its own benchmark and its own subset, every problem untyped (said explicitly).
UNPLACED = dict(benchmarks=None, subsets=None, types=None)


# ---- the box -----------------------------------------------------------------------------------------------------
def test_the_right_edge_is_26_bits_per_support_point():
    assert hl.BITS_PER_TARGET == 26.0 == 0.5 * math.log2(1 / EPS)
    assert hl.upper_edge_bits(512) == 13_312.0
    assert hl.upper_edge_bits(np.int64(10)) == 260.0
    for bad in (0, -3, 2.5):
        with pytest.raises(ValueError):
            hl.upper_edge_bits(bad)


def test_the_mean_is_written_as_the_shortest_round_trip_decimal():
    assert hl.mean_prefix([1.0, 2.0]) == ["1.5"]
    assert hl.mean_prefix([1.0, 2.0, 4.0]) == ["2.3333333333333335"]
    assert hl.mean_prefix(np.array([[-3.0], [-4.0]])) == ["-3.5"]
    assert hl.mean_prefix([1.0, np.nan, 2.0, np.inf]) == ["1.5"]    # the finite targets
    y = np.random.default_rng(0).normal(size=100)
    (token,) = hl.mean_prefix(y)
    assert float(token) == np.mean(y) and token == repr(float(np.mean(y)))
    with pytest.raises(ValueError):
        hl.mean_prefix([np.nan])
    with pytest.raises(ValueError):
        hl.mean_prefix([1e308, 1e308])         # the mean overflows


class _Engine:
    """Prices a one-token number as written at 1000 milli-bits per character."""

    def written_complexity(self, expression):
        return 1000 * sum(len(token) for token in expression)


def test_the_left_edge_prices_the_mean_like_a_prediction():
    assert hl.lower_edge_bits([1.0, 2.0], _Engine()) == 3.0               # "1.5"
    assert hl.box_edges([1.0, 2.0, np.nan], _Engine()) == (3.0, 52.0)     # two finite support points


def test_the_box_through_the_engine():
    from simplipy import SimpliPyEngine

    from srbf.pricing import price_bits

    engine = SimpliPyEngine.load("acj-4-llm_0.16", install=True)
    l_lo, l_hi = hl.box_edges(np.array([3.0, 4.0]), engine)
    assert l_lo == price_bits(engine, ["3.5"]) == pytest.approx(5.585) and l_hi == 52.0


# ---- the front area ----------------------------------------------------------------------------------------------
L_LO, L_HI = 8.0, 8.0 * 2 ** 10            # log2 from 3 to 13: u = (log2 L - 3) / 10


def _bits(u):
    return 2.0 ** (3.0 + 10.0 * np.asarray(u, dtype=float))


def _fvu(v):
    return 10.0 ** ((1.0 - np.asarray(v, dtype=float)) * np.log10(EPS))


def test_the_coordinates():
    u, v = hl.front_coordinates(_bits([0.3, 0.0, 1.0]), _fvu([0.5, 0.0, 1.0]), l_lo=L_LO, l_hi=L_HI)
    assert u == pytest.approx([0.3, 0.0, 1.0]) and v == pytest.approx([0.5, 0.0, 1.0])


def test_one_candidate_dominates_its_corner():
    area = hl.front_area(_bits([0.3]), _fvu([0.5]), l_lo=L_LO, l_hi=L_HI)
    assert area == pytest.approx((1 - 0.3) * (1 - 0.5))
    assert hl.dominated_area([0.2], [0.4]) == pytest.approx(0.8 * 0.6)


def test_two_candidates_dominate_the_union():
    assert hl.dominated_area([0.2, 0.5], [0.6, 0.1]) == pytest.approx(0.8 * 0.4 + 0.5 * 0.9 - 0.5 * 0.4)
    assert hl.dominated_area([0.5, 0.2], [0.1, 0.6]) == pytest.approx(0.57)     # the order does not matter


def test_a_dominated_candidate_adds_nothing():
    base = hl.dominated_area([0.2, 0.5], [0.6, 0.1])
    assert hl.dominated_area([0.2, 0.5, 0.6], [0.6, 0.1, 0.7]) == base
    assert hl.dominated_area([0.2, 0.5, 0.2, 0.5], [0.6, 0.1, 0.6, 0.1]) == base     # duplicates


def test_ties_in_length_keep_the_best_error():
    assert hl.dominated_area([0.2, 0.2, 0.2], [0.9, 0.3, 0.6]) == pytest.approx(0.8 * 0.7)


def _grid_area(u, v, k):
    """The area by counting cells of a k x k grid: correct for points on the grid's lines."""
    i, j = np.meshgrid(np.arange(k) / k, np.arange(k) / k, indexing="ij")
    covered = np.zeros((k, k), dtype=bool)
    for a, b in zip(u, v):
        covered |= (i >= a - 1e-12) & (j >= b - 1e-12)
    return covered.sum() / k ** 2


def test_the_area_agrees_with_counting_cells():
    rng = np.random.default_rng(1)
    for _ in range(50):
        m = int(rng.integers(1, 12))
        u, v = rng.integers(0, 101, m) / 100, rng.integers(0, 101, m) / 100
        assert hl.dominated_area(u, v) == pytest.approx(_grid_area(u, v, 100), abs=1e-12)


def test_adding_candidates_never_lowers_the_area():
    rng = np.random.default_rng(2)
    for _ in range(200):
        bits = 2.0 ** rng.uniform(2, 14, 8)
        fvu = 10.0 ** rng.uniform(-17, 1, 8)
        areas = [hl.front_area(bits[:k], fvu[:k], l_lo=L_LO, l_hi=L_HI) for k in range(9)]
        assert all(b >= a for a, b in zip(areas, areas[1:]))
        assert 0.0 <= areas[-1] <= 1.0


def test_candidates_are_clipped_to_the_box():
    whole = hl.front_area([1.0], [0.0], l_lo=L_LO, l_hi=L_HI)        # shorter than the mean and a perfect fit
    assert whole == 1.0
    assert hl.front_area([L_LO], [EPS / 1e10], l_lo=L_LO, l_hi=L_HI) == 1.0    # FVU floored at eps
    assert hl.front_area(_bits([0.3]), [1e-30], l_lo=L_LO, l_hi=L_HI) == pytest.approx(0.7)
    assert hl.front_area([4.0], _fvu([0.5]), l_lo=L_LO, l_hi=L_HI) == pytest.approx(0.5)   # shorter than L_lo: u = 0


def test_candidates_at_or_beyond_the_edges_dominate_nothing():
    for bits, fvu in [(L_HI, EPS), (L_HI * 4, EPS), (L_LO, 1.0), (L_LO, 3.0)]:
        assert hl.front_area([bits], [fvu], l_lo=L_LO, l_hi=L_HI) == 0.0
    inside = hl.front_area(_bits([0.3]), _fvu([0.5]), l_lo=L_LO, l_hi=L_HI)
    assert hl.front_area(np.append(_bits([0.3]), [L_HI, L_LO]), np.append(_fvu([0.5]), [EPS, 1.0]),
                         l_lo=L_LO, l_hi=L_HI) == inside


def test_candidates_without_a_finite_price_or_error_are_left_out():
    inside = hl.front_area(_bits([0.3]), _fvu([0.5]), l_lo=L_LO, l_hi=L_HI)
    bits = np.append(_bits([0.3]), [np.nan, 20.0, np.inf, 20.0])
    fvu = np.append(_fvu([0.5]), [EPS, np.nan, EPS, np.inf])
    assert hl.front_area(bits, fvu, l_lo=L_LO, l_hi=L_HI) == inside


def test_a_run_without_candidates_has_no_area():
    assert hl.front_area([], [], l_lo=L_LO, l_hi=L_HI) == 0.0
    assert hl.front_area([np.nan], [np.nan], l_lo=L_LO, l_hi=L_HI) == 0.0
    assert hl.dominated_area([], []) == 0.0


def test_a_box_without_width_has_no_area():
    assert hl.front_area([1.0], [EPS], l_lo=30.0, l_hi=26.0) == 0.0
    with pytest.raises(ValueError):
        hl.front_coordinates([1.0], [EPS], l_lo=30.0, l_hi=26.0)


def test_bad_inputs_raise():
    for l_lo, l_hi in [(0.0, 10.0), (np.nan, 10.0), (5.0, np.inf), (-1.0, 10.0)]:
        with pytest.raises(ValueError):
            hl.front_area([6.0], [0.1], l_lo=l_lo, l_hi=l_hi)
    with pytest.raises(ValueError):
        hl.front_area([6.0, 7.0], [0.1], l_lo=L_LO, l_hi=L_HI)


# ---- over time ---------------------------------------------------------------------------------------------------
def test_a_budgets_time_is_the_weighted_geometric_mean():
    assert hl.budget_time([0.1, 10.0], [1, 1]) == pytest.approx(1.0)
    assert hl.budget_time([2.0, 8.0], [0.5, 0.5]) == pytest.approx(4.0)
    assert hl.budget_time([3.0], [0.2]) == pytest.approx(3.0)
    assert hl.budget_time([0.1, 10.0], [3, 1]) == pytest.approx(10 ** -0.5)      # 10 ** ((3 * -1 + 1) / 4)
    assert hl.budget_time([0.1, 10.0], [1, 0]) == pytest.approx(0.1)
    for bad in ([], [0.0, 1.0], [-1.0], [np.nan, 1.0], [np.inf]):
        with pytest.raises(ValueError):
            hl.budget_time(bad, [1.0] * len(bad))
    for weights in ([1.0], [1.0, -1.0], [0.0, 0.0], [1.0, np.nan]):
        with pytest.raises(ValueError):
            hl.budget_time([1.0, 2.0], weights)


@pytest.mark.parametrize("t1", [1e-3, 0.05, 1.0, 37.0, 999.0])
def test_a_constant_curve_from_t1(t1):
    assert hl.time_index([1], [t1], [0.4]) == pytest.approx(0.4 * (3 - math.log10(t1)) / 6)
    assert hl.time_index([1, 2, 4], [t1, 2 * t1, 4 * t1], [0.4] * 3) == pytest.approx(0.4 * (3 - math.log10(t1)) / 6)


def test_a_linear_ramp_over_the_whole_range():
    assert hl.time_index([1, 2], [1e-3, 1e3], [0.0, 1.0]) == pytest.approx(0.5)


def _q(tau, taus, areas):
    """The front area over time, written out: 0 before the first budget, linear between, the last area after."""
    return np.where(tau < taus[0], 0.0, np.interp(tau, taus, areas))


def test_the_closed_form_matches_a_fine_numerical_integral():
    rng = np.random.default_rng(3)
    grid = np.linspace(-3.0, 3.0, 600_001)
    for _ in range(20):
        k = int(rng.integers(1, 7))
        times = np.sort(10.0 ** rng.uniform(-5, 5, k))
        areas = rng.uniform(0, 1, k)
        q = _q(grid, np.log10(times), areas)
        numeric = np.sum(np.diff(grid) * (q[:-1] + q[1:]) / 2) / 6.0
        assert hl.time_index(np.arange(1, k + 1), times, areas) == pytest.approx(numeric, abs=2e-5)


def test_budgets_are_cut_at_one_millisecond():
    # tau = -4 (0.2) and -2 (0.4): q(-3) = 0.3, then 0.4 to the end
    assert hl.time_index([1, 2], [1e-4, 1e-2], [0.2, 0.4]) == pytest.approx(((0.3 + 0.4) / 2 * 1 + 0.4 * 5) / 6)
    assert hl.time_index([1], [1e-6], [0.7]) == pytest.approx(0.7)


def test_budgets_are_cut_at_1000_seconds():
    # tau = 2 (0.2) and 4 (0.6): q(3) = 0.4
    assert hl.time_index([1, 2], [1e2, 1e4], [0.2, 0.6]) == pytest.approx((0.2 + 0.4) / 2 / 6)


def test_a_run_that_starts_after_1000_seconds_scores_0():
    assert hl.time_index([1, 2], [1.5e3, 1e4], [0.9, 1.0]) == 0.0
    assert hl.time_index([1], [1e3], [1.0]) == 0.0
    assert hl.time_index([], [], []) == 0.0


def test_the_budget_order_rule_reads_budgets_and_times_only():
    assert list(inspect.signature(hl.kept_budgets).parameters) == ["budgets", "times"]
    assert list(hl.kept_budgets([1, 2, 4, 8], [0.5, 0.3, 1.0, 2.0])) == [False, True, True, True]
    assert list(hl.kept_budgets([1, 2, 3], [0.5, 0.9, 0.4])) == [False, False, True]   # every larger budget counts
    assert list(hl.kept_budgets([1, 2], [1.0, 1.0])) == [False, True]                    # slower means longer
    assert list(hl.kept_budgets([8, 1, 4, 2], [2.0, 0.5, 1.0, 0.3])) == [True, False, True, True]   # input order
    assert list(hl.kept_budgets([], [])) == []


def test_an_out_of_order_budget_drops_out_whatever_its_area():
    without = hl.time_index([2, 4, 8], [0.3, 1.0, 2.0], [0.2, 0.3, 0.5])
    for area in (0.0, 0.25, 1.0):
        assert hl.time_index([1, 2, 4, 8], [0.5, 0.3, 1.0, 2.0], [area, 0.2, 0.3, 0.5]) == without


def test_bad_budgets_raise():
    for budgets, times, areas in [([1, 1], [1.0, 2.0], [0.1, 0.2]), ([1, 2], [0.0, 1.0], [0.1, 0.2]),
                                  ([1, 2], [1.0, np.nan], [0.1, 0.2]), ([1, 2], [1.0], [0.1, 0.2]),
                                  ([1, 2], [1.0, 2.0], [0.1]), ([1, 2], [1.0, 2.0], [0.1, np.nan])]:
        with pytest.raises(ValueError):
            hl.time_index(budgets, times, areas)
    with pytest.raises(ValueError):
        hl.time_index([1], [1.0], [0.5], t_min=1.0, t_max=1.0)


def test_the_time_range_is_a_protocol_constant():
    assert (hl.T_MIN, hl.T_MAX) == (1e-3, 1e3)
    # a wider range rescales a curve that starts inside both ranges by the ratio of their widths
    assert hl.time_index([1], [1.0], [0.6], t_min=1e-6, t_max=1e3) == pytest.approx(0.6 * 3 / 9)


# ---- the best known front ----------------------------------------------------------------------------------------
VARIED = [1.0, 2.0, 4.0]
PROBLEM = dict(l_lo=L_LO, l_hi=L_HI, y_validation=VARIED, y_fit=VARIED)


def _run(budget, time, u, v):
    """A run with candidates at (u, v), measured on the validation points (the fitting FVUs are never read)."""
    return hl.Run(budget, time, _bits(u), _fvu(v), np.full(len(u), np.inf))


def _random_runs(rng, k):
    times = np.sort(10.0 ** rng.uniform(-4, 4, k))
    return [_run(i + 1, t, rng.uniform(0, 1, 3), rng.uniform(0, 1, 3)) for i, t in enumerate(times)]


def _area(run):
    return hl.problem_front_area(run.bits, run.fvu_val, run.fvu_fit, l_lo=L_LO, l_hi=L_HI, y_validation=VARIED,
                                 y_fit=VARIED)


def test_with_one_member_the_best_known_front_is_that_method():
    rng = np.random.default_rng(4)
    for _ in range(30):
        runs = _random_runs(rng, int(rng.integers(1, 6)))
        times, areas = hl.best_known_front({"m": runs}, **PROBLEM)
        assert list(times) == [r.time for r in runs] and list(areas) == [_area(r) for r in runs]
        assert hl.best_known_index({"m": runs}, **PROBLEM) == hl.time_index(
            [r.budget for r in runs], [r.time for r in runs], [_area(r) for r in runs])


def test_its_candidates_are_every_members_last_measurement():
    x = [_run(1, 1.0, [0.2], [0.6]), _run(2, 8.0, [0.5], [0.1])]
    y = [_run(1, 3.0, [0.1], [0.8])]
    times, areas = hl.best_known_front({"x": x, "y": y}, **PROBLEM)
    assert list(times) == [1.0, 3.0, 8.0]       # a measurement at every member's measurement
    assert list(areas) == [hl.dominated_area([0.2], [0.6]),               # y has nothing by 1 s
                           hl.dominated_area([0.2, 0.1], [0.6, 0.8]),     # x's 1 s run and y's 3 s run
                           hl.dominated_area([0.5, 0.1], [0.1, 0.8])]     # x's 8 s run replaces its 1 s run
    assert hl.best_known_index({"x": x, "y": y}, **PROBLEM) == hl.time_index([1, 2, 3], times, areas)


def test_it_is_at_least_every_member_at_its_measurements_and_more_members_never_lower_it():
    rng = np.random.default_rng(5)
    for _ in range(50):
        members = {f"m{i}": _random_runs(rng, int(rng.integers(1, 5))) for i in range(int(rng.integers(1, 5)))}
        times, areas = hl.best_known_front(members, **PROBLEM)
        at = dict(zip(times, areas))
        for runs in members.values():
            for r in runs:
                assert at[r.time] >= _area(r)
        more = dict(members, extra=_random_runs(rng, 3))
        times_more, areas_more = hl.best_known_front(more, **PROBLEM)
        at_more = dict(zip(times_more, areas_more))
        assert all(at_more[t] >= a for t, a in at.items())


def test_between_two_measurements_of_a_method_its_curve_can_pass_above_the_best_known_front():
    """x reaches 0.20 at 1 s and 0.60 at 8 s; y measures at 3 s with a candidate x's 1 s run dominates. The best known
    front holds x's 1 s candidates until 8 s, while x's index interpolates towards its 8 s result."""
    x = [_run(1, 1.0, [0.2], [0.75]), _run(2, 8.0, [0.25], [0.2])]
    y = [_run(1, 3.0, [0.5], [0.9])]
    assert [_area(r) for r in x + y] == pytest.approx([0.20, 0.60, 0.05])
    times, areas = hl.best_known_front({"x": x, "y": y}, **PROBLEM)
    assert list(times) == [1.0, 3.0, 8.0] and areas == pytest.approx([0.20, 0.20, 0.60])
    x_index = hl.time_index([1, 2], [1.0, 8.0], [_area(r) for r in x])
    assert x_index == pytest.approx(hl.time_index([1, 2], [1.0, 8.0], [0.20, 0.60]))
    assert hl.best_known_index({"x": x}, **PROBLEM) == x_index
    assert hl.best_known_index({"x": x, "y": y}, **PROBLEM) < x_index


def test_a_failed_measurement_replaces_the_one_before():
    x = [_run(1, 1.0, [0.2], [0.6]), hl.Run(2, 8.0)]
    times, areas = hl.best_known_front({"x": x}, **PROBLEM)
    assert list(areas) == [hl.dominated_area([0.2], [0.6]), 0.0]


def test_a_members_budget_that_does_not_count_adds_nothing():
    x = [_run(1, 0.5, [0.0], [0.0]), _run(2, 0.3, [0.2], [0.6]), _run(4, 1.0, [0.5], [0.1])]   # budget 1 is out of order
    times, areas = hl.best_known_front({"x": x}, **PROBLEM)
    assert list(times) == [0.3, 1.0] and max(areas) < 1.0


def test_the_best_known_front_without_members_or_box():
    assert [list(x) for x in hl.best_known_front({}, **PROBLEM)] == [[], []]
    assert [list(x) for x in hl.best_known_front({"x": []}, **PROBLEM)] == [[], []]
    assert hl.best_known_index({}, **PROBLEM) == 0.0
    narrow = dict(PROBLEM, l_lo=30.0, l_hi=26.0)
    assert list(hl.best_known_front({"x": [_run(1, 1.0, [0.2], [0.6])]}, **narrow)[1]) == [0.0]


def test_the_best_known_front_is_undefined_where_the_front_area_is():
    x = [_run(1, 1.0, [0.2], [0.6])]
    constant = dict(PROBLEM, y_validation=[3.0, 3.0, 3.0])
    assert hl.best_known_front({"x": x}, **constant) is None
    assert hl.best_known_index({"x": x}, **constant) is None
    fit_only = dict(PROBLEM, y_validation=None)          # measured on the fitting points
    run = hl.Run(1, 1.0, _bits([0.2]), [np.inf], _fvu([0.6]))
    assert list(hl.best_known_front({"x": [run]}, **fit_only)[1]) == [hl.dominated_area([0.2], [0.6])]


# ---- over problems -----------------------------------------------------------------------------------------------
def test_the_average_is_the_random_effects_mean_over_problem_sets():
    values = {"a": [0.2, 0.5], "b": [0.1, 0.3, np.float64(0.7)]}      # one run per problem
    got = hl.average_over_problems(values, **UNPLACED)
    want = ag.combine([ag.SetStat(len(m), sum(m), sum(x * x for x in m)) for m in values.values()], "normal")
    assert (got.value, got.lo, got.hi) == pytest.approx((want.mu, want.lo, want.hi))
    assert got == ag.average({k: [[x] for x in v] for k, v in values.items()}, "mean")
    assert got.n_problems == 5 and got.n_sets == 2
    assert hl.average_over_problems({}, **UNPLACED) is None


def test_a_problem_with_several_runs_counts_with_their_mean():
    several = hl.average_over_problems({"a": [[0.1, 0.3], 0.5], "b": [np.array([0.0, 0.2]), 0.3, 0.7]}, **UNPLACED)
    one = hl.average_over_problems({"a": [0.2, 0.5], "b": [0.1, 0.3, 0.7]}, **UNPLACED)
    assert (several.value, several.lo, several.hi) == pytest.approx((one.value, one.lo, one.hi))
    assert several.n_problems == 5


def test_the_front_area_is_undefined_where_the_validation_fvu_is():
    """Validation targets without variance leave the validation FVU undefined, and so the front area (the 2026-12-01
    smoke test found it computed on 3 problems with a constant validation target): None, for every run alike, without
    falling back to the fitting points; the problem's index is None too, and the averages leave it out of the mean."""
    bits, fvu = _bits([0.3]), _fvu([0.5])
    area = hl.front_area(bits, fvu, l_lo=L_LO, l_hi=L_HI)
    varied, constant = [1.0, 2.0, 4.0], [3.0, 3.0, 3.0]
    box = dict(l_lo=L_LO, l_hi=L_HI)
    assert hl.front_area_split(varied, varied) == "val"
    assert hl.problem_front_area(bits, fvu, [np.inf], **box, y_validation=varied, y_fit=varied) == area
    assert hl.front_area_split(constant, varied) is None
    assert hl.problem_front_area(bits, [0.0], fvu, **box, y_validation=constant, y_fit=varied) is None
    assert hl.problem_front_area([], [], [], **box, y_validation=constant, y_fit=varied) is None   # a failed run too
    assert hl.time_index([1, 2], [0.1, 1.0], [None, None]) is None
    with pytest.raises(ValueError, match="every budget or for none"):
        hl.time_index([1, 2], [0.1, 1.0], [None, 0.5])
    with_undefined = hl.average_over_problems({"a": [0.2, None, 0.5], "b": [0.1, 0.3, 0.7]}, **UNPLACED)
    assert with_undefined == ag.average({"a": [[0.2], [None], [0.5]], "b": [[0.1], [0.3], [0.7]]}, "mean")
    assert with_undefined.n_problems == 5                  # left out of the mean; the benchmark's weight counts it


def test_a_problem_without_validation_points_is_measured_on_the_fitting_points():
    """Ruled 2026-12-02: without validation points the error axis is the FVU on the fitting points, in the same box;
    fitting targets without variance leave it undefined too."""
    bits, fvu_fit = _bits([0.3]), _fvu([0.5])
    box = dict(l_lo=L_LO, l_hi=L_HI)
    for none in (np.empty(0), None, []):
        assert hl.front_area_split(none, [1.0, 2.0]) == "fit"
        assert hl.problem_front_area(bits, [np.nan], fvu_fit, **box, y_validation=none, y_fit=[1.0, 2.0]) == \
            hl.front_area(bits, fvu_fit, **box) > 0
    assert hl.front_area_split(None, [2.0, 2.0]) is None
    assert hl.problem_front_area(bits, [np.nan], fvu_fit, **box, y_validation=None, y_fit=[2.0, 2.0]) is None
    assert hl.problem_front_area([], [], [], **box, y_validation=None, y_fit=[1.0, 2.0]) == 0.0   # a failed run


def test_the_paired_difference_pairs_problems_by_key():
    a = {"s": {"p1": 0.5, "p2": 0.3}, "t": {"p3": 0.2}}
    b = {"s": {"p2": 0.1, "p1": 0.4}, "t": {"p3": 0.15}}       # another order: paired by key, not by position
    got = hl.difference_over_problems(a, b, **UNPLACED)
    want = hl.average_over_problems({"s": [0.5 - 0.4, 0.3 - 0.1], "t": [0.2 - 0.15]}, **UNPLACED)
    assert (got.value, got.lo, got.hi) == pytest.approx((want.value, want.lo, want.hi))
    assert got.n_problems == 3


def test_an_unpaired_or_undefined_problem_counts_in_the_weight_only():
    a = {"s": {"p1": 0.5, "p2": None, "p3": 0.4}, "t": {"p4": 0.2}}
    b = {"s": {"p1": 0.4, "p2": 0.3, "p5": 0.1}, "t": {"p4": float("nan")}}
    got = hl.difference_over_problems(a, b, **UNPLACED)
    assert got == hl.average_over_problems({"s": [0.5 - 0.4, None, None, None], "t": [None]}, **UNPLACED)
    assert hl.difference_over_problems({"s": {"p1": 0.5}}, {"s": {"p2": 0.5}}, **UNPLACED) is None
    assert hl.difference_over_problems({}, {}, **UNPLACED) is None


# ---- srbf's weights in the averages (owner ruling 2026-12-21) --------------------------------------------------------
def test_the_averages_metadata_are_explicit():
    """Benchmarks, subsets and problem types are required: forgetting them would silently weigh every catalog as a
    benchmark of its own and every problem as untyped."""
    for fn in (hl.average_over_problems, hl.difference_over_problems, hl.budget_times, hl.index_over_problems,
               hl.index_difference):
        params = inspect.signature(fn).parameters
        for name in ("benchmarks", "subsets", "types"):
            assert params[name].default is inspect.Parameter.empty, (fn.__name__, name)
    assert inspect.signature(hl.budget_time).parameters["weights"].default is inspect.Parameter.empty


# Two benchmarks of two types: a synthetic one of 8 problems at 0.2 and a measured one of 2 problems at 0.8. Each type
# weighs 1/2, so the average is 0.5; every problem equal would give 0.32.
TWO_TYPES = {"syn": [0.2, 0.21, 0.19, 0.2, 0.22, 0.18, 0.2, 0.2], "mea": [0.8, 0.8]}
TWO_TYPES_META = dict(benchmarks={"syn": "Synthetic", "mea": "Measured"},
                      subsets=None, types={"syn": ["synthetic"] * 8, "mea": ["measured"] * 2})


def test_the_average_weighs_by_benchmark_and_type():
    got = hl.average_over_problems(TWO_TYPES, **TWO_TYPES_META, partial=True)
    assert got.value == pytest.approx(0.5)
    unweighted = sum(sum(v) for v in TWO_TYPES.values()) / 10
    assert unweighted == pytest.approx(0.32) and abs(got.value - unweighted) > 0.1
    assert got.type_shares == pytest.approx({"synthetic": 0.5, "measured": 0.5})
    assert got == ag.average({c: [[x] for x in v] for c, v in TWO_TYPES.items()}, "mean", **TWO_TYPES_META)


def test_the_paired_difference_weighs_by_benchmark_and_type():
    a = {c: {i: x for i, x in enumerate(v)} for c, v in TWO_TYPES.items()}
    zero = {c: {i: 0.0 for i in range(len(v))} for c, v in TWO_TYPES.items()}
    meta = dict(benchmarks=TWO_TYPES_META["benchmarks"], subsets=None,
                types={c: dict(enumerate(t)) for c, t in TWO_TYPES_META["types"].items()})
    got = hl.difference_over_problems(a, zero, **meta, partial=True)
    assert (got.value, got.lo, got.hi) == pytest.approx(tuple(getattr(hl.average_over_problems(TWO_TYPES,
                                                                                               **TWO_TYPES_META,
                                                                                               partial=True), x)
                                                              for x in ("value", "lo", "hi")))


# ---- the budget time ---------------------------------------------------------------------------------------------
KINDS = {"syn": "synthetic", "sci": "scientific", "han": "handcrafted", "mea": "measured"}


def _suite(sizes, kinds=None, area=0.5):
    """The areas (one budget, ``area`` everywhere) of a suite of one-benchmark catalogs, ``sizes[c]`` problems each, with
    the metadata keyed by problem (``kinds[c]``: the catalog's type; untyped without)."""
    areas = {c: {i: [area] for i in range(n)} for c, n in sizes.items()}
    types = None if kinds is None else {c: {i: kinds[c] for i in range(n)} for c, n in sizes.items()}
    return areas, dict(benchmarks={c: c for c in sizes}, subsets=None, types=types)


def _all_timed(times):
    """One budget timed on every problem: {catalog: [seconds or None per problem]}."""
    return hl.Timed({(c, i): t for c, ts in times.items() for i, t in enumerate(ts)})


def _order(sizes, kinds, seed=1):
    """The timing order of the suite of :func:`_suite`."""
    return to.build_order(to.suite_problems(sizes, benchmarks={c: c for c in sizes}, subsets={}, types=kinds), seed)


def _sampled(order, sizes, seconds):
    """A budget timed on the first ``sizes[t]`` problems of each type's order: ``seconds(catalog, row)`` per problem."""
    fits = {p: seconds(*p) for t, n in sizes.items() for p in to.type_prefix(order, t, n)}
    return hl.Timed(fits, to.BudgetTime(sum(sizes.values()), dict(sizes), {}, None))


def _ladder(order, seconds):
    """A budget timed by the ladder's own rule (:func:`srbf.timing_order.next_step`)."""
    fits = {}
    while True:
        step = to.next_step(order, fits)
        if step.outcome is not None:
            return hl.Timed(fits, step.outcome)
        fits.update({p: seconds(*p) for p in step.missing})


def test_the_types_weigh_the_same_and_problems_their_average_weight():
    """Two benchmarks of one type weigh as in every srbf average, sqrt(16) : sqrt(4), and the two types the same."""
    areas, meta = _suite({"a": 16, "b": 4, "c": 9}, {"a": "synthetic", "b": "synthetic", "c": "measured"})
    timed = _all_timed({"a": [0.01] * 16, "b": [1.0] * 4, "c": [100.0] * 9})
    (t,) = hl.budget_times(hl.Measurements([1], areas, [timed]), **meta, partial=True)
    assert t.log10_time == pytest.approx(((4 * -2 + 2 * 0) / 6 + 2) / 2)
    assert t.type_log10_time == pytest.approx({"synthetic": -8 / 6, "measured": 2.0})
    assert (t.sizes, t.answered, t.label) == ({"synthetic": 20, "measured": 9}, {"synthetic": 20, "measured": 9}, None)


def test_failed_fits_do_not_count_towards_the_time():
    """Owner ruling 2026-09-18: a failed fit (no prediction) does not enter the budget's time; the type's answered fits
    share its weight."""
    areas, meta = _suite({"a": 9, "b": 9}, {"a": "synthetic", "b": "measured"})
    timed = _all_timed({"a": [0.01] * 4 + [None] * 5, "b": [1.0] * 9})
    (t,) = hl.budget_times(hl.Measurements([1], areas, [timed]), **meta, partial=True)
    assert t.log10_time == pytest.approx((-2 + 0) / 2) and t.answered == {"synthetic": 4, "measured": 9}


def test_a_type_with_too_few_answered_fits_is_left_out_and_named():
    areas, meta = _suite({c: 9 for c in KINDS}, KINDS)
    times = {c: [10.0 ** i] * 9 for i, c in enumerate(KINDS)}
    times["mea"] = [1e3] * 3 + [None] * 6                      # three answered: one short of the four a type needs
    (t,) = hl.budget_times(hl.Measurements([1], areas, [_all_timed(times)]), **meta)
    assert t.log10_time == pytest.approx((0 + 1 + 2) / 3) and t.label == "timed on 3 of 4 types"
    times = {c: [1.0] * 3 + [None] * 6 for c in KINDS}
    (t,) = hl.budget_times(hl.Measurements([1], areas, [_all_timed(times)]), **meta)
    assert t.seconds is None and t.label == "could not be timed, too few answered fits"


SIZES = {"syn": 900, "syn2": 60, "sci": 200, "sci2": 1, "han": 40, "mea": 30, "mea2": 6}
SIZE_KINDS = {c: KINDS[c[:3]] for c in SIZES}


def test_a_sampled_budget_has_the_ladders_time():
    """Where every problem has an index, the time read here is the one the ladder measured, at every prefix, its sample
    read off the ladder's record."""
    order = _order(SIZES, SIZE_KINDS)
    areas, meta = _suite(SIZES, SIZE_KINDS)
    rng = np.random.default_rng(3)
    prefixes = set()
    for centre in (200.0, 30.0, 3.0, 0.1):
        fits = {}

        def seconds(c, i):
            return fits.setdefault((c, i), None if rng.random() < 0.2 else centre * 10 ** rng.normal(0, 0.3))
        timed = _ladder(order, seconds)
        (t,) = hl.budget_times(hl.Measurements([1], areas, [timed], order), **meta)
        assert t.log10_time == pytest.approx(timed.sample.log10_time, abs=1e-12)
        assert (t.prefix, t.sizes, t.answered) == (timed.sample.prefix, timed.sample.sizes, timed.sample.answered)
        prefixes.add(t.prefix)
    assert prefixes == {16, 128, 1024, sum(SIZES.values())}


def test_a_sample_estimates_the_time_over_the_whole_type():
    """Problems of large weight are timed first, and here they are the slow ones. Weighted by v / lambda the samples of
    many orders average to the type's time; the plain mean of the weights alone would not."""
    sizes, kinds = {"few": 4, "many": 400}, {"few": "synthetic", "many": "synthetic"}
    areas, meta = _suite(sizes, kinds)

    def seconds(c, i):
        return 10.0 if c == "few" else 0.1
    whole = hl.budget_times(hl.Measurements([1], areas, [_all_timed({"few": [10.0] * 4, "many": [0.1] * 400})]), **meta,
                            partial=True)[0].log10_time
    assert whole == pytest.approx((2 * 1 + 20 * -1) / 22)
    got, unexpanded = [], []
    for seed in range(400):
        order = _order(sizes, kinds, seed)
        timed = _sampled(order, {"synthetic": 60}, seconds)
        got.append(hl.budget_times(hl.Measurements([1], areas, [timed], order), **meta, partial=True)[0].log10_time)
        w = {p: 2 / 4 if p[0] == "few" else 20 / 400 for p in timed.fits}
        unexpanded.append(sum(w[p] * math.log10(t) for p, t in timed.fits.items()) / sum(w.values()))
    assert np.mean(got) == pytest.approx(whole, abs=4 * np.std(got) / 20)
    assert abs(np.mean(unexpanded) - whole) > 0.2


def test_bad_timings_raise():
    sizes, kinds = {"syn": 30, "mea": 30}, {"syn": "synthetic", "mea": "measured"}
    order = _order(sizes, kinds)
    areas, meta = _suite(sizes, kinds)
    good = _sampled(order, {"synthetic": 8, "measured": 8}, lambda c, i: 1.0)
    first = next(iter(good.fits))
    unused = to.type_prefix(order, "synthetic", 9)[-1]

    def times(timing, order=order, areas=areas, meta=meta):
        return hl.budget_times(hl.Measurements([1], areas, timing, order), **meta, partial=True)
    assert times([good])[0].log10_time == 0.0
    missing = {p: t for p, t in good.fits.items() if p != first}
    for timing, message in (([], "0 timings for 1 budgets"), ([good._replace(sample=None)], "the ladder's record"),
                            ([good._replace(fits=missing)], "without a recorded fit"),
                            ([good._replace(fits={**good.fits, unused: 1.0})], "outside its recorded sample"),
                            *(([good._replace(fits={**good.fits, first: bad})], "positive finite seconds")
                              for bad in (0.0, -1.0, math.inf, math.nan))):
        with pytest.raises(ValueError, match=message):
            times(timing)
    with pytest.raises(ValueError, match="needs the timing order"):
        times([good], order=None)
    with pytest.raises(ValueError, match="not in the timing order"):
        more, more_meta = _suite({**sizes, "syn": 31}, kinds)
        times([good], areas=more, meta=more_meta)
    with pytest.raises(ValueError, match="scientific in the average and synthetic in the timing order"):
        times([good], meta=_suite(sizes, {**kinds, "syn": "scientific"})[1])
    with pytest.raises(ValueError, match="2 areas for 1 budgets"):
        times([good], areas={**areas, "mea": {i: [0.1, 0.2] for i in range(30)}})


# ---- the derivative of the index ---------------------------------------------------------------------------------
def test_the_index_derivative_in_closed_form():
    # interior budget: (A_{k-1} - A_{k+1}) / (2 R); first, stepping up from 0: -(A_1 + A_2) / (2 R); last:
    # (A_{K-1} - A_K) / (2 R)
    g = hl.time_index_gradient([1, 2, 3], [0.01, 1.0, 100.0], [0.2, 0.5, 0.6])
    assert g == pytest.approx([-(0.2 + 0.5) / 12, (0.2 - 0.6) / 12, (0.5 - 0.6) / 12])
    assert hl.time_index_gradient([1], [1.0], [0.6]) == pytest.approx([-0.6 / 6])
    assert hl.time_index_gradient([1, 2], [1.5e3, 1e4], [0.9, 1.0]) == pytest.approx([0.0, 0.0])   # starts too late
    assert list(hl.time_index_gradient([1, 2, 4, 8], [0.5, 0.3, 1.0, 2.0], [0.9, 0.2, 0.3, 0.5]))[0] == 0.0  # dropped
    assert hl.time_index_gradient([1, 2], [0.1, 1.0], [None, None]) is None


def test_the_index_derivative_matches_central_finite_differences():
    rng = np.random.default_rng(11)
    checked = 0
    for _ in range(600):
        k = int(rng.integers(1, 6))
        tau = np.sort(rng.uniform(-4.5, 4.5, k))
        times = 10.0 ** tau
        if k > 1 and rng.random() < 0.3:                 # a budget out of order, which does not count
            j = int(rng.integers(0, k - 1))
            times[j] = times[j + 1] * 1.5
        logs = np.log10(times)
        if np.min(np.abs(np.concatenate([logs + 3, logs - 3]))) < 1e-3 or (k > 1 and np.min(np.diff(np.sort(logs))) < 1e-3):
            continue                                     # a kink of the index within the step
        areas = rng.uniform(0, 1, k)
        budgets = np.arange(1, k + 1)
        grad = hl.time_index_gradient(budgets, times, areas)
        h = 1e-6
        for b in range(k):
            up, down = times.copy(), times.copy()
            up[b] *= 10 ** h
            down[b] /= 10 ** h
            numeric = (hl.time_index(budgets, up, areas) - hl.time_index(budgets, down, areas)) / (2 * h)
            assert grad[b] == pytest.approx(numeric, abs=1e-8)
            checked += 1
    assert checked > 1000


# ---- the index over problems and its interval --------------------------------------------------------------------
def _reference(m, meta, *, only_areas=False, inverse_only=False, expand=True, centre="type"):
    """The pseudo-values of docs/headline.md, term by term in plain loops, and their average: the check on the code, and
    with a keyword the mistakes the simulation has to notice (``only_areas``: no time error; ``inverse_only``: the time
    weighs its problems by 1 / lambda; ``expand=False``: the residuals without 1 / lambda; ``centre="budget"``: the
    residuals from the budget's time instead of the type's). Every problem of ``m`` has an index."""
    keys = [(c, i) for c, ps in m.areas.items() for i in ps]
    kind = {(c, i): meta["types"][c][i] for c, i in keys}
    v = {(c, i): x for c, xs in ag.problem_weights(
        {c: [[1.0]] * len(ps) for c, ps in m.areas.items()}, benchmarks=meta["benchmarks"],
        types={c: list(ts.values()) for c, ts in meta["types"].items()}).items() for i, x in enumerate(xs)}
    types = sorted(set(kind.values()))
    n_t = {t: sum(kind[p] == t for p in keys) for t in types}
    w_t = {t: math.fsum(v[p] for p in keys if kind[p] == t) for t in types}
    lam, mean, tau = [], [], []
    for timed in m.timing:
        lam_b, mean_b = {}, {}
        for t in types:
            size = timed.sample.sizes[t]
            chance = to.inclusion(m.order["types"][t]["weight"], size)
            lam_b.update({p: chance[r] for r, p in enumerate(to.type_prefix(m.order, t, size))})
            answered = [p for p in to.type_prefix(m.order, t, size) if timed.fits[p] is not None]
            if len(answered) >= 4:
                c = {p: (1.0 if inverse_only else v[p]) / lam_b[p] for p in answered}
                mean_b[t] = sum(c[p] * math.log10(timed.fits[p]) for p in answered) / sum(c.values())
        lam.append(lam_b)
        mean.append(mean_b)
        tau.append(sum(w_t[t] * x for t, x in mean_b.items()) / sum(w_t[t] for t in mean_b))
    seconds = [10.0 ** x for x in tau]
    index = {p: hl.time_index(m.budgets, seconds, m.areas[p[0]][p[1]]) for p in keys}
    grad = {p: hl.time_index_gradient(m.budgets, seconds, m.areas[p[0]][p[1]]) for p in keys}
    z = dict(index)
    for b, timed in enumerate(m.timing):
        g = sum(v[p] * grad[p][b] for p in keys)
        w_b = sum(w_t[t] for t in mean[b])
        for t in () if only_areas else mean[b]:
            answered = [p for p in lam[b] if kind[p] == t and timed.fits[p] is not None]
            k, d = len(answered), sum(v[p] / lam[b][p] for p in answered)
            a = 1.0 if timed.sample.sizes[t] == n_t[t] else math.sqrt(k * (n_t[t] - 1) / ((k - 1) * n_t[t]))
            for p in answered:
                away = math.log10(timed.fits[p]) - (mean[b][t] if centre == "type" else tau[b])
                z[p] += g * w_t[t] / w_b * a * away / ((lam[b][p] if expand else 1.0) * d)
    lists = dict(meta, types={c: list(ts.values()) for c, ts in meta["types"].items()})
    return hl.average_over_problems({c: [z[(c, i)] for i in ps] for c, ps in m.areas.items()}, **lists), index


def _method(rng, order, sizes, *, budgets=5, slow=0.0, fail=0.15, name="", areas=None):
    """A method on the suite ``sizes``, timed by the ladder's rule: log times with benchmark and problem effects, areas
    that grow with the budget, fits that fail."""
    levels = np.linspace(-2.2, 2.2, budgets) + slow
    shift = {c: 0.3 * rng.normal() for c in sizes}
    problem = {(c, i): 0.3 * rng.normal() for c, n in sizes.items() for i in range(n)}
    failed = {p: rng.random() < fail for p in problem}
    if areas is None:
        areas = {c: {i: [0.0 if failed[(c, i)] else 0.8 / (1 + math.exp(-1.5 * (x - problem[(c, i)] - shift[c])))
                         for x in levels] for i in range(n)} for c, n in sizes.items()}
    timing = [_ladder(order, lambda c, i, x=x: None if failed[(c, i)] else 10 ** (x + shift[c] + problem[(c, i)]))
              for x in levels]
    return hl.Measurements(list(range(1, budgets + 1)), areas, timing, order, name)


def test_the_index_is_the_average_of_the_pseudo_values():
    """The value and the interval against the formula of docs/headline.md written out in loops, on a suite with samples
    of every size, failed fits and a benchmark of one problem; the value is the plain average of the indices."""
    order, (_, meta) = _order(SIZES, SIZE_KINDS), _suite(SIZES, SIZE_KINDS)
    for seed in range(3):
        m = _method(np.random.default_rng(seed), order, SIZES)
        assert len({t.sample.prefix for t in m.timing}) >= 4
        got = hl.index_over_problems(m, **meta)
        want, index = _reference(m, meta)
        assert (got.value, got.lo, got.hi, got.df) == pytest.approx((want.value, want.lo, want.hi, want.df), rel=1e-9)
        plain, _ = _reference(m, meta, only_areas=True)
        assert got.value == pytest.approx(plain.value, abs=1e-12) and got.se > plain.se
        assert isinstance(got, hl.Index) and got.label is None and math.isfinite(got.lo) and math.isfinite(got.hi)


def test_the_interval_covers_a_suite_of_fast_and_slow_runs():
    """100 problems, one budget, front area 0.6 each, a runtime of 0.1 s or 10 s with probability 1/2: the budget time
    is 1 s in expectation and the index 0.6 * 3 / 6 = 0.3. Every problem's index moves with the one budget time, so
    the indices have no spread and the plain interval has width 0: it covers 0.3 only when exactly 50 runs are fast,
    with probability 7.96 %. The linearised interval counts the times' spread. Exact repeated-sampling coverage over
    K ~ Binomial(100, 1/2) fast runs."""
    linearised = plain = 0.0
    areas, _ = _suite({"c": 100}, area=0.6)
    for k in range(101):
        m = hl.Measurements([1], areas, [_all_timed({"c": [0.1] * k + [10.0] * (100 - k)})])
        p = math.comb(100, k) / 2 ** 100
        got = hl.index_over_problems(m, **UNPLACED)
        linearised += p * (got.lo <= 0.3 <= got.hi)
        (t,) = hl.budget_times(m, **UNPLACED)
        naive = hl.average_over_problems({"c": [hl.time_index([1], [t.seconds], [0.6])] * 100}, **UNPLACED)
        plain += p * (naive.lo <= 0.3 <= naive.hi)
    assert linearised >= 0.93
    assert plain == pytest.approx(math.comb(100, 50) / 2 ** 100)        # 7.96 %: the gate fails without the correction


def test_one_type_timed_in_full_gives_the_delta_methods_half_width_exactly():
    """The fast-and-slow suite with 50 fast runs: every problem is timed, so the index's error is G (tau_hat - tau),
    G = -0.6 / 6 = -0.1, and tau_hat a mean of 100 log times of standard deviation sqrt(100 / 99). The half-width is
    t_{0.975, 99} |G| sd / sqrt(m), to rounding."""
    areas, _ = _suite({"c": 100}, area=0.6)
    got = hl.index_over_problems(hl.Measurements([1], areas, [_all_timed({"c": [0.1] * 50 + [10.0] * 50})]), **UNPLACED)
    assert got.value == pytest.approx(0.3, abs=1e-12) and got.df == pytest.approx(99)
    assert got.se == pytest.approx(0.1 * math.sqrt(100 / 99) / 10, rel=1e-9)
    assert (got.hi - got.lo) / 2 == pytest.approx(ag.t_ppf(0.975, 99) * got.se, rel=1e-9)


def test_the_time_error_shrinks_with_the_timed_problems_not_with_all():
    """400 problems of which 5 or 100 are timed: the budget time is a mean over these, so the index's error is
    |G| sd / sqrt(k) with sd the timed problems' own, k - 1 in its denominator. Scaling with all 400 would make it
    smaller by sqrt(k / 400), and a spread over k by sqrt((k - 1) / k)."""
    sizes, kinds = {"c": 400}, {"c": "synthetic"}
    order = _order(sizes, kinds)
    areas, meta = _suite(sizes, kinds, area=0.6)
    for k in (5, 100):
        logs = np.random.default_rng(k).normal(0, 0.4, k)
        place = {p: 10.0 ** x for p, x in zip(to.type_prefix(order, "synthetic", k), logs)}
        m = hl.Measurements([1], areas, [_sampled(order, {"synthetic": k}, lambda c, i: place[(c, i)])], order)
        got = hl.index_over_problems(m, **meta, partial=True)
        assert got.se == pytest.approx(0.1 * np.std(logs, ddof=1) / math.sqrt(k), rel=1e-9)


def test_the_benchmarks_mean_times_are_sampled():
    """The order samples within a problem type, not within a benchmark, so which benchmarks' problems a budget was timed
    on is chance: two benchmarks whose times lie 2 decades apart give a wider interval than two whose times coincide."""
    sizes, kinds = {"a": 60, "b": 60}, {"a": "synthetic", "b": "synthetic"}
    order = _order(sizes, kinds)
    areas, meta = _suite(sizes, kinds, area=0.6)
    width = {}
    for gap in (0.0, 2.0):
        timed = _sampled(order, {"synthetic": 16},
                         lambda c, i: 10.0 ** ((gap / 2 if c == "a" else -gap / 2) + 0.1 * (-1) ** i))
        got = hl.index_over_problems(hl.Measurements([1], areas, [timed], order), **meta, partial=True)
        width[gap] = got.hi - got.lo
    assert width[2.0] > 5 * width[0.0] > 0


def test_a_budget_without_a_time_leaves_no_index():
    """Case 2: with fewer than four answered fits in every type a budget has no time, and the method no index: not the
    index of the other budgets, not a number of any kind. The difference to another method has none either."""
    order, (_, meta) = _order(SIZES, SIZE_KINDS), _suite(SIZES, SIZE_KINDS)
    rng = np.random.default_rng(0)
    good = _method(rng, order, SIZES, name="good")
    dead = _ladder(order, lambda c, i: 10.0 if (c, i) in to.prefix(order, 12) else None)
    assert dead.sample.log10_time is None and max(dead.sample.answered.values()) == 3
    for j in range(5):
        bad = good._replace(method="bad", timing=[dead if i == j else t for i, t in enumerate(good.timing)])
        assert hl.budget_times(bad, **meta)[j].seconds is None
        for got in (hl.index_over_problems(bad, **meta), hl.index_difference(bad, good, **meta),
                    hl.index_difference(good, bad, **meta)):
            assert got == hl.IncompleteIndex("bad", float(j + 1))
            assert not hasattr(got, "value") and not any(isinstance(x, float) and x != j + 1 for x in vars(got).values())
            assert got.label == f"incomplete: budget {j + 1} could not be timed, too few answered fits"


def test_a_budget_timed_on_fewer_types_is_labelled():
    """Case 1: a type with fewer than four answered fits at a budget leaves its time to the other types. The index says
    so, and the difference says for which method; the quality average keeps all four types."""
    order, (_, meta) = _order(SIZES, SIZE_KINDS), _suite(SIZES, SIZE_KINDS)
    a = _method(np.random.default_rng(1), order, SIZES, fail=0.0, name="a")
    limits = to.type_prefix(order, "measured", 3)
    short = _ladder(order, lambda c, i: None if SIZE_KINDS[c] == "measured" and (c, i) not in limits else 30.0)
    b = a._replace(method="b", timing=[*a.timing[:3], short, a.timing[4]])
    assert hl.budget_times(b, **meta)[3].label == "timed on 3 of 4 types"
    got = hl.index_over_problems(b, **meta)
    assert got.notes == ("budget 4: timed on 3 of 4 types",) and got.label == got.notes[0]
    assert got.type_shares == pytest.approx({t: 0.25 for t in ag.PROBLEM_TYPES})
    assert hl.index_difference(a, b, **meta).label == "b, budget 4: timed on 3 of 4 types"
    assert hl.index_difference(a, a, **meta).label is None
    want, _ = _reference(b, meta)
    assert (got.value, got.lo, got.hi) == pytest.approx((want.value, want.lo, want.hi), rel=1e-9)


def test_typed_problems_lacking_a_type_are_refused_unless_partial():
    """Every headline average counts the problem types present equally; over problems that lack one of the four it
    would still read as the four-type average. Refused, as srbf analyze refuses it, unless partial=True."""
    three = {c: ag.PROBLEM_TYPES[i] for i, c in enumerate("abc")}
    areas = {c: {i: [0.2 + 0.1 * i] for i in range(4)} for c in "abc"}
    m = hl.Measurements([1], areas, [_all_timed({c: [0.5, 2.0, 1.0, 1.0] for c in "abc"})])
    keyed = dict(benchmarks=None, subsets=None, types={c: {i: t for i in range(4)} for c, t in three.items()})
    listed = dict(benchmarks=None, subsets=None, types={c: [t] * 4 for c, t in three.items()})
    values = {c: [0.2, 0.3, 0.4, 0.5] for c in "abc"}
    scalar = {c: {i: v for i, v in enumerate(vs)} for c, vs in values.items()}
    calls = (lambda **k: hl.average_over_problems(values, **listed, **k),
             lambda **k: hl.difference_over_problems(scalar, scalar, **keyed, **k),
             lambda **k: hl.budget_times(m, **keyed, **k),
             lambda **k: hl.index_over_problems(m, **keyed, **k),
             lambda **k: hl.index_difference(m, m, **keyed, **k))
    for call in calls:
        with pytest.raises(ag.IncompleteTypes, match="no measured problems"):
            call()
        assert call(partial=True) is not None
    assert hl.index_over_problems(m, **UNPLACED) is not None           # untyped problems are not refused
    from srbf.analysis import IncompleteTypes
    assert IncompleteTypes is ag.IncompleteTypes                         # srbf analyze refuses with the same class


def test_an_undefined_index_keeps_its_times_out():
    """A problem whose index is undefined (constant targets, the same for every method) is left out of the mean and
    counts in its benchmark's weight, and its times stay out of the budget times."""
    sizes = {"a": 12, "b": 12}
    areas = {c: {i: [None, None] if (c, i) == ("a", 3) else [0.2 + 0.01 * i, 0.4] for i in range(12)} for c in sizes}
    meta = dict(benchmarks=None, subsets=None, types={c: {i: t for i in range(12)}
                                                      for c, t in (("a", "synthetic"), ("b", "measured"))})

    def at(seconds):
        times = {c: [seconds if (c, i) == ("a", 3) else 1.0 + i for i in range(12)] for c in sizes}
        m = hl.Measurements([1, 2], areas, [_all_timed(times), _all_timed({c: [30 * x for x in ts]
                                                                           for c, ts in times.items()})])
        return hl.budget_times(m, **meta, partial=True), hl.index_over_problems(m, **meta, partial=True)
    (fast, index), (slow, other) = at(0.001), at(1000.0)
    assert fast == slow and index == other
    assert fast[0].sizes == {"synthetic": 11, "measured": 12} and index.n_problems == 23
    with pytest.raises(ValueError, match="undefined for every budget or for none"):
        hl.index_over_problems(hl.Measurements([1, 2], {"a": {0: [None, 0.5]}}, [hl.Timed({})] * 2), **UNPLACED)
    assert hl.index_over_problems(hl.Measurements([1], {"a": {0: [None]}}, [_all_timed({"a": [1.0]})]), **UNPLACED) is None


def test_the_difference_is_paired_and_counts_both_methods_times():
    order, (_, meta) = _order(SIZES, SIZE_KINDS), _suite(SIZES, SIZE_KINDS)
    a = _method(np.random.default_rng(4), order, SIZES, name="a")
    b = _method(np.random.default_rng(4), order, SIZES, slow=0.4, areas=a.areas, name="b")
    same = hl.index_difference(a, a, **meta)
    assert (same.value, same.lo, same.hi) == (0.0, 0.0, 0.0)
    got = hl.index_difference(a, b, **meta)
    (_, ia), (_, ib) = _reference(a, meta), _reference(b, meta)
    scalar = [{c: {i: x[(c, i)] for i in ps} for c, ps in a.areas.items()} for x in (ia, ib)]
    plain = hl.difference_over_problems(*scalar, **meta)
    assert got.value == pytest.approx(plain.value, abs=1e-12) and got.value > 0       # the same results, sooner
    assert got.hi - got.lo > plain.hi - plain.lo
    apart = math.hypot(*(hl.index_over_problems(m, **meta).se for m in (a, b)))
    assert got.se < 0.5 * apart                  # the same problems and nearly the same times: paired, their errors cancel
    assert hl.index_difference(a, a._replace(areas={}), **meta) is None
