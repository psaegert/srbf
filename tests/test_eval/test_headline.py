"""srbf.headline: the front area of a run, the time index over a method's budgets, and their averages."""
import inspect
import math

import numpy as np
import pytest

from srbf import aggregate as ag
from srbf import headline as hl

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
def _suite(sizes, timed, kinds=None, area=0.5):
    """Measurements on a suite of one-budget catalogs (one benchmark each, of ``sizes[c]`` problems with ``area``),
    ``timed[c]`` the times of its first problems; with metadata keyed by problem (``kinds[c]``: the catalog's type)."""
    areas = {c: {i: [area] for i in range(n)} for c, n in sizes.items()}
    times = {c: {i: [t] for i, t in enumerate(ts)} for c, ts in timed.items()}
    types = None if kinds is None else {c: {i: kinds[c] for i in range(n)} for c, n in sizes.items()}
    return hl.Measurements([1], areas, times), dict(benchmarks=None, subsets=None, types=types)


def test_a_timing_problem_carries_its_benchmarks_weight_in_the_whole_suite():
    """One timing problem in a benchmark of 100 problems and one in a benchmark of 4: they weigh sqrt(100) : sqrt(4),
    the benchmarks' weights in the suite, not 1 : 1 as two problems of the timing subset would."""
    m, meta = _suite({"big": 100, "small": 4}, {"big": [0.01], "small": [100.0]})
    (t,) = hl.budget_times(m, **meta)
    assert math.log10(t) == pytest.approx((10 * -2 + 2 * 2) / 12)
    assert abs(math.log10(t) - 0.0) > 1          # the unweighted geometric mean is 1 s
    # a benchmark's weight is shared by its timing problems
    m, meta = _suite({"big": 100, "small": 4}, {"big": [0.01, 0.1], "small": [100.0]})
    (t,) = hl.budget_times(m, **meta)
    assert math.log10(t) == pytest.approx((10 * (-2 - 1) / 2 + 2 * 2) / 12)


def test_a_benchmark_without_timing_problems_leaves_its_weight_to_its_type():
    kinds = {"a": "synthetic", "b": "synthetic", "c": "measured"}
    # b has no timing problem: a holds the synthetic half alone, c the measured half
    m, meta = _suite({"a": 100, "b": 4, "c": 9}, {"a": [0.01], "c": [100.0]}, kinds)
    (t,) = hl.budget_times(m, **meta, partial=True)
    assert math.log10(t) == pytest.approx((-2 + 2) / 2)
    # the measured type has none: the synthetic benchmarks hold the whole weight, by their suite sizes
    m, meta = _suite({"a": 100, "b": 4, "c": 9}, {"a": [0.01], "b": [100.0]}, kinds)
    (t,) = hl.budget_times(m, **meta, partial=True)
    assert math.log10(t) == pytest.approx((10 * -2 + 2 * 2) / 12)


def test_failed_fits_do_not_count_towards_the_time():
    """Owner ruling 2026-09-18: a failed fit (no prediction) does not enter the budget's time. Its benchmark's other
    timing problems carry the benchmark's weight; a benchmark whose timing fits all failed leaves it to its type."""
    budgets = [1, 2]
    areas = {"a": {0: [0.1, 0.2], 1: [0.1, 0.2]}, "b": {0: [0.3, 0.4], 1: [0.3, 0.4]}}
    times = {"a": {0: [0.01, None], 1: [0.1, 1.0]}, "b": {0: [1.0, 10.0]}}
    t = hl.budget_times(hl.Measurements(budgets, areas, times), **UNPLACED)
    # budget 1: a's mean log time (-2 - 1) / 2 and b's 0, the benchmarks equal (2 problems each)
    assert math.log10(t[0]) == pytest.approx(((-2 - 1) / 2 + 0) / 2)
    # budget 2: a's failed fit leaves; a's survivor holds a's weight
    assert math.log10(t[1]) == pytest.approx((0 + 1) / 2)
    assert math.log10(t[1]) != pytest.approx(((-2 + 0) / 2 + 1) / 2)     # failures counted at 0.01 s would give this
    times["a"] = {0: [0.01, None], 1: [0.1, None]}
    t = hl.budget_times(hl.Measurements(budgets, areas, times), **UNPLACED)
    assert math.log10(t[1]) == pytest.approx(1.0)                         # every timing fit of a failed: b's alone
    times["b"] = {0: [1.0, None]}
    with pytest.raises(ValueError, match="has no time"):
        hl.budget_times(hl.Measurements(budgets, areas, times), **UNPLACED)


def test_bad_timing_rows_raise():
    areas = {"a": {0: [0.1], 1: [0.2]}}
    for times in ({"a": {2: [1.0]}}, {"a": {0: [1.0, 2.0]}}, {"a": {0: [0.0]}}, {"a": {0: [-1.0]}},
                  {"a": {0: [np.inf]}}, {"b": {0: [1.0]}}):
        with pytest.raises(ValueError):
            hl.budget_times(hl.Measurements([1], areas, times), **UNPLACED)
    with pytest.raises(ValueError, match="has no time"):
        hl.budget_times(hl.Measurements([1], areas, {}), **UNPLACED)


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
def _messy():
    """A method on 6 catalogs of 3 benchmarks and the 4 types, with subsets, undefined problems, failed timing fits, a
    budget out of order and budgets beyond both edges of the time range."""
    rng = np.random.default_rng(5)
    budgets = [1, 2, 8, 64, 512]
    scale = [10 ** -3.6, 10 ** -3.3, 10 ** -2.0, 10 ** -0.5, 10 ** 1.2]
    areas, times = {}, {}
    benchmarks, subsets, types = {}, {}, {}
    for c in range(6):
        cat = f"cat{c}"
        benchmarks[cat] = f"bench{c // 2}"
        areas[cat], times[cat], subsets[cat], types[cat] = {}, {}, {}, {}
        for p in range(3 + 2 * c):
            key = f"p{p}"
            undefined = p == 1 and c in (1, 4)
            areas[cat][key] = [None] * 5 if undefined else list(np.sort(rng.uniform(0, 1, 5)))
            subsets[cat][key] = "first" if p % 3 else "second"
            types[cat][key] = ag.PROBLEM_TYPES[c % 4]
            if p % 2 == 0 or undefined:
                spread = 10 ** rng.uniform(-0.4, 0.4)
                row = [s * spread * (300.0 if j == 4 and c == 5 else 1.0) for j, s in enumerate(scale)]
                row[1] = row[2] * 1.3 if c == 0 else row[1]          # budget 2 out of order on cat0
                # a failed fit at budget 64 wherever its catalog keeps two timed problems (a cell of one would
                # leave the interval unknown, tested on its own)
                times[cat][key] = [None if (p == 2 and j == 3 and c > 0) else x for j, x in enumerate(row)]
    return hl.Measurements(budgets, areas, times), dict(benchmarks=benchmarks, subsets=subsets, types=types)


def _plain_indices(m, meta):
    t = hl.budget_times(m, **meta)
    return {c: {k: hl.time_index(m.budgets, t, a) for k, a in ps.items()} for c, ps in m.areas.items()}


def _as_lists(values, meta):
    """Problem-keyed values and metadata as the list form of average_over_problems."""
    rows = {c: list(v.values()) for c, v in values.items()}
    lists = {name: None if meta[name] is None else {c: [meta[name][c][k] for k in values[c]] for c in values}
             for name in ("subsets", "types")}
    return rows, dict(benchmarks=meta["benchmarks"], **lists)


def test_the_correction_leaves_the_value_unchanged():
    """The pseudo-values' corrections sum to 0 under the average's weights, so the linearised index is the average of
    the problems' indices at the estimated budget times; only the interval changes."""
    m, meta = _messy()
    got = hl.index_over_problems(m, **meta)
    rows, lists = _as_lists(_plain_indices(m, meta), meta)
    plain = hl.average_over_problems(rows, **lists)
    assert got.value == pytest.approx(plain.value, abs=1e-12)
    assert (got.n_problems, got.n_sets, got.weights) == (plain.n_problems, plain.n_sets, pytest.approx(plain.weights))
    assert got.hi - got.lo > plain.hi - plain.lo       # the budget times' error widens it


def test_the_interval_covers_a_suite_of_fast_and_slow_runs():
    """100 problems, one budget, front area 0.6 each, a runtime of 0.1 s or 10 s with probability 1/2: the budget time
    is 1 s in expectation and the index 0.6 * 3 / 6 = 0.3. Every problem's index moves with the one budget time, so
    the indices have no spread and the plain interval has width 0: it covers 0.3 only when exactly 50 runs are fast,
    with probability 7.96 %. The linearised interval counts the times' spread. Exact repeated-sampling coverage over
    K ~ Binomial(100, 1/2) fast runs."""
    linearised = plain = 0.0
    for k in range(101):
        m, meta = _suite({"c": 100}, {"c": [0.1] * k + [10.0] * (100 - k)}, area=0.6)
        p = math.comb(100, k) / 2 ** 100
        got = hl.index_over_problems(m, **meta)
        linearised += p * (got.lo <= 0.3 <= got.hi)
        naive = hl.average_over_problems({"c": [x for x in _plain_indices(m, meta)["c"].values()]}, **UNPLACED)
        plain += p * (naive.lo <= 0.3 <= naive.hi)
    assert linearised >= 0.93
    assert plain == pytest.approx(math.comb(100, 50) / 2 ** 100)        # 7.96 %: the gate fails without the correction


def test_one_timing_cell_gives_the_delta_methods_half_width_exactly():
    """The fast-and-slow suite with 50 fast runs: every problem is timed, so the index's error is G (tau_hat - tau),
    G = -0.6 / 6 = -0.1, and tau_hat a mean of 100 log times of standard deviation sqrt(100 / 99). The half-width is
    t_{0.975, 99} |G| sd / sqrt(m), to rounding: the interval is the delta method's, not merely some widening of it."""
    m, meta = _suite({"c": 100}, {"c": [0.1] * 50 + [10.0] * 50}, area=0.6)
    got = hl.index_over_problems(m, **meta)
    assert got.value == pytest.approx(0.3, abs=1e-12)
    assert (got.hi - got.lo) / 2 == pytest.approx(ag.t_ppf(0.975, 99) * 0.1 * math.sqrt(100 / 99) / 10, rel=1e-9)


def test_the_time_error_shrinks_with_the_timed_problems_not_with_all():
    """400 problems of which 100 are timed (one in four): the budget time is a mean over the 100, so its error, and the
    index's, scale as 1 / sqrt(100), not 1 / sqrt(400). The standard error is |G| sd / sqrt(m) to within the
    stratified variance's (n - 1) terms."""
    m, meta = _suite({"c": 400}, {"c": [0.1] * 50 + [10.0] * 50}, area=0.6)
    got = hl.index_over_problems(m, **meta)
    se = (got.hi - got.lo) / 2 / ag.t_ppf(0.975, 399)
    by_timed = 0.1 * math.sqrt(100 / 99) / math.sqrt(100)
    assert se == pytest.approx(by_timed, rel=0.01)
    assert se > 1.9 * by_timed * math.sqrt(100 / 400)          # scaling with all 400 would halve it


def test_a_small_timing_cell_counts_the_degree_of_freedom_its_own_mean_uses():
    """5 catalogs of 200 problems, 5 timed in each, the areas equal: the index's only error is the budget time's, a
    weighted mean of 5 cell means of 5 times. Centred on its own mean a cell keeps 4 degrees of freedom, so its share
    of the variance is V_c^2 s_c^2 / m_c with s_c^2 = sum e^2 / (m_c - 1): without the cell's factor
    sqrt(m (n - 1) / ((m - 1) n)) the stratified variance over the 200 problems would see sum e^2 / m_c and fall short by
    (m_c - 1) / m_c = 0.8."""
    spread = {c: [s * k for s in (-0.4, -0.1, 0.0, 0.2, 0.3)] for k, c in enumerate("abcde", start=1)}
    m, meta = _suite({c: 200 for c in "abcde"}, {c: [10.0 ** (0.2 * k + e) for e in spread[c]]
                                                 for k, c in enumerate("abcde")}, area=0.6)
    got = hl.index_over_problems(m, **meta)
    g = 0.6 / 6
    delta = g * math.sqrt(sum((1 / 5) ** 2 * (sum(e * e for e in es) - sum(es) ** 2 / 5) / 4 / 5
                              for es in spread.values()))
    t = (got.hi - got.lo) / 2 / delta
    assert 1.96 < t < 1.97            # the delta method's standard error, on the strata's degrees of freedom (995)


def test_differences_between_the_catalogs_mean_times_are_no_error():
    """The timing subset is drawn catalog by catalog, a fixed number from each, so the catalogs' mean times are not
    sampled: two catalogs whose times lie 2 decades apart give the same interval as two whose times coincide, when the
    times within each catalog spread alike. Centred on the suite's mean time instead, the gap would widen it."""
    spread = [-0.3, 0.3, -0.1, 0.1, 0.2, -0.2]

    def at(gap):
        timed = {c: [10.0 ** (sign * gap / 2 + e) for e in spread] for c, sign in (("a", -1), ("b", 1))}
        m, meta = _suite({"a": 60, "b": 60}, timed, area=0.6)
        return hl.index_over_problems(m, **meta)

    same, apart = at(0.0), at(2.0)
    assert apart.value == pytest.approx(same.value, abs=1e-12)
    assert (apart.lo, apart.hi) == pytest.approx((same.lo, same.hi), abs=1e-12)
    assert same.hi - same.lo > 0


def test_a_cell_of_one_timed_problem_leaves_the_interval_unknown():
    """One timed problem has no spread, so the budget time's error is unknown, not 0: the interval is (-inf, inf), as
    srbf.aggregate gives for an unknown variance. Cells of one problem pool as strata of one problem do: two catalogs of
    one benchmark with one timed problem each form one cell, and a single one joins its unit's largest other cell."""
    m, meta = _suite({"a": 20}, {"a": [1.0]}, area=0.5)
    lone = hl.index_over_problems(m, **meta)
    assert lone.value == pytest.approx(0.5 * 3 / 6) and (lone.lo, lone.hi) == (-math.inf, math.inf)
    one_bench = dict(benchmarks={"a": "B", "b": "B", "c": "B"}, subsets=None, types=None)
    areas = {c: {i: [0.5] for i in range(10)} for c in "abc"}
    pooled = hl.Measurements([1], areas, {"a": {0: [1.0]}, "b": {0: [10.0]}})
    joined = hl.Measurements([1], areas, {"a": {0: [1.0]}, "b": {0: [10.0], 1: [3.0], 2: [0.3]}})
    for m in (pooled, joined):
        got = hl.index_over_problems(m, **one_bench)
        assert math.isfinite(got.lo) and math.isfinite(got.hi) and got.hi > got.lo
    # a second benchmark with a single timed problem: unknown again
    alone = hl.Measurements([1], {**areas, "d": {i: [0.5] for i in range(10)}}, {**joined.times, "d": {0: [2.0]}})
    got = hl.index_over_problems(alone, benchmarks={**one_bench["benchmarks"], "d": "D"}, subsets=None, types=None)
    assert (got.lo, got.hi) == (-math.inf, math.inf)
    # at a budget that does not move the index (its area is the one before it, so the curve is flat whatever its time)
    # a lone cell costs nothing
    late = hl.Measurements([1, 2], {"a": {i: [0.5, 0.5] for i in range(20)}},
                           {"a": {0: [1.0, 50.0], 1: [2.0, None], 2: [0.5, None]}})
    got = hl.index_over_problems(late, **UNPLACED)
    assert math.isfinite(got.lo) and math.isfinite(got.hi)
    diff = hl.index_difference(hl.Measurements([1], {"a": {i: [0.5] for i in range(20)}}, {"a": {0: [1.0]}}),
                               hl.Measurements([1], {"a": {i: [0.4] for i in range(20)}},
                                               {"a": {0: [1.0], 1: [2.0]}}), **UNPLACED)
    assert (diff.lo, diff.hi) == (-math.inf, math.inf)


def test_a_benchmark_of_one_problem_timed_in_full_has_no_time_error():
    """A cell of one problem whose problem is timed is measured in full: no sampling error, so the interval stays
    finite. The release suite has such benchmarks (catalogs under 10 problems are timed in full); counted as unknown,
    they made every index interval (-inf, inf). Its time still enters the budget time, so it moves the value."""
    areas = {"a": {i: [0.2 + 0.03 * i] for i in range(20)}, "s": {0: [0.9]}}
    timed = {"a": {0: [1.0], 1: [3.0], 2: [0.3]}}
    got = {t: hl.index_over_problems(hl.Measurements([1], areas, {**timed, "s": {0: [t]}}), **UNPLACED)
           for t in (50.0, 0.05)}
    for r in got.values():
        assert math.isfinite(r.lo) and math.isfinite(r.hi) and r.hi > r.lo
    assert got[50.0].value != pytest.approx(got[0.05].value)
    # also where that benchmark is the only unit of its type
    kinds = {"a": "synthetic", "s": "measured"}
    types = {c: {i: kinds[c] for i in areas[c]} for c in areas}
    typed = hl.index_over_problems(hl.Measurements([1], areas, {**timed, "s": {0: [50.0]}}), benchmarks=None,
                                   subsets=None, types=types, partial=True)
    assert math.isfinite(typed.lo) and math.isfinite(typed.hi) and typed.hi > typed.lo
    # a one-problem benchmark that holds the only timed problem of its unit, but the unit has more problems: unknown
    two = {"a": areas["a"], "s": {0: [0.9], 1: [0.8]}}
    lone = hl.index_over_problems(hl.Measurements([1], two, {**timed, "s": {0: [50.0]}}),
                                  benchmarks={"a": "A", "s": "S"}, subsets=None, types=None)
    assert (lone.lo, lone.hi) == (-math.inf, math.inf)


def test_a_budget_without_a_successful_timed_fit_names_the_budget_and_the_method():
    """srbf has no rule yet for a budget whose timing fits all failed (docs/headline.md, A budget's time): the index is
    refused, and the message says which method and which budget."""
    areas = {"a": {i: [0.3, 0.5] for i in range(4)}}
    m = hl.Measurements([1, 8], areas, {"a": {0: [0.1, None], 1: [0.2, None]}}, method="pysr")
    with pytest.raises(ValueError, match="method 'pysr': budget 8 has no time"):
        hl.index_over_problems(m, **UNPLACED)
    with pytest.raises(ValueError, match="an unnamed method .*budget 8 has no time"):
        hl.budget_times(m._replace(method=""), **UNPLACED)


def test_typed_problems_lacking_a_type_are_refused_unless_partial():
    """Every headline average counts the problem types present equally; over problems that lack one of the four it
    would still read as the four-type average. Refused, as srbf analyze refuses it, unless partial=True."""
    three = {c: ag.PROBLEM_TYPES[i] for i, c in enumerate("abc")}
    areas = {c: {i: [0.2 + 0.1 * i] for i in range(3)} for c in "abc"}
    times = {c: {0: [0.5], 1: [2.0]} for c in "abc"}
    m = hl.Measurements([1], areas, times)
    keyed = dict(benchmarks=None, subsets=None, types={c: {i: t for i in range(3)} for c, t in three.items()})
    listed = dict(benchmarks=None, subsets=None, types={c: [t] * 3 for c, t in three.items()})
    values = {c: [0.2, 0.3, 0.4] for c in "abc"}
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
    """A problem whose index is undefined (constant targets, the same for every method) is left out of the mean, and
    its times stay out of the budget times: the timing problems are the timing subset's problems with an index."""
    m, meta = _messy()
    assert m.times["cat1"]["p1"] is not None and m.areas["cat1"]["p1"][0] is None
    without = hl.Measurements(m.budgets, m.areas, {c: {k: v for k, v in ps.items() if not (c == "cat1" and k == "p1")}
                                                   for c, ps in m.times.items()})
    slower = hl.Measurements(m.budgets, m.areas, {c: {k: ([x * 50 if x else x for x in v] if (c, k) == ("cat1", "p1")
                                                          else v) for k, v in ps.items()} for c, ps in m.times.items()})
    assert list(hl.budget_times(m, **meta)) == list(hl.budget_times(without, **meta)) == list(hl.budget_times(slower, **meta))
    assert hl.index_over_problems(m, **meta) == hl.index_over_problems(without, **meta)


def test_the_messy_suite_has_a_known_interval():
    """_messy has failed fits and undefined problems but no timing cell of one problem: its intervals are finite, so
    the tests that compare their widths compare numbers."""
    m, meta = _messy()
    got = hl.index_over_problems(m, **meta)
    assert math.isfinite(got.lo) and math.isfinite(got.hi)
    assert any(x is None for ps in m.times.values() for row in ps.values() for x in row)


def test_a_method_against_itself_differs_by_nothing():
    m, meta = _messy()
    got = hl.index_difference(m, m, **meta)
    assert (got.value, got.lo, got.hi) == (0.0, 0.0, 0.0)


def test_the_difference_is_paired_and_counts_both_methods_times():
    m, meta = _messy()
    slow = hl.Measurements(m.budgets, m.areas, {c: {k: [x * 3 if x else x for x in v] for k, v in ps.items()}
                                                for c, ps in m.times.items()})
    got = hl.index_difference(m, slow, **meta)
    plain = hl.difference_over_problems(_plain_indices(m, meta), _plain_indices(slow, meta), **meta)
    assert got.value == pytest.approx(plain.value, abs=1e-12) and got.value > 0       # the same results, sooner
    assert got.hi - got.lo > plain.hi - plain.lo
    assert hl.index_difference(m, hl.Measurements(m.budgets, {}, {}), **meta) is None


def test_the_index_without_any_problem_with_an_index():
    m = hl.Measurements([1], {"a": {0: [None]}}, {"a": {0: [1.0]}})
    assert hl.index_over_problems(m, **UNPLACED) is None
