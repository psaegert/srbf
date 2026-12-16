"""srbf.headline: the front area of a run, the time index over a method's budgets, and their averages."""
import inspect
import math

import numpy as np
import pytest

from srbf import aggregate as ag
from srbf import headline as hl

EPS = np.finfo(np.float64).eps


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
def test_a_budgets_time_is_the_geometric_mean():
    assert hl.budget_time([0.1, 10.0]) == pytest.approx(1.0)
    assert hl.budget_time([2.0, 8.0]) == pytest.approx(4.0)
    assert hl.budget_time([3.0]) == pytest.approx(3.0)
    for bad in ([], [0.0, 1.0], [-1.0], [np.nan, 1.0], [np.inf]):
        with pytest.raises(ValueError):
            hl.budget_time(bad)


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
    got = hl.average_over_problems(values)
    want = ag.combine([ag.SetStat(len(m), sum(m), sum(x * x for x in m)) for m in values.values()], "normal")
    assert (got.value, got.lo, got.hi) == pytest.approx((want.mu, want.lo, want.hi))
    assert got == ag.average({k: [[x] for x in v] for k, v in values.items()}, "mean")
    assert got.n_problems == 5 and got.n_sets == 2
    assert hl.average_over_problems({}) is None


def test_a_problem_with_several_runs_counts_with_their_mean():
    several = hl.average_over_problems({"a": [[0.1, 0.3], 0.5], "b": [np.array([0.0, 0.2]), 0.3, 0.7]})
    one = hl.average_over_problems({"a": [0.2, 0.5], "b": [0.1, 0.3, 0.7]})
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
    with_undefined = hl.average_over_problems({"a": [0.2, None, 0.5], "b": [0.1, 0.3, 0.7]})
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
    got = hl.difference_over_problems(a, b)
    want = hl.average_over_problems({"s": [0.5 - 0.4, 0.3 - 0.1], "t": [0.2 - 0.15]})
    assert (got.value, got.lo, got.hi) == pytest.approx((want.value, want.lo, want.hi))
    assert got.n_problems == 3


def test_an_unpaired_or_undefined_problem_counts_in_the_weight_only():
    a = {"s": {"p1": 0.5, "p2": None, "p3": 0.4}, "t": {"p4": 0.2}}
    b = {"s": {"p1": 0.4, "p2": 0.3, "p5": 0.1}, "t": {"p4": float("nan")}}
    got = hl.difference_over_problems(a, b)
    assert got == hl.average_over_problems({"s": [0.5 - 0.4, None, None, None], "t": [None]})
    assert hl.difference_over_problems({"s": {"p1": 0.5}}, {"s": {"p2": 0.5}}) is None
    assert hl.difference_over_problems({}, {}) is None
