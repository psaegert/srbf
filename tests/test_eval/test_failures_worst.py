"""A failed problem in srbf analyze and in the paired reports: it counts as the worst value where an order is read (the
median, the distribution, ranks and comparisons of log10 FVU and R²), and the means leave it out, as on the results page
(docs/metrics.md, "Failures in medians and comparisons")."""
import importlib.util
import math
import os
import sys

import numpy as np
import pytest

from srbf import derive_metrics
from srbf.analysis import Metric, RunResult, leaderboard, weighting_sensitivity_lines
from srbf.reporting import draw_values, failures_worst, paired_report, paired_report_at_time

ARITY = {"add": 2, "mul": 2, "sin": 1}
LAW = ["add", "mul", "x1", "x1", "sin", "x1"]
COLUMNS = ("y", "y_val", "y_pred", "y_pred_val", "skeleton", "predicted_skeleton_prefix", "prediction_success",
           "benchmark_eq_id", "eval_row_index", "placeholder")


def _snapshot(errors, no_validation=(), per_expression=1):
    """One problem per entry: the size of the prediction's error, or None for a failed problem."""
    y, cols = np.linspace(-1, 1, 16), {k: [] for k in COLUMNS}
    for i, error in enumerate(errors):
        pred = None if error is None else y + error * np.sin(9 * y)
        empty = i in no_validation
        row = {"y": y, "y_val": y[:0] if empty else y, "y_pred": pred, "y_pred_val": pred if pred is None or not empty else pred[:0],
               "skeleton": LAW, "predicted_skeleton_prefix": None if error is None else LAW, "prediction_success": error is not None,
               "benchmark_eq_id": f"e{i // per_expression:03d}", "eval_row_index": i, "placeholder": False}
        for k, v in row.items():
            cols[k].append(v)
    return cols


def _scored(errors, **kwargs):
    return derive_metrics(_snapshot(errors, **kwargs), operator_arity=ARITY)


def _median_r2(errors, **kwargs):
    table = leaderboard([RunResult("m", "b", _snapshot(errors, **kwargs))], metrics=["r2_val", "log10_fvu_val"], operator_arity=ARITY)
    return table["Median R² (val)"].iloc[0], table["log10 FVU (val)"].iloc[0]


def test_the_median_r2_of_srbf_analyze_counts_a_failed_problem_as_the_worst_value():
    errors = [.1, .2, .3, .4, .5]
    r2 = sorted(_scored(errors)["r2_val"])
    assert _median_r2(errors)[0] == r2[2]
    assert _median_r2(errors + [None, None])[0] == r2[1]             # seven problems, the two failures below every answer
    assert _median_r2(errors + [None] * 6)[0] == -math.inf           # most problems failed
    # the mean of log10 FVU describes the predictions that were made
    assert _median_r2(errors + [None, None])[1] == pytest.approx(_median_r2(errors)[1])


def test_a_problem_the_metric_is_not_defined_for_is_no_failure():
    errors = [.1, .2, .3, None, None]
    assert _median_r2(errors, no_validation=(3, 4))[0] == sorted(_scored(errors)["r2_val"][:3])[1]
    column = failures_worst(_scored(errors, no_validation=(4,)), "log10_fvu_val")["log10_fvu_val"]
    assert column[3] == math.inf and np.isnan(column[4])


def test_only_the_unbounded_metrics_are_read_this_way():
    scored = _scored([.1, None])
    assert failures_worst(scored, "mdl_ratio") is scored and failures_worst(scored, "f1_score") is scored
    assert failures_worst(scored, "r2_fit")["r2_fit"][1] == -math.inf and not scored["r2_fit"][1] == -math.inf


def test_a_paired_report_ranks_a_failure_last_and_leaves_it_out_of_the_mean():
    a = _scored([.01] * 5 + [None] * 3 + [1e-6, None])
    b = _scored([.1] * 5 + [.1] * 3 + [1e-7, None])                  # the ninth problem recovered by both, the tenth failed by both
    for key, higher in (("log10_fvu_val", False), ("r2_val", True)):
        report = paired_report(a, b, key, higher_is_better=higher, allow_unverified=True)
        assert (report["n_pairs"], report["n_only_a"], report["n_only_b"], report["n_ranked"]) == (6, 0, 3, 10)
        assert report["win_rate"] == {"a_better": 5, "b_better": 3, "tied": 2}
        assert report["prob_superiority"] == pytest.approx(.6)
        assert report["wilcoxon"]["n_zero"] == 2 and 0 < report["wilcoxon"]["p"] < 1
        assert all(np.isfinite(report[k]) for k in ("delta_mean", "ci_lower", "ci_upper", "p_value", "mde_80"))
        answered = [i for i in range(10) if i not in (5, 6, 7, 9)]
        deltas = np.asarray([a[key][i] - b[key][i] for i in answered])
        assert report["ci_lower"] <= deltas.mean() <= report["ci_upper"]
    assert all(len(v) == 1 for v in draw_values(a, "log10_fvu_val").values()) and len(draw_values(a, "log10_fvu_val")) == 6


def test_the_median_difference_is_infinite_where_it_falls_among_the_failures():
    report = paired_report(_scored([None] * 7 + [.1] * 3), _scored([.1] * 10), "log10_fvu_val", higher_is_better=False,
                           allow_unverified=True)
    assert report["delta_median"] == math.inf and report["median_ci_upper"] == math.inf
    assert not np.isnan(report["median_ci_lower"]) and report["win_rate"] == {"a_better": 0, "b_better": 7, "tied": 3}


def test_a_method_that_fails_everything_still_loses():
    report = paired_report(_scored([None] * 4), _scored([.1] * 4), "r2_val", allow_unverified=True)
    assert report["n_pairs"] == 0 and np.isnan(report["delta_mean"]) and report["p_value"] != report["p_value"]
    assert report["win_rate"] == {"a_better": 0, "b_better": 4, "tied": 0} and report["prob_superiority"] == 0


def _exporter():
    scripts = os.path.join(os.path.dirname(__file__), "..", "..", "scripts")
    spec = importlib.util.spec_from_file_location("site_export_v2", os.path.join(scripts, "site_export_v2.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("site_export_v2", module)
    spec.loader.exec_module(module)
    return module


def _site_rows(export, scored, per_expression):
    """The results page's rows of a scored snapshot: a problem is an expression, its runs are the expression's problems."""
    rows = {}
    for i, value in enumerate(scored["log10_fvu_val"]):
        row = {**dict.fromkeys(export.RATE_KEYS, 0.0), **dict.fromkeys(export.CONT_KEYS)}
        row.update(success=float(scored["prediction_success"][i]), log10_fvu_val=None if np.isnan(value) else float(value))
        rows[(i % per_expression + 1, i // per_expression)] = row
    return rows


def _draw(rng, n):
    return [None if u < .3 else (10.0 ** rng.uniform(-9, 1)) for u in rng.random(n)]


@pytest.mark.parametrize("per_expression", [1, 3])
def test_a_paired_report_compares_as_the_results_page_does(per_expression):
    export, rng = _exporter(), np.random.default_rng(3)
    a, b = (_scored(_draw(rng, 40 * per_expression), per_expression=per_expression) for _ in range(2))
    page = export.paired_cell(*(_site_rows(export, s, per_expression) for s in (a, b)))["m"]["log10_fvu_val"]
    report = paired_report(a, b, "log10_fvu_val", higher_is_better=False, allow_unverified=True)
    assert (report["n_pairs"], report["n_ranked"]) == (page[0], page[3])
    assert (report["win_rate"]["a_better"], report["win_rate"]["b_better"]) == (page[6], page[7])
    assert report["prob_superiority"] == pytest.approx((1 + page[4] / page[3]) / 2, abs=1e-6)


def test_at_equal_time_a_failure_counts_at_the_rung_it_happened_at():
    export, rng = _exporter(), np.random.default_rng(4)

    def rung(seconds):
        scored = _scored(_draw(rng, 60))
        return {**scored, "fit_time": [seconds] * 60}

    series_a, series_b = {1: rung(1.0), 100: rung(100.0)}, {1: rung(1.0), 100: rung(100.0)}
    at_rung = paired_report_at_time(series_a, series_b, "log10_fvu_val", 1.0, higher_is_better=False, allow_unverified=True)
    plain = paired_report(series_a[1], series_b[1], "log10_fvu_val", higher_is_better=False, allow_unverified=True)
    for key in ("n_pairs", "n_ranked", "win_rate", "prob_superiority", "delta_median", "wilcoxon", "delta_mean", "p_value"):
        assert at_rung[key] == plain[key], key
    between = paired_report_at_time(series_a, series_b, "log10_fvu_val", 10.0, higher_is_better=False, allow_unverified=True)
    positions = [export.position(*(_site_rows(export, s[r], 1) for r in (1, 100)), 0.5) for s in (series_a, series_b)]
    page = export.paired_cell_at(*positions)["m"]["log10_fvu_val"]
    assert (between["n_pairs"], between["n_ranked"]) == (page[0], page[3])
    assert (between["win_rate"]["a_better"], between["win_rate"]["b_better"]) == (page[6], page[7])
    assert between["prob_superiority"] == pytest.approx((1 + page[4] / page[3]) / 2, abs=1e-6)


def _column(values, per_expression, seconds=None):
    """A judged column of log10 FVU, None a failed problem, with ``per_expression`` problems per expression."""
    out = {"benchmark_eq_id": [f"e{i // per_expression:03d}" for i in range(len(values))],
           "log10_fvu_val": np.asarray([np.nan if v is None else v for v in values]), "prediction_success": [v is not None for v in values]}
    return out if seconds is None else {**out, "fit_time": [seconds] * len(values)}


def _paired(a, b, **kwargs):
    return paired_report(a, b, "log10_fvu_val", higher_is_better=False, allow_unverified=True, n=500, **kwargs)


def test_an_expressions_failed_problems_count_in_every_rank_statistic():
    # on every expression A answers one of three problems, slightly better than B, which answers all three
    level = np.random.default_rng(0).normal(-3, .5, 40)
    a, b = _column([v for x in level for v in (x - .1, None, None)], 3), _column(np.repeat(level, 3), 3)
    for kwargs in ({}, {"hierarchical": True}, {"worst_rank": True}):
        report = _paired(a, b, **kwargs)
        assert report["win_rate"] == {"a_better": 0, "b_better": 40, "tied": 0} and report["prob_superiority"] == pytest.approx(1 / 3)
        assert report["delta_median"] == math.inf and report["wilcoxon"]["p"] < 1e-6
        assert report["delta_mean"] == pytest.approx(-.1)                    # the answered problems
    block = report["worst_rank"]
    assert (block["median_delta"], block["win_rate"], block["wilcoxon"]) == (math.inf, report["win_rate"], report["wilcoxon"])
    assert block["median_ci"] == (report["median_ci_lower"], report["median_ci_upper"]) == (math.inf, math.inf)
    assert _paired(b, a)["delta_median"] == -math.inf


@pytest.mark.parametrize("rungs", [1, 2])
def test_the_difference_never_favours_the_method_that_loses_more_pairs(rungs):
    from srbf.reporting import _compare
    rng = np.random.default_rng(rungs)

    def terms():
        weights = [1.0] if rungs == 1 else (lambda w: [1 - w, w])(rng.uniform())
        return [(w, np.where(rng.random(k) < .4, math.inf, rng.integers(-9, 2, k).astype(float))) for w, k in zip(weights, rng.integers(1, 4, 2))]

    seen = set()
    for _ in range(3000):
        difference, superiority = _compare(terms(), terms(), "log10_fvu_val", False)
        assert np.sign(difference) == -np.sign(superiority), (difference, superiority)      # a low log10 FVU is better
        seen.add((np.sign(difference), np.sign(superiority)))
    assert {(1, -1), (-1, 1), (0, 0)} <= seen
    assert _compare([(1.0, np.array([-3.0]))], [(1.0, np.array([-5.0]))], "log10_fvu_val", False) == (2.0, -1.0)


def test_as_many_failures_on_either_side_speak_for_neither():
    # A answers one of two problems, slightly better than B, which answers both: two pairs won, two lost
    a, b = _column([-3.1, None] * 40, 2), _column([-3.0] * 80, 2)
    report = _paired(a, b)
    assert report["win_rate"]["tied"] == 40 and report["prob_superiority"] == .5
    assert report["delta_median"] == 0 and report["wilcoxon"]["p"] == 1
    # a tie decides nothing: A answers one of three problems and B none
    a, b = _column([-3.0, None, None] * 40, 3), _column([None] * 120, 3)
    report = _paired(a, b)
    assert report["win_rate"]["a_better"] == 40 and report["delta_median"] == -math.inf and report["wilcoxon"]["p"] < 1e-6
    # each method fails on the half the other answers: the median difference is 0 whatever the seed
    a, b = _column([None] * 20 + [-3.0] * 20, 1), _column([-3.0] * 20 + [None] * 20, 1)
    for seed in range(4):
        report = _paired(a, b, rng=seed)
        assert (report["delta_median"], report["median_ci_lower"], report["median_ci_upper"]) == (0, -math.inf, math.inf)


def test_a_failure_at_the_far_rung_does_not_decide_a_time():
    # A fails at 1 s and wins at 100 s; at 79 s the second rung has nine tenths of the weight
    a, b = {1: _column([None] * 8, 1, 1.0), 2: _column([-6.0] * 8, 1, 100.0)}, {r: _column([-3.0] * 8, 1, s) for r, s in ((1, 1.0), (2, 100.0))}
    a[1]["log10_fvu_val"][0], a[1]["prediction_success"][0] = -3.0, True      # one answer, for the rung to have a time
    for t, wins in ((100 ** .9, "a_better"), (100 ** .1, "b_better")):
        report = paired_report_at_time(a, b, "log10_fvu_val", t, higher_is_better=False, allow_unverified=True, n=500)
        assert report["win_rate"][wins] >= 7 and report["delta_median"] == (-3.0 if wins == "a_better" else math.inf)


def test_a_failure_ties_with_a_prediction_without_a_finite_value_as_on_the_results_page():
    export, column = _exporter(), _column([math.inf, None, -3.0], 1)
    failed = _column([None] * 3, 1)
    page = export.paired_cell(*(_site_rows(export, s, 1) for s in (column, failed)))["m"]["log10_fvu_val"]
    report = _paired(column, failed)
    assert (page[6], page[7]) == (1, 0) and report["win_rate"] == {"a_better": 1, "b_better": 0, "tied": 2}


def test_the_views_of_srbf_analyze_take_a_median_among_the_failures(tmp_path):
    pytest.importorskip("matplotlib")
    from srbf.analysis import build_report, distribution_figure, export_data
    runs = [RunResult("often", bench, _snapshot([.1, .2, .3, None])) for bench in ("b1", "b2")]
    runs += [RunResult("never", bench, _snapshot([.1, None, None, None])) for bench in ("b1", "b2")]
    median = Metric("r2_val", "Median R² (val)", True, statistic="median")
    text = open(build_report(runs, str(tmp_path), operator_arity=ARITY, metrics=[median]), encoding="utf-8").read()
    assert "| never | 8 | -inf [" in text
    labels = [t.get_text() for t in distribution_figure(runs, median, operator_arity=ARITY).axes[0].get_xticklabels()]
    assert labels == ["never\n(2 of 8 problems)", "often\n(6 of 8 problems)"]
    lines = weighting_sensitivity_lines(runs, leaderboard(runs, metrics=[median], operator_arity=ARITY), [median], operator_arity=ARITY)
    assert any(line.startswith("| Median R² (val) | none |") for line in lines)
    import json
    records = json.load(open(export_data(runs, str(tmp_path / "d.json"), metrics=[median], operator_arity=ARITY)))["records"]
    assert {(r["series"], r["r2_val"]["value"] is None, r["r2_val"]["n"]) for r in records} == {("often", False, 4), ("never", True, 4)}


def test_as_many_failures_on_either_side_speak_for_neither_in_the_worst_rank_block_either():
    # a metric that leaves failures out: 10 expressions only A answers, 10 only B, and 30 that both do, equally well
    a = {"benchmark_eq_id": [f"e{i:02d}" for i in range(50)], "f1_score": [None if 0 <= i < 10 else .5 for i in range(50)]}
    b = {**a, "f1_score": [None if 10 <= i < 20 else .5 for i in range(50)]}
    block = paired_report(a, b, "f1_score", allow_unverified=True, worst_rank=True, n=500)["worst_rank"]
    assert (block["n_imputed_a"], block["n_imputed_b"], block["n_union"]) == (10, 10, 50)
    assert (block["median_delta"], block["median_ci"], block["prob_superiority"]) == (0.0, (0.0, 0.0), .5)


def test_resampling_the_problems_too_keeps_the_failures():
    """The interval of ``hierarchical=True`` is one for the value beside it, which counts the failures."""
    level = np.linspace(-4, -2, 12)
    a, b = _column([v for x in level for v in (x, None, None)], 3), _column(np.repeat(level + .1, 3), 3)
    report = _paired(a, b, hierarchical=True)
    lo, hi = report["prob_superiority_ci"]
    assert report["prob_superiority"] == pytest.approx(1 / 3) and lo < 1 / 3 < hi and report["median_ci_upper"] == math.inf


MEDIAN = Metric("r2_val", "Median R² (val)", True, statistic="median")


def test_the_weighting_check_compares_the_median_r2_with_the_failures():
    from srbf.analysis import HEADLINE, _paired_significant
    rng, benchmarks = np.random.default_rng(0), ("b1", "b2", "b3")

    def runs(failed):
        """The answered problems of both methods are equally good; one fails 14 of 20 in every benchmark."""
        return [RunResult(name, bench, _snapshot([None] * k + list(rng.uniform(.1, .2, 20 - k)))) for name, k in (("often", failed), ("never", 0)) for bench in benchmarks]

    significant = [_paired_significant(runs(failed), "often", "never", MEDIAN, HEADLINE, engine=None, operator_arity=ARITY) for failed in (14, 0)]
    assert significant == [True, False]


def test_the_weighting_check_reads_two_medians_among_the_failures_as_equal():
    runs = [RunResult(name, bench, _snapshot([None] * 3 + [.1])) for name in ("a", "b") for bench in ("b1", "b2")]
    table = leaderboard(runs, metrics=[MEDIAN], operator_arity=ARITY)
    assert list(table[MEDIAN.label]) == [-math.inf, -math.inf]
    lines = weighting_sensitivity_lines(runs, table, [MEDIAN], operator_arity=ARITY)
    assert "| Median R² (val) | none | none |" in lines


def test_the_median_mark_of_the_distribution_figure_counts_the_failures():
    pytest.importorskip("matplotlib")
    from srbf.analysis import distribution_figure
    errors = [.1, .2, .3, .4, .5]
    figure = distribution_figure([RunResult("m", "b", _snapshot(errors + [None, None]))], MEDIAN, operator_arity=ARITY)
    marks = [segment[0][1] for c in figure.axes[0].collections if type(c).__name__ == "LineCollection" for segment in c.get_segments()]
    assert marks == [pytest.approx(sorted(_scored(errors)["r2_val"])[1])]        # the fourth of seven problems


def test_wilcoxons_test_ranks_infinite_differences_with_every_scipy_srbf_allows(monkeypatch):
    """scipy up to 1.10 adds the differences up to look for a NaN, so it returns NaN where failures stand on both sides."""
    import scipy.stats
    scipy_now, differences = scipy.stats.wilcoxon, np.array([math.inf, math.inf, -math.inf, 1.0, -2.0, 0.0, 3.0])

    def scipy_1_10(x, **kwargs):
        with np.errstate(invalid="ignore"):
            return type("Result", (), {"statistic": math.nan, "pvalue": math.nan}) if np.isnan(np.sum(x)) else scipy_now(x, **kwargs)

    monkeypatch.setattr(scipy.stats, "wilcoxon", scipy_1_10)
    from srbf.reporting import _wilcoxon
    assert _wilcoxon(differences, "pratt")["p"] == pytest.approx(scipy_now(np.clip(differences, -9, 9), zero_method="pratt", method="approx").pvalue)
