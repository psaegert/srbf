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
