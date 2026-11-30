"""srbf analyze --weighting-sensitivity: the separate analysis of how much the averages depend on the benchmark
weights (docs/averaging.md, "Weighting sensitivity (separate analysis)"). The main results show the square-root
weights only; the opt-in report adds each model's averages with every benchmark equal (q = 0) and every problem equal
(q = 1), the pairs whose order changes and the pairs whose significance flips. Its rows are pinned against the
sensitivity rows srbf analyze wrote at 103c0f90b (tests/fixtures/weighting_sensitivity_103c0f90b.json)."""
import json
import os

import numpy as np

from srbf.analysis import DEFAULT_METRICS, RunResult, leaderboard

ARITY = {"add": 2, "mul": 2, "sin": 1}
GT = ["add", "mul", "x1", "x1", "sin", "x1"]
WRONG = ["mul", "x1", "sin", "x1"]
FIXTURE = os.path.join(os.path.dirname(__file__), "..", "fixtures", "weighting_sensitivity_103c0f90b.json")
# benchmark sizes far apart, and models that do well on different ones, so the order moves with the weights
SIZES = {"big": 40, "mid": 12, "small": 3, "tiny": 2}
PROFILES = {"wide": {"big": 0.9, "mid": 0.5, "small": 0.1, "tiny": 0.0},
            "narrow": {"big": 0.3, "mid": 0.6, "small": 0.9, "tiny": 1.0},
            "even": {"big": 0.6, "mid": 0.6, "small": 0.5, "tiny": 0.5}}


def _snapshot(n_expr, draws, recovery_rate, rng):
    n = 8
    cols = {k: [] for k in ("y", "y_pred", "y_val", "y_pred_val", "skeleton", "predicted_skeleton_prefix", "benchmark_eq_id", "placeholder")}
    for e in range(n_expr):
        recovered = rng.random() < recovery_rate
        for _ in range(draws):
            base = np.linspace(-1, 1, n) + e * 0.01
            cols["y"].append(base.copy())
            cols["y_val"].append(base.copy())
            if recovered:
                cols["y_pred"].append(base.copy())
                cols["y_pred_val"].append(base.copy())
                cols["predicted_skeleton_prefix"].append(list(GT))
            else:
                cols["y_pred"].append(base + rng.normal(scale=0.6, size=n))
                cols["y_pred_val"].append(base + rng.normal(scale=0.6, size=n))
                cols["predicted_skeleton_prefix"].append(list(WRONG))
            cols["skeleton"].append(list(GT))
            cols["benchmark_eq_id"].append(f"eq{e}")
            cols["placeholder"].append(False)
    return cols


def sensitivity_runs():
    """Three models on four benchmarks of 40, 12, 3 and 2 problems, two runs each (fixed seed)."""
    rng = np.random.default_rng(20261130)
    return [RunResult(model=model, benchmark=bench, snapshot=_snapshot(n, 2, prof[bench], rng))
            for model, prof in PROFILES.items() for bench, n in SIZES.items()]


def metrics():
    return list(DEFAULT_METRICS)


def leaderboard_of(runs):
    return leaderboard(runs, metrics=metrics(), operator_arity=ARITY)


def _order_pairs_of(sentence):
    """{metric: [pairs]} from 103c0f90b's sentence "Depends on weighting (...): a and b on M; c and d on M."."""
    out = {}
    for item in sentence.split(": ", 1)[1].rstrip(".").split("; "):
        pair, metric = item.split(" on ", 1)
        out.setdefault(metric, []).append(pair)
    return out


def test_the_opt_in_rows_are_103c0f90b_s_sensitivity_rows():
    """The averages, intervals and order pairs of --weighting-sensitivity are the rows srbf analyze showed by default
    at 103c0f90b, to the character; the square-root row and the significance column are added."""
    from srbf.analysis import weighting_sensitivity_lines
    want = json.load(open(FIXTURE))["lines"]
    runs = sensitivity_runs()
    lines = weighting_sensitivity_lines(runs, leaderboard_of(runs), metrics(), operator_arity=ARITY)
    old_rows = [x for x in want if x.startswith("| ") and ("each benchmark equal" in x or "each problem equal" in x)]
    new_rows = [x for x in lines if x.startswith("| ") and ("each benchmark equal" in x or "each problem equal" in x)]
    assert len(old_rows) == 6 and new_rows == old_rows
    assert [x for x in want if x.startswith("| Model")] == [x for x in lines if x.startswith("| Model |")]
    order = _order_pairs_of(next(x for x in want if x.startswith("Depends on weighting")))
    table = {}
    for x in lines:
        cells = [c.strip() for c in x.strip("|").split("|")]
        if len(cells) == 3 and cells[0] in {m.label for m in metrics()}:
            table[cells[0]] = cells
    assert set(table) == {m.label for m in metrics()}
    for label, cells in table.items():
        assert (cells[1].split("; ") if cells[1] != "none" else []) == order.get(label, [])


def test_the_opt_in_adds_the_main_rows_and_the_significance_column():
    from srbf.analysis import DESIGN_LABEL, weighting_sensitivity_lines
    runs = sensitivity_runs()
    lb = leaderboard_of(runs)
    lines = weighting_sensitivity_lines(runs, lb, metrics(), operator_arity=ARITY)
    assert lines[0] == "## Weighting sensitivity (separate analysis)"
    main = [x for x in lines if DESIGN_LABEL in x]
    label = metrics()[0].label
    for model, row in zip(lb["model"], main):
        r = lb[lb["model"] == model].iloc[0]
        assert row.startswith(f"| {model} | {DESIGN_LABEL} | {r[label]:.3f} [{r[label + ' lo']:.3f}, {r[label + ' hi']:.3f}]")
    assert "| Metric | Order differs between the weightings | Significance flips between the weightings |" in lines
    assert any("7.6 %" in x and "nominal 5 %" in x for x in lines)


def test_significance_is_a_paired_test_at_each_weighting():
    """A pair's verdict at each q is the interval of the per-problem differences, averaged with that q's weights."""
    from srbf.aggregate import average, problem_value
    from srbf.analysis import _paired_significant
    runs = sensitivity_runs()
    m = metrics()[0]
    for q in (0.0, 0.5, 1.0):
        got = _paired_significant(runs, "wide", "narrow", m, q, engine=None, operator_arity=ARITY)
        diffs = {}
        for bench in SIZES:
            a = [r for r in runs if r.model == "wide" and r.benchmark == bench][0]
            b = [r for r in runs if r.model == "narrow" and r.benchmark == bench][0]
            from srbf.analysis import _keyed_problems, _score
            pa, _ = _keyed_problems([_score(a, engine=None, operator_arity=ARITY)], m.key)
            pb, _ = _keyed_problems([_score(b, engine=None, operator_arity=ARITY)], m.key)
            diffs[bench] = [[problem_value(pa[k], "rate") - problem_value(pb[k], "rate")] for k in pa]
        want = average(diffs, "mean", q=q)
        assert got == bool(want.lo > 0 or want.hi < 0)


def test_the_main_report_shows_no_weighting_sensitivity(tmp_path):
    from srbf.analysis import build_report
    runs = sensitivity_runs()
    plain = open(build_report(runs, str(tmp_path / "plain"), operator_arity=ARITY)).read()
    for word in ("each benchmark equal", "each problem equal", "Weighting sensitivity", "depends on weighting", "Depends on weighting"):
        assert word not in plain
    opted = open(build_report(runs, str(tmp_path / "opted"), operator_arity=ARITY, weighting_sensitivity=True)).read()
    assert "## Weighting sensitivity (separate analysis)" in opted and opted.startswith(plain.rstrip("\n").split("## Scaling")[0][:200])
