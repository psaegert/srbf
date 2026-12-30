"""Paired-comparison layer: report shape, verdicts, contract violations, and the core property —
pairing must beat naive difference-of-marginals when difficulty is shared."""
import numpy as np
import pytest

from srbf.metrics.bootstrap import bootstrapped_metric_ci
from srbf.reporting import PairingContractError, _sign_flip_p, paired_report


def _snapshot_from(values_by_eq: dict[str, list[float]]) -> dict:
    """Build a dict-of-lists snapshot (one row per draw) from {eq_id: draw values (None = failed)}."""
    eq_ids: list[str] = []
    metric: list[float | None] = []
    for eq, draws in values_by_eq.items():
        for value in draws:
            eq_ids.append(eq)
            metric.append(value)
    return {"benchmark_eq_id": eq_ids, "m": metric, "placeholder": [False] * len(eq_ids)}


def _shifted_snapshots(rng, n_expr=60, k=8, shift=0.1, difficulty_sd=1.0, noise_sd=0.1):
    """Two snapshots sharing per-expression difficulty; B is `shift` worse than A everywhere."""
    a, b = {}, {}
    for i in range(n_expr):
        difficulty = rng.normal(0.0, difficulty_sd)
        a[f"E{i}"] = list(difficulty + rng.normal(0, noise_sd, size=k))
        b[f"E{i}"] = list(difficulty - shift + rng.normal(0, noise_sd, size=k))
    return _snapshot_from(a), _snapshot_from(b)


def test_paired_report_detects_a_shift_shared_difficulty_cancels():
    rng = np.random.default_rng(0)
    snap_a, snap_b = _shifted_snapshots(rng, shift=0.1)
    report = paired_report(snap_a, snap_b, "m", allow_unverified=True)
    assert report["n_pairs"] == 60 and report["n_only_a"] == report["n_only_b"] == 0
    # the shift is recovered and the CI excludes zero despite difficulty_sd >> shift
    assert report["ci_lower"] > 0
    assert report["delta_mean"] == pytest.approx(0.1, abs=0.05)
    assert report["prob_superiority"] > 0.8
    assert report["win_rate"]["a_better"] > report["win_rate"]["b_better"]
    assert report["wilcoxon"]["p"] < 0.01


def test_paired_ci_narrower_than_difference_of_marginals():
    # THE property that justifies WP1: shared difficulty inflates marginal CIs but cancels in
    # the paired delta. The advantage must vanish when difficulty is not shared.
    rng = np.random.default_rng(1)
    snap_a, snap_b = _shifted_snapshots(rng, n_expr=80, shift=0.05, difficulty_sd=1.0, noise_sd=0.1)
    report = paired_report(snap_a, snap_b, "m", allow_unverified=True, rng=2)

    from srbf.reporting import draw_distribution
    per_expr_a = np.array(list(draw_distribution(snap_a, "m").values()))
    per_expr_b = np.array(list(draw_distribution(snap_b, "m").values()))
    _, a_lo, a_hi = bootstrapped_metric_ci(per_expr_a, np.nanmean, n=4000, rng=3)
    _, b_lo, b_hi = bootstrapped_metric_ci(per_expr_b, np.nanmean, n=4000, rng=4)
    naive_width = (a_hi - a_lo) + (b_hi - b_lo)  # width of the (forbidden) subtracted interval

    paired_width = report["ci_upper"] - report["ci_lower"]
    assert paired_width < 0.5 * naive_width  # pairing must be dramatically tighter here

    # Control: independent difficulties -> pairing gains ~nothing (widths comparable).
    snap_c = _snapshot_from({f"E{i}": list(np.random.default_rng(100 + i).normal(0, 1.0, 8))
                             for i in range(80)})
    snap_d = _snapshot_from({f"E{i}": list(np.random.default_rng(500 + i).normal(0, 1.0, 8))
                             for i in range(80)})
    report_indep = paired_report(snap_c, snap_d, "m", allow_unverified=True, rng=5)
    per_c = np.array(list(draw_distribution(snap_c, "m").values()))
    per_d = np.array(list(draw_distribution(snap_d, "m").values()))
    _, c_lo, c_hi = bootstrapped_metric_ci(per_c, np.nanmean, n=4000, rng=6)
    _, d_lo, d_hi = bootstrapped_metric_ci(per_d, np.nanmean, n=4000, rng=7)
    naive_indep = (c_hi - c_lo) + (d_hi - d_lo)
    paired_indep = report_indep["ci_upper"] - report_indep["ci_lower"]
    assert paired_indep > 0.5 * naive_indep  # no shared difficulty -> no dramatic gain


def test_verdicts_four_states_and_attainability():
    rng = np.random.default_rng(2)
    snap_a, snap_b = _shifted_snapshots(rng, shift=0.2, noise_sd=0.05)
    better = paired_report(snap_a, snap_b, "m", allow_unverified=True, margin=0.05)
    assert better["verdict"] == "better"
    worse = paired_report(snap_b, snap_a, "m", allow_unverified=True, margin=0.05)
    assert worse["verdict"] == "worse"

    snap_e, snap_f = _shifted_snapshots(rng, shift=0.0, noise_sd=0.05)
    equivalent = paired_report(snap_e, snap_f, "m", allow_unverified=True, margin=0.05)
    assert equivalent["verdict"] == "equivalent"
    assert equivalent["equivalence_attainable"] is True

    # Tiny margin makes 'equivalent' unattainable: the verdict must be 'undecided' and the
    # attainability diagnostic must say so (resolution-limited, not evidence of parity).
    undecided = paired_report(snap_e, snap_f, "m", allow_unverified=True, margin=1e-6)
    assert undecided["verdict"] == "undecided"
    assert undecided["equivalence_attainable"] is False

    # Lower-is-better metrics flip the labels, not the sign convention.
    flipped = paired_report(snap_a, snap_b, "m", allow_unverified=True, margin=0.05,
                            higher_is_better=False)
    assert flipped["verdict"] == "worse"


def test_rate_metric_zeros_are_counted_not_dropped():
    # 30 concordant expressions (delta 0) + 8 where A wins: pratt keeps the zeros visible.
    values_a = {f"C{i}": [1.0, 1.0] for i in range(30)} | {f"W{i}": [1.0, 1.0] for i in range(8)}
    values_b = {f"C{i}": [1.0, 1.0] for i in range(30)} | {f"W{i}": [0.0, 0.0] for i in range(8)}
    report = paired_report(_snapshot_from(values_a), _snapshot_from(values_b), "m",
                           allow_unverified=True)
    assert report["wilcoxon"]["n_zero"] == 30
    assert report["wilcoxon"]["n_nonzero"] == 8
    assert report["win_rate"] == {"a_better": 8, "b_better": 0, "tied": 30}
    assert report["prob_superiority"] == pytest.approx((8 + 15) / 38)


def test_diagnostic_missing_data_is_disclosed_and_total_mode_raises():
    values_a = {"E1": [0.5, 0.6], "E2": [0.1], "ONLY_A": [0.3]}
    values_b = {"E1": [0.4, 0.4], "E2": [0.2]}
    snap_a, snap_b = _snapshot_from(values_a), _snapshot_from(values_b)
    report = paired_report(snap_a, snap_b, "m", allow_unverified=True)
    assert report["n_pairs"] == 2 and report["n_only_a"] == 1 and report["only_a"] == ["ONLY_A"]
    with pytest.raises(PairingContractError, match="total"):
        paired_report(snap_a, snap_b, "m", allow_unverified=True, expect_total=True)


def test_contract_requires_provenance_unless_waived():
    snap_a, snap_b = _shifted_snapshots(np.random.default_rng(3))
    with pytest.raises(PairingContractError, match="allow_unverified"):
        paired_report(snap_a, snap_b, "m")

    # matching benchmark provenance verifies; mismatched raises
    meta = {"inputs": {"benchmark_file": {"sha256": "abc"}, "model_weights": {"sha256": "X"}}}
    snap_a["__meta__"], snap_b["__meta__"] = meta, {"inputs": {"benchmark_file": {"sha256": "abc"},
                                                               "model_weights": {"sha256": "Y"}}}
    verified = paired_report(snap_a, snap_b, "m")
    assert verified["pairing"]["verified"] is True

    snap_b["__meta__"] = {"inputs": {"benchmark_file": {"sha256": "DIFFERENT"}}}
    with pytest.raises(PairingContractError, match="not the same benchmark"):
        paired_report(snap_a, snap_b, "m")


def test_mde_and_variance_decomposition_present():
    rng = np.random.default_rng(4)
    snap_a, snap_b = _shifted_snapshots(rng, n_expr=100, k=10, shift=0.0,
                                        difficulty_sd=0.5, noise_sd=0.3)
    report = paired_report(snap_a, snap_b, "m", allow_unverified=True)
    # MDE ~ 2.8 * sd(delta)/sqrt(n); sd(delta) ~ noise_sd * sqrt(2/k)
    expected_sd = 0.3 * np.sqrt(2 / 10)
    assert report["mde_80"] == pytest.approx(2.8016 * expected_sd / np.sqrt(100), rel=0.3)
    vd = report["variance_decomposition"]
    # no real shift + shared difficulty cancelled -> delta variance is ~all draw noise
    assert vd["draw_noise_share"] == pytest.approx(1.0, rel=0.35)


# --- Section C: paired_delta_curve (x_policy machinery) ---

def _rung_snapshot(values_by_eq: dict[str, list[float]], fit_time: float) -> dict:
    snap = _snapshot_from(values_by_eq)
    snap.update(fit_time=[fit_time] * len(snap["m"]), prediction_success=[True] * len(snap["m"]))
    return snap


def _linear_series(eqs, rung_xs: dict[int, float], slope: float, offset: float) -> dict[int, dict]:
    """Per-expression metric value = offset + eq_index + slope * log10(x): exactly linear in
    log-time, so interpolation must be EXACT at any midpoint."""
    series = {}
    for rung, x in rung_xs.items():
        series[rung] = _rung_snapshot(
            {eq: [offset + i + slope * np.log10(x)] * 2 for i, eq in enumerate(eqs)}, fit_time=x)
    return series


def test_delta_curve_rung_policy_matches_shared_rungs():
    from srbf.reporting import paired_delta_curve
    eqs = [f"E{i}" for i in range(20)]
    a = _linear_series(eqs, {64: 1.0, 1024: 10.0}, slope=0.0, offset=0.5)
    b = _linear_series(eqs, {64: 2.0, 1024: 20.0, 4096: 50.0}, slope=0.0, offset=0.3)
    curve = paired_delta_curve(a, b, "m", x_policy="rung", allow_unverified=True)
    assert [p["rung_a"] for p in curve["points"]] == [64, 1024]
    for p in curve["points"]:
        assert p["delta"] == pytest.approx(0.2, abs=1e-9)
        assert p["measured_a"] and p["measured_b"]
        assert p["n_pairs"] == 20


def test_delta_curve_time_policy_interpolates_exactly_in_log_time():
    from srbf.reporting import paired_delta_curve
    eqs = [f"E{i}" for i in range(15)]
    # A measured at x = 1 and 100; B at x = 10 (the log-midpoint) plus endpoints.
    a = _linear_series(eqs, {1: 1.0, 100: 100.0}, slope=0.4, offset=1.0)
    b = _linear_series(eqs, {1: 1.0, 10: 10.0, 100: 100.0}, slope=0.4, offset=0.0)
    curve = paired_delta_curve(a, b, "m", x_policy="time", allow_unverified=True)
    # grid = union {1, 10, 100}; at t=10 A is interpolated between 1 and 100 — since the metric
    # is exactly linear in log10(t), the interpolated delta must equal the true offset 1.0.
    by_x = {p["x"]: p for p in curve["points"]}
    assert set(by_x) == {1.0, 10.0, 100.0}
    for t, p in by_x.items():
        assert p["delta"] == pytest.approx(1.0, abs=1e-9), f"at t={t}"
    assert by_x[10.0]["measured_a"] is False and by_x[10.0]["measured_b"] is True
    assert isinstance(by_x[10.0]["x_a"], tuple)  # bracketing positions recorded
    assert curve["out_of_range"] == {"a": [], "b": []}


def test_delta_curve_out_of_range_is_loud_not_silent():
    from srbf.reporting import paired_delta_curve
    eqs = [f"E{i}" for i in range(10)]
    a = _linear_series(eqs, {64: 1.0, 1024: 10.0}, slope=0.0, offset=0.0)
    b = _linear_series(eqs, {64: 5.0, 1024: 50.0, 4096: 500.0}, slope=0.0, offset=0.0)
    curve = paired_delta_curve(a, b, "m", x_policy="time", allow_unverified=True)
    # overlap window is [5, 10]: b's x=50 and x=500 and a's x=1 fall outside and MUST be reported
    assert pytest.approx(1.0) in curve["out_of_range"]["a"] or pytest.approx(1.0) in curve["out_of_range"]["b"]
    assert pytest.approx(50.0) in curve["out_of_range"]["a"]   # beyond a's measured span
    assert pytest.approx(500.0) in curve["out_of_range"]["a"]
    assert [p["x"] for p in curve["points"]] == pytest.approx([5.0, 10.0])


def test_delta_curve_composition_drift_guard():
    from srbf.reporting import paired_delta_curve
    eqs = [f"E{i}" for i in range(10)]
    a = _linear_series(eqs, {1: 1.0, 100: 100.0}, slope=0.0, offset=1.0)
    # E0 has NO value at b's x=100 rung -> at interpolated t=10 (bracket 1..100) E0 must drop,
    # so n_pairs at t=10 is 9 while at t=1 it is 10.
    b_low = {eq: [0.0, 0.0] for eq in eqs}
    b_high = {eq: [0.0, 0.0] for eq in eqs if eq != "E0"}
    b = {1: _rung_snapshot(b_low, 1.0), 100: _rung_snapshot(b_high, 100.0),
         10: _rung_snapshot(b_low, 10.0)}
    curve = paired_delta_curve(a, b, "m", x_policy="time", allow_unverified=True)
    by_x = {p["x"]: p for p in curve["points"]}
    assert by_x[1.0]["n_pairs"] == 10
    assert by_x[10.0]["n_pairs"] == 10   # measured for B at t=10 (E0 valid there)
    assert by_x[100.0]["n_pairs"] == 9   # E0 missing at B's 100-rung
    assert curve["n_pairs_range"] == (9, 10)


# --- A fast-follows: worst-rank, hierarchical bootstrap, display rounding ---

def test_worst_rank_imputes_one_sided_failures_as_sentinels():
    from srbf.reporting import paired_report
    # 20 finite pairs (A slightly better) + 4 expressions where only A produced values
    values_a = {f"E{i}": [0.5, 0.6] for i in range(20)} | {f"F{i}": [0.9] for i in range(4)}
    values_b = {f"E{i}": [0.4, 0.5] for i in range(20)}
    report = paired_report(_snapshot_from(values_a), _snapshot_from(values_b), "m",
                           allow_unverified=True, worst_rank=True)
    block = report["worst_rank"]
    assert block["n_union"] == 24 and block["n_imputed_a"] == 4 and not block["degenerate"]
    assert block["win_rate"] == {"a_better": 24, "b_better": 0, "tied": 0}
    assert block["prob_superiority"] == 1.0
    # median over 20 finite +0.1 deltas and 4 +inf sentinels is finite
    assert block["median_delta"] == pytest.approx(0.1, abs=1e-9)
    assert block["wilcoxon"]["p"] < 0.01
    # and the mean path is untouched by imputation (still both-succeed only)
    assert report["n_pairs"] == 20


def test_worst_rank_degenerate_when_half_imputed():
    from srbf.reporting import paired_report
    values_a = {f"E{i}": [0.5] for i in range(4)} | {f"F{i}": [0.9] for i in range(6)}
    values_b = {f"E{i}": [0.4] for i in range(4)}
    report = paired_report(_snapshot_from(values_a), _snapshot_from(values_b), "m",
                           allow_unverified=True, worst_rank=True)
    block = report["worst_rank"]
    assert block["degenerate"] is True and block["median_delta"] is None
    assert "success-rate" in block["note"]


def test_worst_rank_flips_sentinels_for_lower_is_better():
    from srbf.reporting import paired_report
    # A produced values where B failed -> A better; for a lower-is-better metric the reported
    # median delta must favor A with NEGATIVE sign (A - B < 0 = A better).
    values_a = {f"E{i}": [0.5] for i in range(10)} | {f"F{i}": [0.9] for i in range(3)}
    values_b = {f"E{i}": [0.8] for i in range(10)}
    report = paired_report(_snapshot_from(values_a), _snapshot_from(values_b), "m",
                           allow_unverified=True, worst_rank=True, higher_is_better=False)
    block = report["worst_rank"]
    assert block["win_rate"]["a_better"] == 13
    assert block["median_delta"] == pytest.approx(-0.3, abs=1e-9)


def test_hierarchical_widens_rank_cis_under_draw_noise():
    from srbf.reporting import paired_report
    rng = np.random.default_rng(7)
    snap_a, snap_b = _shifted_snapshots(rng, n_expr=40, k=4, shift=0.0,
                                        difficulty_sd=0.05, noise_sd=0.6)
    flat = paired_report(snap_a, snap_b, "m", allow_unverified=True, rng=1)
    hier = paired_report(snap_a, snap_b, "m", allow_unverified=True, rng=1, hierarchical=True)
    width_flat = flat["median_ci_upper"] - flat["median_ci_lower"]
    width_hier = hier["median_ci_upper"] - hier["median_ci_lower"]
    assert hier["rank_ci_method"] == "hierarchical"
    assert width_hier >= width_flat * 0.95  # never meaningfully narrower
    # P(sup) CI present in both
    assert len(flat["prob_superiority_ci"]) == 2
    lo, hi = hier["prob_superiority_ci"]
    assert 0.0 <= lo <= hi <= 1.0


def test_significant_round_matches_ci_width():
    from srbf.reporting import rounded_triple, significant_round
    # width ~0.143 -> two significant digits of the width = 2 decimals
    assert rounded_triple(0.064312, -0.00701, 0.135702) == (0.06, -0.01, 0.14)
    # width ~0.0143 -> 3 decimals
    assert rounded_triple(0.064312, 0.057, 0.0713) == (0.064, 0.057, 0.071)
    assert significant_round(0.123456, 0.5) == 0.12
    assert significant_round(42.1234, 12.0) == 42.0
    assert significant_round(float("nan"), 0.1) != significant_round(0.0, 0.1)  # nan passes through
    assert significant_round(1.234567, 0.0) == 1.234567  # zero width: no information, no rounding


def _hits(n_a_only, n_b_only, n_tied):
    """Two snapshots with one hit or miss per expression: A alone solves ``n_a_only``, B alone ``n_b_only``."""
    a = [1.0] * n_a_only + [0.0] * n_b_only + [1.0] * n_tied
    b = [0.0] * n_a_only + [1.0] * n_b_only + [1.0] * n_tied
    return tuple(_snapshot_from({f"E{i}": [value] for i, value in enumerate(side)}) for side in (a, b))


@pytest.mark.parametrize("counts", [(0, 0, 12), (1, 1, 28), (5, 5, 110), (7, 4, 1), (5, 0, 0), (8, 0, 3), (1, 0, 0)])
def test_p_value_of_hits_and_misses_is_mcnemars_and_never_above_one(counts):
    # Tied expressions once counted on both sides of the p-value: identical columns gave p = 2.
    from srbf.metrics import mcnemar_exact
    from srbf.reporting import paired_report_at_time
    snap_a, snap_b = _hits(*counts)
    exact = mcnemar_exact(snap_a["m"], snap_b["m"]).p_value
    report = paired_report(snap_a, snap_b, "m", allow_unverified=True, n=20_000)
    assert report["p_value"] == pytest.approx(exact, abs=1e-12)
    series_a, series_b = ({1: dict(snap, fit_time=[5.0] * len(snap["m"]), prediction_success=[True] * len(snap["m"]))}
                          for snap in (snap_a, snap_b))
    at_t = paired_report_at_time(series_a, series_b, "m", 5.0, allow_unverified=True, n=20_000)
    assert at_t["p_value"] == pytest.approx(exact, abs=1e-12)


def test_p_value_with_more_sign_patterns_than_draws_estimates_the_exact_one():
    from srbf.metrics import mcnemar_exact
    snap_a, snap_b = _hits(26, 14, 20)   # 2 ** 40 patterns: 10,000 are drawn
    p = paired_report(snap_a, snap_b, "m", allow_unverified=True)["p_value"]
    assert p == pytest.approx(mcnemar_exact(snap_a["m"], snap_b["m"]).p_value, abs=0.01)   # 0.081, 3.7 standard errors


def test_the_sign_patterns_drawn_in_blocks_are_the_ones_drawn_at_once():
    deltas = np.random.default_rng(3).normal(0.02, 1.0, 301)
    flips = np.random.default_rng(7).integers(0, 2, size=(2500, 301), dtype=np.int8)
    as_far = np.sum(np.abs(deltas.sum() - 2.0 * (flips @ deltas)) >= abs(deltas.sum()))
    assert _sign_flip_p(deltas, n=2500, rng=np.random.default_rng(7)) == (as_far + 1) / 2501


@pytest.mark.parametrize("n_expr", [5, 8, 12])
def test_p_value_keeps_its_level_on_few_expressions(n_expr):
    # Two equally good methods: at most 5 % of the reports may have p < 0.05. The bootstrap p had 16, 11 and 9 % here.
    rng = np.random.default_rng(n_expr)
    found = 0
    for _ in range(1000):
        snap_a, snap_b = (_snapshot_from({f"E{i}": [v] for i, v in enumerate(rng.normal(size=n_expr))}) for _ in "ab")
        found += paired_report(snap_a, snap_b, "m", allow_unverified=True, n=4096, rng=rng)["p_value"] < 0.05
    assert found / 1000 < 0.065   # 0.05 plus two standard errors


def test_p_value_is_undefined_when_a_difference_is_infinite():
    # a non-finite prediction has log10 FVU +inf: the mean difference is infinite whatever the other expressions say
    snap_a = _snapshot_from({"E0": [np.inf], "E1": [-3.0], "E2": [-4.0]})
    snap_b = _snapshot_from({"E0": [-2.0], "E1": [-2.0], "E2": [-2.0]})
    assert np.isnan(paired_report(snap_a, snap_b, "m", allow_unverified=True)["p_value"])


def test_p_value_matches_ci_semantics():
    from srbf.reporting import paired_report
    rng = np.random.default_rng(9)
    shifted_a, shifted_b = _shifted_snapshots(rng, shift=0.15, noise_sd=0.05)
    strong = paired_report(shifted_a, shifted_b, "m", allow_unverified=True, rng=1)
    assert strong["p_value"] <= 2e-4  # at least 1/(n+1), n the sign patterns drawn
    null_a, null_b = _shifted_snapshots(rng, shift=0.0, noise_sd=0.3)
    null = paired_report(null_a, null_b, "m", allow_unverified=True, rng=2)
    assert null["p_value"] > 0.05
    # on a clear difference over many expressions the interval and the test agree
    assert (strong["ci_lower"] > 0) == (strong["p_value"] < 0.05)


def test_ci_empirical_coverage_discrete_and_heavy_tailed():
    # Percentile-CI coverage check on the two regimes the referees flagged: discrete
    # rate-metric deltas (0/1 draws, large atom at 0) and heavy-tailed diagnostic deltas.
    # Loose binomial tolerance: nominal 95%, accept >= 85% over 40 replications each.
    from srbf.reporting import paired_report

    def coverage(make_pair, true_delta, reps=40):
        hits = 0
        for seed in range(reps):
            snap_a, snap_b = make_pair(np.random.default_rng(1000 + seed))
            r = paired_report(snap_a, snap_b, "m", allow_unverified=True, n=1000, rng=seed)
            hits += r["ci_lower"] <= true_delta <= r["ci_upper"]
        return hits / reps

    def rate_pair(rng, p_a=0.45, p_b=0.35, n_expr=60, k=6):
        a = {f"E{i}": list((rng.random(k) < p_a).astype(float)) for i in range(n_expr)}
        b = {f"E{i}": list((rng.random(k) < p_b).astype(float)) for i in range(n_expr)}
        return _snapshot_from(a), _snapshot_from(b)

    def heavy_pair(rng, shift=0.3, n_expr=60, k=6):
        a = {f"E{i}": list(rng.standard_t(3, size=k) + shift) for i in range(n_expr)}
        b = {f"E{i}": list(rng.standard_t(3, size=k)) for i in range(n_expr)}
        return _snapshot_from(a), _snapshot_from(b)

    assert coverage(rate_pair, 0.10) >= 0.85
    assert coverage(heavy_pair, 0.30) >= 0.85


# --- exact-t reports: paired_report_at_time / series_report_at_time (budget semantics) ---

def test_at_time_interpolates_exactly_in_log_time():
    from srbf.reporting import paired_report_at_time
    eqs = [f"E{i}" for i in range(15)]
    a = _linear_series(eqs, {1: 1.0, 100: 100.0}, slope=0.4, offset=1.0)
    b = _linear_series(eqs, {1: 1.0, 10: 10.0, 100: 100.0}, slope=0.4, offset=0.0)
    report = paired_report_at_time(a, b, "m", 10.0, allow_unverified=True)
    # metric exactly linear in log10(t): the interpolated delta must equal the true offset
    assert report["delta_mean"] == pytest.approx(1.0, abs=1e-9)
    assert report["side_a"]["status"] == "interpolated"
    assert report["side_b"]["status"] == "measured"
    assert (report["side_a"]["rung_lo"], report["side_a"]["rung_hi"]) == (1, 100)
    assert report["side_a"]["x_effective"] == 10.0
    assert report["n_pairs"] == 15


def test_a_rung_sits_at_the_geometric_mean_time_of_its_answered_problems():
    """As a budget is timed everywhere in srbf: the failed problems' times do not count, and a rung whose problems all
    failed has no time."""
    from srbf.reporting import series_report_at_time, series_x_positions
    rung = {"benchmark_eq_id": list("abcde"), "m": [1.0, 2.0, None, None, None], "fit_time": [1.0, 4.0, 100.0, 100.0, None],
            "prediction_success": [True, True, False, False, False]}
    lost = dict(rung, prediction_success=[False] * 5)
    placeholder = dict(rung, placeholder=[False, True, False, False, False])
    assert series_x_positions({1: rung, 2: lost, 3: placeholder}) == {1: pytest.approx(2.0), 3: pytest.approx(1.0)}
    assert series_report_at_time({1: rung}, "m", 2.0)["status"] == "measured"


def test_at_time_measured_rung_matches_paired_report():
    from srbf.reporting import paired_report_at_time
    rng = np.random.default_rng(7)
    snap_a, snap_b = _shifted_snapshots(rng, n_expr=40, shift=0.1)
    a = {64: dict(snap_a, fit_time=[5.0] * len(snap_a["m"]), prediction_success=[True] * len(snap_a["m"]))}
    b = {64: dict(snap_b, fit_time=[5.0] * len(snap_b["m"]), prediction_success=[True] * len(snap_b["m"]))}
    at_t = paired_report_at_time(a, b, "m", 5.0, allow_unverified=True, rng=0)
    plain = paired_report(a[64], b[64], "m", allow_unverified=True, rng=0)
    assert at_t["side_a"]["status"] == "measured"
    # same per-expression deltas, same seeded stream -> identical core statistics
    assert at_t["delta_mean"] == pytest.approx(plain["delta_mean"], abs=1e-12)
    assert at_t["ci_lower"] == pytest.approx(plain["ci_lower"], abs=1e-12)
    assert at_t["p_value"] == pytest.approx(plain["p_value"], abs=1e-12)
    assert at_t["prob_superiority"] == pytest.approx(plain["prob_superiority"], abs=1e-12)


def test_at_time_below_ladder_is_none_and_plateau_carries_forward():
    from srbf.reporting import paired_report_at_time
    eqs = [f"E{i}" for i in range(12)]
    a = _linear_series(eqs, {1: 1.0, 100: 100.0}, slope=0.0, offset=1.0)
    b = _linear_series(eqs, {1: 0.5, 4: 20.0}, slope=0.0, offset=0.0)  # ladder ends at 20 s
    assert paired_report_at_time(a, b, "m", 0.1, allow_unverified=True) is None
    report = paired_report_at_time(a, b, "m", 100.0, allow_unverified=True)
    assert report["side_b"]["status"] == "plateau"
    assert report["side_b"]["x_effective"] == pytest.approx(20.0)     # carried, never extrapolated
    assert report["side_a"]["status"] == "measured"
    assert report["delta_mean"] == pytest.approx(1.0, abs=1e-9)
    strict = paired_report_at_time(a, b, "m", 100.0, allow_unverified=True,
                                   ladder_policy="strict")
    assert strict is None


def test_at_time_ladder_guard_downgrades_overturnable_verdicts():
    from srbf.reporting import paired_report_at_time
    eqs = [f"E{i}" for i in range(30)]
    strong = _linear_series(eqs, {1: 1.0, 100: 100.0}, slope=0.0, offset=1.0)
    weak_short = _linear_series(eqs, {1: 0.5, 4: 20.0}, slope=0.0, offset=0.0)
    # plateau side LOSES -> its true value at t could be higher -> downgraded, note attached
    report = paired_report_at_time(strong, weak_short, "m", 100.0,
                                   margin=0.05, allow_unverified=True)
    assert report["verdict"] == "undecided" and report["verdict_note"] == "ladder-limited"
    # plateau side WINS -> more compute could only strengthen the verdict -> it stands
    strong_short = _linear_series(eqs, {1: 0.5, 4: 20.0}, slope=0.0, offset=2.0)
    report = paired_report_at_time(strong_short, strong, "m", 100.0,
                                   margin=0.05, allow_unverified=True)
    assert report["verdict"] == "better" and report["verdict_note"] is None
    # ... and with sides swapped the measured loser still reads 'worse' (only the plateau
    # side could improve, and it is already the winner)
    report = paired_report_at_time(strong, strong_short, "m", 100.0,
                                   margin=0.05, allow_unverified=True)
    assert report["verdict"] == "worse" and report["verdict_note"] is None
    # equivalent involving a plateau side is overturnable too
    tied_short = _linear_series(eqs, {1: 0.5, 4: 20.0}, slope=0.0, offset=1.0)
    report = paired_report_at_time(strong, tied_short, "m", 100.0,
                                   margin=0.5, allow_unverified=True)
    assert report["verdict"] == "undecided" and report["verdict_note"] == "ladder-limited"
    # no plateau side: the same comparison inside both ladders keeps its verdict
    report = paired_report_at_time(strong, weak_short, "m", 10.0,
                                   margin=0.05, allow_unverified=True)
    assert report["verdict"] == "better" and report["verdict_note"] is None


def test_at_time_composition_guard_drops_missing_bracket_expressions():
    from srbf.reporting import paired_report_at_time
    eqs = [f"E{i}" for i in range(10)]
    a = _linear_series(eqs, {1: 1.0, 100: 100.0}, slope=0.0, offset=1.0)
    b_low = {eq: [0.0, 0.0] for eq in eqs}
    b_high = {eq: [0.0, 0.0] for eq in eqs if eq != "E0"}   # E0 missing at the top rung
    b = {1: _rung_snapshot(b_low, 1.0), 100: _rung_snapshot(b_high, 100.0)}
    report = paired_report_at_time(a, b, "m", 10.0, allow_unverified=True)
    assert report["n_pairs"] == 9 and report["n_only_a"] == 1


def test_series_report_at_time_matches_marginal_interpolation():
    from srbf.reporting import series_report_at_time
    eqs = [f"E{i}" for i in range(20)]
    series = _linear_series(eqs, {1: 1.0, 100: 100.0}, slope=0.6, offset=0.0)
    report = series_report_at_time(series, "m", 10.0, n=4000)
    # exactly linear in log-time -> marginal mean at the log-midpoint is the midpoint mean
    true_mean = np.mean([i + 0.6 * 1.0 for i in range(20)])
    assert report["status"] == "interpolated"
    assert report["value"] == pytest.approx(true_mean, abs=0.05)
    assert report["n_groups"] == 20
    assert series_report_at_time(series, "m", 0.01) is None
    plateau = series_report_at_time(series, "m", 5000.0)
    assert plateau["status"] == "plateau" and plateau["x_effective"] == 100.0


# --- rank leagues: tie-corrected Friedman + Nemenyi CD (the CD-diagram statistics) ---------

def test_rank_league_hand_computed():
    from srbf.reporting import rank_league
    # 4 problems x 3 methods, no ties, A always best, C always worst
    vals = {
        "A": {f"P{i}": 3.0 for i in range(4)},
        "B": {f"P{i}": 2.0 for i in range(4)},
        "C": {f"P{i}": 1.0 for i in range(4)},
    }
    league = rank_league(vals, higher_is_better=True)
    assert league["mean_ranks"] == {"A": 1.0, "B": 2.0, "C": 3.0}
    # classic Friedman with perfect separation: chi2 = 12n/(k(k+1)) * sum (Rbar - (k+1)/2)^2 = n*(k-1) for k=3
    assert league["friedman_chi2"] == pytest.approx(8.0)
    assert league["tie_share"] == 0.0
    assert league["n_problems"] == 4


def test_rank_league_orientation_and_ties():
    from srbf.reporting import rank_league
    # lower-is-better metric; B and C tie on every problem -> averaged rank 2.5
    vals = {
        "A": {"P0": 0.1, "P1": 0.2},
        "B": {"P0": 1.0, "P1": 2.0},
        "C": {"P0": 1.0, "P1": 2.0},
    }
    league = rank_league(vals, higher_is_better=False)
    assert league["mean_ranks"]["A"] == 1.0
    assert league["mean_ranks"]["B"] == league["mean_ranks"]["C"] == 2.5
    assert league["tie_share"] > 0


def test_rank_league_worst_rank_vs_all_present():
    from srbf.reporting import rank_league
    vals = {
        "A": {"P0": 3.0, "P1": 3.0, "P2": 3.0},
        "B": {"P0": 2.0, "P1": 2.0},              # missing P2
        "C": {"P0": 1.0, "P1": 1.0, "P2": 1.0},
    }
    worst = rank_league(vals, higher_is_better=True, mode="worst-rank")
    assert worst["n_problems"] == 3 and worst["n_missing"]["B"] == 1
    # on P2, B ranks strictly worst (rank 3) despite C having the lowest observed value
    assert worst["mean_ranks"]["B"] == pytest.approx((2 + 2 + 3) / 3)
    cond = rank_league(vals, higher_is_better=True, mode="all-present")
    assert cond["n_problems"] == 2 and cond["mean_ranks"]["B"] == 2.0


def test_rank_league_cd_shrinks_with_n_and_cliques():
    from srbf.reporting import rank_league
    import numpy as np
    rng = np.random.default_rng(0)

    def league_of(n):
        vals = {m: {} for m in ("A", "B", "C", "D")}
        for i in range(n):
            base = rng.normal(0, 1)
            vals["A"][i] = base + 1.0 + rng.normal(0, .2)
            vals["B"][i] = base + 0.9 + rng.normal(0, .2)   # close to A
            vals["C"][i] = base + rng.normal(0, .2)
            vals["D"][i] = base - 0.1 + rng.normal(0, .2)   # close to C
        return rank_league(vals, higher_is_better=True)
    small, big = league_of(10), league_of(200)
    assert big["cd"] < small["cd"]                    # more problems -> finer resolution
    assert big["friedman_p"] < 0.001                  # omnibus clearly rejects
    named = big["cliques"]
    assert any(set(c) == {"A", "B"} for c in named)   # top pair indistinguishable
    assert any(set(c) == {"C", "D"} for c in named)   # bottom pair indistinguishable
    assert not any({"B", "C"} <= set(c) for c in named)  # the gap separates the pairs


def test_series_values_at_time_matches_interpolation():
    from srbf.reporting import series_values_at_time
    eqs = [f"E{i}" for i in range(6)]
    series = _linear_series(eqs, {1: 1.0, 100: 100.0}, slope=0.8, offset=0.0)
    out = series_values_at_time(series, "m", 10.0)
    assert out["status"] == "interpolated"
    for i, eq in enumerate(eqs):   # exactly linear in log10 t -> exact at the midpoint
        assert out["values"][eq] == pytest.approx(i + 0.8, abs=1e-9)
    assert series_values_at_time(series, "m", 0.01) is None
    plateau = series_values_at_time(series, "m", 1e5)
    assert plateau["status"] == "plateau" and plateau["x_effective"] == 100.0


# --- rungs without a place on the time axis ---

def _rung(value, seconds, *, failed=0, n=12):
    """One problem per expression, the first ``failed`` of them failed (a rate counts a failure as 0)."""
    missed = np.arange(n) < failed
    return {"benchmark_eq_id": [f"E{i:02d}" for i in range(n)], "m": np.where(missed, 0.0, value),
            "prediction_success": list(~missed), "fit_time": [seconds] * n}


def test_a_rung_where_every_problem_failed_is_named_in_every_report_at_equal_time():
    from srbf.reporting import paired_delta_curve, paired_report_at_time, rungs_without_time, series_report_at_time, series_values_at_time
    a, b = {1: _rung(.9, 1.0), 2: _rung(.9, 50.0, failed=12)}, {1: _rung(.5, 1.0), 2: _rung(.5, 50.0, failed=5)}
    lost = [{"rung": 2, "n_problems": 12, "n_failed": 12}]
    assert rungs_without_time(a) == lost and rungs_without_time(b) == []
    assert series_report_at_time(a, "m", 50.0)["without_time"] == series_values_at_time(a, "m", 50.0)["without_time"] == lost
    for policy in ("time", "rung"):
        assert paired_delta_curve(a, b, "m", x_policy=policy, allow_unverified=True)["without_time"] == {"a": lost, "b": []}
    report = paired_report_at_time(a, b, "m", 50.0, allow_unverified=True, margin=0.05, n=500)
    assert report["without_time"] == {"a": lost, "b": []} and report["side_a"]["status"] == "plateau"
    # a side without any answer has no point on the curve, and its rung is named
    curve = paired_delta_curve({2: a[2]}, b, "m", x_policy="time", allow_unverified=True)
    assert curve["points"] == [] and curve["without_time"]["a"] == lost and curve["out_of_range"]["a"] == [pytest.approx(1.0), pytest.approx(50.0)]


def test_a_rung_where_every_problem_failed_moves_no_verdict():
    from srbf.reporting import paired_report_at_time
    top, seen = {3: _rung(.9, 100.0, failed=12)}, set()

    def read(a, b, t):
        report = paired_report_at_time(a, b, "m", t, allow_unverified=True, margin=0.05, n=500)
        return [report[k] for k in ("verdict", "verdict_note", "delta_mean", "ci_lower", "ci_upper", "p_value")]

    for value_a, value_b in ((.9, .5), (.5, .9), (.7, .7)):
        short, long = {1: _rung(value_a, 1.0)}, {1: _rung(value_b, 1.0), 2: _rung(value_b, 50.0)}
        for a, b in ((short, long), (long, short)):
            for t in (1.0, 50.0, 60.0):       # at a measured rung of both, on one plateau, on two
                plain = read(a, b, t)
                assert plain == read({**a, **top}, b, t) == read(a, {**b, **top}, t) == read({**a, **top}, {**b, **top}, t)
                seen.add(tuple(plain[:2]))
    assert seen == {("better", None), ("worse", None), ("equivalent", None), ("undecided", "ladder-limited")}


def test_a_time_that_is_no_positive_number_does_not_count_and_is_no_error():
    from srbf.reporting import paired_report_at_time, rungs_without_time, series_x_positions
    a, b = {1: _rung(.9, 2.0), 2: _rung(.9, 8.0)}, {1: _rung(.5, 2.0)}
    a[1]["fit_time"][:3] = [0.0, float("nan"), -1.0]
    assert series_x_positions(a) == {1: pytest.approx(2.0), 2: pytest.approx(8.0)}
    assert paired_report_at_time(a, b, "m", 2.0, allow_unverified=True, n=500)["delta_mean"] == pytest.approx(.4)
    a[2]["fit_time"] = [0.0] * 12
    assert series_x_positions(a) == {1: pytest.approx(2.0)}
    assert rungs_without_time(a) == [{"rung": 2, "n_problems": 12, "n_failed": 0}]


def test_columns_that_record_no_failure_count_every_problem_as_answered():
    from srbf.reporting import paired_report_at_time, series_x_positions
    a, b = ({1: {k: v for k, v in _rung(value, 2.0).items() if k != "prediction_success"}} for value in (.9, .5))
    assert series_x_positions(a) == {1: pytest.approx(2.0)}
    assert paired_report_at_time(a, b, "m", 2.0, allow_unverified=True, n=500)["delta_mean"] == pytest.approx(.4)


# --- a side without any budget that has a time ---

def _statistics_are_empty(report):
    numbers = ("delta_mean", "ci_lower", "ci_upper", "p_value", "mde_80", "prob_superiority", "delta_median", "median_ci_lower", "median_ci_upper")
    return (report["n_pairs"], report["n_ranked"]) == (0, 0) and all(np.isnan(report[k]) for k in numbers) \
        and all(report[k] is None for k in ("win_rate", "prob_superiority_ci", "wilcoxon", "equivalence_attainable"))


@pytest.mark.parametrize("metric, higher", [("m", True), ("log10_fvu_val", False), ("r2_val", True)])
def test_a_side_without_a_timed_budget_is_not_comparable_at_equal_time(metric, higher):
    """The method failed every problem of both its budgets. Nothing says what it would do in 10 seconds, and nothing says it
    can't run in them."""
    from srbf.reporting import paired_report_at_time

    def rung(value, seconds, failed=0):
        made = _rung(value, seconds, failed=failed)
        return {**made, metric: np.where(~np.array(made["prediction_success"]), 0.0 if metric == "m" else np.nan, value)}

    lost, timed = {1: rung(.9, 5.0, failed=12), 2: rung(.9, 50.0, failed=12)}, {1: rung(.5, 5.0), 2: rung(.5, 50.0, failed=4)}
    for margin in (None, 0.05):
        def read(a, b, t=10.0, **kwargs):
            return paired_report_at_time(a, b, metric, t, higher_is_better=higher, margin=margin, allow_unverified=True, n=500, **kwargs)

        for a, b, sides in ((lost, timed, "a"), (timed, lost, "b"), (lost, lost, "ab")):
            report = read(a, b)
            assert (report["verdict"], report["verdict_note"]) == ("not-comparable", "no-timed-budget") and _statistics_are_empty(report)
            for side in "ab":
                at = report[f"side_{side}"]
                assert (at["status"] == "no-timed-budget") == (side in sides) == (len(report["without_time"][side]) == 2)
                if side in sides:
                    assert (at["n_problems"], at["n_failed"], at["x_effective"], at["rung_lo"]) == (24, 24, None, None)
                else:
                    assert (at["status"], at["rung_lo"], at["rung_hi"]) == ("interpolated", 1, 2)
                    assert report[f"n_only_{side}"] == (12 if metric == "m" else 8)      # a rate has a value for a failure
        # a method that can't run within the time gives no report, whatever the other one did
        assert read(lost, timed, t=1.0) is None and read(timed, lost, t=1.0) is None
        assert read(lost, timed, t=100.0, ladder_policy="strict") is None
        # data that do not separate two methods give 'undecided', and only with a margin
        report = read({1: rung(.5, 5.0)}, {1: rung(.5, 5.0)}, t=60.0)
        assert (report["verdict"], report["verdict_note"]) == ((None, None) if margin is None else ("undecided", "ladder-limited"))
        # a method that didn't run is an error
        for a, b, name in (({}, timed, "series_a"), (timed, {}, "series_b"), (lost, {}, "series_b")):
            with pytest.raises(ValueError, match=f"{name} holds no budget: nothing was run"):
                read(a, b)


def test_answers_without_a_recorded_time_are_not_counted_as_failures():
    from srbf.reporting import paired_report_at_time
    a, b = {1: _rung(.9, None, failed=3)}, {1: _rung(.5, 5.0)}
    report = paired_report_at_time(a, b, "m", 5.0, margin=0.05, allow_unverified=True, n=500)
    assert report["verdict"] == "not-comparable" and (report["side_a"]["n_problems"], report["side_a"]["n_failed"]) == (12, 3)


def test_the_values_of_a_series_without_a_timed_budget_are_empty_and_say_why():
    from srbf.reporting import paired_delta_curve, rank_league, series_report_at_time, series_values_at_time
    lost, timed = {1: _rung(.9, 5.0, failed=12)}, {1: _rung(.5, 5.0)}
    values, report = series_values_at_time(lost, "m", 10.0), series_report_at_time(lost, "m", 10.0, n=500)
    assert values["values"] == {} and np.isnan(report["value"]) and np.isnan(report["ci_lower"]) and report["n_groups"] == 0
    for out in (values, report):
        assert (out["status"], out["n_problems"], out["n_failed"]) == ("no-timed-budget", 12, 12)
        assert out["without_time"] == [{"rung": 1, "n_problems": 12, "n_failed": 12}]
    league = rank_league({"lost": values["values"], "timed": series_values_at_time(timed, "m", 10.0)["values"]})
    assert league["mean_ranks"] == {"lost": 2.0, "timed": 1.0} and league["n_missing"] == {"lost": 12, "timed": 0}
    curve = paired_delta_curve(lost, timed, "m", x_policy="time", allow_unverified=True, n=500)
    assert curve["points"] == [] and "verdict" not in curve and curve["without_time"]["a"] == report["without_time"]
    for read in (series_values_at_time, series_report_at_time):
        with pytest.raises(ValueError, match="holds no budget"):
            read({}, "m", 10.0)


def test_at_equal_time_an_expression_one_side_never_has_a_value_for_is_counted():
    from srbf.reporting import paired_report_at_time
    made = {seconds: _rung(-3.0, seconds, failed=4) for seconds in (1.0, 50.0)}
    for missing in (np.nan, None):
        a = {rung: {**made[s], "log10_fvu_val": [missing if i < 4 else -3.0 for i in range(12)]} for rung, s in ((1, 1.0), (2, 50.0))}
        b = {rung: {**_rung(0, s), "log10_fvu_val": [-2.0] * 12} for rung, s in ((1, 1.0), (2, 50.0))}
        report = paired_report_at_time(a, b, "log10_fvu_val", 10.0, higher_is_better=False, allow_unverified=True, n=500)
        assert (report["n_pairs"], report["n_only_a"], report["n_only_b"]) == (8, 0, 4) and report["only_b"] == ["E00", "E01", "E02", "E03"]
        assert report["delta_mean"] == pytest.approx(-1.0)
