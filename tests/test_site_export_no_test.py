"""A data catalog without a test split (owner 2026-10-17): its problems have no validation points, srbf's table leaves
their validation rates empty, and every summary of the exporter leaves them out of those rates -- never a miss (0),
never a hit (an empty value read as true)."""
import csv
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location("site_export_v2", os.path.join(HERE, "..", "scripts", "site_export_v2.py"))
sx = importlib.util.module_from_spec(SPEC)
sys.modules["site_export_v2"] = sx
SPEC.loader.exec_module(sx)
from srbf.table import COLUMNS  # noqa: E402


def _write(tmp_path, rows):
    path = tmp_path / "rows_full_test.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([r.get(c, "") for c in COLUMNS])
    return str(tmp_path)


def _row(model, catalog, row, draw, *, val, fit, n_val):
    return {"model": model, "draw": draw, "catalog": catalog, "rung": 8, "row": row, "success": 1,
            "numeric_recovery_val": val, "numeric_recovery_fit": fit, "symbolic_recovery": 0, "symbolic_recovery_mask_fittable": 0,
            "symbolic_recovery_mask_none": "" if val == "" else 0, "numeric_recovery_relative_val": val,
            "numeric_recovery_relative_fit": fit, "skeleton_match_raw": 0, "n_validation": n_val, "n_support": 512}


def test_rows_without_validation_points_are_left_out_of_the_validation_rates(tmp_path):
    rows = [_row("m", "with-test", 0, d, val=1, fit=1, n_val=512) for d in (1, 2)]
    rows += [_row("m", "with-test", 1, d, val=0, fit=1, n_val=512) for d in (1, 2)]
    rows += [_row("m", "no-test", i, d, val="", fit=f, n_val=0) for i, f in ((0, 1), (1, 0)) for d in (1, 2)]
    data = sx.load_rows(_write(tmp_path, rows))
    no_test = data["m"][("no-test", 8)]
    assert all(r["numeric_recovery_val"] is None and r["numeric_recovery_fit"] is not None for r in no_test.values())
    cell = sx.summarize_cell(no_test, expected=None)
    assert cell["m"].get("numeric_recovery_val") is None            # no problem with the rate: no reading at all
    assert cell["m"]["numeric_recovery_fit"][:2] == [2, 1.0]        # the fit split is summarized as always
    with_test = sx.summarize_cell(data["m"][("with-test", 8)], expected=None)
    assert with_test["m"]["numeric_recovery_val"][:2] == [2, 1.0]
    ids, shares = sx.rate_matrix(no_test, "numeric_recovery_val")
    assert np.isnan(shares).all()
    _, fit_shares = sx.rate_matrix(no_test, "numeric_recovery_fit")
    assert sorted(fit_shares.tolist()) == [0.0, 1.0]


def test_an_empty_rate_with_validation_points_is_still_a_miss(tmp_path):
    rows = [_row("m", "with-test", 0, 1, val="", fit=1, n_val=512)]
    data = sx.load_rows(_write(tmp_path, rows))
    (r,) = data["m"][("with-test", 8)].values()
    assert r["numeric_recovery_val"] == 0.0


def test_a_failed_run_takes_no_worst_value_where_its_problem_has_no_validation_points(tmp_path):
    """The distributions put a failed run at the worst value of an unbounded metric (log10 FVU, R^2), but only where the
    metric is defined for its problem: without validation points (or with a target without variance) no run has a
    validation FVU, failed or not, while the fitting split's worst value still applies."""
    failed = {**_row("m", "no-test", 0, 1, val="", fit=0, n_val=0), "success": 0}
    failed_with_test = {**_row("m", "with-test", 0, 1, val=0, fit=0, n_val=512), "success": 0}
    constant = {**_row("m", "flat", 0, 1, val="", fit=0, n_val=512), "success": 0, "constant_target_val": 1}
    data = sx.load_rows(_write(tmp_path, [failed, failed_with_test, constant]))
    (no_test,) = data["m"][("no-test", 8)].values()
    (with_test,) = data["m"][("with-test", 8)].values()
    (flat,) = data["m"][("flat", 8)].values()
    for run in (no_test, flat):
        assert sx.pp_run_value(run, "log10_fvu_val") is None and sx.pp_run_value(run, "r2_val") is None
        assert sx.pp_run_value(run, "log10_fvu_fit") == float("inf")         # the fitting split has points
    assert sx.pp_run_value(with_test, "log10_fvu_val") == float("inf")
    lo, hi, _ = sx.HIST_SPECS["log10_fvu_val"]
    assert sx.hist_of({0: [no_test]}, "log10_fvu_val", lo, hi) is None       # no value, not the top bin
    assert sx.hist_of({0: [with_test]}, "log10_fvu_val", lo, hi) is not None
    spec = sx.pp_spec("log10_fvu_val")
    failed_mask = np.asarray([not r.get("success") and sx.defined(r, "log10_fvu_val") for r in (no_test, with_test)])
    codes = sx.pp_codes(np.asarray([np.nan, np.nan]), failed_mask, "log10_fvu_val", spec)
    assert list(codes) == [sx.PP_NONE, sx.PP_ABOVE]


def test_rows_without_a_ground_truth_are_left_out_of_the_rates_that_compare_with_it(tmp_path):
    """gt_kind none: srbf's table leaves symbolic recovery and the other ground-truth rates empty; the export reads
    them as undefined (never a miss), and a failed run there takes no worst value of a metric that needs the ground
    truth. A table without the gt_kind column reads as before."""
    rows = [{**_row("m", "data", i, 1, val=v, fit=v, n_val=512), "gt_kind": "none", "symbolic_recovery": "",
             "symbolic_recovery_mask_fittable": "", "symbolic_recovery_mask_none": "", "numeric_recovery_relative_val": "",
             "numeric_recovery_relative_fit": "", "skeleton_match_raw": "", "success": v} for i, v in ((0, 1), (1, 0))]
    data = sx.load_rows(_write(tmp_path, rows))
    runs = data["m"][("data", 8)]
    for r in runs.values():
        for k in ("symbolic_recovery", "symbolic_recovery_mask_none", "numeric_recovery_relative_val", "skeleton_match_raw"):
            assert r[k] is None, k
        assert r["numeric_recovery_val"] is not None and not r.defined("f1_score") and r.defined("log10_fvu_val")
    cell = sx.summarize_cell(runs, expected=None)
    assert "symbolic_recovery" not in cell["m"] and cell["m"]["numeric_recovery_val"][:2] == [2, 1.0]
    failed = next(r for r in runs.values() if not r["success"])
    assert failed["f1_score"] is None and sx.takes_worst(failed, "log10_fvu_val")   # the fit metrics as always
    legacy = sx.load_rows(_write(tmp_path, [_row("m", "old", 0, 1, val=1, fit=1, n_val=512)]))
    assert legacy["m"][("old", 8)][(1, 0)]["symbolic_recovery"] == 0.0
