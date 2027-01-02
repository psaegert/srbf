"""srbf.table: result files -> one row per problem and rung, the per-file cache, the variable spellings."""
import csv
import os
import pickle
import weakref

import numpy as np
import pytest

from srbf.table import COLUMNS, JUDGED_COLUMNS, ResultTree, build_table, judge_result_file, parse_index_bases

ENGINE = "acj-4-llm_0.16"


@pytest.fixture(scope="module")
def engine():
    from simplipy import SimpliPyEngine

    return SimpliPyEngine.load(ENGINE, install=True)


def _snapshot(predictions, success=None):
    """Four problems whose ground truth is x1 + x2 (columns v1, v2); `predictions` are the stored prefixes."""
    n = len(predictions)
    x = np.linspace(0.5, 2.0, 16)
    y = x + 2.0 * x
    success = [p is not None for p in predictions] if success is None else success
    pred_y = [y.copy() if ok else None for ok in success]
    return {
        "eval_row_index": list(range(n)),
        "skeleton": [["+", "x1", "x2"]] * n,
        "ground_truth_prefix": [["+", "x1", "x2"]] * n,
        "variables": [["v1", "v2"]] * n,
        "predicted_skeleton_prefix": list(predictions),
        "predicted_expression_prefix": list(predictions),
        "prediction_success": list(success),
        "y": [y.copy() for _ in range(n)], "y_pred": pred_y,
        "y_val": [y.copy() for _ in range(n)], "y_pred_val": [None if p is None else p.copy() for p in pred_y],
        "fit_time": [0.25] * n, "n_support": [16] * n,
        "placeholder": [False] * n, "benchmark_eq_id": [f"p{i}" for i in range(n)],
    }


def _write(tmp_path, catalog, name, snapshot):
    d = tmp_path / "tree" / catalog
    d.mkdir(parents=True, exist_ok=True)
    with open(d / name, "wb") as fh:
        pickle.dump(snapshot, fh)
    return str(d / name)


def _catalog_file(tmp_path, catalog, content=None):
    """A catalog file under tmp_path/catalogs (its bytes only matter for its sha256)."""
    d = tmp_path / "catalogs"
    d.mkdir(exist_ok=True)
    path = d / f"{catalog}.npz"
    path.write_bytes(content if content is not None else f"catalog {catalog}".encode())
    return path


def _read_by(catalog_file, snapshot, path=None):
    """``snapshot`` as a run that read ``catalog_file`` records it: the sha256 in its frozen draws' identity, and the
    catalog file itself (``path``, default the file) in its inputs."""
    import hashlib

    sha = hashlib.sha256(open(catalog_file, "rb").read()).hexdigest()
    snapshot["__meta__"] = {"draws": {"catalog": os.path.basename(catalog_file).split(".")[0], "catalog_sha256": sha},
                            "inputs": {"catalog": {"path": str(path or catalog_file), "sha256": sha}}}
    return snapshot


def _col(rows, name):
    """A column of judged rows (judge_result_file: every column but the benchmark)."""
    return [r[JUDGED_COLUMNS.index(name)] for r in rows]


def test_a_file_becomes_one_row_per_problem_with_the_identity_columns(tmp_path, engine):
    path = _write(tmp_path, "toy", "choices_000064.pkl", _snapshot([["+", "x1", "x2"], ["+", "x2", "x1"], ["*", "x1", "x2"], None]))
    rows = judge_result_file(path, method="m", draw=2, engine=engine)
    assert len(rows) == 4 and all(len(r) == len(JUDGED_COLUMNS) for r in rows)
    assert _col(rows, "model") == ["m"] * 4 and _col(rows, "draw") == [2] * 4
    assert _col(rows, "catalog") == ["toy"] * 4 and _col(rows, "rung") == [64] * 4 and _col(rows, "row") == [0, 1, 2, 3]
    assert _col(rows, "symbolic_recovery") == [1, 1, 0, 0]


def test_a_failed_problem_is_a_miss_in_the_rates_and_takes_the_worst_value_only_where_there_is_one(tmp_path, engine):
    path = _write(tmp_path, "toy", "choices_000001.pkl", _snapshot([["+", "x1", "x2"], None]))
    ok, failed = judge_result_file(path, method="m", engine=engine)
    at = JUDGED_COLUMNS.index
    assert failed[at("success")] == 0 and failed[at("numeric_recovery_val")] == 0 and failed[at("symbolic_recovery")] == 0
    assert failed[at("f1_score")] == 0.0          # a worst value exists: a failure takes it
    assert failed[at("log10_fvu_val")] == ""      # none exists: nothing is filled in
    assert failed[at("edit_distance")] == ""      # nor for the edit distances
    assert failed[at("ground_truth_mdl")] != ""   # the ground truth is described for every problem
    assert ok[at("success")] == 1 and ok[at("log10_fvu_val")] != ""


def test_a_failed_problem_without_a_ground_truth_takes_no_worst_value(tmp_path, engine):
    """The worst values are overlaps with the ground truth's skeleton: a problem without one has none to take."""
    snap = _snapshot([["+", "x1", "x2"], None])
    snap["skeleton"] = [None, None]
    snap["ground_truth_prefix"] = [None, None]
    ok, failed = judge_result_file(_write(tmp_path, "data", "choices_000001.pkl", snap), method="m", engine=engine)
    at = JUDGED_COLUMNS.index
    for k in ("f1_score", "precision_score", "recall_score", "f1_score_unique_variables", "precision_unique_variables",
              "recall_unique_variables"):
        assert failed[at(k)] == "" and ok[at(k)] == "", k
    assert ok[at("log10_fvu_val")] != ""                     # the fit metrics are judged as always


def test_a_problem_without_a_ground_truth_has_no_rate_that_compares_with_it(tmp_path, engine):
    """gt_kind none (measured data without a formula): symbolic recovery, its masked versions, recovery relative to the
    ground truth and the raw skeleton match are empty, answered or failed, never a miss; the fit rates stay. The table
    says which problems have a ground truth (gt_kind), and a file that records no kind is srbf's default, exact. The
    2026-12-01 smoke test found every measured problem's symbolic recovery written 0."""
    snap = _snapshot([["+", "x1", "x2"], None, ["+", "x1", "x2"]])
    snap["skeleton"] = [None, None, ["+", "x1", "x2"]]
    snap["ground_truth_prefix"] = [None, None, ["+", "x1", "x2"]]
    snap["gt_kind"] = ["none", "none", "reference"]
    answered, failed, with_gt = judge_result_file(_write(tmp_path, "data", "choices_000001.pkl", snap), method="m", engine=engine)
    at = JUDGED_COLUMNS.index
    for k in ("symbolic_recovery", "symbolic_recovery_mask_fittable", "symbolic_recovery_mask_none",
              "numeric_recovery_relative_val", "numeric_recovery_relative_fit", "skeleton_match_raw",
              "skeleton_length", "ground_truth_mdl"):
        assert answered[at(k)] == "" and failed[at(k)] == "", k
        assert with_gt[at(k)] != "", k
    assert (answered[at("numeric_recovery_val")], failed[at("numeric_recovery_val")]) == (1, 0)
    assert (answered[at("success")], failed[at("success")]) == (1, 0)
    assert [r[at("gt_kind")] for r in (answered, failed, with_gt)] == ["none", "none", "reference"]
    del snap["gt_kind"]
    snap["skeleton"][0] = snap["ground_truth_prefix"][0] = ["+", "x1", "x2"]
    first = judge_result_file(_write(tmp_path, "data", "choices_000002.pkl", snap), method="m", engine=engine)[0]
    assert first[at("gt_kind")] == "exact" and first[at("symbolic_recovery")] == 1


def test_every_row_says_which_points_its_front_area_is_measured_on(tmp_path, engine):
    """front_area_split: val with validation points, fit without them (ruled 2026-12-02), empty where the validation
    targets have no variance (the front area is undefined there, and does not fall back to the fitting points)."""
    import numpy as np

    snap = _snapshot([["+", "x1", "x2"]] * 3)
    snap["y_val"][1] = np.empty(0)
    snap["y_pred_val"][1] = np.empty(0)
    snap["y_val"][2] = np.full(16, 2.0)
    rows = judge_result_file(_write(tmp_path, "toy", "choices_000001.pkl", snap), method="m", engine=engine)
    at = JUDGED_COLUMNS.index
    assert [r[at("front_area_split")] for r in rows] == ["val", "fit", ""]
    assert [r[at("n_validation")] for r in rows] == [16, 0, 16] and rows[2][at("constant_target_val")] == 1


def test_every_row_says_how_many_inputs_the_problem_has_and_the_method_read(tmp_path, engine):
    """n_inputs from the problem's variables; n_inputs_used as the method recorded it (flash-ansr reads at most as many
    columns as its encoder was trained on), answered or failed, and empty where it does not say. Scoring is unchanged."""
    snap = _snapshot([["+", "x1", "x2"], None, ["+", "x1", "x2"]])
    snap["n_inputs_used"] = [1, 1, None]
    rows = judge_result_file(_write(tmp_path, "toy", "choices_000001.pkl", snap), method="m", engine=engine)
    at = JUDGED_COLUMNS.index
    assert [r[at("n_inputs")] for r in rows] == [2, 2, 2]
    assert [r[at("n_inputs_used")] for r in rows] == [1.0, 1.0, ""]
    assert [r[at("symbolic_recovery")] for r in rows] == [1, 0, 1]


def test_index_spelled_variables_are_renamed_when_the_tree_says_how_they_are_counted(tmp_path, engine):
    e2e_style = _snapshot([["+", "x_0", "x_1"]])
    nesymres_style = _snapshot([["+", "x_1", "x_2"]])
    named = _snapshot([["+", "v1", "v2"]])   # a worker that answered in the names it was handed
    for first, snap in ((0, e2e_style), (1, nesymres_style), (None, named)):
        path = _write(tmp_path, f"toy{first}", "choices_000001.pkl", snap)
        (row,) = judge_result_file(path, method="m", engine=engine, first_index=first)
        assert row[JUDGED_COLUMNS.index("symbolic_recovery")] == 1
    path = _write(tmp_path, "toy_unmapped", "choices_000001.pkl", _snapshot([["+", "x_0", "x_1"]]))
    (row,) = judge_result_file(path, method="m", engine=engine)
    assert row[JUDGED_COLUMNS.index("symbolic_recovery")] == 0   # without the count the spelling is left alone


def _read(path):
    with open(path) as fh:
        return list(csv.reader(fh))


def test_the_cache_serves_a_file_until_it_changes(tmp_path):
    path = _write(tmp_path, "toy", "choices_000002.pkl", _snapshot([["+", "x1", "x2"], ["*", "x1", "x2"]]))
    _write(tmp_path, "toy", "choices_000004.shard-0-of-2.pkl", _snapshot([["+", "x1", "x2"]]))
    tree = ResultTree("m", 1, str(tmp_path / "tree"))
    cache, out = str(tmp_path / "cache"), str(tmp_path / "t.csv")
    first = build_table([tree], out, engine=ENGINE, workers=1, cache_dir=cache, log=None)
    rows_first = _read(out)
    assert (first.files, first.judged, first.from_cache, first.rows, first.errors) == (2, 2, 0, 3, [])
    assert rows_first[0] == COLUMNS and len(rows_first) == 4
    assert {r[COLUMNS.index("shard")] for r in rows_first[1:]} == {"", "0/2"}
    again = build_table([tree], out, engine=ENGINE, workers=1, cache_dir=cache, log=None)
    assert (again.judged, again.from_cache) == (0, 2) and _read(out) == rows_first
    with open(path, "wb") as fh:
        pickle.dump(_snapshot([["*", "x1", "x2"], ["*", "x1", "x2"]]), fh)
    os.utime(path, ns=(os.stat(path).st_atime_ns, os.stat(path).st_mtime_ns + 1_000_000))
    changed = build_table([tree], out, engine=ENGINE, workers=1, cache_dir=cache, log=None)
    assert (changed.judged, changed.from_cache) == (1, 1)
    assert sum(int(r[COLUMNS.index("symbolic_recovery")]) for r in _read(out)[1:]) == 1


def test_every_row_names_its_catalogs_benchmark_and_the_cache_does_not_hold_it(tmp_path):
    """The benchmark column sits next to the catalog: the benchmarks mapping places two catalogs in one benchmark, and a
    catalog it does not name is a benchmark of its own. The cache holds the judged rows only, so a benchmark that
    changes is written without judging any file again."""
    for catalog in ("feynman", "feynman-points", "nguyen"):
        _write(tmp_path, catalog, "choices_000001.pkl", _snapshot([["+", "x1", "x2"], ["*", "x1", "x2"]]))
    tree = ResultTree("m", 1, str(tmp_path / "tree"))
    cache, out = str(tmp_path / "cache"), str(tmp_path / "t.csv")
    first = build_table([tree], out, engine=ENGINE, workers=1, cache_dir=cache, log=None,
                        benchmarks={"feynman": "feynman", "feynman-points": "feynman"})
    header, *rows = _read(out)
    assert header == COLUMNS and header[header.index("catalog") + 1] == "benchmark"
    pairs = {(r[COLUMNS.index("catalog")], r[COLUMNS.index("benchmark")]) for r in rows}
    assert pairs == {("feynman", "feynman"), ("feynman-points", "feynman"), ("nguyen", "nguyen")}
    assert first.rows == 6
    # the same files, a different mapping: nothing is judged again, and only the benchmark column moves
    again = build_table([tree], out, engine=ENGINE, workers=1, cache_dir=cache, log=None)
    assert (again.judged, again.from_cache) == (0, 3)
    header2, *rows2 = _read(out)
    assert {r[COLUMNS.index("benchmark")] for r in rows2} == {"feynman", "feynman-points", "nguyen"}
    at = COLUMNS.index("benchmark")
    assert [r[:at] + r[at + 1:] for r in rows2] == [r[:at] + r[at + 1:] for r in rows]
    assert {r[COLUMNS.index("subset")] for r in rows} == {"feynman", "feynman-points", "nguyen"}   # one subset each


def test_every_row_names_its_problems_subset_and_the_cache_does_not_hold_it(tmp_path):
    """The subset column sits next to the benchmark: each row's problem's subset from the subsets mapping (the problem
    found by its eq_id), the catalog's name for a catalog it does not name, and an empty cell for a problem it does not
    list (test_a_row_whose_eq_id_names_none_of_its_catalogs_problems_is_not_labelled) or a catalog that could not be
    read. A changed mapping judges no file again."""
    for catalog in ("srsd", "nguyen", "gone"):
        _write(tmp_path, catalog, "choices_000001.pkl", _snapshot([["+", "x1", "x2"], ["*", "x1", "x2"], ["x1"]]))
    tree = ResultTree("m", 1, str(tmp_path / "tree"))
    cache, out = str(tmp_path / "cache"), str(tmp_path / "t.csv")
    build_table([tree], out, engine=ENGINE, workers=1, cache_dir=cache, log=None, benchmarks={"srsd": "srsd"},
                subsets={"srsd": ["easy", "hard"], "gone": None}, problem_ids={"srsd": ["p0", "p1"], "gone": None})
    header, *rows = _read(out)
    assert header == COLUMNS and header[header.index("benchmark") + 1] == "subset"
    got = {(r[COLUMNS.index("catalog")], int(r[COLUMNS.index("row")])): r[COLUMNS.index("subset")] for r in rows}
    assert got == {("srsd", 0): "easy", ("srsd", 1): "hard", ("srsd", 2): "",
                   ("nguyen", 0): "nguyen", ("nguyen", 1): "nguyen", ("nguyen", 2): "nguyen",
                   ("gone", 0): "", ("gone", 1): "", ("gone", 2): ""}
    again = build_table([tree], out, engine=ENGINE, workers=1, cache_dir=cache, log=None)
    assert (again.judged, again.from_cache) == (0, 3)
    assert {r[COLUMNS.index("subset")] for r in _read(out)[1:]} == {"srsd", "nguyen", "gone"}


def test_a_row_of_a_sampled_render_takes_the_subset_and_type_of_its_own_problem(tmp_path):
    """A render may hold only some of its catalog's problems (erbench-oeis renders 1,024 of 10,497), each at a render
    row (the run's eval_row_index) other than its catalog row (the render record's ``row``). Every table row takes the
    subset and the type of its own problem, found by the eq_id its run recorded, never those of the catalog's problem
    at its render row: here render rows 0, 1 and 2 hold catalog rows 3, 2 and 0 of a catalog with two subsets and two
    types, read end to end by srbf table from the catalog file the run recorded."""
    import yaml

    from srbf import __main__ as cli

    labels = [("easy", "synthetic"), ("easy", "synthetic"), ("hard", "scientific"), ("hard", "scientific")]
    catalog = tmp_path / "catalogs" / "srsd.yaml"
    catalog.parent.mkdir()
    catalog.write_text(yaml.safe_dump({"metadata": {"name": "srsd", "benchmark": "srsd"}, "expressions": {
        f"P{k}": {"raw": "x1 + x2", "prepared": "v1 + v2", "subset": u, "problem_type": t} for k, (u, t) in enumerate(labels)}}))
    records = [{"row": 3, "eq_id": "P3"}, {"row": 2, "eq_id": "P2"}, {"row": 0, "eq_id": "P0"}]   # the render's records
    snapshot = _snapshot([["+", "x1", "x2"], ["x1"], ["*", "x1", "x2"]])
    snapshot["benchmark_eq_id"] = [r["eq_id"] for r in records]                  # eval_row_index stays 0, 1, 2
    _write(tmp_path, "srsd", "choices_000001.pkl", _read_by(catalog, snapshot))
    out = tmp_path / "t.csv"
    cli.main(["table", "--tree", f"m:1:{tmp_path / 'tree'}", "-o", str(out), "--engine", ENGINE, "--workers", "1"])
    header, *rows = _read(str(out))
    got = {int(r[header.index("row")]): (r[header.index("subset")], r[header.index("problem_type")]) for r in rows}
    assert got == {k: labels[r["row"]] for k, r in enumerate(records)}      # each its record's catalog row's labels
    assert all(got[k] != labels[k] for k in got)               # the labels at its render row are another problem's
    assert [r[header.index("eq_id")] for r in rows] == [r["eq_id"] for r in records]


def test_a_row_whose_eq_id_names_none_of_its_catalogs_problems_is_not_labelled(tmp_path):
    """In a catalog labelled problem by problem, a row whose recorded eq_id is empty or names none of the catalog's
    problems gets no subset and no type, never the catalog's name in their place: build_table counts such rows per
    catalog and logs one line for each, and the site export refuses the table as it refuses a catalog that was not
    read. A catalog labelled as a whole keeps the subset named after itself and its one type."""
    import importlib.util
    import shutil

    snapshot = _snapshot([["+", "x1", "x2"], ["x1"], ["*", "x1", "x2"]])
    snapshot["benchmark_eq_id"] = ["p1", "p9", ""]          # p9 is no problem of the catalog, "" names none
    for catalog in ("srsd", "nguyen"):
        _write(tmp_path, catalog, "choices_000001.pkl", snapshot)
    tree, out, said = ResultTree("m", 1, str(tmp_path / "tree")), str(tmp_path / "t.csv"), []
    report = build_table([tree], out, engine=ENGINE, workers=1, log=said.append,
                         benchmarks={"srsd": "srsd", "nguyen": "nguyen"}, subsets={"srsd": ["easy", "hard"]},
                         types={"srsd": ["synthetic", "scientific"], "nguyen": "handcrafted"},
                         problem_ids={"srsd": ["p0", "p1"]})
    header, *rows = _read(out)
    at = header.index
    got = {(r[at("catalog")], int(r[at("row")])): (r[at("subset")], r[at("problem_type")]) for r in rows}
    assert got == {("srsd", 0): ("hard", "scientific"), ("srsd", 1): ("", ""), ("srsd", 2): ("", ""),
                   ("nguyen", 0): ("nguyen", "handcrafted"), ("nguyen", 1): ("nguyen", "handcrafted"),
                   ("nguyen", 2): ("nguyen", "handcrafted")}
    assert report.unmatched == {"srsd": 2}
    assert [line for line in said if line.startswith("UNMATCHED")] == [
        "UNMATCHED srsd: 2 row(s) whose eq_id is empty or not among the catalog's problems; their subset and type are "
        "left empty, which the site export refuses"]
    spec = importlib.util.spec_from_file_location(
        "site_export_v2", os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "site_export_v2.py"))
    export = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export)
    root = tmp_path / "root"
    root.mkdir()
    shutil.copy(out, root / "rows_full_all.csv")
    refused = r"1 catalog\(s\) name no benchmark, subset or problem type: srsd \(no problem_type and no subset\)\. "
    with pytest.raises(ValueError, match=refused):
        export.load_rows(str(root), benchmarks={}, subsets={}, types={}, strict=True)


def test_a_generative_catalog_keeps_the_subset_named_after_it_and_its_one_type(tmp_path):
    """A generative catalog lists no problems: its subsets are an empty list and its type one string (or an empty list
    of types), and it has no ids. None of its rows is unmatched: each is in the subset named after the catalog, with the
    catalog's type, whatever eq_id the run recorded."""
    snapshot = _snapshot([["+", "x1", "x2"], ["x1"], ["*", "x1", "x2"]])
    snapshot["benchmark_eq_id"] = ["g0", "", "g2"]
    for catalog in ("gen", "gen_untyped"):
        _write(tmp_path, catalog, "choices_000001.pkl", snapshot)
    tree, out, said = ResultTree("m", 1, str(tmp_path / "tree")), str(tmp_path / "t.csv"), []
    report = build_table([tree], out, engine=ENGINE, workers=1, log=said.append,
                         benchmarks={"gen": "gen", "gen_untyped": "gen_untyped"},
                         subsets={"gen": [], "gen_untyped": []}, types={"gen": "synthetic", "gen_untyped": []},
                         problem_ids={})
    header, *rows = _read(out)
    at = header.index
    got = {(r[at("catalog")], int(r[at("row")])): (r[at("subset")], r[at("problem_type")]) for r in rows}
    assert got == {("gen", i): ("gen", "synthetic") for i in range(3)} | {("gen_untyped", i): ("gen_untyped", "")
                                                                          for i in range(3)}
    assert report.unmatched == {}
    assert not [line for line in said if line.startswith("UNMATCHED")]


def test_a_numeric_eq_id_finds_its_problem_as_the_string_it_is_written_as(tmp_path):
    """Both sides of the match are str(): an eq_id a run recorded as a number (an integer key of a declarative
    catalog, numpy's int64) finds the problem the catalog lists under the same digits. One recorded as a float (5.0)
    is another string and finds none, so its row is left unlabelled and refused, never relabelled."""
    snapshot = _snapshot([["+", "x1", "x2"], ["x1"], ["x1"]])
    snapshot["benchmark_eq_id"] = [5, np.int64(7), 5.0]
    _write(tmp_path, "srsd", "choices_000001.pkl", snapshot)
    tree, out = ResultTree("m", 1, str(tmp_path / "tree")), str(tmp_path / "t.csv")
    report = build_table([tree], out, engine=ENGINE, workers=1, log=None, subsets={"srsd": ["a", "b"]},
                         problem_ids={"srsd": ["5", "7"]})
    header, *rows = _read(out)
    assert [(r[header.index("eq_id")], r[header.index("subset")]) for r in rows] == [("5", "a"), ("7", "b"), ("5.0", "")]
    assert report.unmatched == {"srsd": 1}


def test_a_catalog_labelled_per_problem_needs_the_ids_its_rows_find_them_by(tmp_path):
    """build_table refuses a catalog whose subsets or types are given for each problem without its problems' eq_ids
    (or with another count of them): its rows could not find their labels. One type for every row needs none."""
    _write(tmp_path, "srsd", "choices_000001.pkl", _snapshot([["+", "x1", "x2"]]))
    tree, out = ResultTree("m", 1, str(tmp_path / "tree")), str(tmp_path / "t.csv")
    with pytest.raises(ValueError, match=r"'srsd' \(no ids for 2 labels\)"):
        build_table([tree], out, engine=ENGINE, workers=1, log=None, subsets={"srsd": ["easy", "hard"]})
    with pytest.raises(ValueError, match=r"'srsd' \(1 ids for 2 labels\)"):
        build_table([tree], out, engine=ENGINE, workers=1, log=None, types={"srsd": ["synthetic", "measured"]},
                    problem_ids={"srsd": ["p0"]})
    build_table([tree], out, engine=ENGINE, workers=1, log=None, types={"srsd": "measured"})
    assert [r[COLUMNS.index("problem_type")] for r in _read(out)[1:]] == ["measured"]


def test_srbf_table_refuses_a_catalog_it_cannot_read_unless_told_to_leave_its_cells_empty(tmp_path, monkeypatch):
    """A published table must not guess: by default srbf table stops before judging when a catalog's benchmark and
    subsets cannot be read, naming it. With --lenient-metadata it writes that catalog's benchmark and subset cells
    empty, so that the site export can tell, and the readable catalogs as read."""
    import types

    from srbf import __main__ as cli
    from srbf import suites

    for catalog in ("srsd", "gone"):
        _write(tmp_path, catalog, "choices_000001.pkl",
               _read_by(_catalog_file(tmp_path, catalog), _snapshot([["+", "x1", "x2"], ["*", "x1", "x2"]])))

    def read(ref):
        if os.path.basename(ref) == "gone.npz":
            raise ValueError("not a catalog")
        return (types.MappingProxyType({"benchmark": "srsd-benchmark"}), ("easy", "hard"), ("scientific", "synthetic"),
                ("p0", "p1"))
    monkeypatch.setattr(suites, "_read_catalog", read)
    out = tmp_path / "t.csv"
    argv = ["table", "--tree", f"m:1:{tmp_path / 'tree'}", "-o", str(out), "--engine", ENGINE, "--workers", "1"]
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    assert "'gone'" in str(stop.value.code) and "--lenient-metadata" in str(stop.value.code) and not out.exists()
    cli.main(argv + ["--lenient-metadata"])
    header, *rows = _read(str(out))
    got = {(r[header.index("catalog")], r[header.index("row")]): (r[header.index("benchmark")], r[header.index("subset")],
                                                                  r[header.index("problem_type")]) for r in rows}
    assert got == {("srsd", "0"): ("srsd-benchmark", "easy", "scientific"), ("srsd", "1"): ("srsd-benchmark", "hard", "synthetic"),
                   ("gone", "0"): ("", "", ""), ("gone", "1"): ("", "", "")}


def test_srbf_table_refuses_a_problem_without_a_type_unless_told_to_leave_its_cell_empty(tmp_path, monkeypatch):
    """The averages count the problem types equally, so a published table must type every problem: by default srbf
    table stops when a catalog's problems name no problem_type; with --lenient-metadata that cell stays empty."""
    import types

    from srbf import __main__ as cli
    from srbf import suites

    _write(tmp_path, "srsd", "choices_000001.pkl",
           _read_by(_catalog_file(tmp_path, "srsd"), _snapshot([["+", "x1", "x2"], ["*", "x1", "x2"]])))
    monkeypatch.setattr(suites, "_read_catalog", lambda ref: (types.MappingProxyType({}), ("easy", "hard"), ("measured", None),
                                                              ("p0", "p1")))
    out = tmp_path / "t.csv"
    argv = ["table", "--tree", f"m:1:{tmp_path / 'tree'}", "-o", str(out), "--engine", ENGINE, "--workers", "1"]
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    assert "'srsd' (1 problem(s) without a 'problem_type')" in str(stop.value.code) and not out.exists()
    cli.main(argv + ["--lenient-metadata"])
    header, *rows = _read(str(out))
    assert sorted(r[header.index("problem_type")] for r in rows) == ["", "measured"]


def test_srbf_table_reads_the_catalog_each_run_recorded_and_refuses_one_it_cannot_find(tmp_path, monkeypatch):
    """The benchmark, subset and type cells come from the catalog the runs read: the file whose sha256 they recorded,
    found at its recorded path, under --catalog-dir, or named with --catalog. A catalog whose runs recorded none, or
    two different ones, or whose file cannot be found, is refused (never read by its name from the Hub); with
    --lenient-metadata its cells stay empty."""
    import types

    from srbf import __main__ as cli
    from srbf import suites
    from srbf.table import CatalogNotRecorded, run_catalogs

    read = []
    monkeypatch.setattr(suites, "_read_catalog", lambda ref: read.append(ref) or (
        types.MappingProxyType({"benchmark": "bench"}), ("s", "s"), ("synthetic", "synthetic"), ("p0", "p1")))
    run_read = _catalog_file(tmp_path, "srsd")
    _write(tmp_path, "srsd", "choices_000001.pkl", _read_by(run_read, _snapshot([["+", "x1", "x2"], ["x1"]])))
    tree = ResultTree("m", 1, str(tmp_path / "tree"))
    out = tmp_path / "t.csv"
    argv = ["table", "--tree", f"m:1:{tmp_path / 'tree'}", "-o", str(out), "--engine", ENGINE, "--workers", "1"]
    assert run_catalogs([tree]) == {"srsd": str(run_read)}                 # the recorded path
    cli.main(argv)
    assert read == [str(run_read)] * len(read) and read
    header, *rows = _read(str(out))
    assert {(r[header.index("benchmark")], r[header.index("problem_type")]) for r in rows} == {("bench", "synthetic")}

    moved = tmp_path / "elsewhere"
    moved.mkdir()
    os.replace(run_read, moved / "srsd.npz")                              # the recorded path is gone
    with pytest.raises(CatalogNotRecorded, match="'srsd': no file with the sha256"):
        run_catalogs([tree])
    assert run_catalogs([tree], search=[str(moved)]) == {"srsd": str(moved / "srsd.npz")}
    assert run_catalogs([tree], overrides={"srsd": str(moved / "srsd.npz")}) == {"srsd": str(moved / "srsd.npz")}
    other = _catalog_file(tmp_path, "other", b"another catalog of the same name")
    with pytest.raises(CatalogNotRecorded, match="--catalog .* is not the catalog its runs read"):
        run_catalogs([tree], overrides={"srsd": str(other)})
    with pytest.raises(SystemExit) as stop:
        cli.main(argv + ["--catalog", f"srsd={other}"])
    assert "is not the catalog its runs read" in str(stop.value.code)
    cli.main(argv + ["--catalog-dir", str(moved)])

    _write(tmp_path, "srsd", "choices_000002.pkl", _read_by(other, _snapshot([["x1"]])))     # a second catalog
    with pytest.raises(CatalogNotRecorded, match="its runs read 2 different catalogs"):
        run_catalogs([tree], search=[str(moved)])
    _write(tmp_path, "srsd", "choices_000002.pkl", _snapshot([["x1"]]))                     # a run that recorded none
    with pytest.raises(CatalogNotRecorded, match="1 of its 2 result file.s. record no catalog"):
        run_catalogs([tree], search=[str(moved)])
    with pytest.raises(SystemExit) as stop:
        cli.main(argv + ["--catalog-dir", str(moved)])
    assert "record no catalog" in str(stop.value.code) and "--lenient-metadata" in str(stop.value.code)
    warned = []
    assert run_catalogs([tree], lenient=True, warn=warned.append) == {} and "stay empty" in warned[0]
    read.clear()
    cli.main(argv + ["--lenient-metadata"])
    header, *rows = _read(str(out))
    assert not read and {(r[header.index("benchmark")], r[header.index("problem_type")]) for r in rows} == {("", "")}


def test_cached_rows_are_read_one_file_at_a_time(tmp_path, monkeypatch):
    """Holding every cached file's rows until the pool was through took 5 GB for the board's 23,000 files, and the
    machine's memory guard stopped the table on every refresh (2026-10-08). A cached file's rows are read when they are
    written: when one is read, at most the previous file's rows are still held."""
    import srbf.table as table

    for k in range(6):
        _write(tmp_path, "toy", f"choices_{2 ** k:06d}.pkl", _snapshot([["+", "x1", "x2"]] * (k + 1)))
    tree = ResultTree("m", 1, str(tmp_path / "tree"))
    cache, out = str(tmp_path / "cache"), str(tmp_path / "t.csv")
    build_table([tree], out, engine=ENGINE, workers=1, cache_dir=cache, log=None)
    rows_first = _read(out)

    class Rows(list):   # a list a weak reference can watch
        pass

    held, alive, load = [], [], table._cache_load

    def watched(cache_dir, key):
        alive.append(sum(r() is not None for r in held))
        rows = load(cache_dir, key)
        if rows is None:
            return None
        rows = Rows(rows)
        held.append(weakref.ref(rows))
        return rows

    monkeypatch.setattr(table, "_cache_load", watched)
    again = build_table([tree], out, engine=ENGINE, workers=1, cache_dir=cache, log=None)
    assert (again.judged, again.from_cache) == (0, 6) and _read(out) == rows_first
    assert len(alive) == 6 and max(alive) <= 1


def test_a_cache_entry_that_cannot_be_read_is_judged_again_and_stored(tmp_path):
    for k in range(3):
        _write(tmp_path, "toy", f"choices_{2 ** k:06d}.pkl", _snapshot([["+", "x1", "x2"], ["*", "x1", "x2"]][: k % 2 + 1]))
    tree = ResultTree("m", 1, str(tmp_path / "tree"))
    cache, out = str(tmp_path / "cache"), str(tmp_path / "t.csv")
    build_table([tree], out, engine=ENGINE, workers=1, cache_dir=cache, log=None)
    rows_first = _read(out)
    entries = sorted(p for p in (tmp_path / "cache").rglob("*.pkl"))
    assert len(entries) == 3
    entries[0].write_bytes(b"not a pickle")
    again = build_table([tree], out, engine=ENGINE, workers=1, cache_dir=cache, log=None)
    assert (again.judged, again.from_cache, again.errors) == (1, 2, []) and _read(out) == rows_first
    assert isinstance(pickle.loads(entries[0].read_bytes()), list)   # stored again
    third = build_table([tree], out, engine=ENGINE, workers=1, cache_dir=cache, log=None)
    assert (third.judged, third.from_cache) == (0, 3)
    # rows judged for other columns (an entry carried across a column change) are a miss too
    entries[1].write_bytes(pickle.dumps([row[:-1] for row in pickle.loads(entries[1].read_bytes())]))
    fourth = build_table([tree], out, engine=ENGINE, workers=1, cache_dir=cache, log=None)
    assert (fourth.judged, fourth.from_cache) == (1, 2) and _read(out) == rows_first


def test_a_ladder_counting_evaluations_samples_epochs_or_generations_is_read_like_any_other(tmp_path):
    _write(tmp_path, "toy", "evals_004096.pkl", _snapshot([["+", "x1", "x2"]]))
    _write(tmp_path, "toy", "samples_000512.pkl", _snapshot([["*", "x1", "x2"]]))
    _write(tmp_path, "toy", "epochs_00016.pkl", _snapshot([["*", "x1", "x1"]]))
    _write(tmp_path, "toy", "restarts_000008.pkl", _snapshot([["-", "x1", "x2"]]))  # the oracle's restarts
    _write(tmp_path, "toy", "generations_000064.pkl", _snapshot([["-", "x1", "x2"]]))
    _write(tmp_path, "toy", "notes_000001.pkl", _snapshot([["+", "x1", "x2"]]))     # not a rung file
    out = str(tmp_path / "t.csv")
    report = build_table([ResultTree("m", 1, str(tmp_path / "tree"))], out, engine=ENGINE, workers=1, log=None)
    assert report.files == 5 and sorted(r[COLUMNS.index("rung")] for r in _read(out)[1:]) == ["16", "4096", "512", "64", "8"]


def test_an_unreadable_file_is_reported_and_left_out(tmp_path):
    _write(tmp_path, "toy", "choices_000001.pkl", _snapshot([["+", "x1", "x2"]]))
    bad = tmp_path / "tree" / "toy" / "choices_000002.pkl"
    bad.write_bytes(b"not a pickle")
    report = build_table([ResultTree("m", 1, str(tmp_path / "tree"))], str(tmp_path / "t.csv"), engine=ENGINE, workers=1, log=None)
    assert report.rows == 1 and len(report.errors) == 1 and "choices_000002.pkl" in report.errors[0]


def test_tree_and_index_specs_parse_as_the_command_line_takes_them():
    assert ResultTree.parse("e2e:2:/data/e2e") == ResultTree("e2e", 2, "/data/e2e")
    assert ResultTree.parse("m:1:C:/x") == ResultTree("m", 1, "C:/x")
    with pytest.raises(ValueError, match="METHOD:DRAW:PATH"):
        ResultTree.parse("e2e/data")
    assert parse_index_bases(["e2e=0", "nesymres=1"]) == {"e2e": 0, "nesymres": 1}
    with pytest.raises(ValueError, match="METHOD=FIRST"):
        parse_index_bases(["e2e"])


def test_a_new_worker_does_not_change_the_judge(tmp_path, monkeypatch):
    """The judge fingerprint names the srbf source the judge runs (srbf.table and what it imports); the
    out-of-process workers and the rest of the package are not part of it, so adding a baseline worker or changing
    the reports keeps every cached judgment, while a change to judging code discards them."""
    import srbf
    from srbf.table import judge_fingerprint
    pkg = tmp_path / "srbf"
    (pkg / "worker" / "models").mkdir(parents=True)
    (pkg / "__init__.py").write_text("from srbf.reporting import REPORT\n")
    (pkg / "table.py").write_text("def judge():\n    from srbf.result_processing import JUDGE\n    return JUDGE\n")
    (pkg / "result_processing.py").write_text("JUDGE = 1\n")
    (pkg / "reporting.py").write_text("REPORT = 1\n")
    (pkg / "worker" / "models" / "one_worker.py").write_text("X = 1\n")
    monkeypatch.setattr(srbf, "__file__", str(pkg / "__init__.py"))
    before = judge_fingerprint("acj-4-llm_0.16")
    (pkg / "worker" / "models" / "another_worker.py").write_text("Y = 2\n")
    (pkg / "worker" / "models" / "one_worker.py").write_text("X = 3\n")
    (pkg / "rungs.py").write_text("RUNG_PREFIXES = ('choices', 'another_unit')\n")   # a new budget unit
    (pkg / "reporting.py").write_text("REPORT = 2\n")                                   # not judging code
    assert judge_fingerprint("acj-4-llm_0.16") == before
    (pkg / "result_processing.py").write_text("JUDGE = 2\n")
    assert judge_fingerprint("acj-4-llm_0.16") != before


def test_sympy_spellings_in_a_stored_prediction_are_read_the_engine_way(tmp_path, engine):
    """E2E and NeSymReS printed through SymPy: sqrt(u) and Abs(u). The engine spells rootn(u, 2) and abs(u), and read
    the bare tokens as unknown, so such a prediction had no description length and could never match its ground truth."""
    x = np.linspace(0.5, 2.0, 16)
    snap = _snapshot([["sqrt", "*", "x1", "x2"], ["abs", "x1"]])
    snap["skeleton"] = [["rootn", "*", "x1", "x2", "<constant>"], ["abs", "x1"]]
    snap["ground_truth_prefix"] = [["rootn", "*", "x1", "x2", "2"], ["abs", "x1"]]
    y = [np.sqrt(x * x), np.abs(x)]
    for key in ("y", "y_pred", "y_val", "y_pred_val"):
        snap[key] = [v.copy() for v in y]
    snap["predicted_expression_prefix"] = [["sqrt", "*", "x1", "x2"], ["Abs", "x1"]]
    snap["predicted_skeleton_prefix"] = [["sqrt", "*", "x1", "x2"], ["Abs", "x1"]]
    path = _write(tmp_path, "toy", "choices_000001.pkl", snap)
    rows = judge_result_file(path, method="m", engine=engine)
    assert _col(rows, "predicted_mdl") != ["", ""] and "" not in _col(rows, "predicted_mdl")   # priced
    assert _col(rows, "symbolic_recovery") == [1, 1]


def test_a_square_root_the_engine_defines_is_priced_as_written(tmp_path, engine_defining_sqrt, engine_without_definitions):
    """The same stored sqrt(x1*x2) and abs, judged by an engine whose config defines sqrt and by one that does not: the
    first prices the root as written (sqrt's head, 6 bits), the second as rootn(u, 2) (8.585 bits more than u); both
    find it to be the ground truth, which symbolic recovery reads in canonical form."""
    x = np.linspace(0.5, 2.0, 16)
    snap = _snapshot([["sqrt", "*", "x1", "x2"], ["abs", "x1"]])
    snap["skeleton"] = [["rootn", "*", "x1", "x2", "<constant>"], ["abs", "x1"]]
    snap["ground_truth_prefix"] = [["rootn", "*", "x1", "x2", "2"], ["abs", "x1"]]
    y = [np.sqrt(x * x), np.abs(x)]
    for key in ("y", "y_pred", "y_val", "y_pred_val"):
        snap[key] = [v.copy() for v in y]
    snap["predicted_expression_prefix"] = [["sqrt", "*", "x1", "x2"], ["Abs", "x1"]]
    snap["predicted_skeleton_prefix"] = [["sqrt", "*", "x1", "x2"], ["Abs", "x1"]]
    path = _write(tmp_path, "toy", "choices_000001.pkl", snap)
    defined = judge_result_file(path, method="m", engine=engine_defining_sqrt)
    plain = judge_result_file(path, method="m", engine=engine_without_definitions)
    assert _col(defined, "symbolic_recovery") == [1, 1] == _col(plain, "symbolic_recovery")
    assert _col(defined, "predicted_expression")[0] == "sqrt * x1 x2" and _col(plain, "predicted_expression")[0] == "rootn * x1 x2 2"
    assert _col(defined, "predicted_mdl")[0] == 21.0 and _col(plain, "predicted_mdl")[0] == pytest.approx(23.585)
    assert _col(defined, "ground_truth_mdl") == _col(plain, "ground_truth_mdl")      # the stored truth, as written
    assert _col(defined, "predicted_mdl")[1] == _col(plain, "predicted_mdl")[1] == 12.0


def test_a_prediction_the_spelling_cannot_walk_stays_as_written_and_the_file_is_judged(tmp_path, engine):
    """SymPy's conjugate is outside the engine's vocabulary: the walk that rewrites sqrt cannot place its argument.
    Such a prediction stays as written (unreadable, as before); the other problems of the file are judged."""
    snap = _snapshot([["+", "x1", "x2"], ["sqrt", "conjugate", "x1"]])
    path = _write(tmp_path, "toy", "choices_000001.pkl", snap)
    rows = judge_result_file(path, method="m", engine=engine)
    assert len(rows) == 2 and _col(rows, "symbolic_recovery")[0] == 1


def test_a_problem_without_validation_points_has_no_validation_metrics(tmp_path, engine):
    """A data catalog whose authors give no test split has no validation points (owner 2026-10-17: "if people fail to
    tell us what to test on, we don't"): its validation metrics are empty -- neither a miss nor a perfect fit -- while
    a problem with validation points next to it is judged as before."""
    snap = _snapshot([["+", "x1", "x2"], ["+", "x1", "x2"], ["*", "x1", "x2"]])
    for i in (1, 2):                                       # rows 1 and 2: no validation points
        snap["y_val"][i] = np.empty((0,))
        snap["y_pred_val"][i] = np.empty((0,))
    rows = judge_result_file(_write(tmp_path, "toy", "choices_000008.pkl", snap), method="m", engine=engine)
    assert _col(rows, "n_validation") == [16.0, 0.0, 0.0]
    assert _col(rows, "numeric_recovery_val") == [1, "", ""]          # empty, not 0 (a miss) and not 1
    assert _col(rows, "symbolic_recovery_mask_none") == [1, "", ""]
    assert _col(rows, "numeric_recovery_fit") == [1, 1, 1]           # the fit split is judged as always (the toy
    #                                                                  predictions all reproduce y numerically)
    assert _col(rows, "symbolic_recovery") == [1, 1, 0]
    lf = _col(rows, "log10_fvu_val")
    assert np.isfinite(lf[0]) and all(isinstance(v, float) and np.isnan(v) for v in lf[1:])
    assert np.isfinite(_col(rows, "log10_fvu_fit")[1])


def test_a_target_without_variance_has_no_fit_quality(tmp_path, engine):
    """A target that is the same number on every point (an ERBench window on which the formula saturates in float64)
    has an FVU of 0/0 or x/0 whatever the prediction (owner 2026-11-03: "The FVU can be undefined then"): that split's
    fit-quality metrics are empty, as without a test split, and the other split is judged as before."""
    snap = _snapshot([["+", "x1", "x2"], ["+", "x1", "x2"], ["*", "x1", "x2"]])
    snap["y_val"][1] = np.full(16, 7.0)                    # row 1: a constant test target, predicted exactly
    snap["y_pred_val"][1] = np.full(16, 7.0)
    snap["y_val"][2] = np.full(16, 7.0)                    # row 2: a constant test target, predicted wrongly
    snap["y_pred_val"][2] = np.full(16, 3.0)
    snap["y"][2] = np.full(16, 7.0)                        # ... and a constant fitting target
    snap["y_pred"][2] = np.full(16, 3.0)
    rows = judge_result_file(_write(tmp_path, "toy", "choices_000008.pkl", snap), method="m", engine=engine)
    assert _col(rows, "numeric_recovery_val") == [1, "", ""]          # empty, not a perfect fit and not a miss
    assert _col(rows, "numeric_recovery_fit") == [1, 1, ""]
    lf = _col(rows, "log10_fvu_val")
    assert np.isfinite(lf[0]) and all(isinstance(v, float) and np.isnan(v) for v in lf[1:])
    assert np.isfinite(_col(rows, "log10_fvu_fit")[1]) and np.isnan(_col(rows, "log10_fvu_fit")[2])
    assert _col(rows, "constant_target_val") == [0, 1, 1] and _col(rows, "constant_target_fit") == [0, 0, 1]


def test_the_table_and_its_catalogs_respect_the_same_rung_limit(tmp_path):
    from srbf.table import run_catalogs

    catalog = _catalog_file(tmp_path, "first")
    _write(tmp_path, "first", "choices_000002.pkl", _read_by(catalog, _snapshot([["x1"]])))
    _write(tmp_path, "second", "choices_000004.pkl", _snapshot([["x2"]]))
    tree = ResultTree("m", 1, str(tmp_path / "tree"))
    assert run_catalogs([tree], recorded={}) == {}
    assert run_catalogs([tree], max_rung=2) == {"first": str(catalog)}
    report = build_table([tree], str(tmp_path / "t.csv"), workers=1, max_rung=2, log=None)
    assert (report.files, report.rows, report.errors) == (1, 1, [])


def test_sorting_checked_files_keeps_their_methods_and_states_together(tmp_path):
    from srbf.table import file_state

    small = _write(tmp_path, "toy", "choices_000001.pkl", _snapshot([["x1"]]))
    large = _write(tmp_path, "toy", "choices_000002.pkl", _snapshot([["x1"], ["x2"]]))
    checked = [(ResultTree(name, 1, str(tmp_path / "tree")), path, file_state(path))
               for name, path in [("one", small), ("two", large)]]
    out = str(tmp_path / "t.csv")
    report = build_table([], out, workers=1, checked=checked, log=None)
    assert report.errors == []
    assert [r[COLUMNS.index("model")] for r in _read(out)[1:]] == ["two", "two", "one"]


def test_a_cached_file_must_still_be_the_version_that_was_checked(tmp_path, monkeypatch):
    from srbf import table

    tree = ResultTree("m", 1, str(tmp_path / "tree"))
    path = _write(tmp_path, "toy", "choices_000001.pkl", _snapshot([["x1"]]))
    state = table.file_state(path)
    cache, out = str(tmp_path / "cache"), str(tmp_path / "t.csv")
    key = table._cache_key(tree, path, table.judge_fingerprint(ENGINE), ENGINE)
    table._cache_store(cache, key, [])
    report = build_table([], out, cache_dir=cache, checked=[(tree, path, None)], log=None)
    assert report.from_cache == 0 and len(report.errors) == 1

    # A bad cache entry forces another read. Replace the result file just before that read.
    def miss(*args):
        os.utime(path, ns=(10**18, 10**18))
        return None

    monkeypatch.setattr(table, "_cache_load", miss)
    report = build_table([], out, cache_dir=cache, checked=[(tree, path, state)], log=None)
    assert report.rows == 0 and len(report.errors) == 1 and table._CHANGED in report.errors[0]


def test_cache_keys_for_whole_files_and_parts_use_the_state_already_read(tmp_path, monkeypatch, engine):
    from srbf import table

    tree = ResultTree("m", 1, str(tmp_path / "tree"))
    path = _write(tmp_path, "toy", "choices_000001.pkl", _snapshot([["x1"]]))
    state = table.file_state(path)
    cache, out = str(tmp_path / "cache"), str(tmp_path / "t.csv")
    fingerprint = table.judge_fingerprint(ENGINE)
    key = table._cache_key(tree, path, fingerprint, ENGINE)
    table._cache_store(cache, key, [])
    # Simulate the path changing between the initial stat and the lookup. The file opened by the judge is unchanged.
    real, lookups = table.file_state, []

    def stat(name):
        if name == path:
            lookups.append(name)
            if len(lookups) > 1:
                return state[0], state[1] + 1
        return real(name)

    monkeypatch.setattr(table, "file_state", stat)
    report = build_table([], out, cache_dir=cache, checked=[(tree, path, state)], log=None)
    assert report.from_cache == 1
    assert table._cache_key(tree, path, fingerprint, ENGINE, state) == key
    folders = []
    monkeypatch.setattr(table, "_stored_parts", lambda folder: folders.append(folder) or {})
    job = table.JudgeJob(0, tree, path, ENGINE, None, parts=cache, fingerprint=fingerprint, state=state)
    table._judge_in_parts(job, engine)
    assert folders == [os.path.join(cache, key)]
