"""The export names every catalog's benchmark, the unit the page averages over: from the rows' benchmark column
(srbf table), a catalog whose rows name none being a benchmark of its own."""
import csv
import importlib.util
import os

import pytest

from srbf.table import COLUMNS

_SPEC = importlib.util.spec_from_file_location(
    "site_export_v2", os.path.join(os.path.dirname(__file__), "..", "scripts", "site_export_v2.py"))
export = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(export)


def _rows(tmp_path, rows, columns=COLUMNS, name="rows_full_all.csv"):
    with open(tmp_path / name, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(columns)
        for r in rows:
            w.writerow([r.get(c, "") for c in columns])
    return str(tmp_path)


def _row(catalog, row, benchmark=""):
    return {"model": "m", "draw": 1, "catalog": catalog, "benchmark": benchmark, "rung": 1, "row": row, "success": 1}


def test_the_catalogs_carry_the_benchmark_the_rows_name(tmp_path):
    root = _rows(tmp_path, [_row("feynman", 0, "feynman"), _row("feynman-points", 0, "feynman"),
                            _row("feynman-points", 1, "feynman"), _row("nguyen", 0, "")])
    benchmarks: dict[str, str] = {}
    data = export.load_rows(root, benchmarks)
    assert benchmarks == {"feynman": "feynman", "feynman-points": "feynman", "nguyen": "nguyen"}
    assert set(data["m"]) == {("feynman", 1), ("feynman-points", 1), ("nguyen", 1)}   # the cells stay per catalog
    cats = export.catalog_meta(None, {"feynman": 1, "feynman-points": 2, "nguyen": 1}, benchmarks)
    assert {c["key"]: c["benchmark"] for c in cats} == benchmarks


def test_rows_without_the_column_make_every_catalog_its_own_benchmark(tmp_path):
    root = _rows(tmp_path, [_row("feynman", 0), _row("nguyen", 0)], columns=[c for c in COLUMNS if c != "benchmark"])
    benchmarks: dict[str, str] = {}
    export.load_rows(root, benchmarks)
    assert benchmarks == {"feynman": "feynman", "nguyen": "nguyen"}
    assert [c["benchmark"] for c in export.catalog_meta(None, {"feynman": 1, "nguyen": 1})] == ["feynman", "nguyen"]


def test_a_catalog_in_two_benchmarks_is_an_error(tmp_path):
    root = _rows(tmp_path, [_row("feynman", 0, "feynman"), _row("feynman", 1, "ai-feynman")])
    with pytest.raises(ValueError, match="two benchmarks"):
        export.load_rows(root, {})
    assert export.load_rows(root)                                     # without the mapping, the rows load as before


# ---- subsets: the level between a benchmark and its problems -------------------------------------------------------
def _sub_row(catalog, row, subset, success=1, draw=1, rung=1, problem_type="scientific"):
    return {"model": "m", "draw": draw, "catalog": catalog, "benchmark": "srsd", "rung": rung, "row": row,
            "subset": subset, "problem_type": problem_type, "success": success}


def test_the_rows_subsets_split_a_catalog_into_cells_per_subset(tmp_path):
    """A catalog whose rows name several subsets gets "subsets" and "subset_rows", and cells per subset keyed
    "<catalog>/<subset>" from its rows restricted to the subset; a catalog in one subset only its name; a catalog
    without the column is one subset, named after itself."""
    rows = [_sub_row("srsd", i, "easy" if i < 3 else ("hard" if i < 5 else ""), success=int(i < 3)) for i in range(6)]
    rows += [_sub_row("srsd-points", i, "points") for i in range(2)] + [_sub_row("nguyen", 0, "")]
    root = _rows(tmp_path, rows, columns=COLUMNS)
    benchmarks: dict[str, str] = {}
    subsets: dict[str, dict[int, str]] = {}
    data = export.load_rows(root, benchmarks, subsets)
    assert subsets == {"srsd": {0: "easy", 1: "easy", 2: "easy", 3: "hard", 4: "hard"}, "srsd-points": {0: "points", 1: "points"}}
    parts = export.catalog_subsets(subsets, {"srsd": 6, "srsd-points": 2, "nguyen": 1})
    assert parts == {"srsd": {"subsets": ["easy", "hard", "srsd"], "rows": [0, 0, 0, 1, 1, 2], "types": [None, None, None]},
                     "srsd-points": {"subset": "points"}}
    cats = {c["key"]: c for c in export.catalog_meta(None, {"srsd": 6, "srsd-points": 2, "nguyen": 1}, benchmarks, parts)}
    assert (cats["srsd"]["subsets"], cats["srsd"]["subset_rows"]) == (["easy", "hard", "srsd"], [0, 0, 0, 1, 1, 2])
    assert cats["srsd-points"]["subset"] == "points" and "subsets" not in cats["nguyen"] and "subset" not in cats["nguyen"]
    pdata, psizes = export.part_cells(data, parts)
    assert psizes == {"srsd/easy": 3, "srsd/hard": 2, "srsd/srsd": 1}
    assert sorted(pdata["m"]) == [("srsd/easy", 1), ("srsd/hard", 1), ("srsd/srsd", 1)]
    easy = export.summarize_cell(pdata["m"][("srsd/easy", 1)], psizes["srsd/easy"])
    hard = export.summarize_cell(pdata["m"][("srsd/hard", 1)], psizes["srsd/hard"])
    assert easy["state"] == "complete" and easy["m"]["success"][:2] == [3, 3.0] and hard["m"]["success"][:2] == [2, 0.0]
    # every subset sits where its catalog sits at a slot
    at = {"m": {"4": {"srsd": [1, 1, 0.0], "nguyen": [1, 1, 0.0]}}}
    assert export.with_part_places(at, parts)["m"]["4"]["srsd/hard"] == [1, 1, 0.0]


def test_a_catalog_run_on_a_shard_has_no_part_for_the_rows_it_did_not_run(tmp_path):
    """A catalog of 8 problems run on one shard (rows 1 and 5, of two types): the rows it did not run are in no part
    ("rows" None), not an untyped part of the subset named after the catalog that holds no rows (the 2026-12-01 smoke
    test: KeyError in slot_cells), and every part is placed only where the method holds its rows."""
    rows = [_sub_row("srsd", 1, "easy", problem_type="scientific"), _sub_row("srsd", 5, "easy", problem_type="synthetic")]
    root = _rows(tmp_path, rows, columns=COLUMNS)
    subsets: dict[str, dict[int, str]] = {}
    types: dict[str, dict[int, str]] = {}
    data = export.load_rows(root, {}, subsets, types=types)
    held = {"srsd": {1, 5}}
    parts = export.catalog_subsets(subsets, {"srsd": 8}, types, held)
    assert parts == {"srsd": {"subsets": ["easy:scientific", "easy:synthetic"], "rows": [None, 0, None, None, None, 1, None, None],
                              "types": ["scientific", "synthetic"], "names": ["easy", "easy"]}}
    every = export.catalog_subsets(subsets, {"srsd": 8}, types)["srsd"]     # what taking every row as held made:
    assert every["subsets"] == ["srsd", "easy:scientific", "easy:synthetic"]    # an untyped part "srsd" without rows
    assert every["types"] == [None, "scientific", "synthetic"]
    pdata, psizes = export.part_cells(data, parts)
    assert psizes == {"srsd/easy:scientific": 1, "srsd/easy:synthetic": 1}
    one = export.catalog_subsets({"srsd": {1: "easy"}}, {"srsd": 8}, {"srsd": {1: "scientific"}}, {"srsd": {1}})
    assert one == {"srsd": {"subset": "easy", "type": "scientific"}}                 # one part: no split at all
    at = {"m": {"4": {"srsd": [1, 1, 0.0]}}, "other": {"4": {"srsd": [1, 1, 0.0]}}}
    data_all = {"m": {**data["m"], **pdata["m"]}, "other": {("srsd", 1): {}, ("srsd/easy:scientific", 1): {}}}
    placed = export.with_part_places(at, parts, data_all)
    assert set(placed["m"]["4"]) == {"srsd", "srsd/easy:scientific", "srsd/easy:synthetic"}
    assert set(placed["other"]["4"]) == {"srsd", "srsd/easy:scientific"}           # it holds no row of the other part


def test_a_problem_in_two_subsets_is_an_error(tmp_path):
    root = _rows(tmp_path, [_sub_row("srsd", 0, "easy"), _sub_row("srsd", 0, "hard", draw=2)], columns=COLUMNS)
    with pytest.raises(ValueError, match="two subsets"):
        export.load_rows(root, {}, {})


def test_the_release_carries_a_split_catalogs_subsets_and_their_cells(tmp_path, monkeypatch):
    """End to end: a catalog of two subsets comes out with "subsets" and "subset_rows", and with cells, histograms and
    pair cells per subset next to its own; the per-problem files stay per catalog."""
    import json
    import sys
    root, site = tmp_path / "root", tmp_path / "site"
    root.mkdir()
    head = ["model", "draw", "catalog", "benchmark", "subset", "problem_type", "rung", "row", "success", "numeric_recovery_val",
            "symbolic_recovery", "log10_fvu_val", "skeleton_length"]
    with open(root / "rows_full_all.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for m in ("pa", "pb"):
            for i in range(4):
                ok = int(m == "pa" or i < 2)
                w.writerow([m, 1, "toy", "toy", "easy" if i < 2 else "hard", "scientific", 8, i, 1, ok, ok, -3.0 + i, 3])
    (root / "methods.json").write_text(json.dumps([[k, k.upper(), "draws", "#000", "other", "harness_tuned", None, None]
                                                   for k in ("pa", "pb")]))
    monkeypatch.setattr(export, "METHODS", list(export.METHODS))
    monkeypatch.setattr(export, "canonical_truths", lambda *a, **k: {})
    monkeypatch.setattr(sys, "argv", ["site_export_v2.py", str(root), "rel", str(site / "data" / "rel" / "results.js"),
                                      "--sizes", str(root / "none.json"), "--site-dir", str(site), "--public", "pa,pb",
                                      "--methods-file", str(root / "methods.json")])
    export.main()
    out = site / "data" / "rel"
    release = json.loads((out / "results.js").read_text()[len("window.RESULTS_V2 = "):-2])
    toy = next(c for c in release["catalogs"] if c["key"] == "toy")
    assert (toy["subsets"], toy["subset_rows"], toy["subset_types"]) == (["easy", "hard"], [0, 0, 1, 1], ["scientific"] * 2)
    assert [c["key"] for c in release["catalogs"]] == ["toy"]                    # a subset is no problem set of the picker
    cells = release["cells"]["pb"]
    assert sorted(cells) == ["toy", "toy/easy", "toy/hard"]
    assert cells["toy/easy"]["8"]["m"]["numeric_recovery_val"][:2] == [2, 2.0]
    assert cells["toy/hard"]["8"]["m"]["numeric_recovery_val"][:2] == [2, 0.0] and cells["toy/hard"]["8"]["state"] == "complete"
    hist = (out / "hist" / "log10_fvu_val.js").read_text()
    assert '"toy/easy"' in hist and '"toy/hard"' in hist
    paired = (out / "paired" / "numeric_recovery_val.js").read_text()
    assert '"toy/easy"' in paired and '"toy/hard"' in paired
    assert not any(part in str(p.relative_to(out)) for p in out.rglob("*") for part in ("easy", "hard"))   # no files of its own
    assert release["pv"] == {"pa": {"8": ["toy"]}, "pb": {"8": ["toy"]}}


def test_a_subset_with_a_slash_is_refused():
    """The page keys a subset's cells "<catalog>/<subset>"."""
    with pytest.raises(ValueError, match="may not contain"):
        export.catalog_subsets({"srsd": {0: "easy", 1: "a/b"}}, {"srsd": 2})


def test_a_release_refuses_rows_that_name_no_benchmark_or_subset(tmp_path):
    """Strict by default where it publishes: a row without its benchmark or subset (an older table, or one written with
    srbf table --lenient-metadata for a catalog it could not read) is refused, every such catalog named; lenient
    loading takes each catalog's name, as local builds may."""
    rows = [_sub_row("srsd", 0, "easy"), _sub_row("srsd", 1, "hard"), _sub_row("gone", 0, ""),
            {**_sub_row("lost", 0, "x"), "benchmark": ""}]
    root = _rows(tmp_path, rows, columns=COLUMNS)
    with pytest.raises(ValueError, match=r"2 catalog\(s\) name no benchmark, subset or problem type: gone \(no subset\); "
                                         r"lost \(no benchmark\)"):
        export.load_rows(root, {}, {}, strict=True)
    benchmarks: dict[str, str] = {}
    subsets: dict[str, dict[int, str]] = {}
    export.load_rows(root, benchmarks, subsets)                      # lenient: the catalog's own name
    assert benchmarks["lost"] == "lost" and "gone" not in subsets
    (tmp_path / "old").mkdir()
    old = _rows(tmp_path / "old", [_row("feynman", 0, "feynman")], columns=[c for c in COLUMNS if c not in ("subset", "problem_type")])
    with pytest.raises(ValueError, match="feynman \\(no problem_type and no subset\\)"):
        export.load_rows(old, {}, {}, strict=True)                   # a table written before the subset column


def test_a_release_refuses_rows_that_name_no_problem_type(tmp_path):
    """The averages count the problem types equally: a release refuses a row without one; lenient loading counts it
    untyped."""
    root = _rows(tmp_path, [_sub_row("srsd", 0, "easy"), _sub_row("srsd", 1, "easy", problem_type="")], columns=COLUMNS)
    with pytest.raises(ValueError, match="srsd \\(no problem_type\\)"):
        export.load_rows(root, {}, {}, strict=True, types={})
    types: dict[str, dict[int, str]] = {}
    export.load_rows(root, {}, {}, types=types)
    assert types == {"srsd": {0: "scientific"}}
    assert export.catalog_subsets({"srsd": {0: "easy", 1: "easy"}}, {"srsd": 2}, types) == {
        "srsd": {"subsets": ["easy:scientific", "easy:untyped"], "rows": [0, 1], "types": ["scientific", None],
                 "names": ["easy", "easy"]}}


def test_the_parts_are_subsets_and_types():
    """A catalog's parts are its problems of one subset and one type: named after the subset, or "<subset>:<type>"
    where a subset spans two types; a catalog of one part names its subset and its type."""
    subsets = {"a": {0: "easy", 1: "easy", 2: "hard", 3: "hard"}, "b": {0: "x", 1: "x"}}
    types = {"a": {0: "synthetic", 1: "measured", 2: "measured", 3: "measured"}, "b": {0: "handcrafted", 1: "handcrafted"},
             "c": {0: "scientific"}}
    parts = export.catalog_subsets(subsets, {"a": 4, "b": 2, "c": 1, "d": 3}, types)
    assert parts == {"a": {"subsets": ["easy:synthetic", "easy:measured", "hard"], "rows": [0, 1, 2, 2],
                           "types": ["synthetic", "measured", "measured"], "names": ["easy", "easy", "hard"]},
                     "b": {"subset": "x", "type": "handcrafted"}, "c": {"type": "scientific"}}
    two = export.catalog_subsets({}, {"t": 3}, {"t": {0: "synthetic", 1: "measured", 2: "measured"}})
    assert two == {"t": {"subsets": ["t:synthetic", "t:measured"], "rows": [0, 1, 1], "types": ["synthetic", "measured"],
                         "names": ["t", "t"]}}
    cats = {c["key"]: c for c in export.catalog_meta(None, {"a": 4, "b": 2, "c": 1}, None, parts)}
    assert cats["a"]["subset_types"] == ["synthetic", "measured", "measured"] and cats["a"]["subset_names"] == ["easy", "easy", "hard"]
    assert (cats["b"]["subset"], cats["b"]["type"], cats["c"]["type"]) == ("x", "handcrafted", "scientific")
    with pytest.raises(ValueError, match="must be among"):
        export.catalog_subsets({}, {"t": 1}, {"t": {0: "physics"}})


def test_the_runs_that_read_fewer_inputs_than_their_problem_has_are_counted_per_method_and_budget(tmp_path):
    """flash-ansr reads at most as many input columns as its encoder was trained on and is scored as returned (ruled
    2026-12-02); the release data count how often, per method and budget, over the runs that say how many they read."""
    rows = [{**_row("wide", i, "b"), "n_inputs": 20, "n_inputs_used": used} for i, used in enumerate((17, 17, 20))]
    rows += [{**_row("narrow", 0, "b"), "n_inputs": 2, "n_inputs_used": 2}, {**_row("narrow", 1, "b"), "n_inputs": 2}]
    rows += [{**_row("wide", 0, "b"), "model": "other", "n_inputs": 20}]
    inputs: dict = {}
    export.load_rows(_rows(tmp_path, rows), inputs=inputs)
    assert inputs == {("m", "wide", 1): [2, 3], ("m", "narrow", 1): [0, 1]}
    assert export.inputs_unread(inputs, ["m", "other"]) == {"m": {"1": [2, 4]}}
    assert export.inputs_unread(inputs, ["m"], lambda key, rung: rung != 1) == {}


def test_the_problem_counts_come_from_the_file_the_caller_names(tmp_path, monkeypatch, capsys):
    """They decide when a budget is complete and belong to one release, so there is no default file. A problem without a
    description length counts as a problem and not in the quartiles."""
    import json
    import sys
    sizes = tmp_path / "catalog_mu.json"
    sizes.write_text(json.dumps({"per_catalog": {"toy": [1.0, None, 2.0, 3.0], "bare": [None, None]}}))
    cats = {c["key"]: c for c in export.catalog_meta(str(sizes), {"toy": 2})}
    assert (cats["toy"]["laws"], cats["toy"]["mu"]) == (4, [1.5, 2.0, 2.5])
    assert (cats["bare"]["laws"], cats["bare"]["mu"]) == (2, None)
    monkeypatch.setattr(sys, "argv", ["site_export_v2.py", str(tmp_path), "rel", str(tmp_path / "out" / "results.js")])
    with pytest.raises(SystemExit):
        export.main()
    assert not (tmp_path / "out").exists()
