"""``srbf merge``, ``srbf analyze`` and ``srbf table`` refuse result files that are not done: files that hold problems
srbf itself failed. ``srbf table`` also refuses files of one catalog that read other draws or ran under another
protocol. Each names the files, and goes on only when told to."""
import csv
import hashlib
import os
import pickle
import shutil

import numpy as np
import pytest
import yaml

from srbf import result_checks
from srbf.__main__ import main
from srbf.shards import ShardsNotDone, merge_shards, read_shards

ENGINE = "acj-4-llm_0.16"


def _snapshot(rows, infra=(), **meta):
    """Rows of a method that answers x1 + x2, the ground truth; the rows of ``infra`` srbf itself failed."""
    x = np.linspace(0.5, 2.0, 8)
    n, ok = len(rows), [r not in infra for r in rows]
    truth = ["+", "x1", "x2"]
    return {
        "eval_row_index": list(rows), "benchmark_eq_id": [f"P{r}" for r in rows], "placeholder": [False] * n,
        "skeleton": [truth] * n, "ground_truth_prefix": [truth] * n, "variables": [["v1", "v2"]] * n,
        "predicted_skeleton_prefix": [truth if a else None for a in ok],
        "predicted_expression_prefix": [truth if a else None for a in ok],
        "prediction_success": ok, "error": [None if a else "worker unavailable" for a in ok],
        "error_class": [None if a else "infra" for a in ok],
        "y": [3 * x] * n, "y_val": [3 * x] * n, "y_pred": [3 * x if a else None for a in ok],
        "y_pred_val": [3 * x if a else None for a in ok], "fit_time": [0.25 if a else None for a in ok],
        "n_support": [8] * n, "__meta__": {"config_provenance": "harness_tuned", **meta},
    }


def _write(path, snapshot):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(snapshot, handle)
    return str(path)


def _srbf(capsys, *argv):
    """(exit code or message, stdout) of one in-process srbf command."""
    try:
        main([str(arg) for arg in argv])
        code = 0
    except SystemExit as exc:
        code = exc.code
    return code, capsys.readouterr().out


def test_merge_refuses_shards_with_problems_srbf_failed(tmp_path, capsys):
    a = _write(tmp_path / "s0.pkl", _snapshot([0, 2, 4], infra=[2, 4], shard={"index": 0, "count": 2}))
    b = _write(tmp_path / "s1.pkl", _snapshot([1, 3], shard={"index": 1, "count": 2}))
    out = tmp_path / "whole.pkl"
    with pytest.raises(ShardsNotDone, match="1 result file.*srbf itself failed"):
        merge_shards([a, b], str(out))
    code, _ = _srbf(capsys, "merge", "-o", out, a, b)
    assert code.startswith("merge: 1 result file(s)") and f"  {a}: 2 row(s)\n" in code and "--allow-infra" in code
    assert b not in code and not out.exists()
    assert read_shards([a, b])[1]["rows"] == 5                         # looking at them is not refused
    code, text = _srbf(capsys, "merge", "-o", out, a, b, "--allow-infra")
    assert code == 0 and "5 rows" in text
    with out.open("rb") as handle:
        assert pickle.load(handle)["error_class"] == [None, None, "infra", None, "infra"]


def test_analyze_refuses_runs_with_problems_srbf_failed(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("srbf.analysis.build_report", lambda runs, out_dir, **kwargs: f"{out_dir}/results.md")
    monkeypatch.setattr("srbf.suites.catalog_structure", lambda refs, **kwargs: ({}, {}))
    good = _write(tmp_path / "good.pkl", _snapshot([0, 1]))
    bad = _write(tmp_path / "bad.pkl", _snapshot([0, 1], infra=[1]))
    manifest = tmp_path / "runs.yaml"
    manifest.write_text(yaml.safe_dump({"runs": [{"model": "m", "benchmark": "a", "path": "good.pkl"},
                                                 {"model": "m", "benchmark": "b", "path": "bad.pkl"}]}))
    config = tmp_path / "config.yaml"
    config.write_text("experiments:\n  toy:\n    data_source: {catalog: toy}\n"
                      f"    model_adapter: {{type: pysr}}\n    runner: {{output: '{bad}'}}\n")
    for source in ([manifest], ["-c", config]):
        code, _ = _srbf(capsys, "analyze", *source, "-o", tmp_path / "report")
        assert code.startswith("analyze: 1 result file(s)") and f"  {bad}: 1 row(s)\n" in code and good not in code
        code, text = _srbf(capsys, "analyze", *source, "-o", tmp_path / "report", "--allow-infra")
        assert code == 0 and "They count as misses (--allow-infra)" in text


def test_a_problem_srbf_failed_is_named_with_the_shard_that_holds_it(tmp_path):
    """Problem r is in shard r % N, so the rows of shards that were read together tell which file holds which."""
    out = str(tmp_path / "r.pkl")
    shards = [_write(tmp_path / f"r.shard-{k}-of-3.pkl", _snapshot(rows, infra=infra, shard={"index": k, "count": 3}))
              for k, (rows, infra) in enumerate([((0, 3), ()), ((1, 4), (4,)), ((2, 5), (2, 5))])]
    assert result_checks.infra_by_file(out, read_shards(shards)[0]) == {shards[1]: 1, shards[2]: 2}
    whole = _snapshot([0, 1], infra=[1])
    _write(tmp_path / "r.pkl", whole)
    assert result_checks.infra_by_file(out, whole) == {out: 1}


@pytest.fixture
def tree(tmp_path):
    """``tree(name, snapshot)`` writes a result file of the catalog toy, whose catalog file its run recorded."""
    catalog = tmp_path / "catalogs" / "toy.yaml"
    catalog.parent.mkdir()
    catalog.write_text(yaml.safe_dump({"metadata": {"name": "toy", "benchmark": "toy"}, "expressions": {
        f"P{k}": {"raw": "x1 + x2", "prepared": "v1 + v2", "problem_type": "synthetic"} for k in range(3)}}))
    inputs = {"catalog": {"path": str(catalog), "sha256": hashlib.sha256(catalog.read_bytes()).hexdigest()}}

    def write(name, snapshot):
        snapshot["__meta__"]["inputs"] = inputs
        return _write(tmp_path / "tree" / "toy" / name, snapshot)

    return write


def test_table_refuses_result_files_with_problems_srbf_failed(tmp_path, capsys, tree, monkeypatch):
    tree("choices_000001.pkl", _snapshot([0, 1, 2]))
    bad = tree("choices_000008.pkl", _snapshot([0, 1, 2], infra=[2]))
    out, cache = tmp_path / "t.csv", tmp_path / "cache"
    argv = ["table", "--tree", f"m:1:{tmp_path / 'tree'}", "-o", out, "--engine", ENGINE, "--workers", "1",
            "--cache", cache]
    code, _ = _srbf(capsys, *argv)
    assert code.startswith("table: 1 result file(s)") and f"  {bad}: 1 row(s)\n" in code and "--allow-infra" in code
    assert not out.exists()
    assert _srbf(capsys, *argv, "--max-rung", 1)[0] == 0                # a file that is left out is not asked about
    # what was read of a file is kept with the cache: the next command does not read it again for this
    monkeypatch.setattr(result_checks, "_facts", lambda path: pytest.fail(f"read {path} again"))
    code, text = _srbf(capsys, *argv, "--allow-infra")
    assert code == 0 and "They count as misses (--allow-infra)" in text
    with out.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["success"] for r in rows] == ["1", "1", "1", "1", "1", "0"]


def test_table_counts_the_problems_fitted_again_after_a_hang(tmp_path, capsys, tree):
    """Per tree and budget, over its shards; a budget without any is not named, nor one that is left out."""
    tree("choices_000001.pkl", _snapshot([0, 1, 2]) | {"worker_hangs": [0, 0, 0]})
    tree("choices_000008.shard-0-of-2.pkl", _snapshot([0, 2]) | {"worker_hangs": [1, 0]})
    last = _snapshot([1]) | {"prediction_success": [False], "error": ["hung twice"], "error_class": ["timeout"],
                             "worker_hangs": [2], "y_pred": [None], "y_pred_val": [None],
                             "predicted_skeleton_prefix": [None], "predicted_expression_prefix": [None], "fit_time": [None]}
    tree("choices_000008.shard-1-of-2.pkl", last)
    tree("choices_000064.pkl", _snapshot([0, 1]) | {"worker_hangs": [None, 1]})
    shutil.copytree(tmp_path / "tree", tmp_path / "other", ignore=shutil.ignore_patterns("*8.shard*"))
    argv = ["table", "--tree", f"m:3:{tmp_path / 'tree'}", "--tree", f"n:3:{tmp_path / 'other'}", "-o", tmp_path / "t.csv",
            "--engine", ENGINE, "--workers", "1", "--cache", tmp_path / "cache"]
    for more in ([], ["--max-rung", 8]):                                # the second time from what the cache keeps
        code, text = _srbf(capsys, *argv, *more)
        assert code == 0
        assert [line for line in text.splitlines() if "SECOND TRY" in line] == [
            "SECOND TRY m, draw 3, budget 8: of 3 problems, 2 hung and were fitted again: 1 answered at the second try, "
            "1 hung twice",
            "SECOND TRY m, draw 3, budget 64: of 2 problems, 1 hung and were fitted again: 1 answered at the second try",
            "SECOND TRY n, draw 3, budget 64: of 2 problems, 1 hung and were fitted again: 1 answered at the second try",
        ][:1 if more else 3]


RELEASE = result_checks.release_of("9f144ad7668aa7cfb88aafb8071a863b9ec8c5a2f2c77f5b372051b147f082ce")


def _drawn(manifest, *, rows=(0, 1, 2), repeat=1, shift=0.0, dev="2026-12.dev_1", moved=None, **meta):
    """A result file read from the render ``manifest``: its points are ``shift`` away from another render's, for the
    row ``moved`` alone when one is given."""
    snapshot = _snapshot(list(rows), draws={"manifest_sha256": manifest, "repeat": repeat}, protocol_dev=dev, **meta)
    x = np.linspace(0.5, 2.0, 8).reshape(4, 2)
    snapshot["x"] = [x + (shift if moved in (None, row) else 0.0) for row in rows]
    snapshot["x_val"] = [x] * len(rows)
    return snapshot


A, B, C = "a" * 64, "b" * 64, "c" * 64


@pytest.mark.parametrize("files, expected", [
    # one render: any repeats, shards and methods
    ([_drawn(A), _drawn(A, repeat=2, shift=1.0), _drawn(A, rows=(0,))], None),
    # another render with the same points for every problem (a data catalog rendered again), read whole or in part
    ([_drawn(A), _drawn(B), _drawn(C, rows=(1,))], None),
    # another render in which one problem kept other points (a formula catalog whose acceptance chose another attempt)
    ([_drawn(A), _drawn(A), _drawn(B, shift=1e-9, moved=2)],
     ["draws aaaaaaaa, protocol 2026-12.dev_1: 2 file(s)", "draws bbbbbbbb, protocol 2026-12.dev_1: 1 file(s)"]),
    # nothing shows that two renders are equal: other repeats, or files that do not hold their points
    ([_drawn(A), _drawn(B, repeat=2)], ["draws aaaaaaaa", "draws bbbbbbbb"]),
    ([_drawn(A), {k: v for k, v in _drawn(B).items() if k != "x"}], ["draws aaaaaaaa", "draws bbbbbbbb"]),
    ([_drawn(A), _snapshot([0], protocol_dev="2026-12.dev_1")], ["draws aaaaaaaa", "problems drawn in the run"]),
    # one render under two protocols, in two files or in one that was continued
    ([_drawn(A), _drawn(A, dev="2026-12.dev_2")], ["protocol 2026-12.dev_1: 1", "protocol 2026-12.dev_2: 1"]),
    ([_drawn(A, runs=[{"identity": {"protocol_dev": "2026-11.dev_4"}}])],
     ["protocol 2026-11.dev_4 and 2026-12.dev_1: 1 file(s)"]),
    # files from before srbf recorded the protocol: that of the release their draws belong to, or none
    ([_drawn(RELEASE.manifest_sha256, dev=None), _drawn(RELEASE.manifest_sha256)], None),
    ([_snapshot([0]), _snapshot([1])], None),
    ([_snapshot([0]), _snapshot([1], protocol_dev="2026-12.dev_1")], ["protocol not recorded: 1", "dev_1: 1"]),
])
def test_files_of_one_catalog_pose_the_same_problems_under_one_protocol(tmp_path, files, expected):
    names = [_write(tmp_path / f"m{k}" / "toy" / "choices_000001.pkl", snapshot) for k, snapshot in enumerate(files)]
    # another catalog may well have read another render: a release has one for formulas and one for data
    names.append(_write(tmp_path / "m0" / "koza" / "choices_000001.pkl", _drawn(C, dev="2026-12.dev_1")))
    message = result_checks.mixed_catalogs(result_checks.file_facts(names))
    if expected is None:
        assert message is None
    else:
        assert all(text in message for text in expected) and "toy:" in message and "koza" not in message
        assert all(name in message for name in names[:-1])


def test_table_refuses_files_of_one_catalog_with_other_draws(tmp_path, capsys, tree):
    tree("choices_000001.pkl", _drawn(A))
    other = tree("choices_000008.pkl", _drawn(B, shift=1.0))
    out = tmp_path / "t.csv"
    argv = ["table", "--tree", f"m:1:{tmp_path / 'tree'}", "-o", out, "--engine", ENGINE, "--workers", "1",
            "--cache", tmp_path / "cache"]
    code, _ = _srbf(capsys, *argv)
    assert code.startswith("table: the files of one catalog read other draws") and other in code
    assert "--allow-mixed" in code and not out.exists()
    code, text = _srbf(capsys, *argv, "--allow-mixed")
    assert code == 0 and "WARN the files of one catalog" in text and out.exists()


def test_table_warns_of_files_that_do_not_hold_every_problem(tmp_path, capsys, tree):
    tree("choices_000001.pkl", _snapshot([0, 1, 2]))
    part = tree("choices_000008.pkl", _snapshot([0, 2], shards={"count": 2, "partial": True}))
    short = tree("choices_000064.shard-0-of-2.pkl", _snapshot([0], shard={"index": 0, "count": 2, "problems": 2}))
    code, text = _srbf(capsys, "table", "--tree", f"m:1:{tmp_path / 'tree'}", "-o", tmp_path / "t.csv", "--engine", ENGINE,
                       "--workers", "1", "--cache", tmp_path / "cache")
    assert code == 0 and "WARN 2 result file(s) do not hold every problem of their run" in text
    assert f"{part}: merged from shards that were missing or not finished" in text
    assert f"{short}: 1 of the shard's 2 problems" in text and "choices_000001" not in text.split("WARN", 1)[1]


def test_a_file_from_before_error_classes_holds_none():
    assert result_checks.infra_rows({"prediction_success": [False]}) == 0
    assert result_checks.infra_rows({"error_class": [None, "infra", "method"]}) == 1


def test_a_file_that_cannot_be_read_is_left_to_the_table_to_report(tmp_path):
    whole = _write(tmp_path / "a.pkl", _snapshot([0], infra=[0]))
    half = tmp_path / "b.pkl"
    half.write_bytes((tmp_path / "a.pkl").read_bytes()[:200])
    nowhere = tmp_path / "c.pkl"
    nowhere.symlink_to(tmp_path / "nothing")
    facts = result_checks.file_facts([whole, str(half), str(nowhere), str(tmp_path / "gone.pkl")])
    assert list(facts) == [whole] and facts[whole]["infra"] == 1


def test_a_file_that_changes_while_it_is_read_is_left_out_and_the_facts_name_the_state_they_hold_for(tmp_path, monkeypatch):
    path, cache, real = _write(tmp_path / "a.pkl", _snapshot([0], infra=[0])), str(tmp_path / "cache"), result_checks._facts

    def facts_of(name):
        found = real(name)
        os.utime(name, ns=(10**18, 10**18))
        return found

    monkeypatch.setattr(result_checks, "_facts", facts_of)
    assert result_checks.file_facts([path], cache) == {} and not list(tmp_path.glob("cache/checks/*/*.json"))
    monkeypatch.setattr(result_checks, "_facts", real)
    first, again = (result_checks.file_facts([path], cache)[path] for _ in range(2))
    assert first["state"] == again["state"] == (os.path.getsize(path), 10**18) and first["infra"] == again["infra"] == 1


def test_a_long_list_of_files_is_cut_and_says_so():
    text = result_checks.infra_message({f"f{i:02d}": 1 for i in range(25)} | {"fine": 0})
    assert text.startswith("25 result file(s)") and "  f19: 1 row(s)\n  and 5 more" in text and "fine" not in text


def test_the_cache_before_catalog_keys_is_ignored(tmp_path):
    name = _write(tmp_path / "run.pkl", dict(_snapshot([1]), catalog=["A"]))
    st = os.stat(name)
    key = hashlib.sha256(f"6|{name}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()
    old = tmp_path / "checks" / key[:2] / (key + ".json")
    old.parent.mkdir(parents=True)
    old.write_text('{"problems": [1]}')
    assert result_checks.file_facts([name], str(tmp_path))[name]["problems"] == [("A", 1)]


def test_the_cached_checks_keep_all_shards_and_catalogs_of_every_store(tmp_path):
    from srbf.candidates import CandidateLog, Judgement, candidate_store_path

    names = []
    for stem, catalog in [("a.shard-0-of-2", "A"), ("a.shard-1-of-2", "B"), ("b", "C")]:
        name = _write(tmp_path / (stem + ".pkl"), dict(_snapshot([1]), catalog=[catalog], n_candidates=[1]))
        names.append(name)
        log = CandidateLog(candidate_store_path(name), stem)
        try:
            log.append(1, expressions=["v1"], judgement=Judgement.waiting(1), notation="infix",
                       variables=["v1"], catalog=catalog)
        finally:
            log.close()

    for _ in range(2):   # from the files, then from the JSON cache
        facts = result_checks.file_facts(names, str(tmp_path))
        waiting = result_checks.waiting_message(facts)
        assert "a.candidates: 2 problem(s)" in waiting and "b.candidates: 1 problem(s)" in waiting
        assert result_checks.not_stored_message(facts) is None


def test_a_missing_store_message_names_the_setting_for_a_custom_directory(tmp_path):
    facts = {str(tmp_path / "run.pkl"): {"stored": [0]}}
    assert "runner.candidates" in result_checks.not_stored_message(facts)
