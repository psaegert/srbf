"""srbf.table: a file that hangs does not hold up the table; the judge's fingerprint names only what judges."""
import csv
import os
import pickle
import signal
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from srbf import table
from srbf.table import (JUDGED_COLUMNS, JudgeJob, ResultTree, _judge_in_parts, _judge_job, build_table, file_state, judge_dependencies,
                        judge_result_file)

ENGINE = "acj-4-llm_0.16"


def _snapshot(n):
    x = np.linspace(0.5, 2.0, 16)
    y = 3.0 * x
    return {
        "eval_row_index": list(range(n)),
        "skeleton": [["+", "x1", "x2"]] * n, "ground_truth_prefix": [["+", "x1", "x2"]] * n,
        "variables": [["v1", "v2"]] * n,
        "predicted_skeleton_prefix": [["+", "x1", "x2"]] * n, "predicted_expression_prefix": [["+", "x1", "x2"]] * n,
        "prediction_success": [True] * n,
        "y": [y.copy() for _ in range(n)], "y_pred": [y.copy() for _ in range(n)],
        "y_val": [y.copy() for _ in range(n)], "y_pred_val": [y.copy() for _ in range(n)],
        "fit_time": [0.25] * n, "n_support": [16] * n,
        "placeholder": [False] * n, "benchmark_eq_id": [f"p{i}" for i in range(n)],
    }


def _write(tmp_path, catalog, name, snapshot):
    d = tmp_path / "tree" / catalog
    d.mkdir(parents=True, exist_ok=True)
    with open(d / name, "wb") as fh:
        pickle.dump(snapshot, fh)
    return str(d / name)


def _hanging_judge(job):
    """The real job, except for a file under a catalog named ``hang-once`` (it hangs the first time it is judged) or
    ``hang-always`` (it hangs every time). Module level, so the pool's worker processes can import it."""
    path = job.path
    tried = path + ".tried"
    if "hang-always" in path or ("hang-once" in path and not os.path.exists(tried)):
        if "hang-once" in path:
            open(tried, "w").close()
        from srbf.table import _mark
        _mark(job.progress, "S", job.number, path)
        time.sleep(600)
    return _judge_job(job)


def _judge_of_a_changed_file(job):
    """The real job, on a file that is another one by the time its worker takes it."""
    os.utime(job.path, ns=(10**18, 10**18))
    return _judge_job(job)


def _slow_start_judge(job):
    """The real job, after 5 s in which nothing is in flight: workers that are slow to start, as on a busy machine."""
    time.sleep(5)
    return _judge_job(job)


def _rows(path):
    with open(path) as fh:
        return list(csv.reader(fh))[1:]


def test_a_file_that_hangs_is_judged_once_more_in_a_fresh_worker(tmp_path):
    _write(tmp_path, "toy", "choices_000001.pkl", _snapshot(2))
    _write(tmp_path, "hang-once", "choices_000001.pkl", _snapshot(3))
    tree = ResultTree("m", 1, str(tmp_path / "tree"))
    out, said = str(tmp_path / "t.csv"), []
    report = build_table([tree], out, engine=ENGINE, workers=2, cache_dir=str(tmp_path / "cache"), stall_timeout=3,
                         log=said.append, _judge=_hanging_judge)
    assert not report.stalled and report.errors == []
    assert report.rows == 5 and len(_rows(out)) == 5
    assert any(m.startswith("RETRY") and "hang-once" in m for m in said)
    assert not any(m.startswith("STALLED") for m in said)


def test_a_file_that_hangs_twice_is_left_out_and_the_rest_is_judged(tmp_path):
    for k in range(3):
        _write(tmp_path, "toy", f"choices_{2 ** k:06d}.pkl", _snapshot(2))
    _write(tmp_path, "hang-always", "choices_000001.pkl", _snapshot(4))
    tree = ResultTree("m", 1, str(tmp_path / "tree"))
    out, said = str(tmp_path / "t.csv"), []
    report = build_table([tree], out, engine=ENGINE, workers=2, cache_dir=str(tmp_path / "cache"), stall_timeout=3,
                         log=said.append, _judge=_hanging_judge)
    assert report.stalled and len(report.errors) == 1 and "hang-always" in report.errors[0]
    assert report.rows == 6 and len(_rows(out)) == 6                    # every other file's rows
    assert [m for m in said if m.startswith("STALLED")] and "hang-always" in [m for m in said if m.startswith("STALLED")][0]


def test_a_pool_that_is_slow_to_start_is_not_stalled(tmp_path):
    # nothing in flight for 5 s with a stall timeout of 3 s: a fresh pool gets POOL_START_GRACE before its first file
    _write(tmp_path, "toy", "choices_000001.pkl", _snapshot(2))
    tree = ResultTree("m", 1, str(tmp_path / "tree"))
    out, said = str(tmp_path / "t.csv"), []
    report = build_table([tree], out, engine=ENGINE, workers=1, cache_dir=str(tmp_path / "cache"), stall_timeout=3,
                         log=said.append, _judge=_slow_start_judge)
    assert not report.stalled and report.errors == [] and report.rows == 2
    assert not any(m.startswith(("STALLED", "RETRY")) for m in said)


def _slow_load_judge(job):
    """The real job, except that for a file under a catalog named ``slow-load`` the worker's engine takes 15 s to load
    (five times the tests' stall_timeout), and under ``hung-load`` it does not load at all. Module level, so the pool's
    worker processes can import it."""
    path = job.path
    load = table._worker_engine
    if "slow-load" in path or "hung-load" in path:
        def slow(name):
            time.sleep(15 if "slow-load" in path else 600)
            return load(name)
        table._worker_engine = slow
    try:
        return table._judge_job(job)
    finally:
        table._worker_engine = load


def _late_answer_judge(job):
    """The real job, except for a file under a catalog named ``late-answer`` or ``lost-answer``: its worker waits until
    every other file is done and the pool has been quiet for longer than the tests' stall_timeout (its engine still
    loading, so it is in flight), judges the file (marked done) and then holds its answer back, 1.5 s for
    ``late-answer`` and 60 s for ``lost-answer``, as a busy machine can between a worker's done mark and its answer
    reaching the pool. Module level, so the pool's worker processes can import it."""
    index, path, progress = job.number, job.path, job.progress
    if "late-answer" not in path and "lost-answer" not in path:
        return _judge_job(job)
    load = table._worker_engine

    def after_the_others(name):
        while True:
            with open(progress) as fh:
                marks = [line.split(" ") for line in fh]
            if any(len(m) > 2 and m[0] == "D" and m[1].isdigit() and int(m[1]) != index for m in marks):
                break
            time.sleep(0.05)
        time.sleep(4)                                      # quiet for longer than stall_timeout=3 since that answer
        return load(name)

    table._worker_engine = after_the_others
    try:
        answer = _judge_job(job)
    finally:
        table._worker_engine = load
    time.sleep(1.5 if "late-answer" in path else 60)
    return answer


def test_a_worker_still_loading_its_engine_keeps_its_file_in_flight(tmp_path):
    # one worker judges its file at once; the other loads its engine for 15 s with a stall timeout of 3 s. The loading
    # worker's file is in flight: the pool is not stalled and both files are judged (2026-12-18, at load 12: a second
    # worker's load outlasted the stall timeout, and its file was left out)
    _write(tmp_path, "toy", "choices_000001.pkl", _snapshot(2))
    _write(tmp_path, "slow-load", "choices_000001.pkl", _snapshot(3))
    tree = ResultTree("m", 1, str(tmp_path / "tree"))
    out, said = str(tmp_path / "t.csv"), []
    report = build_table([tree], out, engine=ENGINE, workers=2, cache_dir=str(tmp_path / "cache"), stall_timeout=3,
                         log=said.append, _judge=_slow_load_judge)
    assert not report.stalled and report.errors == []
    assert report.rows == 5 and len(_rows(out)) == 5
    assert not any(m.startswith(("STALLED", "RETRY")) for m in said)


def test_a_file_marked_done_whose_answer_is_on_its_way_keeps_the_pool_alive(tmp_path):
    # the late file's done mark is written 4 s after the last answer (stall_timeout 3 s) and its answer reaches the pool
    # 1.5 s later; in between it is neither loading nor being judged. Its done mark is a finish: the pool is not stalled
    # and both files are judged (2026-12-21, CI: a 3 s stall_timeout fired in that window and the file was left out)
    _write(tmp_path, "toy", "choices_000001.pkl", _snapshot(2))
    _write(tmp_path, "late-answer", "choices_000001.pkl", _snapshot(3))
    tree = ResultTree("m", 1, str(tmp_path / "tree"))
    out, said = str(tmp_path / "t.csv"), []
    report = build_table([tree], out, engine=ENGINE, workers=2, cache_dir=str(tmp_path / "cache"), stall_timeout=3,
                         log=said.append, _judge=_late_answer_judge)
    assert not report.stalled and report.errors == []
    assert report.rows == 5 and len(_rows(out)) == 5
    assert not any(m.startswith(("STALLED", "RETRY")) for m in said)


def test_a_file_marked_done_whose_answer_does_not_come_stalls_the_pool(tmp_path):
    # the done mark counts as a finish, not as in flight: an answer that does not reach the pool stalls it
    # stall_timeout after the mark (here 60 s before the answer would come), and the file is named in the errors
    _write(tmp_path, "toy", "choices_000001.pkl", _snapshot(2))
    lost = _write(tmp_path, "lost-answer", "choices_000001.pkl", _snapshot(3))
    tree = ResultTree("m", 1, str(tmp_path / "tree"))
    out, said = str(tmp_path / "t.csv"), []
    report = build_table([tree], out, engine=ENGINE, workers=2, cache_dir=str(tmp_path / "cache"), stall_timeout=3,
                         log=said.append, _judge=_late_answer_judge)
    assert report.stalled and report.rows == 2 and len(_rows(out)) == 2
    assert len(report.errors) == 1 and report.errors[0].startswith(lost + ": not judged: the pool stalled")
    assert any(m.startswith("STALLED after") for m in said)


def test_every_file_a_stalled_pool_leaves_out_is_named_in_the_errors(tmp_path, monkeypatch):
    # a worker whose engine never loads: its file is in flight for POOL_START_GRACE (here 20 s), then the pool counts
    # as stalled and the file is left out, named in the report's errors, not only counted in the log
    monkeypatch.setattr(table, "POOL_START_GRACE", 20.0)
    _write(tmp_path, "toy", "choices_000001.pkl", _snapshot(2))
    hung = _write(tmp_path, "hung-load", "choices_000001.pkl", _snapshot(3))
    tree = ResultTree("m", 1, str(tmp_path / "tree"))
    out, said = str(tmp_path / "t.csv"), []
    report = build_table([tree], out, engine=ENGINE, workers=2, cache_dir=str(tmp_path / "cache"), stall_timeout=3,
                         log=said.append, _judge=_slow_load_judge)
    assert report.stalled and report.rows == 2 and len(_rows(out)) == 2
    assert len(report.errors) == 1 and report.errors[0].startswith(hung + ": not judged: the pool stalled")
    assert any(m.startswith("STALLED after") for m in said)


def _judge_with_a_bad_problem(job):
    """The real job, except for problem ``p70``: under a catalog named ``hang`` it never finishes, and under ``killed`` the
    first worker that reaches it is killed, under ``deadly`` every worker (``<file>.cured`` ends the first). Under ``slow`` every part takes 2 s longer. The rows of each part that was
    judged are written to ``<file>.judged``. Module level, so the pool's worker processes can import it."""
    judge = table._judge_rows

    def bad(snap, path, **settings):
        if "hang" in path and "p70" in snap["benchmark_eq_id"] and not os.path.exists(path + ".cured"):
            time.sleep(600)
        if "killed" in path and "p70" in snap["benchmark_eq_id"] and not os.path.exists(path + ".tried"):
            open(path + ".tried", "w").close()
            os.kill(os.getpid(), signal.SIGKILL)
        if "deadly" in path and "p70" in snap["benchmark_eq_id"]:
            os.kill(os.getpid(), signal.SIGKILL)
        if "slow" in path:
            time.sleep(2)
        rows = judge(snap, path, **settings)
        with open(path + ".judged", "a") as fh:
            fh.write(" ".join(map(str, snap["eval_row_index"])) + "\n")
        return rows

    table._judge_rows = bad
    try:
        return _judge_job(job)
    finally:
        table._judge_rows = judge


def _judged(path):
    with open(path + ".judged") as fh:
        return [int(row) for line in fh for row in line.split()]


def _rows_of(path):
    return [int(row[table.COLUMNS.index("row")]) for row in _rows(path)]


def test_a_problem_that_never_finishes_is_left_out_alone(tmp_path):
    path = _write(tmp_path, "hang", "choices_000001.pkl", _snapshot(140))
    _write(tmp_path, "toy", "choices_000001.pkl", _snapshot(2))
    tree, cache = ResultTree("m", 1, str(tmp_path / "tree")), str(tmp_path / "cache")
    out, said = str(tmp_path / "t.csv"), []
    report = build_table([tree], out, engine=ENGINE, workers=2, cache_dir=cache, stall_timeout=4,
                         log=said.append, _judge=_judge_with_a_bad_problem)
    assert report.stalled and report.errors == [f"{path}: row 70 (p70) did not finish in 4s, twice"]
    assert report.missing == {"m": {table.NEVER_FINISHED: 1}}
    assert said[-2:] == ["MISSING from the table: 1 problem(s): 1 never finished", "MISSING m: 1 problem(s): 1 never finished"]
    assert _rows_of(out) == [row for row in range(140) if row != 70] + [0, 1]
    assert sorted(_judged(path)) == [row for row in range(140) if row != 70]              # each of them once

    # the next call finds the others stored and judges the missing one; the table is the one a whole file gives
    os.remove(path + ".judged")
    open(path + ".cured", "w").close()
    again = build_table([tree], out, engine=ENGINE, workers=2, cache_dir=cache, log=None, _judge=_judge_with_a_bad_problem)
    assert not again.stalled and again.errors == [] and again.missing == {} and _judged(path) == [70]
    whole = str(tmp_path / "whole.csv")
    build_table([tree], whole, engine=ENGINE, workers=1, log=None)
    assert _rows(out) == _rows(whole) and _rows_of(out) == [*range(140), 0, 1]
    assert os.listdir(os.path.join(cache, "parts")) == []                                 # a complete file has no parts
    assert not [name for name in os.listdir(tmp_path) if name.startswith(".srbf-table-")]


def test_a_file_that_changes_while_it_waits_to_be_judged_is_left_out(tmp_path):
    path, other = (_write(tmp_path, "toy", f"choices_00000{i}.pkl", _snapshot(2)) for i in (1, 2))
    tree, cache, out = ResultTree("m", 1, str(tmp_path / "tree")), str(tmp_path / "cache"), str(tmp_path / "t.csv")
    checked = [(tree, file, file_state(file)) for file in (path, other)]
    report = build_table([tree], out, engine=ENGINE, workers=1, cache_dir=cache, log=None, checked=checked,
                         _judge=_judge_of_a_changed_file)
    assert report.rows == 0 and report.missing == {"m": {table.WHOLE_FILE: 2}} and len(report.errors) == 2
    assert all("the file has changed since it was checked, so it is not counted" in error for error in report.errors)
    # the files as they are now, checked again; one of them is in the cache when it changes once more
    checked = [(tree, file, file_state(file)) for file in (path, other)]
    assert build_table([tree], out, engine=ENGINE, workers=1, cache_dir=cache, log=None, checked=checked).rows == 4
    os.utime(other)
    report = build_table([tree], out, engine=ENGINE, workers=1, cache_dir=cache, log=None, checked=checked)
    assert report.rows == 2 and report.from_cache == 1 and [error.split(":")[0] for error in report.errors] == [other]


def test_a_file_that_is_gone_is_named_and_stops_no_table(tmp_path):
    path, other = (_write(tmp_path, "toy", f"choices_00000{i}.pkl", _snapshot(2)) for i in (1, 2))
    trees, out = [ResultTree("m", 1, str(tmp_path / "tree")), ResultTree("n", 1, str(tmp_path / "other"))], str(tmp_path / "t.csv")
    checked = [(trees[0], file, file_state(file)) for file in (path, other)]
    os.remove(other)
    report = build_table(trees, out, engine=ENGINE, workers=1, log=None, checked=checked)
    assert report.rows == 2 and report.missing == {"m": {table.WHOLE_FILE: 1}} and report.files == 2
    assert len(report.errors) == 1 and report.errors[0].startswith(f"{other}: the file is not there any more, so it is not counted")
    os.symlink("nothing", other)                                         # listed, and there is no file; nothing was checked here
    report = build_table(trees, out, engine=ENGINE, workers=1, log=None)
    assert report.rows == 2 and report.missing == {"m": {table.WHOLE_FILE: 1}} and "not there any more" in report.errors[0]
    # the list that was checked is the table's: a file that has come since is in the next one
    report = build_table(trees, out, engine=ENGINE, workers=1, log=None, checked=checked[1:])
    assert report.rows == 0 and report.files == 1 and len(report.errors) == 1


def test_a_file_that_moves_on_is_not_stopped_however_long_it_takes(tmp_path):
    _write(tmp_path, "slow", "choices_000001.pkl", _snapshot(4 * table.PART_ROWS))        # 4 parts of 2 s and more
    said = []
    report = build_table([ResultTree("m", 1, str(tmp_path / "tree"))], str(tmp_path / "t.csv"), engine=ENGINE, workers=1,
                         stall_timeout=6, log=said.append, _judge=_judge_with_a_bad_problem)
    assert not report.stalled and report.errors == [] and report.rows == 4 * table.PART_ROWS and report.seconds > 8
    assert not any(m.startswith(("STALLED", "RETRY")) for m in said)


def test_the_problems_of_a_killed_worker_are_judged_again(tmp_path):
    path = _write(tmp_path, "killed", "choices_000001.pkl", _snapshot(140))
    out = str(tmp_path / "t.csv")
    report = build_table([ResultTree("m", 1, str(tmp_path / "tree"))], out, engine=ENGINE, workers=2,
                         cache_dir=str(tmp_path / "cache"), stall_timeout=60, log=None, _judge=_judge_with_a_bad_problem)
    assert os.path.exists(path + ".tried") and not report.stalled and report.errors == [] and report.missing == {}
    assert _rows_of(out) == list(range(140)) and sorted(_judged(path)) == list(range(140))


def test_a_problem_that_kills_every_worker_is_left_out_alone(tmp_path):
    # found by the worker's process number, not by the stall timeout (a minute here)
    path, out = _write(tmp_path, "deadly", "choices_000001.pkl", _snapshot(140)), str(tmp_path / "t.csv")
    report = build_table([ResultTree("m", 1, str(tmp_path / "tree"))], out, engine=ENGINE, workers=2,
                         stall_timeout=60, log=None, _judge=_judge_with_a_bad_problem)
    assert report.errors == [f"{path}: row 70 (p70) was left out: its worker died when it was judged alone"]
    assert report.missing == {"m": {table.WORKER_DIED: 1}} and _rows_of(out) == [row for row in range(140) if row != 70]


def test_a_problem_that_raises_an_error_is_left_out_alone_and_the_command_fails(tmp_path, capsys):
    """One problem of a file cannot be judged (its data are text): the table has every other row, the command names the
    problem and what is missing, and ends with exit code 1. A file of which no problem can be judged, and one that is
    not a result file, are reported as such."""
    from srbf import __main__ as cli

    snapshot = _snapshot(140)
    snapshot["y"][70] = "text"
    path, out = _write(tmp_path, "toy", "choices_000001.pkl", snapshot), str(tmp_path / "t.csv")
    argv = ["table", "--tree", f"m:1:{tmp_path / 'tree'}", "-o", out, "--engine", ENGINE, "--workers", "1",
            "--cache", str(tmp_path / "cache"), "--lenient-metadata"]
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    partial = f"{out}.incomplete"
    assert stop.value.code == 1 and _rows_of(partial) == [row for row in range(140) if row != 70] and not os.path.exists(out)
    said = capsys.readouterr().out.splitlines()
    assert f"ERR {path}: row 70 (p70) raised ValueError: could not convert string to float: 'text'" in said
    assert said[-3:-1] == ["MISSING from the table: 1 problem(s): 1 raised an error", "MISSING m: 1 problem(s): 1 raised an error"]
    assert said[-1].startswith(f"INCOMPLETE: the table is in {partial}, not in {out}.")

    snapshot["y"] = ["text"] * 140
    _write(tmp_path, "none", "choices_000001.pkl", snapshot)
    broken = _write(tmp_path, "toy", "choices_000008.pkl", None)
    with open(broken, "wb") as fh:
        fh.write(b"cut off")
    report = build_table([ResultTree("m", 1, str(tmp_path / "tree"))], out, engine=ENGINE, workers=1, log=None)
    assert report.rows == 139 and report.missing == {"m": {table.RAISED: 141, table.WHOLE_FILE: 1}}
    assert len(report.errors) == 3 and any("each of its 140 problems raised an error" in e for e in report.errors)
    assert any(f"{broken}: ValueError: the file cannot be read" in e and "still writing it" in e for e in report.errors)

    snapshot["y"] = _snapshot(140)["y"]                                                   # a complete tree
    for old in (broken, _write(tmp_path, "none", "choices_000001.pkl", snapshot)):
        os.remove(old)
    _write(tmp_path, "toy", "choices_000001.pkl", snapshot)
    capsys.readouterr()
    cli.main(argv)
    said = capsys.readouterr().out
    assert _rows_of(out) == list(range(140)) and "MISSING" not in said and "INCOMPLETE" not in said


def test_a_table_with_missing_problems_takes_its_name_only_when_told_to(tmp_path, capsys):
    """Without --allow-missing the table goes to OUT.incomplete; a table an earlier call left at OUT stays as it is and is
    named with its date on the last line. With the switch it goes to OUT, still with exit code 1. A complete table takes
    the name and leaves no OUT.incomplete behind."""
    from srbf import __main__ as cli

    snapshot = _snapshot(70)
    good = list(snapshot["y"])
    snapshot["y"][5] = "text"
    _write(tmp_path, "toy", "choices_000001.pkl", snapshot)
    out = tmp_path / "t.csv"
    partial = tmp_path / "t.csv.incomplete"
    out.write_text("an older table")
    os.utime(out, (1_700_000_000, 1_700_000_000))
    argv = ["table", "--tree", f"m:1:{tmp_path / 'tree'}", "-o", str(out), "--engine", ENGINE, "--workers", "1", "--lenient-metadata"]
    without_5 = [row for row in range(70) if row != 5]

    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    date = datetime.fromtimestamp(1_700_000_000).isoformat(" ", "seconds")
    assert stop.value.code == 1 and out.read_text() == "an older table" and _rows_of(str(partial)) == without_5
    assert capsys.readouterr().out.splitlines()[-1] == f"OLD TABLE: {out} is from an earlier call ({date}) and was not changed"

    with pytest.raises(SystemExit) as stop:
        cli.main([*argv, "--allow-missing"])
    assert stop.value.code == 1 and _rows_of(str(out)) == without_5 and not partial.exists()
    assert capsys.readouterr().out.splitlines()[-1] == f"INCOMPLETE: {out} lacks the problems above (--allow-missing)"

    with pytest.raises(SystemExit):
        cli.main(argv)
    assert partial.exists()
    snapshot["y"] = good
    _write(tmp_path, "toy", "choices_000001.pkl", snapshot)
    cli.main(argv)
    assert _rows_of(str(out)) == list(range(70)) and not partial.exists()


def test_what_is_missing_is_said_for_each_method():
    lines = table.missing_lines({"b": {table.RAISED: 2, table.NEVER_FINISHED: 1}, "a": {table.WHOLE_FILE: 3},
                                 "c": {table.WORKER_DIED: 4, table.WHOLE_FILE: 1}})
    assert lines == ["MISSING from the table: 7 problem(s): 1 never finished, 2 raised an error, 4 worker died; all problems of 4 file(s)",
                     "MISSING a: all problems of 3 file(s)", "MISSING b: 3 problem(s): 1 never finished, 2 raised an error",
                     "MISSING c: 4 problem(s): 4 worker died; all problems of 1 file(s)"]
    assert table.missing_lines({}) == []


def test_stored_parts_are_read_for_the_same_judge_and_the_same_file_only(tmp_path, monkeypatch):
    path = _write(tmp_path, "toy", "choices_000001.pkl", _snapshot(140))
    calls = []

    def judge(snap, _path, **_settings):
        calls.append(len(snap["eval_row_index"]))
        return [[eq_id] * len(JUDGED_COLUMNS) for eq_id in snap["benchmark_eq_id"]]

    monkeypatch.setattr(table, "_judge_rows", judge)
    job = JudgeJob(0, ResultTree("m", 1, str(tmp_path / "tree")), path, ENGINE, None, str(tmp_path / "parts"), "a" * 16)

    def judged(job):
        calls.clear()
        rows = [row[0] for row in _judge_in_parts(job, None)[0]]
        return rows, list(calls)

    expected, all_parts = [f"p{i}" for i in range(140)], [64, 64, 12]
    assert judged(job) == (expected, all_parts)
    assert judged(job) == (expected, [])                                                  # every part is stored
    (part,) = (tmp_path / "parts").glob("*/64-128.pkl")
    part.write_bytes(b"cut off")
    assert judged(job) == (expected, [64])                                                # a damaged part again
    assert judged(job._replace(fingerprint="b" * 16)) == (expected, all_parts)            # another judge
    assert judged(job._replace(tree=ResultTree("m", 2, job.tree.path))) == (expected, all_parts)     # another draw
    changed = _snapshot(140)
    changed["benchmark_eq_id"] = [f"q{i}" for i in range(140)]
    _write(tmp_path, "toy", "choices_000001.pkl", changed)
    assert judged(job) == ([f"q{i}" for i in range(140)], all_parts)                      # another content


def test_a_file_judged_in_parts_has_the_rows_of_the_whole_file(tmp_path):
    snap = _snapshot(140)
    for i in range(0, 140, 7):                                                            # failed problems in between
        snap["prediction_success"][i], snap["placeholder"][i] = False, True
        for key in ("predicted_skeleton_prefix", "predicted_expression_prefix", "y_pred", "y_pred_val"):
            snap[key][i] = None
    for i in (i for i in range(3, 140, 5) if snap["prediction_success"][i]):
        snap["predicted_expression_prefix"][i] = ["sin", "*", f"{i}.5", "x1"]
        snap["predicted_skeleton_prefix"][i] = ["sin", "*", "<constant>", "x1"]
        snap["y_pred"][i] = snap["y_pred"][i] + i
    for i in (i for i in range(5, 140, 20) if snap["prediction_success"][i]):              # answers with an empty formula
        snap["predicted_expression_prefix"][i], snap["predicted_skeleton_prefix"][i] = [], []
    path = _write(tmp_path, "toy", "choices_000001.pkl", snap)
    engine = table._worker_engine(ENGINE)
    parts, raised = _judge_in_parts(JudgeJob(0, ResultTree("m", 1, str(tmp_path / "tree")), path, ENGINE, None), engine)
    assert raised == {} and parts == judge_result_file(path, method="m", engine=engine) and len({tuple(row) for row in parts}) == 140


def test_the_rows_keep_the_files_order_whatever_order_they_finish_in(tmp_path):
    for k in range(5):
        _write(tmp_path, f"c{k}", "choices_000001.pkl", _snapshot(k + 1))
    tree = ResultTree("m", 1, str(tmp_path / "tree"))
    a, b = str(tmp_path / "a.csv"), str(tmp_path / "b.csv")
    build_table([tree], a, engine=ENGINE, workers=3, log=None)
    build_table([tree], b, engine=ENGINE, workers=1, cache_dir=str(tmp_path / "cache"), log=None)
    assert _rows(a) == _rows(b) and len(_rows(a)) == 15


def _module(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def test_the_fingerprint_follows_the_judges_imports_only(tmp_path):
    """The judge's sources are the modules srbf.table reaches through its imports, at any depth and inside functions;
    the package __init__ that re-exports everything, the workers and the rung names are not among them."""
    root = tmp_path / "srbf"
    _module(root, "__init__.py", "from srbf.report import r\nfrom srbf.a import f\n")
    _module(root, "table.py", "import srbf\nimport numpy as np\nfrom srbf.rungs import RUNGS\n\n"
                              "def judge():\n    from srbf.a import f\n    return f()\n")
    _module(root, "a.py", "import editdistance\nfrom . import b\n\ndef f():\n    return b.g()\n")
    _module(root, "b.py", "import os\n\ndef g():\n    return os.sep\n")
    _module(root, "report.py", "from srbf.c import h\n")
    _module(root, "c.py", "import matplotlib\n")
    _module(root, "rungs.py", "RUNGS = ()\n")
    _module(root, "worker/__init__.py", "")
    _module(root, "worker/runner.py", "import torch\n")
    sources, libraries = judge_dependencies(root)
    assert sorted(p.relative_to(root).as_posix() for p in sources) == ["a.py", "b.py", "table.py"]
    assert libraries == ["editdistance", "numpy", "sympy"]
