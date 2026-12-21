"""srbf.table: a file that hangs does not hold up the table; the judge's fingerprint names only what judges."""
import csv
import os
import pickle
import time
from pathlib import Path

import numpy as np

from srbf import table
from srbf.table import ResultTree, _judge_job, build_table, judge_dependencies

ENGINE = "acj-4-llm_0.15"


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
    _index, _tree, path, _engine, _progress = job
    tried = path + ".tried"
    if "hang-always" in path or ("hang-once" in path and not os.path.exists(tried)):
        if "hang-once" in path:
            open(tried, "w").close()
        from srbf.table import _mark
        _mark(_progress, "S", _index, path)
        time.sleep(600)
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
    path = job[2]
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
    index, _tree, path, _engine, progress = job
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
