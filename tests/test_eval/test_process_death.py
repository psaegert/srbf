"""What a row says about a process that died on its problem (``worker_death``): the signal, and whether the system
killed it for memory. The files of the control group are written by the tests; no test makes the system run out."""
import textwrap

import numpy as np
import pytest
from simplipy import SimpliPyEngine

from srbf import process_death as pd
from srbf.core import EvaluationSample
from srbf.subprocess_adapter import SubprocessAdapter

GIB = 1 << 30


def _group(mount, path, **files):
    folder = mount / path.strip("/") if path.strip("/") else mount
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (folder / name.replace("__", ".")).write_text(text)


def _proc(tmp_path, text):
    proc = tmp_path / "cgroup"
    proc.write_text(text)
    return proc


def test_the_kill_count_and_the_smallest_limit_of_the_groups_above(tmp_path):
    mount, proc = tmp_path / "fs", _proc(tmp_path, "0::/slurm/job_7/task_0\n")
    _group(mount, "/slurm/job_7", memory__max=f"{8 * GIB}\n", memory__events="oom_kill 9\n")
    _group(mount, "/slurm/job_7/task_0", memory__max="max\n",
           memory__events="low 0\nhigh 0\nmax 41\noom 2\noom_kill 1\noom_group_kill 0\n")
    assert pd.oom_kills(proc, mount) == 1                      # the process's own group, not its parent's
    assert pd.memory_limit(proc, mount) == 8 * GIB


def test_version_1_groups_are_read_too(tmp_path):
    mount = tmp_path / "fs"
    proc = _proc(tmp_path, "12:cpu,cpuacct:/slurm/job_7\n8:memory:/slurm/job_7/task_0\n0::/slurm/job_7/task_0\n")
    _group(mount, "/memory", memory__limit_in_bytes="9223372036854771712\n")
    _group(mount, "/memory/slurm/job_7", memory__limit_in_bytes=f"{4 * GIB}\n")
    _group(mount, "/memory/slurm/job_7/task_0", memory__limit_in_bytes=f"{6 * GIB}\n",
           memory__oom_control="oom_kill_disable 0\nunder_oom 0\noom_kill 3\n")
    assert pd.oom_kills(proc, mount) == 3 and pd.memory_limit(proc, mount) == 4 * GIB


def test_a_container_shows_its_own_group_at_the_root(tmp_path):
    mount = tmp_path / "fs"
    _group(mount, "", memory__max=f"{2 * GIB}\n", memory__events="oom_kill 5\n")
    for line in ("0::/docker/abc\n", "0::/../..\n", "0::/\n"):
        proc = _proc(tmp_path, line)
        assert pd.oom_kills(proc, mount) == 5 and pd.memory_limit(proc, mount) == 2 * GIB


def test_a_system_that_does_not_say_gives_none(tmp_path):
    absent = tmp_path / "absent"
    assert pd.oom_kills(absent, tmp_path) is None and pd.memory_limit(absent, tmp_path) is None
    proc = _proc(tmp_path, "0::/user\n")
    assert pd.oom_kills(proc, tmp_path / "fs") is None and pd.memory_limit(proc, tmp_path / "fs") is None


@pytest.mark.parametrize("exit_code, number", [(-9, 9), (137, 9), (-11, 11), (3, None), (0, None), (255, None)])
def test_the_signal_behind_an_exit_code(exit_code, number):
    assert pd.exit_signal(exit_code) == number


def test_the_notes(monkeypatch):
    monkeypatch.setattr(pd, "memory_limit", lambda: 64 * GIB)
    monkeypatch.setattr(pd, "oom_kills", lambda: 4)
    memory, other = pd.death_record(-9, 3), pd.death_record(-9, 4)
    assert memory == {"exit_code": -9, "signal": 9, "oom_kills": 1, "memory_limit": 64 * GIB}
    assert pd.killed_for_memory(memory) and not pd.killed_for_memory(other)
    assert pd.death_note(memory) == ("The process was killed by signal 9, by the system for memory "
                                     "(memory limit 64.0 GiB).")
    assert "cause unknown (the system counted no kill for memory; memory limit 64.0 GiB)" in pd.death_note(other)
    assert "does not count its kills for memory here" in pd.death_note(pd.death_record(-9, None))
    assert pd.death_note(pd.death_record(-11, 3)) == "The process was killed by signal 11."
    assert pd.death_note(pd.death_record(3, 3)) == "The process ended with exit code 3."


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("acj-4-llm_0.16", install=True)


def _sample(eq_id):
    x = np.random.default_rng(0).uniform(-2.0, 2.0, size=(16, 2))
    y = (2.0 * x[:, 0] - 0.5 * x[:, 1] + 1.0).reshape(-1, 1)
    return EvaluationSample(x_support=x, y_support=y, x_validation=x[:4], y_validation=y[:4],
                            metadata={"eq_id": eq_id, "variables": ["x1", "x2"]})


WORKER = """
    import multiprocessing, os, signal, threading, time

    def die():
        os.kill(os.getpid(), signal.SIGKILL)

    def fit(x, y, *, x_val, variables, meta, options, state):
        if meta["eq_id"] == "killed":
            die()
        if meta["eq_id"] == "its process killed":        # the way GP-GOMEA's, RILS-ROLS's and DSO's workers fit
            child = multiprocessing.get_context("fork").Process(target=die)
            child.start()
            child.join()
            return {"error": "the fit's process ended without a result", "exit_code": child.exitcode}
        if meta["eq_id"] == "raises":
            raise MemoryError("too large")
        if meta["eq_id"] == "dies after its answer":
            threading.Thread(target=lambda: (time.sleep(0.3), die()), daemon=True).start()
        return {"expression": "2*x1 - 0.5*x2 + 1", "exit_code": -9}
"""


def test_the_adapter_records_every_death_the_same_way(engine, tmp_path, monkeypatch):
    """The worker itself or a process of its own, and whichever way srbf notices: one record. The kill count the
    system gives is replaced: it rises by one at each look, so every death reads as a kill for memory."""
    import time

    count = iter(range(100))
    monkeypatch.setattr("srbf.subprocess_adapter.oom_kills", lambda: next(count))
    monkeypatch.setattr(pd, "oom_kills", lambda: next(count))
    monkeypatch.setattr(pd, "memory_limit", lambda: GIB)
    worker = tmp_path / "worker.py"
    worker.write_text(textwrap.dedent(WORKER))
    adapter = SubprocessAdapter(worker=worker, simplipy_engine=engine, max_restarts=1)
    adapter.prepare()
    try:
        answered = adapter.evaluate_sample(_sample("fine")).to_mapping()
        assert answered["prediction_success"] is True and "worker_death" not in answered
        expected = {"exit_code": -9, "signal": 9, "oom_kills": 1, "memory_limit": GIB}
        for eq_id in ("killed", "its process killed"):
            row = adapter.evaluate_sample(_sample(eq_id)).to_mapping()
            assert row["worker_death"] == expected and row["error_class"] == "method", eq_id
            assert row["error_detail"].endswith("by the system for memory (memory limit 1.0 GiB)."), eq_id
            assert "by the system" not in row["error"], eq_id                    # the error text itself stays as it was
        assert adapter.evaluate_sample(_sample("raises")).to_mapping().get("worker_death") is None
        # a worker killed between two problems: srbf notices when it hands over the next one
        assert adapter.evaluate_sample(_sample("dies after its answer")).to_mapping()["prediction_success"] is True
        time.sleep(1.0)
        late = adapter.evaluate_sample(_sample("fine")).to_mapping()
        assert late["prediction_success"] is False and late["worker_death"] == expected
    finally:
        adapter.close()
