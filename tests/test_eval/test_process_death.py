"""What a row says about a process that died on its problem (``worker_death``): the signal, and whether the system
killed it for memory. The files of the control group are written by the tests; no test makes the system run out."""
import io
import sys
import textwrap

import numpy as np
import pytest
from simplipy import SimpliPyEngine

from srbf import fit_memory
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
    return SimpliPyEngine.load("acj-4-llm_0.15", install=True)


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


@pytest.mark.parametrize("limit, kind", [(None, "method"), (32.0, "infra")])
def test_the_adapter_records_every_death_the_same_way(engine, tmp_path, monkeypatch, limit, kind):
    """The worker itself or a process of its own, and whichever way srbf notices: one record. The kill count the
    system gives is replaced: it rises by one at each look, so every death reads as a kill for memory. Where srbf ends the
    fits that hold too much, someone else did it, and that is no failure of the method."""
    import time

    count = iter(range(100))
    monkeypatch.setattr("srbf.subprocess_adapter.oom_kills", lambda: next(count))
    monkeypatch.setattr(pd, "oom_kills", lambda: next(count))
    monkeypatch.setattr(pd, "memory_limit", lambda: GIB)
    worker = tmp_path / "worker.py"
    worker.write_text(textwrap.dedent(WORKER))
    adapter = SubprocessAdapter(worker=worker, simplipy_engine=engine, max_restarts=1, fit_memory_gib=limit)
    adapter.prepare()
    try:
        answered = adapter.evaluate_sample(_sample("fine")).to_mapping()
        assert answered["prediction_success"] is True and "worker_death" not in answered
        expected = {"exit_code": -9, "signal": 9, "oom_kills": 1, "memory_limit": GIB}
        for eq_id in ("killed", "its process killed"):
            row = adapter.evaluate_sample(_sample(eq_id)).to_mapping()
            assert row["worker_death"] == expected and row["error_class"] == kind, eq_id
            assert "by the system for memory (memory limit 1.0 GiB)." in row["error_detail"], eq_id
            assert ("srbf did not end it" in row["error_detail"]) is (limit is not None), eq_id
            assert "by the system" not in row["error"], eq_id                    # the error text itself stays as it was
        assert adapter.evaluate_sample(_sample("raises")).to_mapping().get("worker_death") is None
        # a worker killed between two problems: srbf notices when it hands over the next one
        assert adapter.evaluate_sample(_sample("dies after its answer")).to_mapping()["prediction_success"] is True
        time.sleep(1.0)
        late = adapter.evaluate_sample(_sample("fine")).to_mapping()
        assert late["prediction_success"] is False and late["worker_death"] == expected
    finally:
        adapter.close()


HOLDS = """
    import errno, mmap, multiprocessing, os, signal, sys, tempfile, time

    MIB = 2 ** 20

    def touch(block):
        for at in range(0, len(block), 4096):
            block[at] = 1

    def hold(size):
        block = bytearray(size)
        touch(block)
        time.sleep(30)

    def write(file, size):
        for _ in range(size // MIB):
            file.write(b"1" * MIB)
        file.flush()
        return file

    def named(**place):
        return tempfile.NamedTemporaryFile(delete=False, **place)

    def fit(x, y, *, x_val, variables, meta, options, state):
        processes, kind = multiprocessing.get_context("fork"), meta["eq_id"]
        if kind == "the worker":
            print("No space left on device", file=sys.stderr, flush=True)      # its output names a full disk: no excuse
            hold(300 * MIB)
        if kind == "its processes":                        # none of them alone is above the limit
            for _ in range(2):
                processes.Process(target=hold, args=(150 * MIB,), daemon=True).start()
            time.sleep(30)
        if kind == "memory and a file":                    # neither alone is above the limit
            write(named(), 150 * MIB).close()
            hold(150 * MIB)
        if kind == "a deleted file":
            file = write(tempfile.TemporaryFile(), 300 * MIB)
            time.sleep(30)
        if kind == "a file elsewhere":                     # outside of the worker's own folder, open
            file = write(named(dir=options["elsewhere"]), 300 * MIB)
            time.sleep(30)
        if kind == "shared":                               # four processes with one block: it counts once
            block = mmap.mmap(-1, 150 * MIB)
            touch(block)
            others = [processes.Process(target=lambda: (sum(block[at] for at in range(0, len(block), 4096)), time.sleep(1.5)))
                      for _ in range(3)]
            [one.start() for one in others]
            [one.join() for one in others]
        if kind == "mapped":                               # the file and its part in memory are the same bytes
            with write(named(), 150 * MIB) as file:
                block = mmap.mmap(file.fileno(), 0)
                touch(block)
                time.sleep(1.5)
        if kind.startswith("leaves"):
            write(named(), 150 * MIB).close()
            time.sleep(1.5)
        if kind == "the disk is full":
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        if kind == "a crash on a full disk":
            print("fatal: No space left on device", file=sys.stderr, flush=True)
            os._exit(1)
        if kind == "killed from outside":
            os.kill(os.getpid(), signal.SIGKILL)
        if kind == "no space for a mapped file":
            os.kill(os.getpid(), signal.SIGBUS)
        return {"expression": "2*x1 - 0.5*x2 + 1"}

    def info(state):
        return {"folder": tempfile.gettempdir()}
"""


@pytest.fixture
def holds(engine, tmp_path, monkeypatch):
    """A worker whose fits may hold 250 MiB, looked at ten times a second, and what srbf saw at each look: the quick sums of
    the memory and the exact ones."""
    import srbf.subprocess_adapter as sa

    monkeypatch.setattr(sa, "_POLL_S", 0.1)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    worker = tmp_path / "worker.py"
    worker.write_text(textwrap.dedent(HOLDS))
    (tmp_path / "elsewhere").mkdir()
    adapter = SubprocessAdapter(worker=worker, simplipy_engine=engine, max_restarts=1, fit_memory_gib=250 / 1024,
                                options={"elsewhere": str(tmp_path / "elsewhere")})
    adapter.quick, adapter.exact = [], []
    for name, seen in (("memory_at_most", adapter.quick), ("memory_of", adapter.exact)):
        def look(*args, real=getattr(sa, name), seen=seen):
            seen.append(real(*args))
            return seen[-1]
        monkeypatch.setattr(sa, name, look)
    adapter.prepare()
    yield adapter
    adapter.close()


LIMIT = 250 * 2 ** 20


@pytest.mark.parametrize("eq_id, memory, files", [
    ("the worker", 300, 0), ("its processes", 300, 0), ("memory and a file", 150, 150), ("a deleted file", 0, 300),
    ("a file elsewhere", 0, 300)])
def test_a_fit_that_holds_more_than_it_may_is_ended_and_fails(holds, monkeypatch, eq_id, memory, files):
    """All its processes count, and its temporary files with them. The row names the limit and what was held; the next
    problem gets a new worker. srbf ends the fit as soon as it is above the limit, so it may hold less than it would have."""
    import time

    recover, running = holds._recover, []
    monkeypatch.setattr(holds, "_recover", lambda why: (running.append(holds._process.alive), recover(why)))
    started = time.monotonic()
    row = holds.evaluate_sample(_sample(eq_id)).to_mapping()
    assert running == [False]                                      # ended at once, not with the next problem's start
    assert time.monotonic() - started < 25
    death = row["worker_death"]
    assert row["prediction_success"] is False and row["error_class"] == "method" and pd.over_memory(death)
    assert death["memory_limit"] == LIMIT < death["memory_held"] + death["files_held"]
    assert death["memory_held"] < (memory + 60) * 2 ** 20 and death["files_held"] < (files + 1) * 2 ** 20
    assert (death["files_held"] > 0) is (files > 0)
    words = (f"{pd.format_bytes(death['memory_held'])} in memory and {pd.format_bytes(death['files_held'])} in temporary "
             f"files, together more than the 250.0 MiB a fit may use")
    assert row["error"] == f"WorkerOverMemory: the fit held {words}"
    assert row["error_detail"].endswith(f"srbf ended the fit: it held {words}.")
    assert holds.evaluate_sample(_sample("fine")).to_mapping()["prediction_success"] is True


def test_every_byte_counts_once(holds):
    """Shared memory once for all its processes, and a file that is mapped into memory as a file alone."""
    for eq_id in ("shared", "mapped"):
        holds.quick.clear(), holds.exact.clear()
        row = holds.evaluate_sample(_sample(eq_id)).to_mapping()
        assert row["prediction_success"] is True and "worker_death" not in row, eq_id
        assert holds.exact, eq_id                                  # the quick sum was above the limit
    assert max(holds.exact) < 100 * 2 ** 20 < max(holds.quick)     # "mapped": what was left was the worker alone


def test_memory_that_was_swapped_out_counts_too(monkeypatch):
    shown = {"/proc/7/status": "VmPeak:\t 90 kB\nVmRSS:\t 40 kB\nRssShmem:\t 20 kB\nVmSwap:\t 8 kB\n",
             "/proc/7/smaps": "10-20 rw-s 00000000 00:01 5 /dev/shm/part\nRss: 40 kB\nPss: 30 kB\nSwap: 8 kB\nSwapPss: 6 kB\n"}
    monkeypatch.setattr(fit_memory, "open", lambda path, **_: io.StringIO(shown[path]), raising=False)
    assert fit_memory.memory_at_most([7]) == 48 * 1024 and fit_memory.memory_of([7], ()) == 36 * 1024
    assert fit_memory.memory_of([7], ("/dev/shm/part",)) == 0


def test_what_an_earlier_fit_left_is_not_charged_to_the_next(holds, tmp_path):
    """Each of them alone is below the limit. Their files lie in a folder of the worker's, in TMPDIR, and go with it."""
    import os

    for at in range(3):
        assert holds.evaluate_sample(_sample(f"leaves {at}")).to_mapping()["prediction_success"] is True, at
    folder = holds.worker_info()["folder"]
    assert len(os.listdir(folder)) == 3 and os.path.dirname(folder) == str(tmp_path)
    holds.close()
    assert not os.path.exists(folder)


def test_the_looks_take_little_of_the_time(holds, monkeypatch):
    """A look that takes long is followed by a long pause, so a fit with many processes isn't slowed down."""
    import time

    import srbf.subprocess_adapter as sa

    real = sa.memory_at_most
    monkeypatch.setattr(sa, "memory_at_most", lambda pids: (time.sleep(0.1), real(pids))[1])
    holds.quick.clear()
    assert holds.evaluate_sample(_sample("leaves 0")).to_mapping()["prediction_success"] is True      # 1.5 s
    assert 1 <= len(holds.quick) <= 2


def test_a_killed_fit_names_its_own_last_look(holds, monkeypatch):
    """Not that of the fit before it."""
    import srbf.subprocess_adapter as sa

    assert holds.evaluate_sample(_sample("leaves 0")).to_mapping()["prediction_success"] is True
    monkeypatch.setattr(sa, "_POLL_S", 20.0)                       # it dies before srbf looks
    row = holds.evaluate_sample(_sample("killed from outside")).to_mapping()
    assert row["error_class"] == "infra" and "srbf had not looked at what the fit holds yet" in row["error_detail"]


@pytest.mark.parametrize("eq_id", ["the disk is full", "a crash on a full disk", "no space for a mapped file"])
def test_a_full_disk_is_no_failure_of_the_method(holds, eq_id):
    row = holds.evaluate_sample(_sample(eq_id)).to_mapping()
    assert row["prediction_success"] is False and row["error_class"] == "infra"


@pytest.mark.parametrize("output, full", [
    ("OSError: [Errno 28] No space left on device: 'a'", True), ("OSError: [Errno 122] Disk quota exceeded", True),
    ("julia: no space left on device", True), ("ValueError: no candidate left", False), ("", False)])
def test_the_words_of_a_full_disk(output, full):
    assert pd.disk_was_full(output) is full


def test_which_files_are_temporary(tmp_path):
    """Everything in the worker's folder, and outside of it what a process writes or has deleted. An input that a process
    only reads is none. A file counts with the space it takes, once."""
    import os

    from srbf.fit_memory import temporary_files, written

    folder, outside = tmp_path / "own", tmp_path / "outside"
    (folder / "below").mkdir(parents=True), outside.mkdir()
    data = outside / "input"
    data.write_bytes(b"1" * 8192)
    before = folder / "before"
    before.write_bytes(b"1" * 8192)
    earlier = temporary_files(str(folder), [os.getpid()])
    (folder / "below" / "file").write_bytes(b"1" * 8192)
    os.link(folder / "below" / "file", folder / "the same file")
    (folder / "link").symlink_to(data)
    with open(folder / "sparse", "wb") as fh:
        fh.truncate(2 ** 30)
    with open(before, "ab") as fh:
        fh.write(b"1" * 4096)
    (outside / "reads").write_bytes(b"1" * 8192)
    with (open(data, "rb"), open(outside / "reads", "rb"), open(outside / "open", "wb") as open_file,
          open(outside / "gone", "wb") as gone):
        for file in (open_file, gone):
            file.write(b"1" * 8192)
            file.flush()
        os.remove(outside / "gone"), os.remove(outside / "reads")
        sizes = written(temporary_files(str(folder), [os.getpid()]), earlier)
    found = {os.path.basename(path): size for path, size in sizes.items() if path.startswith(str(tmp_path))}
    same = {"file", "the same file"} & set(found)
    assert len(same) == 1
    assert {**found, "file": found.pop(same.pop())} == {"file": 8192, "before": 4096, "open": 8192, "gone (deleted)": 8192,
                                                        "reads (deleted)": 8192}


def test_the_report_counts_the_fits_that_held_too_much():
    from srbf.fit_memory import Held
    from srbf.result_report import format_report, report_rows

    rows = {"prediction_success": [False, False, True], "error": ["WorkerOverMemory: ...", "WorkerCrashed: ...", None],
            "error_class": ["method", "infra", None], "error_detail": ["", "", None],
            "worker_death": [pd.over_memory_record(Held(20 * GIB, 13 * GIB), 32 * GIB),
                             {"exit_code": -9, "signal": 9, "oom_kills": 1, "memory_limit": 64 * GIB}, None]}
    lines = format_report(report_rows(rows))
    assert "  1 ended by srbf: the fit held more memory and temporary files than the 32.0 GiB it may use" in lines
    assert "  1 killed by the system for memory, under a memory limit of 64.0 GiB" in lines


@pytest.mark.parametrize("gib, total, initialized, expected", [
    (24.0, 48, True, [(0.5, 0), (0.5, 1)]), (24.0, 24, True, []), (24.0, 8, True, []), (None, 48, True, []), (24.0, 48, False, [])])
def test_pytorch_gets_its_share_of_a_larger_card(monkeypatch, gib, total, initialized, expected):
    import types

    from srbf.worker.runner import limit_card_memory

    asked = []
    cuda = types.SimpleNamespace(is_initialized=lambda: initialized, device_count=lambda: 2,
                                 get_device_properties=lambda card: types.SimpleNamespace(total_memory=total * GIB),
                                 set_per_process_memory_fraction=lambda share, card: asked.append((share, card)))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    limit_card_memory(gib)
    assert asked == expected


def test_a_worker_gets_the_cards_limit_after_its_load(engine, tmp_path):
    """The worker's own PyTorch is set, once the method has loaded onto the card."""
    worker = tmp_path / "worker.py"
    worker.write_text(textwrap.dedent("""
        import sys, types

        asked = []

        def load(options):
            properties = types.SimpleNamespace(total_memory=48 * 2 ** 30)
            cuda = types.SimpleNamespace(is_initialized=lambda: True, device_count=lambda: 1,
                                         get_device_properties=lambda card: properties,
                                         set_per_process_memory_fraction=lambda share, card: asked.append(share))
            sys.modules["torch"] = types.SimpleNamespace(cuda=cuda)

        def info(state):
            return {"asked": asked}

        def fit(x, y, *, x_val, variables, meta, options, state):
            return {"expression": "x1"}
    """))
    for options, expected in (({}, [0.5]), ({"card_memory_gib": 12.0}, [0.25]), ({"card_memory_gib": None}, [])):
        adapter = SubprocessAdapter(worker=worker, simplipy_engine=engine, **options)
        try:
            adapter.prepare()
            assert adapter.worker_info()["asked"] == expected
        finally:
            adapter.close()
