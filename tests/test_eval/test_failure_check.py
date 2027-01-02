"""``runner.check_failures``: problems in a row without an answer are the method's failures when it still answers srbf's
warm-up problem, and a fault of the machine when it does not. A fault stops the run, and none of its rows is kept."""
import pickle
import signal
import textwrap
import time
from types import SimpleNamespace

import numpy as np
import pytest
from simplipy import SimpliPyEngine

from srbf import benchmark
from srbf.benchmark import CHECK_TRIES, Benchmark, MethodUnavailable, _FailureCheck, check_failures_setting
from srbf.core import EvaluationResult, EvaluationSample
from srbf.process_death import WorkerStopped
from srbf.store import ResultStore
from srbf.subprocess_adapter import SubprocessAdapter

META = {"config_provenance": "harness_tuned"}


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("acj-4-llm_0.15", install=True)


def _sample(eq_id: str) -> EvaluationSample:
    x = np.random.default_rng(0).uniform(-2.0, 2.0, size=(16, 2))
    y = (x[:, 0] + x[:, 1]).reshape(-1, 1)
    return EvaluationSample(x_support=x, y_support=y, x_validation=x[:4], y_validation=y[:4],
                            metadata={"eq_id": eq_id, "variables": ["x1", "x2"]})


class _Source:
    def __init__(self, names, first=0):
        self.names, self.first = names, first

    def __iter__(self):
        for row, name in enumerate(self.names, self.first):
            sample = _sample(name)
            sample.metadata["eval_row_index"] = row
            sample.is_placeholder = name == "never given"
            yield sample

    def size_hint(self):
        return len(self.names)


class _Method:
    """Fails every problem named ``hard``, and everything, the warm-up too, once it has been given ``breaks_at``."""

    def __init__(self, breaks_at=None):
        self.breaks_at, self.broken, self.warmups = breaks_at, False, 0

    def evaluate_sample(self, sample):
        record = sample.clone_metadata()
        name = record["eq_id"]
        self.warmups += bool(record.get("warmup"))
        self.broken = self.broken or name == self.breaks_at
        record["prediction_success"] = not self.broken and name != "hard"
        if not record["prediction_success"]:
            record["error"] = "CUDA error: device lost" if self.broken else "no model found"
        return EvaluationResult(record)


class _Rare(_Method):
    """Works, but by chance answers the warm-up problem only every ``every``-th time (never without a number), as a method
    does that tries one random formula per problem. One try takes ``seconds`` on ``clock``."""

    def __init__(self, every=None, clock=None, seconds=0.0):
        super().__init__()
        self.every, self.clock, self.seconds = every, clock, seconds

    def evaluate_sample(self, sample):
        record = super().evaluate_sample(sample).to_mapping()
        if record.get("warmup"):
            if self.clock is not None:
                self.clock[0] += self.seconds
            if self.every is None or self.warmups % self.every:
                record.update(prediction_success=False, error="no formula by chance")
        return EvaluationResult(record)


def _run(names, adapter, out, **kwargs):
    bench = Benchmark(_Source(names), adapter, result_store=ResultStore(),
                      **{"check_failures": True, "candidates": False, **kwargs})
    return bench, lambda: bench.run(progress=False, verbose=False, output_path=str(out), meta=dict(META))


def _saved(path):
    rows = pickle.loads(path.read_bytes())
    return rows["eq_id"], rows["__meta__"]["setup"]["checks"]


def _held_back(path):
    return pickle.loads(path.read_bytes())["__meta__"]["setup"]["rows_held_back"]


def test_a_method_that_never_worked_stops_the_run_after_three_problems(tmp_path):
    out = tmp_path / "run.pkl"
    bench, run = _run(["a", "b", "c", "d", "e"], _Method(breaks_at="a"), out, save_every=1)
    with pytest.raises(MethodUnavailable, match="none of the last 3 problem.*CUDA error: device lost.*continues after row 0"):
        run()
    assert bench.result_store.size == 0 and not out.exists()          # nothing is recorded as the method's failure


def test_a_machine_that_breaks_during_a_run_costs_no_row(tmp_path):
    out = tmp_path / "run.pkl"
    _, run = _run(["a", "hard", "b", "c", "d", "e", "f"], _Method(breaks_at="c"), out)
    with pytest.raises(MethodUnavailable, match="keeps none of the 3 row.*continues after row 3"):
        run()
    names, (check,) = _saved(out)
    assert names == ["a", "hard", "b"]                                 # its own failure before the fault stays
    assert (check["after_unanswered"], check["rows"], check["warmup_error"]) == (3, 6, "CUDA error: device lost")
    assert check["rows_dropped"] == 3 and _held_back(out) == 0


def test_a_fault_in_the_last_problems_is_found_at_the_end(tmp_path):
    out = tmp_path / "run.pkl"
    _, run = _run(["a", "b", "c"], _Method(breaks_at="c"), out)
    with pytest.raises(MethodUnavailable, match="none of the last 1 problem"):
        run()
    assert _saved(out)[0] == ["a", "b"]


def test_a_method_that_fails_hard_problems_keeps_its_failures(tmp_path):
    out = tmp_path / "run.pkl"
    names = ["hard"] * 7 + ["a", "hard", "hard", "b", "hard"]
    method = _Method()
    _, run = _run(names, method, out)
    snapshot = run()
    assert snapshot["eq_id"] == names
    assert [bool(ok) for ok in snapshot["prediction_success"]] == [name != "hard" for name in names]
    checks = _saved(out)[1]
    # after 3 and 6 in a row; two in a row that an answer follows need none; the last row is checked at the end
    assert [(c["after_unanswered"], c["rows"]) for c in checks] == [(3, 3), (6, 6), (1, 12)]
    assert method.warmups == 3 and all(c["warmup_error"] is None and c["rows_dropped"] == 0 for c in checks)
    assert _held_back(out) == 0


def test_a_method_that_answers_one_warm_up_in_three_runs_on_and_keeps_every_row(tmp_path, capsys):
    """With one try the run would stop here, and the next one would draw the three failures again."""
    out = tmp_path / "run.pkl"
    names, method = ["hard"] * 3 + ["a", "b", "hard"], _Rare(every=3)
    _, run = _run(names, method, out)
    snapshot = run()
    assert snapshot["eq_id"] == names
    assert [bool(ok) for ok in snapshot["prediction_success"]] == [False] * 3 + [True] * 2 + [False]
    saved, checks = _saved(out)
    assert saved == names and method.warmups == 6
    assert [(c["tries"], c["rows"], c["rows_dropped"], c["warmup_error"]) for c in checks] == [(3, 3, 0, None), (3, 6, 0, None)]
    log = [line for line in capsys.readouterr().out.splitlines() if "Check after" in line]
    assert log == ["[Benchmark] Check after 3 problem(s) without an answer: warm-up problem answered in 3 tries",
                   "[Benchmark] Check after 1 problem(s) without an answer: warm-up problem answered in 3 tries"]


def test_a_method_that_never_answers_the_warm_up_stops_after_the_last_try(tmp_path, capsys):
    out, method = tmp_path / "run.pkl", _Rare()
    _, run = _run(["a", "hard", "hard", "hard", "b"], method, out)
    with pytest.raises(MethodUnavailable, match=f"nor srbf's warm-up problem in {CHECK_TRIES} tries .no formula by chance"):
        run()
    names, (check,) = _saved(out)
    assert names == ["a"] and method.warmups == CHECK_TRIES == check["tries"] and check["rows_dropped"] == 3
    assert f"warm-up problem not answered in {CHECK_TRIES} tries" in capsys.readouterr().out


@pytest.mark.parametrize("seconds, tries", [(601.0, 1), (250.0, 3)])
def test_no_further_try_starts_after_ten_minutes(tmp_path, monkeypatch, seconds, tries):
    clock = [0.0]
    monkeypatch.setattr(benchmark, "time", SimpleNamespace(**{**vars(time), "monotonic": lambda: clock[0]}))
    method = _Rare(clock=clock, seconds=seconds)
    _, run = _run(["hard"] * 3, method, tmp_path / "run.pkl")
    with pytest.raises(MethodUnavailable, match="in 1 try " if tries == 1 else f"in {tries} tries "):
        run()
    assert method.warmups == tries


def test_a_worker_that_is_gone_is_asked_once(tmp_path):
    class Gone(_Method):
        def evaluate_sample(self, sample):
            if sample.clone_metadata().get("warmup"):
                self.warmups += 1
                raise WorkerStopped("somebody stopped the worker")
            return super().evaluate_sample(sample)

    method = Gone()
    _, run = _run(["hard"] * 3 + ["a"], method, tmp_path / "run.pkl")
    with pytest.raises(MethodUnavailable, match="in 1 try .WorkerStopped: somebody stopped the worker"):
        run()
    assert method.warmups == 1


def test_the_log_names_each_failure_that_is_not_saved_yet(tmp_path, capsys):
    """A run that is killed fits it again, so the log is where a second fit can be counted."""
    bench, run = _run(["a", "hard", "never given", "b", "hard", "hard", "hard", "c"], _Method(), tmp_path / "run.pkl")
    run()
    assert bench.result_store.snapshot()["placeholder"][2]          # a problem the method was not given gets no line
    lines = [line for line in capsys.readouterr().out.splitlines() if "Held back, not saved yet" in line]
    assert len(lines) == 3                               # the third in a row is asked about at once, and confirmed
    assert all("has no answer (method: no model found)" in line for line in lines)


def test_a_save_in_the_middle_leaves_out_the_failures_nothing_confirms(tmp_path):
    """A run that is killed right after a save runs them again."""
    out = tmp_path / "run.pkl"
    seen, held = [], []

    class Watched(_Method):
        def evaluate_sample(self, sample):
            seen.append(_saved(out)[0] if out.exists() else [])
            held.append(_held_back(out) if out.exists() else 0)
            return super().evaluate_sample(sample)

    _, run = _run(["a", "hard", "hard", "b", "c"], Watched(), out, save_every=1)
    run()
    assert seen == [[], ["a"], ["a"], ["a"], ["a", "hard", "hard", "b"]]
    assert held == [0, 0, 1, 2, 0]                                      # and the file says how many it left out


def test_the_checks_of_a_long_row_of_failures_stay_below_a_hundred_problems_apart():
    """A worker's 100 crashes in a row (``max_restarts``) are counted from its last answer, and a check is one."""
    asked = []
    check = _FailureCheck(lambda sample: {"prediction_success": True}, rows=0)
    for row in range(1, 201):
        before = len(check.checks)
        check.row({"prediction_success": False}, row)
        asked += [row] * (len(check.checks) - before)
    assert asked == [3, 6, 12, 24, 48, 96, 144, 192]
    check.row({"prediction_success": False, "placeholder": True}, 201)
    assert check.unanswered == 200                                      # a problem the method was never given


def test_the_check_is_off_unless_the_config_asks_for_it(tmp_path):
    names = ["a", "b", "c", "d"]
    method = _Method(breaks_at="a")
    _, run = _run(names, method, tmp_path / "run.pkl", check_failures=False)
    assert run()["eq_id"] == names and method.warmups == 0
    with pytest.raises(ValueError, match="runner.check_failures is true or false"):
        check_failures_setting("yes")


WORKER = '''
import os


def fit(x, y, *, x_val, variables, meta, options, state):
    if options.get("broken") or meta.get("eq_id") == "hard":
        if options.get("raises"):
            raise RuntimeError("CUDA error: device lost")
        os._exit(3)
    return {"expression": "%s + %s" % (variables[0], variables[1])}
'''


@pytest.mark.parametrize("raises", [False, True], ids=["the worker dies", "the worker reports an error"])
@pytest.mark.parametrize("broken", [False, True], ids=["hard problems", "a broken machine"])
def test_a_worker_on_a_broken_machine_and_one_that_fails_hard_problems(tmp_path, engine, monkeypatch, raises, broken):
    monkeypatch.setattr(benchmark, "CHECK_TRIES", 2)     # a worker that dies is started again for each try
    worker = tmp_path / "worker.py"
    worker.write_text(textwrap.dedent(WORKER))
    adapter = SubprocessAdapter(worker=str(worker), simplipy_engine=engine, max_restarts=100,
                                options={"broken": broken, "raises": raises})
    names = ["hard"] * 4 + ["a"]
    bench, run = _run(names, adapter, tmp_path / "run.pkl")
    if broken:
        with pytest.raises(MethodUnavailable):
            run()
        assert bench.result_store.size == 0
    else:
        snapshot = run()
        assert snapshot["prediction_success"] == [False] * 4 + [True]
        assert snapshot["error_class"][:4] == ["method"] * 4


# --------------------------------------------------------------- a run that stops leaves the rest open
SIGNALLED = '''
import os
import pathlib
import time


def fit(x, y, *, x_val, variables, meta, options, state):
    name, once = meta.get("eq_id"), pathlib.Path(options["once"])
    if name == "slow":
        time.sleep(60)
    if name == "signalled" and not once.exists():      # what `kill <the worker's number>` does, in the middle of the fit
        once.touch()
        if options["fit_process"]:                     # a worker that runs its fits in processes of its own reports it
            return {"error": "the fit's process ended without a result", "exit_code": -options["signal"]}
        os.kill(os.getpid(), options["signal"])
        time.sleep(60)
    return {"expression": "%s + %s" % (variables[0], variables[1])}
'''


def _names(path):
    return pickle.loads(path.read_bytes())["eq_id"]


def _signalled(tmp_path, engine, **kwargs):
    worker = tmp_path / "signalled.py"
    worker.write_text(textwrap.dedent(SIGNALLED))
    options = {"signal": int(signal.SIGTERM), "fit_process": False, "once": str(tmp_path / "once"), **kwargs.pop("options", {})}
    return SubprocessAdapter(worker=str(worker), simplipy_engine=engine, options=options, **kwargs)


@pytest.mark.parametrize("check", [False, True], ids=["no check", "check_failures"])
@pytest.mark.parametrize("fit_process", [False, True], ids=["the worker", "its fit process"])
def test_a_worker_asked_to_stop_stops_the_run_and_its_problem_stays_open(tmp_path, engine, fit_process, check):
    """Somebody outside ends the worker while srbf goes on. That says nothing about the method: the problem gets no row,
    and the same command later continues with it."""
    out, names = tmp_path / "run.pkl", ["a", "b", "signalled", "c"]
    bench, run = _run(names, _signalled(tmp_path, engine, options={"fit_process": fit_process}), out, check_failures=check,
                      save_every=1)
    with pytest.raises(WorkerStopped, match="SIGTERM"):
        run()
    assert _names(out) == ["a", "b"]

    store = ResultStore(pickle.loads(out.read_bytes()))
    again = Benchmark(_Source(names[store.size:]), _signalled(tmp_path, engine, options={"fit_process": fit_process}),
                      result_store=store, candidates=False, check_failures=check)
    snapshot = again.run(progress=False, verbose=False, output_path=str(out), meta=dict(META))
    assert snapshot["eq_id"] == names and all(snapshot["prediction_success"])


COSTLY = '''
import os
import pathlib


def load(options):
    if pathlib.Path(options["busy"]).exists():
        raise RuntimeError("the memory is not free yet")


def fit(x, y, *, x_val, variables, meta, options, state):
    def predict(candidate, points):
        if meta["eq_id"] == "costly" and candidate == options["ends"]:
            if not pathlib.Path(options["busy"] + " once").exists():
                for name in ("", " once"):
                    pathlib.Path(options["busy"] + name).touch()
            os._exit(1)
        return [first + second for first, second in points]

    texts = ["%s + %s" % (variables[0], variables[1])] + list(variables)
    return {"expression": texts[0], "candidates": texts, "predict": predict}
'''


@pytest.mark.parametrize("check", [False, True], ids=["no check", "check_failures"])
@pytest.mark.parametrize("ends", [1, None], ids=["a candidate", "the answer"])
def test_a_run_whose_worker_does_not_come_back_after_a_prediction_keeps_its_rows(tmp_path, engine, monkeypatch, check, ends):
    """The call for the method's own prediction cost the worker, and no new one starts: the next problem gets no row, and the
    same command later continues with it. If the call was for the answer, that has no values. The check then holds its
    row back, because nothing says that the method still works, and the problem is tried again."""
    monkeypatch.setattr("srbf.subprocess_adapter.START_AGAIN_S", (0.1, 0.1, 0.1))
    out, names, worker = tmp_path / "run.pkl", ["a", "costly", "b", "c"], tmp_path / "costly.py"
    worker.write_text(COSTLY)

    def adapter():
        return SubprocessAdapter(worker=str(worker), simplipy_engine=engine, options={"busy": str(tmp_path / "busy"), "ends": ends})

    _, run = _run(names, adapter(), out, check_failures=check, candidates=True)
    with pytest.raises(MethodUnavailable, match="in 4 tries"):
        run()
    held_back = check and ends is None
    assert _names(out) == ["a", "costly"][:1 if held_back else 2]

    (tmp_path / "busy").unlink()
    store = ResultStore(pickle.loads(out.read_bytes()))
    again = Benchmark(_Source(names[store.size:], store.size), adapter(), result_store=store, candidates=True, check_failures=check)
    snapshot = again.run(progress=False, verbose=False, output_path=str(out), meta=dict(META))
    assert snapshot["eq_id"] == names
    assert all(snapshot["prediction_success"])
    if ends is None:
        assert snapshot["prediction_error"][1].startswith("the worker's process ended in the call")
        assert snapshot["validation_fvu"][1] == float("inf") and snapshot["prediction_error"][2] is None
    else:
        assert snapshot["candidates_unpredicted"] == [0, 1, 0, 0] and snapshot["candidates_lost"] == [0, 1, 0, 0]


@pytest.mark.parametrize("number, whose", [(signal.SIGKILL, "infra"), (signal.SIGBUS, "infra"), (signal.SIGSEGV, "method")],
                         ids=["killed", "bus error", "crashed"])
def test_whose_failure_the_signal_that_ended_the_worker_is(tmp_path, engine, number, whose):
    """Signal 9 that srbf didn't send comes from the system or from a person, and signal 7 from a disk that is full or gone:
    the machine's. Signal 11, a bad access, is the method's. Either way the worker is started again and the run goes on."""
    _, run = _run(["a", "signalled", "b"], _signalled(tmp_path, engine, options={"signal": int(number)}), tmp_path / "run.pkl")
    snapshot = run()
    assert snapshot["prediction_success"] == [True, False, True] and snapshot["error_class"][1] == whose


@pytest.mark.parametrize("check", [False, True], ids=["no check", "check_failures"])
def test_a_problem_no_worker_tried_gets_no_row(tmp_path, engine, check):
    """Two timeouts in a row use up ``max_restarts: 1``. Both problems were tried and keep their rows, unless the check
    asks about them first; the ones after them were not."""
    out = tmp_path / "run.pkl"
    adapter = _signalled(tmp_path, engine, timeout=1.0, max_restarts=1)
    _, run = _run(["a", "slow", "slow", "b", "c"], adapter, out, check_failures=check, save_every=1)
    with pytest.raises(MethodUnavailable, match="worker unavailable: given up after 2 crashes or timeouts in a row"):
        run()
    assert _names(out) == (["a"] if check else ["a", "slow", "slow"])
