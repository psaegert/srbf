"""The method's own values: a worker sends its answer first and what the method's own prediction call gives after it. The
answer is the same whatever the call does. Every test but the first runs a real worker process."""
import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest
from simplipy import SimpliPyEngine

import srbf.subprocess_adapter
from srbf.core import EvaluationSample
from srbf.metrics.numeric import fvu
from srbf.process_death import MethodUnavailable
from srbf.subprocess_adapter import SubprocessAdapter
from srbf.warmup import warmup_sample
from srbf.worker import runner

OWN = {"own_fvu_fit", "own_fvu_val", "own_values_error"}


@pytest.fixture(scope="module")
def engine():
    return SimpliPyEngine.load("acj-4-llm_0.15", install=True)


def _sample(eq_id="toy", n_new=12, noise=None):
    rng = np.random.default_rng(0)
    x, x_val = rng.uniform(-2.0, 2.0, size=(48, 2)), rng.uniform(-2.0, 2.0, size=(n_new, 2))
    y, y_val = ((2.0 * rows[:, 0] - 0.5 * rows[:, 1] + 1.0).reshape(-1, 1) for rows in (x, x_val))
    noisy = None if noise is None else y + rng.normal(0.0, noise, size=y.shape)
    return EvaluationSample(x_support=x, y_support=y, x_validation=x_val, y_validation=y_val, y_support_noisy=noisy,
                            metadata={"eq_id": eq_id, "variables": ["x1", "x2"], "skeleton": ["+", "*", "2", "x1", "x2"]})


def _shifted_error(sample):
    """The FVU of numbers that are 1 too large, on the fitting and on the new points."""
    return [fvu(y, y + 1.0) for y in (sample.y_support, sample.y_validation)]


# Every problem gets the same whole answer; the name of the problem says how the values come and what the call does.
WORKER = '''
    import os, signal, sys, threading, time

    FIRST, CALLS, GONE = {}, [], []

    class Held:
        def __del__(self):
            GONE.append(1)

    def load(options):
        time.sleep(options.get("load_s", 0.0))
        if options.get("starts"):                          # a file with the process number of every worker started
            with open(options["starts"], "a+") as file:
                file.write("%d\\n" % os.getpid())
                file.seek(0)
                FIRST["again"] = 0 < len(file.readlines()) - 1 <= options["fails"]
            if FIRST["again"] and options["why"] == "load":
                threading.Thread(target=time.sleep, args=(3600,)).start()              # it raises and does not go away
                raise RuntimeError("the memory is not free yet")
            if FIRST["again"] and options["why"] == "stopped":
                os.kill(os.getpid(), signal.SIGTERM)
        return options

    def fit(x, y, *, x_val, variables, meta, options, state):
        started = time.perf_counter()
        if FIRST.get("again"):                             # why == "warm-up": the first fit takes the worker down
            os._exit(1)
        if "done" not in FIRST:                            # the first fit of a process compiles
            time.sleep(options.get("cold_s", 0.0))
            FIRST["done"] = True
        how, before = meta["eq_id"], {"calls": len(CALLS), "gone": len(GONE)}
        if how == "crashes in the fit":
            os._exit(1)

        def predict(points):
            CALLS.append(how)
            if how == "raises" or (how == "raises on the new points" and len(points) != len(x)):
                raise ValueError("complex values")
            if how == "no memory":
                raise MemoryError()
            if how == "leaves":
                sys.exit(3)
            if how in ("killed", "killed again"):
                os.kill(os.getpid(), signal.SIGKILL)
            if how == "asked to stop":
                os.kill(os.getpid(), signal.SIGTERM)
            if how == "never returns":
                time.sleep(3600)
            if how == "slow":
                time.sleep(options["slow_s"])
            return [2 * a - 0.5 * b + 2 for a, b in points]                    # 1 more than the formula gives

        def replaces():
            return {"values": predict(x), "extra": {
                "predict_replaced": 3, "own_note": "kept", "fit_time": 99.0, "predicted_constants": [7.0], "n_support": 1,
                "candidate_expressions": ["x1"], "candidate_extras": {}, "prediction_success": False, "error": "no",
                "error_class": "infra", "y_pred": [0.0], "own_fvu_fit": 0.0, "own_values_error": "no", "diagnosis": "other"}}

        own = {"own_values": lambda: predict(x), "own_values_val": lambda: predict(x_val)}
        if how in ("none", "replaces"):
            own = {} if how == "none" else {"own_values": replaces}
        elif how == "lists":
            own = {"own_values": predict(x), "own_values_val": predict(x_val)}
        elif how == "a list and a function":
            own["own_values"] = predict(x)
        elif how == "too large":
            own = {"own_values": lambda: [10 ** 400 for _ in x]}
        elif how == "columns in a list":
            own = {"own_values": lambda: {"values": predict(x), "extra": ["predict_replaced"]}}
        elif how == "gives None":
            own = {"own_values": lambda: None}
        elif how == "holds":
            own = {"own_values": lambda held=Held(): predict(x)}
        elif how == "scored, too large":
            own = {"y_pred": [10 ** 400 for _ in x], "y_pred_val": predict(x_val)}
        elif how == "scored and a function":
            own.update(y_pred=predict(x), y_pred_val=predict(x_val))
        elif how == "misshapen":
            own = {"own_values": predict(x)[1:], "own_values_val": ["1j" for _ in x_val]}
        elif how == "scored":
            own = {"y_pred": predict(x), "y_pred_val": predict(x_val)}
        answer = {"expression": "2*x1 - 0.5*x2 + 1", "candidates": ["x1", "2*x1 - 0.5*x2 + 1"], "constants": [2, -0.5, 1],
                  "candidate_extras": {"rank": [1, 0]}, "extra": {"n_support": len(x), "diagnosis": "fine", "before": before},
                  "fit_time": time.perf_counter() - started, **own}
        if how == "names no answer":
            del answer["expression"]
        return {**answer, "error": "no formula found"} if how == "fails" else answer
'''


@pytest.fixture
def adapter(engine, tmp_path):
    path = tmp_path / "worker.py"
    path.write_text(textwrap.dedent(WORKER))
    made = []

    def start(**settings):
        # no crash or timeout may be survived: a call that spent this budget would end the run
        made.append(SubprocessAdapter(worker=path, simplipy_engine=engine, **{"max_restarts": 0, **settings}))
        made[-1].prepare()
        return made[-1]

    yield start
    for one in made:
        one.close()


def _row(adapter, eq_id, **kwargs):
    return adapter.evaluate_sample(_sample(eq_id, **kwargs)).to_mapping()


def _scored(row):
    """The row without what describes the call, its name and its measured time."""
    return {key: value for key, value in row.items() if key not in OWN | {"eq_id", "fit_time", "before"}}


def test_the_error_of_own_values_is_missing_where_the_fvu_is_undefined():
    """Targets without variance have no FVU, whatever the prediction, and neither has the method's own."""
    from srbf.model_adapters import _record_own_values

    sample, record = _sample(), {}
    sample = EvaluationSample(x_support=sample.x_support, y_support=np.full((48, 1), 2.0), x_validation=sample.x_validation,
                              y_validation=sample.y_validation, metadata={})
    _record_own_values(record, sample, np.full(48, 2.0), sample.y_validation.ravel())
    assert record == {"own_fvu_val": 0.0}


@pytest.mark.parametrize("how", ["lists", "functions"])
def test_own_values_are_recorded_by_their_error_beside_an_unchanged_answer(adapter, how):
    one = adapter()
    without, row = _row(one, "none"), _row(one, how)
    np.testing.assert_equal(_scored(row), _scored(without))
    assert [row["own_fvu_fit"], row["own_fvu_val"]] == _shifted_error(_sample()) and "own_values_error" not in row
    assert row["support_fvu"] < 1e-12 and not OWN & set(without)
    assert "own_fvu_val" not in _row(one, how, n_new=0)


def test_values_that_do_not_match_the_points_are_named_and_change_no_score(adapter):
    one = adapter()
    without, row = _row(one, "none"), _row(one, "misshapen")
    np.testing.assert_equal(_scored(row), _scored(without))
    assert row["own_values_error"].startswith("ValueError: 47 values for 48 points; ValueError: ") and "own_fvu_fit" not in row


def test_the_error_of_values_a_worker_is_scored_by_stands_in_the_same_columns(adapter):
    row = _row(adapter(), "scored")
    assert [row["own_fvu_fit"], row["own_fvu_val"]] == _shifted_error(_sample()) == [row["support_fvu"], row["validation_fvu"]]


@pytest.mark.parametrize("how, reason, starts", [
    ("raises", "ValueError: complex values", 1),
    ("raises on the new points", "ValueError: complex values", 1),
    ("no memory", "MemoryError: ", 1),
    ("leaves", "the worker's process ended in the call. The process ended with exit code 3.", 2),
    ("killed", "the worker's process ended in the call. The process was killed by signal 9", 2),
    ("never returns", "the call did not return within 1 s", 2),
    ("gives None", "the call returned None", 1),
    ("too large", "OverflowError: int too large to convert to float", 1),
    ("columns in a list", "ValueError: dictionary update sequence", 1),
])
def test_a_call_that_fails_costs_no_answer(adapter, monkeypatch, tmp_path, how, reason, starts):
    """It raises, runs out of memory, ends the worker, never returns or gives what cannot be read: the row is the one without
    the call, it says which of these it was, and the next problem is answered. No check of a result file takes the row for a
    failure."""
    from srbf.benchmark import record_error_class
    from srbf.result_checks import infra_rows

    monkeypatch.setattr(srbf.subprocess_adapter, "OWN_VALUES_LIMIT_S", 1.0)
    one = adapter(hang_log=str(tmp_path / "hangs.jsonl"))
    without, row, after = _row(one, "none"), _row(one, how), _row(one, "functions")
    np.testing.assert_equal(_scored(row), _scored(without))
    np.testing.assert_equal(_scored(after), _scored(without))
    assert row["prediction_success"] is True and row["candidate_extras"] == {"rank": [1, 0]} and row["fit_time"] < 0.5
    assert row["own_values_error"].startswith(reason) and "own_fvu_val" not in row
    assert ("own_fvu_fit" in row) == (how in ("raises on the new points", "columns in a list"))
    assert "own_values_error" not in after and after["own_fvu_val"] > 0.0
    assert [event["reason"] for event in one.setup_events] == ["start", "restart after the own values"][:starts]
    record_error_class(row)
    assert row["error_class"] is None and infra_rows({"error_class": [row["error_class"]]}) == 0
    log = tmp_path / "hangs.jsonl"
    assert [json.loads(line)["kind"] for line in log.read_text().splitlines()] == ["own values"] if how == "never returns" \
        else not log.exists()


def test_scored_values_that_are_no_numbers_fail_the_problem_as_the_methods_own_failure(adapter):
    from srbf.benchmark import record_error_class

    row = _row(adapter(), "scored, too large")
    record_error_class(row)
    assert row["prediction_success"] is False and row["error_class"] == "method"
    assert row["error"].startswith("Failed to evaluate worker expression: int too large")
    assert row["own_values_error"].startswith("OverflowError: ") and "own_fvu_fit" not in row and row["own_fvu_val"] > 0.0


def test_the_call_counts_towards_no_time_and_no_limit_of_the_fit(adapter, monkeypatch):
    """It takes longer than a fit may, without using the processor for longer than a fit may."""
    monkeypatch.setattr(srbf.subprocess_adapter, "_POLL_S", 0.2)
    one = adapter(timeout=2.5, hang_after_idle_s=1.0, hang_idle_cpu_s=1.0, options={"slow_s": 2.6})
    row = _row(one, "slow")
    assert row["own_fvu_fit"] > 0.0 and row["own_fvu_val"] > 0.0 and "own_values_error" not in row
    assert row["fit_time"] < 1.0 and row["worker_hangs"] == 0 and one._answered_s[0] < 2.0 and len(one.setup_events) == 1


def test_the_calls_of_one_problem_share_their_limit(adapter, monkeypatch):
    monkeypatch.setattr(srbf.subprocess_adapter, "OWN_VALUES_LIMIT_S", 2.0)
    row = _row(adapter(options={"slow_s": 1.2}), "slow")                                  # each of the two is within it
    assert row["own_fvu_fit"] > 0.0 and "own_fvu_val" not in row
    assert row["own_values_error"] == "the call did not return within 2 s"


def test_the_error_is_that_against_the_targets_without_noise(adapter):
    sample = _sample("lists", noise=0.5)
    row = adapter().evaluate_sample(sample).to_mapping()
    assert [row["own_fvu_fit"], row["own_fvu_val"]] == _shifted_error(sample)


def test_an_answer_srbf_picks_has_no_values_of_the_methods_own(adapter):
    """The worker's values belong to the answer it would have named, which need not be the candidate srbf picks."""
    row = _row(adapter(selection={"mode": "mdl"}), "names no answer")
    assert row["prediction_success"] is True and row["selection"] and not OWN & set(row)


def test_no_function_is_called_for_the_warm_up_problem_or_a_failed_one(adapter):
    one = adapter()
    one.warm_up(warmup_sample())
    one.evaluate_sample(warmup_sample())                     # as the check after failures in a row sends it
    failed, first, second = _row(one, "fails"), _row(one, "functions"), _row(one, "functions")
    assert failed["error"] == "no formula found" and not OWN & set(failed)
    assert [row["before"]["calls"] for row in (failed, first, second)] == [0, 0, 2]


def test_a_function_and_what_it_holds_are_gone_before_the_next_fit(adapter):
    one = adapter()
    assert _row(one, "holds")["own_fvu_fit"] > 0.0 and _row(one, "none")["before"]["gone"] == 1


def test_the_worker_started_again_loads_and_warms_up_before_the_next_clock(adapter):
    one = adapter(options={"load_s": 0.6, "cold_s": 0.6})
    one.warm_up(warmup_sample())
    for how in ("killed", "killed again"):                   # each time a new process
        assert _row(one, how)["fit_time"] < 0.4
    assert _row(one, "functions")["fit_time"] < 0.4
    assert [event["reason"] for event in one.setup_events] == ["start"] + 2 * ["restart after the own values"]
    assert all(event["load_time"] >= 0.6 and event["warmup_fit_time"] >= 0.6 for event in one.setup_events)
    assert max(one._answered_s) < 0.4


def test_the_next_problem_starts_the_new_worker_and_the_last_problem_none(adapter):
    one = adapter()
    python = one.worker_info()["python"]
    _row(one, "killed")
    assert one._process is None and len(one.setup_events) == 1 and one.worker_info()["python"] == python
    one.warm_up(warmup_sample())                             # arms the worker to come
    assert len(one.setup_events) == 1 and "own_values_error" not in _row(one, "functions")
    assert [event.get("warmup_error", "no warm-up") for event in one.setup_events] == ["no warm-up", None]
    _row(one, "killed again")
    one.close()
    assert len(one.setup_events) == 2
    with pytest.raises(RuntimeError, match="prepare must be called"):
        _row(one, "functions")


def test_a_lost_worker_leaves_the_budget_for_crashes_of_the_fit_as_it_is(adapter):
    one = adapter(max_restarts=1)
    assert [_row(one, how)["prediction_success"] for how in ("killed", "crashes in the fit", "functions")] == [True, False, True]
    assert [event["reason"] for event in one.setup_events] == ["start", "restart after the own values", "restart"]


@pytest.mark.parametrize("why, text, events", [("load", "RuntimeError: the memory is not free yet", 2),
                                               ("warm-up", "the warm-up problem took the worker down", 5)])
def test_a_start_that_fails_is_tried_again(adapter, monkeypatch, tmp_path, why, text, events):
    """The last of the four tries succeeds. Whatever a failed one left running has ended before the next."""
    monkeypatch.setattr(srbf.subprocess_adapter, "START_AGAIN_S", (0.1, 0.2, 0.3))
    one = adapter(options={"starts": str(tmp_path / "starts"), "fails": 3, "why": why})
    one.warm_up(warmup_sample())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _row(one, "killed")
        after = _row(one, "functions")
    assert after["prediction_success"] is True and after["own_fvu_val"] > 0.0 and one._restarts == 0
    said = [str(w.message) for w in caught if "next try in" in str(w.message)]
    assert [line.split("next try in ")[1].split(":")[0] for line in said] == ["0.1 s", "0.2 s", "0.3 s"]
    assert all(text in line for line in said)
    assert [event["reason"] for event in one.setup_events] == ["start"] + (events - 1) * ["restart after the own values"]
    *gone, alive = map(int, (tmp_path / "starts").read_text().split())
    assert len(gone) == 4 and one._process._proc.pid == alive
    for pid in gone:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.mark.parametrize("why, starts, text", [("load", 5, "could not be started again in 4 tries.*not free yet"),
                                               ("stopped", 2, "stopped from outside .SIGTERM")])
def test_without_a_new_worker_the_run_stops(adapter, monkeypatch, tmp_path, why, starts, text):
    """After the last try, and at once when somebody outside asks the new worker to stop."""
    monkeypatch.setattr(srbf.subprocess_adapter, "START_AGAIN_S", (0.1, 0.1, 0.1))
    one = adapter(options={"starts": str(tmp_path / "starts"), "fails": 99, "why": why})
    assert _row(one, "killed")["prediction_success"] is True
    for _ in range(2):                                       # and it is not tried again
        with pytest.raises(MethodUnavailable, match="(?s)" + text):
            _row(one, "functions")
        assert len((tmp_path / "starts").read_text().split()) == starts


STOPPED = '''
import sys
import numpy as np
import srbf.subprocess_adapter as adapters
from srbf.core import EvaluationSample

adapters.START_AGAIN_S = (3600.0,)
one = adapters.SubprocessAdapter(worker=sys.argv[1], simplipy_engine=None, options={"starts": sys.argv[2], "fails": 9, "why": "load"})
one.prepare()
x = np.ones((4, 2))
for name in ("killed", "functions"):
    one.evaluate_sample(EvaluationSample(x, x[:, :1], x, x[:, :1], metadata={"eq_id": name, "variables": ["x1", "x2"]}))
'''


def test_a_signal_to_stop_ends_the_pause_before_the_next_try(tmp_path):
    (tmp_path / "worker.py").write_text(textwrap.dedent(WORKER))
    with subprocess.Popen([sys.executable, "-c", STOPPED, str(tmp_path / "worker.py"), str(tmp_path / "starts")],
                          stderr=subprocess.PIPE, text=True) as run:
        try:
            assert any("next try in 3600 s" in line for line in run.stderr)
            run.send_signal(signal.SIGTERM)
            assert run.wait(timeout=20) == -signal.SIGTERM
        finally:
            run.kill()


def test_after_three_losses_in_a_row_the_call_is_not_made_any_more(adapter):
    """A call that comes back, even with an error, starts the count over. Values that come with an answer are recorded all
    the same."""
    one = adapter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for how in ("killed", "leaves", "raises", "killed", "leaves"):
            assert _row(one, how)["own_values_error"].startswith("ValueError" if how == "raises" else "the worker's process")
        assert _row(one, "functions")["own_fvu_val"] > 0.0
        for how in ("killed", "leaves", "killed again"):
            _row(one, how)
        cases = ("functions", "killed", "a list and a function", "scored and a function", "lists", "none", "fails")
        rows = {how: _row(one, how) for how in cases}
    reason = "not called: the call cost the worker on 3 problems in a row, the last time: the worker's process ended in the call."
    for how in ("functions", "killed", "a list and a function", "scored and a function"):
        assert rows[how]["prediction_success"] is True and rows[how]["own_values_error"].startswith(reason)
        assert "own_fvu_val" not in rows[how] and ("own_fvu_fit" in rows[how]) == (how == "a list and a function")
    assert rows["lists"]["own_fvu_val"] > 0.0
    assert not any("own_values_error" in rows[how] for how in ("lists", "none", "fails"))
    assert len(one.setup_events) == 8
    first, last = (str(w.message) for w in caught if "own values" in str(w.message))
    assert first.startswith("worker: ") and "on problem killed (the worker's process ended in the call. The process was k" in first
    assert "3 problems in a row" in last and "not made any more in this run" in last


def test_the_runner_sends_each_message_at_once(monkeypatch, tmp_path):
    """TCP holds a small message back until the one before it is confirmed, unless told otherwise."""
    (tmp_path / "worker.py").write_text("def fit(x, y, **rest):\n    return {}\n")
    opened, connect = [], socket.create_connection
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(runner.socket, "create_connection", lambda *args, **kwargs: opened.append(connect(*args, **kwargs)) or opened[-1])
    monkeypatch.setattr(runner, "serve", lambda *args: opened[-1].getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
    with socket.create_server(("127.0.0.1", 0)) as listener:
        assert runner.main(["runner", "--connect", "127.0.0.1:%d" % listener.getsockname()[1], str(tmp_path / "worker.py")]) != 0


def test_a_worker_without_functions_sends_one_message_and_is_not_waited_for(adapter, monkeypatch):
    def waits(self, timeout):
        raise AssertionError("srbf waited for a message the worker had not announced")

    monkeypatch.setattr(srbf.subprocess_adapter.WorkerProcess, "own_values", waits)
    one = adapter()
    for how in ("none", "lists"):
        assert _row(one, how)["prediction_success"] is True


def test_what_follows_the_answer_adds_columns_and_replaces_nothing(adapter):
    """Beside its values a function may give columns that describe them. A field of the row keeps its value, whatever name
    comes with them."""
    one = adapter()
    without, row = _row(one, "none"), _row(one, "replaces")
    refused = row.pop("worker_extra")
    assert row.pop("predict_replaced") == 3 and row.pop("own_note") == "kept"
    np.testing.assert_equal(_scored(row), _scored(without))
    assert row["fit_time"] < 1.0 and row["own_fvu_fit"] == _shifted_error(_sample())[0] and "own_values_error" not in row
    assert refused["fit_time"] == 99.0 and refused["error"] == "no" and refused["own_fvu_fit"] == 0.0 and len(refused) == 12


def test_a_worker_asked_to_stop_during_the_call_ends_the_run_after_this_answer(adapter):
    one = adapter()
    row = _row(one, "asked to stop")
    assert row["prediction_success"] is True and "killed by signal %d" % signal.SIGTERM in row["own_values_error"]
    with pytest.raises(MethodUnavailable, match="SIGTERM"):
        _row(one, "functions")
