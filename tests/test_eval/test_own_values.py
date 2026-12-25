"""The method's own values: a worker sends its answer first and what the method's own prediction call gives after it. The
answer is the same whatever the call does. Every test but the first runs a real worker process."""
import json
import signal
import socket
import sys
import textwrap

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


def _sample(eq_id="toy", n_new=12):
    rng = np.random.default_rng(0)
    x, x_val = rng.uniform(-2.0, 2.0, size=(48, 2)), rng.uniform(-2.0, 2.0, size=(n_new, 2))
    y, y_val = ((2.0 * rows[:, 0] - 0.5 * rows[:, 1] + 1.0).reshape(-1, 1) for rows in (x, x_val))
    return EvaluationSample(x_support=x, y_support=y, x_validation=x_val, y_validation=y_val,
                            metadata={"eq_id": eq_id, "variables": ["x1", "x2"], "skeleton": ["+", "*", "2", "x1", "x2"]})


def _shifted_error(sample):
    """The FVU of numbers that are 1 too large, on the fitting and on the new points."""
    return [fvu(y, y + 1.0) for y in (sample.y_support, sample.y_validation)]


# Every problem gets the same whole answer; the name of the problem says how the values come and what the call does.
WORKER = '''
    import os, signal, sys, time

    FIRST = {}

    def load(options):
        time.sleep(options.get("load_s", 0.0))
        return options

    def fit(x, y, *, x_val, variables, meta, options, state):
        started = time.perf_counter()
        if not FIRST:                                      # the first fit of a process compiles
            time.sleep(options.get("cold_s", 0.0))
            FIRST["done"] = True
        how = meta["eq_id"]

        def predict(points):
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
        elif how == "misshapen":
            own = {"own_values": predict(x)[1:], "own_values_val": ["1j" for _ in x_val]}
        elif how == "scored":
            own = {"y_pred": predict(x), "y_pred_val": predict(x_val)}
        return {"expression": "2*x1 - 0.5*x2 + 1", "candidates": ["x1", "2*x1 - 0.5*x2 + 1"], "constants": [2, -0.5, 1],
                "candidate_extras": {"rank": [1, 0]}, "extra": {"n_support": len(x), "diagnosis": "fine"},
                "fit_time": time.perf_counter() - started, **own}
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
    return {key: value for key, value in row.items() if key not in OWN | {"eq_id", "fit_time"}}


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
])
def test_a_call_that_fails_costs_no_answer(adapter, monkeypatch, tmp_path, how, reason, starts):
    """It raises, runs out of memory, ends the worker or never returns: the row is the one without the call, it says which
    of these it was, and the next problem is answered. No check of a result file takes the row for a failure."""
    from srbf.benchmark import record_error_class
    from srbf.result_checks import infra_rows

    monkeypatch.setattr(srbf.subprocess_adapter, "OWN_VALUES_LIMIT_S", 1.0)
    one = adapter(hang_log=str(tmp_path / "hangs.jsonl"))
    without, row, after = _row(one, "none"), _row(one, how), _row(one, "functions")
    np.testing.assert_equal(_scored(row), _scored(without))
    np.testing.assert_equal(_scored(after), _scored(without))
    assert row["prediction_success"] is True and row["candidate_extras"] == {"rank": [1, 0]} and row["fit_time"] < 0.5
    assert row["own_values_error"].startswith(reason) and "own_fvu_val" not in row
    assert ("own_fvu_fit" in row) == (how == "raises on the new points")
    assert "own_values_error" not in after and after["own_fvu_val"] > 0.0
    assert [event["reason"] for event in one.setup_events] == ["start", "restart after the own values"][:starts]
    record_error_class(row)
    assert row["error_class"] is None and infra_rows({"error_class": [row["error_class"]]}) == 0
    log = tmp_path / "hangs.jsonl"
    assert [json.loads(line)["kind"] for line in log.read_text().splitlines()] == ["own values"] if how == "never returns" \
        else not log.exists()


def test_the_call_counts_towards_no_time_and_no_limit_of_the_fit(adapter):
    """It takes longer than a fit may, without using the processor for longer than a fit may."""
    one = adapter(timeout=2.5, hang_after_idle_s=2.0, hang_idle_cpu_s=1.0, options={"slow_s": 2.6})
    row = _row(one, "slow")
    assert row["own_fvu_fit"] > 0.0 and row["own_fvu_val"] > 0.0 and "own_values_error" not in row
    assert row["fit_time"] < 1.0 and row["worker_hangs"] == 0 and one._answered_s[0] < 2.0 and len(one.setup_events) == 1


def test_the_worker_started_again_loads_and_warms_up_before_the_next_clock(adapter):
    one = adapter(options={"load_s": 0.6, "cold_s": 0.6})
    one.warm_up(warmup_sample())
    for how in ("killed", "killed again"):                   # each time a new process
        assert _row(one, how)["fit_time"] < 0.4
    assert _row(one, "functions")["fit_time"] < 0.4
    assert [event["reason"] for event in one.setup_events] == ["start"] + 2 * ["restart after the own values"]
    assert all(event["load_time"] >= 0.6 and event["warmup_fit_time"] >= 0.6 for event in one.setup_events)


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
