"""The method's own prediction: a worker sends its answer first and then, for the answer and each of its candidates, what the
method's own call gives. These values are what is scored. Most tests here run a real worker process."""
import json
import math
import os
import signal
import socket
import subprocess
import sys
import textwrap
import time
import warnings

import numpy as np
import pytest
from simplipy import SimpliPyEngine

import srbf.own_prediction
import srbf.subprocess_adapter
from srbf.candidates import (STATUS_JUDGED, STATUS_LOST, STATUS_NO_PREDICTION, CandidateRecorder, iter_candidates,
                             judge_candidates)
from srbf.core import EvaluationSample
from srbf.metrics.numeric import fvu
from srbf.own_prediction import (LostPrediction, OwnPrediction, no_values, own_prediction, own_predictions, points_replaced,
                                 read_prediction, score_answer)
from srbf.process_death import MethodUnavailable, WorkerStopped
from srbf.subprocess_adapter import SubprocessAdapter
from srbf.warmup import run_warmup, warmup_sample
from srbf.worker import runner


@pytest.fixture(scope="module")
def engine():
    return SimpliPyEngine.load("acj-4-llm_0.16", install=True)


def _law(rows):
    return 2.0 * rows[:, 0] - 0.5 * rows[:, 1] + 1.0


def _sample(eq_id="toy", n_new=12, noise=None):
    rng = np.random.default_rng(0)
    x, x_val = rng.uniform(-2.0, 2.0, size=(48, 2)), rng.uniform(-2.0, 2.0, size=(n_new, 2))
    y, y_val = (_law(rows).reshape(-1, 1) for rows in (x, x_val))
    noisy = None if noise is None else y + rng.normal(0.0, noise, size=y.shape)
    return EvaluationSample(x_support=x, y_support=y, x_validation=x_val, y_validation=y_val, y_support_noisy=noisy,
                            metadata={"eq_id": eq_id, "variables": ["x1", "x2"], "skeleton": ["+", "*", "2", "x1", "x2"]})


# Every problem gets the same answer and the same four candidates, the answer the second of them. A candidate's values are
# those of the answer's formula plus its position plus 1. The name of the problem says what the call does, and for whom.
WORKER = '''
    import os, signal, sys, threading, time
    from srbf_worker_helpers import PredictorGone, on_arrays

    FIRST, CALLS, GONE = {}, [], []
    TEXTS = ["x1", "2*x1 - 0.5*x2 + 1", "x2", "x1*x2"]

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
        how, _, whom = meta["eq_id"].partition(" for ")
        whom = {"": "all", "the answer": None}.get(whom, int(whom) if whom.isdigit() else None)
        before = {"calls": len(CALLS), "gone": len(GONE), "pid": os.getpid()}
        if options.get("copies"):
            before["files"] = len(os.listdir("/dev/fd"))
            try:                                           # a child that nobody waited for, running or ended?
                os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                before["children"] = True
            except ChildProcessError:
                before["children"] = False
        if how == "crashes in the fit":
            os._exit(1)

        def values(candidate, points):
            CALLS.append(candidate)
            place = 1 if candidate is None else candidate
            if whom == "all" or whom == candidate:
                if how == "raises" or (how == "raises on the new points" and len(points) != len(x)):
                    raise ValueError("complex values")
                if how == "raises in lines":
                    raise ValueError("the first of them\\nTypeError: the last")
                if how == "no memory":
                    raise MemoryError()
                if how == "leaves":
                    sys.exit(3)
                if how == "killed":
                    os.kill(os.getpid(), signal.SIGKILL)
                if how == "asked to stop":
                    os.kill(os.getpid(), signal.SIGTERM)
                if how == "never returns":
                    time.sleep(3600)
                if how == "slow":
                    time.sleep(options["slow_s"])
                if how == "gives None":
                    return None
                if how == "one too few":
                    points = points[1:]
                if how == "complex":
                    return [1j for _ in points]
                if how == "too large":
                    return [10 ** 400 for _ in points]
                if how == "gone":
                    raise PredictorGone("the fit's process ended in an earlier call")
                if how == "undefined":
                    return [float("nan") for _ in points]
            return [2 * a - 0.5 * b + 2 + place for a, b in points]

        answer = {"expression": TEXTS[1], "candidates": list(TEXTS), "constants": [2, -0.5, 1],
                  "candidate_extras": {"rank": [1, 0, 2, 3]}, "extra": {"n_support": len(x), "before": before}, "predict": values}
        if how == "none":
            del answer["predict"]
        if how == "in a copy" or options.get("copies"):
            answer["predict_in_fork"] = True
        if how == "holds":
            answer["predict"] = lambda candidate, points, held=Held(): values(candidate, points)
        if how == "sent with the answer":
            answer.update(predict=None, y_pred=values(None, x), y_pred_val=values(None, x_val))
        if how == "not in the list":
            answer.update(candidates=[TEXTS[0]], candidate_extras={"rank": [1]})
        if how == "an empty place":
            answer["candidates"][2] = None
        if how == "names no answer" or options.get("nameless"):
            del answer["expression"]
        if how == "fails":
            answer["error"] = "no formula found"
        return {**answer, "fit_time": time.perf_counter() - started}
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


def _expected(place, sample=None):
    """The values of the candidate at ``place`` on the fitting and on the new points, as the worker calculates them."""
    sample = sample or _sample()
    return [2 * points[:, 0] - 0.5 * points[:, 1] + 2 + place for points in (sample.x_support, sample.x_validation)]


def _judged(engine, row, sample=None):
    sample = sample or _sample()
    return judge_candidates(row["candidate_expressions"], engine=engine, variables=["x1", "x2"], x_fit=sample.x_support,
                            y_fit=sample.y_support, x_val=sample.x_validation, y_val=sample.y_validation,
                            own=row["candidate_predictions"])


# -- one formula's values ---------------------------------------------------------------------------------------------
X, NEW = np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[5.0, 6.0]])


@pytest.mark.parametrize("call, error, given", [
    (lambda k, x: x[:, 0], None, [[1.0, 3.0], [5.0]]),
    (lambda k, x: x[:, :1], None, [[1.0, 3.0], [5.0]]),
    (lambda k, x: [1.0], "ValueError: the call returned 1 values for 2 points", None),
    (lambda k, x: x, "ValueError: the call returned 4 values for 2 points", None),
    (lambda k, x: None, "ValueError: the call returned None", None),
    (lambda k, x: x[:, 0] * 1j, "TypeError: the call returned complex numbers", None),
    (lambda k, x: ["a"] * len(x), "ValueError: could not convert string to float", None),
    (lambda k, x: x[:, 0] if len(x) == 2 else x[0, 9], "IndexError: index 9 is out of bounds", [[1.0, 3.0], None]),
    (lambda k, x: x[:, 0] + np.nan, None, [[math.nan, math.nan], [math.nan]]),
])
def test_what_a_call_gives_is_one_number_per_point_or_an_error(call, error, given):
    found = own_prediction(call, None, X, NEW)
    assert found.error is None if error is None else found.error.startswith(error)
    assert found.lost is False
    for values, expected in zip((found.fit, found.val), given or [None, None]):
        np.testing.assert_equal(None if values is None else values.tolist(), expected)


def test_a_call_past_its_limit_has_no_values_and_past_the_problems_limit_the_rest_is_lost():
    def slow(candidate, x):
        time.sleep(3.0 if candidate == 1 else 0.0)
        return x[:, 0]

    found = own_predictions(slow, [None, 1, 2], X, NEW, limit=0.3)
    assert found[None].error is None and found[2].error is None
    assert found[1].error == "the call did not return within 0.3 s" and found[1].lost is False
    found = own_predictions(slow, [None, 1, 2], X, NEW, limit=0.3, problem_limit=0.2)
    assert found[None].error is None and found[2].lost is True and "0.2 s of predictions" in found[2].error


def test_a_point_is_replaced_where_the_method_has_a_number_and_the_formula_has_none():
    nan, inf = math.nan, math.inf
    assert points_replaced([1.0, 0.0, 1e100, nan, inf, 2.0], [1.0, nan, inf, nan, inf, 9.0]) == 2
    assert points_replaced([1.0, nan], None) == 1 and points_replaced(None, [nan]) == 0


def test_the_answer_is_scored_by_the_methods_own_values_and_the_formulas_stand_beside_them():
    sample = _sample()
    own = OwnPrediction(*_expected(1))
    record = {}
    score_answer(record, sample, own, lambda: (_law(sample.x_support), np.full(12, np.inf)))
    assert record["scored_values"] == "own" and record["y_pred_val"].shape == (12, 1)
    assert record["support_fvu"] == fvu(sample.y_support, own.fit) > 0.0 == record["formula_fvu_fit"]
    assert record["validation_fvu"] == fvu(sample.y_validation, own.val) and record["formula_fvu_val"] == math.inf
    assert (record["points_replaced_fit"], record["points_replaced_val"]) == (0, 12) and "formula_error" not in record
    record = {}
    score_answer(record, sample, None, lambda: (_law(sample.x_support), _law(sample.x_validation)))
    assert record["scored_values"] == "formula" and record["validation_fvu"] == 0.0 == record["formula_fvu_val"]
    assert "points_replaced_val" not in record
    record = {}
    score_answer(record, sample, own, lambda: 1 / 0)
    assert record["formula_error"] == "ZeroDivisionError: division by zero" and record["points_replaced_val"] == 12
    assert record["validation_fvu"] > 0.0 and "formula_fvu_val" not in record
    record = {"prediction_success": True}                # the call failed on the new points: a NaN at every one of them
    score_answer(record, sample, OwnPrediction(own.fit, error="ValueError: complex values"), lambda: 1 / 0)
    assert np.isnan(record["y_pred_val"]).all() and record["y_pred_val"].shape == (12, 1) and record["validation_fvu"] == math.inf
    assert record["support_fvu"] == fvu(sample.y_support, own.fit) and record["points_replaced_val"] == 0
    assert record["prediction_error"] == "ValueError: complex values" and "error" not in record
    assert no_values(record) == "the method's own prediction gave no values for its answer: ValueError: complex values"
    assert no_values({**record, "prediction_success": False}) is no_values({"prediction_success": True}) is None
    with pytest.raises(LostPrediction, match="the process had ended"):
        score_answer({}, sample, OwnPrediction(error="the process had ended", lost=True), lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        score_answer({}, sample, None, lambda: 1 / 0)


def test_a_message_that_holds_something_else_than_the_points_values_is_an_error():
    import base64
    three = base64.b64encode(np.arange(3.0).astype("<f8").tobytes()).decode()
    assert read_prediction({"fit": three, "val": None}, 3, 0).fit.tolist() == [0.0, 1.0, 2.0]
    assert read_prediction({"fit": three, "val": None}, 3, 2).error == "the worker sent no values"
    assert read_prediction({"fit": three, "val": None}, 4, 0).error == "ValueError: the call returned 3 values for 4 points"
    assert "Error" in read_prediction({"fit": "%%", "val": None}, 1, 0).error
    assert read_prediction({"fit": None, "val": None, "error": "gone", "lost": True}, 3, 0) == OwnPrediction(error="gone", lost=True)


# -- a worker's predictions -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("how", ["fine", "in a copy"])
def test_the_answer_and_every_candidate_are_scored_by_the_values_the_method_gives_for_them(adapter, engine, how):
    one, sample = adapter(), _sample()
    without, row = _row(one, "none"), _row(one, how)
    assert row["prediction_success"] is True and row["scored_values"] == "own" and without["scored_values"] == "formula"
    fit, val = _expected(1)
    assert row["y_pred"].ravel().tolist() == fit.tolist() and row["y_pred_val"].ravel().tolist() == val.tolist()
    assert row["validation_fvu"] == fvu(sample.y_validation, val) > 0.0 == without["validation_fvu"] == row["formula_fvu_val"]
    judged = _judged(engine, row)
    assert judged.fvu_val.tolist() == [fvu(sample.y_validation, _expected(place)[1]) for place in range(4)]
    assert judged.fvu_fit.tolist() == [fvu(sample.y_support, _expected(place)[0]) for place in range(4)]
    assert judged.own.all() and judged.status.tolist() == [STATUS_JUDGED] * 4
    texts = _judged(engine, without)
    np.testing.assert_array_equal(judged.formula_fvu_val, texts.fvu_val)
    np.testing.assert_array_equal(judged.bits, texts.bits)
    # nothing but the values differs, and the call is in no time
    values = {"y_pred", "y_pred_val", "support_fvu", "validation_fvu", "candidate_predictions", "scored_values", "eq_id",
              "fit_time", "before", "points_replaced_fit", "points_replaced_val"}
    np.testing.assert_equal(*({key: value for key, value in found.items() if key not in values} for found in (row, without)))
    assert "validation_fvu" not in _row(one, how, n_new=0)


def test_without_the_store_only_the_answer_is_predicted_with(adapter):
    one = adapter()
    one.predict_candidates = False
    first, second = _row(one, "fine"), _row(one, "fine")
    assert [own is None for own in first["candidate_predictions"]] == [True, False, True, True]
    assert second["before"]["calls"] - first["before"]["calls"] == 2 and first["validation_fvu"] > 0.0


def test_an_answer_outside_the_list_and_an_empty_place_keep_every_value_with_its_formula(adapter):
    one = adapter()
    row = _row(one, "not in the list")
    assert row["candidate_expressions"] == ["x1", "2*x1 - 0.5*x2 + 1"] and row["candidate_prediction"] == 1
    assert [own.val.tolist() for own in row["candidate_predictions"]] == [_expected(place)[1].tolist() for place in (0, 1)]
    row = _row(one, "an empty place")
    assert row["candidate_expressions"] == ["x1", "2*x1 - 0.5*x2 + 1", "x1*x2"] and row["candidate_extras"] == {"rank": [1, 0, 3]}
    assert [own.val.tolist() for own in row["candidate_predictions"]] == [_expected(place)[1].tolist() for place in (0, 1, 3)]


FAILS = [("raises", "ValueError: complex values", False), ("raises on the new points", "ValueError: complex values", False),
         ("no memory", "MemoryError: ", False), ("gives None", "ValueError: the call returned None", False),
         ("one too few", "ValueError: the call returned 47 values for 48 points", False), ("complex", "TypeError", False),
         ("too large", "OverflowError: int too large to convert to float", False),
         ("leaves", "the worker's process ended in the call. The process ended with exit code 3.", True),
         ("killed", "the worker's process ended in the call. The process was killed by signal 9", True),
         ("never returns", "the call did not return within 1 s", True)]


@pytest.mark.parametrize("copies", [False, True])
@pytest.mark.parametrize("how, reason, ends", FAILS)
def test_a_candidate_whose_call_fails_costs_no_answer_and_no_other_candidate(
        adapter, engine, monkeypatch, tmp_path, how, reason, ends, copies):
    """It raises, runs out of memory, ends the worker, never returns or gives what cannot be read. Where it costs the process
    the formulas live in, those behind it can't be asked any more: srbf lost them. In a copy of the process nothing is lost."""
    monkeypatch.setattr(srbf.subprocess_adapter, "LIMIT_S", 1.0)
    monkeypatch.setattr(srbf.subprocess_adapter, "PREDICTION_GRACE_S", 1.0)
    one = adapter(hang_log=str(tmp_path / "hangs.jsonl"), options={"copies": copies})
    row, after = _row(one, how + " for 2"), _row(one, "fine")
    assert row["prediction_success"] is True and row["validation_fvu"] == after["validation_fvu"] and row["fit_time"] < 0.5
    judged = _judged(engine, row)
    lost = ends and not copies
    assert judged.status.tolist() == [STATUS_JUDGED, STATUS_JUDGED, STATUS_NO_PREDICTION, STATUS_LOST if lost else STATUS_JUDGED]
    if ends and copies:
        reason = {"leaves": "the process ended in the call (exit code 1)", "killed": "the process ended in the call (signal 9)"
                  }.get(how, reason)
    assert row["candidate_predictions"][2].error.startswith(reason), row["candidate_predictions"][2].error
    assert np.isnan(judged.fvu_val[2]) and np.isfinite(judged.bits).all()
    assert after["prediction_success"] is True and all(own.error is None for own in after["candidate_predictions"])
    assert [event["reason"] for event in one.setup_events] == ["start"] + ["restart after a prediction"] * lost
    log = tmp_path / "hangs.jsonl"
    assert [json.loads(line)["kind"] for line in log.read_text().splitlines()] == ["prediction"] if how == "never returns" and lost \
        else not log.exists()


@pytest.mark.parametrize("how", ["fine", "killed for the answer", "killed for 3", "never returns for 3"])
def test_no_copy_and_no_file_is_left_behind(adapter, monkeypatch, how):
    """A run predicts for thousands of problems in one process: what each of them left behind would end it."""
    monkeypatch.setattr(srbf.subprocess_adapter, "LIMIT_S", 0.5)
    one = adapter(options={"copies": True})
    before = [_row(one, name)["before"] for name in (how, how, "fine")]
    assert [state["children"] for state in before] == [False] * 3 and len({state["files"] for state in before}) == 1
    assert len({state["pid"] for state in before}) == 1


@pytest.mark.parametrize("how, reason, ends", FAILS)
def test_an_answer_without_values_is_a_miss_and_the_other_candidates_keep_theirs(adapter, engine, monkeypatch, how, reason, ends):
    from srbf.benchmark import record_error_class
    from srbf.result_checks import infra_rows
    from srbf.result_processing import derive_metrics

    monkeypatch.setattr(srbf.subprocess_adapter, "LIMIT_S", 1.0)
    monkeypatch.setattr(srbf.subprocess_adapter, "PREDICTION_GRACE_S", 1.0)
    one = adapter()
    row, after = _row(one, how + " for the answer"), _row(one, "fine")
    record_error_class(row)
    assert row["prediction_success"] is True and row["error_class"] is None and "error" not in row
    assert np.isnan(row["y_pred_val"]).all() and row["y_pred_val"].shape == after["y_pred_val"].shape
    assert row["validation_fvu"] == math.inf and row["formula_fvu_val"] == after["formula_fvu_val"]
    assert row["prediction_error"].startswith(reason) and "prediction_error" not in after
    targets = {"y": [_sample().y_support], "y_val": [_sample().y_validation]}
    scored = [derive_metrics({**targets, **{name: [one[name]] for name in one}}, engine=engine) for one in (row, after)]
    assert [one["numeric_recovery_val"][0] for one in scored] == [False, False] and scored[0]["log10_fvu_val"][0] == math.inf
    assert scored[0]["predicted_mdl"] == scored[1]["predicted_mdl"]
    judged, answer = _judged(engine, row), row["candidate_prediction"]
    assert judged.status[answer] == STATUS_NO_PREDICTION and np.isnan(judged.fvu_val[answer])
    others = [k for k in range(4) if k != answer]
    assert np.isfinite(judged.fvu_val[others]).all() != ends                 # with the worker gone, srbf lost them
    assert infra_rows({"error_class": [row["error_class"]]}) == 0 and row["predicted_expression"] == after["predicted_expression"]
    assert row["candidate_expressions"] == after["candidate_expressions"] and after["prediction_success"] is True
    assert {own.lost for own in row["candidate_predictions"]} == ({False, True} if ends else {False})
    assert "worker_death" not in after
    died = {"leaves": (3, None), "killed": (-9, 9)}.get(how)
    assert (None if "worker_death" not in row else (row["worker_death"]["exit_code"], row["worker_death"]["signal"])) == died


@pytest.mark.parametrize("how, code, words", [("leaves", 1, "(exit code 1). The process ended with exit code 1."),
                                              ("killed", -9, "(signal 9). The process was killed by signal 9, "), ("raises", None, "")])
def test_a_copy_that_ends_in_the_answers_call_is_recorded_as_the_worker_is(adapter, how, code, words):
    row = _row(adapter(options={"copies": True}), how + " for the answer")
    assert (row.get("worker_death") or {}).get("exit_code") == code and words in row["prediction_error"]
    assert row["prediction_success"] is True and np.isnan(row["y_pred_val"]).all()
    answer = row["candidate_prediction"]
    assert [own.error is None for own in row["candidate_predictions"]] == [k != answer for k in range(4)]


def test_the_row_names_the_error_in_one_line_and_keeps_the_whole(adapter):
    row = _row(adapter(), "raises in lines for the answer")
    assert row["prediction_error"] == "ValueError: the first of them\nTypeError: the last"
    assert no_values(row) == "the method's own prediction gave no values for its answer: TypeError: the last"


def test_values_that_are_undefined_are_values(adapter, engine):
    """The method says NaN: that is its prediction, and its FVU is infinite."""
    row = _row(adapter(), "undefined")
    assert row["prediction_success"] is True and row["validation_fvu"] == math.inf and row["formula_fvu_val"] == 0.0
    judged = _judged(engine, row)
    assert judged.status.tolist() == [STATUS_JUDGED] * 4 and np.isinf(judged.fvu_val).all()


def test_a_worker_can_say_that_what_it_predicts_with_is_gone(adapter, engine):
    row = _row(adapter(), "gone for 3")
    assert _judged(engine, row).status.tolist() == [STATUS_JUDGED] * 3 + [STATUS_LOST]
    row = _row(adapter(), "gone for the answer")
    assert row["prediction_success"] is False and row["error_class"] == "infra" and "prediction_error" not in row
    assert row["error"].startswith("srbf could not ask for the values of the method's answer: ")


def test_the_call_counts_towards_no_time_and_no_limit_of_the_fit(adapter, monkeypatch):
    """It takes longer than a fit may, without using the processor for longer than a fit may."""
    monkeypatch.setattr(srbf.subprocess_adapter, "_POLL_S", 0.2)
    one = adapter(timeout=2.5, hang_after_idle_s=1.0, hang_idle_cpu_s=1.0, options={"slow_s": 1.4})
    row = _row(one, "slow for the answer")                                                 # on both sets of points: 2.8 s
    assert row["prediction_success"] is True and row["fit_time"] < 1.0 and row["worker_hangs"] == 0
    assert one._answered_s[0] < 2.0 and len(one.setup_events) == 1


def test_all_calls_of_a_problem_share_a_limit_and_what_is_left_is_lost(adapter, engine, monkeypatch):
    monkeypatch.setattr(srbf.subprocess_adapter, "PROBLEM_LIMIT_S", 2.6)
    row = _row(adapter(options={"slow_s": 0.5}), "slow")                                   # four formulas, 1 s each
    assert row["prediction_success"] is True
    assert _judged(engine, row).status.tolist()[1:] == [STATUS_JUDGED, STATUS_LOST, STATUS_LOST]
    assert "2.6 s of predictions for this problem" in [own.error for own in row["candidate_predictions"] if own.lost][0]


def test_the_values_are_judged_against_the_targets_without_noise(adapter):
    sample = _sample("fine", noise=0.5)
    row = adapter().evaluate_sample(sample).to_mapping()
    assert row["support_fvu"] == fvu(sample.y_support, _expected(1)[0])


def test_an_answer_srbf_picks_is_scored_by_the_values_of_the_candidate_it_picked(adapter):
    """srbf picks by what the method's values say where the worker gives them with the answer (test_tisr_worker.py), here by
    the texts."""
    row = _row(adapter(selection={"mode": "mdl"}), "names no answer")
    assert row["selection"] and row["predicted_expression"] == "2*x1 - 0.5*x2 + 1"
    assert row["y_pred_val"].ravel().tolist() == _expected(1)[1].tolist() and row["scored_values"] == "own"


def test_the_row_says_how_the_worker_ended_in_the_call_for_the_answer_that_srbf_picked(adapter):
    one = adapter(selection={"mode": "mdl"}, options={"nameless": True})
    picked, other = _row(one, "killed for 1"), _row(one, "killed for 2")
    assert picked["prediction_error"].startswith("the worker's process ended in the call") and picked["worker_death"]["signal"] == 9
    assert np.isnan(picked["y_pred_val"]).all() and "worker_death" not in other and "prediction_error" not in other


def test_nothing_is_predicted_in_a_warm_up_or_for_a_failed_problem_and_the_answer_in_the_check(adapter):
    """The run's check after failures in a row (``runner.check_failures``) sends the warm-up problem like any other."""
    one = adapter()
    one.warm_up(warmup_sample())
    checked = one.evaluate_sample(warmup_sample()).to_mapping()
    failed, first, second = _row(one, "fails"), _row(one, "fine"), _row(one, "fine")
    assert failed["error"] == "no formula found" and "scored_values" not in failed and checked["prediction_success"] is True
    # the answer, then four formulas, on two sets of points each
    assert [row["before"]["calls"] for row in (checked, failed, first, second)] == [0, 2, 2, 10]


def test_a_method_whose_prediction_never_works_fails_the_check(adapter):
    problem = warmup_sample()
    problem.metadata["eq_id"] = "raises"                              # as every prediction of a broken environment does
    outcome = run_warmup(adapter().evaluate_sample, problem)
    assert outcome["warmup_error"] == "the method's own prediction gave no values for its answer: ValueError: complex values"


def test_the_call_and_what_it_holds_are_gone_before_the_next_fit(adapter):
    one = adapter()
    assert _row(one, "holds")["prediction_success"] is True and _row(one, "none")["before"]["gone"] == 1


def test_values_that_come_with_the_answer_are_scored(adapter):
    """A worker without ``predict`` may send ``y_pred`` and ``y_pred_val``. They belong to its answer only."""
    row = _row(adapter(), "sent with the answer")
    assert row["scored_values"] == "own" and row["y_pred_val"].ravel().tolist() == _expected(1)[1].tolist()
    assert [own is None for own in row["candidate_predictions"]] == [True, False, True, True]


def test_the_store_keeps_both_fvus_and_says_which_values_were_scored(adapter, engine, tmp_path):
    recorder, one = CandidateRecorder(tmp_path / "run.candidates", engine=engine), adapter()
    counts = []
    for i, how in enumerate(("fine", "raises for 2", "killed for 2", "none")):
        sample = _sample(how)
        sample.metadata["eval_row_index"] = i
        counts.append(one.evaluate_sample(sample).to_mapping())
        assert recorder.record(sample, counts[-1]) == 4
    recorder.close()
    fine, raises, killed, none = iter_candidates(tmp_path / "run.candidates")
    new = _sample().y_validation
    assert fine.fvu_val.tolist() == [fvu(new, _expected(place)[1]) for place in range(4)] and fine.own.all()
    assert fine.formula_fvu_val[1] == 0.0 and np.array_equal(none.fvu_val, fine.formula_fvu_val) and not none.own.any()
    assert raises.status.tolist() == [0, 0, STATUS_NO_PREDICTION, 0] and killed.status.tolist() == [0, 0, STATUS_NO_PREDICTION, STATUS_LOST]
    assert np.isnan(raises.fvu_val[2]) and np.array_equal(raises.formula_fvu_val, fine.formula_fvu_val)
    assert [(c.get("candidates_unpredicted"), c.get("candidates_lost")) for c in counts] == [(0, 0), (1, 0), (1, 1), (None, None)]


# -- the worker after a call that cost it -----------------------------------------------------------------------------

def test_the_worker_started_again_loads_and_warms_up_before_the_next_clock(adapter):
    one = adapter(options={"load_s": 0.6, "cold_s": 0.6})
    one.warm_up(warmup_sample())
    for how in ("killed for 0", "killed for 3"):              # each time a new process
        assert _row(one, how)["fit_time"] < 0.4
    assert _row(one, "fine")["fit_time"] < 0.4
    assert [event["reason"] for event in one.setup_events] == ["start"] + 2 * ["restart after a prediction"]
    assert all(event["load_time"] >= 0.6 and event["warmup_fit_time"] >= 0.6 for event in one.setup_events)
    assert max(one._answered_s) < 0.4


def test_the_next_problem_starts_the_new_worker_and_the_last_problem_none(adapter):
    one = adapter()
    python = one.worker_info()["python"]
    _row(one, "killed for 0")
    assert one._process is None and len(one.setup_events) == 1 and one.worker_info()["python"] == python
    one.warm_up(warmup_sample())                             # arms the worker to come
    assert len(one.setup_events) == 1 and _row(one, "fine")["prediction_success"] is True
    assert [event.get("warmup_error", "no warm-up") for event in one.setup_events] == ["no warm-up", None]
    _row(one, "killed for 3")
    one.close()
    assert len(one.setup_events) == 2
    with pytest.raises(RuntimeError, match="prepare must be called"):
        _row(one, "fine")


def test_a_lost_worker_leaves_the_budget_for_crashes_of_the_fit_as_it_is(adapter):
    one = adapter(max_restarts=1)
    assert [_row(one, how)["prediction_success"] for how in ("killed for 0", "crashes in the fit", "fine")] == [True, False, True]
    assert [event["reason"] for event in one.setup_events] == ["start", "restart after a prediction", "restart"]


@pytest.mark.parametrize("why, text, events", [("load", "RuntimeError: the memory is not free yet", 2),
                                               ("warm-up", "the warm-up problem took the worker down", 5)])
def test_a_start_that_fails_is_tried_again(adapter, monkeypatch, tmp_path, why, text, events):
    """The last of the four tries succeeds. Whatever a failed one left running has ended before the next."""
    monkeypatch.setattr(srbf.subprocess_adapter, "START_AGAIN_S", (0.1, 0.2, 0.3))
    one = adapter(options={"starts": str(tmp_path / "starts"), "fails": 3, "why": why})
    one.warm_up(warmup_sample())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _row(one, "killed for 0")
        after = _row(one, "fine")
    assert after["prediction_success"] is True and after["validation_fvu"] > 0.0 and one._restarts == 0
    said = [str(w.message) for w in caught if "next try in" in str(w.message)]
    assert [line.split("next try in ")[1].split(":")[0] for line in said] == ["0.1 s", "0.2 s", "0.3 s"]
    assert all(text in line for line in said)
    assert [event["reason"] for event in one.setup_events] == ["start"] + (events - 1) * ["restart after a prediction"]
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
    assert _row(one, "killed for 0")["prediction_success"] is True
    for _ in range(2):                                       # and it is not tried again
        with pytest.raises(MethodUnavailable, match="(?s)" + text):
            _row(one, "fine")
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
for name in ("killed for 0", "fine"):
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


def test_every_worker_a_prediction_costs_is_replaced_and_the_run_is_told_once(adapter):
    one = adapter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rows = [_row(one, "killed for 2") for _ in range(5)]
    assert all(row["prediction_success"] is True and row["candidate_predictions"][3].lost for row in rows)
    assert len(one.setup_events) == 5 and len({row["before"]["pid"] for row in rows}) == 5
    [said] = [str(w.message) for w in caught if "own prediction" in str(w.message)]
    assert said.startswith("worker: ") and "on problem killed for 2 (the worker's process ended in the call. " in said


def test_the_runner_sends_each_message_at_once(monkeypatch, tmp_path):
    """TCP holds a small message back until the one before it is confirmed, unless told otherwise."""
    (tmp_path / "worker.py").write_text("def fit(x, y, **rest):\n    return {}\n")
    opened, connect = [], socket.create_connection
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(runner.socket, "create_connection", lambda *args, **kwargs: opened.append(connect(*args, **kwargs)) or opened[-1])
    monkeypatch.setattr(runner, "serve", lambda *args: opened[-1].getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
    with socket.create_server(("127.0.0.1", 0)) as listener:
        assert runner.main(["runner", "--connect", "127.0.0.1:%d" % listener.getsockname()[1], str(tmp_path / "worker.py")]) != 0


def test_a_worker_without_predict_sends_one_message_and_is_not_waited_for(adapter, monkeypatch):
    def waits(self, timeout):
        raise AssertionError("srbf waited for a message the worker had not announced")

    monkeypatch.setattr(srbf.subprocess_adapter.WorkerProcess, "prediction", waits)
    one = adapter()
    for how in ("none", "sent with the answer"):
        assert _row(one, how)["prediction_success"] is True


@pytest.mark.parametrize("whom", ["the answer", "2"])
@pytest.mark.parametrize("copies", [False, True])
def test_a_worker_asked_to_stop_during_a_call_ends_the_run_and_leaves_the_problem_open(adapter, whom, copies):
    one = adapter(options={"copies": copies})
    for how in (f"asked to stop for {whom}", "fine"):
        with pytest.raises((WorkerStopped, MethodUnavailable), match="SIGTERM"):
            _row(one, how)


# -- a law whose values hang on the last digit of a function ----------------------------------------------------------
# The worker writes the law itself. Its own values are those of the law with every value of one function moved by one unit
# in the last place, as another math library may give it.
LAST_DIGIT_WORKER = '''
    import numpy as np

    LAWS = {
        "-sin(exp(exp(x1)))": lambda x, last: -np.sin(last(np.exp(np.exp(x[:, 0])))),
        "2*x1*(1 - cos(x2*x3))": lambda x, last: 2 * x[:, 0] * (1 - last(np.cos(x[:, 1] * x[:, 2]))),
    }

    def fit(x, y, *, x_val, variables, meta, options, state):
        last = (lambda v: np.nextafter(v, -np.inf)) if options["moved"] else (lambda v: v)
        return {"expression": meta["eq_id"], "predict": lambda candidate, points: LAWS[meta["eq_id"]](np.asarray(points), last)}
'''


@pytest.mark.parametrize("moved", [False, True])
@pytest.mark.parametrize("law, prefix, skeleton, high", [
    ("-sin(exp(exp(x1)))", "neg sin exp exp x1", "neg sin exp exp x1", [3.7]),
    ("2*x1*(1 - cos(x2*x3))", "* * 2 x1 - 1 cos * x2 x3", "* * <constant> x1 - <constant> cos * x2 x3", [5.0, 5e-4, 1e-3]),
])
def test_an_exact_law_that_misses_by_the_last_digit_of_a_function_is_still_the_right_structure(engine, tmp_path, law, prefix,
                                                                                               skeleton, high, moved):
    from srbf.candidates import evaluate_prefix
    from srbf.result_processing import derive_metrics

    path, names = tmp_path / "worker.py", [f"x{k + 1}" for k in range(len(high))]
    path.write_text(textwrap.dedent(LAST_DIGIT_WORKER))
    rng = np.random.default_rng(0)
    x, x_val = (rng.uniform(0.7, 1.0, size=(n, len(high))) * high for n in (24, 24))
    y, y_val = evaluate_prefix(engine, prefix.split(), names, x, x_val)
    sample = EvaluationSample(x_support=x, y_support=y, x_validation=x_val, y_validation=y_val,
                              metadata={"eq_id": law, "variables": names, "skeleton": skeleton.split(),
                                        "ground_truth_prefix": prefix.split(), "y": y, "y_val": y_val})
    one = SubprocessAdapter(worker=path, simplipy_engine=engine, max_restarts=0, options={"moved": moved})
    try:
        one.prepare()
        row = one.evaluate_sample(sample).to_mapping()
    finally:
        one.close()
    assert row["scored_values"] == "own" and row["formula_fvu_val"] <= 2 ** -23            # the text is the law
    scored = derive_metrics({name: [row[name]] for name in row}, engine=engine)
    assert scored["numeric_recovery_val"][0] == (not moved)
    assert scored["symbolic_recovery"][0] is True and scored["symbolic_recovery_mask_fittable"][0] is True
    assert scored["symbolic_recovery_mask_none"][0] is (not moved)       # "all numbers right" is read from the values


def test_equal_length_samples_are_converted_once_each_and_kept_separate():
    from srbf.worker.srbf_worker_helpers import on_arrays

    converted = []

    def convert(points):
        converted.append(points)
        return np.asarray(points)

    predict = on_arrays(lambda k, x: x[:, k], convert)
    fit, val = [[1, 2]], [[3, 4]]
    for k in range(2):
        for rows in (fit, val):
            np.testing.assert_equal(predict(k, rows), [rows[0][k]])
    assert converted == [fit, val]


def test_when_srbf_selects_the_answer_a_gap_keeps_the_workers_indices():
    assert runner._wanted({"expression": None}, ["a", None, "b"], "all") == [(0, 0), (1, 2)]


def test_the_runner_finishes_the_last_copy_before_waiting_for_more_work(monkeypatch):
    from io import StringIO
    from types import SimpleNamespace

    finished = []

    def copies(*args):
        yield {"fit": None, "val": None}
        finished.append(True)

    def messages():
        yield json.dumps({"type": "fit", "x": [[1]], "y": [2]})
        assert finished

    worker = SimpleNamespace(fit=lambda *a, **k: dict(expression="x", predict_in_fork=True, predict=float))
    monkeypatch.setattr(runner, "_predictions_in_copies", copies)
    runner.serve(worker, "test", messages(), StringIO())


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
def test_each_prediction_in_the_same_copy_gets_its_full_time(monkeypatch):
    # Simulate one read per answer, each taking most of the limit.
    from types import SimpleNamespace

    clock = [0.0]
    waits = []

    def ready(readers, *args):
        waits.append(args[-1])
        clock[0] += 0.8
        return readers, [], []

    killed = []
    pipes = SimpleNamespace(pipe=lambda: (3, 4), fork=lambda: 42, close=lambda fd: None, read=lambda *a: b"{}\n",
                            waitpid=lambda *a: (42, 0), kill=lambda *a: killed.append(a))
    monkeypatch.setattr(runner, "os", pipes)
    monkeypatch.setattr(runner, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(runner, "select", SimpleNamespace(select=ready))
    copies = runner._predictions_in_copies(None, [1, 2, 3], [], [], 1.0)
    assert next(copies) == next(copies) == {}
    copies.close()
    assert waits == pytest.approx([1.0, 1.0])
    assert killed == [(42, signal.SIGKILL)]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
def test_a_timed_out_copy_is_not_a_crash(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(runner, "select", SimpleNamespace(select=lambda *a: ([], [], [])))
    [result] = runner._predictions_in_copies(None, [None], [], [], 1.0)
    assert "did not return" in result["error"] and result["exit_code"] is None


def test_memory_kills_are_counted_since_the_previous_copy_died(adapter, monkeypatch):
    import srbf.process_death

    one = adapter()
    messages = iter(dict(candidate=k, error="worker copy ended", exit_code=-9) for k in (0, 1))
    readings = iter([4, 5, 5])
    monkeypatch.setattr(one._process, "prediction", lambda timeout: next(messages))
    monkeypatch.setattr(srbf.subprocess_adapter, "oom_kills", lambda: next(readings))
    monkeypatch.setattr(srbf.process_death, "oom_kills", lambda: 5)
    predictions = one._predictions({}, [0, 1], 1, 0)
    assert [predictions[k].death["oom_kills"] for k in (0, 1)] == [1, 0]
