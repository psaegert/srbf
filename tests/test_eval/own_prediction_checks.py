"""For the tests of the workers: a problem goes through the runner and srbf's adapter, and what the method's own prediction
gives is what the answer and every candidate are scored by."""
import functools
import io
import json
from types import SimpleNamespace

import numpy as np
from simplipy import SimpliPyEngine

from srbf.candidates import judge_candidates
from srbf.core import EvaluationSample
from srbf.metrics.numeric import fvu
from srbf.subprocess_adapter import SubprocessAdapter
from srbf.worker import runner


@functools.lru_cache(maxsize=None)
def engine():
    return SimpliPyEngine.load("acj-4-llm_0.15", install=True)


class _Worker:
    """A worker without a process of its own: the runner serves one problem with the worker's ``fit``."""

    def __init__(self, fit):
        self.fit, self.messages = fit, []

    def request(self, payload, timeout, **kwargs):
        sent = io.StringIO()
        runner.serve(SimpleNamespace(fit=self.fit), "worker", io.StringIO(json.dumps({**payload, "type": "fit", "id": 1}) + "\n"),
                     sent)
        self.messages = [json.loads(line) for line in sent.getvalue().splitlines()]
        return self.messages.pop(0)

    def prediction(self, timeout):
        return self.messages.pop(0)


def _sample(x, y, x_val, y_val, variables):
    return EvaluationSample(
        x_support=np.asarray(x, dtype=float), y_support=np.asarray(y, dtype=float).reshape(-1, 1),
        x_validation=np.asarray(x_val, dtype=float), y_validation=np.asarray(y_val, dtype=float).reshape(-1, 1),
        metadata={"eq_id": "toy", "variables": list(variables), "skeleton": ["x1"]})


def row(fit, x, y, x_val, y_val, variables, adapter=None):
    """The row of one problem. ``fit(x, y, x_val=, variables=, meta=, options=, state=)`` is the worker's."""
    adapter = adapter or SubprocessAdapter(worker="example", simplipy_engine=engine())
    adapter._process = _Worker(fit)
    return adapter.evaluate_sample(_sample(x, y, x_val, y_val, variables)).to_mapping()


def judged(found, x, y, x_val, y_val, variables):
    """The row's candidates as a run judges them."""
    return judge_candidates(found["candidate_expressions"], engine=engine(), variables=found["candidate_variables"],
                            x_fit=np.asarray(x, dtype=float), y_fit=np.asarray(y, dtype=float),
                            x_val=np.asarray(x_val, dtype=float), y_val=np.asarray(y_val, dtype=float),
                            own=found["candidate_predictions"])


def check_the_own_prediction_is_scored(fit, set_predict, x, y, variables=("v1", "v2")):
    """``set_predict(call)`` makes the method's own prediction answer with ``call(rows)``, one number per row, whichever
    formula it is asked for. The answer and every candidate are scored by it. The texts, their FVU and everything else in the
    row do not depend on it, and where it raises, the answer has a NaN at every point."""
    x_val, y_val, found = np.vstack([x, x[:1]]) + 0.25, np.append(y, y[0]), {}
    for name, call in (("constant", lambda points: np.full(len(points), 7.5)), ("sum", lambda points: np.asarray(points).sum(axis=1))):
        set_predict(call)
        found[name] = row(fit, x, y, x_val, y_val, variables)
        expected = [call(np.asarray(points, dtype=float)) for points in (x, x_val)]
        one = found[name]
        assert one["prediction_success"] is True and one["scored_values"] == "own", one.get("error")
        assert one["y_pred"].ravel().tolist() == expected[0].tolist() and one["y_pred_val"].ravel().tolist() == expected[1].tolist()
        assert [one["support_fvu"], one["validation_fvu"]] == [fvu(y, expected[0]), fvu(y_val, expected[1])]
        assert one["candidate_predictions"] and None not in one["candidate_predictions"]
        for own in one["candidate_predictions"]:
            assert own.error is None and own.fit.tolist() == expected[0].tolist() and own.val.tolist() == expected[1].tolist()
        by = judged(one, x, y, x_val, y_val, variables)
        assert by.own.all() and np.array_equal(by.fvu_val, np.full(len(by.own), one["validation_fvu"]))
        # what srbf gets from the text stands beside it, and is something else
        assert by.formula_fvu_val[one["candidate_prediction"]] == one["formula_fvu_val"] != one["validation_fvu"]
    by_the_values = {"y_pred", "y_pred_val", "support_fvu", "validation_fvu", "candidate_predictions", "fit_time", "last_step_s"}
    np.testing.assert_equal(*({key: value for key, value in one.items() if key not in by_the_values and "deviation" not in key}
                              for one in found.values()))

    def raises(points):
        if len(points) == len(x_val):
            raise ValueError("no values")
        return np.full(len(points), 7.5)

    set_predict(raises)
    failed = row(fit, x, y, x_val, y_val, variables)
    assert failed["prediction_success"] is True and np.isnan(failed["y_pred_val"]).all() and failed["validation_fvu"] == np.inf
    assert failed["y_pred"].ravel().tolist() == [7.5] * len(x) and failed["prediction_error"].endswith("ValueError: no values")
    assert failed["predicted_expression"] == found["sum"]["predicted_expression"]
    assert failed["candidate_expressions"] == found["sum"]["candidate_expressions"]
