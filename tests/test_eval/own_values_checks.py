"""For the tests of the workers: a problem goes through the runner and srbf's adapter, and the row is the same whatever the
method's own prediction call does, but for the columns that describe this call."""
import functools
import io
import json
from types import SimpleNamespace

import numpy as np
from simplipy import SimpliPyEngine

from srbf.core import EvaluationSample
from srbf.metrics.numeric import fvu
from srbf.subprocess_adapter import SubprocessAdapter
from srbf.worker import runner

OWN = {"own_fvu_fit", "own_fvu_val", "own_values_error"}


@functools.lru_cache(maxsize=None)
def _engine():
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

    def own_values(self, timeout):
        return self.messages.pop(0)


def row(fit, x, y, x_val, y_val, variables):
    """The row of one problem. ``fit(x, y, x_val=, variables=, meta=, options=, state=)`` is the worker's."""
    adapter = SubprocessAdapter(worker="example", simplipy_engine=_engine())
    adapter._process = _Worker(fit)
    return adapter.evaluate_sample(EvaluationSample(
        x_support=np.asarray(x, dtype=float), y_support=np.asarray(y, dtype=float).reshape(-1, 1),
        x_validation=np.asarray(x_val, dtype=float), y_validation=np.asarray(y_val, dtype=float).reshape(-1, 1),
        metadata={"eq_id": "toy", "variables": list(variables), "skeleton": ["x1"]})).to_mapping()


def own_values(out):
    """What a worker's answer gives on the fitting and on the new points."""
    return [values() if callable(values) else values for values in (out["own_values"], out["own_values_val"])]


def check_the_score_does_not_depend_on_predict(fit, set_predict, x, y, variables=("v1", "v2"), about=(), in_the_fit=False):
    """``set_predict(call)`` makes the method's own prediction call answer with ``call(rows)``, one number per row.
    ``about``: further columns the worker derives from what the call gave. ``in_the_fit``: the worker makes the call on the
    fitting points in the fit, to compare its formula, and the problem has failed where that raises."""
    x_val, y_val, rows = np.vstack([x, x[:1]]) + 0.25, np.append(y, y[0]), {}
    for name, failing in (("none", ()), ("new", {len(x_val)}), ("all", {len(x_val), len(x)})):
        def call(points, failing=failing):
            if len(points) in failing:
                raise ValueError("no values")
            return np.full(len(points), 7.5)

        set_predict(call)
        rows[name] = row(fit, x, y, x_val, y_val, variables)
    if in_the_fit:
        failed = rows.pop("all")
        assert failed["prediction_success"] is False and failed["error"] == "ValueError: no values"
        assert failed["error_class"] == "method" and failed.get("y_pred") is None and not OWN & set(failed)
    scored = [{key: value for key, value in found.items() if key not in {*OWN, *about, "fit_time"}} for found in rows.values()]
    for other in scored[1:]:
        np.testing.assert_equal(other, scored[0])
    assert scored[0]["prediction_success"] is True and scored[0]["y_pred"].shape == (len(x), 1)
    on_fitting, on_new = fvu(y, np.full(len(y), 7.5)), fvu(y_val, np.full(len(y_val), 7.5))
    expected = {"none": (on_fitting, on_new), "new": (on_fitting, None), "all": (None, None)}
    for name, found in rows.items():
        assert (found.get("own_fvu_fit"), found.get("own_fvu_val")) == expected[name]
        assert found.get("own_values_error", "").endswith("ValueError: no values" if name != "none" else "")
        assert ("own_values_error" in found) == (name != "none")
