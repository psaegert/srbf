"""For the tests of the workers: a problem goes through the runner and srbf's adapter, and the row is the same whatever the
method's own prediction call does, but for the columns that describe this call."""
import functools
import io
import json
from types import SimpleNamespace

import numpy as np
from simplipy import SimpliPyEngine

from srbf.core import EvaluationSample
from srbf.subprocess_adapter import SubprocessAdapter
from srbf.worker import runner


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
