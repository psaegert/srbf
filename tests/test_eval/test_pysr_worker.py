"""What the PySR worker hands over once a search has ended: the equation PySR chose, its hall of fame, and what PySR's own
``predict`` returns for each of them, which is scored."""
import numpy as np
import pandas as pd
from own_prediction_checks import check_the_own_prediction_is_scored, judged, row

from srbf.metrics.numeric import fvu
from srbf.worker.models import pysr_worker

X, X_VAL = np.array([[-1.0, 2.0], [0.5, -3.0], [2.0, 1.0]]), np.array([[1.5, 0.0], [-0.5, 1.0]])
EQUATIONS = ["x1", "erf(rootn(-8, 3)) * x1"]
WRAPPER = "Failed to evaluate the expression. If you are using a custom operator, ..."


class _PySR:
    """PySRRegressor after a search: the last equation of its hall of fame is its choice. ``values`` is what the compiled
    equation returns on some rows; an exception it raises leaves ``predict`` as PySR raises it."""

    def __init__(self, values):
        self.values = values

    def fit(self, X, y, variable_names):
        self.equations_ = pd.DataFrame({"complexity": [1, 6], "loss": [0.5, 0.0], "score": [0.0, 9.0], "equation": EQUATIONS})

    def get_best(self):
        return self.equations_.iloc[-1]

    def predict(self, X, index=None):
        try:
            return self.values(X) if index is None else self.values(X, index)
        except Exception as error:
            raise ValueError(WRAPPER) from error


def _row(values):
    def fit(x, y, **rest):
        return pysr_worker.fit(x, y, **{**rest, "state": {"model": _PySR(values), "julia_threads": 1}})

    return row(fit, X, X[:, 0], X_VAL, X_VAL[:, 0], ["x1", "x2"])


def test_the_answer_and_every_row_of_the_hall_of_fame_are_scored_by_what_predict_returns_for_them():
    found = _row(lambda X, index=1: (index + 2.0) * X[:, 0])
    assert found["prediction_success"] is True and found["predicted_expression"] == EQUATIONS[-1]
    np.testing.assert_array_equal(found["y_pred"].ravel(), 3.0 * X[:, 0])
    np.testing.assert_array_equal(found["y_pred_val"].ravel(), 3.0 * X_VAL[:, 0])
    assert found["scored_values"] == "own" and found["validation_fvu"] == fvu(X_VAL[:, 0], 3.0 * X_VAL[:, 0]) > 1
    assert found["candidate_expressions"] == EQUATIONS and found["candidate_prediction"] == 1
    by = judged(found, X, X[:, 0], X_VAL, X_VAL[:, 0], ["x1", "x2"])
    assert by.fvu_val.tolist() == [fvu(X_VAL[:, 0], factor * X_VAL[:, 0]) for factor in (2.0, 3.0)]
    assert by.formula_fvu_val[0] == 0.0                       # the text `x1` on the targets x1


def test_the_score_is_that_of_predict(monkeypatch):
    def set_predict(call):
        monkeypatch.setattr(_PySR, "predict", lambda self, X, index=None: call(X))

    check_the_own_prediction_is_scored(
        lambda x, y, **rest: pysr_worker.fit(x, y, **{**rest, "state": {"model": _PySR(None), "julia_threads": 1}}),
        set_predict, X, X[:, 0], ["x1", "x2"])


def test_an_answer_predict_raises_for_has_no_values_and_the_row_says_why():
    """The error PySR raises is the same for every cause; the row names the cause."""
    def raises(X, index=None):
        raise TypeError("Cannot convert complex to float")

    found = _row(raises)
    assert found["prediction_success"] is True and np.isnan(found["y_pred"]).all() and found["support_fvu"] == np.inf
    assert found["prediction_error"] == "TypeError: Cannot convert complex to float"
    assert found["candidate_expressions"] == EQUATIONS


def test_a_row_of_the_hall_of_fame_without_values_fails_alone():
    def raises(X, index=1):
        if index == 0:
            raise TypeError("Cannot convert complex to float")
        return X[:, 0]

    found = _row(raises)
    by = judged(found, X, X[:, 0], X_VAL, X_VAL[:, 0], ["x1", "x2"])
    assert found["prediction_success"] is True and found["validation_fvu"] == 0.0
    assert np.isnan(by.fvu_val[0]) and by.reasons[0].endswith("TypeError: Cannot convert complex to float") and by.fvu_val[1] == 0.0
