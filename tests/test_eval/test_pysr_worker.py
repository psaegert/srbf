"""What the PySR worker hands over once a search has ended: the equation PySR chose, its hall of fame, and what PySR's own
``predict`` returns, which is scored."""
import numpy as np
import pandas as pd
from own_values_checks import row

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

    def predict(self, X):
        try:
            return self.values(X)
        except Exception as error:
            raise ValueError(WRAPPER) from error


def _row(values):
    def fit(x, y, **rest):
        return pysr_worker.fit(x, y, **{**rest, "state": {"model": _PySR(values), "julia_threads": 1}})

    return row(fit, X, X[:, 0], X_VAL, X_VAL[:, 0], ["x1", "x2"])


def test_the_scored_values_are_what_predict_returns_and_the_own_error_is_theirs():
    found = _row(lambda X: 3.0 * X[:, 0])
    assert found["prediction_success"] is True and found["predicted_expression"] == EQUATIONS[-1]
    np.testing.assert_array_equal(found["y_pred"].ravel(), 3.0 * X[:, 0])
    np.testing.assert_array_equal(found["y_pred_val"].ravel(), 3.0 * X_VAL[:, 0])
    assert found["own_fvu_fit"] == fvu(X[:, 0], found["y_pred"].ravel()) > 1 and "own_values_error" not in found
    assert found["own_fvu_val"] == fvu(X_VAL[:, 0], found["y_pred_val"].ravel()) > 1


def test_a_predict_that_raises_fails_the_problem_and_the_row_says_why():
    """The error is PySR's own, which is the same for every cause; the cause stands beside it."""
    def raises(X):
        raise TypeError("Cannot convert complex to float")

    found = _row(raises)
    assert found["prediction_success"] is False and found["error_class"] == "method" and found.get("y_pred") is None
    assert found["error"] == f"ValueError: {WRAPPER}" and "Cannot convert complex to float" in found["error_detail"]
    assert found["own_values_error"] == "TypeError: Cannot convert complex to float"
    assert not {"own_fvu_fit", "own_fvu_val"} & set(found)
