"""Why a problem has no answer (``error_class``) and the whole message of a failure (``error_detail``): owner rulings
2026-12-06 (O4, P). Rows of srbf's own making (``infra``) are not the method's misses."""

import numpy as np
import pytest

from srbf.benchmark import ERROR_CLASSES, Benchmark, record_error_class


def test_an_answer_and_a_placeholder_have_no_error_class():
    for row in ({"prediction_success": True, "error_class": "infra"}, {"prediction_success": False, "placeholder": True}):
        record_error_class(row)
        assert row["error_class"] is None


def test_a_failure_is_the_method_s_unless_the_adapter_says_otherwise():
    row = {"prediction_success": False, "error": "no expression"}
    record_error_class(row)
    assert row["error_class"] == "method"
    for name in ERROR_CLASSES:
        row = {"prediction_success": False, "error_class": name}
        record_error_class(row)
        assert row["error_class"] == name
    with pytest.raises(ValueError, match="error_class"):
        record_error_class({"prediction_success": False, "error_class": "node"})


def _catalog():
    from symbolic_data import Problem, ProblemSource

    from srbf.data_sources import CatalogSource

    def problem(i):
        x = np.arange(16, dtype=np.float64).reshape(8, 2)
        y = (x[:, :1] * x[:, 1:]).astype(np.float64)
        return Problem(x_support=x, y_support=y, y_support_noisy=y.copy(), x_validation=x[:2], y_validation=y[:2],
                       y_validation_noisy=y[:2].copy(), skeleton=["*", "x1", "x2"], expression=["*", "x1", "x2"],
                       constants=[], variables=["x1", "x2"], complexity=3, eq_id=f"E{i}")

    catalog = ProblemSource({"problems": [problem(i).to_dict() for i in (1, 2, 3)]}).to_catalog(name="errors")
    return CatalogSource.from_catalog(catalog)


def _adapter(module):
    """An adapter that answers, fails, and raises, in that order, defined as if in ``module``."""

    def blow_up():
        raise KeyError("lost column")

    def evaluate_sample(self, sample):
        step = self.steps.pop(0)
        if step == "raise":
            blow_up()
        return {**sample.clone_metadata(), **step}

    cls = type("Adapter", (), {"__module__": module, "evaluate_sample": evaluate_sample,
                               "steps": [{"prediction_success": True}, {"prediction_success": False, "error": "nan"},
                                         "raise"]})
    return cls()


@pytest.mark.parametrize("module, escaped", [("srbf.model_adapters", "infra"), ("my_lab.adapters", "method")])
def test_an_exception_that_escapes_srbf_s_adapter_is_srbf_s_and_one_from_another_package_the_method_s(module, escaped):
    with pytest.warns(RuntimeWarning, match="raised on this problem"):
        rows = Benchmark(_catalog(), _adapter(module), candidates=False).run(verbose=False, progress=False)
    assert rows["error_class"] == [None, "method", escaped]
    assert rows["error"][2] == "KeyError: 'lost column'"
    detail = rows["error_detail"][2]
    assert detail.startswith("Traceback") and "in blow_up" in detail and detail.rstrip().endswith("KeyError: 'lost column'")


def test_the_classes_are_the_documented_ones():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / "docs" / "results.md").read_text()
    row = next(line for line in text.splitlines() if line.startswith("| `error_class`"))
    assert all(f"`{name}`" in row for name in ERROR_CLASSES)
