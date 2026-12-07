"""A row records how many input columns the problem hands the method and which ones the method read (owner ruling
2026-12-06: a method with its own rule for wide data applies it; srbf cuts only a method that would fail otherwise)."""
from types import SimpleNamespace

import numpy as np
import pytest

from srbf.benchmark import Benchmark, record_inputs

FIELDS = ("n_inputs", "n_inputs_used", "inputs_used", "inputs_cut_by")


def _problem(n):
    return SimpleNamespace(x_support=np.zeros((4, n)), is_placeholder=False)


def test_an_answer_without_a_report_read_every_column():
    row = {"prediction_success": True}
    record_inputs(row, _problem(4))
    assert row == {"prediction_success": True, "n_inputs": 4, "inputs_used": [0, 1, 2, 3], "n_inputs_used": 4,
                   "inputs_cut_by": None}


def test_a_count_alone_names_no_columns():
    # RILS-ROLS keeps 200 of a wider problem's columns and does not say which: the row says how many, not which
    for success in (True, False):
        row = {"prediction_success": success, "n_inputs_used": 200}
        record_inputs(row, _problem(241))
        assert (row["n_inputs"], row["n_inputs_used"], row["inputs_used"], row["inputs_cut_by"]) == (241, 200, None, "method")
    # a count that covers the problem: every column read
    row = {"prediction_success": True, "n_inputs_used": 200}
    record_inputs(row, _problem(5))
    assert row["inputs_used"] == list(range(5)) and row["n_inputs_used"] == 5 and row["inputs_cut_by"] is None
    # srbf knows which columns it handed over: its cut names them
    with pytest.raises(ValueError, match="names its columns"):
        record_inputs({"prediction_success": True, "n_inputs_used": 3, "inputs_cut_by": "srbf"}, _problem(4))


def test_a_selection_is_named_by_its_columns_and_srbf_s_cut_as_srbf_s():
    row = {"prediction_success": True, "inputs_used": [0, 3, 5]}
    record_inputs(row, _problem(6))
    assert (row["n_inputs"], row["n_inputs_used"], row["inputs_cut_by"]) == (6, 3, "method")
    # a failed fit keeps what was reported before it: srbf handed the method three of four columns
    row = {"prediction_success": False, "inputs_used": [0, 1, 2], "inputs_cut_by": "srbf"}
    record_inputs(row, _problem(4))
    assert (row["n_inputs"], row["n_inputs_used"], row["inputs_cut_by"]) == (4, 3, "srbf")


def test_without_an_answer_or_a_report_only_the_width_is_known():
    row = {"prediction_success": False}
    record_inputs(row, _problem(3))
    assert row == {"prediction_success": False, "n_inputs": 3, "n_inputs_used": None, "inputs_used": None,
                   "inputs_cut_by": None}
    row = {}
    record_inputs(row, SimpleNamespace(x_support=None, is_placeholder=True))
    assert row == dict.fromkeys(FIELDS)


def test_a_report_of_columns_the_problem_lacks_or_of_an_unknown_cut_raises():
    for used in ([0, 4], [1, 1], [-1]):
        with pytest.raises(ValueError, match="not distinct columns"):
            record_inputs({"prediction_success": True, "inputs_used": used}, _problem(4))
    with pytest.raises(ValueError, match="inputs_cut_by"):
        record_inputs({"prediction_success": True, "inputs_used": [0], "inputs_cut_by": "user"}, _problem(4))


def test_every_row_of_a_run_carries_the_fields():
    from symbolic_data import Problem, ProblemSource

    from srbf.data_sources import CatalogSource

    def problem(i):
        x = np.arange(16, dtype=np.float64).reshape(8, 2)
        y = (x[:, :1] * x[:, 1:]).astype(np.float64)
        return Problem(x_support=x, y_support=y, y_support_noisy=y.copy(), x_validation=x[:2], y_validation=y[:2],
                       y_validation_noisy=y[:2].copy(), skeleton=["*", "x1", "x2"], expression=["*", "x1", "x2"],
                       constants=[], variables=["x1", "x2"], complexity=3, eq_id=f"E{i}")

    class Adapter:
        replies = [{"prediction_success": True, "inputs_used": [1]}, {"prediction_success": True},
                   {"prediction_success": False, "error": "no answer"}]

        def evaluate_sample(self, sample):
            return {**sample.clone_metadata(), **self.replies.pop(0)}

    catalog = ProblemSource({"problems": [problem(i).to_dict() for i in (1, 2, 3)]}).to_catalog(name="inputs")
    rows = Benchmark(CatalogSource.from_catalog(catalog), Adapter(), candidates=False).run(verbose=False, progress=False)
    assert rows["n_inputs"] == [2, 2, 2]
    assert rows["inputs_used"] == [[1], [0, 1], None] and rows["n_inputs_used"] == [1, 2, None]
    assert rows["inputs_cut_by"] == ["method", None, None]
