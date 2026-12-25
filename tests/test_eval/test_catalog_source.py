"""CatalogSource: bridge a symbolic_data ProblemSource (sd.Problem) -> srbf EvaluationSample.

The data layer (symbolic_data) owns all sampling; srbf's source just bridges each Problem to an
EvaluationSample with the eval metadata + a resume-stable eval_row_index. Tests are hermetic: a fake
source of hand-built sd.Problems for the bridge contract, plus a real ProblemSource fixed-mode
integration (no HF / no model).
"""
import numpy as np
import pytest

from symbolic_data import Problem, ProblemSource
from symbolic_data.token_ops import normalize_skeleton
from srbf.core import EvaluationSample
from srbf.data_sources import CatalogSource


def _problem(skeleton, expression, variables, complexity, *, eq_id=None, n_support=8, n_val=4,
             is_placeholder=False):
    nv = max(1, len(variables))
    xs = np.arange(n_support * nv, dtype=np.float64).reshape(n_support, nv)
    ys = np.arange(n_support, dtype=np.float64).reshape(n_support, 1)
    xv = np.zeros((n_val, nv), dtype=np.float64)
    yv = np.zeros((n_val, 1), dtype=np.float64)
    return Problem(
        x_support=xs, y_support=ys, y_support_noisy=ys.copy(),
        x_validation=xv, y_validation=yv, y_validation_noisy=yv.copy(),
        skeleton=skeleton, expression=expression, constants=[], variables=variables,
        complexity=complexity, eq_id=eq_id, is_placeholder=is_placeholder,
        placeholder_reason=("forced" if is_placeholder else None),
    )


class _FakeSource:
    def __init__(self, problems):
        self._problems = list(problems)

    def __iter__(self):
        yield from self._problems

    def size_hint(self):
        return len(self._problems)


class _Tok:
    """Minimal tokenizer: no <expression> wrapping, bos/eos sentinels, id = 10 + position."""
    def __contains__(self, key):
        return key in ("<bos>", "<eos>")

    def __getitem__(self, key):
        return {"<bos>": 1, "<eos>": 2}[key]

    def encode(self, tokens, oov="unk"):
        return [10 + i for i in range(len(tokens))]

    def decode(self, ids, special_tokens=None):
        return [f"t{i}" for i in ids]


def test_bridges_problem_fields_and_stamps_row_index():
    problems = [
        _problem(["sin", "x1"], ["sin", "x1"], ["x1", "x2"], 2, eq_id="E1"),
        _problem(["+", "x1", "x2"], ["+", "x1", "x2"], ["x1", "x2"], 3, eq_id="E2"),
    ]
    src = CatalogSource(_FakeSource(problems), tokenizer=_Tok())
    samples = list(src)
    assert len(samples) == 2
    for i, (s, p) in enumerate(zip(samples, problems)):
        assert isinstance(s, EvaluationSample) and not s.is_placeholder
        assert s.n_support == 8
        assert s.metadata["eval_row_index"] == i
        assert s.metadata["skeleton"] == list(p.skeleton)
        assert s.metadata["expression"] == list(p.expression)
        assert s.metadata["variables"] == list(p.variables)
        assert s.metadata["variable_names"] == list(p.variables)
        assert s.metadata["complexity"] == p.complexity
        assert s.metadata["benchmark_eq_id"] == p.eq_id
        assert s.metadata["ground_truth_prefix"] == list(p.expression)
        # tokenizer encoding: bos + body + eos; labels = input_ids[1:]
        assert s.metadata["input_ids"][0] == 1 and s.metadata["input_ids"][-1] == 2
        np.testing.assert_array_equal(s.metadata["labels"], s.metadata["input_ids"][1:])
        np.testing.assert_array_equal(s.x_support, p.x_support)


def test_a_problems_subset_is_stamped_on_its_sample():
    """The subset of its benchmark a problem belongs to, as its catalog names it, goes into the run's rows (None where it
    names none: readers then take the catalog's name)."""
    named = _problem(["x1"], ["x1"], ["x1"], 1, eq_id="E1")
    named.meta["subset"] = "hard"
    plain = _problem(["x1"], ["x1"], ["x1"], 1, eq_id="E2")
    gap = _problem(None, None, ["x1"], None, is_placeholder=True)
    gap.meta["subset"] = "easy"
    samples = list(CatalogSource(_FakeSource([named, plain, gap])))
    assert [s.metadata["subset"] for s in samples] == ["hard", None, "easy"]


def test_no_tokenizer_leaves_input_ids_none():
    src = CatalogSource(_FakeSource([_problem(["sin", "x1"], ["sin", "x1"], ["x1"], 2)]))
    sample = next(iter(src))
    assert sample.metadata["input_ids"] is None and sample.metadata["labels"] is None


def test_skip_and_target_size_bound_the_stream():
    problems = [_problem(["sin", "x1"], ["sin", "x1"], ["x1"], 2, eq_id=f"E{i}") for i in range(5)]
    src = CatalogSource(_FakeSource(problems), skip=2, target_size=2)
    samples = list(src)
    assert [s.metadata["eval_row_index"] for s in samples] == [2, 3]   # skip-aware, bounded
    assert src.size_hint() == 2


def test_placeholder_problem_bridges_to_placeholder_sample():
    problems = [_problem([], None, ["x1"], None, is_placeholder=True)]
    sample = next(iter(CatalogSource(_FakeSource(problems))))
    assert sample.is_placeholder is True
    assert sample.metadata["placeholder"] is True
    assert sample.metadata["prediction_success"] is False
    assert sample.metadata["eval_row_index"] == 0


def test_resume_state_dict_round_trip():
    problems = [_problem(["sin", "x1"], ["sin", "x1"], ["x1"], 2) for _ in range(4)]
    src = CatalogSource(_FakeSource(problems))
    list(src)  # produce all 4
    state = src.state_dict()["state"]
    assert state["row_index"] == 4
    resumed = CatalogSource(_FakeSource(problems), resume_state=state)
    assert resumed._skip == 4 and list(resumed) == []   # nothing left after resume


def test_integration_real_problemsource_fixed_mode():
    # End-to-end with a REAL sd.ProblemSource (fixed/inline mode -- no HF, no model): the bridge must
    # consume what ProblemSource actually yields.
    problems = [_problem(["sin", "x1"], ["sin", "x1"], ["x1"], 2, eq_id="E1")]
    ps = ProblemSource({"problems": [p.to_dict() for p in problems]})
    src = CatalogSource(ps)
    out = list(src)
    assert len(out) == 1
    assert out[0].metadata["expression"] == ["sin", "x1"]
    assert out[0].metadata["eval_row_index"] == 0


@pytest.mark.parametrize("columns, law, refused", [
    (["v1", "v2"], ["x1", "x2"], None), (["v1", "v2"], ["v1", "v2"], None), (["temp", "pressure"], ["x1", "x2"], None),
    (["x1", "temp"], ["x1", "x2"], None), (["x2", "x5"], ["x2", "x5"], None), (["temp"], None, None),
    (["a", "x1"], ["x1", "x2"], "another column is already called x1"), (["x2", "b"], None, "already called x2"),
    (["temp", "pressure"], ["temp", "pressure"], "its law names pressure, temp instead"),
    (["v2", "v1"], ["v2", "v1"], "its law names v1, v2 instead"), (["x2", "x5"], ["x1", "x2"], "its law names x1 instead")])
def test_a_file_whose_right_answers_would_be_misjudged_is_refused_when_it_is_read(tmp_path, columns, law, refused):
    """The method answers in the columns' names, and the judge reads the answer by position. The files that are read are
    those whose exact answer has the law's own tokens; the others say what to write instead."""
    from srbf.candidates import read_expression
    from symbolic_data import ProblemCatalog

    x = np.linspace(1.0, 2.0, 8 * len(columns)).reshape(8, -1)
    truth = None if law is None else ["+", "*", "2.5", law[0], "sin", law[1]]
    problem = Problem.from_data(x, 2.5 * x[:, 0] + np.sin(x[:, -1]), expression=truth, variables=columns, eq_id="mine-1")
    path = str(ProblemCatalog.from_problems([problem], name="mine").save(tmp_path / "mine.npz"))
    if refused is not None:
        with pytest.raises(ValueError, match=f"mine.npz: problem 'mine-1' has the columns {columns[0]}.*{refused}"):
            CatalogSource.from_catalog(path)
        return
    (sample,) = CatalogSource.from_catalog(path)
    if truth is not None:
        from simplipy import SimpliPyEngine
        engine = SimpliPyEngine.load("acj-4-llm_0.15", install=True)
        answer = read_expression(engine, f"2.5*{columns[0]} + sin({columns[1]})", sample.metadata["variables"])
        assert normalize_skeleton(answer) == sample.metadata["skeleton"]
