"""CatalogSource: bridge a symbolic_data ProblemSource (sd.Problem) -> srbf EvaluationSample.

The data layer (symbolic_data) owns all sampling; srbf's source just bridges each Problem to an
EvaluationSample with the eval metadata + a resume-stable eval_row_index. Tests are hermetic: a fake
source of hand-built sd.Problems for the bridge contract, plus a real ProblemSource fixed-mode
integration (no HF / no model).
"""
import warnings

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


# --- names that make a right answer count as wrong ---

FIT, PRICE, SYMBOLIC = "FVU, R² and numeric recovery", "the price", "the symbolic scores"
#: columns, the variables of the law (None without one), and the scores a right answer gets wrong: of a method that names
#: the columns by position (E2E, NeSymReS), and of one that answers in the columns' names (every worker)
NAMES = [
    (["v1", "v2"], ["x1", "x2"], [], []),
    (["temp", "pressure"], ["x1", "x2"], [], []),
    (["temp", "pressure"], None, [], []),
    (["x1", "temp"], ["x1", "x2"], [], []),
    (["x2", "x5"], ["x2", "x5"], [], []),
    (["v2", "v1"], ["x1", "x2"], [], []),
    (["temp", "pressure"], ["temp", "pressure"], [SYMBOLIC], [SYMBOLIC]),
    (["v1", "v2"], ["T", "P"], [SYMBOLIC], [SYMBOLIC]),
    (["v1", "v2"], ["v1", "v2"], [SYMBOLIC], [SYMBOLIC]),
    (["v2", "v1"], ["v2", "v1"], [SYMBOLIC], [SYMBOLIC]),
    (["v1", "v3"], ["x1", "x3"], [SYMBOLIC], [SYMBOLIC]),
    (["x2", "x5"], ["x1", "x2"], [SYMBOLIC], [SYMBOLIC]),
    (["a", "x1"], ["x1", "x2"], [SYMBOLIC], [FIT, SYMBOLIC]),
    (["x2", "b"], ["x1", "x2"], [SYMBOLIC], [FIT, SYMBOLIC]),
    (["x2", "b"], None, [], [FIT]),
    (["sin", "b"], ["x1", "x2"], [PRICE, SYMBOLIC], [FIT, PRICE, SYMBOLIC]),
    (["sin", "b"], None, [PRICE], [FIT, PRICE]),
]


@pytest.fixture(scope="module")
def engine():
    from simplipy import SimpliPyEngine
    return SimpliPyEngine.load("acj-4-llm_0.15", install=True)


def _named(columns, law, eq_id="mine-1"):
    """A problem of the user's own: 2.5 times the first column plus the sine of the second."""
    x = np.random.default_rng(0).uniform(1.0, 5.0, (64, 2))
    y = 2.5 * x[:, 0] + np.sin(x[:, 1])
    return Problem.from_data(x[:40], y[:40], x_validation=x[40:], y_validation=y[40:], variables=columns, eq_id=eq_id,
                             expression=None if law is None else ["+", "*", "2.5", law[0], "sin", law[1]])


def _judged(engine, problem, named_columns):
    """The scores of the right answer, written in another order than the law."""
    from srbf.candidates import evaluate_prefix, read_expression
    from srbf.table import judge_snapshot
    from srbf.variable_renaming import skeleton_variable_names

    source = CatalogSource(_FakeSource([problem]))
    source.prepare(adapter=type("Adapter", (), {"simplipy_engine": engine})())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (sample,) = source
    columns, names, record = sample.metadata["variables"], skeleton_variable_names(sample.metadata["variables"]), dict(sample.metadata)
    try:
        prefix = (read_expression(engine, f"sin({columns[1]}) + 2.5*{columns[0]}", columns) if named_columns
                  else ["+", "sin", names[1], "*", "2.5", names[0]])
        y_pred, y_pred_val = evaluate_prefix(engine, prefix, names, sample.x_support, sample.x_validation)
        record.update(prediction_success=True, predicted_expression_prefix=prefix, y_pred=y_pred, y_pred_val=y_pred_val,
                      predicted_skeleton_prefix=normalize_skeleton(prefix))
    except ValueError:      # an answer srbf cannot read fails the problem, as in the adapter
        record.update(prediction_success=False, y_pred=None, y_pred_val=None, predicted_expression_prefix=None, predicted_skeleton_prefix=None)
    judged = judge_snapshot({key: [value] for key, value in record.items()}, engine=engine)
    return {FIT: bool(judged["numeric_recovery_fit"][0] and judged["numeric_recovery_val"][0] and judged["fvu_val"][0] < 1e-12),
            PRICE: judged["predicted_mdl"][0],
            SYMBOLIC: [judged[key][0] for key in ("symbolic_recovery", "symbolic_recovery_mask_fittable", "symbolic_recovery_mask_none")]}


@pytest.mark.parametrize("columns, law, by_position, by_name", NAMES)
def test_the_scores_that_a_right_answer_gets_wrong_for_its_problems_names(engine, columns, law, by_position, by_name):
    """What :func:`srbf.data_sources.misjudged_scores` says of a problem's names is what the judge does with them."""
    from srbf.data_sources import misjudged_scores
    from srbf.spelling import written_arity

    right = _judged(engine, _named(["v1", "v2"], None if law is None else ["x1", "x2"]), False)
    assert right[FIT] and right[PRICE] > 0 and right[SYMBOLIC] == ([None] * 3 if law is None else [True] * 3)
    problem = _named(columns, law)
    for named_columns, expected in ((False, by_position), (True, by_name)):
        judged = _judged(engine, problem, named_columns)
        assert [score for score in (FIT, PRICE, SYMBOLIC) if judged[score] != right[score]] == expected, (named_columns, judged)
        found = misjudged_scores(columns, problem.expression or (), written_arity(engine), named_columns=named_columns)
        assert (found[1].split("; ") if found else []) == expected, (named_columns, found)


def _warnings_of(source, engine, worker):
    source.prepare(adapter=type("Adapter", (), {"simplipy_engine": engine, **({"worker": "worker.py"} if worker else {})})())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        samples = list(source)
    return len(samples), [str(w.message) for w in caught if "can be judged wrong" in str(w.message)]


def test_a_run_warns_of_the_names_it_reads_and_is_never_refused(engine, tmp_path, monkeypatch):
    from symbolic_data import ProblemCatalog, resolver

    problems = [_named(["v1", "v2"], ["x1", "x2"], "good"), _named(["x2", "b"], None, "taken"),
                _named(["temp", "pressure"], ["temp", "pressure"], "own"), _named(["temp", "pressure"], ["temp", "pressure"], "again")]
    catalog = ProblemCatalog.from_problems(problems, name="mine")
    path = str(catalog.save(tmp_path / "mine.npz"))
    # a stand-in for both requests of the resolver: the repository's manifest, and the file it names
    monkeypatch.setattr(resolver, "fetch_manifest", lambda *, repo_id=None, **_: {"mine": {}} if repo_id == "user/repo" else {})
    monkeypatch.setattr(resolver, "_resolve_from_manifest", lambda name, entry, version, **_: resolver.ResolvedArtifact(
        path=path, name=name, source="huggingface", version=version, repo_id="user/repo"))
    for ref in (path, "user/repo:mine@1", catalog):
        n, by_position = _warnings_of(CatalogSource.from_catalog(ref), engine, worker=False)
        assert n == 4 and len(by_position) == 1
        assert "problem 'own'" in by_position[0] and "variables pressure, temp" in by_position[0] and SYMBOLIC in by_position[0]
        n, by_name = _warnings_of(CatalogSource.from_catalog(ref), engine, worker=True)
        assert n == 4 and len(by_name) == 2 and "problem 'taken'" in by_name[0] and FIT in by_name[0] and SYMBOLIC not in by_name[0]
        # only the problems the run reaches
        assert _warnings_of(CatalogSource.from_catalog(ref, target_size=1), engine, worker=True) == (1, [])
        assert _warnings_of(CatalogSource.from_catalog(ref, skip=3), engine, worker=True)[1][0].startswith("problem 'again'")
