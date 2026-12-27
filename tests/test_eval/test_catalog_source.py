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

FIT, PRICE, SYMBOLIC = "FVU, R² and numeric recovery (unless the method returns its own predictions)", "the price", "the symbolic scores"
#: columns, the variables of the law (None in place of one the law doesn't have, and for no law at all), and the scores a
#: right answer gets wrong: of a method that names the columns by position (E2E, NeSymReS), and of one that answers in the
#: columns' names (a worker) and has its answer evaluated by srbf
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
    # a column called like another one's position: only where the law uses this position
    (["a", "x1"], ["x1", "x2"], [SYMBOLIC], [FIT, SYMBOLIC]),
    (["a", "x1"], ["x1", None], [SYMBOLIC], [FIT, SYMBOLIC]),
    (["a", "x1"], [None, "x2"], [], []),
    (["x2", "b"], ["x1", "x2"], [SYMBOLIC], [FIT, SYMBOLIC]),
    (["x2", "b"], ["x1", None], [], []),
    # a law in other names, or none, doesn't tell which positions it uses
    (["a", "x1"], ["a", None], [SYMBOLIC], [FIT, SYMBOLIC]),
    (["x2", "b"], ["T", "P"], [SYMBOLIC], [FIT, SYMBOLIC]),
    (["x2", "b"], None, [], [FIT]),
    # a column called like an operator: only where the law uses this operator
    (["sin", "b"], ["x1", "x2"], [PRICE, SYMBOLIC], [FIT, PRICE, SYMBOLIC]),
    (["sin", "b"], ["x1", None], [], []),
    (["cos", "b"], ["x1", "x2"], [], []),
    (["exp", "log"], ["x1", "x2"], [], []),
]


@pytest.fixture(scope="module")
def engine():
    from simplipy import SimpliPyEngine
    return SimpliPyEngine.load("acj-4-llm_0.16", install=True)


@pytest.fixture(autouse=True)
def _nothing_warned_of(monkeypatch):
    """Every test starts as a process does."""
    monkeypatch.setattr("srbf.data_sources._WARNED", {})


def _named(columns, law, eq_id="mine-1"):
    """A problem of the user's own: 2.5 times the first column plus the sine of the second, or one of the two alone."""
    x = np.random.default_rng(0).uniform(1.0, 5.0, (64, 2))
    first, second = law or ["x1", "x2"]
    y = (0 if first is None else 2.5 * x[:, 0]) + (0 if second is None else np.sin(x[:, 1]))
    terms = [term for term, there in ((["*", "2.5", first], first), (["sin", second], second)) if there is not None]
    return Problem.from_data(x[:40], y[:40], x_validation=x[40:], y_validation=y[40:], variables=columns, eq_id=eq_id,
                             expression=None if law is None else ["+"] * (len(terms) - 1) + sum(terms, []))


def _judged(engine, problem, named_columns, law=None):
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
    there = [part is not None for part in law or ("x1", "x2")]
    infix = " + ".join(term for term, used in ((f"sin({columns[1]})", there[1]), (f"2.5*{columns[0]}", there[0])) if used)
    terms = [term for term, used in ((["sin", names[1]], there[1]), (["*", "2.5", names[0]], there[0])) if used]
    try:
        prefix = read_expression(engine, infix, columns) if named_columns else ["+"] * (len(terms) - 1) + sum(terms, [])
        y_pred, y_pred_val = evaluate_prefix(engine, prefix, names, sample.x_support, sample.x_validation)
        record.update(prediction_success=True, predicted_expression_prefix=prefix, y_pred=y_pred, y_pred_val=y_pred_val,
                      predicted_skeleton_prefix=normalize_skeleton(prefix))
    except ValueError:      # an answer srbf cannot read fails the problem, as in the adapter
        record.update(prediction_success=False, y_pred=None, y_pred_val=None, predicted_expression_prefix=None, predicted_skeleton_prefix=None)
    judged = judge_snapshot({key: [value] for key, value in record.items()}, engine=engine)
    return {FIT: bool(judged["numeric_recovery_fit"][0] and judged["numeric_recovery_val"][0] and judged["fvu_val"][0] < 1e-12),
            PRICE: judged["predicted_mdl"][0],
            SYMBOLIC: [judged[key][0] for key in ("symbolic_recovery", "symbolic_recovery_mask_fittable", "symbolic_recovery_mask_none")]}


def _wrong(engine, columns, law):
    """What the judge gets wrong for these names, of a method by position and of a worker: against the names v1, v2."""
    right = _judged(engine, _named(["v1", "v2"], law and [x and name for x, name in zip(law, ("x1", "x2"))]), False, law)
    assert right[FIT] and right[PRICE] > 0 and right[SYMBOLIC] == ([None] * 3 if law is None else [True] * 3)
    judged = [_judged(engine, _named(columns, law), named_columns, law) for named_columns in (False, True)]
    return [[score for score in (FIT, PRICE, SYMBOLIC) if scores[score] != right[score]] for scores in judged]


def _said(engine, columns, law, named_columns):
    from srbf.data_sources import misjudged_scores
    from srbf.spelling import written_arity

    found = misjudged_scores(columns, _named(columns, law).expression or (), written_arity(engine), named_columns=named_columns)
    return found[1].split("; ") if found else []


@pytest.mark.parametrize("columns, law, by_position, by_name", NAMES)
def test_the_scores_that_a_right_answer_gets_wrong_for_its_problems_names(engine, columns, law, by_position, by_name):
    """What :func:`srbf.data_sources.misjudged_scores` says of a problem's names is what the judge does with them."""
    assert _wrong(engine, columns, law) == [by_position, by_name]
    assert [_said(engine, columns, law, named_columns) for named_columns in (False, True)] == [by_position, by_name]


def test_nothing_is_said_of_an_operator_that_the_law_does_not_have(engine):
    """docs/benchmarks.md names this limit: an answer can use an operator that no law of the problem shows."""
    assert _wrong(engine, ["sin", "b"], None) == [[PRICE], [FIT, PRICE]]
    assert [_said(engine, ["sin", "b"], None, named_columns) for named_columns in (False, True)] == [[], []]


def test_a_worker_that_returns_its_own_predictions_is_scored_by_them(engine, tmp_path):
    from pathlib import Path

    from srbf.subprocess_adapter import SubprocessAdapter
    from srbf.worker import MODELS_DIR

    text = (Path(MODELS_DIR) / "example_worker.py").read_text()
    assert text.count('"y_pred": predict(x)') == text.count('"y_pred_val": predict(x_val)') == 1
    (tmp_path / "evaluated.py").write_text(text.replace('"y_pred": predict(x)', '"a": 0').replace('"y_pred_val": predict(x_val)', '"b": 0'))
    x = np.random.default_rng(0).uniform(1.0, 2.0, (64, 2))
    y = 2.5 * x[:, 0] + 0.5 * x[:, 1]
    problem = Problem.from_data(x[:40], y[:40], x_validation=x[40:], y_validation=y[40:], variables=["a", "x1"], eq_id="mine-1")
    fvu = {}
    for worker in ("example", str(tmp_path / "evaluated.py")):
        source, adapter = CatalogSource(_FakeSource([problem])), SubprocessAdapter(worker=worker, simplipy_engine=engine)
        try:
            adapter.prepare()
            source.prepare(adapter=adapter)
            with pytest.warns(RuntimeWarning, match="unless the method returns its own predictions|further problems"):
                (sample,) = source
            fvu[worker] = adapter.evaluate_sample(sample).to_mapping()["validation_fvu"]
        finally:
            adapter.close()
    own, evaluated = fvu.values()
    assert own < 1e-12 and evaluated > 0.1


#: a worker that knows the right answer, writes it in the columns' names and, with ``own``, returns its values too
RIGHT_ANSWER = """
import math


def fit(x, y, *, x_val, variables, meta, options, state):
    def predict(rows):
        return [2.5 * first + math.sin(second) for first, second in rows]
    own = {"y_pred": predict(x), "y_pred_val": predict(x_val)} if options["own"] else {}
    return {"expression": "2.5*%s + sin(%s)" % tuple(variables), **own}
"""


@pytest.mark.parametrize("columns, evaluated", [(["v1", "v2"], "right"), (["a", "x1"], "wrong"), (["sin", "b"], "none")])
def test_what_srbf_makes_of_a_workers_right_answer(engine, tmp_path, columns, evaluated):
    """The rows of docs/benchmarks.md on workers: with its own predictions the answer is scored right. Without them, a
    column called like another one's position gives a wrong FVU, and one called like an operator fails the problem."""
    from srbf.subprocess_adapter import SubprocessAdapter
    from srbf.table import judge_snapshot

    (tmp_path / "right_answer.py").write_text(RIGHT_ANSWER)
    judged = {}
    for own in (True, False):
        source = CatalogSource(_FakeSource([_named(columns, ["x1", "x2"])]))
        adapter = SubprocessAdapter(worker=str(tmp_path / "right_answer.py"), options={"own": own}, simplipy_engine=engine)
        try:
            adapter.prepare()
            source.prepare(adapter=adapter)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                (sample,) = source
            record = adapter.evaluate_sample(sample).to_mapping()
        finally:
            adapter.close()
        scores = judge_snapshot({key: [value] for key, value in record.items()}, engine=engine)
        judged[own] = {"answered": record["prediction_success"], "error": record.get("error"),
                       **{key: scores[key][0] for key in ("fvu_val", "numeric_recovery_val", "predicted_mdl", "symbolic_recovery_mask_fittable")}}
    named_right, priced = evaluated == "right", evaluated != "none"
    assert judged[True]["answered"] and judged[True]["fvu_val"] < 1e-12 and judged[True]["numeric_recovery_val"]
    assert judged[False]["answered"] == priced and bool(judged[False]["numeric_recovery_val"]) == named_right
    if evaluated == "none":
        assert "Failed to evaluate worker expression" in judged[False]["error"] and np.isnan(np.float64(judged[False]["fvu_val"]))
    else:
        assert (judged[False]["fvu_val"] < 1e-12) == named_right
    for scores in judged.values():
        assert (scores["predicted_mdl"] is not None and np.isfinite(scores["predicted_mdl"])) == priced
        assert bool(scores["symbolic_recovery_mask_fittable"]) == named_right


def test_the_warning_advises_names_that_every_method_takes(engine):
    """PySR refuses some names of one's own, so the warning names only those that always work."""
    _, (said,) = _warnings_of(CatalogSource(_FakeSource([_named(["temp", "pressure"], ["temp", "pressure"])])), engine)
    assert said.endswith("Call the columns v1, v2, ... and write the law in x1, x2, ... by position")


def _warnings_of(source, engine, worker=True):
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

    def warned(worker, **kwargs):
        monkeypatch.setattr("srbf.data_sources._WARNED", {})
        return _warnings_of(CatalogSource.from_catalog(ref, **kwargs), engine, worker)

    for ref in (path, "user/repo:mine@1", catalog):
        n, (own, again) = warned(worker=False)
        assert n == 4 and own.startswith("problem 'own'") and "variables pressure, temp" in own and SYMBOLIC in own
        assert again.startswith("further problems are concerned, the next one is 'again'") and SYMBOLIC in again
        n, (taken, own, again) = warned(worker=True)
        assert n == 4 and taken.startswith("problem 'taken'") and FIT in taken and SYMBOLIC not in taken
        assert own.startswith("problem 'own'") and again.startswith("further problems")
        # only the problems the run reaches
        assert warned(worker=True, target_size=1) == (1, [])
        assert [message[:15] for message in warned(worker=True, skip=3)[1]] == ["problem 'again'"]


def test_a_process_warns_twice_for_each_group_of_scores_however_many_names_and_sources_it_reads(engine):
    """A collection in which every problem has names of its own."""
    own = [_named([f"a{i}", f"b{i}"], [f"a{i}", f"b{i}"], f"own-{i}") for i in range(20)]
    taken = [_named([f"a{i}", "x1"], ["x1", "x2"], f"taken-{i}") for i in range(20)]
    n, said = _warnings_of(CatalogSource(_FakeSource(own + taken)), engine)
    assert n == 40 and [message.split(":")[0] for message in said] == [
        "problem 'own-0'", "further problems are concerned, the next one is 'own-1'",
        "problem 'taken-0'", "further problems are concerned, the next one is 'taken-1'"]
    assert _warnings_of(CatalogSource(_FakeSource(own)), engine) == (20, [])


def test_the_acceptance_check_does_not_warn_for_every_problem(engine):
    from srbf.draw_acceptance import OracleCheck

    check = OracleCheck(type("Adapter", (), {"simplipy_engine": engine})(), engine)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for i in range(20):
            check._sample(_named([f"a{i}", f"b{i}"], [f"a{i}", f"b{i}"], f"own-{i}"))
    assert [str(w.message).split(":")[0] for w in caught] == ["problem 'own-0'", "further problems are concerned, the next one is 'own-1'"]
