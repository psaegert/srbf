"""E2E and NeSymReS hand over every candidate they hold when their fit returns, beside the answer they pick: through
srbf's adapters into a run's candidate store, on stand-ins shaped like the real classes (e2e_nesymres_standins.py). Each
is scored by the values the method itself calculates for it."""
import math
import time

import numpy as np
import pytest
from simplipy import SimpliPyEngine

import e2e_nesymres_standins as standins
from e2e_nesymres_standins import E2ERegressor, nesymres_output
from srbf import model_adapters
from srbf.candidates import STATUS_JUDGED, STATUS_UNREADABLE, CandidateRecorder, iter_candidates
from srbf.core import EvaluationSample
from srbf.metrics.numeric import fvu
from srbf.pricing import price_bits


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("acj-4-llm_0.15", install=True)


def _sample(law, n_columns=2, seed=0, names=None) -> EvaluationSample:
    rng = np.random.default_rng(seed)
    x, x_val = rng.uniform(0.5, 3.0, (64, n_columns)), rng.uniform(0.5, 3.0, (32, n_columns))
    names = names or [f"v{i + 1}" for i in range(n_columns)]           # as the srbf catalogs call their columns
    return EvaluationSample(x_support=x, y_support=law(x).reshape(-1, 1), x_validation=x_val,
                            y_validation=law(x_val).reshape(-1, 1),
                            metadata={"variables": names, "variable_names": names, "eval_row_index": 0})


def _e2e(engine, sample, candidates) -> dict:
    adapter = model_adapters.E2EAdapter(model_path="unused", simplipy_engine=engine)
    adapter._estimator = E2ERegressor(candidates)
    return adapter.evaluate_sample(sample).to_mapping()


def _nesymres(engine, sample, output, monkeypatch, width=3) -> dict:
    class _Model:                                                      # the network: moved to its device, never called
        def to(self, device):
            return self

    monkeypatch.setattr(model_adapters, "_HAVE_NESYMRES", True)
    adapter = model_adapters.NeSymReSAdapter(model=_Model(), fitfunc=lambda X, y: output, simplipy_engine=engine)
    adapter._max_variables = width                                     # as prepare reads it from the checkpoint's config
    return adapter.evaluate_sample(sample).to_mapping()


def _stored(engine, sample, record, tmp_path):
    """The run's side: the record's candidates judged and stored, and read back."""
    recorder = CandidateRecorder(tmp_path / "run.candidates", engine=engine)
    recorder.record(sample, record)
    recorder.close()
    (problem,) = iter_candidates(tmp_path / "run.candidates")
    return problem


def _law(x):
    return 2.0 * x[:, 0] + x[:, 1]


# ---- E2E ------------------------------------------------------------------------------------------------------------
E2E_CANDIDATES = [("BFGS", "add mul 2.0 x_0 x_1"), ("NoRef", "add mul 1.9 x_0 x_1"), ("BFGS", "mul 2.5 pow2 x_0"),
                  ("NoRef", "mul 0.1 inv x_1"), ("NoRef", "mul 3.0 x_7"), ("NoRef", "inv add x_0 mul -1.0 x_0")]


def test_e2e_hands_over_every_tree_it_holds_refined_and_not(engine, tmp_path):
    sample = _sample(_law)
    record = _e2e(engine, sample, E2E_CANDIDATES)
    assert record["prediction_success"], record.get("error")
    assert record["predicted_expression"] == "( ( 2.0 * x1 ) + x2 )"              # the answer: the tree E2E ranks first
    problem = _stored(engine, sample, record, tmp_path)
    assert problem.expressions == [
        "( ( 2.0 * x1 ) + x2 )", "( ( 1.9 * x1 ) + x2 )", "( 2.5 * ( x1 ) **2 )", "( 0.1 * 1/ ( x2 ) )",
        "( 3.0 * x8 )", "1/ ( ( x1 + ( -1.0 * x1 ) ) )"]
    assert problem.predicted == 0 and problem.prefixes[0] == list(record["predicted_expression_prefix"])
    assert problem.extras["refinement_type"] == ["BFGS", "NoRef", "BFGS", "NoRef", "NoRef", "NoRef"]
    # E2E's eighth variable, which the problem does not have, is priced as written, and E2E calculates with 0 for it; a pole
    # at every point is a miss
    assert list(problem.status) == [STATUS_JUDGED] * 6 and problem.own.all()
    assert problem.bits[4] == price_bits(engine, ["*", "3.0", "x8"])
    x = sample.x_validation
    values = [_law(x), 1.9 * x[:, 0] + x[:, 1], 2.5 * x[:, 0] ** 2, 0.1 / x[:, 1], np.zeros(len(x))]
    np.testing.assert_allclose(problem.fvu_val[:5], [fvu(sample.y_validation, v) for v in values], atol=1e-12)
    np.testing.assert_allclose(problem.formula_fvu_val[:4], problem.fvu_val[:4], atol=1e-12)
    assert math.isinf(problem.fvu_val[5]) and np.isnan(problem.formula_fvu_val[4]) and "x8" in problem.formula_reasons[4]


def test_each_e2e_tree_is_scored_by_what_e2es_function_gives_for_it(engine, tmp_path, monkeypatch):
    """Its values are shifted by the tree's length here, so that srbf's own calculation gives others."""
    sample, real = _sample(_law), standins.tree_to_numexpr_fn
    monkeypatch.setattr(standins, "tree_to_numexpr_fn", lambda tree: lambda x: real(tree)(x) + len(tree))
    record = _e2e(engine, sample, E2E_CANDIDATES)
    problem, x = _stored(engine, sample, record, tmp_path), sample.x_validation
    values = [_law(x) + 5, 1.9 * x[:, 0] + x[:, 1] + 5, 2.5 * x[:, 0] ** 2 + 4]
    np.testing.assert_allclose(problem.fvu_val[:3], [fvu(sample.y_validation, v) for v in values], atol=1e-12)
    assert record["validation_fvu"] == problem.fvu_val[0] > 1 > 1e-12 > problem.formula_fvu_val[0] == record["formula_fvu_val"]
    assert record["scored_values"] == "own"


def test_above_ten_columns_every_e2e_expression_names_the_columns_it_was_fitted_on(engine, tmp_path):
    """E2E reads the ten columns most correlated with the target and numbers them by that order. Its own trees in the
    problem's columns are renamed one name after another, so here x_0 -> x_1 and then x_1 -> x_0 makes both columns x1:
    the answer would be judged as another function than the one E2E fitted and predicts with."""
    sample = _sample(lambda x: 3.0 * x[:, 1] + 2.0 * x[:, 0], n_columns=12)        # x2 leads, x1 follows
    record = _e2e(engine, sample, [("BFGS", "add mul 3.0 x_0 mul 2.0 x_1"), ("NoRef", "mul 3.1 x_0"), ("NoRef", "x_1")])
    assert record["prediction_success"], record.get("error")
    assert record["predicted_expression"] == "( ( 3.0 * x2 ) + ( 2.0 * x1 ) )"
    problem = _stored(engine, sample, record, tmp_path)
    assert problem.expressions == ["( ( 3.0 * x2 ) + ( 2.0 * x1 ) )", "( 3.1 * x2 )", "x1"]
    x = sample.x_validation
    values = [record["y_pred_val"], 3.1 * x[:, 1], x[:, 0]]                        # the first: E2E's own predictions
    np.testing.assert_allclose(problem.fvu_val, [fvu(sample.y_validation, v) for v in values], atol=1e-12)
    assert problem.fvu_val[0] < 1e-12


def test_more_candidates_than_e2e_decodes_at_once_are_refused_before_the_checkpoint_loads(engine):
    """E2E's own rule for how many bags it decodes together gives 0 above 100,000 tokens, and every fit fails with
    "range() arg 3 must not be zero", which names neither setting."""
    for candidates, length in ((500, 200), (512, 195)):
        model_adapters.E2EAdapter(model_path="unused", simplipy_engine=engine, candidates_per_bag=candidates,
                                  max_generated_output_len=length)
    with pytest.raises(ValueError, match="candidates_per_bag 512 times max_generated_output_len 200 .* 195 or less"):
        model_adapters.E2EAdapter(model_path="unused", simplipy_engine=engine, candidates_per_bag=512)


def test_e2es_predict_gives_the_scored_values_after_the_clock(engine, monkeypatch):
    sample, delay = _sample(_law), 0.3
    monkeypatch.setattr(E2ERegressor, "predict", lambda self, X: time.sleep(delay) or 5.0 * X[:, 0])
    record = _e2e(engine, sample, E2E_CANDIDATES)
    assert record["prediction_success"] and record["fit_time"] < delay, record.get("error")
    np.testing.assert_array_equal(record["y_pred"], 5.0 * sample.x_support[:, :1])
    np.testing.assert_array_equal(record["y_pred_val"], 5.0 * sample.x_validation[:, :1])
    assert record["support_fvu"] == fvu(sample.y_support, record["y_pred"]) > 0.1 > 1e-12 > record["formula_fvu_fit"]
    assert record["validation_fvu"] == fvu(sample.y_validation, record["y_pred_val"]) > 0.1


def test_an_answer_e2es_predict_raises_for_has_no_values_and_the_row_says_why(engine, monkeypatch):
    def predict(self, X):
        raise MemoryError("numexpr")

    monkeypatch.setattr(E2ERegressor, "predict", predict)
    record = _e2e(engine, _sample(_law), E2E_CANDIDATES)
    assert record["prediction_success"] is True and np.isnan(record["y_pred_val"]).all() and record["validation_fvu"] == np.inf
    assert record["prediction_error"] == "MemoryError: numexpr"
    assert len(record["candidate_expressions"]) == len(E2E_CANDIDATES)             # what E2E found stays on record


def test_writing_e2es_trees_as_text_is_not_timed(engine, monkeypatch):
    """The clock stops once E2E holds its trees; the text of every one of them is written after it."""
    delay, write = 0.05, standins.NodeList.infix

    def slow(tree):
        time.sleep(delay)
        return write(tree)

    monkeypatch.setattr(standins.NodeList, "infix", slow)
    started = time.perf_counter()
    record = _e2e(engine, _sample(_law), E2E_CANDIDATES)
    assert len(record["candidate_expressions"]) == len(E2E_CANDIDATES)
    assert record["fit_time"] < delay and time.perf_counter() - started >= len(E2E_CANDIDATES) * delay


def test_an_e2e_answer_that_cannot_be_read_fails_the_row_and_its_candidates_stay(engine, tmp_path):
    sample = _sample(_law)
    record = _e2e(engine, sample, [("BFGS", "x_0 | x_1"), ("NoRef", "add mul 1.9 x_0 x_1")])   # two output dimensions
    assert record["prediction_success"] is False and record["error"].startswith("Failed to parse E2E expression")
    problem = _stored(engine, sample, record, tmp_path)
    assert problem.predicted == 0 and list(problem.status) == [STATUS_UNREADABLE, STATUS_JUDGED]


def test_a_missing_variable_never_takes_the_name_of_a_column(engine, monkeypatch):
    """The problem's second column is called x5. E2E's x_1 and NeSymReS's x_2 are that column; the fifth variable of
    either, which the problem does not have, is x8."""
    sample = _sample(_law, names=["x1", "x5"])
    record = _e2e(engine, sample, [("BFGS", "add x_0 x_1"), ("NoRef", "add x_0 x_4")])
    assert record["candidate_expressions"] == ["( x1 + x5 )", "( x1 + x8 )"]
    assert record["predicted_expression_prefix"] == ["+", "x1", "x5"]
    record = _nesymres(engine, sample, nesymres_output(["x_1 + x_2", "x_1 + x_5"], [0.0, 1.0]), monkeypatch, width=5)
    assert record["candidate_expressions"] == ["x1 + x5", "x1 + x8"]
    assert record["predicted_expression_prefix"] == ["+", "x1", "x5"]


def test_e2e_without_a_single_formula_fails_the_row_and_hands_nothing_over(engine):
    record = _e2e(engine, _sample(_law), None)
    assert record["prediction_success"] is False and record["error"]
    assert "candidate_expressions" not in record


# ---- NeSymReS -------------------------------------------------------------------------------------------------------
BEAMS = ["1.5*x_1 + x_2", "2.0*x_1 + x_2", "(x_1)*(x_2)", "log(-x_1)", "x_3 + 2.0*x_1"]
LOSSES = [0.8, 0.0, 4.0, float("nan"), 1.5]


def test_nesymres_hands_over_every_hypothesis_of_its_beam(engine, tmp_path, monkeypatch):
    sample = _sample(_law)
    record = _nesymres(engine, sample, nesymres_output(BEAMS, LOSSES), monkeypatch)
    assert record["prediction_success"], record.get("error")
    assert record["predicted_expression"] == "2.0*x1 + x2"                         # the answer: the smallest error
    problem = _stored(engine, sample, record, tmp_path)
    assert problem.expressions == ["1.5*x1 + x2", "2.0*x1 + x2", "(x1)*(x2)", "log(-x1)", "x3 + 2.0*x1"]
    assert problem.predicted == 1 and problem.prefixes[1] == list(record["predicted_expression_prefix"])
    np.testing.assert_array_equal(problem.extras["bfgs_loss"], LOSSES)             # the method's own, never judged with
    # the third column is NeSymReS's padding, no column of the problem: priced as written, and NeSymReS calculates with the
    # 1 its fit sets a column of zeros to; the logarithm has no value
    assert list(problem.status) == [STATUS_JUDGED] * 5 and problem.own.all() and np.isfinite(problem.bits[4])
    x = sample.x_validation
    values = [1.5 * x[:, 0] + x[:, 1], _law(x), x[:, 0] * x[:, 1]]
    np.testing.assert_allclose(problem.fvu_val[[0, 1, 2, 4]], [fvu(sample.y_validation, v) for v in (*values, 2.0 * x[:, 0] + 1)],
                               atol=1e-12)
    assert math.isinf(problem.fvu_val[3]) and np.isnan(problem.formula_fvu_val[4]) and "x3" in problem.formula_reasons[4]


def test_a_nesymres_hypothesis_is_calculated_as_its_fit_does(engine, monkeypatch):
    """bfgs.py: ``lambdify`` with every variable of the checkpoint, on torch tensors in double precision. A hypothesis that
    skips a variable has values, a column of nothing but zeros is 1, one without a variable has its number at every point."""
    x = np.array([[1.0, 2.0, 0.0], [3.0, 5.0, 0.0]])
    beams = ["x_2 + 1", "4.5", "x_1 + x_3", "exp(x_2)", "E*x_1", "x_1 + k_1"]           # E: SymPy's name of Euler's number
    calculated = [model_adapters._nesymres_values(beams, k, x).tolist() for k in range(5)]
    assert calculated == [[3.0, 6.0], [4.5, 4.5], [2.0, 4.0], [math.exp(2.0), math.exp(5.0)], [math.e, 3 * math.e]]
    with pytest.raises(NameError, match="k_1"):
        model_adapters._nesymres_values(beams, 5, x)


def test_nesymres_without_a_finite_fit_picks_no_answer_and_its_hypotheses_stay(engine, tmp_path, monkeypatch):
    """NeSymReS then returns one NaN in place of the list of losses, and no best hypothesis."""
    sample = _sample(_law)
    output = nesymres_output(["log(-x_1)", "x_1 + x_2"], [float("nan")] * 2)
    assert isinstance(output["all_bfgs_loss"], float) and output["best_bfgs_preds"] == []
    record = _nesymres(engine, sample, output, monkeypatch)
    assert record["prediction_success"] is False and record["error"] == "NeSymReS returned no expression"
    problem = _stored(engine, sample, record, tmp_path)
    assert problem.expressions == ["log(-x1)", "x1 + x2"] and problem.predicted is None
    assert all(math.isnan(loss) for loss in problem.extras["bfgs_loss"]) and len(problem.extras["bfgs_loss"]) == 2


def test_nesymres_whose_whole_beam_is_no_expression_hands_over_no_candidate(engine, monkeypatch):
    record = _nesymres(engine, _sample(_law), nesymres_output([], []), monkeypatch)
    assert record["prediction_success"] is False and record["candidate_expressions"] == []


def test_nesymres_rows_own_errors_are_against_the_clean_targets(engine, monkeypatch):
    from dataclasses import replace

    clean = _sample(_law)
    noisy = replace(clean, y_support_noisy=clean.y_support + 0.5, y_validation_noisy=clean.y_validation - 0.5)
    record = _nesymres(engine, noisy, nesymres_output(["2.0*x_1 + x_2"], [0.0]), monkeypatch)
    assert record["support_fvu"] < 1e-12 and record["validation_fvu"] < 1e-12
