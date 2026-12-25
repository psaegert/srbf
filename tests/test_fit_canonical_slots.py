"""A canonical form keeps its fitted values adjustable. Under ``refine_scope='placeholders'`` a literal of the canonical
form that holds a fitted value (alone, or merged with a value the expression wrote) is a slot; a written value stays
written, also where the canonical form spells it otherwise (``* 0.5 x1`` -> ``/ x1 2``). flash-ansr 0.20.1 wrote the
fitted values of such a form as fixed numbers, with no slot left (``srbf.fit.candidate.canonicalize_fitted``)."""
from __future__ import annotations

import numpy as np
import pytest

import srbf.fit.candidate as candidate
from srbf.fit import ConstantLadderConfig, Refiner, canonicalize_fitted
from srbf.fit.candidate import _take_written, respell_result
from srbf.fit.scoring import same_predictions, score_row
from srbf.metrics.numeric import fvu
from srbf.oracle import refit_formula


@pytest.fixture(scope="module")
def engine():
    from simplipy import SimpliPyEngine

    return SimpliPyEngine.load("acj-4-llm_0.15", install=True)


def _carried(engine, expression, values, loss=0.0):
    return Refiner.from_serialized(simplipy_engine=engine, n_variables=1, expression=list(expression), n_inputs=1,
                                   fits=[(np.asarray(values, dtype=float), None, float(loss))],
                                   refine_scope="placeholders")


def _data(n=40):
    X = np.random.default_rng(0).uniform(0.5, 3.0, (n, 1))
    return X, 1.3 * X[:, 0]


def _constants(refiner):
    return np.asarray(refiner.all_constants_values[0][0], dtype=float).ravel()


def _same_prediction(a, b, X):
    np.testing.assert_allclose(a.predict(X).reshape(-1), b.predict(X).reshape(-1), rtol=1e-12)


def test_a_fitted_value_merged_with_a_written_one_is_a_slot(engine):
    X, _ = _data()
    expression = ["*", "2", "*", "<constant>", "x1"]
    fitted = _carried(engine, expression, [0.65])
    carried, canonical, changed, same = canonicalize_fitted(engine, fitted, expression, X, n_variables=1,
                                                            refine_scope="placeholders")
    assert changed and same and canonical == ["*", "<constant>", "x1"]
    np.testing.assert_allclose(_constants(carried), [1.3], rtol=1e-12)
    _same_prediction(carried, fitted, X)


@pytest.mark.parametrize("expression, kept, fitted_value", [
    # the canonical form writes `* 0.5 x1` as `/ x1 2`: the 2 is the written 0.5, the 0.8 the merged c1 c2
    (["+", "sin", "*", "0.5", "x1", "*", "<constant>", "*", "<constant>", "x1"], "2", 0.8),
    # the same with the half written as a fraction, `/ 1 2`
    (["+", "sin", "*", "/", "1", "2", "x1", "*", "<constant>", "*", "<constant>", "x1"], "2", 0.8),
    # and `+ x1 -3` as `- x1 3`: the 3 is the written -3, the 1.8 the merged x1 + c1 c2 x1
    (["+", "+", "x1", "-3", "*", "<constant>", "*", "<constant>", "x1"], "3", 1.8),
])
def test_a_written_value_the_canonical_form_spells_otherwise_stays_written(engine, expression, kept, fitted_value):
    X, _ = _data()
    fitted = _carried(engine, expression, [2.0, 0.4])
    carried, canonical, changed, same = canonicalize_fitted(engine, fitted, expression, X, n_variables=1,
                                                            refine_scope="placeholders")
    assert changed and not same
    assert canonical.count("<constant>") == 1 and kept in canonical
    np.testing.assert_allclose(_constants(carried), [fitted_value], rtol=1e-12)
    _same_prediction(carried, fitted, X)


@pytest.mark.parametrize("c, canonical_form", [
    (1.0, ["*", "2", "x1"]),           # 2 c = 2: the written 2 itself
    (-1.0, ["*", "-2", "x1"]),         # 2 c = -2: its negative
    (0.25, ["/", "x1", "2"]),          # 2 c = 1/2, spelled `/ x1 2`: its reciprocal
])
def test_a_fitted_value_equal_to_a_written_one_up_to_sign_or_reciprocal_is_read_as_written(engine, c,
                                                                                           canonical_form):
    """The documented limit of the rule: the merged value cannot be told from the written 2, so it stays as written
    and the canonical form has no slot."""
    X, _ = _data()
    expression = ["*", "2", "*", "<constant>", "x1"]
    fitted = _carried(engine, expression, [c])
    carried, canonical, changed, same = canonicalize_fitted(engine, fitted, expression, X, n_variables=1,
                                                            refine_scope="placeholders")
    assert changed and not same and canonical == canonical_form
    assert _constants(carried).size == 0
    _same_prediction(carried, fitted, X)


def test_a_literal_merged_from_written_values_only_is_read_as_fitted(engine):
    """The rule's other documented limit: the canonical form's literals are not traced back through the
    simplification, so a literal that merges written values only (``2 * 3`` -> ``6``) matches none of them and is a
    slot."""
    X, _ = _data()
    expression = ["*", "2", "*", "3", "x1"]
    fitted = _carried(engine, expression, [])
    carried, canonical, changed, same = canonicalize_fitted(engine, fitted, expression, X, n_variables=1,
                                                            refine_scope="placeholders")
    assert changed and not same and canonical == ["*", "<constant>", "x1"]
    np.testing.assert_allclose(_constants(carried), [6.0], rtol=1e-12)


def test_each_written_value_is_taken_once():
    remaining = ["2", "-3"]
    assert _take_written("2", remaining) and remaining == ["-3"]
    assert not _take_written("2", remaining)                 # the written 2 is spent; a second 2 is a fitted value
    assert _take_written("3", remaining) and remaining == []  # the negative of the written -3
    assert _take_written("0", ["0"])                          # a zero matches only as the same token
    assert not _take_written("0.0", ["0"])
    assert not _take_written("np.pi", ["3.141592653589793"])  # a symbol is matched by its token only


def test_a_collapse_of_placeholders_keeps_a_slot(engine):
    X, _ = _data()
    expression = ["/", "*", "<constant>", "x1", "<constant>"]
    carried, canonical, changed, same = canonicalize_fitted(engine, _carried(engine, expression, [2.6, 2.0]),
                                                            expression, X, n_variables=1, refine_scope="placeholders")
    assert changed and not same and canonical == ["*", "<constant>", "x1"]
    np.testing.assert_allclose(_constants(carried), [1.3], rtol=1e-12)


def test_a_merge_under_placeholders_is_refit(engine, monkeypatch):
    X, y = _data()
    expression = ["*", "2", "*", "<constant>", "*", "<constant>", "x1"]
    values = [2.0, 0.3]                                            # 2 c1 c2 = 1.2, off the optimum 1.3
    loss = float(np.mean((1.2 * X[:, 0] - y) ** 2))
    calls = []
    real = candidate.refit_merged
    monkeypatch.setattr(candidate, "refit_merged", lambda *a, **k: calls.append(1) or real(*a, **k))
    carried, canonical, changed, same = canonicalize_fitted(engine, _carried(engine, expression, values, loss),
                                                            expression, X, n_variables=1, refine_scope="placeholders",
                                                            y=y, seed=0)
    assert changed and not same and canonical == ["*", "<constant>", "x1"]
    assert calls == [1]                                            # the merged form is fitted as itself
    np.testing.assert_allclose(_constants(carried), [1.3], rtol=1e-8)


def test_the_ladder_child_keeps_its_fitted_constant(engine, monkeypatch):
    """A parent ``c1 * (c2 * x1)`` on y = 1.3 x1 and a ladder round that spells c1 = 2: the child's canonical form
    ``* c x1`` keeps the fitted 0.65, merged with the written 2, as its one constant."""
    X, y = _data()
    parent_expression = ["*", "<constant>", "*", "<constant>", "x1"]
    payload = {"constant_ladder": ConstantLadderConfig.from_mapping(True), "ranking_weights": {"mdl": 1e-2},
               "expression": parent_expression, "log_prob": -1.0, "y_variance": float(np.var(y)), "n_variables": 1,
               "method": "curve_fit_lm", "n_restarts": 1, "p0_noise": None, "p0_noise_kwargs": None}
    step_expression = ["*", "2", "*", "<constant>", "x1"]
    step = {"expression": step_expression, "refiner": _carried(engine, step_expression, [0.65]),
            "constant_count": 1, "complexity": 5, "mdl": 30000.0, "fvu": 1e-30, "score": -20.0,
            "spelling": "c0=2", "replaces_parent": False}
    result = {"fvu": 1e-30, "mdl": 31000.0, "score": -19.0}
    rounds = iter([step])
    monkeypatch.setattr(candidate, "respell_fitted_candidate", lambda **_: next(rounds, None))
    child = respell_result(payload, engine, _carried(engine, parent_expression, [2.0, 0.65]), X, y, result)
    assert child["expression"] == ["*", "<constant>", "x1"]
    assert len(child["fits"]) == 1
    np.testing.assert_allclose(child["fits"][0][0], [1.3], rtol=1e-12)
    assert child["constant_count"] == 1 and child["complexity"] == 3
    assert child["score"] == score_row({"fvu": step["fvu"], "expression": parent_expression, "constant_count": 1,
                                        "log_prob": payload["log_prob"], "mdl": step["mdl"]},
                                       payload["ranking_weights"])


@pytest.mark.parametrize("size", [1e-300, 1e-20, 1.0, 1e20, 1e300])
def test_two_predictions_are_compared_in_the_size_of_the_targets(size):
    y = size * np.asarray([1.5, -3.0, 0.0, 2.0])
    assert same_predictions(y, y + 1e-13 * size, y)
    assert not same_predictions(y, y + 1e-6 * size, y)
    assert not same_predictions(y, -y, y)
    assert same_predictions(np.asarray([1.0, np.nan, np.inf]), np.asarray([1.0, np.nan, np.inf]), y)
    assert not same_predictions(np.asarray([1.0, np.nan]), np.asarray([1.0, 2.0]), y)
    assert not same_predictions(np.asarray([1.0, np.inf]), np.asarray([1.0, -np.inf]), y)


class _Miscanonical:
    """An engine whose canonical form of ``c * (x1 + x1)`` is ``c * x1``: shorter, and half as large."""

    def __init__(self, engine):
        self._engine = engine

    def __getattr__(self, name):
        return getattr(self._engine, name)

    def simplify(self, tokens, *args, **kwargs):
        return ["*", tokens[1], "x1"]


@pytest.mark.parametrize("size", [1e-20, 1.0, 1e20])
@pytest.mark.parametrize("with_targets", [True, False])
def test_a_canonical_form_with_other_predictions_is_refused_at_every_size(engine, size, with_targets):
    X, _ = _data()
    expression = ["*", "<constant>", "+", "x1", "x1"]
    fitted = _carried(engine, expression, [1.3 * size])
    y = fitted.predict(X).reshape(-1)
    result = canonicalize_fitted(_Miscanonical(engine), fitted, expression, X, n_variables=1, refine_scope="placeholders",
                                 y=y if with_targets else None)
    assert result == (fitted, expression, False, True)


@pytest.mark.parametrize("size", [1e-20, 1.0])
@pytest.mark.parametrize("seed", range(4))
def test_an_answer_has_the_error_its_score_claims(engine, size, seed):
    """SimpliPy writes ``c x2 (1 - x1) / (x1 + 2)`` with ``x1 - 1``: the fitted constant then has the other sign."""
    rng = np.random.default_rng(0)
    X = np.stack([rng.uniform(1.5, 4.0, 64), size * rng.uniform(1.0, 2.0, 64)], axis=1)
    y = 0.07599088773175333 * X[:, 1] * (1.0 - X[:, 0]) / (X[:, 0] + 2.0)
    law = ["/", "*", "0.07599088773175333", "*", "x2", "-", "1", "x1", "+", "x1", "2"]
    best = refit_formula(law, X, y, engine=engine, refine={"n_restarts": 2}, seed=seed).best
    assert fvu(y, best.predict(X).reshape(-1)) == pytest.approx(best.fvu, rel=1e-6, abs=1e-25)
