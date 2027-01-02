"""Every candidate formula a method ends with, stored next to the run's results and judged by srbf itself.

A method answers each problem with one expression, the record's prediction, and often ends with more: a hall of fame,
a Pareto front, the samples or beams it fitted. A run keeps all of them, problem by problem, and judges every one the
way it judges a prediction: its price in bits as written (:func:`srbf.pricing.price_bits`, the one price srbf computes,
of the candidate as the engine's reader reads it), its FVU on the fitting and on the held-out points
(:func:`srbf.metrics.numeric.fvu`, against the targets the table judges with) and whether it could be read, predicted
with and priced at all (``status``, with the reason when it could not). The FVU is that of the values the method's own
prediction gives for the candidate (:mod:`srbf.own_prediction`), and the FVU of the written formula stands beside it; for a
method without a prediction call of its own the formula's is the FVU. Every other number a method reports about its own
candidates is never used.

Who hands what over:

* a worker returns ``candidates`` beside (or instead of) its ``expression`` (the protocol in :mod:`srbf.worker.runner`);
  the subprocess adapter passes them on with the expression as the prediction;
* an adapter inside srbf's environment puts them into its record (:data:`CANDIDATE_FIELDS`); the Flash-ANSR adapter
  hands over every candidate it fitted;
* an adapter that hands over nothing has its prediction as its only candidate.

The run takes the candidates out of the record after the method's call, so judging them is never part of ``fit_time``,
and appends them, one record per problem, to the log of its result file in the run's store: ``choices_000064.pkl``
writes ``choices_000064.candidates/choices_000064.log`` (:func:`candidate_store_path`; each shard of the run writes a
log of its own into the same directory). A problem is filed under its row, and in a run over the problems of many
catalogs (the timing order) under its catalog and row (:data:`ProblemKey`). :func:`iter_candidates` and
:func:`load_candidates` read a run's judged candidates back as arrays, problem by problem; :func:`rejudge_candidates`
judges a stored run again when the judge changes (another price, say), from the stored strings and the points the result
file keeps.
"""
from __future__ import annotations

import atexit
import contextlib
import functools
import glob
import hashlib
import importlib
import json
import math
import operator
import os
import pickle
import re
import struct
import threading
import time
import warnings
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Container, Iterable, Iterator, Mapping, Sequence, TypeVar

import numpy as np

from srbf.metrics.numeric import fvu
from srbf.own_prediction import OwnPrediction, points_replaced, values_of_row
from srbf.pricing import pricer
from srbf.table import judge_dependencies
from srbf.time_limit import available, run_within
from srbf.variable_renaming import (
    rename_named_variables, rename_named_variables_in_infix, rename_prediction, skeleton_variable_names)

#: Bumped whenever a stored problem's columns change meaning. 2: ``fvu_fit`` and ``fvu_val`` are those of the method's own
#: values, and ``formula_fvu_fit`` and ``formula_fvu_val`` those of the written formula. A record of format 1 has the
#: formula's only.
STORE_FORMAT = 2
#: The candidate store of ``<dir>/choices_000064.pkl`` is ``<dir>/choices_000064.candidates``.
STORE_SUFFIX = ".candidates"
#: Bumped whenever a judgement changes without a change to srbf's source (it is part of the judge's fingerprint).
JUDGE_VERSION = 1

#: Seconds the judge spends on one candidate (reading, pricing and evaluating it) before it gives up on it: the
#: candidate is unevaluable, with the reason, and the judge goes on with the next one (:func:`judge_candidates`). A candidate
#: usually takes half a millisecond, so the limit also holds on a slow or busy machine.
JUDGE_TIMEOUT_S = 300.0

STATUS_JUDGED = 0        # read, predicted with and priced
STATUS_UNREADABLE = 1    # the judge's engine cannot read it (a function outside the vocabulary, a placeholder, ...)
STATUS_UNEVALUABLE = 2   # read, but evaluating it on the points raised (only where the formula's values are scored); or
#                          reading and pricing it took over JUDGE_TIMEOUT_S
STATUS_UNPRICED = 3      # read and predicted with, but the engine gives it no finite price
STATUS_NO_PREDICTION = 4  # the method's own prediction gave no values: it raised, ended the process or did not return
STATUS_LOST = 5          # srbf never made the call: the worker had ended in the call for an earlier candidate
STATUS_WAITING = 6       # stored by a run that leaves the judging to `srbf rejudge`
STATUS_NAMES = ("judged", "unreadable", "unevaluable", "unpriced", "no prediction", "lost", "waiting")

#: How a candidate is written: ``infix`` in the column names the method was handed (what a worker returns), or
#: ``prefix`` tokens joined by spaces in ``x1, x2, ...`` by column position (what srbf's in-process adapters keep).
NOTATIONS = ("infix", "prefix")

#: The record keys through which an adapter hands its candidates to the run, which takes them out of the record:
#: ``candidate_expressions`` (list of strings), ``candidate_notation`` (one of :data:`NOTATIONS`, default ``infix``),
#: ``candidate_variables`` (the column names the method was handed; default the record's ``variables``),
#: ``candidate_prediction`` (the index of the method's own pick among them, or None), ``candidates_dropped`` (how
#: many entries the method returned without a string), ``candidate_extras`` (what the method knows about each) and
#: ``candidate_predictions`` (an :class:`srbf.own_prediction.OwnPrediction` for each, or None where the formula's values
#: are scored).
CANDIDATE_FIELDS = ("candidate_expressions", "candidate_notation", "candidate_variables", "candidate_prediction",
                    "candidates_dropped", "candidate_extras", "candidate_predictions")


# ---- reading an expression ----------------------------------------------------------------------------------------
# SymPy's printer, and with it most methods, spells two things differently from the engine's reader.
_PRINTER_SPELLINGS = ((re.compile(r"\bAbs\("), "abs("), (re.compile(r"(?<![\w.])E(?![\w.(])"), "e"))


def spell_expression(expression: str, variables: Sequence[str]) -> str:
    """A method predicts in the column names it was handed (PySR spells them ``v1, v2`` on a catalog that calls its
    columns that); the ground truth spells the same columns ``x1, x2, ...``, so the expression is mapped back before
    anything is judged, and the printers' constant names are written as the engine reads them."""
    expression = rename_named_variables_in_infix(expression, variables)
    for pattern, spelling in _PRINTER_SPELLINGS:      # after the renaming: a variable named E stays a variable
        expression = pattern.sub(spelling, expression)
    return expression


def unknown_symbols(prefix: Sequence[str], operator_arity: Mapping[str, int]) -> list[str]:
    """Tokens the judge cannot read: not a head of ``operator_arity`` (the engine's
    :func:`srbf.spelling.written_arity`: its operators and the functions its config defines), ``sqrt``, a variable, a
    number or a named constant."""
    def known(token: str) -> bool:
        if token in operator_arity or token in ("sqrt", "np.pi", "np.e", "<constant>") or re.fullmatch(r"x\d+", token):
            return True
        try:
            float(token)
            return True
        except ValueError:
            return False
    return sorted({str(token) for token in prefix if not known(str(token))})


def read_spelled(engine: Any, expression: str, variables: Sequence[str]) -> list[str]:
    """The engine's prefix of an infix expression already passed through :func:`spell_expression`, as written; raises
    when the judge cannot read it.

    The prefix is what the engine's reader returns, the variables in the ground truth's names: the written form that
    :func:`srbf.pricing.price_bits` prices. The one rewrite is the square root of an engine that does not define
    ``sqrt`` (:func:`srbf.spelling.spell_square_roots`)."""
    from srbf.spelling import spell_square_roots, written_arity

    # read_infix, not the raw infix_to_prefix: the reader's own tokens ('**', 'neg' on a
    # literal) are not the engine grammar, and simplify/complexity refuse them. The reader
    # takes any identifier as a variable, so the map runs FIRST: everything downstream --
    # the canonical form, the price, the judge -- then sees one spelling.
    prefix = rename_named_variables(list(engine.read_infix(expression)), variables) or []
    prefix = [str(token) for token in prefix]
    arity = written_arity(engine)
    unknown = unknown_symbols(prefix, arity)
    if unknown:
        functions = sorted({k for k in arity if k.isalpha()} | {"sqrt"})
        raise ValueError(f"the judge does not read {', '.join(unknown)}; it reads + - * / ** and the functions "
                         f"{' '.join(functions)}")
    # SymPy and most methods print the square root as sqrt(...); an engine that does not define it would pass the
    # bare token on to a walk that rejects it.
    return spell_square_roots(prefix, arity)


def read_expression(engine: Any, expression: str, variables: Sequence[str]) -> list[str]:
    """The prefix the judge reads from a method's infix string in the column names ``variables``."""
    return read_spelled(engine, spell_expression(expression, variables), variables)


#: The operators an engine's config may name by their Python symbol instead of a callable.
_SYMBOL_OPERATORS: dict[str, Any] = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
                                     "**": operator.pow}


class _Operators:
    """An engine's operators as Python callables: ``arity`` and ``call`` by realization, and ``namespace``, what a
    realization or a literal is evaluated in. One of these serves every candidate of a problem."""

    def __init__(self, engine: Any) -> None:
        import simplipy
        import simplipy.operators  # noqa: F401 - operator realizations reference it by dotted name

        self.namespace: dict[str, Any] = {"np": np, "numpy": np, "math": math, "simplipy": simplipy}
        for root in getattr(engine, "_realization_roots", {}) or {}:
            try:
                self.namespace.setdefault(root, importlib.import_module(root))
            except Exception:  # noqa: BLE001 - an unimportable root surfaces as NameError in call()
                pass
        self.arity = {str(realization): int(engine.operator_arity[name])
                      for name, realization in engine.operator_realizations.items() if name in engine.operator_arity}
        self._known: dict[str, Any] = dict(_SYMBOL_OPERATORS)

    def call(self, realization: str) -> Any:
        if realization not in self._known:
            self._known[realization] = eval(realization, self.namespace)  # noqa: S307 - the engine's own realizations
        return self._known[realization]


def _function_of(engine: Any, prefix: Sequence[str], variables: Sequence[str], operators: _Operators | None = None) -> Any:
    """``prefix`` as a Python function of ``variables``: the engine's operator realizations applied token by token, from
    the last to the first, each to the values of its arguments.

    These are the operations of the engine's compiled code, on the same numbers, so the values are its values bit for
    bit. Compiled code is Python text in which every operator is a call, ``simplipy.operators.add(a, b)``, and Python's
    parser refuses more than 200 nested brackets: a sum of 200 terms could not be evaluated. Here an expression may be
    of any length and depth. A literal is read as its nearest float64, a whole number up to 2^53 as an integer, as
    the engine's own compile entry reads it."""
    from simplipy.utils import evaluator_literal

    operators = _Operators(engine) if operators is None else operators
    column = {str(name): i for i, name in enumerate(variables)}

    # each step: (a callable and its arity) or (None and a column's index) or (None, None and a number)
    steps: list[tuple[Any, int | None, Any]] = []
    waiting = 0
    for token in reversed(engine.to_realization(list(prefix))):
        n = operators.arity.get(token, 0)
        if waiting < n:
            raise ValueError(f"{token} lacks an argument")
        waiting += 1 - n
        if n:
            steps.append((operators.call(token), n, None))
        elif token in column:
            steps.append((None, column[token], None))
        else:
            steps.append((None, None, eval(evaluator_literal(token), operators.namespace)))  # noqa: S307 - a literal
    if waiting != 1:
        raise ValueError(f"{waiting} expressions where one belongs")

    def function(*columns: Any) -> Any:
        stack: list[Any] = []
        for call, n, number in steps:
            if call is not None:
                stack.append(call(*[stack.pop() for _ in range(n or 0)]))
            else:
                stack.append(number if n is None else columns[n])
        return stack[0]

    return function


def evaluate_prefix(engine: Any, prefix: Sequence[str], variables: Sequence[str], *arrays: np.ndarray,
                    operators: _Operators | None = None) -> tuple[np.ndarray, ...]:
    """Evaluate a prefix expression (numeric constants inlined) on each array of rows with the
    engine's own operator realizations; one ``(n, 1)`` column per array, empty for empty input. A function the
    engine's config defines (``sqrt``) is evaluated as its definition (``engine.to_realization``). An expression of any
    length is evaluated (:func:`_function_of`). ``operators``: the engine's, for a caller with many expressions."""
    from simplipy.utils import safe_f

    function = _function_of(engine, prefix, variables, operators)
    outputs = []
    for array in arrays:
        rows = np.asarray(array, dtype=float)
        if rows.ndim != 2 or rows.shape[0] == 0:
            outputs.append(np.empty((0, 1), dtype=float))
            continue
        with np.errstate(all="ignore"):
            values = safe_f(function, rows)
        outputs.append(np.asarray(values, dtype=float).reshape(-1, 1))
    return tuple(outputs)


def formula_values(engine: Any, text: str, notation: str, variables: Sequence[str], *arrays: np.ndarray
                   ) -> tuple[np.ndarray, ...]:
    """The values of a candidate's text on each ``(n, d)`` array, read and evaluated as :func:`judge_candidates` does;
    ``variables`` are the problem's column names."""
    variables = [str(v) for v in variables]
    return evaluate_prefix(engine, _read_candidate(engine, text, notation, variables), skeleton_variable_names(variables),
                           *arrays)


def candidate_texts(candidates: Sequence[Any] | None) -> tuple[list[str], int]:
    """A worker's candidates as strings, every one of them, in the worker's order, whatever their number or length;
    and how many entries were missing (``None``: the worker had no string for that candidate), which it counts in
    ``candidates_dropped``."""
    kept: list[str] = []
    missing = 0
    for candidate in candidates or []:
        if candidate is None:
            missing += 1
            continue
        kept.append(str(candidate))
    return kept, missing


def aligned_extras(extras: Mapping[str, Sequence[Any]] | None, candidates: Sequence[Any] | None) -> dict[str, list[Any]]:
    """A method's per-candidate values (``candidate_extras``: a name to one value per candidate), without the entries of
    the candidates :func:`candidate_texts` leaves out (``None``). A value list of another length than the candidates
    raises: values that cannot be matched to their candidates are not stored."""
    if not extras:
        return {}
    if not isinstance(extras, Mapping):
        raise TypeError(f"candidate_extras must map a name to one value per candidate, got {type(extras).__name__}")
    listed = list(candidates or [])
    out: dict[str, list[Any]] = {}
    for name, values in extras.items():
        values = list(values)
        if len(values) != len(listed):
            raise ValueError(f"candidate_extras[{name!r}] has {len(values)} values for {len(listed)} candidates")
        out[str(name)] = [value for value, candidate in zip(values, listed) if candidate is not None]
    return out


# ---- judging --------------------------------------------------------------------------------------------------------
def _filled(values: Any, n: int, fill: Any, dtype: Any) -> np.ndarray:
    return np.full(n, fill, dtype=dtype) if values is None else np.asarray(values, dtype=dtype)


@dataclass
class Judgement:
    """srbf's judgement of a list of candidates, one entry per candidate in the order given.

    ``fvu_fit`` and ``fvu_val`` are what is scored: the FVU of the values the method's own prediction gave where ``own`` is
    True, and that of the written formula where the method has no such call. The formula's stands in ``formula_fvu_fit`` and
    ``formula_fvu_val`` either way."""

    prefixes: list[str]          # the prefix the judge read, tokens joined by spaces ('' when unreadable)
    reasons: list[str]           # why a candidate is not judged ('' when it is)
    bits: np.ndarray             # float64, the price in bits; NaN when unreadable or unpriced
    fvu_fit: np.ndarray          # float64, the scored FVU on the fitting points; NaN when there are no values
    fvu_val: np.ndarray          # float64, the scored FVU on the held-out points; NaN without values or such points
    status: np.ndarray           # uint8, STATUS_*
    own: Any = None              # bool, whether the method's own values are scored (default: none is)
    formula_fvu_fit: Any = None  # float64, FVU of the written formula on the fitting points (default: fvu_fit)
    formula_fvu_val: Any = None  # float64, the same on the held-out points (default: fvu_val)
    formula_reasons: Any = None  # why the written formula has no FVU where the method's own values are scored
    replaced_fit: Any = None     # int64, fitting points with a finite value of the method's own and none of the formula's
    replaced_val: Any = None     # int64, the same among the held-out points

    def __post_init__(self) -> None:
        n = len(self.prefixes)
        self.own = _filled(self.own, n, False, bool)
        self.formula_fvu_fit = np.array(self.fvu_fit if self.formula_fvu_fit is None else self.formula_fvu_fit, dtype=np.float64)
        self.formula_fvu_val = np.array(self.fvu_val if self.formula_fvu_val is None else self.formula_fvu_val, dtype=np.float64)
        self.formula_reasons = [""] * n if self.formula_reasons is None else list(self.formula_reasons)
        self.replaced_fit = _filled(self.replaced_fit, n, 0, np.int64)
        self.replaced_val = _filled(self.replaced_val, n, 0, np.int64)

    def __len__(self) -> int:
        return len(self.prefixes)

    @classmethod
    def waiting(cls, n: int) -> "Judgement":
        """The state of ``n`` candidates that nothing has judged yet."""
        nothing = np.full(n, np.nan)
        return cls(prefixes=[""] * n, reasons=["not judged yet: srbf rejudge does it"] * n, bits=nothing, fvu_fit=nothing.copy(),
                   fvu_val=nothing.copy(), status=np.full(n, STATUS_WAITING, dtype=np.uint8))


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    return (f"{type(exc).__name__}: {text.splitlines()[0]}" if text else type(exc).__name__)[:300]


def _read_candidate(engine: Any, text: str, notation: str, variables: Sequence[str]) -> list[str]:
    """The prefix the judge prices and evaluates: read as written, in the ground truth's variable names, in the form the
    table stores and judges a prediction in (``normalize_expression``, then the engine's ``convert_expression``)."""
    from symbolic_data.token_ops import normalize_expression

    from srbf.spelling import engine_spelling, written_arity

    if notation == "infix":
        prefix = read_expression(engine, text, variables)
    elif notation == "prefix":
        arity = written_arity(engine)
        prefix = engine_spelling(rename_prediction(text.split(), variables) or [], arity)
        unknown = unknown_symbols(prefix, arity)
        if unknown:
            raise ValueError(f"the judge does not read {', '.join(unknown)}")
    else:
        raise ValueError(f"unknown notation {notation!r}; one of {', '.join(NOTATIONS)}")
    if not prefix:
        raise ValueError("an empty expression")
    if "<constant>" in prefix:
        raise ValueError("a placeholder where a fitted constant belongs: candidates carry their constants")
    prefix = list(normalize_expression(list(prefix)))
    try:
        prefix = list(engine.convert_expression(prefix))
    except Exception:  # noqa: BLE001 - as the table does: a prefix the conversion refuses is judged as read
        pass
    return [str(token) for token in prefix]


def judge_candidates(expressions: Sequence[str], *, engine: Any, variables: Sequence[str], x_fit: Any, y_fit: Any,
                     x_val: Any = None, y_val: Any = None, notation: str = "infix",
                     own: Iterable[OwnPrediction | None] | None = None, earlier: "Judgement | CandidateSet | None" = None,
                     timeout: float | None = JUDGE_TIMEOUT_S) -> Judgement:
    """Judge every candidate as srbf judges a prediction.

    ``variables`` are the column names the method was handed; ``x_fit``/``y_fit`` and ``x_val``/``y_val`` the fitting
    and held-out points and the targets the table judges with (the noiseless ones). A candidate is read by the engine and
    priced as written by :func:`srbf.pricing.price_bits`. ``own`` holds the values of the method's own prediction, one
    :class:`~srbf.own_prediction.OwnPrediction` per candidate (taken one by one, as the judge needs them). Their FVU
    (:func:`srbf.metrics.numeric.fvu` on every point, so a non-finite value anywhere gives ``inf``) is what is scored, and a
    candidate for which the method's call gave none has failed. The written formula is evaluated with the engine's
    realizations and its FVU stored beside it. For a candidate without an entry (None) the formula's FVU is what is scored.
    The held-out FVU is NaN for a problem without held-out points. A candidate that the engine refuses to price is unpriced,
    with the engine's reason.

    ``earlier``: an earlier judgement of the same candidates, whose FVUs of the method's own values stand, for a judge that
    has the formulas and no longer the values (:func:`rejudge_candidates`).

    One candidate's text gets ``timeout`` seconds (None: no limit) for all of it: reading, pricing, evaluating. What is
    not finished by then is missing, with the reason, and the judge goes on with the next one. The limit is
    :func:`srbf.time_limit.run_within`'s; a judgement outside the main thread has none."""
    n = len(expressions)
    predicted = None if own is None else iter(own)
    if earlier is not None and len(earlier) != n:
        raise ValueError(f"an earlier judgement of {len(earlier)} candidates for {n} candidates")
    X_fit = np.asarray(x_fit, dtype=float)
    if X_fit.ndim == 1:
        X_fit = X_fit.reshape(-1, 1)
    X_val = np.asarray(x_val if x_val is not None else np.empty((0, X_fit.shape[1])), dtype=float)
    if X_val.ndim != 2:
        X_val = X_val.reshape(-1, X_fit.shape[1]) if X_val.size else np.empty((0, X_fit.shape[1]))
    Y_fit = np.asarray(y_fit, dtype=float).reshape(-1)
    Y_val = np.asarray(y_val if y_val is not None else [], dtype=float).reshape(-1)
    has_val = X_val.shape[0] > 0 and Y_val.size == X_val.shape[0]
    variables = [str(v) for v in variables]
    names = skeleton_variable_names(variables)
    price, operators = pricer(engine), _Operators(engine)

    prefixes, reasons, formula_reasons = [""] * n, [""] * n, [""] * n
    bits, fvu_fit, fvu_val, formula_fit, formula_val = (np.full(n, np.nan) for _ in range(5))
    replaced_fit, replaced_val = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    scored_own, status = np.zeros(n, dtype=bool), np.zeros(n, dtype=np.uint8)
    values: list[np.ndarray | None] = [None, None]      # the current formula's, on the fitting and on the held-out points

    def own_values(i: int, given: OwnPrediction | None) -> None:
        """The FVUs of the method's own values, and the status of a candidate that has none."""
        if given is not None:
            scored_own[i] = True
            if given.fit is not None:
                fvu_fit[i] = fvu(Y_fit, given.fit)
            if has_val and given.val is not None:
                fvu_val[i] = fvu(Y_val, given.val)
            if given.error is not None:
                status[i], reasons[i] = STATUS_LOST if given.lost else STATUS_NO_PREDICTION, given.error[:300]
        elif earlier is not None and earlier.own[i]:
            scored_own[i], fvu_fit[i], fvu_val[i] = True, earlier.fvu_fit[i], earlier.fvu_val[i]
            replaced_fit[i], replaced_val[i] = earlier.replaced_fit[i], earlier.replaced_val[i]
            if earlier.status[i] in (STATUS_NO_PREDICTION, STATUS_LOST):
                status[i], reasons[i] = earlier.status[i], earlier.reasons[i]

    def text(i: int, expression: str) -> None:
        """What the judge makes of the candidate's text: its prefix, its price, and the formula's values."""
        try:
            prefix = _read_candidate(engine, expression, notation, variables)
        except Exception as exc:  # noqa: BLE001 - a candidate the engine cannot read is a judged outcome
            formula_reasons[i] = _first_line(exc)
            status[i], reasons[i] = status[i] or STATUS_UNREADABLE, reasons[i] or _first_line(exc)
            return
        prefixes[i] = " ".join(prefix)
        refusals: list[str] = []
        bits[i] = price(prefix, refusals=refusals)
        if not np.isfinite(bits[i]) and not status[i]:
            # the engine's refusal says why (a head its written price does not read, say)
            status[i], reasons[i] = STATUS_UNPRICED, (f"the engine does not price it: {refusals[0]}"[:300] if refusals
                                                      else "the engine gives no finite price")
        try:
            y_hat_fit, y_hat_val = evaluate_prefix(engine, prefix, names, X_fit, X_val, operators=operators)
            if y_hat_fit.shape[0] != X_fit.shape[0] or (has_val and y_hat_val.shape[0] != X_val.shape[0]):
                raise ValueError("the expression does not give one value per point")
        except Exception as exc:  # noqa: BLE001 - evaluation errors vary
            formula_reasons[i] = _first_line(exc)
            if not scored_own[i]:
                status[i], reasons[i] = STATUS_UNEVALUABLE, _first_line(exc)
            return
        formula_fit[i] = fvu(Y_fit, y_hat_fit)
        if has_val:
            formula_val[i] = fvu(Y_val, y_hat_val)
        values[:] = [y_hat_fit, y_hat_val]

    limit = timeout if available() else None
    for i, expression in enumerate(expressions):
        try:
            given = None if predicted is None else next(predicted)
        except StopIteration:
            raise ValueError(f"{i} predictions of the method's own for {n} candidates") from None
        own_values(i, given)
        values[:] = [None, None]
        done, _ = run_within(limit, functools.partial(text, i, str(expression)))
        if not done:
            formula_fit[i] = formula_val[i] = np.nan
            values[:] = [None, None]
            formula_reasons[i] = f"judging it took longer than {timeout:g} s"
            if not scored_own[i] or (not status[i] and not np.isfinite(bits[i])):
                status[i], reasons[i] = STATUS_UNEVALUABLE, formula_reasons[i]
        if given is not None:
            replaced_fit[i] = points_replaced(given.fit, values[0])
            replaced_val[i] = points_replaced(given.val, values[1]) if has_val else 0
        if not scored_own[i]:
            fvu_fit[i], fvu_val[i], formula_reasons[i] = formula_fit[i], formula_val[i], ""
    if predicted is not None and next(predicted, predicted) is not predicted:
        raise ValueError(f"more than {n} predictions of the method's own for {n} candidates")
    return Judgement(prefixes, reasons, bits, fvu_fit, fvu_val, status, own=scored_own, formula_fvu_fit=formula_fit,
                     formula_fvu_val=formula_val, formula_reasons=formula_reasons, replaced_fit=replaced_fit,
                     replaced_val=replaced_val)


def candidate_judge_fingerprint() -> str:
    """Names the candidate judge: the source of every srbf module :mod:`srbf.candidates` reaches, the versions of the
    libraries they import, and :data:`JUDGE_VERSION`. Stored with every judged problem, so a reader can tell judgements
    of another judge apart (:attr:`CandidateSet.current`)."""
    import srbf
    from importlib.metadata import PackageNotFoundError, packages_distributions, version as dist_version

    root = Path(srbf.__file__).resolve().parent
    sources, libraries = judge_dependencies(root, entry=__name__)
    h = hashlib.sha256()
    for p in sources:
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    distributions = packages_distributions()
    for name in libraries:
        try:
            v = dist_version((distributions.get(name) or [name])[0])
        except PackageNotFoundError:
            v = "?"
        h.update(f"{name}={v}".encode())
    h.update(f"candidates={JUDGE_VERSION}".encode())
    return h.hexdigest()[:16]


_FINGERPRINT: str | None = None


def _fingerprint() -> str:
    global _FINGERPRINT
    if _FINGERPRINT is None:
        _FINGERPRINT = candidate_judge_fingerprint()
    return _FINGERPRINT


def judge_identity(engine_name: str | None = None) -> dict[str, Any]:
    """What a store records about the judge that judged it: the candidate judge (``"judge": "candidates"``), whose
    fingerprint differs from the table judge's (:func:`srbf.table.judge_fingerprint`) by design: it covers the code
    that evaluates and prices candidates, not the code that compares a prediction with its ground truth. ``environment``
    is what the numbers depend on besides that code (:mod:`srbf.judge_environment`)."""
    from srbf.judge_environment import judge_environment

    identity: dict[str, Any] = {"judge": "candidates", "fingerprint": _fingerprint(), "engine": engine_name,
                                "price": "srbf.pricing.price_bits", "fvu": "srbf.metrics.numeric.fvu",
                                "environment": judge_environment(engine_name)}
    for package in ("srbf", "simplipy"):
        try:
            identity[package] = importlib.import_module(package).__version__
        except Exception:  # noqa: BLE001 - a version is advisory
            identity[package] = None
    return identity


# ---- storage -------------------------------------------------------------------------------------------------------
# One append-only log per result file (``choices_000064.log`` in ``choices_000064.candidates/``; a shard writes its own,
# ``choices_000064.shard-0-of-4.log``), one record per problem: a fixed head (magic, the lengths of the header and the
# body, a CRC-32 of both), a JSON header (the row, the time, the method's pick, the notation, the variables, the judge's
# fingerprint, the columns' dtypes and shapes) and the columns' bytes, zlib-compressed. A problem fitted again later
# (a resumed run) or judged again appends or rewrites a newer record, and readers take the newest record of every row.
# A record that a killed run left half-written fails its check and ends the log; the next writer of that log cuts it off.
LOG_MAGIC = b"SRBFCND1"
_HEAD = struct.Struct("<8sIQI")      # magic, header length, body length, CRC-32 of header and body
LOG_SUFFIX = ".log"
#: What a store files a problem under: its row (``eval_row_index``), or its catalog and its row where one run holds the
#: problems of many catalogs (:class:`srbf.data_sources.OrderSource`), whose row numbers repeat from catalog to catalog.
ProblemKey = int | tuple[str, int]


def problem_key(row: Any, catalog: Any = None) -> ProblemKey:
    """The :data:`ProblemKey` of a problem with this ``eval_row_index``; ``catalog``: its record's, if it names one."""
    return int(row) if catalog is None else (str(catalog), int(row))


def _in_order(key: ProblemKey) -> tuple[str, int]:
    return key if isinstance(key, tuple) else ("", key)


def _pack(strings: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Strings as one UTF-8 byte array and their offsets: string i is ``data[offsets[i]:offsets[i + 1]]``."""
    blobs = [s.encode("utf-8") for s in strings]
    offsets = np.zeros(len(blobs) + 1, dtype=np.int64)
    if blobs:
        np.cumsum([len(b) for b in blobs], out=offsets[1:])
    return np.frombuffer(b"".join(blobs), dtype=np.uint8).copy(), offsets


def _unpack(data: np.ndarray, offsets: np.ndarray) -> list[str]:
    raw = np.asarray(data, dtype=np.uint8).tobytes()
    return [raw[offsets[i]:offsets[i + 1]].decode("utf-8") for i in range(len(offsets) - 1)]


def candidate_store_path(path: str | os.PathLike[str]) -> Path:
    """The candidate store of a result file: ``choices_000064.pkl`` and each of its shards
    (``choices_000064.shard-0-of-4.pkl``) share ``choices_000064.candidates``. A directory is returned as it is."""
    p = Path(path)
    if p.name.endswith(STORE_SUFFIX) or p.is_dir():
        return p
    stem = re.sub(r"\.shard-\d+-of-\d+$", "", p.stem if p.suffix else p.name)
    return p.with_name(stem + STORE_SUFFIX)


def _encode(columns: Mapping[str, np.ndarray], header: Mapping[str, Any]) -> bytes:
    arrays = {name: np.ascontiguousarray(array) for name, array in columns.items()}
    head = dict(header, columns=[[name, a.dtype.str, list(a.shape)] for name, a in arrays.items()])
    return _whole(head, zlib.compress(b"".join(a.tobytes() for a in arrays.values()), 6))


def _whole(head: Mapping[str, Any], body: bytes) -> bytes:
    """A record from its header and its compressed body, as :func:`_scan` gives them."""
    head_bytes = json.dumps(head, default=str, allow_nan=True).encode("utf-8")
    crc = zlib.crc32(body, zlib.crc32(head_bytes))
    return _HEAD.pack(LOG_MAGIC, len(head_bytes), len(body), crc) + head_bytes + body


def _decode(head: Mapping[str, Any], body: bytes) -> dict[str, np.ndarray]:
    raw = zlib.decompress(body)
    columns: dict[str, np.ndarray] = {}
    offset = 0
    for name, dtype, shape in head["columns"]:
        dt = np.dtype(dtype)
        count = int(np.prod(shape)) if shape else 1
        columns[name] = np.frombuffer(raw, dtype=dt, count=count, offset=offset).reshape(shape).copy()
        offset += count * dt.itemsize
    return columns


class DamagedLog(OSError):
    """A log of a candidate store holds a record that fails its check, with others behind it."""


def _frame(fh: Any, start: int) -> tuple[int, int, int, int] | None:
    """(length of the header, length of the body, checksum, end) of the record that begins at ``start``, with the file at its
    header, or None where no whole one does."""
    fh.seek(start)
    head = fh.read(_HEAD.size)
    if len(head) < _HEAD.size:
        return None
    magic, head_len, body_len, crc = _HEAD.unpack(head)
    end = start + _HEAD.size + head_len + body_len
    return (head_len, body_len, crc, end) if magic == LOG_MAGIC and end <= os.fstat(fh.fileno()).st_size else None


def _read_record(fh: Any, start: int) -> tuple[tuple[bytes, bytes], int] | None:
    """Header and body of the record that begins at ``start``, and its end, or None where no whole one does."""
    frame = _frame(fh, start)
    if frame is None:
        return None
    head_len, body_len, crc, end = frame
    head, body = fh.read(head_len), fh.read(body_len)
    return ((head, body), end) if zlib.crc32(body, zlib.crc32(head)) == crc else None


def _read_header(fh: Any, start: int) -> tuple[dict[str, Any], int] | None:
    """The header of the record that begins at ``start``, and its end, or None where there is none. The checksum isn't
    looked at: that would need the candidates."""
    frame = _frame(fh, start)
    if frame is None:
        return None
    try:
        header = json.loads(fh.read(frame[0]))
    except ValueError:                                   # no JSON, or no text at all
        return None
    return (header, frame[3]) if isinstance(header, dict) and "row" in header else None


def _begins_behind(fh: Any, start: int) -> bool:
    """Whether another record begins somewhere behind ``start``."""
    fh.seek(start + 1)
    seen = b""
    while chunk := fh.read(1 << 20):
        seen = seen[1 - len(LOG_MAGIC):] + chunk
        if LOG_MAGIC in seen:
            return True
    return False


T = TypeVar("T")


def _records(path: Path, read: Callable[[Any, int], tuple[T, int] | None]) -> Iterator[tuple[T, int]]:
    """What ``read(file, start)`` gives for every record of a log, in order, with the record's end. One that it can't read
    (None) ends the log if it is the last one: a killed run has left it unfinished. With others behind it, it raises
    :class:`DamagedLog`."""
    with open(path, "rb") as fh:
        end = 0
        while True:
            record = read(fh, end)
            if record is None:
                if not _begins_behind(fh, end):
                    return
                record = read(fh, end)                   # a run may have finished it since
                if record is None:
                    raise DamagedLog(f"{path}: the record at byte {end} is damaged, and there are others behind it")
            end = record[1]
            yield record


def _scan(path: Path) -> Iterator[tuple[int, dict[str, Any], bytes]]:
    """``(end offset, header, body)`` of every record of a log, each checked (:func:`_records`)."""
    for (head, body), end in _records(path, _read_record):
        yield end, json.loads(head), body


def _write_json(target: Path, payload: Mapping[str, Any]) -> None:
    """A small JSON file through a temp name of this process's own; a failure is a warning (it is advisory)."""
    tmp = target.with_name(f"{target.name}.{os.getpid()}-{time.monotonic_ns()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=1, default=str))
        tmp.replace(target)
    except OSError as exc:
        warnings.warn(f"candidate store: {target.name} not written ({exc}); readers scan the logs", RuntimeWarning)
        tmp.unlink(missing_ok=True)


class StoreInUse(RuntimeError):
    """Another process works on the same log of a candidate store."""


class JudgingKilled(RuntimeError):
    """A process that judged candidates was killed from outside or could not start (:func:`rejudge_candidates` with several
    workers)."""


def _is_at(fh: Any, path: Path) -> bool:
    """Whether the open file ``fh`` is the one at ``path``."""
    try:
        return os.path.samestat(os.fstat(fh.fileno()), path.stat())
    except FileNotFoundError:
        return False


def _hold(path: Path) -> tuple[Any, str | None]:
    """``path`` opened for appending, unbuffered, and locked until it is closed. A log has one process at a time that works on
    it: the run that appends to it, or the call that judges it again and puts another file in its place
    (:func:`rejudge_candidates`), which would lose whatever is appended meanwhile. Raises :class:`StoreInUse` while another
    one does. The second value says why nothing is locked here (some network file systems cannot), or is None."""
    while True:
        fh = open(path, "ab", buffering=0)
        try:
            import fcntl

            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fh.close()
            raise StoreInUse(f"{path}: another process writes these candidates or judges them at this moment") from None
        except (ImportError, OSError) as exc:
            return fh, str(exc)
        if _is_at(fh, path):
            return fh, None
        fh.close()               # another file was put in its place between the two calls


class CandidateLog:
    """The append-only log of one writer (a result file, or one shard of it) in a run's candidate store, with an
    advisory ``<tag>.json`` beside it: the judge, the run's meta and what the log holds. Raises :class:`StoreInUse` while
    another process works on it, and :class:`DamagedLog` for one that cannot be read to its end."""

    def __init__(self, store: str | Path, tag: str, *, judge: Mapping[str, Any] | None = None,
                 run_meta: Mapping[str, Any] | None = None) -> None:
        self.store = Path(store)
        self.store.mkdir(parents=True, exist_ok=True)
        self.path = self.store / f"{tag}{LOG_SUFFIX}"
        self.judge = dict(judge) if judge else None
        self.run_meta = dict(run_meta) if run_meta else None
        self.rows: set[ProblemKey] = set()
        # unbuffered: a record reaches the file in one write, or is undone (append)
        self._fh: Any = _hold(self.path)[0]
        end = 0
        try:
            for end, head, _body in _scan(self.path):
                self.rows.add(problem_key(head["row"], head.get("catalog")))
        except BaseException:
            self._fh.close()
            raise
        size = self.path.stat().st_size
        if size > end:          # the tail a killed writer left half-written
            warnings.warn(f"{self.path}: cutting off {size - end} bytes of an unfinished record", RuntimeWarning)
            self._fh.truncate(end)
        self.broken: str | None = None
        self._write_sidecar()

    def append(self, row: int, *, expressions: Sequence[str], judgement: Judgement, notation: str,
               variables: Sequence[str], prediction: int | None = None, meta: Mapping[str, Any] | None = None,
               extras: Mapping[str, Sequence[Any]] | None = None, catalog: str | None = None) -> int:
        """Append one problem's candidates and their judgement; returns the bytes written. ``catalog``: the problem's,
        in a run over many catalogs.

        A write that fails (a full disk, a quota, an interrupt) is undone: the log is cut back to where the record began
        and the error raised, so the log never holds part of a record in front of whole ones. A log that cannot be cut
        back refuses every later append. So does one that is no longer the file at its path (another program put a file
        in its place, where nothing is locked), since nobody would find the record: :class:`StoreInUse`."""
        if self.broken is not None:
            raise OSError(f"{self.path}: a failed write could not be undone ({self.broken}); no record is appended "
                          f"after it")
        record = _record(row, expressions=expressions, judgement=judgement, notation=notation, variables=variables,
                         prediction=prediction, meta=meta, judge=self.judge, extras=extras, catalog=catalog)
        if not _is_at(self._fh, self.path):
            raise StoreInUse(f"{self.path}: another program has put another file in the place of this log")
        start = os.fstat(self._fh.fileno()).st_size
        try:
            view = memoryview(record)
            while view:
                view = view[self._fh.write(view):]
        except BaseException as exc:
            try:
                os.ftruncate(self._fh.fileno(), start)
            except OSError as undo:
                self.broken = f"{type(exc).__name__}: {exc}; cutting back: {undo}"
            raise
        self.rows.add(problem_key(row, catalog))
        return len(record)

    def update_run_meta(self, run_meta: Mapping[str, Any]) -> None:
        """Add to the run's meta in ``<tag>.json`` what is known only once the method is up (its ranking, say)."""
        self.run_meta = {**(self.run_meta or {}), **run_meta}
        self._write_sidecar()

    def _write_sidecar(self) -> None:
        _write_json(self.path.with_suffix(".json"), {
            "kind": "candidates", "format": STORE_FORMAT, "judge": self.judge, "run_meta": self.run_meta,
            "log": self.path.name, "problems": len(self.rows),
            "bytes": self.path.stat().st_size if self.path.exists() else 0})

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
            self._write_sidecar()


def _json_value(value: Any) -> Any:
    """A method's value as plain JSON (numpy scalars and arrays included)."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return value


def _record(row: int, *, expressions: Sequence[str], judgement: Judgement, notation: str, variables: Sequence[str],
            prediction: int | None, meta: Mapping[str, Any] | None, judge: Mapping[str, Any] | None,
            extras: Mapping[str, Sequence[Any]] | None = None, catalog: str | None = None) -> bytes:
    n = len(expressions)
    if len(judgement) != n:
        raise ValueError(f"{len(judgement)} judgements for {n} candidates")
    for name, values in (extras or {}).items():
        if len(values) != n:
            raise ValueError(f"candidate_extras[{name!r}] has {len(values)} values for {n} candidates")
    if prediction is not None and not 0 <= int(prediction) < n:
        raise ValueError(f"prediction index {prediction} outside the {n} candidates")
    if notation not in NOTATIONS:
        raise ValueError(f"unknown notation {notation!r}; one of {', '.join(NOTATIONS)}")
    text, text_offsets = _pack([str(e) for e in expressions])
    prefix, prefix_offsets = _pack(judgement.prefixes)
    reason, reason_offsets = _pack(judgement.reasons)
    formula_reason, formula_reason_offsets = _pack(judgement.formula_reasons)
    columns = {"text": text, "text_offsets": text_offsets, "prefix": prefix, "prefix_offsets": prefix_offsets,
               "reason": reason, "reason_offsets": reason_offsets,
               # float64: a float32 column flushes an FVU of ~1e-50 to 0.0, which reads as a perfect fit
               "bits": np.asarray(judgement.bits, dtype=np.float64),
               "fvu_fit": np.asarray(judgement.fvu_fit, dtype=np.float64),
               "fvu_val": np.asarray(judgement.fvu_val, dtype=np.float64),
               "status": np.asarray(judgement.status, dtype=np.uint8),
               "own": np.asarray(judgement.own, dtype=np.uint8),
               "formula_fvu_fit": np.asarray(judgement.formula_fvu_fit, dtype=np.float64),
               "formula_fvu_val": np.asarray(judgement.formula_fvu_val, dtype=np.float64),
               "formula_reason": formula_reason, "formula_reason_offsets": formula_reason_offsets,
               "replaced_fit": np.asarray(judgement.replaced_fit, dtype=np.int64),
               "replaced_val": np.asarray(judgement.replaced_val, dtype=np.int64)}
    # what the method knows about each candidate, one JSON text per candidate: stored as the method gave it
    for name, values in (extras or {}).items():
        texts = [json.dumps(_json_value(v), allow_nan=True) for v in values]
        columns[f"extra/{name}"], columns[f"extra/{name}/offsets"] = _pack(texts)
    header = {"row": int(row), "time": time.time(), "n": n, "prediction": None if prediction is None else int(prediction),
              "notation": notation, "variables": [str(v) for v in variables], "judge": (judge or {}).get("fingerprint"),
              "environment": (judge or {}).get("environment"), "meta": dict(meta or {})}
    if catalog is not None:
        header["catalog"] = str(catalog)
    if extras:
        header["extras"] = [str(name) for name in extras]
    if (columns["status"] == STATUS_WAITING).any():
        header["waiting"] = True
    return _encode(columns, header)


# ---- the run's side ------------------------------------------------------------------------------------------------
class CandidateRecorder:
    """Takes each record's candidates out of it, judges them on the problem's points and appends them to the run's
    candidate log.

    Called by the benchmark driver after the method has answered, so nothing here is part of ``fit_time``. The record
    keeps ``n_candidates`` and ``candidates_judge_time`` (seconds), ``candidates_dropped`` when the method returned
    entries without a string, and, where the method's own predictions are scored, how many candidates it had none for
    (``candidates_unpredicted``) and how many srbf lost (``candidates_lost``). :meth:`record` raises when it cannot judge or
    store them (the benchmark driver then keeps them in the record,
    :meth:`srbf.benchmark.Benchmark._record_candidates`). ``tag`` names the log: the result file's stem (a shard's own).

    ``judge=False`` stores the candidates and leaves the judging to :func:`rejudge_candidates`. Each of them then needs
    its ``form`` (``candidate_extras``), with which the method can predict again."""

    def __init__(self, store: str | Path, *, engine: Any, tag: str = "run", engine_name: str | None = None,
                 run_meta: Mapping[str, Any] | None = None, judge: bool = True) -> None:
        self.engine = engine
        self.engine_name = engine_name
        self.judge = bool(judge)
        self.log = CandidateLog(store, tag, judge=judge_identity(engine_name) if judge else {"engine": engine_name},
                                run_meta=run_meta)

    def record(self, sample: Any, record: dict[str, Any]) -> int:
        """Judge and store the candidates of one problem's ``record``; returns how many were stored."""
        fields = {key: record.pop(key) for key in CANDIDATE_FIELDS if key in record}
        variables = [str(v) for v in (record.get("variables") or record.get("variable_names") or [])]
        expressions = fields.get("candidate_expressions")
        extras: dict[str, list[Any]] = {}
        prediction: int | None
        if expressions is None:
            # an adapter that hands no candidates over: its prediction is its only one
            prefix = record.get("predicted_expression_prefix")
            if not record.get("prediction_success") or prefix is None:
                return 0
            expressions, notation, prediction = [" ".join(map(str, prefix))], "prefix", 0
            own = [values_of_row(record) if record.get("scored_values") == "own" else None]
        else:
            expressions = [str(e) for e in expressions]
            notation = str(fields.get("candidate_notation") or "infix")
            pick = fields.get("candidate_prediction")
            prediction = None if pick is None else int(pick)
            variables = [str(v) for v in (fields.get("candidate_variables") or variables)]
            extras = {str(name): list(values) for name, values in (fields.get("candidate_extras") or {}).items()}
            own = list(fields.get("candidate_predictions") or [None] * len(expressions))
        if fields.get("candidates_dropped"):
            record["candidates_dropped"] = int(fields["candidates_dropped"])
        if not expressions:
            return 0
        row = record.get("eval_row_index")
        if row is None:
            raise ValueError("a record without an eval_row_index: the store files candidates by row")
        x_fit = np.asarray(sample.x_support, dtype=float)
        x_val = np.asarray(sample.x_validation, dtype=float)
        if len(variables) != x_fit.shape[1]:
            variables = [f"x{i + 1}" for i in range(x_fit.shape[1])]
        started = time.perf_counter()
        if self.judge:
            judgement = judge_candidates(expressions, engine=self.engine, variables=variables, x_fit=x_fit,
                                         y_fit=sample.y_support, x_val=x_val, y_val=sample.y_validation, notation=notation,
                                         own=own)
        elif extras.get("form") is None:
            raise ValueError("a candidate without its form (candidate_extras) cannot be judged after the run")
        else:
            judgement = Judgement.waiting(len(expressions))
        seconds = time.perf_counter() - started if self.judge else None
        meta = {"benchmark_eq_id": record.get("benchmark_eq_id"), "n_fit": int(x_fit.shape[0]),
                "n_val": int(x_val.shape[0]) if x_val.ndim == 2 else 0, "judge_time": seconds,
                # whether the record has an answer: a method can end with candidates and none (no selection)
                "prediction_success": bool(record.get("prediction_success")),
                # the frozen draws the problem's points were read from, when they were (pairs runs on the same data)
                **{key: record[key] for key in ("draws_sha256", "draws_repeat") if record.get(key) is not None}}
        self.log.append(int(row), expressions=expressions, judgement=judgement, notation=notation, variables=variables,
                        prediction=prediction, meta=meta, extras=extras, catalog=record.get("catalog"))
        record["n_candidates"] = len(expressions)
        if seconds is not None:
            record["candidates_judge_time"] = seconds
        if judgement.own.any():
            record["candidates_unpredicted"] = int((judgement.status == STATUS_NO_PREDICTION).sum())
            record["candidates_lost"] = int((judgement.status == STATUS_LOST).sum())
        return len(expressions)

    def update_run_meta(self, run_meta: Mapping[str, Any]) -> None:
        """See :meth:`CandidateLog.update_run_meta`."""
        self.log.update_run_meta(run_meta)

    def close(self) -> None:
        self.log.close()


# ---- reading -------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CandidateSet:
    """The judged candidates of one problem: arrays aligned by candidate, the strings on demand."""

    row: int
    bits: np.ndarray             # float64, the price in bits
    fvu_fit: np.ndarray          # float64, the scored FVU on the fitting points
    fvu_val: np.ndarray          # float64, the scored FVU on the held-out points (NaN without them)
    status: np.ndarray           # uint8, STATUS_*
    prediction: np.ndarray       # bool, True for the method's own pick (at most one)
    own: np.ndarray              # bool, True where the FVUs are those of the method's own values, not of the formula's
    formula_fvu_fit: np.ndarray  # float64, FVU of the written formula on the fitting points
    formula_fvu_val: np.ndarray  # float64, FVU of the written formula on the held-out points
    replaced_fit: np.ndarray     # int64, fitting points with a finite value of the method's own and none of the formula's
    replaced_val: np.ndarray     # int64, the same among the held-out points
    header: dict[str, Any]
    columns: Mapping[str, np.ndarray] = field(repr=False)

    def __len__(self) -> int:
        return int(self.status.shape[0])

    @property
    def catalog(self) -> str | None:
        """The problem's catalog in a run over the problems of many catalogs, else None."""
        return self.header.get("catalog")

    @property
    def key(self) -> ProblemKey:
        """What the store files the problem under: its row, or its catalog and its row."""
        return problem_key(self.row, self.catalog)

    @property
    def valid(self) -> np.ndarray:
        """Candidates the judge read and priced and that have values (``status == STATUS_JUDGED``)."""
        return self.status == STATUS_JUDGED

    @property
    def predicted(self) -> int | None:
        """The index of the method's own pick, or None (a method that picked none, or failed)."""
        return self.header.get("prediction")

    @property
    def notation(self) -> str:
        return str(self.header.get("notation", "infix"))

    @property
    def variables(self) -> list[str]:
        """The column names the method was handed."""
        return list(self.header.get("variables") or [])

    @property
    def meta(self) -> dict[str, Any]:
        """What the run recorded with the problem: ``benchmark_eq_id``, ``n_fit``, ``n_val``, ``judge_time``,
        ``prediction_success`` (whether the record has an answer), and ``draws_sha256``/``draws_repeat`` for a problem
        read from frozen draws."""
        return dict(self.header.get("meta") or {})

    @property
    def expressions(self) -> list[str]:
        """Each candidate as the method wrote it."""
        return _unpack(self.columns["text"], self.columns["text_offsets"])

    @property
    def prefixes(self) -> list[list[str]]:
        """Each candidate as the judge read it (prefix tokens, ``x1, x2, ...``); empty when it could not be read."""
        return [p.split() for p in _unpack(self.columns["prefix"], self.columns["prefix_offsets"])]

    @property
    def reasons(self) -> list[str]:
        """Why a candidate is not judged; empty for the judged ones."""
        return _unpack(self.columns["reason"], self.columns["reason_offsets"])

    @property
    def formula_reasons(self) -> list[str]:
        """Why the written formula has no FVU, for a candidate that is scored by the method's own values; else empty."""
        if "formula_reason" not in self.columns:
            return [""] * len(self)
        return _unpack(self.columns["formula_reason"], self.columns["formula_reason_offsets"])

    @property
    def waiting(self) -> bool:
        """Whether a candidate still waits for its judgement (``srbf rejudge``)."""
        return bool((self.status == STATUS_WAITING).any())

    @property
    def extras(self) -> dict[str, list[Any]]:
        """What the method knows about each candidate (``candidate_extras``), by name: one value per candidate, as the
        method gave it (None for the answer srbf added to the candidates)."""
        return {name: [json.loads(t) for t in _unpack(self.columns[f"extra/{name}"], self.columns[f"extra/{name}/offsets"])]
                for name in self.header.get("extras") or []}

    @property
    def current(self) -> bool:
        """Whether this srbf's candidate judge judged these candidates (see :func:`rejudge_candidates`)."""
        return self.header.get("judge") == _fingerprint()


def _candidate_set(head: dict[str, Any], body: bytes) -> CandidateSet:
    cols = _decode(head, body)
    flags = np.zeros(int(head["n"]), dtype=bool)
    if head.get("prediction") is not None:
        flags[int(head["prediction"])] = True
    n = int(head["n"])           # a record of format 1 has the formula's FVUs only
    return CandidateSet(row=int(head["row"]), bits=cols["bits"], fvu_fit=cols["fvu_fit"], fvu_val=cols["fvu_val"],
                        status=cols["status"], prediction=flags, own=_filled(cols.get("own"), n, False, bool),
                        formula_fvu_fit=cols.get("formula_fvu_fit", cols["fvu_fit"]),
                        formula_fvu_val=cols.get("formula_fvu_val", cols["fvu_val"]),
                        replaced_fit=_filled(cols.get("replaced_fit"), n, 0, np.int64),
                        replaced_val=_filled(cols.get("replaced_val"), n, 0, np.int64), header=head, columns=cols)


def _logs(path: str | os.PathLike[str]) -> list[Path]:
    return sorted(candidate_store_path(path).glob(f"*{LOG_SUFFIX}"))


def _newest(path: str | os.PathLike[str]) -> dict[ProblemKey, tuple[float, Path, int]]:
    """For every problem in the store: (time, log, end offset) of its newest record."""
    newest: dict[ProblemKey, tuple[float, Path, int]] = {}
    for log in _logs(path):
        for end, head, _body in _scan(log):
            key, when = problem_key(head["row"], head.get("catalog")), float(head.get("time") or 0.0)
            if key not in newest or when >= newest[key][0]:
                newest[key] = (when, log, end)
    return newest


def _heads(path: Path) -> Iterator[dict[str, Any]]:
    """The header of every record of a log (:func:`_records`), without reading the candidates: damage among them goes unnoticed
    here, and :func:`_scan` finds it."""
    for header, _end in _records(path, _read_header):
        yield header


def judged_with(path: str | os.PathLike[str], rows: Container[ProblemKey] | None = None
                ) -> dict[tuple[str | None, str | None], int]:
    """How the problems in a result file's candidate store were judged: {(the judge's fingerprint, its environment as
    JSON text): number of problems}, None for what a record does not name. Of a problem stored more than once the newest
    record counts. ``rows`` keeps only those problems (the store can hold one that its result file has lost)."""
    newest: dict[ProblemKey, tuple[float, tuple[str | None, str | None]]] = {}
    for log in _logs(path):
        for head in _heads(log):
            key, when = problem_key(head["row"], head.get("catalog")), float(head.get("time") or 0.0)
            if key not in newest or when >= newest[key][0]:
                environment = head.get("environment")
                newest[key] = when, (head.get("judge"), json.dumps(environment, sort_keys=True) if environment else None)
    out: dict[tuple[str | None, str | None], int] = {}
    for problem, (_when, how) in newest.items():
        if rows is None or problem in rows:
            out[how] = out.get(how, 0) + 1
    return out


class Waiting(ValueError):
    """Candidates that a run has stored without judging them (``runner.judge_candidates: false``) are read as judged ones."""


def waiting_problems(path: str | os.PathLike[str], rows: Container[ProblemKey] | None = None) -> int:
    """How many problems in a result file's candidate store wait for their judgement (:func:`rejudge_candidates`), of
    ``rows`` where they are given."""
    newest: dict[ProblemKey, tuple[float, bool]] = {}
    for log in _logs(path):
        for head in _heads(log):
            key, when = problem_key(head["row"], head.get("catalog")), float(head.get("time") or 0.0)
            if key not in newest or when >= newest[key][0]:
                newest[key] = when, bool(head.get("waiting"))
    return sum(waiting for key, (_when, waiting) in newest.items() if rows is None or key in rows)


def problems_not_stored(path: str | os.PathLike[str], rows: Iterable[ProblemKey]) -> list[ProblemKey]:
    """Which of ``rows`` have no record in a result file's candidate store: all of them where there is no store."""
    held = {problem_key(head["row"], head.get("catalog")) for log in _logs(path) for head in _heads(log)}
    return [key for key in rows if key not in held]


def iter_candidates(path: str | os.PathLike[str], rows: Sequence[ProblemKey] | None = None, *, waiting: bool = False
                    ) -> Iterator[CandidateSet]:
    """The judged candidates of a run, one problem at a time in the order they were stored: ``path`` is a result file
    (whole or a shard: the run's store either way) or its store directory; ``rows`` keeps only those problems, each named
    by its :data:`ProblemKey`: the row, or (catalog, row) in a run over the problems of many catalogs. Of a
    problem stored more than once (a resumed run) the newest record counts. A store that a running job appends to is
    read as it was when this call began: records appended later are left out. One that is judged again meanwhile raises
    :class:`StoreInUse` where the problems would end too early. Candidates that wait for their judgement raise
    :class:`Waiting`, unless ``waiting`` asks for them as they are."""
    wanted = None if rows is None else {problem_key(r[1], r[0]) if isinstance(r, tuple) else problem_key(r) for r in rows}
    newest = _newest(path)
    missing = sum(wanted is None or key in wanted for key in newest)
    for log in _logs(path):
        for end, head, body in _scan(log):
            key = problem_key(head["row"], head.get("catalog"))
            if (wanted is None or key in wanted) and newest.get(key, (None, None, None))[1:] == (log, end):
                missing -= 1
                if head.get("waiting") and not waiting:
                    raise Waiting(f"{log}: the candidates of problem {key} are stored and not judged yet; run `srbf rejudge` "
                                  f"on the result file")
                yield _candidate_set(head, body)
    if missing:
        raise StoreInUse(f"{candidate_store_path(path)}: its candidates were judged again while they were read, and {missing} "
                         f"problem(s) are missing here; read them once more")


def load_candidates(path: str | os.PathLike[str], rows: Sequence[ProblemKey] | None = None, *, waiting: bool = False
                    ) -> dict[Any, CandidateSet]:
    """:func:`iter_candidates` as a mapping from the problem's :data:`ProblemKey` (its row, or its catalog and its row in
    a run over the problems of many catalogs) to its candidates, in that order."""
    return {c.key: c for c in sorted(iter_candidates(path, rows, waiting=waiting), key=lambda c: _in_order(c.key))}


def read_manifests(path: str | os.PathLike[str]) -> dict[str, dict[str, Any]]:
    """The advisory ``<tag>.json`` of every log in the store (the judge, the run's meta, what the log holds), by tag."""
    out: dict[str, dict[str, Any]] = {}
    for sidecar in sorted(candidate_store_path(path).glob("*.json")):
        try:
            out[sidecar.stem] = json.loads(sidecar.read_text())
        except (OSError, ValueError):
            continue
    return out


# ---- judging a stored run again ------------------------------------------------------------------------------------
def _judged_again(head: dict[str, Any], body: bytes, row: Mapping[str, Any], *, engine: Any, identity: Mapping[str, Any],
                  predictor: Any = None) -> bytes:
    """The record of one stored problem with its candidates judged by this judge, on the points in ``row`` (the columns of
    the result file). ``predictor``: see :func:`rejudge_candidates`."""
    stored = _candidate_set(head, body)
    x_fit, x_val = np.asarray(row["x"], dtype=float), np.asarray([] if row["x_val"] is None else row["x_val"], dtype=float)
    own = None
    if stored.waiting:
        if predictor is None:
            raise ValueError(f"the candidates of problem {stored.key} wait for the values of the method's own prediction, and "
                             f"there is nothing here that could predict with them (predictor)")
        answer = values_of_row(row) if row["scored_values"] == "own" else None
        own = predictor.candidates(stored.extras.get("form"), x_fit, x_val, answer=stored.predicted, scored=answer,
                                   targets=row["y"])
    started = time.perf_counter()
    judgement = judge_candidates(stored.expressions, engine=engine, variables=stored.variables, x_fit=x_fit, y_fit=row["y"],
                                 x_val=x_val, y_val=row["y_val"], notation=stored.notation, own=own, earlier=stored)
    meta = dict(stored.meta, judge_time=time.perf_counter() - started)
    return _record(stored.row, expressions=stored.expressions, judgement=judgement, notation=stored.notation,
                   variables=stored.variables, prediction=stored.predicted, meta=meta, judge=identity, extras=stored.extras,
                   catalog=stored.catalog)


#: In a process of the pool of :func:`rejudge_candidates`: the engine, the judge's identity and what predicts.
_IN_POOL: dict[str, Any] = {}


def _end_with_the_call() -> None:
    """End this process as soon as the one that started it is gone: a killed call cannot end its pool."""
    from multiprocessing import parent_process

    call = parent_process()
    if call is not None:
        call.join()
        os._exit(1)


def _start_in_pool(engine_name: str, identity: Mapping[str, Any], predictor: Any) -> None:
    from simplipy import SimpliPyEngine

    threading.Thread(target=_end_with_the_call, daemon=True).start()
    _IN_POOL.update(engine=SimpliPyEngine.load(engine_name, install=True), identity=identity, predictor=predictor)
    if predictor is not None:
        atexit.register(predictor.close)


def _judged_in_pool(head: dict[str, Any], body: bytes, row: Mapping[str, Any]) -> tuple[bytes, Any]:
    predictor = _IN_POOL["predictor"]
    record = _judged_again(head, body, row, **_IN_POOL)
    return record, None if predictor is None else predictor.compared()


def _judged_before(path: Path, newest: Mapping[ProblemKey, float], points: Container[ProblemKey],
                   identity: Mapping[str, Any]) -> tuple[set[ProblemKey], int]:
    """What a call of :func:`rejudge_candidates` that did not finish has left in ``path``: the problems it holds and where
    their records end. ``newest``: when the store's record of each problem of the log was written. A file of another judge
    or environment, or one with a record older than the store's, counts for nothing, and what is behind a damaged record
    neither."""
    found: set[ProblemKey] = set()
    end = 0
    environment = json.loads(json.dumps(identity.get("environment"), default=str))
    with contextlib.suppress(DamagedLog):
        for end, head, _body in _scan(path) if path.exists() else ():
            key = problem_key(head["row"], head.get("catalog"))
            how = head.get("judge"), head.get("environment"), bool(head.get("waiting"))
            if (float(head.get("time") or 0.0) < newest.get(key, math.inf)
                    or (key in points and how != (identity["fingerprint"], environment, False))):
                return set(), 0
            found.add(key)
    return found, end


def rejudge_candidates(result_file: str | os.PathLike[str], *, engine: Any, engine_name: str | None = None,
                       predictor: Any = None, workers: int = 1) -> int:
    """Judge the stored candidates of the problems in ``result_file`` again with this srbf's judge and ``engine``, from
    the stored strings and the points the result file keeps; returns how many problems were judged. Every log of the
    store that holds one of these problems is rewritten (through a file beside it) with the newest record of each row,
    those of the result file's problems judged again. A shard's file judges that shard's problems.

    The values of the method's own prediction are not stored, so their FVUs stand as they were judged: a new judge changes
    the price of a candidate and what stands beside its FVU, and the FVU only where it is the formula's. Candidates that
    a run has left unjudged (``runner.judge_candidates: false``) have no such values yet. ``predictor`` gives them
    (:class:`srbf.subprocess_adapter.StoredPredictor`), except for the answer, whose values are in the result file.

    ``workers`` processes share the problems (the engine is then loaded by its name). What a call has judged when it is
    ended is kept in ``<log>.judging``, and the next call with the same judge in the same environment goes on from there.

    No log may be written meanwhile: a run that is still going, or another call for the same problems, raises
    :class:`StoreInUse` before anything is judged. This needs file locks, which some file systems do not have and a run of an
    earlier srbf does not set. Without them a log that has changed is noticed before it is replaced (:class:`StoreInUse`),
    but a record that is stored at the very moment of the replacement is lost, so nothing else may work on these candidates.
    On a file system without locks every call writes a file of its own and begins from the start; the next call that is
    through removes what a killed one has left. A damaged log stays as it is (:class:`DamagedLog`). A judging process that is
    killed ends the call (:class:`JudgingKilled`)."""
    as_read = _state(Path(result_file))
    with open(result_file, "rb") as fh:
        snapshot = pickle.load(fh)

    def column(key: str, i: int) -> Any:
        values = snapshot.get(key)
        return values[i] if values is not None and i < len(values) else None

    points = {problem_key(row, column("catalog", i)): i for i, row in enumerate(snapshot.get("eval_row_index") or [])
              if row is not None}
    identity = judge_identity(engine_name)
    beside: dict[Path, Path] = {}                            # of each log: the file that gets what is judged
    with contextlib.ExitStack() as files:
        for log in _logs(result_file):
            if any(problem_key(head["row"], head.get("catalog")) in points for head in _heads(log)):
                held, not_locked = _hold(log)
                files.enter_context(held)
                beside[log] = log.with_name(f"{log.name}.judging")
                if not_locked is not None:
                    warnings.warn(f"{log}: this file system does not lock files ({not_locked}). Let nothing else write or judge "
                                  f"these candidates until this call is through", RuntimeWarning)
                    beside[log] = log.with_name(f"{log.name}.{os.getpid()}-{time.time_ns()}.judging")
                    files.callback(beside[log].unlink, missing_ok=True)
        newest = _newest(result_file)
        ends: dict[Path, dict[int, ProblemKey]] = {}         # of each log: the end of every record that stays, its problem
        for key, (_when, log, end) in newest.items():
            ends.setdefault(log, {})[end] = key
        ends = {log: keep for log, keep in ends.items() if any(key in points for key in keep.values())}
        if _state(Path(result_file)) != as_read or not ends.keys() <= beside.keys():
            raise StoreInUse(f"{result_file}: a run has written this file or its candidates just now; give the command again when "
                             f"it is over")
        states = {log: _state(log) for log in ends}
        written: dict[Path, set[ProblemKey]] = {}
        out: dict[Path, Any] = {}
        for log, keep in ends.items():
            written[log], end = _judged_before(beside[log], {key: newest[key][0] for key in keep.values()}, points, identity)
            out[log] = files.enter_context(open(beside[log], "ab"))
            out[log].truncate(end)

        def open_problems() -> Iterator[tuple[Path, dict[str, Any], bytes, dict[str, Any]]]:
            for log, keep in ends.items():
                for end, head, body in _scan(log):
                    key = keep.get(end)
                    if key is None or key in written[log]:
                        continue
                    if key in points:
                        yield log, head, body, {name: column(name, points[key]) for name in _COLUMNS_TO_JUDGE}
                    else:
                        out[log].write(_whole(head, body))
                        written[log].add(key)

        for log, key, record in _in_pool(open_problems(), engine=engine, engine_name=engine_name, identity=identity,
                                         predictor=predictor, workers=workers):
            out[log].write(record)
            out[log].flush()
            written[log].add(key)
        for log, keep in ends.items():
            out[log].flush()
            os.fsync(out[log].fileno())
            try:
                held = {problem_key(head["row"], head.get("catalog")) for _end, head, _body in _scan(beside[log])}
            except FileNotFoundError:                    # a call without file locks was through before this one and removed it
                held = set()
            if _state(log) != states[log]:
                raise StoreInUse(f"{log} has changed while its candidates were judged, and stays as it is. Give the command again "
                                 f"when nothing else works on these candidates")
            if held != set(keep.values()):
                raise StoreInUse(f"{beside[log]} does not hold every problem of {log.name}, which stays as it is: another program "
                                 f"has changed one of the two. Give the command again when nothing else works on these candidates")
        for log, keep in ends.items():
            try:
                beside[log].replace(log)
            except FileNotFoundError:                    # as above, in the moment since
                raise StoreInUse(f"{log} has changed while its candidates were judged, and stays as it is. Give the command again "
                                 f"when nothing else works on these candidates") from None
            for left in log.parent.glob(f"{glob.escape(log.name)}.*.judging"):     # of calls without file locks that were killed
                left.unlink(missing_ok=True)
            sidecar = log.with_suffix(".json")
            info = json.loads(sidecar.read_text()) if sidecar.exists() else {"kind": "candidates"}
            _write_json(sidecar, dict(info, format=STORE_FORMAT, judge=identity, log=log.name, problems=len(keep),
                                      bytes=log.stat().st_size))
    return sum(key in points for keep in ends.values() for key in keep.values())


def _state(path: Path) -> tuple[int, int, int]:
    """What tells one version of a file from the next."""
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


#: The columns of a result file that judging a problem's candidates again reads.
_COLUMNS_TO_JUDGE = ("x", "y", "x_val", "y_val", "y_pred", "y_pred_val", "scored_values", "prediction_error")


def _in_pool(problems: Iterator[tuple[Path, dict[str, Any], bytes, dict[str, Any]]], *, engine: Any, engine_name: str | None,
             identity: Mapping[str, Any], predictor: Any, workers: int) -> Iterator[tuple[Path, ProblemKey, bytes]]:
    """:func:`_judged_again` for each of ``problems`` (its log, its record, its row), by ``workers`` processes: the log, the
    problem and its new record, in the order in which they are done."""
    if workers <= 1:
        for log, head, body, row in problems:
            yield log, problem_key(head["row"], head.get("catalog")), _judged_again(
                head, body, row, engine=engine, identity=identity, predictor=predictor)
        return
    if engine_name is None:
        raise ValueError("more than one worker needs the engine's name (engine_name), by which each of them loads it")
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from concurrent.futures.process import BrokenProcessPool
    from multiprocessing import get_context

    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=_start_in_pool,
                             initargs=(engine_name, dict(identity), predictor)) as pool:
        running: dict[Any, tuple[Path, ProblemKey]] = {}
        try:
            while True:
                while len(running) < 2 * workers and (problem := next(problems, None)) is not None:
                    log, head, body, row = problem
                    running[pool.submit(_judged_in_pool, head, body, row)] = log, problem_key(head["row"], head.get("catalog"))
                if not running:
                    return
                for future in wait(running, return_when=FIRST_COMPLETED).done:
                    record, compared = future.result()
                    if predictor is not None:
                        predictor.add_compared(compared)
                    yield *running.pop(future), record
        except BrokenProcessPool as exc:
            raise JudgingKilled(f"one of the {workers} processes that judged was killed, by the system if the memory ran out, or "
                                f"could not start (its error then stands above). Give the command again, with fewer workers if "
                                f"it was the memory") from exc
        finally:
            for future in running:
                future.cancel()


__all__ = [
    "CANDIDATE_FIELDS", "JUDGE_TIMEOUT_S", "NOTATIONS", "STATUS_JUDGED", "STATUS_LOST", "STATUS_NAMES",
    "STATUS_NO_PREDICTION", "STATUS_UNEVALUABLE", "STATUS_UNPRICED", "STATUS_UNREADABLE", "STATUS_WAITING", "CandidateLog",
    "CandidateRecorder", "CandidateSet", "DamagedLog", "JudgingKilled", "Judgement", "StoreInUse", "Waiting", "candidate_judge_fingerprint", "candidate_store_path", "evaluate_prefix",
    "formula_values", "iter_candidates",
    "ProblemKey", "candidate_texts", "judge_candidates", "judge_identity", "judged_with", "load_candidates", "problem_key",
    "problems_not_stored",
    "read_expression", "read_manifests", "read_spelled", "rejudge_candidates", "spell_expression", "unknown_symbols",
    "waiting_problems",
]
