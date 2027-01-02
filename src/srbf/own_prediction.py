"""What a method's own prediction gives: the values srbf scores, for the answer and for every candidate.

A formula has two sets of values on a problem's points. One is the method's own: its ``predict``, with the scaling, the
protected operators and the precision that belong to the method. The other is what srbf gets when it evaluates the text of
the formula. **The method's own values are scored.** srbf changes nothing about them: a method whose call gives a number
where the formula has none keeps that number. A formula the method's call fails for has no values, as if the call had given
NaN at every point: an answer misses, and the problem's other candidates keep theirs. The FVU of the text's values is stored
beside them, with the number of points that have a value of the method's own and none of the formula's
(:func:`points_replaced`).

A worker hands its call over as ``predict`` (:mod:`srbf.worker.runner`), and :mod:`srbf.subprocess_adapter` reads what it
gives with :func:`read_prediction`. An adapter inside srbf's environment makes the calls with :func:`own_predictions`. Either
way they come after the method's answer, outside every time that is reported.
"""
from __future__ import annotations

import base64
import binascii
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from srbf.error_text import error_line
from srbf.metrics.numeric import fvu
from srbf.time_limit import available, run_within

#: The seconds one candidate has for its values on both sets of points. The slowest call that was measured (PySR's) takes
#: 9 ms for 1,024 points, so a call that is still running after a minute does not return.
LIMIT_S = 60.0
#: The seconds all candidates of a problem have together. What is left then is lost by srbf, not failed by the method.
PROBLEM_LIMIT_S = 3600.0


@dataclass(frozen=True)
class OwnPrediction:
    """The values of one formula by the method's own call: ``fit`` on the fitting points and ``val`` on the new points,
    each a float64 array with one value per point. Where the call gave none, ``error`` says why; ``lost`` marks a call that
    was never made (the process that could answer it had ended in an earlier one), which says nothing about the method.
    ``death`` is how the process that predicts ended where the call has ended it (:func:`srbf.process_death.death_record`)."""

    fit: np.ndarray | None = None
    val: np.ndarray | None = None
    error: str | None = None
    lost: bool = False
    death: Mapping[str, Any] | None = None


def one_per_point(values: Any, points: int) -> np.ndarray:
    """``values`` as a float64 array with one value for each of ``points`` points; raises where they are not that."""
    if values is None:
        raise ValueError("the call returned None")
    array = np.asarray(values)
    if array.dtype.kind == "c":
        raise TypeError("the call returned complex numbers")
    array = array.astype(np.float64).reshape(-1)
    if array.size != points:
        raise ValueError(f"the call returned {array.size} values for {points} points")
    return array


def own_prediction(predict: Callable[[int | None, np.ndarray], Any], candidate: int | None, x_fit: np.ndarray,
                   x_val: np.ndarray, *, limit: float | None = LIMIT_S) -> OwnPrediction:
    """``predict(candidate, x)`` on both sets of points, for an adapter that runs in this process. A call that raises, gives
    something else than one number per point, or takes longer than ``limit`` seconds is that candidate's error."""
    found: dict[str, np.ndarray] = {}

    def calls() -> None:
        for name, x in (("fit", x_fit), ("val", x_val)):
            if len(x):
                found[name] = one_per_point(predict(candidate, x), len(x))

    try:
        done, _ = run_within(limit if available() else None, calls)
    except Exception as exc:  # noqa: BLE001 - whatever the method's call raises is why it has no values
        return OwnPrediction(found.get("fit"), error=f"{type(exc).__name__}: {exc}")
    if not done:
        return OwnPrediction(found.get("fit"), error=f"the call did not return within {limit:g} s")
    return OwnPrediction(found.get("fit"), found.get("val"))


def own_predictions(predict: Callable[[int | None, np.ndarray], Any], candidates: Iterable[int | None], x_fit: np.ndarray,
                    x_val: np.ndarray, *, limit: float | None = LIMIT_S, problem_limit: float = PROBLEM_LIMIT_S
                    ) -> dict[int | None, OwnPrediction]:
    """:func:`own_prediction` for each of ``candidates``, in this order. What is left after ``problem_limit`` seconds is lost."""
    found: dict[int | None, OwnPrediction] = {}
    end = time.monotonic() + problem_limit
    for candidate in candidates:
        if time.monotonic() > end:
            found[candidate] = OwnPrediction(error=f"srbf stopped after {problem_limit:g} s of predictions for this problem",
                                             lost=True)
        else:
            found[candidate] = own_prediction(predict, candidate, x_fit, x_val, limit=limit)
    return found


def read_prediction(message: Mapping[str, Any], n_fit: int, n_val: int) -> OwnPrediction:
    """The :class:`OwnPrediction` a worker's message holds: base64 of little-endian float64 numbers, one per point."""
    arrays: dict[str, np.ndarray | None] = {"fit": None, "val": None}
    error = message.get("error")
    for name, points in (("fit", n_fit), ("val", n_val)):
        text = message.get(name)
        if text is None:
            if not error and points:
                error = "the worker sent no values"
            continue
        try:
            arrays[name] = one_per_point(np.frombuffer(base64.b64decode(text, validate=True), dtype="<f8"), points)
        except (TypeError, ValueError, binascii.Error) as exc:
            error = error or f"{type(exc).__name__}: {exc}"
    return OwnPrediction(arrays["fit"], arrays["val"], error=None if error is None else str(error),
                         lost=bool(message.get("lost")))


def values_of_row(row: Mapping[str, Any]) -> OwnPrediction:
    """The values a result file's ``row`` holds for its answer, as the method's call gave them: where it gave none for a set of
    points, the row has a NaN at every point (:func:`score_answer`)."""
    error = row.get("prediction_error")

    def values(column: str) -> np.ndarray | None:
        if row[column] is None:
            return None
        array = np.asarray(row[column], dtype=float).reshape(-1)
        return None if error is not None and np.isnan(array).all() else array

    return OwnPrediction(values("y_pred"), values("y_pred_val"), error=error)


def points_replaced(own: Sequence[float] | np.ndarray | None, formula: Sequence[float] | np.ndarray | None) -> int:
    """At how many points the method's own value is a finite number and the written formula has none (it is undefined or
    infinite there, or cannot be evaluated at all: ``formula`` None)."""
    if own is None:
        return 0
    finite = np.isfinite(np.asarray(own, dtype=float).reshape(-1))
    if formula is None:
        return int(finite.sum())
    return int((finite & ~np.isfinite(np.asarray(formula, dtype=float).reshape(-1))).sum())


def score_answer(record: dict[str, Any], sample: Any, own: OwnPrediction | None,
                 formula: Callable[[], tuple[Any, Any]]) -> None:
    """Put the values the answer is scored by into ``record`` (a row, with the targets of ``sample``): the method's own
    (``own``), or those of the written formula for a method without a prediction call (None). ``formula()`` evaluates the
    text on both sets of points.

    The row says in ``scored_values`` which they are. ``support_fvu`` and ``validation_fvu`` are their FVUs, against the
    clean targets as every metric is, ``formula_fvu_fit`` and ``formula_fvu_val`` the formula's, ``formula_error`` why the
    formula has none, and ``points_replaced_fit`` and ``points_replaced_val`` count the points :func:`points_replaced` names.
    Where the method's call gave no values the row has a NaN at every point of the set, ``prediction_error`` says why, and
    ``worker_death`` how the process that predicts ended, if the call has ended it.
    Raises :class:`LostPrediction` where srbf never got to make the call, and whatever ``formula`` raises where the formula's
    values are the ones that are scored: the problem then has no answer."""
    written: list[np.ndarray] | None = None
    if own is not None and own.lost:
        raise LostPrediction(own.error)
    if own is not None and own.error is not None:
        record["prediction_error"] = own.error
        if own.death is not None:
            record["worker_death"] = dict(own.death)
        own = OwnPrediction(*(np.full(np.size(targets), np.nan) if values is None else values
                              for values, targets in ((own.fit, sample.y_support), (own.val, sample.y_validation))))
    try:
        written = [np.asarray(values, dtype=float).reshape(-1) for values in formula()]
        for values, targets in zip(written, (sample.y_support, sample.y_validation)):
            if values.size != np.size(targets):
                raise ValueError(f"{values.size} predictions for {np.size(targets)} points")
    except Exception as exc:  # noqa: BLE001 - evaluation errors vary
        if own is None:
            raise
        written = None
        record["formula_error"] = f"{type(exc).__name__}: {exc}"
    scored = written if own is None else [np.zeros(0) if v is None else v for v in (own.fit, own.val)]
    assert scored is not None
    record["scored_values"] = "formula" if own is None else "own"
    record["y_pred"], record["y_pred_val"] = (values.reshape(-1, 1).copy() for values in scored)
    for k, (name, split, targets) in enumerate((("support_fvu", "fit", sample.y_support),
                                                ("validation_fvu", "val", sample.y_validation))):
        if not np.size(targets):
            continue
        record[name] = float(fvu(np.asarray(targets, dtype=float).reshape(-1), scored[k]))
        if written is not None:
            record[f"formula_fvu_{split}"] = float(fvu(np.asarray(targets, dtype=float).reshape(-1), written[k]))
        if own is not None:
            record[f"points_replaced_{split}"] = points_replaced(scored[k], None if written is None else written[k])


class LostPrediction(RuntimeError):
    """srbf never got to ask the method for the values of its answer, which says nothing about the method."""

    def fail(self, record: dict[str, Any]) -> None:
        """The problem of ``record`` has no answer that can be scored, by srbf's fault."""
        what = "srbf could not ask for the values of the method's answer"
        record["error"], record["error_detail"] = f"{what}: {error_line(str(self))}", f"{what}: {self}"
        record["error_class"], record["prediction_success"] = "infra", False


def no_values(record: Mapping[str, Any]) -> str | None:
    """In one line, why the method's own prediction gave no values for the answer in ``record``; None where it gave some and
    where there is no answer."""
    if not record.get("prediction_success") or not record.get("prediction_error"):
        return None
    return f"the method's own prediction gave no values for its answer: {error_line(str(record['prediction_error']))}"


__all__ = ["LIMIT_S", "LostPrediction", "PROBLEM_LIMIT_S", "OwnPrediction", "no_values", "one_per_point", "own_prediction",
           "own_predictions", "points_replaced", "read_prediction", "score_answer", "values_of_row"]
