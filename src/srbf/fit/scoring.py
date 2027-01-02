"""The fit's error, its score and the order of candidates: the two-part code.

Ported from flash-ansr 0.20.1 (``flash_ansr/scoring.py``, tag ``v0.20.1``) for the oracle and the refining baselines,
with the unit errors are squared in (:func:`error_unit`) added: the FVU, the score ``log10(FVU) + w * bits``, the two-part code's weight
``2 / (n log2 10)`` for a fit on ``n`` points, and the order of a candidate pool (score ascending, then the shorter
expression, then the tokens). Only the two-part code is kept: it is the one ranking srbf's fits use. A method's own
ranking stays inside the method's worker.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from simplipy.utils import is_numeric_string

__all__ = ["FLOAT64_EPS", "MILLIBITS_PER_BIT", "PARETO_RANK_NOT_COMPUTED", "RankingError", "compute_fvu",
           "count_constants", "error_unit", "is_constant_token", "normalize_variance", "order_rows", "same_predictions",
           "score_from_fvu", "score_row", "target_variance", "two_part_strength", "two_part_weights"]

FLOAT64_EPS: float = float(np.finfo(np.float64).eps)
#: Prices are kept in thousandths of a bit; the score weighs bits.
MILLIBITS_PER_BIT = 1000.0
#: The Pareto rank of a row ordered by a scalar score (no front is computed).
PARETO_RANK_NOT_COMPUTED = -1

# The constant spellings of flash-ansr's tokenizer (IEEE-754 spans) count as one constant per span; srbf's fits never
# emit them, the counting rule is kept whole so that a count agrees with flash-ansr's on any expression.
_IEEE754_START_TOKEN = "<ieee754>"
_IEEE754_END_TOKEN = "</ieee754>"
_BYTE_TOKEN_SET = frozenset(f"<b{value:02x}>" for value in range(256))


class RankingError(ValueError):
    """A ranking could not be produced: the declared criterion ordered nothing."""


def normalize_variance(variance: float) -> float:
    """``variance`` floored at :data:`FLOAT64_EPS` (non-finite: the floor). Not used by :func:`compute_fvu`: an
    absolute floor breaks the FVU's scale invariance. Kept for the baselines' internal API."""
    if not np.isfinite(variance):
        return FLOAT64_EPS
    return max(float(variance), FLOAT64_EPS)


def error_unit(y: Any) -> float:
    """The unit in which the errors on the targets ``y`` are squared: the power of two just above the largest finite
    ``|y|`` (1 where there is none). In units of 1, an error above 1e154 has no finite square. Dividing by a power of
    two is exact, so the FVU is the one the errors themselves give."""
    y = np.asarray(y, dtype=float)
    largest = float(np.max(np.abs(y[np.isfinite(y)]), initial=0.0))
    return 1.0 if largest == 0.0 else float(2.0 ** min(np.frexp(largest)[1], 1023))


def same_predictions(one: np.ndarray, other: np.ndarray, y: Any) -> bool:
    """Whether two spellings of a fit predict the targets ``y`` alike, up to rounding: at every point both are finite and
    within 1e-12 of the targets' unit (:func:`error_unit`) plus a relative 1e-9, or both NaN, or the same infinity."""
    return one.shape == other.shape and bool(np.allclose(one, other, rtol=1e-9, atol=1e-12 * error_unit(y), equal_nan=True))


def target_variance(y: Any) -> float:
    """The variance (``ddof=0``) of the targets ``y`` in the unit of :func:`error_unit`: what a fit's loss is divided by."""
    return float(np.var(np.asarray(y, dtype=float) / error_unit(y)))


def compute_fvu(loss: float, sample_count: int, variance: float) -> float:
    """The fraction of variance unexplained, ``loss / variance`` (both per point and in one unit), scale-invariant, no
    variance floor.

    One point or none: the raw ``loss`` (the variance is undefined). A non-finite ``loss`` or ``variance``: ``+inf``. A
    zero variance (a constant target): ``0`` for an exactly zero loss, else ``+inf``."""
    if sample_count <= 1:
        return float(loss)
    loss = float(loss)
    variance = float(variance)
    if not np.isfinite(loss) or not np.isfinite(variance):
        return float("inf")
    if variance <= 0.0:
        return 0.0 if loss == 0.0 else float("inf")
    return loss / variance


def score_from_fvu(fvu: float, n_nodes: int, constant_count: int, log_prob: float | None, node_penalty: float,
                   constants_penalty: float, likelihood_penalty: float, mdl: float | None = None,
                   mdl_penalty: float = 0.0) -> float:
    """``log10(FVU)`` plus the penalties (lower is better). A perfect fit (``fvu == 0``) is floored at
    :data:`FLOAT64_EPS`, so it gets the best finite score; a non-finite or negative FVU gets ``+inf``; an unpriced row
    under a live ``mdl_penalty`` gets ``+inf``. ``mdl`` is in milli-bits, ``mdl_penalty`` per bit."""
    if fvu == 0.0:
        safe_fvu = FLOAT64_EPS
    elif not np.isfinite(fvu) or fvu < 0.0:
        return float("inf")
    else:
        safe_fvu = max(float(fvu), FLOAT64_EPS)
    likelihood_term = 0.0
    if log_prob is not None and np.isfinite(log_prob):
        likelihood_term = likelihood_penalty * (-float(log_prob))
    mdl_term = 0.0
    if mdl_penalty != 0.0:
        if mdl is None or not np.isfinite(mdl):
            return float("inf")
        mdl_term = mdl_penalty * (float(mdl) / MILLIBITS_PER_BIT)
    return float(np.log10(safe_fvu)
                 + node_penalty * n_nodes
                 + constants_penalty * max(int(constant_count), 0)
                 + likelihood_term
                 + mdl_term)


def is_constant_token(token: str) -> bool:
    """Whether ``token`` is a constant of a prefix expression: ``<constant>``, ``C_i``, a named literal (``0``, ``1``,
    ``(-1)``, ``np.pi``, ``np.e``, the float specials), any number SimpliPy spells (a decimal or a one-token rational
    such as ``3/2``: :func:`simplipy.utils.is_numeric_string`), and flash-ansr's IEEE-754 span opener (one constant per
    span: its byte tokens and its closing tag are not counted)."""
    if token in ("<constant>", "<float>", _IEEE754_START_TOKEN):
        return True
    if token == _IEEE754_END_TOKEN or token in _BYTE_TOKEN_SET:
        return False
    if token.startswith("C_") and token[2:].isdigit():
        return True
    if token in {"0", "1", "(-1)", "np.pi", "np.e", 'float("inf")', 'float("-inf")', 'float("nan")'}:
        return True
    return is_numeric_string(token)


def count_constants(expression: Iterable[str] | None) -> int:
    """The constant tokens of ``expression`` (:func:`is_constant_token`); ``None``: 0."""
    if expression is None:
        return 0
    return sum(1 for token in expression if is_constant_token(str(token)))


def _spells_a_number(token: str) -> bool:
    """A number in SimpliPy's token grammar, one-token rationals (``3/2``) included; ``float()`` refuses those."""
    return is_numeric_string(token)


#: The count metrics :func:`score_row` adds as plain addends when a weight names them.
_COUNT_METRICS: dict[str, Any] = {
    "n_constant_placeholders": lambda r: sum(1 for t in (r.get("expression") or []) if t == "<constant>"),
    "n_typed_literals": lambda r: sum(1 for t in (r.get("expression") or [])
                                      if t != "<constant>" and _spells_a_number(str(t))),
}


def two_part_strength(n_points: int) -> float:
    """The two-part code's weight in decades of FVU per bit, for a fit on ``n_points`` support points:
    ``2 / (n log2 10)``. The two-part description length ``(n/2) log2(FVU) + bits``, divided by ``(n/2) log2(10)``,
    is ``log10(FVU) + bits * 2 / (n log2 10)``: the same order, on the score's scale."""
    n = int(n_points)
    if n < 1:
        raise RankingError(f"the two-part code needs at least one support point; got n_points={n_points!r}")
    return 2.0 / (n * math.log2(10.0))


def two_part_weights(n_points: int) -> dict[str, float]:
    """The score's weights under the two-part code for a fit on ``n_points`` finite support points."""
    return {"mdl": two_part_strength(n_points)}


def score_row(result: Mapping[str, Any], weights: Mapping[str, float]) -> float:
    """The score of one candidate row (``fvu``, ``expression``, ``constant_count``, ``log_prob``, ``mdl`` in
    milli-bits) under ``weights``: ``log10(fvu) + sum_k w_k m_k`` (:func:`score_from_fvu` for nodes, constants,
    likelihood and price; the two count metrics as addends)."""
    fvu = result.get("fvu", np.nan)
    expression = result.get("expression") or []
    constant_count = result.get("constant_count")
    if constant_count is None:
        constant_count = count_constants(expression)
    base = score_from_fvu(
        float(fvu),
        len(expression),
        int(constant_count),
        result.get("log_prob"),
        float(weights.get("n_nodes", 0.0)),
        float(weights.get("n_constants", 0.0)),
        float(weights.get("neg_log_prob", 0.0)),
        result.get("mdl"),
        float(weights.get("mdl", 0.0)),
    )
    extra = 0.0
    for name in ("n_constant_placeholders", "n_typed_literals"):
        w = float(weights.get(name, 0.0))
        if w != 0.0:
            extra += w * float(_COUNT_METRICS[name](result))
    return base + extra


def order_rows(rows: Sequence[dict[str, Any]], n_points: int) -> list[dict[str, Any]]:
    """Score and order candidate rows under the two-part code for a fit on ``n_points`` finite support points.

    Rows that carry a ``score`` key are re-scored in place (``nan`` when ``fvu`` is not finite) and every row gets
    ``pareto_rank`` :data:`PARETO_RANK_NOT_COMPUTED`. The result is a new list of the same rows: score ascending, nan
    last, then the shorter expression, then the tokens. Raises :class:`RankingError` when no row could be priced (the
    order would be the tie-break's alone)."""
    rows = list(rows)
    if not rows:
        return []
    weights = two_part_weights(n_points)
    priceable = sum(1 for r in rows if r.get("mdl") is not None and np.isfinite(r.get("mdl", np.nan)))
    if priceable == 0:
        raise RankingError(
            f"the two-part code weighs the price at {weights['mdl']} per bit but none of the {len(rows)} candidates "
            f"could be priced, so the order would be the expression-token tie-break's alone")
    for r in rows:
        if "score" in r:
            if r.get("constant_count") is None:
                r["constant_count"] = int(count_constants(r.get("expression", [])))
            r["score"] = score_row(r, weights) if np.isfinite(r.get("fvu", np.nan)) else np.nan
    for r in rows:
        r["pareto_rank"] = PARETO_RANK_NOT_COMPUTED
    return list(sorted(rows, key=lambda x: (
        x["score"] if not np.isnan(x["score"]) else float("inf"),
        np.isnan(x["score"]),
        len(x.get("expression", [])),
        tuple(map(str, x.get("expression", []))),
    )))
