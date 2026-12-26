"""Numeric evaluation metrics for comparing predictions to ground truth."""
from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np


def safe_divide(a: float, b: float) -> float:
    """Divide ``a`` by ``b``, returning 0 for 0/0 and inf for x/0."""
    if b == 0:
        if a == 0:
            return 0.0
        return np.inf
    if np.isnan(a) or np.isnan(b):
        return np.nan
    return a / b


@np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore")
def target_has_no_variance(y_true: Any) -> bool:
    """Whether targets cannot define an FVU: no points, or the same value on every point (the variance the FVU divides
    by is 0). The fit-quality metrics of such a split are undefined (``fit_quality_undefined_*``), and so is a front
    area measured on it (:func:`srbf.headline.problem_front_area`)."""
    if y_true is None:
        return True
    a = np.asarray(y_true, dtype=float).ravel()
    return a.size == 0 or bool(np.all(a == a[0]))


#: The points a front area is measured on (:func:`front_area_split`): the validation points, or the fitting points of a
#: problem without validation points.
FRONT_AREA_SPLITS = ("val", "fit")


def front_area_split(y_validation: Any, y_fit: Any) -> str | None:
    """The points a problem's front area is measured on, from its targets: ``"val"``, the validation points;
    ``"fit"``, the fitting points, for a problem without validation points (a measured dataset its authors give no test
    split for; ruled 2026-12-02); None where the FVU on those points is undefined, the targets having the same value on
    every point. A validation split whose targets have no variance does not fall back to the fitting points: its front
    area is undefined, as its validation FVU is."""
    n_validation = 0 if y_validation is None else np.asarray(y_validation).size
    if n_validation:
        return None if target_has_no_variance(y_validation) else "val"
    return None if target_has_no_variance(y_fit) else "fit"


def fvu(y_true: np.ndarray | None, y_pred: np.ndarray | None) -> float:
    """Compute Fraction of Variance Unexplained between two arrays.

    Uses numerical scaling to avoid floating-point precision issues.

    Parameters
    ----------
    y_true : np.ndarray or None
        Ground truth values.
    y_pred : np.ndarray or None
        Predicted values.

    Returns
    -------
    float
        FVU value.  Returns ``np.inf`` when inputs are invalid.
    """
    if y_pred is None or y_true is None:
        return np.inf

    # Coerce to float64 arrays up front. Non-numeric input (a bare scalar, a python list, or a
    # None embedded in an object array from a placeholder row) is invalid -> worst (inf). Doing the
    # conversion here -- rather than a pre-conversion np.isnan() guard -- fixes both a list-input
    # crash and an object-dtype crash; a scalar/array nan is then caught by the finite-check below.
    try:
        y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
        y_true = np.asarray(y_true, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return np.inf

    # Degenerate empty inputs -> inf per the documented contract (an empty array would crash the
    # np.max reduction in the non-finite branch below).
    if y_pred.size == 0 or y_true.size == 0:
        return np.inf

    # Ground truth finite but prediction not (incl. a scalar/array nan) → infinite error
    if np.isfinite(y_true).all() and not np.isfinite(y_pred).all():
        return np.inf

    def _normalized_by_gt() -> float:
        # Scale-invariant fallback for when the 1/ss_res rescale would mis-behave: normalize the
        # residual and total spread by the GT magnitude BEFORE squaring (an O(1) normalizer that
        # never collapses a genuine divergence to 0 nor produces nan). Used by both the OVERFLOW
        # guard (huge divergent residual) and the UNDERFLOW guard (tiny-magnitude data).
        denom = np.max(np.abs(y_true))
        if not np.isfinite(denom) or denom == 0.0:
            return np.inf
        ss_res_n = np.mean(((y_true - y_pred) / denom) ** 2)
        ss_tot_n = np.mean(((y_true - np.mean(y_true)) / denom) ** 2)
        if not np.isfinite(ss_res_n) or not np.isfinite(ss_tot_n):
            return np.inf
        return safe_divide(ss_res_n, ss_tot_n)

    # Scale by inverse MSE to avoid numerical issues. The squarings below intentionally probe for
    # overflow/underflow on extreme-magnitude inputs and branch on the finite-checks; the @np.errstate
    # decorator silences the expected numpy warnings so callers never see spam.
    ss_res = np.mean((y_true - y_pred) ** 2)
    if ss_res == 0:
        # Either a genuine perfect fit, OR squared-residual UNDERFLOW on tiny-magnitude data
        # (e.g. |y| ~ 1e-180: (diff)^2 underflows to 0 -> would spuriously read as perfect).
        # Distinguish by the un-squared max residual, which does not underflow.
        if np.max(np.abs(y_true - y_pred)) == 0.0:
            return 0.0                 # genuine perfect fit (byte-identical to before)
        return _normalized_by_gt()     # underflow -> recover a scale-invariant result

    # Overflow guard. A finite-but-DIVERGENT prediction can make the squared residual overflow to
    # +inf; the 1/ss_res rescale below would then drive scale -> 0, collapsing every term so
    # safe_divide(0, 0) returns 0.0 and is_perfect_fit() spuriously fires
    # (e.g. fvu([1,2,3,4,5], [1,2,3,4,1e167]) used to return 0.0).
    if not np.isfinite(ss_res):
        return _normalized_by_gt()

    scale = 1.0 / ss_res

    ss_res_s = np.mean((y_true * scale - y_pred * scale) ** 2)
    ss_tot_s = np.mean((y_true * scale - np.mean(y_true * scale, keepdims=True)) ** 2)

    # Underflow guard. A subnormal-but-finite ss_res makes `scale` huge enough that the rescaled
    # sums overflow to +inf -> safe_divide(inf, inf) = nan (e.g. |y| ~ 1e-154). FVU must never be
    # nan; fall back to the GT-magnitude normalization. (Never fires for normal-magnitude data, so
    # the finite path stays byte-identical.)
    if not np.isfinite(ss_res_s) or not np.isfinite(ss_tot_s):
        return _normalized_by_gt()

    return safe_divide(ss_res_s, ss_tot_s)


def fvu_exact(y_true: np.ndarray | None, y_pred: np.ndarray | None) -> float:
    """EXACT rational FVU -- the reference :func:`fvu` is certified against, not a faster path.

    Every finite float IS a rational number, so :class:`fractions.Fraction` evaluates
    ``sum((y-yhat)^2) / sum((y-mean)^2)`` with **no rounding at any step** and no exponent range at
    all: the FastSRB span (``|y|`` from 1e-30 to 5e36, whose float32 squares overflow and whose
    float64 squares do not) is arithmetically indistinguishable from unit-scale data here. Use it to
    settle a verdict, never in a hot loop -- it is ~1e3x slower than the float64 path.

    Why it matters: dividing by a float32 ``np.var(y)`` scores ``fvu = finite/inf = 0.0`` on targets
    of that span, a free "perfect recovery". Rows whose float64 FVU lands within a decade of a
    decision threshold should be re-settled here before the verdict is quoted.

    Parameters
    ----------
    y_true : np.ndarray or None
        Ground truth values.
    y_pred : np.ndarray or None
        Predicted values.

    Returns
    -------
    float
        FVU value. Returns ``np.inf`` when inputs are invalid or non-finite, ``0.0`` for an exactly
        constant target fitted exactly (matching :func:`fvu`'s degenerate-variance contract).
    """
    if y_pred is None or y_true is None:
        return np.inf

    try:
        yp = np.asarray(y_pred, dtype=np.float64).ravel()
        yt = np.asarray(y_true, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return np.inf

    if yp.size == 0 or yt.size == 0 or yp.size != yt.size:
        return np.inf
    if not (np.isfinite(yt).all() and np.isfinite(yp).all()):
        return np.inf

    true_q = [Fraction(float(v)) for v in yt]
    pred_q = [Fraction(float(v)) for v in yp]
    n = len(true_q)

    mean_q = sum(true_q) / n
    ss_res = sum((a - b) * (a - b) for a, b in zip(true_q, pred_q))
    ss_tot = sum((a - mean_q) * (a - mean_q) for a in true_q)

    if ss_tot == 0:
        # Degenerate (constant) target: only an EXACT reproduction is perfect. Same contract as
        # srbf.fit.scoring.compute_fvu -- any absolute tolerance would reintroduce scale-dependence.
        return 0.0 if ss_res == 0 else float(np.inf)

    ratio = ss_res / ss_tot
    try:
        return float(ratio)
    except OverflowError:
        return float(np.inf)


def r2(y_true: np.ndarray | None, y_pred: np.ndarray | None) -> float:
    """Coefficient of determination, ``1 - fvu``: 1 is a perfect fit, 0 is as good as predicting the mean.

    It has :func:`fvu`'s numerics, so a recovered fit reads exactly 1.0 and the two metrics can never
    disagree. There is no lower bound: a prediction worse than the mean predictor is negative, and one with
    an infinite FVU (a non-finite prediction, or no prediction at all) is ``-inf``. One diverging prediction
    therefore decides a mean; summarize the column by its median.
    """
    return float(1.0 - fvu(y_true, y_pred))


# The floor of log10 FVU: the double-precision epsilon (2^-52, log10 = -15.65). Below it the unexplained variance is
# smaller than about one rounding unit of the variance it is divided by, so the value is rounding noise: the same
# formula written two ways lands anywhere from -16 to -320, or at exactly 0 (-inf) when the arithmetic happens to agree
# bit for bit. On the floor these are one value, and an exact fit counts in a mean like any other fit.
LOG10_FVU_FLOOR = float(np.log10(np.finfo(np.float64).eps))


def log10_fvu(y_true: np.ndarray | None, y_pred: np.ndarray | None) -> float:
    """Compute log10 of the Fraction of Variance Unexplained, floored at the double-precision epsilon.

    An exact fit (FVU 0) and any FVU below ``2**-52`` give :data:`LOG10_FVU_FLOOR` (about -15.65), never ``-inf``;
    an invalid or non-finite prediction gives ``+inf``.
    """
    return float(np.log10(max(fvu(y_true, y_pred), np.finfo(np.float64).eps)))


def is_perfect_fit(y_true: np.ndarray | None, y_pred: np.ndarray | None) -> bool:
    """Check if ``y_pred`` perfectly fits ``y_true`` within float32 epsilon."""
    return bool(fvu(y_true, y_pred) <= np.finfo(np.float32).eps)


def naninfmean(a: np.ndarray) -> float:
    """Compute the mean of an array, ignoring NaN and Inf values."""
    a = np.asarray(a, dtype=np.float64)
    return float(np.nanmean(a[np.isfinite(a)]))
