"""The headline metrics: the front area of a run and the time index of a method.

A run is a method at one budget on one problem. It returns candidates, each with a price in bits (its description
length as written, :func:`srbf.pricing.price_bits`) and an FVU on the validation points (:func:`srbf.metrics.numeric.fvu`).

* :func:`front_area`: the share of the problem's box that the run's candidates dominate. The box spans lengths from
  the price of the support targets' mean written as a number (:func:`lower_edge_bits`) to 26 bits per support point
  (:func:`upper_edge_bits`), on a log2 axis, and FVU from the float64 epsilon to 1, on a log10 axis.
  :func:`problem_front_area` is the front area of a run on a problem: on the validation points, on the fitting points
  for a problem without validation points, and undefined where the targets it is measured on have no variance
  (:func:`front_area_split`).
* :func:`time_index`: the front area averaged over a time budget drawn log-uniformly from 1 ms to 1000 s, from the
  areas of a method's budgets on one problem and the budgets' times (:func:`budget_times`: geometric means over the
  problems each budget was timed on, a sample read off the front of :mod:`srbf.timing_order`'s order, failed fits left
  out). Only budgets that every larger budget of the method outlasts count (:func:`kept_budgets`).
* :func:`best_known_front`: a pseudo method built from the methods' own runs on a problem, the true-formula oracle's
  among them where the problem has one. It has a measurement at every time at which a method has one, and its
  candidates at time t are the union of the candidates of every method's last measurement at or before t;
  :func:`best_known_index` is its time index, computed as a method's. It is a relative reference: the best the methods
  have found together, not the best the problem allows.
* :func:`average_over_problems`: the problems' values (one run per problem) averaged with srbf's weights by the
  design-based average of :mod:`srbf.aggregate`, from each problem's benchmark, subset and problem type;
  :func:`difference_over_problems` the paired difference of two methods' values (or of a method and the best known
  front) averaged the same way.
* :func:`index_over_problems`: a method's index over the suite (:class:`Measurements`), with a 95 % interval that
  counts the error of the budget times as well as the problems' spread (two-phase linearisation, through
  :func:`time_index_gradient`); :func:`index_difference` the paired difference of two methods' indices. A method with a
  budget that could not be timed has no index: both return an :class:`IncompleteIndex` for it.

The method's index is the average of its time indices; the front area of a budget, averaged the same way, is plotted
at the budget's time. docs/headline.md has the definitions, the reasons and the sources.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from srbf.aggregate import (PROBLEM_TYPES, Q_DESIGN, SPLIT_DEFAULT, UNTYPED, Average, average, check_types,
                            problem_weights, type_counts)
from srbf.metrics.numeric import FRONT_AREA_SPLITS, LOG10_FVU_FLOOR, front_area_split
from srbf.pricing import price_bits
from srbf.timing_order import MIN_ANSWERED, TOO_FEW_ANSWERED, BudgetTime, inclusion, type_prefix

#: The float64 machine epsilon, 2^-52: the floor of an FVU, and the FVU at which the box's right edge is priced.
EPS = float(np.finfo(np.float64).eps)
#: Bits per support target at FVU = eps: (1/2) log2(1/eps) = 26, the Gaussian rate at a mean squared error of eps
#: times the targets' variance.
BITS_PER_TARGET = 0.5 * math.log2(1.0 / EPS)
#: The time range of the index in reference-machine seconds, a protocol constant: 1 ms to 1000 s.
T_MIN = 1e-3
T_MAX = 1e3


# ---- the box -----------------------------------------------------------------------------------------------------
def _finite_targets(y_support: Any) -> np.ndarray:
    y = np.asarray(y_support, dtype=np.float64).ravel()
    return y[np.isfinite(y)]


def mean_prefix(y_support: Any) -> list[str]:
    """The constant formula "predict the mean": the mean of the finite support targets as a one-token prefix, written
    as the shortest decimal that reads back as the same float64 (Python's ``repr``). Raises ValueError when no target is
    finite or the mean overflows."""
    y = _finite_targets(y_support)
    if y.size == 0:
        raise ValueError("the support targets hold no finite value")
    with np.errstate(over="ignore"):
        mean = float(np.mean(y))
    if not math.isfinite(mean):
        raise ValueError(f"the mean of the support targets is {mean}")
    return [repr(mean)]


def lower_edge_bits(y_support: Any, engine: Any) -> float:
    """The box's left edge, L_lo: the price in bits of the support targets' mean written as a number
    (:func:`mean_prefix`), priced as written by :func:`srbf.pricing.price_bits` like every prediction: the literal
    code of that decimal, every digit of it."""
    return price_bits(engine, mean_prefix(y_support))


def upper_edge_bits(n_support: int) -> float:
    """The box's right edge, L_hi = (n/2) log2(1/eps) = 26 n bits for n support points: what the n targets cost,
    given their mean and variance, to a mean squared error of eps times their variance (FVU = eps)."""
    if int(n_support) != n_support or n_support < 1:
        raise ValueError(f"the number of support points is a positive integer, got {n_support!r}")
    return int(n_support) * BITS_PER_TARGET


def box_edges(y_support: Any, engine: Any) -> tuple[float, float]:
    """``(L_lo, L_hi)`` of a problem from its support targets: :func:`lower_edge_bits` and
    :func:`upper_edge_bits` over the finite targets."""
    y = _finite_targets(y_support)
    return lower_edge_bits(y, engine), upper_edge_bits(y.size)


def _check_edges(l_lo: float, l_hi: float) -> None:
    for name, value in (("l_lo", l_lo), ("l_hi", l_hi)):
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} is a positive number of bits, got {value!r}")


# ---- the front area ----------------------------------------------------------------------------------------------
def front_coordinates(bits: Any, fvu: Any, *, l_lo: float, l_hi: float) -> tuple[np.ndarray, np.ndarray]:
    """The candidates' coordinates in the unit box, ``(u, v)``, both clipped to [0, 1]:

    * u = (log2 L - log2 L_lo) / (log2 L_hi - log2 L_lo), 0 for a candidate at most L_lo long;
    * v = (log10 F - log10 eps) / (0 - log10 eps), the FVU F floored at eps.

    A candidate whose price or FVU is not finite (an expression the engine cannot price, a fit that diverged) is left
    out. Raises ValueError for arrays of different lengths, an edge that is not a positive number, or ``l_hi <= l_lo``.
    """
    _check_edges(l_lo, l_hi)
    if l_hi <= l_lo:
        raise ValueError(f"the box has no width: l_hi = {l_hi} <= l_lo = {l_lo}")
    length = np.asarray(bits, dtype=np.float64).ravel()
    error = np.asarray(fvu, dtype=np.float64).ravel()
    if length.shape != error.shape:
        raise ValueError(f"{length.size} prices for {error.size} FVUs")
    keep = np.isfinite(length) & np.isfinite(error)
    length, error = length[keep], error[keep]
    u = np.where(length <= l_lo, 0.0,
                 (np.log2(np.maximum(length, l_lo)) - math.log2(l_lo)) / (math.log2(l_hi) - math.log2(l_lo)))
    v = (np.log10(np.maximum(error, EPS)) - LOG10_FVU_FLOOR) / (0.0 - LOG10_FVU_FLOOR)
    return np.clip(u, 0.0, 1.0), np.clip(v, 0.0, 1.0)


def _staircase(u: Any, v: Any) -> tuple[np.ndarray, np.ndarray]:
    """The points of the front, in the unit box: the points below every point to their left, ``u`` strictly increasing
    and ``v`` strictly decreasing. A dominated point, a duplicate and a point on the far edges (u = 1 or v = 1) are
    dropped; coordinates outside [0, 1] are clipped. The union of several sets of points has the staircase of the union
    of their staircases."""
    u = np.clip(np.asarray(u, dtype=np.float64).ravel(), 0.0, 1.0)
    v = np.clip(np.asarray(v, dtype=np.float64).ravel(), 0.0, 1.0)
    if u.shape != v.shape:
        raise ValueError(f"{u.size} u for {v.size} v")
    keep = (u < 1.0) & (v < 1.0)          # a point on the far edges dominates nothing
    u, v = u[keep], v[keep]
    if u.size == 0:
        return u, v
    order = np.lexsort((v, u))            # by u, ties by v
    u, v = u[order], v[order]
    previous_lowest = np.append(np.inf, np.minimum.accumulate(v)[:-1])
    front = v < previous_lowest
    return u[front], v[front]


def dominated_area(u: Any, v: Any) -> float:
    """The area of the union of the rectangles [u_i, 1] x [v_i, 1]: the share of the unit box the points dominate (the
    2-D hypervolume with reference point (1, 1)). Computed from the staircase of the points, without a grid; 0 for no
    points. Coordinates outside [0, 1] are clipped."""
    u, v = _staircase(u, v)               # u strictly increasing, v strictly decreasing
    if u.size == 0:
        return 0.0
    widths = np.diff(np.append(u, 1.0))
    return math.fsum((widths * (1.0 - v)).tolist())


def front_area(bits: Any, fvu: Any, *, l_lo: float, l_hi: float) -> float:
    """The front area of a run: the share of the box that its candidates dominate, in [0, 1].

    ``bits`` and ``fvu`` hold each candidate's price in bits and its FVU on the validation points; ``l_lo`` and
    ``l_hi`` are the box's edges (:func:`box_edges`). A run without candidates (a failed run) has area 0, as does a
    box without width (``l_hi <= l_lo``, possible only with one or two support points). Candidates as long as L_hi or
    longer, or no better than the mean (FVU >= 1), dominate nothing; see :func:`front_coordinates` for the rest."""
    _check_edges(l_lo, l_hi)
    if l_hi <= l_lo:
        return 0.0
    return dominated_area(*front_coordinates(bits, fvu, l_lo=l_lo, l_hi=l_hi))


def problem_front_area(bits: Any, fvu_val: Any, fvu_fit: Any, *, l_lo: float, l_hi: float, y_validation: Any,
                       y_fit: Any) -> float | None:
    """The front area of a run on one problem, as the averages take it: :func:`front_area` of its candidates' prices
    ``bits`` and their FVUs on the points :func:`front_area_split` names for the problem, ``fvu_val`` on the validation
    points or ``fvu_fit`` on the fitting points; None (undefined) where it names none. The box is the problem's
    (:func:`box_edges`, from the fitting targets) either way. A problem's front area is undefined for every method and
    budget alike, so the averages leave the problem out."""
    split = front_area_split(y_validation, y_fit)
    if split is None:
        return None
    return front_area(bits, fvu_val if split == "val" else fvu_fit, l_lo=l_lo, l_hi=l_hi)


# ---- over time ---------------------------------------------------------------------------------------------------
def _log_budget_time(times: Any, weights: Any) -> float:
    t = np.asarray(times, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    if t.size == 0:
        raise ValueError("a budget's time needs at least one per-problem time")
    if w.shape != t.shape:
        raise ValueError(f"{w.size} weights for {t.size} times")
    if not (np.isfinite(t).all() and (t > 0).all()):
        raise ValueError("per-problem times are positive finite seconds")
    if not (np.isfinite(w).all() and (w >= 0).all() and w.sum() > 0):
        raise ValueError("weights are finite, at least 0, and not all 0")
    return math.fsum((w * np.log10(t)).tolist()) / math.fsum(w.tolist())


def budget_time(times: Any, weights: Any) -> float:
    """A budget's time: the weighted geometric mean of its calibrated per-problem times in seconds, 10 ** (sum w log10 t
    / sum w). The headline takes it within each problem type and then over the types (:func:`budget_times`). A
    failed fit (no prediction) has no time and is not passed: failures do not count towards the time. Raises
    ValueError for no times, a time that is not a positive finite number, or weights that are negative or all 0."""
    return float(10.0 ** _log_budget_time(times, weights))


def _budgets_and_times(budgets: Any, times: Any) -> tuple[np.ndarray, np.ndarray]:
    b = np.asarray(budgets, dtype=np.float64).ravel()
    t = np.asarray(times, dtype=np.float64).ravel()
    if b.shape != t.shape:
        raise ValueError(f"{b.size} budgets for {t.size} times")
    if not np.isfinite(b).all() or np.unique(b).size != b.size:
        raise ValueError("budgets are distinct finite numbers")
    if not (np.isfinite(t).all() and (t > 0).all()):
        raise ValueError("budget times are positive finite seconds")
    return b, t


def kept_budgets(budgets: Any, times: Any) -> np.ndarray:
    """Which of a method's budgets count, in the input order: a budget counts only if every larger budget of the method
    is slower (a strictly longer time). Decided by the budgets and their times alone, never by results. Budgets whose
    time is overhead-bound and out of order drop out."""
    b, t = _budgets_and_times(budgets, times)
    if b.size == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(b)
    t_sorted = t[order]
    # the shortest time among the larger budgets (inf for the largest)
    faster_later = np.append(np.minimum.accumulate(t_sorted[::-1])[::-1][1:], np.inf)
    keep = np.empty(b.size, dtype=bool)
    keep[order] = t_sorted < faster_later
    return keep


def _curve(budgets: Any, times: Any, areas: Any, t_min: float, t_max: float
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None:
    """The counted budgets of a curve in time order: (their positions in the input, tau = log10 t, areas, log10 t_min,
    log10 t_max); None where the problem's front area is undefined (every area None)."""
    if not (math.isfinite(t_min) and math.isfinite(t_max) and 0 < t_min < t_max):
        raise ValueError(f"the time range is 0 < t_min < t_max, got ({t_min}, {t_max})")
    b, t = _budgets_and_times(budgets, times)
    listed = list(np.ravel(np.asarray(areas, dtype=object)))
    if listed and all(x is None for x in listed):
        return None                       # undefined on this problem, for every budget alike
    if any(x is None for x in listed):
        raise ValueError("a problem's front area is undefined for every budget or for none")
    a = np.asarray(listed, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"{b.size} budgets for {a.size} areas")
    if not np.isfinite(a).all():
        raise ValueError("areas are finite numbers")
    where = np.flatnonzero(kept_budgets(b, t))
    tau, a = np.log10(t[where]), a[where]
    order = np.argsort(tau)
    return where[order], tau[order], a[order], math.log10(t_min), math.log10(t_max)


def time_index(budgets: Any, times: Any, areas: Any, *, t_min: float = T_MIN, t_max: float = T_MAX) -> float | None:
    """The time index of a method on one problem, in [0, 1] for areas in [0, 1]; None where the problem's front area
    is undefined (every area None, :func:`problem_front_area`).

    ``budgets``, ``times`` and ``areas`` give, per budget, the budget's value, its time in seconds (:func:`budget_times`)
    and the run's front area. The budgets that count (:func:`kept_budgets`), ordered by time tau = log10 t, define the
    front area over time q(tau): 0 before the first budget's time, linear in tau between budgets, and held at the last
    budget's area after it (the largest budget can always be run again). The index is the mean of q over
    [log10 t_min, log10 t_max]; budgets outside that range are cut at its edges. The integral of the piecewise-linear q
    is summed in closed form, trapezoid by trapezoid."""
    curve = _curve(budgets, times, areas, t_min, t_max)
    if curve is None:
        return None
    _, tau, a, lo, hi = curve
    if tau.size == 0 or tau[0] >= hi:
        return 0.0
    start = max(lo, float(tau[0]))
    knots = np.concatenate(([start], tau[(tau > start) & (tau < hi)], [hi]))
    values = np.interp(knots, tau, a)     # interpolates between budgets, holds A_K after the last one
    integral = math.fsum((np.diff(knots) * (values[:-1] + values[1:]) / 2.0).tolist())
    return integral / (hi - lo)


def time_index_gradient(budgets: Any, times: Any, areas: Any, *, t_min: float = T_MIN,
                        t_max: float = T_MAX) -> np.ndarray | None:
    """The derivative of :func:`time_index` with respect to each budget's tau = log10 t, in the input order, with the
    budgets that count held fixed (a budget that does not count has derivative 0); None where the index is undefined.

    Moving a counted budget's time moves the curve's corner at it: between budgets k and k + 1, with slope
    s = (A_{k+1} - A_k) / (tau_{k+1} - tau_k), q changes by -s times the corner's hat function, so an interior budget
    of a curve inside the time range has derivative (A_{k-1} - A_{k+1}) / (2 R), R = log10 t_max - log10 t_min; the
    first budget, where q steps up from 0, adds -A_1 / R, and the last, after which q is held, has (A_{K-1} - A_K) / (2 R).
    Only the parts of the curve inside the time range count, so budgets beyond its edges are cut as the index cuts
    them. Exact where the budgets' order and the edges are not crossed (the index is piecewise smooth in tau)."""
    curve = _curve(budgets, times, areas, t_min, t_max)
    if curve is None:
        return None
    where, tau, a, lo, hi = curve
    grad = np.zeros(np.asarray(budgets).size, dtype=np.float64)
    if tau.size == 0 or tau[0] >= hi:
        return grad
    start = max(lo, float(tau[0]))
    g = np.zeros(tau.size, dtype=np.float64)
    if tau[0] > lo:
        g[0] -= a[0]                      # the curve steps up from 0 at the first budget's time
    for k in range(tau.size - 1):
        x0, x1 = max(start, float(tau[k])), min(hi, float(tau[k + 1]))
        if x1 <= x0:
            continue
        d = float(tau[k + 1] - tau[k])
        slope = float(a[k + 1] - a[k]) / d
        rise = ((x1 - tau[k]) ** 2 - (x0 - tau[k]) ** 2) / (2.0 * d)     # the integral of (x - tau_k) / d
        g[k + 1] -= slope * rise
        g[k] -= slope * ((x1 - x0) - rise)
    grad[where] = g / (hi - lo)
    return grad


# ---- the best known front ----------------------------------------------------------------------------------------
class Run(NamedTuple):
    """One measurement of a method on one problem: its ``budget``, the budget's ``time`` in seconds
    (:func:`budget_times`), and its candidates' prices in ``bits`` with their FVUs on the validation points (``fvu_val``)
    and on the fitting points (``fvu_fit``). A failed run has no candidates."""
    budget: float
    time: float
    bits: Any = ()
    fvu_val: Any = ()
    fvu_fit: Any = ()


def best_known_front(members: Mapping[str, Sequence[Run]], *, l_lo: float, l_hi: float, y_validation: Any,
                     y_fit: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """The best known front on one problem: a pseudo method built from the runs of the methods of a comparison
    (``members[method]``: that method's runs on the problem; on a problem with a true formula the oracle is one of them).

    It has a measurement at every time at which a member has one. Its candidates at time t are the union of the
    candidates of every member's last measurement at or before t: the latest of the member's budgets that count
    (:func:`kept_budgets`) to have finished by t; a failed measurement adds none, and a member without a measurement by
    t adds nothing. Returns ``(times, areas)``: those times in increasing order and the front area of the union at each,
    measured as a run's (:func:`problem_front_area`, on the points :func:`front_area_split` names); None where the
    problem's front area is undefined. :func:`best_known_index` is its index.

    It is relative: the best the members have found together by each time, not the best the problem allows. At every
    measurement of a member its area is at least the member's (it holds the member's candidates), and adding a member
    never lowers it. Between two measurements of a member, the member's index interpolates towards its next result while
    the best known front holds the candidates found so far, so there the member's curve can pass above it."""
    split = front_area_split(y_validation, y_fit)
    if split is None:
        return None
    _check_edges(l_lo, l_hi)
    lines: list[tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]] = []
    for runs in members.values():
        runs = list(runs)
        if not runs:
            continue
        b, t = _budgets_and_times([r.budget for r in runs], [r.time for r in runs])
        kept = sorted((r for r, k in zip(runs, kept_budgets(b, t)) if k), key=lambda r: r.time)
        stairs = []
        for r in kept:
            if l_hi <= l_lo:              # a box without width: every area is 0 (front_area)
                stairs.append((np.zeros(0), np.zeros(0)))
                continue
            stairs.append(_staircase(*front_coordinates(r.bits, r.fvu_val if split == "val" else r.fvu_fit,
                                                        l_lo=l_lo, l_hi=l_hi)))
        lines.append((np.array([r.time for r in kept], dtype=np.float64), stairs))
    if not lines:
        return np.zeros(0), np.zeros(0)
    times = np.unique(np.concatenate([t for t, _ in lines]))
    areas = np.empty(times.size)
    for i, now in enumerate(times):
        current = [stairs[j] for t, stairs in lines if (j := int(np.searchsorted(t, now, side="right")) - 1) >= 0]
        areas[i] = dominated_area(np.concatenate([u for u, _ in current]), np.concatenate([v for _, v in current]))
    return times, areas


def best_known_index(members: Mapping[str, Sequence[Run]], *, l_lo: float, l_hi: float, y_validation: Any,
                     y_fit: Any, t_min: float = T_MIN, t_max: float = T_MAX) -> float | None:
    """The time index of the best known front (:func:`best_known_front`) on one problem: :func:`time_index` of its
    measurements, the index of a method whose budgets are those times; None where the problem's front area is
    undefined."""
    front = best_known_front(members, l_lo=l_lo, l_hi=l_hi, y_validation=y_validation, y_fit=y_fit)
    if front is None:
        return None
    times, areas = front
    return time_index(np.arange(times.size), times, areas, t_min=t_min, t_max=t_max)


# ---- over problems -----------------------------------------------------------------------------------------------
#: Problem metadata keyed by problem: {catalog: {problem key: label}} (a problem's subset, or its problem type).
Labels = Mapping[str, Mapping[Any, str | None]]
_Key = tuple[str, Any]


def average_over_problems(problems: Mapping[str, Sequence[float | Sequence[float] | None]], *,
                          benchmarks: Mapping[str, str] | None, subsets: Mapping[str, Sequence[str | None]] | None,
                          types: Mapping[str, Sequence[str | None]] | None, q: float = Q_DESIGN,
                          split: str = SPLIT_DEFAULT, partial: bool = False) -> Average | None:
    """The average over problems of a per-problem value (a time index, or the front area at one budget), weighted as
    every srbf average is: ``problems[catalog]`` lists the value of each problem of the catalog, the value of its run;
    ``benchmarks`` ({catalog: benchmark}), ``subsets`` ({catalog: [subset of each problem]}) and ``types`` ({catalog:
    [problem type of each problem]}) place the problems, and :func:`srbf.aggregate.average` (kind ``"mean"``) averages
    them: a benchmark weighs the square root of its number of problems, every problem type present the same, a
    benchmark split across types in proportion (``q``, ``split``), with the 95 % interval over the problems of these
    benchmarks. The metadata are required, None only where it means what :func:`srbf.aggregate.average` makes of it (a
    catalog its own benchmark, its own subset, every problem untyped). A problem given as a sequence of several runs'
    values counts with their mean; a problem whose value is undefined (None) is left out of the mean, while its
    benchmark's weight counts all its problems. Typed problems that lack one of the four types are refused
    (:class:`srbf.aggregate.IncompleteTypes`) unless ``partial``: the average would count the types present equally and
    still read as the four-type average. None when no problem has a value."""
    if types is not None:
        check_types(type_counts({c: list(types.get(c) or [None] * len(v)) for c, v in problems.items()}), partial)
    runs = {name: [np.ravel(np.asarray(x, dtype=np.float64)).tolist() for x in values] for name, values in problems.items()}
    return average(runs, "mean", benchmarks=benchmarks, subsets=subsets, q=q, types=types, split=split)


def _defined(x: float | None) -> bool:
    return x is not None and math.isfinite(float(x))


def _order(*sources: Mapping[str, Mapping[Any, Any]]) -> dict[str, list[Any]]:
    """The problems of one or more {catalog: {key: ...}} mappings, each once: the first's order, then the others' new
    ones."""
    out: dict[str, dict[Any, None]] = {}
    for source in sources:
        for catalog, problems in source.items():
            keys = out.setdefault(catalog, {})
            for key in problems:
                keys.setdefault(key, None)
    return {catalog: list(keys) for catalog, keys in out.items()}


def _design(order: Mapping[str, Sequence[Any]], benchmarks: Mapping[str, str] | None, subsets: Labels | None,
            types: Labels | None, q: float, split: str) -> dict[str, Any]:
    """The keyword arguments of :func:`srbf.aggregate.average` for the problems of ``order``, the labels as lists."""
    def listed(labels: Labels | None) -> dict[str, list[str | None]] | None:
        if labels is None:
            return None
        return {c: [labels.get(c, {}).get(k) for k in keys] for c, keys in order.items()}
    return {"benchmarks": benchmarks, "subsets": listed(subsets), "types": listed(types), "q": q, "split": split}


def _check_design_types(design: Mapping[str, Any], partial: bool) -> None:
    """Refuse (:class:`srbf.aggregate.IncompleteTypes`) typed problems that lack one of the four types, unless
    ``partial``."""
    if design["types"] is not None:
        check_types(type_counts(design["types"]), partial)


def _rows(order: Mapping[str, Sequence[Any]], values: Mapping[_Key, float]) -> dict[str, list[float | None]]:
    return {c: [values.get((c, k)) for k in keys] for c, keys in order.items()}


def _weights(order: Mapping[str, Sequence[Any]], valued: set[_Key], design: Mapping[str, Any]) -> dict[_Key, float]:
    """Each problem of ``valued``'s weight in the average over the problems of ``order`` where only ``valued`` have a
    value (:func:`srbf.aggregate.problem_weights`): every problem of ``order`` counts in its benchmark's weight."""
    runs: dict[str, list[list[float | None]]] = {
        c: [[1.0] if (c, k) in valued else [None] for k in keys] for c, keys in order.items()}
    w = problem_weights(runs, **design)
    return {(c, k): x for c, keys in order.items() for k, x in zip(keys, w[c]) if x > 0}


def difference_over_problems(a: Mapping[str, Mapping[Any, float | None]],
                             b: Mapping[str, Mapping[Any, float | None]], *,
                             benchmarks: Mapping[str, str] | None, subsets: Labels | None, types: Labels | None,
                             q: float = Q_DESIGN, split: str = SPLIT_DEFAULT, partial: bool = False) -> Average | None:
    """The paired difference a - b averaged over problems, with its 95 % interval: ``a[catalog][problem]`` and
    ``b[catalog][problem]`` are two values on the same problems (two methods' front areas at a time, say), paired by
    the problem's key. Each problem both have a value on gives one difference, and the differences are averaged as
    :func:`average_over_problems` averages values, with the metadata keyed by problem: ``subsets`` and ``types`` are
    {catalog: {problem: label}}. A problem only one side has, or that either leaves undefined (None), is left out of
    the mean and counts in its benchmark's weight. Two methods' indices are compared by :func:`index_difference`, which
    counts the budget times' error too; neither this nor :func:`best_known_index` counts it, so a method's gap to the
    best known front counts no time error on either side. Typed problems lacking a type are refused as
    :func:`average_over_problems` refuses them, unless ``partial``. None when no problem pairs up."""
    order = _order(a, b)
    diffs: dict[_Key, float] = {}
    for c, keys in order.items():
        for k in keys:
            va, vb = a.get(c, {}).get(k), b.get(c, {}).get(k)
            if _defined(va) and _defined(vb):
                diffs[(c, k)] = float(va) - float(vb)      # type: ignore[arg-type]
    if not diffs:
        return None
    return average_over_problems(_rows(order, diffs), **_design(order, benchmarks, subsets, types, q, split),
                                 partial=partial)


# ---- the index over problems -----------------------------------------------------------------------------------------
class Timed(NamedTuple):
    """How one budget of a method was timed. ``fits[(catalog, row)]``: the calibrated seconds of each problem the budget
    was timed on, None where the fit failed (:func:`srbf.timing_order.timed_fits`). ``sample``: the ladder's record of
    the budget, which holds how many problems of each type's order the budget was timed on; None where every problem was
    timed (:class:`Measurements` without an order)."""
    fits: Mapping[_Key, float | None]
    sample: BudgetTime | None = None


class Measurements(NamedTuple):
    """A method's measurements on a suite of problems, for :func:`index_over_problems`. ``budgets``: the method's
    budgets. ``areas[catalog][problem]``: the problem's front area at each budget, in the order of ``budgets``
    (every one None where the front area is undefined, :func:`problem_front_area`); every problem of the suite has an
    entry. ``timing``: one :class:`Timed` per budget. ``order``: the timing order the budgets were timed on (the
    manifest of :mod:`srbf.timing_order`; a problem's key is then its row); None where every budget was timed on every
    problem. ``method``: the method's name, for messages and labels."""
    budgets: Sequence[float]
    areas: Mapping[str, Mapping[Any, Sequence[float | None]]]
    timing: Sequence[Timed]
    order: Mapping[str, Any] | None = None
    method: str = ""


@dataclass(frozen=True)
class Index(Average):
    """A method's index (:func:`index_over_problems`) or the difference of two (:func:`index_difference`): the average
    and its interval, and ``notes``, what every surface that shows the number says beside it: one entry per budget whose
    time does not rest on every problem type, for example "budget 64: timed on 3 of 4 types". Empty when there is
    nothing to say."""
    notes: tuple[str, ...] = ()

    @property
    def label(self) -> str | None:
        return "; ".join(self.notes) or None


@dataclass(frozen=True)
class IncompleteIndex:
    """What stands in the place of an index that does not exist: ``budget`` of ``method`` could not be timed, for
    ``reason``. The index needs the time of every budget; without one it is not computed over the others, which would be
    the index of another ladder."""
    method: str
    budget: float
    reason: str = TOO_FEW_ANSWERED

    @property
    def label(self) -> str:
        return f"incomplete: budget {self.budget:g} {self.reason}"


def _area_rows(m: Measurements) -> dict[_Key, np.ndarray]:
    """The front areas at each budget of every problem that has an index; a problem whose front area is undefined at
    every budget has none. Raises where a problem has another number of areas than the method has budgets, an area is
    not finite, or only some of a problem's areas are undefined."""
    out: dict[_Key, np.ndarray] = {}
    for c, problems in m.areas.items():
        for k, areas in problems.items():
            listed = list(areas)
            if len(listed) != len(m.budgets):
                raise ValueError(f"problem {c!r}/{k!r}: {len(listed)} areas for {len(m.budgets)} budgets")
            if listed and all(x is None for x in listed):
                continue
            row = np.array([np.nan if x is None else float(x) for x in listed], dtype=np.float64)
            if not np.isfinite(row).all():
                raise ValueError(f"problem {c!r}/{k!r}: an area that is not a finite number; a problem's front area is "
                                 "undefined for every budget or for none")
            out[(c, k)] = row
    return out


class _TypeTime(NamedTuple):
    """One type's part in a budget's time: how many of its problems were timed; its answered problems, their log10
    seconds, v and lambda; and whether the whole type was timed."""
    timed: int
    keys: list[_Key]
    y: np.ndarray
    v: np.ndarray
    lam: np.ndarray
    full: bool


class _TimingPlan:
    """The problems that a method's budgets were timed on, by problem type, and each one's chance of being timed.
    ``among``: the problems of the average, those with an index; ``types``: each one's problem type; ``v``: its weight in
    the average. Only these problems enter a budget's time, so a budget timed on more than the average covers (one
    problem type's index, say) is read on the part the average covers."""

    def __init__(self, m: Measurements, among: set[_Key], types: Mapping[_Key, str], v: Mapping[_Key, float]) -> None:
        self.m, self.v = m, v
        if len(m.timing) != len(m.budgets):
            raise ValueError(f"{len(m.timing)} timings for {len(m.budgets)} budgets")
        present = [t for t in PROBLEM_TYPES if t in types.values()] + sorted(set(types.values()) - set(PROBLEM_TYPES))
        self.members = {t: [k for k in sorted(among, key=repr) if types[k] == t] for t in present}
        self.weight = {t: math.fsum(v[k] for k in keys) for t, keys in self.members.items()}
        self.orders: dict[str, tuple[list[_Key], list[float]]] = {}
        if m.order is None:
            return
        listed: dict[_Key, str] = {}
        for t, d in m.order["types"].items():
            keys = list(type_prefix(m.order, t, len(d["row"])))
            self.orders[t] = (keys, list(d["weight"]))
            listed.update(dict.fromkeys(keys, t))
        for t, keys in self.members.items():
            for k in keys:
                if k not in listed:
                    raise ValueError(f"problem {k[0]!r}/{k[1]!r} is in the average and not in the timing order")
                if listed[k] != t:
                    raise ValueError(f"problem {k[0]!r}/{k[1]!r} is {t} in the average and {listed[k]} in the timing "
                                     "order")

    def _sample(self, j: int, t: str) -> tuple[list[_Key], np.ndarray, bool]:
        """The problems of type ``t`` that budget ``j`` was timed on, each one's lambda, and whether they are the whole
        type."""
        sample = self.m.timing[j].sample
        if self.m.order is None:
            if sample is not None:
                raise ValueError("a budget timed on a sample needs the timing order the sample was read from")
            return self.members[t], np.ones(len(self.members[t])), True
        if sample is None:
            raise ValueError(f"budget {self.m.budgets[j]!r}: a budget timed on the timing order needs the ladder's record "
                             "of its sample")
        keys, weights = self.orders[t]
        size = int(sample.sizes[t])
        return keys[:size], inclusion(weights, size)[:size], size == len(keys)

    def at(self, j: int) -> dict[str, _TypeTime]:
        """Each type's part in the time of budget ``j``. Raises where a problem of the sample has no recorded fit (a
        missing fit is no failed fit) and where a problem outside the sample has one (the record is another run's)."""
        fits = self.m.timing[j].fits
        out = {}
        for t, members in self.members.items():
            keys, lam, full = self._sample(j, t)
            inside = set(members)
            rows = [(k, lam_k) for k, lam_k in zip(keys, lam) if k in inside]
            missing = [k for k, _ in rows if k not in fits]
            if missing:
                raise ValueError(f"budget {self.m.budgets[j]!r}: {len(missing)} timed problem(s) without a recorded fit, "
                                 f"first {missing[0]}")
            beyond = inside.intersection(fits).difference(k for k, _ in rows)
            if beyond:
                raise ValueError(f"budget {self.m.budgets[j]!r}: {len(beyond)} fit(s) of problems outside its recorded "
                                 f"sample, one of them {min(beyond, key=repr)}")
            answered = [(k, lam_k, float(fits[k])) for k, lam_k in rows if fits[k] is not None]     # type: ignore[arg-type]
            seconds = np.array([s for *_, s in answered], dtype=np.float64)
            if not (np.isfinite(seconds).all() and (seconds > 0).all()):
                raise ValueError("calibrated times are positive finite seconds, None for a failed fit")
            out[t] = _TypeTime(len(rows), [k for k, *_ in answered], np.log10(seconds),
                               np.array([self.v[k] for k, *_ in answered]),
                               np.array([lam_k for _, lam_k, _ in answered]), full)
        return out

    def time(self, j: int, parts: Mapping[str, _TypeTime]) -> BudgetTime:
        """Budget ``j``'s time from its types' parts: each type with :data:`MIN_ANSWERED` answered fits has the mean
        log10 seconds of its answered fits, weighted by v / lambda, and the budget has the mean of these types' at the
        types' weights."""
        means = {t: float(np.sum(p.v / p.lam * p.y) / np.sum(p.v / p.lam)) for t, p in parts.items()
                 if p.y.size >= MIN_ANSWERED}
        total = math.fsum(self.weight[t] for t in means)
        tau = math.fsum(self.weight[t] * mu for t, mu in means.items()) / total if means else None
        sizes = {t: p.timed for t, p in parts.items()}
        sample = self.m.timing[j].sample
        return BudgetTime(sample.prefix if sample is not None else sum(sizes.values()), sizes,
                          {t: int(p.y.size) for t, p in parts.items()}, tau, means)


def _problem_types(among: set[_Key], types: Labels | None) -> dict[_Key, str]:
    """Each problem's type, :data:`srbf.aggregate.UNTYPED` for one without."""
    return {(c, k): ((types.get(c, {}).get(k) if types is not None else None) or UNTYPED) for c, k in among}


def budget_times(m: Measurements, *, benchmarks: Mapping[str, str] | None, subsets: Labels | None,
                 types: Labels | None, q: float = Q_DESIGN, split: str = SPLIT_DEFAULT, partial: bool = False
                 ) -> list[BudgetTime]:
    """Each budget's time, in the order of ``m.budgets`` (:class:`srbf.timing_order.BudgetTime`: ``seconds``, and the
    ``label`` that goes with it).

    A budget is timed on a sample of the problems, the front of the timing order, and its sample is read off the
    ladder's record, never decided again here. Within a problem type the time is the weighted geometric mean of the
    calibrated times of the answered fits, each weighing v / lambda: v is the problem's weight in the average
    (:func:`srbf.aggregate.problem_weights`) and lambda its chance of being in a sample of that size
    (:func:`srbf.timing_order.inclusion`), so every sample estimates the time over the whole type. The budget's time is
    the geometric mean of the types' times at the types' weights, over the types with at least
    :data:`srbf.timing_order.MIN_ANSWERED` answered fits; with none it has no time (``seconds`` None).

    A failed fit does not enter the time, and neither does a problem whose index is undefined. Typed problems lacking a
    type are refused as :func:`average_over_problems` refuses them, unless ``partial``."""
    order = _order(m.areas)
    design = _design(order, benchmarks, subsets, types, q, split)
    _check_design_types(design, partial)
    among = set(_area_rows(m))
    if not among:
        return []
    plan = _TimingPlan(m, among, _problem_types(among, types), _weights(order, among, design))
    return [plan.time(j, plan.at(j)) for j in range(len(m.budgets))]


def _notes(m: Measurements, times: Sequence[BudgetTime], named: bool) -> tuple[str, ...]:
    who = f"{m.method or 'unnamed method'}, " if named else ""
    return tuple(f"{who}budget {b:g}: {t.label}" for b, t in zip(m.budgets, times) if t.label is not None)


def _linearised(m: Measurements, rows: Mapping[_Key, np.ndarray], v: Mapping[_Key, float], types: Mapping[_Key, str],
                t_min: float, t_max: float) -> tuple[dict[_Key, float], list[BudgetTime]] | IncompleteIndex:
    """Each problem's pseudo-value and the budgets' times, over the problems of ``v`` (each one's weight in the average).
    A problem's pseudo-value is its index at the estimated budget times plus its share of these times' error,

        z_p = I_p + sum_b G_b (W_t / W_b) a_bt (log10 t_pb - mu_bt) / (lambda_p D_bt),

    over the budgets b that p was timed on and answered. G_b = sum_p v_p dI_p / dtau_b; W_t is the weight of p's type and
    W_b that of the types that make the budget's time; mu_bt is the type's mean log10 time and D_bt = sum v / lambda
    over its k answered fits. a_bt = sqrt(k (N_t - 1) / ((k - 1) N_t)), N_t the type's problems, gives the type's share of
    the variance the degree of freedom that its own mean uses; it is 1 where the whole type was timed. The residuals
    are centred with the weights that make the time, so weighted by v the corrections sum to 0 at every budget, and the
    average of z is the average of the indices.

    An index is linear in the problem's areas, so the index and its derivatives are read off unit areas once."""
    keys = sorted(v, key=repr)
    plan = _TimingPlan(m, set(keys), types, v)
    parts = [plan.at(j) for j in range(len(m.budgets))]
    times = [plan.time(j, p) for j, p in enumerate(parts)]
    for b, t in zip(m.budgets, times):
        if t.log10_time is None:
            return IncompleteIndex(m.method, float(b))
    seconds = [t.seconds for t in times]
    unit = np.eye(len(m.budgets))
    value = np.array([time_index(m.budgets, seconds, e, t_min=t_min, t_max=t_max) for e in unit], dtype=np.float64)
    slope = np.array([time_index_gradient(m.budgets, seconds, e, t_min=t_min, t_max=t_max) for e in unit],
                     dtype=np.float64)
    areas = np.array([rows[k] for k in keys])
    z = dict(zip(keys, (areas @ value).tolist()))
    big_g = np.array([v[k] for k in keys]) @ areas @ slope
    for g, time, by_type in zip(big_g, times, parts):
        if g == 0.0:
            continue
        w_b = math.fsum(plan.weight[t] for t in time.counted)
        for t in time.counted:
            p, k, n = by_type[t], by_type[t].y.size, len(plan.members[t])
            a = 1.0 if p.full else math.sqrt(k * (n - 1) / ((k - 1) * n))
            share = g * plan.weight[t] / w_b * a * (p.y - time.type_log10_time[t]) / (p.lam * np.sum(p.v / p.lam))
            for key, x in zip(p.keys, share.tolist()):
                z[key] += x
    return z, times


def _as_index(result: Average | None, notes: tuple[str, ...]) -> Index | None:
    if result is None:
        return None
    return Index(**{f.name: getattr(result, f.name) for f in dataclasses.fields(Average)}, notes=notes)


def index_over_problems(m: Measurements, *, benchmarks: Mapping[str, str] | None, subsets: Labels | None,
                        types: Labels | None, q: float = Q_DESIGN, split: str = SPLIT_DEFAULT, t_min: float = T_MIN,
                        t_max: float = T_MAX, partial: bool = False) -> Index | IncompleteIndex | None:
    """A method's index: its time indices (:func:`time_index`) at its budgets' times (:func:`budget_times`) averaged over
    the suite's problems as :func:`average_over_problems` averages (metadata keyed by problem as in
    :func:`difference_over_problems`), with a 95 % interval that counts both samples behind the value: the problems,
    and the part of them that each budget was timed on.

    The interval is by linearisation. The index of every problem moves with the budget times; to first order the average
    moves by sum_b G_b (tau_b - its expectation), G_b the average's derivative with respect to budget b's log10 time
    (:func:`time_index_gradient`), and tau_b is itself a weighted mean over the timed problems. Each problem's index is
    replaced by a pseudo-value that adds its share of that error (:func:`_linearised`), and the pseudo-values are
    averaged by the same average, with the same strata and degrees of freedom. A problem's area and its time enter one
    pseudo-value, so their covariance counts. The order samples within the problem types, so a timed problem's share is
    its deviation from its type's mean time. The corrections sum to 0, so the value is the average of the indices. The
    budgets that count (:func:`kept_budgets`) are held fixed: budgets whose times nearly tie can swap order between
    samples, which the interval does not see.

    A problem whose index is undefined (its front area is, the same for every method) is left out of the mean and
    counts in its benchmark's weight; its times do not enter the budget times either. A budget whose time does not rest
    on every type puts a note on the index (:attr:`Index.label`). A budget without a time makes the result an
    :class:`IncompleteIndex`, which holds no number. Typed problems lacking a type are refused as
    :func:`average_over_problems` refuses them, unless ``partial``. None when no problem has an index."""
    order = _order(m.areas)
    rows = _area_rows(m)
    if not rows:
        return None
    design = _design(order, benchmarks, subsets, types, q, split)
    _check_design_types(design, partial)
    v = _weights(order, set(rows), design)
    found = _linearised(m, rows, v, _problem_types(set(v), types), t_min, t_max)
    if isinstance(found, IncompleteIndex):
        return found
    z, times = found
    return _as_index(average_over_problems(_rows(order, z), **design, partial=partial), _notes(m, times, named=False))


def index_difference(a: Measurements, b: Measurements, *, benchmarks: Mapping[str, str] | None,
                     subsets: Labels | None, types: Labels | None, q: float = Q_DESIGN, split: str = SPLIT_DEFAULT,
                     t_min: float = T_MIN, t_max: float = T_MAX, partial: bool = False
                     ) -> Index | IncompleteIndex | None:
    """The paired difference of two methods' indices, a - b, averaged over problems with its 95 % interval: on each
    problem both have an index on, the difference of their pseudo-values (:func:`index_over_problems`), each method's
    from its own budget times, averaged as :func:`difference_over_problems` averages. The two methods are timed on one
    order, so a problem's times enter both pseudo-values and their covariance counts. A problem only one has an index on
    counts in its benchmark's weight only. The notes name the method. The :class:`IncompleteIndex` of either method
    where one has a budget without a time. None when no problem pairs up."""
    order = _order(a.areas, b.areas)
    rows_a, rows_b = _area_rows(a), _area_rows(b)
    paired = set(rows_a) & set(rows_b)
    if not paired:
        return None
    design = _design(order, benchmarks, subsets, types, q, split)
    _check_design_types(design, partial)
    v = _weights(order, paired, design)
    kinds = _problem_types(set(v), types)
    found_a = _linearised(a, rows_a, v, kinds, t_min, t_max)
    if isinstance(found_a, IncompleteIndex):
        return found_a
    found_b = _linearised(b, rows_b, v, kinds, t_min, t_max)
    if isinstance(found_b, IncompleteIndex):
        return found_b
    (za, times_a), (zb, times_b) = found_a, found_b
    result = average_over_problems(_rows(order, {key: za[key] - zb[key] for key in v}), **design, partial=partial)
    return _as_index(result, _notes(a, times_a, named=True) + _notes(b, times_b, named=True))


__all__ = [
    "BITS_PER_TARGET", "EPS", "FRONT_AREA_SPLITS", "T_MAX", "T_MIN", "average_over_problems", "best_known_front",
    "best_known_index", "box_edges", "budget_time", "budget_times", "difference_over_problems", "dominated_area",
    "front_area", "front_area_split", "front_coordinates", "IncompleteIndex", "Index", "index_difference",
    "index_over_problems", "kept_budgets", "Labels", "lower_edge_bits", "mean_prefix", "Measurements",
    "problem_front_area", "Run", "time_index", "time_index_gradient", "Timed", "upper_edge_bits",
]
