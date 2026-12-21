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
  timing subset, each timing problem weighing its benchmark's weight in the suite, failed fits left out). Only budgets
  that every larger budget of the method outlasts count (:func:`kept_budgets`).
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
  :func:`time_index_gradient`); :func:`index_difference` the paired difference of two methods' indices.

The method's index is the average of its time indices; the front area of a budget, averaged the same way, is plotted
at the budget's time. docs/headline.md has the definitions, the reasons and the sources.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from srbf.aggregate import (Q_DESIGN, SPLIT_DEFAULT, UNTYPED, Average, average, check_types, problem_weights,
                            type_counts)
from srbf.metrics.numeric import LOG10_FVU_FLOOR, target_has_no_variance
from srbf.pricing import price_bits

#: The float64 machine epsilon, 2^-52: the floor of an FVU, and the FVU at which the box's right edge is priced.
EPS = float(np.finfo(np.float64).eps)
#: Bits per support target at FVU = eps: (1/2) log2(1/eps) = 26, the Gaussian rate at a mean squared error of eps
#: times the targets' variance.
BITS_PER_TARGET = 0.5 * math.log2(1.0 / EPS)
#: The time range of the index in reference-machine seconds, a protocol constant: 1 ms to 1000 s.
T_MIN = 1e-3
T_MAX = 1e3
#: The points a front area is measured on (:func:`front_area_split`): the validation points, or the fitting points of a
#: problem without validation points.
FRONT_AREA_SPLITS = ("val", "fit")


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
    / sum w). The headline weighs each problem of the timing subset by its design weight (:func:`budget_times`). A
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
class Measurements(NamedTuple):
    """A method's measurements on a suite of problems, for :func:`index_over_problems`. ``budgets``: the method's
    budgets. ``areas[catalog][problem]``: the problem's front area at each budget, in the order of ``budgets``
    (every one None where the front area is undefined, :func:`problem_front_area`); every problem of the suite has an
    entry. ``times[catalog][problem]``: on a problem of the timing subset, its calibrated time in seconds at each budget,
    None where the fit failed (returned no prediction). ``method``: the method's name, for messages."""
    budgets: Sequence[float]
    areas: Mapping[str, Mapping[Any, Sequence[float | None]]]
    times: Mapping[str, Mapping[Any, Sequence[float | None]]]
    method: str = ""


def _has_index(areas: Sequence[float | None]) -> bool:
    listed = list(areas)
    return not (listed and all(x is None for x in listed))


def _indexed(m: Measurements) -> set[_Key]:
    return {(c, k) for c, problems in m.areas.items() for k, areas in problems.items() if _has_index(areas)}


def _timing(m: Measurements, order: Mapping[str, Sequence[Any]], among: set[_Key], design: Mapping[str, Any]
            ) -> tuple[np.ndarray, list[dict[_Key, float]], dict[_Key, np.ndarray]]:
    """Each budget's log10 time over the timing problems of ``among`` with a time at it, each weighing its design
    weight among them (:func:`_weights`: its benchmark's weight in the suite ``order``, shared by the benchmark's timing
    problems; a benchmark without one is left out and the others renormalised within its type, a type without one left
    out and the types renormalised). Returns (tau per budget, the weights per budget, log10 t per timing problem with
    NaN for a failed fit)."""
    n = len(m.budgets)
    seconds: dict[_Key, np.ndarray] = {}
    logt: dict[_Key, np.ndarray] = {}
    for c, problems in m.times.items():
        for k, row in problems.items():
            if k not in m.areas.get(c, {}):
                raise ValueError(f"timing problem {c!r}/{k!r} has no front areas")
            t = np.array([np.nan if x is None else float(x) for x in row], dtype=np.float64)
            if t.size != n:
                raise ValueError(f"timing problem {c!r}/{k!r}: {t.size} times for {n} budgets")
            ok = ~np.isnan(t)
            if not (np.isfinite(t[ok]).all() and (t[ok] > 0).all()):
                raise ValueError("calibrated times are positive finite seconds, None for a failed fit")
            if (c, k) in among:
                seconds[(c, k)] = t
                logt[(c, k)] = np.log10(t)
    tau = np.empty(n, dtype=np.float64)
    weights: list[dict[_Key, float]] = []
    for j in range(n):
        timed = {key for key, lt in logt.items() if not math.isnan(lt[j])}
        if not timed:
            who = f"method {m.method!r}" if m.method else "an unnamed method (Measurements.method names it)"
            raise ValueError(f"{who}: budget {m.budgets[j]!r} has no time: none of its timing problems with an index "
                             f"has a successful fit, and srbf has no rule for such a budget yet, so the method's index "
                             f"is not computed (docs/headline.md, A budget's time)")
        v = _weights(order, timed, design)
        keys = sorted(v, key=repr)
        tau[j] = _log_budget_time([seconds[key][j] for key in keys], [v[key] for key in keys])
        weights.append(v)
    return tau, weights, logt


def budget_times(m: Measurements, *, benchmarks: Mapping[str, str] | None, subsets: Labels | None,
                 types: Labels | None, q: float = Q_DESIGN, split: str = SPLIT_DEFAULT, partial: bool = False
                 ) -> np.ndarray:
    """Each budget's time in seconds, in the order of ``m.budgets``: the geometric mean of the calibrated times of the
    timing problems (:func:`budget_time`), each weighing its benchmark's weight in the whole suite (``m.areas``, placed by
    the metadata as in :func:`difference_over_problems`) shared equally by the benchmark's timing problems. A benchmark
    with no timing problem is left out and the benchmarks of its type share the type's weight; a type with none is left
    out and the types present share the whole. A failed fit does not enter the time, and neither does a problem whose
    index is undefined (:func:`index_over_problems`). Raises ValueError for a budget without any time, naming the
    budget and ``m.method``; typed problems lacking a type are refused as :func:`average_over_problems` refuses them,
    unless ``partial``."""
    order = _order(m.areas)
    design = _design(order, benchmarks, subsets, types, q, split)
    _check_design_types(design, partial)
    tau, _, _ = _timing(m, order, _indexed(m), design)
    return 10.0 ** tau


def _cell_of(order: Mapping[str, Sequence[Any]], design: Mapping[str, Any]) -> dict[_Key, tuple[Any, str]]:
    """Each problem's timing cell: (its unit, the benchmark and problem type the average weighs it in; its catalog). The
    timing subset is drawn per catalog, so a catalog's part of a unit is a cell."""
    bench = design["benchmarks"] or {}
    types = design["types"]
    out: dict[_Key, tuple[Any, str]] = {}
    for c, keys in order.items():
        kinds = types.get(c) if types is not None else None
        for i, k in enumerate(keys):
            out[(c, k)] = ((bench.get(c, c), (kinds[i] if kinds is not None else None) or UNTYPED), c)
    return out


def _time_cells(members: Mapping[str, Sequence[_Key]]) -> list[list[_Key]]:
    """A unit's timing cells at one budget from its timed problems by catalog (``members``), as
    :func:`srbf.aggregate.strata` forms strata: each catalog with two or more, and the catalogs with one together as one
    more cell, which joins the unit's largest other cell when it is a single problem. A cell of one problem is left
    only where the unit has a single timed problem."""
    cells = [list(v) for v in members.values() if len(v) >= 2]
    singles = [k for v in members.values() if len(v) == 1 for k in v]
    if singles:
        if len(singles) >= 2 or not cells:
            cells.append(singles)
        else:
            max(cells, key=len).extend(singles)
    return cells


def _linearised(m: Measurements, order: Mapping[str, Sequence[Any]], among: set[_Key], w: Mapping[_Key, float],
                design: Mapping[str, Any], t_min: float, t_max: float) -> tuple[dict[_Key, float], bool]:
    """Each problem of ``among``'s pseudo-value, its index at the estimated budget times plus its share of the budget
    times' error, z_p = I_p + (v_p / w_p) sum_b G_b a_pb (log10 t_pb - c_pb), with G_b = sum_p w_p dI_p / dtau_b and c_pb
    the v-weighted mean log10 time of the timed problems in p's timing cell at budget b (:func:`_time_cells`). The
    timing subset is drawn per cell, so only the spread within the cells is sampling error; centred on tau_b, the
    differences between the cells' mean times would count as error too. Centred on its own mean, a cell of m timed
    problems keeps m - 1 degrees of freedom, which the average's strata of n problems do not see: a_pb =
    sqrt(m (n - 1) / ((m - 1) n)), n the cell's problems with an index, makes the cell's share of the variance the delta
    method's, s^2 / m, exactly where the cell is a stratum, and is 1 where every problem of the cell is timed. a and v
    are constant within a cell, so weighted by ``w`` the corrections sum to 0 at every budget, and the average of z is
    the average of the indices. Also returns whether the budget times' error is unknown: a cell whose one timed problem
    stands for others (n > 1) at a budget that moves the index (G_b != 0) has no spread of its own, and its error is
    unknown rather than 0. A cell of one problem, timed, is measured in full: no sampling error, its z is its index."""
    tau, v, logt = _timing(m, order, among, design)
    t = 10.0 ** tau
    index: dict[_Key, float] = {}
    grads: dict[_Key, np.ndarray] = {}
    for key in among:
        areas = m.areas[key[0]][key[1]]
        value = time_index(m.budgets, t, areas, t_min=t_min, t_max=t_max)
        grad = time_index_gradient(m.budgets, t, areas, t_min=t_min, t_max=t_max)
        assert value is not None and grad is not None
        index[key], grads[key] = value, grad
    keys = sorted(among, key=repr)
    big_g = [math.fsum(w[key] * float(grads[key][j]) for key in keys) for j in range(len(m.budgets))]
    cell_of = _cell_of(order, design)
    population: dict[tuple[Any, str], int] = {}
    for key in keys:
        population[cell_of[key]] = population.get(cell_of[key], 0) + 1
    centre: list[dict[_Key, float]] = []
    scale: list[dict[_Key, float]] = []
    unknown = False
    for j in range(len(m.budgets)):
        by_unit: dict[Any, dict[str, list[_Key]]] = {}
        for key in sorted(v[j], key=repr):
            unit, catalog = cell_of[key]
            by_unit.setdefault(unit, {}).setdefault(catalog, []).append(key)
        at: dict[_Key, float] = {}
        by: dict[_Key, float] = {}
        for unit, members in by_unit.items():
            for cell in _time_cells(members):
                m_c = len(cell)
                n_c = sum(population[(unit, catalog)] for catalog in {cell_of[k][1] for k in cell})
                unknown = unknown or (m_c == 1 and n_c > 1 and big_g[j] != 0.0)
                mean = math.fsum(v[j][k] * float(logt[k][j]) for k in cell) / math.fsum(v[j][k] for k in cell)
                a = math.sqrt(m_c * (n_c - 1) / ((m_c - 1) * n_c)) if m_c > 1 else 1.0
                at.update((k, mean) for k in cell)
                by.update((k, a) for k in cell)
        centre.append(at)
        scale.append(by)
    z: dict[_Key, float] = {}
    for key in keys:
        z[key] = index[key] + math.fsum(big_g[j] * v[j][key] / w[key] * scale[j][key]
                                        * (float(logt[key][j]) - centre[j][key])
                                        for j in range(len(m.budgets)) if key in v[j] and big_g[j] != 0.0)
    return z, unknown


def _unbounded(result: Average | None) -> Average | None:
    """``result`` with the interval of an unknown variance, (-inf, inf), as :mod:`srbf.aggregate` gives one."""
    return None if result is None else dataclasses.replace(result, lo=-math.inf, hi=math.inf)


def index_over_problems(m: Measurements, *, benchmarks: Mapping[str, str] | None, subsets: Labels | None,
                        types: Labels | None, q: float = Q_DESIGN, split: str = SPLIT_DEFAULT, t_min: float = T_MIN,
                        t_max: float = T_MAX, partial: bool = False) -> Average | None:
    """A method's index: its time indices (:func:`time_index`) at its budgets' times (:func:`budget_times`) averaged over
    the suite's problems as :func:`average_over_problems` averages (metadata keyed by problem as in
    :func:`difference_over_problems`), with a 95 % interval that counts both samples behind the value: the problems,
    and the timing subset the budgets' times are measured on.

    The interval is by linearisation (two-phase sampling: the times are measured on a subsample of the problems). The
    index of every problem moves with the budget times; to first order the average moves by sum_b G_b (tau_b - its
    expectation), G_b the average's derivative with respect to budget b's log10 time (:func:`time_index_gradient`), and
    tau_b is itself a weighted mean over the timing problems. Each problem's index is replaced by a pseudo-value that
    adds its share of that error (:func:`_linearised`), and the pseudo-values are averaged by the same average, with
    the same strata and degrees of freedom. A timing problem's share is its time's deviation from the mean time of its
    timing cell (its catalog's timing problems within its unit, the cells of one problem pooled as the average pools
    strata of one problem), because the timing subset is drawn catalog by catalog: the differences between the
    catalogs' mean times are not sampled and are no error. Where a cell's single timed problem stands for others at a
    budget that moves the index, the times' spread within it is unknown, and so is the interval: (-inf, inf), as
    srbf.aggregate gives for an unknown variance. A cell of one problem, timed, is measured in full and adds no error. The corrections sum to 0, so the value is the average of the indices. The budgets
    that count (:func:`kept_budgets`) are held fixed: budgets whose times nearly tie can swap order between samples,
    which the interval does not see.

    A problem whose index is undefined (its front area is, the same for every method) is left out of the mean and
    counts in its benchmark's weight; its times do not enter the budget times either, so the timing problems are the
    timing subset's problems with an index. A budget without any successful timed fit raises ValueError naming the
    budget and ``m.method``: srbf has no rule for it yet. Typed problems lacking a type are refused as
    :func:`average_over_problems` refuses them, unless ``partial``. None when no problem has an index."""
    order = _order(m.areas)
    among = _indexed(m)
    if not among:
        return None
    design = _design(order, benchmarks, subsets, types, q, split)
    _check_design_types(design, partial)
    z, unknown = _linearised(m, order, among, _weights(order, among, design), design, t_min, t_max)
    result = average_over_problems(_rows(order, z), **design, partial=partial)
    return _unbounded(result) if unknown else result


def index_difference(a: Measurements, b: Measurements, *, benchmarks: Mapping[str, str] | None,
                     subsets: Labels | None, types: Labels | None, q: float = Q_DESIGN, split: str = SPLIT_DEFAULT,
                     t_min: float = T_MIN, t_max: float = T_MAX, partial: bool = False) -> Average | None:
    """The paired difference of two methods' indices, a - b, averaged over problems with its 95 % interval: on each
    problem both have an index on, the difference of their pseudo-values (:func:`index_over_problems`), each method's
    from its own budget times and its own timing problems, averaged as :func:`difference_over_problems` averages. Both
    methods' budget times are taken over the timing problems both have an index on, so the two are compared on the same
    problems throughout; a problem only one has an index on counts in its benchmark's weight only. The interval is
    (-inf, inf) where either method's budget times' error is unknown (:func:`index_over_problems`). None when no problem
    pairs up."""
    order = _order(a.areas, b.areas)
    paired = _indexed(a) & _indexed(b)
    if not paired:
        return None
    design = _design(order, benchmarks, subsets, types, q, split)
    _check_design_types(design, partial)
    w = _weights(order, paired, design)
    za, unknown_a = _linearised(a, order, paired, w, design, t_min, t_max)
    zb, unknown_b = _linearised(b, order, paired, w, design, t_min, t_max)
    result = average_over_problems(_rows(order, {key: za[key] - zb[key] for key in paired}), **design, partial=partial)
    return _unbounded(result) if unknown_a or unknown_b else result


__all__ = [
    "BITS_PER_TARGET", "EPS", "FRONT_AREA_SPLITS", "T_MAX", "T_MIN", "average_over_problems", "best_known_front",
    "best_known_index", "box_edges", "budget_time", "budget_times", "difference_over_problems", "dominated_area",
    "front_area", "front_area_split", "front_coordinates", "index_difference", "index_over_problems", "kept_budgets",
    "Labels", "lower_edge_bits", "mean_prefix", "Measurements", "problem_front_area", "Run", "time_index",
    "time_index_gradient", "upper_edge_bits",
]
