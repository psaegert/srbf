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
  areas of a method's budgets on one problem and the budgets' times (:func:`budget_time`). Only budgets that
  every larger budget of the method outlasts count (:func:`kept_budgets`).
* :func:`best_known_front`: a pseudo method built from the methods' own runs on a problem, the true-formula oracle's
  among them where the problem has one. It has a measurement at every time at which a method has one, and its
  candidates at time t are the union of the candidates of every method's last measurement at or before t;
  :func:`best_known_index` is its time index, computed as a method's. It is a relative reference: the best the methods
  have found together, not the best the problem allows.
* :func:`average_over_problems`: the problems' values (one run per problem) averaged over problem sets by the
  design-based average of :mod:`srbf.aggregate`; :func:`difference_over_problems` the paired difference of two
  methods' values (or of a method and the best known front) averaged the same way.

The method's index is the average of its time indices; the front area of a budget, averaged the same way, is plotted
at the budget's time. docs/headline.md has the definitions, the reasons and the sources.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from srbf.aggregate import Average, average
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
def budget_time(times: Any) -> float:
    """A budget's time: the geometric mean of its calibrated per-problem times in seconds (failures included).
    Raises ValueError for no times, or a time that is not a positive finite number."""
    t = np.asarray(times, dtype=np.float64).ravel()
    if t.size == 0:
        raise ValueError("a budget's time needs at least one per-problem time")
    if not (np.isfinite(t).all() and (t > 0).all()):
        raise ValueError("per-problem times are positive finite seconds")
    return float(np.exp(np.mean(np.log(t))))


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


def time_index(budgets: Any, times: Any, areas: Any, *, t_min: float = T_MIN, t_max: float = T_MAX) -> float | None:
    """The time index of a method on one problem, in [0, 1] for areas in [0, 1]; None where the problem's front area
    is undefined (every area None, :func:`problem_front_area`).

    ``budgets``, ``times`` and ``areas`` give, per budget, the budget's value, its time in seconds (:func:`budget_time`)
    and the run's front area. The budgets that count (:func:`kept_budgets`), ordered by time tau = log10 t, define the
    front area over time q(tau): 0 before the first budget's time, linear in tau between budgets, and held at the last
    budget's area after it (the largest budget can always be run again). The index is the mean of q over
    [log10 t_min, log10 t_max]; budgets outside that range are cut at its edges. The integral of the piecewise-linear q
    is summed in closed form, trapezoid by trapezoid."""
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
    keep = kept_budgets(b, t)
    tau, a = np.log10(t[keep]), a[keep]
    order = np.argsort(tau)
    tau, a = tau[order], a[order]
    lo, hi = math.log10(t_min), math.log10(t_max)
    if tau.size == 0 or tau[0] >= hi:
        return 0.0
    start = max(lo, float(tau[0]))
    knots = np.concatenate(([start], tau[(tau > start) & (tau < hi)], [hi]))
    values = np.interp(knots, tau, a)     # interpolates between budgets, holds A_K after the last one
    integral = math.fsum((np.diff(knots) * (values[:-1] + values[1:]) / 2.0).tolist())
    return integral / (hi - lo)


# ---- the best known front ----------------------------------------------------------------------------------------
class Run(NamedTuple):
    """One measurement of a method on one problem: its ``budget``, the budget's ``time`` in seconds
    (:func:`budget_time`), and its candidates' prices in ``bits`` with their FVUs on the validation points (``fvu_val``)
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
def average_over_problems(problems: Mapping[str, Sequence[float | Sequence[float] | None]]) -> Average | None:
    """The average over problem sets of a per-problem value (a time index, or the front area at one budget):
    ``problems[set]`` lists the value of each problem of the set, the value of its run. The sets are combined by the
    design-based average of :func:`srbf.aggregate.average` (kind ``"mean"``), with its 95 % interval over these
    problem sets. A problem given as a sequence of several runs' values counts with their mean; a problem whose value
    is undefined (None) is left out of the mean, as every problem without a value is, while its benchmark's weight
    counts all its problems (:func:`srbf.aggregate.average`). None when no set has a value."""
    runs = {name: [np.ravel(np.asarray(x, dtype=np.float64)).tolist() for x in values] for name, values in problems.items()}
    return average(runs, "mean")


def _defined(x: float | None) -> bool:
    return x is not None and math.isfinite(float(x))


def difference_over_problems(a: Mapping[str, Mapping[Any, float | None]],
                             b: Mapping[str, Mapping[Any, float | None]]) -> Average | None:
    """The paired difference a - b averaged over problem sets, with its 95 % interval: ``a[set][problem]`` and
    ``b[set][problem]`` are two values on the same problems (two methods' time indices or front areas at a time, or the
    best known front's and a method's), paired by the problem's key. Each problem both have a value on gives one
    difference, and the differences are averaged as :func:`average_over_problems` averages values; a problem only one
    side has, or that either leaves undefined (None), is left out of the mean and counts in its set's weight. A method's
    gap to the best known front is ``difference_over_problems(best_known, method)``. None when no problem pairs up."""
    rows: dict[str, list[float | None]] = {}
    paired = 0
    for name in list(a) + [s for s in b if s not in a]:
        pa, pb = a.get(name, {}), b.get(name, {})
        values: list[float | None] = []
        for key in list(pa) + [k for k in pb if k not in pa]:
            va, vb = pa.get(key), pb.get(key)
            if _defined(va) and _defined(vb):
                values.append(float(va) - float(vb))      # type: ignore[arg-type]
                paired += 1
            else:
                values.append(None)
        rows[name] = values
    return average_over_problems(rows) if paired else None


__all__ = [
    "BITS_PER_TARGET", "EPS", "T_MAX", "T_MIN", "Run", "average_over_problems", "best_known_front", "best_known_index",
    "box_edges", "budget_time", "difference_over_problems", "dominated_area", "FRONT_AREA_SPLITS", "front_area",
    "front_area_split", "front_coordinates", "kept_budgets", "lower_edge_bits", "mean_prefix", "problem_front_area",
    "time_index", "upper_edge_bits",
]
