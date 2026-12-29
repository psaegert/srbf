"""The timing order: which problems of the suite a budget is timed on (docs/headline.md, A budget's time).

srbf times a method's budgets on part of the suite. The part is a prefix of one frozen order of the suite's problems,
drawn once per release before any fit runs:

* **Per problem type**, every problem i gets the key U_i / w_i, with U_i uniform on (0, 1] and w_i its weight in the
  srbf average (:func:`srbf.aggregate.problem_weights`), and the type's order sorts the keys in ascending order. This
  is sequential Poisson sampling (Ohlsson 1998): the type's first m problems are a sample of size m with inclusion
  probabilities lambda_i(m) = min(1, c_m w_i), capped iteratively so that they sum to m (:func:`inclusion`). The keys
  do not depend on m, so every prefix contains every smaller one.
* **The types are interleaved** in :data:`INTERLEAVE` order, one problem of each in turn; a type that runs out leaves
  its turns to the others (:func:`type_counts`). The first 40 positions hold 10 problems of each type, and so on along
  :data:`PREFIXES`, until the small types are exhausted and timed in full.
* **A problem without an index is not in the order.** Where the targets a front area is measured on have the same value
  on every point (:func:`srbf.headline.front_area_split`), no method has an index at any budget, and a time measured
  there would enter no average. The manifest names these rows per catalog.

:func:`build_order` draws the order from the problems and a recorded seed (the order's, not any model's) and returns
its manifest; :func:`check_order` is the gate that refuses a manifest that is not exactly that order; :func:`prefix`
and :func:`type_prefix` read problems off it.

:func:`next_step` is the rule that times a budget on the order. A budget starts on the first 40 problems and moves to
the next prefix while its measured time lies below the prefix's band (:data:`BAND_FLOORS`). In every prefix, a problem
type with fewer than :data:`MIN_ANSWERED` answered fits goes on along its own order, one problem at a time, until it has
them or reaches its part of the next prefix. The rule reads nothing but the fits of the problems run so far, so a
ladder that was interrupted takes the same decisions again from its result file. Where the rule ends, a budget may go on
to further problems named beforehand (``at_least``), and problems named beforehand may be left out of it (``left_out``).
It ends in a :class:`BudgetTime`.
"""
from __future__ import annotations

import functools
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from srbf.aggregate import PROBLEM_TYPES, problem_weights
from srbf.result_checks import RUN_AGAIN

FORMAT = "srbf timing order 1"
# the order the types take turns in (alphabetical, as the design note fixes it; srbf.aggregate.PROBLEM_TYPES is the
# same four types in another order)
INTERLEAVE: tuple[str, ...] = tuple(sorted(PROBLEM_TYPES))
PREFIXES: tuple[int, ...] = (40, 128, 1024, 8192)   # the prefixes before the whole suite
# the shortest time, in seconds, that keeps a budget on each prefix: a faster one moves on to the next (64 / 8^k)
BAND_FLOORS: tuple[float, ...] = (64.0, 8.0, 1.0, 0.125)
MIN_ANSWERED = 4        # answered fits a problem type needs in a budget's sample to count in the budget's time
TOO_FEW_ANSWERED = "could not be timed, too few answered fits"      # what stands beside a budget without a time
_TOL = 1e-12


@dataclass(frozen=True)
class TimingProblem:
    """A problem of the suite as the order records it: its catalog (the run config's experiment name, as the
    results key it), its row in the catalog, the benchmark and subset that place it in the srbf average, its problem
    type and its weight in the average (:func:`suite_problems`), 0 for a problem without an index."""
    catalog: str
    row: int
    benchmark: str
    subset: str
    type: str
    weight: float


def suite_problems(sizes: Mapping[str, int], *, benchmarks: Mapping[str, str],
                   subsets: Mapping[str, Sequence[str | None] | None],
                   types: Mapping[str, Sequence[str | None] | str | None],
                   without_index: Mapping[str, Collection[int]] | None = None) -> list[TimingProblem]:
    """Every problem of the suite with its weight in the srbf average: ``sizes`` {catalog: number of problems},
    ``benchmarks`` and ``subsets`` as :func:`srbf.suites.catalog_structure` returns them, ``types`` as
    :func:`srbf.suites.catalog_problem_types` does (a string for every row of a catalog alike), ``without_index`` the
    rows of each catalog whose index is undefined for every method (none of a catalog it does not name). The weights are
    :func:`srbf.aggregate.problem_weights` as the index takes them: a problem without an index has none (0) and counts
    in its benchmark's weight. They sum to 1 and each type present holds the same share. Refuses an untyped problem or a
    type outside :data:`INTERLEAVE`."""
    left_out = {c: {int(r) for r in rows} for c, rows in (without_index or {}).items()}
    for c, gone in left_out.items():
        beyond = sorted(r for r in gone if not 0 <= r < int(sizes.get(c, 0)))
        if beyond:
            raise ValueError(f"catalog {c!r}: rows {beyond[:3]} without an index are not among its {sizes.get(c, 0)} problems")
    rows: dict[str, list[str]] = {}
    for c, n in sizes.items():
        kinds = types.get(c)
        listed = [kinds] * int(n) if kinds is None or isinstance(kinds, str) else list(kinds)
        if len(listed) != int(n):
            raise ValueError(f"catalog {c!r}: {len(listed)} problem types for {n} problems")
        bad = sorted({str(k) for k in listed if k not in INTERLEAVE})
        if bad:
            raise ValueError(f"catalog {c!r}: problem types {bad} are not srbf's four ({', '.join(INTERLEAVE)}); "
                             "the timing order is drawn per type and needs every problem typed")
        rows[c] = [str(k) for k in listed]
        labels = subsets.get(c)
        if labels is not None and len(labels) != int(n):
            raise ValueError(f"catalog {c!r}: {len(labels)} subsets for {n} problems")
    w = problem_weights({c: [[None if i in left_out.get(c, ()) else 1.0] for i in range(int(n))]
                         for c, n in sizes.items()}, benchmarks=benchmarks,
                        subsets={c: v for c, v in subsets.items() if v is not None}, types=rows)
    out = []
    for c, n in sizes.items():
        labels = subsets.get(c)
        for i in range(int(n)):
            label = labels[i] if labels is not None else None
            out.append(TimingProblem(c, i, benchmarks.get(c, c), label or c, rows[c][i], float(w[c][i])))
    return out


def labels_of_rows(labels: Sequence[Any] | str | None, catalog_rows: Sequence[int] | None, size: int, *,
                   catalog: str, what: str = "labels") -> list[Any] | str | None:
    """The label of each of the ``size`` problems a run of ``catalog`` reads, from ``labels`` listed per catalog row
    (:func:`srbf.suites.catalog_problem_types`, :func:`srbf.suites.catalog_structure`). A run of frozen draws reads
    render row i, whose problem is catalog row ``catalog_rows[i]`` (its record's ``row``): a render may hold a sample of
    the catalog's rows, so render row i is not catalog row i. A run without draws (``catalog_rows`` None) reads
    catalog row i. A string or None stands for every row alike and is returned as it is."""
    if labels is None or isinstance(labels, str):
        return labels
    listed = list(labels)
    if catalog_rows is None:
        if len(listed) != int(size):
            raise ValueError(f"catalog {catalog!r}: {len(listed)} {what} for {size} problems")
        return listed
    rows = [int(r) for r in catalog_rows]
    if len(rows) != int(size):
        raise ValueError(f"catalog {catalog!r}: {len(rows)} catalog rows for {size} problems")
    beyond = [r for r in rows if not 0 <= r < len(listed)]
    if beyond:
        raise ValueError(f"catalog {catalog!r}: its draws read catalog rows {beyond[:3]} beyond its {len(listed)} {what}")
    return [listed[r] for r in rows]


def inclusion(weights: Sequence[float], m: int) -> np.ndarray:
    """lambda_i(m) = min(1, c w_i) for a sample of m of these problems, c set so that they sum to m (iterative
    capping: the problems whose c w_i reaches 1 are taken with certainty and c is set again over the rest). All 1 for
    m at or above the number of problems. The weights are positive."""
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or (w.size and not (np.isfinite(w).all() and (w > 0).all())):
        raise ValueError("inclusion: the weights are a vector of positive finite numbers")
    if m < 0:
        raise ValueError(f"inclusion: a sample of {m} problems")
    if m >= w.size:
        return np.ones(w.size)
    capped = np.zeros(w.size, dtype=bool)
    while True:
        c = (m - capped.sum()) / w[~capped].sum()
        new = ~capped & (c * w >= 1.0)
        if not new.any():
            break
        capped |= new
    return np.where(capped, 1.0, c * w)


def interleave(counts: Mapping[str, int], m: int | None = None) -> list[str]:
    """The type at each of the first ``m`` positions (all, by default) when the types of ``counts`` {type: number of
    problems} take turns in :data:`INTERLEAVE` order and a type that runs out leaves its turns to the others."""
    left = {t: int(counts.get(t, 0)) for t in INTERLEAVE}
    if set(counts) - set(INTERLEAVE):
        raise ValueError(f"interleave: unknown problem types {sorted(set(counts) - set(INTERLEAVE))}")
    total = sum(left.values())
    return list(_interleaved(tuple(left.values()), total if m is None else min(int(m), total)))


@functools.lru_cache(maxsize=64)
def _interleaved(counts: tuple[int, ...], m: int) -> tuple[str, ...]:
    """:func:`interleave` for the counts of the types of :data:`INTERLEAVE`, kept: the rule of a ladder asks for the
    prefixes of one order again and again."""
    left = dict(zip(INTERLEAVE, counts))
    out: list[str] = []
    while len(out) < m:
        for t in INTERLEAVE:
            if left[t] and len(out) < m:
                out.append(t)
                left[t] -= 1
    return tuple(out)


def type_counts(counts: Mapping[str, int], m: int) -> dict[str, int]:
    """How many problems of each type of ``counts`` the first ``m`` positions of the order hold (:func:`interleave`):
    m / 4 each while no type has run out, a type that ran out all of its problems."""
    seq = interleave(counts, m)
    return {t: seq.count(t) for t in INTERLEAVE if counts.get(t, 0)}


def _draws(problems: Sequence[TimingProblem], seed: int) -> dict[tuple[str, int], float]:
    """U per problem: numpy's default_rng(seed) over the problems sorted by (catalog, row), 1 - random() so in (0, 1]."""
    ids = sorted((p.catalog, p.row) for p in problems)
    u = 1.0 - np.random.default_rng(int(seed)).random(len(ids))
    return dict(zip(ids, u.tolist()))


def build_order(problems: Sequence[TimingProblem], seed: int, *, source: str = "") -> dict[str, Any]:
    """The timing order of ``problems`` (the whole suite, :func:`suite_problems`) for ``seed``, as its manifest: per
    type the problems in order with their catalog, row, benchmark, subset, weight, key and lambda at every prefix; the
    number of each type in every prefix; and the catalogs with their benchmark, their size and, in ``without_index``,
    their rows without an index (weight 0), which the order leaves out. ``source`` names what the problems were read
    from (a run config), for the record."""
    ids = [(p.catalog, p.row) for p in problems]
    if len(set(ids)) != len(ids):
        raise ValueError("build_order: a problem is listed twice")
    catalogs: dict[str, dict[str, Any]] = {}
    for p in problems:
        entry = catalogs.setdefault(p.catalog, {"benchmark": p.benchmark, "size": 0, "without_index": []})
        entry["size"] += 1
        if p.weight == 0:
            entry["without_index"].append(p.row)
    for entry in catalogs.values():
        entry["without_index"].sort()
    problems = [p for p in problems if p.weight != 0]
    u = _draws(problems, seed)
    by_type: dict[str, list[TimingProblem]] = {t: [] for t in INTERLEAVE}
    for p in problems:
        by_type[p.type].append(p)
    counts = {t: len(v) for t, v in by_type.items() if v}
    names = sorted(catalogs)
    index = {c: i for i, c in enumerate(names)}
    sizes = [*PREFIXES, len(problems)]
    per_prefix = {str(m): type_counts(counts, m) for m in sizes}
    types: dict[str, Any] = {}
    for t, members in by_type.items():
        if not members:
            continue
        keyed = sorted(members, key=lambda p: (u[(p.catalog, p.row)] / p.weight, p.catalog, p.row))
        w = [p.weight for p in keyed]
        types[t] = {"catalog": [index[p.catalog] for p in keyed], "row": [p.row for p in keyed],
                    "subset": [p.subset for p in keyed], "weight": w,
                    "key": [u[(p.catalog, p.row)] / p.weight for p in keyed],
                    "lambda": {str(m): inclusion(w, per_prefix[str(m)][t]).tolist() for m in PREFIXES}}
    return {"format": FORMAT, "seed": int(seed), "source": source,
            "keys": "U / w per problem type (sequential Poisson sampling, Ohlsson 1998); U = 1 - "
                    "numpy.random.default_rng(seed).random() over the order's problems sorted by (catalog, row)",
            "interleave": list(INTERLEAVE), "prefixes": sizes, "suite_size": len(problems),
            "per_prefix": per_prefix, "catalogs": {c: catalogs[c] for c in names}, "catalog_names": names,
            "types": types}


def problems_of(manifest: Mapping[str, Any]) -> list[TimingProblem]:
    """The problems a manifest lists, each once, with the weights it records."""
    names = manifest["catalog_names"]
    out = []
    for t, d in manifest["types"].items():
        for ci, row, sub, w in zip(d["catalog"], d["row"], d["subset"], d["weight"]):
            c = names[ci]
            out.append(TimingProblem(c, int(row), manifest["catalogs"][c]["benchmark"], sub, t, float(w)))
    return out


def type_prefix(manifest: Mapping[str, Any], problem_type: str, m: int) -> list[tuple[str, int]]:
    """The first ``m`` problems of one type's order, as (catalog, row): how a short type extends along its own order."""
    d = manifest["types"][problem_type]
    names = manifest["catalog_names"]
    return [(names[c], int(r)) for c, r in list(zip(d["catalog"], d["row"]))[:int(m)]]


def prefix(manifest: Mapping[str, Any], m: int) -> list[tuple[str, int]]:
    """The first ``m`` positions of the order, as (catalog, row): the problems a budget on that prefix is timed on."""
    counts = {t: len(d["row"]) for t, d in manifest["types"].items()}
    seen = {t: 0 for t in counts}
    out = []
    names = manifest["catalog_names"]
    for t in interleave(counts, m):
        d = manifest["types"][t]
        j = seen[t]
        out.append((names[d["catalog"][j]], int(d["row"][j])))
        seen[t] += 1
    return out


Segment = int | tuple[str, int]
"""A part of the order that a budget runs: an int n, the order's first n problems; a pair (type, m), the first m problems
of that type's own order."""


def segment_rows(manifest: Mapping[str, Any], segments: Sequence[Segment]) -> list[tuple[str, int]]:
    """The problems of ``segments``, one after the other, as (catalog, row); a problem that an earlier segment holds is
    not repeated. A further segment therefore only adds problems at the end."""
    rows: dict[tuple[str, int], None] = {}
    for segment in segments:
        if isinstance(segment, int):
            rows.update(dict.fromkeys(prefix(manifest, segment)))
        else:
            rows.update(dict.fromkeys(type_prefix(manifest, *segment)))
    return list(rows)


def timed_fits(results: Mapping[str, Sequence[Any]]) -> dict[tuple[str, int], float | None]:
    """{(catalog, row): the fit's seconds, None where the fit failed} from the result columns of a run that read the
    order (``catalog``, ``eval_row_index``, ``fit_time``, ``error``, ``prediction_success``, ``error_class``). A fit
    failed when its row holds an error, no usable prediction, or no finite time, as everywhere in srbf's timing.

    Refuses rows whose failure was not the method's (``error_class`` infra: srbf's own code, the machine): such a row
    says nothing about the method, so the budget is not timed until it was run again. Refuses a problem listed twice."""
    n = len(results.get("eval_row_index") or [])

    def column(name: str) -> Sequence[Any]:
        values = results.get(name)
        return values if values is not None and len(values) == n else [None] * n

    if n and results.get("catalog") is None:
        raise ValueError("timed_fits: the rows name no catalog; they were not read from a timing order")
    fits: dict[tuple[str, int], float | None] = {}
    infra: list[tuple[str, int]] = []
    for catalog, row, seconds, error, success, kind in zip(
            column("catalog"), column("eval_row_index"), column("fit_time"), column("error"),
            column("prediction_success"), column("error_class")):
        problem = (str(catalog), int(row))
        if problem in fits:
            raise ValueError(f"timed_fits: {problem} is listed twice")
        if kind == "infra":
            infra.append(problem)
        try:
            t = float(seconds) if seconds is not None else math.nan
        except (TypeError, ValueError):
            t = math.nan
        failed = bool(error) or (success is not None and not success) or not math.isfinite(t)
        if not failed and t <= 0:
            raise ValueError(f"timed_fits: {problem} was answered in {t} s")
        fits[problem] = None if failed else t
    if infra:
        raise ValueError(f"timed_fits: {len(infra)} row(s) failed outside the method (error_class infra), first "
                         f"{infra[0]}. {RUN_AGAIN}")
    return fits


@dataclass(frozen=True)
class BudgetTime:
    """How a budget was timed (:func:`next_step`): ``prefix``, the prefix the rule ended on (the suite's size for the
    whole suite); ``sizes``, each type's problems in its sample, every further one and every one left out included;
    ``answered``, how many of them the method answered; ``log10_time``, the budget's mean log10 seconds, or None when no type has
    :data:`MIN_ANSWERED` answered fits."""
    prefix: int
    sizes: dict[str, int]
    answered: dict[str, int]
    log10_time: float | None
    type_log10_time: dict[str, float] = field(default_factory=dict)

    @property
    def counted(self) -> tuple[str, ...]:
        """The types whose fits make the time: those with at least :data:`MIN_ANSWERED` answered fits."""
        return tuple(t for t in self.sizes if self.answered[t] >= MIN_ANSWERED)

    @property
    def seconds(self) -> float | None:
        """The budget's time in seconds (the weighted geometric mean of its fits), None when it has none."""
        return None if self.log10_time is None else 10.0 ** self.log10_time

    @property
    def label(self) -> str | None:
        """What every surface that shows the time says beside it: None when every type counts."""
        if self.log10_time is None:
            return TOO_FEW_ANSWERED
        k, n = len(self.counted), len(self.sizes)
        return None if k == n else f"timed on {k} of {n} types"


@dataclass(frozen=True)
class Step:
    """What :func:`next_step` found: ``segments``, the parts of the order the budget has run or is to run now, in this
    order (:func:`segment_rows`); ``missing``, those of their problems that are still to be fitted; ``outcome``, the
    budget's time once nothing is missing; ``left_out``, the problems named to be left out that have no fit, whether these
    parts hold them or not."""
    segments: tuple[Segment, ...]
    missing: tuple[tuple[str, int], ...]
    outcome: BudgetTime | None
    left_out: tuple[tuple[str, int], ...] = ()


def type_log10_time(weights: Sequence[float], times: Sequence[float | None]) -> float:
    """A type's mean log10 seconds from its sample, the first ``len(times)`` problems of its order: the weighted mean
    over the answered fits (None: failed) with weights w / lambda, w the problems' weights in the srbf average and
    lambda their chance of being in a sample of this size (:func:`inclusion`). ``weights`` holds the weight of every
    problem of the type, in the type's order."""
    m = len(times)
    answered = np.array([t is not None for t in times], dtype=bool)
    if not answered.any():
        raise ValueError("type_log10_time: no answered fit")
    y = np.log10(np.array([t for t in times if t is not None], dtype=np.float64))
    c = (np.asarray(weights, dtype=np.float64)[:m] / inclusion(weights, m)[:m])[answered]
    return float(np.sum(c * y) / np.sum(c))


def next_step(manifest: Mapping[str, Any], fits: Mapping[tuple[str, int], float | None],
              at_least: Sequence[Segment] = (), left_out: Collection[tuple[str, int]] = ()) -> Step:
    """What a budget runs next on the order ``manifest``, or its time, from the ``fits`` of the problems it has run
    (:func:`timed_fits`). The rule, from the first prefix on:

    1. Run the prefix. Every type with fewer than :data:`MIN_ANSWERED` answered fits in its part goes on along its own
       order until it has them, at most to its part of the next prefix. It is given as many further problems as it lacks
       answered fits, which stops where one problem at a time would.
    2. The budget's time is the mean of the types' times (:func:`type_log10_time`) at the types' weights, over the types
       with :data:`MIN_ANSWERED` answered fits. When no type has them, the budget has no time and stops.
    3. A time below the prefix's :data:`BAND_FLOORS` moves the budget to the next prefix; at the whole suite it stops.
    4. Where the rule stops, the budget runs those problems of ``at_least`` it has not run: the order's first n, or a
       type's first m. All its problems then make its time (point 2), each type's sample counting at its full size, and
       the budget does not move again. They are to be named before their times are known, never because of a time.
    5. A problem of ``left_out`` is not run. It keeps its place in the order and counts like one without an answer: it is
       in no mean, and the chances of the others stay those of the whole sample. One that has a fit is not left out.

    Refuses fits of problems that neither the rule nor ``at_least`` names: a budget timed on more problems is not timed on
    fewer afterwards."""
    orders = {t: type_prefix(manifest, t, len(d["row"])) for t, d in manifest["types"].items()}
    counts = {t: len(o) for t, o in orders.items()}
    share = {t: math.fsum(manifest["types"][t]["weight"]) for t in orders}
    suite = sum(counts.values())
    levels = [m for m in PREFIXES if m < suite] + [suite]
    segments: list[Segment] = []
    out = tuple(p for p in dict.fromkeys(left_out) if p not in fits)
    held, fits = set(fits), {**dict.fromkeys(out), **fits}

    def times_of(sizes: Mapping[str, int]) -> tuple[dict[str, int], dict[str, float], float | None]:
        """Each type's answered fits, the types' times and the budget's, on the first ``sizes[t]`` problems per type."""
        answered = {t: sum(fits[p] is not None for p in orders[t][:m]) for t, m in sizes.items()}
        by_type = {t: type_log10_time(manifest["types"][t]["weight"], [fits[p] for p in orders[t][:sizes[t]]])
                   for t, k in answered.items() if k >= MIN_ANSWERED}
        total = math.fsum(share[t] for t in by_type)
        return answered, by_type, math.fsum(share[t] * y for t, y in by_type.items()) / total if by_type else None

    for level, size in enumerate(levels):
        segments.append(size)
        sizes = type_counts(counts, size)
        caps = type_counts(counts, levels[min(level + 1, len(levels) - 1)])
        while True:
            missing = [p for p in segment_rows(manifest, segments) if p not in fits]
            if missing:
                return Step(tuple(segments), tuple(missing), None, out)
            answered = {t: sum(fits[p] is not None for p in orders[t][:m]) for t, m in sizes.items()}
            short = {t: min(sizes[t] + MIN_ANSWERED - k, caps[t]) for t, k in answered.items()
                     if k < MIN_ANSWERED and sizes[t] < caps[t]}
            if not short:
                break
            sizes.update(short)
            segments.extend(short.items())
        answered, by_type, time = times_of(sizes)
        if time is None or level == len(levels) - 1 or time >= math.log10(BAND_FLOORS[level]):
            break
    for segment in at_least:
        wanted = type_counts(counts, segment) if isinstance(segment, int) else {segment[0]: min(segment[1], counts[segment[0]])}
        further = {t: m for t, m in wanted.items() if m > sizes[t]}
        if further:
            sizes.update(further)
            segments.append(segment)
    rows = segment_rows(manifest, segments)
    missing = [p for p in rows if p not in fits]
    if missing:
        return Step(tuple(segments), tuple(missing), None, out)
    unnamed = held.difference(rows)
    if unnamed:
        raise ValueError(f"next_step: {len(unnamed)} fit(s) of problems that neither the rule nor at_least names, one of them "
                         f"{min(unnamed)}. Name every further problem the budget was timed on")
    answered, by_type, time = times_of(sizes)
    return Step(tuple(segments), (), BudgetTime(size, sizes, answered, time, by_type), out)


def check_order(manifest: Mapping[str, Any], *, weights_from: Mapping[str, Any] | None = None) -> list[str]:
    """What is wrong with a timing-order manifest; empty when it is exactly :func:`build_order` of its own problems
    and seed. Checked one by one, so that each failure is named: the format; every problem once, those a catalog names as
    without an index left out, and the suite size;
    every type of :data:`INTERLEAVE` present and every prefix holding the counts :func:`type_counts` gives (each type
    its m / 4, or all of its problems once it runs out); the keys ascending and equal to U / w from the seed; the lambdas equal to
    :func:`inclusion`; the weights positive, summing to 1 with the same share per type. With ``weights_from``
    (:func:`suite_problems`'s keyword arguments with ``sizes``), the weights are also recomputed from the metadata."""
    bad: list[str] = []
    if manifest.get("format") != FORMAT:
        return [f"format {manifest.get('format')!r}, expected {FORMAT!r}"]
    problems = problems_of(manifest)
    ids = [(p.catalog, p.row) for p in problems]
    if len(set(ids)) != len(ids):
        bad.append("a problem is listed twice")
    if len(ids) != int(manifest["suite_size"]):
        bad.append(f"{len(ids)} problems listed, suite_size {manifest['suite_size']}")
    for c, e in manifest["catalogs"].items():
        listed = sorted(r for cc, r in ids if cc == c)
        gone = {int(r) for r in e["without_index"]}
        if listed != [r for r in range(int(e["size"])) if r not in gone]:
            bad.append(f"catalog {c!r}: the order lists {len(listed)} of its {e['size']} rows, {len(gone)} without an index")
    missing = [t for t in INTERLEAVE if t not in manifest["types"]]
    if missing:
        bad.append(f"problem types {missing} have no problems in the order")
    if list(manifest.get("interleave") or []) != list(INTERLEAVE):
        bad.append(f"interleave {manifest.get('interleave')}, expected {list(INTERLEAVE)}")
    counts = {t: len(d["row"]) for t, d in manifest["types"].items()}
    sizes = [*PREFIXES, len(ids)]
    if [int(x) for x in manifest.get("prefixes", [])] != sizes:
        bad.append(f"prefixes {manifest.get('prefixes')}, expected {sizes}")
    for m in sizes:
        want = type_counts(counts, m)
        got = {t: int(x) for t, x in (manifest.get("per_prefix", {}).get(str(m)) or {}).items()}
        if got != want:
            bad.append(f"prefix {m}: holds {got}, the interleaving gives {want}")
    u = _draws(problems, int(manifest["seed"]))
    total = 0.0
    shares = {}
    for t, d in manifest["types"].items():
        w = np.asarray(d["weight"], dtype=np.float64)
        keys = np.asarray(d["key"], dtype=np.float64)
        if not (w > 0).all():
            bad.append(f"type {t}: a weight is not positive")
            continue
        names = manifest["catalog_names"]
        expect = np.array([u[(names[c], int(r))] for c, r in zip(d["catalog"], d["row"])]) / w
        if not np.allclose(keys, expect, rtol=_TOL, atol=0):
            bad.append(f"type {t}: the keys are not U / w for seed {manifest['seed']}")
        if (np.diff(keys) < 0).any():
            bad.append(f"type {t}: the keys are not in ascending order")
        for m in PREFIXES:
            lam = np.asarray((d.get("lambda") or {}).get(str(m), []), dtype=np.float64)
            lam_want = inclusion(w, int((manifest.get("per_prefix", {}).get(str(m)) or {}).get(t, 0)))
            if lam.shape != lam_want.shape or not np.allclose(lam, lam_want, rtol=0, atol=_TOL):
                bad.append(f"type {t}, prefix {m}: lambda is not inclusion(weights, {int(lam_want.sum().round())})")
        total += float(w.sum())
        shares[t] = float(w.sum())
    if not math.isclose(total, 1.0, abs_tol=1e-9):
        bad.append(f"the weights sum to {total!r}, not 1")
    if shares and max(shares.values()) - min(shares.values()) > 1e-9:
        bad.append(f"the types' shares differ: {shares}")
    if weights_from is not None:
        fresh = {(p.catalog, p.row): p.weight for p in suite_problems(**weights_from)}
        off = [i for i, p in zip(ids, problems) if not math.isclose(fresh.get(i, math.nan), p.weight, rel_tol=1e-12)]
        lost = sorted({i for i, w in fresh.items() if w > 0}.difference(ids))
        if lost:
            bad.append(f"{len(lost)} problem(s) with an index are not in the order (first {lost[0]})")
        if off:
            bad.append(f"{len(off)} weights differ from srbf.aggregate.problem_weights on the metadata (first {off[0]})")
    return bad
