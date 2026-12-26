"""Turn benchmark result snapshots into the standardized ``srbf`` results page.

A ``Benchmark.run()`` emits RAW results only. This module is the analysis layer on top of the
standardized second stage (:func:`srbf.derive_metrics`): it takes raw snapshots tagged with a model,
a benchmark, and an optional scaling coordinate, derives the metrics, and produces the four
standardized views --

* :func:`leaderboard` -- one row per model/baseline, each metric averaged over the benchmarks with its 95 % interval
  (at a chosen scaling coordinate);
* :func:`scaling_table` / :func:`scaling_figure` -- a metric vs the scaling coordinate (e.g. inference
  compute), one line per model, with its interval band;
* :func:`per_benchmark_table` / :func:`per_benchmark_figure` -- the metric split by benchmark;
* :func:`distribution_figure` -- the per-expression metric distribution per model (violin).

:func:`build_report` renders all four to a Markdown page + PNG figures for the docs / github.io site.

The averages are the results site's (:mod:`srbf.aggregate`, docs/averaging.md): a problem's value is the mean of its
runs, problems sit within subsets within benchmarks (a problem's subset is the ``subset`` column of its rows when they
carry one, else its catalog, so the catalogs of a benchmark split over several are its subsets), and a benchmark
weighs the square root of its number of problems, every problem of it the same (rates with Korn and Graubard's
interval, ratios as geometric means, medians weighted the same way), with an interval over these benchmarks. A
separate analysis, :func:`weighting_sensitivity_lines` (``srbf analyze --weighting-sensitivity``), shows how much the
averages depend on those weights; the main results never show it.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from srbf.aggregate import (HIGHER_IS_BETTER, MEDIAN_ONLY, PROBLEM_TYPES, Q_DESIGN, SPLIT_DEFAULT, UNBOUNDED_WORST, UNTYPED,
                            Average, average, check_types, comparison_value, problem_value, rank_score, superiority,
                            type_counts)
from srbf.aggregate import IncompleteTypes  # noqa: F401  (srbf analyze's refusal, importable from here as before)
from srbf.reporting import failures_worst
from srbf.result_processing import derive_metrics
from srbf.table import RATE_COLUMNS


def _plt() -> Any:
    """Import ``matplotlib.pyplot`` (Agg backend) or raise a clear, actionable error.

    Figures are an optional feature; ``matplotlib`` ships in the ``srbf[analysis]`` extra rather than
    the base install (which stays lean for running benchmarks). Tables/leaderboards need no figures.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "srbf.analysis figures require matplotlib -- install the analysis extra: "
            "pip install 'srbf[analysis]'."
        ) from exc
    return plt


@dataclass(frozen=True)
class Metric:
    """A reported metric: its snapshot column ``key``, a display ``label``, and its polarity (None: neither direction is
    better, so a leaderboard that starts with it lists the models by name)."""

    key: str
    label: str
    higher_is_better: bool | None
    #: The statistic a report takes over the expressions: ``"mean"``, or ``"median"`` for a column without a lower or
    #: upper bound, where one diverging prediction would decide the mean.
    statistic: str = "mean"
    #: How the metric is averaged over benchmarks (:func:`srbf.aggregate.average`): ``"mean"``, ``"rate"``, ``"ratio"`` or
    #: ``"median"``; None reads it from the column (:func:`metric_kind`).
    kind: str | None = None


#: Columns that are ratios to the ground truth: averaged in log2, as geometric means.
RATIO_COLUMNS = frozenset({"mdl_ratio", "expr_length_ratio", "n_constants_ratio"})


def metric_kind(metric: "Metric") -> str:
    """How ``metric`` is averaged over benchmarks: its own ``kind``, else a median for a median statistic, a rate for a
    hit-or-miss column (``srbf.table.RATE_COLUMNS``), a geometric mean for a ratio, and the mean otherwise."""
    if metric.kind is not None:
        return metric.kind
    if metric.statistic == "median":
        return "median"
    if metric.key in RATE_COLUMNS:
        return "rate"
    if metric.key in RATIO_COLUMNS:
        return "ratio"
    return "mean"


def as_metric(metric: "Metric | str") -> "Metric":
    """A `Metric`, or the name of a column: one of `DEFAULT_METRICS` as it stands there, any other labelled by its name,
    with its direction from :data:`srbf.aggregate.HIGHER_IS_BETTER` and as a median where only that says anything
    (:data:`srbf.aggregate.MEDIAN_ONLY`). A column of your own needs a `Metric`: its name doesn't say which value is better."""
    if isinstance(metric, Metric):
        return metric
    for known in DEFAULT_METRICS:
        if known.key == metric:
            return known
    key = str(metric)
    if key not in HIGHER_IS_BETTER:
        raise ValueError(f"srbf does not know which value of the column {key!r} is better. Pass Metric({key!r}, label, "
                         "higher_is_better, statistic='mean' or 'median') from srbf.analysis instead of its name")
    return Metric(key, key, HIGHER_IS_BETTER[key], statistic="median" if key in MEDIAN_ONLY else "mean")


#: What the head of results.md says a cell is: the average of docs/averaging.md (srbf.aggregate.average with the problem
#: types): the four types counting the same, square-root weights within each.
AVERAGE_NOTE = ("Each cell is the average over the benchmarks with its 95 % interval, with the four kinds of problem "
                "counting the same: a problem's value is the mean of its runs, each problem type present weighs the "
                "same, and within a type a benchmark weighs the square root of its number of problems and every problem "
                "in it the same (ratios as geometric means, R² as a median). A problem without a prediction is a miss in the "
                "rates and the worst value in the median R², and the means describe the predictions that were made. "
                "Problems a metric is not defined for (no validation points, no ground truth) are left out of it. The "
                "interval covers these benchmarks; see "
                "https://srbf.readthedocs.io/en/latest/averaging/.")

#: The headline metrics the results page reports by default.
DEFAULT_METRICS: tuple[Metric, ...] = (
    Metric("numeric_recovery_val", "Numeric recovery (val)", True),
    Metric("symbolic_recovery", "Symbolic recovery", True),
    Metric("f1_score", "Skeleton F1", True),
    Metric("mdl_ratio", "MDL ratio", False),
    Metric("log10_fvu_val", "log10 FVU (val)", False),
    Metric("r2_val", "Median R² (val)", True, statistic="median"),
)


@dataclass
class RunResult:
    """One raw ``Benchmark.run()`` snapshot tagged with its coordinates in the results grid.

    ``benchmark`` names the benchmark the run's problems belong to, the unit the views average over, and ``catalog``
    the catalog the run read (empty: the benchmark's own name). Within its benchmark a problem belongs to a subset: the
    ``subset`` column of the snapshot when it has one (the part of the benchmark its authors placed the problem in),
    else its catalog, so a benchmark split over several catalogs (for hosting or format reasons) has them as subsets.
    ``scaling`` is the x-value of this run's sweep ``axis`` (e.g. inference-compute time, noise level,
    or n-support), or ``None`` for a single-point benchmark. ``axis`` names which sweep it belongs to
    (so one dataset can carry several sweeps -- ``"compute"``, ``"noise"``, ``"n_support"``, ...).
    ``version`` is a provenance tag carried through to the exported records (so archived and
    freshly-run series coexist). ``scored`` caches the derived snapshot. ``path`` is the result file the snapshot was
    read from (empty: none), for messages.
    """

    model: str
    benchmark: str
    snapshot: Mapping[str, Sequence[Any]]
    scaling: float | None = None
    axis: str = "scaling"
    version: str = "-"
    catalog: str = ""
    scored: dict[str, Any] | None = field(default=None, repr=False)
    path: str = ""

    def __post_init__(self) -> None:
        if not self.catalog:
            self.catalog = self.benchmark


# --- deriving + pooling -----------------------------------------------------------------------

def _score(run: RunResult, *, engine: Any, operator_arity: Mapping[str, int] | None) -> dict[str, Any]:
    """Derive (once, cached) the metric columns for a run's raw snapshot."""
    if run.scored is None:
        run.scored = derive_metrics(run.snapshot, engine=engine, operator_arity=operator_arity)
    return run.scored


#: The snapshot column that names a problem's subset within its benchmark (absent: the problem's catalog).
SUBSET_FIELD = "subset"
#: The snapshot column that names a problem's problem type (absent or empty: untyped).
TYPE_FIELD = "problem_type"


def _keyed_problems(scored_snapshots: Iterable[Mapping[str, Sequence[Any]]], metric_key: str,
                    types: dict[Any, str | None] | None = None) -> tuple[dict[Any, list[Any]], dict[Any, str | None]]:
    """The runs' values of each problem of one catalog, and each problem's subset, keyed by the problem: a problem is a
    catalog row (``eval_row_index``, else the expression ``benchmark_eq_id``, else the row's position), its runs are
    its rows across the snapshots (the draws), and its subset is the ``subset`` column of its rows (None where they
    have none; two runs of one problem in two subsets is an error). Placeholder rows are left out. ``types``, when
    given, receives each problem's problem type the same way (the ``problem_type`` column)."""
    by_problem: dict[Any, list[Any]] = {}
    subset_of: dict[Any, str | None] = {}
    for snap in scored_snapshots:
        if metric_key not in snap:
            continue
        col = snap[metric_key]
        rows = snap.get("eval_row_index")
        eq = snap.get("benchmark_eq_id")
        ph = snap.get("placeholder")
        sub = snap.get(SUBSET_FIELD)
        kind = snap.get(TYPE_FIELD)
        for j, v in enumerate(col):
            if ph is not None and j < len(ph) and bool(ph[j]):
                continue
            key = rows[j] if rows is not None and j < len(rows) else (eq[j] if eq is not None and j < len(eq) else j)
            by_problem.setdefault(key, []).append(v)
            for column, out, what in ((sub, subset_of, "subsets"), (kind, types, "problem types")):
                if out is None:
                    continue
                label = str(column[j]) if column is not None and j < len(column) and column[j] not in (None, "") else None
                prev = out.get(key)
                if label is not None and prev is not None and prev != label:
                    raise ValueError(f"problem {key!r} is in two {what}: {prev!r} and {label!r}")
                out[key] = label if label is not None else prev
    return by_problem, subset_of


def _problems_and_subsets(scored_snapshots: Iterable[Mapping[str, Sequence[Any]]],
                          metric_key: str) -> tuple[list[list[Any]], list[str | None]]:
    """The runs' values of each problem of one catalog, and each problem's subset (:func:`_keyed_problems`)."""
    by_problem, subset_of = _keyed_problems(scored_snapshots, metric_key)
    return list(by_problem.values()), [subset_of.get(key) for key in by_problem]


def _problems_subsets_types(scored_snapshots: Iterable[Mapping[str, Sequence[Any]]], metric_key: str
                            ) -> tuple[list[list[Any]], list[str | None], list[str | None]]:
    """The runs' values of each problem of one catalog, each problem's subset and its problem type."""
    types: dict[Any, str | None] = {}
    by_problem, subset_of = _keyed_problems(scored_snapshots, metric_key, types)
    return list(by_problem.values()), [subset_of.get(key) for key in by_problem], [types.get(key) for key in by_problem]


def _problems(scored_snapshots: Iterable[Mapping[str, Sequence[Any]]], metric_key: str) -> list[list[Any]]:
    """The runs' values of each problem of one catalog (:func:`_problems_and_subsets`)."""
    return _problems_and_subsets(scored_snapshots, metric_key)[0]


def _benchmark_of(runs: Iterable[RunResult]) -> dict[str, str]:
    """{catalog: benchmark} of ``runs``; a catalog the runs place in two benchmarks is an error."""
    out: dict[str, str] = {}
    for run in runs:
        if out.setdefault(run.catalog, run.benchmark) != run.benchmark:
            raise ValueError(f"catalog {run.catalog!r} is in two benchmarks: {out[run.catalog]!r} and {run.benchmark!r}")
    return out


def _by_catalog(runs: Iterable[RunResult], *, engine: Any,
                operator_arity: Mapping[str, int] | None) -> dict[str, list[Mapping[str, Sequence[Any]]]]:
    """The scored snapshots of each catalog of ``runs`` (the runs of one catalog are its draws)."""
    out: dict[str, list[Mapping[str, Sequence[Any]]]] = {}
    for run in runs:
        out.setdefault(run.catalog, []).append(_score(run, engine=engine, operator_arity=operator_arity))
    return out


@dataclass(frozen=True)
class Weighting:
    """How the averages weigh the problems: the power ``q`` of a benchmark's size, whether the problem types count
    equally (``typed``), and how a benchmark split across types weighs within them (``split``,
    :data:`srbf.aggregate.SPLIT_RULES`). The main results use :data:`HEADLINE`."""
    label: str
    q: float = Q_DESIGN
    typed: bool = True
    split: str = SPLIT_DEFAULT


#: The main results' weighting: the four problem types equally, a benchmark's square-root budget shared among its types.
HEADLINE = Weighting("four types, square root, split benchmarks shared (main results)")
#: The weightings the separate sensitivity analysis compares with the main results.
SENSITIVITY = (Weighting("four types, square root, a split benchmark's parts on their own", split="part"),
               Weighting("no types, square root (the whole suite)", typed=False),
               Weighting("four types, each benchmark equal within a type", q=0.0),
               Weighting("four types, each problem equal within a type", q=1.0))


def _type_counts(found: Mapping[str, tuple[list[list[Any]], list[str | None], list[str | None]]]) -> dict[str, int]:
    """The problems of each type among ``found`` (:func:`_problems_subsets_types` per catalog), the problems without a
    type under :data:`srbf.aggregate.UNTYPED`."""
    return type_counts({cat: kinds for cat, (_, _, kinds) in found.items()})


def type_coverage(counts: Mapping[str, int]) -> str:
    """The problems of each type, in :data:`srbf.aggregate.PROBLEM_TYPES` order, every type named even at 0 (e.g.
    ``"synthetic 9,881, scientific 2,903, handcrafted 412, measured 0"``), the untyped ones last; "" for none."""
    typed = any(counts.get(t) for t in PROBLEM_TYPES)
    parts = [f"{t} {counts.get(t, 0):,}" for t in PROBLEM_TYPES] if typed else []
    if counts.get(UNTYPED):
        parts.append(f"{UNTYPED} {counts[UNTYPED]:,}")
    return ", ".join(parts)


def _found(runs: Sequence[RunResult], metric: Metric, *, engine: Any, operator_arity: Mapping[str, int] | None
           ) -> dict[str, tuple[list[list[Any]], list[str | None], list[str | None]]]:
    """Every catalog's problems with ``metric``'s values (:func:`_problems_subsets_types`). In a median of log10 FVU or R²
    a failed problem counts as the worst value (:func:`srbf.reporting.failures_worst`); a mean leaves it out."""
    by_catalog = _by_catalog(runs, engine=engine, operator_arity=operator_arity)
    if metric_kind(metric) == "median":
        by_catalog = {cat: [failures_worst(snap, metric.key) for snap in snaps] for cat, snaps in by_catalog.items()}
    found = {cat: _problems_subsets_types(snaps, metric.key) for cat, snaps in by_catalog.items()}
    return {cat: ps for cat, ps in found.items() if ps[0]}


def problem_type_counts(runs: Sequence[RunResult], metric: Metric | str, *, engine: Any = None,
                        operator_arity: Mapping[str, int] | None = None) -> dict[str, int]:
    """The problems of each problem type behind ``metric``'s average over ``runs`` (those without a type under
    :data:`srbf.aggregate.UNTYPED`)."""
    return _type_counts(_found(runs, as_metric(metric), engine=engine, operator_arity=operator_arity))


def _summary(runs: Sequence[RunResult], metric: Metric, *, engine: Any, operator_arity: Mapping[str, int] | None,
             q: float = Q_DESIGN, weighting: Weighting | None = None, partial: bool = False) -> Average | None:
    """``metric`` averaged over the benchmarks of ``runs``, the results site's average (:func:`srbf.aggregate.average`):
    benchmarks > subsets > problems, a problem's subset and problem type from its rows (else its catalog, and
    untyped), the problem types counting equally, and the runs of one catalog are its draws. ``weighting`` (default
    :data:`HEADLINE` with power ``q``) for :func:`weighting_sensitivity_lines`. A typed weighting refuses typed runs
    that lack one of the four types (:class:`IncompleteTypes`) unless ``partial``."""
    wt = weighting or Weighting(HEADLINE.label, q=q)
    found = _found(runs, metric, engine=engine, operator_arity=operator_arity)
    if wt.typed:
        check_types(_type_counts(found), partial)
    subsets = {cat: subs for cat, (_, subs, _) in found.items() if any(subs)}
    types = {cat: kinds for cat, (_, _, kinds) in found.items()} if wt.typed else None
    return average({cat: p for cat, (p, _, _) in found.items()}, metric_kind(metric), benchmarks=_benchmark_of(runs),
                   subsets=subsets, q=wt.q, types=types, split=wt.split)


def _cells(avg: Average | None) -> tuple[float, float, float, int]:
    """(value, lo, hi, problems) of an average; NaN and 0 when there is none."""
    if avg is None:
        return float("nan"), float("nan"), float("nan"), 0
    return avg.value, avg.lo, avg.hi, avg.n_problems


def _select_scaling(runs: Sequence[RunResult], model: str, scaling: float | str | None) -> float | None:
    """Resolve the scaling coordinate to report for a model: an explicit value, ``'max'`` (default),
    or ``None`` when the runs carry no scaling axis."""
    vals = sorted({r.scaling for r in runs if r.model == model and r.scaling is not None})
    if not vals:
        return None
    if scaling in (None, "max"):
        return vals[-1]
    if scaling == "min":
        return vals[0]
    return float(scaling)  # type: ignore[arg-type]


def _runs_at(runs: Sequence[RunResult], model: str, scaling: float | None) -> list[RunResult]:
    return [r for r in runs if r.model == model and (scaling is None or r.scaling == scaling)]


def _models(runs: Sequence[RunResult]) -> list[str]:
    return sorted({r.model for r in runs})


#: How the per-benchmark views split the runs: by benchmark (the problem sets the averages are over), or by catalog.
SPLITS = ("benchmark", "catalog")


def _split_key(by: str) -> Any:
    if by not in SPLITS:
        raise ValueError(f"by must be one of {SPLITS}, not {by!r}")
    return (lambda r: r.benchmark) if by == "benchmark" else (lambda r: r.catalog)


# --- views ------------------------------------------------------------------------------------

def leaderboard(
    runs: Sequence[RunResult],
    *,
    metrics: Sequence[Metric | str] = DEFAULT_METRICS,
    engine: Any = None,
    operator_arity: Mapping[str, int] | None = None,
    scaling: float | str | None = "max",
    q: float = Q_DESIGN,
    weighting: Weighting | None = None,
    partial: bool = False,
) -> pd.DataFrame:
    """One row per model: each metric averaged over the benchmarks, with its 95 % interval over them.

    ``scaling`` picks the scaling coordinate per model (``'max'`` by default); pass a value to fix it. ``q`` is the
    benchmark weights' power within a problem type (1/2; 0: every benchmark equal, 1: every problem equal), and
    ``weighting`` a whole :class:`Weighting` instead (the main results: :data:`HEADLINE`). Returns a tidy DataFrame with
    ``model``, ``scaling``, ``n_expressions`` (the problems behind the averages), ``n_benchmarks``,
    ``problem_types`` (the problems of each type behind the first metric, :func:`type_coverage`), and
    ``<metric label>``, ``<metric label> lo``, ``<metric label> hi`` per metric.

    A typed weighting (the main results) refuses runs that are typed and lack one of the four problem types
    (:class:`IncompleteTypes`): their average would count the types present equally and read as the four-type
    average. ``partial=True`` averages over the types the runs hold, and ``problem_types`` names them.
    """
    resolved: list[Metric] = [as_metric(m) for m in metrics]
    rows = []
    for model in _models(runs):
        s = _select_scaling(runs, model, scaling)
        at = _runs_at(runs, model, s)
        row: dict[str, Any] = {"model": model, "scaling": s}
        n_expr = 0
        for m in resolved:
            value, lo, hi, n = _cells(_summary(at, m, engine=engine, operator_arity=operator_arity, q=q, weighting=weighting,
                                               partial=partial))
            row[m.label], row[f"{m.label} lo"], row[f"{m.label} hi"] = value, lo, hi
            n_expr = max(n_expr, n)
        row["n_expressions"] = n_expr
        row["n_benchmarks"] = len({r.benchmark for r in at})
        row["problem_types"] = (type_coverage(problem_type_counts(at, resolved[0], engine=engine, operator_arity=operator_arity))
                                if resolved else "")
        rows.append(row)
    df = pd.DataFrame(rows)
    # rank by the first metric (respecting its polarity)
    if resolved and not df.empty and resolved[0].higher_is_better is not None:
        first = resolved[0]
        df = df.sort_values(first.label, ascending=not first.higher_is_better).reset_index(drop=True)
    return df


def scaling_table(
    runs: Sequence[RunResult],
    metric: Metric | str,
    *,
    engine: Any = None,
    operator_arity: Mapping[str, int] | None = None,
    partial: bool = False,
) -> pd.DataFrame:
    """A metric vs the scaling coordinate: one row per (model, scaling) with the average over benchmarks and its 95 %
    interval (``value``, ``lo``, ``hi``). Returns empty if the runs carry no scaling axis. ``partial`` as in
    :func:`leaderboard`."""
    metric = as_metric(metric)
    rows = []
    for model in _models(runs):
        scalings = sorted({r.scaling for r in runs if r.model == model and r.scaling is not None})
        for s in scalings:
            value, lo, hi, _n = _cells(_summary(_runs_at(runs, model, s), metric, engine=engine, operator_arity=operator_arity,
                                                partial=partial))
            rows.append({"model": model, "scaling": s, "value": value, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def per_benchmark_table(
    runs: Sequence[RunResult],
    metric: Metric | str,
    *,
    engine: Any = None,
    operator_arity: Mapping[str, int] | None = None,
    scaling: float | str | None = "max",
    by: str = "benchmark",
) -> pd.DataFrame:
    """A metric split by benchmark: rows = models, columns = benchmarks, each cell the benchmark's own value, the
    average over its subsets (one subset: its plain rate, its mean, its median), its problem types counting the same
    where it has several, as a selection of the benchmark averages. ``by="catalog"`` splits by catalog instead, one
    column per catalog of a benchmark split over several."""
    metric = as_metric(metric)
    key = _split_key(by)
    rows = []
    for model in _models(runs):
        s = _select_scaling(runs, model, scaling)
        row: dict[str, Any] = {"model": model}
        for col in sorted({key(r) for r in runs}):
            at = [r for r in _runs_at(runs, model, s) if key(r) == col]
            # one benchmark is a selection: its types are averaged as they come (docs/averaging.md)
            row[col] = (_cells(_summary(at, metric, engine=engine, operator_arity=operator_arity, partial=True))[0]
                        if at else float("nan"))
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def _per_expression_values(runs: Iterable[RunResult], metric_key: str, *, engine: Any,
                           operator_arity: Mapping[str, int] | None) -> np.ndarray:
    """One value per problem (the mean of its runs' finite values), over every catalog of ``runs``, for a
    distribution plot. On log10 FVU and R² a problem whose runs all failed has the worst value."""
    by_catalog = _by_catalog(runs, engine=engine, operator_arity=operator_arity)
    vals = []
    for snaps in by_catalog.values():
        for r in _problems([failures_worst(snap, metric_key) for snap in snaps], metric_key):
            v = problem_value(r)
            if v is None and metric_key in UNBOUNDED_WORST and UNBOUNDED_WORST[metric_key] in r:
                v = UNBOUNDED_WORST[metric_key]
            if v is not None:
                vals.append(v)
    return np.array(vals, dtype=float)


# --- figures ----------------------------------------------------------------------------------

def scaling_figure(runs: Sequence[RunResult], metric: Metric | str, *, engine: Any = None, operator_arity: Mapping[str, int] | None = None, ax: Any = None, **kwargs: Any) -> Any:
    """Plot ``metric`` vs the scaling coordinate, one line + CI band per model. Returns the Figure."""
    metric = as_metric(metric)
    plt = _plt()

    table = scaling_table(runs, metric, engine=engine, operator_arity=operator_arity, **kwargs)
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(6.4, 4.2))
    if not table.empty:
        for model, g in table.groupby("model"):
            g = g.sort_values("scaling")
            ax.plot(g["scaling"], g["value"], marker="o", label=model)
            ax.fill_between(g["scaling"], g["lo"], g["hi"], alpha=0.18)
        ax.set_xscale("log")
        ax.legend(fontsize=8)
    ax.set_xlabel("scaling (inference compute)")
    ax.set_ylabel(metric.label)
    ax.set_title(f"{metric.label} vs scaling")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def per_benchmark_figure(runs: Sequence[RunResult], metric: Metric | str, *, engine: Any = None, operator_arity: Mapping[str, int] | None = None, ax: Any = None, **kwargs: Any) -> Any:
    """Grouped bar chart of ``metric`` per (model, benchmark). Returns the Figure."""
    metric = as_metric(metric)
    plt = _plt()

    table = per_benchmark_table(runs, metric, engine=engine, operator_arity=operator_arity, **kwargs)
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(6.4, 4.2))
    benches = list(table.columns)
    models = list(table.index)
    x = np.arange(len(benches))
    width = 0.8 / max(len(models), 1)
    for i, model in enumerate(models):
        ax.bar(x + i * width, table.loc[model].values, width, label=model)
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(benches)
    ax.set_ylabel(metric.label)
    ax.set_title(f"{metric.label} by benchmark")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def distribution_figure(runs: Sequence[RunResult], metric: Metric | str, *, engine: Any = None, operator_arity: Mapping[str, int] | None = None, scaling: float | str | None = "max", ax: Any = None) -> Any:
    """Per-expression distribution of ``metric`` per model (violin). Returns the Figure. A violin has no place for an
    infinite value: on log10 FVU and R² it shows the predictions with a finite one, the median mark counts every problem,
    a failed one as the worst value (no mark: the median is a failure), and the label says how many problems are shown."""
    metric = as_metric(metric)
    plt = _plt()

    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(6.4, 4.2))
    models = _models(runs)
    data, medians, labels = [], [], []
    for model in models:
        s = _select_scaling(runs, model, scaling)
        vals = _per_expression_values(_runs_at(runs, model, s), metric.key, engine=engine, operator_arity=operator_arity)
        finite = vals[np.isfinite(vals)]
        if finite.size:
            data.append(finite)
            medians.append(float(np.median(vals)))
            labels.append(model if finite.size == vals.size else f"{model}\n({finite.size:,} of {vals.size:,} problems)")
    if data:
        parts = ax.violinplot(data, showextrema=False)
        for pc in parts["bodies"]:
            pc.set_alpha(0.5)
        at = [(i, med) for i, med in enumerate(medians, start=1) if np.isfinite(med)]
        ax.hlines([med for _, med in at], [i - 0.125 for i, _ in at], [i + 0.125 for i, _ in at])
        ax.set_xticks(np.arange(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(metric.label)
    ax.set_title(f"{metric.label} distribution (per expression)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


# --- report -----------------------------------------------------------------------------------

def _fmt_ci(value: float, lo: float, hi: float) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "--"
    return f"{value:.3f} [{lo:.3f}, {hi:.3f}]"


#: How often a true difference of zero came out significant with every benchmark equal, at a nominal 5 %, on the next
#: release's structure (the weighting sweep, docs/averaging.md).
Q0_FALSE_SIGNIFICANT = "7.6 %"


def _paired_significant(runs: Sequence[RunResult], a: str, b: str, metric: Metric, weighting: Weighting, *, engine: Any,
                        operator_arity: Mapping[str, int] | None) -> bool | None:
    """Whether model a and model b differ on ``metric`` under ``weighting``: each problem both have a value on gives one
    difference (of their values: a rate's shares of hits, a ratio's log2, any other the mean of the runs' finite
    values), averaged over the benchmarks as every value is; significant where its 95 % interval excludes 0. A median of
    log10 FVU or R² is compared by each problem's superiority (:func:`srbf.aggregate.superiority`) over every problem both
    ran, a failure as the worst value. Every problem of a benchmark counts in its weight, with a difference or not. None
    when no problem pairs up."""
    kind = metric_kind(metric)
    ranked = kind == "median" and metric.key in UNBOUNDED_WORST
    kind = kind if kind in ("rate", "ratio") else "mean"

    def compare(runs_a: Sequence[Any], runs_b: Sequence[Any]) -> float | None:
        if ranked:
            return superiority(*([rank_score(comparison_value(metric.key, v), metric.higher_is_better)
                                  for v in rs if not pd.isna(v)] for rs in (runs_a, runs_b)))
        va, vb = problem_value(runs_a, kind), problem_value(runs_b, kind)
        return va - vb if va is not None and vb is not None else None

    sides: list[dict[str, tuple[tuple[dict[Any, list[Any]], dict[Any, str | None]], dict[Any, str | None]]]] = []
    for model in (a, b):
        at = _runs_at(runs, model, _select_scaling(runs, model, "max"))
        side = {}
        for cat, snaps in _by_catalog(at, engine=engine, operator_arity=operator_arity).items():
            types: dict[Any, str | None] = {}
            read = [failures_worst(snap, metric.key) for snap in snaps] if ranked else snaps
            side[cat] = (_keyed_problems(read, metric.key, types), types)
        sides.append(side)
    problems: dict[str, list[list[Any]]] = {}
    subsets: dict[str, list[str | None]] = {}
    kinds: dict[str, list[str | None]] = {}
    paired = 0
    for cat in sides[0]:
        if cat not in sides[1]:
            continue
        ((pa, sa), ta), ((pb, sb), tb) = sides[0][cat], sides[1][cat]
        rows, labels, ks = [], [], []
        for key in list(pa) + [k for k in pb if k not in pa]:
            d = compare(pa.get(key, []), pb.get(key, []))
            rows.append([d])
            paired += d is not None
            labels.append(sa.get(key) if key in sa else sb.get(key))
            ks.append(ta.get(key) if key in ta else tb.get(key))
        problems[cat] = rows
        kinds[cat] = ks
        if any(labels):
            subsets[cat] = labels
    if not paired:
        return None
    benchmarks = {r.catalog: r.benchmark for r in runs if r.model in (a, b)}
    avg = average(problems, "mean", benchmarks=benchmarks, subsets=subsets, q=weighting.q,
                  types=kinds if weighting.typed else None, split=weighting.split)
    return None if avg is None else bool(avg.lo > 0 or avg.hi < 0)


def weighting_sensitivity_lines(runs: Sequence[RunResult], lb: pd.DataFrame, metrics: Sequence[Metric], *,
                                engine: Any = None, operator_arity: Mapping[str, int] | None = None,
                                partial: bool = False) -> list[str]:
    """The weighting sensitivity, a separate analysis (``srbf analyze --weighting-sensitivity``): every model's
    averages under the main results' weighting (:data:`HEADLINE`) and under each of :data:`SENSITIVITY` (a split
    benchmark's parts on their own, no types, and within each type every benchmark equal and every problem equal), at
    the leaderboard's scaling; and per metric the pairs of models whose order is not the same under all of them, and
    the pairs whose difference is significant under some and not under others."""
    alt = {wt: leaderboard(runs, metrics=metrics, engine=engine, operator_arity=operator_arity, weighting=wt, partial=partial)
           for wt in SENSITIVITY}
    lines = ["## Weighting sensitivity (separate analysis)", "",
             "The averages above count the four problem types equally and, within a type, weigh each benchmark by the "
             "square root of its number of problems, shared among its types by problem share. This analysis repeats them "
             "under other weightings, to show how much a result depends on that choice; the main results do not use them.", ""]
    header = ["Model", "Weights"] + [m.label for m in metrics]
    lines += ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for model in lb["model"]:
        r0 = lb[lb["model"] == model].iloc[0]
        lines.append("| " + " | ".join([str(model), HEADLINE.label]
                                       + [_fmt_ci(r0[m.label], r0[f"{m.label} lo"], r0[f"{m.label} hi"]) for m in metrics]) + " |")
        for wt, df in alt.items():
            r = df[df["model"] == model].iloc[0]
            lines.append("| " + " | ".join([str(model), wt.label]
                                           + [_fmt_ci(r[m.label], r[f"{m.label} lo"], r[f"{m.label} hi"]) for m in metrics]) + " |")
    lines.append("")
    tables = {HEADLINE: lb, **alt}
    lines += ["| Metric | Order differs between the weightings | Significance flips between the weightings |", "|---|---|---|"]
    for m in metrics:
        val = {wt: dict(zip(df["model"], df[m.label])) for wt, df in tables.items()}
        models = [x for x in lb["model"] if all(not pd.isna(val[wt].get(x)) for wt in tables)]
        order, flips = [], []
        for i, a in enumerate(models):
            for b in models[i + 1:]:
                if len({(val[wt][a] > val[wt][b], val[wt][a] < val[wt][b]) for wt in tables}) > 1:
                    order.append(f"{a} and {b}")
                sig = {_paired_significant(runs, a, b, m, wt, engine=engine, operator_arity=operator_arity) for wt in tables}
                if None not in sig and len(sig) > 1:
                    flips.append(f"{a} and {b}")
        lines.append(f"| {m.label} | {'; '.join(order) or 'none'} | {'; '.join(flips) or 'none'} |")
    lines += ["", "A pair's significance with each benchmark equal is over-reported at this structure: in srbf's weighting "
              f"sweep, a true difference of zero came out significant {Q0_FALSE_SIGNIFICANT} of the time at a nominal 5 %.", ""]
    return lines


def build_report(
    runs: Sequence[RunResult],
    out_dir: str,
    *,
    engine: Any = None,
    operator_arity: Mapping[str, int] | None = None,
    metrics: Sequence[Metric | str] = DEFAULT_METRICS,
    figures_subdir: str = "figures",
    title: str = "Results",
    weighting_sensitivity: bool = False,
    partial_types: bool = False,
) -> str:
    """Render the four standardized views to a Markdown page (``<out_dir>/results.md``) + PNG figures
    (``<out_dir>/<figures_subdir>/``). Returns the path to the written Markdown page.

    Each headline is an average over the benchmarks with its 95 % interval, as the results site averages
    (docs/averaging.md). Pass an ``engine`` (its ``operator_arity`` + ``simplify`` are used) or an explicit
    ``operator_arity``. ``weighting_sensitivity`` appends the separate weighting analysis
    (:func:`weighting_sensitivity_lines`) after the main results. The page names the problems of each type behind the
    averages; runs that are typed and lack one of the four types are refused (:class:`IncompleteTypes`) unless
    ``partial_types``, and the page then says which types the averages cover.
    """
    resolved: list[Metric] = [as_metric(m) for m in metrics]
    plt = _plt()

    fig_dir = os.path.join(out_dir, figures_subdir)
    os.makedirs(fig_dir, exist_ok=True)

    lb = leaderboard(runs, metrics=resolved, engine=engine, operator_arity=operator_arity, partial=partial_types)
    lines: list[str] = [f"# {title}", ""]
    lines += [AVERAGE_NOTE, ""]
    counts = problem_type_counts(runs, resolved[0], engine=engine, operator_arity=operator_arity) if resolved else {}
    if any(counts.get(t) for t in PROBLEM_TYPES):
        missing = [t for t in PROBLEM_TYPES if not counts.get(t)]
        lines += [f"Problems by type: {type_coverage(counts)}."
                  + (f" **These averages cover {len(PROBLEM_TYPES) - len(missing)} of the {len(PROBLEM_TYPES)} problem "
                     f"types: the runs hold no {' and no '.join(missing)} problems, and each type they hold weighs the "
                     f"same.**" if missing else ""), ""]

    has_scaling = any(r.scaling is not None for r in runs)

    # 1. Leaderboard (the Scaling column only when a run has a ladder)
    lines += ["## Leaderboard", ""]
    header = ["Model", "N expr"] + (["Scaling"] if has_scaling else []) + [m.label for m in resolved]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for _, r in lb.iterrows():
        cells = [str(r["model"]), str(int(r["n_expressions"]))]
        if has_scaling:
            cells.append("" if r["scaling"] is None or pd.isna(r["scaling"]) else f"{r['scaling']:g}")
        for m in resolved:
            cells.append(_fmt_ci(r[m.label], r[f"{m.label} lo"], r[f"{m.label} hi"]))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    headline = resolved[0]

    # 2. Scaling curves
    if has_scaling:
        fig = scaling_figure(runs, headline, engine=engine, operator_arity=operator_arity, partial=partial_types)
        p = os.path.join(figures_subdir, "scaling.png")
        fig.savefig(os.path.join(out_dir, p), dpi=130)
        plt.close(fig)
        lines += ["## Scaling", "", f"![scaling]({p})", ""]

    # 3. Per-benchmark breakdown
    fig = per_benchmark_figure(runs, headline, engine=engine, operator_arity=operator_arity)
    p = os.path.join(figures_subdir, "per_benchmark.png")
    fig.savefig(os.path.join(out_dir, p), dpi=130)
    plt.close(fig)
    lines += ["## Per-benchmark breakdown", "", f"![per benchmark]({p})", ""]

    # 4. Distributions
    fig = distribution_figure(runs, headline, engine=engine, operator_arity=operator_arity)
    p = os.path.join(figures_subdir, "distribution.png")
    fig.savefig(os.path.join(out_dir, p), dpi=130)
    plt.close(fig)
    lines += ["## Distribution", "", f"![distribution]({p})", ""]

    if weighting_sensitivity:
        lines += weighting_sensitivity_lines(runs, lb, resolved, engine=engine, operator_arity=operator_arity,
                                             partial=partial_types)

    out_path = os.path.join(out_dir, "results.md")
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return out_path


def load_runs(manifest_path: str) -> list[RunResult]:
    """Load :class:`RunResult`s from a manifest that maps run outputs to their grid coordinates.

    The manifest is a YAML file of the form::

        runs:
          - {model: flash-ansr-120M, benchmark: fastsrb, scaling: 4096, path: fastsrb_4096.pkl}
          - {model: brute-force,      benchmark: fastsrb,               path: bf_fastsrb.pkl}
          - {model: brute-force,      benchmark: nguyen, catalog: nguyen-points, path: bf_nguyen_points.pkl}

    Each ``path`` (relative to the manifest) is a pickled RAW snapshot -- the dict-of-lists a
    ``Benchmark.run()`` returns (also what ``ResultStore.snapshot()`` yields). ``scaling`` is optional, and so is
    ``catalog``: the catalog of a benchmark split over several (by default the benchmark's own name).
    """
    import pickle

    import yaml

    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = yaml.safe_load(handle) or {}
    base = os.path.dirname(os.path.abspath(manifest_path))
    runs: list[RunResult] = []
    for entry in manifest.get("runs", []):
        path = entry["path"]
        if not os.path.isabs(path):
            path = os.path.join(base, path)
        with open(path, "rb") as handle:
            snapshot = pickle.load(handle)
        runs.append(RunResult(model=entry["model"], benchmark=entry["benchmark"], catalog=entry.get("catalog") or "",
                              scaling=entry.get("scaling"), snapshot=snapshot, path=path))
    return runs


def _model_name(model_cfg: Mapping[str, Any]) -> str:
    """A report name for an adapter block: the checkpoint directory, the worker's name, or the type.

    A Flash-ANSR checkpoint is named by its directory, whether its block runs it in a worker (``flash_ansr_worker``) or
    is an older result's in-process block (``flash_ansr``, or no type, which meant it): reading older results needs no
    flash-ansr, and their runs keep their names."""
    kind = str(model_cfg.get("type") or "").lower()
    if kind in ("", "flash_ansr", "flash_ansr_worker") and model_cfg.get("model_path"):
        return os.path.basename(str(model_cfg["model_path"]).rstrip("/"))
    if kind == "subprocess":
        worker = str(model_cfg.get("worker", "worker")).rstrip("/")
        stem = os.path.splitext(os.path.basename(worker))[0]
        if stem == "worker" and os.path.basename(os.path.dirname(worker)):
            return os.path.basename(os.path.dirname(worker))  # adapters/<name>/worker.py, the scaffold's layout
        return stem[: -len("_worker")] if stem.endswith("_worker") else stem
    return kind or "unknown"


def _read_output(path: str, warn: Any = None, allow_differing: Sequence[str] = ()) -> dict[str, Any] | None:
    """A run's results: its output file, or where the run was sharded (``srbf run --shard``) and not merged, its shard
    files read as one (:func:`srbf.shards.read_shards`, with ``allow_differing``). Shards that are missing or were not
    finished, and the identity entries the shards differ in, are reported through ``warn``. None when neither exists
    yet."""
    import pickle

    from srbf.shards import read_shards, shard_files

    if os.path.isfile(path):
        with open(path, "rb") as handle:
            snapshot = pickle.load(handle)
        if warn is not None and ((snapshot.get("__meta__") or {}).get("shards") or {}).get("partial"):
            warn(f"{path}: merged from shards that were missing or not finished (srbf merge --allow-partial)")
        return snapshot
    shards = shard_files(path)
    if not shards:
        if warn is not None:
            warn(f"no results yet: {path}")
        return None
    snapshot, summary = read_shards(shards, allow_differing=allow_differing)
    for key, values in summary["differing"].items():
        if warn is not None:
            warn(f"{path}: the shards differ in {key} (allowed): {', '.join(map(str, values))}")
    if summary["missing"] and warn is not None:
        warn(f"{path}: read {len(summary['shards'])} of {summary['count']} shards; shards {summary['missing']} have no "
             "results yet")
    if summary["unfinished"] and warn is not None:
        warn(f"{path}: not finished: " + ", ".join(f"shard {index} ({rows} of {problems} problems)"
                                                   for index, (rows, problems) in summary["unfinished"].items()))
    return snapshot


def runs_from_config(config: str, *, model: str | None = None, warn: Any = None,
                     benchmarks: Mapping[str, str] | None = None,
                     subsets: Mapping[str, Sequence[str] | None] | None = None,
                     allow_differing: Sequence[str] = ()) -> list[RunResult]:
    """The RunResult of every (experiment, sweep rung) of a run config whose output exists.

    The manifest ``srbf analyze`` otherwise reads is derived from the config: ``catalog`` is the
    experiment name (the catalog), ``benchmark`` the benchmark that catalog belongs to (the ``benchmark``
    field of its metadata, :func:`srbf.suites.catalog_benchmarks`; the catalog's own name when it names
    none or cannot be read, which ``warn`` reports), ``scaling`` the rung's numeric sweep label
    (``ladder=128`` -> 128), ``model`` the given name or one derived from the adapter block (the
    checkpoint directory, the worker's name). A run sharded with ``srbf run --shard`` and not merged is read from its
    shard files, as ``srbf table`` reads them. Outputs that do not exist yet are skipped and reported through
    ``warn``, and so are the shards of a run that have no results yet. ``allow_differing`` names the identity entries
    such shards may differ in (:func:`srbf.shards.merge_shards`). ``benchmarks`` ({catalog: benchmark}) is taken
    instead of the catalogs' metadata. A snapshot without a ``subset`` column (written before runs recorded it) gets one from ``subsets`` ({catalog: the subset of
    each problem}, by ``eval_row_index``), by default from its catalog's problems when the catalogs are read
    (:func:`srbf.suites.catalog_subsets`; not when ``benchmarks`` is given).
    """
    from srbf.paths import substitute_root_path

    from srbf.config import extract_run_section, load_run_config, select_experiment
    from srbf.sweep import resolve_sweeps

    raw = load_run_config(substitute_root_path(config))
    experiments = raw.get("experiments")
    names: list[str | None] = list(experiments) if experiments else [None]
    runs: list[RunResult] = []
    refs: dict[str, Any] = {}
    for name in names:
        section = select_experiment(raw, name) if name is not None else dict(raw)
        for resolved, labels in resolve_sweeps(section):
            run_cfg = extract_run_section(resolved)
            output = (run_cfg.get("runner") or {}).get("output")
            if not output:
                continue
            path = substitute_root_path(str(output))
            snapshot = _read_output(path, warn, allow_differing)
            if snapshot is None:
                continue
            axis, scaling = "scaling", None
            for key, value in labels.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    axis, scaling = str(key), float(value)
                    break
            ref = (run_cfg.get("data_source") or {}).get("catalog", "run")
            catalog = name or str(ref)
            refs.setdefault(catalog, ref)
            runs.append(RunResult(model=model or _model_name(run_cfg.get("model_adapter") or {}),
                                  benchmark=catalog, catalog=catalog, snapshot=snapshot, scaling=scaling, axis=axis,
                                  path=path))
    if benchmarks is None:   # the catalogs are read; a caller who names the benchmarks names the subsets too
        from srbf.suites import catalog_structure

        benchmarks, read = catalog_structure(refs, warn=warn)
        subsets = read if subsets is None else subsets
    for run in runs:
        run.benchmark = benchmarks.get(run.catalog, run.catalog)
        labels = (subsets or {}).get(run.catalog)
        rows = run.snapshot.get("eval_row_index")
        if SUBSET_FIELD not in run.snapshot and labels and rows is not None:
            run.snapshot = {**run.snapshot, SUBSET_FIELD: [labels[int(r)] if r is not None and 0 <= int(r) < len(labels) else None
                                                           for r in rows]}
    return runs


def _json_num(x: Any) -> float | None:
    """A JSON-safe number: non-finite (NaN/inf) -> None."""
    if x is None:
        return None
    fx = float(x)
    return fx if np.isfinite(fx) else None


def export_data(
    runs: Sequence[RunResult],
    path: str,
    *,
    metrics: Sequence[Metric | str] = DEFAULT_METRICS,
    engine: Any = None,
    operator_arity: Mapping[str, int] | None = None,
) -> str:
    """Export tidy aggregated records as JSON for an interactive results page.

    One record per run = one ``(series, benchmark, catalog, axis, x)`` point, carrying each metric's value over that
    run's problems with its 95 % interval (a rate: Korn and Graubard's interval, :func:`srbf.aggregate.rate_interval`)
    and the run's ``version`` tag. JSON has no infinity: a median that falls among the failed problems is null, with
    ``n`` above 0. Returns the written path. The payload is::

        {"metrics": [{"key", "label", "higher_is_better" (null: neither)}, ...],
         "axes":    [<axis names present>],
         "records": [{"series", "version", "benchmark", "catalog", "axis", "x",
                      "<metric.key>": {"value", "lo", "hi", "n"}, ...}, ...]}
    """
    resolved: list[Metric] = [as_metric(m) for m in metrics]
    records: list[dict[str, Any]] = []
    for run in runs:
        rec: dict[str, Any] = {"series": run.model, "version": run.version, "benchmark": run.benchmark,
                               "catalog": run.catalog, "axis": run.axis, "x": _json_num(run.scaling)}
        for m in resolved:
            value, lo, hi, n = _cells(_summary([run], m, engine=engine, operator_arity=operator_arity, partial=True))
            rec[m.key] = {"value": _json_num(value), "lo": _json_num(lo), "hi": _json_num(hi), "n": int(n)}
        records.append(rec)

    payload = {
        "metrics": [{"key": m.key, "label": m.label, "higher_is_better": m.higher_is_better} for m in resolved],
        "axes": sorted({r["axis"] for r in records}),
        "records": records,
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    return path
