"""Averages over benchmarks: the averaging of srbf's results site and of ``srbf analyze``.

Results are organised as benchmarks > subsets > problems > runs. A benchmark is a problem set as its authors published
it; its subsets are the parts they published it in (a problem's subset), else the catalogs it is stored in (a catalog
that names no benchmark is a benchmark of its own). The structure is fixed by the data, never chosen by looking at
results (:func:`nest`). A problem's value is the mean of its runs (a rate: the share of its runs that hit).

The average answers one question: how a method does on these benchmarks, the problems of each being a sample of the
problems its subsets stand for. It is a weighted mean with weights fixed in advance by the numbers of problems alone:
benchmark b weighs w_b = sqrt(n_b) / sum sqrt(n_b) (n_b its problems in the average), and within a benchmark every
problem weighs the same, so the average is sum_b w_b ybar_b (Bankier's power allocation with power 1/2: between every
benchmark equal and every problem equal). The weights are the same for every method and every metric of one selection.
Its interval counts the sampling of problems within the subsets: the stratified variance with the subsets as strata
(Cochran 1977), Var = sum_b w_b^2 sum_h (n_h / n_b)^2 s_h^2 / n_h; a benchmark's single-problem subsets form one stratum
together (joining its largest other subset when they are one problem), a benchmark of one problem takes the pooled
within-subset variance, and t with the Welch-Satterthwaite degrees of freedom. A rate's interval is Korn and Graubard's
(1998) modified Clopper-Pearson interval on the same variance, as R survey's svyciprop computes it ("beta"). Ratios are
averaged in log2 (geometric means). Medians and distributions weigh every problem as the mean does (w_b / n_b), with
Woodruff's (1952) interval from the same stratified variance. Paired comparisons average per-problem differences the
same way, with the same weights. The main results use the square-root weights only; the same average with every
benchmark equal (q = 0) and every problem equal (q = 1) is a separate analysis of how much a result depends on the
weighting (``q``; srbf analyze --weighting-sensitivity).

docs/averaging.md has the formulas, the reasons, the evidence and the sources. results-site/explorer_v2.js implements
the same arithmetic step for step (the t distribution and the beta quantile below are the same continued fraction and
bisection); scripts/site_averaging.py loads this file for the site's scripts, and tests and the site suite check that
the page and this module agree. :func:`average` is the entry point from per-problem run values;
:func:`combine_nested` works from per-subset sums grouped by benchmark, :func:`combine` from per-set sums.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence, TypeVar

Q_DESIGN = 0.5            # the benchmark weights' power: w_b proportional to n_b ** Q_DESIGN
Q_SENSITIVITY = (0.0, 1.0)  # the same average with every benchmark equal and with every problem equal


# ---- the t distribution: regularised incomplete beta by its continued fraction ----------------------------------------
def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        dl = d * c
        h *= dl
        if abs(dl - 1.0) < 1e-15:
            break
    return h


def betai(a: float, b: float, x: float) -> float:
    """The regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    tail = 0.5 * betai(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t >= 0 else tail


def t_ppf(q: float, df: float) -> float:
    """The q-quantile of Student's t by bisection (q > 0.5)."""
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < q:
        hi *= 2.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        lo, hi = (mid, hi) if t_cdf(mid, df) < q else (lo, mid)
    return (lo + hi) / 2.0


def t_two_sided_p(t: float, df: float) -> float:
    return min(1.0, 2.0 * (1.0 - t_cdf(abs(t), df)))


# ---- one problem set ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SetStat:
    """A problem set (or a subset) at one budget: n problems with a value, the sum and the sum of squares of their
    values."""
    n: float
    s1: float
    s2: float

    @property
    def mean(self) -> float:
        return self.s1 / self.n

    @property
    def var(self) -> float | None:
        if self.n < 2:
            return None
        return max(0.0, (self.s2 - self.n * self.mean ** 2) / (self.n - 1))


def beta_ppf(q: float, a: float, b: float) -> float:
    """The q-quantile of Beta(a, b), by bisection on the regularised incomplete beta function."""
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if betai(a, b, mid) < q else (lo, mid)
    return 0.5 * (lo + hi)


# ---- the design-based average -------------------------------------------------------------------------------------------
def design_weights(sizes: Sequence[float], q: float = Q_DESIGN) -> list[float]:
    """The benchmark weights n_b ** q / sum n_b ** q for benchmarks of ``sizes`` problems (q = 1/2: square roots;
    q = 0: every benchmark equal; q = 1: every problem equal)."""
    r = [math.sqrt(n) if q == 0.5 else (1.0 if q == 0 else float(n) ** q) for n in sizes]
    total = sum(r)
    return [x / total for x in r]


@dataclass
class Combined:
    """The average and its 95 % interval, its standard error and degrees of freedom, the two-sided p-value of
    mu = 0 (for differences; None for a rate), each benchmark's weight, each subset's (per benchmark, summing to its
    benchmark's), the numbers of benchmarks, subsets and problems with a value, and the weights' power ``q``."""
    mu: float
    lo: float
    hi: float
    se: float
    df: float
    p: float | None
    weights: list[float]
    subset_weights: list[list[float]]
    S: int
    U: int
    n: float
    q: float = Q_DESIGN


def strata(group: Sequence[SetStat]) -> list[tuple[float, float, float]]:
    """A benchmark's strata, (problems, sum, sum of squares): its subsets of two or more problems, and its
    single-problem subsets together as one more (joining its largest other subset when they are one problem)."""
    out = [(s.n, s.s1, s.s2) for s in group if s.n >= 2]
    singles = [s for s in group if s.n < 2]
    if singles:
        merged = (float(sum(s.n for s in singles)), float(sum(s.s1 for s in singles)), float(sum(s.s2 for s in singles)))
        if merged[0] >= 2 or not out:
            out.append(merged)
        else:
            k = max(range(len(out)), key=lambda h: out[h][0])
            out[k] = (out[k][0] + merged[0], out[k][1] + merged[1], out[k][2] + merged[2])
    return out


def stratified(groups: Sequence[Sequence[SetStat]], w: Sequence[float]) -> tuple[float, float, int]:
    """The stratified variance of sum_b w_b ybar_b, its Welch-Satterthwaite degrees of freedom and the number of
    strata: per benchmark sum_h w_b^2 (n_h / n_b)^2 s_h^2 / n_h on n_h - 1 degrees of freedom (:func:`strata`); a
    benchmark of one problem w_b^2 times the pooled within-subset variance, sum (n - 1) s^2 / sum (n - 1) over every
    subset, on its sum (n - 1) degrees of freedom. Degrees of freedom sum (n - 1) where Welch-Satterthwaite's are
    undefined (a variance of 0), and at least 1. Without any subset of two problems the within-subset variance is
    unknown, and so is a one-problem benchmark's term: the variance is then infinite."""
    flat = [s for g in groups for s in g]
    dfp = float(sum(s.n - 1 for s in flat))
    ss = sum(max(0.0, s.s2 - s.s1 * s.s1 / s.n) for s in flat if s.n >= 2)
    pooled = ss / dfp if dfp > 0 else math.inf
    terms: list[float] = []
    dfs: list[float] = []
    H = 0
    for g, wb in zip(groups, w):
        nb = float(sum(s.n for s in g))
        if nb == 1:
            terms.append(wb ** 2 * pooled)
            dfs.append(dfp)
            H += 1
            continue
        for nh, s1, s2 in strata(g):
            var_h = max(0.0, s2 - s1 * s1 / nh) / (nh - 1)
            terms.append(wb ** 2 * (nh / nb) ** 2 * var_h / nh)
            dfs.append(nh - 1)
            H += 1
    var = sum(terms)
    if math.isinf(var):
        return var, 1.0, H
    den = sum(t * t / d for t, d in zip(terms, dfs) if t > 0 and d > 0)
    df = var * var / den if var > 0 and den > 0 else max(1.0, dfp)
    return var, max(1.0, df), H


def rate_interval(p: float, var: float, n: float, n_strata: int, kish: float) -> tuple[float, float]:
    """The 95 % interval of an averaged rate p with design variance ``var`` over ``n`` problems in ``n_strata``
    strata: Korn and Graubard's (1998) modified Clopper-Pearson interval as R survey's svyciprop computes it
    (method "beta"): the effective number of problems p (1 - p) / var, scaled by (t_{0.975, n - 1} /
    t_{0.975, n - n_strata})^2, in the Clopper-Pearson beta quantiles. Where the variance is 0 (p at 0 or 1, or no
    spread within any stratum) the effective number is Kish's from the problem weights, ``kish``."""
    neff = p * (1.0 - p) / var if var > 0 and 0.0 < p < 1.0 else kish
    if neff <= 0:   # an unknown variance: nothing is known
        return 0.0, 1.0
    neff *= (t_ppf(0.975, max(1.0, n - 1)) / t_ppf(0.975, max(1.0, n - n_strata))) ** 2
    lo = 0.0 if p <= 0.0 else beta_ppf(0.025, neff * p, neff * (1.0 - p) + 1.0)
    hi = 1.0 if p >= 1.0 else beta_ppf(0.975, neff * p + 1.0, neff * (1.0 - p))
    return lo, hi


def combine_nested(groups: Sequence[Sequence[SetStat]], scale: str = "normal", *, sizes: Sequence[float] | None = None,
                   q: float = Q_DESIGN) -> Combined | None:
    """The design-based average over benchmarks made of subsets: ``groups[b]`` holds the subsets of benchmark b,
    ``sizes[b]`` its number of problems in the average, which alone sets its weight (default: its problems with a
    value). mu = sum_b w_b ybar_b with w_b = sizes_b ** q / sum (:func:`design_weights`), ybar_b the mean of the
    benchmark's problems with a value; the interval from the stratified variance (:func:`stratified`), t on its
    Welch-Satterthwaite degrees of freedom, or for a rate (scale "rate") Korn and Graubard's (:func:`rate_interval`).
    A subset without problems is left out, and so is a benchmark without subsets (the others' weights are
    renormalised). None when nothing is left."""
    if scale not in ("normal", "rate"):
        raise ValueError(f"scale must be 'normal' or 'rate', not {scale!r}")
    kept = [(g2, sizes[b] if sizes is not None else None) for b, g in enumerate(groups)
            if (g2 := [s for s in g if s.n > 0])]
    if not kept:
        return None
    gs = [g for g, _ in kept]
    nbs = [float(sum(s.n for s in g)) for g in gs]
    w = design_weights([z if z is not None else nb for (_, z), nb in zip(kept, nbs)], q)
    mu = sum(wb * sum(s.s1 for s in g) / nb for wb, g, nb in zip(w, gs, nbs))
    var, df, H = stratified(gs, w)
    se = math.sqrt(var)
    n = float(sum(nbs))
    subset_w = [[wb * s.n / nb for s in g] for wb, g, nb in zip(w, gs, nbs)]
    if scale == "rate":
        mu = min(1.0, max(0.0, mu))
        lo, hi = rate_interval(mu, var, n, H, 1.0 / sum(wb * wb / nb for wb, nb in zip(w, nbs)))
        return Combined(mu, lo, hi, se, df, None, w, subset_w, len(gs), sum(len(g) for g in gs), n, q)
    half = t_ppf(0.975, df) * se
    p = (1.0 if math.isinf(se) else t_two_sided_p(mu / se, df)) if se > 0 else (0.0 if mu != 0 else 1.0)
    return Combined(mu, mu - half, mu + half, se, df, p, w, subset_w, len(gs), sum(len(g) for g in gs), n, q)


def combine(sets: Sequence[SetStat], scale: str = "normal", *, sizes: Sequence[float] | None = None,
            q: float = Q_DESIGN) -> Combined | None:
    """Combine problem sets, each a benchmark of one subset (:func:`combine_nested`)."""
    return combine_nested([[s] for s in sets], scale, sizes=sizes, q=q)


def holm(pvalues: Iterable[float]) -> list[float]:
    """Holm-adjusted p-values, in the input order."""
    ps = list(pvalues)
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def depends_on_weighting(results: Mapping[float, Sequence[tuple[float, bool]]]) -> list[bool]:
    """Which comparisons depend on the weighting: ``results[q]`` lists each comparison's (difference, significant)
    at the power q; a comparison whose sign of difference or significance is not the same at every q is marked."""
    rows = list(results.values())
    out = []
    for i in range(len(rows[0])):
        signs = {(r[i][0] > 0) - (r[i][0] < 0) for r in rows}
        sig = {bool(r[i][1]) for r in rows}
        out.append(len(signs) > 1 or len(sig) > 1)
    return out


# ---- benchmarks and their subsets: the problem sets -------------------------------------------------------------------
_T = TypeVar("_T")


def nest(problems: Mapping[str, Sequence[_T]], benchmarks: Mapping[str, str] | None = None,
         subsets: Mapping[str, Sequence[str | None]] | None = None) -> dict[str, dict[str, list[_T]]]:
    """The problems of each catalog placed in their benchmark and subset: {benchmark: {subset: problems}}.

    A catalog's benchmark is ``benchmarks[catalog]`` (a catalog it does not name is a benchmark of its own), and a
    problem's subset is ``subsets[catalog][i]`` for the catalog's i-th problem (the authors' part of the benchmark, or
    the part of it a catalog holds); a catalog ``subsets`` does not name, or a problem with an empty subset, is in the
    subset named after its catalog. Problems of one benchmark and one subset name are one subset, whichever catalog
    they are in. Keys in the order they first appear."""
    out: dict[str, dict[str, list[_T]]] = {}
    for catalog, values in problems.items():
        subs = out.setdefault((benchmarks or {}).get(catalog, catalog), {})
        labels = (subsets or {}).get(catalog)
        if labels is not None and len(labels) != len(values):
            raise ValueError(f"catalog {catalog!r}: {len(labels)} subsets for {len(values)} problems")
        for i, value in enumerate(values):
            label = labels[i] if labels is not None else None
            subs.setdefault(label if label else catalog, []).append(value)
    return out


def nest_sets(sets: Mapping[str, SetStat], benchmarks: Mapping[str, str] | None = None) -> list[list[SetStat]]:
    """Per-catalog summaries grouped by benchmark, each catalog a subset of it (for :func:`combine_nested`); a
    catalog ``benchmarks`` does not name is a benchmark of its own."""
    out: dict[str, list[SetStat]] = {}
    for catalog, st in sets.items():
        out.setdefault((benchmarks or {}).get(catalog, catalog), []).append(st)
    return list(out.values())


def by_benchmark(problems: Mapping[str, Sequence[_T]], benchmarks: Mapping[str, str]) -> dict[str, list[_T]]:
    """The problems of each catalog, merged into one list per benchmark (every problem in it once; a catalog
    ``benchmarks`` does not name is a benchmark of its own), keyed by benchmark in the order the benchmarks first
    appear: a benchmark's own value over all its problems. The averages nest instead (:func:`nest`)."""
    out: dict[str, list[_T]] = {}
    for catalog, values in problems.items():
        out.setdefault(benchmarks.get(catalog, catalog), []).extend(values)
    return out


def merge_sets(sets: Mapping[str, SetStat], benchmarks: Mapping[str, str]) -> dict[str, SetStat]:
    """Per-catalog summaries merged into one per benchmark, as :func:`by_benchmark` merges the problems: the counts,
    sums and sums of squares add up. A catalog ``benchmarks`` does not name is a benchmark of its own."""
    out: dict[str, SetStat] = {}
    for catalog, st in sets.items():
        name = benchmarks.get(catalog, catalog)
        prev = out.get(name)
        out[name] = st if prev is None else SetStat(prev.n + st.n, prev.s1 + st.s1, prev.s2 + st.s2)
    return out


# ---- averages from per-problem run values ----------------------------------------------------------------------------
KINDS = ("mean", "rate", "ratio", "median")


@dataclass(frozen=True)
class Average:
    """An average over benchmarks: the value and its 95 % interval over these benchmarks, the problems, benchmarks and
    subsets behind it, each benchmark's share of the weight and each subset's ({benchmark: {subset: share}}, summing
    to its benchmark's), and the weights' power ``q``."""
    value: float
    lo: float
    hi: float
    n_problems: int
    n_sets: int
    weights: dict[str, float]
    n_subsets: int = 0
    subset_weights: dict[str, dict[str, float]] = field(default_factory=dict)
    q: float = Q_DESIGN


def _number(v: object) -> float | None:
    """A run's value as a float; None when it has none (None or NaN)."""
    if v is None:
        return None
    x = float(v)  # type: ignore[arg-type]
    return None if math.isnan(x) else x


def problem_value(runs: Sequence[object], kind: str = "mean") -> float | None:
    """A problem's value from its runs' values. A rate: the share of runs that hit (a run without a value misses). Any
    other kind: the mean of the runs' finite values, in log2 for a ratio (0 is -inf there); None when none is finite."""
    if kind == "rate":
        return sum(1.0 if (x := _number(v)) is not None and x != 0 else 0.0 for v in runs) / len(runs) if runs else None
    vals = []
    for v in runs:
        x = _number(v)
        if x is not None and kind == "ratio":
            x = math.log2(x) if x > 0 else (-math.inf if x == 0 else None)
        if x is not None and math.isfinite(x):
            vals.append(x)
    return sum(vals) / len(vals) if vals else None


def _set_stats(problems: Mapping[str, Sequence[Sequence[object]]], kind: str) -> tuple[list[str], list[SetStat]]:
    names, stats = [], []
    for name, runs_of in problems.items():
        vals = [v for v in (problem_value(runs, kind) for runs in runs_of if len(runs)) if v is not None]
        if vals:
            names.append(name)
            stats.append(SetStat(len(vals), float(sum(vals)), float(sum(v * v for v in vals))))
    return names, stats


def _nested_stats(nested: Mapping[str, Mapping[str, Sequence[Sequence[object]]]], kind: str
                  ) -> tuple[list[tuple[str, list[str]]], list[list[SetStat]], list[float]]:
    """Each benchmark's subsets with a value: ([(benchmark, [subset, ...]), ...], [[SetStat, ...], ...], [problems,
    ...]); a benchmark's problems are all its problems with a run, with a value or not (they alone set its weight)."""
    names, groups, sizes = [], [], []
    for bench, subs in nested.items():
        sub_names, stats = _set_stats(subs, kind)
        if stats:
            names.append((bench, sub_names))
            groups.append(stats)
            sizes.append(float(sum(1 for runs_of in subs.values() for runs in runs_of if len(runs))))
    return names, groups, sizes


def _weighted_quantile(points: Sequence[tuple[float, float]], q: float) -> float:
    """The smallest value whose cumulative weight reaches q of the total (points sorted by value)."""
    total = sum(w for _, w in points)
    cum = 0.0
    for x, w in points:
        cum += w
        if cum >= q * total - 1e-12 * total:
            return x
    return points[-1][0]


def _median(nested: Mapping[str, Mapping[str, Sequence[Sequence[object]]]], q: float = Q_DESIGN) -> Average | None:
    """The median over benchmarks > subsets: benchmark b weighs w_b as in the mean (its problems, with a value or not,
    set it) and its problems with a value share it equally, each problem's weight shared by its runs; non-finite values
    count at their end of the scale. The interval is Woodruff's (1952): the share of weight at or below the median is
    averaged like any value (each problem's share of runs at or below it, a subset taken as that many problems at its
    share), its interval from the stratified variance with t on its degrees of freedom, and read back through the
    weighted distribution."""
    benches: list[tuple[str, float, list[tuple[str, int, list[tuple[float, float]]]]]] = []
    for bench, subs in nested.items():
        units = []
        size = 0
        for sub, runs_of in subs.items():
            pts: list[tuple[float, float]] = []
            n = 0
            for runs in runs_of:
                if len(runs):
                    size += 1
                vals = [x for x in (_number(v) for v in runs) if x is not None]
                if vals:
                    n += 1
                    pts += [(x, 1.0 / len(vals)) for x in vals]
            if n:
                units.append((sub, n, pts))
        if units:
            benches.append((bench, float(size), units))
    if not benches:
        return None
    w = design_weights([size for _, size, _ in benches], q)
    nbs = [float(sum(n for _, n, _ in units)) for _, _, units in benches]
    points = sorted((x, wb / nb * pw) for (_, _, units), wb, nb in zip(benches, w, nbs) for (_, _, pts) in units
                    for x, pw in pts)
    med = _weighted_quantile(points, 0.5)
    shares = []
    for _, _, units in benches:
        g = []
        for _, n, pts in units:
            p = min(1.0, sum(pw for x, pw in pts if x <= med) / n)
            g.append(SetStat(n, p * n, p * n))
        shares.append(g)
    var, df, _ = stratified(shares, w)
    half = t_ppf(0.975, df) * math.sqrt(var)
    lo = _weighted_quantile(points, max(0.0, 0.5 - half))
    hi = _weighted_quantile(points, min(1.0, 0.5 + half))
    return Average(med, lo, hi, int(sum(nbs)), len(benches), {b: wb for (b, _, _), wb in zip(benches, w)},
                   sum(len(units) for _, _, units in benches),
                   {b: {s: wb * n / nb for s, n, _ in units} for (b, _, units), wb, nb in zip(benches, w, nbs)}, q)


def average(problems: Mapping[str, Sequence[Sequence[object]]], kind: str = "mean", *,
            benchmarks: Mapping[str, str] | None = None,
            subsets: Mapping[str, Sequence[str | None]] | None = None, q: float = Q_DESIGN) -> Average | None:
    """The average over benchmarks of per-problem run values: ``problems[catalog]`` lists, for each problem of the
    catalog, the values of its runs. ``benchmarks`` ({catalog: benchmark}) names each catalog's benchmark (a catalog it
    does not name is a benchmark of its own), and ``subsets`` ({catalog: [subset of each problem]}) each problem's
    subset within it (by default its catalog): benchmarks > subsets > problems (:func:`nest`), averaged by the
    design-based average (:func:`combine_nested`): benchmark weights sqrt(n_b) (``q`` = 0: every benchmark equal,
    1: every problem equal), every problem of a benchmark equal. The weights are keyed by benchmark, the subset
    weights by benchmark and subset. ``kind``:

    * ``"mean"``: the mean (a problem's value is the mean of its runs' finite values; problems without one are left
      out, and a benchmark's mean is over its problems with a value);
    * ``"rate"``: the averaged share of runs that hit, with Korn and Graubard's interval;
    * ``"ratio"``: the mean in log2, shown back on the ratio's scale (a geometric mean);
    * ``"median"``: the weighted median with Woodruff's interval.

    None when nothing has a value."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    nested = nest(problems, benchmarks, subsets)
    if kind == "median":
        return _median(nested, q)
    names, groups, sizes = _nested_stats(nested, kind)
    if not groups:
        return None
    c = combine_nested(groups, "rate" if kind == "rate" else "normal", sizes=sizes, q=q)
    assert c is not None
    back = (lambda x: 2.0 ** x) if kind == "ratio" else (lambda x: x)
    return Average(back(c.mu), back(c.lo), back(c.hi), int(sum(s.n for g in groups for s in g)), len(groups),
                   {b: w for (b, _), w in zip(names, c.weights)}, sum(len(g) for g in groups),
                   {b: dict(zip(subs, ws)) for (b, subs), ws in zip(names, c.subset_weights)}, q)
