"""The weights' power, swept as a test: srbf weighs a benchmark of n problems in proportion to n ** q with q = 1/2.
This study tests that choice; it does not make it. Research only: nothing here is used by the package.

WHY q = 1/2 (the argument, fixed before this study)

  srbf's average is theta = sum_b w_b ybar_b, ybar_b the mean of benchmark b's n_b problems, and its sampling variance
  is sum_b w_b^2 sigma_b^2 / n_b (benchmarks independent; strata leave the term sigma_b^2 / n_b when the spread is the
  same in each). With w_b proportional to n_b ** q, benchmark b contributes a share proportional to
  n_b ** (2q - 1) sigma_b^2. At q = 1/2 every benchmark of equal spread contributes the same share of the
  uncertainty, and that is the only power that does: below it the smallest benchmarks dominate the noise (q = 0,
  every benchmark equal: a benchmark of 1 problem adds as much variance as 3,000 problems of another), above it the
  largest dominate the estimate (q = 1, every problem equal: one benchmark of 3,007 of the 14,261 problems carries a
  fifth of the result). With the four problem types (srbf's default, split rule "total") the shares are equal within
  each type; the types themselves weigh 1/4 each by a separate ruling.

PRE-REGISTRATION (2026-12-17, committed and pushed before any run of this study's seed)

What is tested: srbf.aggregate.combine_nested itself, the function srbf and its results site average with, called
  with q in QS = 0, 0.05, ..., 1 (21 values) and two schemes:
    T4b  the four problem types, 1/4 each; within a type, the part of benchmark b holding n_bt of its n_b problems
         weighs n_bt * n_b ** (q - 1) (split "total"); at q = 1/2 srbf's default average.
    G    no types: w_b proportional to n_b ** q (srbf's average when no types are given).
  The target of each (scheme, q) is its own: the same weights applied to the true means, taken from the weights
  combine_nested returns (Combined.subset_weights), so the study never re-implements a weight.
  One substitution, for speed only: in this study's processes srbf.aggregate.t_ppf and t_two_sided_p (bisection on
  a continued fraction, 58 % of the time per call) are replaced by scipy.stats.t; the gate below must show that
  both agree to 1e-9 relative over degrees of freedom 1 to 1e6 and that whole tasks give identical integer counts
  either way. Rates keep srbf's own beta quantiles.
Cells (K = 210 per scheme and q):
  synthetic  4 structures x (5 spreads x 4 kinds of within-subset spread + 5 spreads with size-correlated benchmark
             means, gamma 0.5) = 100 settings, in designs "cond" (10 draws of the benchmark and subset means x 200
             redraws of the problems) and "pop" (2,000 replicates, everything drawn anew): 200 cells. The truth
             generator is scripts/averaging_frameworks.py's (_truth). Structures:
               current  Release 2026-12 as symbolic-data v0.20.0 types it (tools/catalog_build/tags/
                        problem_types_release.json, sha256 below): 14,261 problems, 112 benchmarks, 196 subsets, 28
                        benchmarks split across types; its real types.
               release, small, tiny  scripts/averaging_frameworks.py's structures (145 benchmarks of 255 subsets;
                        29 of 38; 145 of 255 with mostly 1 to 4 problems per subset), one type per benchmark in the
                        release's proportions (scripts/averaging_types_b.py's synthetic_labels).
  plasmode   (Franklin et al. 2014) the current structure with values resampled from the public 2026-09 per-problem
             values, as scripts/averaging_types_b.py does it: T8-120M at its largest budget, log10 FVU, token F1, the
             real paired difference T8-120M minus PySR, a null difference (two independent draws from one pool) and
             symbolic recovery (a rate); each (benchmark, type) given one 2026-09 catalog of its type (all 29 when
             2026-09 has none of that type), fixed in "cond" (10 draws x 200), drawn anew in "pop": 10 cells.
  R = 2,000 per cell. Seed SEED = 20261217 (new); the gate and the timing pilot use seed 0 and report no coverage.
Criteria per (scheme, q), as the earlier studies' (a)-(c), with (b)'s limit now a binomial quantile:
  floor = 0.95 - 2 sqrt(0.95 x 0.05 / R) (0.9403 at R = 2,000); a cell's coverage of its target is c, its MC SE
  sqrt(c (1 - c) / R).
  (a) no cell below the floor by more than 2 of its own MC SE;
  (b) the number of cells below the floor at most the 95 % quantile of Binomial(K, p), p the chance that a cell of
      exact 95 % coverage falls below the floor (P(Binomial(R, 0.95) < R x floor));
  (c) the plasmode null's share of intervals excluding 0 at most 0.05 + 2 sqrt(0.05 x 0.95 / R) (0.0597) in each
      design.
  A (scheme, q) passes when (a), (b) and (c) hold.
Predictions (the test):
  P1  T4b at q = 1/2 passes. This is the claim under test; G at q = 1/2 is reported beside it.
  P2  T4b at q = 0 fails at least one criterion (equal benchmark weights do not hold their intervals).
  If P1 fails, srbf's q stays 1/2 until the owner decides; the report names the criterion and the cells. The sweep
  never selects a q: whichever q pass, q = 1/2 rests on the argument above.
Reported beside the test (no criterion): the passing q of each scheme; per q the coverage range, the cells below
  the floor, mean interval width relative to q = 1/2, bias, RMSE, the mean Welch-Satterthwaite degrees of freedom,
  the null's and the real difference's share of intervals excluding 0; on the current structure each q's largest
  benchmark weight, Kish effective number of benchmarks 1 / sum w_b^2, and, for equal spread, every benchmark's
  share of the variance (largest share, effective number 1 / sum v_b^2); on the public 2026-09 data the slope of
  log within-set variance on log set size (for each method at its largest complete budget and each mean metric; a
  slope beta moves the equal-share power to (1 - beta) / 2), and the rankings and significant pairs at 10 s per
  problem under every q against q = 1/2 (Kendall tau; pairs that change significance).

usage: python scripts/averaging_power_sweep.py gate --rows ROWS
       python scripts/averaging_power_sweep.py time --rows ROWS
       python scripts/averaging_power_sweep.py {synthetic,plasmode} OUT.jsonl --rows ROWS [--workers K]
       python scripts/averaging_power_sweep.py {weights,public} OUT.json --rows ROWS
       python scripts/averaging_power_sweep.py report OUT.md --synthetic S.jsonl --plasmode P.jsonl --weights W.json
                                               --public U.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import itertools
import json
import math
import multiprocessing
import os
import sys
import time
from typing import Any

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))   # this checkout's srbf
sys.path.insert(0, HERE)
from srbf import aggregate as ag  # noqa: E402
import averaging_frameworks as fw  # noqa: E402
import averaging_types_b as tb  # noqa: E402

SEED = 20261217
QS = tuple(round(0.05 * k, 2) for k in range(21))
SCHEMES = ("T4b", "G")
KINDS = ("current", "release", "small", "tiny")
DESIGNS = ("cond", "pop")
DRAWS, REPS = 10, 200
R_CELL = DRAWS * REPS
FIELDS = ("hit", "width", "bias", "sq", "excl", "df")
PLASMODE_METRICS = tb.PLASMODE_METRICS
ROWS_SHA256 = "2574aaa2e5496f076c46773c51ae3f35e5b8d769845ecf0eec252dfb4d2dd412"   # symbolic-data v0.20.0's file
STALL_SECONDS = 1800   # no task finished for this long: the run stops (a task takes about a minute)
_EXACT_T = (ag.t_ppf, ag.t_two_sided_p)


def fast_t(on: bool = True) -> None:
    """srbf.aggregate's t quantile and p-value from scipy.stats.t (on) or srbf's own (off); see the gate."""
    if on:
        ag.t_ppf = lambda q, df: float(stats.t.ppf(q, df))
        ag.t_two_sided_p = lambda t, df: min(1.0, float(2.0 * stats.t.sf(abs(t), df)))
    else:
        ag.t_ppf, ag.t_two_sided_p = _EXACT_T


# ---- structures --------------------------------------------------------------------------------------------------------
def load_rows(path: str) -> list[dict[str, Any]]:
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if digest != ROWS_SHA256:
        raise SystemExit(f"{path}: sha256 {digest}, not symbolic-data v0.20.0's problem_types_release.json")
    return tb.load_labels(path)


class Structure:
    """Problems (benchmark, subset, type) as combine_nested receives them. T4b's parts are (benchmark, subset, type),
    "fine" parts, with their types; G's are (benchmark, subset), a subset's types merged (srbf's untyped average)."""

    def __init__(self, bench: list[Any], subset: list[Any], ptype: list[str]) -> None:
        b_ix: dict[Any, int] = {}
        g_ix: dict[Any, int] = {}
        f_ix: dict[Any, int] = {}
        fine_b: list[int] = []
        fine_g: list[int] = []
        fine_t: list[str] = []
        g_b: list[int] = []
        self.fine_of = np.empty(len(bench), int)
        for i, (b, s, t) in enumerate(zip(bench, subset, ptype)):
            bi = b_ix.setdefault(b, len(b_ix))
            gk = g_ix.setdefault((b, s), len(g_ix))
            if gk == len(g_b):
                g_b.append(bi)
            fk = f_ix.setdefault((b, s, t), len(f_ix))
            if fk == len(fine_b):
                fine_b.append(bi)
                fine_g.append(gk)
                fine_t.append(t)
            self.fine_of[i] = fk
        self.N, self.B, self.nf, self.ng = len(bench), len(b_ix), len(fine_b), len(g_b)
        self.fine_n = np.bincount(self.fine_of, minlength=self.nf).astype(float)
        self.fine_b = np.array(fine_b)
        self.fine_g = np.array(fine_g)
        self.fine_t = fine_t
        self.g_n = np.bincount(self.fine_g, self.fine_n, minlength=self.ng)
        self.g_b = np.array(g_b)
        self.fine_by_b = [np.nonzero(self.fine_b == b)[0] for b in range(self.B)]
        self.g_by_b = [np.nonzero(self.g_b == b)[0] for b in range(self.B)]
        self.types = [[fine_t[k] for k in ks] for ks in self.fine_by_b]
        self.fine_flat = np.concatenate(self.fine_by_b)
        self.g_flat = np.concatenate(self.g_by_b)
        self.bench_n = np.array([self.fine_n[ks].sum() for ks in self.fine_by_b])

    def truth_sizes(self) -> list[list[int]]:
        return [[int(self.fine_n[k]) for k in ks] for ks in self.fine_by_b]

    def unflatten(self, per_b: list[list[float]]) -> np.ndarray:
        out = np.empty(self.nf)
        for ks, vals in zip(self.fine_by_b, per_b):
            out[ks] = vals
        return out

    def groups(self, s1: np.ndarray, s2: np.ndarray) -> tuple[list[list[ag.SetStat]], list[list[ag.SetStat]]]:
        T = [[ag.SetStat(float(self.fine_n[k]), float(s1[k]), float(s2[k])) for k in ks] for ks in self.fine_by_b]
        g1 = np.bincount(self.fine_g, s1, minlength=self.ng)
        g2 = np.bincount(self.fine_g, s2, minlength=self.ng)
        G = [[ag.SetStat(float(self.g_n[k]), float(g1[k]), float(g2[k])) for k in ks] for ks in self.g_by_b]
        return T, G


_STRUCTURES: dict[tuple[str, str], Structure] = {}


def structure(kind: str, rows: str) -> Structure:
    key = (kind, rows)
    if key not in _STRUCTURES:
        if kind == "current":
            r = load_rows(rows)
            _STRUCTURES[key] = Structure([x["benchmark"] for x in r], [x["subset"] for x in r], [x["type"] for x in r])
        else:
            sizes = fw.structure(kind)
            labels = tb.synthetic_labels(kind)
            bench, subset, ptype = [], [], []
            for b, (g, (t, _)) in enumerate(zip(sizes, labels)):
                for s, n in enumerate(g):
                    bench += [b] * n
                    subset += [s] * n
                    ptype += [t] * n
            _STRUCTURES[key] = Structure(bench, subset, ptype)
    return _STRUCTURES[key]


# ---- one replicate: every scheme and q ---------------------------------------------------------------------------------
def score(S: Structure, T: list[Any], G: list[Any], mu_fine: np.ndarray, rate: bool, acc: np.ndarray) -> None:
    """combine_nested at every (scheme, q) on one replicate; acc[scheme, q] += (hit, width, bias, sq, excl, df)."""
    mu_g = np.bincount(S.fine_g, mu_fine * S.fine_n, minlength=S.ng) / S.g_n
    scale = "rate" if rate else "normal"
    for j, q in enumerate(QS):
        for i, (groups, types, mu_parts, flat) in enumerate(((T, S.types, mu_fine, S.fine_flat), (G, None, mu_g, S.g_flat))):
            c = ag.combine_nested(groups, scale, q=q, types=types)
            w = np.fromiter(itertools.chain.from_iterable(c.subset_weights), float, flat.size)
            target = float(w @ mu_parts[flat])
            a = acc[i, j]
            a[0] += c.lo <= target <= c.hi
            a[1] += c.hi - c.lo
            a[2] += c.mu - target
            a[3] += (c.mu - target) ** 2
            a[4] += c.lo > 0 or c.hi < 0
            a[5] += c.df


def synthetic_task(args: tuple[Any, ...]) -> dict[str, Any]:
    design, kind, tbv, ts, sd_kind, gamma, draw, reps, seed, rows, exact = args
    fast_t(not exact)
    S = structure(kind, rows)
    sizes = S.truth_sizes()
    rng = np.random.default_rng([seed, 2, DESIGNS.index(design), KINDS.index(kind), fw.SPREADS.index((tbv, ts)),
                                 fw.SDS.index(sd_kind), int(gamma > 0), draw])
    fixed = fw._truth(sizes, tbv, ts, sd_kind, gamma, rng) if design == "cond" else None
    acc = np.zeros((len(SCHEMES), len(QS), len(FIELDS)))
    for _ in range(reps):
        mus, sds = fixed if fixed is not None else fw._truth(sizes, tbv, ts, sd_kind, gamma, rng)
        mu_fine, sd_fine = S.unflatten(mus), S.unflatten(sds)
        y = mu_fine[S.fine_of] + sd_fine[S.fine_of] * rng.standard_normal(S.N)
        T, G = S.groups(np.bincount(S.fine_of, y, minlength=S.nf), np.bincount(S.fine_of, y * y, minlength=S.nf))
        score(S, T, G, mu_fine, False, acc)
    return {"design": design, "kind": kind, "tau_B": tbv, "tau_S": ts, "sd": sd_kind, "gamma": gamma, "draw": draw,
            "R": reps, "acc": acc.tolist()}


_POOLS: dict[Any, Any] = {}


def plasmode_setup(rows: str) -> tuple[np.ndarray, list[list[int]]]:
    """Each fine part's slot (benchmark, type) and each slot's eligible 2026-09 catalogs (same type, else all)."""
    S = structure("current", rows)
    types = tb.catalog_types(rows)
    cats = [c["key"] for c in fw.release_payload()["catalogs"]]
    by_type = {t: [i for i, c in enumerate(cats) if types[c][0] == t] for t in tb.ORIGINS}
    slot_ix: dict[tuple[int, str], int] = {}
    slot_of = np.array([slot_ix.setdefault((int(b), t), len(slot_ix)) for b, t in zip(S.fine_b, S.fine_t)])
    return slot_of, [by_type[t] or list(range(len(cats))) for (_, t) in slot_ix]


def plasmode_task(args: tuple[Any, ...]) -> dict[str, Any]:
    metric, design, draw, reps, seed, rows, exact = args
    fast_t(not exact)
    S = structure("current", rows)
    if ("setup", rows) not in _POOLS:
        _POOLS[("setup", rows)] = plasmode_setup(rows)
    slot_of, eligible = _POOLS[("setup", rows)]
    if metric not in _POOLS:
        _POOLS[metric] = tb.plasmode_pools(metric)
    pools = _POOLS[metric]
    means = np.array([0.0 if metric == "null" else float(p.mean()) for p in pools])
    rng = np.random.default_rng([seed, 7, PLASMODE_METRICS.index(metric), DESIGNS.index(design), draw])
    sizes = S.fine_n.astype(int)

    def assign() -> np.ndarray:
        return np.array([e[rng.integers(len(e))] for e in eligible])

    fixed = assign() if design == "cond" else None
    acc = np.zeros((len(SCHEMES), len(QS), len(FIELDS)))
    for _ in range(reps):
        a = fixed if fixed is not None else assign()
        s1, s2 = np.empty(S.nf), np.empty(S.nf)
        for k in range(S.nf):
            pool = pools[a[slot_of[k]]]
            y = pool[rng.integers(pool.size, size=sizes[k])]
            if metric == "null":
                y = y - pool[rng.integers(pool.size, size=sizes[k])]
            s1[k], s2[k] = y.sum(), (y * y).sum()
        T, G = S.groups(s1, s2)
        score(S, T, G, means[a[slot_of]], metric == "symbolic_recovery", acc)
    return {"metric": metric, "design": design, "draw": draw, "R": reps, "acc": acc.tolist()}


def tasks(what: str, reps: int, seed: int, rows: str, exact: bool = False) -> list[tuple[Any, ...]]:
    if what == "synthetic":
        out: list[tuple[Any, ...]] = [(d, k, tbv, ts, sd, 0.0, dr, reps, seed, rows, exact) for d in DESIGNS for k in KINDS
                                      for tbv, ts in fw.SPREADS for sd in fw.SDS for dr in range(DRAWS)]
        return out + [(d, k, tbv, ts, "equal", fw.GAMMA, dr, reps, seed, rows, exact) for d in DESIGNS for k in KINDS
                      for tbv, ts in fw.SPREADS for dr in range(DRAWS)]
    return [(m, d, dr, reps, seed, rows, exact) for m in PLASMODE_METRICS for d in DESIGNS for dr in range(DRAWS)]


def result_key(r: dict[str, Any]) -> str:
    if "metric" in r:
        return json.dumps([r["metric"], r["design"], r["draw"]])
    return json.dumps([r["design"], r["kind"], r["tau_B"], r["tau_S"], r["sd"], r["gamma"], r["draw"], r["R"]])


def run(what: str, out: str, workers: int, rows: str) -> None:
    """Every task of ``what`` at the study's seed, each finished task one line of ``out`` (resumed from it); stops
    with an alarm when no task finishes for STALL_SECONDS."""
    todo = tasks(what, REPS, SEED, rows)
    keys = {}
    for t in todo:
        r = ({"metric": t[0], "design": t[1], "draw": t[2]} if what == "plasmode" else
             {"design": t[0], "kind": t[1], "tau_B": t[2], "tau_S": t[3], "sd": t[4], "gamma": t[5], "draw": t[6], "R": t[7]})
        keys[result_key(r)] = t
    done = set()
    if os.path.exists(out):
        for line in open(out):
            done.add(result_key(json.loads(line)))
    todo = [t for k, t in keys.items() if k not in done]
    print(f"{what}: {len(keys)} tasks, {len(done)} done, {len(todo)} to run, {workers} workers", flush=True)
    if not todo:
        return
    fn = synthetic_task if what == "synthetic" else plasmode_task
    t0 = time.time()
    with multiprocessing.Pool(workers) as pool, open(out, "a") as fh:
        it = pool.imap_unordered(fn, todo)
        for i in range(len(todo)):
            try:
                r = it.next(timeout=STALL_SECONDS)
            except multiprocessing.TimeoutError:
                print(f"STALL ALARM: no task finished for {STALL_SECONDS} s after {i} of {len(todo)}", flush=True)
                pool.terminate()
                raise SystemExit(3)
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            el = time.time() - t0
            print(f"{i + 1}/{len(todo)} {el:.0f} s, about {el / (i + 1) * (len(todo) - i - 1):.0f} s to go", flush=True)


# ---- the gate (seed 0; no coverage) ------------------------------------------------------------------------------------
def gate(rows: str) -> None:
    """Fails (exit 1) unless (1) with every problem at its true mean score() finds every (structure, scheme, q)
    estimate equal to its target, (2) T4b gives each type 1/4 and G at q = 0 and 1 gives equal and proportional benchmark weights, (3)
    scipy's t agrees with srbf's to 1e-9 relative, and (4) tasks give identical integer counts with either t."""
    bad: list[str] = []
    rng = np.random.default_rng(0)
    for kind in KINDS:
        S = structure(kind, rows)
        mu = rng.normal(0.0, 1.0, S.nf)
        T, G = S.groups(mu * S.fine_n, mu * mu * S.fine_n)
        acc = np.zeros((len(SCHEMES), len(QS), len(FIELDS)))
        score(S, T, G, mu, False, acc)                      # the study's own scoring, every problem at its true mean
        for i, name in enumerate(SCHEMES):
            for j, q in enumerate(QS):
                if abs(acc[i, j, 2]) > 1e-12:                 # (widths need not vanish: merged one-problem strata)
                    bad.append(f"(1) {kind} {name} q={q}: estimate - target {acc[i, j, 2]!r}")
        for q in QS:
            for name, groups, types, flat in (("T4b", T, S.types, S.fine_flat), ("G", G, None, S.g_flat)):
                c = ag.combine_nested(groups, q=q, types=types)
                w = np.fromiter(itertools.chain.from_iterable(c.subset_weights), float, flat.size)
                if abs(w.sum() - 1) > 1e-12:
                    bad.append(f"(2) {kind} {name} q={q}: weights sum to {w.sum()!r}")
                if name == "T4b":
                    by_t: dict[str, float] = collections.defaultdict(float)
                    for wk, k in zip(w, S.fine_flat):
                        by_t[S.fine_t[k]] += wk
                    if any(abs(v - 1 / len(by_t)) > 1e-12 for v in by_t.values()):
                        bad.append(f"(2) {kind} T4b q={q}: type weights {dict(by_t)}")
                elif q in (0.0, 1.0):
                    want = np.full(S.B, 1 / S.B) if q == 0 else S.bench_n / S.bench_n.sum()
                    if np.abs(np.array(c.weights) - want).max() > 1e-12:
                        bad.append(f"(2) {kind} G q={q}: benchmark weights not {'equal' if q == 0 else 'proportional'}")
    dfs = np.concatenate([[1, 1.5, 2, 3, 5, 10, 30, 70, 100, 300, 1e3, 1e4, 1e5, 1e6], 10 ** rng.uniform(0, 6, 300)])
    fast_t(True)                                           # the substitution as installed in the study's processes
    worst = max(abs(ag.t_ppf(0.975, d) - _EXACT_T[0](0.975, d)) / _EXACT_T[0](0.975, d) for d in dfs)
    worst_p = max(abs(ag.t_two_sided_p(t, d) - _EXACT_T[1](t, d)) for d in dfs[::10] for t in (0.1, 1.0, 1.96, 3.0, 6.0))
    fast_t(False)
    print(f"(3) t quantile: worst relative difference {worst:.2e}; p-value worst absolute difference {worst_p:.2e}")
    if worst > 1e-9 or worst_p > 1e-9:
        bad.append(f"(3) t quantile {worst:.2e} or p-value {worst_p:.2e} above 1e-9")
    sample = [t for t in tasks("synthetic", 5, 0, rows) if t[6] == 0 and t[4] in ("equal", "lognormal-1") and t[5] == 0.0][::7]
    sample += [t for t in tasks("plasmode", 3, 0, rows) if t[2] == 0 and t[0] in ("diff", "symbolic_recovery")]
    for t in sample:
        fn = synthetic_task if len(t) == 11 else plasmode_task
        a = np.array(fn(t[:-1] + (False,))["acc"])
        b = np.array(fn(t[:-1] + (True,))["acc"])
        if not (np.array_equal(a[..., [0, 4]], b[..., [0, 4]]) and np.allclose(a, b, rtol=1e-9, atol=1e-12)):
            bad.append(f"(4) {t[:7]}: counts or sums differ between scipy's t and srbf's")
    fast_t(False)
    print(f"(4) {len(sample)} tasks compared with either t")
    for b in bad[:20]:
        print("FAIL", b)
    print("GATE", "FAIL" if bad else "PASS", f"({len(bad)} failures)")
    if bad:
        raise SystemExit(1)


def timing(rows: str) -> None:
    """Seconds per replicate (both schemes, every q) for each structure and the plasmode, seed 0, after one warm-up
    call (structures and pools built once per process), and the cost of the study's cells at that rate. Prints no
    coverage."""
    per: dict[str, float] = {}
    for kind in KINDS:
        t = ("cond", kind, 1.0, 1.0, "equal", 0.0, 0, 1, 0, rows, False)
        synthetic_task(t)
        t0 = time.perf_counter()
        synthetic_task(t[:7] + (8,) + t[8:])
        per[kind] = (time.perf_counter() - t0) / 8
    for name, metric in (("plasmode", "log10_fvu_val"), ("plasmode-rate", "symbolic_recovery")):
        plasmode_task((metric, "pop", 0, 1, 0, rows, False))
        t0 = time.perf_counter()
        plasmode_task((metric, "pop", 0, 4, 0, rows, False))
        per[name] = (time.perf_counter() - t0) / 4
    cells = {k: 2 * 25 for k in KINDS} | {"plasmode": 8, "plasmode-rate": 2}
    total = sum(per[k] * cells[k] * R_CELL for k in per)
    for k, v in per.items():
        print(f"{k}: {v:.3f} s per replicate, {cells[k]} cells x {R_CELL} = {v * cells[k] * R_CELL / 3600:.2f} CPU-h")
    print(f"total {total / 3600:.2f} CPU-h at the load of this run (os.getloadavg {os.getloadavg()[0]:.1f})")


# ---- deterministic weights of the current structure ---------------------------------------------------------------------
def weights(rows: str) -> dict[str, Any]:
    """Per scheme and q on the current structure: benchmark weights' largest and Kish effective number, and with
    equal spread every benchmark's share of the variance (sum over its units of W_u^2 / n_u)."""
    S = structure("current", rows)
    z = np.zeros(S.nf)
    T, G = S.groups(z, z)
    out: dict[str, Any] = {}
    for name, groups, types, flat, n_parts in (("T4b", T, S.types, S.fine_flat, S.fine_n), ("G", G, None, S.g_flat, S.g_n)):
        out[name] = {}
        for q in QS:
            c = ag.combine_nested(groups, q=q, types=types)
            wb = np.array(c.weights)
            wpart = np.fromiter(itertools.chain.from_iterable(c.subset_weights), float, flat.size)
            unit: dict[tuple[int, str], list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
            for wk, k in zip(wpart, flat):
                b = int(S.fine_b[k]) if name == "T4b" else int(S.g_b[k])
                u = (b, S.fine_t[k] if name == "T4b" else "-")
                unit[u][0] += wk
                unit[u][1] += n_parts[k]
            v = np.zeros(S.B)
            for (b, _), (wu, nu) in unit.items():
                v[b] += wu * wu / nu
            v /= v.sum()
            order = np.sort(wb)[::-1]
            out[name][str(q)] = {"max_weight": float(wb.max()), "kish": float(1 / (wb ** 2).sum()),
                                 "benchmarks_for_half": int(np.searchsorted(np.cumsum(order), 0.5) + 1),
                                 "max_variance_share": float(v.max()), "variance_share_neff": float(1 / (v ** 2).sum()),
                                 "variance_share_max_over_min": float(v.max() / v.min())}
    return out


# ---- the public 2026-09 data ---------------------------------------------------------------------------------------------
def public(rows: str) -> dict[str, Any]:
    """(i) slope of log within-set variance on log set size per method and mean metric; (ii) rankings and significant
    pairs at 10 s per problem under every (scheme, q) against q = 1/2."""
    P = fw.release_payload()
    cats = [c["key"] for c in P["catalogs"]]
    laws = {c["key"]: int(c["laws"]) for c in P["catalogs"]}
    types = tb.catalog_types(rows)
    rr = tb.release_rows(rows)
    bench_of = dict(zip(rr["catalog"], rr["bench"]))
    benches = list(dict.fromkeys(bench_of.get(c, c) for c in cats))
    members = [[c for c in cats if bench_of.get(c, c) == b] for b in benches]

    def avg(scheme: str, q: float, by_cat: dict[str, ag.SetStat], rate: bool) -> Any:
        groups = [[by_cat[c] for c in m] for m in members]
        sizes = [[float(laws[c]) for c in m] for m in members]
        typ = [[types[c][0] for c in m] for m in members] if scheme == "T4b" else None
        return ag.combine_nested(groups, "rate" if rate else "normal", q=q, types=typ, part_sizes=sizes)

    metrics = [m for m in P["metrics"] if m.get("kind") in ("cont", "rate") and not m.get("median_via")]
    slopes: list[dict[str, Any]] = []
    values: dict[tuple[str, str, str], dict[str, float]] = collections.defaultdict(dict)
    for method, cs in P["cells"].items():
        full = [r for r in {r for c in cs.values() for r in c} if all(cs.get(c, {}).get(r, {}).get("state") == "complete" for c in cats)]
        if not full:
            continue
        r = max(full, key=int)
        for m in metrics:
            k, rate = m["key"], m["kind"] == "rate"
            sts = {}
            for c in cats:
                t = cs[c][r]["m"].get(k)
                sts[c] = ag.SetStat(0, 0.0, 0.0) if not t else (ag.SetStat(t[0], t[1], t[2]) if rate else ag.SetStat(t[1], t[2], t[3]))
            if sum(st.n > 0 for st in sts.values()) < 2:
                continue
            if not rate:
                pts = [(math.log(st.n), math.log(st.var)) for st in sts.values() if st.n >= 3 and st.var and st.var > 0]
                if len(pts) >= 8:
                    x, y = np.array(pts).T
                    beta = float(np.polyfit(x, y, 1)[0])
                    slopes.append({"method": method, "metric": k, "sets": len(pts), "beta": beta, "q_equal_share": (1 - beta) / 2})
            for s in SCHEMES:
                for q in QS:
                    c_ = avg(s, q, sts, rate)
                    if c_ is not None:
                        values[(k, s, str(q))][method] = c_.mu
    order: dict[str, Any] = {}
    for s in SCHEMES:
        for q in QS:
            taus = []
            for k in {k for (k, s2, _) in values if s2 == s}:
                ref, cur = values[(k, s, "0.5")], values[(k, s, str(q))]
                ms = sorted(set(ref) & set(cur))
                if len(ms) >= 3:
                    taus.append(float(stats.kendalltau([cur[m] for m in ms], [ref[m] for m in ms])[0]))
            order[f"{s} {q}"] = {"min_tau": float(np.nanmin(taus)) if taus else float("nan"),
                                 "median_tau": float(np.nanmedian(taus)) if taus else float("nan"), "metrics": len(taus)}
    rate_keys = {m["key"] for m in P["metrics"] if m.get("kind") == "rate"}
    paired: dict[str, Any] = {}
    for key in P["paired_keys"]:
        text = open(os.path.join(fw.SITE_DATA, "paired", key + ".js")).read()
        pc = json.loads(text[text.index("var P=") + 6:text.index(";Object.keys(P)")])[key]
        rate = key in rate_keys
        sig: dict[str, dict[str, bool]] = {f"{s} {q}": {} for s in SCHEMES for q in QS}
        for pair, per in pc.items():
            if not all(fw.PUBLIC_SLOT in per.get(c, {}) for c in cats):
                continue
            by_cat = {}
            for c in cats:
                t = per[c][fw.PUBLIC_SLOT]
                by_cat[c] = ag.SetStat(t[0], t[1], t[2]) if rate else ag.SetStat(t[3], t[4], t[5])
            for s in SCHEMES:
                for q in QS:
                    c_ = avg(s, q, by_cat, False)
                    sig[f"{s} {q}"][pair] = c_ is not None and c_.p is not None and c_.p < 0.05
        for s in SCHEMES:
            half = sig[f"{s} 0.5"]
            for q in QS:
                now = sig[f"{s} {q}"]
                paired.setdefault(f"{s} {q}", {})[key] = {"pairs": len(now), "significant": sum(now.values()),
                                                          "flips_vs_half": sum(now[p] != half[p] for p in now)}
    return {"slopes": slopes, "order": order, "paired": paired}


# ---- the criteria and the report ----------------------------------------------------------------------------------------
def cells(path: str, what: str) -> list[dict[str, Any]]:
    by: dict[str, dict[str, Any]] = {}
    for line in open(path):
        r = json.loads(line)
        key = json.dumps([r[k] for k in (("metric", "design") if what == "plasmode" else
                                         ("design", "kind", "tau_B", "tau_S", "sd", "gamma"))])
        c = by.setdefault(key, {k: v for k, v in r.items() if k not in ("acc", "draw", "R")} | {"R": 0, "acc": 0})
        c["R"] += r["R"]
        c["acc"] = c["acc"] + np.array(r["acc"])
    return list(by.values())


def decide(syn: str, plas: str) -> dict[str, Any]:
    S, Pm = cells(syn, "synthetic"), cells(plas, "plasmode")
    if len(S) != 200 or len(Pm) != 10 or any(c["R"] != R_CELL for c in S + Pm):
        raise SystemExit(f"incomplete: {len(S)} synthetic and {len(Pm)} plasmode cells, R {sorted({c['R'] for c in S + Pm})}")
    floor = 0.95 - 2 * math.sqrt(0.95 * 0.05 / R_CELL)
    p_below = float(stats.binom.cdf(math.ceil(R_CELL * floor) - 1, R_CELL, 0.95))
    K = len(S) + len(Pm)
    limit_b = int(stats.binom.ppf(0.95, K, p_below))
    lim_c = 0.05 + 2 * math.sqrt(0.05 * 0.95 / R_CELL)
    out: dict[str, Any] = {"floor": floor, "p_below": p_below, "K": K, "limit_b": limit_b, "limit_c": lim_c, "schemes": {}}
    for i, s in enumerate(SCHEMES):
        per_q = {}
        ref_width = np.array([c["acc"][i, QS.index(0.5), 1] / c["R"] for c in S + Pm])
        for j, q in enumerate(QS):
            cov = np.array([c["acc"][i, j, 0] / c["R"] for c in S + Pm])
            se = np.sqrt(cov * (1 - cov) / R_CELL)
            far = [{k: v for k, v in c.items() if k != "acc"} | {"cover": float(cv)}
                   for c, cv, e in zip(S + Pm, cov, se) if cv < floor - 2 * e]
            nulls = {c["design"]: float(c["acc"][i, j, 4] / c["R"]) for c in Pm if c["metric"] == "null"}
            diffs = {c["design"]: float(c["acc"][i, j, 4] / c["R"]) for c in Pm if c["metric"] == "diff"}
            width = np.array([c["acc"][i, j, 1] / c["R"] for c in S + Pm])
            below = int((cov < floor).sum())
            d = {"a": not far, "b": below <= limit_b, "c": all(v <= lim_c for v in nulls.values()),
                 "below": below, "far_below": len(far), "far_cells": far, "min_cover": float(cov.min()),
                 "max_cover": float(cov.max()), "min_cover_synthetic": float(cov[:len(S)].min()),
                 "min_cover_plasmode": float(cov[len(S):].min()), "null_excl": nulls, "diff_excl": diffs,
                 "width_vs_half_median": float(np.median(width / ref_width)),
                 "mean_abs_bias": float(np.mean([abs(c["acc"][i, j, 2]) / c["R"] for c in S + Pm])),
                 "mean_rmse": float(np.mean([math.sqrt(c["acc"][i, j, 3] / c["R"]) for c in S + Pm])),
                 "median_df": float(np.median([c["acc"][i, j, 5] / c["R"] for c in S + Pm]))}
            d["passes"] = d["a"] and d["b"] and d["c"]
            per_q[str(q)] = d
        out["schemes"][s] = per_q
    T = out["schemes"]["T4b"]
    out["P1"] = T["0.5"]["passes"]
    out["P2"] = not T["0.0"]["passes"]
    out["passing"] = {s: [q for q in QS if out["schemes"][s][str(q)]["passes"]] for s in SCHEMES}
    return out


def report(dec: dict[str, Any], W: dict[str, Any], U: dict[str, Any]) -> str:
    pct = lambda x: f"{100 * x:.1f} %"   # noqa: E731
    out = ["# The weights' power, swept as a test", "",
           f"Pre-registered in scripts/averaging_power_sweep.py; seed {SEED}; R = {R_CELL} per cell; K = {dec['K']} cells per "
           f"scheme and q. Floor {dec['floor']:.4f}; (b) limit {dec['limit_b']} cells (a calibrated cell falls below the floor "
           f"with chance {pct(dec['p_below'])}); (c) limit {pct(dec['limit_c'])}.", "",
           f"**P1 (T4b at q = 1/2 passes): {'holds' if dec['P1'] else 'FAILS'}. P2 (T4b at q = 0 fails): "
           f"{'holds' if dec['P2'] else 'does not hold'}.**", "",
           f"Passing q: T4b {dec['passing']['T4b']}; G {dec['passing']['G']}.", ""]
    for s in SCHEMES:
        out += [f"## {s}", "",
                "| q (info only) | (a) cells > 2 SE below floor (→ 0) | (b) cells below floor (≤ limit) | (c) null false-significant cond / pop (≤ limit) | passes | lowest coverage (→ 0.95) | median width vs q = 1/2 (info only) | real difference significant cond / pop (↑) | median df (↑) | largest benchmark weight (↓) | Kish benchmarks (↑) | largest variance share (↓) |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for q in QS:
            d, w = dec["schemes"][s][str(q)], W[s][str(q)]
            out.append(f"| {q} | {d['far_below']} | {d['below']} | {pct(d['null_excl']['cond'])} / {pct(d['null_excl']['pop'])} | "
                       f"{'yes' if d['passes'] else 'no'} | {d['min_cover']:.3f} | x{d['width_vs_half_median']:.2f} | "
                       f"{pct(d['diff_excl']['cond'])} / {pct(d['diff_excl']['pop'])} | {d['median_df']:.0f} | "
                       f"{pct(w['max_weight'])} | {w['kish']:.1f} | {pct(w['max_variance_share'])} |")
        out.append("")
    sl = U["slopes"]
    b = np.array([x["beta"] for x in sl])
    out += ["## Does within-set spread trend with set size? (public 2026-09 data)", "",
            f"{len(sl)} fits (method x mean metric). Slope of log variance on log set size: median {np.median(b):.3f}, "
            f"quartiles {np.quantile(b, 0.25):.3f} to {np.quantile(b, 0.75):.3f}; the equal-share power (1 - beta) / 2: median "
            f"{(1 - np.median(b)) / 2:.3f}.", "",
            "## Rankings and significant pairs against q = 1/2 (public 2026-09 data, 10 s per problem)", "",
            "| scheme q (info only) | lowest Kendall tau over metrics (→ 1) | pairs changing significance, per paired metric (→ 0) |",
            "|---|---|---|"]
    for s in SCHEMES:
        for q in QS:
            o, p = U["order"][f"{s} {q}"], U["paired"][f"{s} {q}"]
            out.append(f"| {s} {q} | {o['min_tau']:.3f} | " + ", ".join(f"{k} {v['flips_vs_half']}/{v['pairs']}" for k, v in p.items()) + " |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["gate", "time", "synthetic", "plasmode", "weights", "public", "report"])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--synthetic")
    ap.add_argument("--plasmode")
    ap.add_argument("--weights")
    ap.add_argument("--public")
    a = ap.parse_args()
    load_rows(a.rows)
    if a.what == "gate":
        gate(a.rows)
    elif a.what == "time":
        fast_t(True)
        timing(a.rows)
    elif a.what in ("synthetic", "plasmode"):
        run(a.what, a.out, a.workers, a.rows)
    elif a.what in ("weights", "public"):
        fast_t(False)
        json.dump(weights(a.rows) if a.what == "weights" else public(a.rows), open(a.out, "w"), indent=1)
    else:
        dec = decide(a.synthetic, a.plasmode)
        json.dump(dec, open(a.out.rsplit(".", 1)[0] + ".json", "w"), indent=1)
        open(a.out, "w").write(report(dec, json.load(open(a.weights)), json.load(open(a.public))))


if __name__ == "__main__":
    main()
