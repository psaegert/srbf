"""Four problem types averaged equally: a measurement of the owner's ruling of 2026-12-01 ("the headline averages four
problem types equally, with sqrt(n) within each type"). Research only: nothing here is used by the package, the
explorer or the docs. The estimator and the stages are scripts/averaging_cells.py's (this file is that script with the
schemes and the labels below).

PRE-REGISTRATION (2026-12-01, committed before any run of this study)

Estimator family A, stratified by cells, exactly as in scripts/averaging_cells.py: within cell c, benchmark b weighs
sqrt(n_bc) (n_bc: b's problems in c), every problem within (b, c) the same, the cells 1/C each; srbf.aggregate's
stratified variance over the units (b, c) with the subsets' per-cell parts as strata, Welch-Satterthwaite df;
Korn-Graubard for rates.

Schemes:
  G   global square-root weights, srbf's average (one cell): the reference.
  T4  cells = the four problem types, averaged uniformly: synthetic, scientific, handcrafted, measured (measured
      includes simulator output with no closed-form target). Labels: final_types_per_problem.json of the benchmark
      type audit of 2026-12-01 (one row per problem: catalog, benchmark, eq_id, subset, type; 14,261 problems, 179
      catalogs, 112 benchmarks; synthetic 10,164 problems in 21 benchmarks, scientific 3,087 in 32, handcrafted 696
      in 50, measured 314 in 46). The labels are final.

Seed TYPES_SEED = 20261206 (new). R = 800 per cell of every run.

Runs (the stages of scripts/averaging_cells.py):
  1. Plasmode on the release structure (units as srbf.aggregate.nest builds them, subsets of one name merged across a
     benchmark's catalogs) with these labels. Values from the public 2026-09 per-problem files, T8-120M at its largest
     budget: log10 FVU (validation), token F1, the real paired difference T8-120M minus PySR in log10 FVU, the null
     (two independent draws of T8-120M's log10 FVU) and symbolic recovery (a rate). Each (benchmark, type) of the
     release is given one 2026-09 catalog of the SAME type: a 2026-09 catalog's type is the labels file's type of
     that catalog, and for a catalog the file does not list its 2026-09 group (physics -> scientific, classical ->
     handcrafted, synthetic -> synthetic); a type the 2026-09 data lacks draws from all 29 catalogs. Designs "cond"
     (the assignment fixed, 4 draws x 200 redraws of the problems) and "pop" (800 replicates, the assignment drawn
     anew). Target: each scheme's own weighted average of the assigned catalogs' means.
  2. Synthetic: the 60 coverage settings and 15 size-correlated settings of scripts/averaging_frameworks.py (three
     structures, five spreads, four kinds of spread within subsets, the extreme heteroscedastic ones among them),
     designs cond and pop, every synthetic benchmark given one type in the release's proportions of benchmarks by
     their majority type (handcrafted 39, measured 33, scientific 23, synthetic 17, of 112), by largest remainders and
     a seeded permutation. The types carry no effect on the values. Target: each scheme's weighted average of the
     subsets' true means.
  3. The public 2026-09 data (29 catalogs, each a benchmark of one subset, typed as in run 1): G and T4, each method at
     its largest budget complete on every set, every mean and rate metric; Kendall tau against G, the pairs that change
     order, and the paired contrasts at 10 s per problem with the explorer's test (the difference for a rate, the
     superiority otherwise; p < 0.05). T4 averages uniformly over the types present there.

Metrics per scheme: coverage of its own target with MC SE (min, max), mean width relative to G (per cell, on the same
draws), bias, RMSE, the null false-significant rate, power on the real difference (share of intervals excluding 0),
and on the release structure the Kish effective number of benchmarks, the largest problem weight and the largest
benchmark weight.

Criteria per scheme (all three; as in the rates check and scripts/averaging_cells.py), over its 160 coverage cells
(150 synthetic, 10 plasmode), floor = 0.95 - 2 sqrt(0.95 x 0.05 / R):
  (a) no cell more than 2 of its own MC SE below the floor;
  (b) the number of cells below the floor at most K p + 2 sqrt(K p (1 - p)), p = P(Binomial(R, 0.95) / R < floor);
  (c) the null false-significant rate at most 0.05 + 2 sqrt(0.05 x 0.95 / R), in each design.

usage: python scripts/averaging_types.py {synthetic,plasmode,public,weights,report} OUT [--rows ROWS] [--workers K]
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
from multiprocessing import Pool
from typing import Any

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))   # this checkout's srbf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from srbf import aggregate as ag  # noqa: E402
import averaging_frameworks as fw  # noqa: E402

TYPES_SEED = 20261206
CELLS_SEED = TYPES_SEED   # the name scripts/averaging_cells.py's code uses
#: The per-problem types of the type audit of 2026-12-01 (pass --rows; see load_labels).
ROWS = os.environ.get("SRBF_PROBLEM_TYPES", os.path.expanduser("~/srbf_eval_local/benchmark_types_2026-12-01/final_types_per_problem.json"))
SCHEMES = ("G", "T4")
ORIGINS = ("synthetic", "scientific", "handcrafted", "measured")   # the types
GROUP_ORIGIN = {"physics": "scientific", "classical": "handcrafted", "synthetic": "synthetic"}
RELEASE_LABELS = ((("handcrafted", "-"), 39), (("measured", "-"), 33), (("scientific", "-"), 23), (("synthetic", "-"), 17))
PLASMODE_METRICS = ("log10_fvu_val", "f1_score", "diff", "null", "symbolic_recovery")
RATE_KEYS = ("numeric_recovery_val", "numeric_recovery_fit", "numeric_recovery_relative_val", "success", "symbolic_recovery",
             "symbolic_recovery_mask_fittable", "symbolic_recovery_mask_none", "skeleton_match_raw")
DESIGNS = ("cond", "pop")
R_PER_DRAW = 200


def gt2(gt: str) -> str:
    return "equation" if gt in ("exact", "reference", "equation") else "data only"


def cell_of(scheme: str, origin: str, gt: str) -> Any:
    """G: one cell; T4: the problem's type (held in the "origin" field; gt is unused)."""
    return "all" if scheme == "G" else origin


class Layout:
    """A structure under one scheme: every problem's part (cell, benchmark, subset), the parts of every unit
    (cell, benchmark), and the units' weights (1/C) sqrt(n_bc) / sum_b' sqrt(n_b'c)."""

    def __init__(self, bench: list[Any], subset: list[Any], origin: list[str], gt: list[str], scheme: str) -> None:
        cells = [cell_of(scheme, o, g) for o, g in zip(origin, gt)]
        part_ix: dict[Any, int] = {}
        unit_ix: dict[Any, int] = {}
        self.part_of = np.empty(len(bench), int)
        part_unit: list[int] = []
        unit_cell: list[Any] = []
        unit_bench: list[Any] = []
        for i, (c, b, s) in enumerate(zip(cells, bench, subset)):
            u = unit_ix.setdefault((c, b), len(unit_ix))
            if u == len(unit_cell):
                unit_cell.append(c)
                unit_bench.append(b)
            p = part_ix.setdefault((c, b, s), len(part_ix))
            if p == len(part_unit):
                part_unit.append(u)
            self.part_of[i] = p
        self.part_unit = np.array(part_unit)
        self.part_n = np.bincount(self.part_of, minlength=len(part_unit)).astype(float)
        self.unit_n = np.bincount(self.part_unit, self.part_n, minlength=len(unit_cell))
        self.unit_bench = unit_bench
        self.unit_parts = [list(np.nonzero(self.part_unit == u)[0]) for u in range(len(unit_cell))]
        cell_names = sorted(set(unit_cell), key=str)
        self.C = len(cell_names)
        w = np.zeros(len(unit_cell))
        for c in cell_names:
            us = [u for u in range(len(unit_cell)) if unit_cell[u] == c]
            r = np.sqrt(self.unit_n[us])
            w[us] = r / r.sum() / self.C
        self.W = w
        self.N = float(len(bench))

    def combine(self, y: np.ndarray, rate: bool = False) -> dict[str, float]:
        s1 = np.bincount(self.part_of, y, minlength=self.part_n.size)
        s2 = np.bincount(self.part_of, y * y, minlength=self.part_n.size)
        groups = [[ag.SetStat(self.part_n[p], float(s1[p]), float(s2[p])) for p in ps] for ps in self.unit_parts]
        unit_s1 = np.bincount(self.part_unit, s1, minlength=self.W.size)
        mu = float(self.W @ (unit_s1 / self.unit_n))
        var, df, H = ag.stratified(groups, list(self.W))
        se = math.sqrt(var)
        if rate:
            mu = min(1.0, max(0.0, mu))
            lo, hi = ag.rate_interval(mu, var, self.N, H, 1.0 / float((self.W ** 2 / self.unit_n).sum()))
            p = float("nan")
        else:
            half = ag.t_ppf(0.975, df) * se
            lo, hi = mu - half, mu + half
            p = (1.0 if math.isinf(se) else ag.t_two_sided_p(mu / se, df)) if se > 0 else (0.0 if mu != 0 else 1.0)
        return {"est": mu, "lo": lo, "hi": hi, "p": p}

    def target(self, mu_problem: np.ndarray) -> float:
        unit_sum = np.bincount(self.part_unit, np.bincount(self.part_of, mu_problem, minlength=self.part_n.size),
                               minlength=self.W.size)
        return float(self.W @ (unit_sum / self.unit_n))

    def diagnostics(self) -> dict[str, float]:
        bw: dict[Any, float] = collections.defaultdict(float)
        for b, w in zip(self.unit_bench, self.W):
            bw[b] += w
        return {"cells": self.C, "kish_benchmarks": 1.0 / sum(x * x for x in bw.values()),
                "max_problem_weight": float((self.W / self.unit_n).max()), "max_benchmark_weight": max(bw.values()),
                "se_factor": math.sqrt(float((self.W ** 2 / self.unit_n).sum()))}


# ---- the release structure ----------------------------------------------------------------------------------------------
def load_labels(path: str = ROWS) -> list[dict[str, Any]]:
    """The per-problem types: a list of {catalog, benchmark, eq_id, subset, type}, or symbolic-data's
    tools/catalog_build/tags/problem_types_release.json ({"columns": [...], "rows": [[...], ...]}), which holds the same
    14,261 problems in another order (so the stochastic stages draw differently from the pre-registered runs)."""
    data = json.load(open(path))
    if isinstance(data, dict) and "columns" in data:
        return [dict(zip(data["columns"], r)) for r in data["rows"]]
    return data


def release_rows(path: str = ROWS) -> dict[str, list[Any]]:
    rows = load_labels(path)
    return {"bench": [r["benchmark"] for r in rows], "subset": [(r["benchmark"], r["subset"]) for r in rows],
            "origin": [r["type"] for r in rows], "gt": ["-" for _ in rows], "catalog": [r["catalog"] for r in rows]}


def release_layouts(path: str = ROWS) -> dict[str, Layout]:
    r = release_rows(path)
    return {s: Layout(r["bench"], r["subset"], r["origin"], r["gt"], s) for s in SCHEMES}


def catalog_types(path: str = ROWS) -> dict[str, tuple[str, str]]:
    """Every 2026-09 catalog's (type, "-"): the labels file's type of the catalog (one per catalog), else its 2026-09
    group's."""
    r = release_rows(path)
    by: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for c, o in zip(r["catalog"], r["origin"]):
        by[c][o] += 1
    D = fw.release_payload()
    return {c["key"]: ((by[c["key"]].most_common(1)[0][0] if c["key"] in by else GROUP_ORIGIN[c["group"]]), "-")
            for c in D["catalogs"]}


# ---- synthetic -------------------------------------------------------------------------------------------------------------
def synthetic_labels(kind: str) -> list[tuple[str, str]]:
    """One (origin, equation/data) label per benchmark of a synthetic structure, in the release's proportions of
    benchmarks by majority label: largest remainders, then a seeded permutation."""
    B = len(fw.structure(kind))
    total = sum(n for _, n in RELEASE_LABELS)
    quota = [(lab, n * B / total) for lab, n in RELEASE_LABELS]
    counts = {lab: int(math.floor(q)) for lab, q in quota}
    for lab, _ in sorted(quota, key=lambda x: x[1] - math.floor(x[1]), reverse=True)[:B - sum(counts.values())]:
        counts[lab] += 1
    labels = [lab for lab, n in counts.items() for _ in range(n)]
    rng = np.random.default_rng([CELLS_SEED, 1, ("release", "small", "tiny").index(kind)])
    return [labels[i] for i in rng.permutation(B)]


def synthetic_layouts(kind: str) -> dict[str, Layout]:
    sizes = fw.structure(kind)
    labels = synthetic_labels(kind)
    bench, subset, origin, gt = [], [], [], []
    for b, (g, (o, e)) in enumerate(zip(sizes, labels)):
        for s, n in enumerate(g):
            bench += [b] * n
            subset += [(b, s)] * n
            origin += [o] * n
            gt += [e] * n
    return {s: Layout(bench, subset, origin, gt, s) for s in SCHEMES}


def _empty() -> dict[str, Any]:
    return {s: {"hit": 0, "width": 0.0, "bias": 0.0, "sq": 0.0, "excl": 0} for s in SCHEMES} | {"R": 0}


def _record(rec: dict[str, Any], s: str, r: dict[str, float], target: float) -> None:
    x = rec[s]
    x["hit"] += int(r["lo"] <= target <= r["hi"])
    x["width"] += r["hi"] - r["lo"]
    x["bias"] += r["est"] - target
    x["sq"] += (r["est"] - target) ** 2
    x["excl"] += int(r["lo"] > 0 or r["hi"] < 0)


def synthetic_task(args: Any) -> dict[str, Any]:
    design, kind, tb, ts, sd_kind, gamma, draw, reps = args
    sizes = fw.structure(kind)
    L = synthetic_layouts(kind)
    rng = np.random.default_rng([CELLS_SEED, 2, DESIGNS.index(design), ("release", "small", "tiny").index(kind),
                                 fw.SPREADS.index((tb, ts)), fw.SDS.index(sd_kind), int(gamma > 0), draw])
    fixed = fw._truth(sizes, tb, ts, sd_kind, gamma, rng) if design == "cond" else None
    rec = _empty()
    for _ in range(reps):
        mus, sds = fixed if fixed is not None else fw._truth(sizes, tb, ts, sd_kind, gamma, rng)
        y = np.concatenate([rng.normal(m, sd, n) for g, ms, ss in zip(sizes, mus, sds) for n, m, sd in zip(g, ms, ss)])
        mu_problem = np.concatenate([np.full(n, m) for g, ms in zip(sizes, mus) for n, m in zip(g, ms)])
        for s in SCHEMES:
            _record(rec, s, L[s].combine(y), L[s].target(mu_problem))
        rec["R"] += 1
    return {"design": design, "kind": kind, "tau_B": tb, "tau_S": ts, "sd": sd_kind, "gamma": gamma, **rec}


# ---- plasmode --------------------------------------------------------------------------------------------------------------
def plasmode_pools(metric: str) -> list[np.ndarray]:
    if metric != "symbolic_recovery":
        return fw.plasmode_pools()[metric]
    D = fw.release_payload()
    r = fw.largest_full_budget(D, fw.PLASMODE_A)
    base = os.path.join(fw.SITE_DATA, "pv", fw.PLASMODE_A, str(r))
    frame = fw._load_js_object(os.path.join(base, "frame.js"))
    vals = fw._load_js_object(os.path.join(base, metric + ".js"))
    out = []
    for c in [c["key"] for c in D["catalogs"]]:
        x = fw._column(vals[c]["r"][metric], int(frame[c]["n"]))
        out.append(x[np.isfinite(x)])
    return out


def plasmode_slots(path: str) -> tuple[np.ndarray, list[list[int]]]:
    """Every problem's slot (benchmark, origin) of the release, and each slot's eligible 2026-09 catalogs (indices into
    the payload's catalogs): those of the same origin, else all of them."""
    r = release_rows(path)
    types = catalog_types(path)
    cats = [c["key"] for c in fw.release_payload()["catalogs"]]
    by_origin = {o: [i for i, c in enumerate(cats) if types[c][0] == o] for o in ORIGINS}
    slot_ix: dict[Any, int] = {}
    slot_of = np.array([slot_ix.setdefault((b, o), len(slot_ix)) for b, o in zip(r["bench"], r["origin"])])
    eligible = [by_origin[o] or list(range(len(cats))) for (_, o) in slot_ix]
    return slot_of, eligible


def plasmode_task(args: Any) -> dict[str, Any]:
    metric, design, draw, reps, path = args
    L = release_layouts(path)
    slot_of, eligible = plasmode_slots(path)
    pools = plasmode_pools(metric)
    means = np.array([0.0 if metric == "null" else float(p.mean()) for p in pools])
    rng = np.random.default_rng([CELLS_SEED, 7, PLASMODE_METRICS.index(metric), DESIGNS.index(design), draw])
    order = np.argsort(slot_of, kind="stable")
    counts = np.bincount(slot_of)
    starts = np.concatenate([[0], np.cumsum(counts)])

    def assign() -> np.ndarray:
        return np.array([e[rng.integers(len(e))] for e in eligible])

    fixed = assign() if design == "cond" else None
    rec = _empty()
    for _ in range(reps):
        a = fixed if fixed is not None else assign()
        y = np.empty(slot_of.size)
        for k, c in enumerate(a):
            idx = order[starts[k]:starts[k + 1]]
            pool = pools[c]
            if metric == "null":
                y[idx] = pool[rng.integers(pool.size, size=idx.size)] - pool[rng.integers(pool.size, size=idx.size)]
            else:
                y[idx] = pool[rng.integers(pool.size, size=idx.size)]
        mu_problem = means[a][slot_of]
        for s in SCHEMES:
            _record(rec, s, L[s].combine(y, rate=metric == "symbolic_recovery"), L[s].target(mu_problem))
        rec["R"] += 1
    return {"metric": metric, "design": design, **rec}


def run(what: str, out: str, workers: int, path: str) -> None:
    if what == "synthetic":
        tasks: list[Any] = [(d, k, tb, ts, sd, 0.0, dr, R_PER_DRAW) for d in DESIGNS for k in ("release", "small", "tiny")
                            for tb, ts in fw.SPREADS for sd in fw.SDS for dr in range(4)]
        tasks += [(d, k, tb, ts, "equal", fw.GAMMA, dr, R_PER_DRAW) for d in DESIGNS for k in ("release", "small", "tiny")
                  for tb, ts in fw.SPREADS for dr in range(4)]
        fn: Any = synthetic_task
        keys: tuple[str, ...] = ("design", "kind", "tau_B", "tau_S", "sd", "gamma")
    else:
        tasks = [(m, d, dr, R_PER_DRAW, path) for m in PLASMODE_METRICS for d in DESIGNS for dr in range(4)]
        fn = plasmode_task
        keys = ("metric", "design")
    cells: dict[tuple[Any, ...], dict[str, Any]] = {}
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, tasks)):
            key = tuple(r[k] for k in keys)
            c = cells.setdefault(key, {**dict(zip(keys, key)), **_empty()})
            for s in SCHEMES:
                for f in ("hit", "width", "bias", "sq", "excl"):
                    c[s][f] += r[s][f]
            c["R"] += r["R"]
            print(f"{i + 1}/{len(tasks)}", flush=True)
    rows = []
    for c in cells.values():
        R = c["R"]
        row = {k: c[k] for k in keys} | {"R": R}
        for s in SCHEMES:
            cov = c[s]["hit"] / R
            row[s] = {"cover": cov, "se": math.sqrt(cov * (1 - cov) / R), "width": c[s]["width"] / R,
                      "bias": c[s]["bias"] / R, "rmse": math.sqrt(c[s]["sq"] / R), "excludes_0": c[s]["excl"] / R}
        rows.append(row)
    json.dump({"seed": CELLS_SEED, "rows": rows}, open(out, "w"), indent=1)


# ---- the public 2026-09 data -------------------------------------------------------------------------------------------------
def public(path: str) -> dict[str, Any]:
    """G and T4 on the public 2026-09 data (29 catalogs, each a benchmark of one subset, typed by catalog_types)."""
    P = fw.release_payload()
    cats = [c["key"] for c in P["catalogs"]]
    laws = [int(c["laws"]) for c in P["catalogs"]]
    types = catalog_types(path)
    layouts = {}
    for s in SCHEMES:
        bench, subset, origin, gt = [], [], [], []
        for c, n in zip(cats, laws):
            bench += [c] * n
            subset += [c] * n
            origin += [types[c][0]] * n
            gt += [types[c][1]] * n
        layouts[s] = Layout(bench, subset, origin, gt, s)
    cells = {s: sorted({str(cell_of(s, *types[c])) for c in cats}) for s in SCHEMES}

    def combine(s: str, stats_: list[ag.SetStat], rate: bool) -> dict[str, float]:
        """The scheme's average of per-catalog sums: each catalog one unit of one part; its weight from all its
        problems (laws), its mean over those with a value."""
        L = layouts[s]
        groups = [[st] for st in stats_]
        nb = np.array([st.n for st in stats_], float)
        W = L.W
        ok = nb > 0
        Wk = W[ok] / W[ok].sum()
        g2 = [g for g, k in zip(groups, ok) if k]
        mu = float(sum(w * g[0].s1 / g[0].n for w, g in zip(Wk, g2)))
        var, df, H = ag.stratified(g2, list(Wk))
        se = math.sqrt(var)
        if rate:
            mu = min(1.0, max(0.0, mu))
            lo, hi = ag.rate_interval(mu, var, float(nb[ok].sum()), H, 1.0 / float((Wk ** 2 / nb[ok]).sum()))
            return {"v": mu, "lo": lo, "hi": hi, "p": float("nan")}
        half = ag.t_ppf(0.975, df) * se
        p = (1.0 if math.isinf(se) else ag.t_two_sided_p(mu / se, df)) if se > 0 else (0.0 if mu != 0 else 1.0)
        return {"v": mu, "lo": mu - half, "hi": mu + half, "p": p}

    metrics = [m for m in P["metrics"] if m.get("kind") in ("cont", "rate") and not m.get("median_via")]
    avg: dict[str, dict[str, Any]] = {}
    for method, cs in P["cells"].items():
        full = [r for r in {r for c in cs.values() for r in c} if all(cs.get(c, {}).get(r, {}).get("state") == "complete" for c in cats)]
        if not full:
            continue
        r = max(full, key=int)
        for m in metrics:
            k, rate = m["key"], m["kind"] == "rate"
            sts = []
            for c in cats:
                t = cs[c][r]["m"].get(k)
                sts.append(ag.SetStat(0, 0.0, 0.0) if not t else (ag.SetStat(t[0], t[1], t[2]) if rate else ag.SetStat(t[1], t[2], t[3])))
            if sum(st.n > 0 for st in sts) < 2:
                continue
            avg.setdefault(k, {})[method] = {"budget": int(r), **{s: combine(s, sts, rate) for s in SCHEMES}}
    order: dict[str, Any] = {}
    for k, by in avg.items():
        ms = sorted(by)
        eg = np.array([by[m]["G"]["v"] for m in ms])
        order[k] = {}
        for s in ("T4",):
            e = np.array([by[m][s]["v"] for m in ms])
            tau = float(stats.kendalltau(e, eg)[0]) if np.ptp(e) > 0 and np.ptp(eg) > 0 else float("nan")
            order[k][s] = {"tau": tau, "swapped": [f"{ms[i]}|{ms[j]}" for i in range(len(ms)) for j in range(i + 1, len(ms))
                                                   if np.sign(e[i] - e[j]) != np.sign(eg[i] - eg[j])]}
    paired: dict[str, Any] = {}
    rate_keys = {m["key"] for m in P["metrics"] if m.get("kind") == "rate"}
    for key in P["paired_keys"]:
        text = open(os.path.join(fw.SITE_DATA, "paired", key + ".js")).read()
        pc = json.loads(text[text.index("var P=") + 6:text.index(";Object.keys(P)")])[key]
        rate = key in rate_keys
        sig: dict[str, dict[str, bool]] = {s: {} for s in SCHEMES}
        for pair, per in pc.items():
            if not all(fw.PUBLIC_SLOT in per.get(c, {}) for c in cats):
                continue
            ts = [per[c][fw.PUBLIC_SLOT] for c in cats]
            sup = [ag.SetStat(t[0], t[1], t[2]) if rate else ag.SetStat(t[3], t[4], t[5]) for t in ts]
            for s in SCHEMES:
                sig[s][pair] = combine(s, sup, False)["p"] < 0.05
        paired[key] = {"pairs": len(sig["G"]), **{s: sum(sig[s].values()) for s in SCHEMES},
                       **{f"flips_{s}": sorted(p for p in sig["G"] if sig[s][p] != sig["G"][p]) for s in ("T4",)}}
    return {"cells": cells, "averages": avg, "order": order, "paired": paired}


# ---- the criteria and the report ---------------------------------------------------------------------------------------------
def decide(synthetic: str, plasmode: str) -> dict[str, Any]:
    S = json.load(open(synthetic))["rows"]
    Pm = json.load(open(plasmode))["rows"]
    out: dict[str, Any] = {}
    for s in SCHEMES:
        cells = [r[s] | {"R": r["R"]} for r in S + Pm]
        R = cells[0]["R"]
        floor = 0.95 - 2 * math.sqrt(0.95 * 0.05 / R)
        below = [c for c in cells if c["cover"] < floor]
        far = [c for c in cells if c["cover"] < floor - 2 * c["se"]]
        K = len(cells)
        p_below = float(stats.binom.cdf(math.ceil(R * floor) - 1, R, 0.95))
        limit_b = K * p_below + 2 * math.sqrt(K * p_below * (1 - p_below))
        nulls = {r["design"]: r[s]["excludes_0"] for r in Pm if r["metric"] == "null"}
        lim_c = 0.05 + 2 * math.sqrt(0.05 * 0.95 / R)
        width_rel = [r[s]["width"] / r["G"]["width"] for r in S + Pm if r["G"]["width"] > 0 and math.isfinite(r[s]["width"])]
        out[s] = {"cells": K, "a": not far, "b": len(below) <= limit_b, "c": all(v <= lim_c for v in nulls.values()),
                  "below": len(below), "far_below": len(far), "limit_b": limit_b, "expected_below": K * p_below,
                  "min_cover": min(c["cover"] for c in cells), "max_cover": max(c["cover"] for c in cells),
                  "width_vs_G_mean": float(np.mean(width_rel)), "width_vs_G_median": float(np.median(width_rel)),
                  "null": nulls, "null_limit": lim_c,
                  "power_diff": {r["design"]: r[s]["excludes_0"] for r in Pm if r["metric"] == "diff"},
                  "far_cells": [{k: r[k] for k in r if k not in SCHEMES} | {"cover": r[s]["cover"], "se": r[s]["se"]}
                                for r in S + Pm if r[s]["cover"] < floor - 2 * r[s]["se"]]}
        out[s]["passes"] = out[s]["a"] and out[s]["b"] and out[s]["c"]
    return out


def report(synthetic: str, plasmode: str, public_json: str, weights: str, decision: str) -> str:
    """The summary tables of the study (markdown)."""
    S = json.load(open(synthetic))["rows"]
    Pm = json.load(open(plasmode))["rows"]
    U = json.load(open(public_json))
    W = json.load(open(weights))
    D = json.load(open(decision))
    pct = lambda x: f"{100 * x:.1f} %"   # noqa: E731
    out = ["# Four problem types averaged equally: results", "",
           f"Seed {CELLS_SEED}, R = 800 per cell; pre-registered in scripts/averaging_types.py. G: srbf's global square-root "
           "weights; T4: the four problem types (synthetic, scientific, handcrafted, measured) averaged uniformly, each by "
           "square-root weights within it.", "",
           "## Per scheme", "",
           "| scheme | (a) none > 2 SE below the floor | (b) cells below the floor (limit) | (c) null false-significant, cond / pop (limit) | passes | coverage min-max | mean width vs G | power on the real difference, cond / pop | Kish effective benchmarks | max problem weight | max benchmark weight |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in SCHEMES:
        d, w = D[s], W[s]
        out.append(f"| {s} | {'pass' if d['a'] else 'FAIL (' + str(d['far_below']) + ')'} | {d['below']} of {d['cells']} "
                   f"({d['limit_b']:.1f}; {'pass' if d['b'] else 'FAIL'}) | {pct(d['null']['cond'])} / {pct(d['null']['pop'])} "
                   f"({pct(d['null_limit'])}; {'pass' if d['c'] else 'FAIL'}) | {'yes' if d['passes'] else 'no'} | "
                   f"{d['min_cover']:.3f}-{d['max_cover']:.3f} | x{d['width_vs_G_mean']:.2f} (median x{d['width_vs_G_median']:.2f}) | "
                   f"{pct(d['power_diff']['cond'])} / {pct(d['power_diff']['pop'])} | {w['kish_benchmarks']:.1f} | "
                   f"{100 * w['max_problem_weight']:.2f} % | {100 * w['max_benchmark_weight']:.1f} % |")
    out += ["", "Cells more than 2 MC SE below the floor:", ""]
    for s in SCHEMES:
        for c in D[s]["far_cells"]:
            what = ", ".join(f"{k} {v}" for k, v in c.items() if k not in ("cover", "se", "R"))
            out.append(f"- {s}: {what}: {c['cover']:.3f} (SE {c['se']:.3f})")
    out += ["", "## Plasmode (release structure, 112 benchmarks, 196 subsets, 14,261 problems, the four types)", "",
            "| metric | design | G coverage (width) | T4 coverage (width) | excluding 0: G / T4 |", "|---|---|---|---|---|"]
    for r in sorted(Pm, key=lambda r: (PLASMODE_METRICS.index(r["metric"]), r["design"])):
        out.append(f"| {r['metric']} | {r['design']} | " + " | ".join(f"{r[s]['cover']:.3f} ({r[s]['width']:.4f})" for s in SCHEMES)
                   + " | " + " / ".join(pct(r[s]["excludes_0"]) for s in SCHEMES) + " |")
    out += ["", "## Synthetic (75 settings x cond and pop)", "",
            "| design | structure | G coverage min-max | T4 coverage min-max | below the floor G / T4 | mean width T4 vs G |",
            "|---|---|---|---|---|---|"]
    floor = 0.95 - 2 * math.sqrt(0.95 * 0.05 / 800)
    for dsg in DESIGNS:
        for k in ("release", "small", "tiny"):
            rs = [r for r in S if r["design"] == dsg and r["kind"] == k]
            rng_ = lambda s: f"{min(r[s]['cover'] for r in rs):.3f}-{max(r[s]['cover'] for r in rs):.3f}"   # noqa: E731
            out.append(f"| {dsg} | {k} | {rng_('G')} | {rng_('T4')} | "
                       + " / ".join(str(sum(r[s]['cover'] < floor for r in rs)) for s in SCHEMES) + " | "
                       + f"x{np.mean([r['T4']['width'] / r['G']['width'] for r in rs]):.2f} |")
    diag = "; ".join(k + " " + " / ".join(f"{W['synthetic'][k][s]['kish_benchmarks']:.1f}" for s in SCHEMES) for k in ("release", "small", "tiny"))
    out += ["", "Synthetic weight diagnostics (Kish effective benchmarks G / T4): " + diag, ""]
    out += ["## Public 2026-09 data", "",
            "Cells present: " + "; ".join(f"{s}: {len(U['cells'][s])} ({', '.join(U['cells'][s])})" for s in SCHEMES)
            + ". Each scheme averages uniformly over the cells present.", "",
            "| metric | Kendall tau T4 vs G | pairs that change order |", "|---|---|---|"]
    for k, o in U["order"].items():
        out.append(f"| {k} | {o['T4']['tau']:.3f} | {len(o['T4']['swapped'])}: {', '.join(o['T4']['swapped']) or 'none'} |")
    out += ["", "| paired metric (10 s per problem) | pairs | significant G / T4 | flips |", "|---|---|---|---|"]
    for k, v in U["paired"].items():
        out.append(f"| {k} | {v['pairs']} | {v['G']} / {v['T4']} | {', '.join(v['flips_T4']) or 'none'} |")
    for k, by in U["averages"].items():
        rate = k in RATE_KEYS
        f = (lambda x: f"{100 * x:.1f} %") if rate else (lambda x: f"{x:.3g}")
        out += ["", f"### {k}", "", "| method (budget) | G [95 %] | T4 [95 %] | width T4 / G |", "|---|---|---|---|"]
        for m in sorted(by, key=lambda m: by[m]["G"]["v"]):
            v = by[m]
            wg = v["G"]["hi"] - v["G"]["lo"]
            cells_ = [f"{f(v[s]['v'])} [{f(v[s]['lo'])}, {f(v[s]['hi'])}]" for s in SCHEMES]
            ratios = [f"{(v[s]['hi'] - v[s]['lo']) / wg:.2f}" if wg > 0 else "-" for s in ("T4",)]
            out.append(f"| {m} ({v['budget']}) | " + " | ".join(cells_) + " | " + " | ".join(ratios) + " |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["synthetic", "plasmode", "public", "weights", "decide", "report"])
    ap.add_argument("out")
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--synthetic", default=None)
    ap.add_argument("--plasmode", default=None)
    ap.add_argument("--public", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--decision", default=None)
    a = ap.parse_args()
    if a.what in ("synthetic", "plasmode"):
        run(a.what, a.out, a.workers, a.rows)
    elif a.what == "public":
        json.dump(public(a.rows), open(a.out, "w"), indent=1, default=lambda o: o.item())   # numpy scalars
    elif a.what == "weights":
        out: dict[str, Any] = {s: L.diagnostics() for s, L in release_layouts(a.rows).items()}
        out["synthetic"] = {k: {s: L.diagnostics() for s, L in synthetic_layouts(k).items()} for k in ("release", "small", "tiny")}
        json.dump(out, open(a.out, "w"), indent=1)
    elif a.what == "report":
        with open(a.out, "w") as fh:
            fh.write(report(a.synthetic, a.plasmode, a.public, a.weights, a.decision))
    else:
        json.dump(decide(a.synthetic, a.plasmode), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
