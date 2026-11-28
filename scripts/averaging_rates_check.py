"""The interval of an averaged rate: a check of the candidates before srbf implements them.

PRE-REGISTRATION (2026-11-28, committed before the rates are implemented and before any run of this check).

The average. srbf averages a rate (the share of problems solved; a problem's value is the share of its runs that hit)
like every other value, by the design-based average of docs/averaging.md: benchmark weights w_b proportional to
sqrt(n_b), every problem of a benchmark weighing the same, p = sum_b w_b p_b. Its variance is the stratified variance
with the subsets as strata (single-problem subsets collapsed into the rest of their benchmark; a benchmark of one problem
takes the df-weighted pooled within-subset variance), exactly as for means.

Candidates for the 95 % interval (none chosen after the results; the primary is not switched without the coordinator):
  primary      "beta": Korn and Graubard's (1998) modified Clopper-Pearson interval as R survey's svyciprop computes
               it (method = "beta", survey 4.5): n_eff = p (1 - p) / Var(p), scaled by (t_{0.975, N - 1} /
               t_{0.975, N - H})^2 (N problems, H strata after collapsing: svyciprop's nrow(design) - 1 and
               degf(design)); lower = qbeta(0.025, n_eff p, n_eff (1 - p) + 1), upper = qbeta(0.975, n_eff p + 1,
               n_eff (1 - p)). Where Var(p) = 0 (p = 0 or 1, or every stratum constant) svyciprop's n_eff is undefined;
               there n_eff is Kish's effective sample size of the problem weights, (sum pi)^2 / sum pi^2, before the
               same scaling (0 % gives [0, upper], 100 % gives [lower, 1]).
  secondary    "logit": svyciprop's method = "logit" (the Wald interval of the intercept of a quasibinomial svyglm, t on
               degf(design)): expit(logit p +- t_{0.975, N - H} sqrt(Var(p)) / (p (1 - p))). Undefined at 0 % and 100 %,
               where it is the point [p, p].
  informational "beta-ws": the primary with the Welch-Satterthwaite df of the stratified variance (the means' df) in
               place of N - H. Reported only; not a candidate.

Validation: svyciprop (survey 4.5, R 4.5.3) on at least 20 datasets (random structures and the two structures below
without their one-problem benchmarks, whose pooled variance has no svydesign counterpart): p, its standard error and
both intervals; the worst disagreements are reported.

Simulations (seed RATES_SEED = 20261203, new; R = 800 per cell):
  synthetic  structures "real" (the next release as srbf.aggregate.nest averages it: 113 benchmarks, 201 subsets,
             14,271 problems) and "small" (29 benchmarks, 38 subsets, one of 5,301 problems); target rates
             0.2 %, 1 %, 5 %, 20 %, 50 %, 80 %, 95 %, 99 %, 99.8 %; spreads on the logit scale (tau_B, tau_S) in
             (0, 0), (0.5, 0.25), (1.5, 0.5) (benchmark logit = logit(target) + tau_B z, subset = benchmark + tau_S z);
             1 or 2 runs per problem, a problem's own logit effect sd 1 (its runs share it); designs "cond" (4 draws
             of the benchmarks' and subsets' rates x 200 redraws of the problems and runs) and "pop" (800 replicates,
             everything drawn anew). 216 cells. Target theta_c = sum_b w_b mu_b, mu_b = sum_s (n_s / n_b) mu_s,
             mu_s = E[expit(subset logit + Z)] (Gauss-Hermite, 60 nodes).
  plasmode   the "real" structure with T8-120M's per-problem values at its largest budget in the public 2026-09 files
             (pv/): symbolic_recovery and numeric_recovery_val; "cond": every benchmark is given one of the 29 real
             sets, fixed, and its problems are drawn from that set's values; "pop": the sets are drawn too. Target:
             the weighted average of the sets' means. 4 cells.
  null       the paired test srbf uses for rates (the design-based average of per-problem differences, t on the
             Welch-Satterthwaite df, significant where the 95 % interval excludes 0): in every synthetic cell, the
             same problems' runs drawn twice independently (216 null cells, pooled into one rate); in the plasmode,
             both arms drawn independently from one set's values, per metric and design (4 null cells).

Criteria for the primary (all three; a, b and c as the coordinator set them, 2026-11-28):
  floor = 0.95 - 2 sqrt(0.95 x 0.05 / R) (0.9346 at R = 800), over the 220 coverage cells (216 synthetic, 4 plasmode):
  (a) no cell more than 2 of its own MC SE, sqrt(c (1 - c) / R), below the floor;
  (b) the number of cells below the floor is at most K p + 2 sqrt(K p (1 - p)), K = 220 and p = P(Binomial(R, 0.95) /
      R < floor), the expectation for an interval that covers exactly 95 %;
  (c) the null false-significant rate at most 0.05 + 2 sqrt(0.05 x 0.95 / R'): the synthetic nulls pooled (R' =
      216 x 800) and each plasmode null cell on its own (R' = 800).
  If the primary fails, the coordinator hears it before rates are implemented.

usage: python scripts/averaging_rates_check.py {validate-data,validate-compare,synthetic,plasmode,decide} OUT
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from multiprocessing import Pool
from typing import Any

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))   # this checkout's srbf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from srbf import aggregate as ag  # noqa: E402
import averaging_frameworks as fw  # noqa: E402

RATES_SEED = 20261203
TARGETS = (0.002, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99, 0.998)
SPREADS = ((0.0, 0.0), (0.5, 0.25), (1.5, 0.5))
RUNS = (1, 2)
STRUCTURES = ("real", "small")
DESIGNS = ("cond", "pop")
PLASMODE_METRICS = ("symbolic_recovery", "numeric_recovery_val")
CANDIDATES = ("beta", "logit", "beta-ws")

PLASMODE_METHOD = "T8-120M"
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(60)
GH_W = GH_W / GH_W.sum()


def expit(x: Any) -> Any:
    return 1.0 / (1.0 + np.exp(-x))


def subset_means(logits: np.ndarray) -> np.ndarray:
    """E[expit(l + Z)], Z standard normal, for every subset logit l (Gauss-Hermite)."""
    return (expit(logits[:, None] + GH_X[None, :]) * GH_W[None, :]).sum(axis=1)


class Layout:
    """A structure's subsets flattened: each subset's benchmark and size, each problem's subset."""

    def __init__(self, sizes: list[list[int]]) -> None:
        self.sizes = sizes
        self.sub_n = np.array([n for g in sizes for n in g], int)
        self.sub_b = np.array([b for b, g in enumerate(sizes) for _ in g], int)
        self.prob_sub = np.repeat(np.arange(self.sub_n.size), self.sub_n)
        self.nb = np.array([sum(g) for g in sizes], float)
        self.w = np.sqrt(self.nb) / np.sqrt(self.nb).sum()

    def groups(self, values: np.ndarray) -> list[list[ag.SetStat]]:
        s1 = np.bincount(self.prob_sub, values, minlength=self.sub_n.size)
        s2 = np.bincount(self.prob_sub, values * values, minlength=self.sub_n.size)
        out: list[list[ag.SetStat]] = [[] for _ in self.sizes]
        for i, b in enumerate(self.sub_b):
            out[b].append(ag.SetStat(float(self.sub_n[i]), float(s1[i]), float(s2[i])))
        return out

    def target(self, mu_sub: np.ndarray) -> float:
        mu_b = np.bincount(self.sub_b, self.sub_n * mu_sub, minlength=len(self.sizes)) / self.nb
        return float(self.w @ mu_b)


def kg(p: float, var: float, n: float, df: float, kish: float) -> tuple[float, float]:
    """Korn and Graubard's interval with the df of the scaling given (the primary's is n - H)."""
    neff = p * (1.0 - p) / var if var > 0 and 0.0 < p < 1.0 else kish
    neff *= (ag.t_ppf(0.975, max(1.0, n - 1)) / ag.t_ppf(0.975, max(1.0, df))) ** 2
    lo = 0.0 if p <= 0.0 else ag.beta_ppf(0.025, neff * p, neff * (1.0 - p) + 1.0)
    hi = 1.0 if p >= 1.0 else ag.beta_ppf(0.975, neff * p + 1.0, neff * (1.0 - p))
    return lo, hi


def candidates(groups: list[list[ag.SetStat]]) -> dict[str, Any]:
    """Every candidate's interval for one dataset (all problems have a value: a rate)."""
    c = ag.combine_nested(groups, "rate")
    assert c is not None
    var, df_ws, H = ag.stratified(groups, c.weights)
    nbs = [sum(s.n for s in g) for g in groups]
    kish = 1.0 / sum(w * w / nb for w, nb in zip(c.weights, nbs))
    p, n = c.mu, c.n
    if 0.0 < p < 1.0 and var > 0:
        half = ag.t_ppf(0.975, max(1.0, n - H)) * math.sqrt(var) / (p * (1.0 - p))
        eta = math.log(p / (1.0 - p))
        logit = (1.0 / (1.0 + math.exp(-(eta - half))), 1.0 / (1.0 + math.exp(-(eta + half))))
    else:
        logit = (p, p)
    return {"p": p, "se": math.sqrt(var), "N": n, "H": H, "df_ws": df_ws, "beta": (c.lo, c.hi), "logit": logit,
            "beta-ws": kg(p, var, n, df_ws, kish)}


def null_significant(groups: list[list[ag.SetStat]]) -> bool:
    c = ag.combine_nested(groups, "normal")
    assert c is not None
    return bool(c.lo > 0 or c.hi < 0)


def _record(rec: dict[str, Any], cand: dict[str, Any], target: float, null: bool) -> None:
    for k in CANDIDATES:
        lo, hi = cand[k]
        rec[k]["hit"] += int(lo <= target <= hi)
        rec[k]["width"] += hi - lo
    rec["null"] += int(null)
    rec["bias"] += cand["p"] - target
    rec["R"] += 1


def _empty() -> dict[str, Any]:
    return {**{k: {"hit": 0, "width": 0.0} for k in CANDIDATES}, "null": 0, "bias": 0.0, "R": 0}


def synthetic_task(args: Any) -> dict[str, Any]:
    kind, target, (tb, ts), runs, design, draw, reps = args
    L = Layout(fw.structure(kind))
    rng = np.random.default_rng([RATES_SEED, STRUCTURES.index(kind), TARGETS.index(target), SPREADS.index((tb, ts)),
                                 RUNS.index(runs), DESIGNS.index(design), draw])
    base = math.log(target / (1.0 - target))

    def truth() -> np.ndarray:
        lb = base + tb * rng.standard_normal(len(L.sizes))
        return lb[L.sub_b] + ts * rng.standard_normal(L.sub_n.size)

    fixed = truth() if design == "cond" else None
    rec = _empty()
    for _ in range(reps):
        logits = fixed if fixed is not None else truth()
        p_i = expit(logits[L.prob_sub] + rng.standard_normal(L.prob_sub.size))
        a = rng.binomial(runs, p_i) / runs
        b = rng.binomial(runs, p_i) / runs
        _record(rec, candidates(L.groups(a)), L.target(subset_means(logits)), null_significant(L.groups(a - b)))
    return {"structure": kind, "target": target, "tau_B": tb, "tau_S": ts, "runs": runs, "design": design, "draw": draw, **rec}


def plasmode_pools(metric: str) -> list[np.ndarray]:
    """Per real set (2026-09's 29), the per-problem shares of the method at its largest budget (pv/, part "r")."""
    D = fw.release_payload()
    r = fw.largest_full_budget(D, PLASMODE_METHOD)
    base = os.path.join(fw.SITE_DATA, "pv", PLASMODE_METHOD, str(r))
    frame = fw._load_js_object(os.path.join(base, "frame.js"))
    vals = fw._load_js_object(os.path.join(base, metric + ".js"))
    out = []
    for c in [c["key"] for c in D["catalogs"]]:
        x = fw._column(vals[c]["r"][metric], int(frame[c]["n"]))
        out.append(x[np.isfinite(x)])
    return out


def plasmode_task(args: Any) -> dict[str, Any]:
    metric, design, draw, reps = args
    L = Layout(fw.structure("real"))
    pools = plasmode_pools(metric)
    means = np.array([p.mean() for p in pools])
    rng = np.random.default_rng([RATES_SEED, 7, PLASMODE_METRICS.index(metric), DESIGNS.index(design), draw])
    fixed = rng.integers(len(pools), size=len(L.sizes)) if design == "cond" else None
    rec = _empty()
    for _ in range(reps):
        assign = fixed if fixed is not None else rng.integers(len(pools), size=len(L.sizes))
        sub_pool = assign[L.sub_b]
        a = np.empty(L.prob_sub.size)
        b = np.empty(L.prob_sub.size)
        at = 0
        for i, n in enumerate(L.sub_n):
            pool = pools[sub_pool[i]]
            a[at:at + n] = pool[rng.integers(pool.size, size=n)]
            b[at:at + n] = pool[rng.integers(pool.size, size=n)]
            at += n
        rec_target = L.target(means[sub_pool])
        _record(rec, candidates(L.groups(a)), rec_target, null_significant(L.groups(a - b)))
    return {"metric": metric, "design": design, "draw": draw, **rec}


def run(what: str, out: str, workers: int) -> None:
    if what == "synthetic":
        tasks: list[Any] = [(k, t, sp, r, d, dr, 200 if d == "cond" else 200) for k in STRUCTURES for t in TARGETS
                            for sp in SPREADS for r in RUNS for d in DESIGNS for dr in range(4)]
        fn: Any = synthetic_task
        keys: tuple[str, ...] = ("structure", "target", "tau_B", "tau_S", "runs", "design")
    else:
        tasks = [(m, d, dr, 200) for m in PLASMODE_METRICS for d in DESIGNS for dr in range(4)]
        fn = plasmode_task
        keys = ("metric", "design")
    cells: dict[tuple[Any, ...], dict[str, Any]] = {}
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, tasks)):
            key = tuple(r[k] for k in keys)
            c = cells.setdefault(key, {**dict(zip(keys, key)), **_empty()})
            for k in CANDIDATES:
                c[k]["hit"] += r[k]["hit"]
                c[k]["width"] += r[k]["width"]
            for k in ("null", "bias", "R"):
                c[k] += r[k]
            print(f"{i + 1}/{len(tasks)}", flush=True)
    rows = []
    for c in cells.values():
        R = c["R"]
        row = {k: c[k] for k in keys}
        row["R"] = R
        for k in CANDIDATES:
            cov = c[k]["hit"] / R
            row[k] = {"cover": cov, "se": math.sqrt(cov * (1 - cov) / R), "width": c[k]["width"] / R}
        row["null"] = c["null"] / R
        row["null_count"] = c["null"]
        row["bias"] = c["bias"] / R
        rows.append(row)
    json.dump({"seed": RATES_SEED, "rows": rows}, open(out, "w"), indent=1)


# ---- validation against R survey::svyciprop --------------------------------------------------------------------------------
def stratum_labels(g: list[np.ndarray]) -> list[np.ndarray]:
    """Each problem's stratum within its benchmark, by srbf.aggregate.strata's rule (subsets of 2+ problems; the
    single-problem subsets together; joining the largest other when they are one problem)."""
    big = [i for i, x in enumerate(g) if x.size >= 2]
    singles = [i for i, x in enumerate(g) if x.size < 2]
    lab = [np.full(x.size, i) for i, x in enumerate(g)]
    if singles:
        if len(singles) >= 2 or not big:
            for i in singles:
                lab[i][:] = singles[0]
        else:
            k = max(big, key=lambda i: g[i].size)
            for i in singles:
                lab[i][:] = k
    return lab


def validation_datasets() -> list[dict[str, Any]]:
    rng = np.random.default_rng(RATES_SEED + 1)
    out = []
    for i in range(24):
        if i < 12:
            B = int(rng.choice([8, 15, 30, 60]))
            sizes = [[int(rng.choice([1, 2, 3, 5, 12, 40, 150])) for _ in range(int(rng.choice([1, 2, 3, 6])))] for _ in range(B)]
        else:
            sizes = fw.structure("real" if i < 18 else "small")
        sizes = [g for g in sizes if sum(g) >= 2]          # no one-problem benchmark: svydesign has no counterpart
        target = [0.002, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99, 0.998, 0.03, 0.3, 0.7][i % 12]
        runs = 1 + i % 2
        base = math.log(target / (1.0 - target))
        values = []
        for g in sizes:
            lb = base + rng.normal(0.0, 1.0)
            values.append([rng.binomial(runs, expit(lb + rng.normal(0.0, 0.5) + rng.normal(0.0, 1.0, n))) / runs for n in g])
        out.append({"id": i, "values": values})
    return out


def write_validation(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    mine = []
    for ds in validation_datasets():
        values = ds["values"]
        groups = [[ag.SetStat(float(x.size), float(x.sum()), float((x * x).sum())) for x in g] for g in values]
        cand = candidates(groups)
        nb = np.array([sum(x.size for x in g) for g in values], float)
        w = np.sqrt(nb) / np.sqrt(nb).sum()
        rows = ["y,stratum,pw"]
        for b, g in enumerate(values):
            for x, lab in zip(g, stratum_labels(g)):
                rows += [f"{float(v)!r},b{b}h{int(h)},{float(w[b] / nb[b])!r}" for v, h in zip(x, lab)]
        with open(os.path.join(out_dir, f"ds{ds['id']:02d}.csv"), "w") as fh:
            fh.write("\n".join(rows) + "\n")
        mine.append({"id": ds["id"], "p": cand["p"], "se": cand["se"], "beta": list(cand["beta"]), "logit": list(cand["logit"]),
                     "N": cand["N"], "H": cand["H"]})
    json.dump(mine, open(os.path.join(out_dir, "mine.json"), "w"), indent=1)


def compare_validation(out_dir: str) -> dict[str, Any]:
    mine = {m["id"]: m for m in json.load(open(os.path.join(out_dir, "mine.json")))}
    ref = {r["id"]: r for r in json.load(open(os.path.join(out_dir, "ref.json")))}
    worst: dict[str, Any] = {}
    rows = []
    for i, m in sorted(mine.items()):
        r = ref[i]
        d = {"p": abs(m["p"] - r["p"]), "se": abs(m["se"] / r["se"] - 1) if r["se"] > 0 else abs(m["se"]),
             "beta": max(abs(a - b) for a, b in zip(m["beta"], r["beta"])),
             "logit": max(abs(a - b) for a, b in zip(m["logit"], r["logit"]))}
        rows.append({"id": i, "p": m["p"], **d})
        for k, v in d.items():
            if v > worst.get(k, (-1.0, None))[0]:
                worst[k] = (v, i)
    return {"rows": rows, "worst": worst}


# ---- the criteria ------------------------------------------------------------------------------------------------------------
def decide(synthetic: str, plasmode: str) -> dict[str, Any]:
    from scipy import stats
    S = json.load(open(synthetic))["rows"]
    P = json.load(open(plasmode))["rows"]
    out: dict[str, Any] = {}
    for cand in CANDIDATES:
        cells = [(r, r[cand]) for r in S + P]
        R = cells[0][0]["R"]
        floor = 0.95 - 2 * math.sqrt(0.95 * 0.05 / R)
        below = [(r, c) for r, c in cells if c["cover"] < floor]
        far = [(r, c) for r, c in cells if c["cover"] < floor - 2 * c["se"]]
        K = len(cells)
        p_below = float(stats.binom.cdf(math.ceil(R * floor) - 1, R, 0.95))
        limit_b = K * p_below + 2 * math.sqrt(K * p_below * (1 - p_below))
        out[cand] = {"cells": K, "floor": floor, "below": len(below), "expected_below": K * p_below, "limit_b": limit_b,
                     "far_below": [{k: r[k] for k in r if k not in CANDIDATES} | {"cover": c["cover"], "se": c["se"]} for r, c in far],
                     "a": not far, "b": len(below) <= limit_b,
                     "min_cover": min(c["cover"] for _, c in cells), "max_cover": max(c["cover"] for _, c in cells)}
    Rs = sum(r["R"] for r in S)
    null_syn = sum(r["null_count"] for r in S) / Rs
    lim_syn = 0.05 + 2 * math.sqrt(0.05 * 0.95 / Rs)
    null_p = [{"metric": r["metric"], "design": r["design"], "rate": r["null"], "limit": 0.05 + 2 * math.sqrt(0.05 * 0.95 / r["R"])} for r in P]
    c_ok = null_syn <= lim_syn and all(x["rate"] <= x["limit"] for x in null_p)
    out["null"] = {"synthetic": null_syn, "synthetic_limit": lim_syn, "plasmode": null_p, "c": c_ok,
                   "synthetic_cells_above_0.0654": sum(r["null"] > 0.05 + 2 * math.sqrt(0.05 * 0.95 / r["R"]) for r in S)}
    out["primary_passes"] = out["beta"]["a"] and out["beta"]["b"] and c_ok
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["validate-data", "validate-compare", "synthetic", "plasmode", "decide"])
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--synthetic", default=None)
    ap.add_argument("--plasmode", default=None)
    a = ap.parse_args()
    if a.what == "validate-data":
        write_validation(a.out)
    elif a.what == "validate-compare":
        res = compare_validation(a.out)
        json.dump(res, open(os.path.join(a.out, "compare.json"), "w"), indent=1)
        print(json.dumps(res["worst"], indent=1))
    elif a.what == "decide":
        res = decide(a.synthetic, a.plasmode)
        json.dump(res, open(a.out, "w"), indent=1)
        print(json.dumps({k: v for k, v in res.items()}, indent=1)[:6000])
    else:
        run(a.what, a.out, a.workers)


if __name__ == "__main__":
    main()
