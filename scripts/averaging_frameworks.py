"""Averaging frameworks compared: a research study of how srbf could average a metric over benchmarks > subsets >
problems, and with which interval. Nothing here is used by the package or the explorer.

PRE-REGISTRATION (fixed before any run; seed and metrics below).

Two questions, each with its own estimand:

  T_cond, "these benchmarks": benchmarks and subsets fixed, problems sampled within subsets.
      theta_c = sum_b w_b mu_b,  w_b = sqrt(n_b) / sum sqrt(n_b),  mu_b = sum_s (n_s / n_b) mu_s
      (every problem of a benchmark counts the same; mu_s the subset's true mean).
  T_pop, "benchmarks like these": benchmarks, subsets and problems all random.
      mu = the mean of the benchmark distribution, the intercept of the three-level model. The fixed-weight estimator's
      estimand is E[sum_b w_b mu_b], equal to mu when benchmark means do not depend on size; where they do (the
      size-correlated settings), the difference of the estimands is reported as such.

Estimators (all with weights fixed by the design, except B1):

  A   (T_cond) theta_A = sum_b w_b ybar_b, ybar_b the mean of all the benchmark's problems. Variance: stratified
      (Cochran), the subsets as strata: Var = sum_b w_b^2 sum_h (n_h / n_b)^2 s_h^2 / n_h. Collapsed strata (fixed rule):
      a benchmark's single-problem subsets form one stratum together; if that stratum holds one problem only, it joins
      the benchmark's largest other subset. A benchmark of one problem in total takes the df-weighted pooled variance
      within subsets over all subsets, sum (n - 1) s^2 / sum (n - 1), with its sum (n - 1) degrees of freedom.
      Interval with Welch-Satterthwaite degrees of freedom over the strata terms (n_h - 1 each); sum (n - 1) where that
      is undefined.
  B1  (T_pop) the three-level linear mixed model y = mu + b_B + s_S + e, homoscedastic e, fitted by REML; the interval
      for mu with Satterthwaite degrees of freedom (lmerTest's default) and, separately, with Kenward-Roger (pbkrtest).
      Closed forms per subset and benchmark (Sherman-Morrison); checked against lme4, lmerTest and pbkrtest.
  B2  (T_pop) theta_A's point estimate, benchmarks as clusters: the CR2 cluster-robust variance with Satterthwaite
      degrees of freedom (Bell and McCaffrey 2002; Pustejovsky and Tipton 2018), the working model of clubSandwich's
      default for a weighted lm; checked against clubSandwich.
  today  srbf.aggregate.combine_nested, scored against its own target (the weighted average of the subsets' true
      means with its own weights).

Simulations (seed FRAMEWORKS_SEED = 20261130, new):
  synthetic  the 60 settings of scripts/averaging_simulation.py's coverage mode (three structures x five spreads x four
             kinds of within-subset spread) plus 15 with size-correlated benchmark means (benchmark mean shifted by
             gamma = 0.5 times its standardised log size; the three structures x five spreads, equal spreads within),
             in two designs: "cond" (4 draws of the benchmarks and subsets x 200 redraws of the problems) and "pop"
             (800 replicates, everything drawn anew), R = 800 per setting and design.
  plasmode   (Franklin et al. 2014) the next release's structure as srbf.aggregate.nest averages it (113 benchmarks,
             201 subsets: subsets of one name merged across a benchmark's catalogs; real sizes) with values resampled from the public 2026-09 per-problem values
             (data/2026-09/pv, the release's public files; no private overlay): log10 FVU on validation (bimodal at the
             floor) and token F1, each method T8-120M at its largest budget, and the paired difference of log10 FVU
             between T8-120M and PySR at their largest budgets; a null difference (both arms drawn independently from
             T8-120M's values in the same real set). "cond": every benchmark is given one real set's distribution, fixed,
             and its problems are resampled; "pop": the benchmarks' real sets are also drawn with replacement in every
             replicate. Truth from the real distributions. R = 800 per setting and design.
Metrics, per estimator, target, setting and design: coverage of the estimator's own target with its Monte Carlo SE,
mean interval width, bias and RMSE; for paired differences coverage and the rate of intervals excluding 0 under the
null.

usage: python scripts/averaging_frameworks.py {synthetic,plasmode,validate-data,public} OUT [--workers K] [--reps R]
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
from scipy import optimize, stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))   # this checkout's srbf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from srbf import aggregate as ag  # noqa: E402

FRAMEWORKS_SEED = 20261130
RELEASE_JSON = os.path.expanduser("~/srbf_eval_local/benchmark_audit_2026-11-27/next_release_catalogs.json")


# ---- data: subset-level sufficient statistics -----------------------------------------------------------------------
class Data:
    """Subsets' counts, sums and sums of squares, with each subset's benchmark."""

    def __init__(self, groups: Any) -> None:
        groups = [[st for st in g if st.n > 0] for g in groups]
        groups = [g for g in groups if g]
        self.groups = groups
        self.n = np.array([st.n for g in groups for st in g], float)
        self.s1 = np.array([st.s1 for g in groups for st in g], float)
        self.s2 = np.array([st.s2 for g in groups for st in g], float)
        self.b = np.array([j for j, g in enumerate(groups) for _ in g])
        self.B = len(groups)
        self.ybar = self.s1 / self.n
        self.ss = np.maximum(0.0, self.s2 - self.s1 ** 2 / self.n)
        self.nb = np.bincount(self.b, self.n, minlength=self.B)
        self.N = float(self.n.sum())
        self.dfp = float((self.n - 1).sum())
        self.pooled = float(self.ss.sum() / self.dfp) if self.dfp > 0 else 0.0


def interval(est: float, var: float, df: float) -> tuple[float, float]:
    half = stats.t.ppf(0.975, max(df, 1e-9)) * math.sqrt(max(var, 0.0))
    return est - half, est + half


def satterthwaite(terms: list[float], dfs: list[float], fallback: float) -> float:
    var = sum(terms)
    den = sum(t * t / d for t, d in zip(terms, dfs) if t > 0 and d > 0)
    return var * var / den if var > 0 and den > 0 else max(1.0, fallback)


def design_weights(D: Data) -> np.ndarray:
    r = np.sqrt(D.nb)
    return r / r.sum()


# ---- A: these benchmarks, stratified -----------------------------------------------------------------------------------
def est_A(D: Data) -> dict[str, float]:
    w = design_weights(D)
    ybar_b = np.bincount(D.b, D.s1, minlength=D.B) / D.nb
    theta = float(w @ ybar_b)
    terms: list[float] = []
    dfs: list[float] = []
    for j in range(D.B):
        idx = np.nonzero(D.b == j)[0]
        nb = D.nb[j]
        if nb == 1:
            terms.append(w[j] ** 2 * D.pooled)
            dfs.append(D.dfp)
            continue
        strata = [(D.n[i], D.s1[i], D.s2[i]) for i in idx if D.n[i] >= 2]
        singles = [i for i in idx if D.n[i] == 1]
        if singles:
            merged = (float(len(singles)), float(D.s1[singles].sum()), float(D.s2[singles].sum()))
            if merged[0] >= 2:
                strata.append(merged)
            else:
                k = max(range(len(strata)), key=lambda h: strata[h][0])
                strata[k] = tuple(a + c for a, c in zip(strata[k], merged))  # type: ignore[assignment]
        for nh, s1, s2 in strata:
            var_h = max(0.0, s2 - s1 * s1 / nh) / (nh - 1)
            terms.append(w[j] ** 2 * (nh / nb) ** 2 * var_h / nh)
            dfs.append(nh - 1)
    var = sum(terms)
    df = satterthwaite(terms, dfs, D.dfp)
    lo, hi = interval(theta, var, df)
    return {"est": theta, "var": var, "df": df, "lo": lo, "hi": hi}


def target_cond(D_true_mu: list[list[float]], sizes: list[list[int]]) -> float:
    """theta_c from the subsets' true means and sizes."""
    nb = np.array([sum(g) for g in sizes], float)
    w = np.sqrt(nb) / np.sqrt(nb).sum()
    mu_b = np.array([sum(n * m for n, m in zip(g, mus)) / sum(g) for g, mus in zip(sizes, D_true_mu)])
    return float(w @ mu_b)


# ---- B2: benchmarks like these, design weights, CR2 ----------------------------------------------------------------------
def est_B2(D: Data) -> dict[str, float]:
    """Intercept-only WLS with problem weights w_b / n_b (summing to 1), clustered by benchmark: CR2 with the identity
    working model (clubSandwich's default target for a weighted lm), Satterthwaite degrees of freedom under that model.
    Closed form: with c_b = w_b / n_b and Q = sum_b w_b^2 / n_b, the adjustment of cluster b is 1 / sqrt(1 + n_b Q - 2 w_b)
    on its constant direction, so Var = sum_b w_b^2 (ybar_b - theta)^2 / (1 + n_b Q - 2 w_b)."""
    w = design_weights(D)
    nb = D.nb
    ybar_b = np.bincount(D.b, D.s1, minlength=D.B) / nb
    theta = float(w @ ybar_b)
    Q = float((w * w / nb).sum())
    c = w / nb
    denom = 1.0 + nb * Q - 2.0 * w
    a = 1.0 / np.sqrt(denom)
    var = float((w * w * (ybar_b - theta) ** 2 / denom).sum())
    m = np.outer(a, a) * (np.outer(w, w) * (Q - c[:, None] - c[None, :]))
    m[np.diag_indices(D.B)] += a * a * c * c * nb
    df = float(np.trace(m) ** 2 / (m * m).sum())
    lo, hi = interval(theta, var, df)
    return {"est": theta, "var": var, "df": df, "lo": lo, "hi": hi}


# ---- B1: the three-level linear mixed model by REML -------------------------------------------------------------------------
def _parts(D: Data, tb2: float, ts2: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = 1.0 + ts2 * D.n
    a_b = np.bincount(D.b, D.n / d, minlength=D.B)
    c_b = np.bincount(D.b, D.n * D.ybar / d, minlength=D.B)
    return d, a_b, c_b


def _reml_pieces(D: Data, tb: float, ts: float) -> tuple[float, float, float, float]:
    """(log det V~, X' V~^-1 X, mu_hat, r' V~^-1 r) for V = sigma^2 V~, V~ = I + ts^2 Z Z' + tb^2 J (lme4's relative
    factors theta = (tb, ts))."""
    tb2, ts2 = tb * tb, ts * ts
    d, a_b, c_b = _parts(D, tb2, ts2)
    f = 1.0 / (1.0 + tb2 * a_b)
    xvx = float((a_b * f).sum())
    mu = float((c_b * f).sum() / xvx)
    r = D.ybar - mu
    q1 = np.bincount(D.b, D.n * r * r / d, minlength=D.B)
    e = np.bincount(D.b, D.n * r / d, minlength=D.B)
    quad = float(D.ss.sum() + (q1 - tb2 * e * e * f).sum())
    logdet = float(np.log(d).sum() + np.log1p(tb2 * a_b).sum())
    return logdet, xvx, mu, quad


def reml_profiled(D: Data, theta: Any) -> float:
    logdet, xvx, _mu, quad = _reml_pieces(D, float(theta[0]), float(theta[1]))
    s2 = quad / (D.N - 1)
    return logdet + math.log(xvx) + (D.N - 1) * (1.0 + math.log(2 * math.pi * s2))


def reml_deviance(D: Data, tb: float, ts: float, sigma: float) -> float:
    logdet, xvx, _mu, quad = _reml_pieces(D, tb, ts)
    s2 = sigma * sigma
    return D.N * math.log(s2) + logdet + math.log(xvx / s2) + quad / s2 + (D.N - 1) * math.log(2 * math.pi)


def nested(D: Data) -> bool:
    """Whether some benchmark has two subsets: otherwise the subset level is not identified and the model has two."""
    return bool((np.bincount(D.b, minlength=D.B) > 1).any())


def fit_B1(D: Data) -> tuple[float, float, float]:
    """REML (tb, ts, sigma), the relative factors on [0, inf) as lme4 constrains them (ts = 0 without nesting)."""
    best = None
    three = nested(D)
    starts = ((1.0, 1.0), (0.1, 1.0), (1.0, 0.1), (0.01, 0.01), (3.0, 3.0)) if three else ((1.0,), (0.1,), (0.01,), (3.0,))
    for start in starts:
        r = optimize.minimize(lambda x: reml_profiled(D, (x[0], x[1] if three else 0.0)), start, method="L-BFGS-B",
                              bounds=[(0.0, None)] * len(start))
        if best is None or r.fun < best.fun:
            best = r
    assert best is not None
    tb, ts = float(best.x[0]), float(best.x[1]) if three else 0.0
    _logdet, _xvx, _mu, quad = _reml_pieces(D, tb, ts)
    return tb, ts, math.sqrt(quad / (D.N - 1))


def _hessian(f: Any, x: np.ndarray, h: np.ndarray) -> np.ndarray:
    k = len(x)
    H = np.zeros((k, k))
    f0 = f(x)
    for i in range(k):
        for j in range(i, k):
            if i == j:
                e = np.zeros(k)
                e[i] = h[i]
                H[i, i] = (f(x + e) - 2 * f0 + f(x - e)) / h[i] ** 2
            else:
                ei, ej = np.zeros(k), np.zeros(k)
                ei[i], ej[j] = h[i], h[j]
                H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h[i] * h[j])
    return H


def est_B1(D: Data, kr: bool = True) -> dict[str, Any]:
    """REML fit; Satterthwaite degrees of freedom as lmerTest computes them (the Hessian of the REML deviance in
    (theta, sigma), the gradient of Var(mu) there), and Kenward-Roger as pbkrtest computes it (variance components as
    the parameters, the expected information)."""
    tb, ts, sigma = fit_B1(D)
    _logdet, xvx, mu, _quad = _reml_pieces(D, tb, ts)
    var = sigma * sigma / xvx
    three = nested(D)
    x0 = np.array([tb, ts, sigma] if three else [tb, sigma])

    def full(x: np.ndarray) -> tuple[float, float, float]:
        return (x[0], x[1], x[2]) if three else (x[0], 0.0, x[1])
    h = np.maximum(1e-4 * np.abs(x0), 1e-5)
    H = _hessian(lambda x: reml_deviance(D, *full(x)), x0, h)

    def varmu(x: np.ndarray) -> float:
        tb_, ts_, s_ = full(x)
        return s_ ** 2 / _reml_pieces(D, tb_, ts_)[1]
    g = np.array([(varmu(x0 + e) - varmu(x0 - e)) / (2 * e[i]) for i, e in enumerate(np.diag(h))])
    try:
        A = 2.0 * np.linalg.inv(H)
        df_s = float(2 * var * var / (g @ A @ g))
    except np.linalg.LinAlgError:
        df_s = math.nan
    out: dict[str, Any] = {"est": mu, "var": var, "df": df_s, "tb": tb, "ts": ts, "sigma": sigma}
    out["lo"], out["hi"] = interval(mu, var, df_s if math.isfinite(df_s) and df_s > 0 else D.dfp)
    if kr:
        out.update(kenward_roger(D, sigma * sigma * tb * tb, sigma * sigma * ts * ts, sigma * sigma, three))
        out["lo_kr"], out["hi_kr"] = interval(mu, out["var_kr"], out["df_kr"])
    return out


def kenward_roger(D: Data, vB: float, vS: float, ve: float, three: bool = True) -> dict[str, float]:
    """Kenward-Roger for the intercept of the three-level model, in the reduced form per benchmark: on the span of its
    subset indicators (orthonormal basis Z N^-1/2) V_b = ve I + vS N + vB m m' (m = sqrt(n_s)), and ve I on the rest,
    where X has no part. G = (J, Z Z', I) for (vB, vS, ve). With one fixed effect the scale factor is 1 and the
    degrees of freedom are 2 / A, A = sum_ij W_ij P_i P_j Phi^2. Benchmarks of the same number of subsets are handled
    together (stacked small matrices)."""
    Phi_inv = 0.0
    P = np.zeros(3)
    Qm = np.zeros((3, 3))
    T = np.zeros((3, 3))          # tr(V^-1 G_i V^-1 G_j)
    counts = np.bincount(D.b, minlength=D.B)
    order = np.argsort(D.b, kind="stable")
    starts = np.concatenate([[0], np.cumsum(counts)])
    for S in np.unique(counts):
        js = np.nonzero(counts == S)[0]
        n = np.stack([D.n[order[starts[j]:starts[j] + S]] for j in js])            # k x S
        m = np.sqrt(n)
        eye = np.broadcast_to(np.eye(S), (len(js), S, S))
        M = eye * (ve + vS * n)[:, :, None] + vB * m[:, :, None] * m[:, None, :]
        Mi = np.linalg.inv(M)
        Mim = np.einsum("kst,kt->ks", Mi, m)
        Phi_inv += float(np.einsum("ks,ks->", m, Mim))
        u = [m * np.einsum("ks,ks->k", m, Mim)[:, None], n * Mim, Mim]            # G_a Mim
        P -= np.array([float(np.einsum("ks,ks->", Mim, ua)) for ua in u])
        MiG = [np.einsum("kst,kt,ku->ksu", Mi, m, m), Mi * n[:, None, :], Mi]   # Mi G_a
        for a_ in range(3):
            for b_ in range(3):
                Qm[a_, b_] += float(np.einsum("ks,kst,kt->", u[a_], Mi, u[b_]))
                T[a_, b_] += float(np.einsum("kij,kji->", MiG[a_], MiG[b_]))
        T[2, 2] += float((D.nb[js] - S).sum()) / (ve * ve)
    if not three:   # no subset level: drop its component
        keep = [0, 2]
        P, Qm, T = P[keep], Qm[np.ix_(keep, keep)], T[np.ix_(keep, keep)]
    Phi = 1.0 / Phi_inv
    IE = T - 2 * Phi * Qm + Phi * Phi * np.outer(P, P)       # tr(P_V G_i P_V G_j)
    W = 2.0 * np.linalg.pinv(IE)
    Lam = Phi * float((W * (Qm - Phi * np.outer(P, P))).sum()) * Phi
    A = float((W * np.outer(P, P)).sum()) * Phi * Phi
    return {"var_kr": Phi + 2 * Lam, "df_kr": 2.0 / A if A > 0 else math.inf}


def _kenward_roger_loop(D: Data, vB: float, vS: float, ve: float) -> dict[str, float]:
    """kenward_roger one benchmark at a time (the check of the stacked version)."""
    Phi_inv, P, Qm, T = 0.0, np.zeros(3), np.zeros((3, 3)), np.zeros((3, 3))
    for j in range(D.B):
        n = D.n[D.b == j]
        m = np.sqrt(n)
        Mi = np.linalg.inv(np.diag(ve + vS * n) + vB * np.outer(m, m))
        G = [np.outer(m, m), np.diag(n), np.eye(len(n))]
        Mim = Mi @ m
        Phi_inv += float(m @ Mim)
        for a_ in range(3):
            P[a_] -= float(Mim @ G[a_] @ Mim)
            for b_ in range(3):
                Qm[a_, b_] += float(Mim @ G[a_] @ Mi @ G[b_] @ Mim)
                T[a_, b_] += float(np.trace(Mi @ G[a_] @ Mi @ G[b_]))
        T[2, 2] += (D.nb[j] - len(n)) / (ve * ve)
    Phi = 1.0 / Phi_inv
    IE = T - 2 * Phi * Qm + Phi * Phi * np.outer(P, P)
    W = 2.0 * np.linalg.pinv(IE)
    Lam = Phi * float((W * (Qm - Phi * np.outer(P, P))).sum()) * Phi
    A = float((W * np.outer(P, P)).sum()) * Phi * Phi
    return {"var_kr": Phi + 2 * Lam, "df_kr": 2.0 / A if A > 0 else math.inf}


# ---- today's estimator ------------------------------------------------------------------------------------------------------
def est_today(D: Data) -> dict[str, Any]:
    c = ag.combine_nested(D.groups, "normal")
    assert c is not None and c.subset_weights is not None
    return {"est": c.mu, "lo": c.lo, "hi": c.hi, "subset_weights": c.subset_weights}


def groups_from_values(values: list[list[np.ndarray]]) -> list[list[Any]]:
    return [[ag.SetStat(len(x), float(x.sum()), float((x * x).sum())) for x in g] for g in values]


# ---- structures -------------------------------------------------------------------------------------------------------------
def release_structure() -> list[list[int]]:
    """The next release as srbf.aggregate.nest averages it: 113 benchmarks of 201 subsets (subsets of one name merged
    across a benchmark's catalogs), each subset's number of problems."""
    d = json.load(open(RELEASE_JSON))
    by: dict[str, dict[str, int]] = {}
    for c in d["release"]:
        for name, n in c["subsets"].items():
            sub = by.setdefault(c["benchmark"], {})
            sub[name] = sub.get(name, 0) + int(n)
    return [list(v.values()) for v in by.values()]


# ---- validation against the R reference implementations ---------------------------------------------------------------------
def validation_datasets() -> list[dict[str, Any]]:
    """24 datasets: random structures of 8 to 60 benchmarks, the release's structure with every subset capped at 25
    problems (Kenward-Roger needs pbkrtest's dense N x N matrices), and the release's structure at its real sizes
    (14,271 problems; Kenward-Roger not computed). Random effects, heteroscedastic noise, spreads at zero too."""
    rng = np.random.default_rng(20261131)
    out = []
    release = release_structure()
    for i in range(24):
        if i < 18:
            B = int(rng.choice([8, 15, 30, 60]))
            sizes = [[int(rng.choice([1, 2, 3, 5, 12, 40, 150])) for _ in range(int(rng.choice([1, 1, 2, 3, 6])))] for _ in range(B)]
        elif i < 22:
            sizes = [[min(n, 25) for n in g] for g in release]
        else:
            sizes = release
        tb, ts = [(1.0, 1.0), (0.0, 1.0), (1.0, 0.0), (0.3, 0.3), (2.0, 0.5), (0.0, 0.0)][i % 6]
        values = []
        for g in sizes:
            ub = rng.normal(0.0, tb)
            values.append([rng.normal(ub + rng.normal(0.0, ts), math.exp(rng.normal(0.0, 0.5)), n) for n in g])
        out.append({"id": i, "sizes": sizes, "values": values, "kr": i < 22})
    # added after the first 24 (same generator, so those are unchanged): benchmarks of one subset each, the two-level
    # model the public 2026-09 data needs (29 sets there)
    for i, B in ((24, 29), (25, 29), (26, 8)):
        sizes = [[int(rng.choice([3, 12, 25, 40, 60]))] for _ in range(B)]
        tb = (1.0, 0.0, 2.0)[i - 24]
        values = [[rng.normal(rng.normal(0.0, tb), math.exp(rng.normal(0.0, 0.5)), g[0])] for g in sizes]
        out.append({"id": i, "sizes": sizes, "values": values, "kr": True})
    return out


def write_validation(out_dir: str, ids: set[int] | None = None) -> None:
    os.makedirs(out_dir, exist_ok=True)
    mine = []
    for ds in validation_datasets():
        if ids is not None and ds["id"] not in ids:
            continue
        rows = ["y,bench,sub,w"]
        nb = [sum(g) for g in ds["sizes"]]
        sq = np.sqrt(np.array(nb, float))
        wb = sq / sq.sum()
        for j, g in enumerate(ds["values"]):
            for k, x in enumerate(g):
                rows += [f"{float(v)!r},b{j},b{j}s{k},{float(wb[j] / nb[j])!r}" for v in x]
        with open(os.path.join(out_dir, f"ds{ds['id']:02d}.csv"), "w") as fh:
            fh.write("\n".join(rows) + "\n")
        D = Data(groups_from_values(ds["values"]))
        b1 = est_B1(D, kr=ds["kr"])
        b2 = est_B2(D)
        mine.append({"id": ds["id"], "kr": ds["kr"], "N": D.N, "B": D.B, "S": len(D.n), "mu": b1["est"],
                     "se": math.sqrt(b1["var"]), "df": b1["df"], "theta": [b1["tb"], b1["ts"]], "sigma": b1["sigma"],
                     "se_kr": math.sqrt(b1["var_kr"]) if ds["kr"] else None, "df_kr": b1.get("df_kr") if ds["kr"] else None,
                     "b2_est": b2["est"], "b2_se": math.sqrt(b2["var"]), "b2_df": b2["df"]})
    json.dump(mine, open(os.path.join(out_dir, "mine.json"), "w"), indent=1)


def compare_validation(out_dir: str) -> dict[str, Any]:
    mine = {m["id"]: m for m in json.load(open(os.path.join(out_dir, "mine.json")))}
    ref = {r["id"]: r for r in json.load(open(os.path.join(out_dir, "ref.json")))}
    rows: list[dict[str, Any]] = []
    worst: dict[str, tuple[float, Any]] = {}
    for i, m in sorted(mine.items()):
        r = ref[i]
        diff = {"mu": abs(m["mu"] - r["mu"]) / max(1e-12, r["se"]), "se": abs(m["se"] / r["se"] - 1),
                "df": abs(m["df"] / r["df"] - 1), "b2_est": abs(m["b2_est"] - r["b2_est"]) / max(1e-12, r["b2_se"]),
                "b2_se": abs(m["b2_se"] / r["b2_se"] - 1), "b2_df": abs(m["b2_df"] / r["b2_df"] - 1)}
        if m["kr"]:
            diff.update({"se_kr": abs(m["se_kr"] / r["se_kr"] - 1), "df_kr": abs(m["df_kr"] / r["df_kr"] - 1)})
        rows.append({"id": i, "N": m["N"], "B": m["B"], "S": m["S"], **{k: float(v) for k, v in diff.items()},
                     "theta_mine": m["theta"], "theta_ref": r["theta"]})
        for k, v in diff.items():
            if v > worst.get(k, (-1, None))[0]:
                worst[k] = (float(v), i)
    return {"rows": rows, "worst": worst}


def structure(kind: str) -> list[list[int]]:
    """The structures of scripts/averaging_simulation.py's coverage mode: "release" (145 benchmarks, 255 subsets: the
    release before sibling sets were merged), "small" (29, 38), "tiny" (145, 255, four subsets in five of 1 to 4
    problems); "real" is the next release (113, 201)."""
    if kind == "real":
        return release_structure()
    if kind == "tiny":
        rng = np.random.default_rng(20261128)
        counts = [1] * 95 + [2] * 25 + [3] * 12 + [4] * 8 + [6] * 3 + [12] * 2
        return [[int(rng.integers(1, 5)) if rng.random() < 0.8 else int(round(10 ** rng.uniform(1, 3))) for _ in range(c)]
                for c in counts]
    rng = np.random.default_rng(20261127 if kind == "release" else 20260927)
    counts = [1] * 95 + [2] * 25 + [3] * 12 + [4] * 8 + [6] * 3 + [12] * 2 if kind == "release" else [1] * 22 + [2] * 5 + [3] * 2
    sizes = [[int(round(10 ** rng.uniform(0, 3))) for _ in range(c)] for c in counts]
    sizes[0][0] = 5301
    return sizes


SPREADS = [(1.0, 0.0), (1.0, 0.3), (1.0, 1.0), (0.3, 1.0), (0.0, 1.0)]
SDS = ("equal", "lognormal-0.5", "lognormal-1", "mean-correlated")
KINDS3 = ("release", "small", "tiny")
GAMMA = 0.5
ESTIMATORS = ("A", "B1-S", "B1-KR", "B2", "today")


def _size_z(sizes: list[list[int]]) -> np.ndarray:
    lz = np.log(np.array([sum(g) for g in sizes], float))
    return (lz - lz.mean()) / (lz.std() or 1.0)


def _truth(sizes: list[list[int]], tb: float, ts: float, sd_kind: str, gamma: float, rng: Any) -> tuple[list[list[float]], list[list[float]]]:
    z = _size_z(sizes)
    mus = [[float(rng.normal(ub, ts)) for _ in g] for g, ub in ((g, gamma * zj + rng.normal(0.0, tb)) for g, zj in zip(sizes, z))]
    flat = np.array([m for g in mus for m in g])
    if sd_kind == "equal":
        sds = np.ones(flat.size)
    elif sd_kind.startswith("lognormal"):
        sds = np.exp(rng.normal(0.0, float(sd_kind.split("-")[1]), flat.size))
    else:
        sds = np.exp(0.5 * (flat - flat.mean()) / (flat.std() or 1.0))
    out, at = [], 0
    for g in sizes:
        out.append([float(x) for x in sds[at:at + len(g)]])
        at += len(g)
    return mus, out


def _score(D: Data, sizes: list[list[int]], mus: list[list[float]], kr: bool) -> dict[str, dict[str, float]]:
    """Every estimator on one dataset: (est, lo, hi) and its own target where it depends on the data (today's)."""
    a, b1, b2, t = est_A(D), est_B1(D, kr=kr), est_B2(D), est_today(D)
    out = {"A": {"est": a["est"], "lo": a["lo"], "hi": a["hi"]},
           "B1-S": {"est": b1["est"], "lo": b1["lo"], "hi": b1["hi"]},
           "B2": {"est": b2["est"], "lo": b2["lo"], "hi": b2["hi"]},
           "today": {"est": t["est"], "lo": t["lo"], "hi": t["hi"],
                     "own": sum(w * m for ws, ms in zip(t["subset_weights"], mus) for w, m in zip(ws, ms))}}
    if kr:
        out["B1-KR"] = {"est": b1["est"], "lo": b1["lo_kr"], "hi": b1["hi_kr"]}
    return out


def synthetic_task(args: Any) -> dict[str, Any]:
    """One setting x design x draw: R redraws, every estimator, every target. design "cond": the benchmarks' and subsets'
    true means and spreads fixed in the draw, problems redrawn; "pop": everything drawn anew in every replicate."""
    design, kind, tb, ts, sd_kind, gamma, draw, reps = args
    sizes = structure(kind)
    rng = np.random.default_rng([FRAMEWORKS_SEED, ("cond", "pop").index(design), KINDS3.index(kind), SPREADS.index((tb, ts)),
                                 SDS.index(sd_kind), int(gamma > 0), draw])
    z = _size_z(sizes)
    nb = np.array([sum(g) for g in sizes], float)
    w = np.sqrt(nb) / np.sqrt(nb).sum()
    b2_estimand = float(gamma * (w @ z))           # E[sum w_b mu_b] - mu
    fixed = _truth(sizes, tb, ts, sd_kind, gamma, rng) if design == "cond" else None
    rec: dict[str, Any] = {e: {"est": [], "lo": [], "hi": [], "target": []} for e in ESTIMATORS}
    rec["today_own"] = []
    for _ in range(reps):
        mus, sds = fixed if fixed is not None else _truth(sizes, tb, ts, sd_kind, gamma, rng)
        values = [[rng.normal(m, sd, n) for n, m, sd in zip(g, ms, ss)] for g, ms, ss in zip(sizes, mus, sds)]
        D = Data(groups_from_values(values))
        sc = _score(D, sizes, mus, kr=True)
        th_c = target_cond(mus, sizes)
        for e in ESTIMATORS:
            r = sc[e]
            target = th_c if e == "A" else (r["own"] if e == "today" else 0.0)   # B1, B2: mu = 0
            for f_ in ("est", "lo", "hi"):
                rec[e][f_].append(r[f_])
            rec[e]["target"].append(target)
        rec["today_own"].append(sc["today"]["own"])
        rec.setdefault("theta_c", []).append(th_c)
    return {"design": design, "kind": kind, "tau_B": tb, "tau_S": ts, "sd": sd_kind, "gamma": gamma, "draw": draw,
            "reps": reps, "b2_estimand_shift": b2_estimand, **rec}


def summarize(results: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    """Per setting (keys) and estimator: coverage of its own target with the Monte Carlo SE, mean width, bias, RMSE;
    for B1 and B2 also coverage of theta_c, and for B2 of its estimand E[sum w mu_b] (= mu + gamma sum w z)."""
    by: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in results:
        by.setdefault(tuple(r[k] for k in keys), []).append(r)
    rows = []
    for key, rs in sorted(by.items(), key=lambda kv: str(kv[0])):
        for e in ESTIMATORS:
            if e not in rs[0] or not rs[0][e]["est"]:
                continue
            est = np.concatenate([np.asarray(r[e]["est"]) for r in rs])
            lo = np.concatenate([np.asarray(r[e]["lo"]) for r in rs])
            hi = np.concatenate([np.asarray(r[e]["hi"]) for r in rs])
            tgt = np.concatenate([np.asarray(r[e]["target"]) for r in rs])
            hit = (lo <= tgt) & (tgt <= hi)
            R = hit.size
            row = {**dict(zip(keys, key)), "estimator": e, "R": R, "cover": float(hit.mean()),
                   "se": float(math.sqrt(hit.mean() * (1 - hit.mean()) / R)), "width": float((hi - lo).mean()),
                   "bias": float((est - tgt).mean()), "rmse": float(np.sqrt(((est - tgt) ** 2).mean())),
                   "excludes_0": float(((lo > 0) | (hi < 0)).mean())}
            if e in ("B1-S", "B1-KR", "B2") and "theta_c" in rs[0]:
                th = np.concatenate([np.asarray(r["theta_c"]) for r in rs])
                row["cover_theta_c"] = float(((lo <= th) & (th <= hi)).mean())
            if e == "B2" and "b2_estimand_shift" in rs[0]:
                shift = float(rs[0]["b2_estimand_shift"])
                row["estimand_shift"] = shift
                row["cover_estimand"] = float(((lo <= tgt + shift) & (tgt + shift <= hi)).mean())
            rows.append(row)
    return rows


# ---- plasmode: real per-problem values of the public 2026-09 release ---------------------------------------------------------
SITE_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results-site", "data", "2026-09")


def _load_js_object(path: str) -> Any:
    """The object a pv/ file assigns: ...R["<release>"]["<name>"]={...};})();"""
    text = open(path).read()
    start = text.index("]=", text.rindex('R["')) + 2
    return json.loads(text[start:text.rindex(";})();")])


def _column(c: dict[str, str], n: int) -> np.ndarray:
    import base64
    u = np.frombuffer(base64.b64decode(c["u"] if "u" in c else c["f"]), dtype="<f8")
    if "f" in c:
        return u.copy()
    if "i" not in c:
        return np.full(n, u[0])
    idx = np.frombuffer(base64.b64decode(c["i"]), dtype="<u1" if u.size <= 256 else "<u2")
    return u[idx]


def release_payload() -> dict[str, Any]:
    text = open(os.path.join(SITE_DATA, "results.js")).read()
    return json.loads(text[text.index("=") + 1:].strip().rstrip(";"))


def pv_values(method: str, rung: int, key: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{catalog: (problem ids, each problem's value)} of one method at one budget (public pv/ files)."""
    base = os.path.join(SITE_DATA, "pv", method, str(rung))
    frame = _load_js_object(os.path.join(base, "frame.js"))
    vals = _load_js_object(os.path.join(base, key + ".js"))
    out = {}
    for cat, f in frame.items():
        n = int(f["n"])
        ids = np.cumsum(_column(f["ids"], n)) - 1
        out[cat] = (ids.astype(int), _column(vals[cat]["v"][key], n))
    return out


def largest_full_budget(D: dict[str, Any], method: str) -> int:
    cats = {c["key"] for c in D["catalogs"]}
    return max(int(r) for r, cs in D["pv"][method].items() if set(cs) >= cats)


PLASMODE_A, PLASMODE_B = "T8-120M", "PySR"


def plasmode_pools() -> dict[str, list[np.ndarray]]:
    """Per plasmode metric, one pool of per-problem values per real set (2026-09's 29), finite values only:
    log10_fvu_val and f1_score of T8-120M, the paired difference of log10_fvu_val T8-120M - PySR on the problems both
    give a finite value, and T8-120M's log10_fvu_val again for the null (its difference is drawn from two independent
    draws of one pool)."""
    D = release_payload()
    ra, rb = largest_full_budget(D, PLASMODE_A), largest_full_budget(D, PLASMODE_B)
    fa, f1 = pv_values(PLASMODE_A, ra, "log10_fvu_val"), pv_values(PLASMODE_A, ra, "f1_score")
    fb = pv_values(PLASMODE_B, rb, "log10_fvu_val")
    cats = [c["key"] for c in D["catalogs"]]
    pools: dict[str, list[np.ndarray]] = {"log10_fvu_val": [], "f1_score": [], "diff": [], "null": []}
    for c in cats:
        ia, va = fa[c]
        ib, vb = fb[c]
        pools["log10_fvu_val"].append(va[np.isfinite(va)])
        x = f1[c][1]
        pools["f1_score"].append(x[np.isfinite(x)])
        common, pa, pb = np.intersect1d(ia, ib, return_indices=True)
        d = va[pa] - vb[pb]
        pools["diff"].append(d[np.isfinite(d)])
        pools["null"].append(va[np.isfinite(va)])
    return pools


def plasmode_task(args: Any) -> dict[str, Any]:
    metric, design, draw, reps = args
    sizes = structure("real")
    pools = plasmode_pools()[metric]
    means = np.array([0.0 if metric == "null" else p.mean() for p in pools])
    rng = np.random.default_rng([FRAMEWORKS_SEED, 7, ("log10_fvu_val", "f1_score", "diff", "null").index(metric),
                                 ("cond", "pop").index(design), draw])
    fixed = rng.integers(len(pools), size=len(sizes)) if design == "cond" else None
    mu_pop = float(means.mean())
    rec: dict[str, Any] = {e: {"est": [], "lo": [], "hi": [], "target": []} for e in ESTIMATORS}
    for _ in range(reps):
        assign = fixed if fixed is not None else rng.integers(len(pools), size=len(sizes))
        values = []
        for g, a in zip(sizes, assign):
            pool = pools[a]
            if metric == "null":
                values.append([pool[rng.integers(pool.size, size=n)] - pool[rng.integers(pool.size, size=n)] for n in g])
            else:
                values.append([pool[rng.integers(pool.size, size=n)] for n in g])
        mus = [[float(means[a])] * len(g) for g, a in zip(sizes, assign)]
        D = Data(groups_from_values(values))
        sc = _score(D, sizes, mus, kr=True)
        th_c = target_cond(mus, sizes)
        for e in ESTIMATORS:
            r = sc[e]
            target = th_c if e == "A" else (r["own"] if e == "today" else mu_pop)
            for f_ in ("est", "lo", "hi"):
                rec[e][f_].append(r[f_])
            rec[e]["target"].append(target)
        rec.setdefault("theta_c", []).append(th_c)
    return {"metric": metric, "design": design, "draw": draw, "reps": reps, "b2_estimand_shift": 0.0, **rec}


PUBLIC_SLOT = "t10"       # the paired contrasts at 10 s per problem
PUBLIC_PAIRED = ("log10_fvu_val", "mdl_ratio", "expr_length_ratio", "f1_score")


def _all(D: Data) -> dict[str, dict[str, float]]:
    a, b1, b2, t = est_A(D), est_B1(D, kr=True), est_B2(D), est_today(D)
    return {"A": {"est": a["est"], "lo": a["lo"], "hi": a["hi"]}, "B1-S": {"est": b1["est"], "lo": b1["lo"], "hi": b1["hi"]},
            "B1-KR": {"est": b1["est"], "lo": b1["lo_kr"], "hi": b1["hi_kr"]}, "B2": {"est": b2["est"], "lo": b2["lo"], "hi": b2["hi"]},
            "today": {"est": t["est"], "lo": t["lo"], "hi": t["hi"]}}


def public_effect() -> dict[str, Any]:
    """Every estimator on the public 2026-09 data (results.js and paired/, no private overlay): each public method at its
    largest budget complete on every set, every continuous metric averaged over the 29 sets (each a benchmark of one
    subset in that release); the methods' order per metric; and the paired contrasts at 10 s per problem, significant
    where the 95 % interval of the mean difference excludes 0."""
    P = release_payload()
    cats = [c["key"] for c in P["catalogs"]]
    metrics = [m["key"] for m in P["metrics"] if m.get("kind") == "cont" and not m.get("median_via")]
    avg: dict[str, dict[str, Any]] = {}
    for method, cells in P["cells"].items():
        full = [r for r in {r for c in cells.values() for r in c} if all(cells.get(c, {}).get(r, {}).get("state") == "complete" for c in cats)]
        if not full:
            continue
        r = max(full, key=int)
        for k in metrics:
            groups = [[ag.SetStat(t[1], t[2], t[3])] for c in cats if (t := cells[c][r]["m"].get(k)) and t[1] > 0]
            if len(groups) < 2 or all(g[0].s1 == 0 and g[0].s2 == 0 for g in groups):
                continue
            avg.setdefault(k, {})[method] = {"budget": int(r), **_all(Data(groups))}
    order: dict[str, Any] = {}
    for k, by in avg.items():
        ref = sorted(by, key=lambda m: by[m]["today"]["est"])
        order[k] = {"today": ref}
        for e in ("A", "B1-S", "B2"):
            o = sorted(by, key=lambda m: by[m][e]["est"])
            order[k][e] = {"order": o, "kendall_tau": float(stats.kendalltau([ref.index(m) for m in o], range(len(o)))[0]),
                           "moved": [m for i, m in enumerate(o) if ref[i] != m]}
    paired: dict[str, Any] = {}
    for key in PUBLIC_PAIRED:
        text = open(os.path.join(SITE_DATA, "paired", key + ".js")).read()
        cells = json.loads(text[text.index("var P=") + 6:text.index(";Object.keys(P)")])[key]
        out = []
        for pair, per in cells.items():
            if not all(PUBLIC_SLOT in per.get(c, {}) for c in cats):
                continue
            groups = [[ag.SetStat(per[c][PUBLIC_SLOT][0], per[c][PUBLIC_SLOT][1], per[c][PUBLIC_SLOT][2])] for c in cats
                      if per[c][PUBLIC_SLOT][0] > 0]
            res = _all(Data(groups))
            out.append({"pair": pair, **{e: {**v, "significant": bool(v["lo"] > 0 or v["hi"] < 0)} for e, v in res.items()}})
        paired[key] = {"pairs": len(out), "results": out,
                       "significant": {e: sum(r[e]["significant"] for r in out) for e in ESTIMATORS},
                       "flips_vs_today": {e: sum(r[e]["significant"] != r["today"]["significant"] for r in out) for e in ESTIMATORS}}
    return {"averages": avg, "order": order, "paired": paired, "slot": PUBLIC_SLOT}


def tables(synthetic: str | None, plasmode: str | None) -> str:
    """Markdown tables of the summaries: per design and kind of within-subset spread (and the size-correlated
    settings), each estimator's coverage range over the settings, its mean width and RMSE; the plasmode per metric."""
    out: list[str] = []
    if synthetic:
        rows = json.load(open(synthetic))["summary"]
        out.append("| design | spread within subsets | estimator | target | coverage (min-max over settings) | worst MC SE | mean width | mean RMSE |")
        out.append("|---|---|---|---|---|---|---|---|")
        groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for r in rows:
            label = "size-correlated means (equal)" if r["gamma"] > 0 else r["sd"]
            groups.setdefault((r["design"], label, r["estimator"]), []).append(r)
        tgt = {"A": "theta_c", "B1-S": "mu", "B1-KR": "mu", "B2": "mu", "today": "own"}
        for (design, label, e), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), ESTIMATORS.index(kv[0][2]))):
            cov = [r["cover"] for r in rs]
            out.append(f"| {design} | {label} | {e} | {tgt[e]} | {min(cov):.3f}-{max(cov):.3f} | {max(r['se'] for r in rs):.3f} | "
                       f"{np.mean([r['width'] for r in rs]):.4f} | {np.mean([r['rmse'] for r in rs]):.4f} |")
        extra = [r for r in rows if r["estimator"] == "B2" and r["gamma"] > 0]
        if extra:
            out.append("")
            out.append("| design | structure | spread (tau_B, tau_S) | B2 estimand shift gamma sum w z | B2 coverage of mu | of its estimand |")
            out.append("|---|---|---|---|---|---|")
            for r in sorted(extra, key=lambda r: (r["design"], r["kind"], r["tau_B"], r["tau_S"])):
                out.append(f"| {r['design']} | {r['kind']} | {r['tau_B']}, {r['tau_S']} | {r['estimand_shift']:.3f} | {r['cover']:.3f} | {r['cover_estimand']:.3f} |")
    if plasmode:
        rows = json.load(open(plasmode))["summary"]
        out.append("")
        out.append("| metric | design | estimator | coverage | MC SE | mean width | bias | RMSE | intervals excluding 0 |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            out.append(f"| {r['metric']} | {r['design']} | {r['estimator']} | {r['cover']:.3f} | {r['se']:.3f} | {r['width']:.4f} | "
                       f"{r['bias']:+.4f} | {r['rmse']:.4f} | {r['excludes_0']:.3f} |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["synthetic", "plasmode", "validate-data", "validate-compare", "public", "tables"])
    ap.add_argument("--synthetic", default=None)
    ap.add_argument("--plasmode", default=None)
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--ids", default=None, help="validate-data: comma-separated dataset ids (default all)")
    a = ap.parse_args()
    if a.what == "validate-data":
        write_validation(a.out, {int(x) for x in a.ids.split(",")} if a.ids else None)
        return
    if a.what == "validate-compare":
        cmp_ = compare_validation(a.out)
        json.dump(cmp_, open(os.path.join(a.out, "compare.json"), "w"), indent=1)
        print(json.dumps(cmp_["worst"], indent=1))
        return
    if a.what == "public":
        json.dump(public_effect(), open(a.out, "w"), indent=1)
        return
    if a.what == "tables":
        with open(a.out, "w") as fh:
            fh.write(tables(a.synthetic, a.plasmode) + "\n")
        return
    if a.what == "synthetic":
        tasks: list[Any] = [(design, k, tb, ts, sd, 0.0, d, a.reps) for design in ("cond", "pop") for k in KINDS3
                            for tb, ts in SPREADS for sd in SDS for d in range(4)]
        tasks += [(design, k, tb, ts, "equal", GAMMA, d, a.reps) for design in ("cond", "pop") for k in KINDS3
                  for tb, ts in SPREADS for d in range(4)]
        fn: Any = synthetic_task
        keys: tuple[str, ...] = ("design", "kind", "tau_B", "tau_S", "sd", "gamma")
    else:
        tasks = [(m, design, d, a.reps) for m in ("log10_fvu_val", "f1_score", "diff", "null") for design in ("cond", "pop")
                 for d in range(4)]
        fn = plasmode_task
        keys = ("metric", "design")
    with Pool(a.workers) as pool:
        res: list[dict[str, Any]] = []
        for i, r in enumerate(pool.imap_unordered(fn, tasks)):
            res.append(r)
            print(f"{i + 1}/{len(tasks)}", flush=True)
    json.dump({"summary": summarize(res, keys), "seed": FRAMEWORKS_SEED}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
