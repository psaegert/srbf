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
  today  srbf.aggregate.combine_nested (before the design-based average; read from git history, RETIRED_AVERAGE),
         scored against its own target (the weighted average of the subsets' true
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

WEIGHTING-EXPONENT SWEEP FOR A (pre-registered 2026-11-28, committed before any sweep run)

  Estimator A exactly as above (stratified variance, collapsed single-problem strata, the pooled variance for a
  one-problem benchmark, Welch-Satterthwaite df), with the benchmark weights w_b = n_b^q / sum n_b^q,
  q in SWEEP_Q = (0, 0.25, 0.5, 0.75, 1); every problem counts the same within its benchmark at every q. Target: A's
  theta_c at the same q, theta_c(q) = sum_b w_b(q) mu_b. Seed SWEEP_SEED = 20261202 (new).
  Runs: (1) plasmode as above (113 benchmarks / 201 subsets as nest() builds them, public 2026-09 values; log10 FVU,
  F1, the real paired diff, the null), designs pop and cond, R = 800; (2) synthetic: the 60 settings plus the 15
  size-correlated ones, designs cond and pop, R = 800, at every q; first a regression check: the sweep code at q = 0.5
  on the old seed (FRAMEWORKS_SEED) must reproduce A's earlier numbers; (3) the public 2026-09 data (29 benchmarks of
  one subset each) at every q: every method's average and interval width per continuous metric, Kendall tau of the
  ranking against q = 0 and against q = 0.5, the method pairs that change order, and the number of significant gaps out
  of the 66 pairs at 10 s per problem with the pairs that flip significance between q values.
  Metrics per q: coverage with its MC SE (min, max, number of settings below the floor), mean width, bias, RMSE, the
  false-significant rate under the null, power on the real diff (share of intervals excluding 0), the largest single
  benchmark's weight share and the Kish effective number of benchmarks 1 / sum w_b^2 (per structure).

  Decision rule, pre-registered (verbatim):
    1. If q = 0 holds nominal coverage (no setting or plasmode metric below the floor beyond 2 MC SE, and the null
       false-significant rate <= 5 % plus 2 MC SE), the rule selects q = 0, each benchmark equal.
    2. Otherwise it selects the smallest q in the grid that passes the same criteria.
    3. Also state whether rankings and significant gaps are stable across q. Call it stable if Kendall tau >= 0.9
       against q = 0.5 on every metric and at most 3 of 66 pairs flip significance.
    The rule is advisory: the owner decides.
  How it is computed (fixed with the rule, before any run):
    - the floor is the earlier gates' 0.95 - 2 sqrt(0.95 x 0.05 / R) (0.9346 at R = 800); a cell fails when its
      coverage of theta_c(q) is below it. The cells: all 150 synthetic settings (75 x designs cond and pop) and the 8
      plasmode cells (4 metrics x 2 designs).
    - the null false-significant rate is the plasmode null's share of intervals excluding 0, in each design; the limit
      is 0.05 + 2 sqrt(0.05 x 0.95 / R) (0.0654 at R = 800).
    - no q passing: the rule selects none, and the report says so.
    - stable: for every q in the grid, tau(q, 0.5) >= 0.9 on every continuous public metric, and on each of the four
      paired metrics at most 3 of the 66 pairs differ in significance from q = 0.5.
    - informational only, not part of the rule: the number of cells below the floor by more than 2 of their own MC
      SE. A calibrated estimator falls below the floor in a cell with probability about 2.3 %, so about 3.6 of the
      158 cells by chance.

usage: python scripts/averaging_frameworks.py {synthetic,plasmode,validate-data,public} OUT [--workers K] [--reps R]
       python scripts/averaging_frameworks.py {sweep-synthetic,sweep-plasmode} OUT [--seed S] [--qs 0,0.5]
       python scripts/averaging_frameworks.py {sweep-public,sweep-weights} OUT
       python scripts/averaging_frameworks.py sweep-regress OUT --synthetic OLD_SYN --plasmode OLD_PLAS --new-synthetic NEW_SYN --new-plasmode NEW_PLAS
       python scripts/averaging_frameworks.py sweep-decide OUT --new-synthetic SYN --new-plasmode PLAS --public PUB --weights W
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
SWEEP_SEED = 20261202
SWEEP_Q = (0.0, 0.25, 0.5, 0.75, 1.0)
STRUCTURE_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "averaging_structure.json")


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


def size_weights(nb: np.ndarray, q: float = 0.5) -> np.ndarray:
    """w_b = n_b^q / sum n_b^q (q = 0.5 through sqrt, as the study's A and B2 have it)."""
    r = np.sqrt(nb) if q == 0.5 else np.power(nb, q)
    return r / r.sum()


def design_weights(D: Data, q: float = 0.5) -> np.ndarray:
    return size_weights(D.nb, q)


# ---- A: these benchmarks, stratified -----------------------------------------------------------------------------------
def est_A(D: Data, q: float = 0.5) -> dict[str, float]:
    w = design_weights(D, q)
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


def target_cond(D_true_mu: list[list[float]], sizes: list[list[int]], q: float = 0.5) -> float:
    """theta_c from the subsets' true means and sizes."""
    nb = np.array([sum(g) for g in sizes], float)
    w = np.sqrt(nb) / np.sqrt(nb).sum() if q == 0.5 else size_weights(nb, q)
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
RETIRED_AVERAGE = "b11b1c6a2"   # integration/0.22 before the design-based average: the study's "today"
_RETIRED: list[Any] = []


def retired_aggregate() -> Any:
    """srbf.aggregate as it was before the design-based average (the study's "today"), read from git history: the
    estimator is retired from srbf, and the study reproduces it from the commit rather than keeping a copy."""
    if not _RETIRED:
        import subprocess
        import types
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
        src = subprocess.run(["git", "-C", root, "show", f"{RETIRED_AVERAGE}:src/srbf/aggregate.py"], capture_output=True,
                             text=True, check=True).stdout
        mod = types.ModuleType("srbf_aggregate_retired")
        sys.modules[mod.__name__] = mod
        exec(compile(src, f"{RETIRED_AVERAGE}:src/srbf/aggregate.py", "exec"), mod.__dict__)
        _RETIRED.append(mod)
    return _RETIRED[0]


def est_today(D: Data) -> dict[str, Any]:
    c = retired_aggregate().combine_nested(D.groups, "normal")
    assert c is not None and c.subset_weights is not None
    return {"est": c.mu, "lo": c.lo, "hi": c.hi, "subset_weights": c.subset_weights}


def groups_from_values(values: list[list[np.ndarray]]) -> list[list[Any]]:
    return [[ag.SetStat(len(x), float(x.sum()), float((x * x).sum())) for x in g] for g in values]


# ---- structures -------------------------------------------------------------------------------------------------------------
def release_structure() -> list[list[int]]:
    """The next release as srbf.aggregate.nest averages it: 113 benchmarks of 201 subsets (subsets of one name merged
    across a benchmark's catalogs), each subset's number of problems."""
    return [list(g) for g in json.load(open(STRUCTURE_JSON))["real"]]   # written from the benchmark audit of 2026-11-27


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


def summarize(results: list[dict[str, Any]], keys: tuple[str, ...], estimators: tuple[str, ...] = ESTIMATORS) -> list[dict[str, Any]]:
    """Per setting (keys) and estimator: coverage of its own target with the Monte Carlo SE, mean width, bias, RMSE;
    for B1 and B2 also coverage of theta_c, and for B2 of its estimand E[sum w mu_b] (= mu + gamma sum w z)."""
    by: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in results:
        by.setdefault(tuple(r[k] for k in keys), []).append(r)
    rows = []
    for key, rs in sorted(by.items(), key=lambda kv: str(kv[0])):
        for e in estimators:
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


# ---- the weighting-exponent sweep for A (pre-registered in the module docstring) ---------------------------------------------
def _qname(q: float) -> str:
    return f"A@{q:g}"


def sweep_synthetic_task(args: Any) -> dict[str, Any]:
    """synthetic_task's draws exactly (same generator calls, so the old seed reproduces them), A at every q against
    theta_c at the same q."""
    design, kind, tb, ts, sd_kind, gamma, draw, reps, seed, qs = args
    sizes = structure(kind)
    rng = np.random.default_rng([seed, ("cond", "pop").index(design), KINDS3.index(kind), SPREADS.index((tb, ts)),
                                 SDS.index(sd_kind), int(gamma > 0), draw])
    fixed = _truth(sizes, tb, ts, sd_kind, gamma, rng) if design == "cond" else None
    rec: dict[str, Any] = {_qname(q): {"est": [], "lo": [], "hi": [], "target": []} for q in qs}
    for _ in range(reps):
        mus, sds = fixed if fixed is not None else _truth(sizes, tb, ts, sd_kind, gamma, rng)
        values = [[rng.normal(m, sd, n) for n, m, sd in zip(g, ms, ss)] for g, ms, ss in zip(sizes, mus, sds)]
        D = Data(groups_from_values(values))
        for q in qs:
            a, r = est_A(D, q), rec[_qname(q)]
            for f_ in ("est", "lo", "hi"):
                r[f_].append(a[f_])
            r["target"].append(target_cond(mus, sizes, q))
    return {"design": design, "kind": kind, "tau_B": tb, "tau_S": ts, "sd": sd_kind, "gamma": gamma, "draw": draw,
            "reps": reps, **rec}


def sweep_plasmode_task(args: Any) -> dict[str, Any]:
    """plasmode_task's draws exactly, A at every q against theta_c at the same q."""
    metric, design, draw, reps, seed, qs = args
    sizes = structure("real")
    pools = plasmode_pools()[metric]
    means = np.array([0.0 if metric == "null" else p.mean() for p in pools])
    rng = np.random.default_rng([seed, 7, ("log10_fvu_val", "f1_score", "diff", "null").index(metric),
                                 ("cond", "pop").index(design), draw])
    fixed = rng.integers(len(pools), size=len(sizes)) if design == "cond" else None
    rec: dict[str, Any] = {_qname(q): {"est": [], "lo": [], "hi": [], "target": []} for q in qs}
    for _ in range(reps):
        assign = fixed if fixed is not None else rng.integers(len(pools), size=len(sizes))
        values = []
        for g, a_ in zip(sizes, assign):
            pool = pools[a_]
            if metric == "null":
                values.append([pool[rng.integers(pool.size, size=n)] - pool[rng.integers(pool.size, size=n)] for n in g])
            else:
                values.append([pool[rng.integers(pool.size, size=n)] for n in g])
        mus = [[float(means[a_])] * len(g) for g, a_ in zip(sizes, assign)]
        D = Data(groups_from_values(values))
        for q in qs:
            a, r = est_A(D, q), rec[_qname(q)]
            for f_ in ("est", "lo", "hi"):
                r[f_].append(a[f_])
            r["target"].append(target_cond(mus, sizes, q))
    return {"metric": metric, "design": design, "draw": draw, "reps": reps, **rec}


def sweep_tasks(what: str, reps: int, seed: int, qs: tuple[float, ...]) -> list[Any]:
    if what == "sweep-synthetic":
        tasks: list[Any] = [(design, k, tb, ts, sd, 0.0, d, reps, seed, qs) for design in ("cond", "pop") for k in KINDS3
                            for tb, ts in SPREADS for sd in SDS for d in range(4)]
        return tasks + [(design, k, tb, ts, "equal", GAMMA, d, reps, seed, qs) for design in ("cond", "pop") for k in KINDS3
                        for tb, ts in SPREADS for d in range(4)]
    return [(m, design, d, reps, seed, qs) for m in ("log10_fvu_val", "f1_score", "diff", "null") for design in ("cond", "pop")
            for d in range(4)]


def weight_stats(nb: Any, q: float) -> dict[str, float]:
    w = size_weights(np.asarray(nb, float), q)
    return {"max_share": float(w.max()), "kish": float(1.0 / (w * w).sum()), "B": int(len(w))}


def sweep_weights() -> dict[str, Any]:
    """The largest benchmark's weight share and Kish's effective number of benchmarks per structure and q."""
    return {kind: {f"{q:g}": weight_stats([sum(g) for g in structure(kind)], q) for q in SWEEP_Q}
            for kind in ("release", "small", "tiny", "real")}


def _public_groups(cells: dict[str, Any], cats: list[str], r: str, k: str) -> list[list[Any]]:
    return [[ag.SetStat(t[1], t[2], t[3])] for c in cats if (t := cells[c][r]["m"].get(k)) and t[1] > 0]


def sweep_public() -> dict[str, Any]:
    """A at every q on the public 2026-09 data, as public_effect takes it: every method at its largest budget complete
    on every set, every continuous metric; order against q = 0 and q = 0.5; the paired contrasts at 10 s per problem."""
    P = release_payload()
    cats = [c["key"] for c in P["catalogs"]]
    metrics = [m["key"] for m in P["metrics"] if m.get("kind") == "cont" and not m.get("median_via")]
    avg: dict[str, dict[str, Any]] = {}
    wts: dict[str, list[dict[str, float]]] = {f"{q:g}": [] for q in SWEEP_Q}
    for method, cells in P["cells"].items():
        full = [r for r in {r for c in cells.values() for r in c} if all(cells.get(c, {}).get(r, {}).get("state") == "complete" for c in cats)]
        if not full:
            continue
        r = max(full, key=int)
        for k in metrics:
            groups = _public_groups(cells, cats, r, k)
            if len(groups) < 2 or all(g[0].s1 == 0 and g[0].s2 == 0 for g in groups):
                continue
            D = Data(groups)
            row: dict[str, Any] = {"budget": int(r)}
            for q in SWEEP_Q:
                a = est_A(D, q)
                row[f"{q:g}"] = {"est": a["est"], "lo": a["lo"], "hi": a["hi"], "width": a["hi"] - a["lo"]}
                if k == "log10_fvu_val":
                    wts[f"{q:g}"].append(weight_stats(D.nb, q))
            avg.setdefault(k, {})[method] = row
    order: dict[str, Any] = {}
    for k, by in avg.items():
        ms = sorted(by)
        order[k] = {}
        for q in SWEEP_Q:
            e = np.array([by[m][f"{q:g}"]["est"] for m in ms])
            o: dict[str, Any] = {"order": [ms[i] for i in np.argsort(e, kind="stable")]}
            for ref in ("0", "0.5"):
                er = np.array([by[m][ref]["est"] for m in ms])
                o[f"tau_vs_{ref}"] = float(stats.kendalltau(e, er)[0])
                o[f"swapped_vs_{ref}"] = [f"{ms[i]}|{ms[j]}" for i in range(len(ms)) for j in range(i + 1, len(ms))
                                          if np.sign(e[i] - e[j]) != np.sign(er[i] - er[j])]
            order[k][f"{q:g}"] = o
    paired: dict[str, Any] = {}
    for key in PUBLIC_PAIRED:
        text = open(os.path.join(SITE_DATA, "paired", key + ".js")).read()
        cells = json.loads(text[text.index("var P=") + 6:text.index(";Object.keys(P)")])[key]
        sig: dict[str, dict[str, bool]] = {f"{q:g}": {} for q in SWEEP_Q}
        for pair, per in cells.items():
            if not all(PUBLIC_SLOT in per.get(c, {}) for c in cats):
                continue
            D = Data([[ag.SetStat(per[c][PUBLIC_SLOT][0], per[c][PUBLIC_SLOT][1], per[c][PUBLIC_SLOT][2])] for c in cats
                      if per[c][PUBLIC_SLOT][0] > 0])
            for q in SWEEP_Q:
                a = est_A(D, q)
                sig[f"{q:g}"][pair] = bool(a["lo"] > 0 or a["hi"] < 0)
        out: dict[str, Any] = {"pairs": len(sig["0"])}
        for q in SWEEP_Q:
            qs_ = f"{q:g}"
            out[qs_] = {"significant": sum(sig[qs_].values()),
                        **{f"flips_vs_{ref}": sorted(p_ for p_ in sig[qs_] if sig[qs_][p_] != sig[ref][p_]) for ref in ("0", "0.5")}}
        paired[key] = out
    return {"averages": avg, "order": order, "paired": paired, "slot": PUBLIC_SLOT,
            "weights_log10_fvu_val": {q: {"max_share": [min(x["max_share"] for x in v), max(x["max_share"] for x in v)],
                                          "kish": [min(x["kish"] for x in v), max(x["kish"] for x in v)], "B": v[0]["B"]}
                                      for q, v in wts.items()}}


def sweep_regress(old_syn: str, old_plas: str, new_syn: str, new_plas: str) -> dict[str, Any]:
    """The regression check: A at q = 0.5 from the sweep code on the old seed against the study's A, cell by cell."""
    out: dict[str, Any] = {}
    for name, old, new, keys in (("synthetic", old_syn, new_syn, ("design", "kind", "tau_B", "tau_S", "sd", "gamma")),
                                 ("plasmode", old_plas, new_plas, ("metric", "design"))):
        o = {tuple(r[k] for k in keys): r for r in json.load(open(old))["summary"] if r["estimator"] == "A"}
        n = {tuple(r[k] for k in keys): r for r in json.load(open(new))["summary"] if r["estimator"] == _qname(0.5)}
        diff = {f: max(abs(o[c][f] - n[c][f]) for c in o) for f in ("cover", "width", "bias", "rmse", "excludes_0")}
        out[name] = {"cells": len(o), "matched": len(set(o) & set(n)), "max_abs_diff": diff}
    return out


def sweep_decide(syn: str, plas: str, pub: str, weights: str) -> dict[str, Any]:
    """The pre-registered rule, applied as the module docstring fixes it."""
    S = json.load(open(syn))["summary"]
    L = json.load(open(plas))["summary"]
    U = json.load(open(pub))
    W = json.load(open(weights))
    per: dict[str, Any] = {}
    for q in SWEEP_Q:
        e, qs_ = _qname(q), f"{q:g}"
        cells = [r for r in S if r["estimator"] == e] + [r for r in L if r["estimator"] == e]
        floor = {id(r): 0.95 - 2 * math.sqrt(0.95 * 0.05 / r["R"]) for r in cells}
        fails = [r for r in cells if r["cover"] < floor[id(r)]]
        null = [r for r in L if r["estimator"] == e and r["metric"] == "null"]
        null_ok = all(r["excludes_0"] <= 0.05 + 2 * math.sqrt(0.05 * 0.95 / r["R"]) for r in null)
        syn_by = {}
        for d in ("cond", "pop"):
            rs = [r for r in S if r["estimator"] == e and r["design"] == d]
            syn_by[d] = {"min": min(r["cover"] for r in rs), "max": max(r["cover"] for r in rs),
                         "below_floor": sum(r["cover"] < floor[id(r)] for r in rs),
                         "below_floor_2se": sum(r["cover"] < floor[id(r)] - 2 * r["se"] for r in rs),
                         "max_se": max(r["se"] for r in rs), "mean_width": float(np.mean([r["width"] for r in rs])),
                         "mean_abs_bias": float(np.mean([abs(r["bias"]) for r in rs])),
                         "mean_rmse": float(np.mean([r["rmse"] for r in rs])), "settings": len(rs)}
        plas_rows = {f"{r['metric']}|{r['design']}": {k: r[k] for k in ("cover", "se", "width", "bias", "rmse", "excludes_0")}
                     for r in L if r["estimator"] == e}
        # a metric on which every method has the same value (a property of the problems) has no ranking: tau undefined
        tau05 = {k: t for k in U["order"] if not math.isnan(t := U["order"][k][qs_]["tau_vs_0.5"])}
        flips05 = {k: len(U["paired"][k][qs_]["flips_vs_0.5"]) for k in U["paired"]}
        per[qs_] = {"passes": not fails and null_ok, "fails": [{k: r.get(k) for k in ("design", "kind", "tau_B", "tau_S", "sd", "gamma", "metric", "cover", "se")} for r in fails],
                    "null_ok": null_ok, "synthetic": syn_by, "plasmode": plas_rows,
                    "null_false_significant": {r["design"]: r["excludes_0"] for r in null},
                    "power_diff": {r["design"]: r["excludes_0"] for r in L if r["estimator"] == e and r["metric"] == "diff"},
                    "weights": {kind: W[kind][qs_] for kind in W}, "public_weights": U["weights_log10_fvu_val"][qs_],
                    "tau_vs_0.5": tau05, "tau_vs_0": {k: U["order"][k][qs_]["tau_vs_0"] for k in tau05},
                    "tau_undefined": sorted(set(U["order"]) - set(tau05)),
                    "flips_vs_0.5": flips05, "flips_vs_0": {k: len(U["paired"][k][qs_]["flips_vs_0"]) for k in U["paired"]},
                    "significant": {k: U["paired"][k][qs_]["significant"] for k in U["paired"]},
                    "stable_vs_0.5": all(t >= 0.9 for t in tau05.values()) and all(f <= 3 for f in flips05.values())}
    passing = [q for q in SWEEP_Q if per[f"{q:g}"]["passes"]]
    selected = 0.0 if per["0"]["passes"] else (passing[0] if passing else None)
    return {"per_q": per, "selected": selected, "passing": passing,
            "stable": all(per[f"{q:g}"]["stable_vs_0.5"] for q in SWEEP_Q)}


def sweep_tables(dec: dict[str, Any]) -> str:
    P = dec["per_q"]
    out = ["| q | design | coverage min-max | below floor | below floor by > 2 SE | max MC SE | mean width | mean abs bias | mean RMSE |",
           "|---|---|---|---|---|---|---|---|---|"]
    for q, v in P.items():
        for d, s in v["synthetic"].items():
            out.append(f"| {q} | {d} | {s['min']:.3f}-{s['max']:.3f} | {s['below_floor']}/{s['settings']} | {s['below_floor_2se']} | "
                       f"{s['max_se']:.3f} | {s['mean_width']:.4f} | {s['mean_abs_bias']:.4f} | {s['mean_rmse']:.4f} |")
    out += ["", "| q | metric | cond coverage (SE) | pop coverage (SE) | cond width | pop width | cond excl. 0 | pop excl. 0 |",
            "|---|---|---|---|---|---|---|---|"]
    for q, v in P.items():
        for m in ("log10_fvu_val", "f1_score", "diff", "null"):
            c, p_ = v["plasmode"][f"{m}|cond"], v["plasmode"][f"{m}|pop"]
            out.append(f"| {q} | {m} | {c['cover']:.3f} ({c['se']:.3f}) | {p_['cover']:.3f} ({p_['se']:.3f}) | {c['width']:.4f} | "
                       f"{p_['width']:.4f} | {c['excludes_0']:.3f} | {p_['excludes_0']:.3f} |")
    out += ["", "| q | passes | null false-sig. cond / pop | power on diff cond / pop | max weight real / small / release / tiny / public | Kish n_eff real (113) / small (29) / release (145) / tiny (145) / public (29) |",
            "|---|---|---|---|---|---|"]
    for q, v in P.items():
        w, pw = v["weights"], v["public_weights"]
        out.append(f"| {q} | {v['passes']} | {v['null_false_significant']['cond']:.3f} / {v['null_false_significant']['pop']:.3f} | "
                   f"{v['power_diff']['cond']:.3f} / {v['power_diff']['pop']:.3f} | "
                   + " / ".join(f"{w[k]['max_share']:.3f}" for k in ("real", "small", "release", "tiny"))
                   + f" / {pw['max_share'][0]:.3f}-{pw['max_share'][1]:.3f} | "
                   + " / ".join(f"{w[k]['kish']:.1f}" for k in ("real", "small", "release", "tiny"))
                   + f" / {pw['kish'][0]:.1f}-{pw['kish'][1]:.1f} |")
    out += ["", "| q | min tau vs 0.5 | min tau vs 0 | significant (of 66): " + ", ".join(PUBLIC_PAIRED) + " | flips vs 0.5 | flips vs 0 | stable vs 0.5 |",
            "|---|---|---|---|---|---|---|"]
    for q, v in P.items():
        out.append(f"| {q} | {min(v['tau_vs_0.5'].values()):.3f} | {min(v['tau_vs_0'].values()):.3f} | "
                   + ", ".join(str(v["significant"][k]) for k in PUBLIC_PAIRED) + " | "
                   + ", ".join(str(v["flips_vs_0.5"][k]) for k in PUBLIC_PAIRED) + " | "
                   + ", ".join(str(v["flips_vs_0"][k]) for k in PUBLIC_PAIRED) + f" | {v['stable_vs_0.5']} |")
    out += ["", f"selected: {dec['selected']}; passing: {dec['passing']}; stable across q: {dec['stable']}"]
    return "\n".join(out)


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


def before_after() -> tuple[dict[str, Any], str]:
    """The public 2026-09 table under the retired average ("today", read from git history) and under srbf's
    design-based average (sqrt(n) weights from the sets' problem counts), as the explorer computes both: every public
    method at its largest budget complete on every set, every mean and rate metric (the median-only R^2 left out);
    the methods' order per metric; the paired contrasts at 10 s per problem with the explorer's test (the difference
    for a rate, the superiority otherwise; p < 0.05), today's against the new, and the contrasts whose sign or verdict
    changes between each benchmark equal, sqrt(n) and each problem equal ("depends on weighting")."""
    old = retired_aggregate()
    P = release_payload()
    cats = [c["key"] for c in P["catalogs"]]
    laws = {c["key"]: float(c["laws"]) for c in P["catalogs"]}
    metrics = [m for m in P["metrics"] if m.get("kind") in ("cont", "rate") and not m.get("median_via")]
    avg: dict[str, dict[str, Any]] = {}
    for method, cells in P["cells"].items():
        full = [r for r in {r for c in cells.values() for r in c} if all(cells.get(c, {}).get(r, {}).get("state") == "complete" for c in cats)]
        if not full:
            continue
        r = max(full, key=int)
        for m in metrics:
            k, rate = m["key"], m["kind"] == "rate"
            sets, sizes = [], []
            for c in cats:
                t = cells[c][r]["m"].get(k)
                if not t:
                    continue
                st = ag.SetStat(t[0], t[1], t[2]) if rate else ag.SetStat(t[1], t[2], t[3])
                if st.n > 0:
                    sets.append(st)
                    sizes.append(laws[c])
            if len(sets) < 2 or all(x.s1 == 0 and x.s2 == 0 for x in sets) and not rate:
                continue
            a = old.combine(sets, "logit" if rate else "normal")
            row: dict[str, Any] = {"budget": int(r), "today": {"v": a.mu, "lo": a.lo, "hi": a.hi}}
            for q in (0.0, 0.5, 1.0):
                b = ag.combine(sets, "rate" if rate else "normal", sizes=sizes, q=q)
                assert b is not None
                row[f"{q:g}"] = {"v": b.mu, "lo": b.lo, "hi": b.hi}
            avg.setdefault(k, {})[method] = row
    order: dict[str, Any] = {}
    for k, by in avg.items():
        ms = sorted(by)
        e_old = np.array([by[m]["today"]["v"] for m in ms])
        out_k: dict[str, Any] = {}
        for qk in ("0", "0.5", "1"):
            e = np.array([by[m][qk]["v"] for m in ms])
            tau = float(stats.kendalltau(e, e_old)[0]) if len(ms) > 2 and np.ptp(e) > 0 and np.ptp(e_old) > 0 else float("nan")
            swapped = [f"{ms[i]}|{ms[j]}" for i in range(len(ms)) for j in range(i + 1, len(ms))
                       if np.sign(e[i] - e[j]) != np.sign(e_old[i] - e_old[j])]
            out_k[qk] = {"tau_vs_today": tau, "swapped_vs_today": swapped}
        vals = {qk: np.array([by[m][qk]["v"] for m in ms]) for qk in ("0", "0.5", "1")}
        out_k["depends"] = [f"{ms[i]}|{ms[j]}" for i in range(len(ms)) for j in range(i + 1, len(ms))
                            if len({int(np.sign(v[i] - v[j])) for v in vals.values()}) > 1]
        order[k] = out_k
    paired: dict[str, Any] = {}
    for key in P["paired_keys"]:
        text = open(os.path.join(SITE_DATA, "paired", key + ".js")).read()
        cells = json.loads(text[text.index("var P=") + 6:text.index(";Object.keys(P)")])[key]
        rate = key in [m["key"] for m in P["metrics"] if m.get("kind") == "rate"]
        rows = []
        for pair, per in cells.items():
            if not all(PUBLIC_SLOT in per.get(c, {}) for c in cats):
                continue
            ts = [(per[c][PUBLIC_SLOT], laws[c]) for c in cats if per[c][PUBLIC_SLOT][0] > 0]
            d = [ag.SetStat(t[0], t[1], t[2]) for t, _ in ts]
            sup = d if rate else [ag.SetStat(t[3], t[4], t[5]) for t, _ in ts]
            sizes = [n for _, n in ts]
            fd, ft = old.combine(d, "normal"), old.combine(sup, "normal")
            res = {"pair": pair, "today": {"v": fd.mu, "lo": fd.lo, "hi": fd.hi, "p": ft.p}}
            for q in (0.0, 0.5, 1.0):
                gd = ag.combine(d, "normal", sizes=sizes, q=q)
                gt = ag.combine(sup, "normal", sizes=sizes, q=q)
                assert gd is not None and gt is not None
                res[f"{q:g}"] = {"v": gd.mu, "lo": gd.lo, "hi": gd.hi, "p": gt.p}
            res["depends"] = ag.depends_on_weighting({float(qk): [(res[qk]["v"], res[qk]["p"] < 0.05)] for qk in ("0", "0.5", "1")})[0]
            rows.append(res)
        paired[key] = {"pairs": len(rows), "rows": rows,
                       "significant_today": sum(r["today"]["p"] < 0.05 for r in rows),
                       "significant_new": sum(r["0.5"]["p"] < 0.05 for r in rows),
                       "flips": sorted(r["pair"] for r in rows if (r["today"]["p"] < 0.05) != (r["0.5"]["p"] < 0.05)),
                       "depends": sorted(r["pair"] for r in rows if r["depends"])}
    data = {"averages": avg, "order": order, "paired": paired, "slot": PUBLIC_SLOT}
    label = {m["key"]: m["label"] for m in P["metrics"]}
    lines = ["# The public 2026-09 table before and after the design-based average", "",
             "Before: the retired average (random effects over the sets, beta-binomial rates; commit " + RETIRED_AVERAGE + "). "
             "After: srbf's design-based average (each set weighs the square root of its problems, every problem in it the "
             "same; Korn and Graubard's interval for rates). In 2026-09 every set is a benchmark of one subset. Each method "
             "at its largest budget complete on every set; widths are those of the 95 % intervals. Generated by "
             "scripts/averaging_frameworks.py before-after.", "",
             "## Summary per metric", "",
             "| metric | Kendall tau, order today vs after | pairs of methods that change order | median width after / today | pairs whose order depends on weighting |",
             "|---|---|---|---|---|"]
    for k, by in avg.items():
        wr = [(v["0.5"]["hi"] - v["0.5"]["lo"]) / (v["today"]["hi"] - v["today"]["lo"]) for v in by.values()
              if v["today"]["hi"] - v["today"]["lo"] > 0 and math.isfinite(v["0.5"]["hi"] - v["0.5"]["lo"])]
        o = order[k]["0.5"]
        lines.append(f"| {label.get(k, k)} | {o['tau_vs_today']:.3f} | {len(o['swapped_vs_today'])}"
                     f"{': ' + ', '.join(p.replace('|', ' / ') for p in o['swapped_vs_today']) if o['swapped_vs_today'] else ''} | "
                     f"{float(np.median(wr)) if wr else float('nan'):.2f} | {len(order[k]['depends'])}"
                     f"{': ' + ', '.join(p.replace('|', ' / ') for p in order[k]['depends']) if order[k]['depends'] else ''} |")
    lines += ["", "## Paired contrasts at " + PUBLIC_SLOT[1:] + " s per problem (the explorer's test, p < 0.05)", "",
              "| metric | pairs | significant today | significant after | flips | depends on weighting |", "|---|---|---|---|---|---|"]
    for key, v in paired.items():
        lines.append(f"| {label.get(key, key)} | {v['pairs']} | {v['significant_today']} | {v['significant_new']} | "
                     f"{', '.join(p.replace('|', ' / ') for p in v['flips']) or 'none'} | "
                     f"{len(v['depends'])}{': ' + ', '.join(p.replace('|', ' / ') for p in v['depends']) if v['depends'] else ''} |")
    for k, by in avg.items():
        rate = k in [m["key"] for m in P["metrics"] if m.get("kind") == "rate"]
        f = (lambda x: f"{100 * x:.1f} %") if rate else (lambda x: f"{x:.3g}")
        lines += ["", f"## {label.get(k, k)}", "", "| method (budget) | today [95 %] | after [95 %] | width after / today | each benchmark equal | each problem equal |",
                  "|---|---|---|---|---|---|"]
        for m in sorted(by, key=lambda m: by[m]["0.5"]["v"]):
            v = by[m]
            wt, wn = v["today"]["hi"] - v["today"]["lo"], v["0.5"]["hi"] - v["0.5"]["lo"]
            lines.append(f"| {m} ({v['budget']}) | {f(v['today']['v'])} [{f(v['today']['lo'])}, {f(v['today']['hi'])}] | "
                         f"{f(v['0.5']['v'])} [{f(v['0.5']['lo'])}, {f(v['0.5']['hi'])}] | {wn / wt if wt > 0 else float('nan'):.2f} | "
                         f"{f(v['0']['v'])} | {f(v['1']['v'])} |")
    return data, "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["synthetic", "plasmode", "validate-data", "validate-compare", "public", "tables",
                                     "sweep-synthetic", "sweep-plasmode", "sweep-public", "sweep-weights", "sweep-regress",
                                     "sweep-decide", "before-after"])
    ap.add_argument("--synthetic", default=None)
    ap.add_argument("--plasmode", default=None)
    ap.add_argument("--new-synthetic", default=None)
    ap.add_argument("--new-plasmode", default=None)
    ap.add_argument("--public", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--seed", type=int, default=SWEEP_SEED)
    ap.add_argument("--qs", default=None, help="sweep: comma-separated exponents (default SWEEP_Q)")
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
    if a.what == "before-after":
        data, md = before_after()
        json.dump(data, open(a.out + ".json", "w"), indent=1)
        with open(a.out + ".md", "w") as fh:
            fh.write(md)
        return
    if a.what == "sweep-weights":
        json.dump(sweep_weights(), open(a.out, "w"), indent=1)
        return
    if a.what == "sweep-public":
        json.dump(sweep_public(), open(a.out, "w"), indent=1)
        return
    if a.what == "sweep-regress":
        reg = sweep_regress(a.synthetic, a.plasmode, a.new_synthetic, a.new_plasmode)
        json.dump(reg, open(a.out, "w"), indent=1)
        print(json.dumps(reg, indent=1))
        return
    if a.what == "sweep-decide":
        dec = sweep_decide(a.new_synthetic, a.new_plasmode, a.public, a.weights)
        json.dump(dec, open(a.out + ".json", "w"), indent=1)
        with open(a.out + ".md", "w") as fh:
            fh.write(sweep_tables(dec) + "\n")
        print(sweep_tables(dec))
        return
    if a.what in ("sweep-synthetic", "sweep-plasmode"):
        qs = tuple(float(x) for x in a.qs.split(",")) if a.qs else SWEEP_Q
        tasks_ = sweep_tasks(a.what, a.reps, a.seed, qs)
        fn_: Any = sweep_synthetic_task if a.what == "sweep-synthetic" else sweep_plasmode_task
        keys_ = ("design", "kind", "tau_B", "tau_S", "sd", "gamma") if a.what == "sweep-synthetic" else ("metric", "design")
        with Pool(a.workers) as pool:
            got: list[dict[str, Any]] = []
            for i, r in enumerate(pool.imap_unordered(fn_, tasks_)):
                got.append(r)
                print(f"{i + 1}/{len(tasks_)}", flush=True)
        json.dump({"summary": summarize(got, keys_, tuple(_qname(q) for q in qs)), "seed": a.seed, "qs": list(qs)},
                  open(a.out, "w"), indent=1)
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
