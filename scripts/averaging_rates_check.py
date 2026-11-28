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

RATES_SEED = 20261203
TARGETS = (0.002, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99, 0.998)
SPREADS = ((0.0, 0.0), (0.5, 0.25), (1.5, 0.5))
RUNS = (1, 2)
STRUCTURES = ("real", "small")
DESIGNS = ("cond", "pop")
PLASMODE_METRICS = ("symbolic_recovery", "numeric_recovery_val")
CANDIDATES = ("beta", "logit", "beta-ws")
