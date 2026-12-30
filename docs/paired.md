# Paired comparisons

Every method is evaluated on the same expressions. A comparison of two methods should use that: a hard
expression is hard for both, so the uncertainty of each method's average is dominated by the spread
between expressions, and that spread cancels in the difference. `srbf.reporting` compares methods expression by
expression,

$$
\Delta_k = m_A^{(k)} - m_B^{(k)}, \qquad
\operatorname{Var}(\bar\Delta) = \tfrac{1}{K}\big(\operatorname{Var} A + \operatorname{Var} B - 2 \operatorname{Cov}(A, B)\big),
$$

and the covariance is large exactly because difficulty is shared. Two confidence intervals can
overlap while one method is better on expression after expression, so compare methods with a paired report and
do not subtract two intervals.

## A paired report

```python
from srbf.reporting import paired_report

report = paired_report(scored_a, scored_b, "numeric_recovery_val", higher_is_better=True)
print(report["delta_mean"], (report["ci_lower"], report["ci_upper"]), report["p_value"])
print(report["win_rate"], report["n_pairs"])     # {'a_better': 7, 'b_better': 4, 'tied': 1} 12
```

Both arguments are snapshots with derived metrics ([Results](results.md#deriving-metrics)) of the
same benchmark, one per method. The report pairs the expressions by `benchmark_eq_id`, averages the problems of an expression, and
bootstraps the expressions. It contains:

| key | meaning |
|---|---|
| `delta_mean`, `ci_lower`, `ci_upper` | the mean of \(\Delta\), A minus B (the median of its bootstrap values), with its percentile interval over expressions |
| `p_value` | two-sided, from the [sign-flip test](#the-p-value) on the mean of \(\Delta\) |
| `delta_median`, `median_ci_lower`, `median_ci_upper` | the same for the median |
| `n_ranked` | the expressions behind `delta_median`, `win_rate`, `prob_superiority` and `wilcoxon` ([What is paired](#what-is-paired)) |
| `win_rate` | the numbers of expressions where A is better, where B is better, and where they tie: `a_better`, `b_better`, `tied` |
| `prob_superiority` | the probability that A beats B on a random expression, a tie counting half |
| `wilcoxon` | a signed-rank test that keeps the zeros (`zero_method="pratt"`): on a rate most expressions tie, and dropping the ties would change the test |
| `mde_80` | the smallest true difference this comparison would detect 80 % of the time |
| `n_pairs`, `n_only_a`, `n_only_b` | the expressions both methods have a value for, and those only one has |
| `variance_decomposition` | how much of the variance of \(\Delta\) is between expressions and how much comes from the problems drawn within an expression |

`log10_fvu_val` is \(+\infty\) where a prediction gives no finite value, and one such expression makes a mean of
differences infinite and leaves `p_value` empty (NaN). An exact fit does not: srbf floors its value at \(-15.65\). One
diverging prediction decides a mean of `r2_val`. For these columns read `delta_median` and the ranks.

### The p-value

`p_value` asks whether the two methods could be equally good, each expression's difference being chance. If they are,
A and B can be swapped on any expression, which only flips the sign of \(\Delta_k\). The test flips the signs in every
possible way and counts how often the mean lies at least as far from 0 as the one observed. That share is the p-value
(Fisher's randomization test). With more sign patterns than bootstrap draws (`n`, 10,000 unless you set it) it draws
`n` random patterns instead. For hits and misses it is McNemar's exact test ([below](#exact-tests-for-rates)).

- It is never above 1, and at a threshold of 0.05 it finds a difference between equally good methods at most 5 % of
  the time, on any number of expressions.
- Expressions where the methods tie say nothing about which one is better and leave the p-value as it is.
- With \(d\) expressions that differ, the smallest possible p-value is \(2 / 2^d\): 0.0625 for five. Five
  expressions can therefore never show a difference at 0.05.

"Equally good" means here that on every expression either method could have had the other's result. If many small losses
balance a few large wins, the mean difference is 0 but the differences are lopsided, and the test finds a difference
a little too often: in a simulation with exponentially distributed differences 9 % of the time on 12 expressions and
7 % on 30.

The interval comes from the bootstrap and not from this test, so on few expressions the two can disagree. The
percentile interval is too narrow there: in a simulation with normally distributed differences the 95 % interval held
the true mean 84 % of the time on 5 expressions, 91 % on 12 and 94 % on 30. Below about 30 expressions trust the
p-value, and read a `verdict` with care, because it uses the interval.

### What is paired

A success metric is defined for every expression, so it is paired over all of them and a method that
fails on an expression has missed it. An analysis metric exists only where there is a prediction, so it is
paired over the expressions where both methods have one, and `n_only_a` and `n_only_b` say how many were
left out.

On log10 FVU and R² only the statistics of the mean leave failures out. `delta_median`, `win_rate`,
`prob_superiority` and `wilcoxon` compare the methods as the results page does, on every expression both have run
(`n_ranked`):

- a failed problem has the worst value, \(+\infty\) for log10 FVU and \(-\infty\) for R². So it loses against every
  prediction with a finite value and ties with another failure, and with a prediction that has no finite value;
- two recovered predictions (FVU at most \(2^{-23}\)) tie, whatever digits lie below;
- each problem of A is compared with each problem of B. The expression goes to the method that wins more of these pairs.
  Its difference is the median difference of the pairs that are no tie, and 0 where each method wins as many of them. So
  all four statistics favour the same method on an expression, or neither.

An example with three problems for one expression: A answers one, at log10 FVU −4, and fails two; B answers all three,
at −3. Of the nine pairs A wins three, each by 1, and loses six, each by \(+\infty\). So `win_rate` counts the expression
for B, `prob_superiority` counts 3/9 of it for A, and its difference in `delta_median` and `wilcoxon` is \(+\infty\), which
speaks for B. The mean compares the answered problems, −4 with −3: \(\Delta = -1\), in favour of A. The means say how
good the predictions are that a method gives, so read them next to its share of failures.

`delta_median` is infinite when it falls among the expressions with an infinite difference. An expression both methods
fail on has the difference 0. For the other analysis metrics `worst_rank=True` adds rank statistics over all expressions in
which a missing value is placed last; it is off by default, because a rank over all expressions mixes how often a method
returns a prediction into how good its predictions are. On log10 FVU and R² its block has nothing that the report doesn't
have already.

### Pairing is checked

Expressions are joined by id and never by row order. The provenance of the two snapshots (`__meta__`,
which `derive_metrics` carries along) is checked: where both record a local data file, such as a
frozen catalog, it has to be the same file, and a mismatch raises `PairingContractError`. A
snapshot without `__meta__` needs `allow_unverified=True`. Comparisons are made per benchmark.

Two runs on a named catalog without frozen draws share the expressions and not the points
([Benchmarks](benchmarks.md#draws-the-same-data-for-every-method)). The report then measures the
difference between the methods plus the difference between two draws of the data, and its interval
covers both. Two runs that read the same frozen draws share the points as well, and both record the draws file as
the input `catalog_draws`, which the check compares.

## Verdicts against the benchmark's own noise

With several problems per expression (`problems_per_expression` above 1), the noise of the benchmark
itself can be measured, and a difference can be judged against it:

```python
from srbf.reporting import draw_values, self_noise, pair_margin

values_a = draw_values(scored_a, "numeric_recovery_val")     # {expression id: the values of its problems}
values_b = draw_values(scored_b, "numeric_recovery_val")
margin = pair_margin(self_noise(values_a), self_noise(values_b))

report = paired_report(scored_a, scored_b, "numeric_recovery_val", margin=margin)
print(report["verdict"], report["equivalence_attainable"])
```

`self_noise` compares a method with itself across random halves of each expression's problems; `pair_margin`
combines two such nulls into the largest difference that two equally good methods would plausibly
show. The margin is derived from the data and belongs to the pair. On log10 FVU and R² the noise is that of the answered
problems, over the expressions with at least two of them. The verdict reads the interval against the margin:

| verdict | meaning |
|---|---|
| `better`, `worse` | the interval lies entirely beyond the margin: a difference larger than the benchmark's noise explains |
| `equivalent` | the interval lies entirely inside the margin: any remaining difference is smaller than the benchmark can measure |
| `undecided` | neither; read `mde_80` for what could have been detected |
| `not-comparable` | only in a report [at equal time](#comparing-along-the-budget): a method has no budget with a time, so nothing says what it would do in this time |

Without a `margin`, and where no expression has a value from both methods, `verdict` is `None`.

On log10 FVU and R² the verdict and `p_value` compare only the problems both methods answered. Where `n_only_a` and
`n_only_b` differ, read `win_rate` and `prob_superiority`: a method can be `better` on the few problems it answered and
lose most of the expressions.

`equivalence_attainable` says whether `equivalent` could be reached at this sample size at all.
When it is `False`, an `undecided` comes from the resolution of the benchmark and says nothing
about parity.

## Comparing along the budget

A **series** is one method's ladder: a mapping from rung to scored snapshot. Two series can be
compared rung by rung, for variants of one method, or at equal time, for different methods:

```python
import pandas as pd
from srbf import derive_metrics
from srbf.reporting import paired_delta_curve, paired_report_at_time

def series(method):
    return {rung: derive_metrics(pd.read_pickle(f"results/{method}/nguyen/budget_{rung:04d}.pkl"), engine=engine)
            for rung in (1, 4, 16)}

series_a, series_b = series("mymethod"), series("baseline")
curve = paired_delta_curve(series_a, series_b, "numeric_recovery_val", x_policy="time")
at_10s = paired_report_at_time(series_a, series_b, "numeric_recovery_val", t=10.0)
```

At equal time each method is brought to \(t\) per expression, by linear interpolation in log time between
its two neighboring rungs; an expression counts only where it has values at both neighbors on both sides. The rank
statistics of log10 FVU and R² compare the problems of both neighboring rungs, each rung at the weight the interpolation
gives it, so a failure at one of them counts at that rung's weight.
Nothing is extrapolated. Below a method's cheapest rung there is no value. Beyond its most
expensive rung the last value is carried forward and marked `plateau`, a lower bound under the
assumption that more compute does not hurt, and a verdict that such a side could overturn by
improving is downgraded to `undecided` with `verdict_note="ladder-limited"`. The position of a rung
on the time axis is the geometric mean of `fit_time` over the problems the method answered; a failure does not count
towards the time ([Fairness](fairness.md#how-time-is-measured)), and neither does a time that is not a positive number. These are the
seconds the runs recorded, so both methods have to have run on the same machine. `series_report_at_time` gives one
series' value at \(t\) under the same rules.

A rung where every problem failed has no time, so it has no place on the axis, and none of the numbers contains it. Every
report names it in `without_time`, for each side, with its number of problems and how many of them failed. The same list
holds a rung whose answers have no recorded time. When such a failed rung lies above the plateau a side stands on, more
compute did hurt there, and the carried value is no lower bound. The verdict does not take this into account, so look at
`without_time` before you rely on a verdict beyond a plateau.

A method can have no rung with a time at all, because it failed every problem of every budget, or because no answer has a
recorded time. Then nothing says what it would do in \(t\), and the report says so instead of comparing: `verdict` is
`not-comparable` and `verdict_note` is `no-timed-budget`, with or without a margin. The method's side (`side_a`, `side_b`,
or both) has the `status` `no-timed-budget`, with its number of problems and of failures, `n_problems` and `n_failed`,
and every statistic is NaN or `None`. Three other cases look different:

| What happened | What you get (info only) |
|---|---|
| A method has no budget with a time | a report with `verdict="not-comparable"` |
| The data don't separate the two methods | a report with `verdict="undecided"` |
| \(t\) lies below a method's cheapest budget, so it can't run within this time | no report, `None` |
| A series is empty, so the method wasn't run | a `ValueError` |

## Ranking many methods

```python
from srbf.reporting import draw_values, rank_league

scored = {"mymethod": scored_a, "baseline": scored_b, "another": scored_c}
values = {name: {expression: v.mean() for expression, v in draw_values(s, "log10_fvu_val").items()} for name, s in scored.items()}
ranks = rank_league(values, higher_is_better=False)
print(ranks["mean_ranks"], ranks["friedman_p"], ranks["cd"], ranks["cliques"])
```

Within each expression the methods are ranked, 1 being best and ties sharing the mean of their places; a
method without a value for an expression ranks last on it. Every expression hands out the same places, so easy and
hard expressions count alike. The Friedman test, corrected for ties, asks whether the mean ranks differ at
all. The critical difference after Nemenyi,

$$
\mathrm{CD} = \frac{q_{\alpha}(k, \infty)}{\sqrt 2} \sqrt{\frac{k (k + 1)}{6 K}},
$$

for \(k\) methods over \(K\) expressions, is the smallest gap between two mean ranks that counts as real
when every pair is compared at once; `cliques` lists the groups of methods that lie within one CD
of each other (Demšar 2006). Ranks measure consistency: winning by a hair counts like winning by a
mile. How large a difference is belongs to the paired report.

## Exact tests for rates

For a quick contrast of two rates on the same expressions, `srbf.metrics` has the exact tools:

```python
from srbf.metrics import mcnemar_exact, wilson_interval

test = mcnemar_exact(scored_a["numeric_recovery_val"], scored_b["numeric_recovery_val"])
print(test.n_a_only, test.n_b_only, test.p_value)       # the problems they disagree on, and the exact two-sided p
low, high = wilson_interval(successes=41, total=120)     # a 95 % interval for one rate
```

`mcnemar_exact` takes two columns and pairs them by position, so both runs must hold the same
problems in the same order: two complete runs of one catalog with one problem per expression do.

## Why expressions are the unit

The expressions are the exchangeable unit of a benchmark; the problems drawn for one expression are repeated
measurements of it. Averaging them per expression and bootstrapping the expressions is the cluster bootstrap for
the mean, and no further variance correction applies, because no data is shared between the
resampled units. `hierarchical=True` additionally resamples the problems within each expression for the
rank statistics.
