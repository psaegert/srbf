# How results are averaged

The [results explorer](https://psaegert.github.io/srbf/) reports every value as an average over problem sets
(benchmarks), with a 95 % interval. This page describes how, why, and what the method rests on.
`srbf analyze` ([Results](results.md)) averages the same way; [In the package](#in-the-package) says where the code is.

## Benchmarks, their subsets and their problems

Results are organised in three levels: benchmarks, the subsets of each benchmark, and the problems of each subset.

- A **benchmark** is a problem set as its authors published it, the unit every average is over.
- A **subset** is a part of a benchmark: a part its authors published it in (SRSD's easy, medium and hard formulas,
  for instance), or the part of it that one catalog holds. srbf stores some benchmarks in several catalogs, for
  reasons that have nothing to do with the problems: data that may only be shared under other terms lives in its own
  repository (`-restricted`, `-share-alike`), problems that come with fixed data points are kept apart from those
  whose points srbf draws (`-points`), or a benchmark has a formula and a data half.
- A **problem** is one formula with its data; its value is the mean of its runs.

Each catalog names its benchmark in the `benchmark` field of its metadata
([Benchmarks](benchmarks.md#benchmarks-and-catalogs)), and each problem names its subset in its own `subset` field;
a problem without it is in the subset named after its catalog. A catalog without the `benchmark` field is a benchmark
of its own. srbf guesses neither from names. A run writes each problem's subset into its rows, `srbf table` writes the
benchmark and the subset of every row next to its catalog, and `srbf analyze` reads both from the catalogs (the subset
from the rows where they have it), so the site and the package average over the same structure.

The structure is fixed before any result is looked at: it comes from how the authors split their benchmark, or from
how srbf stores it, and never from how different the parts turn out to be. Choosing it by measuring would let the
results decide which problems count how much, and a split that depends on the data being averaged makes the
average's interval wrong.

A benchmark's weight comes from all its problems, whichever catalogs and subsets hold them, so the way a benchmark is
published cannot change how much it counts. Its subsets are the strata of its interval (below): they set how precisely
its value is known, not its value.

A selection of problem sets in the explorer is a view: it narrows what is averaged, and the average is still over
benchmarks and their subsets. The explorer still shows each catalog on its own where it lists problem sets one by one,
and a catalog split into subsets as one row, the average over its subsets.

## What the average means

The problem sets differ a lot, in difficulty and in size. In srbf's suite one benchmark, `erbench-syneq`, holds 5,301
of the 6,660 problems, so an average over all problems is mostly an average over that one benchmark, and an average
in which every benchmark counts the same lets a benchmark of three problems count as much as one of 5,301.

The average answers one question: how a method does on **these benchmarks**. Each subset's problems are taken as a
sample of the problems it stands for, and the average is a weighted mean of the benchmarks' own values with weights
fixed in advance. Its 95 % interval says how precisely that weighted mean is known from the problems: it counts the
sampling of problems within the subsets and nothing else. It does not say how a method would do on benchmarks outside
the suite; a model of benchmarks drawn from a population of benchmarks would answer that, with intervals about four to
five times wider on srbf's structure ([The evidence](#the-evidence)), and srbf does not report it.

## The weights: the square root of a benchmark's size

Benchmark \(b\), with \(n_b\) problems in the average, weighs

$$
w_b = \frac{\sqrt{n_b}}{\sum_{b'} \sqrt{n_{b'}}},
$$

and every problem of a benchmark weighs the same, \(w_b / n_b\). The weights depend on the numbers of problems alone,
counted over everything the average covers (the selected problem sets, a method's finished budget), with a value for
the metric or not. They are the same for every method and every metric of one selection, so a method cannot gain
weight on the benchmarks it does well on.

The square root sits between the two plain choices. Every benchmark equal (power 0) lets three problems count as much
as 5,301; every problem equal (power 1) hands the average to the largest benchmark. Allocating by the square root of
size is the standard compromise between the two in survey design, where it is known as a power allocation with power
1/2 ([Bankier 1988](https://doi.org/10.1080/00031305.1988.10475556)); srbf fixed it before looking at any result. A
benchmark four times larger counts twice as much.

A sweep over the power, every power with the same criteria fixed before the run, measured what the choice costs
([The evidence](#the-evidence)). On the next release's structure (113 benchmarks of 201 subsets):

| power | largest benchmark's weight | effective number of benchmarks (Kish) | lowest coverage | settings below the floor (of 158) | false positives under the null |
|---|---|---|---|---|---|
| 0 (each benchmark equal) | 0.9 % | 113 | 80.1 % | 18 | 7.6 % |
| 0.25 | 3.0 % | 83 | 84.9 % | 9 | 7.4 % |
| 0.5 (srbf) | 7.5 % | 38 | 91.0 % | 3 | 5.6 % |
| 0.75 | 13.9 % | 19 | 93.1 % | 4 | 5.2 % |
| 1 (each problem equal) | 21.1 % | 11 | 93.1 % | 6 | 5.2 % |

Equal weights fail on srbf's structure: when every benchmark counts the same, the small benchmarks' few problems carry
the interval, their spread rests on one to three degrees of freedom, and intervals fall short of 95 % (as low as 80 %)
while tests on a true difference of zero come out significant 7.6 % of the time. From a power of 0.75 up the intervals
hold, but the average rests on a handful of benchmarks: at power 1 the effective number of benchmarks is 11 of 113.
The square root is the most even weighting whose intervals hold, with one weak spot (below). The floor is 95 % minus
two Monte Carlo standard errors (93.46 % at 800 redraws per setting); an interval that covers exactly 95 % falls below it
in about 3.6 of the 158 settings by chance.

## The average and its interval

A benchmark's value \(\bar{y}_b\) is the mean of its problems with a value (a problem's value is the mean of its runs),
and the average is

$$
\hat{\theta} = \sum_b w_b\, \bar{y}_b .
$$

Its variance is the stratified variance ([Cochran 1977](#sources)), with the subsets of each benchmark as the strata:
for subset \(h\) of benchmark \(b\), with \(n_h\) problems with a value and variance \(s_h^2\) among them,

$$
\widehat{\operatorname{Var}}(\hat{\theta}) = \sum_b w_b^2 \sum_{h \in b} \left(\frac{n_h}{n_b}\right)^2 \frac{s_h^2}{n_h},
$$

\(n_b\) here the benchmark's problems with a value. Two rules, fixed in advance, cover strata that have no variance of
their own:

- A benchmark's single-problem subsets form one stratum together; when there is only one of them, it joins the
  benchmark's largest other subset.
- A benchmark of one problem takes the variance within subsets pooled over all subsets,
  \(\sum (n - 1) s^2 / \sum (n - 1)\), on that many degrees of freedom. Without any subset of two problems the variance
  is unknown, and so is the interval.

The interval is \(\hat{\theta} \pm t_{0.975}\, \widehat{\operatorname{SE}}\), with the Welch-Satterthwaite degrees of
freedom of the stratified variance ([Satterthwaite 1946](https://doi.org/10.2307/3002019);
[Welch 1947](https://doi.org/10.1093/biomet/34.1-2.28)), each stratum's term on its \(n_h - 1\). This is the reading of
a weighted average as a value of these studies, not of a population of studies, that
[Rice, Higgins and Lumley (2018)](https://doi.org/10.1111/rssa.12275) describe for meta-analysis.

The mean leaves out values that are not finite. Ratios such as the MDL ratio are averaged in \(\log_2\) and shown back
on their own scale, as geometric means, so a ratio of 2 and one of 0.5 average to 1. A single benchmark of one subset is
its own mean with the \(t\) interval over its problems.

## Rates

A rate is the share of problems a method solves (numeric and symbolic recovery, success); a problem's value is the share
of its runs that hit, and a problem without a usable formula is a miss. The rate is averaged like any value,
\(\hat{p} = \sum_b w_b\, \hat{p}_b\), with the same stratified variance. Its interval is Korn and Graubard's modified
Clopper-Pearson interval ([Korn and Graubard 1998](#sources)), as R's `survey` package computes it (`svyciprop`, method
`"beta"`, [Lumley 2004](https://doi.org/10.18637/jss.v009.i08)): with \(N\) problems in \(H\) strata, the effective
number of problems

$$
n^* = \frac{\hat{p}\,(1 - \hat{p})}{\widehat{\operatorname{Var}}(\hat{p})}
\left(\frac{t_{0.975,\,N-1}}{t_{0.975,\,N-H}}\right)^2
$$

goes into the Clopper-Pearson beta quantiles, \(\operatorname{Beta}^{-1}(0.025;\ n^*\hat{p},\ n^*(1-\hat{p}) + 1)\) and
\(\operatorname{Beta}^{-1}(0.975;\ n^*\hat{p} + 1,\ n^*(1-\hat{p}))\). At 0 % or 100 % the design variance is 0 and
\(n^*\) is undefined; there it is Kish's effective sample size of the problem weights, \(1 / \sum_b w_b^2 / n_b\)
([Kish 1965](#sources)), so 0 % has the interval from 0 to its upper quantile. The interval stays between 0 and 100 %.
srbf's intervals agree with `svyciprop` to \(2.4 \times 10^{-14}\) on 24 datasets.

This interval was checked before it was adopted, against criteria fixed in advance
([The evidence](#the-evidence)): over 220 settings (rates of 0.2 to 99.8 %, the next release's structure and one of
29 benchmarks, three spreads, one or two runs per problem, and recovery rates resampled from the public 2026-09 results)
it held its value 92.8 to 97.0 % of the time, below the floor in 9 settings (an interval that covers exactly 95 % falls
below it 5.5 times by chance; the criterion allowed 10) and in none by more than two of its own standard errors. The
logit interval, the alternative `svyciprop` offers, fell below the floor in 21.

## Medians, distributions and correlations

Medians, distributions and correlations weigh every problem as the mean does: benchmark \(b\) weighs \(w_b\), shared
equally by its problems with a value, and a problem's runs share its weight. The interval of a median follows
Woodruff's method ([Woodruff 1952](https://doi.org/10.1080/01621459.1952.10483443)): the share of each subset's problems
at or below the median is averaged like any value, its interval comes from the same stratified variance, and the two
ends are read back through the weighted distribution.

## Comparing two methods

A comparison between two methods averages each problem's difference (over every combination of their runs) with the
same weights and the same stratified variance, so its interval is that of the difference on these benchmarks. For a
rate the test is on the difference itself; for other metrics it is on each problem's superiority (the share of run
pairs one method wins minus the share it loses), so a few very large differences cannot decide it. Rankings test every
pair this way and correct for the number of pairs with Holm's method.

## Weighting sensitivity (separate analysis)

The main results, in the explorer and in `srbf analyze`'s report, use the square-root weights and nothing else. How
much a result depends on that choice is a separate analysis that has to be asked for:

```bash
srbf analyze -c configs/mymethod.yaml -o report --weighting-sensitivity
```

It appends a section to `results.md` after the main results. Its table repeats every model's averages with the
square-root weights of the main results, with every benchmark equal and with every problem equal. A second table lists,
per metric, the pairs of models whose order is not the same under the three weightings, and the pairs whose difference
is significant under some of them and not under others: each problem's difference between the two, averaged with each
weighting's weights, significant where its 95 % interval excludes 0. In Python it is
`srbf.analysis.weighting_sensitivity_lines`, or `build_report(..., weighting_sensitivity=True)`.

A pair whose order changes says as much about how much large benchmarks should count as about the methods. A flip in
significance needs more care: with every benchmark equal, a few small benchmarks carry the interval, and on srbf's
structure a true difference of zero comes out significant 7.6 % of the time at a nominal 5 % (the weighting sweep,
above), so a gap that is significant only with every benchmark equal is weak evidence. On the public 2026-09 results,
between 8 and 30 of the 66 pairs of methods at 10 s per problem change order or verdict between the weightings,
depending on the metric (`scripts/averaging_frameworks.py before-after`).

## The evidence

Three studies, each with its design, seed and criteria committed before it was run, chose and checked the method.

**The frameworks study** (seed 20261130) compared four ways of averaging on 75 synthetic settings (three structures,
five spreads between and within benchmarks, four kinds of spread within subsets, and benchmark means that depend on
size) and on a plasmode ([Franklin et al. 2014](https://doi.org/10.1016/j.csda.2013.10.018)): the next release's
structure, 113 benchmarks of 201 subsets as `srbf.aggregate.nest` builds it (subsets of one name merged across a
benchmark's catalogs), filled with per-problem values resampled from the public 2026-09 results. The design-based
average above held its value 93.6 to 96.4 % of the time on the synthetic settings with fresh benchmarks and 93.6 to
96.6 % on the plasmode; a three-level mixed model with Kenward-Roger degrees of freedom
([Kenward and Roger 1997](https://doi.org/10.2307/2533558)), which answers the other question (benchmarks like these),
held its own value 93.5 to 97.6 % of the time, with intervals about 4.6 times wider; the same weights with
cluster-robust errors ([Pustejovsky and Tipton 2018](https://doi.org/10.1080/07350015.2016.1247004)) fell to 89.5 %;
and srbf's earlier average, random effects over the sets, held its own value only 64.5 to 83.3 % of the time on the
plasmode, and called a true difference of zero significant 16.8 to 22.6 % of the time.

**The weighting sweep** (seed 20261202) is the table above: powers 0, 0.25, 0.5, 0.75 and 1 on the same 150 synthetic
settings and 8 plasmode cells, 800 redraws each.

**The rates check** (seed 20261203) is the check of the rate interval above.

All three reproduce from merged code. `scripts/averaging_frameworks.py` holds the study and the sweep (srbf's earlier
average is read from git history, as `RETIRED_AVERAGE` names it), `scripts/averaging_rates_check.py` the rates check,
and `scripts/averaging_frameworks_check.R` and `scripts/averaging_rates_check.R` the checks against R's lme4, lmerTest,
pbkrtest, clubSandwich and survey:

```bash
python scripts/averaging_frameworks.py synthetic synthetic.json --workers 10
python scripts/averaging_frameworks.py plasmode plasmode.json --workers 10
python scripts/averaging_frameworks.py sweep-synthetic sweep_synthetic.json --workers 10
python scripts/averaging_frameworks.py sweep-plasmode sweep_plasmode.json --workers 10
python scripts/averaging_frameworks.py sweep-public sweep_public.json
python scripts/averaging_frameworks.py sweep-weights sweep_weights.json
python scripts/averaging_frameworks.py sweep-decide sweep_decision --new-synthetic sweep_synthetic.json \
    --new-plasmode sweep_plasmode.json --public sweep_public.json --weights sweep_weights.json
python scripts/averaging_rates_check.py synthetic rates_synthetic.json --workers 10
python scripts/averaging_rates_check.py plasmode rates_plasmode.json --workers 8
python scripts/averaging_rates_check.py decide rates_decision.json --synthetic rates_synthetic.json --plasmode rates_plasmode.json
python scripts/averaging_frameworks.py before-after before_after
```

The last command compares the public 2026-09 table under srbf's earlier average and under this one.

## Known limitation

The interval's degrees of freedom come from the strata, and where a few strata of a handful of problems with very
different spreads carry most of the variance, Welch-Satterthwaite's approximation is optimistic. In the most extreme
setting of the studies (29 benchmarks, one of them holding 5,301 of the 12,249 problems; standard deviations within
subsets spread log-normally with a standard deviation of 1 on the log scale; the benchmarks fixed and only the problems
redrawn) the interval held its value 84.6 to 91.0 % of the time, depending on the draw of the benchmarks. Everywhere
else in the studies it held it at least 92.8 % of the time. A gap between two methods that barely clears its interval
on a selection of a few small benchmarks deserves caution.

The average describes these benchmarks; it says nothing about how a method would do on benchmarks outside the suite.

## In the package

The averaging is `srbf.aggregate`. `average(problems, kind, benchmarks=..., subsets=..., q=0.5)` takes, for each
catalog, the values of each problem's runs, each catalog's benchmark (`{catalog: benchmark}`; a catalog it does not
name is a benchmark of its own) and each problem's subset (`{catalog: [subset of each problem]}`; by default its
catalog), and a kind (`"mean"`, `"rate"`, `"ratio"` or `"median"`). It returns the average with its interval, each
benchmark's weight and each subset's; `q` is the weights' power (0 and 1 for the
[weighting sensitivity](#weighting-sensitivity-separate-analysis)). `nest` builds the
benchmarks > subsets > problems structure, `combine_nested` works from per-subset sums grouped by benchmark (with each
benchmark's number of problems, which sets its weight; `nest_sets` groups per-catalog sums), and `combine` from per-set
sums, each set a benchmark of one subset. `design_weights`, `strata`, `stratified` and `rate_interval` are the steps
above, and `depends_on_weighting` finds the comparisons that change between weightings.
`srbf.suites.catalog_benchmarks` reads each catalog's benchmark from its metadata. `srbf analyze` and its views
(`leaderboard`, `scaling_table`, `per_benchmark_table`, `export_data`, [Results](results.md)) average over the
benchmarks of a run with it, a problem's subset from the `subset` column of its rows where they have one, so their
numbers are the explorer's; `per_benchmark_table(..., by="catalog")` splits by catalog instead. The explorer computes
the same arithmetic in the browser (`results-site/explorer_v2.js`), and the site's test suite checks that the two agree
to \(10^{-9}\) on random structures. `bootstrap_report` remains for a bootstrap over the expressions of a single
benchmark.

## Sources

- Bankier, M. D. (1988). Power allocations: determining sample sizes for subnational areas. *The American
  Statistician* 42(3), 174–177. [doi:10.1080/00031305.1988.10475556](https://doi.org/10.1080/00031305.1988.10475556)
- Cochran, W. G. (1977). *Sampling Techniques*, 3rd edition. Wiley, New York.
- Franklin, J. M., Schneeweiss, S., Polinski, J. M. and Rassen, J. A. (2014). Plasmode simulation for the evaluation
  of pharmacoepidemiologic methods in complex healthcare databases. *Computational Statistics & Data Analysis* 72,
  219–226. [doi:10.1016/j.csda.2013.10.018](https://doi.org/10.1016/j.csda.2013.10.018)
- Kenward, M. G. and Roger, J. H. (1997). Small sample inference for fixed effects from restricted maximum likelihood.
  *Biometrics* 53(3), 983–997. [doi:10.2307/2533558](https://doi.org/10.2307/2533558)
- Kish, L. (1965). *Survey Sampling*. Wiley, New York.
- Korn, E. L. and Graubard, B. I. (1998). Confidence intervals for proportions with small expected number of positive
  counts estimated from survey data. *Survey Methodology* 24(2), 193–201.
  [Statistics Canada 12-001-X19980024356](https://www150.statcan.gc.ca/n1/en/catalogue/12-001-X19980024356)
- Lumley, T. (2004). Analysis of complex survey samples. *Journal of Statistical Software* 9(8).
  [doi:10.18637/jss.v009.i08](https://doi.org/10.18637/jss.v009.i08)
- Pustejovsky, J. E. and Tipton, E. (2018). Small-sample methods for cluster-robust variance estimation and hypothesis
  testing in fixed effects models. *Journal of Business & Economic Statistics* 36(4), 672–683.
  [doi:10.1080/07350015.2016.1247004](https://doi.org/10.1080/07350015.2016.1247004)
- Rice, K., Higgins, J. P. T. and Lumley, T. (2018). A re-evaluation of fixed effect(s) meta-analysis. *Journal of
  the Royal Statistical Society, Series A* 181(1), 205–227.
  [doi:10.1111/rssa.12275](https://doi.org/10.1111/rssa.12275)
- Satterthwaite, F. E. (1946). An approximate distribution of estimates of variance components. *Biometrics Bulletin*
  2(6), 110–114. [doi:10.2307/3002019](https://doi.org/10.2307/3002019)
- Welch, B. L. (1947). The generalization of 'Student's' problem when several different population variances are
  involved. *Biometrika* 34(1–2), 28–35. [doi:10.1093/biomet/34.1-2.28](https://doi.org/10.1093/biomet/34.1-2.28)
- Woodruff, R. S. (1952). Confidence intervals for medians and other position measures. *Journal of the American
  Statistical Association* 47(260), 635–646.
  [doi:10.1080/01621459.1952.10483443](https://doi.org/10.1080/01621459.1952.10483443)
