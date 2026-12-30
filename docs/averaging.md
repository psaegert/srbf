# How results are averaged

The [results explorer](https://psaegert.github.io/srbf/) reports every value as an average over the problems of its
benchmarks, with a 95 % interval. This page describes how, why, and what the method rests on.
`srbf analyze` ([Results](results.md)) averages the same way; [In the package](#in-the-package) says where the code is.

## Benchmarks, problem types, subsets and problems

Results are organised in four levels: benchmarks, the problem types, the subsets of each benchmark, and the problems.

- A **benchmark** is a problem set as its authors published it.
- A **problem type** is the kind of problem, one of four ([Problem types](#problem-types)): *synthetic* (formulas
  produced by a procedure, such as a generator or a grammar), *scientific* (known laws and formulas from science,
  engineering or mathematics), *handcrafted* (functions designed by hand to test symbolic regression or learning
  methods) and *measured* (data without a known closed-form target, measurements or simulator output). A benchmark
  can hold problems of several types.
- A **subset** is a part of a benchmark: a part its authors published it in (SRSD's easy, medium and hard formulas,
  for instance), or the part of it that one catalog holds. srbf stores some benchmarks in several catalogs, for
  reasons that have nothing to do with the problems: data that may only be shared under other terms lives in its own
  repository (`-restricted`, `-share-alike`), problems that come with fixed data points are kept apart from those
  whose points srbf draws (`-points`), or a benchmark has a formula and a data half.
- A **problem** is one formula with its data; its value is the mean of its runs.

Each catalog names its benchmark in the `benchmark` field of its metadata
([Benchmarks](benchmarks.md#benchmarks-and-catalogs)), and each problem names its subset in its own `subset` field and
its type in its `problem_type` field; a problem without a subset is in the subset named after its catalog. A catalog
without the `benchmark` field is a benchmark of its own. srbf guesses none of them from names. A run writes each
problem's subset and type into its rows, `srbf table` writes the benchmark, the subset and the type of every row next
to its catalog, and `srbf analyze` reads them from the catalogs (the subset and the type from the rows where they have
them), so the site and the package average over the same structure. A published table must type every problem:
`srbf table` and the site's export refuse a problem without one. Elsewhere (`srbf table --lenient-metadata`, `srbf
analyze` on a run whose catalogs name no type) the problems without a type form one more group, *untyped*, that counts
like a type.

The structure is fixed before any result is looked at: it comes from how the authors split and described their
benchmark, or from how srbf stores it, and never from how different the parts turn out to be. Choosing it by measuring
would let the results decide which problems count how much, and a split that depends on the data being averaged makes
the average's interval wrong.

A benchmark's weight comes from all its problems, whichever catalogs and subsets hold them, so the way a benchmark is
stored cannot change how much it counts. Its subsets are the strata of its interval (below): they set how precisely
its value is known, not its value.

A selection of problem sets in the explorer is a view: it narrows what is averaged, and the average is still over
the types, benchmarks and subsets of the selection. The explorer still shows each catalog on its own where it lists
problem sets one by one, and a catalog split into subsets or types as one row, the average over its parts.

## What the average means

The average answers one question: how a method does on **these benchmarks, with the four kinds of problem counting
the same**. Each subset's problems are taken as a sample of the problems it stands for, and the average is a weighted
mean of the benchmarks' values within each type, with weights fixed in advance. Its 95 % interval says how precisely
that weighted mean is known from the problems: it counts the sampling of problems within the subsets and nothing else.
It does not say how a method would do on benchmarks outside the suite; a model of benchmarks drawn from a population of
benchmarks would answer that, with intervals about four to five times wider on srbf's structure
([The evidence](#the-evidence)), and srbf does not report it.

## Why problem types

The benchmarks differ a lot, in difficulty, in size and in kind, and the kinds are far from balanced. Of the 14,261
problems of the next release, 10,164 are synthetic, in 21 benchmarks; 3,087 scientific, in 32; 696 handcrafted, in 50;
and 314 measured, in 46. A generator produces formulas by the thousand, while measured data come a few problems at a
time. Weighting the benchmarks by the square root of their size alone, the synthetic benchmarks would carry 48 % of
every average, the scientific 23 %, the handcrafted 18 % and the measured 11 %: the headline would mostly say how a
method does on generated formulas, because generated formulas are cheap to make in large numbers.

The four kinds answer different questions (recovering the output of a procedure, a known law, a function built to be
hard, or a relation in data without a known formula), and how well a method does on one says little about the others.
srbf therefore counts the types present the same (ruled on 2026-12-01): each weighs \(1/C\), \(C\) the number of types
among the problems averaged, four on the next release. Within a type the benchmarks are weighted by the square root of
their size, as below. When the problems averaged are all of one type (a selection, or a release that names no types,
such as 2026-09), the average is the square-root average over the benchmarks.

Counting the types present the same makes an average over runs that lack a type read like the four-type average while
it covers fewer: a run on the formula render of Release 2026-12 alone holds no measured problem, and its average counts
three types. `srbf analyze` therefore names the problems of each type behind its averages, and it refuses runs whose
problems are typed and lack one of the four types (`srbf.analysis.IncompleteTypes`) unless it is told to average over
the types they hold (`--partial-types`, `partial=True` in `srbf.analysis.leaderboard` and `scaling_table`); the page
then says which types the averages cover. A view of one benchmark or one run is a selection and averages the types it
holds.

### How high average numeric recovery can get

[Numeric recovery](metrics.md#numeric_recovery_fit-numeric_recovery_val) asks for a fit to float32 precision. Measured
data carry measurement error, so practically no formula reaches it on them, and a measured problem counts as a miss for
every method. The measured type weighs a quarter of the average. A method that returned the exact law of every problem
that has one would therefore score about 72 % on Release 2026-12, not 100 %. The measured quarter explains
most of the gap. Most of the rest are handcrafted problems whose data carry noise or have no known formula.

This changes the level of the average and not the comparison. As long as no method recovers a measured problem, every
method's average is three quarters of its average over the other three types, and every difference between two methods
shrinks by the same factor. The order of the methods stays, and so does whether a difference is significant. Keep it in
mind when you compare with an average that holds no measured problems, such as one of Release 2026-09 or of
`suite: srbf`.

## The weights

Every problem of benchmark \(b\), which has \(n_b\) problems in the average, gets the raw weight
\(1 / \sqrt{n_b}\). Within each type \(t\) present the raw weights are scaled to sum to \(1/C\), so the \(n_{bt}\) problems
of \(b\) of type \(t\) weigh together

$$
w_{bt} = \frac{1}{C} \cdot \frac{n_{bt} / \sqrt{n_b}}{\sum_{b'} n_{b't} / \sqrt{n_{b'}}},
$$

and every problem of \(b\) in type \(t\) weighs the same, \(w_{bt} / n_{bt}\). A benchmark of one type weighs
\(\sqrt{n_b} / \sum \sqrt{n_{b'}}\) of its type's \(1/C\); with one type in all, \(w_b = \sqrt{n_b} / \sum_{b'} \sqrt{n_{b'}}\).
The weights depend on the numbers of problems alone, counted over everything the average covers (the selected problem
sets, a method's finished budget), with a value for the metric or not. They are the same for every method and every
metric of one selection, so a method cannot gain weight on the benchmarks it does well on. A type, a benchmark or a
subset none of whose problems has a value for a metric drops out of that metric's average, and the others are scaled up
in its place.

## Why the square root

The square root sits between the two plain choices. Every benchmark equal (power 0) lets three problems count as much
as thousands; every problem equal (power 1) hands the average to the largest benchmark. Which power in between decides
how the uncertainty of the average is shared among the benchmarks. With fixed weights \(w_b\) and independent
benchmarks, the average's variance is

$$
\operatorname{Var}\Big(\sum_b w_b \bar y_b\Big) = \sum_b w_b^2 \, \frac{\sigma_b^2}{n_b},
$$

\(\bar y_b\) the mean of benchmark \(b\)'s problems and \(\sigma_b^2\) the spread of a problem's value in it. With
\(w_b\) proportional to \(n_b^q\), benchmark \(b\) adds a share proportional to \(n_b^{2q-1}\,\sigma_b^2\). When the
benchmarks are about equally spread, \(q = 1/2\) is the only power at which every benchmark adds the same share of the
uncertainty. Below it the smallest benchmarks carry the noise: with every benchmark equal, a benchmark of one problem
adds 3,007 times the variance of the largest. Above it the largest carry the estimate: with every problem equal, the
largest benchmark weighs a fifth of the result. Within each problem type the same holds: at \(q = 1/2\) the
benchmarks of a type add equal shares (a benchmark split across types in proportion to its share of problems in the
type). Across types the shares differ, because each type weighs \(1/C\) by the ruling above, not by its size. srbf fixed the power by this argument before testing it. A benchmark four times larger counts
twice as much. Survey design knows weights of the form \(n_b^q\) as power allocations
([Bankier 1988](https://doi.org/10.1080/00031305.1988.10475556)), with the power chosen for each survey; the argument
for \(1/2\) is srbf's own.

The argument assumes that a benchmark's spread does not trend with its size. If \(\sigma_b^2\) grows like
\(n_b^{\beta}\), the equal-share power moves to \((1-\beta)/2\). On the public 2026-09 results (383 fits: each method at
its largest complete budget, each mean metric, over 8 to 22 problem sets) the slope \(\beta\) of a set's log spread
on its log size has median 0.08 (quartiles −0.002 and 0.18), which puts the equal-share power at 0.46 (quartiles 0.41
and 0.50).

A test fixed before it was run then checked whether the intervals hold at \(q = 1/2\)
([The evidence](#the-evidence)). It ran srbf's own averaging at 21 powers from 0 to 1, with the four types (srbf's
average) and without types (the square root over all benchmarks), on 210 cells each, and predicted that with the four
types the intervals hold at \(q = 1/2\) and fail at \(q = 0\). An average's intervals hold when no cell falls more than
two Monte Carlo standard errors below the floor (94.03 % at 2,000 redraws), no more cells fall below the floor than
chance allows (9 of 210), and a true difference of zero comes out significant at most 5.97 % of the time:

| power (info only) | intervals hold, four types / no types (→ yes) | cells clearly below the floor, of 210 (→ 0) | lowest coverage (→ 95 %) | largest benchmark's weight (info only) | benchmarks sharing the uncertainty evenly, of 112 (↑) |
|---|---|---|---|---|---|
| 0 (each benchmark equal) | no / no | 13 / 7 | 91.10 % / 90.90 % | 1.5 % / 0.9 % | 46.9 / 42.2 |
| 0.25 | no / no | 5 / 1 | 91.65 % / 92.50 % | 3.1 % / 3.0 % | 63.4 / 71.4 |
| 0.45 | no / yes | 2 / 0 | 92.35 % / 93.15 % | 5.8 % / 6.4 % | 75.5 / 108.3 |
| 0.5 (srbf) | no / yes | 2 / 0 | 92.80 % / 93.70 % | 6.7 % / 7.5 % | 76.5 / 112.0 |
| 0.55 | yes / yes | 0 / 0 | 92.95 % / 93.55 % | 7.7 % / 8.6 % | 75.7 / 107.1 |
| 0.75 | yes / yes | 0 / 0 | 93.50 % / 93.10 % | 12.4 % / 13.9 % | 51.7 / 37.6 |
| 1 (each problem equal) | yes / yes | 0 / 0 | 93.45 % / 93.45 % | 18.7 % / 21.1 % | 18.3 / 11.3 |

Each cell of the table gives the four-type average first and the average without types second. The last column is
\(1 / \sum_b v_b^2\), \(v_b\) benchmark \(b\)'s share of the variance when all spreads are equal: 112 means that every
benchmark adds the same share.

The second prediction held: with every benchmark equal, the small benchmarks' few problems carry the interval, and with
the four types 13 cells fall clearly below the floor, the lowest at 91.10 %. The first failed narrowly. At \(q = 1/2\)
the four-type average misses one criterion: 2 of its 210 cells fall below the floor by more than two of their own
standard errors, at 92.80 % and 92.85 %, where 92.87 % would have passed. Both cells redraw only the problems and give
the subsets very different spreads (each subset's standard deviation lognormal, with standard deviation 1 on the log
scale); one has the next release's structure, the other a synthetic one in which four of five subsets hold one to four
problems. The other two criteria hold: 9 cells below the floor, exactly the limit, and a true difference of zero
significant 4.4 % and 5.0 % of the time in the two designs.
Without types the square root passes all three, with every benchmark adding the same share of the uncertainty (112 of
112). The four types, a quarter each, make the shares unequal again (76.5 of 112 at \(q = 1/2\), still their most even
power), and that is where the intervals come up short.

srbf keeps \(q = 1/2\) (ruled on 2026-12-19). With the four types the intervals hold from \(q = 0.55\) up, and every
larger power passes more easily, because it leans on the large benchmarks and their many problems; taking the power the
test passes would choose by the test. The power rests on the argument, and the test reports how close its intervals
come. On the public 2026-09 results, moving to 0.55 would barely change the outcome: the rankings agree with those at
\(q = 1/2\) to a Kendall's \(\tau\) of at least 0.978 on each of 36 metrics, and of the 66 pairs of methods at most one
per metric changes significance (7 metrics compared in pairs).

## Why a split benchmark shares its weight

28 of the next release's 112 benchmarks hold problems of more than one type. Counting each part as a benchmark of its
own size in its type, weighing \(\sqrt{n_{bt}}\), would reward the splitting: a benchmark split into \(k\) equal parts
would bring \(k \sqrt{n_b / k} = \sqrt{k\, n_b}\) to the average instead of \(\sqrt{n_b}\), and a benchmark's influence
would grow with the number of kinds of problem it mixes. srbf gives every problem of a benchmark the same raw weight
\(1/\sqrt{n_b}\), from all its problems, whatever their type: the part of a benchmark in a type brings
\(\sqrt{n_b}\) times its share of the benchmark's problems, and how a benchmark's problems divide among the types
cannot raise its weight. On the next release the largest split benchmark, `erbench` (3,007 problems: 1,978 scientific,
1,024 synthetic, 5 handcrafted), weighs 6.7 % in all this way, against 8.2 % with each part counted on its own and
7.5 % without types; `srbench-2021`, split three ways, weighs 2.7 % against 3.8 % and 1.6 %
([The evidence](#the-evidence)).

## The average and its interval

The average runs over the units \((b, t)\), the problems of benchmark \(b\) of type \(t\). A unit's value
\(\bar{y}_{bt}\) is the mean of its problems with a value (a problem's value is the mean of its runs), and the average is

$$
\hat{\theta} = \sum_{b,t} w_{bt}\, \bar{y}_{bt} .
$$

Its variance is the stratified variance ([Cochran 1977](#sources)), with the subsets of each unit as the strata (a
subset whose problems are of two types is two strata, one in each unit): for stratum \(h\) of unit \(u\), with \(n_h\)
problems with a value and variance \(s_h^2\) among them,

$$
\widehat{\operatorname{Var}}(\hat{\theta}) = \sum_u w_u^2 \sum_{h \in u} \left(\frac{n_h}{n_u}\right)^2 \frac{s_h^2}{n_h},
$$

\(n_u\) here the unit's problems with a value. Two rules, fixed in advance, cover strata that have no variance of
their own:

- A unit's single-problem strata form one stratum together; when there is only one of them, it joins the unit's
  largest other stratum.
- A unit of one problem takes the variance within subsets pooled over the subsets of its type,
  \(\sum (n - 1) s^2 / \sum (n - 1)\), on that many degrees of freedom; where its type has no subset of two problems,
  the variance pooled over all subsets. Without any subset of two problems the variance is unknown, and so is the
  interval.

The interval is \(\hat{\theta} \pm t_{0.975}\, \widehat{\operatorname{SE}}\), with the Welch-Satterthwaite degrees of
freedom of the stratified variance ([Satterthwaite 1946](https://doi.org/10.2307/3002019);
[Welch 1947](https://doi.org/10.1093/biomet/34.1-2.28)), each stratum's term on its \(n_h - 1\). This is the reading of
a weighted average as a value of these studies, not of a population of studies, that
[Rice, Higgins and Lumley (2018)](https://doi.org/10.1111/rssa.12275) describe for meta-analysis.

With one type the units are the benchmarks and all of this is the square-root average; `srbf.aggregate` computes it
then by the same steps as without types, to the last bit.

The mean leaves out values that are not finite. Ratios such as the MDL ratio are averaged in \(\log_2\) and shown back
on their own scale, as geometric means, so a ratio of 2 and one of 0.5 average to 1. A single benchmark of one subset is
its own mean with the \(t\) interval over its problems.

## Rates

A rate is the share of problems a method solves (numeric and symbolic recovery, success); a problem's value is the share
of its runs that hit, and a problem without a usable formula is a miss. A problem the rate is not defined for has no
value and is left out of it, as for any metric: the validation rates of a problem without validation points, and the
rates that compare with the ground truth (symbolic recovery, recovery relative to the ground truth) of a problem
without one. The rate is averaged like any value,
\(\hat{p} = \sum_u w_u\, \hat{p}_u\), with the same stratified variance. Its interval is Korn and Graubard's modified
Clopper-Pearson interval ([Korn and Graubard 1998](#sources)), as R's `survey` package computes it (`svyciprop`, method
`"beta"`, [Lumley 2004](https://doi.org/10.18637/jss.v009.i08)): with \(N\) problems in \(H\) strata, the effective
number of problems

$$
n^* = \frac{\hat{p}\,(1 - \hat{p})}{\widehat{\operatorname{Var}}(\hat{p})}
\left(\frac{t_{0.975,\,N-1}}{t_{0.975,\,N-H}}\right)^2
$$

goes into the Clopper-Pearson beta quantiles, \(\operatorname{Beta}^{-1}(0.025;\ n^*\hat{p},\ n^*(1-\hat{p}) + 1)\) and
\(\operatorname{Beta}^{-1}(0.975;\ n^*\hat{p} + 1,\ n^*(1-\hat{p}))\). At 0 % or 100 % the design variance is 0 and
\(n^*\) is undefined; there it is Kish's effective sample size of the problem weights, \(1 / \sum_u w_u^2 / n_u\)
([Kish 1965](#sources)), so 0 % has the interval from 0 to its upper quantile. The interval stays between 0 and 100 %.
srbf's intervals agree with `svyciprop` to \(2.4 \times 10^{-14}\) on 24 datasets.

This interval was checked before it was adopted, against criteria fixed in advance
([The evidence](#the-evidence)): over 220 settings (rates of 0.2 to 99.8 %, the next release's structure and one of
29 benchmarks, three spreads, one or two runs per problem, and recovery rates resampled from the public 2026-09 results)
it held its value 92.8 to 97.0 % of the time, below the floor in 9 settings (an interval that covers exactly 95 % falls
below it 5.5 times by chance; the criterion allowed 10) and in none by more than two of its own standard errors. The
logit interval, the alternative `svyciprop` offers, fell below the floor in 21.

## Medians, distributions and correlations

Medians, distributions, correlations and the explorer's time axis weigh every problem as the mean does: unit \((b, t)\)
weighs \(w_{bt}\), shared equally by its problems with a value, and a problem's runs share its weight. In those of
log10 FVU and R², which have no bound on the bad side, a failed run has a value: the worst one, \(+\infty\) or
\(-\infty\). Their means leave failed runs out. The interval of a
median follows Woodruff's method ([Woodruff 1952](https://doi.org/10.1080/01621459.1952.10483443)): the share of each
stratum's problems at or below the median is averaged like any value, its interval comes from the same stratified
variance, and the two ends are read back through the weighted distribution.

## Comparing two methods

A comparison between two methods averages each problem's difference (over every combination of their runs) with the
same weights and the same stratified variance, so its interval is that of the difference on these benchmarks. For a
rate the test is on the difference itself; for other metrics it is on each problem's superiority (the share of run
pairs one method wins minus the share it loses), so a few very large differences cannot decide it. On log10 FVU and R² a
failed run has the worst value: it loses against every answer with a finite value and ties with the others and with another
failure. Two recovered predictions (FVU at most \(2^{-23}\)) tie. Rankings test every
pair this way and correct for the number of pairs with Holm's method.

## Weighting sensitivity (separate analysis)

The main results, in the explorer and in `srbf analyze`'s report, use the weights above and nothing else. How much a
result depends on that choice is a separate analysis that has to be asked for:

```bash
srbf analyze -c configs/mymethod.yaml -o report --weighting-sensitivity
```

It appends a section to `results.md` after the main results. Its table repeats every model's averages under five
weightings: the main results' (the four types the same, a split benchmark sharing its square root), a split
benchmark's parts each counted as a benchmark of their own size, no types (the square root over the whole suite), and,
with the types counting the same, every benchmark equal within a type and every problem equal within a type. A second
table lists, per metric, the pairs of models whose order is not the same under all five, and the pairs whose difference
is significant under some of them and not under others: each problem's difference between the two, averaged with each
weighting's weights, significant where its 95 % interval excludes 0. In Python it is
`srbf.analysis.weighting_sensitivity_lines`, or `build_report(..., weighting_sensitivity=True)`; the weightings are
`srbf.analysis.HEADLINE` and `srbf.analysis.SENSITIVITY`.

A pair whose order changes says as much about how much each kind of problem and each large benchmark should count as
about the methods. A flip in significance needs more care: with every benchmark equal, a few small benchmarks carry the
interval, and on srbf's structure its intervals fall short of 95 % (as low as 91.10 %, with 13 of 210 cells clearly
below the floor in the test of the power, above), so a gap that is significant only with every benchmark equal is weak
evidence.

## The evidence

Seven studies, each with its design, seed and criteria committed before it was run, chose and checked the method. Each
judged an averaging by three criteria: (a) no setting more than two Monte Carlo standard errors below the coverage floor,
(b) at most as many settings below the floor as an exact 95 % interval would give by chance, with a margin, and (c) a
true difference of zero significant at most 6.5 % of the time.

**The frameworks study** (seed 20261130) compared four ways of averaging on 75 synthetic settings (three structures,
five spreads between and within benchmarks, four kinds of spread within subsets, and benchmark means that depend on
size) and on a plasmode ([Franklin et al. 2014](https://doi.org/10.1016/j.csda.2013.10.018)): the next release's
structure, 113 benchmarks of 201 subsets as `srbf.aggregate.nest` builds it (subsets of one name merged across a
benchmark's catalogs), filled with per-problem values resampled from the public 2026-09 results. The design-based
average held its value 93.6 to 96.4 % of the time on the synthetic settings with fresh benchmarks and 93.6 to 96.6 % on
the plasmode; a three-level mixed model with Kenward-Roger degrees of freedom
([Kenward and Roger 1997](https://doi.org/10.2307/2533558)), which answers the other question (benchmarks like these),
held its own value 93.5 to 97.6 % of the time, with intervals about 4.6 times wider; the same weights with
cluster-robust errors ([Pustejovsky and Tipton 2018](https://doi.org/10.1080/07350015.2016.1247004)) fell to 89.5 %;
and srbf's earlier average, random effects over the sets, held its own value only 64.5 to 83.3 % of the time on the
plasmode, and called a true difference of zero significant 16.8 to 22.6 % of the time.

**The weighting sweep** (seed 20261202) ran the powers 0, 0.25, 0.5, 0.75 and 1 without types on the same 150
synthetic settings and 8 plasmode cells, 800 redraws each. At 0.5 its lowest coverage, 91.0 %, lay more than two Monte
Carlo standard errors below that sweep's floor of 93.46 %, so the square root did not pass its criterion (a) either.
The power test replaced it.

**The rates check** (seed 20261203) is the check of the rate interval above.

The next three measured averaging over kinds of problem, each against the square-root average without types (G), on
160 cells: the 75 synthetic settings in two designs (the benchmarks fixed and only the problems redrawn, "cond"; the
benchmarks redrawn too, "pop"), and a plasmode on the next release's structure (112 benchmarks, 196 subsets, 14,261
problems) filled from the public 2026-09 results, each benchmark's part of a kind given values from a 2026-09 problem
set of the same kind. Each scheme is judged against its own target.

**The cell study** (seed 20261205) averaged two divisions of the problems uniformly, each part by square-root weights:
the five origins an earlier audit gave the problem sets (S1), and science or measured against the rest crossed with
formula against data only (S2). S1 failed criteria (a) and (b) (lowest coverage 91.1 %, 8 cells below the floor); S2
passed, but with intervals 1.8 times as wide as G's and the power to see the plasmode's real difference (T8-120M against
PySR in log10 FVU) down to 84 % and 73 % in the two designs.

**The four-type study** (seed 20261206) averaged the four problem types uniformly, each by square-root weights within
it, a split benchmark's part in a type weighing \(\sqrt{n_{bt}}\) (T4). It passed all three criteria: coverage 91.6 to
98.4 %, 4 cells below the floor, a true difference of zero significant 2.4 % and 2.6 % of the time; intervals 1.13 times
as wide as G's on average.

**The split-correction study** (seed 20261207) compared G, T4 and the weights above (T4b) on the same draws. T4b passed
all three criteria: coverage 92.5 to 97.9 %, 5 of 160 cells below the floor (the limit 7.9), and a true difference of
zero significant 2.9 % and 2.1 % of the time. Its intervals are 1.16 times as wide as G's on average (median 1.14), as
are T4's; on the plasmode about 1.6 times as wide. Its effective number of benchmarks (Kish) is 59.5, against 51.6 for
T4 and 37.6 for G, and its largest benchmark weighs 6.7 %, against 8.2 % and 7.5 %. The power to see the plasmode's real
difference is 63.9 % and 88.0 % in the two designs, against 69.5 % and 88.4 % for T4 and 99.5 % and 99.6 % for G.

**The power test** (seed 20261217) is the test of the power above: `srbf.aggregate.combine_nested` itself at the powers
0, 0.05, ..., 1, with the four types (T4b) and without (G), each against its own target, on 200 synthetic cells (100
settings in the two designs, over four structures, the next release's among them) and 10 plasmode cells on the next
release's structure filled from the public 2026-09 results, 2,000 redraws each. Criterion (b)'s limit is the 95 %
quantile of the number of cells an exact 95 % interval puts below the floor by chance (9 of 210), and (c)'s is 5.97 %.
Of its two predictions, that T4b fails at 0 held, and that T4b passes at 1/2 failed by criterion (a), as above.

All seven reproduce from merged code. `scripts/averaging_frameworks.py` holds the frameworks study and the sweep (srbf's
earlier average is read from git history, as `RETIRED_AVERAGE` names it), `scripts/averaging_rates_check.py` the rates
check, `scripts/averaging_frameworks_check.R` and `scripts/averaging_rates_check.R` the checks against R's lme4,
lmerTest, pbkrtest, clubSandwich and survey, and `scripts/averaging_cells.py`, `scripts/averaging_types.py` and
`scripts/averaging_types_b.py` the three studies of kinds of problem:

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

The last command compares the public 2026-09 table under srbf's earlier average and under the square-root one. Each of
the three studies of kinds of problem runs in six stages; for the split-correction study, with the problem types of
symbolic-data's `tools/catalog_build/tags/problem_types_release.json` ([Problem types](#problem-types)) as `TYPES`:

```bash
python scripts/averaging_types_b.py synthetic synthetic.json --rows TYPES --workers 10
python scripts/averaging_types_b.py plasmode plasmode.json --rows TYPES --workers 10
python scripts/averaging_types_b.py public public.json --rows TYPES
python scripts/averaging_types_b.py weights weights.json --rows TYPES
python scripts/averaging_types_b.py decide decision.json --synthetic synthetic.json --plasmode plasmode.json
python scripts/averaging_types_b.py report summary.md --synthetic synthetic.json --plasmode plasmode.json \
    --public public.json --weights weights.json --decision decision.json
```

and the same for `scripts/averaging_types.py`. The studies read the types per problem in the order of the type audit's
own list, which holds the same 14,261 problems and types as symbolic-data's file in another order; with symbolic-data's
file the deterministic stages (`public`, `weights`) give the same numbers and the redrawn ones (`synthetic`,
`plasmode`) the same results within their Monte Carlo error. `scripts/averaging_cells.py` takes the same stages, with
`--rows` the earlier audit's table of each problem's origin and kind of ground truth (a list of `catalog`, `benchmark`,
`subset`, `origin` and `gt`), which srbf does not ship.

`scripts/averaging_power_sweep.py` holds the power test, its design, criteria and predictions in its docstring, with
symbolic-data v0.20.0's problem types as `TYPES`:

```bash
python scripts/averaging_power_sweep.py synthetic sweep_synthetic.jsonl --rows TYPES --workers 8
python scripts/averaging_power_sweep.py plasmode sweep_plasmode.jsonl --rows TYPES --workers 8
python scripts/averaging_power_sweep.py weights sweep_weights.json --rows TYPES
python scripts/averaging_power_sweep.py public sweep_public.json --rows TYPES
python scripts/averaging_power_sweep.py report sweep_report.md --rows TYPES --synthetic sweep_synthetic.jsonl \
    --plasmode sweep_plasmode.jsonl --weights sweep_weights.json --public sweep_public.json
```

## Known limitation

Counting the types the same costs precision. The measured type, 314 problems in 46 benchmarks of a few problems each,
carries a quarter of every average, and its few problems set much of the interval: on the next release's structure the
intervals are about 1.15 times as wide as the square-root average's on the synthetic settings and about 1.6 times on
the plasmode, and a real difference that the square-root average resolves nearly always (99.5 % of the plasmode's draws)
was resolved for 63.9 % of them with the benchmarks fixed. A gap between two methods that the explorer does not call
significant may still be real; the weighting sensitivity above shows how the same gap fares without types.

The interval's degrees of freedom come from the strata, and where a few strata of a handful of problems with very
different spreads carry most of the variance, Welch-Satterthwaite's approximation is optimistic. Small benchmarks are
common among the handcrafted and measured types, and counting the types the same gives their strata more of the
variance. In the most extreme setting of the studies (29 benchmarks, one of them holding 5,301 of the 12,249 problems;
standard deviations within subsets spread log-normally with a standard deviation of 1 on the log scale; the benchmarks
fixed and only the problems redrawn) the square-root interval held its value 84.6 to 91.0 % of the time, depending on the
draw of the benchmarks; with the types counted the same, the lowest coverage over the split-correction study's 160 cells
was 92.5 %. A gap between two methods that barely clears its interval on a selection of a few small benchmarks deserves
caution.

The 2026-09 release has no measured problems: its averages count three types, synthetic, scientific and handcrafted.

The average describes these benchmarks; it says nothing about how a method would do on benchmarks outside the suite.

## Problem types

The four types and the type of every problem are symbolic-data's: `tools/catalog_build/tags/problem_types.json` in
[symbolic-data](https://github.com/psaegert/symbolic-data) defines the types and the rule that decides them (the
benchmark authors' own statement where one exists, otherwise the origin of the target formula, never a benchmark's name
or label) and records the type of every benchmark, catalog, subset or problem with its source;
`tools/catalog_build/tags/problem_types_release.json` lists every problem of the release with its type; symbolic-data's
`docs/benchmarks.md` describes them. Each catalog carries its problems' types in their `problem_type` field and their
counts in its metadata's `problem_types`.

## In the package

The averaging is `srbf.aggregate`. `average(problems, kind, benchmarks=..., subsets=..., types=..., q=0.5,
split="total")` takes, for each catalog, the values of each problem's runs, each catalog's benchmark
(`{catalog: benchmark}`; a catalog it does not name is a benchmark of its own), each problem's subset
(`{catalog: [subset of each problem]}`; by default its catalog) and each problem's type (`{catalog: [type of each
problem]}`; a missing one is `UNTYPED`, and without `types` there are no types), and a kind (`"mean"`, `"rate"`,
`"ratio"` or `"median"`). It returns the average with its interval, each benchmark's weight, each subset's and each
type's share; `q` is the weights' power within a type and `split` the rule for a split benchmark (`"part"`: each part
on its own; both for the [weighting sensitivity](#weighting-sensitivity-separate-analysis)). `nest` and `nest_typed`
build the structure, `combine_nested` works from per-subset sums grouped by benchmark (with each benchmark's number of
problems, which sets its weight, or with `types=` and `part_sizes=` each part's type and problems; `nest_sets` groups
per-catalog sums), and `combine` from per-set sums, each set a benchmark of one subset. `type_weights`,
`design_weights`, `strata`, `stratified` and `rate_interval` are the steps above, and `PROBLEM_TYPES` names the four
types. `srbf.suites.catalog_benchmarks` reads each catalog's benchmark from its metadata and
`srbf.suites.catalog_problem_types` each problem's type. `srbf analyze` and its views (`leaderboard`, `scaling_table`,
`per_benchmark_table`, `export_data`, [Results](results.md)) average over the benchmarks of a run with it, a problem's
subset and type from the `subset` and `problem_type` columns of its rows where they have them, so their numbers are the
explorer's; `per_benchmark_table(..., by="catalog")` splits by catalog instead. The explorer computes the same
arithmetic in the browser (`results-site/explorer_v2.js`), and the site's test suite checks that the two agree to
\(10^{-9}\) on random structures, with types and without. `bootstrap_report` remains for a bootstrap over the expressions
of a single benchmark.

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
