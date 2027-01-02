# The headline index

Most of srbf's metrics read one answer per problem: the formula a method picked. The headline index reads everything a
method returns. A run usually ends with several formulas, from short ones that fit roughly to long ones that fit
closely. srbf prices each of them and measures its error, and the **front area** says how much of the trade-off
between length and error the run covers. The **index** averages the front area over the time a user is willing to
wait, from 1 ms to 1000 s.

Neither number needs a true formula, so both are defined for every problem, including the data problems that have
none. Both depend only on the method's own formulas and on constants of the problem, so adding a method to a comparison
never changes another method's value. [In the package](#in-the-package) says where the code is.

Next to the methods stands one reference, the [best known front](#the-best-known-front): a pseudo method whose
candidates at each time are the latest candidates of all methods together. The scale runs from 0 to 1, and 1 is the
corner of the box, which no method reaches; a method is read against the best known front and against other methods
([Reading the index](#reading-the-index)).

## What a run hands in

A **run** is one method at one budget on one problem. Every problem is run once per budget, and the index assumes
that every method sees the same data for a problem: the same support points, validation points and noise. A method
that keeps a hall of fame hands in its hall of fame (PySR the best formula of each size, DSO the 100 formulas of
highest reward over the run); other methods hand in what they fitted, such as their samples or beams. A failed run
hands in nothing.

srbf's judge gives every candidate formula \(c\) two numbers:

- \(L(c)\), its **length** in bits: the description length the SimpliPy engine prices it at, constants included, on
  the formula exactly as the method wrote it, nothing simplified
  ([Metrics](metrics.md#formula-length-predicted_mdl-ground_truth_mdl-mdl_ratio));
- \(F(c)\), its **error**: the FVU of what the method [itself predicts](results.md#the-methods-own-prediction) with the
  formula on the validation points (on the fitting points for a problem without them,
  [below](#which-points-the-error-is-measured-on)), floored at \(\varepsilon = 2^{-52}\), the float64 machine
  epsilon, as for `log10_fvu_val` ([Metrics](metrics.md#log10_fvu_fit-log10_fvu_val)).

## The box

The candidates of a run are placed in a box with logarithmic axes, one box per problem:

| axis | from | to |
|---|---|---|
| length | \(L_{\mathrm{lo}}\), the price of the mean written as a number | \(L_{\mathrm{hi}} = 26\,n\) bits, for \(n\) support points |
| error | \(\varepsilon = 2^{-52}\) | 1, the FVU of the mean |

In the box a candidate has the coordinates

$$
u(c) = \frac{\log_2 L(c) - \log_2 L_{\mathrm{lo}}}{\log_2 L_{\mathrm{hi}} - \log_2 L_{\mathrm{lo}}},
\qquad
v(c) = \frac{\log_{10} F(c) - \log_{10} \varepsilon}{0 - \log_{10} \varepsilon},
$$

both clipped to \([0, 1]\). A formula shorter than the mean counts as \(u = 0\). Each edge is set by a definition, not
by a choice of weights: the box contains no exchange rate between length and error.

### The left edge: the mean

The simplest formula is a constant, and the constant that fits the support points best is their mean, whose FVU is 1
by definition. \(L_{\mathrm{lo}}\) is the price of that formula: the mean of the support targets written as the
shortest decimal that reads back as the same float64 number, priced as written by the same function as every
prediction, every digit of that decimal paid for. With the suite's engine `acj-4-llm_0.15`, a mean of `3.5` costs 5.6
bits and a mean of `2.3333333333333335` costs 59.5 bits.

### The right edge: writing the targets out

The FVU is the mean squared error of a formula over the variance \(\sigma^2\) of the targets,

$$
\mathrm{FVU} = \frac{\sum_i (y_i - \hat y_i)^2}{\sum_i (y_i - \bar y)^2} = \frac{\mathrm{MSE}}{\sigma^2},
$$

so an FVU of \(\varepsilon\) leaves a root mean squared residual of \(\sigma \sqrt{\varepsilon} = 2^{-26} \sigma\): the
targets are reproduced to 26 significant bits relative to their spread.

The right edge is what that costs without any formula, by writing the \(n\) support targets out, given their mean and
variance. For Gaussian targets, reaching a mean squared error \(D\) takes

$$
R(D) = \frac{1}{2} \log_2 \frac{\sigma^2}{D}
\quad\text{bits per target, so}\quad
R(\varepsilon \sigma^2) = \frac{1}{2} \log_2 \frac{1}{\varepsilon} = 26 \text{ bits per target}
$$

(the rate-distortion function of the Gaussian, Cover and Thomas 2006, Thm. 10.3.2). Read the other way,
\(D = \sigma^2\, 2^{-2R}\): every bit per target divides the mean squared error by four, the six-decibels-per-bit rule
of quantization ([Gray and Neuhoff 1998](https://doi.org/10.1109/18.720541)), and 26 bits take it from \(\sigma^2\)
to \(2^{-52} \sigma^2\).

The same rate suffices for every set of targets with that variance, because under squared error the Gaussian is the
hardest case: no distribution with variance \(\sigma^2\) needs more than \(\frac{1}{2} \log_2 (\sigma^2 / D)\) bits per
target (Cover and Thomas 2006, Problem 10.8), and a code designed for Gaussian targets reaches that rate on any targets
of the same variance ([Lapidoth 1997](https://doi.org/10.1109/18.567644)). These are rates for long sequences of
targets. For one fixed dataset of \(n\) targets, a covering argument gives \(26 (n - 1)\) bits in total plus a term of
order \(\log n\), about 14 bits at \(n = 512\) ([Kostina and Verdú 2012](https://arxiv.org/abs/1102.3944), Thm. 38).
So 26 bits per target suffice for every dataset with this variance, and the worst case needs them, up to
\(O(\log n)\) bits:

$$
L_{\mathrm{hi}} = \frac{n}{2} \log_2 \frac{1}{\varepsilon} = 26\, n \text{ bits},
$$

13,312 bits at \(n = 512\) support points. A formula longer than \(L_{\mathrm{hi}}\) costs more than writing the
support targets out to FVU \(= \varepsilon\), so whatever its error, it is not a compression of the support data: it
counts as \(u = 1\).

\(L_{\mathrm{hi}}\) is a worst case over all data with the targets' variance, and a particular dataset, such as one
with heavy-tailed targets, may be compressible further. That is intended: the edge holds for every dataset. A
refinement per dataset would rest on an estimate of the data's entropy, which is an estimate and not a bound, and is
not used.

## The front area

A candidate dominates the part of the box that is longer and has a larger error than it: the rectangle
\([u(c), 1] \times [v(c), 1]\). The **front area** \(A\) of a run is the area of the union of these rectangles over its
candidates, the share of the box its front dominates (the two-dimensional hypervolume with reference point
\((1, 1)\)):

- one candidate at \((u, v)\) covers \((1 - u)(1 - v)\), and two cover the union of their rectangles;
- a candidate that another one is at most as long as and no worse than adds nothing, so more candidates never lower
  the area;
- a candidate at least \(L_{\mathrm{hi}}\) long (\(u = 1\)), or no better than the mean (\(v = 1\)), dominates nothing,
  and a candidate whose FVU is not finite is left out;
- so a formula that needs more bits than the box is long has \(A = 0\), the exact one too. In Release 2026-12 this
  concerns the twelve formulas of Friedman's random function generator: as the benchmark writes them they cost 14,192
  to 60,798 bits, and the box of 512 points ends at 13,312. Only a shorter approximation gains area there;
- a run without candidates, a failed run, has \(A = 0\).

\(A\) runs from 0, nothing shorter than \(L_{\mathrm{hi}}\) fits better than the mean, to 1, a formula at most as long
as the mean fits to FVU \(\varepsilon\). srbf computes it from the staircase of the front, without a grid.

### Which points the error is measured on

The error axis is the FVU on the validation points, and the front area is defined where that FVU is:

- a problem without validation points (a measured dataset whose authors give no test split): the error is the FVU on
  the fitting points instead, in the same box (its edges come from the fitting points already). The table says which
  points each problem's front area uses in `front_area_split` (`val` or `fit`), so the problems measured on the
  fitting points can be counted;
- validation targets without variance, the same value on every point: the FVU divides by zero, `log10_fvu_val` is
  undefined ([Metrics](metrics.md#log10_fvu_fit-log10_fvu_val)), and so is \(A\), for every method and budget. Such a
  problem does not fall back to the fitting points; it is left out of the averages, and so is its index. The same
  holds for a problem without validation points whose fitting targets have no variance.

## The index: the front area over time

A method's budgets buy quality with time: every budget is a separate run on the same data, and its front area grows,
as a rule, with the time it is given. The index scores the whole curve rather than one point of it, as anytime
algorithms are compared: by the hypervolume under the quality-over-time curve
([López-Ibáñez and Stützle 2014](https://doi.org/10.1016/j.ejor.2013.10.043)), by runtime distributions on a
logarithmic time axis ([Hansen et al. 2016](https://arxiv.org/abs/1605.03560)), or by the area under the learning
curve on a logarithmic time axis ([Liu et al. 2021](https://arxiv.org/abs/2201.03801)).

### A budget's time

The time \(t_b\) of budget \(b\) is a geometric mean of calibrated per-problem times in seconds on the reference
machine. Every method gets the whole machine, so the time is what a user pays. A slow budget is not timed on every
problem but on the first problems of the **timing order**, one frozen order of the suite that every method shares
([below](#in-the-package)): at least 40 problems for a budget that takes a minute or more per problem, all of them for one that
takes less than 1/8 s. The order takes problems from the four problem types in turn, and within a type it is a random
order in which a problem comes early in proportion to its weight in the srbf average
([How results are averaged](averaging.md#the-weights)).

- **A type's time.** The mean of \(\log_{10} t\) over the type's answered fits, each weighted by \(v_p / \lambda_p\):
  the problem's weight \(v_p\) in the average, over its probability \(\lambda_p\) of being in a sample of the size the
  budget was timed on. Dividing by \(\lambda_p\) undoes the order's preference for heavy problems, so the sample
  estimates the time over the whole type.
- **The budget's time.** The mean of the types' times at the types' weights, a quarter each.
- **Failures.** A fit that fails, that is, returns no prediction, does not enter the time, as everywhere in srbf
  ([How time is measured](fairness.md#how-time-is-measured)); the type's answered fits carry its weight. A problem
  whose index is undefined for every method ([Over problems](#over-problems)) is not in the order, so no budget is
  timed on it.
- **A type with fewer than 4 answered fits** is left out, and the other types share the weight. The budget's time and
  the index then carry the note "timed on *k* of 4 types".
- **A budget without a time.** Where no type has 4 answered fits, the budget has no time and the method no index. Its
  entry reads "incomplete: budget *b* could not be timed, too few answered fits". No index over the other budgets
  takes its place.

In formulas, with \(S_{t}\) the answered fits of type \(t\) at budget \(b\), \(W_t\) the type's weight and the outer
sums over the types that count,

$$
\log_{10} t_b = \frac{\sum_t W_t\, \mu_{bt}}{\sum_t W_t}, \qquad
\mu_{bt} = \frac{\sum_{p \in S_t} (v_p / \lambda_p) \log_{10} t_{p,b}}{\sum_{p \in S_t} v_p / \lambda_p} .
$$

On a logarithmic time axis the geometric mean is the problems' average position, the usual summary of benchmark times
([Fleming and Wallace 1986](https://doi.org/10.1145/5666.5673)), and the arithmetic mean would sit later than it. The
index changes linearly when the whole curve moves along that axis within the time range, so where the problems'
times differ by a common factor at every budget, the geometric mean gives the problems' average index.

### Which budgets count

A budget counts only if every larger budget of the same method is slower. The rule reads the budgets and their times,
never the results: small budgets whose time is dominated by start-up overhead, and that take as long as a larger
budget or longer, drop out.

### The curve and its mean

With \(\tau = \log_{10} t\) and the counted budgets' times \(\tau_1 < \dots < \tau_K\) and areas \(A_1, \dots, A_K\),
the front area over time is

$$
q(\tau) =
\begin{cases}
0 & \tau < \tau_1 \quad \text{(no answer yet)},\\
\text{linear between } (\tau_k, A_k) \text{ and } (\tau_{k+1}, A_{k+1}) & \tau_1 \le \tau \le \tau_K,\\
A_K & \tau > \tau_K \quad \text{(the largest budget can always be run again)},
\end{cases}
$$

and the index of a method on a problem is its mean over \(\tau\) from \(-3\) to \(3\), from 1 ms to
1000 s:

$$
I = \frac{1}{6} \int_{-3}^{3} q(\tau)\, d\tau \;\in\; [0, 1].
$$

Budgets outside the range are cut at its edges: \(q\) is interpolated at the edge, and a method whose first budget
takes longer than 1000 s scores 0. The integral of the piecewise-linear \(q\) is summed in closed form. Linear
interpolation in \(\tau\) moves the index little when budgets are left out, far less than a step function would, and
a monotone cubic gives almost the same values.

Read as a probability, \(I\) is the expected front area at a time budget drawn log-uniformly from 1 ms to 1000 s.
Read as a volume, it is the share of the (length, error, time) box, all three on logarithmic axes, that the method's
interpolated front dominates.

### The time range

1 ms and 1000 s are declared constants of the protocol, in seconds on the reference machine, fixed for a benchmark
version. 1 ms is the order of one fit of a formula's constants to the support points: on the reference machine,
refitting the true formula's constants on 512 points with one restart takes 1.3 ms at the 10th percentile and 4.6 ms
at the median. Below it, no answer better than the mean is possible even with the true formula. Any lower edge below
the field's first answer only multiplies every index by a common factor, so ranks, ratios and the significance of
differences stay the same; a higher edge would deny a faster future method its credit and change every published
number. 1000 s is where the ladders end: the protocol
asks every method's ladder to reach it, or to end where the method itself stops.

## The best known front

The best front a problem allows is unknown. A problem with a true formula has one known candidate, that formula, and
no known front; a data problem has neither. The **best known front** is the reference built instead, from the methods'
own runs: a pseudo method, scored like a method.

- **Its measurements.** It has a measurement at every time at which a method has one, so its times are those of all
  the methods together, an irregular grid.
- **Its candidates.** At each of those times \(t\), its candidates are the union of the candidates of every method's
  last measurement at or before \(t\): the largest of the method's budgets that count
  ([Which budgets count](#which-budgets-count)) to have finished by \(t\). A failed run adds none, and a method
  without a measurement by \(t\) adds nothing. On a problem with a true formula, the oracle
  ([Models](models.md#the-oracle)), srbf's fitter given the true formula, is one of the methods.
- **Its front area and index.** At each of its times, the front area of the union, measured as a run's
  ([The front area](#the-front-area)); between its times, interpolated in \(\tau\), and averaged over the time range,
  exactly as a method's index ([The curve and its mean](#the-curve-and-its-mean)).

The best known front is relative: it is the best the methods of a comparison have found together by each time, not
the best the problem allows, and it rises when a method that finds better formulas joins. At each measurement of a
method it is at least as high as the method, because it holds the method's candidates. Between two measurements of a
method, the method's curve rises towards its next result while the best known front holds the candidates found so far;
where another method measures in between, the method's curve can pass above it there.

## Reading the index

An index of 1 is the corner of the box over the whole time range: a formula as short as the mean written as a
number that reproduces the validation targets to 26 bits, from 1 ms on. No method reaches it, and the scale is not
built to be reached: below about 1 ms not even the true formula's constants can be fitted
([The time range](#the-time-range)), a formula reaches the left edge only if it costs no more than the mean written as
a number, and noise in the targets keeps the FVU above \(\varepsilon\). So does a prediction in single precision
([The method's own prediction](results.md#the-methods-own-prediction)). The exact laws of the problems of the December 2026
results, calculated in single precision at every step, have a median FVU of about \(2.5 \cdot 10^{-14}\), and half of them lose more
than 0.12 of front area against the same laws in double precision, a law whose values hang on the last digit up to all of
it. What the fixed scale gives is that its axes
are logarithmic and the same for every method and release: a tenfold drop in error moves a formula the same distance
along its axis at an FVU of \(10^{-2}\) as at \(10^{-12}\), so good methods stay apart instead of crowding against
a ceiling.

A method is therefore read against other methods and against the best known front, not against 1:

- **two methods**: the difference of their values, problem by problem, averaged over problems with its 95 % interval
  ([Over problems](#over-problems));
- **a method and the best known front**: the same paired difference, the method's gap to the best known front.

## Over problems

A problem's value is its run's value, one run per problem. The problems are averaged as every srbf result is
([How results are averaged](averaging.md)): each benchmark weighs the square root of its number of problems, the four
problem types weigh a quarter each, a benchmark split across types shares its weight among its parts by their
problems, and within a benchmark every problem weighs the same. The interval is the 95 % interval for these
benchmarks, from the variation of the problems within each benchmark's subsets. Values are reported in %. Two
headlines are built this way:

1. **The index of each method**: its time indices averaged over problems, shown over the method's publication date.
   Its interval also counts the error of the budget times ([The interval of the index](#the-interval-of-the-index)).
2. **The front area over time**: for each budget, the front areas averaged over problems the same way, shown at the
   budget's time \(t_b\). The interval is the front area's; the time is the point's position on the axis.

A problem whose front area is undefined (its targets have no variance, the same for every method) has no index: it is
left out of the mean and still counts in its benchmark's weight. Comparisons are paired: two values on the same
problems give one difference per problem that has both, and the differences are averaged as the values are, with their
95 % interval; a problem only one side has a value on is left out of the mean and still counts in its benchmark's
weight. A method's gap to the best known front is the paired difference of the best known front and the method. The
best known front is averaged the same way: its index, and its front area at each of its times.

Every headline average counts the problem types present equally, so over problems that lack one of the four types it
would still read as the four-type average. Such an average is refused (`srbf.aggregate.IncompleteTypes`, the error
`srbf analyze` gives), unless it is asked for with `partial=True`, as an average over the types the problems hold.

### The interval of the index

Every problem's index depends on the budget times, and the budget times are estimates: averages over the problems a
budget was timed on, whose times vary from problem to problem. The interval must count that error too. Take 100
problems with one budget, a front area of 60 % on each, and a run time of 0.1 s or 10 s, each with probability one
half. In expectation the budget time is 1 s and the index is 30 %. In a sample, the budget time is the geometric mean
of the 100 times, and every problem's index moves with it by the same amount. The indices do not vary across problems,
so an interval that counts only their spread has width 0. It covers 30 % only when exactly 50 runs are fast, which
happens with probability 7.96 %.

The interval counts the time error by linearisation ([Woodruff 1971](#sources)), as for an estimator from two-phase
sampling ([Särndal et al. 1992](#sources), ch. 9). With \(\tau_b = \log_{10} t_b\), the index is
\(\bar I = \sum_p v_p I_p(\tau)\), and to first order an error in the budget times moves it by
\(\sum_b G_b\,(\hat\tau_b - \tau_b)\), where \(G_b = \sum_p v_p\, \partial I_p / \partial \tau_b\). The estimate
\(\hat\tau_b\) is itself an average over timed problems. So each problem's index is replaced by a pseudo-value that adds
the problem's share of that error,

$$
z_p = I_p(\hat\tau) + \sum_b G_b\, \frac{W_t}{W_b}\, a_{bt}\, \frac{\log_{10} t_{p,b} - \mu_{bt}}{\lambda_p D_{bt}},
$$

where the sum runs over the budgets \(p\) was timed on and answered. \(t\) is the type of \(p\), \(W_b\) the weight of
the types that count at budget \(b\), and \(D_{bt} = \sum_{p \in S_t} v_p / \lambda_p\). The pseudo-values are averaged
by the same average, with the same strata, variances and degrees of freedom. The added terms sum to zero under the
weights at every budget, because \(\mu_{bt}\) is the mean that the same weights give. The index itself is therefore
unchanged; only its interval widens. In the example every \(z_p\) is 40 % or 20 %, and the interval covers 30 % with
probability 94.3 %; its half-width is \(t_{0.975,\,99}\,|G|\,s/\sqrt{m}\) exactly, the delta method's, with \(s\) the
standard deviation of the \(m = 100\) log times.

**Centred on the type's time.** The order samples problems within the types, so which problems of a type are timed,
and from which benchmarks, is chance, and which types are timed is not. A timed problem's share is therefore its distance
from its type's time \(\mu_{bt}\). Two benchmarks of one type whose times lie two decades apart widen the interval; two
types that far apart do not. A benchmark of one problem is no exception: had the suite held another problem in its
place, the time would have been another one. An earlier version of this page said that such a benchmark, once timed, is
measured in full and adds no error to the time. For this design that was wrong.

**The factor \(a_{bt}\).** A mean over \(k\) answered fits uses one degree of freedom for its own centre, which the
average's strata, with all \(N_t\) problems of the type, do not see. The factor
\(a_{bt} = \sqrt{k (N_t - 1) / ((k - 1) N_t)}\) gives the type's share the variance \(s^2 / k\) with \(k - 1\) in the
denominator of \(s^2\). It is 1 where the whole type was timed.

The derivative \(\partial I_p / \partial \tau_b\) is exact: the curve is piecewise linear, and moving a budget's time
moves its corner. With \(R = 6\) the width of the time range, an interior budget \(k\) inside the range has derivative
\((A_{k-1} - A_{k+1}) / (2R)\). The first budget, where the curve steps up from 0, has \(-(A_1 + A_2) / (2R)\), or
\(-A_1 / R\) when it is the only one. The last budget has \((A_{K-1} - A_K) / (2R)\). A budget beyond an edge of the
range counts only with the part of the curve inside it, and a budget that does not count has derivative 0.

**Why two phases.** The problems are one sample of what their benchmarks stand for. The problems a budget is timed on
are a second, smaller sample within it. The factor \(1 / \lambda_p\) scales this second sample's share of the error up
to the suite. A type that is timed in full has \(\lambda_p = 1\), and its times still count, as part of the first
sample. The time error is the larger part of the interval for a method with slow budgets, which are timed on few problems.

**Why linearisation, not the bootstrap.** A bootstrap that redraws the problems within each subset and recomputes the
budget times would see the time error too. Within small strata, though, it is biased low: drawing \(n\) problems with
replacement gives their mean \((n - 1)/n\) times the variance the stratified estimate gives, half of it for the many
subsets of two problems ([Rao and Wu 1988](#sources)). Linearisation keeps the variance that every other srbf interval
uses, with the same strata and degrees of freedom, so the index's interval reads like the others.

**Differences.** Two methods are compared by the paired differences \(z^A_p - z^B_p\), each method's correction from
its own budget times. Both are timed along one order, so at budgets timed on the same problems a hard problem slows
both, and that common part cancels. Both methods' budget times are taken over the problems that both have an index on.

**How it was checked.** On simulated suites drawn anew each time, with no failed fits and with a third of them failing,
the interval covers the index that a full timing would give: 97.0 % of the draws without failed fits, 95.0 % with them
(300 draws each; 95 % is the aim, and 300 draws of a 95 % interval give 91.5 to 98.5 %). Without the time terms it covers
only 65.7 % and 88.3 %.

## Limits

- A budget's time is one geometric mean over the problems, so the interpolation switches at the same time on every
  problem. This misses the link between a problem's time and its result: a method that stops early when it succeeds
  is undervalued.
- The interval of the index holds fixed which budgets count ([Which budgets count](#which-budgets-count)), as decided
  from the estimated budget times. Two budgets whose times nearly tie could swap order in another sample, and the
  interval does not see that.
- The interval's degrees of freedom are those of the problems' strata, although a slow budget's time rests on 4 answered
  fits per type. In simulations of the release (112 benchmarks, 14,261 problems, 2,000 draws per setting) this kept its
  value: 94.3 to 95.9 % coverage. Degrees of freedom built from the few fits gave intervals about a tenth wider that
  covered 96 to 98 %.
- A benchmark of one problem has no spread of its own, and takes the pooled variance of its type's subsets, the time
  terms of the sampled problems included. Such benchmarks carry 27 % (no failed fits) and 32 % (a third of them failing)
  of the time terms' variance in the same simulations, against 23 to 24 % of the areas' own. They make the interval a
  little too wide.
- The interval of one problem type's index rests on that type's timed problems alone, at slow budgets on 4 of them. It
  is the least certain of the intervals here.
  Its areas and its budget times both use the weights of an average over that type alone. Inside the average over all
  four types the same problems have slightly different weights, so a budget's time for one type is not exactly the type's
  part of the budget's time (0.6 % apart in the median of 2,900 stored cases, at most 12 %).
- The best known front's interval does not count the error of the budget times yet. Its times are those of all the
  methods, each with its own error, and its index is averaged as a plain per-problem value. A method's gap to the
  best known front, `difference_over_problems(best, method)`, therefore counts no time error on either side: neither
  the best known front's nor the method's.
- \(L_{\mathrm{hi}}\) is a worst case over all datasets with the targets' variance; see
  [the right edge](#the-right-edge-writing-the-targets-out).
- The budget times are read off the timing order with a stopping rule: every budget is timed on its first 40
problems, and moves on to the first 128, 1,024, 8,192 or all of them while the time measured on the current prefix
falls in a faster band (under 64 s, 8 s, 1 s, 1/8 s). A budget near a band edge whose first problems happen to run
slowly stops early, and one whose first problems run fast is timed again on more, so the measured time leans toward
slow times, never toward fast ones. The lean falls on methods whose run times vary a lot near a band edge. Replayed with a
first prefix of 16 problems on earlier timing records of 30 methods at 320 budgets, it moved 14 budget times by more than 1 % and 5 by more than 5 %,
the largest by +19 %, and no method's index by more than 0.006 points. Deciding each budget's band from the next
faster budget's time instead leans less (at most +4.5 %), but it times fewer problems wherever a method's time grows
more slowly than its budget, and its error is the larger one at 46 of the 320 budgets against 14; the stopping rule
above is kept.

## In the package

The definitions are `srbf.headline`, and every price goes through `srbf.pricing.price_bits`, the function the judge's
MDL columns use. It prices a candidate as written: the expression the method returned, read by the engine's reader,
with nothing simplified (the data flow is in [Metrics](metrics.md#formula-length-predicted_mdl-ground_truth_mdl-mdl_ratio)).
A candidate's FVU is that of what the method itself predicts with it
([The method's own prediction](results.md#the-methods-own-prediction)):

```python
from srbf.headline import (Measurements, Run, Timed, average_over_problems, best_known_index, box_edges, budget_times,
                            difference_over_problems, index_difference, index_over_problems, problem_front_area,
                            time_index)

# per problem: the box, from the support targets
l_lo, l_hi = box_edges(y_support, engine)

# per run: every candidate's price in bits and FVUs on the validation and the fitting points; the validation FVUs
# count, the fitting ones on a problem without validation points; None where the targets have no variance
area = problem_front_area(bits, fvu_val, fvu_fit, l_lo=l_lo, l_hi=l_hi, y_validation=y_validation, y_fit=y_support)

# a method on the suite: its budgets, every problem's front area at each budget (keyed by catalog and row), and per
# budget the calibrated seconds of the problems it was timed on (None for a failed fit) with the sample they are, as the
# ladder of the timing order records it (None: every problem was timed). One problem is written out here
pysr = Measurements(budgets=[1, 8, 64], areas={"feynman": {0: [0.31, 0.42, 0.47]}},
                    timing=[Timed({("feynman", 0): 0.04}, sample), ...], order=timing_order, method="PySR")
# where each problem stands: its catalog's benchmark, its subset and its problem type
placed = dict(benchmarks={"feynman": "Feynman"}, subsets={"feynman": {0: "I"}}, types={"feynman": {0: "scientific"}})

t = [b.seconds for b in budget_times(pysr, **placed)]    # each budget's time, None where it has none
index = time_index(pysr.budgets, t, pysr.areas["feynman"][0])          # one problem's index
result = index_over_problems(pysr, **placed)      # the method's index; its interval counts the times' error
print(result.value, result.lo, result.hi, result.label)  # an IncompleteIndex has a label and no value
gap = index_difference(pysr, other, **placed)     # two methods, paired by problem

# per problem: every method's runs (budget, budget time, candidates), the oracle's among them where there is a true
# formula; the best known front's index
runs = {"pysr": [Run(budget, t_b, bits, fvu_val, fvu_fit), ...], "oracle": [...]}
best = best_known_index(runs, l_lo=l_lo, l_hi=l_hi, y_validation=y_validation, y_fit=y_support)

# any other per-problem value, averaged or paired with the same weights: catalog -> each problem's value (metadata as
# lists in the problems' order), or catalog -> {problem: value} (metadata keyed by problem)
areas_at_8 = average_over_problems({"feynman": [0.42]}, benchmarks={"feynman": "Feynman"},
                                   subsets={"feynman": ["I"]}, types={"feynman": ["scientific"]})
gap_to_best = difference_over_problems(best_by_problem, pysr_by_problem, **placed)
```

A run's candidates and srbf's judgement of them come from its candidate store: `srbf.candidates.iter_candidates`
gives, problem by problem, every candidate's `bits`, `fvu_fit` and `fvu_val`, and `meta["prediction_success"]` says
whether the run answered ([Candidates](adapters.md#candidates)).

`front_area_split` names the points a problem's front area is measured on (`"val"`, `"fit"`, or None where it is
undefined), and `front_area` is the area of candidates in a box. `front_coordinates` gives the candidates' \((u, v)\),
`dominated_area` the area of points already in the unit box, `best_known_front` the best known front's times and
front areas on a problem,
`kept_budgets` the budgets that count, `budget_time` the weighted geometric mean of given times and weights,
`time_index_gradient` the derivative of a problem's index with respect to each budget's log10 time, and
`mean_prefix`, `lower_edge_bits` and `upper_edge_bits` the edges one at a time. Each problem's weight in the average
is `srbf.aggregate.problem_weights`, the average's own weights.

The timing order is `srbf.timing_order`, built and checked with `scripts/build_timing_order.py`. It is one frozen
order of the suite's problems per problem type, by the key U / w (sequential Poisson sampling, Ohlsson 1998),
with the four types interleaved so that the prefixes 40, 128, 1,024 and 8,192 nest. The script reads every problem's
targets from the frozen draws and leaves out the problems without an index; the manifest lists them per catalog
(`without_index`), and they still count in their benchmark's weight, as in the index. `build_order` draws the order from
the problems and a recorded seed, `check_order` refuses a manifest that is not exactly that order, `prefix` and
`type_prefix` read problems off it, and `inclusion` gives each problem's inclusion probability at a prefix. The
budget times above are read off it.

A budget is timed on the order by `srbf.timing_order.next_step`, a rule that reads nothing but the fits of the problems
run so far. The budget starts on the first 40 problems. While its measured time is below 64 s it moves on to the first
128, below 8 s to 1,024, below 1 s to 8,192 and below 1/8 s to the whole suite, and it never moves back. In each prefix
a problem type with fewer than 4 answered fits goes on along its own order, one problem at a time, until it has 4 or has
run its part of the next prefix. The measured time is the mean log10 time of each type, its fits weighted by
\(w / \lambda\) (the problem's weight in the srbf average over its probability of being in a sample of that size),
averaged over the types with 4 answered fits at the types' weights. When a type is left out, the time carries the label
"timed on *k* of 4 types"; when every type is, the budget has no time. `scripts/run_timing_ladder.py --order` runs the
rule:

```bash
SRBF_ROOT=<root> python scripts/run_timing_ladder.py -c <config> --order <order.json> --model-name mymethod
```

A budget can be timed on more problems than the rule asks for: `--at-least 1024=256` stands for at least the order's first
256 problems at budget 1024, `--at-least 1024=measured:64` for at least the first 64 measured ones. They are added where the
rule has stopped, every problem counts with its chance of being in the larger sample, and the budget does not move again.
The result file records the parts of the order it was run on, so a later call keeps them.
Which problems are added has to be decided without looking at their times.

`--leave-out problems.csv` does not time the problems a file lists, by the columns `catalog`, `row` and `eq_id`; a line whose
`eq_id` is not the one the catalog's draws hold in that row is refused. A problem left out keeps its place in the order and
counts like one without an answer: it is in no mean, and the chances of the other problems stay those of the whole sample. The
budget's mark names its problems that were left out (`left_out`), and a later call leaves them out too.

`--save-every 500` writes the result file every 500 problems instead of as often as the config says (`runner.save_every`).
Each write covers the whole file, so at a fast budget with thousands of problems the writes can take longer than the fits. A
write lies between two fits and is in no fit time. A run that is killed loses the fits since the last write, and the next
call fits them again: keep it to budgets whose 500 fits take minutes, for example with `--up-to`.

The script starts the method once per step, so at most a few times per budget, and writes one result file per budget, whose rows
name their catalog.

A budget that an earlier call timed is read again unless the same srbf, libraries and config timed it: `srbf run` compares
its result file with the run, fits nothing, and the budget has no time where another srbf, config, worker or checkpoint
wrote the file.

The order is a sample, so its seed is fixed before any manifest of a release is built, by a stated rule, and never
chosen by looking: a seed picked after a look at the orders, or redrawn until a prefix looks right, would bias every
timed budget. The rule is the first 4 bytes, big-endian, of the SHA-256 of `srbf timing order ` followed by the
release's name, which stays below 2<sup>53</sup> so that every JSON reader reads it exactly. For Release 2026-12 that
is 3717154459. The seed is recorded in the CHANGELOG, the order is built once, and it is never redrawn: a rebuild with
another seed is a new release of the order, with its reason stated.

## Sources

- Cover, T. M. and Thomas, J. A. (2006). *Elements of Information Theory*, 2nd ed. Wiley. Thm. 10.3.2 (the
  rate-distortion function of the Gaussian) and Problem 10.8 (the Gaussian as the hardest case under squared error).
- Fleming, P. J. and Wallace, J. J. (1986). How not to lie with statistics: the correct way to summarize benchmark
  results. *Communications of the ACM* 29(3), 218–221. [doi:10.1145/5666.5673](https://doi.org/10.1145/5666.5673)
- Gray, R. M. and Neuhoff, D. L. (1998). Quantization. *IEEE Transactions on Information Theory* 44(6), 2325–2383.
  [doi:10.1109/18.720541](https://doi.org/10.1109/18.720541)
- Hansen, N., Auger, A., Brockhoff, D., Tušar, D. and Tušar, T. (2016). COCO: Performance assessment.
  [arXiv:1605.03560](https://arxiv.org/abs/1605.03560)
- Kostina, V. and Verdú, S. (2012). Fixed-length lossy compression in the finite blocklength regime. *IEEE
  Transactions on Information Theory* 58(6), 3309–3338. [arXiv:1102.3944](https://arxiv.org/abs/1102.3944)
- Lapidoth, A. (1997). On the role of mismatch in rate distortion theory. *IEEE Transactions on Information Theory*
  43(1), 38–47. [doi:10.1109/18.567644](https://doi.org/10.1109/18.567644)
- Liu, Z. et al. (2021). Winning solutions and post-challenge analyses of the ChaLearn AutoDL challenge 2019.
  [arXiv:2201.03801](https://arxiv.org/abs/2201.03801)
- López-Ibáñez, M. and Stützle, T. (2014). Automatically improving the anytime behaviour of optimisation algorithms.
  *European Journal of Operational Research* 235(3), 569–582.
  [doi:10.1016/j.ejor.2013.10.043](https://doi.org/10.1016/j.ejor.2013.10.043)
- Ohlsson, E. (1998). Sequential Poisson sampling. *Journal of Official Statistics* 14(2), 149–162.
- Rao, J. N. K. and Wu, C. F. J. (1988). Resampling inference with complex survey data. *Journal of the American
  Statistical Association* 83(401), 231–241.
- Särndal, C.-E., Swensson, B. and Wretman, J. (1992). *Model Assisted Survey Sampling*. Springer, New York. Ch. 9
  (two-phase sampling).
- Woodruff, R. S. (1971). A simple method for approximating the variance of a complicated estimate. *Journal of the
  American Statistical Association* 66(334), 411–414.
