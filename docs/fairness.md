# Fairness and provenance

The authors of srbf also enter a method of their own: the benchmark and Flash-ANSR share authors.
srbf answers that in its structure. Every method goes through one protocol, every configuration
carries a label for who chose it, and the labels are shown wherever methods are compared.

## One protocol for every method

- **The same expressions, sampled the same way.** Every method is evaluated on the same expressions from the same
  catalogs, with points drawn from the same distributions, and comparisons pair the methods expression by
  expression ([Paired comparisons](paired.md)). The configs of a release go further: every method reads the same
  frozen points ([Benchmarks](benchmarks.md#draws-the-same-data-for-every-method)). A run without frozen draws, such as
  one of `suite: srbf`, draws its own points. Holdout rules belong to the data source, so they apply to the data and
  never to one method.
- **The same scoring.** Metrics are derived from stored predictions by one code path. A method
  that returns no prediction has failed the problem on every success metric, for every method alike
  ([Metrics](metrics.md#success-metrics-and-analysis-metrics)).
- **The same timing conditions.** The driver fits one problem at a time, so a fit never competes
  with another. Anything that does not depend on the data may happen before the clock starts:
  loading weights, compiling, warming up on a fixed synthetic problem. This happens once per worker
  process and again after every worker restart. Everything after the problem's data arrives counts
  toward fit time. The same rule applies to every method ([Setup before the clock](#setup-before-the-clock)).
- **The same comparison rules.** Methods are compared at equal budgets or at equal time, expression by
  expression. The published rankings test the difference of every pair of methods and correct for the number of pairs
  with Holm's method ([How results are averaged](averaging.md#comparing-two-methods)). For your own results, srbf also
  has an exact test for two methods and a rank analysis with critical differences for many
  ([Paired comparisons](paired.md)).

## How time is measured

Seconds depend on the machine, its GPU and whatever shares it. Published times therefore come from one reference machine
that runs one problem at a time with nothing else on it. All methods are timed on the problems of one random order, the
timing order, drawn once per release. A budget starts with the first 40 problems of the order, ten of each problem type.
Only while it is fast does it go on: to 128 problems below 64 seconds per problem, to 1,024 below 8, to 8,192 below 1 and
to the whole suite below 1/8. A slow budget is therefore timed on few problems, and its time is less certain than a fast
one's.

A budget's time is the geometric mean of its fits' seconds, within each problem type with the problems weighted as in the
suite's average, and over the four types with equal weights ([The headline index](headline.md#a-budgets-time)). A
problem's weight comes from the number of problems its benchmark has in the whole suite, not in the sample. A fit that
returns no prediction does not enter the time; how often that happens is a metric of its own, the success rate. A type
with fewer than four answered fits goes on along its own part of the order until it has them. If it runs out, the time
covers the other types, and every table, chart and record that shows it says "timed on 3 of 4 types".
A fit's time includes producing every expression the method returns, its front with its answer, and leaves out srbf's
judging of them ([Candidates](adapters.md#candidates)).

Three scripts in the repository implement the protocol. They expect a config with one experiment per catalog and a sweep
named `ladder`, like [the configs of a release](running.md#a-releases-configs):

```bash
python scripts/build_timing_order.py --help    # draws the order, once per release
python scripts/run_timing_ladder.py -c <config> --order <root>/data/timing_order.json --model-name mymethod
python scripts/site_timing.py --order <root>/data/timing_order.json --out timing.json \
    --timed mymethod=<root>/results/evaluation/timing/mymethod/order
```

The last one makes the time axis of the results explorer. A budget has a place on it once the ladder has finished timing
it. Releases up to 2026-09 were timed in another way, on a fixed sample of 262 problems, with the arithmetic mean of the
seconds.

Check a machine's clock before you take times from it. On one virtual machine the clock that Python's
`time.perf_counter` reads ran 8 % fast, so every fit looked 8 % slower than it was, and a process that did nothing but
compute seemed to get only 92 % of the wall time as CPU time. Its CPU seconds were right. On Linux,
`time.clock_gettime(time.CLOCK_MONOTONIC_RAW)` reads a clock that no time service adjusts: over a minute, the two may
differ by milliseconds, not by seconds.

Recovery metrics do not depend on the machine as long as the budget ends the fits: a config then gives the
same numbers, up to sampling noise, wherever it runs. Some fits end at a limit in seconds instead, the
method's own or srbf's ([Time limits](adapters.md#the-config-keys)). A slower machine gets less of the
search done by then, so there the numbers can be lower.

### Setup before the clock

Anything that does not depend on the data may happen before the clock starts: loading weights,
compiling, warming up on a fixed synthetic problem. This happens once per worker process and again
after every worker restart. Everything after the problem's data arrives counts toward fit time, until
the method holds its answer ([When the clock stops](#when-the-clock-stops)). The same rule applies to
every method.

srbf applies it in three steps before a method's first timed problem:

1. **Loading.** A worker's `load` runs when its process starts; an in-process adapter loads its
   model when it is built and moves it to its device in `prepare`.
2. **Preparing.** A worker may define `setup`, which runs after `load`: compiling, or warming up on
   a problem of the worker's own, which it can skip when srbf's warm-up problem follows
   ([Before the clock](adapters.md#before-the-clock)).
3. **The warm-up problem.** With `runner.warmup: true`, srbf sends one fixed problem through the
   method's fit: \(1.5\,x_1 \sin(x_2) + 0.5\) on 512 support and 512 validation points drawn
   uniformly from \([-5, 5]^2\) with seed 0, without noise. Its answer is discarded: it is never
   judged, stored or counted. It runs through the whole fit, at the run's budget, so whatever the
   method compiles or caches on its first fit is ready before the first timed problem. What a method
   compiles only when a search happens to need it is not: such a method's worker compiles it in
   `setup` (TiSR's does, [Models](models.md#tisr)).

A worker that crashes, times out or hangs is restarted, and the new process goes through the same
steps before its next timed problem. The seconds of each step go into the result file's
`__meta__['setup']`, one record per start of the method, and never into a `fit_time`
([Results](results.md#what-a-result-file-records)). A warm-up the method fails is recorded there with
the reason and reported as a warning; the run goes on. A warm-up that takes a worker down counts as
a crash of the worker (`max_restarts`).

The timing runs turn the warm-up on: `scripts/run_timing_ladder.py` sets `runner.warmup: true` in
every unit it runs, unless the config sets the key itself. The other runs leave it off by default.
Their times are not published, the warm-up does not change what a method can answer, and it costs one
fit at the run's budget per worker start, in every shard and after every restart. Set
`runner.warmup: true` in a run whose times you want to read the way the published ones are measured.

### When the clock stops

The clock stops once the method holds its answer and its candidates as its own objects: a tree, an
equation, a front. Choosing them is part of the method's work and is timed, such as the selection of
a hall of fame or a Pareto front, or a refit of its members. Writing them out as text is not timed,
whether the method's printer or srbf's rewrite into the benchmark's operators does it, and neither is
anything srbf computes from them, such as predictions on the data.

Some methods write text inside their own fit, where a worker cannot separate it from the search
without changing the method. That part stays in `fit_time`, and the method's section in
[Models](models.md) says so.

## Baselines run at their upstream defaults

> A method's default hyperparameters are part of the method. srbf does not tune a baseline up and
> does not tune it down. Where a default is consequential on these benchmarks, srbf measures the
> consequence and documents it next to the method's results.

PySR's complexity budget is the worked example. Its default `maxsize` is 30 nodes. As the catalog writes
them, seven of the 120 FastSRB laws (5.8 %) need more, the largest 40. Each also has a form of at most 30,
so the limit alone rules none of them out. The limit is a property of running PySR as it ships, and
`python scripts/audit_pysr_maxsize.py` counts these laws for any catalog against the PySR you have
installed. The adapter's optional `maxsize` key exists for side experiments; published results use the default.

Two things are set by the benchmark and not by a method's defaults, by one rule for every method: the
operators, which are those of the families that cover the benchmarks, as far as the method lets its user choose them
([The operators a method searches over](models.md#the-operators-a-method-searches-over); PySR searches over these, not
over its own default set), and the budget, which is swept and never tuned.

## Configuration provenance labels

Every config states who chose the method's configuration:

```yaml
run:
  model_adapter:
    type: pysr
    config_provenance: upstream_default
```

| label | meaning |
|---|---|
| `upstream_default` | the method's own released defaults, apart from the operator vocabulary and the swept budget; nothing was tuned in either direction |
| `author_blessed` | the configuration the method's authors use to benchmark it: supplied, approved or published by them |
| `harness_tuned` | the benchmark maintainers chose the configuration, or part of it |

The label is validated when the config is loaded and stored in every result file, next to the
record of what ran ([Results](results.md#what-a-result-file-records)). A config without the key is
read as `harness_tuned`: an unlabeled configuration was chosen by whoever assembled it. A config that sets
`selection` is `harness_tuned` too: srbf, not the method, then picks the method's answer
([Picking among candidates](adapters.md#the-config-keys)).

The configs in the repository are labeled as follows, and a test keeps them that way:

- **DSO:** uDSR\* is `author_blessed`: the configuration its authors published with the method and ran on SRBench (the
  uDSR paper's Table 3, with the entropy weight of the released regression configs, [Models](models.md#dso)), for the
  parts the public release has. Its library defaults differ: plain policy gradient instead of priority queue training, and
  GP-meld off. DSR is `upstream_default`: the regression configuration DSO ships, with the constant token its authors
  advise for data with constants.
- **PySR, NeSymReS, E2E:** `upstream_default`. E2E's authors use more than one set of settings; [Models](models.md#e2e)
  says which values srbf takes.
- **Operon:** `author_blessed`: the configuration its first author published for running it as a benchmark
  baseline, without its hyperparameter search. Its library defaults differ: one objective and no local
  search, which no benchmark run by its authors has used. Its generation limit is a backstop the author sets only
  high enough for the evaluation budget to end a search first; srbf raises it with its larger budgets so that it
  never ends a search, and the evaluation count stays the only budget, as the author intends.
- **RILS-ROLS:** `author_blessed`: the configuration its first author committed for running it as a
  benchmark baseline (his SRBench submission), without the hyperparameter grid that the benchmark's
  maintainers searched around it. It differs from the library's defaults in the sample size, which it
  lets the method choose; on up to 10,000 points the method takes them all, as the default does.
- **TiSR:** `harness_tuned`: its own defaults at the pinned commit of its main branch, but that version returns
  a hall of fame and no single answer, so srbf picks one with `selection: {mode: mdl}`, a rule the maintainers
  chose. A TiSR release that returns its own answer would run as `upstream_default`. The protocol of its author's
  benchmark paper, with its operators and forbidden nestings and a complexity cap per problem taken from the ground
  truth, runs as a `harness_tuned` config under `configs/evaluation/panels/`, a check against the paper's numbers.
- **Flash-ANSR, every size:** `author_blessed`. For these entries the method's authors and the
  benchmark's maintainers are the same people, which is exactly what the label discloses. Any
  method's authors get the same slot on the same terms.
- **The prior reference:** `author_blessed`, like the Flash-ANSR entries whose configuration it
  shares. It samples expressions from Flash-ANSR's training prior without a model and passes them
  through the same refinement and ranking.
- **The oracle:** `author_blessed` on the same grounds. It passes the problem's ground truth through the same
  refinement and ranking, so it is a ceiling for the fitting stage, not a competitor. The oracle also accepted the
  release's frozen draws: a problem keeps the first set of points on which the oracle recovers its formula
  ([Benchmarks](benchmarks.md#draws-the-same-data-for-every-method)). Its fitter (`srbf.fit`) works like Flash-ANSR's,
  so the points are ones on which this kind of fitter succeeds once it is given the right formula. Every row records
  the attempt its points come from (`draws_attempt`), so the results on the problems that kept their first attempt can
  be compared with the results on all.
- **GP-GOMEA:** `author_blessed`: the configuration its first author committed for running it as a benchmark baseline
  (SRBench 2021), without the grid of hyperparameter settings that the same author's file holds beside it
  ([Models](models.md#gp-gomea)). Its library defaults differ: they run the interleaved multistart scheme, which the
  author turned off for benchmarking, and stop after 60 seconds.
- **QLattice:** `author_blessed`: the configuration its authors submitted to SRBench, their own loop for 200
  epochs with models ranked by feyn's `wide_parsimony` criterion. The library's `auto_run` defaults differ: 10
  epochs and the Bayesian information criterion.
- **Bingo:** `author_blessed`: the configuration its authors ship for benchmarking and submitted to
  SRBench. Its library defaults differ: stack size 32, no simplification, crossover and mutation
  probability 0.4, and the four arithmetic operators only.

## Submitting a configuration for your method

srbf runs one configuration per method (one per model size for a method that comes in sizes); the
budget is swept, not tuned. If you author or maintain a method and another configuration
represents it better than its defaults:

1. Open a pull request that changes or adds the method's config under `configs/evaluation/` with
   `config_provenance: author_blessed`, following [Adding your method](adapters.md).
2. Say in the pull request that you author or maintain the method, or link an endorsement from
   someone who does, and describe what the configuration changes and why.
3. After the merge we aim to run the method again under the standard protocol, as compute allows,
   and its entries then carry the new label.

## Verifying decontamination

A model trained on generated expressions should not have seen the benchmark expressions.
`srbf decontamination -t <training catalog>` probes every benchmark problem against the training
catalog's holdout and reports the coverage per catalog. The check fails closed: a problem that
cannot be probed is reported as unverified, not as covered, and the exit code is 0 only when every
problem is verified as held out; a miss and an unverified problem both give exit code 1. See the
[command reference](cli.md#srbf-decontamination).

## Comparisons state their labels

A comparison between an `author_blessed` method and an `upstream_default` baseline is legitimate
as long as the reader can see which is which. On the results explorer the label stands next to
every method's name.
