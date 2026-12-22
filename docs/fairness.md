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

Seconds depend on the machine, its GPU and whatever shares it. Published times therefore come from
one reference machine that runs one problem at a time with nothing else on it, on a fixed subset of
the suite: 262 problems, stratified by catalog, the same instances for every method and every
budget. The results explorer averages each benchmark's mean time over the benchmarks like every other
number it shows (the problem types the same, and within a type each benchmark weighing the square root of its number
of problems in the sample, see [How results are averaged](averaging.md)). A fit that returns no prediction does not enter the mean time; how often that happens
is a metric of its own, the success rate. A fit's time includes producing every expression the
method returns, its front with its answer, and leaves out srbf's judging of them
([Candidates](adapters.md#candidates)).

Three scripts in the repository implement the protocol. They expect a config with one experiment
per catalog and a sweep named `ladder`, like the configs under `configs/evaluation/scaling/`:

```bash
python scripts/freeze_timing_subset.py -c <config> --out-dir <root>/timing_data   # draw the subset once
python scripts/run_timing_ladder.py    -c <config> --data-dir <root>/timing_data --model-name mymethod
python scripts/timing_readout.py --root <root> --manifest <root>/timing_data/timing_subset.json --models mymethod
```

The subset the published times were measured on is `configs/timing/timing_subset.json`. The results
explorer's time axis is rebuilt from the timing result files with
`python scripts/site_timing.py --manifest configs/timing/timing_subset.json --subset <key>=<results dir> --out timing.json`;
a rung is placed on the axis only once every catalog has all of its problems.

The reference machine is no virtual machine. On one of those, almost idle, a process that did nothing but compute was
credited with only 92 % of the wall time as CPU time. Times measured there, wall or CPU, are not comparable with those
of the reference machine.

Recovery metrics do not depend on the machine: a config gives the same numbers, up to sampling
noise, wherever it runs.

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
   method compiles or caches on its first fit is ready before the first timed problem.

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

PySR's complexity budget is the worked example. At its default `maxsize` of 30, seven of the 120
FastSRB expressions (5.8 %) cannot be represented at all; the largest needs 40 nodes. That is a property of
running PySR as it ships, and `python scripts/audit_pysr_maxsize.py` measures it for any catalog
against the PySR you have installed. The adapter's optional `maxsize` key exists for side
experiments; published results use the default.

Two things are set by the benchmark and not by a method's defaults, for every method alike: the
operator vocabulary, which is the one the expressions are written in (the PySR adapter searches over these
operators, not over PySR's own default set), and the budget, which is swept and never tuned.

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
  uDSR paper's Table 3, with the entropy weight of the released configs, [Models](models.md#dso)), for the parts the
  public release has. Its library defaults differ: plain policy gradient instead of priority queue training, and
  GP-meld off. DSR is `upstream_default`: the regression configuration DSO ships, with the constant token its authors
  advise for data with constants.
- **PySR, NeSymReS, E2E:** `upstream_default`.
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
  so the points are ones on which this kind of fitter succeeds once it is given the right formula. Whether that favors
  Flash-ANSR has not been measured. Every row records the attempt its points come from (`draws_attempt`), so the
  results on the problems that kept their first attempt can be compared with the results on all.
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

**The published T8 models.** Their training catalog (`catalog_train.yaml`, beside each checkpoint) belongs to an older
SimpliPy, and srbf cannot load the engine it names. It also names the held-out catalogs without a version, which loads
newer versions than the models were trained against. Write a copy that names srbf's engine, an engine mode it has, and
version 1 of every catalog, and check that:

```bash
sed -e 's/^simplipy_engine: .*/simplipy_engine: acj-4-llm_0.15/' -e 's/^- f64$/- strict/' \
    -e '/^holdout_pools:/,/^[a-z]*:$/ s/^- \(.*\)/- \1@1/' \
    "$SRBF_ROOT/models/psaegert/flash-ansr-v25.0-T8-3M/catalog_train.yaml" > catalog_check.yaml
srbf decontamination -t catalog_check.yaml -b nguyen@1 fastsrb@1 -v
```

The check then asks the question with srbf's canonical forms instead of the ones the model was trained with. A formula
the two write differently can come out as a miss although training held it out. It takes minutes, because it loads every
held-out catalog. For Nguyen and FastSRB it finds all 132 problems held out.

## Comparisons state their labels

A comparison between an `author_blessed` method and an `upstream_default` baseline is legitimate
as long as the reader can see which is which. On the results explorer the label stands next to
every method's name.
