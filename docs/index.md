# srbf

**srbf**, the Symbolic Regression Benchmark Framework, runs symbolic regression methods on the same
expressions, sampled the same way, and reads every prediction with one judge. A method is plugged in with a
small adapter, a YAML config describes the evaluation, and four commands take it from a first
smoke test to a report:

```bash
srbf new mymethod                    # scaffold an adapter for your method
srbf check   -c config.yaml          # a few real problems, step by step
srbf run     -c config.yaml -v       # the evaluation
srbf analyze -c config.yaml --partial-types -o report
```

`--partial-types` lets the report average over the problem types that were run; published averages cover all four
([Results](results.md#the-standard-report)).

The published results of the methods entered so far are on the
[results explorer](https://psaegert.github.io/srbf/).

## What srbf gives you

- **29 catalogs in one suite.** Feynman, FastSRB, Nguyen and the other classical suites, physics
  collections and synthetic corpora, all served by [`symbolic-data`](https://github.com/psaegert/symbolic-data)
  and fetched on first use. A release covers more problem sets, measured data among them, on data frozen for every
  method. See [Benchmarks](benchmarks.md).
- **Any method, in its own environment.** A worker is one Python file with a `fit()` function. It
  runs in the interpreter you name, with whatever torch, Julia or NumPy version your method needs.
  See [Adding your method](adapters.md).
- **One judge.** Every method predicts on held-out points with its own formula. srbf scores these predictions, prices the
  formula as it is written and compares it with the ground truth in one canonical form, by the same rules for every method.
  See [Metrics](metrics.md).
- **Evaluations that scale.** Inline `!sweep` ladders, whole-suite configs, resumable runs, and
  sharding across GPUs with a checked merge. See [Running evaluations](running.md).
- **Statistics that fit the design.** Paired comparisons on the same expressions, rank analysis with
  critical differences, bootstrap intervals. See [Paired comparisons](paired.md).
- **Stated provenance.** Every configuration carries a label for who chose it, and every result file
  records what ran. See [Fairness](fairness.md).

## Install

```bash
pip install srbf                 # the framework, the metrics and the adapters of the worker protocol
pip install "srbf[baselines]"    # plus what the PySR, NeSymReS and E2E adapters import
pip install "srbf[analysis]"     # plus matplotlib, for the figures of `srbf analyze`
```

srbf needs Python 3.12 or newer and installs `symbolic-data` and `simplipy` with it. A method with dependencies of
its own, Flash-ANSR among them, runs in an environment of its own ([Models](models.md)).
The example configs live in the [repository](https://github.com/psaegert/srbf); clone it to run them.

## Where to go next

| You want to | Read |
|---|---|
| see it work in a minute, without a GPU or a model | [Quickstart](quickstart.md) |
| understand the vocabulary: ground truth, problem, catalog, budget, judge | [Concepts](concepts.md) |
| enter your own method | [Adding your method](adapters.md) |
| write a config, sweep a budget, run on a cluster | [Running evaluations](running.md) |
| look up a command or a flag | [Command line](cli.md) |
| read result files, derive metrics, build a report | [Results](results.md) |
| know exactly what a metric measures | [Metrics](metrics.md) |
| score a method's whole front of formulas over time | [The headline index](headline.md) |
| compare two methods, or rank many | [Paired comparisons](paired.md) |
| pick catalogs or bring your own | [Benchmarks](benchmarks.md) |
| install and configure the built-in methods | [Models](models.md) |
| see how methods are kept on equal terms | [Fairness](fairness.md) |

## Citing

srbf accompanies Saegert & Köthe, *Breaking the Simplification Bottleneck in Amortized Neural
Symbolic Regression* ([arXiv:2602.08885](https://arxiv.org/abs/2602.08885)). srbf is MIT licensed;
the catalogs keep the licenses of their sources, listed in
[THIRD_PARTY_LICENSES](https://github.com/psaegert/srbf/blob/main/THIRD_PARTY_LICENSES).
