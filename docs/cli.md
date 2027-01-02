# Command line

```text
srbf {new, check, run, status, merge, analyze, table, rejudge, decontamination}
```

`python -m srbf` is the same program. Every command prints its own `--help`.

## `srbf run`

Evaluate a config: every experiment and every sweep rung it defines, one after the other.

| flag | meaning |
|---|---|
| `-c`, `--config` | the config file (required) |
| `--experiment` | run one experiment of the config |
| `--sweep-filter` | run the rungs whose axis labels match, `AXIS=VALUE`; several as `AXIS=VALUE,AXIS=VALUE`, all of which must match. A ladder rung is labelled by its budget (`ladder=64` for 64 draws, [Running](running.md)); a filter that matches no rung, or a pair without `=`, exits non-zero and lists the rungs; an empty filter selects every rung |
| `--shard` | `K/N`: evaluate every N-th problem starting at K (from 0) and write `<output>.shard-K-of-N.<ext>` |
| `-n`, `--limit` | the number of problems, including those already in a resumed file |
| `-o`, `--output-file` | the result file, overriding `runner.output` |
| `--save-every` | write the result file every N problems |
| `--no-resume` | start over and overwrite an existing result file |
| `--allow-differing KEY` | when continuing a result file, or finding it finished: an identity entry this run may differ in from the run that wrote it, such as `git.commit` for a run continued under a fixed commit (repeat for more); without it, a run that differs stops before its first problem ([Resuming](running.md#resuming)) |
| `--allow-other-release` | run although the config's frozen draws belong to a release of another protocol than the one this srbf records; without it, the run stops before the method is loaded ([Protocol ids](benchmarks.md#draws-the-same-data-for-every-method)) |
| `-v`, `--verbose` | a progress bar and one line per run |

A filter that matches no rung runs nothing. As each run ends, the command prints how many of its problems have an
answer and why the others have none ([Results](results.md#the-report-of-a-result-file)). The exit code is 1 when a run
holds a problem that srbf itself failed: that run is to be run again
([Results](results.md#problems-srbf-itself-failed)). See [Running evaluations](running.md).

## `srbf check`

Walk a config end to end on a few real problems before the long run. The exit code is 1 when a
step failed.

| flag | meaning |
|---|---|
| `-c`, `--config` | the config file (required) |
| `--experiment` | the experiment to check; by default the first |
| `--all` | check every experiment |
| `--sweep-filter` | the rung to check, as for `run` (a filter that matches no rung fails the check); by default the first |
| `-n`, `--problems` | problems to fit per experiment; by default 2 |

## `srbf status`

Report how far every run of a config is, from its result files. No model and no worker is loaded.

| flag | meaning |
|---|---|
| `-c`, `--config` | the config file (required) |
| `--experiment` | report one experiment |
| `--sweep-filter` | report the rungs whose axis labels match, as for `run`; a filter that matches no rung exits non-zero |
| `--shard` | `K/N`: report the shard files of that shard |

Each run is `done`, `started`, `not started`, `partial merge` (merged with `--allow-partial`) or `to be run again`
(it holds a problem that srbf itself failed, [Results](results.md#problems-srbf-itself-failed)), with the problems
on disk out of its total. Below a run that holds problems without an answer stand their number by class and each
distinct error text with its count ([Results](results.md#the-report-of-a-result-file)), and the last lines compare
the budgets of a ladder. The exit code is 0 only when every selected run is done. See [Running
evaluations](running.md#progress).

## `srbf new`

Scaffold an adapter for a method: `srbf new <name>`, where the name is a lowercase identifier.

| flag | meaning |
|---|---|
| `--dir` | where the adapter directory goes; by default `$SRBF_ROOT/adapters`, else `./adapters` |
| `--python` | the interpreter of the method's environment, written into the config; by default `{{ROOT}}/envs/<name>/bin/python` |
| `--repo` | write into the layout of an srbf checkout, for a pull request |
| `--force` | overwrite files that exist |

It writes `worker.py`, `config.yaml`, `requirements.txt` and `test_worker.py`, and prints the next
steps. With `--repo`, run inside an srbf checkout, the four files go to
`src/srbf/worker/models/<name>_worker.py`, `configs/evaluation/<name>_srbf.yaml`,
`envs/<name>/requirements.txt` and `tests/test_workers/test_<name>_worker.py`.
See [Adding your method](adapters.md).

## `srbf merge`

Put the shard files of one run back together: `srbf merge -o <output> <shards...>`.

| flag | meaning |
|---|---|
| `-o`, `--output` | the unsharded result file to write (required) |
| `--allow-partial` | merge although shards are missing or were not finished; without it they are refused, named with their rows and problems. The merged file records which and is marked partial, and `srbf run` does not continue it ([Running](running.md#sharding-a-run-across-gpus)) |
| `--allow-infra` | merge shards that hold problems srbf itself failed (`error_class: infra`); without it they are refused and named, since such a shard is to be run again ([Results](results.md#problems-srbf-itself-failed)) |
| `--allow-differing KEY` | an identity entry the shards may differ in, such as `run.sha256` for shards run again under changed settings (repeat for more); every other entry must still agree, each differing entry is printed with its values, and every shard's identity is recorded in the merged file (`shard_identities`) |

## `srbf analyze`

Derive the metrics and render the standard report, `results.md` and `figures/`, from the result
files of one or several configs.

| flag | meaning |
|---|---|
| `-c`, `--config` | a config; every experiment and rung whose result file exists becomes a run. Repeat the flag to compare methods |
| `--model` | the method's name for the `-c` in the same position; by default derived from the adapter block |
| `-o`, `--out-dir` | the output directory (required) |
| `--engine` | the SimpliPy engine the expressions are judged with; by default `acj-4-llm_0.16` |
| `--title` | the title of the report |
| `--allow-infra` | read result files that hold problems srbf itself failed (`error_class: infra`) and count those as misses; without it such files are refused and named ([Results](results.md#problems-srbf-itself-failed)) |
| `--allow-differing KEY` | for a run read from shards that were not merged: an identity entry they may differ in, as in `srbf merge` |
| `--weighting-sensitivity` | append the separate weighting analysis: the averages with a split benchmark's parts counted on their own, without types, and within each type with every benchmark equal and every problem equal, and the pairs whose order or significance changes ([How results are averaged](averaging.md#weighting-sensitivity-separate-analysis)) |
| `--partial-types` | average runs that hold fewer than the four problem types over the types they hold; without it such runs are refused, since their averages would read as four-type averages. The report names the types it covers ([How results are averaged](averaging.md#why-problem-types)) |

Instead of `-c`, a manifest file can list the runs by hand:

```yaml
runs:
  - {model: mymethod, benchmark: nguyen, scaling: 32, path: results/mymethod/nguyen.pkl}
  - {model: mymethod, benchmark: nguyen, catalog: nguyen-points, scaling: 32, path: results/mymethod/nguyen-points.pkl}
```

`benchmark` is the problem set the run is averaged in; `catalog`, by default the benchmark itself, names the catalog
of a benchmark stored in several. With `-c`, each catalog's benchmark is read from its metadata.

Figures need the `analysis` extra. See [Results](results.md#the-standard-report).

## `srbf table`

Judge the result files of whole evaluations into one CSV: a row per problem and rung, with every
metric of [Metrics](metrics.md) as a column. This is the table the results explorer is built from.
Each row also names the benchmark of its catalog, the subset of its problem and its problem type, read from the
catalog before judging (the `benchmark` field of its metadata, the `subset` and `problem_type` fields of each problem;
a problem without a subset is in the subset named after its catalog;
[How results are averaged](averaging.md#benchmarks-problem-types-subsets-and-problems)). The catalog is the one the
runs read: every result file records its sha256 (in its frozen draws' identity, or with the catalog file among its
inputs), and srbf table reads the file with that sha256 at the path the run recorded, under a `--catalog-dir`, or
named with `--catalog`. It never reads a catalog by its name alone: a catalog of the same name elsewhere, such as the
published one on the Hugging Face Hub, may hold other problems. A catalog whose runs recorded none, or two different
ones, or whose file cannot be found, a catalog that cannot be read, and a problem without a type stop the command
before anything is judged, since a published table must not guess its structure; with `--lenient-metadata` the table
is written with those cells empty, which the results site's export refuses unless it is given the same switch. The
command prints the fingerprint of the table judge first (it is not the candidate judge's fingerprint that the
[candidate stores](adapters.md#candidates) record).

```bash
srbf table --tree mymethod:1:results/evaluation/scaling/mymethod \
           --tree mymethod:2:results_draw2/evaluation/scaling/mymethod \
           -o table.csv --cache .table_cache
```

| flag | meaning |
|---|---|
| `--tree` | `METHOD:DRAW:PATH`, the result files of one method and draw: `PATH/<catalog>/<budget>_<rung>.pkl`, shards included. `<budget>` is `choices`, `niter`, `evals`, `samples`, `restarts`, `generations`, `epochs`, `beam_width` or `candidates_per_bag`, after what the method's budget counts. Repeat the flag for more (required) |
| `-o`, `--out` | the CSV to write (required) |
| `--engine` | the SimpliPy engine the predictions are judged with; by default `acj-4-llm_0.16` |
| `--workers` | processes that judge files in parallel; by default 4 |
| `--cache` | a directory that keeps the rows of every judged file; a file is judged again only when it or the judge changed (the judge is the installed srbf source, the simplipy, sympy and numpy versions and the engine) or the environment did |
| `--index-variables` | `METHOD=FIRST`: the method's result files spell the variables `x_<i>` by column index, counted from `FIRST` (E2E counts from 0, NeSymReS from 1). srbf renames them when it records a prediction, so only files written by older versions need it |
| `--max-rung` | leave out the rungs above this one |
| `--allow-infra` | judge result files that hold problems srbf itself failed (`error_class: infra`) and count those as misses; without it such files are refused and named, before anything is judged ([Results](results.md#problems-srbf-itself-failed)) |
| `--allow-mixed` | judge the files of one catalog although they read different draws or ran under different protocol ids; without it they are refused and named, before anything is judged ([Results](results.md#one-table-for-every-problem)) |
| `--allow-mixed-judges` | write the table although [candidates](adapters.md#candidates) stored beside its files were judged by another judge than this command's: other judging code or libraries of srbf, another SimpliPy, engine or rule set. Without it they are refused and named with what differs, before anything is judged; [`srbf rejudge`](#srbf-rejudge) judges them here. Candidates stored by an earlier version of srbf's judging code are another judge's, so a tree of older results is refused until it is judged again. An engine is compared by the checksum of its rules, so its name and its path are one engine |
| `--one-environment` | refuse also candidates that this judge judged with another math library, Python or processor kernels, or that record no environment. Without it the command warns of them. The numeric metrics of a prediction rest on the values its run stored, on whichever computer that was ([Candidates](adapters.md#candidates)). Not together with `--allow-mixed-judges` |
| `--allow-missing` | write a table in which problems are missing to `-o` all the same; without it such a table goes to `<out>.incomplete`. The exit code is 1 either way ([Results](results.md#one-table-for-every-problem)) |
| `--stall-timeout` | seconds a part of a file (64 problems) may take (default: 1800). The problems of a part still running are then judged one by one, and one that does not finish alone either is left out |
| `--progress` | a file that records every result file as it starts and finishes, so a stall names the files in flight |
| `--catalog` | `NAME=PATH`: the catalog file of the result directories named `NAME`; it must have the sha256 their runs recorded. Repeat the flag for more |
| `--catalog-dir` | a directory to look for a catalog in when the path its runs recorded is gone, as `<catalog>.npz` (or `.yaml`, `.yml`, `.json`), by sha256. Repeat the flag for more |
| `--lenient-metadata` | write a catalog whose runs did not record it, whose benchmark and subsets cannot be read, or a problem without a type, with those cells empty instead of stopping (for local use) |

`OUT.judge.json` beside the table names the table judge and the environment it judged in.

The table is made of the result files that are there when the command starts. A file that cannot be read, such as one that is
still being written, is reported and left out, and so is one that changes or disappears after its checks. See [Results](results.md#one-table-for-every-problem) for the columns.

## `srbf rejudge`

Judge the [candidates](adapters.md#candidates) a run stored again, with the candidate judge of the
installed srbf, for example after the price changed:

```bash
srbf rejudge results/evaluation/scaling/mymethod/fastsrb/niter_*.pkl
```

| flag | meaning |
|---|---|
| `--engine` | the SimpliPy engine to judge with; by default the engine the store names |
| `--workers` | how many processes share the problems of a file (default 1) |

Each result file judges the candidates of its own problems, from the strings in the store and the
points the result file keeps; a shard's file judges its shard. The store's logs are rewritten in
place, and every record then carries the fingerprint of this judge and the
[environment](adapters.md#candidates) it judged in. The exit code is 1 when a file
has no stored candidates or could not be judged; the other files are judged all the same.

It also judges what a run with `runner.judge_candidates: false` has left unjudged
([Judging after the run](adapters.md#judging-after-the-run)). The method's environment must be there: the command starts the
worker that the result file names, which predicts with the stored formulas. It prints how many answers have the values the
run scored them by, of those it has judged itself. A call that is stopped keeps what it has judged in files beside the
store's logs (`.judging`), and the same command goes on from there. So does a call that ends because one of its processes
was killed, which happens when the memory runs out: `--workers` then needs a smaller number. On a file system without file
locks a call begins from the start.

**The run has to be over**, and two calls can't judge the same problems at once: the store has one writer at a time. While a
run or another call works on one of the logs of a result file, the command judges nothing of that file and says so, and a run
doesn't start while a call judges its candidates. Two shards of a run can be judged side by side. A log with a damaged record
in front of others is left as it is. If a problem's row counts candidates that the store does not hold, because the store was
not copied whole or its last record is damaged, the command says how many there are, and the exit code is 1.

**Where nothing is locked, let nothing else work on the candidates.** Some file systems can't lock files, which the command
says, and a run that an earlier version of srbf has started locks nothing. A log that has changed meanwhile is noticed and
stays as it is, but candidates stored at the moment in which the command replaces the log are lost. On such a file system a
call that is stopped begins from the start.

## `srbf decontamination`

Verify that the holdout of a training catalog covers the benchmark expressions.

| flag | meaning |
|---|---|
| `-t`, `--training-catalog` | the training catalog, a generative `symbolic-data` config (required) |
| `-b`, `--benchmarks` | the catalogs to verify; by default the training catalog's `holdout_pools` |
| `-o`, `--output-file` | write the coverage report as JSON |
| `-v`, `--verbose` | print the coverage of each catalog as it is computed |

For every benchmark problem the command asks the question the training sampler asks before it
rejects a draw: is this expression, in every way the catalog writes it, held out? A problem counts
as held out only when every rendering is. One that cannot be probed is reported as `UNVERIFIED` and
counts against the coverage. The exit code is 0 only when every problem is verified as held out; a
miss and an unverified problem both give 1. See [Fairness](fairness.md#verifying-decontamination).
