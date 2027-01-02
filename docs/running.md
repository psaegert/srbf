# Running evaluations

An evaluation is described by one YAML config and run with `srbf run -c <config>`. This page covers
the config, ladders, experiments and suites, and how a long evaluation is checked, resumed and
split across GPUs. Every flag is listed in the [command reference](cli.md).

## The root directory

srbf keeps models, results, adapters and environments under one directory, named by the
`SRBF_ROOT` environment variable. In a config the token `{{ROOT}}` stands for it, so one
config runs on any machine:

```bash
export SRBF_ROOT=/path/to/bench
```

`{{ROOT}}` is replaced wherever a config names a file or a directory: in the config path itself,
in `runner.output`, in `data_source.catalog` and `holdouts`, in the path fields of the
`model_adapter` block (`model_path`, `worker`, `python`, `worker_log`, `simplipy_engine`, and the
like) and in every string of a worker's `options` and `env`. Without the variable the token stands
for the current directory, so set it whenever a run may start elsewhere.

## The config

```yaml
run:
  data_source:
    catalog: fastsrb                 # which expressions
    sampling:
      n_support: 512                 # points the method fits on
      n_validation: 512              # held-out points
      noise: 0.0
      problems_per_expression: 1
  model_adapter:
    type: subprocess                 # which method, and how it is set up
    config_provenance: upstream_default
    worker: "{{ROOT}}/adapters/mymethod/worker.py"
    python: "{{ROOT}}/envs/mymethod/bin/python"
    simplipy_engine: acj-4-llm_0.15
  runner:
    output: "{{ROOT}}/results/evaluation/mymethod/fastsrb.pkl"
    save_every: 20
    resume: true
```

`data_source` is described in [Benchmarks](benchmarks.md#the-data_source-block) and
`model_adapter` in [Models](models.md) and [Adding your method](adapters.md). The `runner` block:

| key | default | meaning |
|---|---|---|
| `output` | none | the result file. Without it the results stay in memory |
| `save_every` | none | write the file every N problems; needs `output`. A final save always happens when the run completes |
| `resume` | `true` | continue an existing result file instead of starting over |
| `limit` | `null` | the number of problems to evaluate |
| `candidates` | `true` | where every problem's [candidates](adapters.md#candidates) are judged and stored: next to `output` (`true`), in a directory you name, or nowhere (`false`). A store that cannot be opened, or an adapter without an engine to judge with, stops the run before the method fits anything |
| `judge_candidates` | `true` | `false` stores the candidates without judging them, and `srbf rejudge` does it later on another computer ([Judging after the run](adapters.md#judging-after-the-run)). The answers are scored in the run either way |
| `warmup` | `false` | send srbf's warm-up problem through the method before the first timed problem, and again after every worker restart ([Setup before the clock](fairness.md#setup-before-the-clock)). The timing runs turn it on |
| `check_failures` | `false` | tell a broken machine from a method that fails its problems ([When a run stops itself](#when-a-run-stops-itself)). The shipped configs turn it on |

The number of problems of a run is the first of these that is set: `--limit` on the command line,
`runner.limit`, `data_source.target_size`, the size of the catalog. Saves are atomic: a run that is
killed leaves the last saved file intact and loses the problems since then, so set `save_every` on
anything long.

## Ladders and sweeps

A `!sweep` tag marks a value that varies across runs, so one config expands into many:

```yaml
run:
  data_source:
    catalog: fastsrb
    sampling: {n_support: 512, n_validation: 512}
  model_adapter:
    type: pysr
    config_provenance: upstream_default
    simplipy_engine: acj-4-llm_0.15
    niterations: !sweep {name: ladder, values: [1, 4, 16, 64]}
  runner:
    output: !sweep
      name: ladder
      values:
        - "{{ROOT}}/results/pysr/fastsrb/iterations_0001.pkl"
        - "{{ROOT}}/results/pysr/fastsrb/iterations_0004.pkl"
        - "{{ROOT}}/results/pysr/fastsrb/iterations_0016.pkl"
        - "{{ROOT}}/results/pysr/fastsrb/iterations_0064.pkl"
```

- `!sweep {name: <axis>, values: [...]}` is a **named axis**. Sweeps that share a name advance
  together, element by element, and must have the same length. Here the budget and the output path
  move together: four rungs, four runs, four files.
- `!sweep [v1, v2, ...]` is an **anonymous axis**, a dimension of its own.

Different axes are combined as a grid. `runner.output` has to be swept along with the budget,
otherwise every rung writes to the same file. A named axis is labelled by its budget, here the
iteration counts, whatever order the config lists its sweeps in: a rung that sweeps `draws` next to its
`worker_log` path is `ladder=64`, not the path. The budget keys are listed in `srbf.rungs.BUDGET_KEYS`
(`draws`, `niterations`, `n_restarts`, `generations`, ...); an axis without a budget is labelled by
its one swept parameter, such as a noise level, and else by its `output` file. That label selects a rung:

```bash
srbf run -c pysr_fastsrb.yaml --sweep-filter ladder=16
```

A filter that matches no rung is an error, which names the filter and the rungs the config has:
`srbf run`, `srbf status` and `srbf check` exit non-zero rather than run nothing. Without
`--sweep-filter`, or with an empty one, every rung is selected. The label is also stored in the result file. A `!sweep` can stand for any value in the config, such
as a noise level or a support size ([Benchmarks](benchmarks.md#sweeping-data-conditions)).

## Experiments

A config may hold several named runs under `experiments:` instead of one `run:` block, typically
one per catalog. Each entry has the three blocks of a run and may carry its own sweeps.

```bash
srbf run -c config.yaml                          # every experiment, every rung
srbf run -c config.yaml --experiment feynman     # one experiment
```

Experiments do not inherit from each other or from a top-level `run:` block. To share settings,
use YAML anchors; any top-level key srbf does not know is ignored and can hold them.

## Whole suites

`suite:` writes the experiments for you. It names a suite or lists catalogs and gives one `run:`
template; srbf makes one experiment per catalog, fills in `data_source.catalog` and replaces
`{catalog}` in every string of the template:

```yaml
suite: srbf                        # all 29 catalogs; or a list: [fastsrb, feynman]
run:
  data_source:
    sampling: {n_support: 512, n_validation: 512, noise: 0.0}
  model_adapter:
    type: subprocess
    config_provenance: upstream_default
    worker: "{{ROOT}}/adapters/mymethod/worker.py"
    python: "{{ROOT}}/envs/mymethod/bin/python"
    simplipy_engine: acj-4-llm_0.15
  runner:
    output: "{{ROOT}}/results/evaluation/mymethod/{catalog}.pkl"
    save_every: 20
```

`--experiment feynman` then runs one catalog, and a `!sweep` in the template applies to every
catalog. A config carries either `suite:` or `experiments:`, not both. This is the config that
`srbf new` writes.

## A release's configs

The board of a release runs from `configs/evaluation/release-<tag>/`: one config per method, one experiment per
catalog of every render of the release, each reading the frozen draws of its render (`data_source.draws`, pinned by the
SHA-256 of the manifest the release records). `scripts/make_scaling_configs.py` writes them from each method's scaling
config, so the ladder and the options are the same in both. A method has one config for every placement: a
multi-threaded method runs with `threads: all`, the CPUs its fit may run on (its affinity mask), and every row records
the count, so a timing machine gives a fit all its cores and a cluster job that packs several fits on a node gives each
the CPUs of its lane (`--cpus-per-task`, `taskset`). Every path in them is under `{{ROOT}}`:

```text
{{ROOT}}/data/catalogs/<source>              each catalog's source file, as the release's manifests name it
{{ROOT}}/data/draws/2026-12                  the release's draws, one folder per render
{{ROOT}}/data/draws/2026-12-data
{{ROOT}}/envs/<env>, {{ROOT}}/models/<repo>  the methods' environments and checkpoints
{{ROOT}}/results/evaluation/release-2026-12/<method>/<catalog>/   the results, with the workers' logs beside them
```

[Download a release's data](benchmarks.md#download-a-releases-data) has the commands that fill `data/`;
[Models](models.md) has those for the environments and checkpoints. A cluster job and a timing machine run the same
file and differ only in what their root holds:

```bash
python scripts/make_scaling_configs.py --draws "$SRBF_ROOT/data/draws"   # refuses manifests the release does not pin
srbf run -c configs/evaluation/release-2026-12/pysr.yaml --experiment feynman --sweep-filter ladder=64
```

The configs of the Flash-ANSR models say `judge_candidates: false`, so that no graphics card waits while srbf judges
thousands of candidates. Their results need one more command before a table or a front can be made of them, on any
computer whose root holds the model's environment ([Judging after the run](adapters.md#judging-after-the-run)):

```bash
srbf rejudge "$SRBF_ROOT"/results/evaluation/release-2026-12/flash-ansr-v7.0/*/*.pkl --workers 16
```

**Comparing with the published values.** `srbf analyze` averages the way the
[results explorer](https://psaegert.github.io/srbf/) does:

```bash
srbf analyze -c configs/evaluation/release-2026-12/pysr.yaml -o report
```

`report/results.md` has each method at its largest budget; `srbf.analysis.scaling_table` gives every budget
([Results](results.md#from-python)). The explorer's Table view exports the published values as TSV or CSV. Compare the
same release (`release=` in the explorer's address), the same budget and the same problem sets: a selection of problem
sets in the explorer changes its averages. Most methods draw random numbers without a seed
([Repeatability](models.md#repeatability)), so expect values within each other's intervals, not equal ones. Times
compare only on the same machine ([Fairness](fairness.md#how-time-is-measured)).

`tests/test_release_configs.py` fails when a config is not what the script writes from the scaling configs, reads a
render the release does not pin, or names a path outside `{{ROOT}}`. A new render of the release is a change of its pins
in `srbf.releases` and a rerun of the script.

### The board's ladders

Each method's ladder multiplies its budget by 8 from one rung to the next and ends at the first rung whose median fit
time on the reference machine passes 100 s, over the problems the method answered, weighted as
[Fairness](fairness.md#how-time-is-measured) describes. A rung's place on the results site's time axis
(`scripts/site_timing.py`) is another number, the geometric mean of the same times, so a ladder can end a little before
or after 100 s on that axis. Where a step of 8 would land short of 100 s and a step of 16 reaches it, the last step is
16: one larger step instead of an 8 followed by a 2 or a 4. The top rung costs the most and the end of a recovery curve
is flat, so the time axis, which interpolates between rungs in log time, loses little.
Each step is decided on the time at the budget it would add: measured on the reference machine, or, where it has not
run that budget, extrapolated in proportion to the budget from the nearest budget below it that it has run.

| Method | Budget | Ladder |
|---|---|---|
| Bingo | evaluations | 16,384, 131,072, 2,097,152 |
| DSR | expressions | 1,000, 8,000, 64,000 |
| uDSR\* | expressions | 13,000, 104,000, 832,000 |
| E2E | candidates per bag | 1, 8, 64, 512 |
| GP-GOMEA | evaluations | 16,384, 131,072, 2,097,152 |
| NeSymReS | beam width | 1, 8, 64 |
| Operon | evaluations | 1,024, 8,192, 65,536, 524,288, 4,194,304, 33,554,432, 268,435,456 |
| PySR | iterations | 1, 8, 64, 512, 4,096 |
| QLattice | epochs | 1, 8, 64, 512 |
| RILS-ROLS | fitness evaluations | 64, 512, 4,096, 32,768, 262,144, 4,194,304 |
| TiSR | generations | 1, 8, 64, 512, 4,096 |
| Flash-ANSR T8-3M, T8-20M, T8-120M | draws | 1, 8, 64, 512, 4,096, 32,768 |
| T8's training prior | draws | 1, 8, 64, 512, 4,096 |
| Flash-ANSR v23 | choices | 1, 8, 64, 512, 4,096, 32,768 |
| Flash-ANSR v7 | beam width | 1, 8, 64, 512, 4,096 |
| Oracle | refiner restarts | 1, 8, 64, 512 |

Two ladders end below 100 s. E2E takes at most 100,000 for its candidates per bag times the longest formula it may write,
in tokens. Its config therefore allows 200 tokens, E2E's default, up to 64 candidates and 195 at 512. A larger budget
would only shorten the formulas (97 tokens at 1,024 candidates, 3 at 32,768) and buy no more computation. The oracle is
no method's answer but the ceiling of the fitting stage, and its recovery levels off near 64 restarts.
`tests/test_release_configs.py` fails when a board ladder takes another step.

The median is taken over formula problems, which is what the reference machine has timed. RILS-ROLS's last rung has a
median of 103 s and GP-GOMEA's one of 105 s, so with the release's measured data, which may take another time, either can
lie a little below 100 s. Three last rungs rest on something else:

- **uDSR\*** stops early once an expression fits the data almost exactly, which it does on most formula problems, and at
  832,000 expressions its median over them is below 100 s. The rung holds for the release's mix of formula problems and
  measured data, by calculation: none of ten fits on measured data stopped early, at 52,000 expressions.
- **T8's training prior** is timed up to 2,048 draws; 4,096 is extrapolated.
- **Bingo**'s last two rungs are placed by its times on a cluster core, which the reference machine has not measured yet.

## Checking a config first

```bash
srbf check -c config.yaml                                   # the first experiment, its first rung, two problems
srbf check -c config.yaml --experiment feynman -n 5         # one experiment, five problems
srbf check -c config.yaml --all --sweep-filter ladder=128   # every experiment at one rung
```

`srbf check` walks the path a run takes, step by step: the config, the sweep rung, the provenance
label, the output directory, the worker file, its interpreter and options, the judge's engine, the
catalog, the adapter's start, and then real fits with their metrics and the method's
[candidates](adapters.md#candidates), judged as a run judges them; a candidate the judge cannot read
fails the check. Each step prints `ok` or
`FAIL` with the fix beside it, and the walk ends at a step that the later ones depend on. It writes
no result file, and its exit code is non-zero when a step failed, so the error a run would hit
after hours shows up within a minute. The [Quickstart](quickstart.md) shows its output.

## Resuming

With `resume: true`, `srbf run` loads the existing result file, counts its rows and evaluates only the problems
after them. A finished run is recognized before the method is loaded, so for the parts of a suite that are done,
running it again loads no model. `--no-resume` ignores the existing file and overwrites it.

A config's result files are all read when `srbf run` starts, and each is looked at once more when its run begins. A file
that another job has finished by then is done, and one it has continued is continued from there. Two jobs should not
write to one output at the same time ([shards](#sharding-a-run-across-gpus) have a file each). If it happens, the run that finds at a save
that the other has written the file stops, leaves the file as it is and does not save its own rows.

Resuming is positional: it relies on the catalog yielding the expressions in the same order, which holds
for the default `method: iterate`.

A run that continues a result file must be the run that wrote it: the same identity as `srbf merge`
asks of shards (srbf's version and commit with its uncommitted diff, the libraries, the worker and its
weights, the run's settings and its values on the sweeps, the content of a local catalog, the draws, the
experiment and the protocol). Once the method is set up, before its
first problem, a run that differs stops and names each entry with both values. To continue anyway,
for example under a commit that fixes the harness, pass `--allow-differing KEY` for each such entry.
The file then keeps every earlier run's identity in `__meta__['runs']`, oldest first, each with the
number of rows the file held when that run ended, so the rows each run wrote can be told apart.

What counts is what the run asks for, not the config file: the same run under another path, with a comment
more or with further rungs and experiments beside it is still the same run. Where the results are kept, how
often they are saved and the number of problems (`limit`) are not compared either. Where a setting differs, the
message names it with both values, for example `model_adapter.options.k: 1 -> 2`.

A finished result file is compared in the same way before `srbf run` says that the run is already completed. With
that line `srbf run` tells you that these settings, this code and this method gave these rows, and a file that was
written with other settings would make it wrong. All finished files that the command selects are
compared first, so a difference shows before anything is fitted, and `srbf run` names every file that differs. No
worker is started for it: srbf hashes the worker's script and the checkpoint's weights, reads the engine from the
checkpoint's `model.yaml`, and asks the worker's interpreter which packages it has. What is not on this machine,
such as the weights of a run that was made elsewhere, cannot be compared, and the run names it. After a config was
extended, for example by one more rung, its finished runs are done, and only the new ones are fitted.

A result file written before srbf recorded the run's settings can only be compared by the hash of its config file.
Continuing it, or finding it finished, therefore needs `--allow-differing run.sha256`.

Two runs of one config must not share a result file. Where the runs that a command selects do, for example because
`output` has no `!sweep` beside a swept setting, `srbf run` and `srbf status` name them and stop.

Reading results asks for none of this. `srbf status`, `srbf analyze` and `srbf table` read the files of any earlier
run or srbf as they are.

A problem whose fit failed is a result like any other: it is stored with its error, counts as a miss, and the same
command later does not fit it again. Within a run, only a fit that hangs is tried once more
([Time limits](adapters.md#the-config-keys)).

To evaluate a run afresh, for example after fixing a bug in your worker, pass `--no-resume`, or delete
its result file together with the directory `<name>.candidates/` beside it, which holds the candidates of its
problems ([Candidates](adapters.md#candidates)). With `--no-resume` the directory stays, and each problem's new
candidates take the place of the old ones as the run reaches it; problems that the new run does not reach, such as
those beyond a smaller `limit`, keep the old ones. Only a problem that srbf itself failed is no result: a run that
holds one is to be run again ([Progress](#progress)).

## When a run stops itself

A problem gets a row only when the method has worked on it. Where that is impossible the run stops with an error,
saves the rows it has, and leaves the other problems open; the same command later continues with them. There are three
cases:

- **The worker cannot be started again**, or it has crashed or timed out more than `max_restarts` times in a row
  ([Crashes in a row](adapters.md#the-config-keys)).
- **Someone outside asked the method's process to stop** (SIGTERM, SIGINT or SIGHUP: a person, a scheduler, a closing
  session) while srbf goes on. The problem it worked on stays open too. srbf itself ends processes with signal 9, and a
  process that dies by another signal is recorded as before ([Killed from outside](results.md#killed-from-outside)).
- **The method answers no problem at all**, which `runner.check_failures` finds out.

A lost GPU or a broken environment looks like a method that fails every problem. With
`runner.check_failures: true`, srbf asks which of the two it is. After three problems in a row without
an answer it sends the method its warm-up problem, an easy law of two inputs
([Setup before the clock](fairness.md#setup-before-the-clock)). A method that tries one random formula per
problem can miss it by chance, so srbf sends it until it is answered: at most 32 times, and no further
try starts after ten minutes.

- The method answers it: the failures are the method's own, and the run goes on. While the failures
  go on srbf asks again, after 6, 12, 24 and 48 in a row and then every 48.
- The method answers none of the tries: the machine or the environment is at fault. The run stops with an
  error, and the rows since the last confirmed one are not kept. They are no failures of the method.
  Run the same command where the method works, and it continues from there.

A run whose last problems have no answer is checked once more at its end. An answered problem confirms
every row before it. A save in the middle of a run leaves out the rows that nothing confirms yet, so a
run that is killed runs those problems again. The log names each of them with its error as it is held
back, and every check with its number of tries. An answer is any expression srbf can read and score,
not the true law. One for which the method's
[own prediction](adapters.md#the-methods-own-prediction) fails counts as none here, because that
prediction may not work on this machine. Each try costs one fit at the run's budget. A method that
cannot answer the warm-up problem at all needs `check_failures: false`.

No row goes missing silently. The error of a stopped run names the number of rows it dropped and the row it
continues after. The result file records every check in `__meta__['setup']['checks']`, with its tries and the rows it
dropped, and in `rows_held_back` how many rows at the end of a save were left out.

## Progress

`srbf status` reads the result files of a config and reports how far every run is. It loads no
model and no worker:

```console
$ srbf status -c config.yaml
done                 12 / 12      experiment=nguyen, ladder=1
                 12 rows: 11 answered, 1 without an answer (method 1)
                       1 x method: worker returned no expression
to be run again      12 / 12      experiment=nguyen, ladder=4
                 12 rows: 6 answered, 6 without an answer (infra 2, method 4)
                   3 killed by the system for memory, under a memory limit of 16.0 GiB
                       2 x infra: ValueError: candidate_extras['size'] has 3 values for 4 candidates
                       3 x method: WorkerCrashed: worker exited (returncode -9)
                       1 x method: worker returned no expression
started               1 / 2       experiment=koza, ladder=1
not started           0 / 2       experiment=koza, ladder=4
Problems without an answer, or without values for it, by budget: count / problems posed so far, share (↓ lower is better)
run (info only)  ladder=1 ↓   ladder=4 ↓
nguyen           1/12 8.3 %  6/12 50.0 %
1 more with an answer and its values for every problem posed so far
1 run(s) to be run again: they hold problems that srbf itself failed (error_class infra). Fix the cause, move each file
and its directory <name>.candidates/ aside, and give the command that wrote it again: it then starts from the first
problem.
1 of 4 run(s) done
```

Under a run that holds problems without an answer, or without values for it, stands its report: how many, by class, and each distinct error text
with its count ([Results](results.md#the-report-of-a-result-file)). `srbf run` prints the same report as each run ends.
The table at the end puts the budgets of a ladder side by side, so that a share that jumps from one budget to the next
can be seen; srbf shows the numbers and does not judge them. A budget without rows reads `no rows`, and with two or more
experiments that hold rows at every budget, a line `all` adds those up.

A run is `done` when it has a row for every problem and none that srbf itself failed (`error_class: infra`). A run that
holds such a row is `to be run again`, whatever else it holds
([Results](results.md#problems-srbf-itself-failed)); `srbf run` exits non-zero for it too, and adds nothing to the file,
finished or not, until it is moved aside.

A file that was merged from shards of which some were missing or not finished is a `partial merge`, never `done`
([Sharding](#sharding-a-run-across-gpus)).

It takes the selectors of `srbf run` (`--experiment`, `--sweep-filter`, `--shard`), and its exit
code is 0 only when every selected run is done, so a script can wait on it; a filter that selects
no run is an error, not "0 of 0 run(s) done". `srbf analyze` reads
whatever is on disk: a run that is only started enters the report with the problems it has, so
check the status before you read a report as final.

## Sharding a run across GPUs

One run can be too long for one GPU: `erbench-syneq` has thousands of problems. `--shard K/N` makes a run
evaluate every N-th problem starting at the K-th, write its own file
`<output>.shard-K-of-N.<ext>`, and resume on its own. The run's `worker_log` and `hang_log` carry the shard in
their names likewise, so that no two shards write into one file. Submit the N shards as N jobs and put them
back together:

```bash
srbf run -c config.yaml --experiment erbench-syneq --sweep-filter ladder=1024 --shard 0/8
# ... shards 1/8 to 7/8, each on its own GPU
srbf merge -o results/erbench-syneq/draws_001024.pkl results/erbench-syneq/draws_001024.shard-*-of-8.pkl
```

`srbf merge` refuses shards that do not belong together: it checks that they share one shard
count, that no index repeats, that the shards holding rows are one run (the same srbf version and
commit, versions of SimpliPy, symbolic-data and flash-ansr in srbf and in the method's worker,
the worker's engine, weights and source file, the run's settings, local catalog, frozen draws, experiment and protocol)
and that no problem appears twice. Shards that
were run again under changed settings merge with `--allow-differing run.sha256`: every other entry
must still agree, and the merged file records each shard's identity. A
result file holds a column once a row carries it (`error_detail` appears once a fit fails with a
message), so a column can be missing from a shard: the merge stores None in it for that shard's
rows, as an unsharded run does. It orders the rows by their position in the catalog and writes the
file an unsharded run would have written.

A shard that is missing, or that was not finished, is an error that names the shard, its rows and its problems. A
shard's file is there from its first save on, so a shard that was stopped by a time limit has one too; srbf finds
it by the number of problems the shard recorded and by what the other shards show. `--allow-partial` merges what is
there and marks the merged file as partial. No run continues such a file, since its rows are not the first problems
of the run: `srbf status` calls it a `partial merge`, and `srbf run` stops and says so.

`--shard` applies to every run that the command selects, and a catalog with fewer expressions than shards leaves
some shards empty.

## On a cluster

A whole-suite ladder is many independent runs, which is what a job array wants. A config like the
following gives one run per catalog and rung; `{catalog}` is filled in inside the sweep values too:

```yaml
suite: srbf
run:
  data_source:
    sampling: {n_support: 512, n_validation: 512, noise: 0.0}
  model_adapter:
    type: subprocess
    config_provenance: upstream_default
    worker: "{{ROOT}}/adapters/mymethod/worker.py"
    python: "{{ROOT}}/envs/mymethod/bin/python"
    simplipy_engine: acj-4-llm_0.15
    options:
      budget: !sweep {name: ladder, values: [1, 4, 16]}
  runner:
    output: !sweep
      name: ladder
      values:
        - "{{ROOT}}/results/evaluation/mymethod/{catalog}/budget_0001.pkl"
        - "{{ROOT}}/results/evaluation/mymethod/{catalog}/budget_0004.pkl"
        - "{{ROOT}}/results/evaluation/mymethod/{catalog}/budget_0016.pkl"
    save_every: 20
```

One array task then takes one catalog at one rung, here with Slurm:

```bash
#!/bin/bash
#SBATCH --array=0-28
#SBATCH --gres=gpu:1
CATALOGS=(fastsrb feynman feynman-bonus nguyen)   # ... the catalogs of your suite
export SRBF_ROOT=/path/to/bench
srbf run -c config.yaml --experiment "${CATALOGS[$SLURM_ARRAY_TASK_ID]}" --sweep-filter ladder=16 -v
```

The worker inherits the environment of the job, so `CUDA_VISIBLE_DEVICES` and the modules the job
loaded reach your method. A task that hits its time limit loses nothing but the problems since the
last save: submit it again and it resumes. For a long catalog, add `--shard K/N` to N tasks and
merge them afterwards, and let `srbf status -c config.yaml` tell you when everything is in.

## From Python

```python
from srbf import Benchmark

for benchmark in Benchmark.runs_from_config(
    "configs/evaluation/scaling/flash-ansr-v25.0-T8-3M_srbf.yaml",
    experiment="nguyen",
    sweep_filter={"ladder": 64},
):
    snapshot = benchmark.run()      # a dict of columns, one entry per problem
```

A run started from Python resumes, saves and records what ran exactly like `srbf run`.
`Benchmark.runs_from_config` expands experiments, suites and sweeps into one `Benchmark` per run
and takes the command line's options as keyword arguments: `limit_override`, `output_override`,
`save_every_override`, `resume`, `experiment`, `sweep_filter`, `shard` and `allow_differing`. Each benchmark carries
its `label`, for example `{"experiment": "nguyen", "ladder": 64}`. `Benchmark.from_config` builds a
single run from a config without sweeps.
