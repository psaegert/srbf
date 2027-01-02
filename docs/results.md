# Results

A run stores what the method predicted; everything else is derived from that afterwards. This page
covers the result file, the metric step, summaries with intervals, and the standard report. The
published results of the methods entered so far are on the
[results explorer](https://psaegert.github.io/srbf/); its Table view exports every number as TSV or
CSV, for a comparison with your own.

```text
srbf run        ->  result file      the data and the prediction, one row per problem
derive_metrics  ->  + metric columns FVU, recovery, lengths, ...
bootstrap_report, srbf analyze  ->  summaries with 95 % intervals, tables, figures
srbf table      ->  one CSV          a row per problem and rung, every metric
```

## The result file

`runner.output` is a pickled dict of columns: every key maps to a list with one entry per problem,
and the key `__meta__` holds the provenance.

```python
import pandas as pd

snapshot = pd.read_pickle("results/evaluation/scaling/flash-ansr-v25.0-T8-3M/nguyen/choices_000064.pkl")
meta = snapshot["__meta__"]                     # what ran; leave it in, comparisons check it
frame = pd.DataFrame({key: snapshot[key] for key in ("benchmark_eq_id", "predicted_expression", "fit_time")})
```

| columns | meaning |
|---|---|
| `benchmark_eq_id`, `eval_row_index` | the ground truth's id in its catalog and the problem's position in the run |
| `catalog` | only in a run on a timing order, whose problems lie in many catalogs: the one this problem is in |
| `subset` | the subset of its benchmark the problem belongs to, as its catalog names it (empty where it names none: the catalog's own name then stands for it) |
| `skeleton`, `expression`, `ground_truth_prefix`, `ground_truth_infix` | the ground truth: its skeleton with constants masked, and the expression with its constants, in prefix and infix notation |
| `variables` | the names of the columns as the catalog writes them, for example `v1, v2`; skeletons and predictions name the same columns `x1, x2, ...` by position |
| `x`, `y`, `x_val`, `y_val` | the support and validation points, without noise |
| `y_noisy`, `y_noisy_val` | the targets with the run's noise. A method is given `y_noisy` when the run adds noise, and never any validation target |
| `n_support`, `noise_level` | the sampling parameters of the problem |
| `draws_sha256`, `draws_repeat`, `draws_attempt`, `draws_formula_inherent`, `draws_failures` | with [frozen draws](benchmarks.md#draws-the-same-data-for-every-method): the SHA-256 of the draws file the problem was read from, its repeat, the attempt the problem keeps, whether no attempt let its formula be recognized, and the kind of each failed attempt in order (`numeric`, `symbolic`, ...) |
| `complexity` | the number of tokens of the ground truth as its catalog writes it, constants included (the length of `expression`) |
| `predicted_expression` | the prediction as an infix string, in the names `x1, x2, ...` (the Oracle writes the catalog's names, such as `v1`; `predicted_expression_prefix` always has `x1, x2, ...`) |
| `predicted_expression_prefix`, `predicted_skeleton_prefix` | the prediction in prefix notation, with its constants and with constants masked |
| `y_pred`, `y_pred_val` | the values on the support and validation points that the answer is scored by, from which every numeric metric is computed: what the method itself predicts, or the values of its formula for a method without a prediction call ([The method's own prediction](#the-methods-own-prediction)) |
| `scored_values` | which of the two they are: `own` or `formula` |
| `formula_fvu_fit`, `formula_fvu_val` | the FVU of the answer's formula as srbf evaluates it, on the same points and against the same targets as the scored `fvu_fit` and `fvu_val`. No metric reads them. Empty where the formula has no values here, for example because it names a variable the problem doesn't have; `formula_error` then says why |
| `prediction_error` | why the method's own prediction gave no values for the answer, for an answer without any: `y_pred` or `y_pred_val` is then NaN at every point. Empty otherwise |
| `points_replaced_fit`, `points_replaced_val` | at how many of the support and validation points the method predicts a finite number where its formula has none. Empty where the formula is scored |
| `prediction_success`, `error` | whether the problem has an answer that srbf could use, and why not. An answer for which the method's own prediction gave no values counts as one: `prediction_error` tells the two apart |
| `error_detail` | the whole message of a failure: the traceback of an exception, the method's or srbf's, or the worker's message in full; `error` is its last line |
| `worker_death` | for a problem on which the method's process died in the fit (the worker, or a process its worker ran the fit in) or in the prediction of its answer: `exit_code`; `signal`, the number of the signal that killed it, None for one that ended by itself; `oom_kills`, how many processes the system killed for memory in the run's control group during the fit, None where the system does not say; `memory_limit`, the smallest memory limit over that group in bytes, None where there is none. For a fit that srbf ended because it held too much, `memory_limit` is what a fit may use, `memory_held` what its processes held in memory and `files_held` what its temporary files took ([Killed from outside](#killed-from-outside)). The same in words ends the row's `error_detail`, or its `prediction_error` where the answer stands |
| `error_class` | why a problem has no answer: `method` (the method failed it: its own error, a crash of its worker, more memory and temporary files than a fit may use, an answer srbf could not read or evaluate), `timeout` (it ran out of time or hung twice, also the method's failure, kept apart), `infra` (the method never got to answer: a run whose config cannot pick an answer from candidates, an exception that escaped one of srbf's own adapters, a worker that someone else ended with signal 9, a full disk, a worker's `candidate_extras` that cannot be matched to its candidates, an answer whose values srbf [could not ask for any more](adapters.md#the-methods-own-prediction)); empty with an answer and for a placeholder. `infra` rows are not the method's misses: a run with any is not done and is run again whole ([Problems srbf itself failed](#problems-srbf-itself-failed)) |
| `fit_time` | seconds for the problem; after a fit that hung, those of the second try alone |
| `worker_hangs` | how often the problem's fit hung: 0, 1 (stopped and fitted once more, so what the row holds is the second try's) or 2 (failed) ([Time limits](adapters.md#the-config-keys)); empty for a method that computes inside srbf, or with this rule turned off |
| `n_inputs`, `inputs_used`, `n_inputs_used`, `inputs_cut_by` | how many input columns the problem hands the method, the indices of those the method read and how many, and who left the others out: `method` (the method's own rule, such as E2E's selection of the ten columns most correlated with the target or the first columns a Flash-ANSR encoder reads), `srbf` (for a method that has no rule and would fail on more columns, such as NeSymReS, which is handed its checkpoint's first three, and TiSR, which is handed the first 127), empty when it read every column. A method that chooses its columns without saying which has a count and an empty `inputs_used` (RILS-ROLS above 200 columns). A method answers in the problem's names whichever columns it read, and its answer is judged against the whole problem. A problem the method answered without saying which columns it read had every one read; on a problem without an answer the fields the adapter did not report are empty ([Wide problems](adapters.md#wide-problems)) |
| `predicted_constants`, `predicted_score`, `predicted_log_prob` | what the method reports about its prediction, where it does |
| `predicted_mdl` | the prediction's description length in bits, as the method priced it (Flash-ANSR); `derive_metrics` and `srbf table` price it again with the judge's engine, in bits |
| `placeholder`, `placeholder_reason` | see below |
| `n_candidates`, `candidates_judge_time`, `candidates_dropped`, `candidates_error` | how many [candidates](adapters.md#candidates) of the problem were stored, the seconds srbf took to judge them (not part of `fit_time`), how many entries the method returned without a string, and why they were not stored if judging or storing them failed (the row then keeps them as the method returned them, in `candidate_expressions` and the other candidate fields) |
| `candidates_unpredicted`, `candidates_lost` | how many of them have no values because the method's own prediction failed for them, and because srbf could not ask it any more ([The method's own prediction](adapters.md#the-methods-own-prediction)). Empty for a method without a prediction call and for a run whose candidates are judged later: the statuses in the store say it there |

An adapter may add columns of its own; the Flash-ANSR worker records `generation_time` and
`refinement_time`, and a worker's `extra` dict is merged into the row ([What `fit` returns](adapters.md#what-fit-returns)).

Every expression a method ends with, its answer among them, is stored next to the result file in
`<name>.candidates/`, one record per problem, with srbf's judgement of each: its price in bits and its
FVU on the support and validation points. `srbf.candidates.iter_candidates(path)` reads them back
([Candidates](adapters.md#candidates)). The directory belongs to the result file: whoever moves, copies or deletes
one does the same to the other.

### The method's own prediction

**What is scored** is what the method itself predicts, for its answer and for each of its candidates: the numeric metrics, the
strictest level of symbolic recovery (`symbolic_recovery_mask_none`) and the front follow from these values. A method can
protect its division, calculate in single precision, scale its inputs, or give a number where its formula is undefined. That
is its own matter, and srbf changes nothing about it. The price of a formula and every other symbolic metric come from its
text, as the method writes it. `fit_time` does not contain the call.

**The formula stands beside it.** `formula_fvu_fit` and `formula_fvu_val` of the row and of every candidate in the store are
the FVU of the text as srbf evaluates it, and `points_replaced_fit` and `points_replaced_val` count the points at which the
method gives a number and the text none.

**A call that fails.** A candidate for which the call raises, ends the process or doesn't return has no values and leaves the
front. If it is the answer, it has a NaN at every point and misses, and the front of the other candidates stays
([in detail](adapters.md#the-methods-own-prediction)). This also holds for a formula with a variable that the problem
doesn't have: PySR, TiSR, Operon, GP-GOMEA, DSR, uDSR\*, QLattice and RILS-ROLS fail on it. The trained models and the two
sampling baselines calculate with the value they have in its place, NeSymReS 1 and the others 0.

**Some laws hang on the last digit of a function.** Where a large number goes into a sine, or two nearly equal numbers are
subtracted, the last digit of an `exp` or a `cos` can move the values past the limit of numeric recovery. Which laws these
are depends on the points that were drawn. On the points of the December 2026 results, `sin(exp(exp(x1)))` is one of them,
and about 1 in 100 of the problems with a law are, or about 1 in 10 where every step is in single precision, as in Operon's
`predict`. A method whose own functions round differently can miss there with the exact law. Its structure and its exponents
are recovered all the same, because they are compared in the text; `symbolic_recovery_mask_none` is not, because it asks for
numeric recovery too. The front area counts every digit down to double precision, so there single precision costs an exact law
something on nearly every problem ([Reading the index](headline.md#reading-the-index)).

**Which call it is:**
- **PySR**: `predict` with the index of the equation, which evaluates it through SymPy.
- **E2E**: `predict` for its answer, and for its other trees the last step of `predict`, the function E2E makes of a tree with
  numexpr.
- **NeSymReS** has no call that predicts. srbf calculates as its constant fit does when it measures a hypothesis: SymPy's
  `lambdify` with every variable of the checkpoint, on PyTorch tensors, with a column of nothing but zeros set to 1.
- **Operon**: `evaluate_model`, the step behind its `predict`, in single precision like its search.
- **GP-GOMEA**: `predict`, with its protected division, logarithm and square root.
- **DSR** and **uDSR\***: `program.execute`, the call behind DSO's `predict`. The class of DSO that has a `predict` switches
  GP-meld off, a part of uDSR\*.
- **QLattice**: the model's `predict`, with its protected functions.
- **TiSR**: `eval_equation`. TiSR says with the values whether they are valid; if not, the formula has none. TiSR names no
  answer, so srbf picks it, by these values too.
- **RILS-ROLS**: `predict`, which evaluates its model before SymPy's simplification.
- **Bingo**: `predict` of each equation, which gives 0 where the equation is undefined and 1e100 or -1e100 where it is
  infinite.
- **Flash-ANSR**, also **v23** and **v7**: `predict` with the rank of the formula, in double precision.
- **The oracle and the two sampling baselines** predict with srbf's own fitter, which evaluates the formula it writes.
- A worker of your own: what it returns as `predict` ([What `fit` returns](adapters.md#what-fit-returns)).

### Failures and placeholders

Whenever a method errors or returns no result, it has failed the problem. The row is a normal row
with `prediction_success: False` and the reason in `error`, whether the method reported the failure
itself, returned something that cannot be read, ran into its time limit, or raised an exception.
It counts as a miss in every success metric, takes the worst value of the analysis metrics that
have one, and has no value in the others
([Metrics](metrics.md#success-metrics-and-analysis-metrics)).

#### The report of a result file

`srbf run` prints what the file holds as each run ends, and `srbf status` for every run of a config: how many problems
have an answer, how many have none by `error_class`, and each distinct error text with its count, the most frequent
first within a class. A long text is cut, and a long list ends with the number of texts and rows it leaves out.

```text
[experiment=feynman, ladder=64] 100 rows: 63 answered, 37 without an answer (timeout 2, method 35)
  4 hung and were fitted again: 3 answered at the second try, 1 hung twice
  18 killed by the system for memory, under a memory limit of 64.0 GiB
  1 killed by signal 9, cause unknown
  9 out-of-memory errors that the method raised itself
      1 x timeout: WorkerTimeout: no reply within 90000 s
      1 x timeout: hung twice (WorkerHang: no CPU activity: 0.02 CPU s in the last 600 s)
     19 x method: WorkerCrashed: worker exited (returncode -9)
      9 x method: MemoryError
      7 x method: worker returned no expression
```

The line on hung fits counts problems with and without an answer: srbf stops a fit that does no work and fits its problem
once more ([Time limits](adapters.md#the-config-keys)). The lines on memory and signals count rows that the classes above
count too. A process that another one ended with signal 15 (SIGTERM), 2 (SIGINT) or 1 (SIGHUP), or that reached its limit
of CPU time (24, SIGXCPU), has a line of its own. Answers without values, because the method's
[own prediction](#the-methods-own-prediction) failed for them, are counted at the end, by its error. In Python the same report is
`srbf.result_report.report_rows(snapshot)`. In a result file without the column `worker_death`, deaths show in the
error texts alone.

#### Killed from outside

srbf itself ends a fit that holds more memory and temporary files than a fit may use
([Memory limits](adapters.md#the-config-keys)). That is the method's failure, and `worker_death` holds `memory_held` and
`files_held`.

Any other signal 9 comes from outside. It ends a process whose job holds more memory than it may, and just as well one that
a person or a scheduler stopped; the exit code (-9) is the same. The system tells them apart: a cluster job, a container or a systemd unit is a
control group, for which Linux counts the processes it killed for memory. srbf reads that count before every fit and
again when the fit's process has died, and stores the difference and the memory limit in `worker_death`. A death by
signal 9 while the count rose is reported as killed for memory; every other one as cause unknown. Runs that share a
control group (several runs in one cluster job) share the count, so a process of another run killed during the same fit
counts too. In both cases `error_class` is `infra`: the fit had not used more than it may, so the run is to be done again.
Signal 7, a bus error, counts like it: the system sends it to a process that writes to a file mapped into memory when the
disk has no space for it. With `fit_memory_gib: null` srbf has no limit of its own, and `error_class` is `method` whoever
ended the process.

A signal that asks a process to stop (SIGTERM, SIGINT, SIGHUP) is no such case. The run stops, and the problem gets no row
([When a run stops itself](running.md#when-a-run-stops-itself)).

#### Problems srbf itself failed

A row whose `error_class` is `infra` says nothing about the method, which never got to answer. Counted as a miss it
would lower the method's numbers for a fault of the campaign. So a result file that holds one is not done, however
many rows it has: `srbf run` exits non-zero when a run it was given holds any, `srbf status` calls the run
`to be run again` and exits non-zero, and `srbf merge`, `srbf analyze` and `srbf table` refuse the file, name it and
count the rows. Fix the cause, move the file and its directory `<name>.candidates/` aside, and give the command that
wrote it again: it then starts from the first problem. (`--no-resume` does so too, but its first save overwrites the
answers that the file does hold.) To
go on all the same, pass `--allow-infra` to the three commands that read results; the rows then count as misses. A
file written before srbf recorded `error_class` holds none that can be told.

A **placeholder** row marks a problem that was never posed: the catalog could not draw valid
points for the ground truth within `max_trials`. Placeholders keep the rows of different runs aligned and
are left out of every summary, for every method alike. In the CSV of `srbf table` such a row has `success` 0 and
no other metric, so leave it out there before you average `success`. The release's frozen draws hold none.

### What a result file records

`__meta__` records what ran:

| key | content |
|---|---|
| `config`, `config_sha`, `config_text` | the config's path, SHA-256 and text; keep tokens out of a config, they reach a worker through the environment ([Adapters](adapters.md)) |
| `run` | the run itself: its resolved `settings`, its values on the `sweep` axes, and the `sha256` of the two, by which a later run knows its file ([Resuming](running.md#resuming)) |
| `experiment`, and one key per sweep axis | which run of the config this is, for example `ladder: 32` |
| `config_provenance` | who chose the configuration ([Fairness](fairness.md#configuration-provenance-labels)) |
| `env` | versions of Python, CUDA, torch, numpy, scipy, srbf, simplipy and symbolic-data in srbf's own process; a worker reports its method's packages under `worker` |
| `git`, `git_simplipy`, `git_symbolic_data` | commit, branch and dirty state of srbf, SimpliPy and symbolic-data, when installed from a checkout. Where git cannot run (a compute node without git), the commit and branch are read from the checkout's files, the dirty state is None and `git_error` says why |
| `inputs` | size and SHA-256 of the model weights, the tokenizer, a local catalog file and the frozen draws file (`catalog_draws`) |
| `draws` | with frozen draws: the catalog, its file's SHA-256, the repeat, the draws file's path and SHA-256, the manifest's SHA-256, the render's settings, the noise level and the acceptance the attempts were chosen by |
| `system` | hostname, platform, CPU count and GPU |
| `worker` | what a worker's `info()` returned (its versions, engine and weights), its interpreter (`python`, `python_version`), the SHA-256 of its source file (`worker_sha256`) and the version of every package installed in its interpreter (`packages`; `packages_error` names a listing that failed) |
| `ranking`, `inference_precision` | the resolved ranking of a Flash-ANSR run and the arithmetic its transformer ran in (the worker's own record of it, with `inference_fused_qk_norm`, is under `worker`) |
| `setup` | the setup before the clock ([Fairness](fairness.md#setup-before-the-clock)): `warmup` (whether the warm-up problem ran), `build_time` and `prepare_time` (seconds spent building and preparing the adapter), and `events`, one record per start of the method: `reason` (`start`, `restart`, `restart after a hang`, `restart after a prediction`), a worker's `load_time` and `setup_time`, `throwaway_fit_error` for a worker that made a [throwaway fit of its own](adapters.md) (`null`, or the line that names its error) with the whole text in `throwaway_fit_error_detail`, and the warm-up's `warmup_time`, `warmup_fit_time` and `warmup_error` (for a method in a worker, the whole text of a failure in `warmup_error_detail`). With `runner.check_failures`, `checks` has one record per [check after failures in a row](running.md#when-a-run-stops-itself): how many problems in a row had no answer (`after_unanswered`), the rows so far (`rows`), how often the warm-up problem was sent (`tries`), the rows a stopped run dropped (`rows_dropped`), and the same three warm-up entries, of the last try; `rows_held_back` counts the rows the last save left out because nothing had confirmed them yet (0 at the end of a run) |
| `shard`, `shards` | for a shard file, its index, its count and the number of problems it has (`problems`; its file holds fewer rows until it is finished); for a merged file, what was merged: `partial` says whether a shard was missing or not finished, and `unfinished` the rows and problems of those that were not |
| `shard_identities` | for a file merged from shards that differ (`srbf merge --allow-differing`) or that were continued, each shard's identity and its `runs` |
| `runs` | for a file that was continued, the identity of every earlier run, oldest first, with the number of rows the file held when that run ended ([Resuming](running.md#resuming)) |
| `timestamp` | when the run was started |

## Deriving metrics

```python
from simplipy import SimpliPyEngine
from srbf import derive_metrics

engine = SimpliPyEngine.load("acj-4-llm_0.15", install=True)
scored = derive_metrics(snapshot, engine=engine)      # a new dict: the raw columns plus the metrics

print(scored["fvu_val"][:3], scored["numeric_recovery_val"][:3], scored["symbolic_recovery"][:3])
```

`derive_metrics` does not change its input. The engine is the judge: it simplifies both skeletons,
supplies the operator arities the tree distance needs and prices description lengths. Pass the
engine the run was configured with (`simplipy_engine`). Without an engine, give
`operator_arity={...}` instead; the skeletons are then compared as they were written and the
description-length columns are not added. Every column is defined in [Metrics](metrics.md).

## Summaries with intervals

Sampling is not seeded, so a number is reported with its uncertainty. The unit of resampling is the
expression: the problems drawn for one expression are averaged first, and the expressions are bootstrapped.

```python
from srbf import bootstrap_report, draw_distribution

report = bootstrap_report(scored, "numeric_recovery_val")
# {'metric': 'numeric_recovery_val', 'n_groups': 12, 'n_rows': 12,
#  'median': 0.083, 'ci_lower': 0.0, 'ci_upper': 0.25, 'interval': 0.95}

per_expression = draw_distribution(scored, "log10_fvu_val")    # {expression id: mean over its problems}
```

`bootstrap_report` resamples the per-expression values 10,000 times and returns the median of the
resampled means with the percentile interval. It is seeded (`rng=0`), so a report is reproducible;
pass `rng=None` for fresh randomness, and `n`, `interval`, `aggregate` or `reduce` to change the
resampling. Placeholder rows are dropped, and so are values that are `None`; an expression whose value is
not finite is left out. For `log10_fvu_val` these are the expressions without a usable prediction: a failed
problem, or a prediction with a value that is not finite (\(+\infty\)). An exact fit stays in, with the
floor of the column, \(-15.65\) ([Metrics](metrics.md#log10_fvu_fit-log10_fvu_val)). Read it next to the recovery rate.

## Averages over problem sets

`bootstrap_report` takes every expression it is given alike. `srbf analyze` below, like the
[results explorer](https://psaegert.github.io/srbf/), averages over the benchmarks instead, and within each benchmark
over its subsets, so that one large catalog does not decide the number (`srbf.aggregate`):
[How results are averaged](averaging.md) describes the method, why it was chosen, and the literature it rests on.

## One table for every problem

`srbf table` judges the result files of any number of methods, draws and rungs at once and writes one
CSV row per problem and rung ([command line](cli.md#srbf-table)):

```bash
srbf table --tree mymethod:1:results/evaluation/scaling/mymethod -o table.csv
```

The rows of one catalog stand side by side in the table, so its files must hold the same problems under the same
protocol. Before anything is judged, `srbf table` refuses a catalog whose files read different draws or ran under
different protocol ids, and names the files on each side; `--allow-mixed` goes on and prints them as a warning. Files
agree on their draws when they name the same manifest, whichever repeat each one read. When the manifests differ,
srbf compares the points that the files hold, problem by problem. A catalog of measured data has only its own rows to
draw from, so two renders of it hold the same points and pass; a formula catalog passes only if every shared problem
kept its points. The hashes of the draws files cannot decide this: they also cover the name of the engine a render
was made with, so they differ for equal points. A file from before runs recorded a protocol id counts under the
protocol of the release its draws belong to.

| columns | meaning |
|---|---|
| `model`, `draw`, `catalog`, `rung`, `shard`, `row` | where the row comes from: the method and draw named in `--tree`, the catalog directory, the rung and shard of the file, and the problem's `eval_row_index` |
| `eq_id` | the problem's id in its catalog, as the run recorded it (`benchmark_eq_id`): the subset and the type are those of the catalog's problem with this id. A run's `eval_row_index` is the problem's position in the render, which for a render that samples its catalog is not its position in the catalog |
| `benchmark` | the benchmark the catalog belongs to, from the `benchmark` field of the catalog's metadata, else the catalog itself: the unit results are averaged over ([How results are averaged](averaging.md#benchmarks-problem-types-subsets-and-problems)) |
| `subset` | the subset of its benchmark the problem belongs to, from the problem's `subset` field in its catalog, else the catalog itself; empty for a catalog that could not be read, and for a row whose `eq_id` is empty or names none of its catalog's problems (`srbf table` logs an `UNMATCHED` line per catalog, and the site export refuses such rows) |
| `problem_type` | the problem's type (synthetic, scientific, handcrafted or measured), from the problem's `problem_type` field in its catalog; empty where it names none (only with `--lenient-metadata`), and for a row whose `eq_id` finds no problem, as for `subset` |
| `sha` | the first 8 hex digits of the model weights' sha256, when the run recorded one |
| `success`, the recoveries, `skeleton_match_raw` | rates: 1 or 0 for every problem they are defined for, a failed prediction is 0; empty where they are not defined: the validation rates of a problem without validation points or with a validation target without variance, the support rates of a support target without variance, and the rates that compare with the ground truth (the symbolic recoveries, `numeric_recovery_relative_*`, `skeleton_match_raw`) of a problem without one |
| the analysis columns (`log10_fvu_val`, `r2_val`, `mdl_ratio`, `f1_score`, the edit distances, ...) | about the prediction; empty for a failed one, except the metrics with a worst value (token and variable F1, precision, recall), which a failed prediction takes where the problem has a ground truth |
| `gt_kind` | the problem's ground truth: `exact` (the formula that generated the data), `reference` (a formula the data are measured against) or `none` (measured data without a formula) |
| `skeleton_length`, `ground_truth_mdl`, `n_constants`, `total_nestedness`, `n_variables`, `n_support` | about the ground truth, for every problem with one; empty for a problem without |
| `front_area_split` | the points the problem's [front area](headline.md#which-points-the-error-is-measured-on) is measured on: `val`, the validation points; `fit`, the fitting points, for a problem without validation points; empty where the targets it would be measured on have no variance (the front area is undefined there) |
| `fit_time`, `generation_time` | seconds as the run recorded them |
| `n_inputs`, `n_inputs_used` | how many input columns the problem hands the method, and how many of them the method read, where it says (flash-ansr reads at most as many as its encoder was trained on, the first ones, and its answer is scored as returned); `n_inputs_used` is empty where the method does not say. The site export counts the runs with `n_inputs_used` < `n_inputs` per method and budget (`inputs_unread` in the release data) |

Description lengths are in bits, everywhere srbf states one: the result file, the derived metrics,
the table and the candidate stores. From Python, `srbf.table.build_table` does the same (its `benchmarks`
argument maps a catalog to its benchmark; `srbf.suites.catalog_benchmarks` reads them from the catalogs) and
`srbf.table.judge_result_file` judges a single file, without the `benchmark` column. The per-file cache holds
the judged rows only, so a catalog whose benchmark changes needs no file judged again.

A result file is judged in parts of 64 problems, and each finished part is stored. When a part does not finish within
`--stall-timeout` (30 minutes), or its worker dies, its problems are judged one by one in a fresh worker. A problem is left
out of the table, and only that one, when it does not finish alone either, when its worker dies again, or when judging it
raises an error. A file that cannot be read, for example because a run is still writing it, is left out whole.

Before it judges, the command says for each method, draw and budget how many problems were fitted a second time because the
first fit hung, and how that ended. Those with an answer count like any other answer, and the table's rows do not tell them
apart; `worker_hangs` in the result files does.

```text
SECOND TRY mymethod, draw 1, budget 64: of 1000 problems, 4 hung and were fitted again: 3 answered at the second try, 1 hung twice
```

The command names every problem left out with its file, row and eq_id. If anything is missing, its last lines say how much,
for which reason and for which method, and it ends with exit code 1. The table is then in `table.csv.incomplete` instead of
`table.csv`, so nothing that reads `table.csv` averages over fewer problems unnoticed. A `table.csv` from an earlier call stays
as it is, and the last line names it with its date. `--allow-missing` writes such a table to `table.csv` all the same.

```text
MISSING from the table: 3 problem(s): 1 never finished, 2 raised an error; all problems of 1 file(s)
MISSING operon: 1 problem(s): 1 never finished; all problems of 1 file(s)
MISSING pysr: 2 problem(s): 2 raised an error
INCOMPLETE: the table is in table.csv.incomplete, not in table.csv. Run the same command again to judge what is missing, or pass --allow-missing
```

The next call with the same `--cache` judges what is missing.

## The standard report

```bash
srbf analyze -c mymethod.yaml --partial-types -o report
srbf analyze -c mymethod.yaml --model mymethod \
             -c configs/evaluation/scaling/flash-ansr-v25.0-T8-3M_srbf.yaml --model flash-ansr-T8-3M \
             --partial-types -o report
```

A published average covers all four problem types (synthetic, scientific, handcrafted and measured). A single
catalog and `suite: srbf` do not have all four, and `srbf analyze` stops with a message rather than printing an
average that looks like a published one. `--partial-types` allows it: the average then covers the types that are
there, and the report says which. The configs of a release have all four types and need no flag.

Every experiment and rung of a config whose result file exists becomes a run; the rest is skipped
with a note, so the report can be built while an evaluation is still going. The experiment's name
is the catalog, its benchmark comes from the `benchmark` field of the catalog's metadata (else the
catalog is a benchmark of its own), a numeric sweep label is the budget, and the method's name comes
from `--model` or from the adapter block. `report/results.md` holds one row per method at its largest budget,
each cell the average over the benchmarks with its 95 % interval, as the results explorer averages
([How results are averaged](averaging.md)): the problem types count the same, and within a type a benchmark weighs the
square root of its number of problems, for
numeric recovery, symbolic recovery, skeleton F1, the MDL ratio, log10 FVU and R². `report/figures/` holds the
metric along the budget, per benchmark, and as a distribution over expressions.

### From Python

```python
from srbf.analysis import runs_from_config, leaderboard, scaling_table, per_benchmark_table, build_report

runs = runs_from_config("mymethod.yaml", model="mymethod")
table = leaderboard(runs, engine=engine, partial=True)         # one row per method
along = scaling_table(runs, "numeric_recovery_val", engine=engine, partial=True)
by_benchmark = per_benchmark_table(runs, "numeric_recovery_val", engine=engine)
by_catalog = per_benchmark_table(runs, "numeric_recovery_val", engine=engine, by="catalog")
build_report(runs, "report", engine=engine, partial_types=True)    # results.md and figures/
```

`partial=True` and `partial_types=True` are `--partial-types` from above; runs that hold all four problem types need
neither.

A metric is named by its column. A run is a `RunResult(model, benchmark, snapshot, scaling=None, catalog="")`,
so results from anywhere can be put into the same tables: the catalogs of one benchmark (`catalog` names each, by
default the benchmark itself) are its subsets, a snapshot's `subset` column, where it has one, places each problem
in a subset of its benchmark instead, and its `problem_type` column gives each problem's type (a run writes both from
its catalog; a problem without a type is untyped, a group of its own). `scaling_figure`, `per_benchmark_figure` and `distribution_figure` return
matplotlib figures, and `export_data(runs, "data.json", engine=engine)` writes the summaries as
JSON. Figures need `pip install "srbf[analysis]"`.
