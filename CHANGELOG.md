# Changelog

All notable changes to srbf are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **One table, one judging environment.** Every judged problem of a candidate store records what its values depend on
  besides srbf's code: the math library, the versions of Python, NumPy and SimpliPy, NumPy's processor kernels, a
  checksum of what the math functions return at fixed points, the engine and the SHA-256 of its rules
  (`srbf.judge_environment`). `srbf table` compares the candidates stored beside its files with its own judge and
  environment and names what differs. It refuses those of another judge (srbf's judging code, its libraries, SimpliPy,
  the engine or its rules) unless `--allow-mixed-judges` is given, and warns of those from another math library, Python
  or processor kernels, and of those that record no environment; `--one-environment` refuses these too. **Candidates
  stored by an earlier version of srbf are another judge's: `srbf table` refuses them until `srbf rejudge` has judged
  them again.** Such a store holds no values of the method's own prediction, so its candidates keep the FVU of their formulas
  (`CandidateSet.own` is false). An engine is compared by the checksum of its rules, whether a run named it or gave its path. The cache
  of `srbf table` keeps the rows of different environments apart, and `OUT.judge.json` beside a table names its judge
  and environment. No answer and no score changes; the fingerprints of both judges move, and the answer-path
  fingerprint of every method, because its run writes the store.
- **Every method is scored by its own prediction, for its answer and for every candidate.** A formula and the method that
  found it need not give the same numbers: a method can protect its division, calculate in single precision, scale its
  inputs, or simplify the text it hands out. srbf now asks the method itself, after the clock, and takes what it gives as
  it is. The price, Symbolic Recovery and the other metrics of a formula come from its text, as before. **Scores move**, those
  of the answers of every method that was scored by its text, and the front of every method.
  - A worker returns the call as a function, `predict(candidate, x)`
    ([The method's own prediction](docs/adapters.md#the-methods-own-prediction)). It is made once srbf has the whole answer,
    counts towards no time and no limit of a fit, and has 60 seconds per formula, plus 10 in which the values have to
    arrive, and an hour per problem.
  - A candidate for which the call raises, doesn't return or gives something else than one number per point has no values
    and leaves the front (status `no prediction`). An answer then counts as NaN at every point: it misses, `prediction_error`
    says why, and the front of the problem's other candidates stays. `srbf run` and `srbf status` count such answers,
    `srbf check` fails on one, and so does the test that `srbf new` writes. This
    also decides what becomes of a formula with a variable that the problem doesn't have: a method that can predict with it
    is scored by what it gives, and otherwise the formula has no values.
  - A call that ends the worker's process takes the other formulas with it. srbf counts those behind it apart
    (`lost`, `candidates_lost`), since nothing is known of them. Operon predicts in a copy of its process
    (`predict_in_fork`), so that nothing is lost there. The next problem starts a new worker, with its setup and
    warm-up before the clock and outside `max_restarts`; a start that fails is tried three more times, after 5, 30 and 60
    seconds, before the run stops.
  - The row says which values were scored (`scored_values`) and keeps the FVU of the written formula beside them
    (`formula_fvu_fit`, `formula_fvu_val`, `formula_error`), with the number of points at which the method gives a number and
    the formula none (`points_replaced_fit`, `points_replaced_val`). The candidate store keeps the same for every candidate;
    its format is 2, and stores of format 1 can be read.
  - Where srbf itself picks a method's answer among its formulas, it picks by the method's own values, so such an answer can
    change too.
  - With `runner.check_failures`, a method whose prediction doesn't work on a machine fails the check, and the run stops.
  - NeSymReS has no call that predicts. Its values are calculated as its constant fit does, on PyTorch tensors.
  - Which call it is for each method: [Results](docs/results.md#the-methods-own-prediction).
  - A worker of your own without `predict` is scored as before: by `y_pred` and `y_pred_val` where it returns them, and by its
    texts otherwise.
  - The answer-path fingerprint of every method moves, and that of the judge of candidates.
- **Candidates can be judged after the run (`runner.judge_candidates: false`).** The run then scores and stores its answers as
  always, and stores the candidates without a judgement. `srbf rejudge` judges them on another computer: it starts the
  method's worker, whose `stored` predicts with the formulas in the method's own words, without weights and without a
  graphics card ([Judging after the run](docs/adapters.md#judging-after-the-run)). `srbf rejudge --workers N` shares a
  file's problems among N processes, those of all its shards, and a call that was stopped goes on where it was. The three
  Flash-ANSR workers can be run this way, and their release configs say so. Until the candidates are judged, whoever
  reads them gets an error that names the command, and `srbf table` refuses the file.
- **`srbf table` says when stored candidates are missing.** It warns of result files with problems whose candidates were stored
  and are not in the store beside the file, for example because the store was not copied; `srbf rejudge` ends with exit
  code 1 there.
- **`srbf table` counts a result file only in the state in which it checked it.** A file that was still being copied ended the
  command, and one whose copy ended right after the checks was counted without them. Now such a file is named and left out,
  like one that changes or disappears later, the table is made of the others, and the exit code is 1.
- **A candidate store has one writer at a time.** A run holds the log it writes, and `srbf rejudge` the logs it judges. The
  second one stops with an error that says so (`srbf.candidates.StoreInUse`), so that neither loses what the other stores.
  This rests on file locks: [where there are none](docs/cli.md#srbf-rejudge), or while a run of an earlier srbf goes on, let
  nothing else work on the candidates that are judged.
- **A damaged record of a candidate store is an error (`srbf.candidates.DamagedLog`).** With other records behind it, readers
  gave the problems in front of it and said nothing, and `srbf rejudge` and a run that was continued dropped those behind it.
  Now they stop and leave the log as it is. The unfinished record that a killed run leaves at the end is still cut off.
- **`srbf table` looks only at the stored candidates of the problems that its result files hold.** A run that was killed can have
  stored more, and these are never judged again, so the table refused such files for good.
- **A row of uDSR\* says why DSO fits no polynomial (`linear_refused`).** DSO's check refuses inputs with too few points, a
  column of two values, two equal columns, or columns of very different sizes, and the polynomial token is then the
  constant 1 in the whole run. The reason is in DSO's words. No answer changes; the answer-path fingerprints of DSR and
  uDSR\* move.
- **A failed throwaway fit is recorded (`throwaway_fit_error`).** The PySR, TiSR and DSO workers make a small fit of their
  own before the clock, unless srbf's warm-up problem follows. srbf warns when that fit fails and writes the reason into
  `__meta__['setup']['events']`, at the worker's start it belongs to: the line that names the error, and the whole text
  in `throwaway_fit_error_detail`. When srbf's own warm-up problem fails in a worker, `warmup_error_detail` holds its
  whole text likewise. No answer and no label changes; the answer-path fingerprint of every method that runs in a worker
  moves.
- **The short text of a Julia error names the error.** `error`, `warmup_error` and `throwaway_fit_error` hold one line of
  what a worker reports. For an error raised in Julia that line is its message; the error of a failed Julia task is
  added. `error_detail` holds the whole text.
- **A report of every result file.** `srbf run` prints, as each run ends, how many problems have an answer, how many
  have none by `error_class`, and each distinct error text with its count (a long list says how much it leaves out);
  `srbf status` prints it for every run that holds problems without an answer, and puts the unanswered share of every
  budget of a ladder side by side. Until now both said only that a run was done. In Python:
  `srbf.result_report.report_rows`.
- **srbf counts the problems it fitted twice.** A fit that hangs is stopped and its problem fitted once more. Until now only
  `worker_hangs` in the result file told such a row from others. The report of `srbf run` and `srbf status` now says how
  many problems hung and how that ended, and `srbf table` says it per method, draw and budget before it judges. The
  documentation says that `fit_time` is the time of the second try alone. No answer, score or time changes, and no
  fingerprint: neither a judge's nor any method's.
- **What killed a method's process (`worker_death`).** A process that used more memory than its job may hold and one
  that a person stopped both end with signal 9. When a method's process dies on a problem, its row now records the exit
  code, the signal, how many processes the system killed for memory in the run's control group during the fit
  (`oom_kill`, versions 1 and 2 of Linux's control groups) and the memory limit; the report counts "killed by the system
  for memory", "killed by signal 9, cause unknown" and the out-of-memory errors the method raised itself. A worker that
  runs its fits in processes of its own (DSO, GP-GOMEA, RILS-ROLS) hands srbf the exit code (`exit_code` beside
  `error`), so that every death is recorded in one place. `error_class` stays `method`. The answer-path fingerprint of
  every method that runs in a worker moves; the judges' do not.
- **A run that srbf itself failed is not done.** A problem with `error_class: infra` is no result of the method, and
  until now a file that held some was called done and entered every table as misses. Now `srbf run` exits non-zero when
  a run it was given holds any, `srbf status` calls the run `to be run again` and exits non-zero,
  `scripts/run_timing_ladder.py` does not mark such a unit done, and `srbf merge`, `srbf analyze` and `srbf table`
  refuse the file, name it and count the rows. `--allow-infra` makes these three go on; the rows then count as misses.
  A file written before srbf recorded `error_class` is read as before.
- **`srbf merge` refuses a shard that was not finished.** A shard's file is there from its first save on, so a shard
  that a time limit stopped was merged as if it were whole. A shard now records how many problems it has
  (`__meta__['shard']['problems']`), and the merge refuses one with fewer rows, naming it, its rows and its problems.
  Shards are also measured against each other, which finds an unfinished shard among files that record no number.
  `--allow-partial` merges what is there, for unfinished shards as for missing ones, and marks the merged file as
  partial: `srbf status` calls it a `partial merge`, `srbf analyze` says so, and `srbf run` no longer continues such a
  file, whose rows are not the first problems of the run. The answer-path fingerprint of every method moves (the runner
  records the number); the judges' do not.
- **A finished result file is compared with the run before `srbf run` calls it completed.** A partial file was already
  refused when another srbf, config, worker, checkpoint, protocol or other draws had written it; a full one counted as
  done whatever had written it, unless its draws or its selection differed. It is now compared in the same entries,
  before anything is fitted, and `--allow-differing KEY` lets an entry differ as it does for a partial file. No model
  is loaded for it (`srbf.finished`). `srbf status`, `analyze` and `table` read every file as before. The two ladder
  scripts passed over a finished unit because it had a marker, whatever had written it. A marker now names what the unit
  was measured with (code, settings, catalog, checkpoint, worker), and after a change of any of them the unit goes
  through `srbf run` again, which compares the file and fits nothing; a unit that differs keeps its marker, whose seconds
  count towards the budget. Both scripts have the option `--allow-differing KEY` and never use it by themselves, and
  `scripts/run_calibrated_ladder.py` now ends with exit code 1 when a unit failed.
- **A run is known by what it asks for, not by its config file.** Files and shards were compared by the config file's
  hash. That was too strict: a comment or one more rung made every finished run of a config another run. And it was too
  loose: two rungs of one config share the hash, so a file that belonged to another rung passed, and so did shards of
  two rungs. A result file now records the run itself (`__meta__['run']`: its resolved settings, its values on the
  sweeps, and their hash), and that is compared as `run.sha256`; the message names the settings that differ with both
  values. The content of a local catalog is compared too (`inputs.catalog.sha256`), so a catalog replaced under its
  old path is found. Files written before this are compared by their config file's hash: to continue one, or to call it
  finished, pass `--allow-differing run.sha256`. The entry `config_sha` can no longer be named there. The answer-path
  fingerprint of every method moves (the runner records the run); the judges' do not.
- **Two runs with one result file are refused.** Where a swept config named one `output` for several runs, the second
  run took the first one's file for its own. `srbf run` and `srbf status` now name such runs and stop.
- **A run says what stopped it, for every file at once.** Files read with other draws or another selection, and partial
  merges, ended `srbf run` with a traceback at the first of them. They are now collected and listed as the other
  differences are. A started file that holds a problem srbf itself failed is no longer continued: its rows would have to
  be run again anyway. The advice for such a file is to move it aside, since `--no-resume` overwrites the answers it
  does hold.
- **Smaller checks of result files.** `srbf merge --allow-partial` does not replace a file that holds more rows; `srbf
  merge` says when shards do not record how many problems they have, so that their end could not be checked; `srbf
  table` warns of files that do not hold every problem of their run; `srbf analyze` names the shard that holds a problem
  srbf itself failed; and the report of a result file names processes ended by SIGTERM, SIGINT, SIGHUP and SIGXCPU.
- **The candidate store tells the problems of different catalogs apart.** A run over the timing order holds problems of
  many catalogs, whose row numbers repeat. The store files each of its problems under its catalog and its row:
  `load_candidates` maps `(catalog, eval_row_index)` to the candidates for such a run, `rows=` takes the same pairs,
  `CandidateSet.catalog` and `CandidateSet.key` name the problem, and `srbf.candidates.rejudge_candidates` judges each one
  on its own points. A run over one catalog is stored and read by `eval_row_index`.
- **A problem run again without candidates no longer keeps those of the earlier run.** A result file that is run again
  from scratch keeps its candidate store, in which the newest record of a problem counts. A problem that the method
  failed the second time wrote no record, so the first run's candidates stood beside the new row. The run now writes an
  empty record there (`srbf.benchmark.RunRecorder.drop`), and `iter_candidates` gives the problem with no candidates.
- **Draws and protocol must belong together.** A config that still named the draws of an earlier release ran, and its
  results were labelled with the current protocol id. `srbf run` now refuses to start when the draws belong to a release
  of another protocol than the one it would record, and `srbf check` reports it (`srbf run --allow-other-release` runs
  them anyway). `srbf table` put files of one catalog side by side whatever draws and protocol each had. It now refuses
  a catalog whose files differ in either and names them; `--allow-mixed` goes on with a warning. Two renders of one
  catalog that hold the same points, as those of measured data do, count as the same draws.

- **A check that PySR, TiSR and Operon compute what the judge reads (`scripts/check_operator_parity.py`).** It evaluates
  every operator with the method's own evaluator on ordinary, edge and out-of-domain arguments, writes it as the
  method's answers are written, and compares the values with the judge's reading of that text and with NumPy or SciPy.
  It needs the method's environment (`scripts/envs/`).
- **The timing order (`srbf.timing_order`, `scripts/build_timing_order.py`).** The order of the suite's problems
  whose prefixes a budget is timed on, drawn once per release from a recorded seed of the order (it seeds no
  method). Per problem type, every problem gets the key U / w, U uniform on (0, 1] and w its weight in the srbf
  average (`srbf.aggregate.problem_weights`), and the type's order sorts the keys: sequential Poisson sampling
  (Ohlsson 1998), whose first m problems are a sample with inclusion probabilities lambda(m) = min(1, c w), capped
  iteratively to sum to m (`inclusion`). The four types take turns in alphabetical order, a type that runs out
  leaving its turns to the others, so the prefixes 40, 128, 1,024 and 8,192 hold 10, 32, 256 and 2,048 problems of
  each type until the small types are exhausted, and every prefix contains every smaller one. The manifest records
  per type each problem's catalog, row, subset, weight, key and lambda at every prefix, the counts per prefix and
  each catalog's benchmark and size. `check_order` is its gate: it refuses a manifest that is not exactly the
  order of its problems and seed (each check named: the format, every problem once, every type present, each type's
  count in every prefix, the keys, the lambdas, the weights and, given the metadata, the weights against
  `problem_weights`). The script reads the catalogs of a run config strictly (an unreadable catalog or an untyped
  problem is refused), never overwrites an existing manifest and checks one with `--check`. A problem's row is the
  run's (`eval_row_index`); a render that samples its catalog (erbench-oeis, erbench-syneq) holds its problems at
  other rows than the catalog's, so each problem takes the subset and type of the catalog row its render record names
  (`labels_of_rows`). A problem without an index, whose targets have the same value on every point it is scored on, is
  left out and named in the manifest (`without_index` per catalog): no method has an index there, so its time would
  enter no average, while the ladder would count its fit towards the 4 a type needs. Its benchmark's weight still
  counts it, as the index's does. The script reads the targets from the frozen draws and refuses a config without them.
  The keys are U / w, not Rosén's Pareto keys: those depend on the sample size and would break the nesting. The seed is
  fixed before the first build by a stated rule, never chosen by looking at orders: the first 4 bytes, big-endian, of
  the SHA-256 of "srbf timing order " followed by the release's name (below 2^53, so every JSON reader reads it
  exactly). Release 2026-12's seed is 3717154459. The order is built once and never redrawn; a rebuild with another
  seed is a new release of the order, with its reason stated here.
- **The timing ladder times a budget on the timing order (`scripts/run_timing_ladder.py --order FILE`).** A slow budget
  is timed on few problems and a fast one on many. `srbf.timing_order.next_step` is the rule: a budget starts on the
  first 40 problems of the order and moves on to 128, 1,024, 8,192 and all problems while its time is below 64 s, 8 s,
  1 s and 1/8 s; in each prefix a type with fewer than 4 answered fits goes on along its own order, one problem at a
  time, until it has 4 or has run its part of the next prefix. The time is the mean of the types' mean log10 times
  (weights w / lambda within a type, the types' weights between them) over the types with 4 answered fits; a type left
  out is named by the label "timed on k of 4 types", and a budget without any such type has no time. The rule is a
  function of the recorded fits alone, so an interrupted ladder takes the same decisions again from its result file and
  no state is kept beside it. `--at-least RUNG=N` and `--at-least RUNG=TYPE:N` add problems named beforehand, the order's
  first N or a type's first N, where the rule has stopped; all of them make the budget's time, each with its chance of being
  in the larger sample, and later calls keep them. `--leave-out FILE` does not time the problems a CSV file lists (columns
  `catalog`, `row`, `eq_id`; row and eq_id must name the same problem): they keep their place in the order, count like
  problems without an answer, and are named in the budget's mark (`left_out`). `--save-every N` is handed to `srbf run`: a fast budget with
  thousands of problems is done sooner when its result file is written less often. All catalogs of a budget run in one process: starting a method costs seconds each time (a
  median of 8 to 13 s in the result files of two models), and one start per catalog would cost a fast budget more time
  than its fits. The new `data_source.timing_order` reads the frozen draws of many catalogs in the order's sequence
  (`srbf.data_sources.OrderSource`); each row is the one its catalog's own run reads, with the same `eval_row_index`,
  and names its `catalog`. A budget's result file only grows, and a run continues it only when its rows are the run's
  own first rows, read from the same draws; `__meta__['timing_order']` records the order's file, SHA-256 and seed, the
  parts of it that were run and the draws of every catalog. The ladder refuses a config whose catalogs are not the
  order's or do not share one adapter and runner, a file measured on another order or by another srbf, run, worker or
  checkpoint (unless `--allow-differing` names the entry), draws of another protocol's release, and a budget with a row that failed outside the method (`error_class`
  infra). The judges' fingerprints do not move; the answer-path fingerprint of every method does, since every method's
  answer path reaches the data source.
- **The site's times come from the timing order.** `scripts/site_timing.py --order FILE --timed KEY=DIR` reads the
  ladder's result files with the ladder's own rule, so the time on the page is the time the ladder measured: the
  geometric mean over the problems, no longer the arithmetic mean over a fixed sample of 262. A budget the ladder has
  not finished is left out and named, and a file measured on another order is refused. The label of a budget timed on
  fewer than four types travels with its time (`timing_labels` in the release's data) into the tables, the tooltips and
  a line under every chart that has a time axis; a budget without a time shows its label in the time's place. The
  frozen sample's tools are gone: `scripts/freeze_timing_subset.py`, `scripts/timing_readout.py`,
  `configs/timing/timing_subset.json` and the `--data-dir` mode of `scripts/run_timing_ladder.py`. Release 2026-09's
  times were measured with them and keep their note; srbf 0.22 has the scripts. docs/fairness.md describes the order.
- **A Flash-ANSR block's `refine:` mapping.** `refine:` names refiner settings in flash-ansr's own spelling (the
  fields of its `RefineConfig`) and is passed to the worker as written, merged over the fields srbf's keys set
  (`n_restarts`, `refiner_method`, `refine_scope`, ...), so a refiner option srbf has no key for reaches the worker.
  A field named both ways is refused by name, and so is a `refine:` in the evaluation config; a name the
  environment's flash-ansr does not know is refused by that flash-ansr when the worker loads the checkpoint. The
  worker's run record now also keeps the refiner and generation settings as its flash-ansr resolved them
  (`worker.refine`, `worker.generation`, defaults filled in), beside the configuration as written. A block without
  `refine:` sends the refine settings it sent before; no shipped config names one. The judges' fingerprints do not
  move. Of the 19 answer-path fingerprints, the two that reach the Flash-ANSR worker move (`flash_ansr_worker`, and
  `subprocess:flash_ansr`, the same worker under the `subprocess` type: both reach the worker's `info`); the other
  17 do not.
- **`data_source.select`: some problems of a render.** With `draws`, `select: {file, sha256}` reads only the problems a
  CSV file names (columns `catalog`, `catalog_version`, `eq_id`, and an optional `row` that is checked), found by their
  `eq_id`: a render of a capped catalog holds its problems at other positions than their catalog rows, so a row number
  is never read as a position. A run keeps the file's lines of its own catalog and version and reads them in render
  order; shards, `target_size` and resume count positions in the selection, and each row keeps its render
  `eval_row_index`. `__meta__['select']` records the file, its SHA-256, the catalog and version, the number of problems
  and the SHA-256 of their `eq_id` values; `select.sha256` joins the run identity (`srbf.shards.RUN_IDENTITY`), so a
  result file is continued and shards are merged only under the same selection, and a run that would continue a file
  of another selection, or of none, is refused before its first problem. Every refusal names what it found: a missing
  or altered file, a missing column, no `draws`, no line of the run's catalog, another version, an empty, repeated,
  absent or ambiguous `eq_id`, a `row` that differs from the render's. A run without `select` reads and records as
  before. The judges' fingerprints do not move (no module either judge reaches changed); the answer-path fingerprint of
  every method moves, since every method's answer path reaches the data source.
- **The best known front: a reference for the headline index.** `srbf.headline.best_known_front(members, l_lo=,
  l_hi=, y_validation=, y_fit=)` builds a pseudo method on one problem from the methods' runs there
  (`Run(budget, time, bits, fvu_val, fvu_fit)`, the oracle's among them where the problem has a true formula). It has a
  measurement at every time at which a method has one, and its candidates at that time are the union of every method's
  last measurement by then; it returns those times and the union's front area at each. `best_known_index` is its time
  index, computed as a method's. It is relative, the best the methods have found together, and at every measurement of a
  method at least as high as the method. `difference_over_problems(a, b)` averages paired per-problem differences,
  paired by problem key, with the 95 % interval of `average_over_problems`; a method's gap to the best known front is
  `difference_over_problems(best_known, method)`. The docs page "The headline index" gains "The best known front" and
  "Reading the index": 1 is the corner of the box, and a method is read against other methods and the best known
  front.
- **Draw acceptance can run its longest problems first.** `scripts/accept_frozen_draws.py --longest-first JOURNAL...`
  (`accept_draws(..., longest_first=journal_seconds(journals))`) orders the plan by each problem's journaled oracle
  seconds in an earlier run, longest first (problems without a time lead, then catalog order), before it is cut into
  shards, so the long chains start at once instead of ending a run. The order is named in each shard's journal header
  (`plan_order: longest-first:<digest>`); a resume under another order, or none, is refused, and the merge reads shards
  of any order. The layout changes no verdict: an attempt draws from its problem's own seed and a restart from
  (seed, restart), never from a shard, worker or position, so a plain run and a sorted run in two shards judge every
  attempt alike (a test runs the real oracle both ways). The 1000-CPU-second cap is the one exception, as before: an
  attempt that reaches it stops at whatever restart the machine's CPU seconds allow, so any two runs may stop it at
  different restarts (docs/benchmarks.md).
- **Flash-ANSR runs record whether the QK-norms ran fused.** The Flash-ANSR worker records
  `inference_fused_qk_norm` in its `info` and in every row, next to `inference_precision`: flash-ansr's
  `fused_qk_norm` as the model ran (`True`, `False`; `None` for a model without QK-norm or a flash-ansr without the
  switch, such as the T8 environment's 0.19.1). bf16 draws differ across the switch, as across the precision, so
  rows with different values are never compared as one run. srbf has no check that keeps precisions apart in a
  table or an aggregate; a merge requires the shards' flash-ansr version, weights and config to agree.
- **Flash-ANSR v23 and v7 ship as workers.** `worker: flash_ansr_v23` runs the ICML 2026 paper's model
  (`psaegert/flash-ansr-v23.0-120M`) on the paper's stack, flash-ansr 0.4.5 with SimpliPy 0.2.12 and the
  checkpoint's engine; `worker: flash_ansr_v7` runs the master's thesis's model (`psaegert/flash-ansr-v7.0`) on
  the thesis's code. Each comes with an environment recipe and build script under `scripts/envs/`, a pinned
  checkpoint in `src/srbf/models.json`, a FastSRB scaling config and a release config. v23's constant fits run in
  one process per CPU the worker may run on (`refiner_workers: all`), v7's torch on every such CPU
  (`threads: all`), each with BLAS on one thread; every row records the processes and threads
  ([Flash-ANSR v23](docs/models.md#flash-ansr-v23), [Flash-ANSR v7](docs/models.md#flash-ansr-v7)). Neither
  worker sets a seed (docs/models.md, Repeatability: neither repeats unseeded). The worker used for v7's run on
  2026-12-07 seeded Python's, numpy's and torch's generators once before loading the model;
  the shipped worker seeds nothing, so its fits start from fresh entropy where that run started from a fixed seed.
- **A release's board runs from configs in the repository.** `scripts/make_scaling_configs.py --draws DIR` writes
  `configs/evaluation/release-2026-12/<method>.yaml` for every shipped method: one experiment per catalog of both renders
  of Release 2026-12 (13,196 formula problems in 88 catalogs, 1,065 data problems in 91), each reading its render's
  frozen draws, pinned by the manifest's SHA-256 (the script refuses a manifest the release does not pin), with the
  method's scaling config as its ladder and options and the board's keys (PySR's launcher, TiSR's library path and
  start-up timeout, PySR's `threads: all`). A method has one config for every placement: each multi-threaded method
  runs with `threads: all`, the CPUs its fit may run on, which every row records, so the timing machine gives a fit all
  32 and a packed lane on a cluster node its own CPUs from the same file. Every path is under `{{ROOT}}`, so a cluster
  job and the timing machine run the same bytes and lay out only their root. tests/test_release_configs.py fails when a config differs from what the script writes, reads another render or
  names a path outside the root; the schema gate of the shipped configs (tests/test_eval/test_scaling_configs.py) takes a
  release config's catalogs as source files under the root, read with draws a release pins. A new render is a pin change in `srbf.releases` and a rerun of the script. The request
  replay (`srbf.request_replay.worker_blocks`) reads the newest release's board configs first, then every other config
  by path, so each method is replayed with the block its board runs, not with an older panel config's (Bingo, PySR,
  TiSR).
- **YAML configs load with libyaml where PyYAML has it.** `!sweep` is registered on `yaml.CSafeLoader` too, and the
  frozen set reads configs with it: the same objects as `yaml.safe_load`, ten times faster on the release configs.

- **A protocol freezes what its results depend on, and a test holds it.** `srbf.answer_path` fingerprints each shipped
  method's answer path: the runner, the adapter of its `model_adapter.type` with that type's registry entry, and the
  worker with its runner, followed definition by definition through srbf's modules. Adding a method moves no other
  method's fingerprint (tests/test_answer_path.py shows it on a dummy adapter), and editing a method's adapter, builder
  or worker moves that method alone. The run's labels (provenance, the judge's identity record) are left out, so a
  version bump moves nothing. `scripts/freeze_paths.py` writes a dev id's frozen set into `srbf.frozen_paths`: every
  method's fingerprint, both judges' sources, the draw pins of every release, and the locks, configs and
  timing-ladder scripts of the checkout. A config is frozen by its rungs (each fully resolved run): an added rung passes,
  a changed or dropped rung or any other changed key does not. tests/test_frozen_paths.py fails when anything moves under
  the current dev id, and when a release from 0.23.0 on or a published protocol has no frozen set; a new method, lock or
  rung is new, not moved. The script refuses to write a set without the runner's and the in-process methods' locks, or
  while a shipped config names a method no fingerprint covers. The set also holds each worker method's request replay
  (`srbf.request_replay`): the method's adapter, built from its first shipped rung, runs three fixed problems against a
  recording worker, and the digest covers the requests the worker received, the records srbf stored from its fixed
  answer, and the candidates as the run's judge stored them. The answer has a fraction, powers, a unary inside a unary,
  a division and a negative constant, so a library that changes how srbf hands over a problem or reads, prices or
  judges an answer moves the methods it touches. Every version from 0.23.0 on that is not a `.devN` (a post release, a release candidate) needs its frozen
  set. Nothing is frozen yet: the first set is written when 0.23.0 is tagged.

- **The answer replay runs the methods themselves on a fixed few problems.** `scripts/answer_replay.py config` turns a
  release's run configs into replay configs (the release's committed subset of experiments,
  `configs/answer_replay/2026-12.txt`: 15 formula and 15 data catalogs picked by `pick`'s rule, each at its first
  rung on its first four problems, with the release's draws, environments and options; results and logs redirected); `collect` reads each row's answer (as written, as
  read, whether there is one, its error class) with the processors and GPUs it ran on; `probe` turns two runs of the
  same code into the frozen set's `answers` group (a digest per method, or `unrepeatable`), which
  `scripts/freeze_paths.py --answers` writes, naming the unrepeatable methods in the set
  (`srbf.frozen_paths.UNREPEATABLE`) and on its output, since only the fingerprint and the request replay hold them; `check` fails when a later candidate's answers moved or a frozen method
  is missing, and names the rows that moved (`srbf.answer_replay`, [Benchmarks](docs/benchmarks.md)).

- **Every checkpoint a shipped config loads is pinned, file by file.** `src/srbf/models.json` gives each checkpoint's
  source, the commit to download it at, and the SHA-256 of each of its files: the T8 checkpoints (3M, 20M, 120M), two
  earlier Flash-ANSR checkpoints, NeSymReS's 100M and E2E's `model1.pt`. A `model_adapter` block names its checkpoint as `model` (a
  pin of the table, or an inline `{files: {<file>: <sha256>}}`); the adapter checks every pinned file before the model
  loads (before the worker starts, before NeSymReS is imported, before E2E's file is unpickled) and stops the run when
  one is missing or differs (`srbf.model_pins`). NeSymReS and E2E default to their published checkpoint; every
  shipped config names its pin, `scripts/freeze_paths.py` refuses one that does not, and a run records the pin and the
  hashes it read in `__meta__["checkpoint"]`. The frozen set holds the table as its `models` group, so a pin changed
  after a release fails the gate and a checkpoint added is new. The table is data, so pinning another checkpoint moves
  no method's fingerprint ([Pinned checkpoints](docs/models.md#pinned-checkpoints)).

- **srbf's own environments are built from locks too: the runner, and the runner with E2E or with NeSymReS.**
  `scripts/envs/build_runner_env.sh PREFIX [runner|e2e|nesymres]` installs `srbf-runner-requirements.txt`,
  `e2e-requirements.txt` or `nesymres-requirements.txt` without resolving anything, srbf from the checkout, and E2E's or
  NeSymReS's code from its repository at its commit, patched and installed without its dependencies (E2E also the
  authors' `sympytorch` fork at `cb4cd0f`). It then runs pip check, `check_lock.py` and an import of the method, and
  stops at any step that fails. The three locks share the Flash-ANSR lock's torch build (torch 2.14.1, its CUDA 13.0
  wheel from PyPI), so every GPU environment runs one torch. They pin SimpliPy 0.16.3 and symbolic-data 0.22.0, the
  versions srbf's fits are tested and its results judged with. docs/models.md installs E2E and NeSymReS with the script;
  `scripts/freeze_paths.py` requires the three locks. `scripts/envs/freeze_lock.py` pins setuptools and wheel like any
  package when they are installed and leaves out pip alone: torch requires setuptools, which a virtual environment of
  Python 3.12 or newer lacks, so a lock without it fails the build's pip check.

- **The runner environments follow their checkout.** `scripts/envs/build_runner_env.sh` installs srbf with
  `scripts/envs/install_srbf.sh PYTHON`: a link to the checkout, so the environment runs the commit the checkout stands
  on, and every result file names it. The script stops when the environment takes srbf from anywhere else. In a source
  archive, which holds no commit, it installs srbf and says that results will name none; `--need-commit`, which both
  scripts take as their first argument, makes that an error.

- **Every method environment is built from a lock, and the build checks that it got the lock.** Each build script
  installs an exact package list without resolving anything and then compares the environment with it
  (`scripts/envs/check_lock.py`: a package missing, one extra, or one at another version fails the build).
  - New locks: Operon (`operon-requirements.txt`, Python 3.12, pyoperon 0.6.1; `build_operon_env.sh`) and PySR
    (`pysr-requirements.txt`, Python 3.13, pysr 2.3.0, with the Julia project `scripts/envs/pysr/`: Julia 1.12.7,
    SymbolicRegression.jl 2.4.0 and every Julia package at the version its Manifest records; `build_pysr_env.sh`,
    which also checks that the Manifest is unchanged after juliacall's first import). docs/models.md installs both
    with their build scripts; a PySR config names `envs/pysr/python`.
  - GP-GOMEA's conda packages come from an explicit list (`gpgomea-conda-linux-64.txt`, the 77 packages of the
    2026-12 board's environment, each with its md5). The build resolved them from top-level pins, so two builds
    could differ in every package the pins leave open.
  - The conda builds (Bingo, DSO, GP-GOMEA) compare the environment's conda packages with their explicit list; the
    pip builds (Flash-ANSR, QLattice, RILS-ROLS, TiSR, and the pip part of Bingo and DSO) run the lock check. TiSR
    installs its seven pins with `--no-deps`.
  - E2E and NeSymReS are cloned at a commit (E2E `c4144c9`, 2022-11-13; NeSymReS `92d7c46`, 2021-08-08), and
    `patch_symbolicregression.py` installs the authors' `sympytorch` fork at commit `cb4cd0f` instead of its newest
    commit. A test checks that every clone in docs/models.md and in the build scripts names a full commit.

- **uDSR\* sets its BLAS and OpenMP threads itself.** The DSO worker's option `blas_threads` (an int, or null for
  BLAS and OpenMP as the environment set them, the default) sets the threads of numpy's and scipy's OpenBLAS, and of
  every OpenMP library DSO loads, in the worker and every fit: `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and
  `MKL_NUM_THREADS` before DSO loads its libraries, and the OpenBLAS numpy loaded before the options arrive, at run
  time. uDSR\*'s LINEAR token fits by least squares, whose sums BLAS splits by thread, so the thread count changed
  uDSR\*'s answers from one machine to another; its config sets 1. DSR's answers do not depend on it. Every row
  records the setting and the threads each OpenBLAS had when the fit started (`blas_threads`, `blas_threads_in_use`
  in `extra`).

- **A result file names the processor it ran on.** The libraries a method calls can pick their kernels by processor
  (OpenBLAS does), so a method's answers can depend on it. `__meta__.system.cpu_model` is the processor's model name
  (Linux's `/proc/cpuinfo`, else `platform.processor()`, else null). The DSO worker also records, per row and in its
  info, the kernel family each OpenBLAS it loaded picked for the processor (`blas_architecture` in `extra`, from
  OpenBLAS's `get_corename`, such as `Haswell` or `Zen`). Both are labels: a run's identity leaves them out, so a file
  continues on another processor.

- **Why a problem has no answer, and the whole message.** Every row carries `error_class`: `method` (the method
  failed the problem: its own error, its worker's crash or out-of-memory, an answer srbf could not read), `timeout`
  (out of time, or hung twice), `infra` (the method never got to answer: a worker that could not be started again, a
  config that cannot pick an answer from candidates, an exception escaping one of srbf's own adapters, a
  worker's `candidate_extras` that cannot be matched to its candidates), or empty with an answer and for a
  placeholder. A NeSymReS answer complex at some points is answered: it is NaN where its imaginary part is not 0 and
  its real part where it is exactly 0, and it is judged as it is (its non-finite points make it a miss under the rule
  for non-finite predictions); a complex numpy array lost its imaginary parts without a word before. `infra` rows are srbf's, not the method's misses. A run (a unit of a campaign) with any is rerun
  whole, its old result file moved aside first; srbf has no mode that retries single rows. `error_detail` holds the whole traceback of every exception an adapter catches, srbf's
  in-process adapters and the benchmark loop included (they kept only its message), next to the worker's full
  message it already held. `srbf.benchmark.record_error_class` sets the field; an unknown class raises.
- **Every row says which input columns the method read.** `n_inputs` (the problem's columns), `inputs_used` (the
  indices the method read), `n_inputs_used` and `inputs_cut_by` (`method`, `srbf`, or empty when it read every
  column). A method with its own rule for wide problems applies it and says so: E2E's selection of ten columns
  (recorded from E2E's `top_k_features`), a Flash-ANSR worker's encoder width, srbf's baselines' pool width. A
  method without one that would fail on more columns is handed the first ones by srbf: NeSymReS reads its
  checkpoint's three, TiSR the first 127 (its variable index is an 8-bit integer), and their rows say
  `inputs_cut_by: srbf`, also when the fit then fails. A worker reports its columns in `extra` (`inputs_used` and
  `inputs_cut_by`); one that chooses its columns without naming them reports only `n_inputs_used`, and its row
  leaves `inputs_used` empty (RILS-ROLS keeps 200 of a wider problem's columns). One that reports
  nothing on a problem it answered had every column read. A report naming columns the problem lacks, a cut by srbf
  with only a count, or an unknown `inputs_cut_by`, raises (owner ruling 2026-12-06).
- **What a method knows about each candidate is stored with it.** A worker may return `candidate_extras` beside
  `candidates`: a name to one JSON value per candidate (the log-probability a model gave it, its own score, how often
  it was sampled). The runner and the subprocess adapter keep them aligned with the candidates they keep (the values
  of an entry without a string leave with it; the answer srbf adds has none), and the candidate log stores them as
  given, one JSON text per value; `CandidateSet.extras` reads them back and `srbf rejudge` keeps them. An in-process
  adapter puts them in its record as `candidate_extras`. Values that cannot be matched to their candidates (a list of
  another length) fail the problem with the reason, as `infra` (the worker's code, not the method), in the runner and
  in the subprocess adapter alike. This replaces 0.22's opt-in ledger of the in-process Flash-ANSR
  adapter (`candidate_store_dir`) for every method.
- **`srbf.fit`: srbf's own constant fitter**, after flash-ansr 0.20.1's candidate path (tag `v0.20.1`): which literals a
  fit may move, the restart search (seven optimizers, four kinds of starting-value noise), the canonical form and the
  refit of a merged one, the MDL price, the score and the two-part code's order, the constant ladder and the typed-span
  duplicate. Where the two differ is listed in docs/models.md (section on the oracle) and under "Changed" below.
  `tests/test_fit_fixtures.py` checks the fitter against recorded fits of Release 2026-12's formula problems
  (`scripts/make_fitter_fixtures.py`): the same draws bit for bit, the same results to 1e-12. A change that moves an
  answer fails there and is recorded anew on purpose. Each seeded stage draws from its own `numpy.random.RandomState`,
  seeded as flash-ansr seeds numpy's global stream, so a seeded fit no longer touches the global stream. A
  starting-value noise that is neither a known name nor None raises `ValueError`. The fitter ranks the spellings of a
  fit by SimpliPy's certified price of their canonical form, through `srbf.pricing.fitter_ranking_price`; the judge's
  price stays `srbf.pricing.price_bits`. Below the fitter's own floor the fixtures compare values as equal (an FVU at
  most float64's epsilon; a loss at most epsilon times the target's variance, with its covariance): the fitter reads
  none of them, and they differ between CPUs.
- **The Flash-ANSR worker environment, pinned and checked.** `scripts/envs/flash-ansr-0.19.1-requirements.txt` pins
  the environment srbf runs the T8 checkpoints in (flash-ansr 0.19.1, torch 2.14.1, Python 3.13; SimpliPy 0.14.8,
  the security release of the 0.14 line), every package at its exact version; `scripts/envs/build_flash_ansr_env.sh PREFIX [VERSION]` installs a recipe
  without resolving anything and checks it. `scripts/smoke_worker_env.sh PREFIX` is the manual smoke of the worker and
  its environment: it builds the environment, fetches T8-3M at a pinned revision and checks its weights' SHA-256, runs
  the worker's tests inside the environment and the checkpoint through srbf's subprocess adapter. No CI job builds a
  worker environment (docs/adapters.md). docs/models.md lists the T8 checkpoints with their pinned revisions.
- **Release 2026-12 holds its data problems: the data part** (`srbf.releases.Part`, under the release's protocol 2026-12.dev_1). The
  release was published with the draws of its 88 formula catalogs alone (13,196 problems): its 1,065 data, stored and
  pinned-point problems in 91 catalogs had no frozen draws, all 314 of its measured problems among them, so a run on
  the release covered three of its four problem types. Their draws are rendered with the same tools and settings as
  the formula render, in their own render (`manifest.json` SHA-256 `14548e11…`, folder `draws/2026-12-data`), so the
  formula render keeps its pins and every result run on it keeps its release; data, stored and pinned-point problems
  are not checked by the acceptance, so the part has no acceptance document. `Release.parts` lists a release's
  renders beside its first, `Release.problem_types` the problems of each type over all of them (2026-12: 10,164
  synthetic, 3,087 scientific, 696 handcrafted, 314 measured), and `release_of` answers for the manifest of any of
  them (`part_of` names the part). The published `release.json` of the formula render keeps its bytes; a part's folder
  holds its own record (`part_record`).
- **`scripts/check_release_complete.py`** checks that a release's renders hold every problem the release records, by
  type, each drawn once, with every file as its manifest records, and exits 1 on any gap. Every check made when the
  formula render was published (its hashes, a second render byte for byte) passed without comparing the render with
  the release; on that render alone this check reports the 1,065 missing problems and the empty measured type.
- **`scripts/publish_frozen_draws.py --part NAME`** publishes a part of a release: without `--attempts` when the part
  has none, its catalogs' sources read from the built data catalogs (`--data-catalogs`, symbolic-data's
  `build/data-catalogs`, hosted on Hugging Face only), its draws routed to the main, share-alike and restricted
  repositories by the license pass. A catalog the license pass clears member by member goes to the main repository
  when symbolic-data's member check finds only cleared members in it (it was refused before), and every problem of a
  restricted catalog must carry its terms and statement.
- **A result file names the worker's code, its packages and the config's text.** The runner reports the SHA-256 of
  the worker's source file (`__meta__["worker"]["worker_sha256"]`) and the version of every package installed in its
  interpreter (`packages`; a listing that fails is named in `packages_error`); `__meta__["config_text"]` keeps the
  config's text next to its hash. `worker.worker_sha256` is part of a run's identity: shards of a changed worker
  script do not merge, and a run does not continue a file a changed worker script wrote, unless `--allow-differing
  worker.worker_sha256` names it (`srbf merge`, `srbf run`). A file written before this change records no hash, so
  continuing it with a worker needs the same allowance.
- **Protocol ids** (`srbf.releases`). Every change a result can depend on (the draws and their acceptance, the judge's
  engine and metric definitions, the run rules) moves the dev id `YYYY-MM.dev_N`, `srbf.releases.PROTOCOL_DEV`, dated
  by the calendar month of the change; a refactor, the docs or one method's adapter do not. Once a dev id has proven
  stable it is published as "Protocol YYYY-MM.x" (`srbf.releases.PROTOCOLS`, checked against the scheme on import),
  and results are published only for runs under a published protocol. Every run records `protocol_dev` and
  `protocol` (None until published) in its provenance, and the run banner shows them. `Release` gains `dev` and
  `format_version`, and its `protocol` is its dev's public id. Release 2026-12 is 2026-12.dev_1, not yet published
  under a public id; its `release.json` keeps its bytes (a test pins its SHA-256).

### Changed

- **A time limit's signal repeats until the limit has taken effect** (`srbf.time_limit.run_within`). The judge's 300 s
  for one candidate and the 1,000 CPU seconds of an acceptance attempt end the work with an exception that a signal
  handler raises. Python can lose such an exception, CPython 3.12 and 3.13 for instance one that arrives while an
  `int("x")` fails. The signal comes again every second until the call has been left, however many were lost, and the
  reason stored (`judging it took longer than 300 s`, the kind `time`) does not depend on which one it was. Limits can
  lie inside one another: each ends its own call only. The length of both limits stands. The QLattice worker's
  `max_time` repeats its signal in the same way. The candidate judge's fingerprint and the answer-path fingerprint of
  every method move; the table's judge does not.
- **A DSR or uDSR\* fit ends with its search.** The worker calls DSO's iteration itself and leaves out the two steps that DSO's
  `train_one_step` adds for its log directory, which a worker has none of: a checkpoint every 23 hours, which raises
  without that directory, and the summary at the end, for which SymPy reads the answer. SymPy can take hours and many
  gigabytes to read a short expression. The answer srbf records is DSO's token sequence and needs neither step, and
  `fit_time` covers the search and the choice of the candidates. The answer-path fingerprints of DSR and uDSR\* move.
- **The tree edit distance of long formulas takes seconds.** srbf computes `zss_edit_distance` itself (`srbf.metrics.zss`):
  Zhang and Shasha's recurrence for many subtrees at a time, with the costs of the `zss` package, and every value is that
  package's. Two formulas of 90 tokens take 0.1 s on one processor, and Release 2026-12's longest formula (2,871 tokens)
  against another of its length about 8 s. Both judges' fingerprints move; no value does.
- **`srbf table` judges a result file in parts of 64 problems.** `--stall-timeout` counts from the start of a part, so a file
  may take as long as it needs while its problems get done. A part that does not finish in time, or whose worker dies, is
  judged again problem by problem. A problem that does not finish alone either, or that raises an error, is left out alone,
  and the command names its file, row and eq_id. Each finished part is stored, for its file and judge, and the next call
  with the same `--cache` judges what is missing. The table judge's fingerprint moves; no value does.
- **`srbf table` ends with exit code 1 when anything is missing from the table,** a file that cannot be read included. Its last
  lines say how many problems are missing, for which reason and for which method.
- **A table that lacks problems does not get the name asked for.** `srbf table -o table.csv` writes it to
  `table.csv.incomplete`, so nothing that reads `table.csv` averages over fewer problems unnoticed. A `table.csv` from an
  earlier call stays as it is, and the last line names it with its date. `--allow-missing` writes the table to `table.csv` all
  the same; the exit code stays 1.
- **No fit is ended for being slow.** Every limit of time per fit that srbf sets is now 24 hours: PySR's, Operon's
  (which had none), TiSR's, DSR's and uDSR\*'s own limits, where the method returns its best formula so far. srbf's
  `timeout` lies an hour above them and is the default for every worker. A fit ends earlier for one reason only: its
  processes do less than 1 CPU second of work in 10 minutes. It is then tried once more. This rule holds for every
  worker. A fit that takes far longer than the run's other fits is reported with a warning and goes on. The configs
  don't set `timeout`, `hang_after_idle_s`, `hang_overdue_factor` and `hang_overdue_floor_s`, and `null` takes a limit
  away. Four methods have a shorter limit of their own: GP-GOMEA (7,200 s), QLattice and RILS-ROLS (3,600 s) and Bingo
  (3,500 s). PySR's `timeout_in_seconds` defaults to 24 hours instead of 60 seconds. A fit that a limit would have ended
  can now have an answer; every other fit's answer is the same. The answer-path fingerprint of every method that runs in
  a worker moves.
- **The judge spends up to 5 minutes on one candidate, instead of 10 seconds.** A candidate usually takes half a millisecond;
  the limit is there for one that would never finish, and a slow machine must not decide it. The fingerprint of the judge
  of candidates moves, and with it the answer-path fingerprint of every method; the table judge's does not.
- **A variable the problem does not have carries a name of its own.** A trained model can write any of its variables on a
  problem with fewer columns. srbf numbers such a variable after the problem's columns, for every method alike: the
  fifth variable of Flash-ANSR (T8, v23 and v7), E2E, NeSymReS or a sampling baseline is `x5` on a problem with two
  columns, and `x8` where the two columns are called `x1` and `x5`, so that it never carries a column's name. The
  v23 and v7 workers write the variable into the formula and no number in its place. The judge reads and prices a
  candidate of E2E or NeSymReS that names one. A baseline's answer and candidates name the problem's columns as the
  ground truth does, also where these are not numbered from 1 on. A worker gets the names from
  `srbf_worker_helpers.variable_names`
  ([Variables the problem does not have](docs/adapters.md#variables-the-problem-does-not-have)). The fingerprints of both
  judges and of every method move.
- **A problem the method has not worked on gets no row.** When a worker cannot be started again, or has crashed or timed out
  more than `max_restarts` times in a row, the run stops with an error, saves its rows and leaves the other problems open;
  the same command continues with them. The run also stops when someone outside asks the method's process to stop
  (SIGTERM, SIGINT, SIGHUP) while srbf goes on, and that problem stays open too. In Python these are
  `srbf.process_death.MethodUnavailable` and `WorkerStopped`. No answer and no label changes; the answer-path fingerprint
  of every method moves, no judge fingerprint does.
- **Each shard writes its own worker log and hang log.** With `--shard K/N` the paths of `worker_log` and `hang_log` carry
  the shard in their names, as the result file does (`choices_8.worker.shard-0-of-4.log`), so that no two shards write into
  one file. What a run records of its configuration, and with it the merge, does not change.
- **A change of the averages or the index judges no result again.** The table judge took one short function from
  `srbf.headline` (`front_area_split`, the points a front area is measured on), and with it the whole module, the averages
  and the timing order became part of both judges. A change to an interval therefore moved both judges' fingerprints, and
  every result file and candidate store counted as judged by another judge. The function now stands in
  `srbf.metrics.numeric` beside the FVU; `srbf.headline` still offers it. Both judges' fingerprints move once with this
  change, and what they compute stays. No answer-path fingerprint moves.
- **`max_restarts` is 100 unless a config sets it (before: 1).** It is the number of crashes or timeouts in a row after
  which a run gives the worker up and records every remaining problem as `error_class: infra`, and with it the run as to
  be run again. With 1, two hard problems next to each other were enough. The shipped release and scaling configs already
  set 100, so nothing changes for them; a config that sets nothing now tries every problem. A method that crashes often
  can therefore take longer before it is given up: up to 101 crashes in a row, each followed by a new start of the
  worker. Set `max_restarts` lower for a method whose start is slow, or `runner.check_failures: true`, which stops the
  run after three failures in a row when the method fails its warm-up problem too. The error of a problem that was not
  tried now says that the worker was given up, after how many crashes, and names the setting.
- **PySR, TiSR and Operon search over the operators of the families that cover the benchmarks.** srbf groups its
  judge's operators into families (`src/srbf/worker/srbf_worker_operators.py`; docs/models.md, "The operators a method
  searches over"). PySR and TiSR, which take any function as an operator, gain `max min erf erfc harmonic besselj
  bessely besseli besselk` and lose `asinh acosh atanh`, a family no formula of the suite uses. Operon, whose operators
  are chosen from a built-in list, gains its maximum, minimum, square and `log(x + 1)` and loses none. `harmonic` and
  the Bessel functions are defined in Julia as the judge evaluates them and return NaN outside their domain, since an
  error would end a search. They call the library SpecialFunctions.jl loads, which both environments hold already: no
  lock changes. TiSR's constant fits get their derivatives, a Bessel function's order included. The answer-path
  fingerprints of `pysr`, `subprocess:pysr`, `subprocess:tisr` and `subprocess:operon` move; the other methods' and the
  judges' do not.
- **The headline index is weighted as every srbf average, and its interval counts the budget times' error** (ruled
  2026-12-21). `srbf.headline.average_over_problems` and `difference_over_problems` take each problem's benchmark,
  subset and problem type (`benchmarks=`, `subsets=`, `types=`, required keywords; `q=` and `split=` as in
  `srbf.aggregate.average`) and average through `srbf.aggregate.average`: each benchmark weighs the square root of its
  number of problems, the four problem types a quarter each, a benchmark split across types in proportion. Before,
  every catalog was a benchmark of its own and the types were ignored. `difference_over_problems` takes its metadata
  keyed by problem (`{catalog: {problem: label}}`).
  - **The budget time is read off the timing order.** `Measurements(budgets, areas, timing, order, method)` holds one
    `Timed(fits, sample)` per budget: the seconds of the problems it was timed on and the sample they are, as the timing
    ladder records it (`srbf.timing_order.BudgetTime`). `budget_times(measurements, ...)` gives each budget's time: the
    mean of the types' times at the types' weights, a type's time the mean log10 time of its answered fits weighted by
    v / lambda, the problem's weight in the average over its inclusion probability. It is recomputed from the fits and
    must be a sample of the order: a fit outside the sample, a missing one or a problem the order does not know is
    refused. `budget_time(times, weights)` is the weighted geometric mean of given times (the weights are required). A
    problem whose index is undefined does not enter the time.
  - **Failed fits leave the budget time.** This corrects docs/headline.md, which since 2026-11-26 said "failed runs
    included". That sentence contradicted the rule srbf's times have followed since 2026-09-18, that failures do not
    count towards the time (docs/fairness.md, "How time is measured"). The page and `budget_times` now follow the rule;
    it is a correction, not a new rule.
  - **The interval.** `index_over_problems(measurements, ...)` averages a method's time indices and counts the error of
    its budget times by two-phase linearisation: each problem's index is replaced by the pseudo-value
    z_p = I_p + sum_b G_b (W_t / W_b) a_bt (log10 t_pb - mu_bt) / (lambda_p D_bt), over the budgets the problem was timed
    on and answered. G_b is the average's derivative with respect to budget b's log10 time (`time_index_gradient`, exact
    for the piecewise-linear curve), mu_bt the type's time, D_bt the sum of v / lambda over its k answered fits, W_t and
    W_b the weights of the type and of the types that count, and a_bt = sqrt(k (N_t - 1) / ((k - 1) N_t)), 1 where all N_t
    problems of the type were timed. The order samples within the types, so the types are the only fixed centres. The
    pseudo-values go through the same average, strata and degrees of freedom. The corrections sum to 0, so the index does
    not move. On 100 problems with one budget, area 60 % and a run time of 0.1 s or 10 s, an interval without the times'
    error has width 0 and covers the true 30 % in 7.96 % of samples; this one covers it in 94.3 %, with the delta method's
    half-width exactly. A simulation of suites drawn anew guards the coverage (`tests/test_eval/test_index_coverage.py`).
    `index_difference(a, b, ...)` pairs two methods' pseudo-values, each with its own times. Which budgets count is
    held fixed; the best known front's interval does not count the time error yet, so a method's gap to it counts no
    time error on either side. `srbf.aggregate.problem_weights` gives each problem its weight in
    `average(kind="mean")`, and an `Average` carries its standard error and degrees of freedom (`se`, `df`).
  - **A budget that is hard to time says so.** A type with fewer than 4 answered fits at a budget is left out of its
    time, and the time and the index carry the note "timed on k of 4 types" (`Index.label`). A budget where no type has
    4 has no time, and the method then has an `IncompleteIndex` ("incomplete: budget b could not be timed, too few
    answered fits"), which holds no number.
  - **Typed problems lacking one of the four types are refused** by every headline average, as `srbf analyze` refuses
    them (`IncompleteTypes`, now defined in `srbf.aggregate` and still importable from `srbf.analysis`), unless
    `partial=True`.
  - Both judges' fingerprints move: they reach `srbf.headline` and, through it, `srbf.aggregate`. Stored results are
    re-judged when read. No answer path moves.

- **The docs give the square root its own argument and a test of it.** docs/averaging.md (Why the square root) derives
  the power 1/2. With weights \(n_b^q\) a benchmark adds a share \(n_b^{2q-1}\sigma_b^2\) of the average's variance,
  and that share is the same for every benchmark of equal spread only at \(q = 1/2\). On the public 2026-09 results the
  equal-share power is 0.46 (median over 383 fits). A test fixed before it was run (`scripts/averaging_power_sweep.py`,
  seed 20261217, 21 powers on 210 cells each) found that the four-type average narrowly misses one of its three
  criteria at 1/2: 2 of 210 cells fall below the floor by more than two Monte Carlo standard errors, at 92.80 % and
  92.85 %, where 92.87 % would pass. The average without types passes. srbf keeps 1/2 (ruled on 2026-12-19); choosing
  the power the test passes would choose by the test. The page no longer says that the square root is "the most even
  weighting whose intervals hold" or the standard power allocation of survey design: by its own table the earlier
  sweep's 0.5 fell short of that sweep's criterion (a), and Bankier (1988) leaves the power open. No average changes.
- **A canonical form keeps its fitted values adjustable.** srbf's fitter (`srbf.fit`) wrote the fitted values of a form
  fitted under `refine_scope='placeholders'` as fixed numbers when the form simplified after the fit: every literal of
  the realized form is a number, so no `<constant>` was left to keep. Every re-spelling of the constant ladder is fitted
  under that scope, so its canonical form could come out with fitted values frozen. Under `'placeholders'` the canonical
  form now keeps as a slot every fittable literal that holds a fitted value, alone or merged with a value the expression
  wrote. A value the expression or the ladder wrote stays written, also where the canonical form spells it otherwise:
  its negative, reciprocal or negative reciprocal within 1e-12 is read as written (`* 0.5 x1` becomes `/ x1 2`, `+ x1
  -3` becomes `- x1 3`). The rule has two limits, both documented and tested: a fitted value that equals one of those
  four values of a written one is read as written, and a literal merged from written values only matches none of them
  and is read as fitted (on SimpliPy 0.15 a fraction is two literals, so a fraction the ladder wrote can fold into such
  a literal; on SimpliPy 0.16 it is one token). The realized expression, the FVU, the price, the constant count, the
  score and the order of the candidates do not change; a candidate's `expression` holds the slots and its `constants`
  their values. The judges' fingerprints do not move; of the 19 answer-path fingerprints, the `oracle` one moves and the
  other 18 do not.

- **A Flash-ANSR worker is handed an `emission` only when its block names one.** The `flash_ansr_worker` adapter
  used to add `emission: fittable` to the sampling options of every softmax block without the key; it now forwards
  the key only when the block names it, and a block without it leaves the installed flash-ansr's own default in
  force, which is `fittable` in flash-ansr 0.17 to 0.20, so a run on those versions samples as before. A
  flash-ansr that no longer has the option, and refuses it by name, now loads. `emission: null` names no format
  either: it sends nothing (it used to send the string `'None'`). Every shipped config names its
  emission, so every shipped run sends the options it sent before (a test checks each). The judges' fingerprints
  do not move; of the 19 answer-path fingerprints, the `flash_ansr_worker` one moves (its path reaches
  `srbf.config.flash_ansr_settings`) and the other 18 do not.
- **A release after Release 2026-12 is tagged by its dev id.** `srbf.releases` keys and tags a release by the dev id
  its draws were accepted and rendered under (`RELEASES["2026-12.dev_2"]`, tag `2026-12.dev_2`) and names it by that
  id until it is published; a published release's name carries its public id (`PROTOCOLS`) and its folders are
  `draws/<public id>` (a part's `draws/<public id>-<part>`). Before publication the record names no folder, and
  `scripts/publish_frozen_draws.py` refuses a release without its public id, release day and folders, which
  are set together (for a part, its own folders). Two releases never
  share a dev id, so the suffix for a second release in one month (`2026-12b`) is gone. Release 2026-12, published
  before dev ids, keeps its month tag (`releases.MONTH_TAGGED`) and its record's bytes. `releases.check_releases`,
  run when the module loads, refuses a registry where a release is keyed by anything but its tag, two releases
  share a dev id, or one render (a release's first, or a part) belongs to two releases, so `release_of` has one
  answer. A render is its manifest, which records the versions it was rendered with: a re-render under other
  versions is another render even where every array is identical. No fingerprint moves.
- **srbf runs on SimpliPy 0.16** (`simplipy>=0.16.3,<0.17`, with `symbolic-data>=0.22,<0.23`, which runs on SimpliPy
  0.16; every shipped config names the engine `acj-4-llm_0.16`). The floor is 0.16.3: its `simplify` works
  further on long expressions than 0.16.2's, so a few long laws get another form and another price, and srbf's fits and
  prices are recorded and tested with one version.
  SimpliPy 0.16 writes a fraction as one token (`3/2`) where 0.15 wrote three (`/ 3 2`), so a formula with fractions
  has fewer nodes and a lower complexity, and its canonical form may order terms differently. srbf tests a token for a
  number with SimpliPy's own grammar (`simplipy.utils.is_numeric_string`), which reads `3/2`; `float()` refused it.
  The constant ladder offers a fraction as one token too (`3/2`, `* 3/2 np.pi`, `/ 3/2 np.pi`), and still prices
  each variant in its canonical form, so what it emits is what it priced.
  - **A respelled candidate keeps the constants the ladder did not spell as fitted constants.** A fraction is one token,
    so SimpliPy does not fold it into a decimal, which would shorten the form and leave no constant to fit.
  - **Answers on 0.16 against 0.15, on the 295 recorded oracle fits** (`tests/fixtures/fit`; 272 with an answer on both, 23
    without one on both): 44 answers are spelled differently, 37 of them with a one-token fraction and 7 in another order
    of terms or another form. The score is equal within 1e-6 in 270, higher (worse) in 1 and lower in 1. The worse one
    costs 3.4 bits more, since a combined constant differs in its 16th digit. The better one is `feynman-bonus` B13 with
    every constant refined: 0.16 finds a shorter form with five constants and fits it too. The 48 refiner fits and the 42
    results of the baselines are equal.
- **The board's ladders step by 8.** Every method's ladder multiplies its budget by 8 from one rung to the next and
  ends at the first rung whose time on the reference machine passes 100 s per problem (its place on the results site's
  time axis: the mean fit time over the problems answered, the problem sets weighted); where a step of 8
  would land short of 100 s and a step of 16 reaches it, the last step is 16 ([The board's
  ladders](docs/running.md#the-boards-ladders)). Each step is decided on the time at the budget it would add, measured
  or extrapolated in proportion to the budget from the nearest one below. The scaling configs, and with them the release
  configs, carry the new ladders: PySR 1 to 4,096 iterations (was 1 to 16,384), TiSR 1 to 4,096 generations (to 2,048),
  QLattice 1 to 512 epochs (to 256), DSR 1,000 to 64,000 expressions (to 32,000), uDSR\* 13,000 to 832,000 (to
  208,000), RILS-ROLS 2^6 to 2^22 fitness evaluations, GP-GOMEA 2^14, 2^17 and 2^21 evaluations (was 2^14 to 2^22 with
  quarter and sixteenth steps between 2^16 and 2^18), Operon 2^10 to 2^28 evaluations (to 2^27), Bingo 2^14, 2^17 and
  2^21 evaluations (to 2^20), NeSymReS beam widths 1, 8 and 64 (was 1 to 512), the T8 models 1 to 32,768 draws and
  their training prior 1 to 4,096 (both to 65,536). E2E stops at 512 candidates per bag (was 32,768): it
  takes at most 100,000 for the candidates times the longest formula it may write, in tokens, so a larger budget only
  shortens the formulas (195 tokens at 512 against the default 200, 3 at 32,768). The oracle takes 1, 8, 64 and 512
  restarts (was 1 to 1,024). Flash-ANSR v23 (1 to 32,768 choices) and v7 (beam widths 1 to 4,096) already stepped by
  8. tests/test_release_configs.py fails when a board ladder takes another step, and when a rung's result file is
  named so that `srbf table` would not read it. The quickstart runs T8-3M at 64 draws, a rung of its ladder.
- **The Flash-ANSR worker sizes the refiner pool itself.** `refiner_workers` (the constant fits' processes) is `all`
  unless the config names a number: the CPUs the worker may run on, read from its affinity mask, which the worker
  passes to flash-ansr as `compute.workers`. It was left to flash-ansr, whose 0.19 sizes the pool by every core of
  the node (`os.cpu_count()`, not the cores a cluster job was given) and 0.20 by the process's, so T8 (0.19.1)
  and newer checkpoints (0.20) ran different pools on the same cluster job; on the timing machine both come to
  its 32 CPUs. Every row and the run's `info` record the count (`refiner_workers`). The other workers already set
  every pool their library sizes by the machine (PySR's Julia threads, QLattice's threads, DSO's reward pool,
  GP-GOMEA's OpenMP team, Operon's and TiSR's threads; DSO's GP-meld pool stays off).
- **srbf seeds no method.** Every method runs on its library's own default, as a user of the library gets it.
  Bingo, DSO (DSR and uDSR\*), GP-GOMEA, Operon, QLattice, RILS-ROLS and TiSR each took a seed that the worker derived
  from a hash of the problem's data and `options.seed`; the workers pass none and their rows record none. The GP-GOMEA
  worker no longer resets the C library's `rand()` in each fit, and Operon's noise estimate is an unseeded random forest,
  as in its first author's wrapper. `options.seed` goes from every worker and from the `flash_ansr_worker` block. A
  `model_adapter` block that holds `seed`, `random_state` or `random_seed` anywhere is refused
  (`srbf.config.refuse_seed_keys`); the oracle's block may hold one, because the acceptance of the frozen draws fits the
  ground truth from seeded starting values to check the data, and no protocol config gives it one. Without a seed, DSO
  runs on its default (`experiment.seed` 0) and RILS-ROLS on its own (`random_state=0`) in every fit; GP-GOMEA seeds
  itself from the clock; the others seed from fresh entropy. docs/models.md, Repeatability, gives per method what its
  library does without a seed, whether two runs on the same hardware give the same answers, and the evidence or the
  cause. tests/test_eval/test_repeatability.py fails when a worker or an adapter seeds its method (a call that seeds a
  generator, a seed passed or taken by name, a seed key, code in a string that seeds), when a protocol config holds a
  seed key in any rung, when the table lacks a method a protocol runs, and when the frozen set's unrepeatable methods
  are not the table's. Every row a method wrote before carries a `seed` that a rerun on this version does not
  reproduce.

- **PySR's Julia threads are the CPUs its worker may run on, set by the worker.** The PySR worker takes
  `options.threads` (an int, or `all`, the default: the worker's affinity mask, which a job's allocation or a lane's
  `taskset` sets) and starts Julia with that many threads before PySR loads it, checks the count Julia started with,
  and records it in every row (`extra["julia_threads"]`) and in the worker's info. With PySR's own default the count was
  Julia's reading of the machine, which no row recorded. A `PYTHON_JULIACALL_THREADS` or `JULIA_NUM_THREADS` in the
  worker's environment that disagrees with the option is refused, not overridden. In the default parallelism
  (multithreading) PySR ignores `procs`, so the machine's CPU count reaches no part of the search. TiSR's worker already
  sets, checks and records its threads the same way (`extra["threads"]`).

- **Flash-ANSR runs in bf16, set explicitly.** The Flash-ANSR scaling configs (T8-120M, T8-20M, T8-3M; generated by
  `scripts/make_scaling_configs.py`) set `precision: bf16` where they set `auto`. On a GPU with native bf16 the two
  agree; on one without it, `auto` ran the model in fp32, and `bf16` stops the run with an error. Every row records
  the precision in force as `inference_precision`. The prior reference runs on the CPU and sets no precision.

- **Bingo keeps its hall of fame.** `extra["hall_of_fame"]` holds the hall of fame Bingo's search kept
  (`archipelago.hall_of_fame`, whose members Bingo refits in place), written like the answer with Bingo's complexity
  and fitness; the scored candidates stay the refitted front (`get_pareto_front`). Nothing is dropped without a
  record: a member that cannot be written stays in `front` or `hall_of_fame` with its reason (`error`), is counted in
  `front_unwritten` or `hall_of_fame_unwritten` (as for DSO), and is not a candidate, and a front or hall of fame that
  cannot be read is named in `front_error` or `hall_of_fame_error` (each a silent skip before).
- **`fit_time` ends once the method holds its answer and its candidates.** Writing them as text is not timed,
  whether the method's own printer or srbf's rewrite into the benchmark's operators does it, and neither are the
  predictions a worker asks of the method for srbf; choosing them (a hall of fame, a front, their refit) stays
  timed (owner ruling 2026-12-06; [When the clock stops](docs/fairness.md#when-the-clock-stops)). The workers whose
  `fit_time` changes, measured on twelve FastSRB problems at two budgets each (median and largest share of the fit):
  - Bingo writes its answer and its front after the clock: 0.1 ms per problem, at most 0.3 ms (under 0.01 %).
  - DSO (DSR and uDSR) times its search and its choice of the hall of fame and the front (as DSO's own programs)
    and writes the answer and both sets out after the clock: 2.1 ms, at most 6.3 ms (at most 0.04 %), on the same
    twelve problems at 4,000 samples per arm.
  - GP-GOMEA reads its model's text (`get_model`) after the clock: 0.2 ms, at most 0.3 ms (at most 0.09 %).
  - Operon reports its own `fit_time`, the noise estimate and the fit; the runner timed the whole call before,
    writing the answer and the front included: 1.0 ms, at most 1.7 ms (at most 0.5 %).
  - PySR reports its own `fit_time`, PySR's `fit`; the runner timed the whole call before, the two predictions for
    srbf and the copy of the hall of fame included: 8 ms, at most 21 ms (at most 0.4 %). PySR writes its hall of
    fame inside its `fit` (4 to 20 ms), which stays timed.

  A time from an earlier version includes these parts: compare times across this change with these sizes in mind.
- **The oracle and the refining baselines (`lample_charton`, `brute_force`) fit with `srbf.fit`** and no longer need
  flash-ansr. The oracle orders its candidates by the two-part code only: its `ranking` block says `{mode: mdl}`; any
  other mode, or a fixed `mdl_strength`, now raises where flash-ansr would have ranked by it (every shipped oracle
  config says `mode: mdl`). The run records the same ranking as before, `{mode: mdl, mdl_strength: null}`.
- **The oracle and the refining baselines fit with exact derivatives.** The Levenberg-Marquardt search of `srbf.fit`
  gets the derivatives with respect to all constants from the formula, in one pass (`srbf.fit.derivatives`). A
  derivative counts as zero where a small step of its constant (a relative 1.5e-8) changes no prediction. At a point
  where the rules of differentiation give no number although the formula has a value (`sqrt(c x)` at `x = 0`), a
  numerical difference takes its place. A formula with an operator that has no derivative there, such as a Bessel
  function, is fitted with numerical differences throughout.
- **That search ends when the constants stop moving** (by a relative 1.5e-8): its `ftol` is float64's epsilon, so a
  step that brings little does not end it. With k constants it may spend 200 (k + 1) evaluations, a set of derivatives
  counting as k and each numerical difference beside them as one more; when they are used up it returns the best
  constants it has seen.
- **The constant ladder leaves a short constant as it is.** Where it spells one constant shorter it fits the others
  again, except those that have at most eight digits already.
- **The fitter squares errors in a unit of the targets' size**, the power of two above the largest |y|, so the oracle
  and the refining baselines can fit targets beyond 1e154, whose squares overflow. `srbf.fit.scoring.target_variance` is
  the variance in that unit.
- **The fitter compares two spellings of a fit in that unit too** (`srbf.fit.scoring.same_predictions`): a simplified
  formula takes over the fitted constants only where it predicts the same up to 1e-12 of the unit and a relative 1e-9.
- **The oracle and the refining baselines can fit a formula with more constants than points.** The search is then scipy's
  trust-region one (`least_squares`, `trf`), with the same derivatives, tolerances and limit; the constants are not
  determined, and the covariance is empty. In Release 2026-12 this concerns seven formulas of
  `friedman-random-function-generator-instances`, with 586 to 938 constants and 512 points.
- **The recorded fits of the fitter's tests are srbf's own** and recorded anew for the four changes above. The oracle's
  first answer moves in 47 of 295 recorded cases, `brute_force`'s in 2 of 38 results and `lample_charton`'s in none of
  4. The answer-path fingerprints of these three methods move; the judges' do not.
- **Flash-ANSR runs only as a worker**, in an environment of its own with a flash-ansr and a SimpliPy that load its
  checkpoint. The four T8 configs (`flash-ansr-v25.0-T8-{3M,20M,120M,prior}_srbf.yaml`) are
  `type: flash_ansr_worker` with `python: {{ROOT}}/envs/flash-ansr-0.19.1/bin/python`;
  `flash-ansr-v25.0-T8-3M-worker_srbf.yaml`, the same block with another environment path, is folded into
  `flash-ansr-v25.0-T8-3M_srbf.yaml`. srbf's tests run without flash-ansr only, and the CI matrix has no flash-ansr leg.
- A worker that names its answer (`expression`) fills, through its `extra`, the fields that report on that answer
  (`ranking`, `predicted_score`, `predicted_mdl`, `predicted_n_nodes`, `predicted_pareto_rank`, `predicted_log_prob`)
  while they are empty, as the in-process Flash-ANSR adapter did. They went to `worker_extra` before, so a Flash-ANSR
  worker's ranking, score, log-probability and two-part code were missing from the row and from the raw columns of
  `srbf table`. When srbf's selection picks the answer among the candidates, they stay in `worker_extra`; every other
  field a row already has stays srbf's.
- The Lample-Charton baseline samples from its skeleton pool in sorted order. The order followed the interpreter's hash
  seed, so a seeded run drew different skeletons in different processes.
- `__meta__['env']` and the `git_*` keys record srbf's own process (srbf, SimpliPy, symbolic-data, torch, numpy,
  scipy, CUDA); a worker reports its method's packages under `__meta__['worker']`.
- `srbf analyze` names a `flash_ansr_worker` run after its checkpoint directory, as it names the in-process Flash-ANSR
  runs of older result files. `srbf check` fails a block without `type` (it assumed `flash_ansr`).
- **A four-type average is refused on runs that lack a type.** srbf counts the problem types present the same, so an
  average over runs without measured problems (a run on the formula render of Release 2026-12 alone) counted three
  types and read as the four-type average. `srbf.analysis.leaderboard`, `scaling_table` and `build_report` refuse runs
  whose problems are typed and lack one of the four types (`IncompleteTypes`) unless `partial=True`
  (`srbf analyze --partial-types`); the leaderboard names the problems of each type behind it (`problem_types`), and
  the results page says which types its averages cover. A view of one benchmark or one run averages the types it
  holds, as before.
- **DSO and uDSR hand in their hall of fame and their front.** The candidates srbf judges for DSO's arms were the
  Pareto front of complexity and reward over every expression the run evaluated. They are DSO's two curated sets:
  its hall of fame, the 100 expressions of highest reward over the run, best first, selected as DSO's logger selects
  them (`hof` in DSO's `config_common.json`, which a worker without a log directory does not write), then the members
  of the front that the hall of fame lacks, by complexity. Each expression is a candidate once;
  `extra["candidate_sets"]`, aligned with the candidates, says which set each came from (`hof`, `front`, `both`).
  `extra` keeps the hall of fame with its rewards (`hall_of_fame`) and the front (`front`). A hall of fame or front
  that cannot be built is recorded in `extra` (`hall_of_fame_error`, `front_error`) where it was dropped without a
  word, and the other set is the candidates. A member that cannot be written out stays in its set with `expression` None and its reason
  (`error`), is not a candidate, and is counted (`hall_of_fame_unwritten`, `front_unwritten`); the rest of its set
  stands, as for Bingo's hall of fame and front.
- **E2E and NeSymReS hand in every candidate they return, not only their answer.** The run stored one candidate per
  problem for both, so their front area rested on one formula, although both libraries return the others too. E2E's
  adapter now hands over the list E2E returns for all its trees (`retrieve_tree(all_trees=True, with_infos=True)`):
  every form it decoded with its constants as decoded, and its ten best also refined; NeSymReS's adapter hands over
  every fitted hypothesis of the beam (`all_bfgs_preds`). What each method knows about a candidate is stored beside it
  (`refinement_type` for E2E, `bfgs_loss` for NeSymReS). srbf fits, refines and drops nothing itself. This changes no
  answer and no `fit_time`: E2E's trees are written as text after the clock, NeSymReS writes its strings inside its own
  fit. A problem on which NeSymReS finds no finite fit still has no answer, and its hypotheses are now stored. The
  judges' fingerprints do not move; the answer-path fingerprints of `e2e` and `nesymres` do. Results from earlier
  versions hold the answer alone: rerun them to compare front areas ([Candidates](docs/adapters.md#candidates)).
- **The worker protocol states which candidates a method returns.** A method that keeps a hall of fame returns its
  hall of fame (both, if it keeps two such sets, as DSO keeps its front); one without returns the final pool it picks its answer from (its front, its final population, the
  samples or beams it fitted); a method that ends with one model returns none (`srbf/worker/runner.py`,
  [Adapters](docs/adapters.md#candidates)).

### Fixed

- **The docs, the config comments and the scripts' texts say what the code does.** Among other things they give both
  reasons why PySR's `predict` can differ from its formula, when a Bingo run stops before its budget, how RILS-ROLS sets
  its constants and picks 200 of more columns, the limits of uDSR\*'s polynomial token, where E2E's settings come from,
  the versions the T8 checkpoints were trained with, and that Recovery can depend on the machine where a limit in
  seconds ends a fit. No setting changes. The comments of five scaling configs change, and with them these files' hash
  (`config_sha`). The docstrings and comments in `src/srbf` agree with the docs. With them the answer-path fingerprints
  of the oracle and of every method that runs as a worker move, and both judges'; what they compute stays.
- **TiSR's times contain no compiling.** Julia compiles TiSR's constant fit once per operator and number of constants,
  each when a search first meets the pair. The worker's `setup` runs the constant fit for every operator with every
  number of constants, then one short search, whether or not srbf's warm-up problem follows, and a test in the real
  environment holds that the fits of a started worker compile nothing. The setup takes one and a half to two minutes of
  CPU time. No setting of a search changes; TiSR's answer-path fingerprint moves.
- **srbf warns of a problem whose names can make a right answer count as wrong.** srbf judges every answer in `x1, x2, ...` by
  column position. The symbolic scores of a problem are wrong if its law uses other names, such as `temp, pressure`. If a
  column is called like another one's position (`x1` as the second column) or like an operator, and the law uses this
  position or this operator, the FVU that srbf computes from a worker's formula is wrong or missing as well; a worker that
  returns its own predictions is scored by them. Columns called `v1, v2, ...` always work; PySR refuses some other names.
  A run that reads such a problem warns, whether the catalog is a file, a published one or an object. In one process, the
  first problem of each group of scores is explained, the next one is named with the remark that further problems are
  concerned, and the others give no line. Nothing is said of an operator that the law doesn't have. The warning never
  refuses a run, and no score changes ([Benchmarks](docs/benchmarks.md#bringing-your-own-catalog)). No problem of the
  release's catalogs gives it. The answer-path fingerprint of every method moves; the judges' do not.
- **The site's export publishes every budget of E2E's release ladder**, up to 512 candidates per bag (`E2E_MAX_RUNG`),
  and gives the reason why the ladder ends there.
- **The front of DSR and uDSR\* is the one DSO draws, ties included.** Of several formulas with the same complexity and the
  same reward DSO keeps the first one its run found, and so do the stored front and the front's part of the candidates.
  The others are stored in the `front_ties` column with their rewards and are not scored; one of them is a candidate only
  where DSO's hall of fame holds it. The answer is the formula of the highest reward. The answer-path
  fingerprints of DSR and uDSR\* move.
- **Operon's times contain no loading of libraries.** The worker imports pyoperon and scikit-learn's random forest in
  `load`, before any fit's clock. Operon's answer-path fingerprint moves.
- **The T8 prior runs again, and holds out what it held out in training.** The training prior beside the T8 checkpoints
  names the benchmarks it holds out without a version, which reads the newest one. In December 2026 the benchmarks got new
  versions with laws that the T8 models' environment (flash-ansr 0.19.1, symbolic-data 0.18.0) cannot read, and the prior's
  worker stopped at its start. `generation_config.holdout_pools` names each held-out benchmark with its version
  (`name@version`), and both configs of the prior name the versions the models were trained with. The worker refuses a list
  that is not exactly the prior's own benchmarks, each with a version.
- **PySR gets `rootn` by its name.** Julia has no `rootn`, so the worker defines it. It now does so once, when Julia
  starts, and names it in PySR's list of operators. Before, the list held the definition itself, which PySR evaluates
  in every fit. The search and the predictions are computed as before.
- **PySR's release config has the guard against stalled fits again, and a worker that fails twice in a row no longer
  ends its run.** The config generated for the release had lost PySR's hang policy: a fit whose search had ended but
  whose worker still ran had no limit. It is back with the values of the earlier suite config (hung after 60 seconds
  without CPU or past 30 times the run's median fit, never under a minute, retried once), a `timeout` 10 minutes past
  PySR's own limit, and a log of every hang. Every scaling and release config of a worker sets `max_restarts: 100`. The
  default of 1 gave up a run at the second crash or timeout in a row and recorded every later problem as failed
  without trying it. The time limits of the other methods stay as they were.
- **A broken machine stops a run and is no longer recorded as the method's failures** (`runner.check_failures`, on in
  every shipped scaling and release config, off by default). A method on a lost GPU fails every problem, and each
  failure counted against it. After three problems in a row without an answer the run now sends the method srbf's
  warm-up problem until it is answered, at most 32 times and for ten minutes, since a method that tries one random
  formula per problem can miss it by chance. If the method answers it, the failures are its own. If it does not, the run
  stops and keeps none of the rows since the last confirmed one ([Running](docs/running.md#when-a-run-stops-itself)).
  The log names every check with its number of tries, and every failure that nothing confirms yet: a run that is killed
  before that fits it again.

- **A long suite no longer overwrites a result file that another job finished meanwhile.** `srbf run` reads the result
  files of all its runs at the start. A file that another job had finished after that was written over with fewer rows
  when the suite reached it. Each file is now looked at again when its run begins, and a run replaces only the version
  of the file it has read or written itself: if another job writes to the same output at the same time, the run stops at
  its next save and leaves the file as it is. The answer-path fingerprint of every method moves (the runner does this);
  the judges' do not.
- **A paired report's p-value is exact.** `paired_report` and `paired_report_at_time` took it from the bootstrap of the
  interval. Where expressions tied it could exceed 1 (2 for two identical columns), and on few expressions it found a
  difference between equally good methods too often (16 % of the time on 5 expressions at a threshold of 5 %). It now
  comes from Fisher's sign-flip test on the mean difference, which for hits and misses is McNemar's exact test. With
  five or fewer expressions that differ it can no longer fall below 0.05. The other numbers of the report keep their
  values for a given `rng`; `p_value` is NaN where a difference is infinite. No published number used it.
- **`scripts/envs/build_tisr_env.sh` takes a relative prefix**, as the docs write it. Its last step changed into
  the environment's folder and then looked for the relative path there.
- **The docs say what the code does.** The commands for a report of a single catalog or of `suite: srbf` carry
  `--partial-types`, without which `srbf analyze` refuses them. docs/benchmarks.md counts the catalogs at the version
  their names load, has the commands that download a release's draws and catalogs, and says which test data contradict
  their fitting data (`ffx-cmos-ota`). docs/averaging.md says how high average numeric recovery can get.
  docs/models.md and the other pages had outdated ladders, versions, credits and descriptions of the methods.
- **A sum of 200 terms or more is evaluated.** srbf evaluated a formula by compiling the engine's code for it, in
  which every operator is a call, so each further term of a sum nested one bracket deeper. Python's parser refuses more
  than 200 nested brackets, and such an answer counted as failed ("too many nested parentheses"). `evaluate_prefix` now
  applies the engine's operators token by token: the same operations on the same numbers, equal bit for bit, for a
  formula of any length and depth. A whole number beyond 2^53 is read as its nearest float64, as the engine's own
  compile entry reads it (`cos` of an integer beyond 64 bits raised an error).
- **Above ten input columns, E2E's expressions name the columns E2E fitted them on.** E2E reads the ten columns most
  correlated with the target and numbers them x_0 to x_9 in that order. It also offers its trees in the problem's own
  columns, but renames them one name after another in one tree: with x_0 to x_7 and then x_7 to x_12, two columns end
  up as x_12. The adapter read these trees, so the stored answer could be another function than the one E2E fitted and
  predicts with, and its price, its symbolic recovery and its candidate's FVU were those of the wrong formula; the
  row's own FVU, from E2E's predictions, was right. The adapter now takes the trees E2E predicts with and names their
  columns from E2E's selection (`top_k_features`), all at once, for the answer and every candidate. 1,102 of the
  14,261 problems of Release 2026-12 have more than ten columns; with ten or fewer every text is the one it was. The
  judges' fingerprints do not move; of the answer-path fingerprints, `e2e` does.
- **E2E at 512 candidates per bag no longer fills a GPU of 24 GiB.** E2E decodes ever longer sequences, and PyTorch's
  default keeps the blocks of memory of every length it has seen: it reserved 31 GiB while at most 11 were in use. The
  adapter now lets PyTorch grow the blocks it holds (`expandable_segments`), with which it reserved 12 GiB on the same
  problems, and 14.5 GiB on problems with ten or more columns. No computation changes. A setting in `PYTORCH_CUDA_ALLOC_CONF` or `PYTORCH_ALLOC_CONF` is kept as it is.
- **The Bingo worker starts again.** Its start call still passed an argument that had been removed from the function it
  calls, so every Bingo run stopped before its first problem, with that error. No released version is affected. A new
  test starts every shipped worker through srbf's runner with a stand-in for the method's library
  (`tests/test_eval/test_worker_start.py`); a worker without a stand-in fails it.

- **The CPU cap of a draw's acceptance stops an attempt at the cap, not before it.** The cap's signal comes from the
  profiling timer, which counts whole scheduler ticks and runs ahead of the CPU time spent when the core is shared: a
  3 s cap stopped at 2.87 to 2.92 s on a machine with three times more work than cores. The signal now reads the exact
  CPU time and sets the timer again for what is left (3.001 to 3.002 s there). The release's attempts are not affected
  in any way that matters: of its 30,689 attempts stopped at the 1,000 s cap, on cores of their own, the earliest
  stopped at 998.8 s. Verdicts already recorded stay as they are.

- **The timing ladder finds the budgets of a config whose log files sweep with them.** `scripts/run_timing_ladder.py`
  took the first sweep named `ladder` under `model_adapter` as the budgets. In five release configs (DSR and the four
  Flash-ANSR v25.0 ones) that is a per-rung log file, and the ladder stopped with "invalid literal for int()" before
  its first unit, in every mode. It now takes the budgets as `srbf run --sweep-filter ladder=N` names them
  (`srbf.sweep.resolve_sweeps`), and a test derives the ladder of every release config.
- **The NeSymReS weights download from the authors' Hugging Face repository.** docs/models.md said the authors'
  download link was unavailable as of 2026-12. The link that failed is the one in the README at the commit srbf pins
  (2021); the authors have since published the weights on Hugging Face, and the current upstream README links there.
  Their `100M.ckpt` is the file srbf pins (same SHA-256, 317,003,151 bytes). The install steps now download it from
  that repository at a fixed revision; the pin and its check are unchanged.

- **`srbf table` no longer leaves out a file whose worker is still loading its engine, and names every file a stalled
  pool leaves out.** A file counted as in flight only once its worker had loaded the SimpliPy engine. When one
  worker's file finished while another worker was still loading, nothing was in flight; after `stall_timeout` the pool
  counted as stalled and the files not yet judged were left out. They were counted in the log (`STALLED after j/n
  files`) but not named in the report's `errors`. A worker now marks a file as taken before it loads the engine. The
  file stays in flight while the engine loads, for up to `POOL_START_GRACE` (60 s, or `stall_timeout` if longer), and
  its own time still starts once the engine is loaded. A pool that stalls names each file it leaves out in `errors`
  (`<file>: not judged: the pool stalled ...`). With the default `stall_timeout` of 1800 s a load is unlikely to
  outlast it; a test with a 3 s timeout did, at load 12. The table judge's and the candidate judge's fingerprints
  move (both judges reach `srbf/table.py`), so cached table rows and judged candidate stores are judged again once;
  no judgement changes. The 19 answer-path fingerprints do not move.
- **`srbf table` does not count a pool as stalled while a finished file's answer is on its way.** A worker marks a
  file done before its answer reaches the pool, and on a busy machine the answer can take a while. In between, the
  file was neither loading nor being judged; when the last answer had come more than `stall_timeout` earlier, the
  pool counted as stalled and the finished file was left out (a CI run with a 3 s `stall_timeout` did this 15 s after
  the other file's answer). A done mark now counts as a finish, as an answer does. A file whose answer never comes
  still stalls the pool `stall_timeout` after its done mark. The table judge's and the candidate judge's fingerprints
  move (both judges reach `srbf/table.py`), so cached table rows and judged candidate stores are judged again once; no
  judgement changes. The 19 answer-path fingerprints do not move.
- **`srbf table` labels each row with its own problem's subset and type.** A run's rows are those of the problems it
  read (`eval_row_index`), and a render that samples its catalog holds them at other rows than the catalog's:
  erbench-oeis renders 1,024 of its 10,497 problems, erbench-syneq 1,024 of 15,903. The table took a row's subset and
  problem type from the catalog's problem at the row's position, which for a sampled catalog with more than one
  subset or type is another problem's. A row now finds its problem by the eq_id its run recorded (`benchmark_eq_id`),
  in a new `eq_id` column after `row`, among the catalog's problems (`srbf.suites.catalog_problem_ids`); both sides are
  compared as strings. A row whose eq_id is empty or names none of its catalog's problems, in a catalog labelled problem
  by problem, is left without a subset and a type, where the catalog's name used to stand in for its subset:
  `build_table` counts such rows per catalog (`TableReport.unmatched`) and logs one `UNMATCHED` line for each, and the
  site export refuses the table, as for a catalog that was not read. A generative catalog lists no problems and keeps
  the subset named after it and its one type. On the result and timing trees at hand (two methods on the formula part:
  1,759 files, 133,496 rows) every recorded eq_id is a string, and none is empty or missing from its catalog. In Release
  2026-12's config no problem was mislabelled: only erbench-oeis and erbench-syneq sample, each with one type and one
  subset (179 renders, 14,261 rows: 0 subsets and 0 types differ between the two ways of reading them).
  `build_table` takes the ids as `problem_ids` and refuses a catalog labelled per problem without them;
  `srbf.suites.catalog_problem_ids` refuses a catalog that lists an eq_id twice. The cached rows gain the column
  (`TABLE_VERSION` 4), and a cache entry whose rows are not the judged columns wide is a miss, so a cache carried
  across this change with `scripts/rekey_table_cache.py` is judged again rather than read. The table judge's and the
  candidate judge's fingerprints move (both reach `srbf/table.py`); the 19 answer-path fingerprints do not.
- **Worker answers with a fraction over a decimal are written.** Since SimpliPy 0.16 an exact fraction's denominator
  may be a decimal numeral, read as one number: `1/2e35` is 1/(2*10**35), `1/1.01` and `7/.5` are numbers too. The
  workers' renderer (`srbf_worker_helpers`) took only an integer over an integer for a fraction, so a candidate with
  such a number was unwritable and dropped (counted under `candidates_unwritable_reasons`). It now reads exactly
  SimpliPy's fraction numeral, a signed integer over an unsigned decimal numeral with a nonzero digit, and writes it
  bracketed like every fraction; a zero or signed denominator or a decimal numerator (`1/0`, `1/-3`, `0.5/3`) is
  named as an unknown token, as SimpliPy reads none of them as a number (`1/0` used to be written). No shipped model
  writes such a number. The judges' fingerprints do not move; the answer-path fingerprints of the workers that reach
  the renderer move.
- **A DSO fit past its time is killed with everything it started.** The DSO worker runs each fit in a forked child.
  At the child's time cap (`max_seconds` plus 15 minutes) or on an interrupt, it read the child's descendants from
  /proc and then signalled that list, so a process forked between the read and the kill survived, and so did a
  descendant whose parent had exited (re-parented away from the child). Each fit child now leads a process group of
  its own (`setpgid`, in the child and in the worker, whichever runs first) and the kill signals the group
  (`os.killpg`): a fork joins its parent's group atomically, and re-parenting leaves the group unchanged. Only a
  process that calls `setsid` or `setpgid` itself would leave the group; nothing in DSO's stack makes either call.
  Because a fit's group is no longer the worker's, stopping any worker now kills every process group in the worker's
  session, not only the worker's own, so a fit still goes with its worker. Three tests show it: a child that forks
  about once a millisecond up to its time cap, an orphan of an exited intermediate, and a worker whose child moved
  to a group of its own; each fails on the old code. No stored DSO result went through the time cap: real DSR fits
  start their reward pool (one process per thread) in the first quarter second and fork nothing after it, uDSR fits
  fork nothing, and no local DSO result or log records a fit killed at its cap.

- **A non-finite number in a Flash-ANSR answer is written, not dropped or blamed on srbf.** flash-ansr and SimpliPy
  spell a non-finite number `float("inf")`, `float("-inf")`, `float("nan")` (a fitted constant that overflowed, folded
  by the canonicalization); the workers' renderer (`srbf_worker_helpers.prefix_to_infix`, used by the T8 and v23
  workers) took these for unknown tokens. A candidate with one was dropped and counted (`n_candidates_unwritable`;
  2 of 10,492 candidates of T8 on FastSRB III.12.43 in the values screen); an answer with one raised `Unwritable`,
  which records the row as srbf's failure (`error_class: infra`) and asks for the unit's rerun. The renderer now
  writes the literal the engine reads back (`inf`, `(-inf)`, `nan`). The judge reads only finite numbers and keeps
  doing so: such a candidate is stored and judged unreadable with the token named, never priced or recovered, and
  such an answer is the method's failure (`Failed to parse worker expression: the judge does not read float("inf")`,
  `error_class: method`). The v7 worker writes its fitted values with `repr` and wrote them as literals already.
  Judge fingerprints are unchanged. The answer-path fingerprint of every method that runs as a worker moves (14 of
  the 20 shipped methods: the runner's helpers are on every worker's answer path), so rows made before this change
  carry the old ones.

- **A ladder rung is named by its budget, and a sweep filter that matches nothing is an error.** A named axis
  took its label from the first co-named sweep whose values differ, so config order decided it: five release
  configs of Release 2026-12 list a per-rung log before their budget and labelled their rungs by its path,
  Flash-ANSR v25.0-T8-120M, -20M, -3M and -prior (`worker_log` before `draws`) and DSO's DSR (`hang_log` before
  `n_samples`). `--sweep-filter ladder=64` matched nothing on them, `srbf run` then ran nothing and exited 0,
  `srbf status` printed "0 of 0 run(s) done" and exited 0, and `srbf analyze` read their runs without a budget.
  The other 48 configs in the repository keep every label. Now the axis's budget
  sweep labels it (`srbf.rungs.BUDGET_KEYS`: `draws`, `niterations`, `n_restarts`, ...), else its one swept
  parameter (a noise level), else its `output` file; two candidates of the same rank with different values are
  refused. `srbf run`, `status` and `check` exit non-zero on a filter that matches no rung, naming the filter and
  the rungs, and on a filter pair without `=` (which was dropped, so `--sweep-filter 64` ran every rung). No
  filter, or an empty one, still selects every rung. Result files are unchanged except the label stored in
  `__meta__` by a run of those five configs (the budget where it was a path).

- **`srbf table` reads E2E's, NeSymReS's and Flash-ANSR v7's results.** Their rung files are named after their budget
  units, `candidates_per_bag_` and `beam_width_`, which `srbf.rungs.RUNG_PREFIXES` did not list, so `srbf table --tree`
  skipped them without a word. The list is outside the judge fingerprint: no cached row is judged again.
- **The workers write every SimpliPy operator, and say what they cannot write.** `srbf_worker_helpers.prefix_to_infix`
  lacked 13 of the 36 operators of SimpliPy 0.15 and 0.16 (`floor`, `ceil`, `erf`, `erfc`, `harmonic`, `max`, `min`,
  `mod`, `atan2`, `besselj`, `bessely`, `besseli`, `besselk`): it read such an operator as a leaf, so a Flash-ANSR
  worker dropped every candidate that used one and failed the row as the method's error when its answer did. It now
  writes all of them as SimpliPy does (`floor(x)`, `max(a, b)`, `besselj(n, x)`; `OPERATORS` lists each with its
  arity), names a token it does not know instead of reading it as a variable when the caller maps the variables (so
  does `respell_legacy_prefix`, which v23's answers pass first), and brackets a fraction leaf (`x / (1/3)`). tests/test_eval/test_flash_ansr_worker.py reads every operator of every
  engine a config judges with against the renderer, so an operator an engine gains fails CI, not a run. The
  Flash-ANSR workers (`flash_ansr_worker`, `flash_ansr_v23`, `flash_ansr_v7`) report each candidate they cannot write
  in the row (`n_candidates_unwritable`, `candidates_unwritable_reasons`: the reason and how often), and an answer they
  cannot write is an error with its reason in `error_class: infra` (srbf's failure, not the method's): the worker
  raises `srbf_worker_helpers.Unwritable` with the fit's time and `extra`, and the runner records it as srbf's. A
  worker still cannot name a class in the dict it returns; only the runner classes a failure. The run's summary
  line counts the dropped candidates (`candidates_dropped=N in M rows`). No stored v23, v7 or T8 row of Release
  2026-12 was affected: none of those models has one of the 13 operators in its vocabulary.
- **A timing run keeps its workers' logs to itself.** The logs (`worker_log`, `hang_log`) move with the results into the
  timing directory, instead of being written beside the board's results the config names.
- **The ladder runners start srbf with their own interpreter.** `scripts/run_timing_ladder.py` and
  `scripts/run_calibrated_ladder.py` ran each unit as `srbf run` found on PATH. Called as `<env>/bin/python
  scripts/run_timing_ladder.py` without the env activated, PATH names no srbf and every unit failed with
  `FileNotFoundError: 'srbf'`; with another env's bin first on PATH, the units would run another srbf. Each unit now
  runs as `sys.executable -m srbf run`. tests/test_ladder_interpreter.py runs a timing ladder end to end with PATH
  reduced to `/usr/bin:/bin`.

- **A merged or continued result file says where each of its parts ran.** Shards of one run may run on different
  machines, and the merge kept the system of the first shard only; `__meta__.shards.systems` now lists every shard's
  `system` in shard order. A continued file lists each earlier run's `system` under `__meta__.runs`.

- **E2E answers on a current torch when a formula reaches its length limit.** E2E's decoder then ends the unfinished
  formulas through a uint8 mask, which `masked_fill_` refuses on current torch ("masked_fill only supports boolean
  masks"), so every such E2E fit failed. `scripts/patch_symbolicregression.py` turns that mask
  into a bool mask, which selects the same positions; it refuses a checkout whose `generate()` differs.
- **NeSymReS installs with the Hydra its patch names.** docs/models.md installed the NeSymReS clone before
  `patch_nesymres.py` rewrote its pins, so pip resolved the clone's `hydra-core==1.0.0` and the patch changed no
  installed package. The install now runs the patch first, then the clone, `pytorch-lightning`, and
  `patch_typing_io.py` after the last Hydra and OmegaConf install, the order the E2E block already follows.
- **E2E loads its checkpoint on a current torch, and only the published file.** E2E's `model1.pt` is a pickled model,
  which torch 2.6 and later refuse under their default `weights_only=True`; the adapter retried with
  `weights_only=False` only when the error text matched, after an allowlist step whose `except Exception: pass` hid
  any import error of E2E's package (the requirements its own install brings: `numexpr`, a `sympytorch` fork). The
  adapter checks the file against its pin (`e2e/model1`, the published checkpoint, unless the config names another
  as `model`), refuses a file that differs before torch reads it, and loads the file it accepts with
  `weights_only=False`.
- The four in-process T8 configs could not load their checkpoints. Each names SimpliPy 0.14's engine (`acj-5-4-llm`),
  which SimpliPy 0.15, srbf's, refuses (`IncompatibleArtifactError`); the in-process adapter ran them with srbf's
  flash-ansr 0.20.1 and SimpliPy 0.15. They run in the 0.19.1 environment now (smoke: T8-3M end to end).
- **A run that continues a result file is checked against the run that wrote it, and the file keeps both.**
  Resuming compared only the frozen draws, and the continued file recorded only the last run's `__meta__`, so rows
  written under one commit, config or worker were continued under another without a trace. A continuing run now
  compares its identity (the entries `srbf merge` compares across shards) with the file's, once the method is set
  up and before its first problem, and stops, naming each entry with both values, unless `srbf run
  --allow-differing KEY` (`allow_differing` in Python) names it. The file keeps every earlier run's identity in
  `__meta__['runs']` with the number of rows it held when that run ended; `srbf merge` keeps each shard's earlier
  runs with that shard (`shard_identities`).
- **Fit times are read off the monotonic clock everywhere.** The in-process adapters (Flash-ANSR, the oracle, the
  refining baselines, E2E, NeSymReS) and the Flash-ANSR worker timed a fit with `time.time()`, the wall clock, which an
  NTP correction or a manual clock change steps: a fit timed across such a step came out negative or far too long.
  They use `time.perf_counter()`, as the worker runner already did. The judges are unchanged.

- **A run records the code it ran also where git cannot run.** On a machine without git (compute nodes of some
  clusters), the provenance recorded an empty commit and branch and called the checkout clean, so the result did
  not name its code and a merge of shards could not tell two commits apart. The commit and branch are now read
  from the checkout's files (HEAD, a branch's ref file or `packed-refs`, a worktree's git directory), the dirty
  state and the diff are None (unknown, not clean), and `git_error` records why git could not answer; it is None
  when git answered. Results written before this change on such a machine record the commit `''`.
- **A store that its run is appending to can be read.** `iter_candidates` and `load_candidates` list each problem's
  newest record in a first pass and read the records in a second; a record appended in between (a run still going)
  raised `KeyError`. A read now returns the store as it was when it began and leaves later records out.
- **`srbf merge` and the analysis of sharded runs join the shards' columns.** A result file holds a column once a row
  carries it (`error_detail` appears once a fit fails with a message), so a shard without such a row lacks the column,
  and the merge refused shards whose columns differed although they were one run. The merge takes the union and stores
  None for the rows of a shard without the column, as an unsharded run does; no stored value changes. It checks
  instead that the shards holding rows are one run (`srbf.shards.RUN_IDENTITY`: srbf's version and commit, the
  versions of SimpliPy, symbolic-data and flash-ansr in srbf's process and in the method's worker, the worker's engine
  and the hash of its weights, the config's hash, the frozen draws, the experiment and the protocol) and refuses
  shards of different runs. `srbf merge --allow-differing KEY` (and `srbf analyze --allow-differing`,
  `allow_differing=` in Python) names entries that may differ, for shards run again under a changed config or
  library: every other entry must still agree, each differing entry is reported with its values, and the merged file
  records every shard's identity (`shard_identities`). Neither judge's fingerprint changes (`shards.py`, `analysis.py`
  and `__main__.py` are not among their sources).
- **The hang watchdog stops a fit only when it is idle, also when its process pool has ended.** `hang_after_idle_s` measures the
  CPU of the worker's processes over a window. That count left out the CPU of processes that had ended, so when a
  fit's process pool ended (flash-ansr's refiner pool, for one) the count fell, the window read as negative, and a
  fit that was working was stopped as idle; its retry could be stopped the same way and the problem failed as hung.
  The count now includes the CPU of the processes each one has reaped (`/proc/<pid>/stat` cutime and cstime), and
  a window in which the count falls is not idle. A fit that stalls still shows a window near zero and is stopped.
  Seen on fits longer than the window: in one run, 81 problems were stopped this way and 39 of them failed.
- **Every candidate a method returns is stored.** The worker protocol kept at most 100,000 candidates per problem, of
  at most 10,000 characters each, and dropped the rest (counted in `candidates_dropped`). Both limits are gone: srbf
  stores every candidate string, in the worker's order, whatever their number or length. `candidates_dropped` now
  counts only entries that are `None` (the worker had no string for that candidate). `srbf.candidates.MAX_CANDIDATES`,
  `MAX_CANDIDATE_CHARS` and `limit_candidates` are removed; `candidate_texts` takes the place of the last. Stored
  results are unchanged unless they recorded `candidates_dropped`.
- **A problem whose candidates cannot be stored keeps them in its row.** When judging or storing a problem's
  candidates failed, the run recorded the reason in `candidates_error` and dropped the candidates. The row now keeps
  them as the method returned them (`candidate_expressions`, `candidate_notation`, `candidate_variables`,
  `candidate_prediction`, `candidates_dropped`) next to the reason. A record without an `eval_row_index` is such a
  failure: `CandidateRecorder.record` raises `ValueError` for it, where it warned and stored nothing.
- **A candidate store never holds part of a record.** A write that failed partway (a full disk, a quota, an
  interrupt) left the start of a record in the store, and a reader stops at the first broken record, so the
  problems appended after it were lost. `CandidateLog.append` now cuts the file back to where the record began
  and raises; a store it cannot cut back refuses every later record with an `OSError` naming the first failure.
- **The re-check of an acceptance run reads journals written longest first** (`accept_frozen_draws.py --longest-first`), as
  the merge of its journals does.
- **The guide's adapter for srbf's own process reads its method's answer as a worker's answer is read**: `E` is the
  constant e, and a function or a variable the judge doesn't know is an error ([Adapters](docs/adapters.md)).
- **The columns `support_fvu` and `validation_fvu` of a run with added noise are against the clean targets**, as every
  metric is. The judge calculates its own values and doesn't read them. The answer-path fingerprints of NeSymReS and of
  every method that runs in a worker move; the judges' do not.
- **A seed in a Flash-ANSR settings file is refused.** An `evaluation_config` given as a file is checked for a seed like
  the block itself. The answer-path fingerprint of the Flash-ANSR models that run in the shipped worker moves
  (`flash_ansr_worker`); the judges' do not.
- **E2E refuses more candidates than it decodes at once.** `candidates_per_bag` times `max_generated_output_len` may be at
  most 100,000, or every fit fails: above 500 candidates the longest formula has to be set below its default of 200
  tokens. The shipped configs stay within it. E2E's answer-path fingerprint moves; the judges' do not.

### Removed

- **`srbf.draw_acceptance.cpu_time_cap` and `AttemptTimeout`.** `srbf.time_limit.run_within(seconds, call, clock="cpu")`
  limits a call's CPU time.
- **`env.flash_ansr` is not part of a run's identity.** srbf's environment holds no flash-ansr, so the entry is
  None in every run of this version, and `srbf merge` and a resumed run do not compare it. A Flash-ANSR worker's
  version stays in the identity as `worker.flash_ansr`.
- **The in-process adapter types `flash_ansr` and `flash_ansr_hybrid`, and the `flash-ansr` and `hybrid` extras.**
  srbf and flash-ansr do not depend on each other. A config with a removed type raises and says what to write instead:
  a `flash_ansr` block is a `flash_ansr_worker` block with `python:` (the worker environment's interpreter) and
  `simplipy_engine:` (the judge's) added. A worker block refuses `candidate_store_dir`, the in-process adapter's own
  store (the run judges and stores the worker's candidates, `runner.candidates`), and `complexity: ground_truth` (a
  worker never sees the ground truth). The hybrid has no worker; run it with flash-ansr's `flash_ansr.hybrid`.
  `srbf.candidate_store.CandidateStoreReader` still reads the stores the in-process adapter wrote.
- `LampleChartonModel.save_results` and `load_results`, which wrote and read flash-ansr's results file. Nothing in
  srbf called them.
- **`scripts/derive_noise_margins.py`.** Margins come from judged tables: `srbf.reporting.draw_values`, `self_noise` and
  `pair_margin` ([Paired comparisons](docs/paired.md#verdicts-against-the-benchmarks-own-noise)).

### Security

- **The Flash-ANSR worker environment pins SimpliPy 0.14.8**, the security release of the 0.14 line
  ([GHSA-9wrh-8xx4-gmh5](https://github.com/psaegert/simplipy/security/advisories/GHSA-9wrh-8xx4-gmh5)), in place of
  0.14.7; flash-ansr 0.19.1 accepts it (`simplipy>=0.14.6,<0.15`). Checked
  on a fresh build: the manual smoke passes (`scripts/smoke_worker_env.sh`), and seeded fits of T8-3M through srbf's
  subprocess adapter on six problems return the same answers and the same candidates, string for string and in
  order (1,927 candidates), under 0.14.8 and 0.14.7. The generated T8 scaling configs say so in their header comment;
  their settings do not change, their file hash (`config_sha`) does.

## [0.22.0] - 2026-12-05

### Changed (SimpliPy 0.15)

- **Requires SimpliPy 0.15.1, symbolic-data 0.19 and, for the flash-ansr adapters, flash-ansr 0.20.1**
  (`simplipy>=0.15.1,<0.16`; 0.15.1 finds the fittable constants of a formula written with a defined function such as
  `sqrt` or `logn`, which the oracle needs for ground truths as their authors wrote them). SimpliPy 0.15
  refuses every pre-0.15 rule file, so the judge's engine moves from `acj-5-4-llm` to `acj-4-llm_0.15` (0.15's default
  rule set, rules to length 4; the length-5 rule set follows in SimpliPy 0.15.1, and results are then judged again)
  everywhere: `srbf table`, `srbf analyze`, the scaffold, `srbf check`, draw acceptance, the shipped configs and the
  docs. The test helper's small engine moves from `acj-4-3` to `acj-4-llm_0.15`.
- **flash-ansr 0.20.1 fits a merged canonical form as itself.** When fitted constants let SimpliPy 0.15 collapse a
  formula to one with fewer constants (`x1 / (c1 * c2 * c3 * x2)` -> `c * x1 / x2`), flash-ansr 0.20.0 carried the
  merged values from the longer form's fit, wherever that fit had stopped. 0.20.1 fits the merged form again and keeps
  the better fit, for the oracle and for the flash-ansr adapters alike. The acceptance of the Release 2026-12 draws
  ran before this fix. Checked again with it, about 7 of the 13,196 problems would keep an earlier attempt. The
  draws ship as they were rendered.
- **flash-ansr 0.20: a `softmax_sampling` config without `max_len` now decodes up to the model's own length limit**
  (was 64). State `max_len` to keep the old truncation. Every config srbf ships states `max_len: 160`.
- **The description length is the price of the formula as written** (`srbf.pricing.price_bits` calls SimpliPy 0.15's
  `engine.written_complexity`: the engine's code book applied to the expression without simplifying it). MDL is
  measured on the form exactly as written, for both sides: a ground truth as its catalog writes it (the prepared
  formula, read by the engine's reader), and a prediction as the method returned it (its string read by the engine's
  reader, or the prefix an in-process method returns), every stored candidate likewise. srbf never simplifies before
  pricing; symbolic recovery still decides equivalence on canonical forms. A longer spelling of one function costs
  more: `-x1 - x2` 17 bits against `-(x1 + x2)` 16, `x1*x1` 15 against `x1**2` 11.6, `2*x1 + 3*x1` 26.6 against
  `5*x1` 12.6, and the written form can be the shorter one (`x1*x2/(4*pi*x3)`: 34.3 bits written, 35.3 canonical).
  **MDL values are not comparable across the 0.15 bump, neither with earlier releases (canonical price, 0.14) nor
  with the canonical 0.15 price: every row is re-priced** (ground_truth_mdl, predicted_mdl, the MDL ratio, the stored
  candidates' bits, the `selection: {mode: mdl}` scores, the headline box's left edge, the results explorer's
  catalog sizes and everything built on them).
- **A square root is priced as written where the engine defines it.** An engine whose config declares
  `defined_functions:` (`sqrt`, `cot`, `sec`, `csc` and their inverses) reads, prices and evaluates them with their
  own heads: the candidate judge, the subprocess adapter, the E2E and NeSymReS adapters and the table keep `sqrt(u)`
  (12 bits for a variable `u`). For an engine without the section srbf writes `rootn(u, 2)` as before (14.6 bits).
  `srbf.spelling.written_arity(engine)` is the operators plus the defined functions; `srbf.spelling.spell_square_roots`
  makes the one rewrite; `srbf.candidates.evaluate_prefix` evaluates a defined function as its definition
  (`engine.to_realization`). The catalogs' square roots still reach srbf as `rootn(u, 2)` (symbolic-data's catalog
  reader).
- **The E2E adapter stores the expression E2E wrote**: its operator words are translated to infix symbols and nothing
  else, where a SymPy round trip used to collect terms, fold numbers and print the constants to 15 digits before the
  answer was stored and priced.
- **A candidate the engine refuses to price is `unpriced` with the engine's reason** (`the engine does not price it:
  ValueError: ...`); `price_bits(engine, prefix, refusals=[])` appends the refusal's first line and still returns NaN.
- `explicit_constant_placeholders` lost `convert_numbers_to_constant=` (0.15 never converts numerals); the
  decontamination probe drops the keyword.
- Every judged number changes with the engine: the release re-judges every result once (the judge fingerprint names
  the SimpliPy version and the engine).

### Changed
- **The four problem types count the same in every average.** This changes every published average at the 0.22
  switch. Every problem has a type, synthetic, scientific, handcrafted or measured (symbolic-data's problem types, the
  problem's `problem_type` field); the types present weigh \(1/C\) each, and within a type every problem of benchmark
  \(b\) weighs \(1/\sqrt{n_b}\), \(n_b\) all of the benchmark's problems in the average, scaled to its type's
  \(1/C\). A benchmark split across types brings each type \(\sqrt{n_b}\) times its share of problems there, so
  splitting cannot raise its weight. The interval is the stratified variance over the units (benchmark, type) with
  their subsets as strata, a one-problem unit taking its type's pooled within-subset variance; rates keep Korn and
  Graubard's interval with Kish's effective size of these weights, and medians, distributions, correlations, paired
  comparisons, rankings and the time axis use the same weights (Holm unchanged). With one type, or none, the average is
  the square-root average, to the last bit. `srbf table` writes a `problem_type` column next to `subset` and refuses a
  problem without one unless `--lenient-metadata`; run snapshots carry it; the site's export refuses an untyped row
  unless `--lenient-metadata`, which counts it untyped. `srbf.aggregate.average(..., types=...)`, `type_weights`,
  `nest_typed`, `PROBLEM_TYPES`; `srbf.suites.catalog_problem_types`. `srbf analyze --weighting-sensitivity` compares
  the main results with a split benchmark's parts on their own, no types, and within each type every benchmark equal and
  every problem equal. Because `srbf table` changes, the judge's fingerprint changes: every table is judged again. On
  the public 2026-09 results, typed by the type audit (no measured problems there, so three types), the methods' order
  per metric keeps a Kendall tau of 0.82 to 1.00, the intervals are 0.8 to 1.8 times as wide (median about 1.6), and the
significant gaps at 10 s per problem move from 64 to 61 of 66 (Numeric Recovery), 63 to 65 (log10 FVU) and 63 to 64
(MDL ratio). docs/averaging.md has
  the method, why the types and why a split benchmark shares its weight, and the three studies behind it (seeds
  20261205, 20261206 and 20261207), with the commands that reproduce them.
- **Weighting sensitivity is a separate analysis.** The main results, in the explorer and in `srbf analyze`'s report,
  show the square-root weights only: no rows with every benchmark equal or every problem equal, and no "depends on
  weighting" marks. `srbf analyze --weighting-sensitivity` (`build_report(..., weighting_sensitivity=True)`,
  `srbf.analysis.weighting_sensitivity_lines`) appends the averages with every benchmark equal and with every problem
  equal next to the square-root ones, the pairs of models whose order differs between the three weightings, and, in a
  column of its own, the pairs whose significance flips, with a note that every benchmark equal over-reports gaps on
  srbf's structure (7.6 % at a nominal 5 % in the weighting sweep). `srbf.aggregate` keeps the weights' power `q` for
  it; the explorer computes the square-root weights only. docs/averaging.md, "Weighting sensitivity (separate
  analysis)", says how to run and read it.
- **Every average is the design-based average: benchmarks weighted by the square root of their size.** This changes
  every published average at the 0.22 switch. A benchmark weighs \(\sqrt{n_b} / \sum \sqrt{n_b}\), from its numbers
  of problems alone (the same for every method and metric of a selection), and every problem in it the same; the
  interval is the stratified variance with the subsets as strata (single-problem subsets collapsed into the rest of
  their benchmark, the pooled within-subset variance for a one-problem benchmark) with Welch-Satterthwaite degrees of
  freedom, and a rate's interval is Korn and Graubard's modified Clopper-Pearson interval as R survey's `svyciprop`
  computes it. Medians, distributions, correlations, paired comparisons, rankings and the time axis use the same
  weights; Holm's correction is unchanged. The random-effects weights, the nested Paule-Mandel fit, the beta-binomial rates, the
  n0 weights of medians and the range for one more benchmark are retired. On the public 2026-09 results the intervals
  are 0.4 to 0.7 times as wide as before, the methods' order changes by a Kendall tau of 0.80 to 1.00 per metric, and
  the significant gaps at 10 s per problem move from 59 to 64 of 66 (Numeric Recovery), 61 to 63 (log10 FVU) and 65 to
  63 (MDL ratio). docs/averaging.md has the method, why the square root (a power allocation fixed in advance; equal
  weights fail on srbf's structure), and the evidence: a comparison of averaging frameworks, a sweep over the weights'
  power and a check of the rate interval, each pre-registered with its seed (`scripts/averaging_frameworks.py`,
  `scripts/averaging_rates_check.py`, with their R references). `scripts/site_random_effects.py` is
  `scripts/site_averaging.py`; `scripts/averaging_simulation.py` is removed.

### Added
- **Releases** (`srbf.releases`). A release names one render of frozen draws by the month its draws were frozen
  ("Release 2026-12", tag `2026-12`). Its record names the render by the SHA-256 of its `manifest.json` and of the
  acceptance document it was rendered from, and says where the render is hosted. The record sits beside the render,
  never inside it, so the manifest's hash, which every result records, does not change. `release_of(manifest_sha256)`
  gives the release a result belongs to.
- **`scripts/publish_frozen_draws.py` publishes a release's draws** to the Hugging Face repositories that host its
  catalogs. Each catalog's draws carry that catalog's license, so they go where symbolic-data's license pass sent
  the catalog: the share-alike catalogs to the share-alike repository, and the rest to the main one.
  - Each folder holds `manifest.json`, `attempts.json`, `release.json`, a README on how to use the draws, and a
    NOTICE naming each catalog's license.
  - It refuses to publish when the render is not the release's or a draws file differs from the manifest.
  - It also refuses when a catalog's source is not the one the draws were rendered from, or a catalog has no
    repository its license allows.
  - It also refuses when the notices that go with the draws are stale or not published, or a catalog is not
    hosted at the version the draws were rendered from.
  - Without `--execute` it only prints what would land where, with sizes and SHA-256. A published release folder
    is never changed.
  - After a publish, `--verify` checks, read-only, that every planned file is hosted with the same bytes.
- **The acceptance of frozen draws can be checked again under a new engine without the oracle.** Every journal line
  of `scripts/accept_frozen_draws.py` now keeps an `evidence` field: the judge's identity (the engine's name, a
  fingerprint of the rule sets it serves, srbf's judge fingerprint), the ground truth's canonical forms (the compiled
  skeleton and formula, the judge's canonical skeleton, the oracle's candidate) and every restart the judge read, with
  its refit as the judge read it and its two verdicts (up to 16 it did not recognize, the one it recognized, and a
  count of all of them). It is collected after the attempt's timing; no verdict, choice or timing changes, and
  journals without it still resume and merge. `scripts/recheck_acceptance.py` (`srbf.draw_acceptance.recheck_acceptance`)
  reads the journals with a new engine and lists, per problem, whether its choice stands, changes (and to what), or
  needs the oracle again: because the true formula's canonical form changed (`truth`), or because the kept refits
  cannot settle it (`undetermined`). It writes only its report. docs/benchmarks.md describes the procedure.
- **Each checked problem has an outcome: `accepted` or `formula_inherent`.** The attempts document records it per
  problem (`outcome`), next to the kind of each failed attempt (`failures`). No outcome drops a problem, including one
  none of whose attempts had a defined FVU because its targets are the same number on every point of a split: a
  constant target is "a problem of the evaluation metric, not the problem itself" (ruling of 2026-12-05). It keeps attempt
  1 and the `formula_inherent` flag; the metrics that divide by the targets' variance are undefined on that split and
  the others score it. The kept attempt and the flag are what they were, so a render reads the document as it did.
- **Setup before the clock, one rule for every method.** Anything that does not depend on the data may happen before
  the clock starts: loading weights, compiling, warming up on a fixed synthetic problem. This happens once per worker
  process and again after every worker restart. Everything after the problem's data arrives counts toward fit time.
  A worker may define `setup(state, options)`, which runs after `load` in every worker process; `ready` reports the
  seconds of both. With `runner.warmup: true` srbf sends one fixed problem (`srbf.warmup.warmup_sample`:
  \(1.5\,x_1 \sin(x_2) + 0.5\), 512 support and 512 validation points, seed 0) through the method's fit before the
  first timed problem and discards the answer: an in-process adapter's `evaluate_sample` once, after `prepare`, and a
  worker after every start, a restart after a crash, a timeout or a hang included (`SubprocessAdapter.warm_up`). The
  seconds of building and preparing the adapter and of every worker start, with its warm-up's time and error, go into
  `__meta__['setup']`, never into a `fit_time`. A failing warm-up is recorded and warned about; one that takes the
  worker down counts as a crash. `scripts/run_timing_ladder.py` turns the warm-up on in every timed unit; other runs
  leave it off by default (their times are not published, and it costs one fit at the run's budget per worker start).
- **`flash_ansr_worker`: a Flash-ANSR checkpoint in the flash-ansr and SimpliPy it was trained with.** The adapter type
  takes a `flash_ansr` block plus `python` (the environment's interpreter) and `simplipy_engine` (the judge's engine)
  and runs the checkpoint through the shipped worker `flash_ansr_worker.py` (no srbf in that environment). The worker
  returns the model's answer and every fitted candidate as infix in the problem's column names, constants at full
  precision, in a spelling SimpliPy 0.14 and 0.15 both read; `fit_time` is measured around the model's fit, as the
  in-process adapter measures it. `precision` (`auto`, `bf16`, `fp32`) is applied by a flash-ansr that has the
  setting, and otherwise by the worker under bf16 autocast with the same rule. The oracle, `complexity: ground_truth`
  and `candidate_store_dir` are refused: a worker never sees the ground truth. `srbf.config.flash_ansr_settings`
  resolves a `flash_ansr` block without importing flash-ansr, for both types. A worker that reports `ranking` and
  `inference_precision` in its `info` has them recorded in `__meta__` like the in-process adapter's.
  `configs/evaluation/scaling/flash-ansr-v25.0-T8-3M-worker_srbf.yaml` runs T8-3M this way on the whole suite.
- **`srbf_worker_helpers.prefix_to_infix(tokens, names=None)`** renames variables (leaves only), writes `np.pi` and
  `np.e` as `pi` and `e`, puts a negative number in parentheses and refuses an unfilled `<constant>` or other special
  token.
- **`srbf.headline`: the front area and the time index.** `front_area(bits, fvu, l_lo=, l_hi=)` is the share of a
  problem's box that a run's candidates dominate: lengths on a log2 axis from the price of the support targets' mean
  (`lower_edge_bits`) to 26 bits per support point (`upper_edge_bits`), FVU on a log10 axis from 2^-52 to 1, computed
  from the staircase of the front. `time_index(budgets, times, areas)` is the front area averaged over log10 time from
  1 ms to 1000 s, linear between the budgets that every larger budget outlasts (`kept_budgets`); `budget_time` is the
  geometric mean of a budget's per-problem times, and `average_over_problems` averages the problems' values (one run
  per problem) over problem sets with `srbf.aggregate.average`. A new docs page, "The headline index", gives the definitions, the
  derivation of the edges and the sources.
- **Frozen draws: every method reads the same data** (`data_source.draws`, `srbf.frozen_draws`). With
  `draws: {root, repeat}` a run reads each problem's data from a render made once by symbolic-data
  (`symbolic-data render-draws`: fitting and held-out points, per-run values with their ground truth, a standard
  normal noise vector per side; a data catalog's rows of one pool draw) instead of drawing it. A noise level scales
  the stored vector (`y + s * std(y) * noise`, the definition of `noise`). The catalog is matched by the SHA-256 of
  its file; an absent catalog or repeat, a draws file that differs from the manifest, sampling that differs from the
  render, holdouts, or an output file holding rows of other draws are refused. Rows record `draws_sha256` and
  `draws_repeat`, `__meta__` records `draws` and the input `catalog_draws` (checked by paired comparisons), and
  `srbf merge` refuses shards of different draws. One draw per problem (`repeat: 1`) is the default.
- **An acceptance attempt gets at most 1,000 CPU seconds** (`srbf.headline.T_MAX`, the end of the index's time axis),
  measured on the machine that runs the check and not calibrated to the reference machine. At the cap the oracle is
  stopped in the middle of its restart (a profiling-timer signal, raised as `srbf.draw_acceptance.AttemptTimeout`; no
  thread or process is started) and the attempt fails with the kind `time`, recorded like the others (the attempts
  document's `failures`, the render's records, `draws_failures`); the next seeded attempt follows, `max_trials` stays
  the attempt limit, and a problem whose every attempt fails is flagged as before. The journal holds one line per
  attempt (its header names the layout, so a journal of one line per problem is refused), so a shard stopped by its
  job's time limit resumes at the next attempt of the problem it was judging; with workers, each attempt is a task
  and a problem's next attempt is queued when its last one comes back.
- **Frozen draws are accepted draws** (`srbf.draw_acceptance`, `scripts/accept_frozen_draws.py`). Each problem keeps
  the first seeded attempt (symbolic-data's `CatalogDraws`) on which its targets are finite with a defined FVU on both
  sides and, at some restart, the oracle (`type: oracle`: the ground truth with its constants refitted, no checkpoint)
  reaches numeric recovery on the held-out points with a refitted formula the judge recognizes; attempt 1 with the
  flag `formula_inherent` when none within `max_trials` does. The oracle runs restart by restart from seeded starting
  values and stops at the first restart that passes both (`srbf.oracle.first_recovery`); an attempt fails only when
  none of its 1,024 restarts does. Constant formulas and data problems are not checked. The script writes the attempts
  document symbolic-data renders with, which records the kind of each failed attempt (`failures`); `--shard K/N`
  splits the run into independent tasks, each resumable from its own journal, and `--merge` writes the document from
  their journals. Rows record `draws_attempt`, `draws_formula_inherent` and `draws_failures`, `__meta__.draws` the
  acceptance. Judging only the first restart that recovers numerically made the kept attempt depend on the oracle's
  seed where only a product or ratio of a law's constants is fixed by the data. Checked again at three oracle seeds on
  the ten problems where that was seen (21 attempts: seven AI-Feynman laws, the BMS prior expression, decomposable-NSR
  E9 and AI Feynman 2.0 table 4 equation 12), every attempt gets the same verdict at all three seeds, so each problem
  keeps the same attempt: attempt 1 for nine, attempt 3 for table 4 equation 12, whose first two attempts fail
  numerically at every seed. The passing restart came between the 3rd and the 716th of 1,024. `srbf.table.judge_snapshot` is the judge on one snapshot (what `judge_result_file`
  runs).
- **`model_adapter.seed` (flash_ansr)**: seeds every fit, so that the same problem gives the same answer.
- **Every candidate of every method, stored and judged by srbf.** A worker returns its own front (PySR's hall of fame,
  Operon's, DSO's and Bingo's Pareto fronts, QLattice's diverse models, TiSR's hall of fame) as `candidates` beside its
  `expression`, which stays the answer; Flash-ANSR and the sampling and enumeration baselines hand over every
  expression they fitted, and a method with one model has its answer as its only candidate. After each problem, outside `fit_time`, the run judges every candidate itself
  (price in bits by `srbf.pricing.price_bits`, FVU on the support and validation points by `srbf.metrics.numeric.fvu`,
  and a status) and appends them to `<result file>.candidates/<result file>.log`, one record per problem
  (`runner.candidates` moves the store or switches it off). `srbf.candidates.iter_candidates` and `load_candidates`
  read a run's judged candidates back as arrays; `rejudge_candidates` judges a stored run again when the judge
  changes. The worker protocol keeps at most 100,000 candidates of at most 10,000 characters per problem. Producing
  the front is part of `fit_time` for DSO and Bingo, which report their own.
- **`srbf rejudge <result files>`** judges the candidates stored with result files again with the installed srbf's
  candidate judge (`rejudge_candidates`), with the engine the store names or `--engine`; the exit code is 1 when a file
  has no stored candidates.
- **A time limit per candidate in the candidate judge.** A candidate the judge has not read, priced and evaluated within
  `srbf.candidates.JUDGE_TIMEOUT_S` (10 s) is `unevaluable`, with the reason, and the judge goes on with the next one,
  so one pathological candidate cannot stall a problem. The limit is the main thread's interval timer (`SIGALRM`):
  nothing is started that could outlive the candidate; a judgement off the main thread runs without a limit.
- **`srbf.aggregate`: the results site's averaging in the package.** `average(problems, kind)` averages per-problem
  run values over problem sets: `"mean"` (random-effects average, Paule-Mandel between-set variance), `"rate"`
  (beta-binomial), `"ratio"` (in log2, a geometric mean) or `"median"` (each set weighted as the average weighs it,
  Woodruff's interval), each with its 95 % interval over these sets and, from three sets, the range for one more set.
  `combine` and the rest of the site's reference (`scripts/site_random_effects.py`) moved here; that script now loads
  `src/srbf/aggregate.py` from its checkout, so the site and the package compute the same numbers.
- **Improvability, Validation (Mean Improvability).** `scripts/improvability.py`: a prediction's validation error
  against the best error a fixed pool reaches on the same problem and points, \((e - e^\ast)/\max(e, e^\ast)\) with \(e\) the RMSE
  in units of the targets' standard deviation (Erickson et al. 2025). Numerically recovered predictions tie (the error
  is floored at \(\sqrt{2^{-23}}\)), a failed prediction is 1, and a method outside the pool that beats it scores
  down to -1. The site export derives it for every run, with the
  release's public methods (without the Oracle) at every budget as the pool, and the explorer lists it under Fit Error;
  its mean over problems is the Mean Improvability.

### Changed
- **Documentation: the intervals of means fall short of 95 %.** docs/averaging.md, "Known limitation": measured coverage (75 to 94 %, lowest where subsets' spreads differ a lot), why, the three rejected fixes with their pre-registered criteria, and how to read the intervals; reproduced by `scripts/averaging_simulation.py coverage --seed 13` and `--seed 20261128`; one qualifying sentence in the site's guide.
- **Runs and `srbf table` write each problem's subset.** A problem names the subset of its benchmark in its catalog
  (the `subset` field of a yaml entry, or of a frozen problem's meta; symbolic-data's catalogs carry it from
  integration/0.19 on): a run stamps it on every row (`subset`, None where the catalog names none), and `srbf table`
  writes a `subset` column next to `benchmark`, read from the catalogs before judging as the benchmark is
  (`srbf.suites.catalog_subsets`, `catalog_subset_rows`, and `catalog_structure` for both with one report per
  unreadable catalog; `build_table(..., subsets=)`). A problem without the field is in the subset named after its
  catalog, as before; a subset must be a non-empty name without "/" (the site keys a subset's cells
  `<catalog>/<subset>`). The judged rows and the per-file cache hold neither column (`srbf.table.CATALOG_COLUMNS`).
  `srbf analyze -c` gives a snapshot without the column its catalog's subsets (by `eval_row_index`).
- **The explorer's tooltips count the subsets** ("N problems in B benchmarks, S subsets") wherever some benchmark has
  more than one; a release of one subset per benchmark reads as before.
- **Strict where it publishes: an unreadable catalog stops the table and the release.** `srbf table` stops before
  judging when a catalog's benchmark and subsets cannot be read, naming every such catalog
  (`srbf.suites.catalog_structure(..., strict=True)`, `UnreadableCatalogs`); `--lenient-metadata` writes the table
  with that catalog's benchmark and subset cells empty instead. `scripts/site_export_v2.py` refuses rows that name no
  benchmark or subset (`load_rows(..., strict=True)`, its default from the command line), so a table written before
  the `subset` column, or leniently, is not published with guessed structure; `--lenient-metadata` takes each
  catalog's name, as local builds may. `srbf analyze` keeps the fallback.
- **The time axis nests each problem in its own subset.** `scripts/site_timing.py` averages the seconds per problem
  over benchmarks > subsets by the problems' subsets (`over_sets(..., subsets=)`), as every other metric is averaged,
  no longer by catalog: `scripts/freeze_timing_subset.py` records each catalog's `subsets` in the timing manifest
  (`names`, and `rows` for more than one), a subset ladder's row is placed by its `source_row_index` and a whole-suite
  row by its `eval_row_index`. A manifest that records no subsets for a catalog makes it one subset, the time of the
  catalogs nested within their benchmarks to the last bit.
- **Averages have three levels: benchmarks > subsets > problems** (nested random effects). Within a benchmark, problems
  sit in subsets: the parts its authors published it in (a problem's `subset`, from its rows), else the catalogs it is
  stored in. The structure is fixed by the data, never chosen by looking at results; the spread between benchmarks and
  the spread between the subsets of one benchmark are estimated for every average and only set the weights, so subsets
  that really differ count more on their own and subsets that are alike collapse into their benchmark, with no
  threshold. Means: the three-level random-effects mean (subsets within a benchmark by weights
  1 / (tau_S^2 + v), benchmarks by 1 / (tau_B^2 + 1 / W_b)), both variances by Paule and Mandel's rule (tau_S^2 within
  benchmarks); rates: rho_S within benchmarks by Williams' rule, each benchmark as its effective counts (each subset's
  counts scaled by 1 / (1 + (n - 1) rho_S)), and the beta-binomial average over them with the score-test interval;
  medians and distributions weigh subsets the same way. Intervals count the sampling of problems within subsets, t on
  their degrees of freedom; the range for one more benchmark adds the spread of a subset. Without a benchmark of two
  subsets every number is the two-level one, to the last bit. A benchmark split over several catalogs is no longer
  merged into one problem set: its catalogs are its subsets. `srbf.aggregate` gains `combine_nested`, `nest`,
  `nest_sets`, `within_tau2`, `within_rho`, `effective_sets`, `nested_set_weights` and `average(..., subsets=)`;
  `Average` gains `n_subsets` and `subset_weights`, `Combined` `tau2_within` and `subset_weights`; `combine` is
  `combine_nested` with one subset per benchmark. `srbf analyze` reads a snapshot's `subset` column. The site export
  reads the rows' `subset` column: a catalog of several subsets carries `subsets` and `subset_rows`, and its cells,
  histograms and pair cells are also written per subset (`<catalog>/<subset>`); the explorer averages over benchmarks
  and subsets everywhere it averages, and `pairstats.js` cuts a subset's problems out of its catalog's files
  (`restrict`). The time axis nests catalogs within benchmarks. docs/averaging.md explains the three levels, the
  estimators, the literature and the simulations (`scripts/averaging_simulation.py`).
- **Results are averaged over benchmarks, not catalogs.** A benchmark stored in several catalogs for hosting or format
  reasons (a licence repository, `-restricted` or `-share-alike`; fixed-point companions, `-points`; its formula and
  data halves) is one problem set: its catalogs' problems are put together and every problem in it counts once, so the
  way a benchmark is stored no longer changes its weight. A catalog names its benchmark in the `benchmark` field of its
  metadata; a catalog without it is a benchmark of its own, as every catalog was before, and averages over such
  catalogs are unchanged. No benchmark is guessed from a catalog's name. `srbf.aggregate` gains `by_benchmark`,
  `merge_sets` and `average(..., benchmarks=)`; `srbf.suites.catalog_benchmark` / `catalog_benchmarks` read the field.
  `srbf table` writes a `benchmark` column next to `catalog` (`build_table(..., benchmarks=)`); the judged rows and the
  per-file cache do not hold it (`srbf.table.JUDGED_COLUMNS`, the columns `judge_result_file` returns), so a changed
  benchmark needs no file judged again, and `scripts/rekey_table_cache.py` carries a cache over this change.
  `srbf analyze` reads each catalog's benchmark from its metadata: `RunResult` gains `catalog` (by default the
  benchmark), `runs_from_config` sets both (or takes `benchmarks=`), a run manifest may give `catalog:`, export records
  carry it, and `per_benchmark_table(..., by="catalog")` keeps the per-catalog view. The site export names every
  catalog's benchmark from the rows, and the explorer averages over benchmarks everywhere it averages (means, rates,
  medians and distributions, ranks, paired differences, correlations); its problem-set picker and per-set rows stay
  per catalog, as views. The time axis (`scripts/site_timing.py`) averages over the benchmarks the timing manifest
  names (`scripts/freeze_timing_subset.py` records them). docs/averaging.md says what a benchmark is and why.
- **The oracle needs no checkpoint, tokenizer or vocabulary** (`model_adapter.type: oracle`, `srbf.oracle`,
  `configs/evaluation/scaling/oracle_srbf.yaml`, results under `results/evaluation/scaling/oracle/`). The oracle was a
  mode of the `flash_ansr` adapter (`generation_config.method: oracle`) that passed the ground truth through the T8-3M
  checkpoint's tokenizer, so a formula with a variable beyond `x17` or a token outside the vocabulary got no answer,
  and input columns beyond the 17th were cut. The type `oracle` frees the same literals (`mask_fittable`), keeps the
  structural ones as written and fits them through flash-ansr's own candidate path (restarts, canonical form, constant
  ladder, typed-span duplicate, ranking) with the same settings and restarts ladder (1 to 1,024); every spelling it
  fits goes to the run as a candidate. `first_recovery` runs the oracle restart by restart, each from its own seed, and
  stops at the first restart whose answer reproduces the held-out points and passes the caller's `accept` (the judge's
  symbolic recognition, for the acceptance of frozen draws). A `flash_ansr` block refuses `generation_config.method:
  oracle`. Measured on 243 problems of 24 srbf catalogs (attempt 1 of each frozen draw, 32 restarts, the same
  candidate seed on both sides): the candidate handed to the refiner is identical on 243 of 243; of the 235 problems
  both answer, 229 get the identical answer and candidate list, and the other 6 differ only through the constant
  ladder's seed, which the old mode derived from the candidate's token ids (with that seed restored, 235 of 235
  answers and 234 of 235 candidate lists are identical; the last swaps two lower-ranked candidates whose scores tie up
  to the target variance's last digit, which numpy and torch compute differently). Numeric and symbolic recovery agree
  on 235 of 235. `fit_time` no longer includes the checkpoint's encoder pass: at 32 restarts the mean CPU time per
  problem falls from 0.32 s to 0.25 s (median 0.092 s to 0.047 s).
- **A run that is to keep its candidates does not start without them.** A candidate store that cannot be opened, or an
  adapter without a SimpliPy engine to judge them with, stops the run with the reason before the method is prepared or
  fits anything, instead of warning and running without candidates; `runner.candidates: false` runs without them.
- **The PySR, TiSR and DSO workers warm up in `setup`, and only once.** Their throwaway fit (`warmup`, on by default)
  moved from `load` to the new `setup` hook, before the clock as before, and is skipped when srbf's warm-up problem
  follows (`runner.warmup: true`), which is a fit at the run's own options and compiles the same code; timing runs no
  longer warm these methods twice. A worker's `setup(state, options, *, warmup)` is told whether the warm-up problem
  follows (`init` carries `warmup`); a `setup(state, options)` is called as before. The run arms a worker-backed
  adapter with the warm-up before it starts its first worker.
- **One MDL unit, bits, everywhere.** The Flash-ANSR adapter's raw `predicted_mdl` and the `mdl` column of its
  `candidate_store_dir` store were flash-ansr's thousandths of a bit; both are bits now, as `derive_metrics` and the
  table report them, and the store's `run_meta.mdl_dialect.unit` says `bits`. `CandidateStoreReader.mdl_bits(block)`
  reads a store in bits whatever unit it states (a store without the statement holds thousandths of a bit).
- **One price for every expression, in bits.** `srbf.pricing.price_bits(engine, prefix)` is the only place srbf
  calls the engine's `complexity`: the table's MDL columns (`srbf.table.mdl_bits`), the `selection: {mode: mdl}` rule,
  `scripts/catalog_mu.py` and the headline box all price through it. `derive_metrics(..., engine=...)` without an
  `mdl_fn` now reports `predicted_mdl` and `ground_truth_mdl` in bits, as the table does (it reported thousandths of a
  bit); `mdl_ratio` is unchanged.
- **`srbf analyze` averages over benchmarks as the results site does.** `leaderboard`, `scaling_table`,
  `per_benchmark_table`, `export_data` and `build_report` no longer pool every expression of a run across its benchmarks
  with a bootstrap; each benchmark is a problem set, a problem's value is the mean of its runs (a problem is a catalog
  row, its runs the draws), and the benchmarks are combined by `srbf.aggregate.average`, so one large benchmark no
  longer decides a number. The kind of average follows the column (`metric_kind`: rates, ratios, the median for R²,
  the mean otherwise; `Metric.kind` overrides it). The columns change with it: a leaderboard has `<label>`,
  `<label> lo`, `<label> hi` and `n_benchmarks` (was `<label> median`); `scaling_table` and `export_data` carry
  `value` (was `median`). The `n_bootstrap` and `interval` parameters are gone; `bootstrap_report` itself is unchanged.
- **Documentation: how results are averaged, with the literature it rests on.** A new docs page, "How results are
  averaged", gives the explorer's method in full: the three steps, the random-effects average, the beta-binomial model
  for rates, medians, the interval about these problem sets and the range for one more set, the simulation behind the
  choice for rates, how the explorer's numbers differ from `srbf analyze`'s, and its sources. The site's guide keeps a
  short account of the steps and links to it.
- **Results site: rates are averaged by the beta-binomial model, and a single problem set shows its plain rate.**
  Rates were averaged on the logit scale, which needs a corrected rate, (k + 0.5) / (n + 1), for sets at 0 % or 100 %.
  The correction pulls a set towards 50 % by up to 0.5 / (n + 1): a single problem set showed 8 of 8 problems as
  94.4 % and 1 of 1 as 75 %. On the 2026-09 release 12,844 of 35,931 single-set cells were 5 points or more away
  from their plain rate. The sets' rates now follow a beta distribution and each set's count of solved problems a
  binomial; the likelihood is closed-form, so 0 % and 100 % enter as they are, and the average is the mean rate of a
  problem set. Its interval keeps the rule of every other metric (the spread held at its estimate, only the problems'
  sampling within each set); the range for one more set is the fitted beta distribution's 2.5 % to 97.5 %. One set
  alone is its plain rate with the Wilson interval. In a simulation on srbf's own set sizes (true rates fixed, problems
  redrawn), the corrected average missed by 5 to 6 points on average and its 95 % interval covered the truth in 6 to
  32 % of the repetitions; the beta-binomial average missed by 0.7 to 1.1 points and covered it in 93 to 96 %.
- **Results site: the Flash-ANSR prior starts unchecked in the explorer.** A method can be marked `off` in the exporter's
  `METHOD_STYLE`; the explorer leaves it out of its default selection, and a link naming it or its checkbox shows it.
  The prior is the first such method. The headline charts are unchanged. Saved explorer settings start over once
  (storage key .9), so an earlier visit cannot keep the old default.

### Fixed
- **The sampling and enumeration baselines record their answer at full precision.** `predicted_expression` and
  `predicted_expression_prefix` carried the constants rounded to two decimals (`get_expression`'s former default
  `precision=2`), so the table priced and judged a rounded formula while `y_pred` came from the exact constants. The
  answer is written as its candidate is, each constant the shortest string that reads back as the same float, and
  evaluates to `y_pred`.
- **A worker that crashes is recorded with its exit code.** A dying process's socket closes before the process can be
  reaped, so srbf could see the end of the stream first and record `worker exited (returncode None)`. srbf now waits
  up to two seconds for the worker to finish exiting before it reads the code.
- **Results site: the interval of a rate average near 0 % and 100 %.** The beta-binomial average's interval was the
  delta method on the log-odds, which fails where many problem sets sit at 0 % or 100 %: one success in 6,660 problems
  (E2E, Symbolic Recovery at 8 candidates) showed 0.05 % with an interval of 0 % to 88 %, and 104 of the 2026-09
  release's 1,267 rate averages had intervals wider than 50 points. The interval now inverts Rao's score test for the
  mean rate, with the beta's concentration refitted at each tested rate and the score's variance summed exactly over
  the sets' binomial counts: that case becomes 0.006 % to 1.5 %, and no rate average is wider than 50 points. In a
  simulation near the edges it held the value the average estimates 94 to 98 % of the time at every mean rate, on both
  29 and 192 problem sets. The averages are unchanged.

### Changed
- **Results site: the hybrid shown is Flash-ANSR T8-120M + PySR.** It replaces Flash-ANSR T8-20M + PySR on the page
  (`T8-120M-pysr` in the exporter's methods and the public guard's list). The 20M hybrid keeps its entry in a lighter
  purple for local exports and stays admissible to the guard. Like every method, the 120M hybrid shows a rung once that
  rung is complete, and on the time axis once the reference machine has timed it.

## [0.21.0] - 2026-09-28

### Added
- **Operon as a subprocess worker** (`worker: operon`): pyoperon 0.6.1's `SymbolicRegressor` in the configuration
  its first author published for benchmarking (NSGA-II on R² and length, one Levenberg–Marquardt step per individual,
  population 1,000, length at most 50, depth at most 10, MDL selection from the Pareto front), without its
  hyperparameter search. srbf sets the operators and a budget in evaluations (rung files `evals_<n>.pkl`); the whole
  Pareto front is stored.
- **DSO as a subprocess worker** (`worker: dso`; DSO v3.0.0 in its own Python 3.7 environment,
  `scripts/envs/build_dso_env.sh`): `options.arm: dsr` runs DSO's shipped regression defaults, `udsr` the uDSR paper's
  benchmark configuration (uDSR\*: priority-queue training, GP-meld, the LINEAR token). Three patches, documented in
  `docs/models.md`: GP-meld evaluates the trees it breeds, LINEAR's inverse table gains `neg` and `n4`, and a GP-meld
  clone shares the primitive set. On the NGGP Nguyen anchor the uDSR\* path recovers 14 of 15 runs.
- **GP-GOMEA as a subprocess worker** (`worker: gpgomea`): the original GP-GOMEA at commit 6a92cb6, the one SRBench 2021
  ran, in its first author's benchmark configuration. Its protected operators are written as the functions it
  computes, and the linear-scaling coefficients are recomputed in float64. On SRBench 2021's Feynman protocol it
  recovers 71.7 % (published: 70.9 %).
- **RILS-ROLS as a subprocess worker** (`worker: rilsrols`): rils-rols 1.6.7 in its first author's SRBench
  configuration, with an output-only patch that prints constants at full precision; the budget is fit calls
  (`evals_<n>.pkl`). On Feynman it recovers 81.7 % (published: 82.59 %).
- **The Flash-ANSR oracle**: with `generation_config.method: oracle` (flash-ansr's `OracleConfig`), the Flash-ANSR adapter
  hands the model each problem's ground truth as its only candidate, which shows how well the fitting does when the
  form is given. A ladder over the refiner's restarts (`restarts_<n>.pkl`,
  `configs/evaluation/scaling/flash-ansr-v25.0-T8-oracle_srbf.yaml`).
- **`srbf table`** judges result trees (every method, draw, catalog, rung and shard) into one CSV with every metric, in
  parallel and with a per-file cache. With `scripts/site_timing.py` (the time axis from reference-machine result files;
  `--pattern` names a method's own rung files) and `scripts/catalog_mu.py`, the results site is rebuilt from the result
  files with srbf alone.
- **QLattice as a subprocess worker** (`worker: qlattice`): feyn 3.5.0 through its authors' SRBench loop (200 epochs,
  at most 10 edges, `wide_parsimony`, squared error). srbf sets the operators, the budget (`n_epochs`, rung files
  `epochs_<n>.pkl`) and the seed; the answer is the first model the loop returns, written at full precision, with
  feyn's protected functions written out where they clip. `scripts/envs/build_qlattice_env.sh` builds a pinned
  Python 3.12 environment; feyn runs offline without a licence key (CC BY-NC-ND 4.0: research use). On SRBench 2025's
  first-principles data it reproduces the published QLattice accuracy: mean mid-rank 0.41 among the published runs
  (2 epochs: 0.07).
- **The `flash_ansr_hybrid` adapter type is built in again.** The hybrid method moved into flash-ansr 0.19
  (`flash_ansr.hybrid`); srbf's adapter hands it each problem through its evaluation path (`HybridRegressor.solve`)
  and records the answer like every adapter. Configs that named the private plugin (`hybrid_adapter:build`) use
  `type: flash_ansr_hybrid`. `pip install srbf[hybrid]` brings flash-ansr with PySR; flash-ansr 0.19 is allowed.
- **`srbf table` stores the expressions it judged:** `predicted_expression` (in the ground truth's variable names and
  the engine's spelling) and `ground_truth_expression`, as prefix tokens at full precision.
- **The results site's Predictions view:** one problem at a time, the true formula and every method's formula, typeset,
  with whether each recovered it. `scripts/site_export_v2.py` writes one file per method, problem set, budget,
  finished run and block of 500 problems; a finished file never changes.
- **`srbf status -c CONFIG`**: how far every run of a config is (`done`, `started`, `not started`, with the
  row counts), without loading a model; the exit code is 0 when every run is done.
  `Benchmark.runs_from_config(..., build_adapter=False)` is the same from Python.
- **An adapter from your own package**: `model_adapter.type: mypackage.module:function` names a builder
  function; nothing in srbf has to be edited for an in-process adapter.
- **What a worker reports about itself is stored with the results**: `__meta__["worker"]` holds the return
  value of the worker's `info()` (its interpreter, package versions, checkpoint).
- **Symbolic recovery at three levels of masking.** `symbolic_recovery` masks every number (the structure is
  the ground truth's); `symbolic_recovery_mask_fittable` masks only the fittable constants, so exponents and root
  indices have to be the ground truth's as well; `symbolic_recovery_mask_none` also asks for the constants, measured as
  numeric recovery is. Each level implies the one before it, and agreement at a stricter level is a witness
  at the looser one. The two new columns need an engine.
- **`precision_score`, `recall_score` and `edit_distance_norm`** among the derived metrics: the two parts of
  the token F1, and the edit distance over the length of the longer sequence.
- **The documentation is tested against the package** (`tests/test_docs.py`): every command, flag, adapter
  type, suite catalog and derived metric is documented; every documented flag, import and repository path
  exists; every example parses; and the site builds with broken links as errors.

### Changed
- **srbf no longer depends on flash-ansr, and its root is `SRBF_ROOT`.** `{{ROOT}}` in a config stands for the
  `SRBF_ROOT` directory (the current directory when it is unset); `FLASH_ANSR_ROOT` means nothing to srbf any more,
  so a script that set only it must set `SRBF_ROOT`. srbf reads its configs and resolves `{{ROOT}}` itself
  (`srbf.paths`). flash-ansr is an optional install, `pip install "srbf[flash-ansr]"`, needed only by the adapters
  built on it (`flash_ansr`, and `flash_ansr_hybrid` through `srbf[hybrid]`) and by the two baselines that fit their
  constants with its refiner (`lample_charton`, `brute_force`); they import it when they are built and say how to
  install it when it is missing. A run of any other method never imports it: the FVU the NeSymReS and hybrid adapters
  record is srbf's own `srbf.metrics.fvu`, and the run's provenance reads flash-ansr's version without importing it.
  Flash-ANSR checkpoints are downloaded with `hf download <checkpoint> --local-dir "$SRBF_ROOT/models/<checkpoint>"`.
  CI runs the suite with and without flash-ansr, and a test imports every srbf module where flash-ansr cannot be
  imported.
- **The results site averages over problem sets, with the problem as the unit.** A problem's value is the mean of
  its runs, and the catalogs are combined by a random-effects average (Paule–Mandel between-catalog variance,
  intervals over these problem sets, rates on the logit scale, ratios as geometric means), so erbench-syneq no longer decides
  a pooled number on its own; tables and tooltips add where one more catalog would fall. Paired contrasts compare
  every run of one method with every run of the other and test over catalogs (rates on the difference, other metrics
  on the per-problem superiority); ranks are built from the pairwise chances to beat, with Holm-corrected pairwise
  tests in place of Friedman and the Nemenyi critical difference. Two predictions that both meet Numeric Recovery tie
  in comparisons, and a failed run counts as worst in the medians, distributions, ranks and comparisons of log10 FVU
  and R². The time axis averages the catalogs the same way. `scripts/site_random_effects.py` is the reference; the
  site suite runs the page's own code against it.
- **`log10_fvu` is floored at the float64 epsilon** (`srbf.metrics.numeric.LOG10_FVU_FLOOR`, \(\log_{10} 2^{-52}
  \approx -15.65\)). An exact fit used to be \(-\infty\), which every mean left out, while the same formula written
  another way landed at finite rounding noise anywhere down to about \(-320\), which every mean took in: on the
  2026-09 board, 22 % of T8-120M's usable predictions sat below the float64 epsilon and at budget 128 values below
  \(-20\) made 45 % of its mean's sum. Below the epsilon the unexplained variance is smaller than about one rounding
  unit of the variance it is divided by, so all of these are one value now, and an exact fit counts in a mean.
  Blow-ups stay \(+\infty\). The judge's fingerprint changes, so `srbf table` re-judges its cache.
- **The results site is written for a first-time reader.** Every hint, popover, metric definition, method note and
  protocol text, and the prose below the explorer, say what they mean in plain words ("problem set", "budget",
  "run"; no pipeline vocabulary), with the longer explanations moved to a from-scratch "How to read the results"
  section. The Numeric Recovery threshold is described as what it is (FVU at most 2^-23: a typical error of at most
  0.035 % of the values' spread). A method missing at a budget is said to be not run there, or not finished yet;
  the export carries each method's planned budgets for that. `copy_lint.py` and a rendered-text test in the site
  suite keep the pipeline's words out.
- **A worker is handed the problem and nothing of the ground truth.** `meta` carries the problem's identifiers and
  sampling parameters (`benchmark_eq_id`, `eval_row_index`, `n_support`, `noise_level`, the variable
  names); the ground truth's skeleton, expression, constants and complexity stay on srbf's side.
- **Every method sees every column.** `drop_unused_variables` (and the PySR block's `padding`, and
  `remove_padding` of the NeSymReS and E2E adapters) selected the columns the ground truth uses before handing a problem
  over. The keys are still accepted, and ignored.
- **The documentation is rewritten**: a quickstart that needs no GPU and no model, a concepts page, a command
  reference, a metric reference with the definition of every derived column, the 29 catalogs with their
  sources and licenses, and one page each for running, results, paired comparisons, models, adapters and
  fairness.
- The results explorer lists a metric that repeats another in every published cell only once: recovery
  relative to the reference ground truth equals numeric recovery wherever the targets are computed from the ground truth.
- The tables and figures of `srbf.analysis` take a metric by the name of its column as well as a `Metric`.
  The report's table shows its `Scaling` column only when a run has a ladder.
- `scripts/run_timing_ladder.py` measures on any machine; `--host NAME` restricts it to one.
- **Rung-file names live in `srbf/rungs.py`**, and they and the out-of-process workers are left out of the judge's
  fingerprint: a new budget unit or a new worker no longer re-judges every cached file.

### Fixed
- **E2E's and NeSymReS's square roots and absolute values are read.** Both baselines print through SymPy, which
  spells `sqrt(u)` and `Abs(u)`; the engine spells `rootn(u, 2)` and `abs(u)` and kept the unknown names as bare
  tokens, so such a prediction had no description length and could never match its ground truth: 29,289 of E2E's
  139,348 usable predictions (21 %) and 917 of NeSymReS's. The in-process adapters now store the engine's spelling
  (`srbf.spelling.engine_spelling`, as the subprocess adapter already did), and `srbf table` rewrites the files
  written before. The judge's fingerprint changes, so the table re-judges its cache. A prediction that also carries a
  function outside the vocabulary (SymPy's `conjugate`) keeps its square roots as written instead of failing the whole
  file: the first re-judge lost three E2E files that way.
- **The results site's paired wins and losses count better and worse.** `scripts/site_export_v2.py` counted a
  problem as a win when the method's value was higher than the baseline's; for an error (log10 FVU) that is a loss,
  and for a ratio whose ideal is 1 the sign says nothing. They are now oriented by the metric's own terms (lower
  error, ratio closer to 1), the same rule the ranks use, and the sign test reads them.
- **The shards of one unit no longer race on the candidate store's manifest.** Every shard of a unit writes the
  manifest of the unit's store directory; the temp file they renamed had one shared name, so two shards renaming
  at once ended one of them with `FileNotFoundError` after hours of work. The temp name now carries the writer's
  identity, and a manifest that cannot be written is a warning: the manifest is advisory, the reader globs the
  directory.
- **Symbolic recovery judges ground truth and prediction by one function.** Both are brought into canonical form with
  their numbers, then every number is masked (`pi` and `e` included) and the skeleton is simplified and masked
  until it stands still. Before, the ground truth was judged in the form its catalog wrote and a number that
  simplification wrote itself stayed unmasked, so `x1 * x1` and `x1 ** 2`, `pow(u, 0.5)` and `rootn(u, 2)`, or
  `x2 * x4 / (c * x4 ** 3)` and `c * x2 / x4 ** 2` were different skeletons: a prediction in the other spelling
  could not be recovered symbolically. A match of the skeletons as written counts as well, since no simplifier
  is complete. `skeleton_simplified` holds the ground truth's judged form.
- **What a failed problem counts in an analysis metric follows from the metric's range.** `derive_metrics`
  wrote the worst fit into a problem without a prediction (FVU infinite, R² 0) and left the structural columns
  empty, so a mean R² mixed how often a method returns a prediction into how well it fits, and a mean token overlap rose
  when a method failed on the hard problems. A failed problem counts 0 in the overlaps, whose range ends there:
  `f1_score`, `precision_score`, `recall_score` and the three variable-set columns
  (`srbf.result_processing.WORST_VALUE`). No other analysis metric is filled in: most can be arbitrarily
  bad, and a failed problem has no value there (`None`, NaN in the fit columns). A problem is failed when `prediction_success` is false, whatever text the method left behind.
  `derive_metrics(..., impute_failed=False)` leaves the failed problems out of every analysis metric.
- **A failed prediction has recovered nothing.** `numeric_recovery_*` and `numeric_recovery_relative_*` are
  false for a problem whose `prediction_success` is false, whatever values the method left behind.
- **R² has no floor.** `r2_*` is `1 - FVU`: negative for a prediction worse than the mean predictor, `-inf` for a
  non-finite one. It was clipped to `[0, 1]`. One diverging prediction decides a mean of it, so `srbf analyze`
  reports its median (`Metric(..., statistic="median")`).
- **The precision of an empty prediction is 0**, not NaN (`srbf.metrics.precision`).
- **A method that raises has failed the problem.** An exception escaping an in-process adapter was recorded as a
  placeholder row, which every summary leaves out; it is a failed prediction, a miss on every rate, like a
  failure the adapter reports itself. A placeholder marks only a problem the catalog could not pose.
  `derive_metrics` reads such a row in a result file of an earlier version as the failed prediction it is.
- **Symbolic recovery of a failed prediction is a miss.** `derive_metrics` wrote `None` for a problem
  without a prediction, so `bootstrap_report`, `srbf analyze` and the paired reports computed symbolic
  recovery over the successful predictions only, while numeric recovery counted every problem. Both are
  rates: a method that returns nothing has missed.
- **A prediction may use SymPy's spellings.** `sqrt(u)`, `Abs(u)` and the constant `E` are read; a prediction that
  uses a function the judge does not know fails with a message that names it.
- **A shard without problems leaves its file.** A one-expression catalog split eight ways has seven empty shards;
  they wrote nothing, and `srbf merge` then reported them missing. They write an empty shard file, and
  `srbf merge` takes the columns from the shards that hold rows.
- **`{{ROOT}}` means the same directory everywhere a config names a file.** It was left as it is in
  `data_source.catalog`, in `holdouts` and in a worker's `options` and `env`; it is replaced there too, and a
  catalog path may start with `~`.
- **A run started from Python documents itself like `srbf run`.** `Benchmark.run()` on a benchmark built from
  a config file stored only the provenance label, and resuming a file written by the command line replaced
  its record of what ran. It now stores the config, its hash, the versions, the git state and the inputs.
- `scripts/audit_pysr_maxsize.py` reads the expressions with the engine the catalogs are judged with and audits any
  catalog (`--catalogs`, `--suite`, `--maxsize`).
- `srbf new` printed the `{{ROOT}}` token of the config language inside a shell command, and `srbf run -v`
  inside the path it reported; both print the real path. `srbf analyze` wrote `nan` as the budget of a
  method without a ladder when it stood next to one with a ladder.

### Removed
- The results site's 2026-07 (paper) release: its explorer, data and prose. Its links open the current page.
- The scaling configs of the `v25.0-T7` checkpoints; the `v25.0-T8` configs are the reference.

## [0.20.3] - 2026-09-19

### Added
- **A second sign of a hang: overdue** (opt-in: `hang_overdue_factor` on a worker-backed adapter). A worker
  can be stuck while busy, and then no CPU measure tells it from a healthy one: PySR's stalls are one
  thread, after the search has ended, turning a pathological hall-of-fame entry into sympy, which is what
  a one-iteration fit looks like anyway. Time gives it away. A problem is overdue after
  `max(hang_overdue_floor_s, hang_overdue_factor x the median answered request of the run)` (floor 60 s),
  once `hang_overdue_min_history` requests (10) have answered; it is then handled like any other hang:
  retried once in a fresh worker, failed on the second, logged with `kind: overdue`, its seconds and the
  limit. The limit scales with the rung by construction. `make_pysr_suite_config.py` turns it on (30 x).

## [0.20.2] - 2026-09-19

### Added
- **A hang policy for out-of-process workers** (opt-in: `hang_after_idle_s` on a worker-backed adapter).
  While a problem is in flight, the worker's process tree is sampled from `/proc`; less than
  `hang_idle_cpu_s` CPU seconds (default 1) over `hang_after_idle_s` seconds of wall is a hang, and so is a
  missed hard `timeout`. The problem is retried once in a fresh worker and a second hang fails it. Every
  hang is written to `hang_log` (JSON lines: problem, attempt, kind, seconds, CPU in the window, outcome)
  and counted in the row's `worker_hangs`. Hang restarts do not spend `max_restarts`, which stays the
  budget for crashes. Without the key nothing changes.
- **PySR on the whole suite, on the reference machine.** `scripts/make_pysr_suite_config.py` writes one
  experiment per catalog with the data sources and runners of a Flash-ANSR scaling config, PySR with
  upstream defaults, the iteration count as the ladder, and the hang policy on (60 s);
  `scripts/run_timing_ladder.py --full-suite` runs such a config unit by unit on whole catalogs.

## [0.20.1] - 2026-09-19

### Changed
- **Timing read-out: failures do not count towards the time.** `scripts/timing_readout.py` drops
  every row that carries an error or `prediction_success: False`, whether or not a `fit_time` was
  recorded, so the reported seconds are the mean over the problems a method answered. Before, a fit
  that returned without a surviving candidate was still counted.
- **`scripts/site_export_v2.py` publishes no as-run wall clock:** `fit_time` and `generation_time`
  are no longer release metrics; the only time a release carries is the reference-machine table.

## [0.20.0] - 2026-09-16

### Changed
- **flash-ansr 0.18: the two-part code is the ranking.** Pin `flash-ansr>=0.18,<0.19`. Every shipped
  scaling config ranks with `ranking: {mode: mdl}` -- flash-ansr's two-part code
  `(n/2) log2 FVU + bits` -- instead of the fixed
  `mdl_strength: 1.0e-2` (S0) they carried before; a config that still names `mdl_strength` runs
  the fixed weight, so the old numbers stay reproducible on request. Result files record the
  ranking as before (`mdl_strength: null` = the two-part code).

## [0.19.0] - 2026-09-14

### Changed
- **flash-ansr 0.17 API.** The Flash-ANSR adapter is built from `refine`, `ranking` and `compute`
  mappings (`FlashANSR.load(..., refine=, ranking=, compute=)`), the sampling policy from a
  `SoftmaxSamplingConfig` / `PriorSamplingConfig` (`draws`, `emission`, ...), and every problem runs
  through `model.fit(X, y, variable_names=..., draws=..., complexity=...)`; candidate curves and the
  per-rank ledger are read from the returned `FitResult` (`result.predict(X, rank=...)`). Requires
  `flash-ansr>=0.17,<0.18`.
- **`draws` replaces `choices`** in every evaluation config (`configs/evaluation/scaling/*.yaml`,
  `scripts/make_scaling_configs.py`); a config still spelling `choices` is refused with a `ValueError`.

## [0.18.0] - 2026-09-12

### Fixed
- **`symbolic_recovery` judges both sides through the same simplify.** The ground truth's skeleton is
  simplified before the comparison (`pow x1 / <c> <c>` -> `pow x1 <c>`); a prediction whose canonical
  form is not strictly shorter was judged by its stored skeleton UNsimplified, so a prediction
  byte-identical to the ground truth (`pow x1 / 2 3`) was not exact. Every law with a rational
  exponent -- 396 of 6,660, 7 % of erbench-syneq -- was unjudgeable as exact, whatever the answer. The
  stored skeleton now goes through the same simplify on the fallback path. A second-stage metric over
  stored prefixes: re-derive, nothing needs re-running. Results judged under 0.17.x and 0.18.x are not
  comparable on those laws, which is what the minor bump marks.

### Added
- **Answer provenance in the flash_ansr adapter's rows:** `predicted_typed_frozen` (predicted typed
  literals kept verbatim), `predicted_typed_thaw` (a thawed duplicate: the typed token indices it
  re-fitted; None otherwise) and `predicted_spelling` (the constant ladder's re-spelling record) for
  the rank-0 answer, from flash-ansr >= 0.16.1 (whose ladder children carry the thaw mark). Pin
  `flash-ansr>=0.16.1,<0.17`.

## [0.17.0] - 2026-09-12

### Changed
- **Evaluates flash-ansr 0.16** (`flash-ansr>=0.16,<0.17`). flash-ansr 0.16.0 keeps the numbers a
  model predicts in a mixed emission (0.15.x post-processing deleted them from 72 % of valid
  candidates) and defaults to `refiner_typed_spans='freeze_then_free'`, so every flash-ansr arm
  evaluated under this srbf draws from a different candidate pool than under 0.16.x; results
  across the two are not comparable, which is what the minor bump marks. Nothing in the driver,
  the metrics or the judge changed.

## [0.16.1] - 2026-09-11

### Fixed
- **The judged skeleton is the canonical form the prediction was priced as.** flash-ansr < 0.15.2
  emitted a fitted candidate as its skeleton with the numbers filled in, so a factor the fit made
  cancel (`exp(-x^2) * tanh(x)^2 / tanh(x)^2`) or a constant the fit made fold stayed in the spelling
  while the certified price had collapsed it -- and `symbolic_recovery`, a masked-skeleton identity,
  missed the recovery. `derive_metrics` now judges the masked, simplified skeleton of the prediction's
  canonical form whenever that form is strictly shorter than the emitted one (the stored skeleton
  stays under `predicted_skeleton_prefix_as_emitted`), so files from before and after flash-ansr
  0.15.2 are judged alike. Measured on the T8-20M r = 0 readings (766 problems): symbolic recovery
  9.3 % as emitted -> 13.2 % canonical. Numeric metrics and the MDL price are unaffected.

## [0.16.0] - 2026-09-11

### Changed
- Maintenance release: the adapter registry was restructured. Evaluation behaviour is unchanged.

## [0.15.1] - 2026-09-11

### Fixed
- **Predictions read from infix carried the raw reader tokens.** The out-of-process PySR adapter, E2E and NeSymReS turned the method's infix string into a prefix with simplipy's
  raw `infix_to_prefix`, whose output spells a power as `**` and a negative literal as `neg` -- tokens the
  engine's `simplify` and `complexity` refuse as malformed. Numeric metrics were unaffected; exact symbolic
  recovery and the MDL price silently dropped every such row. The adapters now use the engine's documented reader, `read_infix`, which returns the engine
  grammar (`pow`, signed literals); `derive_metrics` converts the stored prefixes of results already on disk
  through `engine.convert_expression` before judging or pricing them (`convert_fn`, the identity on prefixes
  already in the grammar). Decontamination reads its alternate renderings the same way.

## [0.15.0] - 2026-09-10

### Changed
- Requires `flash-ansr>=0.15,<0.16` (the constant ladder and the shared prefill in the sampler).

### Added
- **flash-ansr's constant ladder is configurable and its rows are stored.** A `constant_ladder`
  block under `model_adapter` (or `evaluation_config`) is passed through to `FlashANSR.load`
  (`true`, `false`, or a mapping; absent = flash-ansr's own default, which is ON with the surprise
  rule, over every candidate). The candidate store gains two columns for the
  re-spelled variant rows the ladder adds beside their parents: `spelling` (the re-spelling record,
  `''` for a fitted draw) and `parent` (the store row of the beam the variant came from, `-1`
  otherwise); the store's `run_meta` records the ladder settings so a reader knows whether such
  rows can exist. Skeleton, MDL and constants of a variant flow through the existing columns.

### Changed
- The shipped scaling ladder gains the 65,536 rung (powers of two to 16,384, then 65,536) for every
  arm; `flash-ansr-v25.0-T8-20M` and `flash-ansr-v25.0-T8-120M` join the generated model arms; the
  prior arm caps its attempts at 524,288 per problem (`max_tries`), so a one-column problem that
  starves of unique draws stops instead of spinning.

### Added
- `scripts/run_calibrated_ladder.py`: the calibrated protocol -- a scaling config's experiments x rungs run
  sequentially on one machine, the whole suite up to a rung (default 4,096) and a deterministic stratified
  subset above it (shard 0 of N per catalog, N by catalog size), `--refiner-workers` pinned into the recorded
  config, markers and resume.
- **MDL ratio.** The derived metrics carry `predicted_mdl`, `ground_truth_mdl` and `mdl_ratio`:
  the description length of the realized predicted expression over that of the ground truth, in
  the engine's own measure (`complexity`, milli-bits: certified, f64 parse, Default canon; the
  price the flash-ansr ranking modes score with). A prefix that still carries a `<constant>`
  placeholder is not priced, and "MDL ratio" is among the report's default metrics.
  `derive_metrics`/`compute_derived_metrics` take `mdl_fn` for a pricer other than the engine's.

## [0.14.0] - 2026-09-07

### Added
- **Out-of-process model adapters** (`model_adapter.type: subprocess`). `srbf` starts a
  standard-library-only worker (`srbf/worker/runner.py`) inside the interpreter you name and
  exchanges one problem at a time with it over a local socket (the worker's stdio is captured, never parsed), so a method runs against its own
  package versions while `srbf` stays on its pins. A worker is a Python file with
  `fit(x, y, *, x_val, variables, meta, options, state) -> {"expression": ...}` and optional
  `load`/`info`; `srbf` parses, evaluates and judges the returned expression with the run's
  engine, restarts a crashed or timed-out worker within `max_restarts`, and records every
  failure as an error row. Keys: `worker`, `python`, `options`, `simplipy_engine`, `timeout`,
  `startup_timeout`, `env`, `cwd`, `drop_unused_variables`, `max_restarts`, `worker_log`.
  `srbf_worker_helpers` (importable in the worker interpreter) respells the pre-0.12 simplipy
  vocabulary and renders prefix tokens as infix. The benchmark loop closes the worker however
  the run ends.

- **Sharded runs.** `srbf run --shard K/N` evaluates every N-th problem from K, writes
  `<output>.shard-K-of-N.<ext>` and resumes on its own; `srbf merge -o <output> <shards...>` puts
  the shards back into the unsharded file (one `count`, distinct indices, identical columns,
  disjoint `eval_row_index`, rows ordered by it; `--allow-partial` records a gap in `__meta__`).
  `CatalogSource` takes `shard=(index, count)`; `Benchmark.from_config` scales an explicit total by
  the shard's share and stamps `shard` into `__meta__`.

- **The contributor path is four commands.** `srbf new <name>` scaffolds an adapter (a worker
  with a placeholder `fit`, its whole-suite config, an environment recipe and a smoke test; `--repo`
  writes them into the checkout layout a pull request wants, `--python` names the interpreter);
  `srbf check -c <config>` walks the config end to end on a few real problems, one step at a time
  (provenance label, output directory, worker and interpreter, engine, catalog, adapter, fit,
  derived metrics), printing `ok`/`FAIL` with the fix beside each step and exiting non-zero on any
  failure; `srbf analyze -c <config> [--model NAME]` derives the report's runs from the config
  (experiments x sweep rungs whose outputs exist) instead of a hand-written manifest, and several
  `-c` render side by side. `srbf.testing.fit_once` runs one toy problem through a worker for its test.

- **`suite:` config shorthand.** One `run:` template plus `suite: srbf` (or a catalog list) expands
  into `experiments:` with one entry per catalog, `data_source.catalog` filled in and `{catalog}`
  substituted in every string, sweep values included; `srbf.suites.SRBF_CATALOGS` is the suite.

- The worker registry is a scan of `srbf/worker/models/*_worker.py`, so a merged
  `<name>_worker.py` is `worker: <name>` without a code change. `CONTRIBUTING.md` and a pull-request
  template carry the checklist.

### Fixed
- `srbf analyze` defaulted to the retired `dev_7-3` engine, which simplipy 0.14 refuses to load;
  the default is `acj-5-4-llm`.
- A worker log under a directory that did not exist yet failed the first run; the directory is
  created.

### Changed
- **PySR runs as a worker.** `type: pysr` keeps its keys and now launches the shipped
  `srbf/worker/models/pysr_worker.py` in a subprocess (`python:` names the environment that has pysr
  and Julia); the in-process `PySRAdapter` is gone.

## [0.13.0] - 2026-09-05

### Added
- **`r2_fit` / `r2_val`**, the coefficient of determination, and "R² (val)" among the default
  summary metrics. Defined as `1 - fvu` under FVU's own numerics (a recovered fit reads exactly
  1.0) and clipped to [0, 1], with a failed or non-finite prediction counting 0, which is the
  convention under which the literature reports a mean R² across problems. It separates methods
  far less than recovery or log FVU, and is reported because readers expect it.

### Changed
- **The shipped scaling ladder stops at 16,384 choices** (was 262,144), ten draws per expression
  on every rung: about two minutes per problem at the top rung, the budget the full-suite
  campaign runs at. The longer rungs are deferred.

### Fixed
- **`--sweep-filter` matches the rung it names.** A zipped `!sweep` axis was labelled by its
  first co-named sweep in document order, which in every shipped scaling config is the
  `problems_per_expression` column (`10` on all but the last rungs), so `--sweep-filter ladder=32`
  resolved zero runs. The label is now the value that tells the rungs apart (the `choices` /
  `samples` / `niterations` ladder); an axis without such a node keeps its first sweep's value.

## [0.12.0] - 2026-09-05

The release that pairs with flash-ansr 0.14: the third model generation, its reference checkpoint
`psaegert/flash-ansr-v25.0-T7-3M`, and the three candidate-ranking modes. Requires
`flash-ansr>=0.14,<0.15`, `simplipy>=0.14.6,<0.15` and `symbolic-data>=0.18,<0.19`.

### Added
- **A shipped evaluation of the reference checkpoint**:
  `configs/evaluation/scaling/flash-ansr-v25.0-T7-3M_fastsrb.yaml` sweeps the sampling budget on
  FastSRB with the application-mode settings (fittable emission and refine scope, MDL ranking at
  1e-2 per bit, 8 restarts, a decode cap of 160 tokens) and reads the model from the directory
  `flash_ansr install` writes to.
- **`refine_scope` on the flash_ansr adapter config** (adapter key, falling back to the
  evaluation config): which literals of a candidate the refiner may move. `'fittable'` (default)
  fits every `<constant>` slot plus every spelled literal a constant optimizer can move and keeps
  the typed literals, `pow` exponents and `rootn` indices, as the model spelled them;
  `'placeholders'` fits only the slots; `'all'` frees every literal. Rides on
  `FlashANSR.load(refiner_scope=)`.
- **Decontamination verification** (`python -m srbf decontamination -t <training catalog yaml>
  [-b name ...] [-o report.json]`; library: `srbf.decontamination.verify_decontamination`): probes
  every benchmark problem against the training catalog's registered holdout via `is_held_out`
  (the training-time sampler's own family quotient) and reports per-catalog coverage (total /
  held / missed / black-box / unparseable). Fail-closed: a problem whose tokens cannot be probed
  counts as unverified, never as covered; exit code 0 only when every probe-able benchmark problem
  is verified held out.

### Changed
- **`ranking:` is required on a flash_ansr adapter** (under `model_adapter`, else under its
  `evaluation_config`; an adapter-level block replaces the other outright), strict inside: `mode`
  (`mdl` | `weighted` | `pareto`) plus that mode's knobs (`mdl_strength`; `weights`; `metrics` +
  `tie_break`), validated through flash-ansr's own `resolve_ranking`. **Breaking:**
  `node_penalty`, `constants_penalty`, `likelihood_penalty`, `mdl_penalty` and the never-read
  `parsimony` / `length_penalty` now raise at every layer, naming the replacement. Every srbf
  flash_ansr run before this release ranked at an effective length penalty of 0.0 while its config
  said `parsimony: 0.05` (a key the adapter never read); the block exists so a run has to say how
  it ranks. The resolved values are written to `__meta__['ranking']` and to every row's `ranking`
  column (the three penalty columns are gone); rows also carry `predicted_mdl`,
  `predicted_n_nodes` and `predicted_pareto_rank`. The refiner baselines keep their own
  `node_penalty` / `constants_penalty` / `likelihood_penalty` and report them as a `weighted`
  ranking record.
- **The default `emission` is `'fittable'`** (was `'constants'`): the application mode, in which
  the model spells the typed literals and leaves every fittable constant as a placeholder that
  the refiner fits from random inits. Configs that want the unflagged format say
  `emission: constants` explicitly.
- **Provenance names both checkouts.** The srbf checkout is found by walking up to `.git` (the
  fixed `parents[3]` pointed above the repo, so every `__meta__['git']` written so far was
  empty); `git_flash_ansr` records the model code's checkout; `env` carries the flash-ansr,
  simplipy and symbolic-data versions; the model's `model.safetensors` is hashed.
- **The save-all candidate store carries the re-ranking substrate.** With `candidate_store_dir`
  set the adapter asks `infer(top_k='all')` and writes, per candidate, `n_nodes`, `n_constants`,
  `mdl`, `score`, `pareto_rank`, `rank` (from flash-ansr's ledger) and `fvu_val`,
  `recovery_fit`, `recovery_val` (from every candidate's predictions through
  `srbf.metrics.numeric`); the manifest's `run_meta` holds the run's ranking, the mu dialect and
  the simplipy version. A store written without the flag is unchanged.
- **Constants reach the evaluation record at float64.** The coercion between a
  `symbolic_data.Problem` and the eval record matches the generator's storage width, so a
  constant is benchmarked at the precision it was realized at. Fit-quality tolerances are
  unchanged: `is_perfect_fit` and the reference-FVU noise floor still use float32 epsilon, which
  is a bar on agreement, not a storage width.
- **The shipped baseline configs pin the `acj-5-4-llm` SimpliPy engine** (was `dev_7-3`, a
  generation-1 artifact that `simplipy>=0.14` refuses to load). The engine canonicalizes and
  simplifies every method's predictions for the recovery metrics, so it is part of the protocol:
  one engine for the reference checkpoint and the baselines alike. Results produced under
  `dev_7-3` are not comparable with new runs without re-running.
- **Dependencies.** `flash-ansr>=0.14,<0.15` (the ranking modes, `refiner_scope`, safetensors
  checkpoints), `simplipy>=0.14.6,<0.15`, `symbolic-data>=0.18,<0.19`.

### Removed
- **Retired evaluation configs cut from `configs/evaluation/`** (91 files; git history is the
  archive): every config referencing a retired catalog (`v23-val`, `lample-charton-v23`), pinning
  a flash-ansr v23 checkpoint (flash-ansr 0.14 refuses these at load), or requesting the retired
  `method: beam_search`. The shipped configs are the FastSRB arms: the reference checkpoint and
  the PySR, NeSymReS and E2E baselines. The schema gate
  (`tests/test_eval/test_scaling_configs.py`) accepts `fastsrb` as the only shipped catalog.

## [0.11.1] - 2026-07-10

FVU hardening parity with flash-ansr 0.11.0 (the 2026-07 reconciliation): the evaluation-side `fvu` adopts
the research-hardened implementation, baseline selection variance switches to `ddof=0`, and the flash-ansr
pin floor moves to `>=0.11` (corrected scoring semantics; 0.10-era selection scores are not comparable).

### Changed
- **`metrics.numeric.fvu` hardened** (finite paths byte-identical): squared-residual UNDERFLOW guard on
  tiny-magnitude targets (un-squared max-residual check distinguishes a genuine perfect fit from
  underflow; scale-invariant `_normalized_by_gt` fallback shared with the overflow guard), rescaled-sum
  underflow guard (FVU is never NaN), object-dtype/list inputs -> `inf` via coercion `try/except`,
  `ss_tot` finite check in the normalizer, and `@np.errstate` to silence the intentionally-probed numpy
  warnings. Keeps 0.11.0's empty-array guard and `bool()` cast.
- **Baseline selection variance `ddof=1 -> ddof=0`** (`baselines/_base.py`), matching the evaluation-side
  FVU definition and flash-ansr 0.11.0's selection variance, so selection-FVU == eval-FVU family-wide.
- **BREAKING (transitive): `flash-ansr>=0.11`.** Forces the corrected candidate scoring (scale-invariant
  `compute_fvu`, `score_from_fvu` ranking fix). Numbers produced against 0.10.x are not comparable by
  default; see the flash-ansr 0.11.0 changelog.

### Added
- `tests/fixtures/golden_baseline_results.json` re-recorded under 0.11 scoring semantics (the ddof=0 shift scales every selection FVU by n/(n-1); verified quantitatively before re-recording).
- `tests/test_fvu_correctness.py`: the cross-path FVU consistency suite (scale-invariance, tiny-magnitude
  regression, eval-never-NaN, non-finite-is-worst, input contract) ported from the research repo; asserts
  `srbf.metrics.numeric.fvu` and `flash_ansr.scoring.compute_fvu` agree on the reduced inputs.

## [0.11.0] - 2026-07-10

### Added
- **Reference-relative recovery (WP7 P0, real-data catalogs):** `CatalogSource` bridges
  symbolic-data 0.11.0's reference-law prediction arrays into per-row `y_ref`/`y_ref_val`
  columns (defaulting to the clean targets for synthetic problems), and
  `compute_derived_metrics` derives `reference_fvu_{fit,val}` (the accepted law's own FVU on
  the same target) plus `numeric_recovery_relative_{fit,val}` (candidate FVU ≤
  max(reference FVU, float32 eps); a RATE metric, failures = misses). On clean synthetic
  catalogs the reference FVU is exactly 0 and the relative criterion reduces elementwise to
  machine-precision `numeric_recovery` (regression-tested endpoint identity). The full R(ε)
  profile remains deferred; it is pure post-processing over these columns.
- **`gt_kind` bridged per row** (`exact` | `reference` | `none`; `exact` for older
  symbolic-data releases): metric regimes key on it — reference/black-box FVU is never pooled
  with exact-GT rows.

## [0.10.1] - 2026-07-07

### Added
- **PySR panel knobs + hall-of-fame persistence** (the WP3 selection-rule panel prerequisites):
  `model_selection` (default `'best'` = upstream), `parsimony` and the previously
  documented-but-unplumbed `maxsize`/`warmup` keys now flow from the `model_adapter` config
  block through `_build_pysr_adapter`; `maxsize`/`parsimony` are forwarded only when set
  (None = the installed PySR's own default, never a hardcoded number). Every successful fit
  persists the full Pareto hall of fame as `record['equations']`
  (complexity/loss/score/equation; ~3-15 KB per problem), making any selection rule an
  offline re-score against the stored raw arrays.
- **`configs/evaluation/panels/` carve-out** in the config gate: pre-registered
  side-experiment arms live there and must carry `config_provenance: harness_tuned`.

## [0.10.0] - 2026-07-05

### Added
- **Config provenance (WP3):** every `model_adapter` block declares who chose the configuration
  via `config_provenance: upstream_default | author_blessed | harness_tuned`, validated at config
  load (`srbf.config.coerce_config_provenance`) and embedded in every result pickle's `__meta__`
  next to the measured run provenance. All 76 shipped eval configs are labeled, test-gated to the
  policy assignment (third-party baselines `upstream_default`; Flash-ANSR `author_blessed`; an
  omitted key resolves to `harness_tuned` as the conservative reading).
- **docs/fairness.md:** the written fairness policy — one protocol for every method, the
  baselines-at-upstream-defaults policy (canonical home; models.md keeps the PySR worked example),
  the three provenance labels, the blessed-config submission path for method authors (one blessed
  configuration per method), and the rule that headline comparisons state every entrant's label.
  Cross-linked from the nav, README/index documentation tables, models.md, adapters.md (PR
  checklist), and the maxsize audit script.

### Fixed
- `ResultStore.extend` (and thus the constructor) now ignores the reserved `__meta__` key that
  `save` embeds, so a raw loaded pickle round-trips without the caller stripping it first.

## [0.9.0] - 2026-07-04

### Added
- **Rank leagues:** `srbf.reporting.rank_league` (tie-corrected Friedman omnibus + Nemenyi
  critical difference + indistinguishability cliques — the CD-diagram statistics, Demšar 2006)
  and `srbf.reporting.series_values_at_time` (the per-problem value vector of one series at
  exactly a wall-clock time t, exposing the at-time interpolation for cross-method
  constructions). Two block designs: `worst-rank` (missing methods rank strictly worst per
  problem — quality-to-GT axes over the full problem set) and `all-present` (the conditional
  all-methods-succeeded league for output-property metrics). Powers the results explorer's new
  **Ranks** display: a critical-difference league of the pre-declared roster at the marked
  budgets, with a declared property-based metric-eligibility rule and held-out log10 FVU as the
  single primary (quotable) league.

## [0.8.0] - 2026-07-03

### Added
- **Exact-t reports:** `srbf.reporting.paired_report_at_time` and
  `srbf.reporting.series_report_at_time` evaluate a pair (or one series) AT EXACTLY a wall-clock
  time t per problem, by per-problem linear interpolation in log10-time between the bracketing
  measured configurations (the same model as `paired_delta_curve`), with explicit, never-
  extrapolated boundaries: below-ladder → `None`; beyond-ladder carries the last measured value
  forward (`status='plateau'`, a lower bound under the monotone quality-in-compute assumption),
  and a verdict stands only if no plateau side could overturn it by improving (else `undecided`
  with `verdict_note='ladder-limited'`). These functions power the results site's standardized
  budget grid: cross-method verdicts and the Table view are now issued at exactly t, so a
  method's ladder phase (where its power-of-two configurations happen to land relative to the
  budget) no longer skews comparisons; same-knob pairs (ablations, size ladder, versions) keep
  the same measured configuration on both sides (one-factor principle).

### Changed
- **The results explorer's three tabs (Curves | Paired Δ | Matrix) generalize to a 2×2 view
  grid** — Display (Curves = the whole compute sweep | Table = one selected compute budget) ×
  Values (Absolute = each series' own value, marginal bootstrap CI | Paired = per-expression
  head-to-head differences with four-state verdicts) — adding the fourth quadrant, the
  **Table × Absolute view** (`?view=table`; the curves/paired/matrix deep links are unchanged):
  per benchmark, each series' best measured configuration within the selected budget (the same
  best-within-budget selection the matrix uses for its sides), with its marginal value + 95% CI,
  numerically identical to that configuration's point on the Curves view (enforced by an
  exporter self-check). The marginal-CI warning is built into the view: rows are never to be
  differenced — head-to-head questions belong to the Paired views.
- **Subtler confirmatory marking in the Matrix view:** confirmatory cells now carry only a small
  faint superscript C (the earlier accent outline + badge read as clutter); tapping/clicking a
  cell pins its full record — confirmatory status spelled out — below the table, so the detail
  stays reachable on mobile.

## [0.7.0] - 2026-07-03

The paired-statistics layer (improvement-plan WP1): compare models on the SAME expressions
instead of subtracting marginal averages.

### Added
- **`srbf.reporting.paired_report(snapshot_a, snapshot_b, metric_key, ...)`** — per-expression
  deltas joined on ids (never row order), one expression-bootstrap pass serving mean/median CIs,
  win/tie/loss, probability of superiority (+ CI), a Wilcoxon signed-rank companion with
  `zero_method='pratt'` (zeros counted), the two-sided bootstrap `p_value` on the mean delta,
  `mde_80` (minimum detectable effect), and a draws-vs-expressions variance decomposition.
  Optional `worst_rank=True` (union-of-ids rank statistics with sign-only sentinels for
  one-sided failures; degenerate at >= 50% imputed) and `hierarchical=True` (two-stage bootstrap
  for rank statistics).
- **Four-state verdicts vs pair-specific measurement-noise margins (MRD):**
  `self_noise` (split-half noise null of a series against itself, exact per-expression
  rescaling, bootstrap cross-check) + `pair_margin` (convolution of two nulls) →
  `better / equivalent / worse / undecided` with an `equivalence_attainable` diagnostic.
  Margins are derived from the data, never hand-picked (`scripts/derive_noise_margins.py`).
- **Pairing contract:** `pairing_fingerprint` / `PairingContractError` — benchmark-data
  provenance must match where available (`allow_unverified=True` for archived snapshots);
  id-set join diagnostics (`n_only_a/b`) disclosed in every report; strictly per-benchmark.
- **`paired_delta_curve`** — Δ over the compute axis: `x_policy='rung'` (exact configuration
  match) or `'time'` (per-expression linear interpolation in log wall-clock time between
  measured rungs; never extrapolates — out-of-range points are returned loudly; composition
  guard with per-point `n_pairs`; pointwise bands).
- **`bootstrap_band`** — shape-agnostic row bootstrap ((n,) or (n, k) profiles) whose scalar
  case reproduces `bootstrapped_metric_ci` exactly; `draw_values` / `paired_expression_deltas`
  primitives; `significant_round` / `rounded_triple` display rounding (precision limited to
  what the CI width justifies).
- **Docs:** a "Paired comparisons" page (statistical model, verdict semantics, contract,
  worked example). The interactive Paired Δ / Matrix views are live on the results explorer.
- `scipy>=1.9` is now a declared dependency.

## [0.6.2] - 2026-07-02

### Changed
- **PySR runs at its upstream default `maxsize` again** (the 0.6.1 override is removed). Policy
  decision: baselines run at their library defaults — a method's default hyperparameters are part
  of the method, and a default that limits it is a property of that method, not srbf's to correct.
  The 0.6.1 audit numbers stand as documentation (at PySR's `maxsize=20`, 23/120 FastSRB and
  743/1000 v23-val ground truths are not representable; `scripts/audit_pysr_maxsize.py`,
  docs/models.md). The optional `maxsize` key in the `model_adapter` block remains for side
  experiments only; it is no longer set by default. The warmup fit and the seedable bootstrap
  from 0.6.1 are unchanged.

## [0.6.1] - 2026-07-02

Fairness + reproducibility quick wins (improvement-plan WP0).

### Fixed
- **PySR gets an explicit complexity budget (`maxsize=45`).** PySR's own default (`maxsize=20`)
  makes 23/120 FastSRB and 743/1000 v23-val ground truths structurally inexpressible under the
  adapter vocabulary (largest ground truth = 40 nodes; v23-val median 25), so runs at the library
  default measured a representation handicap rather than search quality. The audit lives in
  `scripts/audit_pysr_maxsize.py`; PySR results produced before 0.6.1 should be treated as lower
  bounds. `maxsize` is overridable per `model_adapter` block.
- **PySR timing no longer carries the Julia precompile outlier.** `PySRAdapter.prepare()` runs a
  warmup fit on a throwaway model (`warmup: true` by default), so problem 0's `fit_time` starts
  warm. The other built-in adapters already load their models in `prepare()`.

### Added
- **Seedable bootstrap.** `bootstrapped_metric_ci` accepts `rng` (`np.random.Generator` | int
  seed | `None` for fresh entropy); `bootstrap_report` defaults to `rng=0`, making reports
  bit-reproducible by default (pass `rng=None` for the previous unseeded behaviour). Interpret
  results by the confidence interval either way.

## [0.6.0] - 2026-07-01

Post-release audit round (deferred tiers C + D): baseline de-duplication, fail-fast adapter
validation, and reporting/metric performance. Re-pinned to the coordinated `flash-ansr>=0.10` /
`symbolic-data>=0.10` release.

### Added
- **`srbf.derive_metrics(snapshot, *, engine=None, operator_arity=None, simplify_fn=None)`** -- the
  clean standardized second stage. A `Benchmark.run()` emits RAW results only; `derive_metrics`
  turns one raw snapshot into a NEW snapshot with the derived metric columns (FVU, numeric/symbolic
  recovery, F1, edit distances, ...) added, without mutating the input, and composes directly with
  `bootstrap_report` / `draw_distribution`. It hides the nested-dict wrapper that the lower-level
  `compute_derived_metrics` requires. Metrics are never computed inside the run (two-stage by design).
- `compute_derived_metrics` is also exported now (the in-place primitive `derive_metrics` wraps).
- **`srbf.analysis` -- the standardized results-page layer.** Turns raw run snapshots (tagged with
  model / benchmark / scaling coordinate) into the four standardized views: a model/baseline
  `leaderboard`, `scaling` curves, a `per_benchmark` breakdown, and per-expression `distribution`
  plots (all bootstrap-CI'd, honoring the unseeded-sources policy). `build_report(runs, out_dir, ...)`
  renders them to a Markdown page + PNG figures for the docs / github.io site. Figures live behind a
  new optional `[analysis]` extra (`pip install 'srbf[analysis]'`, matplotlib); tables/leaderboards
  need no extra.
- **`srbf.analysis.export_data(runs, path)`** + `RunResult.axis` / `RunResult.version`: export tidy
  aggregated records (per `series x benchmark x axis x x-value`, each with a metric's bootstrap
  median + CI and a provenance `version`) as JSON for the **interactive results page** -- a
  client-side Plotly explorer (pick x-axis / metric / benchmark / series, with CI bands). One dataset
  can carry several sweeps (compute / noise / n_support, ...) via the `axis` field.

### Changed
- **Baselines de-duplicated onto a shared `_RefiningBaselineModel` base.** `BruteForceModel` and
  `LampleChartonModel` now share the catalog handling, X/y coercion, per-candidate refine/score/build,
  and the fit loop (~250 duplicated lines removed); each subclass keeps only its skeleton source
  (exhaustive generator vs catalog sample) and extra `__init__` knobs. Public classes, constructors,
  and results are unchanged (golden-verified identical `_results` records + ordering).
- **`FlashANSRAdapter` validates the `complexity` mode at construction.** An unknown complexity string
  now raises `ValueError` immediately instead of failing lazily on the first problem (after the slow
  model load). Valid: `"none"`, `"ground_truth"`, or an int / float / list.
- **`NeSymReSAdapter` gained a `debug` flag (default `False`); its per-sample support/validation FVU
  print is now gated by it** (was printed unconditionally for every evaluated problem), matching the
  `E2EAdapter` convention.
- Re-pinned `flash-ansr>=0.10,<1.0` and `symbolic-data>=0.10` (coordinated family release).

### Performance
- **`bootstrapped_metric_ci` vectorizes** reducers that accept an `axis` kwarg (the default `np.nanmean`
  and friends), reducing all `n` resamples in one call instead of an `n`-iteration Python loop
  (`np.apply_along_axis`); falls back to the per-resample loop for metrics without `axis` support.
- **`bootstrap_report` shares a single valid-row scan** for both the distribution and its `n_rows`
  count (was scanned twice).
- **Variable-level F1 is derived from one precision + one recall computation** per row (was recomputing
  both a second time via `f1_score`); bit-identical to the previous values (same torch formula + NaN->0).

## [0.5.5] - 2026-07-01

### Changed
- Baselines (`LampleChartonModel`, `BruteForceModel`) read the fit attempts via the new public
  `Refiner.all_constants_values` property instead of the private `_all_constants_values`. Re-pinned
  `flash-ansr>=0.9.5` (which adds the property).

## [0.5.4] - 2026-07-01

### Fixed
- **Run provenance hashes the data catalog.** `provenance._resolve_inputs` now hashes a local catalog
  artifact (a saved catalog file or directory's `catalog.yaml`/`catalog.npz`), dropping the dead
  pre-0.5 `benchmark_path`/`dataset`/`skeleton_list` branches; a bare `name[@version]` / HF ref is
  captured verbatim by `config_sha`. Previously dataset provenance silently recorded nothing about the
  data source.

## [0.5.3] - 2026-07-01

Post-release audit cleanup + a robustness fix.

### Fixed
- **`LampleChartonModel._sample_skeletons` bounds its sampling loop** (`max(1000, samples*100)`
  attempts, then returns what it has with a warning) so it can no longer hang when the pool
  persistently fails to sample or its unique skeletons are exhausted.
- Baselines call the public `flash_ansr.scoring.compute_fvu` instead of reaching into a private
  method; `bootstrapped_metric_ci` return annotation + docstring corrected to the `(median, lower,
  upper)` tuple; clearer errors for missing/mistyped benchmark-config sections; dropped a dead
  `axis_of` parameter in `_substitute`; banned-term / stale-docstring cleanups.

## [0.5.2] - 2026-07-01

Post-release audit fixes (no API change).

### Fixed
- `BruteForceModel.fit` and `LampleChartonModel.fit` wrap their fit loop in `np.errstate(...)`, so the
  global numpy error state is restored even if the loop raises a non-`ConvergenceError` exception
  (previously a raise leaked `ignore` process-wide, silently suppressing later overflow/divide/invalid
  warnings).
- `fvu()` returns `inf` for empty/degenerate inputs (per its documented "invalid -> inf" contract)
  instead of raising `ValueError` on a zero-size reduction, and now accepts list / scalar `y_pred`.
- The `!sweep` YAML tag is registered on `import srbf`, so loading a sweep config (e.g. via the shared
  flash-ansr config loader) no longer raises `ConstructorError` without a prior `register_sweep_yaml()`.

## [0.5.1] - 2026-06-30

Adds the config-sweep + reporting layer (folded in from the planned 0.5.x scope) and finishes the
config/docs migration. Re-pinned `symbolic-data>=0.9`.

### Added
- **Inline `!sweep` config cross-products** (`srbf.Sweep` / `register_sweep_yaml` / `resolve_sweeps`):
  `!sweep [..]` = an anonymous grid axis; `!sweep {name: L, values: [..]}` = a named axis (co-named
  sweeps zip element-wise). `Benchmark.runs_from_config` expands an `experiments:` map and/or `!sweep`
  into per-run Benchmarks; `srbf run --sweep-filter AXIS=VALUE` selects runs.
- **Multi-draw reporting** `bootstrap_report` / `draw_distribution`: group per-problem metrics by
  `benchmark_eq_id` and bootstrap a CI (the no-seeding reproducibility story for sampling sources).

### Changed
- Migrated all `configs/evaluation/` configs to the catalog schema + `!sweep` (the 19-rung "choices
  ladder" collapses to one zipped axis); baselines resolve their catalog by name via
  `symbolic_data.build_catalog`; docs/README rewritten to the catalog/Benchmark/`!sweep` surface.
- `test_scaling_configs.py` upgraded from a key-presence check to a real catalog-schema gate.

## [0.5.0] - 2026-06-30

The data-layer redesign: srbf consumes `symbolic_data`'s catalog/`ProblemSource` API and
flash-ansr 0.9's public inference API, and the `eval/` engine layer collapses into a single
`Benchmark` driver. Breaking. Re-pinned `flash-ansr~=0.9`, `symbolic-data>=0.8`.

### Changed
- **Data source** is now always a `symbolic_data` catalog. The old `SkeletonDatasetSource` +
  `FastSRBSource` (and the `type: skeleton_dataset` / `type: fastsrb` config split) are replaced by
  one `CatalogSource` wrapping a `symbolic_data.ProblemSource`. The `data_source` config is
  `{catalog: <name/ref>, sampling: {n_support, n_validation, noise, problems_per_expression},
  target_size}`; the frozen sha-pinned `v23-val` catalog is the drift-safe validation set (the old
  val100 skeleton-pin machinery is gone). Non-flash_ansr adapters now require an explicit
  `model_adapter.simplipy_engine` (no dataset to borrow one from).
- **`FlashANSRAdapter`** is a thin mapper over `FlashANSR.infer()` -> `InferenceResult` (best
  candidate + the full classified `CandidateLedger`); no more `model._results` / `nth_best_beam` /
  generate-refine-phase scraping. The candidate-ledger JOIN lives in flash-ansr now; srbf only
  persists it (`CandidateStoreWriter`).
- **`Benchmark`** (`srbf.Benchmark`) replaces the `Evaluation*` driver surface. `Benchmark.run` is a
  plain serial loop (no cross-problem overlap; per-problem timing stays uncontended).
  `Benchmark.from_config` absorbs `build_evaluation_run` (resume/limit/completed math), building the
  model adapter last so a resumed sweep never reloads the model for a finished experiment.
- Baselines moved onto `symbolic_data.LampleChartonCatalog`: `SkeletonPoolModel` ->
  `LampleChartonModel` (adapter type `skeleton_pool` -> `lample_charton`; param `skeleton_pool` ->
  `catalog`).
- Relocated the package: dropped the `srbf/eval/` subpackage (modules moved to top-level `srbf/`;
  `result_store` -> `store`). `import srbf.eval.X` -> `import srbf.X`.

### Removed
- `EvaluationEngine` / `OverlappedEvaluationEngine` (the cross-problem overlap), `Evaluation`,
  `EvaluationRunPlan` / `build_evaluation_run` (-> `Benchmark.from_config`), `run_config.py`,
  `data_sources.SkeletonDatasetSource` / `FastSRBSource`, and srbf's duplicate
  `build_candidate_ledger` + `FIT_*` (imported from `flash_ansr.inference` now). The
  `srbf.benchmarks` re-export shim (its `symbolic_data.FastSRBBenchmark` source was removed upstream;
  FastSRB is the `fastsrb` catalog).

### Deferred (to 0.5.1)
- Inline `!sweep` config cross-products + multi-draw bootstrap reporting (the `experiments:` map
  still works), the columnar (Parquet) result store + typed `Result`/`ResultCollection` projection
  (the pickle `ResultStore` is unchanged behind its seam), and migrating the `configs/evaluation/`
  scaling configs to the new catalog schema (cheaper bundled with the `!sweep` collapse). Configs are
  not shipped in the wheel.

## [0.4.0] - 2026-06-29

### Changed
- Dropped srbf's local `FastSRBBenchmark` fork; `srbf.benchmarks` now re-exports
  `symbolic_data.FastSRBBenchmark` (single source of the FastSRB sampler), and the eval consumers
  import it directly from `symbolic_data`. Re-pinned `flash-ansr~=0.8`.

### Removed
- The `srbf.benchmarks.fastsrb` module (minor breaking for deep imports; the class remains importable
  as `srbf.benchmarks.FastSRBBenchmark` / `symbolic_data.FastSRBBenchmark`).

## [0.3.0] - 2026-06-28

### Changed
- `SkeletonDatasetSource` delegates per-skeleton dataset sampling to
  `symbolic_data.sample_from_skeleton` (behavior-identical, byte-verified), and a flaky
  skeleton-pin test was made deterministic.

## [0.2.0] - 2026-06-28

### Changed
- Imports updated to the carved `symbolic_data` / `simplipy` packages (flash-ansr 0.7 carve).

## [0.1.0] - 2026-06-26

Initial release: the Symbolic Regression Benchmark Framework carved out of
[flash-ansr](https://github.com/psaegert/flash-ansr) (flash-ansr 0.6 split).

### Added
- Evaluation engine (`srbf.eval.engine`) and model-agnostic protocols (`srbf.eval.core`:
  `EvaluationModelAdapter`, `EvaluationDataSource`, `EvaluationSample`, `EvaluationResult`).
- `srbf run` CLI: run an evaluation from a unified config.
- Built-in model adapters: `flash_ansr`, `pysr`, `nesymres`, `e2e`, `skeleton_pool`, `brute_force`.
- Benchmarks (FastSRB) and metrics (FVU, symbolic recovery, token/edit distance).
- Baseline provisioning recipes: `scripts/patch_{nesymres,symbolicregression,typing_io}.py`.
- Documentation under `docs/`: running, benchmarks, models, and the adapter contribution guide.

### Notes
- Depends one-way on `flash-ansr` (>=0.6) and `simplipy`; `flash-ansr` never imports `srbf`.
- Status: cleanly-carved eval, not yet a general framework. A plugin `register_adapter()` entry-point
  and raw `(X, y)` dataset ingestion are planned follow-ons.
