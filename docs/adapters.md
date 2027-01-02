# Adding your method

To evaluate your symbolic regression method on the same expressions and with the same judge as every
other, you write an adapter. The usual adapter is a **worker**: one Python file that runs in your
method's own environment. srbf never imports your code, so your method keeps whatever versions of
torch, NumPy or Julia it was built against.

## The short version

```bash
pip install srbf
export SRBF_ROOT=$PWD/bench
srbf new mymethod                                     # bench/adapters/mymethod/: worker.py, config.yaml, requirements.txt, test_worker.py
python -m venv bench/envs/mymethod
bench/envs/mymethod/bin/pip install -r bench/adapters/mymethod/requirements.txt
$EDITOR bench/adapters/mymethod/worker.py             # put your method into fit()
srbf check   -c bench/adapters/mymethod/config.yaml   # a few real problems, step by step
srbf run     -c bench/adapters/mymethod/config.yaml -v
srbf analyze -c bench/adapters/mymethod/config.yaml --partial-types -o report
```

The [Quickstart](quickstart.md) runs these commands with the placeholder that `srbf new` writes. The report needs
`--partial-types` because the suite has no measured problems, one of the four types a published average covers
([Results](results.md#the-standard-report)).

## The worker

A worker defines one function and, if it wants, four more:

```python
# worker.py: runs in YOUR environment; srbf is not installed there and need not be
import numpy as np
from mymethod import Model


def load(options):                                   # optional, once per worker process
    return {"model": Model.load(options["checkpoint"], device=options.get("device", "cuda"))}


def setup(state, options):                           # optional, after load: compile, warm up
    state["model"].compile()


def info(state):                                     # optional: what identifies this method
    import mymethod
    return {"mymethod": mymethod.__version__}


def fit(x, y, *, x_val, variables, meta, options, state):
    X, Y = np.asarray(x), np.asarray(y)
    model = state["model"]
    expression = model.fit(X, Y, variable_names=variables)              # e.g. "2.0*v1 + sin(v2)"
    return {"expression": expression, "predict": lambda candidate, points: model.predict(np.asarray(points))}
```

The fourth is `stored`, for a method whose candidates are judged after the run ([below](#judging-after-the-run)).

| argument | what it holds |
|---|---|
| `x` | the support points, a list of rows, each a list of floats |
| `y` | their targets, a list of floats; the noisy ones when the run adds noise |
| `x_val` | the validation points, or an empty list. Their targets are never handed over |
| `variables` | the names of the columns of `x`, in order, as the catalog writes them (`v1, v2, ...` in the srbf catalogs). Write the expression in these names |
| `meta` | identifiers of the problem for your logs: `catalog`, `benchmark_eq_id`, `eq_id`, `eval_row_index`, `n_support`, `noise_level`, and `warmup: true` on srbf's warm-up problem (below). The ground truth itself never reaches the worker |
| `options` | the `options` block of the config, with `{{ROOT}}` replaced in its strings |
| `state` | whatever `load` returned (or `setup`, when it returns something); `None` without a `load` |

Arguments are plain Python lists and numbers. The worker side of the protocol uses the standard
library only and runs on Python 3.7 and newer.

### What `fit` returns

A dict with at least `expression`, `candidates` or `error`:

| key | meaning |
|---|---|
| `expression` | the prediction, an infix string with numeric constants |
| `predict` | your method's own prediction, a function `predict(candidate, x)` that returns one number for each row of `x`. `candidate` is a position in `candidates`, or `None` for `expression`. srbf scores what it gives, for the answer and for every candidate ([below](#the-methods-own-prediction)). Without it srbf evaluates the text of each |
| `y_pred`, `y_pred_val` | for a worker without `predict`: your method's own values of its answer on `x` and `x_val`. The answer is then scored by them, and every other candidate by its text |
| `predict_in_fork` | `True` if a call of `predict` can end the process and a copy of the process (`os.fork`) can predict too. srbf then has the calls made in a copy, and a new copy goes on behind a formula that ended the last one |
| `constants` | the fitted constants, stored as `predicted_constants` |
| `fit_time` | seconds, from the data's arrival until the method holds its answer and its candidates; writing them as text, and anything srbf computes from them, come after ([When the clock stops](fairness.md#when-the-clock-stops)). Without it, the time around the call to `fit` is taken; the protocol and srbf's own work are never part of it |
| `extra` | a dict of anything JSON can hold, merged into the result row: a Pareto front, diagnostics. A worker that returns its `expression` may fill the fields that report on that answer (`ranking`, `predicted_score`, `predicted_mdl`, `predicted_n_nodes`, `predicted_pareto_rank`, `predicted_log_prob`); any other key that a row already has, and these when srbf's selection picks the answer, is kept under `worker_extra` instead |
| `error` | a message. The problem counts as failed, as the method's failure, and the worker goes on with the next one. An `error_class` beside it is not read: only the runner says a failure is srbf's. A worker whose method answered but whose answer it cannot write down (an operator its renderer lacks) raises `srbf_worker_helpers.Unwritable(message, fit_time=..., extra=...)` instead: the row is srbf's failure (`error_class: infra`, with that time and `extra`), and its run is to be run again ([Results](results.md#problems-srbf-itself-failed)) |
| `exit_code` | with `error`, from a worker that runs each fit in a process of its own and finds that process dead: its exit code as `multiprocessing` and `subprocess` give it, negative for a signal. srbf then records what the system says about the death, such as a kill for memory, as it does when the worker itself dies ([Killed from outside](results.md#killed-from-outside)) |
| `candidates` | every expression the method ends with: its hall of fame (both, if it keeps two such sets), or without one the final pool it picks its answer from (its front, its final population, the samples or beams it fitted), each an infix string like `expression` with its fitted constants written in. srbf judges and stores them all ([Candidates](#candidates)). Without `expression`, srbf picks one of them only when the config sets `selection`; otherwise the problem counts as failed |

An exception in `fit` is recorded as that problem's error, with its traceback, and the worker stays
up. Whatever the worker prints goes to its log file and never into the protocol. What `info`
returns is stored with every result file.

### The method's own prediction

A formula and the method that found it need not give the same numbers. A method can protect its division, calculate in single
precision, scale the inputs, or simplify the text it hands out. srbf therefore scores what the method itself predicts, as a
user of the method would get it. The price and the symbolic metrics come from the text, as it is written.

`predict(candidate, x)` is called once your whole answer has reached srbf, on `x` and on `x_val`: first for the answer, then
for every other candidate that isn't `None`. What it gives is taken as it is, a NaN or an infinite value included. It counts
neither towards `fit_time` nor towards the limits of a fit ([Time limits](#the-config-keys)). A call that raises, or gives
something else than one number per row, fails that formula and no other. It then has no values, as if the call had given NaN
at every point:
- a candidate leaves the front (`no prediction`), and the others stay;
- an answer misses every numeric metric. Its text is still priced and compared, the problem's other candidates keep their
  front, and `prediction_error` in the row says why.

**A variable that the problem doesn't have** ([below](#variables-the-problem-does-not-have)) is the method's own matter. If
its prediction gives values for such a formula, they count. If it fails, the candidate has failed.

**A call that ends the process or doesn't return.** Each formula has 60 seconds, plus 10 in which its values have to
arrive, and all formulas of a problem have an hour together. A call that ends the worker's process, or isn't through by
then, has failed like one that raises. It also takes away the process in which the other formulas live. Those behind it
can't be asked any more: they are lost (`lost`), and the row counts them in `candidates_lost`, apart from the method's
failures. Your answer is asked for first. Where it's lost all the same, because srbf picks it among your candidates, say, its
problem counts as one that srbf failed (`error_class` `infra`) and is run again. With `predict_in_fork` the calls run in a
copy of the process, so nothing is lost. Where the worker is gone:
- srbf stops what is left of it at once. The next problem starts a new one, with `load`, `setup` and warm-up problem, before
  its clock and outside `max_restarts`. After the last problem none is started.
- A start that fails is tried three more times, after 5, 30 and 60 seconds: what the old worker held, such as the memory of
  a GPU, can take a while to be free. If none succeeds, the run stops, as after any worker that cannot be started again
  ([When a run stops itself](running.md#when-a-run-stops-itself)).
- srbf warns of the first such call in a run.

A worker that runs its fits in a process of their own raises `srbf_worker_helpers.PredictorDied(method, exit_code)` for the call
in which that process ends, which has then failed, and `srbf_worker_helpers.PredictorGone` where it finds the process gone
already: these formulas are lost too.

A warm-up and a failed fit call no `predict`. Only the answer is predicted in a run without a candidate store, and on the
warm-up problem when srbf checks with it whether a method that fails its problems works at all
([When a run stops itself](running.md#when-a-run-stops-itself)). `srbf_worker_helpers.on_arrays` turns the two lists of rows into arrays once and hands them to every call.

### Before the clock

Anything that does not depend on the data may happen before the clock starts: loading weights,
compiling, warming up on a fixed synthetic problem. This happens once per worker process and again
after every worker restart. Everything after the problem's data arrives counts toward fit time. The
same rule applies to every method ([Fairness](fairness.md#setup-before-the-clock)).

For a worker, that is `load`, then `setup` (a returned object other than `None` replaces the state),
then, when the run sets `runner.warmup: true`, srbf's warm-up problem: an ordinary call of `fit` whose
`meta` says `warmup: true`, at the run's options and budget, whose answer srbf discards. All three
run in every worker process srbf starts, after a crash, a timeout or a hang too, before that
process's next timed problem. srbf records their seconds in the result file's `__meta__['setup']`,
never in a `fit_time`. Put into `setup` what your method would otherwise do on its first fit; the
warm-up problem catches what is left. A warm-up that fails is recorded with its reason and reported
as a warning, and one that takes the worker down counts as a crash.

A `setup` that warms up on a throwaway fit of its own can leave that to srbf's warm-up problem when
it follows: written as `setup(state, options, *, warmup)`, it is told whether the warm-up problem
follows (`warmup=True`), and the method is warmed up once, not twice. The shipped PySR and DSO
workers do this ([Models](models.md)). When no single fit compiles everything that later fits need,
as with TiSR, `setup` compiles it whether or not the warm-up problem follows. A worker that makes a
throwaway fit says how it went in what `info` returns, under `throwaway_fit_error`: `None`, or why
the fit failed. srbf records it with the worker's start and warns about a failure, because the first
timed fit may then pay for compiling.

### Wide problems

A problem may have more input columns than a method reads. A method with its own rule for that, a
selection of columns or a fixed width it reads the first columns of, applies it, and its worker
reports which columns it read in `extra`: `inputs_used`, their indices. A method that chooses its
columns without saying which reports only how many, `n_inputs_used`, and its row leaves
`inputs_used` empty. A method without such a rule that would fail on more columns is handed only as
many as it reads, the first ones, by its worker or adapter, which then reports `inputs_used` and
`inputs_cut_by: "srbf"`; a cut by srbf that names only a count raises. srbf writes `n_inputs`, `inputs_used`, `n_inputs_used` and `inputs_cut_by`
into every row ([Results](results.md#the-result-file)). A worker that reports nothing has had every
column read.

### How an expression is read

The expression is parsed by the judge's SimpliPy engine. It reads

- `+ - * /`, parentheses, and powers written as `**`, `^` or `pow(a, b)`,
- the functions of one argument `abs inv neg exp log sqrt sin cos tan cot sec csc asin acos atan acot asec acsc`,
  `sinh cosh tanh asinh acosh atanh floor ceil erf erfc harmonic`,
- the functions of two arguments `rootn(a, n)` for the n-th root, `logn(b, a)` for the logarithm of `a` to the base `b`,
  `max min mod atan2`, and the Bessel functions `besselj bessely besseli besselk` with the order first, `besselj(0, x)`,
- numbers such as `2`, `-0.5` and `1e-3`, and the constants `pi` and `e`,
- the variable names it handed you.

What sympy prints is read as it is: `str(expression)` may contain `sqrt`, `Abs` and the constant
`E`. Print constants at full precision (`repr(float)`); a rounded constant costs the prediction its
numeric recovery. The length srbf reports is the price of the expression as you print it, nothing
simplified ([Metrics](metrics.md#formula-length-predicted_mdl-ground_truth_mdl-mdl_ratio)): `x1*x1`
costs more bits than `x1**2`.

srbf then evaluates the expression on the support and validation points and judges it like every
other method's prediction. The stored prediction names the columns `x1, x2, ...` by position, whatever the
catalog called them. An expression that cannot be parsed or evaluated is a failed prediction with
the reason in `error`: a function outside the list is named in it, as in `the judge does not read
gamma`. `srbf check` shows this for real problems before you start a long run.

If your method writes prefix notation, `import srbf_worker_helpers` inside the worker (srbf puts it
on the path) gives you `prefix_to_infix(tokens, names)` and
`substitute_placeholders(tokens, values)`, which fills `<constant>` placeholders with fitted
values. `prefix_to_infix` writes every operator of SimpliPy 0.14 to 0.16 (`OPERATORS` lists them with
their arities) the way SimpliPy writes it, so the judge reads back the tokens it was given; with
`names` (a map from the model's variables to the problem's columns) a token that is no operator,
variable, number or constant raises `ValueError` naming it, instead of being written as a variable.
A worker that cannot write a candidate passes `None` in its place and says why in `extra`, as the
Flash-ANSR workers do (`n_candidates_unwritable`, `candidates_unwritable_reasons`).

### Variables the problem does not have

A trained model knows a fixed number of variables and can write any of them, also on a problem with fewer columns. srbf
numbers such a variable after the problem's columns: on a problem with two columns the model's fifth variable is `x5`.
Where the columns themselves are called `x<n>` the count goes on after the highest number, so that no column is meant: on
a problem with the columns `x1` and `x5` the model's second variable is `x5`, its third is `x6` and its fifth is `x8`.
`srbf_worker_helpers.variable_names(columns, n_variables)` gives a worker this map, for the `names` of
`prefix_to_infix`.

## Candidates

A method answers each problem with one expression and often ends with more: a hall of fame, a
Pareto front, the samples or beams it fitted. srbf keeps every one of them and judges each the way
it judges a prediction, so that a method's whole front can be compared, not only its answer.

**What a worker returns.** A method that keeps a hall of fame, a set it chose from everything it
tried, returns it as `candidates`; one that keeps two such sets returns both (DSO: its hall of fame
and its Pareto front). A method without one returns the final pool it picks its answer from: its front, its
final population, the samples or beams it fitted. A method that ends with one model returns no
candidates, and its answer is its only one. `expression` stays the
answer; srbf adds it to the candidates when the list does not hold it. Each candidate carries its
fitted constants: a `<constant>` placeholder makes it unreadable. srbf stores every candidate the
worker returns, whatever their number or length; a candidate its engine cannot read is stored with
the status unreadable and its reason. An entry that is `None` (the worker had no string for that
candidate) cannot be stored and is counted in the row's `candidates_dropped`; the run's progress and
summary lines count them (`candidates_dropped=N in M rows`) whenever there are any.

**What the method knows about them.** A worker may return `candidate_extras` beside `candidates`:
a dict from a name to a list with one value per entry of `candidates`, any JSON value, for
example the log-probability a model gave each candidate, its own score or error, how often it
was sampled:

```python
return {"expression": best, "candidates": texts,
        "candidate_extras": {"log_prob": log_probs, "multiplicity": counts}}
```

srbf stores them with the candidates as the method gave them and never judges with them. The
values of an entry that is `None` leave with it; the answer srbf adds to the candidates has none
(`None`). A list of another length than `candidates` fails the problem with the reason, since its
values cannot be matched to their candidates. What the method knows about the problem as a whole
(how many candidates it found invalid, how many fits did not converge) goes in `extra`, and from
there into the row.

**Time.** Choosing the candidates is part of what the method does, so it counts in `fit_time`;
writing them as text does not ([When the clock stops](fairness.md#when-the-clock-stops)). srbf judges them after the method has
answered, outside `fit_time`, and records the seconds in `candidates_judge_time`.

**Judging.** Each candidate is read by the run's engine like an expression (above), priced as written by
`srbf.pricing.price_bits`, the description length in bits that the table reports as `predicted_mdl`,
and evaluated on the support and validation points. Its FVU is `srbf.metrics.numeric.fvu` against
the noiseless targets, as the table judges a prediction; a value that is not finite at some point
gives an FVU of infinity. The values are those of [the method's own prediction](#the-methods-own-prediction) for this
candidate, and those of its text for a worker without `predict`; the price is always the text's. The FVU of the text stands
beside the scored one. Every candidate gets a status: `judged` (read, priced and with values),
`unreadable`, `unevaluable` (a text without values, where the text is scored), `unpriced`, `no prediction` (the method's
own prediction gave no values for it) or `lost` (srbf could not ask for them), with the reason. Nothing else a
method reports about its candidates is used. A candidate the judge has not finished with after 5 minutes (reading, pricing
and evaluating it; a candidate usually takes half a millisecond) is `unevaluable`, with the reason,
and the judge goes on with the next one, so one pathological candidate cannot stall a run.

**Storage.** The candidates of `results/.../fastsrb/niter_000064.pkl` go to the directory
`results/.../fastsrb/niter_000064.candidates/`, into the log `niter_000064.log`: one compressed record per problem,
appended when the problem is done, so a run of thousands of problems adds two files, not thousands. A record holds
the problem's `eval_row_index` (and its catalog, in a run over the problems of many catalogs, whose row numbers repeat),
each candidate as the method wrote it and as the judge read it, its price, the scored FVU and that of its text on both sets
of points, at how many points the method gives a number where the text has none, its status, which candidate is the method's answer, the method's `candidate_extras`, the fingerprint of
the judge and the environment it judged in; a checksum ends the log at a record that a killed run left unfinished.
Each shard of a run writes a log of its own into the same directory. A problem that is fitted again, on resume or in a run from scratch, appends a
newer record, and readers take the newest one. When the new run has no candidates for a problem that the store
holds, for example because the method failed it this time, the newer record is an empty one: `iter_candidates` then
gives that problem with no candidates, never with those of the earlier run. `niter_000064.json` beside the log
names the judge, its engine and versions. `runner.candidates` switches the store off (`false`) or moves it to
another directory ([Running](running.md#the-config)). A run whose store cannot be opened, or whose adapter has no
engine to judge with, stops with the reason before the method fits anything. Stored, a candidate takes about 70
bytes (constants at full precision, written twice).

**Reading.** A run's judged candidates come back as arrays, one problem at a time:

```python
from srbf.candidates import iter_candidates

for problem in iter_candidates("results/evaluation/scaling/pysr/fastsrb/niter_000064.pkl"):
    keep = problem.valid                                   # read, evaluated and priced
    bits, fvu_val = problem.bits[keep], problem.fvu_val[keep]
    answer = problem.predicted                             # index of the method's own answer, or None
    answered = problem.meta["prediction_success"]          # False for a method that picked no answer
    texts = problem.expressions                            # as the method wrote them
    own = problem.own                                      # True where the method's own prediction is scored
    of_text = problem.formula_fvu_val                      # the FVU of the text, whatever is scored
    log_prob = problem.extras.get("log_prob")              # the method's own values, one per candidate
```

`load_candidates` returns the same as a mapping from `eval_row_index` to the problem's candidates. A result file of the
timing ladder holds the problems of many catalogs; its mapping goes from `(catalog, eval_row_index)`, and `problem.catalog`
names the catalog.

**Where the judging runs.** In the run, after each problem: the points, the column names the method
was handed and the engine are at hand there, and a run's store is complete when the run is. Judging
takes about half a millisecond per candidate (two variables, 512 support and 512 validation points:
reading 0.06 ms, evaluating and both FVUs 0.32 ms, pricing 0.05 ms), about two seconds for a problem
with the 5,000 candidates Flash-ANSR can fit. The table's judge stays apart: its fingerprint covers
every module it reaches, and a change there does not judge thousands of candidates per problem
again. Each record keeps the fingerprint of the candidate judge that judged it
(`CandidateSet.current`); when the judge changes, for example to another price,
[`srbf rejudge`](cli.md#srbf-rejudge) (in Python `srbf.candidates.rejudge_candidates(result_file,
engine=engine)`) judges a stored run again from the stored strings and the points the result file
keeps. The store holds no values, so the FVU of a method's own prediction stays as it was judged.

<a id="judging-after-the-run"></a>
**Judging after the run.** A method that ends with thousands of candidates on a graphics card can leave the judging to a
computer without one. With `runner.judge_candidates: false` the run scores and stores the answers as always, and stores the
candidates without a judgement. `srbf rejudge` then judges them, with the values of the method's own prediction. For that
the worker does two things:
- it stores the formula of each candidate in the words of the method's own package, as `candidate_extras["form"]` (a list
  with one JSON value per candidate);
- it defines `stored(options)`, which returns a function from such a form to the method's prediction with it, `predict(x)`.
  srbf calls it in the method's environment, in a process of its own, instead of `load` and `setup`: it loads what a formula
  needs and no weights.

```python
def stored(options):
    from mymethod import Formula
    return lambda form: Formula.from_text(form).predict
```

A run with this setting stops before its first fit if the method has no `stored`. Until they are judged, the candidates have
no price and no FVU: whoever reads them gets an error that names the command, and `srbf table` refuses the file. Copy the
store together with its result file: without it nothing says that the candidates are unjudged, and `srbf table` can only warn
that candidates which the rows count (`n_candidates`) are missing. The answer
keeps the values the run scored it by. `srbf rejudge` compares them with those of its stored form and says how many
differ, which would mean that the candidates beside them can differ too. The Flash-ANSR workers can be run this way.

**The environment of a judgement.** The last digits of a value can depend on the computer: on the version of its math
library, and on the processor, for which that library and NumPy pick their functions. Every judged problem therefore
records the math library (`glibc 2.39`), the versions of Python, NumPy and SimpliPy, NumPy's kernels, `math values` (a
checksum of what the math functions return at fixed points), and the engine with the SHA-256 of its rules
(`CandidateSet.header["environment"]`, `srbf.judge_environment`). [`srbf table`](cli.md#srbf-table) compares it with its
own environment: it refuses candidates of another judge and warns of those from another computer. With
`--one-environment` it refuses these too: every value and price of a candidate and every comparison of two structures in
the table then comes from one environment. The numeric metrics of the prediction, and with them the strictest level of
symbolic recovery (`symbolic_recovery_mask_none`), rest on the values its run stored (`y_pred`, `y_pred_val`), which carry
the arithmetic of the computer the method ran on, and so do the FVUs of candidates that the method predicted with in its
run. Several computers share an environment if they run the same container
and show the same `math values`. Two variables switch off functions that only some of their processors have:
`NPY_DISABLE_CPU_FEATURES` those of NumPy, and `GLIBC_TUNABLES` those of glibc. The second has an effect only on a glibc
built for every x86-64 processor; one built for x86-64-v3 holds no other version of these functions.

**The shipped methods.**

| method | candidates |
|---|---|
| Flash-ANSR | every candidate it fitted, best first |
| PySR | its hall of fame (`equations_`) |
| Operon | its Pareto front (`pareto_front_`) |
| DSO | its two curated sets: its hall of fame, the 100 expressions of highest reward over the run (DSO's `hof`), best first, then the members of its Pareto front of complexity against reward that the hall of fame lacks; `extra["candidate_sets"]` says which set each came from (`hof`, `front`, `both`) |
| Bingo | the Pareto front of the equations it refits at the end (`get_pareto_front`) |
| QLattice | the models `get_diverse_models` returns |
| TiSR | its hall of fame; it has no answer of its own, and `selection` picks one |
| GP-GOMEA, RILS-ROLS | none: each ends with one model |
| the sampling and enumeration baselines | every expression they fitted, best first |
| E2E | every formula it decoded, one per form, with its constants as decoded, and its ten best also with refined constants; best first by R² on the fitting points; `refinement_type` in the `candidate_extras` says which (`NoRef`, `BFGS`) |
| NeSymReS | every hypothesis of its beam, its constants fitted, in the order of the beam; `bfgs_loss` in the `candidate_extras` is NeSymReS's own fitting error |

## The config

`srbf new` writes the whole srbf suite through your worker, one experiment per catalog:

```yaml
suite: srbf                        # every srbf catalog; or a list, e.g. [fastsrb, feynman]
run:
  data_source:
    sampling:
      n_support: 512
      n_validation: 512
      noise: 0.0
      problems_per_expression: 1
  model_adapter:
    type: subprocess
    config_provenance: upstream_default
    worker: '{{ROOT}}/adapters/mymethod/worker.py'
    python: '{{ROOT}}/envs/mymethod/bin/python'
    options: {}
    simplipy_engine: acj-4-llm_0.15
    worker_log: '{{ROOT}}/results/evaluation/mymethod/worker.log'
  runner:
    output: '{{ROOT}}/results/evaluation/mymethod/{catalog}.pkl'
    save_every: 20
    resume: true
```

Whatever your method needs to know goes into `options`, for example
`options: {checkpoint: "{{ROOT}}/models/mymethod/best.pt", device: cuda}`. For a budget ladder, put
the budget into `options` with a `!sweep`; [Running evaluations](running.md#on-a-cluster) has the
complete config and the job array that runs it.

### The config keys

| key | default | meaning |
|---|---|---|
| `worker` | required | the worker file, or the name of a built-in worker: `<name>` for every `<name>_worker.py` in `src/srbf/worker/models`, such as `example` or `pysr` |
| `python` | srbf's interpreter | the interpreter of your method's environment |
| `options` | `{}` | handed to `load` and to every `fit`; `{{ROOT}}` is replaced in its strings |
| `model` | none | the pin of the checkpoint your worker reads from `options.model_path`: checked file by file before the worker starts ([Pinned checkpoints](models.md#pinned-checkpoints)) |
| `simplipy_engine` | required | the engine the predictions are judged with; keep `acj-4-llm_0.15` for the srbf suite |
| `config_provenance` | `harness_tuned` | who chose this configuration ([Fairness](fairness.md#configuration-provenance-labels)) |
| `env` | `{}` | environment variables for the worker, set on top of the environment srbf runs in, for example `{CUDA_VISIBLE_DEVICES: "0"}`. The worker does not take over srbf's import path or caches ([below](#the-workers-environment)) |
| `cwd` | none | the worker's working directory |
| `worker_log` | none | a file that receives everything the worker prints; each shard of a run has its own ([Sharding](running.md#sharding-a-run-across-gpus)) |
| `startup_timeout` | `600` | seconds the worker may take to start and run `load` and `setup` |
| `timeout` | `90000` | seconds one `fit` may take, 25 hours by default; `null` takes the limit away. When it passes, the worker is stopped, the problem is recorded as an error and a new worker is started |
| `hang_after_idle_s`, `hang_idle_cpu_s` | `600`, `1` | a fit whose processes use less than so many CPU seconds in so many seconds is hung (below); `hang_after_idle_s: null` turns the rule off |
| `hang_overdue_factor`, `hang_overdue_floor_s` | `100`, `14400` | a fit that takes so many times the run's median fit, and at least so many seconds, is reported with a warning (below); `hang_overdue_factor: null` turns it off |
| `hang_log` | none | a JSON-lines file with every fit that these rules end or report |
| `fit_memory_gib` | `32` | what a fit may hold in memory and temporary files together, all its processes counted, in GiB. A fit that holds more is ended and fails (below); `null` takes the limit away |
| `card_memory_gib` | `24` | what a worker's PyTorch may use of a graphics card, in GiB (below); `null` gives it the whole card |
| `max_restarts` | `100` | how many crashes or timeouts in a row a run survives; the count starts over whenever the worker answers a problem. After that the run stops with an error, and the problems it has not tried stay open |
| `selection` | none | how to pick one of a worker's `candidates`. `{mode: mdl}` takes the one with the shortest two-part code (below) |

**Picking among candidates.** With `selection: {mode: mdl}`, srbf evaluates every candidate as the
worker returned it on the support points and scores it by the two-part code: the support points coded
under the candidate's residual variance, (n/2) log2 FVU for n finite points, plus the candidate's own
description length in bits as written, as the judge's engine prices it. The candidate with the shortest code is
the prediction. Flash-ANSR's library, with `ranking: {mode: mdl}`, ranks its own candidates by the same formula
with another price, that of the expression's canonical form. A candidate that fits better than float64 precision counts as fitting to that
precision, so between two such candidates the shorter one wins. A candidate the engine cannot read,
evaluate or price is never picked. The row keeps every candidate with its FVU, bits and score under
`selection`, and the time the choice took is part of `fit_time` (`worker_fit_time` is the worker's
own).

**Time limits.** srbf ends no fit for being slow. A budget is a count, and the time it takes depends on the machine and on
the problem. Two rules stay, the same for every method:

- **A fit that does no work is hung.** Its processes used less than `hang_idle_cpu_s` CPU seconds in the last
  `hang_after_idle_s` seconds. Their count includes the processes they started and reaped, so a worker whose process pool
  has ended keeps the pool's CPU; a window in which the count falls (a process that ended and was reaped outside the
  worker's processes) is not idle, and after a pause of the whole job the window starts over. A hung fit is stopped, the
  worker restarted without touching `max_restarts`, and the problem tried once more; a second hang fails it.
  The row's `worker_hangs` says how often its fit hung, and `fit_time` is the time of the second try alone. `srbf run`,
  `srbf status` and `srbf table` count these problems.
- **24 hours.** A method that can stop itself (PySR, Operon, TiSR, DSR and uDSR\*) has its own limit of 24 hours and returns
  its best formula so far there. srbf's `timeout` lies an hour above it, ends a fit whatever it does, and records the
  problem as failed. Four methods have a shorter limit of their own: [GP-GOMEA](models.md#gp-gomea),
  [QLattice](models.md#qlattice), [RILS-ROLS](models.md#rils-rols) and [Bingo](models.md#bingo) name it and its source.
  The workers of DSO, GP-GOMEA and RILS-ROLS run each fit in a process of its own and stop that process before srbf's
  `timeout` would: DSO's 15 minutes after its own limit, the other two after 24.5 hours.

A fit can also be stuck while it computes, and no measure tells that from a long search. A fit that takes
`hang_overdue_factor` times as long as the run's median fit and at least `hang_overdue_floor_s` seconds, once
`hang_overdue_min_history` (10) fits have returned, is therefore reported with a warning, for a person to look at. It goes
on. `hang_log` names a file that records every fit these rules end or report, and every worker given up in a call for the
method's own prediction ([above](#the-methods-own-prediction)). An oracle or another adapter that runs inside
srbf's own process has no limit.

**Memory limits.** A fit gets what a well-equipped desktop computer has, the same for every method and on every machine:

- **32 GiB for its memory and its temporary files together** (`fit_memory_gib`). All its processes count, the worker with
  everything it has loaded among them. A fit that holds more is ended and the problem fails: it is the method's failure, and
  the row says how much was memory and how much files (`worker_death`).
- **24 GiB of a graphics card** (`card_memory_gib`), for a worker that uses PyTorch. PyTorch then raises the error it
  raises on a card that has no more, and the method does with it what it does there.

What counts as a temporary file: each worker gets a folder of its own for them (`TMPDIR`, inside the one srbf was started
with), which srbf removes with the worker. Everything a fit adds there counts, and so does every file elsewhere that one of
its processes writes or has deleted and still holds open. What was there before the fit doesn't count: what the worker has
loaded, compiled or left behind from an earlier fit. Files that a method writes somewhere else and closes again are not seen;
none of the shipped workers does that with its data.

Every byte counts once: memory that several processes share, a file with two names, and a file that is mapped into memory or
lies on a file system that is itself in memory, which counts as a file.

srbf looks every two seconds. Counting shared memory exactly takes the system about 25 ms per GiB, so srbf does it only when
a quick sum is above the limit, and never looks for more than 4 % of the time. A peak between two looks stays unseen, and at
the moment srbf ends it a fast fit holds some GiB more than the limit.

**What the machine lacks is not the method's failure.** srbf ends the fits above the limit itself, so a worker that ends by
signal 9 was ended by someone else: the system, because the job or the machine as a whole ran out of memory, a scheduler or
a person. The same holds for signal 7, which ends a process whose mapped file finds no space on the disk, and for an error
that says that a disk or a quota is full. Such a problem is counted as srbf's (`error_class: infra`,
[Problems srbf itself failed](results.md#problems-srbf-itself-failed)) and the run is to be done again where there is room.
A machine on which a fit has less than 32 GiB needs a lower `fit_memory_gib`.

The card's limit holds for E2E and NeSymReS too. What these two and the oracle hold in memory and files is not limited,
because they run inside srbf's own process.

**Crashes in a row.** With `max_restarts: 100`, the default and the value in the shipped release and scaling configs, a
few hard problems next to each other do not end a run. A method that crashes on every problem is given up only after 101
of them, each with a new start of the worker. The run then stops with an error, and so it does when the worker cannot be
started again. The problems it has not tried get no row, and the same command continues with them. For a method that
crashes on every problem, these configs also set `runner.check_failures: true`, which stops a run whose worker starts but
fails every fit, for example on a broken GPU ([When a run stops itself](running.md#when-a-run-stops-itself)).

**Processes a worker starts.** The worker runs in a session and process group of its own. Stopping the
worker stops its group and every other process group in its session (a DSO fit runs in a group of its own), so
every process it started stops with it, and srbf stops these sessions when it exits. A worker that exits while
a process it started is still running counts as a crash. When a worker dies on a problem, the row records its exit code,
its signal and whether the system killed it for memory ([Killed from outside](results.md#killed-from-outside)).

### The worker's environment

A worker starts with the environment srbf runs in, less what belongs to srbf's own Python and
caches: `PYTHONPATH` and `PYTHONHOME`, which would load srbf's packages into the worker's interpreter;
`XDG_CACHE_HOME` and every `SIMPLIPY_*` variable, under which srbf's SimpliPy keeps its engines and
reads its settings (a worker with another SimpliPy version would otherwise read engines built by
srbf's); and the Hugging Face cache locations `HF_HOME`, `HF_HUB_CACHE`, `HF_ASSETS_CACHE`,
`HF_DATASETS_CACHE`, `HF_XET_CACHE`, `HUGGINGFACE_HUB_CACHE` and `TRANSFORMERS_CACHE`. Everything
else passes through, among it `PATH`, `HOME`, `CUDA_VISIBLE_DEVICES`, the thread settings
(`OMP_NUM_THREADS` and the like), a Hugging Face token or offline mode, and Julia's settings. The
config's `env` is applied last, so a worker that should share one of the dropped variables gets it
there, for example `env: {XDG_CACHE_HOME: /data/cache}`. The list is
`srbf.subprocess_adapter.WORKER_ENV_DROPPED`.

### The Flash-ANSR worker environment

srbf's tests run without flash-ansr, and no CI job builds a worker environment. The shipped Flash-ANSR worker
(`src/srbf/worker/models/flash_ansr_worker.py`) and its recipe (`scripts/envs/flash-ansr-0.19.1-requirements.txt`)
are checked by hand, with one script, whenever either changes:

```bash
scripts/smoke_worker_env.sh "$SRBF_ROOT/envs/flash-ansr-0.19.1"
```

Run it from srbf's own environment, which must not have flash-ansr. It

1. builds the worker environment at the prefix with `scripts/envs/build_flash_ansr_env.sh`, unless the prefix
   already holds one, and checks its flash-ansr version;
2. downloads the smallest checkpoint, `psaegert/flash-ansr-v25.0-T8-3M` at its pinned revision, and checks the
   SHA-256 of its weights;
3. runs the worker's own tests inside the worker environment, against its flash-ansr
   (`scripts/smoke/test_flash_ansr_worker_in_env.py`), with pytest from a throwaway directory so that the
   environment is not changed;
4. runs the checkpoint through srbf's subprocess adapter on one problem on the CPU
   (`scripts/smoke/test_flash_ansr_worker_real.py`).

It ends with `SMOKE PASSED` and exit code 0, or stops at the first step that fails. A second argument names another
recipe, `scripts/envs/flash-ansr-<version>-requirements.txt`, for a checkpoint that needs another flash-ansr.

## Opening a pull request

Inside an srbf checkout that is installed with `pip install -e .`, `srbf new mymethod --repo`
writes the same four files where a pull request wants them:

1. the worker, `src/srbf/worker/models/mymethod_worker.py`, which a config then refers to as
   `worker: mymethod`,
2. the environment, `envs/mymethod/requirements.txt` or a lock file, with exact versions and where
   the weights come from,
3. the config, `configs/evaluation/mymethod_srbf.yaml`, with its `config_provenance` label,
4. a smoke test, `tests/test_workers/test_mymethod_worker.py`, which fits one toy problem and is
   skipped where the environment does not exist,

and you add a section to [Models](models.md). No other srbf code changes. Before opening it:

- [ ] `srbf check -c <config>` passes on your machine
- [ ] the environment recipe pins versions and says where the weights come from
- [ ] the config declares its `config_provenance`
- [ ] `pre-commit run --all-files` and `pytest tests` pass

After the merge we aim to run the method under the standard protocol, on the problems of the current release, and to
publish its numbers on the [results explorer](https://psaegert.github.io/srbf/), as compute allows. These are not the
numbers of your own suite run. The method's configuration is the same, but a release covers more problem sets, measured
data among them, and reads frozen points, while `suite: srbf` draws its own. To measure the published numbers yourself,
run the method on [the release's configs](running.md#a-releases-configs). Times always depend on the machine
([Fairness](fairness.md#how-time-is-measured)).

## An adapter inside srbf's environment

A method that installs next to srbf without conflicts (Python 3.12 or newer, `torch` 2 and the `simplipy`
version srbf's `pyproject.toml` asks for) can skip the subprocess with an adapter class. The contract is two methods:

```python
class EvaluationModelAdapter(Protocol):
    def prepare(self, *, data_source=None) -> None: ...             # once, before the first problem
    def evaluate_sample(self, sample: EvaluationSample) -> EvaluationResult: ...
```

`prepare` is the adapter's setup before the clock: whatever does not depend on the data, such as
loading or compiling, belongs there or in the constructor. With `runner.warmup: true` the run then
passes srbf's warm-up problem through `evaluate_sample` once and discards the record; its
`metadata` says `warmup: True` and has no `eval_row_index`
([Before the clock](#before-the-clock)). An optional `close()` is called when the run ends, however it ends. An adapter hands its
[candidates](#candidates) over in its record: `candidate_expressions` (a list of strings),
`candidate_notation` (`infix` in the column names it was handed, the default, or `prefix` tokens
joined by spaces in the names `x1, x2, ...`), `candidate_prediction` (the index of its answer among
them, or `None`) and, optionally, `candidate_variables` (the column names, default the record's
`variables`). The run takes them out of the record, judges them with the adapter's engine
(`get_simplipy_engine()`, or a `simplipy_engine` attribute) and stores them; an adapter that hands
none over has its answer as its only candidate. An adapter without an engine runs only with
`runner.candidates: false`. A sample carries `x_support`,
`y_support`, `y_support_noisy` (or `None`), `x_validation`, `y_validation` and `metadata`. The
result is a dict started from `sample.clone_metadata()`, so that the ground truth travels with the prediction.
An in-process adapter writes its expression in the names `x1, x2, ...`, by column position:

```python
import time
from symbolic_data.token_ops import normalize_expression, normalize_skeleton
from srbf.candidates import evaluate_prefix, read_spelled, spell_expression
from srbf.core import EvaluationResult, EvaluationSample


class MyMethodAdapter:
    def __init__(self, *, simplipy_engine, **hyperparameters):
        self.simplipy_engine = simplipy_engine
        self.hyperparameters = hyperparameters
        self._model = None

    def prepare(self, *, data_source=None):
        from mymethod import Regressor                # imported here, so that importing srbf never needs it
        self._model = Regressor(**self.hyperparameters)

    def evaluate_sample(self, sample: EvaluationSample) -> EvaluationResult:
        record = sample.clone_metadata()
        y = sample.y_support_noisy if sample.y_support_noisy is not None else sample.y_support
        start = time.perf_counter()
        try:
            self._model.fit(sample.x_support, y.ravel())
            record["fit_time"] = time.perf_counter() - start
            # Read and evaluate the text as srbf does for a worker: what sympy prints is understood, and a function
            # or a variable the judge does not know is an error.
            names = [f"x{i + 1}" for i in range(sample.x_support.shape[1])]
            expression = spell_expression(str(self._model.expression()), names)
            prefix = read_spelled(self.simplipy_engine, expression, names)
            record["predicted_expression"] = expression
            record["predicted_expression_prefix"] = normalize_expression(prefix)
            record["predicted_skeleton_prefix"] = normalize_skeleton(prefix)
            record["y_pred"], record["y_pred_val"] = evaluate_prefix(
                self.simplipy_engine, prefix, names, sample.x_support, sample.x_validation)
            record["prediction_success"] = True
        except Exception as exc:                      # a failure is a result, not a crash
            record["error"] = str(exc)
            record["prediction_success"] = False
        return EvaluationResult(record)


def build(config):                                    # the model_adapter block of the config
    from simplipy import SimpliPyEngine
    engine = SimpliPyEngine.load(config["simplipy_engine"], install=True)
    return MyMethodAdapter(simplipy_engine=engine, **config.get("hyperparameters", {}))
```

A config names the builder as `module:function`, and nothing in srbf has to change:

```yaml
model_adapter:
  type: mymethod.srbf_adapter:build
  config_provenance: upstream_default
  simplipy_engine: acj-4-llm_0.15
  hyperparameters: {beam: 8}
```

A prediction that failed counts as a miss. An exception that escapes the adapter is recorded the
same way, with the exception as the row's `error`
([Results](results.md#failures-and-placeholders)); catching your method's failures as above lets
you say more about them. The `e2e` and `nesymres` adapters in
`src/srbf/model_adapters.py` are worked examples. The driver fits one problem at a time, so nothing
competes with your method for the machine while it is timed.
