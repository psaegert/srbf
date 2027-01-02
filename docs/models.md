# Models

The methods that come with srbf, how to install each one, and the keys of its `model_adapter`
block. To enter a method of your own, see [Adding your method](adapters.md).

| `type` | method | installation |
|---|---|---|
| `flash_ansr_worker` | [Flash-ANSR](#flash-ansr) and its prior reference, in an environment of their own | `scripts/envs/build_flash_ansr_env.sh`, then download a checkpoint |
| `subprocess`, `worker: flash_ansr_v23` | [Flash-ANSR v23](#flash-ansr-v23), the model of the ICML 2026 paper, on the paper's stack | `scripts/envs/build_flash_ansr_v23_env.sh PREFIX`, then download the checkpoint |
| `subprocess`, `worker: flash_ansr_v7` | [Flash-ANSR v7](#flash-ansr-v7), the model of the master's thesis, on the thesis's code | `scripts/envs/build_flash_ansr_v7_env.sh PREFIX`, then download the checkpoint |
| `pysr` | [PySR](#pysr) | `pip install pysr`, in an environment of its own if you like |
| `subprocess`, `worker: operon` | [Operon](#operon) | `pip install pyoperon==0.6.1 scikit-learn`, in an environment of its own |
| `subprocess`, `worker: rilsrols` | [RILS-ROLS](#rils-rols) | `scripts/envs/build_rilsrols_env.sh`, an environment of its own |
| `subprocess`, `worker: tisr` | [TiSR](#tisr) | `scripts/envs/build_tisr_env.sh envs/tisr`: Julia and TiSR in an environment of their own |
| `nesymres` | [NeSymReS](#nesymres) | `scripts/envs/build_runner_env.sh PREFIX nesymres`, download weights |
| `e2e` | [E2E](#e2e) | `scripts/envs/build_runner_env.sh PREFIX e2e`, download weights |
| `subprocess`, `worker: dso` | [DSR and uDSR\*](#dso) | `scripts/envs/build_dso_env.sh`: a conda environment with Python 3.7 |
| `subprocess`, `worker: gpgomea` | [GP-GOMEA](#gp-gomea) | `scripts/envs/build_gpgomea_env.sh envs/gpgomea`: a conda environment of its own, compiled from source |
| `subprocess`, `worker: qlattice` | [QLattice](#qlattice) | `scripts/envs/build_qlattice_env.sh envs/qlattice`: a virtual environment with Python 3.12 |
| `subprocess`, `worker: bingo` | [Bingo](#bingo) | `scripts/envs/build_bingo_env.sh`, a conda environment of its own |
| `lample_charton`, `brute_force` | [prior sampling and enumeration](#sampling-and-enumeration-baselines) | nothing: they fit constants with srbf's fitter (`srbf.fit`) |
| `oracle` | [the oracle](#the-oracle), a reference given the true formula | nothing: it fits constants with srbf's fitter (`srbf.fit`); no checkpoint |
| `subprocess` | [any method, in its own environment](adapters.md) | yours |

Two keys are common to every block. `config_provenance` states who chose the configuration
([Fairness](fairness.md#configuration-provenance-labels)). `simplipy_engine` names the engine the
predictions are judged with; the srbf suite uses `acj-4-llm_0.15`, which is downloaded on first use.
Every type needs it. A method with an engine of its own, such as a Flash-ANSR checkpoint, keeps that engine in its
environment; srbf judges with the block's.

**One environment per method.** Each method has a dependency set of its own: PySR brings Julia,
and NeSymReS and E2E were released against earlier versions of their libraries. Installed side by
side they conflict, so give each its own virtual environment; srbf installs into all of them.
A method in an environment of its own runs as a worker, which does not take over srbf's import path
(`PYTHONPATH`) or srbf's SimpliPy and Hugging Face caches; the config's `env` block hands it any
variable it should share ([The worker's environment](adapters.md#the-workers-environment)).

## Pinned checkpoints

A method that loads a checkpoint (Flash-ANSR, NeSymReS, E2E, a worker of your own that reads one) names it as
`model`: a checkpoint of srbf's table, `src/srbf/models.json`, or an inline pin `{files: {<file>: <sha256>}}` for a
checkpoint srbf does not ship. The table gives each checkpoint's source, the commit to download it at, and the SHA-256
of each of its files. Before the model loads, the adapter checks every pinned file and stops the run when one is
missing or differs, so a checkpoint uploaded again under the same name cannot change a run's answers. A run records
the pin and the hashes it read in its `__meta__["checkpoint"]`.

NeSymReS and E2E load their published checkpoint when the block names none, since loading either runs code from the
file. A Flash-ANSR block without `model` loads its checkpoint unchecked; every config srbf ships names one, and a
protocol's frozen set holds the table, so changing a pin after a release fails the gate.

| `model` | checkpoint | files |
|---|---|---|
| `psaegert/flash-ansr-v25.0-T8-3M`, `-20M`, `-120M` | the T8 checkpoints (below) | weights, model and tokenizer configs, training configs |
| `psaegert/flash-ansr-v23.0-120M` | the ICML 2026 paper's model ([Flash-ANSR v23](#flash-ansr-v23)) | weights, model and tokenizer configs, training configs |
| `psaegert/flash-ansr-v7.0` | the master's thesis's model ([Flash-ANSR v7](#flash-ansr-v7)) | weights, model and expression-space configs, training configs |
| `nesymres/100M` | NeSymReS's 100M model ([NeSymReS](#nesymres)) | `100M.ckpt`, `config.yaml`, `eq_setting.json` |
| `e2e/model1` | E2E's published model ([E2E](#e2e)) | `model1.pt` |

## Repeatability

srbf seeds no method. Each runs on its library's own default, as a user of the library gets it: srbf passes no seed,
and it refuses a config that would set one (`seed`, `random_state` or `random_seed` anywhere in a `model_adapter`
block). Two adapter types may carry a seed, and no protocol config gives them one. The oracle's is for the
[acceptance of the frozen draws](benchmarks.md#draws-the-same-data-for-every-method), which fits the ground truth from
seeded starting values to check the data. `lample_charton`'s chooses among a catalog's stored formulas
([Sampling and enumeration baselines](#sampling-and-enumeration-baselines)); no protocol config runs this baseline.

Four environment builds in `scripts/envs/` seed a check fit: `build_bingo_env.sh` (`random_state=0`),
`build_rilsrols_env.sh` (`random_state=1`), `build_gpgomea_env.sh` (`seed=1`) and `build_qlattice_env.sh`
(`random_seed=1`) each fit one toy problem, to show that the environment installs and computes. The builds of RILS-ROLS
and GP-GOMEA stop when the fit is poor; those of Bingo and QLattice print the answer. They fit no benchmark problem and
write no result row.

The table gives, per method, what its library does when it gets no seed, whether two runs of the same code on the
same problems and the same hardware give the same answers, and the evidence or the cause. The key is the method's name
in a protocol's frozen set (`srbf.answer_replay.method_key`); methods that share a key are replayed together.

| method | key | without a seed | repeatable on the same hardware | evidence or cause |
|---|---|---|---|---|
| Flash-ANSR T8-3M, T8-20M, T8-120M | `flash_ansr_worker` | flash-ansr draws from torch's and numpy's generators, which the process seeds from fresh entropy | no | unseeded (srbf seeds no method). Two unseeded runs of the same 8 problems shared 0 to 1 of their 8 answers |
| Flash-ANSR prior reference | `flash_ansr_worker` | as T8 | no | unseeded (srbf seeds no method) |
| Flash-ANSR v23 | `subprocess:flash_ansr_v23` | its decoding samples from torch's generator, seeded from fresh entropy; flash-ansr 0.4.5 seeds each refiner process from fresh entropy and collects the constant fits in the order they finish | no | unseeded (srbf seeds no method). Two runs of the same 4 FastSRB problems at 8 draws, one machine, shared 0 of their 4 answers. With a seed the draws repeat but the constant fits do not, with more than one refiner process ([Flash-ANSR v23](#flash-ansr-v23)) |
| Flash-ANSR v7 | `subprocess:flash_ansr_v7` | its beam search is deterministic; the starting values of its constant fits come from numpy's generator, which the process seeds from fresh entropy | no | unseeded (srbf seeds no method). Two runs of the same 4 FastSRB problems at 8 beams, one machine, shared 0 of their 4 answers. Seeded once before loading, two runs of the thesis's code on the same 200 problems agreed on 199 to 200 ([Flash-ANSR v7](#flash-ansr-v7)) |
| PySR | `pysr` | PySR draws its search's seed from numpy's generator (`random_state=None`), seeded from fresh entropy | no | unseeded (srbf seeds no method). PySR repeats a search only with `deterministic=True`, which requires a serial search: another method than the multithreaded search srbf runs. Two runs of the same problems gave different answers |
| Operon | `subprocess:operon` | pyoperon draws its seed from Python's generator (`random_state=None`); the noise estimate's random forest is unseeded, as in the first author's wrapper | no | unseeded (srbf seeds no method) |
| RILS-ROLS | `subprocess:rilsrols` | the package's default seed, `random_state=0`, in every fit | not measured | the tag-day replay measures it |
| TiSR | `subprocess:tisr` | Julia's generator, which the process seeds from fresh entropy | no | unseeded (srbf seeds no method). A seed would not make TiSR repeat either ([TiSR](#tisr)): two runs of the same problems from the same seeds gave different answers |
| NeSymReS | `nesymres` | its beam search is deterministic; the starting values of its constant fit come from numpy's generator, which the process seeds from fresh entropy | no | unseeded (srbf seeds no method) |
| E2E | `e2e` | its decoding samples from torch's generator and its constant fit starts from numpy's, both seeded from fresh entropy | no | unseeded (srbf seeds no method) |
| DSR, uDSR\* | `subprocess:dso` | DSO's default seed, `experiment.seed` 0 shifted by a hash of the task's name, in every fit | not measured | the tag-day replay measures it. With a seed fixed by srbf, two runs of 254 problems, one fit per core and four fits sharing a node, gave the same answers on all 254 (DSR), and on 120 of 120 (uDSR\*) |
| GP-GOMEA | `subprocess:gpgomea` | GP-GOMEA seeds itself from the clock in seconds (`srand(time(NULL))`) | no | unseeded (srbf seeds no method) |
| QLattice | `subprocess:qlattice` | `feyn.QLattice()` seeds none of Python's, numpy's or its core's generators | no | unseeded (srbf seeds no method) |
| Bingo | `subprocess:bingo` | Bingo seeds no generator without a `random_state`, and draws from numpy's and Python's as the process seeded them, from fresh entropy | no | unseeded (srbf seeds no method) |
| the oracle | `oracle` | srbf's fitter draws its starting values from numpy's generator, which the process seeds from fresh entropy | no | unseeded (srbf seeds no method) |

Packing evidence holds for the unseeded runs too. Where fits sharing a node or a GPU gave the same answers as fits
alone from the same seed (DSR and QLattice on 254 of 254 problems, uDSR\* on 120 of 120, T8-120M at K=4 on 8 of 8),
packing changes no answer, so the answers of unseeded packed fits follow the same distribution as unseeded fits alone.

On a protocol's tag day the answer replay ([`draws`](benchmarks.md#draws-the-same-data-for-every-method)) runs
the same code twice on the release's reference partition and fills in the cells that say not measured. A method
whose two runs agree is held by its answers; every other method is on the frozen set's list of unrepeatable
methods (`srbf.frozen_paths.UNREPEATABLE`) and is held by its fingerprint and its request replay.
`tests/test_eval/test_repeatability.py` fails when that list and this table disagree.

## The operators a method searches over

The formulas of the benchmarks use sines, logarithms, powers and a few rarer functions. srbf groups the operators its
judge reads into families and gives a method its operators by family, never by what a single problem needs. **A family
covers the benchmarks when at least one formula of the suite uses one of its operators.** The table counts these problems
in Release 2026-12:

| family (info only) | operators (info only) | problems whose formula uses it (info only) | among the covering families (info only) |
|---|---|---|---|
| arithmetic | `+` `-` `*` `/` `neg` `inv` | 13,660 | yes |
| powers and roots | `^` `rootn` | 6,519 | yes |
| absolute value | `abs` | 274 | yes |
| exponential and logarithm | `exp` `log` | 3,096 | yes |
| trigonometric | `sin` `cos` `tan` | 5,310 | yes |
| inverse trigonometric | `asin` `acos` `atan` | 183 | yes |
| hyperbolic | `sinh` `cosh` `tanh` | 25 | yes |
| inverse hyperbolic | `asinh` `acosh` `atanh` | 0 | no |
| rounding | `floor` `ceil` | 0 | no |
| maximum and minimum | `max` `min` | 0 | no |
| modulo | `mod` | 0 | no |
| two-argument arctangent | `atan2` | 0 | no |
| error function | `erf` `erfc` | 33 | yes |
| harmonic number | `harmonic` | 6 | yes |
| Bessel | `besselj` `bessely` `besseli` `besselk` | 3 | yes |

A formula is counted as its catalog writes it, which is how the release's draws store it (the field `expression`). A square
root counts as `rootn`, a cotangent as trigonometric and an arccotangent as inverse trigonometric. 13,873 of the 14,261
problems have a formula, 677 of them in the data part; the other 388 are measured data without one.

Which operators a method gets depends on what it lets its user choose:

1. **The operators are fixed** by the method's code or its trained model (RILS-ROLS, NeSymReS, E2E, the Flash-ANSR
   models): it uses exactly those.
2. **The user may add any function as an operator** (PySR, TiSR): it gets every operator of the covering families.
3. **The user chooses from a built-in list** (Operon, DSO, GP-GOMEA, QLattice, Bingo): it gets the operators of the
   covering families that are on its list. srbf adds none the method lacks. A protected variant, such as a logarithm of
   the absolute value, is used only where the list has no plain one.

`src/srbf/worker/srbf_worker_operators.py` holds the families. The PySR and TiSR workers take their operators from it,
and each method's section below lists what it searches over.

## Flash-ANSR

A Flash-ANSR checkpoint is tied to a flash-ansr and SimpliPy that share its vocabulary, canonical forms and engine.
srbf does not import flash-ansr. The adapter type `flash_ansr_worker` runs a checkpoint in
an environment that has them, through the shipped worker `src/srbf/worker/models/flash_ansr_worker.py`, and judges its
answers with srbf's engine like any other method's.

The T8 checkpoints were trained with flash-ansr 0.14.0 and SimpliPy 0.14.6 (their model cards say so); srbf runs them
with flash-ansr 0.19.1. The environment runs SimpliPy 0.14.8, the security release of that line
([GHSA-9wrh-8xx4-gmh5](https://github.com/psaegert/simplipy/security/advisories/GHSA-9wrh-8xx4-gmh5)), which
flash-ansr 0.19.1 accepts; seeded fits of T8-3M under 0.14.8 and 0.14.7 return the same answers and the same
candidates. Each names its own SimpliPy engine (`acj-5-4-llm`), and only that SimpliPy line loads it. The recipe
`scripts/envs/flash-ansr-0.19.1-requirements.txt` pins this environment, every package at its exact version, and the
build script installs it without resolving anything:

```bash
scripts/envs/build_flash_ansr_env.sh "$SRBF_ROOT/envs/flash-ansr-0.19.1"      # Python 3.13; torch 2.14.1 for CUDA 13.0
"$SRBF_ROOT/envs/flash-ansr-0.19.1/bin/hf" download psaegert/flash-ansr-v25.0-T8-3M \
    --revision d1324395d53191833e4b5927d3e5322aea902ade --local-dir "$SRBF_ROOT/models/psaegert/flash-ansr-v25.0-T8-3M"
```

The recipe's torch is the CUDA 13.0 build from PyPI, which needs an NVIDIA driver of version 580 or newer; on a
machine without a GPU it runs on the CPU. `hf` comes with the environment's `huggingface_hub` and puts each
checkpoint where the configs look for it:

| checkpoint | revision |
|---|---|
| `psaegert/flash-ansr-v25.0-T8-3M` | `d1324395d53191833e4b5927d3e5322aea902ade` |
| `psaegert/flash-ansr-v25.0-T8-20M` | `d4b45cf7190449a48b6e9b12ae0c4ee508903a07` |
| `psaegert/flash-ansr-v25.0-T8-120M` | `4e181f36611dd58c484c13f13c0cd371e3c69c91` |

These revisions are the commits whose files srbf pins, and each config names its checkpoint as `model`
([Pinned checkpoints](#pinned-checkpoints)): a checkpoint downloaded at another commit is refused if its files differ.
`scripts/smoke_worker_env.sh` checks an environment end to end
([The Flash-ANSR worker environment](adapters.md#the-flash-ansr-worker-environment)). The configs
`configs/evaluation/scaling/flash-ansr-v25.0-T8-*_srbf.yaml` evaluate the three sizes and the prior reference on the
whole suite along a ladder of 1 to 32,768 draws in steps of 8 (the prior reference to 4,096;
[The board's ladders](running.md#the-boards-ladders)).

```yaml
model_adapter:
  type: flash_ansr_worker
  config_provenance: author_blessed
  python: "{{ROOT}}/envs/flash-ansr-0.19.1/bin/python"
  simplipy_engine: acj-4-llm_0.15          # the judge's engine; the checkpoint keeps its own
  model_path: "{{ROOT}}/models/psaegert/flash-ansr-v25.0-T8-3M"
  model: psaegert/flash-ansr-v25.0-T8-3M             # the pin its files are checked against
  device: cuda
  precision: bf16
  evaluation_config:
    n_restarts: 8
    refiner_method: curve_fit_lm
    refiner_p0_noise: normal
    refiner_p0_noise_kwargs: {loc: 0.0, scale: 5}
    ranking: {mode: mdl}
    generation_config:
      method: softmax_sampling
      kwargs: {draws: 1024, max_len: 160, batch_size: 128, temperature: 1, simplify: true, unique: true}
  generation_overrides:
    kwargs:
      draws: !sweep {name: ladder, values: [1, 32, 1024]}
```

The block takes the keys below and the keys of every worker (`env`, `timeout`, `worker_log`, `max_restarts`; see
[the config keys](adapters.md#the-config-keys)).

| key | default | meaning |
|---|---|---|
| `python` | required | the interpreter of the environment that has the checkpoint's flash-ansr and SimpliPy |
| `simplipy_engine` | required | the engine srbf judges the answers with; the checkpoint keeps its own in its environment |
| `model_path` | required | the checkpoint directory |
| `model` | none | the checkpoint's pin ([Pinned checkpoints](#pinned-checkpoints)); without it the checkpoint loads unchecked |
| `evaluation_config` | required | a mapping, or the path of a YAML file that holds it |
| `evaluation_config.generation_config` | required | `method` (`softmax_sampling`, or `prior_sampling` for the prior reference) and its `kwargs`; `draws` is the budget. With `prior_sampling` also `holdout_pools`, the versions of the held-out benchmarks |
| `evaluation_config.n_restarts`, `refiner_p0_noise` | required | restarts of the constant fit and the distribution of its starting points |
| `evaluation_config.refiner_method` | `curve_fit_lm` | the optimizer of the constant fit |
| `evaluation_config.prune_constant_budget` | `0` | how many of the best fitted candidates also get variants with constants removed: a count above 1, or a share of the candidates up to 1; 0 is none |
| `evaluation_config.numpy_errors` | the environment's flash-ansr's own default (flash-ansr 0.19.1: `ignore`) | the floating-point error policy during the constant fits. Sent to the worker only when the block names it |
| `evaluation_config.ranking` | required | how the prediction is chosen among the fitted candidates; see below. A `ranking` block directly under `model_adapter` replaces it |
| `generation_overrides`, `evaluation_overrides` | none | mappings merged over `generation_config` and `evaluation_config`: the place for a `!sweep` |
| `device` | `cpu` | the device of the model |
| `precision` | the environment's flash-ansr's default | the transformer's arithmetic at inference: `auto`, `bf16` or `fp32` (below) |
| `refiner_workers` | `all` | processes that fit constants in parallel: an int (0: none), or `all`, the CPUs the worker may run on (its affinity mask). The worker always gives flash-ansr a number: flash-ansr 0.19's own default is every core of the machine, 0.20's the process's, so on a cluster node the two would differ. Every row records it (`refiner_workers`) |
| `persistent_refine_pool` | `true` | keep one pool of these processes for all problems, started before the model moves to the GPU; `false` starts one per fit |
| `emission` | the environment's flash-ansr's own default (`fittable` where the option exists) | which constants the model spells itself. Sent to the worker only when the block names it, so a flash-ansr without the option is never handed one |
| `refine_scope` | `fittable` | which constants the refiner fits |
| `constant_ladder` | on | re-spell fitted constants as integers, fractions and multiples of \(\pi\) and \(e\), and let the ranking choose |
| `refine` | none | a mapping of refiner settings in flash-ansr's own names (the fields of its `RefineConfig`), passed to the worker as written: the way to set a refiner option that has no key above. A field also set through one of srbf's keys is refused by name; a name the environment's flash-ansr does not know is refused when the worker loads the checkpoint |
| `complexity` | `none` | condition the model on a target complexity: `none` or a number. `ground_truth` is refused: a worker never sees the ground truth |

**Ranking.** `mode` is required and takes one of three values.

```yaml
ranking: {mode: mdl}                                    # the two-part code: (N/2) log2 FVU + the expression's description length in bits
ranking: {mode: mdl, mdl_strength: 1e-2}                 # log10 FVU + a fixed weight per bit
ranking: {mode: weighted, weights: {n_nodes: 0.05}}      # log10 FVU + weighted size measures
ranking: {mode: pareto, metrics: [fvu, n_nodes], tie_break: fvu}
```

srbf refuses the loose ranking keys of older configs and passes the block on as written; the worker's flash-ansr
resolves it and refuses keys it does not know. The resolved ranking is stored in every result file, and the run
record keeps the refiner and generation settings as the worker's flash-ansr applied them (`worker.refine`,
`worker.generation`), beside the configuration as written.

**What the worker returns.** The model's answer and every candidate it fitted, best first, each an infix string in
the problem's column names with its fitted constants at full precision. Each goes to the run as one of the problem's
candidates, read and judged by srbf like every method's ([How an expression is read](adapters.md#how-an-expression-is-read),
[Candidates](adapters.md#candidates)); `runner.candidates` stores them. The answer and every candidate are scored by what the
model's `predict` gives for them, after the clock ([The method's own prediction](results.md#the-methods-own-prediction)).
The model reads a narrower problem padded with zero columns, in its fit and in `predict`, so a variable it writes beyond
the problem's columns counts as 0 in its values. The text keeps the variable and is priced as written. With
`runner.judge_candidates: false` the candidates are judged after the run, on a computer without a graphics card
([Judging after the run](adapters.md#judging-after-the-run)). `fit_time` is measured around the model's
fit; loading the checkpoint is the worker's `load`, before the clock
([Setup before the clock](fairness.md#setup-before-the-clock)). The result file records the worker's flash-ansr,
SimpliPy and torch versions, the checkpoint's SHA-256 and engine, and the resolved ranking.

**Precision.** `auto` is bf16 on a CUDA device with native bf16 (compute capability 8.0 or newer) and fp32 elsewhere;
`bf16` is an error where it is not native; `fp32` is full precision. A flash-ansr that has this setting applies it;
for one that does not, such as the T8 environment's, the worker runs the fit under bf16 autocast by the same rule.
Without the key the environment's flash-ansr keeps its own default, fp32 for the T8 environment. Every row records the
precision in force as `inference_precision`. srbf's configs of the T8 models set `bf16`: they run in bf16, and on a
GPU without native bf16 the run stops with an error instead of running in fp32, as `auto` would there. The older
models [v23](#flash-ansr-v23) and [v7](#flash-ansr-v7) run in fp32. Every row and the worker's `info` also record
`inference_fused_qk_norm`: whether the model's QK-norms ran in flash-ansr's fused inference form
(`compute.fused_qk_norm`), read from the model as it ran; `None` for a model without QK-norm or a flash-ansr without
the switch (the T8 environment's). Draws in bf16 differ across the switch, as across the precision: rows with
different values are never compared as one run.

**The prior reference.** With `generation_config.method: prior_sampling` the model is not used: the
candidates are drawn from the training prior that ships beside the checkpoint
(`catalog_train.yaml`) and then fitted and ranked like any other. It measures what the prior alone
is worth (`configs/evaluation/scaling/flash-ansr-v25.0-T8-prior_srbf.yaml`). The prior never proposes a law of the
benchmarks it holds out. The file beside the checkpoint names those benchmarks without a version, so it would read
their newest one and the prior would change with every new version. `generation_config.holdout_pools` therefore names
each with the version the model was trained with (`name@version`), and the worker refuses a list that leaves one out,
adds one or gives no version.

## Flash-ANSR v23

The model of the ICML 2026 paper, `psaegert/flash-ansr-v23.0-120M`, run on the stack it was released with:
flash-ansr 0.4.5, SimpliPy 0.2.12 and the checkpoint's own engine, `dev_7-3`. Current flash-ansr releases do not
load the checkpoint and current SimpliPy releases refuse its engine, so its worker (`worker: flash_ansr_v23`,
`src/srbf/worker/models/flash_ansr_v23_worker.py`) runs in an environment of its own and never imports srbf; srbf
judges its answers with the block's engine.

```bash
scripts/envs/build_flash_ansr_v23_env.sh "$SRBF_ROOT/envs/flash-ansr-0.4.5"      # Python 3.13; torch 2.13.0 for CUDA 13.0
"$SRBF_ROOT/envs/flash-ansr-0.4.5/bin/hf" download psaegert/flash-ansr-v23.0-120M \
    --revision b14a0798ef6e113e8166abb9b65d8c37e42daf9a --local-dir "$SRBF_ROOT/models/psaegert/flash-ansr-v23.0-120M"
```

The build installs `scripts/envs/flash-ansr-0.4.5-requirements.txt` (every package at its exact version, nothing
resolved, torch from PyTorch's CUDA 13.0 index), checks the environment against it, and installs `dev_7-3` into the
environment's `cache/`. SimpliPy 0.2.12 reads an engine's manifest from Hugging Face on every load; the config points
the worker at that cache and keeps it offline (`XDG_CACHE_HOME`, `HF_HOME`, `HF_HUB_OFFLINE`), so a node without a
network loads the engine from there.

```yaml
model_adapter:
  type: subprocess
  worker: flash_ansr_v23
  config_provenance: author_blessed
  python: "{{ROOT}}/envs/flash-ansr-0.4.5/bin/python"
  simplipy_engine: acj-4-llm_0.15
  model: psaegert/flash-ansr-v23.0-120M
  env: {PYTHONPATH: "", XDG_CACHE_HOME: "{{ROOT}}/envs/flash-ansr-0.4.5/cache",
        HF_HOME: "{{ROOT}}/envs/flash-ansr-0.4.5/cache/huggingface", HF_HUB_OFFLINE: "1", OMP_NUM_THREADS: "1"}
  options:
    model_path: "{{ROOT}}/models/psaegert/flash-ansr-v23.0-120M"
    choices: 4096
    device: cuda
    refiner_workers: all
```

| option | default | meaning |
|---|---|---|
| `model_path` | required | the checkpoint directory |
| `choices` | required | the budget: draws per problem |
| `generation` | the paper's | overrides of the sampling settings: `top_k` 0, `top_p` 1, `max_len` 64, `batch_size` 128, `temperature` 1, `valid_only`, `simplify` and `unique` on |
| `n_restarts`, `refiner_method`, `refiner_p0_noise`, `refiner_p0_noise_kwargs`, `parsimony` | `8`, `curve_fit_lm`, `normal`, `{loc: 0, scale: 5}`, `0.05` | the constant fits and the ranking, log10 FVU + parsimony × length |
| `device` | `cpu` | |
| `refiner_workers` | `all` | processes for the constant fits: an int, or `all`, the CPUs the worker may run on (its affinity mask). srbf's configs give each one thread (`OMP_NUM_THREADS` 1); every row records the count and the threads |

Inference is fp32, the only mode of flash-ansr 0.4.5. The model reads the first columns its encoder was trained on
(`extra.n_inputs_used`) and sees a narrower problem zero-padded
([Variables the problem does not have](adapters.md#variables-the-problem-does-not-have)). It writes
v23's operators (`pow2`, `pow1_3`, `mult4`,
`div2`, ...), which the worker writes in the current vocabulary (`x**2`, `rootn(x, 3)`, `4*x`, `x/2`) with the same
values. srbf scores what the model's `predict` gives
([The method's own prediction](results.md#the-methods-own-prediction)). srbf passes no seed ([Repeatability](#repeatability)):
the draws come from torch's
generator, seeded from fresh entropy, and flash-ansr 0.4.5 seeds each refiner process from fresh entropy and collects
the constant fits in the order they finish, as the paper ran it.

## Flash-ANSR v7

The model of the master's thesis, `psaegert/flash-ansr-v7.0`, run on the code it was published with: flash-ansr at
commit `6453f75` (2025-02-15) and the thesis's operators package, nsrops (flash-ansr's `nsrops/` at commit `166d028`),
with every other package at the version PyPI served on 2025-01-24. Its worker (`worker: flash_ansr_v7`,
`src/srbf/worker/models/flash_ansr_v7_worker.py`) runs in an environment of its own and never imports srbf.

```bash
scripts/envs/build_flash_ansr_v7_env.sh "$SRBF_ROOT/envs/flash-ansr-v7"      # Python 3.12.8; torch 2.5.1 for CUDA 12.4
"$SRBF_ROOT/envs/flash-ansr-v7/bin/huggingface-cli" download psaegert/flash-ansr-v7.0 \
    --revision 51c5a98c3f045de76607d782b39465f4dd65d5bf --local-dir "$SRBF_ROOT/models/psaegert/flash-ansr-v7.0"
```

The build installs `scripts/envs/flash-ansr-v7-requirements.txt` without resolving anything; installs nsrops and puts
flash-ansr's `src/` under the environment (`code/flash-ansr-6453f75/src`), both from GitHub's archives of their commits
and checked against the digests of their files; and downloads NLTK's wordnet, which the code imports, into
`nltk_data/`. The config hands the worker both (`PYTHONPATH`, `NLTK_DATA`).

```yaml
model_adapter:
  type: subprocess
  worker: flash_ansr_v7
  config_provenance: author_blessed
  python: "{{ROOT}}/envs/flash-ansr-v7/bin/python"
  simplipy_engine: acj-4-llm_0.15
  model: psaegert/flash-ansr-v7.0
  env: {PYTHONPATH: "{{ROOT}}/envs/flash-ansr-v7/code/flash-ansr-6453f75/src",
        NLTK_DATA: "{{ROOT}}/envs/flash-ansr-v7/nltk_data", HF_HUB_OFFLINE: "1", OMP_NUM_THREADS: "1"}
  options:
    model_path: "{{ROOT}}/models/psaegert/flash-ansr-v7.0"
    beam_width: 32
    device: cuda
    threads: all
```

| option | default | meaning |
|---|---|---|
| `model_path` | required | the checkpoint directory |
| `beam_width` | `32` | the budget: beams per problem |
| `max_len`, `equivalence_pruning`, `n_restarts`, `refiner_method`, `p0_noise`, `p0_noise_kwargs`, `numeric_head`, `parsimony` | `32`, on, `8`, `curve_fit_lm`, `uniform`, `{low: -5, high: 5}`, off, `0` | the thesis's settings for the beam search, the constant fits and the ranking, FVU + parsimony × length; the class's own defaults differ, so the worker passes these |
| `device` | `cpu` | |
| `threads` | `all` | torch's threads: an int, or `all`, the CPUs the worker may run on. srbf's configs run BLAS on one thread (`OMP_NUM_THREADS` 1); every row records both |

Inference is fp32, as in the thesis. The encoder takes 3 input columns: the class keeps the first 3 of a wider problem
(`extra.inputs_used`, recorded as `inputs_cut_by: method`) and sees a narrower one zero-padded
([Variables the problem does not have](adapters.md#variables-the-problem-does-not-have)). v7's operators are
written with the semantics they have in v7: `pow1_2` to `pow1_5` as real powers `x**(1/2)` to `x**(1/5)`, which are
NaN for x < 0, `inv` as `1/x` and `neg` as `-x`. srbf scores what the class's `predict` gives
([The method's own prediction](results.md#the-methods-own-prediction)). Two runs of the class on the same 200 problems, each seeded once
before loading, agreed on 199 or 200 answers: the others differ inside the class's fit, on problems where two answers
fit to machine precision. srbf's worker passes no seed ([Repeatability](#repeatability)): the starting values of the
constant fits come from numpy's generator, seeded from fresh entropy.

## The oracle

The adapter type `oracle` is a reference, not a method. It is given each problem's ground truth, the true formula,
and only has to fit its constants. It shows how often fitting alone recovers a formula whose form is known, which
bounds what a method that first has to find the form can reach. It needs no checkpoint and nothing beyond srbf:

```yaml
model_adapter:
  type: oracle
  config_provenance: author_blessed
  simplipy_engine: acj-4-llm_0.15
  refiner_method: curve_fit_lm
  refiner_p0_noise: normal
  refiner_p0_noise_kwargs: {loc: 0.0, scale: 5}
  ranking: {mode: mdl}
  n_restarts: !sweep {name: ladder, values: [1, 32, 1024]}
```

Each fittable literal of the ground truth (a coefficient or an offset: what SimpliPy's `mask_fittable` policy masks)
becomes a free constant, and each structural literal (a pow exponent, a root index) stays as written. The constants
are then fitted by srbf's fitter (`srbf.fit`):
`n_restarts` Levenberg-Marquardt fits from random starting values, the best fit in its canonical form, the constant
ladder, a duplicate with the exponents free, and the two-part code, which picks the answer among these spellings. The
oracle ranks by the two-part code only: its `ranking` block says `{mode: mdl}` and nothing else. The answer and every spelling go to the run as
the problem's candidates ([Candidates](adapters.md#candidates)). No checkpoint, tokenizer or vocabulary takes part: a
formula over any number of variables, with any operator the engine reads, is fitted as it is written. A problem
without a ground truth (a data catalog) gets no answer.

The fitter follows flash-ansr 0.20.1's and draws the same starting values from the same seed. It differs in seven points:

- **The derivatives come from the formula.** They are computed for all constants in one pass, where flash-ansr moves one
  constant after the other and evaluates the formula each time. A derivative counts as zero where a small step of its
  constant (a relative 1.5e-8) changes no prediction. At a point where the rules of differentiation give no number
  although the formula has a value, such as \(\sqrt{c x}\) at \(x = 0\), a numerical difference takes its place. A
  formula with an operator that has no derivative in `srbf.fit.derivatives`, such as a Bessel function, is fitted with
  numerical differences throughout, as in flash-ansr.
- **The search ends when the constants stop moving** (by a relative 1.5e-8), and not because a step brings little. With \(k\)
  constants it has \(200 (k + 1)\) evaluations, a set of derivatives counting as \(k\) and each numerical difference
  beside them as one more. When they are used up, the best constants it has seen are kept.
- **A short constant stays as it is.** Where the constant ladder spells one constant shorter, it fits the others again,
  except those that have at most eight digits already.
- **Errors are squared in a unit of the targets' size** (the power of two above the largest \(|y|\)), so that targets
  beyond 1e154, whose squares no float holds, can be fitted.
- **Two spellings of a fit are compared in that unit too.** The simplified formula takes over the fitted constants only
  where both predict the same, up to 1e-12 of the unit and a relative 1e-9. Otherwise it is fitted as its own formula, or
  the fitted one stays. So \(c (1 - x)\) and \(c (x - 1)\) are told apart at targets near 1e-20 as well as at targets near 1.
- **A formula may have more constants than points to fit.** MINPACK, which runs the Levenberg-Marquardt search, needs a point
  per constant. With fewer points the search is scipy's trust-region one, with the same derivatives and limits. Many sets of
  constants then fit equally well, and the answer is one of them. In Release 2026-12 this concerns seven of the twelve
  formulas of Friedman's random function generator (586 to 938 constants, 512 points).
- **A fitted value stays a free constant** when a form fitted under `refine_scope: placeholders`, as every re-spelling of
  the ladder is, simplifies after the fit. A value the formula or the ladder wrote stays written.

The [prior sampling and enumeration baselines](#sampling-and-enumeration-baselines) fit their constants with the same
`Refiner`, so the first, second, fourth and fifth point hold for them too.

| key | default | meaning |
|---|---|---|
| `simplipy_engine` | required | the engine that reads, fits and prices the ground truth |
| `ranking` | required | how the answer is chosen among the fitted spellings, as for [Flash-ANSR](#flash-ansr) |
| `n_restarts` | 8 | fits from new random starting values: the oracle's budget |
| `refiner_method` | `curve_fit_lm` | the optimizer of the fit |
| `refiner_p0_noise`, `refiner_p0_noise_kwargs` | `normal`, `{loc: 0.0, scale: 5}` | the distribution of the starting values |
| `refine_scope` | `fittable` | which literals are fitted: `fittable`, `placeholders` (the free constants only, also after a fit changed the form) or `all` (the exponents too) |
| `refine_typed_spans` | `freeze_then_free` | `freeze_then_free` fits a duplicate with the exponents free beside the formula as written; `freeze` does not |
| `constant_ladder` | on | re-spell fitted constants as integers, fractions and multiples of \(\pi\) and \(e\), and let the ranking choose |
| `numpy_errors` | `ignore` | the floating-point error policy during the fit |
| `seed` | none | fixes every starting value. The [acceptance of the frozen draws](benchmarks.md#draws-the-same-data-for-every-method) sets it to check the data; no protocol config sets it, so the oracle draws fresh entropy ([Repeatability](#repeatability)) |

`configs/evaluation/scaling/oracle_srbf.yaml` evaluates it on the whole suite along 1 to 512 restarts. The judge is
strict for the oracle as for every method: where the refitted law comes back in another form, a constant factor or a
root spelled differently, that is another structure.

**How much a repeat can differ.** A least-squares fit adds up over the points, and sums of rounded numbers depend on
their order. With the same four starting values but the points in another order, the oracle's answer cost another number
of bits on 13 % of 1,621 problems sampled from the suite. Its mean front area moved by 0.004, with a standard error of
0.002. With the numerical libraries limited to other processor instructions, 5 % changed and the mean moved by at most
0.003, with a standard error of 0.002. So averages over many problems can be compared between runs, to a few thousandths
of the front area; the bits of a single law can not without repeats. Six formulas of more than 500 tokens and 51 problems
without an answer were left out of this check.

`fit_time` is the time of the fit alone: the oracle loads nothing and runs no model. A `flash_ansr_worker` block
refuses `generation_config.method: oracle`; the oracle is this type.

## PySR

```bash
scripts/envs/build_pysr_env.sh envs/pysr     # needs uv and curl; downloads Julia and compiles SymbolicRegression.jl
```

`type: pysr` runs PySR through the [worker protocol](adapters.md), so `pysr` and Julia only have to
exist in the interpreter named by `python`. The build script creates that environment: Python 3.13 with pysr 2.3.0
and the exact package list of `scripts/envs/pysr-requirements.txt`, Julia 1.12.7, and the Julia project
`scripts/envs/pysr/` (SymbolicRegression.jl 2.4.0, every Julia package at the version its `Manifest.toml` records).
It checks that the Python environment holds exactly the listed packages and that the Manifest is unchanged after
the first import. Name `envs/pysr/python` in the config: it points juliacall at that Julia, project and depot, offline.

```yaml
model_adapter:
  type: pysr
  config_provenance: upstream_default
  simplipy_engine: acj-4-llm_0.15
  python: "{{ROOT}}/envs/pysr/python"          # the build script's interpreter; default: srbf's
  niterations: 100
  options:
    threads: all                               # Julia's threads: the CPUs the worker may run on
```

| key | default | meaning |
|---|---|---|
| `niterations` | `100` | search iterations: the budget |
| `timeout_in_seconds` | `86400` | PySR's own limit on one search, 24 hours; a guard, not the budget. PySR returns the equations it has when it passes |
| `maxsize`, `parsimony` | PySR's defaults | passed on only when set; published results leave them unset ([Fairness](fairness.md#baselines-run-at-their-upstream-defaults)) |
| `model_selection` | `best` | which equation of PySR's hall of fame is the prediction |
| `options.threads` | `all` | the threads Julia starts with: an int, or `all`, the CPUs the worker may run on (its affinity mask, which a job's allocation or a lane's `taskset` sets), not the machine's. PySR searches its populations on them (its default parallelism, multithreading). The worker sets them before PySR loads Julia, checks the count Julia started with, and records it in every row (`julia_threads` in `extra`); a `PYTHON_JULIACALL_THREADS` or `JULIA_NUM_THREADS` in its environment that disagrees is refused |
| `warmup` | `true` | run a throwaway fit in the worker's `setup`, before the clock, so that Julia's one-time compilation is not part of the first problem's time. Skipped when srbf's warm-up problem follows (`runner.warmup: true`), a fit at the run's own options that compiles the same code |
| `python`, `env`, `timeout`, `max_restarts`, `worker_log` | | as for every worker ([the config keys](adapters.md#the-config-keys)) |

**Operators.** PySR takes any Julia function as an operator, so it searches over every operator of the
[covering families](#the-operators-a-method-searches-over):
- with two arguments `+ - * / ^ rootn besselj bessely besseli besselk`;
- with one argument `neg inv abs exp log sin cos tan asin acos atan sinh cosh tanh erf erfc harmonic`.

Julia has no `rootn`, `harmonic` or Bessel function that returns NaN outside its domain, so the worker defines them as
the judge evaluates them; a Bessel function takes its order first, `besselj(0, x1)`. PySR searches in single precision
(Float32). These definitions compute in double precision and round the result once.

**What it returns.** The worker returns PySR's own predictions and the whole hall of fame as the problem's candidates
([Candidates](adapters.md#candidates)), and keeps PySR's measures of each equation in the `equations` column.
`fit_time` is PySR's `fit`. PySR writes its hall of fame inside that call (each equation's string, its SymPy
form and a compiled function), which the worker cannot separate from the search without changing PySR, so it
stays in `fit_time`: about 4 to 20 ms per problem on twelve FastSRB problems at 2 and 32 iterations, under
0.4 % of the fit. The predictions the worker asks of PySR come after the clock
([When the clock stops](fairness.md#when-the-clock-stops)).

PySR's own limit ends a search, not a stall outside it: in some fits one thread kept running after the search had ended,
turning the result into SymPy, for more than an hour in the worst case. srbf lets such a fit go on, up to its own limit
([Time limits](adapters.md#the-config-keys)), and reports it.
`configs/evaluation/scaling/pysr_fastsrb.yaml` sweeps the iterations from 1 to 4,096.

**What to know when reading the results:**
- PySR searches in float32, its default precision, which srbf leaves as it is. Its loss is a mean of squared errors, so
  for targets smaller than about \(10^{-23}\) in size it reads 0, and for targets larger than about \(10^{19}\) it
  overflows. On such a problem PySR cannot tell a good formula from a bad one. Some physics problems in SI units have
  targets this small or this large.
- srbf scores what PySR's `predict` gives for each equation of the hall of fame ([The method's own prediction](results.md#the-methods-own-prediction)).
  It evaluates the formula as SymPy has read it, and these values can differ from those of the written formula for two
  reasons. SymPy rewrites some formulas while
  it reads them, `exp(log(u))` to `u` for example, so `predict` can have a value where the formula has none, or the
  other way round. And the worker hands `rootn` to PySR's export as a power: a power has no value for a negative number
  under an odd root, where the formula has one, and it has a value at an index that is no whole number, where the
  formula has none.

## Operon

```bash
scripts/envs/build_operon_env.sh envs/operon     # needs uv; Python 3.12, pyoperon 0.6.1
```

The build script installs the exact package list of `scripts/envs/operon-requirements.txt` and checks that the
environment holds those packages and no others (`scripts/envs/check_lock.py`).

Operon is a genetic-programming method with Levenberg–Marquardt constant fitting on every individual. It runs
through the [worker protocol](adapters.md) as `worker: operon`, in an environment of its own. The configuration is
the one Operon's first author published for running it as a benchmark baseline, without its hyperparameter search:
- NSGA-II on fit (R²) and length;
- one Levenberg–Marquardt step per individual;
- population 1,000, length at most 50 and depth at most 10;
- the final model picked from the Pareto front by minimum description length, with the noise level estimated by a
  random forest.

```yaml
model_adapter:
  type: subprocess
  worker: operon
  python: "{{ROOT}}/envs/operon/bin/python"
  config_provenance: author_blessed
  simplipy_engine: acj-4-llm_0.15
  options:
    max_evaluations: 1048576
```

| key | default | meaning |
|---|---|---|
| `options.max_evaluations` | `1000000` | evaluations of the model or its derivatives, the local search's included: the budget |
| `python`, `env`, `timeout`, `max_restarts`, `worker_log` | | as for every worker ([the config keys](adapters.md#the-config-keys)) |

Operon stops by itself after 24 hours (its `max_time`) and returns its best models so far. A search that ends before is the
search without the limit. The author's own configurations for SRBench set 24 hours (2021) and 300 s per search (2024).

**Operators.** Operon searches over the operators on its built-in list that belong to the
[covering families](#the-operators-a-method-searches-over):
- `+ - * / ^` and `abs exp log sin cos tan asin acos atan sinh cosh tanh`;
- `rootn` for square and cube roots.

Two of its nodes are shortcuts, the square and `log(x + 1)`. It has no node for other roots, `erf`, `erfc`, `harmonic` or
the Bessel functions. It expresses `neg` and `inv` through signed weights and division.

**What to know when reading the results:**
- Operon searches in single precision (float32), and its own prediction gives single precision numbers. These are scored
  ([The method's own prediction](results.md#the-methods-own-prediction)).
- A fit can end without an answer when one model on Operon's Pareto front has no finite value at some data point: pyoperon
  computes the front's errors with scikit-learn, which refuses such values. It counts as a failure of the method. In stored
  runs it was 391 of 253,080 fits (0.15 %), 291 of them on data where y or its variance is beyond the range of single
  precision.
- Operon computes its `log(x + 1)` exactly for small `x`. srbf reads the text as it stands, where `x + 1` is rounded
  first: the value is off by up to 1e-16, which matters only where `x` is smaller than about 1e-9.
- `fit_time` is the noise estimate and Operon's fit. pyoperon writes each member of its front at six digits inside
  its fit, which stays in `fit_time`; the worker writes the answer and the front with 40 decimals after the clock
  ([When the clock stops](fairness.md#when-the-clock-stops)). Constants of about 1e-31 and larger keep every digit of a
  float32 that way, smaller ones lose some.
- It always returns its model as `a * f(x) + b`, with a weight on every variable. On a law without such constants
  that shape rarely matches the ground truth symbol for symbol, so its numeric recovery is the comparable rate.
- The option `threads` sets how many threads a search runs on (default 1, the author's and pyoperon's own). The
  benchmark's configs set `threads: all`, so Operon gets the whole machine, as every method does. With more than one
  thread the evaluation budget is counted in parallel.

The worker returns the whole Pareto front as the problem's candidates ([Candidates](adapters.md#candidates)) and keeps
Operon's measures of each member in the `front` column. `configs/evaluation/scaling/operon_fastsrb.yaml`
sweeps the evaluations in steps of 8 from 2^10 to 2^28, the first budget past 100 s per problem on the reference machine
([The board's ladders](running.md#the-boards-ladders)). The author's
configuration also limits a search to 1,000 generations, as a backstop rather than a budget: their SRBench 2021
configuration sets it only high enough for the evaluation budget to end a search first, and at their 10^6 evaluations a
search runs about 200 generations. Past about 5 x 10^6 evaluations those 1,000 generations would end every search first, so the worker raises
the limit with the budget to one it cannot reach (`generation_limit`), and the evaluation count stays the only budget.
The result records the limit used and whether a search reached it.

## RILS-ROLS

```bash
PYTHON=python3.12 scripts/envs/build_rilsrols_env.sh envs/rilsrols     # needs a C++17 compiler; about a minute
```

RILS-ROLS (Kartelj and Djukanović, Journal of Big Data, 2023) is iterated local search over expression trees. From
the best expression so far it perturbs the tree, runs a local search from every perturbation, and fits the linear
coefficients of every candidate by ordinary least squares. It ranks candidates by a product of R², RMSE and size.
srbf runs release 1.6.7 (`kartelj/rils-rols`, MIT licence), the release its authors submitted to SRBench, as
`worker: rilsrols` in an environment of its own.

The build script creates a Python 3.12 environment from the pinned packages in
`scripts/envs/rilsrols-requirements.txt` (numpy 1.26.4 as in SRBench's environment for the method, the others at
their releases of the submission's date), downloads the source release from PyPI, checks its hash and compiles it.
RILS-ROLS compiles with `-march=native`, so build the environment on each machine that runs it.

The configuration is the one RILS-ROLS's first author committed for running it as a benchmark baseline (his
SRBench submission), without the hyperparameter grid that the benchmark's maintainers later searched around it:
- expressions of at most 50 nodes;
- the sample size chosen by the method, which on up to 10,000 points takes them all;
- the size penalty at its default, 0.001.

```yaml
model_adapter:
  type: subprocess
  worker: rilsrols
  python: "{{ROOT}}/envs/rilsrols/bin/python"
  config_provenance: author_blessed
  simplipy_engine: acj-4-llm_0.15
  options:
    max_fit_calls: 1048576
```

| key | default | meaning |
|---|---|---|
| `options.max_fit_calls` | `1000000` | fitness evaluations of whole expressions, the local search's included: the budget |
| `options.config` | none | settings that replace the configuration's; for side experiments only, which are then `harness_tuned` |
| `python`, `env`, `timeout`, `max_restarts`, `worker_log` | | as for every worker ([the config keys](adapters.md#the-config-keys)) |

RILS-ROLS stops by itself after 3,600 s, the hour of the author's paper: the fit returns its best expression so far, and
`hit_time_guard` marks it. It spends its budget only on expressions it has not evaluated before. When no change improves
its best expression any more, it soon knows all the expressions it can reach from there, and then searches until the hour
is over without spending any more. Most fits that reach the limit are of this kind, and a longer limit would not change
their answers.

After the search RILS-ROLS gives SymPy two seconds to simplify the model, and takes the unsimplified form when they pass. A
few models lead SymPy into one long computation that the two seconds cannot interrupt (testing a very large
number for being prime). Such a fit goes on after its search, for minutes to hours or until srbf's limit
([Time limits](adapters.md#the-config-keys)), and without an answer by then it counts as failed. The digits of the
constants can be the reason: srbf's build prints them all (below), where RILS-ROLS by itself prints six decimals, and
with six decimals SymPy can finish the same model within a minute.

**Operators.** RILS-ROLS's operators are fixed in its code and cannot be chosen: `+ - * /`, `sin cos exp log sqrt`
and the square. It has no `tan`, no inverse or hyperbolic functions, no `abs`
and no other powers or roots. Its starting constants are -1, 0, 0.5, 1, 2, π and 10. Least squares sets the coefficient
of each term and the free term. A constant inside a function or a denominator is a starting constant or a coefficient
from an earlier step; the search changes it by multiplying it with one of 18 fixed factors between -1 and 100, and
constants that meet are merged into one.

**One change to the source.** RILS-ROLS prints its model's constants with six decimals, so that 6.674e-11 reads as
0 and every constant loses most of its digits. The build script changes that in one place
(`scripts/envs/patch_rilsrols.py`): the constants of the final model are printed with every digit. RILS-ROLS writes
a constant within 1e-12 of an integer as that integer, and the change keeps that rule except where the integer is
0, where it would turn a division by a small constant into a division by zero. The search compares candidates by
their printed form too, so that printing stays as it is and only the model handed back at the end changes. On the
same data and seed, the changed and the unchanged build take the same steps and return the same model.

**What to know when reading the results:**
- The prediction is the method's own answer: its final model after sympy's simplification, with every constant at
  full precision and in srbf's variable names. RILS-ROLS gives the simplification two seconds and otherwise returns
  the model as it printed it; a fit whose `fit_time` exceeds the search's own `total_time` by two seconds took that
  path. When the simplified model holds a function the benchmark does not read, the worker writes the model as
  printed instead and sets `answer_form` to `unsimplified`. `model_string` keeps the model as RILS-ROLS printed it.
- RILS-ROLS drops every least-squares coefficient smaller than 1e-12 in magnitude, so on a law whose values are
  that small it returns a constant.
- srbf scores what RILS-ROLS's `predict` gives, which evaluates the model before the simplification
  ([The method's own prediction](results.md#the-methods-own-prediction)). The written answer can round
  differently, or have a value where the model has none, or the other way round.
- It evaluates without protected operators, as srbf does. The `string_deviation` column records the largest
  deviation of the written prediction from the method's own values on the support points, relative to the largest
  of those values.
- It does not stop early: a fit goes on until its budget or its hour is spent, also after it has fit the data exactly.
  The `fit_calls` column records what a fit spent, a few calls more than the budget when the budget ends it.
- Every fit runs in a process forked for it. RILS-ROLS has no parallelism, so a fit runs on one thread; the
  benchmark's configs set `threads: all` as for every method, and the worker caps no library's thread pool.

RILS-ROLS ends with one model, so its answer is the problem's only candidate ([Candidates](adapters.md#candidates)).

**Wide problems.** RILS-ROLS reads at most 200 input columns (`max_feat = 200`, `rils_rols_cpp.cpp:92`). Handed
more, it gives each column an R² of its own, with the column as the truth and the target, as it is, as its prediction. It
keeps the 200 with the highest and never looks at the others (`rils_rols_cpp.cpp:757-768`). Nothing is fitted for this
R², so a column proportional to the target can score low. That is the method's own rule, so srbf hands it every column;
the row records `n_inputs_used: 200` and `inputs_cut_by: method`, and leaves `inputs_used` empty, because RILS-ROLS does
not report which 200 it kept.

`configs/evaluation/scaling/rilsrols_fastsrb.yaml` sweeps the fitness evaluations in steps of 8 from 2^6, the first
power of two above the method's first step (scoring the perturbations of its starting model), the last step of 16 to
2^22, the first budget past 100 s per problem on the reference machine
([The board's ladders](running.md#the-boards-ladders)).

## TiSR

```bash
scripts/envs/build_tisr_env.sh envs/tisr     # needs uv, curl and git; downloads Julia and compiles TiSR
```

TiSR (thermodynamics-informed symbolic regression; Martinek, Frotscher, Richter and Herzog) is genetic programming
in Julia: NSGA-II on islands, the constants of new expressions fitted by Levenberg–Marquardt, and a hall of fame,
the Pareto front of fit error against complexity. It runs through the [worker protocol](adapters.md) as
`worker: tisr` and calls Julia through juliacall. TiSR is licensed under the Apache License 2.0.

The build script creates the environment: Python 3.12 with juliacall, Julia 1.12.7, and TiSR at commit `9e628e6` of
its main branch (January 2026), with every Julia package at the version of the lock file
(`scripts/envs/tisr/Manifest.toml`), resolved from TiSR's own compatibility bounds, all in a Julia depot of the
environment's own. The worker points juliacall at this Julia and depot and starts it with the number of threads the
option `threads` names: 1 by default, `all` in the benchmark's configs.

The configuration is TiSR's own defaults at that commit:
- 20 islands of 50 expressions, each breeding about 50 new expressions per generation;
- expressions of at most 30 nodes;
- residuals weighted by 1/|y|, so that the search fits the relative error;
- constants fitted on half of the islands, by up to 10 Levenberg–Marquardt iterations (Nelder–Mead for one fit in
  ten);
- an expression seen recently is rejected with probability 0.9;
- the hall of fame on the weighted squared error and a weighted node count.

On a system whose `libstdc++` is older than Julia 1.12 needs (`GLIBCXX_3.4.26`, missing on RHEL 8 and its
relatives), put Julia's own first for the worker: `env: {LD_LIBRARY_PATH: <prefix>/julia-1.12.7/lib/julia}` in the
config. Without it juliacall loads the system's and stops with "version `GLIBCXX_3.4.26' not found".

srbf sets the operators, the budget (a number of generations) and the threads. TiSR runs on one thread
unless it is told otherwise; given more, it breeds and fits the islands of a generation in parallel, as its
documentation describes, and the benchmark gives it the whole machine (`threads: all`). BLAS stays at one thread so
that the islands do not each start a BLAS pool on the same cores.

**Every run spends its whole budget.** TiSR ends a search at the first of four conditions: the number of
generations, a wall-clock limit (300 s by default), a user callback, or `q` typed on its input. The worker keeps only
the number of generations: it raises the wall-clock limit to 24 hours, leaves the
callback at TiSR's default, which never stops, and gives the search no input. A constant fit inside a generation ends
at TiSR's own iteration limits and convergence test, which end that fit, not the search.

```yaml
model_adapter:
  type: subprocess
  worker: tisr
  python: "{{ROOT}}/envs/tisr/bin/python"
  config_provenance: harness_tuned   # srbf picks the answer (selection), so the maintainers chose part of it
  simplipy_engine: acj-4-llm_0.15
  selection: {mode: mdl}       # TiSR picks no answer; without this every problem counts as failed
  options:
    generations: 64
    threads: all
```

| key | default | meaning |
|---|---|---|
| `options.generations` | `512` | TiSR's number of generations: the budget |
| `options.threads` | `1` | the threads Julia starts with, or `all`; with more than one, TiSR breeds and fits its islands in parallel |
| `options.time_guard` | `86400` | TiSR's wall-clock limit in seconds, 24 hours, where it returns what it has so far; the `hit_time_guard` column marks a run it stopped |
| `options.warmup` | `true` | compile TiSR in the worker's `setup` before the clock starts. Julia compiles the constant fit separately for each operator and number of constants. Setup covers every such pair and calls all seven Julia functions that help check printed formulas. A short search brings TiSR's rare steps forward. The worker then predicts with the first valid candidate, if any. Setup runs whether or not srbf's own warm-up problem follows (`runner.warmup`). Setup takes about one and a half to two minutes of CPU time |
| `options.config`, `options.config_by_problem` | none | TiSR settings that replace its defaults, for every problem or per problem; for side experiments only, which are then `harness_tuned`; they cannot set a stop |
| `python`, `env`, `timeout`, `max_restarts`, `worker_log` | | as for every worker ([the config keys](adapters.md#the-config-keys)) |

**Operators.** TiSR takes any Julia function as an operator, so it searches over every operator of the
[covering families](#the-operators-a-method-searches-over):
- with two arguments `+ - * / ^ rootn besselj bessely besseli besselk`;
- with one argument `neg inv abs exp log sin cos tan asin acos atan sinh cosh tanh erf erfc harmonic`.

Its evaluator refuses a logarithm of a number that is not positive, a division by zero and a power of a
negative base before computing them, and drops the expression; any other function that fails stops the whole search.
The worker therefore gives TiSR `asin acos harmonic` and the Bessel functions as functions that return NaN outside
their domain, as srbf evaluates them, so that TiSR drops such an expression as well. `rootn` needs an integer index,
which a fitted constant rarely is; TiSR writes roots as powers.

TiSR fits constants with the operators' derivatives. The derivative of a Bessel function in its order has no simple
closed form, and the library TiSR differentiates with returns NaN for it, which would end the fit of every constant in
the expression. The worker computes it as a difference of two values at nearby orders, so an order is fitted like any
other constant. A fitted order is rarely a whole number, and `besselj` and `besseli` of any other order are NaN at
negative arguments.

**No single answer of its own.** A TiSR search returns its hall of fame, and TiSR defines no rule that picks one
expression from it: its README and example sort the hall of fame for the user to inspect, and its export functions
order their tables by the fit error. The worker therefore returns the whole hall of fame as the problem's candidates,
and srbf picks one only when the config sets `selection` ([Picking among candidates](adapters.md#the-config-keys)):
`{mode: mdl}`, the shortest two-part code, is srbf's rule and not TiSR's. The fit error in it is that of TiSR's own values
(`eval_equation`), by which every member is scored too; a member that TiSR calls not valid has no values and is not picked.
Without `selection` every problem is recorded as failed. Either way the row carries the whole hall of fame in the
`hall_of_fame` column, each member written in the benchmark's syntax with every constant at full precision, with TiSR's measures of it and
with its `string_deviation`, and srbf judges and stores every member as one of the problem's candidates
([Candidates](adapters.md#candidates)). `string_deviation` is the largest difference between the string's values and
TiSR's own, divided by the largest size of TiSR's values, or by 1 where that is smaller. Where both are far below 1 it
is small even if they disagree.

**What to know when reading the results:**
- The weights 1/|y| make the search fit relative errors. TiSR replaces the infinite weight of a zero target by
  1e100, and such a point dominates the fit.
- TiSR's runs do not repeat, with a seed or without: two fits of the same data from the same seed can return
  different halls of fame. TiSR picks parents by their rank and crowding, and an expression that has not been through a
  selection yet, as all of an island's first expressions, carries values that TiSR never set. srbf runs TiSR as it
  is.
- TiSR indexes the input columns with an 8-bit integer (`node_n_eval_n_utilities.jl:8,13`): on a problem with 128
  columns or more, its first draw of column 128 fails the fit (`genetic_ops.jl:18`). TiSR has no rule of its own for
  wide data, so the worker hands it the first 127 columns and the row records the cut (`inputs_used`,
  `inputs_cut_by: srbf`). The answer is judged against the whole problem.

`configs/evaluation/scaling/tisr_fastsrb.yaml` sweeps the generations in steps of 8 from 1 to 4096, the first budget
past 100 s per problem on the reference machine ([The board's ladders](running.md#the-boards-ladders)). `configs/evaluation/panels/tisr_fastsrb2025_fastsrb.yaml` runs the protocol of the
FastSRB paper, whose complexity cap per problem is taken from the ground truth, as a check against that paper's
numbers.

## NeSymReS

In an environment of its own, built from its lock:

```bash
scripts/envs/build_runner_env.sh "$SRBF_ROOT/envs/nesymres" nesymres
```

The build installs `scripts/envs/nesymres-requirements.txt` (every package at its exact version, nothing resolved), srbf
as a link to the checkout (`scripts/envs/install_srbf.sh`), and NeSymReS's code from its repository at commit `92d7c46`
(2021-08-08), cloned into `$SRBF_ROOT/envs/nesymres/src/nesymres`. `patch_nesymres.py` patches the clone before it is
installed: a dataclass default, and the version pins of its `setup.py`, which name `hydra-core==1.0.0`.
`patch_typing_io.py` then lets the installed Hydra, OmegaConf and ANTLR packages import on current Python; run it again
after reinstalling any of them. The model itself is untouched. The build checks the environment against the lock
(`scripts/envs/check_lock.py`) and imports NeSymReS, and stops at any step that fails. Then put the checkpoint into
`$SRBF_ROOT/models/nesymres/`: the weights, `100M.ckpt`, from the authors' [Hugging Face
repository](https://huggingface.co/TommasoBendinelli/NeuralSymbolicRegressionThatScales), which the upstream README
links to (the README at the pinned commit names an older download link, which does not work), and `config.yaml` and
`eq_setting.json` from the clone:

```bash
mkdir -p "$SRBF_ROOT/models/nesymres"
curl -L -o "$SRBF_ROOT/models/nesymres/100M.ckpt" \
  https://huggingface.co/TommasoBendinelli/NeuralSymbolicRegressionThatScales/resolve/1ebb2e3cd64519739f11c2506b5dfaa779d1ee37/100M.ckpt
cp "$SRBF_ROOT/envs/nesymres/src/nesymres/jupyter/100M/config.yaml" \
   "$SRBF_ROOT/envs/nesymres/src/nesymres/jupyter/100M/eq_setting.json" "$SRBF_ROOT/models/nesymres/"
```

Loading the weights unpickles them, so the adapter checks all three files against their pin, `nesymres/100M`, before
it loads them ([Pinned checkpoints](#pinned-checkpoints)); the weights' SHA-256 is
`62aedc41fdb67ecbe3679f5ef030e7ef2bf0f4471c461b68d8814358968b324f` (317,003,151 bytes), the file the authors'
repository serves at the revision in the command above. A copy of `eq_setting.json`
saved again with other formatting holds the same settings and is refused all the same: take the clone's file.

```yaml
model_adapter:
  type: nesymres
  config_provenance: upstream_default
  simplipy_engine: acj-4-llm_0.15
  eq_setting_path: "{{ROOT}}/models/nesymres/eq_setting.json"
  config_path: "{{ROOT}}/models/nesymres/config.yaml"
  weights_path: "{{ROOT}}/models/nesymres/100M.ckpt"
  beam_width: 32
  device: cuda
```

NeSymReS fits the constants of every hypothesis of its beam and returns them all (`all_bfgs_preds`); its
answer is the one with the smallest mean squared error on the fitting points. srbf judges and stores
every one of them as a [candidate](adapters.md#candidates), at most `beam_width` per problem, in the
order of the beam; a hypothesis that is no complete expression NeSymReS drops itself. The error of each
fit is stored beside its candidate as `bfgs_loss`. NeSymReS fits its constants on SymPy expressions and
returns its beam as strings from within its own fit, so writing them is part of `fit_time`
([When the clock stops](fairness.md#when-the-clock-stops)).

The three paths and the engine are required. `beam_width` is the budget and `n_restarts` the
restarts of its constant fit; both default to the values in the checkpoint's own config. `device`
defaults to `cpu`. The model takes a fixed number of input variables. A problem with fewer is
padded with zero columns. NeSymReS has no rule of its own for more columns and fails on them, so srbf
hands it the first ones, with a warning, and records the cut in the row (`inputs_used`,
`inputs_cut_by: srbf`). The prediction is still judged against the full problem.

NeSymReS can write [a variable the problem does not have](adapters.md#variables-the-problem-does-not-have), one of the zero
columns. NeSymReS has no call that predicts with a formula. srbf calculates its values with the lines of its constant fit
([The method's own prediction](results.md#the-methods-own-prediction)), which set a column of nothing but zeros to 1, so such
a variable counts as 1.

Many NeSymReS rows are method errors (`error_class: method`). Both causes are in the authors' constant fit, and srbf
runs NeSymReS as its authors released it, so these problems count as the method's failures.

The first cause is large inputs. The checkpoint's config sets `bfgs.idx_remove: true`, and with it the BFGS step
(`nesymres/architectures/bfgs.py`) drops every point with an input of 200 or more from the inputs, but not from the
targets. On a problem with such a point the two arrays differ in length and the fit fails: on the draws of Release
2026-12, 1,557 of the 13,196 formula problems (11.8 %) and 183 of the 1,065 data problems (17.2 %).

The second cause is a logarithm without a constant (`name 'ln' is not defined`). NeSymReS writes the logarithm as `ln`
and compiles a hypothesis without constants for NumPy as it is written, and NumPy has no `ln`. One such hypothesis in
the beam fails the whole problem, its other hypotheses included, so a wider beam fails more problems this way: 22, 48
and 92 of 6,660 rows at beam widths 1, 8 and 64 in runs on earlier draws. On the draws of Release 2026-12 the number was
not measured.

## E2E

The end-to-end transformer of Kamienny et al. (`facebookresearch/symbolicregression`), in an
environment of its own, built from its lock:

```bash
scripts/envs/build_runner_env.sh "$SRBF_ROOT/envs/e2e" e2e
```

The build installs `scripts/envs/e2e-requirements.txt` (every package at its exact version, nothing resolved), srbf as a
link to the checkout (`scripts/envs/install_srbf.sh`), E2E's code from its repository at commit `c4144c9` (2022-11-13),
cloned into `$SRBF_ROOT/envs/e2e/src/symbolicregression`, and the authors' `sympytorch` fork, which loading the weights
imports, at commit `cb4cd0f`. `patch_symbolicregression.py` lets the code run on current NumPy and PyTorch; the model
itself is untouched. The build checks the environment against the lock and imports E2E, and stops at any step that
fails. Then download the weights (`model1.pt`) into `$SRBF_ROOT/models/e2e/`, as the upstream repository describes.

The weights are E2E's pickled model, and loading them runs code from the file, so the adapter loads `model1.pt`
only as srbf pins it (`e2e/model1`: SHA-256 `169569a0648ae1a4f1ac2bbb376fa5ebb70ebce4bfcf23d6666323596990ff91`,
374,775,977 bytes) and refuses any other file. A config may name another checkpoint as `model`
([Pinned checkpoints](#pinned-checkpoints)).

```yaml
model_adapter:
  type: e2e
  config_provenance: upstream_default
  simplipy_engine: acj-4-llm_0.15
  model_path: "{{ROOT}}/models/e2e/model1.pt"
  candidates_per_bag: 1
  device: cuda
```

| key | default | meaning |
|---|---|---|
| `model_path` | required | the weights |
| `model` | `e2e/model1`, the published `model1.pt` | the checkpoint's pin, checked before the weights load |
| `candidates_per_bag` | `1` | formulas sampled per bag of points: the budget. E2E decodes one more per bag, the greedy one |
| `max_generated_output_len` | `200` | the longest formula E2E writes, in tokens. Times `candidates_per_bag` it may be at most 100,000, the tokens E2E decodes at once: above 500 candidates it has to be smaller, 195 for 512. srbf refuses a config above that |
| `max_input_points` | `200` | points per bag |
| `max_number_bags` | `10` | bags per problem; the scaling config sets 100, and 512 points fill three |
| `n_trees_to_refine` | `10` | candidates whose constants are refined |
| `rescale` | `true` | standardize the inputs, as the model expects |
| `max_generated_output_len` | `200`, E2E's own | the longest formula E2E may write, in tokens. E2E takes at most 100,000 for this number times `candidates_per_bag`; the scaling config sets 195 at 512 candidates |
| `device` | `cpu` | |

**Where the settings come from.** E2E's authors use more than one set. Bags of 200 points and ten refined candidates are
those of their evaluation script (`evaluate.py`). It reads up to ten bags and samples at temperature 0.1; srbf leaves the
temperature at 1.0, the value stored in the published model. The class `SymbolicTransformerRegressor` by itself has
other defaults, bags of 10,000 points and one refined candidate, and the authors' example notebook refines 100.

**Wide problems.** The model reads at most ten columns. On a wider problem E2E selects the ten most correlated with the
target itself, and the row names them (`inputs_used`). Its trees number these columns by that order, `x_0` to `x_9`;
srbf writes each back as the problem's own column, for the answer and every candidate. It does so from the trees E2E
predicts with (`predicted_tree`) and E2E's selection (`top_k_features`). E2E's own renamed trees
(`relabed_predicted_tree`), which its example notebook prints, can give two columns one name.

**Candidates.** E2E keeps the formulas it decoded and returns them to a user who asks for them
(`retrieve_tree(all_trees=True, with_infos=True)`), ordered by their R² on the fitting points; its answer is the
first. srbf judges and stores this list as it is ([Candidates](adapters.md#candidates)). Of formulas that differ only
in their constants, E2E keeps the best one. It refines the constants of the `n_trees_to_refine` best formulas and keeps
each of them twice, as decoded and refined; all others have the constants the transformer wrote. `refinement_type`,
stored beside each candidate, says which it is: `NoRef` (as decoded) or `BFGS` (refined). srbf refines none itself. At
512 points E2E reads three bags, so it decodes 6, 27, 195 and 1,539 formulas at budgets 1, 8, 64 and 512, and a
problem has at most 12, 37, 205 and 1,549 candidates. Decoding, refining and ranking them is part of `fit_time`;
writing them as text is not ([When the clock stops](fairness.md#when-the-clock-stops)).

**What is scored.** The values of E2E's own `predict`, which evaluates the tree of its answer with numexpr. `predict` takes no
other tree, so the other candidates get the function that `predict` makes of a tree (`tree_to_numexpr_fn`)
([The method's own prediction](results.md#the-methods-own-prediction)). A variable beyond the problem's columns counts
as 0 there.

**GPU memory.** At 512 candidates per bag E2E used at most 11 GiB of the card (measured on two one-column problems with
512 points). With PyTorch's default allocator 31 GiB were reserved for it, more than many cards have, because the blocks
of every sequence length are kept. The adapter therefore turns on PyTorch's `expandable_segments`, with which 12 GiB were
reserved; no computation changes. On four problems with ten or more columns 14.5 GiB were reserved with it, and at most
13.3 used. If you set `PYTORCH_CUDA_ALLOC_CONF` (or `PYTORCH_ALLOC_CONF`) yourself, your setting takes
precedence and the adapter changes nothing.

## DSO

```bash
scripts/envs/build_dso_env.sh envs/dso        # needs conda or mamba, git and a C compiler
```

DSO (deep symbolic optimization) runs through the [worker protocol](adapters.md) as `worker: dso`, in an
environment of its own: its release v3.0.0 needs Python 3.6 or 3.7 and TensorFlow 1.14. The script creates that
environment with conda from pinned package lists (`scripts/envs/dso-conda-linux-64.txt`,
`scripts/envs/dso-requirements.txt`) and installs DSO from its release commit in editable mode, which DSO requires.
One worker runs two methods, chosen by `options.arm`:

- **DSR** (`arm: dsr`): deep symbolic regression, an RNN trained with a risk-seeking policy gradient (Petersen et
  al., ICLR 2021), in the regression configuration DSO ships: batch 1,000, learning rate 0.0005, entropy weight 0.03
  with a decay of 0.7 along the expression, the soft length and uniform arity priors, at most 64 tokens. The constant
  token is added, as DSO's authors advise for data with constants.
- **uDSR\*** (`arm: udsr`): unified deep symbolic regression (Landajuela et al., NeurIPS 2022) as far as it was
  released.[^udsr] It adds GP-meld, a genetic-programming inner loop seeded with each batch of the RNN (Mundhenk
  et al., NeurIPS 2021), and a polynomial token whose coefficients are fitted by least squares. The configuration is
  the uDSR paper's Table 3: priority queue training with learning rate 0.0025, batch and GP population 500, 25 GP
  generations per iteration, entropy decay 0.7, the polynomial token of degree 3 limited to 10 terms (see below), and the
  constant token and the literal 1. One value differs: the entropy weight is 0.03. Table 3 prints 0.3, but the paper it
  cites for this setting and both regression configs of DSO v3.0.0 have 0.03.

[^udsr]: Public release: DSR, GP-meld and the polynomial token. The paper's AI Feynman step, its pre-training, its
    constraint that an expression uses every input variable and its ban on parts made only of the literal 1 were never
    released.

```yaml
model_adapter:
  type: subprocess
  worker: dso
  python: "{{ROOT}}/envs/dso/bin/python"
  config_provenance: author_blessed        # upstream_default for arm: dsr
  simplipy_engine: acj-4-llm_0.15
  options:
    arm: udsr
    n_samples: 13000
    blas_threads: 1
```

| key | default | meaning |
|---|---|---|
| `options.arm` | required | `dsr` or `udsr` |
| `options.n_samples` | `2000000` | expressions the RNN samples and GP-meld breeds, repeats included: the budget |
| `options.blas_threads` | `null` | BLAS and OpenMP threads in the worker and every fit; `null` leaves both as the environment set them. uDSR\*'s config sets `1` (see below) |
| `options.max_seconds` | `86400` | a wall-clock limit of 24 hours, checked after every iteration; when it passes, the best expression so far is returned and `guard_hit` is set |
| `options.warmup` | `true` | run a small throwaway fit in the worker's `setup`, before the clock, so that compiling DSO's numba functions is not part of the first problem's time. Skipped when srbf's warm-up problem follows (`runner.warmup: true`), a fit of the run's own configuration that compiles and caches the same functions |
| `python`, `env`, `timeout`, `max_restarts`, `worker_log` | | as for every worker ([the config keys](adapters.md#the-config-keys)) |

**Budget.** DSO checks `n_samples` after each iteration: an iteration is 1,000 expressions for DSR and 500 + 25 ×
500 = 13,000 for uDSR\*, so the ladders count whole iterations and step them by 8: DSR's `n_samples` is 1,000 × 8^k,
uDSR\*'s 13,000 × 8^k. A budget between two multiples of an iteration would run to the next one. A search stops
early once an expression fits the data to a normalized mean squared error below 1e-12, which happens only on
noiseless data.

**Operators.** DSO searches over the operators on its built-in list that belong to the
[covering families](#the-operators-a-method-searches-over):

- `+ - * /` and `neg abs inv sin cos tan tanh exp log`;
- `^` as squares, cubes and fourth powers, and `rootn` as the square root.

It has no `asin acos atan sinh cosh`, no `erf erfc`, no Bessel functions and no general power or root. The `harmonic` on
its list is left out because it does not compute the operator: it is an approximation for large arguments wherever the
data are not whole numbers.

**Patches.** The worker applies three patches to DSO v3.0.0, each the smallest change that restores the released
method; its docstring gives the details.

- GP-meld evaluates the expressions it breeds. The release scores every bred expression as the RNN sample it came
  from, which makes GP-meld inert; the patch restores what the GP-meld paper's own release evaluates.
- The polynomial token is fitted under `neg` and `n4` too. DSO fits it by inverting the operators above it and had
  no inverse for these two, which stopped the search.
- A GP-meld copy of an expression shares the primitive set instead of copying it. The search is unchanged
  expression for expression; the copies took most of an iteration's time.

**What to know when reading the results:**

- The prediction is the expression with the highest reward on the data, the inverse of the normalized root mean
  squared error; DSO adds no complexity penalty, so predictions can be long.
- srbf scores the values DSO's own program gives (`program.execute`, which `predict`
  calls; [The method's own prediction](results.md#the-methods-own-prediction)). They are in double precision, except that DSO
  computes a part of a formula made of the literal 1 alone, such as `exp(exp(1))`, in single precision. DSO fits the other
  constants of the formula to that value, so the values of the written formula can differ from DSO's own: `exp(exp(1))` is
  off by 1.5e-7 of its size.
- An expression that raises a floating-point error on any data point, underflow included, gets the lowest reward.
- The polynomial token needs a data point per monomial: `C(d + 3, 3)` for `d` variables. With fewer points it is
  the constant 1, which the result records as `linear_underdetermined`; at 512 points this happens from 13
  variables on. It is the constant 1 in the whole run, too, where DSO's own check refuses the inputs: a column of two
  values, two equal columns, or columns whose sizes differ by many orders of magnitude. `linear_refused` holds the reason
  in either case, and nothing where the token is fitted. Inside a single formula DSO can still fall back to 1 for the
  values the token would have to take there; the row does not count these.
- DSO limits the polynomial token to ten terms by solving the least squares again with the other coefficients at 0.
  Rounding leaves small rests of those, and DSO drops only coefficients below 1e-6 in size, whatever the scale of the
  data. So where the target's values are large, an answer can hold more than ten terms, and the additional ones count in
  its price. Where a law has coefficients below 1e-6, this token cannot carry them; the constant token can.
- The prior that keeps the polynomial token out of `sin cos tan abs` and the even powers binds the RNN only:
  GP-meld's check of it looks at one of these operators, as in the authors' own code, so GP-meld breeds such
  expressions.
- The option `threads` sets DSO's reward pool (`n_cores_batch`, the processes that compute the rewards of each
  batch's new expressions, their constant fits included). The default 1 is DSO's own, no pool. DSR's benchmark
  config sets `threads: all`, so DSR gets the whole machine, as every method does. uDSR\* keeps DSO's default, no pool,
  with the whole machine available to it. DSO pins its TensorFlow session to one thread itself. GP-meld's own
  evaluation pool (`parallel_eval`) stays off: it sends every new expression through the pool and back, and made
  uDSR\* slower in every run we timed.
- The option `blas_threads` sets the threads of BLAS and OpenMP (numpy's and scipy's OpenBLAS, and through
  `OMP_NUM_THREADS` every OpenMP library DSO loads). uDSR\* fits the polynomial token's coefficients by least squares,
  and BLAS splits its sums by thread, so the thread count changes uDSR\*'s answers; DSR's do not change. uDSR\*'s
  config sets 1, and fits faster for it on the reference machine. With one thread, uDSR\* gives the same answers
  on machines with the same processor: two cluster nodes with the same processor gave identical answers on all 120
  problems of a check. On another processor OpenBLAS can choose other kernels, which may round differently, so a
  run records its processor (`cpu_model` in the run's `system`) and every row the kernels OpenBLAS chose
  (`blas_architecture` in `extra`). Without the option, BLAS and OpenMP take their thread count from
  `OMP_NUM_THREADS` when they load, or one thread per CPU. Every row records the setting and the threads each
  OpenBLAS had when the fit started (`blas_threads`, `blas_threads_in_use` in `extra`).
- Every fit runs in a child process of its own, and its answer comes back through a pipe. DSO builds its reward pool
  with `fork` inside every fit, and a process that has already run a fit carries TensorFlow's and numba's thread
  pools, so forking from it can deadlock: DSR hung this way on the reference machine. The worker never runs a fit
  itself, so each fit's pool is forked from a process that has started no threads. numba's compiled functions are
  cached on disk by the warm-up and loaded by every later fit, so no fit pays for compilation. A fit child dies with
  the worker, and one that dies or runs past `max_seconds` plus 15 minutes fails its problem. Each fit child leads a
  process group of its own, and a fit past its time is killed as a group: its reward pool and anything else it
  started go with it, including a process forked during the kill. The answers are the same
  as in-process fits (80 of 80 in the stress test when this was built, 2026-09-30), and `fit_time` does not include the fork.
- The worker calls DSO's iteration itself (`trainer.run_one_step`) until DSO says that the run is done, and then DSO's last
  step (`finish`), as DSO's `train` does. This step builds the result that `train` returns, and SymPy reads the answer for
  it. SymPy multiplies powers of sums out while it reads, which can take hours and many gigabytes for a short expression.
  The step is part of `fit_time` (`last_step_s` in each row) and gets one hour. A fit whose last step takes longer fails,
  with the reason. A search that `max_seconds` ended has no last step. The answer srbf records is the token sequence,
  written out at full precision, whatever SymPy makes of it. The worker leaves out the checkpoint that DSO's
  `train_one_step` saves every 23 hours in its log directory, which a worker has none of.
- DSO prints every new best expression of a run (`training.verbose`, on in its default configuration), for which SymPy
  reads it too. The worker switches that off.

The worker returns DSO's two curated sets as the problem's candidates ([Candidates](adapters.md#candidates)), chosen
within `fit_time` and written out as text after it, with the answer: its hall of fame, the 100 expressions of highest reward over the run, best first, selected as DSO's
logger selects them, then the members of its Pareto front of complexity against reward that the hall of fame lacks, by
complexity. Each expression is a candidate once, and the `candidate_sets` column says which set each came from (`hof`,
`front` or `both`). Of several expressions with the same complexity and the same reward DSO's front holds the first one
the run found. The others are kept in the `front_ties` column and are not scored; one of them is a candidate only where
the hall of fame holds it. The worker keeps the hall of fame, the front and the ties with DSO's rewards in the
`hall_of_fame`, `front` and `front_ties` columns, and the expressions and iterations used in `nevals` and `iterations`.
`configs/evaluation/scaling/dso_dsr_fastsrb.yaml` sweeps DSR's budget in steps of 8 iterations, 1,000, 8,000 and
64,000 expressions, the last the first budget past 100 s per problem on the reference machine
([The board's ladders](running.md#the-boards-ladders)).
`configs/evaluation/scaling/dso_udsr_fastsrb.yaml` sweeps uDSR\*'s the same way, 13,000, 104,000 and 832,000
expressions: an iteration of uDSR\* takes far longer than one of DSR, because GP-meld fits the constants of
thousands of new expressions in it.

## GP-GOMEA

```bash
scripts/envs/build_gpgomea_env.sh envs/gpgomea     # needs conda or mamba; a few minutes
```

GP-GOMEA (Virgolin, Alderliesten, Witteveen and Bosman) is genetic programming with gene-pool optimal
mixing: every tree fills a fixed template, and each generation the method learns which template
positions belong together and recombines them as blocks, keeping a change only when the tree does
not get worse. srbf runs the original code (`marcovirgolin/GP-GOMEA`) at commit `6a92cb6`, the
commit SRBench 2021 ran, through its Python bindings, as `worker: gpgomea` in an environment of its
own.

The build script creates a conda environment with the toolchain of that time (Python 3.8, Boost
1.74, Armadillo 9.9, gcc 11.2, scikit-learn 0.24), clones the commit and compiles it. The C++
source is compiled unchanged. The build system gets four adjustments, each explained in the
script:
- the Boost.Python and Boost.NumPy libraries are named for Python 3.8, as SRBench 2021's install
  script does;
- the environment's include and library directories are added to the compile and link lines, as
  SRBench 2021's install script does;
- the library directory is written into the module's run path, so the module loads without an
  activated environment;
- the compiler's sysroot is pinned to glibc 2.17, because the linker of gcc 11.2 cannot read the
  newer one that conda resolves by default.

The configuration is the one GP-GOMEA's first author committed for running it as a benchmark
baseline (SRBench 2021). The same file holds a grid of six hyperparameter settings, also by the first author, from which
SRBench's maintainers picked one for their ground-truth experiments. srbf does not search it:
- GP-GOMEA with the linkage-tree FOS, linear scaling and ephemeral random constants;
- the interleaved multistart scheme off, population 500, initial tree height 4, elitism 1;
- one thread, which the option `threads` raises: the benchmark's configs set `threads: all`, so GP-GOMEA gets the
  whole machine, as every method does.

The interleaved multistart scheme is the authors' way to run GP-GOMEA without choosing a population
size. It is off because the first author turned it off in that benchmark configuration.

```yaml
model_adapter:
  type: subprocess
  worker: gpgomea
  python: "{{ROOT}}/envs/gpgomea/bin/python"
  config_provenance: author_blessed
  simplipy_engine: acj-4-llm_0.15
  options:
    max_evaluations: 1048576
```

| key | default | meaning |
|---|---|---|
| `options.max_evaluations` | `500000` | fitness evaluations of whole trees, the initial population's included: the budget |
| `options.config` | none | settings that replace the configuration's; for side experiments only, which are then `harness_tuned` |
| `python`, `env`, `timeout`, `max_restarts`, `worker_log` | | as for every worker ([the config keys](adapters.md#the-config-keys)) |

GP-GOMEA stops by itself after 7,200 s, the limit of SRBench 2021's general configuration (its configuration for the
problems with known formulas has 28,800 s, the first author's sets none), and returns its best expression so far;
`hit_time_guard` marks the fit. On the reference machine no budget of the ladder reaches it. On a slower machine the
largest budget can.

**Operators.** GP-GOMEA has `+ - *`, `exp sin cos` and the square `(u)^2` directly. It has
division, logarithm and square root only in protected form, and each is written as the function it
computes, so that srbf evaluates what GP-GOMEA evaluated:

| GP-GOMEA | computes | written as |
|---|---|---|
| `p/(u, v)` | `sign(v) * u / (abs(v) + 1e-6)`, with `sign(0) = 1` | `u/(v + 1e-06)` when `v >= 0` at every support point, `u/(v - 1e-06)` when `v < 0` at every support point, otherwise `u/(v*(1 + 1e-06/abs(v)))` |
| `plog(u)` | `log(abs(u))`, and 0 where that is not finite | `log(abs(u))`, or `0` when `u` is 0 at every support point |
| `sqrt(u)` | `sqrt(abs(u))` | `sqrt(abs(u))` |
| `(u)^2` | `u**2` | `(u)**2` |

On every support point each spelling is GP-GOMEA's function. At a new point the spellings of the division and the
logarithm need not be, for example where a divisor that was positive on the support points is negative. srbf scores what
GP-GOMEA's `predict` gives, with the protected operators themselves
([The method's own prediction](results.md#the-methods-own-prediction)). GP-GOMEA has no node for other powers and roots,
`abs`, `tan`, or the inverse and hyperbolic functions. It expresses `neg` and
`inv` through `-` and `p/`.

**What to know when reading the results:**
- GP-GOMEA returns its model as `a + b * f(x)`, with the intercept and slope fitted by least
  squares. It prints them with six decimals. The worker computes them again in double precision
  with GP-GOMEA's own least-squares step, which restores the values the method computed.
- Its random constants are multiples of 0.001 drawn from ±5 times the largest absolute input, and
  it does not optimize them.
- The intercept, the slope and the guards of the protected operators are constants of the
  prediction, so on a law without such constants the prediction rarely matches the ground truth
  symbol for symbol. Its numeric recovery is the comparable rate.
- The budget is checked between generations, so a run overshoots it by up to one generation (about
  10,000 evaluations at the start of a run). The `evaluations` column records what a fit spent.
- Every fit runs in a process forked for it, and GP-GOMEA seeds itself from the clock. With more than one thread
  (`threads`, GP-GOMEA's `parallel`) the evaluation count races.
- GP-GOMEA evaluates a formula only when a change reaches a part of the tree that the formula uses. Once
  every member of the population expresses the same formula, nothing it changes is evaluated: generations go
  on, the evaluation count stands still, and the answer does not change. The run moves on only when the unused
  parts have become identical too, which makes GP-GOMEA start a new population. A budget that a run reaches
  before its population settles costs a fraction of a second; one above that point waits out at least one such
  stall, ten seconds or more on the reference machine. Between 2^16 and 2^18 evaluations more and more runs stall, and the time per
  problem grows about tenfold per doubling of the budget.

GP-GOMEA ends with one model, so its answer is the problem's only candidate ([Candidates](adapters.md#candidates)).
The worker also stores GP-GOMEA's own printed model in the `model_string` column.
`configs/evaluation/scaling/gpgomea_fastsrb.yaml` sweeps the evaluations from 2^14,
the first power of two above the cost of one generation, in a step of 8 to 2^17 and one of 16 to 2^21, the first
budget past 100 s per problem on the reference machine ([The board's ladders](running.md#the-boards-ladders)). The
ladder has no rung between 2^17 and 2^21, where the stalls set in; the time axis interpolates there.
`configs/evaluation/panels/gpgomea_srbench2021_feynman.yaml` runs the configuration that SRBench 2021
published its GP-GOMEA results with, on the Feynman catalogs.

## QLattice

```bash
scripts/envs/build_qlattice_env.sh envs/qlattice     # Python 3.12, feyn 3.5.0 and pinned dependencies
```

QLattice samples models from a probability distribution over expression graphs, fits every sampled model's
parameters by gradient descent and moves the distribution towards the best models, epoch after epoch. It is
distributed as the Python package `feyn` (Abzu), whose core is closed source; it runs locally, without a licence key
or network access. **Licence:** feyn is licensed CC BY-NC-ND 4.0, for research and other non-commercial use. The
script installs it from PyPI; srbf redistributes none of it.

QLattice runs through the [worker protocol](adapters.md) as `worker: qlattice`, in an environment of its own. The
configuration is the one QLattice's authors submitted to SRBench:
- their own epoch loop: sample new models, fit the whole pool, prune it, update the distribution;
- 200 epochs, at most 10 edges per model;
- models ranked by feyn's `wide_parsimony` criterion, fitted to the squared error, every input numerical;
- the prediction is the first model the loop returns, its best by that ranking.

```yaml
model_adapter:
  type: subprocess
  worker: qlattice
  python: "{{ROOT}}/envs/qlattice/bin/python"
  config_provenance: author_blessed
  simplipy_engine: acj-4-llm_0.15
  options:
    n_epochs: 16
```

| key | default | meaning |
|---|---|---|
| `options.n_epochs` | `200` | epochs of the loop: the budget |
| `options.max_time` | `3600` | the wall-clock stop of the authors' loop, in seconds; the authors' submission to SRBench sets 3,595 s for up to 1,000 rows and 35,995 s for more; when it passes, the best models so far are returned and `hit_time_guard` is set |
| `python`, `env`, `timeout`, `max_restarts`, `worker_log` | | as for every worker ([the config keys](adapters.md#the-config-keys)) |

**Budget.** An epoch samples about a thousand new models and refits the whole pool, each model on 20,000 rows
resampled from the data, so its cost hardly depends on the number of data points.

**Operators.** QLattice searches over the functions on its built-in list that belong to the
[covering families](#the-operators-a-method-searches-over):
- `+ *` and `exp log tanh`;
- `^` as the square, `rootn` as the square root and `inv` as `1/u`;
- the affine node `w*u + b`, through which it places constants inside a model.

It has no `sin`, `cos` or other trigonometric function, no `abs`, and no general power or root; subtraction and
negation it expresses through signed weights. Its `gaussian` function, `exp(-2u²)`, is a compound of the
operators above and is left out.

**Patches.** The method is unchanged. The authors' loop gets one crash fix: it passes `stypes=None` to feyn's data
validation, which the version the authors submitted with (3.0.1) accepted and 3.5.0 rejects; the worker passes an
empty mapping there, which states the same thing, every input numerical.

**What to know when reading the results:**
- Every input enters through an affine map and the output leaves through one, so a prediction reads
  `A*f(a1*x1 + c1, ...) + B`. Like Operon's, that shape rarely matches a law symbol for symbol, so its numeric
  recovery is the comparable rate.
- A model has at most 10 edges.
- QLattice's `exp`, `log`, square root, square and `1/u` are protected: the model clips their argument. Where a
  clip is active at a support or validation point, the prediction writes it out with `abs`, so that the expression
  computes the model's own prediction; the `protections` column names these functions. srbf scores what the model's `predict`
  gives ([The method's own prediction](results.md#the-methods-own-prediction)).
- The option `threads` sets the threads feyn fits its models on (the authors' "auto" is the cores minus one). The
  benchmark's configs set `threads: all`, so QLattice gets the whole machine, as every method does.
- Every input column is offered on every problem. The authors' loop, which the worker runs, ranks the columns by
  their mutual information with the target and sets each column's prior weight to 1 minus a hundredth of its rank:
  1.0, 0.99, 0.98 and so on, never below 0.1, which the 91st column and every later one get (feyn's
  `feyn.tools.estimate_priors`, `tools/_data/_data.py:265-270`). On a wide problem the columns that look unrelated
  to the target on their own are drawn less often. No column is left out, and the row records that every column was
  read.

The worker returns every model the method returned, the answer first, as the problem's candidates
([Candidates](adapters.md#candidates)), stores the other models with QLattice's measures in the `diverse` column, and the largest deviation of the
expression from the model's own predictions in `string_deviation` and `string_deviation_val`, divided by the largest size
of these predictions, or by 1 where that is smaller.
`configs/evaluation/scaling/qlattice_fastsrb.yaml` sweeps the epochs in steps of 8 from 1 to 512, the first budget past
100 s per problem on the reference machine ([The board's ladders](running.md#the-boards-ladders)).

## Bingo

```bash
scripts/envs/build_bingo_env.sh envs/bingo     # needs conda or mamba; a few minutes
```

Bingo (Randall, Townsend, Hochhalter and Bomarito, NASA) is genetic programming over acyclic
graphs: each equation is a short stack of commands in which a command can reuse any earlier
result. It selects by age-fitness Pareto optimization and fits the constants of every equation by
Levenberg–Marquardt. srbf runs its release `bingo-nasa` 0.5.7 with its C++ extension, as
`worker: bingo` in an environment of its own. Bingo is released under the Apache License 2.0.

The build script creates a conda environment with MPICH and mpi4py, which the package requires,
and installs the pinned packages into it. Nothing is compiled.

The configuration is the one Bingo's authors ship for benchmarking and submitted to SRBench:
- population 500, stack size 24, every equation simplified;
- crossover probability 0.3, mutation probability 0.45, age-fitness Pareto selection;
- mean squared error, Levenberg–Marquardt with tolerance 1e-5;
- no generation limit, and a stop once the training error reaches 1e-16.

```yaml
model_adapter:
  type: subprocess
  worker: bingo
  python: "{{ROOT}}/envs/bingo/bin/python"
  config_provenance: author_blessed
  simplipy_engine: acj-4-llm_0.15
  options:
    max_evals: 262144
```

| key | default | meaning |
|---|---|---|
| `options.max_evals` | `1000000` | evaluations of an equation's residuals or of their Jacobian, those of the constant fitting included: the budget |
| `options.config` | none | settings that replace the configuration's; for side experiments only, which are then `harness_tuned` |
| `python`, `env`, `timeout`, `max_restarts`, `worker_log` | | as for every worker ([the config keys](adapters.md#the-config-keys)) |

Bingo checks the budget after its initial population and then every 10 generations, so a run
overshoots it by up to 10 generations. The `evaluations` column records what a fit spent. Bingo
also stops by itself after 3,500 s, the limit SRBench 2.0 ran it with, where it returns its best equation so far (the
authors' own configuration stops after 350 s).

**Operators.** Bingo searches over the operators it evaluates that belong to the
[covering families](#the-operators-a-method-searches-over):
- `+ - * / ^` and `abs sin cos sinh cosh exp log`;
- `rootn` for square roots.

Its C++ backend, which Bingo uses whenever the extension loads, has no `tan`, no inverse
trigonometric functions and no `tanh`. Bingo has no node for other
roots. It expresses `neg` and `inv` through `-` and `/`. Two of its operators are protected, and
each is written as the function it computes, so that srbf evaluates what Bingo evaluated:

| Bingo | computes | written as |
|---|---|---|
| `log(u)` | `log(abs(u))` | `log(abs(u))` |
| `sqrt(u)` | `sqrt(abs(u))` | `sqrt(abs(u))` |

**What to know when reading the results:**
- Bingo's answer is the equation with the lowest training error among up to 100 equations, its
  Pareto front first and then randomly chosen members of its final population, each refitted after
  the search. The rule prefers accuracy to simplicity, so an answer often carries terms that fit
  the training points but not the law.
- A run stops before its budget only when the mean squared error on the fitting points reaches 1e-16 or
  its time limit is near. On noisy data it therefore usually spends the whole budget. The 1e-16 does not
  depend on the size of the targets: where their variance is no larger than 1e-16, a constant already
  passes, and the run can end with its first population.
- The constant fitting starts from random values between -10,000 and 10,000, so answers can carry
  constants of that size.
- An equation is a graph that can reuse a subexpression. The written expression spells out every
  use.
- srbf scores what Bingo's `predict` gives ([The method's own prediction](results.md#the-methods-own-prediction)): a number
  at every point, 0 where the equation is undefined and 1e100 or -1e100 where it is infinite. `points_replaced_fit` and
  `points_replaced_val` count such points among the fitting and the new ones.
- Every fit runs in one process on one thread.

The worker returns the Pareto front of the equations Bingo refits at the end, on which the answer lies, as the
problem's candidates ([Candidates](adapters.md#candidates)): Bingo's refit of the front is part of `fit_time`, and
writing its members as text comes after the clock. It also stores Bingo's own printed equation in the `bingo_string`
column and the front with Bingo's fitness in the `front` column. The `hall_of_fame` column keeps the hall of fame of
the search (the archipelago's Pareto front of complexity against fitness), written the same way with Bingo's measures;
srbf does not judge it. Bingo refits the members in place, so their constants and fitness are those after the refit. A
member that cannot be written keeps its reason in `error` and is not a candidate. A front or a hall of fame that
cannot be read is named in `front_error` or `hall_of_fame_error`, and the answer stands.
`configs/evaluation/scaling/bingo_fastsrb.yaml` sweeps the evaluations from 2^14 in a step of 8 to 2^17 and one of 16
to 2^21 ([The board's ladders](running.md#the-boards-ladders)).

## Sampling and enumeration baselines

`lample_charton` fits expressions sampled from a generative `symbolic-data` catalog and
`brute_force` enumerates them. Neither has weights, and both fit their constants with srbf's fitter
(`srbf.fit`). Both need `simplipy_engine` and a `catalog` to
draw from; this is the adapter's own key and unrelated to `data_source.catalog`, which names the
expressions being evaluated.

```yaml
model_adapter:
  type: lample_charton
  config_provenance: harness_tuned
  simplipy_engine: acj-4-llm_0.15
  catalog: "{{ROOT}}/models/psaegert/flash-ansr-v25.0-T8-3M/catalog_train.yaml"
  samples: 32
```

| key | default | meaning |
|---|---|---|
| `samples` (`lample_charton`) | `32` | expressions sampled per problem: the budget |
| `max_expressions`, `max_length` (`brute_force`) | `10000`, none | how far the enumeration goes |
| `n_restarts`, `refiner_method`, `refiner_p0_noise` | `8`, `curve_fit_lm`, `normal` | the constant fit |
| `node_penalty` | `0.05` | the prediction minimizes log10 FVU plus this penalty per node |
| `unique` (`lample_charton`) | `true` | skip duplicate samples |
| `seed` (`lample_charton`) | none | fixes the choice among the formulas a catalog stores. It has no effect on a catalog that generates its formulas, as the one above does, nor on the constant fits |

Every expression either baseline fits, with its constants at full precision, goes to the run as one of the problem's
candidates ([Candidates](adapters.md#candidates)), the prediction first.
