# Quickstart

Two short tours. The first needs no GPU and no model: it scaffolds an adapter whose placeholder
fits a linear model, and takes it through a check, a run and a report. The second evaluates a
released Flash-ANSR model.

Both start the same way. srbf keeps models, results, adapters and environments under one
directory, named by the `SRBF_ROOT` environment variable; configs refer to it as `{{ROOT}}`.

```bash
pip install "srbf[analysis]"
export SRBF_ROOT=$PWD/bench
```

## A method of your own, in a minute

```bash
srbf new mymethod --python "$(which python)"
```

This writes `bench/adapters/mymethod/` with four files: `worker.py` (the adapter), `config.yaml`
(the whole srbf suite through that worker), `requirements.txt` and `test_worker.py`. `--python`
names the interpreter the worker runs in; here it is the current one, because the placeholder only
needs NumPy. The part of `worker.py` you replace with your method is this:

```python
def fit(x, y, *, x_val, variables, meta, options, state):
    X = np.asarray(x, dtype=float)
    Y = np.asarray(y, dtype=float).reshape(-1)
    # -- replace from here: the placeholder fits a linear model -----------------------------------
    design = np.column_stack([X, np.ones(len(X))])
    coef, *_ = np.linalg.lstsq(design, Y, rcond=None)
    terms = ["%r*%s" % (c, v) for c, v in zip(coef[:-1].tolist(), variables)]
    expression = " + ".join(terms + [repr(coef[-1].item())])
    # -- to here ----------------------------------------------------------------------------------
    return {"expression": expression}
```

A worker returns an expression as a string, written in the variable names it was given and with
its constants at full precision. Everything else, parsing, evaluation on held-out points and
comparison with the ground truth, is done by srbf.

Check the config before running it. `srbf check` walks the path a run takes and fits two real
problems:

```console
$ srbf check -c bench/adapters/mymethod/config.yaml
srbf check: bench/adapters/mymethod/config.yaml
  ok   config: 29 experiment(s); checking fastsrb
[fastsrb]
  ok   sweep: 1 rung(s); checking no sweep
  ok   config_provenance: upstream_default
  ok   output: .../bench/results/evaluation/mymethod/fastsrb.pkl
  ok   worker: .../bench/adapters/mymethod/worker.py
  ok   python: .../bin/python
  ok   options: {}
  ok   engine: acj-4-llm_0.16 in 5.5s
  ok   catalog: fastsrb: 2 problem(s) in 1.8s
  ok   adapter: subprocess ready in 6.0s; worker info {"worker": "mymethod", "numpy": "2.5.2", ...}
  ok   fit: II.38.3: -1.451171665650517e-06*x1 + -0.09355526213720297*x2 + 0.06288670740... | fit 0.01s | FVU val 0.935 | not recovered
  ok   fit: II.38.14: 0.4195763860642402*x1 + -0.5842678901456164*x2 + 0.13528866247338012 | fit 0.00s | FVU val 0.025 | not recovered
PASS: 12 steps ok. Run it with: srbf run -c bench/adapters/mymethod/config.yaml -v
```

The first check downloads the judge's SimpliPy engine and the catalog from Hugging Face and caches
them. A step that fails prints `FAIL` with the fix beside it, and the exit code is non-zero. Your
numbers will differ a little from these: the points of a problem are drawn afresh in every run.

Run one catalog of the suite, then build the report:

```bash
srbf run     -c bench/adapters/mymethod/config.yaml --experiment nguyen -v
srbf analyze -c bench/adapters/mymethod/config.yaml --partial-types -o report
```

Published averages cover four problem types: synthetic, scientific, handcrafted and measured. Nguyen holds handcrafted
problems only, so without `--partial-types` the command stops instead of printing an average that looks like a
published one. The suite as a whole needs the flag too, since it has no measured problems.

`report/results.md` holds one row per method, each cell the average over the benchmarks with its 95 %
interval ([How results are averaged](averaging.md)), and `report/figures/` the plots:

```text
| Model    | N expr | Numeric recovery (val) | Symbolic recovery    | Skeleton F1          | MDL ratio            | log10 FVU (val)         | Median R² (val)      |
| mymethod | 12     | 0.000 [0.000, 0.265]   | 0.000 [0.000, 0.265] | 0.702 [0.645, 0.759] | 4.187 [2.865, 6.118] | -1.034 [-1.509, -0.558] | 0.861 [0.729, 0.959] |
```

A straight line recovers none of the twelve Nguyen expressions, as it should. Drop `--experiment` to run
all 29 catalogs; a run that is interrupted resumes where it stopped, and
`srbf status -c bench/adapters/mymethod/config.yaml` lists how far every catalog is.

From here, [Adding your method](adapters.md) covers the worker contract, the method's own
environment and what a pull request carries.

## A released model

The Flash-ANSR checkpoints are on the Hugging Face Hub. A checkpoint runs as a worker in an environment that has a
flash-ansr and SimpliPy that read it; the build script installs that environment from a pinned recipe
([Models](models.md#flash-ansr)). The evaluation configs are in the repository:

```bash
git clone https://github.com/psaegert/srbf && cd srbf
pip install .
export SRBF_ROOT=$PWD
scripts/envs/build_flash_ansr_env.sh envs/flash-ansr-0.19.1
envs/flash-ansr-0.19.1/bin/hf download psaegert/flash-ansr-v25.0-T8-3M --revision d1324395d53191833e4b5927d3e5322aea902ade \
    --local-dir models/psaegert/flash-ansr-v25.0-T8-3M
```

The config `configs/evaluation/scaling/flash-ansr-v25.0-T8-3M_srbf.yaml` holds one experiment per
catalog and a ladder of budgets, from 1 to 32,768 candidate expressions per problem in steps of 8 (the
model's `draws`). A rung is named by its budget, so `ladder=64` is the run at 64 draws, and a value the
ladder does not have is refused with the list of rungs it does have. Pick one catalog and one rung:

```bash
srbf run -c configs/evaluation/scaling/flash-ansr-v25.0-T8-3M_srbf.yaml \
    --experiment nguyen --sweep-filter ladder=64 -v
```

Twelve problems at 64 candidates take about half a minute on a consumer GPU, most of it starting
the worker and loading the model. The result is
`results/evaluation/scaling/flash-ansr-v25.0-T8-3M/nguyen/choices_000064.pkl`, one row per problem.
`srbf analyze` takes several configs and puts their methods side by side. It reads the results under the current
`SRBF_ROOT`, so repeat the first tour here before you compare (`srbf new` then writes to `adapters/mymethod/`):

```bash
srbf analyze -c adapters/mymethod/config.yaml --model mymethod \
             -c configs/evaluation/scaling/flash-ansr-v25.0-T8-3M_srbf.yaml --model flash-ansr-T8-3M \
             --partial-types -o report
```

Next: [Running evaluations](running.md) explains the config, the ladder and how to split a long
run across GPUs.
