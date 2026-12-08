"""Generate the whole-suite inference-scaling configs for the flash-ansr reference checkpoints.

One config per checkpoint, one experiment per srbf catalog, the ladder of 1 to 65,536 draws in every
experiment, one problem per law per pass: a pass under another SRBF_ROOT is a repeat, and the
passes are joined by problem id afterwards. Every checkpoint runs as a worker (type: flash_ansr_worker) in an
environment of its own, which scripts/envs/build_flash_ansr_env.sh builds; srbf itself never imports flash-ansr.

    python scripts/make_scaling_configs.py        # rewrites configs/evaluation/scaling/*_srbf.yaml
"""
from __future__ import annotations

import pathlib
import textwrap

from srbf.suites import SRBF_CATALOGS

CATALOGS = list(SRBF_CATALOGS)
LADDER = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 65536]
# The environment every Flash-ANSR arm runs in: flash-ansr 0.19.1, which the T8 checkpoints were trained with, and
# SimpliPy 0.14.8, the security release of the 0.14.7 they were trained with (a checkpoint loads only with the SimpliPy
# engine it names), pinned in
# scripts/envs/flash-ansr-0.19.1-requirements.txt (scripts/envs/build_flash_ansr_env.sh "$SRBF_ROOT/envs/flash-ansr-0.19.1").
FLASH_ANSR_PYTHON = '{{ROOT}}/envs/flash-ansr-0.19.1/bin/python'
MODELS = {
    'flash-ansr-v25.0-T8-20M': 'psaegert/flash-ansr-v25.0-T8-20M',
    'flash-ansr-v25.0-T8-120M': 'psaegert/flash-ansr-v25.0-T8-120M',
    'flash-ansr-v25.0-T8-3M': 'psaegert/flash-ansr-v25.0-T8-3M',
}
# The prior baseline: the same harness (refinement, MDL ranking, ladder) fed candidates drawn from the
# checkpoint's own training prior (catalog_train.yaml beside it) instead of the decoder -- what the
# posterior is worth. Needs no GPU: the sampler and the refiner are CPU work.
PRIOR_ARMS = {
    # The T8 models share one training prior (catalog_train.yaml is identical), so one prior arm serves
    # the family; it is read from the T8-20M bundle.
    'flash-ansr-v25.0-T8-prior': 'psaegert/flash-ansr-v25.0-T8-20M',
}
# The oracle (type: oracle, srbf.oracle): each problem's ground truth, its fittable literals freed and its structural
# ones kept, fitted by srbf's fitter (srbf.fit, Flash-ANSR's candidate path) -- the ceiling of the fitting stage. Its budget is the refiner's
# restarts, not draws. It needs no checkpoint, tokenizer or vocabulary, only the engine (the judge's, which the T8
# checkpoints were trained with).
ORACLE = 'oracle'
ORACLE_ENGINE = 'acj-4-llm_0.15'
# The engine srbf judges every arm's answers with; each checkpoint keeps its own in its environment. On a GPU the
# precision is `bf16`, set explicitly: every Flash-ANSR model runs in bf16, and a GPU without native bf16 is refused
# rather than run in fp32, which `auto` would do there.
WORKER_ENGINE = 'acj-4-llm_0.15'
RESTART_LADDER = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
ROOT = pathlib.Path(__file__).resolve().parents[1]


SOFTMAX_GENERATION = """        generation_config:
          method: softmax_sampling
          kwargs:
            draws: 1024
            top_k: 0
            top_p: 1
            max_len: 160
            batch_size: 128
            temperature: 1
            valid_only: true
            simplify: true
            unique: true"""
PRIOR_GENERATION = """        generation_config:
          method: prior_sampling
          kwargs:
            draws: 1024
            unique: true
            valid_only: true
            decontaminate: true
            match_variables: true
            max_tries: 524288  # 8 x the 65,536 rung: a one-column problem that starves of unique draws stops here"""
SAMPLING = """    data_source:
      catalog: {catalog}
      sampling:
        n_support: 512
        n_validation: 512
        noise: 0.0
        problems_per_expression: 1"""


def oracle_experiment(catalog: str) -> str:
    """One catalog's experiment for the oracle: one rung per restart count."""
    outs = ', '.join(f"'{{{{ROOT}}}}/results/evaluation/scaling/{ORACLE}/{catalog}/restarts_{c:06d}.pkl'"
                     for c in RESTART_LADDER)
    return f"""
  {catalog}:
{SAMPLING.format(catalog=catalog)}
    model_adapter:
      config_provenance: author_blessed
      type: oracle
      simplipy_engine: {ORACLE_ENGINE}
      refiner_method: curve_fit_lm
      refiner_p0_noise: normal
      refiner_p0_noise_kwargs:
        loc: 0.0
        scale: 5
      refine_scope: fittable
      constant_ladder: true
      ranking:
        mode: mdl
      n_restarts: !sweep
        name: ladder
        values: {RESTART_LADDER}
    runner:
      limit: null
      save_every: 64
      resume: true
      output: !sweep
        name: ladder
        values: [{outs}]
"""


def experiment(model: str, repo: str, catalog: str, *, kind: str = 'softmax', python: str = FLASH_ANSR_PYTHON) -> str:
    """One catalog's experiment for a decoder (`softmax`) or a prior (`prior`) arm, run by the worker in the
    environment whose interpreter is `python`."""
    outs = ', '.join(
        f"'{{{{ROOT}}}}/results/evaluation/scaling/{model}/{catalog}/choices_{c:06d}.pkl'" for c in LADDER)
    device = 'cuda' if kind == 'softmax' else 'cpu'
    generation = {'softmax': SOFTMAX_GENERATION, 'prior': PRIOR_GENERATION}[kind]
    precision = "\n      precision: bf16" if device == 'cuda' else ''
    worker_keys = f"""
      python: '{python}'
      simplipy_engine: {WORKER_ENGINE}     # the judge's engine; the checkpoint keeps its own in its environment{precision}
      worker_log: '{{{{ROOT}}}}/results/evaluation/scaling/{model}/worker_logs/{catalog}.log'"""
    overrides = f"""      generation_overrides:
        kwargs:
          draws: !sweep
            name: ladder
            values: {LADDER}"""
    return f"""
  {catalog}:
{SAMPLING.format(catalog=catalog)}
    model_adapter:
      config_provenance: author_blessed
      type: flash_ansr_worker{worker_keys}
      model_path: '{{{{ROOT}}}}/models/{repo}'
      model: {repo}     # the checkpoint's pin (srbf/models.json): every file is checked before the model loads
      emission: fittable
      refine_scope: fittable
      constant_ladder: true     # re-spell fitted constants after the fit (surprise-gated fractions, pool bound); the pinned default
      complexity: none
      device: {device}
      evaluation_config:
        n_support: 512
        n_restarts: 8
        refiner_method: curve_fit_lm
        refiner_p0_noise: normal
        refiner_p0_noise_kwargs:
          loc: 0.0
          scale: 5
        ranking:
          mode: mdl
        prune_constant_budget: 0
{generation}
        device: {device}
{overrides}
    runner:
      limit: null
      save_every: 64
      resume: true
      output: !sweep
        name: ladder
        values: [{outs}]
"""


def main() -> None:
    arms = ([(model, repo, 'softmax') for model, repo in MODELS.items()]
            + [(model, repo, 'prior') for model, repo in PRIOR_ARMS.items()])
    how = ("run by flash-ansr 0.19.1, which it was trained with, and SimpliPy 0.14.8, the security release of the "
           "0.14.7 it was trained with, in an environment of its own (type: flash_ansr_worker; "
           "scripts/envs/build_flash_ansr_env.sh; docs/models.md)")
    for model, repo, kind in arms:
        what = (f"the training prior of {repo} (prior_sampling: catalog_train.yaml beside the checkpoint, no decoder)"
                if kind == 'prior' else repo)
        text = (f"{what} on every srbf catalog, {how}, its answers judged by srbf's engine: recovery as a function of "
                f"the sampling budget, 1 to 65,536 draws. One experiment per catalog (`--experiment <catalog>`), one rung "
                f"per budget (`--sweep-filter ladder=<draws>`), one problem per law per pass; run the config again under "
                f"another SRBF_ROOT for a repeat. The model directory is where `hf download <checkpoint> --revision "
                f"<pinned commit> --local-dir` puts it (docs/models.md). Generated by scripts/make_scaling_configs.py; do not edit by hand.")
        head = textwrap.fill(text, width=118, initial_indent='# ', subsequent_indent='# ',
                             break_long_words=False, break_on_hyphens=False) + "\nexperiments:\n"
        body = ''.join(experiment(model, repo, c, kind=kind) for c in CATALOGS)
        path = ROOT / 'configs' / 'evaluation' / 'scaling' / f'{model}_srbf.yaml'
        path.write_text(head + body.lstrip('\n'))
        print(path.relative_to(ROOT), len(CATALOGS), 'experiments x', len(LADDER), 'rungs')
    head = ("# the oracle (type: oracle, srbf.oracle) on every srbf catalog: each problem's ground truth with its\n"
            "# constants refitted by srbf's fitter (srbf.fit), without a checkpoint, a tokenizer or a vocabulary --\n"
            "# recovery as a function of the refiner's restarts, 1 to 1,024. One experiment per catalog\n"
            "# (`--experiment <catalog>`), one rung per restart count (`--sweep-filter ladder=<restarts>`). Generated by\n"
            "# scripts/make_scaling_configs.py; do not edit by hand.\n"
            "experiments:\n")
    path = ROOT / 'configs' / 'evaluation' / 'scaling' / f'{ORACLE}_srbf.yaml'
    path.write_text(head + ''.join(oracle_experiment(c) for c in CATALOGS).lstrip('\n'))
    print(path.relative_to(ROOT), len(CATALOGS), 'experiments x', len(RESTART_LADDER), 'rungs')


if __name__ == '__main__':
    main()
