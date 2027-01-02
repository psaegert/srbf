"""Generate the whole-suite inference-scaling configs for the flash-ansr reference checkpoints, and the configs of a
release's board.

**Scaling configs** (``configs/evaluation/scaling/*_srbf.yaml``): one config per checkpoint, one experiment per srbf
catalog, the arm's ladder of draws (:data:`LADDERS`) in every experiment, one problem per law per pass: a pass under another
SRBF_ROOT is a repeat, and the passes are joined by problem id afterwards. Every checkpoint runs as a worker
(type: flash_ansr_worker) in an environment of its own, which scripts/envs/build_flash_ansr_env.sh builds; srbf itself
never imports flash-ansr.

**Release configs** (``configs/evaluation/release-<tag>/<method>.yaml``): what the board of a release runs, one config
per method, one experiment per catalog of every render of the release (its formula problems and its parts), each
reading the release's frozen draws. A method's ladder and options are those of its scaling config (:data:`BOARD`),
plus the keys the board runs with on every machine (:data:`BOARD_KEYS`). A method's config is the same file on every
placement: a multi-threaded method runs with ``threads: all``, which its worker reads as the CPUs the process may run
on (its affinity mask) and records in every row, so the timing machine gives a fit the whole machine and a cluster job
gives it the CPUs of its lane (``--cpus-per-task``, ``taskset``) without another config. Every path is under
``{{ROOT}}``, so a cluster job and the timing machine run the same file and differ only in what their root holds::

    {{ROOT}}/data/catalogs/<source>        each catalog's source file, as the release's manifests name it
    {{ROOT}}/data/draws/<tag>[-<part>]     the release's draws, the folders of the Hugging Face dataset repositories
    {{ROOT}}/envs/<env>, {{ROOT}}/models/<model>           the methods' environments and checkpoints (docs/models.md)
    {{ROOT}}/results/evaluation/release-<tag>/<method>/<catalog>/<rung>.pkl   the results, and the workers' logs beside them

The draws pins are the release's (:data:`srbf.releases.RELEASES`): the manifests are read from ``--draws`` and refused
unless their SHA-256 is the pinned one, so a new render is a pin change and a rerun of this script.

    python scripts/make_scaling_configs.py --draws "$SRBF_ROOT/data/draws"   # rewrites both kinds of config
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pathlib
import textwrap
from typing import Any

import yaml

from srbf.paths import load_config
from srbf.releases import RELEASES
from srbf.suites import SRBF_CATALOGS
from srbf.sweep import Sweep, register_sweep_yaml

CATALOGS = list(SRBF_CATALOGS)
#: Each arm's budget ladder (docs/running.md, "The board's ladders"): steps of 8 from 1 draw up to the first budget whose
#: time on the reference machine passes 100 s per problem (in parentheses: the results site's time axis, the weighted
#: mean fit time over the problems answered), the last step 16 where 8 would
#: land short of it.
LADDERS = {
    'flash-ansr-v25.0-T8-120M': [1, 8, 64, 512, 4096, 32768],   # (211 s)
    'flash-ansr-v25.0-T8-20M': [1, 8, 64, 512, 4096, 32768],    # (151 s)
    'flash-ansr-v25.0-T8-3M': [1, 8, 64, 512, 4096, 32768],     # (107 s)
    'flash-ansr-v25.0-T8-prior': [1, 8, 64, 512, 4096],         # (about 216 s, twice the 108 s of 2,048)
}
# The environment every Flash-ANSR arm runs in: flash-ansr 0.19.1 and SimpliPy 0.14.8, the security release of the 0.14
# line, which loads the SimpliPy engine the T8 checkpoints name (acj-5-4-llm). They were trained with flash-ansr 0.14.0
# and SimpliPy 0.14.6 (their model cards). Pinned in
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
# restarts, not draws. It needs no checkpoint, tokenizer or vocabulary, only the judge's engine.
ORACLE = 'oracle'
ORACLE_ENGINE = 'acj-4-llm_0.15'
# The engine srbf judges every arm's answers with; each checkpoint keeps its own in its environment. On a GPU the
# precision is `bf16`, set explicitly: every Flash-ANSR model runs in bf16, and a GPU without native bf16 is refused
# rather than run in fp32, which `auto` would do there.
WORKER_ENGINE = 'acj-4-llm_0.15'
#: The oracle's restarts, in steps of 8: it has no time target (no method's answer, the fitting stage's ceiling), and its
#: recovery levels off near 64 restarts.
RESTART_LADDER = [1, 8, 64, 512]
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
#: The benchmarks T8's training prior holds out, at the versions that were current when the T8 models were trained
#: (September 2026). The prior beside the checkpoints names them without a version, which reads the newest one: since
#: December 2026 other problems, with laws that the T8 models' environment cannot read.
PRIOR_HOLDOUT = ['fastsrb@2'] + [f'{name}@1' for name in (
    'feynman', 'feynman-bonus', 'nguyen', 'keijzer', 'korns', 'koza', 'livermore', 'livermore2', 'vladislavleva', 'jin',
    'neat', 'pagie', 'poly', 'nonic', 'sine', 'meier', 'r-rationals', 'constant', 'grammarvae', 'physo-astro', 'physo-class',
    'srsd-dummy', 'soose-fc', 'soose-nc', 'soose-wc', 'erbench-densities', 'erbench-phybench', 'erbench-syneq')]
PRIOR_GENERATION = """        generation_config:
          method: prior_sampling
          kwargs:
            draws: 1024
            unique: true
            valid_only: true
            decontaminate: true
            match_variables: true
            max_tries: 524288  # a one-column problem that starves of unique draws stops here (8 x 65,536, the largest budget the arm has run)
          # the catalogs the prior holds out, at the versions the checkpoint was trained with (catalog_train.yaml names none)
          holdout_pools: [""" + ', '.join(PRIOR_HOLDOUT) + ']'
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
      check_failures: true
      output: !sweep
        name: ladder
        values: [{outs}]
"""


def experiment(model: str, repo: str, catalog: str, *, kind: str = 'softmax', python: str = FLASH_ANSR_PYTHON) -> str:
    """One catalog's experiment for a decoder (`softmax`) or a prior (`prior`) arm, run by the worker in the
    environment whose interpreter is `python`, along the arm's ladder (:data:`LADDERS`)."""
    ladder = LADDERS[model]
    outs = ', '.join(
        f"'{{{{ROOT}}}}/results/evaluation/scaling/{model}/{catalog}/choices_{c:06d}.pkl'" for c in ladder)
    device = 'cuda' if kind == 'softmax' else 'cpu'
    generation = {'softmax': SOFTMAX_GENERATION, 'prior': PRIOR_GENERATION}[kind]
    precision = "\n      precision: bf16" if device == 'cuda' else ''
    worker_keys = f"""
      python: '{python}'
      simplipy_engine: {WORKER_ENGINE}     # the judge's engine; the checkpoint keeps its own in its environment{precision}
      max_restarts: 100     # crashes in a row before the rest of a run is given up (docs/adapters.md)
      worker_log: '{{{{ROOT}}}}/results/evaluation/scaling/{model}/worker_logs/{catalog}.log'"""
    overrides = f"""      generation_overrides:
        kwargs:
          draws: !sweep
            name: ladder
            values: {ladder}"""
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
      check_failures: true
      output: !sweep
        name: ladder
        values: [{outs}]
"""


# ---- the release configs ------------------------------------------------------------------------------------------
RELEASE = '2026-12'
SCALING = ROOT / 'configs' / 'evaluation' / 'scaling'
#: The board's methods: the release config's name -> the scaling config whose method block (ladder, options, runner) it
#: runs. The Flash-ANSR arms and the oracle take their block from the scaling configs this script writes above.
BOARD = {
    'bingo': 'bingo_fastsrb.yaml',
    'dso_dsr': 'dso_dsr_fastsrb.yaml',
    'dso_udsr': 'dso_udsr_fastsrb.yaml',
    'e2e': 'e2e_fastsrb.yaml',
    'gpgomea': 'gpgomea_fastsrb.yaml',
    'nesymres': 'nesymres_fastsrb.yaml',
    'operon': 'operon_fastsrb.yaml',
    'pysr': 'pysr_fastsrb.yaml',
    'qlattice': 'qlattice_fastsrb.yaml',
    'rilsrols': 'rilsrols_fastsrb.yaml',
    'tisr': 'tisr_fastsrb.yaml',
    'flash-ansr-v23.0-120M': 'flash-ansr-v23.0-120M_fastsrb.yaml',
    'flash-ansr-v7.0': 'flash-ansr-v7.0_fastsrb.yaml',
    **{model: f'{model}_srbf.yaml' for model in [*MODELS, *PRIOR_ARMS]},
    ORACLE: f'{ORACLE}_srbf.yaml',
}
#: The board's Flash-ANSR models, whose fits may share a GPU: the T8 checkpoints and the paper's and the thesis's models.
SHARED_GPU = {*MODELS, 'flash-ansr-v23.0-120M', 'flash-ansr-v7.0'}
#: The board's methods whose candidates are judged after the run (`runner.judge_candidates: false`, docs/adapters.md): the
#: Flash-ANSR models, which end with up to tens of thousands of candidates per problem on a GPU that would stand idle.
JUDGED_LATER = {*SHARED_GPU, *PRIOR_ARMS}
#: What the board runs a method with besides its scaling config: the environment it needs on every machine.
#: PySR runs through its environment's launcher (scripts/envs/build_pysr_env.sh), which points juliacall at that
#: environment's Julia, project and depot, with Julia's threads set by the worker to the CPUs the process may run on.
#: TiSR loads Julia's own libraries first (docs/models.md: a system libstdc++ older than Julia 1.12 needs) and gets an
#: hour to start, since its first start compiles.
BOARD_KEYS: dict[str, dict[str, Any]] = {
    'pysr': {'python': '{{ROOT}}/envs/pysr/python', 'options': {'threads': 'all'}},
    'tisr': {'env': {'LD_LIBRARY_PATH': '{{ROOT}}/envs/tisr/julia-1.12.7/lib/julia'}, 'startup_timeout': 3600},
}
#: The release's sampling: one problem per law, the frozen draws' support and validation sets.
RELEASE_SAMPLING = {'n_support': 512, 'n_validation': 512, 'noise': 0.0, 'problems_per_expression': 1}
#: Adapter keys that name a log file: written per catalog and rung, beside the rung's result.
LOG_KEYS = {'worker_log': 'worker.log', 'hang_log': 'hangs.jsonl'}


def _sweep_representer(dumper: Any, data: Sweep) -> Any:
    body = {'values': list(data.values)} if data.name is None else {'name': data.name, 'values': list(data.values)}
    return dumper.represent_mapping('!sweep', body, flow_style=True)


class _Dumper(yaml.SafeDumper):
    """Writes a ``!sweep`` back as it is read, and never an anchor (a config spells out every experiment)."""

    def ignore_aliases(self, data: Any) -> bool:
        return True


_Dumper.add_representer(Sweep, _sweep_representer)


def release_parts(tag: str, draws: pathlib.Path) -> list[dict[str, Any]]:
    """Each render of the release ``tag``: its draws folder (``<tag>`` or ``<tag>-<part>``, as the Hugging Face
    repositories name it), its manifest's SHA-256 and its catalogs (name -> source file), read from
    ``draws/<folder>/manifest.json`` and checked against the release's pins."""
    release = RELEASES[tag]
    renders = [(tag, release.manifest_sha256, release.catalogs, release.problems)]
    renders += [(f'{tag}-{part.name}', part.manifest_sha256, part.catalogs, part.problems) for part in release.parts]
    parts = []
    for folder, pinned, n_catalogs, n_problems in renders:
        path = draws / folder / 'manifest.json'
        if not path.is_file():
            raise SystemExit(f'{path}: no manifest; pass --draws, the directory that holds the release\'s draws folders')
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != pinned:
            raise SystemExit(f'{path}: SHA-256 {sha}, but release {tag} pins {pinned}')
        catalogs = json.loads(path.read_text())['catalogs']
        problems = sum(int(e['problems']) for e in catalogs.values())
        if (len(catalogs), problems) != (n_catalogs, n_problems):
            raise SystemExit(f'{path}: {len(catalogs)} catalogs and {problems} problems, the release record says '
                             f'{n_catalogs} and {n_problems}')
        parts.append({'folder': folder, 'sha': sha, 'catalogs': {name: catalogs[name]['source'] for name in sorted(catalogs)}})
    return parts


def _method_block(scaling: pathlib.Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The ``model_adapter`` and ``runner`` of a scaling config: its ``run:`` template or its first experiment."""
    register_sweep_yaml()
    cfg = load_config(str(scaling))
    entry = cfg['run'] if 'run' in cfg else next(iter(cfg['experiments'].values()))
    return copy.deepcopy(entry['model_adapter']), copy.deepcopy(entry['runner'])


def _output_names(runner: dict[str, Any]) -> list[str]:
    output = runner['output']
    values = output.values if isinstance(output, Sweep) else [output]
    return [pathlib.PurePosixPath(str(v)).name for v in values]


def release_experiment(method: str, adapter: dict[str, Any], runner: dict[str, Any], catalog: str, source: str,
                       part: dict[str, Any], tag: str = RELEASE) -> dict[str, Any]:
    """One catalog's experiment of a release config: the release's data source, the method's block, and every file
    the run writes (results, logs) under ``{{ROOT}}/results/evaluation/release-<tag>/<method>/<catalog>/``."""
    where = f'{{{{ROOT}}}}/results/evaluation/release-{tag}/{method}/{catalog}'
    names = _output_names(runner)
    per_rung = (lambda files: Sweep(files, name='ladder')) if isinstance(runner['output'], Sweep) else (lambda files: files[0])
    adapter = copy.deepcopy(adapter)
    for key, suffix in LOG_KEYS.items():
        if key in adapter:
            adapter[key] = per_rung([f'{where}/{pathlib.PurePosixPath(n).stem}.{suffix}' for n in names])
    runner = {**copy.deepcopy(runner), 'output': per_rung([f'{where}/{n}' for n in names])}
    return {
        'data_source': {'catalog': f'{{{{ROOT}}}}/data/catalogs/{source}', 'sampling': dict(RELEASE_SAMPLING),
                        'draws': {'root': f'{{{{ROOT}}}}/data/draws/{part["folder"]}', 'repeat': 1,
                                  'manifest_sha256': part['sha']}},
        'model_adapter': adapter,
        'runner': runner,
    }


def release_configs(parts: list[dict[str, Any]], tag: str = RELEASE) -> dict[str, str]:
    """Every release config's text, by file name."""
    out = {}
    renders = ', '.join(f"{p['folder']} ({len(p['catalogs'])} catalogs, manifest {p['sha'][:8]})" for p in parts)
    for method, scaling in BOARD.items():
        adapter, runner = _method_block(SCALING / scaling)
        keys = copy.deepcopy(BOARD_KEYS.get(method, {}))
        if 'options' in keys:
            keys['options'] = {**adapter.get('options', {}), **keys['options']}
        adapter.update(keys)
        if method in JUDGED_LATER:
            output = runner.pop('output')
            runner.update(judge_candidates=False, output=output)
        experiments = {catalog: release_experiment(method, adapter, runner, catalog, source, part, tag)
                       for part in parts for catalog, source in part['catalogs'].items()}
        text = (f'{method} on the board of Release {tag}: one experiment per catalog of its renders, '
                f'{renders}, each reading the frozen draws of its render. The ladder and options are '
                f'configs/evaluation/scaling/{scaling}' + (' with the board\'s keys' if method in BOARD_KEYS else '')
                + '. Every path is under {{ROOT}} (scripts/make_scaling_configs.py names what the root holds); a '
                'job script sets SRBF_ROOT and changes nothing else. Threads "all" are the CPUs a fit may run on, so the '
                'same file serves the timing machine and a packed lane.'
                + (' Several of its fits may share one GPU: a fit\'s budget is its draw count and it has no time limit, '
                   'so sharing a GPU moves its wall time and memory, not its search.' if method in SHARED_GPU else '')
                + (' Its candidates are judged after the run (`srbf rejudge`, before `srbf table`).' if method in JUDGED_LATER else '')
                + ' Generated by scripts/make_scaling_configs.py; do not edit by hand.')
        head = textwrap.fill(text, width=118, initial_indent='# ', subsequent_indent='# ',
                             break_long_words=False, break_on_hyphens=False)
        body = yaml.dump({'experiments': experiments}, Dumper=_Dumper, sort_keys=False, width=118,
                         default_flow_style=False)
        out[f'{method}.yaml'] = head + '\n' + body
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--draws', default=os.path.join(os.environ.get('SRBF_ROOT', '.'), 'data', 'draws'),
                    help="the directory holding the release's draws folders (<tag>/manifest.json, <tag>-<part>/...)")
    a = ap.parse_args()
    write_scaling()
    folder = ROOT / 'configs' / 'evaluation' / f'release-{RELEASE}'
    texts = release_configs(release_parts(RELEASE, pathlib.Path(a.draws)))
    for stale in sorted(set(str(p.relative_to(folder)) for p in folder.rglob('*.yaml')) - set(texts)):
        (folder / stale).unlink()
    for sub in sorted((d for d in folder.rglob('*') if d.is_dir()), reverse=True):
        if not any(sub.iterdir()):
            sub.rmdir()
    for name, text in texts.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)
    print(folder.relative_to(ROOT), len(texts), 'configs')


def write_scaling() -> None:
    arms = ([(model, repo, 'softmax') for model, repo in MODELS.items()]
            + [(model, repo, 'prior') for model, repo in PRIOR_ARMS.items()])
    how = ("run by flash-ansr 0.19.1 and SimpliPy 0.14.8, the security release of the 0.14 line, in an environment of "
           "its own (type: flash_ansr_worker; "
           "scripts/envs/build_flash_ansr_env.sh; docs/models.md)")
    for model, repo, kind in arms:
        what = (f"the training prior of {repo} (prior_sampling: catalog_train.yaml beside the checkpoint, no decoder)"
                if kind == 'prior' else repo)
        text = (f"{what} on every srbf catalog, {how}, its answers judged by srbf's engine: recovery as a function of "
                f"the sampling budget, {LADDERS[model][0]:,} to {LADDERS[model][-1]:,} draws in steps of 8. One experiment per catalog (`--experiment <catalog>`), one rung "
                f"per budget (`--sweep-filter ladder=<draws>`), one problem per law per pass; run the config again under "
                f"another SRBF_ROOT for a repeat. The model directory is where `hf download <checkpoint> --revision "
                f"<pinned commit> --local-dir` puts it (docs/models.md). Generated by scripts/make_scaling_configs.py; do not edit by hand.")
        head = textwrap.fill(text, width=118, initial_indent='# ', subsequent_indent='# ',
                             break_long_words=False, break_on_hyphens=False) + "\nexperiments:\n"
        body = ''.join(experiment(model, repo, c, kind=kind) for c in CATALOGS)
        path = ROOT / 'configs' / 'evaluation' / 'scaling' / f'{model}_srbf.yaml'
        path.write_text(head + body.lstrip('\n'))
        print(path.relative_to(ROOT), len(CATALOGS), 'experiments x', len(LADDERS[model]), 'rungs')
    head = ("# the oracle (type: oracle, srbf.oracle) on every srbf catalog: each problem's ground truth with its\n"
            "# constants refitted by srbf's fitter (srbf.fit), without a checkpoint, a tokenizer or a vocabulary --\n"
            "# recovery as a function of the refiner's restarts, 1 to 512 in steps of 8. One experiment per catalog\n"
            "# (`--experiment <catalog>`), one rung per restart count (`--sweep-filter ladder=<restarts>`). Generated by\n"
            "# scripts/make_scaling_configs.py; do not edit by hand.\n"
            "experiments:\n")
    path = ROOT / 'configs' / 'evaluation' / 'scaling' / f'{ORACLE}_srbf.yaml'
    path.write_text(head + ''.join(oracle_experiment(c) for c in CATALOGS).lstrip('\n'))
    print(path.relative_to(ROOT), len(CATALOGS), 'experiments x', len(RESTART_LADDER), 'rungs')


if __name__ == '__main__':
    main()
