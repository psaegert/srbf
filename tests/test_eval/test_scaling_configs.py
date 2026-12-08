"""Schema gate for the shipped eval configs: catalog data_source + valid adapter + resolvable !sweep.

Replaces the old key-presence check (which asserted the REMOVED `data_source.type`/`model_adapter.type`
schema and so silently stayed green over un-migrated configs). This validates the 0.5.0 catalog schema
and that every config's ``!sweep`` ladder resolves -- and that the banned term / removed schema is gone.
"""
import re
from pathlib import Path

import pytest
import yaml

from srbf.releases import RELEASES
from srbf.sweep import Sweep, register_sweep_yaml, resolve_sweeps
from srbf.config import select_experiment

EVAL_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "evaluation"
VALID_ADAPTERS = {"flash_ansr_worker", "pysr", "nesymres", "e2e", "lample_charton", "brute_force", "subprocess", "oracle"}
VALID_CATALOGS = {
    "fastsrb", "feynman", "feynman-bonus", "srsd-dummy",
    "erbench-syneq", "erbench-densities", "erbench-phybench",
    "soose-fc", "soose-nc", "soose-wc",
    "physo-astro", "physo-class",
    "nguyen", "keijzer", "korns", "koza", "livermore", "livermore2", "vladislavleva", "jin", "neat",
    "pagie", "poly", "nonic", "sine", "meier", "r-rationals", "constant", "grammarvae",
}
# The fairness policy, enforced structurally (docs/fairness.md): third-party baselines ship at
# their upstream defaults; flash-ansr configs are author-blessed (the benchmark and Flash-ANSR
# share authors, which is exactly what the label discloses); benchmark-native references are
# harness-tuned. Every shipped config declares its label EXPLICITLY (no silent default).
EXPECTED_PROVENANCE = {
    # a Flash-ANSR checkpoint run by the flash-ansr and SimpliPy it was trained with, in an environment of its own
    "flash_ansr_worker": "author_blessed",
    # the same for the paper's (v23, flash-ansr 0.4.5) and the thesis's (v7) checkpoints, each on its own stack with
    # the settings its evaluation used
    "subprocess:flash_ansr_v23": "author_blessed",
    "subprocess:flash_ansr_v7": "author_blessed",
    # the oracle: the ground truth fitted by srbf's fitter (Flash-ANSR's candidate path), a ceiling of that fitting
    # (docs/fairness.md)
    "oracle": "author_blessed",
    "pysr": "upstream_default",
    "nesymres": "upstream_default",
    "e2e": "upstream_default",
    # the training-prior sampler ("Prior" on the results site): benchmark-native, no third-party
    # upstream whose defaults could apply -- maintainer-assembled, like the brute-force reference
    "lample_charton": "harness_tuned",
    "brute_force": "harness_tuned",
    # a shipped worker whose configuration its first author published for benchmarking (GP-GOMEA: his SRBench
    # 2021 base configuration without the harness's hyperparameter grid), rather than the library's own defaults
    "subprocess:gpgomea": "author_blessed",
    # a worker in its own environment (docs/adapters.md): a third-party method run at the defaults
    # its own CLI ships, exactly as the in-process third-party adapters are
    "subprocess": "upstream_default",
    # a shipped worker whose configuration its first author published for benchmarking (Operon: his SRBench
    # 2024/25 submission without its tuning layer), rather than the library's own defaults
    "subprocess:operon": "author_blessed",
    # RILS-ROLS: its first author's SRBench 2.0 submission, without the grid the benchmark's maintainers searched
    "subprocess:rilsrols": "author_blessed",
    # Bingo: the configuration its authors ship for benchmarking and submitted to SRBench (their srbench_interface)
    "subprocess:bingo": "author_blessed",
    # a shipped worker's arms, most specific first ("<type>:<worker>:<options.arm>", then "<type>:<worker>"): DSO's
    # uDSR* runs the configuration its authors published for benchmarking it (the uDSR paper's Table 3), DSR the
    # regression defaults DSO ships
    "subprocess:dso:udsr": "author_blessed",
    "subprocess:dso:dsr": "upstream_default",
    # a shipped worker at its library's own defaults (TiSR's main branch); the FastSRB paper's protocol, with its
    # per-problem complexity cap from the ground truth, is a panels/ arm. A TiSR config that lets srbf pick its
    # answer (`selection`) is harness_tuned, as every config with `selection` is (below).
    "subprocess:tisr": "upstream_default",
    # QLattice: the configuration its authors submitted to SRBench (the 2022 competition, unchanged in srbench_2025)
    "subprocess:qlattice": "author_blessed",
}
# A release's configs (configs/evaluation/release-<tag>/, scripts/make_scaling_configs.py) name each catalog's source
# file under the root and read the release's frozen draws, pinned by their manifest (tests/test_release_configs.py
# checks them against the release's record).
RELEASE_CATALOG = re.compile(r"\{\{ROOT\}\}/data/catalogs/[\w.-]+\.(?:yaml|npz)")
PINNED_MANIFESTS = {sha for release in RELEASES.values()
                    for sha in (release.manifest_sha256, *(part.manifest_sha256 for part in release.parts))}
BANNED = ["skeleton_pool", "skeleton dataset", "skeleton_dataset", "type: fastsrb",
          "benchmark_path", "datasets_per_expression", "noise_level", "support_points"]

register_sweep_yaml()


def _has_sweep(node) -> bool:
    if isinstance(node, Sweep):
        return True
    if isinstance(node, dict):
        return any(_has_sweep(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_sweep(v) for v in node)
    return False


@pytest.mark.parametrize("config_path", sorted(EVAL_CONFIG_DIR.glob("**/*.yaml")), ids=lambda p: str(p.name))
def test_eval_config_uses_catalog_schema_and_resolves(config_path):
    text = config_path.read_text(encoding="utf-8")
    for token in BANNED:
        assert token not in text, f"{config_path}: removed schema / banned term {token!r} present"

    config = yaml.load(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}
    # An `experiments:` map expands per experiment, exactly as Benchmark.runs_from_config does.
    if isinstance(config, dict) and config.get("experiments"):
        runs = [run for name in config["experiments"] for run in resolve_sweeps(select_experiment(config, name))]
    else:
        runs = resolve_sweeps(config)
    assert runs, f"{config_path}: no runs"

    # configs/evaluation/panels/ = pre-registered side-experiment arms where the maintainers set
    # knobs (docs/fairness.md): they must carry harness_tuned and NEVER pose as headline configs.
    in_panels = "panels" in config_path.parts
    in_release = any(part.startswith("release-") for part in config_path.relative_to(EVAL_CONFIG_DIR).parts[:-1])

    for resolved, _labels in runs:
        run = resolved.get("run", resolved)
        ds = run["data_source"]
        ma = run["model_adapter"]
        if in_release:
            assert RELEASE_CATALOG.fullmatch(str(ds.get("catalog"))), f"{config_path}: bad catalog {ds.get('catalog')!r}"
            assert (ds.get("draws") or {}).get("manifest_sha256") in PINNED_MANIFESTS, \
                f"{config_path}: a release config reads draws no release pins"
        else:
            assert ds.get("catalog") in VALID_CATALOGS, f"{config_path}: bad catalog {ds.get('catalog')!r}"
        assert ma.get("type") in VALID_ADAPTERS, f"{config_path}: bad adapter {ma.get('type')!r}"
        worker = f"{ma['type']}:{ma.get('worker')}"
        arm = (ma.get("options") or {}).get("arm")
        policy = next(EXPECTED_PROVENANCE[key] for key in (f"{worker}:{arm}", worker, ma["type"])
                      if key in EXPECTED_PROVENANCE)
        # srbf picking a method's answer among its candidates (`selection`) is a maintainer choice (docs/fairness.md).
        expected = "harness_tuned" if in_panels or ma.get("selection") else policy
        assert ma.get("config_provenance") == expected, \
            f"{config_path}: config_provenance {ma.get('config_provenance')!r} does not match the " \
            f"policy label {expected!r} for adapter {ma['type']!r}" \
            + (" (panels/ arms are harness_tuned by definition)" if in_panels else "") \
            + (" (srbf's own `selection` makes a config harness_tuned)" if ma.get("selection") else "")
        sampling = ds.get("sampling", {})
        assert {"n_support", "n_validation", "problems_per_expression"} <= set(sampling), \
            f"{config_path}: sampling missing keys ({sorted(sampling)})"
        assert not _has_sweep(resolved), f"{config_path}: unresolved !sweep after expansion"
        output = run.get("runner", {}).get("output")
        assert isinstance(output, str) and output.endswith(".pkl"), f"{config_path}: bad output {output!r}"
