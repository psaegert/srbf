"""A3: run provenance hashes the DATA CATALOG.

Before 0.5.4, `_resolve_inputs` branched on the removed pre-0.5 `benchmark_path`/`dataset`/
`skeleton_list` keys, so the catalog was never hashed and dataset provenance silently captured
nothing. A local catalog artifact must now be hashed; a bare NAME/HF ref is captured verbatim by
`config_sha` (no dead keys).
"""
import pytest
import yaml

from srbf.provenance import _resolve_inputs, collect_provenance, format_provenance
from srbf import releases
from srbf.releases import PROTOCOL_DEV


def _write_cfg(tmp_path, data_source):
    cfg = {"run": {"data_source": data_source, "model_adapter": {}, "runner": {}}}
    path = tmp_path / "run.yaml"
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle)
    return str(path)


def test_local_catalog_file_is_hashed(tmp_path):
    catf = tmp_path / "cat.yaml"
    catf.write_text("metadata:\n  name: t\n  version: 1\nexpressions: {}\n", encoding="utf-8")
    files = _resolve_inputs(_write_cfg(tmp_path, {"catalog": str(catf)}), None)
    assert files.get("catalog") == str(catf)


def test_local_catalog_dir_hashes_its_index(tmp_path):
    catdir = tmp_path / "saved"
    catdir.mkdir()
    (catdir / "catalog.yaml").write_text("metadata: {name: t, version: 1}\n", encoding="utf-8")
    files = _resolve_inputs(_write_cfg(tmp_path, {"catalog": str(catdir)}), None)
    assert files.get("catalog/catalog.yaml") == str(catdir / "catalog.yaml")


def test_name_catalog_adds_no_file_and_no_dead_keys(tmp_path):
    # A bare NAME (HF ref) has no local artifact -> captured by config_sha; no old-schema keys appear.
    files = _resolve_inputs(_write_cfg(tmp_path, {"catalog": "v23-val"}), None)
    assert "catalog" not in files
    assert not any(k.split("/")[0] in {"benchmark", "dataset_cfg", "skeleton_list_pin"} for k in files)


def test_git_provenance_finds_the_checkout_by_walking_up():
    """A fixed parents[N] pointed ABOVE the checkout and every __meta__['git'] came out empty."""
    from srbf.provenance import git_provenance, repo_root
    import srbf
    root = repo_root(srbf.__file__)
    assert root is not None and (root / ".git").exists()
    g = git_provenance()
    assert g["installed_from_checkout"] and len(g["commit"]) == 40 and g["branch"]
    assert repo_root("/") is None


def test_without_git_the_commit_is_read_from_head_and_the_state_is_unknown(monkeypatch, tmp_path):
    """A compute node without git recorded commit '' and dirty False for every run: the code that ran was not named,
    and "clean" was a guess. Without git, the commit and branch come from the checkout's files, the dirty state is
    None and the reason is recorded."""
    from srbf.provenance import format_provenance, git_provenance, repo_root
    import srbf
    root = repo_root(srbf.__file__)
    with_git = git_provenance(root)
    assert with_git["git_error"] is None
    monkeypatch.setenv("PATH", str(tmp_path))          # an empty directory: no git binary to find
    g = git_provenance(root)
    assert (g["commit"], g["branch"]) == (with_git["commit"], with_git["branch"]) and len(g["commit"]) == 40
    assert g["dirty"] is None and g["tracked_diff_sha"] is None and g["worktree_fingerprint"] is None
    assert g["n_dirty_or_untracked"] is None
    assert g["git_error"].startswith("git could not run (FileNotFoundError")
    assert "state unknown: git could not run" in format_provenance({"git": g})


_SHA = "0123456789abcdef0123456789abcdef01234567"


def _checkout(tmp_path, layout):
    """A checkout's git files without git: HEAD on a branch whose ref is a loose file or a packed-refs line, a
    detached HEAD, or a worktree whose .git file names its git directory and that one the shared refs."""
    root, git = tmp_path / "repo", tmp_path / "repo" / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/feat/x\n")
    if layout == "loose":
        (git / "refs" / "heads" / "feat").mkdir()
        (git / "refs" / "heads" / "feat" / "x").write_text(_SHA + "\n")
    elif layout == "packed":
        (git / "packed-refs").write_text(f"# pack-refs with: peeled fully-peeled sorted\n{'f' * 40} refs/heads/main\n"
                                         f"{_SHA} refs/heads/feat/x\n^{'e' * 40}\n")
    elif layout == "detached":
        (git / "HEAD").write_text(_SHA + "\n")
    elif layout == "worktree":
        (git / "packed-refs").write_text(f"{_SHA} refs/heads/feat/x\n")
        (git / "HEAD").write_text("ref: refs/heads/main\n")
        wt_git = git / "worktrees" / "wt"
        wt_git.mkdir(parents=True)
        (wt_git / "HEAD").write_text("ref: refs/heads/feat/x\n")
        (wt_git / "commondir").write_text("../..\n")
        root = tmp_path / "wt"
        root.mkdir()
        (root / ".git").write_text(f"gitdir: {wt_git}\n")
    return root


@pytest.mark.parametrize("layout,branch", [("loose", "feat/x"), ("packed", "feat/x"), ("detached", "HEAD"),
                                           ("worktree", "feat/x")])
def test_head_is_read_from_the_checkout_files(monkeypatch, tmp_path, layout, branch):
    from srbf.provenance import git_provenance
    root = _checkout(tmp_path, layout)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    g = git_provenance(root)
    assert (g["commit"], g["branch"], g["dirty"]) == (_SHA, branch, None) and g["git_error"]


def test_a_head_that_cannot_be_read_records_no_commit_and_says_why(monkeypatch, tmp_path):
    from srbf.provenance import git_provenance
    root = _checkout(tmp_path, "loose")
    (root / ".git" / "refs" / "heads" / "feat" / "x").unlink()
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    g = git_provenance(root)
    assert g["commit"] is None and g["dirty"] is None and "HEAD could not be read" in g["git_error"]


def test_model_weights_are_hashed_whichever_format(tmp_path):
    mdir = tmp_path / "ckpt"
    mdir.mkdir()
    (mdir / "model.safetensors").write_bytes(b"x")
    (mdir / "tokenizer.yaml").write_text("a: 1\n")
    cfg = {"run": {"data_source": {"catalog": "v23-val"}, "model_adapter": {"model_path": str(mdir)}, "runner": {}}}
    path = tmp_path / "run.yaml"
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle)
    files = _resolve_inputs(str(path), None)
    assert files["model/model.safetensors"] == str(mdir / "model.safetensors")
    assert "model/state_dict.pt" not in files
    assert files["model/tokenizer.yaml"] == str(mdir / "tokenizer.yaml")


def _saved_catalog(path, name):
    import numpy as np
    from symbolic_data import Problem, ProblemSource

    x = np.arange(8, dtype=np.float64).reshape(8, 1)
    problem = Problem(x_support=x, y_support=x.copy(), y_support_noisy=x.copy(), x_validation=x[:2], y_validation=x[:2].copy(),
                      y_validation_noisy=x[:2].copy(), skeleton=["x1"], expression=["x1"], constants=[], variables=["x1"],
                      complexity=1, eq_id=f"{name}-1")
    ProblemSource({"problems": [problem.to_dict()]}).to_catalog(name=name).save(path)
    return path


def test_every_experiment_records_the_hash_of_its_own_inputs(tmp_path, monkeypatch):
    """A config of one experiment per catalog: each result file records the catalog IT read, not the first
    experiment's (the 2026-12-01 smoke test found ai-descartes-real-data's hash in every file of 179 catalogs)."""
    import pickle

    from srbf import config as run_config
    from srbf.__main__ import main

    class _Fake:
        def evaluate_sample(self, sample):
            return {**sample.clone_metadata(), "prediction_success": True}

    monkeypatch.setattr(run_config, "build_model_adapter", lambda cfg: _Fake())
    catalogs = {name: _saved_catalog(tmp_path / f"{name}.npz", name) for name in ("first", "second")}
    cfg = {"experiments": {name: {"data_source": {"catalog": str(path)},
                                  "model_adapter": {"type": "flash_ansr_worker", "simplipy_engine": "acj-4-llm_0.15"},
                                  "runner": {"output": str(tmp_path / "out" / name / "run.pkl"), "candidates": False}}
                           for name, path in catalogs.items()}}
    path = tmp_path / "runs.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert _resolve_inputs(str(path), None) == {}                # several experiments, none named: no single inputs
    main(["run", "-c", str(path)])
    for name, catalog in catalogs.items():
        with open(tmp_path / "out" / name / "run.pkl", "rb") as fh:
            meta = pickle.load(fh)["__meta__"]
        assert meta["experiment"] == name and meta["inputs"]["catalog"]["path"] == str(catalog), name


def test_every_run_records_the_protocol_it_ran_under(monkeypatch):
    """A run records the protocol's dev id, and its public id once that dev is published: only those runs' results are
    published."""
    monkeypatch.setattr(releases, "PROTOCOLS", {})
    prov = collect_provenance()
    assert prov["protocol_dev"] == PROTOCOL_DEV
    assert prov["protocol"] is None and "not published" in format_provenance(prov)
    public = f"{releases.dev_key(PROTOCOL_DEV)[0]}.1"
    monkeypatch.setattr(releases, "PROTOCOLS", {public: PROTOCOL_DEV})
    prov = collect_provenance()
    assert prov["protocol"] == public and f"(Protocol {public})" in format_provenance(prov)


def test_the_system_names_the_processor(tmp_path, monkeypatch):
    from srbf.provenance import cpu_model, system_provenance

    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD EPYC 7513 32-Core Processor\n\n"
                       "processor\t: 1\nmodel name\t: AMD EPYC 7513 32-Core Processor\n")
    assert cpu_model(str(cpuinfo)) == "AMD EPYC 7513 32-Core Processor"
    monkeypatch.setattr("platform.processor", lambda: "")
    assert cpu_model(str(tmp_path / "missing")) is None              # no /proc and no name: None, not a guess
    assert "cpu_model" in system_provenance()
