"""Run provenance: pin every evaluation result to its code, inputs, and system.

`collect_provenance(config)` gathers:
  - CODE   : git commit + branch + dirty flag + hash of the uncommitted tracked diff
             (captures a frozen-but-dirty src exactly) + a fingerprint of the dirty/untracked
             file list. Where git cannot run (a compute node without git), the commit and branch are
             read from the checkout's files, the dirty state is None (unknown) and ``git_error`` says why.
  - INPUTS : the result-affecting files NOT covered by the commit (model weights/state_dict.pt,
             tokenizer, benchmark / dataset files) - sha256, streamed and cached by size+mtime.
  - SYSTEM : hostname, platform, GPU (name/driver/CUDA), CPU count.
  - ENV    : python / torch / numpy / scipy versions.
  - PROTOCOL: the benchmark protocol's dev id the run ran under (``protocol_dev``, :data:`srbf.releases.PROTOCOL_DEV`)
             and its public id, None until that dev is published (:func:`srbf.releases.public_protocol`).

The dict is printed at run start and embedded into each result pickle under the reserved
`__meta__` key (a non-list value; `ResultStore.save` injects it, resume strips it, and
`filter_payload` passes non-list keys through untouched, so downstream readers are unaffected).
"""
from __future__ import annotations

import hashlib
import re
import sys
import json
import os
import platform
import socket
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from srbf.paths import load_config
from srbf.paths import substitute_root_path

META_KEY = "__meta__"


def repo_root(start: str | Path) -> Path | None:
    """The git checkout containing ``start`` (a module file or directory), or None for a wheel install.

    Walks UP until a ``.git`` entry appears rather than counting a fixed number of parents, so the
    checkout is found wherever the module sits inside it; a fixed count can point outside the
    checkout and leave ``__meta__['git']`` empty."""
    p = Path(start).resolve()
    if p.is_file():
        p = p.parent
    for candidate in (p, *p.parents):
        if candidate.name in ("site-packages", "dist-packages"):
            return None          # an installed package: a checkout further up holds the environment, not its code
        if (candidate / ".git").exists():
            return candidate
    return None


_REPO = repo_root(__file__)
_CACHE = (_REPO if _REPO is not None else Path(__file__).resolve().parent) / ".provenance_cache"


def _git(root: Path, *args: str) -> str:
    """git's output in ``root``. Raises when git cannot answer: OSError (no git binary),
    subprocess.TimeoutExpired, or RuntimeError (git exited with an error)."""
    out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=15)
    if out.returncode != 0:
        raise RuntimeError(f"git {args[0]} exited {out.returncode}: {out.stderr.strip()[:200]}")
    return out.stdout.strip()


_COMMIT = re.compile(r"[0-9a-f]{40}([0-9a-f]{24})?")     # SHA-1, or SHA-256 object names


def head_from_files(root: Path) -> tuple[str, str]:
    """The commit and branch of a checkout's HEAD, read from its files without git, as ``git rev-parse HEAD``
    and ``git rev-parse --abbrev-ref HEAD`` name them (the branch is ``HEAD`` when detached).

    ``.git`` is a directory, or a file ``gitdir: <path>`` (a worktree) whose ``commondir`` names the
    directory holding the shared refs. HEAD holds a commit (detached) or ``ref: refs/heads/<name>``, found
    as a loose ref file or a line of ``packed-refs``. Raises OSError or ValueError when HEAD cannot be read."""
    dot = root / ".git"
    git_dir = dot
    if dot.is_file():
        text = dot.read_text(encoding="utf-8").strip()
        if not text.startswith("gitdir:"):
            raise ValueError(f"{dot} does not name a git directory")
        git_dir = Path(text.split(":", 1)[1].strip())
        git_dir = git_dir if git_dir.is_absolute() else (root / git_dir).resolve()
    common = git_dir
    if (git_dir / "commondir").is_file():
        named = Path((git_dir / "commondir").read_text(encoding="utf-8").strip())
        common = named if named.is_absolute() else (git_dir / named).resolve()
    head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    branch, commit = "HEAD", head
    if head.startswith("ref:"):
        ref = head.split(":", 1)[1].strip()
        branch, commit = ref.removeprefix("refs/heads/"), ""
        for base in (git_dir, common):
            if (base / ref).is_file():
                commit = (base / ref).read_text(encoding="utf-8").strip()
                break
        else:
            packed = common / "packed-refs"
            lines = packed.read_text(encoding="utf-8").splitlines() if packed.is_file() else []
            commit = next((line.split(" ", 1)[0] for line in lines
                           if line[:1] not in ("#", "^") and line.split(" ", 1)[-1].strip() == ref), "")
    if not _COMMIT.fullmatch(commit):
        raise ValueError(f"HEAD of {root} does not resolve to a commit ({head!r})")
    return commit, branch


def git_provenance(root: Path | None = None) -> dict:
    """Commit / branch / dirty-state of a checkout (default: srbf's own). A package without a git
    checkout (a wheel) reports ``installed_from_checkout: False`` and empty strings, never a guess.

    Where git cannot run in the checkout (no git binary, as on some compute nodes), the commit and branch
    are read from its files (:func:`head_from_files`) and what only git can tell (the dirty state, the
    diff) is None, not clean; ``git_error`` says why. It is None when git answered."""
    if root is None:
        root = _REPO
    if root is None:
        return {"installed_from_checkout": False, "root": None, "commit": "", "branch": "", "dirty": False,
                "tracked_diff_sha": None, "worktree_fingerprint": None, "n_dirty_or_untracked": 0, "git_error": None}
    try:
        commit = _git(root, "rev-parse", "HEAD")
        branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
        porcelain = _git(root, "status", "--porcelain")
        diff = _git(root, "diff", "HEAD") if porcelain else ""
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        reason = f"git could not run ({type(exc).__name__}: {exc})"
        try:
            commit, branch = head_from_files(root)
        except (OSError, ValueError) as unread:
            commit, branch = None, None
            reason += f"; HEAD could not be read ({type(unread).__name__}: {unread})"
        return {"installed_from_checkout": True, "root": str(root), "commit": commit, "branch": branch,
                "dirty": None, "tracked_diff_sha": None, "worktree_fingerprint": None,
                "n_dirty_or_untracked": None, "git_error": reason}
    dirty = bool(porcelain)
    return {
        "installed_from_checkout": True,
        "root": str(root),
        "commit": commit,
        "branch": branch,
        "dirty": dirty,
        "tracked_diff_sha": hashlib.sha256(diff.encode()).hexdigest()[:16] if dirty else None,
        "worktree_fingerprint": hashlib.sha256(porcelain.encode()).hexdigest()[:16] if dirty else None,
        "n_dirty_or_untracked": len(porcelain.splitlines()) if porcelain else 0,
        "git_error": None,
    }


def _module_git_provenance(module_name: str) -> dict | None:
    """git_provenance for another installed package's checkout (editable install), else None. Located without
    importing it, so recording a package that a run does not use never loads it."""
    import importlib.util
    try:
        spec = importlib.util.find_spec(module_name)
    except Exception:
        return None
    file = spec.origin if spec is not None else None
    if not file:
        return None
    root = repo_root(file)
    if root is None:             # a wheel: no commit to name (git_provenance(None) would name srbf's own checkout)
        return {"installed_from_checkout": False, "root": None, "commit": "", "branch": "", "dirty": False,
                "tracked_diff_sha": None, "worktree_fingerprint": None, "n_dirty_or_untracked": 0, "git_error": None}
    return git_provenance(root)


def hash_file(path: str | Path) -> dict | None:
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    st = p.stat()
    key = hashlib.sha256(f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()
    side = _CACHE / f"{key}.json"
    if side.exists():
        try:
            return json.loads(side.read_text())
        except Exception:
            pass
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    rec = {"path": str(p), "size": st.st_size, "sha256": h.hexdigest()}
    try:
        _CACHE.mkdir(exist_ok=True)
        side.write_text(json.dumps(rec))
    except Exception:
        pass
    return rec


def _resolve_inputs(config_path: str, experiment: str | None) -> dict[str, str]:
    """The input files of ``experiment`` of a config file, or of its one run when it names no experiments. A config of
    several experiments read without a name has no single set of inputs: none (every run records its own,
    :func:`run_inputs`)."""
    cfg = load_config(config_path)
    exps = cfg.get("experiments") if isinstance(cfg, dict) else None
    if exps:
        if experiment is None and len(exps) != 1:
            return {}
        item = exps.get(experiment) if experiment else next(iter(exps.values()))
    else:
        item = cfg
    run = item.get("run", item) if isinstance(item, dict) else {}
    return _run_input_files(run)


def run_inputs(run: Any) -> dict[str, dict | None]:
    """The hashed input files of one resolved run section (``run:`` of a run config, as srbf.benchmark resolves it for
    every experiment and sweep point): its model's weights and files, and its local data catalog."""
    return {name: hash_file(path) for name, path in _run_input_files(run).items()}


#: The runner's settings that do not say what a row holds: where the results are kept, how often they are saved, and how
#: many of the catalog's problems are run (a run may go on with a larger limit).
_NOT_IN_A_ROW = ("output", "save_every", "resume", "limit")


def run_settings(run: Any) -> dict[str, Any]:
    """What a resolved run section (its experiment selected, its sweeps resolved) asks for, as plain JSON data: all of
    it but what no row depends on (:data:`_NOT_IN_A_ROW`)."""
    settings = json.loads(json.dumps(run, default=str))
    if isinstance(settings.get("runner"), dict):
        settings["runner"] = {key: value for key, value in settings["runner"].items() if key not in _NOT_IN_A_ROW}
    return settings


def run_record(settings: Any, labels: Any = None) -> dict[str, Any]:
    """The run itself, as a result file records it: its ``settings`` (:func:`run_settings`), its values on the config's
    ``sweep`` axes, and the ``sha256`` of the two. It is the same however the config file spells the run: comments, the
    other experiments, further rungs and the name of the file do not enter it, and another rung is another run."""
    sweep = json.loads(json.dumps({key: value for key, value in (labels or {}).items() if key != "experiment"}, default=str))
    text = json.dumps({"settings": settings, "sweep": sweep}, sort_keys=True)
    return {"settings": settings, "sweep": sweep, "sha256": hashlib.sha256(text.encode()).hexdigest()}


def run_changes(before: Any, now: Any, most: int = 5) -> str:
    """The settings and sweep values in which two runs differ (:func:`run_record`), each as ``name: before -> now``; ""
    where one of the two records none."""
    def flat(node: Any, name: str) -> dict[str, Any]:
        if isinstance(node, dict) and node:
            return {key: value for part, below in node.items()
                    for key, value in flat(below, f"{name}.{part}" if name else str(part)).items()}
        return {name: node}

    if not (isinstance(before, dict) and isinstance(now, dict)) or not ("settings" in before and "settings" in now):
        return ""
    old, new = ({**flat(run["settings"], ""), **flat(run["sweep"], "sweep")} for run in (before, now))
    absent = object()
    lines = [f"{name}: {'not set' if old.get(name, absent) is absent else repr(old[name])} -> "
             f"{'not set' if new.get(name, absent) is absent else repr(new[name])}"
             for name in sorted(old.keys() | new.keys()) if old.get(name, absent) != new.get(name, absent)]
    return ", ".join([*lines[:most], *([f"and {len(lines) - most} more"] if len(lines) > most else [])])


def _run_input_files(run: Any) -> dict[str, str]:
    """{name: path} of the result-affecting files a run section names."""
    run = run if isinstance(run, dict) else dict(run or {})
    files: dict[str, str] = {}
    mp = run.get("model_adapter", {}).get("model_path")
    if mp:
        mpr = Path(substitute_root_path(mp))
        # v25 checkpoints carry model.safetensors; the pre-v24 ones state_dict.pt. Hash whichever
        # exists (both if both do), and record a MISSING weights file explicitly rather than nothing.
        weight_files = [w for w in ("model.safetensors", "state_dict.pt") if (mpr / w).exists()]
        for w in weight_files or ["model.safetensors"]:
            files[f"model/{w}"] = str(mpr / w)
        for extra in ("config.yaml", "model.yaml", "train.yaml", "tokenizer.yaml", "tokenizer.json"):
            if (mpr / extra).exists():
                files[f"model/{extra}"] = str(mpr / extra)
    ds = run.get("data_source", {})
    # Hash the data catalog when it is a LOCAL artifact (a saved catalog file or directory), so a
    # pinned local catalog's CONTENT is provenance-verifiable. A bare NAME[@version] (an HF ref) or an
    # inline dict is already captured verbatim by `config_sha` (the whole config -- including
    # `data_source.catalog` -- is hashed in collect_provenance), and an HF ref's content is externally
    # pinned by the manifest sha. (The pre-0.5 benchmark_path/dataset/skeleton_list keys are gone.)
    catalog = ds.get("catalog")
    if isinstance(catalog, str):
        catalog_path = Path(substitute_root_path(catalog))
        if catalog_path.is_file():
            files["catalog"] = str(catalog_path)
        elif catalog_path.is_dir():
            for fname in ("catalog.yaml", "catalog.npz"):
                if (catalog_path / fname).is_file():
                    files[f"catalog/{fname}"] = str(catalog_path / fname)
    return files


def cpu_model(cpuinfo: str = "/proc/cpuinfo") -> str | None:
    """The processor's model name (Linux's ``/proc/cpuinfo``, else what :func:`platform.processor` says; None when
    neither names it). The libraries a method calls can pick their kernels by processor, so it can decide answers."""
    try:
        with open(cpuinfo) as handle:
            for line in handle:
                key, _, value = line.partition(":")
                if key.strip() == "model name" and value.strip():
                    return value.strip()
    except OSError:
        pass
    return platform.processor() or None


def system_provenance() -> dict:
    info: dict[str, Any] = {"hostname": socket.gethostname(), "platform": platform.platform(),
                            "cpu_count": os.cpu_count(), "cpu_model": cpu_model()}
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15).stdout.strip().splitlines()
        info["gpu"] = out[0].strip() if out else None
        info["n_gpu"] = len(out)
    except Exception:
        info["gpu"] = None
    return info


#: The packages whose code srbf runs from source checkouts as often as from wheels: their version is the one their
#: checkout declares (srbf._version), and their checkout's commit is recorded next to srbf's own. A method's own
#: packages are not srbf's: a worker reports them in its ``info`` (``__meta__['worker']``).
_CHECKOUT_PACKAGES = ("simplipy", "symbolic_data", "srbf")


def env_provenance() -> dict:
    """The versions in srbf's own process, from the modules themselves. A package run from a source checkout has the
    version its checkout declares (pyproject.toml), whatever a stale install's metadata or the package's own fallback
    says ("0.0.0+unknown"); "unknown" where nothing declares one (srbf._version). A method run as a worker reports its
    own packages in its ``info``."""
    import importlib

    from srbf._version import UNKNOWN, checkout_version
    out: dict[str, str | None] = {}
    for mod in ("torch", "numpy", "scipy", "simplipy", "symbolic_data", "srbf"):
        try:
            module = sys.modules.get(mod) or importlib.import_module(mod)
            declared = checkout_version(getattr(module, "__file__", None), mod) if mod in _CHECKOUT_PACKAGES else None
            out[mod] = declared or str(getattr(module, "__version__", None) or UNKNOWN)
        except Exception:
            out[mod] = "?"
    out["python"] = sys.version.split()[0]
    try:
        import torch
        out["cuda"] = torch.version.cuda
    except Exception:
        out["cuda"] = None
    return out


def _config_text(config_path: str) -> str | None:
    """The config file's text, so a result file names its configuration in full and not only by hash; None when the
    file cannot be read."""
    try:
        return Path(config_path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def collect_provenance(config_path: str | None = None, experiment: str | None = None, *, run: Any = None) -> dict:
    """Gather the run provenance dict (git, system, env, and hashed config/input files). The input files are those of
    ``run`` (a resolved run section) when given, else of ``experiment`` of the config file (:func:`_resolve_inputs`)."""
    from srbf.releases import PROTOCOL_DEV, public_protocol

    prov: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "experiment": experiment,
        # what a published result must name: results are published only for runs under a published protocol
        "protocol_dev": PROTOCOL_DEV,
        "protocol": public_protocol(PROTOCOL_DEV),
        "git": git_provenance(),
        # The data layer's and the simplifier's commits, whenever they run from a checkout (None from a wheel)
        "git_symbolic_data": _module_git_provenance("symbolic_data"),
        "git_simplipy": _module_git_provenance("simplipy"),
        "system": system_provenance(),
        "env": env_provenance(),
        "inputs": {},
    }
    if config_path:
        prov["config"] = config_path
        prov["config_sha"] = (hash_file(config_path) or {}).get("sha256")
        prov["config_text"] = _config_text(config_path)
        if run is None:
            for name, path in _resolve_inputs(config_path, experiment).items():
                prov["inputs"][name] = hash_file(path)
    if run is not None:
        prov["inputs"] = run_inputs(run)
    return prov


def format_provenance(prov: dict) -> str:
    """Render a provenance dict as the multi-line human-readable banner printed at run start."""
    g, s, e = prov.get("git", {}), prov.get("system", {}), prov.get("env", {})
    lines = ["-" * 78, f"PROVENANCE  {prov.get('timestamp', '')}"]
    if g.get("git_error"):
        git_state = f"state unknown: {g['git_error']}"
    else:
        git_state = (f"DIRTY tracked_diff={g.get('tracked_diff_sha')} wt_fp={g.get('worktree_fingerprint')} "
                     f"({g.get('n_dirty_or_untracked')} files)") if g.get("dirty") else "clean"
    lines.append(f"  git    : {str(g.get('commit'))[:12]} ({g.get('branch')}) {git_state}")
    if prov.get("protocol_dev"):
        public = prov.get("protocol")
        lines.append(f"  protocol: {prov['protocol_dev']} "
                     + (f"(Protocol {public})" if public else "(not published: its results are not either)"))
    if prov.get("ranking") is not None:
        lines.append(f"  ranking: {prov['ranking']}")
    lines.append(f"  system : {s.get('hostname')} | {s.get('gpu')} | {s.get('platform')} | {s.get('cpu_count')} cpu")
    lines.append(f"  env    : python {e.get('python')}  torch {e.get('torch')}  cuda {e.get('cuda')}  "
                 f"numpy {e.get('numpy')}  scipy {e.get('scipy')}")
    if prov.get("config"):
        lines.append(f"  config : {prov['config']}  sha={str(prov.get('config_sha'))[:16]}")
    for name, rec in prov.get("inputs", {}).items():
        if rec is None:
            lines.append(f"  input  : {name:<22} MISSING")
        else:
            lines.append(f"  input  : {name:<22} {rec['sha256'][:16]}  ({rec['size'] / 1e6:.1f} MB)")
    lines.append("-" * 78)
    return "\n".join(lines)


def emit_provenance(config_path: str | None = None, experiment: str | None = None) -> dict:
    """Collect the provenance dict, print its formatted banner, and return it."""
    prov = collect_provenance(config_path, experiment)
    print(format_provenance(prov), flush=True)
    return prov


__all__ = ["collect_provenance", "format_provenance", "emit_provenance", "run_changes", "run_inputs", "run_record",
           "run_settings", "META_KEY"]
