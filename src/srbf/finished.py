"""Whether a finished result file is the run its config asks for now, found out without starting the method.

A run that continues a result file must be the run that wrote it (:data:`srbf.shards.RUN_IDENTITY`). A finished file
gets no new rows, but ``srbf run`` is about to call it the result of this config, so the same entries are compared
(:meth:`srbf.benchmark.Benchmark.check_finished`). What a worker reports about itself once it is up is read here from
where the worker takes it: the worker's script, the package list of its interpreter, and the checkpoint's files. An
interpreter is started to list its packages; no method is imported and no model is loaded.

The draws and the selection are not compared here: :meth:`srbf.benchmark.Benchmark.from_config` compares them when it
builds the source, for a finished file as for a partial one.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import yaml

from srbf.paths import substitute_root_path
from srbf.provenance import env_provenance, git_provenance, hash_file, run_inputs, run_record, run_settings
from srbf.shards import CATALOG_INPUTS, RUN_IDENTITY, _identity

#: The entries that the source's checks in ``Benchmark.from_config`` compare.
_COMPARED_WITH_THE_SOURCE = ("draws.sha256", "select.sha256")
#: The weights file of a checkpoint directory, by the names the shipped workers hash.
_WEIGHTS = ("model.safetensors", "state_dict.pt")
#: Lists a worker interpreter's packages as the worker runner does when it starts a worker (``_packages``).
_LIST_PACKAGES = ("import json, os, runpy, sys; path = sys.argv[1]; sys.path[0] = os.path.dirname(path); "
                  "print(json.dumps(runpy.run_path(path)['_packages']()))")


@functools.lru_cache(maxsize=None)
def _packages(python: str, env: tuple[tuple[str, str], ...], cwd: str | None) -> dict[str, str]:
    from srbf.subprocess_adapter import RUNNER_PATH, worker_environment

    listed = subprocess.run([python, "-c", _LIST_PACKAGES, str(RUNNER_PATH)], stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, check=True, timeout=120, cwd=cwd,
                            env=worker_environment(os.environ, dict(env)))
    return json.loads(listed.stdout)


def _installed(model_cfg: Mapping[str, Any]) -> tuple[str, dict[str, str] | Exception]:
    """The interpreter of a worker's ``model_adapter`` block, and the packages it has, or why it did not list them."""
    python = substitute_root_path(str(model_cfg.get("python") or sys.executable))
    env = tuple(sorted((str(k), substitute_root_path(str(v))) for k, v in (model_cfg.get("env") or {}).items()))
    cwd = substitute_root_path(str(model_cfg["cwd"])) if model_cfg.get("cwd") else None
    try:
        return python, _packages(python, env, cwd)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return python, exc


def _checkpoint(model_cfg: Mapping[str, Any]) -> tuple[Any, list[str]]:
    """Where a ``model_adapter`` block takes its checkpoint from, and the hashes of the weights that are there."""
    location = (model_cfg.get("options") or {}).get("model_path") or model_cfg.get("model_path")
    folder = Path(substitute_root_path(str(location))) if location else None
    files = [] if folder is None else [folder] if folder.is_file() else [folder / name for name in _WEIGHTS]
    return location, [found["sha256"] for found in map(hash_file, files) if found is not None]


def _version(packages: Mapping[str, str], name: str) -> str | None:
    """The version of the distribution ``name``, whichever way its name is spelled (``flash-ansr``, ``flash_ansr``)."""
    return next((version for key, version in packages.items() if key.lower().replace("-", "_") == name), None)


def _worker_script(model_cfg: Mapping[str, Any]) -> Path | None:
    """The worker script a ``model_adapter`` block runs; None when its method runs inside srbf. Raises LookupError where
    that cannot be told: a type that names a builder of another package, or a script that is not there."""
    from srbf.answer_path import WORKER_OF_TYPE
    from srbf.config import _ADAPTER_REGISTRY
    from srbf.subprocess_adapter import BUILTIN_WORKERS, resolve_worker

    declared = str(model_cfg.get("type")).lower()
    if declared not in _ADAPTER_REGISTRY:
        raise LookupError(f"model_adapter.type {model_cfg.get('type')!r} is built outside srbf")
    worker = str(model_cfg.get("worker")) if declared == "subprocess" else WORKER_OF_TYPE.get(declared)
    if worker is None:
        return None
    try:
        return resolve_worker(worker if worker in BUILTIN_WORKERS else substitute_root_path(worker))
    except ValueError as exc:
        raise LookupError(str(exc)) from exc


def _worker_now(model_cfg: Mapping[str, Any], recorded: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """What the worker of ``model_cfg`` would report of the ``worker`` entries of :data:`RUN_IDENTITY`, and the entries
    that cannot be told, each with the reason. ``recorded`` is what the worker that wrote the file reported: an entry it
    left out is one this worker does not report (its script is compared too)."""
    names = [path[1] for path in RUN_IDENTITY if path[0] == "worker"]
    try:
        script = _worker_script(model_cfg)
    except LookupError as exc:
        return {}, {name: str(exc) for name in names if recorded.get(name) is not None}
    if script is None:
        return {}, {}
    now: dict[str, Any] = {"worker_sha256": hashlib.sha256(script.read_bytes()).hexdigest()}
    unknown: dict[str, str] = {}

    packages = [name for name in ("simplipy", "flash_ansr") if recorded.get(name) is not None]
    if packages:
        python, installed = _installed(model_cfg)
        if isinstance(installed, Exception):
            unknown.update({name: f"{python} did not list its packages ({type(installed).__name__})" for name in packages})
        else:
            # A package list is compared with a package list: a worker may report a module's own ``__version__``.
            before = recorded.get("packages") or {}
            for name in packages:
                same = bool(before) and _version(before, name) == _version(installed, name)
                now[name] = recorded[name] if same else _version(installed, name)

    location, hashes = _checkpoint(model_cfg)
    if recorded.get("model_sha256") is not None:
        if hashes:
            now["model_sha256"] = recorded["model_sha256"] if recorded["model_sha256"] in hashes else hashes[0]
        else:
            unknown["model_sha256"] = f"no weights at {location}" if location else "the config names no model_path"
    if recorded.get("simplipy_engine") is not None:
        settings = Path(substitute_root_path(str(location))) / "model.yaml" if location else None
        if settings is not None and settings.is_file():
            engine = (yaml.safe_load(settings.read_text(encoding="utf-8")) or {}).get("simplipy_engine")
            now["simplipy_engine"] = None if engine is None else str(engine)
        else:
            unknown["simplipy_engine"] = f"no model.yaml at {location}"
    return now, unknown


def finished_identity(meta: Mapping[str, Any], recorded: Mapping[str, Any],
                      model_cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """The identity this run would record over a finished file whose ``__meta__`` is ``recorded``, from the run's
    provenance ``meta`` and its ``model_adapter`` block; and the entries that could not be found out, each with the
    reason. Those carry the recorded value."""
    before = _identity(recorded)
    worker, unknown = _worker_now(model_cfg, recorded.get("worker") or {})
    now = _identity({**meta, "worker": worker})
    unknown = {f"worker.{name}": reason for name, reason in unknown.items()}
    for name in CATALOG_INPUTS:
        key = f"inputs.{name}.sha256"
        if before[key] is not None and now[key] is None:
            unknown[key] = "the catalog is not on this machine"
    for key in [*_COMPARED_WITH_THE_SOURCE, *unknown]:
        now[key] = before[key]
    return now, unknown


@functools.lru_cache(maxsize=None)
def _code() -> dict[str, Any]:
    from srbf.releases import PROTOCOL_DEV

    return {"env": env_provenance(), "git": git_provenance(), "protocol_dev": PROTOCOL_DEV}


def unit_stamp(config: "str | Path | Mapping[str, Any]", experiment: str, **labels: Any) -> str:
    """A digest of what the result of a unit is made with, as far as it is known without starting its method: srbf's
    code with its uncommitted changes, the libraries, the protocol, the run itself (:func:`srbf.provenance.run_record`),
    its catalog and its weights, the worker's script and the packages of its interpreter. The unit is the run of
    ``experiment`` with these values on the config's sweep axes (``ladder=64``); what else the config file holds does
    not enter. The ladder scripts keep the stamp in a finished unit's marker (:func:`is_done`)."""
    from srbf.config import extract_run_section, load_run_config, select_experiment
    from srbf.sweep import filter_matches, resolve_sweeps

    raw = load_run_config(config if isinstance(config, Mapping) else str(config))
    parts = []
    for resolved, found in resolve_sweeps(select_experiment(raw, experiment)):
        if not filter_matches(found, labels):
            continue
        run = extract_run_section(resolved)
        block = run.get("model_adapter") or {}
        worker: dict[str, Any] = {}
        try:
            script = _worker_script(block)
        except LookupError:
            script = None
        if script is not None:
            _, installed = _installed(block)
            listed = {} if isinstance(installed, Exception) else installed
            worker = {"worker_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
                      **{name: _version(listed, name) for name in ("simplipy", "flash_ansr")}}
        files = {name: entry and entry["sha256"] for name, entry in run_inputs(run).items()}
        parts.append([_identity({**_code(), "run": run_record(run_settings(run), found), "worker": worker}), files,
                      _checkpoint(block)[1]])
    if not parts:
        raise ValueError(f"the config has no run of experiment {experiment!r} with {labels}")
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def is_done(marker: Path, stamp: str) -> bool:
    """Whether a ladder script may pass over the unit of ``marker`` without a look at its result file: the marker was
    written under this ``stamp``. Any other marker sends the unit through ``srbf run``, which compares the finished file
    with the run (:meth:`srbf.benchmark.Benchmark.check_finished`) and stops, before any fit, where they differ. Such a
    marker stays as it is: it is the script's record of the time the unit took."""
    return marker.exists() and stamp in marker.read_text().split()


__all__ = ["finished_identity", "is_done", "unit_stamp"]
