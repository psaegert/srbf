"""The version of a package as the code that runs declares it.

A package run from a source checkout (on ``PYTHONPATH``, or an editable install whose metadata predates the
checkout's last version bump) declares its version in the ``pyproject.toml`` of that checkout; the installed
metadata, where there is any, may name another version or none. A package installed from a wheel has no checkout
around it and its metadata is the version. Neither: ``"unknown"``, never a stale literal.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

UNKNOWN = "unknown"


def checkout_version(module_file: str | Path | None, project: str) -> str | None:
    """The ``[project] version`` of the ``pyproject.toml`` of the checkout ``module_file`` sits in, when that file
    names ``project`` (``symbolic-data`` and ``symbolic_data`` count as one name); None outside such a checkout."""
    if not module_file:
        return None
    want = project.replace("_", "-").lower()
    for parent in Path(module_file).resolve().parents:
        candidate = parent / "pyproject.toml"
        if not candidate.is_file():
            continue
        try:
            meta = tomllib.loads(candidate.read_text(encoding="utf-8")).get("project") or {}
        except (OSError, tomllib.TOMLDecodeError):
            return None
        name = str(meta.get("name", "")).replace("_", "-").lower()
        version = meta.get("version")
        return str(version) if name == want and isinstance(version, str) and version else None
    return None


def package_version(module_file: str | Path | None, project: str) -> str:
    """The version of the code that runs: its checkout's declared version, else the installed metadata's, else
    :data:`UNKNOWN`."""
    from importlib import metadata

    declared = checkout_version(module_file, project)
    if declared is not None:
        return declared
    try:
        return metadata.version(project.replace("_", "-"))
    except metadata.PackageNotFoundError:
        return UNKNOWN


__all__ = ["UNKNOWN", "checkout_version", "package_version"]
