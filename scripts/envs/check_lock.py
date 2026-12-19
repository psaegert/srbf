"""Check that a built environment holds exactly the packages its lock file names, at the lock's versions.

    PREFIX/bin/python scripts/envs/check_lock.py LOCK [--source NAME ...] [--conda]

Run it with the environment's own interpreter. Every distribution installed in the environment must be in the lock
at the same version, and every package in the lock must be installed: a missing package, an extra one and a version
that differs each fail the check. `--source NAME` names a package installed from a pinned source checkout (srbf
itself, E2E's or NeSymReS's clone); it must be installed, at any version, and the lock does not list it. The
installers themselves (pip, setuptools, wheel) are not compared.

In a conda environment, `--conda` leaves the Python packages conda installed out of the check for extra packages: the
environment's explicit conda list covers them, and the build compares that list with the environment's own. Conda's
package records (PREFIX/conda-meta/*.json) name every file conda installed, the packages' metadata directories among
them. A package the lock pins is still checked, whoever installed it.
"""
from __future__ import annotations

import argparse
import json
try:
    import importlib.metadata as metadata
except ImportError:  # Python 3.7 (the DSO environment): the backport its lock pins
    import importlib_metadata as metadata  # type: ignore[no-redef]
import re
import sys
from pathlib import Path

INSTALLERS = {"pip", "setuptools", "wheel"}


def normalize(name: str) -> str:
    """The package name as PyPI compares it (PEP 503)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def read_lock(path: Path) -> dict[str, str]:
    """`name==version` lines; comments, blank lines and `--` options (an index URL) are skipped."""
    pins: dict[str, str] = {}
    for number, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("--"):
            continue
        match = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*)(\[[^\]]*\])?==([^\s;]+)", line)
        if match is None:
            raise SystemExit(f"{path}:{number}: not an exact pin: {raw!r}")
        name = normalize(match.group(1))
        if name in pins:
            raise SystemExit(f"{path}:{number}: {name} is pinned twice")
        pins[name] = match.group(3)
    return pins


def installed() -> dict[str, str]:
    found: dict[str, str] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            found[normalize(name)] = dist.version
    return found


def conda_packages(prefix: Path) -> set[str]:
    """The Python packages conda installed in PREFIX: the metadata directories its package records list."""
    names = set()
    for record in sorted((prefix / "conda-meta").glob("*.json")):
        for path in json.loads(record.read_text()).get("files", []):
            for part in path.split("/"):
                if part.endswith((".dist-info", ".egg-info")):
                    names.add(normalize(part.rsplit(".", 1)[0].split("-")[0]))
                    break
    return names


def compare(pins: dict[str, str], have: dict[str, str], sources: set[str],
            covered: frozenset[str] | set[str] = frozenset()) -> list[str]:
    """What differs between the lock and the environment; `covered` names installed packages another list checks."""
    problems = []
    for name in sorted(sources):
        if name not in have:
            problems.append(f"{name}: installed from source, but not installed")
        if name in pins:
            problems.append(f"{name}: installed from source, but also pinned in the lock")
    for name, version in sorted(pins.items()):
        if name not in have:
            problems.append(f"{name}: locked at {version}, not installed")
        elif have[name] != version:
            problems.append(f"{name}: locked at {version}, installed {have[name]}")
    for name in sorted(set(have) - set(pins) - sources - INSTALLERS - set(covered)):
        problems.append(f"{name}: installed {have[name]}, not in the lock")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("lock", type=Path)
    parser.add_argument("--source", action="append", default=[], metavar="NAME")
    parser.add_argument("--conda", action="store_true", help="leave conda's own packages to the conda list check")
    args = parser.parse_args(argv)
    pins = read_lock(args.lock)
    if args.conda and not (Path(sys.prefix) / "conda-meta").is_dir():
        raise SystemExit(f"--conda: {sys.prefix} is not a conda environment (no conda-meta)")
    covered = conda_packages(Path(sys.prefix)) if args.conda else set()
    problems = compare(pins, installed(), {normalize(name) for name in args.source}, covered)
    if problems:
        print(f"the environment differs from {args.lock}:", *problems, sep="\n  ", file=sys.stderr)
        return 1
    print(f"the environment matches {args.lock}: {len(pins)} packages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
