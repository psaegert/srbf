"""Write the lock of a built environment: every installed distribution as an exact `name==version` pin.

    PREFIX/bin/python scripts/envs/freeze_lock.py OUT [--source NAME ...] [--header TEXT]

Run it with the environment's own interpreter, once the environment is built and its smoke passes; the file it writes
is what the environment's build script installs from then on (with --no-deps) and checks with check_lock.py.

A distribution installed from a checkout, a URL or in editable mode is not a PyPI pin: name it with `--source` (srbf
itself, E2E's or NeSymReS's clone, which their build installs at a pinned commit), or the script stops and names it.
pip is left out: every build installs its own pinned pip first. setuptools and wheel are pinned like any package when
they are installed: a virtual environment of Python 3.12 or newer comes without them, so an installed one was asked
for by a package (torch requires setuptools) and the environment needs it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import importlib.metadata as metadata
except ImportError:  # Python 3.7: the backport
    import importlib_metadata as metadata  # type: ignore[no-redef]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_lock import normalize  # noqa: E402

#: Left out of every lock: the build installs its own pinned pip.
LEFT_OUT = {"pip"}


def not_from_pypi(dist: metadata.Distribution) -> str | None:
    """Why a distribution is not a PyPI install (PEP 610's direct_url.json), or None."""
    raw = dist.read_text("direct_url.json")
    if not raw:
        return None
    info = json.loads(raw)
    if info.get("dir_info", {}).get("editable"):
        return "editable"
    if "vcs_info" in info:
        return f"{info['vcs_info'].get('vcs', 'vcs')} {info.get('url', '')}"
    return info.get("url", "a direct URL")


def freeze(sources: set[str]) -> tuple[list[str], list[str]]:
    pins, problems = {}, []
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if not name:
            continue
        key = normalize(name)
        if key in LEFT_OUT or key in sources:
            continue
        why = not_from_pypi(dist)
        if why:
            problems.append(f"{key}: installed from {why}; name it with --source or install it from PyPI")
            continue
        pins[key] = f"{key}=={dist.version}"
    missing = sorted(sources - {normalize(d.metadata["Name"]) for d in metadata.distributions() if d.metadata["Name"]})
    problems += [f"{name}: named with --source, but not installed" for name in missing]
    return [pins[k] for k in sorted(pins)], problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", action="append", default=[], metavar="NAME")
    parser.add_argument("--header", default="", help="comment lines to put on top (the environment, its Python)")
    args = parser.parse_args(argv)
    lines, problems = freeze({normalize(name) for name in args.source})
    if problems:
        print("not frozen:", *problems, sep="\n  ", file=sys.stderr)
        return 1
    header = [f"# {line}".rstrip() for line in args.header.splitlines()]
    py = ".".join(map(str, sys.version_info[:3]))
    header.append(f"# Python {py}; written by scripts/envs/freeze_lock.py; installed with --no-deps")
    args.out.write_text("\n".join(header + lines) + "\n")
    print(f"{args.out}: {len(lines)} packages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
