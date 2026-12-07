"""Check that a release's renders hold every problem the release records, by problem type, each drawn once.

    python scripts/check_release_complete.py --release 2026-12 DIR [DIR ...]

Each ``DIR`` is one render (``manifest.json`` and ``<catalog>/repeat-<r>.npz``). The check refuses, exit code 1, unless:

* the renders are exactly the release's: its first render and every part (:mod:`srbf.releases`), each named by the
  SHA-256 of its manifest, each with the catalog and problem counts the release records;
* every draws file has the SHA-256 its manifest records;
* no problem (catalog, expression id) is drawn in two renders or twice in one, and no render holds a placeholder (a
  problem without a draw);
* each problem type has as many problems as the release records (``problem_types``), the four types of
  :data:`srbf.aggregate.PROBLEM_TYPES` and no other, read from each problem's ``problem_type`` in the draws.

Release 2026-12 was first published with its formula render alone, and every check made then (hashes, a second render
byte for byte) passed: none of them compared what was rendered with what the release holds, so 1,065 problems without
draws, all 314 of its measured problems among them, went unnoticed. This check compares the two.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from srbf.aggregate import PROBLEM_TYPES
from srbf.releases import RELEASES, Release


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(release: Release, roots: list[Path]) -> list[str]:
    """The release's gaps in ``roots``; an empty list when the renders are complete. Prints a table of the types."""
    gaps: list[str] = []
    expected = {release.manifest_sha256: ("the first render", release.catalogs, release.problems)}
    expected.update({p.manifest_sha256: (f"part {p.name}", p.catalogs, p.problems) for p in release.parts})
    seen: dict[str, Path] = {}
    drawn: collections.Counter[tuple[str, str]] = collections.Counter()
    types: collections.Counter[str] = collections.Counter()
    for root in roots:
        sha = _sha256(root / "manifest.json")
        if sha not in expected:
            gaps.append(f"{root}: its manifest ({sha[:12]}) is none of {release.name}'s renders")
            continue
        if sha in seen:
            gaps.append(f"{root}: the same render as {seen[sha]}")
            continue
        seen[sha] = root
        what, n_catalogs, n_problems = expected[sha]
        manifest: dict[str, Any] = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        catalogs = manifest["catalogs"]
        problems = sum(int(e["problems"]) for e in catalogs.values())
        if (len(catalogs), problems) != (n_catalogs, n_problems):
            gaps.append(f"{root} ({what}): {len(catalogs)} catalogs and {problems} problems, the release records "
                        f"{n_catalogs} and {n_problems}")
        for name, entry in sorted(catalogs.items()):
            placeholders = {rep: n for rep, n in (entry.get("placeholders") or {}).items() if n}
            if placeholders:
                gaps.append(f"{root} ({what}): {name} has placeholders (problems without a draw): {placeholders}")
            for info in entry["files"].values():
                path = root / info["path"]
                if not path.is_file() or _sha256(path) != info["sha256"]:
                    gaps.append(f"{root} ({what}): {info['path']} is missing or differs from the manifest")
                    continue
                with np.load(path, allow_pickle=False) as data:
                    meta = json.loads(data["_meta"].tobytes().decode("utf-8"))
                for problem in meta["problems"]:
                    key = (str(meta["catalog"]["name"]), str(problem["eq_id"]))
                    drawn[key] += 1
                    if drawn[key] == 1:
                        types[str((problem.get("meta") or {}).get("problem_type"))] += 1
    for sha, (what, _, _) in expected.items():
        if sha not in seen:
            gaps.append(f"{what} of {release.name} ({sha[:12]}) is not among the renders given")
    twice = sorted(key for key, n in drawn.items() if n > 1)
    if twice:
        gaps.append(f"{len(twice)} problems are drawn more than once, e.g. {twice[:3]}")
    want = dict(release.problem_types)
    if not want:
        gaps.append(f"{release.name} records no problem types")
    elif set(want) != set(PROBLEM_TYPES):
        gaps.append(f"{release.name} records the types {sorted(want)}, srbf averages over {list(PROBLEM_TYPES)}")
    print(f"{release.name}: {len(seen)} of {len(expected)} renders, {len(drawn):,} problems drawn of "
          f"{release.total_problems:,}")
    print(f"{'type':<12} {'release':>8} {'drawn':>8}")
    for kind in sorted(set(want) | set(types)):
        mark = "" if want.get(kind, 0) == types.get(kind, 0) else "   <- gap"
        print(f"{kind:<12} {want.get(kind, 0):>8,} {types.get(kind, 0):>8,}{mark}")
        if mark:
            gaps.append(f"type {kind}: the release records {want.get(kind, 0):,} problems, the renders draw "
                        f"{types.get(kind, 0):,}")
    return gaps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--release", required=True, choices=sorted(RELEASES))
    parser.add_argument("roots", nargs="+", type=Path, help="the release's renders, one folder each")
    args = parser.parse_args(argv)
    gaps = check(RELEASES[args.release], [r.expanduser().resolve() for r in args.roots])
    for gap in gaps:
        print(f"GAP: {gap}")
    print("INCOMPLETE" if gaps else "COMPLETE")
    return 1 if gaps else 0


if __name__ == "__main__":
    sys.exit(main())
