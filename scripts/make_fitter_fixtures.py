"""Record the reference fits of srbf's fitter (``srbf.fit``) anew.

``tests/fixtures/fit`` holds formula problems of Release 2026-12, each with its first 50 support points, and the fits
``tests/test_fit_fixtures.py`` checks: the oracle under several settings, and single fits with each optimizer and noise on
the starting values. This script keeps the problems, their data, the settings and the seeds, runs every fit with the
srbf of this checkout and writes what it gives, together with the versions that computed it. It prints how many first
answers moved: a moved answer needs its reason in the change that moves it.

    PYTHONPATH=src python scripts/make_fitter_fixtures.py [--workers 10]

It also records the refining baselines' results (``tests/fixtures/golden_baseline_results.json``): the two fits of
``tests/test_baselines/test_dedup_golden.py``.
"""
from __future__ import annotations

import argparse
import gzip
import importlib
import importlib.metadata as metadata
import json
import multiprocessing
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

TESTS = Path(__file__).resolve().parent.parent / "tests"
PACKAGES = ("numpy", "scipy", "simplipy", "symbolic-data")
_STATE: dict[str, Any] = {}


def _module(folder: Path, name: str) -> Any:
    sys.path.insert(0, str(folder))
    return importlib.import_module(name)


def _start() -> None:
    from simplipy import SimpliPyEngine

    fixtures = _module(TESTS, "test_fit_fixtures")
    with np.load(fixtures.FIXTURES / "arrays.npz", allow_pickle=False) as z:
        _STATE.update(fixtures=fixtures, arrays={key: z[key] for key in z.files},
                      engine=SimpliPyEngine.load(fixtures.DOCUMENT["engine"], install=True))


def _record(index: int) -> dict[str, Any]:
    fixtures, arrays, engine = _STATE["fixtures"], _STATE["arrays"], _STATE["engine"]
    case = fixtures.CASES[index]
    i = case["problem_index"]
    X, y = arrays[f"X{i}"], arrays[f"y{i}"]
    if case["kind"] == "oracle":
        given = {key: case[key] for key in ("kind", "setting", "problem_index", "seed", "refine")}
        # a setting of whole pools of candidates, which the oracle's settings do not have
        given["refine"] = {k: v for k, v in case["refine"].items() if k != "prune_constant_budget"}
        return {**given, **fixtures.record_oracle(fixtures.PROBLEMS[i], X, y, given["refine"], case["seed"], engine)}
    given = {key: case[key] for key in ("kind", "setting", "problem_index", "seed", "candidate", "method", "p0", "p0_noise",
                                        "p0_noise_kwargs", "n_restarts")}
    return {**given, **fixtures.record_refiner(given, X, y, engine)}


def strata(case: dict[str, Any], expression: list[str]) -> set[str]:
    """The kinds of fit a case belongs to; ``expression`` is the candidate it fits."""
    if case["kind"] == "refiner":
        return {"refiner"}
    out = {case["setting"]} & {"combinations", "scope_all"}
    n_constants = expression.count("<constant>")
    if n_constants == 0:
        out.add("constant_free")
    if n_constants >= 5:
        out.add("many_constants")
    result = case["result"]
    if result is None:
        return out | {"no_fit"}
    fitted = result.get("expression_as_fitted")
    if fitted is not None:
        out.add("merged" if result["expression"].count("<constant>") < fitted.count("<constant>") else "canonical_same_slots")
    if result.get("thawed"):
        out.add("typed_duplicate")
        if any(t.get("respelled") for t in result["thawed"]):
            out.add("typed_duplicate_respelled")
    respelled = result.get("respelled")
    if respelled is not None:
        out.add("ladder_replaces" if respelled.get("replaces_parent") else "ladder_beside")
    return out


def _first(case: dict[str, Any]) -> Any:
    return case["candidates"][0]["prefix"] if case.get("candidates") else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    from srbf.oracle import oracle_candidate

    _start()
    fixtures, engine = _STATE["fixtures"], _STATE["engine"]
    with multiprocessing.get_context("spawn").Pool(args.workers, initializer=_start) as workers:
        cases = workers.map(_record, range(len(fixtures.CASES)), chunksize=1)
    moved = sum(_first(new) != _first(old) for new, old in zip(cases, fixtures.CASES) if new["kind"] == "oracle")
    print(f"{len(cases)} fits; the first answer moved in {moved} of {len(fixtures.ORACLE)} oracle cases", flush=True)

    counts: Counter = Counter()
    for case in cases:
        candidate = oracle_candidate(fixtures.PROBLEMS[case["problem_index"]]["expression"], engine)
        counts.update(strata(case, list(candidate or [])))
    versions = {name: metadata.version(name) for name in PACKAGES}
    document = {"format": "srbf/fit-fixtures", "format_version": 2, "engine": fixtures.DOCUMENT["engine"],
                "points": fixtures.DOCUMENT["points"], "versions": versions,
                "draws_manifest_sha256": fixtures.DOCUMENT["draws_manifest_sha256"],
                "strata": dict(sorted(counts.items())), "problems": fixtures.DOCUMENT["problems"], "cases": cases}
    with gzip.GzipFile(fixtures.FIXTURES / "fixtures.json.gz", "wb", mtime=0) as handle:
        handle.write(json.dumps(document, allow_nan=True, separators=(",", ":")).encode())

    golden = _module(TESTS / "test_baselines", "test_dedup_golden")
    path = Path(golden.FIXTURE)
    old = json.loads(path.read_text())
    new = {"engine": fixtures.DOCUMENT["engine"], "versions": versions,
           "bruteforce": golden._canon(golden.fit_bruteforce(engine)), "lample": golden._canon(golden.fit_lample(engine))}
    for name in ("bruteforce", "lample"):
        rows, before = (sorted(document[name], key=golden._total_key) for document in (new, old))
        print(f"{name}: {len(rows)} results, {sum(row not in before for row in rows)} differ from the ones recorded before",
              flush=True)
    path.write_text(json.dumps(new, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
