"""Golden fixtures for srbf's fitter (``srbf.fit``): flash-ansr 0.20.1's candidate path, recorded job by job.

srbf.fit is a port of flash-ansr 0.20.1's candidate path, meant to reproduce it restart for restart. This script
records what the original does, so that ``tests/test_fit_fixtures.py`` can check the port against it without
flash-ansr installed. It runs in a reference environment holding srbf 0.22.0 and flash-ansr 0.20.1 (it refuses any
other versions) and writes ``tests/fixtures/fit/fixtures.json.gz`` (the cases) and ``arrays.npz`` (their data).

The problems are formula problems of a frozen-draws render (Release 2026-12: ``--draws <root>``), each cut to its first
``--points`` support points. Every problem is fitted by srbf 0.22.0's oracle (``srbf.oracle.refit_formula``, which hands
one job to flash-ansr's ``_refine_candidate_worker``) under two settings: the draw acceptance's (one restart, seed
``(0, 0)``) and four restarts from seed 7. A few problems are also fitted with every typed-literal subset as its own
duplicate (``typed_spans: combinations``) and with every literal free (``scope: all``). For each fit the fixture keeps
the job as handed to the worker, the worker's result, every random draw (name, arguments, values), the pool in the order
the two-part code gives it and the oracle's candidates. Refiner cases fit one candidate with a given optimizer and
starting-value noise (``Refiner.fit`` alone, the baselines' use) and keep every restart.

From the pool of fits a stratified selection is kept: fits that merged constants, kept a canonical form with the same
slots, froze typed literals, were re-spelled by the ladder (replacing the parent or beside it), lost a duplicate,
could not be priced, had no constant, had non-finite targets, converged nowhere (a stratum without a member in the pool
is absent); the rest at random, catalog by catalog.

    python scripts/make_fitter_fixtures.py --draws <render root> --out tests/fixtures/fit [--workers 10]

With ``--baseline-golden <path>`` it instead records the refining baselines' golden
(``tests/fixtures/golden_baseline_results.json``): the two fits of ``tests/test_baselines/test_dedup_golden.py``, run
by srbf 0.22.0's baselines on flash-ansr 0.20.1's refiner.

    python scripts/make_fitter_fixtures.py --baseline-golden tests/fixtures/golden_baseline_results.json
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import importlib.metadata as metadata
import json
import multiprocessing
import os
import signal
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REFERENCE = {"srbf": "0.22.0", "flash-ansr": "0.20.1"}
ENGINE = "acj-4-llm_0.15"
#: The oracle's settings in the draw acceptance (configs/evaluation/scaling/oracle_srbf.yaml), restarts set per case.
ORACLE_REFINE = {"method": "curve_fit_lm", "p0_noise": "normal", "p0_noise_kwargs": {"loc": 0.0, "scale": 5},
                 "scope": "fittable", "constant_ladder": True}
#: (name, seed, restarts, extra refine settings)
SETTINGS: tuple[tuple[str, Any, int, dict[str, Any]], ...] = (("acceptance", (0, 0), 1, {}), ("restarts4", 7, 4, {}))
EXTRA_SETTINGS: tuple[tuple[str, Any, int, dict[str, Any]], ...] = (("combinations", 11, 2, {"typed_spans": "combinations"}), ("scope_all", 13, 2, {"scope": "all"}))
RANDOM_NAMES = ("normal", "uniform", "standard_cauchy", "choice")
CASE_SECONDS = 60


class CaseTimeout(BaseException):
    """A fit over its time: a BaseException, so that no ``except Exception`` in the fit path takes it for a failure."""


def _plain(value: Any) -> Any:
    """``value`` as JSON: arrays and tuples as lists, numpy scalars as Python numbers, a ladder config as its dict."""
    if hasattr(value, "to_dict") and not isinstance(value, dict):
        return {"__ladder__": _plain(value.to_dict())}
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


class Draws:
    """Every draw from numpy's global stream while installed: ``[name, kwargs, values]``."""

    def __init__(self) -> None:
        self.log: list[list[Any]] = []
        self._saved: dict[str, Any] = {}

    def __enter__(self) -> "Draws":
        for name in RANDOM_NAMES:
            original = getattr(np.random, name)
            self._saved[name] = original

            def wrapped(*args: Any, _name: str = name, _original: Any = original, **kwargs: Any) -> Any:
                out = _original(*args, **kwargs)
                self.log.append([_name, _plain({"args": list(args), **kwargs}), _plain(np.asarray(out))])
                return out

            setattr(np.random, name, wrapped)
        return self

    def __exit__(self, *exc: Any) -> None:
        for name, original in self._saved.items():
            setattr(np.random, name, original)


def check_reference() -> None:
    found = {dist: metadata.version(dist) for dist in REFERENCE}
    if found != REFERENCE:
        sys.exit(f"the fixtures are recorded with {REFERENCE}; this environment has {found}")


def problems(root: Path, points: int, per_catalog: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    """Up to ``per_catalog`` formula problems of each catalog of the render, each cut to ``points`` support points."""
    out: list[dict[str, Any]] = []
    for path in sorted(root.glob("*/repeat-1.npz")):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(bytes(z["_meta"]).decode())
            # the arrays of the i-th problem of the render are stored under p{i}__
            formula = [(i, p) for i, p in enumerate(meta["problems"])
                       if p.get("kind") == "formula" and p.get("expression") and not p.get("is_placeholder")]
            if not formula:
                continue
            chosen = sorted(rng.choice(len(formula), size=min(per_catalog, len(formula)), replace=False).tolist())
            for index in chosen:
                position, p = formula[index]
                key = f"p{position}__"
                X = np.asarray(z[key + "x_support"][:points], dtype=float)
                y = np.asarray(z[key + "y_support"][:points], dtype=float)
                noise = key + "noise_support"
                if float(p.get("noise") or 0.0) > 0.0 and noise in z.files:
                    y = y + np.asarray(z[noise][:points], dtype=float)
                out.append({"catalog": meta["catalog"]["name"], "eq_id": p["eq_id"], "row": int(p["row"]),
                            "expression": [str(t) for t in p["expression"]], "variables": list(p.get("variables") or []),
                            "X": X, "y": y.reshape(-1, 1)})
    return out


_STATE: dict[str, Any] = {}


def _init() -> None:
    from simplipy import SimpliPyEngine

    _STATE["engine"] = SimpliPyEngine.load(ENGINE, install=True)


def _alarm(signum: int, frame: Any) -> None:
    raise CaseTimeout()


def _oracle_case(problem: dict[str, Any], name: str, seed: Any, restarts: int, extra: dict[str, Any]) -> dict[str, Any]:
    import flash_ansr.flash_ansr as fa
    from flash_ansr.estimator_config import RefineConfig
    from srbf import oracle

    engine = _STATE["engine"]
    refine = RefineConfig.from_mapping({**ORACLE_REFINE, **extra, "n_restarts": restarts})
    captured: dict[str, Any] = {}
    original = fa._refine_candidate_worker

    def worker(job: dict[str, Any]) -> Any:
        captured["job"] = _plain({k: copy.deepcopy(v) for k, v in job.items() if k not in ("simplipy_engine", "X", "y")})
        result, warning = original(job)
        captured["result"] = _plain(copy.deepcopy(result))
        captured["warning"] = warning
        return result, warning

    # refit_formula imports the worker and order_rows when it runs: patched on their modules, they are the ones it calls
    import flash_ansr.scoring as scoring
    order = scoring.order_rows

    def order_rows(rows: Any, ranking: Any, n_points: Any = None) -> Any:
        captured["pool"] = _plain([{k: copy.deepcopy(v) for k, v in row.items()} for row in rows])
        out = order(rows, ranking, n_points=n_points)
        captured["rows"] = _plain([{k: copy.deepcopy(v) for k, v in row.items()} for row in out])
        return out

    fa._refine_candidate_worker = worker
    scoring.order_rows = order_rows
    try:
        with Draws() as draws:
            fit = oracle.refit_formula(problem["expression"], problem["X"], problem["y"], engine=engine, refine=refine,
                                       seed=seed, variable_names=problem["variables"] or None)
    finally:
        fa._refine_candidate_worker = original
        scoring.order_rows = order
    candidates = [{"expression": c.expression, "prefix": c.prefix, "infix": c.infix, "skeleton": c.skeleton,
                   "constants": c.constants, "fvu": c.fvu, "mdl": c.mdl, "score": c.score, "n_nodes": c.n_nodes,
                   "pareto_rank": c.pareto_rank, "spelling": c.spelling, "typed_frozen": c.typed_frozen,
                   "typed_thaw": c.typed_thaw} for c in fit.candidates]
    return {"kind": "oracle", "setting": name, "seed": _plain(seed), "refine": _plain(refine.as_dict()),
            "job": captured.get("job"), "result": captured.get("result"), "warning": captured.get("warning"),
            "pool": captured.get("pool"), "rows": captured.get("rows"), "draws": draws.log,
            "candidates": _plain(candidates), "reason": fit.reason}


#: Refiner cases: (method, noise, noise kwargs), one per case, cycling.
REFINER_GRID: tuple[tuple[str, str | None, dict[str, Any] | None], ...] = (
    ("curve_fit_lm", "normal", {"loc": 0.0, "scale": 5.0}),
    ("curve_fit_lm", "uniform", {"low": -2.0, "high": 3.0}),
    ("curve_fit_lm", "cauchy", {"loc": 0.5, "scale": 2.0}),
    ("curve_fit_lm", "magspan", {"log_low": -0.5, "log_high": 2.0}),
    ("curve_fit_lm", "normal", {"loc": 1.0, "scale": 0.5, "type": "multiply"}),
    ("minimize_bfgs", "normal", {"loc": 0.0, "scale": 1.0}),
    ("minimize_lbfgsb", "uniform", {"low": 0.0, "high": 1.0}),
    ("minimize_neldermead", "normal", {"loc": 0.0, "scale": 2.0}),
    ("minimize_powell", "cauchy", {}),
    ("least_squares_trf", "normal", {"loc": 0.0, "scale": 5.0}),
    ("least_squares_dogbox", "magspan", {}),
    ("curve_fit_lm", None, None),
)


def _refiner_case(problem: dict[str, Any], index: int) -> dict[str, Any]:
    from flash_ansr.refine import Refiner
    from srbf.oracle import oracle_candidate

    engine = _STATE["engine"]
    candidate = oracle_candidate(problem["expression"], engine)
    method, noise, noise_kwargs = REFINER_GRID[index % len(REFINER_GRID)]
    seed = 1000 + index
    p0 = None
    if index % 3 == 2 and candidate is not None:
        k = sum(1 for t in candidate if t == "<constant>")
        p0 = [0.5 + 0.25 * i for i in range(k)]
    out: dict[str, Any] = {"kind": "refiner", "setting": f"refiner_{method}_{noise}", "candidate": candidate,
                           "method": method, "p0_noise": noise, "p0_noise_kwargs": noise_kwargs, "p0": p0,
                           "n_restarts": 3, "seed": seed}
    if candidate is None:
        out["error"] = "no candidate"
        return out
    np.random.seed(seed)
    refiner = Refiner(simplipy_engine=engine, n_variables=int(problem["X"].shape[1]))
    with Draws() as draws:
        try:
            refiner.fit(candidate, problem["X"], problem["y"], p0=None if p0 is None else np.asarray(p0),
                        p0_noise=noise, p0_noise_kwargs=noise_kwargs, n_restarts=3, method=method,
                        converge_error="ignore", refine_scope="fittable")
            out["error"] = None
        except Exception as exc:  # noqa: BLE001 - the port must raise the same
            out["error"] = f"{type(exc).__name__}: {exc}"
    out["draws"] = draws.log
    if out["error"] is None:
        out["fits"] = _plain([[c, cov, loss] for c, cov, loss in refiner.all_constants_values])
        out["valid_fit"] = bool(refiner.valid_fit)
        out["loss"] = float(refiner.loss)
        if refiner.all_constants_values and len(refiner.all_constants_values[0][0]) == len(refiner.constants_symbols):
            with np.errstate(all="ignore"):
                out["predict"] = _plain(np.asarray(refiner.predict(problem["X"][:8]), dtype=float))
            out["transform"] = _plain(refiner.transform(candidate, return_prefix=True))
    return out


def _run(task: tuple[int, dict[str, Any], str, Any, int, dict[str, Any]]) -> dict[str, Any]:
    index, problem, name, seed, restarts, extra = task
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(CASE_SECONDS)
    try:
        if name == "refiner":
            case = _refiner_case(problem, restarts)
        else:
            case = _oracle_case(problem, name, seed, restarts, extra)
    except CaseTimeout:
        case = {"kind": "timeout", "setting": name}
    except Exception as exc:  # noqa: BLE001 - recorded: the port must raise the same
        case = {"kind": "oracle" if name != "refiner" else "refiner", "setting": name,
                "exception": f"{type(exc).__name__}: {exc}"}
    finally:
        signal.alarm(0)
    case.update(problem_index=index)
    return case


def features(case: dict[str, Any], problem: dict[str, Any]) -> set[str]:
    """The strata a fit belongs to."""
    out: set[str] = set()
    if case["kind"] == "refiner":
        return {"refiner"}
    if "exception" in case:
        return {"exception"}
    result = case.get("result")
    if not np.all(np.isfinite(problem["y"])):
        out.add("nonfinite_targets")
    job = case.get("job") or {}
    if not any(t == "<constant>" for t in job.get("expression") or []):
        out.add("constant_free")
    if result is None:
        out.add("no_fit")
        return out
    fitted = result.get("expression_as_fitted")
    if fitted is not None:
        before = sum(1 for t in fitted if t == "<constant>")
        after = sum(1 for t in result["expression"] if t == "<constant>")
        out.add("merged" if after < before else "canonical_same_slots")
    if result.get("thawed"):
        out.add("typed_duplicate")
        if any(t.get("respelled") for t in result["thawed"]):
            out.add("typed_duplicate_respelled")
    respelled = result.get("respelled")
    if respelled is not None:
        out.add("ladder_replaces" if respelled.get("replaces_parent") else "ladder_beside")
        if respelled.get("expression_as_fitted") is not None:
            out.add("ladder_canonical")
    if result.get("mdl") is None:
        out.add("unpriced")
    from srbf.oracle import _fitted_rows   # srbf 0.22.0's pool before the duplicates are dropped

    if len(_fitted_rows(result)) > len(case.get("pool") or []):
        out.add("duplicate_dropped")
    if sum(1 for t in job.get("expression") or [] if t == "<constant>") >= 5:
        out.add("many_constants")
    if case.get("setting") in ("combinations", "scope_all"):
        out.add(case["setting"])
    return out


def select(cases: list[dict[str, Any]], pool: list[dict[str, Any]], target: int, quota: int,
           rng: np.random.Generator) -> list[int]:
    """Indices of the kept cases: each stratum filled to ``quota`` (rarest first), the rest at random by catalog."""
    strata: dict[str, list[int]] = defaultdict(list)
    for i, case in enumerate(cases):
        for f in features(case, pool[case["problem_index"]]):
            strata[f].append(i)
    kept: list[int] = []
    taken: set[int] = set()
    for name in sorted(strata, key=lambda s: len(strata[s])):
        have = sum(1 for i in taken if i in set(strata[name]))
        members = [i for i in strata[name] if i not in taken]
        rng.shuffle(members)
        for i in members[:max(0, quota - have)]:
            kept.append(i)
            taken.add(i)
    by_catalog: dict[str, list[int]] = defaultdict(list)
    for i, case in enumerate(cases):
        if i not in taken and case["kind"] == "oracle" and "exception" not in case:
            by_catalog[pool[case["problem_index"]]["catalog"]].append(i)
    for members in by_catalog.values():
        rng.shuffle(members)
    catalogs = sorted(by_catalog)
    while len(kept) < target and any(by_catalog.values()):
        for catalog in catalogs:
            if by_catalog[catalog] and len(kept) < target:
                i = by_catalog[catalog].pop()
                kept.append(i)
                taken.add(i)
    return sorted(kept)


def baseline_golden(out: Path) -> int:
    """Record the baselines' golden (``tests/fixtures/golden_baseline_results.json``): the two fits of
    ``tests/test_baselines/test_dedup_golden.py`` (``fit_bruteforce``, ``fit_lample``), run here, where ``srbf`` is
    0.22.0 and its baselines fit with flash-ansr 0.20.1's refiner, canonicalized by the test's own ``_canon``."""
    import importlib.util

    from simplipy import SimpliPyEngine

    path = Path(__file__).resolve().parent.parent / "tests" / "test_baselines" / "test_dedup_golden.py"
    spec = importlib.util.spec_from_file_location("_baseline_golden_cases", path)
    assert spec is not None and spec.loader is not None
    cases = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cases)
    import srbf.baselines
    if "site-packages" not in str(Path(srbf.baselines.__file__)):
        sys.exit(f"srbf must be the installed reference, not a checkout: {srbf.baselines.__file__}")
    engine = SimpliPyEngine.load(ENGINE, install=True)
    golden = {"reference": REFERENCE, "engine": ENGINE,
              "versions": {d: metadata.version(d) for d in ("numpy", "scipy", "simplipy", "symbolic-data")},
              "bruteforce": cases._canon(cases.fit_bruteforce(engine)),
              "lample": cases._canon(cases.fit_lample(engine))}
    out.write_text(json.dumps(golden, indent=1) + "\n")
    print(f"wrote {len(golden['bruteforce'])} brute-force and {len(golden['lample'])} lample rows to {out}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--baseline-golden", type=Path, default=None,
                        help="write only the baselines' golden to this path (tests/fixtures/golden_baseline_results.json)")
    parser.add_argument("--draws", type=Path, help="root of a frozen-draws render")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--points", type=int, default=50)
    parser.add_argument("--per-catalog", type=int, default=16)
    parser.add_argument("--extra-problems", type=int, default=60, help="problems also fitted under the extra settings")
    parser.add_argument("--refiner-cases", type=int, default=48)
    parser.add_argument("--target", type=int, default=300, help="oracle cases kept")
    parser.add_argument("--quota", type=int, default=20, help="cases kept per stratum at least")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    check_reference()
    if args.baseline_golden is not None:
        return baseline_golden(args.baseline_golden)
    if args.draws is None or args.out is None:
        parser.error("--draws and --out are required (or --baseline-golden alone)")
    rng = np.random.default_rng(args.seed)
    pool = problems(args.draws, args.points, args.per_catalog, rng)
    print(f"{len(pool)} problems from {len({p['catalog'] for p in pool})} catalogs", flush=True)
    tasks = [(i, p, name, seed, restarts, extra) for i, p in enumerate(pool) for name, seed, restarts, extra in SETTINGS]
    extra_problems = rng.choice(len(pool), size=min(args.extra_problems, len(pool)), replace=False).tolist()
    tasks += [(i, pool[i], name, seed, restarts, extra) for i in extra_problems
              for name, seed, restarts, extra in EXTRA_SETTINGS]
    refiner_problems = rng.choice(len(pool), size=min(args.refiner_cases, len(pool)), replace=False).tolist()
    tasks += [(i, pool[i], "refiner", None, k, {}) for k, i in enumerate(refiner_problems)]
    cases: list[dict[str, Any]] = []
    with multiprocessing.get_context("fork").Pool(args.workers, initializer=_init, maxtasksperchild=50) as workers:
        for n, case in enumerate(workers.imap_unordered(_run, tasks, chunksize=1), 1):
            cases.append(case)
            if n % 200 == 0:
                print(f"{n}/{len(tasks)} fits", flush=True)
    cases.sort(key=lambda c: (c["problem_index"], c["setting"]))
    counts = Counter(c["kind"] for c in cases)
    print("fits:", dict(counts), flush=True)
    oracle_cases = [c for c in cases if c["kind"] in ("oracle",)]
    kept = [oracle_cases[i] for i in select(oracle_cases, pool, args.target, args.quota, rng)]
    kept += [c for c in cases if c["kind"] == "refiner" and c.get("error") != "no candidate"]
    strata = Counter(f for c in kept for f in features(c, pool[c["problem_index"]]))
    print("kept:", len(kept), dict(sorted(strata.items())), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    used = sorted({c["problem_index"] for c in kept})
    problems_out = []
    for i in used:
        p = pool[i]
        arrays[f"X{i}"], arrays[f"y{i}"] = p["X"], p["y"]
        problems_out.append({"index": i, **{k: p[k] for k in ("catalog", "eq_id", "row", "expression", "variables")}})
    np.savez_compressed(args.out / "arrays.npz", **arrays)
    document = {"format": "srbf/fit-fixtures", "format_version": 1, "reference": REFERENCE, "engine": ENGINE,
                "points": args.points, "versions": {d: metadata.version(d) for d in ("numpy", "scipy", "simplipy",
                                                                                     "symbolic-data")},
                "draws_manifest_sha256": hashlib.sha256((args.draws / "manifest.json").read_bytes()).hexdigest(),
                "strata": dict(sorted(strata.items())), "problems": problems_out, "cases": kept}
    with gzip.open(args.out / "fixtures.json.gz", "wt", encoding="utf-8") as handle:
        json.dump(document, handle, allow_nan=True, separators=(",", ":"))
    print(f"wrote {len(kept)} cases on {len(used)} problems to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
