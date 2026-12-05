"""Freeze a timing subset of the srbf suite: about 260 problems stratified by catalog. Per catalog it is shard 0
of N, with N from the catalog's size (``--subset-rule 50:40,20:4,10:2``: 1 in 40 for catalogs of 50 problems or
more, 1 in 4 from 20, 1 in 2 from 10, every problem below). The subset is materialized once, so every time
measurement runs on the same instances and is paired by instance across methods and budgets.

  freeze_timing_subset.py -c configs/evaluation/scaling/flash-ansr-v25.0-T8-20M_srbf.yaml --out-dir DIR
  freeze_timing_subset.py -c ... --from-frozen OTHER_DIR --out-dir DIR     # nest it in an existing frozen subset
  freeze_timing_subset.py -c ... --from-draws --out-dir DIR                 # shard 0 of N of a release's frozen draws
  freeze_timing_subset.py --check --out-dir DIR                            # verify the files against the manifest

With ``--from-frozen`` the rows are taken from an existing frozen subset (``source_row_index % N == 0``, N a
multiple of that subset's shard count): the very same instances. Without it the problems are drawn fresh from the
catalog, which samples new support points for the same laws.

With ``--from-draws`` the config reads one render of frozen draws (every experiment's ``data_source.draws``, pinned
by ``manifest_sha256``: a release's draws): the subset is shard 0 of N of each catalog's draws (rows 0, N, 2N, ...),
read in place by ``srbf run --shard 0/N`` (scripts/run_timing_ladder.py), so the timed instances are the very rows the
accuracy runs read. Only the manifest is written; it records the render (``draws``: root, repeat, manifest_sha256).

The manifest ``<out-dir>/timing_subset.json`` records the rule, every catalog's full size (the stratum weight the
read-out uses), shard, count and source rows, the benchmark the catalog belongs to (its metadata's ``benchmark``, else
its own name), the subset of each of its problems (``subsets``: ``names`` and, for more than one, ``rows``, each
row's index into the names; a problem's ``subset`` field, else the catalog's name) and its problem type (``types``,
recorded the same way from a problem's ``problem_type`` field; ``[null]`` where the catalog names none), which
scripts/site_timing.py averages over. Existing files are never overwritten: they are verified instead; a kept catalog's
benchmark, subsets and types are read again.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_calibrated_ladder import catalog_size, parse_rule, subset_count  # noqa: E402

DEFAULT_RULE = "50:40,20:4,10:2"


def subset_record(labels: list[str] | None, catalog: str) -> dict[str, Any]:
    """A catalog's subsets as the manifest records them: {"names": [...]} and, for more than one, "rows" (each problem's
    index into the names, in row order); a catalog that could not be read is one subset, named after itself."""
    names = list(dict.fromkeys(labels or [catalog]))
    return {"names": names} if len(names) == 1 else {"names": names, "rows": [names.index(x) for x in labels or []]}


def type_record(kinds: Any) -> dict[str, Any]:
    """A catalog's problem types as the manifest records them (srbf.suites.catalog_problem_types: a type per problem,
    one type for every problem, or None): {"names": [...]} and, for more than one, "rows", as :func:`subset_record`;
    {"names": [None]} where the catalog names none."""
    if kinds is None or isinstance(kinds, str):
        return {"names": [kinds]}
    names = list(dict.fromkeys(kinds or [None]))
    return {"names": names} if len(names) == 1 else {"names": names, "rows": [names.index(x) for x in kinds]}


def _rows(problems: Any) -> list[int]:
    rows = []
    for p in problems:
        r = (p.meta or {}).get("source_row_index")
        if r is None:
            raise RuntimeError("a frozen problem carries no meta.source_row_index; cannot nest or verify")
        rows.append(int(r))
    return rows


def freeze_from_frozen(src: Path, experiment: str, n: int, out: Path, sampling: Any) -> list[int]:
    """An existing frozen catalog filtered to ``source_row_index % n == 0`` (n a multiple of its shard)."""
    from symbolic_data.catalog import ProblemCatalog, load_catalog

    catalog = load_catalog(str(src))
    shard = list((catalog.meta or {}).get("shard") or [0, 1])
    if shard[0] != 0 or n % int(shard[1]):
        raise RuntimeError(f"{experiment}: timing shard 1/{n} does not nest in the frozen shard {shard}")
    keep = [p for p in (catalog.problems or []) if int(p.meta["source_row_index"]) % n == 0]
    if not keep:
        raise RuntimeError(f"{experiment}: no rows left at 1 in {n}")
    new = ProblemCatalog.from_problems(
        keep, name=f"{experiment}-timing-1-of-{n}",
        meta={"source_catalog": (catalog.meta or {}).get("source_catalog", experiment), "shard": [0, int(n)],
              "nested_in": {"path": str(src), "shard": shard, "name": (catalog.meta or {}).get("name")},
              "sampling": dict((catalog.meta or {}).get("sampling") or sampling or {}),
              "frozen_by": "scripts/freeze_timing_subset.py"})
    _save(new, out)
    return _rows(keep)


def draws_of(experiment_cfg: Any, experiment: str) -> dict[str, Any]:
    """The experiment's ``data_source.draws`` block (srbf.frozen_draws.parse_draws_config), its render pinned."""
    from srbf.frozen_draws import parse_draws_config

    block = (experiment_cfg.get("data_source") or {}).get("draws")
    if block is None:
        raise RuntimeError(f"{experiment}: --from-draws needs data_source.draws (the config reads no frozen draws)")
    spec = parse_draws_config(block)
    if spec["manifest_sha256"] is None:
        raise RuntimeError(f"{experiment}: data_source.draws.manifest_sha256 must pin the render the subset is taken from")
    return spec


def sha256_of(path: Path) -> str:
    from srbf.frozen_draws import sha256_file

    return sha256_file(path)


def freeze_from_source(cfg: Any, experiment: str, n: int, out: Path, engine_ref: str) -> list[int]:
    """Fresh instances: shard 0 of n of the experiment's catalog source ."""
    from simplipy import SimpliPyEngine
    from srbf.config import build_catalog_source, select_experiment
    from symbolic_data.catalog import ProblemCatalog

    exp = select_experiment(cfg, experiment)
    source = build_catalog_source(exp["data_source"], target_size=None, skip=0)
    engine = SimpliPyEngine.load(engine_ref, install=True)
    source.prepare(adapter=SimpleNamespace(get_simplipy_engine=lambda: engine))
    keep = []
    for index, problem in enumerate(source.problem_source):
        if index % n:
            continue
        problem.meta["source_row_index"] = int(index)
        keep.append(problem)
    new = ProblemCatalog.from_problems(
        keep, name=f"{experiment}-timing-1-of-{n}",
        meta={"source_catalog": str(exp["data_source"].get("catalog")), "shard": [0, int(n)], "nested_in": None,
              "sampling": dict(exp["data_source"].get("sampling") or {}), "frozen_by": "scripts/freeze_timing_subset.py"})
    _save(new, out)
    return _rows(keep)


def _save(catalog: Any, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    catalog.save(tmp)
    tmp.replace(out)


def verify_draws(manifest: dict) -> int:
    """A subset of frozen draws: every catalog is shard 0 of its N (rows 0, N, 2N, ... of its full size), and where the
    render is on this machine, its manifest has the pinned SHA-256 and holds every catalog at the recorded size."""
    draws = manifest["draws"]
    root = Path(draws["root"]) / "manifest.json"
    rendered = None
    if root.exists():
        if sha256_of(root) != draws["manifest_sha256"]:
            print(f"  RENDER DIFFERS {root}: not the pinned manifest {draws['manifest_sha256'][:12]}")
            return 1
        rendered = json.loads(root.read_text())["catalogs"]
    bad = 0
    for e, m in manifest["catalogs"].items():
        rows = list(range(0, int(m["size"]), int(m["shard"])))
        if list(m["source_row_index"]) != rows or int(m["count"]) != len(rows):
            print(f"  NOT SHARD 0 OF {m['shard']} {e}: {m['count']} rows recorded, {len(rows)} expected")
            bad += 1
        elif rendered is not None and (e not in rendered or int(rendered[e]["problems"]) != int(m["size"])):
            print(f"  SIZE DIFFERS {e}: the render holds {rendered.get(e, {}).get('problems')} problems, the subset {m['size']}")
            bad += 1
    total = sum(m["count"] for m in manifest["catalogs"].values())
    where = "render checked" if rendered is not None else "render not on this machine: rows checked only"
    print(f"{'OK' if not bad else 'FAILED'}: {len(manifest['catalogs'])} catalogs, {total} problems of the draws "
          f"{draws['manifest_sha256'][:12]} ({where}), {bad} problems found")
    return 1 if bad else 0


def verify(out_dir: Path, manifest: dict) -> int:
    if manifest.get("draws"):
        return verify_draws(manifest)
    from symbolic_data.catalog import load_catalog

    bad = 0
    for e, m in manifest["catalogs"].items():
        path = out_dir / f"{e}.npz"
        if not path.exists():
            print(f"  MISSING {path}")
            bad += 1
            continue
        cat = load_catalog(str(path))
        rows = _rows(cat.problems or [])
        if rows != list(m["source_row_index"]):
            print(f"  ROWS DIFFER {e}: file {len(rows)} rows, manifest {len(m['source_row_index'])}")
            bad += 1
        elif any(r % m["shard"] for r in rows):
            print(f"  NOT A 1-IN-{m['shard']} SHARD {e}")
            bad += 1
    total = sum(m["count"] for m in manifest["catalogs"].values())
    print(f"{'OK' if not bad else 'FAILED'}: {len(manifest['catalogs'])} catalogs, {total} problems, {bad} problems found")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", help="a run config naming every catalog (sizes come from its data sources)")
    ap.add_argument("--out-dir", required=True, help="where <catalog>.npz and timing_subset.json go")
    ap.add_argument("--from-frozen", help="an existing frozen subset: nest the timing rows in its files")
    ap.add_argument("--from-draws", action="store_true",
                    help="the config reads frozen draws: the subset is shard 0 of N of each catalog's draws, read in place")
    ap.add_argument("--subset-rule", default=DEFAULT_RULE)
    ap.add_argument("--experiments", help="comma-separated subset of the config's experiments (default: all)")
    ap.add_argument("--engine", default="acj-4-llm_0.15", help="simplipy engine for a fresh (non-nested) freeze")
    ap.add_argument("--check", action="store_true", help="verify --out-dir against its manifest and exit")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    manifest_path = out_dir / "timing_subset.json"
    if a.check:
        return verify(out_dir, json.loads(manifest_path.read_text()))
    if not a.config:
        sys.exit("-c/--config is required to freeze (catalog sizes)")
    from srbf.config import load_run_config, select_experiment
    from srbf.suites import catalog_problem_types, catalog_structure

    cfg = load_run_config(a.config)
    experiments = list(cfg["experiments"])
    if a.experiments:
        wanted = a.experiments.split(",")
        experiments = [e for e in experiments if e in wanted]
    rule = parse_rule(a.subset_rule)
    sizes = {e: catalog_size(select_experiment(cfg, e)) for e in experiments}
    refs = {e: (select_experiment(cfg, e).get("data_source") or {}).get("catalog", e) for e in experiments}
    benchmarks, subsets = catalog_structure(refs, warn=lambda text: print(f"  WARN {text}", flush=True))
    kinds = catalog_problem_types(refs, warn=lambda text: print(f"  WARN {text}", flush=True))
    suite = sum(sizes.values())
    existing = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    catalogs = dict(existing["catalogs"]) if existing else {}
    if a.from_frozen and a.from_draws:
        sys.exit("pass at most one of --from-frozen and --from-draws")
    draws = None
    if a.from_draws:
        specs = {e: draws_of(select_experiment(cfg, e), e) for e in experiments}
        renders = {(s["root"], s["repeat"], s["manifest_sha256"]) for s in specs.values()}
        if len(renders) != 1:
            sys.exit(f"--from-draws: the experiments read {len(renders)} renders; a timing subset is taken from one")
        draws = next(iter(specs.values()))
    if existing and (existing.get("draws") or None) != draws:
        sys.exit(f"{manifest_path} was built from {existing.get('built_from')}; this freeze would mix sources")
    for e in experiments:
        n = subset_count(sizes[e], rule)
        out = out_dir / f"{e}.npz"
        t0 = time.time()
        if draws is not None and e in catalogs:
            catalogs[e]["benchmark"], catalogs[e]["subsets"] = benchmarks[e], subset_record(subsets[e], e)
            catalogs[e]["types"] = type_record(kinds[e])
            print(f"  kept   {e}: {catalogs[e]['count']} problems (1 in {catalogs[e]['shard']} of {sizes[e]})", flush=True)
            continue
        if out.exists():
            if e not in catalogs:
                raise RuntimeError(f"{out} exists without a manifest entry; remove it or restore the manifest")
            catalogs[e]["benchmark"], catalogs[e]["subsets"] = benchmarks[e], subset_record(subsets[e], e)
            catalogs[e]["types"] = type_record(kinds[e])
            print(f"  kept   {e}: {catalogs[e]['count']} problems (1 in {catalogs[e]['shard']} of {sizes[e]})", flush=True)
            continue
        sampling = dict(select_experiment(cfg, e)["data_source"].get("sampling") or {})
        if draws is not None:
            rows = list(range(0, sizes[e], n))        # read in place: srbf run --shard 0/n on the draws
        elif a.from_frozen:
            rows = freeze_from_frozen(Path(a.from_frozen) / f"{e}.npz", e, n, out, sampling)
        else:
            rows = freeze_from_source(cfg, e, n, out, a.engine)
        catalogs[e] = {"size": sizes[e], "shard": n, "count": len(rows), "weight": sizes[e] / suite, "benchmark": benchmarks[e],
                       "subsets": subset_record(subsets[e], e), "types": type_record(kinds[e]),
                       "nested_in": (str(Path(a.from_frozen) / f"{e}.npz") if a.from_frozen
                                     else f"draws:{draws['manifest_sha256']}" if draws is not None else None),
                       "source_row_index": rows}
        print(f"  frozen {e}: {len(rows)} problems (1 in {n} of {sizes[e]}) {time.time() - t0:.1f}s", flush=True)
    built_from = (f"frozen:{a.from_frozen}" if a.from_frozen else f"draws:{draws['manifest_sha256']}" if draws is not None
                  else "source")
    manifest = {"rule": a.subset_rule, "built_from": built_from, **({"draws": draws} if draws is not None else {}),
                "config": str(a.config), "suite_size": suite, "total_problems": sum(m["count"] for m in catalogs.values()),
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "catalogs": catalogs}
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"{manifest['total_problems']} problems in {len(catalogs)} catalogs (suite {suite}); manifest {manifest_path}")
    return verify(out_dir, manifest)


if __name__ == "__main__":
    sys.exit(main())
