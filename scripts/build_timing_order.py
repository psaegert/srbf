"""Build, or check, the timing order of a suite (srbf.timing_order; docs/headline.md, A budget's time).

  build_timing_order.py -c configs/evaluation/release-2026-12/pysr.yaml --seed 3717154459 --out configs/timing/timing_order.json
  build_timing_order.py -c ... --check configs/timing/timing_order.json

The config names every catalog of the suite (one experiment per catalog, as the release configs do); each catalog's
size, benchmark, subsets and problem types are read from it and its metadata, strictly (a catalog that cannot be read,
or a problem without a type, is refused: the order must not guess). The frozen draws give each problem's targets: a
problem whose index is undefined for every method (srbf.headline.front_area_split) is left out of the order, and the
manifest names it. The seed is the order's own, recorded in the
manifest; it seeds no method. An existing file is never overwritten: it is checked instead, and the build fails if it
is not the order this config and seed give.

Who picks the seed, and when. The order is a sample, and a seed picked after a look at the orders, or redrawn until a
prefix looks right, would bias every timed budget. So the seed is fixed before any manifest of a release is built, by
one rule: the first 4 bytes, big-endian, of the SHA-256 of "srbf timing order " followed by the release's name (below
2**53, so every JSON reader reads it exactly). Release 2026-12's seed is 3717154459:

  int.from_bytes(hashlib.sha256(b"srbf timing order Release 2026-12").digest()[:4], "big")

The seed is recorded in the CHANGELOG, the order is built once, and it is never redrawn. A rebuild with another seed
is a new release of the order, with its reason stated in the CHANGELOG.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable


def run_rows(experiment_cfg: dict[str, Any], name: str) -> tuple[list[int], list[int]]:
    """The catalog row of each problem a run of the experiment reads (its record's ``row``), and the positions of the
    problems without an index: no method has a front area where the targets it is measured on do not vary
    (:func:`srbf.headline.front_area_split`). Both come from the frozen draws, which the order needs: a run without
    them draws its targets anew. A selection (``data_source.select``) is refused, as the order covers every problem of a
    catalog's draws."""
    from srbf.config import build_catalog_source
    from srbf.headline import front_area_split

    source = build_catalog_source(experiment_cfg["data_source"], target_size=None, skip=0)
    if source.select_identity() is not None:
        sys.exit(f"experiment {name!r} reads a selection of its draws (data_source.select); the timing order is built "
                 "over every problem of the suite")
    size = source.size_hint()
    if size is None:
        sys.exit(f"experiment {name!r}: its catalog reports no size; the timing order needs a finite suite")
    records = getattr(source.problem_source, "records", None)
    if records is None:
        sys.exit(f"experiment {name!r} reads no frozen draws (data_source.draws); the timing order is drawn over them")
    without = [i for i, sample in enumerate(source.samples(range(int(size))))
               if front_area_split(sample.y_validation, sample.y_support) is None]
    return [int(r["row"]) for r in records], without


def suite_metadata(config: str, *, say: Callable[[str], Any] = print) -> dict[str, Any]:
    """:func:`srbf.timing_order.suite_problems`'s keyword arguments for the catalogs of a run config: each catalog's
    types and subsets are read per catalog row and given to the rows its runs read
    (:func:`srbf.timing_order.labels_of_rows`)."""
    from srbf import timing_order as to
    from srbf.config import load_run_config, select_experiment
    from srbf.suites import catalog_problem_types, catalog_structure

    cfg = load_run_config(config)
    experiments = list(cfg["experiments"])
    rows, without = {}, {}
    for e in experiments:
        rows[e], without[e] = run_rows(select_experiment(cfg, e), e)
    sizes = {e: len(r) for e, r in rows.items()}
    refs = {e: (select_experiment(cfg, e).get("data_source") or {}).get("catalog", e) for e in experiments}
    benchmarks, subsets = catalog_structure(refs, strict=True)
    types = catalog_problem_types(refs, strict=True)
    types = {e: to.labels_of_rows(types.get(e), rows[e], sizes[e], catalog=e, what="problem types") for e in experiments}
    subsets = {e: to.labels_of_rows(subsets.get(e), rows[e], sizes[e], catalog=e, what="subsets") for e in experiments}
    sampled = sorted(e for e in experiments if rows[e] != list(range(sizes[e])))
    say(f"{len(experiments)} catalogs of frozen draws; {len(sampled)} read other rows than their catalog's first ones, "
        f"labelled by the catalog row each reads: {', '.join(sampled) or 'none'}")
    gone = {e: len(w) for e, w in without.items() if w}
    say(f"{sum(gone.values())} problems have no index and are left out: "
        + (", ".join(f"{e} {n}" for e, n in sorted(gone.items())) or "none"))
    return {"sizes": sizes, "benchmarks": benchmarks, "subsets": subsets, "types": types, "without_index": without}


def main() -> int:
    from srbf import timing_order as to

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", required=True, help="a run config naming every catalog of the suite")
    ap.add_argument("--seed", type=int, help="the order's seed, required to build: the first 4 bytes (big-endian) of "
                    "sha256('srbf timing order ' + the release's name), fixed before the first build and never "
                    "redrawn (Release 2026-12: 3717154459)")
    ap.add_argument("--out", help="where the manifest goes")
    ap.add_argument("--check", metavar="MANIFEST", help="check an existing manifest against the config and exit")
    a = ap.parse_args()
    meta = suite_metadata(a.config)
    if a.check:
        manifest = json.loads(Path(a.check).read_text())
        bad = to.check_order(manifest, weights_from=meta)
        for line in bad:
            print(f"  {line}")
        print(f"{'OK' if not bad else 'FAILED'}: {manifest.get('suite_size')} problems, seed {manifest.get('seed')}, "
              f"{len(bad)} check(s) failed")
        return 1 if bad else 0
    if a.seed is None or not a.out:
        sys.exit("--seed and --out are required to build")
    manifest = to.build_order(to.suite_problems(**meta), a.seed, source=str(a.config))
    out = Path(a.out)
    if out.exists():
        old = json.loads(out.read_text())
        if old != manifest:
            sys.exit(f"{out} exists and is not the order of {a.config} with seed {a.seed}; it is never overwritten")
        print(f"kept {out}: it is the order of {a.config} with seed {a.seed}")
        return 0
    bad = to.check_order(manifest, weights_from=meta)
    if bad:
        sys.exit("the built order fails its own gate:\n  " + "\n  ".join(bad))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=None, separators=(",", ":")) + "\n")
    tmp.replace(out)
    print(f"{manifest['suite_size']} problems in {len(manifest['catalogs'])} catalogs; per prefix "
          + "; ".join(f"{m}: {d}" for m, d in manifest["per_prefix"].items()) + f"; manifest {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
