"""Re-check the acceptance of frozen draws with another SimpliPy engine, from the run's journals, without running the oracle.

Reads the journals ``accept_frozen_draws.py`` wrote (every shard of the run) and the run's catalogs (the same
``--plan`` or catalog names), takes the new engine for every role the run's engines had (it compiles the catalogs, it
is the oracle's engine and the judge's), and writes a report that says, per problem, whether its frozen choice stands,
changes (and to what), or needs the oracle again (``srbf.draw_acceptance.recheck_acceptance``). Nothing the run wrote
is changed: the journals, the attempts document and the rendered draws stay as they are.

  recheck_acceptance.py --plan plan.json --journal journals/*.jsonl --engine acj-4-llm_0.15 --out recheck.json
  recheck_acceptance.py CATALOG [CATALOG ...] --journal j.jsonl --engine NAME --out recheck.json [--attempts attempts.json]

Exit status 0 when every choice stands, 1 when some change or need the oracle again.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    from srbf.draw_acceptance import recheck_acceptance

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("catalogs", nargs="*", help="catalog references (instead of --plan)")
    ap.add_argument("--plan", help="the run's render plan: {catalogs: [...], ids: {catalog: [...]}}")
    ap.add_argument("--journal", nargs="+", required=True, metavar="JOURNAL", help="the run's journals (every shard)")
    ap.add_argument("--engine", required=True, help="the new SimpliPy engine (a name or a config path)")
    ap.add_argument("--attempts", help="the run's attempts document, to check that it lists the journals' choices")
    ap.add_argument("--out", required=True, help="the report to write")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    refs, ids = list(a.catalogs), {}
    if a.plan:
        plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
        refs, ids = refs + list(plan["catalogs"]), dict(plan.get("ids") or {})
    if not refs:
        ap.error("name catalogs or give --plan")
    report = recheck_acceptance(refs, a.journal, engine=a.engine, ids=ids, attempts=a.attempts, out=a.out, jobs=a.jobs)
    listed = [p for p in report["problems"] if p["status"] != "unchanged"]
    for p in listed[:20]:
        old, new = p["old"] or {}, p["new"] or {}
        print(f"  {p['status']:<7} {p['catalog']}/{p['eq_id']} (repeat {p['repeat']}): {p['reason']}; "
              f"attempt {old.get('attempt')} {old.get('outcome')} -> "
              + (f"attempt {new.get('attempt')} {new.get('outcome')}" if p["new"] else f"run again from attempt {p['resume_at']}"))
    if len(listed) > 20:
        print(f"  ... {len(listed) - 20} more in {a.out}")
    return 1 if listed else 0


if __name__ == "__main__":
    sys.exit(main())
