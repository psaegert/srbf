"""Write the unusable problems of an attempts document as drop-list rows.

A problem is unusable when no attempt within ``max_trials`` had usable data: every attempt failed check (a) (no data,
a target that is not finite, or an FVU that is not defined). Such a problem is dropped from the release; each row says
so in the form symbolic-data's drop record takes in (``srbf.draw_acceptance.unusable_drops``):

  {"catalog": ..., "eq_id": ..., "kind": "removed", "reason": "no usable data in any of 100 attempts: not_finite (100)"}

  acceptance_drops.py attempts.json --out drops.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    from srbf.draw_acceptance import unusable_drops

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("attempts", help="the attempts document (accept_frozen_draws.py --out)")
    ap.add_argument("--out", required=True, help="the drop-list rows to write (JSON)")
    a = ap.parse_args()
    rows = unusable_drops(a.attempts)
    Path(a.out).write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    print(f"{len(rows)} unusable problems -> {a.out}")


if __name__ == "__main__":
    main()
