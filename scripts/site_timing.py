"""Build the results site's time axis (timing.json) from the timing ladder's result files.

The site places a method's budget on a time axis only with seconds measured on the reference machine, on the suite's
timing order (scripts/run_timing_ladder.py --order). Each budget's file is read as the ladder reads it: the rule of
srbf.timing_order.next_step names the problems the budget is timed on and gives its time, the mean log10 time of each
problem type's answered fits (weighted by w / lambda, w the problem's weight in the srbf average over the whole suite),
averaged over the types at the types' weights (docs/headline.md, A budget's time). A budget whose ladder has not
finished is left out and named in __provenance__.

  site_timing.py --order <root>/data/timing_order.json --out timing.json \\
      --timed KEY=<root>/results/evaluation/timing/<model-name>/order [--timed ...] [--machine TEXT]

KEY is the method's key on the site; the directory holds one file per budget, its name ending in _<budget>.pkl.

timing.json holds {KEY: {budget: seconds}}; "__labels__", {KEY: {budget: text}}, what every surface shows beside a budget's
time: "timed on k of 4 types" where a type had fewer than 4 answered fits, and why a budget has no time where none had
4; "note", the time axis's note; and "__provenance__", the order (SHA-256, seed, problems), and per budget the prefix it
ended on, its fits and how many of them were answered.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_timing_ladder import budget_step  # noqa: E402

from srbf.frozen_draws import sha256_file  # noqa: E402
from srbf.timing_order import check_order, segment_rows  # noqa: E402

#: The machine the site's times are measured on (--machine names another).
REFERENCE_MACHINE = "one workstation (16 CPU cores, one RTX 4090 GPU)"
#: The time axis's note: the machine, and the suite's problems with an index (the order's).
NOTE = ("Measured on {machine}, one problem at a time. All methods are timed on problems in the same random order: a "
        "budget that needs more than a minute per problem on at least the first 40, a faster one on more, up to all "
        "{problems:,}. "
        "The time of a slow budget is therefore the less certain one. "
        "Each time is the geometric mean over the problems where the method returned a usable formula, and the four "
        "problem types count equally.")
_BUDGET = re.compile(r"_0*(\d+)\.pkl$")


def budget_files(directory: Path) -> dict[int, Path]:
    """{budget: its result file} of a ladder's directory: every file whose name ends in ``_<budget>.pkl``."""
    out: dict[int, Path] = {}
    for path in sorted(directory.glob("*.pkl")):
        found = _BUDGET.search(path.name)
        if not found:
            continue
        budget = int(found.group(1))
        if budget in out:
            raise ValueError(f"{directory}: {out[budget].name} and {path.name} both name budget {budget}")
        out[budget] = path
    if not out:
        raise ValueError(f"{directory} holds no result file of a timing ladder (<name>_<budget>.pkl)")
    return out


def build(order: Path, timed: dict[str, Path], machine: str = REFERENCE_MACHINE) -> dict[str, Any]:
    """The content of timing.json for the methods of ``timed`` ({KEY: its ladder's directory}) on the timing order in
    the file ``order``; ``machine`` describes where the times were measured, for the note."""
    manifest = json.loads(order.read_text(encoding="utf-8"))
    wrong = check_order(manifest)
    if wrong:
        raise ValueError(f"{order} is no timing order: {'; '.join(wrong)}")
    sha256 = sha256_file(order)
    seconds: dict[str, dict[str, float]] = {}
    labels: dict[str, dict[str, str]] = {}
    fits: dict[str, dict[str, dict[str, int]]] = {}
    unfinished: dict[str, list[int]] = {}
    for key, directory in timed.items():
        for budget, path in sorted(budget_files(directory).items()):
            try:
                step = budget_step(manifest, sha256, path)
            except ValueError as refusal:
                raise ValueError(f"{path}: {refusal}") from None
            outcome = step.outcome
            if outcome is None:
                unfinished.setdefault(key, []).append(budget)
                continue
            if outcome.seconds is not None:
                seconds.setdefault(key, {})[str(budget)] = float(f"{outcome.seconds:.6g}")
            if outcome.label is not None:
                labels.setdefault(key, {})[str(budget)] = outcome.label
            timed_on = set(segment_rows(manifest, step.segments)).difference(step.left_out)
            fits.setdefault(key, {})[str(budget)] = {"prefix": outcome.prefix, "fits": len(timed_on),
                                                     "answered": sum(outcome.answered.values())}
    problems = int(manifest["suite_size"])
    return {**seconds, "__labels__": labels, "note": NOTE.format(machine=machine, problems=problems),
            "__provenance__": {"order": {"sha256": sha256, "seed": manifest["seed"], "problems": problems}, "budgets": fits,
                               "unfinished": unfinished, "updated": dt.datetime.now().strftime("%Y-%m-%d %H:%M")}}


def _pairs(specs: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for spec in specs:
        key, sep, path = spec.partition("=")
        if not sep or key in out or key in ("__labels__", "note", "__provenance__"):
            sys.exit(f"--timed takes KEY=DIR, each KEY once, got {spec!r}")
        out[key] = Path(path)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--order", required=True, help="the suite's timing order (scripts/build_timing_order.py)")
    ap.add_argument("--timed", action="append", required=True, metavar="KEY=DIR", help="a method's timing ladder on the order")
    ap.add_argument("--machine", default=REFERENCE_MACHINE,
                    help=f"where the times were measured, for the page's note (default: {REFERENCE_MACHINE!r})")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    try:
        timing = build(Path(a.order), _pairs(a.timed), a.machine)
    except ValueError as refusal:
        sys.exit(str(refusal))
    tmp = a.out + ".tmp"
    Path(tmp).write_text(json.dumps(timing, indent=1) + "\n")
    os.replace(tmp, a.out)
    done, open_ = timing["__provenance__"]["budgets"], timing["__provenance__"]["unfinished"]
    for key in _pairs(a.timed):
        beside = "".join(f"; budget {b}: {text}" for b, text in timing["__labels__"].get(key, {}).items())
        print(f"{key}: {len(done.get(key, {}))} budgets timed{beside}"
              + (f"; not finished: {', '.join(map(str, open_[key]))}" if key in open_ else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
