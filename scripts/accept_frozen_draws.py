"""Choose each problem's frozen draw: the first seeded attempt on which srbf's oracle and judge recover its formula.

Writes the attempts document that ``symbolic-data render-draws --attempts`` (or symbolic-data's
``tools/catalog_build/render_draws.py --attempts``) renders with; ``srbf.draw_acceptance`` holds the rule. The catalogs
come from a plan (``render_draws.py --plan``: the release catalogs and their frozen ids) or are named directly. The
oracle is the ``oracle`` adapter of ``--config`` (the oracle's scaling config), at most ``--n-restarts`` seeded restarts
and ``srbf.headline.T_MAX`` (1,000) CPU seconds of this machine per attempt, stopping at the first restart that recovers
the held-out points and is recognized by the judge. The journal holds one line per attempt: a run started again on it
resumes in the middle of a problem. Each line also keeps what a later re-check with another engine needs (the ground
truth's canonical forms and the refits the judge read): ``recheck_acceptance.py`` reads the journals. The document
gives each checked problem's outcome (accepted or formula_inherent); no outcome drops a problem.

  accept_frozen_draws.py --plan plan.json --out attempts.json --jobs 10 [--journal j.jsonl] [--timing t.json]
  accept_frozen_draws.py CATALOG [CATALOG ...] --out attempts.json

A run split into independent shards (one per array task, each resumable from its own journal), then merged:

  accept_frozen_draws.py --plan plan.json --shard K/N --journal journals/K.jsonl --out shards/K.json --jobs 16
  accept_frozen_draws.py --plan plan.json --merge journals/*.jsonl --out attempts.json

Shards take every N-th problem of the plan. With ``--longest-first`` the plan is first ordered by each problem's
seconds in an earlier run's journals, longest first, so that the shards share the long problems out evenly and start
them first; every shard of the run must get the same journals (the order goes into each journal's header). The
attempts document is the same in any order.

  accept_frozen_draws.py --plan plan.json --shard K/N --longest-first old/journals/*.jsonl --journal journals/K.jsonl ...
"""
from __future__ import annotations

import argparse
import functools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs/evaluation/scaling/oracle_srbf.yaml"


def main() -> None:
    from symbolic_data.draws import DrawsSettings

    from srbf.draw_acceptance import RULE, accept_draws, journal_seconds, merge_journals, oracle_check
    from srbf.headline import T_MAX

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("catalogs", nargs="*", help="catalog references (instead of --plan)")
    ap.add_argument("--plan", help="a render plan: {catalogs: [...], ids: {catalog: [...]}}")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="the oracle's scaling config")
    ap.add_argument("--n-restarts", type=int, default=1024, help="the most restarts the oracle gets on one attempt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--judge-engine", default="acj-4-llm_0.16")
    ap.add_argument("--out", required=True, help="the attempts document to write")
    ap.add_argument("--timing", help="write each problem's seconds here")
    ap.add_argument("--journal", help="append each problem's result here; a run started again on it resumes")
    ap.add_argument("--shard", help="K/N: judge only every N-th problem of the plan, starting at the K-th (0-based)")
    ap.add_argument("--merge", nargs="+", metavar="JOURNAL", help="write the document from these shards' journals")
    ap.add_argument("--longest-first", nargs="+", metavar="JOURNAL",
                    help="order the plan by each problem's seconds in these journals of an earlier run, longest first, "
                         "before --shard splits it")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    refs, ids = list(a.catalogs), {}
    if a.plan:
        plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
        refs, ids = refs + list(plan["catalogs"]), dict(plan.get("ids") or {})
    if not refs:
        ap.error("name catalogs or give --plan")
    rule = RULE.format(n_restarts=a.n_restarts, time_cap=T_MAX)
    if a.merge:
        summary = merge_journals(refs, a.out, a.merge, rule=rule, settings=DrawsSettings(), ids=ids)
        print(f"{summary['problems']} problems, {summary['checked']} checked, {summary['later_attempt']} on a later "
              f"attempt, {summary['formula_inherent']} formula-inherent -> {a.out}")
        return
    shard = None
    if a.shard:
        k, _, n = a.shard.partition("/")
        shard = (int(k), int(n))
    factory = functools.partial(oracle_check, a.config, a.n_restarts, a.seed, a.judge_engine)
    longest_first = journal_seconds(a.longest_first) if a.longest_first else None
    summary = accept_draws(refs, a.out, check_factory=factory, rule=rule, settings=DrawsSettings(), ids=ids, jobs=a.jobs,
                           journal=a.journal, shard=shard, longest_first=longest_first)
    if a.timing:
        Path(a.timing).write_text(json.dumps({k: v for k, v in summary.items()}, indent=1) + "\n", encoding="utf-8")
    print(f"{summary['problems']} problems, {summary['checked']} checked, {summary['later_attempt']} on a later attempt, "
          f"{summary['formula_inherent']} formula-inherent, "
          f"{summary['time']} attempts at the time cap, "
          f"{summary['wall_seconds']:.0f} s -> {a.out}")


if __name__ == "__main__":
    main()
