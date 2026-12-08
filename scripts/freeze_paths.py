"""Write the frozen set of a dev id into src/srbf/frozen_paths.py (see that module).

    python scripts/freeze_paths.py 2026-12.dev_2                  # the tag day: freeze everything
    python scripts/freeze_paths.py 2026-12.dev_2 --add            # add what is new (a method, a lock), move nothing
    python scripts/freeze_paths.py 2026-12.dev_2 --update methods/pysr [--update ...]   # rewrite named entries
    python scripts/freeze_paths.py 2026-12.dev_2 --answers probe.json   # with the answer replay's group

Run it from the checkout, with srbf installed from it (``pip install -e .``). It refuses to change an existing entry
that is not named with --update, so a frozen set changes only where a pull request says it does; a rung added to a
config is not a change (its frozen rungs are all still there) and joins with --add. ``--answers`` takes the output of
``scripts/answer_replay.py probe`` (two replays of the same code on the release's reference partition).

It writes nothing while a lock the frozen set relies on is missing (:data:`REQUIRED_LOCKS`: the fingerprints leave
library versions to the locks, so the environments srbf itself runs in need theirs), or while a shipped config names a
method no fingerprint covers (a ``package.module:function`` type, a worker given by path).
"""
from __future__ import annotations

import argparse
import json
import pprint
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "src" / "srbf" / "frozen_paths.py"
#: The locks of the environments srbf runs methods in itself: the runner's (every worker method's answer passes
#: through it) and those of the two in-process methods.
REQUIRED_LOCKS = ("scripts/envs/srbf-runner-requirements.txt", "scripts/envs/e2e-requirements.txt",
                  "scripts/envs/nesymres-requirements.txt")


def preflight(repo: Path, root: Path) -> list[str]:
    """Why no frozen set may be written from this checkout (empty when one may)."""
    from srbf.answer_path import unfingerprinted_configs, unpinned_configs

    problems = [f"missing lock: {lock}" for lock in REQUIRED_LOCKS if not (repo / lock).is_file()]
    problems += [f"no fingerprint for the method of {offender}" for offender in unfingerprinted_configs(repo, root)]
    problems += [f"no pinned checkpoint: {offender}" for offender in unpinned_configs(repo)]
    return problems


def render(frozen: dict) -> str:
    """The module: its docstring as it stands, the frozen sets, and per dev id that froze answers the methods frozen as
    unrepeatable (:data:`srbf.frozen_paths.UNREPEATABLE`)."""
    from srbf.answer_replay import unrepeatable

    head, _, _ = OUT.read_text().partition("FROZEN:")
    names = {dev: unrepeatable(entry["answers"]) for dev, entry in sorted(frozen.items()) if "answers" in entry}
    return (head + "FROZEN: dict[str, dict[str, dict[str, str]]] = " + pprint.pformat(frozen, width=120, sort_dicts=True)
            + "\n\n#: Per dev id that froze answers, the methods frozen as ``unrepeatable`` (written with the set, from its "
            "answers group).\nUNREPEATABLE: dict[str, list[str]] = " + pprint.pformat(names, width=120) + "\n")


def answers_summary(dev: str, frozen: dict) -> str:
    """What the set holds of the methods' answers, for the owner to read when it is written: the unrepeatable methods
    by name, since only parts 1 and 2 (fingerprint, request replay) hold them."""
    from srbf.answer_replay import unrepeatable

    group = frozen.get("answers")
    if group is None:
        return f"{dev}: no answers frozen (scripts/answer_replay.py probe, then --answers)"
    names = unrepeatable(group)
    return (f"{dev}: answers of {len(group) - len(names)} of {len(group)} methods frozen; unrepeatable, held by their "
            f"fingerprint and request replay only: {', '.join(names) if names else 'none'}")


def merge(old: dict, now: dict, *, add: bool = False, update: list[str] | tuple[str, ...] = ()) -> tuple[dict, list[str]]:
    """The frozen set to write, and why it may not be written (empty when it may). With no ``old`` set, ``now`` is
    frozen whole; with one, only new entries (``add``) and the entries named in ``update`` change."""
    if not old:
        if add or update:
            return {}, ["not frozen yet: freeze it without --add/--update first"]
        return now, []
    if not (add or update):
        return {}, ["frozen already: name the entries that change with --update, or add new ones with --add"]
    frozen = {group: dict(entries) for group, entries in old.items()}
    refused = []
    for group, entries in now.items():
        for key, digest in entries.items():
            before = frozen.setdefault(group, {}).get(key)
            if before is None:
                if add:
                    frozen[group][key] = digest
            elif group == "configs" and before != digest and set(before.split(",")) <= set(digest.split(",")):
                if add:  # rungs added, none changed
                    frozen[group][key] = digest
            elif before != digest:
                if f"{group}/{key}" in update:
                    frozen[group][key] = digest
                else:
                    refused.append(f"moved, not named with --update: {group}/{key}")
    for name in update:
        group, _, key = name.partition("/")
        if key not in now.get(group, {}):
            refused.append(f"--update {name}: no such entry")
    return frozen, refused


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dev")
    parser.add_argument("--add", action="store_true", help="add new entries to an existing frozen set")
    parser.add_argument("--update", action="append", default=[], metavar="GROUP/KEY")
    parser.add_argument("--answers", metavar="PROBE.json", help="the answers group (scripts/answer_replay.py probe)")
    args = parser.parse_args(argv)

    import srbf
    from srbf.answer_path import freeze
    from srbf.frozen_paths import FROZEN
    from srbf.releases import dev_key

    dev_key(args.dev)
    root = Path(srbf.__file__).resolve().parent
    if root != REPO / "src" / "srbf":
        print(f"srbf is imported from {root}, not from this checkout; install it with pip install -e .", file=sys.stderr)
        return 1
    problems = preflight(REPO, root)
    if problems:
        print(f"{args.dev}: nothing written:", *problems, sep="\n  ", file=sys.stderr)
        return 1
    answers = json.loads(Path(args.answers).read_text()) if args.answers else None
    frozen, refused = merge(FROZEN.get(args.dev, {}), freeze(root, REPO, replay=True, answers=answers), add=args.add,
                            update=args.update)
    if refused:
        print(f"{args.dev}: nothing written:", *refused, sep="\n  ", file=sys.stderr)
        return 1
    OUT.write_text(render({**FROZEN, args.dev: frozen}))
    print(f"{OUT.relative_to(REPO)}: {args.dev}, " + ", ".join(f"{len(v)} {k}" for k, v in frozen.items()))
    print(answers_summary(args.dev, frozen))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
