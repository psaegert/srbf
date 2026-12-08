"""Write the frozen set of a dev id into src/srbf/frozen_paths.py (see that module).

    python scripts/freeze_paths.py 2026-12.dev_2                  # the tag day: freeze everything
    python scripts/freeze_paths.py 2026-12.dev_2 --add            # add what is new (a method, a lock), move nothing
    python scripts/freeze_paths.py 2026-12.dev_2 --update methods/pysr [--update ...]   # rewrite named entries

Run it from the checkout, with srbf installed from it (``pip install -e .``). It refuses to change an existing entry
that is not named with --update, so a frozen set changes only where a pull request says it does.
"""
from __future__ import annotations

import argparse
import pprint
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "src" / "srbf" / "frozen_paths.py"


def render(frozen: dict) -> str:
    head, _, _ = OUT.read_text().partition("FROZEN:")
    return head + "FROZEN: dict[str, dict[str, dict[str, str]]] = " + pprint.pformat(frozen, width=120, sort_dicts=True) + "\n"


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
    frozen, refused = merge(FROZEN.get(args.dev, {}), freeze(root, REPO), add=args.add, update=args.update)
    if refused:
        print(f"{args.dev}: nothing written:", *refused, sep="\n  ", file=sys.stderr)
        return 1
    OUT.write_text(render({**FROZEN, args.dev: frozen}))
    print(f"{OUT.relative_to(REPO)}: {args.dev}, " + ", ".join(f"{len(v)} {k}" for k, v in frozen.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
