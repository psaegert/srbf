"""Replay a release's answers on the first problems of every experiment and check them against its frozen set.

    # 0. the fixed subset (once per release; the list is committed under configs/answer_replay/)
    python scripts/answer_replay.py pick 15 board/pysr.yaml board/pysr_data.yaml > configs/answer_replay/2026-12.txt
    # 1. replay configs from the release's run configs (one per config; first rung, first 4 problems per experiment)
    python scripts/answer_replay.py config board/pysr.yaml board/pysr_data.yaml --problems 4 --out RESULTS \
        --configs CONFIGS --experiments configs/answer_replay/2026-12.txt
    # 2. run each written config with srbf run (on the release's reference partition), then collect the answers
    python scripts/answer_replay.py collect RESULTS --write answers.json
    # the tag day: two runs of the same code give the frozen set's answers group (scripts/freeze_paths.py --answers)
    python scripts/answer_replay.py probe first.json second.json --write probe.json
    # a later candidate: its answers against the frozen group (and, row by row, against the run that froze it)
    python scripts/answer_replay.py check answers.json --frozen 2026-12.dev_2 [--reference first.json]

``check`` exits 1 when a repeatable method's answers moved or a frozen method is missing, and names the methods frozen
as unrepeatable (the fingerprints and the request replay hold those). See :mod:`srbf.answer_replay`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _read(path: str) -> dict:
    return json.loads(Path(path).read_text())


def _write(data: dict, path: str | None) -> None:
    text = json.dumps(data, indent=1, sort_keys=True)
    if path:
        Path(path).write_text(text + "\n")
    else:
        print(text)


def main(argv: list[str] | None = None) -> int:
    from srbf import answer_replay as ar

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("config", help="write a replay config per run config")
    p.add_argument("config", nargs="+")
    p.add_argument("--problems", type=int, default=4, help="problems per experiment (default 4)")
    p.add_argument("--out", required=True, help="where the replay writes its result files")
    p.add_argument("--configs", required=True, help="where the replay configs are written")
    p.add_argument("--experiments", metavar="FILE",
                   help="replay only the experiments named in FILE (one per line; a name no config has is an error)")
    p = sub.add_parser("pick", help="the fixed subset: N experiments of each config, spread evenly by name")
    p.add_argument("n", type=int)
    p.add_argument("config", nargs="+")
    p = sub.add_parser("collect", help="the answers of a replay's result files")
    p.add_argument("results")
    p.add_argument("--write")
    p = sub.add_parser("probe", help="two runs of the same code as the frozen answers group")
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("--write")
    p = sub.add_parser("check", help="a run's answers against a frozen set's answers group")
    p.add_argument("answers")
    p.add_argument("--frozen", required=True, metavar="DEV", help="the dev id whose frozen set holds the answers")
    p.add_argument("--reference", help="the answers of the run that froze them, to name the rows that moved")
    args = parser.parse_args(argv)

    if args.command == "config":
        import yaml

        Path(args.configs).mkdir(parents=True, exist_ok=True)
        wanted = None
        if args.experiments:
            wanted = set(ar.read_experiments(args.experiments))
            known = set()
            for config in args.config:
                known |= set(ar.load_experiments(config))
            if wanted - known:
                print(f"experiments no config has: {', '.join(sorted(wanted - known))}", file=sys.stderr)
                return 1
        for config in args.config:
            names = None if wanted is None else [n for n in ar.load_experiments(config) if n in wanted]
            if names == []:
                continue
            method, replay = ar.replay_config(config, problems=args.problems, out_dir=args.out, experiments=names)
            path = Path(args.configs) / f"{ar.method_file(method)}__{Path(config).stem}.yaml"
            path.write_text(yaml.safe_dump(replay, sort_keys=False))
            print(f"{method}\t{len(replay['experiments'])} experiments\t{path}")
        return 0
    if args.command == "pick":
        for config in args.config:
            print(f"# {args.n} of {Path(config).name}")
            print("\n".join(ar.pick(ar.load_experiments(config), args.n)))
        return 0
    if args.command == "collect":
        found = ar.answers(args.results)
        for method, entry in found.items():
            print(f"{method}\t{len(entry['rows'])} rows\t{entry['digest']}\t{', '.join(entry['processors'])}",
                  file=sys.stderr)
        _write(found, args.write)
        return 0
    if args.command == "probe":
        first, second = _read(args.first), _read(args.second)
        for name in sorted(set(first) ^ set(second)):
            print(f"in one run only: {name}", file=sys.stderr)
        frozen = ar.probe(first, second)
        for name, value in frozen.items():
            print(f"{name}\t{value}", file=sys.stderr)
        held_by_parts_1_2 = ar.unrepeatable(frozen)
        print(f"unrepeatable ({len(held_by_parts_1_2)} of {len(frozen)}): "
              f"{', '.join(held_by_parts_1_2) if held_by_parts_1_2 else 'none'}", file=sys.stderr)
        _write(frozen, args.write)
        return 0
    from srbf.frozen_paths import FROZEN

    group = (FROZEN.get(args.frozen) or {}).get("answers")
    if not group:
        print(f"{args.frozen}: the frozen set holds no answers", file=sys.stderr)
        return 1
    current = _read(args.answers)
    result = ar.check(group, current)
    for kind, methods in result.items():
        for method in methods:
            print(f"{kind}: {method}")
    if args.reference:
        moved = ar.compare(_read(args.reference), current, result["moved"])
        for name, rows in moved.items():
            for kind, keys in rows.items():
                for key in keys:
                    print(f"  {name} {kind}: {key}")
    print("answers as frozen" if not (result["moved"] or result["missing"]) else "answers moved")
    return 1 if result["moved"] or result["missing"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
