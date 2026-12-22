"""Whether a result file may be turned into numbers: what ``srbf run``, ``status``, ``merge``, ``analyze`` and
``table`` check in a file before they call it done or read it.

**Problems srbf itself failed.** A row whose ``error_class`` is ``infra`` is no answer of the method and no failure of
it either: the method never got to answer. Counted as a miss it would lower the method's numbers for a fault of the
campaign, so a file that holds such a row is not done. It is to be run again whole, once the cause is fixed.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Any, Iterable, Mapping

#: What to do with a file that holds problems srbf itself failed.
RUN_AGAIN = ("Fix the cause, then run each again from scratch: srbf run --no-resume, with --experiment, --sweep-filter "
             "and --shard naming the run")

#: Part of the key under which :func:`file_facts` keeps a file's facts: raised whenever the facts change.
_FACTS_VERSION = 1


def infra_rows(snapshot: Mapping[str, Any]) -> int:
    """How many rows of a result file srbf itself failed (``error_class: infra``); 0 for a file written before srbf
    recorded the class."""
    return sum(kind == "infra" for kind in snapshot.get("error_class") or ())


def listed(lines: Iterable[str], most: int = 20) -> str:
    """``lines`` indented, one below the other; beyond ``most`` the last line says how many were left out."""
    lines = list(lines)
    left_out = [f"and {len(lines) - most} more"] if len(lines) > most else []
    return "\n".join(f"  {line}" for line in [*lines[:most], *left_out])


def infra_message(counts: Mapping[str, int]) -> str:
    """The files that hold problems srbf itself failed (file -> how many), named with their counts."""
    held = {name: count for name, count in counts.items() if count}
    return (f"{len(held)} result file(s) hold problems that srbf itself failed (error_class infra), which say nothing "
            f"about the method:\n" + listed(f"{name}: {count} row(s)" for name, count in held.items()))


def _facts(path: str) -> dict[str, Any]:
    with open(path, "rb") as handle:
        snapshot = pickle.load(handle)
    return {"infra": infra_rows(snapshot)}


def file_facts(files: Iterable[str], cache_dir: str | None = None) -> dict[str, dict[str, Any]]:
    """What ``srbf table`` checks of every result file before it judges any: ``infra``, the rows srbf itself failed.
    Reading them means reading the file; with ``cache_dir`` they are kept per file (path, size, modification time)
    under ``<cache_dir>/checks``. A file that cannot be read (one that is still being copied) is left out: the table
    reports it."""
    out: dict[str, dict[str, Any]] = {}
    for name in files:
        stat = os.stat(name)
        state = f"{_FACTS_VERSION}|{os.path.abspath(name)}|{stat.st_size}|{stat.st_mtime_ns}"
        key = hashlib.sha256(state.encode()).hexdigest()
        side = Path(cache_dir, "checks", key[:2], f"{key}.json") if cache_dir else None
        if side is not None and side.exists():
            out[name] = json.loads(side.read_text(encoding="utf-8"))
            continue
        try:
            out[name] = _facts(name)
        except (OSError, EOFError, pickle.UnpicklingError):
            continue
        if side is not None:
            side.parent.mkdir(parents=True, exist_ok=True)
            tmp = side.with_name(f"{side.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(out[name]), encoding="utf-8")
            os.replace(tmp, side)
    return out


__all__ = ["RUN_AGAIN", "file_facts", "infra_message", "infra_rows", "listed"]
