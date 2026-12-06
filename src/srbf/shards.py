"""Sharding one run across processes: the shard's slice of a catalog, its output name, the merge.

A unit of work that is too long for one GPU (erbench-syneq at 16,384 choices: 5,301 problems at
two to three minutes each) is split by ``srbf run --shard K/N``: shard ``K`` evaluates every
``N``-th problem starting at ``K`` (interleaved, so the shards balance across a catalog's
ordering), writes ``<output>.shard-K-of-N.<ext>`` and resumes on its own. ``srbf merge`` puts the
shards back into the unsharded output file the analysis reads. Each shard's ``__meta__`` carries
``shard: {index, count}``; the merged file carries ``shards`` instead.
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from srbf.paths import substitute_root_path

from srbf.store import ResultStore

_SHARD_SUFFIX = re.compile(r"\.shard-(\d+)-of-(\d+)$")


def parse_shard(text: str) -> tuple[int, int]:
    """``"K/N"`` -> ``(K, N)`` with ``0 <= K < N``."""
    parts = str(text).split("/")
    if len(parts) != 2 or not all(p.strip().isdigit() for p in parts):
        raise ValueError(f"--shard expects K/N with two non-negative integers, got {text!r}")
    index, count = int(parts[0]), int(parts[1])
    if count < 1 or index >= count:
        raise ValueError(f"--shard K/N needs 0 <= K < N, got {text!r}")
    return index, count


def shard_share(total: int, index: int, count: int) -> int:
    """How many of ``total`` interleaved problems fall to shard ``index`` of ``count``."""
    if total <= 0:
        return 0
    return len(range(index, int(total), count))


def shard_output_path(path: str, index: int, count: int) -> str:
    """``results/x/choices_016384.pkl`` -> ``results/x/choices_016384.shard-0-of-4.pkl``."""
    p = Path(path)
    return str(p.with_name(f"{p.stem}.shard-{index}-of-{count}{p.suffix}"))


def _load(path: str) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    resolved = Path(substitute_root_path(str(path)))
    with resolved.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path}: not a results mapping")
    meta = dict(payload.get("__meta__") or {})
    rows = {k: list(v) for k, v in payload.items() if k != "__meta__"}
    return rows, meta


def shard_files(path: str) -> list[str]:
    """The shard files of the output ``path`` (``<stem>.shard-K-of-N<suffix>`` next to it, any K and N), sorted."""
    p = Path(substitute_root_path(str(path)))
    pattern = re.compile(re.escape(p.stem) + r"\.shard-(\d+)-of-(\d+)" + re.escape(p.suffix) + "$")
    if not p.parent.is_dir():
        return []
    return sorted(str(f) for f in p.parent.iterdir() if pattern.fullmatch(f.name))


def read_shards(paths: Sequence[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The shard files ``paths`` of one run as one snapshot, in memory, as :func:`merge_shards` would write it (rows
    ordered by ``eval_row_index``, ``__meta__`` with ``shards``), and the summary; shards may be missing (the summary
    names them)."""
    merged, meta, summary = _combine(paths, allow_partial=True)
    return {**merged, "__meta__": meta}, summary


def merge_shards(paths: Sequence[str], output: str, *, allow_partial: bool = False) -> dict[str, Any]:
    """Merge shard result files into ``output``; returns a summary of what was merged.

    Every input must carry ``__meta__.shard`` with one common ``count``; indices must be distinct
    and, unless ``allow_partial``, complete. Rows are concatenated and ordered by
    ``eval_row_index`` (which must be disjoint across shards). The shards that hold rows must be one
    run (:data:`RUN_IDENTITY`); their columns are joined, with None where a shard has no row that
    carried a column (:func:`_join_columns`). Shards that read frozen draws must have read the same
    file (``draws_sha256``).
    """
    merged, base_meta, summary = _combine(paths, allow_partial=allow_partial)
    ResultStore(merged).save(output, meta=base_meta)
    return {"output": str(output), **summary}


def _combine(paths: Sequence[str], *, allow_partial: bool) -> tuple[dict[str, list[Any]], dict[str, Any], dict[str, Any]]:
    """The rows, the ``__meta__`` and the summary of the shard files ``paths`` merged (:func:`merge_shards`)."""
    if not paths:
        raise ValueError("merge_shards: no shard files given")
    loaded: list[tuple[int, dict[str, list[Any]], dict[str, Any], str]] = []
    count: int | None = None
    for path in paths:
        rows, meta = _load(path)
        shard = meta.get("shard")
        if not isinstance(shard, Mapping) or "index" not in shard or "count" not in shard:
            raise ValueError(f"{path}: __meta__.shard is missing; only files written by `srbf run --shard` merge")
        index, this_count = int(shard["index"]), int(shard["count"])
        if count is None:
            count = this_count
        elif this_count != count:
            raise ValueError(f"{path}: shard count {this_count} differs from {count}")
        loaded.append((index, rows, meta, str(path)))
    assert count is not None
    indices = [index for index, _, _, _ in loaded]
    if len(set(indices)) != len(indices):
        raise ValueError(f"duplicate shard indices: {sorted(indices)}")
    missing = sorted(set(range(count)) - set(indices))
    if missing and not allow_partial:
        raise ValueError(f"missing shards {missing} of {count}; pass --allow-partial to merge what is there")
    # A shard without problems (fewer problems than shards) is a member of the run with nothing to add.
    filled = [item for item in loaded if any(len(values) for values in item[1].values())]
    _check_one_run(filled)
    merged = _join_columns([rows for _, rows, _, _ in sorted(filled, key=lambda item: item[0])],
                           order=[rows for _, rows, _, _ in filled] or [loaded[0][1]])
    if "draws_sha256" in merged and len(set(merged["draws_sha256"])) > 1:
        raise ValueError("shards read different frozen draws (draws_sha256 differs across the inputs)")
    if "eval_row_index" in merged:
        order = merged["eval_row_index"]
        if len(set(order)) != len(order):
            raise ValueError("shards overlap: eval_row_index values repeat across the inputs")
        permutation = sorted(range(len(order)), key=lambda i: order[i])
        merged = {column: [values[i] for i in permutation] for column, values in merged.items()}
    base_meta = {k: v for k, v in loaded[0][2].items() if k != "shard"}
    base_meta["shards"] = {"count": count, "merged": sorted(indices), "partial": bool(missing),
                           "sources": [Path(p).name for _, _, _, p in sorted(loaded, key=lambda item: item[0])]}
    n_rows = len(next(iter(merged.values()))) if merged else 0
    return merged, base_meta, {"rows": n_rows, "shards": sorted(indices), "count": count, "missing": missing}


#: The ``__meta__`` entries that make shard files one run: srbf's version and commit (with its uncommitted diff), the
#: config's hash, the frozen draws, the experiment and the protocol. A shard written without one of them (an older
#: srbf) compares as None. Where a shard runs (``system``), when (``timestamp``), how long its setup took (``setup``)
#: and its ``shard`` entry may differ.
RUN_IDENTITY: tuple[tuple[str, ...], ...] = (
    ("env", "srbf"), ("git", "commit"), ("git", "tracked_diff_sha"), ("config_sha",), ("draws", "sha256"),
    ("experiment",), ("protocol_dev",),
)


def _identity(meta: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path in RUN_IDENTITY:
        value: Any = meta
        for key in path:
            value = value.get(key) if isinstance(value, Mapping) else None
        out[".".join(path)] = value
    return out


def _check_one_run(filled: Sequence[tuple[int, dict[str, list[Any]], dict[str, Any], str]]) -> None:
    """Refuse shards that hold rows and are not one run (:data:`RUN_IDENTITY`). A shard without rows adds nothing, and
    a finished run that finds its shard empty writes the file before it collects provenance, so it is not compared."""
    if not filled:
        return
    reference, first = _identity(filled[0][2]), filled[0][3]
    for _, _, meta, path in filled[1:]:
        differ = sorted(key for key, value in _identity(meta).items() if value != reference[key])
        if differ:
            raise ValueError(f"{path}: not the same run as {first} ({', '.join(differ)} differ)")


def _join_columns(shards: Sequence[Mapping[str, list[Any]]], *, order: Sequence[Mapping[str, list[Any]]]) -> dict[str, list[Any]]:
    """The rows of ``shards`` (one run, in this order) as one table. A ResultStore writes a column once a row carries
    it and stores None in it for the rows that do not (``error_detail`` exists where a worker failure left a message),
    so a shard without such a row has no such column: the join stores None for its rows, as the unsharded run does.
    The columns come in the order of ``order`` (the shards as given), first appearance first."""
    columns = list(dict.fromkeys(column for rows in order for column in rows))
    merged: dict[str, list[Any]] = {column: [] for column in columns}
    for rows in shards:
        n = max((len(values) for values in rows.values()), default=0)
        for column in columns:
            merged[column].extend(rows[column] if column in rows else [None] * n)
    return merged


__all__ = ["merge_shards", "parse_shard", "read_shards", "shard_files", "shard_output_path", "shard_share"]
