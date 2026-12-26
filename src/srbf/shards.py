"""Sharding one run across processes: the shard's slice of a catalog, its output name, the merge.

A unit of work that is too long for one GPU (erbench-syneq at 16,384 choices: 5,301 problems at
two to three minutes each) is split by ``srbf run --shard K/N``: shard ``K`` evaluates every
``N``-th problem starting at ``K`` (interleaved, so the shards balance across a catalog's
ordering), writes ``<output>.shard-K-of-N.<ext>`` and resumes on its own. ``srbf merge`` puts the
shards back into the unsharded output file the analysis reads. Each shard's ``__meta__`` carries
``shard: {index, count, problems}`` (``problems``: how many the shard has, of which its file may hold fewer rows); the
merged file carries ``shards`` instead.
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from srbf.paths import substitute_root_path

from srbf.provenance import run_changes
from srbf.result_checks import RUN_AGAIN, OtherRun, infra_message, infra_rows, listed
from srbf.store import ResultStore

_SHARD_SUFFIX = re.compile(r"\.shard-(\d+)-of-(\d+)$")


class ShardsNotDone(ValueError):
    """Shards that belong together and are not ready to be merged: one is missing, was not finished, or is to be run
    again."""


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


#: The files a ``model_adapter`` block names that a run appends to while it runs.
LOG_KEYS = ("worker_log", "hang_log")


def shard_output_path(path: str, index: int, count: int) -> str:
    """``results/x/choices_016384.pkl`` -> ``results/x/choices_016384.shard-0-of-4.pkl``."""
    p = Path(path)
    return str(p.with_name(f"{p.stem}.shard-{index}-of-{count}{p.suffix}"))


def shard_logs(block: Mapping[str, Any], index: int, count: int) -> dict[str, Any]:
    """A ``model_adapter`` block for one shard: each log it names (:data:`LOG_KEYS`) carries the shard in its name, as
    the shard's result file does. Shards run at the same time, often on different nodes: each writes its own logs."""
    own = {key: shard_output_path(str(block[key]), index, count) for key in LOG_KEYS if block.get(key)}
    return {**block, **own}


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


def read_shards(paths: Sequence[str], *, allow_differing: Sequence[str] = ()) -> tuple[dict[str, Any], dict[str, Any]]:
    """The shard files ``paths`` of one run as one snapshot, in memory, as :func:`merge_shards` would write it (rows
    ordered by ``eval_row_index``, ``__meta__`` with ``shards``), and the summary; shards may be missing or not finished
    (the summary names them). ``allow_differing`` as in :func:`merge_shards`."""
    merged, meta, summary = _combine(paths, allow_partial=True, allow_differing=allow_differing, allow_infra=True)
    return {**merged, "__meta__": meta}, summary


def merge_shards(paths: Sequence[str], output: str, *, allow_partial: bool = False,
                 allow_differing: Sequence[str] = (), allow_infra: bool = False) -> dict[str, Any]:
    """Merge shard result files into ``output``; returns a summary of what was merged.

    Every input must carry ``__meta__.shard`` with one common ``count``; indices must be distinct
    and, unless ``allow_partial``, complete, and every shard finished (:func:`unfinished_shards`). A merge that went on
    without a shard or with an unfinished one is marked ``partial`` in ``__meta__['shards']``, and no run continues it
    (:func:`refuse_partial_merge`); it does not replace a file that holds more rows. A shard that an earlier srbf wrote does
    not say how many problems it has: the summary's ``unchecked`` names those whose end could not be checked. Rows are concatenated and ordered by
    ``eval_row_index`` (which must be disjoint across shards). The shards that hold rows must be one
    run (:data:`RUN_IDENTITY`); their columns are joined, with None where a shard has no row that
    carried a column (:func:`_join_columns`). Shards that read frozen draws must have read the same
    file (``draws_sha256``). A shard that holds problems srbf itself failed (``error_class: infra``) is to be run again,
    and is refused (:class:`ShardsNotDone`) unless ``allow_infra``.

    ``allow_differing`` names identity entries (``"run.sha256"``, ...: :func:`identity_keys`) that may
    differ between the shards, for a run whose shards were run again under changed settings. Every
    other entry must still agree. The merged ``__meta__`` then records every shard's identity
    (``shard_identities``), and the summary's ``differing`` lists the values of each entry that
    differs, for the caller to report.
    """
    merged, base_meta, summary = _combine(paths, allow_partial=allow_partial, allow_differing=allow_differing,
                                          allow_infra=allow_infra)
    if base_meta["shards"]["partial"] and Path(substitute_root_path(str(output))).exists():
        held = max((len(values) for values in _load(output)[0].values()), default=0)
        if held > summary["rows"]:
            raise ShardsNotDone(f"{output} holds {held} rows, more than the {summary['rows']} of these shards. Move it "
                                "aside, or write to another output")
    ResultStore(merged).save(output, meta=base_meta)
    return {"output": str(output), **summary}


def unfinished_shards(shards: Sequence[tuple[int, int, int | None]], count: int) -> dict[int, tuple[int, int]]:
    """The shards that hold fewer rows than they have problems: {index: (rows, problems)}.

    ``shards`` are (index, rows, problems) with ``problems`` as the shard recorded it, None for one written without it.
    The problems are dealt out in turn, so a shard that has its n-th problem says that the run has at least
    ``index + (n - 1) * count + 1``, and with that every other shard has its share of as many. A shard is therefore
    also measured against the others: one that was run for fewer problems (``srbf run --limit``), or one that recorded
    no number, is found where another shard shows that the run is larger."""
    total = 0
    for index, rows, problems in shards:
        n = max(rows, problems or 0)
        if n:
            total = max(total, index + (n - 1) * count + 1)
    return {index: (rows, shard_share(total, index, count)) for index, rows, _ in sorted(shards)
            if rows < shard_share(total, index, count)}


def refuse_partial_merge(meta: Mapping[str, Any], path: str) -> None:
    """Raise :class:`srbf.result_checks.OtherRun` for a file that was merged from shards of which some were missing or
    not finished: its rows are not the first problems of the run, and a run that continues a file goes on after as many
    problems as it has rows."""
    if (meta.get("shards") or {}).get("partial"):
        raise OtherRun(f"{path}: merged with --allow-partial from shards that were missing or not finished; it "
                       f"cannot be continued. Finish the shards (srbf run --shard) and merge them again, or run from "
                       f"scratch (--no-resume)")


def _combine(paths: Sequence[str], *, allow_partial: bool, allow_differing: Sequence[str],
             allow_infra: bool) -> tuple[dict[str, list[Any]], dict[str, Any], dict[str, Any]]:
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
    unfinished = unfinished_shards([(index, max((len(values) for values in rows.values()), default=0),
                                     meta["shard"].get("problems")) for index, rows, meta, _ in loaded], count)
    if (missing or unfinished) and not allow_partial:
        names = {index: path for index, _, _, path in loaded}
        found = [f"missing shards {missing} of {count}."] if missing else []
        if unfinished:
            found.append(f"{len(unfinished)} shard(s) were not finished:\n" + listed(
                f"{names[index]}: {rows} of {problems} problems" for index, (rows, problems) in unfinished.items()))
        found.append("Run the rest (srbf run --shard K/N goes on with a shard), or pass --allow-partial to merge what "
                     "is there")
        raise ShardsNotDone("\n".join(found))
    infra = {path: infra_rows(rows) for _, rows, _, path in loaded}
    if any(infra.values()) and not allow_infra:
        raise ShardsNotDone(f"{infra_message(infra)}\n{RUN_AGAIN}, or pass --allow-infra to merge them as they are")
    # A shard without problems (fewer problems than shards) is a member of the run with nothing to add.
    filled = [item for item in loaded if any(len(values) for values in item[1].values())]
    differing = _check_one_run(filled, allow_differing)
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
    # A shard's earlier runs (a shard that was continued, srbf.benchmark.Benchmark._continue_runs) are that shard's
    # alone: they go with its identity, not into the merged file's own entries.
    base_meta = {k: v for k, v in loaded[0][2].items() if k not in ("shard", "runs")}
    base_meta["shards"] = {"count": count, "merged": sorted(indices), "partial": bool(missing or unfinished),
                           "sources": [Path(p).name for _, _, _, p in sorted(loaded, key=lambda item: item[0])],
                           # where each shard ran (``system``: host, processor), in the order of ``sources``
                           "systems": [meta.get("system") for _, _, meta, _ in sorted(loaded, key=lambda item: item[0])]}
    unchecked = sorted(index for index, _, meta, _ in loaded if meta["shard"].get("problems") is None and index not in unfinished)
    if unchecked:
        base_meta["shards"]["unchecked"] = unchecked
    if unfinished:
        base_meta["shards"]["unfinished"] = {index: {"rows": rows, "problems": problems}
                                             for index, (rows, problems) in unfinished.items()}
    if allow_differing or any(meta.get("runs") for _, _, meta, _ in loaded):
        base_meta["shard_identities"] = [{"index": index, "path": Path(p).name, "identity": _identity(meta),
                                          "runs": list(meta.get("runs") or [])}
                                         for index, _, meta, p in sorted(loaded, key=lambda item: item[0])]
    n_rows = len(next(iter(merged.values()))) if merged else 0
    return merged, base_meta, {"rows": n_rows, "shards": sorted(indices), "count": count, "missing": missing,
                               "unfinished": unfinished, "unchecked": unchecked, "differing": differing}


#: The names under which a run records the files of its local catalog (:func:`srbf.provenance.run_inputs`): one file, or
#: the two of a catalog directory.
CATALOG_INPUTS = ("catalog", "catalog/catalog.yaml", "catalog/catalog.npz")

#: The ``__meta__`` entries that make shard files one run: srbf's version and commit (with its uncommitted diff), the
#: versions of the libraries that decide an answer (in srbf's process and, for an out-of-process method, in its
#: worker, with the worker's engine, the hash of its weights and the hash of its source file), the run itself (its
#: settings and its place on the sweeps, :func:`srbf.provenance.run_record`; not the config file, whose comments and other
#: runs say nothing about this one), the content of a local catalog, the frozen draws and the selection of their problems
#: (``data_source.select``), the experiment and the protocol. A shard written without one of them (an older srbf, a
#: method that does not use the library or reports no weights) compares as None; one written before srbf recorded the run
#: compares by its config file's hash. Where a shard runs (``system``), when (``timestamp``), how long its setup took
#: (``setup``) and its ``shard`` entry may differ.
RUN_IDENTITY: tuple[tuple[str, ...], ...] = (
    ("env", "srbf"), ("git", "commit"), ("git", "tracked_diff_sha"),
    ("env", "simplipy"), ("env", "symbolic_data"),
    ("worker", "simplipy"), ("worker", "flash_ansr"), ("worker", "simplipy_engine"), ("worker", "model_sha256"),
    ("worker", "worker_sha256"), ("run", "sha256"), *(("inputs", name, "sha256") for name in CATALOG_INPUTS),
    ("draws", "sha256"), ("select", "sha256"), ("experiment",), ("protocol_dev",),
)


def identity_keys() -> list[str]:
    """The names of the :data:`RUN_IDENTITY` entries (``"env.srbf"``, ``"run.sha256"``, ...), as ``allow_differing``
    and ``srbf merge --allow-differing`` take them."""
    return [".".join(path) for path in RUN_IDENTITY]


def _identity(meta: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path in RUN_IDENTITY:
        value: Any = meta
        for key in path:
            value = value.get(key) if isinstance(value, Mapping) else None
        out[".".join(path)] = value
    if out["run.sha256"] is None and meta.get("config_sha"):
        out["run.sha256"] = f"config file {meta['config_sha']}"          # written before srbf recorded the run itself
    return out


def _check_one_run(filled: Sequence[tuple[int, dict[str, list[Any]], dict[str, Any], str]],
                   allow_differing: Sequence[str] = ()) -> dict[str, list[Any]]:
    """Refuse shards that hold rows and are not one run (:data:`RUN_IDENTITY`), except in the entries
    ``allow_differing`` names; returns those that differ, each with its distinct values by shard index. A shard without
    rows adds nothing, and a finished run that finds its shard empty writes the file before it collects provenance, so
    it is not compared."""
    unknown = sorted(set(allow_differing) - set(identity_keys()))
    if unknown:
        raise ValueError(f"allow_differing names {unknown}, which are not identity entries {identity_keys()}")
    if not filled:
        return {}
    identities = [_identity(meta) for _, _, meta, _ in filled]
    reference, first, first_meta = identities[0], filled[0][3], filled[0][2]
    differing: dict[str, list[Any]] = {}
    for identity, (_, _, meta, path) in zip(identities[1:], filled[1:]):
        differ = sorted(key for key, value in identity.items() if value != reference[key])
        refused = [key for key in differ if key not in allow_differing]
        if refused:
            changes = run_changes(first_meta.get("run"), meta.get("run")) if "run.sha256" in refused else ""
            raise ValueError(f"{path}: not the same run as {first} ({', '.join(refused)} differ{changes and f': {changes}'})")
        for key in differ:
            differing.setdefault(key, [])
    by_index = [identity for _, identity in sorted(zip([item[0] for item in filled], identities), key=lambda x: x[0])]
    for key in differing:
        for identity in by_index:
            if identity[key] not in differing[key]:
                differing[key].append(identity[key])
    return differing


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


__all__ = ["RUN_IDENTITY", "ShardsNotDone", "identity_keys", "merge_shards", "parse_shard", "read_shards",
           "refuse_partial_merge", "shard_files", "shard_logs", "shard_output_path", "shard_share", "unfinished_shards"]
