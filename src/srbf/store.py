"""Utility helpers for accumulating and persisting evaluation outputs."""
from __future__ import annotations

import os
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, Mapping

from srbf.paths import substitute_root_path


_REQUIRED_RESULT_FIELDS: dict[str, Any] = {
    "placeholder": False,
    "placeholder_reason": None,
}


class ResultStore:
    """Dictionary-of-lists accumulator with persistence helpers."""

    def __init__(self, initial: Mapping[str, Iterable[Any]] | None = None) -> None:
        self._store: DefaultDict[str, list[Any]] = defaultdict(list)
        self._required_fields: Mapping[str, Any] = dict(_REQUIRED_RESULT_FIELDS)
        if initial is not None:
            self.extend(initial)

    @property
    def size(self) -> int:
        """Number of records currently held (raises if the columns have diverged in length)."""
        lengths = {len(values) for values in self._store.values()}
        if not lengths:
            return 0
        if len(lengths) != 1:
            raise ValueError("ResultStore is in an inconsistent state")
        return lengths.pop()

    def extend(self, records: Mapping[str, Iterable[Any]]) -> None:
        """Append a batch of equal-length column lists, backfilling any missing keys with ``None``.

        The reserved non-list ``__meta__`` key that :meth:`save` embeds is ignored here, so a raw
        loaded pickle round-trips without the caller having to strip it."""
        snapshots = {key: list(values) for key, values in records.items() if key != "__meta__"}
        lengths = {len(values) for values in snapshots.values()}
        if lengths and len(lengths) != 1:
            raise ValueError("Existing results have inconsistent lengths")
        target_len = lengths.pop() if lengths else 0
        current_size = self.size
        snapshots = self._ensure_snapshot_defaults(snapshots, target_len)
        for existing_key in self._store.keys():
            snapshots.setdefault(existing_key, [None for _ in range(target_len)])
        for key, values in snapshots.items():
            if key not in self._store:
                self._store[key] = [None for _ in range(current_size)]
        for key, values in snapshots.items():
            self._store[key].extend(values)
        self._validate_lengths()

    def append(self, record: Mapping[str, Any]) -> None:
        """Append one record, backfilling missing keys (in either direction) with ``None``."""
        normalized = self._ensure_record_defaults(dict(record))
        current_size = self.size
        for existing_key in self._store.keys():
            normalized.setdefault(existing_key, None)
        for key in normalized.keys():
            if key not in self._store:
                self._store[key] = [None for _ in range(current_size)]
        for key, value in normalized.items():
            self._store[key].append(value)
        self._validate_lengths()

    def snapshot(self) -> Dict[str, list[Any]]:
        """Return a shallow-copied dict-of-lists of the accumulated records."""
        return {key: list(values) for key, values in self._store.items()}

    def truncate(self, rows: int) -> None:
        """Drop every record after the first ``rows``."""
        for values in self._store.values():
            del values[rows:]

    def save(self, path: str | Path, meta: Mapping[str, Any] | None = None, *, rows: int | None = None) -> None:
        """Persist the dict-of-lists snapshot, atomically; its first ``rows`` records only when that is given.

        Writes to a per-process temp file then `os.replace` (atomic on POSIX), so a
        process killed mid-write (e.g. the supervisor's stall-kill) never leaves a
        corrupt pickle that resume would choke on. If `meta` is given, it is embedded
        under the reserved non-list key ``__meta__`` (stripped again on resume).
        """
        resolved = Path(substitute_root_path(str(path)))
        resolved.parent.mkdir(parents=True, exist_ok=True)
        snapshot: Dict[str, Any] = {key: values[:rows] for key, values in self.snapshot().items()}
        if meta is not None:
            snapshot["__meta__"] = dict(meta)
        tmp = resolved.with_name(f"{resolved.name}.tmp.{os.getpid()}")
        try:
            with tmp.open("wb") as handle:
                pickle.dump(snapshot, handle)
            os.replace(tmp, resolved)
        finally:
            if tmp.exists():
                tmp.unlink()

    def statistics(self) -> Dict[str, Any]:
        """Return aggregate counts for valid results and placeholders."""

        total = self.size
        placeholder_flags = self._store.get("placeholder", [])
        placeholder_count = sum(1 for flag in placeholder_flags if flag)
        placeholder_reasons: Counter[str] = Counter()
        if placeholder_count:
            reason_values = self._store.get("placeholder_reason", [])
            for flag, reason in zip(placeholder_flags, reason_values):
                if flag:
                    placeholder_reasons[str(reason or "unspecified")] += 1

        dropped = [int(value or 0) for value in self._store.get("candidates_dropped", [])]
        return {
            "total": total,
            "valid": total - placeholder_count,
            "placeholders": placeholder_count,
            "placeholder_reasons": dict(placeholder_reasons),
            # candidates a method ended with and its worker could not hand over as text (the row's extra says why)
            "candidates_dropped": sum(dropped),
            "rows_with_dropped_candidates": sum(1 for value in dropped if value),
        }

    def _validate_lengths(self) -> None:
        lengths = [len(values) for values in self._store.values()]
        if lengths and len(set(lengths)) != 1:
            raise ValueError("ResultStore lists must maintain identical lengths")

    def _ensure_snapshot_defaults(
        self,
        snapshots: Dict[str, list[Any]],
        target_len: int,
    ) -> Dict[str, list[Any]]:
        if target_len <= 0:
            return snapshots
        for field, default in self._required_fields.items():
            if field not in snapshots:
                snapshots[field] = [default for _ in range(target_len)]
        return snapshots

    def _ensure_record_defaults(self, record: Dict[str, Any]) -> Dict[str, Any]:
        for field, default in self._required_fields.items():
            record.setdefault(field, default)
        return record


__all__ = ["ResultStore"]
