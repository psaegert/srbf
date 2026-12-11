import pytest

from srbf.store import ResultStore


def test_append_backfills_missing_keys_and_defaults_new_fields() -> None:
    store = ResultStore()
    store.append({"a": 1})

    # Append a record that introduces a new key and omits an existing one
    store.append({"b": 2})

    snapshot = store.snapshot()
    assert snapshot["a"] == [1, None]
    assert snapshot["b"] == [None, 2]


def test_extend_handles_new_and_missing_fields() -> None:
    store = ResultStore({"a": [1]})

    # Extend with records that add "c" but omit "a" in some entries
    store.extend({"a": [2], "c": [4]})

    snapshot = store.snapshot()
    assert snapshot["a"] == [1, 2]
    assert snapshot["c"] == [None, 4]


@pytest.mark.parametrize(
    "records",
    [
        {"a": [5, 6]},
        {"b": [7, 8]},
    ],
)
def test_extend_preserves_lengths_with_existing_store(records) -> None:
    store = ResultStore({"a": [1], "b": [None]})
    store.extend(records)
    lengths = {len(values) for values in store.snapshot().values()}
    assert lengths == {1 + len(next(iter(records.values())))}


def test_a_run_counts_the_candidates_its_workers_could_not_write() -> None:
    """Dropped candidates are never silent: the store counts them, and the run's summary line names them."""
    from srbf.benchmark import _ProgressTracker

    store = ResultStore()
    store.append({"candidates_dropped": 2})
    store.append({"candidates_dropped": 0})
    stats = store.statistics()
    assert stats["candidates_dropped"] == 2 and stats["rows_with_dropped_candidates"] == 1
    lines = []
    tracker = _ProgressTracker(result_store=store, total_target=None, logger=lines.append, log_placeholders=False)
    tracker.record({"candidates_dropped": 3})
    tracker.print_summary("Final summary")
    assert "candidates_dropped=5 in 2 rows" in lines[-1]
    quiet = _ProgressTracker(result_store=ResultStore(), total_target=None, logger=lines.append, log_placeholders=False)
    quiet.print_summary("Final summary")
    assert "candidates_dropped" not in lines[-1]
