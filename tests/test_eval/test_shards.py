"""Sharding a run (``srbf run --shard K/N`` + ``srbf merge``): the catalog source's interleaved slice,
resume inside a shard, the shard's output name and meta stamp, and the merge back into one file."""
import pickle
import re

import numpy as np
import pytest
from symbolic_data import Problem

from srbf.benchmark import Benchmark
from srbf.core import EvaluationResult, EvaluationSample
from srbf.data_sources import CatalogSource
from srbf.shards import (ShardsNotDone, identity_keys, merge_shards, parse_shard, read_shards, shard_output_path,
                         shard_share, unfinished_shards)
from srbf.store import ResultStore


def _problem(i: int) -> Problem:
    xs = np.full((4, 1), float(i))
    ys = np.full((4, 1), float(i))
    return Problem(x_support=xs, y_support=ys, y_support_noisy=ys.copy(), x_validation=xs[:2], y_validation=ys[:2],
                   y_validation_noisy=ys[:2].copy(), skeleton=["x1"], expression=["x1"], constants=[], variables=["x1"],
                   complexity=1, eq_id=f"E{i}", is_placeholder=False, placeholder_reason=None)


class _FakeSource:
    def __init__(self, n: int) -> None:
        self._problems = [_problem(i) for i in range(n)]

    def __iter__(self):
        yield from self._problems

    def size_hint(self):
        return len(self._problems)


def _rows(source: CatalogSource) -> list[int]:
    return [int(sample.metadata["eval_row_index"]) for sample in source]


class TestShardArithmetic:
    def test_shares_partition_the_total(self) -> None:
        for total in (0, 1, 7, 100, 5301):
            for count in (1, 2, 3, 8, 16):
                assert sum(shard_share(total, k, count) for k in range(count)) == total
        assert shard_share(10, 0, 3) == 4 and shard_share(10, 2, 3) == 3

    def test_parse_shard(self) -> None:
        assert parse_shard("0/4") == (0, 4) and parse_shard("3/4") == (3, 4)
        for bad in ("4/4", "a/b", "1", "-1/2", "1/0"):
            with pytest.raises(ValueError):
                parse_shard(bad)

    def test_output_name(self) -> None:
        assert shard_output_path("r/fastsrb/choices_016384.pkl", 2, 8) == "r/fastsrb/choices_016384.shard-2-of-8.pkl"


class TestShardedSource:
    def test_shards_partition_the_catalog(self) -> None:
        seen = []
        for k in range(3):
            source = CatalogSource(_FakeSource(10), shard=(k, 3))
            rows = _rows(source)
            assert rows == list(range(k, 10, 3))
            assert source.size_hint() == len(rows)
            seen.extend(rows)
        assert sorted(seen) == list(range(10))

    def test_skip_and_target_count_the_shards_own_rows(self) -> None:
        # shard 1 of 3 owns rows 1, 4, 7; resume past one of them, then cap at one more.
        source = CatalogSource(_FakeSource(10), shard=(1, 3), skip=1)
        assert source.size_hint() == 2 and _rows(source) == [4, 7]
        source = CatalogSource(_FakeSource(10), shard=(1, 3), skip=1, target_size=1)
        assert _rows(source) == [4]

    def test_unsharded_behaviour_is_unchanged(self) -> None:
        source = CatalogSource(_FakeSource(5), skip=2)
        assert _rows(source) == [2, 3, 4] and source.size_hint() == 3

    def test_rejects_bad_shards(self) -> None:
        with pytest.raises(ValueError):
            CatalogSource(_FakeSource(3), shard=(3, 3))


class _ListSource:
    def __init__(self, samples):
        self._samples = list(samples)

    def __iter__(self):
        yield from self._samples

    def size_hint(self):
        return len(self._samples)


class _Adapter:
    def evaluate_sample(self, sample):
        record = sample.clone_metadata()
        record["prediction_success"] = True
        record["value"] = float(sample.metadata["eval_row_index"]) * 10
        return EvaluationResult(record)


def _sample(i: int) -> EvaluationSample:
    x = np.zeros((2, 1))
    y = np.zeros((2, 1))
    return EvaluationSample(x_support=x, y_support=y, x_validation=x, y_validation=y, metadata={"eval_row_index": i, "eq_id": f"E{i}"})


def _write_shard(path, rows, index, count, extra_meta=None, problems=None):
    shard = {"index": index, "count": count, **({} if problems is None else {"problems": problems})}
    store = ResultStore({"eval_row_index": rows, "value": [r * 10.0 for r in rows], "prediction_success": [True] * len(rows)})
    store.save(path, meta={"config_provenance": "harness_tuned", "shard": shard, **(extra_meta or {})})


class TestMetaAndMerge:
    def test_run_stamps_the_shard_into_meta(self, tmp_path) -> None:
        out = tmp_path / "choices_000128.shard-1-of-2.pkl"
        bench = Benchmark(_ListSource([_sample(1), _sample(3)]), _Adapter(), shard=(1, 2), candidates=False)
        bench.run(output_path=str(out), verbose=False, progress=False, meta={"config_provenance": "harness_tuned"})
        with out.open("rb") as f:
            payload = pickle.load(f)
        assert payload["__meta__"]["shard"] == {"index": 1, "count": 2, "problems": 2}
        assert payload["eval_row_index"] == [1, 3]

    def test_merge_orders_rows_and_records_provenance(self, tmp_path) -> None:
        a = tmp_path / "choices_000128.shard-0-of-2.pkl"
        b = tmp_path / "choices_000128.shard-1-of-2.pkl"
        _write_shard(a, [0, 2, 4], 0, 2, problems=3)
        _write_shard(b, [1, 3], 1, 2, problems=2)
        out = tmp_path / "choices_000128.pkl"
        summary = merge_shards([str(b), str(a)], str(out))
        assert summary["rows"] == 5 and summary["shards"] == [0, 1] and summary["missing"] == []
        with out.open("rb") as f:
            payload = pickle.load(f)
        assert payload["eval_row_index"] == [0, 1, 2, 3, 4]
        assert payload["value"] == [0.0, 10.0, 20.0, 30.0, 40.0]
        assert "shard" not in payload["__meta__"]
        assert payload["__meta__"]["shards"] == {"count": 2, "merged": [0, 1], "partial": False, "sources": [a.name, b.name],
                                                 "systems": [None, None]}   # shards written without a system
        assert payload["__meta__"]["config_provenance"] == "harness_tuned"

    def test_merge_refuses_overlap_mismatch_and_silent_gaps(self, tmp_path) -> None:
        a, b, c, d = (tmp_path / f"s{i}.pkl" for i in range(4))
        _write_shard(a, [0, 2], 0, 2)
        _write_shard(b, [2, 3], 1, 2)
        _write_shard(c, [1], 1, 3)
        _write_shard(d, [5], 0, 2)
        with pytest.raises(ValueError, match="overlap"):
            merge_shards([str(a), str(b)], str(tmp_path / "o1.pkl"))
        with pytest.raises(ValueError, match="count"):
            merge_shards([str(a), str(c)], str(tmp_path / "o2.pkl"))
        with pytest.raises(ValueError, match="missing shards"):
            merge_shards([str(a)], str(tmp_path / "o3.pkl"))
        summary = merge_shards([str(a)], str(tmp_path / "o4.pkl"), allow_partial=True)
        assert summary["missing"] == [1]
        with (tmp_path / "o4.pkl").open("rb") as f:
            assert pickle.load(f)["__meta__"]["shards"]["partial"] is True
        with pytest.raises(ValueError, match="duplicate"):
            merge_shards([str(a), str(d)], str(tmp_path / "o5.pkl"))

    def test_merge_needs_shard_meta(self, tmp_path) -> None:
        plain = tmp_path / "plain.pkl"
        ResultStore({"eval_row_index": [0]}).save(plain, meta={"config_provenance": "harness_tuned"})
        with pytest.raises(ValueError, match="shard"):
            merge_shards([str(plain)], str(tmp_path / "o.pkl"))


class TestUnfinishedShards:
    """A shard's file is there from its first save on. One that was stopped after it looks like a finished one, but for
    the number of problems it records, or for what the other shards show."""

    def test_every_split_of_every_size_is_finished_and_one_row_less_is_not(self) -> None:
        for total in range(1, 40):
            for count in (1, 2, 3, 8):
                shares = [(k, shard_share(total, k, count)) for k in range(count)]
                assert unfinished_shards([(k, n, n) for k, n in shares], count) == {}
                assert unfinished_shards([(k, n, None) for k, n in shares], count) == {}   # written without the number
                k, n = shares[total % count]
                if n:
                    cut = [(i, m - (i == k), m) for i, m in shares]
                    assert unfinished_shards(cut, count) == {k: (n - 1, n)}

    def test_a_shard_is_measured_against_the_others_where_it_records_no_number(self) -> None:
        assert unfinished_shards([(0, 5, None), (1, 2, None)], 2) == {1: (2, 4)}    # shard 0 has problem 8 of 9 or more
        assert unfinished_shards([(0, 2, 2), (1, 5, 5)], 2) == {0: (2, 5)}          # shard 0 ran with --limit 4

    def _stopped(self, tmp_path):
        """Shard 0 of 2 with two of its three problems, as a stopped run leaves it, and shard 1 whole."""

        class Stopped(_Adapter):
            def evaluate_sample(self, sample):
                if sample.metadata["eval_row_index"] == 4:
                    raise KeyboardInterrupt
                return super().evaluate_sample(sample)

        paths = [tmp_path / f"r.shard-{k}-of-2.pkl" for k in (0, 1)]
        for k, (path, rows) in enumerate(zip(paths, ([0, 2, 4], [1, 3]))):
            bench = Benchmark(_ListSource([_sample(i) for i in rows]), Stopped(), shard=(k, 2), candidates=False)
            try:
                bench.run(output_path=str(path), save_every=1, verbose=False, progress=False, meta=dict(_RUN))
            except KeyboardInterrupt:
                assert k == 0
        return [str(path) for path in paths]

    def test_merge_refuses_a_shard_that_was_stopped(self, tmp_path, capsys) -> None:
        from srbf.__main__ import main

        a, b = self._stopped(tmp_path)
        out = tmp_path / "r.pkl"
        with pytest.raises(ShardsNotDone, match=re.escape(f"1 shard(s) were not finished:\n  {a}: 2 of 3 problems\n")):
            merge_shards([a, b], str(out))
        with pytest.raises(SystemExit) as refused:
            main(["merge", "-o", str(out), a, b])
        assert "2 of 3 problems" in str(refused.value) and "--allow-partial" in str(refused.value) and not out.exists()
        main(["merge", "-o", str(out), a, b, "--allow-partial"])
        assert "shard 0 not finished: 2 of 3 problems" in capsys.readouterr().out
        with out.open("rb") as handle:
            shards = pickle.load(handle)["__meta__"]["shards"]
        assert shards["partial"] is True and shards["unfinished"] == {0: {"rows": 2, "problems": 3}}
        assert read_shards([a, b])[1]["unfinished"] == {0: (2, 3)}                      # read as it is, and reported

    def test_a_partial_merge_does_not_shorten_a_file_that_holds_more(self, tmp_path) -> None:
        a, b = tmp_path / "r.shard-0-of-2.pkl", tmp_path / "r.shard-1-of-2.pkl"
        _write_shard(a, [0, 2, 4], 0, 2)
        _write_shard(b, [1, 3], 1, 2)
        out = tmp_path / "r.pkl"
        merge_shards([str(a), str(b)], str(out))
        whole = out.read_bytes()
        with pytest.raises(ShardsNotDone, match="holds 5 rows, more than the 3 of these shards"):
            merge_shards([str(a)], str(out), allow_partial=True)
        assert out.read_bytes() == whole
        assert merge_shards([str(a), str(b)], str(out))["rows"] == 5                    # the whole merge again
        other = tmp_path / "part.pkl"
        assert merge_shards([str(a)], str(other), allow_partial=True)["rows"] == 3

    def test_shards_that_record_no_number_of_problems_are_named(self, tmp_path, capsys) -> None:
        """Both were stopped after two problems, so neither shows that the other is short; the merge says so."""
        from srbf.__main__ import main

        a, b, out = tmp_path / "s0.pkl", tmp_path / "s1.pkl", tmp_path / "r.pkl"
        _write_shard(a, [0, 2], 0, 2)
        _write_shard(b, [1, 3], 1, 2)
        main(["merge", "-o", str(out), str(a), str(b)])
        assert "shards [0, 1] do not record how many problems they have" in capsys.readouterr().out
        with out.open("rb") as handle:
            assert pickle.load(handle)["__meta__"]["shards"]["unchecked"] == [0, 1]
        _write_shard(a, [0, 2], 0, 2, problems=2)
        _write_shard(b, [1, 3], 1, 2, problems=2)
        assert merge_shards([str(a), str(b)], str(out))["unchecked"] == []

    def test_no_run_continues_a_partial_merge(self, tmp_path, capsys, monkeypatch) -> None:
        """The merged file holds rows 0, 1, 2, 3 or 0, 2: a run that continues it would go on after as many problems as
        it has rows, whichever they are, and call it done. ``srbf status`` does not call it done either."""
        from srbf import config as run_config
        from srbf.__main__ import main

        a, _b = self._stopped(tmp_path)
        out = tmp_path / "r.pkl"
        merge_shards([a], str(out), allow_partial=True)
        monkeypatch.setattr(run_config, "build_catalog_source",
                            lambda cfg, *, target_size, skip, **_: _ListSource([_sample(i) for i in range(5)][skip:]))
        monkeypatch.setattr(run_config, "build_model_adapter", lambda cfg: _Adapter())
        config = tmp_path / "config.yaml"
        for limit in ("", ", limit: 2"):                                    # with rows to add, and with rows enough
            config.write_text("run:\n  data_source: {catalog: toy}\n  model_adapter: {type: fake}\n"
                              f"  runner: {{output: '{out}', candidates: false{limit}}}\n")
            with pytest.raises(SystemExit, match="(?s)1 result file.* merged with --allow-partial .* cannot be continued"):
                main(["run", "-c", str(config)])
            with pytest.raises(SystemExit) as code:
                main(["status", "-c", str(config)])
            assert code.value.code == 1 and "partial merge" in capsys.readouterr().out


class TestEmptyShards:
    """A one-law catalog split eight ways has seven shards without a problem. They are complete, not missing."""

    def test_an_empty_shard_leaves_its_file(self, tmp_path) -> None:
        out = tmp_path / "pagie.shard-1-of-2.pkl"
        bench = Benchmark(None, None, output_path=str(out), completed=True, total_limit=0, existing_results=0, shard=(1, 2))
        bench.run(verbose=False, progress=False, meta={"config_provenance": "harness_tuned"})
        with out.open("rb") as f:
            payload = pickle.load(f)
        assert payload["__meta__"]["shard"] == {"index": 1, "count": 2, "problems": 0}
        assert all(len(v) == 0 for k, v in payload.items() if k != "__meta__")

    def test_an_unsharded_finished_run_writes_nothing(self, tmp_path) -> None:
        out = tmp_path / "pagie.pkl"
        Benchmark(None, None, output_path=str(out), completed=True, total_limit=0, existing_results=0).run(verbose=False, progress=False)
        assert not out.exists()

    def test_merge_takes_the_columns_from_the_shards_that_hold_rows(self, tmp_path) -> None:
        full = tmp_path / "pagie.shard-0-of-2.pkl"
        empty = tmp_path / "pagie.shard-1-of-2.pkl"
        _write_shard(full, [0], 0, 2)
        ResultStore({}).save(empty, meta={"config_provenance": "harness_tuned", "shard": {"index": 1, "count": 2}})
        summary = merge_shards([str(empty), str(full)], str(tmp_path / "pagie.pkl"))   # the empty one first, on purpose
        assert summary["rows"] == 1 and summary["missing"] == []


def test_a_progress_benchmark_reports_and_refuses_to_run(tmp_path) -> None:
    bench = Benchmark(_ListSource([_sample(0)]), None, total_limit=1, existing_results=0)
    assert bench.completed is False and bench.total_limit == 1
    import pytest
    with pytest.raises(RuntimeError, match="build_adapter=False"):
        bench.run(verbose=False, progress=False)


class _FailsOnThree:
    """Row 3's fit fails with a message, so only its run (or its shard) gets an ``error_detail`` column."""

    def evaluate_sample(self, sample):
        record = sample.clone_metadata()
        i = sample.metadata["eval_row_index"]
        record["prediction_success"] = i != 3
        record["value"] = float(i) * 10
        if i == 3:
            record["error_detail"] = "worker failed on row 3"
        return EvaluationResult(record)


_RUN = {"config_provenance": "harness_tuned", "run": {"sha256": "c0"}, "env": {"srbf": "0.22.0"}, "git": {"commit": "abc"},
        "draws": {"sha256": "d0"}, "experiment": "x", "protocol_dev": "2026-12.dev_1"}


class TestColumnsOfOneRun:
    """A ResultStore writes a column once a row carries it: a shard without such a row lacks the column."""

    def _run(self, path, rows, shard=None):
        bench = Benchmark(_ListSource([_sample(i) for i in rows]), _FailsOnThree(), shard=shard, candidates=False)
        bench.run(output_path=str(path), verbose=False, progress=False, meta=dict(_RUN))
        with path.open("rb") as f:
            return pickle.load(f)

    def test_shards_without_a_column_merge_into_the_unsharded_rows(self, tmp_path) -> None:
        whole = self._run(tmp_path / "whole.pkl", [0, 1, 2, 3])
        s0 = self._run(tmp_path / "r.shard-0-of-2.pkl", [0, 2], shard=(0, 2))
        s1 = self._run(tmp_path / "r.shard-1-of-2.pkl", [1, 3], shard=(1, 2))
        assert "error_detail" not in s0 and "error_detail" in s1          # the case: the columns differ
        merge_shards([str(tmp_path / "r.shard-0-of-2.pkl"), str(tmp_path / "r.shard-1-of-2.pkl")], str(tmp_path / "r.pkl"))
        with (tmp_path / "r.pkl").open("rb") as f:
            merged = pickle.load(f)
        columns = set(whole) - {"__meta__"}
        assert set(merged) - {"__meta__"} == columns
        assert merged["error_detail"] == [None, None, None, "worker failed on row 3"] == whole["error_detail"]
        timed = {c for c in columns if "time" in c}                         # measured per process, not stored values
        for column in sorted(columns - timed):
            assert merged[column] == whole[column], column
        for column in sorted(timed):
            assert len(merged[column]) == 4, column

    def test_shards_of_different_runs_are_refused(self, tmp_path) -> None:
        a, b = tmp_path / "s0.pkl", tmp_path / "s1.pkl"
        for change, label in (({"run": {"sha256": "c1"}}, "run.sha256"),
                              ({"inputs": {"catalog": {"sha256": "k1"}}}, "inputs.catalog.sha256"), ({"env": {"srbf": "0.23.0"}}, "env.srbf"),
                              ({"git": {"commit": "def"}}, "git.commit"), ({"draws": {"sha256": "d1"}}, "draws.sha256"),
                              ({"select": {"sha256": "s1"}}, "select.sha256"),
                              ({"experiment": "y"}, "experiment"), ({"protocol_dev": "2026-12.dev_2"}, "protocol_dev")):
            _write_shard(a, [0, 2], 0, 2, extra_meta=_RUN)
            _write_shard(b, [1, 3], 1, 2, extra_meta={**_RUN, **change})
            with pytest.raises(ValueError, match=f"not the same run.*{label}"):
                merge_shards([str(a), str(b)], str(tmp_path / "o.pkl"))
        # where and when a shard ran may differ, and the merged file says where each one ran
        _write_shard(a, [0, 2], 0, 2, extra_meta={**_RUN, "system": {"hostname": "one", "cpu_model": "EPYC"}})
        _write_shard(b, [1, 3], 1, 2, extra_meta={**_RUN, "system": {"hostname": "other"}, "timestamp": "later"})
        assert merge_shards([str(b), str(a)], str(tmp_path / "o.pkl"))["rows"] == 4
        with (tmp_path / "o.pkl").open("rb") as fh:
            shards = pickle.load(fh)["__meta__"]["shards"]
        assert shards["systems"] == [{"hostname": "one", "cpu_model": "EPYC"}, {"hostname": "other"}]

    def test_an_empty_shard_without_provenance_still_merges(self, tmp_path) -> None:
        full = tmp_path / "p.shard-0-of-2.pkl"
        empty = tmp_path / "p.shard-1-of-2.pkl"
        _write_shard(full, [0], 0, 2, extra_meta=_RUN)
        ResultStore({}).save(empty, meta={"config_provenance": "harness_tuned", "shard": {"index": 1, "count": 2}})
        assert merge_shards([str(empty), str(full)], str(tmp_path / "p.pkl"))["rows"] == 1

    def test_joined_columns_keep_the_index_checks(self, tmp_path) -> None:
        a, b, c = (tmp_path / f"s{i}.pkl" for i in range(3))
        _write_shard(a, [0, 2], 0, 2, extra_meta=_RUN)
        store = ResultStore({"eval_row_index": [1], "value": [10.0], "prediction_success": [False], "error_detail": ["x"]})
        store.save(b, meta={**_RUN, "shard": {"index": 0, "count": 2}})
        store.save(c, meta={**_RUN, "shard": {"index": 1, "count": 2}})
        with pytest.raises(ValueError, match="duplicate"):
            merge_shards([str(a), str(b)], str(tmp_path / "o1.pkl"))
        with pytest.raises(ValueError, match="missing shards"):
            merge_shards([str(b)], str(tmp_path / "o2.pkl"))
        _write_shard(b, [2], 1, 2, extra_meta=_RUN)
        with pytest.raises(ValueError, match="overlap"):
            merge_shards([str(a), str(b)], str(tmp_path / "o3.pkl"))
        summary = merge_shards([str(a), str(c)], str(tmp_path / "o4.pkl"))
        with (tmp_path / "o4.pkl").open("rb") as f:
            merged = pickle.load(f)
        assert summary["rows"] == 3 and merged["error_detail"] == [None, "x", None]


class TestAllowDiffering:
    """A run whose shards were run again under a changed config merges only when the caller names what may differ."""

    def _pair(self, tmp_path, **change):
        a, b = tmp_path / "r.shard-0-of-2.pkl", tmp_path / "r.shard-1-of-2.pkl"
        _write_shard(a, [0, 2], 0, 2, extra_meta=_RUN)
        _write_shard(b, [1, 3], 1, 2, extra_meta={**_RUN, **change})
        return a, b

    def test_the_named_entry_may_differ_and_every_identity_is_recorded(self, tmp_path) -> None:
        a, b = self._pair(tmp_path, run={"sha256": "c1"})
        with pytest.raises(ValueError, match="run.sha256"):
            merge_shards([str(a), str(b)], str(tmp_path / "o.pkl"))
        summary = merge_shards([str(b), str(a)], str(tmp_path / "o.pkl"), allow_differing=["run.sha256"])
        assert summary["rows"] == 4 and summary["differing"] == {"run.sha256": ["c0", "c1"]}   # by shard index
        with (tmp_path / "o.pkl").open("rb") as f:
            meta = pickle.load(f)["__meta__"]
        recorded = meta["shard_identities"]
        assert [(e["index"], e["path"], e["identity"]["run.sha256"]) for e in recorded] == [(0, a.name, "c0"), (1, b.name, "c1")]
        assert set(recorded[0]["identity"]) == set(identity_keys())

    def test_an_entry_it_does_not_name_still_refuses(self, tmp_path) -> None:
        a, b = self._pair(tmp_path, run={"sha256": "c1"}, experiment="y")
        with pytest.raises(ValueError, match=r"\(experiment differ\)"):
            merge_shards([str(a), str(b)], str(tmp_path / "o.pkl"), allow_differing=["run.sha256"])
        with pytest.raises(ValueError, match="not identity entries"):
            merge_shards([str(a), str(b)], str(tmp_path / "o.pkl"), allow_differing=["config"])

    def test_library_versions_are_part_of_the_run(self, tmp_path) -> None:
        for key, change, version in (("env.simplipy", {"env": {"srbf": "0.22.0", "simplipy": "0.14.7"}}, "0.14.7"),
                                     ("env.symbolic_data", {"env": {"srbf": "0.22.0", "symbolic_data": "0.19.0"}}, "0.19.0"),
                                     ("worker.simplipy", {"worker": {"simplipy": "0.2.13"}}, "0.2.13"),
                                     ("worker.simplipy_engine", {"worker": {"simplipy_engine": "dev_7-3"}}, "dev_7-3"),
                                     ("worker.model_sha256", {"worker": {"model_sha256": "5752"}}, "5752"),
                                     ("worker.worker_sha256", {"worker": {"worker_sha256": "e3b0"}}, "e3b0")):
            a, b = self._pair(tmp_path, **change)       # shard 0 names no such version (None), shard 1 does
            with pytest.raises(ValueError, match=rf"\({re.escape(key)} differ\)"):
                merge_shards([str(a), str(b)], str(tmp_path / "o.pkl"))
            summary = merge_shards([str(a), str(b)], str(tmp_path / "o.pkl"), allow_differing=(key,))
            assert summary["differing"] == {key: [None, version]}

    def test_the_settings_that_differ_are_named(self, tmp_path) -> None:
        from srbf.provenance import run_record

        a, b = tmp_path / "s0.pkl", tmp_path / "s1.pkl"
        _write_shard(a, [0, 2], 0, 2, extra_meta={**_RUN, "run": run_record({"model_adapter": {"k": 1}}, {"ladder": 1})})
        _write_shard(b, [1, 3], 1, 2, extra_meta={**_RUN, "run": run_record({"model_adapter": {"k": 2}}, {"ladder": 2})})
        with pytest.raises(ValueError, match=r"\(run.sha256 differ: model_adapter.k: 1 -> 2, sweep.ladder: 1 -> 2\)"):
            merge_shards([str(a), str(b)], str(tmp_path / "o.pkl"))

    def test_shards_written_before_the_run_was_recorded_compare_by_their_config_file(self, tmp_path) -> None:
        old = {key: value for key, value in _RUN.items() if key != "run"}
        a, b = tmp_path / "s0.pkl", tmp_path / "s1.pkl"
        _write_shard(a, [0, 2], 0, 2, extra_meta={**old, "config_sha": "f0"})
        for sha, merges in (("f0", True), ("f1", False)):
            _write_shard(b, [1, 3], 1, 2, extra_meta={**old, "config_sha": sha})
            if merges:
                assert merge_shards([str(a), str(b)], str(tmp_path / "o.pkl"))["rows"] == 4
            else:
                with pytest.raises(ValueError, match="run.sha256 differ"):
                    merge_shards([str(a), str(b)], str(tmp_path / "o.pkl"))

    def test_without_the_override_nothing_is_recorded(self, tmp_path) -> None:
        a, b = self._pair(tmp_path)
        summary = merge_shards([str(a), str(b)], str(tmp_path / "o.pkl"))
        with (tmp_path / "o.pkl").open("rb") as f:
            assert "shard_identities" not in pickle.load(f)["__meta__"]
        assert summary["differing"] == {}

    def test_read_shards_and_the_cli_take_the_override(self, tmp_path, capsys) -> None:
        from srbf.__main__ import main

        a, b = self._pair(tmp_path, run={"sha256": "c1"})
        with pytest.raises(ValueError, match="run.sha256"):
            read_shards([str(a), str(b)])
        snapshot, summary = read_shards([str(a), str(b)], allow_differing=["run.sha256"])
        assert snapshot["eval_row_index"] == [0, 1, 2, 3] and summary["differing"] == {"run.sha256": ["c0", "c1"]}
        out = tmp_path / "cli.pkl"
        main(["merge", "-o", str(out), str(a), str(b), "--allow-differing", "run.sha256"])
        assert "the shards differ in run.sha256 (--allow-differing): c0, c1" in capsys.readouterr().out
        with out.open("rb") as f:
            assert len(pickle.load(f)["__meta__"]["shard_identities"]) == 2
        with pytest.raises(SystemExit):
            main(["merge", "-o", str(out), str(a), str(b), "--allow-differing", "config"])

    def test_analyze_reads_unmerged_shards_with_the_override(self, tmp_path) -> None:
        from srbf.analysis import _read_output

        self._pair(tmp_path, run={"sha256": "c1"})
        with pytest.raises(ValueError, match="run.sha256"):
            _read_output(str(tmp_path / "r.pkl"))
        said = []
        snapshot = _read_output(str(tmp_path / "r.pkl"), said.append, ["run.sha256"])
        assert snapshot["eval_row_index"] == [0, 1, 2, 3]
        assert said == [f"{tmp_path / 'r.pkl'}: the shards differ in run.sha256 (allowed): c0, c1"]
