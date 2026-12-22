"""A run that continues a result file is the run that wrote it, or says how it differs (Benchmark._continue_runs)."""
import pickle

import numpy as np
import pytest

from srbf import config as run_config
from srbf.benchmark import Benchmark
from srbf.core import EvaluationResult, EvaluationSample
from srbf.shards import merge_shards


class _ListSource:
    def __init__(self, problems, *, skip=0):
        self._problems, self._skip = problems, max(0, skip)

    def __iter__(self):
        yield from self._problems[self._skip:]

    def size_hint(self):
        return max(0, len(self._problems) - self._skip)


class _Adapter:
    def __init__(self):
        self.calls = 0

    def evaluate_sample(self, problem):
        self.calls += 1
        record = problem.clone_metadata()
        record["prediction_success"] = True
        return EvaluationResult(record)


def _problem(i):
    data = np.zeros((2, 1))
    return EvaluationSample(x_support=data, y_support=data, x_validation=data, y_validation=data,
                            metadata={"sample_id": i})


PROBLEMS = [_problem(i) for i in range(4)]


def _meta(commit="aaa", config_sha="c1"):
    return {"env": {"srbf": "0.22.0"}, "git": {"commit": commit, "tracked_diff_sha": None}, "config_sha": config_sha,
            "experiment": None, "protocol_dev": "2026-12.dev_1", "timestamp": f"t-{commit}"}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """``run(limit, meta, **kwargs)``: one `srbf run` of the config into ``out.pkl``, resuming what is there."""
    adapters = []

    def build_source(config, *, target_size, skip, **kwargs):
        return _ListSource(PROBLEMS, skip=skip)

    def build_adapter(config):
        adapters.append(_Adapter())
        return adapters[-1]

    monkeypatch.setattr(run_config, "build_catalog_source", build_source)
    monkeypatch.setattr(run_config, "build_model_adapter", build_adapter)
    out = tmp_path / "out.pkl"

    def go(limit, meta, **kwargs):
        bench = Benchmark.from_config({"run": {"data_source": {"catalog": "x"}, "model_adapter": {"type": "fake"},
                                               "runner": {"limit": limit, "output": str(out), "resume": True,
                                                          "save_every": 1, "candidates": False}}}, **kwargs)
        bench.run(verbose=False, progress=False, meta=meta)
        with out.open("rb") as fh:
            return pickle.load(fh)

    go.adapters, go.out = adapters, out
    return go


def test_the_same_run_continues_and_the_file_keeps_the_earlier_run(run):
    first = run(2, _meta())
    assert "runs" not in first["__meta__"]
    second = run(3, _meta())
    assert second["sample_id"] == [0, 1, 2]
    (earlier,) = second["__meta__"]["runs"]
    assert earlier["rows"] == 2 and earlier["timestamp"] == "t-aaa" and earlier["identity"]["git.commit"] == "aaa"


def test_the_file_keeps_where_the_earlier_run_ran(run):
    run(2, {**_meta(), "system": {"hostname": "node-a", "cpu_model": "AMD EPYC 7513 32-Core Processor"}})
    second = run(3, {**_meta(), "system": {"hostname": "node-b"}})
    (earlier,) = second["__meta__"]["runs"]
    assert earlier["system"] == {"hostname": "node-a", "cpu_model": "AMD EPYC 7513 32-Core Processor"}
    assert second["__meta__"]["system"] == {"hostname": "node-b"}


def test_a_run_under_other_code_stops_before_its_first_problem_and_leaves_the_file(run):
    run(2, _meta())
    before = run.out.read_bytes()
    with pytest.raises(ValueError, match=r"2 rows were written by another run \(git\.commit: 'aaa' -> 'bbb'\)"):
        run(3, _meta(commit="bbb"))
    assert run.adapters[-1].calls == 0 and run.out.read_bytes() == before
    with pytest.raises(ValueError, match=r"pass --allow-differing config_sha --allow-differing git\.commit$"):
        run(3, _meta(commit="bbb", config_sha="c2"))         # the whole line to type, one flag per entry


def test_allowed_differences_continue_and_every_earlier_run_is_kept_oldest_first(run):
    run(1, _meta())
    run(2, _meta(commit="bbb"), allow_differing=["git.commit"])
    third = run(4, _meta(commit="ccc", config_sha="c2"), allow_differing=["git.commit", "config_sha"])
    assert third["sample_id"] == [0, 1, 2, 3]
    assert [(r["rows"], r["identity"]["git.commit"]) for r in third["__meta__"]["runs"]] == [(1, "aaa"), (2, "bbb")]
    assert third["__meta__"]["git"]["commit"] == "ccc"


def test_an_allowance_covers_only_the_entries_it_names(run):
    run(1, _meta())
    with pytest.raises(ValueError, match=r"config_sha: 'c1' -> 'c2'") as caught:
        run(2, _meta(commit="bbb", config_sha="c2"), allow_differing=["git.commit"])
    assert "git.commit" not in str(caught.value)


def test_a_file_that_records_no_identity_is_not_continued_silently(run):
    with run.out.open("wb") as fh:
        pickle.dump({"sample_id": [0], "prediction_success": [True]}, fh)
    with pytest.raises(ValueError, match="1 rows were written by another run"):
        run(2, _meta())


def test_an_unknown_identity_entry_is_refused(run):
    with pytest.raises(ValueError, match="not identity entries"):
        run(2, _meta(), allow_differing=["git.comit"])


def test_a_fresh_run_is_not_checked(run, tmp_path):
    assert "runs" not in run(2, _meta())["__meta__"]


def test_a_merge_keeps_each_shards_earlier_runs_with_that_shard(tmp_path):
    def shard(index, runs):
        meta = {**_meta(), "shard": {"index": index, "count": 2}}
        if runs:
            meta["runs"] = runs
        path = tmp_path / f"out.shard-{index}-of-2.pkl"
        with path.open("wb") as fh:
            pickle.dump({"eval_row_index": [index], "sample_id": [index], "__meta__": meta}, fh)
        return str(path)

    earlier = [{"rows": 1, "identity": {"git.commit": "zzz"}, "timestamp": "t-zzz"}]
    merge_shards([shard(0, earlier), shard(1, None)], str(tmp_path / "out.pkl"))
    with (tmp_path / "out.pkl").open("rb") as fh:
        meta = pickle.load(fh)["__meta__"]
    assert "runs" not in meta            # shard 0's earlier run wrote shard 0's rows, not the merged file's
    assert [entry["runs"] for entry in meta["shard_identities"]] == [earlier, []]


def test_a_file_from_before_the_worker_hash_continues_only_when_the_hash_is_allowed_to_differ(run):
    # an srbf that recorded no worker hash wrote the file; one that records it continues it
    run(1, _meta())
    later = {**_meta(), "worker": {"worker_sha256": "e3b0"}}
    with pytest.raises(ValueError, match=r"worker\.worker_sha256: None -> 'e3b0'"):
        run(2, later)
    assert run(2, later, allow_differing=["worker.worker_sha256"])["sample_id"] == [0, 1]
