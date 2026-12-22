"""A finished result file is compared with the run that finds it before srbf calls it done (Benchmark.check_finished,
srbf.finished): with what a partial file is compared with, and without starting the method."""
import hashlib
import pickle
import sys
from importlib import metadata

import numpy as np
import pytest

from srbf import config as run_config
from srbf.benchmark import Benchmark
from srbf.core import EvaluationResult, EvaluationSample
from srbf.finished import finished_identity
from srbf.shards import _identity
from srbf.subprocess_adapter import WorkerProcess

WORKER = '''
import hashlib, os
from importlib import metadata

def load(options):
    return options["model_path"]

def info(folder):
    with open(os.path.join(folder, "model.safetensors"), "rb") as handle:
        weights = hashlib.sha256(handle.read()).hexdigest()
    return {"worker": "toy", "simplipy": metadata.version("simplipy"), "simplipy_engine": "acj-4",
            "model_sha256": weights}

def fit(x, y, *, x_val, variables, meta, options, state):
    return {"expression": "x1"}
'''


def _meta(**changes):
    meta = {"env": {"srbf": "0.23.0", "simplipy": "0.16.2", "symbolic_data": "0.21.0"},
            "git": {"commit": "aaa", "tracked_diff_sha": None}, "config_sha": "c1", "experiment": None,
            "protocol_dev": "2026-12.dev_1"}
    for key, value in changes.items():
        head, _, tail = key.partition("__")
        meta[head] = {**meta[head], tail: value} if tail else value
    return meta


@pytest.fixture
def place(tmp_path):
    """A worker of its own with a checkpoint: (its model_adapter block, what it reports once it is up)."""
    (tmp_path / "toy_worker.py").write_text(WORKER)
    (tmp_path / "ckpt").mkdir()
    (tmp_path / "ckpt" / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "ckpt" / "model.yaml").write_text("simplipy_engine: acj-4\n")
    process = WorkerProcess(python=sys.executable, worker=tmp_path / "toy_worker.py",
                            options={"model_path": str(tmp_path / "ckpt")})
    process.start()
    process.close()
    return ({"type": "subprocess", "worker": str(tmp_path / "toy_worker.py"), "python": sys.executable,
             "options": {"model_path": str(tmp_path / "ckpt")}}, process.info)


def test_what_a_worker_would_report_is_found_without_starting_it(place, monkeypatch):
    block, info = place
    assert info["simplipy"] == metadata.version("simplipy") and info["packages"] and info["worker_sha256"]
    monkeypatch.setattr(WorkerProcess, "start", lambda self: pytest.fail("a worker was started"))
    recorded = {**_meta(), "worker": info}
    now, unknown = finished_identity(_meta(), recorded, block)
    assert now == _identity(recorded) and unknown == {}


def test_a_changed_worker_checkpoint_or_package_is_found(place, tmp_path):
    block, info = place
    recorded = {**_meta(), "worker": info}

    def moved():
        now, unknown = finished_identity(_meta(), recorded, block)
        assert unknown == {}
        return {key: value for key, value in now.items() if value != _identity(recorded)[key]}

    (tmp_path / "ckpt" / "model.safetensors").write_bytes(b"trained on")
    assert moved() == {"worker.model_sha256": hashlib.sha256(b"trained on").hexdigest()}
    (tmp_path / "ckpt" / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "ckpt" / "model.yaml").write_text("simplipy_engine: acj-5\n")
    assert moved() == {"worker.simplipy_engine": "acj-5"}
    (tmp_path / "ckpt" / "model.yaml").write_text("simplipy_engine: acj-4\n")
    (tmp_path / "toy_worker.py").write_text(WORKER + "# another worker\n")
    assert list(moved()) == ["worker.worker_sha256"]
    (tmp_path / "toy_worker.py").write_text(WORKER)
    recorded["worker"] = {**info, "simplipy": "0.1.0", "packages": {**info["packages"], "simplipy": "0.1.0"}}
    assert moved() == {"worker.simplipy": metadata.version("simplipy")}
    # a method that ran in a worker and now runs inside srbf
    now, _ = finished_identity(_meta(), {**_meta(), "worker": info}, {"type": "oracle"})
    assert now["worker.worker_sha256"] is None and now["worker.simplipy"] is None


def test_what_is_not_on_this_machine_is_named_and_not_taken_for_a_difference(place, tmp_path):
    block, info = place
    recorded = {**_meta(), "worker": info}
    (tmp_path / "ckpt").rename(tmp_path / "gone")
    now, unknown = finished_identity(_meta(), recorded, {**block, "python": str(tmp_path / "no_python")})
    assert now == _identity(recorded)
    assert sorted(unknown) == ["worker.model_sha256", "worker.simplipy", "worker.simplipy_engine"]
    now, unknown = finished_identity(_meta(), recorded, {"type": "mypackage.adapters:build"})
    assert now == _identity(recorded) and "worker.worker_sha256" in unknown


class _Source:
    def __init__(self, count, skip, draws=None):
        self.rows, self.draws = range(count)[skip:], draws

    def __iter__(self):
        data = np.zeros((2, 1))
        for i in self.rows:
            yield EvaluationSample(x_support=data, y_support=data, x_validation=data, y_validation=data,
                                   metadata={"eval_row_index": i, "draws_sha256": self.draws})

    def size_hint(self):
        return len(self.rows)

    def draws_identity(self):
        return None if self.draws is None else {"path": "/d.npz", "size": 1, "sha256": self.draws}


class _Adapter:
    def evaluate_sample(self, problem):
        return EvaluationResult({**problem.clone_metadata(), "prediction_success": True})


@pytest.fixture
def suite(tmp_path, monkeypatch):
    """A config of two experiments with three problems each; ``suite.draws`` is what their source reads."""

    class Suite:
        path, draws, built = tmp_path / "config.yaml", None, 0

        def write(self, runner=""):
            blocks = "".join(f"  {name}:\n    run:\n      data_source: {{catalog: {name}, draws: {{root: d}}}}\n"
                             f"      model_adapter: {{type: fake}}\n"
                             f"      runner: {{output: '{tmp_path}/{name}.pkl', candidates: false{runner}}}\n"
                             for name in ("first", "second"))
            self.path.write_text("experiments:\n" + blocks)

    made = Suite()
    made.write()

    def adapter(config):
        made.built += 1
        return _Adapter()

    def source(config, *, target_size, skip, **_):
        return _Source(3 if target_size is None else skip + target_size, skip, made.draws)

    monkeypatch.setattr(run_config, "build_catalog_source", source)
    monkeypatch.setattr(run_config, "build_model_adapter", adapter)
    return made


@pytest.mark.parametrize("limit", ["", ", limit: 3"])                 # the source says it is finished, or the limit
def test_a_finished_file_is_done_again_only_for_the_run_that_wrote_it(suite, tmp_path, limit):
    suite.write(limit)

    def run(meta, **kwargs):
        bench = Benchmark.from_config(str(suite.path), experiment="first", **kwargs)
        return bench, bench.run(verbose=False, progress=False, meta=meta)

    run(_meta())
    kept, built = (tmp_path / "first.pkl").read_bytes(), suite.built
    bench, rows = run(_meta())
    assert bench.completed and rows["eval_row_index"] == [0, 1, 2]
    for change, entry in [({"config_sha": "c2"}, "config_sha: 'c1' -> 'c2'"), ({"git__commit": "bbb"}, "git.commit"),
                          ({"env__srbf": "0.24.0"}, "env.srbf"), ({"env__simplipy": "0.17.0"}, "env.simplipy"),
                          ({"protocol_dev": "2026-12.dev_2"}, "protocol_dev")]:
        with pytest.raises(ValueError, match="its 3 rows were written by another run") as refused:
            run(_meta(**change))
        assert entry in str(refused.value)
        run(_meta(**change), allow_differing=[entry.split(":")[0]])
    suite.draws = "d2"
    with pytest.raises(ValueError, match="3 rows come from drawn afresh; this run reads d2"):
        run(_meta())
    assert suite.built == built and (tmp_path / "first.pkl").read_bytes() == kept     # no adapter, nothing written


def test_srbf_run_compares_every_finished_file_before_it_fits_anything(suite, tmp_path, capsys):
    """The first run of the config has work to do, the second is finished under the config as it was before an edit."""
    from srbf.__main__ import main

    main(["run", "-c", str(suite.path), "--experiment", "second"])
    main(["run", "-c", str(suite.path), "--experiment", "second"])           # its own file: done, nothing to say
    suite.path.write_text(suite.path.read_text() + "# edited\n")
    with pytest.raises(SystemExit) as refused:
        main(["run", "-c", str(suite.path)])
    assert "nothing was fitted; 1 finished result file(s) of other runs" in str(refused.value)
    assert f"{tmp_path}/second.pkl" in str(refused.value) and "config_sha" in str(refused.value)
    assert not (tmp_path / "first.pkl").exists()
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(["status", "-c", str(suite.path)])                              # reading results asks for nothing
    out = capsys.readouterr().out
    assert "done                  3 / 3       experiment=second" in out and "not started" in out
    main(["run", "-c", str(suite.path), "--allow-differing", "config_sha"])
    with (tmp_path / "first.pkl").open("rb") as handle:
        assert len(pickle.load(handle)["eval_row_index"]) == 3
