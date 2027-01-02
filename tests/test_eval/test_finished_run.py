"""A finished result file is compared with the run that finds it before srbf calls it done (Benchmark.check_finished,
srbf.finished): with what a partial file is compared with, and without starting the method."""
import copy
import hashlib
import pickle
import sys
from importlib import metadata

import numpy as np
import pytest

from srbf import config as run_config
from srbf.benchmark import Benchmark
from srbf.core import EvaluationResult, EvaluationSample
from srbf.data_sources import CatalogSource
from srbf.finished import finished_identity, unit_stamp
from srbf.result_checks import OtherRun
from srbf.shards import _identity
from srbf.subprocess_adapter import WorkerProcess
from srbf.sweep import Sweep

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

    draws_identities, check_resume = CatalogSource.draws_identities, CatalogSource.check_resume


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
    run(_meta(config_sha="c2"))                                      # another config file that asks for this very run
    for change, entry in [({"git__commit": "bbb"}, "git.commit"),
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


def test_an_explicit_limit_does_not_hide_that_another_run_wrote_the_file(suite, tmp_path):
    """With a limit given and reached, from_config builds no source at all: the file's record is compared all the same."""
    suite.write(", limit: 3")
    first = Benchmark.from_config(str(suite.path), experiment="first", limit_override=3)
    first.run(verbose=False, progress=False, meta=_meta())
    done = Benchmark.from_config(str(suite.path), experiment="first", limit_override=3)
    assert done.completed and done.check_finished(_meta()) == {}
    with pytest.raises(OtherRun, match="git.commit: 'aaa' -> 'bbb'"):
        done.check_finished(_meta(git__commit="bbb"))


SWEPT = """experiments:
  first:
    run:
      data_source: {{catalog: first}}
      model_adapter: {{type: fake, k: !sweep {{name: ladder, values: [{rungs}]}}}}
      runner: {{output: !sweep {{name: ladder, values: [{outputs}]}}, candidates: false}}
"""


def _swept(tmp_path, *rungs, outputs=None):
    outputs = outputs or [f"{tmp_path}/k{k}.pkl" for k in rungs]
    return SWEPT.format(rungs=", ".join(map(str, rungs)), outputs=", ".join(map(str, outputs)))


def test_the_same_run_is_done_however_the_config_spells_it(suite, tmp_path, capsys, monkeypatch):
    """Two spellings of the config's path, a comment, another experiment and one more rung: none of them is part of a
    run, so every finished run stays done, and only the new rung is fitted."""
    from srbf.__main__ import main

    suite.path.write_text(_swept(tmp_path, 1, 2))
    main(["run", "-c", str(suite.path)])
    files, built = [tmp_path / f"k{k}.pkl" for k in (1, 2)], suite.built
    kept = [path.read_bytes() for path in files]
    monkeypatch.chdir(tmp_path)
    main(["run", "-c", "config.yaml"])
    main(["run", "-c", f"../{tmp_path.name}/config.yaml"])
    assert suite.built == built and [path.read_bytes() for path in files] == kept
    suite.path.write_text("# one more rung\n" + _swept(tmp_path, 1, 2, 4) + _swept(tmp_path, 8).replace("experiments:\n", "")
                          .replace("  first:", "  second:"))
    main(["run", "-c", "config.yaml", "--experiment", "first"])
    assert suite.built == built + 1 and [path.read_bytes() for path in files] == kept and (tmp_path / "k4.pkl").exists()
    capsys.readouterr()
    with pytest.raises(SystemExit) as ended:
        main(["status", "-c", "config.yaml", "--experiment", "first"])
    assert ended.value.code == 0 and "3 of 3 run(s) done" in capsys.readouterr().out


def test_a_suite_leaves_a_file_another_job_finished_while_it_ran(suite, tmp_path, monkeypatch):
    """`srbf run` reads every result file at its start; the second run's is finished by another job during the first."""
    from srbf.__main__ import main

    suite.path.write_text(_swept(tmp_path, 1, 2))
    evaluate, seen = _Adapter.evaluate_sample, []

    def fit(self, problem):
        seen.append(problem)
        if len(seen) == 1:
            main(["run", "-c", str(suite.path), "--sweep-filter", "ladder=2"])
            seen.append((tmp_path / "k2.pkl").read_bytes())
        return evaluate(self, problem)

    monkeypatch.setattr(_Adapter, "evaluate_sample", fit)
    main(["run", "-c", str(suite.path)])
    assert [item for item in seen if isinstance(item, bytes)] == [(tmp_path / "k2.pkl").read_bytes()]
    assert len(seen) == 3 + 3 + 1                                             # three problems a run, none fitted twice


def test_the_file_of_another_rung_is_not_this_runs(suite, tmp_path):
    """The rungs of one config share its file and its hash; what tells them apart is what each asks for."""
    from srbf.__main__ import main

    suite.path.write_text(_swept(tmp_path, 1, 2))
    main(["run", "-c", str(suite.path), "--sweep-filter", "ladder=1"])
    (tmp_path / "k1.pkl").rename(tmp_path / "k2.pkl")
    with pytest.raises(SystemExit) as refused:
        main(["run", "-c", str(suite.path), "--sweep-filter", "ladder=2"])
    assert "model_adapter.k: 1 -> 2, sweep.ladder: 1 -> 2" in str(refused.value)
    assert "pass --allow-differing run.sha256" in str(refused.value)


@pytest.mark.parametrize("command", ["run", "status"])
def test_runs_that_share_one_result_file_are_refused(suite, tmp_path, command):
    from srbf.__main__ import main

    suite.path.write_text(_swept(tmp_path, 1, 2, outputs=[tmp_path / "one.pkl"] * 2))
    with pytest.raises(SystemExit) as refused:
        main([command, "-c", str(suite.path)])
    assert f"{tmp_path}/one.pkl: experiment=first, ladder=1; experiment=first, ladder=2" in str(refused.value)
    assert not (tmp_path / "one.pkl").exists() and suite.built == 0
    if command == "run":                                                      # one of them alone is a run like any other
        main(["run", "-c", str(suite.path), "--sweep-filter", "ladder=2"])
        assert (tmp_path / "one.pkl").exists()


def test_files_of_other_draws_are_all_named_and_nothing_is_fitted(suite, tmp_path):
    from srbf.__main__ import main

    suite.draws = "d1"
    main(["run", "-c", str(suite.path)])
    suite.draws, built = "d2", suite.built
    with pytest.raises(SystemExit) as refused:
        main(["run", "-c", str(suite.path)])
    said = str(refused.value)
    assert "nothing was fitted; 2 result file(s) of other runs" in said and suite.built == built
    assert f"{tmp_path}/first.pkl: " in said and f"{tmp_path}/second.pkl: " in said


def test_a_started_file_with_problems_srbf_failed_is_not_continued(suite, tmp_path):
    """Its rows would have to be run again anyway: the run stops before a fit, and the other runs of the config go on."""
    from srbf.__main__ import main

    main(["run", "-c", str(suite.path), "--experiment", "first", "--limit", "2"])
    with (tmp_path / "first.pkl").open("rb") as handle:
        started = pickle.load(handle)
    started["prediction_success"][1], started["error"] = False, [None, "the worker did not start"]
    started["error_class"] = [None, "infra"]
    (tmp_path / "first.pkl").write_bytes(pickle.dumps(started))
    with pytest.raises(SystemExit) as refused:
        main(["run", "-c", str(suite.path)])
    assert "srbf itself failed" in str(refused.value) and "aside" in str(refused.value)
    with (tmp_path / "first.pkl").open("rb") as handle:
        assert pickle.load(handle)["eval_row_index"] == [0, 1]
    with (tmp_path / "second.pkl").open("rb") as handle:
        assert pickle.load(handle)["eval_row_index"] == [0, 1, 2]


def test_the_content_of_a_local_catalog_is_part_of_the_run():
    recorded = {**_meta(), "inputs": {"catalog": {"path": "/c.npz", "size": 1, "sha256": "k1"}}}
    now, unknown = finished_identity({**_meta(), "inputs": {"catalog": {"sha256": "k2"}}}, recorded, {"type": "oracle"})
    assert {key for key in now if now[key] != _identity(recorded)[key]} == {"inputs.catalog.sha256"} and unknown == {}
    now, unknown = finished_identity(_meta(), recorded, {"type": "oracle"})        # moved away, or read on another machine
    assert now == _identity(recorded) and unknown == {"inputs.catalog.sha256": "the catalog is not on this machine"}


def test_the_stamp_of_a_unit_names_what_its_result_depends_on(place, tmp_path):
    """And not the config file around it: the ladder scripts pass over a finished unit while its stamp holds."""
    block, _ = place
    (tmp_path / "c.npz").write_bytes(b"catalog")
    run = {"data_source": {"catalog": str(tmp_path / "c.npz")}, "runner": {"output": "a.pkl"},
           "model_adapter": {**block, "timeout": Sweep([1, 2], "ladder")}}
    config = {"experiments": {"a": {"run": run}}}
    first = unit_stamp(config, "a", ladder=1)

    def with_(**changes):
        made = copy.deepcopy(config)
        for path, value in changes.items():
            *parts, last = path.split("__")
            node = made["experiments"]["a"]["run"]
            for part in parts:
                node = node[part]
            node[last] = value
        return made

    longer = with_(model_adapter__timeout=Sweep([1, 2, 4], "ladder"), runner__output="elsewhere.pkl")
    longer["experiments"]["b"] = longer["experiments"]["a"]
    assert unit_stamp(longer, "a", ladder=1) == first
    assert unit_stamp(config, "a", ladder=2) != first
    assert unit_stamp(with_(model_adapter__env={"A": "1"}), "a", ladder=1) != first
    for name, changed in (("c.npz", b"another catalog"), ("toy_worker.py", WORKER.encode() + b"# edited\n"),
                          ("ckpt/model.safetensors", b"trained on")):
        kept = (tmp_path / name).read_bytes()
        (tmp_path / name).write_bytes(changed)
        assert unit_stamp(config, "a", ladder=1) != first, name
        (tmp_path / name).write_bytes(kept)
    assert unit_stamp(config, "a", ladder=1) == first
    with pytest.raises(ValueError, match="no run of experiment 'a' with"):
        unit_stamp(config, "a", ladder=3)


def test_srbf_run_compares_every_finished_file_before_it_fits_anything(suite, tmp_path, capsys):
    """The first run of the config has work to do, the second is finished with a setting as it was before an edit."""
    from srbf.__main__ import main

    main(["run", "-c", str(suite.path), "--experiment", "second"])
    main(["run", "-c", str(suite.path), "--experiment", "second"])           # its own file: done, nothing to say
    suite.path.write_text(suite.path.read_text().replace("type: fake", "type: fake, beam: 8") + "# edited\n")
    with pytest.raises(SystemExit) as refused:
        main(["run", "-c", str(suite.path)])
    assert "nothing was fitted; 1 finished result file(s) of other runs" in str(refused.value)
    assert f"{tmp_path}/second.pkl" in str(refused.value) and "model_adapter.beam: not set -> 8" in str(refused.value)
    assert not (tmp_path / "first.pkl").exists()
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(["status", "-c", str(suite.path)])                              # reading results asks for nothing
    out = capsys.readouterr().out
    assert "done                  3 / 3       experiment=second" in out and "not started" in out
    main(["run", "-c", str(suite.path), "--allow-differing", "run.sha256"])
    with (tmp_path / "first.pkl").open("rb") as handle:
        assert len(pickle.load(handle)["eval_row_index"]) == 3


def test_a_busy_candidate_store_ends_the_run_with_one_line(suite, monkeypatch):
    from srbf.__main__ import main
    from srbf.candidates import StoreInUse

    def busy(self, **kwargs):
        raise StoreInUse("busy candidate store")

    monkeypatch.setattr(Benchmark, "run", busy)
    with pytest.raises(SystemExit) as refused:
        main(["run", "-c", str(suite.path)])
    message = str(refused.value)
    assert message.startswith("run: ") and message.endswith("busy candidate store") and len(message.splitlines()) == 1
