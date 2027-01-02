"""``srbf check``: the doctor walks a config end to end on real problems and names the failing step."""
import hashlib
import sys
import textwrap

import pytest
import yaml

from srbf import config as run_config
from srbf.check import check_config
from srbf.testing import toy_sample


class _ToySource:
    def __init__(self, n: int = 2) -> None:
        self._n = n

    def __iter__(self):
        for seed in range(self._n):
            yield toy_sample(seed)

    def size_hint(self):
        return self._n


@pytest.fixture
def toy_catalog(monkeypatch):
    monkeypatch.setattr(run_config, "build_catalog_source", lambda *args, **kwargs: _ToySource())


def _write(tmp_path, **model_overrides) -> str:
    model = {"type": "subprocess", "worker": "example", "python": sys.executable, "simplipy_engine": "acj-4-llm_0.16",
             "config_provenance": "harness_tuned", "timeout": 120}
    model.update(model_overrides)
    config = {"run": {"data_source": {"catalog": "toy", "sampling": {"n_support": 48}}, "model_adapter": model,
                      "runner": {"output": str(tmp_path / "out" / "toy.pkl"), "save_every": 10}}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return str(path)


def _names(report):
    return [step.name for step in report.steps]


def test_passes_on_the_example_worker(tmp_path, toy_catalog, capsys):
    report = check_config(_write(tmp_path), log=print)
    out = capsys.readouterr().out
    assert report.ok, out
    assert _names(report).count("fit") == 2 and len(report.records) == 2
    assert all(record["prediction_success"] for record in report.records)
    assert "PASS" in out and "FVU val" in out and "worker info" in out
    assert (tmp_path / "out").is_dir()  # the output directory is created up front


def test_names_draws_of_another_protocols_release(tmp_path, monkeypatch):
    from srbf import releases

    source = _ToySource()
    source.draws_identities = lambda: [{"manifest_sha256": releases.RELEASES["2026-12"].manifest_sha256}]
    monkeypatch.setattr(run_config, "build_catalog_source", lambda *args, **kwargs: source)
    monkeypatch.setattr(releases, "PROTOCOL_DEV", "2026-12.dev_9")
    failed = check_config(_write(tmp_path), log=lambda _: None).failed
    assert [step.name for step in failed] == ["draws"] and "Release 2026-12" in failed[0].detail


def test_names_a_missing_interpreter(tmp_path, toy_catalog):
    report = check_config(_write(tmp_path, python="/nonexistent/venv/bin/python"), log=lambda _: None)
    assert not report.ok
    assert [step.name for step in report.failed] == ["python"]
    assert "fit" not in _names(report)
    assert "model_adapter.python" in report.failed[0].hint


def test_names_a_bad_provenance_and_a_missing_worker(tmp_path, toy_catalog):
    report = check_config(_write(tmp_path, config_provenance="whatever", worker="/nonexistent/worker.py"), log=lambda _: None)
    assert [step.name for step in report.failed] == ["config_provenance", "worker"]


def test_reports_the_workers_error_per_problem(tmp_path, toy_catalog):
    worker = tmp_path / "failing_worker.py"
    worker.write_text(textwrap.dedent('''
        def fit(x, y, *, x_val, variables, meta, options, state):
            return {"error": "this method needs at least three variables"}
    '''))
    report = check_config(_write(tmp_path, worker=str(worker)), log=lambda _: None)
    failed = report.failed
    assert [step.name for step in failed] == ["fit", "fit"]
    assert "at least three variables" in failed[0].detail


def test_reports_a_config_that_does_not_load(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("suite: srbf\n")  # no run: template
    report = check_config(str(path), log=lambda _: None)
    assert [step.name for step in report.failed] == ["config"]


def test_checks_the_chosen_experiment_of_a_suite(tmp_path, toy_catalog):
    path = tmp_path / "suite.yaml"
    path.write_text(textwrap.dedent(f'''
        suite: [fastsrb, feynman]
        run:
          data_source: {{sampling: {{n_support: 48}}}}
          model_adapter:
            type: subprocess
            worker: example
            python: {sys.executable}
            simplipy_engine: acj-4-llm_0.16
            config_provenance: harness_tuned
          runner:
            output: '{tmp_path}/{{catalog}}.pkl'
    '''))
    lines = []
    report = check_config(str(path), experiment="feynman", n_problems=1, log=lines.append)
    assert report.ok, "\n".join(lines)
    assert "[feynman]" in lines and _names(report).count("fit") == 1
    assert any(f"{tmp_path}/feynman.pkl" in line for line in lines)


def test_a_run_records_what_the_worker_reports_about_itself(tmp_path, toy_catalog):
    """The worker's info() (interpreter, versions) is part of what ran: it is stored with the result file."""
    import pickle

    from srbf import Benchmark
    (benchmark,) = Benchmark.runs_from_config(_write(tmp_path))
    benchmark.run(verbose=False, progress=False)
    with open(tmp_path / "out" / "toy.pkl", "rb") as handle:
        meta = pickle.load(handle)["__meta__"]
    assert meta["worker"]["python"] == sys.executable
    assert "python_version" in meta["worker"]
    # the worker's own code by hash, and every package of its interpreter with the version an import finds
    from importlib import metadata

    from srbf.subprocess_adapter import resolve_worker
    assert meta["worker"]["worker_sha256"] == hashlib.sha256(resolve_worker("example").read_bytes()).hexdigest()
    packages = meta["worker"]["packages"]
    assert packages["numpy"] == metadata.version("numpy") and "packages_error" not in meta["worker"]
    assert list(packages) == sorted(packages, key=str.lower)
    # a run driven from Python documents itself like `srbf run`: the config, its hash and text, the code and the machine
    assert meta["config"].endswith(".yaml") and meta["config_sha"]
    assert meta["config_text"] == open(meta["config"], encoding="utf-8").read()
    assert {"git", "system", "env", "inputs", "timestamp"} <= set(meta)


def test_a_package_listing_that_fails_is_named_and_the_worker_still_serves(monkeypatch):
    import importlib.util

    from srbf.worker import RUNNER_PATH
    spec = importlib.util.spec_from_file_location("srbf_runner_under_test", RUNNER_PATH)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    def broken():
        raise RuntimeError("a distribution without metadata")
    monkeypatch.setattr(runner, "_packages", broken)
    out = runner._environment(runner)                      # any module with a source file stands in for a worker
    assert out["packages"] is None and out["packages_error"] == "RuntimeError: a distribution without metadata"
    assert out["worker_sha256"] == hashlib.sha256(open(RUNNER_PATH, "rb").read()).hexdigest()


def test_the_candidates_are_judged_and_an_unreadable_one_is_named(tmp_path, toy_catalog):
    report = check_config(_write(tmp_path, options={"nested": True}), log=lambda _: None)
    assert report.ok
    steps = [step for step in report.steps if step.name == "candidates"]
    assert len(steps) == 2 and all("3 candidates: 3 judged" in step.detail for step in steps)
    worker = tmp_path / "worker.py"
    worker.write_text(textwrap.dedent('''
        def fit(x, y, *, x_val, variables, meta, options, state):
            return {"expression": "2.0*x1 - 0.5*x2 + 1.0", "candidates": ["zeta(x1)", "x1"]}
    '''))
    report = check_config(_write(tmp_path, worker=str(worker)), log=lambda _: None)
    assert [step.name for step in report.failed] == ["candidates", "candidates"]
    assert "3 candidates: 2 judged, 1 unreadable" in report.failed[0].detail and "zeta" in report.failed[0].detail
    assert "docs/adapters.md#candidates" in report.failed[0].hint


@pytest.mark.parametrize("fails", [False, True])
def test_an_answer_that_the_method_cannot_predict_with_fails_the_check(tmp_path, toy_catalog, fails):
    worker = tmp_path / "worker.py"
    worker.write_text(textwrap.dedent('''
        def fit(x, y, *, x_val, variables, meta, options, state):
            def predict(candidate, points):
                if options["fails"]:
                    raise ValueError("no such column")
                return [2.0 * a - 0.5 * b + 1.0 for a, b in points]

            return {"expression": "2*%s - 0.5*%s + 1" % tuple(variables), "predict": predict}
    '''))
    said: list[str] = []
    report = check_config(_write(tmp_path, worker=str(worker), options={"fails": fails}), log=said.append)
    fits = [step for step in report.steps if step.name == "fit"]
    assert [step.ok for step in fits] == [not fails] * 2, said
    assert all("gave no values for its answer: ValueError: no such column" in step.detail for step in fits if fails)
    assert {step.name for step in report.failed} == ({"candidates", "fit"} if fails else set()), said
    assert all("docs/adapters.md#the-methods-own-prediction" in step.hint for step in report.failed), said
