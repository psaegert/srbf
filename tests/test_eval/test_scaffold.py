"""``srbf new``: the scaffold writes a worker, a suite config, requirements and a test, in the bench
layout under the asset root or in the repo layout of a pull request, and the worker it writes runs."""
import sys
import textwrap
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from srbf.config import load_run_config, select_experiment
from srbf.scaffold import scaffold_adapter
from srbf.suites import SRBF_CATALOGS


def test_bench_layout_under_the_asset_root(tmp_path, monkeypatch):
    monkeypatch.setenv("SRBF_ROOT", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    scaffold = scaffold_adapter("mymethod")
    adapter_dir = tmp_path / "adapters" / "mymethod"
    assert [p.name for p in scaffold.files] == ["worker.py", "config.yaml", "requirements.txt", "test_worker.py"]
    assert all(p.parent == adapter_dir for p in scaffold.files)
    raw = load_run_config(str(scaffold.config))
    assert list(raw["experiments"]) == list(SRBF_CATALOGS)
    model_cfg = select_experiment(raw, "fastsrb")["model_adapter"]
    assert model_cfg["type"] == "subprocess"
    assert model_cfg["worker"] == "{{ROOT}}/adapters/mymethod/worker.py"
    assert model_cfg["python"] == "{{ROOT}}/envs/mymethod/bin/python"
    assert model_cfg["simplipy_engine"] == "acj-4-llm_0.15"
    assert select_experiment(raw, "feynman")["runner"]["output"] == "{{ROOT}}/results/evaluation/mymethod/feynman.pkl"
    assert "python -m venv" in " ".join(scaffold.next_steps)
    assert (adapter_dir / "test_worker.py").read_text().count('"config.yaml"') == 1
    with pytest.raises(FileExistsError):
        scaffold_adapter("mymethod")
    scaffold_adapter("mymethod", force=True)


def test_explicit_dir_and_python(tmp_path, monkeypatch):
    monkeypatch.setenv("SRBF_ROOT", str(tmp_path / "root"))
    scaffold = scaffold_adapter("other", directory=str(tmp_path / "elsewhere"), python="/opt/venv/bin/python")
    model_cfg = select_experiment(load_run_config(str(scaffold.config)), "fastsrb")["model_adapter"]
    assert model_cfg["worker"] == str(tmp_path / "elsewhere" / "other" / "worker.py")  # outside the root: absolute
    assert model_cfg["python"] == "/opt/venv/bin/python"
    assert not any("python -m venv" in step for step in scaffold.next_steps)


def test_repo_layout(tmp_path, monkeypatch):
    repo = tmp_path / "srbf"
    (repo / "src" / "srbf" / "worker" / "models").mkdir(parents=True)
    (repo / "pyproject.toml").write_text('[project]\nname = "srbf"\n')
    monkeypatch.chdir(repo / "src")
    scaffold = scaffold_adapter("newmethod", repo=True)
    assert scaffold.files == [
        repo / "src/srbf/worker/models/newmethod_worker.py",
        repo / "configs/evaluation/newmethod_srbf.yaml",
        repo / "envs/newmethod/requirements.txt",
        repo / "tests/test_workers/test_newmethod_worker.py",
    ]
    model_cfg = select_experiment(load_run_config(str(scaffold.config)), "fastsrb")["model_adapter"]
    assert model_cfg["worker"] == "newmethod"  # a built-in name once merged
    assert "newmethod_srbf.yaml" in (repo / "tests/test_workers/test_newmethod_worker.py").read_text()
    assert any("docs/models.md" in step for step in scaffold.next_steps)


def test_bad_names_and_missing_checkout(tmp_path, monkeypatch):
    for bad in ("My-Method", "1abc", "", "a b"):
        with pytest.raises(ValueError):
            scaffold_adapter(bad, directory=str(tmp_path))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="srbf checkout"):
        scaffold_adapter("fine", repo=True)


def test_the_scaffolded_worker_fits_the_toy_problem(tmp_path, monkeypatch):
    from srbf.testing import fit_once

    monkeypatch.setenv("SRBF_ROOT", str(tmp_path))
    scaffold = scaffold_adapter("linear", python=sys.executable)
    record = fit_once(config=scaffold.config)
    assert record["prediction_success"], record.get("error")
    assert "x1" in record["predicted_expression"] and "x2" in record["predicted_expression"]
    assert len(record["y_pred_val"]) == 12


def _run_the_test(path):
    """The test that ``srbf new`` wrote, called as pytest calls it."""
    module: dict = {"__file__": str(path)}
    exec(compile(path.read_text(), str(path), "exec"), module)
    [test] = [value for name, value in module.items() if name.startswith("test_")]
    test()


def test_the_test_that_comes_with_the_worker_fails_when_the_methods_own_prediction_does(tmp_path, monkeypatch):
    monkeypatch.setenv("SRBF_ROOT", str(tmp_path))
    scaffold = scaffold_adapter("linear", python=sys.executable)
    worker, test = scaffold.files[0], scaffold.files[3]
    _run_the_test(test)
    worker.write_text(worker.read_text() + textwrap.dedent('''

        written = fit

        def fit(*args, **kwargs):
            def predict(candidate, x):
                raise ValueError("no such column")
            return {**written(*args, **kwargs), "predict": predict}
    '''))
    with pytest.raises(AssertionError, match="ValueError: no such column"):
        _run_the_test(test)


def _example(before: str, language: str) -> str:
    """The first ``language`` block of docs/adapters.md after the text ``before``."""
    guide = (Path(__file__).parents[2] / "docs" / "adapters.md").read_text(encoding="utf-8")
    return guide.split(before, 1)[1].split(f"```{language}\n", 1)[1].split("```", 1)[0]


@pytest.mark.parametrize("text, error", [("E*x1", None), ("sqrt(x1) + Abs(x2)", None), ("gamma(x1)", "does not read gamma"),
                                         ("x1 + x7", "x7")])
def test_the_guides_in_process_example_reads_an_answer_as_a_workers(text, error, monkeypatch):
    """The adapter class printed in docs/adapters.md, around a method that returns ``text``: its answer is the one srbf
    reads from a worker that returns the same text, and an unknown function or variable is an error."""
    from simplipy import SimpliPyEngine
    from symbolic_data.token_ops import normalize_expression

    from srbf.candidates import evaluate_prefix, read_expression
    from srbf.core import EvaluationSample

    class Regressor:
        def fit(self, x, y):
            assert x.shape == (8, 2) and y.shape == (8,)

        def expression(self):
            return text

        def predict(self, x):                                 # as scikit-learn's: it refuses an empty table
            assert len(x)
            return np.zeros(len(x))

    method = ModuleType("mymethod")
    method.Regressor = Regressor
    monkeypatch.setitem(sys.modules, "mymethod", method)
    example: dict = {}
    exec(_example("An in-process adapter writes its expression", "python"), example)
    engine = SimpliPyEngine.load("acj-4-llm_0.15", install=True)
    adapter = example["MyMethodAdapter"](simplipy_engine=engine)
    adapter.prepare()
    x = np.linspace(0.5, 4.0, 16).reshape(8, 2)
    record = adapter.evaluate_sample(EvaluationSample(
        x_support=x, y_support=x[:, :1], x_validation=x[:0], y_validation=x[:0, :1],
        metadata={"variables": ["v1", "v2"]})).to_mapping()
    if error is not None:
        assert not record["prediction_success"] and error in record["error"]
        return
    assert record["prediction_success"], record.get("error")
    prefix = read_expression(engine, text, ["x1", "x2"])
    assert record["predicted_expression_prefix"] == normalize_expression(prefix)
    assert np.array_equal(record["y_pred"], evaluate_prefix(engine, prefix, ["x1", "x2"], x)[0])
