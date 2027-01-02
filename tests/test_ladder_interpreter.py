"""The ladder runners start srbf as their own interpreter's module (``python -m srbf``), never as ``srbf`` from PATH.
On a measuring machine the runner is called as ``<env>/bin/python scripts/run_timing_ladder.py`` without the env
activated, so PATH names no srbf at all (the 2026-12-08 solomon smoke: ``FileNotFoundError: 'srbf'``)."""
import importlib.util
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
#: a PATH without the runner env's bin: the system's directories only
BARE_PATH = os.pathsep.join(("/usr/bin", "/bin"))


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _catalog(path: Path) -> Path:
    from symbolic_data import Problem, ProblemSource

    x = np.linspace(0.5, 4.0, 16).reshape(-1, 1)
    y = 2.0 * x + 1.0
    problem = Problem(x_support=x, y_support=y, y_support_noisy=y, x_validation=x[:4], y_validation=y[:4],
                      y_validation_noisy=y[:4], skeleton=["+", "*", "<constant>", "x1", "<constant>"],
                      expression=["+", "*", "2", "x1", "1"], constants=[2.0, 1.0], variables=["x1"], complexity=5,
                      eq_id="line-1")
    ProblemSource({"problems": [problem.to_dict()]}).to_catalog(name="line").save(str(path))
    return path


def _config(tmp_path: Path) -> Path:
    """One catalog, the built-in example worker (least squares, standard library only), its ridge as the ladder."""
    catalog = _catalog(tmp_path / "line.npz")
    path = tmp_path / "ladder.yaml"
    path.write_text(f"""experiments:
  line:
    data_source:
      catalog: {catalog}
    model_adapter:
      type: subprocess
      worker: example
      config_provenance: upstream_default
      simplipy_engine: acj-4-llm_0.15
      options:
        ridge: !sweep {{name: ladder, values: [1, 2]}}
    runner:
      output: !sweep {{name: ladder, values: ['{{{{ROOT}}}}/r/line/ridge_1.pkl', '{{{{ROOT}}}}/r/line/ridge_2.pkl']}}
""", encoding="utf-8")
    return path


def test_the_timing_ladder_runs_from_an_interpreter_whose_env_is_not_activated(tmp_path: Path) -> None:
    config = _config(tmp_path)
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    env["PATH"] = BARE_PATH
    assert shutil.which("srbf", path=BARE_PATH) is None, "the test needs a PATH that names no srbf"
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_timing_ladder.py"), "-c", str(config),
                           "--full-suite", "--model-name", "m", "--root", str(tmp_path), "--rungs", "1"],
                          env=env, capture_output=True, text=True, timeout=600)
    marks = tmp_path / "suite" / "m" / "marks"
    unit_log = (marks / "line_000001.log").read_text() if (marks / "line_000001.log").exists() else ""
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:] + unit_log[-2000:]
    assert (marks / "line_000001.done").exists()
    with open(tmp_path / "results" / "evaluation" / "suite" / "m" / "line" / "ridge_1.pkl", "rb") as fh:
        rows = pickle.load(fh)
    assert rows["prediction_success"] == [True], rows.get("error")
    assert rows["fit_time"][0] is not None and rows["fit_time"][0] > 0.0


def test_the_timing_ladder_does_not_mark_a_unit_done_that_srbf_itself_failed(tmp_path: Path) -> None:
    """The unit's file is complete, and its one problem failed for the config's fault (candidates and no rule to pick
    one: ``error_class: infra``): ``srbf run`` exits non-zero, so the unit gets no ``.done`` marker."""
    worker = tmp_path / "worker.py"
    worker.write_text("def fit(x, y, **kwargs):\n    return {'candidates': ['x1']}\n")
    config = _config(tmp_path)
    config.write_text(config.read_text().replace("worker: example", f"worker: {worker}"))
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_timing_ladder.py"), "-c", str(config),
                           "--full-suite", "--model-name", "m", "--root", str(tmp_path), "--rungs", "1"],
                          capture_output=True, text=True, timeout=600)
    marks = tmp_path / "suite" / "m" / "marks"
    assert proc.returncode == 1 and "0 units run, 0 already done, 1 failed" in proc.stdout, proc.stdout + proc.stderr
    assert not (marks / "line_000001.done").exists() and (marks / "line_000001.failed").exists()
    assert "srbf itself failed (error_class infra)" in (marks / "line_000001.log").read_text()


def test_a_finished_unit_is_compared_again_after_a_change_of_code_or_settings(tmp_path: Path) -> None:
    """A marker lets the ladder pass over a unit only while the code and the unit's settings are those it was written
    under. A marker of other code sends the unit through ``srbf run``, which finds the file to be this run's and fits
    nothing. With another setting the file is not this run's: the unit fails, the log says what to type, and the file and
    the marker with its seconds stay, until the caller says that the results belong together."""
    config = _config(tmp_path)
    marks = tmp_path / "suite" / "m" / "marks"
    marker, result = marks / "line_000001.done", tmp_path / "results" / "evaluation" / "suite" / "m" / "line" / "ridge_1.pkl"

    def ladder(*extra: str, spelled: str = str(config), cwd: Path = ROOT) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(ROOT / "scripts" / "run_timing_ladder.py"), "-c", spelled,
                               "--full-suite", "--model-name", "m", "--root", str(tmp_path), "--rungs", "1", *extra],
                              capture_output=True, text=True, timeout=600, cwd=cwd)

    first = ladder()
    assert first.returncode == 0, first.stdout + first.stderr
    written, seconds, stamp = marker.read_text().split()
    before = result.read_bytes()
    kept = marker.read_text()
    assert "0 units run, 1 already done, 0 failed" in ladder().stdout
    assert "0 units run, 1 already done, 0 failed" in ladder(spelled=config.name, cwd=tmp_path).stdout
    config.write_text("# one more rung\n" + config.read_text().replace("[1, 2]", "[1, 2, 4]").replace(
        "ridge_2.pkl']", "ridge_2.pkl', '{{ROOT}}/r/line/ridge_4.pkl']"))
    assert "0 units run, 1 already done, 0 failed" in ladder().stdout
    assert marker.read_text() == kept and result.read_bytes() == before

    marker.write_text(f"{written} {seconds} {'0' * 16}\n")
    assert "1 units run, 0 already done, 0 failed" in ladder().stdout
    assert marker.read_text().split()[2] == stamp and float(marker.read_text().split()[1]) > float(seconds)
    assert result.read_bytes() == before

    config.write_text(config.read_text().replace("upstream_default", "harness_tuned"))
    changed = ladder()
    assert changed.returncode == 1 and "0 units run, 0 already done, 1 failed" in changed.stdout, changed.stdout
    log = (marks / "line_000001.log").read_text()
    assert "config_provenance: 'upstream_default' -> 'harness_tuned'" in log
    assert "pass --allow-differing run.sha256\n" in log
    assert marker.read_text().split()[2] == stamp and (marks / "line_000001.failed").exists()
    assert result.read_bytes() == before
    allowed = ladder("--allow-differing", "run.sha256")
    assert "1 units run, 0 already done, 0 failed" in allowed.stdout, allowed.stdout + (marks / "line_000001.log").read_text()
    assert result.read_bytes() == before and not (marks / "line_000001.failed").exists()


def test_the_calibrated_ladder_starts_srbf_as_its_interpreters_module(tmp_path: Path, monkeypatch) -> None:
    """run_calibrated_ladder.py reads its ladder from an older Flash-ANSR config shape; its command line is checked."""
    rcl = _module("run_calibrated_ladder")
    config = tmp_path / "calibrated.yaml"
    config.write_text(f"""experiments:
  line:
    data_source:
      catalog: {_catalog(tmp_path / "line.npz")}
    model_adapter:
      type: flash_ansr_worker
      model_path: m
      generation_overrides: {{kwargs: {{choices: !sweep {{name: ladder, values: [1, 2]}}}}}}
    runner: {{output: out.pkl}}
""", encoding="utf-8")
    seen = []

    def fake_call(cmd, env=None, **kwargs):
        seen.append(cmd)
        return 0

    monkeypatch.setattr(rcl.subprocess, "call", fake_call)
    monkeypatch.setattr(sys, "argv", ["run_calibrated_ladder.py", "-c", str(config), "--root", str(tmp_path), "--rungs", "1"])
    assert rcl.main() == 0
    assert seen and seen[0][:4] == [sys.executable, "-m", "srbf", "run"]
    assert rcl.main() == 0 and len(seen) == 1                 # done under the same code and config: passed over
    config.write_text(config.read_text() + "# edited\n")
    assert rcl.main() == 0 and len(seen) == 1                 # and so it is when only a comment changed
    config.write_text(config.read_text().replace("model_path: m", "model_path: other"))
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--allow-differing", "run.sha256"])
    monkeypatch.setattr(rcl.subprocess, "call", lambda cmd, **kwargs: seen.append(cmd) or 1)
    assert rcl.main() == 1                                    # other settings: asked again, and a failed unit is said
    assert seen[-1][-2:] == ["--allow-differing", "run.sha256"]


@pytest.mark.parametrize("script", ["run_timing_ladder", "run_calibrated_ladder"])
def test_no_ladder_runner_lets_results_differ_by_itself(script: str) -> None:
    """``--allow-differing`` reaches ``srbf run`` only from the script's own command line, and its default is empty."""
    code = (ROOT / "scripts" / f"{script}.py").read_text().split('"""', 2)[2]
    assert "--no-resume" not in code and "--allow-infra" not in code and "--allow-other" not in code
    assert code.count('"--allow-differing"') == 2
    assert 'add_argument("--allow-differing", action="append", default=[]' in code
    assert 'for key in a.allow_differing for part in ("--allow-differing", key)' in code


@pytest.mark.parametrize("script", ["run_timing_ladder", "run_calibrated_ladder"])
def test_no_ladder_runner_names_srbf_as_a_program(script: str) -> None:
    text = (ROOT / "scripts" / f"{script}.py").read_text()
    assert '["srbf", "run"' not in text and "['srbf', 'run'" not in text
