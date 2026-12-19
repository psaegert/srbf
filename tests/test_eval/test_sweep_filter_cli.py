"""``srbf run``, ``srbf status`` and ``srbf check`` refuse a ``--sweep-filter`` that matches no rung, and name the rungs
the config has; a ladder rung is named by its budget even when a per-rung log path is listed first (the 5e929e4fa
Flash-ANSR release configs). No filter, or an empty one, still means every rung."""
import sys
from types import SimpleNamespace

import pytest

from srbf import config as run_config
from srbf.__main__ import main

CONFIG = """\
run:
  data_source: {{catalog: toy, sampling: {{n_support: 48}}}}
  model_adapter:
    type: subprocess
    worker: example
    python: {python}
    simplipy_engine: acj-4-llm_0.15
    config_provenance: harness_tuned
    timeout: 120
    worker_log: !sweep {{name: ladder, values: [{out}/w1.log, {out}/w8.log]}}
    draws: !sweep {{name: ladder, values: [1, 8]}}
  runner:
    output: !sweep {{name: ladder, values: [{out}/choices_000001.pkl, {out}/choices_000008.pkl]}}
    save_every: 10
"""


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(run_config, "build_catalog_source", lambda *a, **k: SimpleNamespace(size_hint=lambda: 2))
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG.format(python=sys.executable, out=tmp_path / "out"))
    return str(path)


def _srbf(capsys, *argv):
    """(exit code or message, stdout + stderr) of one in-process srbf command."""
    try:
        main(list(argv))
        code = 0
    except SystemExit as exc:
        code = exc.code
    out = capsys.readouterr()
    return code, out.out + out.err + (code if isinstance(code, str) else "")


@pytest.mark.parametrize("command", ["run", "status", "check"])
def test_a_filter_that_matches_no_rung_is_refused(config, capsys, command):
    code, text = _srbf(capsys, command, "-c", config, "--sweep-filter", "ladder=64")
    assert code not in (0, None), text
    assert "--sweep-filter ladder=64 matches no rung; the rungs are ladder=1, 8" in text


@pytest.mark.parametrize("command", ["run", "status", "check"])
def test_a_filter_without_an_equals_sign_is_refused(config, capsys, command):
    code, text = _srbf(capsys, command, "-c", config, "--sweep-filter", "8")
    assert code not in (0, None) and "'8' is not AXIS=VALUE" in text, text


def test_the_budget_names_the_rung(config, capsys):
    _code, text = _srbf(capsys, "status", "-c", config, "--sweep-filter", "ladder=8")
    assert "ladder=8" in text and "0 of 1 run(s) done" in text, text


@pytest.mark.parametrize("filter_args", [[], ["--sweep-filter", ""]])
def test_no_filter_is_every_rung(config, capsys, filter_args):
    _code, text = _srbf(capsys, "status", "-c", config, *filter_args)
    assert "0 of 2 run(s) done" in text, text
