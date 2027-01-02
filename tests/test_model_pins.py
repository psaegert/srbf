"""Pinned checkpoints (srbf.model_pins): an adapter checks every file of the checkpoint it loads against the pin before
the model loads and refuses one that differs; the frozen set holds the pins, so moving one fails the gate; freezing
refuses a shipped config whose model has no pin."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

import srbf
from srbf import config as run_config
from srbf.answer_path import check_frozen, freeze, unpinned_configs
from srbf.model_pins import (DEFAULT_PINS, ModelPin, ModelPinError, check_model, load_pins, pin_digests,
                             resolve_pin, unpinned_blocks)

SOURCE = Path(srbf.__file__).resolve().parent
REPO = Path(__file__).resolve().parents[1]
FILES = {"model.safetensors": b"weights", "model.yaml": b"model: config\n", "tokenizer.yaml": b"vocab: []\n"}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture()
def checkpoint(tmp_path: Path) -> tuple[Path, ModelPin]:
    """A checkpoint directory and the inline pin of its files."""
    directory = tmp_path / "flash-ansr-toy"
    directory.mkdir()
    for name, data in FILES.items():
        (directory / name).write_bytes(data)
    return directory, ModelPin.from_mapping("toy", {"files": {name: _sha(data) for name, data in FILES.items()}})


def test_the_pinned_checkpoint_passes_and_a_changed_or_missing_file_is_refused(checkpoint) -> None:
    directory, pin = checkpoint
    assert check_model(pin, directory) == {name: _sha(data) for name, data in FILES.items()}
    (directory / "model.safetensors").write_bytes(b"re-uploaded weights")
    with pytest.raises(ModelPinError, match=r"model\.safetensors: SHA-256 [0-9a-f]{64}, pinned " + pin.files["model.safetensors"]):
        check_model(pin, directory)
    (directory / "model.safetensors").write_bytes(FILES["model.safetensors"])
    (directory / "tokenizer.yaml").unlink()
    with pytest.raises(ModelPinError, match=r"tokenizer\.yaml: missing"):
        check_model(pin, directory)
    with pytest.raises(ModelPinError, match="is not the pinned one"):
        check_model(pin, directory.parent / "not-downloaded")              # no checkpoint where the config looks


def test_the_files_a_method_reads_are_matched_by_name(tmp_path: Path) -> None:
    # NeSymReS reads three files given one by one, E2E one: each must be a file the pin names, and every pinned file
    # must be among them.
    data = {"100M.ckpt": b"w", "config.yaml": b"c", "eq_setting.json": b"{}"}
    for name, content in data.items():
        (tmp_path / name).write_bytes(content)
    pin = ModelPin.from_mapping("nesymres-toy", {"files": {name: _sha(content) for name, content in data.items()}})
    assert set(check_model(pin, [tmp_path / name for name in data])) == set(data)
    with pytest.raises(ModelPinError, match="eq_setting.json: pinned, and the method reads no such file"):
        check_model(pin, [tmp_path / "100M.ckpt", tmp_path / "config.yaml"])
    (tmp_path / "renamed.ckpt").write_bytes(b"w")
    with pytest.raises(ModelPinError, match="renamed.ckpt: the method reads it, and the pin names no file"):
        check_model(pin, [tmp_path / "renamed.ckpt", tmp_path / "config.yaml", tmp_path / "eq_setting.json"])


def test_a_pin_is_a_name_of_the_table_or_an_inline_mapping(tmp_path: Path) -> None:
    assert resolve_pin(None) is None
    assert resolve_pin(None, default="e2e/model1").files == {
        "model1.pt": "169569a0648ae1a4f1ac2bbb376fa5ebb70ebce4bfcf23d6666323596990ff91"}
    assert resolve_pin({"files": {"w.pt": "ab" * 32}}).files == {"w.pt": "ab" * 32}
    with pytest.raises(ValueError, match="is not a pinned checkpoint"):
        resolve_pin("psaegert/flash-ansr-v99")
    with pytest.raises(ValueError, match="is not a SHA-256"):
        resolve_pin({"files": {"w.pt": "AB" * 32}})
    with pytest.raises(ValueError, match="is not a file name"):
        resolve_pin({"files": {"sub/w.pt": "ab" * 32}})


def test_the_table_pins_every_checkpoint_at_a_commit() -> None:
    pins = load_pins()
    assert {"psaegert/flash-ansr-v25.0-T8-3M", "psaegert/flash-ansr-v25.0-T8-20M", "psaegert/flash-ansr-v25.0-T8-120M",
            "psaegert/flash-ansr-v23.0-120M", "psaegert/flash-ansr-v7.0", "e2e/model1", "nesymres/100M"} <= set(pins)
    for name, pin in pins.items():
        assert pin.source and pin.files, name
        if pin.source.startswith("https://huggingface.co/"):
            assert pin.source == f"https://huggingface.co/{name}" and re.fullmatch(r"[0-9a-f]{40}", pin.revision or "")
    assert all(default in pins for default in DEFAULT_PINS.values() if default is not None)


def test_the_worker_adapter_refuses_a_wrong_checkpoint_before_any_worker_starts(monkeypatch, checkpoint) -> None:
    directory, pin = checkpoint
    monkeypatch.setattr(run_config, "resolve_simplipy_engine", lambda cfg, adapter_name: object())
    block = {"type": "subprocess", "worker": "example", "options": {"model_path": str(directory)},
             "model": {"name": "toy", "files": dict(pin.files)}}
    adapter = run_config.build_model_adapter(block)
    spawned = []
    monkeypatch.setattr(adapter, "_spawn", lambda reason: spawned.append(reason))
    adapter.prepare()
    assert spawned == ["start"] and adapter.checkpoint == {"name": "toy", "source": None, "revision": None,
                                                           "files": dict(pin.files)}
    (directory / "model.yaml").write_bytes(b"model: another config\n")
    adapter = run_config.build_model_adapter(block)
    monkeypatch.setattr(adapter, "_spawn", lambda reason: spawned.append(reason))
    with pytest.raises(ModelPinError, match="model.yaml"):
        adapter.prepare()
    assert spawned == ["start"] and adapter.checkpoint is None
    with pytest.raises(ValueError, match="gives no options.model_path"):
        run_config.build_model_adapter({**block, "options": {}})


def test_nesymres_is_checked_before_it_is_imported_or_loaded(tmp_path: Path) -> None:
    # Loading NeSymReS's checkpoint unpickles it: a file that is not the pinned one (the default, its published 100M)
    # is refused before nesymres is even imported.
    for name in ("100M.ckpt", "config.yaml", "eq_setting.json"):
        (tmp_path / name).write_bytes(b"not the published file")
    block = {"type": "nesymres", "eq_setting_path": str(tmp_path / "eq_setting.json"),
             "config_path": str(tmp_path / "config.yaml"), "weights_path": str(tmp_path / "100M.ckpt"),
             "simplipy_engine": "acj-4-llm_0.15"}
    with pytest.raises(ModelPinError, match="checkpoint 'nesymres/100M' is not the pinned one"):
        run_config.build_model_adapter(block)


def test_freezing_refuses_a_shipped_config_whose_model_has_no_pin() -> None:
    assert unpinned_blocks([{"type": "pysr"}, {"type": "e2e", "model_path": "m.pt"},
                            {"type": "flash_ansr_worker", "model": "psaegert/flash-ansr-v25.0-T8-3M"}]) == []
    assert unpinned_blocks([{"type": "flash_ansr_worker"}, {"type": "flash_ansr_worker", "model": "my/model"},
                            {"type": "subprocess", "worker": "w.py", "options": {"model_path": "m"}},
                            {"type": "e2e", "model": {"files": {"model1.pt": "ab" * 32}}}]) == [
        "flash_ansr_worker: names no model pin", "flash_ansr_worker: model 'my/model' is not in srbf/models.json",
        "subprocess: names no model pin", "e2e: an inline pin; a shipped config names a pin of srbf/models.json"]


def test_every_shipped_config_loads_a_pinned_checkpoint() -> None:
    if not (REPO / "configs").is_dir():
        pytest.skip("needs the checkout's configs")
    assert unpinned_configs(REPO) == []


def _freeze_script():
    spec = importlib.util.spec_from_file_location("freeze_paths", REPO / "scripts" / "freeze_paths.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_frozen_set_holds_the_pins_and_a_moved_pin_fails(tmp_path: Path) -> None:
    root = tmp_path / "srbf"
    shutil.copytree(SOURCE, root, ignore=shutil.ignore_patterns("__pycache__"))
    frozen = freeze(root)
    assert frozen["models"] == pin_digests(root / "models.json")
    key = "models/psaegert/flash-ansr-v25.0-T8-120M/model.safetensors"
    assert frozen["models"][key.removeprefix("models/")] == (
        "f30a3e0de593cf9d71caaee4912bc11a27df326fa464cf27099cbad067153da4")
    table = json.loads((root / "models.json").read_text())
    table["psaegert/flash-ansr-v25.0-T8-120M"]["files"]["model.safetensors"] = "0" * 64      # the pin moves
    table["psaegert/flash-ansr-v26.0"] = {"source": "https://huggingface.co/psaegert/flash-ansr-v26.0",
                                          "revision": "1" * 40, "files": {"model.safetensors": "2" * 64}}
    (root / "models.json").write_text(json.dumps(table))
    result = check_frozen(frozen, root)
    assert not result.ok and result.moved == [key]
    assert result.new == ["models/psaegert/flash-ansr-v26.0/model.safetensors"]   # a checkpoint added is new
    del table["psaegert/flash-ansr-v25.0-T8-120M"]
    (root / "models.json").write_text(json.dumps(table))
    assert f"{key}" in check_frozen(frozen, root).removed


def test_the_freeze_script_names_an_unpinned_config(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "configs" / "evaluation").mkdir(parents=True)
    (repo / "configs" / "evaluation" / "t8.yaml").write_text(
        "experiments:\n  one:\n    model_adapter:\n      type: flash_ansr_worker\n      model_path: m\n")
    problems = _freeze_script().preflight(repo, SOURCE)
    assert "no pinned checkpoint: configs/evaluation/t8.yaml: flash_ansr_worker: names no model pin" in problems
