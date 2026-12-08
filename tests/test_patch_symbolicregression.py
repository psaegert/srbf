"""scripts/patch_symbolicregression.py: the step that gives E2E's sampling decoder a bool end-of-sequence mask."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "patch_symbolicregression.py"
UINT8_LINE = "            generated[-1].masked_fill_(unfinished_sents.byte(), self.eos_index)\n"
BOOL_LINE = "            generated[-1].masked_fill_(unfinished_sents.bool(), self.eos_index)\n"


def _load():
    spec = importlib.util.spec_from_file_location("patch_symbolicregression", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _repo(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "symbolicregression" / "model" / "transformer.py"
    path.parent.mkdir(parents=True)
    path.write_text("def generate(self):\n" + body + "            return generated\n")
    return tmp_path


def test_uint8_mask_becomes_bool_once(tmp_path):
    patch = _load()
    repo = _repo(tmp_path, UINT8_LINE)
    assert patch._bool_eos_mask(repo) is True
    text = (repo / "symbolicregression/model/transformer.py").read_text()
    assert BOOL_LINE in text and ".byte()" not in text
    assert patch._bool_eos_mask(repo) is False  # a patched checkout is left as it is


def test_changed_layout_is_refused(tmp_path):
    patch = _load()
    repo = _repo(tmp_path, "            generated[-1].fill_(self.eos_index)\n")
    with pytest.raises(patch.PatchError):
        patch._bool_eos_mask(repo)


def test_step_is_in_the_patch_list():
    assert "_bool_eos_mask)" in SCRIPT.read_text()


def test_sympytorch_is_installed_at_a_commit():
    patch = _load()
    assert re.fullmatch(r"[0-9a-f]{40}", patch.SYMPYTORCH_COMMIT)
    assert "sympytorch.git@{SYMPYTORCH_COMMIT}" in SCRIPT.read_text()
