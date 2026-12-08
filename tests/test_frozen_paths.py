"""The frozen set of a protocol (srbf.frozen_paths): under a frozen dev id no method's answer path, no judge and no
frozen repository file moves; a method or a file added later is new, not moved."""
from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

import srbf
from srbf.answer_path import check_frozen, freeze
from srbf.frozen_paths import FROZEN
from srbf.releases import PROTOCOL_DEV

SOURCE = Path(srbf.__file__).resolve().parent
REPO = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("freeze_paths", REPO / "scripts" / "freeze_paths.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["freeze_paths"] = module
    spec.loader.exec_module(module)
    return module


def test_this_protocol_is_as_frozen() -> None:
    if PROTOCOL_DEV not in FROZEN:
        pytest.skip(f"{PROTOCOL_DEV} is not frozen yet (scripts/freeze_paths.py freezes it on its tag day)")
    repo = REPO if (REPO / "scripts" / "envs").is_dir() else None
    result = check_frozen(FROZEN[PROTOCOL_DEV], SOURCE, repo)
    assert result.ok, f"{PROTOCOL_DEV} is frozen, and the code moved:\n{result}"


@pytest.fixture()
def tree(tmp_path: Path) -> tuple[Path, Path]:
    """A checkout: the package and a few frozen repository files."""
    repo = tmp_path / "repo"
    root = repo / "src" / "srbf"
    shutil.copytree(SOURCE, root, ignore=shutil.ignore_patterns("__pycache__"))
    (repo / "scripts" / "envs").mkdir(parents=True)
    (repo / "scripts" / "envs" / "pysr-requirements.txt").write_text("pysr==1.5.9\n")
    (repo / "configs" / "timing").mkdir(parents=True)
    (repo / "configs" / "timing" / "timing_subset.json").write_text("{}\n")
    return root, repo


def test_the_gate_fails_on_a_moved_method(tree: tuple[Path, Path]) -> None:
    root, repo = tree
    frozen = freeze(root, repo)
    assert check_frozen(frozen, root, repo).ok
    path = root / "worker" / "models" / "pysr_worker.py"
    path.write_text(path.read_text().replace("import time\n", "import time  # edited\n", 1))
    result = check_frozen(frozen, root, repo)
    assert not result.ok
    assert result.moved == ["methods/pysr", "methods/subprocess:pysr"]


def test_the_gate_fails_on_a_moved_judge(tree: tuple[Path, Path]) -> None:
    root, repo = tree
    frozen = freeze(root, repo)
    path = root / "table.py"
    path.write_text(path.read_text() + "\n# edited\n")
    result = check_frozen(frozen, root, repo)
    assert "judges/table" in result.moved and "judges/candidates" in result.moved
    assert not any(key.startswith("methods/") for key in result.moved)


def test_the_gate_fails_on_a_moved_or_removed_file(tree: tuple[Path, Path]) -> None:
    root, repo = tree
    frozen = freeze(root, repo)
    (repo / "scripts" / "envs" / "pysr-requirements.txt").write_text("pysr==1.6.0\n")
    (repo / "configs" / "timing" / "timing_subset.json").unlink()
    result = check_frozen(frozen, root, repo)
    assert result.moved == ["files/scripts/envs/pysr-requirements.txt"]
    assert result.removed == ["files/configs/timing/timing_subset.json"]


def test_a_new_method_and_a_new_lock_are_new_not_moved(tree: tuple[Path, Path]) -> None:
    root, repo = tree
    frozen = freeze(root, repo)
    (root / "worker" / "models" / "dummy_worker.py").write_text("def fit(X, y, settings):\n    return {}\n")
    (repo / "scripts" / "envs" / "dummy-requirements.txt").write_text("numpy==2.5.5\n")
    result = check_frozen(frozen, root, repo)
    assert result.ok
    assert result.new == ["methods/subprocess:dummy", "files/scripts/envs/dummy-requirements.txt"]


def test_without_a_checkout_the_files_are_not_checked(tree: tuple[Path, Path]) -> None:
    root, repo = tree
    frozen = freeze(root, repo)
    (repo / "scripts" / "envs" / "pysr-requirements.txt").write_text("pysr==1.6.0\n")
    assert check_frozen(frozen, root).ok


def test_the_freeze_script_changes_only_named_entries() -> None:
    merge = _script().merge
    old = {"methods": {"pysr": "a", "e2e": "b"}, "judges": {"table": "c"}}
    now = {"methods": {"pysr": "A", "e2e": "b", "dummy": "d"}, "judges": {"table": "c"}}
    assert merge({}, now) == (now, [])
    assert merge(old, now)[1]                                          # frozen already
    frozen, refused = merge(old, now, add=True)
    assert refused == ["moved, not named with --update: methods/pysr"]
    frozen, refused = merge(old, now, add=True, update=["methods/pysr"])
    assert not refused and frozen["methods"] == {"pysr": "A", "e2e": "b", "dummy": "d"}
    frozen, refused = merge(old, now, update=["methods/pysr"])
    assert not refused and "dummy" not in frozen["methods"]           # new entries join only with --add
    assert merge(old, now, update=["methods/nope"])[1] == ["moved, not named with --update: methods/pysr",
                                                           "--update methods/nope: no such entry"]


def test_render_round_trips(tmp_path: Path) -> None:
    script = _script()
    text = script.render({"2026-12.dev_9": {"methods": {"pysr": "0123456789abcdef"}}})
    namespace: dict = {}
    exec(compile(text, "frozen_paths.py", "exec"), namespace)
    assert namespace["FROZEN"] == {"2026-12.dev_9": {"methods": {"pysr": "0123456789abcdef"}}}
    assert text.startswith('"""What each protocol froze')
