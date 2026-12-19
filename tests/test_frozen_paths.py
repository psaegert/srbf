"""The frozen set of a protocol (srbf.frozen_paths): under a frozen dev id no method's answer path, no judge and no
frozen repository file moves; a method or a file added later is new, not moved."""
from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

import srbf
from srbf.answer_path import check_frozen, freeze, frozen_set_missing
from srbf.frozen_paths import FROZEN, UNREPEATABLE
from srbf.releases import PROTOCOL_DEV, PROTOCOLS

SOURCE = Path(srbf.__file__).resolve().parent
REPO = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("freeze_paths", REPO / "scripts" / "freeze_paths.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["freeze_paths"] = module
    spec.loader.exec_module(module)
    return module


TOY_CONFIG = """\
run:
  model_adapter:
    type: pysr
    simplipy_engine: acj-4-llm_0.15
    niterations: !sweep
      name: ladder
      values: [1, 2]
  runner:
    output: !sweep
      name: ladder
      values: [a.pkl, b.pkl]
"""


def test_this_protocol_is_as_frozen() -> None:
    missing = frozen_set_missing(srbf.__version__, PROTOCOL_DEV, PROTOCOLS, FROZEN)
    if missing:
        pytest.fail(missing)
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
    (repo / "configs" / "evaluation").mkdir(parents=True)
    (repo / "configs" / "evaluation" / "toy.yaml").write_text(TOY_CONFIG)
    return root, repo


def test_a_release_or_a_published_protocol_needs_its_frozen_set() -> None:
    frozen = {"2026-12.dev_2": {"methods": {}}}
    assert frozen_set_missing("0.23.0", "2026-12.dev_3", {}, frozen)            # the tag it guards: fails
    assert frozen_set_missing("1.0.0", "2026-12.dev_3", {}, frozen)
    assert frozen_set_missing("0.23.0.post1", "2026-12.dev_3", {}, frozen)      # a post release
    assert frozen_set_missing("0.23.1rc1", "2026-12.dev_3", {}, frozen)         # a release candidate
    assert frozen_set_missing("0.23.1.dev0", "2026-12.dev_3", {"2026-12.1": "2026-12.dev_3"}, frozen)
    assert frozen_set_missing("0.23.0", "2026-12.dev_2", {}, frozen) is None    # frozen
    assert frozen_set_missing("0.23.1.dev0", "2026-12.dev_3", {}, frozen) is None   # between releases
    assert frozen_set_missing("0.22.0", "2026-12.dev_1", {}, frozen) is None    # before the gate


def test_an_added_rung_is_new_and_a_changed_one_moves(tree: tuple[Path, Path]) -> None:
    root, repo = tree
    frozen = freeze(root, repo)
    config = repo / "configs" / "evaluation" / "toy.yaml"
    key = "configs/configs/evaluation/toy.yaml"
    config.write_text(TOY_CONFIG.replace("[1, 2]", "[1, 2, 4]").replace("[a.pkl, b.pkl]", "[a.pkl, b.pkl, c.pkl]"))
    result = check_frozen(frozen, root, repo)
    assert result.ok and result.new == [f"{key}: 1 rungs added"]
    config.write_text(TOY_CONFIG.replace("[1, 2]", "[1, 3]"))                     # a rung changed
    assert check_frozen(frozen, root, repo).moved == [f"{key}: 1 of 2 rungs changed or dropped"]
    config.write_text(TOY_CONFIG.replace("[1, 2]", "[1]").replace("[a.pkl, b.pkl]", "[a.pkl]"))   # dropped
    assert check_frozen(frozen, root, repo).moved == [f"{key}: 1 of 2 rungs changed or dropped"]
    config.write_text(TOY_CONFIG.replace("type: pysr", "type: pysr\n    padding: false"))   # a key outside the sweep
    assert check_frozen(frozen, root, repo).moved == [f"{key}: 2 of 2 rungs changed or dropped"]


def test_a_moved_draw_pin_fails(tree: tuple[Path, Path]) -> None:
    root, repo = tree
    frozen = freeze(root, repo)
    assert "2026-12/manifest" in frozen["draws"] and "2026-12-data/manifest" in frozen["draws"]
    releases = root / "releases.py"
    pin = frozen["draws"]["2026-12-data/manifest"]
    text = releases.read_text()
    assert text.count(pin) == 1
    releases.write_text(text.replace(pin, "0" * 64))
    assert check_frozen(frozen, root, repo).moved == ["draws/2026-12-data/manifest"]


def test_freeze_refuses_without_the_locks_or_with_an_unknown_method(tree: tuple[Path, Path]) -> None:
    root, repo = tree
    script = _script()
    assert sorted(script.preflight(repo, root)) == sorted(f"missing lock: {lock}" for lock in script.REQUIRED_LOCKS)
    for lock in script.REQUIRED_LOCKS:
        (repo / lock).write_text("numpy==2.5.5\n")
    assert script.preflight(repo, root) == []
    (repo / "configs" / "evaluation" / "mine.yaml").write_text(
        "run:\n  model_adapter:\n    type: mypackage.adapters:build\n")
    (repo / "configs" / "evaluation" / "path.yaml").write_text(
        "run:\n  model_adapter:\n    type: subprocess\n    worker: ./my_worker.py\n")
    assert script.preflight(repo, root) == [
        "no fingerprint for the method of configs/evaluation/mine.yaml: mypackage.adapters:build",
        "no fingerprint for the method of configs/evaluation/path.yaml: subprocess/./my_worker.py"]


def test_the_locks_the_frozen_set_requires_are_in_the_repository() -> None:
    """freeze_paths.py writes nothing while a required lock is missing; each one is in the repository, and a build
    script installs it."""
    script = _script()
    builds = "\n".join(path.read_text() for path in (REPO / "scripts" / "envs").glob("build_*_env.sh"))
    for lock in script.REQUIRED_LOCKS:
        assert (REPO / lock).is_file(), f"missing lock: {lock}"
        assert Path(lock).name in builds, f"no build script installs {lock}"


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


def test_a_moved_replay_fails(tree: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    from srbf import subprocess_adapter
    from srbf.request_replay import replay, worker_blocks

    root, repo = tree
    frozen = freeze(root, repo)
    blocks = worker_blocks(repo, root)
    frozen["replay"] = {"subprocess:example": replay(blocks["subprocess:example"])[0]}
    result = check_frozen(frozen, root, repo)
    assert result.ok and "replay/pysr" in result.new
    real = subprocess_adapter.normalize_expression
    monkeypatch.setattr(subprocess_adapter, "normalize_expression", lambda prefix: list(real(prefix))[::-1])
    result = check_frozen(frozen, root, repo)
    assert result.moved == ["replay/subprocess:example"]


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
    # a config's rungs: added rungs join with --add; a changed rung needs --update
    old = {"configs": {"c.yaml": "a,b"}}
    assert merge(old, {"configs": {"c.yaml": "a,b,c"}}, add=True) == ({"configs": {"c.yaml": "a,b,c"}}, [])
    assert merge(old, {"configs": {"c.yaml": "a,b,c"}}, update=["methods/x"])[0].get("configs") == {"c.yaml": "a,b"}
    assert merge(old, {"configs": {"c.yaml": "a,c"}}, add=True)[1] == ["moved, not named with --update: configs/c.yaml"]


def test_render_round_trips(tmp_path: Path) -> None:
    script = _script()
    text = script.render({"2026-12.dev_9": {"methods": {"pysr": "0123456789abcdef"}}})
    namespace: dict = {}
    exec(compile(text, "frozen_paths.py", "exec"), namespace)
    assert namespace["FROZEN"] == {"2026-12.dev_9": {"methods": {"pysr": "0123456789abcdef"}}}
    assert namespace["UNREPEATABLE"] == {}                            # no answers frozen, nothing to name
    assert text.startswith('"""What each protocol froze')
    assert script.render(FROZEN) == (REPO / "src" / "srbf" / "frozen_paths.py").read_text()   # the file is as written


def test_the_frozen_set_names_its_unrepeatable_methods() -> None:
    # Only the fingerprint and the request replay hold a method frozen as unrepeatable: the set names them per dev id,
    # and the freeze script prints them when it writes the set, so the owner sees which methods parts 1-2 alone cover.
    script = _script()
    frozen = {"methods": {"pysr": "a"}, "answers": {"pysr": "0123456789abcdef", "subprocess:dso": "unrepeatable",
                                                    "e2e": "unrepeatable"}}
    namespace: dict = {}
    exec(compile(script.render({"2026-12.dev_9": frozen, "2026-12.dev_8": {"methods": {}}}), "frozen_paths.py",
                 "exec"), namespace)
    assert namespace["UNREPEATABLE"] == {"2026-12.dev_9": ["e2e", "subprocess:dso"]}
    assert script.answers_summary("2026-12.dev_9", frozen) == (
        "2026-12.dev_9: answers of 1 of 3 methods frozen; unrepeatable, held by their fingerprint and request replay "
        "only: e2e, subprocess:dso")
    assert script.answers_summary("2026-12.dev_9", {**frozen, "answers": {"pysr": "0123456789abcdef"}}).endswith(
        "only: none")
    assert "no answers frozen" in script.answers_summary("2026-12.dev_8", {"methods": {}})
    # the module as checked in: its names are those of its answers groups
    assert UNREPEATABLE == {dev: sorted(k for k, v in entry["answers"].items() if v == "unrepeatable")
                            for dev, entry in FROZEN.items() if "answers" in entry}
