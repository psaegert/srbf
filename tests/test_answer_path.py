"""The per-method answer-path fingerprint (srbf.answer_path): a method added to srbf leaves every other method's
fingerprint as it was, and a change to code a method runs moves that method's fingerprint (and only the fingerprints of
the methods that run it)."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

import srbf
from srbf.answer_path import LABELS, answer_path, answer_paths, shipped_methods

SOURCE = Path(srbf.__file__).resolve().parent


@pytest.fixture()
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "srbf"
    shutil.copytree(SOURCE, root, ignore=shutil.ignore_patterns("__pycache__"))
    return root


def fingerprints(root: Path) -> dict[str, str]:
    return {key: path.digest for key, path in answer_paths(root).items()}


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert text.count(old) == 1, f"{path.name}: {old!r} occurs {text.count(old)} times"
    path.write_text(text.replace(old, new))


def moved(before: dict[str, str], after: dict[str, str]) -> set[str]:
    return {key for key in before if after.get(key) != before[key]}


def test_every_shipped_method_has_a_path() -> None:
    methods = shipped_methods(SOURCE)
    assert {"pysr", "flash_ansr_worker", "e2e", "nesymres", "oracle", "subprocess:tisr", "subprocess:operon"} <= set(methods)
    digests = fingerprints(SOURCE)
    assert all(len(d) == 16 for d in digests.values())
    assert len(set(digests.values())) == len(digests), "two methods share a fingerprint"


def test_the_fingerprint_is_stable(tree: Path) -> None:
    assert fingerprints(tree) == fingerprints(SOURCE)


def test_a_new_adapter_moves_no_other_method(tree: Path) -> None:
    before = fingerprints(tree)
    with (tree / "model_adapters.py").open("a") as f:
        f.write('\n\nclass DummyAdapter:\n    """A method added later."""\n\n'
                '    def evaluate(self, problem):\n        return {"predicted_expression": "x1"}\n')
    with (tree / "config.py").open("a") as f:
        f.write("\n\ndef _build_dummy_adapter(config):\n    from srbf.model_adapters import DummyAdapter\n"
                "    return DummyAdapter()\n")
    edit(tree / "config.py", '    "oracle": _build_oracle_adapter,\n',
         '    "oracle": _build_oracle_adapter,\n    "dummy": _build_dummy_adapter,\n')
    (tree / "worker" / "models" / "dummy_worker.py").write_text(
        "def fit(X, y, settings):\n    return {'expression': 'x1'}\n")
    after = fingerprints(tree)
    assert moved(before, after) == set()
    assert {"dummy", "subprocess:dummy"} <= set(after) - set(before)
    dummy = answer_path("dummy", root=tree)
    assert ("srbf.model_adapters", "DummyAdapter") in dummy.definitions
    assert ("srbf.model_adapters", "DummyAdapter") not in answer_path("e2e", root=tree).definitions


@pytest.mark.parametrize("path, old, new, expected", [
    # a worker: its method alone
    ("worker/models/pysr_worker.py", "import time\n", "import time  # edited\n", {"pysr", "subprocess:pysr"}),
    ("worker/models/tisr_worker.py", "import time\n", "import time  # edited\n", {"subprocess:tisr"}),
    # an in-process adapter and its builder: that method alone
    ("model_adapters.py", '    """Adapter for the End-to-end symbolic regression (E2E) baseline."""\n',
     '    """Adapter for the End-to-end symbolic regression (E2E) baseline (edited)."""\n', {"e2e"}),
    ("config.py", "def _build_nesymres_adapter(config: Mapping[str, Any]) -> NeSymReSAdapter:\n",
     "def _build_nesymres_adapter(config: Mapping[str, Any]) -> NeSymReSAdapter:\n    'edited'\n", {"nesymres"}),
])
def test_a_method_edit_moves_that_method(tree: Path, path: str, old: str, new: str, expected: set[str]) -> None:
    before = fingerprints(tree)
    edit(tree / path, old, new)
    assert moved(before, fingerprints(tree)) == expected


def test_a_shared_edit_moves_every_method_that_runs_it(tree: Path) -> None:
    before = fingerprints(tree)
    edit(tree / "benchmark.py", '    """Drive a serial evaluation loop over a problem source with a model adapter."""\n',
         '    """Drive a serial evaluation loop over a problem source with a model adapter (edited)."""\n')
    assert moved(before, fingerprints(tree)) == set(before)
    before = fingerprints(tree)
    edit(tree / "worker" / "runner.py", "import socket\n", "import socket  # edited\n")
    workers = {key for key, (t, w) in shipped_methods(tree).items() if w}
    assert moved(before, fingerprints(tree)) == workers and workers


def test_labels_move_nothing(tree: Path) -> None:
    before = fingerprints(tree)
    edit(tree / "releases.py", 'PROTOCOL_DEV = "2026-12.dev_1"', 'PROTOCOL_DEV = "2026-12.dev_9"')
    with (tree / "_version.py").open("a") as f:
        f.write("\n# a version bump\n")
    assert moved(before, fingerprints(tree)) == set()
    assert set(answer_path("pysr", root=tree).labels) == set(LABELS)


def test_a_guarded_import_counts_where_it_is_used(tree: Path) -> None:
    """model_adapters.py imports nesymres inside ``try``: the block is part of NeSymReS's path, not PySR's."""
    assert "nesymres" in answer_path("nesymres", root=tree).libraries
    assert "nesymres" not in answer_path("pysr", root=tree).libraries
    before = fingerprints(tree)
    edit(tree / "model_adapters.py", "    _HAVE_NESYMRES = True\n", "    _HAVE_NESYMRES = True  # edited\n")
    assert "pysr" not in moved(before, fingerprints(tree))
