"""The env lock files and the check that a built environment holds exactly what its lock names."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENVS = ROOT / "scripts" / "envs"


def _check_lock():
    spec = importlib.util.spec_from_file_location("check_lock", ENVS / "check_lock.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LOCKS = sorted([*ENVS.glob("*-requirements.txt"), *ENVS.glob("*/requirements.txt")])
CONDA_LOCKS = sorted(ENVS.glob("*-conda-linux-64.txt"))
BUILDS = sorted(ENVS.glob("build_*_env.sh"))


@pytest.mark.parametrize("lock", LOCKS, ids=[p.name for p in LOCKS])
def test_every_lock_pins_every_package_exactly(lock):
    pins = _check_lock().read_lock(lock)
    assert pins, f"{lock.name} pins nothing"


@pytest.mark.parametrize("lock", LOCKS, ids=[p.name for p in LOCKS])
def test_locks_install_from_pypi_only(lock):
    for line in lock.read_text().splitlines():
        option = line.split("#", 1)[0].strip()
        assert not option.startswith(("--index-url", "--extra-index-url", "-i ", "--find-links", "-f ")), (
            f"{lock.name}: {option!r}: a lock installs from PyPI alone, so anyone can rebuild it")
        assert "git+" not in option and "://" not in option, f"{lock.name}: {option!r} is not a PyPI pin"


@pytest.mark.parametrize("lock", CONDA_LOCKS, ids=[p.name for p in CONDA_LOCKS])
def test_conda_locks_are_explicit_lists_with_hashes(lock):
    lines = [line for line in lock.read_text().splitlines() if line and not line.startswith("#")]
    assert lines[0] == "@EXPLICIT", f"{lock.name}: conda installs a list as it stands only after @EXPLICIT"
    assert len(lines) > 1, f"{lock.name} lists no package"
    for line in lines[1:]:
        assert re.fullmatch(r"https://conda\.anaconda\.org/conda-forge/(linux-64|noarch)/\S+\.(conda|tar\.bz2)#[0-9a-f]{32}",
                            line), f"{lock.name}: {line!r} is not a conda-forge package URL with its md5"


@pytest.mark.parametrize("build", BUILDS, ids=[p.name for p in BUILDS])
def test_every_build_checks_its_environment_against_its_lock(build):
    text = build.read_text()
    assert "check_lock.py" in text, f"{build.name} never compares the environment with its lock"
    if "conda-linux-64.txt" in text:
        assert "--explicit" in text, f"{build.name} never compares the conda packages with its explicit list"


def test_every_clone_is_checked_out_at_a_full_commit():
    """A clone of the default branch installs whatever upstream pushed last; every clone names its commit."""
    for path in [ROOT / "docs" / "models.md", *BUILDS]:
        lines = path.read_text().splitlines()
        for number, line in enumerate(lines):
            if line.lstrip().startswith("git clone") and "psaegert/srbf" not in line:
                after = "\n".join(lines[number + 1:number + 3])
                assert re.search(r"checkout (--quiet )?(\"\$\w+\"|[0-9a-f]{40})", after), (
                    f"{path.name}:{number + 1}: the clone is not checked out at a commit")
                if path.suffix == ".sh":
                    assert re.search(r"^\w*COMMIT=[0-9a-f]{40}(\s|$)", path.read_text(), re.M), path.name


def test_read_lock_refuses_ranges_and_duplicates(tmp_path):
    check = _check_lock()
    ranged = tmp_path / "ranged.txt"
    ranged.write_text("numpy>=2\n")
    with pytest.raises(SystemExit):
        check.read_lock(ranged)
    twice = tmp_path / "twice.txt"
    twice.write_text("numpy==2.5.3\nNumPy==2.5.3\n")
    with pytest.raises(SystemExit):
        check.read_lock(twice)


def test_compare_finds_missing_extra_and_different_versions():
    check = _check_lock()
    pins = {"numpy": "2.5.3", "scipy": "1.18.1"}
    assert check.compare(pins, {"numpy": "2.5.3", "scipy": "1.18.1", "pip": "25.3"}, set()) == []
    problems = check.compare(pins, {"numpy": "2.5.2", "sympy": "1.14.0", "srbf": "0.23.0"}, {"srbf"})
    assert problems == [
        "numpy: locked at 2.5.3, installed 2.5.2",
        "scipy: locked at 1.18.1, not installed",
        "sympy: installed 1.14.0, not in the lock",
    ]
    assert check.compare({}, {}, {"srbf"}) == ["srbf: installed from source, but not installed"]
    # conda's own packages are left to the explicit list; a pinned one is checked whoever installed it
    assert check.compare({"numpy": "2.5.3"}, {"numpy": "2.5.2", "libcxx": "16"}, set(), {"numpy", "libcxx"}) == [
        "numpy: locked at 2.5.3, installed 2.5.2"]


def test_the_running_environment_differs_from_an_empty_lock(tmp_path, capsys):
    """The check can fail: the interpreter running the tests has packages an empty lock does not name."""
    empty = tmp_path / "empty-requirements.txt"
    empty.write_text("# nothing\n")
    assert _check_lock().main([str(empty)]) == 1
    assert "not in the lock" in capsys.readouterr().err


def _freeze_lock():
    spec = importlib.util.spec_from_file_location("freeze_lock", ENVS / "freeze_lock.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_frozen_environment_matches_its_own_lock(tmp_path):
    """freeze_lock.py writes what check_lock.py accepts: the running interpreter, frozen, checks clean."""
    freeze, check = _freeze_lock(), _check_lock()
    _, problems = freeze.freeze(set())
    sources = {problem.split(":")[0] for problem in problems}  # editable or checkout installs, srbf among them
    lines, problems = freeze.freeze(sources)
    assert problems == [] and lines
    lock = tmp_path / "frozen-requirements.txt"
    lock.write_text("\n".join(lines) + "\n")
    assert check.compare(check.read_lock(lock), check.installed(), sources) == []


def test_freeze_refuses_a_source_install_it_was_not_told_about(monkeypatch):
    freeze = _freeze_lock()

    class Dist:
        metadata = {"Name": "symbolicregression"}
        version = "0.1"

        @staticmethod
        def read_text(name):
            return '{"url": "file:///clones/e2e", "dir_info": {"editable": true}}' if name == "direct_url.json" else None

    monkeypatch.setattr(freeze.metadata, "distributions", lambda: [Dist()])
    assert freeze.freeze(set()) == ([], ["symbolicregression: installed from editable; name it with --source or install it "
                                         "from PyPI"])
    assert freeze.freeze({"symbolicregression"}) == ([], [])


def test_freeze_pins_setuptools_and_leaves_out_pip(monkeypatch):
    """torch requires setuptools, which a Python 3.13 venv lacks: a lock without it fails the build's pip check."""
    freeze = _freeze_lock()

    def dist(name, version):
        return type("Dist", (), {"metadata": {"Name": name}, "version": version, "read_text": staticmethod(lambda _: None)})

    monkeypatch.setattr(freeze.metadata, "distributions",
                        lambda: [dist("pip", "25.3"), dist("setuptools", "84.2.1"), dist("torch", "2.14.1")])
    assert freeze.freeze(set()) == (["setuptools==84.2.1", "torch==2.14.1"], [])


def test_conda_packages_are_read_from_condas_records(tmp_path):
    meta = tmp_path / "conda-meta"
    meta.mkdir()
    (meta / "hpack-4.0.0-pyh9f0ad1d_0.json").write_text(
        '{"files": ["lib/python3.8/site-packages/hpack/__init__.py", '
        '"lib/python3.8/site-packages/hpack-4.0.0-py3.6.egg-info/PKG-INFO"]}')
    (meta / "brotli-python-1.1.0-py38_1.json").write_text(
        '{"files": ["lib/python3.8/site-packages/Brotli-1.1.0.dist-info/METADATA"]}')
    (meta / "libgcc-15.1.0-h767d61c_2.json").write_text('{"files": ["lib/libgcc_s.so.1"]}')
    assert _check_lock().conda_packages(tmp_path) == {"hpack", "brotli"}
