"""The versions a result file records are the versions of the code that ran: a source checkout's declared version,
never a literal that outlived the release it named (srbf said 0.11.1 at 0.21.0, run from source)."""
import types
from pathlib import Path

from srbf import _version
from srbf.provenance import env_provenance, repo_root


def _checkout(root: Path, name: str, version: str) -> Path:
    (root / "src" / name.replace("-", "_")).mkdir(parents=True)
    (root / "pyproject.toml").write_text(f'[project]\nname = "{name}"\nversion = "{version}"\n', encoding="utf-8")
    module = root / "src" / name.replace("-", "_") / "__init__.py"
    module.write_text("", encoding="utf-8")
    return module


def test_a_checkout_declares_the_version_whatever_the_package_says(tmp_path):
    module = _checkout(tmp_path / "sd", "symbolic-data", "0.18.0")
    assert _version.checkout_version(module, "symbolic_data") == "0.18.0"
    assert _version.package_version(module, "symbolic_data") == "0.18.0"
    other = _checkout(tmp_path / "other", "not-it", "9.9.9")
    assert _version.checkout_version(other, "symbolic_data") is None        # another project's pyproject is no answer


def test_without_a_checkout_or_metadata_the_version_is_unknown(tmp_path):
    loose = tmp_path / "loose" / "pkg" / "__init__.py"
    loose.parent.mkdir(parents=True)
    loose.write_text("", encoding="utf-8")
    assert _version.package_version(loose, "no-such-package-srbf-test") == _version.UNKNOWN


def test_srbf_reports_its_checkouts_version():
    import srbf
    root = Path(srbf.__file__).resolve().parents[2]
    if (root / "pyproject.toml").is_file():
        assert srbf.__version__ == _version.checkout_version(srbf.__file__, "srbf")
    assert srbf.__version__ != "0.11.1"


def test_the_provenance_records_a_source_packages_declared_version(tmp_path, monkeypatch):
    module = _checkout(tmp_path / "sd", "symbolic-data", "0.18.0")
    fake = types.ModuleType("symbolic_data")
    fake.__file__ = str(module)
    fake.__version__ = "0.0.0+unknown"                  # the package's own fallback when it has no metadata
    monkeypatch.setitem(__import__("sys").modules, "symbolic_data", fake)
    assert env_provenance()["symbolic_data"] == "0.18.0"


def test_an_installed_package_inside_a_checkout_is_not_that_checkouts_code(tmp_path):
    (tmp_path / ".git").mkdir()
    module = tmp_path / ".venv" / "lib" / "python3.13" / "site-packages" / "simplipy" / "__init__.py"
    module.parent.mkdir(parents=True)
    module.write_text("", encoding="utf-8")
    assert repo_root(module) is None
    assert repo_root(tmp_path / "src") == tmp_path
