"""srbf does not depend on flash-ansr, and flash-ansr does not depend on srbf. A Flash-ANSR checkpoint runs in srbf only
as a worker, in an environment of its own (src/srbf/worker/models/flash_ansr_worker.py, scripts/smoke_worker_env.sh).

Three guards hold that, whether or not flash-ansr happens to be installed where the tests run:

(a) srbf works with flash-ansr refused: in a subprocess whose import system refuses every ``flash_ansr`` module, srbf
    imports every module of its own (except the worker models, which run in a worker's own interpreter), runs
    ``srbf --help`` and ``srbf status`` on a shipped Flash-ANSR config, builds a worker adapter, answers a problem with
    the oracle (srbf's own fitter), runs the oracle through ``srbf run`` and reads the result file back;
(b) nothing outside the worker models and the scripts that run in a worker environment imports flash-ansr, and no
    shipped config names a removed adapter type;
(c) pyproject.toml names flash-ansr in no table: no dependency, no extra.

Result files hold no flash-ansr object either: ``test_result_files_load_without_flash_ansr`` reads every result pickle
under the directories ``SRBF_RESULT_TREES`` names (``os.pathsep``-separated) with flash-ansr refused; without the
variable it reads the file guard (a) writes."""
import ast
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Refuses every flash_ansr module, whether or not one is installed: importing one raises ModuleNotFoundError.
REFUSE = r"""
import importlib.abc, sys
class _RefuseFlashANSR(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "flash_ansr" or name.startswith("flash_ansr."):
            raise ModuleNotFoundError(f"No module named {name!r} (refused: srbf must not need flash-ansr)", name=name)
        return None
sys.meta_path.insert(0, _RefuseFlashANSR())
for _name in [m for m in sys.modules if m == "flash_ansr" or m.startswith("flash_ansr.")]:
    del sys.modules[_name]
"""

GUARD_A = REFUSE + r"""
import contextlib, importlib, io, json, pickle, pkgutil
import numpy as np, yaml
from symbolic_data import Problem, ProblemSource
import srbf
from srbf.__main__ import main
from srbf.config import build_model_adapter
from srbf.testing import toy_sample

work, root = sys.argv[1], sys.argv[2]
out = {"needs_flash_ansr": [], "other_errors": {}}
for info in pkgutil.walk_packages(srbf.__path__, "srbf."):
    if info.name.startswith("srbf.worker.models."):
        continue                      # run by a worker's own interpreter, in the method's environment
    try:
        importlib.import_module(info.name)
    except Exception as exc:          # a method's own optional package may be missing; only flash-ansr counts here
        if "flash_ansr" in repr(exc):
            out["needs_flash_ansr"].append(info.name)
        else:
            out["other_errors"][info.name] = repr(exc)[:200]


def cli(*argv):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        try:
            main(list(argv))
            code = 0
        except SystemExit as exc:
            code = exc.code
    return code, buffer.getvalue()


out["help"] = cli("--help")
out["status"] = cli("status", "-c", root + "/configs/evaluation/scaling/flash-ansr-v25.0-T8-3M_srbf.yaml",
                    "--experiment", "fastsrb")

worker = build_model_adapter({"type": "flash_ansr_worker", "python": sys.executable, "model_path": "./m",
                              "simplipy_engine": "acj-4-llm_0.15", "evaluation_config": {
                                  "n_restarts": 1, "refiner_p0_noise": "normal", "ranking": {"mode": "mdl"},
                                  "generation_config": {"method": "softmax_sampling", "kwargs": {"draws": 4}}}})
out["worker_adapter"] = type(worker).__name__
try:
    build_model_adapter({"type": "flash_ansr", "model_path": "./m"})
except ValueError as exc:
    out["retired"] = str(exc)

oracle_block = {"type": "oracle", "simplipy_engine": "acj-4-llm_0.15", "refiner_method": "curve_fit_lm",
                "refiner_p0_noise": "normal", "refiner_p0_noise_kwargs": {"loc": 0.0, "scale": 5},
                "refine_scope": "fittable", "constant_ladder": True, "ranking": {"mode": "mdl"}, "n_restarts": 4,
                "seed": 0}
record = build_model_adapter(oracle_block).evaluate_sample(toy_sample(0)).to_mapping()
out["oracle"] = {"success": bool(record["prediction_success"]), "prefix": record.get("predicted_expression_prefix")}

x = np.linspace(0.5, 4.0, 16).reshape(-1, 1)
problem = Problem(x_support=x, y_support=2.5 * x, y_support_noisy=2.5 * x, x_validation=x[:4], y_validation=2.5 * x[:4],
                  y_validation_noisy=2.5 * x[:4], skeleton=["*", "<constant>", "x1"], expression=["*", "2.5", "x1"],
                  constants=[2.5], variables=["x1"], complexity=3, eq_id="guard-1")
catalog = work + "/guard.npz"
ProblemSource({"problems": [problem.to_dict()]}).to_catalog(name="guard").save(catalog)
result = work + "/out/oracle.pkl"
with open(work + "/run.yaml", "w") as fh:
    yaml.safe_dump({"experiments": {"guard": {"data_source": {"catalog": catalog},
                                              "model_adapter": {**oracle_block, "config_provenance": "author_blessed"},
                                              "runner": {"output": result}}}}, fh)
out["run"] = cli("run", "-c", work + "/run.yaml")[0]
with open(result, "rb") as fh:
    rows = pickle.load(fh)
out["run_result"] = {"success": [bool(s) for s in rows["prediction_success"]], "meta": "__meta__" in rows}
out["flash_ansr_in_sys_modules"] = sorted(m for m in sys.modules if m.split(".")[0] == "flash_ansr")
print(json.dumps(out, default=str))
"""


def _run(script: str, *args: str) -> dict:
    proc = subprocess.run([sys.executable, "-c", script, *args], capture_output=True, text=True, timeout=900,
                          env={**os.environ, "SRBF_ROOT": str(ROOT)}, cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def guard_a(tmp_path_factory):
    """Guard (a)'s subprocess, run once for this module: its report and the directory it ran in."""
    work = tmp_path_factory.mktemp("guard_a")
    return _run(GUARD_A, str(work), str(ROOT)), work


def test_a_srbf_works_with_flash_ansr_refused(guard_a):
    out, _ = guard_a
    assert out["needs_flash_ansr"] == [], out["needs_flash_ansr"]
    assert out["help"][0] == 0 and "rejudge" in out["help"][1]
    # status exits 1 while a run is unfinished (none has run here); it reports every run of the experiment, one per
    # rung of the config's ladder
    import yaml
    from srbf.sweep import register_sweep_yaml
    register_sweep_yaml()
    config = yaml.safe_load((ROOT / "configs/evaluation/scaling/flash-ansr-v25.0-T8-3M_srbf.yaml").read_text())
    runs = len(config["experiments"]["fastsrb"]["runner"]["output"].values)
    assert out["status"][0] == 1 and out["status"][1].rstrip().endswith(f"0 of {runs} run(s) done"), out["status"]
    assert out["worker_adapter"] == "SubprocessAdapter"
    assert "type: flash_ansr_worker" in out["retired"]
    assert out["oracle"]["success"], out["oracle"]
    assert out["run"] == 0 and out["run_result"] == {"success": [True], "meta": True}, out["run_result"]
    assert out["flash_ansr_in_sys_modules"] == []


def test_a_the_refusal_can_fail_a_module(tmp_path):
    """The refusing finder does refuse: a module that imports flash-ansr fails under it, even where it is installed."""
    (tmp_path / "needs_it.py").write_text("import flash_ansr\n")
    script = REFUSE + f"\nsys.path.insert(0, {str(tmp_path)!r})\n" + (
        "try:\n    import needs_it\n    print('{\"refused\": false}')\n"
        "except ModuleNotFoundError:\n    print('{\"refused\": true}')\n")
    assert _run(script) == {"refused": True}


# (b) Each path that may import flash_ansr, with the reason. Every other tracked Python file is parsed and may not.
ALLOWED = {
    "src/srbf/worker/models/": "the worker models: run by the method's own interpreter, in the worker environment",
    "scripts/smoke/": "the manual worker smoke's tests: run inside the worker environment (scripts/smoke_worker_env.sh)",
    "scripts/make_fitter_fixtures.py": "records the golden fixtures in a reference environment (srbf 0.22.0 + flash-ansr)",
}


def _flash_ansr_imports(path: Path) -> list[int]:
    """The lines of ``path`` that import flash_ansr: an import statement, or ``import_module``, ``__import__``,
    ``find_spec`` or ``importorskip`` of it."""
    lines = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] == "flash_ansr" for a in node.names):
            lines.append(node.lineno)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "flash_ansr":
            lines.append(node.lineno)
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) \
                and isinstance(node.args[0].value, str) and node.args[0].value.split(".")[0] == "flash_ansr":
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name in {"import_module", "__import__", "find_spec", "importorskip"}:
                lines.append(node.lineno)
    return sorted(lines)


def _tracked(*patterns: str) -> list[Path]:
    files = subprocess.run(["git", "ls-files", *patterns], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / f for f in files.split("\n") if f and (ROOT / f).is_file()]


def test_b_only_worker_environments_import_flash_ansr():
    hits = {}
    for path in _tracked("*.py"):
        rel = path.relative_to(ROOT).as_posix()
        if any(rel == allowed or (allowed.endswith("/") and rel.startswith(allowed)) for allowed in ALLOWED):
            continue
        lines = _flash_ansr_imports(path)
        if lines:
            hits[rel] = lines
    assert hits == {}, f"flash_ansr imported outside a worker environment: {hits}"


def test_b_the_scan_finds_every_form_of_import(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text("import flash_ansr\nfrom flash_ansr.scoring import x\nimport importlib\n"
                     "importlib.import_module('flash_ansr.inference')\n__import__('flash_ansr')\n"
                     "import pytest\npytest.importorskip('flash_ansr')\nimport flash_ansr_other\n"
                     "s = 'import flash_ansr'\nimportlib.util.find_spec('flash_ansr')\n")
    assert _flash_ansr_imports(probe) == [1, 2, 4, 5, 7, 10]


def test_b_no_shipped_config_names_a_removed_adapter_type():
    import yaml

    from srbf.config import _RETIRED_ADAPTER_TYPES
    from srbf.sweep import register_sweep_yaml

    register_sweep_yaml()

    def types(node):
        if isinstance(node, dict):
            if isinstance(node.get("type"), str):
                yield node["type"]
            for value in node.values():
                yield from types(value)
        elif isinstance(node, list):
            for value in node:
                yield from types(value)

    hits = {}
    for path in _tracked("configs/*.yaml", "configs/**/*.yaml"):
        found = {t for t in types(yaml.safe_load(path.read_text(encoding="utf-8"))) if t.lower() in _RETIRED_ADAPTER_TYPES}
        if found:
            hits[path.relative_to(ROOT).as_posix()] = sorted(found)
    assert hits == {}, hits


def test_c_pyproject_names_no_flash_ansr():
    def strings(node, where=()):
        if isinstance(node, dict):
            for key, value in node.items():
                yield ".".join(where), str(key)
                yield from strings(value, (*where, str(key)))
        elif isinstance(node, list):
            for value in node:
                yield from strings(value, where)
        elif isinstance(node, str):
            yield ".".join(where), node

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    hits = [(where, text) for where, text in strings(pyproject) if "flash-ansr" in text.lower().replace("_", "-")]
    assert hits == [], hits


def test_no_file_names_flash_ansrs_root_variable():
    """srbf's root is SRBF_ROOT; flash-ansr's variable appears nowhere but in the changelog that retired it."""
    retired = "FLASH_ANSR" + "_ROOT"
    hits = [p.relative_to(ROOT).as_posix() for p in _tracked() if p.name != "CHANGELOG.md"
            and retired in p.read_text(encoding="utf-8", errors="ignore")]
    assert hits == [], f"{retired} named in {hits}: srbf's root is SRBF_ROOT"


LOAD_RESULTS = REFUSE + r"""
import json, os, pickle
from pathlib import Path
loaded, failed = 0, {}
for tree in [t for t in sys.argv[1].split(os.pathsep) if t]:
    for path in sorted(Path(tree).rglob("*.pkl")):
        try:
            with open(path, "rb") as fh:
                pickle.load(fh)
            loaded += 1
        except Exception as exc:
            failed[str(path)] = repr(exc)[:300]
print(json.dumps({"loaded": loaded, "failed": failed}))
"""


def test_result_files_load_without_flash_ansr(guard_a):
    """Every result pickle under SRBF_RESULT_TREES loads with flash-ansr refused; without the variable, the file
    guard (a) writes does. Only a refusal of flash_ansr counts: a file that fails for another reason (a truncated
    write) is not srbf's dependency, and is left to the caller to read in the output."""
    trees = os.environ.get("SRBF_RESULT_TREES")
    if not trees:
        trees = str(guard_a[1] / "out")
    out = _run(LOAD_RESULTS, trees)
    assert out["loaded"] >= 1
    needs = {path: why for path, why in out["failed"].items() if "flash_ansr" in why}
    assert needs == {}, needs
