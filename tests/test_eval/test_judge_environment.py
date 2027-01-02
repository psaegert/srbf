"""One table, one judging environment: what a judge's numbers depend on besides its code is recorded with every judged
problem, and `srbf table` refuses stores of another judge, and with --one-environment those of another computer
(srbf.judge_environment, srbf.result_checks)."""
import csv
import hashlib
import json
import math
import os
import pickle
import platform
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from srbf import judge_environment as env
from srbf.__main__ import main
from srbf.candidates import (CandidateLog, Judgement, candidate_store_path, iter_candidates, judge_identity, judged_with,
                             read_manifests)
from srbf.result_checks import mixed_judges

ENGINE = "acj-4-llm_0.15"
NAMES = ["math library", "python", "numpy", "numpy kernels", "math values", "simplipy", "engine", "rules"]


def _judgement(n):
    return Judgement(prefixes=["x1"] * n, bits=np.ones(n), fvu_fit=np.zeros(n), fvu_val=np.zeros(n),
                     status=np.zeros(n, dtype=np.uint8), reasons=[""] * n)


def _store(result_file, judges, tag=None):
    """Stores one candidate for each problem beside ``result_file``: the k-th judged as ``judges[k]`` says."""
    for row, judge in enumerate(judges):
        log = CandidateLog(candidate_store_path(result_file), tag or "choices_000001", judge=judge)
        log.append(row, expressions=["x1"], judgement=_judgement(1), notation="infix", variables=["x1"])
        log.close()


def _elsewhere(**facts):
    identity = judge_identity(ENGINE)
    return dict(identity, environment={**identity["environment"], **{k.replace("_", " "): v for k, v in facts.items()}})


def test_the_environment_names_what_a_value_depends_on():
    facts = env.judge_environment(ENGINE)
    assert list(facts) == NAMES and all(isinstance(v, str) and v for v in facts.values())
    assert facts["python"] == ".".join(map(str, sys.version_info[:3])) and facts["numpy"] == np.__version__
    assert facts["engine"] == ENGINE and len(facts["rules"]) == 16
    if sys.platform == "linux" and os.confstr("CS_GNU_LIBC_VERSION"):
        assert facts["math library"].startswith("glibc 2.")
    assert env.judge_environment(None)["rules"] == env.UNKNOWN
    assert env.environment_id(facts) == env.environment_id(dict(reversed(facts.items())))
    assert all(env.environment_id({**facts, name: "another"}) != env.environment_id(facts) for name in NAMES)


def test_an_engine_that_is_not_on_disk_is_not_asked_of_the_hub(monkeypatch):
    from simplipy import asset_manager
    monkeypatch.setattr(asset_manager, "get_path", lambda name: pytest.fail(f"looked for {name}"))
    assert env._rules("no-such-engine") == env.UNKNOWN


def _elsewhere_in(**settings):
    code = "from srbf.judge_environment import judge_environment as e; import json; print(json.dumps(e(None)))"
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, check=True,
                         env={**os.environ, **settings})
    return json.loads(out.stdout)


def test_the_kernels_are_those_numpy_runs_and_not_those_the_processor_has():
    here = env.judge_environment(None)
    kernels = here["numpy kernels"].split()[1:]
    if kernels in (["baseline"], [env.UNKNOWN]):
        pytest.skip("NumPy runs its baseline kernels on this processor")
    off = [os.environ.get("NPY_DISABLE_CPU_FEATURES", ""), *kernels]    # the variable replaces its value: keep what is off
    there = _elsewhere_in(NPY_DISABLE_CPU_FEATURES=" ".join(off).strip())
    assert there["numpy kernels"].split()[1:] == ["baseline"]
    assert _elsewhere_in() == here                                     # another process of this computer: every fact is equal


def _needs_fma(library):
    """Whether a library is built for x86-64-v3 processors (its GNU property note names the level it needs): glibc then
    holds the FMA version of a function and no other."""
    data = Path(library).read_bytes()
    at = data.find(b"\5\0\0\0GNU\0")
    left = data[at + 8:at + 8 + int.from_bytes(data[at - 4:at], "little")] if at > 0 else b""
    while left:
        kind, size = struct.unpack("<II", left[:8])
        if kind == 0xC0008002:                                         # GNU_PROPERTY_X86_ISA_1_NEEDED; bit 2 is v3
            return bool(left[8] & 4)
        left = left[8 + (size + 7) // 8 * 8:]
    return False


def test_the_math_values_tell_apart_what_the_names_do_not():
    """glibc built for every x86-64 processor picks its functions by the processor, and its version does not say which."""
    here = env.judge_environment(None)
    if platform.machine() != "x86_64" or not here["math library"].startswith("glibc") or not {"fma", "avx2"} <= set(
            Path("/proc/cpuinfo").read_text().split()):
        pytest.skip("glibc has no functions to pick between here")
    libm, = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines() if "/libm.so" in line or "/libm-2" in line}
    there = _elsewhere_in(GLIBC_TUNABLES="glibc.cpu.hwcaps=-AVX2,-FMA")
    assert {name for name in NAMES if there[name] != here[name]} == (set() if _needs_fma(libm) else {"math values"})


@pytest.mark.parametrize("module, name", [(math, "sin"), (math, "pow"), (np, "tanh"), (np, "arcsin")])
def test_the_last_digit_of_one_value_moves_the_math_values(monkeypatch, module, name):
    before, real = env._math_values(), getattr(module, name)
    assert env._math_values() == before
    calls = []

    def other(x, *second):
        calls.append(x)
        value = real(x, *second)
        if module is math:
            return math.nextafter(value, math.inf) if len(calls) == 777 else value
        value[777] = np.nextafter(value[777], np.inf)
        return value

    monkeypatch.setattr(module, name, other)
    assert env._math_values() != before and calls


def test_another_rule_is_another_environment(tmp_path):
    config = tmp_path / "engine.yaml"
    config.write_text(yaml.safe_dump({"rules": "./rules.json", "operators": {}}))
    (tmp_path / "rules.json").write_text("[1]")
    before = env._rules(str(config))
    assert before == env._rules(str(config)) != env.UNKNOWN
    (tmp_path / "rules.json").write_text("[2]")
    assert env._rules(str(config)) != before


def _facts(*names):
    """What `srbf table` knows of result files that hold two problems each."""
    return {name: {"problems": [0, 1]} for name in names}


def test_only_the_problems_of_the_result_files_are_compared(tmp_path):
    """The store of a run that was killed can hold one more, which `srbf rejudge` leaves as it is."""
    out = str(tmp_path / "toy" / "choices_000001.pkl")
    _store(out, [judge_identity(ENGINE), _elsewhere(simplipy="0.1")])
    assert mixed_judges({out: {"problems": [0]}}, ENGINE) == (None, None)
    assert "simplipy 0.1: 1 problem(s)" in mixed_judges({out: {"problems": [1]}}, ENGINE).judges


def test_every_judged_problem_carries_its_environment(tmp_path):
    out = tmp_path / "choices_000001.pkl"
    here, there = judge_identity(ENGINE), _elsewhere(math_library="glibc 2.28")
    _store(out, [here, there])
    assert [c.header["environment"] for c in iter_candidates(out)] == [here["environment"], there["environment"]]
    assert read_manifests(out)["choices_000001"]["judge"]["environment"] == there["environment"]
    text = [json.dumps(judge["environment"], sort_keys=True) for judge in (here, there)]
    assert judged_with(out) == {(here["fingerprint"], text[0]): 1, (here["fingerprint"], text[1]): 1}
    _store(out, [there])                                               # judged again: the newest record of a problem counts
    assert judged_with(out) == {(here["fingerprint"], text[1]): 2}
    log = candidate_store_path(out) / "choices_000001.log"             # a record that a killed run left unfinished
    log.write_bytes(log.read_bytes()[:-1])
    assert sum(judged_with(out).values()) == 2 and judged_with(out)[here["fingerprint"], text[0]] == 1


@pytest.mark.parametrize("facts, kind, expected", [
    ({}, None, None),
    (dict(math_library="glibc 2.28"), "environments", "math library glibc 2.28: 1 problem(s) in 1 store(s)"),
    (dict(numpy_kernels="x86_64 baseline", python="3.12.1"), "environments", "python 3.12.1, numpy kernels x86_64 baseline: 1 prob"),
    (dict(math_values="0" * 16), "environments", f"math values {'0' * 16}: 1 problem(s)"),
    (dict(rules="0" * 16), "judges", f"rules {'0' * 16}: 1 problem(s)"),
    (dict(simplipy="0.1", math_library="glibc 2.28"), "judges", "math library glibc 2.28, simplipy 0.1: 1 problem(s)"),
])
def test_stores_judged_otherwise_are_named_with_what_differs(tmp_path, facts, kind, expected):
    ours, other, bare = (str(tmp_path / f"m{k}" / "toy" / "choices_000001.pkl") for k in range(3))
    _store(ours, [judge_identity(ENGINE)] * 2)
    _store(other, [_elsewhere(**facts)])
    found = mixed_judges(_facts(ours, other, bare), ENGINE)._asdict()        # `bare` has no store: it is not asked
    message = found.pop(kind) if kind else None
    assert not any(found.values())
    if kind:
        assert expected in message and str(candidate_store_path(other)) in message
        assert str(candidate_store_path(ours)) not in message and "bare" not in message


@pytest.mark.parametrize("theirs, ours, refused", [("known", "known", False), ("known", "unknown", True),
                                                   ("unknown", "known", True), ("unknown", "unknown", True)])
def test_an_engine_is_known_by_its_rules_and_not_by_its_name(tmp_path, monkeypatch, theirs, ours, refused):
    from simplipy.asset_manager import get_path

    path, rules = str(get_path(ENGINE)), env._rules(ENGINE)
    assert path != ENGINE and env._rules(path) == rules != env.UNKNOWN
    if ours == "unknown":
        monkeypatch.setattr("srbf.judge_environment.judge_environment",
                            lambda name, real=env.judge_environment: dict(real(name), rules=env.UNKNOWN))
    out = str(tmp_path / "toy" / "choices_000001.pkl")
    identity = judge_identity(path)
    identity["environment"] = dict(identity["environment"], rules=rules if theirs == "known" else env.UNKNOWN)
    assert identity["environment"]["engine"] == path
    _store(out, [identity])
    found = mixed_judges(_facts(out), ENGINE)
    assert (found.judges is not None) == refused and found.environments is None
    assert not refused or f"engine {path}" in found.judges


def test_a_store_of_another_judge_and_one_without_an_environment(tmp_path):
    other, old, older = (str(tmp_path / f"m{k}" / "toy" / "choices_000001.pkl") for k in range(3))
    _store(other, [dict(judge_identity(ENGINE), fingerprint="f" * 16)])
    _store(old, [{"fingerprint": judge_identity(ENGINE)["fingerprint"]}])
    _store(older, [{"fingerprint": "e" * 16}])
    found = mixed_judges(_facts(other, old, older), ENGINE)
    assert f"  candidate judge {'f' * 16}: 1 problem(s)" in found.judges
    assert f"  candidate judge {'e' * 16}, no environment recorded: 1 problem(s)" in found.judges
    assert "\n  no environment recorded: 1 problem(s)" in found.environments and str(candidate_store_path(old)) not in found.judges


@pytest.fixture
def table(tmp_path, capsys):
    """``table(*flags)`` runs `srbf table` over the tree of one catalog with one result file; returns (exit code or
    message, printed text)."""
    catalog = tmp_path / "toy.yaml"
    catalog.write_text(yaml.safe_dump({"metadata": {"name": "toy", "benchmark": "toy"}, "expressions": {
        f"P{k}": {"raw": "x1 + x2", "prepared": "v1 + v2", "problem_type": "synthetic"} for k in range(3)}}))
    result = tmp_path / "tree" / "toy" / "choices_000001.pkl"
    result.parent.mkdir(parents=True)
    x, truth, n = np.linspace(0.5, 2.0, 8), ["+", "x1", "x2"], 3
    result.write_bytes(pickle.dumps({
        "eval_row_index": list(range(n)), "benchmark_eq_id": [f"P{k}" for k in range(n)], "placeholder": [False] * n,
        "skeleton": [truth] * n, "ground_truth_prefix": [truth] * n, "variables": [["v1", "v2"]] * n,
        "predicted_skeleton_prefix": [truth] * n, "predicted_expression_prefix": [truth] * n,
        "prediction_success": [True] * n, "error": [None] * n, "error_class": [None] * n, "y": [3 * x] * n,
        "y_val": [3 * x] * n, "y_pred": [3 * x] * n, "y_pred_val": [3 * x] * n, "fit_time": [0.25] * n, "n_support": [8] * n,
        "__meta__": {"config_provenance": "harness_tuned", "inputs": {"catalog": {
            "path": str(catalog), "sha256": hashlib.sha256(catalog.read_bytes()).hexdigest()}}}}))

    def run(*flags):
        argv = ["table", "--tree", f"m:1:{tmp_path / 'tree'}", "-o", tmp_path / "t.csv", "--engine", ENGINE, "--workers", "1",
                "--cache", tmp_path / "cache", *flags]
        try:
            main([str(a) for a in argv])
        except SystemExit as stop:
            return stop.code or 0, capsys.readouterr().out
        return 0, capsys.readouterr().out

    return result, run


def test_a_table_refuses_candidates_of_another_judge(tmp_path, table):
    result, run = table
    out, how = tmp_path / "t.csv", tmp_path / "t.csv.judge.json"
    _store(result, [judge_identity(ENGINE), _elsewhere(rules="0" * 16), judge_identity(ENGINE)])
    code, _ = run()
    assert code.startswith("table: stored candidates were judged by another judge") and "pass --allow-mixed-judges" in code
    assert f"rules {'0' * 16}: 1 problem(s)" in code and "srbf rejudge" in code and not out.exists() and not how.exists()
    code, text = run("--allow-mixed-judges")
    assert code == 0 and "WARN stored candidates were judged by another judge" in text and out.exists()
    said = json.loads(how.read_text())
    assert "0" * 16 in said["judges"] and said["environments"] is None


def test_a_table_refuses_candidates_that_wait_for_their_judgement(tmp_path, table):
    """A run with ``runner.judge_candidates: false`` stores its candidates unjudged. Without them a table has no front."""
    result, run = table
    out, log = tmp_path / "t.csv", CandidateLog(candidate_store_path(result), "choices_000001", judge=judge_identity(ENGINE))
    for row, judgement in enumerate([_judgement(1), Judgement.waiting(1), Judgement.waiting(1)]):
        log.append(row, expressions=["x1"], judgement=judgement, notation="infix", variables=["x1"])
    for flags in ((), ("--allow-mixed-judges",)):
        code, _ = run(*flags)
        assert code.startswith("table: the candidates of these stores wait for their judgement") and not out.exists()
        assert f"{candidate_store_path(result)}: 2 problem(s)" in code and "`srbf rejudge RESULT_FILE ...`" in code
    for row in (1, 2):                                    # judged later, in the same store
        log.append(row, expressions=["x1"], judgement=_judgement(1), notation="infix", variables=["x1"])
    log.close()
    code, _ = run()
    assert code == 0 and out.exists()


@pytest.mark.parametrize("elsewhere", ["another computer", "nothing recorded"])
def test_a_table_warns_of_another_computer_and_refuses_it_when_told(tmp_path, table, elsewhere):
    result, run = table
    out, how = tmp_path / "t.csv", tmp_path / "t.csv.judge.json"
    here = judge_identity(ENGINE)
    other, named = ((_elsewhere(math_library="glibc 2.28"), "math library glibc 2.28") if elsewhere == "another computer"
                    else ({"fingerprint": here["fingerprint"]}, "no environment recorded"))
    _store(result, [here, other, here])
    code, _ = run("--one-environment")
    assert code.startswith("table: stored candidates were judged with another math library") and not out.exists()
    assert f"{named}: 1 problem(s)" in code and "--allow-mixed-judges" not in code
    code, text = run()
    assert code == 0 and "WARN stored candidates were judged with another math library" in text and out.exists()
    said = json.loads(how.read_text())
    assert named in said["environments"] and said["judges"] is None and said["one_environment"] is False
    _store(result, [here] * 3)                                         # judged here, all of them
    assert run("--one-environment")[0] == 0
    said = json.loads(how.read_text())
    assert said["environments"] is None and said["one_environment"] and said["environment"] == env.judge_environment(ENGINE)
    with out.open(newline="") as handle:
        assert said["rows"] == len(list(csv.DictReader(handle))) == 3


def test_the_release_is_judged_in_one_environment():
    text = (Path(__file__).parents[2] / "results-site" / "README.md").read_text()
    command = text[text.index("\nsrbf table"):text.index("\n# 2.")]
    assert "--one-environment" in command.split() and "--allow-mixed-judges" not in command


def test_a_cache_that_two_computers_share_never_mixes_their_rows(table, monkeypatch):
    _result, run = table
    assert "1 to judge, 0 from the cache" in run()[1] and "0 to judge, 1 from the cache" in run()[1]
    facts = dict(env.judge_environment(ENGINE), **{"math library": "glibc 2.28"})
    monkeypatch.setattr(env, "_environment", lambda name: tuple(facts.items()))
    assert "1 to judge, 0 from the cache" in run()[1]
