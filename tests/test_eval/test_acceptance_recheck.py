"""Re-checking the acceptance of frozen draws with another engine (srbf.draw_acceptance.recheck_acceptance).

The journal keeps, per attempt, the ground truth's canonical forms and the refits the judge read, so that a later
engine is checked without the oracle: a problem whose truth canonicalizes differently needs the oracle again, every
other one is judged again from its kept refits. Every run here is real (the oracle, the judge, the engine) on a toy
catalog with every outcome. The new engine whose canonical form of one ground truth differs is the run's engine with
its ``simplify`` respelling exactly one formula of the catalog (:func:`_respelling_engine`), so that the case holds by
construction on any SimpliPy.

Run: PYTHONPATH=src:<symbolic-data with symbolic_data.draws>/src pytest tests/test_eval/test_acceptance_recheck.py
"""
from __future__ import annotations

import functools
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

draws = pytest.importorskip("symbolic_data.draws")

from srbf.draw_acceptance import (ACCEPTED, KEPT_RECOVERIES, RULE, TRUTH_FORMS, OracleCheck, accept_draws,  # noqa: E402
                                  engine_fingerprint, journal_seconds, merge_journals, oracle_check, recheck_acceptance)

ROOT = Path(__file__).resolve().parents[2]
UNIT = {"sample_range": [1.0, 2.0], "sample_type": ["uni", "pos"]}
WIDE = {"sample_range": [-3.0, 3.0], "sample_type": ["uni", "pos"]}
#: Every outcome, and the two problems the respelling engine (:func:`_respelling_engine`) tells apart: g, the one formula
#: with ``exp`` and without ``sin``, whose canonical form it writes otherwise, and c, which it compiles as the run's
#: engine does.
EXPRESSIONS = {
    "c": {"prepared": "1.5 * v1", "vars": {"v1": UNIT}},
    "p": {"prepared": "1.5 * v1", "vars": {"v1": UNIT}, "per_run": {"params": {"c1": UNIT}, "prepared": "c1 * v1"}},
    "g": {"prepared": "exp(v1) / exp(v2)", "vars": {"v1": UNIT, "v2": UNIT}},
    "h": {"prepared": "v1 * exp(-v2 / 0.03) + 1000 * sin(37 * v1)", "vars": {"v1": WIDE, "v2": WIDE}},   # never reproduced
    "u": {"prepared": "abs(v1) - v1", "vars": {"v1": UNIT}},       # 0 on its range: the FVU is never defined
    "k": {"prepared": "2.5", "vars": {"v1": UNIT}},                # a constant: not checked
}
#: The verdicts of this catalog's attempts (in the catalog's order: the yaml sorts the ids) as srbf judged them before
#: its journal kept evidence (029f3b977).
VERDICTS_BEFORE = [("c", 1, ACCEPTED), ("g", 1, ACCEPTED), ("h", 1, "numeric"), ("h", 2, "numeric"), ("h", 3, "numeric"),
                   ("k", 1, None), ("p", 1, ACCEPTED), ("u", 1, "fvu_undefined"), ("u", 2, "fvu_undefined"),
                   ("u", 3, "fvu_undefined")]
N_RESTARTS = 8


def _settings():
    return draws.DrawsSettings(n_support=32, n_validation=16, max_trials=3, simplipy_engine="acj-4-llm_0.15")


def _catalog(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    catalog = root / "toy.yaml"
    catalog.write_text(yaml.safe_dump({"metadata": {"name": "toy", "version": 1}, "expressions": EXPRESSIONS}))
    return catalog


def _accept(root: Path, ids=None, kept: int = KEPT_RECOVERIES, **plan) -> dict:
    """The toy catalog's draws accepted into ``root`` by the real oracle (``N_RESTARTS`` restarts) and judge (acj-4);
    ``plan``: ``shard`` and ``longest_first`` of accept_draws."""
    catalog = _catalog(root)
    config = root / "oracle.yaml"
    config.write_text(yaml.safe_dump({"experiments": {"toy": {
        "data_source": {"catalog": "toy", "sampling": {"n_support": 16, "n_validation": 8, "problems_per_expression": 1}},
        "model_adapter": {"type": "oracle", "config_provenance": "author_blessed", "simplipy_engine": "acj-4-llm_0.15",
                          "ranking": {"mode": "mdl"}, "n_restarts": N_RESTARTS},
        "runner": {"output": str(root / "out.pkl")}}}}))
    factory = functools.partial(oracle_check, str(config), N_RESTARTS, 0, "acj-4-llm_0.15", kept_recoveries=kept)
    run = {"catalog": catalog, "journal": root / "journal.jsonl", "attempts": root / "attempts.json", "ids": ids or {}}
    accept_draws([str(catalog)], run["attempts"], check_factory=factory, rule=RULE.format(n_restarts=N_RESTARTS, time_cap=1000),
                 settings=_settings(), ids=ids, journal=run["journal"], log=lambda _: None, **plan)
    return run


def _lines(journal: Path) -> list[dict]:
    return [json.loads(line) for line in journal.read_text().splitlines()[1:]]


def _recheck(run: dict, engine, name: str, **kwargs) -> dict:
    report = recheck_acceptance([str(run["catalog"])], [run["journal"]], engine=engine, engine_name=name, ids=run["ids"],
                                attempts=run["attempts"], log=lambda _: None, **kwargs)
    return report


def _by_id(report: dict) -> dict:
    return {p["eq_id"]: p for p in report["problems"]}


@pytest.fixture(scope="module")
def acj4():
    from simplipy import SimpliPyEngine
    return SimpliPyEngine.load("acj-4-llm_0.15", install=True)


#: The name the re-checks give the respelling engine: it names the judge in the report, so the judge's identity differs.
RESPELLED = "g-respelled"


def _respelling_engine():
    """The run's engine, loaded afresh, that writes the canonical form of every expression with ``exp`` and without
    ``sin`` as ``1 * <form>``; every other expression it canonicalizes as the run's engine does. In the toy catalog that
    is g's ground truth and its refits (h, the other formula with ``exp``, has ``sin``): the same function, the same
    rule sets, another canonical form of exactly one formula, which is what a new rule set may do to one formula. A
    real engine whose ``simplify`` (the method symbolic-data compiles with and the judge reads with) is wrapped."""
    from simplipy import SimpliPyEngine

    engine = SimpliPyEngine.load(_settings().simplipy_engine, install=True)
    simplify = engine.simplify

    def respelled(expression, *args, **kwargs):
        form = simplify(expression, *args, **kwargs)
        if isinstance(form, (list, tuple)) and "exp" in form and "sin" not in form:
            return type(form)(["*", "1", *form])
        return form

    engine.simplify = respelled
    return engine


@pytest.fixture(scope="module")
def respelled():
    return _respelling_engine()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return _accept(tmp_path_factory.mktemp("run"))


def _rejecting(monkeypatch, eq_id: str, x_support=None) -> None:
    """srbf's judge, except that it recognizes no refit of problem ``eq_id`` (on the attempt whose fitting points are
    ``x_support``, when given): a judge that reads those refits differently, as another engine might."""
    import srbf.table

    judge = srbf.table.judge_snapshot

    def strict(snap, *, engine, first_index=None):
        judged = judge(snap, engine=engine, first_index=first_index)
        if (snap.get("prediction_success", [False])[0] and snap["benchmark_eq_id"][0] == eq_id
                and (x_support is None or np.array_equal(snap["x"][0], x_support))):
            judged["symbolic_recovery"] = [False]
        return judged

    monkeypatch.setattr(srbf.table, "judge_snapshot", strict)


# ------------------------------------------------------------------------------------------------ the journal
def test_every_journal_line_keeps_the_evidence_a_recheck_reads(run, acj4):
    from srbf.table import judge_fingerprint

    lines = _lines(run["journal"])
    assert [(e["eq_id"], e["attempt"], e["verdict"]) for e in lines] == VERDICTS_BEFORE    # the verdicts did not move
    identity = {"engine": "acj-4-llm_0.15", "rules": engine_fingerprint(acj4), "oracle_rules": engine_fingerprint(acj4),
                "srbf_judge": judge_fingerprint("acj-4-llm_0.15")}
    for e in lines:
        evidence = e["evidence"]
        assert evidence["judge"] == identity and list(evidence["truth"]) == list(TRUTH_FORMS)
        assert evidence["truth"]["skeleton"] and evidence["truth"]["expression"]
        if e["verdict"] is None:                                     # not checked: the compiled forms only
            assert evidence["truth"]["judged"] is None and evidence["truth"]["candidate"] is None and "n_judged" not in evidence
            continue
        assert evidence["truth"]["judged"] and evidence["truth"]["candidate"]
        assert evidence["n_restarts"] == N_RESTARTS and evidence["n_judged"] == len(evidence["recoveries"])
        if e["verdict"] == ACCEPTED:                                 # the restart the judge recognized, with its refit
            last = evidence["recoveries"][-1]
            assert last["numeric"] and last["symbolic"] and last["restart"] == e["timing"]["restarts"] - 1
            assert last["prefix"] and last["skeleton"] and isinstance(last["infix"], str)
        else:                                                        # (a) or (b) failed: the judge read no refit
            assert evidence["recoveries"] == []
    p = [e["evidence"]["truth"]["expression"] for e in lines if e["eq_id"] == "p"]
    assert p[0] != ["*", "1.5", "x1"]                                # a per-run value is drawn per attempt
    doc = json.loads(run["attempts"].read_text())["catalogs"]["toy"]["attempts"]["1"]
    assert {i: c["outcome"] for i, c in doc.items()} == {"c": "accepted", "p": "accepted", "g": "accepted",
                                                         "h": "formula_inherent", "u": "formula_inherent"}


# ------------------------------------------------------------------------------------------------ the same engine
def test_rejudging_under_the_same_engine_reproduces_every_verdict(run, acj4):
    """Overseer check 2: every kept refit judged again with the engine it was judged with gets its verdict back, every
    ground truth its canonical forms, and the re-check changes no choice. Nothing the run wrote is touched."""
    from symbolic_data.draws import CatalogDraws, needs_check

    from srbf.model_adapters import OracleAdapter

    check = OracleCheck(OracleAdapter(acj4, refine=None, ranking=None), acj4, engine_name="acj-4-llm_0.15", time_cap=None)
    catalog = CatalogDraws(str(run["catalog"]), _settings(), simplipy_engine=acj4)
    rejudged = 0
    for e in _lines(run["journal"]):
        draw = catalog.draw(catalog.ids.index(e["eq_id"]), e["repeat"], e["attempt"])
        checked = e["attempt"] > 1 or needs_check(draw.kind, draw.problem)
        assert check.truth(draw.problem, checked=checked) == e["evidence"]["truth"]
        for refit in e["evidence"].get("recoveries", []):
            assert check.rejudge(check._sample(draw.problem), refit) is refit["symbolic"]
            rejudged += 1
    assert rejudged == 3                                             # c, p and g, each at its first restart
    before = {path: path.read_bytes() for path in (run["journal"], run["attempts"])}
    report = _recheck(run, acj4, "acj-4-llm_0.15")
    assert report["counts"] == {"problems": 6, "unchanged": 6, "changes": 0, "rerun": 0, "rerun_truth": 0,
                                "rerun_undetermined": 0, "rerun_no_evidence": 0, "attempt_changes": 0,
                                "rejudged_restarts": 3, "flipped_restarts": 0}
    assert all(p["old"] == p["new"] for p in report["problems"]) and report["engine"] == _lines(run["journal"])[0]["evidence"]["judge"]
    assert {path: path.read_bytes() for path in before} == before


def test_the_journals_of_a_run_that_went_longest_first_are_rechecked(run, acj4, tmp_path):
    """The header of such a journal names the plan's order, which decides what its shard holds and not what run it is."""
    seconds = journal_seconds([run["journal"]])
    shards = [_accept(tmp_path / str(k), shard=(k, 2), longest_first=seconds) for k in range(2)]
    assert all("plan_order" in json.loads(s["journal"].read_text().splitlines()[0]) for s in shards)
    report = recheck_acceptance([str(run["catalog"])], [s["journal"] for s in shards], engine=acj4, engine_name="acj-4-llm_0.15",
                                attempts=run["attempts"], log=lambda _: None)
    assert (report["counts"]["problems"], report["counts"]["unchanged"]) == (6, 6)


def test_the_same_judge_reproduces_the_refits_it_did_not_recognize(tmp_path, acj4, monkeypatch):
    """A judge that recognizes none of c's refits: the attempts fail on (c), the journal keeps every refit with its
    verdict False, and the same judge reads each of them False again."""
    _rejecting(monkeypatch, "c")
    run = _accept(tmp_path / "strict", ids={"toy": ["c"]})
    lines = _lines(run["journal"])
    assert [e["verdict"] for e in lines] == ["symbolic"] * 3
    assert all(e["evidence"]["n_judged"] == N_RESTARTS == len(e["evidence"]["recoveries"]) for e in lines)
    assert all(not r["symbolic"] and r["numeric"] for e in lines for r in e["evidence"]["recoveries"])
    report = _recheck(run, acj4, "acj-4-llm_0.15")
    assert report["counts"]["unchanged"] == 1 and report["counts"]["rejudged_restarts"] == 3 * N_RESTARTS
    assert report["counts"]["flipped_restarts"] == 0


# ------------------------------------------------------------------------------------------------ another engine
def test_an_engine_that_canonicalizes_a_truth_differently_selects_exactly_that_problem(run, acj4, respelled):
    """Overseer check 3, by construction on any SimpliPy: the respelling engine compiles g's ground truth to another
    canonical form than the run's engine does (case 1: g is selected for an oracle re-run, from attempt 1; the formula
    as written is the same, its compiled skeleton and the judge's canonical form of it are not) and c's to the same one
    (case 2: c is not selected; its kept refit is judged again, and its choice stands)."""
    from symbolic_data._evaluation import compile_expression

    def skeleton(engine, eq_id):
        return compile_expression(engine, eq_id, EXPRESSIONS[eq_id]["prepared"], EXPRESSIONS[eq_id]["vars"])["prefix"]

    assert skeleton(respelled, "g") != skeleton(acj4, "g") and skeleton(respelled, "c") == skeleton(acj4, "c")
    problems = _by_id(_recheck(run, respelled, RESPELLED))
    assert {i for i, p in problems.items() if p["status"] != "unchanged"} == {"g"}
    g = problems["g"]
    assert (g["status"], g["reason"], g["new"], g["resume_at"], g["rejudged_restarts"]) == ("rerun", "truth", None, 1, 0)
    assert list(g["detail"]["truth"]) == ["1"] and {"skeleton", "judged"} <= set(g["detail"]["truth"]["1"])
    assert "expression" not in g["detail"]["truth"]["1"]
    assert problems["c"]["status"] == "unchanged" and problems["c"]["rejudged_restarts"] == 1
    assert problems["c"]["new"] == problems["c"]["old"] == {"attempt": 1, "formula_inherent": False, "failures": [],
                                                            "outcome": "accepted"}


def test_a_judge_that_now_recognizes_a_refit_changes_the_choice(tmp_path, acj4, monkeypatch):
    """Accepted with a judge that recognized none of c's refits on attempt 1 (attempt 2 was kept); judged again with
    srbf's judge, attempt 1's kept refits are recognized, and the choice changes to attempt 1."""
    first = draws.CatalogDraws(str(_catalog(tmp_path / "strict")), _settings()).draw(0, 1, 1)     # row 0: c
    _rejecting(monkeypatch, "c", first.problem.x_support)
    run = _accept(tmp_path / "strict", ids={"toy": ["c"]})
    assert [e["verdict"] for e in _lines(run["journal"])] == ["symbolic", ACCEPTED]
    assert _by_id(_recheck(run, acj4, "acj-4-llm_0.15"))["c"]["status"] == "unchanged"      # the same judge: nothing changes
    monkeypatch.undo()
    report = _recheck(run, acj4, "acj-4-llm_0.15")
    c = _by_id(report)["c"]
    assert c["status"] == "changes" and c["reason"] == "rejudged"
    assert c["old"] == {"attempt": 2, "formula_inherent": False, "failures": ["symbolic"], "outcome": "accepted"}
    assert c["new"] == {"attempt": 1, "formula_inherent": False, "failures": [], "outcome": "accepted"}
    assert c["detail"]["verdicts"]["1"]["old"] == "symbolic" and c["detail"]["verdicts"]["1"]["new"] == ACCEPTED
    assert report["counts"]["changes"] == report["counts"]["attempt_changes"] == 1


def test_a_judge_that_no_longer_recognizes_the_accepted_refit_needs_the_oracle_again(run, acj4, monkeypatch):
    """c was accepted at its first restart; a judge that does not recognize that refit leaves the attempt open (the
    restarts after it never ran), so c is listed for the oracle, from attempt 1."""
    _rejecting(monkeypatch, "c")
    c = _by_id(_recheck(run, acj4, "acj-4-llm_0.15"))["c"]
    assert (c["status"], c["reason"], c["resume_at"], c["new"]) == ("rerun", "undetermined", 1, None)
    assert c["detail"]["verdicts"]["1"] == {"old": ACCEPTED, "new": "undetermined", "flipped_restarts": [0]}


def test_kept_refits_that_are_not_all_of_them_settle_an_attempt_only_under_the_same_judge(tmp_path, acj4, respelled, monkeypatch):
    """With one unrecognized refit kept per attempt, an attempt that failed on (c) stands under the same judge (the
    others would get their verdicts back too) and is undetermined under another one (they might not)."""
    _rejecting(monkeypatch, "c")
    run = _accept(tmp_path / "kept1", ids={"toy": ["c"]}, kept=1)
    lines = _lines(run["journal"])
    assert all(e["evidence"]["n_judged"] == N_RESTARTS and len(e["evidence"]["recoveries"]) == 1 for e in lines)
    assert _by_id(_recheck(run, acj4, _settings().simplipy_engine))["c"]["status"] == "unchanged"
    c = _by_id(_recheck(run, respelled, RESPELLED))["c"]             # c's truth is the same; the judge's identity is not
    assert (c["status"], c["reason"], c["resume_at"]) == ("rerun", "undetermined", 1)


# ------------------------------------------------------------------------------------------------ old journals, the CLI
class _NeverCalled:
    def __call__(self, problem) -> str:
        raise AssertionError(f"{problem.eq_id} was judged again")


def test_a_journal_written_before_the_evidence_still_resumes_and_merges_and_is_rerun(run, acj4, tmp_path):
    lines = run["journal"].read_text().splitlines()
    old = tmp_path / "old.jsonl"
    old.write_text("\n".join([lines[0]] + [json.dumps({k: v for k, v in json.loads(line).items() if k != "evidence"})
                                           for line in lines[1:]]) + "\n")
    settings, rule = _settings(), RULE.format(n_restarts=N_RESTARTS, time_cap=1000)
    expected = json.loads(run["attempts"].read_text())
    merge_journals([str(run["catalog"])], tmp_path / "merged.json", [old], rule=rule, settings=settings)
    accept_draws([str(run["catalog"])], tmp_path / "resumed.json", check_factory=_NeverCalled, rule=rule, settings=settings,
                 journal=old, log=lambda _: None)
    assert json.loads((tmp_path / "merged.json").read_text()) == json.loads((tmp_path / "resumed.json").read_text()) == expected
    report = recheck_acceptance([str(run["catalog"])], [old], engine=acj4, engine_name="acj-4-llm_0.15", log=lambda _: None)
    assert report["counts"]["rerun"] == report["counts"]["rerun_no_evidence"] == 6
    assert _by_id(report)["c"]["detail"] == {"attempts": [1]}


def test_the_recheck_script_writes_the_report_and_fails_when_a_choice_moves(run, respelled, tmp_path, monkeypatch, capsys):
    from simplipy import SimpliPyEngine

    spec = importlib.util.spec_from_file_location("recheck_acceptance", ROOT / "scripts/recheck_acceptance.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.chdir(tmp_path)                                     # an engine name resolves as a path first
    load = SimpliPyEngine.load                                      # the script loads its engine by name: here the
    monkeypatch.setattr(SimpliPyEngine, "load", staticmethod(       # respelling engine answers to RESPELLED
        lambda engine=None, *args, **kwargs: respelled if engine == RESPELLED else load(engine, *args, **kwargs)))
    same = _settings().simplipy_engine
    statuses = {}
    for engine, jobs in ((same, "2"), (RESPELLED, "1")):               # with workers too: each loads the engine by name
        out = tmp_path / f"{engine}.json"
        monkeypatch.setattr(sys, "argv", ["recheck_acceptance.py", str(run["catalog"]), "--journal", str(run["journal"]),
                                          "--attempts", str(run["attempts"]), "--engine", engine, "--out", str(out),
                                          "--jobs", jobs])
        statuses[engine] = (script.main(), {p["eq_id"]: p["status"] for p in json.loads(out.read_text())["problems"]})
    assert statuses[same] == (0, dict.fromkeys("cpghuk", "unchanged"))
    assert statuses[RESPELLED] == (1, {**dict.fromkeys("cphuk", "unchanged"), "g": "rerun"})
    assert "rerun   toy/g (repeat 1): truth; attempt 1 accepted -> run again from attempt 1" in capsys.readouterr().out
