"""Accepting frozen draws (srbf.draw_acceptance): each problem keeps the first seeded attempt on which the oracle and the
judge recover its own formula; attempt 1 and a formula-inherent flag when none does."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from srbf.draw_acceptance import (ACCEPTED, RULE, TIME, OracleCheck, accept_draws, choice_outcome, cpu_time_cap,
                                  journal_seconds, merge_journals, oracle_adapter_config, oracle_check,
                                  problem_choice)

ROOT = Path(__file__).resolve().parents[2]
ORACLE_CONFIG = ROOT / "configs/evaluation/scaling/oracle_srbf.yaml"


@pytest.fixture(scope="module")
def engine():
    from simplipy import SimpliPyEngine
    return SimpliPyEngine.load("acj-4-llm_0.16", install=True)


def _problem(y_val_constant: bool = False, finite: bool = True, expression=("*", "2", "x1"), skeleton=("*", "<constant>", "x1"),
             f=lambda x: 2 * x, low: float = 1.0, high: float = 2.0):
    from symbolic_data import Problem
    rng = np.random.default_rng(0)
    x, xv = rng.uniform(low, high, (32, 1)), rng.uniform(low, high, (16, 1))
    y, yv = f(x), (np.full((16, 1), 3.0) if y_val_constant else f(xv))
    if not finite:
        y = y.copy()
        y[0, 0] = np.inf
    return Problem(x_support=x, y_support=y, y_support_noisy=y.copy(), x_validation=xv, y_validation=yv,
                   y_validation_noisy=yv.copy(), skeleton=tuple(skeleton), expression=list(expression),
                   constants=[2.0], variables=["x1"], complexity=len(skeleton), eq_id="e")


def _oracle(engine, n_restarts: int = 4):
    from srbf.model_adapters import OracleAdapter
    from srbf.oracle import TWO_PART, refine_config
    return OracleAdapter(engine, refine=refine_config({"n_restarts": n_restarts}), ranking=TWO_PART, seed=0)


@pytest.mark.parametrize("problem, verdict", [
    ({}, ACCEPTED),
    ({"f": lambda x: 2 * x + 0.3 * np.sin(5 * x)}, "numeric"),                      # the data of another law
    ({"expression": ("+", "log", "x1", "2"), "low": -2.0, "high": -1.0}, "no_prediction"),   # no restart converges
    ({"y_val_constant": True}, "fvu_undefined"),
    ({"finite": False}, "not_finite"),
])
def test_an_attempt_is_judged_by_the_oracle_and_the_judge(engine, problem, verdict):
    check = OracleCheck(_oracle(engine), engine)
    assert check(_problem(**problem)) == verdict
    assert check.spent == {ACCEPTED: 1, "numeric": 4, "no_prediction": 4}.get(verdict, 0)


def test_a_recovery_the_judge_does_not_recognize_fails_the_attempt(engine, monkeypatch):
    """The judge reads every restart's answer that recovers numerically: where it calls each refitted law another
    structure (the judge is strict about a constant factor spelled differently, say), the attempt fails on (c)."""
    import srbf.table

    judge = srbf.table.judge_snapshot

    def strict(snap, *, engine, first_index=None):
        judged = judge(snap, engine=engine, first_index=first_index)
        if snap.get("prediction_success", [False])[0]:
            judged["symbolic_recovery"] = [False]
        return judged

    monkeypatch.setattr(srbf.table, "judge_snapshot", strict)
    check = OracleCheck(_oracle(engine), engine)
    assert check(_problem()) == "symbolic" and check.spent == 4          # every restart recovers, none is recognized


def test_an_attempt_passes_when_any_restart_is_also_recognized(engine, monkeypatch):
    """The judge rejects the first two restarts that recover numerically and recognizes the third: the attempt passes on
    the third, and fails only when no restart among the full count passes both."""
    import srbf.table

    judge = srbf.table.judge_snapshot
    calls = []

    def third(snap, *, engine, first_index=None):
        judged = judge(snap, engine=engine, first_index=first_index)
        if snap.get("prediction_success", [False])[0]:
            calls.append(1)
            judged["symbolic_recovery"] = [len(calls) >= 3]
        return judged

    monkeypatch.setattr(srbf.table, "judge_snapshot", third)
    check = OracleCheck(_oracle(engine), engine)
    assert check(_problem()) == ACCEPTED and check.spent == 3 and len(calls) == 3


def test_a_placeholder_is_never_accepted(engine):
    from symbolic_data import Problem
    check = OracleCheck(_oracle(engine), engine)
    assert check(Problem.placeholder(variables=["x1"], reason="max_trials_exhausted")) == "placeholder"


class _ScriptedCheck:
    """Accepts problem `a` on its third attempt, problem `c` at once, and never problem `b` (nor `d`). It tells the
    attempt from the problem's points, so that a run resumed in the middle of a problem follows the same script, and
    records every attempt it judges in ``judged``."""

    judged: list[tuple[str, int]] = []

    def __init__(self, catalog, settings) -> None:
        from symbolic_data.draws import CatalogDraws
        self.draws = CatalogDraws(str(catalog), settings)
        self.max_trials = int(settings.max_trials)

    def attempt(self, problem) -> int:
        row = self.draws.ids.index(problem.eq_id)
        return next(k for k in range(1, self.max_trials + 1)
                    if np.array_equal(self.draws.draw(row, 1, k).problem.x_support, problem.x_support))

    def __call__(self, problem) -> str:
        attempt = self.attempt(problem)
        _ScriptedCheck.judged.append((problem.eq_id, attempt))
        if problem.eq_id == "c" or (problem.eq_id == "a" and attempt == 3):
            return ACCEPTED
        return "symbolic" if problem.eq_id == "b" else "numeric"


def _script(catalog, settings):
    import functools
    _ScriptedCheck.judged = []
    return functools.partial(_ScriptedCheck, str(catalog), settings)


def test_the_first_accepted_attempt_is_kept_and_none_is_flagged(tmp_path):
    draws = pytest.importorskip("symbolic_data.draws")
    unit = {"sample_range": [1.0, 2.0], "sample_type": ["uni", "pos"]}
    catalog = tmp_path / "toy.yaml"
    catalog.write_text(yaml.safe_dump({"metadata": {"name": "toy", "version": 1}, "expressions": {
        "a": {"prepared": "v1 * v2 + 2.5", "vars": {"v1": dict(unit), "v2": dict(unit)}},
        "b": {"prepared": "sin(v1)", "vars": {"v1": dict(unit)}},
        "c": {"prepared": "1.5 * v1", "vars": {"v1": dict(unit)}, "per_run": {"params": {"c1": dict(unit)}, "prepared": "c1 * v1"}},
        "k": {"prepared": "2.5", "vars": {"v1": dict(unit)}}}}))
    settings = draws.DrawsSettings(n_support=16, n_validation=8, max_trials=4, simplipy_engine="acj-4-llm_0.16")
    out = tmp_path / "attempts.json"
    summary = accept_draws([str(catalog)], out, check_factory=_script(catalog, settings), rule=RULE.format(n_restarts=8, time_cap=1000),
                           settings=settings, log=lambda _: None)
    doc = json.loads(out.read_text())
    chosen = doc["catalogs"]["toy"]["attempts"]["1"]
    assert list(chosen) == ["a", "b", "c"]                                       # the constant formula is not checked
    assert chosen["a"] == {"attempt": 3, "formula_inherent": False, "failures": ["numeric", "numeric"], "outcome": "accepted"}
    assert chosen["b"] == {"attempt": 1, "formula_inherent": True, "failures": ["symbolic"] * 4,       # max_trials attempts
                           "outcome": "formula_inherent"}
    assert chosen["c"] == {"attempt": 1, "formula_inherent": False, "failures": [], "outcome": "accepted"}
    assert summary["checked"] == 3 and summary["later_attempt"] == 1 and summary["formula_inherent"] == 1
    assert set(summary["seconds"]["toy"]) == {"a", "b", "c", "k"}
    # symbolic-data renders the attempts it was handed
    manifest = draws.render([str(catalog)], tmp_path / "draws", settings, attempts=str(out), log=lambda _: None)
    records = draws.read_meta(tmp_path / "draws/toy/repeat-1.npz")["problems"]
    assert [(r["attempt"], r["checked"], r["formula_inherent"]) for r in records] == [(3, True, False), (1, True, True),
                                                                                      (1, True, False), (1, False, False)]
    assert manifest["catalogs"]["toy"]["acceptance"]["1"]["formula_inherent"] == ["b"]
    third = draws.CatalogDraws(str(catalog), settings).draw(0, 1, 3).problem
    with np.load(tmp_path / "draws/toy/repeat-1.npz") as data:
        np.testing.assert_array_equal(data["p0__x_support"], third.x_support)


def test_the_oracle_block_comes_from_the_oracle_config():
    block = oracle_adapter_config(ORACLE_CONFIG, n_restarts=1024, seed=7)
    assert block["type"] == "oracle" and block["seed"] == 7 and block["n_restarts"] == 1024
    assert block["simplipy_engine"] == "acj-4-llm_0.16" and "model_path" not in block
    with pytest.raises(ValueError, match="not an oracle config"):
        oracle_adapter_config(ROOT / "configs/evaluation/scaling/flash-ansr-v25.0-T8-3M_srbf.yaml", n_restarts=8, seed=0)


class _NeverCalled:
    def __call__(self, problem) -> str:
        raise AssertionError(f"{problem.eq_id} was judged again")


def test_a_run_resumes_from_its_journal_in_the_middle_of_a_problem(tmp_path):
    draws = pytest.importorskip("symbolic_data.draws")
    unit = {"sample_range": [1.0, 2.0], "sample_type": ["uni", "pos"]}
    catalog = tmp_path / "toy.yaml"
    catalog.write_text(yaml.safe_dump({"metadata": {"name": "toy", "version": 1}, "expressions": {
        "a": {"prepared": "v1 * v2 + 2.5", "vars": {"v1": dict(unit), "v2": dict(unit)}},
        "b": {"prepared": "sin(v1)", "vars": {"v1": dict(unit)}},
        "c": {"prepared": "1.5 * v1", "vars": {"v1": dict(unit)}}}}))
    settings = draws.DrawsSettings(n_support=16, n_validation=8, max_trials=4, simplipy_engine="acj-4-llm_0.16")
    journal, out = tmp_path / "journal.jsonl", tmp_path / "attempts.json"
    kwargs = dict(rule="r", settings=settings, journal=journal, log=lambda _: None)
    accept_draws([str(catalog)], out, check_factory=_script(catalog, settings), **kwargs)
    first = json.loads(out.read_text())
    lines = journal.read_text().splitlines()
    assert len(lines) == 1 + 3 + 4 + 1                                       # one line per attempt: a 3, b 4, c 1
    assert [(e["eq_id"], e["attempt"], e["verdict"]) for e in map(json.loads, lines[1:4])] == [
        ("a", 1, "numeric"), ("a", 2, "numeric"), ("a", 3, ACCEPTED)]
    accept_draws([str(catalog)], tmp_path / "again.json", check_factory=_NeverCalled, **kwargs)   # everything is journaled
    assert json.loads((tmp_path / "again.json").read_text()) == first
    journal.write_text("\n".join(lines[:3]) + "\n" + lines[3][:10])      # stopped while judging a's third attempt
    accept_draws([str(catalog)], tmp_path / "resumed.json", check_factory=_script(catalog, settings), **kwargs)
    assert json.loads((tmp_path / "resumed.json").read_text()) == first
    assert _ScriptedCheck.judged[0] == ("a", 3)                              # a resumes at its third attempt
    assert sorted(_ScriptedCheck.judged) == [("a", 3), ("b", 1), ("b", 2), ("b", 3), ("b", 4), ("c", 1)]
    with pytest.raises(ValueError, match="another rule"):
        accept_draws([str(catalog)], out, check_factory=_NeverCalled, **{**kwargs, "rule": "another"})


def _toy(tmp_path):
    unit = {"sample_range": [1.0, 2.0], "sample_type": ["uni", "pos"]}
    catalog = tmp_path / "toy.yaml"
    catalog.write_text(yaml.safe_dump({"metadata": {"name": "toy", "version": 1}, "expressions": {
        "a": {"prepared": "v1 * v2 + 2.5", "vars": {"v1": dict(unit), "v2": dict(unit)}},
        "b": {"prepared": "sin(v1)", "vars": {"v1": dict(unit)}},
        "c": {"prepared": "1.5 * v1", "vars": {"v1": dict(unit)}},
        "d": {"prepared": "v1 / 2.5", "vars": {"v1": dict(unit)}}}}))
    return catalog


def test_shards_are_independent_runs_whose_journals_merge_into_the_whole_document(tmp_path):
    draws = pytest.importorskip("symbolic_data.draws")
    catalog = _toy(tmp_path)
    settings = draws.DrawsSettings(n_support=16, n_validation=8, max_trials=4, simplipy_engine="acj-4-llm_0.16")
    kwargs = dict(rule="r", settings=settings, log=lambda _: None)
    accept_draws([str(catalog)], tmp_path / "whole.json", check_factory=_script(catalog, settings), **kwargs)
    for k in range(3):
        accept_draws([str(catalog)], tmp_path / f"shard{k}.json", check_factory=_script(catalog, settings),
                     journal=tmp_path / f"j{k}.jsonl", shard=(k, 3), **kwargs)
    shard0 = json.loads((tmp_path / "shard0.json").read_text())["catalogs"]["toy"]["attempts"]["1"]
    assert list(shard0) == ["a", "d"]                                  # tasks 0 and 3 of the plan
    journals = [tmp_path / f"j{k}.jsonl" for k in range(3)]
    summary = merge_journals([str(catalog)], tmp_path / "merged.json", journals, **{k: v for k, v in kwargs.items() if k != "log"})
    assert json.loads((tmp_path / "merged.json").read_text()) == json.loads((tmp_path / "whole.json").read_text())
    assert summary["problems"] == 4 and summary["checked"] == 4
    with pytest.raises(ValueError, match="1 of 4 problems are not finished in any journal"):
        merge_journals([str(catalog)], tmp_path / "x.json", journals[:2], rule="r", settings=settings)
    with pytest.raises(ValueError, match="another rule"):
        merge_journals([str(catalog)], tmp_path / "x.json", journals, rule="another", settings=settings)
    with pytest.raises(ValueError, match="another shard"):          # a shard's journal resumes only that shard
        accept_draws([str(catalog)], tmp_path / "x.json", check_factory=_NeverCalled, journal=journals[0], shard=(1, 3),
                     **kwargs)


def test_longest_first_orders_the_plan_by_an_earlier_runs_seconds_before_it_is_sharded(tmp_path):
    """Shards take every N-th problem of the ordered plan: longest first, a problem without a time first of all, ties in
    the plan's order. The order goes into the journal header, a journal resumes only under it, and the shards merge
    into the document of a run in the plan's own order."""
    draws = pytest.importorskip("symbolic_data.draws")
    catalog = _toy(tmp_path)
    settings = draws.DrawsSettings(n_support=16, n_validation=8, max_trials=4, simplipy_engine="acj-4-llm_0.16")
    kwargs = dict(rule="r", settings=settings, log=lambda _: None)
    accept_draws([str(catalog)], tmp_path / "whole.json", check_factory=_script(catalog, settings),
                 journal=tmp_path / "whole.jsonl", **kwargs)
    lines = (tmp_path / "whole.jsonl").read_text().splitlines()
    seconds = journal_seconds([tmp_path / "whole.jsonl"])
    a = [json.loads(line) for line in lines[1:] if json.loads(line)["eq_id"] == "a"]
    assert set(seconds) == {("toy", eq_id, 1) for eq_id in "abcd"} and len(a) == 3
    assert seconds[("toy", "a", 1)] == pytest.approx(sum(entry["timing"]["seconds"] for entry in a))
    (tmp_path / "twice.jsonl").write_text("\n".join(lines + lines[1:2]) + "\n")     # an attempt journaled twice
    assert journal_seconds([tmp_path / "twice.jsonl"]) == seconds
    assert "plan_order" not in json.loads(lines[0])                     # the plan's own order: the header of old

    times = {("toy", "d", 1): 9.0, ("toy", "b", 1): 5.0, ("toy", "a", 1): 1.0}    # c has no time: it goes first
    judged = []
    for k in range(2):
        accept_draws([str(catalog)], tmp_path / f"s{k}.json", check_factory=_script(catalog, settings),
                     journal=tmp_path / f"j{k}.jsonl", shard=(k, 2), longest_first=times, **kwargs)
        judged.append([eq_id for eq_id, attempt in _ScriptedCheck.judged if attempt == 1])
    assert judged == [["c", "b"], ["d", "a"]]                            # the order c, d, b, a, then every 2nd
    headers = [json.loads((tmp_path / f"j{k}.jsonl").read_text().splitlines()[0]) for k in range(2)]
    assert headers[0]["plan_order"] == headers[1]["plan_order"]
    assert headers[0]["plan_order"].startswith("longest-first:")
    merge_journals([str(catalog)], tmp_path / "merged.json", [tmp_path / "j0.jsonl", tmp_path / "j1.jsonl"],
                   rule="r", settings=settings)
    assert json.loads((tmp_path / "merged.json").read_text()) == json.loads((tmp_path / "whole.json").read_text())
    accept_draws([str(catalog)], tmp_path / "again.json", check_factory=_NeverCalled, journal=tmp_path / "j0.jsonl",
                 shard=(0, 2), longest_first=times, **kwargs)               # the same order resumes: all journaled
    for other in ({("toy", "a", 1): 9.0}, None):                       # under another order shard 0 holds others
        with pytest.raises(ValueError, match="another plan order"):
            accept_draws([str(catalog)], tmp_path / "x.json", check_factory=_NeverCalled,
                         journal=tmp_path / "j0.jsonl", shard=(0, 2), longest_first=other, **kwargs)


def _journal_lines_but_timing(paths) -> list[dict]:
    """Every attempt line of the journals without its seconds and CPU seconds, in problem and attempt order."""
    entries = []
    for path in paths:
        for line in Path(path).read_text().splitlines()[1:]:
            entry = json.loads(line)
            entry["timing"] = {key: value for key, value in entry["timing"].items() if key not in ("seconds", "cpu_seconds")}
            entries.append(entry)
    return sorted(entries, key=lambda e: (e["catalog"], e["eq_id"], e["repeat"], e["attempt"]))


def test_the_layout_changes_no_attempt_of_the_real_oracle(tmp_path):
    """srbf's oracle and judge on two layouts of one plan: in the plan's order in one process, and longest first (by the
    first run's seconds) in two shards of two worker processes each. Every journal line is the same but for its
    seconds and CPU seconds (verdicts, restarts, the evidence with every refit the judge read), and so is the
    document. No attempt reaches the cap, the one part of a verdict that does not repeat."""
    draws = pytest.importorskip("symbolic_data.draws")
    import functools

    config = tmp_path / "oracle.yaml"
    config.write_text(yaml.safe_dump({"experiments": {"toy": {
        "data_source": {"catalog": "toy", "sampling": {"n_support": 16, "n_validation": 8, "problems_per_expression": 1}},
        "model_adapter": {"type": "oracle", "config_provenance": "author_blessed", "simplipy_engine": "acj-4-llm_0.16",
                          "ranking": {"mode": "mdl"}, "n_restarts": 8},
        "runner": {"output": str(tmp_path / "out.pkl")}}}}))
    unit = {"sample_range": [1.0, 2.0], "sample_type": ["uni", "pos"]}
    catalog = tmp_path / "toy.yaml"
    catalog.write_text(yaml.safe_dump({"metadata": {"name": "toy", "version": 1}, "expressions": {
        "a": {"prepared": "v1 * v2 + 2.5", "vars": {"v1": dict(unit), "v2": dict(unit)}},
        "b": {"prepared": "sin(v1)", "vars": {"v1": dict(unit)}},
        "c": {"prepared": "1.5 * v1", "vars": {"v1": dict(unit)}},
        "d": {"prepared": "v1 / 2.5", "vars": {"v1": dict(unit)}},
        "e": {"prepared": "exp(0.7 * v1) - v2 ** 2", "vars": {"v1": dict(unit), "v2": dict(unit)}},
        "s": {"prepared": "1 - exp(-1000 * v1)", "vars": {"v1": dict(unit)}}}}))     # a constant target: 3 attempts
    settings = draws.DrawsSettings(n_support=32, n_validation=16, max_trials=3, simplipy_engine="acj-4-llm_0.16")
    factory = functools.partial(oracle_check, str(config), 16, 0, "acj-4-llm_0.16")
    kwargs = dict(check_factory=factory, rule=RULE.format(n_restarts=16, time_cap=1000), settings=settings,
                  log=lambda _: None)
    accept_draws([str(catalog)], tmp_path / "plain.json", journal=tmp_path / "plain.jsonl", **kwargs)
    times = journal_seconds([tmp_path / "plain.jsonl"])
    journals = [tmp_path / f"j{k}.jsonl" for k in range(2)]
    for k in range(2):
        accept_draws([str(catalog)], tmp_path / f"s{k}.json", journal=journals[k], shard=(k, 2), jobs=2,
                     longest_first=times, **kwargs)
    plain, laid_out = _journal_lines_but_timing([tmp_path / "plain.jsonl"]), _journal_lines_but_timing(journals)
    assert plain == laid_out
    assert [(e["eq_id"], e["attempt"], e["verdict"]) for e in plain if e["eq_id"] == "s"] == [
        ("s", 1, "fvu_undefined"), ("s", 2, "fvu_undefined"), ("s", 3, "fvu_undefined")]
    assert sum(1 for e in plain if e["verdict"] == ACCEPTED) == 5 and TIME not in {e["verdict"] for e in plain}
    assert all(e["evidence"]["recoveries"] for e in plain if e["verdict"] == ACCEPTED)   # the refits are compared too
    merge_journals([str(catalog)], tmp_path / "merged.json", journals, rule=kwargs["rule"], settings=settings)
    assert json.loads((tmp_path / "merged.json").read_text()) == json.loads((tmp_path / "plain.json").read_text())


def test_worker_processes_judge_attempt_by_attempt_and_leave_nothing_behind(tmp_path):
    """With workers, each attempt is a task and a problem's next attempt is queued when its last one comes back: the
    document and the journal hold what a serial run writes, and the workers are gone afterwards."""
    draws = pytest.importorskip("symbolic_data.draws")
    catalog = _toy(tmp_path)
    settings = draws.DrawsSettings(n_support=16, n_validation=8, max_trials=4, simplipy_engine="acj-4-llm_0.16")
    kwargs = dict(rule="r", settings=settings, log=lambda _: None)
    accept_draws([str(catalog)], tmp_path / "serial.json", check_factory=_script(catalog, settings), **kwargs)
    before = _children()
    accept_draws([str(catalog)], tmp_path / "pool.json", check_factory=_script(catalog, settings), jobs=2,
                 journal=tmp_path / "pool.jsonl", **kwargs)
    assert json.loads((tmp_path / "pool.json").read_text()) == json.loads((tmp_path / "serial.json").read_text())
    attempts = [json.loads(line) for line in (tmp_path / "pool.jsonl").read_text().splitlines()[1:]]
    assert sorted((e["eq_id"], e["attempt"]) for e in attempts) == sorted(
        [("a", k) for k in (1, 2, 3)] + [("b", k) for k in range(1, 5)] + [("c", 1)] + [("d", k) for k in range(1, 5)])
    assert _children() == before


def test_a_journal_cut_mid_line_is_repaired_before_it_grows(tmp_path):
    draws = pytest.importorskip("symbolic_data.draws")
    catalog = _toy(tmp_path)
    settings = draws.DrawsSettings(n_support=16, n_validation=8, max_trials=4, simplipy_engine="acj-4-llm_0.16")
    journal = tmp_path / "journal.jsonl"
    kwargs = dict(rule="r", settings=settings, journal=journal, log=lambda _: None)
    accept_draws([str(catalog)], tmp_path / "first.json", check_factory=_script(catalog, settings), **kwargs)
    lines = journal.read_text().splitlines()
    journal.write_text("\n".join(lines[:3]) + "\n" + lines[3][:12])          # stopped while writing the third attempt
    accept_draws([str(catalog)], tmp_path / "again.json", check_factory=_script(catalog, settings), **kwargs)
    again = journal.read_text().splitlines()
    assert len(again) == len(lines) and all(json.loads(line) for line in again)   # every attempt once, every line whole
    assert json.loads((tmp_path / "again.json").read_text()) == json.loads((tmp_path / "first.json").read_text())


def _profiling_clock() -> tuple[int, float] | None:
    """The calling process's profiling CPU clock, the clock ITIMER_PROF counts (user + system time, sampled at every
    tick; Linux's clock id for a process's CPUCLOCK_PROF, pid 0 meaning the caller), and its resolution, one tick.
    None where it cannot be read."""
    clock = (~0 << 3) | 0
    try:
        time.clock_gettime(clock)
        return clock, time.clock_getres(clock)
    except (OSError, AttributeError):
        return None


#: Where the profiling clock cannot be read, how far below the cap time.process_time may stop: 20 ms. On a loaded
#: 1000 Hz machine the profiling clock ran up to 14 ms ahead of process_time at a 1 s cap (2026-11-27), while it read
#: the cap plus one tick every time.
PROCESS_TIME_MARGIN = 0.02


def _cap_clock() -> tuple[callable, float]:
    """The clock to read a cap's floor on, and how far below the cap it may stop: the profiling clock with one tick of
    tolerance, else process_time with PROCESS_TIME_MARGIN."""
    prof = _profiling_clock()
    if prof is None:
        return time.process_time, PROCESS_TIME_MARGIN
    return (lambda: time.clock_gettime(prof[0])), prof[1]


class _SlowFirstAttempt(OracleCheck):
    """An oracle check whose first attempt would burn CPU far past its cap and whose later attempts pass at once.
    ``capped`` receives, for every attempt that reaches the cap, the CPU time the whole capped call ran on the clock
    the cap counts (:func:`_cap_clock`); the cap covers all of ``_check``, so a first call that loads the catalog may
    reach it before the loop below starts. ``engine`` is the judge's loaded engine, named as the draws' engine, as
    :func:`oracle_check` builds a check: the worker draws the catalog with it instead of loading one of its own inside
    the first attempt's timing (:func:`test_an_attempts_journal_timing_leaves_out_the_catalogs_setup`)."""

    def __init__(self, catalog, settings, time_cap, capped: list[float], engine=None) -> None:
        super().__init__(adapter=None, judge_engine=engine, time_cap=time_cap,
                         engine_name=None if engine is None else settings.simplipy_engine)
        self.script = _ScriptedCheck(catalog, settings)
        self.capped = capped

    def evidence(self, problem, *, checked: bool = True) -> None:
        return None                                  # it judges no restart: nothing for a re-check

    def __call__(self, problem) -> str:
        clock, _ = _cap_clock()
        started = clock()
        verdict = super().__call__(problem)
        if verdict == TIME:
            self.capped.append(clock() - started)
        return verdict

    def _check(self, problem) -> str:
        if self.script.attempt(problem) == 1:
            stop = time.process_time() + 60
            while time.process_time() < stop:       # pure Python: the cap's signal lands between two bytecodes
                pass
            raise AssertionError("the cap did not fire")
        return ACCEPTED


def _children() -> tuple[int, int]:
    """Python threads and child processes of this process."""
    import multiprocessing
    import threading
    return threading.active_count(), len(multiprocessing.active_children())


def test_an_attempt_that_reaches_the_cap_fails_with_time_and_the_next_one_runs(tmp_path, engine):
    import functools
    import signal

    draws = pytest.importorskip("symbolic_data.draws")
    catalog = _toy(tmp_path)
    settings = draws.DrawsSettings(n_support=16, n_validation=8, max_trials=4, simplipy_engine="acj-4-llm_0.16")
    before, handler = _children(), signal.getsignal(signal.SIGPROF)
    journal = tmp_path / "journal.jsonl"
    capped: list[float] = []
    summary = accept_draws([str(catalog)], tmp_path / "attempts.json", rule="r", settings=settings, journal=journal,
                           check_factory=functools.partial(_SlowFirstAttempt, str(catalog), settings, 0.3, capped, engine),
                           log=lambda _: None)
    chosen = json.loads((tmp_path / "attempts.json").read_text())["catalogs"]["toy"]["attempts"]["1"]
    assert all(c == {"attempt": 2, "formula_inherent": False, "failures": [TIME], "outcome": "accepted"} for c in chosen.values())
    assert summary["time"] == 4
    # the cap stops an attempt once the profiling clock reaches it; that clock samples whole ticks and runs ahead of
    # process_time under load, so the floor is read on it, with one tick of tolerance (its resolution)
    _, slack = _cap_clock()
    assert len(capped) == 4 and all(0.3 - slack <= c < 1 for c in capped)
    # the journal records process_time, which may stop up to PROCESS_TIME_MARGIN short of the cap; the worker draws the
    # catalog with the check's engine, so the first attempt carries no engine load either (0.31 s, against 4.2 s with an
    # engine of its own: test_an_attempts_journal_timing_leaves_out_the_catalogs_setup)
    first = [json.loads(line) for line in journal.read_text().splitlines()[1:] if json.loads(line)["attempt"] == 1]
    assert all(e["verdict"] == TIME and 0.3 - PROCESS_TIME_MARGIN <= e["timing"]["cpu_seconds"] < 1 for e in first)
    # nothing left behind: no thread, no process, the profiling timer off and the previous handler back
    assert _children() == before
    assert signal.getitimer(signal.ITIMER_PROF) == (0.0, 0.0) and signal.getsignal(signal.SIGPROF) == handler


class _AcceptAtOnce:
    """A check that accepts every attempt at once and names no engine: the worker draws the catalog with an engine of
    its own, loaded for the catalog's first attempt."""

    def __call__(self, problem) -> str:
        return ACCEPTED


@pytest.mark.xfail(strict=True, reason=(
    "judge_attempt starts an attempt's clock before the worker builds the catalog's draws (_catalog), so the first "
    "attempt of each catalog in a worker carries the catalog's setup: 3.7-4.5 CPU s here (CatalogDraws loading its own "
    "engine), 167 CPU s for erbench-syneq (15,903 problems) with the judge's engine shared (2026-12-07). Verdicts are "
    "unaffected: the cap wraps the check alone. To be fixed in the next version (setup before the clock)."))
def test_an_attempts_journal_timing_leaves_out_the_catalogs_setup(tmp_path):
    draws = pytest.importorskip("symbolic_data.draws")
    catalog = _toy(tmp_path)
    settings = draws.DrawsSettings(n_support=16, n_validation=8, max_trials=4, simplipy_engine="acj-4-llm_0.16")
    journal = tmp_path / "journal.jsonl"
    accept_draws([str(catalog)], tmp_path / "attempts.json", rule="r", settings=settings, journal=journal,
                 check_factory=_AcceptAtOnce, log=lambda _: None)
    attempts = [json.loads(line) for line in journal.read_text().splitlines()[1:]]
    # an attempt is one draw and one check that accepts at once: milliseconds, the catalog's first included
    assert len(attempts) == 4 and all(e["timing"]["cpu_seconds"] < 0.1 for e in attempts)


def test_the_cap_abandons_the_oracle_in_the_middle_of_its_restarts(engine):
    import signal

    check = OracleCheck(_oracle(engine, n_restarts=10 ** 6), engine, time_cap=1.0)
    unrecoverable = _problem(f=lambda x: 2 * x + 0.3 * np.sin(5 * x))       # would run a million restarts
    assert check(unrecoverable) == TIME                                      # warm: the engine's own pools exist now
    before, tasks = _children(), len(os.listdir("/proc/self/task"))
    clock, slack = _cap_clock()
    started, cap_started = time.process_time(), clock()
    verdict = check(unrecoverable)
    spent, capped = time.process_time() - started, clock() - cap_started
    # the cap stops the attempt once the profiling clock reaches it; that clock samples whole ticks and runs ahead of
    # process_time under load, so the floor is read on it, with one tick of tolerance (its resolution)
    assert verdict == TIME and 1.0 - slack <= capped and spent < 6 and 0 < check.spent < 10 ** 6
    assert _children() == before and len(os.listdir("/proc/self/task")) == tasks
    assert signal.getitimer(signal.ITIMER_PROF) == (0.0, 0.0)
    assert check(_problem()) == ACCEPTED                                     # the next attempt runs as usual


def test_the_cap_needs_the_main_thread():
    import threading

    errors = []

    def run():
        try:
            with cpu_time_cap(1.0):
                pass
        except RuntimeError as exc:
            errors.append(str(exc))

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    assert errors and "main thread" in errors[0]


def test_the_oracle_check_runs_from_the_oracle_config_and_counts_its_restarts(tmp_path):
    draws = pytest.importorskip("symbolic_data.draws")
    import functools

    config = tmp_path / "oracle.yaml"
    config.write_text(yaml.safe_dump({"experiments": {"toy": {
        "data_source": {"catalog": "toy", "sampling": {"n_support": 16, "n_validation": 8, "problems_per_expression": 1}},
        "model_adapter": {"type": "oracle", "config_provenance": "author_blessed", "simplipy_engine": "acj-4-llm_0.16",
                          "ranking": {"mode": "mdl"}, "n_restarts": 8},
        "runner": {"output": str(tmp_path / "out.pkl")}}}}))
    catalog = _toy(tmp_path)
    settings = draws.DrawsSettings(n_support=32, n_validation=16, max_trials=2, simplipy_engine="acj-4-llm_0.16")
    factory = functools.partial(oracle_check, str(config), 16, 0, "acj-4-llm_0.16")
    summary = accept_draws([str(catalog)], tmp_path / "attempts.json", check_factory=factory, rule=RULE.format(n_restarts=16, time_cap=1000),
                           settings=settings, log=lambda _: None)
    chosen = json.loads((tmp_path / "attempts.json").read_text())["catalogs"]["toy"]["attempts"]["1"]
    assert {eq_id: c["attempt"] for eq_id, c in chosen.items()} == {"a": 1, "b": 1, "c": 1, "d": 1}
    assert all(not c["formula_inherent"] for c in chosen.values())
    assert all(1 <= summary["seconds"]["toy"][eq_id]["restarts"] <= 16 for eq_id in chosen)


# ------------------------------------------------------------------------------------------------ outcomes
def _attempts(*verdicts):
    return {k: {"verdict": v} for k, v in enumerate(verdicts, start=1)}


def test_a_problem_is_accepted_or_formula_inherent():
    """No accepted attempt: the problem keeps attempt 1, flagged formula_inherent, whatever its attempts failed, (a)
    included; the failures say why. A formula-inherent problem's attempt 1 may have failed (a) (it is kept as before)."""
    assert problem_choice(_attempts("not_finite", ACCEPTED), 3)[1] == {
        "attempt": 2, "formula_inherent": False, "failures": ["not_finite"], "outcome": "accepted"}
    assert problem_choice(_attempts("not_finite", "numeric", "symbolic"), 3)[1] == {
        "attempt": 1, "formula_inherent": True, "failures": ["not_finite", "numeric", "symbolic"], "outcome": "formula_inherent"}
    assert problem_choice(_attempts(TIME, TIME), 2)[1]["outcome"] == "formula_inherent"
    assert problem_choice(_attempts("placeholder", "not_finite", "fvu_undefined"), 3)[1] == {
        "attempt": 1, "formula_inherent": True, "failures": ["placeholder", "not_finite", "fvu_undefined"],
        "outcome": "formula_inherent"}
    assert problem_choice(_attempts(None), 3) == (True, None, 1)                               # not checked: no outcome
    # a document written before the field: the outcome is derived from the flag
    assert [choice_outcome({k: v for k, v in problem_choice(_attempts(*v), 3)[1].items() if k != "outcome"}) for v in (
        (ACCEPTED,), ("numeric", "not_finite", "fvu_undefined"), ("not_finite",) * 3)] == [
        "accepted", "formula_inherent", "formula_inherent"]


class _VarianceCheck:
    """The FVU part of check (a) alone: an attempt whose targets are the same number on every point of a split fails
    it, any other attempt is accepted."""

    def __call__(self, problem) -> str:
        from srbf.metrics.numeric import target_has_no_variance
        if target_has_no_variance(problem.y_support) or target_has_no_variance(problem.y_validation):
            return "fvu_undefined"
        return ACCEPTED


def test_a_problem_whose_attempts_all_fail_a_is_kept_formula_inherent_with_attempt_1(tmp_path):
    """Ruling of 2026-12-05: a constant target is "a problem of the evaluation metric, not the problem itself". A
    problem whose targets are the same number on every attempt (1 - exp(-1000 v1) is 1 in float64 on [1, 2]) fails (a)
    on every attempt, keeps attempt 1 flagged formula_inherent like any problem without an accepted attempt, and is
    rendered with it: nothing drops it."""
    draws = pytest.importorskip("symbolic_data.draws")
    unit = {"sample_range": [1.0, 2.0], "sample_type": ["uni", "pos"]}
    catalog = tmp_path / "toy.yaml"
    catalog.write_text(yaml.safe_dump({"metadata": {"name": "toy", "version": 1}, "expressions": {
        "s": {"prepared": "1 - exp(-1000 * v1)", "vars": {"v1": dict(unit)}},
        "c": {"prepared": "1.5 * v1", "vars": {"v1": dict(unit)}}}}))
    settings = draws.DrawsSettings(n_support=16, n_validation=8, max_trials=3, simplipy_engine="acj-4-llm_0.16")
    out = tmp_path / "attempts.json"
    summary = accept_draws([str(catalog)], out, check_factory=_VarianceCheck, rule="r", settings=settings,
                           log=lambda _: None)
    chosen = json.loads(out.read_text())["catalogs"]["toy"]["attempts"]["1"]
    assert chosen["s"] == {"attempt": 1, "formula_inherent": True, "failures": ["fvu_undefined"] * 3,
                           "outcome": "formula_inherent"}
    assert chosen["c"] == {"attempt": 1, "formula_inherent": False, "failures": [], "outcome": "accepted"}
    assert summary["formula_inherent"] == 1 and "unusable" not in summary
    manifest = draws.render([str(catalog)], tmp_path / "draws", settings, attempts=str(out), log=lambda _: None)
    records = draws.read_meta(tmp_path / "draws/toy/repeat-1.npz")["problems"]
    assert {r["eq_id"]: (r["attempt"], r["checked"], r["formula_inherent"]) for r in records} == {
        "s": (1, True, True), "c": (1, True, False)}
    assert manifest["catalogs"]["toy"]["acceptance"]["1"]["formula_inherent"] == ["s"]
    i = [r["eq_id"] for r in records].index("s")                    # the archive keys problems by position
    with np.load(tmp_path / "draws/toy/repeat-1.npz") as data:
        assert np.all(data[f"p{i}__y_support"] == 1.0) and np.all(data[f"p{i}__y_validation"] == 1.0)


def test_a_check_without_evidence_writes_the_journal_lines_it_always_wrote(tmp_path):
    """A check that gives no evidence (the scripted one; any check without ``evidence``) journals exactly the keys it
    journaled before, and a journal whose lines hold no evidence resumes and merges as before."""
    draws = pytest.importorskip("symbolic_data.draws")
    catalog = _toy(tmp_path)
    settings = draws.DrawsSettings(n_support=16, n_validation=8, max_trials=4, simplipy_engine="acj-4-llm_0.16")
    journal = tmp_path / "journal.jsonl"
    kwargs = dict(rule="r", settings=settings, log=lambda _: None)
    accept_draws([str(catalog)], tmp_path / "first.json", check_factory=_script(catalog, settings), journal=journal, **kwargs)
    lines = [json.loads(line) for line in journal.read_text().splitlines()[1:]]
    assert all(set(e) == {"catalog", "eq_id", "repeat", "attempt", "verdict", "timing"} for e in lines)
    assert set(json.loads(journal.read_text().splitlines()[0])) == {"journal", "settings", "repeats", "rule", "catalogs", "problems"}
    merge_journals([str(catalog)], tmp_path / "merged.json", [journal], rule="r", settings=settings)
    assert json.loads((tmp_path / "merged.json").read_text()) == json.loads((tmp_path / "first.json").read_text())
