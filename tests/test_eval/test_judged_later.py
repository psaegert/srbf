"""``runner.judge_candidates: false``: a run stores its candidates unjudged, and ``srbf rejudge`` judges them once it is over,
with the values that the method's own prediction gives for them in a process of its own (a worker's ``stored``)."""
import dataclasses
import errno
import json
import os
import pickle
import shutil
import signal
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest
import yaml
from simplipy import SimpliPyEngine

import srbf.subprocess_adapter
import srbf.table
from srbf import candidates
from srbf import config as run_config
from srbf.__main__ import main
from srbf.benchmark import Benchmark, check_judge_candidates_setting
from srbf.candidates import (LOG_MAGIC, STATUS_JUDGED, STATUS_NO_PREDICTION, STATUS_WAITING, CandidateLog, DamagedLog, Judgement,
                             StoreInUse, Waiting, _scan, _whole, candidate_store_path, iter_candidates, load_candidates, read_manifests,
                             rejudge_candidates, waiting_problems)
from srbf.config import build_model_adapter
from srbf.core import EvaluationSample
from srbf.metrics.numeric import fvu
from srbf.process_death import WorkerStopped
from srbf.result_checks import file_facts, waiting_message

ENGINE = "acj-4-llm_0.15"

# The answer is the second of three candidates. The method's values are those of its formula plus 1. The name of the problem
# says what happens, once the run is over, with its third candidate.
WORKER = '''
    import os, signal, time

    CALLS = []

    def _of(form, shift=0.0):
        a, b, c, how = form.split()

        def predict(points):
            if how == "raises":
                raise ValueError("complex values")
            if how == "dies":
                os._exit(7)
            if how == "stopped":
                os.kill(os.getpid(), signal.SIGTERM)
            if how == "hangs":
                time.sleep(3600)
            return [float(a) * p + float(b) * q + float(c) + 1.0 + shift for p, q in points]

        return predict

    def stored(options):
        with open(options["log"], "a") as file:
            file.write("started %d\\n" % os.getpid())
        limit = time.monotonic() + 120
        while options.get("processes", 1) > open(options["log"]).read().count("started") and time.monotonic() < limit:
            time.sleep(0.05)                                   # each of them has work left when the last one is up
        while options.get("hold") and os.path.exists(options["hold"]) and time.monotonic() < limit:
            time.sleep(0.05)

        def of_form(form):
            with open(options["log"], "a") as file:
                file.write(form + "\\n")
            return _of(form, options.get("shift", 0.0))

        return of_form

    def fit(x, y, *, x_val, variables, meta, options, state):
        lines = [(1.0, 0.0, 0.0), (2.0, -0.5, 1.0), (1.5, 0.25, 0.5)]
        forms = ["%r %r %r fine" % line for line in lines]
        calls = [_of(form) for form in forms]
        if options.get("later"):
            forms[2] = forms[2].replace("fine", meta["eq_id"].split()[0])

        def predict(candidate, points):
            CALLS.append(candidate)
            if candidate is None and len(points) in options.get("answer_fails_on", []):
                raise ValueError("no values for %d points" % len(points))
            return calls[1 if candidate is None else candidate](points)

        texts = ["%r*%s + %r*%s + %r" % (a, variables[0], b, variables[1], c) for a, b, c in lines]
        return {"expression": texts[1], "candidates": texts, "candidate_extras": {"form": forms}, "predict": predict,
                "extra": {"calls_before": len(CALLS)}}
'''
FORMULAS = [(1.0, 0.0, 0.0), (2.0, -0.5, 1.0), (1.5, 0.25, 0.5)]


@pytest.fixture(scope="module")
def engine():
    return SimpliPyEngine.load(ENGINE, install=True)


def _sample(row, name):
    rng = np.random.default_rng(row)
    x, x_val = rng.uniform(-2.0, 2.0, size=(24, 2)), rng.uniform(-2.0, 2.0, size=(10, 2))
    y, y_val = ((points[:, 0] * points[:, 1]).reshape(-1, 1) for points in (x, x_val))
    return EvaluationSample(x_support=x, y_support=y, x_validation=x_val, y_validation=y_val,
                            metadata={"eq_id": name, "variables": ["x1", "x2"], "skeleton": ["*", "x1", "x2"], "eval_row_index": row,
                                      "x": x, "y": y, "x_val": x_val, "y_val": y_val})


@pytest.fixture
def run(tmp_path, monkeypatch):
    """``run(names, later)`` runs the worker over one problem for each of ``names``; returns the result file."""
    def start(names, later=True, worker=WORKER, **options):
        class Source:
            def __iter__(self):
                return (_sample(row, name) for row, name in enumerate(names))

            def size_hint(self):
                return len(names)

        monkeypatch.setattr(run_config, "build_catalog_source", lambda *args, **kwargs: Source())
        folder = tmp_path / ("later" if later else "at once")
        folder.mkdir()
        (folder / "worker.py").write_text(textwrap.dedent(worker))
        out = folder / "choices_000001.pkl"
        Benchmark.from_config({"run": {
            "data_source": {"catalog": "toy", "sampling": {"n_support": 24}},
            "model_adapter": {"type": "subprocess", "worker": str(folder / "worker.py"), "simplipy_engine": ENGINE,
                              "config_provenance": "harness_tuned", "options": {"log": str(folder / "log"), "later": later, **options}},
            "runner": {"output": str(out), "judge_candidates": not later, "save_every": 1}}}).run(verbose=False, progress=False)
        return out

    return start


def _predictor(out):
    return build_model_adapter(run_config.load_existing_meta(str(out))["run"]["settings"]["model_adapter"]).stored_predictor()


def _asked(out):
    """What the processes that predict after the run were asked for."""
    return [line for line in (out.parent / "log").read_text().splitlines() if not line.startswith("started")]


def _expected(row, place):
    a, b, c = FORMULAS[place]
    sample = _sample(row, "")
    return fvu(sample.y_validation, a * sample.x_validation[:, 0] + b * sample.x_validation[:, 1] + c + 1.0)


def _same(one, other):
    for field in dataclasses.fields(one):
        if field.name not in ("header", "columns"):
            np.testing.assert_array_equal(getattr(one, field.name), getattr(other, field.name), err_msg=field.name)
    assert one.expressions == other.expressions and one.prefixes == other.prefixes and one.extras == other.extras
    assert one.reasons == other.reasons and one.formula_reasons == other.formula_reasons and one.predicted == other.predicted
    assert {key: value for key, value in one.meta.items() if key != "judge_time"} == \
        {key: value for key, value in other.meta.items() if key != "judge_time"}


def test_candidates_judged_after_the_run_are_stored_as_a_run_that_judges_stores_them(run, engine, capsys):
    names = ["fine a", "fine b", "fine c"]
    at_once, later = run(names, later=False), run(names)
    stored = list(iter_candidates(later, waiting=True))
    assert [c.status.tolist() for c in stored] == [[STATUS_WAITING] * 3] * 3 and waiting_problems(later) == 3
    assert not (later.parent / "log").exists() and all(np.isnan(c.fvu_val).all() and np.isnan(c.bits).all() for c in stored)
    main(["rejudge", str(later)])
    said = capsys.readouterr().out
    assert "3 of 3 answers have the values the run scored them by when the method predicts with their stored form\n" in said
    assert "judged the candidates of 3 problem(s)" in said and waiting_problems(later) == 0
    first, second = load_candidates(at_once), load_candidates(later)
    assert list(first) == list(second) == [0, 1, 2]
    for row in first:
        _same(first[row], second[row])
        assert second[row].own.all() and second[row].fvu_val.tolist() == [_expected(row, place) for place in range(3)]
        assert second[row].current and second[row].header["environment"] == first[row].header["environment"]
    assert read_manifests(later)["choices_000001"]["problems"] == 3
    # the answers were scored in the run, by the same call, and nothing else was asked for there
    rows = [run_config.load_existing_results(str(out)) for out in (at_once, later)]
    for column in ("support_fvu", "validation_fvu", "formula_fvu_val", "scored_values", "y_pred_val", "predicted_expression"):
        np.testing.assert_equal(rows[0][column], rows[1][column])
    assert rows[1]["scored_values"] == ["own"] * 3 and rows[1]["validation_fvu"] == [_expected(row, 1) for row in range(3)]
    assert [found["calls_before"] for found in rows] == [[0, 6, 12], [0, 2, 4]]
    assert not list(later.parent.glob("**/*.judging"))


@pytest.mark.parametrize("points", [[24], [10], [24, 10]], ids=["fitting points", "new points", "both"])
def test_an_answer_without_values_is_stored_alike_in_the_run_and_after_it(run, points):
    """The row has a NaN at every point where the call gave nothing. In the store such an FVU is NaN, not infinite."""
    at_once, later = run(["fine"], later=False, answer_fails_on=points), run(["fine"], answer_fails_on=points)
    main(["rejudge", str(later)])
    first, second = load_candidates(at_once)[0], load_candidates(later)[0]
    _same(first, second)
    assert second.status.tolist() == [STATUS_JUDGED, STATUS_NO_PREDICTION, STATUS_JUDGED] and second.predicted == 1
    # a call that fails on the fitting points is not made on the new ones
    assert np.isnan(second.fvu_fit[1]) == (24 in points) and np.isnan(second.fvu_val[1]) and np.isfinite(second.formula_fvu_val).all()


def test_two_processes_share_the_problems(run, capsys):
    names = [f"fine {k}" for k in range(5)]
    at_once, later = run(names, later=False), run(names, processes=2)
    main(["rejudge", str(later), "--workers", "2"])
    assert "5 of 5 answers have the values" in capsys.readouterr().out
    first, second = load_candidates(at_once), load_candidates(later)
    assert list(second) == list(range(5))
    for row in first:
        _same(first[row], second[row])
    assert sorted(_asked(later)) == sorted(_asked(later)[:3] * 5)
    assert len({line for line in (later.parent / "log").read_text().splitlines() if line.startswith("started")}) == 2


def test_what_is_not_judged_yet_is_read_by_nobody(run, engine):
    out = run(["fine"])
    for read in (load_candidates, lambda path: list(iter_candidates(path))):
        with pytest.raises(Waiting, match="srbf rejudge"):
            read(out)
    message = waiting_message({**file_facts([str(out)]), str(out.parent / "none.pkl"): {"problems": [0]}})
    assert f"{candidate_store_path(out)}: 1 problem(s)" in message and "srbf rejudge" in message
    with pytest.raises(ValueError, match="wait for the values of the method's own prediction"):
        rejudge_candidates(out, engine=engine)                         # without the method there are no values
    assert waiting_problems(out) == 1
    main(["rejudge", str(out)])
    assert waiting_message(file_facts([str(out)])) is None and len(load_candidates(out)) == 1


def _table(out, elsewhere):
    """``srbf table`` over the run in ``out``, with every switch that lets something through."""
    return ["table", "--tree", f"m:1:{out.parent.parent}", "-o", str(elsewhere / "t.csv"), "--cache", str(elsewhere / "cache"),
            "--engine", ENGINE, "--workers", "1", "--lenient-metadata", "--allow-infra", "--allow-mixed", "--allow-mixed-judges",
            "--allow-missing"]


def test_a_damaged_log_stops_the_table_with_one_line(run, tmp_path_factory):
    out, elsewhere = run(["fine a", "fine b"], later=False), tmp_path_factory.mktemp("table")
    log = candidate_store_path(out) / "choices_000001.log"
    damaged = bytearray(log.read_bytes())
    damaged[40] ^= 0xFF
    log.write_bytes(bytes(damaged))
    with pytest.raises(SystemExit) as stop:
        main(_table(out, elsewhere))
    assert stop.value.code == f"table: {log}: the record at byte 0 is damaged, and there are others behind it"
    assert not any(elsewhere.glob("t.csv*"))


def test_no_table_is_made_while_candidates_wait(run, tmp_path_factory):
    out, elsewhere = run(["fine"]), tmp_path_factory.mktemp("table")
    argv = _table(out, elsewhere)
    with pytest.raises(SystemExit) as stop:                            # none of the switches lets it through
        main(argv)
    assert str(stop.value.code).startswith("table: the candidates of these stores wait for their judgement")
    assert f"{candidate_store_path(out)}: 1 problem(s)" in str(stop.value.code) and "srbf rejudge" in str(stop.value.code)
    assert not any(elsewhere.glob("t.csv*"))
    main(["rejudge", str(out)])
    main(argv)
    assert len((elsewhere / "t.csv").read_text().splitlines()) == 2


def test_a_result_file_that_cannot_be_read_yet_stops_no_table(run, tmp_path_factory, capsys):
    """It is still being copied: the table is made of the others and says that this one is missing."""
    out, elsewhere = run(["fine a", "fine b"], later=False), tmp_path_factory.mktemp("table")
    cut = out.with_name("choices_000002.pkl")
    cut.write_bytes(out.read_bytes()[:-200])
    argv = _table(out, elsewhere)
    argv.remove("--allow-missing")
    with pytest.raises(SystemExit) as stop:
        main(argv)
    said = capsys.readouterr().out
    assert stop.value.code == 1 and "INCOMPLETE" in said and str(cut) in said, said
    assert len((elsewhere / "t.csv.incomplete").read_text().splitlines()) == 3


@pytest.mark.parametrize("then", ["is whole", "is cut", "is an older one", "is gone", "leads nowhere", "was unreadable and is gone"])
def test_a_result_file_counts_only_in_the_state_in_which_it_was_checked(run, tmp_path_factory, capsys, monkeypatch, then):
    """A copy that goes on after the checks changes the file: whether it could be read then or can be read now, nobody has
    checked what it holds now."""
    out, elsewhere = run(["fine a", "fine b"], later=False), tmp_path_factory.mktemp("table")
    other, whole, build = out.with_name("choices_000002.pkl"), out.read_bytes(), srbf.table.build_table
    other.write_bytes(whole[:-200] if then in ("is whole", "was unreadable and is gone") else whole)

    def build_table(*args, **kwargs):
        other.write_bytes(whole[:-200] if then == "is cut" else whole)
        if "gone" in then or then == "leads nowhere":
            other.unlink()
        if then == "leads nowhere":
            other.symlink_to(other.with_name("nothing"))
        if then == "is an older one":
            one = {key: value if key == "__meta__" else value[:1] for key, value in pickle.loads(whole).items()}
            other.write_bytes(pickle.dumps(one))
            os.utime(other, ns=(10**18, 10**18))
        return build(*args, **kwargs)

    monkeypatch.setattr(srbf.table, "build_table", build_table)
    argv = _table(out, elsewhere)
    argv.remove("--allow-missing")
    argv[2] += "//"                                 # however its folder is written
    with pytest.raises(SystemExit) as stop:
        main(argv)
    said = capsys.readouterr().out
    why = {"is whole": "was not there or could not be read when the files were checked", "is gone": "is not there any more",
           "leads nowhere": "is not there any more", "was unreadable and is gone": "was not there or could not be read when the "
           "files were checked"}.get(then, "has changed since it was checked")
    assert stop.value.code == 1 and "INCOMPLETE" in said and f"ERR {other}: the file {why}, so it is not counted" in said, said
    assert len((elsewhere / "t.csv.incomplete").read_text().splitlines()) == 3


def test_the_table_is_made_of_the_files_that_are_there_when_the_command_starts(run, tmp_path_factory, capsys, monkeypatch):
    out, elsewhere = run(["fine a", "fine b"], later=False), tmp_path_factory.mktemp("table")
    build = srbf.table.build_table

    def build_table(*args, **kwargs):
        out.with_name("choices_000002.pkl").write_bytes(out.read_bytes())
        return build(*args, **kwargs)

    monkeypatch.setattr(srbf.table, "build_table", build_table)
    main(_table(out, elsewhere))
    assert "COMPLETE" in capsys.readouterr().out and len((elsewhere / "t.csv").read_text().splitlines()) == 3


@pytest.mark.parametrize("gone", ["the store", "one problem", "nothing"])
def test_stored_candidates_that_are_missing_are_named(run, tmp_path_factory, capsys, gone):
    """The store was not copied with its result file, or its last record, whole in length, is damaged."""
    out, elsewhere = run(["fine a", "fine b", "fine c"]), tmp_path_factory.mktemp("table")
    log = candidate_store_path(out) / "choices_000001.log"
    if gone == "one problem":
        log.write_bytes(log.read_bytes()[:-9] + bytes(9))
    if gone == "the store":
        shutil.move(candidate_store_path(out), elsewhere / "left behind")
    stop = None
    try:
        main(["rejudge", str(out), "--engine", ENGINE])
    except SystemExit as exc:
        stop = exc.code
    said = capsys.readouterr().out
    missing = f"{out}: {3 if gone == 'the store' else 1} of 3 problem(s) are not in {candidate_store_path(out)}"
    assert stop == (None if gone == "nothing" else 1)
    assert ("judged the candidates of 2 problem(s)" in said and missing in said) == (gone == "one problem")
    main(_table(out, elsewhere))
    said = capsys.readouterr().out
    assert ("WARN the candidates of these files are missing" in said and missing in said) == (gone != "nothing"), said
    assert len((elsewhere / "t.csv").read_text().splitlines()) == 4


def test_a_candidate_that_costs_the_process_costs_no_other(run, monkeypatch):
    monkeypatch.setattr(srbf.subprocess_adapter, "LIMIT_S", 1.0)
    monkeypatch.setattr(srbf.subprocess_adapter, "PREDICTION_GRACE_S", 1.0)
    names = ["raises", "dies", "hangs", "fine"]
    out = run(names)
    main(["rejudge", str(out)])
    found = load_candidates(out)
    for row, reason in enumerate(["ValueError: complex values", "the worker's process ended in the call. The process ended with exit "
                                  "code 7", "the call did not return within 1 s"]):
        assert found[row].status.tolist() == [STATUS_JUDGED, STATUS_JUDGED, STATUS_NO_PREDICTION]
        assert found[row].reasons[2].startswith(reason) and np.isfinite(found[row].bits).all()
        assert found[row].fvu_val.tolist()[:2] == [_expected(row, 0), _expected(row, 1)] and np.isnan(found[row].fvu_val[2])
    assert found[3].status.tolist() == [STATUS_JUDGED] * 3


def test_a_call_that_was_ended_goes_on_where_it_stopped(run, engine, monkeypatch):
    """Someone stops the process at the third problem. The two before it stand in a file beside the store, whose own
    records still wait, and are not judged a second time, unless by another judge."""
    out = run(["fine 0", "fine 1", "stopped", "fine 3"])
    predictor = _predictor(out)
    with pytest.raises(WorkerStopped, match="SIGTERM"):
        rejudge_candidates(out, engine=engine, engine_name=ENGINE, predictor=predictor)
    predictor.close()
    judging = candidate_store_path(out) / "choices_000001.log.judging"
    assert waiting_problems(out) == 4 and judging.exists()
    asked = _asked(out)
    assert len(asked) == 9 and asked[-1].endswith("stopped")
    left = judging.read_bytes()

    def goes_on():
        (out.parent / "log").unlink()
        block = run_config.load_existing_meta(str(out))["run"]["settings"]["model_adapter"]
        worker = out.parent / "worker.py"
        worker.write_text(worker.read_text().replace("if how == \"stopped\"", "if how == \"never\""))
        assert rejudge_candidates(out, engine=engine, engine_name=ENGINE,
                                  predictor=build_model_adapter(block).stored_predictor()) == 4
        return len(_asked(out))

    log = candidate_store_path(out) / "choices_000001.log"
    waiting = log.read_bytes()
    assert goes_on() == 6 and not judging.exists()
    first = load_candidates(out)
    assert all(c.status.tolist() == [STATUS_JUDGED] * 3 for c in first.values()) and list(first) == [0, 1, 2, 3]
    log.write_bytes(waiting)                                           # the same once more, but now with another judge
    judging.write_bytes(left)
    monkeypatch.setattr("srbf.candidates._FINGERPRINT", "another judge")
    assert goes_on() == 12
    for row, found in load_candidates(out).items():
        _same(first[row], found)
        assert found.header["judge"] == "another judge"


def _shards(out):
    """Two shards of the run in ``out``, which stays as their merged file: a log and a result file for each half of its
    problems. Returns the result files."""
    store = candidate_store_path(out)
    log = store / "choices_000001.log"
    records = [_whole(head, body) for _end, head, body in _scan(log)]
    with open(out, "rb") as file:
        snapshot = pickle.load(file)
    n, half = len(records), len(records) // 2
    files = []
    for k, part in enumerate((slice(0, half), slice(half, n))):
        files.append(out.with_name(f"choices_000001.shard-{k}-of-2.pkl"))
        (store / f"choices_000001.shard-{k}-of-2.log").write_bytes(b"".join(records[part]))
        (store / f"choices_000001.shard-{k}-of-2.json").write_text(log.with_suffix(".json").read_text())
        with open(files[-1], "wb") as file:
            pickle.dump({name: values[part] if isinstance(values, list) and len(values) == n else values
                         for name, values in snapshot.items()}, file)
    for path in (log, log.with_suffix(".json")):
        path.unlink()
    assert waiting_problems(out) == n and candidate_store_path(files[0]) == store
    return files


def _rows(log):
    return sorted(head["row"] for _end, head, _body in _scan(log))


def _append(log, row):
    """A run that goes on: one more problem."""
    log.append(row, expressions=["x1"], judgement=Judgement.waiting(1), notation="infix", variables=["x1", "x2"],
               extras={"form": ["1.0 0.0 0.0 fine"]})


def test_a_log_has_one_process_at_a_time_that_works_on_it(run, engine):
    """The run that writes it is still going, or goes on, when someone gives the command."""
    out = run(["fine a", "fine b"])
    writes = CandidateLog(candidate_store_path(out), "choices_000001")
    with pytest.raises(StoreInUse, match="another process writes these candidates or judges them"):
        rejudge_candidates(out, engine=engine, engine_name=ENGINE, predictor=_predictor(out))
    with pytest.raises(StoreInUse):
        CandidateLog(candidate_store_path(out), "choices_000001")
    _append(writes, 7)
    assert not (out.parent / "log").exists() and waiting_problems(out) == 3
    writes.close()
    main(["rejudge", str(out), "--engine", ENGINE])
    found = load_candidates(out, waiting=True)                         # the seventh is no problem of the result file
    assert list(found) == [0, 1, 7] and [c.waiting for c in found.values()] == [False, False, True]


def _command(out):
    return subprocess.Popen([sys.executable, "-m", "srbf", "rejudge", str(out), "--engine", ENGINE], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONWARNINGS": "ignore"})


def _stored(out):
    """The problems of the store and how many candidates it holds for each, judged or not."""
    return {row: len(found) for row, found in load_candidates(out, waiting=True).items()}


def test_of_two_commands_given_at_once_one_judges_and_the_other_changes_nothing(run, tmp_path):
    """Two processes of their own, as two people or two jobs would start them."""
    hold = tmp_path / "hold"
    hold.touch()
    out = run(["fine a", "fine b", "fine c"], hold=str(hold))
    before, logs = _stored(out), {log: log.read_bytes() for log in candidate_store_path(out).iterdir()}
    calls = [_command(out), _command(out)]
    limit = time.monotonic() + 300
    while all(call.poll() is None for call in calls) and time.monotonic() < limit:
        time.sleep(0.1)
    refused, = (call for call in calls if call.poll() is not None)          # the other one waits, with the logs in its hands
    assert refused.returncode != 0 and "another process writes these candidates or judges them" in refused.communicate()[0]
    assert _stored(out) == before == {0: 3, 1: 3, 2: 3} and waiting_problems(out) == 3
    assert all(log.read_bytes() == text for log, text in logs.items())
    hold.unlink()
    judges, = (call for call in calls if call is not refused)
    said = judges.communicate(timeout=300)[0]
    assert judges.returncode == 0 and "3 of 3 answers have the values" in said, said
    assert _stored(out) == before and waiting_problems(out) == 0 and len(_asked(out)) == 9
    assert all(found.status.tolist() == [STATUS_JUDGED] * 3 for found in iter_candidates(out))


def test_a_command_given_while_the_run_still_goes_on_changes_nothing(run, tmp_path):
    said = []

    class Names(list):
        def __iter__(self):
            for name in list.__iter__(self):
                if name == "fine c":                                      # two problems are done, saved and stored
                    said.append((_stored(out), _command(out).communicate(timeout=300)[0], _stored(out)))
                yield name

    out = tmp_path / "later" / "choices_000001.pkl"
    assert run(Names(["fine a", "fine b", "fine c", "fine d"])) == out
    (before, text, after), = said
    assert before == after == {0: 3, 1: 3} and "another process writes these candidates or judges them" in text, text
    assert _stored(out) == {0: 3, 1: 3, 2: 3, 3: 3} and waiting_problems(out) == 4
    main(["rejudge", str(out), "--engine", ENGINE])
    assert _stored(out) == {0: 3, 1: 3, 2: 3, 3: 3} and waiting_problems(out) == 0


def test_calls_for_two_shards_go_side_by_side_and_one_for_both_does_not(run, engine, monkeypatch):
    """The others are given in the middle of the first."""
    out = run(["fine a", "fine b", "fine c", "fine d"])
    shards = _shards(out)
    real, others = candidates._judged_again, []

    def judged_again(*args, **kwargs):
        if not others:
            others.append("given")
            for path in (out, shards[0]):
                with pytest.raises(StoreInUse):
                    rejudge_candidates(path, engine=engine, engine_name=ENGINE, predictor=_predictor(out))
            assert rejudge_candidates(shards[1], engine=engine, engine_name=ENGINE, predictor=_predictor(out)) == 2
        return real(*args, **kwargs)

    monkeypatch.setattr(candidates, "_judged_again", judged_again)
    assert rejudge_candidates(shards[0], engine=engine, engine_name=ENGINE, predictor=_predictor(out)) == 2
    assert waiting_problems(out) == 0 and list(load_candidates(out)) == [0, 1, 2, 3] and len(_asked(out)) == 12
    assert [_rows(log) for log in sorted(candidate_store_path(out).glob("*.log"))] == [[0, 1], [2, 3]]


def test_the_same_processes_judge_the_problems_of_all_shards(run, capsys):
    names = [f"fine {k}" for k in range(6)]
    at_once, later = run(names, later=False), run(names, processes=2)
    _shards(later)
    main(["rejudge", str(later), "--workers", "2"])
    assert "6 of 6 answers have the values" in capsys.readouterr().out
    assert len({line for line in (later.parent / "log").read_text().splitlines() if line.startswith("started")}) == 2
    first, second = load_candidates(at_once), load_candidates(later)
    assert list(first) == list(second)
    for row in first:
        _same(first[row], second[row])
    assert [_rows(log) for log in sorted(candidate_store_path(later).glob("*.log"))] == [[0, 1, 2], [3, 4, 5]]
    assert [manifest["problems"] for manifest in read_manifests(later).values()] == [3, 3]
    assert not list(later.parent.glob("**/*.judging"))


def test_a_call_that_was_ended_goes_on_in_every_log(run, engine):
    out = run(["fine 0", "fine 1", "fine 2", "stopped"])
    _shards(out)
    predictor = _predictor(out)
    with pytest.raises(WorkerStopped):
        rejudge_candidates(out, engine=engine, engine_name=ENGINE, predictor=predictor)
    predictor.close()
    assert waiting_problems(out) == 4 and len(_asked(out)) == 12
    (out.parent / "log").unlink()
    worker = out.parent / "worker.py"
    worker.write_text(worker.read_text().replace("if how == \"stopped\"", "if how == \"never\""))
    assert rejudge_candidates(out, engine=engine, engine_name=ENGINE, predictor=_predictor(out)) == 4
    assert len(_asked(out)) == 3 and waiting_problems(out) == 0 and list(load_candidates(out)) == [0, 1, 2, 3]


def _no_locks(monkeypatch):
    fcntl = pytest.importorskip("fcntl")

    def refuses(*args):
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", refuses)


def _in_the_middle(monkeypatch, does):
    """``does()`` happens once, while the next call of the command judges its first problem."""
    real, done = candidates._judged_again, []

    def judged_again(*args, **kwargs):
        if not done:
            done.append("does")
            does()
        return real(*args, **kwargs)

    monkeypatch.setattr(candidates, "_judged_again", judged_again)


def test_without_file_locks_a_log_that_has_changed_meanwhile_stays_as_it_is(run, engine, monkeypatch):
    _no_locks(monkeypatch)
    out = run(["fine a", "fine b"])

    def goes_on():
        log = CandidateLog(candidate_store_path(out), "choices_000001")
        _append(log, 7)
        log.close()

    _in_the_middle(monkeypatch, goes_on)
    with pytest.warns(RuntimeWarning, match="does not lock files.*No locks available"), \
            pytest.raises(StoreInUse, match="has changed while its candidates were judged"):
        rejudge_candidates(out, engine=engine, engine_name=ENGINE, predictor=_predictor(out))
    assert waiting_problems(out) == 3 and list(load_candidates(out, waiting=True)) == [0, 1, 7]
    assert not list(candidate_store_path(out).glob("*.judging"))
    with pytest.warns(RuntimeWarning, match="does not lock files"):
        assert rejudge_candidates(out, engine=engine, engine_name=ENGINE, predictor=_predictor(out)) == 2
    assert waiting_problems(out) == 1 and list(load_candidates(out, waiting=True)) == [0, 1, 7]


def test_without_file_locks_two_calls_at_once_lose_nothing(run, engine, monkeypatch):
    """The second one is given in the middle of the first and is through before it."""
    _no_locks(monkeypatch)
    out = run(["fine a", "fine b", "fine c"])
    judged = []
    _in_the_middle(monkeypatch, lambda: judged.append(
        rejudge_candidates(out, engine=engine, engine_name=ENGINE, predictor=_predictor(out))))
    with pytest.warns(RuntimeWarning, match="does not lock files"), pytest.raises(StoreInUse, match="has changed while"):
        rejudge_candidates(out, engine=engine, engine_name=ENGINE, predictor=_predictor(out))
    assert judged == [3] and _stored(out) == {0: 3, 1: 3, 2: 3} and waiting_problems(out) == 0
    assert [_rows(log) for log in candidate_store_path(out).glob("*.log")] == [[0, 1, 2]]
    assert not list(candidate_store_path(out).glob("*.judging"))


def test_without_file_locks_two_calls_that_end_at_once_lose_nothing(run, engine, monkeypatch):
    """The second one replaces the log after the first has looked at it for the last time."""
    _no_locks(monkeypatch)
    out = run(["fine a", "fine b", "fine c"])
    log, real, looks, judged = candidate_store_path(out) / "choices_000001.log", candidates._state, [], []

    def state(path):
        found = real(path)
        looks.extend([path] if path == log else [])
        if path == log and len(looks) == 2:
            judged.append(rejudge_candidates(out, engine=engine, engine_name=ENGINE, predictor=_predictor(out)))
        return found

    monkeypatch.setattr(candidates, "_state", state)
    with pytest.warns(RuntimeWarning, match="does not lock files"), pytest.raises(StoreInUse, match="has changed while"):
        rejudge_candidates(out, engine=engine, engine_name=ENGINE, predictor=_predictor(out))
    assert judged == [3] and _stored(out) == {0: 3, 1: 3, 2: 3} and waiting_problems(out) == 0
    assert not list(candidate_store_path(out).glob("*.judging"))


def test_without_file_locks_the_next_call_removes_what_a_killed_one_has_left(run, engine, monkeypatch):
    _no_locks(monkeypatch)
    out = run(["fine a", "fine b"])
    store = candidate_store_path(out)
    (store / "choices_000001.log.4711-99.judging").write_bytes(b"half a record")
    (store / "choices_000002.log.4711-99.judging").write_bytes(b"of another log")
    with pytest.warns(RuntimeWarning, match="does not lock files"):
        assert rejudge_candidates(out, engine=engine, engine_name=ENGINE, predictor=_predictor(out)) == 2
    assert [file.name for file in store.glob("*.judging")] == ["choices_000002.log.4711-99.judging"]


def test_a_log_is_only_replaced_by_a_file_that_holds_all_its_problems(run, engine, monkeypatch):
    """Another program cuts the file that the call writes to."""
    out = run(["fine a", "fine b", "fine c"])
    log, before = candidate_store_path(out) / "choices_000001.log", _stored(out)
    real = os.fsync

    def cut(fd):
        real(fd)
        os.truncate(log.with_name(f"{log.name}.judging"), 0)

    monkeypatch.setattr(os, "fsync", cut)
    with pytest.raises(StoreInUse, match="does not hold every problem of choices_000001.log"):
        rejudge_candidates(out, engine=engine, engine_name=ENGINE, predictor=_predictor(out))
    assert _stored(out) == before and waiting_problems(out) == 3


def test_a_run_whose_log_was_replaced_says_so_and_does_not_write_into_nothing(run, engine, monkeypatch):
    _no_locks(monkeypatch)
    out = run(["fine a"])
    log = CandidateLog(candidate_store_path(out), "choices_000001")
    with pytest.warns(RuntimeWarning, match="does not lock files"):
        rejudge_candidates(out, engine=engine, engine_name=ENGINE, predictor=_predictor(out))
    with pytest.raises(StoreInUse, match="has put another file in the place of this log"):
        _append(log, 7)
    assert list(load_candidates(out)) == [0]


def test_a_result_file_that_a_run_has_just_written_is_read_once_more(run, engine, monkeypatch):
    out = run(["fine a", "fine b"])
    real = candidates._hold

    def hold(path):
        with open(out, "rb") as file:
            snapshot = pickle.load(file)
        out.write_bytes(pickle.dumps(snapshot))                            # its last save, between the reading and the lock
        return real(path)

    monkeypatch.setattr(candidates, "_hold", hold)
    with pytest.raises(StoreInUse, match="a run has written this file or its candidates just now"):
        rejudge_candidates(out, engine=engine, engine_name=ENGINE, predictor=_predictor(out))
    assert waiting_problems(out) == 2 and not (out.parent / "log").exists()


def test_who_reads_candidates_while_they_are_judged_again_gets_all_or_an_error(run):
    out = run(["fine a", "fine b", "fine c", "fine d"])
    shards = _shards(out)
    reading = iter_candidates(out, waiting=True)
    assert next(reading).row == 0
    main(["rejudge", str(shards[1]), "--engine", ENGINE])                   # the log of the third and the fourth
    with pytest.raises(StoreInUse, match="judged again while they were read, and 2 problem.s. are missing here"):
        list(reading)
    assert list(load_candidates(out, rows=[2, 9])) == [2]                   # one that was never there is not missing


@pytest.mark.parametrize("where", ["magic", "length", "header", "candidates"])
def test_a_damaged_log_is_named_and_stays_and_the_other_files_are_judged(run, tmp_path, capsys, where):
    out = run(["fine a", "fine b", "fine c", "fine d"])
    shards = _shards(out)
    log = candidate_store_path(out) / "choices_000001.shard-0-of-2.log"
    damaged = bytearray(log.read_bytes())
    damaged[{"magic": 0, "length": 11, "header": 40, "candidates": damaged.index(LOG_MAGIC, 1) - 9}[where]] ^= 0xFF
    log.write_bytes(bytes(damaged))                                         # the first of its two problems
    with pytest.raises(DamagedLog):
        load_candidates(out, waiting=True)
    with pytest.raises(SystemExit) as stop:
        main(["rejudge", str(shards[0]), "--engine", ENGINE])
    said = capsys.readouterr().out
    assert f"{shards[0]}: not judged: {log}: the record at byte 0 is damaged" in said
    assert stop.value.code == f"rejudge: 1 of 1 result file(s) not judged:\n  {shards[0]}"
    assert log.read_bytes() == bytes(damaged)
    if where == "candidates":                                               # whoever reads the headers only passes over it
        assert waiting_problems(shards[0]) == 4                             # both shards have one store
    else:
        with pytest.raises(DamagedLog, match="the record at byte 0 is damaged"):
            waiting_problems(shards[0])


def test_a_busy_file_is_named_and_the_others_are_judged(run, capsys):
    out = run(["fine a", "fine b", "fine c", "fine d"])
    shards = _shards(out)
    writes = CandidateLog(candidate_store_path(out), "choices_000001.shard-0-of-2")
    with pytest.raises(SystemExit) as stop:
        main(["rejudge", *map(str, shards), "--engine", ENGINE])
    said = capsys.readouterr().out
    assert f"{shards[0]}: not judged: {writes.path}: another process writes these candidates" in said
    assert f"{shards[1]}: judged the candidates of 2 problem(s) again" in said
    assert stop.value.code == f"rejudge: 1 of 2 result file(s) not judged:\n  {shards[0]}"
    writes.close()
    assert waiting_problems(shards[0]) == 2


def test_candidates_of_problems_that_the_result_file_does_not_hold_keep_nobody_waiting(run, capsys):
    """A run that was killed had stored one more than it had saved."""
    out = run(["fine a", "fine b"])
    log = CandidateLog(candidate_store_path(out), "choices_000001")
    _append(log, 7)
    log.close()
    assert "2 problem(s)" in waiting_message(file_facts([str(out)]))
    main(["rejudge", str(out), "--engine", ENGINE])
    assert waiting_problems(out) == 1 and waiting_problems(out, [0, 1]) == 0
    assert waiting_message(file_facts([str(out)])) is None


def _alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as file:
            return file.read().rpartition(")")[2].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):                        # gone before the file is opened, or before it is read
        return False


def _judges_and_waits(out, **popen):
    """`srbf rejudge --workers 2` in the middle of its work: the call, its two judging processes and the two that predict."""
    call = subprocess.Popen([sys.executable, "-m", "srbf", "rejudge", str(out), "--engine", ENGINE, "--workers", "2"], **popen,
                            env={**os.environ, "PYTHONWARNINGS": "ignore"})
    log, limit = out.parent / "log", time.monotonic() + 300
    while (not log.exists() or log.read_text().count("started") < 2) and time.monotonic() < limit:
        time.sleep(0.1)
    predict = [int(line.split()[1]) for line in log.read_text().splitlines() if line.startswith("started")]
    judge = []
    for pid in predict:
        with open(f"/proc/{pid}/stat") as file:
            judge.append(int(file.read().rpartition(")")[2].split()[1]))
    assert len(predict) == len(set(judge)) == 2 and all(map(_alive, judge)) and call.pid not in judge
    return call, judge, predict


READS_PROC = pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="reads /proc")


@READS_PROC
@pytest.mark.parametrize("how", [signal.SIGTERM, signal.SIGKILL])
def test_a_killed_call_leaves_no_process_behind(run, tmp_path, how):
    hold = tmp_path / "hold"
    hold.touch()
    out = run([f"fine {k}" for k in range(4)], hold=str(hold), processes=2)
    call, judge, predict = _judges_and_waits(out, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    call.send_signal(how)
    call.wait(timeout=60)
    limit = time.monotonic() + 60
    while any(map(_alive, judge)) and time.monotonic() < limit:
        time.sleep(0.1)
    assert not any(map(_alive, judge))
    hold.unlink()                                                          # the method's call returns: these end as well
    while any(map(_alive, predict)) and time.monotonic() < limit:
        time.sleep(0.1)
    assert not any(map(_alive, predict))
    assert _stored(out) == {0: 3, 1: 3, 2: 3, 3: 3} and waiting_problems(out) == 4


@READS_PROC
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the system ends the process on Linux only")
@pytest.mark.parametrize("how", [signal.SIGTERM, signal.SIGKILL])
def test_a_killed_call_leaves_no_process_behind_in_a_call_that_never_returns(run, how):
    out = run(["hangs a", "hangs b"], processes=2)
    call, judge, predict = _judges_and_waits(out, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    limit = time.monotonic() + 60
    while sum(line.endswith("hangs") for line in _asked(out)) < 2 and time.monotonic() < limit:
        time.sleep(0.1)
    call.send_signal(how)
    call.wait(timeout=60)
    while any(map(_alive, judge + predict)) and time.monotonic() < limit:      # before the 70 s that srbf gives the method's call
        time.sleep(0.1)
    left = [pid for pid in judge + predict if _alive(pid)]
    for pid in left:
        os.kill(pid, signal.SIGKILL)
    assert not left and _stored(out) == {0: 3, 1: 3} and waiting_problems(out) == 2


@READS_PROC
def test_a_judging_process_that_is_killed_ends_the_command_with_one_line_and_the_next_one_goes_on(run, tmp_path):
    hold = tmp_path / "hold"
    hold.touch()
    out = run([f"fine {k}" for k in range(4)], hold=str(hold), processes=2)
    call, judge, _predict = _judges_and_waits(out, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    os.kill(judge[0], signal.SIGKILL)
    hold.unlink()
    said = call.communicate(timeout=300)[0]
    assert call.returncode == 1 and "Traceback" not in said, said
    assert f"{out}: not judged: one of the 2 processes that judged was killed" in said and "1 of 1 result file(s) not judged" in said
    assert _stored(out) == {0: 3, 1: 3, 2: 3, 3: 3} and waiting_problems(out) == 4
    main(["rejudge", str(out), "--engine", ENGINE])
    assert _stored(out) == {0: 3, 1: 3, 2: 3, 3: 3} and waiting_problems(out) == 0


def test_an_answer_keeps_the_values_it_was_scored_by_and_the_command_says_where_its_form_gives_others(run, capsys):
    out = run(["fine a", "fine b"], shift=1e-3)
    main(["rejudge", str(out)])
    said = capsys.readouterr().out
    assert "0 of 2 answers have the values the run scored them by" in said and "2 differ, by a relative" in said
    for row, found in load_candidates(out).items():
        assert found.fvu_val[1] == _expected(row, 1) and found.fvu_val[0] != _expected(row, 0)


def test_an_answer_that_got_no_values_in_the_run_differs_from_one_whose_form_gives_some(run, capsys):
    out = run(["fine"], answer_fails_on=[24, 10])
    main(["rejudge", str(out)])
    said = capsys.readouterr().out
    assert "0 of 1 answers have the values the run scored them by" in said, said
    assert "1 differ, at least one of them at a point where only one side has a finite value. The candidates" in said, said


def test_a_judged_store_is_judged_again_without_the_method(run, engine, monkeypatch):
    out = run(["fine"])
    main(["rejudge", str(out)])
    (before,) = load_candidates(out).values()
    (out.parent / "worker.py").unlink()
    monkeypatch.setattr("srbf.candidates.pricer", lambda e: (lambda prefix, refusals=None: 42.0))
    assert rejudge_candidates(out, engine=engine, engine_name=ENGINE) == 1
    (after,) = load_candidates(out).values()
    assert (after.bits == 42.0).all() and after.own.all()
    np.testing.assert_array_equal(after.fvu_val, before.fvu_val)


def test_a_method_that_cannot_predict_after_the_run_is_refused_before_its_first_fit(run):
    without = WORKER.replace("def stored(options):", "def not_stored(options):")
    with pytest.raises(RuntimeError, match="runner.judge_candidates: false .*a worker that defines `stored`"):
        run(["fine"], worker=without)


def test_the_setting_is_true_or_false():
    assert check_judge_candidates_setting(True) is True and check_judge_candidates_setting(False) is False
    for value in ("later", None, 0):
        with pytest.raises(ValueError, match="runner.judge_candidates"):
            check_judge_candidates_setting(value)


def test_the_run_says_how_its_candidates_are_judged(run):
    out = run(["fine"])
    settings = run_config.load_existing_meta(str(out))["run"]["settings"]
    assert settings["runner"]["judge_candidates"] is False and json.dumps(settings)
    assert yaml.safe_load(yaml.safe_dump(settings))["model_adapter"]["type"] == "subprocess"


def _checkpoint(row, when, environment="local", waiting=False):
    return _whole(dict(row=row, time=when, judge="judge", environment=environment, waiting=waiting), b"")


def test_an_interrupted_judgement_cannot_replace_a_newer_result_or_change_environment(tmp_path):
    beside = tmp_path / "run.log.judging"
    identity = {"fingerprint": "judge", "environment": "local"}
    record = _checkpoint(0, 3)
    beside.write_bytes(record)
    assert candidates._judged_before(beside, {0: 2}, {0}, identity) == ({0}, len(record))
    assert candidates._judged_before(beside, {0: 4}, {0}, identity) == (set(), 0)
    beside.write_bytes(_checkpoint(0, 3, environment="elsewhere"))
    assert candidates._judged_before(beside, {0: 2}, {0}, identity) == (set(), 0)


def test_only_the_newest_record_decides_whether_judgement_is_needed(tmp_path):
    log = tmp_path / "run.log"
    log.write_bytes(_checkpoint(0, 1, waiting=True) + _checkpoint(0, 2))
    assert waiting_problems(tmp_path) == 0
    (tmp_path / "second.log").write_bytes(_checkpoint(0, 1, waiting=True))
    assert waiting_problems(tmp_path) == 0


def test_a_replacement_between_opening_and_locking_is_locked_in_turn(tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    lock, path, other = fcntl.flock, tmp_path / "run.log", tmp_path / "other"
    other.write_bytes(b"new")

    def replace_once(fh, flags):
        if other.exists():
            other.replace(path)
        lock(fh, flags)

    monkeypatch.setattr(fcntl, "flock", replace_once)
    held, reason = candidates._hold(path)
    with held:
        assert reason is None and os.path.samefile(held.fileno(), path)
        with pytest.raises(StoreInUse):
            candidates._hold(path)


def _two_logs(tmp_path, monkeypatch):
    out = tmp_path / "run.pkl"
    out.write_bytes(pickle.dumps({"eval_row_index": [0, 1]}))
    store = candidate_store_path(out)
    store.mkdir()
    logs = [store / name for name in ("first.log", "second.log")]
    for row, log in enumerate(logs):
        log.write_bytes(_checkpoint(row, 1, waiting=True))
    monkeypatch.setattr(candidates, "judge_identity", lambda name: {"fingerprint": "judge", "environment": "local"})
    monkeypatch.setattr(candidates, "_judged_again", lambda head, *a, **k: _checkpoint(head["row"], 2))
    return out, logs


def test_a_busy_second_log_stops_the_call_before_the_first_is_judged(tmp_path, monkeypatch):
    out, (first, second) = _two_logs(tmp_path, monkeypatch)
    held, reason = candidates._hold(second)
    with held:
        if reason:
            pytest.skip(reason)
        with pytest.raises(StoreInUse):
            rejudge_candidates(out, engine=None)
        assert not first.with_suffix(".log.judging").exists()


def test_a_change_in_the_second_log_preserves_both_originals(tmp_path, monkeypatch):
    out, (first, second) = _two_logs(tmp_path, monkeypatch)
    before = first.read_bytes()
    _no_locks(monkeypatch)
    _in_the_middle(monkeypatch, lambda: second.write_bytes(second.read_bytes() + _checkpoint(2, 2)))
    with pytest.warns(RuntimeWarning, match="does not lock"), pytest.raises(StoreInUse, match="has changed"):
        rejudge_candidates(out, engine=None)
    assert first.read_bytes() == before and _rows(second) == [1, 2]


def test_an_interrupted_judgement_resumes_at_the_last_intact_record(tmp_path, monkeypatch):
    out, (first, second) = _two_logs(tmp_path, monkeypatch)
    # Both rows in the same log. A broken record and a valid one after it must both be discarded.
    first.write_bytes(first.read_bytes() + second.read_bytes())
    second.unlink()
    beside = first.with_suffix(".log.judging")
    beside.write_bytes(_checkpoint(0, 2) + b"bad" + _checkpoint(1, 2))
    asked = []

    def judged(head, *args, **kwargs):
        asked.append(head["row"])
        return _checkpoint(head["row"], 3)

    monkeypatch.setattr(candidates, "_judged_again", judged)
    assert rejudge_candidates(out, engine=None) == 2
    assert asked == [1] and first.read_bytes() == _checkpoint(0, 2) + _checkpoint(1, 3)


def test_each_judgement_is_visible_before_the_next_problem(tmp_path, monkeypatch):
    out, (first, second) = _two_logs(tmp_path, monkeypatch)

    def judged(head, *args, **kwargs):
        if head["row"] == 1:
            assert _rows(first.with_suffix(".log.judging")) == [0]
        return _checkpoint(head["row"], 2)

    monkeypatch.setattr(candidates, "_judged_again", judged)
    assert rejudge_candidates(out, engine=None) == 2


def test_a_crash_in_the_middle_of_a_batch_retries_the_following_forms(run):
    predictor = _predictor(run(["fine"]))
    try:
        first, bad, last = predictor.predictions(["1 0 0 fine", "1 0 0 dies", "0 1 0 fine"],
                                                 np.array([[2, 3]]), np.empty((0, 2)))
    finally:
        predictor.close()
    assert first.fit.tolist() == [3.] and "exit code 7" in bad.error and last.fit.tolist() == [4.]


def test_an_empty_array_means_no_points_when_comparing_predictions():
    from srbf.own_prediction import OwnPrediction

    given = OwnPrediction(val=np.array([1., 2.]))
    # No values for this sample on one side, actual predictions on the other.
    for missing in (None, np.array([])):
        same, worst = srbf.subprocess_adapter._compared(OwnPrediction(val=missing), given, [1., 2.])
        assert not same and np.isinf(worst)


def test_parent_death_must_end_even_a_worker_that_ignores_termination(monkeypatch):
    import ctypes
    from types import SimpleNamespace
    from srbf.worker import runner

    calls = []
    libc = SimpleNamespace(prctl=lambda *args: calls.append(args))
    monkeypatch.setattr(ctypes, "CDLL", lambda name: libc)
    runner._end_with_srbf()
    assert calls == [(1, signal.SIGKILL)]


def test_a_predictor_started_in_a_short_lived_thread_is_not_bound_to_its_lifetime(run, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    predictor = _predictor(run(["fine"]))
    process = srbf.subprocess_adapter.WorkerProcess
    sent, send = [], process._send

    def remember(self, message):
        sent.append(message)
        return send(self, message)

    monkeypatch.setattr(process, "_send", remember)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(predictor.start).result()
        assert sent[0]["stored"] and not sent[0]["end_with_srbf"]
    finally:
        predictor.close()


def test_stored_predictions_continue_after_a_request_boundary(run, monkeypatch):
    predictor = _predictor(run(["fine"]))
    monkeypatch.setattr(predictor, "AT_ONCE", 2)
    forms = [f"1 0 {i} fine" for i in range(5)]
    try:
        values = list(predictor.predictions(forms, np.array([[2, 3]]), np.array([[7, 8]])))
    finally:
        predictor.close()
    assert [v.fit.tolist() for v in values] == [[3.], [4.], [5.], [6.], [7.]]
    assert [v.val.tolist() for v in values] == [[8.], [9.], [10.], [11.], [12.]]


def test_a_log_that_arrives_after_locking_stops_the_judgement(tmp_path, monkeypatch):
    out, (first, second) = _two_logs(tmp_path, monkeypatch)
    before = first.read_bytes(), second.read_bytes()
    second.unlink()
    newest = candidates._newest

    def after_locks(path):
        second.write_bytes(before[1])
        return newest(path)

    monkeypatch.setattr(candidates, "_newest", after_locks)
    with pytest.raises(StoreInUse, match="has written this file or its candidates just now"):
        rejudge_candidates(out, engine=None)
    assert (first.read_bytes(), second.read_bytes()) == before
    assert not list(first.parent.glob("*.judging"))


def test_a_pool_member_starts_the_parent_watcher_before_it_loads_the_engine(monkeypatch):
    from types import SimpleNamespace
    from simplipy import SimpliPyEngine

    starts = []

    def thread(*, target, daemon):
        return SimpleNamespace(start=lambda: starts.append((target, daemon)))

    def load(name, *, install):
        starts.append((name, install))

    monkeypatch.setattr(candidates, "threading", SimpleNamespace(Thread=thread))
    monkeypatch.setattr(candidates, "_IN_POOL", {})
    monkeypatch.setattr(SimpliPyEngine, "load", staticmethod(load))
    candidates._start_in_pool("trial", {}, None)
    assert starts == [(candidates._end_with_the_call, True), ("trial", True)]


@pytest.mark.parametrize("linked", [True, False])
def test_the_stored_predictor_follows_its_callers_lifetime_when_requested(monkeypatch, linked):
    import io
    import json
    from types import SimpleNamespace
    from srbf.worker import runner

    seen = []
    worker = SimpleNamespace(fit=lambda: None, stored=lambda opts: seen.append("loaded"))
    monkeypatch.setattr(runner, "_end_with_srbf", lambda: seen.append("linked"))
    monkeypatch.setattr(runner, "_environment", lambda worker: {})
    init = dict(type="init", stored=True, end_with_srbf=linked)
    messages = [json.dumps(msg) for msg in (init, {"type": "close"})]
    output = io.StringIO()
    assert runner.serve(worker, "trial", messages, output) == 0
    assert [json.loads(row)["type"] for row in output.getvalue().splitlines()] == ["ready", "closed"]
    assert seen == (["linked", "loaded"] if linked else ["loaded"])


def test_an_explicit_empty_selection_cannot_pick_up_late_files(tmp_path, monkeypatch):
    from srbf import table

    tree = table.ResultTree("trial", 1, str(tmp_path))
    visits = []

    def listed(*args, **kwargs):
        visits.append(tree)
        return []

    monkeypatch.setattr(table, "result_files", listed)
    report = table.build_table([tree], str(tmp_path / "select.csv"), checked=[], workers=1, log=None)
    assert (report.files, report.rows, visits) == (0, 0, [])
    table.build_table([tree], str(tmp_path / "scan.csv"), workers=1, log=None)
    assert visits == [tree]
