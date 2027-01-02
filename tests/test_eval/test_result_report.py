"""The report of a result file (``srbf.result_report``) and where it is printed: ``srbf run``, ``srbf status``."""
import numpy as np
import pytest

from srbf import config as run_config
from srbf.__main__ import main
from srbf.core import EvaluationSample
from srbf.result_report import budget_table, format_report, report_rows
from srbf.store import ResultStore

GIB = 1 << 30


def _killed(oom_kills, limit=64 * GIB):
    return {"exit_code": -9, "signal": 9, "oom_kills": oom_kills, "memory_limit": limit}


def _store(*rows):
    store = ResultStore()
    for row in rows:
        store.append({"prediction_success": False, "error": None, "error_class": "method", **row})
    return store


CRASH = "WorkerCrashed: worker exited (returncode -9)"
ROWS = [
    {"prediction_success": True, "error_class": None},
    {"placeholder": True, "placeholder_reason": "source_exhausted", "error": "source_exhausted", "error_class": None},
    {"error": CRASH, "worker_death": _killed(1)},
    {"error": CRASH, "worker_death": _killed(1)},
    {"error": CRASH, "worker_death": _killed(1, limit=None)},
    {"error": CRASH, "worker_death": _killed(0)},
    {"error": "the fit's process died (killed by signal 9)", "worker_death": _killed(None)},
    {"error": "WorkerCrashed: worker exited (returncode -11)",
     "worker_death": {**_killed(1), "exit_code": -11, "signal": 11}},
    {"error": "MemoryError"},
    {"error": "    at ./fit.jl:12", "error_detail": "juliacall.JuliaError: OutOfMemoryError()\n    at ./fit.jl:12"},
    {"error": "WorkerTimeout: no reply within 60 s", "error_class": "timeout", "error_detail": "... out of memory ..."},
    {"error": "worker unavailable: worker exited (returncode 1)", "error_class": "infra"},
]


def test_the_counts_of_a_result_file():
    report = report_rows(_store(*ROWS).snapshot())
    assert (report.rows, report.answered, report.placeholders, report.unanswered, report.posed) == (12, 1, 1, 10, 11)
    assert report.failed == {"method": 8, "timeout": 1, "infra": 1}
    assert report.killed_for_memory == {64 * GIB: 2, None: 1} and report.killed == {9: 2}
    assert report.out_of_memory == 2                          # not the kills, and not the timeout


def test_the_report_as_text():
    lines = format_report(report_rows(_store(*ROWS).snapshot()))
    assert lines[0] == ("12 rows: 1 answered, 10 without an answer (infra 1, timeout 1, method 8), "
                        "1 placeholders (never posed)")
    assert lines[1:5] == ["  2 killed by the system for memory, under a memory limit of 64.0 GiB",
                          "  1 killed by the system for memory, no memory limit found",
                          "  2 killed by signal 9, cause unknown",
                          "  2 out-of-memory errors that the method raised itself"]
    assert lines[5].split() == "1 x infra: worker unavailable: worker exited (returncode 1)".split()
    assert f"      4 x method: {CRASH}" in lines


@pytest.mark.parametrize("number, said", [(15, "SIGTERM"), (2, "SIGINT"), (1, "SIGHUP"), (24, "SIGXCPU")])
def test_a_process_ended_from_outside_is_named_with_its_signal(number, said):
    death = {**_killed(0), "exit_code": -number, "signal": number}
    lines = format_report(report_rows(_store({"error": "WorkerCrashed", "worker_death": death}).snapshot()))
    assert lines[1].startswith(f"  1 killed by signal {number}, {said}")
    crashed = {**_killed(0), "exit_code": -11, "signal": 11}                          # the method's own fault: its error says so
    assert not any("killed" in line for line in
                   format_report(report_rows(_store({"error": "WorkerCrashed", "worker_death": crashed}).snapshot())))


def test_problems_fitted_again_after_a_hang_are_counted_by_how_that_ended():
    """An answered row looks like any other, so it is counted too; a placeholder was never fitted."""
    hung_twice = {"error": "hung twice (WorkerHang: no CPU activity)", "error_class": "timeout", "worker_hangs": 2}
    rows = [{"prediction_success": True, "error_class": None, "worker_hangs": hangs} for hangs in (0, 1, None, 1)]
    one = report_rows(_store(*rows).snapshot())
    assert one.hung == {"answered at the second try": 2}
    assert format_report(one) == ["4 rows: 4 answered, 0 without an answer",
                                  "  2 hung and were fitted again: 2 answered at the second try"]
    rows += [hung_twice, hung_twice, hung_twice, {"error": CRASH, "worker_death": _killed(1), "worker_hangs": 1}, {"error": "nan", "worker_hangs": 0},
             {"placeholder": True, "error": "source_exhausted", "error_class": None, "worker_hangs": 1}]
    lines = format_report(report_rows(_store(*rows).snapshot()))
    assert lines[1:3] == ["  6 hung and were fitted again: 2 answered at the second try, 1 failed at the second try, 3 hung twice",
                          "  1 killed by the system for memory, under a memory limit of 64.0 GiB"]
    assert not any("hung" in line for line in format_report(report_rows(_store(*ROWS).snapshot())))


def test_status_tells_of_a_second_try_in_a_run_with_every_answer(config, capsys, monkeypatch):
    monkeypatch.setattr(_Adapter, "failures", {1: {"prediction_success": True, "worker_hangs": 1}})
    report = "4 rows: 4 answered, 0 without an answer\n"
    _, text = _srbf(capsys, "run", "-c", config, "--sweep-filter", "ladder=8")
    assert f"[ladder=8] {report}  1 hung and were fitted again: 1 answered at the second try\n" in text
    _, text = _srbf(capsys, "status", "-c", config)
    assert f"{report}                   1 hung and were fitted again: 1 answered at the second try\n" in text


def test_answers_without_values_stand_in_the_status_and_in_its_table(capsys, config, monkeypatch):
    """A method whose own prediction fails on every problem answers all of them, and misses them all."""
    monkeypatch.setattr(_Adapter, "failures", {k: {"prediction_success": True, "prediction_error": "ValueError: no call"} for k in (1, 2)})
    report = "4 rows: 4 answered, 0 without an answer\n"
    _, text = _srbf(capsys, "run", "-c", config, "--sweep-filter", "ladder=8")
    assert f"{report}  2 of the answers have no values: the method's own prediction failed for them\n" in text
    monkeypatch.setattr(_Adapter, "failures", {})
    _srbf(capsys, "run", "-c", config, "--sweep-filter", "ladder=1")
    _, text = _srbf(capsys, "status", "-c", config)
    assert f"{report}                   2 of the answers have no values" in text and "2 x ValueError: no call" in text
    assert "0/4 0.0 % 2/4 50.0 %" in " ".join(text.split())
    assert "more with an answer and its values" not in text


def test_a_long_list_and_a_long_text_are_cut_and_say_so():
    rows = [{"error": f"error {i:02d} " + "y" * 200} for i in range(14)] + [{"error": "error 03 " + "y" * 200}]
    lines = format_report(report_rows(_store(*rows).snapshot()), max_texts=10)
    assert len(lines) == 12 and lines[1].startswith("      2 x method: error 03") and lines[1].endswith("y...")
    assert max(map(len, lines)) < 125 and lines[-1] == "  and 4 more error texts on 4 rows"


def test_files_without_the_newer_columns_are_read():
    snapshot = {"prediction_success": [True, False], "error": [None, "no expression"], "__meta__": {"config_sha": "c"}}
    assert format_report(report_rows(snapshot)) == [
        "2 rows: 1 answered, 1 without an answer (class not recorded 1)", "      1 x class not recorded: no expression"]
    assert report_rows({"error": ["x", None]}).failed == {"class not recorded": 1}
    assert format_report(report_rows({})) == ["0 rows: 0 answered, 0 without an answer"]


def _rows(n, failed):
    return report_rows(_store(*[{"error": "nan"}] * failed, *[{"prediction_success": True}] * (n - failed)).snapshot())


def test_the_budgets_of_a_config_side_by_side():
    runs = [({"experiment": name, "ladder": budget}, _rows(100, failed)) for name, budget, failed in
            [("feynman", 8, 7), ("feynman", 64, 37), ("nguyen", 8, 0), ("nguyen", 64, 0), ("koza", 8, 1)]]
    runs.append(({"experiment": "koza", "ladder": 64}, report_rows({})))
    title, header, *lines = budget_table(runs)
    assert "lower is better" in title and header.split() == ["run", "(info", "only)", "ladder=8", "↓", "ladder=64", "↓"]
    assert [line.split() for line in lines] == [
        "feynman 7/100 7.0 % 37/100 37.0 %".split(), "koza 1/100 1.0 % no rows".split(),
        "all 2 with rows at every budget 7/200 3.5 % 37/200 18.5 %".split(),       # koza is in neither column
        "1 more with an answer and its values for every problem posed so far".split()]
    assert budget_table(runs[:1]) == [] and budget_table(runs[2:4]) == []          # one budget; nothing unanswered
    assert budget_table([({"experiment": "a", "noise": "low"}, _rows(5, 1)), ({"experiment": "a"}, _rows(5, 1))]) == []


CONFIG = """\
run:
  data_source: {{catalog: toy}}
  model_adapter: {{type: fake, config_provenance: harness_tuned, budget: !sweep {{name: ladder, values: [1, 8]}}}}
  runner:
    output: !sweep {{name: ladder, values: [{out}/choices_000001.pkl, {out}/choices_000008.pkl]}}
    candidates: false
"""


class _Source:
    def __init__(self, n, skip):
        self.rows = range(n)[skip:]

    def __iter__(self):
        x = np.zeros((2, 1))
        for i in self.rows:
            yield EvaluationSample(x_support=x, y_support=x, x_validation=x, y_validation=x,
                                   metadata={"eval_row_index": i})

    def size_hint(self):
        return len(self.rows)


class _Adapter:
    """Answers all but the problems ``failures`` names, each with its row's fields."""
    failures: dict = {}

    def evaluate_sample(self, sample):
        record = sample.clone_metadata()
        failure = self.failures.get(record["eval_row_index"])
        return {**record, "prediction_success": failure is None, **(failure or {})}


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(run_config, "build_catalog_source", lambda cfg, *, target_size, skip, **_: _Source(4, skip))
    monkeypatch.setattr(run_config, "build_model_adapter", lambda cfg: _Adapter())
    monkeypatch.setattr(_Adapter, "failures", {1: {"error": "nan"}, 2: {"error": "nan"}})
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG.format(out=tmp_path / "out"))
    return str(path)


def _srbf(capsys, *argv):
    """(exit code or message, stdout) of one in-process srbf command."""
    try:
        main(list(argv))
        code = 0
    except SystemExit as exc:
        code = exc.code
    return code, capsys.readouterr().out


def test_run_and_status_print_the_report(config, capsys):
    report = "4 rows: 2 answered, 2 without an answer (method 2)\n"
    _, text = _srbf(capsys, "run", "-c", config, "--sweep-filter", "ladder=8")
    assert f"[ladder=8] {report}      2 x method: nan\n" in text
    _, text = _srbf(capsys, "status", "-c", config)
    assert f"  ladder=8\n                 {report}                       2 x method: nan\n" in text
    assert "ladder=1 ↓" in text and "no rows" in text and "2/4 50.0 %" in text and text.endswith("1 of 2 run(s) done\n")
    # a run that has nothing left to do says what its file holds all the same
    _, text = _srbf(capsys, "run", "-c", config)
    assert f"[ladder=1] {report}" in text and f"[ladder=8] {report}" in text


def test_a_run_that_srbf_itself_failed_on_a_problem_is_to_be_run_again(config, capsys, monkeypatch):
    """Every problem has its row, and still the run is not done: ``srbf run`` and ``srbf status`` exit non-zero, name
    the file and say how to run it again; run again from scratch without the cause, it is done."""
    monkeypatch.setattr(_Adapter, "failures", {1: {"error": "nan"}, 3: {"error": "lost", "error_class": "infra"}})
    code, _ = _srbf(capsys, "run", "-c", config, "--sweep-filter", "ladder=8")
    assert code.startswith("run: not done: 1 result file(s) hold problems that srbf itself failed (error_class infra)")
    assert "choices_000008.pkl: 1 row(s)\n" in code and "aside" in code
    monkeypatch.setattr(_Adapter, "failures", {1: {"error": "nan"}})
    again, text = _srbf(capsys, "run", "-c", config, "--sweep-filter", "ladder=8")
    assert again == code and "2 without an answer (infra 1, method 1)" in text      # complete, so nothing is fitted
    code, text = _srbf(capsys, "status", "-c", config, "--sweep-filter", "ladder=8")
    assert code == 1 and "to be run again       4 / 4       ladder=8\n" in text
    assert "1 run(s) to be run again" in text and text.endswith("0 of 1 run(s) done\n")
    assert _srbf(capsys, "run", "-c", config, "--sweep-filter", "ladder=8", "--no-resume")[0] == 0
    code, text = _srbf(capsys, "status", "-c", config, "--sweep-filter", "ladder=8")
    assert code == 0 and "done                  4 / 4       ladder=8\n" in text


def test_answers_the_methods_own_prediction_failed_for_are_answers_and_are_named():
    snapshot = {"prediction_success": [True] * 5 + [False], "error": [None] * 5 + ["no formula"], "error_class": [None] * 5 + ["method"],
                "prediction_error": [None, "ValueError: a\nTypeError: b", "TypeError: b", "KeyError: 'x3'", None, None]}
    report = report_rows(snapshot)
    assert (report.answered, report.unanswered, report.no_values) == (5, 1, {"TypeError: b": 2, "KeyError: 'x3'": 1})
    lines = format_report(report)
    assert lines[-3:] == ["  3 of the answers have no values: the method's own prediction failed for them",
                          "      2 x TypeError: b", "      1 x KeyError: 'x3'"]
    answered = format_report(report_rows({name: values[:5] for name, values in snapshot.items()}), max_texts=1)
    assert answered[0] == "5 rows: 5 answered, 0 without an answer" and answered[-1] == "  and 1 more error texts on 1 rows"
    assert format_report(report_rows({"prediction_success": [True]})) == ["1 rows: 1 answered, 0 without an answer"]
