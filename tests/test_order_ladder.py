"""The timing ladder on the suite's timing order (scripts/run_timing_ladder.py --order), end to end: a small typed suite
with frozen draws and a real worker. One result file per budget grows along the order over every catalog, each row as
its catalog's own run reads it. The first test starts the script and every `srbf run` as processes of their own; the
others call both here, which saves their start-up."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import pickle
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import IO, Any

import numpy as np
import pytest
import yaml

from srbf import config as run_config
from srbf import timing_order as to
from srbf.__main__ import main as srbf_main
from srbf.benchmark import Benchmark
from srbf.candidates import load_candidates
from srbf.data_sources import CatalogSource, OrderSource, SelectionError, write_plan

ROOT = Path(__file__).parents[1]
SETTINGS = {"n_support": 6, "n_validation": 4, "layout": "random", "max_trials": 100, "seed_root": "test",
            "simplipy_engine": "acj-4-llm_0.15"}
SAMPLING = {"n_support": 6, "n_validation": 4, "noise": 0.0}
#: catalog -> (problem type, problems): 56 problems, so that a fast budget goes from the first 40 to all of them
SUITE = {"hand": ("handcrafted", 14), "meas": ("measured", 14), "sci-a": ("scientific", 4), "sci-b": ("scientific", 10),
         "syn": ("synthetic", 14)}
#: answers y = c * x1 and fails where the targets are the constant -1
WORKER = """
    def fit(x, y, *, x_val, variables, meta, options, state):
        if float(y[0]) == -1.0:
            raise ValueError("no answer for this problem")
        return {"expression": f"{float(y[0]) / float(x[0][0])!r}*x1"}
"""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _render(root: Path, draws: Path, lost: set[tuple[str, int]]) -> None:
    """The catalogs' files and one frozen-draws render of all of them, in the format symbolic-data writes. Problem i of
    a catalog is y = (i + 1) x1; those in ``lost`` have the constant target the worker fails on."""
    entries = {}
    for k, (name, (kind, n)) in enumerate(SUITE.items()):
        path = root / f"{name}.yaml"
        path.write_text(yaml.safe_dump({"metadata": {"name": name, "version": 1}, "expressions": {
            f"{name}-{i}": {"prepared": f"{i + 1} * v1", "vars": {"v1": {"sample_range": [1, 2], "sample_type": ["uni", "pos"]}}}
            for i in range(n)}}))
        identity = {"name": name, "version": 1, "source": path.name, "source_sha256": _sha(path)}
        rng, records, arrays = np.random.default_rng(k), [], {}
        for i in range(n):
            x, xv = rng.uniform(1, 2, (6, 1)), rng.uniform(1, 2, (4, 1))
            y, yv = ((i + 1) * x, (i + 1) * xv) if (name, i) not in lost else (np.full((6, 1), -1.0), np.full((4, 1), -1.0))
            records.append({"row": i, "eq_id": f"{name}-{i}", "kind": "formula", "skeleton": ["*", "<constant>", "x1"],
                            "expression": ["*", str(i + 1), "x1"], "constants": [float(i + 1)], "variables": ["x1"],
                            "complexity": 3, "gt_kind": "exact", "noise": 0.0, "meta": {"problem_type": kind},
                            "is_placeholder": False, "placeholder_reason": None})
            for key, value in {"x_support": x, "y_support": y, "x_validation": xv, "y_validation": yv,
                               "noise_support": np.zeros((6, 1)), "noise_validation": np.zeros((4, 1))}.items():
                arrays[f"p{i}__{key}"] = value
        meta = {"format": "symbolic-data/frozen-draws", "format_version": 1, "catalog": identity, "repeat": 1,
                "settings": SETTINGS, "problems": records}
        (draws / name).mkdir(parents=True)
        file = draws / name / "repeat-1.npz"
        np.savez(file, _meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), **arrays)
        entries[name] = {**identity, "problems": n, "kinds": {}, "ids": None, "placeholders": {}, "files": {
            "1": {"path": f"{name}/repeat-1.npz", "bytes": file.stat().st_size, "sha256": _sha(file)}}}
    (draws / "manifest.json").write_text(json.dumps({
        "format": "symbolic-data/frozen-draws", "format_version": 1, "settings": SETTINGS, "repeats": [1],
        "rendered_with": {}, "acceptance": None, "catalogs": entries}))


def _script():
    spec = importlib.util.spec_from_file_location("run_timing_ladder", ROOT / "scripts" / "run_timing_ladder.py")
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


class Ladder:
    """A suite, its order and a run config under ``root``, and the script on them."""

    def __init__(self, root: Path, lost: set[tuple[str, int]] = frozenset()) -> None:  # type: ignore[assignment]
        self.root = root
        sizes = {c: n for c, (_, n) in SUITE.items()}
        self.manifest = to.build_order(to.suite_problems(sizes, benchmarks={c: c for c in SUITE}, subsets={c: None for c in SUITE},
                                                         types={c: t for c, (t, _) in SUITE.items()}), seed=5)
        self.order = root / "order.json"
        self.order.write_text(json.dumps(self.manifest))
        _render(root, root / "draws", lost)
        (root / "worker.py").write_text(textwrap.dedent(WORKER))
        self.config = root / "toy.yaml"
        self.write_config()

    def write_config(self, **adapter_of_syn: object) -> None:
        def block(name: str) -> str:
            extra = "".join(f"\n      {k}: {v}" for k, v in (adapter_of_syn if name == "syn" else {}).items())
            return f"""
  {name}:
    data_source:
      catalog: '{self.root}/{name}.yaml'
      sampling: {json.dumps(SAMPLING)}
      draws: {{root: '{self.root}/draws', repeat: 1}}
    model_adapter:
      type: subprocess
      worker: '{self.root}/worker.py'
      config_provenance: upstream_default
      simplipy_engine: acj-4-llm_0.15
      worker_log: '{{{{ROOT}}}}/results/toy/{name}/worker.log'
      options:
        budget: !sweep {{name: ladder, values: [1, 2]}}{extra}
    runner:
      save_every: 1
      candidates: false
      output: !sweep {{name: ladder, values: ['{{{{ROOT}}}}/results/toy/{name}/b_1.pkl', '{{{{ROOT}}}}/results/toy/{name}/b_2.pkl']}}
"""
        self.config.write_text("experiments:" + "".join(map(block, SUITE)))

    def argv(self, *args: str) -> list[str]:
        return [str(ROOT / "scripts" / "run_timing_ladder.py"), "-c", str(self.config), "--order", str(self.order),
                "--model-name", "toy", "--root", str(self.root), *args]

    def run(self, *args: str) -> subprocess.CompletedProcess[str]:
        """The script and every `srbf run` it starts, as processes."""
        return subprocess.run([sys.executable, *self.argv(*args)], capture_output=True, text=True, timeout=600)

    def call(self, *args: str) -> subprocess.CompletedProcess[str]:
        """The same in this process: the script's main, and srbf's for each `python -m srbf ...` it starts."""
        script, out = _script(), io.StringIO()

        def start(cmd: list[str], env: dict[str, str], stdout: IO[str], stderr: int) -> int:
            assert cmd[:3] == [sys.executable, "-m", "srbf"] and stderr == subprocess.STDOUT
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stdout):
                try:
                    srbf_main(cmd[3:])
                except SystemExit as stop:
                    if isinstance(stop.code, str):
                        print(stop.code)   # as the interpreter does for a process of its own
                    return stop.code if isinstance(stop.code, int) else int(stop.code is not None)
            return 0

        with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(out):
            patch.setenv("SRBF_ROOT", str(self.root))
            patch.setattr(sys, "argv", self.argv(*args))
            patch.setattr(script.subprocess, "call", start)
            try:
                code = script.main()
            except SystemExit as stop:
                out.write(str(stop.code))
                code = 1
        return subprocess.CompletedProcess(args, code, out.getvalue(), "")

    def results(self, rung: int) -> dict:
        with open(self.output(rung), "rb") as fh:
            return pickle.load(fh)

    def output(self, rung: int) -> Path:
        return self.root / "results" / "evaluation" / "timing" / "toy" / "order" / f"b_{rung}.pkl"

    def mark(self, rung: int) -> dict:
        return json.loads((self.root / "timing" / "toy" / "marks" / f"order_{rung:06d}.done").read_text())

    def log(self, rung: int) -> str:
        path = self.root / "timing" / "toy" / "marks" / f"order_{rung:06d}.log"
        return path.read_text()[-3000:] if path.exists() else ""

    def source(self, catalog: str) -> CatalogSource:
        return CatalogSource.from_catalog(str(self.root / f"{catalog}.yaml"), sampling=SAMPLING,
                                          draws={"root": str(self.root / "draws")})


def test_a_budget_grows_along_the_order_in_one_file(tmp_path: Path) -> None:
    """The worker answers in milliseconds, so the budget goes from the first 40 problems to the whole suite of 56: one
    file, its rows the order's first 40 and then the rest, each with its catalog and the data its catalog's run reads."""
    ladder = Ladder(tmp_path)
    proc = ladder.run("--rungs", "1")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:] + ladder.log(1)
    rows = ladder.results(1)
    want = to.prefix(ladder.manifest, 56)
    assert list(zip(rows["catalog"], rows["eval_row_index"])) == want
    assert rows["prediction_success"] == [True] * 56, rows["error"]
    for i, (catalog, row) in enumerate(want):
        own = list(ladder.source(catalog))[row]
        assert rows["benchmark_eq_id"][i] == f"{catalog}-{row}" and rows["problem_type"][i] == SUITE[catalog][0]
        np.testing.assert_array_equal(rows["x"][i], own.x_support)
        assert rows["draws_sha256"][i] == own.metadata["draws_sha256"]
    meta = rows["__meta__"]["timing_order"]
    assert meta["segments"] == [40, 56] and meta["seed"] == 5 and meta["sha256"] == _sha(ladder.order)
    assert set(meta["draws"]) == set(SUITE)
    assert [run["rows"] for run in rows["__meta__"]["runs"]] == [40], "the first 40 were a run of their own"
    mark = ladder.mark(1)
    assert mark["prefix"] == 56 and mark["sizes"] == {t: 14 for t in to.INTERLEAVE} == mark["answered"]
    assert mark["label"] is None and mark["segments"] == [40, 56]
    assert mark["seconds"] == pytest.approx(to.next_step(ladder.manifest, to.timed_fits(rows)).outcome.seconds)
    assert not ladder.output(2).exists(), "--rungs 1 times one budget"

    # A second call finds the budget timed and fits nothing.
    before = ladder.output(1).read_bytes()
    again = ladder.call("--rungs", "1")
    assert again.returncode == 0 and "timed:" in again.stdout and "problems rc=" not in again.stdout
    assert ladder.output(1).read_bytes() == before


def test_every_problem_of_the_order_keeps_its_own_candidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The order holds problem 0 of every catalog. Each comes back from the candidate store with its own answer, also after
    a later call has gone on with the budget."""
    monkeypatch.setattr(to, "BAND_FLOORS", (1e-9,) * 4)   # every budget is slow and stops on the first 40
    ladder = Ladder(tmp_path)
    ladder.config.write_text(ladder.config.read_text().replace("candidates: false", "candidates: true"))
    numbers = []
    for further in ((), ("--at-least", "1=50")):
        assert ladder.call("--rungs", "1", *further).returncode == 0, ladder.log(1)
        rows = ladder.results(1)
        timed = list(zip(rows["catalog"], rows["eval_row_index"]))
        stored = load_candidates(ladder.output(1))
        assert len(set(rows["eval_row_index"])) < len(timed) == len(stored) and set(stored) == set(timed)
        for key, eq_id, answer in zip(timed, rows["benchmark_eq_id"], rows["predicted_expression"]):
            assert stored[key].meta["benchmark_eq_id"] == eq_id and stored[key].expressions == [answer]
            assert stored[key].fvu_val[0] < 1e-20, "judged on its own problem's points"
        numbers.append(len(timed))
    assert numbers == [40, 50]


def test_a_type_that_fails_goes_on_along_its_own_order(tmp_path: Path) -> None:
    """Every measured problem fails: the budget runs measured to its end before it moves on, and its time leaves the
    type out by name."""
    ladder = Ladder(tmp_path, lost={("meas", i) for i in range(14)})
    proc = ladder.call("--rungs", "2")
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:] + ladder.log(2)
    rows, mark = ladder.results(2), ladder.mark(2)
    held = list(zip(rows["catalog"], rows["eval_row_index"]))
    first = to.prefix(ladder.manifest, 40)
    assert held[:40] == first and held[40:44] == to.type_prefix(ladder.manifest, "measured", 14)[10:]
    assert sorted(held) == sorted(to.prefix(ladder.manifest, 56)), "every problem once"
    assert mark["label"] == "timed on 3 of 4 types" and "measured" not in mark["counted"] and mark["answered"]["measured"] == 0
    assert mark["segments"] == [40, ["measured", 14], 56]
    assert "timed on 3 of 4 types" in proc.stdout


class Killed(BaseException):
    """Ends a run in the middle of a fit, as a signal would: nothing after it is written."""


def _saves(monkeypatch: pytest.MonkeyPatch, seconds: float = 0.0) -> list[int]:
    """The number of rows of every write of a result file from here on; each write takes ``seconds`` longer."""
    written, save = [], Benchmark._save

    def slow(self: Benchmark, path: Any, meta: Any, rows: int | None = None) -> None:
        time.sleep(seconds)
        save(self, path, meta, rows=rows)
        with open(path, "rb") as fh:
            written.append(len(pickle.load(fh)["fit_time"]))

    monkeypatch.setattr(Benchmark, "_save", slow)
    return written


def test_a_write_of_the_result_file_is_in_no_fit_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`--save-every 7` replaces the config's 1, and a write that takes a quarter of a second longer changes no fit time."""
    ladder = Ladder(tmp_path)
    written = _saves(monkeypatch, seconds=0.25)
    proc = ladder.call("--rungs", "1", "--save-every", "7")
    assert proc.returncode == 0, proc.stdout[-3000:] + ladder.log(1)
    assert written == [7, 14, 21, 28, 35, 40, 47, 54, 56], "every 7 problems of a step, and at its end"
    rows = ladder.results(1)
    assert rows["prediction_success"] == [True] * 56 and max(rows["fit_time"]) < 0.25


def test_a_budget_killed_between_two_writes_ends_on_the_same_sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The fits since the last write are lost, in the result file as in the candidate store, and the next call fits them
    again: the same problems in the same order, each once, with the mark of a budget timed in one go."""
    def ladder_in(name: str) -> Ladder:
        (tmp_path / name).mkdir()
        ladder = Ladder(tmp_path / name)
        ladder.config.write_text(ladder.config.read_text().replace("candidates: false", "candidates: true"))
        return ladder

    def shown(ladder: Ladder) -> tuple:
        rows, mark = ladder.results(1), ladder.mark(1)
        stored = load_candidates(ladder.output(1))
        keys = list(zip(rows["catalog"], rows["eval_row_index"]))
        assert {key: stored[key].expressions for key in stored} == dict(zip(keys, ([e] for e in rows["predicted_expression"])))
        return keys, rows["predicted_expression"], {k: mark[k] for k in ("prefix", "sizes", "answered", "segments", "label")}

    whole = ladder_in("whole")
    assert whole.call("--rungs", "1", "--save-every", "7").returncode == 0, whole.log(1)
    evaluate = Benchmark._evaluate
    for killed_at, kept in {3: 0, 17: 14, 45: 40}.items():      # before the first write, in a step, in the next step
        cut, fits = ladder_in(f"cut-{killed_at}"), []

        def until(self: Benchmark, problem: Any) -> Any:
            fits.append(problem)
            if len(fits) == killed_at:
                raise Killed
            return evaluate(self, problem)

        with monkeypatch.context() as patch:
            patch.setattr(Benchmark, "_evaluate", until)
            with pytest.raises(Killed):
                cut.call("--rungs", "1", "--save-every", "7")
        assert (len(cut.results(1)["fit_time"]) if cut.output(1).exists() else 0) == kept
        assert cut.call("--rungs", "1", "--save-every", "7").returncode == 0, cut.log(1)
        assert shown(cut) == shown(whole)


def test_an_interrupted_budget_goes_on_where_it_stopped(tmp_path: Path, monkeypatch) -> None:
    """A budget killed after 5 of its first 40 problems keeps those 5 and fits the rest."""
    ladder = Ladder(tmp_path)
    assert "40 problems of [40]" in ladder.call("--rungs", "1", "--dry-run").stdout
    write_plan(tmp_path / "timing" / "toy" / "plans" / "000001.json", _sha(ladder.order), [40])
    config = tmp_path / "timing" / "toy" / "toy.order.yaml"
    monkeypatch.setenv("SRBF_ROOT", str(tmp_path))
    srbf_main(["run", "-c", str(config), "--experiment", "order", "--sweep-filter", "ladder=1", "--limit", "5"])
    five = ladder.results(1)
    assert len(five["fit_time"]) == 5
    proc = ladder.call("--rungs", "1")
    assert proc.returncode == 0, proc.stdout[-3000:] + ladder.log(1)
    rows = ladder.results(1)
    assert "35 problems rc=0" in proc.stdout and "16 problems rc=0" in proc.stdout
    assert rows["fit_time"][:5] == five["fit_time"]
    assert list(zip(rows["catalog"], rows["eval_row_index"])) == to.prefix(ladder.manifest, 56)


def test_a_budget_goes_on_to_the_problems_named_for_it(tmp_path: Path, monkeypatch) -> None:
    """The rule stops on the first 40 when no problem is answered fast enough: here its floors are lowered so that it does.
    --at-least adds problems by number and by type. The file keeps them: a call that names none finds the same sample, and
    one that was stopped in between ends with the rows and the sample of a call in one go."""
    monkeypatch.setattr(to, "BAND_FLOORS", (1e-9,) * 4)
    (tmp_path / "whole").mkdir()
    ladder = Ladder(tmp_path / "whole")
    more = ("--rungs", "1", "--at-least", "1=measured:12", "--at-least", "1=48", "--at-least", "2=56")
    proc = ladder.call(*more)
    assert proc.returncode == 0, proc.stdout[-3000:] + ladder.log(1)
    rows, mark = ladder.results(1), ladder.mark(1)
    held = list(zip(rows["catalog"], rows["eval_row_index"]))
    assert held[:42] == to.prefix(ladder.manifest, 40) + to.type_prefix(ladder.manifest, "measured", 12)[10:]
    assert len(held) == 48 and set(held) == set(to.prefix(ladder.manifest, 48))
    assert mark["prefix"] == 40 and mark["segments"] == [40, ["measured", 12], 48] and set(mark["sizes"].values()) == {12}
    before = ladder.output(1).read_bytes()
    (ladder.root / "timing" / "toy" / "marks" / "order_000001.done").unlink()
    again = ladder.call("--rungs", "1")
    assert again.returncode == 0 and ladder.output(1).read_bytes() == before and ladder.mark(1) == mark
    script = _script()
    assert script.budget_step(ladder.manifest, _sha(ladder.order), ladder.output(1)).outcome.sizes == mark["sizes"]

    (tmp_path / "stopped").mkdir()
    stopped = Ladder(tmp_path / "stopped")
    assert "40 problems of [40]" in stopped.call(*more, "--dry-run").stdout
    write_plan(stopped.root / "timing" / "toy" / "plans" / "000001.json", _sha(stopped.order), [40, ("measured", 12), 48])
    monkeypatch.setenv("SRBF_ROOT", str(stopped.root))
    srbf_main(["run", "-c", str(stopped.root / "timing" / "toy" / "toy.order.yaml"), "--experiment", "order", "--sweep-filter",
               "ladder=1", "--limit", "43"])
    assert len(stopped.results(1)["fit_time"]) == 43
    assert stopped.call("--rungs", "1").returncode == 0, "the file says how far the budget was to go"
    rows = stopped.results(1)
    assert list(zip(rows["catalog"], rows["eval_row_index"])) == held
    assert {k: stopped.mark(1)[k] for k in ("prefix", "sizes", "segments")} == {k: mark[k] for k in ("prefix", "sizes", "segments")}


@pytest.mark.parametrize("entry, message", [
    ("1", "takes RUNG=N or RUNG=TYPE:N"), ("1=0", "takes RUNG=N or RUNG=TYPE:N"), ("1=physics:4", "TYPE one of handcrafted, "),
    ("1=:4", "takes RUNG=N or RUNG=TYPE:N"), ("4=50", "the config has no rung 4"), ("1=57", "the order has 56 problems"),
    ("1=measured:15", "the order has 14 measured problems")])
def test_further_problems_that_cannot_be_named_are_refused(ladder: Ladder, entry: str, message: str) -> None:
    assert message in _refusal(ladder, "--rungs", "1", "--at-least", entry)


def _leave_out(ladder: Ladder, problems: list[tuple[str, int]], header: str = "catalog,row,eq_id", **eq_ids: str) -> str:
    """A --leave-out file of ``problems``; ``eq_ids`` replaces the name of a catalog's lines."""
    path = ladder.root / "leave_out.csv"
    path.write_text("\n".join([header, *(f"{c},{r},{eq_ids.get(c, f'{c}-{r}')}" for c, r in problems)]) + "\n")
    return str(path)


def test_problems_left_out_are_not_timed_and_are_named_in_the_mark(tmp_path: Path, monkeypatch) -> None:
    """Budget 1 stops on the first 40 problems, budget 2 is asked for all 56. The list names two problems of the first 40 and
    one beyond them. The budgets run all others, in the order, and the samples and chances stay those of the whole
    prefix. A later call without the option leaves them out too, also where it goes on to further problems."""
    monkeypatch.setattr(to, "BAND_FLOORS", (1e-9,) * 4)
    ladder = Ladder(tmp_path)
    order = to.prefix(ladder.manifest, 56)
    out = [order[3], order[17], order[50]]
    proc = ladder.call("--at-least", "2=56", "--leave-out", _leave_out(ladder, out))
    assert proc.returncode == 0, proc.stdout[-3000:] + ladder.log(1)
    for rung, n in ((1, 40), (2, 56)):
        rows, mark = ladder.results(rung), ladder.mark(rung)
        own = [p for p in order[:n] if p in out]
        assert list(zip(rows["catalog"], rows["eval_row_index"])) == [p for p in order[:n] if p not in out]
        assert mark["left_out"] == [list(p) for p in own] and len(own) == (2 if rung == 1 else 3)
        assert mark["sizes"] == to.type_counts({t: 14 for t in to.INTERLEAVE}, n)
        assert sum(mark["answered"].values()) == n - len(own) and f"{len(own)} of its problems left out" in proc.stdout
        assert rows["__meta__"]["timing_order"]["left_out"] == [list(p) for p in out]
        fits = {**dict.fromkeys(own), **to.timed_fits(rows)}        # the time of a budget on which they had failed
        assert mark["seconds"] == pytest.approx(to.next_step(ladder.manifest, fits, [n]).outcome.seconds, rel=1e-12)

    before, own_mark = ladder.output(1).read_bytes(), ladder.mark(1)
    again = ladder.call("--rungs", "1")
    assert again.returncode == 0 and "problems rc=" not in again.stdout and ladder.output(1).read_bytes() == before
    assert ladder.mark(1) == own_mark
    more = ladder.call("--rungs", "1", "--at-least", "1=56")
    assert more.returncode == 0, more.stdout[-3000:] + ladder.log(1)
    rows = ladder.results(1)
    assert list(zip(rows["catalog"], rows["eval_row_index"])) == [p for p in order if p not in out]
    assert ladder.mark(1)["left_out"] == [list(p) for p in out]


def test_a_list_given_to_a_timed_budget_leaves_its_fits_in(ladder: Ladder) -> None:
    """Nothing is timed again and nothing is taken out of the time; without the option neither the plan, nor the result file,
    nor the mark says anything about problems left out."""
    assert ladder.call("--rungs", "1").returncode == 0
    mark, meta = ladder.mark(1), ladder.results(1)["__meta__"]["timing_order"]
    plan = json.loads((ladder.root / "timing" / "toy" / "plans" / "000001.json").read_text())
    assert set(plan) == {"order_sha256", "segments"} and "left_out" not in {**mark, **meta}
    before = ladder.output(1).read_bytes()
    proc = ladder.call("--rungs", "1", "--leave-out", _leave_out(ladder, to.prefix(ladder.manifest, 2)))
    assert proc.returncode == 0 and "problems rc=" not in proc.stdout
    assert ladder.output(1).read_bytes() == before and ladder.mark(1) == mark


@pytest.mark.parametrize("problems, change, message", [
    ([("syn", 3)], {"syn": "syn-4"}, "line 2: syn row 3 is syn-3, not syn-4"),
    ([("syn", 3), ("hand", 1), ("syn", 3)], {}, "line 4: syn row 3 is listed twice"),
    ([("syn", 14)], {}, "line 2: syn row 14 is not in the timing order"),
    ([("sin", 3)], {}, "line 2: sin row 3 is not in the timing order"),
    ([("syn", -1)], {}, "line 2: syn row -1 is not in the timing order"),
    ([], {}, "lists no problem"),
    ([("syn", 3)], {"header": "catalog,row,name"}, "has no column eq_id")])
def test_a_list_of_problems_to_leave_out_that_may_mean_others_is_refused(ladder: Ladder, problems, change, message) -> None:
    assert message in _refusal(ladder, "--rungs", "1", "--leave-out", _leave_out(ladder, problems, **change))
    assert not ladder.output(1).exists()


def test_problems_to_leave_out_belong_to_the_timing_order(ladder: Ladder, monkeypatch: pytest.MonkeyPatch) -> None:
    argv = ladder.argv("--full-suite", "--leave-out", _leave_out(ladder, [("syn", 3)]))
    at = argv.index("--order")
    monkeypatch.setattr(sys, "argv", argv[:at] + argv[at + 2:])
    with pytest.raises(SystemExit, match="--leave-out belong to --order"):
        _script().main()


def test_a_row_that_failed_outside_the_method_stops_the_budget(tmp_path: Path) -> None:
    ladder = Ladder(tmp_path)
    assert ladder.call("--rungs", "1").returncode == 0
    rows = ladder.results(1)
    rows["prediction_success"][3], rows["error"][3], rows["error_class"][3] = False, "worker unavailable", "infra"
    with open(ladder.output(1), "wb") as fh:
        pickle.dump(rows, fh)
    (tmp_path / "timing" / "toy" / "marks" / "order_000001.done").unlink()
    proc = ladder.call("--rungs", "1")
    assert proc.returncode == 1 and "ladder=1 NOT TIMED" in proc.stdout and "error_class infra" in proc.stdout
    assert not (tmp_path / "timing" / "toy" / "marks" / "order_000001.done").exists()


def test_a_file_measured_on_another_order_is_not_read(tmp_path: Path) -> None:
    """The same suite in the order of another seed: the budget's file holds fits of its problems, and is refused."""
    ladder = Ladder(tmp_path)
    assert ladder.call("--rungs", "1").returncode == 0
    before = ladder.output(1).read_bytes()
    problems = to.suite_problems({c: n for c, (_, n) in SUITE.items()}, benchmarks={c: c for c in SUITE},
                                 subsets={c: None for c in SUITE}, types={c: t for c, (t, _) in SUITE.items()})
    ladder.order.write_text(json.dumps(to.build_order(problems, seed=6)))
    proc = ladder.call("--rungs", "1")
    assert proc.returncode == 1 and "NOT TIMED" in proc.stdout and "measured on another timing order" in proc.stdout
    assert ladder.output(1).read_bytes() == before


def test_a_budget_another_run_timed_is_compared_before_its_time_counts(ladder: Ladder) -> None:
    """The mark names the run that timed the budget. Under any other mark `srbf run` reads the file again: it fits
    nothing, and stops where another srbf, run or worker wrote the file. The mark stays: it records the budget's time."""
    assert ladder.call("--rungs", "1").returncode == 0
    before, mark = ladder.output(1).read_bytes(), ladder.root / "timing" / "toy" / "marks" / "order_000001.done"
    own = ladder.mark(1)
    mark.write_text(json.dumps({**own, "stamp": "another"}))
    proc = ladder.call("--rungs", "1")
    assert proc.returncode == 0 and "0 problems rc=0" in proc.stdout and "timed:" in proc.stdout
    assert ladder.mark(1) == own and ladder.output(1).read_bytes() == before

    rows = ladder.results(1)
    rows["__meta__"]["env"]["srbf"] = "0.0.1"
    with open(ladder.output(1), "wb") as fh:
        pickle.dump(rows, fh)
    mark.write_text(json.dumps({**own, "stamp": "another"}))
    proc = ladder.call("--rungs", "1")
    assert proc.returncode == 1 and "not timed, see" in proc.stdout and "timed:" not in proc.stdout
    assert "env.srbf: '0.0.1'" in ladder.log(1) and ladder.mark(1) == {**own, "stamp": "another"}
    allowed = ladder.call("--rungs", "1", "--allow-differing", "env.srbf")
    assert allowed.returncode == 0 and "0 problems rc=0" in allowed.stdout and ladder.mark(1) == own


def test_a_timed_budget_stays_timed_when_the_config_gets_another_rung(ladder: Ladder) -> None:
    assert ladder.call("--rungs", "1").returncode == 0
    ladder.config.write_text("# one more budget\n" + ladder.config.read_text().replace("values: [1, 2]", "values: [1, 2, 3]")
                             .replace("/b_2.pkl']", "/b_2.pkl', '{{ROOT}}/results/toy/b_3.pkl']"))
    proc = ladder.call("--rungs", "1")
    assert proc.returncode == 0 and "timed:" in proc.stdout and "problems rc=" not in proc.stdout, proc.stdout + ladder.log(1)


def test_a_run_on_the_order_refuses_the_draws_of_another_protocol(ladder: Ladder, monkeypatch) -> None:
    from srbf import releases

    monkeypatch.setattr(releases, "release_of", lambda manifest_sha256: releases.RELEASES["2026-12"])
    monkeypatch.setattr(releases, "PROTOCOL_DEV", "2026-12.dev_9")
    assert ladder.call("--rungs", "1").returncode == 1
    assert "Release 2026-12" in ladder.log(1) and not ladder.output(1).exists()


def _refusal(ladder: Ladder, *args: str) -> str:
    proc = ladder.call(*args)
    assert proc.returncode != 0
    return proc.stdout + proc.stderr


def test_the_ladder_refuses_a_config_that_is_not_the_orders(tmp_path: Path) -> None:
    ladder = Ladder(tmp_path)
    assert "the config has no rungs [4]" in _refusal(ladder, "--rungs", "1,4")
    assert "--experiments and --budget-hours do not apply" in _refusal(ladder, "--experiments", "syn")
    ladder.write_config(timeout=7)
    assert "1 catalog(s) set another model_adapter than hand (first syn)" in _refusal(ladder)
    ladder.write_config()
    order = json.loads(ladder.order.read_text())
    order["types"]["synthetic"]["key"].reverse()
    ladder.order.write_text(json.dumps(order))
    assert "is no timing order: type synthetic: the keys are not U / w for seed 5" in _refusal(ladder)


@pytest.fixture
def ladder(tmp_path: Path) -> Ladder:
    return Ladder(tmp_path)


def _order_block(ladder: Ladder, segments: list, **changes: object) -> dict:
    write_plan(ladder.root / "plan.json", _sha(ladder.order), segments)
    return {"timing_order": {"file": str(ladder.order), "sha256": _sha(ladder.order)}, "plan": str(ladder.root / "plan.json"),
            "catalogs": {c: {"catalog": str(ladder.root / f"{c}.yaml"), "sampling": SAMPLING,
                             "draws": {"root": str(ladder.root / "draws")}} for c in SUITE}, **changes}


def _columns(source: OrderSource, n: int) -> dict[str, list]:
    held = [s.metadata for s in source][:n]
    return {key: [m[key] for m in held] for key in ("catalog", "eval_row_index", "draws_sha256")}


def test_a_run_continues_only_its_own_first_rows(ladder: Ladder) -> None:
    source = run_config.build_catalog_source(_order_block(ladder, [40]), target_size=None, skip=0)
    assert isinstance(source, OrderSource) and source.size_hint() == 40
    held = _columns(source, 40)
    longer = run_config.build_catalog_source(_order_block(ladder, [40, ("measured", 14), 56]), target_size=None, skip=40)
    longer.check_resume(held)
    assert longer.size_hint() == 16 and [s.metadata["catalog"] for s in longer][:2] == ["meas", "meas"]
    longer.check_resume({})
    for key, value in (("catalog", "hand"), ("eval_row_index", 99), ("draws_sha256", "0" * 64)):
        other = {**held, key: [*held[key][:7], value, *held[key][8:]]}
        with pytest.raises(SelectionError, match=r"are not the first 40 of this run's 56 on the timing order \(row 7 differs\)"):
            longer.check_resume(other)
    with pytest.raises(SelectionError, match=r"\(row 40 differs\)"):       # more rows than the run has
        source.check_resume({k: v + v[:1] for k, v in held.items()})
    with pytest.raises(SelectionError, match=r"\(row 0 differs\)"):         # rows of a catalog's own run name no catalog
        source.check_resume({k: v for k, v in held.items() if k != "catalog"})


def test_the_order_source_refuses_what_it_cannot_read_as_asked(ladder: Ladder) -> None:
    def build(block: dict, **kwargs: object) -> object:
        return run_config.build_catalog_source(block, target_size=None, skip=0, **kwargs)     # type: ignore[arg-type]

    good = _order_block(ladder, [40])
    with pytest.raises(ValueError, match="cannot be sharded"):
        build(good, shard=(0, 2))
    with pytest.raises(SelectionError, match="differs from data_source.timing_order.sha256"):
        build({**good, "timing_order": {**good["timing_order"], "sha256": "0" * 64}})
    with pytest.raises(SelectionError, match="is missing"):
        build({**good, "timing_order": {**good["timing_order"], "file": str(ladder.root / "none.json")}})
    with pytest.raises(SelectionError, match=r"takes \['catalogs', 'plan', 'timing_order'\]"):
        build({**good, "select": {}})
    with pytest.raises(SelectionError, match="name different catalogs: syn"):
        build({**good, "catalogs": {c: b for c, b in good["catalogs"].items() if c != "syn"}})
    write_plan(ladder.root / "plan.json", "0" * 64, [40])
    with pytest.raises(SelectionError, match="plans a run of another timing order"):
        build(good)
    # an order drawn over another number of problems than the draws hold
    sizes = {c: n + (c == "syn") for c, (_, n) in SUITE.items()}
    grown = to.build_order(to.suite_problems(sizes, benchmarks={c: c for c in SUITE}, subsets={c: None for c in SUITE},
                                             types={c: t for c, (t, _) in SUITE.items()}), seed=5)
    ladder.order.write_text(json.dumps(grown))
    with pytest.raises(SelectionError, match="'syn' holds 14 problems in its draws, 15 in the timing order"):
        build(_order_block(ladder, [40]))


def test_a_run_that_writes_nothing_ends_the_ladder(tmp_path: Path, monkeypatch, capsys) -> None:
    """A run that ends well without its rows would be started again for ever: the budget fails after the first."""
    script = _script()
    ladder, calls = Ladder(tmp_path), []
    monkeypatch.setenv("SRBF_ROOT", str(tmp_path))
    monkeypatch.setattr(script.subprocess, "call", lambda cmd, **k: calls.append(cmd) or 0)
    monkeypatch.setattr(sys, "argv", ladder.argv("--rungs", "1"))
    assert script.main() == 1 and len(calls) == 1
    assert "wrote none of its 40 problems" in capsys.readouterr().out
