"""The site's time axis (scripts/site_timing.py) says what the timing ladder measured: the same rule on the same result
files gives the same seconds, and what must stand beside a time reaches the page's data."""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from srbf import timing_order as to
from srbf.frozen_draws import sha256_file

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _module(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module           # a dataclass of the script looks its module up there
    spec.loader.exec_module(module)
    return module


site_timing = _module("site_timing")
TYPES = {"hand": "handcrafted", "meas": "measured", "sci": "scientific", "syn": "synthetic"}


class Suite:
    """A suite of four catalogs with ``size`` problems each, one per type, its timing order in a file, and result files on it."""

    def __init__(self, root: Path, size: int = 6) -> None:
        self.root, self.order, self.size = root, root / "order.json", size
        self.manifest = to.build_order(to.suite_problems(dict.fromkeys(TYPES, size), benchmarks={c: c for c in TYPES},
                                                         subsets=dict.fromkeys(TYPES), types=TYPES), seed=5)
        self.order.write_text(json.dumps(self.manifest))

    def budget(self, budget: int, seconds: float, *, n: int = 24, failed: tuple[str, ...] = (), sha256: str | None = None,
               name: str = "b_{:03d}.pkl", left_out: Sequence[tuple[str, int]] = ()) -> Path:
        """A budget's result file: the first ``n`` problems of the order in ``seconds`` each, twice that on "syn"; every
        problem of the catalogs ``failed`` without an answer, those extended to their end; without the problems the run
        ``left_out``."""
        rows = to.prefix(self.manifest, n)
        rows += [(c, r) for c in failed for r in range(self.size) if (c, r) not in rows]
        rows = [p for p in rows if p not in left_out]
        ok = [c not in failed for c, _ in rows]
        order = {"sha256": sha256 or sha256_file(self.order), **({"left_out": list(map(list, left_out))} if left_out else {})}
        path = self.root / "ladder" / name.format(budget)
        path.parent.mkdir(exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({"catalog": [c for c, _ in rows], "eval_row_index": [r for _, r in rows], "prediction_success": ok,
                         "fit_time": [seconds * (2.0 if c == "syn" else 1.0) for c, _ in rows],
                         "error": [None if good else "no answer" for good in ok],
                         "error_class": [None if good else "method" for good in ok],
                         "__meta__": {"timing_order": order}}, fh)
        return path

    def build(self) -> dict[str, Any]:
        return site_timing.build(self.order, {"m": self.root / "ladder"})


@pytest.fixture
def suite(tmp_path: Path) -> Suite:
    return Suite(tmp_path)


def test_a_budgets_time_is_the_ladders(suite: Suite) -> None:
    """Every type weighs the same: the geometric mean of three types at 0.01 s and one at 0.02 s."""
    suite.budget(1, 0.01)
    timing = suite.build()
    assert timing["m"] == {"1": pytest.approx(0.01 * 2 ** 0.25, rel=1e-5)}
    assert timing["__labels__"] == {}
    assert timing["__provenance__"]["budgets"]["m"] == {"1": {"prefix": 24, "fits": 24, "answered": 24}}
    assert timing["__provenance__"]["order"] == {"sha256": sha256_file(suite.order), "seed": 5, "problems": 24}


def test_problems_left_out_are_no_fits(suite: Suite) -> None:
    """The budget's sample stays the order's 24 problems; the count of its fits is without the two the run left out."""
    suite.budget(1, 0.01, left_out=to.prefix(suite.manifest, 5)[3:])
    assert suite.build()["__provenance__"]["budgets"]["m"] == {"1": {"prefix": 24, "fits": 22, "answered": 22}}


def test_what_stands_beside_a_time_is_handed_over(suite: Suite) -> None:
    """A type that answers nothing is named by the label; a budget no type of which has enough answers has a label and no
    time, never a number."""
    suite.budget(1, 0.01, failed=("meas",))
    suite.budget(2, 0.01, failed=tuple(TYPES))
    timing = suite.build()
    assert timing["m"] == {"1": pytest.approx(0.01 * 2 ** (1 / 3), rel=1e-5)}
    assert timing["__labels__"] == {"m": {"1": "timed on 3 of 4 types", "2": to.TOO_FEW_ANSWERED}}


def test_a_budget_the_ladder_has_not_finished_is_left_out_and_named(tmp_path: Path) -> None:
    """At 0.01 s per problem 40 of 48 problems are not enough: the ladder goes on, so there is no time yet. At 100 s they are."""
    suite = Suite(tmp_path, size=12)
    suite.budget(1, 0.01, n=40)
    suite.budget(8, 100.0, n=40)
    timing = suite.build()
    assert list(timing["m"]) == ["8"] and timing["__provenance__"]["unfinished"] == {"m": [1]}


def test_a_file_measured_on_another_order_is_refused(suite: Suite) -> None:
    path = suite.budget(1, 0.01, sha256="0" * 64)
    with pytest.raises(ValueError, match=f"{path.name}: the result file was measured on another timing order"):
        suite.build()
    suite.order.write_text(json.dumps({**suite.manifest, "seed": 6}))
    with pytest.raises(ValueError, match="is no timing order"):
        suite.build()


def test_a_budget_is_read_off_the_files_name_whatever_its_width(suite: Suite) -> None:
    for budget, name in ((1024, "evals_{:07d}.pkl"), (268435456, "evals_{:07d}.pkl")):
        suite.budget(budget, 0.01, name=name)
    (suite.root / "ladder" / "notes.pkl").write_bytes(b"")
    assert sorted(site_timing.budget_files(suite.root / "ladder")) == [1024, 268435456]
    suite.budget(1024, 0.01, name="evals_{}.pkl")
    with pytest.raises(ValueError, match="both name budget 1024"):
        suite.build()
    with pytest.raises(ValueError, match="holds no result file"):
        site_timing.budget_files(suite.root)


def test_the_note_names_the_machine_and_the_orders_problems(suite: Suite) -> None:
    suite.budget(1, 0.01)
    assert site_timing.REFERENCE_MACHINE in suite.build()["note"] and "up to all 24." in suite.build()["note"]
    assert "a laptop (8 cores)" in site_timing.build(suite.order, {"m": suite.root / "ladder"}, "a laptop (8 cores)")["note"]


def test_the_script_writes_what_the_exporter_reads(suite: Suite, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    suite.budget(1, 0.01, failed=("meas",))
    out = suite.root / "timing.json"
    argv = ["site_timing.py", "--order", str(suite.order), "--out", str(out), "--timed", f"m={suite.root / 'ladder'}"]
    monkeypatch.setattr(sys, "argv", argv)
    assert site_timing.main() == 0
    assert "m: 1 budgets timed; budget 1: timed on 3 of 4 types" in capsys.readouterr().out
    written = json.loads(out.read_text())
    assert written["m"].keys() == {"1"} and written["__labels__"] == {"m": {"1": "timed on 3 of 4 types"}}
    monkeypatch.setattr(sys, "argv", [*argv, "--timed", "note=x"])
    with pytest.raises(SystemExit, match="--timed takes KEY=DIR"):
        site_timing.main()


def test_a_method_is_finished_when_a_budget_could_not_be_timed() -> None:
    """A budget too few of whose fits have an answer was measured: it does not keep its method "in progress" for ever."""
    export = _module("site_export_v2")
    methods = [{"key": "m", "label": "M", "budgets": [1, 8]}]
    status, timing = {"m": [4, 4]}, {"m": {"8": 10.0 * export.LADDER_TOP_S}}
    assert export.progress_summary(methods, status, timing)["finished"] == []
    assert export.progress_summary(methods, status, timing, {"m": {"1": to.TOO_FEW_ANSWERED}})["finished"] == ["m"]
