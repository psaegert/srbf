"""The answer replay (srbf.answer_replay): a release's run config, replayed at its first rung on the first problems of
each experiment, gives the same answers twice under the same code and other answers when the method's answers move."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from srbf import Benchmark
from srbf.answer_replay import (UNREPEATABLE, answers, check, compare, digest, pick, probe, read_experiments,
                                replay_config, unrepeatable)

SETTINGS = {"n_support": 8, "n_validation": 4, "layout": "random", "max_trials": 100, "seed_root": "test",
            "simplipy_engine": "acj-4-llm_0.15"}
SLOPES = {"a": 2.0, "b": 3.0, "c": 5.0}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def release(tmp_path: Path) -> tuple[Path, Path]:
    """A catalog of three laws ``s*x1 + 1`` and its frozen draws, as symbolic-data renders them."""
    catalog = tmp_path / "toy.yaml"
    catalog.write_text(yaml.safe_dump({"metadata": {"name": "toy", "version": 1}, "expressions": {
        eq: {"prepared": f"{s} * v1 + 1", "vars": {"v1": {"sample_range": [1, 2], "sample_type": ["uni", "pos"]}}}
        for eq, s in SLOPES.items()}}))
    root = tmp_path / "draws"
    (root / "toy").mkdir(parents=True)
    rng = np.random.default_rng(0)
    records, arrays = [], {}
    for i, (eq, s) in enumerate(SLOPES.items()):
        x, xv = rng.uniform(1, 2, (8, 1)), rng.uniform(1, 2, (4, 1))
        records.append({"row": i, "eq_id": eq, "kind": "formula", "skeleton": ["+", "*", "<constant>", "x1", "<constant>"],
                        "expression": ["+", "*", repr(s), "x1", "1"], "constants": [s, 1.0], "variables": ["x1"],
                        "complexity": 5, "gt_kind": "exact", "noise": 0.0, "meta": {}, "is_placeholder": False,
                        "placeholder_reason": None})
        arrays.update({f"p{i}__x_support": x, f"p{i}__y_support": s * x + 1, f"p{i}__x_validation": xv,
                       f"p{i}__y_validation": s * xv + 1, f"p{i}__noise_support": rng.standard_normal((8, 1)),
                       f"p{i}__noise_validation": rng.standard_normal((4, 1))})
    identity = {"name": "toy", "version": 1, "source": catalog.name, "source_sha256": _sha(catalog)}
    meta = {"format": "symbolic-data/frozen-draws", "format_version": 1, "catalog": identity, "repeat": 1,
            "settings": SETTINGS, "problems": records}
    npz = root / "toy" / "repeat-1.npz"
    np.savez(npz, _meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), **arrays)
    files = {"1": {"path": "toy/repeat-1.npz", "bytes": npz.stat().st_size, "sha256": _sha(npz)}}
    (root / "manifest.json").write_text(json.dumps(
        {"format": "symbolic-data/frozen-draws", "format_version": 1, "settings": SETTINGS, "repeats": [1],
         "rendered_with": {}, "acceptance": {"attempts_sha256": "a" * 64, "rule": "the test's rule"},
         "catalogs": {"toy": {**identity, "problems": 3, "kinds": {}, "ids": None, "placeholders": {}, "files": files}}}))
    return catalog, root


def _board(tmp_path: Path, release: tuple[Path, Path], ridge: dict[str, float]) -> Path:
    """A release run config as a board writes it: one experiment per catalog (here two over the same one), each with
    a ladder the replay takes the first rung of. Floats are written with a dot: YAML reads ``1e-09`` as a string."""
    catalog, draws = release
    experiments = {}
    for name, value in ridge.items():
        experiments[name] = {
            "data_source": {"catalog": str(catalog), "sampling": {"n_support": 8, "n_validation": 4, "noise": 0.0},
                            "draws": {"root": str(draws), "repeat": 1}},
            "model_adapter": {"type": "subprocess", "worker": "example", "python": sys.executable,
                              "simplipy_engine": "acj-4-llm_0.15", "config_provenance": "harness_tuned", "timeout": 120,
                              "hang_log": str(tmp_path / "release_logs" / f"{name}.jsonl"),
                              "options": {"ridge": {"__sweep__": [value, 1000000.0]}}},
            "runner": {"limit": None, "candidates": False, "output": {"__sweep__": [str(tmp_path / f"{name}_r1.pkl"),
                                                                                    str(tmp_path / f"{name}_r2.pkl")]}}}
    path = tmp_path / "board.yaml"
    path.write_text(_sweeps(experiments))
    return path


def _sweeps(experiments: dict) -> str:
    """The config as YAML with ``!sweep`` tags, as the shipped configs write their ladders."""
    lines = ["experiments:"]
    for name, block in experiments.items():
        ds, ma, ru = block["data_source"], block["model_adapter"], block["runner"]
        lines += [f"  {name}:",
                  f"    data_source: {json.dumps(ds)}",
                  "    model_adapter:",
                  *[f"      {k}: {json.dumps(v)}" for k, v in ma.items() if k != "options"],
                  "      options:",
                  "        ridge: !sweep",
                  "          name: ladder",
                  f"          values: {json.dumps(ma['options']['ridge']['__sweep__'])}",
                  "    runner:",
                  *[f"      {k}: {json.dumps(v)}" for k, v in ru.items() if k != "output"],
                  "      output: !sweep",
                  "        name: ladder",
                  f"        values: {json.dumps(ru['output']['__sweep__'])}"]
    return "\n".join(lines) + "\n"


def _replay(tmp_path: Path, board: Path, out: str) -> dict:
    method, config = replay_config(str(board), problems=2, out_dir=tmp_path / out)
    assert method == "subprocess:example"
    path = tmp_path / f"{out}.yaml"
    path.write_text(yaml.safe_dump(config))
    for benchmark in Benchmark.runs_from_config(str(path)):
        benchmark.run(verbose=False, progress=False)
    return answers(tmp_path / out)


def test_the_replay_config_takes_the_first_rung_and_the_first_problems(tmp_path, release):
    board = _board(tmp_path, release, {"one": 0.5, "two": 0.5})
    method, config = replay_config(str(board), problems=2, out_dir=tmp_path / "out")
    assert method == "subprocess:example" and set(config["experiments"]) == {"one", "two"}
    one = config["experiments"]["one"]
    assert one["model_adapter"]["options"] == {"ridge": 0.5}                  # the first rung
    assert one["runner"]["limit"] == 2 and one["runner"]["candidates"] is False
    assert one["runner"]["output"] == str(tmp_path / "out" / "subprocess_example" / "board__one.pkl")
    assert one["data_source"]["draws"]["root"] == str(release[1])              # the release's own draws
    assert one["model_adapter"]["hang_log"] == str(tmp_path / "out" / "subprocess_example" / "logs" / "board__one.hangs.jsonl")
    with pytest.raises(ValueError, match="problems must be >= 1"):
        replay_config(str(board), problems=0, out_dir=tmp_path)
    _, some = replay_config(str(board), problems=2, out_dir=tmp_path / "out", experiments=["two"])
    assert list(some["experiments"]) == ["two"]
    with pytest.raises(ValueError, match="experiments the config lacks: three"):
        replay_config(str(board), problems=2, out_dir=tmp_path, experiments=["two", "three"])


def test_the_same_code_repeats_its_answers_and_a_moved_answer_shows_by_row(tmp_path, release):
    board = _board(tmp_path, release, {"one": 0.5, "two": 0.5})
    first, second = _replay(tmp_path, board, "r1"), _replay(tmp_path, board, "r2")
    (method,) = first
    assert method == "subprocess:example"
    assert sorted(first[method]["rows"]) == ["board__one/a/0", "board__one/b/1", "board__two/a/0", "board__two/b/1"]
    assert first[method]["digest"] == second[method]["digest"] == digest(first[method]["rows"])
    assert first[method]["processors"] and first[method]["processors"] != ["None"]   # where the rows ran
    frozen = probe(first, second)
    assert frozen == {method: first[method]["digest"]}
    assert check(frozen, second) == {"moved": [], "missing": [], "unrepeatable": [], "new": []}
    moved = _replay(tmp_path, _board(tmp_path, release, {"one": 1000.0, "two": 0.5}), "r3")   # one experiment's answers move
    rows = compare(first, moved)[method]
    assert rows == {"differ": ["board__one/a/0", "board__one/b/1"], "missing": [], "added": []}
    assert check(frozen, moved)["moved"] == [method]                                       # the gate fails
    assert probe(first, moved) == {method: UNREPEATABLE}            # runs that disagree cannot be frozen


def test_missing_and_added_rows_are_reported():
    then = {"m": {"rows": {"e/a/0": {"x": 1}, "e/b/1": {"x": 2}}}}
    now = {"m": {"rows": {"e/a/0": {"x": 1}, "e/c/2": {"x": 3}}}}
    assert compare(then, now) == {"m": {"differ": [], "missing": ["e/b/1"], "added": ["e/c/2"]}}


def test_an_unrepeatable_method_is_named_not_compared_and_a_missing_one_fails():
    frozen = {"a": "1" * 16, "b": UNREPEATABLE, "c": "3" * 16}
    now = {"a": {"digest": "1" * 16}, "b": {"digest": "9" * 16}, "d": {"digest": "4" * 16}}
    assert check(frozen, now) == {"moved": [], "missing": ["c"], "unrepeatable": ["b"], "new": ["d"]}
    assert unrepeatable(frozen) == ["b"] and unrepeatable({"a": "1" * 16}) == []


def _script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("answer_replay_script", Path(__file__).parents[1] / "scripts" / "answer_replay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_check_fails_on_a_moved_or_missing_method_and_passes_as_frozen(tmp_path, monkeypatch, capsys):
    from srbf import frozen_paths

    rows = {"board__one/a/0": {"predicted_expression": "x1"}}
    frozen = {"m": digest(rows), "u": UNREPEATABLE}
    monkeypatch.setattr(frozen_paths, "FROZEN", {"2026-12.dev_9": {"answers": frozen}})
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps({"m": {"rows": rows, "digest": digest(rows)}}))
    moved_rows = {"board__one/a/0": {"predicted_expression": "x1 + 1"}}
    moved = tmp_path / "moved.json"
    moved.write_text(json.dumps({"m": {"rows": moved_rows, "digest": digest(moved_rows)}}))
    main = _script().main
    assert main(["check", str(reference), "--frozen", "2026-12.dev_9"]) == 0
    assert "unrepeatable: u" in capsys.readouterr().out
    assert main(["check", str(moved), "--frozen", "2026-12.dev_9", "--reference", str(reference)]) == 1
    out = capsys.readouterr().out
    assert "moved: m" in out and "m differ: board__one/a/0" in out
    empty = tmp_path / "empty.json"
    empty.write_text("{}")
    assert main(["check", str(empty), "--frozen", "2026-12.dev_9"]) == 1          # a frozen method missing
    assert main(["check", str(reference), "--frozen", "2026-12.dev_0"]) == 1      # no answers frozen


def test_the_frozen_set_holds_the_answers_and_the_offline_check_leaves_them_alone():
    from srbf.answer_path import check_frozen, freeze

    group = {"pysr": "0" * 16, "subprocess:dso": UNREPEATABLE}
    entry = freeze(answers=group)
    assert entry["answers"] == group and "answers" not in freeze()
    assert check_frozen(entry).ok and not check_frozen(entry).new


def test_the_subset_rule_spreads_evenly_and_the_list_reads_back(tmp_path):
    names = [f"c{i:02d}" for i in range(88)]
    picked = pick(reversed(names), 15)                  # the order given does not matter
    assert len(picked) == 15 == len(set(picked)) and picked[0] == "c00" and picked == sorted(picked)
    assert pick(names[:3], 15) == names[:3]             # fewer than n: all of them
    path = tmp_path / "subset.txt"
    path.write_text("# 15 of the formula part\nc00\n\nc05  # a comment\n")
    assert read_experiments(path) == ["c00", "c05"]


def test_the_release_subset_is_committed_and_frozen():
    """Every candidate replays the same 30 experiments: the list is in the checkout, and the frozen set holds its bytes."""
    from srbf.answer_path import FROZEN_FILES

    repo = Path(__file__).parents[1]
    path = repo / "configs" / "answer_replay" / "2026-12.txt"
    names = read_experiments(path)
    assert len(names) == 30 == len(set(names))
    assert any(path in set(repo.glob(pattern)) for pattern in FROZEN_FILES)
