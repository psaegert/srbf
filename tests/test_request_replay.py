"""The request replay (srbf.request_replay): each worker method's requests and stored records, replayed against a
recording worker, move when srbf hands a method other data or reads its answer otherwise, from srbf's code or from a
library's, and stay put on every machine."""
from __future__ import annotations

from pathlib import Path

import pytest

from srbf import subprocess_adapter
from srbf.answer_path import answer_paths, shipped_methods
from srbf.request_replay import replay, worker_blocks

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = {"type": "subprocess", "worker": "example", "simplipy_engine": "acj-4-llm_0.15"}


@pytest.mark.skipif(not (REPO / "configs").is_dir(), reason="needs the checkout's configs")
def test_every_worker_method_is_replayed() -> None:
    blocks = worker_blocks(REPO)
    assert set(blocks) == {key for key, (_, worker) in shipped_methods().items() if worker}
    assert blocks["pysr"]["type"] == "pysr" and blocks["flash_ansr_worker"]["type"] == "flash_ansr_worker"
    assert blocks["subprocess:tisr"]["worker"] == "tisr"


def test_the_recorder_answers_through_the_real_runner_and_the_run_judges_its_candidates() -> None:
    digest, records = replay(EXAMPLE)
    rows, judged = records[:3], records[3]["candidates"]
    assert all(record["prediction_success"] for record in rows)
    assert all(len(record["request_sha256"]) == 64 for record in rows)
    assert "fit_time" not in rows[0] and "candidates_judge_time" not in rows[0]
    answer = rows[0]["predicted_expression_prefix"]          # the rules the answer reaches
    assert {"/", "sin", "log", "pow"} <= set(answer) and any(token.startswith("-") for token in answer)
    assert [entry["row"] for entry in judged] == [0, 1]      # the warm-up problem is no row
    assert all(len(entry["expressions"]) == 2 and all(entry["prefixes"]) for entry in judged)
    assert replay(EXAMPLE)[0] == digest


def test_a_changed_request_moves_the_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    before = replay(EXAMPLE)[0]
    real = subprocess_adapter._json_meta
    monkeypatch.setattr(subprocess_adapter, "_json_meta", lambda record: {**real(record), "added": 1})
    assert replay(EXAMPLE)[0] != before


def test_a_library_change_moves_the_digest_and_no_fingerprint(monkeypatch: pytest.MonkeyPatch) -> None:
    before = replay(EXAMPLE)[0]
    fingerprints = {key: path.digest for key, path in answer_paths().items()}
    real = subprocess_adapter.normalize_expression
    monkeypatch.setattr(subprocess_adapter, "normalize_expression", lambda prefix: list(real(prefix))[::-1])
    assert replay(EXAMPLE)[0] != before
    assert {key: path.digest for key, path in answer_paths().items()} == fingerprints


def test_a_changed_price_moves_the_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    from srbf import candidates

    before = replay(EXAMPLE)[0]
    real = candidates.pricer
    monkeypatch.setattr(candidates, "pricer", lambda engine: lambda *a, **k: real(engine)(*a, **k) + 1.0)
    assert replay(EXAMPLE)[0] != before


def test_an_option_moves_the_digest() -> None:
    assert replay({**EXAMPLE, "options": {"a": 1}})[0] != replay({**EXAMPLE, "options": {"a": 2}})[0]


def test_the_root_does_not_move_the_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    block = {**EXAMPLE, "options": {"model_path": "{{ROOT}}/models/x"}}
    monkeypatch.setenv("SRBF_ROOT", "/one/machine")
    first = replay(block)[0]
    monkeypatch.setenv("SRBF_ROOT", "/another")
    assert replay(block)[0] == first
