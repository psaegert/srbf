"""Request replay: what srbf hands each worker method, and what it stores from the method's answer, replayed on fixed
problems against a worker that records instead of fitting.

The answer-path fingerprints (:mod:`srbf.answer_path`) cover srbf's code; the code srbf calls into (numpy, SimpliPy,
symbolic-data) is covered by its lock, by version. This replay covers it by behaviour, where it matters: for every
method srbf runs in a worker (``pysr``, ``flash_ansr_worker``, ``subprocess:<worker>``) it builds the adapter from the
method's first shipped config rung, as ``srbf run`` builds it, points it at :data:`RECORDER` (a worker script that
speaks the real protocol through the real worker runner), runs the fixed problems of :func:`replay_samples` through
it, and hashes two things per problem:

- the ``fit`` request the worker received: the points, the targets, the validation points, the column names, the
  problem's metadata and the method's options;
- the record srbf stores from the recorder's fixed answer: the answer's reading and spelling, the predictions srbf
  computes, the FVUs (floats to 12 significant digits, the fit time left out);
- the candidates as the run judges and stores them (:meth:`srbf.benchmark.Benchmark._record_candidates` with the
  run's :class:`~srbf.benchmark.RunRecorder`, into a store of its own): each one as written and as read, its
  price in bits, its FVUs, its status and the judge's reason (the judge's identity and time left out).

The fixed answer is written to reach the reading and pricing rules a SimpliPy release can change: a fraction constant,
powers, a unary inside a unary, a division and a negative constant (:data:`ANSWER`); the second candidate is the plain
``1.5*x1 + 0.25``.

So a change in how srbf builds a request, reads an answer or judges it, whether in srbf's code or in a library it
calls, moves the method's replay digest. The in-process methods (E2E, NeSymReS, the oracle, the baselines) have no
worker to stand in for; their fingerprints and locks cover them.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np

#: The recorder's answer, in the first two column names ``a`` and ``b``.
ANSWER = "-0.75*sin(log({a}**2 + 1))/({b}**2 + 3) + 1/3*{b}**3"
#: The recording worker: it answers every problem with :data:`ANSWER`, hands over the answer and ``1.5*a + 0.25`` as
#: its candidates, and returns the sha256 of the request it received (canonical JSON) in ``extra``.
RECORDER = '''\
import hashlib
import json

ANSWER = %r


def fit(x, y, *, x_val, variables, meta, options, state):
    request = {"x": x, "y": y, "x_val": x_val, "variables": variables, "meta": meta, "options": options}
    digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    answer = ANSWER.format(a=variables[0], b=variables[1])
    plain = "1.5*%%s + 0.25" %% variables[0]
    return {"expression": answer, "candidates": [answer, plain], "extra": {"request_sha256": digest}}
''' % ANSWER

#: Record fields that differ between two runs of the same request.
VOLATILE = frozenset({"fit_time", "candidates_judge_time", "judge_time"})
#: The keys of a shipped config's ``model_adapter`` block that place the worker on a machine (its working directory,
#: its log); the replay runs the recorder in srbf's own interpreter, without them.
PLACEMENT = ("cwd", "worker_log")
#: What ``{{ROOT}}`` stands for during a replay, so that a path in a method's options reads the same on every machine.
REPLAY_ROOT = "/srbf-root"


def replay_samples() -> list[Any]:
    """The fixed problems: two seeded laws (two columns, and three columns of which the law uses two), rows 0 and 1 of
    the replay, and srbf's warm-up problem, which is no row (a run neither records nor judges it)."""
    from srbf.core import EvaluationSample
    from srbf.warmup import warmup_sample

    rng = np.random.default_rng(20261208)
    samples = []
    for row, (name, columns) in enumerate((("replay-two-columns", 2), ("replay-three-columns", 3))):
        x = rng.uniform(-2.0, 2.0, size=(48, columns))
        x_val = rng.uniform(-2.0, 2.0, size=(12, columns))

        def law(rows: np.ndarray) -> np.ndarray:
            return (2.0 * rows[:, 0] - 0.5 * rows[:, 1] + 1.0).reshape(-1, 1)

        variables = [f"x{i + 1}" for i in range(columns)]
        samples.append(EvaluationSample(
            x_support=x, y_support=law(x), x_validation=x_val, y_validation=law(x_val),
            metadata={"eq_id": name, "benchmark_eq_id": name, "variables": variables, "eval_row_index": row,
                      "skeleton": ["+", "-", "*", "2", "x1", "*", "0.5", "x2", "1"]}))
    samples.append(warmup_sample())
    return samples


def _canonical(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _canonical(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0])) if k not in VOLATILE}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, np.ndarray):
        return _canonical(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if not math.isfinite(number) else float(f"{number:.12g}")
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def worker_blocks(repo: Path, root: Path | None = None) -> dict[str, dict[str, Any]]:
    """For every worker method this srbf ships, the ``model_adapter`` block it is replayed with: the block of its first
    shipped config rung, or, for a worker no config names, ``{type: subprocess, worker: W}`` with the SimpliPy engine
    the shipped configs name first. The configs are read in the order a release runs them: the newest release's board
    configs (``configs/evaluation/release-<tag>/``) first, then every other config by path, so a method is replayed with
    the block its board runs."""
    from srbf.answer_path import _adapter_blocks, _load_yaml, shipped_methods
    from srbf.sweep import resolve_sweeps

    methods = {key: tw for key, tw in shipped_methods(root).items() if tw[1]}
    blocks: dict[str, dict[str, Any]] = {}
    engine = None
    configs = repo / "configs"
    paths = [path for path in configs.rglob("*") if path.is_file() and path.suffix in (".yaml", ".yml")]
    releases = sorted({parts[1] for parts in (path.relative_to(configs).parts for path in paths)
                       if len(parts) > 2 and parts[0] == "evaluation" and parts[1].startswith("release-")},
                      reverse=True)

    def order(path: Path) -> tuple[int, int, Path]:
        parts = path.relative_to(configs).parts
        if parts[0] == "evaluation" and len(parts) > 2 and parts[1] in releases:
            return 0, releases.index(parts[1]), path
        return 1, 0, path

    for path in sorted(paths, key=order):
        for run, _ in resolve_sweeps(_load_yaml(path)):
            for block in _adapter_blocks(run, []):
                declared = str(block.get("type", "")).lower()
                key = declared if declared != "subprocess" else f"subprocess:{block.get('worker')}"
                engine = engine or block.get("simplipy_engine")
                if key in methods and key not in blocks:
                    blocks[key] = dict(block)
    for key, (adapter_type, worker) in methods.items():
        if key not in blocks:
            blocks[key] = {"type": "subprocess", "worker": worker, "simplipy_engine": engine}
    return dict(sorted(blocks.items()))


def _judged(store: Path) -> list[dict[str, Any]]:
    """The candidate store's sets, row by row, as the run stored them (without the judge's identity and time)."""
    from srbf.candidates import load_candidates

    return [_canonical({"row": row, "expressions": judged.expressions, "prefixes": judged.prefixes,
                        "reasons": judged.reasons, "bits": judged.bits, "fvu_fit": judged.fvu_fit,
                        "fvu_val": judged.fvu_val, "own": judged.own, "formula_fvu_fit": judged.formula_fvu_fit,
                        "formula_fvu_val": judged.formula_fvu_val, "replaced_fit": judged.replaced_fit,
                        "replaced_val": judged.replaced_val, "status": judged.status, "prediction": judged.prediction,
                        "notation": judged.notation, "variables": judged.variables, "meta": judged.meta,
                        "extras": judged.extras})
            for row, judged in sorted(load_candidates(store).items())]


def replay(block: Mapping[str, Any], samples: list[Any] | None = None) -> tuple[str, list[dict[str, Any]]]:
    """Run ``samples`` (default :func:`replay_samples`) through the adapter ``block`` builds, with the recorder as its
    worker, and judge and store the candidates of every row as a run does; return the digest (16 hex digits) and the
    canonical records and candidate sets it hashes."""
    from srbf.benchmark import Benchmark, RunRecorder
    from srbf.config import build_model_adapter
    from srbf.paths import ROOT_ENV_VAR

    samples = replay_samples() if samples is None else samples
    root_before = os.environ.get(ROOT_ENV_VAR)
    os.environ[ROOT_ENV_VAR] = REPLAY_ROOT
    try:
        with tempfile.TemporaryDirectory() as tmp:
            recorder = Path(tmp) / "recorder_worker.py"
            recorder.write_text(RECORDER)
            adapter = build_model_adapter({**block, "python": sys.executable, **{key: None for key in PLACEMENT}})
            adapter.worker = recorder
            store = Path(tmp) / "candidates"
            judge = RunRecorder(store, engine=adapter.get_simplipy_engine(), tag="replay")
            adapter.prepare()
            records = []
            try:
                for sample in samples:
                    record = dict(adapter.evaluate_sample(sample).to_mapping())
                    if sample.metadata.get("eval_row_index") is not None:
                        Benchmark._record_candidates(judge, sample, record)
                    records.append(_canonical(record))
            finally:
                adapter.close()
                judge.close()
            records.append({"candidates": _judged(store)})
    finally:
        if root_before is None:
            os.environ.pop(ROOT_ENV_VAR, None)
        else:
            os.environ[ROOT_ENV_VAR] = root_before
    text = json.dumps(records, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16], records


def replay_digests(repo: Path, root: Path | None = None) -> dict[str, str]:
    """The replay digest of every worker method (:func:`worker_blocks`, :func:`replay`)."""
    return {key: replay(block)[0] for key, block in worker_blocks(repo, root).items()}
