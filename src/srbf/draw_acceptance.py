"""Accepting frozen draws: each problem keeps the first seeded attempt on which its own formula can be recognized.

With one draw per problem, a draw on which the true formula cannot be recovered wastes the problem for every method.
symbolic-data draws attempt ``k = 1, 2, ...`` of a problem from its own seed (``symbolic_data.draws.CatalogDraws``):
only what the benchmark leaves to chance changes between attempts (input points, random constants, per-run values),
never the formula or its fixed constants. This module judges each attempt in that order and writes the attempts
document symbolic-data renders with (``symbolic-data render-draws --attempts``). An attempt is accepted when

(a) every target is finite and the FVU is defined on the fitting and on the held-out points (the targets vary: a draw
    on which they vary is preferred, ruling of 2026-12-05; a constant one is kept only as attempt 1 of a problem none
    of whose attempts is accepted);
(b) at some restart, srbf's oracle (:mod:`srbf.oracle`: the ground truth with its constants refitted, no checkpoint
    involved) reaches numeric recovery on the held-out points (``is_perfect_fit``), and
(c) srbf's judge recognizes that restart's refitted formula (``symbolic_recovery``).

The oracle runs restart by restart, restart ``r`` from the seed ``(seed, r)``, and stops at the first restart that
passes both (b) and (c) (:func:`srbf.oracle.first_recovery`): the check only asks whether the formula can be recovered
from the draw, and the first success answers that. An attempt fails only when none of its ``n_restarts`` restarts
passes both, so that its verdict records the draw and not the luck of one restart: where the constants of a law are
not identifiable from the data (only their product or ratio is), restarts land on different members of the family of
equivalent constants, and the judge recognizes some of them and not others. An attempt gets at most
:data:`srbf.headline.T_MAX` (1,000) CPU seconds, measured on the machine that runs the check and not calibrated to the
reference machine; at the cap the restart in flight is abandoned and the attempt fails. The cap is the one part of a
verdict that does not repeat: an attempt that reaches it stops at whatever restart this machine's CPU seconds allow,
so two runs (on other machines, under another load, or with the plan laid out otherwise) can stop it at different
restarts. Every other verdict depends only on the draw, the seeds and the software. A failed attempt's kind is the
first check it fails: ``placeholder``, ``not_finite`` or ``fvu_undefined`` (a), ``no_prediction`` (no restart
converged), ``numeric`` (no restart reproduced the held-out points), ``symbolic`` (some did, none was recognized) or
``time`` (the cap came first).

The first accepted attempt within the render's ``max_trials`` is kept. When none is accepted, attempt 1 is kept and
the problem is flagged ``formula_inherent``. The attempts document records, for every checked problem, the kind of
each failed attempt in order (``failures``) and its ``outcome`` (:data:`OUTCOMES`): ``accepted`` or
``formula_inherent``. No problem is dropped for its outcome, including one none of whose attempts passed (a) because
its targets are the same number on every point of a split (a formula that saturates, underflows or cancels to a
constant in float64 on the benchmark's inputs): a constant target is "a problem of the evaluation metric, not the problem itself"
(ruling of 2026-12-05). Such a problem keeps attempt 1 and the flag like any other; the metrics that divide by the
targets' variance are undefined on that split and the others score it (docs/metrics.md). A formula-inherent problem's
attempt 1 may have failed (a), and is kept all the same. Formulas that are constant by construction and data problems
are not checked. symbolic-data never imports srbf: the two meet in
``CatalogDraws.draw`` and the attempts document.

Every problem is an independent task: a run can be split into shards (``shard=(k, n)``), each with a journal of its
own, and :func:`merge_journals` writes the attempts document from the shards' journals. The journal holds one line per
attempt, so a shard stopped in the middle of a problem resumes at that problem's next attempt.

The layout of a run changes when an attempt is judged, never what it yields: attempt ``k`` of a problem draws from that
problem's own seed, restart ``r`` of the oracle starts from ``(seed, r)``, and nothing is seeded by shard, worker or
position. A problem's attempts run one after another (the first accepted one stops it; a formula-inherent problem runs
all ``max_trials``), so the longest problem bounds a run's wall time, and every ``n``-th problem of the plan in
catalog order hands a shard whatever long problems fall to it. ``longest_first`` orders the plan by the seconds an
earlier run took per problem (:func:`journal_seconds`), longest first, before it is sharded: each shard then gets an
even share of the long problems and starts them first.

Re-checking with another engine. Every verdict depends on the SimpliPy engine: symbolic-data compiles the formula
with it, the oracle fits and canonicalizes with it, and the judge reads the ground truth and the refits with it. So
that a new engine (new rule files) can be checked without the oracle, each journal line keeps its ``evidence``
(:meth:`OracleCheck.evidence`): the judge's identity (the engine's name, the fingerprint of the rule sets it serves,
srbf's judge fingerprint), the ground truth's canonical forms (:data:`TRUTH_FORMS`) and every restart the judge read,
with its refit as the judge read it and the judge's two verdicts on it (all of those it did not recognize up to
:data:`KEPT_RECOVERIES`, the one it recognized, and the count of all of them). It is collected after the attempt's
timing is taken and changes no verdict and no choice; a journal written before it still resumes and merges.
:func:`recheck_acceptance` (``scripts/recheck_acceptance.py``) takes the run's journals and the new engine and, for
each problem,

1. draws every journaled attempt again with the new engine and compares the ground truth's canonical forms: where one
   differs, the oracle would fit another formula, and the problem needs the oracle again (``rerun``, ``truth``);
2. otherwise judges the kept refits again (:meth:`OracleCheck.rejudge`) and recomputes each attempt's verdict;
3. makes the choice again: it stands (``unchanged``), it changes (``changes``, with the new choice), or the journal
   cannot settle it (``rerun``, ``undetermined``, from ``resume_at``: refits the journal does not keep, or restarts and
   attempts that never ran, might now decide it).

It reads the run's files and writes only its report. It relies on two facts: with the ground truth's canonical forms
unchanged, the oracle fits the same candidate from the same seeds, so its refits are the ones the journal keeps; and
whether a refit reproduces the held-out points does not depend on the engine, so the restarts the old judge never read
would not be read by the new one either. Under the engine the run used, it changes nothing. Only the problems it
lists as ``changes`` or ``rerun`` need their acceptance run again, and their draws rendered again.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from srbf.headline import T_MAX

#: The rule, as the attempts document and the draws' manifest record it.
RULE = ("the first seeded attempt (1..max_trials) whose targets are finite with a defined FVU on both sides, on which "
        "srbf's oracle (the ground truth with its constants refitted, restart by restart from seeded starting values, "
        "at most {n_restarts} restarts) reaches, at some restart, numeric recovery on the held-out points with a refitted "
        "formula srbf's judge recognizes, stopping at the first such restart, within {time_cap:g} CPU seconds of the "
        "machine running the check; otherwise attempt 1, flagged formula_inherent. Constant formulas and data problems "
        "are not checked.")

ACCEPTED = "accepted"
#: Why an attempt is not accepted, in the order the rule checks: (a), (b), (c). ``symbolic``: some restart recovered
#: the held-out points numerically, and the judge recognized none of those restarts' formulas.
REASONS = ("placeholder", "not_finite", "fvu_undefined", "no_prediction", "numeric", "symbolic", "time")
#: The failure kind of an attempt that reached its CPU-time cap.
TIME = "time"
#: A checked problem's outcome, as the attempts document records it (``outcome``): an attempt was accepted, or none was
#: (attempt 1, flagged ``formula_inherent``; ``failures`` says why each attempt failed). Neither drops the problem.
OUTCOMES = ("accepted", "formula_inherent")
#: The most restarts per attempt the journal keeps among those that recovered the held-out points numerically and that
#: the judge did not recognize (the first ones, in restart order). The restart it recognized is always kept, and the
#: journal counts every restart the judge read, so a re-check knows when the kept ones are not all of them.
KEPT_RECOVERIES = 16
#: The ground truth's canonical forms a journal line keeps (``evidence.truth``, :meth:`OracleCheck.truth`).
TRUTH_FORMS = ("skeleton", "expression", "judged", "candidate")


class AttemptTimeout(BaseException):
    """Raised inside an attempt when it reaches its CPU-time cap. A ``BaseException``, so that no ``except Exception``
    on the way (the oracle's candidate path has several) can swallow it."""


@contextmanager
def cpu_time_cap(seconds: float | None) -> Iterator[None]:
    """Raise :class:`AttemptTimeout` in the block once the process has spent ``seconds`` of CPU time in it (user and
    system time of the whole process, on this machine, as :func:`time.process_time` reads it). None: no cap. The signal
    comes from the profiling timer, which counts whole scheduler ticks: on a core shared with other processes it runs a
    few percent ahead of the CPU time spent, so a signal that comes early sets the timer again for what is left. The
    timer and the previous signal handler are restored on every way out; no thread or process is started. The main
    thread only (the signal is delivered there).

    The block must call the capped work, not loop itself. Python runs signal handlers where a loop jumps back, and for a
    loop written directly in a ``with`` or ``try`` that jump lies outside what the block catches (CPython 3.12 and 3.13):
    the exception then gets past the ``except`` around the block. Raised in a called function it is always caught."""
    if seconds is None:
        yield
        return
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("cpu_time_cap needs the main thread, where the profiling signal is delivered")
    armed = [True]

    def expire(signum: int, frame: Any) -> None:
        if not armed[0]:
            return
        left = end - time.process_time()
        if left > 0:
            signal.setitimer(signal.ITIMER_PROF, max(left, 1e-6))
            return
        armed[0] = False
        raise AttemptTimeout()

    previous = signal.signal(signal.SIGPROF, expire)
    end = time.process_time() + float(seconds)
    signal.setitimer(signal.ITIMER_PROF, max(float(seconds), 1e-6))
    try:
        yield
    finally:
        armed[0] = False
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, previous)


class _One:
    """A problem source of one problem, so that the problem reaches the adapter as a run's would."""

    def __init__(self, problem: Any) -> None:
        self.problem = problem

    def __iter__(self) -> Any:
        yield self.problem

    def size_hint(self) -> int:
        return 1


def _tokens(tokens: Any) -> list[str] | None:
    """A token sequence as JSON keeps it (strings, as the judge reads them), or None."""
    return None if tokens is None else [str(token) for token in tokens]


def _refused(problem: Any) -> str | None:
    """The (a) check that refuses a problem before its targets are judged: ``placeholder``, ``not_finite``, or None."""
    if getattr(problem, "is_placeholder", False):
        return "placeholder"
    if not (np.isfinite(problem.y_support).all() and np.isfinite(problem.y_validation).all()):
        return "not_finite"
    return None


def engine_fingerprint(engine: Any) -> str | None:
    """The first 16 hex digits of the sha256 of what a SimpliPy engine serves: its operators and every rule set it holds
    (the f64 set and, where loaded, the real and the permissive one), i.e. its rule files as loaded. Two engines with
    the same fingerprint canonicalize alike. None for no engine."""
    if engine is None:
        return None
    digest = hashlib.sha256(json.dumps(sorted((str(k), int(v)) for k, v in dict(engine.operator_arity).items())).encode())
    for name in ("simplification_rules", "real_simplification_rules", "permissive_simplification_rules"):
        digest.update(json.dumps([name, getattr(engine, name, None)], default=list).encode())
    return digest.hexdigest()[:16]


class OracleCheck:
    """The acceptance test of one attempt: ``check(problem) -> "accepted"`` or the first reason (:data:`REASONS`) it fails.

    ``adapter`` is an ``oracle`` adapter (:class:`srbf.model_adapters.OracleAdapter`): its engine, its refinement
    settings (whose ``n_restarts`` is the most restarts an attempt gets), its ranking and its seed. ``judge_engine`` is the
    engine srbf's judge runs with (``srbf table``'s default, ``acj-4-llm_0.15``). Every restart whose answer recovers the
    held-out points numerically is judged; the first one the judge recognizes accepts the attempt. ``time_cap`` is the
    most CPU seconds an attempt gets (:data:`srbf.headline.T_MAX`; None: no cap): at the cap the restart in flight is
    abandoned and the attempt fails with :data:`TIME`. ``spent`` holds the restarts the last attempt took.

    :meth:`evidence` gives what the journal keeps of the last attempt for a later re-check (:func:`recheck_acceptance`):
    the ground truth's canonical forms (:meth:`truth`) and every restart the judge read, with its refitted formula and
    the judge's two verdicts on it (at most ``kept_recoveries`` of the restarts it did not recognize). Collecting it
    changes nothing the check decides; :meth:`rejudge` reads a kept refit again with this check's judge.
    """

    def __init__(self, adapter: Any, judge_engine: Any, engine_name: str | None = None,
                 time_cap: float | None = T_MAX, kept_recoveries: int = KEPT_RECOVERIES) -> None:
        self.adapter = adapter
        self.judge_engine = judge_engine
        #: the judge engine's name, so that a worker drawing the attempts with the same engine can share it
        self.engine_name = engine_name
        self.time_cap = time_cap
        self.kept_recoveries = int(kept_recoveries)
        self.spent = 0
        #: every restart of the last attempt the judge read: its kept record, or None where it was not kept
        self._judged: list[dict[str, Any] | None] = []
        self._unrecognized = 0          # the kept records the judge did not recognize
        #: the judge's canonical skeleton of the last attempt's ground truth, once the check judged its targets
        self._truth_judged: list[str] | None = None
        self._identity: dict[str, Any] | None = None

    def _judge(self, record: Mapping[str, Any]) -> Callable[[str], Any]:
        from srbf.table import judge_snapshot

        judged = judge_snapshot({key: [value] for key, value in record.items()}, engine=self.judge_engine)

        def first(key: str) -> Any:
            values = judged.get(key)
            return None if values is None else values[0]

        return first

    def __call__(self, problem: Any) -> str:
        self.spent = 0
        self._judged, self._truth_judged, self._unrecognized = [], None, 0
        try:
            with cpu_time_cap(self.time_cap):
                return self._check(problem)
        except AttemptTimeout:
            return TIME

    def _count(self, restarts: int) -> None:
        self.spent = restarts

    def _sample(self, problem: Any) -> Any:
        """``problem`` as the oracle adapter receives it in a run (an ``EvaluationSample``)."""
        from srbf.data_sources import CatalogSource

        source = CatalogSource(_One(problem))
        source.prepare(adapter=self.adapter)
        return next(iter(source))

    def _targets(self, sample: Any) -> Callable[[str], Any]:
        """The judge on the sample without a prediction: whether its FVU is defined, and the ground truth's canonical
        skeleton (``skeleton_simplified``)."""
        return self._judge({**sample.clone_metadata(), "prediction_success": False})

    def _note(self, refit: Mapping[str, Any], numeric: bool, symbolic: bool) -> None:
        """Keep one restart the judge read (:data:`KEPT_RECOVERIES`): a single append, so that a cap firing here leaves
        the count of restarts read and the kept records consistent."""
        recognized = numeric and symbolic
        keep = recognized or self._unrecognized < self.kept_recoveries
        # first_recovery counts a restart (on_restart) before it asks whether the judge recognizes it
        self._judged.append({"restart": self.spent - 1, **refit, "numeric": numeric, "symbolic": symbolic} if keep else None)
        if keep and not recognized:
            self._unrecognized += 1

    def _check(self, problem: Any) -> str:
        from srbf.model_adapters import OracleAdapter
        from srbf.oracle import first_recovery

        refused = _refused(problem)
        if refused is not None:
            return refused
        sample = self._sample(problem)
        # whether the FVU is defined is a property of the targets: the judge says so before the oracle runs
        targets = self._targets(sample)
        self._truth_judged = _tokens(targets("skeleton_simplified"))
        if targets("fit_quality_undefined_fit") or targets("fit_quality_undefined_val"):
            return "fvu_undefined"
        y_fit = sample.y_support_noisy if sample.y_support_noisy is not None else sample.y_support

        def recognized(fit: Any) -> bool:
            record = OracleAdapter.answer(sample.clone_metadata(), sample, fit)
            # the refit as the judge reads it, copied before the judge does
            refit = {"prefix": _tokens(record.get("predicted_expression_prefix")),
                     "skeleton": _tokens(record.get("predicted_skeleton_prefix")),
                     "infix": record.get("predicted_expression"), "constants": list(record.get("predicted_constants") or [])}
            judged = self._judge(record)
            numeric, symbolic = bool(judged("numeric_recovery_val")), bool(judged("symbolic_recovery"))
            self._note(refit, numeric, symbolic)
            return numeric and symbolic

        recovery = first_recovery(
            list(sample.metadata.get("expression") or []), sample.x_support, y_fit, sample.x_validation,
            sample.y_validation, engine=self.adapter.get_simplipy_engine(), refine=self.adapter.refine,
            ranking=self.adapter.ranking, seed=self.adapter.seed or 0,
            variable_names=sample.metadata.get("variable_names"), accept=recognized, on_restart=self._count)
        self.spent = recovery.restarts
        if recovery.recovered:
            return ACCEPTED
        if recovery.numeric:
            return "symbolic"
        return "numeric" if recovery.answered else "no_prediction"

    # ---------------------------------------------------------------------------------- evidence for a re-check
    def identity(self) -> dict[str, Any]:
        """The judge this check runs: the judge engine's name, the fingerprints (:func:`engine_fingerprint`) of the judge
        engine and of the oracle's engine (which fits and canonicalizes the refits), and srbf's judge fingerprint
        (:func:`srbf.table.judge_fingerprint`: the judge's code and the libraries it runs). Computed once."""
        if self._identity is None:
            from srbf.table import judge_fingerprint

            oracle = self.adapter.get_simplipy_engine() if self.adapter is not None else None
            rules = engine_fingerprint(self.judge_engine)
            self._identity = {"engine": self.engine_name, "rules": rules,
                              "oracle_rules": rules if oracle is self.judge_engine else engine_fingerprint(oracle),
                              "srbf_judge": judge_fingerprint(self.engine_name) if self.engine_name else None}
        return self._identity

    def truth(self, problem: Any, *, checked: bool = True, judged: list[str] | None = None) -> dict[str, Any]:
        """The ground truth's canonical forms (:data:`TRUTH_FORMS`) as an attempt meets them: the ``skeleton`` and the
        ``expression`` symbolic-data compiled the formula to (with the draws' engine), the judge's canonical skeleton
        of it (``judged``: what a refit's skeleton must equal) and the candidate the oracle fits (``candidate``: its
        fittable literals free). ``judged`` and ``candidate`` are None for a problem the rule does not check
        (``checked`` False) or whose data (a) refuses before the judge reads them. ``judged`` passes the form the
        check already computed."""
        from srbf.oracle import oracle_candidate

        forms: dict[str, Any] = {"skeleton": _tokens(getattr(problem, "skeleton", None)),
                                 "expression": _tokens(getattr(problem, "expression", None)), "judged": None, "candidate": None}
        if not checked or _refused(problem) is not None:
            return forms
        forms["judged"] = judged if judged is not None else _tokens(self._targets(self._sample(problem))("skeleton_simplified"))
        if forms["expression"]:
            forms["candidate"] = _tokens(oracle_candidate(forms["expression"], self.adapter.get_simplipy_engine()))
        return forms

    def evidence(self, problem: Any, *, checked: bool = True) -> dict[str, Any] | None:
        """What the journal keeps of the last attempt (``problem``) for a re-check: ``judge`` (:meth:`identity`),
        ``truth`` (:meth:`truth`) and, for a checked attempt, ``n_restarts`` (the oracle's budget), ``n_judged`` (the
        restarts the judge read: those whose answer reproduced the held-out points) and ``recoveries``, the kept ones
        in restart order, each with its ``restart`` index, its refitted formula as the judge read it (``prefix``: the
        prefix tokens with the constants as the refit spelled them; ``skeleton``; ``infix``; ``constants`` at float64
        precision) and the judge's verdicts ``numeric`` (``numeric_recovery_val``) and ``symbolic``
        (``symbolic_recovery``). Called after the attempt's timing is taken. None without a judge engine."""
        if self.judge_engine is None:
            return None
        record: dict[str, Any] = {"judge": self.identity(),
                                  "truth": self.truth(problem, checked=checked, judged=self._truth_judged if checked else None)}
        if checked:
            judged = list(self._judged)
            record.update(n_restarts=getattr(getattr(self.adapter, "refine", None), "n_restarts", None),
                          n_judged=len(judged), recoveries=[entry for entry in judged if entry is not None])
        return record

    def rejudge(self, sample: Any, refit: Mapping[str, Any]) -> bool:
        """The judge's ``symbolic_recovery`` on a kept refit (an entry of ``evidence.recoveries``) of ``sample``'s
        problem: the record the check judged, rebuilt from the sample's metadata and the refit as the judge read it.
        The judge's symbolic verdict reads no other field of the answer; its numeric verdict compares the refit's
        predictions with the held-out targets, which no engine changes, and is taken from the journal."""
        record = {**sample.clone_metadata(), "prediction_success": True, "predicted_expression": refit.get("infix"),
                  "predicted_expression_prefix": list(refit["prefix"]), "predicted_skeleton_prefix": list(refit["skeleton"]),
                  "predicted_constants": list(refit.get("constants") or [])}
        return bool(self._judge(record)("symbolic_recovery"))


def oracle_adapter_config(config: str | os.PathLike[str], *, n_restarts: int, seed: int,
                          experiment: str | None = None) -> dict[str, Any]:
    """The oracle's ``model_adapter`` block from a reference config (an experiment of the oracle's scaling config), at
    ``n_restarts`` restarts and seeded."""
    from srbf import config as run_config
    from srbf.sweep import resolve_sweeps

    raw = run_config.load_run_config(str(config))
    experiments = raw.get("experiments") or {}
    chosen = run_config.select_experiment(raw, experiment or (next(iter(experiments)) if experiments else None))
    resolved, _ = resolve_sweeps(chosen)[0]
    adapter = dict(run_config.extract_run_section(resolved)["model_adapter"])
    if adapter.get("type") != "oracle":
        raise ValueError(f"{config}: not an oracle config (model_adapter.type: oracle)")
    adapter.update(n_restarts=int(n_restarts), seed=int(seed))
    return adapter


def oracle_check(config: str, n_restarts: int = 1024, seed: int = 0, judge_engine: str = "acj-4-llm_0.15",
                 experiment: str | None = None, time_cap: float | None = T_MAX,
                 kept_recoveries: int = KEPT_RECOVERIES) -> OracleCheck:
    """An :class:`OracleCheck` built from the oracle's reference config (picklable through ``functools.partial``)."""
    from simplipy import SimpliPyEngine

    from srbf import config as run_config

    block = oracle_adapter_config(config, n_restarts=n_restarts, seed=seed, experiment=experiment)
    adapter = run_config.build_model_adapter(block)
    # one engine per process where the oracle's engine is the judge's (a loaded engine holds its rule set in memory)
    engine = (adapter.get_simplipy_engine() if str(block.get("simplipy_engine")) == judge_engine
              else SimpliPyEngine.load(judge_engine, install=True))
    return OracleCheck(adapter, engine, engine_name=judge_engine, time_cap=time_cap, kept_recoveries=kept_recoveries)


# ------------------------------------------------------------------------------------------------ the attempt loop
_WORKER: dict[str, Any] = {}


#: The thread pools of the numerical libraries; a worker gets one core, the pool of workers is the parallelism.
_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _init_worker(check_factory: Callable[[], Callable[[Any], str]], settings: Any, one_thread: bool = True) -> None:
    if one_thread:
        try:
            import torch
            torch.set_num_threads(1)
        except ImportError:  # pragma: no cover - torch is optional: srbf's fitter does not need it
            pass
    _WORKER.clear()
    _WORKER.update(check=check_factory(), settings=settings, draws={})


def _catalog(ref: str) -> Any:
    from symbolic_data.draws import CatalogDraws

    cache: dict[str, Any] = _WORKER["draws"]
    if ref not in cache:
        if len(cache) >= 8:                      # tasks come catalog by catalog: keep the few in use
            cache.pop(next(iter(cache)))
        settings, check = _WORKER["settings"], _WORKER["check"]
        shared = _WORKER.get("draws_engine")              # a re-check draws with the new engine, whatever its name
        if shared is None and getattr(check, "engine_name", None) == settings.simplipy_engine:
            shared = check.judge_engine
        cache[ref] = CatalogDraws(ref, settings, simplipy_engine=shared)
    return cache[ref]


#: One judged attempt as the journal holds it: ``{catalog, eq_id, repeat, attempt, verdict, timing}``, and ``evidence``
#: where the check gives it (:meth:`OracleCheck.evidence`; journals written before it have none). ``verdict`` is
#: :data:`ACCEPTED`, a :data:`REASONS` entry, or None for a problem the rule does not apply to (attempt 1, then done).
Attempt = dict[str, Any]


def judge_attempt(ref: str, row: int, repeat: int, attempt: int) -> Attempt:
    """Attempt ``attempt`` of problem ``row`` of catalog ``ref`` in ``repeat``, judged by the worker's check."""
    from symbolic_data.draws import needs_check

    start, cpu = time.perf_counter(), time.process_time()
    draws = _catalog(ref)
    check = _WORKER["check"]
    draw = draws.draw(row, repeat, attempt)
    checked = attempt > 1 or needs_check(draw.kind, draw.problem)
    verdict = check(draw.problem) if checked else None
    # the oracle's restarts, when the check counts them (OracleCheck.spent)
    restarts = int(getattr(check, "spent", 0) or 0) if verdict is not None else 0
    entry = {"catalog": draws.name, "eq_id": draws.ids[row], "repeat": int(repeat), "attempt": int(attempt), "verdict": verdict,
             "timing": {"seconds": time.perf_counter() - start, "cpu_seconds": time.process_time() - cpu, "restarts": restarts}}
    # after the timing: what the journal keeps for a re-check is not part of the attempt, and cannot stop the run
    evidence = getattr(check, "evidence", None)
    if callable(evidence):
        try:
            kept = evidence(draw.problem, checked=checked)
        except Exception as exc:  # noqa: BLE001 - a line without usable evidence is re-run by a re-check, not lost
            kept = {"error": f"{type(exc).__name__}: {exc}"}
        if kept is not None:
            entry["evidence"] = kept
    return entry


def _attempt_task(task: tuple[str, int, int, int]) -> Attempt:
    return judge_attempt(*task)


def problem_choice(attempts: Mapping[int, Attempt], max_trials: int) -> tuple[bool, dict[str, Any] | None, int]:
    """A problem's state from its judged attempts (by attempt number): ``(done, choice, next attempt)``. ``choice`` is
    what the attempts document lists, None for a problem the rule does not apply to: the attempt kept, the flag, the
    kind of each failed attempt and the ``outcome`` (:data:`OUTCOMES`). When no attempt is accepted, attempt 1 is kept,
    flagged ``formula_inherent``, whatever the attempts failed (a problem none of whose attempts passed (a) included)."""
    failures: list[str] = []
    for k in range(1, int(max_trials) + 1):
        entry = attempts.get(k)
        if entry is None:
            return False, None, k
        verdict = entry["verdict"]
        if verdict is None:
            return True, None, k
        if verdict == ACCEPTED:
            return True, {"attempt": k, "formula_inherent": False, "failures": failures, "outcome": "accepted"}, k
        failures.append(str(verdict))
    return True, {"attempt": 1, "formula_inherent": True, "failures": failures, "outcome": "formula_inherent"}, int(max_trials)


def choice_outcome(choice: Mapping[str, Any]) -> str:
    """A problem's outcome (:data:`OUTCOMES`) from its entry of an attempts document, derived from the flag for a
    document written before the field."""
    if "outcome" in choice:
        return str(choice["outcome"])
    return "formula_inherent" if choice.get("formula_inherent") else "accepted"


def _timing(attempts: Mapping[int, Attempt]) -> dict[str, float]:
    return {key: sum(a["timing"].get(key, 0) for a in attempts.values()) for key in ("seconds", "cpu_seconds", "restarts")}


#: The journal's layout, in its header: one line per attempt (a journal of another layout is refused).
JOURNAL = "draw-acceptance-attempts/1"


def _read_journal(path: Path, repair: bool = True) -> tuple[dict[str, Any], list[Attempt]]:
    """A journal's header and the attempts it holds. A last line cut short when the run stopped is dropped from the
    file (``repair``; else only from what is returned), so that the next attempt starts a line of its own."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines:
        raise ValueError(f"{path} is empty: not a journal")
    if not text.endswith("\n"):
        lines = lines[:-1]
        if repair:
            path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    done: list[Attempt] = []
    for line in lines[1:]:
        try:
            done.append(json.loads(line))
        except json.JSONDecodeError:           # a line cut short by an earlier stop, before this repair existed
            continue
    return json.loads(lines[0]), done


def _journal(path: Path, header: dict[str, Any]) -> list[Attempt]:
    """The attempts a journal already holds (after checking that it was written for this run), or none."""
    if not path.exists():
        path.write_text(json.dumps(header) + "\n", encoding="utf-8")
        return []
    found, done = _read_journal(path)
    if found != header:
        raise ValueError(f"{path} was written for other catalogs, settings, another rule, another shard, another plan "
                         f"order or another journal layout; use another journal")
    return done


def journal_seconds(journals: Sequence[str | os.PathLike[str]]) -> dict[tuple[str, str, int], float]:
    """Each problem's seconds over its journaled attempts, keyed by ``(catalog name, eq_id, repeat)``, from the journals
    of an earlier run (any run: the times only order a plan, :func:`accept_draws` ``longest_first``). An attempt
    journaled twice counts once."""
    seconds: dict[tuple[str, str, int], float] = {}
    for key, attempts in _by_problem([a for path in journals for a in _read_journal(Path(path), repair=False)[1]]).items():
        seconds[key] = sum(float(a.get("timing", {}).get("seconds", 0)) for a in attempts.values())
    return seconds


def _longest_first(tasks: list[tuple[str, int, int]], keys: Mapping[tuple[str, int, int], tuple[str, str, int]],
                   seconds: Mapping[tuple[str, str, int], float]) -> tuple[list[tuple[str, int, int]], str, int]:
    """The tasks ordered by ``seconds`` (per problem key), longest first; a problem without a time goes first (its time is
    unknown, so it is taken as the longest), and ties keep the plan's order. Also the order's id for the journal header
    and the number of problems without a time."""
    ranked = sorted(range(len(tasks)), key=lambda i: (-seconds.get(keys[tasks[i]], float("inf")), i))
    ordered = [tasks[i] for i in ranked]
    digest = hashlib.sha256(json.dumps([list(keys[task]) for task in ordered]).encode("utf-8")).hexdigest()[:16]
    return ordered, f"longest-first:{digest}", sum(keys[task] not in seconds for task in tasks)


def _plan(refs: Sequence[str], settings: Any, ids: Mapping[str, Sequence[str]], engine: Any = None) -> tuple[
        dict[str, Any], dict[str, list[str]], list[tuple[str, int, int]], dict[tuple[str, int, int], tuple[str, str, int]]]:
    """Every catalog of ``refs`` (its source and, per repeat, the attempts to fill), its problems in order, and the
    tasks: one per problem and repeat, keyed by ``(catalog name, eq_id, repeat)``. ``engine``: a loaded engine to read
    the catalogs with (the settings' engine by default)."""
    from symbolic_data.draws import CatalogDraws

    from simplipy import SimpliPyEngine

    catalogs: dict[str, Any] = {}
    order: dict[str, list[str]] = {}
    tasks: list[tuple[str, int, int]] = []
    keys: dict[tuple[str, int, int], tuple[str, str, int]] = {}
    if engine is None:                     # the problem lists need it loaded once
        engine = SimpliPyEngine.load(settings.simplipy_engine, install=True)
    for ref in refs:
        draws = CatalogDraws(ref, settings, simplipy_engine=engine)
        if draws.name in catalogs:
            raise ValueError(f"two catalogs are named {draws.name!r}")
        rows = draws.rows(ids.get(ref, ids.get(draws.name, ids.get(Path(ref).stem))))
        catalogs[draws.name] = {"source_sha256": draws.identity["source_sha256"], "attempts": {str(r): {} for r in settings.repeats}}
        order[draws.name] = [draws.ids[row] for row in rows]
        for repeat in settings.repeats:
            for row in rows:
                tasks.append((ref, row, repeat))
                keys[(ref, row, repeat)] = (draws.name, draws.ids[row], repeat)
    return catalogs, order, tasks, keys


def _header(settings: Any, rule: str, catalogs: Mapping[str, Any], order: Mapping[str, list[str]],
            shard: tuple[int, int] | None, plan_order: str | None = None) -> dict[str, Any]:
    """A journal's first line. ``plan_order`` (the id of a ``longest_first`` order) decides which problems a shard holds,
    so a journal resumes only under the order it was written with; a run in the plan's own order writes no such key,
    as journals always did."""
    header = {"journal": JOURNAL, "settings": settings.record(), "repeats": list(settings.repeats), "rule": rule,
              "catalogs": {name: entry["source_sha256"] for name, entry in catalogs.items()},
              "problems": {name: len(problems) for name, problems in order.items()}}
    if shard is not None:
        header["shard"] = list(shard)
    if plan_order is not None:
        header["plan_order"] = plan_order
    return header


def _by_problem(attempts: Sequence[Attempt]) -> dict[tuple[str, str, int], dict[int, Attempt]]:
    """Attempts grouped by problem and numbered; an attempt journaled twice keeps its first result."""
    grouped: dict[tuple[str, str, int], dict[int, Attempt]] = {}
    for entry in attempts:
        grouped.setdefault((entry["catalog"], entry["eq_id"], int(entry["repeat"])), {}).setdefault(int(entry["attempt"]), entry)
    return grouped


def _document(out: str | os.PathLike[str], catalogs: dict[str, Any], order: Mapping[str, list[str]],
              problems: Mapping[tuple[str, str, int], Mapping[int, Attempt]], settings: Any, rule: str) -> dict[str, Any]:
    """Write the attempts document of the finished ``problems`` to ``out`` and return the summary (without the wall
    time)."""
    from symbolic_data.draws import ATTEMPTS_FORMAT

    seconds: dict[str, dict[str, dict[str, float]]] = {}
    for (name, eq_id, repeat), attempts in problems.items():
        done, choice, _next = problem_choice(attempts, settings.max_trials)
        if not done:
            continue
        seconds.setdefault(name, {})[eq_id] = _timing(attempts)
        if choice is not None:
            catalogs[name]["attempts"][str(repeat)][eq_id] = choice
    for name, entry in catalogs.items():                  # the catalog's order, whatever order the workers finished in
        rank = {eq_id: i for i, eq_id in enumerate(order[name])}
        entry["attempts"] = {r: {eq_id: per[eq_id] for eq_id in sorted(per, key=rank.__getitem__)} for r, per in entry["attempts"].items()}
    doc = {"format": ATTEMPTS_FORMAT, "format_version": 1, "settings": settings.record(), "repeats": list(settings.repeats),
           "rule": rule, "catalogs": catalogs}
    Path(out).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    chosen = [c for entry in catalogs.values() for per in entry["attempts"].values() for c in per.values()]
    return {"problems": sum(len(v) for v in seconds.values()), "checked": len(chosen),
            "later_attempt": sum(c["attempt"] > 1 for c in chosen), "formula_inherent": sum(c["formula_inherent"] for c in chosen),
            "time": sum(c["failures"].count(TIME) for c in chosen), "seconds": seconds}


def accept_draws(refs: Sequence[str], out: str | os.PathLike[str], *, check_factory: Callable[[], Callable[[Any], str]],
                 rule: str, settings: Any = None, ids: Mapping[str, Sequence[str]] | None = None, jobs: int = 1,
                 journal: str | os.PathLike[str] | None = None, shard: tuple[int, int] | None = None,
                 longest_first: Mapping[tuple[str, str, int], float] | None = None,
                 log: Callable[[str], None] = print) -> dict[str, Any]:
    """Judge every checked problem of ``refs`` and write the attempts document to ``out``; returns a summary.

    ``check_factory`` builds the check once per worker process (a picklable callable, such as
    ``functools.partial(oracle_check, ...)``). ``ids`` restricts a catalog (by ref or name) to a frozen subset, as the
    render will. The document lists every catalog, and in it every checked problem with the attempt it keeps, its flag
    and the kind of each failed attempt in order (``failures``, :data:`REASONS`). ``journal`` appends each attempt as it
    is judged, and a run started again on the same journal goes on where it stopped: a problem whose attempts are all
    journaled is not judged again, and one stopped in the middle resumes at its next attempt. ``shard=(k, n)`` judges
    only the problems ``k, k + n, k + 2n, ...`` of the plan (every problem of every catalog, repeat by repeat): shards
    are independent runs, each with a journal of its own, and :func:`merge_journals` writes the document of all of
    them. ``longest_first`` (seconds per ``(catalog name, eq_id, repeat)``, as :func:`journal_seconds` reads them from
    an earlier run) orders the plan longest first before it is sharded; the journal header records the order, and the
    document is the same in any order (module docstring). The summary adds each problem's seconds, CPU seconds and the
    oracle's restarts, summed over its attempts (not in the document, which a rerun with the same software reproduces),
    and the number of attempts that hit the cap.
    """
    from symbolic_data.draws import DrawsSettings

    settings = settings or DrawsSettings()
    catalogs, order, tasks, keys = _plan(refs, settings, dict(ids or {}))
    plan_order = None
    if longest_first is not None:
        tasks, plan_order, unknown = _longest_first(tasks, keys, longest_first)
        log(f"plan ordered longest first by an earlier run's seconds ({plan_order}; {unknown} of {len(tasks)} problems "
            f"without a time go first)")
    if shard is not None:
        k, n = (int(v) for v in shard)
        if not 0 <= k < n:
            raise ValueError(f"shard {k}/{n}: the shard index must be in 0..{n - 1}")
        tasks = tasks[k::n]
    problems: dict[tuple[str, str, int], dict[int, Attempt]] = {keys[task]: {} for task in tasks}
    handle = None
    if journal is not None:
        mine = set(problems)
        for key, attempts in _by_problem(_journal(Path(journal), _header(settings, rule, catalogs, order, shard,
                                                                         plan_order))).items():
            if key in mine:
                problems[key].update(attempts)
        handle = open(journal, "a", encoding="utf-8")
    task_of = {keys[task]: task for task in tasks}
    pending: list[tuple[str, int, int, int]] = []
    for key, attempts in problems.items():
        done, _choice, nxt = problem_choice(attempts, settings.max_trials)
        if not done:
            pending.append((*task_of[key], nxt))
    if journal is not None:
        log(f"{len(problems) - len(pending)} problems from the journal, {len(pending)} to judge "
            f"({sum(1 for t in pending if t[3] > 1)} of them resume at a later attempt)")

    def record(entry: Attempt) -> tuple[str, int, int, int] | None:
        """Journal one attempt; the problem's next attempt, or None when it is done."""
        key = (entry["catalog"], entry["eq_id"], int(entry["repeat"]))
        problems[key][int(entry["attempt"])] = entry
        if handle is not None:
            handle.write(json.dumps(entry) + "\n")
            handle.flush()
        done, _choice, nxt = problem_choice(problems[key], settings.max_trials)
        return None if done else (*task_of[key], nxt)

    started = time.perf_counter()
    try:
        if jobs > 1 and pending:
            import multiprocessing
            from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

            # the workers read these when they import numpy and torch, before any initializer runs
            saved = {variable: os.environ.get(variable) for variable in _THREAD_VARIABLES}
            os.environ.update({variable: "1" for variable in _THREAD_VARIABLES})
            with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_init_worker, initargs=(check_factory, settings)) as pool:
                running = {pool.submit(_attempt_task, task) for task in pending}
                for variable, value in saved.items():
                    if value is None:
                        os.environ.pop(variable, None)
                    else:
                        os.environ[variable] = value
                finished = 0
                while running:
                    done_now, running = wait(running, return_when=FIRST_COMPLETED)
                    for future in done_now:
                        follow = record(future.result())
                        if follow is not None:          # the problem's next attempt, behind the queued ones
                            running.add(pool.submit(_attempt_task, follow))
                        else:
                            finished += 1
                            if finished % 500 == 0:
                                log(f"{finished}/{len(pending)} problems judged ({time.perf_counter() - started:.0f} s)")
        elif pending:
            _init_worker(check_factory, settings, one_thread=False)
            for task in pending:
                step: tuple[str, int, int, int] | None = task
                while step is not None:
                    step = record(_attempt_task(step))
    finally:
        if handle is not None:
            handle.close()
    return {**_document(out, catalogs, order, problems, settings, rule), "wall_seconds": time.perf_counter() - started}


def merge_journals(refs: Sequence[str], out: str | os.PathLike[str], journals: Sequence[str | os.PathLike[str]], *,
                   rule: str, settings: Any = None, ids: Mapping[str, Sequence[str]] | None = None) -> dict[str, Any]:
    """The attempts document of a run split into shards, from the shards' journals; returns the summary.

    ``refs``, ``rule``, ``settings`` and ``ids`` are the run's. Every journal must have been written for them (any shard
    of them, in any plan order), and together they must finish every problem of the plan; an attempt journaled twice keeps its first
    result. Raises ``ValueError`` naming what is missing or does not belong.
    """
    from symbolic_data.draws import DrawsSettings

    settings = settings or DrawsSettings()
    catalogs, order, _tasks, keys = _plan(refs, settings, dict(ids or {}))
    expected = _header(settings, rule, catalogs, order, None)
    attempts: list[Attempt] = []
    for path in journals:
        header, done = _read_journal(Path(path))
        if {key: value for key, value in header.items() if key not in ("shard", "plan_order")} != expected:
            raise ValueError(f"{path} was written for other catalogs, settings, another rule or another journal layout")
        attempts.extend(done)
    grouped = _by_problem(attempts)
    problems = {key: grouped.get(key, {}) for key in keys.values()}
    missing = [key for key, per in problems.items() if not problem_choice(per, settings.max_trials)[0]]
    if missing:
        raise ValueError(f"{len(missing)} of {len(keys)} problems are not finished in any journal, e.g. {missing[:3]}")
    return _document(out, catalogs, order, problems, settings, rule)


# ------------------------------------------------------------------------------------------------ the re-check
#: The verdict of an attempt that the evidence its journal line keeps cannot settle under another judge.
UNDETERMINED = "undetermined"
#: The re-check's report (:func:`recheck_acceptance`).
RECHECK_FORMAT = "srbf/acceptance-recheck"
#: A problem's state in the report: its choice stands; it changes (the report gives the new one); or its oracle must
#: run again, from ``resume_at``.
RECHECK_STATUSES = ("unchanged", "changes", "rerun")
#: Why: ``truth`` (the ground truth's canonical form differs on some attempt: the oracle fits another formula, so no
#: stored refit stands for it), ``undetermined`` (the kept refits cannot settle an attempt the choice depends on, or
#: the choice depends on an attempt the journal does not hold), ``no_evidence`` (a line written before the journal kept
#: evidence, or whose evidence could not be collected), ``rejudged`` (the new judge's verdicts on the kept refits change
#: the choice).
RECHECK_REASONS = ("truth", "undetermined", "no_evidence", "rejudged")


def _rejudged_verdict(check: OracleCheck, sample: Any, entry: Attempt, identity: Mapping[str, Any]) -> tuple[str, list[int], int]:
    """An attempt's verdict under ``check``'s judge from the refits its journal line keeps, the restarts whose symbolic
    verdict changed, and the number re-judged. Only ``accepted``, ``symbolic`` and ``time`` depend on the judge's
    reading of a refit; every other verdict stands as it is (the truth being unchanged).

    An attempt's verdict stands when the judge gives every kept refit its old verdict and either every restart the old
    judge read is kept or the judge is the same (:meth:`OracleCheck.identity`). Otherwise it is accepted when a kept refit
    is now recognized (the search would stop there at the latest); it stays ``symbolic`` or ``time`` when every restart
    the old judge read is kept and none is now recognized; an accepted attempt whose recognized refit is not recognized
    any more is ``symbolic`` when its search had reached the oracle's last restart with every restart kept; anything
    else is :data:`UNDETERMINED` (restarts the journal does not keep, or never ran, might now be recognized)."""
    verdict = entry["verdict"]
    if verdict not in (ACCEPTED, "symbolic", TIME):
        return verdict, [], 0
    evidence = entry["evidence"]
    kept = list(evidence.get("recoveries") or [])
    symbolic = [check.rejudge(sample, refit) for refit in kept]
    flipped = [int(refit["restart"]) for refit, now in zip(kept, symbolic) if now != bool(refit["symbolic"])]
    complete = int(evidence.get("n_judged", len(kept))) == len(kept)
    if not flipped and (complete or evidence.get("judge") == dict(identity)):
        return verdict, flipped, len(kept)
    if any(bool(refit["numeric"]) and now for refit, now in zip(kept, symbolic)):
        return ACCEPTED, flipped, len(kept)
    if verdict in ("symbolic", TIME) and complete:
        return verdict, flipped, len(kept)
    budget = evidence.get("n_restarts")
    if verdict == ACCEPTED and complete and kept and budget is not None and max(int(r["restart"]) for r in kept) + 1 == int(budget):
        return "symbolic", flipped, len(kept)
    return UNDETERMINED, flipped, len(kept)


def _recheck_problem(check: OracleCheck, draws: Any, row: int, repeat: int, attempts: Mapping[int, Attempt],
                     max_trials: int) -> dict[str, Any]:
    """One problem of the re-check (:func:`recheck_acceptance`): its report entry."""
    from symbolic_data.draws import needs_check

    old = problem_choice(attempts, max_trials)[1]
    entry: dict[str, Any] = {"catalog": draws.name, "eq_id": draws.ids[row], "repeat": int(repeat), "status": "unchanged",
                             "reason": None, "old": old, "new": old, "resume_at": None, "detail": {},
                             "rejudged_restarts": 0, "flipped_restarts": 0}
    missing = sorted(k for k, line in attempts.items()
                     if not isinstance(line.get("evidence"), Mapping) or "truth" not in line["evidence"])
    if missing:
        return {**entry, "status": "rerun", "reason": "no_evidence", "new": None, "resume_at": 1,
                "detail": {"attempts": missing}}
    # (i) the ground truth's canonical forms, attempt by attempt, under the new engine
    problems: dict[int, Any] = {}
    differ: dict[str, list[str]] = {}
    for k in sorted(attempts):
        draw = draws.draw(row, repeat, k)
        forms = check.truth(draw.problem, checked=k > 1 or needs_check(draw.kind, draw.problem))
        old_forms = attempts[k]["evidence"]["truth"]
        changed = [form for form in TRUTH_FORMS if forms.get(form) != old_forms.get(form)]
        if changed:
            differ[str(k)] = changed
        problems[k] = draw.problem
    if differ:
        return {**entry, "status": "rerun", "reason": "truth", "new": None, "resume_at": 1, "detail": {"truth": differ}}
    # (ii) the kept refits, judged again; (iii) the choice they make
    identity = check.identity()
    verdicts: dict[int, Any] = {}
    changes: dict[str, Any] = {}
    for k in sorted(attempts):
        line = attempts[k]
        needs_sample = line["verdict"] in (ACCEPTED, "symbolic", TIME) and line["evidence"].get("recoveries")
        sample = check._sample(problems[k]) if needs_sample else None
        verdict, flipped, rejudged = _rejudged_verdict(check, sample, line, identity)
        verdicts[k] = verdict
        entry["rejudged_restarts"] += rejudged
        entry["flipped_restarts"] += len(flipped)
        if flipped or verdict != line["verdict"]:
            changes[str(k)] = {"old": line["verdict"], "new": verdict, "flipped_restarts": flipped}
    entry["detail"] = {"verdicts": changes} if changes else {}
    done, new, resume = problem_choice({k: {"verdict": v} for k, v in verdicts.items() if v != UNDETERMINED}, max_trials)
    if not done:
        return {**entry, "status": "rerun", "reason": "undetermined", "new": None, "resume_at": resume}
    if new != old:
        return {**entry, "status": "changes", "reason": "rejudged", "new": new}
    return entry


def _init_recheck_worker(engine_name: str, settings: Any) -> None:
    from simplipy import SimpliPyEngine

    from srbf.model_adapters import OracleAdapter

    engine = SimpliPyEngine.load(engine_name, install=True)
    _WORKER.clear()
    _WORKER.update(check=OracleCheck(OracleAdapter(engine, refine=None, ranking=None), engine, engine_name=engine_name,
                                     time_cap=None), settings=settings, draws={}, draws_engine=engine)


def _recheck_task(task: tuple[str, int, int, dict[int, Attempt], int]) -> dict[str, Any]:
    ref, row, repeat, attempts, max_trials = task
    return _recheck_problem(_WORKER["check"], _catalog(ref), row, repeat, attempts, max_trials)


def recheck_acceptance(refs: Sequence[str], journals: Sequence[str | os.PathLike[str]], *, engine: Any,
                       engine_name: str | None = None, ids: Mapping[str, Sequence[str]] | None = None,
                       attempts: str | os.PathLike[str] | Mapping[str, Any] | None = None,
                       out: str | os.PathLike[str] | None = None, jobs: int = 1,
                       log: Callable[[str], None] = print) -> dict[str, Any]:
    """Re-check an acceptance run with another SimpliPy engine, without running the oracle; returns the report (and
    writes it to ``out``).

    ``refs`` and ``ids`` are the run's catalogs (as for :func:`merge_journals`), ``journals`` its journals (every shard;
    together they must finish every problem), ``engine`` the new engine (a name, or a loaded engine with its
    ``engine_name``), which takes every role the run's engines had: it compiles the catalogs, it is the oracle's engine
    and the judge's. ``attempts``, when given, is the run's attempts document, which must list the choices the
    journals make. Nothing the run wrote is changed. For every problem:

    (i) each journaled attempt is drawn again with the new engine and its ground truth's canonical forms
        (:meth:`OracleCheck.truth`) are compared with those its line keeps; where any differs on any attempt, the
        oracle would fit another formula, and the problem is listed ``rerun`` (``truth``);
    (ii) otherwise the refits each line keeps are judged again (:meth:`OracleCheck.rejudge`) and the attempt's verdict
         recomputed (:func:`_rejudged_verdict`);
    (iii) the choice is made again from those verdicts (:func:`problem_choice`): ``unchanged``, ``changes`` (with the
          new choice) or ``rerun`` (``undetermined``, from ``resume_at``: an attempt the kept refits cannot settle, or
          one the journal does not hold).

    The report: ``{format, format_version, engine, journal_engines, settings, repeats, rule, counts, problems}``, a
    ``problems`` entry per problem and repeat in the plan's order: ``{catalog, eq_id, repeat, status, reason, old,
    new, resume_at, detail, rejudged_restarts, flipped_restarts}`` (:data:`RECHECK_STATUSES`,
    :data:`RECHECK_REASONS`). ``jobs`` > 1 needs the engine by name (each worker loads it).
    """
    from symbolic_data.draws import DrawsSettings, load_attempts

    from simplipy import SimpliPyEngine

    from srbf.model_adapters import OracleAdapter

    headers: list[dict[str, Any]] = []
    lines: list[Attempt] = []
    for path in journals:
        header, done = _read_journal(Path(path), repair=False)
        headers.append({key: value for key, value in header.items() if key != "shard"})
        lines.extend(done)
    if not headers:
        raise ValueError("no journal to re-check")
    run = headers[0]
    if run.get("journal") != JOURNAL or any(header != run for header in headers[1:]):
        raise ValueError("the journals were written for different runs or in another journal layout")
    settings = DrawsSettings(**run["settings"], repeats=tuple(run["repeats"]))
    name = engine if isinstance(engine, str) else engine_name
    loaded = SimpliPyEngine.load(engine, install=True) if isinstance(engine, str) else engine
    if jobs > 1 and not isinstance(engine, str):
        raise ValueError("a re-check with workers needs the engine by name")
    catalogs, order, tasks, keys = _plan(refs, settings, dict(ids or {}), engine=loaded)
    if _header(settings, run["rule"], catalogs, order, None) != run:
        raise ValueError("the journals were written for other catalogs or settings than these")
    grouped = _by_problem(lines)
    problems = {key: grouped.get(key, {}) for key in keys.values()}
    unfinished = [key for key, per in problems.items() if not problem_choice(per, settings.max_trials)[0]]
    if unfinished:
        raise ValueError(f"{len(unfinished)} of {len(keys)} problems are not finished in any journal, e.g. {unfinished[:3]}")
    if attempts is not None:
        doc, _sha = load_attempts(attempts, settings)
        for (catalog, eq_id, repeat), per in problems.items():
            mine = problem_choice(per, settings.max_trials)[1]
            listed = doc["catalogs"].get(catalog, {}).get("attempts", {}).get(str(repeat), {}).get(eq_id)
            if mine is not None and listed is not None and "outcome" not in listed:   # a document written before the field
                mine = {key: value for key, value in mine.items() if key != "outcome"}
            if listed != mine:
                raise ValueError(f"the attempts document lists another choice for {catalog}/{eq_id} (repeat {repeat}) "
                                 f"than the journals make: {listed} vs {mine}")
    work = [(ref, row, repeat, problems[keys[(ref, row, repeat)]], int(settings.max_trials)) for ref, row, repeat in tasks]
    started = time.perf_counter()
    if jobs > 1 and work:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_recheck_worker, initargs=(str(engine), settings)) as pool:
            results = list(pool.map(_recheck_task, work, chunksize=8))
        identity = OracleCheck(OracleAdapter(loaded, refine=None, ranking=None), loaded, engine_name=name).identity()
    else:
        check = OracleCheck(OracleAdapter(loaded, refine=None, ranking=None), loaded, engine_name=name, time_cap=None)
        _WORKER.clear()
        _WORKER.update(check=check, settings=settings, draws={}, draws_engine=loaded)
        results = [_recheck_task(task) for task in work]
        identity = check.identity()
    counts: dict[str, int] = {"problems": len(results), **{status: 0 for status in RECHECK_STATUSES},
                              **{f"rerun_{reason}": 0 for reason in RECHECK_REASONS if reason != "rejudged"},
                              "attempt_changes": 0, "rejudged_restarts": 0, "flipped_restarts": 0}
    for result in results:
        counts[result["status"]] += 1
        if result["status"] == "rerun":
            counts[f"rerun_{result['reason']}"] += 1
        if result["status"] == "changes" and (result["old"] or {}).get("attempt") != (result["new"] or {}).get("attempt"):
            counts["attempt_changes"] += 1
        counts["rejudged_restarts"] += result["rejudged_restarts"]
        counts["flipped_restarts"] += result["flipped_restarts"]
    seen = {json.dumps(line["evidence"]["judge"], sort_keys=True) for line in lines
            if isinstance(line.get("evidence"), Mapping) and "judge" in line["evidence"]}
    report = {"format": RECHECK_FORMAT, "format_version": 1, "engine": identity,
              "journal_engines": [json.loads(item) for item in sorted(seen)], "settings": settings.record(),
              "repeats": list(settings.repeats), "rule": run["rule"], "counts": counts, "problems": results}
    if out is not None:
        Path(out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    log(f"{counts['problems']} problems re-checked in {time.perf_counter() - started:.0f} s: {counts['unchanged']} unchanged, "
        f"{counts['changes']} change, {counts['rerun']} to run again ({counts['rerun_truth']} truth, "
        f"{counts['rerun_undetermined']} undetermined, {counts['rerun_no_evidence']} without evidence)")
    return report


__all__ = ["ACCEPTED", "JOURNAL", "KEPT_RECOVERIES", "OUTCOMES", "RECHECK_FORMAT", "RECHECK_REASONS", "RECHECK_STATUSES",
           "REASONS", "RULE", "TIME", "TRUTH_FORMS", "UNDETERMINED", "AttemptTimeout", "OracleCheck",
           "accept_draws", "choice_outcome", "cpu_time_cap", "engine_fingerprint", "journal_seconds", "judge_attempt",
           "merge_journals",
           "oracle_adapter_config", "oracle_check", "problem_choice", "recheck_acceptance"]
