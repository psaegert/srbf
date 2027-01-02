"""The benchmark driver: run a model adapter over a problem source, one problem after another.

``Benchmark.run`` is a PLAIN SERIAL loop -- iterate the source, evaluate each problem, append the
record, checkpoint every ``save_every``, honour ``limit``/resume. There is deliberately NO
cross-problem overlap: a benchmark runs the model on one problem at a time so per-problem wall-clock
timing is meaningful and uncontended (the inference-speed pipeline, if any, lives inside the model's
own per-problem inference, not here).

The source and adapter are duck-typed (the source yields problems and may expose ``size_hint`` /
``prepare``; the adapter exposes ``prepare`` and ``evaluate_sample(problem) -> record``), so this
driver is model- and data-layer-agnostic.

After each problem the driver takes the method's candidates out of the record, judges them and
stores them next to the result file (:class:`RunRecorder`), outside the time
the method is measured for. The store opens before the method is prepared: a store that cannot be
opened, or an adapter without an engine to judge with, fails the run before anything is fitted
(``runner.candidates: false`` runs without candidates).

Setup before the clock (docs/fairness.md): building the adapter and its ``prepare`` happen before
the first problem, and with ``runner.warmup`` srbf's warm-up problem (:mod:`srbf.warmup`) goes
through the method's fit before it, its answer discarded. A worker-backed adapter is armed with the
warm-up before it starts its first worker, and repeats it in every worker it starts. The seconds of
all of it go into ``__meta__['setup']``.
"""
from __future__ import annotations

import dataclasses
import os
import time
import traceback
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np
from tqdm import tqdm

from srbf.candidates import (CANDIDATE_FIELDS, CandidateRecorder, Judgement, ProblemKey, StoreInUse, _newest, candidate_store_path,
                             problem_key)
from srbf.process_death import MethodUnavailable
from srbf.provenance import run_changes, run_record, run_settings
from srbf.result_checks import OtherRun, listed
from srbf.store import ResultStore
from srbf.shards import shard_logs, shard_output_path, shard_share
from srbf.own_prediction import no_values
from srbf.paths import substitute_root_path


#: Why a problem has no answer (``error_class``): the method failed it, it ran out of time or hung (the method's
#: failure too, kept apart), or the method never got to answer because of the harness, the worker's environment or
#: the run's config. Rows of the last kind are not the method's misses: a run with any is to be rerun.
ERROR_CLASSES = ("method", "timeout", "infra")


def record_error_class(record: dict[str, Any]) -> None:
    """``error_class`` for a row: None with an answer or for a placeholder (a problem never posed); otherwise what the
    adapter set, and ``"method"`` where it set nothing."""
    if record.get("prediction_success") or record.get("placeholder"):
        record["error_class"] = None
        return
    record["error_class"] = record.get("error_class") or "method"
    if record["error_class"] not in ERROR_CLASSES:
        raise ValueError(f"error_class is {record['error_class']!r}, not one of {ERROR_CLASSES}")


#: Who left a problem's other input columns out, when a method read fewer than it was handed (``inputs_cut_by``).
INPUTS_CUT_BY = ("method", "srbf")


def record_inputs(record: dict[str, Any], problem: Any) -> None:
    """The row's input columns.

    ``n_inputs`` is how many columns the problem hands the method. ``inputs_used`` lists the indices of those the
    method read, ``n_inputs_used`` counts them, and ``inputs_cut_by`` says who left the others out: ``"method"`` (the
    method itself, such as E2E's selection of ten columns or a Flash-ANSR model's encoder width) or ``"srbf"`` (srbf,
    for a method that would fail on more columns and has no rule of its own, such as NeSymReS's three), None when it
    read every column. An adapter reports them when it reads fewer columns: ``inputs_used`` names the columns, and
    ``inputs_cut_by`` (default ``"method"``) says whose cut it was. A method that chooses its columns without saying
    which reports only ``n_inputs_used``; its row keeps ``inputs_used`` None (RILS-ROLS's 200 of a wider problem). srbf's
    own cut always names its columns. A problem the method answered without such a report had every column read. On a
    problem without an answer only what the adapter reported is recorded, and the fields it did not report stay None.
    """
    x = getattr(problem, "x_support", None)
    if x is None or getattr(problem, "is_placeholder", False):
        for key in ("n_inputs", "n_inputs_used", "inputs_used", "inputs_cut_by"):
            record.setdefault(key, None)
        return
    x = np.asarray(x)
    n = int(x.shape[1]) if x.ndim == 2 else 1
    record["n_inputs"] = n
    used = record.get("inputs_used")
    count = record.get("n_inputs_used")
    if used is None and count is not None:
        if int(count) >= n:
            used = range(n)                       # every column read
        else:                                     # a count of the method's own choice, its columns not named
            if (record.get("inputs_cut_by") or "method") != "method":
                raise ValueError("a cut by srbf names its columns (inputs_used), not only their count")
            record["n_inputs_used"], record["inputs_used"], record["inputs_cut_by"] = int(count), None, "method"
            return
    if used is None and not record.get("prediction_success"):
        for key in ("n_inputs_used", "inputs_used", "inputs_cut_by"):
            record.setdefault(key, None)
        return
    used = [int(i) for i in (range(n) if used is None else used)]
    if any(i < 0 or i >= n for i in used) or len(set(used)) != len(used):
        raise ValueError(f"inputs_used {used} are not distinct columns of a problem with {n}")
    record["inputs_used"], record["n_inputs_used"] = used, len(used)
    if len(used) == n:
        record["inputs_cut_by"] = None
    else:
        record["inputs_cut_by"] = record.get("inputs_cut_by") or "method"
        if record["inputs_cut_by"] not in INPUTS_CUT_BY:
            raise ValueError(f"inputs_cut_by is {record['inputs_cut_by']!r}, not one of {INPUTS_CUT_BY}")


def check_candidates_setting(value: Any) -> bool | str:
    """``runner.candidates``: true (the default: next to the output file), false (not stored) or a directory."""
    if isinstance(value, bool) or (isinstance(value, str) and value):
        return value
    raise ValueError(f"runner.candidates is true, false or a directory, got {value!r}")


def check_warmup_setting(value: Any) -> bool:
    """``runner.warmup``: whether srbf's warm-up problem runs through the method before the first timed problem (and
    again after every worker restart). False by default; the timing ladder turns it on."""
    if isinstance(value, bool):
        return value
    raise ValueError(f"runner.warmup is true or false, got {value!r}")


def check_judge_candidates_setting(value: Any) -> bool:
    """``runner.judge_candidates``: whether the run judges the candidates it stores (true, the default) or leaves that to
    ``srbf rejudge`` (false), which predicts with each of them again. The answers are scored in the run either way."""
    if isinstance(value, bool):
        return value
    raise ValueError(f"runner.judge_candidates is true or false, got {value!r}")


def check_failures_setting(value: Any) -> bool:
    """``runner.check_failures``: whether a run asks, after problems in a row without an answer, if the method still
    works (:class:`_FailureCheck`). False by default; the configs of a release turn it on."""
    if isinstance(value, bool):
        return value
    raise ValueError(f"runner.check_failures is true or false, got {value!r}")


#: Problems in a row without an answer after which ``runner.check_failures`` sends the warm-up problem: first after
#: ``CHECK_AFTER``, then each time their number has doubled, and at the latest ``CHECK_EVERY`` problems after the last
#: check (fewer than the 100 crashes in a row a release config allows, a count that an answered check resets).
CHECK_AFTER = 3
CHECK_EVERY = 48
#: How often a check asks before the machine is at fault. A method that tries a single random formula per problem misses
#: the warm-up problem by chance too: with one draw a prior sampler does so in 126 of 200 tries, so one question would
#: stop a run that works, and 32 in a row do it less than once in a million checks.
CHECK_TRIES = 32
#: Seconds after which a check starts no further try. Fits that take minutes search long enough to find the warm-up law.
CHECK_SECONDS = 600.0


class _FailureCheck:
    """Tells a method that fails its problems from a machine it cannot work on (``runner.check_failures``).

    A lost GPU or a broken environment looks like a method that fails every problem. So after :data:`CHECK_AFTER`
    problems in a row without an answer the method gets srbf's warm-up problem, an easy law of two inputs, until it
    answers: at most :data:`CHECK_TRIES` times, and no further try after :data:`CHECK_SECONDS`. When it answers, the
    failures are its own. When it does not, they say nothing about the method: :class:`MethodUnavailable` stops the run,
    and their rows are not kept. While the failures go on the question comes again, at growing distances
    (:data:`CHECK_EVERY`), and once more at the end of the run. The log names every check with the number of tries.

    ``confirmed`` is the number of the store's rows that count: all but the failures not asked about yet. Only these are
    saved, so a run that is killed in the middle runs the others again."""

    def __init__(self, evaluate: Callable[[Any], Any], rows: int, log: Callable[[str], None] = lambda line: None) -> None:
        self.evaluate, self.confirmed, self.log = evaluate, rows, log
        self.unanswered, self.next_check = 0, CHECK_AFTER
        self.checks: list[dict[str, Any]] = []

    def row(self, record: Mapping[str, Any], rows: int) -> None:
        """The run has recorded ``record``; the store holds ``rows`` rows. A placeholder is no problem the method was
        given. An answer the method cannot predict with is none here: its prediction may not work on this machine."""
        if record.get("prediction_success") and not no_values(record):
            self.unanswered, self.next_check = 0, CHECK_AFTER
        elif not record.get("placeholder"):
            self.unanswered += 1
            if self.unanswered >= self.next_check:
                self.ask(rows)
                self.next_check = self.unanswered + min(self.unanswered, CHECK_EVERY)
        if self.unanswered == 0:
            self.confirmed = rows

    def ask(self, rows: int) -> None:
        """Send the warm-up problem, until it is answered, when there are failures that nothing confirms yet."""
        from srbf.warmup import run_warmup, warmup_sample

        if self.confirmed == rows:
            return
        gone = False

        def evaluate(sample: Any) -> Any:
            nonlocal gone
            try:
                return self.evaluate(sample)
            except MethodUnavailable:                          # no worker is left to ask, or someone stopped it
                gone = True
                raise

        started, tries, broken = time.monotonic(), 0, True
        while broken and not gone and tries < CHECK_TRIES and (not tries or time.monotonic() - started < CHECK_SECONDS):
            outcome = run_warmup(evaluate, warmup_sample())
            tries, broken = tries + 1, outcome["warmup_error"] is not None
        self.checks.append({"after_unanswered": self.unanswered, "rows": rows, "tries": tries,
                            "rows_dropped": rows - self.confirmed if broken else 0, **outcome})
        times = f"{tries} {'try' if tries == 1 else 'tries'}"
        self.log(f"[Benchmark] Check after {self.unanswered} problem(s) without an answer: warm-up problem "
                 f"{'not answered' if broken else 'answered'} in {times}")
        if broken:
            raise MethodUnavailable(
                f"the method answered none of the last {self.unanswered} problem(s), nor srbf's warm-up problem "
                f"in {times} ({outcome['warmup_error']}). The machine or the method's environment is at fault, so the "
                f"run stops and keeps none of the {rows - self.confirmed} row(s) since the last confirmed one. Run it "
                f"again where the method works; it continues after row {self.confirmed}")
        self.confirmed = rows


def _held_back_line(record: Mapping[str, Any]) -> str:
    """The log line of a problem without an answer that :class:`_FailureCheck` holds back: a run killed now fits it
    again."""
    names = (("row", "eval_row_index"), ("catalog", "catalog"), ("problem", "benchmark_eq_id"))
    where = ", ".join(f"{name} {record[key]}" for name, key in names if record.get(key) is not None) or "a problem"
    error = (str(record.get("error") or no_values(record) or "no error text").splitlines() or [""])[0]
    return (f"[Benchmark] Held back, not saved yet: {where} has no answer ({record.get('error_class') or 'method'}: {error}). "
            f"If the run is killed before a check or an answer confirms it, the next run fits it again.")


class RunRecorder(CandidateRecorder):
    """The candidate recorder of a run, which also takes back what an earlier run stored (:meth:`drop`)."""

    _earlier: Optional[set[ProblemKey]] = None

    def drop(self, record: Mapping[str, Any]) -> None:
        """Take back what an earlier run stored for the problem of ``record``, of which this run stored nothing.

        A result file that is run again from scratch keeps its store, and of each row the newest record counts, so
        without a newer one the earlier run's candidates would stand beside this run's row. The logs of a store are only
        ever appended to (another shard may be writing its own at this moment), so the row gets a newer record that
        holds no candidates. A row the store does not hold gets none. The store is read for it once, at the first such
        row: what the other logs hold of this run's rows was there before it."""
        row = record.get("eval_row_index")
        if row is None:
            return
        if self._earlier is None:
            self._earlier = set(_newest(self.log.store))
        if problem_key(row, record.get("catalog")) in self._earlier:
            none = np.zeros(0)
            self.log.append(int(row), expressions=[], notation="prefix", variables=[], judgement=Judgement(
                prefixes=[], reasons=[], bits=none, fvu_fit=none, fvu_val=none, status=none), catalog=record.get("catalog"),
                meta={"benchmark_eq_id": record.get("benchmark_eq_id"),
                      "prediction_success": bool(record.get("prediction_success"))})


class SharedOutput(ValueError):
    """Several runs of a config name one result file."""


def _file_version(path: Path) -> Optional[tuple[int, int]]:
    """What tells one version of a result file from the next, or None where there is no file: every save puts a new file
    in the old one's place (inode), with its rows (size). The time of the last change is left out, since a network file
    system may still settle it after the save."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_size


def _refuse_shared_outputs(runs: Sequence[tuple[Mapping[str, Any], Any]]) -> None:
    """Raise :class:`SharedOutput` where two of ``runs`` (label, output) write to one file."""
    of: dict[str, list[str]] = {}
    for label, output in runs:
        if output:
            of.setdefault(substitute_root_path(str(output)), []).append(", ".join(f"{k}={v}" for k, v in label.items()) or "run")
    shared = [f"{path}: {'; '.join(names)}" for path, names in of.items() if len(names) > 1]
    if shared:
        raise SharedOutput("several runs write to one result file, so one would overwrite or pass for the other:\n"
                           f"{listed(shared)}\nGive each its own runner.output (a !sweep on the same axis), or select one run")


class Benchmark:
    """Drive a serial evaluation loop over a problem source with a model adapter."""

    def __init__(
        self,
        source: Any,
        model_adapter: Any,
        *,
        result_store: ResultStore | None = None,
        output_path: Optional[str] = None,
        save_every: Optional[int] = None,
        limit: Optional[int] = None,
        completed: bool = False,
        total_limit: Optional[int] = None,
        existing_results: int = 0,
        label: Optional[Mapping[str, Any]] = None,
        config_provenance: Optional[str] = None,
        shard: Optional[tuple[int, int]] = None,
        candidates: bool | str = True,
        engine_name: Optional[str] = None,
        warmup: bool = False,
        resumed_from: Optional[Mapping[str, Any]] = None,
        allow_differing: Sequence[str] = (),
        check_failures: bool = False,
        judge_candidates: bool = True,
    ) -> None:
        self.source = source
        # The __meta__ of the result file this run continues (None for a fresh run), and the identity entries
        # (srbf.shards.identity_keys) that may differ from it: see _continue_runs.
        self.resumed_from = dict(resumed_from) if resumed_from is not None else None
        self.allow_differing = tuple(allow_differing)
        # (index, count) when this run is one shard of a unit (`srbf run --shard`); stamped into __meta__ with the
        # number of problems the shard has, by which `srbf merge` tells a shard that was not finished.
        self.shard = (int(shard[0]), int(shard[1])) if shard is not None else None
        self.model_adapter = model_adapter
        self.result_store = result_store or ResultStore()
        # Run identity for a sweep/experiment (e.g. {"experiment": ..., "ladder": 256}); display-only.
        self.label = dict(label) if label else {}
        # Who chose the model_adapter configuration (docs/fairness.md); persisted into __meta__.
        # None (direct construction) => run() falls back to a caller-supplied meta label, then to
        # the conservative default; `from_config` always passes the validated config value.
        self.config_provenance = config_provenance
        # The config file this run was built from (set by `from_config` / `runs_from_config`): `run()` records
        # the same provenance for it as `srbf run` does, so a run driven from Python is documented alike.
        self.config_path: Optional[str] = None
        # The resolved run section this Benchmark runs (set by `from_config`): its input files are what its result
        # file's provenance hashes, whichever experiment or sweep point of the config it is.
        self.run_section: Optional[Mapping[str, Any]] = None
        # What that section asks for, taken before anything is built from it (srbf.provenance.run_settings).
        self.run_settings: Optional[Mapping[str, Any]] = None
        # Resolved run parameters (set by `from_config`; `run()` falls back to these when its own
        # arguments are left None). `completed` => the configured target is already reached and `run()`
        # is a no-op. `total_limit` / `existing_results` are reporting-only (CLI summary).
        self.output_path = output_path
        self.save_every = save_every
        self.limit = limit
        self.completed = completed
        self.total_limit = total_limit
        self.existing_results = existing_results
        # Where every problem's candidates are judged and stored (srbf.candidates): True = next to the output file
        # (<output stem>.candidates), a path = there, False = nowhere. `engine_name` names the judge's engine in the store.
        self.candidates = check_candidates_setting(candidates)
        self.engine_name = engine_name
        # Whether the run judges them, or stores them for `srbf rejudge`. What the run doesn't judge it doesn't predict with.
        self.judge_candidates = check_judge_candidates_setting(judge_candidates)
        # Setup before the clock: srbf's warm-up problem before the first timed problem (srbf.warmup), and the seconds
        # spent building the adapter (set by `from_config`), preparing it and warming it up, for __meta__['setup'].
        self.warmup = check_warmup_setting(warmup)
        # Problems in a row without an answer: the method's failures, or a machine it cannot work on (_FailureCheck).
        self.check_failures = check_failures_setting(check_failures)
        self.build_time: Optional[float] = None
        self._setup: dict[str, Any] = {}
        # The version of the result file this run has read or written last (_file_version): the only one it replaces
        # (_save). `from_config` sets it with the call that builds the run again from a newer version (look_again).
        self._file_seen: Optional[tuple[int, int]] = None
        self._build_again: Optional[Callable[[], "Benchmark"]] = None

    @classmethod
    def from_config(
        cls,
        config: "str | Mapping[str, Any]",
        *,
        limit_override: int | None = None,
        output_override: str | None = None,
        save_every_override: int | None = None,
        resume: bool | None = None,
        experiment: str | None = None,
        shard: tuple[int, int] | None = None,
        build_adapter: bool = True,
        allow_differing: Sequence[str] = (),
        allow_other_release: bool = False,
    ) -> "Benchmark":
        """Build a ready-to-run `Benchmark` from a unified run config.

        One ordering invariant carries weight: the
        model adapter (which loads the model, possibly onto a GPU) is built LAST -- after resume-load,
        the resolved-total/completed check, and the cheap model-free source build -- so resuming a
        mostly-finished sweep never reloads the model for an already-complete experiment. :meth:`run` compares such an
        experiment's file with the config first (:meth:`check_finished`), without the model too.

        Frozen draws of a release that belongs to another protocol than the one the run would record raise
        :class:`srbf.releases.OtherRelease`, unless ``allow_other_release``.
        """
        from srbf import config as run_config

        def built(benchmark: "Benchmark") -> "Benchmark":
            benchmark.config_path = str(config) if isinstance(config, (str, os.PathLike)) else None
            benchmark.run_section, benchmark.run_settings = run_cfg, settings
            if resume_flag and output_path and build_adapter:
                benchmark._file_seen = file_seen
                benchmark._build_again = lambda: cls.from_config(
                    config_dict, limit_override=limit_override, output_override=output_override,
                    save_every_override=save_every_override, resume=resume, shard=shard,
                    allow_differing=allow_differing, allow_other_release=allow_other_release)
            return benchmark

        raw_config = run_config.load_run_config(config)
        config_dict = run_config.select_experiment(raw_config, experiment)
        run_cfg = run_config.extract_run_section(config_dict)
        settings = run_settings(run_cfg)

        data_cfg = run_cfg.get("data_source")
        if not isinstance(data_cfg, Mapping):
            raise ValueError("run.data_source section is required")
        model_cfg = run_cfg.get("model_adapter")
        if not isinstance(model_cfg, Mapping):
            raise ValueError("run.model_adapter section is required")
        # Validate + capture here, BEFORE the completed short-circuits below: a bad label must
        # surface even for runs that need no work, and the adapter builder is skipped for them.
        config_provenance = run_config.coerce_config_provenance(model_cfg.get("config_provenance"))
        runner_cfg = run_cfg.get("runner", {})

        save_every = save_every_override if save_every_override is not None else runner_cfg.get("save_every")
        save_every = run_config.coerce_optional_int(save_every, "runner.save_every")

        output_path = output_override or runner_cfg.get("output")
        if shard is not None and output_path:
            output_path = shard_output_path(output_path, *shard)  # each shard owns its file (and its resume)
        if save_every is not None and output_path is None:
            raise ValueError("runner.output must be provided when save_every is set")

        resume_flag = runner_cfg.get("resume", True)
        if resume is not None:
            resume_flag = resume
        candidates = check_candidates_setting(runner_cfg.get("candidates", True))
        if isinstance(candidates, str):
            candidates = substitute_root_path(candidates)
        warmup = check_warmup_setting(runner_cfg.get("warmup", False))
        check_failures = check_failures_setting(runner_cfg.get("check_failures", False))
        judge_candidates = check_judge_candidates_setting(runner_cfg.get("judge_candidates", True))
        engine_name = model_cfg.get("simplipy_engine")

        from srbf.shards import identity_keys
        unknown = sorted(set(allow_differing) - set(identity_keys()))
        if unknown:
            raise ValueError(f"allow_differing names {unknown}, which are not identity entries {identity_keys()}")
        initial_results = None
        # taken before the file is read: a save in between is then found when the run starts (look_again)
        file_seen = _file_version(Path(substitute_root_path(str(output_path)))) if output_path else None
        if resume_flag and output_path:
            initial_results = run_config.load_existing_results(output_path)
        store = ResultStore(initial_results)
        existing = store.size
        # A run that continues a result file is checked against the run that wrote it (Benchmark._continue_runs).
        resumed_from = run_config.load_existing_meta(output_path) if existing and output_path else None
        if build_adapter and resumed_from is not None:
            from srbf.shards import refuse_partial_merge
            refuse_partial_merge(resumed_from, substitute_root_path(str(output_path)))

        # Explicit total: CLI override, runner.limit, or data_source.target_size. When none is set, the
        # source's own size_hint bounds the run (finite for a frozen catalog; unbounded otherwise).
        limit_value = limit_override if limit_override is not None else runner_cfg.get("limit")
        limit_value = run_config.coerce_optional_int(limit_value, "runner.limit")
        if limit_value is None:
            limit_value = run_config.coerce_optional_int(data_cfg.get("target_size"), "data_source.target_size")
        if shard is not None and limit_value is not None:
            limit_value = shard_share(limit_value, *shard)  # the shard's share of an explicit total

        total_limit: int | None
        remaining: int | None
        target_override: int | None
        if limit_value is not None:
            total_limit = limit_value
            remaining = max(0, limit_value - existing)
            # A finished file is compared with this run before it counts as its result (check_finished). Its draws and
            # its selection are compared with the source below, so where either is in play the source is still built.
            compared = [data_cfg, resumed_from or {}] if build_adapter else []
            if remaining == 0 and not any(section.get(key) for section in compared for key in ("draws", "select")):
                return built(cls(None, None, result_store=store, output_path=output_path,
                                 save_every=save_every, completed=True, total_limit=total_limit,
                                 existing_results=existing, config_provenance=config_provenance, shard=shard,
                                 resumed_from=resumed_from, allow_differing=allow_differing))
            target_override = remaining
        else:
            total_limit = None
            remaining = None
            target_override = None

        source_kwargs = {"shard": shard} if shard is not None else {}  # unsharded calls keep the old signature
        source = run_config.build_catalog_source(data_cfg, target_size=target_override, skip=existing, **source_kwargs)
        draws_identities = getattr(source, "draws_identities", None)
        if callable(draws_identities) and build_adapter and not allow_other_release:
            from srbf.releases import check_draws_protocol
            for draws in draws_identities():        # a run records this srbf's protocol, so it reads that protocol's draws
                check_draws_protocol(draws.get("manifest_sha256"))
        check_resume = getattr(source, "check_resume", None)
        if callable(check_resume):
            # rows read from other draws (or drawn afresh) are never continued with these
            try:
                check_resume(store.snapshot())
            except ValueError as exc:
                raise OtherRun(f"{substitute_root_path(str(output_path))}: {exc}") from exc
        select_identity = getattr(source, "select_identity", None)
        if resumed_from is not None and callable(select_identity) and "select.sha256" not in allow_differing:
            # rows of another selection, or of every problem, are never continued with these: checked here, before the
            # size below would take a file that holds as many rows as this selection for a finished run
            earlier_select = resumed_from.get("select")
            before = earlier_select.get("sha256") if isinstance(earlier_select, dict) else None
            now = (select_identity() or {}).get("sha256")
            if before != now:
                raise OtherRun(f"{substitute_root_path(str(output_path))}: its {existing} rows were read with the "
                               f"selection {before} and this run reads {now} (data_source.select, select.sha256). Write "
                               f"to another output, run from scratch (--no-resume), or pass --allow-differing select.sha256")

        size_hint = getattr(source, "size_hint", None)
        pending = size_hint() if callable(size_hint) else None
        if pending is not None and pending <= 0:
            return built(cls(None, None, result_store=store, output_path=output_path, save_every=save_every,
                             completed=True, total_limit=total_limit if total_limit is not None else existing,
                             existing_results=existing, config_provenance=config_provenance, shard=shard,
                             resumed_from=resumed_from, allow_differing=allow_differing))
        if total_limit is None and pending is not None:
            # Frozen catalog with no explicit total: the source's own count is the total. Set an explicit
            # remaining cap too (belt-and-braces with the source's bound). An OPEN generative source has
            # pending=None -> remaining stays None -> the run is unbounded (capped only by --limit).
            total_limit = existing + pending
            remaining = pending

        # LAST: loads the model. `build_adapter=False` resolves a run's progress (existing_results, total_limit,
        # completed) and nothing else: such a Benchmark is read, not run.
        build_started = time.perf_counter()
        adapter_cfg = model_cfg if shard is None else shard_logs(model_cfg, *shard)  # each shard owns its logs, too
        adapter = run_config.build_model_adapter(adapter_cfg) if build_adapter else None
        build_time = time.perf_counter() - build_started if build_adapter else None

        benchmark = cls(source, adapter, result_store=store, output_path=output_path, save_every=save_every,
                        limit=remaining, completed=False, total_limit=total_limit, existing_results=existing,
                        config_provenance=config_provenance, shard=shard, candidates=candidates,
                        engine_name=None if engine_name is None else str(engine_name), warmup=warmup,
                        resumed_from=resumed_from, allow_differing=allow_differing, check_failures=check_failures,
                        judge_candidates=judge_candidates)
        benchmark.build_time = build_time
        return built(benchmark)

    @classmethod
    def runs_from_config(
        cls,
        config: "str | Mapping[str, Any]",
        *,
        limit_override: int | None = None,
        output_override: str | None = None,
        save_every_override: int | None = None,
        resume: bool | None = None,
        experiment: str | None = None,
        sweep_filter: Mapping[str, Any] | None = None,
        shard: tuple[int, int] | None = None,
        build_adapter: bool = True,
        allow_differing: Sequence[str] = (),
        allow_other_release: bool = False,
    ) -> "list[Benchmark]":
        """Expand a config (``experiments:`` map and/or inline ``!sweep``) into a list of Benchmarks.

        Two of the runs that name one output raise :class:`SharedOutput`: the second would overwrite the first, or take
        its file for its own. A run that finds another run's result file (:class:`srbf.result_checks.OtherRun`) stops
        the call once every run was looked at, with one line for each such file.

        One Benchmark per resolved run: each ``experiments:`` entry (or the top-level run) is expanded
        by :func:`srbf.sweep.resolve_sweeps`, and each resolved single-run config is built via
        :meth:`from_config` (so resume/limit/completed math + model-LAST ordering apply per run). The
        adapter is still built lazily inside ``from_config``, so a completed run never loads its model.
        ``sweep_filter`` keeps only runs whose axis labels match (e.g. ``{"ladder": 256}``); a filter that matches
        no run raises :class:`srbf.sweep.SweepFilterError` naming the labels the runs carry, never returns ``[]``.
        """
        from srbf import config as run_config
        from srbf.sweep import SweepFilterError, filter_matches, resolve_sweeps, unmatched_filter_message

        raw = run_config.load_run_config(config)
        experiments = raw.get("experiments") if isinstance(raw, Mapping) else None
        base: list[tuple[str | None, Mapping[str, Any]]]
        if experiments:
            names = [experiment] if experiment is not None else list(experiments.keys())
            base = [(name, run_config.select_experiment(raw, name)) for name in names]
        else:
            base = [(None, dict(raw))]

        every = [({**({} if name is None else {"experiment": name}), **labels}, labels, resolved)
                 for name, section in base for resolved, labels in resolve_sweeps(section)]
        selected = [(label, resolved) for label, labels, resolved in every if filter_matches(labels, sweep_filter)]
        if sweep_filter and not selected:
            raise SweepFilterError(unmatched_filter_message(sweep_filter, [labels for _, labels, _ in every]))
        runners = [run_config.extract_run_section(resolved).get("runner") or {} for _, resolved in selected]
        _refuse_shared_outputs([(label, output_override or runner.get("output")) for (label, _), runner in zip(selected, runners)])

        benchmarks: list[Benchmark] = []
        others: list[str] = []
        for run_label, resolved in selected:
            try:
                bench = cls.from_config(
                    resolved,
                    limit_override=limit_override,
                    output_override=output_override,
                    save_every_override=save_every_override,
                    resume=resume,
                    experiment=None,
                    shard=shard,
                    build_adapter=build_adapter,
                    allow_differing=allow_differing,
                    allow_other_release=allow_other_release,
                )
            except OtherRun as exc:
                others.append(str(exc))
                continue
            bench.label = run_label
            bench.config_path = str(config) if isinstance(config, (str, os.PathLike)) else None
            benchmarks.append(bench)
        if others:
            raise OtherRun("\n".join(others))
        return benchmarks

    def look_again(self) -> None:
        """Take the result file as it is now, where another job has written it since this run read it. All runs of a
        config read their files at the start, and the last of them may begin days later: a file another job has finished
        by then is done, and one it has continued is continued from there."""
        if self._build_again is None or _file_version(Path(substitute_root_path(str(self.output_path)))) == self._file_seen:
            return
        close_adapter = getattr(self.model_adapter, "close", None)
        if callable(close_adapter):
            close_adapter()
        self.model_adapter = None                   # before the next is built: never two models in memory
        now = self._build_again()
        for name in ("source", "model_adapter", "result_store", "limit", "completed", "total_limit", "existing_results",
                     "resumed_from", "build_time", "_file_seen"):
            setattr(self, name, getattr(now, name))

    def _save(self, path: Path, meta: Mapping[str, Any], *, rows: Optional[int] = None) -> None:
        """Save the results, unless another job has written the file since this run last read or wrote it."""
        if _file_version(path) != self._file_seen:
            raise OtherRun(f"{path}: another job has written this file since this run last read or wrote it. The run "
                           f"stops and leaves the file as it is; the {self.result_store.size} rows this run holds are "
                           f"not saved. Run it again once no other job writes to this output: it continues the file")
        self.result_store.save(path, meta=meta, rows=rows)
        self._file_seen = _file_version(path)

    def _leave_empty_shard_file(self, meta: Optional[Mapping[str, Any]]) -> None:
        """A shard can hold no problem at all (a one-expression catalog split eight ways). It is complete, not missing:
        it writes its empty file, so that `srbf merge` finds every index of the run."""
        if self.shard is None or self.output_path is None or self.existing_results:
            return
        path = Path(substitute_root_path(self.output_path))
        if path.exists():
            return
        from srbf import config as run_config
        provenance = self.config_provenance or run_config.coerce_config_provenance(dict(meta).get("config_provenance") if meta else None)
        self.result_store.save(path, meta={**(meta or {}), "config_provenance": provenance,
                                           "shard": {"index": self.shard[0], "count": self.shard[1], "problems": 0}})

    def run(
        self,
        *,
        limit: Optional[int] = None,
        save_every: Optional[int] = None,
        output_path: Optional[str] = None,
        verbose: bool = True,
        progress: bool = True,
        log_placeholders: bool = True,
        summary_interval: Optional[int] = 50,
        meta: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, list[Any]]:
        """Execute the serial evaluation loop and return accumulated results."""

        if output_path is None or str(output_path) == str(self.output_path):
            self.look_again()
        # A `from_config` Benchmark whose target is already reached: nothing to do.
        if self.completed:
            self.check_finished(meta)
            if verbose:
                target = self.total_limit if self.total_limit is not None else "configured"
                print(f"Evaluation already completed ({self.existing_results}/{target}). Nothing to do.")
            self._leave_empty_shard_file(meta)
            return self.result_store.snapshot()
        if self.model_adapter is None:
            raise RuntimeError("this Benchmark was built with build_adapter=False: it reports progress and cannot run")
        if meta is None:
            meta = self._provenance()

        # The label declared in the config wins (from_config sets it); a directly-constructed
        # Benchmark falls back to a caller-supplied meta label (validated), then to the
        # conservative default, so every saved __meta__ carries a resolved label.
        provenance = self.config_provenance
        if provenance is None:
            from srbf import config as run_config
            provenance = run_config.coerce_config_provenance(
                dict(meta).get("config_provenance") if meta else None)
        meta = {**(meta or {}), "config_provenance": provenance, **self._run_record()}
        # The frozen draws the problems were read from; as a data input, a paired comparison checks both sides read them.
        draws_fn = getattr(self.source, "draws_identity", None)
        draws = draws_fn() if callable(draws_fn) else None
        if draws is not None:
            meta["draws"] = draws
            meta["inputs"] = {**(meta.get("inputs") or {}),
                              "catalog_draws": {"path": draws["path"], "size": draws["size"], "sha256": draws["sha256"]}}
        # The problems of those draws the run reads, when a selection names them (data_source.select); a run that reads
        # every problem records none.
        select_fn = getattr(self.source, "select_identity", None)
        select = select_fn() if callable(select_fn) else None
        if select is not None:
            meta["select"] = select
        # The timing order the run reads, the parts of it run so far and the draws of their catalogs (data_source.timing_order).
        order_fn = getattr(self.source, "order_identity", None)
        if callable(order_fn):
            meta["timing_order"] = order_fn()

        # Fall back to the parameters `from_config` resolved when the caller leaves them unset.
        limit = limit if limit is not None else self.limit
        save_every = save_every if save_every is not None else self.save_every
        output_path = output_path if output_path is not None else self.output_path
        if self.shard is not None:
            bounds = [int(n) for n in (limit, getattr(self.source, "size_hint", lambda: None)()) if n is not None]
            problems = self.result_store.size + max(0, min(bounds)) if bounds else None   # None: an endless source
            meta["shard"] = {"index": self.shard[0], "count": self.shard[1], "problems": problems}

        if save_every is not None and output_path is None:
            raise ValueError("output_path must be provided when save_every is configured")

        resolved_output: Optional[Path] = None
        if output_path is not None:
            resolved_output = Path(substitute_root_path(output_path))
            if self._build_again is None or str(output_path) != str(self.output_path):
                self._file_seen = _file_version(resolved_output)    # not read: what is there now is written over

        # Before the method is prepared or fits anything: a run that cannot keep its candidates fails here.
        recorder = self._candidate_recorder(resolved_output, meta)
        self.model_adapter.predict_candidates = recorder is not None and self.judge_candidates
        try:
            self._set_up(meta)
            if recorder is not None and not self.judge_candidates and not getattr(self.model_adapter, "predicts_stored", False):
                raise RuntimeError("runner.judge_candidates: false leaves the candidates to `srbf rejudge`, which needs a method "
                                   "that can predict with a stored formula (a worker that defines `stored`); this one can not")
            self._continue_runs(meta)
        except BaseException:
            if recorder is not None:
                recorder.close()
            raise
        if recorder is not None:
            recorder.update_run_meta({key: meta.get(key) for key in ("ranking", "inference_precision")})

        existing_results = self.result_store.size
        pending_target = limit if limit is not None else getattr(self.source, "size_hint", lambda: None)()
        if pending_target is not None:
            pending_target = max(0, int(pending_target))
        overall_target = None if pending_target is None else existing_results + pending_target

        iterator: Iterable[Any] = self.source
        processed = 0

        progress_bar = None
        if progress and verbose:
            progress_bar = tqdm(total=pending_target, desc="Evaluating", smoothing=0.0)

        tracker: _ProgressTracker | None = None
        if log_placeholders or (summary_interval is not None and summary_interval > 0):
            tracker = _ProgressTracker(
                result_store=self.result_store,
                total_target=overall_target,
                logger=lambda message: self._log_message(message, progress_bar),
                log_placeholders=log_placeholders,
            )
            tracker.print_summary("Starting state")

        check = (_FailureCheck(self.model_adapter.evaluate_sample, existing_results,
                               lambda line: self._log_message(line, progress_bar)) if self.check_failures else None)
        if check is not None:
            self._setup["checks"] = check.checks

        try:
            for problem in iterator:
                if limit is not None and processed >= limit:
                    break

                try:
                    if getattr(problem, "is_placeholder", False):
                        result = self._build_placeholder_record(problem)
                    else:
                        result = self._evaluate(problem)
                except MethodUnavailable:                  # this problem was not tried to its end: it gets no row
                    raise
                except Exception as exc:  # pragma: no cover - defensive guard
                    result = self._handle_exception(problem, exc)
                record_error_class(result)
                record_inputs(result, problem)
                self._record_candidates(recorder, problem, result)

                self.result_store.append(result)
                if check is not None:
                    check.row(result, self.result_store.size)
                    if check.confirmed < self.result_store.size and not result.get("placeholder"):
                        self._log_message(_held_back_line(result), progress_bar)
                if tracker is not None:
                    tracker.record(result)

                processed += 1

                if progress_bar is not None:
                    progress_bar.update(1)

                rows = self.result_store.size if check is None else check.confirmed
                if save_every is not None and processed % save_every == 0 and resolved_output is not None and rows:
                    if check is not None:
                        self._setup["rows_held_back"] = self.result_store.size - rows
                    meta["setup"] = self._setup_meta()
                    self._save(resolved_output, meta, rows=rows)

                if (
                    tracker is not None
                    and summary_interval is not None
                    and summary_interval > 0
                    and processed % summary_interval == 0
                ):
                    tracker.print_summary(
                        f"Progress after {processed} new problems (overall {self.result_store.size})"
                    )
            if check is not None:
                check.ask(self.result_store.size)
                self._setup["rows_held_back"] = 0
        except MethodUnavailable:
            if check is not None:
                self._setup["rows_held_back"] = 0
                self.result_store.truncate(check.confirmed)
            if resolved_output is not None and self.result_store.size:
                meta["setup"] = self._setup_meta()
                self._save(resolved_output, meta)
            raise
        finally:
            if progress_bar is not None:
                progress_bar.close()
            # Out-of-process adapters hold a worker interpreter; release it however the loop ended.
            close_adapter = getattr(self.model_adapter, "close", None)
            if callable(close_adapter):
                close_adapter()
            if recorder is not None:
                recorder.close()

        final_snapshot = self.result_store.snapshot()

        if resolved_output is not None:
            meta["setup"] = self._setup_meta()
            self._save(resolved_output, meta)

        if tracker is not None:
            tracker.print_summary("Final summary")

        return final_snapshot

    def _provenance(self) -> dict[str, Any] | None:
        """The provenance of this run where the caller gives none; None for a Benchmark that no config file made."""
        if self.config_path is None:
            return None
        from srbf.provenance import collect_provenance
        return {**collect_provenance(self.config_path, None, run=self.run_section), **self.label}

    def _run_record(self) -> dict[str, Any]:
        """The ``run`` entry of ``__meta__`` (:func:`srbf.provenance.run_record`), for a Benchmark a config made."""
        return {} if self.run_settings is None else {"run": run_record(self.run_settings, self.label)}

    def check_finished(self, meta: Optional[Mapping[str, Any]] = None) -> dict[str, str]:
        """Compare a finished result file with this run, as :meth:`_continue_runs` compares a partial one, before it is
        called this run's result: a file that other code, a run with other settings, another worker, checkpoint or
        protocol wrote stops the run (:class:`srbf.result_checks.OtherRun`), except for the entries ``allow_differing`` names. ``meta`` is the run's provenance, as
        :meth:`run` takes it. No method is started: what its worker would report is read from the worker's script,
        interpreter and checkpoint (:mod:`srbf.finished`). Returns the entries that could not be compared, each with
        the reason (a checkpoint that is not on this machine). A run that is not finished has nothing to compare."""
        if not self.completed or self.resumed_from is None:
            return {}
        from srbf.finished import finished_identity
        meta = {**((self._provenance() if meta is None else meta) or {}), **self._run_record()}
        now, unknown = finished_identity(meta, self.resumed_from, (self.run_section or {}).get("model_adapter") or {})
        self._refuse_other_run(self.resumed_from, now, meta.get("run"))
        return unknown

    def _refuse_other_run(self, earlier: Mapping[str, Any], now: Mapping[str, Any], run: Any) -> dict[str, Any]:
        """Raise :class:`srbf.result_checks.OtherRun` where the identity ``now`` is not that of the run that wrote the
        result file (``earlier``, its ``__meta__``), but for the entries ``allow_differing`` names; returns that run's
        identity. ``run`` is this run's record, from which the message names the settings that differ."""
        from srbf.shards import _identity
        before = _identity(earlier)
        refused = [key for key in sorted(now) if now[key] != before[key] and key not in self.allow_differing]
        if refused:
            where = substitute_root_path(str(self.output_path)) if self.output_path else "the result file"
            settings = run_changes(earlier.get("run"), run)
            changes = "; ".join(f"{key}: {settings}" if key == "run.sha256" and settings else
                                f"{key}: {before[key]!r} -> {now[key]!r}" for key in refused)
            flags = " ".join(f"--allow-differing {key}" for key in refused)
            raise OtherRun(f"{where}: its {self.existing_results} rows were written by another run ({changes}). "
                           f"Write to another output, run from scratch (--no-resume), or, if the results belong together "
                           f"all the same, pass {flags}")
        return before

    def _continue_runs(self, meta: dict[str, Any]) -> None:
        """A run that continues a result file adds rows to what another run wrote. That run's identity (the
        :data:`srbf.shards.RUN_IDENTITY` entries of its ``__meta__``: srbf's version and commit, the libraries, the
        worker, the config, the draws, the experiment, the protocol) must be this run's, except in the entries
        ``allow_differing`` names; otherwise the run stops here, before its first problem. The file keeps every earlier
        run's identity in ``__meta__['runs']``, oldest first, each with the number of rows the file held when that run
        ended, so a file continued under other code says which rows came from which run. Called once the set-up has
        put the worker's report into ``meta``."""
        earlier = self.resumed_from
        if earlier is None:
            return
        from srbf.shards import _identity
        before = self._refuse_other_run(earlier, _identity(meta), meta.get("run"))
        meta["runs"] = [*(earlier.get("runs") or []),
                        {"rows": self.existing_results, "identity": before, "timestamp": earlier.get("timestamp"),
                         "system": earlier.get("system")}]

    def _set_up(self, meta: dict[str, Any]) -> None:
        """Everything before the first timed problem, recorded in ``meta``: the adapter's ``prepare``, the warm-up, what
        the prepared adapter reports about itself, and the source's ``prepare``."""
        from srbf.warmup import warmup_sample

        prepare_started = time.perf_counter()
        arm = getattr(self.model_adapter, "warm_up", None) if self.warmup else None
        if callable(arm):
            # A worker-backed adapter, armed before it starts a worker: every worker it starts, the first included, is
            # told that the warm-up problem follows its setup, and runs it before its first timed problem.
            arm(warmup_sample())
        prepare_adapter = getattr(self.model_adapter, "prepare", None)
        if callable(prepare_adapter):
            prepare_adapter(data_source=self.source)
        self._setup = {"warmup": self.warmup, "build_time": self.build_time,
                       "prepare_time": time.perf_counter() - prepare_started, "events": []}
        if self.warmup and not callable(arm):
            self._warm_up()

        # The RESOLVED ranking (values, not a hash) beside the label: the check whose absence let
        # every earlier Flash-ANSR run rank at 0.0 while its config said 0.05. Read once the adapter is prepared: a
        # worker reports its own (srbf.subprocess_adapter.SubprocessAdapter.ranking_config) when it is up.
        ranking_fn = getattr(self.model_adapter, "ranking_config", None)
        meta["ranking"] = ranking_fn() if callable(ranking_fn) else None
        # The transformer's inference precision (bf16 / fp32): pools drawn in different precisions never mix.
        precision_fn = getattr(self.model_adapter, "inference_precision", None)
        if callable(precision_fn):
            meta["inference_precision"] = precision_fn()

        # What an out-of-process method reports about itself (its interpreter, package versions, checkpoint)
        # is part of what ran: it is known once the worker is up, and goes beside the rest of the provenance.
        worker_info = getattr(self.model_adapter, "worker_info", None)
        if callable(worker_info):
            meta["worker"] = worker_info() or None
        # The checkpoint's pin and the SHA-256 of each file as the adapter checked it before the model was loaded
        # (srbf.model_pins); absent when the method loaded no pinned checkpoint.
        checkpoint = getattr(self.model_adapter, "checkpoint", None)
        if checkpoint is not None:
            meta["checkpoint"] = checkpoint
        meta["setup"] = self._setup_meta()

        prepare_source = getattr(self.source, "prepare", None)
        if callable(prepare_source):
            prepare_source(adapter=self.model_adapter)

    def _warm_up(self) -> None:
        """Run srbf's warm-up problem through an in-process adapter's ``evaluate_sample``, untimed, its answer
        discarded (a worker-backed adapter warms its workers itself, ``warm_up``). A warm-up the method fails is
        recorded in ``__meta__['setup']`` and warned about; the run goes on, since the problems it then fails are
        recorded as failures too."""
        from srbf.warmup import run_warmup, warmup_sample

        outcome = run_warmup(self.model_adapter.evaluate_sample, warmup_sample())
        self._setup["events"] = [{"reason": "start", **outcome}]
        if outcome["warmup_error"] is not None:
            warnings.warn(f"the warm-up problem failed: {outcome['warmup_error']}", RuntimeWarning)

    def _setup_meta(self) -> dict[str, Any]:
        """``__meta__['setup']``: whether the warm-up ran, the seconds of building and preparing the adapter, and one
        record per start of the method (a worker's every start, with its load, setup and warm-up seconds)."""
        events = getattr(self.model_adapter, "setup_events", None)
        if isinstance(events, list):
            return {**self._setup, "events": [dict(event) for event in events]}
        return {**self._setup, "events": [dict(event) for event in self._setup.get("events", [])]}

    def _candidate_recorder(self, output: Optional[Path], meta: Optional[Mapping[str, Any]]) -> Any:
        """The run's candidate store (``self.candidates``), or None when it is switched off or there is no output to put
        it next to. Raises RuntimeError when the adapter has no engine to judge with or the store cannot be opened: a
        run that is to keep its candidates does not start without them."""
        if self.candidates is False:
            return None
        if isinstance(self.candidates, str):
            directory: Optional[Path] = Path(substitute_root_path(self.candidates))
        else:
            directory = None if output is None else candidate_store_path(output)
        if directory is None:
            return None
        get_engine = getattr(self.model_adapter, "get_simplipy_engine", None)
        engine = get_engine() if callable(get_engine) else getattr(self.model_adapter, "simplipy_engine", None)
        if engine is None:
            raise RuntimeError(
                f"runner.candidates: the adapter {type(self.model_adapter).__name__} has no SimpliPy engine to judge the "
                f"method's candidates with (get_simplipy_engine() or simplipy_engine); give it one, or set "
                f"runner.candidates: false to run without candidates")
        run_meta = {key: (meta or {}).get(key) for key in ("config_provenance", "ranking", "inference_precision", "shard",
                                                           "draws")}
        try:
            return RunRecorder(directory, engine=engine, tag=output.stem if output is not None else "run",
                               engine_name=self.engine_name, run_meta={**run_meta, **self.label},
                               judge=self.judge_candidates)
        except OSError as exc:
            raise RuntimeError(
                f"runner.candidates: the candidate store {directory} cannot be opened ({exc}); make it writable, name "
                f"another directory in runner.candidates, or set runner.candidates: false to run without candidates"
            ) from exc

    @staticmethod
    def _record_candidates(recorder: Any, problem: Any, record: dict[str, Any]) -> None:
        """Judge and store the problem's candidates, or drop them from the record when there is no store. When
        judging or storing them fails, the row keeps them as the method returned them (the fields of
        :data:`~srbf.candidates.CANDIDATE_FIELDS`) with the reason in ``candidates_error``, and the run warns and goes
        on: the method's answer and its candidates are recorded whatever happens to the store. A row of which nothing
        was stored has no candidates in the store either, whatever an earlier run left there
        (:meth:`RunRecorder.drop`)."""
        if recorder is None:
            for key in CANDIDATE_FIELDS:
                record.pop(key, None)
            return
        returned = {key: record[key] for key in CANDIDATE_FIELDS if key in record}
        stored = 0
        try:
            if getattr(problem, "is_placeholder", False):
                for key in CANDIDATE_FIELDS:
                    record.pop(key, None)
            else:
                stored = recorder.record(problem, record)
        except Exception as exc:  # noqa: BLE001 - the method's answer is recorded whatever happens to its candidates
            for key in ("n_candidates", "candidates_judge_time", "candidates_unpredicted", "candidates_lost"):
                record.pop(key, None)
            record.update(returned)
            if returned.get("candidate_predictions") is not None:      # plain values, which any reader of the file can load
                record["candidate_predictions"] = [None if own is None else dataclasses.asdict(own)
                                                   for own in returned["candidate_predictions"]]
            record["candidates_error"] = f"{type(exc).__name__}: {exc}"
            warnings.warn(f"the candidates of this problem were not stored ({type(exc).__name__}: {exc}); its row keeps "
                          f"them as the method returned them", RuntimeWarning)
        if not stored:
            try:
                recorder.drop(record)
            except (OSError, StoreInUse) as exc:
                warnings.warn(f"the candidates an earlier run stored for this problem are still in the store, and are "
                              f"not this run's ({exc})", RuntimeWarning)

    def _evaluate(self, problem: Any) -> dict[str, Any]:
        result = self.model_adapter.evaluate_sample(problem)
        mapping = result.to_mapping() if hasattr(result, "to_mapping") else result
        if not isinstance(mapping, dict):
            raise TypeError("Model adapters must return dict-like results")
        return mapping

    def _build_placeholder_record(self, problem: Any) -> dict[str, Any]:
        record = problem.clone_metadata()
        record["placeholder"] = True
        if problem.placeholder_reason is not None:
            record["placeholder_reason"] = problem.placeholder_reason
            record.setdefault("error", problem.placeholder_reason)
        else:
            record.setdefault("placeholder_reason", None)
        record.setdefault("prediction_success", False)
        return record

    def _handle_exception(self, problem: Any, exc: Exception) -> dict[str, Any]:
        """An exception that escaped the adapter fails the problem: the row is a failed prediction, a miss on every
        rate, like a failure the adapter reports itself, with the traceback in ``error_detail``. srbf's own adapters
        catch every exception of the method they run, so one that escapes them is srbf's (``error_class: infra``);
        an adapter from another package may let its method's exceptions through, and its escapes count as the
        method's (``method``). It is NOT a placeholder: a placeholder marks a problem that was never posed (the
        catalog could not draw valid points), and summaries leave those out."""
        warnings.warn(
            f"The method raised on this problem ({type(exc).__name__}: {exc}); recorded as a failed prediction.",
            RuntimeWarning,
        )
        record = problem.clone_metadata()
        record["placeholder"] = False
        record["placeholder_reason"] = None
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["error_detail"] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        record["error_class"] = "infra" if type(self.model_adapter).__module__.startswith("srbf.") else "method"
        record["prediction_success"] = False
        return record

    @staticmethod
    def _log_message(message: str, progress_bar: tqdm | None) -> None:
        if progress_bar is not None:
            progress_bar.write(message)
        else:
            print(message, flush=True)


class _ProgressTracker:
    """Track placeholder statistics and emit human-readable summaries."""

    def __init__(
        self,
        *,
        result_store: ResultStore,
        total_target: int | None,
        logger: Callable[[str], None],
        log_placeholders: bool,
    ) -> None:
        stats = result_store.statistics()
        self.result_store = result_store
        self.total_target = total_target
        self.logger = logger
        self.log_placeholders = log_placeholders
        self.placeholder_count = stats["placeholders"]
        self.valid_count = stats["valid"]
        self.placeholder_reasons: Counter[str] = Counter(stats.get("placeholder_reasons", {}))
        self.candidates_dropped = int(stats.get("candidates_dropped", 0))
        self.rows_with_dropped_candidates = int(stats.get("rows_with_dropped_candidates", 0))

    def record(self, record: Mapping[str, Any]) -> None:
        dropped = int(record.get("candidates_dropped") or 0)
        self.candidates_dropped += dropped
        self.rows_with_dropped_candidates += bool(dropped)
        if record.get("placeholder"):
            reason = str(record.get("placeholder_reason") or "unspecified")
            self.placeholder_count += 1
            self.placeholder_reasons[reason] += 1
            if self.log_placeholders:
                self._log_placeholder_event(reason, record)
        else:
            self.valid_count += 1

    def pending(self) -> int | None:
        if self.total_target is None:
            return None
        return max(0, self.total_target - self.result_store.size)

    def print_summary(self, label: str) -> None:
        self.logger(f"[Benchmark] {label}: {self._format_summary()}")

    def _format_summary(self) -> str:
        total = self.result_store.size
        pending = self.pending()
        parts = [
            f"total={total}",
            f"valid={self.valid_count}",
            f"placeholders={self.placeholder_count}",
        ]
        if pending is not None:
            parts.append(f"remaining={pending}")
        if self.candidates_dropped:
            # never silent: candidates the method ended with that its worker could not write (the rows say why)
            parts.append(f"candidates_dropped={self.candidates_dropped} in {self.rows_with_dropped_candidates} rows")
        if self.placeholder_reasons:
            breakdown = ", ".join(
                f"{reason}:{count}" for reason, count in sorted(self.placeholder_reasons.items())
            )
            parts.append(f"reasons={breakdown}")
        return "; ".join(parts)

    def _log_placeholder_event(self, reason: str, record: Mapping[str, Any]) -> None:
        location = (
            record.get("benchmark_eq_id")
            or record.get("skeleton_hash")
            or record.get("skeleton")
            or record.get("sample_id")
        )
        location_text = f", location={location}" if location is not None else ""
        pending = self.pending()
        pending_text = f", remaining={pending}" if pending is not None else ""
        self.logger(
            "[Benchmark] Placeholder #{count} recorded (reason={reason}{location}). "
            "Valid={valid}, placeholders={count}{pending}.".format(
                count=self.placeholder_count,
                reason=reason,
                location=location_text,
                valid=self.valid_count,
                pending=pending_text,
            )
        )


__all__ = ["Benchmark", "MethodUnavailable"]
