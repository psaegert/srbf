"""Out-of-process model adapters: any symbolic-regression method in ITS OWN Python environment.

srbf launches ``srbf/worker/runner.py`` inside the method's interpreter and talks to it over a
local socket (the worker's own stdin/stdout/stderr are captured into the log and never carry
the protocol: a runtime that seizes them, as Julia does under PySR, cannot break the exchange);
the protocol and the worker contract are documented in that file. This module is the srbf side:
it hands each problem to the worker, reads the expression back, parses it with the run's
SimpliPy engine, and fills the result record with the same fields the in-process adapters
produce. What is scored is what the method's own prediction gives (:mod:`srbf.own_prediction`),
for the answer and for every candidate; the written formula is evaluated beside it, and in its
place for a worker without a prediction call. A worker that ends with
several candidates and no rule of its own for picking one (a hall of fame) gets one picked here
when the config sets ``selection`` (see :func:`check_selection`). Every candidate a worker returns,
and its expression, goes on to the run, which judges and stores them (:mod:`srbf.candidates`).

Setup before the clock (docs/fairness.md): a worker's ``load`` and ``setup`` run when it starts, and
when the run asks for it (``runner.warmup``) srbf's warm-up problem (:mod:`srbf.warmup`) goes through
the worker's fit before the first timed problem, in every worker process, after every restart too. A
worker is told at its start whether the warm-up problem follows, so that its ``setup`` can leave a
throwaway fit of its own to it. Their seconds are recorded per worker start
(:attr:`SubprocessAdapter.setup_events`), never in a fit time.
"""
from __future__ import annotations

import atexit
import collections
import dataclasses
import functools
import json
import math
import os
import queue
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np
from symbolic_data.token_ops import normalize_expression, normalize_skeleton

from srbf.candidates import aligned_extras, candidate_texts, evaluate_prefix, read_spelled, spell_expression
from srbf.fit.scoring import same_predictions
from srbf.fit_memory import (CARD_MEMORY_GIB, FIT_MEMORY_GIB, Files, Held, memory_at_most, memory_of, temporary_files,
                             written)
from srbf.model_pins import ModelPin, check_model
from srbf.core import EvaluationModelAdapter, EvaluationResult, EvaluationSample
from srbf.error_text import error_line
from srbf.model_adapters import _compute_fvu_from_predictions
from srbf.own_prediction import (LIMIT_S, PROBLEM_LIMIT_S, LostPrediction, OwnPrediction, one_per_point, read_prediction,
                                 score_answer)
from srbf.pricing import pricer
from srbf.process_death import (OUTSIDE_SIGNALS, MethodUnavailable, WorkerStopped, death_note, death_record, disk_was_full,
                                format_bytes, held_too_much, oom_kills, over_memory, over_memory_record, stopped_by)
from srbf.sample_metadata import METHOD_REPORTED_FIELDS
from srbf.variable_renaming import skeleton_variable_names
from srbf.warmup import warmup_outcome
from srbf.worker import MODELS_DIR, RUNNER_PATH

BUILTIN_WORKERS: dict[str, Path] = {
    path.stem[: -len("_worker")]: path for path in sorted(MODELS_DIR.glob("*_worker.py"))
}
"""The shipped workers by name: every ``<name>_worker.py`` under ``srbf/worker/models`` (``example``,
``pysr``, and whatever a PR adds there)."""


#: Seconds between two looks at a worker while a request is in flight, and how long a worker that has exited is
#: given to deliver a reply it may have written just before it went.
_POLL_S = 2.0
#: A look at what a fit holds is followed by none for this many times as long as it took: 4 % of the time at most.
_LOOKS_APART = 25
#: Seconds a worker whose socket has closed is given to finish exiting, so that its exit code can be read. A dying
#: process's files, its socket among them, are closed before it can be reaped, so srbf can see the end of the stream
#: while the process is not yet reaped (it takes milliseconds).
_REAP_S = 2.0

#: Process groups of the workers this interpreter started and has not reaped yet. A worker runs in a group of its
#: own so that what it forked can be killed with it: a pool child that outlives its parent keeps the worker's socket
#: open, and nothing short of the group reaches it once it has been re-parented.
_LIVE_GROUPS: set[int] = set()


def _signal_group(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):   # the group is already empty
        pass


def _groups_in_session(sid: int) -> set[int]:
    """The process groups of every process in session ``sid``, from /proc (empty where /proc is unavailable)."""
    groups: set[int] = set()
    try:
        entries = os.listdir("/proc")
    except OSError:
        return groups
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", encoding="utf-8") as fh:
                fields = fh.read().rsplit(")", 1)[1].split()
            if int(fields[3]) == sid:               # fields[2] = pgrp, fields[3] = session (fields 5, 6 of stat)
                groups.add(int(fields[2]))
        except (OSError, IndexError, ValueError):
            continue                                # the process ended while we looked
    return groups


def _kill_session(pgid: int) -> None:
    """SIGKILL everything left in the session a worker leads (a worker's pid is its group's and its session's id):
    first the worker's own group, which leaves nothing in the session that starts a new group, then every group a
    process of the session moved into (a DSO fit runs in a group of its own, so that it can be killed without its
    worker). A group is killed at once, so a process forked meanwhile goes with it."""
    if os.name != "posix":
        return
    _signal_group(pgid)
    for group in _groups_in_session(pgid):
        _signal_group(group)


@atexit.register
def _kill_live_groups() -> None:
    """A worker group does not receive the terminal's Ctrl-C, so the interpreter takes its workers along when it
    exits."""
    for pgid in list(_LIVE_GROUPS):
        _kill_session(pgid)
    _LIVE_GROUPS.clear()


#: The limits of one fit. A fit is ended early for one reason only: its processes do no work (under ``hang_idle_cpu_s``
#: CPU seconds in :data:`IDLE_S`). A slow fit that computes is never ended for being slow, on whatever machine it runs. A
#: method that can stop itself has its own limit, where it returns the best formula it has so far: 24 hours, or a shorter
#: one (GP-GOMEA, QLattice, RILS-ROLS, Bingo; docs/adapters.md, Time limits). srbf's lies above it (:data:`FIT_LIMIT_S`),
#: so that the method answers first.
FIT_LIMIT_S = 90_000.0
IDLE_S = 600.0
#: A fit that has run ``hang_overdue_factor`` times as long as the run's median fit, and this long, is reported, not ended.
OVERDUE_FACTOR, OVERDUE_FLOOR_S = 100.0, 14_400.0
#: A gap between two looks at a worker that no load explains: srbf itself stood still (a suspended job, a sleeping
#: machine), and so did the worker. The idle window starts over.
_STOOD_STILL_S = 60.0


#: What srbf waits for a formula's own values beyond the limit the worker keeps itself (``srbf.own_prediction.LIMIT_S``): a
#: worker that makes the calls in a copy of itself ends such a copy at the limit, says so and goes on.
PREDICTION_GRACE_S = 10.0
#: The pauses in seconds before the further tries to start a worker that a prediction cost: what the last one held, such as
#: the memory of a GPU, can take a while to be free.
START_AGAIN_S = (5.0, 30.0, 60.0)


#: What becomes of the problems a stopped run has not tried, for the text of its error.
LEFT_OPEN = ("The run stops here. The problems it has not tried get no row; run the same command again and it continues with "
             "them.")


class WorkerError(RuntimeError):
    """The worker process failed outside a single fit (crash, timeout, protocol breach)."""


class WorkerTimeout(WorkerError):
    """No reply within the configured time; the worker has been killed."""


class WorkerCrashed(WorkerError):
    """The worker exited or reported a fatal error. ``exit_code`` is that of a worker process that is gone (negative:
    the signal that killed it), None for one that reported the error itself."""

    def __init__(self, message: str, exit_code: int | None = None) -> None:
        super().__init__(message)
        self.exit_code = exit_code


class WorkerHang(WorkerTimeout):
    """A worker judged hung while a problem was in flight, and killed: its process tree stopped using the CPU."""


class WorkerOverMemory(WorkerError):
    """A worker whose fit held more memory and temporary files than a fit may use, and killed."""

    def __init__(self, message: str, held: Held, limit: int) -> None:
        super().__init__(message)
        self.held, self.limit = held, limit


def process_tree(pid: int) -> dict[int, float] | None:
    """``pid`` and every live descendant, each with the CPU seconds (user + system, all threads) it has used so far and
    those of the children it has reaped, read from /proc; None where /proc is unavailable (the idle watchdog and the memory
    limit then stay off and the hard timeout remains). A child that ends and is reaped moves its CPU into its parent's
    count, so a worker whose process pool shuts down does not lose the pool's CPU from its total."""
    tick = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
    children: dict[int, list[int]] = collections.defaultdict(list)
    used: dict[int, float] = {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return None
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", encoding="utf-8") as fh:
                fields = fh.read().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue                                # the process ended while we looked
        children[int(fields[1])].append(int(entry))  # fields[1] = ppid (field 4 of stat)
        # utime + stime (fields 14, 15), and cutime + cstime (16, 17): the CPU of the children it has reaped
        used[int(entry)] = (int(fields[11]) + int(fields[12]) + int(fields[13]) + int(fields[14])) / tick
    if pid not in used:
        return None
    tree, stack = {}, [pid]
    while stack:
        current = stack.pop()
        tree[current] = used.get(current, 0.0)
        stack.extend(children.get(current, []))
    return tree


def resolve_worker(worker: str | Path) -> Path:
    """A built-in worker name (:data:`BUILTIN_WORKERS`, such as ``example``) or a script path, as an existing file."""
    if isinstance(worker, str) and worker in BUILTIN_WORKERS:
        return BUILTIN_WORKERS[worker]
    path = Path(worker).expanduser()
    if not path.is_file():
        raise ValueError(
            f"worker script not found: {path} (built-in workers: {', '.join(sorted(BUILTIN_WORKERS))})")
    return path.resolve()


#: The rules ``selection`` can name for a worker that returns candidates instead of one expression.
SELECTION_MODES = ("mdl",)

_FLOAT64_EPS = float(np.finfo(np.float64).eps)


def check_selection(selection: Mapping[str, Any] | None) -> dict[str, str] | None:
    """The ``selection`` block of a worker-backed config: None (the worker's own answer, the default) or
    ``{mode: mdl}``, which picks among the worker's candidates the one with the shortest two-part code
    (:func:`two_part_score`). Anything else raises."""
    if selection is None:
        return None
    if not isinstance(selection, Mapping):
        raise ValueError("model_adapter.selection is a mapping such as {mode: mdl}")
    unknown = sorted(set(map(str, selection)) - {"mode"})
    if unknown:
        raise ValueError(f"model_adapter.selection: unknown keys {unknown}; allowed: ['mode']")
    mode = selection.get("mode")
    if mode not in SELECTION_MODES:
        raise ValueError(f"model_adapter.selection.mode must be one of {list(SELECTION_MODES)}, got {mode!r}")
    return {"mode": str(mode)}


def two_part_score(fvu: float, bits: float, n_points: int) -> float:
    """The two-part code of a fit on ``n_points`` finite support points: ``(n/2) log2 FVU + bits``, written on
    Flash-ANSR's ranking scale, ``log10 FVU + bits * 2 / (n log2 10)``, which orders the same way. The scale and the
    edge cases are those of srbf's fitter (``srbf.fit.scoring``: ``two_part_strength``, ``score_from_fvu``,
    ``order_rows``, ported from Flash-ANSR). ``bits`` is srbf's price, of the expression as written
    (:func:`srbf.pricing.price_bits`), where Flash-ANSR's own ranking prices the canonical form. A perfect fit is floored
    at the float64 epsilon, an expression the engine cannot price scores +inf, and a non-finite or negative FVU (a fit
    that diverged) scores NaN, which sorts after everything."""
    if not np.isfinite(fvu) or fvu < 0.0:
        return float("nan")
    if n_points < 1 or not np.isfinite(bits):
        return float("inf")
    return float(np.log10(max(float(fvu), _FLOAT64_EPS)) + float(bits) * 2.0 / (int(n_points) * math.log2(10.0)))


# What a worker is told about a problem besides its data: which problem it is and how it was sampled. The ground truth
# itself (its skeleton, its expression, its constants, its complexity) stays on srbf's side of the socket.
WORKER_META_KEYS = ("benchmark_eq_id", "eq_id", "catalog", "eval_row_index", "n_support", "noise_level", "variables", "variable_names")


def _json_meta(record: Mapping[str, Any]) -> dict[str, Any]:
    """The identifiers and sampling parameters of a sample: what a worker may see of a problem's metadata."""
    meta: dict[str, Any] = {}
    for key in WORKER_META_KEYS:
        value = record.get(key)
        if value is None or isinstance(value, (str, int, float, bool)):
            meta[key] = value
        elif isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
            meta[key] = list(value)
    return meta


#: What a worker does not take over from the environment srbf runs in. The worker runs another interpreter with
#: packages of its own: srbf's import path (``PYTHONPATH``, ``PYTHONHOME``) would load srbf's packages into it, and
#: srbf's caches would hand it engines and downloads of srbf's versions -- SimpliPy keeps its engines under
#: ``XDG_CACHE_HOME`` and reads ``SIMPLIPY_*`` settings, Hugging Face keeps its downloads under ``HF_HOME`` and the
#: other cache locations below. Everything else is passed on: ``PATH``, ``HOME``, the CUDA and thread settings, a
#: Hugging Face token or offline mode, Julia's settings. A run config hands any of these to a worker in its ``env``
#: block, which is applied last.
WORKER_ENV_DROPPED = ("PYTHONPATH", "PYTHONHOME", "XDG_CACHE_HOME", "HF_HOME", "HF_HUB_CACHE", "HF_ASSETS_CACHE",
                      "HF_DATASETS_CACHE", "HF_XET_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE")
#: ... and every variable with one of these prefixes.
WORKER_ENV_DROPPED_PREFIXES = ("SIMPLIPY_",)


def worker_environment(parent: Mapping[str, str], configured: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment a worker starts with: ``parent`` (srbf's) without :data:`WORKER_ENV_DROPPED` and the variables
    with a prefix of :data:`WORKER_ENV_DROPPED_PREFIXES`, then the run config's ``env`` (``configured``) on top, and
    unbuffered output unless the config says otherwise."""
    env = {k: v for k, v in parent.items() if k not in WORKER_ENV_DROPPED and not k.startswith(WORKER_ENV_DROPPED_PREFIXES)}
    env.update({str(k): str(v) for k, v in (configured or {}).items()})
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


class WorkerProcess:
    """One worker interpreter: spawn, handshake, request/reply with timeouts, shutdown."""

    def __init__(
        self,
        *,
        python: str,
        worker: Path,
        options: Mapping[str, Any],
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
        startup_timeout: float = 600.0,
        log_path: str | None = None,
        stderr_tail: int = 200,
        hang_after_idle_s: float | None = None,
        hang_idle_cpu_s: float = 1.0,
        fit_memory_gib: float | None = None,
        card_memory_gib: float | None = None,
        warmup: bool = False,
        stored: bool = False,
    ) -> None:
        self.python = python
        self.warmup = bool(warmup)             # whether srbf's warm-up problem follows the worker's setup (init tells it)
        self.stored = bool(stored)             # a process that predicts with stored candidates and fits nothing
        self.predicts_stored = False           # whether the worker says that it can (its `stored`), once it is up
        self.hang_after_idle_s = None if hang_after_idle_s is None else float(hang_after_idle_s)
        self.hang_idle_cpu_s = float(hang_idle_cpu_s)
        self.last_window_cpu_s: float | None = None   # CPU seconds of the worker tree over the last idle window
        self.fit_memory = None if fit_memory_gib is None else int(float(fit_memory_gib) * 2 ** 30)
        self.card_memory_gib = None if card_memory_gib is None else float(card_memory_gib)
        self.last_held: Held | None = None     # what the fit held at the last look during this request
        self._files_before: Files = {}         # the worker's temporary files when this request began
        self._folder: tempfile.TemporaryDirectory[str] | None = None   # where the worker's temporary files go
        self.worker = Path(worker)
        self.options = dict(options)
        self.env = {str(k): str(v) for k, v in (env or {}).items()}
        self.cwd = cwd
        self.startup_timeout = float(startup_timeout)
        self.log_path = log_path
        self.info: dict[str, Any] = {}
        self.load_time: float | None = None    # seconds of the worker's load(), as it reported them
        self.setup_time: float | None = None   # seconds of its setup(); None without one
        self._proc: subprocess.Popen[str] | None = None
        self._listener: socket.socket | None = None
        self._sock: socket.socket | None = None
        self._rfile: Any = None
        self._wfile: Any = None
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._output: collections.deque[str] = collections.deque(maxlen=stderr_tail)
        self._log: Any = None
        self._next_id = 0

    # -- lifecycle ---------------------------------------------------------------------------
    def start(self) -> None:
        env = worker_environment(os.environ, self.env)
        # A folder of its own for the worker's temporary files: srbf can see what a fit writes, and removes it with the worker.
        place = env.get("TMPDIR", "")
        self._folder = tempfile.TemporaryDirectory(prefix="srbf-", dir=place if os.path.isdir(place) else None,
                                                   ignore_cleanup_errors=True)
        env["TMPDIR"] = self._folder.name
        if self.log_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_path)) or ".", exist_ok=True)
            self._log = open(self.log_path, "a", encoding="utf-8")
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(1)
        port = self._listener.getsockname()[1]
        self._proc = subprocess.Popen(
            [self.python, str(RUNNER_PATH), "--connect", f"127.0.0.1:{port}", str(self.worker)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, env=env, cwd=self.cwd, start_new_session=(os.name == "posix"),
        )
        if os.name == "posix":
            _LIVE_GROUPS.add(self._proc.pid)
        threading.Thread(target=self._pump_output, daemon=True).start()
        self._accept(self.startup_timeout)
        threading.Thread(target=self._pump_socket, daemon=True).start()
        # A process that predicts goes when srbf does. The system ties it to the thread that started it, so only the main one.
        ends = self.stored and threading.current_thread() is threading.main_thread()
        self._send({"type": "init", "options": self.options, "warmup": self.warmup, "stored": self.stored, "end_with_srbf": ends,
                    "card_memory_gib": self.card_memory_gib})
        reply = self._receive(self.startup_timeout, expect="ready")
        self.info = dict(reply.get("info") or {})
        self.info["python"] = reply.get("python")
        self.info["python_version"] = reply.get("version")
        # the worker's own code and every package of its interpreter, as the runner found them
        self.info["worker_sha256"] = reply.get("worker_sha256")
        self.info["packages"] = reply.get("packages")
        if reply.get("packages_error"):
            self.info["packages_error"] = reply["packages_error"]
        self.predicts_stored = bool(reply.get("predicts_stored"))
        self.load_time = None if reply.get("load_time") is None else float(reply["load_time"])
        self.setup_time = None if reply.get("setup_time") is None else float(reply["setup_time"])

    def _accept(self, timeout: float) -> None:
        """Wait for the runner to connect, noticing a worker that dies before it does."""
        assert self._listener is not None and self._proc is not None
        deadline = time.monotonic() + timeout
        self._listener.settimeout(0.5)
        while True:
            try:
                self._sock, _ = self._listener.accept()
                break
            except socket.timeout:
                if self._proc.poll() is not None:
                    time.sleep(0.2)  # let the output pump drain the last lines
                    raise WorkerCrashed(self._describe(f"worker exited before connecting (returncode {self._proc.returncode})"),
                                        self._proc.returncode) from None
                if time.monotonic() > deadline:
                    self.kill()
                    raise WorkerTimeout(self._describe(f"worker did not connect within {timeout:.0f} s")) from None
        self._listener.close()
        self._listener = None
        self._sock.settimeout(None)
        self._rfile = self._sock.makefile("r", encoding="utf-8")
        self._wfile = self._sock.makefile("w", encoding="utf-8")

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def close(self, grace: float = 5.0) -> None:
        if self._proc is None:
            return
        if self.alive:
            try:
                self._send({"type": "close"})
                self._proc.wait(timeout=grace)
            except Exception:  # noqa: BLE001 - a worker that will not close gets killed
                self.kill()
        self._kill_tree()      # whatever a closed worker left running goes with it
        self._cleanup()

    def kill(self) -> None:
        """Kill the worker and everything it started, including children that outlived it."""
        if self._proc is not None:
            self._kill_tree()
            if self._proc.poll() is None:
                self._proc.kill()
            try:
                self._proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                pass
        self._cleanup()

    def _kill_tree(self) -> None:
        if self._proc is not None and os.name == "posix":
            _kill_session(self._proc.pid)
            _LIVE_GROUPS.discard(self._proc.pid)

    def _cleanup(self) -> None:
        for stream in (self._wfile, self._rfile, self._sock, self._listener):
            try:
                if stream is not None:
                    stream.close()
            except Exception:  # noqa: BLE001
                pass
        self._wfile = self._rfile = self._sock = self._listener = None
        if self._folder is not None:
            self._folder.cleanup()
        if self._proc is not None and self._proc.stdout is not None:
            try:
                self._proc.stdout.close()
            except Exception:  # noqa: BLE001
                pass
        if self._log is not None:
            try:
                self._log.close()
            except Exception:  # noqa: BLE001
                pass
            self._log = None

    # -- protocol ----------------------------------------------------------------------------
    def _pump_socket(self) -> None:
        rfile = self._rfile
        try:
            for line in rfile:
                self._lines.put(line)
        except (ValueError, OSError):  # closed socket
            pass
        self._lines.put(None)

    def _pump_output(self) -> None:
        """The worker's stdout+stderr: kept as a tail for error reports, appended to the log."""
        assert self._proc is not None and self._proc.stdout is not None
        try:
            for line in self._proc.stdout:
                self._output.append(line.rstrip("\n"))
                if self._log is not None:
                    self._log.write(line)
                    self._log.flush()
        except ValueError:  # closed pipe
            pass

    def output_tail(self) -> str:
        return "\n".join(self._output)

    def _describe(self, what: str) -> str:
        tail = self.output_tail()
        return f"{what}\n--- worker output (tail) ---\n{tail}" if tail else what

    def _send(self, payload: Mapping[str, Any]) -> None:
        if self._wfile is None:
            raise WorkerCrashed(self._describe("worker not connected"))
        try:
            self._wfile.write(json.dumps(payload, allow_nan=True) + "\n")
            self._wfile.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            code = self._exit_code()
            raise WorkerCrashed(self._describe(f"write to worker failed: {exc} (returncode {code})"), code) from exc

    def _receive(self, timeout: float | None, *, expect: str, watch: bool = False, overdue_s: float | None = None,
                 on_overdue: Callable[[float], None] | None = None) -> dict[str, Any]:
        """The next ``expect`` message. With ``watch`` and an idle window set, the worker's process tree is
        sampled while it works: under ``hang_idle_cpu_s`` CPU seconds over ``hang_after_idle_s`` seconds of
        wall is a hang, whatever the hard timeout says. What the fit holds is looked at each time too: above
        ``fit_memory`` the worker is killed.
        A reply that has not come after ``overdue_s`` seconds is reported once through ``on_overdue``; the wait goes on."""
        began = time.monotonic()
        deadline = None if timeout is None else began + timeout
        window = self.hang_after_idle_s if watch else None
        most, look_from = self.fit_memory if watch else None, 0.0
        samples: collections.deque[tuple[float, float]] = collections.deque()
        pid = self._proc.pid if self._proc is not None else None
        exited_at: float | None = None
        while True:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            wait = _POLL_S if remaining is None else min(remaining, _POLL_S)
            try:
                line = self._lines.get(timeout=wait)
            except queue.Empty:
                # The worker process is gone but no end-of-stream came: something it forked still holds the socket
                # open, so the reader would wait forever. One more poll interval for a reply written just before the
                # exit, then it is a crash, and the group goes with it.
                code = self._proc.poll() if self._proc is not None else None
                if code is not None:
                    if exited_at is None:
                        exited_at = time.monotonic()
                    elif time.monotonic() - exited_at >= _POLL_S:
                        self.kill()
                        raise WorkerCrashed(self._describe(f"worker exited (returncode {code}); processes it started "
                                                           f"kept its socket open"), code) from None
                    continue
                if deadline is not None and time.monotonic() >= deadline:
                    self.kill()
                    raise WorkerTimeout(self._describe(f"no reply within {timeout:.0f} s")) from None
                if overdue_s is not None and time.monotonic() - began >= overdue_s:
                    if on_overdue is not None:
                        on_overdue(time.monotonic() - began)
                    overdue_s = None
                tree = process_tree(pid) if pid is not None and (window is not None or most is not None) else None
                if tree is not None and most is not None and time.monotonic() >= look_from:
                    began_look = time.monotonic()
                    held = self._look(tree, most)
                    look_from = time.monotonic() + _LOOKS_APART * (time.monotonic() - began_look)
                    if held.together > most:
                        self.kill()
                        raise WorkerOverMemory(self._describe(f"the fit held {held_too_much(held, most)}"), held, most) from None
                if tree is not None and window is not None:
                    cpu = sum(tree.values())
                    now = time.monotonic()
                    if samples and now - samples[-1][0] > _STOOD_STILL_S:
                        samples.clear()
                    samples.append((now, cpu))
                    while len(samples) > 1 and now - samples[1][0] >= window:
                        samples.popleft()                   # keep exactly one sample at or beyond the window edge
                    if now - samples[0][0] >= window:
                        self.last_window_cpu_s = cpu - samples[0][1]
                        # A negative window is CPU that left the tree (a descendant that ended and was reaped outside
                        # it): a change, not a stall. A worker that stalls shows a window near zero one window later.
                        if 0.0 <= self.last_window_cpu_s < self.hang_idle_cpu_s:
                            self.kill()
                            raise WorkerHang(self._describe(
                                f"no CPU activity: {self.last_window_cpu_s:.2f} CPU s in the last {window:.0f} s")) from None
                continue
            if line is None:
                code = self._exit_code()
                raise WorkerCrashed(self._describe(f"worker exited (returncode {code})"), code)
            try:
                message = json.loads(line)
            except ValueError:
                self._output.append("[protocol] unparseable line on stdout: " + line.rstrip())
                continue
            kind = message.get("type")
            if kind == "error":
                raise WorkerCrashed(self._describe(str(message.get("error"))))
            if kind == expect:
                return message
            self._output.append(f"[protocol] unexpected message {kind!r} while waiting for {expect!r}")

    def _look(self, pids: Iterable[int], most: int) -> Held:
        """What the fit holds. Its memory is counted exactly where a quick sum, which counts shared memory and the mapped
        parts of temporary files too often, is above ``most``."""
        files = written(self._temporary_files(pids), self._files_before)
        size = sum(files.values())
        held = Held(memory_at_most(pids), size)
        self.last_held = held if held.together <= most else Held(memory_of(pids, files), size)
        return self.last_held

    def _temporary_files(self, pids: Iterable[int]) -> Files:
        return {} if self._folder is None else temporary_files(self._folder.name, pids)

    def _exit_code(self) -> int | None:
        """The exit code of a worker whose socket has closed, once it has finished exiting (within :data:`_REAP_S`);
        None for one that closed its socket and lives on."""
        if self._proc is None:
            return None
        try:
            return self._proc.wait(timeout=_REAP_S)
        except subprocess.TimeoutExpired:
            return None

    def request(self, payload: Mapping[str, Any], timeout: float | None, overdue_s: float | None = None,
                on_overdue: Callable[[float], None] | None = None) -> dict[str, Any]:
        """Send one ``fit`` request and return its ``result`` (a worker-side error is inside it)."""
        self.last_held = None
        if self.fit_memory is not None and self._proc is not None:     # what was there before the fit isn't the fit's
            self._files_before = self._temporary_files(process_tree(self._proc.pid) or ())
        self._next_id += 1
        self._send({**payload, "type": "fit", "id": self._next_id})
        while True:
            reply = self._receive(timeout, expect="result", watch=True, overdue_s=overdue_s, on_overdue=on_overdue)
            if reply.get("id") == self._next_id:
                return reply
            self._output.append(f"[protocol] stale result id {reply.get('id')!r}")

    def prediction(self, timeout: float) -> dict[str, Any]:
        """The next message with a formula's own values, for each entry in the ``to_follow`` of the ``result`` before it. The
        rule for a worker that does no work is that of a fit and does not hold here."""
        return self._receive(timeout, expect="prediction")

    def ask_stored(self, forms: Sequence[Any], x: list[Any], x_val: list[Any]) -> None:
        """Ask a ``stored`` process for the values of these candidates, which :meth:`prediction` then gives one by one."""
        self._next_id += 1
        self._send({"type": "stored", "id": self._next_id, "forms": list(forms), "x": x, "x_val": x_val})


class StoredPredictor:
    """A method's own prediction with candidates that a run has stored: the ``stored`` function of its worker, in the method's
    environment and in a process that loads no more than that needs. The process starts with the first call."""

    #: Candidates asked for at once: the process works on them while srbf judges the ones before.
    AT_ONCE = 512

    def __init__(self, **process: Any) -> None:
        self._arguments = process
        self._process: WorkerProcess | None = None
        self._compared: list[tuple[bool, float]] = []

    def __getstate__(self) -> dict[str, Any]:
        """The predictor of another process: it starts its own."""
        return {"_arguments": self._arguments, "_process": None, "_compared": []}

    def start(self) -> WorkerProcess:
        """The process, started if there is none; raises :class:`WorkerError` when it doesn't start."""
        if self._process is None:
            process = WorkerProcess(**self._arguments, stored=True)
            try:
                process.start()
            except BaseException:
                process.kill()
                raise
            self._process = process
        return self._process

    def predictions(self, forms: Sequence[Any], x_fit: np.ndarray, x_val: np.ndarray) -> Iterator[OwnPrediction]:
        """The values for each of ``forms`` (what the worker stored with a candidate) on both sets of points, in order. A
        candidate whose call ends the process, or does not return within :data:`srbf.own_prediction.LIMIT_S` seconds, has
        none; a new process goes on with the next one. A process that is asked to stop from outside raises
        :class:`WorkerStopped`."""
        x, y = np.asarray(x_fit, dtype=float), np.asarray(x_val, dtype=float)
        points, more_points = x.tolist(), y.tolist() if y.size else []
        done = 0
        try:
            while done < len(forms):
                process, end, kills = self.start(), min(done + self.AT_ONCE, len(forms)), oom_kills()
                try:
                    process.ask_stored(forms[done:end], points, more_points)
                    while done < end:
                        given = read_prediction(process.prediction(LIMIT_S + PREDICTION_GRACE_S), len(points),
                                                len(more_points))
                        done += 1
                        yield given
                    continue
                except WorkerTimeout:
                    why = f"the call did not return within {LIMIT_S:g} s"
                except WorkerError as exc:
                    code = getattr(exc, "exit_code", None)
                    if stopped_by(code) is not None:
                        raise WorkerStopped(f"the process that predicts was asked to stop ({stopped_by(code)})") from exc
                    why = ("the worker's process ended in the call. "
                           + (str(exc).splitlines()[0] if code is None else death_note(death_record(code, kills))))
                self.close()
                done += 1
                yield OwnPrediction(error=why)
        finally:
            if done < len(forms):       # left in the middle: what the process still sends belongs to nobody
                self.close()

    def candidates(self, forms: Sequence[Any] | None, x_fit: np.ndarray, x_val: np.ndarray, *, answer: int | None,
                   scored: OwnPrediction | None, targets: Any) -> Iterator[OwnPrediction]:
        """:meth:`predictions` for a stored problem. The candidate ``answer`` keeps the values the run scored it by
        (``scored``), and those of its stored form are compared with them (:meth:`compared`), in the unit of the problem's
        ``targets``."""
        if forms is None:
            raise ValueError("the stored candidates have no form (candidate_extras), so the method cannot predict with them")
        for i, given in enumerate(self.predictions(forms, x_fit, x_val)):
            if i == answer and scored is not None:
                if forms[i] is not None:                 # an answer that isn't among the method's candidates has none
                    self._compared.append(_compared(scored, given, targets))
                given = scored
            yield given

    def compared(self) -> list[tuple[bool, float]]:
        """For every answer since the last call: whether its stored form gives the values the run scored it by
        (:func:`srbf.fit.scoring.same_predictions`), and the largest relative difference (infinite where one of the two has
        a value and the other has none)."""
        out, self._compared = self._compared, []
        return out

    def add_compared(self, found: Sequence[tuple[bool, float]]) -> None:
        self._compared.extend(found)

    def close(self) -> None:
        if self._process is not None:
            self._process.kill()
            self._process = None


def _compared(scored: OwnPrediction, given: OwnPrediction, targets: Any) -> tuple[bool, float]:
    """Whether two sets of values of one formula are the same up to rounding, and their largest relative difference."""
    same, worst = True, 0.0
    for pair in ((scored.fit, given.fit), (scored.val, given.val)):
        there = [np.asarray(values, dtype=float).reshape(-1) for values in pair if values is not None and np.size(values)]
        if not there:
            continue
        a, b = there if len(there) == 2 else (there[0], np.full(there[0].shape, np.nan))      # one of the two has no values
        same = same and same_predictions(a, b, targets)
        other = ~((a == b) | (np.isnan(a) & np.isnan(b)))
        if other.any():
            with np.errstate(all="ignore"):
                apart = np.abs(a[other] - b[other]) / np.maximum(np.abs(a[other]), np.abs(b[other]))
            worst = max(worst, float(np.where(np.isfinite(apart), apart, np.inf).max()))
    return same, worst


class SubprocessAdapter(EvaluationModelAdapter):
    """Evaluate through a worker running in its own interpreter (see ``srbf/worker/runner.py``).

    Parameters
    ----------
    worker : str | Path
        A built-in worker name (:data:`BUILTIN_WORKERS`, such as ``example``) or the path of a worker script.
    simplipy_engine : SimpliPyEngine
        The engine the returned expressions are parsed, evaluated and judged with.
    python : str, optional
        The interpreter to run the worker in (default: this one). The method's own venv.
    options : mapping, optional
        Forwarded verbatim to the worker's ``load``/``fit``.
    timeout : float, optional
        Seconds per problem (default :data:`FIT_LIMIT_S`, 25 hours); on expiry the worker is killed, the problem recorded
        as an error and the worker restarted (``max_restarts`` times in a row: the count starts over whenever the worker
        answers a problem). After that the run stops (:class:`srbf.process_death.MethodUnavailable`): a problem the
        worker never got has no record. None = unlimited.
    hang_after_idle_s, hang_idle_cpu_s : float
        A fit whose processes use under ``hang_idle_cpu_s`` CPU seconds (1) in ``hang_after_idle_s`` seconds
        (:data:`IDLE_S`, 10 minutes) is ended and tried once more in a fresh worker. ``hang_after_idle_s=None`` = never.
    hang_overdue_factor, hang_overdue_floor_s, hang_overdue_min_history : float, float, int
        A fit that has run ``hang_overdue_factor`` (100) times as long as the run's median fit and at least
        ``hang_overdue_floor_s`` seconds (4 hours), once ``hang_overdue_min_history`` (10) problems are answered, is
        reported with a warning. It goes on. ``hang_overdue_factor=None`` = no warning.
    hang_log : str, optional
        A JSON-lines file that gets every such event.
    fit_memory_gib : float, optional
        What a fit may hold in memory and temporary files together, all its processes counted
        (:data:`srbf.fit_memory.FIT_MEMORY_GIB`, 32). A fit that holds more is ended and fails: the method's failure. A worker
        that someone else ends with signal 9 then fails its problem as no fault of the method (``error_class: infra``).
        None = no limit, and whoever ends the worker, it counts as the method's failure.
    card_memory_gib : float, optional
        What a worker's PyTorch may use of a graphics card (:data:`srbf.fit_memory.CARD_MEMORY_GIB`, 24). Above it
        PyTorch raises the error it raises on a card that has no more. None = the whole card.
    drop_unused_variables : bool
        Accepted so that existing configs keep loading, and ignored: a method sees every column of a
        problem, and choosing the relevant ones is part of what is evaluated.
    selection : mapping, optional
        How to pick one answer when the worker returns ``candidates`` and no ``expression`` (see
        :func:`check_selection`). Without it such a problem is recorded as failed, the candidates kept.

    Every candidate the worker returns goes into the record's ``candidate_expressions`` (as the worker wrote it, all of
    them), with the expression the record judges among them (``candidate_prediction``), for the run to
    judge and store (:class:`srbf.candidates.CandidateRecorder`).

    A worker hands over its method's own prediction as a function (``predict``, ``srbf/worker/runner.py``). The adapter has
    the whole answer before it waits for the values, which come formula by formula (:meth:`_predictions`). A worker that ends
    in such a call, or does not come back from it, is killed, and the next problem starts a new one before its clock,
    outside ``max_restarts`` and with further tries (:data:`START_AGAIN_S`).

    :meth:`warm_up` arms srbf's warm-up problem: it runs at once and then in every worker the adapter starts, before
    that worker's first timed problem. :attr:`setup_events` records every worker start: why it started (``start``,
    ``restart``, ``restart after a hang``, ``restart after a prediction``), the seconds of its ``load`` and ``setup``,
    why a throwaway fit of the worker's own failed (``throwaway_fit_error``, and the whole text in
    ``throwaway_fit_error_detail``), and its warm-up's seconds and error, if any (``warmup_error``, the whole text in
    ``warmup_error_detail``).
    """

    def __init__(
        self,
        *,
        worker: str | Path,
        simplipy_engine: Any,
        python: str | None = None,
        options: Mapping[str, Any] | None = None,
        timeout: float | None = FIT_LIMIT_S,
        startup_timeout: float = 600.0,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
        drop_unused_variables: bool = False,
        max_restarts: int = 100,
        worker_log: str | None = None,
        hang_after_idle_s: float | None = IDLE_S,
        hang_idle_cpu_s: float = 1.0,
        hang_overdue_factor: float | None = OVERDUE_FACTOR,
        hang_overdue_floor_s: float = OVERDUE_FLOOR_S,
        hang_overdue_min_history: int = 10,
        hang_log: str | None = None,
        fit_memory_gib: float | None = FIT_MEMORY_GIB,
        card_memory_gib: float | None = CARD_MEMORY_GIB,
        selection: Mapping[str, Any] | None = None,
        model_pin: ModelPin | None = None,
        model_location: str | None = None,
    ) -> None:
        self.worker = resolve_worker(worker)
        # The checkpoint the worker loads, checked against its pin before the first worker starts (srbf.model_pins):
        # a file missing or different stops the run. ``checkpoint`` records the pin and the hashes read.
        if model_pin is not None and model_location is None:
            raise ValueError("model_pin needs model_location: where the worker reads the checkpoint")
        self.model_pin = model_pin
        self.model_location = model_location
        self.checkpoint: dict[str, Any] | None = None
        self.selection = check_selection(selection)
        # A worker that goes idle for hang_after_idle_s while a problem is in flight is killed and the problem retried
        # ONCE in a fresh worker; a second hang fails the row. Every hang is logged to hang_log (JSON lines) and counted
        # in the row's `worker_hangs`; hang restarts do not spend max_restarts, the budget for crashes and timeouts.
        self.hang_after_idle_s = None if hang_after_idle_s is None else float(hang_after_idle_s)
        self.hang_idle_cpu_s = float(hang_idle_cpu_s)
        # A stall need not be idle, and a CPU counter cannot tell it from a long search. A fit that has run
        # max(hang_overdue_floor_s, hang_overdue_factor x the median successful request of THIS run) is therefore
        # reported, once hang_overdue_min_history requests have answered, for a person to look at: it is not ended.
        self.hang_overdue_factor = None if hang_overdue_factor is None else float(hang_overdue_factor)
        self.hang_overdue_floor_s = float(hang_overdue_floor_s)
        self.hang_overdue_min_history = int(hang_overdue_min_history)
        self.fit_memory_gib = None if fit_memory_gib is None else float(fit_memory_gib)
        self.card_memory_gib = None if card_memory_gib is None else float(card_memory_gib)
        self._answered_s: list[float] = []            # wall seconds of the requests that answered, this run
        self.hang_log = hang_log
        self.simplipy_engine = simplipy_engine
        self.python = python or sys.executable
        self.options = dict(options or {})
        self.timeout = None if timeout is None else float(timeout)
        self.startup_timeout = float(startup_timeout)
        self.env = dict(env or {})
        self.cwd = cwd
        self.drop_unused_variables = False   # see the parameter's note: accepted, ignored
        self.max_restarts = int(max_restarts)
        self.worker_log = worker_log
        self._process: WorkerProcess | None = None
        self._restarts = 0
        self._dead_reason: str | None = None
        self._start_due: str | None = None             # why the next problem has to start a worker first
        self._prediction_loss_told = False             # whether the run has been warned of the first worker a prediction cost
        self._warmup: EvaluationSample | None = None   # srbf's warm-up problem, once warm_up() armed it
        self._info: dict[str, Any] = {}                # what the last worker reported at start-up
        self.setup_events: list[dict[str, Any]] = []

    def get_simplipy_engine(self) -> Any:  # pragma: no cover - trivial accessor
        """Return this adapter's SimpliPy engine."""
        return self.simplipy_engine

    def worker_info(self) -> dict[str, Any]:
        """What the worker reported at start-up (interpreter, versions), for provenance."""
        return dict(self._process.info) if self._process is not None else dict(self._info)

    def ranking_config(self) -> dict[str, Any] | None:
        """The candidate ranking a worker reports in its ``info`` under ``ranking`` (a model that ranks its own
        candidates, as Flash-ANSR does), recorded beside the run's provenance; None when it reports none."""
        ranking = self.worker_info().get("ranking")
        return dict(ranking) if isinstance(ranking, Mapping) else None

    @property
    def predicts_stored(self) -> bool:
        """Whether the method can predict with its candidates after the run (its worker defines ``stored``), known once a
        worker is up."""
        return self._process is not None and self._process.predicts_stored

    def stored_predictor(self) -> "StoredPredictor":
        """What predicts with the candidates of a run of this adapter once the run is over."""
        return StoredPredictor(python=self.python, worker=self.worker, options=self.options, env=self.env, cwd=self.cwd,
                               startup_timeout=self.startup_timeout, log_path=self.worker_log)

    def inference_precision(self) -> str | None:
        """The arithmetic a worker reports in its ``info`` under ``inference_precision`` (``bf16``, ``fp32``); None
        when it reports none."""
        precision = self.worker_info().get("inference_precision")
        return None if precision is None else str(precision)

    # -- lifecycle ---------------------------------------------------------------------------
    def prepare(self, *, data_source: Any | None = None) -> None:  # type: ignore[override]
        if self.model_pin is not None and self.checkpoint is None:
            assert self.model_location is not None
            self.checkpoint = self.model_pin.record(check_model(self.model_pin, self.model_location))
        self._spawn("start")

    def close(self) -> None:
        self._start_due = None
        if self._process is not None:
            self._process.close()
            self._process = None

    def __del__(self) -> None:  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def _spawn(self, reason: str) -> None:
        """Start a worker, and warm it up when the warm-up is armed; raises :class:`WorkerError` when the worker does
        not start, or when the warm-up problem takes it down (the event is recorded either way)."""
        process = WorkerProcess(
            python=self.python, worker=self.worker, options=self.options, env=self.env, cwd=self.cwd,
            startup_timeout=self.startup_timeout, log_path=self.worker_log,
            hang_after_idle_s=self.hang_after_idle_s, hang_idle_cpu_s=self.hang_idle_cpu_s,
            fit_memory_gib=self.fit_memory_gib, card_memory_gib=self.card_memory_gib, warmup=self._warmup is not None,
        )
        try:
            process.start()
        except BaseException:
            process.kill()                               # a worker that did not start holds nothing a further try needs
            raise
        self._process, self._start_due = process, None
        self._info = dict(process.info)
        self.setup_events.append({"reason": reason, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                  "load_time": process.load_time, "setup_time": process.setup_time})
        if "throwaway_fit_error" in self._info:      # the worker's own throwaway fit: None when it went well
            detail = self._info["throwaway_fit_error"]
            error = None if detail is None else error_line(detail) or "no message"
            self.setup_events[-1].update(throwaway_fit_error=error,
                                         throwaway_fit_error_detail=None if detail is None else str(detail))
            if error is not None:
                warnings.warn(f"the throwaway fit failed in the worker {self.worker.name}, so its first timed fit may pay "
                              f"for compiling: {error}", RuntimeWarning)
        if self._warmup is not None:
            self._warm()

    def warm_up(self, sample: EvaluationSample) -> dict[str, Any]:
        """Arm srbf's warm-up problem (:func:`srbf.warmup.warmup_sample`): from now on every worker the adapter starts,
        after a crash, a timeout or a hang too, is told at its start that the warm-up problem follows its ``setup`` and
        runs it before its first timed problem. Armed before :meth:`prepare`, as the run arms it, the first worker is
        told too; a worker that is already up is warmed up at once. Returns the last worker start's record
        (:attr:`setup_events`; empty before the first start). A warm-up that takes the worker down counts as a crash:
        the worker is restarted within ``max_restarts``, and warmed up again."""
        self._warmup = sample
        if self._process is not None:
            try:
                self._warm()
            except WorkerError as exc:
                self._recover(str(exc))
        return dict(self.setup_events[-1]) if self.setup_events else {}

    def _warm(self) -> None:
        """Send the warm-up problem through the current worker, untimed, and record the outcome in the last
        ``setup_events`` entry. A method-side failure (an error, no expression) is recorded and warned about; one
        that takes the worker down raises :class:`WorkerError` after the worker has been killed."""
        assert self._process is not None and self._warmup is not None
        payload, *_ = self._payload(self._warmup, {"warmup": True})
        payload["predict"] = "none"
        started = time.perf_counter()
        crashed: WorkerError | None = None
        try:
            reply = self._process.request(payload, self.timeout)
        except WorkerError as exc:
            crashed, reply = exc, {}
        outcome = warmup_outcome(time.perf_counter() - started, {
            "fit_time": reply.get("fit_time"),
            "prediction_success": bool(reply.get("expression") or reply.get("candidates")) and not reply.get("error"),
            "error": error_line(reply["error"]) if reply.get("error") else None,
        }, None if crashed is None else f"{type(crashed).__name__}: {str(crashed).splitlines()[0]}")
        self.setup_events[-1].update(outcome)
        if outcome["warmup_error"] is not None:      # the whole text beside the line, where there is one
            self.setup_events[-1]["warmup_error_detail"] = str(reply.get("error") or crashed or "") or None
        if outcome["warmup_error"] is not None:
            warnings.warn(f"the warm-up problem failed in the worker {self.worker.name}: {outcome['warmup_error']}",
                          RuntimeWarning)
        if crashed is not None:
            if self._process is not None:
                self._process.kill()
                self._process = None
            raise WorkerCrashed(f"the warm-up problem took the worker down: {crashed}",
                                getattr(crashed, "exit_code", None)) from crashed

    def _recover(self, reason: str) -> None:
        """After a crash or timeout: restart within the budget (failures in a row), else mark the worker dead: the next
        problem stops the run."""
        if self._process is not None:
            self._process.kill()
            self._process = None
        if self._restarts >= self.max_restarts:
            first, _, rest = reason.partition("\n")
            self._dead_reason = (f"given up after {self.max_restarts + 1} crashes or timeouts in a row (max_restarts "
                                 f"{self.max_restarts}), the last: {first}\n{rest}").rstrip()
            return
        self._restarts += 1
        try:
            self._spawn("restart")
        except WorkerError as exc:
            self._dead_reason = str(exc)

    def _restart_after_hang(self) -> None:
        """A new worker after a hang. It does not spend the crash budget (max_restarts)."""
        if self._process is not None:
            self._process.kill()
            self._process = None
        try:
            self._spawn("restart after a hang")
        except WorkerError as exc:
            self._dead_reason = str(exc)

    def _start_due_worker(self, reason: str) -> None:
        """The worker a problem needs whose predecessor's predictions cost the last one. It does not spend the crash budget
        either. A start that fails is tried again after each pause of :data:`START_AGAIN_S`; after the last one the
        worker is dead, and so it is at once when its process was asked to stop from outside."""
        for pause in (*START_AGAIN_S, None):
            try:
                self._spawn(reason)
                return
            except (WorkerError, OSError) as exc:
                failed = exc
            stopped = stopped_by(getattr(failed, "exit_code", None))
            if stopped is not None:
                self._stopped(stopped)
                return
            if pause is not None:
                what = error_line(str(failed).partition("\n--- worker output")[0]) or type(failed).__name__
                warnings.warn(f"the worker {self.worker.name} could not be started again, next try in {pause:g} s: {what}",
                              RuntimeWarning)
                time.sleep(pause)
        self._start_due = None
        self._dead_reason = f"it could not be started again in {len(START_AGAIN_S) + 1} tries, the last: {failed}"

    def _predictions(self, record: dict[str, Any], asked: Sequence[int | None], n_fit: int, n_val: int
                     ) -> dict[int | None, OwnPrediction]:
        """The values of the method's own prediction that follow an answer, for the answer (None) and for each candidate by its
        position. A formula for which the call raises, gives something else than one number per point, ends the worker or
        does not return within :data:`srbf.own_prediction.LIMIT_S` seconds has none. When the call has cost the worker, the
        formulas behind it are lost: nothing is left that could predict with them. They are lost too when all calls of the
        problem have taken :data:`srbf.own_prediction.PROBLEM_LIMIT_S` seconds together."""
        found: dict[int | None, OwnPrediction] = {}
        if not asked:
            return found
        assert self._process is not None
        started, kills = time.monotonic(), oom_kills()
        for i, key in enumerate(asked):
            now = time.monotonic()
            left = started + PROBLEM_LIMIT_S - now
            try:
                message = self._process.prediction(max(0.0, min(LIMIT_S + PREDICTION_GRACE_S, left)))
                if message.get("candidate") != key:
                    raise WorkerCrashed(f"the worker answered for candidate {message.get('candidate')} instead of {key}")
            except WorkerTimeout:
                if left < LIMIT_S:
                    why = f"srbf stopped after {PROBLEM_LIMIT_S:g} s of predictions for this problem"
                    found[key] = OwnPrediction(error=why, lost=True)
                else:
                    why = f"the call did not return within {LIMIT_S:g} s"
                    found[key] = OwnPrediction(error=why)
                self._log_hang(record, attempt=1, kind="prediction", seconds=time.monotonic() - now, window_cpu_s=None,
                               outcome="answer kept", limit_s=LIMIT_S)
            except WorkerError as exc:
                self._stop_if_asked(getattr(exc, "exit_code", None))     # from outside: the problem stays open
                code = getattr(exc, "exit_code", None)
                death = None if code is None else death_record(code, kills)
                why = f"the worker's process ended in the call. {str(exc).splitlines()[0] if death is None else death_note(death)}"
                found[key] = OwnPrediction(error=why, death=death)
            else:
                found[key] = read_prediction(message, n_fit, n_val)
                if (code := message.get("exit_code")) is not None:      # a process of the worker's own ended, not the worker
                    self._stop_if_asked(code)
                    death, kills = death_record(code, kills), oom_kills()
                    found[key] = dataclasses.replace(found[key], error=f"{found[key].error}. {death_note(death)}", death=death)
                continue
            behind = f"the worker was gone after the call for {'the answer' if key is None else f'candidate {key}'}"
            found.update({other: OwnPrediction(error=behind, lost=True) for other in asked[i + 1:]})
            self._prediction_cost_the_worker(record, why)
            break
        return found

    def _prediction_cost_the_worker(self, record: Mapping[str, Any], what: str) -> None:
        """The worker goes at once. The next problem starts another one, so that none is started after the last problem."""
        if self._process is not None:
            self._process.kill()
            self._process = None
        self._start_due = "restart after a prediction"
        if not self._prediction_loss_told:
            self._prediction_loss_told = True
            warnings.warn(f"{self.worker.stem}: the method's own prediction cost the worker on problem "
                          f"{record.get('benchmark_eq_id') or record.get('eq_id')} ({what.rstrip('.')}). The next problem "
                          f"starts a new worker, and the rows say how many candidates were lost", RuntimeWarning)

    def _overdue_limit(self) -> float | None:
        """Seconds after which the problem in flight is reported as overdue, or None while the rule is off or has too little
        to go on. The median, not the mean or the maximum: one slow fit must not move the bar."""
        if self.hang_overdue_factor is None or len(self._answered_s) < self.hang_overdue_min_history:
            return None
        return max(self.hang_overdue_floor_s, self.hang_overdue_factor * statistics.median(self._answered_s))

    def _report_overdue(self, record: Mapping[str, Any], attempt: int, limit: float | None, seconds: float) -> None:
        """Say that a fit takes far longer than the ones before it. It goes on."""
        median = statistics.median(self._answered_s)
        warnings.warn(f"{self.worker.stem}: the fit of problem {record.get('benchmark_eq_id') or record.get('eq_id')} has "
                      f"run for {seconds:.0f} s, the median of this run's {len(self._answered_s)} fits is {median:.3g} s; "
                      f"it goes on", RuntimeWarning, stacklevel=2)
        self._log_hang(record, attempt=attempt, kind="overdue", seconds=seconds,
                       window_cpu_s=self._process.last_window_cpu_s if self._process is not None else None,
                       outcome="goes on", limit_s=limit)

    def _log_hang(self, record: Mapping[str, Any], **event: Any) -> None:
        """One JSON line per hang event (and per recovery), for the statistics reported later."""
        if not self.hang_log:
            return
        keys = ("benchmark_eq_id", "eq_id", "catalog", "ground_truth_infix", "skeleton_hash")
        line = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "worker": self.worker.stem,
                **{k: record.get(k) for k in keys if record.get(k) is not None}, **event}
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.hang_log)) or ".", exist_ok=True)
            with open(self.hang_log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(line, default=str) + "\n")
        except OSError:
            pass                                          # a lost log line never fails the problem

    # -- evaluation --------------------------------------------------------------------------
    def evaluate_sample(self, sample: EvaluationSample, *, extra_meta: Mapping[str, Any] | None = None) -> EvaluationResult:
        """``extra_meta`` rides along in the fit payload's ``meta`` (per-problem worker inputs such as
        a caller's per-sample overrides such as initial guesses or an iteration budget); the worker decides what to do with them."""
        record = sample.clone_metadata()
        if self._process is None and self._start_due is not None:
            self._start_due_worker(self._start_due)      # before any clock of this problem
        if self._process is None:
            if self._dead_reason is not None:            # the method never sees this problem: no record of it
                raise MethodUnavailable(f"worker unavailable: {self._dead_reason}\n{LEFT_OPEN}")
            raise RuntimeError("SubprocessAdapter.prepare must be called before evaluation")

        payload, X_support, X_val, y_support, variables = self._payload(sample, extra_meta)
        # the warm-up problem comes here when the run checks a method that fails its problems: a method whose prediction
        # cannot work on this machine must fail the check too
        payload["predict"] = "all" if self.predict_candidates and not record.get("warmup") else "answer"
        payload["predict_limit"] = LIMIT_S
        hangs = 0
        policy = self.hang_after_idle_s is not None
        while True:
            started = time.monotonic()
            limit = self._overdue_limit()
            report = functools.partial(self._report_overdue, record, hangs + 1, limit)
            kills = oom_kills()                          # read again if the process dies on this problem
            try:
                reply = self._process.request(payload, self.timeout, overdue_s=limit, on_overdue=report)
                self._answered_s.append(time.monotonic() - started)
                # A worker that answers works: the crash budget guards against one that cannot run at all, so it
                # counts failures in a row. Over the whole run, two slow problems anywhere in a catalog would
                # leave every later problem unattempted and recorded as failed.
                self._restarts = 0
                break
            except WorkerTimeout as exc:
                if not isinstance(exc, WorkerHang):      # the limit: it computed all the time, so it is not tried again
                    self._log_hang(record, attempt=hangs + 1, kind="timeout", seconds=time.monotonic() - started,
                                   window_cpu_s=self._process.last_window_cpu_s, outcome="failed", limit_s=self.timeout)
                    if policy:
                        record["worker_hangs"] = hangs
                    record["error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"
                    record["error_detail"] = str(exc)
                    record["error_class"] = "timeout"
                    record["prediction_success"] = False
                    self._recover(str(exc))
                    return EvaluationResult(record)
                hangs += 1
                window_cpu = self._process.last_window_cpu_s if self._process is not None else None
                self._log_hang(record, attempt=hangs, kind="idle", seconds=time.monotonic() - started,
                               window_cpu_s=window_cpu, outcome="retry" if hangs == 1 else "failed",
                               limit_s=self.hang_after_idle_s)
                self._restart_after_hang()
                if hangs >= 2 or self._process is None:
                    record["error"] = f"hung twice ({type(exc).__name__}: {str(exc).splitlines()[0]})"
                    record["error_detail"] = str(exc)
                    record["error_class"] = "timeout"
                    record["prediction_success"] = False
                    record["worker_hangs"] = hangs
                    return EvaluationResult(record)
            except WorkerError as exc:
                self._stop_if_asked(getattr(exc, "exit_code", None))
                record["error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"
                record["error_detail"] = str(exc)
                # the worker died on this problem: the method's crash, or it held too much
                full = disk_was_full(str(exc)) and not isinstance(exc, WorkerOverMemory)
                record["error_class"] = "infra" if full else "method"
                record["prediction_success"] = False
                record["worker_hangs"] = hangs
                if isinstance(exc, WorkerOverMemory):
                    self._record_death(record, over_memory_record(exc.held, exc.limit))
                elif (code := getattr(exc, "exit_code", None)) is not None:
                    self._record_death(record, death_record(code, kills))
                self._recover(str(exc))
                return EvaluationResult(record)
        if policy:
            record["worker_hangs"] = hangs
            if hangs:
                self._log_hang(record, attempt=hangs + 1, kind="answer", seconds=None, window_cpu_s=None,
                               outcome="recovered")

        # What the worker still owes comes after its answer, which is in hand, and is in no time.
        predicted = self._predictions(record, list(reply.get("to_follow") or ()), X_support.shape[0], X_val.shape[0])

        record["fit_time"] = reply.get("fit_time")
        # A worker's extra joins the row. A worker that names its answer (`expression`) may fill the fields that report
        # on that answer while they are empty (METHOD_REPORTED_FIELDS); without one, srbf's selection picks the answer,
        # which need not be the candidate the extra describes. Any other key the row already has stays srbf's, and the
        # worker's value is kept beside it under worker_extra.
        reports_on_answer = bool(reply.get("expression"))
        for key, value in (reply.get("extra") or {}).items():
            if key in METHOD_REPORTED_FIELDS:
                joins = reports_on_answer and record.get(key) is None
            else:
                joins = key not in record
            if joins:
                record[key] = value
            else:
                record.setdefault("worker_extra", {})[key] = value
        if reply.get("error"):
            self._stop_if_asked(reply.get("exit_code"))
            detail = str(reply["error"]).rstrip()
            record["error"] = error_line(detail) or "worker error"
            record["error_detail"] = detail
            # the method's own error, reported by its worker; "infra" when the runner says the worker's own code failed
            # around the method (candidate_extras that cannot be matched to the candidates, an answer it cannot write)
            # or that a disk was full
            record["error_class"] = "infra" if reply.get("error_class") == "infra" or disk_was_full(detail) else "method"
            record["prediction_success"] = False
            if reply.get("exit_code") is not None:       # a fit process of the worker's own that died
                self._record_death(record, death_record(reply["exit_code"], kills))
            return EvaluationResult(record)

        expression = reply.get("expression")
        names = skeleton_variable_names(variables)
        candidates, dropped = candidate_texts(reply.get("candidates"))
        dropped += int(reply.get("candidates_dropped") or 0)
        try:
            extras = aligned_extras(reply.get("candidate_extras"), reply.get("candidates"))
            given = reply.get("candidate_values")
            own_fit = None if given is None else aligned_extras({"candidate_values": given},
                                                                reply.get("candidates"))["candidate_values"]
        except (TypeError, ValueError) as exc:     # values that cannot be matched to their candidates
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["error_detail"] = traceback.format_exc()
            record["error_class"] = "infra"          # the worker's code, not the method
            record["prediction_success"] = False
            return EvaluationResult(record)
        # From here on the record carries the worker's candidates and, once there is one, the answer it judges.
        self._hand_over(record, candidates, None, variables, dropped, extras, predicted)
        if not expression and candidates:
            if self.selection is None:
                record["error"] = (f"the worker returned {len(candidates)} candidates and no single answer; "
                                   f"set model_adapter.selection to pick one")
                record["error_class"] = "infra"      # the run's config, not the method
                record["prediction_success"] = False
                return EvaluationResult(record)
            started = time.perf_counter()
            chosen, summary = self._select(candidates, variables, names, X_support, y_support, own_fit)
            record["selection"] = summary
            record["selection_time"] = time.perf_counter() - started
            # Picking the answer is part of the method: its time counts, the worker's own stays on record.
            record["worker_fit_time"] = record.get("fit_time")
            if record["fit_time"] is not None:
                record["fit_time"] = float(record["fit_time"]) + record["selection_time"]
            if chosen is None:
                record["error"] = f"none of the worker's {len(candidates)} candidates has a finite two-part code"
                record["prediction_success"] = False
                return EvaluationResult(record)
            expression = candidates[chosen]
            reply = {**reply, "y_pred": None, "y_pred_val": None, "constants": None}     # if there are any, no member's
            if chosen in predicted:
                predicted = {**predicted, None: predicted[chosen]}
        if not expression:
            record["error"] = "worker returned no expression"
            record["prediction_success"] = False
            return EvaluationResult(record)
        own = predicted.get(None)
        if own is None and reply.get("y_pred") is not None and (X_val.shape[0] == 0 or reply.get("y_pred_val") is not None):
            own = self._handed_in(reply, X_support.shape[0], X_val.shape[0])     # a worker without `predict`
        self._hand_over(record, candidates, str(expression), variables, dropped, extras, {**predicted, None: own})
        expression = self._spelling(str(expression), variables)
        record["predicted_expression"] = expression
        try:
            prefix = self._prefix(expression, variables)
            record["predicted_expression_prefix"] = normalize_expression(prefix)
            record["predicted_skeleton_prefix"] = normalize_skeleton(prefix)
        except Exception as exc:  # noqa: BLE001 - parse errors vary by engine
            record["error"] = f"Failed to parse worker expression: {exc}"
            record["prediction_success"] = False
            return EvaluationResult(record)
        if reply.get("constants") is not None:
            record["predicted_constants"] = [float(c) for c in reply["constants"]]

        try:
            score_answer(record, sample, own,
                         functools.partial(evaluate_prefix, self.simplipy_engine, prefix, names, X_support, X_val))
        except LostPrediction as exc:
            exc.fail(record)
            return EvaluationResult(record)
        except Exception as exc:  # noqa: BLE001 - evaluation errors vary
            record["error"] = f"Failed to evaluate worker expression: {exc}"
            record["prediction_success"] = False
            return EvaluationResult(record)
        record["prediction_success"] = True
        return EvaluationResult(record)

    def _stop_if_asked(self, exit_code: int | None) -> None:
        """Raise :class:`srbf.process_death.WorkerStopped` where the process that died on this problem, the worker or one
        it ran the fit in, was asked to stop from outside. The worker goes with it."""
        name = stopped_by(exit_code)
        if name is None:
            return
        self._stopped(name)
        raise WorkerStopped(f"{self._dead_reason}\n{LEFT_OPEN}")

    def _stopped(self, name: str) -> None:
        """No worker is started again after the signal ``name`` from outside: the next problem stops the run."""
        if self._process is not None:
            self._process.kill()
            self._process = None
        self._start_due = None
        self._dead_reason = f"the method's process was stopped from outside ({name})"

    def _record_death(self, record: dict[str, Any], death: dict[str, Any]) -> None:
        """What the system says about the process that died on this problem (:mod:`srbf.process_death`), the worker or
        a process it ran the fit in: ``worker_death``, and in words at the end of ``error_detail``. The one place that
        writes it, whichever worker it was.

        srbf ends a fit that holds too much itself. With that limit, a process that ended by one of
        :data:`srbf.process_death.OUTSIDE_SIGNALS` was ended for what the whole machine or job holds, for a full disk, by a
        scheduler or by a person, so the problem was not the method's to fail."""
        record["worker_death"] = death
        record["error_detail"] = f"{record['error_detail']}\n{death_note(death)}"
        if self.fit_memory_gib is not None and death["signal"] in OUTSIDE_SIGNALS and not over_memory(death):
            held = None if self._process is None else self._process.last_held
            looked = ("srbf had not looked at what the fit holds yet" if held is None else
                      f"at srbf's last look the fit held {format_bytes(held.memory)} in memory and {format_bytes(held.files)} in "
                      f"temporary files")
            record["error_class"] = "infra"
            record["error_detail"] += (f"\nsrbf did not end it: {looked}, and a fit may use {self.fit_memory_gib:g} GiB. This is no "
                                       f"failure of the method. Where a fit has less than that, set fit_memory_gib to what it "
                                       f"has.")

    @staticmethod
    def _payload(sample: EvaluationSample, extra_meta: Mapping[str, Any] | None
                 ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """The ``fit`` request for a sample, with the arrays it was built from and the column names it hands over."""
        record = sample.metadata
        X_support = np.asarray(sample.x_support, dtype=float)
        X_val = np.asarray(sample.x_validation, dtype=float)
        if X_val.ndim != 2:
            X_val = X_val.reshape(0, X_support.shape[1])
        y_support = np.asarray(
            sample.y_support_noisy if sample.y_support_noisy is not None else sample.y_support, dtype=float).reshape(-1)
        variables = list(record.get("variables") or record.get("variable_names") or [])
        if len(variables) != X_support.shape[1]:
            variables = [f"x{i + 1}" for i in range(X_support.shape[1])]
        payload = {"x": X_support.tolist(), "y": y_support.tolist(), "x_val": X_val.tolist(),
                   "variables": variables, "meta": {**_json_meta(record), **dict(extra_meta or {})}}
        return payload, X_support, X_val, y_support, variables

    @staticmethod
    def _handed_in(reply: Mapping[str, Any], n_fit: int, n_val: int) -> OwnPrediction:
        """The answer's values from a worker that sends them with it (``y_pred``, ``y_pred_val``)."""
        try:
            return OwnPrediction(one_per_point(reply["y_pred"], n_fit),
                                 one_per_point(reply["y_pred_val"], n_val) if n_val else None)
        except (TypeError, ValueError) as exc:
            return OwnPrediction(error=f"{type(exc).__name__}: {exc}")

    # -- reading and picking expressions -------------------------------------------------------
    @staticmethod
    def _spelling(expression: str, variables: list[str]) -> str:
        """The expression in the ground truth's variable names and the engine's spellings
        (:func:`srbf.candidates.spell_expression`)."""
        return spell_expression(expression, variables)

    def _prefix(self, expression: str, variables: list[str]) -> list[str]:
        """The engine's prefix of a (respelled) infix expression; raises when the judge cannot read it
        (:func:`srbf.candidates.read_spelled`)."""
        return read_spelled(self.simplipy_engine, expression, variables)

    @staticmethod
    def _hand_over(record: dict[str, Any], candidates: list[str], expression: str | None, variables: list[str],
                   dropped: int, extras: dict[str, list[Any]] | None = None,
                   predicted: Mapping[int | None, OwnPrediction | None] | None = None) -> None:
        """Put the worker's candidates into the record for the run to judge and store: as the worker wrote them, with
        what the worker knows about each (``candidate_extras``), the values of the method's own prediction (``predicted``:
        by position, None for the answer), and the answer the record judges among them (added when the worker did not list
        it, with no extras of its own)."""
        listed = list(candidates)
        extras = {name: list(values) for name, values in (extras or {}).items()}
        prediction = None
        if expression is not None:
            if expression in listed:
                prediction = listed.index(expression)
            else:
                listed.append(expression)
                prediction = len(listed) - 1
                for values in extras.values():
                    values.append(None)
        record["candidate_expressions"] = listed
        record["candidate_notation"] = "infix"
        record["candidate_variables"] = list(variables)
        record["candidate_prediction"] = prediction
        record["candidates_dropped"] = int(dropped)
        if extras:
            record["candidate_extras"] = extras
        own = {(prediction if key is None else key): values for key, values in (predicted or {}).items()}
        record["candidate_predictions"] = [own.get(i) for i in range(len(listed))]

    def _select(self, candidates: list[str], variables: list[str], names: list[str], X_support: np.ndarray,
                y_support: np.ndarray, own: Sequence[Any] | None = None) -> tuple[int | None, dict[str, Any]]:
        """Pick one of the worker's candidates by the configured rule; returns its index (None when no candidate has a
        finite score) and the record of the choice: every candidate with its FVU on the support points, its price in
        bits and its score. The price is the table's, of the candidate as written (:func:`srbf.pricing.price_bits` on
        the prefix :meth:`_prefix` reads). The FVU is that of the method's own values on the support points, where the worker
        sends them with its candidates (``own``, None for a candidate the method has none for, which is never picked), and
        otherwise the formula's. ``mdl`` is :func:`two_part_score`, with Flash-ANSR's order: the score, then a
        diverged fit last, then the shorter prefix, then the prefix's tokens."""
        finite = np.isfinite(np.asarray(y_support, dtype=float).reshape(-1))
        n_points = int(finite.sum())
        price = pricer(self.simplipy_engine)
        rows: list[dict[str, Any]] = []
        keys: list[tuple[Any, ...]] = []
        for i, candidate in enumerate(candidates):
            row: dict[str, Any] = {"expression": candidate}
            try:
                prefix = self._prefix(self._spelling(candidate, variables), variables)
                if own is None:
                    (y_pred,) = evaluate_prefix(self.simplipy_engine, prefix, names, X_support)
                else:
                    y_pred = one_per_point(own[i], X_support.shape[0])
                fvu = _compute_fvu_from_predictions(np.asarray(y_support, dtype=float).reshape(-1)[finite],
                                                    y_pred.reshape(-1)[finite])
                bits = price(prefix)
                score = two_part_score(fvu, bits, n_points)
                row.update(fvu=fvu, mdl_bits=bits, score=score)
                keys.append((score if not np.isnan(score) else float("inf"), bool(np.isnan(score)), len(prefix),
                             tuple(prefix)))
            except Exception as exc:  # noqa: BLE001 - a candidate the engine cannot read or evaluate is never picked
                row.update(error=f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}", score=float("nan"))
                keys.append((float("inf"), True, math.inf, ()))
            rows.append(row)
        best = min(range(len(rows)), key=lambda i: keys[i]) if rows else None
        if best is not None and not np.isfinite(rows[best]["score"]):
            best = None
        summary = {"mode": self.selection["mode"] if self.selection else None, "n_points": n_points,
                   "chosen": best, "candidates": rows}
        return best, summary


__all__ = [
    "BUILTIN_WORKERS", "SELECTION_MODES", "SubprocessAdapter", "WorkerCrashed", "WorkerError", "WorkerOverMemory",
    "WorkerProcess", "WorkerTimeout", "WORKER_ENV_DROPPED", "WORKER_ENV_DROPPED_PREFIXES", "check_selection",
    "evaluate_prefix", "resolve_worker", "two_part_score", "worker_environment",
]
