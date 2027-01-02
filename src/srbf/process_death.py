"""How a method's process died: its exit code, its signal, and whether the system killed it for memory.

A method that needs more memory than its run may use is killed from outside with signal 9 (SIGKILL). So is a method
whose job a person or a scheduler ends, and the exit code says the same in both cases. On Linux the control group
(cgroup) the run lives in tells them apart. A cluster job, a container and a systemd unit each are such a group: it has
a memory limit and counts the processes the kernel killed for memory (``oom_kill`` in ``memory.events``; in the older
version 1 of control groups, in ``memory.oom_control``). srbf reads that count before every fit and again when the
fit's process has died (:class:`srbf.subprocess_adapter.SubprocessAdapter`): a count that rose says that the system
killed for memory. The row stores what was read (``worker_death``, :func:`death_record`).

srbf itself ends a fit that holds more memory and temporary files than a fit may use (:mod:`srbf.fit_memory`). The record
of such an end holds how much it was (``memory_held``, ``files_held``, :func:`over_memory_record`). With that limit, a
signal 9 that srbf did not send says nothing about the method, and nothing ever does where a disk is full
(:func:`disk_was_full`).

The count belongs to the group, not to one process. Runs that share a group (several runs in one cluster job, or
everything a person starts in one login) share it, so a process of another run that is killed for memory during the same
fit is counted too.

A signal that asks a process to stop (:data:`STOP_SIGNALS`) comes from a person, a scheduler or a closing session, never
from srbf, which ends processes with signal 9. It says nothing about the method, so it ends the run and the problem gets no
row (:class:`WorkerStopped`).
"""
from __future__ import annotations

import re
import signal
from pathlib import Path
from typing import Any, Mapping

from srbf.fit_memory import Held

#: Where Linux says which control groups this process is in, and where it shows them.
PROC_CGROUP = Path("/proc/self/cgroup")
CGROUP_MOUNT = Path("/sys/fs/cgroup")
#: Version 1 of control groups writes "no limit" as the largest number of bytes its counter holds, near 2**63.
_NO_LIMIT_V1 = 1 << 60
#: The signals that end a process for what the machine lacks: the system kills for memory, and sends the other to a process
#: that writes to a file mapped into memory when the disk has no space for it.
OUTSIDE_SIGNALS = (signal.SIGKILL, signal.SIGBUS)
#: How a full disk, or one on which the user may take no more space, reads in an error text, in any language's library.
_DISK_FULL = re.compile("no space left on device|disk quota exceeded", re.IGNORECASE)
#: The signals by which someone outside asks a process to stop.
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)


class MethodUnavailable(RuntimeError):
    """The method cannot be given another problem: it answers none, not even srbf's warm-up problem
    (``runner.check_failures``), or its worker is gone and is not started again. The run stops, and the problems it has not
    tried get no row: they are no failures of the method, and the next run of the same command continues with them."""


class WorkerStopped(MethodUnavailable):
    """Someone outside asked the method's process to stop (:data:`STOP_SIGNALS`) while it worked on a problem."""


def _memory_groups(proc: Path, mount: Path) -> tuple[list[Path], bool]:
    """The directories of this process's memory control group and of the groups above it, the process's own first, and
    whether they are of version 1. Empty where the system has none (not Linux, no ``/sys/fs/cgroup``)."""
    try:
        lines = proc.read_text().splitlines()
    except OSError:
        return [], False
    own: tuple[Path, str, bool] | None = None
    for line in lines:
        _, controllers, path = line.split(":", 2)
        if "memory" in controllers.split(","):
            own = (mount / "memory", path, True)       # version 1 holds the memory limits, whatever version 2 shows
            break
        if not controllers:
            own = (mount, path, False)
    if own is None:
        return [], False
    root, path, version1 = own
    parts = [part for part in path.split("/") if part]
    if ".." in parts:                                  # a group outside this container's view: only its root is shown
        parts = []
    return [root.joinpath(*parts[:n]) for n in range(len(parts), -1, -1)], version1


def oom_kills(proc: Path = PROC_CGROUP, mount: Path = CGROUP_MOUNT) -> int | None:
    """How many processes of this process's control group the system has killed for memory since the group was made;
    None where the system does not say."""
    groups, version1 = _memory_groups(proc, mount)
    for group in groups:                               # the nearest visible group: a container shows only its own
        try:
            text = (group / ("memory.oom_control" if version1 else "memory.events")).read_text()
        except OSError:
            continue
        counts = dict(line.split() for line in text.splitlines() if len(line.split()) == 2)
        return int(counts["oom_kill"]) if "oom_kill" in counts else None
    return None


def memory_limit(proc: Path = PROC_CGROUP, mount: Path = CGROUP_MOUNT) -> int | None:
    """The memory this process may use, in bytes: the smallest limit of its control group and the groups above it. None
    without a limit, or where the system does not say."""
    groups, version1 = _memory_groups(proc, mount)
    limits = []
    for group in groups:
        try:
            text = (group / ("memory.limit_in_bytes" if version1 else "memory.max")).read_text().strip()
        except OSError:
            continue
        if text != "max" and int(text) < _NO_LIMIT_V1:
            limits.append(int(text))
    return min(limits, default=None)


def exit_signal(exit_code: int) -> int | None:
    """The signal that ended a process with this exit code, or None for one that ended by itself. Python gives a killed
    process the negative signal number; a shell that ran the process gives 128 plus the number."""
    if exit_code < 0:
        return -exit_code
    return exit_code - 128 if 128 < exit_code <= 128 + 64 else None


def stopped_by(exit_code: int | None) -> str | None:
    """The name of the signal that asked a process with this exit code to stop, None for any other end."""
    number = None if exit_code is None else exit_signal(int(exit_code))
    return signal.Signals(number).name if number in STOP_SIGNALS else None


def death_record(exit_code: int, kills_before: int | None) -> dict[str, Any]:
    """What a row stores about the process that died on its problem (``worker_death``): ``exit_code``; ``signal``
    (None when the process ended by itself); ``oom_kills``, how many processes of the run's control group the system
    killed for memory since ``kills_before`` was read (:func:`oom_kills`), None where it does not say; and
    ``memory_limit`` in bytes, None without one. Called right after the death."""
    now = oom_kills()
    return {"exit_code": int(exit_code), "signal": exit_signal(int(exit_code)),
            "oom_kills": None if now is None or kills_before is None else max(0, now - kills_before),
            "memory_limit": memory_limit()}


def over_memory_record(held: Held, limit: int) -> dict[str, Any]:
    """The :func:`death_record` of a fit that srbf ended because it held more bytes than the ``limit`` a fit may use."""
    return {"exit_code": -int(signal.SIGKILL), "signal": int(signal.SIGKILL), "oom_kills": 0, "memory_limit": int(limit),
            "memory_held": int(held.memory), "files_held": int(held.files)}


def held_too_much(held: Held, limit: int) -> str:
    """What a fit held that held too much, in words."""
    return (f"{format_bytes(held.memory)} in memory and {format_bytes(held.files)} in temporary files, together more than the "
            f"{format_bytes(limit)} a fit may use")


def disk_was_full(text: str) -> bool:
    """Whether an error text says that a disk had no space left."""
    return _DISK_FULL.search(text) is not None


def over_memory(death: Mapping[str, Any]) -> bool:
    """Whether srbf ended the process because its fit held more memory and temporary files than a fit may use."""
    return death.get("memory_held") is not None


def killed_for_memory(death: Mapping[str, Any]) -> bool:
    """Whether the process was killed by signal 9 while the system killed for memory."""
    return death.get("signal") == signal.SIGKILL and bool(death.get("oom_kills"))


def format_bytes(count: int) -> str:
    """``68719476736`` -> ``64.0 GiB``."""
    value, unit = float(count), "B"
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            break
        value /= 1024
    return f"{value:.0f} B" if unit == "B" else f"{value:.1f} {unit}"


def death_note(death: Mapping[str, Any]) -> str:
    """One sentence on a :func:`death_record`, for the row's ``error_detail``."""
    number = death.get("signal")
    if over_memory(death):
        return f"srbf ended the fit: it held {held_too_much(Held(death['memory_held'], death['files_held']), death['memory_limit'])}."
    if number is None:
        return f"The process ended with exit code {death.get('exit_code')}."
    if number != signal.SIGKILL:
        return f"The process was killed by signal {number}."
    limit = death.get("memory_limit")
    limited = "no memory limit found" if limit is None else f"memory limit {format_bytes(limit)}"
    if killed_for_memory(death):
        return f"The process was killed by signal {number}, by the system for memory ({limited})."
    counted = ("the system does not count its kills for memory here" if death.get("oom_kills") is None
               else "the system counted no kill for memory")
    return f"The process was killed by signal {number}, cause unknown ({counted}; {limited})."


__all__ = ["death_note", "death_record", "disk_was_full", "exit_signal", "format_bytes", "held_too_much",
           "killed_for_memory", "memory_limit", "oom_kills", "over_memory", "over_memory_record"]
