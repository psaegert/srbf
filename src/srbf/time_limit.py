"""A time limit for a call: :func:`run_within`.

The limit is an interval timer of this process and its signal: no thread or process is started, so none can be left
running. The signal's handler raises :class:`TimeIsUp` into the call. Python runs the handler between two bytecodes of the
main thread, so a call into native code (numpy, a compiled part of an engine) finishes before the limit takes effect.

**The signal repeats** every :data:`AGAIN_S` seconds until the call has been left. An exception that a signal handler
raises can be lost: with CPython 3.12 and 3.13, one that arrives while ``int("x")`` fails can be replaced by the
``ValueError`` (tests/test_time_limit.py shows it). A bare ``except:`` in the code it interrupts, or a destructor,
swallows it too. The next signal raises it again.
"""
from __future__ import annotations

import signal
import threading
import time
from typing import Any, Callable, TypeVar

T = TypeVar("T")

#: Seconds between two signals once a limit is reached.
AGAIN_S = 1.0

_CLOCKS: dict[str, tuple[str, str, Callable[[], float]]] = {
    "wall": ("ITIMER_REAL", "SIGALRM", time.monotonic),
    "cpu": ("ITIMER_PROF", "SIGPROF", time.process_time),
}


class TimeIsUp(BaseException):
    """Raised into a call whose time is up, with the mark of the limit it belongs to. A BaseException, so that no
    ``except Exception`` on the way takes it for a failure of the code it interrupts."""


def available() -> bool:
    """Whether :func:`run_within` can limit a call here: on the main thread (where Python runs signal handlers) of a
    system with interval timers."""
    return hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread()


def run_within(seconds: float | None, call: Callable[[], T], *, clock: str = "wall") -> tuple[bool, T | None]:
    """``(True, call())``, or ``(False, None)`` when the call has not returned within ``seconds``. None: no limit.

    ``clock="cpu"`` counts the CPU time the process spends (user and system time of all its threads, as
    :func:`time.process_time` reads it) instead of the time that passes. Its timer counts whole scheduler ticks and runs a
    few percent ahead on a core shared with other processes, so a signal that comes early sets the timer for what is left.

    An exception of the call's own is passed on, and so is the TimeIsUp of a limit around this one: a limit ends its own
    call only. On every way out the timer and the handler are as they were: an alarm someone else had set goes on, less
    the time spent here (one on the same clock that came due meanwhile fires as soon as this call is left). Where :func:`available` is False this raises RuntimeError."""
    if seconds is None:
        return True, call()
    if not available():
        raise RuntimeError("run_within needs the main thread, where signals are delivered, and interval timers")
    timer_name, signal_name, now = _CLOCKS[clock]
    timer, number = getattr(signal, timer_name), getattr(signal, signal_name)
    watching, mine = True, object()

    def expire(signum: int, frame: Any) -> None:
        if not watching:
            return
        left = end - now()
        if left > 0:
            signal.setitimer(timer, max(left, 1e-6), AGAIN_S)
            return
        raise TimeIsUp(mine)

    started, (outer_left, outer_interval) = now(), signal.setitimer(timer, 0.0)
    previous = signal.signal(number, expire)
    end = now() + float(seconds)
    try:
        try:
            signal.setitimer(timer, max(float(seconds), 1e-6), AGAIN_S)
            return True, call()
        finally:
            # The first step once the call is left, on every way out. Python looks for signals where a function starts, a
            # call returns or a loop jumps back, none of which lies in between: no second TimeIsUp can follow the first.
            watching = False
    except TimeIsUp as raised:
        if raised.args != (mine,):
            raise
        return False, None
    finally:
        signal.setitimer(timer, 0.0)
        signal.signal(number, signal.SIG_DFL if previous is None else previous)
        if outer_left > 0.0:
            signal.setitimer(timer, max(outer_left - (now() - started), 1e-6), outer_interval)
