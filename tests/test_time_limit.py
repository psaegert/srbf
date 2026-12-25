"""A limit takes effect once, and always: :func:`srbf.time_limit.run_within`."""
import random
import signal
import sys
import threading
import time

import pytest

import srbf.time_limit as tl
from srbf.time_limit import TimeIsUp, run_within

pytestmark = pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs interval timers")
OFF = (0.0, 0.0)


@pytest.fixture(autouse=True)
def nothing_left_behind():
    """Every test ends with the handlers it began with and no timer running."""
    before = signal.getsignal(signal.SIGALRM), signal.getsignal(signal.SIGPROF), signal.getitimer(signal.ITIMER_REAL)
    yield
    assert (signal.getsignal(signal.SIGALRM), signal.getsignal(signal.SIGPROF)) == before[:2]
    assert signal.getitimer(signal.ITIMER_PROF) == OFF
    assert before[2] != OFF or signal.getitimer(signal.ITIMER_REAL) == OFF


def _failing_ints(seconds):
    """Code that expects ``int`` to fail, over and over: a handler's exception that arrives then can be lost."""
    until = time.perf_counter() + seconds
    while time.perf_counter() < until:
        for _ in range(50):
            try:
                int("missing")
            except ValueError:
                pass
    return "ran on to its own end"


def _spent(clock):
    return time.monotonic() if clock == "wall" else time.process_time()


def _one_alarm(seconds, call):
    """A limit of one alarm."""
    def expire(signum, frame):
        raise TimeIsUp

    previous = signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        return True, call()
    except TimeIsUp:
        return False, None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous)


@pytest.mark.skipif(sys.version_info >= (3, 14), reason="measured with CPython 3.12 and 3.13")
def test_one_alarm_can_get_lost():
    draw = random.Random(1)
    ends = [_one_alarm(draw.uniform(5e-4, 3e-3), lambda: _failing_ints(0.03)) for _ in range(80)]
    assert (True, "ran on to its own end") in ends and (False, None) in ends


@pytest.mark.parametrize("clock", ["wall", "cpu"])
def test_a_repeated_alarm_ends_the_same_code_every_time(monkeypatch, clock):
    monkeypatch.setattr(tl, "AGAIN_S", 0.01)
    draw = random.Random(1)
    assert [run_within(draw.uniform(5e-4, 3e-3), lambda: _failing_ints(20), clock=clock) for _ in range(80)] == [(False, None)] * 80


@pytest.mark.parametrize("lost", [0, 1, 3])
def test_it_makes_no_difference_which_alarm_takes_effect(monkeypatch, lost):
    monkeypatch.setattr(tl, "AGAIN_S", 0.02)
    swallowed = []

    def call():
        while len(swallowed) < lost:
            try:
                time.sleep(30)
            except TimeIsUp:
                swallowed.append(True)
        time.sleep(30)

    assert run_within(0.05, call) == (False, None) and len(swallowed) == lost


@pytest.mark.parametrize("clock", ["wall", "cpu"])
def test_no_second_alarm_follows_the_first(monkeypatch, clock):
    """An alarm every 20 microseconds: were one to strike after the call was left, TimeIsUp would leave run_within."""
    monkeypatch.setattr(tl, "AGAIN_S", 2e-5)
    draw, ends = random.Random(2), []

    def call():
        try:
            _failing_ints(3e-4 if clock == "wall" else 20)
        finally:
            sum(range(200))              # the interrupted code cleans up behind itself
        return "done"

    for _ in range(3000 if clock == "wall" else 100):
        ends.append(run_within(draw.uniform(1e-5, 4e-4), call, clock=clock))
        assert signal.getitimer(signal.ITIMER_REAL) == OFF == signal.getitimer(signal.ITIMER_PROF)
    assert (False, None) in ends and set(ends) <= {(False, None), (True, "done")}


def test_a_call_that_returns_in_time_gives_its_value_and_its_own_errors():
    assert run_within(30, lambda: 7) == (True, 7) and run_within(None, lambda: 7) == (True, 7)
    with pytest.raises(KeyError, match="its own"):
        run_within(30, lambda: {}["its own"])


@pytest.mark.parametrize("end", ["returns", "fails", "is stopped"])
@pytest.mark.parametrize("clock, timer, number", [("wall", "ITIMER_REAL", "SIGALRM"), ("cpu", "ITIMER_PROF", "SIGPROF")])
def test_an_alarm_someone_else_had_set_goes_on(monkeypatch, end, clock, timer, number):
    monkeypatch.setattr(tl, "AGAIN_S", 0.01)          # the code under the limit loses some of the alarms
    timer, number, fired = getattr(signal, timer), getattr(signal, number), []

    def theirs(signum, frame):
        fired.append(True)

    def call():
        until = _spent(clock) + 0.1                    # on a busy machine CPU time passes more slowly than the wall clock
        while _spent(clock) < until:
            _failing_ints(0.001)
        if end == "fails":
            raise KeyError("its own")
        if end == "is stopped":
            _failing_ints(30)

    before = signal.signal(number, theirs)
    try:
        signal.setitimer(timer, 30.0, 5.0)
        if end == "fails":
            with pytest.raises(KeyError):
                run_within(20, call, clock=clock)
        else:
            assert run_within(0.2 if end == "is stopped" else 20, call, clock=clock)[0] is (end == "returns")
        left, interval = signal.getitimer(timer)
        assert signal.getsignal(number) is theirs and not fired
        assert 20 < left < 29.97 and interval == pytest.approx(5.0, abs=0.01)     # less the time spent here
    finally:
        signal.setitimer(timer, 0.0)
        signal.signal(number, before)


@pytest.mark.parametrize("outer, inner", [("cpu", "wall"), ("wall", "cpu"), ("wall", "wall"), ("cpu", "cpu")])
def test_an_outer_limit_that_comes_first_ends_the_outer_call(monkeypatch, outer, inner):
    """The inner limit neither takes the outer one's exception for its own nor reports its time as up."""
    monkeypatch.setattr(tl, "AGAIN_S", 0.01)          # the code under the limit loses some of the alarms
    ended_by_itself, reported = [], []

    def inner_call():
        _failing_ints(20 if outer != inner else 0.3)
        ended_by_itself.append("inner")

    def outer_call():
        reported.append(run_within(20, inner_call, clock=inner))
        _failing_ints(20)
        ended_by_itself.append("outer")

    started = _spent(outer)
    assert run_within(0.15, outer_call, clock=outer) == (False, None)
    assert 0.15 <= _spent(outer) - started < 3
    # On one clock the outer alarm waits until the inner call is left, so that one ends by itself. An alarm that is due by
    # then strikes at once, before or after the inner result has been noted.
    assert ended_by_itself == ([] if outer != inner else ["inner"])
    assert reported == [] or (outer == inner and reported == [(True, None)])


@pytest.mark.parametrize("outer, inner", [("cpu", "wall"), ("wall", "cpu"), ("wall", "wall"), ("cpu", "cpu")])
def test_an_inner_limit_that_comes_first_leaves_the_outer_one_running(monkeypatch, outer, inner):
    monkeypatch.setattr(tl, "AGAIN_S", 0.01)          # the code under the limit loses some of the alarms
    seen = []

    def call(after):
        seen.append(run_within(0.01, lambda: _failing_ints(20), clock=inner))
        return _failing_ints(after)

    assert run_within(20, lambda: call(0.01), clock=outer) == (True, "ran on to its own end")
    started = _spent(outer)
    assert run_within(0.4, lambda: call(20), clock=outer) == (False, None)
    assert 0.4 <= _spent(outer) - started < 3
    assert seen == [(False, None)] * 2


def test_the_cpu_limit_holds_when_its_timer_runs_ahead(monkeypatch):
    """The profiling timer counts whole ticks and comes early on a shared core; here it always comes at half the time."""
    real, armed = signal.setitimer, []

    def early(which, seconds, *interval):
        armed.append(seconds)
        return real(which, seconds / 2, *interval)

    monkeypatch.setattr(tl, "AGAIN_S", 0.01)          # the code under the limit loses some of the alarms
    monkeypatch.setattr(signal, "setitimer", early)
    started = time.process_time()
    assert run_within(0.3, lambda: _failing_ints(30), clock="cpu") == (False, None)
    spent = time.process_time() - started
    assert 0.3 <= spent < 1, spent
    assert armed[:2] == [0, 0.3] and armed[-1] == 0                            # set for the limit, off at the end
    assert len(armed) >= 4 and all(0 < left < 0.3 for left in armed[2:-1])     # and in between for what was left


def test_a_limit_needs_the_main_thread():
    seen = []

    def run():
        seen.append(tl.available())
        seen.append(run_within(None, lambda: "no limit"))
        try:
            run_within(1.0, lambda: "limited")
        except RuntimeError as exc:
            seen.append(str(exc))

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    assert tl.available() and seen[:2] == [False, (True, "no limit")] and "main thread" in seen[2]
