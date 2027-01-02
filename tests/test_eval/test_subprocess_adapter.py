"""The out-of-process adapter: a worker script in its own interpreter, the JSON-lines protocol,
the srbf-side record, and the failure handling (per-sample errors, timeouts, crashes, restarts)."""
import base64
import json
import os
import socket
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from simplipy import SimpliPyEngine

from srbf.core import EvaluationSample
from srbf.process_death import MethodUnavailable
from srbf.subprocess_adapter import BUILTIN_WORKERS, SubprocessAdapter, evaluate_prefix, resolve_worker
from srbf.worker import RUNNER_PATH, srbf_worker_helpers as helpers


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("acj-4-llm_0.15", install=True)


def _target(rows: np.ndarray) -> np.ndarray:
    return (2.0 * rows[:, 0] - 0.5 * rows[:, 1] + 1.0).reshape(-1, 1)


def _sample(seed: int = 0, eq_id: str = "toy", skeleton=("+", "*", "2", "x1", "x2")) -> EvaluationSample:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2.0, 2.0, size=(48, 2))
    x_val = rng.uniform(-2.0, 2.0, size=(12, 2))
    return EvaluationSample(x_support=x, y_support=_target(x), x_validation=x_val, y_validation=_target(x_val),
                            metadata={"eq_id": eq_id, "variables": ["x1", "x2"], "skeleton": list(skeleton)})


def _write_worker(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "worker.py"
    path.write_text(textwrap.dedent(body))
    return path


def _spawn_runner(worker: str):
    """Listen on a local port, start the runner against it, return (process, rfile, wfile)."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    proc = subprocess.Popen([sys.executable, str(RUNNER_PATH), "--connect", f"127.0.0.1:{port}", worker],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    listener.settimeout(30)
    conn, _ = listener.accept()
    listener.close()
    return proc, conn.makefile("r", encoding="utf-8"), conn.makefile("w", encoding="utf-8")


def _send(wfile, obj) -> None:
    wfile.write(json.dumps(obj) + "\n")
    wfile.flush()


class TestRunnerProtocol:
    def test_init_fit_close_with_the_example_worker(self) -> None:
        proc, rfile, wfile = _spawn_runner(str(BUILTIN_WORKERS["example"]))
        _send(wfile, {"type": "init", "options": {}})
        ready = json.loads(rfile.readline())
        assert ready["type"] == "ready" and ready["info"]["worker"] == "example-ols"
        x = [[float(i), float(i % 3)] for i in range(10)]
        y = [2.0 * r[0] - 0.5 * r[1] + 1.0 for r in x]
        _send(wfile, {"type": "fit", "id": 1, "x": x, "y": y, "x_val": x[:2], "variables": ["x1", "x2"], "meta": {}})
        result = json.loads(rfile.readline())
        assert result["type"] == "result" and result["id"] == 1 and result["error"] is None
        assert "x1" in result["expression"] and isinstance(result["fit_time"], float)
        assert result["to_follow"] == [None] and result["y_pred"] is None
        follows = json.loads(rfile.readline())                        # what the method itself predicts with its answer
        assert (follows["type"], follows["id"], follows["candidate"], follows["error"]) == ("prediction", 1, None, None)
        values = [np.frombuffer(base64.b64decode(follows[key]), dtype="<f8") for key in ("fit", "val")]
        np.testing.assert_allclose(values[0], y, atol=1e-6)
        np.testing.assert_allclose(values[1], y[:2], atol=1e-6)
        _send(wfile, {"type": "close"})
        assert json.loads(rfile.readline())["type"] == "closed"
        assert proc.wait(timeout=10) == 0

    def test_missing_worker_reports_an_error_line(self) -> None:
        proc, rfile, wfile = _spawn_runner("/nonexistent/worker.py")
        assert json.loads(rfile.readline())["type"] == "error"
        assert proc.wait(timeout=10) == 3

    def test_worker_stdout_never_reaches_the_protocol(self, tmp_path) -> None:
        worker = _write_worker(tmp_path, '''
            import sys
            def load(options):
                print("noise on stdout at load time")
                sys.stdout.write("more noise\\n")
            def fit(x, y, *, x_val, variables, meta, options, state):
                print("noise during fit")
                return {"expression": "x1"}
        ''')
        proc, rfile, wfile = _spawn_runner(str(worker))
        _send(wfile, {"type": "init", "options": {}})
        assert json.loads(rfile.readline())["type"] == "ready"
        _send(wfile, {"type": "fit", "id": 1, "x": [[1.0]], "y": [1.0], "x_val": [], "variables": ["x1"], "meta": {}})
        assert json.loads(rfile.readline())["expression"] == "x1"
        _send(wfile, {"type": "close"})
        assert json.loads(rfile.readline())["type"] == "closed"
        assert proc.wait(timeout=10) == 0
        assert "noise during fit" in (proc.stdout.read() if proc.stdout else "")


class TestAdapterEndToEnd:
    def test_example_worker_recovers_a_line(self, engine) -> None:
        adapter = SubprocessAdapter(worker="example", simplipy_engine=engine, options={"ridge": 0.0})
        adapter.prepare()
        try:
            info = adapter.worker_info()
            assert info["worker"] == "example-ols" and info["python"] == sys.executable
            sample = _sample()
            record = adapter.evaluate_sample(sample).to_mapping()
            assert record["prediction_success"] is True, record.get("error")
            assert record["fit_time"] > 0.0
            assert isinstance(record["predicted_expression_prefix"], list)
            assert record["predicted_skeleton_prefix"]
            np.testing.assert_allclose(record["y_pred_val"], sample.y_validation, atol=1e-6)
            assert record["support_fvu"] < 1e-12 and record["validation_fvu"] < 1e-12
            assert record["n_support"] == 48                     # the worker's extra, lifted into the record
            assert len(record["predicted_constants"]) == 3
        finally:
            adapter.close()
        assert adapter._process is None

    def test_a_rows_own_errors_are_against_the_clean_targets(self, engine) -> None:
        """The worker is given the noisy targets, and an error is measured against the clean ones, as in every metric."""
        from dataclasses import replace

        from srbf.metrics.numeric import fvu

        clean = _sample()
        noise = np.random.default_rng(1).normal(0.0, 0.1, (len(clean.y_support) + len(clean.y_validation), 1))
        noisy = replace(clean, y_support_noisy=clean.y_support + noise[:len(clean.y_support)],
                        y_validation_noisy=clean.y_validation + noise[len(clean.y_support):])
        adapter = SubprocessAdapter(worker="example", simplipy_engine=engine, options={"ridge": 0.0})
        adapter.prepare()
        try:
            record = adapter.evaluate_sample(noisy).to_mapping()
        finally:
            adapter.close()
        assert record["prediction_success"], record.get("error")
        assert not np.allclose(record["y_pred"], clean.y_support, atol=1e-6)            # the fit read the noise
        assert record["support_fvu"] == fvu(clean.y_support, record["y_pred"])
        assert record["validation_fvu"] == fvu(clean.y_validation, record["y_pred_val"])

    def test_worker_powers_arrive_in_the_engine_grammar(self, engine, tmp_path) -> None:
        # A worker speaks infix ('^', '**', a negative literal); the record must carry the engine's own
        # grammar ('pow', signed literals), never the raw reader tokens, or simplify/complexity refuse it.
        worker = _write_worker(tmp_path, '''
            def fit(x, y, *, x_val, variables, meta, options, state):
                return {"expression": "(%s ^ 2) - (%s ** 2) * -0.5" % (variables[0], variables[1])}
        ''')
        adapter = SubprocessAdapter(worker=worker, simplipy_engine=engine, drop_unused_variables=False)
        adapter.prepare()
        try:
            record = adapter.evaluate_sample(_sample()).to_mapping()
            assert record["prediction_success"] is True, record.get("error")
            prefix = record["predicted_expression_prefix"]
            assert "**" not in prefix and "neg" not in prefix and prefix.count("pow") == 2
            assert engine.simplify(list(prefix))                  # the engine consumes what the adapter stored
            assert "**" not in record["predicted_skeleton_prefix"]
        finally:
            adapter.close()

    def test_srbf_evaluates_the_expression_when_the_worker_gives_no_predictions(self, engine, tmp_path) -> None:
        worker = _write_worker(tmp_path, '''
            def fit(x, y, *, x_val, variables, meta, options, state):
                print("this goes to stderr, never to the protocol")
                return {"expression": "2*%s - 0.5*%s + 1" % (variables[0], variables[1])}
        ''')
        adapter = SubprocessAdapter(worker=worker, simplipy_engine=engine, drop_unused_variables=False)
        adapter.prepare()
        try:
            sample = _sample()
            record = adapter.evaluate_sample(sample).to_mapping()
            assert record["prediction_success"] is True, record.get("error")
            np.testing.assert_allclose(record["y_pred"], sample.y_support, atol=1e-9)
            np.testing.assert_allclose(record["y_pred_val"], sample.y_validation, atol=1e-9)
        finally:
            adapter.close()

    def test_a_square_root_written_as_sqrt_is_read(self, engine, tmp_path) -> None:
        """SymPy, and with it most methods, print the square root as sqrt(...); an answer must not fail because of the
        spelling. An engine whose config defines ``sqrt`` (SimpliPy 0.15's ``defined_functions:``) reads it at its own
        head, and the prediction keeps it as written, priced as written; an engine without the definition (SimpliPy
        0.14) has no such head, and the root is written with the operator it has, rootn(u, 2)."""
        worker = _write_worker(tmp_path, '''
            def fit(x, y, *, x_val, variables, meta, options, state):
                return {"expression": "sqrt(%s**2) + sqrt(4)*%s" % (variables[0], variables[1])}
        ''')
        adapter = SubprocessAdapter(worker=worker, simplipy_engine=engine, drop_unused_variables=False)
        adapter.prepare()
        try:
            sample = _sample()
            record = adapter.evaluate_sample(sample).to_mapping()
            assert record["prediction_success"] is True, record.get("error")
            prefix = record["predicted_expression_prefix"]
            if "sqrt" in (getattr(engine, "defined_functions", None) or {}):
                assert prefix.count("sqrt") == 2 and "rootn" not in prefix, prefix
            else:
                assert "sqrt" not in prefix and prefix.count("rootn") == 2, prefix
            np.testing.assert_allclose(record["y_pred"], np.abs(sample.x_support[:, :1]) + 2 * sample.x_support[:, 1:2], atol=1e-9)
        finally:
            adapter.close()

    def test_runs_in_a_foreign_interpreter(self, engine, tmp_path) -> None:
        venv = tmp_path / "venv"
        made = subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], capture_output=True, text=True)
        if made.returncode != 0:  # pragma: no cover - platform dependent
            pytest.skip(f"cannot create a venv here: {made.stderr.strip()[:200]}")
        python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        adapter = SubprocessAdapter(worker="example", simplipy_engine=engine, python=str(python))
        adapter.prepare()
        try:
            # The worker reports its own sys.executable: the venv's launcher, not the base interpreter.
            assert Path(adapter.worker_info()["python"]) == python
            record = adapter.evaluate_sample(_sample()).to_mapping()
            assert record["prediction_success"] is True, record.get("error")
        finally:
            adapter.close()


class TestFailureHandling:
    def test_only_the_runner_says_a_failure_is_srbfs(self, engine, tmp_path) -> None:
        """A worker whose method answered but whose answer it cannot write down raises ``Unwritable``: the runner
        records srbf's failure (``error_class: infra``) with the time and ``extra`` the exception carries. A class a
        worker writes into the dict it returns is not read, whatever it says: the method's error stays the method's."""
        worker = _write_worker(tmp_path, '''
            from srbf_worker_helpers import Unwritable
            def fit(x, y, *, x_val, variables, meta, options, state):
                if meta["eq_id"] == "unwritable":
                    raise Unwritable("cannot write it", fit_time=1.5, extra={"n_candidates_unwritable": 1})
                return {"error": "no beam converged", "error_class": meta["eq_id"]}
        ''')
        adapter = SubprocessAdapter(worker=worker, simplipy_engine=engine, drop_unused_variables=False)
        adapter.prepare()
        try:
            infra = adapter.evaluate_sample(_sample(eq_id="unwritable")).to_mapping()
            assert infra["prediction_success"] is False and infra["error_class"] == "infra"
            assert infra["error"] == "srbf_worker_helpers.Unwritable: cannot write it"
            assert infra["fit_time"] == 1.5 and infra["n_candidates_unwritable"] == 1
            for named in ("infra", "timeout"):
                other = adapter.evaluate_sample(_sample(eq_id=named)).to_mapping()
                assert other["error"] == "no beam converged" and other["error_class"] == "method"
        finally:
            adapter.close()

    def test_an_answer_with_a_non_finite_number_is_the_methods_failure_not_srbfs(self, engine, tmp_path) -> None:
        """A worker writes its answer as the Flash-ANSR workers do (``prefix_to_infix``, ``Unwritable`` where that
        fails). An answer whose fitted constant overflowed is written and reaches the judge, which does not read it:
        the method's failure (``error_class: method``), never srbf's (``infra``, which asks for the unit's rerun)."""
        from srbf.benchmark import record_error_class

        worker = _write_worker(tmp_path, '''
            from srbf_worker_helpers import Unwritable, prefix_to_infix
            def fit(x, y, *, x_val, variables, meta, options, state):
                names = {"x%d" % (i + 1): name for i, name in enumerate(variables)}
                try:
                    return {"expression": prefix_to_infix(["*", 'float("inf")', "x1"], names), "fit_time": 0.5}
                except ValueError as exc:
                    raise Unwritable(str(exc), fit_time=0.5)
        ''')
        adapter = SubprocessAdapter(worker=worker, simplipy_engine=engine, drop_unused_variables=False)
        adapter.prepare()
        try:
            record = adapter.evaluate_sample(_sample()).to_mapping()
        finally:
            adapter.close()
        assert record["prediction_success"] is False and record["predicted_expression"] == "(inf * x1)"
        assert record["error"].startswith('Failed to parse worker expression: the judge does not read float("inf")')
        record_error_class(record)
        assert record["error_class"] == "method"

    WORKER = '''
        import os, time
        def fit(x, y, *, x_val, variables, meta, options, state):
            if meta.get("eq_id") == "bad":
                raise ValueError("this problem is poison")
            if meta.get("eq_id") == "slow":
                time.sleep(5)
            if meta.get("eq_id") == "crash":
                os._exit(3)
            return {"expression": "2*x1 - 0.5*x2 + 1"}
    '''

    def test_a_failing_fit_is_recorded_and_the_worker_stays_up(self, engine, tmp_path) -> None:
        adapter = SubprocessAdapter(worker=_write_worker(tmp_path, self.WORKER), simplipy_engine=engine, drop_unused_variables=False)
        adapter.prepare()
        try:
            bad = adapter.evaluate_sample(_sample(eq_id="bad")).to_mapping()
            assert bad["prediction_success"] is False and "poison" in bad["error"]
            assert "Traceback" in bad["error_detail"] and bad["error_class"] == "method"
            good = adapter.evaluate_sample(_sample(eq_id="fine")).to_mapping()
            assert good["prediction_success"] is True
            assert adapter._restarts == 0
        finally:
            adapter.close()

    def test_timeout_kills_restarts_then_gives_up(self, engine, tmp_path) -> None:
        adapter = SubprocessAdapter(worker=_write_worker(tmp_path, self.WORKER), simplipy_engine=engine,
                                    timeout=0.5, max_restarts=1, drop_unused_variables=False)
        adapter.prepare()
        try:
            first = adapter.evaluate_sample(_sample(eq_id="slow")).to_mapping()
            assert first["prediction_success"] is False and first["error"].startswith("WorkerTimeout")
            assert first["error_class"] == "timeout"
            assert adapter._restarts == 1 and adapter._process is not None        # restarted once
            second = adapter.evaluate_sample(_sample(eq_id="slow")).to_mapping()
            assert second["prediction_success"] is False
            assert adapter._process is None                                        # two in a row: budget exhausted
            with pytest.raises(MethodUnavailable, match=r"worker unavailable: given up after 2 crashes or timeouts in a row "
                                                        r"\(max_restarts 1\), the last: "):
                adapter.evaluate_sample(_sample(eq_id="fine"))                     # never tried, so no record
        finally:
            adapter.close()

    def test_a_config_that_sets_no_budget_gets_the_shipped_configs_one(self, engine, tmp_path) -> None:
        from srbf.config import build_model_adapter

        worker = _write_worker(tmp_path, self.WORKER)
        built = build_model_adapter({"type": "subprocess", "worker": str(worker), "simplipy_engine": "acj-4-llm_0.15"})
        assert built.max_restarts == 100 == SubprocessAdapter(worker=worker, simplipy_engine=engine).max_restarts

    def test_failures_apart_do_not_exhaust_the_budget(self, engine, tmp_path) -> None:
        """The budget counts failures in a row. A worker that times out on two problems of a catalog, with answered
        problems between them, still tries every later problem (uDSR*, 2026-10-01: two 2-h timeouts in soose-fc left
        100 of its 200 problems unattempted and recorded as failures)."""
        adapter = SubprocessAdapter(worker=_write_worker(tmp_path, self.WORKER), simplipy_engine=engine,
                                    timeout=0.5, max_restarts=1, drop_unused_variables=False)
        adapter.prepare()
        try:
            outcomes = [adapter.evaluate_sample(_sample(eq_id=eq_id)).to_mapping()["prediction_success"]
                        for eq_id in ("slow", "fine", "slow", "fine")]
            assert outcomes == [False, True, False, True]          # the second timeout did not end the run
            assert adapter._restarts == 0 and adapter._process is not None
        finally:
            adapter.close()

    def test_a_crash_is_recorded_with_the_exit_code(self, engine, tmp_path) -> None:
        adapter = SubprocessAdapter(worker=_write_worker(tmp_path, self.WORKER), simplipy_engine=engine,
                                    max_restarts=1, drop_unused_variables=False)
        adapter.prepare()
        try:
            crashed = adapter.evaluate_sample(_sample(eq_id="crash")).to_mapping()
            assert crashed["prediction_success"] is False
            assert crashed["error"].startswith("WorkerCrashed") and "returncode 3" in crashed["error"]
            assert crashed["error_class"] == "method"
            assert adapter.evaluate_sample(_sample(eq_id="fine")).to_mapping()["prediction_success"] is True
        finally:
            adapter.close()

    def test_the_exit_code_is_read_once_the_worker_has_exited(self, engine, tmp_path) -> None:
        """A dying process's socket closes before the process can be reaped, so the end of the stream can arrive while
        the worker is still exiting; the record still carries its exit code. Here the window is widened to 0.5 s."""
        worker = _write_worker(tmp_path, '''
            import os, stat, time
            def fit(x, y, *, x_val, variables, meta, options, state):
                for fd in range(3, 1024):            # close the protocol's socket, then take a while to exit
                    try:
                        if stat.S_ISSOCK(os.fstat(fd).st_mode):
                            os.close(fd)
                    except OSError:
                        pass
                time.sleep(0.5)
                os._exit(3)
        ''')
        adapter = SubprocessAdapter(worker=worker, simplipy_engine=engine, max_restarts=0, drop_unused_variables=False)
        adapter.prepare()
        try:
            crashed = adapter.evaluate_sample(_sample()).to_mapping()
            assert crashed["error"] == "WorkerCrashed: worker exited (returncode 3)"
        finally:
            adapter.close()

    def test_unparseable_expression_is_an_error_record(self, engine, tmp_path) -> None:
        worker = _write_worker(tmp_path, '''
            def fit(x, y, *, x_val, variables, meta, options, state):
                return {"expression": "2*x1 +"}
        ''')
        adapter = SubprocessAdapter(worker=worker, simplipy_engine=engine, drop_unused_variables=False)
        adapter.prepare()
        try:
            record = adapter.evaluate_sample(_sample()).to_mapping()
            assert record["prediction_success"] is False
            assert record["error"].startswith("Failed to")
        finally:
            adapter.close()


class TestHelpers:
    def test_legacy_vocabulary_is_respelled(self) -> None:
        legacy = ["+", "mult2", "x1", "pow1_3", "div3", "pow2", "x2"]
        assert helpers.respell_legacy_prefix(legacy) == ["+", "*", "2", "x1", "rootn", "/", "pow", "x2", "2", "3", "3"]

    def test_prefix_to_infix_round_trips_through_the_engine(self, engine) -> None:
        prefix = ["+", "*", "2", "x1", "rootn", "x2", "3"]
        infix = helpers.prefix_to_infix(prefix)
        assert list(engine.infix_to_prefix(infix)) == prefix

    def test_substitute_placeholders(self) -> None:
        out = helpers.substitute_placeholders(["*", "<constant>", "x1"], [2.5])
        assert out == ["*", "2.5", "x1"]
        with pytest.raises(ValueError):
            helpers.substitute_placeholders(["*", "<constant>", "x1"], [1.0, 2.0])

    def test_evaluate_prefix_uses_the_engine_realizations(self, engine) -> None:
        rows = np.array([[1.0, 8.0], [4.0, -8.0]])
        (values,) = evaluate_prefix(engine, ["+", "*", "2", "x1", "rootn", "x2", "3"], ["x1", "x2"], rows)
        np.testing.assert_allclose(values.ravel(), [4.0, 6.0])

    def test_resolve_worker(self, tmp_path) -> None:
        assert resolve_worker("example") == BUILTIN_WORKERS["example"]
        with pytest.raises(ValueError, match="not found"):
            resolve_worker(tmp_path / "missing.py")


class TestConfig:
    def test_subprocess_block_builds_the_adapter(self, monkeypatch) -> None:
        from srbf import config as run_config
        monkeypatch.setattr(run_config, "resolve_simplipy_engine", lambda cfg, adapter_name: object())
        adapter = run_config.build_model_adapter({
            "type": "subprocess", "worker": "example", "simplipy_engine": "unused",
            "options": {"ridge": 0.1}, "timeout": 30, "env": {"OMP_NUM_THREADS": 4}, "max_restarts": 2})
        assert isinstance(adapter, SubprocessAdapter)
        assert adapter.options == {"ridge": 0.1} and adapter.timeout == 30.0
        assert adapter.env == {"OMP_NUM_THREADS": "4"} and adapter.max_restarts == 2
        assert adapter.python == sys.executable

    def test_subprocess_block_requires_a_worker(self, monkeypatch) -> None:
        from srbf import config as run_config
        monkeypatch.setattr(run_config, "resolve_simplipy_engine", lambda cfg, adapter_name: object())
        with pytest.raises(ValueError, match="worker"):
            run_config.build_model_adapter({"type": "subprocess", "simplipy_engine": "unused"})


#: A child that burns 0.3 CPU s, counted on CPU and not on wall: the same work however loaded the machine is.
_BURN_CPU = "import time\nend = time.process_time() + 0.3\nwhile time.process_time() < end:\n    pass\n"


@pytest.mark.skipif(not os.path.isdir("/proc"), reason="needs /proc")
def test_the_tree_keeps_the_cpu_of_the_children_it_reaped() -> None:
    """A child's CPU stays in its parent's count once the parent has reaped it (cutime, cstime), so a worker whose
    pool ends inside a hang window keeps the pool's work in that window. Checked on CPU alone, without a window: a
    machine's load cannot fail it, and dropping the reaped children's CPU fails it by the child's whole 0.3 CPU s."""
    from srbf.subprocess_adapter import process_tree

    before = sum(process_tree(os.getpid()).values())
    subprocess.run([sys.executable, "-c", _BURN_CPU], check=True)       # waits for the child, so it is reaped
    assert sum(process_tree(os.getpid()).values()) - before >= 0.25


class TestHangPolicy:
    """A worker that shows no CPU activity for ten minutes while a problem is in flight is hung;
    the problem is retried once in a fresh worker, a second hang fails it, and every hang is logged apart for
    statistics. The window is 2 s here instead of 600 s, and the CPU a window must hold shrinks with it, to 1 CPU s per
    60 s, which is stricter than srbf's 1 CPU s per 600 s. Everything else is the production path. (1 CPU s in a 2 s window would ask a busy tree for half a core,
    which a test process does not get on a loaded machine: a busy tree was called hung there.) An idle worker reads
    0.0 CPU s a window, and the pool test's worker whose children's CPU went uncounted 0.00-0.02 CPU s, the clock's
    tick; test_the_tree_keeps_the_cpu_of_the_children_it_reaped checks that count on CPU alone."""

    IDLE_CPU_S = 2.0 / 60.0

    WORKER = '''
        import os, time
        MARK = {mark!r}
        def _burn(seconds):
            end = time.time() + seconds
            while time.time() < end:
                pass
        def fit(x, y, *, x_val, variables, meta, options, state):
            eq = meta.get("eq_id")
            if eq == "pool":                         # the work runs in two processes that start and end inside
                import multiprocessing                # one window (the watchdog samples every 2 s from the
                time.sleep(2.3)                       # request on) while the worker waits for them
                ctx = multiprocessing.get_context("fork")
                procs = [ctx.Process(target=_burn, args=(1.2,)) for _ in range(2)]
                for proc in procs:
                    proc.start()
                for proc in procs:
                    proc.join()
                time.sleep(1.0)
            if eq == "sleeps":                       # a deadlock: alive, silent, no CPU
                time.sleep(3600)
            if eq == "sleeps-once" and not os.path.exists(MARK):
                open(MARK, "w").close()
                time.sleep(3600)
            if eq == "spins":                        # working hard for longer than the window, then answers
                end = time.time() + 5.0
                while time.time() < end:
                    pass
            if eq == "works-until-mark":             # working hard until the mark is there, however loaded the machine is
                end = time.time() + 120.0
                while time.time() < end and not os.path.exists(MARK):
                    pass
            if eq == "stalls-busy":                  # busy for far longer than any limit here; it leaves a mark if it
                _burn(60.0)                          # ever gets to its end
                open(MARK, "w").close()
            return {{"expression": "2*x1 - 0.5*x2 + 1"}}
    '''

    def _adapter(self, engine, tmp_path):
        worker = _write_worker(tmp_path, self.WORKER.format(mark=str(tmp_path / "hung-once")))
        return SubprocessAdapter(worker=worker, simplipy_engine=engine, drop_unused_variables=False, timeout=600,
                                 hang_after_idle_s=2.0, hang_idle_cpu_s=self.IDLE_CPU_S,
                                 hang_log=str(tmp_path / "hangs.jsonl"))

    def _log(self, tmp_path):
        path = tmp_path / "hangs.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def test_a_silent_worker_is_retried_once_then_failed(self, engine, tmp_path) -> None:
        adapter = self._adapter(engine, tmp_path)
        adapter.prepare()
        try:
            row = adapter.evaluate_sample(_sample(eq_id="sleeps")).to_mapping()
            assert row["prediction_success"] is False and row["error"].startswith("hung twice")
            assert row["error_class"] == "timeout"
            assert row["worker_hangs"] == 2 and "WorkerHang" in row["error"]
            events = self._log(tmp_path)
            assert [e["outcome"] for e in events] == ["retry", "failed"] and all(e["kind"] == "idle" for e in events)
            assert all(e["eq_id"] == "sleeps" and e["window_cpu_s"] < self.IDLE_CPU_S for e in events)
            assert adapter._restarts == 0                                   # hangs never spend the crash budget
            after = adapter.evaluate_sample(_sample(eq_id="fine")).to_mapping()
            assert after["prediction_success"] is True and after["worker_hangs"] == 0
        finally:
            adapter.close()

    def test_a_hang_that_does_not_recur_is_recovered(self, engine, tmp_path) -> None:
        adapter = self._adapter(engine, tmp_path)
        adapter.prepare()
        try:
            row = adapter.evaluate_sample(_sample(eq_id="sleeps-once")).to_mapping()
            assert row["prediction_success"] is True and row["worker_hangs"] == 1
            assert [e["outcome"] for e in self._log(tmp_path)] == ["retry", "recovered"]
        finally:
            adapter.close()

    def test_a_slow_fit_that_computes_is_reported_and_goes_on(self, engine, tmp_path) -> None:
        """A fit that takes far longer than the ones before it may be stuck or just slow, and no measure tells the two
        apart. It is reported, with a warning and in the log, and it goes on to its answer. This one works until the
        report is in the log."""
        worker = _write_worker(tmp_path, self.WORKER.format(mark=str(tmp_path / "hangs.jsonl")))
        adapter = SubprocessAdapter(worker=worker, simplipy_engine=engine, drop_unused_variables=False,
                                    hang_overdue_factor=20, hang_overdue_floor_s=2.0, hang_overdue_min_history=3,
                                    hang_log=str(tmp_path / "hangs.jsonl"))
        adapter.prepare()
        try:
            adapter._answered_s[:] = [0.01, 0.01, 0.01]
            assert adapter._overdue_limit() == 2.0
            with pytest.warns(RuntimeWarning, match=r"the fit of problem works-until-mark has run for \d+ s, the median of this run's 3 fits "
                                                    r"is 0\.01 s; it goes on"):
                row = adapter.evaluate_sample(_sample(eq_id="works-until-mark")).to_mapping()
            assert row["prediction_success"] is True and row["worker_hangs"] == 0 and row.get("error") is None
            assert [(e["kind"], e["outcome"], e["limit_s"]) for e in self._log(tmp_path)] == [("overdue", "goes on", 2.0)]
        finally:
            adapter.close()

    def test_a_fit_at_the_limit_is_not_tried_again(self, engine, tmp_path) -> None:
        """It computed all the time, so a second try would take as long. An idle one is tried again."""
        adapter = self._adapter(engine, tmp_path)
        adapter.timeout = 5.0
        adapter.prepare()
        try:
            row = adapter.evaluate_sample(_sample(eq_id="stalls-busy")).to_mapping()
            assert row["error"].startswith("WorkerTimeout: no reply within 5 s") and row["error_class"] == "timeout"
            assert row["worker_hangs"] == 0
            assert [(e["kind"], e["outcome"]) for e in self._log(tmp_path)] == [("timeout", "failed")]
        finally:
            adapter.close()

    def test_a_config_without_limits_gets_srbfs_own(self, engine, tmp_path, monkeypatch) -> None:
        """25 hours, above the 24 hours at which a method stops itself, and 10 minutes without work. null takes one away."""
        import srbf.config
        from srbf.subprocess_adapter import IDLE_S

        worker = str(_write_worker(tmp_path, self.WORKER.format(mark=str(tmp_path / "mark"))))
        config = {"type": "subprocess", "worker": worker, "simplipy_engine": "acj-4-llm_0.15"}
        for built in (srbf.config.build_model_adapter(config), SubprocessAdapter(worker=worker, simplipy_engine=engine)):
            assert (built.timeout, built.hang_after_idle_s, built.hang_idle_cpu_s) == (25 * 3600, 600, 1)
            assert (built.hang_overdue_factor, built.hang_overdue_floor_s) == (100, 4 * 3600)
            assert (built.fit_memory_gib, built.card_memory_gib) == (32, 24)
        without = srbf.config.build_model_adapter({**config, "timeout": None, "hang_after_idle_s": None, "hang_overdue_factor": None,
                                                   "fit_memory_gib": None, "card_memory_gib": None})
        assert (without.timeout, without.hang_after_idle_s, without.hang_overdue_factor) == (None, None, None)
        assert (without.fit_memory_gib, without.card_memory_gib) == (None, None)

        assert IDLE_S == 600
        monkeypatch.setattr(srbf.config, "IDLE_S", 2.0)                  # the same rule with a shorter window
        adapter = srbf.config.build_model_adapter({**config, "hang_idle_cpu_s": self.IDLE_CPU_S, "timeout": 60})
        adapter.prepare()
        try:
            row = adapter.evaluate_sample(_sample(eq_id="sleeps")).to_mapping()
            assert row["error"].startswith("hung twice (WorkerHang: no CPU activity") and row["error_class"] == "timeout"
        finally:
            adapter.close()

    def test_a_job_that_stood_still_is_not_a_hang(self, engine, tmp_path, monkeypatch) -> None:
        """A suspended job stops srbf and the worker alike: the next look comes late, and the window starts over. Here
        every look counts as late, so the worker that sleeps is never called idle and runs into the limit."""
        from srbf import subprocess_adapter as sa

        assert sa._STOOD_STILL_S > 10 * sa._POLL_S
        monkeypatch.setattr(sa, "_STOOD_STILL_S", 0.5)
        adapter = self._adapter(engine, tmp_path)
        adapter.timeout = 9.0
        adapter.prepare()
        try:
            row = adapter.evaluate_sample(_sample(eq_id="sleeps")).to_mapping()
            assert row["error"].startswith("WorkerTimeout") and row["worker_hangs"] == 0
        finally:
            adapter.close()

    def test_work_done_in_processes_that_end_is_not_a_hang(self, engine, tmp_path) -> None:
        """A fit whose work runs in processes that start and end inside one window, the worker waiting for them: they
        are reaped, their CPU moves into the worker's count, and the window holds it (2.4 CPU s on a free core), so it
        is not idle; uncounted, the window would read the worker's own 0.00-0.02 CPU s and call it hung."""
        adapter = self._adapter(engine, tmp_path)
        adapter.prepare()
        try:
            row = adapter.evaluate_sample(_sample(eq_id="pool")).to_mapping()
            assert row["prediction_success"] is True and row["worker_hangs"] == 0, row.get("error")
            assert self._log(tmp_path) == []
        finally:
            adapter.close()

    def test_cpu_that_leaves_the_tree_is_not_a_hang(self, engine, tmp_path, monkeypatch) -> None:
        """A busy worker whose tree loses 100 CPU seconds (a descendant that ended and was reaped outside the tree):
        the window is negative, a change and not a stall, so nothing is killed; the windows after it are busy."""
        from srbf import subprocess_adapter as sa
        adapter = self._adapter(engine, tmp_path)
        adapter.prepare()
        try:
            start = time.monotonic()

            def tree(pid):
                t = time.monotonic() - start
                return {pid: (100.0 if t < 3.0 else 0.0) + 2.0 * t}     # 2 CPU s per second; samples at 2 s and 4 s
            monkeypatch.setattr(sa, "process_tree", tree)
            row = adapter.evaluate_sample(_sample(eq_id="spins")).to_mapping()
            assert row["prediction_success"] is True and row["worker_hangs"] == 0, row.get("error")
            assert self._log(tmp_path) == []
        finally:
            adapter.close()

    def test_a_busy_worker_is_not_a_hang(self, engine, tmp_path) -> None:
        adapter = self._adapter(engine, tmp_path)
        adapter.prepare()
        try:
            row = adapter.evaluate_sample(_sample(eq_id="spins")).to_mapping()
            assert row["prediction_success"] is True and row["worker_hangs"] == 0
            assert self._log(tmp_path) == []
        finally:
            adapter.close()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
class TestWorkerDescendants:
    """A worker that forks (a reward pool, a search's own processes) may die and leave its children running. They
    inherit the socket, so no end-of-stream ever comes: the adapter must notice that the worker itself has exited,
    and take everything it started along."""

    WORKER = '''
        import os, time
        PIDS = {pids!r}
        def fit(x, y, *, x_val, variables, meta, options, state):
            eq = meta.get("eq_id")
            if eq in ("orphans", "leaves-child"):
                child = os.fork()
                if child == 0:                       # inherits the worker's socket and holds it open
                    time.sleep(3600)
                    os._exit(0)
                with open(PIDS, "a") as fh:
                    fh.write(f"{{child}}\\n")
                if eq == "orphans":
                    os._exit(5)                      # the worker dies; its child lives on
            if eq == "group-child":                  # a child in a process group of its own, as a DSO fit runs
                child = os.fork()
                if child == 0:
                    os.setpgid(0, 0)
                    grandchild = os.fork()
                    if grandchild == 0:
                        time.sleep(3600)
                        os._exit(0)
                    with open(PIDS, "a") as fh:
                        fh.write(f"{{os.getpid()}}\\n{{grandchild}}\\n")
                    time.sleep(3600)
                    os._exit(0)
                while not os.path.exists(PIDS) or len(open(PIDS).read().split()) < 2:
                    time.sleep(0.01)
            return {{"expression": "2*x1 - 0.5*x2 + 1"}}
    '''

    def _adapter(self, engine, tmp_path, **kw):
        worker = _write_worker(tmp_path, self.WORKER.format(pids=str(tmp_path / "pids")))
        return SubprocessAdapter(worker=worker, simplipy_engine=engine, drop_unused_variables=False, **kw)

    @staticmethod
    def _children(tmp_path) -> list[int]:
        return [int(line) for line in (tmp_path / "pids").read_text().split()]

    @staticmethod
    def _returned(seconds, failure, call, *args):
        """``call(*args)``, waited for up to ``seconds`` on a daemon thread: a kill that missed leaves a survivor
        holding the worker's socket, and the call then waits for it forever instead of failing."""
        done = []

        def run():
            try:
                done.append((True, call(*args)))
            except BaseException as error:                             # re-raised below, in the test's thread
                done.append((False, error))

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(seconds)
        assert done, failure
        returned, value = done[0]
        if not returned:
            raise value
        return value

    @staticmethod
    def _kill(pids) -> None:
        """No sleeper outlives a failed run."""
        for pid in pids:
            try:
                os.kill(pid, 9)
            except ProcessLookupError:
                pass

    def test_a_dead_worker_whose_children_hold_the_socket_is_a_crash(self, engine, tmp_path, not_killed) -> None:
        adapter = self._adapter(engine, tmp_path, timeout=60, max_restarts=1)
        adapter.prepare()
        try:
            started = time.monotonic()
            row = self._returned(30, "the crash was never read: the worker's children outlived it",
                                 adapter.evaluate_sample, _sample(eq_id="orphans")).to_mapping()
            assert time.monotonic() - started < 20                     # not the 60 s timeout, and not forever
            assert row["prediction_success"] is False
            assert row["error"].startswith("WorkerCrashed") and "returncode 5" in row["error"]
            assert not not_killed(self._children(tmp_path))             # killed as the crash was read: no wait
            assert adapter.evaluate_sample(_sample(eq_id="fine")).to_mapping()["prediction_success"] is True
        except BaseException:
            self._kill(self._children(tmp_path))
            raise
        finally:
            adapter.close()

    def test_close_takes_what_the_worker_started_along(self, engine, tmp_path, killed, not_killed) -> None:
        adapter = self._adapter(engine, tmp_path)
        adapter.prepare()
        row = adapter.evaluate_sample(_sample(eq_id="leaves-child")).to_mapping()
        assert row["prediction_success"] is True
        (child,) = self._children(tmp_path)
        assert not killed(child)                                       # still running after the answer
        try:
            self._returned(30, "close() did not return: the worker's child outlived it", adapter.close)
            assert not not_killed([child])                             # killed as close() returned: no wait
        except BaseException:
            self._kill([child])
            raise

    def test_close_takes_along_what_runs_in_a_group_of_its_own(self, engine, tmp_path, not_killed) -> None:
        """A DSO fit runs in a process group of its own, so that it can be killed without its worker; closing the
        worker still takes the fit and what it forked along. (A survivor holds the worker's socket open, and closing
        the socket's reader then waits for it forever.)"""
        adapter = self._adapter(engine, tmp_path)
        adapter.prepare()
        row = adapter.evaluate_sample(_sample(eq_id="group-child")).to_mapping()
        assert row["prediction_success"] is True
        child, grandchild = self._children(tmp_path)
        try:
            assert os.getpgid(grandchild) == child                   # the child's group, not the worker's
            self._returned(30, "close() did not return: the child's group outlived the worker", adapter.close)
            assert not not_killed([child, grandchild])
        except BaseException:                                          # no sleeper outlives a failed run
            os.killpg(child, 9)
            raise


class TestWhatAWorkerSees:
    """A worker is handed the problem, never the answer, and every column of it."""

    PROBE = '''
        import json
        def fit(x, y, *, x_val, variables, meta, options, state):
            return {"expression": " + ".join(variables), "extra": {"seen_meta": sorted(meta), "n_columns": len(x[0])}}
    '''

    def test_the_law_never_crosses_the_socket(self, engine, tmp_path) -> None:
        adapter = SubprocessAdapter(worker=_write_worker(tmp_path, self.PROBE), simplipy_engine=engine)
        adapter.prepare()
        try:
            record = adapter.evaluate_sample(_sample()).to_mapping()
        finally:
            adapter.close()
        seen = set(record["seen_meta"])
        assert not seen & {"skeleton", "expression", "ground_truth_prefix", "ground_truth_infix", "skeleton_hash", "constants", "complexity"}
        assert "benchmark_eq_id" in seen

    def test_every_column_is_handed_over_whatever_the_law_uses(self, engine, tmp_path) -> None:
        # the law uses x1 and x2 only; a third column is part of the problem, and finding that out is the method's job
        sample = _sample(skeleton=("+", "*", "2", "x1", "x2"))
        extra = np.hstack([sample.x_support, np.ones((sample.x_support.shape[0], 1))])
        extra_val = np.hstack([sample.x_validation, np.ones((sample.x_validation.shape[0], 1))])
        metadata = {**sample.metadata, "variables": ["x1", "x2", "x3"], "variable_names": ["x1", "x2", "x3"]}
        wide = EvaluationSample(x_support=extra, y_support=sample.y_support, x_validation=extra_val,
                                y_validation=sample.y_validation, metadata=metadata)
        adapter = SubprocessAdapter(worker=_write_worker(tmp_path, self.PROBE), simplipy_engine=engine, drop_unused_variables=True)
        adapter.prepare()
        try:
            record = adapter.evaluate_sample(wide).to_mapping()
        finally:
            adapter.close()
        assert record["n_columns"] == 3

    def test_sympy_spellings_are_read_and_an_unknown_function_is_named(self, engine, tmp_path) -> None:
        worker = _write_worker(tmp_path, '''
            def fit(x, y, *, x_val, variables, meta, options, state):
                return {"expression": options["expression"].format(*variables)}
        ''')
        for expression, ok in (("Abs({0}) + E*{1}", True), ("Heaviside({0}) + {1}", False)):
            adapter = SubprocessAdapter(worker=worker, simplipy_engine=engine, options={"expression": expression})
            adapter.prepare()
            try:
                record = adapter.evaluate_sample(_sample()).to_mapping()
            finally:
                adapter.close()
            assert record["prediction_success"] is ok, record.get("error")
            if not ok:
                assert "does not read Heaviside" in record["error"]


def test_a_worker_fills_the_fields_that_report_on_its_prediction(tmp_path, engine):
    """The fields that say how the method ranked and scored its answer are the method's to fill (a Flash-ANSR worker
    sends its two-part code, log-probability, score and ranking); every other field of the row stays srbf's, and the
    worker's value for it is kept under worker_extra."""
    worker = """
    def fit(x, y, *, x_val, variables, meta, options, state):
        return {"expression": "x1", "fit_time": 1.0, "extra": {
            "predicted_mdl": 114.212, "predicted_log_prob": -37.5, "predicted_score": -2.4, "predicted_n_nodes": 22,
            "predicted_pareto_rank": -1, "ranking": {"mode": "mdl"}, "fit_time": 99.0, "eq_id": "other",
            "note": "kept"}}
    """
    adapter = SubprocessAdapter(worker=_write_worker(tmp_path, worker), simplipy_engine=engine)
    adapter.prepare()
    try:
        record = adapter.evaluate_sample(_sample()).to_mapping()
    finally:
        adapter.close()
    assert (record["predicted_mdl"], record["predicted_log_prob"], record["predicted_score"]) == (114.212, -37.5, -2.4)
    assert (record["predicted_n_nodes"], record["predicted_pareto_rank"]) == (22, -1)
    assert record["ranking"] == {"mode": "mdl"} and record["note"] == "kept"
    assert record["fit_time"] == 1.0 and record["eq_id"] == "toy"       # srbf's own fields stay srbf's
    assert record["worker_extra"] == {"fit_time": 99.0, "eq_id": "other"}


def test_a_worker_without_an_answer_does_not_fill_them(tmp_path, engine):
    """Without an `expression`, srbf's selection picks the answer among the candidates; the extra may describe another
    candidate, so its report stays under worker_extra and the row's fields stay empty."""
    worker = """
    def fit(x, y, *, x_val, variables, meta, options, state):
        return {"candidates": ["2.0*x1", "2.0*x1 - 0.5*x2 + 1.0"], "fit_time": 1.0,
                "extra": {"predicted_mdl": 5.0, "predicted_score": -1.0, "ranking": {"mode": "mdl"}}}
    """
    adapter = SubprocessAdapter(worker=_write_worker(tmp_path, worker), simplipy_engine=engine,
                                selection={"mode": "mdl"})
    adapter.prepare()
    try:
        record = adapter.evaluate_sample(_sample()).to_mapping()
    finally:
        adapter.close()
    assert record["prediction_success"] and record["predicted_expression"] == "2.0*x1 - 0.5*x2 + 1.0"
    assert record.get("predicted_mdl") is None and record.get("predicted_score") is None and record.get("ranking") is None
    assert record["worker_extra"] == {"predicted_mdl": 5.0, "predicted_score": -1.0, "ranking": {"mode": "mdl"}}


class TestSelection:
    """A worker that ends with several candidates and no rule for picking one (a hall of fame) returns them all;
    `selection: {mode: mdl}` picks the one with the shortest two-part code, Flash-ANSR's ranking."""

    WORKER = """
    def fit(x, y, *, x_val, variables, meta, options, state):
        return {"candidates": list(options["candidates"]), "fit_time": 2.0, "extra": {"note": "hall of fame"}}
    """
    EXACT = "2.0*x1 - 0.5*x2 + 1.0"

    def _adapter(self, tmp_path, engine, candidates, selection=None):
        adapter = SubprocessAdapter(worker=_write_worker(tmp_path, self.WORKER), simplipy_engine=engine,
                                    options={"candidates": candidates}, selection=selection)
        adapter.prepare()
        return adapter

    def test_the_shortest_two_part_code_wins_and_every_candidate_is_recorded(self, tmp_path, engine):
        # the second fits as well as the third to within the FVU floor (float64's epsilon) and costs more bits
        candidates = ["2.0*x1", self.EXACT + " + 1e-9*x1", self.EXACT, "log(x1)", "frobnicate(x1)"]
        adapter = self._adapter(tmp_path, engine, candidates, {"mode": "mdl"})
        try:
            record = adapter.evaluate_sample(_sample()).to_mapping()
        finally:
            adapter.close()
        assert record["prediction_success"] and record["predicted_expression"] == self.EXACT
        summary = record["selection"]
        assert summary["mode"] == "mdl" and summary["chosen"] == 2 and summary["n_points"] == 48
        rows = summary["candidates"]
        assert [r["expression"] for r in rows] == candidates
        assert rows[2]["fvu"] < 1e-20 and 0.0 < rows[1]["fvu"] < 1e-16                # both under the floor
        assert rows[2]["mdl_bits"] < rows[1]["mdl_bits"] and rows[2]["score"] < rows[1]["score"]
        assert rows[0]["fvu"] > 1e-3                                                 # simpler, but a worse fit
        assert np.isnan(rows[3]["score"])                                            # NaN on half the points
        assert "error" in rows[4] and np.isnan(rows[4]["score"])                     # the engine cannot read it
        assert record["worker_fit_time"] == 2.0 and record["fit_time"] == 2.0 + record["selection_time"]
        assert record["note"] == "hall of fame"
        np.testing.assert_allclose(record["y_pred"], _target(_sample().x_support), rtol=1e-12)

    def test_without_a_selection_the_problem_fails_and_says_why(self, tmp_path, engine):
        adapter = self._adapter(tmp_path, engine, [self.EXACT, "2.0*x1"])
        try:
            record = adapter.evaluate_sample(_sample()).to_mapping()
        finally:
            adapter.close()
        assert not record["prediction_success"] and "2 candidates and no single answer" in record["error"]
        assert record["error_class"] == "infra"
        assert "selection" not in record

    def test_no_candidate_with_a_finite_code_is_a_failed_problem(self, tmp_path, engine):
        adapter = self._adapter(tmp_path, engine, ["log(x1)", "frobnicate(x1)"], {"mode": "mdl"})
        try:
            record = adapter.evaluate_sample(_sample()).to_mapping()
        finally:
            adapter.close()
        assert not record["prediction_success"] and "finite two-part code" in record["error"]
        assert record["selection"]["chosen"] is None and len(record["selection"]["candidates"]) == 2

    @pytest.mark.parametrize("selection, message", [
        ({"mode": "fvu"}, "must be one of"), ({"mode": "mdl", "strength": 1e-2}, "unknown keys"), ("mdl", "a mapping"),
    ])
    def test_a_bad_selection_fails_when_the_adapter_is_built(self, selection, message):
        from srbf.subprocess_adapter import check_selection
        with pytest.raises(ValueError, match=message):
            check_selection(selection)

    def test_a_config_sets_it(self):
        from srbf.config import _subprocess_common_kwargs
        assert _subprocess_common_kwargs({"selection": {"mode": "mdl"}})["selection"] == {"mode": "mdl"}
        assert _subprocess_common_kwargs({})["selection"] is None

    def test_the_score_is_the_fitters(self):
        """The score a worker's pool is ranked by is the one srbf's fitter (srbf.fit, a port of flash-ansr's candidate
        path) ranks its own candidates by: one two-part code for every method."""
        from srbf.fit import scoring
        from srbf.subprocess_adapter import two_part_score
        for n in (1, 16, 48, 512, 7500):
            for fvu in (0.0, 1e-30, 1e-12, 3e-4, 0.5, 2.0):
                for bits in (3.0, 40.5, 250.0):
                    ours = two_part_score(fvu, bits, n)
                    theirs = scoring.score_from_fvu(fvu, 0, 0, None, 0.0, 0.0, 0.0, mdl=bits * 1000.0,
                                                    mdl_penalty=scoring.two_part_strength(n))
                    assert ours == pytest.approx(theirs, rel=1e-12, abs=1e-12), (n, fvu, bits)
        assert np.isnan(two_part_score(float("inf"), 10.0, 48)) and np.isnan(two_part_score(-1.0, 10.0, 48))
        assert two_part_score(0.1, float("nan"), 48) == float("inf")


class TestWorkerEnvironment:
    def test_srbfs_import_path_and_caches_stay_behind_and_the_config_adds_them_back(self) -> None:
        from srbf.subprocess_adapter import worker_environment
        parent = {"PATH": "/usr/bin", "HOME": "/home/u", "CUDA_VISIBLE_DEVICES": "1", "OMP_NUM_THREADS": "4",
                  "PYTHONPATH": "/srbf/src", "PYTHONHOME": "/py", "XDG_CACHE_HOME": "/srbf/cache", "HF_HOME": "/srbf/hf",
                  "HF_HUB_CACHE": "/srbf/hf/hub", "SIMPLIPY_IVL_NODE_BUDGET": "9", "HF_TOKEN": "t", "HF_HUB_OFFLINE": "1",
                  "JULIA_NUM_THREADS": "8"}
        env = worker_environment(parent, {"XDG_CACHE_HOME": "/worker/cache", "PYTHONPATH": ""})
        assert env["XDG_CACHE_HOME"] == "/worker/cache" and env["PYTHONPATH"] == ""   # the config's word is last
        for dropped in ("PYTHONHOME", "HF_HOME", "HF_HUB_CACHE", "SIMPLIPY_IVL_NODE_BUDGET"):
            assert dropped not in env, dropped
        for kept in ("PATH", "HOME", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "HF_TOKEN", "HF_HUB_OFFLINE", "JULIA_NUM_THREADS"):
            assert env[kept] == parent[kept], kept
        assert env["PYTHONUNBUFFERED"] == "1"
        assert "PYTHONPATH" not in worker_environment(parent)

    def test_a_worker_does_not_see_srbfs_pythonpath(self, tmp_path, engine, monkeypatch) -> None:
        worker = _write_worker(tmp_path, '''
            import os
            def fit(x, y, *, x_val, variables, meta, options, state):
                return {"expression": "x1", "extra": {"seen_path": os.environ.get("PYTHONPATH"),
                                                      "seen_cache": os.environ.get("XDG_CACHE_HOME"),
                                                      "seen_threads": os.environ.get("OMP_NUM_THREADS")}}
        ''')
        monkeypatch.setenv("PYTHONPATH", str(tmp_path / "srbf-side"))
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "srbf-cache"))
        monkeypatch.setenv("OMP_NUM_THREADS", "3")
        adapter = SubprocessAdapter(worker=str(worker), simplipy_engine=engine, env={"XDG_CACHE_HOME": str(tmp_path / "mine")})
        adapter.prepare()
        try:
            record = adapter.evaluate_sample(_sample()).to_mapping()
        finally:
            adapter.close()
        assert record["seen_path"] is None and record["seen_cache"] == str(tmp_path / "mine") and record["seen_threads"] == "3"
