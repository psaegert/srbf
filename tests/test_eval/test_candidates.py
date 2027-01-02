"""Every candidate of every method, stored next to the run's results and judged by srbf itself (srbf.candidates): the
judgement, the store, the run's side (Benchmark + CandidateRecorder), the worker protocol and the reading API."""
import json
import pickle
import signal
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from simplipy import SimpliPyEngine

from srbf import candidates as cand
from srbf.benchmark import Benchmark
from srbf.candidates import (
    STATUS_JUDGED, STATUS_UNEVALUABLE, STATUS_UNPRICED, STATUS_UNREADABLE, CandidateLog, CandidateRecorder,
    candidate_store_path, iter_candidates, judge_candidates, load_candidates, read_manifests, rejudge_candidates)
from srbf.core import EvaluationResult, EvaluationSample
from srbf.metrics.numeric import fvu
from srbf.store import ResultStore
from srbf.subprocess_adapter import SubprocessAdapter
from srbf.pricing import price_bits
from srbf.testing import toy_sample
from srbf.worker import runner


@pytest.fixture(scope="module")
def engine() -> SimpliPyEngine:
    return SimpliPyEngine.load("acj-4-llm_0.16", install=True)


EXACT = "2.0*v1 - 0.5*v2 + 1.0"     # toy_sample's law in the catalog's column names


def _toy(seed: int = 0, **kwargs) -> EvaluationSample:
    """toy_sample with catalog column names (v1, v2), as the srbf catalogs hand them over."""
    sample = toy_sample(seed, **kwargs)
    meta = dict(sample.metadata, variables=["v1", "v2"], variable_names=["v1", "v2"])
    return EvaluationSample(x_support=sample.x_support, y_support=sample.y_support, x_validation=sample.x_validation,
                            y_validation=sample.y_validation, metadata=meta)


def _judge(engine, expressions, sample=None, notation="infix", variables=("v1", "v2")):
    sample = sample or _toy()
    return judge_candidates(expressions, engine=engine, variables=list(variables), x_fit=sample.x_support,
                            y_fit=sample.y_support, x_val=sample.x_validation, y_val=sample.y_validation,
                            notation=notation)


# ---- the judgement -------------------------------------------------------------------------------------------------
class TestJudgement:
    def test_a_candidate_is_priced_and_its_fvu_taken_on_both_splits(self, engine):
        sample = _toy()
        j = _judge(engine, [EXACT, "2.0*v1"], sample)
        assert list(j.status) == [STATUS_JUDGED, STATUS_JUDGED] and j.reasons == ["", ""]
        assert j.fvu_fit[0] == 0.0 and j.fvu_val[0] == 0.0
        x, xv = sample.x_support, sample.x_validation
        assert j.fvu_fit[1] == fvu(sample.y_support, 2.0 * x[:, 0]) and j.fvu_val[1] == fvu(sample.y_validation, 2.0 * xv[:, 0])
        # the price is srbf's one price (srbf.pricing), of the prefix the judge read, in the ground truth's names
        assert j.prefixes[1] == "* 2.0 x1"
        assert j.bits[1] == price_bits(engine, ["*", "2.0", "x1"]) and j.bits[0] > j.bits[1] > 0

    def test_what_the_judge_cannot_read_evaluate_or_price_says_so(self, engine, monkeypatch):
        j = _judge(engine, ["zeta(v1)", "", "x9 + 1.0", "v1 + v2"], notation="infix")
        assert list(j.status[:2]) == [STATUS_UNREADABLE, STATUS_UNREADABLE]
        assert "zeta" in j.reasons[0] and np.isnan(j.bits[0]) and np.isnan(j.fvu_fit[0]) and j.prefixes[0] == ""
        # a variable the problem does not have is read, priced, and cannot be evaluated
        assert j.status[2] == STATUS_UNEVALUABLE and np.isfinite(j.bits[2]) and np.isnan(j.fvu_val[2])
        assert j.status[3] == STATUS_JUDGED
        # a price as srbf.pricing.pricer gives it, the keyword for the engine's refusals included
        monkeypatch.setattr(cand, "pricer", lambda e: (lambda prefix, refusals=None: float("nan") if "x2" in prefix else price_bits(e, prefix)))
        j = _judge(engine, ["v1 + v2", "v1"])
        assert list(j.status) == [STATUS_UNPRICED, STATUS_JUDGED] and np.isfinite(j.fvu_fit[0])
        assert j.reasons[0] == "the engine gives no finite price"          # a NaN without a refusal

    def test_a_candidate_the_written_price_refuses_is_unpriced_with_the_engines_reason(self, engine, monkeypatch):
        """Read and evaluated, but refused by the engine's written price: the status is unpriced and the reason is the
        engine's own (here the strict reader's message for a head the engine neither declares nor defines)."""
        written = engine.written_complexity

        def refusing(expression):
            if "x2" in expression:
                raise ValueError("unknown function 'x2' in 'x1 + x2': this engine declares no operator by that name")
            return written(expression)
        monkeypatch.setattr(engine, "written_complexity", refusing)
        j = _judge(engine, ["v1 + v2", "v1"])
        assert list(j.status) == [STATUS_UNPRICED, STATUS_JUDGED] and np.isfinite(j.fvu_fit[0]) and np.isnan(j.bits[0])
        assert j.reasons[0] == ("the engine does not price it: ValueError: unknown function 'x2' in 'x1 + x2': this "
                                "engine declares no operator by that name")
        assert j.reasons[1] == "" and j.bits[1] == 6.0

    def test_a_candidate_is_priced_as_written(self, engine):
        """Two spellings of one function, one canonical form: the judge prices each as the method wrote it."""
        j = _judge(engine, ["-v1 - v2", "-(v1 + v2)", "v1*v1", "v1**2"])
        assert list(j.status) == [STATUS_JUDGED] * 4
        assert list(j.bits) == [17.0, 16.0, 15.0, pytest.approx(11.585)]
        assert j.fvu_fit[0] == j.fvu_fit[1] and j.fvu_fit[2] == j.fvu_fit[3]

    def test_a_defined_function_is_read_priced_and_evaluated_as_written(self, engine_defining_sqrt,
                                                                        engine_without_definitions):
        """An engine whose config defines sqrt and cot keeps their heads: sqrt(u) is priced at 12 bits for a variable
        u and evaluated as rootn(u, 2). Without the definitions srbf writes the root rootn(u, 2) (14.585 bits), and
        cot is a function the judge does not read."""
        sample = _toy()
        defined = _judge(engine_defining_sqrt, ["sqrt(v1**2)", "sqrt(v1)", "cot(v1)"], sample)
        defined_prefix = _judge(engine_defining_sqrt, ["+ sqrt x1 x2"], sample, notation="prefix")
        assert defined.prefixes == ["sqrt pow x1 2", "sqrt x1", "cot x1"] and defined_prefix.prefixes == ["+ sqrt x1 x2"]
        assert list(defined.bits[1:]) == [12.0, 12.0]
        x = sample.x_support
        assert defined.status[0] == STATUS_JUDGED and defined.fvu_fit[0] == fvu(sample.y_support, np.abs(x[:, 0]))
        assert defined.status[2] == STATUS_JUDGED and defined.fvu_fit[2] == fvu(sample.y_support, 1.0 / np.tan(x[:, 0]))
        plain = _judge(engine_without_definitions, ["sqrt(v1)", "cot(v1)"], sample)
        assert plain.prefixes[0] == "rootn x1 2" and plain.bits[0] == pytest.approx(14.585)
        assert plain.status[1] == STATUS_UNREADABLE and "does not read cot" in plain.reasons[1]

    def test_a_long_sum_and_a_deep_nesting_are_evaluated(self, engine):
        """Python's parser refuses more than 200 nested brackets, which the engine's code of a sum of 200 terms has
        (every operator is a call). The judge evaluates token by token: no length and no depth is refused."""
        sample = _toy()
        x = sample.x_support[:, 0]
        for terms in (199, 201, 2000):
            j = _judge(engine, [" + ".join(["v1"] * terms)], sample)
            assert list(j.status) == [STATUS_JUDGED] and j.reasons == [""]
            assert j.fvu_fit[0] == pytest.approx(fvu(sample.y_support, terms * x), rel=1e-9)
        deep = _judge(engine, [" ".join(["sin"] * 2000 + ["x1"])], sample, notation="prefix")
        value = x
        for _ in range(2000):
            value = np.sin(value)
        assert list(deep.status) == [STATUS_JUDGED] and deep.fvu_fit[0] == fvu(sample.y_support, value)

    @pytest.mark.parametrize("text", [
        "2.0*v1 - 0.5*v2 + 1.0", "(v1 - v2)/(v1*v2) - 3", "sqrt(Abs(v1))**3 - (v1/7)**2", "exp(-v1**2/2)*sin(3*v2 + 1/3)",
        "Abs(v1)**(1/3) + 2**v2 + 7*pi", "-(-v1) - -2.5*tanh(v2)", "v2*0 + 4"])
    def test_the_values_are_those_of_the_engines_compiled_code(self, engine, text):
        """Bit for bit: the same operations on the same numbers in the same order."""
        rows = _toy().x_support
        prefix = cand._read_candidate(engine, text, "infix", ["v1", "v2"])
        with np.errstate(all="ignore"):
            compiled = engine.as_callable(prefix, ["x1", "x2"])(*rows.T)
        (values,) = cand.evaluate_prefix(engine, prefix, ["x1", "x2"], rows)
        assert values.tobytes() == np.broadcast_to(np.asarray(compiled, dtype=float), (len(rows),)).reshape(-1, 1).tobytes()

    def test_a_whole_number_beyond_64_bits_is_read_as_its_float(self, engine):
        """NumPy has no cosine of a Python integer beyond 64 bits; the engine's compile entry reads such a number as its
        nearest float64, and so does the judge."""
        (values,) = cand.evaluate_prefix(engine, ["*", "x1", "cos", str(10 ** 30)], ["x1"], np.ones((2, 1)))
        assert list(values.ravel()) == [np.cos(1e30)] * 2

    def test_a_malformed_prefix_is_refused(self, engine):
        for prefix in (["+", "x1"], ["x1", "x1"], []):
            with pytest.raises(ValueError):
                cand.evaluate_prefix(engine, prefix, ["x1"], np.ones((2, 1)))

    def test_a_placeholder_is_unreadable_candidates_carry_their_constants(self, engine):
        j = _judge(engine, ["* <constant> x1"], notation="prefix")
        assert j.status[0] == STATUS_UNREADABLE and "placeholder" in j.reasons[0]

    def test_a_written_non_finite_number_is_unreadable_and_named(self, engine):
        """What the workers' renderer writes for a non-finite number (a constant that overflowed) is judged: unreadable,
        the token named, never priced or evaluated."""
        from srbf.worker import srbf_worker_helpers as helpers

        names = {"x1": "v1", "x2": "v2"}
        texts = [helpers.prefix_to_infix(tokens, names) for tokens in
                 (["*", 'float("inf")', "x1"], ["*", 'float("-inf")', "x2"], ["+", 'float("nan")', "x1"])]
        j = _judge(engine, texts)
        assert list(j.status) == [STATUS_UNREADABLE] * 3 and np.isnan(j.bits).all() and np.isnan(j.fvu_fit).all()
        assert ['does not read float("inf")' in r for r in j.reasons] == [True, True, False]
        assert 'does not read float("nan")' in j.reasons[2]

    def test_a_non_finite_value_is_judged_at_an_infinite_fvu(self, engine):
        sample = _toy()
        j = _judge(engine, ["log(v1)"], sample)      # half the toy points are negative
        assert j.status[0] == STATUS_JUDGED and j.fvu_fit[0] == np.inf and np.isfinite(j.bits[0])

    def test_a_problem_without_held_out_points_has_no_held_out_fvu(self, engine):
        sample = _toy(n_validation=0)
        j = _judge(engine, [EXACT], sample)
        assert j.fvu_fit[0] == 0.0 and np.isnan(j.fvu_val[0]) and j.status[0] == STATUS_JUDGED

    def test_prefix_and_infix_notation_are_judged_alike(self, engine):
        a = _judge(engine, ["2.0*v1 + sin(v2)", "sqrt(v1**2) + Abs(v2)"])
        b = _judge(engine, ["+ * 2.0 x1 sin x2", "+ sqrt pow x1 2 Abs x2"], notation="prefix")
        assert a.prefixes == b.prefixes
        np.testing.assert_array_equal(a.bits, b.bits)
        np.testing.assert_array_equal(a.fvu_fit, b.fvu_fit)
        np.testing.assert_array_equal(a.status, b.status)

    def test_the_prediction_is_judged_as_the_table_judges_it(self, engine, tmp_path):
        """The worker's answer among its candidates gets the price and the FVU the table gives the record."""
        worker = tmp_path / "w.py"
        worker.write_text("def fit(x, y, *, x_val, variables, meta, options, state):\n"
                          "    return {'expression': 'sqrt(v1**2)*2.0 - 0.5*v2 + 1.25'}\n")
        adapter = SubprocessAdapter(worker=str(worker), simplipy_engine=engine)
        adapter.prepare()
        try:
            sample = _toy()
            record = dict(adapter.evaluate_sample(sample).to_mapping())
        finally:
            adapter.close()
        j = _judge(engine, record["candidate_expressions"], sample)
        assert j.prefixes[0].split() == list(engine.convert_expression(record["predicted_expression_prefix"]))
        assert j.bits[0] == price_bits(engine, record["predicted_expression_prefix"])
        assert j.fvu_fit[0] == fvu(sample.y_support, record["y_pred"])
        assert j.fvu_val[0] == fvu(sample.y_validation, record["y_pred_val"])


# ---- a candidate that takes too long ------------------------------------------------------------------------------
class TestJudgeTimeout:
    """One pathological candidate must not stall a problem: past its time it is unevaluable and the judge goes on."""

    @staticmethod
    def _spinning_evaluation(monkeypatch, token="sin"):
        real = cand.evaluate_prefix

        def evaluate(engine, prefix, *args, **kwargs):
            if token in prefix:
                while True:                    # a candidate whose evaluation never ends
                    pass
            return real(engine, prefix, *args, **kwargs)
        monkeypatch.setattr(cand, "evaluate_prefix", evaluate)

    def test_a_candidate_whose_evaluation_never_ends_is_unevaluable_and_the_rest_are_judged(self, engine, monkeypatch):
        self._spinning_evaluation(monkeypatch)
        threads, handler, timer = threading.active_count(), signal.getsignal(signal.SIGALRM), signal.getitimer(signal.ITIMER_REAL)
        started = time.monotonic()
        sample = _toy()
        j = judge_candidates([EXACT, "sin(v1)", "2.0*v1"], engine=engine, variables=["v1", "v2"], x_fit=sample.x_support,
                             y_fit=sample.y_support, x_val=sample.x_validation, y_val=sample.y_validation, timeout=0.3)
        assert time.monotonic() - started < 5.0
        assert list(j.status) == [STATUS_JUDGED, STATUS_UNEVALUABLE, STATUS_JUDGED]
        assert j.reasons[1] == "judging it took longer than 0.3 s"
        assert j.prefixes[1] == "sin x1" and np.isfinite(j.bits[1])        # it was read and priced before it stalled
        assert np.isnan(j.fvu_fit[1]) and np.isnan(j.fvu_val[1])
        assert j.fvu_val[0] == 0.0 and np.isfinite(j.fvu_val[2])
        assert threading.active_count() == threads                          # nothing was started to time it
        assert signal.getsignal(signal.SIGALRM) == handler                 # the alarm is put back as it was
        assert timer != (0.0, 0.0) or signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)

    def test_code_that_catches_every_exception_cannot_swallow_the_timeout(self, engine, monkeypatch):
        def price(prefix, refusals=None):
            try:
                time.sleep(60)
            except Exception:  # noqa: BLE001 - as the engine's own guards do
                return 1.0
            return 1.0
        monkeypatch.setattr(cand, "pricer", lambda e: price)
        started = time.monotonic()
        j = _judge_with_timeout(engine, ["v1"], 0.2)
        assert time.monotonic() - started < 5.0
        assert j.status[0] == STATUS_UNEVALUABLE and np.isnan(j.bits[0]) and "longer than 0.2 s" in j.reasons[0]

    @pytest.mark.parametrize("lost", [0, 1, 2])
    def test_the_reason_is_the_same_whichever_alarm_takes_effect(self, engine, monkeypatch, lost):
        """The candidate's code swallows the first alarms, as a failing ``int()`` or a bare ``except`` can."""
        import srbf.time_limit as tl
        monkeypatch.setattr(tl, "AGAIN_S", 0.02)
        swallowed = []

        def price(prefix, refusals=None):
            while True:
                try:
                    time.sleep(60)
                except tl.TimeIsUp:
                    if len(swallowed) == lost:
                        raise
                    swallowed.append(True)
        monkeypatch.setattr(cand, "pricer", lambda e: price)
        j = _judge_with_timeout(engine, ["v1"], 0.2)
        assert len(swallowed) == lost
        assert (j.status[0], j.reasons[0]) == (STATUS_UNEVALUABLE, "judging it took longer than 0.2 s")
        assert np.isnan(j.bits[0]) and np.isnan(j.fvu_fit[0]) and np.isnan(j.fvu_val[0])

    def test_an_alarm_set_before_survives_the_judgement(self, engine, monkeypatch):
        self._spinning_evaluation(monkeypatch)
        fired = []
        previous = signal.signal(signal.SIGALRM, lambda *a: fired.append(True))
        try:
            signal.setitimer(signal.ITIMER_REAL, 30.0)
            _judge_with_timeout(engine, ["sin(v1)", "v1"], 0.2)
            remaining, _ = signal.getitimer(signal.ITIMER_REAL)
            assert 25.0 < remaining < 30.0 and not fired          # still armed, less the time the judgement took
            signal.setitimer(signal.ITIMER_REAL, 0.05)
            time.sleep(0.5)
            assert fired                                            # and its own handler answers it
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, previous)

    def test_off_the_main_thread_the_judgement_runs_without_a_limit(self, engine):
        out = {}
        worker = threading.Thread(target=lambda: out.update(j=_judge_with_timeout(engine, [EXACT], 0.2)))
        worker.start()
        worker.join(60)
        assert list(out["j"].status) == [STATUS_JUDGED]

    def test_the_run_judges_with_the_default_limit(self):
        import inspect
        assert inspect.signature(judge_candidates).parameters["timeout"].default == cand.JUDGE_TIMEOUT_S == 300.0


def _judge_with_timeout(engine, expressions, timeout):
    sample = _toy()
    return judge_candidates(expressions, engine=engine, variables=["v1", "v2"], x_fit=sample.x_support,
                            y_fit=sample.y_support, x_val=sample.x_validation, y_val=sample.y_validation, timeout=timeout)


# ---- the store ----------------------------------------------------------------------------------------------------
class TestStore:
    def test_the_store_of_a_result_file_and_of_its_shards_is_one_directory(self, tmp_path):
        assert candidate_store_path(tmp_path / "choices_000064.pkl") == tmp_path / "choices_000064.candidates"
        assert candidate_store_path(tmp_path / "choices_000064.shard-3-of-8.pkl") == tmp_path / "choices_000064.candidates"
        assert candidate_store_path(tmp_path / "x.candidates") == tmp_path / "x.candidates"
        assert candidate_store_path(tmp_path) == tmp_path

    def test_the_store_keeps_any_number_and_length_of_candidates(self, tmp_path):
        # more and longer than srbf 0.22.0 kept; a judgement built directly, so the test does not judge 120,001 strings
        expressions = [f"v1 + {k}" for k in range(120_000)] + ["v1*" * 6000 + "v1"]
        n = len(expressions)
        j = cand.Judgement(prefixes=[""] * n, reasons=["r"] * n, bits=np.arange(n, dtype=np.float64),
                           fvu_fit=np.full(n, 0.5), fvu_val=np.full(n, np.nan),
                           status=np.full(n, STATUS_UNREADABLE, dtype=np.uint8))
        log = CandidateLog(tmp_path / "s.candidates", "choices_000001")
        log.append(0, expressions=expressions, judgement=j, notation="infix", variables=["v1"], prediction=n - 1)
        log.close()
        (c,) = list(iter_candidates(tmp_path / "s.candidates"))
        assert len(c) == n and c.expressions == expressions and np.flatnonzero(c.prediction).tolist() == [n - 1]
        np.testing.assert_array_equal(c.bits, j.bits)

    def test_a_problem_round_trips_with_its_strings_its_judgement_and_its_pick(self, engine, tmp_path):
        expressions = ["2.0*v1", EXACT, "zeta(v1)", "v1*π"]
        j = _judge(engine, expressions)
        j.fvu_fit[0] = 1e-50                       # float64 columns: a tiny FVU must not read as a perfect fit
        log = CandidateLog(tmp_path / "s.candidates", "choices_000001", judge={"fingerprint": "abc"}, run_meta={"ladder": 1})
        log.append(7, expressions=expressions, judgement=j, notation="infix", variables=["v1", "v2"], prediction=1,
                   meta={"benchmark_eq_id": "toy-7"})
        log.close()
        manifest = read_manifests(tmp_path / "s.candidates")["choices_000001"]
        assert manifest["kind"] == "candidates" and manifest["judge"] == {"fingerprint": "abc"}
        assert manifest["problems"] == 1 and manifest["run_meta"] == {"ladder": 1} and manifest["log"] == "choices_000001.log"
        (c,) = list(iter_candidates(tmp_path / "s.candidates"))
        assert c.row == 7 and len(c) == 4 and c.expressions == expressions
        assert c.prefixes[1] == j.prefixes[1].split() and c.prefixes[2] == []
        assert c.fvu_fit[0] == 1e-50 and c.fvu_fit.dtype == np.float64
        np.testing.assert_array_equal(c.bits, j.bits)
        np.testing.assert_array_equal(c.fvu_val, j.fvu_val)
        np.testing.assert_array_equal(c.status, j.status)
        assert list(c.prediction) == [False, True, False, False] and c.predicted == 1
        assert list(c.valid) == [True, True, False, False] and "zeta" in c.reasons[2]
        assert c.meta["benchmark_eq_id"] == "toy-7" and c.variables == ["v1", "v2"] and c.notation == "infix"
        assert not c.current                       # judged by a judge named "abc", not this one

    def test_what_the_method_knows_about_each_candidate_is_stored_as_it_gave_it(self, engine, tmp_path):
        expressions = ["2.0*v1", EXACT, "v1"]
        extras = {"log_prob": [-0.5, -1.25, float("nan")], "multiplicity": [np.int64(3), 1, None],
                  "origin": ["beam", np.array([1.5, 2.0]), {"refit": True}]}
        log = CandidateLog(tmp_path / "s.candidates", "c")
        log.append(0, expressions=expressions, judgement=_judge(engine, expressions), notation="infix",
                   variables=["v1", "v2"], extras=extras)
        log.append(1, expressions=expressions, judgement=_judge(engine, expressions), notation="infix",
                   variables=["v1", "v2"])
        with pytest.raises(ValueError, match=r"candidate_extras\['log_prob'\] has 2 values for 3 candidates"):
            log.append(2, expressions=expressions, judgement=_judge(engine, expressions), notation="infix",
                       variables=["v1", "v2"], extras={"log_prob": [0.0, 1.0]})
        log.close()
        stored = load_candidates(tmp_path / "s.candidates")
        assert list(stored) == [0, 1]
        got = stored[0].extras
        assert list(got) == ["log_prob", "multiplicity", "origin"]
        assert got["log_prob"][:2] == [-0.5, -1.25] and np.isnan(got["log_prob"][2])
        assert got["multiplicity"] == [3, 1, None] and got["origin"] == ["beam", [1.5, 2.0], {"refit": True}]
        assert stored[1].extras == {}

    def test_judging_a_problem_again_keeps_what_the_method_knew_about_its_candidates(self, engine, tmp_path):
        sample, expressions = _toy(0), ["2.0*v1", EXACT]
        log = CandidateLog(tmp_path / "r.candidates", "r", judge={"fingerprint": "old"})
        log.append(4, expressions=expressions, judgement=_judge(engine, expressions), notation="infix",
                   variables=["v1", "v2"], prediction=1, extras={"score": [0.25, 0.75]})
        log.close()
        with open(tmp_path / "r.pkl", "wb") as fh:
            pickle.dump({"eval_row_index": [4], "x": [sample.x_support], "y": [sample.y_support],
                         "x_val": [sample.x_validation], "y_val": [sample.y_validation]}, fh)
        assert cand.rejudge_candidates(tmp_path / "r.pkl", engine=engine) == 1
        (c,) = load_candidates(tmp_path / "r.pkl").values()
        assert c.current and c.extras == {"score": [0.25, 0.75]} and c.predicted == 1

    def test_the_newest_record_of_a_problem_counts_and_rows_select_problems(self, engine, tmp_path):
        log = CandidateLog(tmp_path / "s.candidates", "run")
        for row, exprs in ((3, ["v1"]), (1, ["v2", "v1"]), (3, ["v1 + v2"])):
            log.append(row, expressions=exprs, judgement=_judge(engine, exprs), notation="infix", variables=["v1", "v2"])
        log.close()
        everything = load_candidates(tmp_path / "s.candidates")
        assert list(everything) == [1, 3] and everything[3].expressions == ["v1 + v2"]
        assert everything[1].predicted is None and not everything[1].prediction.any()
        assert list(load_candidates(tmp_path / "s.candidates", rows=[3])) == [3]
        assert [c.row for c in iter_candidates(tmp_path / "s.candidates")] == [1, 3]   # superseded records are skipped

    def test_problems_of_different_catalogs_share_a_row_number_and_keep_their_own_candidates(self, engine, tmp_path):
        """A run over the problems of many catalogs (the timing order): row 0 of one catalog is not row 0 of the next, for
        the readers, for a second judging and for a problem that a later run leaves without candidates."""
        def problem(seed, catalog):
            sample = _toy(seed)
            sample.metadata.update(catalog=catalog, eval_row_index=0 if seed < 2 else 1)
            return sample

        def run(problems, adapter):
            Benchmark(_ListSource(problems), adapter).run(
                output_path=str(tmp_path / "r.pkl"), progress=False, verbose=False, summary_interval=None)

        run([problem(0, "a"), problem(1, "b"), problem(2, "b")], _HandingAdapter(engine))
        stored = load_candidates(tmp_path / "r.pkl")
        assert list(stored) == [("a", 0), ("b", 0), ("b", 1)]
        assert [(c.catalog, c.row, c.meta["benchmark_eq_id"]) for c in iter_candidates(tmp_path / "r.pkl")] == \
            [("a", 0, "toy-0"), ("b", 0, "toy-1"), ("b", 1, "toy-2")]
        assert list(load_candidates(tmp_path / "r.pkl", rows=[("b", 0)])) == [("b", 0)]
        assert not load_candidates(tmp_path / "r.pkl", rows=[0])                    # a bare row names none of them

        first = {key: list(c.fvu_val) for key, c in stored.items()}
        assert rejudge_candidates(tmp_path / "r.pkl", engine=engine) == 3           # each on its own points
        assert {key: list(c.fvu_val) for key, c in load_candidates(tmp_path / "r.pkl").items()} == first

        class Failing(_HandingAdapter):
            def evaluate_sample(self, sample):
                return EvaluationResult({**sample.clone_metadata(), "prediction_success": False, "error": "no answer"})

        run([problem(1, "b")], Failing(engine))                                     # takes back its own, no other's
        assert {key: len(c) for key, c in load_candidates(tmp_path / "r.pkl").items()} == \
            {("a", 0): 2, ("b", 0): 0, ("b", 1): 2}

    def test_a_store_its_run_appends_to_is_read_as_it_was_when_reading_began(self, engine, tmp_path):
        store = tmp_path / "s.candidates"
        log = CandidateLog(store, "run")
        for row in (0, 1):
            log.append(row, expressions=["v1"], judgement=_judge(engine, ["v1"]), notation="infix", variables=["v1", "v2"])
        reading = iter_candidates(store)
        assert next(reading).row == 0
        # the running job stores a new problem and fits problem 0 again while the reader is between records
        log.append(5, expressions=["v2"], judgement=_judge(engine, ["v2"]), notation="infix", variables=["v1", "v2"])
        log.append(0, expressions=["v1 + v2"], judgement=_judge(engine, ["v1 + v2"]), notation="infix",
                   variables=["v1", "v2"])
        log.close()
        assert [c.row for c in reading] == [1]
        assert {c.row: c.expressions for c in iter_candidates(store)} == {1: ["v1"], 5: ["v2"], 0: ["v1 + v2"]}

    def test_a_record_a_killed_run_left_unfinished_ends_the_log_and_the_next_writer_cuts_it(self, engine, tmp_path):
        store = tmp_path / "s.candidates"
        log = CandidateLog(store, "run")
        log.append(0, expressions=["v1"], judgement=_judge(engine, ["v1"]), notation="infix", variables=["v1", "v2"])
        log.append(1, expressions=["v2"], judgement=_judge(engine, ["v2"]), notation="infix", variables=["v1", "v2"])
        log.close()
        path = store / "run.log"
        whole = path.read_bytes()
        path.write_bytes(whole[:-7])               # the last record's write stopped short
        assert list(load_candidates(store)) == [0]
        with pytest.warns(RuntimeWarning, match="unfinished record"):
            log = CandidateLog(store, "run")
        log.append(2, expressions=["v1 + v2"], judgement=_judge(engine, ["v1 + v2"]), notation="infix",
                   variables=["v1", "v2"])
        log.close()
        assert list(load_candidates(store)) == [0, 2]
        flipped = bytearray(path.read_bytes())
        flipped[-3] ^= 0xFF                        # a damaged body fails its check
        path.write_bytes(bytes(flipped))
        assert list(load_candidates(store)) == [0]

    @pytest.mark.parametrize("where", ["header", "body"])
    def test_a_damaged_record_in_front_of_others_is_an_error_and_the_log_stays(self, engine, tmp_path, where):
        store = tmp_path / "s.candidates"
        log, ends = CandidateLog(store, "run"), [0]
        for row in range(3):
            log.append(row, expressions=["v1"], judgement=_judge(engine, ["v1"]), notation="infix", variables=["v1", "v2"])
            ends.append(log.path.stat().st_size)
        log.close()
        damaged = bytearray(log.path.read_bytes())
        damaged[ends[1] + 3 if where == "header" else ends[2] - 3] ^= 0xFF
        log.path.write_bytes(bytes(damaged))
        for read in (load_candidates, lambda s: CandidateLog(s, "run")):
            with pytest.raises(cand.DamagedLog, match=f"the record at byte {ends[1]} is damaged, and there are others behind it"):
                read(store)
        assert log.path.read_bytes() == bytes(damaged)

    def test_a_record_that_is_finished_while_the_log_is_read_is_no_damage(self, engine, tmp_path, monkeypatch):
        store = tmp_path / "s.candidates"
        log = CandidateLog(store, "run")
        for row in range(3):
            log.append(row, expressions=["v1"], judgement=_judge(engine, ["v1"]), notation="infix", variables=["v1", "v2"])
        log.close()
        whole, real = log.path.read_bytes(), cand._begins_behind
        log.path.write_bytes(whole[:len(whole) // 2])                       # half of the second one is there

        def finished(fh, start):
            log.path.write_bytes(whole)
            return real(fh, start)

        monkeypatch.setattr(cand, "_begins_behind", finished)
        assert list(cand.waiting_problems(store) for _ in range(1)) == [0]
        assert list(load_candidates(store)) == [0, 1, 2]

    def test_a_bad_pick_a_length_mismatch_or_an_unknown_notation_raises(self, engine, tmp_path):
        log = CandidateLog(tmp_path / "s.candidates", "run")
        j = _judge(engine, ["v1"])
        with pytest.raises(ValueError, match="prediction index"):
            log.append(0, expressions=["v1"], judgement=j, notation="infix", variables=["v1", "v2"], prediction=1)
        with pytest.raises(ValueError, match="judgements"):
            log.append(0, expressions=["v1", "v2"], judgement=j, notation="infix", variables=["v1", "v2"])
        with pytest.raises(ValueError, match="notation"):
            log.append(0, expressions=["v1"], judgement=j, notation="latex", variables=["v1", "v2"])
        log.close()


# ---- the worker protocol -------------------------------------------------------------------------------------------
class TestProtocol:
    def test_the_runner_and_srbf_keep_every_candidate_and_count_only_missing_entries(self):
        long = "v1+" * 20_000 + "v1"                   # 60,002 characters
        sample = ["v1", None, long, 3.5]
        assert runner._texts(sample) == cand.candidate_texts(sample) == (["v1", long, "3.5"], 1)
        assert not hasattr(runner, "MAX_CANDIDATES") and not hasattr(cand, "MAX_CANDIDATES")

    def test_the_runner_and_srbf_align_the_extras_with_the_candidates_they_keep(self):
        candidates = ["v1", None, "v2"]
        extras = {"log_prob": [-1.0, -2.0, np.float32(-3.0)], "kind": ["a", "b", "c"]}
        assert runner._extras(extras, candidates) == cand.aligned_extras(extras, candidates) == {
            "log_prob": [-1.0, -3.0], "kind": ["a", "c"]}
        for module, call in ((runner, runner._extras), (cand, cand.aligned_extras)):
            with pytest.raises(ValueError, match="has 2 values for 3 candidates"):
                call({"log_prob": [0.0, 1.0]}, candidates)
            with pytest.raises(TypeError, match="one value per candidate"):
                call([[0.0, 1.0, 2.0]], candidates)

    def test_any_number_of_candidates_is_kept_in_order(self):
        many = [f"v1 + {k}" for k in range(250_000)]
        assert runner._texts(many) == cand.candidate_texts(many) == (many, 0)

    def _adapter(self, tmp_path, engine, body, **kwargs):
        worker = tmp_path / "w.py"
        worker.write_text(textwrap.dedent(body))
        adapter = SubprocessAdapter(worker=str(worker), simplipy_engine=engine, **kwargs)
        adapter.prepare()
        return adapter

    def _record(self, adapter, sample=None):
        try:
            return dict(adapter.evaluate_sample(sample or _toy()).to_mapping())
        finally:
            adapter.close()

    def test_an_expression_and_its_front_arrive_with_the_expression_as_the_pick(self, tmp_path, engine):
        adapter = self._adapter(tmp_path, engine, f'''
            def fit(x, y, *, x_val, variables, meta, options, state):
                return {{"expression": "{EXACT}", "candidates": ["2.0*v1", "{EXACT}", None, "v1*" * 6000 + "v1"]}}
        ''')
        record = self._record(adapter)
        assert record["prediction_success"] and record["predicted_expression"] == "2.0*x1 - 0.5*x2 + 1.0"
        assert record["candidate_expressions"] == ["2.0*v1", EXACT, "v1*" * 6000 + "v1"]
        assert record["candidate_prediction"] == 1
        assert record["candidate_notation"] == "infix" and record["candidate_variables"] == ["v1", "v2"]
        assert record["candidates_dropped"] == 1       # the missing entry: the worker had no string for it

    def test_a_worker_s_many_and_long_candidates_all_arrive(self, tmp_path, engine):
        # more candidates, and longer ones, than srbf 0.22.0 kept (100,000 of at most 10,000 characters)
        adapter = self._adapter(tmp_path, engine, f'''
            def fit(x, y, *, x_val, variables, meta, options, state):
                return {{"expression": "{EXACT}",
                         "candidates": ["v1 + %d" % k for k in range(120_000)] + ["v1*" * 6000 + "v1"]}}
        ''')
        record = self._record(adapter)
        got = record["candidate_expressions"]
        assert len(got) == 120_002 and got[:3] == ["v1 + 0", "v1 + 1", "v1 + 2"] and got[119_999] == "v1 + 119999"
        assert got[120_000] == "v1*" * 6000 + "v1" and got[120_001] == EXACT and record["candidate_prediction"] == 120_001
        assert not record.get("candidates_dropped")

    def test_an_expression_the_worker_did_not_list_is_added_to_its_candidates(self, tmp_path, engine):
        adapter = self._adapter(tmp_path, engine, '''
            def fit(x, y, *, x_val, variables, meta, options, state):
                return {"expression": "2.0*v1", "candidates": ["v1", "v2"]}
        ''')
        record = self._record(adapter)
        assert record["candidate_expressions"] == ["v1", "v2", "2.0*v1"] and record["candidate_prediction"] == 2

    def test_what_the_worker_knows_about_each_candidate_arrives_with_it(self, tmp_path, engine):
        adapter = self._adapter(tmp_path, engine, '''
            def fit(x, y, *, x_val, variables, meta, options, state):
                return {"expression": "2.0*v1", "candidates": ["v1", None, "v2"],
                        "candidate_extras": {"log_prob": [-1.0, -2.0, -3.0], "beam": [0, 1, 2]}}
        ''')
        record = self._record(adapter)
        assert record["candidate_expressions"] == ["v1", "v2", "2.0*v1"] and record["candidate_prediction"] == 2
        # the missing entry's values leave with it; the answer srbf added has none of its own
        assert record["candidate_extras"] == {"log_prob": [-1.0, -3.0, None], "beam": [0, 2, None]}

    def test_extras_that_cannot_be_matched_to_their_candidates_fail_the_problem(self, tmp_path, engine):
        adapter = self._adapter(tmp_path, engine, '''
            def fit(x, y, *, x_val, variables, meta, options, state):
                return {"expression": "2.0*v1", "candidates": ["v1", "v2"], "candidate_extras": {"log_prob": [-1.0]}}
        ''')
        record = self._record(adapter)
        assert not record["prediction_success"] and "candidate_extras['log_prob'] has 1 values for 2" in record["error"]
        # the worker's code failed around the method, which never got to answer for itself: infra, not the method's miss
        assert record["error_class"] == "infra"

    def test_a_reply_whose_extras_srbf_cannot_match_is_infra_too(self, tmp_path, engine, monkeypatch):
        # srbf matches a reply's extras again on its side (a runner of another version may hand over a reply the
        # runner here would refuse); a mismatch found there is srbf's to rerun, like the runner's
        import srbf.subprocess_adapter as sa

        def refuse(extras, candidates):
            raise ValueError("candidate_extras['log_prob'] has 1 values for 2 candidates")

        monkeypatch.setattr(sa, "aligned_extras", refuse)
        adapter = self._adapter(tmp_path, engine, '''
            def fit(x, y, *, x_val, variables, meta, options, state):
                return {"expression": "2.0*v1", "candidates": ["v1", "v2"], "candidate_extras": {"log_prob": [-1.0, -2.0]}}
        ''')
        record = self._record(adapter)
        assert not record["prediction_success"] and record["error_class"] == "infra"
        assert "has 1 values for 2" in record["error"] and "Traceback" in record["error_detail"]

    def test_a_worker_cannot_call_its_own_error_infra(self, tmp_path, engine):
        # only the runner marks a reply infra; a method's error that names a class is still the method's
        adapter = self._adapter(tmp_path, engine, '''
            def fit(x, y, *, x_val, variables, meta, options, state):
                return {"error": "no beam converged", "error_class": "infra"}
        ''')
        record = self._record(adapter)
        assert not record["prediction_success"] and record["error_class"] == "method"

    def test_a_single_model_is_its_only_candidate(self, tmp_path, engine):
        adapter = SubprocessAdapter(worker="example", simplipy_engine=engine)
        adapter.prepare()
        record = self._record(adapter)
        assert record["candidate_expressions"] == [record["predicted_expression"].replace("x1", "v1").replace("x2", "v2")]
        assert record["candidate_prediction"] == 0 and record["candidates_dropped"] == 0

    def test_the_picked_candidate_is_the_pick_and_without_a_pick_the_candidates_stay(self, tmp_path, engine):
        body = f'''
            def fit(x, y, *, x_val, variables, meta, options, state):
                return {{"candidates": ["2.0*v1", "{EXACT}", "zeta(v1)"]}}
        '''
        record = self._record(self._adapter(tmp_path, engine, body, selection={"mode": "mdl"}))
        assert record["prediction_success"] and record["selection"]["chosen"] == 1
        assert record["candidate_expressions"] == ["2.0*v1", EXACT, "zeta(v1)"] and record["candidate_prediction"] == 1
        record = self._record(self._adapter(tmp_path, engine, body))
        assert not record["prediction_success"] and "no single answer" in record["error"]
        assert record["candidate_expressions"] == ["2.0*v1", EXACT, "zeta(v1)"] and record["candidate_prediction"] is None

    def test_an_unreadable_answer_fails_the_record_and_stays_the_pick(self, tmp_path, engine):
        adapter = self._adapter(tmp_path, engine, '''
            def fit(x, y, *, x_val, variables, meta, options, state):
                return {"expression": "zeta(v1)", "candidates": ["v1"]}
        ''')
        record = self._record(adapter)
        assert not record["prediction_success"] and record["candidate_expressions"] == ["v1", "zeta(v1)"]
        assert record["candidate_prediction"] == 1

    def test_a_failed_fit_hands_nothing_over(self, tmp_path, engine):
        adapter = self._adapter(tmp_path, engine, '''
            def fit(x, y, *, x_val, variables, meta, options, state):
                return {"error": "no luck", "candidates": ["v1"]}
        ''')
        record = self._record(adapter)
        assert not record["prediction_success"] and "candidate_expressions" not in record

    def test_the_example_worker_returns_a_nested_front_with_the_full_fit_as_the_pick(self, engine):
        adapter = SubprocessAdapter(worker="example", simplipy_engine=engine, options={"nested": True})
        adapter.prepare()
        record = self._record(adapter)
        exprs = record["candidate_expressions"]
        assert len(exprs) == 3 and record["candidate_prediction"] == 2 and "v2" not in exprs[1] and "v" not in exprs[0]
        j = _judge(engine, exprs)
        assert list(j.status) == [STATUS_JUDGED] * 3 and j.fvu_fit[2] < 1e-12 < j.fvu_fit[1] <= j.fvu_fit[0]


# ---- the run's side ------------------------------------------------------------------------------------------------
class _ListSource:
    def __init__(self, problems):
        self.problems = problems

    def __iter__(self):
        yield from self.problems

    def size_hint(self):
        return len(self.problems)


class _HandingAdapter:
    """An in-process adapter that hands its candidates over in the record, with a fixed fit time."""

    def __init__(self, engine, expressions=("2.0*v1", EXACT), prediction=1, notation="infix", fields=True):
        self.engine, self.expressions, self.prediction, self.notation, self.fields = engine, list(expressions), prediction, notation, fields

    def get_simplipy_engine(self):
        return self.engine

    def evaluate_sample(self, sample):
        record = sample.clone_metadata()
        record.update(prediction_success=True, fit_time=1.0, predicted_expression_prefix=["+", "x1", "x2"])
        if self.fields:
            record.update(candidate_expressions=list(self.expressions), candidate_notation=self.notation,
                          candidate_prediction=self.prediction)
        return EvaluationResult(record)


class _WatchedAdapter(_HandingAdapter):
    """A handing adapter that records whether it was prepared, warmed up or asked to fit; ``engine`` may be None."""

    def __init__(self, engine):
        super().__init__(engine)
        self.calls = []

    def prepare(self, *, data_source=None):
        self.calls.append("prepare")

    def evaluate_sample(self, sample):
        self.calls.append("warm-up" if sample.metadata.get("warmup") else "fit")
        return super().evaluate_sample(sample)


class TestRun:
    def test_the_run_judges_and_stores_every_problem_outside_the_fit_time(self, engine, tmp_path):
        out = tmp_path / "fastsrb" / "choices_000004.pkl"
        bench = Benchmark(_ListSource([_toy(0), _toy(1)]), _HandingAdapter(engine), result_store=ResultStore(),
                          engine_name="acj-4-llm_0.16", label={"ladder": 4})
        bench.run(output_path=str(out), progress=False, verbose=False, summary_interval=None)
        with open(out, "rb") as fh:
            snapshot = pickle.load(fh)
        assert not {"candidate_expressions", "candidate_prediction", "candidate_notation"} & set(snapshot)
        assert snapshot["fit_time"] == [1.0, 1.0] and snapshot["n_candidates"] == [2, 2]
        assert all(t > 0 for t in snapshot["candidates_judge_time"])
        store = candidate_store_path(out)
        assert store == tmp_path / "fastsrb" / "choices_000004.candidates"
        assert sorted(p.name for p in store.iterdir()) == ["choices_000004.json", "choices_000004.log"]
        problems = load_candidates(out)
        assert list(problems) == [0, 1]
        assert problems[1].predicted == 1 and problems[1].fvu_val[1] == 0.0 and problems[1].current
        assert problems[1].meta["prediction_success"] is True
        manifest = read_manifests(out)["choices_000004"]
        assert manifest["judge"]["engine"] == "acj-4-llm_0.16" and manifest["judge"]["fingerprint"] == cand.candidate_judge_fingerprint()
        assert manifest["run_meta"]["ladder"] == 4 and manifest["problems"] == 2

    def test_the_run_stores_what_the_method_knows_about_each_candidate(self, engine, tmp_path):
        class Adapter(_HandingAdapter):
            def evaluate_sample(self, sample):
                result = super().evaluate_sample(sample)
                result.values["candidate_extras"] = {"log_prob": [-0.5, -0.25]}
                return result

        out = tmp_path / "choices_000002.pkl"
        Benchmark(_ListSource([_toy(0)]), Adapter(engine)).run(
            output_path=str(out), progress=False, verbose=False, summary_interval=None)
        with open(out, "rb") as fh:
            assert "candidate_extras" not in pickle.load(fh)
        (c,) = load_candidates(out).values()
        assert c.extras == {"log_prob": [-0.5, -0.25]}

    def test_an_adapter_that_hands_nothing_over_has_its_prediction_as_its_only_candidate(self, engine, tmp_path):
        out = tmp_path / "choices_000001.pkl"
        Benchmark(_ListSource([_toy(0)]), _HandingAdapter(engine, fields=False)).run(
            output_path=str(out), progress=False, verbose=False, summary_interval=None)
        (c,) = list(iter_candidates(out))
        assert c.expressions == ["+ x1 x2"] and c.notation == "prefix" and c.predicted == 0 and c.valid.all()

    def test_switched_off_or_without_an_output_the_candidates_leave_the_record(self, engine, tmp_path):
        out = tmp_path / "choices_000001.pkl"
        snap = Benchmark(_ListSource([_toy(0)]), _HandingAdapter(engine), candidates=False).run(
            output_path=str(out), progress=False, verbose=False, summary_interval=None)
        assert not candidate_store_path(out).exists() and "candidate_expressions" not in snap and "n_candidates" not in snap
        snap = Benchmark(_ListSource([_toy(0)]), _HandingAdapter(engine)).run(progress=False, verbose=False,
                                                                              summary_interval=None)
        assert "candidate_expressions" not in snap and "n_candidates" not in snap

    def test_a_directory_can_be_named_and_shards_share_the_store(self, engine, tmp_path):
        named = tmp_path / "elsewhere"
        Benchmark(_ListSource([_toy(0)]), _HandingAdapter(engine), candidates=str(named)).run(
            output_path=str(tmp_path / "a.pkl"), progress=False, verbose=False, summary_interval=None)
        assert list(load_candidates(named)) == [0]
        for index, seed in ((0, 2), (1, 5)):
            Benchmark(_ListSource([_toy(seed)]), _HandingAdapter(engine), shard=(index, 2)).run(
                output_path=str(tmp_path / f"choices_000008.shard-{index}-of-2.pkl"), progress=False, verbose=False,
                summary_interval=None)
        assert list(load_candidates(tmp_path / "choices_000008.pkl")) == [2, 5]
        tags = sorted(read_manifests(tmp_path / "choices_000008.pkl"))
        assert tags == ["choices_000008.shard-0-of-2", "choices_000008.shard-1-of-2"]

    def test_a_problem_fitted_again_on_resume_replaces_its_candidates(self, engine, tmp_path):
        out = tmp_path / "choices_000001.pkl"
        Benchmark(_ListSource([_toy(0)]), _HandingAdapter(engine, expressions=["v1"], prediction=0)).run(
            output_path=str(out), progress=False, verbose=False, summary_interval=None)
        Benchmark(_ListSource([_toy(0)]), _HandingAdapter(engine, expressions=["v2", "v1 + v2"], prediction=1)).run(
            output_path=str(out), progress=False, verbose=False, summary_interval=None)
        (c,) = load_candidates(out).values()
        assert c.expressions == ["v2", "v1 + v2"] and c.predicted == 1

    @pytest.mark.parametrize("sharded", [False, True])          # the earlier run's log is this run's, or another one
    def test_a_problem_that_a_new_run_leaves_without_candidates_loses_those_of_the_earlier_run(
            self, engine, tmp_path, monkeypatch, sharded):
        """The result file is run again from scratch and its store is still there. The method fails problem 1, so the
        candidates it had for it in the earlier run are not this run's; nothing is written for problem 5, which the
        store never held."""

        class Failing(_HandingAdapter):
            def evaluate_sample(self, sample):
                if sample.metadata["eval_row_index"] == 0:
                    return super().evaluate_sample(sample)
                return EvaluationResult({**sample.clone_metadata(), "prediction_success": False, "error": "no answer"})

        def run(name, seeds, adapter):
            return Benchmark(_ListSource([_toy(seed) for seed in seeds]), adapter).run(
                output_path=str(tmp_path / name), progress=False, verbose=False, summary_interval=None)

        run("r.shard-0-of-2.pkl" if sharded else "r.pkl", [0, 1, 2], _HandingAdapter(engine))
        run("r.pkl", [0, 1, 5], Failing(engine))
        stored = load_candidates(tmp_path / "r.pkl")
        assert {row: len(c) for row, c in stored.items()} == {0: 2, 1: 0, 2: 2}    # problem 2 was not run again
        assert stored[1].predicted is None and stored[1].meta["prediction_success"] is False
        assert stored[1].expressions == [] and not stored[1].valid.any()
        assert rejudge_candidates(tmp_path / "r.pkl", engine=engine) == 2          # an empty record is judged again too
        assert len(load_candidates(tmp_path / "r.pkl")[1]) == 0
        run("r.pkl", [0, 1], _HandingAdapter(engine))                              # and a later run stores its own
        assert len(load_candidates(tmp_path / "r.pkl")[1]) == 2

        monkeypatch.setattr(cand, "judge_candidates", lambda *a, **k: 1 / 0)       # nor are they, when storing failed
        with pytest.warns(RuntimeWarning, match="not stored"):
            run("r.pkl", [0], _HandingAdapter(engine))
        assert {row: len(c) for row, c in load_candidates(tmp_path / "r.pkl").items()} == {0: 0, 1: 2, 2: 2}

    @staticmethod
    def _kept(snap, expressions=("2.0*v1", EXACT)):
        """The row kept the candidates as the adapter handed them over, and nothing of a store."""
        assert snap["prediction_success"] == [True]
        assert snap["candidate_expressions"] == [list(expressions)] and snap["candidate_prediction"] == [1]
        assert snap["candidate_notation"] == ["infix"]
        assert snap.get("n_candidates", [None]) == [None] and snap.get("candidates_judge_time", [None]) == [None]

    def test_a_store_that_fails_keeps_the_candidates_in_the_row_and_says_why(self, engine, tmp_path, monkeypatch):
        def full(self, *args, **kwargs):
            raise OSError("disk full")
        monkeypatch.setattr(CandidateLog, "append", full)
        with pytest.warns(RuntimeWarning, match="not stored.*keeps them"):
            snap = Benchmark(_ListSource([_toy(0)]), _HandingAdapter(engine)).run(
                output_path=str(tmp_path / "c.pkl"), progress=False, verbose=False, summary_interval=None)
        assert snap["candidates_error"] == ["OSError: disk full"]
        self._kept(snap)
        assert not load_candidates(tmp_path / "c.pkl")

    def test_a_judge_that_fails_keeps_the_candidates_in_the_row_and_says_why(self, engine, tmp_path, monkeypatch):
        def broken(*args, **kwargs):
            raise RuntimeError("the judge broke")
        monkeypatch.setattr(cand, "judge_candidates", broken)
        with pytest.warns(RuntimeWarning, match="not stored"):
            snap = Benchmark(_ListSource([_toy(0)]), _HandingAdapter(engine)).run(
                output_path=str(tmp_path / "c.pkl"), progress=False, verbose=False, summary_interval=None)
        assert snap["candidates_error"] == ["RuntimeError: the judge broke"]
        self._kept(snap)

    def test_a_problem_without_a_row_index_keeps_its_candidates_in_the_row(self, engine, tmp_path):
        class _NoRow(_HandingAdapter):
            def evaluate_sample(self, sample):
                record = super().evaluate_sample(sample).to_mapping()
                record.pop("eval_row_index", None)
                return EvaluationResult(record)
        with pytest.warns(RuntimeWarning, match="eval_row_index"):
            snap = Benchmark(_ListSource([_toy(0)]), _NoRow(engine)).run(
                output_path=str(tmp_path / "c.pkl"), progress=False, verbose=False, summary_interval=None)
        assert "eval_row_index" in snap["candidates_error"][0]
        self._kept(snap)

    def test_a_store_that_cannot_be_opened_fails_the_run_before_anything_is_fitted(self, engine, tmp_path):
        blocked = tmp_path / "choices_000001.candidates"
        blocked.write_text("a file where the store's directory goes")
        adapter = _WatchedAdapter(engine)
        bench = Benchmark(_ListSource([_toy(0)]), adapter, warmup=True)
        with pytest.raises(RuntimeError, match=r"runner.candidates: the candidate store .*choices_000001.candidates "
                                               r"cannot be opened .*runner.candidates: false"):
            bench.run(output_path=str(tmp_path / "choices_000001.pkl"), progress=False, verbose=False, summary_interval=None)
        assert adapter.calls == [] and not (tmp_path / "choices_000001.pkl").exists()

    def test_an_adapter_without_an_engine_fails_the_run_before_anything_is_fitted(self, tmp_path):
        adapter = _WatchedAdapter(None)
        bench = Benchmark(_ListSource([_toy(0)]), adapter, warmup=True)
        with pytest.raises(RuntimeError, match=r"runner.candidates: the adapter _WatchedAdapter has no SimpliPy engine"):
            bench.run(output_path=str(tmp_path / "choices_000001.pkl"), progress=False, verbose=False, summary_interval=None)
        assert adapter.calls == []

    def test_switched_off_the_run_needs_neither_a_store_nor_an_engine(self, tmp_path):
        (tmp_path / "choices_000001.candidates").write_text("a file where the store's directory goes")
        adapter = _WatchedAdapter(None)
        snap = Benchmark(_ListSource([_toy(0)]), adapter, candidates=False, warmup=True).run(
            output_path=str(tmp_path / "choices_000001.pkl"), progress=False, verbose=False, summary_interval=None)
        assert adapter.calls == ["prepare", "warm-up", "fit"] and snap["prediction_success"] == [True]
        assert "candidate_expressions" not in snap

    def test_what_the_method_reports_once_it_is_up_reaches_the_stores_manifest(self, engine, tmp_path):
        adapter = _WatchedAdapter(engine)
        adapter.ranking_config = lambda: {"mode": "mdl"}
        Benchmark(_ListSource([_toy(0)]), adapter).run(output_path=str(tmp_path / "choices_000001.pkl"), progress=False,
                                                       verbose=False, summary_interval=None)
        assert read_manifests(tmp_path / "choices_000001.pkl")["choices_000001"]["run_meta"]["ranking"] == {"mode": "mdl"}

    def test_a_record_without_a_row_index_raises(self, engine, tmp_path):
        recorder = CandidateRecorder(tmp_path / "s.candidates", engine=engine)
        record = {"candidate_expressions": ["v1"], "variables": ["v1", "v2"]}
        with pytest.raises(ValueError, match="eval_row_index"):
            recorder.record(_toy(), record)
        recorder.close()
        assert not load_candidates(tmp_path / "s.candidates")

    class _Short:
        """A file that takes half of a write and then fails, as a full disk does."""

        def __init__(self, fh):
            self.fh = fh

        def write(self, data):
            self.fh.write(bytes(data)[: len(data) // 2])
            raise OSError(28, "No space left on device")

        def fileno(self):
            return self.fh.fileno()

    def test_a_write_that_fails_is_undone_and_later_problems_stay_readable(self, engine, tmp_path):
        log = CandidateLog(tmp_path / "s.candidates", "run")
        first = log.append(1, expressions=["v1"], judgement=_judge(engine, ["v1"]), notation="infix", variables=["v1", "v2"])
        real, log._fh = log._fh, self._Short(log._fh)
        with pytest.raises(OSError, match="No space left"):
            log.append(2, expressions=["v2"], judgement=_judge(engine, ["v2"]), notation="infix", variables=["v1", "v2"])
        log._fh = real
        third = log.append(3, expressions=[EXACT], judgement=_judge(engine, [EXACT]), notation="infix",
                           variables=["v1", "v2"])
        log.close()
        assert log.path.stat().st_size == first + third              # nothing of the failed record is left
        stored = load_candidates(tmp_path / "s.candidates")
        assert sorted(stored) == [1, 3] and stored[3].expressions == [EXACT]

    def test_a_log_that_cannot_be_cut_back_takes_no_more_records(self, engine, tmp_path, monkeypatch):
        log = CandidateLog(tmp_path / "s.candidates", "run")
        real, log._fh = log._fh, self._Short(log._fh)

        def no_truncate(fd, length):
            raise OSError(5, "Input/output error")
        monkeypatch.setattr(cand.os, "ftruncate", no_truncate)
        with pytest.raises(OSError, match="No space left"):
            log.append(1, expressions=["v1"], judgement=_judge(engine, ["v1"]), notation="infix", variables=["v1", "v2"])
        log._fh = real
        with pytest.raises(OSError, match="could not be undone"):
            log.append(2, expressions=["v2"], judgement=_judge(engine, ["v2"]), notation="infix", variables=["v1", "v2"])
        log.close()

    def test_a_problem_read_from_frozen_draws_keeps_their_identity(self, engine, tmp_path):
        recorder = CandidateRecorder(tmp_path / "s.candidates", engine=engine)
        record = dict(_toy(4).metadata, candidate_expressions=["v1"], draws_sha256="ab" * 32, draws_repeat=3)
        assert recorder.record(_toy(4), record) == 1
        recorder.close()
        (c,) = load_candidates(tmp_path / "s.candidates").values()
        assert c.meta["draws_sha256"] == "ab" * 32 and c.meta["draws_repeat"] == 3
        assert record["draws_sha256"] == "ab" * 32 and record["draws_repeat"] == 3    # the row keeps them too

    def test_the_config_key_is_true_false_or_a_directory(self):
        from srbf.benchmark import check_candidates_setting
        assert check_candidates_setting(True) is True and check_candidates_setting("d") == "d"
        with pytest.raises(ValueError, match="runner.candidates"):
            check_candidates_setting(3)

    def test_an_example_worker_run_end_to_end(self, engine, tmp_path):
        adapter = SubprocessAdapter(worker="example", simplipy_engine=engine, options={"nested": True})
        out = tmp_path / "fastsrb" / "choices_000001.pkl"
        Benchmark(_ListSource([_toy(0), _toy(1), _toy(2)]), adapter).run(
            output_path=str(out), progress=False, verbose=False, summary_interval=None)
        problems = load_candidates(out)
        assert list(problems) == [0, 1, 2]
        for c in problems.values():
            assert len(c) == 3 and c.predicted == 2 and c.valid.all() and c.fvu_val[2] < 1e-12
            assert c.bits[0] < c.bits[1] < c.bits[2]

    def test_a_stored_run_is_judged_again_with_another_price(self, engine, tmp_path, monkeypatch):
        out = tmp_path / "choices_000002.pkl"
        Benchmark(_ListSource([_toy(0), _toy(1)]), _HandingAdapter(engine)).run(
            output_path=str(out), progress=False, verbose=False, summary_interval=None)
        before = load_candidates(out)
        monkeypatch.setattr(cand, "pricer", lambda e: (lambda prefix, refusals=None: 42.0))
        monkeypatch.setattr(cand, "_FINGERPRINT", "another-judge")
        assert rejudge_candidates(out, engine=engine, engine_name="acj-4-llm_0.16") == 2
        after = load_candidates(out)
        for row in (0, 1):
            assert (after[row].bits == 42.0).all() and after[row].expressions == before[row].expressions
            np.testing.assert_array_equal(after[row].fvu_val, before[row].fvu_val)
            assert after[row].predicted == before[row].predicted and after[row].header["judge"] == "another-judge"
            assert after[row].current and after[row].meta["benchmark_eq_id"] == before[row].meta["benchmark_eq_id"]
        assert read_manifests(out)["choices_000002"]["judge"]["fingerprint"] == "another-judge"
        assert len(list(cand._scan(candidate_store_path(out) / "choices_000002.log"))) == 2   # rewritten, not appended

    def test_judging_one_shard_again_leaves_the_other_shard_alone(self, engine, tmp_path, monkeypatch):
        for index, seed in ((0, 2), (1, 5)):
            Benchmark(_ListSource([_toy(seed)]), _HandingAdapter(engine), shard=(index, 2)).run(
                output_path=str(tmp_path / f"choices_000008.shard-{index}-of-2.pkl"), progress=False, verbose=False,
                summary_interval=None)
        monkeypatch.setattr(cand, "pricer", lambda e: (lambda prefix, refusals=None: 42.0))
        assert rejudge_candidates(tmp_path / "choices_000008.shard-1-of-2.pkl", engine=engine) == 1
        after = load_candidates(tmp_path / "choices_000008.pkl")
        assert (after[5].bits == 42.0).all() and not (after[2].bits == 42.0).any()


# ---- srbf rejudge ---------------------------------------------------------------------------------------------------
class TestRejudgeCommand:
    @staticmethod
    def _stored_run(engine, out, engine_name="acj-4-llm_0.16"):
        Benchmark(_ListSource([_toy(0), _toy(1)]), _HandingAdapter(engine), engine_name=engine_name).run(
            output_path=str(out), progress=False, verbose=False, summary_interval=None)

    def test_the_command_judges_a_stored_run_again_with_the_engine_its_store_names(self, engine, tmp_path, monkeypatch,
                                                                                   capsys):
        from simplipy import SimpliPyEngine
        from srbf.__main__ import main
        out = tmp_path / "choices_000002.pkl"
        self._stored_run(engine, out)
        loaded = []
        monkeypatch.setattr(SimpliPyEngine, "load", classmethod(lambda cls, name, install=False: loaded.append(name) or engine))
        monkeypatch.setattr(cand, "pricer", lambda e: (lambda prefix, refusals=None: 42.0))
        monkeypatch.setattr(cand, "_FINGERPRINT", "another-judge")
        main(["rejudge", str(out)])
        assert loaded == ["acj-4-llm_0.16"]
        assert f"{out}: judged the candidates of 2 problem(s) again with acj-4-llm_0.16" in capsys.readouterr().out
        after = load_candidates(out)
        assert all((c.bits == 42.0).all() and c.header["judge"] == "another-judge" for c in after.values())
        main(["rejudge", str(out), "--engine", "another-engine"])            # --engine chooses another
        assert loaded == ["acj-4-llm_0.16", "another-engine"]
        assert read_manifests(out)["choices_000002"]["judge"]["engine"] == "another-engine"

    def test_a_store_naming_no_engine_needs_one_and_a_file_without_candidates_fails(self, engine, tmp_path,
                                                                                    monkeypatch, capsys):
        from simplipy import SimpliPyEngine
        from srbf.__main__ import main
        monkeypatch.setattr(SimpliPyEngine, "load", classmethod(lambda cls, name, install=False: engine))
        out = tmp_path / "choices_000002.pkl"
        self._stored_run(engine, out, engine_name=None)
        with pytest.raises(SystemExit, match="names no engine; choose one with --engine"):
            main(["rejudge", str(out)])
        main(["rejudge", str(out), "--engine", "acj-4-llm_0.16"])
        bare = tmp_path / "bare" / "choices_000002.pkl"
        Benchmark(_ListSource([_toy(0)]), _HandingAdapter(engine), candidates=False).run(
            output_path=str(bare), progress=False, verbose=False, summary_interval=None)
        with pytest.raises(SystemExit) as exit_info:
            main(["rejudge", str(out), str(bare), "--engine", "acj-4-llm_0.16"])
        assert exit_info.value.code == 1 and f"{bare}: no stored candidates" in capsys.readouterr().out
        with pytest.raises(SystemExit, match="no result file"):
            main(["rejudge", str(tmp_path / "nothing.pkl")])


# ---- a worker that returns its answer and every fitted candidate (the Flash-ANSR worker's reply) -----------------
def test_a_worker_hands_over_every_fitted_candidate(engine, tmp_path):
    worker = tmp_path / "w.py"
    worker.write_text("def fit(x, y, *, x_val, variables, meta, options, state):\n"
                      "    fitted = ['((2.0 * v1) - (0.5 * v2)) + 1.0', '2.0 * v1']\n"
                      "    return {'expression': fitted[0], 'candidates': fitted}\n")
    adapter = SubprocessAdapter(worker=str(worker), simplipy_engine=engine)
    adapter.prepare()
    try:
        sample = _toy()
        record = dict(adapter.evaluate_sample(sample).to_mapping())
    finally:
        adapter.close()
    assert record["candidate_expressions"] == ["((2.0 * v1) - (0.5 * v2)) + 1.0", "2.0 * v1"]
    assert record["candidate_notation"] == "infix" and record["candidate_variables"] == ["v1", "v2"]
    assert record["candidate_prediction"] == 0
    j = judge_candidates(record["candidate_expressions"], engine=engine, variables=record["candidate_variables"],
                         x_fit=sample.x_support, y_fit=sample.y_support, x_val=sample.x_validation,
                         y_val=sample.y_validation, notation="infix")
    assert j.fvu_val[0] == 0.0 and j.fvu_val[1] > 0 and list(j.status) == [STATUS_JUDGED] * 2


def test_the_judge_fingerprint_names_the_candidate_judge_and_not_the_table():
    """Changing how candidates are judged does not re-judge the table, and the table's judge does not include them."""
    import srbf
    from srbf.table import judge_dependencies
    root = Path(srbf.__file__).resolve().parent
    table_sources = {p.name for p in judge_dependencies(root)[0]}
    candidate_sources = {p.name for p in judge_dependencies(root, entry="srbf.candidates")[0]}
    assert "candidates.py" not in table_sources and {"candidates.py", "pricing.py", "numeric.py"} <= candidate_sources
    # nor do the averages, the index and its times: a change of the statistics over the rows judges no row again
    assert not {"aggregate.py", "headline.py", "timing_order.py"} & (table_sources | candidate_sources)
    assert len(cand.candidate_judge_fingerprint()) == 16
    json.dumps(cand.judge_identity("acj-4-llm_0.16"))


def test_each_judge_names_the_modules_and_libraries_it_uses_and_no_others():
    """One import, inside a function too, can make most of srbf part of a judge: from then on every release judges all results
    again, and stores of two computers with another pandas have different judges. Whoever adds a module here wants that."""
    import srbf
    from srbf.table import judge_dependencies
    root = Path(srbf.__file__).resolve().parent
    of_the_table = {"frozen_draws.py", "judge_environment.py", "metrics/numeric.py", "metrics/symbolic.py",
                    "metrics/token_prediction.py", "metrics/zss.py", "paths.py", "pricing.py", "result_processing.py", "spelling.py",
                    "table.py", "variable_renaming.py"}
    of_the_candidates = of_the_table | {"candidates.py", "error_text.py", "own_prediction.py", "time_limit.py"}
    for entry, modules in (("srbf.table", of_the_table), ("srbf.candidates", of_the_candidates)):
        sources, libraries = judge_dependencies(root, entry=entry)
        assert {path.relative_to(root).as_posix() for path in sources} == modules
        assert libraries == ["editdistance", "numpy", "simplipy", "symbolic_data", "sympy", "torch", "yaml", "zss"]


def test_the_two_judges_are_named_where_they_are_recorded(tmp_path):
    """A store names its judge the candidate judge, and srbf table reports the table judge's fingerprint by that name:
    two fingerprints that differ by design are never read as one judge's two versions (the 2026-12-01 smoke test found
    a5bb5603199fa478 in the stores and 2650a7bd9f13ba64 in the table)."""
    from srbf.table import build_table, judge_fingerprint

    identity = cand.judge_identity("acj-4-llm_0.16")
    assert identity["judge"] == "candidates" and identity["fingerprint"] == cand.candidate_judge_fingerprint()
    said: list[str] = []
    report = build_table([], str(tmp_path / "rows.csv"), engine="acj-4-llm_0.16", workers=1, log=said.append)
    assert report.table_judge == judge_fingerprint("acj-4-llm_0.16") != identity["fingerprint"]
    assert any(line.startswith(f"table judge {report.table_judge}") for line in said)


def test_the_only_candidate_keeps_the_answers_prediction_error(engine, tmp_path):
    sample = _toy()
    record = dict(prediction_success=True, predicted_expression_prefix=["x1"], eval_row_index=0,
                  scored_values="own", prediction_error="no prediction", y_pred=np.full(len(sample.x_support), np.nan),
                  y_pred_val=np.full(len(sample.x_validation), np.nan))
    recorder = CandidateRecorder(tmp_path, engine=engine)
    try:
        assert recorder.record(sample, record) == 1
    finally:
        recorder.close()
    [answer] = iter_candidates(tmp_path)
    assert answer.status.tolist() == [cand.STATUS_NO_PREDICTION]
    assert "no prediction" in answer.reasons[0]


def test_an_old_record_has_only_formula_scores_and_new_counts_keep_their_sample(tmp_path):
    path = tmp_path / "run.log"
    columns = dict(bits=np.array([4.]), fvu_fit=np.array([0.3]), fvu_val=np.array([0.4]),
                   status=np.array([STATUS_JUDGED], dtype=np.uint8))
    old = cand._encode(columns, dict(row=0, n=1, format=1))
    new = cand._encode(dict(columns, own=np.array([True]), replaced_fit=np.array([2]), replaced_val=np.array([1])),
                       dict(row=1, n=1, format=2))
    path.write_bytes(old + new)
    first, second = iter_candidates(tmp_path)
    assert not first.own[0] and first.formula_fvu_fit[0] == 0.3 and first.replaced_fit[0] == 0
    assert second.own[0] and second.replaced_fit[0] == 2 and second.replaced_val[0] == 1


def test_a_record_beginning_across_a_read_boundary_is_not_lost(tmp_path):
    path = tmp_path / "run.log"
    # The scan after the damaged byte reads a MiB at a time. The magic starts in its last byte.
    path.write_bytes(bytes(1 << 20) + cand._encode({}, dict(row=1, n=0)))
    with pytest.raises(cand.DamagedLog):
        list(cand._scan(path))


def test_a_busy_store_when_dropping_an_earlier_record_warns_and_keeps_the_answer():
    from types import SimpleNamespace

    def busy(record):
        raise cand.StoreInUse("locked")

    row = {"prediction_success": True}
    with pytest.warns(RuntimeWarning, match="still in the store.*locked"):
        Benchmark._record_candidates(SimpleNamespace(record=lambda *a: 0, drop=busy), _toy(), row)
    assert row == {"prediction_success": True}
