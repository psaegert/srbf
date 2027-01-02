"""The DSO worker (srbf/worker/models/dso_worker.py) without DSO: a stand-in for the parts of DSO v3.0.0 it uses.

The stand-in mirrors the real attributes: ``DeepSymbolicOptimizer(config)`` with ``setup()``, ``train_one_step()``
(the iteration, ``checkpoint.update()`` and, once done, ``finish()``), ``trainer`` (``run_one_step()``, ``done``,
``nevals``, ``iteration``, ``p_r_best``), ``gp_controller.algorithm.logbook`` (records with
``nevals`` and ``uncached_size``) and ``sess``; ``Program.cache`` and ``Program.clear_cache()``; programs with
``traversal``, ``r``, ``complexity``, ``invalid``, ``evaluate`` and ``execute(X)``; tokens with ``name``, ``arity``,
``input_var`` and, for constants, ``value`` (``poly``: ``exponents`` and ``coef``); ``gp.utils.Individual`` and
``task.regression.polyfit.inverse_function_map``.
"""
import copy
import itertools
import os
import signal
import subprocess
import sys
import time
import types

import numpy as np
import pytest
from own_prediction_checks import check_the_own_prediction_is_scored, judged, row

from srbf.metrics.numeric import fvu
from srbf.worker.models import dso_worker as w

REAL_RUN_IN_CHILD = w.run_in_child   # the stand-in tests run fits in-process; the fork tests use the real one


class Token:
    def __init__(self, name, arity=0, input_var=None, value=None):
        self.name, self.arity, self.input_var = name, arity, input_var
        self.value = None if value is None else np.atleast_1d(value)


class Poly(Token):
    def __init__(self, exponents, coef):
        super().__init__("poly")
        self.exponents, self.coef = exponents, np.asarray(coef, dtype=np.float64)


def var(i):
    return Token("x%d" % (i + 1), input_var=i)


def op(name):
    return Token(name, arity=2 if name in ("add", "sub", "mul", "div") else 1)


# DSO's own functions (dso/functions.py), for an evaluation independent of the worker's printer
FUNCTIONS = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide, "neg": np.negative,
             "abs": np.abs, "inv": np.reciprocal, "sin": np.sin, "cos": np.cos, "tan": np.tan, "tanh": np.tanh,
             "exp": np.exp, "log": np.log, "sqrt": np.sqrt, "n2": np.square, "n3": lambda a: np.power(a, 3),
             "n4": lambda a: np.power(a, 4)}


def execute(traversal, X):
    stack = []
    for t in reversed(traversal):
        if t.input_var is not None:
            stack.append(X[:, t.input_var])
        elif t.name == "poly":
            monomials = np.stack([np.prod(X ** np.asarray(e), axis=1) for e in t.exponents], axis=1)
            stack.append(monomials @ t.coef)
        elif t.arity == 0:
            stack.append(np.full(X.shape[0], float(t.value[0])))
        else:
            args = [stack.pop() for _ in range(t.arity)]
            stack.append(FUNCTIONS[t.name](*args))
    return stack[0]


class Program:
    cache: dict = {}

    def __init__(self, traversal, r, complexity, invalid=False, success=False):
        self.traversal, self.r, self.complexity, self.invalid = traversal, r, complexity, invalid
        self.evaluate = {"nmse_test": 1e-3, "success": success}

    def execute(self, X):
        return execute(self.traversal, X)

    @classmethod
    def clear_cache(cls):
        cls.cache = {}


class Session:
    closed = False

    def close(self):
        self.closed = True


class Optimizer:
    """DeepSymbolicOptimizer: a run of iterations, each adding its expressions to Program.cache."""
    instances: list = []
    programs: list = []          # what the iterations find, in order
    success_at = None            # the iteration whose program fits exactly (early stop)

    def __init__(self, config):
        self.config = config
        Optimizer.instances.append(self)

    def setup(self):
        Program.clear_cache()
        self.sess = Session()
        gp = self.config["gp_meld"].get("run_gp_meld")
        self.gp_controller = types.SimpleNamespace(algorithm=types.SimpleNamespace(logbook=[])) if gp else None
        self.trainer = types.SimpleNamespace(done=False, nevals=0, iteration=0, p_r_best=None, r_best=-np.inf,
                                             run_one_step=self.iterate)
        self.checkpoint = types.SimpleNamespace(update=lambda: None)
        self.batch = self.config["training"]["batch_size"]

    def train_one_step(self):
        assert not self.trainer.done, "Training has already completed!"
        self.trainer.run_one_step()
        self.checkpoint.update()
        if self.trainer.done:
            return self.finish()

    def finish(self):
        return {"expression": "the answer as SymPy reads it"}

    def iterate(self):
        trainer = self.trainer
        p = Optimizer.programs[trainer.iteration % len(Optimizer.programs)]
        p.evaluate["success"] = trainer.iteration == Optimizer.success_at
        Program.cache[id(p)] = p
        trainer.nevals += self.batch
        if self.gp_controller is not None:
            for _ in range(25):
                self.gp_controller.algorithm.logbook.append({"nevals": 500, "uncached_size": 180})
            trainer.nevals += 25 * 500
        if p.r > trainer.r_best:
            trainer.r_best, trainer.p_r_best = p.r, p
        if p.evaluate["success"] or trainer.nevals >= self.config["training"]["n_samples"]:
            trainer.done = True
        trainer.iteration += 1


def _individual_class():
    class Individual:
        """dso.gp.utils.Individual in v3.0.0: a DEAP tree whose tokenized_repr is the array it was created from,
        and whose deepcopy rebuilds the tree from that array and deep-copies every attribute, the shared ``pset``
        included."""

        def __init__(self, names, created_from, pset):
            self.nodes = [types.SimpleNamespace(name=n) for n in names]
            self.work_repr = np.asarray(created_from, dtype=np.int32)
            self.pset = pset

        def __iter__(self):
            return iter(self.nodes)

        @property
        def tokenized_repr(self):
            return self.work_repr.copy()

        def __deepcopy__(self, memo):
            new = type(self)(list(self.tokenized_repr), self.work_repr, self.pset)
            for key, value in self.__dict__.items():
                if key != "nodes":
                    setattr(new, key, copy.deepcopy(value, memo))
            return new

    return Individual


def _modules():
    return {"dso": types.SimpleNamespace(__file__="/nonexistent/dso/dso/__init__.py"),
            "DeepSymbolicOptimizer": Optimizer, "Program": Program,
            "gp_utils": types.SimpleNamespace(Individual=_individual_class()),
            "polyfit": types.SimpleNamespace(inverse_function_map={"exp": np.log, "n2": np.sqrt}, PolyOptimizerData=PolyData,
                                             DSOLeastSquaresData=least_squares_data)}


class PolyData:
    """polyfit.PolyOptimizerData: the monomials of ``X`` up to ``degree``, a column each."""
    def __init__(self, X, degree):
        exponents = [e for e in itertools.product(range(degree + 1), repeat=X.shape[1]) if sum(e) <= degree]
        self.all_monomials_data = np.stack([np.prod(X ** np.asarray(e), axis=1) for e in exponents], axis=1)


def least_squares_data(X, compute_inv=False):
    """polyfit.DSOLeastSquaresData's check, with the rank in place of the condition number."""
    if compute_inv and np.linalg.matrix_rank(X) < X.shape[1]:
        raise AssertionError("X^t * X should always be invertible.")


@pytest.fixture
def fake_dso(monkeypatch):
    Optimizer.instances, Optimizer.programs, Optimizer.success_at = [], [P1, P2], None
    Program.clear_cache()
    modules = _modules()
    monkeypatch.setattr(w, "_require_dso", lambda: modules)
    monkeypatch.setattr(w, "run_in_child", lambda func, *args, timeout=None, last_step=False, **kwargs: func(*args, **kwargs))
    monkeypatch.setattr(w, "_cache_numba", lambda cache_dir=None: None)
    return modules


@pytest.fixture
def forked(monkeypatch):
    """The process ids that ``os.fork`` has returned here. A test asks about its fit's process by number: this process can
    have other children, from other tests."""
    pids, fork = [], os.fork

    def recorded():
        pid = fork()
        if pid:
            pids.append(pid)
        return pid

    monkeypatch.setattr(os, "fork", recorded)
    return pids


def check_it_is_gone(pid):
    """The child ``pid`` has ended and its exit status has been read."""
    with pytest.raises(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)


def _data(n=64, d=2):
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 2, size=(n, d))
    return X, X[:, 0] * X[:, 1]


# a program per iteration, improving: const * x1, then sin(x2) + poly(x1, x2)
P1 = Program([op("mul"), Token("const", value=0.12345678900000578), var(0)], r=0.5, complexity=3)
P2 = Program([op("add"), op("sin"), var(1), Poly([(0, 0), (1, 1), (2, 0)], [-1.5, 0.30000000000000004, 2.0])],
             r=0.9, complexity=8)


def test_the_arms_run_the_published_configurations(fake_dso):
    X, y = _data()
    dsr = w.build_config("dsr", X, y, n_samples=1000)
    assert dsr["training"]["batch_size"] == 1000 and dsr["training"]["epsilon"] == 0.05
    assert dsr["policy_optimizer"] == {"policy_optimizer_type": "pg", "learning_rate": 0.0005, "optimizer": "adam",
                                       "entropy_weight": 0.03, "entropy_gamma": 0.7}
    assert dsr["gp_meld"] == {"run_gp_meld": False}
    assert dsr["task"]["function_set"] == w.OPERATORS + ["const"]
    udsr = w.build_config("udsr", X, y, n_samples=13000)
    po = udsr["policy_optimizer"]
    assert po["policy_optimizer_type"] == "pqt" and po["learning_rate"] == 0.0025 and po["pqt_k"] == 10
    assert po["entropy_weight"] == 0.03 and po["entropy_gamma"] == 0.7
    assert udsr["training"]["batch_size"] == 500 and udsr["training"]["epsilon"] == 0.02
    gp = udsr["gp_meld"]
    assert gp["run_gp_meld"] and gp["population_size"] == 500 and gp["generations"] == 25 and not gp["parallel_eval"]
    poly = udsr["task"]["poly_optimizer_params"]
    assert poly["degree"] == 3 and poly["regressor_params"]["n_max_terms"] == 10
    assert udsr["task"]["function_set"] == w.OPERATORS + ["1.0", "const", "poly"]
    for config in (dsr, udsr):
        assert config["task"]["protected"] is False and config["task"]["threshold"] == 1e-12
        assert config["training"]["n_cores_batch"] == 1 and config["experiment"] == {"logdir": None}   # no seed: DSO's own
        assert config["prior"]["length"] == {"min_": 4, "max_": 64, "on": True}
        assert config["prior"]["soft_length"]["on"] and not config["prior"]["domain_range"]["on"]
        assert isinstance(config["task"]["dataset"], tuple)   # a tuple: DSO's seed shift is fixed
    assert "controller" not in udsr                           # a key DSO v3.0.0 ignores
    with pytest.raises(ValueError, match="arm"):
        w.build_config("gp", X, y, n_samples=1)


def test_the_operators_are_the_benchmark_ones_dso_has():
    assert set(w.OPERATORS) == {"add", "sub", "mul", "div", "neg", "abs", "inv", "sin", "cos", "tan", "tanh", "exp",
                                "log", "sqrt", "n2", "n3", "n4"}
    X = np.random.default_rng(1).uniform(0.5, 1.5, size=(16, 1))
    for name in w.OPERATORS:           # each prints in the benchmark's notation and means what DSO computes
        arity = 2 if name in ("add", "sub", "mul", "div") else 1
        traversal = [op(name)] + [var(0)] * arity
        expression = w.infix(traversal, ["v1"])
        assert w.string_deviation(expression, ["v1"], X, execute(traversal, X)) < 1e-15, name


def test_the_printer_writes_every_constant_at_full_precision_in_the_variable_names():
    names = ["a%d" % i for i in range(11)]
    poly = Poly([(0,) * 11, (1,) + (0,) * 9 + (2,)], [-0.12345678900000578, 3.0000000000000004])
    traversal = [op("div"), op("neg"), Token("const", value=-2.5e-07), op("add"), Token("1.0", value=np.float32(1.0)),
                 op("sub"), poly, op("n3"), var(10)]
    expression = w.infix(traversal, names)
    assert expression == ("(neg((-2.5e-07)) / (1.0 + (((-0.12345678900000578) + 3.0000000000000004 * a0 * a10**2) "
                          "- (a10)**3)))")
    X = np.random.default_rng(2).uniform(1, 2, size=(32, 11))
    assert w.string_deviation(expression, names, X, execute(traversal, X)) < 1e-15
    assert w.token_sequence(traversal, names).startswith("div,neg,(-2.5e-07),add,1.0,sub,((-0.12345678900000578)")
    assert w.infix([Poly([(0,)], [])], ["v1"]) == "0.0"            # a LINEAR fitted to all zeros
    with pytest.raises(ValueError, match="no spelling"):
        w.infix([op("max"), var(0)], ["v1"])


def test_a_fit_runs_to_the_budget_and_returns_the_best_expression_with_its_record(fake_dso):
    Optimizer.programs = [P1, P2]
    X, y = _data()
    state = w.load({"arm": "udsr", "n_samples": 26000})
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)
    assert out["expression"] == "(sin(v2) + ((-1.5) + 0.30000000000000004 * v1 * v2 + 2.0 * v1**2))"
    assert "y_pred" not in out and out["fit_time"] >= 0      # srbf evaluates the string
    extra = out["extra"]
    assert extra["nevals"] == 26000 and extra["iterations"] == 2 and extra["n_samples"] == 26000
    assert extra["reward"] == 0.9 and extra["arm"] == "udsr" and "seed" not in extra
    assert not extra["early_stop"] and not extra["guard_hit"] and extra["string_deviation"] < 1e-15
    assert extra["gp_offspring"] == 2 * 25 * 500 and extra["gp_new_expressions"] == 2 * 25 * 180
    assert extra["linear_underdetermined"] is False and extra["unique_expressions"] == 2
    assert extra["model_complexity"] == 8.0 and extra["model_length"] == 4 and "complexity" not in extra
    assert [e["complexity"] for e in extra["front"]] == [3.0, 8.0]
    assert extra["front"][0]["expression"] == "(0.12345678900000578 * v1)"
    # DSO's hall of fame, then the front members it lacks, go to srbf as the candidates (computed inside fit_time),
    # best first: the answer leads them. Here both programs are in both sets.
    assert [e["reward"] for e in extra["hall_of_fame"]] == [0.9, 0.5]
    assert out["candidates"] == [e["expression"] for e in extra["hall_of_fame"]] == [out["expression"], extra["front"][0]["expression"]]
    assert extra["candidate_sets"] == ["both", "both"]
    assert "hall_of_fame_error" not in extra and "front_error" not in extra
    assert Program.cache == {} and Optimizer.instances[-1].sess.closed   # nothing left behind for the next fit


def _row(state, X, y, new):
    return row(lambda x, y, **rest: w.fit(x, y, **{**rest, "state": state}), X, y, new, y[:len(new)], ["v1", "v2"])


@pytest.mark.parametrize("in_a_child", [False, True])
def test_the_answer_and_every_candidate_are_scored_by_what_their_own_program_gives(fake_dso, monkeypatch, forked, in_a_child):
    """The values come after the answer, from the fit's own process, which then ends."""
    if in_a_child:
        monkeypatch.setattr(w, "run_in_child", REAL_RUN_IN_CHILD)
    X, y = _data()
    new = X[:5] + 1
    found = _row(w.load({"arm": "udsr", "n_samples": 26000, "warmup": False}), X, y, new)
    assert np.array_equal(found["y_pred"].ravel(), execute(P2.traversal, X))
    assert np.array_equal(found["y_pred_val"].ravel(), execute(P2.traversal, new)) and found["scored_values"] == "own"
    by = judged(found, X, y, new, y[:5], ["v1", "v2"])
    assert by.fvu_val.tolist() == [fvu(y[:5], execute(program.traversal, new)) for program in (P2, P1)]
    assert by.fvu_val[0] != by.fvu_val[1] and len(forked) == in_a_child
    if in_a_child:
        check_it_is_gone(forked[0])


def test_of_two_programs_with_one_text_the_one_with_the_higher_reward_gives_the_values(fake_dso):
    """Both are on the front, where the simpler one comes first. The hall of fame decides, as it does for the candidates."""
    class Shifted(Program):
        def execute(self, X):
            return super().execute(X) + 1

    better, simpler = Program([var(0)], r=0.4, complexity=2), Shifted([var(0)], r=0.3, complexity=1)
    X, y = _data()
    for Optimizer.programs in ([better, simpler, P2], [simpler, P2, better]):
        found = _row(w.load({"arm": "udsr", "n_samples": 39000, "warmup": False}), X, y, X[:5])
        front = [(member["expression"], member["reward"]) for member in found["front"]]
        assert front[:2] == [("v1", 0.3), ("v1", 0.4)] and found["candidate_expressions"].count("v1") == 1
        values = found["candidate_predictions"][found["candidate_expressions"].index("v1")]
        assert np.array_equal(np.ravel(values.fit), X[:, 0]) and np.array_equal(np.ravel(values.val), X[:5, 0])


@pytest.mark.parametrize("arm", ["dsr", "udsr"])
def test_the_score_is_that_of_execute(fake_dso, monkeypatch, arm):
    X, y = _data()
    monkeypatch.setattr(w, "run_in_child", REAL_RUN_IN_CHILD)
    state = w.load({"arm": arm, "n_samples": 26000, "warmup": False})

    def set_predict(call):
        monkeypatch.setattr(Program, "execute", lambda self, X: call(X))

    check_the_own_prediction_is_scored(lambda x, y, **rest: w.fit(x, y, **{**rest, "state": state}), set_predict, X, y)


def test_a_program_without_inputs_has_its_value_at_every_point(fake_dso, monkeypatch):
    """DSO computes ``tanh(1.0)`` in single precision and returns it once, whatever the number of points."""
    value = np.tanh(np.array([1.0], dtype=np.float32))
    monkeypatch.setattr(Program, "execute", lambda self, X: value)
    Optimizer.programs = [Program([op("tanh"), Token("1.0", value=1.0)], r=0.5, complexity=2)]
    X, y = _data()
    found = _row(w.load({"arm": "udsr", "n_samples": 13000}), X, y, X[:5])
    assert found["y_pred"].ravel().tolist() == [float(value[0])] * 64
    assert found["y_pred_val"].ravel().tolist() == [float(value[0])] * 5 and float(value[0]) != np.tanh(1.0)


@pytest.mark.parametrize("shape", ["a column", "a table"])
def test_the_values_of_a_program_with_a_polynomial_without_terms_are_one_per_point(fake_dso, monkeypatch, shape):
    """library.py: such a polynomial is ``np.zeros((n, 1))``, and a program's values with it ``(n, 1)`` or ``(n, n)``."""
    monkeypatch.setattr(Program, "execute", lambda self, X: execute(self.traversal, X).reshape(-1, 1) if shape == "a column"
                        else np.zeros((len(X), 1)) + execute(self.traversal, X))
    X, y = _data()
    found = _row(w.load({"arm": "udsr", "n_samples": 26000}), X, y, X[:5])
    assert found["prediction_success"] is True and np.array_equal(found["y_pred"].ravel(), execute(P2.traversal, X))
    assert np.array_equal(found["y_pred_val"].ravel(), execute(P2.traversal, X[:5]))


def test_an_execute_that_ends_the_fits_process_costs_its_candidate_and_loses_those_behind_it(fake_dso, monkeypatch, forked):
    """The programs live in the fit's process. The answer comes first and has its values; the candidates behind the one that
    ended the process can't be asked any more, which says nothing about them."""
    third = Program([var(0)], r=0.4, complexity=1)
    Optimizer.programs = [third, P1, P2]

    def call(self, X):
        if self is P1:
            os.kill(os.getpid(), signal.SIGKILL)
        return execute(self.traversal, X)

    monkeypatch.setattr(w, "run_in_child", REAL_RUN_IN_CHILD)
    X = _data()[0]
    y = X[:, 0]
    monkeypatch.setattr(w, "string_deviation", lambda *args: 0.0)
    monkeypatch.setattr(Program, "execute", call)
    found = _row(w.load({"arm": "udsr", "n_samples": 39000, "warmup": False}), X, y, X[:5])
    values = dict(zip(found["candidate_expressions"], found["candidate_predictions"]))
    assert found["prediction_success"] is True and len(values) == 3
    of_p1, of_third = (values[w.infix(program.traversal, ["v1", "v2"])] for program in (P1, third))
    assert "the fit process died in execute (killed by signal 9). The process was killed by signal 9, " in of_p1.error
    assert of_p1.lost is False and of_p1.death["exit_code"] == -9
    assert of_third.lost is True and "ended in an earlier call" in of_third.error
    check_it_is_gone(forked[0])


def test_the_fits_process_ends_with_the_answer_when_nobody_asks_for_a_prediction(fake_dso, monkeypatch, forked):
    monkeypatch.setattr(w, "run_in_child", REAL_RUN_IN_CHILD)
    X, y = _data()
    out = w.fit(X, y, x_val=X[:5], variables=["v1", "v2"], meta={}, options={},
                state=w.load({"arm": "dsr", "n_samples": 2000, "warmup": False}))
    [pid] = forked
    assert "error" not in out and os.waitpid(pid, os.WNOHANG) == (0, 0)         # it waits for a call
    del out
    check_it_is_gone(pid)


def test_an_exact_fit_stops_early_and_the_guard_returns_the_best_so_far(fake_dso):
    Optimizer.programs = [P1, P2]
    X, y = _data()
    Optimizer.success_at = 0
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={},
                state=w.load({"arm": "dsr", "n_samples": 10**6}))
    assert out["extra"]["early_stop"] and out["extra"]["iterations"] == 1 and "gp_offspring" not in out["extra"]
    assert "linear_underdetermined" not in out["extra"]
    Optimizer.success_at = None
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={},
                state=w.load({"arm": "dsr", "n_samples": 10**6, "max_seconds": 0}))
    assert out["extra"]["guard_hit"] and out["extra"]["iterations"] == 1       # one iteration always runs
    assert out["expression"] == "(0.12345678900000578 * v1)"


def test_a_run_ends_with_dsos_last_step_and_without_its_checkpoints(fake_dso, monkeypatch):
    """``finish`` builds what DSO's ``train`` returns. A checkpoint is for DSO's log directory, which a worker has none of,
    and raises without it, 23 hours into a fit."""
    steps = []
    setup = Optimizer.setup

    def setup_that_watches_the_checkpoints(self):
        setup(self)
        self.checkpoint = types.SimpleNamespace(update=lambda: steps.append("checkpoint"))

    monkeypatch.setattr(Optimizer, "setup", setup_that_watches_the_checkpoints)
    monkeypatch.setattr(Optimizer, "finish", lambda self: (steps.append("last step"), time.sleep(0.3)))
    X, y = _data()
    state = w.load({"arm": "dsr", "n_samples": 2000})
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)
    assert out["extra"]["iterations"] == 2 and out["extra"]["nevals"] == 2000 and out["expression"]
    assert steps == ["last step"]
    assert 0.3 <= out["extra"]["last_step_s"] <= out["fit_time"]          # it is part of the fit's time
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=dict(state, max_seconds=0))
    assert out["extra"]["guard_hit"] and "last_step_s" not in out["extra"] and steps == ["last step"]   # cut off before it
    model = Optimizer(Optimizer.instances[-1].config)   # what DSO's own step does, so that the check above can fail
    model.setup()
    while not model.trainer.done:
        model.train_one_step()
    assert steps == ["last step", "checkpoint", "checkpoint", "last step"]


def _compute_for_ever(self):
    while True:
        pass


def _end_the_process(self):
    os.kill(os.getpid(), signal.SIGKILL)


def _raise(self):
    raise ValueError("SymPy cannot read this")


def test_a_last_step_that_takes_too_long_fails_the_fit(fake_dso, monkeypatch, forked):
    X, y = _data()
    state = w.load({"arm": "dsr", "n_samples": 2000, "warmup": False})
    monkeypatch.setattr(w, "run_in_child", REAL_RUN_IN_CHILD)
    monkeypatch.setattr(w, "LAST_STEP_S", 0.5)
    monkeypatch.setattr(Optimizer, "finish", _compute_for_ever)
    started = time.perf_counter()
    with pytest.raises(RuntimeError, match=r"^DSO's last step did not finish within 0.5 s and was ended$"):
        w.fit(X, y, x_val=X[:5], variables=["v1", "v2"], meta={}, options={}, state=state)
    assert time.perf_counter() - started < 20
    [pid] = forked
    check_it_is_gone(pid)


def test_a_last_step_that_raises_or_ends_the_process_fails_the_fit(fake_dso, monkeypatch):
    monkeypatch.setattr(w, "run_in_child", REAL_RUN_IN_CHILD)
    X, y = _data()
    state = w.load({"arm": "dsr", "n_samples": 2000, "warmup": False})
    ask = dict(x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)
    monkeypatch.setattr(Optimizer, "finish", _raise)
    with pytest.raises(RuntimeError, match="SymPy cannot read this"):
        w.fit(X, y, **ask)
    monkeypatch.setattr(Optimizer, "finish", _end_the_process)
    out = w.fit(X, y, **ask)
    assert out == {"error": "the fit process died in DSO's last step (killed by signal 9)", "exit_code": -9}


def test_the_limit_of_the_last_step_starts_after_the_search_and_ends_with_it(fake_dso, monkeypatch):
    """A search longer than the step's limit is not cut, and neither is the call after the answer."""
    monkeypatch.setattr(w, "run_in_child", REAL_RUN_IN_CHILD)
    monkeypatch.setattr(w, "LAST_STEP_S", 0.6)
    iterate = Optimizer.iterate
    monkeypatch.setattr(Optimizer, "iterate", lambda self: (time.sleep(0.4), iterate(self)))
    monkeypatch.setattr(Program, "execute", lambda self, X: (len(X) == 5 and time.sleep(1.0), execute(self.traversal, X))[1])
    X, y = _data()
    out = w.fit(X, y, x_val=X[:5], variables=["v1", "v2"], meta={}, options={},
                state=w.load({"arm": "dsr", "n_samples": 2000, "warmup": False}))
    assert out["fit_time"] >= 0.8 and out["extra"]["last_step_s"] < 0.6 and len(out["predict"](None, X[:5])) == 5


def test_linear_is_flagged_when_its_basis_outgrows_the_data(fake_dso):
    Optimizer.programs = [P1]
    X, y = _data(n=16, d=2)                       # C(2 + 3, 3) = 10 monomials <= 16 rows
    state = w.load({"arm": "udsr", "n_samples": 1})
    assert not w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)["extra"]["linear_underdetermined"]
    X, y = _data(n=16, d=3)                       # C(3 + 3, 3) = 20 > 16
    extra = w.fit(X, y, x_val=[], variables=["v1", "v2", "v3"], meta={}, options={}, state=state)["extra"]
    assert extra["linear_underdetermined"] and extra["linear_refused"] == "fewer points than monomials"


def test_a_row_says_why_dso_refuses_the_inputs_of_its_polynomial(fake_dso):
    Optimizer.programs = [P1]
    X, y = _data(n=64, d=2)
    two_values, equal = X.copy(), X.copy()
    two_values[:, 1] = np.arange(64) % 2
    equal[:, 1] = X[:, 0]
    reason = "AssertionError: X^t * X should always be invertible."
    for arm, inputs, wanted in (("udsr", X, None), ("udsr", two_values, reason), ("udsr", equal, reason)):
        extra = w.fit(inputs, y, x_val=[], variables=["v1", "v2"], meta={}, options={},
                      state=w.load({"arm": arm, "n_samples": 1}))["extra"]
        assert extra["linear_refused"] == wanted and not extra["linear_underdetermined"]
    dsr = w.fit(two_values, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=w.load({"arm": "dsr", "n_samples": 1}))
    assert "linear_refused" not in dsr["extra"]        # DSR has no polynomial


def test_the_patches_restore_gp_meld_and_complete_linears_inverse_table(fake_dso):
    pset = {"primitives": list(range(50))}
    individual = fake_dso["gp_utils"].Individual(names=[3, 0, 1], created_from=[3, 0, 0, 7], pset=pset)  # varied
    assert list(individual.tokenized_repr) == [3, 0, 0, 7]
    assert list(copy.deepcopy(individual)) and copy.deepcopy(individual).pset is not pset
    state = w.load({"arm": "udsr", "warmup": False})
    assert state["patches"] == list(w.PATCHES) and not Optimizer.instances
    assert list(individual.tokenized_repr) == [3, 0, 1] and individual.tokenized_repr.dtype == np.int32
    clone = copy.deepcopy(individual)
    assert clone.pset is pset and [n.name for n in clone] == [3, 0, 1] and clone is not individual
    w.load({"arm": "udsr", "warmup": False})                          # a second load does not wrap twice
    assert copy.deepcopy(individual).pset is pset
    inverses = fake_dso["polyfit"].inverse_function_map
    assert inverses["neg"](np.array([2.0])) == -2.0 and inverses["n4"](np.array([16.0])) == 2.0
    assert inverses["n2"] is np.sqrt                                    # DSO's own entries stay
    info = w.info(state)
    assert info["worker"] == "dso" and info["arm"] == "udsr" and info["patches"] == list(w.PATCHES)
    assert "dso_commit" not in info                                     # not an editable checkout


def test_srbf_passes_no_seed(fake_dso):
    """srbf seeds no method: DSO's config carries no seed, so its own default (``experiment.seed`` 0) applies."""
    Optimizer.programs = [P1]
    X, y = _data()
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=w.load({"arm": "dsr"}))
    assert "seed" not in Optimizer.instances[-1].config["experiment"] and "seed" not in out["extra"]


def test_a_side_experiment_replaces_settings_and_the_default_leaves_them(fake_dso):
    Optimizer.programs = [P1]
    X, y = _data()
    nggp = {"task": {"function_set": ["add", "sub", "mul", "div", "sin", "cos", "exp", "log"]},
            "prior": {"length": {"max_": 30}, "soft_length": {"on": False}},
            "policy_optimizer": {"entropy_weight": 0.005, "entropy_gamma": 1.0}}
    w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=w.load({"arm": "udsr", "config": nggp}))
    config = Optimizer.instances[-1].config
    assert config["task"]["function_set"] == nggp["task"]["function_set"]
    assert config["prior"]["length"] == {"min_": 4, "max_": 30, "on": True} and not config["prior"]["soft_length"]["on"]
    assert config["policy_optimizer"]["entropy_weight"] == 0.005 and config["policy_optimizer"]["pqt_k"] == 10
    w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=w.load({"arm": "udsr"}))
    assert Optimizer.instances[-1].config["policy_optimizer"]["entropy_weight"] == 0.03
    assert w.ARM_CONFIGS["udsr"]["prior"]["length"]["max_"] == 64                 # the defaults are not mutated


def test_the_arm_is_required(fake_dso):
    with pytest.raises(ValueError, match="arm"):
        w.load({})


def test_setup_warms_up_with_a_small_run_of_the_arm(fake_dso):
    options = {"arm": "udsr", "n_samples": 10**6}
    state = w.load(options)
    assert not Optimizer.instances                                   # load fits nothing
    assert w.setup(state, options, warmup=False) is None
    (warmup,) = Optimizer.instances
    assert warmup.config["training"]["n_samples"] == 1 and warmup.config["training"]["batch_size"] == 20
    assert warmup.config["gp_meld"]["population_size"] == 20 and warmup.config["policy_optimizer"]["pqt_k"] == 10
    assert w.info(state)["throwaway_fit_error"] is None


def test_a_throwaway_fit_that_reports_an_error_is_named_in_the_info(fake_dso, monkeypatch):
    options = {"arm": "udsr"}
    state = w.load(options)
    assert "throwaway_fit_error" not in w.info(state)
    monkeypatch.setattr(w, "fit_in_child", lambda *args, **kwargs: {"error": "no program"})
    w.setup(state, options, warmup=False)
    assert w.info(state)["throwaway_fit_error"] == "no program"


def test_setup_leaves_the_warm_up_to_srbfs_problem_or_to_nobody(fake_dso):
    for options, srbf_warmup in (({"arm": "udsr"}, True), ({"arm": "udsr", "warmup": False}, False)):
        w.setup(w.load(options), options, warmup=srbf_warmup)
    assert not Optimizer.instances


def test_the_hall_of_fame_is_the_hundred_highest_rewards_best_first_invalid_ones_included():
    rewards = np.random.default_rng(3).permutation(150) / 150.0
    progs = [Program([op("sin"), var(i % 2)], r=float(r), complexity=4, invalid=i % 7 == 0) for i, r in enumerate(rewards)]
    hof = w.hall_of_fame(progs, ["v1", "v2"])
    best = sorted(progs, key=lambda p: -p.r)[:100]
    assert len(hof) == w.HALL_OF_FAME == 100
    assert hof == [{"expression": w.infix(p.traversal, ["v1", "v2"]), "complexity": 4.0, "length": 2, "reward": p.r}
                   for p in best]
    assert any(p.invalid for p in best)   # DSO does not leave invalid programs out
    # fewer programs than places: all of them, best first; none: an empty hall
    assert [e["reward"] for e in w.hall_of_fame(progs[:5], ["v1", "v2"])] == sorted(rewards[:5], reverse=True)
    assert w.hall_of_fame([], ["v1"]) == []


def test_a_front_member_outside_the_hundred_best_is_a_candidate_after_the_hall_of_fame():
    # 100 deep programs of complexity 10 (the deeper, the better) and one bare variable of complexity 1 and the lowest
    # reward: the hall of fame is the 100 deep ones, the front the variable and the best deep one
    deep = [Program([op("sin")] * k + [var(0)], r=0.5 + k / 1000, complexity=10) for k in range(1, 101)]
    low = Program([var(1)], r=0.1, complexity=1)
    hof, front = w.hall_of_fame([*deep, low], ["v1", "v2"]), w.pareto_front([*deep, low], ["v1", "v2"])
    assert len(hof) == 100 and "v2" not in [e["expression"] for e in hof]
    assert [e["expression"] for e in front] == ["v2", hof[0]["expression"]]
    candidates, sets = w.candidate_union(hof, front)
    assert candidates == [e["expression"] for e in hof] + ["v2"]
    assert sets == ["both"] + ["hof"] * 99 + ["front"]


def test_the_candidates_are_each_expression_once_and_a_missing_set_adds_nothing():
    hof = [{"expression": e} for e in ("a", "b", "a")]
    front = [{"expression": e} for e in ("c", "b")]
    assert w.candidate_union(hof, front) == (["a", "b", "c"], ["hof", "both", "front"])
    assert w.candidate_union(None, front) == (["c", "b"], ["front", "front"])
    assert w.candidate_union(hof, None) == (["a", "b"], ["hof", "hof"])


def test_the_hall_of_fame_puts_a_nan_reward_where_dso_puts_it_first():
    """Should a reward be NaN, DSO's selection, a sort in which NaN comes last, puts it at the top; the worker keeps
    that."""
    progs = [Program([var(0)], r=0.5, complexity=1), Program([var(1)], r=float("nan"), complexity=1),
             Program([op("sin"), var(0)], r=0.9, complexity=2)]
    assert [e["expression"] for e in w.hall_of_fame(progs, ["v1", "v2"])] == ["v2", "sin(v1)", "v1"]


def test_a_hall_of_fame_or_front_that_fails_is_recorded_and_the_answer_stands(fake_dso, monkeypatch):
    Optimizer.programs = [P1, P2]
    X, y = _data()
    state = w.load({"arm": "dsr", "n_samples": 26000})

    def broken(*args, **kwargs):
        raise RuntimeError("no hall today")

    monkeypatch.setattr(w, "hall_of_fame_programs", broken)
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)
    assert out["extra"]["hall_of_fame_error"] == "RuntimeError: no hall today" and "front_error" not in out["extra"]
    assert out["candidates"] == [e["expression"] for e in out["extra"]["front"]]      # the front alone
    assert out["extra"]["candidate_sets"] == ["front"] * len(out["candidates"])
    monkeypatch.setattr(w, "front_programs", broken)
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)
    assert out["candidates"] is None and out["expression"]
    assert out["extra"]["hall_of_fame_error"] == out["extra"]["front_error"] == "RuntimeError: no hall today"
    assert "hall_of_fame" not in out["extra"] and "front" not in out["extra"] and "candidate_sets" not in out["extra"]


def test_a_member_that_cannot_be_written_stays_with_its_reason_and_is_not_a_candidate(fake_dso, monkeypatch):
    """One member that cannot be written out keeps its place and its reason; the rest of its set stands, and the
    count is in extra (the same shape as Bingo and RASR)."""
    Optimizer.programs = [P1, P2]
    X, y = _data()
    state = w.load({"arm": "dsr", "n_samples": 26000})
    real = w.describe
    calls = []

    def describe_once(program, names):        # the hall of fame is written out first; its second member fails
        calls.append(program)
        if len(calls) == 2:
            raise ValueError("token 'q' has no spelling")
        return real(program, names)

    monkeypatch.setattr(w, "describe", describe_once)
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)
    extra = out["extra"]
    assert "hall_of_fame_error" not in extra and "front_error" not in extra and out["expression"]
    assert len(extra["hall_of_fame"]) == 2 and extra["hall_of_fame"][0]["expression"] == out["expression"]
    assert extra["hall_of_fame"][1]["expression"] is None
    assert extra["hall_of_fame"][1]["error"] == "ValueError: token 'q' has no spelling"
    assert extra["hall_of_fame_unwritten"] == 1 and extra["front_unwritten"] == 0
    front = [m["expression"] for m in extra["front"]]
    assert None not in front and out["candidates"] == [out["expression"]] + [e for e in front if e != out["expression"]]
    assert extra["candidate_sets"] == ["both", "front"]


def test_a_program_that_cannot_be_written_keeps_its_measures_and_its_reason():
    class _Token:
        name, arity = "q", 2

    class _Program:
        traversal, complexity, r = [_Token()], 4, 0.25

    entry = w.describe(_Program(), ["v1"])
    assert entry["expression"] is None and entry["error"]
    assert (entry["complexity"], entry["length"], entry["reward"]) == (4.0, 1, 0.25) and "measures_error" not in entry
    assert w.candidate_union([entry], None) == ([], [])


def test_writing_the_answer_and_the_candidates_as_text_is_not_timed(fake_dso, monkeypatch):
    Optimizer.programs = [P1, P2]
    X, y = _data()
    state = w.load({"arm": "dsr", "n_samples": 26000})
    delay, real = 0.2, w.infix

    def slow_infix(traversal, names):
        time.sleep(delay)
        return real(traversal, names)

    monkeypatch.setattr(w, "infix", slow_infix)
    started = time.perf_counter()
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)
    elapsed = time.perf_counter() - started
    # the answer and 2 + 2 set members are written out: five slowed calls, none of them in fit_time
    assert out["fit_time"] < delay and elapsed - out["fit_time"] >= 5 * delay


def test_the_front_keeps_the_non_dominated_valid_expressions():
    progs = [Program([var(0)], r=0.2, complexity=1), Program([var(1)], r=0.1, complexity=1),
             Program([op("sin"), var(0)], r=0.6, complexity=4), Program([op("exp"), var(0)], r=0.5, complexity=4),
             Program([op("log"), var(0)], r=0.95, complexity=5, invalid=True),
             Program([op("add"), var(0), var(1)], r=0.9, complexity=3)]
    front = w.pareto_front(progs, ["v1", "v2"])
    assert [(e["expression"], e["reward"]) for e in front] == [("v1", 0.2), ("(v1 + v2)", 0.9)]
    assert list(w.pareto_mask(np.array([[1, 0], [0, 1], [1, 1], [0, 1]]))) == [True, True, False, False]   # the first of a tie


def is_pareto_efficient(costs):
    """dso/utils.py in v3.0.0, line for line."""
    is_efficient = np.arange(costs.shape[0])
    n_points = costs.shape[0]
    next_point_index = 0
    while next_point_index < len(costs):
        nondominated_point_mask = np.any(costs < costs[next_point_index], axis=1)
        nondominated_point_mask[next_point_index] = True
        is_efficient = is_efficient[nondominated_point_mask]
        costs = costs[nondominated_point_mask]
        next_point_index = np.sum(nondominated_point_mask[:next_point_index]) + 1
    is_efficient_mask = np.zeros(n_points, dtype=bool)
    is_efficient_mask[is_efficient] = True
    return is_efficient_mask


def test_the_front_is_the_one_dso_draws_ties_included():
    rng = np.random.default_rng(0)
    for n in (1, 5, 40, 300):
        # few different complexities and rewards, so that many expressions tie
        progs = [Program([op("sin")] * k + [var(0)], r=float(rng.integers(8)) / 8, complexity=int(rng.integers(1, 9)))
                 for k in range(n)]
        dsos = [p for keep, p in zip(is_pareto_efficient(np.array([(p.complexity, -p.r) for p in progs])), progs) if keep]
        dsos.sort(key=lambda p: p.complexity)
        assert w.front_programs(progs) == dsos


def test_the_expressions_a_tie_drops_from_the_front_are_kept_beside_it_and_not_scored(fake_dso, monkeypatch):
    # four expressions of complexity 3 and reward 0.5, one of them invalid, one of reward 0.4 and the answer; a hall of
    # fame of two holds the answer and the last of the four
    first, second, third = (Program([op(name), var(0)], r=0.5, complexity=3) for name in ("sin", "cos", "exp"))
    broken = Program([op("log"), var(0)], r=0.5, complexity=3)
    broken.invalid = True
    worse = Program([var(1)], r=0.4, complexity=3)
    Optimizer.programs = [first, second, broken, worse, third, P2]
    whole = w.hall_of_fame_programs
    monkeypatch.setattr(w, "hall_of_fame_programs", lambda programs: whole(programs, 2))
    X, y = _data()
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=w.load({"arm": "udsr", "n_samples": 6 * 13000}))
    extra = out["extra"]
    assert [e["expression"] for e in extra["front"]] == ["sin(v1)", out["expression"]]
    assert [(e["expression"], e["complexity"], e["reward"]) for e in extra["front_ties"]] == [
        ("cos(v1)", 3.0, 0.5), ("exp(v1)", 3.0, 0.5)]
    assert out["candidates"] == [out["expression"], "exp(v1)", "sin(v1)"] and extra["candidate_sets"] == ["both", "hof", "front"]
    assert "front_ties_error" not in extra


def test_ties_that_cannot_be_listed_leave_the_front_and_the_answer(fake_dso, monkeypatch):
    Optimizer.programs = [P1, P2]
    X, y = _data()

    def broken(*args):
        raise RuntimeError("no list today")

    monkeypatch.setattr(w, "front_ties", broken)
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=w.load({"arm": "dsr", "n_samples": 26000}))
    assert out["extra"]["front_ties_error"] == "RuntimeError: no list today" and "front_ties" not in out["extra"]
    assert len(out["extra"]["front"]) == 2 and out["expression"] and out["candidates"]


def test_threads_are_a_resource_default_one_and_all_means_every_cpu(fake_dso):
    import os
    X, y = _data()
    for arm in ("dsr", "udsr"):
        one = w.build_config(arm, X, y, n_samples=1000)
        assert one["training"]["n_cores_batch"] == 1 and not one["gp_meld"].get("parallel_eval", False)
        four = w.build_config(arm, X, y, n_samples=1000, threads=4)
        assert four["training"]["n_cores_batch"] == 4
        assert not four["gp_meld"].get("parallel_eval", False)     # GP-meld's pool stays off (slower, measured)
        assert {k: v for k, v in four.items() if k not in ("training", "gp_meld", "task")} == \
            {k: v for k, v in one.items() if k not in ("training", "gp_meld", "task")}
    Optimizer.programs = [P1, P2]
    state = w.load({"arm": "dsr", "n_samples": 2000, "threads": "all"})
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)
    cpus = len(os.sched_getaffinity(0))
    assert Optimizer.instances[-1].config["training"]["n_cores_batch"] == cpus == out["extra"]["threads"]
    for bad in (0, -1, "many", 2.5, True):
        with pytest.raises(ValueError, match="threads"):
            w.load({"arm": "dsr", "threads": bad})


def _blas_unset(monkeypatch):
    """No BLAS variable in the environment, and each one as it was after the test."""
    for variable in w.BLAS_VARIABLES:
        monkeypatch.setenv(variable, "7")
        monkeypatch.delenv(variable)


def _openblas_threads(threadpoolctl):
    return [i["num_threads"] for i in threadpoolctl.threadpool_info() if i.get("internal_api") == "openblas"]


def test_blas_threads_by_default_leave_blas_and_its_environment_as_they_were(fake_dso, monkeypatch):
    threadpoolctl = pytest.importorskip("threadpoolctl")
    _blas_unset(monkeypatch)
    before = _openblas_threads(threadpoolctl)
    state = w.load({"arm": "udsr"})
    assert state["blas_threads"] is None and not any(v in os.environ for v in w.BLAS_VARIABLES)
    assert _openblas_threads(threadpoolctl) == before
    X, y = _data()
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)
    assert out["extra"]["blas_threads"] is None
    assert out["extra"]["blas_threads_in_use"] == w.blas_threads_in_use()
    assert sorted(out["extra"]["blas_threads_in_use"].values()) == sorted(before)


def test_blas_threads_set_blas_before_dso_loads_and_every_row_records_them(fake_dso, monkeypatch):
    threadpoolctl = pytest.importorskip("threadpoolctl")
    if not _openblas_threads(threadpoolctl):
        pytest.skip("no OpenBLAS loaded in this interpreter")
    _blas_unset(monkeypatch)
    seen = {}
    fake = w._require_dso

    def require():
        seen.update({v: os.environ.get(v) for v in w.BLAS_VARIABLES})
        return fake()

    monkeypatch.setattr(w, "_require_dso", require)
    with threadpoolctl.threadpool_limits(limits=3, user_api="blas"):   # a count the option must change; restored after
        assert set(_openblas_threads(threadpoolctl)) == {3}
        state = w.load({"arm": "udsr", "blas_threads": 1})
        assert seen == {v: "1" for v in w.BLAS_VARIABLES}        # in place when DSO's libraries load
        assert set(_openblas_threads(threadpoolctl)) == {1}       # and the OpenBLAS numpy loaded before, at run time
        X, y = _data()
        out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)
    assert out["extra"]["blas_threads"] == 1
    assert out["extra"]["blas_threads_in_use"] and set(out["extra"]["blas_threads_in_use"].values()) == {1}
    # and the kernels each OpenBLAS picked for this processor
    assert set(out["extra"]["blas_architecture"]) == set(out["extra"]["blas_threads_in_use"])
    assert all(isinstance(name, str) and name for name in out["extra"]["blas_architecture"].values())
    assert w.info(state)["blas_architecture"] == out["extra"]["blas_architecture"]
    assert w.info(state)["blas_threads"] == 1 and set(w.info(state)["blas_threads_in_use"].values()) == {1}


def test_blas_threads_are_a_positive_int_or_null(fake_dso, monkeypatch):
    _blas_unset(monkeypatch)
    for bad in (0, -1, "all", "1", 2.5, True):
        with pytest.raises(ValueError, match="blas_threads"):
            w.load({"arm": "udsr", "blas_threads": bad})
    assert not any(v in os.environ for v in w.BLAS_VARIABLES)


def test_the_pools_are_stopped_after_a_fit():
    class Pool:
        def __init__(self):
            self.calls = []

        def map(self, f, xs):
            return list(map(f, xs))

        def terminate(self):
            self.calls.append("terminate")

        def join(self):
            self.calls.append("join")

    reward, gp_eval = Pool(), Pool()
    model = types.SimpleNamespace(pool=reward, gp_controller=types.SimpleNamespace(toolbox=types.SimpleNamespace(cmap=gp_eval.map)))
    w.close_pools(model)
    assert reward.calls == gp_eval.calls == ["terminate", "join"]
    w.close_pools(types.SimpleNamespace(pool=None, gp_controller=types.SimpleNamespace(toolbox=types.SimpleNamespace(cmap=map))))
    w.close_pools(types.SimpleNamespace(pool=None, gp_controller=None))           # no pools: nothing to stop


# ---- one process per fit (2026-09-30: DSO's reward pool, forked in a process that had run fits, hung DSR)

def _answer(value):
    return {"value": value, "pid": os.getpid(), "array": np.arange(3.0)}


def _fail():
    raise ValueError("the child failed on purpose")


def _die():
    os.kill(os.getpid(), signal.SIGKILL)


def _sleep_with_a_grandchild(pid_file):
    """The grandchild sleeps well past the child, so a kill that misses it leaves it asleep, not ended by its own."""
    grandchild = os.fork()
    if grandchild == 0:
        time.sleep(600)
        os._exit(0)
    with open(pid_file, "w") as f:
        f.write(str(grandchild))
    time.sleep(120)


def _fork_until_killed(pid_file):
    """Starts a shell that forks a sleeping process every millisecond or so until it is killed, so that forks are in
    flight whenever the kill runs. Each pid goes to ``pid_file`` in one write of a whole line."""
    time.sleep(0.7)
    loop = 'i=0; while [ $i -lt 5000 ]; do sleep 60 & echo $! >> "$1"; i=$((i+1)); done; wait'
    subprocess.Popen(["sh", "-c", loop, "sh", pid_file]).wait()


def _leave_an_orphan(pid_file):
    """Forks an intermediate that forks a sleeping great-grandchild and exits: the great-grandchild is re-parented away
    from this process's tree (to init or the nearest subreaper) before the kill."""
    intermediate = os.fork()
    if intermediate == 0:
        if os.fork() == 0:
            with open(pid_file, "w") as f:
                f.write(str(os.getpid()))
            time.sleep(60)
        os._exit(0)
    os.waitpid(intermediate, 0)
    time.sleep(60)


def test_a_fit_runs_in_a_child_process_and_its_answer_comes_back():
    out = REAL_RUN_IN_CHILD(_answer, "x", timeout=60)
    assert out["value"] == "x" and out["pid"] != os.getpid() and list(out["array"]) == [0.0, 1.0, 2.0]


def test_a_child_that_raises_fails_the_fit_with_its_traceback():
    with pytest.raises(RuntimeError, match="the child failed on purpose"):
        REAL_RUN_IN_CHILD(_fail, timeout=60)


def test_a_child_that_dies_fails_the_fit_with_the_signal():
    with pytest.raises(RuntimeError, match="died without an answer .killed by signal 9"):
        REAL_RUN_IN_CHILD(_die, timeout=60)


def test_a_fit_whose_child_is_killed_hands_srbf_the_exit_code_and_the_warmup_still_raises(fake_dso, monkeypatch):
    """srbf reads from the exit code what the system says about the death (``worker_death``). A warm-up fit that dies
    must stop the worker, not pass as an answer that is thrown away."""
    X, y = _data()
    state = w.load({"arm": "dsr", "n_samples": 2000, "warmup": False})
    monkeypatch.setattr(w, "run_in_child", REAL_RUN_IN_CHILD)
    monkeypatch.setattr(w, "fit_here", lambda *args, **kwargs: _die())
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)
    assert out == {"error": "the fit process died without an answer (killed by signal 9)", "exit_code": -9}
    with pytest.raises(w.FitProcessDied, match="killed by signal 9"):
        w.warmup_fit(state)


def test_a_child_past_its_time_is_killed_with_its_own_children(tmp_path, not_killed):
    """The grandchild is checked once, as run_in_child returns: killed, not merely gone within some time. A kill that
    misses it fails the test however slow the machine; the grandchild outsleeps the child, so it cannot pass by ending
    on its own."""
    pid_file = tmp_path / "grandchild.pid"
    with pytest.raises(RuntimeError, match="did not finish within 2 s"):
        REAL_RUN_IN_CHILD(_sleep_with_a_grandchild, str(pid_file), timeout=2)
    assert not not_killed([int(pid_file.read_text())]), "the grandchild outlived the kill"


def test_the_killed_check_reads_a_kill_at_once(killed):
    """The reap tests read ``killed`` once, without waiting, so it must be true of a process the moment SIGKILL reaches it
    (pending, exiting, a zombie or gone, whatever the scheduler has run by then) and false of a live one."""
    pid = os.fork()
    if pid == 0:
        time.sleep(600)
        os._exit(0)
    try:
        assert not killed(pid)
        os.kill(pid, signal.SIGKILL)
        assert killed(pid)
    finally:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
        os.waitpid(pid, 0)


def _entry(state, flags=0, pending=0):
    """A /proc reading of a process in ``state`` with ``flags`` and the signals ``pending`` (a mask)."""
    return [state] + ["0"] * 5 + [str(flags)], {"SigPnd": "%016x" % pending, "ShdPnd": "0" * 16}


@pytest.mark.parametrize("entry, dying", [
    (None, True),                                                      # no entry: reaped
    (_entry("Z"), True),                                               # a zombie waiting for its reaper
    (_entry("X"), True),                                               # being reaped (CI 2026-12-18: read 'Z', then 'X')
    (_entry("R", flags=0x4), True),                                    # PF_EXITING: its exit has begun
    (_entry("S", pending=1 << (signal.SIGKILL - 1)), True),            # SIGKILL delivered, not yet run
    (_entry("S"), False),                                              # asleep, nothing pending: the kill missed it
    (_entry("R", pending=1 << (signal.SIGTERM - 1)), False),           # a pending SIGTERM is not a kill
], ids=["gone", "zombie", "reaped", "exiting", "sigkill-pending", "sleeping", "sigterm-pending"])
def test_the_killed_check_reads_each_state_of_a_dying_process(killed, entry, dying):
    """Every state a SIGKILLed process passes through reads as killed; a process the kill missed does not."""
    assert killed(999999, read=lambda pid: entry) is dying


def test_nothing_a_child_forks_while_it_is_killed_survives_it(tmp_path, not_killed):
    """The kill reaches the fit's process group, which a fork joins atomically: a child that forks right up to its time
    cap leaves nothing running. (A list of descendants read from /proc while the child still runs, then killed, misses
    whatever it forks between the read and the kill.)"""
    pid_file = tmp_path / "grandchildren.pid"
    with pytest.raises(RuntimeError, match="did not finish within 1 s"):
        REAL_RUN_IN_CHILD(_fork_until_killed, str(pid_file), timeout=1)
    pids = [int(line) for line in pid_file.read_text().splitlines(keepends=True) if line.endswith("\n")]
    left = not_killed(pids)
    assert pids and not left, "%d of %d grandchildren outlived the kill" % (len(left), len(pids))


def test_the_orphan_of_an_exited_intermediate_is_killed_with_the_child(tmp_path, not_killed):
    """A descendant whose parent has exited is re-parented out of the child's tree, but stays in its process group."""
    pid_file = tmp_path / "orphan.pid"
    with pytest.raises(RuntimeError, match="did not finish within 2 s"):
        REAL_RUN_IN_CHILD(_leave_an_orphan, str(pid_file), timeout=2)
    assert not not_killed([int(pid_file.read_text())]), "the orphan outlived the kill"


def test_the_worker_forks_every_fit_and_returns_the_childs_answer(fake_dso, monkeypatch):
    monkeypatch.setattr(w, "run_in_child", REAL_RUN_IN_CHILD)
    X, y = _data()
    state = w.load({"arm": "dsr", "n_samples": 2000, "warmup": False})
    before = len(Optimizer.instances)
    out = w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)
    assert out["expression"] == w.infix(P2.traversal, ["v1", "v2"]) and out["extra"]["reward"] == pytest.approx(0.9)
    assert len(Optimizer.instances) == before   # the optimizer was built in the child, not here


def test_numba_functions_are_cached_on_disk_and_not_compiled_here(tmp_path, monkeypatch):
    numba = pytest.importorskip("numba")
    module = types.ModuleType("dso.stand_in_for_the_cache_test")

    @numba.njit
    def twice(a):
        return 2 * a

    module.twice = twice
    monkeypatch.setitem(sys.modules, module.__name__, module)
    assert w._cache_numba(str(tmp_path)) == str(tmp_path)
    assert type(twice._cache).__name__ != "NullCache" and not twice.signatures   # cached from now on, nothing compiled


def test_a_search_that_raises_still_stops_its_pools_and_closes_its_session(fake_dso, monkeypatch):
    """DSO can raise inside its search on some problems. The pool the fit opened must not outlive it: one left behind per
    failed problem piles up, and its children keep the worker's socket open if the worker dies."""
    calls = []

    class Pool:
        def terminate(self):
            calls.append("terminate")

        def join(self):
            calls.append("join")

    X, y = _data()
    state = w.load({"arm": "udsr", "n_samples": 26000})   # the warm-up runs before the search is broken
    setup = Optimizer.setup

    def setup_with_a_pool(self):
        setup(self)
        self.pool = Pool()

    def raises(self):
        raise AttributeError("'NoneType' object has no attribute 'evaluate'")

    monkeypatch.setattr(Optimizer, "setup", setup_with_a_pool)
    monkeypatch.setattr(Optimizer, "iterate", raises)
    with pytest.raises(AttributeError):
        w.fit(X, y, x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)
    assert calls == ["terminate", "join"]
    assert Optimizer.instances[-1].sess.closed and Program.cache == {}
