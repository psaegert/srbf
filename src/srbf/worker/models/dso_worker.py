"""The DSO worker: deep symbolic optimization (DSO v3.0.0) as two methods, DSR and uDSR*.

Runs in DSO's own environment (Python 3.7, TensorFlow 1.14; ``scripts/envs/build_dso_env.sh``); imports ``dso``
and numpy only, and runs on Python 3.7. Both arms call ``dso.DeepSymbolicOptimizer`` directly: DSO's scikit-learn
wrapper switches GP-meld off.

Arms (``options.arm``):

* ``dsr``: deep symbolic regression (Petersen et al., ICLR 2021), an RNN trained with the risk-seeking policy
  gradient, in the configuration DSO v3.0.0 ships as its regression default (``config_regression.json``: batch
  1,000, learning rate 0.0005, entropy weight 0.03 with gamma 0.7, epsilon 0.05, soft length and uniform arity
  priors, length 4 to 64), plus the ``const`` token, which DSO's authors advise for data with constants.
* ``udsr``: uDSR* (Landajuela et al., NeurIPS 2022) as far as it was publicly released: DSR, GP-meld (Mundhenk et
  al., NeurIPS 2021) and the polynomial token (LINEAR, ``poly``), with ``const`` and ``1.0``, in the configuration of
  the uDSR paper's Table 3: priority queue training (queue 10, learning rate 0.0025), batch and GP population 500,
  epsilon 0.02, entropy weight 0.03 with gamma 0.7 (Table 3 prints 0.3; the paper it cites and both regression
  configs of DSO v3.0.0 use 0.03), 25 GP generations per iteration, LINEAR of degree 3 limited to 10 terms (DSO keeps
  rounding rests of the others where they are at least 1e-6). The paper's AI Feynman step, its pre-training, its
  constraint that an expression uses every input variable and its ban on parts made only of the literal 1 were never
  released, hence the asterisk.

Both arms search over the benchmark's operators as far as DSO has them: ``+ - * /``, ``neg abs inv sin cos tan tanh
exp log``, ``pow`` as the squares, cubes and fourth powers (``n2 n3 n4``) and ``rootn`` as ``sqrt``. DSO has no
``asin acos atan sinh cosh asinh acosh atanh`` and no general power or root.

Three patches to DSO v3.0.0 are applied in :func:`load`, each the smallest change that restores the released method:

1. **GP-meld evaluates the expressions it breeds.** v3.0.0's ``dso.gp.utils.Individual.tokenized_repr`` returns
   the token array an individual was created from, not its current tree. GP-meld therefore scores every offspring
   as its unvaried parent (all cache hits), and a clone resets a varied tree, so the elite it hands back to the RNN
   are copies of RNN samples: GP-meld is inert. The patch derives the tokens from the tree, which is what DSO
   v2.1.0 (the GP-meld paper's release) and the authors' 2022 competition code evaluate.
2. **The inverse table covers ``neg`` and ``n4``.** To fit LINEAR, DSO inverts the unary operators above it through
   a table (``polyfit.inverse_function_map``) that has no entry for ``neg`` or ``n4``, so an expression with either
   above LINEAR stops the run with a ``KeyError``. The patch adds both: ``neg`` is its own inverse, and ``n4`` gets
   the principal fourth root, as the table's ``n2`` gets the principal square root. The RNN never puts ``n4`` above
   LINEAR (a prior forbids it, as for ``sin cos tan n2 abs``), but GP-meld's check of that prior reads only the
   first forbidden operator, in v3.0.0 as in the authors' 2022 code, so GP-meld breeds such expressions; the
   patch leaves that check as it is.
3. **A GP-meld clone copies the tree, not the primitive set.** v3.0.0's ``Individual.__deepcopy__`` deep-copies the
   primitive set every individual shares, on each of the tens of thousands of clones per iteration; this took most
   of an iteration's time. The patch lets the copy share it. The search is unchanged, expression for expression;
   DSO v2.1.0 and the 2022 code cloned plain trees.

``options`` (from the config's ``model_adapter`` block):

* ``arm`` (``dsr`` or ``udsr``, required).
* ``n_samples`` (int, 2,000,000): the budget, DSO's ``training.n_samples``, the compute axis of the scaling sweeps.
  It counts the expressions the RNN samples and GP-meld breeds, repeats included. DSO checks it after each
  iteration (1,000 expressions for DSR, 500 + 25 x 500 = 13,000 for uDSR*), so it is rounded up to whole
  iterations. A run stops early once an expression fits the training data to a normalized MSE below 1e-12.
* ``threads`` (int or ``"all"``, 1): DSO's reward pool (``training.n_cores_batch``: processes that compute the
  rewards of each batch's new expressions, their constant fits included), a resource, not a search setting. 1 is
  DSO's default, no pool; ``"all"`` is every CPU this process may run on (the benchmark's runs, owner 2026-09-30:
  every method gets the whole reference machine). The worker stops the pool after each fit (DSO's ``finish``, which
  the worker's loop does not call, would). DSO pins its TensorFlow session to one thread itself (``core.py``); that
  is left as it is. GP-meld's own evaluation pool (``gp_meld.parallel_eval``, sized by DSO at every CPU) stays off:
  it sends every new expression through the pool and back, and made uDSR* fits slower in every run we timed; a
  config can switch it on, and the worker stops that pool too.
* ``blas_threads`` (int or null, null): the threads of BLAS and OpenMP in the worker and in every fit (OpenBLAS:
  numpy's and scipy's, and every OpenMP library DSO loads). uDSR*'s LINEAR token fits its coefficients by least
  squares, whose sums BLAS splits by thread, so the thread count changes uDSR*'s answers (DSR has no LINEAR, and its
  answers do not change). An int sets the thread count: ``OMP_NUM_THREADS`` (read by every OpenMP library, not only
  BLAS), ``OPENBLAS_NUM_THREADS`` and ``MKL_NUM_THREADS`` before DSO loads, for the libraries it loads, and the
  OpenBLAS numpy loaded before the options arrive, at run time. null leaves BLAS and OpenMP as the worker's
  environment set them (they read ``OMP_NUM_THREADS`` when they load, and start a thread per CPU without it).
  srbf's uDSR* configs set 1. Every row records the setting (``extra["blas_threads"]``), the threads each loaded
  OpenBLAS had when the fit started (``extra["blas_threads_in_use"]``) and the kernels each one picked for the
  processor (``extra["blas_architecture"]``: OpenBLAS chooses them when it loads, and they can round differently).
* ``max_seconds`` (float, 86400): a wall-clock limit of 24 hours, checked after each iteration, so that no fit is ended for
  being slow. When it passes, the best expression so far is returned and ``guard_hit`` is set.
* ``warmup`` (bool, true): run a small throwaway fit in :func:`setup`, before the clock, so that the one-time
  compilation of DSO's numba functions is not part of the first problem's time. It is skipped when srbf's own warm-up
  problem follows (``runner.warmup: true``): that is a fit of the run's own configuration, in a child like every fit,
  which compiles and caches the same functions.
* ``config`` (dict, none): settings merged over the arm's configuration (lists replace). For side experiments
  only, such as reproducing a published configuration; published results never set it.

**One process per fit.** Every fit runs in a child process forked from the worker, and its answer comes back through a
pipe. DSO builds its reward pool with ``fork`` inside every fit (``DeepSymbolicOptimizer.setup``), and a process that
has run a fit carries TensorFlow's global thread pools and numba's GNU OpenMP threads (DSO's parallel ``subroutines``,
``parents_siblings`` among them); forking from it is unsafe: numba ends a forked child that enters its OpenMP layer
("fork() called from a process already using GNU OpenMP, this is unsafe"), a reward-pool process that dies loses its
task, and ``Pool.map`` then waits forever. That hung DSR on the reference machine (2026-09-30, rung 1,000, after 17
catalogs). The worker itself imports DSO and applies the patches but never builds a graph or runs a jitted function,
so each fit's child starts single-threaded, forks its pool before it runs anything parallel, and exits after the fit.
numba's compiled functions are cached on disk (a temporary directory per worker): the warm-up child compiles them once,
and every later child loads them, so no fit pays for compilation. A child dies with the worker (``PR_SET_PDEATHSIG``);
one that dies or exceeds ``max_seconds`` plus 15 minutes fails its problem, with the reason, and the worker stays up.
``fit_time`` is measured inside the child and does not include the fork. It is the time until DSO holds its answer and has
chosen its hall of fame and front (as its own programs), and the time of DSO's last step; writing them out as text,
between the two, is untimed (owner ruling 2026-12-06).

**The end of a run.** The worker calls DSO's iteration itself (``trainer.run_one_step``), until DSO says that the run is
done, and then DSO's last step (``finish``), as ``DeepSymbolicOptimizer.train`` does. ``finish`` builds the result that
``train`` returns, and SymPy reads the answer for it. SymPy multiplies powers of sums out while it reads, which can take
hours and many gigabytes for a short expression. The step gets ``LAST_STEP_S`` seconds; a fit whose last step takes longer
fails, with the reason. Every row records the step's time (``extra["last_step_s"]``). A search that ``max_seconds`` ended
has no last step. srbf's answer is the token sequence, whatever SymPy makes of it. The checkpoint that ``train_one_step``
saves every 23 hours is left out: it is for DSO's log directory, which a worker has none of, and raises without it.

The prediction is DSO's own answer, the expression with the highest reward (inverse normalized RMSE on the
training data) of the whole run, printed from its token sequence at full precision (DSO prints LINEAR's
coefficients to six digits) in the variable names srbf handed over. DSO evaluates in float64 without protected
operators, so the string computes what DSO scored, up to one detail: DSO stores the literal ``1.0`` in float32 and
computes a subexpression made of it alone in float32 (``exp(exp(1.0))`` is 1.5e-7 of its size apart from the string's
value). ``predict`` is each program's own ``Program.execute``: srbf scores what it gives. The fit's child stays after it has
sent the answer and predicts there. ``predict`` of DSO's scikit-learn class returns the same values, but that class
switches GP-meld off, so a user of uDSR* calls ``execute``.
``extra`` records the samples and iterations used, the reward, the token
sequence, DSO's complexity and length of the answer, how many GP offspring were new expressions, the largest
deviation of the string from DSO's own values on the data (``string_deviation``), and the Pareto front of
complexity and reward over every expression evaluated (``front``). Of several expressions with one complexity and one
reward DSO's front holds the first its run found; the others are kept beside it, unscored (``front_ties``).

The candidates srbf judges are DSO's two curated sets, each printed as the answer is: its hall of fame, the 100
expressions of highest reward over the run, best first, selected as DSO's logger selects them (``hof`` in
config_common.json, ``StatsLogger.save_results``), then the members of its Pareto front (``front``) that the hall
of fame lacks, by complexity. Each expression is a candidate once; ``extra["candidate_sets"]``, aligned with the
candidates, says which set each came from (``hof``, ``front`` or ``both``). ``extra`` keeps the hall of fame with its
rewards (``hall_of_fame``) and the front (``front``). If either cannot be built, ``extra`` says why
(``hall_of_fame_error``, ``front_error``), the other is the candidates, and the answer is returned. A member that
cannot be written out stays in its set with ``expression`` None and its reason (``error``), is not a candidate, and is
counted (``hall_of_fame_unwritten``, ``front_unwritten``); the rest of its set stands.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import atexit  # noqa: E402
import copy  # noqa: E402
import ctypes  # noqa: E402
import gc  # noqa: E402
import pickle  # noqa: E402
import select  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import struct  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # srbf_worker_helpers.py
from srbf_worker_helpers import PredictorGone, on_arrays  # noqa: E402

ARMS = ("dsr", "udsr")

# The benchmark's operators as DSO has them (dso/functions.py): pow only as n2/n3/n4 and rootn only as sqrt.
OPERATORS = ["add", "sub", "mul", "div", "neg", "abs", "inv", "sin", "cos", "tan", "tanh", "exp", "log",
             "sqrt", "n2", "n3", "n4"]
TERMINALS = {"dsr": ["const"], "udsr": ["1.0", "const", "poly"]}

_PRIORS = {
    "length": {"min_": 4, "max_": 64, "on": True},
    "repeat": {"tokens": "const", "min_": None, "max_": 3, "on": True},
    "inverse": {"on": True},
    "trig": {"on": True},
    "const": {"on": True},
    "no_inputs": {"on": True},
    "uniform_arity": {"on": True},
    "soft_length": {"loc": 10, "scale": 5, "on": True},
    "domain_range": {"on": False},
}
_TASK = {"task_type": "regression", "metric": "inv_nrmse", "metric_params": [1.0], "threshold": 1e-12,
         "protected": False, "reward_noise": 0.0, "decision_tree_threshold_set": []}
_TRAINING = {"baseline": "R_e", "n_cores_batch": 1, "complexity": "token", "const_optimizer": "scipy",
             "const_params": {"method": "L-BFGS-B", "options": {"gtol": 1e-3}}, "early_stopping": True,
             "use_memory": False, "verbose": False}
_POLICY = {"policy_type": "rnn", "max_length": 64, "cell": "lstm", "num_layers": 1, "num_units": 32,
           "initializer": "zeros"}
_STATE_MANAGER = {"type": "hierarchical", "observe_action": False, "observe_parent": True, "observe_sibling": True,
                  "observe_dangling": False, "embedding": False, "embedding_size": 8}
# DSO's end-of-run hall of fame and Pareto front are written only to its log directory, which a worker has none
# of; the authors' 2022 competition config switches them off too. Logging only: the search does not see them. The
# worker builds both from the run's cache instead (hall_of_fame, pareto_front).
_LOGGING = {"hof": None, "save_pareto_front": False}
# The size of DSO's hall of fame: "logging": {"hof": 100} in DSO v3.0.0 dso/config/config_common.json.
HALL_OF_FAME = 100

# Written out in full so that the configuration is visible here, not only in the pinned library's JSON files.
ARM_CONFIGS = {
    # DSO v3.0.0 dso/config/config_regression.json over config_common.json, unchanged.
    "dsr": {
        "task": dict(_TASK),
        "training": dict(_TRAINING, batch_size=1000, epsilon=0.05),
        "policy": dict(_POLICY),
        "state_manager": dict(_STATE_MANAGER),
        "policy_optimizer": {"policy_optimizer_type": "pg", "learning_rate": 0.0005, "optimizer": "adam",
                             "entropy_weight": 0.03, "entropy_gamma": 0.7},
        "gp_meld": {"run_gp_meld": False},
        "prior": copy.deepcopy(_PRIORS),
        "logging": dict(_LOGGING),
    },
    # The uDSR paper's Table 3 (Landajuela et al. 2022, Appendix F), in DSO v3.0.0's keys.
    "udsr": {
        "task": dict(_TASK, poly_optimizer_params={
            "degree": 3, "coef_tol": 1e-6, "regressor": "dso_least_squares",
            "regressor_params": {"cutoff_p_value": 1.0, "n_max_terms": 10, "coef_tol": 1e-6}}),
        "training": dict(_TRAINING, batch_size=500, epsilon=0.02),
        "policy": dict(_POLICY),
        "state_manager": dict(_STATE_MANAGER),
        "policy_optimizer": {"policy_optimizer_type": "pqt", "learning_rate": 0.0025, "optimizer": "adam",
                             "entropy_weight": 0.03, "entropy_gamma": 0.7, "pqt_k": 10, "pqt_batch_size": 1,
                             "pqt_weight": 200.0, "pqt_use_pg": False},
        "gp_meld": {"run_gp_meld": True, "population_size": 500, "generations": 25,
                    "crossover_operator": "cxOnePoint", "p_crossover": 0.5, "mutation_operator": "multi_mutate",
                    "p_mutate": 0.5, "tournament_size": 5, "train_n": 50, "mutate_tree_max": 3,
                    "parallel_eval": False, "verbose": False},
        "prior": copy.deepcopy(_PRIORS),
        "logging": dict(_LOGGING),
    },
}

# BLAS and OpenMP (the ``blas_threads`` option; OMP_NUM_THREADS caps every OpenMP library, not only BLAS). OpenBLAS
# reads its thread count from these variables once, when it loads; its setter and getter go by these names in the
# builds numpy and scipy ship (plain, with the 64-bit integer suffix, and scipy-openblas's).
BLAS_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_OPENBLAS_NAMES = ("openblas_%s_num_threads", "openblas_%s_num_threads64_", "scipy_openblas_%s_num_threads64_",
                   "scipy_openblas_%s_num_threads")
_OPENBLAS_CORENAMES = ("openblas_%s", "openblas_%s64_", "scipy_openblas_%s64_", "scipy_openblas_%s")


def resolve_blas_threads(value):
    """The ``blas_threads`` option: None (BLAS as the environment set it) or an int >= 1."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("blas_threads must be an int >= 1 or null, got %r" % (value,))
    return value


def _openblas_libraries():
    """The paths of the OpenBLAS libraries this process has loaded (numpy and scipy each ship their own)."""
    paths = []
    try:
        with open("/proc/self/maps") as maps:
            for line in maps:
                fields = line.split()
                if len(fields) >= 6 and "openblas" in os.path.basename(fields[-1]).lower() and fields[-1] not in paths:
                    paths.append(fields[-1])
    except OSError:   # no /proc: no library is found, and the row's blas_threads_in_use is empty
        pass
    return paths


def _openblas_function(path, verb, names=None):
    library = ctypes.CDLL(path)   # already loaded: the same handle
    for name in names or _OPENBLAS_NAMES:
        function = getattr(library, name % verb, None)
        if function is not None:
            return function
    return None


def blas_architecture():
    """The kernel family every loaded OpenBLAS picked for this processor (``Haswell``, ``Zen``, ``SkylakeX``, ...), by
    file name (None for a build without ``get_corename``)."""
    out = {}
    for path in _openblas_libraries():
        corename = _openblas_function(path, "get_corename", _OPENBLAS_CORENAMES)
        if corename is not None:
            corename.restype = ctypes.c_char_p
        value = None if corename is None else corename()
        out[os.path.basename(path)] = value.decode() if isinstance(value, bytes) else value
    return out


def blas_threads_in_use():
    """The thread count of every loaded OpenBLAS, by file name (None for a build without the getter)."""
    out = {}
    for path in _openblas_libraries():
        get = _openblas_function(path, "get")
        out[os.path.basename(path)] = None if get is None else int(get())
    return out


def set_blas_variables(n):
    """BLAS and OpenMP on ``n`` threads in libraries loaded from now on, and in processes started from now on."""
    for variable in BLAS_VARIABLES:
        os.environ[variable] = str(n)


def set_blas_threads(n):
    """BLAS on ``n`` threads in this process: the variables (:func:`set_blas_variables`) and every OpenBLAS already
    loaded, which read them before. Returns :func:`blas_threads_in_use`."""
    set_blas_variables(n)
    for path in _openblas_libraries():
        set_threads = _openblas_function(path, "set")
        if set_threads is not None:
            set_threads(ctypes.c_int(n))
    return blas_threads_in_use()


PATCHES = ("gp_meld_evaluates_bred_trees", "linear_inverts_neg_and_n4", "gp_meld_clone_shares_primitive_set")


def _require_dso():
    """The parts of DSO the worker uses, in one namespace (a stand-in replaces it in srbf's tests)."""
    try:
        import dso
        from dso import DeepSymbolicOptimizer
        from dso.program import Program
        import dso.gp.utils as gp_utils
        from dso.task.regression import polyfit
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("DSO v3.0.0 is required in the worker's environment: scripts/envs/build_dso_env.sh") from exc
    return {"dso": dso, "DeepSymbolicOptimizer": DeepSymbolicOptimizer, "Program": Program, "gp_utils": gp_utils,
            "polyfit": polyfit}


def _tree_tokens(individual):
    """An individual's tokens read from its current tree (patch 1)."""
    return np.array([node.name for node in individual], dtype=np.int32)


def _fourth_root(y):
    """The inverse of n4 for fitting LINEAR below it: the principal root, as DSO inverts n2 by the square root."""
    return np.sqrt(np.sqrt(y))


def _sharing_primitive_set(deepcopy):
    """Individual.__deepcopy__ with the primitive set shared by the copy (patch 3)."""
    if getattr(deepcopy, "shares_primitive_set", False):
        return deepcopy

    def wrapper(self, memo):
        memo[id(self.pset)] = self.pset
        return deepcopy(self, memo)

    wrapper.shares_primitive_set = True
    return wrapper


def apply_patches(modules):
    """Apply the three patches to the loaded DSO modules; returns their names."""
    individual = modules["gp_utils"].Individual
    individual.tokenized_repr = property(_tree_tokens)
    inverses = modules["polyfit"].inverse_function_map
    inverses.setdefault("neg", np.negative)
    inverses.setdefault("n4", _fourth_root)
    individual.__deepcopy__ = _sharing_primitive_set(individual.__deepcopy__)
    return list(PATCHES)


def merge(base, override):
    """``override`` merged over ``base`` (nested dicts merge, anything else replaces); neither is modified."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def resolve_threads(value):
    """The ``threads`` option as a count: an int >= 1, or ``"all"`` = the CPUs this process may run on."""
    if value == "all":
        try:
            return len(os.sched_getaffinity(0))
        except AttributeError:   # no affinity call on this platform
            return os.cpu_count() or 1
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("threads must be an int >= 1 or 'all', got %r" % (value,))
    return value


def build_config(arm, X, y, *, n_samples, overrides=None, threads=1):
    """The DeepSymbolicOptimizer config of one fit: the arm's configuration, the operators, the data (a tuple, so
    DSO names the task ``regression`` and its seed shift is fixed), the budget and the reward pool (``threads``). It
    sets no seed: DSO's own default applies (``experiment.seed`` 0)."""
    if arm not in ARMS:
        raise ValueError("options.arm must be one of %s, got %r" % (", ".join(ARMS), arm))
    config = merge(ARM_CONFIGS[arm], {
        "experiment": {"logdir": None},
        "task": {"function_set": OPERATORS + TERMINALS[arm]},
        "training": {"n_samples": int(n_samples), "n_cores_batch": int(threads)},
    })
    config = merge(config, overrides)
    config["task"]["dataset"] = (X, y)
    return config


# ---------------------------------------------------------------------------------------------------------------
# printing a token sequence

_BINARY = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
_UNARY = ("neg", "abs", "inv", "sin", "cos", "tan", "tanh", "exp", "log", "sqrt")
_POWERS = {"n2": 2, "n3": 3, "n4": 4}


def _number(value):
    text = repr(float(value))
    return "(%s)" % text if text.startswith("-") else text


def _polynomial(token, names):
    """A fitted LINEAR token, every coefficient at full precision (DSO's own printing rounds to six digits)."""
    coefs = np.asarray(token.coef, dtype=np.float64).ravel()
    if coefs.size == 0:
        return "0.0"
    terms = []
    for coef, exponents in zip(coefs, token.exponents):
        factors = [_number(coef)]
        for index, power in enumerate(exponents):
            power = int(power)
            if power == 1:
                factors.append(names[index])
            elif power > 1:
                factors.append("%s**%d" % (names[index], power))
        terms.append(" * ".join(factors))
    return "(%s)" % " + ".join(terms)


def _leaf(token, names):
    if token.input_var is not None:
        return names[token.input_var]
    if token.name == "poly":
        return _polynomial(token, names)
    return _number(np.asarray(token.value, dtype=np.float64).ravel()[0])   # an optimized const, or a literal


def infix(traversal, names):
    """The expression of a DSO token sequence (prefix order) in the benchmark's notation and ``names``."""
    stack = []
    for token in reversed(list(traversal)):
        if token.arity == 0:
            stack.append(_leaf(token, names))
            continue
        args = [stack.pop() for _ in range(token.arity)]
        name = token.name
        if name in _BINARY:
            stack.append("(%s %s %s)" % (args[0], _BINARY[name], args[1]))
        elif name in _POWERS:
            stack.append("(%s)**%d" % (args[0], _POWERS[name]))
        elif name in _UNARY:
            stack.append("%s(%s)" % (name, args[0]))
        else:
            raise ValueError("token %r has no spelling in the benchmark's operators" % name)
    if len(stack) != 1:
        raise ValueError("not a complete expression: %d subtrees left" % len(stack))
    return stack[0]


def token_sequence(traversal, names):
    """The token sequence with full-precision values, comma-separated (DSO's own repr rounds LINEAR)."""
    return ",".join(_leaf(token, names) if token.arity == 0 else token.name for token in traversal)


_NAMESPACE = {"neg": np.negative, "abs": np.abs, "inv": lambda a: 1.0 / a, "sin": np.sin, "cos": np.cos,
              "tan": np.tan, "tanh": np.tanh, "exp": np.exp, "log": np.log, "sqrt": np.sqrt}


def string_deviation(expression, names, X, reference):
    """The largest deviation of the printed expression from DSO's own values on X, relative to the largest size of
    these values, or to 1 where that is smaller; None when it cannot be evaluated here (a variable name that is no Python
    identifier, say)."""
    try:
        namespace = dict(_NAMESPACE)
        namespace.update({name: X[:, i] for i, name in enumerate(names)})
        with np.errstate(all="ignore"):
            values = np.broadcast_to(np.asarray(eval(expression, {"__builtins__": {}}, namespace), dtype=np.float64),
                                     (X.shape[0],))
        reference = np.asarray(reference, dtype=np.float64).ravel()
        both = np.isfinite(values) & np.isfinite(reference)
        if not np.array_equal(both, np.isfinite(reference)) or not both.any():
            return None if not both.any() else float("inf")
        scale = max(1.0, float(np.max(np.abs(reference[both]))))
        return float(np.max(np.abs(values[both] - reference[both])) / scale)
    except Exception:  # noqa: BLE001 - a diagnostic, never a failure
        return None


# ---------------------------------------------------------------------------------------------------------------
# the hall of fame and the Pareto front

def hall_of_fame_programs(programs, size=HALL_OF_FAME):
    """DSO's hall of fame: the ``size`` programs of highest reward among ``programs`` (``Program.cache``: every
    expression the run evaluated), best first. The selection is DSO's own line (``StatsLogger.save_results`` in
    dso/train_stats.py), so ties and non-finite rewards fall where DSO puts them, invalid programs included."""
    r = [p.r for p in programs]
    return [programs[i] for i in np.argsort(r)[-size:][::-1]]


def describe(program, names):
    """A program as srbf records it: its expression written out (:func:`infix`), complexity, length and reward. A
    program that cannot be written out keeps ``expression`` None and the reason in ``error``; measures that cannot be
    read stay None, with the reason in ``measures_error``."""
    entry = {"expression": None, "complexity": None, "length": None, "reward": None}
    try:
        entry["expression"] = infix(program.traversal, names)
    except Exception as exc:  # noqa: BLE001 - recorded with the member
        entry["error"] = f"{type(exc).__name__}: {exc}"
    try:
        entry.update(complexity=float(program.complexity), length=len(program.traversal), reward=float(program.r))
    except Exception as exc:  # noqa: BLE001 - recorded with the member
        entry["measures_error"] = f"{type(exc).__name__}: {exc}"
    return entry


def written_members(programs, names):
    """Each program written out (:func:`describe`), one entry per program: whatever fails for one member stays with
    that member, with its reason, and the others stand."""
    out = []
    for program in programs:
        try:
            out.append(describe(program, names))
        except Exception as exc:  # noqa: BLE001 - recorded with the member
            out.append({"expression": None, "complexity": None, "length": None, "reward": None,
                        "error": f"{type(exc).__name__}: {exc}"})
    return out


def hall_of_fame(programs, names, size=HALL_OF_FAME):
    """:func:`hall_of_fame_programs`, written out (:func:`describe`)."""
    return written_members(hall_of_fame_programs(programs, size), names)


def candidate_union(hof, front):
    """The candidates of a DSO run: its two curated sets, the hall of fame (best first) and then the members of the
    Pareto front it lacks (by complexity), each expression once, and the set each came from (``hof``, ``front`` or
    ``both``), aligned with them. A set that could not be built (None) adds nothing, and a member that could not be
    written out (``expression`` None) is no candidate."""
    order, sets = [], {}
    for name, members in (("hof", hof or []), ("front", front or [])):
        for member in members:
            text = member["expression"]
            if text is None:
                continue
            if text not in sets:
                order.append(text)
                sets[text] = name
            elif sets[text] != name:
                sets[text] = "both"
    return order, [sets[text] for text in order]


def pareto_mask(costs):
    """The rows of ``costs`` (lower is better in every column) on the Pareto front as DSO draws it (``is_pareto_efficient`` in
    dso/utils.py): a row stays when every other row is worse in at least one column, and of equal rows the first stays."""
    costs = np.asarray(costs, dtype=np.float64)
    keep = np.ones(costs.shape[0], dtype=bool)
    for i in range(costs.shape[0]):
        if keep[i]:
            beaten = np.all(costs[i] <= costs, axis=1)
            beaten[i] = False
            keep[beaten] = False
    return keep


def front_programs(programs):
    """DSO's own front (complexity against reward) over every valid expression it evaluated, by complexity. ``programs`` come
    in the order the run evaluated them: of several with one complexity and one reward, DSO keeps the first."""
    programs = [p for p in programs if not getattr(p, "invalid", False) and np.isfinite(p.r)]
    if not programs:
        return []
    costs = np.array([(float(p.complexity), -float(p.r)) for p in programs])
    order = np.lexsort((costs[:, 1], costs[:, 0]))   # stable: ties stay in the run's order
    costs, programs = costs[order], [programs[i] for i in order]
    return [p for keep, p in zip(pareto_mask(costs), programs) if keep]


def front_ties(programs, front):
    """The valid expressions that tie with a member of ``front`` (:func:`front_programs` of ``programs``) in complexity and
    reward and that DSO's front therefore leaves out, by complexity, ties in the run's order."""
    members, places = {id(p) for p in front}, {(float(p.complexity), float(p.r)) for p in front}
    ties = [p for p in programs if not getattr(p, "invalid", False) and np.isfinite(p.r) and id(p) not in members
            and (float(p.complexity), float(p.r)) in places]
    return sorted(ties, key=lambda p: float(p.complexity))


def pareto_front(programs, names):
    """:func:`front_programs`, written out (:func:`describe`)."""
    return written_members(front_programs(programs), names)


# ---------------------------------------------------------------------------------------------------------------
# one process per fit

FIT_TIMEOUT_MARGIN_S = 900.0   # a fit child is killed after max_seconds plus this: its own guard acts between iterations
LAST_STEP_S = 3600.0   # DSO's last step ("The end of a run" above) gets this long


def _die_with_parent():
    """Linux: this process gets SIGKILL when its parent (the worker) dies, so no fit outlives the worker."""
    try:
        ctypes.CDLL(None, use_errno=True).prctl(1, int(signal.SIGKILL))   # PR_SET_PDEATHSIG = 1
    except Exception:  # noqa: BLE001 - not Linux: the worker's own cleanup still applies
        pass


def _kill_group(pid):
    """SIGKILL the fit child's process group: the child and everything it forked, at once. A fork joins its parent's
    group atomically, so a process forked while the kill runs is killed with the rest, and a process whose parent has
    exited (re-parented to init) is still in the group. Only a process that leaves the group itself (setsid, setpgid)
    would escape; nothing in DSO's stack (DSO, TensorFlow, numba, numpy, scipy, sympy, multiprocessing) makes either
    call."""
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:   # the group is empty: nothing is left to kill
        pass


def _open_requests(fd):
    """The requests a fit's child gets from its parent, until the parent closes the pipe."""
    while True:
        head = _read(fd, _SIZE.size, None)
        if len(head) < _SIZE.size:
            return
        yield pickle.loads(_read(fd, _SIZE.unpack(head)[0], None))


class FitProcessDied(RuntimeError):
    """A fit's process ended without a whole answer. ``exit_code`` is its exit code, negative for a signal."""

    def __init__(self, what, status):
        self.exit_code = -os.WTERMSIG(status) if os.WIFSIGNALED(status) else os.WEXITSTATUS(status)
        how = "killed by signal %d" if os.WIFSIGNALED(status) else "exit status %d"
        super().__init__("%s (%s)" % (what, how % abs(self.exit_code)))


_SIZE = struct.Struct("<Q?")   # before each payload in the pipe: its length, and whether another one follows it


def _write_payload(fd, payload, more=False):
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    view = memoryview(_SIZE.pack(len(data), more) + data)
    while view:
        view = view[os.write(fd, view):]


def _read(fd, size, deadline):
    """``size`` bytes from the pipe, fewer where it closes first. TimeoutError once ``deadline`` has passed."""
    chunks = []
    while size:
        ready, _, _ = select.select([fd], [], [], None if deadline is None else max(0.0, deadline - time.monotonic()))
        if not ready:
            raise TimeoutError
        chunk = os.read(fd, min(size, 1 << 20))
        if not chunk:
            break
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


def run_in_child(func, *args, timeout=None, last_step=False, **kwargs):
    """``func(*args, **kwargs)`` in a forked child process; its return value comes back pickled through a pipe. An
    exception in the child, a child that dies without an answer (:class:`FitProcessDied`), or one that runs past
    ``timeout`` seconds (killed, with its process group) raises RuntimeError here, with the reason.

    With ``last_step``, ``func`` is given a function ``begin``. Its call marks the beginning of DSO's last step: from then on
    ``LAST_STEP_S`` holds in place of ``timeout``.

    A function under ``predict`` in the value stays in the child, which waits for calls once the value is on its way. The
    value here has a function in its place that has the call made there and returns what it gave, or raises RuntimeError. The
    child ends with that function; when it has ended by itself, every later call raises
    :class:`srbf_worker_helpers.PredictorGone`."""
    for stream in (sys.stdout, sys.stderr):   # nothing buffered here may be written twice, once by the child
        try:
            stream.flush()
        except Exception:  # noqa: BLE001
            pass
    read_fd, write_fd = os.pipe()
    asked_fd, ask_fd = os.pipe()       # the way back: the calls of ``predict``
    pid = os.fork()
    if pid == 0:   # the child: never returns
        status = 1
        try:
            os.setpgid(0, 0)   # a process group of its own, which everything it forks joins: see _kill_group
            os.close(read_fd)
            os.close(ask_fd)
            _die_with_parent()
            predict = None
            try:
                if last_step:
                    kwargs["begin"] = lambda: _write_payload(write_fd, ("last step", None), more=True)
                value = func(*args, **kwargs)
                if isinstance(value, dict) and callable(value.get("predict")):
                    predict = value.pop("predict")
                payload = ("ok", value)
            except BaseException:  # noqa: BLE001 - the parent reports it
                payload = ("error", traceback.format_exc(limit=12))
            _write_payload(write_fd, payload, more=predict is not None)
            for call in _open_requests(asked_fd) if predict is not None else ():
                try:
                    payload = ("ok", predict(*call))
                except Exception as exc:  # noqa: BLE001 - the parent raises it again
                    payload = ("error", "%s: %s" % (type(exc).__name__, exc))
                _write_payload(write_fd, payload, more=True)
            status = 0
        finally:
            for stream in (sys.stdout, sys.stderr):
                try:
                    stream.flush()
                except Exception:  # noqa: BLE001
                    pass
            os._exit(status)
    try:
        os.setpgid(pid, pid)   # here too, so the group exists before this process can kill it, whichever runs first
    except OSError:   # the child has already exited
        pass
    os.close(write_fd)
    os.close(asked_fd)
    answers = _answers(pid, read_fd, ask_fd, timeout)
    value, more = next(answers)
    if not more:
        return value

    def predict(*call):
        try:
            (kind, given), _ = answers.send(call)
        except StopIteration:
            raise PredictorGone("the fit's process ended in an earlier call") from None
        if kind == "error":
            raise RuntimeError("execute raised " + given)
        return given
    # a new dict: the generator keeps the first one, and it must not hold a function that holds the generator
    return {**value, "predict": predict}


def _answers(pid, read_fd, ask_fd, timeout):
    """What the fit's child ``pid`` sends, each with whether more can follow: the value within ``timeout`` seconds, then for
    every call handed to ``send`` what it gave (``("ok", values)`` or ``("error", reason)``). The child ends with this
    generator, and what it forked goes with a child that is killed."""
    deadline = None if timeout is None else time.monotonic() + float(timeout)
    exited, more, died, called = None, True, "without an answer", False
    late = "the fit process did not finish within %.0f s and was killed" % float(timeout or 0.0)
    try:
        while more:
            try:
                head = _read(read_fd, _SIZE.size, deadline)
                size, more = _SIZE.unpack(head) if len(head) == _SIZE.size else (0, False)
                data = _read(read_fd, size, deadline)
            except TimeoutError:
                raise RuntimeError(late) from None
            if not more or len(data) < size:
                _, exited = os.waitpid(pid, 0)
            if not head:
                raise FitProcessDied("the fit process died " + died, exited)
            if len(head) < _SIZE.size or len(data) < size:       # a child killed while it wrote its answer
                raise FitProcessDied("the fit process died while it wrote its answer", exited)
            kind, value = pickle.loads(data)
            if kind == "error" and not called:
                raise RuntimeError("the fit process failed:\n" + value)
            if kind == "last step":
                deadline, died = time.monotonic() + LAST_STEP_S, "in DSO's last step"
                late = "DSO's last step did not finish within %g s and was ended" % LAST_STEP_S
                continue
            call = yield ((kind, value) if called else value), more
            deadline, died, called = None, "in execute", True     # for the calls srbf's own limit holds
            if more:
                try:
                    _write_payload(ask_fd, call)
                except OSError:                                   # it has ended: the read says how
                    pass
    finally:
        os.close(read_fd)
        os.close(ask_fd)
        if exited is None:
            _kill_group(pid)
            os.waitpid(pid, 0)


def _cache_numba(cache_dir=None):
    """numba's on-disk cache for every jitted function DSO has loaded, in ``cache_dir`` (a new temporary directory,
    removed at exit, when None). Nothing is compiled here: the first child to call a function compiles and stores
    it, every later child loads it. Returns the directory, or None without numba."""
    try:
        from numba.core import config as numba_config
        from numba.core.dispatcher import Dispatcher
    except ImportError:
        return None
    if cache_dir is None:
        cache_dir = tempfile.mkdtemp(prefix="srbf-dso-numba-")
        atexit.register(shutil.rmtree, cache_dir, True)
    numba_config.CACHE_DIR = cache_dir
    seen = set()
    for name, module in list(sys.modules.items()):
        if not (name == "dso" or name.startswith("dso.")) or module is None:
            continue
        for value in list(vars(module).values()):
            if isinstance(value, Dispatcher) and id(value) not in seen:
                seen.add(id(value))
                value.enable_caching()
    return cache_dir


# ---------------------------------------------------------------------------------------------------------------
# the protocol

def load(options):
    arm = options.get("arm")
    if arm not in ARMS:
        raise ValueError("options.arm must be one of %s, got %r" % (", ".join(ARMS), arm))
    blas_threads = resolve_blas_threads(options.get("blas_threads"))
    if blas_threads is not None:
        set_blas_variables(blas_threads)   # before DSO loads scipy, TensorFlow and numba, which read them as they load
    modules = _require_dso()
    blas = set_blas_threads(blas_threads) if blas_threads is not None else blas_threads_in_use()
    patches = apply_patches(modules)
    numba_cache = _cache_numba()
    state = {"arm": arm, "n_samples": int(options.get("n_samples", 2_000_000)),
             "max_seconds": float(options.get("max_seconds", 86400.0)), "config": dict(options.get("config") or {}),
             "threads": resolve_threads(options.get("threads", 1)), "modules": modules, "patches": patches,
             "numba_cache": numba_cache, "blas_threads": blas_threads, "blas": blas}
    return state


def setup(state, options, *, warmup):
    """Before the clock: the throwaway fit (``options.warmup``), unless srbf's warm-up problem follows (``warmup``)."""
    if options.get("warmup", True) and not warmup:
        state["throwaway_fit_error"] = warmup_fit(state)


# A run small enough to take a second or two that still calls every compiled function of the real runs.
WARMUP = {"training": {"n_samples": 1, "batch_size": 20}, "gp_meld": {"population_size": 20, "generations": 2}}


def warmup_fit(state):
    """One small throwaway fit with the arm's configuration, outside any timed fit. It runs in a child like every fit,
    so it leaves the worker without TensorFlow or OpenMP threads, and it stores numba's compiled functions. Returns the
    error it reports, or None."""
    rng = np.random.RandomState(0)
    X = rng.uniform(1.0, 2.0, size=(32, 2))
    small = dict(state, config=merge(state["config"], WARMUP), max_seconds=float("inf"))
    out = fit_in_child(X, X[:, 0] * X[:, 1] + 1.0, x_val=[], variables=["a", "b"], meta={}, options={}, state=small)
    return out.get("error")


def _source_commit(dso_module):
    """The commit of an editable DSO checkout (<repo>/dso/dso/__init__.py), or None."""
    try:
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(dso_module.__file__))))
        with open(os.path.join(repo, ".git", "HEAD")) as f:
            head = f.read().strip()
        if head.startswith("ref: "):
            with open(os.path.join(repo, ".git", head[5:])) as f:
                head = f.read().strip()
        return head
    except Exception:  # noqa: BLE001
        return None


def info(state):
    out = {"worker": "dso", "arm": state["arm"], "patches": list(state["patches"]),
           "blas_threads": state.get("blas_threads"), "blas_threads_in_use": state.get("blas"),
           "blas_architecture": blas_architecture()}
    if "throwaway_fit_error" in state:
        out["throwaway_fit_error"] = state["throwaway_fit_error"]
    try:
        import tensorflow as tf
        out["tensorflow"] = tf.__version__
    except Exception:  # noqa: BLE001
        pass
    commit = _source_commit(state["modules"]["dso"])
    if commit:
        out["dso_commit"] = commit
    return out


def fit(x, y, *, x_val, variables, meta, options, state):
    """One fit, in a child process of its own. A child that died is this problem's error, with the exit code from which
    srbf records what the system says about the death."""
    try:
        return fit_in_child(x, y, x_val=x_val, variables=variables, meta=meta, options=options, state=state)
    except FitProcessDied as exc:
        return {"error": str(exc), "exit_code": exc.exit_code}


def fit_in_child(x, y, *, x_val, variables, meta, options, state):
    """:func:`fit_here` in a child process of its own (see "One process per fit" above)."""
    guard = float(state["max_seconds"])   # infinite for the warm-up
    return run_in_child(fit_here, x, y, x_val=x_val, variables=variables, meta=meta, options=options, state=state,
                        last_step=True, timeout=guard + FIT_TIMEOUT_MARGIN_S if np.isfinite(guard) else None)


def fit_here(x, y, *, x_val, variables, meta, options, state, begin=None):
    """One fit in this process (the child's side of :func:`fit_in_child`). ``begin`` is called before DSO's last step."""
    blas = blas_threads_in_use()   # what this fit's BLAS runs on, before it starts
    blas_kernels = blas_architecture()
    X = np.asarray(x, dtype=np.float64)
    Y = np.asarray(y, dtype=np.float64).ravel()
    names = list(variables)
    threads = state.get("threads", 1)
    config = build_config(state["arm"], X, Y, n_samples=state["n_samples"], overrides=state["config"],
                          threads=threads)
    modules = state["modules"]
    Program = modules["Program"]

    started = time.perf_counter()
    model = modules["DeepSymbolicOptimizer"](config)
    try:
        model.setup()
        trainer = model.trainer
        guard_hit = False
        while not trainer.done:
            trainer.run_one_step()   # without train_one_step's checkpoint ("The end of a run" above)
            if not trainer.done and time.perf_counter() - started > state["max_seconds"]:
                guard_hit = True
                break
        best = trainer.p_r_best
        # DSO's two curated sets, its hall of fame (its logger's ``hof``) and its front (``save_pareto_front``), are the
        # candidates: choosing them is part of what the method returns, so it is timed
        programs = list(Program.cache.values())
        chosen, failures = {}, {}
        for key, choose in (("hall_of_fame", hall_of_fame_programs), ("front", front_programs)):
            try:
                chosen[key] = choose(programs)
            except Exception as exc:  # noqa: BLE001 - the answer stands without it; the row says why
                failures[key + "_error"] = f"{type(exc).__name__}: {exc}"
        # the method holds its answer and candidates as its own programs: writing them out as text is not timed
        # (owner ruling 2026-12-06), nor is the bookkeeping below
        fit_time = time.perf_counter() - started
        expression = infix(best.traversal, names)
        written = {key: written_members(members, names) for key, members in chosen.items()}
        unwritten = {key + "_unwritten": sum(m["expression"] is None for m in members) for key, members in written.items()}
        hof, front = written.get("hall_of_fame"), written.get("front")
        candidates, candidate_sets = (None, None) if hof is None and front is None else candidate_union(hof, front)
        program_of = {member["expression"]: program for key in ("front", "hall_of_fame") if key in chosen
                      for program, member in reversed(list(zip(chosen[key], written[key])))}

        extra = {"arm": state["arm"], "n_samples": state["n_samples"], "threads": threads,
                 "blas_threads": state.get("blas_threads"), "blas_threads_in_use": blas,
                 "blas_architecture": blas_kernels, "nevals": int(trainer.nevals),
                 "iterations": int(trainer.iteration), "reward": float(best.r), "traversal": token_sequence(best.traversal, names),
                 "model_complexity": float(best.complexity), "model_length": len(best.traversal),
                 "early_stop": bool((best.evaluate or {}).get("success")), "guard_hit": guard_hit,
                 "unique_expressions": len(Program.cache)}
        nmse = (best.evaluate or {}).get("nmse_test")
        extra["nmse_train"] = None if nmse is None else float(nmse)
        values = best.execute(X)
        extra["string_deviation"] = string_deviation(expression, names, X, values)
        gp = getattr(model, "gp_controller", None)
        if gp is not None:
            log = list(gp.algorithm.logbook)
            extra["gp_offspring"] = int(sum(record["nevals"] for record in log))
            extra["gp_new_expressions"] = int(sum(record["uncached_size"] for record in log))
        if "poly" in config["task"]["function_set"]:
            degree = int(config["task"]["poly_optimizer_params"]["degree"])
            # DSO's least squares needs a row per monomial; with fewer rows LINEAR is the constant 1
            extra["linear_underdetermined"] = _comb(X.shape[1] + degree, degree) > X.shape[0]
            extra["linear_refused"] = ("fewer points than monomials" if extra["linear_underdetermined"] else
                                       linear_refused(modules["polyfit"], X, config["task"]["poly_optimizer_params"]))
        if hof is not None:
            extra["hall_of_fame"] = hof
        if front is not None:
            extra["front"] = front
            try:
                extra["front_ties"] = written_members(front_ties(programs, chosen["front"]), names)
            except Exception as exc:  # noqa: BLE001 - a record beside the front, which stands without it
                extra["front_ties_error"] = f"{type(exc).__name__}: {exc}"
        if candidates is not None:
            extra["candidate_sets"] = candidate_sets
        extra.update(unwritten)
        extra.update(failures)

        def predict(candidate, points):
            program = best if candidate is None else program_of[candidates[candidate]]
            return at_every_point(program.execute(points), points)

        if not guard_hit:   # DSO's own loop ends with this step; one that was cut off never comes to it
            if begin is not None:
                begin()
            began = time.perf_counter()
            model.finish()
            extra["last_step_s"] = time.perf_counter() - began
            fit_time += extra["last_step_s"]
        return {"expression": expression, "candidates": candidates, "fit_time": fit_time, "extra": extra,
                "predict": on_arrays(predict, lambda rows: np.asarray(rows, dtype=np.float64).reshape(-1, X.shape[1]))}
    finally:
        # Whatever the search raises, its processes and session go with it: a pool left behind outlives the fit, one per
        # failed problem, and its children keep the worker's socket open if the worker dies.
        close_pools(model)
        Program.clear_cache()
        sess = getattr(model, "sess", None)
        if sess is not None:
            sess.close()
        del model
        gc.collect()


def at_every_point(values, X):
    """``Program.execute``'s values, one for each row of ``X``. A program without inputs gives a single value. To DSO a
    polynomial that has lost all its terms is a column of zeros (``Polynomial.eval_poly``): the program's values are then a
    column as well, or, with other inputs, a table in which every row holds them all, as DSO's own reward reads it."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 2:
        values = values[0] if values.shape[1] == len(X) else values[:, 0]
    return np.full(len(X), values.ravel()[0]) if values.size == 1 else values


def linear_refused(polyfit, X, options):
    """Why DSO fits no polynomial on the inputs ``X``, in the words of its own check (``DSOLeastSquaresData``), or None when
    it does. DSO needs the Gram matrix of the monomials to be invertible where it limits their number; a column of two
    values, two equal columns or columns of very different sizes make it singular. LINEAR is then the constant 1 in every
    formula of the run."""
    regressor = options["regressor_params"]
    try:
        with np.errstate(all="ignore"):
            monomials = polyfit.PolyOptimizerData(X, int(options["degree"])).all_monomials_data
            polyfit.DSOLeastSquaresData(monomials, regressor["cutoff_p_value"] < 1.0 or regressor["n_max_terms"] is not None)
    except Exception as exc:  # noqa: BLE001 - DSO's fit catches everything here and takes the constant 1
        return f"{type(exc).__name__}: {exc}"
    return None


def close_pools(model):
    """DSO's reward pool (``model.pool``; its ``finish`` closes it, which a search that was cut off never reaches) and,
    when a config switches it on, GP-meld's evaluation pool (bound into ``gp_controller.toolbox.cmap``; DSO never
    closes it): stopped after the fit, so their processes do not outlive it."""
    gp = getattr(model, "gp_controller", None)
    cmap = getattr(getattr(gp, "toolbox", None), "cmap", None)
    for pool in (getattr(model, "pool", None), getattr(cmap, "__self__", None)):
        if pool is not None and hasattr(pool, "terminate") and hasattr(pool, "join"):
            pool.terminate()
            pool.join()


def _comb(n, k):
    """math.comb, which Python 3.7 lacks."""
    out = 1
    for i in range(k):
        out = out * (n - i) // (i + 1)
    return out
