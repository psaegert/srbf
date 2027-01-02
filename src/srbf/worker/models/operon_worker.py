"""The Operon worker: pyoperon's SymbolicRegressor in its first author's benchmark configuration.

Runs in whichever interpreter has ``pyoperon`` (0.6.1) and scikit-learn; imports those and numpy only.

The configuration is the one Operon's first author committed for running it as a benchmark baseline (his
SRBench 2024/25 submission) without its Optuna layer: NSGA-II on (R², length), one Levenberg-Marquardt step per
individual, population 1000, maximum length 50 and depth 10, and the final model chosen from the Pareto front by
minimum description length, with the noise level taken from a random forest's in-sample error as in his wrapper.
srbf sets only what it sets for every method: the operators (those of the families that cover the benchmarks, as far
as Operon has them) and the budget, a count of evaluations. See docs/models.md.

``options`` (from the config's ``model_adapter`` block):

* ``max_evaluations`` (int, 1,000,000): the budget, the compute axis of the scaling sweeps. Operon counts every
  fitness, residual and Jacobian evaluation, including those of the local search.
* ``threads`` (int or ``"all"``, 1): the threads the search and its noise estimate run on -- a resource, not a
  search setting, so it leaves the configuration's provenance alone. 1 is the author's and pyoperon's own default;
  ``"all"`` is every CPU this process may run on (the benchmark's runs, owner 2026-09-30: every method gets the whole
  reference machine). With more than one thread the evaluation budget is counted in parallel.
* ``config`` (dict, none): settings that replace the author configuration's, ``allowed_symbols`` included. For
  side experiments only, such as reproducing a published configuration; a config that sets it is
  ``harness_tuned``, and published results never set it.

Operon searches in float32 and always wraps its model in a fitted scale and offset (``a * f(x) + b``) with a weight
on every variable; the returned string writes those float32 constants with 40 decimals, which is every digit of the
ones of about 1e-31 and larger. ``predict`` is the fitted regressor's own for the answer and its ``evaluate_model``, which
``predict`` calls, for each member of the front. Both give float32 numbers, which srbf scores. Operon ends the whole process
on a tree it cannot evaluate, so the calls are made in a copy of it (``predict_in_fork``).

The answer is the model Operon picks from its Pareto front (``model_``); the whole front (``pareto_front_``) is
returned as ``candidates``, each member written like the answer, which srbf judges and stores. ``extra["front"]``
keeps the front with Operon's own measures.

``fit_time`` is the noise estimate and Operon's fit, which ends with the front and its measures (pyoperon writes each
member at six digits inside its fit; that stays timed). Writing the answer and the front with 40 decimals in srbf's
names comes after the clock.
"""
import os
import sys
import time

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # srbf_worker_helpers.py
from srbf_worker_helpers import on_arrays  # noqa: E402

# Operon's list of built-in operators, cut to the families that cover the benchmarks (srbf_worker_operators.FAMILIES).
# rootn is there for n = 2 and 3, as sqrt and cbrt (with rootn's semantics: principal square root, signed cube root).
# Left out: ceil and floor (rounding, a family the benchmarks do not need) and the protected variants (aq, powabs,
# sqrtabs, logabs), which stand beside the plain operator. Operon has no node for other roots, erf, erfc, harmonic or the
# Bessel functions, and none can be registered from Python. square is a power and log1p, log(x + 1), a logarithm.
#
# fmin and fmax stay together: pyoperon 0.6.1 binds the two names crosswise (NodeType.Fmin is Operon's maximum), so one
# alone would allow the other. The strings are right: a node is printed as the function it computes.
ALLOWED_SYMBOLS = ("add,sub,mul,div,pow,abs,sin,cos,tan,asin,acos,atan,sinh,cosh,tanh,exp,log,sqrt,cbrt,fmin,fmax,"
                   "square,log1p,constant,variable")

# The first author's benchmark configuration (SRBench 2024/25 submission, cavalab/srbench srbench_2025,
# experiment/methods/operon/regressor.py, minus Optuna; max_length at 50, its library default and the top of
# his search range). What it does not name, such as the crossover and mutation probabilities, is pyoperon's default, which
# the environment's pinned version holds in place (scripts/envs/operon-requirements.txt).
AUTHOR_CONFIG = {
    "objectives": ["r2", "length"],
    "optimizer": "lm",
    "optimizer_iterations": 1,
    "local_search_probability": 1.0,
    "lamarckian_probability": 1.0,
    "offspring_generator": "basic",
    "reinserter": "keep-best",
    "female_selector": "tournament",
    "male_selector": "tournament",
    "tournament_size": 5,
    "epsilon": 1e-5,
    "population_size": 1000,
    "pool_size": None,
    "brood_size": 5,
    "max_length": 50,
    "max_depth": 10,
    "initialization_method": "btc",
    "generations": 1000,
    "model_selection_criterion": "minimum_description_length",
    "add_model_scale_term": True,
    "add_model_intercept_term": True,
    "n_threads": 1,      # the author's default; the `threads` option (a resource) replaces it
    "max_time": 86400,   # 24 hours, where Operon returns its best models so far. The author's own configurations for
                         # SRBench set 86,400 s (2021) and 300 s per search (2024). The budget is the count; a search
                         # that ends before the limit is the search without one
}


def generation_limit(max_evaluations, config=None):
    """The generation limit a search runs with: the author's 1,000, raised where the budget could reach it.

    The author's budget is the evaluation count (his library's, CLI's and SRBench submissions' 10^6); his generation
    limit is a backstop, set "just large enough since we have an evaluation budget" (his SRBench 2021 configuration).
    At 10^6 evaluations a search runs about 200 generations, so the limit never binds there. srbf's ladder goes on to
    about 100 s per problem, far past his budget, where 1,000 generations would end every search first and the larger
    budget would buy nothing. Each generation evaluates at least its pool of offspring (pool_size, or population_size
    when it is None) once, so a search runs out of evaluations before ceil(max_evaluations / pool) + 1 generations:
    at that limit the evaluation count stays the only budget, as the author intends. A config that sets
    `generations` itself keeps it."""
    params = {**AUTHOR_CONFIG, **(config or {})}
    if "generations" in (config or {}):
        return int(params["generations"])
    pool = int(params.get("pool_size") or params["population_size"])
    return max(int(AUTHOR_CONFIG["generations"]), -(-int(max_evaluations) // pool) + 1)


def _require_operon():
    try:
        from pyoperon.sklearn import SymbolicRegressor
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("pyoperon is required in the worker's environment: pip install pyoperon==0.6.1 scikit-learn") from exc
    return SymbolicRegressor


def _require_forest():
    from sklearn.ensemble import RandomForestRegressor

    return RandomForestRegressor


def noise_level(x, y, n_jobs=1):
    """The author's noise estimate for MDL: the in-sample RMSE of a random forest on the training data
    (``compute_sigma`` in his wrapper, unseeded as there). ``n_jobs`` only spreads the trees over threads."""
    forest = _require_forest()(n_jobs=int(n_jobs)).fit(x, y)
    return float(np.sqrt(np.mean((y - forest.predict(x)) ** 2)))


def rootn_spelling(expression):
    """Rewrite Operon's ``cbrt(A)`` as the benchmark's ``rootn(A, 3)`` (signed cube root in both)."""
    while True:
        start = expression.rfind("cbrt(")   # the rightmost call holds no other cbrt in its argument
        if start < 0:
            return expression
        depth, i = 0, start + len("cbrt")
        for i in range(start + len("cbrt"), len(expression)):
            depth += {"(": 1, ")": -1}.get(expression[i], 0)
            if depth == 0:
                break
        if depth != 0:
            raise ValueError(f"unbalanced parentheses in {expression!r}")
        argument = expression[start + len("cbrt("):i]
        expression = f"{expression[:start]}rootn({argument}, 3){expression[i + 1:]}"


def resolve_threads(value):
    """The ``threads`` option as a count: an int >= 1, or ``"all"`` = the CPUs this process may run on."""
    if value == "all":
        try:
            return len(os.sched_getaffinity(0))
        except AttributeError:   # no affinity call on this platform
            return os.cpu_count() or 1
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"threads must be an int >= 1 or 'all', got {value!r}")
    return value


def create_model(*, max_evaluations, uncertainty, config=None, threads=1):
    SymbolicRegressor = _require_operon()
    params = {**AUTHOR_CONFIG, "allowed_symbols": ALLOWED_SYMBOLS, "n_threads": int(threads), **(config or {})}
    params["generations"] = generation_limit(max_evaluations, config)
    return SymbolicRegressor(**params, max_evaluations=int(max_evaluations), uncertainty=[float(uncertainty)])


def load(options):
    """The run's settings. pyoperon and scikit-learn's forest are imported here, before any fit's clock."""
    _require_operon()
    _require_forest()
    return {"max_evaluations": int(options.get("max_evaluations", 1_000_000)),
            "threads": resolve_threads(options.get("threads", 1)),
            "config": dict(options.get("config") or {})}


def info(state):
    try:
        from importlib.metadata import version as _version
        version = _version("pyoperon")   # pyoperon has no __version__
    except Exception:  # noqa: BLE001
        version = "?"
    return {"worker": "operon", "pyoperon": version}


def fit(x, y, *, x_val, variables, meta, options, state):
    X = np.asarray(x, dtype=float)
    Y = np.asarray(y, dtype=float).ravel()
    threads = state.get("threads", 1)
    started = time.perf_counter()
    sigma = noise_level(X, Y, n_jobs=threads)
    model = create_model(max_evaluations=state["max_evaluations"], uncertainty=sigma,
                         config=state.get("config"), threads=threads)
    model.fit(X, Y)
    fit_time = time.perf_counter() - started   # the noise estimate and the search; writing the models as text is not timed
    names = list(variables)
    expression = rootn_spelling(model.get_model_string(model.model_, 40, names))
    extra = {"sigma": sigma, "max_evaluations": state["max_evaluations"], "threads": threads}
    stats = dict(getattr(model, "stats_", {}) or {})
    for key in ("generations", "evaluation_count", "residual_evaluations", "jacobian_evaluations", "model_length",
                "model_complexity"):
        if key in stats:
            extra[key] = int(stats[key])
    extra["generation_limit"] = generation_limit(state["max_evaluations"], state.get("config"))
    extra["hit_generation_cap"] = bool(extra.get("generations", 0) >= extra["generation_limit"])
    candidates = None
    try:
        extra["front"] = [
            {"expression": rootn_spelling(model.get_model_string(m["tree"], 40, names)), "length": int(m["length"]),
             "complexity": int(m["complexity"]), "mean_squared_error": float(m["mean_squared_error"]),
             "minimum_description_length": float(m["minimum_description_length"]),
             "bayesian_information_criterion": float(m["bayesian_information_criterion"]),
             "akaike_information_criterion": float(m["akaike_information_criterion"])}
            for m in model.pareto_front_]
        candidates = [member["expression"] for member in extra["front"]]
    except Exception:  # noqa: BLE001 - persistence is best-effort
        pass

    def predict(candidate, points):
        if candidate is None:
            return model.predict(points)
        return model.evaluate_model(model.pareto_front_[candidate]["tree"], points)

    return {"expression": expression, "candidates": candidates, "fit_time": fit_time, "extra": extra, "predict_in_fork": True,
            "predict": on_arrays(predict, lambda rows: np.asarray(rows, dtype=float).reshape(-1, X.shape[1]))}
