"""The TiSR worker: TiSR (thermodynamics-informed symbolic regression) at its own defaults, returning its hall of fame.

Runs in the environment ``scripts/envs/build_tisr_env.sh`` builds: TiSR (Martinek, Frotscher, Richter and Herzog;
github.com/scoop-group/TiSR, Apache-2.0) at commit 9e628e6 of its main branch (2026-01-08), on Julia 1.12.7, with the
Julia packages of the environment's lock file, resolved from TiSR's own compatibility bounds; called through
juliacall. Imports juliacall and numpy only.

TiSR is an NSGA-II genetic programming search on islands that fits the constants of new expressions by
Levenberg-Marquardt (sometimes Nelder-Mead) and keeps a hall of fame: the Pareto front of fit error against
complexity. Every setting is TiSR's own default at the pinned commit: 20 islands of 50 expressions, at most 30 nodes,
residuals weighted by 1/|y|, constants fitted on half of the islands, recently seen expressions rejected with
probability 0.9, the hall of fame on (weighted squared error, weighted node count), one thread. srbf sets only what it
sets for every method:

* the operators: every operator of the families that cover the benchmarks (``srbf_worker_operators.py``, the one list,
  with the rule): ``+ - * / ^ rootn max min besselj bessely besseli besselk`` and ``neg inv abs exp log sin cos tan
  asin acos atan sinh cosh tanh erf erfc harmonic``. TiSR takes any Julia function as an operator; its evaluator guards
  log, sqrt, division and powers itself and stops the whole search when any other function throws, so the worker gives
  it ``asin acos`` as total functions (NaN outside their domain, as the benchmark evaluates them), ``neg`` as ``-x``,
  ``rootn`` with the benchmark's semantics (an integer index, NaN otherwise), and ``harmonic`` and the Bessel functions
  (order first) as ``srbf_worker_operators.JULIA_MODULE`` defines them, NaN where they have no real value;
* the derivatives those five need in TiSR's Levenberg-Marquardt fit, which differentiates with ForwardDiff: the exact
  ones in the argument, and a central difference in a Bessel function's order. ForwardDiff's own rule returns NaN for
  the order, and one NaN ends the fit of every constant of the expression; with the difference, an order that is a
  constant is fitted like any other constant;
* the budget, a count of generations (``n_gens``).

Output only: TiSR's progress printing and hall-of-fame display are off.

Every run spends its whole budget. TiSR's generational loop (src/main_loop.jl, "termination criteria") ends at the
first of four conditions, and the worker leaves only the count:

* ``n_gens`` generations done: the budget.
* ``t_lim`` seconds passed (TiSR's default 300 s): raised to ``time_guard``, a guard far above every rung of the
  ladders; ``hit_time_guard`` records a run it ended.
* ``callback`` returned true: TiSR's default callback never does, and a config cannot set another.
* the user typed ``q`` on standard input: srbf gives the worker none.

Within a generation each constant fit has its own limits, which end that fit and never the search, all at TiSR's
defaults: at most 10 Levenberg-Marquardt iterations (50 for Nelder-Mead), converged when 5 iterations improve the fit
by less than 1e-4 relative (``rel_f_tol_5_iter``), no time limit per fit (``fitting.t_lim`` infinite) and no early
stopping on held-out data (``early_stop_iter`` 0; a config cannot set it).

One answer per problem: TiSR has no rule of its own. Its search returns its hall of fame, its population, its progress
and why it stopped (src/main_loop.jl: ``return (hall_of_fame, population, prog_dict, stop_msg)``) and defines no single
model. Its README and example sort the hall of fame for the user to inspect (README: ``TiSR.convert_to_dataframe(
hall_of_fame, ops, sort_by=:max_are)``; example/example_main.jl: ``sort_by=:mare``), its export functions order their
tables by the fit objective (src/save_results.jl: ``sort_by=:ms_processed_e``), and its author's benchmark counts a run
as a success when any hall-of-fame member matches an acceptable form (FastSRB-paper-repo src/tisr.jl and FastSRB
example/TiSR.jl: the callback's loop over the hall of fame). So the worker returns the whole hall of fame as the
problem's ``candidates`` and picks none: srbf picks one only when the config sets ``selection`` (``{mode: mdl}``, the
shortest two-part code), and records the problem as failed otherwise. The record also
carries the hall of fame in ``hall_of_fame``, in TiSR's export order (lowest ``ms_processed_e`` first), each member with
its expression, TiSR's measures and its ``string_deviation``.

srbf passes no seed: Julia's generator starts from fresh entropy in every process. A seed would not make TiSR repeat
either: two fits of the same data from the same seed can return different halls of fame. TiSR picks parents by rank and
crowding (src/selection.jl, ``parent_selection``), and an expression that has not been through a population selection
yet, as all of an island's first ones, carries rank and crowding values that were never set (src/individual.jl,
``Individual(node::Node) = new(node)``), so the search reads whatever that memory held. TiSR is used as it is; the
worker does not patch it.

``options`` (from the config's ``model_adapter`` block):

* ``generations`` (int, 512): the budget, TiSR's ``n_gens``, the compute axis of the scaling sweeps. A generation
  breeds, fits and evaluates about 50 new expressions on each of the 20 islands.
* ``time_guard`` (float, 86,400): TiSR's ``t_lim`` in seconds, 24 hours, so that no fit is ended for being slow.
* ``warmup`` (bool, true): compile TiSR in :func:`setup`, before the clock, so that no problem's time contains it. TiSR
  evaluates a tree operator by operator, and its constant fit differentiates with one number type per number of
  constants (ForwardDiff, 1 to 12), so Julia compiles every operator once per number of constants, each when a search
  first meets it. Which ones a single search meets is chance: a warm-up search, srbf's warm-up problem included, would
  leave some of them to the timed fits, where compiling takes seconds. So ``compile_fits`` runs the constant fit once
  for every operator and every number of constants a tree can hold. A short search brings forward the steps TiSR takes
  only every 100 to 1,000 generations. Setup also exercises the Julia calls used to check the text of a formula and
  to predict with a valid member. It runs whether or not srbf's own warm-up problem follows (``runner.warmup``).
  Neither the number of variables nor the number of points is part of a type in TiSR.
* ``threads`` (int or ``"all"``, 1): the threads Julia starts with -- a resource, not a setting of the method. With
  more than one, the worker switches on TiSR's own parallelism (``multithreading``, off by default: the islands of a
  generation are bred and fitted in parallel, ``Threads.@threads`` in src/main_loop.jl), as TiSR documents it: Julia
  started with that many threads. ``"all"`` is every CPU the worker may run on. BLAS stays at one thread, so that the
  islands' threads do not each start a BLAS pool on the same cores.
* ``config`` (dict, none): TiSR settings that replace its defaults, for side experiments only, such as reproducing
  a published protocol; a config that sets it is ``harness_tuned``, and published results never set it. Keys:
  ``binops`` and ``unaops`` (lists of operator names, see ``OPERATORS``), and the sections ``data_split``,
  ``general``, ``measures``, ``selection``, ``fitting``, ``mutation`` and ``grammar``, each a map from a keyword of
  TiSR's ``<section>_params`` to a value. A string value is Julia source (``'[:ms_processed_e, :compl]'``); numbers
  and booleans keep their YAML type (write ``1800.0`` where TiSR expects a float). No stop can be set this way.
* ``config_by_problem`` (dict, none): per-problem values of settings that ``config`` sets (its value holds for the
  problems not listed), keyed by the problem's ``benchmark_eq_id``, numbers or booleans only; for the same side
  experiments. They are arguments of the one compiled constructor, so a problem's own value costs no compilation.

Each member is written from TiSR's expression tree in the benchmark's syntax and the names srbf handed over, every
constant at full precision (TiSR's own printer rounds to 15 digits), and its string is evaluated against TiSR's own
values of the member on the data (``string_deviation``, relative to the largest size of these values, or to 1 where that
is smaller). ``extra`` also records the
budget and the generations run, why TiSR stopped, the generation TiSR had reached at its progress
checkpoints (about every 5 s: ``progress``) and the worker's CPU time for the search (``cpu_seconds``; on a busy
machine it is closer than the wall clock to what an idle one takes); ``fit_time`` is TiSR's own time for the search and
for its values of the hall of fame on the data.

``predict`` is TiSR's ``eval_equation``: srbf scores what it gives, and picks the answer by its values on the data, which
come with the members (``candidate_values``). Where TiSR calls a formula not valid it has no values for it.
"""
import math
import os
import sys
import time

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # before numpy: one thread
    os.environ.setdefault(_variable, "1")

import numpy as np  # noqa: E402

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # srbf_worker_operators.py
import srbf_worker_operators as operators  # noqa: E402
from srbf_worker_helpers import on_arrays  # noqa: E402

COMMIT = "9e628e68ee0b0e05b3736b3f25321e502ea03d6f"   # TiSR main, 2026-01-08
#: The most input columns TiSR can be handed: it indexes variables with an ``Int8`` (``node_n_eval_n_utilities.jl:8,13``),
#: and its first draw of variable 128 raises ``InexactError`` (``genetic_ops.jl:18``). TiSR has no rule of its own for
#: wider data, so srbf hands it the first 127 columns and records the cut as srbf's (owner ruling 2026-12-06).
MAX_INPUTS = 127
TREE = "d7f805458ee067ff63405c655490de0870ac17fe"     # the git tree of COMMIT, as the environment's Manifest pins it
TISR_UUID = "e1088136-a916-4db6-8e31-3a049800401f"
JULIA_VERSION = "1.12.7"

BINARY_OPERATORS = tuple({"pow": "^"}.get(name, name) for name in operators.BINARY_OPERATORS)
UNARY_OPERATORS = operators.UNARY_OPERATORS

# Every operator the worker can hand TiSR: (arity, how the benchmark writes it). The Julia functions behind the names
# are Base's, except for those JULIA_OPERATORS defines. sqrt, pow2 and pow3 are not among the benchmark's operators;
# they are here for published protocols that use them (TiSR's paper), and are written in the benchmark's syntax.
OPERATORS = {name: (2, name + "({}, {})") for name in BINARY_OPERATORS}
OPERATORS.update({name: (1, name + "({})") for name in UNARY_OPERATORS + ("sqrt",)})
OPERATORS.update({
    "+": (2, "({} + {})"), "-": (2, "({} - {})"), "*": (2, "({}*{})"), "/": (2, "({}/{})"), "^": (2, "(({})**({}))"),
    "pow2": (1, "(({})**2)"), "pow3": (1, "(({})**3)"),
})

# TiSR's evaluator refuses log and sqrt below zero, division by zero and powers of negative bases before it calls
# them (eval_equation); a function that throws on any other argument would stop the whole search. The benchmark
# evaluates these in NumPy, which returns NaN outside the domain; so do these (TiSR then drops the expression, as it
# drops every expression that is not finite on the data). They take ForwardDiff's dual numbers, which TiSR's
# Levenberg-Marquardt step passes, and mixed argument types (a variable's column next to a fitted constant).
#
# harmonic and the Bessel functions come from srbf_worker_operators.JULIA_MODULE, which defines them on floats; here
# they get their values and derivatives on dual numbers. A partial derivative is computed only where the argument has
# one, so an order that is data costs nothing and its missing derivative reaches no fit.
JULIA_OPERATORS = r"""
using .SrbfOperators
import .SrbfOperators: harmonic, besselj, bessely, besseli, besselk
using TiSR.ForwardDiff: Dual, value, partials
const erf = SrbfOperators.SpecialFunctions.erf
const erfc = SrbfOperators.SpecialFunctions.erfc

harmonic(x::Dual{T}) where {T} =
    Dual{T}(harmonic(value(x)), partials(x) * SrbfOperators.SpecialFunctions.trigamma(value(x) + 1))

besselj_slope(n, x) = (besselj(n - 1, x) - besselj(n + 1, x)) / 2
bessely_slope(n, x) = (bessely(n - 1, x) - bessely(n + 1, x)) / 2
besseli_slope(n, x) = (besseli(n - 1, x) + besseli(n + 1, x)) / 2
besselk_slope(n, x) = -(besselk(n - 1, x) + besselk(n + 1, x)) / 2

function order_slope(bessel, n, x)
    h = cbrt(eps(Float64)) * max(1.0, abs(n))
    return (bessel(n + h, x) - bessel(n - h, x)) / ((n + h) - (n - h))
end

for (bessel, slope) in ((:besselj, :besselj_slope), (:bessely, :bessely_slope), (:besseli, :besseli_slope),
                        (:besselk, :besselk_slope))
    @eval function $bessel(n::Dual{T,V,N}, x::Dual{T,V,N}) where {T,V,N}
        a, b = value(n), value(x)
        change = zero(partials(x))
        iszero(partials(x)) || (change += partials(x) * $slope(a, b))
        iszero(partials(n)) || (change += partials(n) * order_slope($bessel, a, b))
        return Dual{T}($bessel(a, b), change)
    end
    @eval $bessel(n::Real, x::Real) = $bessel(promote(n, x)...)
end

neg(x) = -x
pow2(x) = x^2
pow3(x) = x^3
asin(x) = abs(x) <= one(x) ? Base.asin(x) : oftype(x, NaN)
acos(x) = abs(x) <= one(x) ? Base.acos(x) : oftype(x, NaN)
rootn(x::Real, n::Real) = _rootn(promote(x, n)...)
function _rootn(x::T, n::T) where {T}
    k = TiSR.ForwardDiff.value(n)
    (isfinite(k) && k == round(k) && k != 0 && abs(k) < 9.007199254740992e15) || return oftype(x, NaN)
    x >= zero(x) && return abs(x)^(one(T) / n)
    return isodd(round(Int64, abs(k))) ? -(abs(x)^(one(T) / n)) : oftype(x, NaN)
end
"""

JULIA_MODULE = r"""
module SrbfTiSR
using TiSR
using LinearAlgebra
using PythonCall
import Pkg

BLAS.set_num_threads(1)
%(functions)s
%(operators)s

tisr_tree() = string(Pkg.dependencies()[Base.UUID("%(uuid)s")].tree_hash)

function _tokens!(out, node)
    if node.ari == 2
        push!(out, "b" * string(node.ind)); _tokens!(out, node.lef); _tokens!(out, node.rig)
    elseif node.ari == 1
        push!(out, "u" * string(node.ind)); _tokens!(out, node.lef)
    elseif node.ari == 0
        push!(out, "v" * string(node.ind))
    else
        push!(out, "p" * repr(Float64(node.val)))
    end
    return out
end

# Compile the constant fits: every operator with 1 to 15 constants (the most a tree of TiSR's default 30 nodes holds),
# in trees of constants, and once with variables as operands, which reach the operators as views. A few iterations each,
# on whatever small data it is given. A fit that throws (a value outside an operator's domain) has compiled its code by
# then. Returns the numbers of fits run and of fits that threw.
function compile_fits(X, y, make, values...)
    data_matr = hcat(Matrix{Float64}(X), Vector{Float64}(y))
    ops, data = make(data_matr, 1, Inf, values...)
    N = TiSR.Node
    plus = findfirst(==(+), ops.binops)
    constants(k, total) = foldl((a, b) -> N(plus, a, b), [N(total / k) for _ in 1:k])
    trees = Any[]
    for k in 1:min(div(ops.grammar.max_compl + 1, 2), 24)
        for (i, op) in enumerate(ops.unaops)
            push!(trees, N(i, constants(k, op === acosh ? 1.5 : 0.5)))
        end
        for i in eachindex(ops.binops)          # 2.0 on the right: an index rootn takes
            push!(trees, N(i, k == 1 ? N(1) : constants(k - 1, 0.5), N(2.0)))
        end
    end
    plain = length(ops.unaops) + length(ops.binops)          # the trees with one constant
    shifted() = N(plus, N(1), N(0.5))
    append!(trees, [N(plus, N(i, N(1)), N(0.5)) for i in eachindex(ops.unaops)])
    append!(trees, [N(plus, N(i, l(), r()), N(0.5)) for i in eachindex(ops.binops)
                    for (l, r) in ((() -> N(1), () -> N(1)), (() -> N(1), shifted), (shifted, () -> N(1)))])
    failed = 0
    fit_one(tree, fitter) = try
        fitter(tree, TiSR.list_of_param_nodes(tree))
        TiSR.eval_equation(tree, data, ops)
    catch
        failed += 1
    end
    for (j, tree) in enumerate(trees)
        fit_one(tree, (node, params) -> TiSR.fitting_LM!(node, data, ops, params, 6))
        j <= plain && fit_one(tree, (node, params) -> TiSR.fitting_Optim!(node, data, ops, params, 6, TiSR.Optim.NelderMead()))
    end
    # TiSR shows the reasons when an island loses all its expressions, which few searches meet
    precompile(show, (typeof(stdout), MIME"text/plain", Dict{String, Int}))
    return length(trees), failed
end

# One search: the data matrix with y as its last column, TiSR's Options from `make` (with the problem's own values of
# any per-problem settings), the loop. The hall of fame comes back in TiSR's export order (convert_to_dict's
# default: sortperm by :ms_processed_e, which is stable), each member with TiSR's own values of it on the data.
# Compiled once for every `make`, so that the warm-up's constructor and the run's share it.
function run(X, y, @nospecialize(make), n_gens, t_lim, values...)
    data_matr = hcat(Matrix{Float64}(X), Vector{Float64}(y))
    started = time()
    ops, data = make(data_matr, n_gens, Float64(t_lim), values...)
    hall_of_fame, population, prog_dict, stop_msg = generational_loop(data, ops)
    seconds = time() - started
    order = sortperm([indiv.measures[:ms_processed_e] for indiv in hall_of_fame])
    started = time()             # srbf picks the answer by these values, so they are part of the time
    own = [TiSR.eval_equation(indiv.node, data, ops) for indiv in hall_of_fame[order]]
    seconds += time() - started
    members = Py[]
    for (indiv, (values, valid)) in zip(hall_of_fame[order], own)
        measures = Dict{String, Float64}(string(name) => Float64(value) for (name, value) in pairs(indiv.measures))
        push!(members, pydict(Dict("tokens" => pylist(_tokens!(String[], indiv.node)), "measures" => pydict(measures),
                                   "values" => pylist(Float64.(values)), "valid" => Bool(valid), "node" => pyjl(indiv.node))))
    end
    return pydict(Dict{String, Any}("members" => pylist(members), "options" => pyjl(ops), "seconds" => seconds,
                                    "stop" => stop_msg, "generations" => Int(prog_dict["generation"][end]),
                                    "progress" => pylist([pylist(Int.(prog_dict["generation"])),
                                                          pylist(Float64.(prog_dict["time"]))])))
end

# TiSR's own values of a formula at the rows of X. TiSR says beside them whether they are valid.
function evaluate(node, @nospecialize(ops), X)
    values, valid = TiSR.eval_equation(node, [Vector{Float64}(X[:, i]) for i in axes(X, 2)], ops)
    valid || error("TiSR's eval_equation says that the formula is not valid on these points")
    return Float64.(values)
end
end
"""

# TiSR's keyword sections, as ``config`` names them, and the function that builds each.
SECTIONS = {"data_split": "data_split_params", "general": "general_params", "measures": "measure_params",
            "selection": "selection_params", "fitting": "fitting_params", "mutation": "mutation_params",
            "grammar": "grammar_params"}
# What srbf sets in every run and a config cannot replace: the budget, the guard, the parallelism (from the threads
# option), no printing.
SET_BY_WORKER = {"n_gens": "n_gens", "t_lim": "t_lim", "multithreading": "false", "print_progress": "false",
                 "show_hall_of_fame": "false"}
# Settings that could end a search, or a fit, before its budget: left at TiSR's defaults, which never do.
NO_STOPS = {"general": ("callback",), "fitting": ("early_stop_iter",)}

# The budget if a config gives none (the top of the FastSRB ladder).
DEFAULT_GENERATIONS = 512
# The search a started worker runs once, after compile_fits, to compile the rest of TiSR outside any timing: long enough
# for the islands to fill and every mutation to occur, with the steps TiSR takes every 100 generations (the logs of seen
# expressions), 200 and 500 (migration) and 1,000 (an island's extinction) brought forward.
WARMUP_GENERATIONS = 30
WARMUP_INTERVALS = {"seen_merge_interval": 10, "seen_forget_interval": 10, "migration_interval": 10,
                    "hall_of_fame_migration_interval": 10, "island_extinction_interval": 20}


def _julia_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return {"inf": "Inf", "-inf": "-Inf"}.get(repr(value), "NaN")
        return repr(value)
    if isinstance(value, str):
        return value
    raise ValueError("a TiSR setting is a number, a boolean or a string of Julia source, not %r" % (value,))


def check_config(config):
    """The operator lists a config chooses (the benchmark's by default), after checking every key it sets."""
    unknown = sorted(set(config) - set(SECTIONS) - {"binops", "unaops"})
    if unknown:
        raise ValueError("config sets %s; it may set binops, unaops and %s" % (", ".join(unknown), ", ".join(SECTIONS)))
    for section, fn in SECTIONS.items():
        settings = config.get(section) or {}
        if not isinstance(settings, dict):
            raise ValueError("config.%s maps keywords of TiSR's %s to values" % (section, fn))
        fixed = sorted(set(settings) & set(SET_BY_WORKER)) if section == "general" else []
        if fixed:
            raise ValueError("config.general cannot set %s: the worker sets them (generations, time_guard)" % ", ".join(fixed))
        stops = sorted(set(settings) & set(NO_STOPS.get(section, ())))
        if stops:
            raise ValueError("config.%s cannot set %s: every run spends its whole budget" % (section, ", ".join(stops)))
        for value in settings.values():
            _julia_value(value)
    binops = tuple(config.get("binops", BINARY_OPERATORS))
    unaops = tuple(config.get("unaops", UNARY_OPERATORS))
    for names, arity in ((binops, 2), (unaops, 1)):
        wrong = [name for name in names if OPERATORS.get(name, (0,))[0] != arity]
        if wrong:
            raise ValueError("not %s operators the worker knows: %s" % ("binary" if arity == 2 else "unary", ", ".join(wrong)))
    for required in ("+", "*"):
        if required not in binops:
            raise ValueError("TiSR needs %s among the binary operators" % required)
    return binops, unaops


def per_problem_keys(config, config_by_problem):
    """The (section, keyword) pairs ``config_by_problem`` sets, each a number or a boolean that ``config`` also sets
    (its value for the problems not listed). They become arguments of the one compiled constructor, so a problem's
    own value costs no compilation."""
    keys = set()
    for problem, override in config_by_problem.items():
        for section, settings in override.items():
            if section not in SECTIONS or not isinstance(settings, dict):
                raise ValueError("config_by_problem.%s sets %r; it may set keywords of %s" % (problem, section, ", ".join(SECTIONS)))
            for key, value in settings.items():
                if isinstance(value, str) or not isinstance(value, (bool, int, float)):
                    raise ValueError("config_by_problem.%s.%s.%s is a number or a boolean, not %r" % (problem, section, key, value))
                if key not in (config.get(section) or {}):
                    raise ValueError("config_by_problem sets %s.%s, which config does not set: give config the value for the "
                                     "problems not listed" % (section, key))
                keys.add((section, key))
    return sorted(keys)


def problem_values(config, config_by_problem, keys, problem):
    """A problem's values of the per-problem keys, in the order of ``keys``."""
    override = config_by_problem.get(problem) or {}
    return [(override.get(section) or {}).get(key, config[section][key]) for section, key in keys]


def options_source(config, keys=(), threads=1):
    """Julia source of ``(data_matr, n_gens, t_lim, p1, p2, ...) -> Options(...)`` for a config, evaluated in
    SrbfTiSR; ``p1, p2, ...`` stand for the per-problem ``keys``. With more than one thread TiSR's ``multithreading``
    is on."""
    binops, unaops = check_config(config)
    arguments = {key: "p%d" % (i + 1) for i, key in enumerate(keys)}
    fixed = dict(SET_BY_WORKER, multithreading="true" if int(threads) > 1 else "false")
    sections = []
    for section, fn in SECTIONS.items():
        settings = dict(config.get(section) or {})
        words = ["%s = %s" % (key, arguments.get((section, key)) or _julia_value(value)) for key, value in settings.items()]
        if section == "general":
            words = ["%s = %s" % item for item in fixed.items()] + words
        sections.append("%s = %s(; %s)" % (section, fn, ", ".join(words)))
    return ("(data_matr, n_gens, t_lim%s) -> Options(data_matr; binops = (%s,), unaops = (%s,), %s)"
            % ("".join(", " + arguments[key] for key in keys), ", ".join(binops), ", ".join(unaops), ", ".join(sections)))


# -- writing TiSR's tree in the benchmark's syntax ----------------------------------------------------------------

def _number(text):
    value = float(text)   # Julia's repr of a Float64 is its shortest exact decimal, which Python reads to the same double
    if not math.isfinite(value):
        raise ValueError("TiSR's expression holds a non-finite constant %s" % text)
    out = repr(value)
    return "(%s)" % out if out.startswith("-") else out


def infix(tokens, names, binops, unaops):
    """TiSR's tree (the prefix tokens SrbfTiSR._tokens! writes) as an infix string in the benchmark's syntax."""
    position = [0]

    def walk():
        if position[0] >= len(tokens):
            raise ValueError("TiSR's tree ends early: %r" % (tokens,))
        token = tokens[position[0]]
        position[0] += 1
        kind, body = token[0], token[1:]
        if kind == "p":
            return _number(body)
        if kind == "v":
            index = int(body) - 1
            if not 0 <= index < len(names):
                raise ValueError("TiSR's expression uses v%s, but the problem has %d variables" % (body, len(names)))
            return names[index]
        if kind == "u":
            argument = walk()
            return OPERATORS[unaops[int(body) - 1]][1].format(argument)
        if kind == "b":
            left = walk()
            right = walk()
            return OPERATORS[binops[int(body) - 1]][1].format(left, right)
        raise ValueError("unknown token %r in TiSR's tree" % token)

    out = walk()
    if position[0] != len(tokens):
        raise ValueError("trailing tokens in TiSR's tree: %r" % (tokens,))
    return out


def _rootn(x, n):
    """The benchmark's rootn (simplipy.operators.rootn): odd integer index signed, even principal, else NaN."""
    x = np.asarray(x, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    k = np.where((n == np.floor(n)) & np.isfinite(n) & (n != 0), np.abs(n), np.nan)
    magnitude = np.abs(x) ** (1.0 / k)
    root = np.where(np.mod(k, 2) == 1, np.where(x < 0, -magnitude, magnitude), np.where(x < 0, np.nan, magnitude))
    root = np.where(k == 1, x, root)
    return np.where(np.isnan(k), np.nan, np.where(n < 0, 1.0 / root, root))


_NAMESPACE = {"neg": np.negative, "abs": np.abs, "inv": lambda a: 1.0 / a, "sin": np.sin, "cos": np.cos, "tan": np.tan,
              "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "sinh": np.sinh, "cosh": np.cosh,
              "tanh": np.tanh, "exp": np.exp, "log": np.log, "sqrt": np.sqrt, "rootn": _rootn, "max": np.maximum,
              "min": np.minimum}
# The operators NumPy lacks: string_deviation evaluates them with the Julia functions (load, state["functions"]).
JULIA_ONLY = ("erf", "erfc") + operators.JULIA_OPERATORS


def string_deviation(expression, names, X, reference, functions):
    """The largest deviation of the written expression from TiSR's own values on X, relative to the largest size of
    these values, or to 1 where that is smaller; None when it cannot be evaluated here (a variable name that is no Python
    identifier, say). ``functions`` are the operators NumPy lacks (:data:`JULIA_ONLY`)."""
    try:
        namespace = {**_NAMESPACE, **functions}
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


# -- Julia ----------------------------------------------------------------------------------------------------------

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


def julia_environment(prefix=None, threads=1):
    """Point juliacall at the Julia, project and depot inside this interpreter's environment, when it has them
    (the layout scripts/envs/build_tisr_env.sh builds): offline, ``threads`` threads, no conda. Returns the project."""
    prefix = prefix or sys.prefix
    project = os.path.join(prefix, "julia_env")
    julia = os.path.join(prefix, "julia-" + JULIA_VERSION, "bin", "julia")
    if not (os.path.isfile(os.path.join(project, "Manifest.toml")) and os.path.isfile(julia)):
        return None
    os.environ.update({
        "JULIA_DEPOT_PATH": os.path.join(prefix, "julia_depot"),
        "PYTHON_JULIAPKG_PROJECT": project,
        "PYTHON_JULIAPKG_EXE": julia,
        "PYTHON_JULIAPKG_OFFLINE": "yes",
        "PYTHON_JULIACALL_THREADS": str(int(threads)),
        "JULIA_NUM_THREADS": str(int(threads)),
        "JULIA_CONDAPKG_BACKEND": "Null",
    })
    if int(threads) > 1:
        # juliacall's advice for a multithreaded Julia: let Julia handle the signals, or its threads can crash the
        # interpreter (PySR sets the same)
        os.environ["PYTHON_JULIACALL_HANDLE_SIGNALS"] = "yes"
    return project


def _require_julia(threads=1):
    julia_environment(threads=threads)
    try:
        from juliacall import Main as jl
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("juliacall and TiSR are required in the worker's environment: build it with "
                          "scripts/envs/build_tisr_env.sh") from exc
    jl.seval("import TiSR")
    jl.seval(JULIA_MODULE % {"functions": operators.JULIA_MODULE, "operators": JULIA_OPERATORS, "uuid": TISR_UUID})
    return jl


def load(options):
    state = {"generations": int(options.get("generations", DEFAULT_GENERATIONS)),
             "time_guard": float(options.get("time_guard", 86400.0)), "config": dict(options.get("config") or {}),
             "config_by_problem": {str(k): dict(v) for k, v in (options.get("config_by_problem") or {}).items()},
             "threads": resolve_threads(options.get("threads", 1))}
    if state["generations"] < 1:
        raise ValueError("generations must be at least 1, got %r" % state["generations"])
    state["binops"], state["unaops"] = check_config(state["config"])      # a bad option fails at start, not per problem
    state["keys"] = per_problem_keys(state["config"], state["config_by_problem"])
    jl = _require_julia(state["threads"])
    tree = str(jl.SrbfTiSR.tisr_tree())
    if tree != TREE:
        raise RuntimeError("the environment's TiSR is tree %s, not %s (commit %s); rebuild it with "
                           "scripts/envs/build_tisr_env.sh" % (tree, TREE, COMMIT))
    if int(jl.seval("Threads.nthreads()")) != state["threads"]:
        raise RuntimeError("Julia started with %d threads, not %d: juliacall was imported before the worker set "
                           "its threads" % (int(jl.seval("Threads.nthreads()")), state["threads"]))
    state.update(jl=jl, run=jl.SrbfTiSR.run, julia=str(jl.seval("string(VERSION)")),
                 functions={name: operators.julia_function(jl, "SrbfTiSR." + name) for name in JULIA_ONLY},
                 make=_make(jl, state["config"], state["keys"], state["threads"]))
    return state


def _make(jl, config, keys, threads):
    """The Julia function that builds TiSR's Options for a config (:func:`options_source`)."""
    return jl.seval("source -> SrbfTiSR.eval(Meta.parse(source))")(options_source(config, keys, threads))


def setup(state, options):
    """Before the clock: compile TiSR (``options.warmup``), also when srbf's warm-up problem follows: that problem is one
    search, which leaves operators and numbers of constants uncompiled that it did not happen to meet."""
    if bool(options.get("warmup", True)):
        state["throwaway_fit_error"] = warmup_fit(state)


def warmup_fit(state):
    """Compile the constant fits, the search and the calls from Python on synthetic data before timing starts.
    Return the error the throwaway search reports, or None."""
    rng = np.random.RandomState(0)
    X = rng.uniform(1.0, 2.0, size=(64, 2))
    y = X[:, 0] * X[:, 1] + 1.0
    values = problem_values(state["config"], state["config_by_problem"], state["keys"], None)
    state["jl"].SrbfTiSR.compile_fits(X, y, state["make"], *values)
    # string_deviation calls Julia on whole columns. The throwaway search may return no formula using a given operator.
    for name, function in state["functions"].items():
        arity = OPERATORS[name][0]
        function(*X.T[:arity])
    config = dict(state["config"], general=dict(state["config"].get("general") or {}, **WARMUP_INTERVALS))
    small = dict(state, generations=WARMUP_GENERATIONS, make=_make(state["jl"], config, state["keys"], state["threads"]))
    out = fit(X, y, x_val=[], variables=["a", "b"], meta={}, options={}, state=small)
    # The first prediction also compiles the call from Python to SrbfTiSR.evaluate.
    for k, own in enumerate(out.get("candidate_values", ())):
        if own is not None:
            out["predict"](k, X.tolist())
            break
    return out.get("error")


def info(state):
    out = {"worker": "tisr", "tisr_commit": COMMIT, "julia": state.get("julia"), "threads": state.get("threads")}
    if "throwaway_fit_error" in state:
        out["throwaway_fit_error"] = state["throwaway_fit_error"]
    try:
        from importlib.metadata import version as _version
        out["juliacall"] = _version("juliacall")
    except Exception:  # noqa: BLE001
        pass
    return out


def fit(x, y, *, x_val, variables, meta, options, state):
    X = np.asarray(x, dtype=np.float64)
    names = list(variables)
    cut = {}
    if X.ndim == 2 and X.shape[1] > MAX_INPUTS:
        X, names = X[:, :MAX_INPUTS], names[:MAX_INPUTS]
        cut = {"inputs_used": list(range(MAX_INPUTS)), "inputs_cut_by": "srbf"}
    X = np.ascontiguousarray(X)
    Y = np.ascontiguousarray(np.asarray(y, dtype=np.float64).ravel())
    values = problem_values(state["config"], state["config_by_problem"], state["keys"], str((meta or {}).get("benchmark_eq_id")))
    extra = {"generations": state["generations"], "threads": state.get("threads", 1), **cut}
    if state["keys"]:
        extra["problem_settings"] = {"%s.%s" % key: value for key, value in zip(state["keys"], values)}

    cpu = time.process_time()
    report = state["run"](X, Y, state["make"], state["generations"], state["time_guard"], *values)
    extra["cpu_seconds"] = time.process_time() - cpu
    members = list(report["members"])
    extra.update(generations_run=int(report["generations"]), stop=str(report["stop"]),
                 hit_time_guard=str(report["stop"]) == "reached time limit")
    generations, seconds = (list(part) for part in report["progress"])
    extra["progress"] = {"generation": [int(g) for g in generations], "seconds": [float(t) for t in seconds]}
    if not members:
        return {"error": "TiSR's hall of fame is empty", "fit_time": float(report["seconds"]), "extra": extra}

    hall_of_fame, candidates, nodes, own = [], [], [], []
    for member in members:
        entry = {key: float(value) for key, value in member["measures"].items()}
        try:
            entry["expression"] = infix([str(t) for t in member["tokens"]], names, state["binops"], state["unaops"])
            entry["string_deviation"] = string_deviation(entry["expression"], names, X,
                                                         np.asarray(list(member["values"]), dtype=np.float64),
                                                         state["functions"])
        except ValueError as exc:
            entry["expression"] = None
            entry["error"] = str(exc)
        hall_of_fame.append(entry)
        if entry["expression"]:
            candidates.append(entry["expression"])
            nodes.append(member["node"])
            own.append([float(v) for v in member["values"]] if member["valid"] else None)
    extra["hall_of_fame"] = hall_of_fame
    if not candidates:
        return {"error": "no hall-of-fame member could be written in the benchmark's syntax",
                "fit_time": float(report["seconds"]), "extra": extra}
    ops, width = report["options"], X.shape[1]
    # the time: TiSR's Options, its loop and its values of the members, not the conversion to Python or the checks above
    return {"candidates": candidates, "candidate_values": own, "fit_time": float(report["seconds"]), "extra": extra,
            "predict": on_arrays(lambda k, points: np.asarray(state["jl"].SrbfTiSR.evaluate(nodes[k], ops, points)),
                                 lambda rows: np.ascontiguousarray(np.asarray(rows, dtype=np.float64)[:, :width]))}
