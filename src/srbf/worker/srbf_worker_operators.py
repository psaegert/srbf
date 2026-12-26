"""The operators srbf gives a method that lets its user choose them, and the Julia functions behind those Julia lacks.

The one source of the operator sets. A worker imports it inside its own interpreter: standard library only, no srbf
(:func:`julia_function`, for the workers in Julia, also needs numpy).

The rule (docs/models.md, "The operators a method searches over"): a method whose operators are fixed uses exactly
those; a method that takes any operator gets every operator of the families that cover the benchmarks; a method with a
list of built-in ones to choose from gets those of the covering families that are on its list. A family covers the
benchmarks when at least one formula of the suite, as its catalog writes it, uses one of its operators. :data:`FAMILIES`
groups every operator of the judge's SimpliPy engine, in the engine's names, and :data:`NOT_COVERING` names the families
no formula uses; docs/models.md gives the number of problems for each. :data:`UNARY_OPERATORS` and
:data:`BINARY_OPERATORS` are the operators of the covering families.

:data:`JULIA_MODULE` is for the methods in Julia. It defines what neither Julia nor SpecialFunctions.jl has as the
benchmark defines it, as functions that never throw: ``harmonic(x)``, accurate at small arguments too, and the Bessel
functions ``besselj(n, x)``, ``bessely(n, x)``, ``besseli(n, x)`` and ``besselk(n, x)``, order first, at any real order.
"""

#: Every operator of the judge's engine by family, in the engine's names (``pow`` is ``^``).
FAMILIES = {
    "arithmetic": ("+", "-", "*", "/", "neg", "inv"),
    "powers and roots": ("pow", "rootn"),
    "absolute value": ("abs",),
    "exponential and logarithm": ("exp", "log"),
    "trigonometric": ("sin", "cos", "tan"),
    "inverse trigonometric": ("asin", "acos", "atan"),
    "hyperbolic": ("sinh", "cosh", "tanh"),
    "inverse hyperbolic": ("asinh", "acosh", "atanh"),
    "rounding": ("floor", "ceil"),
    "maximum and minimum": ("max", "min"),
    "modulo": ("mod",),
    "two-argument arctangent": ("atan2",),
    "error function": ("erf", "erfc"),
    "harmonic number": ("harmonic",),
    "Bessel": ("besselj", "bessely", "besseli", "besselk"),
}
#: The families no formula of the suite uses: their operators are given to no method that lets srbf choose.
NOT_COVERING = ("inverse hyperbolic", "rounding", "maximum and minimum", "modulo", "two-argument arctangent")

_BINARY = {"+", "-", "*", "/", "pow", "rootn", "max", "min", "mod", "atan2", "besselj", "bessely", "besseli", "besselk"}
_COVERING = tuple(operator for family, operators in FAMILIES.items() if family not in NOT_COVERING for operator in operators)
#: The operators of the covering families with one argument, and with two.
UNARY_OPERATORS = tuple(operator for operator in _COVERING if operator not in _BINARY)
BINARY_OPERATORS = tuple(operator for operator in _COVERING if operator in _BINARY)

#: The operators :data:`JULIA_MODULE` defines.
JULIA_OPERATORS = ("harmonic", "besselj", "bessely", "besseli", "besselk")

# The benchmark evaluates the Bessel functions with SciPy, and SciPy computes J, Y and K with the AMOS library (its I is
# another algorithm, Temme's, with the same values within rounding). AMOS is also what SpecialFunctions.jl calls, but
# SpecialFunctions.jl throws where AMOS reports an error and where the value is complex, and an exception ends the search
# of either method in Julia. So the module calls AMOS itself, from the library SpecialFunctions.jl loads, and gives each
# case a value: NaN where the function has no real value (Y and K at x < 0; J and I at x < 0 unless the order is an
# integer), an infinity where the value passes the doubles, as SciPy does. Two far corners differ from SciPy, which has
# second methods there: J and Y at an argument or order above 1e9, and I at an order above 1e9, are NaN here; and I
# passes to infinity at 4e302 already (order 0: x = 701, SciPy's 714).
JULIA_MODULE = r"""
module SrbfOperators
export harmonic, besselj, bessely, besseli, besselk

const SpecialFunctions = Base.require(Base.PkgId(Base.UUID("276daf66-3868-5448-9aa4-cd146d93841b"), "SpecialFunctions"))
const AMOS = SpecialFunctions.libopenspecfun

# -- the harmonic number, digamma(x + 1) + euler_gamma

# The coefficients of H(x) = x/(1 + x) + sum over k >= 2 of (-1)^k (zeta(k) - 1) x^(k - 1)
const SERIES = ntuple(i -> (-1.0)^(i + 1) * (SpecialFunctions.zeta(i + 1.0) - 1.0), 30)

function harmonic(x::Float64)
    x < 0 && (isinf(x) || isinteger(x)) && return NaN
    abs(x) <= 0.5 && return x / (1.0 + x) + x * evalpoly(x, SERIES)   # the sum with digamma loses its digits near 0
    return SpecialFunctions.digamma(x + 1.0) + Float64(MathConstants.eulergamma)
end

# -- the Bessel functions

# AMOS at a real argument and an order >= 0: the value, an infinity where it passes the doubles (error code 2), and NaN
# where AMOS has none (every other code but 3, a value at reduced accuracy).
amos(value, code, overflow) = code == 0 || code == 3 ? value : code == 2 ? overflow : NaN

for (name, routine, overflow) in ((:amos_j, "zbesj_", NaN), (:amos_i, "zbesi_", Inf), (:amos_k, "zbesk_", Inf))
    @eval function $name(order::Float64, x::Float64)
        re, im, underflows, code = Ref(0.0), Ref(0.0), Ref{Int32}(0), Ref{Int32}(0)
        ccall(($routine, AMOS), Cvoid,
              (Ref{Float64}, Ref{Float64}, Ref{Float64}, Ref{Int32}, Ref{Int32},
               Ref{Float64}, Ref{Float64}, Ref{Int32}, Ref{Int32}),
              x, 0.0, order, 1, 1, re, im, underflows, code)
        return amos(re[], code[], $overflow)
    end
end

function amos_y(order::Float64, x::Float64)
    x == 0 && return -Inf
    re, im, underflows, code = Ref(0.0), Ref(0.0), Ref{Int32}(0), Ref{Int32}(0)
    work_re, work_im = Ref(0.0), Ref(0.0)
    ccall(("zbesy_", AMOS), Cvoid,
          (Ref{Float64}, Ref{Float64}, Ref{Float64}, Ref{Int32}, Ref{Int32},
           Ref{Float64}, Ref{Float64}, Ref{Int32}, Ref{Float64}, Ref{Float64}, Ref{Int32}),
          x, 0.0, order, 1, 1, re, im, underflows, work_re, work_im, code)
    return amos(re[], code[], -Inf)
end

sign_of(order) = iseven(order) ? 1.0 : -1.0   # (-1)^order at an integer order

# AMOS does not check for NaN and gives 0 for one: only finite numbers reach it.

function besselj(order::Float64, x::Float64)
    (isfinite(order) && isfinite(x)) || return NaN
    whole = isinteger(order)
    x < 0 && !whole && return NaN
    order >= 0 && return amos_j(order, x)
    whole && return sign_of(order) * amos_j(-order, x)
    return cospi(order) * amos_j(-order, x) + sinpi(order) * amos_y(-order, x)
end

function bessely(order::Float64, x::Float64)
    (isfinite(order) && isfinite(x) && x >= 0) || return NaN
    order >= 0 && return amos_y(order, x)
    isinteger(order) && return sign_of(order) * amos_y(-order, x)
    return cospi(order) * amos_y(-order, x) - sinpi(order) * amos_j(-order, x)
end

function besseli(order::Float64, x::Float64)
    (isfinite(order) && isfinite(x)) || return NaN
    whole = isinteger(order)
    x < 0 && return whole ? sign_of(order) * besseli(order, -x) : NaN
    (order >= 0 || whole) && return amos_i(abs(order), x)
    x == 0 && return Inf
    return amos_i(-order, x) - 2.0 / pi * sinpi(order) * amos_k(-order, x)
end

function besselk(order::Float64, x::Float64)
    (isfinite(order) && x >= 0) || return NaN
    x == 0 && return Inf
    x > 710.0 * (1.0 + abs(order)) && return 0.0   # below the doubles
    return amos_k(abs(order), x)
end

# In the search's own number type: PySR's data are Float32. Computed in Float64 and rounded once.
harmonic(x::T) where {T<:AbstractFloat} = T(harmonic(Float64(x)))
for bessel in (:besselj, :bessely, :besseli, :besselk)
    @eval $bessel(order::T, x::T) where {T<:AbstractFloat} = T($bessel(Float64(order), Float64(x)))
end
end
"""


def julia_function(jl, name):
    """The Julia function ``name`` (as Julia's ``Main``, ``jl``, finds it) on NumPy arrays and numbers, element by element
    in Float64. The workers evaluate a formula's operators with the functions the search used."""
    import numpy as np

    broadcast = jl.seval("(arguments...) -> %s.(arguments...)" % name)

    def evaluate(*arguments):
        columns = np.broadcast_arrays(*[np.atleast_1d(np.asarray(a, dtype=np.float64)) for a in arguments])
        return np.asarray(broadcast(*[np.ascontiguousarray(column) for column in columns]), dtype=np.float64)

    return evaluate
