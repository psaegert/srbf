"""Constant refinement: the constants of an expression fitted to ``(X, y)``.

Written after flash-ansr 0.20.1 (``flash_ansr/refine.py``, tag ``v0.20.1``): which literals become fitted constants
(``refinement_slots``: the ``<constant>`` placeholders, and under the ``fittable`` scope every literal SimpliPy's
``mask_fittable`` frees; typed literals, a pow exponent, a root index, a Bessel order, stay as written), ``n_restarts``
fits from noisy starting values, losses ordered with the divergent ones last, and the fitted expression written back with
its constants at full precision.

The Levenberg-Marquardt fit is srbf's own (:meth:`Refiner._levenberg_marquardt`): it takes the derivatives from the
expression (:mod:`srbf.fit.derivatives`), does not stop because a step brings little, and keeps the best constants where
the evaluations run out. Errors are squared in a unit of the targets' size (:func:`srbf.fit.scoring.error_unit`), so that
no square overflows.

The starting values are drawn from the generator the caller passes (``rng``, a ``numpy.random.RandomState``; ``None``
draws from numpy's global stream, as flash-ansr does). A ``RandomState`` seeded with ``s`` draws exactly what the global
stream draws after ``np.random.seed(s)``, so a fit seeded through ``rng`` starts where flash-ansr's seeded fit starts,
restart for restart, without touching numpy's global state. Torch is not used: the compiled expressions evaluate on numpy
arrays.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from fractions import Fraction
from typing import Any, Callable, Literal

import numpy as np
from scipy.optimize import least_squares, leastsq, minimize
from simplipy import masking
from simplipy.utils import explicit_constant_placeholders as identify_constants
from simplipy.utils import is_constant_placeholder
from symbolic_data.token_ops import apply_variable_mapping

from srbf.fit.derivatives import Derivatives
from srbf.fit.scoring import FLOAT64_EPS, error_unit

__all__ = ["ConvergenceError", "DEFAULT_REFINE_SCOPE", "DEFAULT_TYPED_SPAN_POLICY", "P0_NOISES", "REFINER_METHODS",
           "RefineScope", "Refiner", "RefinerMethod", "SPECIAL_CONSTANT_TOKENS", "TYPED_ROLES", "TYPED_SPAN_POLICIES",
           "TypedSpanPolicy", "fit_sort_key", "fraction_float", "literal_token", "literal_value", "refinement_slots",
           "thaw_typed_literals", "typed_literal_sites", "typed_thaw_subsets"]


class ConvergenceError(Exception):
    """Raised when constant refinement fails to converge for an expression (all restarts failed)."""


RefinerMethod = Literal["curve_fit_lm", "minimize_bfgs", "minimize_lbfgsb", "minimize_neldermead", "minimize_powell",
                        "least_squares_trf", "least_squares_dogbox"]
REFINER_METHODS: tuple[str, ...] = ("curve_fit_lm", "minimize_bfgs", "minimize_lbfgsb", "minimize_neldermead",
                                    "minimize_powell", "least_squares_trf", "least_squares_dogbox")
P0_NOISES: tuple[str, ...] = ("uniform", "normal", "cauchy", "magspan")


class _SearchOver(Exception):
    """The Levenberg-Marquardt fit has used all its evaluations, or has nothing left to fit."""


def fit_sort_key(fit: tuple) -> tuple[bool, float]:
    """Order ``(constants, cov, loss)`` triples by loss, the non-finite losses last (a NaN would otherwise stay where
    it is and leave the list unordered)."""
    loss = float(fit[-1])
    finite = bool(np.isfinite(loss))
    return (not finite, loss if finite else 0.0)


RefineScope = Literal["placeholders", "fittable", "all"]
#: The scope of a fit: every ``<constant>`` slot plus every spelled literal SimpliPy's ``mask_fittable`` frees.
DEFAULT_REFINE_SCOPE: RefineScope = "fittable"


def refinement_slots(expression: list[str], simplipy_engine: Any,
                     refine_scope: RefineScope = DEFAULT_REFINE_SCOPE) -> list[int]:
    """Token indices of ``expression`` that become fitted constants under ``refine_scope``, in order of appearance.
    Placeholders (``<constant>``, ``C_i``) always are; spelled literals are under the scope's SimpliPy masking policy
    (``mask_fittable`` for ``fittable``, ``mask_all`` for ``all``)."""
    if refine_scope not in ("placeholders", "fittable", "all"):
        raise ValueError(f"refine_scope must be 'placeholders', 'fittable' or 'all'; got {refine_scope!r}")
    slots = [i for i, tok in enumerate(expression) if is_constant_placeholder(tok)]
    if refine_scope == "placeholders":
        return slots
    policy = masking.mask_fittable if refine_scope == "fittable" else masking.mask_all
    for index, value, role in masking.literal_sites(list(expression), simplipy_engine):
        if policy(value, role) is not None:
            slots.append(index)
    return sorted(set(slots))


def fraction_float(numerator: str, denominator: str) -> float:
    """The nearest float of the exact fraction ``numerator / denominator`` (integer spellings), +-inf beyond float
    range; components too long for Python's integer parser are read as floats."""
    try:
        return float(Fraction(int(numerator), int(denominator)))
    except OverflowError:
        negative = numerator.lstrip().startswith("-") != denominator.lstrip().startswith("-")
        return -math.inf if negative else math.inf
    except ValueError:
        return float(numerator) / float(denominator)


def literal_value(token: str) -> float:
    """The value of a spelled literal: an int or float, a one-token rational (``3/2``) or a special constant."""
    if token == "np.pi":
        return float(np.pi)
    if token == "np.e":
        return float(np.e)
    try:
        return float(token)
    except ValueError:
        numerator, _, denominator = token.partition("/")
        return fraction_float(numerator, denominator)


#: What happens to a literal in a typed position (a pow exponent, a root index, a Bessel order) before the fit:
#: ``freeze`` keeps it as written; ``freeze_then_free`` keeps it and adds a duplicate fitted with it free (the
#: default); ``refine`` frees it before the first fit; ``combinations`` adds one duplicate per subset of the sites.
TypedSpanPolicy = Literal["refine", "freeze", "freeze_then_free", "combinations"]
TYPED_SPAN_POLICIES: tuple[str, ...] = ("refine", "freeze", "freeze_then_free", "combinations")
DEFAULT_TYPED_SPAN_POLICY: TypedSpanPolicy = "freeze_then_free"

#: The roles SimpliPy's ``mask_fittable`` keeps as written.
TYPED_ROLES = (masking.Role.EXPONENT, masking.Role.ROOT_INDEX, masking.Role.ORDER)

#: Symbolic constants, never thawed or frozen.
SPECIAL_CONSTANT_TOKENS = ("np.pi", "np.e")


def literal_token(value: float) -> str:
    """A float64 as the literal token that reads back to it exactly: the integer spelling for an integral value,
    ``repr`` otherwise. A non-finite value has no spelling and raises."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{value!r} has no simplipy literal spelling")
    if number.is_integer() and abs(number) < 1e16:
        return str(int(number))
    return repr(number)


def typed_literal_sites(expression: Sequence[str], simplipy_engine: Any) -> list[tuple[int, float]]:
    """``(index, value)`` of every spelled literal of ``expression`` in a typed position (``np.pi`` and ``np.e``
    excluded). Raises whatever SimpliPy's role walk raises on a malformed expression."""
    return [(index, literal_value(value))
            for index, value, role in masking.literal_sites(list(expression), simplipy_engine)
            if role in TYPED_ROLES and value not in SPECIAL_CONSTANT_TOKENS]


def thaw_typed_literals(expression: Sequence[str], simplipy_engine: Any,
                        subset: Sequence[int] | None = None) -> tuple[list[str], dict[int, float]]:
    """The typed literals of ``expression`` (those in ``subset``, by token index; all when None) back to ``<constant>``
    slots, with the values they carried: ``(expression, {index: value})``. ``(expression, {})`` when there is nothing to
    thaw, the role walk cannot read the expression, or the thawed form is not valid."""
    try:
        sites = typed_literal_sites(expression, simplipy_engine)
    except Exception:  # noqa: BLE001
        return list(expression), {}
    if subset is not None:
        allowed = set(int(i) for i in subset)
        sites = [(index, value) for index, value in sites if index in allowed]
    if not sites:
        return list(expression), {}
    thawed = list(expression)
    for index, _ in sites:
        thawed[index] = "<constant>"
    if not simplipy_engine.is_valid(thawed):
        return list(expression), {}
    return thawed, dict(sites)


def typed_thaw_subsets(expression: Sequence[str], simplipy_engine: Any,
                       policy: TypedSpanPolicy) -> list[tuple[int, ...]]:
    """The typed-site subsets a policy refits as duplicates: one with every site for ``freeze_then_free``, every
    non-empty subset for ``combinations``, none for ``refine`` and ``freeze``."""
    if policy not in ("freeze_then_free", "combinations"):
        return []
    try:
        indices = [index for index, _ in typed_literal_sites(expression, simplipy_engine)]
    except Exception:  # noqa: BLE001
        return []
    if not indices:
        return []
    if policy == "freeze_then_free":
        return [tuple(indices)]
    subsets: list[tuple[int, ...]] = []
    for mask in range(1, 1 << len(indices)):
        subsets.append(tuple(index for position, index in enumerate(indices) if mask >> position & 1))
    return subsets


def _as_points(X: Any) -> np.ndarray:
    """``X`` as an array (a DataFrame by its values); anything else that is not an array raises."""
    if hasattr(X, "to_numpy") and not isinstance(X, np.ndarray):
        X = X.to_numpy()
    if not isinstance(X, np.ndarray):
        raise TypeError(f"expected an ndarray or a DataFrame, got {type(X).__name__}")
    return X


def _pad_columns(X: Any, length: int) -> np.ndarray:
    """``X`` right-padded with zero columns to ``length`` columns."""
    X = _as_points(X)
    pad_length = length - X.shape[-1]
    if pad_length > 0:
        X = np.pad(X, ((0, 0), (0, pad_length)), mode="constant", constant_values=0)
    return X


def _as_prediction(y_pred: Any, n_samples: int) -> np.ndarray:
    """A compiled expression's value on ``n_samples`` points as a float vector of that length (a scalar or a
    one-element array broadcast, a tensor detached)."""
    if hasattr(y_pred, "detach"):
        y_pred = y_pred.detach().cpu().numpy()
    if isinstance(y_pred, np.ndarray):
        if y_pred.ndim == 0:
            y_pred = np.full((n_samples,), float(y_pred))
        else:
            y_pred = y_pred.reshape(-1)
            if y_pred.size == 1 and n_samples > 1:
                y_pred = np.full((n_samples,), float(y_pred[0]))
            elif y_pred.size != n_samples:
                y_pred = np.resize(y_pred, n_samples)
    else:
        y_pred = np.full((n_samples,), y_pred)
    return np.asarray(y_pred, dtype=float)


class Refiner:
    """The constants of one expression fitted to data. ``simplipy_engine`` compiles and checks the expression;
    ``n_variables`` is the number of input columns predictions are padded to."""

    input_expression: list[str]
    prefix_expression_with_constants: list[str]
    constants_symbols: list[str]
    slot_indices: list[int]
    expression_lambda: Callable

    def __init__(self, simplipy_engine: Any, n_variables: int):
        self.simplipy_engine = simplipy_engine
        self.n_variables: int = n_variables
        self.loss = np.inf
        self.valid_fit: bool = False
        self._all_constants_values: list[tuple[np.ndarray, np.ndarray, float]] = []

    @property
    def all_constants_values(self) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Every fit as ``(constants, covariance, loss)``, the best (lowest finite loss) first."""
        return self._all_constants_values

    def _initialize_expression(self, expression: list[str], n_inputs: int,
                               refine_scope: RefineScope = DEFAULT_REFINE_SCOPE) -> None:
        """Compile ``expression`` with the slots of ``refine_scope`` (:func:`refinement_slots`) as its constants;
        every other literal is compiled in as written."""
        if not self.simplipy_engine.is_valid(expression, verbose=True):
            raise ValueError("The expression is not valid")
        self.input_expression = expression
        self.refine_scope = refine_scope
        self.slot_indices = refinement_slots(list(expression), self.simplipy_engine, refine_scope)
        self.executable_prefix_expression = self.simplipy_engine.to_realization(self.input_expression)
        slot_set = set(self.slot_indices)
        abstracted = [("<constant>" if i in slot_set else tok) for i, tok in enumerate(self.input_expression)]
        self.prefix_expression_with_constants, self.constants_symbols = identify_constants(abstracted)
        self.code_string = self.simplipy_engine.prefix_to_infix(
            self.simplipy_engine.to_realization(self.prefix_expression_with_constants), realization=True)
        # SimpliPy's compile entry: each defined function (sqrt, logn, ...) compiles as its definition
        self.expression_code = self.simplipy_engine.as_code(
            self.prefix_expression_with_constants,
            variables=[f"x{i + 1}" for i in range(n_inputs)] + self.constants_symbols)
        self.expression_lambda = self.simplipy_engine.code_to_lambda(self.expression_code)

    def _assign_fits(self, fits: Iterable[tuple[Any, Any, float]]) -> None:
        """Take serialized fits ``(constants, cov, loss)``: those with one value per constant, ordered by
        :func:`fit_sort_key`. ``valid_fit`` says whether the first one has a finite loss."""
        expected_constants = len(self.constants_symbols)
        filtered: list[tuple[np.ndarray, np.ndarray, float]] = []
        for constants, cov, loss in fits:
            constants_array = np.asarray(constants, dtype=float)
            if expected_constants != len(constants_array):
                continue
            cov_array = np.asarray(cov) if cov is not None else np.asarray([], dtype=float)
            filtered.append((constants_array, cov_array, float(loss)))
        self._all_constants_values = sorted(filtered, key=fit_sort_key)
        if self._all_constants_values:
            self.loss = float(self._all_constants_values[0][-1])
        else:
            self.loss = np.inf
        self.valid_fit = bool(self._all_constants_values) and bool(np.isfinite(self.loss))

    @classmethod
    def from_serialized(cls, simplipy_engine: Any, n_variables: int, expression: list[str], n_inputs: int,
                        fits: Iterable[tuple[Any, Any, float]],
                        refine_scope: RefineScope = DEFAULT_REFINE_SCOPE) -> "Refiner":
        """A refiner rebuilt from stored fits (``refine_scope`` must be the fit's)."""
        refiner = cls(simplipy_engine=simplipy_engine, n_variables=n_variables)
        refiner._initialize_expression(expression, n_inputs, refine_scope)
        refiner._assign_fits(fits)
        return refiner

    def fit(self, expression: list[str], X: np.ndarray, y: np.ndarray, p0: np.ndarray | None = None,
            p0_noise: str | None = "normal", p0_noise_kwargs: dict | None = None, n_restarts: int = 8,
            method: RefinerMethod = "curve_fit_lm", no_constants_error: Literal["raise", "ignore"] = "ignore",
            optimizer_kwargs: dict | None = None, converge_error: Literal["raise", "ignore"] = "ignore",
            refine_scope: RefineScope = DEFAULT_REFINE_SCOPE, rng: Any = None) -> "Refiner":
        """Fit the constants of ``expression`` (prefix tokens) to ``(X, y)``: ``n_restarts`` fits by ``method``,
        each from ``p0`` (zeros when None) plus noise drawn by ``rng`` (``p0_noise``: ``uniform``, ``normal``,
        ``cauchy``, ``magspan`` or None, with ``p0_noise_kwargs``). A restart that fails is kept with a NaN loss and
        sorted last. ``rng`` is a ``numpy.random.RandomState`` (None: numpy's global stream). Rows with a non-finite
        input or target take no part.

        An invalid noise raises ``ValueError`` before anything is drawn: an unknown name, a value that is neither a
        name nor None (which flash-ansr 0.20.1 ignored silently), or a ``p0_noise_kwargs['type']`` other than ``add``
        or ``multiply``. An expression without constants draws nothing and checks nothing."""
        y = np.asarray(y)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        self._initialize_expression(expression, X.shape[1], refine_scope)

        def pred_function(X: np.ndarray, *constants: Any) -> np.ndarray:
            if len(constants) == 0:
                y_pred = self.expression_lambda(*X.T)
            else:
                y_pred = self.expression_lambda(*X.T, *constants)
            return _as_prediction(y_pred, X.shape[0])

        self._all_constants_values = []
        if len(self.constants_symbols) == 0:
            if no_constants_error == "raise":
                raise ValueError("The expression does not contain any constants")
            constants_values = np.array([])
            constants_cov = np.array([])
            _r1 = np.all(np.isfinite(y), axis=-1) & np.all(np.isfinite(X), axis=-1)
            try:
                diff = pred_function(X[_r1]) - y[_r1, 0]
                if np.isnan(diff).any():
                    self.loss = np.nan
                else:
                    self.loss = np.mean((diff / error_unit(y)) ** 2)
            except OverflowError:
                self.loss = np.nan
            self._all_constants_values.append((constants_values, constants_cov, self.loss))
            # a constant-free candidate is a completed fit, judged by its loss
            self.valid_fit = bool(np.isfinite(self.loss))
            return self

        self._derivatives = (Derivatives.of(self.prefix_expression_with_constants, self.constants_symbols, literal_value)
                             if method == "curve_fit_lm" else None)
        self._all_constants_values = []
        self.valid_fit = False
        _r1 = np.all(np.isfinite(y), axis=-1) & np.all(np.isfinite(X), axis=-1)
        for _ in range(n_restarts):
            try:
                constants, constants_cov = self._fit(pred_function, X, y, p0, p0_noise, p0_noise_kwargs, method,
                                                     no_constants_error, optimizer_kwargs, rng)
            except (ConvergenceError, OverflowError):
                self._all_constants_values.append((np.array([]), np.array([]), np.nan))
                continue
            try:
                diff = pred_function(X[_r1], *constants) - y[_r1, 0]
                if np.isnan(diff).any():
                    loss = np.nan
                else:
                    loss = np.mean((diff / error_unit(y)) ** 2)
            except (OverflowError, TypeError):
                loss = np.nan
            self._all_constants_values.append((constants, constants_cov, loss))

        expected_constants = len(self.constants_symbols)
        filtered_constants = [(c, cov, loss) for c, cov, loss in self._all_constants_values if len(c) == expected_constants]
        self._assign_fits(filtered_constants)
        if not self.valid_fit and converge_error == "raise":
            raise ConvergenceError(f"The optimization did not converge after {n_restarts} restarts")
        return self

    def _fit(self, pred_function: Callable, X: np.ndarray, y: np.ndarray, p0: np.ndarray | None = None,
             p0_noise: str | None = "normal", p0_noise_kwargs: dict | None = None,
             method: RefinerMethod = "curve_fit_lm", no_constants_error: Literal["raise", "ignore"] = "ignore",
             optimizer_kwargs: dict | None = None, rng: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """One restart: the starting values and the optimizer's ``(constants, covariance)``."""
        if len(self.constants_symbols) == 0:
            if no_constants_error == "raise":
                raise ValueError("The expression does not contain any constants")
            return np.array([]), np.array([])
        random = np.random if rng is None else rng
        p0_noise_kwargs = p0_noise_kwargs or {}
        optimizer_kwargs = optimizer_kwargs or {}
        # a fresh copy per restart: the noise never accumulates, the caller's array is never changed
        p0 = np.zeros(len(self.constants_symbols)) if p0 is None else np.array(p0, dtype=float)
        k = len(self.constants_symbols)
        if p0_noise is not None and not isinstance(p0_noise, str):
            # 0.20.1 skipped a non-string noise without a word and fitted from p0 unperturbed; a typo'd config would
            # then fit every restart from the same start. A check, not a change of any valid fit.
            raise ValueError(f"Invalid option for p0_noise: Expected one of 'uniform', 'normal', 'cauchy', 'magspan' "
                             f"or None, got {p0_noise!r}")
        if isinstance(p0_noise, str):
            kind = p0_noise_kwargs.get("type", "add")
            if kind not in ("add", "multiply"):
                raise ValueError(f"Invalid option for p0_noise: Expected one of 'add', 'multiply', got {kind}")
            match p0_noise:
                case "uniform":
                    draw = random.uniform(size=k, low=p0_noise_kwargs.get("low", 0), high=p0_noise_kwargs.get("high", 1))
                case "normal":
                    draw = random.normal(size=k, loc=p0_noise_kwargs.get("loc", 0), scale=p0_noise_kwargs.get("scale", 1))
                case "cauchy":
                    draw = random.standard_cauchy(size=k) * p0_noise_kwargs.get("scale", 1) + p0_noise_kwargs.get("loc", 0)
                case "magspan":
                    draw = random.choice([-1.0, 1.0], size=k) * 10.0 ** random.uniform(
                        low=p0_noise_kwargs.get("log_low", -0.5), high=p0_noise_kwargs.get("log_high", 3.0), size=k)
                case _:
                    raise ValueError(f"Invalid option for p0_noise: Expected one of 'uniform', 'normal', 'cauchy', "
                                     f"'magspan' or None, got {p0_noise!r}")
            if kind == "add":
                p0 += draw
            else:
                p0 *= draw
        try:
            # rows with a non-finite input or target are outside the domain and take no part in the fit
            valid_mask = np.all(np.isfinite(y), axis=-1) & np.all(np.isfinite(X), axis=-1)
            X_valid = X[valid_mask]
            y_valid = y[valid_mask]

            def objective(p: np.ndarray) -> float:
                return np.mean((pred_function(X_valid, *p) - y_valid.flatten()) ** 2)

            def residuals(p: np.ndarray) -> np.ndarray:
                return pred_function(X_valid, *p) - y_valid.flatten()

            def _safe_matrix(mat: Any) -> np.ndarray:
                if mat is None:
                    return np.asarray([])
                if hasattr(mat, "todense"):
                    return np.asarray(mat.todense())
                try:
                    return np.asarray(mat)
                except Exception:  # noqa: BLE001
                    return np.asarray([])

            match method:
                case "curve_fit_lm":
                    popt, pcov = self._levenberg_marquardt(pred_function, X_valid, y_valid.flatten(), p0, **optimizer_kwargs)
                case "minimize_bfgs":
                    res = minimize(objective, p0, method="BFGS", **optimizer_kwargs)
                    popt, pcov = res.x, _safe_matrix(getattr(res, "hess_inv", None))
                case "minimize_lbfgsb":
                    res = minimize(objective, p0, method="L-BFGS-B", **optimizer_kwargs)
                    popt, pcov = res.x, _safe_matrix(getattr(res, "hess_inv", None))
                case "minimize_neldermead":
                    res = minimize(objective, p0, method="Nelder-Mead", **optimizer_kwargs)
                    popt, pcov = res.x, np.asarray([])
                case "minimize_powell":
                    res = minimize(objective, p0, method="Powell", **optimizer_kwargs)
                    popt, pcov = res.x, np.asarray([])
                case "least_squares_trf":
                    res = least_squares(residuals, p0, method="trf", **optimizer_kwargs)
                    popt, pcov = res.x, _safe_matrix(getattr(res, "jac", None))
                case "least_squares_dogbox":
                    res = least_squares(residuals, p0, method="dogbox", **optimizer_kwargs)
                    popt, pcov = res.x, _safe_matrix(getattr(res, "jac", None))
                case _:
                    raise ValueError(f"Unknown optimization method: {method}")
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ConvergenceError("The optimization did not converge") from exc
        return popt, pcov

    def _levenberg_marquardt(self, predict: Callable, X: np.ndarray, y: np.ndarray, p0: np.ndarray,
                             **options: Any) -> tuple[np.ndarray, np.ndarray]:
        """The Levenberg-Marquardt fit from ``p0`` (MINPACK, through scipy's ``leastsq``): the constants and their
        covariance (infinite where it is not determined). Raises ``RuntimeError`` where the search fails.

        - The derivatives come from the expression. One that could not change any prediction counts as zero: following it
          moves its constant by many orders of magnitude to remove an error of another constant's. Where the rules of
          differentiation give no number although the expression has a value (``sqrt(c x)`` at ``x = 0``), a numerical
          difference takes the derivative's place.
        - The search ends where the constants no longer move, not where a step brings little: with constants above 1e8
          or below 1e-8 a step can bring little far from the solution.
        - ``200 (k + 1)`` evaluations at most for ``k`` constants (scipy's own limit), a set of derivatives counting as
          ``k`` and each numerical difference as one more. A search that uses them up returns the best constants it has
          seen.

        An expression with an operator that has no derivative here is fitted with numerical differences, and with scipy's
        own rule for a step that brings little (``ftol`` 1.5e-8).

        MINPACK needs a point per constant. With fewer points the search is scipy's trust-region one (``least_squares``,
        ``trf``), with the same derivatives, tolerances and limit. Many sets of constants then fit equally well, so the
        covariance is empty."""
        n_constants, unit = p0.size, error_unit(y)
        limit = 200 * (n_constants + 1)
        spent, best, best_constants = 0, math.inf, None

        def spend(evaluations: int) -> None:
            nonlocal spent
            spent += evaluations
            if spent > limit:
                raise _SearchOver

        def errors(constants: np.ndarray) -> np.ndarray:
            nonlocal best, best_constants
            spend(1)
            error = predict(X, *constants) - y
            scaled = error / unit
            total = float(np.dot(scaled, scaled))
            if total < best:
                best, best_constants = total, constants.copy()
            if total == 0.0 and n_constants > y.size:   # solved; the trust-region search would go on and divide 0 by 0
                raise _SearchOver
            return error

        def slopes(constants: np.ndarray) -> np.ndarray:
            spend(n_constants)
            with np.errstate(all="ignore"):
                columns, values = self._derivatives(X, constants)
                # the step a numerical difference takes: the root of the rounding error, relative to the constant (to 1 at 0)
                steps = math.sqrt(FLOAT64_EPS) * np.where(constants == 0.0, 1.0, np.abs(constants))
                missing = ~np.isfinite(columns) & np.isfinite(values)[:, None]
                for k in np.flatnonzero(missing.any(axis=0)):
                    for step in (steps[k], -steps[k]):         # downwards where the expression ends at this constant
                        if not missing[:, k].any():
                            break
                        spend(1)
                        moved = constants.copy()
                        moved[k] += step
                        difference = (predict(X, *moved) - values) / (moved[k] - constants[k])
                        found = missing[:, k] & np.isfinite(difference)
                        columns[found, k] = difference[found]
                        missing[found, k] = False
                shows = np.abs(columns) * steps > FLOAT64_EPS / 2 * np.abs(values)[:, None]
                silent = ~np.any(shows | ~np.isfinite(columns), axis=0)
            columns[:, silent] = 0.0
            return columns

        if self._derivatives is not None:
            # the smallest ftol that works. Never 0: MINPACK then reports a search whose steps change the error by round-off
            # only as a failure
            options = {"Dfun": slopes, "ftol": FLOAT64_EPS, **options}
        try:
            if n_constants > y.size:
                # least_squares squares the errors itself: in the unit, no square overflows
                found = least_squares(lambda c: errors(c) / unit, p0, method="trf", max_nfev=limit + 1,
                                      jac="2-point" if self._derivatives is None else lambda c: slopes(c) / unit,
                                      ftol=options.get("ftol", 1.49012e-8), xtol=options.get("xtol", 1.49012e-8), gtol=None)
                return found.x, np.array([])
            constants, covariance, info, message, status = leastsq(errors, p0, full_output=True, maxfev=limit + 1, **options)
        except _SearchOver:
            if best_constants is None:
                raise RuntimeError(f"no finite error within {limit} evaluations") from None
            return best_constants, np.array([]) if n_constants > y.size else np.full((n_constants, n_constants), np.inf)
        if status not in (1, 2, 3, 4):
            raise RuntimeError(message)
        if covariance is None or y.size <= n_constants or np.isnan(covariance).any():
            return constants, np.full((n_constants, n_constants), np.inf)
        return constants, covariance * (np.sum(info["fvec"] ** 2) / (y.size - n_constants))

    def predict(self, X: Any, nth_best_constants: int = 0) -> np.ndarray:
        """The expression with its ``nth_best_constants`` fit on ``X`` -> ``(n_points, 1)`` (NaN when the fit has
        the wrong number of constants)."""
        constants_values = self._all_constants_values[nth_best_constants][0]
        if len(constants_values) != len(self.constants_symbols):
            return np.full((X.shape[0], 1), np.nan)
        X = _pad_columns(X, self.n_variables)
        if len(self.constants_symbols) == 0 or len(constants_values) == 0:
            y = self.expression_lambda(*X.T)
        else:
            y = self.expression_lambda(*X.T, *constants_values)
        if not isinstance(y, np.ndarray):
            y = np.full((X.shape[0], 1), y)
        if len(y) == 1:
            y = np.repeat(y, X.shape[0])
        return y.reshape(-1, 1)

    def transform(self, expression: list[str], nth_best_constants: int = 0, return_prefix: bool = False,
                  precision: int | None = None, variable_mapping: dict | None = None, **kwargs: Any) -> list[str] | str:
        """``expression`` with the fitted constants written in (``repr``, full precision; ``precision`` rounds them
        for display), its variables renamed by ``variable_mapping``: prefix tokens or the infix string. The constants
        go to the sites the fit was built from, position by position; with fewer values than sites the rest stay
        ``<constant>``."""
        constants_values = np.asarray(self._all_constants_values[nth_best_constants][0], dtype=float)
        expression_tokens = list(expression)
        if constants_values.size:
            if precision is None:
                substituted = [repr(float(v)) for v in constants_values.tolist()]
            else:
                substituted = [str(v) for v in np.round(constants_values, precision).tolist()]
            constant_iter = iter(substituted)
            fitted_sites = getattr(self, "prefix_expression_with_constants", None) or []
            site_iter: Iterable[tuple[int, str]]
            if len(fitted_sites) == len(expression_tokens):
                site_iter = zip(range(len(expression_tokens)), fitted_sites)
            else:
                site_iter = ((idx, token) for idx, token in enumerate(expression_tokens))
            for idx, site_token in site_iter:
                is_constant_site = (site_token == "<constant>" or site_token.startswith("C_")
                                    or site_token in self.constants_symbols)
                if not is_constant_site:
                    continue
                try:
                    value = next(constant_iter)
                except StopIteration:
                    break
                expression_tokens[idx] = value
        expression_with_values = expression_tokens
        if variable_mapping is not None:
            expression_with_values = apply_variable_mapping(expression_with_values, variable_mapping)
        if return_prefix:
            return expression_with_values
        return self.simplipy_engine.prefix_to_infix(expression_with_values, **kwargs)

    def __str__(self) -> str:
        return (f"Refiner(expression={self.input_expression}, best_constants={self._all_constants_values[0][0]}, "
                f"best_loss={self._all_constants_values[0][2]})")
