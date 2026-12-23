"""The derivatives of an expression with respect to its constants, computed from the expression itself.

Reverse accumulation over the prefix tokens: one pass forwards for the values, one backwards for the derivatives with
respect to every constant at once. Numerical differences need one evaluation of the whole expression per constant
instead, and move each constant by a fixed fraction of its size, which rounding drowns where the constant is large.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
from scipy.special import erf

__all__ = ["Derivatives"]


def _rootn(x: Any, n: Any) -> Any:
    root = np.power(np.abs(x), 1 / n)
    return np.where(np.asarray(x) < 0, np.where(np.mod(n, 2) == 1, -root, np.nan), root)


#: Per operator of two arguments: its value, and its derivatives with respect to both, from (a, b, value).
_BINARY: dict[str, tuple[Callable, Callable]] = {
    "+": (np.add, lambda a, b, v: (1.0, 1.0)),
    "-": (np.subtract, lambda a, b, v: (1.0, -1.0)),
    "*": (np.multiply, lambda a, b, v: (b, a)),
    "/": (np.divide, lambda a, b, v: (1 / b, -v / b)),
    # a base below zero stands under integer exponents only: no derivative with respect to the exponent
    "pow": (np.power, lambda a, b, v: (b * np.power(a, b - 1), v * np.log(np.where(np.asarray(a) > 0, a, 1.0)))),
    # a root's index is an integer: no derivative with respect to it
    "rootn": (_rootn, lambda a, b, v: (v / (b * a), 0.0)),
    # logn(base, x)
    "logn": (lambda a, b: np.log(b) / np.log(a), lambda a, b, v: (-v / (a * np.log(a)), 1 / (b * np.log(a)))),
}

#: Per operator of one argument: its value, and its derivative from (a, value).
_UNARY: dict[str, tuple[Callable, Callable]] = {
    "neg": (np.negative, lambda a, v: -1.0),
    "inv": (lambda a: 1 / a, lambda a, v: -v * v),
    "abs": (np.abs, lambda a, v: np.sign(a)),
    "sqrt": (np.sqrt, lambda a, v: 0.5 / v),
    "exp": (np.exp, lambda a, v: v),
    "log": (np.log, lambda a, v: 1 / a),
    "sin": (np.sin, lambda a, v: np.cos(a)),
    "cos": (np.cos, lambda a, v: -np.sin(a)),
    "tan": (np.tan, lambda a, v: 1 + v * v),
    "cot": (lambda a: 1 / np.tan(a), lambda a, v: -(1 + v * v)),
    "asin": (np.arcsin, lambda a, v: 1 / np.sqrt(1 - a * a)),
    "acos": (np.arccos, lambda a, v: -1 / np.sqrt(1 - a * a)),
    "atan": (np.arctan, lambda a, v: 1 / (1 + a * a)),
    "acot": (lambda a: np.arctan(1 / a), lambda a, v: -1 / (1 + a * a)),
    "sinh": (np.sinh, lambda a, v: np.cosh(a)),
    "cosh": (np.cosh, lambda a, v: np.sinh(a)),
    "tanh": (np.tanh, lambda a, v: 1 - v * v),
    "erf": (erf, lambda a, v: 2 / np.sqrt(np.pi) * np.exp(-np.asarray(a) ** 2)),
}

_LITERAL, _VARIABLE, _CONSTANT, _ONE, _TWO = range(5)


class Derivatives:
    """The derivatives of one expression with respect to its constants, at any values of them.

    Built once per expression (:meth:`of`) and called as ``derivatives(X, constants)``."""

    def __init__(self, kinds: list[int], arguments: list[Any], values: list[Any], slopes: list[Any], depends: list[bool]):
        self._kinds, self._arguments, self._values, self._slopes, self._depends = kinds, arguments, values, slopes, depends
        n_tokens = len(kinds)
        self._forward = range(n_tokens - 1, -1, -1)            # arguments stand behind their operator
        self._backward = [t for t in range(n_tokens) if depends[t]]

    @classmethod
    def of(cls, tokens: Sequence[str], constants: Sequence[str], literal: Callable[[str], float]) -> "Derivatives | None":
        """The derivatives of the prefix expression ``tokens`` over ``x1 .. xN`` with respect to ``constants``.
        ``literal`` reads a spelled number and raises ``ValueError`` on anything else. ``None`` where the expression
        has an operator without a derivative here (a Bessel function, a rounding, a minimum, ...)."""
        tokens = [str(token) for token in tokens]
        position = {str(name): k for k, name in enumerate(constants)}
        n_tokens = len(tokens)
        kinds = [_LITERAL] * n_tokens
        arguments: list[Any] = [None] * n_tokens
        values: list[Any] = [None] * n_tokens
        slopes: list[Any] = [None] * n_tokens
        depends = [False] * n_tokens
        stack: list[int] = []
        for t in range(n_tokens - 1, -1, -1):
            token = tokens[t]
            if token in _BINARY:
                a, b = stack.pop(), stack.pop()
                kinds[t], arguments[t], depends[t] = _TWO, (a, b), depends[a] or depends[b]
                values[t], slopes[t] = _BINARY[token]
            elif token in _UNARY:
                a = stack.pop()
                kinds[t], arguments[t], depends[t] = _ONE, a, depends[a]
                values[t], slopes[t] = _UNARY[token]
            elif token in position:
                kinds[t], arguments[t], depends[t] = _CONSTANT, position[token], True
            elif token[0] == "x" and token[1:].isdigit():
                kinds[t], arguments[t] = _VARIABLE, int(token[1:]) - 1
            else:
                try:
                    values[t] = np.float64(literal(token))
                except ValueError:
                    return None
            stack.append(t)
        return cls(kinds, arguments, values, slopes, depends)

    def __call__(self, X: np.ndarray, constants: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The derivatives (one row per point, one column per constant) and the expression's values."""
        kinds, arguments, depends = self._kinds, self._arguments, self._depends
        n_points = len(X)
        value: list[Any] = [None] * len(kinds)
        for t in self._forward:
            kind = kinds[t]
            if kind == _TWO:
                a, b = arguments[t]
                value[t] = self._values[t](value[a], value[b])
            elif kind == _ONE:
                value[t] = self._values[t](value[arguments[t]])
            elif kind == _CONSTANT:
                value[t] = constants[arguments[t]]
            elif kind == _VARIABLE:
                value[t] = X[:, arguments[t]]
            else:
                value[t] = self._values[t]

        columns = np.zeros((n_points, len(constants)))
        slope: list[Any] = [0.0] * len(kinds)                  # of the whole expression with respect to this part
        slope[0] = np.ones(n_points)
        for t in self._backward:
            kind = kinds[t]
            if kind == _TWO:
                a, b = arguments[t]
                slope_a, slope_b = self._slopes[t](value[a], value[b], value[t])
                if depends[a]:
                    slope[a] = slope[a] + slope[t] * slope_a
                if depends[b]:
                    slope[b] = slope[b] + slope[t] * slope_b
            elif kind == _ONE:
                a = arguments[t]
                slope[a] = slope[a] + slope[t] * self._slopes[t](value[a], value[t])
            else:
                columns[:, arguments[t]] += slope[t]
        return columns, np.broadcast_to(np.asarray(value[0], dtype=float), n_points)
