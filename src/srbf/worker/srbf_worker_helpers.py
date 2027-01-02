"""Helpers a worker script may import inside ITS OWN interpreter (the runner puts this directory on
``sys.path``): standard library only, no srbf, no numpy.

* :func:`respell_legacy_prefix` -- the pre-0.12 simplipy hyper-operator vocabulary
  (``mult2..5``, ``div2..5``, ``pow2..5``, ``pow1_2..pow1_5``) respelled into the current one, a
  pure token rewrite with no simplification (the table of simplipy's
  ``benchmarks/corpus/convert_nv.py``).
* :func:`prefix_to_infix` -- a prefix token list rendered as the plain infix srbf's engine reads
  (SimpliPy 0.14, 0.15 and 0.16 read it alike), its variables optionally renamed. It writes every operator of
  every SimpliPy engine (:data:`OPERATORS`; a test reads each engine srbf judges with against it), every number
  (non-finite ones too, :data:`NON_FINITE`), and refuses, with the token named, what it does not know.
* :func:`variable_names` -- a model's variables ``x1, x2, ...`` mapped to the names its answer is written in.
* :func:`substitute_placeholders` -- ``<constant>`` placeholders replaced by fitted values.
* :func:`on_arrays` -- the method's own prediction as the runner calls it, with each set of points converted once.
* :class:`PredictorDied` -- what that prediction raises when the process it asks ends in the call, with its exit code.
* :class:`PredictorGone` -- what it raises once the process that could answer it has ended.
* :class:`Unwritable` -- what a worker raises from ``fit`` when the method's answer cannot be written down.
"""
import re

# Every operator of the SimpliPy engines, written as SimpliPy writes it: the four arithmetic operators between their
# arguments, ``pow`` as ``**``, every other operator as a function call (``max(a, b)``, ``besselj(n, x)``,
# ``floor(x)``). ``sqrt`` and ``cbrt`` are older vocabularies' and still read.
INFIX = {"+", "-", "*", "/"}
BINARY_CALLS = {"rootn", "max", "min", "mod", "atan2", "besselj", "bessely", "besseli", "besselk"}
BINARY = INFIX | {"pow"} | BINARY_CALLS
UNARY = {"abs", "inv", "neg", "sqrt", "cbrt", "sin", "cos", "tan", "asin", "acos", "atan",
         "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "exp", "log",
         "floor", "ceil", "erf", "erfc", "harmonic"}
#: Every operator the renderer writes, with its arity.
OPERATORS = dict([(op, 2) for op in BINARY] + [(op, 1) for op in UNARY])
LEGACY_MULT = {"mult%d" % k: str(k) for k in (2, 3, 4, 5)}
LEGACY_DIV = {"div%d" % k: str(k) for k in (2, 3, 4, 5)}
LEGACY_POW = {"pow%d" % k: str(k) for k in (2, 3, 4, 5)}
LEGACY_ROOT = {"pow1_%d" % k: str(k) for k in (2, 3, 4, 5)}
LEGACY_TOKENS = set(LEGACY_MULT) | set(LEGACY_DIV) | set(LEGACY_POW) | set(LEGACY_ROOT)
# SimpliPy's prefix spells the two named constants as numpy does; the judge reads them as ``pi`` and ``e``.
NAMED_CONSTANTS = {"np.pi": "pi", "np.e": "e"}
#: Non-finite numbers as SimpliPy and flash-ansr spell them in a prefix (a fitted constant that overflowed, say),
#: written as the literal the engine's reader turns back into that token. The judge reads only finite numbers: a
#: candidate with one is judged unreadable, with the token named, and an answer with one is the method's answer srbf
#: cannot read (a failure of the method). Written, not dropped: the user gets the expression with the literal.
NON_FINITE = {'float("inf")': "inf", 'float("-inf")': "-inf", 'float("nan")': "nan"}
_VARIABLE = re.compile(r"x[0-9]+")
#: SimpliPy's exact-fraction numeral (``split_fraction``, 0.16): a signed integer over an unsigned decimal numeral with a
#: nonzero digit, read as one number: ``1/3``, ``-7/4``, ``1/1.01``, ``1/2e35`` (1/(2*10**35)), ``7/.5``. A zero or signed
#: denominator, or a decimal numerator, is no numeral.
_FRACTION = re.compile(r"[+-]?[0-9]+/((?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)")


def _arity(token):
    if token in BINARY:
        return 2
    if token in UNARY or token in LEGACY_TOKENS:
        return 1
    return 0


def _respell(tokens, i, names):
    if i >= len(tokens):
        raise ValueError("prefix expression ends inside an operator's arguments")
    t = tokens[i]
    if t in LEGACY_MULT:
        sub, j = _respell(tokens, i + 1, names)
        return ["*", LEGACY_MULT[t]] + sub, j
    if t in LEGACY_DIV:
        sub, j = _respell(tokens, i + 1, names)
        return ["/"] + sub + [LEGACY_DIV[t]], j
    if t in LEGACY_POW:
        sub, j = _respell(tokens, i + 1, names)
        return ["pow"] + sub + [LEGACY_POW[t]], j
    if t in LEGACY_ROOT:
        sub, j = _respell(tokens, i + 1, names)
        return ["rootn"] + sub + [LEGACY_ROOT[t]], j
    arity = _arity(t)
    if arity == 0 and names is not None and t not in names and not t.startswith("<") and _unknown(t):
        raise _unknown_token(t)
    out = [t]
    j = i + 1
    for _ in range(arity):
        sub, j = _respell(tokens, j, names)
        out.extend(sub)
    return out, j


def respell_legacy_prefix(tokens, names=None):
    """Rewrite a prefix token list from the retired hyper-operator vocabulary into the current one.

    ``mult_k t -> * k t``, ``div_k t -> / t k``, ``pow_k t -> pow t k``, ``pow1_k t -> rootn t k``.
    Every other token passes through. Without ``names`` a token that is no operator is a leaf; with ``names`` (as
    :func:`prefix_to_infix` takes them) a leaf must be a variable, a number, a named constant or a ``<...>``
    placeholder, and any other token raises, named, as there.
    """
    out, j = _respell(list(tokens), 0, None if names is None else dict(names))
    if j != len(tokens):
        raise ValueError("trailing tokens after a complete prefix expression: %r" % (list(tokens)[j:],))
    return out


class Unwritable(ValueError):
    """The method answered and srbf cannot write the answer down: srbf's failure, never the method's.

    A worker raises it from ``fit`` when its renderer fails on the answer itself (a candidate it cannot write is
    counted and dropped instead), with the time the fit took and the ``extra`` it would have returned. The runner
    records the problem as failed in ``error_class: infra`` with that time and ``extra``. It is the one way a
    failure becomes srbf's from inside a worker: an ``error_class`` a worker writes into the dict it returns is not
    read, so a method's own error stays the method's."""

    def __init__(self, message, *, fit_time=None, extra=None):
        super().__init__(message)
        self.fit_time = fit_time
        self.extra = dict(extra or {})


def _is_fraction(token):
    match = _FRACTION.fullmatch(token)
    return bool(match) and any(c in "123456789" for c in re.split("[eE]", match.group(1))[0])


def _is_number(token):
    if token in NON_FINITE:
        return True
    try:
        float(token)
    except ValueError:
        return _is_fraction(token)
    return True


def _unknown(token):
    """A token no reader takes for a leaf: no variable (``x1``, ``x2``, ...), number or named constant."""
    return not (_VARIABLE.fullmatch(token) or _is_number(token) or token in NAMED_CONSTANTS
                or token in NAMED_CONSTANTS.values())


def _unknown_token(token):
    return ValueError("unknown token %r: no operator, variable, number or constant the renderer knows" % token)


def _leaf(token, names):
    """A leaf in infix: a variable (renamed by ``names``), a named constant, or a number (a negative one or a fraction
    in parentheses, so that no reader sees two signs in a row or reads ``x / 1/3`` as ``x / 1 / 3``). With ``names``,
    a token that is none of these (an operator the renderer does not know, read as a leaf) raises, named."""
    t = str(token)
    if t.startswith("<"):
        raise ValueError("token %r is no number, variable or constant: substitute placeholders first" % t)
    if t in NAMED_CONSTANTS:
        return NAMED_CONSTANTS[t]
    t = NON_FINITE.get(t, t)
    if names and t in names:
        return str(names[t])
    if _is_number(t):
        return "(%s)" % t if t.startswith("-") or "/" in t else t
    if names is not None and _unknown(t):
        raise _unknown_token(t)
    return t


def _to_infix(tokens, i, names):
    if i >= len(tokens):
        raise ValueError("prefix expression ends inside an operator's arguments")
    t = tokens[i]
    if t in LEGACY_TOKENS:
        raise ValueError("legacy token %r: respell with respell_legacy_prefix() first" % t)
    if t in BINARY:
        a, j = _to_infix(tokens, i + 1, names)
        b, j = _to_infix(tokens, j, names)
        if t == "pow":
            return "(%s)**(%s)" % (a, b), j
        if t in BINARY_CALLS:
            return "%s(%s, %s)" % (t, a, b), j
        return "(%s %s %s)" % (a, t, b), j
    if t in UNARY:
        a, j = _to_infix(tokens, i + 1, names)
        return "%s(%s)" % (t, a), j
    return _leaf(t, names), i + 1


def prefix_to_infix(tokens, names=None):
    """Render a prefix token list (current vocabulary) as plain infix: ``+ * 2 x1 pow x2 3`` ->
    ``((2 * x1) + (x2)**(3))``. ``names`` renames variables (``{"x1": "v1"}``, leaves only), ``np.pi`` and
    ``np.e`` are written ``pi`` and ``e``, and a negative number or a fraction stands in parentheses. A ``<...>``
    token (an unfilled placeholder, a special token) raises; with ``names`` (the model's variables ``x1, x2, ...``
    mapped to the problem's names), so does a token that is no operator, variable, number or constant: an operator
    the renderer does not know is named, not read as a variable. Without ``names`` the leaves are the caller's."""
    text, j = _to_infix(list(tokens), 0, None if names is None else dict(names))
    if j != len(tokens):
        raise ValueError("trailing tokens after a complete prefix expression: %r" % (list(tokens)[j:],))
    return text


def variable_names(columns, n_variables=0):
    """The map from a model's variables ``x1, x2, ...`` to the names its answer is written in, as :func:`prefix_to_infix`
    takes it: the problem's columns, in order.

    ``n_variables`` is the number of variables the model can write. One beyond the problem's columns gets a name that no
    column has, ``x<n>``, the count continued after the last column: on ``v1, v2`` the fifth variable is ``x5``, and on
    ``x1, x5`` it is ``x8``. srbf reads it as a variable the problem does not have, and names the variables of its own
    adapters by the same rule (``srbf.variable_renaming.variable_name``)."""
    columns = [str(column) for column in columns]
    last = max([len(columns)] + [int(column[1:]) for column in columns if _VARIABLE.fullmatch(column)])
    beyond = ["x%d" % (last + k) for k in range(1, int(n_variables) - len(columns) + 1)]
    return {"x%d" % (i + 1): name for i, name in enumerate(columns + beyond)}


class PredictorGone(RuntimeError):
    """The call cannot be made: what the method predicts with ended in an earlier one. srbf counts the formula as lost and
    not as one the method has no values for."""
    lost = True


class PredictorDied(RuntimeError):
    """The process in which the method predicts ended in this call. ``exit_code`` is its exit code, negative for a signal."""

    def __init__(self, method, exit_code):
        self.exit_code = exit_code
        super().__init__("%s's process ended in predict (exit code %s)" % (method, exit_code))


def on_arrays(predict, convert):
    """``predict(candidate, points)`` as the function a worker's ``fit`` returns under ``"predict"``. The runner calls it for
    one formula after the other on the same two lists of rows; ``convert(rows)`` turns a list into what the method takes, once
    per list."""
    converted = []

    def call(candidate, rows):
        for known, points in converted:
            if known is rows:
                return predict(candidate, points)
        points = convert(rows)
        converted[:] = [*converted[-1:], (rows, points)]
        return predict(candidate, points)
    return call


def substitute_placeholders(tokens, values, placeholder="<constant>"):
    """Replace each ``placeholder`` token, left to right, by the corresponding value spelled as a
    number (``repr`` of a float, so nothing is lost)."""
    values = list(values)
    out = []
    k = 0
    for t in tokens:
        if t == placeholder:
            if k >= len(values):
                raise ValueError("more placeholders than values (%d)" % len(values))
            out.append(repr(float(values[k])))
            k += 1
        else:
            out.append(t)
    if k != len(values):
        raise ValueError("%d values for %d placeholders" % (len(values), k))
    return out
