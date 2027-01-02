"""Map a baseline's own variable spelling onto the one the ground truth uses.

E2E names the columns it is handed ``x_0, x_1, ...`` and NeSymReS names them ``x_1, x_2, ...``; the
ground-truth skeleton names the same columns ``x1, x2, ...`` in column order (a problem's
``variables`` are often catalog names such as ``v1``, so they cannot be matched by name). Without
this map a prediction that IS the ground truth shares no variable with it, and every symbolic comparison is
structurally impossible: symbolic recovery, the raw skeleton match, the token F1 and the
variable-set precision / recall / F1 all read zero. Both adapters hand the model a known block of
columns in a known order, so the map is positional and exact.

A model can also write a variable the problem does not have: E2E knows ten and NeSymReS three, whatever the problem's
number of columns. Such a variable gets a name in the same spelling that no column of the problem has
(:func:`variable_name`), and :func:`missing_variables` finds it in an expression.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

X_NAME = re.compile(r"x\d+")
MODEL_TOKEN = re.compile(r"x_(\d+)")
# The first column's index in each baseline's own spelling.
E2E_FIRST_INDEX = 0
NESYMRES_FIRST_INDEX = 1
POOL_FIRST_INDEX = 1    # the sampling and enumeration baselines: their skeleton pool's x1, x2, ...


def skeleton_variable_names(columns: Sequence[str] | None) -> list[str]:
    """The ground truth's name for every column handed to the model, in column order.

    Columns that already carry ``x<n>`` names are the skeleton's own spelling (that is what is left
    after unused columns are dropped) and keep them; otherwise every column is named by its
    position, because the skeleton spells the i-th variable of a problem ``x<i+1>`` whatever the
    catalog calls it. All or nothing, so the result is always a bijection.
    """
    cols = [str(c) for c in (columns or [])]
    if cols and all(X_NAME.fullmatch(c) for c in cols):
        return cols
    return [f"x{i + 1}" for i in range(len(cols))]


def variable_name(names: Sequence[str], column: int) -> str:
    """The name of a method's variable number ``column``, counted from 0, on a problem whose columns are called ``names``
    (:func:`skeleton_variable_names`).

    It is the column's name. A variable beyond the problem's columns is ``x<n>``, the count continued after the last
    column: on ``x1, x2`` the fifth variable is ``x5``, and on ``x1, x5``, a problem whose second column is called ``x5``,
    it is ``x8``. No column of the problem has that name. The workers name their variables by the same rule
    (``srbf_worker_helpers.variable_names``)."""
    if column < len(names):
        return names[column]
    last = max([len(names), *(int(name[1:]) for name in names if X_NAME.fullmatch(name))])
    return f"x{last + 1 + column - len(names)}"


def missing_variables(prefix: Sequence[str], names: Sequence[str]) -> list[str]:
    """The variables an expression names and the problem does not have, each once, in the order of their numbers.

    ``names`` are the problem's columns. Missing is a token ``x<i>`` that is no column's name and whose number is beyond
    the number of columns. Any other name (``foo``, ``x0``, or ``x2`` on a problem with the columns ``x1, x5``) is not a
    variable the method numbered after the problem's columns: it is an error of whoever wrote the expression."""
    missing = {str(token) for token in prefix if X_NAME.fullmatch(str(token))} - set(names)
    return sorted((token for token in missing if int(token[1:]) > len(names)), key=lambda token: int(token[1:]))


def rename_variable_tokens(tokens: Sequence[str] | None, names: Sequence[str], *, first_index: int,
                           stem: str = "x_") -> list[str] | None:
    """Rename the ``x_<i>`` tokens of a prefix expression to the ground truth's names (:func:`variable_name`). ``stem``
    is what the method writes before the number."""
    if tokens is None:
        return None
    own = re.compile(re.escape(stem) + r"(\d+)")
    out: list[str] = []
    for token in tokens:
        m = own.fullmatch(str(token))
        column = int(m.group(1)) - first_index if m else -1
        out.append(variable_name(names, column) if column >= 0 else str(token))
    return out


def rename_variables_in_infix(expression: str, names: Sequence[str], *, first_index: int, stem: str = "x_") -> str:
    """The same map on an infix string, so the stored expression and its prefix agree.

    The word boundary keeps an identifier that merely ends in one of these names (``mulx_0``) intact.
    """
    def sub(m: re.Match[str]) -> str:
        column = int(m.group(1)) - first_index
        return variable_name(names, column) if column >= 0 else m.group(0)

    return re.sub(rf"\b{re.escape(stem)}(\d+)\b", sub, expression)


def rename_named_variables(tokens: Sequence[str] | None, columns: Sequence[str]) -> list[str] | None:
    """Rename a worker's prediction, which speaks the column names it was handed, into the skeleton's.

    Out-of-process workers are told the problem's variable names, so PySR predicts in ``v1, v2`` on a
    catalog that calls its columns that, while the ground truth spells the same columns ``x1, x2``.
    A worker that ignores the names it was given and predicts in ``x1, x2`` already is left
    alone: only a token that IS one of the handed names is renamed. srbf spells a catalog's columns
    ``v1..vn`` (measured across all 29 catalogs), so no handed name collides with an operator or a
    named constant; a catalog that called a column ``e`` would need more care than this.
    """
    if tokens is None:
        return None
    m = dict(zip([str(c) for c in columns], skeleton_variable_names(columns)))
    return [m.get(str(t), str(t)) for t in tokens]


def rename_named_variables_in_infix(expression: str, columns: Sequence[str]) -> str:
    """The same map on an infix string; longest name first, so ``v1`` never eats part of ``v11``."""
    m = dict(zip([str(c) for c in columns], skeleton_variable_names(columns)))
    names = sorted((n for n in m if n), key=len, reverse=True)
    if not names:
        return expression
    return re.sub(r"\b(?:" + "|".join(re.escape(n) for n in names) + r")\b", lambda x: m[x.group(0)], expression)


def rename_prediction(tokens: Sequence[str] | None, columns: Sequence[str], *, first_index: int | None = None) -> list[str] | None:
    """Both maps in one pass, for a stored prediction whose spelling is not known in advance.

    With ``first_index`` given, a token ``x_<i>`` is the variable number ``i - first_index`` (the index spelling of
    E2E and NeSymReS, :func:`variable_name`); every other token that is one of the handed column names takes the
    skeleton's name for that column. Idempotent: a prediction already in the ground truth's spelling passes
    through unchanged.
    """
    if tokens is None:
        return None
    names = skeleton_variable_names(columns)
    by_name = dict(zip([str(c) for c in columns], names))
    out: list[str] = []
    for token in tokens:
        token = str(token)
        m = MODEL_TOKEN.fullmatch(token) if first_index is not None else None
        column = int(m.group(1)) - first_index if m and first_index is not None else -1
        out.append(variable_name(names, column) if column >= 0 else by_name.get(token, token))
    return out
