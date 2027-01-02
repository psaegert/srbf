"""The operators the three methods whose operators srbf chooses search over (``srbf_worker_operators.py``): the families
that cover the benchmarks, the same in each worker, in the docs and in the engine that judges."""
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import scipy.special
from simplipy.operators import rootn

from srbf.worker import srbf_worker_operators as operators
from srbf.worker.models import operon_worker, pysr_worker, tisr_worker

DOCS = Path(__file__).resolve().parents[2] / "docs"
COVERING = {"+", "-", "*", "/", "neg", "inv", "pow", "rootn", "abs", "exp", "log", "sin", "cos", "tan", "asin", "acos",
            "atan", "sinh", "cosh", "tanh", "erf", "erfc", "harmonic", "besselj", "bessely", "besseli", "besselk"}
#: Operon's name of an operator, where it is not the engine's; sqrt and cbrt are rootn at 2 and 3, square is pow at 2 and
#: log1p(x) is log(x + 1).
OPERON = {"add": "+", "sub": "-", "mul": "*", "div": "/", "sqrt": "rootn", "cbrt": "rootn", "square": "pow",
          "log1p": "log", "fmin": "min", "fmax": "max"}


@pytest.fixture(scope="module")
def engine():
    from simplipy import SimpliPyEngine
    return SimpliPyEngine.load("acj-4-llm_0.15", install=True)


def test_the_families_hold_every_operator_of_the_judges_engine_once_with_its_arity(engine):
    listed = [operator for family in operators.FAMILIES.values() for operator in family]
    assert len(listed) == len(set(listed)) and set(listed) == set(engine.operator_arity)
    for names, arity in ((operators.UNARY_OPERATORS, 1), (operators.BINARY_OPERATORS, 2)):
        assert {engine.operator_arity[name] for name in names} == {arity}


def test_the_methods_that_take_any_operator_get_every_covering_family():
    assert set(operators.UNARY_OPERATORS + operators.BINARY_OPERATORS) == COVERING
    assert set(operators.NOT_COVERING) < set(operators.FAMILIES)
    pysr = pysr_worker.UNARY_OPERATORS + pysr_worker.BINARY_OPERATORS
    tisr = tisr_worker.UNARY_OPERATORS + tisr_worker.BINARY_OPERATORS
    for given in (pysr, tisr):
        assert len(given) == len(COVERING) and {"pow" if name == "^" else name for name in given} == COVERING


def test_operon_gets_no_operator_outside_the_covering_families():
    symbols = [name for name in operon_worker.ALLOWED_SYMBOLS.split(",") if name not in ("constant", "variable")]
    assert len(symbols) == len(set(symbols)) and {OPERON.get(name, name) for name in symbols} < COVERING


def test_every_operator_julia_lacks_is_defined_and_exported():
    exported = re.search(r"^export (.*)$", operators.JULIA_MODULE, re.MULTILINE).group(1).split(", ")
    assert tuple(exported) == operators.JULIA_OPERATORS
    searched = set(pysr_worker.UNARY_OPERATORS + pysr_worker.BINARY_OPERATORS)
    assert set(operators.JULIA_OPERATORS) < set(pysr_worker.EXPORTED_AS_JULIA) < searched
    assert set(operators.JULIA_OPERATORS) < set(tisr_worker.JULIA_ONLY)
    # what the deviation of TiSR's strings is computed with covers what TiSR searches over
    written_as_calls = {name for name in tisr_worker.BINARY_OPERATORS if name.isidentifier()}
    assert set(tisr_worker.UNARY_OPERATORS) | written_as_calls <= set(tisr_worker._NAMESPACE) | set(tisr_worker.JULIA_ONLY)


def test_pysr_predicts_with_the_functions_of_its_search(monkeypatch):
    """PySR turns a formula's text into SymPy and predicts from that. SymPy's own functions of these names rewrite their
    arguments, so the worker hands it functions SymPy leaves alone."""
    sympy = pytest.importorskip("sympy")
    search = {"besselj": scipy.special.jv, "erf": scipy.special.erf, "rootn": rootn}
    julia = types.SimpleNamespace(
        seval=lambda code: search.get(re.search(r"-> (\w+)\.\(", code).group(1), lambda *arguments: arguments[0]))
    monkeypatch.setitem(sys.modules, "pysr", types.ModuleType("pysr"))
    monkeypatch.setitem(sys.modules, "pysr.julia_import", types.SimpleNamespace(jl=julia))
    made = {}
    monkeypatch.setattr(pysr_worker, "_require_pysr", lambda: lambda **kwargs: made.update(kwargs))
    pysr_worker.create_model(timeout_in_seconds=60, niterations=1)
    x1 = sympy.Symbol("x1")
    x = np.array([-9.0, -1.0, 0.5, 4.0])

    def predict(text):
        formula = sympy.sympify(text, locals={**made["extra_sympy_mappings"], "x1": x1}, evaluate=False)
        with np.errstate(invalid="ignore"):
            return sympy.lambdify([x1], formula, "numpy")(x)

    np.testing.assert_allclose(predict("besselj(0.5, -x1)"), scipy.special.jv(0.5, -x))
    np.testing.assert_allclose(predict("rootn(x1, 3.0) + 1.0"), np.cbrt(x) + 1)            # the signed root
    np.testing.assert_allclose(predict("rootn(x1, 2.0)"), [np.nan, np.nan, np.sqrt(0.5), 2.0])
    np.testing.assert_allclose(predict("erf(rootn(-8.0, 3.0))*x1"), scipy.special.erf(-2.0) * x)   # a root of a constant
    assert np.isnan(predict("rootn(x1, 2.5)")).all()                                       # no root of that index
    # whole in the search's single precision, and even: the root of a positive number, none of a negative one
    np.testing.assert_allclose(predict("rootn(x1, 20000000.3)"), [np.nan, np.nan, 1.0, 1.0], rtol=1e-6)


def _section(title):
    text = (DOCS / "models.md").read_text(encoding="utf-8")
    return text.split("\n## %s\n" % title)[1].split("\n## ")[0]


def test_the_docs_list_the_families_as_the_workers_use_them():
    rows = re.findall(r"^\| ([^|]+) \| (`[^|]+) \| ([\d,]+) \| (yes|no) \|$",
                      _section("The operators a method searches over"), re.MULTILINE)
    assert {family: set(re.findall(r"`([^`]+)`", names)) for family, names, _, _ in rows} == \
        {family: {"^" if name == "pow" else name for name in names} for family, names in operators.FAMILIES.items()}
    assert {family for family, _, _, covering in rows if covering == "no"} == set(operators.NOT_COVERING)
    # the criterion: a family covers the benchmarks when at least one formula of the suite uses it
    assert {family for family, _, problems, _ in rows if problems == "0"} == set(operators.NOT_COVERING)


@pytest.mark.parametrize("method, given", [
    ("PySR", COVERING), ("TiSR", COVERING),
    ("Operon", {OPERON.get(name, name) for name in operon_worker.ALLOWED_SYMBOLS.split(",")} - {"constant", "variable"})])
def test_the_docs_list_the_operators_each_method_searches_over(method, given):
    listed = _section(method).split("**Operators.**")[1].split("\n\n")[0]                 # the paragraph and its list
    names = {name for code in re.findall(r"^- .*$", listed, re.MULTILINE) for span in re.findall(r"`([^`]+)`", code)
             for name in span.split()}
    assert {"pow" if name == "^" else name for name in names} == given
