"""Does each operator compute in a method's own search what srbf's judge computes for the text the worker writes?

    python scripts/check_operator_parity.py pysr envs/pysr/python
    python scripts/check_operator_parity.py tisr envs/tisr/bin/python
    python scripts/check_operator_parity.py operon envs/operon/bin/python

For the three methods whose operators ``srbf/worker/srbf_worker_operators.py`` decides. The second argument is the
method's interpreter, built with ``scripts/envs/``. The script loads the shipped worker there,
builds a formula of each operator alone, and evaluates it with the method's own evaluator and the options its search runs
with, on a grid of ordinary, edge and out-of-domain arguments in the number type of the search. The grid is finite, since
neither evaluator hands an operator anything else, and is evaluated point by point, since either gives a formula up at
the first value that is not finite. The script then writes the formula as the method's answers are written, and evaluates
that text twice: as srbf's judge reads it, and as the worker's side does (PySR: the function behind ``predict``, TiSR:
the functions its worker checks its strings with; Operon's worker returns text only).

The judge's reading decides a result, so it is what the search and the worker's side are compared with; the last column
compares it with NumPy and SciPy. Exit code 1 when a deviation passes the method's tolerance, or when the search or the
worker's side has a finite value where the judge has none. Where only the judge has one, the search gives up a formula
but scores none wrongly: those arguments are counted and listed, not refused.
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ENGINE = "acj-4-llm_0.15"
#: The search's number type, the largest relative deviation allowed (a few roundings in single precision; in double
#: precision what two implementations of a Bessel function differ by next to a zero), and the size below which a
#: value's deviation is measured against this size instead: SciPy's I is 0 for some values below 1e-270 already,
#: and Operon's exponential never falls below 2.9e-39.
METHODS: dict[str, tuple[str, float, float]] = {
    "pysr": ("float32", 1e-5, 1e-37), "tisr": ("float64", 1e-10, 1e-250), "operon": ("float32", 1e-5, 1e-30)}
#: The same size for an operator that needs a larger one. Operon's log1p(x) is exact at small x; as text it is log(x + 1),
#: where the judge rounds x + 1 first and is off by up to 1e-16.
SMALLEST = {"log1p": 1e-9}

# SciPy's I is 0 at arguments below 1e-154, whose square underflows, at any order: the grid stays above.
EDGES = [0.0, 1e-100, 1e-20, 1e-8, 1e-3, 0.1, 0.5, 0.500001, 0.999999, 1.0, 1.000001, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0, 25.0,
         50.0, 88.0, 100.0, 700.0, 713.0, 720.0, 1e3, 4e4, 1e6, 2e9, 1e30, 1e300]
ORDERS = [0.0, 1.0, 2.0, 3.0, 7.0, 20.0, 60.0, 1e6, 3e9, 0.5, 1.5, 0.3, 2.7, 1e-9, 20.5, 60.3, 150.5]

# Runs in the method's interpreter: the worker's path, the grid (npz) and the output (npz) are its arguments.
METHOD_SIDE = r"""
import importlib.util, json, sys
import numpy as np

method, worker, grid, output = sys.argv[1:]
spec = importlib.util.spec_from_file_location("worker", worker)
w = importlib.util.module_from_spec(spec); spec.loader.exec_module(w)
rng = np.random.default_rng(0)
X = rng.uniform(1.0, 2.0, (32, 2)); y = X[:, 0] + X[:, 1]

if method == "pysr":
    w.start_julia(1)
    model = w.create_model(timeout_in_seconds=600, niterations=1)
    model.fit(X, y, variable_names=["x1", "x2"])
    import sympy
    from pysr.export_numpy import sympy2numpy
    from pysr.export_sympy import pysr2sympy
    from pysr.julia_import import jl
    names = {1: w.UNARY_OPERATORS, 2: w.BINARY_OPERATORS}
    options = model.julia_options_
    jl.seval('''module Parity
    using SymbolicRegression
    leaf(k) = Node(Float32; feature=k)
    formula(arity, i) = arity == 1 ? Node(; op=i, l=leaf(1)) : Node(; op=i, l=leaf(1), r=leaf(2))
    text(options, arity, i) = string_tree(formula(arity, i), options; variable_names=["x1", "x2"])
    function values(options, arity, i, data)
        point(row) = (r = eval_tree_array(formula(arity, i), reshape(Float32.(row), :, 1), options); r[2] ? r[1][1] : NaN32)
        return Float64[point(row) for row in eachrow(data)]
    end
    end''')
    text_of = lambda arity, i: str(jl.Parity.text(options, arity, i))

    def own(text, data):
        formula = pysr2sympy(text, feature_names_in=["x1", "x2"], extra_sympy_mappings=model.extra_sympy_mappings)
        return sympy2numpy(formula, [sympy.Symbol("x1"), sympy.Symbol("x2")])(data)
elif method == "tisr":
    state = w.load({"generations": 1, "warmup": False})
    jl = state["jl"]
    names = {1: state["unaops"], 2: state["binops"]}
    jl.seval('''module Parity
    import TiSR
    using TiSR: Node
    options(make, data) = make(Matrix{Float64}(data), 1, 600.0)[1]
    formula(arity, i) = arity == 1 ? Node(i, Node(1)) : Node(i, Node(1), Node(2))
    function values(options, arity, i, data)
        point(row) = (r = TiSR.eval_equation(formula(arity, i), [[v] for v in row], options); r[2] ? r[1][1] : NaN)
        return Float64[point(row) for row in eachrow(data)]
    end
    end''')
    options = jl.Parity.options(state["make"], np.column_stack((X, y)))
    text_of = lambda arity, i: w.infix([("u%d" if arity == 1 else "b%d") % i, "v1", "v2"][:arity + 1], ["x1", "x2"],
                                       names[2], names[1])

    def own(text, data):
        namespace = {**w._NAMESPACE, **state["functions"], "x1": data[:, 0], "x2": data[:, 1]}
        return eval(text, {"__builtins__": {}}, namespace)

else:
    import pyoperon
    symbols = [name for name in w.ALLOWED_SYMBOLS.split(",") if name not in ("constant", "variable")]
    binary = ("add", "sub", "mul", "div", "pow", "fmin", "fmax")
    names = {1: [name for name in symbols if name not in binary], 2: [name for name in symbols if name in binary]}

    def formula(arity, i, data):
        # Operon's tree in its order, a node after its arguments and the last argument first
        dataset = pyoperon.Dataset(np.asfortranarray(data))
        variables = sorted(dataset.Variables, key=lambda variable: variable.Index)
        nodes = []
        for variable in variables[:arity][::-1]:
            node = pyoperon.Node(pyoperon.NodeType.Variable)
            node.HashValue = node.CalculatedHashValue = variable.Hash
            node.Value = 1.0
            nodes.append(node)
        nodes.append(pyoperon.Node(getattr(pyoperon.NodeType, names[arity][i - 1].capitalize())))
        tree = pyoperon.Tree(nodes)
        tree.UpdateNodes()
        return tree, dataset, {variable.Hash: "x%d" % (k + 1) for k, variable in enumerate(variables)}

texts, values = {}, {}
with np.load(grid) as grids:
    for arity in (1, 2):
        data = grids["data%d" % arity]
        for i, name in enumerate(names[arity], start=1):
            if method == "operon":
                tree, dataset, columns = formula(arity, i, data)
                texts[name] = w.rootn_spelling(pyoperon.InfixFormatter.Format(tree, columns, 1))
                values["search " + name] = np.asarray(pyoperon.Evaluate(tree, dataset, pyoperon.Range(0, len(data))), dtype=float)
                continue
            texts[name] = text_of(arity, i)
            values["search " + name] = np.asarray(jl.Parity.values(options, arity, i, data), dtype=float)
            with np.errstate(all="ignore"):
                values["own " + name] = np.asarray(own(texts[name], data), dtype=float)
np.savez(output, texts=json.dumps(texts), **values)
"""


def library_function(name: str) -> Any:
    """NumPy's or SciPy's function for the operator ``name``, the engine's name or Operon's; None for rootn, which neither
    has."""
    import scipy.special as special

    own = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide, "^": np.power, "neg": np.negative, "abs": np.abs,
           "inv": np.reciprocal, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "max": np.maximum, "min": np.minimum,
           "erf": special.erf, "erfc": special.erfc, "besselj": special.jv, "bessely": special.yv, "besseli": special.iv,
           "besselk": special.kv, "harmonic": lambda x: special.digamma(x + 1.0) + np.euler_gamma, "rootn": None,
           "add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide, "pow": np.power,
           "cbrt": np.cbrt, "fmin": np.maximum, "fmax": np.minimum}        # pyoperon 0.6.1 binds the two names crosswise
    return own[name] if name in own else getattr(np, name)


def grids(dtype: str) -> dict[str, np.ndarray]:
    """The arguments of the operators with one argument and with two, each a finite value of ``dtype``, held in float64."""
    rng = np.random.default_rng(0)
    signed = [s * v for v in EDGES for s in (1.0, -1.0)]
    one = np.concatenate([signed, rng.uniform(-3, 3, 400), rng.uniform(-60, 60, 400), -rng.uniform(0, 1, 100)])
    second = np.concatenate([signed, rng.uniform(0, 3, 40), rng.uniform(-30, 30, 40), rng.uniform(0, 700, 40)])
    first = [s * v for v in ORDERS for s in (1.0, -1.0)]
    two = np.concatenate([np.array(list(itertools.product(first, second))),
                          np.column_stack((rng.uniform(-10, 10, 3000), rng.uniform(0, 30, 3000)))])
    with np.errstate(over="ignore"):
        rounded = {"data1": np.column_stack((one, one)).astype(dtype).astype(float), "data2": two.astype(dtype).astype(float)}
    return {name: data[np.isfinite(data).all(axis=1)] for name, data in rounded.items()}


def compare(values: np.ndarray, judged: np.ndarray, dtype: str, smallest: float) -> tuple[float, np.ndarray, np.ndarray]:
    """The largest relative deviation where both are finite in ``dtype``, and where only one of the two is finite."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        values, judged = values.astype(dtype).astype(float), judged.astype(dtype).astype(float)
    here, there = np.isfinite(values), np.isfinite(judged)
    both = here & there
    deviations = np.abs(values[both] - judged[both]) / np.maximum(np.abs(judged[both]), smallest)
    return float(np.max(deviations, initial=0.0)), here & ~there, there & ~here


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("method", choices=sorted(METHODS))
    parser.add_argument("python", help="the method's interpreter")
    args = parser.parse_args()
    dtype, tolerance, smallest = METHODS[args.method]

    from simplipy import SimpliPyEngine

    from srbf.candidates import evaluate_prefix, read_expression
    from srbf.worker import MODELS_DIR

    engine = SimpliPyEngine.load(ENGINE, install=True)
    columns = grids(dtype)
    with tempfile.TemporaryDirectory() as folder:
        script, grid, output = (Path(folder) / name for name in ("method_side.py", "grid.npz", "values.npz"))
        script.write_text(METHOD_SIDE)
        np.savez(grid, **columns)
        worker = MODELS_DIR / ("%s_worker.py" % args.method)
        subprocess.run([args.python, str(script), args.method, str(worker), str(grid), str(output)], check=True)
        with np.load(output) as saved:
            values = {name: saved[name] for name in saved.files}
    texts: dict[str, str] = json.loads(str(values.pop("texts")))

    print("| operator (info only) | as written (info only) | the search against the judge, relative deviation ↓ "
          "| the worker's own reading against the judge, relative deviation ↓ | finite in one of these two but not for the judge, "
          "must be 0 | finite for the judge but not in the search ↓ | the judge against NumPy or SciPy, deviation relative to "
          "max(1, value) ↓ |\n|---|---|---|---|---|---|---|")
    failed, corners = [], []
    for name, text in texts.items():
        arity = 2 if "x2" in text else 1
        data = columns["data%d" % arity]
        judged = evaluate_prefix(engine, read_expression(engine, text, ["x1", "x2"]), ["x1", "x2"], data)[0].ravel()
        search, extra, missing = compare(values["search " + name], judged, dtype, max(smallest, SMALLEST.get(name, 0.0)))
        own, own_extra, own_missing = compare(values["own " + name] if "own " + name in values else judged, judged,
                                              "float64", smallest)
        library, against = library_function(name), "not in either"
        if library is not None:
            with np.errstate(all="ignore"):
                expected = np.asarray(library(*(data[:, k] for k in range(arity))), dtype=float)
            against = "%.1e" % compare(judged, expected, "float64", 1.0)[0]
        surplus = int(extra.sum() + own_extra.sum())
        print("| `%s` | `%s` | %.1e | %s | %d | %d of %d | %s |"
              % (name, text, search, "%.1e" % own if "own " + name in values else "has none", surplus, missing.sum(), len(judged),
                 against))
        if surplus or max(search, own) > tolerance:
            failed.append(name)
        for side, where in (("the search", missing), ("the worker's own reading", own_missing & ~missing)):
            if where.any():
                some = np.flatnonzero(where)[::max(1, where.sum() // 5)][:5]
                examples = ["(%s) = %.3g" % (", ".join("%g" % v for v in data[i, :arity]), judged[i]) for i in some]
                corners.append("%s: %s is not finite at %d arguments where the judge is, such as %s"
                               % (name, side, where.sum(), ", ".join(examples)))
    print("\n" + "\n".join(corners))
    print("FAILED: " + ", ".join(failed) if failed else "every operator is within %g of the judge" % tolerance)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
