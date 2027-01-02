"""What E2E and NeSymReS leave when their fit returns, without their packages (no CI leg installs them).

Written after the pinned sources (scripts/envs/build_runner_env.sh), with their attributes, types and shapes:

* E2E, ``facebookresearch/symbolicregression`` at c4144c9: ``Node`` and ``NodeList`` (``envs/generators.py``; the
  decoder returns every formula as a ``NodeList``), and ``SymbolicTransformerRegressor`` (``model/sklearn_wrapper.py``)
  with the ``tree_idx`` argument scripts/patch_symbolicregression.py adds.
* NeSymReS, ``NeuralSymbolicRegressionThatScales`` at 92d7c46: the end of ``Model.fitfunc``
  (``architectures/model.py``).
"""
import copy
import math
from types import SimpleNamespace

import numpy as np

_BINARY = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "pow": np.power}
_UNARY = {"inv": np.reciprocal, "sin": np.sin, "cos": np.cos, "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
          "abs": np.abs, "pow2": lambda u: u ** 2, "pow3": lambda u: u ** 3}


class Node:
    def __init__(self, value, children=None):
        self.value = value
        self.children = children if children else []

    def infix(self):
        if len(self.children) == 0:
            return str(self.value)
        if len(self.children) == 1:
            if self.value in ("pow2", "pow3"):
                return "(" + self.children[0].infix() + ")**" + self.value[-1]
            return self.value + "(" + self.children[0].infix() + ")"
        s = "(" + self.children[0].infix()
        for c in self.children[1:]:
            s = s + " " + str(self.value) + " " + c.infix()
        return s + ")"

    def __len__(self):
        return 1 + sum(len(c) for c in self.children)

    def replace_node_value(self, old_value, new_value):
        if self.value == old_value:
            self.value = new_value
        for child in self.children:
            child.replace_node_value(old_value, new_value)

    def val(self, x):
        if self.value in _BINARY:
            return _BINARY[self.value](*(c.val(x) for c in self.children))
        if self.value in _UNARY:
            return _UNARY[self.value](self.children[0].val(x))
        if str(self.value).startswith("x_"):
            return x[:, int(self.value[2:])]
        return np.full(len(x), float(self.value))


class NodeList:
    """E2E's decoded formula: one tree per output dimension."""

    def __init__(self, nodes):
        self.nodes = list(nodes)

    def infix(self):
        return " | ".join(node.infix() for node in self.nodes)

    def __len__(self):
        return sum(len(node) for node in self.nodes)

    def replace_node_value(self, old_value, new_value):
        for node in self.nodes:
            node.replace_node_value(old_value, new_value)

    def val(self, xs):
        return np.stack([node.val(xs) for node in self.nodes], axis=-1)


def e2e_tree(prefix):
    """A decoded formula from its prefix tokens, e.g. ``"add x_0 mul 2.5 x_1"``; ``|`` separates output dimensions."""
    def read(tokens):
        token = next(tokens)
        arity = 2 if token in _BINARY else 1 if token in _UNARY else 0
        return Node(token, [read(tokens) for _ in range(arity)])

    return NodeList([read(iter(part.split())) for part in prefix.split("|")])


def tree_to_numexpr_fn(tree):
    """``envs/simplifiers.py``: a formula as a function of the columns it was fitted on. A variable beyond them is 0."""
    def numexpr_fn(x):
        with np.errstate(all="ignore"):
            return tree.val(np.pad(x, ((0, 0), (0, E2ERegressor.max_input_dimension - x.shape[1]))))

    return numexpr_fn


class E2ERegressor:
    """``SymbolicTransformerRegressor`` once its transformer and its refinement are done: ``fit`` selects the columns as
    E2E does and files the candidates it is given, ``(refinement_type, prefix)`` in the order of E2E's ranking, written
    on the selected columns ``x_0 ... x_9``. ``candidates=None``: nothing decoded was a formula."""

    max_input_dimension = 10

    def __init__(self, candidates):
        self.candidates = candidates
        self.model = SimpleNamespace(env=SimpleNamespace(simplifier=SimpleNamespace(tree_to_numexpr_fn=tree_to_numexpr_fn)))

    def fit(self, X, Y, verbose=False):
        if not isinstance(X, list):
            X, Y = [X], [Y]
        self.top_k_features = [None for _ in X]
        for i in range(len(X)):
            self.top_k_features[i] = self.get_top_k_features(X[i], Y[i], k=self.max_input_dimension)
            X[i] = X[i][:, self.top_k_features[i]]
        self.tree = {0: None if self.candidates is None else [
            {"refinement_type": kind, "predicted_tree": e2e_tree(prefix), "time": 0.5}
            for kind, prefix in self.candidates]}

    @staticmethod
    def get_top_k_features(X, y, k):
        if y.ndim == 2:
            y = y[:, 0]
        if X.shape[1] <= k:
            return [i for i in range(X.shape[1])]
        scores = np.array([np.corrcoef(column, y)[0, 1] for column in X.T])
        return list(np.argsort(-np.abs(scores))[:k])        # numpy integers, the most correlated column first

    def exchange_tree_features(self):
        for dataset_id, candidates in self.tree.items():
            exchanges = {}
            for i, feature in enumerate(self.top_k_features[dataset_id]):
                exchanges["x_{}".format(i)] = "x_{}".format(feature)
            for candidate in candidates:
                relabelled = copy.deepcopy(candidate["predicted_tree"])
                for old, new in exchanges.items():          # one name after another, in the same tree
                    relabelled.replace_node_value(old, new)
                candidate["relabed_predicted_tree"] = relabelled

    def retrieve_tree(self, refinement_type=None, dataset_idx=0, all_trees=False, with_infos=False, tree_idx=None):
        if tree_idx is not None:
            dataset_idx = tree_idx
        self.exchange_tree_features()
        best_tree = copy.deepcopy(self.tree[dataset_idx])
        if best_tree and refinement_type is not None:
            best_tree = [gen for gen in best_tree if gen["refinement_type"] == refinement_type]
        if not best_tree:
            return {"predicted_tree": None, "refinement_type": None, "time": None} if with_infos else None
        if with_infos:
            return best_tree if all_trees else best_tree[0]
        return [gen["predicted_tree"] for gen in best_tree] if all_trees else best_tree[0]["predicted_tree"]

    def predict(self, X, refinement_type=None, tree_idx=0, batch=False):
        X = X[:, self.top_k_features[tree_idx]]
        tree = self.retrieve_tree(refinement_type=refinement_type, tree_idx=tree_idx)
        return None if tree is None else self.model.env.simplifier.tree_to_numexpr_fn(tree)(X)[:, 0]


def nesymres_output(beams, losses):
    """What NeSymReS's ``fitfunc`` returns for the ``beams`` it fitted (strings, the most likely first) and the mean
    squared error of each fit: the losses are one NaN, no list, when no fit has a finite error."""
    losses = [np.float64(loss) for loss in losses]
    best_preds, best_loss = [], []
    if all(math.isnan(loss) for loss in losses):
        losses, best_loss = float("nan"), None
    else:
        best_preds.append(beams[np.nanargmin(losses)])
        best_loss.append(np.nanmin(losses))
    return {"all_bfgs_preds": list(beams), "all_bfgs_loss": losses,
            "best_bfgs_preds": best_preds, "best_bfgs_loss": best_loss}
