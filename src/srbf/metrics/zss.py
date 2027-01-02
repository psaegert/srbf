"""ZSS-based tree similarity metrics used during evaluation."""

from __future__ import annotations

from typing import Iterator, Mapping, NamedTuple, Sequence

import editdistance
import numpy as np
from zss import Node

# Entries of one table of forest distances (8 bytes each): a wider set of subtrees is worked through in blocks.
TABLE_ENTRIES = 2 ** 25


def build_tree(prefix_expression: Sequence[str], operators: Mapping[str, int]) -> Node:
    """Convert a prefix expression into a ``zss.Node`` tree."""
    stack: list[Node] = []

    for token in reversed(prefix_expression):
        node = Node(token, [stack.pop() for _ in range(operators.get(token, 0))])
        stack.append(node)

    if not stack:
        raise ValueError("prefix_expression must contain at least one token")

    return stack[0]


class _Tree(NamedTuple):
    """A tree in post-order: the label of every node, the position of its leftmost leaf, and the keyroots (of the nodes
    that share a leftmost leaf the highest one, in ascending order)."""

    labels: list[str]
    first: np.ndarray
    keyroots: list[int]


def _post_order(root: Node, mirrored: bool) -> _Tree:
    """``root``'s tree in post-order, or that of its mirror image."""
    nodes, stack = [], [root]
    while stack:                                   # the post-order backwards: a node, then its last child's subtree
        node = stack.pop()
        nodes.append(node)
        stack.extend(reversed(node.children) if mirrored else node.children)
    nodes.reverse()
    first: list[int] = []
    sizes: list[int] = []
    for i, node in enumerate(nodes):
        size = 1 + sum(sizes.pop() for _ in node.children)
        sizes.append(size)
        first.append(i - size + 1)
    highest = {leaf: i for i, leaf in enumerate(first)}
    return _Tree([str(node.label) for node in nodes], np.array(first), sorted(highest.values()))


class _Block(NamedTuple):
    """Keyroot subtrees of the second tree side by side. Each has a column for the empty forest, then one per node."""

    node: np.ndarray        # the node of each column (0 for the empty forest)
    empty: np.ndarray       # the columns of the empty forests
    path: np.ndarray        # is the node on the way from its keyroot to that one's leftmost leaf?
    before: np.ndarray      # the column of the forest left of the node's own subtree
    base: np.ndarray        # what inserting the forest costs
    shift: np.ndarray       # base, plus a step from subtree to subtree that no distance reaches
    levels: list[slice]     # the subtrees, those first that contain no other keyroot


def _blocks(tree: _Tree, insert: np.ndarray, step: int, width: int) -> Iterator[_Block]:
    """The keyroot subtrees of ``tree`` in blocks of about ``width`` columns, each subtree after those inside it."""
    level: dict[int, int] = {}
    stack: list[int] = []
    for k in tree.keyroots:
        inside = 0
        while stack and stack[-1] >= tree.first[k]:
            inside = max(inside, level[stack.pop()] + 1)
        level[k] = inside
        stack.append(k)
    order = sorted(tree.keyroots, key=lambda k: (level[k], k))
    while order:
        parts: list[tuple[np.ndarray, ...]] = []
        levels, start, end, height = [], 0, 0, level[order[0]]
        while order and (end == 0 or end + order[0] - tree.first[order[0]] + 2 <= width):
            k = order.pop(0)
            nodes = np.arange(tree.first[k], k + 1)
            if level[k] != height:
                levels.append(slice(start, end))
                start, height = end, level[k]
            offset = tree.first[nodes] - tree.first[k]
            base = np.concatenate([[0], np.cumsum(insert[nodes])])
            parts.append((np.concatenate([[0], nodes]), np.arange(len(nodes) + 1) == 0, np.concatenate([[False], offset == 0]),
                          end + np.concatenate([[0], offset]), base, base + len(parts) * step))
            end += len(nodes) + 1
        levels.append(slice(start, end))
        node, empty, path, before, base, shift = (np.concatenate(column) for column in zip(*parts))
        yield _Block(node, empty, path, before, base, shift, levels)


def _tree_distance(root1: Node, root2: Node) -> int:
    """Zhang and Shasha's edit distance of two ordered trees, with the costs of ``zss.simple_distance``.

    Their recurrence, a row at a time: a row holds the distances of one forest of the first tree to the forests of many
    subtrees of the second. The distance of two mirrored trees is the trees' own, so the cheaper of the two is computed.
    """
    pairs = [(_post_order(root1, mirrored), _post_order(root2, mirrored)) for mirrored in (False, True)]
    one, two = min(pairs, key=lambda pair: np.prod([float(sum(k - t.first[k] + 2 for k in t.keyroots)) for t in pair]))
    names = sorted({*one.labels, *two.labels})
    at = {name: i for i, name in enumerate(names)}
    relabel = np.array([[editdistance.eval(a, b) for b in names] for a in names])
    length = np.array([len(name) for name in names])
    label1, label2 = np.array([at[t] for t in one.labels]), np.array([at[t] for t in two.labels])
    remove, insert = length[label1], length[label2]
    tree = np.zeros((len(label1), len(label2)), dtype=np.int64)          # the distances of all pairs of subtrees

    longest = max(k - one.first[k] + 2 for k in one.keyroots)
    blocks = list(_blocks(two, insert, int(remove.sum() + insert.sum()) + 1, TABLE_ENTRIES // longest))
    for k in one.keyroots:
        first = one.first[k]
        for block in blocks:
            table = np.empty((k - first + 2, len(block.node)), dtype=np.int64)
            table[0] = block.base
            for row, x in enumerate(range(first, k + 1), start=1):
                removed = table[row - 1] + remove[x]                      # x is removed
                left = table[one.first[x] - first][block.before]          # x's subtree becomes the column's subtree
                if one.first[x] > first:
                    parts = [slice(None)]                                 # those distances are known from earlier keyroots
                    kept = left + tree[x, block.node]
                else:
                    parts = block.levels                                  # those of a level come from the level before it
                    paired = np.empty_like(removed)
                    paired[1:] = table[row - 1][:-1] + relabel[label1[x], label2[block.node[1:]]]
                for part in parts:
                    if one.first[x] == first:
                        kept = np.where(block.path[part], paired[part], left[part] + tree[x, block.node[part]])
                    best = np.where(block.empty[part], removed[part], np.minimum(removed[part], kept))
                    best = np.minimum.accumulate(best - block.shift[part]) + block.shift[part]      # nodes are inserted
                    table[row, part] = best
                    if one.first[x] == first:
                        path = block.path[part]
                        tree[x, block.node[part][path]] = best[path]
    return int(tree[-1, -1])


def zss_tree_edit_distance(
    expression1: Sequence[str],
    expression2: Sequence[str],
    operators: Mapping[str, int],
) -> float:
    """Compute the Zhang-Shasha tree edit distance between two prefix expressions."""
    if len(expression1) == 0:
        expression1 = ["<EMPTY>"]
    if len(expression2) == 0:
        expression2 = ["<EMPTY>"]

    return float(_tree_distance(build_tree(expression1, operators), build_tree(expression2, operators)))


__all__ = ["build_tree", "zss_tree_edit_distance"]
