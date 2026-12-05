"""Write the cases the results site's averaging must reproduce: results-site/tests/fixtures/averaging_cases.json (problem
sets, each a benchmark of its own), averaging_nested_cases.json (benchmarks > subsets) and averaging_typed_cases.json
(benchmarks > types > subsets: the four problem types counted equally, benchmarks split across types, missing types,
a single type; and the weights a distribution gives its parts).

A case lists the subsets of each benchmark ("groups": {n, s1, s2}: problems with a value, sum, sum of squares), each
benchmark's problems ("sizes", which set the weights; absent: its problems with a value) and the scale ("normal", or
"rate" for a rate's interval); the weights are the square roots the site uses. Each comes with the reference's result (scripts/site_averaging.py, which loads src/srbf/aggregate.py). tests/test_site_averaging.py checks
that the files are current; results-site/tests/site_v2.spec.mjs runs the explorer's own functions on the same cases and
compares.

    python scripts/site_averaging_fixture.py
"""
from __future__ import annotations

import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
import site_averaging as av  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results-site", "tests", "fixtures", "averaging_cases.json")
OUT_NESTED = os.path.join(os.path.dirname(__file__), "..", "results-site", "tests", "fixtures", "averaging_nested_cases.json")
OUT_TYPED = os.path.join(os.path.dirname(__file__), "..", "results-site", "tests", "fixtures", "averaging_typed_cases.json")


def _num(x: float | None) -> float | str | None:
    """A number for JSON: an infinite one as the string "inf" or "-inf" (JSON has no infinity)."""
    return x if x is None or math.isfinite(x) else ("inf" if x > 0 else "-inf")


def _out(r: av.Combined | None) -> dict | None:
    return None if r is None else {"mu": r.mu, "lo": _num(r.lo), "hi": _num(r.hi), "se": _num(r.se), "df": r.df, "p": r.p,
                                   "S": r.S, "U": r.U, "n": r.n, "w": r.weights, "sw": r.subset_weights}


def _run(c: dict) -> dict:
    groups = [[av.SetStat(s["n"], s["s1"], s["s2"]) for s in g] for g in c["groups"]]
    c["out"] = _out(av.combine_nested(groups, c["scale"], sizes=c.get("sizes")))
    return c


def cases() -> list[dict]:
    """Problem sets, each a benchmark of one subset: 1 to 29 sets of 1 to 5,301 problems."""
    rng = random.Random(20261128)
    out: list[dict] = []
    for i in range(40):
        scale = "rate" if i % 2 == 0 else "normal"
        groups = []
        for _ in range(rng.choice([1, 2, 3, 5, 12, 29])):
            n = rng.choice([1, 2, 3, 8, 40, 200, 5301])
            if scale == "rate":
                p = rng.choice([0.001, 0.05, 0.3, 0.8, 0.99])
                vals = [1.0 if rng.random() < p else (0.5 if rng.random() < 0.1 else 0.0) for _ in range(n)]
            else:
                mu = rng.gauss(-6, 3)
                vals = [rng.gauss(mu, 2.5) for _ in range(n)]
            groups.append([{"n": n, "s1": sum(vals), "s2": sum(v * v for v in vals)}])
        c: dict = {"scale": scale, "groups": groups}
        if i % 3 == 0:   # problems without a value: the weights come from all of them
            c["sizes"] = [g[0]["n"] + rng.choice([0, 0, 1, 7]) for g in groups]
        out.append(c)
    # the edges: every problem the same value, one problem per set, a single set, all at 0 % or 100 %
    out.append({"scale": "rate", "groups": [[{"n": 10, "s1": 10.0, "s2": 10.0}], [{"n": 30, "s1": 30.0, "s2": 30.0}], [{"n": 1, "s1": 1.0, "s2": 1.0}]]})
    out.append({"scale": "rate", "groups": [[{"n": 20, "s1": 0.0, "s2": 0.0}], [{"n": 3, "s1": 0.0, "s2": 0.0}]]})
    out.append({"scale": "normal", "groups": [[{"n": 1, "s1": 3.0, "s2": 9.0}], [{"n": 3, "s1": 3.0, "s2": 5.0}]]})
    out.append({"scale": "normal", "groups": [[{"n": 25, "s1": 12.5, "s2": 9.0}]]})
    out.append({"scale": "normal", "groups": [[{"n": 1, "s1": 3.0, "s2": 9.0}], [{"n": 1, "s1": 4.0, "s2": 16.0}]]})
    return [_run(c) for c in out]


def nested_cases() -> list[dict]:
    """Random benchmarks > subsets: up to 40 benchmarks of 1 to 12 subsets, subsets that are alike, that differ, and
    the edges (all at 0 % or 100 %, opposite ends, single-problem subsets, one problem)."""
    rng = random.Random(20261129)
    out: list[dict] = []
    for i in range(48):
        scale = "rate" if i % 2 == 0 else "normal"
        spread_b, spread_s = rng.choice([0.0, 0.5, 2.0]), rng.choice([0.0, 0.3, 1.5, 4.0])
        base = rng.choice([0.002, 0.05, 0.3, 0.7, 0.97, 0.999]) if scale == "rate" else rng.gauss(-4, 2)
        groups = []
        for _ in range(rng.choice([1, 2, 3, 6, 17, 40])):
            b = rng.gauss(0, spread_b)
            g = []
            for _ in range(rng.choice([1, 1, 1, 2, 3, 5, 12])):
                n, u = rng.choice([1, 1, 2, 3, 8, 40, 200, 1500]), b + rng.gauss(0, spread_s)
                if scale == "rate":
                    p = 1 / (1 + math.exp(-(math.log(base / (1 - base)) + u)))
                    vals = [1.0 if rng.random() < p else (0.5 if rng.random() < 0.05 else 0.0) for _ in range(n)]
                else:
                    vals = [rng.gauss(base + u, 1.5) for _ in range(n)]
                g.append({"n": n, "s1": sum(vals), "s2": sum(v * v for v in vals)})
            groups.append(g)
        c: dict = {"scale": scale, "groups": groups}
        if i % 3 == 1:
            c["sizes"] = [sum(s["n"] for s in g) + rng.choice([0, 2, 30]) for g in groups]
        out.append(c)
    out.append({"scale": "rate", "groups": [[{"n": 10, "s1": 0.0, "s2": 0.0}, {"n": 4, "s1": 0.0, "s2": 0.0}], [{"n": 3, "s1": 1.0, "s2": 1.0}]]})
    out.append({"scale": "rate", "groups": [[{"n": 50, "s1": 0.0, "s2": 0.0}, {"n": 50, "s1": 50.0, "s2": 50.0}], [{"n": 20, "s1": 9.0, "s2": 9.0}]]})
    out.append({"scale": "rate", "groups": [[{"n": 30, "s1": 6.0, "s2": 6.0}, {"n": 12, "s1": 7.0, "s2": 7.0}, {"n": 1, "s1": 1.0, "s2": 1.0}]]})
    out.append({"scale": "normal", "groups": [[{"n": 10, "s1": 10.0, "s2": 19.0}, {"n": 10, "s1": 30.0, "s2": 99.0}], [{"n": 5, "s1": 25.0, "s2": 129.0}]]})
    out.append({"scale": "normal", "groups": [[{"n": 1, "s1": 3.0, "s2": 9.0}, {"n": 1, "s1": 5.0, "s2": 25.0}], [{"n": 4, "s1": 4.0, "s2": 6.0}]]})
    out.append({"scale": "normal", "groups": [[{"n": 1, "s1": 3.0, "s2": 9.0}, {"n": 6, "s1": 5.0, "s2": 25.0}], [{"n": 1, "s1": 4.0, "s2": 16.0}]]})
    return [_run(c) for c in out]


def _run_typed(c: dict) -> dict:
    """A typed case: each subset part carries its type ("t", None for a missing one) and its problems in the average
    ("z", with a value or not); "N" and "NT" are each benchmark's problems and those of each type, as the page's
    grouping gives them."""
    groups = [[av.SetStat(s["n"], s["s1"], s["s2"]) for s in g] for g in c["groups"]]
    types = [[s["t"] for s in g] for g in c["groups"]]
    psizes = [[s["z"] for s in g] for g in c["groups"]]
    c["N"] = [sum(z) for z in psizes]
    c["NT"] = [{} for _ in psizes]
    for nt, g in zip(c["NT"], c["groups"]):
        for s in g:
            nt[s["t"] or av.UNTYPED] = nt.get(s["t"] or av.UNTYPED, 0) + s["z"]
    out = av.combine_nested(groups, c["scale"], types=types, part_sizes=psizes)
    c["out"] = _out(out)
    if out is not None:
        c["out"]["types"] = out.type_shares
    return c


def _median_weights(rng: random.Random) -> dict:
    """A distribution's weights: random benchmarks of typed subsets, each problem with a value or none; the reference's
    median (srbf.aggregate.average, "median") gives each benchmark's and each subset's weight, which the page's
    partWeights must give its parts."""
    problems: dict[str, list[list[float | None]]] = {}
    benchmarks: dict[str, str] = {}
    subsets: dict[str, list[str]] = {}
    types: dict[str, list[str | None]] = {}
    kinds = rng.choice([av.PROBLEM_TYPES, av.PROBLEM_TYPES[:2], ("measured",), ("scientific", None)])
    for i in range(rng.choice([2, 5, 12])):
        n = rng.choice([1, 2, 6, 30])
        name = f"c{i}"
        benchmarks[name] = f"b{rng.randrange(4)}"
        problems[name] = [[rng.gauss(0, 1)] if rng.random() < 0.85 else [None] for _ in range(n)]
        subsets[name] = [rng.choice(["x", "y"]) for _ in range(n)]
        types[name] = [rng.choice(kinds) for _ in range(n)]
    got = av.average(problems, "median", benchmarks=benchmarks, subsets=subsets, types=types)
    parts: dict[tuple[str, str, str], int] = {}
    size: dict[str, int] = {}
    tsize: dict[str, dict[str, int]] = {}
    for c, rows in problems.items():
        b = benchmarks[c]
        for runs, u, kind in zip(rows, subsets[c], types[c]):
            t = kind or av.UNTYPED
            size[b] = size.get(b, 0) + 1
            tsize.setdefault(b, {})[t] = tsize.setdefault(b, {}).get(t, 0) + 1
            if runs[0] is not None:
                parts[(b, u, t)] = parts.get((b, u, t), 0) + 1
    T = len({t for tz in tsize.values() for t, n in tz.items() if n > 0})
    return {"parts": [{"b": b, "u": u, "t": t, "tot": n} for (b, u, t), n in parts.items()], "size": size, "tsize": tsize,
            "T": T, "weights": None if got is None else got.weights, "subset_weights": None if got is None else got.subset_weights}


def typed_cases() -> dict:
    """Benchmarks > types > subsets: up to 40 benchmarks, each part of a subset one of the four types or none, benchmarks
    split across two or more types, parts whose problems have no value, the four types, two, one; and the edges (one
    problem in a type, a type whose problems have no value, every rate at 0 or 100 %)."""
    rng = random.Random(20261201)
    out: list[dict] = []
    for i in range(60):
        scale = "rate" if i % 2 == 0 else "normal"
        kinds = [av.PROBLEM_TYPES, av.PROBLEM_TYPES, av.PROBLEM_TYPES[:2], ("measured",), ("synthetic", None), (None,)][i % 6]
        base = rng.choice([0.01, 0.2, 0.6, 0.95]) if scale == "rate" else rng.gauss(-3, 2)
        groups = []
        for _ in range(rng.choice([1, 2, 4, 9, 23, 40])):
            spread = rng.gauss(0, 1.0)
            own = rng.sample(list(kinds), k=min(len(kinds), rng.choice([1, 1, 1, 2, 3])))
            g = []
            for _ in range(rng.choice([1, 1, 2, 3, 6])):
                for t in own if rng.random() < 0.5 else own[:1]:
                    n = rng.choice([0, 1, 1, 2, 3, 8, 40, 300])
                    u = spread + rng.gauss(0, 0.8) + (PROBLEM_SHIFT.get(t, 0.0))
                    if scale == "rate":
                        p = 1 / (1 + math.exp(-(math.log(base / (1 - base)) + u)))
                        vals = [1.0 if rng.random() < p else (0.5 if rng.random() < 0.05 else 0.0) for _ in range(n)]
                    else:
                        vals = [rng.gauss(base + u, 1.2) for _ in range(n)]
                    g.append({"n": n, "s1": sum(vals), "s2": sum(v * v for v in vals), "t": t, "z": n + rng.choice([0, 0, 1, 5])})
            groups.append(g)
        out.append({"scale": scale, "groups": groups})
    T = lambda n, s1, t, z=None: {"n": n, "s1": float(s1), "s2": float(s1) if n and s1 in (0, n) else float(s1) * 1.5, "t": t, "z": z if z is not None else n}   # noqa: E731
    out.append({"scale": "rate", "groups": [[T(10, 10, "synthetic"), T(4, 0, "measured")], [T(1, 1, "measured")], [T(3, 3, "scientific")]]})
    out.append({"scale": "rate", "groups": [[T(20, 0, "synthetic")], [T(5, 0, "handcrafted"), T(0, 0, "measured", 7)]]})
    out.append({"scale": "normal", "groups": [[T(1, 3, "measured")], [T(4, 4, "measured"), T(9, 2, "synthetic")], [T(1, 2, "scientific")]]})
    out.append({"scale": "normal", "groups": [[T(1, 3, "measured")], [T(1, 4, "scientific")]]})
    out.append({"scale": "normal", "groups": [[T(6, 3, None), T(6, 5, "synthetic")], [T(2, 1, None)]]})
    out.append({"scale": "normal", "groups": [[T(0, 0, "synthetic", 4)], [T(0, 0, "measured", 2)]]})
    rng2 = random.Random(20261202)
    return {"cases": [_run_typed(c) for c in out], "weights": [_median_weights(rng2) for _ in range(30)]}


#: A type's shift in the typed cases' values, so that the types differ.
PROBLEM_SHIFT = {"synthetic": 0.0, "scientific": 1.0, "handcrafted": -1.0, "measured": 2.0}


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    for path, make in ((OUT, cases), (OUT_NESTED, nested_cases), (OUT_TYPED, typed_cases)):
        with open(path, "w") as fh:
            json.dump(make(), fh, indent=1)
            fh.write("\n")
        print(path)
