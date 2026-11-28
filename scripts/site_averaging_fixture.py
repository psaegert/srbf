"""Write the cases the results site's averaging must reproduce: results-site/tests/fixtures/averaging_cases.json (problem
sets, each a benchmark of its own) and averaging_nested_cases.json (benchmarks > subsets).

A case lists the subsets of each benchmark ("groups": {n, s1, s2}: problems with a value, sum, sum of squares), each
benchmark's problems ("sizes", which set the weights; absent: its problems with a value), the scale ("normal", or
"rate" for a rate's interval) and the weights' power q (1/2, and 0 and 1 for the sensitivity rows). Each comes with the
reference's result (scripts/site_averaging.py, which loads src/srbf/aggregate.py). tests/test_site_averaging.py checks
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


def _num(x: float | None) -> float | str | None:
    """A number for JSON: an infinite one as the string "inf" or "-inf" (JSON has no infinity)."""
    return x if x is None or math.isfinite(x) else ("inf" if x > 0 else "-inf")


def _out(r: av.Combined | None) -> dict | None:
    return None if r is None else {"mu": r.mu, "lo": _num(r.lo), "hi": _num(r.hi), "se": _num(r.se), "df": r.df, "p": r.p,
                                   "S": r.S, "U": r.U, "n": r.n, "w": r.weights, "sw": r.subset_weights}


def _run(c: dict) -> dict:
    groups = [[av.SetStat(s["n"], s["s1"], s["s2"]) for s in g] for g in c["groups"]]
    c["out"] = _out(av.combine_nested(groups, c["scale"], sizes=c.get("sizes"), q=c["q"]))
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
        c = {"scale": scale, "q": [0.5, 0.5, 0.0, 1.0][i % 4], "groups": groups}
        if i % 3 == 0:   # problems without a value: the weights come from all of them
            c["sizes"] = [g[0]["n"] + rng.choice([0, 0, 1, 7]) for g in groups]
        out.append(c)
    # the edges: every problem the same value, one problem per set, a single set, all at 0 % or 100 %
    out.append({"scale": "rate", "q": 0.5, "groups": [[{"n": 10, "s1": 10.0, "s2": 10.0}], [{"n": 30, "s1": 30.0, "s2": 30.0}], [{"n": 1, "s1": 1.0, "s2": 1.0}]]})
    out.append({"scale": "rate", "q": 0.5, "groups": [[{"n": 20, "s1": 0.0, "s2": 0.0}], [{"n": 3, "s1": 0.0, "s2": 0.0}]]})
    out.append({"scale": "normal", "q": 0.5, "groups": [[{"n": 1, "s1": 3.0, "s2": 9.0}], [{"n": 3, "s1": 3.0, "s2": 5.0}]]})
    out.append({"scale": "normal", "q": 0.5, "groups": [[{"n": 25, "s1": 12.5, "s2": 9.0}]]})
    out.append({"scale": "normal", "q": 0.5, "groups": [[{"n": 1, "s1": 3.0, "s2": 9.0}], [{"n": 1, "s1": 4.0, "s2": 16.0}]]})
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
        c = {"scale": scale, "q": [0.5, 0.0, 0.5, 1.0][i % 4], "groups": groups}
        if i % 3 == 1:
            c["sizes"] = [sum(s["n"] for s in g) + rng.choice([0, 2, 30]) for g in groups]
        out.append(c)
    out.append({"scale": "rate", "q": 0.5, "groups": [[{"n": 10, "s1": 0.0, "s2": 0.0}, {"n": 4, "s1": 0.0, "s2": 0.0}], [{"n": 3, "s1": 1.0, "s2": 1.0}]]})
    out.append({"scale": "rate", "q": 0.5, "groups": [[{"n": 50, "s1": 0.0, "s2": 0.0}, {"n": 50, "s1": 50.0, "s2": 50.0}], [{"n": 20, "s1": 9.0, "s2": 9.0}]]})
    out.append({"scale": "rate", "q": 0.5, "groups": [[{"n": 30, "s1": 6.0, "s2": 6.0}, {"n": 12, "s1": 7.0, "s2": 7.0}, {"n": 1, "s1": 1.0, "s2": 1.0}]]})
    out.append({"scale": "normal", "q": 0.5, "groups": [[{"n": 10, "s1": 10.0, "s2": 19.0}, {"n": 10, "s1": 30.0, "s2": 99.0}], [{"n": 5, "s1": 25.0, "s2": 129.0}]]})
    out.append({"scale": "normal", "q": 0.5, "groups": [[{"n": 1, "s1": 3.0, "s2": 9.0}, {"n": 1, "s1": 5.0, "s2": 25.0}], [{"n": 4, "s1": 4.0, "s2": 6.0}]]})
    out.append({"scale": "normal", "q": 0.5, "groups": [[{"n": 1, "s1": 3.0, "s2": 9.0}, {"n": 6, "s1": 5.0, "s2": 25.0}], [{"n": 1, "s1": 4.0, "s2": 16.0}]]})
    return [_run(c) for c in out]


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    for path, make in ((OUT, cases), (OUT_NESTED, nested_cases)):
        with open(path, "w") as fh:
            json.dump(make(), fh, indent=1)
            fh.write("\n")
        print(path)
