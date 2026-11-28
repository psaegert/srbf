"""scripts/averaging_simulation.py coverage: the mean's interval as srbf computes it, on the settings docs/averaging.md
reports ("Known limitation: the intervals of means"). The documented numbers come from this mode, one run per seed."""
import importlib.util
import os
import sys

import pytest

from srbf import aggregate as ag

_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "averaging_simulation.py")
_SPEC = importlib.util.spec_from_file_location("averaging_simulation", _PATH)
sim = importlib.util.module_from_spec(_SPEC)
sys.modules["averaging_simulation"] = sim
_SPEC.loader.exec_module(sim)


def test_the_coverage_settings_are_the_documented_ones():
    assert [len(sim.structure(k)) for k in sim.KINDS3] == [145, 29, 145]
    assert [sum(map(len, sim.structure(k))) for k in sim.KINDS3] == [255, 38, 255]
    tiny = [n for g in sim.structure("tiny") for n in g]
    assert sum(n <= 4 for n in tiny) / len(tiny) > 0.7                      # dominated by subsets of 1 to 4 problems
    assert len(sim.SPREADS) * len(sim.SDS) * len(sim.KINDS3) == 60


def test_a_draw_is_reproducible_and_scored_against_the_intervals_own_target():
    args = ("small", 1.0, 1.0, "lognormal-1", 0, 3, 13)
    one, two = sim.coverage_task(args), sim.coverage_task(args)
    assert one == two                                                         # the seed fixes every number
    assert sim.coverage_task(args[:-1] + (20261128,))["est"] != one["est"]    # the other seed draws afresh
    assert len(one["hit"]) == 3 and all(h in (0.0, 1.0) for h in one["hit"])
    summary = sim.coverage_summary([one])
    row = summary["settings"][0]
    assert row["setting"] == ["small", 1.0, 1.0, "lognormal-1"] and row["R"] == 3
    assert row["cover"] == pytest.approx(sum(one["hit"]) / 3) and row["width"] > 0
    assert summary["by_spread"] == {"lognormal-1": {"min": row["cover"], "max": row["cover"]}}


def test_the_mode_measures_srbfs_own_average():
    """The interval scored is combine_nested's, nothing else."""
    calls = []
    real = ag.combine_nested

    def spy(groups, scale="normal"):
        calls.append(scale)
        return real(groups, scale)
    ag.combine_nested = spy
    try:
        sim.coverage_task(("small", 1.0, 0.0, "equal", 1, 2, 13))
    finally:
        ag.combine_nested = real
    assert calls == ["normal", "normal"]
