"""The site's time axis averages each benchmark's mean fit time over the benchmarks like every other number on the site
(owner 2026-11-28): a benchmark weighs the square root of its number of problems in the sample; the catalogs of a
benchmark split over several are its subsets (benchmarks > subsets > problems)."""
import importlib.util
import os
import sys

import numpy as np
import pytest

_HERE = os.path.join(os.path.dirname(__file__), "..", "scripts")
sys.path.insert(0, _HERE)
_SPEC = importlib.util.spec_from_file_location("site_timing", os.path.join(_HERE, "site_timing.py"))
site_timing = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(site_timing)


def test_one_catalog_is_its_mean():
    assert site_timing.over_sets({"a": np.array([1.0, 2.0, 6.0])}) == pytest.approx(3.0)


def test_a_large_catalog_weighs_the_square_root_of_its_problems():
    rng = np.random.default_rng(0)
    big = rng.normal(10.0, 1.0, 200)                                  # one slow catalog with many problems
    small = [rng.normal(1.0, 0.1, 9) for _ in range(5)]               # five fast ones with a few each
    pooled = np.concatenate([big] + small).mean()
    t = site_timing.over_sets({"big": big, **{f"small{i}": x for i, x in enumerate(small)}})
    want = (200 ** 0.5 * big.mean() + sum(3 * x.mean() for x in small)) / (200 ** 0.5 + 15)
    assert t == pytest.approx(want, rel=1e-12) and t < pooled
    # unanswered problems count in the weights: the sample's problems, not the times
    assert site_timing.over_sets({"a": np.array([1.0]), "b": np.array([2.0, 2.0])}, sizes={"a": 8, "b": 2}) == pytest.approx(
        (8 ** 0.5 * 1.0 + 2 ** 0.5 * 2.0) / (8 ** 0.5 + 2 ** 0.5))


def test_no_timed_problem_is_no_time():
    assert site_timing.over_sets({"a": np.array([])}) is None


def test_the_catalogs_of_one_benchmark_are_its_subsets():
    from site_averaging import SetStat, combine, combine_nested

    times = {"feynman": np.array([1.0, 2.0]), "feynman-points": np.array([3.0, 4.0, 5.0]), "nguyen": np.array([0.5, 0.7])}
    manifest = {"feynman": {"size": 2, "benchmark": "feynman"}, "feynman-points": {"size": 3, "benchmark": "feynman"},
                "nguyen": {"size": 2}}
    benchmarks = site_timing.benchmarks_of(manifest)
    assert benchmarks == {"feynman": "feynman", "feynman-points": "feynman", "nguyen": "nguyen"}
    want = combine_nested([[SetStat(2, 3.0, 5.0), SetStat(3, 12.0, 50.0)], [SetStat(2, 1.2, 0.74)]], "normal").mu   # nested by hand
    assert site_timing.over_sets(times, benchmarks) == pytest.approx(want)
    apart = site_timing.over_sets(times)                                                # each catalog its own benchmark
    assert apart == pytest.approx(combine([SetStat(2, 3.0, 5.0), SetStat(3, 12.0, 50.0), SetStat(2, 1.2, 0.74)], "normal").mu)
    assert apart != pytest.approx(want, abs=1e-6)     # feynman's two catalogs differ: close to apart, not equal
    assert site_timing.over_sets(times, {c: c for c in times}) == apart


def test_the_time_axis_counts_the_problem_types_equally():
    """With problem types the seconds average like every other number: the types present count equally, a benchmark's
    problems weigh 1 / sqrt(its problems in the sample) within each, unanswered problems count in the weights; with
    one type the seconds are the square-root average's."""
    from site_averaging import average

    times = {"a": np.array([1.0, 2.0, 3.0]), "b": np.array([10.0, 20.0]), "c": np.array([5.0])}
    kinds = {"a": ["synthetic", "synthetic", "measured"], "b": ["measured", "measured"], "c": ["scientific"]}
    sizes = {"a": 4, "b": 2, "c": 1}
    kind_sizes = {"a": {"synthetic": 3, "measured": 1}, "b": {"measured": 2}, "c": {"scientific": 1}}   # a: one synthetic unanswered
    got = site_timing.over_sets(times, None, None, sizes, kinds, kind_sizes)
    # synthetic: a alone; measured: a 1 / sqrt(4) against b 2 / sqrt(2); scientific: c alone
    wa, wb = 1 / 2, 2 / np.sqrt(2)
    assert got == pytest.approx((1.5 + (wa * 3.0 + wb * 15.0) / (wa + wb) + 5.0) / 3)
    problems = {"a": [[1.0], [2.0], [None], [3.0]], "b": [[10.0], [20.0]], "c": [[5.0]]}
    ref = average(problems, "mean", types={"a": ["synthetic", "synthetic", "synthetic", "measured"], "b": kinds["b"], "c": kinds["c"]})
    assert got == pytest.approx(ref.value, rel=1e-12)
    one = {c: ["measured"] * len(t) for c, t in times.items()}
    assert site_timing.over_sets(times, None, None, sizes, one) == site_timing.over_sets(times, None, None, sizes)


def test_the_manifest_records_each_problems_type():
    import freeze_timing_subset as freeze

    assert freeze.type_record(["measured", "synthetic", "measured"]) == {"names": ["measured", "synthetic"], "rows": [0, 1, 0]}
    assert freeze.type_record("scientific") == {"names": ["scientific"]} and freeze.type_record(None) == {"names": [None]}
    meta = {"types": freeze.type_record(["measured", "synthetic"])}
    assert [site_timing.type_of_row("x", meta)(r) for r in (0, 1)] == ["measured", "synthetic"]
    assert site_timing.type_of_row("x", {})(5) is None
    assert site_timing.typed({"x": meta}) and not site_timing.typed({"x": {"types": {"names": [None]}}, "y": {}})


def _rung_file(path, rows, times, meta=None):
    import pickle

    path.parent.mkdir(parents=True, exist_ok=True)
    snap = {"eval_row_index": list(rows), "fit_time": list(times), "prediction_success": [True] * len(rows), "error": [None] * len(rows)}
    if meta is not None:
        snap["__meta__"] = meta
    with open(path, "wb") as fh:
        pickle.dump(snap, fh)


def test_a_shard_of_the_whole_catalog_is_timed_on_the_subsets_rows(tmp_path):
    """The timing subset is shard 0 of N of each catalog. A ladder run with ``srbf run --shard`` on the whole catalog names
    the catalog's rows (0, 40, 80), not the subset's (0, 1, 2): its times sit at the subset's positions, none dropped,
    and a row outside the subset makes the catalog short instead of vanishing."""
    import timing_readout

    entry = {"size": 120, "shard": 40, "count": 3, "weight": 1.0, "source_row_index": [0, 40, 80]}
    stem = tmp_path / "res" / "m" / "cat" / "choices_000008.pkl"
    from srbf.shards import shard_output_path
    _rung_file(tmp_path / shard_output_path(str(stem), 0, 40), [0, 40, 80], [1.0, 2.0, 4.0],
               meta={"shard": {"index": 0, "count": 40}})
    cols, missing, short = timing_readout.load_rung(tmp_path, "res", "m", {"cat": entry}, 8, "choices_{rung:06d}.pkl", True)
    assert not missing and not short and list(cols["cat"]["fit_time"]) == [1.0, 2.0, 4.0]
    _rung_file(tmp_path / "res" / "m" / "frozen" / "choices_000008.pkl", [0, 1, 2], [1.0, 2.0, 4.0])   # the subset's own file
    cols, _, short = timing_readout.load_rung(tmp_path, "res", "m", {"frozen": entry}, 8, "choices_{rung:06d}.pkl", False)
    assert not short and list(cols["frozen"]["fit_time"]) == [1.0, 2.0, 4.0]
    _rung_file(tmp_path / "res" / "m" / "other" / "choices_000008.pkl", [0, 41, 80], [1.0, 2.0, 4.0],
               meta={"shard": {"index": 0, "count": 40}})
    cols, _, short = timing_readout.load_rung(tmp_path, "res", "m", {"other": entry}, 8, "choices_{rung:06d}.pkl", False)
    assert short and "not in the subset" in short[0] and np.isnan(cols["other"]["fit_time"][1])


def test_the_note_names_the_sample_the_manifest_holds_and_the_machine():
    assert "262 problems" in site_timing.note([], 262) and site_timing.REFERENCE_MACHINE in site_timing.note([], 262)
    text = site_timing.note(["PySR"], 1256, machine="a laptop (8 cores)")
    assert "a laptop (8 cores)" in text and "1,256 problems" in text and "262" not in text and "PySR was run on all" in text
