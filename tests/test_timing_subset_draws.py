"""A timing subset can be taken from a release's frozen draws: shard 0 of N of each catalog's draws, read in place by
``srbf run --shard 0/N``, so the timed instances are the rows the accuracy runs read. Nothing is copied; the manifest
pins the render, and a config that reads any other render is refused."""
import hashlib
import importlib.util
import json
import os
import sys

import pytest

_HERE = os.path.join(os.path.dirname(__file__), "..", "scripts")
sys.path.insert(0, _HERE)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


freeze = _load("freeze_timing_subset")
ladder = _load("run_timing_ladder")
site_timing = _load("site_timing")


def _render(tmp_path, sizes):
    root = tmp_path / "draws"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps({"catalogs": {e: {"problems": n} for e, n in sizes.items()}}))
    pin = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    return {"root": str(root), "repeat": 1, "manifest_sha256": pin}


def _subset(draws, sizes, shards):
    catalogs = {e: {"size": n, "shard": shards[e], "count": len(range(0, n, shards[e])),
                    "source_row_index": list(range(0, n, shards[e]))} for e, n in sizes.items()}
    return {"draws": draws, "built_from": f"draws:{draws['manifest_sha256']}", "catalogs": catalogs,
            "total_problems": sum(m["count"] for m in catalogs.values())}


def test_a_subset_of_draws_is_shard_0_of_each_catalog_and_its_render_is_checked(tmp_path, capsys):
    sizes, shards = {"big": 1024, "small": 7}, {"big": 160, "small": 2}
    draws = _render(tmp_path, sizes)
    subset = _subset(draws, sizes, shards)
    assert subset["catalogs"]["big"]["source_row_index"] == [0, 160, 320, 480, 640, 800, 960]
    assert freeze.verify(tmp_path, subset) == 0 and "render checked" in capsys.readouterr().out
    broken = json.loads(json.dumps(subset))
    broken["catalogs"]["big"]["source_row_index"] = [1, 161, 321, 481, 641, 801, 961]       # not shard 0
    assert freeze.verify(tmp_path, broken) == 1
    (tmp_path / "draws" / "manifest.json").write_text("{}")                                  # another render
    assert freeze.verify(tmp_path, subset) == 1 and "RENDER DIFFERS" in capsys.readouterr().out


def test_a_render_that_holds_another_size_fails_the_check(tmp_path, capsys):
    draws = _render(tmp_path, {"big": 1000})
    assert freeze.verify(tmp_path, _subset(draws, {"big": 1024}, {"big": 160})) == 1
    assert "SIZE DIFFERS big" in capsys.readouterr().out


def test_the_draws_block_must_pin_its_render():
    with pytest.raises(RuntimeError, match="manifest_sha256 must pin"):
        freeze.draws_of({"data_source": {"draws": {"root": "/r", "repeat": 1}}}, "big")
    with pytest.raises(RuntimeError, match="needs data_source.draws"):
        freeze.draws_of({"data_source": {"catalog": "big"}}, "big")


def _config(draws):
    adapter = {"type": "x", "draws": ladder.Sweep([1, 8], name="ladder")}
    runner = {"output": "{{ROOT}}/results/out/choices_000001.pkl"}
    return {"experiments": {"big": {"data_source": {"catalog": "big.yaml", "draws": dict(draws)}, "model_adapter": adapter,
                                    "runner": runner}}}


def test_units_of_a_draws_subset_read_the_render_in_place_and_shard_it(tmp_path):
    draws = _render(tmp_path, {"big": 1024})
    subset = _subset(draws, {"big": 1024}, {"big": 160})
    out = ladder.timing_config(_config(draws), ["big"], tmp_path, "m", None, None, subset)
    assert out["experiments"]["big"]["data_source"] == {"catalog": "big.yaml", "draws": draws}     # not repointed
    assert ladder.shard_args(subset, "big") == ["--shard", "0/160"]
    assert ladder.shard_args(None, "big") == [] and ladder.shard_args({"catalogs": {}}, "big") == []
    with pytest.raises(KeyError, match="not in the timing subset"):
        ladder.shard_args(subset, "other")


def test_a_config_that_reads_another_render_is_refused(tmp_path):
    draws = _render(tmp_path, {"big": 1024})
    subset = _subset(draws, {"big": 1024}, {"big": 160})
    with pytest.raises(ValueError, match="the timing subset was taken from"):
        ladder.timing_config(_config({**draws, "manifest_sha256": "0" * 64}), ["big"], tmp_path, "m", None, None, subset)
    with pytest.raises(ValueError, match="the timing subset was taken from"):
        ladder.timing_config(_config({**draws, "repeat": 2}), ["big"], tmp_path, "m", None, None, subset)


def test_the_site_finds_a_rung_kept_as_a_shard_file(tmp_path):
    for name in ("choices_000008.shard-0-of-160.pkl", "choices_000064.pkl", "choices_000512.shard-x.pkl"):
        (tmp_path / "big").mkdir(exist_ok=True)
        (tmp_path / "big" / name).write_bytes(b"")
    assert site_timing.rungs_in(tmp_path, "choices_{rung:06d}.pkl") == [8, 64]
