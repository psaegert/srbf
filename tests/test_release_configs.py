"""The release configs (configs/evaluation/release-<tag>/) are what scripts/make_scaling_configs.py writes: each
method's scaling config and the board's keys, one experiment per catalog of every render of the release, each reading
that render's pinned draws, every path under ``{{ROOT}}``. A cluster kit and the timing machine run these files and
differ only in their root."""
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from srbf.releases import RELEASES
from srbf.rungs import RESULT_FILE
from srbf.sweep import Sweep, register_sweep_yaml, resolve_sweeps

ROOT = Path(__file__).parents[1]
TAG = "2026-12"
FOLDER = ROOT / "configs" / "evaluation" / f"release-{TAG}"


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load(path: Path) -> Any:
    register_sweep_yaml()
    return yaml.load(path.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def _parts_of(config: dict[str, Any]) -> list[dict[str, Any]]:
    """The renders a release config reads, in its order: draws folder, manifest pin, catalogs (name -> source)."""
    parts: dict[str, dict[str, Any]] = {}
    for name, experiment in config["experiments"].items():
        source = experiment["data_source"]
        folder = source["draws"]["root"].removeprefix("{{ROOT}}/data/draws/")
        part = parts.setdefault(folder, {"folder": folder, "sha": source["draws"]["manifest_sha256"], "catalogs": {}})
        assert part["sha"] == source["draws"]["manifest_sha256"], f"{name}: two pins for {folder}"
        part["catalogs"][name] = source["catalog"].removeprefix("{{ROOT}}/data/catalogs/")
    return list(parts.values())


@pytest.fixture(scope="module")
def configs() -> dict[str, Any]:
    return {str(path.relative_to(FOLDER)): _load(path) for path in sorted(FOLDER.rglob("*.yaml"))}


def test_the_release_configs_are_what_the_generator_writes(configs):
    generator = _module("make_scaling_configs")
    texts = generator.release_configs(_parts_of(configs["pysr.yaml"]), TAG)
    assert set(texts) == set(configs)
    stale = sorted(name for name, text in texts.items() if (FOLDER / name).read_text() != text)
    assert not stale, f"stale release configs (rerun scripts/make_scaling_configs.py --draws DIR): {stale}"
    assert set(generator.BOARD) <= {name.removesuffix(".yaml") for name in configs}


def test_every_config_reads_the_renders_the_release_pins(configs):
    release = RELEASES[TAG]
    pinned = [(TAG, release.manifest_sha256, release.catalogs)]
    pinned += [(f"{TAG}-{part.name}", part.manifest_sha256, part.catalogs) for part in release.parts]
    for name, config in configs.items():
        parts = _parts_of(config)
        assert [(p["folder"], p["sha"], len(p["catalogs"])) for p in parts] == pinned, name
        assert parts == _parts_of(configs["pysr.yaml"]), f"{name} reads other catalogs than pysr.yaml"


def _strings(node: Any, where: str = ""):
    if isinstance(node, Sweep):
        for i, value in enumerate(node.values):
            yield from _strings(value, f"{where}[{i}]")
    elif isinstance(node, dict):
        for key, value in node.items():
            yield from _strings(value, f"{where}.{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _strings(value, f"{where}[{i}]")
    elif isinstance(node, str):
        yield where, node


def test_every_path_is_under_the_root(configs):
    """A kit sets SRBF_ROOT and nothing else: a path outside {{ROOT}} would differ from machine to machine."""
    outside = [f"{name}{where}: {value}" for name, config in configs.items() for where, value in _strings(config)
               if value.startswith(("/", "~", "./", "../")) or ("/" in value and "{{ROOT}}" in value
                                                                and not value.startswith("{{ROOT}}/"))]
    assert not outside, outside[:5]
    results = {value.rsplit("/", 1)[0] for config in configs.values() for _, value in _strings(config)
               if value.endswith(".pkl")}
    assert all(r.startswith(f"{{{{ROOT}}}}/results/evaluation/release-{TAG}/") for r in results)


#: The methods that run on several threads or processes: each one's config says ``all`` (``threads``; v23's constant
#: fits run in ``refiner_workers`` processes).
MULTI_THREADED = {"dso_dsr.yaml", "gpgomea.yaml", "operon.yaml", "pysr.yaml", "qlattice.yaml", "rilsrols.yaml", "tisr.yaml",
                  "flash-ansr-v23.0-120M.yaml", "flash-ansr-v7.0.yaml"}


def _threads(config: dict[str, Any]) -> set[Any]:
    options = [experiment["model_adapter"].get("options", {}) for experiment in config["experiments"].values()]
    return {json.dumps(o.get("threads", o.get("refiner_workers"))) for o in options}


def test_the_board_keys_and_one_config_per_method(configs):
    """A method has one config for every placement. Its threads are "all", the CPUs a fit may run on, which every row
    records: the timing machine gives a fit all its cores and a packed lane its own CPUs, from the same bytes. A count
    fits one machine only."""
    generator = _module("make_scaling_configs")
    assert set(configs) == {f"{method}.yaml" for method in generator.BOARD}
    first = {name: next(iter(config["experiments"].values()))["model_adapter"] for name, config in configs.items()}
    assert first["pysr.yaml"]["python"] == "{{ROOT}}/envs/pysr/python"
    assert first["pysr.yaml"].get("options") == {"threads": "all"}
    assert first["tisr.yaml"]["env"] == {"LD_LIBRARY_PATH": "{{ROOT}}/envs/tisr/julia-1.12.7/lib/julia"}
    assert first["tisr.yaml"]["startup_timeout"] == 3600
    threads = {name: _threads(config) for name, config in configs.items()}
    assert {name for name, values in threads.items() if values != {"null"}} == MULTI_THREADED
    assert all(threads[name] == {'"all"'} for name in MULTI_THREADED), {n: threads[n] for n in MULTI_THREADED}


#: The adapters that run in this process: they have no worker to restart.
IN_PROCESS = {"e2e", "nesymres", "oracle"}


def test_every_worker_may_fail_a_hundred_times_in_a_row(configs):
    """The default of 1 gives a run up at the second failure in a row and records every later problem as failed."""
    for name, config in configs.items():
        for catalog, experiment in config["experiments"].items():
            adapter = experiment["model_adapter"]
            expected = None if adapter["type"] in IN_PROCESS else 100
            assert adapter.get("max_restarts") == expected, f"{name}: {catalog}"


def test_every_run_checks_whether_the_method_still_works(configs):
    """So a broken machine stops a run and is not recorded as the method's failures."""
    for name, config in configs.items():
        for catalog, experiment in config["experiments"].items():
            assert experiment["runner"].get("check_failures") is True, f"{name}: {catalog}"


def test_the_flash_ansr_models_and_no_other_method_are_judged_after_the_run(configs):
    """They end with thousands of candidates on a GPU. `srbf rejudge` can only judge a method later whose worker has
    `stored`; a run of any other method would stop before its first fit."""
    from srbf.config import build_model_adapter

    def can(name):
        run, *_ = next(iter(resolve_sweeps({"experiments": dict([next(iter(configs[name]["experiments"].items()))])})))
        block = next(iter(run["experiments"].values()))["model_adapter"]
        if block["type"] not in ("flash_ansr_worker", "pysr", "subprocess"):       # it runs in srbf's own process
            return False
        return "\ndef stored(options):" in build_model_adapter(block).worker.read_text()

    later = {name for name, config in configs.items() for experiment in config["experiments"].values()
             if experiment["runner"].get("judge_candidates", True) is False}
    assert later == {name for name in configs if name.startswith("flash-ansr-")} and len(later) == 6
    for name in later:
        assert {experiment["runner"]["judge_candidates"] for experiment in configs[name]["experiments"].values()} == {False}, name
    assert {name for name in configs if can(name)} == later


def test_no_method_is_ended_for_being_slow(configs):
    """Every method that runs in a worker gets srbf's own limits, which no config changes: 25 hours, and 10 minutes without
    work. A method that can stop itself does so before, where it returns its best formula so far."""
    from srbf.config import build_model_adapter
    from srbf.subprocess_adapter import SubprocessAdapter
    from srbf.sweep import resolve_sweeps

    own = {"timeout", "hang_after_idle_s", "hang_idle_cpu_s", "hang_overdue_factor", "hang_overdue_floor_s"}
    workers = 0
    for name, config in configs.items():
        for catalog, experiment in config["experiments"].items():
            assert not own & set(experiment["model_adapter"]), f"{name}: {catalog}"
        if config["experiments"][catalog]["model_adapter"]["type"] not in ("pysr", "subprocess"):
            continue
        run, *_ = next(iter(resolve_sweeps({"experiments": {catalog: config["experiments"][catalog]}})))
        built = build_model_adapter(run["experiments"][catalog]["model_adapter"])
        assert isinstance(built, SubprocessAdapter)
        assert (built.timeout, built.hang_after_idle_s, built.max_restarts) == (25 * 3600, 600, 100), name
        workers += 1
        if name == "pysr.yaml":
            assert built.options["timeout_in_seconds"] == 24 * 3600
    assert workers >= 10


def _ladder_sweeps(node: Any):
    if isinstance(node, Sweep):
        if node.name == "ladder":
            yield list(node.values)
    elif isinstance(node, dict):
        for value in node.values():
            yield from _ladder_sweeps(value)


def _rungs(name: str, config: dict[str, Any]) -> list[int]:
    """A release config's rungs, read as `srbf table` reads them: the budget in each rung's result file name
    (srbf.rungs.RESULT_FILE), the same in every experiment."""
    ladders = set()
    for experiment in config["experiments"].values():
        output = experiment["runner"]["output"]
        names = [str(v).rsplit("/", 1)[-1] for v in (output.values if isinstance(output, Sweep) else [output])]
        unread = [n for n in names if not RESULT_FILE.search(n)]
        assert not unread, f"{name}: srbf table reads no file named like {unread[0]} (srbf.rungs.RUNG_PREFIXES)"
        ladders.add(tuple(int(RESULT_FILE.search(n).group(1)) for n in names))
    assert len(ladders) == 1, f"{name}: {len(ladders)} ladders"
    return list(ladders.pop())


def test_every_board_ladder_steps_by_8_and_ends_on_8_or_16(configs):
    """The board's ladders (docs/running.md, The board's ladders): every rung is 8 times the one before, the last 8 or
    16 times; each rung's result file is one `srbf table` reads, and it names the budget the rung runs (a `ladder`
    sweep of the config holds exactly the rungs)."""
    wrong = {}
    for name, config in configs.items():
        rungs = _rungs(name, config)
        steps = [b / a for a, b in zip(rungs, rungs[1:])]
        if not steps or any(step != 8 for step in steps[:-1]) or steps[-1] not in (8, 16):
            wrong[name] = rungs
        first = next(iter(config["experiments"].values()))
        assert rungs in list(_ladder_sweeps(first)), f"{name}: no ladder sweep runs the budgets its files name, {rungs}"
    assert not wrong, f"ladders that take another step: {wrong}"


def test_a_manifest_the_release_does_not_pin_is_refused(tmp_path):
    generator = _module("make_scaling_configs")
    for folder in (TAG, *(f"{TAG}-{p.name}" for p in RELEASES[TAG].parts)):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "manifest.json").write_text(json.dumps({"catalogs": {}}))
    sha = hashlib.sha256((tmp_path / TAG / "manifest.json").read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match=f"SHA-256 {sha}, but release {TAG} pins {RELEASES[TAG].manifest_sha256}"):
        generator.release_parts(TAG, tmp_path)
    with pytest.raises(SystemExit, match="no manifest"):
        generator.release_parts(TAG, tmp_path / "missing")


def test_the_timing_ladder_writes_results_and_worker_logs_under_its_own_directory(configs):
    """A release config writes its workers' logs beside the board's results; a timing ladder over it writes both under
    results/evaluation/timing/<model>/order/, so a timing run never writes into the board's results."""
    ladder = _module("run_timing_ladder")
    catalog = next(iter(configs["dso_dsr.yaml"]["experiments"]))
    config = {"experiments": {catalog: configs["dso_dsr.yaml"]["experiments"][catalog]}}
    derived = ladder.timing_config(config, [catalog], "dsr", None, None, place="order")["experiments"][catalog]
    timing = "{{ROOT}}/results/evaluation/timing/dsr/order/"
    keys = [key for key in ("worker_log", "hang_log") if key in config["experiments"][catalog]["model_adapter"]]
    assert keys, "dso_dsr.yaml names no worker log: pick a config that does"
    for key in keys:
        board = config["experiments"][catalog]["model_adapter"][key].values
        assert derived["model_adapter"][key].values == [timing + value.rsplit("/", 1)[1] for value in board]
    assert all(value.startswith(timing) for value in derived["runner"]["output"].values)


def test_the_timing_ladder_runs_every_boards_budgets_on_one_order(configs):
    """Every board config is one the timing ladder can run on a timing order: its catalogs share one adapter and one
    runner, the ladder's rungs are the budgets its result files name (not the worker and hang logs swept with them), and
    `srbf run --sweep-filter ladder=N` picks from the derived config the run that has rung N's plan and result file."""
    ladder = _module("run_timing_ladder")
    order = {"file": "order.json", "sha256": "0" * 64}
    for name, config in configs.items():
        rungs, catalogs = _rungs(name, config), list(config["experiments"])
        assert ladder.ladder_of(config, catalogs[0]) == rungs, name
        derived = ladder.order_config(config, {"catalogs": dict.fromkeys(catalogs)}, order, "m", None, None)
        source = derived["experiments"]["order"]["data_source"]
        assert source["catalogs"] == {c: config["experiments"][c]["data_source"] for c in catalogs}, name
        runs = resolve_sweeps(derived["experiments"]["order"])
        assert [labels for _, labels in runs] == [{"ladder": r} for r in rungs], name
        for rung, (run, _) in zip(rungs, runs):
            assert run["data_source"]["plan"] == ladder.plan_path("{{ROOT}}", "m", rung), name
            assert int(RESULT_FILE.search(Path(run["runner"]["output"]).name).group(1)) == rung, name
            files = [run["runner"]["output"], *(run["model_adapter"][k] for k in ("worker_log", "hang_log") if k in run["model_adapter"])]
            assert all(f.startswith("{{ROOT}}/results/evaluation/timing/m/order/") for f in files), (name, files)
        other = {"experiments": {c: config["experiments"][c] for c in catalogs[1:]}}
        with pytest.raises(ValueError, match="name different catalogs: 1, first"):
            ladder.order_config(other, {"catalogs": dict.fromkeys(catalogs)}, order, "m", None, None)


def test_answer_replay_takes_each_methods_block_from_its_board_config(configs):
    """The frozen set, the answer replay and the timing machine read the same bytes: a method that has a board config is
    replayed with that config's block (its first rung), not with an older config's."""
    from srbf.request_replay import worker_blocks
    from srbf.sweep import resolve_sweeps

    blocks = worker_blocks(ROOT)
    for key, name in (("pysr", "pysr.yaml"), ("subprocess:dso", "dso_dsr.yaml"), ("subprocess:qlattice", "qlattice.yaml"),
                      ("subprocess:tisr", "tisr.yaml"), ("subprocess:bingo", "bingo.yaml"),
                      ("flash_ansr_worker", "flash-ansr-v25.0-T8-120M.yaml")):
        first_run = next(iter(resolve_sweeps(configs[name])))[0]
        board = next(iter(first_run["experiments"].values()))["model_adapter"]
        assert blocks[key] == board, f"{key} is replayed with another block than {name}'s"
