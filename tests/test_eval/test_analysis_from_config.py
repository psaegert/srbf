"""``srbf analyze -c``: the run manifest derived from a run config (experiments x sweep rungs whose
outputs exist), with the model name from the adapter block or the caller."""
import pickle

from srbf.analysis import runs_from_config


def _snapshot(path, n: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump({"eval_row_index": list(range(n)), "prediction_success": [True] * n, "__meta__": {"config_provenance": "harness_tuned"}}, handle)


def test_runs_follow_the_experiments_and_rungs_that_have_outputs(tmp_path):
    config = tmp_path / "mymethod.yaml"
    config.write_text(
        "suite: [fastsrb, feynman]\n"
        "run:\n"
        "  data_source: {sampling: {n_support: 8}}\n"
        "  model_adapter:\n"
        "    type: subprocess\n"
        "    worker: /somewhere/mymethod_worker.py\n"
        "    options: {choices: !sweep {name: ladder, values: [1, 2]}}\n"
        "  runner:\n"
        f"    output: !sweep {{name: ladder, values: ['{tmp_path}/{{catalog}}_1.pkl', '{tmp_path}/{{catalog}}_2.pkl']}}\n"
    )
    _snapshot(tmp_path / "fastsrb_1.pkl", 3)
    _snapshot(tmp_path / "fastsrb_2.pkl", 3)
    _snapshot(tmp_path / "feynman_2.pkl", 5)
    skipped = []
    runs = runs_from_config(str(config), warn=skipped.append, benchmarks={})   # every catalog its own benchmark
    assert [(r.model, r.benchmark, r.scaling, r.axis) for r in runs] == [
        ("mymethod", "fastsrb", 1.0, "ladder"), ("mymethod", "fastsrb", 2.0, "ladder"), ("mymethod", "feynman", 2.0, "ladder")]
    assert len(runs[2].snapshot["eval_row_index"]) == 5
    assert skipped == [f"no results yet: {tmp_path}/feynman_1.pkl"]
    assert [r.model for r in runs_from_config(str(config), model="Ours", benchmarks={})] == ["Ours"] * 3


def test_single_run_configs_and_flash_ansr_names(tmp_path):
    # an older result's config: srbf reads it without the adapter it was run with
    config = tmp_path / "single.yaml"
    config.write_text(
        "run:\n"
        "  data_source: {catalog: nguyen}\n"
        "  model_adapter: {type: flash_ansr, model_path: '{{ROOT}}/models/psaegert/flash-ansr-v25.0-T8-3M'}\n"
        f"  runner: {{output: '{tmp_path}/nguyen.pkl'}}\n"
    )
    _snapshot(tmp_path / "nguyen.pkl", 2)
    (run,) = runs_from_config(str(config), benchmarks={})
    assert (run.model, run.benchmark, run.scaling, run.axis) == ("flash-ansr-v25.0-T8-3M", "nguyen", None, "scaling")


def test_model_names_from_adapter_blocks():
    from srbf.analysis import _model_name

    assert _model_name({"type": "subprocess", "worker": "{{ROOT}}/adapters/smoke/worker.py"}) == "smoke"
    assert _model_name({"type": "subprocess", "worker": "/x/mymethod_worker.py"}) == "mymethod"
    assert _model_name({"type": "subprocess", "worker": "pysr"}) == "pysr"
    assert _model_name({"type": "pysr"}) == "pysr"
    checkpoint = "{{ROOT}}/models/psaegert/flash-ansr-v25.0-T8-3M/"
    assert _model_name({"type": "flash_ansr_worker", "python": "/env/bin/python", "model_path": checkpoint}) == "flash-ansr-v25.0-T8-3M"
    # an older result's in-process block (or one without a type, which meant it) keeps its name
    assert _model_name({"type": "flash_ansr", "model_path": checkpoint}) == "flash-ansr-v25.0-T8-3M"
    assert _model_name({"model_path": checkpoint}) == "flash-ansr-v25.0-T8-3M"
    assert _model_name({}) == "unknown"


def test_a_runs_benchmark_comes_from_its_catalogs_metadata(tmp_path):
    """The catalogs of one benchmark (here its formulas and its fixed-point companion) name it in their metadata; a
    catalog that names none, or that cannot be read (reported), is a benchmark of its own."""
    import yaml

    for name, meta in (("feynman", {"benchmark": "feynman"}), ("feynman-points", {"benchmark": "feynman"}), ("nguyen", {})):
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump({"metadata": {"name": name, **meta}, "expressions": {}}))
    experiments = {name: {"data_source": {"catalog": str(tmp_path / f"{name}.yaml")},
                          "model_adapter": {"type": "subprocess", "worker": "/x/mymethod_worker.py"},
                          "runner": {"output": str(tmp_path / f"{name}.pkl")}}
                   for name in ("feynman", "feynman-points", "nguyen", "gone")}
    experiments["gone"]["data_source"]["catalog"] = str(tmp_path / "gone.yaml")
    config = tmp_path / "split.yaml"
    config.write_text(yaml.safe_dump({"experiments": experiments}, sort_keys=False))
    for name in experiments:
        _snapshot(tmp_path / f"{name}.pkl", 2)
    said = []
    runs = runs_from_config(str(config), warn=said.append)
    assert [(r.catalog, r.benchmark) for r in runs] == [
        ("feynman", "feynman"), ("feynman-points", "feynman"), ("nguyen", "nguyen"), ("gone", "gone")]
    assert len(said) == 1 and "'gone'" in said[0]
    assert [r.benchmark for r in runs_from_config(str(config), benchmarks={"nguyen": "classic"})] == [
        "feynman", "feynman-points", "classic", "gone"]   # a given mapping replaces the metadata


def test_a_snapshot_without_subsets_takes_its_catalogs(tmp_path):
    """Rows written before runs recorded the subset get it from the catalog's problems (by eval_row_index); rows that
    have it keep their own."""
    import yaml

    catalog = tmp_path / "srsd.yaml"
    catalog.write_text(yaml.safe_dump({"metadata": {"name": "srsd", "benchmark": "srsd"},
                                       "expressions": {f"P{i}": {"raw": "x1", "prepared": "v1", "subset": u}
                                                       for i, u in enumerate(["easy", "easy", "hard"])}}))
    config = tmp_path / "run.yaml"
    config.write_text(
        "experiments:\n"
        f"  srsd: {{data_source: {{catalog: '{catalog}'}}, runner: {{output: '{tmp_path}/srsd.pkl'}}}}\n"
        f"  other: {{data_source: {{catalog: '{catalog}'}}, runner: {{output: '{tmp_path}/other.pkl'}}}}\n"
        "model_adapter: {type: subprocess, worker: /x/w.py}\n")
    _snapshot(tmp_path / "srsd.pkl", 3)
    with (tmp_path / "other.pkl").open("wb") as handle:
        pickle.dump({"eval_row_index": [0, 1], "prediction_success": [True, True], "subset": ["mine", "mine"]}, handle)
    runs = {r.catalog: r for r in runs_from_config(str(config))}
    assert runs["srsd"].benchmark == "srsd" and runs["srsd"].snapshot["subset"] == ["easy", "easy", "hard"]
    assert runs["other"].snapshot["subset"] == ["mine", "mine"]
    named = runs_from_config(str(config), benchmarks={})            # the caller names the structure: nothing is read
    assert all("subset" not in r.snapshot or r.catalog == "other" for r in named)


def _shard(path, index: int, count: int, rows: list[int]) -> None:
    from srbf.shards import shard_output_path
    from srbf.store import ResultStore

    target = shard_output_path(str(path), index, count)
    ResultStore({"eval_row_index": rows, "prediction_success": [True] * len(rows)}).save(
        target, meta={"shard": {"index": index, "count": count}})


def test_a_sharded_run_is_read_from_its_shard_files(tmp_path):
    """A run split with ``srbf run --shard`` and not merged: its shard files are its results, as srbf table reads them;
    missing shards are reported, never silently taken for the whole."""
    config = tmp_path / "sharded.yaml"
    config.write_text(
        "experiments:\n"
        "  nguyen:\n"
        "    data_source: {catalog: nguyen}\n"
        "    model_adapter: {type: subprocess, worker: /x/mymethod_worker.py}\n"
        f"    runner: {{output: '{tmp_path}/nguyen/choices_000008.pkl'}}\n"
        "  feynman:\n"
        "    data_source: {catalog: feynman}\n"
        "    model_adapter: {type: subprocess, worker: /x/mymethod_worker.py}\n"
        f"    runner: {{output: '{tmp_path}/feynman/choices_000008.pkl'}}\n"
    )
    _shard(tmp_path / "nguyen" / "choices_000008.pkl", 1, 2, [1, 3])
    _shard(tmp_path / "nguyen" / "choices_000008.pkl", 0, 2, [0, 2])
    _shard(tmp_path / "feynman" / "choices_000008.pkl", 2, 4, [2, 6])
    warned = []
    runs = {r.catalog: r for r in runs_from_config(str(config), warn=warned.append, benchmarks={})}
    assert runs["nguyen"].snapshot["eval_row_index"] == [0, 1, 2, 3]
    assert runs["feynman"].snapshot["eval_row_index"] == [2, 6]
    assert runs["feynman"].snapshot["__meta__"]["shards"]["partial"] is True
    assert warned == [f"{tmp_path}/feynman/choices_000008.pkl: read 1 of 4 shards; shards [0, 1, 3] have no results yet"]


def test_shards_that_were_not_finished_are_reported(tmp_path):
    """Read as one or merged with ``--allow-partial``: srbf analyze reads what is there and says that it is not all."""
    from srbf.shards import merge_shards, shard_files

    out = tmp_path / "nguyen" / "choices_000008.pkl"
    config = tmp_path / "sharded.yaml"
    config.write_text("run:\n  data_source: {catalog: nguyen}\n  model_adapter: {type: pysr}\n"
                      f"  runner: {{output: '{out}'}}\n")
    _shard(out, 0, 2, [0, 2, 4])
    _shard(out, 1, 2, [1])
    warned = []
    (run,) = runs_from_config(str(config), warn=warned.append, benchmarks={})
    assert run.snapshot["eval_row_index"] == [0, 1, 2, 4]
    assert warned == [f"{out}: not finished: shard 1 (1 of 2 problems)"]
    merge_shards(shard_files(str(out)), str(out), allow_partial=True)
    warned.clear()
    runs_from_config(str(config), warn=warned.append, benchmarks={})
    assert warned == [f"{out}: merged from shards that were missing or not finished (srbf merge --allow-partial)"]
