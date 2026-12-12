"""!sweep: named-zip axes + anonymous grid product, draw-axis orthogonality, YAML tag."""
import pytest
import yaml

from srbf.sweep import Sweep, register_sweep_yaml, resolve_sweeps


def test_no_sweep_yields_single_run():
    cfg = {"a": 1, "b": {"c": [2, 3]}}
    runs = resolve_sweeps(cfg)
    assert len(runs) == 1
    resolved, labels = runs[0]
    assert resolved == cfg and labels == {}
    assert resolved is not cfg  # a copy, not the original


def test_anonymous_sweeps_form_a_grid_product():
    cfg = {"x": Sweep([1, 2, 3]), "y": Sweep(["a", "b"])}
    runs = resolve_sweeps(cfg)
    assert len(runs) == 6  # 3 x 2 cross-product
    combos = {(r["x"], r["y"]) for r, _ in runs}
    assert combos == {(1, "a"), (1, "b"), (2, "a"), (2, "b"), (3, "a"), (3, "b")}
    # anonymous axes carry no stable name -> no labels
    assert all(labels == {} for _, labels in runs)


def test_named_sweeps_zip_elementwise():
    # the scaling-ladder shape: choices + draws + output all zip on one axis -> matched tuples, NOT a grid
    cfg = {
        "run": {
            "model_adapter": {"choices": Sweep([1, 16, 256], name="ladder")},
            "data_source": {"problems_per_expression": Sweep([10, 10, 5], name="ladder")},
            "runner": {"output": Sweep(["c1.pkl", "c16.pkl", "c256.pkl"], name="ladder")},
        }
    }
    runs = resolve_sweeps(cfg)
    assert len(runs) == 3  # zipped, not 3*3*3
    triples = [
        (r["run"]["model_adapter"]["choices"],
         r["run"]["data_source"]["problems_per_expression"],
         r["run"]["runner"]["output"],
         labels["ladder"])
        for r, labels in runs
    ]
    assert triples == [(1, 10, "c1.pkl", 1), (16, 10, "c16.pkl", 16), (256, 5, "c256.pkl", 256)]


def test_named_and_anonymous_compose():
    # one named axis (len 2) x one anonymous axis (len 2) -> 4 runs
    cfg = {"a": Sweep([1, 2], name="L"), "b": Sweep([1, 2], name="L"), "c": Sweep(["x", "y"])}
    runs = resolve_sweeps(cfg)
    assert len(runs) == 4
    # within the named axis a and b stay matched; c varies independently
    for r, labels in runs:
        assert r["a"] == r["b"]                 # zipped on L
        assert labels == {"L": r["a"]}          # only the named axis is labelled


def test_named_axis_length_mismatch_raises():
    cfg = {"a": Sweep([1, 2, 3], name="L"), "b": Sweep([1, 2], name="L")}
    with pytest.raises(ValueError, match="inconsistent lengths"):
        resolve_sweeps(cfg)


def test_empty_sweep_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        Sweep([])


def test_yaml_tag_round_trips_both_forms():
    register_sweep_yaml()
    cfg = yaml.safe_load(
        "anon: !sweep [1, 2, 4]\n"
        "named: !sweep {name: ladder, values: [a, b]}\n"
    )
    assert isinstance(cfg["anon"], Sweep) and cfg["anon"].name is None and cfg["anon"].values == [1, 2, 4]
    assert isinstance(cfg["named"], Sweep) and cfg["named"].name == "ladder" and cfg["named"].values == ["a", "b"]
    # and they resolve: 3 (anon) x 2 (named) = 6
    assert len(resolve_sweeps(cfg)) == 6


def test_yaml_sweep_mapping_requires_values():
    register_sweep_yaml()
    with pytest.raises(Exception):  # noqa: B017 - yaml wraps the ValueError from the constructor
        yaml.safe_load("bad: !sweep {name: x}\n")


def test_zipped_axis_label_is_the_identifying_node():
    # The scaling configs zip a repeating draw column with the compute ladder under one name; the
    # label (what --sweep-filter matches) must be the value that tells the rungs apart.
    cfg = {
        "draws": Sweep([10, 10, 5], name="ladder"),
        "choices": Sweep([32, 64, 128], name="ladder"),
        "out": Sweep(["a", "b", "c"], name="ladder"),
    }
    runs = resolve_sweeps(cfg)
    assert [labels["ladder"] for _, labels in runs] == [32, 64, 128]
    assert [r["draws"] for r, _ in runs] == [10, 10, 5]
    # No identifying node: a lone parameter still labels the axis; two parameters with different values would leave the
    # label to config order, so they are refused.
    assert [labels["k"] for _, labels in resolve_sweeps({"a": Sweep([1, 1], name="k"), "output": Sweep(["x", "x"], name="k")})] == [1, 1]
    with pytest.raises(ValueError, match="config order"):
        resolve_sweeps({"a": Sweep([1, 1], name="k"), "b": Sweep([2, 2], name="k")})


# --- rung labels name the budget, never the config's key order ---------------------------------------------------------

def _ladder(*keys):
    """A ladder axis with these keys in this order: the budget ``draws``, per-rung logs, a result file, a parameter."""
    values = {"draws": [1, 8, 64], "worker_log": ["w1.log", "w8.log", "w64.log"], "hang_log": ["h1", "h8", "h64"],
              "output": ["c1.pkl", "c8.pkl", "c64.pkl"], "problems_per_expression": [10, 10, 10]}
    return {k: Sweep(values[k], name="ladder") for k in keys}


def test_a_ladder_rung_is_named_by_its_budget_in_any_key_order():
    # The 5e929e4fa Flash-ANSR release configs list worker_log before draws; the rung is still ladder=8.
    from itertools import permutations
    for order in permutations(["worker_log", "draws", "hang_log", "output", "problems_per_expression"]):
        assert [labels["ladder"] for _, labels in resolve_sweeps(_ladder(*order))] == [1, 8, 64], order


def test_every_budget_key_labels_its_axis_ahead_of_files_and_parameters():
    from srbf.rungs import BUDGET_KEYS
    for key in BUDGET_KEYS:
        cfg = {"output": Sweep(["a", "b"], name="ladder"), "timeout_in_seconds": Sweep([60, 120], name="ladder"),
               key: Sweep([4, 32], name="ladder")}
        assert [labels["ladder"] for _, labels in resolve_sweeps(cfg)] == [4, 32], key


def test_an_axis_without_a_budget_is_named_by_its_parameter_then_its_file():
    noise = {"output": Sweep(["n0.pkl", "n1.pkl"], name="ladder"), "noise": Sweep([0.0, 0.1], name="ladder")}
    assert [labels["ladder"] for _, labels in resolve_sweeps(noise)] == [0.0, 0.1]
    files = {"worker_log": Sweep(["a.log", "b.log"], name="ladder"), "output": Sweep(["a.pkl", "b.pkl"], name="ladder")}
    assert [labels["ladder"] for _, labels in resolve_sweeps(files)] == ["a.pkl", "b.pkl"]   # output, whatever the order


def test_two_budgets_that_disagree_are_refused():
    with pytest.raises(ValueError, match="draws, n_restarts"):
        resolve_sweeps({"n_restarts": Sweep([1, 2], name="ladder"), "draws": Sweep([8, 64], name="ladder")})
    same = {"choices": Sweep([8, 64], name="ladder"), "draws": Sweep([8, 64], name="ladder")}
    assert [labels["ladder"] for _, labels in resolve_sweeps(same)] == [8, 64]


def test_budget_keys_name_known_rung_files():
    from srbf.rungs import BUDGET_KEYS, RUNG_PREFIXES
    assert set(BUDGET_KEYS.values()) == set(RUNG_PREFIXES)


def test_every_repository_config_labels_its_ladder_by_its_budget():
    # Every config under configs/: an axis with a budget sweep is labelled by it, so `--sweep-filter ladder=<budget>`
    # selects exactly one rung per experiment. The budget keys are spelled out here, not read from srbf.rungs, so the
    # test also holds the registry to the keys the configs use.
    import glob
    from pathlib import Path
    from srbf import config as run_config
    BUDGET_KEYS = ("draws", "choices", "niterations", "max_evals", "max_evaluations", "max_fit_calls", "n_samples",
                   "n_restarts", "generations", "n_epochs", "beam_width", "candidates_per_bag")
    register_sweep_yaml()
    root = Path(__file__).resolve().parents[2]
    checked = 0
    for path in sorted(glob.glob(str(root / "configs" / "**" / "*.yaml"), recursive=True)):
        raw = run_config.load_run_config(path)
        experiments = raw.get("experiments") if isinstance(raw, dict) else None
        for section in ([run_config.select_experiment(raw, n) for n in experiments] if experiments else [raw]):
            budgets = []

            def walk(node, key):
                if isinstance(node, Sweep):
                    if key in BUDGET_KEYS and node.name is not None:
                        budgets.append((node.name, node.values))
                elif isinstance(node, dict):
                    for k, v in node.items():
                        walk(v, k)
                elif isinstance(node, list):
                    for v in node:
                        walk(v, key)

            walk(section, None)
            if not budgets:
                continue
            runs = resolve_sweeps(section)
            for axis, values in budgets:
                assert [labels[axis] for _, labels in runs] == list(values), (path, axis)
                checked += 1
    assert checked > 1000      # the release configs alone carry 179 experiments per method


def test_the_sweep_filter_text():
    from srbf.sweep import SweepFilterError, parse_sweep_filter
    assert parse_sweep_filter(None) is None and parse_sweep_filter("") is None and parse_sweep_filter(" , ") is None
    assert parse_sweep_filter("ladder=64,noise=0.1") == {"ladder": "64", "noise": "0.1"}
    assert parse_sweep_filter("worker_log=a=b") == {"worker_log": "a=b"}
    with pytest.raises(SweepFilterError, match="'64' is not AXIS=VALUE"):
        parse_sweep_filter("64")                      # never dropped: an empty filter would run every rung
