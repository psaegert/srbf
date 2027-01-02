"""srbf seeds no method (docs/models.md, Repeatability): no worker or adapter sets a seed, no protocol config carries
one, and the docs' table of what each library does without a seed agrees with the frozen set's unrepeatable methods."""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
SRC = ROOT / "src" / "srbf"
DOCS = ROOT / "docs" / "models.md"
CONFIGS = ROOT / "configs" / "evaluation"
REPEATABLE = ("yes", "no", "not measured")

#: The code a protocol's methods run: every worker and the worker's own runner and helpers, and the adapters srbf runs
#: in its own process.
METHOD_CODE = [*sorted((SRC / "worker").rglob("*.py")), SRC / "model_adapters.py", SRC / "subprocess_adapter.py"]
SEED_NAMES = frozenset({"seed", "random_state", "random_seed"})
SEEDING_CALLS = frozenset({"seed", "manual_seed", "manual_seed_all", "set_random_seed", "set_seed", "srand"})
SEEDING_TEXT = ("seed!(", "--seed", "srand(", "manual_seed(", "set_random_seed(")
#: The one class that may name a seed: the oracle, whose seed the acceptance of the frozen draws sets to check the
#: data (no protocol config sets it; test_no_protocol_config_carries_a_seed checks that).
ALLOWED_CLASSES = frozenset({"OracleAdapter"})


def seed_settings(source: str, allowed_classes=ALLOWED_CLASSES) -> list[str]:
    """Every place in ``source`` that would seed a method or carry a seed to it: a call that seeds a generator
    (``np.random.seed``, ``torch.manual_seed``, ...), a seed passed or taken by name (``random_state=...``, a
    parameter ``seed``), a seed key or attribute (``{"seed": ...}``, ``options.get("seed")``, ``self.seed``), and code
    in a string that seeds (Julia's ``Random.seed!``, a ``--seed`` flag). Docstrings and comments are prose and are
    skipped, as is the body of an allowed class. Each entry is ``line: what``."""
    tree = ast.parse(source)
    prose = {id(node.body[0].value) for node in ast.walk(tree)
             if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body
             and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)
             and isinstance(node.body[0].value.value, str)}
    skipped = {id(inner) for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name in allowed_classes
               for inner in ast.walk(node)}
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    found = []
    for node in ast.walk(tree):
        if id(node) in skipped or id(node) in prose or id(node) in called:
            continue
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
            if name in SEEDING_CALLS:
                found.append(f"{line}: calls {name}()")
        elif isinstance(node, ast.keyword) and node.arg in SEED_NAMES:
            found.append(f"{line}: passes {node.arg}=")
        elif isinstance(node, ast.arg) and node.arg in SEED_NAMES:
            found.append(f"{line}: takes {node.arg}")
        elif isinstance(node, ast.Attribute) and node.attr in SEED_NAMES:
            found.append(f"{line}: reads .{node.attr}")
        elif isinstance(node, ast.Name) and node.id in SEED_NAMES:
            found.append(f"{line}: uses {node.id}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in SEED_NAMES:
                found.append(f"{line}: names {node.value!r}")
            elif any(text in node.value for text in SEEDING_TEXT):
                found.append(f"{line}: holds code that seeds")
    return sorted(found, key=lambda entry: int(entry.split(":")[0]))


def test_no_worker_or_adapter_seeds_its_method():
    found = {path.relative_to(SRC).as_posix(): seed_settings(path.read_text()) for path in METHOD_CODE}
    assert {name: entries for name, entries in found.items() if entries} == {}
    assert len(METHOD_CODE) >= 14 and SRC / "worker" / "models" / "dso_worker.py" in METHOD_CODE


@pytest.mark.parametrize("source, expected", [
    ("import numpy as np\nnp.random.seed(3)\n", ["2: calls seed()"]),
    ("import torch\ntorch.manual_seed(0)\n", ["2: calls manual_seed()"]),
    ("model = Regressor(random_state=7)\n", ["1: passes random_state="]),
    ("def build(budget, seed):\n    return budget\n", ["1: takes seed"]),
    ("params = {'seed': 1}\n", ["1: names 'seed'"]),
    ("value = options.get('random_seed')\n", ["1: names 'random_seed'"]),
    ("x = self.seed\n", ["1: reads .seed"]),
    ("JULIA = 'function run(x)\\n    Random.seed!(1)\\nend'\n", ["1: holds code that seeds"]),
    ("argv = ['gpgomea', '--seed', '3']\n", ["1: holds code that seeds"]),
    ("class OracleAdapter:\n    def __init__(self, seed=None):\n        self.seed = seed\n", []),
    ("class Other:\n    def __init__(self, seed=None):\n        self.seed = seed\n",
     ["2: takes seed", "3: reads .seed", "3: uses seed"]),
])
def test_the_scan_finds_every_way_to_seed_a_method(source, expected):
    assert seed_settings(source) == expected


def test_the_scan_leaves_prose_and_data_alone():
    source = ('"""The worker passes no ``seed``: Julia\'s Random.seed!(s) is never called."""\n'
              "import numpy as np\n"
              "def warmup():\n"
              '    """A throwaway problem; ``random_state`` is not touched."""\n'
              "    rng = np.random.RandomState(0)   # the warm-up problem's data, not the method's seed\n"
              "    return rng.uniform(1.0, 2.0, size=(64, 2))\n")
    assert seed_settings(source) == []


def _raw(path: Path):
    """A protocol config as written: every tagged value (``!sweep`` and the like) kept as its plain list or mapping, so
    a seed inside any rung of a sweep is still there to find."""
    import yaml

    class Raw(yaml.SafeLoader):
        pass

    def plain(loader, suffix, node):
        if isinstance(node, yaml.SequenceNode):
            return loader.construct_sequence(node, deep=True)
        if isinstance(node, yaml.MappingNode):
            return loader.construct_mapping(node, deep=True)
        return loader.construct_scalar(node)

    # srbf registers ``!sweep`` on the safe loaders; an exact tag would win over the catch-all, so the copy drops them
    Raw.yaml_constructors = {tag: constructor for tag, constructor in yaml.SafeLoader.yaml_constructors.items()
                             if tag is None or not tag.startswith("!")}
    Raw.add_multi_constructor("!", plain)
    return yaml.load(path.read_text(), Loader=Raw)


PROTOCOL_CONFIGS = sorted(CONFIGS.glob("release-*/*.yaml"))


def test_no_protocol_config_carries_a_seed():
    """Not in a model_adapter block nor anywhere else in a protocol config, in any rung of any sweep."""
    from srbf.config import seed_key_paths

    assert len(PROTOCOL_CONFIGS) >= 16
    found = {path.name: seed_key_paths(_raw(path), where=path.name) for path in PROTOCOL_CONFIGS}
    assert {name: paths for name, paths in found.items() if paths} == {}


def test_the_raw_reading_sees_a_seed_inside_a_sweep(tmp_path):
    from srbf.config import seed_key_paths

    config = tmp_path / "c.yaml"
    config.write_text("run:\n  model_adapter:\n    options:\n      n: !sweep [1, 2]\n"
                      "      config: !sweep [{a: 1}, {random_state: 3}]\n")
    assert seed_key_paths(_raw(config), where="c") == ["c.run.model_adapter.options.config[1].random_state"]


def _table(text: str | None = None) -> dict[str, list[tuple[str, str, str]]]:
    """The rows of docs/models.md's Repeatability table by key: (method, without a seed, repeatable)."""
    text = DOCS.read_text() if text is None else text
    section = text.split("\n## Repeatability\n", 1)[1].split("\n## ", 1)[0]
    rows: dict[str, list[tuple[str, str, str]]] = {}
    for line in section.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 5 and cells[1].startswith("`"):
            rows.setdefault(cells[1].strip("`"), []).append((cells[0], cells[2], cells[3]))
    return rows


def _verdict(rows: list[tuple[str, str, str]]) -> str:
    """A key's verdict, as the answer replay gives it for all its configs at once: no if any is not repeatable, yes
    if all are, else not measured."""
    cells = {repeatable for _, _, repeatable in rows}
    return "no" if "no" in cells else "yes" if cells == {"yes"} else "not measured"


def _disagreements(frozen, unrepeatable, table) -> list[str]:
    """Where the newest dev id that froze answers disagrees with the table: a method it froze as unrepeatable that
    the table calls repeatable, a method the table calls unrepeatable that it holds by its answers, a method it
    replayed that the table has not measured, and a method the table lacks."""
    from srbf.answer_replay import unrepeatable as frozen_unrepeatable
    from srbf.releases import dev_key

    if not unrepeatable:
        return []
    dev = max(unrepeatable, key=dev_key)
    answers = frozen[dev]["answers"]
    problems = [] if sorted(unrepeatable[dev]) == frozen_unrepeatable(answers) else [
        f"{dev}: UNREPEATABLE {sorted(unrepeatable[dev])} is not its answers group's {frozen_unrepeatable(answers)}"]
    for method in sorted(answers):
        verdict = _verdict(table[method]) if method in table else None
        if verdict is None:
            problems.append(f"{dev}: {method} has no row in the table")
        elif verdict == "not measured":
            problems.append(f"{dev}: {method} was replayed, but the table says not measured")
        elif (verdict == "no") != (method in unrepeatable[dev]):
            problems.append(f"{dev}: {method} is {'not ' if method not in unrepeatable[dev] else ''}frozen as "
                            f"unrepeatable, but the table says repeatable: {verdict}")
    return problems


def _release_methods() -> set[str]:
    """The frozen-set key of every method a protocol config runs (its first run: every rung runs the same method)."""
    import yaml

    from srbf.answer_replay import method_key
    from srbf.sweep import register_sweep_yaml, resolve_sweeps

    register_sweep_yaml()
    keys = set()
    for path in PROTOCOL_CONFIGS:
        run = resolve_sweeps(yaml.load(path.read_text(), Loader=yaml.SafeLoader))[0][0]
        keys.update(method_key(experiment["model_adapter"]) for experiment in run["experiments"].values())
    return keys


def test_the_table_has_a_row_for_every_method_a_release_runs():
    table = _table()
    assert set(table) == _release_methods()
    cells = [row for rows in table.values() for row in rows]
    assert all(without and repeatable in REPEATABLE for _, without, repeatable in cells), cells


def test_the_frozen_sets_unrepeatable_methods_are_the_tables():
    from srbf.frozen_paths import FROZEN, UNREPEATABLE

    assert _disagreements(FROZEN, UNREPEATABLE, _table()) == []


def test_a_frozen_set_that_disagrees_with_the_table_fails():
    table = {"subprocess:dso": [("DSR", "a fixed default", "yes")], "subprocess:qlattice": [("QLattice", "-", "no")],
             "pysr": [("PySR", "-", "no")], "e2e": [("E2E", "-", "not measured")]}
    agreeing = {"subprocess:dso": "0" * 16, "subprocess:qlattice": "unrepeatable", "pysr": "unrepeatable"}
    nos = ["pysr", "subprocess:qlattice"]
    assert _disagreements({"2026-12.dev_9": {"answers": agreeing}}, {"2026-12.dev_9": nos}, table) == []
    # a repeatable method frozen as unrepeatable, and an unrepeatable one held by its answers
    swapped = {**agreeing, "subprocess:dso": "unrepeatable", "pysr": "0" * 16}
    listed = ["subprocess:dso", "subprocess:qlattice"]
    found = _disagreements({"2026-12.dev_9": {"answers": swapped}}, {"2026-12.dev_9": listed}, table)
    assert any("subprocess:dso is frozen as unrepeatable" in p for p in found)
    assert any("pysr is not frozen as unrepeatable" in p for p in found)
    # a method replayed that the table has not measured, read off the newest dev id
    found = _disagreements({"2026-12.dev_9": {"answers": agreeing}, "2026-12.dev_10": {
        "answers": {**agreeing, "e2e": "unrepeatable"}}}, {"2026-12.dev_9": nos, "2026-12.dev_10": [*nos, "e2e"]}, table)
    assert found == ["2026-12.dev_10: e2e was replayed, but the table says not measured"]
    # the list must be the answers group's own
    assert _disagreements({"2026-12.dev_9": {"answers": agreeing}}, {"2026-12.dev_9": []}, table)[0].startswith(
        "2026-12.dev_9: UNREPEATABLE []")
