"""The code that gives a method its answer, as one fingerprint per method, and the frozen set a protocol holds.

A method's answer path is the code srbf runs between reading a problem and storing the method's answer: the runner
(:class:`srbf.benchmark.Benchmark`), the adapter srbf builds for the method's ``model_adapter.type`` (that type's entry
in the adapter registry and everything the entry reaches) and, for a method that runs in an interpreter of its own,
the worker script with the worker runner that loads it. :func:`answer_path` hashes that code definition by definition,
not file by file:

- the top-level functions, classes and assignments the path reaches through its names, followed across srbf's
  modules (``from srbf.x import y``, ``import srbf.x as m`` and ``m.y``, imports inside functions included);
  annotations are not followed (they do not run);
- of the adapter registry, only the entry of the method's own type;
- a top-level ``if``/``try``/``with`` block counts as a definition of every name it binds (an optional import, a
  fallback), so it belongs to the paths that use those names; a top-level statement that binds nothing (a call made
  at import) belongs to every path that reaches its module;
- the worker files, whole;
- of the third-party packages the reached definitions import, the names (:attr:`AnswerPath.libraries`). Their
  versions belong to the environment, which its lock pins (``scripts/envs``), not to the code; :func:`library_versions`
  reads them where it runs.

The definitions that only label a result or check a label (:data:`LABELS`: provenance, the judge's identity record, the
comparison of a finished result file with its run, that of the draws with the protocol) are not followed.

So a method added to srbf (an adapter, a registry entry, a worker) leaves every other method's fingerprint as it was,
and a change to code a method runs moves that method's fingerprint (``tests/test_answer_path.py``).

It does not see code reached only through a string at run time (``importlib.import_module`` of a configured name,
``getattr`` with a computed name): a ``model_adapter.type`` of the form ``package.module:function`` names code outside
srbf, which no fingerprint here covers.

:func:`freeze` collects what a protocol freezes (every shipped method's path, the judges' sources, the checkpoints srbf
pins, the repository files of :data:`FROZEN_FILES`) and :func:`check_frozen` compares the code with a frozen set
(:mod:`srbf.frozen_paths`). The checkpoints' hashes are data (``models.json``, :mod:`srbf.model_pins`), so they are
frozen entry by entry and stay out of the answer paths.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping

#: Where every method's answer path starts.
RUNNER = ("srbf.benchmark", "Benchmark")
#: The adapter registry: one entry per ``model_adapter.type``, of which a method's fingerprint hashes its own only.
REGISTRY = ("srbf.config", "_ADAPTER_REGISTRY")
#: Definitions the runner calls to label a result, not to make it: what they return is stored beside the answer (the
#: environment and the srbf version, the protocol, the judge's own fingerprint), and nothing reads it back to answer;
#: or they read such labels to decide whether a file is this run's result, and a run that they stop gives no answer.
#: They are not followed, so that a version bump or a new protocol name leaves every method's fingerprint as it was;
#: the judge has fingerprints of its own (:func:`srbf.table.judge_fingerprint`).
LABELS: frozenset[tuple[str, str]] = frozenset({
    ("srbf.provenance", "collect_provenance"),
    ("srbf.candidates", "judge_identity"),
    ("srbf.finished", "finished_identity"),
    ("srbf.releases", "check_draws_protocol"),
})
#: Adapter types that run their method in a worker, and the worker each one builds (``subprocess`` names its own).
WORKER_OF_TYPE = {"pysr": "pysr", "flash_ansr_worker": "flash_ansr"}
#: The files every worker is loaded by, relative to the package.
WORKER_RUNNER = ("worker/runner.py", "worker/srbf_worker_helpers.py")

_Key = tuple[str, str]


@dataclass
class _Module:
    name: str
    source: str
    defs: dict[str, list[ast.stmt]] = field(default_factory=dict)
    loose: list[ast.stmt] = field(default_factory=list)
    srbf: dict[str, tuple[str, str | None]] = field(default_factory=dict)
    libs: dict[str, str] = field(default_factory=dict)


@dataclass
class AnswerPath:
    """What :func:`answer_path` found: the definitions (module, name), the worker files and the libraries."""
    adapter_type: str
    worker: str | None
    definitions: list[_Key]
    worker_files: list[str]
    libraries: list[str]
    #: sha256 of the definitions and the worker files, 16 hex digits. Library versions are not in it: they belong to
    #: the environment, which its lock pins (scripts/envs); :func:`library_versions` reads them where it runs.
    digest: str
    #: The definitions in :data:`LABELS` the path calls (not followed).
    labels: list[_Key] = field(default_factory=list)
    #: For each definition, the definition that reached it (the runner's entry reaches itself).
    via: dict[_Key, _Key] = field(default_factory=dict)

    def route(self, key: _Key) -> list[_Key]:
        """The chain of definitions from the runner to ``key``."""
        chain = [key]
        while chain[-1] in self.via and self.via[chain[-1]] != chain[-1]:
            chain.append(self.via[chain[-1]])
        return chain[::-1]


def _module_name(path: Path, root: Path) -> str:
    rel = path.relative_to(root.parent).with_suffix("")
    return ".".join(rel.parts[:-1] if rel.name == "__init__" else rel.parts)


def _bind(node: ast.Import | ast.ImportFrom, module: str, is_package: bool, package: str,
          srbf: dict[str, tuple[str, str | None]], libs: dict[str, str]) -> None:
    """Record the names an import statement binds: srbf modules and names, or third-party packages."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            ours = alias.name == package or alias.name.startswith(package + ".")
            local = alias.asname or alias.name.split(".")[0]
            if ours:
                srbf[local] = (alias.name if alias.asname else package, None)
            else:
                libs[local] = alias.name.split(".")[0]
    elif isinstance(node, ast.ImportFrom):
        if node.level:
            parts = module.split(".") if is_package else module.split(".")[:-1]
            parts = parts[:len(parts) - (node.level - 1)]
            source = ".".join(parts + ([node.module] if node.module else []))
        else:
            source = node.module or ""
        ours = source == package or source.startswith(package + ".")
        for alias in node.names:
            if alias.name == "*":
                continue
            local = alias.asname or alias.name
            if ours:
                srbf[local] = (source, alias.name)
            elif source and not node.level:
                libs[local] = source.split(".")[0]


def _imports(nodes: list[ast.AST] | list[ast.stmt]) -> Iterator[ast.Import | ast.ImportFrom]:
    for top in nodes:
        for node in ast.walk(top):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                yield node


def _bound_names(node: ast.stmt) -> set[str]:
    """The module-level names a compound statement (``if``, ``try``, ``with``) binds, nested blocks included."""
    names: set[str] = set()
    todo: list[ast.AST] = [node]
    while todo:
        cur = todo.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(cur.name)
            continue  # its body binds its own names, not the module's
        if isinstance(cur, (ast.Import, ast.ImportFrom)):
            names.update(a.asname or a.name.split(".")[0] for a in cur.names if a.name != "*")
        elif isinstance(cur, ast.Name) and isinstance(cur.ctx, ast.Store):
            names.add(cur.id)
        todo.extend(ast.iter_child_nodes(cur))
    return names


def _index(root: Path) -> dict[str, _Module]:
    package = root.name
    index: dict[str, _Module] = {}
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        name = _module_name(path, root)
        source = path.read_text()
        tree = ast.parse(source)
        mod = _Module(name, source)
        for i, node in enumerate(tree.body):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                mod.defs.setdefault(node.name, []).append(node)
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    for n in ast.walk(target):
                        if isinstance(n, ast.Name):
                            mod.defs.setdefault(n.id, []).append(node)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            elif i == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                continue  # the module docstring
            else:
                bound = _bound_names(node)
                for bound_name in bound:  # an import guarded by try, a fallback chosen by if: part of what it binds
                    mod.defs.setdefault(bound_name, []).append(node)
                if not bound:
                    mod.loose.append(node)
        definitions = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        for node in _imports([n for n in tree.body if not isinstance(n, definitions)]):
            _bind(node, name, path.name == "__init__.py", package, mod.srbf, mod.libs)
        index[name] = mod
    return index


def _chains(node: ast.AST) -> Iterator[list[str]]:
    """Every name the node uses, with the attributes read off it: ``a.b.c`` gives ``[a, b, c]`` (once: not also
    ``[a, b]`` or ``[a]``, which would read a module whose attribute is used as the whole module)."""
    nodes: list[ast.AST] = []
    todo: list[ast.AST] = [node]
    while todo:  # annotations are left out: they do not run (``from __future__ import annotations``)
        cur = todo.pop()
        nodes.append(cur)
        skip = set()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            skip.add(id(cur.returns))
        elif isinstance(cur, ast.arg):
            skip.add(id(cur.annotation))
        elif isinstance(cur, ast.AnnAssign):
            skip.add(id(cur.annotation))
        todo.extend(c for c in ast.iter_child_nodes(cur) if id(c) not in skip)
    inner = {id(n.value) for n in nodes if isinstance(n, ast.Attribute)}
    for n in nodes:
        if id(n) in inner:
            continue
        if isinstance(n, ast.Attribute):
            chain, cur = [], n
            while isinstance(cur, ast.Attribute):
                chain.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                yield [cur.id, *reversed(chain)]
        elif isinstance(n, ast.Name):
            yield [n.id]


def _resolve(index: dict[str, _Module], module: str, attr: str | None, rest: list[str]) -> tuple[str, str | None]:
    parts = ([attr] if attr else []) + rest
    while parts and f"{module}.{parts[0]}" in index:
        module, parts = f"{module}.{parts[0]}", parts[1:]
    return module, (parts[0] if parts else None)


def _registry_entry(node: ast.stmt, adapter_type: str) -> ast.expr:
    value = node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
    if not isinstance(value, ast.Dict):
        raise TypeError(f"{REGISTRY[0]}.{REGISTRY[1]} is not a dict literal; the fingerprint hashes it entry by entry")
    for key, item in zip(value.keys, value.values):
        if isinstance(key, ast.Constant) and key.value == adapter_type:
            return item
    raise ValueError(f"unknown model_adapter.type {adapter_type!r}")


def _worker_files(root: Path, worker: str) -> list[Path]:
    """The worker script, the runner that loads it, and the sibling modules it imports (whole files)."""
    script = root / "worker" / "models" / f"{worker}_worker.py"
    if not script.is_file():
        script = Path(worker).expanduser().resolve()
        if not script.is_file():
            raise ValueError(f"worker {worker!r}: no {root.name}/worker/models/{worker}_worker.py and no such file")
    files = [root / rel for rel in WORKER_RUNNER]
    todo = [script]
    while todo:
        path = todo.pop()
        if path in files:
            continue
        files.append(path)
        for node in _imports(ast.parse(path.read_text()).body):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                assert isinstance(node, ast.ImportFrom)
                names = [node.module or ""]
            for name in names:
                for folder in (path.parent, root / "worker"):
                    sibling = folder / f"{name.split('.')[0]}.py"
                    if sibling.is_file() and sibling not in files:
                        todo.append(sibling)
    return files


def _root(root: Path | None) -> Path:
    if root is None:
        import srbf
        return Path(srbf.__file__).resolve().parent
    return root


def answer_paths(root: Path | None = None) -> dict[str, AnswerPath]:
    """The answer path of every shipped method (:func:`shipped_methods`), by key, from one reading of the source."""
    root = _root(root)
    index = _index(root)
    return {key: _answer_path(t, w, root, index) for key, (t, w) in shipped_methods(root, index).items()}


def answer_path(adapter_type: str, worker: str | None = None, *, root: Path | None = None) -> AnswerPath:
    """The answer path of the method srbf builds for ``model_adapter.type`` ``adapter_type`` (and ``worker``, the
    worker a ``subprocess`` block names), read from the source under ``root`` (default: the installed srbf)."""
    root = _root(root)
    return _answer_path(adapter_type, worker, root, _index(root))


def _answer_path(adapter_type: str, worker: str | None, root: Path, index: dict[str, _Module]) -> AnswerPath:
    adapter_type = adapter_type.lower()
    worker = WORKER_OF_TYPE.get(adapter_type, worker)
    if adapter_type == "subprocess" and not worker:
        raise ValueError("a subprocess method names its worker")
    seen: set[_Key] = set()
    pieces: list[tuple[str, str, str]] = []
    libraries: set[str] = set()
    modules: set[str] = set()
    todo: list[_Key] = [RUNNER]
    via: dict[_Key, _Key] = {RUNNER: RUNNER}

    def reach(target: _Key, source: _Key) -> None:
        via.setdefault(target, source)
        todo.append(target)

    while todo:
        key = todo.pop()
        if key in seen:
            continue
        seen.add(key)
        if key in LABELS:
            continue
        module_name, name = key
        mod = index.get(module_name)
        if mod is None:
            continue
        if name not in mod.defs:
            if name in mod.srbf:  # re-exported: follow the import it came in by
                reach(_resolve(index, *mod.srbf[name], []), key)  # type: ignore[arg-type]
            continue
        modules.add(module_name)
        nodes: list[ast.AST] = []
        for node in dict.fromkeys(mod.defs[name]):
            if key == REGISTRY:
                entry = _registry_entry(node, adapter_type)
                pieces.append((module_name, name, f"{adapter_type!r}: {ast.get_source_segment(mod.source, entry)}"))
                nodes.append(entry)
            else:
                pieces.append((module_name, name, ast.get_source_segment(mod.source, node) or ast.dump(node)))
                nodes.append(node)
        for reached in nodes:
            srbf_names, libs = dict(mod.srbf), dict(mod.libs)
            for imp in _imports([reached]):  # imports inside a function count where they stand
                _bind(imp, module_name, False, root.name, srbf_names, libs)
            for chain in _chains(reached):
                head = chain[0]
                if head in srbf_names:
                    target = _resolve(index, srbf_names[head][0], srbf_names[head][1], chain[1:])
                    if target[1] is None:  # a module used as a whole
                        for n in (index[target[0]].defs if target[0] in index else ()):
                            reach((target[0], n), key)
                    else:
                        reach(target, key)  # type: ignore[arg-type]
                else:
                    if head in mod.defs:
                        reach((module_name, head), key)
                    if head in libs:
                        libraries.add(libs[head])
    for module_name in sorted(modules):
        mod = index[module_name]
        for node in mod.loose:
            pieces.append((module_name, "<module>", ast.get_source_segment(mod.source, node) or ast.dump(node)))
        for chain in (c for node in mod.loose for c in _chains(node)):
            if chain[0] in mod.libs:
                libraries.add(mod.libs[chain[0]])
    files = _worker_files(root, worker) if worker else []
    stdlib = set(getattr(sys, "stdlib_module_names", ())) | {"__future__", root.name}
    libraries -= stdlib

    h = hashlib.sha256()
    for module_name, name, text in sorted(pieces):
        h.update(f"{module_name}:{name}\n{text}\n".encode())
    for path in files:
        h.update(f"{path.relative_to(root) if path.is_relative_to(root) else path.name}\n".encode())
        h.update(path.read_bytes())
    return AnswerPath(adapter_type, worker, sorted({(m, n) for m, n, _ in pieces if n != "<module>"}),
                      [str(p.relative_to(root)) if p.is_relative_to(root) else str(p) for p in files],
                      sorted(libraries), h.hexdigest()[:16], sorted(seen & LABELS),
                      {k: v for k, v in via.items() if k in seen})


def library_versions(libraries: list[str] | set[str]) -> dict[str, str]:
    """The installed version of each library (``?`` where this environment lacks it)."""
    from importlib.metadata import PackageNotFoundError, packages_distributions, version

    distributions = packages_distributions()
    found = {}
    for name in libraries:
        try:
            found[name] = version((distributions.get(name) or [name])[0])
        except PackageNotFoundError:  # a library srbf's environment lacks is part of the path too
            found[name] = "?"
    return found


def answer_path_fingerprint(adapter_type: str, worker: str | None = None, *, root: Path | None = None) -> str:
    """The fingerprint of a method's answer path (:func:`answer_path`), 16 hex digits."""
    return answer_path(adapter_type, worker, root=root).digest


def shipped_methods(root: Path | None = None, index: dict[str, _Module] | None = None) -> dict[str, tuple[str, str | None]]:
    """Every method this srbf ships, by key: each adapter type of the registry (``pysr``, ``e2e``, ...) and, for the
    ``subprocess`` type, one key per shipped worker (``subprocess:tisr``). Read from the source, as :func:`answer_path`
    reads it."""
    root = _root(root)
    module = (index or _index(root))[REGISTRY[0]]
    (node,) = module.defs[REGISTRY[1]]
    value = node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
    assert isinstance(value, ast.Dict)
    methods: dict[str, tuple[str, str | None]] = {}
    for key in value.keys:
        assert isinstance(key, ast.Constant) and isinstance(key.value, str)
        if key.value != "subprocess":
            methods[key.value] = (key.value, WORKER_OF_TYPE.get(key.value))
    for path in sorted((root / "worker" / "models").glob("*_worker.py")):
        worker = path.stem[: -len("_worker")]
        methods[f"subprocess:{worker}"] = ("subprocess", worker)
    return methods


def method_of(block: Mapping[str, Any]) -> tuple[str, str | None]:
    """The (adapter type, worker) a ``model_adapter`` block names, as :func:`answer_path` takes them."""
    adapter_type = str(block["type"]).lower()
    worker = WORKER_OF_TYPE.get(adapter_type) or (str(block["worker"]) if adapter_type == "subprocess" else None)
    return adapter_type, worker


# ---- the frozen set ------------------------------------------------------------------------------------------------
#: The repository files a protocol freezes beside the code (relative to the checkout): the environment locks and build
#: scripts, the shipped configs, the scripts that run and pick the timing ladder, the patches applied to methods' code.
#: A YAML config is frozen by its rungs (:func:`config_rungs`), every other file by its bytes.
FROZEN_FILES = ("configs/**/*", "scripts/envs/**/*", "scripts/run_timing_ladder.py", "scripts/run_calibrated_ladder.py",
                "scripts/freeze_timing_subset.py", "scripts/patch_*.py")
#: The first srbf release the gate holds: every release from it on ships the frozen set of its protocol.
GATED_SINCE = (0, 23, 0)
_CONFIG_SUFFIXES = (".yaml", ".yml")


def _is_config(rel: str) -> bool:
    return rel.startswith("configs/") and rel.endswith(_CONFIG_SUFFIXES)


def _load_yaml(path: Path) -> Any:
    import yaml

    from srbf.sweep import register_sweep_yaml

    register_sweep_yaml()
    # libyaml's safe loader where PyYAML has it: the same objects as yaml.safe_load, and a release's configs (one
    # experiment per catalog of every render) load ten times faster
    return yaml.load(path.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def config_rungs(path: Path) -> list[str]:
    """The rungs of a config, each as the sha256 (16 hex digits) of one fully resolved run (:func:`srbf.sweep.
    resolve_sweeps`, the expansion ``srbf run`` makes). A rung added to a sweep adds a digest; a changed rung, or a
    changed key outside the sweeps (which every rung carries), replaces digests."""
    from srbf.sweep import resolve_sweeps

    digests = set()
    for run, _ in resolve_sweeps(_load_yaml(path)):
        digests.add(hashlib.sha256(json.dumps(run, sort_keys=True, default=str).encode()).hexdigest()[:16])
    return sorted(digests)


def _adapter_blocks(node: Any, out: list[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    if isinstance(node, Mapping):
        for key, value in node.items():
            if key == "model_adapter" and isinstance(value, Mapping):
                out.append(value)
            _adapter_blocks(value, out)
    elif isinstance(node, list):
        for value in node:
            _adapter_blocks(value, out)
    return out


def unfingerprinted_configs(repo: Path, root: Path | None = None) -> list[str]:
    """Every shipped config (``configs/**``) naming a method no fingerprint covers: a ``package.module:function``
    type, a type srbf does not ship, a worker given by path. ``path: type[/worker]`` per offender."""
    from srbf.sweep import resolve_sweeps

    methods = shipped_methods(root)
    offenders = []
    for path in sorted((repo / "configs").rglob("*")):
        if not path.is_file() or path.suffix not in _CONFIG_SUFFIXES:
            continue
        for run, _ in resolve_sweeps(_load_yaml(path)):
            for block in _adapter_blocks(run, []):
                declared = str(block.get("type", ""))
                worker = block.get("worker")
                key = declared.lower() if declared.lower() != "subprocess" else f"subprocess:{worker}"
                if key not in methods:
                    offenders.append(f"{path.relative_to(repo)}: {declared}{'/' + str(worker) if worker else ''}")
    return sorted(set(offenders))


def unpinned_configs(repo: Path) -> list[str]:
    """Every shipped config (``configs/**``) whose method loads a checkpoint srbf's table does not pin
    (:func:`srbf.model_pins.unpinned_blocks`): ``path: type: why`` per offender."""
    from srbf.model_pins import unpinned_blocks
    from srbf.sweep import resolve_sweeps

    offenders = []
    for path in sorted((repo / "configs").rglob("*")):
        if not path.is_file() or path.suffix not in _CONFIG_SUFFIXES:
            continue
        for run, _ in resolve_sweeps(_load_yaml(path)):
            offenders += [f"{path.relative_to(repo)}: {why}" for why in unpinned_blocks(_adapter_blocks(run, []))]
    return sorted(set(offenders))


def model_pins(root: Path | None = None) -> dict[str, str]:
    """The checkpoints srbf pins, read from ``root``'s ``models.json`` (:func:`srbf.model_pins.pin_digests`):
    ``<checkpoint>/<file>`` to the file's SHA-256."""
    from srbf.model_pins import pin_digests

    return pin_digests(_root(root) / "models.json")


def release_pins(root: Path | None = None) -> dict[str, str]:
    """The draws every release of :data:`srbf.releases.RELEASES` pins, read from ``root``'s ``releases.py``:
    ``<folder>/manifest`` and ``<folder>/attempts`` (the sha256 of each render's manifest and acceptance document; a
    part's folder is ``<tag>-<part>``)."""
    import importlib.util

    path = _root(root) / "releases.py"
    name = f"_srbf_releases_{hashlib.sha256(str(path).encode()).hexdigest()[:8]}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up while the file runs
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    pins = {}
    for tag, release in module.RELEASES.items():
        pins[f"{tag}/manifest"] = release.manifest_sha256
        pins[f"{tag}/attempts"] = release.attempts_sha256
        for part in release.parts:
            pins[f"{tag}-{part.name}/manifest"] = part.manifest_sha256
            pins[f"{tag}-{part.name}/attempts"] = part.attempts_sha256 or "none"
    return pins


def frozen_set_missing(version: str, dev: str, protocols: Mapping[str, str],
                       frozen: Mapping[str, Any]) -> str | None:
    """Why this srbf must carry a frozen set for its protocol ``dev`` and does not (None when it need not, or does):
    any version from :data:`GATED_SINCE` on that is not a development version (``X.Y.Z``, ``X.Y.ZrcN``,
    ``X.Y.Z.postN``; not ``X.Y.Z.devN``), or a dev id published as a protocol."""
    if dev in frozen:
        return None
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    if match and tuple(int(g) for g in match.groups()) >= GATED_SINCE and not re.search(r"\.?dev\d*", version):
        return f"srbf {version} is a release and {dev} has no frozen set (scripts/freeze_paths.py {dev})"
    published = [public for public, named in protocols.items() if named == dev]
    if published:
        return f"{dev} is published as Protocol {published[0]} and has no frozen set (scripts/freeze_paths.py {dev})"
    return None


def judge_digests(root: Path | None = None) -> dict[str, str]:
    """The sources of the table judge and of the candidate judge (:func:`srbf.table.judge_dependencies`), hashed as
    their fingerprints hash them but without the library versions and the engine, which belong to the run."""
    from srbf.table import judge_dependencies

    root = _root(root)
    digests = {}
    for name, entry in (("table", "srbf.table"), ("candidates", "srbf.candidates")):
        sources, libraries = judge_dependencies(root, entry)
        h = hashlib.sha256()
        for p in sources:
            h.update(f"{p.relative_to(root)}\n".encode())
            h.update(p.read_bytes())
        h.update(("libraries=" + ",".join(libraries)).encode())
        digests[name] = h.hexdigest()[:16]
    return digests


def repo_files(repo: Path) -> tuple[dict[str, str], dict[str, str]]:
    """The files :data:`FROZEN_FILES` names in the checkout ``repo``: ``(files, configs)``, the sha256 (16 hex digits)
    of every file but the YAML configs, and each YAML config's rung digests (:func:`config_rungs`, comma-joined)."""
    files, configs = {}, {}
    for pattern in FROZEN_FILES:
        for path in sorted(repo.glob(pattern)):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            rel = str(path.relative_to(repo))
            if _is_config(rel):
                configs[rel] = ",".join(config_rungs(path))
            else:
                files[rel] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return files, configs


def freeze(root: Path | None = None, repo: Path | None = None, *, replay: bool = False,
           answers: Mapping[str, str] | None = None) -> dict[str, dict[str, str]]:
    """What a protocol freezes: every shipped method's answer path, the judges' sources, the draws every release pins
    (:func:`release_pins`), the checkpoints srbf pins (:func:`model_pins`) and, from a checkout, the repository files
    and the configs' rungs (:data:`FROZEN_FILES`) and, with ``replay``, each worker method's request replay
    (:mod:`srbf.request_replay`, run by the srbf installed). ``answers`` is the answer replay's group
    (:func:`srbf.answer_replay.probe`, from two runs on the cluster)."""
    entry = {"methods": {key: path.digest for key, path in sorted(answer_paths(root).items())},
             "judges": judge_digests(root),
             "draws": release_pins(root),
             "models": model_pins(root)}
    if repo is not None:
        entry["files"], entry["configs"] = repo_files(repo)
        if replay:
            from srbf.request_replay import replay_digests

            entry["replay"] = replay_digests(repo, root)
    if answers:
        entry["answers"] = dict(sorted(answers.items()))
    return entry


@dataclass
class FrozenCheck:
    """How the code differs from a frozen set: ``moved`` and ``removed`` break it, ``new`` (a method, a file or a
    config added since, a rung added to a config) does not."""
    moved: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    new: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.moved and not self.removed

    def __str__(self) -> str:
        lines = [f"moved: {k}" for k in self.moved] + [f"removed: {k}" for k in self.removed]
        lines += [f"new: {k}" for k in self.new]
        return "\n".join(lines) or "as frozen"


def check_frozen(frozen: Mapping[str, Mapping[str, str]], root: Path | None = None,
                 repo: Path | None = None) -> FrozenCheck:
    """Compare the code under ``root`` (and the checkout ``repo``, when given and the set froze files) with a frozen
    set (:func:`freeze`); a set that froze replays is replayed (about 4 s per worker method). Entries read
    ``<group>/<key>``: ``methods/pysr``, ``judges/table``, ``draws/2026-12/manifest``,
    ``models/psaegert/flash-ansr-v25.0-T8-120M/model.safetensors``, ``replay/pysr``,
    ``files/scripts/envs/pysr-requirements.txt``, ``configs/configs/evaluation/scaling/pysr_fastsrb.yaml``. A config
    passes as long as every frozen rung is still one of its rungs: a rung added is new, a rung changed or dropped (or a
    key changed outside the sweeps, which changes every rung) is moved. The ``answers`` group takes the cluster to
    replay, so it is left to ``scripts/answer_replay.py check`` (:func:`srbf.answer_replay.check`)."""
    now = freeze(root, repo if (repo is not None and "files" in frozen) else None)
    if repo is not None and "replay" in frozen:  # replay only the frozen methods; a new one is new without a run
        from srbf.request_replay import replay, worker_blocks

        blocks = worker_blocks(repo, root)
        now["replay"] = {key: replay(blocks[key])[0] for key in frozen["replay"] if key in blocks}
        now["replay"].update({key: "" for key in blocks if key not in frozen["replay"]})
    result = FrozenCheck()
    for group, then in frozen.items():
        current = now.get(group)
        if current is None:  # files and configs, without a checkout to read them from
            continue
        for key, digest in then.items():
            if key not in current:
                result.removed.append(f"{group}/{key}")
            elif group == "configs":
                old, new = set(digest.split(",")), set(current[key].split(","))
                if not old <= new:
                    result.moved.append(f"{group}/{key}: {len(old - new)} of {len(old)} rungs changed or dropped")
                elif new - old:
                    result.new.append(f"{group}/{key}: {len(new - old)} rungs added")
            elif current[key] != digest:
                result.moved.append(f"{group}/{key}")
        result.new += [f"{group}/{key}" for key in current if key not in then]
    return result
