"""Answer replay: a method's answers on a fixed few problems of every catalog, run again under new code and compared
with the answers a release recorded.

The answer-path fingerprints (:mod:`srbf.answer_path`) and the request replay (:mod:`srbf.request_replay`) show what
can move a method's answers: srbf's code, and the libraries srbf calls. This replay shows whether they moved. It runs a
method the way ``srbf run`` runs it (the same runner, worker, environment, draws and config, at the config's first
rung), on the first ``problems`` problems of each experiment, and compares the answers row by row: the answer as the
method wrote it, as srbf read it, whether there is one, and why not. Only a method whose answers repeat (two runs of
the same code on the same machine type give the same answers, :func:`probe`) can be replayed; for the others
the fingerprints and the request replay are what holds.

A replay runs where the release's runs ran (the reference partition of its cluster): the kernels a numerical library
picks depend on the processor, so a method's answers can, too.

The steps (``scripts/answer_replay.py``):

- :func:`replay_config`: a run config for the replay, from the config of the release's run;
- ``srbf run`` on it;
- :func:`answers`: the answers of the result files, per method, with a digest (:func:`digest`) and the processors and
  GPUs they ran on;
- :func:`probe`: two such runs of the same code, as the frozen set's ``answers`` group: per method its digest, or
  :data:`UNREPEATABLE` when the two runs disagree;
- :func:`check`: a later run against that group (and :func:`compare`, row by row, against the answers of the run that
  froze it).

The frozen set cannot replay answers itself (that takes the cluster), so :func:`srbf.answer_path.check_frozen` leaves
the ``answers`` group to :func:`check`.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

#: What a row's answer is, for the replay: the answer as the method wrote it, as srbf read it, whether the row has an
#: answer, and why not (``error_class``). Times, FVUs and candidates are left out: times change from run to run, and
#: FVUs and candidates follow from the answer and the judge (:mod:`srbf.request_replay` holds the judge).
ANSWER_FIELDS = ("predicted_expression", "predicted_expression_prefix", "prediction_success", "error_class")
#: The files a ``model_adapter`` block writes besides the results, by option, with the suffix a replay gives them.
LOGS = {"hang_log": ".hangs.jsonl", "worker_log": ".worker.log"}
#: The ``answers`` entry of a method whose answers did not repeat: the fingerprints and the request replay hold it.
UNREPEATABLE = "unrepeatable"


def method_key(block: Mapping[str, Any]) -> str:
    """The key a ``model_adapter`` block's method has in the frozen set (``pysr``, ``subprocess:dso``, ...)."""
    from srbf.answer_path import method_of

    adapter_type, worker = method_of(block)
    return f"subprocess:{worker}" if adapter_type == "subprocess" else adapter_type


def method_file(method: str) -> str:
    """A method key (``subprocess:dso``) as a file name (``subprocess_dso``)."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", method)


def load_experiments(config: str | Mapping[str, Any]) -> list[str]:
    """The experiment names of a run config (empty for a config without experiments)."""
    from srbf.config import load_run_config

    return list(load_run_config(config).get("experiments") or [])


def pick(names: Iterable[str], n: int) -> list[str]:
    """The fixed subset rule: of the names sorted, ``n`` spread evenly (the first, then every ``len/n``-th). A rule, so
    the next release picks the same way; the list a release replays is committed, not picked again per run."""
    ordered = sorted(names)
    step = max(len(ordered) / n, 1.0)
    return [ordered[int(i * step)] for i in range(min(n, len(ordered)))]


def read_experiments(path: str | Path) -> list[str]:
    """An experiments file: one name per line; blank lines and ``#`` comments are skipped."""
    lines = (line.split("#", 1)[0].strip() for line in Path(path).read_text().splitlines())
    return [line for line in lines if line]


def replay_config(config: str | Mapping[str, Any], *, problems: int, out_dir: str | Path, tag: str | None = None,
                  experiments: Iterable[str] | None = None) -> tuple[str, dict[str, Any]]:
    """The method of ``config`` and a run config that replays it: every experiment at its first rung, on its first
    ``problems`` problems, writing ``<out_dir>/<method>/<tag>__<experiment>.pkl`` (``tag`` defaults to the config
    file's stem, so a method's configs do not share files) and its logs (:data:`LOGS`) under ``<out_dir>/<method>/logs``.
    ``experiments`` keeps the experiments it names (all by default; a name the config lacks is an error). Everything
    else (the data source and its draws, the adapter with its interpreter and options, the runner's other settings) is
    the config's own."""
    from srbf.config import extract_run_section, load_run_config, select_experiment
    from srbf.sweep import resolve_sweeps

    if problems < 1:
        raise ValueError(f"problems must be >= 1, got {problems}")
    raw = load_run_config(config)
    tag = tag or (Path(config).stem if isinstance(config, (str, Path)) else "run")
    names = list(raw.get("experiments") or []) or [None]
    if experiments is not None:
        keep = list(experiments)
        unknown = sorted(set(keep) - set(names))
        if unknown:
            raise ValueError(f"experiments the config lacks: {', '.join(unknown)}")
        names = [name for name in names if name in set(keep)]
    method = None
    runs: dict[str, Any] = {}
    for name in names:
        section = select_experiment(raw, name) if name is not None else dict(raw)
        first, _ = resolve_sweeps(section)[0]
        run = extract_run_section(first)
        block = run.get("model_adapter") or {}
        this = method_key(block)
        if method not in (None, this):
            raise ValueError(f"one method per config: {method} and {this}")
        method = this
        key = name or Path(str((run.get("data_source") or {}).get("catalog", "run"))).stem
        here = Path(out_dir) / method_file(this)
        runner = dict(run.get("runner") or {})
        runner.update({"limit": problems, "resume": True, "save_every": 1, "output": str(here / f"{tag}__{key}.pkl")})
        adapter = dict(block)
        for option, suffix in LOGS.items():  # the logs the run writes go beside its results, not to the release's
            if adapter.get(option):
                adapter[option] = str(here / "logs" / f"{tag}__{key}{suffix}")
        runs[key] = {**run, "model_adapter": adapter, "runner": runner}
    assert method is not None
    return method, {"experiments": runs}


def _method(meta: Mapping[str, Any]) -> str | None:
    """The method key of a result file, from the config text it stores."""
    import yaml

    try:
        config = yaml.safe_load(meta.get("config_text") or "") or {}
    except yaml.YAMLError:
        return None
    from srbf.config import extract_run_section, select_experiment

    section = select_experiment(config, meta.get("experiment")) if config.get("experiments") else config
    block = extract_run_section(section).get("model_adapter")
    return method_key(block) if isinstance(block, Mapping) and block.get("type") else None


def _machines(meta: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Where a result file's rows ran: its system, each merged shard's, each continued run's."""
    systems = [meta.get("system")] + list((meta.get("shards") or {}).get("systems") or [])
    systems += [run.get("system") for run in meta.get("runs") or [] if isinstance(run, Mapping)]
    return [{"cpu_model": s.get("cpu_model"), "gpu": s.get("gpu")} for s in systems if isinstance(s, Mapping)]


def _rows(path: Path) -> tuple[str | None, dict[str, dict[str, Any]], list[dict[str, Any]]]:
    from srbf.shards import _load

    columns, meta = _load(str(path))
    n = len(columns.get("prediction_success") or [])
    experiment = path.stem  # <config>__<experiment>, as replay_config names it
    out = {}
    for i in range(n):
        eq = columns.get("benchmark_eq_id", [None] * n)[i]
        row = columns.get("eval_row_index", [i] * n)[i]
        answer = {}
        for field in ANSWER_FIELDS:
            value = (columns.get(field) or [None] * n)[i]
            if field == "predicted_expression_prefix" and value is not None:
                value = " ".join(map(str, value))
            answer[field] = value if value is None or isinstance(value, (str, bool, int, float)) else str(value)
        out[f"{experiment}/{eq}/{row}"] = answer
    return _method(meta), out, _machines(meta)


def answers(result_dir: str | Path) -> dict[str, dict[str, Any]]:
    """The answers under ``result_dir`` (``<method>/<experiment>.pkl``, as :func:`replay_config` writes them): per
    method (its key, read from the config each file stores) its rows (``<file>/<problem>/<row>`` -> the
    :data:`ANSWER_FIELDS`) and their :func:`digest`."""
    rows: dict[str, dict[str, Any]] = {}
    machines: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(Path(result_dir).glob("*/*.pkl")):
        if ".shard-" in path.name:
            continue
        method, found, where = _rows(path)
        key = method or path.parent.name
        rows.setdefault(key, {}).update(found)
        machines.setdefault(key, []).extend(where)
    return {method: {"rows": found, "digest": digest(found),
                     "processors": sorted({str(m["cpu_model"]) for m in machines[method]}),
                     "gpus": sorted({str(m["gpu"]) for m in machines[method] if m["gpu"]})}
            for method, found in sorted(rows.items()) if found}


def digest(rows: Mapping[str, Any]) -> str:
    """16 hex digits of the rows' answers (canonical JSON)."""
    return hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()[:16]


def compare(reference: Mapping[str, Mapping[str, Any]], current: Mapping[str, Mapping[str, Any]],
            methods: Iterable[str] | None = None) -> dict[str, dict[str, list[str]]]:
    """Per method (``methods``, default those in both), the rows whose answer differs, the rows ``current`` lacks
    and the rows it has that ``reference`` does not."""
    names = sorted(methods) if methods is not None else sorted(set(reference) & set(current))
    out = {}
    for name in names:
        then = (reference.get(name) or {}).get("rows") or {}
        now = (current.get(name) or {}).get("rows") or {}
        out[name] = {"differ": sorted(k for k in set(then) & set(now) if then[k] != now[k]),
                     "missing": sorted(set(then) - set(now)), "added": sorted(set(now) - set(then))}
    return out


def probe(first: Mapping[str, Mapping[str, Any]], second: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """The frozen set's ``answers`` group from two runs of the same code on the same machine type: per method in both,
    its digest when the two runs gave the same answers on the same rows, else :data:`UNREPEATABLE`."""
    return {name: (first[name]["digest"] if not any(result.values()) else UNREPEATABLE)
            for name, result in compare(first, second).items()}


def unrepeatable(frozen: Mapping[str, str]) -> list[str]:
    """The methods an ``answers`` group froze as :data:`UNREPEATABLE`, sorted: only their fingerprint and request
    replay hold them."""
    return sorted(name for name, value in frozen.items() if value == UNREPEATABLE)


def check(frozen: Mapping[str, str], current: Mapping[str, Mapping[str, Any]]) -> dict[str, list[str]]:
    """A run's answers against the frozen ``answers`` group: ``moved`` (a repeatable method whose digest changed),
    ``missing`` (a frozen method the run lacks), ``unrepeatable`` (frozen as such, so not compared) and ``new`` (a
    method the group does not hold). Only ``moved`` and ``missing`` fail."""
    out: dict[str, list[str]] = {"moved": [], "missing": [], "unrepeatable": [], "new": []}
    for name, frozen_digest in sorted(frozen.items()):
        if frozen_digest == UNREPEATABLE:
            out["unrepeatable"].append(name)
        elif name not in current:
            out["missing"].append(name)
        elif current[name]["digest"] != frozen_digest:
            out["moved"].append(name)
    out["new"] = sorted(set(current) - set(frozen))
    return out
