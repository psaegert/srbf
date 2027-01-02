"""Whether a result file may be turned into numbers: what ``srbf run``, ``status``, ``merge``, ``analyze`` and
``table`` check in a file before they call it done or read it.

**Problems srbf itself failed.** A row whose ``error_class`` is ``infra`` is no answer of the method and no failure of
it either: the method never got to answer. Counted as a miss it would lower the method's numbers for a fault of the
campaign, so a file that holds such a row is not done. It is to be run again whole, once the cause is fixed.

**Other problems under one name.** A table puts the rows of one catalog side by side, so its files must pose the same
problems under the same protocol. The files of a catalog agree on their draws when the manifests of the renders they
read are the same (:func:`mixed_catalogs`), whichever repeat each one read. Two renders with different manifests can
still hold the same points: a catalog of measured data has only its own rows to draw from. Neither the manifest nor the
SHA-256 of the draws file tells: both cover the name of the engine a render was made with. So each file's points decide,
problem by problem, by a hash of the arrays the file itself holds.

**Numbers judged in two places.** A run judges its candidates where it runs, a table is judged where ``srbf table`` runs,
so the candidates stored beside its files can come from another judge, or from a computer that gives a value other last
digits (:mod:`srbf.judge_environment`). :func:`mixed_judges` tells the two apart.

**Second tries.** A fit that hung is stopped and the problem fitted once more (docs/adapters.md, "Time limits"). Such a row
looks like any other, so ``srbf table`` counts them per method and budget (:func:`hung_lines`).
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, NamedTuple, Sequence

import numpy as np

from srbf.releases import release_of
from srbf.result_report import hung_line, report_rows
from srbf.rungs import RESULT_FILE

#: What to do with a file that holds problems srbf itself failed. Not ``--no-resume``: its first save overwrites the
#: answers the file does hold.
RUN_AGAIN = ("Fix the cause, move each file and its directory <name>.candidates/ aside, and give the command that wrote it "
             "again: it then starts from the first problem")


class OtherRun(ValueError):
    """A result file that is not this run's: another run wrote it, or it holds other problems than this run reads. The
    message names the file, what differs, and what can be done."""


#: Part of the key under which :func:`file_facts` keeps a file's facts: raised whenever the facts change.
_FACTS_VERSION = 7
#: The columns of a result file that hold a problem's points, without and with noise.
_POINTS = ("x", "y", "y_noisy", "x_val", "y_val", "y_noisy_val")


def infra_rows(snapshot: Mapping[str, Any]) -> int:
    """How many rows of a result file srbf itself failed (``error_class: infra``); 0 for a file written before srbf
    recorded the class."""
    return sum(kind == "infra" for kind in snapshot.get("error_class") or ())


def infra_by_file(path: str, snapshot: Mapping[str, Any]) -> dict[str, int]:
    """:func:`infra_rows` by the file that holds them, for the results of the output ``path``: that file, or where they
    were read from its shards (:func:`srbf.shards.read_shards`), the shards. The problems are dealt out to the shards in
    turn, so a row's index tells its shard."""
    shards = (snapshot.get("__meta__") or {}).get("shards") or {}
    if os.path.exists(path) or not shards.get("count"):
        return {path: infra_rows(snapshot)}
    from srbf.shards import shard_output_path

    count = int(shards["count"])
    held = Counter(int(row) % count for row, kind in zip(snapshot.get("eval_row_index") or (), snapshot.get("error_class") or ())
                   if kind == "infra")
    return {shard_output_path(path, index, count): rows for index, rows in sorted(held.items())}


def listed(lines: Iterable[str], most: int = 20) -> str:
    """``lines`` indented, one below the other; beyond ``most`` the last line says how many were left out."""
    lines = list(lines)
    left_out = [f"and {len(lines) - most} more"] if len(lines) > most else []
    return "\n".join(f"  {line}" for line in [*lines[:most], *left_out])


def infra_message(counts: Mapping[str, int]) -> str:
    """The files that hold problems srbf itself failed (file -> how many), named with their counts."""
    held = {name: count for name, count in counts.items() if count}
    return (f"{len(held)} result file(s) hold problems that srbf itself failed (error_class infra), which say nothing "
            f"about the method:\n" + listed(f"{name}: {count} row(s)" for name, count in held.items()))


def _points(snapshot: Mapping[str, Any], repeat: Any) -> dict[str, str]:
    """A hash of the points of every problem in a result file that holds them, by the draw's repeat and the problem's
    row."""
    rows = snapshot.get("eval_row_index") or ()
    out = {}
    for row, *arrays in zip(rows, *(snapshot.get(name) or [None] * len(rows) for name in _POINTS)):
        if arrays[0] is None:
            continue
        digest = hashlib.sha256()
        for array in arrays:
            values = np.asarray([] if array is None else array, dtype=np.float64)
            digest.update(f"{values.shape}".encode() + values.tobytes())
        out[f"{repeat}/{row}"] = digest.hexdigest()[:16]
    return out


def _protocols(meta: Mapping[str, Any]) -> list[str]:
    """The protocol ids the rows of a result file ran under: its run's, and those of the runs and shards that wrote the
    file with it. A run from before srbf recorded the id ran under the protocol of the release its draws belong to."""
    release = release_of((meta.get("draws") or {}).get("manifest_sha256"))
    otherwise = "not recorded" if release is None else release.dev
    earlier = [entry.get("identity") or {} for key in ("runs", "shard_identities") for entry in meta.get(key) or ()]
    return sorted({str(run.get("protocol_dev") or otherwise) for run in [meta, *earlier]})


def _missing(snapshot: Mapping[str, Any], meta: Mapping[str, Any]) -> str | None:
    """What a result file says about problems of its run that it does not hold; None where it says nothing. A shard and a
    merged file say it; the file of a run without shards does not record how many problems the run has."""
    if (meta.get("shards") or {}).get("partial"):
        return "merged from shards that were missing or not finished"
    problems = (meta.get("shard") or {}).get("problems")
    rows = max((len(values) for key, values in snapshot.items() if key != "__meta__"), default=0)
    return f"{rows} of the shard's {problems} problems" if problems is not None and rows < problems else None


def missing_message(facts: Mapping[str, Mapping[str, Any]]) -> str | None:
    """The result files ``facts`` (:func:`file_facts`) that do not hold all problems of their run, with what they say
    about it; None when there are none."""
    held = [f"{name}: {fact['missing']}" for name, fact in sorted(facts.items()) if fact["missing"]]
    return f"{len(held)} result file(s) do not hold every problem of their run:\n{listed(held)}" if held else None


def hung_lines(facts: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The problems of one method's result files ``facts`` (:func:`file_facts`) whose fit hung and that were fitted
    again: one line per budget that has any."""
    budgets: dict[int, tuple[Counter[str], Counter[str]]] = {}
    for name, fact in facts.items():
        named = RESULT_FILE.search(os.path.basename(name))
        if named is None:
            continue
        posed, hung = budgets.setdefault(int(named.group(1)), (Counter(), Counter()))
        posed["posed"] += fact["posed"]
        hung.update(fact["hung"])
    return [f"budget {budget}: of {posed['posed']} problems, {hung_line(hung)}"
            for budget, (posed, hung) in sorted(budgets.items()) if hung]


def _facts(path: str) -> dict[str, Any]:
    from srbf.candidates import problem_key
    from srbf.table import recorded_catalog

    with open(path, "rb") as handle:
        snapshot = pickle.load(handle)
    meta = snapshot.get("__meta__") or {}
    draws = meta.get("draws") or {}
    manifest = draws.get("manifest_sha256")
    report = report_rows(snapshot)
    rows = snapshot.get("eval_row_index") or ()
    catalogs = snapshot.get("catalog") or [None] * len(rows)
    candidates = snapshot.get("n_candidates") or [None] * len(rows)
    return {"infra": infra_rows(snapshot), "posed": report.posed, "hung": dict(report.hung),
            "missing": _missing(snapshot, meta), "manifest": manifest, "protocols": _protocols(meta), "catalog": recorded_catalog(meta),
            "problems": [problem_key(row, catalog) for row, catalog in zip(rows, catalogs) if row is not None],
            "stored": [problem_key(row, catalog) for row, catalog, n in zip(rows, catalogs, candidates) if row is not None and n],
            "points": _points(snapshot, draws.get("repeat")) if manifest else {}}


def file_facts(files: Iterable[str], cache_dir: str | None = None) -> dict[str, dict[str, Any]]:
    """What ``srbf table`` checks of every result file before it judges any: ``infra``, the rows srbf itself failed;
    ``posed``, its problems, and ``hung``, how many of them were fitted again after a hang and how that ended;
    ``missing``, what the file says about problems it does not hold (None: nothing);
    ``manifest``, the SHA-256 of its draws' manifest (None for problems drawn in the run); ``protocols``, the protocol
    ids its rows ran under; ``catalog``, the catalog its run read (:func:`srbf.table.recorded_catalog`); ``problems``, the key
    of each problem (:data:`srbf.candidates.ProblemKey`), and ``stored``, of those whose candidates were stored; ``points``,
    a hash of each problem's points; ``state``, the file's when all this was read (:func:`srbf.table.file_state`). Reading them means
    reading the file; with ``cache_dir`` they are kept per file (path and state) under ``<cache_dir>/checks``. A file that
    cannot be read, or changes meanwhile (one that is still being copied), is left out: the table does not count it and says so."""
    from srbf.table import file_state

    out: dict[str, dict[str, Any]] = {}
    for name in files:
        try:
            state = file_state(name)
        except OSError:                       # gone since it was listed, or a link to nothing
            continue
        key = hashlib.sha256(f"{_FACTS_VERSION}|{os.path.abspath(name)}|{state[0]}|{state[1]}".encode()).hexdigest()
        side = Path(cache_dir, "checks", key[:2], f"{key}.json") if cache_dir else None
        if side is not None and side.exists():
            out[name] = dict(json.loads(side.read_text(encoding="utf-8")), state=state)
            continue
        try:
            fact = _facts(name)
            if file_state(name) != state:
                continue
        except (OSError, EOFError, pickle.UnpicklingError):
            continue
        out[name] = dict(fact, state=state)
        if side is not None:
            side.parent.mkdir(parents=True, exist_ok=True)
            tmp = side.with_name(f"{side.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(fact), encoding="utf-8")
            os.replace(tmp, side)
    return out


def _renders(names: Sequence[str], facts: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """The draws each of ``names`` (the files of one catalog) read, as a text that is the same for files that posed the
    same problems: the manifest's first digits, or those of an equal render that more of the files read."""
    by_manifest: dict[str | None, list[str]] = {}
    for name in names:
        by_manifest.setdefault(facts[name]["manifest"], []).append(name)
    out: dict[str, str] = {}
    known: dict[str, dict[str, str]] = {}                   # the renders found to differ, each with its points
    for manifest, files in sorted(by_manifest.items(), key=lambda item: -len(item[1])):
        if manifest is None:
            out.update(dict.fromkeys(files, "problems drawn in the run"))
            continue
        label = next((label for label, points in known.items()
                      if all(_shares_all(facts[name]["points"], points) for name in files)), f"draws {manifest[:8]}")
        for name in files:
            out[name] = label
            known.setdefault(label, {}).update(facts[name]["points"])
    return out


def _shares_all(points: Mapping[str, str], known: Mapping[str, str]) -> bool:
    """Whether a file's ``points`` include problems of ``known`` and are the same for all of these."""
    shared = points.keys() & known.keys()
    return bool(shared) and all(points[key] == known[key] for key in shared)


def mixed_catalogs(facts: Mapping[str, Mapping[str, Any]]) -> str | None:
    """Why the result files ``facts`` (:func:`file_facts`; a file's directory names its catalog) cannot stand in one
    table: the catalogs whose files read different draws or ran under different protocols, with the files; None when
    there are none. Draws of another manifest count as the same when every problem both hold has the same points."""
    catalogs: dict[str, list[str]] = {}
    for name in sorted(facts):
        catalogs.setdefault(os.path.basename(os.path.dirname(name)), []).append(name)
    lines = []
    for catalog, names in sorted(catalogs.items()):
        renders = _renders(names, facts)
        groups: dict[str, list[str]] = {}
        for name in names:
            protocols = facts[name]["protocols"]
            groups.setdefault(f"{renders[name]}, protocol {' and '.join(protocols)}", []).append(name)
        if len(groups) == 1 and len(facts[names[0]]["protocols"]) == 1:
            continue
        lines.append(f"{catalog}:")
        for group, files in sorted(groups.items(), key=lambda item: -len(item[1])):
            lines += [f"  {group}: {len(files)} file(s)", listed([f"  {name}" for name in files], most=5)]
    if not lines:
        return None
    return ("the files of one catalog read other draws or ran under another protocol, so their rows do not answer the "
            "same problems under the same rules:\n" + "\n".join(lines))


def _stores(facts: Mapping[str, Mapping[str, Any]]) -> dict[str, set[Any]]:
    """The candidate stores beside the result files ``facts`` (:func:`file_facts`), each with the problems that these files
    hold. A store can hold more: a run that was killed has stored candidates of problems it had not saved yet."""
    from srbf.candidates import candidate_store_path

    out: dict[str, set[Any]] = {}
    for name, fact in facts.items():
        store = str(candidate_store_path(name))
        if os.path.isdir(store):
            out.setdefault(store, set()).update(tuple(key) if isinstance(key, list) else key for key in fact["problems"])
    return dict(sorted(out.items()))


def waiting_message(facts: Mapping[str, Mapping[str, Any]]) -> str | None:
    """The stores beside the result files ``facts`` (:func:`file_facts`) whose candidates a run has left unjudged
    (``runner.judge_candidates: false``), as a message, or None. They have no front yet, and no price."""
    from srbf.candidates import waiting_problems

    counts = {store: waiting_problems(store, problems) for store, problems in _stores(facts).items()}
    waiting = [f"{store}: {problems} problem(s)" for store, problems in counts.items() if problems]
    if not waiting:
        return None
    return ("the candidates of these stores wait for their judgement (runner.judge_candidates: false):\n"
            + listed(waiting, most=5) + "\nJudge them with `srbf rejudge RESULT_FILE ...`")


def not_stored_message(facts: Mapping[str, Mapping[str, Any]]) -> str | None:
    """The result files ``facts`` (:func:`file_facts`) with problems whose candidates were stored, by the count in their row,
    and are not in the store beside the file: it was not copied with the file, or it is damaged. As a message, or None."""
    from srbf.candidates import candidate_store_path, problems_not_stored

    missing = []
    for name, fact in sorted(facts.items()):
        stored = [tuple(key) if isinstance(key, list) else key for key in fact["stored"]]
        if stored and (gone := problems_not_stored(name, stored)):
            missing.append(f"{name}: {len(gone)} of {len(stored)} problem(s) are not in {candidate_store_path(name)}")
    if not missing:
        return None
    return ("the candidates of these files are missing in the stores beside them, so no front can be measured on them:\n"
            + listed(missing, most=5) + "\nCopy the whole store with its result file. A run that was given another folder "
            "(runner.candidates) has its candidates there")


class MixedJudges(NamedTuple):
    """What :func:`mixed_judges` found, each as a message or None: candidates of another judge, and candidates of this one
    that were judged on another computer or do not say where."""

    judges: str | None
    environments: str | None


def mixed_judges(facts: Mapping[str, Mapping[str, Any]], engine_name: str) -> MixedJudges:
    """How the candidates stored beside the result files ``facts`` (:func:`file_facts`) were judged otherwise than a table made here with the
    engine ``engine_name``. **Another judge** has other source or libraries (its fingerprint), another SimpliPy, engine or
    rules (:data:`srbf.judge_environment.JUDGE_FACTS`): labels can differ. **Another environment** has another math
    library, another Python or a processor with other kernels: last digits can. A store that records no environment
    counts as the second. An engine is known by the checksum of its rules where both sides have one, and by its name
    otherwise. Files without a store are not asked."""
    from srbf.candidates import judge_identity, judged_with
    from srbf.judge_environment import JUDGE_FACTS, UNKNOWN

    identity = judge_identity(engine_name)
    here, judge = identity["environment"], identity["fingerprint"]
    groups: tuple[dict[str, dict[str, int]], dict[str, dict[str, int]]] = ({}, {})
    for store, held in _stores(facts).items():
        for (fingerprint, text), problems in judged_with(store, held).items():
            environment = json.loads(text) if text else None
            other = [] if environment is None else [n for n in {**here, **environment} if environment.get(n) != here.get(n)]
            if "rules" not in other and here["rules"] != UNKNOWN:   # one engine, by its name here and by its path there
                other = [n for n in other if n != "engine"]
            differs = [f"candidate judge {fingerprint}"] * (fingerprint != judge)
            differs += ["no environment recorded"] * (environment is None)
            differs += [f"{name} {(environment or {}).get(name, 'not recorded')}" for name in other]
            if differs:
                kind = 0 if fingerprint != judge or set(other) & set(JUDGE_FACTS) else 1
                groups[kind].setdefault(", ".join(differs), {})[store] = problems

    def message(found: Mapping[str, Mapping[str, int]], what: str) -> str | None:
        if not found:
            return None
        lines = [f"  here: candidate judge {judge}, " + ", ".join(f"{name} {value}" for name, value in here.items())]
        for group, stores in sorted(found.items(), key=lambda item: -len(item[1])):
            lines += [f"  {group}: {sum(stores.values())} problem(s) in {len(stores)} store(s)",
                      listed([f"  {name}" for name in stores], most=5)]
        return what + "\n" + "\n".join(lines)

    return MixedJudges(
        message(groups[0], "stored candidates were judged by another judge than this table's (srbf's judging code, the "
                           "libraries it imports, SimpliPy or its rules), and its labels can differ:"),
        message(groups[1], "stored candidates were judged with another math library, Python or processor kernels than this "
                           "table, or do not say with which, and the last digits of a value can differ:"))


__all__ = ["MixedJudges", "OtherRun", "RUN_AGAIN", "file_facts", "hung_lines", "infra_by_file", "infra_message",
           "infra_rows", "listed", "missing_message", "mixed_catalogs", "mixed_judges", "not_stored_message", "waiting_message"]
