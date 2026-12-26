"""The timing ladder on the suite's timing order: one machine, one budget at a time, each on as many problems as its
speed allows, so that a slow budget is timed on few problems and a fast one on many (docs/headline.md, A budget's time).

    SRBF_ROOT=<root> CUDA_VISIBLE_DEVICES=0 python scripts/run_timing_ladder.py \\
        -c configs/evaluation/release-2026-12/pysr.yaml --order <root>/data/timing_order.json --model-name pysr \\
        [--model-path DIR] [--rungs 1,2,4,...] [--up-to RUNG] [--at-least RUNG=N] [--leave-out FILE] [--save-every N] \\
        [--host NAME] [--dry-run]

A budget starts on the first 40 problems of the order. While its measured time lies below the prefix's band (64 s, 8 s,
1 s, 1/8 s) it moves on to the first 128, 1,024, 8,192 and then all problems; in each prefix a problem type with fewer
than 4 answered fits goes on along its own order until it has them, at most to its part of the next prefix
(srbf.timing_order.next_step). Every budget is one result file that only grows,
<root>/results/evaluation/timing/<model-name>/order/<rung file>, and names the catalog of each row. The rule reads
nothing but that file, so an interrupted ladder goes on where it stopped. A budget that is timed leaves
<root>/timing/<model-name>/marks/order_<rung>.done, a JSON record of its time, the prefix it ended on, each type's
problems and answered fits, and the types its time counts. A row that failed outside the method (error_class infra)
stops the budget with a message: its result file has to be moved aside, with the directory <name>.candidates/ beside it,
and the budget run again. The file still holds the answers of the other rows.

``--at-least 1024=256`` times budget 1024 on at least the order's first 256 problems, ``--at-least 1024=measured:64`` on
at least the first 64 measured ones; repeat it for more. The rule above decides first, then the further problems are added,
and all of them make the budget's time. The result file records the parts of the order it was run on, so a later call keeps
the further problems of an earlier one, whether it names them or not.

``--leave-out problems.csv`` does not time the problems the file lists, at any rung of the call. The file has the columns
``catalog``, ``row`` and ``eq_id``, and row and eq_id must name the same problem of the catalog's draws. A problem left
out keeps its place in the order and counts like one without an answer: it is in no mean, and the other problems' chances
stay those of the whole sample. The budget's mark names those of its problems that were left out (``left_out``: catalog
and row). The result file records the list, so a later call leaves them out too, whether it names them or not. A problem
that the file already holds a fit of is not left out.

``--save-every N`` writes the result file every N problems instead of as often as the config says. A write takes the longer
the more rows the file holds, so a fast budget with thousands of problems is done sooner with fewer writes. It lies between
two fits and is in no fit time. A run that is killed loses the fits since the last write: use it for budgets whose N fits
take minutes (``--up-to`` ends the call after them).

All catalogs of the config run through one adapter, started once per step, so the config's adapters must agree in
everything but the names of their log files.

**The whole suite** (``--full-suite``): every catalog of the config as the config draws it, one unit (a catalog at a
rung) at a time, rung by rung, on a machine that runs nothing else. It measures how well a method does, not its time.

    SRBF_ROOT=<root> python scripts/run_timing_ladder.py -c <config> --full-suite --model-name pysr \\
        [--model-path DIR] [--rungs 1,2,4,...] [--up-to RUNG] [--experiments a,b] [--refiner-workers 16]
        [--budget-hours 100] [--host NAME] [--dry-run]

The wall time of every finished unit is recorded in its marker. Before a rung starts, its cost is projected from the
previous rung times the measured growth of the last two rungs (2x while only one rung is known); a rung whose projection
does not fit in the remaining ``--budget-hours`` is skipped together with everything above it (marks/BUDGET_STOP records
why). It writes <root>/suite/<model-name>/<config stem>.timing.yaml (model_path overridden when given, refiner_workers
pinned, outputs under {{ROOT}}/results/evaluation/suite/<model-name>/<catalog>/<rung file>) and runs `srbf run` per unit,
with markers and logs under <root>/suite/<model-name>/marks/. It is resumable; `srbf run` resumes a partial file itself.

A unit is marked done only when `srbf run` ended with exit code 0: a unit whose file holds problems srbf itself failed
(error_class infra) counts as failed, and its log says how to run it again. A marker names what the unit was measured
with: the code, the unit's own settings, its catalog, its checkpoint and its worker. After a change of any of them the
finished unit goes through `srbf run` again, which compares its file with the run and fails the unit, without a fit, where
they differ. How this script was called (the config's path, the other experiments and rungs) does not matter. The marker of
a unit that failed so stays, and its seconds count towards the budget. To keep such files, pass `--allow-differing KEY` as
the unit's log says; the script never does so by itself.

**In both modes.** Setup before the clock (docs/fairness.md): every unit runs srbf's warm-up problem through the method
before its first problem (`runner.warmup: true`, in every worker process, after every restart too), unless the config
sets `runner.warmup` itself. Loading, compiling and the warm-up are recorded in each result file's __meta__['setup'],
never in a fit time. With --host, the script refuses to run on any other machine.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import socket
import subprocess
import sys
from collections.abc import Collection, Sequence
from typing import Any
import time
from pathlib import Path

import yaml

from srbf.config import build_catalog_source, load_config, select_experiment
from srbf.data_sources import write_plan
from srbf.finished import is_done, unit_stamp
from srbf.frozen_draws import sha256_file
from srbf.paths import substitute_root_path
from srbf.sweep import Sweep, resolve_sweeps
from srbf.timing_order import BudgetTime, Segment, Step, check_order, next_step, segment_rows, timed_fits, type_prefix


THREAD_CAPS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "BLIS_NUM_THREADS")
"""Environment variables that cap a library's thread pool; the timed runs get none of them (every method gets the
whole reference machine)."""


def _sweep_representer(dumper: Any, data: Any) -> Any:
    body = {"values": list(data.values)}
    if data.name is not None:
        body = {"name": data.name, **body}
    return dumper.represent_mapping("!sweep", body)


yaml.add_representer(Sweep, _sweep_representer)


def ladder_of(cfg: Any, experiment: str) -> list[int]:
    """The rungs of the experiment's `ladder` sweep under `model_adapter`, as `srbf run --sweep-filter ladder=N` names
    them (srbf.sweep.resolve_sweeps): the draw budget of a flash-ansr config (generation_overrides.kwargs.draws) or a
    baseline's own compute axis (candidates_per_bag / beam_width / n_samples), never the log files swept with it."""
    rungs = resolve_sweeps({"model_adapter": select_experiment(cfg, experiment)["model_adapter"]})
    if any("ladder" not in labels for _, labels in rungs):
        raise KeyError(f"experiment {experiment!r}: no sweep named `ladder` under model_adapter")
    return list(dict.fromkeys(int(labels["ladder"]) for _, labels in rungs))


def budget_decision(rung_seconds: dict[int, float], done_rungs: list[int], next_rung: int,
                    budget_seconds: float | None) -> tuple[bool, str]:
    """Whether `next_rung` may start under the budget. `rung_seconds` maps a rung to the wall time of its finished
    units; `done_rungs` are the rungs finished completely so far, in ladder order."""
    if budget_seconds is None:
        return True, "no budget"
    spent = sum(rung_seconds.values())
    if spent >= budget_seconds:
        return False, f"spent {spent / 3600:.1f} h >= budget {budget_seconds / 3600:.1f} h"
    if not done_rungs:
        return True, f"first rung; spent {spent / 3600:.1f} h"
    last = rung_seconds.get(done_rungs[-1], 0.0)
    growth = 2.0
    if len(done_rungs) >= 2 and rung_seconds.get(done_rungs[-2], 0.0) > 0:
        growth = max(1.0, last / rung_seconds[done_rungs[-2]])
    projected = last * growth
    if spent + projected > budget_seconds:
        return False, (f"rung {next_rung} projected {projected / 3600:.1f} h (last rung {last / 3600:.1f} h x growth "
                       f"{growth:.2f}) + spent {spent / 3600:.1f} h > budget {budget_seconds / 3600:.1f} h")
    return True, f"rung {next_rung} projected {projected / 3600:.1f} h, spent {spent / 3600:.1f} h of {budget_seconds / 3600:.1f} h"


ORDER_EXPERIMENT = "order"
"""The one experiment of a config that times budgets on the timing order."""


def order_config(cfg: Any, manifest: dict[str, Any], order: dict[str, str], model_name: str,
                 model_path: str | None, refiner_workers: int | None) -> dict:
    """The derived config of a ladder on the timing order ``manifest`` (``order``: its file and SHA-256): one experiment
    whose data source is the order over every catalog of ``cfg``, with the adapter and the runner those share, and a
    plan file per rung (:func:`plan_path`). Refuses a config whose catalogs are not the order's, or whose catalogs run
    through adapters or runners that differ in more than the names of their files."""
    names = list(cfg["experiments"])
    if set(names) != set(manifest["catalogs"]):
        differ = sorted(set(names) ^ set(manifest["catalogs"]))
        raise ValueError(f"the config and the timing order name different catalogs: {len(differ)}, first {differ[:3]}")
    derived = timing_config(cfg, names, model_name, model_path, refiner_workers, place=ORDER_EXPERIMENT)
    blocks = [derived["experiments"][e] for e in names]
    for part in ("model_adapter", "runner"):
        first = yaml.dump(blocks[0][part], sort_keys=True)
        other = [e for e, b in zip(names, blocks) if yaml.dump(b[part], sort_keys=True) != first]
        if other:
            raise ValueError(f"{len(other)} catalog(s) set another {part} than {names[0]} (first {other[0]}): one run on "
                             "the timing order has one")
    plans = Sweep([plan_path("{{ROOT}}", model_name, c) for c in ladder_of(cfg, names[0])], name="ladder")
    return {"experiments": {ORDER_EXPERIMENT: {
        "data_source": {"timing_order": dict(order), "plan": plans,
                        "catalogs": {e: b["data_source"] for e, b in zip(names, blocks)}},
        "model_adapter": blocks[0]["model_adapter"], "runner": blocks[0]["runner"]}}}


def plan_path(root: str, model_name: str, rung: int) -> str:
    """Where the ladder writes the parts of the order a budget runs (srbf.data_sources.write_plan)."""
    return f"{root}/timing/{model_name}/plans/{rung:06d}.json"


def rung_output(derived: dict, rung: int) -> Path:
    """The result file of ``rung`` in a config of :func:`order_config`."""
    output = derived["experiments"][ORDER_EXPERIMENT]["runner"]["output"]
    ladder = ladder_of(derived, ORDER_EXPERIMENT)
    if not isinstance(output, Sweep) or output.name != "ladder" or len(output.values) != len(ladder):
        raise ValueError("runner.output names one file for several rungs: it must sweep with the ladder")
    return Path(substitute_root_path(str(output.values[ladder.index(rung)])))


def further_problems(entries: list[str], ladder: list[int], counts: dict[str, int]) -> dict[int, list[Segment]]:
    """{budget: its further problems, in the order given} from ``--at-least`` entries RUNG=N and RUNG=TYPE:N. ``counts``:
    the order's problems per type. Refuses a budget the config does not have and more problems than there are."""
    out: dict[int, list[Segment]] = {}
    for entry in entries:
        rung, _, what = entry.partition("=")
        kind, _, number = what.rpartition(":")
        if not (rung.isdigit() and number.isdigit() and int(number) > 0) or (":" in what and kind not in counts):
            raise ValueError(f"--at-least {entry}: takes RUNG=N or RUNG=TYPE:N, TYPE one of {', '.join(counts)}")
        if int(rung) not in ladder:
            raise ValueError(f"--at-least {entry}: the config has no rung {rung}")
        have = counts[kind] if kind else sum(counts.values())
        if int(number) > have:
            raise ValueError(f"--at-least {entry}: the order has {have} {kind + ' ' if kind else ''}problems")
        out.setdefault(int(rung), []).append((kind, int(number)) if kind else int(number))
    return out


def problems_left_out(path: str, manifest: dict[str, Any], sources: dict[str, Any]) -> list[tuple[str, int]]:
    """The problems (catalog, row) that the ``--leave-out`` file ``path`` lists. ``sources``: each catalog's ``data_source``.
    Refuses a line whose eq_id is not the one that the catalog's draws hold in its row, a problem that is listed twice or is
    not in the order, and a file without problems or without one of the columns."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        lines = [(reader.line_num, line) for line in reader]
    absent = [c for c in ("catalog", "row", "eq_id") if c not in (reader.fieldnames or [])]
    if absent or not lines:
        raise ValueError(f"--leave-out {path}: " + (f"has no column {', '.join(absent)}" if absent else "lists no problem"))
    listed = {problem for t, d in manifest["types"].items() for problem in type_prefix(manifest, t, len(d["row"]))}
    names: dict[str, list[str]] = {}
    out: list[tuple[str, int]] = []
    for number, line in lines:
        catalog, row, eq_id = line["catalog"], line["row"] or "", line["eq_id"]
        where = f"--leave-out {path}, line {number}: {catalog} row {row}"
        if not row.isdigit() or (catalog, int(row)) not in listed:
            raise ValueError(f"{where} is not in the timing order")
        if catalog not in names:
            records = getattr(build_catalog_source(sources[catalog], target_size=None, skip=0).problem_source, "records", None)
            if records is None:
                raise ValueError(f"{where}: the config reads no frozen draws of this catalog, which would say what the row holds")
            names[catalog] = [str(record["eq_id"]) for record in records]
        if names[catalog][int(row)] != eq_id:
            raise ValueError(f"{where} is {names[catalog][int(row)]}, not {eq_id}")
        if (catalog, int(row)) in out:
            raise ValueError(f"{where} is listed twice")
        out.append((catalog, int(row)))
    return out


def budget_step(manifest: dict[str, Any], order_sha256: str, output: Path, at_least: Sequence[Segment] = (),
                left_out: Collection[tuple[str, int]] = ()) -> Step:
    """What the budget with the result file ``output`` runs next, or its time (srbf.timing_order.next_step). Refuses a
    file that was measured on another order than the one with this SHA-256. The parts of the order the file was run on
    stay in its sample; ``at_least`` names further ones. The problems its run left out stay out; ``left_out`` names further
    ones."""
    if not output.exists():
        return next_step(manifest, {}, at_least, left_out)
    with open(output, "rb") as fh:
        results = pickle.load(fh)
    recorded = (results.get("__meta__") or {}).get("timing_order") or {}
    if recorded.get("sha256") != order_sha256:
        raise ValueError(f"the result file was measured on another timing order ({recorded.get('sha256')}, not {order_sha256})")
    planned = [s if isinstance(s, int) else (str(s[0]), int(s[1])) for s in recorded.get("segments") or []]
    held_out = [(str(catalog), int(row)) for catalog, row in recorded.get("left_out") or []]
    return next_step(manifest, timed_fits(results), [*planned, *at_least], [*held_out, *left_out])


def budget_record(timed: BudgetTime, step: Step, stamp: str, manifest: dict[str, Any]) -> dict[str, Any]:
    """What a timed budget's mark records; ``stamp`` is the run's (srbf.finished.unit_stamp). ``left_out``, only where
    problems are left out: those of the budget's own problems on the order ``manifest``."""
    own = [list(p) for p in segment_rows(manifest, step.segments) if p in step.left_out]
    return {"stamp": stamp, "seconds": timed.seconds, "label": timed.label, "prefix": timed.prefix, "sizes": timed.sizes,
            "answered": timed.answered, "counted": list(timed.counted), "type_log10_time": timed.type_log10_time,
            "segments": [s if isinstance(s, int) else list(s) for s in step.segments],
            **({"left_out": own} if step.left_out else {})}


def timed_by(mark: Path, stamp: str) -> bool:
    """Whether the budget with this mark was timed by a run with this ``stamp``."""
    return mark.exists() and json.loads(mark.read_text()).get("stamp") == stamp


def run_flags(a: argparse.Namespace) -> list[str]:
    """This call's ``--save-every`` and ``--allow-differing`` entries, as ``srbf run`` takes them."""
    saving = [] if a.save_every is None else ["--save-every", str(a.save_every)]
    return saving + [part for key in a.allow_differing for part in ("--allow-differing", key)]


def run_order_ladder(a: argparse.Namespace, cfg: Any, ladder: list[int], env: dict[str, str]) -> int:
    """The ladder on the timing order (``--order``): every rung of ``ladder``, step by step until it is timed."""
    order_path = Path(a.order).resolve()
    manifest = json.loads(order_path.read_text(encoding="utf-8"))
    wrong = check_order(manifest)
    if wrong:
        sys.exit(f"{order_path} is no timing order: {'; '.join(wrong)}")
    unknown = sorted(set(ladder) - set(ladder_of(cfg, next(iter(cfg["experiments"])))))
    if unknown:
        sys.exit(f"the config has no rungs {unknown}")
    order = {"file": str(order_path), "sha256": sha256_file(order_path)}
    try:
        at_least = further_problems(a.at_least, ladder_of(cfg, next(iter(cfg["experiments"]))),
                                    {t: len(d["row"]) for t, d in manifest["types"].items()})
    except ValueError as refusal:
        sys.exit(str(refusal))
    try:
        derived = order_config(cfg, manifest, order, a.model_name, a.model_path, a.refiner_workers)
        outputs = {rung: rung_output(derived, rung) for rung in ladder}
    except ValueError as refusal:
        sys.exit(f"{a.config}: {refusal}")
    try:
        left_out = problems_left_out(a.leave_out, manifest, derived["experiments"][ORDER_EXPERIMENT]["data_source"]["catalogs"]
                                     ) if a.leave_out else []
    except (OSError, ValueError) as refusal:
        sys.exit(str(refusal))
    work = Path(a.root) / "timing" / a.model_name
    marks = work / "marks"
    marks.mkdir(parents=True, exist_ok=True)
    config_path = work / (Path(a.config).stem + ".order.yaml")
    config_path.write_text(f"# Timing ladder of {a.model_name} on the timing order {order_path.name}; derived from "
                           f"{a.config} by scripts/run_timing_ladder.py; do not edit by hand.\n"
                           + yaml.dump(derived, sort_keys=False, width=200))
    stamps = {rung: unit_stamp(derived, ORDER_EXPERIMENT, ladder=rung) for rung in ladder}
    print(f"{len(ladder)} budgets {ladder} on {order_path} (seed {manifest['seed']}, {manifest['suite_size']} problems); "
          f"root {a.root}; config {config_path}", flush=True)
    failed = 0
    for rung in ladder:
        tag, output, stamp = f"{ORDER_EXPERIMENT}_{rung:06d}", outputs[rung], stamps[rung]
        done = marks / f"{tag}.done"
        before = None           # the problems the last run was to fit
        compared = a.dry_run    # whether `srbf run` has compared the file with this run in this call
        while True:
            try:
                step = budget_step(manifest, order["sha256"], output, at_least.get(rung, ()), left_out)
            except ValueError as refusal:
                print(time.strftime("%H:%M:%S"), f"ladder={rung} NOT TIMED ({output}): {refusal}", flush=True)
                failed += 1
                break
            if step.outcome is None and step.missing == before:
                print(time.strftime("%H:%M:%S"), f"ladder={rung} NOT TIMED: the last run ended well and wrote none of its "
                      f"{len(step.missing)} problems to {output}", flush=True)
                failed += 1
                break
            before = step.missing
            # A budget an earlier call timed is run once more on what it holds: `srbf run` fits nothing then, and stops
            # where another srbf, run, worker or checkpoint wrote the file. Its mark stays: it records that budget's time.
            if step.outcome is not None and (compared or timed_by(done, stamp)):
                record = budget_record(step.outcome, step, stamp, manifest)
                if not a.dry_run:
                    done.write_text(json.dumps(record, indent=1) + "\n")
                    (marks / f"{tag}.failed").unlink(missing_ok=True)
                shown = "no time" if step.outcome.seconds is None else f"{step.outcome.seconds:.4g} s"
                print(time.strftime("%H:%M:%S"), f"ladder={rung} timed: {shown} on prefix {step.outcome.prefix}, answered "
                      f"{step.outcome.answered} of {step.outcome.sizes}"
                      + (f"; {step.outcome.label}" if step.outcome.label else "")
                      + (f"; {len(record['left_out'])} of its problems left out" if "left_out" in record else ""), flush=True)
                break
            cmd = [sys.executable, "-m", "srbf", "run", "-c", str(config_path), "--experiment", ORDER_EXPERIMENT,
                   "--sweep-filter", f"ladder={rung}", "-v",
                   *run_flags(a)]
            if a.dry_run:
                print("  ", f"ladder={rung}: {len(step.missing)} problems of {list(step.segments)}:", " ".join(cmd[3:]))
                break
            write_plan(plan_path(str(a.root), a.model_name, rung), order["sha256"], step.segments, step.left_out)
            t0 = time.time()
            with open(marks / f"{tag}.log", "a") as log:
                rc = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            print(time.strftime("%H:%M:%S"), f"ladder={rung} {list(step.segments)}: {len(step.missing)} problems rc={rc} "
                  f"{time.time() - t0:.0f}s", flush=True)
            if rc != 0:
                (marks / f"{tag}.failed").write_text(f"{rc}\n")
                print(f"  not timed, see {marks / f'{tag}.log'}", flush=True)
                failed += 1
                break
            compared = True
    print(f"finished: {len(ladder) - failed} budgets timed, {failed} failed", flush=True)
    return 1 if failed else 0


def timing_config(cfg: Any, experiments: list[str], model_name: str, model_path: str | None, refiner_workers: int | None,
                  place: str | None = None) -> dict:
    """The derived config: every catalog as the config draws it, its outputs under suite/<model_name>/<catalog>/, or with
    ``place`` in one directory of that name under timing/<model_name>/. Every unit warms the method up before its first
    problem (``runner.warmup``), unless the config says otherwise."""
    import copy

    out = copy.deepcopy(cfg)
    for e in experiments:
        block = out["experiments"][e]
        block["data_source"] = dict(block.get("data_source") or select_experiment(cfg, e)["data_source"])
        adapter = block["model_adapter"] = dict(block.get("model_adapter") or select_experiment(cfg, e)["model_adapter"])
        if model_path:
            adapter["model_path"] = model_path
        if refiner_workers is not None:
            adapter["refiner_workers"] = int(refiner_workers)
        runner = block["runner"] = dict(block.get("runner") or select_experiment(cfg, e)["runner"])
        runner.setdefault("warmup", True)       # setup before the clock: a timed fit never pays for a cold start
        kind = "suite" if place is None else "timing"
        prefix = f"{{{{ROOT}}}}/results/evaluation/{kind}/{model_name}/{place or e}/"
        runner["output"] = _moved(runner["output"], prefix)
        for key in ("worker_log", "hang_log"):     # the workers' logs go beside the results, as in the config
            if adapter.get(key):
                adapter[key] = _moved(adapter[key], prefix)
    return out


def _moved(path: Any, prefix: str) -> Any:
    """``path`` (a string or a sweep of them) with each file name kept and its directory replaced by ``prefix``."""
    if isinstance(path, Sweep):
        return Sweep([prefix + Path(str(v)).name for v in path.values], name=path.name)
    return prefix + Path(str(path)).name


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", required=True, help="a scaling config with a `ladder` sweep axis")
    ap.add_argument("--order", help="the suite's timing order (scripts/build_timing_order.py): time every budget on its prefixes")
    ap.add_argument("--full-suite", action="store_true",
                    help="run every catalog as the config draws it instead: a method's results on the whole suite")
    ap.add_argument("--model-name", required=True, help="output directory name under results/evaluation/timing/ (or suite/)")
    ap.add_argument("--model-path", help="override the config's model_path")
    ap.add_argument("--rungs", help="comma-separated rungs (default: the config's ladder)")
    ap.add_argument("--up-to", type=int, help="stop after this rung; the rungs above it stay for a later call (the queue "
                    "raises several model rows together, one rung at a time)")
    ap.add_argument("--at-least", action="append", default=[], metavar="RUNG=N",
                    help="with --order: time this rung on at least the order's first N problems, or with RUNG=TYPE:N on at "
                         "least the first N of a problem type; repeat for more")
    ap.add_argument("--leave-out", metavar="FILE",
                    help="with --order: do not time the problems this CSV file lists (columns catalog, row, eq_id); each "
                         "budget's mark names those of its problems that were left out")
    ap.add_argument("--experiments", help="comma-separated experiments (default: all in the config)")
    ap.add_argument("--refiner-workers", type=int, help="pin refiner_workers in every adapter block")
    ap.add_argument("--root", default=os.environ.get("SRBF_ROOT"), help="SRBF_ROOT (default: the environment)")
    ap.add_argument("--host", default=None, help="the measuring machine's hostname; when given, measuring elsewhere is refused")
    ap.add_argument("--budget-hours", type=float, help="wall-time budget of this model row; rungs that do not fit are skipped")
    ap.add_argument("--save-every", type=int, metavar="N",
                    help="handed to every `srbf run`: write the result file every N problems (default: the config's "
                         "runner.save_every). A run that is killed loses the fits since the last write")
    ap.add_argument("--allow-differing", action="append", default=[], metavar="KEY",
                    help="handed to every `srbf run` (repeat for more): keep finished files of a run that differs in this "
                         "entry; without it such a unit fails. The refusal in the unit's log prints what to type")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not a.root:
        sys.exit("set SRBF_ROOT or pass --root")
    os.environ["SRBF_ROOT"] = a.root
    host = socket.gethostname()
    if a.host and host != a.host and not a.dry_run:
        sys.exit(f"this is {host}, not {a.host}: this ladder is measured on {a.host} only")
    cfg = load_config(a.config)
    if "experiments" not in cfg:
        sys.exit("the config must define `experiments:` (one per catalog)")
    experiments = list(cfg["experiments"])
    if a.experiments:
        wanted = a.experiments.split(",")
        experiments = [e for e in experiments if e in wanted]
    ladder = [int(c) for c in a.rungs.split(",")] if a.rungs else ladder_of(cfg, experiments[0])
    if a.up_to is not None:
        ladder = [c for c in ladder if c <= a.up_to]
    if bool(a.order) == a.full_suite:
        sys.exit("pass exactly one of --order (the timing order) and --full-suite")
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    # Every method gets the whole machine (owner 2026-09-30): the harness caps no thread pool. A cap inherited from
    # the caller's environment is dropped too; a method that wants per-process limits (Flash-ANSR's refinement
    # workers pin their own BLAS pools) sets them itself.
    for cap in THREAD_CAPS:
        env.pop(cap, None)
    if a.order:
        if a.experiments or a.budget_hours:
            sys.exit("--order times each budget on the whole suite's order: --experiments and --budget-hours do not apply")
        return run_order_ladder(a, cfg, ladder, env)
    if a.at_least or a.leave_out:
        sys.exit("--at-least and --leave-out belong to --order")
    work = Path(a.root) / "suite" / a.model_name
    marks = work / "marks"
    marks.mkdir(parents=True, exist_ok=True)
    derived = timing_config(cfg, experiments, a.model_name, a.model_path, a.refiner_workers)
    config_path = work / (Path(a.config).stem + ".timing.yaml")
    header = (f"# Ladder of {a.model_name} on the whole suite; derived from {a.config} by "
              f"scripts/run_timing_ladder.py; do not edit by hand.\n")
    config_path.write_text(header + yaml.dump(derived, sort_keys=False, width=200))
    stamps = {(e, c): unit_stamp(derived, e, ladder=c) for c in ladder for e in experiments}
    plan = [(e, c) for c in ladder for e in experiments]
    budget_s = a.budget_hours * 3600.0 if a.budget_hours else None
    print(f"{len(plan)} units: {len(experiments)} catalogs x {len(ladder)} rungs {ladder}; root {a.root}; host {host}; "
          f"config {config_path}; budget {a.budget_hours or 'none'} h", flush=True)
    rung_seconds: dict[int, float] = {}          # rung -> wall seconds of its finished units (this run and earlier ones)
    for m in marks.glob("*.done"):
        parts = m.read_text().split()
        try:
            rung_seconds[int(m.stem.rsplit("_", 1)[1])] = rung_seconds.get(int(m.stem.rsplit("_", 1)[1]), 0.0) + float(parts[1])
        except (IndexError, ValueError):
            pass                                  # a marker without seconds (an older version wrote it): unknown cost, counted as 0
    done = skipped = failed = 0
    done_rungs: list[int] = []                   # measured completely, by this call or an earlier one, whatever code it ran
    stopped = False
    for c in ladder:
        units = [(e, cc) for e, cc in plan if cc == c]
        if all(is_done(marks / f"{e}_{c:06d}.done", stamps[e, c]) for e, _ in units):
            skipped += len(units)
            done_rungs.append(c)
            continue
        measured = all((marks / f"{e}_{c:06d}.done").exists() for e, _ in units)      # only compared again: its time is spent
        if not a.dry_run and not measured:
            ok, why = budget_decision(rung_seconds, done_rungs, c, budget_s)
            print(time.strftime("%H:%M:%S"), f"rung {c}: {why}", flush=True)
            if not ok:
                (marks / "BUDGET_STOP").write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} stop before rung {c}: {why}\n")
                stopped = True
                break
        for e, _ in units:
            tag = f"{e}_{c:06d}"
            marker = marks / f"{tag}.done"
            if is_done(marker, stamps[e, c]):
                skipped += 1
                continue
            # srbf as this interpreter's module: the runner's env need not be activated, and PATH may name another
            # srbf or none (seen in a smoke run on 2026-12-08: FileNotFoundError: 'srbf')
            cmd = [sys.executable, "-m", "srbf", "run", "-c", str(config_path), "--experiment", e, "--sweep-filter",
                   f"ladder={c}", "-v", *run_flags(a)]
            if a.dry_run:
                print("  ", " ".join(cmd[3:]))
                continue
            t0 = time.time()
            with open(marks / f"{tag}.log", "a") as log:
                rc = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            dt = time.time() - t0
            print(time.strftime("%H:%M:%S"), f"{e} ladder={c} rc={rc} {dt:.0f}s", flush=True)
            if rc == 0:
                was = marker.read_text().split() if marker.exists() else []         # checked again, not run again
                spent = dt + (float(was[1]) if len(was) > 1 else 0.0)
                marker.write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {spent:.1f} {stamps[e, c]}\n")
                (marks / f"{tag}.failed").unlink(missing_ok=True)
                rung_seconds[c] = rung_seconds.get(c, 0.0) + dt
                done += 1
            else:
                (marks / f"{tag}.failed").write_text(f"{rc}\n")
                failed += 1
                print(f"  not done, see {marks / f'{tag}.log'}", flush=True)
        if all((marks / f"{e}_{c:06d}.done").exists() for e, _ in units):
            done_rungs.append(c)
    if stopped:
        print(f"budget stop: rungs measured {done_rungs}, spent {sum(rung_seconds.values()) / 3600:.1f} h", flush=True)
    print(f"finished: {done} units run, {skipped} already done, {failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
