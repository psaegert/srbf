"""The calibrated protocol: one machine, one draw, one unit at a time.

Runs a scaling config's experiments (catalogs) over its ladder sequentially on the current machine, so the
recorded fit times are comparable across models: every rung up to ``--full-up-to`` on the whole suite, every
rung above it on a stratified subset -- shard 0 of N per catalog, N chosen by the catalog's size
(``--subset-rule "50:10,10:2"``: 50 or more problems -> every 10th, 10 to 49 -> every 2nd, fewer -> all).
The subset is deterministic, so it is the same problems for every model and rung. Resumable: a finished
unit leaves a marker under ``<root>/calibrated/<model>/``, and ``srbf run`` resumes a partial file itself. A marker names
what the unit was measured with (the code, its own settings, its catalog, its checkpoint and its worker): after a change of any
of them, ``srbf run`` compares the finished file with the run and fails the unit, without a fit, where they differ, unless
``--allow-differing KEY`` is given as the unit's log says. The script ends with exit code 1 when a unit failed.

    SRBF_ROOT=/path/to/root CUDA_VISIBLE_DEVICES=0 python scripts/run_calibrated_ladder.py \
        -c configs/evaluation/scaling/flash-ansr-v25.0-T8-3M_srbf.yaml --refiner-workers 16 [--dry-run]
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping


from srbf.config import build_catalog_source, load_run_config, select_experiment
from srbf.finished import is_done, unit_stamp


THREAD_CAPS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "BLIS_NUM_THREADS")
"""Environment variables that cap a library's thread pool; the timed runs get none of them (every method gets the
whole reference machine)."""


def parse_rule(text: str) -> list[tuple[int, int]]:
    """``"50:10,10:2"`` -> [(50, 10), (10, 2)], largest threshold first."""
    rule = []
    for part in text.split(","):
        lo, n = part.split(":")
        rule.append((int(lo), int(n)))
    return sorted(rule, reverse=True)


def subset_count(n_problems: int, rule: list[tuple[int, int]]) -> int:
    for lo, n in rule:
        if n_problems >= lo:
            return n
    return 1


def catalog_size(experiment_cfg: Mapping[str, Any]) -> int:
    source = build_catalog_source(experiment_cfg["data_source"], target_size=None, skip=0)
    hint = source.size_hint()
    if hint is None:
        raise RuntimeError("the catalog reports no size; the subset rule needs a finite catalog")
    return int(hint)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--full-up-to", type=int, default=4096, help="last rung run on the whole suite (default 4096)")
    ap.add_argument("--subset-rule", default="50:10,10:2", help="'<min problems>:<shard count>,...' for the rungs above")
    ap.add_argument("--rungs", help="comma-separated rungs to run (default: the config's ladder)")
    ap.add_argument("--experiments", help="comma-separated experiments to run (default: all)")
    ap.add_argument("--refiner-workers", type=int, help="pin refiner_workers in every adapter block (recorded in the run's config)")
    ap.add_argument("--root", default=os.environ.get("SRBF_ROOT"), help="SRBF_ROOT for the runs (default: the environment)")
    ap.add_argument("--allow-differing", action="append", default=[], metavar="KEY",
                    help="handed to every `srbf run` (repeat for more): keep finished files of a run that differs in this "
                         "entry; without it such a unit fails. The refusal in the unit's log prints what to type")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not a.root:
        sys.exit("set SRBF_ROOT or pass --root")
    os.environ["SRBF_ROOT"] = a.root
    cfg = load_run_config(a.config)
    experiments = list(cfg["experiments"])
    if a.experiments:
        wanted = a.experiments.split(",")
        experiments = [e for e in experiments if e in wanted]
    first = select_experiment(cfg, experiments[0])
    ladder_values = first["model_adapter"]["generation_overrides"]["kwargs"]["choices"]
    ladder = [int(c) for c in getattr(ladder_values, "values", ladder_values)]
    if a.rungs:
        ladder = [int(c) for c in a.rungs.split(",")]
    rule = parse_rule(a.subset_rule)
    model = first["model_adapter"].get("model_path", "model").rstrip("/").split("/")[-1]
    mark_dir = Path(a.root) / "calibrated" / model
    mark_dir.mkdir(parents=True, exist_ok=True)
    # a config copy with refiner_workers pinned, so the recorded provenance carries the setting
    config_path = a.config
    if a.refiner_workers is not None:
        text = Path(a.config).read_text()
        text = re.sub(r"^(\s*)refiner_workers: \d+", rf"\g<1>refiner_workers: {a.refiner_workers}", text, flags=re.M)
        if "refiner_workers:" not in text:
            text = re.sub(r"^(\s*)type: flash_ansr_worker\n",
                          rf"\g<1>type: flash_ansr_worker\n\g<1>refiner_workers: {a.refiner_workers}\n", text, flags=re.M)
        config_path = str(mark_dir / Path(a.config).name)
        Path(config_path).write_text(text)
    sizes = {e: catalog_size(select_experiment(cfg, e)) for e in experiments}
    plan = []
    for c in ladder:
        for e in experiments:
            n = subset_count(sizes[e], rule) if c > a.full_up_to else 1
            plan.append((e, c, n))
    print(f"{len(plan)} units: {len(experiments)} experiments x {len(ladder)} rungs; whole suite up to {a.full_up_to}, "
          f"subset rule {a.subset_rule} above; root {a.root}; model {model}", flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    # Every method gets the whole machine (owner 2026-09-30): the harness caps no thread pool. A cap inherited from
    # the caller's environment is dropped too; a method that wants per-process limits (Flash-ANSR's refinement
    # workers pin their own BLAS pools) sets them itself.
    for cap in THREAD_CAPS:
        env.pop(cap, None)
    units = load_run_config(config_path)
    done = skipped = failed = 0
    for e, c, n in plan:
        tag = f"{e}_{c:06d}" + (f".subset-1-of-{n}" if n > 1 else "")
        marker, stamp = mark_dir / f"{tag}.done", unit_stamp(units, e, ladder=c)
        if is_done(marker, stamp):
            skipped += 1
            continue
        # srbf as this interpreter's module: the env need not be activated, and PATH may name another srbf or none
        cmd = [sys.executable, "-m", "srbf", "run", "-c", config_path, "--experiment", e, "--sweep-filter", f"ladder={c}", "-v"]
        if n > 1:
            cmd += ["--shard", f"0/{n}"]
        cmd += [part for key in a.allow_differing for part in ("--allow-differing", key)]
        if a.dry_run:
            print("  ", " ".join(cmd[3:]), f"({sizes[e]} problems{', 1 in ' + str(n) if n > 1 else ''})")
            continue
        t0 = time.time()
        with open(mark_dir / f"{tag}.log", "a") as log:
            rc = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(time.strftime("%H:%M:%S"), f"{e} ladder={c}{' subset 1/' + str(n) if n > 1 else ''} rc={rc} {time.time() - t0:.0f}s", flush=True)
        if rc == 0:
            marker.write_text(f"{rc} {stamp}\n")
            (mark_dir / f"{tag}.failed").unlink(missing_ok=True)
            done += 1
        else:
            (mark_dir / f"{tag}.failed").write_text(f"{rc}\n")
            failed += 1
            print(f"  not done, see {mark_dir / f'{tag}.log'}", flush=True)
    print(f"finished: {done} units run, {skipped} already done, {failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
