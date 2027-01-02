"""One table for a whole evaluation: a row per problem and rung, every per-problem metric.

A result tree is the directory an evaluation writes for one method and one draw: ``<tree>/<catalog>/<budget>_<rung>.pkl``,
where ``<budget>`` names what the ladder counts (``choices``, ``niter``, ``evals`` and the others of
:data:`srbf.rungs.RUNG_PREFIXES`), each file possibly split into shards
``<stem>.shard-K-of-N.pkl``. :func:`judge_result_file` turns one file into rows with :func:`srbf.derive_metrics`;
:func:`build_table` judges any number of trees in parallel and writes the rows as CSV (``srbf table``). The results
site is built from this table.

Every row names its catalog (the directory the result file is in), the catalog's benchmark, the unit results are
averaged over (docs/averaging.md), the problem's subset within it and its problem type: the ``benchmarks``,
``subsets`` and ``types`` mappings :func:`build_table` is given, which ``srbf table`` reads from the catalogs
(:func:`srbf.suites.catalog_benchmarks`, the ``benchmark`` field of a catalog's metadata;
:func:`srbf.suites.catalog_subsets`, the ``subset`` field of each of its problems;
:func:`srbf.suites.catalog_problem_types`, the ``problem_type`` field). A row finds its problem among its catalog's by
the problem's eq_id (the ``eq_id`` column, :func:`srbf.suites.catalog_problem_ids`), never by its position: a run's
rows are those of the problems it read, and a render that samples its catalog holds them at other rows than the
catalog's. A catalog the mappings do not name is a benchmark of its own and one subset, named after itself, its type
empty. All three are properties of the catalog, not
of the result file, so the judge's rows and the per-file cache do not hold them (:data:`JUDGED_COLUMNS`): they are added
when the table is written, and a catalog whose benchmark, subsets or types change needs no file judged again.

Row semantics:

* rate columns (``success``, the numeric and symbolic recoveries, ``skeleton_match_raw``) are defined for every
  problem: a failed prediction is a miss (0), not a missing value. The exceptions are rates that are not defined: a
  problem without validation points (a data catalog whose authors give no test split, ``n_validation`` 0) has no
  validation-split rates (``numeric_recovery_val``, ``numeric_recovery_relative_val``, ``symbolic_recovery_mask_none``),
  a split whose target is the same value on every point has no numeric rates for that split (its FVU is 0/0 or x/0
  whatever the prediction), and a problem without a ground truth (``gt_kind`` none: measured data without a formula)
  has no rate that compares with it (:data:`_GROUND_TRUTH_RATES`, :data:`_REFERENCE_RATES`, ``skeleton_match_raw``):
  they are empty, as the
  analysis columns that read the same points or the same ground truth are. Empty means undefined, never a miss;
* analysis columns (FVU, R², distances, lengths, MDL, ...) describe the predictions that were made and are empty for a
  failed one, except the metrics whose range has a worst value (:data:`srbf.result_processing.WORST_VALUE`), which a
  failed prediction takes where the metric is defined;
* ground-truth columns (``skeleton_length``, ``ground_truth_mdl``, ...) are defined for every problem with a ground
  truth, and empty for one without (``gt_kind`` says which: ``exact``, ``reference`` or ``none``).

Description lengths are in bits, of the expressions as written (:func:`srbf.pricing.price_bits`). A per-file cache
(``cache_dir``) keeps the rows of every file judged before; its key names the file (path, size, modification time) and
the judge (:func:`judge_fingerprint`: the source of the srbf modules the judge runs, the versions of the libraries they
import, the engine) and the environment it judged in (:mod:`srbf.judge_environment`), so a file is judged again exactly
when it, the judge or the computer changed.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import math
import os
import pickle
import shutil
import sys
import tempfile
import time
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
import multiprocessing
from multiprocessing import TimeoutError as PoolTimeout
from pathlib import Path
from typing import Any, Mapping, NamedTuple

from srbf.judge_environment import environment_id, judge_environment
from srbf.rungs import RESULT_FILE, RUNG_PREFIXES  # a result file's name: the rung and, for a shard, its index and count


ID_COLUMNS = ["model", "draw", "catalog", "benchmark", "subset", "problem_type", "rung", "shard", "row", "eq_id", "sha"]
RATE_COLUMNS = ["success", "numeric_recovery_val", "numeric_recovery_fit", "numeric_recovery_relative_val",
                "numeric_recovery_relative_fit", "symbolic_recovery", "symbolic_recovery_mask_fittable",
                "symbolic_recovery_mask_none", "skeleton_match_raw"]
ANALYSIS_COLUMNS = ["log10_fvu_val", "log10_fvu_fit", "r2_val", "r2_fit", "mdl_ratio", "predicted_mdl", "f1_score",
                    "precision_score", "recall_score", "edit_distance", "edit_distance_norm", "zss_edit_distance",
                    "expr_length_ratio", "expr_length_ratio_abserr", "predicted_skeleton_prefix_length",
                    "predicted_n_constants", "n_constants_ratio", "n_constants_delta", "predicted_total_nestedness",
                    "total_nestedness_delta", "f1_score_unique_variables", "precision_unique_variables",
                    "recall_unique_variables", "predicted_log_prob", "predicted_score", "predicted_pareto_rank",
                    "fit_time", "generation_time", "n_inputs_used"]
GROUND_TRUTH_COLUMNS = ["gt_kind", "skeleton_length", "ground_truth_mdl", "n_constants", "total_nestedness", "n_variables",
                        "n_inputs", "n_support", "n_validation", "constant_target_fit", "constant_target_val",
                        "front_area_split"]
#: The expressions themselves, as the judge read them: prefix tokens joined by spaces, numbers at full precision. The
#: prediction is in the ground truth's variable names and the engine's spelling; empty when the method gave none.
EXPRESSION_COLUMNS = ["predicted_expression", "ground_truth_expression"]
#: The table's columns, in order.
COLUMNS = ID_COLUMNS + RATE_COLUMNS + ANALYSIS_COLUMNS + GROUND_TRUTH_COLUMNS + EXPRESSION_COLUMNS
#: The columns :func:`build_table` adds from the catalogs when it writes the table.
CATALOG_COLUMNS = ["benchmark", "subset", "problem_type"]
#: The columns of the judge's rows (:func:`judge_result_file`, the per-file cache), in order: every column but the
#: benchmark, the subset and the problem type, which :func:`build_table` adds from the catalog when it writes the table.
JUDGED_COLUMNS = [c for c in COLUMNS if c not in CATALOG_COLUMNS]
#: Bumped whenever a row's content changes without a change to srbf's source (it is part of the cache key).
TABLE_VERSION = 4   # 2: n_validation, constant targets, and empty rates where they are not defined; 3: gt_kind; 4: eq_id
# A fresh pool counts as stalled when nothing is in flight and nothing finishes for stall_timeout; before its first file
# has started it gets at least this long, since its workers may still be starting (over 3 s at load 16, 2026-11-17). A
# worker that has taken a file and is still loading its engine counts as in flight for this long too (stall_timeout at
# least): a second worker's load outlasted a 3 s stall_timeout at load 12 (2026-12-18).
POOL_START_GRACE = 60.0
# A worker judges a result file this many problems at a time, and stall_timeout counts from the start of each part.
PART_ROWS = 64

#: The rates read on the validation points: empty for a problem without them.
_VALIDATION_RATES = {"numeric_recovery_val", "numeric_recovery_relative_val", "symbolic_recovery_mask_none"}
_FIT_RATES = {"numeric_recovery_fit", "numeric_recovery_relative_fit"}
#: The rates that compare with the ground truth's skeleton: empty for a problem without one.
_GROUND_TRUTH_RATES = {"symbolic_recovery", "symbolic_recovery_mask_fittable", "symbolic_recovery_mask_none"}
#: The rates relative to the stated law's own misfit: empty for a problem whose catalog states none (gt_kind "none").
_REFERENCE_RATES = {"numeric_recovery_relative_val", "numeric_recovery_relative_fit"}
#: A problem's ground truth kind where its result file records none: srbf's own default (srbf.data_sources).
_DEFAULT_GT_KIND = "exact"
_RECOVERIES = ["numeric_recovery_val", "numeric_recovery_fit", "numeric_recovery_relative_val", "numeric_recovery_relative_fit",
               "symbolic_recovery", "symbolic_recovery_mask_fittable", "symbolic_recovery_mask_none"]
_DERIVED_WHEN_ANSWERED = ["log10_fvu_val", "log10_fvu_fit", "r2_val", "r2_fit", "mdl_ratio", "predicted_mdl", "f1_score",
                          "edit_distance", "zss_edit_distance", "predicted_skeleton_prefix_length", "predicted_n_constants",
                          "n_constants_delta", "predicted_total_nestedness", "f1_score_unique_variables",
                          "precision_unique_variables", "recall_unique_variables"]
_RAW_WHEN_ANSWERED = ["predicted_log_prob", "predicted_score", "predicted_pareto_rank"]


@dataclass(frozen=True)
class ResultTree:
    """The result files of one method and one draw: ``<path>/<catalog>/<budget>_<rung>.pkl``
    (:data:`srbf.rungs.RUNG_PREFIXES`).

    ``first_index`` is for result files that spell the variables by column index, ``x_<i>`` counted from
    ``first_index`` (E2E counts from 0, NeSymReS from 1). srbf renames them at the source, so only files written by
    older versions need it; ``None`` leaves such tokens alone.
    """

    method: str
    draw: int
    path: str
    first_index: int | None = None

    @classmethod
    def parse(cls, spec: str, first_index: int | None = None) -> "ResultTree":
        """``METHOD:DRAW:PATH``, as ``srbf table --tree`` takes it."""
        try:
            method, draw, path = spec.split(":", 2)
            return cls(method, int(draw), path, first_index)
        except ValueError:
            raise ValueError(f"a result tree is METHOD:DRAW:PATH, got {spec!r}") from None


def result_files(tree: ResultTree, *, max_rung: int | None = None) -> list[str]:
    """The result files of a tree (every catalog, every rung, whole files and shards)."""
    files = [f for prefix in RUNG_PREFIXES for f in glob.glob(os.path.join(tree.path, "*", f"{prefix}_*.pkl"))]
    files = [f for f in files if RESULT_FILE.search(os.path.basename(f))]
    if max_rung:
        files = [f for f in files if int(RESULT_FILE.search(os.path.basename(f)).group(1)) <= max_rung]  # type: ignore[union-attr]
    return sorted(files)


def mdl_bits(engine: Any) -> Callable[[list[str]], float]:
    """The description length the table reports, in bits: the price of an expression as written
    (:func:`srbf.pricing.price_bits`; NaN on failure)."""
    from srbf.pricing import pricer

    return pricer(engine)


def _input_columns(variables: Any, x: Any) -> int | str:
    """How many input columns a problem hands the method: its variables' names, else its support inputs' columns; ''
    where the result file records neither."""
    if variables is not None:
        return len(variables)
    if x is not None:
        import numpy as np

        a = np.asarray(x)
        return int(a.shape[1]) if a.ndim == 2 else 1
    return ""


def _number(x: Any) -> float | str:
    """A float, or '' for an undefined value; non-finite floats are kept (the table's readers decide)."""
    if x is None:
        return ""
    try:
        return float(x)
    except (TypeError, ValueError):
        return ""


def _mean_time(t: Any) -> float | str:
    if t is None:
        return ""
    try:
        import numpy as np
        v = float(np.atleast_1d(t).mean())
    except Exception:  # noqa: BLE001 - a malformed timing entry is no time
        return ""
    return v if math.isfinite(v) else ""


def _model_sha(snapshot: dict[str, Any]) -> str:
    """The first 8 hex digits of the model weights' sha256, when the run recorded one."""
    try:
        for name, entry in (snapshot.get("__meta__", {}).get("inputs") or {}).items():
            if name.endswith("model.safetensors"):
                return str(entry.get("sha256", ""))[:8]
    except Exception:  # noqa: BLE001 - provenance is optional
        pass
    return ""


def _rename_predictions(snapshot: dict[str, Any], first_index: int | None) -> None:
    """Bring the stored predictions into the ground truth's variable spelling, in place."""
    from srbf.variable_renaming import rename_prediction

    columns = snapshot.get("variables")
    if columns is None:
        columns = snapshot.get("variable_names") or []
    for key in ("predicted_expression_prefix", "predicted_skeleton_prefix"):
        seq = snapshot.get(key)
        if seq is None:
            continue
        out = list(seq)
        for i, prefix in enumerate(out):
            if prefix is not None:
                handed = [str(c) for c in (list(columns[i]) if i < len(columns) else [])]
                out[i] = rename_prediction(prefix, handed, first_index=first_index)
        snapshot[key] = out


def _spell_predictions(snapshot: dict[str, Any], operator_arity: Mapping[str, int]) -> None:
    """Bring the stored predictions into the engine's spelling (:mod:`srbf.spelling`), in place. A file written before
    the in-process adapters did so carries SymPy's ``sqrt`` and ``Abs``, which an engine without them in its config
    can neither price nor judge. Only such predictions are rewritten, into the forms the adapters now store;
    ``operator_arity`` is the engine's :func:`srbf.spelling.written_arity`, so a ``sqrt`` the engine defines stays as
    written."""
    from symbolic_data.token_ops import normalize_expression, normalize_skeleton

    from srbf.spelling import SYMPY_ONLY, engine_spelling

    for key, normalize in (("predicted_expression_prefix", normalize_expression), ("predicted_skeleton_prefix", normalize_skeleton)):
        seq = snapshot.get(key)
        if seq is None:
            continue
        snapshot[key] = [normalize(engine_spelling(prefix, operator_arity))
                         if prefix is not None and SYMPY_ONLY.intersection(map(str, prefix)) else prefix for prefix in seq]


def judge_snapshot(snap: dict[str, Any], *, engine: Any, first_index: int | None = None) -> dict[str, Any]:
    """The judge on one raw snapshot: its predictions brought into the ground truth's variable names and the engine's
    spelling (in place), then :func:`srbf.derive_metrics` with the engine and its description length. Returns the
    derived snapshot; :func:`judge_result_file` and the acceptance of frozen draws read it."""
    from srbf.result_processing import derive_metrics
    from srbf.spelling import written_arity

    _rename_predictions(snap, first_index)
    _spell_predictions(snap, written_arity(engine))
    return derive_metrics(snap, engine=engine, mdl_fn=mdl_bits(engine))


def judge_result_file(path: str, *, method: str, draw: int = 1, engine: Any, first_index: int | None = None) -> list[list[Any]]:
    """The judged rows (in :data:`JUDGED_COLUMNS` order: the table's columns but the benchmark and the subset, which
    :func:`build_table` adds) of one result file; an empty list for a file without problems.

    ``engine`` is a loaded ``SimpliPyEngine``. Raises when the file cannot be read or judged.
    """
    with open(path, "rb") as fh:
        snap = pickle.load(fh)
    return _judge_rows(snap, path, method=method, draw=draw, engine=engine, first_index=first_index)


def _judge_rows(snap: dict[str, Any], path: str, *, method: str, draw: int, engine: Any, first_index: int | None) -> list[list[Any]]:
    """The judged rows of the problems in ``snap``: the content of the result file ``path``, or a part of it."""
    from srbf.metrics.numeric import front_area_split
    from srbf.metrics.symbolic import total_nestedness
    from srbf.result_processing import WORST_VALUE

    n = len(snap.get("eval_row_index", []))
    if n == 0:
        return []
    m = RESULT_FILE.search(os.path.basename(path))
    if m is None:
        raise ValueError(f"{path}: not a result file name")
    rung = int(m.group(1))
    shard = f"{m.group(2)}/{m.group(3)}" if m.group(2) else ""
    catalog = os.path.basename(os.path.dirname(path))
    sha = _model_sha(snap)
    s = judge_snapshot(snap, engine=engine, first_index=first_index)
    arity = engine.operator_arity

    def got(k: str, i: int) -> Any:
        return s[k][i] if k in s and i < len(s[k]) else None

    def raw(k: str, i: int) -> Any:
        return snap[k][i] if k in snap and i < len(snap[k]) else None

    rows: list[list[Any]] = []
    for i in range(n):
        ok = bool(raw("prediction_success", i))
        eq_id = raw("benchmark_eq_id", i)
        r: dict[str, Any] = {"model": method, "draw": draw, "catalog": catalog, "rung": rung, "shard": shard,
                             "row": int(snap["eval_row_index"][i]), "eq_id": "" if eq_id is None else str(eq_id), "sha": sha}
        sk = raw("skeleton", i)
        sk = list(sk) if sk is not None else None
        sks = got("skeleton_simplified", i)
        sks = list(sks) if sks is not None else sk
        ps = raw("predicted_skeleton_prefix", i)
        ps = list(ps) if (ok and ps is not None) else None
        # rates: a miss unless the prediction succeeded and the judge said yes
        r["success"] = int(ok)
        n_val = got("n_validation", i)
        undefined_val = (n_val is not None and int(n_val) == 0) or bool(got("fit_quality_undefined_val", i))
        undefined_fit = bool(got("fit_quality_undefined_fit", i))
        # a ground truth to compare with (srbf.result_processing: a skeleton, and gt_kind not "none")
        has_gt = got("has_ground_truth", i)
        has_gt = bool(has_gt) if has_gt is not None else (sk is not None and raw("gt_kind", i) != "none")
        has_reference = raw("gt_kind", i) != "none"
        for k in _RECOVERIES:
            v = got(k, i)
            if ((undefined_val and k in _VALIDATION_RATES) or (undefined_fit and k in _FIT_RATES)
                    or (not has_gt and k in _GROUND_TRUTH_RATES) or (not has_reference and k in _REFERENCE_RATES)):
                r[k] = ""            # no points, a target without variance, or no ground truth: not a miss, not defined
                continue
            r[k] = int(bool(v)) if (ok and v is not None) else 0
        r["skeleton_match_raw"] = int(ok and ps is not None and sk is not None and ps == sk) if has_gt else ""
        # ground truth
        r["gt_kind"] = (raw("gt_kind", i) or _DEFAULT_GT_KIND) if has_gt else "none"
        r["skeleton_length"] = _number(got("skeleton_length", i)) if got("skeleton_length", i) is not None else (len(sks) if sks else "")
        r["ground_truth_mdl"] = _number(got("ground_truth_mdl", i))
        r["n_constants"] = _number(got("n_constants", i))
        r["total_nestedness"] = _number(got("total_nestedness", i))
        r["n_variables"] = _number(got("n_variables", i))
        r["n_support"] = _number(raw("n_support", i))
        r["n_validation"] = _number(n_val)
        r["constant_target_fit"] = int(undefined_fit)
        r["constant_target_val"] = int(bool(got("fit_quality_undefined_val", i)) and not (n_val is not None and int(n_val) == 0))
        # the points the problem's front area is measured on: val, fit (no validation points), or empty (undefined)
        r["front_area_split"] = (front_area_split(raw("y_val", i), raw("y", i)) or "") if "y_val" in snap else ""
        pe, ge = raw("predicted_expression_prefix", i), raw("ground_truth_prefix", i)
        r["predicted_expression"] = " ".join(map(str, pe)) if (ok and pe is not None) else ""
        r["ground_truth_expression"] = " ".join(map(str, ge)) if ge is not None else ""
        r["fit_time"] = _mean_time(raw("fit_time", i))
        r["generation_time"] = _mean_time(raw("generation_time", i))
        # how many of the problem's input columns the method read, where it says (flash-ansr reads at most as many as
        # its encoder was trained on); written for every row, answered or not
        r["n_inputs_used"] = _number(raw("n_inputs_used", i))
        r["n_inputs"] = _input_columns(raw("variables", i), raw("x", i))
        for k in ANALYSIS_COLUMNS:
            r.setdefault(k, "")
        if ok:
            for k in _DERIVED_WHEN_ANSWERED:
                r[k] = _number(got(k, i))
            r["expr_length_ratio"] = _number(got("skeleton_length_ratio", i))
            for k in _RAW_WHEN_ANSWERED:
                r[k] = _number(raw(k, i))
            for k in ["precision_score", "recall_score", "edit_distance_norm"]:
                r[k] = _number(got(k, i))
            if ps is not None and sks:
                ratio = r["expr_length_ratio"]
                r["expr_length_ratio_abserr"] = abs(math.log2(ratio)) if isinstance(ratio, float) and ratio > 0 and math.isfinite(ratio) else ""
                nc_gt, nc_pred = sks.count("<constant>"), ps.count("<constant>")
                r["n_constants_ratio"] = nc_pred / nc_gt if nc_gt else ""
                pn, gn = got("predicted_total_nestedness", i), got("total_nestedness", i)
                if pn is None or gn is None:
                    try:
                        pn, gn = total_nestedness(ps, arity), total_nestedness(sks, arity)
                    except Exception:  # noqa: BLE001 - an expression without a tree has no nestedness
                        pn = gn = None
                r["total_nestedness_delta"] = _number(float(pn) - float(gn)) if pn is not None and gn is not None else ""
        else:
            # a failed problem sits at the bad end of every metric whose range has one
            for k in WORST_VALUE:
                r[k] = _number(got(k, i))
        rows.append([r.get(c, "") for c in JUDGED_COLUMNS])
    return rows


_CATALOG_AT = JUDGED_COLUMNS.index("catalog")
_EQ_ID_AT = JUDGED_COLUMNS.index("eq_id")
_BENCHMARK_AT = COLUMNS.index("benchmark")
assert COLUMNS[_BENCHMARK_AT:_BENCHMARK_AT + 3] == CATALOG_COLUMNS


def with_benchmark(row: Sequence[Any], benchmarks: Mapping[str, str],
                   subsets: Mapping[str, Sequence[str] | None] | None = None,
                   types: Mapping[str, Sequence[str | None] | str | None] | None = None,
                   problem_rows: Mapping[str, Mapping[str, int]] | None = None) -> list[Any]:
    """A judged row (:data:`JUDGED_COLUMNS`) as a table row (:data:`COLUMNS`): its catalog's benchmark, its problem's
    subset and its problem type put in, from ``benchmarks`` ({catalog: benchmark}), ``subsets`` ({catalog: the subset
    of each problem, in the catalog's row order}) and ``types`` ({catalog: the type of each problem, in that order, or
    one type for every row}), or the catalog itself where they do not name it (the type empty). The row's problem is
    the catalog row ``problem_rows`` ({catalog: {eq_id: catalog row}}) gives its eq_id; a problem it does not list is
    in none of the catalog's subsets and has no type (:func:`unmatched`): its subset and type stay empty, never the
    catalog's name, and the site export refuses it. A catalog ``subsets`` and ``types`` do not label problem by problem
    is one subset named after itself, its type the one ``types`` gives or empty. A catalog ``subsets`` maps to None, or
    a benchmark mapped to "", was not read: its cells stay empty, which the site export refuses unless told to fall
    back; so is a type that is None or missing."""
    catalog = row[_CATALOG_AT]
    labels = (subsets or {}).get(catalog, ())
    kinds = (types or {}).get(catalog)
    if unmatched(row, subsets, types, problem_rows):
        return [*row[:_BENCHMARK_AT], benchmarks.get(catalog, catalog), "", "", *row[_BENCHMARK_AT:]]
    index = _problem_index(row, problem_rows)
    if labels is None:
        subset = ""
    else:
        subset = labels[index] if 0 <= index < len(labels) else catalog
    kind = kinds if isinstance(kinds, str) else ((kinds[index] if 0 <= index < len(kinds) else None) if kinds else None)
    return [*row[:_BENCHMARK_AT], benchmarks.get(catalog, catalog), subset, kind or "", *row[_BENCHMARK_AT:]]


def _problem_index(row: Sequence[Any], problem_rows: Mapping[str, Mapping[str, int]] | None) -> int:
    """The catalog row of a judged row's problem, found by its eq_id in ``problem_rows``; -1 where it is not there."""
    return (problem_rows or {}).get(row[_CATALOG_AT], {}).get(str(row[_EQ_ID_AT]), -1)


def unmatched(row: Sequence[Any], subsets: Mapping[str, Sequence[str] | None] | None,
              types: Mapping[str, Sequence[str | None] | str | None] | None,
              problem_rows: Mapping[str, Mapping[str, int]] | None) -> bool:
    """Whether a judged row's catalog labels its problems one by one (a non-empty list in ``subsets`` or ``types``, as
    :func:`_problem_rows` reads them) and the row's eq_id is empty or not among them: the row cannot be given its
    problem's subset and type (:func:`with_benchmark`). A generative catalog lists no problems (an empty list): its rows
    are in the subset named after it."""
    catalog = row[_CATALOG_AT]
    per_problem = any(v and not isinstance(v, str)
                      for v in ((subsets or {}).get(catalog), (types or {}).get(catalog)))
    return per_problem and _problem_index(row, problem_rows) < 0


# ---- the judge's fingerprint and the per-file cache ---------------------------------------------------------------
JUDGE_ENTRY = "srbf.table"
# Read by the judge through other libraries (simplipy's simplification), so no import of the judge's modules names it.
JUDGE_LIBRARIES = ("sympy",)


def _imported_modules(name: str, path: Path, modules: Mapping[str, Path]) -> tuple[set[str], set[str]]:
    """(srbf modules, top-level third-party packages) one srbf module imports, at module level or inside functions.

    An import names the module that defines what it takes: ``from srbf.x import y`` is ``srbf.x`` (or ``srbf.x.y`` when
    that is a module), never the packages above it, whose ``__init__`` only re-exports. A bare ``import srbf`` (to
    locate the sources) is not a dependency."""
    import ast

    package = name if path.name == "__init__.py" else name.rsplit(".", 1)[0]
    ours: set[str] = set()
    theirs: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("srbf."):
                    ours.add(alias.name)
                elif alias.name != "srbf":
                    theirs.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                module = ".".join(parts[:len(parts) - (node.level - 1)] + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            if module == "srbf" or module.startswith("srbf."):
                ours |= {f"{module}.{a.name}" if f"{module}.{a.name}" in modules else module for a in node.names}
            elif module:
                theirs.add(module.split(".")[0])
    stdlib = set(getattr(sys, "stdlib_module_names", ())) | {"__future__"}
    return {m for m in ours if m in modules}, theirs - stdlib


def judge_dependencies(root: Path, entry: str = JUDGE_ENTRY) -> tuple[list[Path], list[str]]:
    """The judge's sources and libraries: every srbf module ``entry`` reaches through its imports (read from the
    source, so a new dependency joins by itself), and the third-party packages those modules import. The out-of-process
    workers (``srbf/worker/``) and the list of rung file names (``srbf/rungs.py``, which decides which files are read,
    not how a row is judged) are left out."""
    modules: dict[str, Path] = {}
    for p in root.rglob("*.py"):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(root.parent).with_suffix("")
        modules[".".join(rel.parts[:-1] if rel.name == "__init__" else rel.parts)] = p
    seen: set[str] = set()
    libraries: set[str] = set()
    todo = [entry]
    while todo:
        name = todo.pop()
        if name in seen or name not in modules:
            continue
        seen.add(name)
        ours, theirs = _imported_modules(name, modules[name], modules)
        libraries |= theirs
        todo += sorted(ours - seen)
    skipped = {f"{root.name}.rungs"}
    sources = [modules[m] for m in sorted(seen) if m not in skipped and not m.startswith(f"{root.name}.worker")]
    return sources, sorted(libraries | set(JUDGE_LIBRARIES))


def judge_fingerprint(engine_name: str) -> str:
    """Names the table judge: the source of the srbf modules it runs and the versions of the libraries they import
    (:func:`judge_dependencies`), the engine and the table version. A change anywhere else in srbf (the site export,
    the reports, a baseline worker) does not re-judge every result file.

    It is one of two judges, and the two fingerprints differ by design. The table judge compares each prediction with
    its ground truth (srbf.table, srbf.result_processing); the candidate judge evaluates and prices every candidate a
    method returned while it runs (srbf.candidates), with less code and without the ground truth, and its fingerprint
    (:func:`srbf.candidates.candidate_judge_fingerprint`) is what the candidate stores record. Each one changes when its
    own code does."""
    import srbf
    from importlib.metadata import PackageNotFoundError, packages_distributions, version as dist_version

    root = Path(srbf.__file__).resolve().parent
    sources, libraries = judge_dependencies(root)
    h = hashlib.sha256()
    for p in sources:
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    distributions = packages_distributions()
    for name in libraries:
        try:
            v = dist_version((distributions.get(name) or [name])[0])
        except PackageNotFoundError:   # a missing library is part of the judge too
            v = "?"
        h.update(f"{name}={v}".encode())
    h.update(f"engine={engine_name}|table={TABLE_VERSION}".encode())
    return h.hexdigest()[:16]


def file_state(file: str | int) -> tuple[int, int]:
    """The size and the modification time of a file (a path or an open file's number): what ``srbf table`` tells by whether
    a file is still the one it checked."""
    stat = os.stat(file)
    return stat.st_size, stat.st_mtime_ns


def _state_or_none(path: str) -> tuple[int, int] | None:
    try:
        return file_state(path)
    except OSError:            # gone, or a link to nothing
        return None


def _cache_key(tree: ResultTree, path: str, fingerprint: str, engine_name: str, state: tuple[int, int] | None = None) -> str:
    """Names the rows of a file, in ``state`` (the one it has now), as this judge judges them here: rows from another
    environment (:mod:`srbf.judge_environment`) have another key, so a cache that computers share never mixes them."""
    size, modified = state or file_state(path)
    ident = (f"{tree.method}|{tree.draw}|{tree.first_index}|{os.path.abspath(path)}|{size}|{modified}|{fingerprint}"
             f"|{environment_id(judge_environment(engine_name))}")
    return hashlib.sha1(ident.encode()).hexdigest()


def _cache_path(cache_dir: str, key: str) -> str:
    return os.path.join(cache_dir, key[:2], key + ".pkl")


def _cache_load(cache_dir: str, key: str) -> list[list[Any]] | None:
    p = _cache_path(cache_dir, key)
    if not os.path.exists(p):
        return None
    try:
        with open(p, "rb") as fh:
            rows = pickle.load(fh)
        # rows of another width were judged for other columns (an entry carried across a column change): a miss
        return rows if isinstance(rows, list) and all(len(r) == len(JUDGED_COLUMNS) for r in rows) else None
    except Exception:  # noqa: BLE001 - a damaged entry is a miss
        return None


def _store(path: str, content: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(content, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def _cache_store(cache_dir: str, key: str, rows: list[list[Any]]) -> None:
    _store(_cache_path(cache_dir, key), rows)


def _stored_parts(folder: str | None) -> dict[int, list[Any]]:
    """The rows of a result file that are judged already, by their position in the file. ``folder`` is named by the
    file's key (:func:`_cache_key`), so it holds rows of this judge and of the file as it is now."""
    rows: dict[int, list[Any]] = {}
    for path in sorted(glob.glob(os.path.join(glob.escape(folder), "*.pkl"))) if folder else []:
        try:
            with open(path, "rb") as fh:
                rows.update({int(at): row for at, row in pickle.load(fh).items() if len(row) == len(JUDGED_COLUMNS)})
        except Exception:  # noqa: BLE001 - a damaged part is judged again
            continue
    return rows


# ---- parallel judging -------------------------------------------------------------------------------------------
_ENGINE: Any = None
_ENGINE_NAME: str | None = None


def _worker_engine(name: str) -> Any:
    global _ENGINE, _ENGINE_NAME
    if _ENGINE is None or _ENGINE_NAME != name:
        from simplipy import SimpliPyEngine
        _ENGINE, _ENGINE_NAME = SimpliPyEngine.load(name, install=True), name
    return _ENGINE


class JudgeJob(NamedTuple):
    """One result file to judge, for a worker."""

    number: int
    tree: ResultTree
    path: str
    engine: str
    progress: str | None                    # where the worker writes what it is doing (`_mark`)
    parts: str | None = None                # the folder of the finished parts of all files
    fingerprint: str = ""                   # the judge's, for the name of this file's folder in it
    slow: frozenset[int] = frozenset()      # rows (`eval_row_index`) that did not finish once: each is judged alone
    left_out: frozenset[int] = frozenset()  # rows that did not finish alone either: not judged
    state: tuple[int, int] | None = None    # the file's when it was checked (`file_state`): it is judged in no other


class Judged(NamedTuple):
    """What a worker answers for a :class:`JudgeJob`: the rows, or the ``error`` that kept the whole file from being
    judged. ``raised`` names the problems that raised an error: {row: (eq_id, error)}."""

    number: int
    rows: list[list[Any]]
    error: str | None = None
    raised: dict[int, tuple[str, str]] = {}


def _mark(progress_path: str | None, tag: str, index: int, text: str) -> None:
    """One line of the progress file: what this process does, when, and its number."""
    if not progress_path:
        return
    try:
        with open(progress_path, "a") as fh:
            fh.write(f"{tag} {index} {time.time():.3f} {os.getpid()} {text}\n")
    except OSError:
        pass


_AGAIN = "so it is not counted. If it is still being copied or a run still writes it, run this command again when that has ended"
_CHANGED = f"the file has changed since it was checked, {_AGAIN}"
_GONE = f"the file is not there any more, {_AGAIN}"
_UNCHECKED = f"the file was not there or could not be read when the files were checked, {_AGAIN}"


def _why_left_out(state: tuple[int, int] | None, then: tuple[int, int] | None, checked: bool) -> str | None:
    """Why a file in ``state`` (None: it is not there) does not count, None where it does. ``then`` is its state when the files
    were checked (None: it could not be read), if they were."""
    if checked and then is None:
        return _UNCHECKED
    return _GONE if state is None else _CHANGED if checked and state != then else None


def _judge_in_parts(job: JudgeJob, engine: Any) -> tuple[list[list[Any]], dict[int, tuple[str, str]]]:
    """The rows of ``job``'s file, judged ``PART_ROWS`` problems at a time, and the problems that raised an error (as in
    :class:`Judged`). Every part is marked (``P``) as it starts and stored as it ends. A part of which some rows are
    stored, slow or left out is judged problem by problem, and so is one that raises an error."""
    folder = os.path.join(job.parts, _cache_key(job.tree, job.path, job.fingerprint, job.engine, job.state)) if job.parts else None
    try:
        with open(job.path, "rb") as fh:
            snap = pickle.load(fh)
            state = file_state(fh.fileno())
    except Exception as e:
        raise ValueError(f"the file cannot be read ({type(e).__name__}: {e}). If a run is still writing it, run this command "
                         "again when the run has ended") from e
    if job.state is not None and state != job.state:
        raise ValueError(_CHANGED)
    ids = [int(row) for row in snap.get("eval_row_index", [])]
    names = snap.get("benchmark_eq_id") or []
    done = _stored_parts(folder)
    raised: dict[int, tuple[str, str]] = {}
    for first in range(0, len(ids), PART_ROWS):
        block = range(first, min(first + PART_ROWS, len(ids)))
        missing = [at for at in block if at not in done and ids[at] not in job.left_out]
        together = len(missing) == len(block) and job.slow.isdisjoint(ids[at] for at in block)
        waiting = [block] if together else [range(at, at + 1) for at in missing]
        while waiting:
            part = waiting.pop(0)
            name = f"{names[part.start]}" if len(part) == 1 and part.start < len(names) else ""
            _mark(job.progress, "P", job.number, ",".join(str(ids[at]) for at in part) + f" {name}")
            columns = {key: value if key == "__meta__" or not hasattr(value, "__len__") else value[part.start:part.stop]
                       for key, value in snap.items()}
            try:
                rows = dict(zip(part, _judge_rows(columns, job.path, method=job.tree.method, draw=job.tree.draw, engine=engine,
                                                  first_index=job.tree.first_index)))
            except Exception as e:  # noqa: BLE001 - only the problem that raises it is left out, and it is reported
                if len(part) > 1:
                    waiting = [range(at, at + 1) for at in part]
                else:
                    raised[ids[part.start]] = (name, f"{type(e).__name__}: {e}")
                continue
            done.update(rows)
            if folder and len(part) < len(ids):
                try:
                    _store(os.path.join(folder, f"{part.start}-{part.stop}.pkl"), rows)
                except OSError:                               # it is judged again if the file has to be taken up again
                    pass
    return [done[at] for at in sorted(done)], raised


def _judge_job(job: JudgeJob) -> Judged:
    """Judge one result file in a worker. The file is marked taken (``T``) as its worker takes it, started (``S``) once the
    worker's engine is loaded and done (``D``) at the end, so a file that does not finish can be found and stopped. The
    worker's engine is loaded first (once per worker): its load keeps the file in flight but is not the file's time."""
    warnings.simplefilter("ignore")
    _mark(job.progress, "T", job.number, job.path)
    try:
        try:
            engine = _worker_engine(job.engine)
        except Exception as e:  # noqa: BLE001 - reported for the file, as a failed judgement would be
            return Judged(job.number, [], f"{job.path}: {type(e).__name__}: {e}")
        _mark(job.progress, "S", job.number, job.path)
        try:
            rows, raised = _judge_in_parts(job, engine)
        except Exception as e:  # noqa: BLE001 - a file that cannot be read is reported, not fatal
            return Judged(job.number, [], f"{job.path}: {type(e).__name__}: {e}")
        return Judged(job.number, rows, None, raised)
    finally:
        _mark(job.progress, "D", job.number, job.path)


class _Judging(NamedTuple):
    """What a worker is doing: since when, the worker's process number, on which rows (none while it reads the file), and a
    single row's eq_id."""

    since: float
    worker: int
    rows: tuple[int, ...] = ()
    eq_id: str = ""


def _in_flight(progress_path: str | None) -> tuple[dict[int, _Judging], dict[int, float], dict[int, float]]:
    """The jobs in flight and the jobs done: ({job index: its part} for the files being judged, {job index: time taken}
    for the files taken by a worker that is still loading its engine, {job index: time done} for the files whose worker
    is done with them; such a file's answer may not have reached the pool yet)."""
    running: dict[int, _Judging] = {}
    loading: dict[int, float] = {}
    done: dict[int, float] = {}
    if not progress_path or not os.path.exists(progress_path):
        return running, loading, done
    for line in open(progress_path):
        parts = line.rstrip("\n").split(" ", 4)
        if len(parts) < 5:
            continue
        tag, index, stamp, worker, text = parts
        if tag == "T":
            loading[int(index)] = float(stamp)
        elif tag == "S":
            loading.pop(int(index), None)
            running[int(index)] = _Judging(float(stamp), int(worker))
        elif tag == "P":
            rows, eq_id = text.split(" ", 1)
            running[int(index)] = _Judging(float(stamp), int(worker), tuple(map(int, rows.split(","))), eq_id)
        elif tag == "D":
            loading.pop(int(index), None)
            running.pop(int(index), None)
            done[int(index)] = float(stamp)
    return running, loading, done


def _alive(process: int) -> bool:
    try:
        os.kill(process, 0)
    except ProcessLookupError:
        return False
    except OSError:                            # it is there, but not ours to signal
        pass
    return True


#: Why a problem is missing from the table.
NEVER_FINISHED, RAISED, WORKER_DIED = "never finished", "raised an error", "worker died"
#: What :attr:`TableReport.missing` counts a file under that could not be read or judged at all.
WHOLE_FILE = "whole file"


@dataclass
class TableReport:
    """What :func:`build_table` did. ``table_judge`` is the table judge's fingerprint (:func:`judge_fingerprint`), which
    is not the candidate judge's that the candidate stores carry (:func:`srbf.candidates.judge_identity`), and
    ``environment`` what its numbers depend on besides that code (:mod:`srbf.judge_environment`). ``missing``
    counts what the table lacks: {method: {reason: number}}, in problems for ``NEVER_FINISHED``, ``RAISED`` and
    ``WORKER_DIED``, and in files for ``WHOLE_FILE``."""

    files: int
    judged: int
    from_cache: int
    rows: int
    errors: list[str]
    stalled: bool
    seconds: float
    table_judge: str = ""
    unmatched: dict[str, int] = field(default_factory=dict)   # catalog -> rows whose eq_id finds none of its problems
    missing: dict[str, dict[str, int]] = field(default_factory=dict)
    environment: dict[str, str] = field(default_factory=dict)


def missing_lines(missing: Mapping[str, Mapping[str, int]]) -> list[str]:
    """What a table lacks, for a reader: the sum, then a line for each method. Empty for a complete table."""
    def text(counts: Mapping[str, int]) -> str:
        reasons = {why: counts.get(why, 0) for why in (NEVER_FINISHED, RAISED, WORKER_DIED) if counts.get(why)}
        said = [f"{sum(reasons.values())} problem(s): " + ", ".join(f"{n} {why}" for why, n in reasons.items())] if reasons else []
        return "; ".join(said + ([f"all problems of {counts[WHOLE_FILE]} file(s)"] if counts.get(WHOLE_FILE) else []))
    if not missing:
        return []
    total = {why: sum(counts.get(why, 0) for counts in missing.values()) for why in (NEVER_FINISHED, RAISED, WORKER_DIED, WHOLE_FILE)}
    return [f"MISSING from the table: {text(total)}"] + [f"MISSING {method}: {text(missing[method])}" for method in sorted(missing)]


def _problem_rows(subsets: Mapping[str, Sequence[str] | None] | None,
                  types: Mapping[str, Sequence[str | None] | str | None] | None,
                  problem_ids: Mapping[str, Sequence[str] | None] | None) -> dict[str, dict[str, int]]:
    """{catalog: {eq_id: catalog row}} from ``problem_ids``, for :func:`with_benchmark`. Raises where a catalog has a
    label for each problem (a list in ``subsets`` or ``types``) and no ids, or as many ids as it has problems: its rows
    could not find their labels."""
    ids = problem_ids or {}
    bad = []
    for catalog in sorted(set(subsets or {}) | set(types or {})):
        sizes = {len(v) for v in ((subsets or {}).get(catalog), (types or {}).get(catalog)) if v and not isinstance(v, str)}
        listed = ids.get(catalog)
        if sizes and (listed is None or sizes != {len(listed)}):
            have = "no" if listed is None else len(listed)
            bad.append(f"{catalog!r} ({have} ids for {' and '.join(map(str, sorted(sizes)))} labels)")
    if bad:
        raise ValueError("a row's subset and type are its problem's, found by its eq_id; problem_ids does not give "
                         f"one for each problem of {len(bad)} catalog(s): " + "; ".join(bad))
    return {c: {str(e): k for k, e in enumerate(v)} for c, v in ids.items() if v}


def build_table(trees: Iterable[ResultTree], out: str, *, engine: str = "acj-4-llm_0.16", workers: int = 4,
                cache_dir: str | None = None, max_rung: int | None = None, stall_timeout: float = 1800.0,
                progress_path: str | None = None, log: Callable[[str], None] | None = print,
                benchmarks: Mapping[str, str] | None = None, subsets: Mapping[str, Sequence[str] | None] | None = None,
                types: Mapping[str, Sequence[str | None] | str | None] | None = None,
                problem_ids: Mapping[str, Sequence[str] | None] | None = None,
                checked: Sequence[tuple[ResultTree, str, tuple[int, int] | None]] | None = None,
                _judge: Callable[[JudgeJob], Judged] = _judge_job) -> TableReport:
    """Judge every result file of ``trees`` and write the table to ``out`` (CSV, written atomically).

    ``benchmarks`` maps a catalog to the benchmark it belongs to, the table's ``benchmark`` column, ``subsets`` a
    catalog to the subset of each of its problems (in the catalog's row order), the ``subset`` column, and ``types`` to
    the problem type of each, the ``problem_type`` column; a catalog they do not name (every catalog, without them) is
    a benchmark of its own and one subset named after itself, its type empty (:func:`with_benchmark`). ``problem_ids``
    maps a catalog to the eq_id of each of its problems, in the same order (:func:`srbf.suites.catalog_problem_ids`):
    a row's labels are its problem's, found by the eq_id its run recorded, so a catalog with a label for each problem
    needs its ids, and a ValueError says which do not have them.

    ``checked`` gives the files instead of a look into ``trees``: each with its tree and its state when it was checked
    (:func:`file_state`), None for one that could not be read. A file is counted only in that state. Every other one is
    reported in ``errors`` and left out, so that no file stands in the table that nobody checked and none is missing without
    a word. A caller that checks files lists them once (:func:`result_files`) and hands that list on.

    Files are judged by ``workers`` processes, largest first, and taken as they finish. A worker judges a file in parts of
    ``PART_ROWS`` problems and stores each finished part: with the cache, for this file and this judge only, or in a
    temporary folder. A part still running ``stall_timeout`` seconds after it started is stopped with its pool, and a
    fresh one judges its problems one by one; a problem that does not finish alone either is left out and reported
    (``STALLED``, ``stalled``), and every other problem is judged. The same holds for a part whose worker died, at once.
    A problem whose judging raises an error is left out alone too. A file with a problem left out does not enter the cache, so
    the next call judges what is missing. A file that cannot even be read within ``stall_timeout``, twice, is left out
    whole. What the table lacks is counted in the report's ``missing`` and said at the end (``MISSING``). A
    pool in which nothing is in flight and nothing finishes for ``stall_timeout`` (``POOL_START_GRACE`` at least, until
    its first file has started) is stopped too, and each of its files not judged is reported in ``errors``; a file
    whose worker is still loading its engine is in flight for ``POOL_START_GRACE`` (``stall_timeout`` at least), and a
    file finishes when its worker is done with it, before its answer reaches the pool. A
    file that cannot be read or judged is reported in ``errors`` and left out (a result file that is still being
    written is the usual cause). ``progress_path`` (a temporary file when not given) records which files are in flight.

    The rows are written in the files' order, judged now or read from ``cache_dir``, one file at a time: holding every
    file's rows until the pool is through took 5 GB for the board's 23,000 files (2026-10-08). A cache entry that cannot
    be read then is a miss like any other: the file is judged in this process and stored again. Without a cache the
    rows judged now are held until they are written.

    ``_judge`` is the job function (a test stands in a slow one).
    """
    say = log or (lambda _msg: None)
    problem_rows = _problem_rows(subsets, types, problem_ids)
    t0 = time.time()
    files = checked if checked is not None else [(tree, f, None) for tree in trees for f in result_files(tree, max_rung=max_rung)]
    found = {f: _state_or_none(f) for f in {f for _tree, f, _then in files}}
    files = sorted(files, key=lambda j: (-(found[j[1]] or (0, 0))[0], j[1], j[0].method, j[0].draw))
    jobs = [(tree, f) for tree, f, _then in files]
    states = [then for _tree, _f, then in files]
    cached: set[int] = set()
    keys: dict[int, str] = {}
    fingerprint = judge_fingerprint(engine)
    say(f"table judge {fingerprint} (srbf.table with engine {engine}; not the candidate judge of the candidate stores)")
    errors: list[str] = []
    failed: set[int] = set()
    for i, (tree, path) in enumerate(jobs):
        if (reason := _why_left_out(found[path], states[i], checked is not None)) is not None:
            errors.append(f"{path}: {reason}")
            failed.add(i)
        elif cache_dir:
            keys[i] = _cache_key(tree, path, fingerprint, engine, found[path])
            if os.path.exists(_cache_path(cache_dir, keys[i])):
                cached.add(i)
    pending = [i for i in range(len(jobs)) if i not in cached and i not in failed]
    say(f"{len(jobs)} files: {len(pending)} to judge, {len(cached)} from the cache")
    scratch = tempfile.mkdtemp(prefix=".srbf-table-", dir=os.path.dirname(os.path.abspath(out)))
    progress = progress_path or os.path.join(scratch, "progress")
    parts = os.path.join(cache_dir, "parts") if cache_dir else scratch
    open(progress, "w").close()
    held: dict[int, list[list[Any]]] = {}      # rows judged now that do not enter the cache
    slow: dict[int, set[int]] = {}             # rows of a file that did not finish once ...
    left_out: dict[int, set[int]] = {}         # ... and those that did not finish alone either, or raised an error
    missing: dict[str, dict[str, int]] = {}
    judged, stalled = 0, False

    def miss(i: int, why: str, n: int = 1) -> None:
        counts = missing.setdefault(jobs[i][0].method, {})
        counts[why] = counts.get(why, 0) + n

    def keep(i: int, rows: list[list[Any]], err: str | None, raised: Mapping[int, tuple[str, str]]) -> None:
        if raised:
            left_out.setdefault(i, set()).update(raised)
            miss(i, RAISED, len(raised))
            if len(raised) > 1 and not rows:
                eq_id, what = next(iter(raised.values()))
                errors.append(f"{jobs[i][1]}: each of its {len(raised)} problems raised an error, the first ({eq_id}) {what}")
            else:
                errors.extend(f"{jobs[i][1]}: row {row} ({eq_id}) raised {what}" for row, (eq_id, what) in raised.items())
        if err:
            errors.append(err)
            failed.add(i)
        elif cache_dir and i not in left_out:
            _cache_store(cache_dir, keys[i], rows)
            shutil.rmtree(os.path.join(parts, keys[i]), ignore_errors=True)
        else:
            held[i] = rows

    # forkserver: a fork of a process that already runs threads (the engine's, numpy's) can deadlock the child
    methods = multiprocessing.get_all_start_methods()
    context = multiprocessing.get_context("forkserver" if "forkserver" in methods else "spawn")
    poll = max(0.5, min(30.0, stall_timeout / 10))
    unread: set[int] = set()                   # files that were not read in time once
    queue = list(pending)
    try:
        while queue:
            remaining = set(queue)
            pool = context.Pool(max(1, workers), maxtasksperchild=25)
            restart, last, begun = False, time.time(), False
            try:
                results = pool.imap_unordered(
                    _judge, [JudgeJob(i, *jobs[i], engine, progress, parts, fingerprint, frozenset(slow.get(i, ())),
                                      frozenset(left_out.get(i, ())), states[i]) for i in queue], chunksize=1)
                while remaining:
                    try:
                        i, rows, err, raised = results.next(timeout=poll)  # type: ignore[attr-defined]
                    except PoolTimeout:
                        now = time.time()
                        judging, taken, done = _in_flight(progress)
                        # a file whose worker is done with it has finished, though on a busy machine its answer can
                        # take a while to reach the pool: its done mark counts as the answer would (the progress file
                        # starts empty for every pool, so each mark in it is this pool's)
                        finished = [at for i, at in done.items() if i in remaining]
                        if finished:
                            last, begun = max(last, *finished), True
                        running = {i: v for i, v in judging.items() if i in remaining}
                        load_limit = max(stall_timeout, POOL_START_GRACE)
                        loading = [i for i, at in taken.items() if i in remaining and now - at <= load_limit]
                        begun = begun or bool(running)
                        died = {i for i, v in running.items() if not _alive(v.worker)}
                        if died:                           # a worker that finished in the meantime has said so
                            judging = _in_flight(progress)[0]
                            died = {i for i in died if judging.get(i) == running[i]}
                        late = {i: v for i, v in running.items() if i in died or now - v.since > stall_timeout}
                        if late:
                            for i, (_since, _worker, rows_late, eq_id) in late.items():
                                path = jobs[i][1]
                                why = "its worker died" if i in died else f"not finished after {stall_timeout:.0f}s"
                                if not rows_late:
                                    if i in unread:
                                        gone = "its worker died while reading it" if i in died else f"was not read in {stall_timeout:.0f}s, twice"
                                        say(f"STALLED: {path}: {gone}; left out")
                                        errors.append(f"{path}: {gone}")
                                        failed.add(i)
                                        remaining.discard(i)
                                        stalled = True
                                    else:
                                        say(f"RETRY {path}: {why} while reading it; reading it once more in a fresh worker")
                                    unread.add(i)
                                elif len(rows_late) == 1 and rows_late[0] in slow.get(i, ()):
                                    problem = f"row {rows_late[0]} ({eq_id})" if eq_id else f"row {rows_late[0]}"
                                    gone = ("was left out: its worker died when it was judged alone" if i in died
                                            else f"did not finish in {stall_timeout:.0f}s, twice")
                                    say(f"STALLED: {path}: {problem} {gone}")
                                    errors.append(f"{path}: {problem} {gone}")
                                    left_out.setdefault(i, set()).add(rows_late[0])
                                    miss(i, WORKER_DIED if i in died else NEVER_FINISHED)
                                    stalled = True
                                else:
                                    say(f"RETRY {path}: {len(rows_late)} problem(s) from row {rows_late[0]} on, {why}; judging them "
                                        "one by one in a fresh worker")
                                    slow.setdefault(i, set()).update(rows_late)
                            restart = True
                            break
                        # nothing in flight and nothing finishing; before a fresh pool has started any file its workers
                        # may still be starting (over 3 s on a busy machine), so it gets at least POOL_START_GRACE
                        quiet = stall_timeout if begun else max(stall_timeout, POOL_START_GRACE)
                        if not running and not loading and now - last > quiet:
                            say(f"STALLED after {judged}/{len(pending)} files: none finished for {quiet:.0f}s and none in flight")
                            errors.extend(f"{jobs[i][1]}: not judged: the pool stalled (none finished for {quiet:.0f}s "
                                          f"and none in flight)" for i in sorted(remaining))
                            failed |= remaining
                            remaining.clear()
                            stalled = True
                            restart = True
                            break
                        continue
                    except StopIteration:
                        break
                    last, begun = time.time(), True
                    remaining.discard(i)
                    judged += 1
                    keep(i, rows, err, raised)
                    if judged % 50 == 0 or judged == len(pending):
                        say(f"{judged}/{len(pending)} files judged, {time.time() - t0:.0f}s")
            finally:
                pool.terminate() if restart else pool.close()
                pool.join()
            if not restart:
                break
            queue = sorted(remaining, key=lambda i: (i not in slow and i not in unread, i))        # a retried file first
            open(progress, "w").close()

        n_rows, from_cache = 0, 0
        missed: dict[str, int] = {}
        tmp = out + ".tmp"
        with open(tmp, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(COLUMNS)
            for i in range(len(jobs)):
                if i in failed:
                    continue
                stored: list[list[Any]] | None = held.pop(i) if i in held else None
                if stored is None and cache_dir:
                    stored = _cache_load(cache_dir, keys[i])
                    if stored is not None and i in cached:
                        from_cache += 1
                if stored is None:                             # a cache entry that cannot be read is a miss
                    _i, stored, err, raised = _judge_job(JudgeJob(i, *jobs[i], engine, None, state=states[i]))
                    keep(i, stored, err, raised)
                    held.pop(i, None)
                    judged += 1
                    if err:
                        continue
                writer.writerows(with_benchmark(row, benchmarks or {}, subsets, types, problem_rows) for row in stored)
                for row in stored:
                    if unmatched(row, subsets, types, problem_rows):
                        missed[row[_CATALOG_AT]] = missed.get(row[_CATALOG_AT], 0) + 1
                n_rows += len(stored)
        os.replace(tmp, out)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    for i in failed:
        miss(i, WHOLE_FILE)
    report = TableReport(files=len(jobs), judged=judged, from_cache=from_cache, rows=n_rows, errors=errors,
                         stalled=stalled, seconds=time.time() - t0, table_judge=fingerprint,
                         unmatched=dict(sorted(missed.items())), missing=missing, environment=judge_environment(engine))
    for e in errors:
        say(f"ERR {e}")
    for catalog, n in report.unmatched.items():
        say(f"UNMATCHED {catalog}: {n} row(s) whose eq_id is empty or not among the catalog's problems; their subset and "
            "type are left empty, which the site export refuses")
    say(f"done: {n_rows} rows, {len(errors)} errors, {report.seconds:.0f}s -> {out}")
    for line in missing_lines(missing):
        say(line)
    return report


# ---- the catalogs the runs read --------------------------------------------------------------------------------------
# A row's benchmark, subset and problem type come from its catalog, and the catalog is the one its run read: the file
# whose sha256 the run recorded, in its frozen draws' identity (``__meta__.draws.catalog_sha256``: the catalog the
# render was drawn from, checked when the run started) or, without frozen draws, in its inputs
# (``__meta__.inputs.catalog``). A catalog directory whose runs recorded none, or two different ones, is refused, and so
# is one whose recorded catalog cannot be found: srbf table does not read a catalog of the same name from elsewhere
# (the published version on the Hub may hold other problems, or none of the problem types) unless told to.
CATALOG_SUFFIXES = (".npz", ".yaml", ".yml", ".json")


class CatalogNotRecorded(ValueError):
    """Catalog directories whose runs did not record the catalog they read, recorded several, or whose recorded
    catalog cannot be found."""


def recorded_catalog(meta: Mapping[str, Any]) -> dict[str, Any] | None:
    """What a result file's ``__meta__`` records about the catalog its run read: ``{"sha256", "path"}`` (``path`` None
    where it names no file with that sha256), None where it records nothing. The frozen draws' identity is the
    authority: the run checked the catalog against it when it started."""
    def mapping(value: Any) -> Mapping[str, Any]:
        return value if isinstance(value, Mapping) else {}

    draws, catalog = mapping(meta.get("draws")), mapping(mapping(meta.get("inputs")).get("catalog"))
    sha = draws.get("catalog_sha256") or catalog.get("sha256")
    if not sha:
        return None
    return {"sha256": str(sha), "path": str(catalog["path"]) if catalog.get("path") and catalog.get("sha256") == sha else None}


def _file_catalog(path: str) -> dict[str, Any] | None:
    with open(path, "rb") as fh:
        snap = pickle.load(fh)
    meta = snap.get("__meta__") if isinstance(snap, Mapping) else None
    return recorded_catalog(meta) if isinstance(meta, Mapping) else None


def run_catalogs(trees: Iterable[ResultTree], *, overrides: Mapping[str, str] | None = None,
                 search: Sequence[str] = (), max_rung: int | None = None,
                 lenient: bool = False, warn: Callable[[str], None] | None = None,
                 recorded: Mapping[str, dict[str, Any] | None] | None = None) -> dict[str, str]:
    """{catalog: the catalog file its runs read} for every catalog directory of ``trees``.

    Every result file of a catalog directory must record the same catalog (:func:`recorded_catalog`). ``recorded`` gives the
    files with what each of them records where that is known (``srbf table`` has it from its checks): then ``trees`` is not
    looked into and no file is read. The catalog's file is the first with that sha256 among: ``overrides[catalog]`` (``srbf
    table --catalog NAME=PATH``), the path the runs recorded, and ``<dir>/<catalog><suffix>`` for each directory of
    ``search`` (``--catalog-dir``, suffixes :data:`CATALOG_SUFFIXES`); an override with another sha256 is refused, not
    passed over. Raises
    :class:`CatalogNotRecorded` naming every catalog that fails; with ``lenient`` (``--lenient-metadata``) such a catalog
    is reported through ``warn`` and left out instead, so that its benchmark, subset and type cells stay empty. A
    catalog is never read by its name alone."""
    from srbf.frozen_draws import sha256_file
    from srbf.paths import substitute_root_path

    overrides = dict(overrides or {})
    if recorded is None:
        recorded = {f: _file_catalog(f) for tree in trees for f in result_files(tree, max_rung=max_rung)}
    by_catalog: dict[str, list[str]] = {}
    for f in recorded:
        by_catalog.setdefault(os.path.basename(os.path.dirname(f)), []).append(f)
    hashes: dict[str, str | None] = {}

    def local(path: str) -> str:
        return os.path.expanduser(substitute_root_path(path))

    def sha_of(path: str) -> str | None:
        if path not in hashes:
            hashes[path] = sha256_file(local(path)) if os.path.isfile(local(path)) else None
        return hashes[path]

    def find(catalog: str, files: list[str]) -> tuple[str | None, str | None]:
        """(the catalog's file, None) or (None, why not)."""
        seen = [recorded[f] for f in files]
        shas = sorted({r["sha256"] for r in seen if r is not None})
        unrecorded = [f for f, r in zip(files, seen) if r is None]
        if len(shas) > 1:
            return None, f"its runs read {len(shas)} different catalogs (sha256 {', '.join(s[:12] for s in shas)})"
        if unrecorded:
            return None, (f"{len(unrecorded)} of its {len(files)} result file(s) record no catalog (no frozen draws and "
                          f"no hashed catalog file; e.g. {unrecorded[0]})")
        sha = shas[0]
        if catalog in overrides:
            if sha_of(overrides[catalog]) != sha:
                return None, f"--catalog {overrides[catalog]} is not the catalog its runs read (sha256 {sha[:12]})"
            return overrides[catalog], None
        candidates = sorted({r["path"] for r in seen if r is not None and r["path"]})
        candidates += [os.path.join(d, catalog + suffix) for d in search for suffix in CATALOG_SUFFIXES]
        for candidate in candidates:
            if sha_of(candidate) == sha:
                return candidate, None
        tried = [c for c in candidates if sha_of(c) is not None]
        return None, (f"no file with the sha256 its runs recorded ({sha[:12]}); "
                      f"{'files with another: ' + ', '.join(tried) if tried else 'none of the recorded paths exists'}; "
                      "name it with --catalog or --catalog-dir")

    out: dict[str, str] = {}
    problems: list[str] = []
    for catalog, files in sorted(by_catalog.items()):
        found, why = find(catalog, files)
        if found is not None:
            out[catalog] = found
        elif lenient:
            if warn is not None:
                warn(f"catalog {catalog!r}: {why}; its benchmark, subset and type cells stay empty")
        else:
            problems.append(f"{catalog!r}: {why}")
    if problems:
        raise CatalogNotRecorded(f"{len(problems)} catalog(s) cannot be read as their runs read them: " + "; ".join(problems))
    return out


def parse_index_bases(specs: Sequence[str] | None) -> dict[str, int]:
    """``METHOD=FIRST`` pairs, as ``srbf table --index-variables`` takes them."""
    out: dict[str, int] = {}
    for spec in specs or []:
        method, sep, first = spec.partition("=")
        if not sep:
            raise ValueError(f"--index-variables takes METHOD=FIRST, got {spec!r}")
        out[method] = int(first)
    return out
