"""Evaluation data source: bridge a symbolic_data ProblemSource into srbf EvaluationSamples.

`CatalogSource` wraps a `symbolic_data.ProblemSource` (built from a catalog reference + sampling
policy -- e.g. ``v23-val`` / ``fastsrb`` resolved by name, or a generative config) and bridges each
`sd.Problem` into the `EvaluationSample` the benchmark driver consumes, adding the eval-only metadata
srbf records: the shared `build_base_metadata` block + tokenizer ``input_ids``/``labels`` + the
ground-truth expression + a resume-stable ``eval_row_index``.

With ``draws`` (``data_source.draws``), the problems are read from a frozen-draws render instead
(`srbf.frozen_draws.FrozenDrawsSource`): nothing is drawn, every reader of the render sees the same data, and each
record carries the draws' identity (``draws_sha256``, ``draws_repeat``). With ``select`` (``data_source.select``) as
well, only the problems a selection file names are read (:func:`read_selection`).

`OrderSource` (``data_source.timing_order``) reads the frozen draws of many catalogs in the order a budget is timed on
(`srbf.timing_order`), so one run and one start of the method time the whole budget.

This replaces the old `SkeletonDatasetSource` + `FastSRBSource`. The data layer (symbolic_data) now
owns ALL sampling -- on-the-fly generation, fixed-set iteration, noise, decontamination, and the
per-draw placeholder protocol -- so srbf no longer reaches into the data layer's internal sampling state, reproduces the
support sampler, or carries a pinned-skeleton-list drift guard: the frozen ``v23-val`` catalog
(deterministic, sha256-pinned on HF) IS the pinned, drift-safe evaluation set.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np

from symbolic_data.token_ops import normalize_skeleton

from srbf.core import EvaluationDataSource, EvaluationSample
from srbf.shards import shard_share
from srbf.sample_metadata import build_base_metadata
from srbf.variable_renaming import X_NAME, skeleton_variable_names

#: The keys of ``data_source.select``, both required: the selection file and its SHA-256.
SELECT_KEYS = ("file", "sha256")
#: The columns a selection file must have; any other column is ignored, except ``row``, which is checked.
SELECT_COLUMNS = ("catalog", "catalog_version", "eq_id")


class SelectionError(ValueError):
    """A ``data_source.select`` that cannot be read as asked: the run stops before its first problem."""


#: The scores this process has warned of (:meth:`CatalogSource._warn_if_misjudged`), and how many warnings each has had. It
#: belongs to the process and not to a source: the acceptance check builds a source for every problem.
_WARNED: dict[str, int] = {}


def misjudged_scores(columns: Sequence[str] | None, law: Sequence[Any], heads: Iterable[str], *,
                     named_columns: bool) -> tuple[str, str] | None:
    """In words, why srbf can judge a right answer to a problem as wrong and in which scores; None where it sees no reason.

    An answer is judged in the names srbf gives the ``columns``, ``x1, x2, ...`` by position
    (:func:`srbf.variable_renaming.skeleton_variable_names`), and compared with ``law``: the tokens of the problem's
    expression or, without one, of its skeleton (empty for a problem without a law). ``heads`` are the operators the
    engine reads (:func:`srbf.spelling.written_arity`).

    A law with a variable of another name equals no answer. Only the symbolic scores read the law's variables. A stored
    answer is renamed a second time when it is judged, so a column called like another one's position, or like an
    operator, changes an answer that uses this position or this operator. That again leaves the symbolic scores wrong, and
    an answer whose operator became a variable has no price. With ``named_columns`` (every worker) the method answers in
    the columns' names, and the predictions srbf computes from its answer are wrong too, or missing where an operator became
    a variable; the predictions a worker returns itself are not.

    A right answer is taken to use what the law uses. So an operator is reported only where the law has it: nothing is said
    of a right answer that is written with an operator the law doesn't have, or of a problem without a law. A position is
    taken to be used where the law can't tell, being none or in other names."""
    from srbf.candidates import unknown_symbols

    names = dict(zip([str(column) for column in columns or ()], skeleton_variable_names(columns)))
    if not names:
        return None
    arity, given, used = dict.fromkeys(heads, 0), set(names.values()), {str(token) for token in law}
    foreign = sorted({token for token in used if X_NAME.fullmatch(token) and token not in given} | set(unknown_symbols(sorted(used), arity)))
    taken = [column for column, name in names.items() if column != name and column in given and (column in used or foreign or not used)]
    operators = [column for column in names if column in arity and column in used]
    scores = (["FVU, R² and numeric recovery (unless the method returns its own predictions)"] if named_columns and (taken or operators) else []) \
        + (["the price"] if operators else []) + (["the symbolic scores"] if used and (foreign or taken or operators) else [])
    if not scores:
        return None
    why = ([f"another column is called {', '.join(taken)}"] if taken else []) \
        + ([f"{', '.join(operators)} is an operator of its law"] if operators else []) \
        + ([f"its law has the variables {', '.join(foreign)}"] if foreign else [])
    return f"srbf reads the columns {', '.join(names)} as {', '.join(names.values())}, but {' and '.join(why)}", "; ".join(scores)


def _some(items: Sequence[str], k: int = 5) -> str:
    """The first ``k`` of ``items``, and how many more there are."""
    head = ", ".join(items[:k])
    return head if len(items) <= k else f"{head}, and {len(items) - k} more"


def read_selection(spec: Any, frozen: Any) -> tuple[list[int], dict[str, Any]]:
    """The rows of the frozen-draws render ``frozen`` that ``data_source.select`` names, in render order, and what a
    result records about the selection.

    ``spec`` is ``{file, sha256}``: a CSV file with the columns ``catalog``, ``catalog_version`` and ``eq_id`` (other
    columns are ignored, except ``row``), pinned by its SHA-256. The run keeps the file's lines of the catalog it reads,
    by the name and version the render's manifest gives the catalog, and finds each line's problem in the render by its
    ``eq_id``. A line with a ``row`` also names the problem's row in the catalog, which the render records with each
    problem, and the two must agree. A problem is never found by its position in the render: a render of a catalog
    capped to fewer problems than the catalog has holds them at other positions than their catalog rows.

    Raises :class:`SelectionError`, naming what it found, when the spec is not ``{file, sha256}``, the file is missing
    or has another SHA-256 or lacks a column, the file lists no problem of this catalog or lists it at another version,
    or a line's ``eq_id`` is empty, repeated, not in the render or held by more than one of its problems, or its
    ``row`` is not a row number or differs from the row the render records (or the render records none).

    The record is ``{file, sha256, catalog, catalog_version, n, eq_ids_sha256}``: ``n`` problems, and the SHA-256 of
    their ``eq_id`` values in render order, one per line."""
    from srbf.frozen_draws import MANIFEST, sha256_file

    if not isinstance(spec, Mapping):
        raise SelectionError(f"data_source.select is a mapping {{file, sha256}}, not {spec!r}")
    unknown = sorted(str(key) for key in spec if key not in SELECT_KEYS)
    missing = [key for key in SELECT_KEYS if not spec.get(key)]
    if unknown or missing:
        raise SelectionError(f"data_source.select takes {{file, sha256}}, both required; it has {sorted(map(str, spec))}"
                             + (f" (unknown: {unknown})" if unknown else "") + (f" (missing: {missing})" if missing else ""))
    path = Path(str(spec["file"]))
    if not path.is_file():
        raise SelectionError(f"data_source.select.file {path} is missing")
    sha256 = sha256_file(path)
    if sha256 != str(spec["sha256"]).strip().lower():
        raise SelectionError(f"{path}: sha256 {sha256} differs from data_source.select.sha256 {spec['sha256']}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = list(reader.fieldnames or [])
        absent = [column for column in SELECT_COLUMNS if column not in header]
        if absent:
            raise SelectionError(f"{path} has no column(s) {absent}; its header is {header}")
        lines = []
        for line in reader:
            lines.append((reader.line_num, {key: (value or "").strip() for key, value in line.items() if key is not None}))

    manifest_path = Path(frozen.root) / MANIFEST
    if sha256_file(manifest_path) != frozen.manifest_sha256:
        raise SelectionError(f"{manifest_path} changed after the draws were opened")
    name = frozen.catalog_name
    version = json.loads(manifest_path.read_text(encoding="utf-8"))["catalogs"][name].get("version")
    if version is None:
        raise SelectionError(f"{manifest_path} gives catalog {name!r} no version, so no selection line can name it")
    version = str(version)
    mine = [(number, line) for number, line in lines if line["catalog"] == name]
    if not mine:
        listed = sorted({line["catalog"] for _, line in lines})
        raise SelectionError(f"{path} lists no problem of catalog {name!r} (version {version}), which this run reads; it "
                             f"lists {len(listed)} catalog(s): {_some(listed)}")
    versions = sorted({line["catalog_version"] for _, line in mine} - {version})
    if versions:
        raise SelectionError(f"{path} lists catalog {name!r} at version(s) {versions}; the render holds version {version}")

    at: dict[str, list[int]] = {}
    for index, record in enumerate(frozen.records):
        at.setdefault(str(record.get("eq_id")), []).append(index)
    found: dict[str, list[str]] = {"without an eq_id": [], "repeated": [], "not in the render": [],
                                   "held by more than one problem of the render": [], "with a row that is not a number": [],
                                   "whose row differs from the render's": [], "with a row the render does not record": []}
    first_line: dict[str, int] = {}
    chosen: list[int] = []
    for number, line in mine:
        eq_id = line["eq_id"]
        if not eq_id:
            found["without an eq_id"].append(f"line {number}")
            continue
        if eq_id in first_line:
            found["repeated"].append(f"{eq_id} (lines {first_line[eq_id]} and {number})")
            continue
        first_line[eq_id] = number
        hits = at.get(eq_id, [])
        if len(hits) != 1:
            found["not in the render" if not hits else "held by more than one problem of the render"].append(
                f"{eq_id} (line {number}{f'; render rows {hits}' if hits else ''})")
            continue
        index = hits[0]
        row = line.get("row", "")
        if row:
            recorded = frozen.records[index].get("row")
            try:
                differs = int(row) != int(recorded) if recorded is not None else None
            except ValueError:
                found["with a row that is not a number"].append(f"{eq_id} (line {number}: {row!r})")
                continue
            if differs is None:
                found["with a row the render does not record"].append(f"{eq_id} (line {number})")
                continue
            if differs:
                found["whose row differs from the render's"].append(
                    f"{eq_id} (line {number} says row {row}, the render records catalog row {recorded})")
                continue
        chosen.append(index)
    wrong = [(label, items) for label, items in found.items() if items]
    if wrong:
        raise SelectionError(f"{path}, catalog {name!r}: " + "; ".join(
            f"{len(items)} line(s) {label}: {_some(items)}" for label, items in wrong))
    indices = sorted(chosen)
    eq_ids = "\n".join(str(frozen.records[index].get("eq_id")) for index in indices)
    return indices, {"file": str(path), "sha256": sha256, "catalog": name, "catalog_version": version,
                     "n": len(indices), "eq_ids_sha256": hashlib.sha256(eq_ids.encode("utf-8")).hexdigest()}


class CatalogSource(EvaluationDataSource):
    """Stream srbf ``EvaluationSample``s from a ``symbolic_data.ProblemSource``."""

    def __init__(
        self,
        problem_source: Any,
        *,
        tokenizer: Any | None = None,
        target_size: int | None = None,
        skip: int = 0,
        tokenizer_oov: str = "unk",
        resume_state: Mapping[str, Any] | None = None,
        shard: tuple[int, int] | None = None,
        selected_rows: Sequence[int] | None = None,
        select_identity: Mapping[str, Any] | None = None,
    ) -> None:
        self.problem_source = problem_source
        self.tokenizer = tokenizer
        self.tokenizer_oov = tokenizer_oov
        self._target_size = None if target_size is None else max(0, int(target_size))
        self._skip = max(0, int(skip))
        # (index, count): this source yields every count-th problem starting at index (see srbf.shards);
        # `skip` and `target_size` then count the shard's own problems.
        if shard is not None:
            index, count = int(shard[0]), int(shard[1])
            if count < 1 or not 0 <= index < count:
                raise ValueError(f"shard needs 0 <= index < count, got {shard!r}")
            shard = (index, count)
        self._shard = shard
        # The rows `data_source.select` names (read_selection), in render order, or None for every row; `shard`, `skip`
        # and `target_size` then count the selected rows. The record of the selection goes into the result's __meta__.
        self._selected = None if selected_rows is None else [int(index) for index in selected_rows]
        self._select = dict(select_identity) if select_identity is not None else None
        self._engine: Any | None = None
        self._named_columns = False
        self._draws: dict[str, Any] | None = None
        self._produced = 0
        if resume_state is not None:
            self.load_state_dict(resume_state)

    @classmethod
    def from_catalog(
        cls,
        catalog: str | Mapping[str, Any] | Any,
        *,
        sampling: Mapping[str, Any] | None = None,
        holdouts: Sequence[Mapping[str, Any]] | None = None,
        simplipy_engine: Any | None = None,
        tokenizer: Any | None = None,
        draws: Mapping[str, Any] | None = None,
        select: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> "CatalogSource":
        """Build a `ProblemSource` from a catalog ref/config (+ usage policy) and wrap it.

        ``draws`` (``{root, repeat, manifest_sha256}``) reads the catalog's frozen draws from a render instead, after
        checking that the render holds this catalog and repeat and agrees with ``sampling``; it never draws. ``select``
        (``{file, sha256}``, with ``draws`` only) then reads only the problems the file names (:func:`read_selection`)."""
        if select is not None and draws is None:
            raise SelectionError("data_source.select needs data_source.draws: a selection names the problems of a render "
                                 "by their eq_id")
        if draws is not None:
            from srbf.frozen_draws import FrozenDrawsSource, parse_draws_config

            spec = parse_draws_config(draws)
            frozen = FrozenDrawsSource(spec["root"], catalog=catalog, repeat=spec["repeat"], sampling=sampling,
                                       holdouts=holdouts, manifest_sha256=spec["manifest_sha256"])
            if select is not None:
                selected, identity = read_selection(select, frozen)
                return cls(frozen, tokenizer=tokenizer, selected_rows=selected, select_identity=identity, **kwargs)
            return cls(frozen, tokenizer=tokenizer, **kwargs)
        from symbolic_data import ProblemSource

        config: dict[str, Any] = {"catalog": catalog}
        if sampling is not None:
            config["sampling"] = dict(sampling)
        if holdouts is not None:
            config["holdouts"] = list(holdouts)
        source = ProblemSource(config, simplipy_engine=simplipy_engine)
        return cls(source, tokenizer=tokenizer, **kwargs)

    # ----------------------------------------------------------------- driver hooks
    def draws_identity(self) -> dict[str, Any] | None:
        """The frozen draws this source reads (their file, sha256 and repeat), or None when it draws afresh."""
        identity = getattr(self.problem_source, "identity", None)
        return identity() if callable(identity) else None

    def select_identity(self) -> dict[str, Any] | None:
        """The selection this source reads (``data_source.select``, :func:`read_selection`'s record), or None when it
        reads every problem."""
        return dict(self._select) if self._select is not None else None

    def draws_identities(self) -> list[dict[str, Any]]:
        """The identity of every file of frozen draws this source reads: its own, or none when it draws afresh."""
        draws = self.draws_identity()
        return [draws] if draws else []

    def check_resume(self, existing: Mapping[str, Sequence[Any]]) -> None:
        """Refuse to continue the result columns ``existing`` when their rows were read from other draws than this
        source's (:func:`srbf.frozen_draws.check_resume`)."""
        from srbf.frozen_draws import check_resume

        check_resume(existing, self.draws_identity())

    def size_hint(self) -> int | None:
        hint = self.problem_source.size_hint() if self._selected is None else len(self._selected)
        if hint is None:
            return self._target_size  # unbounded generative source; only `target_size` bounds it
        kept = int(hint) if self._shard is None else shard_share(int(hint), *self._shard)
        available = max(0, kept - self._skip)
        return available if self._target_size is None else min(self._target_size, available)

    def prepare(self, *, adapter: Any | None = None) -> None:  # type: ignore[override]
        """Share the adapter's simplipy engine with the source (so GT normalization agrees)."""
        engine = None
        self._named_columns = hasattr(adapter, "worker")      # a worker is handed the columns' names and answers in them
        if adapter is not None:
            get_engine = getattr(adapter, "get_simplipy_engine", None)
            engine = get_engine() if callable(get_engine) else getattr(adapter, "simplipy_engine", None)
        if engine is not None:
            self._engine = engine
            source_prepare = getattr(self.problem_source, "prepare", None)
            if callable(source_prepare):
                source_prepare(simplipy_engine=engine)

    def _own_rows(self) -> Iterator[tuple[int, Any]]:
        """``(index, problem)`` for this source's rows: its shard's, past ``skip`` (which counts the shard's own rows).
        A source that reads rows by index (``rows``: frozen draws) reads only these; any other is read in order and
        the rows of other shards are passed over."""
        def mine(index: int) -> bool:
            return self._shard is None or index % self._shard[1] == self._shard[0]

        rows = getattr(self.problem_source, "rows", None)
        if self._selected is not None:
            # a selection (frozen draws only): shard and skip count positions in it; each row keeps its render row
            if not callable(rows):
                raise SelectionError("data_source.select needs a source that reads its rows by index (frozen draws)")
            selected = self._selected
            yield from rows(itertools.islice((selected[p] for p in range(len(selected)) if mine(p)), self._skip, None))
            return
        if callable(rows):
            wanted = itertools.islice((i for i in range(int(self.problem_source.size_hint())) if mine(i)), self._skip, None)
            yield from rows(wanted)
            return
        kept_seen = 0
        for index, problem in enumerate(self.problem_source):
            if not mine(index):
                continue
            if kept_seen < self._skip:
                kept_seen += 1
                continue
            yield index, problem

    def __iter__(self) -> Iterator[EvaluationSample]:
        target = self.size_hint()
        self._produced = 0
        for index, problem in self._own_rows():
            if target is not None and self._produced >= target:
                break
            sample = self._sample(index, problem)  # the index is absolute in the catalog, resume-stable, shared by every shard
            self._produced += 1
            yield sample

    def samples(self, rows: Iterable[int]) -> Iterator[EvaluationSample]:
        """The samples of the rows ``rows`` names, in that order, whatever this source's shard, selection or skip: how a
        source over several catalogs (:class:`OrderSource`) reads one of them. Frozen draws only."""
        read = getattr(self.problem_source, "rows", None)
        if not callable(read):
            raise SelectionError("rows are read by index from frozen draws only (data_source.draws)")
        for index, problem in read(rows):
            yield self._sample(index, problem)

    def _sample(self, row_index: int, problem: Any) -> EvaluationSample:
        if getattr(problem, "is_placeholder", False):
            return self._bridge_placeholder(problem, row_index)
        self._warn_if_misjudged(problem)
        return self._bridge(problem, row_index)

    def _warn_if_misjudged(self, problem: Any) -> None:
        """Warn when a right answer to ``problem`` can be judged wrong for its names (:func:`misjudged_scores`). In one process
        the first problem of each group of scores is explained, the next one is named with the remark that further problems
        are concerned, and the others give no line. The run goes on. Without an engine nothing is judged."""
        if self._engine is None:
            return
        from srbf.spelling import written_arity

        law = problem.expression or normalize_skeleton(list(problem.skeleton or ())) or ()
        found = misjudged_scores(problem.variables, law, written_arity(self._engine), named_columns=self._named_columns)
        if found is None or _WARNED.get(found[1], 0) > 1:
            return
        why, scores = found
        first = scores not in _WARNED
        _WARNED[scores] = _WARNED.get(scores, 0) + 1
        warnings.warn(f"problem {problem.eq_id!r}: {why}. A right answer can be judged wrong in: {scores}. Call the columns "
                      "v1, v2, ... and write the law in x1, x2, ... by position" if first else
                      f"further problems are concerned, the next one is {problem.eq_id!r}: for its names, too, a right answer "
                      f"can be judged wrong in: {scores}. This is not said again", RuntimeWarning, stacklevel=2)

    # ----------------------------------------------------------------- resume
    def state_dict(self) -> Mapping[str, Any]:
        """Return the resume state: the absolute row index reached (``skip`` plus rows produced)."""
        return {"type": "catalog_source", "state": {"row_index": self._skip + self._produced}}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Advance ``skip`` to the saved ``row_index`` so streaming resumes past processed rows."""
        self._skip = max(self._skip, int(state.get("row_index", 0)))

    # ----------------------------------------------------------------- bridge
    def _bridge(self, problem: Any, row_index: int) -> EvaluationSample:
        skeleton: list[str] | None = normalize_skeleton(list(problem.skeleton)) if problem.skeleton else None
        input_ids = self._encode_input_ids(skeleton) if (self.tokenizer is not None and skeleton) else None
        y_support_noisy = problem.y_support_noisy if problem.y_support_noisy is not None else problem.y_support
        y_validation_noisy = problem.y_validation_noisy if problem.y_validation_noisy is not None else problem.y_validation

        metadata = build_base_metadata(
            skeleton=skeleton,
            expression=problem.expression,
            variables=list(problem.variables) if problem.variables else None,
            x_support=problem.x_support,
            y_support=problem.y_support,
            x_validation=problem.x_validation,
            y_validation=problem.y_validation,
            y_support_noisy=y_support_noisy,
            y_validation_noisy=y_validation_noisy,
            noise_level=float(problem.noise) if isinstance(problem.noise, (int, float)) else 0.0,
            skeleton_hash=skeleton,
            labels_decoded=(self.tokenizer.decode(input_ids, special_tokens="<constant>")
                            if (input_ids is not None and self.tokenizer is not None) else None),
            complexity=problem.complexity,
            y_reference_support=getattr(problem, "y_reference_support", None),
            y_reference_validation=getattr(problem, "y_reference_validation", None),
        )
        metadata.update(self._eval_fields(problem, skeleton, input_ids, row_index))
        return EvaluationSample(
            x_support=problem.x_support,
            y_support=problem.y_support,
            x_validation=problem.x_validation,
            y_validation=problem.y_validation,
            y_support_noisy=problem.y_support_noisy,
            y_validation_noisy=problem.y_validation_noisy,
            metadata=metadata,
        )

    def _bridge_placeholder(self, problem: Any, row_index: int) -> EvaluationSample:
        reason = getattr(problem, "placeholder_reason", None) or "source_exhausted"
        metadata = build_base_metadata(
            skeleton=None, expression=None, variables=list(problem.variables) if problem.variables else None,
            x_support=problem.x_support, y_support=problem.y_support,
            x_validation=problem.x_validation, y_validation=problem.y_validation,
            y_support_noisy=problem.y_support if problem.y_support_noisy is None else problem.y_support_noisy,
            y_validation_noisy=problem.y_validation if problem.y_validation_noisy is None else problem.y_validation_noisy,
            noise_level=float(problem.noise) if isinstance(problem.noise, (int, float)) else 0.0,
            skeleton_hash=None, labels_decoded=None, complexity=None,
        )
        metadata.update(self._eval_fields(problem, None, None, row_index))
        metadata.update({
            "placeholder": True,
            "placeholder_reason": reason,
            "error": reason,
            "prediction_success": False,
        })
        return EvaluationSample(
            x_support=problem.x_support, y_support=problem.y_support,
            x_validation=problem.x_validation, y_validation=problem.y_validation,
            y_support_noisy=problem.y_support_noisy, y_validation_noisy=problem.y_validation_noisy,
            metadata=metadata, is_placeholder=True, placeholder_reason=reason,
        )

    def _eval_fields(self, problem: Any, skeleton: list[str] | None, input_ids: list[int] | None,
                     row_index: int) -> dict[str, Any]:
        """The eval-only metadata srbf adds on top of build_base_metadata."""
        gt_prefix = list(problem.expression) if problem.expression else None
        gt_infix = None
        if gt_prefix is not None and self._engine is not None:
            try:
                gt_infix = self._engine.prefix_to_infix(gt_prefix, realization=False)
            except Exception:  # noqa: BLE001 - infix rendering is best-effort metadata
                gt_infix = None
        return {
            "input_ids": np.asarray(input_ids, dtype=np.int64) if input_ids is not None else None,
            "labels": np.asarray(input_ids[1:], dtype=np.int64) if input_ids is not None else None,
            # The only coercion between symbolic-data's Problem and the eval record: it
            # matches the generator's storage width, so constants reach the benchmark at
            # the precision they were realized at.
            "constants": [np.asarray(problem.constants, dtype=np.float64)] if problem.constants else [],
            "benchmark_eq_id": problem.eq_id,
            "variable_names": list(problem.variables) if problem.variables else None,
            "ground_truth_prefix": gt_prefix,
            "ground_truth_infix": gt_infix,
            "eval_row_index": row_index,
            # the subset of its benchmark the problem belongs to, as its catalog names it (None where it names none:
            # readers then take the catalog's name, srbf.suites.catalog_subset_rows)
            "subset": (getattr(problem, "meta", None) or {}).get("subset"),
            # its problem type (synthetic, scientific, handcrafted, measured; symbolic-data's problem_type), None where
            # its catalog names none: the averages count such problems as untyped (srbf.aggregate)
            "problem_type": (getattr(problem, "meta", None) or {}).get("problem_type"),
            # exact | reference | none (symbolic-data 0.11.0); "exact" for older releases.
            # Metric regimes key on this: never pool reference/none FVU with exact-GT rows.
            "gt_kind": getattr(problem, "gt_kind", "exact"),
            **self._draws_fields(row_index),
        }

    def _draws_fields(self, row_index: int) -> dict[str, Any]:
        """Which draws a row was read from: the file's sha256, the repeat, the attempt the problem keeps and its
        formula-inherent flag (no fields when drawn afresh)."""
        if self._draws is None:
            identity = self.draws_identity()
            self._draws = {} if identity is None else {"draws_sha256": identity["sha256"], "draws_repeat": identity["repeat"]}
        if not self._draws:
            return {}
        row_fields = getattr(self.problem_source, "row_fields", None)
        return {**self._draws, **(row_fields(row_index) if callable(row_fields) else {})}

    def _encode_input_ids(self, skeleton_tokens: list[str]) -> list[int]:
        tokenizer = self.tokenizer
        assert tokenizer is not None  # only called when self.tokenizer is set (see _bridge guard)
        body_tokens = skeleton_tokens
        if "<expression>" in tokenizer and "</expression>" in tokenizer:
            body_tokens = ["<expression>", *skeleton_tokens, "</expression>"]
        body_ids = tokenizer.encode(body_tokens, oov=self.tokenizer_oov)
        return [int(tokenizer["<bos>"]), *map(int, body_ids), int(tokenizer["<eos>"])]


class OrderSource(EvaluationDataSource):
    """Stream the problems of a timing order (:mod:`srbf.timing_order`), one after the other across its catalogs, so
    that one run times a budget on a prefix of the suite.

    ``manifest`` is the order; ``segments`` the parts of it to run (:func:`srbf.timing_order.segment_rows`), without the
    problems ``left_out``; a resumed run has the first ``skip`` of them behind it. ``source_of`` builds a catalog's
    :class:`CatalogSource`, called once for each catalog the problems lie in. A sample is the one its catalog's own run
    reads: the same draws, the same ``eval_row_index``. It also names its ``catalog``, since the rows of one run lie in
    many."""

    def __init__(self, manifest: Mapping[str, Any], segments: Sequence[Any], *,
                 source_of: Callable[[str], CatalogSource], identity: Mapping[str, Any], skip: int = 0,
                 target_size: int | None = None, left_out: Iterable[tuple[str, int]] = ()) -> None:
        from srbf.timing_order import segment_rows

        out = set(left_out)
        self._rows = [problem for problem in segment_rows(manifest, segments) if problem not in out]
        self._identity = dict(identity)
        self._skip = max(0, int(skip))
        self._target_size = None if target_size is None else max(0, int(target_size))
        self.sources: dict[str, CatalogSource] = {}
        for catalog in dict.fromkeys(c for c, _ in self._rows):
            source = self.sources[catalog] = source_of(catalog)
            size, listed = source.problem_source.size_hint(), int(manifest["catalogs"][catalog]["size"])
            if size != listed:
                raise SelectionError(f"catalog {catalog!r} holds {size} problems in its draws, {listed} in the timing "
                                     "order: the order was drawn over another suite")

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, source_of: Callable[[Mapping[str, Any]], CatalogSource],
                    skip: int = 0, target_size: int | None = None) -> "OrderSource":
        """The source a ``data_source`` with a ``timing_order`` names (:func:`srbf.config.build_catalog_source` gives
        the schema): the order file, pinned by its SHA-256 and passed through its gate
        (:func:`srbf.timing_order.check_order`), the plan file with the segments to run, and the ``data_source`` of
        every catalog of the order, which ``source_of`` builds."""
        from srbf.frozen_draws import sha256_file
        from srbf.timing_order import check_order

        keys = {"timing_order", "plan", "catalogs"}
        if set(config) != keys:
            raise SelectionError(f"a data_source with a timing_order takes {sorted(keys)}; it has {sorted(map(str, config))}")
        spec = config["timing_order"]
        if not isinstance(spec, Mapping) or set(spec) != {"file", "sha256"}:
            raise SelectionError(f"data_source.timing_order is a mapping {{file, sha256}}, not {spec!r}")
        path = Path(str(spec["file"]))
        if not path.is_file():
            raise SelectionError(f"data_source.timing_order.file {path} is missing")
        sha256 = sha256_file(path)
        if sha256 != str(spec["sha256"]).strip().lower():
            raise SelectionError(f"{path}: sha256 {sha256} differs from data_source.timing_order.sha256 {spec['sha256']}")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        wrong = check_order(manifest)
        if wrong:
            raise SelectionError(f"{path} is no timing order: {'; '.join(wrong)}")
        catalogs = config["catalogs"]
        if set(catalogs) != set(manifest["catalogs"]):
            raise SelectionError(f"data_source.catalogs and {path} name different catalogs: "
                                 f"{_some(sorted(set(catalogs) ^ set(manifest['catalogs'])))}")
        segments, left_out = read_plan(config["plan"], sha256)
        return cls(manifest, segments, source_of=lambda catalog: source_of(catalogs[catalog]), skip=skip,
                   target_size=target_size, left_out=left_out,
                   identity={"file": str(path), "sha256": sha256, "seed": manifest["seed"], **_plan(segments, left_out)})

    # ----------------------------------------------------------------- driver hooks
    def order_identity(self) -> dict[str, Any]:
        """What a result records about the order it read: its file, SHA-256 and seed, the segments run, the problems
        the plan leaves out if it names any (``left_out``), and the SHA-256 of the draws of every catalog the run reads."""
        draws = {catalog: (source.draws_identity() or {}).get("sha256") for catalog, source in sorted(self.sources.items())}
        return {**self._identity, "draws": draws}

    def draws_identities(self) -> list[dict[str, Any]]:
        """The identity of every file of frozen draws this source reads, one per catalog."""
        return [draws for source in self.sources.values() for draws in source.draws_identities()]

    def check_resume(self, existing: Mapping[str, Sequence[Any]]) -> None:
        """Refuse to continue the result columns ``existing`` unless they are this source's first rows: the same
        problems in the same order, read from the same draws."""
        n = max((len(values) for key, values in existing.items() if key != "__meta__"), default=0)
        if n == 0:
            return
        none = [None] * n
        held = list(zip(existing.get("catalog") or none, existing.get("eval_row_index") or none,
                        existing.get("draws_sha256") or none))
        draws = self.order_identity()["draws"]
        expected = [(catalog, row, draws[catalog]) for catalog, row in self._rows[:n]]
        if held != expected:
            at = next((i for i, (a, b) in enumerate(zip(held, expected)) if a != b), len(expected))
            raise SelectionError(f"the result file's {n} rows are not the first {n} of this run's {len(self._rows)} on "
                                 f"the timing order (row {at} differs). Write to another output, or rerun from scratch")

    def size_hint(self) -> int:
        available = max(0, len(self._rows) - self._skip)
        return available if self._target_size is None else min(self._target_size, available)

    def prepare(self, *, adapter: Any | None = None) -> None:  # type: ignore[override]
        """Share the adapter's simplipy engine with every catalog's source."""
        for source in self.sources.values():
            source.prepare(adapter=adapter)

    def __iter__(self) -> Iterator[EvaluationSample]:
        wanted = self._rows[self._skip:self._skip + self.size_hint()]
        # one reader per catalog, over its rows in the order they come up: its file is opened once
        readers = {catalog: source.samples([row for c, row in wanted if c == catalog])
                   for catalog, source in self.sources.items()}
        for catalog, _ in wanted:
            sample = next(readers[catalog])
            yield replace(sample, metadata={**sample.metadata, "catalog": catalog})


def _plan(segments: Sequence[Any], left_out: Iterable[tuple[str, int]]) -> dict[str, Any]:
    """A plan's parts as JSON holds them; ``left_out`` only where problems are left out."""
    out = [list(problem) for problem in left_out]
    return {"segments": [s if isinstance(s, int) else list(s) for s in segments], **({"left_out": out} if out else {})}


def read_plan(path: Any, order_sha256: str) -> tuple[list[Any], list[tuple[str, int]]]:
    """The segments of the plan file ``path`` (:func:`write_plan`), which must have been written for the order with
    this SHA-256, and the problems it leaves out."""
    plan = json.loads(Path(str(path)).read_text(encoding="utf-8"))
    if plan.get("order_sha256") != order_sha256:
        raise SelectionError(f"{path} plans a run of another timing order ({plan.get('order_sha256')}, not {order_sha256})")
    return ([s if isinstance(s, int) else (str(s[0]), int(s[1])) for s in plan["segments"]],
            [(str(catalog), int(row)) for catalog, row in plan.get("left_out") or []])


def write_plan(path: str | os.PathLike[str], order_sha256: str, segments: Sequence[Any],
               left_out: Iterable[tuple[str, int]] = ()) -> None:
    """Write the segments a budget runs on a timing order (:func:`srbf.timing_order.next_step`), and the problems it
    leaves out, for :class:`OrderSource`, in one step, so that a reader never sees half a plan."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.{os.getpid()}")
    partial.write_text(json.dumps({"order_sha256": order_sha256, **_plan(segments, left_out)}) + "\n", encoding="utf-8")
    os.replace(partial, target)


__all__ = ["CatalogSource", "OrderSource", "read_plan", "write_plan"]
