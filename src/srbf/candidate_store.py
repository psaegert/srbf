#!/usr/bin/env python
"""Compact, STREAMING columnar store for the standard-eval THOROUGH tier's save-all candidates.

Motivation (see ../STANDARD_EVAL.md Section 7):
  - At c=1M a problem yields ~0.5-1M unique candidates. The naive "list[str] expression + int64 tokens"
    pickle is ~105-170 B/candidate (measured on 24 real result pickles) and, worse, ~1 GB/problem LIVE as
    Python objects -> RAM, not disk, is the binding constraint.
  - Fix: store ONLY unique candidates (dedup is already free, pre-refinement) in a COMPACT COLUMNAR layout
    (uint16 tokens, float64 scalars, uint8 flags), and STREAM: flush ONE problem at a time
    to its own compressed file, never holding the full pool or accumulating across problems.

This module is dependency-light (numpy only). Flash-ANSR's in-process adapter, which srbf no longer has, streamed its
full candidate ledger into such a store (the save-all THOROUGH tier, ``candidate_store_dir``) through a per-problem
CandidateStoreWriter; the reader opens the stores it wrote. A worker's candidates are judged and stored by the run
(``runner.candidates``) instead.

Layout: one compressed .npz per (problem) under <out_dir>/, columns:
  tokens   uint16  [sum(len)]      flat concatenation of all candidates' token-ids
  offsets  int64   [n_cand + 1]    tokens[offsets[i]:offsets[i+1]] is candidate i  (CSR-style)
  fvu      float64 [n_cand]
  log_prob float64 [n_cand]
  valid    uint8   [n_cand]        1/0
  fit_status uint8 [n_cand]        small enum (0=ok, 1=failed, ...)
  const_vals  float64 [sum(n_const)]   (optional) flat fitted constants
  const_off   int64   [n_cand + 1]     (optional) CSR offsets into const_vals

``mdl`` is in bits, the unit srbf states every description length in: the manifest's
``run_meta.mdl_dialect.unit`` says ``bits``. Stores written before say ``milli-bits`` (flash-ansr's own
unit); ``CandidateStoreReader.mdl_bits`` reads either in bits, keyed off that stored unit.

The widths are chosen for what the columns hold: `tokens` must address a byte-alphabet vocabulary
(more than 255 ids), and `fvu` and `const_vals` are float64 because a float32 column flushes a
genuine FVU of ~1e-50 to 0.0, which reads back as a perfect recovery. Readers key off each column's
stored dtype (np.load reports the dtype it saved), so files with narrower columns stay readable.
About **58 compressed B/candidate** at the 50k-unique self-test shape.
Per-problem files keep both write-time and read-time (analysis) memory bounded to one problem.
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

#: The unit of the ``mdl`` column this writer's callers store (``run_meta.mdl_dialect.unit``).
MDL_UNIT = "bits"
#: What one stored ``mdl`` unit is in bits, for every unit a store has been written in.
MDL_UNITS_IN_BITS = {"bits": 1.0, "milli-bits": 1e-3}


def milli_bits_to_bits(value: Any) -> float | None:
    """A price in thousandths of a bit (flash-ansr's unit) in bits; None stays None, NaN stays NaN."""
    return None if value is None else float(value) / 1000.0


class CandidateStoreWriter:
    """Streaming writer: one compressed .npz per problem. Bounded memory."""

    def __init__(self, out_dir: str | Path, *, vocab_size: int, run_meta: dict | None = None) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if vocab_size > 65536:
            raise ValueError(f"vocab_size {vocab_size} > 65536 does not fit uint16; bump the token dtype")
        self.vocab_size = vocab_size
        # Once per run, into the manifest: the ranking that produced `score`/`rank`, the mu dialect,
        # versions. Plain JSON; whatever the adapter hands over.
        self.run_meta = dict(run_meta) if run_meta else None
        # RESUME-SAFE: the eval loop is restartable (resume:true, save_every), so a writer is
        # re-created mid-campaign over a dir that already holds earlier problems' files. Rebuild the
        # index from the existing problem_*.npz (cheap: no array reads) so close()'s manifest covers
        # ALL problems, not just this resume slice. (The reader globs the dir anyway -- the manifest is
        # advisory -- but a complete manifest keeps the stats honest.) n_candidates is left None for
        # pre-existing files to avoid decompressing every array on init.
        self._index: list[dict] = []
        self._problem_ids: set[int] = set()
        for p in sorted(self.out_dir.glob("problem_*.npz")):
            pid = self._parse_problem_id(p.name)
            if pid is None:
                continue
            self._problem_ids.add(pid)
            self._index.append({"problem_id": pid, "n_candidates": None, "bytes": p.stat().st_size})

    @staticmethod
    def _parse_problem_id(name: str) -> int | None:
        stem = name[len("problem_"):-len(".npz")] if name.startswith("problem_") and name.endswith(".npz") else ""
        return int(stem) if stem.isdigit() else None

    def has_problem(self, problem_id: int) -> bool:
        """Already written (resume skip)?"""
        return int(problem_id) in self._problem_ids

    def write_problem(
        self,
        problem_id: int,
        token_lists: Sequence[Sequence[int]],
        fvu: Sequence[float],
        log_prob: Sequence[float],
        *,
        valid: Sequence[int] | None = None,
        fit_status: Sequence[int] | None = None,
        constants: Sequence[Sequence[float]] | None = None,
        n_nodes: Sequence[int] | None = None,
        n_constants: Sequence[int] | None = None,
        mdl: Sequence[float] | None = None,
        score: Sequence[float] | None = None,
        pareto_rank: Sequence[int] | None = None,
        rank: Sequence[int] | None = None,
        fvu_val: Sequence[float] | None = None,
        recovery_fit: Sequence[int] | None = None,
        recovery_val: Sequence[int] | None = None,
        spelling: Sequence[str] | None = None,
        parent: Sequence[int] | None = None,
    ) -> int:
        """Flush ONE problem's full (deduped) candidate set. Returns bytes written.

        The ranking columns (``n_nodes`` .. ``rank``) come from flash-ansr's ledger; ``fvu_val`` and
        the two recovery flags are computed by the adapter from every candidate's predictions. All
        are optional so a timing-tier store stays as lean as before; an offline re-sort needs them.
        """
        n = len(token_lists)
        if not (len(fvu) == len(log_prob) == n):
            raise ValueError("fvu / log_prob length must match token_lists")
        ranking_columns: dict[str, tuple[Sequence | None, Any]] = {
            "n_nodes": (n_nodes, np.int32), "n_constants": (n_constants, np.int32),
            "mdl": (mdl, np.float64), "score": (score, np.float64),
            "pareto_rank": (pareto_rank, np.int32), "rank": (rank, np.int32),
            "fvu_val": (fvu_val, np.float64),
            "recovery_fit": (recovery_fit, np.uint8), "recovery_val": (recovery_val, np.uint8),
            # flash-ansr's constant ladder: the re-spelling record of a variant row ('' otherwise) and
            # the row of the beam it was re-spelled from (-1 otherwise)
            "spelling": (spelling, np.str_), "parent": (parent, np.int32),
        }
        for name, (values, _) in ranking_columns.items():
            if values is not None and len(values) != n:
                raise ValueError(f"{name} length {len(values)} must match token_lists ({n})")

        # CSR-pack the ragged token streams as flat uint16 + int64 offsets (no padding).
        offsets = np.empty(n + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum([len(t) for t in token_lists], out=offsets[1:])
        tokens = np.empty(int(offsets[-1]), dtype=np.uint16)
        for i, t in enumerate(token_lists):
            tokens[offsets[i]:offsets[i + 1]] = np.asarray(t, dtype=np.uint16)

        cols: dict[str, np.ndarray] = {
            "tokens": tokens,
            "offsets": offsets,
            # float64, not float32: an FVU of ~1e-50 (reachable on the extreme-magnitude problems)
            # flushes to 0.0 in float32 and reads back as a PERFECT RECOVERY.
            "fvu": np.asarray(fvu, dtype=np.float64),
            "log_prob": np.asarray(log_prob, dtype=np.float64),
            "valid": (np.ones(n, np.uint8) if valid is None else np.asarray(valid, np.uint8)),
            "fit_status": (np.zeros(n, np.uint8) if fit_status is None else np.asarray(fit_status, np.uint8)),
        }
        if constants is not None:
            coff = np.empty(n + 1, dtype=np.int64)
            coff[0] = 0
            np.cumsum([len(c) for c in constants], out=coff[1:])
            cvals = np.empty(int(coff[-1]), dtype=np.float64)
            for i, c in enumerate(constants):
                cvals[coff[i]:coff[i + 1]] = np.asarray(c, dtype=np.float64)
            cols["const_vals"] = cvals
            cols["const_off"] = coff
        for name, (values, dtype) in ranking_columns.items():
            if values is not None:
                cols[name] = np.asarray(values, dtype=dtype)

        path = self.out_dir / f"problem_{problem_id:06d}.npz"
        # Atomic: write to a temp file then rename, so an interrupted write never leaves a truncated
        # .npz that the globbing reader would later choke on.
        tmp = path.with_suffix(".npz.tmp")
        with tmp.open("wb") as fh:
            # numpy's savez_compressed stub doesn't model **{name: array} unpacking (it types the
            # variadic as bool/ArrayLike); the call is correct at runtime.
            np.savez_compressed(fh, **cols)  # type: ignore[arg-type]
        tmp.replace(path)
        nbytes = path.stat().st_size
        pid = int(problem_id)
        self._index = [e for e in self._index if e["problem_id"] != pid]  # update-or-append (resume rewrite)
        self._index.append({"problem_id": pid, "n_candidates": int(n), "bytes": int(nbytes)})
        self._problem_ids.add(pid)
        # Refresh the (advisory) manifest periodically so one exists even if the run is killed before
        # close() -- there is no eval teardown hook. The reader globs the dir regardless, so this is
        # convenience, not correctness.
        if len(self._index) == 1 or len(self._index) % 64 == 0:
            self._write_manifest()
        return nbytes

    def _write_manifest(self) -> dict:
        """Write the advisory manifest (the reader globs the dir, so this never gates correctness).
        n_candidates may be None for problems inherited from a prior run (not re-read on init)."""
        index = sorted(self._index, key=lambda p: p["problem_id"])
        manifest = {
            "vocab_size": self.vocab_size,
            "run_meta": self.run_meta,
            "n_problems": len(index),
            "total_candidates": sum((p["n_candidates"] or 0) for p in index),
            "total_bytes": sum(p["bytes"] for p in index),
            "problems": index,
        }
        # The shards of one unit share this directory and each writes the manifest: the temp file carries the
        # writer's identity, so two writers never race on one name (a shared name lost a 20-hour shard to a
        # FileNotFoundError in the rename). The manifest is advisory, so a failed write is a warning, never
        # the end of the run.
        tmp = self._manifest_tmp()
        try:
            tmp.write_text(json.dumps(manifest, indent=0))
            tmp.replace(self.out_dir / "manifest.json")
        except OSError as e:
            warnings.warn(f"candidate store: manifest not refreshed ({e}); the reader globs the directory", RuntimeWarning)
            tmp.unlink(missing_ok=True)
        return manifest

    def _manifest_tmp(self) -> Path:
        """A temp name no other writer of this directory uses (process, writer, and a counter)."""
        self._manifest_writes = getattr(self, "_manifest_writes", 0) + 1
        return self.out_dir / f"manifest.json.{os.getpid()}-{id(self):x}-{self._manifest_writes}.tmp"

    def close(self) -> dict:
        """Write the final manifest and return summary stats (no candidate data held in RAM)."""
        return self._write_manifest()


class CandidateStoreReader:
    """Streaming reader: yields one problem's columns at a time (bounded memory)."""

    def __init__(self, out_dir: str | Path) -> None:
        self.out_dir = Path(out_dir)
        mpath = self.out_dir / "manifest.json"
        self.manifest = json.loads(mpath.read_text()) if mpath.exists() else None

    @property
    def mdl_unit(self) -> str:
        """The unit of the ``mdl`` column, as the manifest states it. A store without the statement predates it and
        holds flash-ansr's thousandths of a bit."""
        dialect = ((self.manifest or {}).get("run_meta") or {}).get("mdl_dialect") or {}
        return str(dialect.get("unit") or "milli-bits")

    def mdl_bits(self, block: dict) -> np.ndarray:
        """A problem's ``mdl`` column in bits, whatever unit the store was written in."""
        unit = self.mdl_unit
        if unit not in MDL_UNITS_IN_BITS:
            raise ValueError(f"{self.out_dir}: mdl in an unknown unit {unit!r}; known: {', '.join(MDL_UNITS_IN_BITS)}")
        return np.asarray(block["mdl"], dtype=np.float64) * MDL_UNITS_IN_BITS[unit]

    def problem_ids(self) -> list[int]:
        """Authoritative problem list = the .npz files on disk (NOT the manifest, which may be a stale
        resume slice). Sorted ascending."""
        ids = []
        for p in sorted(self.out_dir.glob("problem_*.npz")):
            stem = p.name[len("problem_"):-len(".npz")]
            if stem.isdigit():
                ids.append(int(stem))
        return sorted(ids)

    def __iter__(self) -> Iterator[dict]:
        for pid in self.problem_ids():
            with np.load(self.out_dir / f"problem_{pid:06d}.npz") as z:
                yield {k: z[k] for k in z.files}

    @staticmethod
    def candidate_tokens(block: dict, i: int) -> np.ndarray:
        """Slice the ``i``-th candidate's token ids out of a problem block.

        Parameters
        ----------
        block : dict
            One problem's columns, as yielded by iterating the reader (holds the flat ``tokens``
            array and its per-candidate ``offsets``).
        i : int
            Zero-based candidate index within the block.

        Returns
        -------
        np.ndarray
            The token ids of candidate ``i`` (the ``tokens[offsets[i]:offsets[i + 1]]`` slice).
        """
        off = block["offsets"]
        return block["tokens"][off[i]:off[i + 1]]


def _self_test() -> None:
    """Synthesize a realistic problem and verify compact size + round-trip (no GPU/data needed)."""
    import tempfile

    rng = np.random.default_rng(0)  # test-only; NOT a data seed
    n_cand = 50_000              # conservative c=1M unique-count placeholder
    vocab = 335                  # the byte-alphabet vocabulary; exercises the uint16 path
    lengths = np.clip(rng.normal(23.6, 4.0, n_cand).round().astype(int), 4, 35)
    token_lists = [rng.integers(0, vocab, L, dtype=np.uint16).tolist() for L in lengths]
    fvu = rng.random(n_cand).astype(np.float64)
    log_prob = (-rng.random(n_cand) * 50).astype(np.float64)
    constants = [rng.random(int(k)).tolist() for k in rng.integers(0, 3, n_cand)]

    with tempfile.TemporaryDirectory() as d:
        w = CandidateStoreWriter(d, vocab_size=vocab)
        nbytes = w.write_problem(0, token_lists, fvu.tolist(), log_prob.tolist(), constants=constants)
        man = w.close()
        per_cand = nbytes / n_cand
        print(f"n_candidates={n_cand:,}  mean_len={lengths.mean():.1f}")
        print(f"compressed bytes/candidate = {per_cand:.1f} B   (investigation target ~13-25 B gzip)")
        print(f"=> projected c=1M cell (2200 problems): {per_cand * n_cand * 2200 / 1e9:.1f} GB compressed "
              f"at this unique-count")

        # round-trip
        r = CandidateStoreReader(d)
        blk = next(iter(r))
        assert blk["fvu"].shape[0] == n_cand
        assert np.array_equal(CandidateStoreReader.candidate_tokens(blk, 7), np.asarray(token_lists[7], np.uint16))
        assert np.allclose(blk["fvu"], fvu) and np.allclose(blk["log_prob"], log_prob)
        print("round-trip OK (tokens + scalars match);  manifest total_candidates =", man["total_candidates"])


if __name__ == "__main__":
    _self_test()
