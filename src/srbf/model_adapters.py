"""Model adapter implementations for the evaluation engine."""
from __future__ import annotations

from pathlib import Path

import time
import warnings
import functools
import re
from contextlib import nullcontext
from typing import Any, Callable, Iterable, Mapping, TYPE_CHECKING

import numpy as np
from symbolic_data.token_ops import normalize_expression, normalize_skeleton
# sympy is imported lazily inside the two baseline adapters that use it (E2E, NeSymReS);
# it is an optional `[baselines]` extra, not a core runtime dependency.

from srbf.core import EvaluationModelAdapter, EvaluationResult, EvaluationSample
from srbf.spelling import engine_spelling
from srbf.variable_renaming import (
    E2E_FIRST_INDEX, NESYMRES_FIRST_INDEX, rename_variable_tokens, rename_variables_in_infix, skeleton_variable_names)
from srbf.candidate_store import MDL_UNIT, CandidateStoreWriter, milli_bits_to_bits
from srbf.metrics.numeric import fvu as _fvu

PySRRegressor: type[Any] | None  # pragma: no cover - assigned lazily
PySRRegressor = None

E2ERegressor: type[Any] | None  # pragma: no cover - assigned lazily
E2ERegressor = None

_torch_module: Any | None  # pragma: no cover - assigned lazily
_torch_module = None

try:  # pragma: no cover - optional dependency
    from nesymres.architectures.model import Model as _RuntimeNeSymResModel  # type: ignore
    _HAVE_NESYMRES = True
except Exception:  # pragma: no cover - optional dependency missing
    _RuntimeNeSymResModel = Any  # type: ignore
    _HAVE_NESYMRES = False

if TYPE_CHECKING:  # pragma: no cover - type checking only
    # flash-ansr is an optional install: the adapters and baselines built on it import it when they are built
    from flash_ansr.flash_ansr import FlashANSR
    from srbf.baselines import BruteForceModel, LampleChartonModel
    from nesymres.architectures.model import Model as NesymresModel  # type: ignore
else:
    NesymresModel = Any


def _baseline_ranking_config(model: Any) -> dict[str, Any] | None:
    """The refiner baselines rank with the three loose penalties; spell that as the weighted mode so
    every row's `ranking` column reads the same way. None when the model has none of them."""
    names = (("node_penalty", "n_nodes"), ("constants_penalty", "n_constants"),
             ("likelihood_penalty", "neg_log_prob"))
    if not any(getattr(model, attr, None) is not None for attr, _ in names):
        return None
    weights = {metric: float(getattr(model, attr)) for attr, metric in names
               if getattr(model, attr, None) is not None}
    return {"mode": "weighted", "weights": {k: v for k, v in weights.items() if v != 0.0}}


class FlashANSRAdapter(EvaluationModelAdapter):
    """Wrap the `FlashANSR` model with the evaluation adapter protocol."""

    def __init__(
        self,
        model: FlashANSR,
        *,
        device: str = "cpu",
        complexity: str | list[int | float] | int | float = "none",
        candidate_store_dir: str | None = None,
        seed: int | None = None,
    ) -> None:
        self.model = model
        self.device = device
        # A seed makes every fit reproducible (flash-ansr derives each candidate's restarts from it and the candidate);
        # None keeps fresh entropy per fit.
        self.seed = None if seed is None else int(seed)
        # Fail fast on an unknown mode: a bad string would otherwise only surface on the first problem,
        # AFTER the (slow) model load. Keep the accepted strings in sync with `_resolve_complexity`.
        if isinstance(complexity, str) and complexity not in ("none", "ground_truth"):
            raise ValueError(
                f"complexity string must be 'none' or 'ground_truth' (or pass an int/float/list); "
                f"got {complexity!r}"
            )
        self.complexity = complexity
        # Save-all-candidates (thorough-tier quality shards only): when set, every problem's FULL
        # candidate ledger is streamed to a compact columnar store. Off (None) -> zero overhead, so
        # timing runs are untouched. The writer is created lazily on first capture. See STANDARD_EVAL.md
        # Section 7 + item 5.
        self.candidate_store_dir = candidate_store_dir
        self._candidate_store: Any | None = None

    def get_simplipy_engine(self) -> Any:  # pragma: no cover - trivial accessor
        """Return the SimpliPy engine backing this adapter's model."""
        return self.model.simplipy_engine

    def ranking_config(self) -> dict[str, Any] | None:
        """The resolved candidate ranking in force (flash-ansr's ``RankingConfig.as_dict()``): what
        goes into ``__meta__`` and every per-sample row."""
        ranking = getattr(self.model, "ranking", None)
        as_dict = getattr(ranking, "as_dict", None)
        return dict(as_dict()) if callable(as_dict) else None

    def inference_precision(self) -> str | None:
        """The arithmetic the model's transformer runs in, ``'bf16'`` or ``'fp32'`` (flash-ansr >= 0.20; ``None``
        before, which ran fp32/TF32). Recorded beside the ranking: pools drawn in different precisions are
        different protocols and must not be mixed in one comparison."""
        return getattr(self.model, "precision", None)

    def prepare(self, *, data_source: Any | None = None) -> None:  # type: ignore[override]
        # Data-independent preparation, before the clock (docs/fairness.md): the weights were loaded when the adapter
        # was built; here the model moves to its device. srbf's warm-up problem, when the run asks for it, follows.
        self.model.to(self.device).eval()

        # Fail HERE, once, before the campaign starts -- not per problem inside _capture_ledger,
        # whose `except Exception: warnings.warn(...)` would turn a store that cannot represent
        # this vocabulary into an EMPTY candidate store for the whole run while every eval row
        # still reports success.
        if self.candidate_store_dir is not None:
            from srbf.candidate_store import CandidateStoreWriter
            vocab_size = len(self.model.tokenizer)
            probe = Path(self.candidate_store_dir)
            probe.mkdir(parents=True, exist_ok=True)
            # The probe's manifest is the FIRST one on disk; give it the run meta too, or a run
            # killed before the writer's first periodic manifest leaves a manifest without it.
            CandidateStoreWriter(probe, vocab_size=vocab_size, run_meta=self._store_run_meta()).close()

    def evaluate_sample(self, sample: EvaluationSample) -> EvaluationResult:
        """Serial fit + evaluate via the model's one public verb.

        ``FlashANSR.fit`` runs generation + constant refinement on one problem and returns a
        ``FitResult`` (the score-sorted candidates + the full classified candidate ledger), so this
        adapter is a THIN mapper: it evaluates the candidates it needs through the result.
        ``np.errstate`` restores the model's ``numpy_errors`` policy around the call."""
        record = sample.clone_metadata()
        record["ranking"] = self.ranking_config()
        record["inference_precision"] = self.inference_precision()
        # how many of the problem's input columns the model reads: flash-ansr keeps the first n_variables (the most its
        # encoder was trained on) and drops the rest; None where the model does not say
        x_support = np.asarray(sample.x_support)
        try:
            record["n_inputs_used"] = min(x_support.shape[1] if x_support.ndim == 2 else 1, int(self.model.n_variables))
        except (AttributeError, TypeError, ValueError):
            record["n_inputs_used"] = None

        y_fit = sample.y_support_noisy if sample.y_support_noisy is not None else sample.y_support
        complexity_value = self._resolve_complexity(record)
        variable_names = record.get("variable_names")
        x_val = sample.x_validation if sample.x_validation.shape[0] > 0 else None

        from flash_ansr.refine import ConvergenceError   # flash-ansr is installed wherever this adapter exists

        numpy_errors = getattr(self.model, "numpy_errors", None)
        fit_t0 = time.time()
        try:
            with np.errstate(all=numpy_errors) if numpy_errors is not None else nullcontext():
                result = self.model.fit(
                    sample.x_support, y_fit,
                    variable_names=variable_names if variable_names is not None else "auto",
                    complexity=complexity_value,
                    **({} if self.seed is None else {"seed": self.seed}),
                )
        except (ConvergenceError, OverflowError, TypeError, ValueError) as exc:
            record["error"] = str(exc)
            record["prediction_success"] = False
            return EvaluationResult(record)

        record["fit_time"] = time.time() - fit_t0
        record["generation_time"] = result.generation_time
        record["refinement_time"] = result.refinement_time

        # Full candidate ledger -> compact columnar store (save-all tier); off (None) => zero overhead. srbf's warm-up
        # problem (srbf.warmup) is no row of the run, and its ledger is not stored.
        if self.candidate_store_dir is not None and not record.get("warmup"):
            self._capture_ledger(record, result, sample)

        best = result.best
        if best is None:
            warnings.warn("Model produced no results. Filling nan.")
            record["error"] = "Model produced no results."
            record["prediction_success"] = False
            return EvaluationResult(record)

        record["prediction_success"] = True
        record["predicted_expression"] = best.expression_infix
        # Candidate.expression_prefix is the RAW substituted prefix; normalize it to match the stored
        # form (best.skeleton_prefix is already normalized by infer()).
        record["predicted_expression_prefix"] = normalize_expression(list(best.expression_prefix))
        record["predicted_skeleton_prefix"] = list(best.skeleton_prefix)
        record["predicted_constants"] = list(best.constants) if best.constants is not None else None
        record["predicted_score"] = best.score
        record["predicted_log_prob"] = best.log_prob
        # flash-ansr prices in thousandths of a bit; srbf states every description length in bits
        record["predicted_mdl"] = milli_bits_to_bits(best.mdl)
        record["predicted_n_nodes"] = best.n_nodes
        record["predicted_pareto_rank"] = best.pareto_rank
        # Provenance of the prediction (flash-ansr >= 0.16.1): how many predicted typed literals it kept
        # frozen, whether it is a thawed duplicate (the typed token indices it re-fitted) and the
        # constant ladder's re-spelling record. Without these a run cannot say where its rank-0
        # predictions come from.
        record["predicted_typed_frozen"] = int(getattr(best, "typed_frozen", 0) or 0)
        record["predicted_typed_thaw"] = getattr(best, "typed_thaw", None)
        record["predicted_spelling"] = getattr(best, "spelling", None)
        # Every candidate the model fitted, its constants substituted, for the run to judge and store
        # (srbf.candidates): the prefix speaks x1..xN by column, and the best is the prediction.
        record["candidate_expressions"] = [" ".join(map(str, c.expression_prefix)) for c in result.candidates]
        record["candidate_notation"] = "prefix"
        record["candidate_variables"] = [f"x{i + 1}" for i in range(np.asarray(sample.x_support).shape[1])]
        record["candidate_prediction"] = 0

        # The prediction's curves, evaluated through the result (a candidate carries no predictions):
        # the support set as fitted and the validation split when the sample has one.
        record["y_pred"] = np.asarray(result.predict(sample.x_support), dtype=float).copy()
        record["y_pred_val"] = (np.asarray(result.predict(x_val), dtype=float).copy()
                                if x_val is not None else np.empty_like(sample.y_validation))

        return EvaluationResult(record)

    # ------------------------------------------------------------------
    def _capture_ledger(self, record: dict[str, Any], result: Any, sample: EvaluationSample | None = None) -> None:
        """Stream this problem's FULL candidate ledger (from fit()) to the compact columnar store.

        The ledger is built by ``FlashANSR.fit`` (``result.ledger``: the generation pool U refined
        survivors, classified FIT_OK/FAILED/INVALID, with the ranking columns copied from the refined
        rows). Per-candidate validation FVU and recovery are added HERE by evaluating every fitted
        candidate through the result (``result.predict(X, rank)``) with the shared
        ``srbf.metrics.numeric`` definitions -- never a hand-rolled copy. Best-effort, keyed by the resume-stable
        ``eval_row_index`` the data source stamped on the sample; failures warn and are swallowed --
        candidate capture must never abort an eval row."""
        try:
            problem_id = record.get("eval_row_index")
            if problem_id is None:
                warnings.warn(
                    "candidate_store_dir is set but the sample carries no 'eval_row_index'; skipping "
                    "candidate capture for this problem (the data source must stamp it).",
                    RuntimeWarning,
                )
                return
            if self._candidate_store is None:
                assert self.candidate_store_dir is not None  # _capture_ledger only runs when set
                self._candidate_store = CandidateStoreWriter(
                    self.candidate_store_dir, vocab_size=len(self.model.tokenizer),
                    run_meta=self._store_run_meta(),
                )
            if self._candidate_store.has_problem(int(problem_id)):
                return  # already written (resume)
            led = result.ledger
            extra: dict[str, Any] = {}
            for col in ("n_nodes", "n_constants", "mdl", "score", "pareto_rank", "rank", "spelling", "parent"):
                values = getattr(led, col, None)
                if values is not None and len(values) == len(led):
                    # the ledger's mdl is flash-ansr's thousandths of a bit; the store holds bits (its mdl_dialect says so)
                    extra[col] = [milli_bits_to_bits(v) for v in values] if col == "mdl" else values
            result_index = getattr(led, "result_index", None)
            candidates = getattr(result, "candidates", None)
            if sample is not None and result_index is not None and candidates is not None and len(result_index) == len(led):
                from srbf.metrics.numeric import fvu as _fvu, is_perfect_fit as _perfect
                fvu_val = [float("nan")] * len(led)
                rec_fit = [0] * len(led)
                rec_val = [0] * len(led)
                has_val = bool(sample.y_validation.size) and sample.x_validation.shape[0] > 0
                for i, ri in enumerate(result_index):
                    if ri < 0:
                        continue
                    try:
                        y_fit_pred = np.asarray(result.predict(sample.x_support, rank=int(ri)), dtype=float)
                        rec_fit[i] = int(bool(_perfect(sample.y_support, y_fit_pred)))
                        if has_val:
                            yv = np.asarray(result.predict(sample.x_validation, rank=int(ri)), dtype=float)
                            fvu_val[i] = float(_fvu(sample.y_validation, yv))
                            rec_val[i] = int(bool(_perfect(sample.y_validation, yv)))
                    except Exception:  # noqa: BLE001 - one unevaluable candidate must not lose the ledger
                        continue
                extra.update(fvu_val=fvu_val, recovery_fit=rec_fit, recovery_val=rec_val)
            self._candidate_store.write_problem(
                int(problem_id), led.token_lists, led.fvu, led.log_prob,
                valid=led.valid, fit_status=led.fit_status, constants=led.constants, **extra,
            )
        except Exception as exc:  # noqa: BLE001 - capture is auxiliary; never break the eval row
            warnings.warn(f"Candidate-ledger capture failed for this problem: {exc}", RuntimeWarning)

    def _constant_ladder_config(self) -> dict[str, Any] | None:
        """The constant re-spelling settings the model refines under (flash-ansr ``constant_ladder``),
        or None when off -- a store reader must know whether ``spelling``/``parent`` rows can exist."""
        ladder = getattr(self.model, "constant_ladder", None)
        if ladder is None:
            return None
        to_dict = getattr(ladder, "to_dict", None)
        return dict(to_dict()) if callable(to_dict) else dict(ladder)

    def _store_run_meta(self) -> dict[str, Any]:
        """What a later reader of the candidate store needs once per run: the ranking that produced
        `score`/`rank`, and the dialect `mdl` was priced in (mu moves up to 1.8x between dialects, so a
        bare number is unusable later) and its unit, bits (stores written before said milli-bits;
        ``CandidateStoreReader.mdl_bits`` reads either)."""
        meta: dict[str, Any] = {"ranking": self.ranking_config(),
                                "inference_precision": self.inference_precision(),
                                "constant_ladder": self._constant_ladder_config(),
                                "mdl_dialect": {"certified": True, "mode": "f64", "canon": "default", "unit": MDL_UNIT}}
        try:
            import simplipy
            meta["simplipy"] = simplipy.__version__
        except Exception:  # pragma: no cover - version is advisory
            pass
        engine = getattr(self.model, "simplipy_engine", None)
        for attr in ("name", "artifact", "artifact_name"):
            if getattr(engine, attr, None):
                meta["simplipy_engine"] = str(getattr(engine, attr))
                break
        return meta

    # ------------------------------------------------------------------

    def _resolve_complexity(self, metadata: dict[str, Any]) -> int | float | None:
        mode = self.complexity
        if isinstance(mode, (int, float)):
            return mode
        if isinstance(mode, list):
            return mode[0] if mode else None
        if mode == "none":
            return None
        if mode == "ground_truth":
            return metadata.get("complexity")
        raise NotImplementedError(f"Unsupported complexity configuration: {mode}")


class OracleAdapter(EvaluationModelAdapter):
    """The oracle (:mod:`srbf.oracle`): each problem's ground truth with its constants refitted.

    The ground truth is the one thing the adapter reads that no method is given. ``refine`` holds the refinement
    settings (flash-ansr's ``RefineConfig``), ``ranking`` the ranking that picks the answer among the fitted spellings,
    ``seed`` fixes every fit's starting values (None: fresh entropy per fit). No model is loaded: the engine is the
    adapter's whole state.
    """

    def __init__(self, simplipy_engine: Any, *, refine: Any, ranking: Any, seed: int | None = None) -> None:
        self.simplipy_engine = simplipy_engine
        self.refine = refine
        self.ranking = ranking
        self.seed = None if seed is None else int(seed)

    def get_simplipy_engine(self) -> Any:
        """Return the SimpliPy engine the oracle reads, fits and prices the ground truth with."""
        return self.simplipy_engine

    def ranking_config(self) -> dict[str, Any] | None:
        """The resolved ranking in force, as ``__meta__`` and every row record it."""
        return dict(self.ranking.as_dict())

    def prepare(self, *, data_source: Any | None = None) -> None:  # noqa: ARG002
        return None

    def evaluate_sample(self, sample: EvaluationSample) -> EvaluationResult:
        from srbf.oracle import refit_formula

        record = sample.clone_metadata()
        record["ranking"] = self.ranking_config()
        expression = record.get("expression")
        if not expression:
            record["error"] = "The oracle needs the problem's ground truth, and this problem has none."
            record["prediction_success"] = False
            return EvaluationResult(record)
        y_fit = sample.y_support_noisy if sample.y_support_noisy is not None else sample.y_support
        fit_t0 = time.time()
        try:
            fit = refit_formula(list(expression), sample.x_support, y_fit, engine=self.simplipy_engine,
                                refine=self.refine, ranking=self.ranking, seed=self.seed,
                                variable_names=record.get("variable_names"))
        except (OverflowError, TypeError, ValueError) as exc:
            record["error"] = str(exc)
            record["prediction_success"] = False
            return EvaluationResult(record)
        record["fit_time"] = time.time() - fit_t0
        return EvaluationResult(self.answer(record, sample, fit))

    @staticmethod
    def answer(record: dict[str, Any], sample: EvaluationSample, fit: Any) -> dict[str, Any]:
        """``record`` (the sample's metadata) with the answer of ``fit`` (an :class:`srbf.oracle.OracleFit` on
        ``sample``) and its candidates, as a run stores them; returns ``record``."""
        record["refinement_time"] = fit.refinement_time
        best = fit.best
        if best is None:
            record["error"] = f"The oracle fitted no candidate: {fit.reason}."
            record["prediction_success"] = False
            return record

        record["prediction_success"] = True
        record["predicted_expression"] = best.infix
        record["predicted_expression_prefix"] = normalize_expression(list(best.prefix))
        record["predicted_skeleton_prefix"] = list(best.skeleton)
        record["predicted_constants"] = list(best.constants)
        record["predicted_score"] = best.score
        record["predicted_mdl"] = best.mdl
        record["predicted_n_nodes"] = best.n_nodes
        record["predicted_pareto_rank"] = best.pareto_rank
        record["predicted_typed_frozen"] = best.typed_frozen
        record["predicted_typed_thaw"] = best.typed_thaw
        record["predicted_spelling"] = best.spelling
        # every spelling the oracle fitted, its constants substituted, for the run to judge and store (srbf.candidates)
        record["candidate_expressions"] = [" ".join(c.prefix) for c in fit.candidates]
        record["candidate_notation"] = "prefix"
        record["candidate_variables"] = [f"x{i + 1}" for i in range(np.asarray(sample.x_support).shape[1])]
        record["candidate_prediction"] = 0

        x_val = sample.x_validation if sample.x_validation.shape[0] > 0 else None
        record["y_pred"] = best.predict(sample.x_support).copy()
        record["y_pred_val"] = best.predict(x_val).copy() if x_val is not None else np.empty_like(sample.y_validation)
        return record


def _evaluate_refiner_baseline(model: Any, sample: EvaluationSample) -> EvaluationResult:
    """Shared evaluation logic for refiner-backed baseline models."""

    record = sample.clone_metadata()
    record["ranking"] = _baseline_ranking_config(model)

    y_fit = sample.y_support_noisy if sample.y_support_noisy is not None else sample.y_support

    fit_time_start = time.time()
    try:
        model.fit(sample.x_support, y_fit)
        record["fit_time"] = time.time() - fit_time_start
        record["prediction_success"] = True
    except Exception as exc:  # pragma: no cover - baseline errors vary
        record["error"] = str(exc)
        record["prediction_success"] = False
        return EvaluationResult(record)

    if not getattr(model, "_results", None):
        record["error"] = "Model produced no results."
        record["prediction_success"] = False
        return EvaluationResult(record)

    try:
        y_pred = model.predict(sample.x_support, nth_best=0)
        if sample.x_validation.size:
            y_pred_val = model.predict(sample.x_validation, nth_best=0)
        else:
            y_pred_val = np.empty_like(sample.y_validation)
        record["y_pred"] = np.asarray(y_pred).copy()
        record["y_pred_val"] = np.asarray(y_pred_val).copy()
    except Exception as exc:  # pragma: no cover - baseline errors vary
        record["error"] = str(exc)
        record["prediction_success"] = False
        return EvaluationResult(record)

    try:
        # constants at full precision: the recorded answer evaluates to y_pred, as its candidate below does
        predicted_expression = model.get_expression(nth_best=0, return_prefix=False, precision=None)
        predicted_prefix = model.get_expression(nth_best=0, return_prefix=True, precision=None)
        record["predicted_expression"] = predicted_expression
        record["predicted_expression_prefix"] = normalize_expression(predicted_prefix)
        record["predicted_skeleton_prefix"] = normalize_skeleton(predicted_prefix)
    except Exception as exc:  # pragma: no cover - parse errors vary
        record["error"] = f"Failed to extract expression: {exc}"
        record["prediction_success"] = False
        return EvaluationResult(record)

    # Every expression the baseline fitted, its constants at full precision, for the run to judge and store
    # (srbf.candidates); the best is the prediction. Without them the run falls back to the prediction alone.
    try:
        record["candidate_expressions"] = [
            " ".join(map(str, model.get_expression(nth_best=k, return_prefix=True, precision=None)))
            for k in range(len(model._results))]
        record["candidate_notation"] = "prefix"
        record["candidate_prediction"] = 0
    except Exception:  # noqa: BLE001 - the candidates are auxiliary to the answer recorded above
        for key in ("candidate_expressions", "candidate_notation", "candidate_prediction"):
            record.pop(key, None)

    best_result = model._results[0]
    fits = best_result.get("fits")
    if fits:
        constants = np.asarray(fits[0][0]).tolist() if len(fits[0]) > 0 else None
        record["predicted_constants"] = constants
    record["predicted_score"] = best_result.get("score")
    record["predicted_log_prob"] = best_result.get("log_prob")

    return EvaluationResult(record)


class LampleChartonAdapter(EvaluationModelAdapter):
    """Adapter for the sampling-only `LampleChartonModel` baseline."""

    def __init__(self, model: LampleChartonModel) -> None:
        self.model = model

    def get_simplipy_engine(self) -> Any:  # pragma: no cover - trivial accessor
        """Return the SimpliPy engine backing this adapter's model."""
        return self.model.simplipy_engine

    def prepare(self, *, data_source: Any | None = None) -> None:  # noqa: ARG002
        return None

    def evaluate_sample(self, sample: EvaluationSample) -> EvaluationResult:
        return _evaluate_refiner_baseline(self.model, sample)


class BruteForceAdapter(EvaluationModelAdapter):
    """Adapter for the exhaustive `BruteForceModel` baseline."""

    def __init__(self, model: BruteForceModel) -> None:
        self.model = model

    def get_simplipy_engine(self) -> Any:  # pragma: no cover - trivial accessor
        """Return the SimpliPy engine backing this adapter's model."""
        return self.model.simplipy_engine

    def prepare(self, *, data_source: Any | None = None) -> None:  # noqa: ARG002
        return None

    def evaluate_sample(self, sample: EvaluationSample) -> EvaluationResult:
        return _evaluate_refiner_baseline(self.model, sample)


__all__ = [
    "FlashANSRAdapter",
    "E2EAdapter",
    "NeSymReSAdapter",
    "LampleChartonAdapter",
    "BruteForceAdapter",
]


class E2EAdapter(EvaluationModelAdapter):
    """Adapter for the End-to-end symbolic regression (E2E) baseline."""

    def __init__(
        self,
        *,
        model_path: str,
        simplipy_engine: Any,
        device: str = "cpu",
        candidates_per_bag: int = 1,
        max_input_points: int = 200,
        max_number_bags: int = 10,
        n_trees_to_refine: int = 10,
        rescale: bool = True,
        max_generated_output_len: int = 200,
        debug: bool = False,
    ) -> None:
        self.model_path = model_path
        self.simplipy_engine = simplipy_engine
        self.device = device
        self.candidates_per_bag = candidates_per_bag
        self.max_input_points = max_input_points
        self.max_number_bags = max_number_bags
        self.n_trees_to_refine = n_trees_to_refine
        self.rescale = rescale
        self.max_generated_output_len = max_generated_output_len
        self.debug = debug

        self._estimator: Any | None = None

    def get_simplipy_engine(self) -> Any:  # pragma: no cover - trivial accessor
        """Return this adapter's SimpliPy engine."""
        return self.simplipy_engine

    def prepare(self, *, data_source: Any | None = None) -> None:  # type: ignore[override]
        torch_mod = _require_torch()
        Estimator = _require_e2e_regressor()

        # Allowlist E2E classes for safe deserialization on torch>=2.6.
        add_safe_globals = getattr(torch_mod.serialization, "add_safe_globals", None)
        if add_safe_globals is not None:
            try:  # pragma: no cover - depends on optional dependency
                from symbolicregression.model.model_wrapper import ModelWrapper  # type: ignore
                from symbolicregression.model.embedders import LinearPointEmbedder  # type: ignore

                add_safe_globals([ModelWrapper, LinearPointEmbedder])
            except Exception:
                pass

        try:
            model = torch_mod.load(self.model_path, map_location=torch_mod.device(self.device))
        except Exception as exc:  # pragma: no cover - defensive retry
            if "Weights only load failed" not in str(exc):
                raise
            model = torch_mod.load(
                self.model_path,
                map_location=torch_mod.device(self.device),
                weights_only=False,
            )
        try:
            model.to(self.device)
        except Exception:  # pragma: no cover - defensive guard
            pass

        if hasattr(model, "beam_size"):
            model.beam_size = self.candidates_per_bag
        elif hasattr(model, "module") and hasattr(model.module, "beam_size"):
            model.module.beam_size = self.candidates_per_bag

        # Allow overriding generation length to keep chunking stable for large beam sizes.
        if hasattr(model, "max_generated_output_len"):
            model.max_generated_output_len = self.max_generated_output_len
        elif hasattr(model, "module") and hasattr(model.module, "max_generated_output_len"):
            model.module.max_generated_output_len = self.max_generated_output_len

        self._estimator = Estimator(
            model=model,
            max_input_points=self.max_input_points,
            max_number_bags=self.max_number_bags,
            n_trees_to_refine=self.n_trees_to_refine,
            rescale=self.rescale,
        )

    def evaluate_sample(self, sample: EvaluationSample) -> EvaluationResult:
        if self._estimator is None:
            raise RuntimeError("E2EAdapter.prepare must be called before evaluation")

        record = sample.clone_metadata()
        record["ranking"] = _baseline_ranking_config(self._estimator)

        X_support = sample.x_support.copy()
        X_val = sample.x_validation.copy()
        y_support = (sample.y_support_noisy if sample.y_support_noisy is not None else sample.y_support).copy()

        fit_time_start = time.time()
        try:
            self._estimator.fit(X_support, y_support, verbose=False)
            record["fit_time"] = time.time() - fit_time_start
            record["prediction_success"] = True
        except Exception as exc:  # pragma: no cover - upstream exceptions vary
            record["error"] = str(exc)
            record["prediction_success"] = False
            return EvaluationResult(record)

        try:
            y_pred = self._estimator.predict(X_support)
            y_pred_val = self._estimator.predict(X_val) if X_val.size else np.empty_like(sample.y_validation)
        except Exception as exc:  # pragma: no cover - defensive guard
            record["error"] = str(exc)
            record["prediction_success"] = False
            return EvaluationResult(record)

        if y_pred is None:
            record["error"] = "E2E returned no predictions"
            record["prediction_success"] = False
            return EvaluationResult(record)

        if y_pred_val is None:
            y_pred_val = np.empty_like(sample.y_validation)

        record["y_pred"] = np.asarray(y_pred).reshape(-1, 1)
        record["y_pred_val"] = np.asarray(y_pred_val).reshape(-1, 1)

        try:
            tree_info = self._estimator.retrieve_tree(with_infos=True)
            if isinstance(tree_info, list):
                tree_info = tree_info[0] if tree_info else None
            predicted_tree = None
            if isinstance(tree_info, Mapping):
                predicted_tree = tree_info.get("relabed_predicted_tree") or tree_info.get("predicted_tree")
            if predicted_tree is None:
                raise ValueError("E2E returned no tree")

            predicted_expression_raw = str(predicted_tree.infix())
            canonical_infix = _canonicalize_e2e_infix(predicted_expression_raw)
            try:
                import sympy as sp  # lazy: only the E2E baseline adapter needs sympy
                sympy_expr = sp.parse_expr(canonical_infix)
                predicted_expression = str(sympy_expr)
            except Exception:
                predicted_expression = canonical_infix

            # Normalize function casing for simplipy compatibility.
            predicted_expression = re.sub(r"\bAbs\b", "abs", predicted_expression)

            if self.debug:
                print("[E2EAdapter][debug] raw infix:", predicted_expression_raw, flush=True)
                print("[E2EAdapter][debug] canonical infix:", canonical_infix, flush=True)
                print("[E2EAdapter][debug] sympy infix:", predicted_expression, flush=True)

            # E2E spells the columns it was handed x_0, x_1, ...; the ground truth spells the same
            # columns x1, x2, ... , so both the stored expression and its prefix are mapped back.
            names = skeleton_variable_names(record.get("variables") or record.get("variable_names"))
            predicted_expression = rename_variables_in_infix(predicted_expression, names, first_index=E2E_FIRST_INDEX)
            record["predicted_expression"] = predicted_expression
            predicted_prefix = self.simplipy_engine.read_infix(predicted_expression)  # engine grammar, not the raw reader tokens
            predicted_prefix = rename_variable_tokens(predicted_prefix, names, first_index=E2E_FIRST_INDEX)
            predicted_prefix = engine_spelling(predicted_prefix, self.simplipy_engine.operator_arity)   # sqrt -> rootn(u, 2)
            record["predicted_expression_prefix"] = normalize_expression(predicted_prefix)
            record["predicted_skeleton_prefix"] = normalize_skeleton(predicted_prefix)

            if self.debug:
                print("[E2EAdapter][debug] prefix:", predicted_prefix, flush=True)
                print("[E2EAdapter][debug] skeleton:", record["predicted_skeleton_prefix"], flush=True)
        except Exception as exc:  # pragma: no cover - parse errors vary
            record["error"] = f"Failed to parse E2E expression: {exc}"
            record["prediction_success"] = False
            return EvaluationResult(record)

        return EvaluationResult(record)


class NeSymReSAdapter(EvaluationModelAdapter):
    """Adapter for NeSymReS models using the generic evaluation engine."""

    def __init__(
        self,
        model: NesymresModel,
        fitfunc: Callable[[np.ndarray, np.ndarray], dict[str, Any]],
        simplipy_engine: Any,
        *,
        device: str = "cpu",
        beam_width: int | None = None,
        remove_padding: bool = False,
        debug: bool = False,
    ) -> None:
        if not _HAVE_NESYMRES:  # pragma: no cover - defensive guard
            raise ImportError("The 'nesymres' package is required for NeSymReSAdapter")
        self.model = model
        self.fitfunc = fitfunc
        self.simplipy_engine = simplipy_engine
        self.device = device
        self.beam_width = beam_width
        # accepted, ignored: which columns the ground truth uses is part of the solution, so the method is handed every column
        self.remove_padding = False
        self.debug = debug
        self._fit_cfg_params: Any | None = None
        self._max_variables: int | None = None
        self._warned_feature_mismatch = False

    def get_simplipy_engine(self) -> Any:  # pragma: no cover - trivial accessor
        """Return this adapter's SimpliPy engine."""
        return self.simplipy_engine

    def prepare(self, *, data_source: Any | None = None) -> None:  # type: ignore[override]
        self.model.to(self.device).eval()
        cfg_params = _extract_cfg_params(self.fitfunc)
        self._fit_cfg_params = cfg_params
        if cfg_params is not None:
            total_vars = getattr(cfg_params, "total_variables", None)
            if isinstance(total_vars, Iterable):
                try:
                    self._max_variables = len(list(total_vars))
                except TypeError:  # pragma: no cover - defensive
                    self._max_variables = None
            if self.beam_width is not None and hasattr(cfg_params, "beam_size"):
                cfg_params.beam_size = self.beam_width

    def evaluate_sample(self, sample: EvaluationSample) -> EvaluationResult:
        record = sample.clone_metadata()
        record["ranking"] = _baseline_ranking_config(self.model)

        X_support = sample.x_support.copy()
        X_validation = sample.x_validation.copy()

        X_support = self._prepare_inputs(X_support)
        X_validation = self._prepare_inputs(X_validation)
        y_fit = (sample.y_support_noisy if sample.y_support_noisy is not None else sample.y_support).reshape(-1)

        fit_time_start = time.time()
        try:
            nesymres_output = self.fitfunc(X_support, y_fit)
            record["fit_time"] = time.time() - fit_time_start
            record["prediction_success"] = True
        except Exception as exc:  # pragma: no cover - upstream exceptions vary
            record["error"] = str(exc)
            record["prediction_success"] = False
            return EvaluationResult(record)

        predicted_expr = _extract_first_prediction(
            nesymres_output,
            preferred_key="best_bfgs_preds",
            fallback_key="best_preds",
        )
        if predicted_expr is None:
            record["error"] = "NeSymReS returned no expression"
            record["prediction_success"] = False
            return EvaluationResult(record)

        try:
            # NeSymReS spells the columns it was handed x_1, x_2, ...; the ground truth spells the
            # same columns x1, x2, ... , so both the stored expression and its prefix are mapped back.
            names = skeleton_variable_names(record.get("variables") or record.get("variable_names"))
            predicted_expression = rename_variables_in_infix(str(predicted_expr), names, first_index=NESYMRES_FIRST_INDEX)
            record["predicted_expression"] = predicted_expression
            predicted_prefix = self.simplipy_engine.read_infix(predicted_expression)  # engine grammar, not the raw reader tokens
            predicted_prefix = rename_variable_tokens(predicted_prefix, names, first_index=NESYMRES_FIRST_INDEX)
            predicted_prefix = engine_spelling(predicted_prefix, self.simplipy_engine.operator_arity)   # Abs -> abs, sqrt -> rootn(u, 2)
            record["predicted_expression_prefix"] = normalize_expression(predicted_prefix)
            record["predicted_skeleton_prefix"] = normalize_skeleton(predicted_prefix)
        except Exception as exc:  # pragma: no cover - parse errors
            record["error"] = f"Failed to parse NeSymReS expression: {exc}"
            record["prediction_success"] = False
            return EvaluationResult(record)

        predicted_constants = _extract_first_prediction(
            nesymres_output,
            preferred_key="best_bfgs_consts",
            fallback_key="best_consts",
        )
        if predicted_constants is not None:
            record["predicted_constants"] = _convert_constants(predicted_constants)

        try:
            y_pred, y_pred_val = _evaluate_symbolic_expression(
                predicted_expr,
                X_support,
                X_validation,
            )
            record["y_pred"] = y_pred
            record["y_pred_val"] = y_pred_val

            support_targets = sample.y_support_noisy if sample.y_support_noisy is not None else sample.y_support
            support_fvu = _compute_fvu_from_predictions(support_targets, y_pred)
            record["support_fvu"] = support_fvu

            validation_targets = (
                sample.y_validation_noisy if sample.y_validation_noisy is not None else sample.y_validation
            )
            validation_fvu: float | None = None
            if validation_targets.size and y_pred_val.size:
                validation_fvu = _compute_fvu_from_predictions(validation_targets, y_pred_val)
                record["validation_fvu"] = validation_fvu

            if self.debug:
                _print_fvu_summary(support_fvu, validation_fvu)
        except Exception as exc:  # pragma: no cover - evaluation errors
            record["error"] = f"Failed to evaluate NeSymReS expression: {exc}"
            record["prediction_success"] = False

        return EvaluationResult(record)

    def _prepare_inputs(self, array: np.ndarray) -> np.ndarray:
        if not isinstance(array, np.ndarray) or self._max_variables is None:
            return array
        n_features = array.shape[1]
        if n_features == self._max_variables:
            return array
        if n_features > self._max_variables:
            if not self._warned_feature_mismatch:
                warnings.warn(
                    (
                        "NeSymReS checkpoint supports only %d variables; "
                        "truncating inputs from %d features."
                    )
                    % (self._max_variables, n_features),
                    RuntimeWarning,
                )
                self._warned_feature_mismatch = True
            return array[:, : self._max_variables].copy()
        pad_width = self._max_variables - n_features
        pad = np.zeros((array.shape[0], pad_width), dtype=array.dtype)
        return np.concatenate([array, pad], axis=1)


# ---------------------------------------------------------------------------
# Helper utilities

def _extract_cfg_params(fitfunc: Any) -> Any:
    if hasattr(fitfunc, "cfg_params"):
        return fitfunc.cfg_params
    if isinstance(fitfunc, functools.partial):  # type: ignore[name-defined]
        keywords = fitfunc.keywords or {}
        return keywords.get("cfg_params")
    return None


def _convert_constants(constants: Any) -> list[float] | Any:
    if isinstance(constants, np.ndarray):
        return constants.tolist()
    if isinstance(constants, (list, tuple)):
        return list(constants)
    return constants


def _evaluate_symbolic_expression(predicted_expr: Any, X_support: np.ndarray, X_val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from sympy import lambdify  # lazy: only the NeSymReS baseline adapter needs sympy
    var_symbols = [f"x_{idx + 1}" for idx in range(X_support.shape[1])]
    evaluate_expression = lambdify(var_symbols, predicted_expr, "numpy")
    y_pred = np.asarray(evaluate_expression(*X_support.T), dtype=float).reshape(-1, 1)
    if X_val.size > 0:
        y_pred_val = np.asarray(evaluate_expression(*X_val.T), dtype=float).reshape(-1, 1)
    else:
        y_pred_val = np.empty((0, 1), dtype=float)
    return y_pred, y_pred_val


def _extract_first_prediction(
    output: Mapping[str, Any] | None,
    *,
    preferred_key: str,
    fallback_key: str | None = None,
) -> Any:
    if not isinstance(output, Mapping):
        return None
    candidate = _first_non_none(output.get(preferred_key))
    if candidate is not None:
        return candidate
    if fallback_key is not None:
        return _first_non_none(output.get(fallback_key))
    return None


def _first_non_none(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        for item in value:
            if item is not None:
                return item
        return None
    return value


def _require_torch() -> Any:
    global _torch_module
    if _torch_module is not None:
        return _torch_module
    try:  # pragma: no cover - optional dependency
        import torch as _torch  # type: ignore
    except Exception as exc:  # pragma: no cover - import guard
        raise ImportError("PyTorch is required for the E2E adapter") from exc
    _torch_module = _torch
    return _torch_module


def _require_e2e_regressor() -> type[Any]:
    global E2ERegressor
    if E2ERegressor is not None:
        return E2ERegressor
    try:  # pragma: no cover - optional dependency
        from symbolicregression.model.sklearn_wrapper import SymbolicTransformerRegressor as _E2ERegressor  # type: ignore
    except Exception as exc:  # pragma: no cover - import guard
        raise ImportError(
            "symbolicregression is not installed; install the E2E dependencies to use the E2E adapter",
        ) from exc
    E2ERegressor = _E2ERegressor
    return E2ERegressor


class FlashANSRHybridAdapter(EvaluationModelAdapter):
    """Flash-ANSR seeding PySR: the method is flash-ansr's ``flash_ansr.hybrid.HybridRegressor`` (Flash-ANSR draws and
    fits candidates, its best seed PySR, PySR's hall of fame joins the pool, Flash-ANSR's ranking picks); this adapter
    hands it each problem's arrays through its evaluation path (``solve``) and records the answer the way every
    adapter does."""

    def __init__(self, flash: FlashANSRAdapter, regressor: Any) -> None:
        self.flash = flash
        self.regressor = regressor

    def get_simplipy_engine(self) -> Any:
        return self.flash.get_simplipy_engine()

    def ranking_config(self) -> dict[str, Any] | None:
        return self.flash.ranking_config()

    def inference_precision(self) -> str | None:
        return self.flash.inference_precision()

    def prepare(self, *, data_source: Any | None = None) -> None:  # type: ignore[override]
        self.flash.prepare(data_source=data_source)
        self.regressor.prepare()

    def evaluate_sample(self, sample: EvaluationSample) -> EvaluationResult:
        record = sample.clone_metadata()
        record["ranking"] = self.ranking_config()
        record["inference_precision"] = self.inference_precision()
        y_fit = sample.y_support_noisy if sample.y_support_noisy is not None else sample.y_support
        y_val = sample.y_validation_noisy if sample.y_validation_noisy is not None else sample.y_validation
        variables = list(record.get("variables") or record.get("variable_names") or [])
        problem_id = record.get("eval_row_index")
        try:
            result = self.regressor.solve(
                sample.x_support, y_fit, X_val=sample.x_validation, variables=variables or None,
                problem_id=None if problem_id is None else int(problem_id),
                complexity=self.flash._resolve_complexity(dict(record)))
        except Exception as exc:  # noqa: BLE001 - the method's failure is the row's error, never the run's
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["prediction_success"] = False
            return EvaluationResult(record)
        record.update(result)
        # the FVU columns every adapter records, from the method's own curves
        y_pred = record.get("y_pred")
        y_sup = np.asarray(y_fit, dtype=float).reshape(-1, 1)
        if y_pred is not None and np.asarray(y_pred).shape[0] == y_sup.shape[0]:
            record["support_fvu"] = _compute_fvu_from_predictions(y_sup, np.asarray(y_pred, dtype=float))
        y_pred_val = record.get("y_pred_val")
        y_v = np.asarray(y_val, dtype=float).reshape(-1, 1) if y_val is not None else np.empty((0, 1))
        if y_v.size and y_pred_val is not None and np.asarray(y_pred_val).shape[0] == y_v.shape[0]:
            record["validation_fvu"] = _compute_fvu_from_predictions(y_v, np.asarray(y_pred_val, dtype=float))
        return EvaluationResult(record)


def _compute_fvu_from_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """The FVU an adapter records next to its prediction: srbf's own metric (srbf.metrics.fvu), NaN without points."""
    y_true_arr = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred_arr = np.asarray(y_pred, dtype=float).reshape(-1)
    if y_true_arr.size == 0 or y_pred_arr.size == 0:
        return float("nan")
    return float(_fvu(y_true_arr, y_pred_arr))


def _print_fvu_summary(support_fvu: float, validation_fvu: float | None) -> None:
    support_str = _format_fvu_value(support_fvu)
    message = f"[NeSymReSAdapter] support FVU={support_str}"
    if validation_fvu is not None:
        message = f"{message} | validation FVU={_format_fvu_value(validation_fvu)}"
    print(message, flush=True)


def _format_fvu_value(value: float) -> str:
    if np.isnan(value):
        return "nan"
    if np.isposinf(value):  # pragma: no cover - defensive
        return "+inf"
    if np.isneginf(value):  # pragma: no cover - defensive
        return "-inf"
    return f"{value:.6g}"


def _canonicalize_e2e_infix(expr: str) -> str:
    """Map E2E operator tokens to standard infix symbols before SymPy parsing."""
    replacements = {
        "add": "+",
        "sub": "-",
        "mul": "*",
        "pow": "**",
        "inv": "1/",
    }
    # Tokenize on whitespace and parentheses to avoid touching identifiers like "mulx_0".
    spaced = re.sub(r"([()])", r" \1 ", expr)
    tokens = spaced.split()
    mapped = [replacements.get(tok, tok) for tok in tokens]
    return " ".join(mapped)
