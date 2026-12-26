"""Model adapter implementations for the evaluation engine."""
from __future__ import annotations


import os
import time
import traceback
import warnings
import functools
import re
from typing import Any, Callable, Iterable, Mapping, Sequence, TYPE_CHECKING

import numpy as np
from symbolic_data.token_ops import normalize_expression, normalize_skeleton
# sympy is imported lazily inside the baseline adapter that uses it (NeSymReS);
# it is an optional `[baselines]` extra, not a core runtime dependency.

from srbf.core import EvaluationModelAdapter, EvaluationResult, EvaluationSample
from srbf.spelling import engine_spelling, written_arity
from srbf.variable_renaming import (
    E2E_FIRST_INDEX, NESYMRES_FIRST_INDEX, rename_variable_tokens, rename_variables_in_infix, skeleton_variable_names)
from srbf.metrics.numeric import fvu as _fvu, target_has_no_variance
from srbf.model_pins import DEFAULT_PINS, check_model, resolve_pin

PySRRegressor: type[Any] | None  # pragma: no cover - assigned lazily
PySRRegressor = None

E2ERegressor: type[Any] | None  # pragma: no cover - assigned lazily
E2ERegressor = None

#: The environment variables from which torch takes how it allocates GPU memory.
ALLOCATOR_VARIABLES = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")

#: The tokens E2E decodes at once: it takes as many bags together as fit into them, candidates times longest formula
#: (``ModelWrapper.forward`` in symbolicregression/model/model_wrapper.py), and with none fitting every fit fails.
E2E_DECODED_TOKENS = 100_000

_torch_module: Any | None  # pragma: no cover - assigned lazily
_torch_module = None

try:  # pragma: no cover - optional dependency
    from nesymres.architectures.model import Model as _RuntimeNeSymResModel  # type: ignore
    _HAVE_NESYMRES = True
except Exception:  # pragma: no cover - optional dependency missing
    _RuntimeNeSymResModel = Any  # type: ignore
    _HAVE_NESYMRES = False

if TYPE_CHECKING:  # pragma: no cover - type checking only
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


class OracleAdapter(EvaluationModelAdapter):
    """The oracle (:mod:`srbf.oracle`): each problem's ground truth with its constants refitted.

    The ground truth is the one thing the adapter reads that no method is given. ``refine`` holds the refinement
    settings (:class:`srbf.fit.RefineConfig`), ``ranking`` the ranking that picks the answer among the fitted spellings
    (the two-part code, :data:`srbf.oracle.TWO_PART`), ``seed`` fixes every fit's starting values (None: fresh entropy
    per fit). No model is loaded: the engine is the adapter's whole state.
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
        from srbf.oracle import two_part_ranking

        return two_part_ranking(self.ranking)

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
        fit_t0 = time.perf_counter()
        try:
            fit = refit_formula(list(expression), sample.x_support, y_fit, engine=self.simplipy_engine,
                                refine=self.refine, ranking=self.ranking, seed=self.seed,
                                variable_names=record.get("variable_names"))
        except (OverflowError, TypeError, ValueError) as exc:
            record["error"] = str(exc)
            record["error_detail"] = traceback.format_exc()
            record["prediction_success"] = False
            return EvaluationResult(record)
        record["fit_time"] = time.perf_counter() - fit_t0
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
    # the model reads as many columns as its skeleton pool has variables: the first ones, the rest left out
    width = getattr(model, "n_variables", None)
    n_columns = sample.x_support.shape[1] if np.ndim(sample.x_support) == 2 else 1
    if width is not None and n_columns > int(width):
        record["inputs_used"] = list(range(int(width)))

    fit_time_start = time.perf_counter()
    try:
        model.fit(sample.x_support, y_fit)
        record["fit_time"] = time.perf_counter() - fit_time_start
        record["prediction_success"] = True
    except Exception as exc:  # pragma: no cover - baseline errors vary
        record["error"] = str(exc)
        record["error_detail"] = traceback.format_exc()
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
        record["error_detail"] = traceback.format_exc()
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
        record["error_detail"] = traceback.format_exc()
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
    "OracleAdapter",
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
        model: Any = None,
    ) -> None:
        if candidates_per_bag * max_generated_output_len > E2E_DECODED_TOKENS:
            raise ValueError(f"e2e: candidates_per_bag {candidates_per_bag} times max_generated_output_len "
                             f"{max_generated_output_len} is over {E2E_DECODED_TOKENS:,}, the tokens E2E decodes at once, so "
                             f"every fit would fail; set max_generated_output_len to "
                             f"{E2E_DECODED_TOKENS // candidates_per_bag} or less")
        self.model_path = model_path
        # E2E's checkpoint is its pickled model, not a state dict: torch loads it only with weights_only=False, which
        # runs code from the file, so the adapter loads a checkpoint only once it is the pinned one (srbf.model_pins;
        # by default E2E's published model1.pt, srbf/models.json `e2e/model1`).
        self.model_pin = resolve_pin(model, default=DEFAULT_PINS["e2e"])
        self.checkpoint: dict[str, Any] | None = None   # the pin and the hashes checked, once prepared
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
        _grow_memory_segments(torch_mod, self.device)
        Estimator = _require_e2e_regressor()

        # The checkpoint is E2E's pickled model, which torch loads only with weights_only=False: unpickling runs code
        # from the file. It is loaded only when it is the pinned file.
        assert self.model_pin is not None
        self.checkpoint = self.model_pin.record(check_model(self.model_pin, self.model_path))
        model = torch_mod.load(self.model_path, map_location=torch_mod.device(self.device), weights_only=False)
        model.to(self.device)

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

        fit_time_start = time.perf_counter()
        try:
            self._estimator.fit(X_support, y_support, verbose=False)
            record["fit_time"] = time.perf_counter() - fit_time_start
            record["prediction_success"] = True
        except Exception as exc:  # pragma: no cover - upstream exceptions vary
            record["error"] = str(exc)
            record["error_detail"] = traceback.format_exc()
            record["prediction_success"] = False
            return EvaluationResult(record)
        # E2E reads at most `max_input_dimension` columns and picks them itself, by their correlation with the target
        # (`get_top_k_features`); the row records which
        selected = [int(i) for i in self._estimator.top_k_features[0]]
        record["inputs_used"] = sorted(selected)

        try:
            # E2E's trees spell the columns it read x_0, x_1, ... in the order of its selection; the ground truth spells
            # the problem's columns x1, x2, .... Both the trees and the selection are what E2E's `predict` evaluates.
            # E2E's own trees in the problem's columns (`relabed_predicted_tree`) are not used: they are renamed one
            # name after another, so that with x_0 -> x_7 and then x_7 -> x_12 two columns end up under one name.
            names = skeleton_variable_names(record.get("variables") or record.get("variable_names"))
            read = [names[i] for i in selected]
            # What E2E's fit left, as E2E returns it to a user who asks for all its trees, ordered by R2 on the fitting
            # points: one tree of every form it decoded, its constants as decoded (refinement type "NoRef"), and beside
            # them the best `n_trees_to_refine` again with their constants refined ("BFGS"). The first is E2E's answer,
            # the tree its `predict` evaluates. Nothing is refined, ranked or dropped here.
            trees = self._estimator.retrieve_tree(all_trees=True, with_infos=True)
            record["candidate_expressions"] = [_e2e_expression(tree["predicted_tree"], read) for tree in trees]
            record["candidate_notation"] = "infix"
            record["candidate_variables"] = names
            record["candidate_prediction"] = 0
            record["candidate_extras"] = {"refinement_type": [tree["refinement_type"] for tree in trees]}
        except Exception as exc:  # pragma: no cover - defensive guard
            record["error"] = str(exc)
            record["error_detail"] = traceback.format_exc()
            record["prediction_success"] = False
            return EvaluationResult(record)

        # E2E's own values, by which the row is scored: without them the problem has failed.
        try:
            y_pred = self._estimator.predict(X_support)
            y_pred_val = self._estimator.predict(X_val) if X_val.size else np.empty_like(sample.y_validation)
        except Exception as exc:  # noqa: BLE001 - upstream exceptions vary
            record["error"] = str(exc)
            record["error_detail"] = traceback.format_exc()
            record["own_values_error"] = f"{type(exc).__name__}: {exc}"
            record["prediction_success"] = False
            return EvaluationResult(record)

        if y_pred is None:
            record["error"] = record["own_values_error"] = "E2E returned no predictions"
            record["prediction_success"] = False
            return EvaluationResult(record)

        if y_pred_val is None:
            y_pred_val = np.empty_like(sample.y_validation)

        record["y_pred"] = np.asarray(y_pred).reshape(-1, 1)
        record["y_pred_val"] = np.asarray(y_pred_val).reshape(-1, 1)
        _record_own_values(record, sample, y_pred, y_pred_val)

        try:
            predicted_expression = record["candidate_expressions"][0]
            if self.debug:
                print("[E2EAdapter][debug] raw infix:", trees[0]["predicted_tree"].infix(), flush=True)
                print("[E2EAdapter][debug] infix:", predicted_expression, flush=True)

            record["predicted_expression"] = predicted_expression
            predicted_prefix = self.simplipy_engine.read_infix(predicted_expression)  # engine grammar, not the raw reader tokens
            predicted_prefix = engine_spelling(predicted_prefix, written_arity(self.simplipy_engine))   # sqrt -> rootn(u, 2) unless defined
            record["predicted_expression_prefix"] = normalize_expression(predicted_prefix)
            record["predicted_skeleton_prefix"] = normalize_skeleton(predicted_prefix)

            if self.debug:
                print("[E2EAdapter][debug] prefix:", predicted_prefix, flush=True)
                print("[E2EAdapter][debug] skeleton:", record["predicted_skeleton_prefix"], flush=True)
        except Exception as exc:  # pragma: no cover - parse errors vary
            record["error"] = f"Failed to parse E2E expression: {exc}"
            record["error_detail"] = traceback.format_exc()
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
        checkpoint: Mapping[str, Any] | None = None,
    ) -> None:
        if not _HAVE_NESYMRES:  # pragma: no cover - defensive guard
            raise ImportError("The 'nesymres' package is required for NeSymReSAdapter")
        self.model = model
        # the pin the checkpoint was checked against before it was loaded, with the hashes read (srbf.model_pins)
        self.checkpoint = None if checkpoint is None else dict(checkpoint)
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

        # NeSymReS has no rule for more columns than its checkpoint reads and would fail on them, so srbf hands it the
        # first ones (owner ruling 2026-12-06); narrower problems are padded with zero columns, which it reads as unused
        n_columns = X_support.shape[1] if X_support.ndim == 2 else 1
        if self._max_variables is not None and n_columns > self._max_variables:
            record["inputs_used"], record["inputs_cut_by"] = list(range(self._max_variables)), "srbf"
        else:
            record["inputs_used"] = list(range(n_columns))
        X_support = self._prepare_inputs(X_support)
        X_validation = self._prepare_inputs(X_validation)
        y_fit = (sample.y_support_noisy if sample.y_support_noisy is not None else sample.y_support).reshape(-1)

        fit_time_start = time.perf_counter()
        try:
            nesymres_output = self.fitfunc(X_support, y_fit)
            record["fit_time"] = time.perf_counter() - fit_time_start
            record["prediction_success"] = True
        except Exception as exc:  # pragma: no cover - upstream exceptions vary
            record["error"] = str(exc)
            record["error_detail"] = traceback.format_exc()
            record["prediction_success"] = False
            return EvaluationResult(record)

        predicted_expr = _extract_first_prediction(
            nesymres_output,
            preferred_key="best_bfgs_preds",
            fallback_key="best_preds",
        )
        # NeSymReS spells the columns it was handed x_1, x_2, ...; the ground truth spells the same columns x1, x2, ...,
        # so every expression it returns is mapped back.
        names = skeleton_variable_names(record.get("variables") or record.get("variable_names"))
        _hand_over_beams(record, nesymres_output, predicted_expr, names)
        if predicted_expr is None:
            record["error"] = "NeSymReS returned no expression"
            record["prediction_success"] = False
            return EvaluationResult(record)

        try:
            predicted_expression = rename_variables_in_infix(str(predicted_expr), names, first_index=NESYMRES_FIRST_INDEX)
            record["predicted_expression"] = predicted_expression
            predicted_prefix = self.simplipy_engine.read_infix(predicted_expression)  # engine grammar, not the raw reader tokens
            predicted_prefix = rename_variable_tokens(predicted_prefix, names, first_index=NESYMRES_FIRST_INDEX)
            predicted_prefix = engine_spelling(predicted_prefix, written_arity(self.simplipy_engine))   # Abs -> abs, sqrt -> rootn(u, 2) unless defined
            record["predicted_expression_prefix"] = normalize_expression(predicted_prefix)
            record["predicted_skeleton_prefix"] = normalize_skeleton(predicted_prefix)
        except Exception as exc:  # pragma: no cover - parse errors
            record["error"] = f"Failed to parse NeSymReS expression: {exc}"
            record["error_detail"] = traceback.format_exc()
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

            support_fvu = _compute_fvu_from_predictions(sample.y_support, y_pred)     # against the clean targets,
            record["support_fvu"] = support_fvu                                       # as every metric is

            validation_fvu: float | None = None
            if sample.y_validation.size and y_pred_val.size:
                validation_fvu = _compute_fvu_from_predictions(sample.y_validation, y_pred_val)
                record["validation_fvu"] = validation_fvu

            if self.debug:
                _print_fvu_summary(support_fvu, validation_fvu)
        except Exception as exc:
            record["error"] = f"Failed to evaluate NeSymReS expression: {exc}"
            record["error_detail"] = traceback.format_exc()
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


def _hand_over_beams(record: dict[str, Any], output: Mapping[str, Any], answer: Any, names: list[str]) -> None:
    """Put every hypothesis of NeSymReS's beam into the record for the run to judge and store (:mod:`srbf.candidates`).

    NeSymReS fits the constants of each hypothesis inside its own fit and returns them all, as strings in the order of
    the beam (``all_bfgs_preds``), with the mean squared error of each fit (``all_bfgs_loss``: a list, or one NaN when no
    hypothesis has a finite error, which is also when NeSymReS picks no ``answer``)."""
    beams = output["all_bfgs_preds"]
    losses = output["all_bfgs_loss"]
    record["candidate_expressions"] = [rename_variables_in_infix(beam, names, first_index=NESYMRES_FIRST_INDEX)
                                       for beam in beams]
    record["candidate_notation"] = "infix"
    record["candidate_variables"] = names
    record["candidate_prediction"] = None if answer is None else beams.index(answer)
    record["candidate_extras"] = {"bfgs_loss": losses if isinstance(losses, list) else [losses] * len(beams)}


def _real(values: Any) -> np.ndarray:
    """``values`` as float64: an answer's real values. Where a value is complex with a nonzero imaginary part the answer
    has no real value and the point is NaN; where the imaginary part is exactly 0 its real part stands. The answer is
    the method's and is judged as it is (the judge evaluates the answer): its non-finite points make it a miss under
    the rule for non-finite predictions, as for any other answer. Values that are not numbers raise."""
    array = np.asarray(values)
    if array.dtype == object:
        try:
            return array.astype(float)
        except TypeError:
            array = array.astype(complex)   # Python's or SymPy's complex numbers; what is no number raises here
    if np.iscomplexobj(array):
        return np.where(array.imag == 0, array.real, np.nan).astype(float)
    return array.astype(float)


def _evaluate_symbolic_expression(predicted_expr: Any, X_support: np.ndarray, X_val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from sympy import lambdify  # lazy: only the NeSymReS baseline adapter needs sympy
    var_symbols = [f"x_{idx + 1}" for idx in range(X_support.shape[1])]
    evaluate_expression = lambdify(var_symbols, predicted_expr, "numpy")
    y_pred = _real(evaluate_expression(*X_support.T)).reshape(-1, 1)
    if X_val.size > 0:
        y_pred_val = _real(evaluate_expression(*X_val.T)).reshape(-1, 1)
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


def _grow_memory_segments(torch_mod: Any, device: Any) -> None:
    """Let PyTorch grow the blocks of GPU memory it holds instead of reserving new ones (``expandable_segments``), unless
    the environment says how it is to allocate. No computation changes. E2E decodes ever longer sequences, and PyTorch's
    default keeps the blocks of every length: at 512 candidates per bag it reserved 31 GiB while at most 11 were in use.
    torch reads the variable when it is imported, which is before an adapter runs, hence the call."""
    if not str(device).startswith("cuda") or any(os.environ.get(name) for name in ALLOCATOR_VARIABLES):
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)      # later versions of torch announce another name for it
        torch_mod.cuda.memory._set_allocator_settings("expandable_segments:True")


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


def _compute_fvu_from_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """The FVU an adapter records next to its prediction: srbf's own metric (srbf.metrics.fvu), NaN without points."""
    y_true_arr = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred_arr = np.asarray(y_pred, dtype=float).reshape(-1)
    if y_true_arr.size == 0 or y_pred_arr.size == 0:
        return float("nan")
    return float(_fvu(y_true_arr, y_pred_arr))


def _record_own_values(record: dict[str, Any], sample: EvaluationSample, values: Any, values_val: Any) -> None:
    """The error of what a method's own prediction call returned on the support points (``values``) and the validation
    points (``values_val``): ``own_fvu_fit`` and ``own_fvu_val``, against the targets the row is scored on. No metric reads
    them. A split without values gets none, nor does one whose FVU is undefined, its targets having no variance; values
    that do not match the points are named in ``own_values_error``."""
    for split, targets, own in (("fit", sample.y_support, values), ("val", sample.y_validation, values_val)):
        if own is None or target_has_no_variance(targets):
            continue
        try:
            own = np.asarray(own, dtype=float).reshape(-1)
            if own.size != np.size(targets):
                raise ValueError(f"{own.size} values for {np.size(targets)} points")
            error = _compute_fvu_from_predictions(targets, own)
        except Exception as exc:  # noqa: BLE001 - whatever the values are, they cost no answer
            said = record.get("own_values_error")
            record["own_values_error"] = f"{f'{said}; ' if said else ''}{type(exc).__name__}: {exc}"
            continue
        record[f"own_fvu_{split}"] = error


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


def _e2e_expression(tree: Any, names: Sequence[str]) -> str:
    """One of E2E's trees as an infix string in the names ``names`` of the columns ``x_0, x_1, ...`` it is written in.

    E2E writes its binary operators as words (add, mul, pow, inv): only the notation is translated, so the text is the
    expression E2E wrote, priced as written. Nothing simplifies it on the way (a SymPy round trip would collect terms,
    fold numbers and print the constants to 15 digits)."""
    return rename_variables_in_infix(_canonicalize_e2e_infix(tree.infix()), names, first_index=E2E_FIRST_INDEX)


def _canonicalize_e2e_infix(expr: str) -> str:
    """E2E's infix in the engine's notation: its operator words mapped to infix symbols, every other token as E2E
    wrote it."""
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
