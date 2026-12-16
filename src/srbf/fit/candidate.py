"""One candidate's whole fit: the restart search, its canonical form, its price, its score, the constant ladder and
the typed-span duplicate; and the pool those make.

Ported from flash-ansr 0.20.1 (``flash_ansr/flash_ansr.py``, tag ``v0.20.1``: ``_refine_candidate_worker``,
``_fit_one_candidate``, ``canonicalize_fitted``, ``_refit_merged``, ``price_realized``, ``respell_result``,
``_thawed_variants``, ``_candidate_refine_seed``, ``FlashANSR._dedup_respelled``) and frozen at that behaviour, with
one exception: under ``refine_scope='placeholders'`` the canonical form keeps the fitted values as slots
(:func:`canonicalize_fitted`), where 0.20.1 wrote them as fixed numbers. A candidate travels as a job mapping with
the keys flash-ansr's refine worker reads (:func:`refine_candidate`), so that the port can be checked against
flash-ansr's worker job by job.

Every stage that draws random starting values draws from its own seeded generator, seeded as flash-ansr seeds it: the
candidate's fit from the job's ``seed``, the refit of a merged canonical form from ``(seed, 'canonical', tokens)``, the
ladder from ``(seed, 'ladder', raw tokens)``, a typed-span duplicate from ``(seed, 'thaw', sites)``. flash-ansr seeds
numpy's global stream at each of those points and restores it afterwards; a ``numpy.random.RandomState`` with the same
seed draws the same numbers and leaves the global stream alone. A job without a seed draws from the global stream, as
flash-ansr's does.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np
from simplipy.utils import is_constant_placeholder, is_numeric_string, literal_float

from srbf.fit.refiner import (DEFAULT_REFINE_SCOPE, DEFAULT_TYPED_SPAN_POLICY, ConvergenceError, RefineScope, Refiner,
                              literal_value, refinement_slots, thaw_typed_literals, typed_thaw_subsets)
from srbf.fit.scoring import compute_fvu, is_constant_token, score_row
from srbf.fit.spelling import ConstantLadderConfig, respell_fitted_candidate
from srbf.pricing import fitter_ranking_price

__all__ = ["VERBATIM_ACCEPT_FVU", "candidate_refine_seed", "canonicalize_fitted", "dedup_respelled", "fit_one_candidate",
           "price_realized", "refine_candidate", "refit_merged", "respell_result", "serialize_fits", "thawed_variants"]

#: The FVU at or below which a fit from given starting values (``p0``, one restart, no noise) is taken as final and the
#: restart search is skipped: float32's machine epsilon, the bar srbf's ``is_perfect_fit`` uses.
VERBATIM_ACCEPT_FVU: float = float(np.finfo(np.float32).eps)


def _generator(seed: int | None) -> Any:
    """The generator of a seeded stage (None: numpy's global stream, unseeded)."""
    return None if seed is None else np.random.RandomState(seed)


def candidate_refine_seed(refine_seed: int | None, tokens: Sequence[Any]) -> int:
    """A stage's seed derived from the job's seed and a stable hash of ``tokens`` (blake2b of their ``repr``), so that
    it does not depend on where the candidate sits in a pool. ``refine_seed=None``: fresh entropy."""
    if refine_seed is None:
        return int(np.random.SeedSequence().generate_state(1, dtype=np.uint32)[0])
    digest = hashlib.blake2b(repr([str(t) for t in tokens]).encode("utf-8"), digest_size=8).digest()
    token_hash = int.from_bytes(digest, "little")
    return int(np.random.SeedSequence([int(refine_seed), token_hash]).generate_state(1, dtype=np.uint32)[0])


def _score_or_inf(result: Mapping[str, Any]) -> float:
    score = result.get("score")
    if score is None:
        return float("inf")
    try:
        value = float(score)
    except (TypeError, ValueError):
        return float("inf")
    return value if np.isfinite(value) else float("inf")


def price_realized(simplipy_engine: Any, refiner: Refiner, expression_tokens: Sequence[str]) -> float | None:
    """The MDL price (milli-bits) of the realized expression, the fitted constants written in: SimpliPy's certified
    price in the strict mode (float64 constants). None for an expression that cannot be priced, or that still carries a
    ``<constant>``. The price is :func:`srbf.pricing.fitter_ranking_price`, which ranks spellings and is never the
    judge's."""
    try:
        realized_tokens = list(refiner.transform(expression=list(expression_tokens), return_prefix=True,
                                                 variable_mapping=None))
        if any(tok == "<constant>" for tok in realized_tokens):
            raise ValueError("realized expression still carries a <constant> placeholder")
        return fitter_ranking_price(simplipy_engine, realized_tokens)
    except Exception:  # noqa: BLE001 - an unpriceable candidate keeps its FVU; the scorer decides what None means
        return None


def canonicalize_fitted(simplipy_engine: Any, refiner: Refiner, expression: Sequence[str], X: np.ndarray, *,
                        n_variables: int, refine_scope: RefineScope = DEFAULT_REFINE_SCOPE, y: np.ndarray | None = None,
                        method: str = "curve_fit_lm", p0_noise: Any = "normal", p0_noise_kwargs: Any = None,
                        n_restarts: int = 1, seed: int | None = None) -> tuple[Refiner, list[str], bool, bool]:
    """The fitted candidate in SimpliPy's canonical form, the expression its price describes.

    Realizes the fit, simplifies the realized tokens, re-abstracts the canonical form's fittable literals into
    ``<constant>`` slots under ``refine_scope`` (typed literals stay as written), carries the values over as the one fit
    and checks that the prediction on ``X`` is unchanged. Under ``'placeholders'`` a literal the expression wrote stays
    written, also where the canonical form spells it otherwise (its negative or reciprocal, :func:`_take_written`), and
    every other fittable literal of the canonical form, which holds a fitted value alone or merged with a written one,
    is a slot. When the collapse merged constants and the targets ``y`` are given, the canonical form is also fitted as
    itself (:func:`refit_merged`) and the lowest loss is kept. Returns ``(refiner, expression, changed,
    same_slot_count)``; the input pair unchanged when the canonical form is not strictly shorter than the realized one,
    a slot value is not a plain number, the carried fit is not valid or the prediction differs on a support point."""
    tokens = list(expression)
    try:
        realized = list(refiner.transform(expression=tokens, return_prefix=True, variable_mapping=None))
        if any(tok == "<constant>" for tok in realized):
            return refiner, tokens, False, True
        simplified = list(simplipy_engine.simplify(realized))
    except Exception:  # noqa: BLE001 - an expression the engine cannot read or simplify stays as fitted
        return refiner, tokens, False, True
    # only a strictly shorter canonical form is a collapse; a re-spelling of the same length is the ladder's business
    if len(simplified) >= len(realized) or not simplipy_engine.is_valid(simplified):
        return refiner, tokens, False, True
    if refine_scope == "placeholders":
        # after the fit every literal is a numeral, so no placeholder is left to find: the values the expression wrote
        # stay written, and every other fittable literal of the canonical form holds a fitted value and is a slot
        remaining = [tokens[i] for i in refinement_slots(tokens, simplipy_engine, "fittable")
                     if not is_constant_placeholder(tokens[i])]
        slots = [i for i in refinement_slots(simplified, simplipy_engine, "fittable")
                 if not _take_written(simplified[i], remaining)]
    else:
        slots = refinement_slots(simplified, simplipy_engine, refine_scope)
    slot_set = set(slots)
    canonical = ["<constant>" if i in slot_set else tok for i, tok in enumerate(simplified)]
    if not all(is_numeric_string(simplified[i]) for i in slots):   # a slot spelled by a symbol (np.pi): keep the fit
        return refiner, tokens, False, True
    values = np.asarray([literal_value(simplified[i]) for i in slots], dtype=float)
    best = refiner._all_constants_values[0]
    old_values = np.asarray(best[0], dtype=float).ravel()
    loss = float(best[2])
    try:
        carried = Refiner.from_serialized(simplipy_engine=simplipy_engine, n_variables=int(n_variables),
                                          expression=canonical, n_inputs=int(X.shape[1]), fits=[(values, None, loss)],
                                          refine_scope="placeholders")
        if not carried.valid_fit:
            return refiner, tokens, False, True
        with np.errstate(all="ignore"):
            y_old = np.asarray(refiner.predict(X), dtype=float).reshape(-1)
            y_new = np.asarray(carried.predict(X), dtype=float).reshape(-1)
    except Exception:  # noqa: BLE001
        return refiner, tokens, False, True
    if y_old.shape != y_new.shape or not np.allclose(y_old, y_new, rtol=1e-9, atol=1e-12, equal_nan=True):
        return refiner, tokens, False, True
    if y is not None and 0 < values.size < old_values.size:   # no slot left: nothing to fit, the carried loss is exact
        carried = refit_merged(simplipy_engine, carried, canonical, values, loss, X, y, n_variables=int(n_variables),
                               method=method, p0_noise=p0_noise, p0_noise_kwargs=p0_noise_kwargs,
                               n_restarts=n_restarts, seed=seed)
    return carried, canonical, True, values.size == old_values.size


def _take_written(token: str, remaining: list[str]) -> bool:
    """Whether ``token``, a fittable literal of a canonical form, is one of the ``remaining`` values the expression
    wrote; a match is removed from ``remaining``, so each written value is taken once.

    A token matches a written value spelled the same way, or one whose negative, reciprocal or negative reciprocal it
    is (relative tolerance 1e-12): the canonical form can write ``* 1/2 x1`` as ``/ x1 2`` and ``+ x1 -3`` as
    ``- x1 3``. The rule has two limits. A fitted value that equals one of those four values of a remaining written
    value (within 1e-12) is read as that written value and stays written. And the canonical form's literals are not
    traced back through the simplification, so a literal merged from written values only (``2 * 3`` -> ``6``; on
    SimpliPy 0.15 a fraction ``/ 883 1000``, two literals, folded to ``0.883``) matches none of them and is a slot."""
    if token in remaining:
        remaining.remove(token)
        return True
    value = literal_float(token)
    if value is None or value == 0.0:
        return False
    for position, other in enumerate(remaining):
        other_value = literal_float(other)
        if other_value is None or other_value == 0.0:
            continue
        if any(math.isclose(value, candidate, rel_tol=1e-12, abs_tol=0.0)
               for candidate in (other_value, -other_value, 1.0 / other_value, -1.0 / other_value)):
            del remaining[position]
            return True
    return False


def refit_merged(simplipy_engine: Any, carried: Refiner, canonical: Sequence[str], values: np.ndarray, loss: float,
                 X: np.ndarray, y: np.ndarray, *, n_variables: int, method: str, p0_noise: Any, p0_noise_kwargs: Any,
                 n_restarts: int, seed: int | None) -> Refiner:
    """The merged canonical form fitted as itself; the best of that and the carried fit.

    Constants that enter only through their product make a degenerate fit, which can stop far from the optimum (on
    Coulomb's law, ``x1 / (c1 * c2 * c3 * x2)`` stops at an FVU near 2 from every start tried, while the merged
    ``c * x1 / x2`` fits it exactly). So the canonical form is fitted twice, warm from the carried values and by the
    candidate's own restart search, and the lowest loss among those two fits and the carried one is kept. The restart
    search draws from a generator seeded by ``seed`` and the canonical tokens (:func:`candidate_refine_seed`); without
    a seed, from numpy's global stream."""
    best, best_loss = carried, float(loss)
    rng = _generator(None if seed is None else candidate_refine_seed(seed, ("canonical", *canonical)))
    attempts = ((np.asarray(values, dtype=float), None, None, 1),
                (None, p0_noise, p0_noise_kwargs, max(1, int(n_restarts))))
    for start, noise, noise_kwargs, restarts in attempts:
        refit = Refiner(simplipy_engine=simplipy_engine, n_variables=int(n_variables))
        try:
            refit.fit(list(canonical), X, y, p0=start, p0_noise=noise, p0_noise_kwargs=noise_kwargs,
                      n_restarts=restarts, method=method, converge_error="ignore", refine_scope="placeholders", rng=rng)
        except Exception:  # noqa: BLE001 - a refit that cannot run leaves the carried fit
            continue
        if not refit.valid_fit or not refit.all_constants_values:
            continue
        refit_loss = float(refit.all_constants_values[0][-1])
        if np.isfinite(refit_loss) and (not np.isfinite(best_loss) or refit_loss < best_loss):
            best, best_loss = refit, refit_loss
    return best


def serialize_fits(refiner: Refiner) -> list[tuple[np.ndarray, np.ndarray | None, float]]:
    """The refiner's fits as plain ``(constants, covariance or None, loss)`` triples."""
    serialized: list[tuple[np.ndarray, np.ndarray | None, float]] = []
    for constants, constants_cov, fit_loss in refiner._all_constants_values:
        cov_payload: np.ndarray | None
        if constants_cov is None or getattr(constants_cov, "size", 0) == 0:
            cov_payload = None
        else:
            cov_payload = np.asarray(constants_cov)
        serialized.append((np.asarray(constants), cov_payload, float(fit_loss)))
    return serialized


def respell_result(payload: dict[str, Any], simplipy_engine: Any, refiner: Refiner, X: np.ndarray, y: np.ndarray,
                   result: dict[str, Any], rng: Any = None) -> dict[str, Any] | None:
    """The constant ladder on one fitted result: the re-spelled variant as a second result (fitted under
    ``refine_scope='placeholders'``, so its spelled literals stay as spelled), or None when no spelling beats the
    parent's score or the job has no ladder. Rounds of re-spelling follow each other while each beats the last (at
    most one per constant); the winner is canonicalized. ``rng`` draws the ladder's starting values."""
    ladder = payload.get("constant_ladder")
    if ladder is None or result.get("mdl") is None:
        return None
    config = ladder if isinstance(ladder, ConstantLadderConfig) else ConstantLadderConfig.from_mapping(ladder)
    if config is None:
        return None
    weights = payload["ranking_weights"]
    expression_tokens = list(payload["expression"])
    log_prob = payload.get("log_prob")

    def score_fn(fvu: float, mdl: float, constant_count: int) -> float:
        return score_row({"fvu": fvu, "expression": expression_tokens, "constant_count": constant_count,
                          "log_prob": log_prob, "mdl": mdl}, weights)

    current_refiner, current_expression = refiner, expression_tokens
    current = {"fvu": float(result["fvu"]), "mdl": result["mdl"], "score": float(result["score"])}
    variant: dict[str, Any] | None = None
    records: list[str] = []
    replaces_parent = True
    n_rounds = max(1, len(getattr(refiner, "slot_indices", []) or []))
    for _ in range(n_rounds):
        try:
            step = respell_fitted_candidate(
                refiner=current_refiner, expression=current_expression, X=X, y=y,
                y_variance=float(payload["y_variance"]),
                parent_fvu=current["fvu"], parent_mdl=current["mdl"], parent_score=current["score"],
                score_fn=score_fn, compute_fvu=compute_fvu,
                price_realized=lambda r, toks: price_realized(simplipy_engine, r, toks),
                simplipy_engine=simplipy_engine, n_variables=int(payload["n_variables"]), method=payload["method"],
                full_fit={"n_restarts": payload["n_restarts"], "p0_noise": payload["p0_noise"],
                          "p0_noise_kwargs": payload["p0_noise_kwargs"]},
                config=config, rng=rng)
        except Exception:  # noqa: BLE001
            step = None
        if step is None:
            break
        variant = step
        records.append(step["spelling"])
        replaces_parent = replaces_parent and bool(step.get("replaces_parent", False))
        current_refiner, current_expression = step["refiner"], step["expression"]
        current = {"fvu": step["fvu"], "mdl": step["mdl"], "score": step["score"]}
        if not step["constant_count"]:
            break
    if variant is None:
        return None

    # a re-spelling can make a form collapsible (two constants spelled equal cancel, a zero removes a term): the
    # winning variant is canonicalized; it carries its own fit (no y, so no refit of a merge)
    variant_refiner, variant_expression = variant["refiner"], list(variant["expression"])
    variant_constant_count, variant_complexity = variant["constant_count"], variant["complexity"]
    variant_score = variant["score"]
    try:
        carried, canonical, canonicalized, _same = canonicalize_fitted(
            simplipy_engine, variant_refiner, variant_expression, X,
            n_variables=int(payload["n_variables"]), refine_scope="placeholders")
    except Exception:  # noqa: BLE001 - an un-canonicalizable variant is kept as the ladder left it
        canonicalized = False
    if canonicalized:
        variant_refiner, variant_expression = carried, list(canonical)
        variant_constant_count = sum(1 for tok in variant_expression if is_constant_token(tok))
        variant_complexity = len(variant_expression)
        # the FVU and the price are unchanged (the prediction is checked, the price taken on the realized form); the
        # length metrics moved, so the score is taken again
        variant_score = score_fn(float(variant["fvu"]), variant["mdl"], variant_constant_count)

    child = dict(result)
    child.update({
        "expression": variant_expression,
        "constant_count": variant_constant_count,
        "complexity": variant_complexity,
        "mdl": variant["mdl"],
        "fvu": variant["fvu"],
        "score": variant_score,
        "fits": serialize_fits(variant_refiner),
        "valid_fit": True,
        "refine_scope": "placeholders",
        "spelling": " | ".join(records),
        "respelled": None,
        # a re-spelling of a frozen row inherits its freeze record, not its duplicates
        "thawed": None,
        # every round only tied its parent: the same candidate spelled canonically, it takes the parent's place
        "replaces_parent": replaces_parent,
    })
    return child


def thawed_variants(payload: dict[str, Any], simplipy_engine: Any, X: np.ndarray, y: np.ndarray,
                    parent: dict[str, Any]) -> list[dict[str, Any]]:
    """The typed-span duplicates of a fitted candidate that froze typed literals: the same candidate with its typed
    literals free again, seeded at the values they were frozen at and every other slot at the parent's optimum, each
    fitted, priced and re-spelled on its own (``freeze_then_free``: one duplicate with every site free;
    ``combinations``: one per subset). ``[]`` when the policy asks for none or the parent's fits do not match its
    slots; a slot without a seed drops that duplicate."""
    policy = payload.get("typed_spans", DEFAULT_TYPED_SPAN_POLICY)
    if policy not in ("freeze_then_free", "combinations"):
        return []
    fits = parent.get("fits") or []
    if not fits:
        return []
    expression = list(parent["expression"])
    scope: RefineScope = payload.get("refine_scope", DEFAULT_REFINE_SCOPE)
    parent_values = np.asarray(fits[0][0], dtype=float).ravel()
    try:
        parent_slots = refinement_slots(expression, simplipy_engine, scope)
    except Exception:  # noqa: BLE001
        return []
    if len(parent_slots) != parent_values.size:
        return []
    seed_by_index = {index: float(value) for index, value in zip(parent_slots, parent_values)}

    variants: list[dict[str, Any]] = []
    for subset in typed_thaw_subsets(expression, simplipy_engine, policy):
        thawed, thawed_values = thaw_typed_literals(expression, simplipy_engine, subset)
        if not thawed_values:
            continue
        try:
            slots = refinement_slots(thawed, simplipy_engine, scope)
        except Exception:  # noqa: BLE001
            continue
        p0: list[float] = []
        for index in slots:
            if index in thawed_values:
                p0.append(float(thawed_values[index]))
            elif index in seed_by_index:
                p0.append(seed_by_index[index])
            else:
                break
        if not p0 or len(p0) != len(slots):
            continue
        child_payload = dict(payload)
        child_payload.update({
            "expression": thawed,
            "constant_count": sum(1 for tok in thawed if is_constant_token(tok)),
            "p0": p0,
            # the duplicate fits its typed literals: it neither freezes them again nor has duplicates of its own
            "typed_spans": "refine",
            "typed_frozen": 0,
            # set on the job, so that the duplicate's ladder variant carries it too
            "typed_thaw": " ".join(str(index) for index in subset),
            "seed": candidate_refine_seed(payload.get("seed"), ("thaw", *map(str, subset))),
        })
        child, _warning = fit_one_candidate(child_payload, simplipy_engine, X, y)
        if child is None:
            continue
        variants.append(child)
    return variants


def refine_candidate(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """One job (the candidate and its settings, with ``simplipy_engine``, ``X`` and ``y``): the fitted candidate's
    result and its typed-span duplicates (``result['thawed']``), or ``(None, warning)`` when no fit converged."""
    simplipy_engine = payload.get("simplipy_engine")
    if simplipy_engine is None:
        raise RuntimeError("a fit job needs its SimpliPy engine (simplipy_engine)")
    X, y = payload.get("X"), payload.get("y")
    if X is None or y is None:
        raise RuntimeError("a fit job needs its data (X, y)")
    result, warning = fit_one_candidate(payload, simplipy_engine, X, y)
    if result is not None and payload.get("typed_frozen"):
        variants = thawed_variants(payload, simplipy_engine, X, y, result)
        if variants:
            result["thawed"] = variants
    return result, warning


def fit_one_candidate(payload: dict[str, Any], simplipy_engine: Any, X: np.ndarray,
                      y: np.ndarray) -> tuple[dict[str, Any] | None, str | None]:
    """One candidate all the way through: the fit from given starting values (``p0``, when the job has them), the
    restart search, the canonical form, the price, the score and the constant ladder.

    Writes the canonical expression and its constant count back into ``payload`` (the ladder and the typed-span
    duplicates read them from there)."""
    numpy_errors = payload.get("numpy_errors")
    numpy_state = np.geterr()
    if numpy_errors is not None:
        np.seterr(all=numpy_errors)

    warning = None
    seed = payload.get("seed")
    rng = _generator(seed)
    refiner = Refiner(simplipy_engine=simplipy_engine, n_variables=payload["n_variables"])
    try:
        p0_values = payload.get("p0")
        verbatim_fits: list | None = None
        verbatim_fvu = float("inf")
        if p0_values is not None:
            # the given values as the starting point, without noise, one restart (draws nothing)
            refiner.fit(expression=payload["expression"], X=X, y=y, n_restarts=1, method=payload["method"],
                        p0=np.asarray(p0_values, dtype=float), p0_noise=None, p0_noise_kwargs=None,
                        converge_error="ignore", refine_scope=payload.get("refine_scope", DEFAULT_REFINE_SCOPE), rng=rng)
            if refiner.valid_fit:
                verbatim_fits = list(refiner._all_constants_values)
                verbatim_fvu = compute_fvu(float(refiner.loss), int(y.shape[0]), payload["y_variance"])
        # the restart search, unless the fit from the given values is already perfect
        if p0_values is None or not (verbatim_fvu <= VERBATIM_ACCEPT_FVU):
            refiner.fit(expression=payload["expression"], X=X, y=y, n_restarts=payload["n_restarts"],
                        method=payload["method"], p0=None, p0_noise=payload["p0_noise"],
                        p0_noise_kwargs=payload["p0_noise_kwargs"], converge_error=payload["converge_error"],
                        refine_scope=payload.get("refine_scope", DEFAULT_REFINE_SCOPE), rng=rng)
            if verbatim_fits:
                # the better of the two: fit() resets the list of fits
                refiner._assign_fits(list(refiner._all_constants_values) + verbatim_fits)
    except ConvergenceError:
        if payload["converge_error"] == "raise":
            raise
        warning = (f"Failed to converge for beam: {payload['expression']}" if payload["converge_error"] == "print"
                   else None)
    except (NameError, KeyError) as exc:
        # an unrealizable candidate (an operator the engine's realization does not define): dropped like an invalid fit
        if payload["converge_error"] == "raise":
            raise ConvergenceError(f"Unrealizable candidate {payload['expression']}") from exc
        warning = (f"Unrealizable candidate ({exc!r}): {payload['expression']}"
                   if payload["converge_error"] == "print" else None)
    finally:
        np.seterr(**numpy_state)

    if not refiner.valid_fit or len(refiner._all_constants_values) == 0:
        warning = (f"Failed to converge for beam: {payload['expression']}" if payload["converge_error"] == "print"
                   else None)
        if payload["converge_error"] == "raise":
            raise ConvergenceError("The optimization did not converge")
        return None, warning

    # the canonical form of the fit is what is priced and emitted, and where the ladder starts; a collapse that merged
    # constants is fitted again as itself
    expression_as_fitted = list(payload["expression"])
    refiner, canonical_expression, canonicalized, same_slots = canonicalize_fitted(
        simplipy_engine, refiner, expression_as_fitted, X,
        n_variables=int(payload["n_variables"]), refine_scope=payload.get("refine_scope", DEFAULT_REFINE_SCOPE),
        y=y, method=payload["method"], p0_noise=payload["p0_noise"], p0_noise_kwargs=payload["p0_noise_kwargs"],
        n_restarts=payload["n_restarts"], seed=payload.get("seed"))
    loss = float(refiner._all_constants_values[0][-1])
    sample_count = int(y.shape[0])
    fvu = compute_fvu(loss, sample_count, payload["y_variance"])
    if canonicalized:
        payload["expression"] = canonical_expression
        payload["constant_count"] = 0
        if not same_slots:
            p0_values = None   # the given values no longer align with the slots

    expression_tokens = payload["expression"]
    constant_count = int(payload.get("constant_count", 0))
    if constant_count <= 0:
        constant_count = sum(1 for tok in expression_tokens if is_constant_token(tok))
        payload["constant_count"] = constant_count

    # the price of the realized expression (its constants written in); mode and canon written out by the pricer call
    mdl: float | None = price_realized(simplipy_engine, refiner, expression_tokens)
    score = score_row({"fvu": fvu, "expression": expression_tokens, "constant_count": constant_count,
                       "log_prob": payload.get("log_prob"), "mdl": mdl}, payload["ranking_weights"])

    result: dict[str, Any] = {
        "log_prob": payload["log_prob"],
        "fvu": fvu,
        "score": score,
        "expression": payload["expression"],
        "constant_count": payload["constant_count"],
        "mdl": mdl,
        "complexity": len(payload["expression"]),
        "requested_complexity": payload["complexity"],
        "raw_beam": payload["raw_beam"],
        "beam": payload["beam"],
        "raw_beam_decoded": payload["raw_beam_decoded"],
        "fits": serialize_fits(refiner),
        "valid_fit": refiner.valid_fit,
        "pruned_variant": bool(payload.get("pruned_variant", False)),
        "constants_emitted": list(p0_values) if p0_values is not None else None,
        "spelling": None,
        "respelled": None,
        # how many typed literals were kept as written, and (on a duplicate) which typed sites it fitted
        "typed_frozen": int(payload.get("typed_frozen", 0) or 0),
        "typed_thaw": payload.get("typed_thaw"),
        "thawed": None,
        # the spelling the refiner fitted, when the canonical form above differs from it
        "expression_as_fitted": expression_as_fitted if canonicalized else None,
    }

    # the ladder refits variants: it draws from its own generator, seeded by the job's seed and the raw tokens
    ladder_rng = (None if seed is None
                  else _generator(candidate_refine_seed(seed, ("ladder", *(str(t) for t in payload.get("raw_beam") or ())))))
    result["respelled"] = respell_result(payload, simplipy_engine, refiner, X, y, result, rng=ladder_rng)
    return result, None


def dedup_respelled(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ladder variants that canonicalize to an expression already in the pool (another variant, or a fitted candidate)
    are duplicates: the best-scoring variant per expression is kept, fitted candidates always. The order of the
    survivors is kept."""
    if not any(r.get("spelling") for r in results):
        return results
    best_variant: dict[tuple, int] = {}
    drawn: set[tuple] = set()
    for i, r in enumerate(results):
        key = tuple(map(str, r.get("expression", [])))
        if not r.get("spelling"):
            drawn.add(key)
            continue
        j = best_variant.get(key)
        if j is None or _score_or_inf(r) < _score_or_inf(results[j]):
            best_variant[key] = i
    keep = set(best_variant.values())
    return [r for i, r in enumerate(results)
            if not r.get("spelling") or (i in keep and tuple(map(str, r.get("expression", []))) not in drawn)]
