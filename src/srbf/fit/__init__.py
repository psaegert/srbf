"""srbf's constant fitter: the constants of a formula fitted to data, priced, re-spelled and ranked.

The oracle (a problem's ground truth with its constants refitted) and the refining baselines fit with it. It follows
flash-ansr 0.20.1's candidate path (tag ``v0.20.1``) with the differences docs/models.md lists, and it changes only
through srbf's own releases, so that the benchmark's reference does not move with a method's development. Every fit is
reproducible from its seed: each stage draws from its own seeded ``numpy.random.RandomState`` (numpy's global stream is
never touched by a seeded fit).

- :mod:`srbf.fit.refiner`: which literals are fitted, and the restart search (:class:`Refiner`).
- :mod:`srbf.fit.derivatives`: an expression's derivatives with respect to its constants.
- :mod:`srbf.fit.candidate`: one candidate's whole path (canonical form, merged refit, price, score, ladder, typed-span
  duplicate) and the pool's duplicates.
- :mod:`srbf.fit.spelling`: the constant ladder.
- :mod:`srbf.fit.scoring`: the FVU, the score and the two-part code's order.
- :mod:`srbf.fit.config`: the settings (:class:`RefineConfig`).
"""
from srbf.fit.candidate import (candidate_refine_seed, canonicalize_fitted, dedup_respelled, fit_one_candidate,
                                price_realized, refine_candidate)
from srbf.fit.config import RefineConfig
from srbf.fit.refiner import (ConvergenceError, Refiner, refinement_slots, thaw_typed_literals, typed_literal_sites)
from srbf.fit.scoring import (compute_fvu, count_constants, is_constant_token, normalize_variance, order_rows,
                              score_from_fvu, score_row, target_variance, two_part_strength, two_part_weights)
from srbf.fit.spelling import ConstantLadderConfig

__all__ = ["ConstantLadderConfig", "ConvergenceError", "RefineConfig", "Refiner", "candidate_refine_seed",
           "canonicalize_fitted", "compute_fvu", "count_constants", "dedup_respelled", "fit_one_candidate",
           "is_constant_token", "normalize_variance", "order_rows", "price_realized", "refine_candidate",
           "refinement_slots", "score_from_fvu", "score_row", "target_variance", "thaw_typed_literals", "two_part_strength",
           "two_part_weights", "typed_literal_sites"]
