"""The names of rung result files: which files of a result tree ``srbf table`` reads.

A rung's result file is named after the method's budget unit -- draws (``choices_``), iterations (``niter_``),
evaluations (``evals_``), sampled expressions (``samples_``), refiner restarts (``restarts_``, the oracle),
generations (``generations_``), epochs (``epochs_``), beam widths (``beam_width_``, NeSymReS and Flash-ANSR v7),
candidates per bag (``candidates_per_bag_``, E2E) -- then the rung and, for a shard, its index and count. This
list decides which files are read, not how a row is judged, so it is left out of the judge fingerprint
(:func:`srbf.table.judge_fingerprint`): a new budget unit does not re-judge every cached file.
"""
from __future__ import annotations

import re

RUNG_PREFIXES = ("choices", "niter", "evals", "samples", "restarts", "generations", "epochs", "beam_width",
                 "candidates_per_bag")
RESULT_FILE = re.compile(r"(?:" + "|".join(RUNG_PREFIXES) + r")_(\d+)(?:\.shard-(\d+)-of-(\d+))?\.pkl$")

#: The config keys that carry a budget unit, each with that unit's file prefix. A ladder axis is named after its
#: budget (:func:`srbf.sweep.resolve_sweeps`): on an axis that sweeps ``draws`` next to per-rung log paths, the rung
#: is ``ladder=64``, whatever order the config lists the keys in. A new budget unit adds its prefix above and its
#: config keys here.
BUDGET_KEYS = {
    "draws": "choices", "choices": "choices",
    "niterations": "niter",
    "max_evals": "evals", "max_evaluations": "evals", "max_fit_calls": "evals",
    "n_samples": "samples",
    "n_restarts": "restarts",
    "generations": "generations",
    "n_epochs": "epochs",
    "beam_width": "beam_width",
    "candidates_per_bag": "candidates_per_bag",
}

#: Config keys whose per-rung value is a file of the rung (its result, its worker and hang logs, the plan it runs on a
#: timing order). A swept file path tells rungs apart but names none, so it labels an axis only when nothing else on
#: the axis does.
RUNG_FILE_KEYS = ("output", "worker_log", "hang_log", "plan")

__all__ = ["BUDGET_KEYS", "RESULT_FILE", "RUNG_FILE_KEYS", "RUNG_PREFIXES"]
