"""Export a srbf benchmark release for the results site's explorer (results-site/explorer_v2.js), schema 2.

Reads the per-problem judged rows of a campaign root (rows_full_<name>.csv or <name>_rows_full.csv, written by
`srbf table`: one row per problem and rung, every metric) and writes

  <out.js>                       window.RESULTS_V2: release, catalogs (each with the benchmark it belongs to, from the
                                 rows' benchmark column: the unit the page averages over, and its subsets within it, from
                                 the rows' subset column, and the problem type of its problems, from the rows'
                                 problem_type column: a catalog of several subsets or types has "subsets" (its parts,
                                 one per subset and type), "subset_rows" and "subset_types", and its cells, histograms
                                 and pair cells are also written per part, keyed "<catalog>/<part>"; part_cells), rungs,
                                 methods, the METRIC
                                 REGISTRY, and per method x catalog x rung cell: n problems, n successful, and for every metric
                                 [n defined, n finite, sum, sum of squares] (rates: [hits, n]); "e": the problems a
                                 metric can be defined for, where that is not every problem; "w": how many values of a
                                 worst-value metric were filled in for failed predictions; status; timing;
                                 "inputs_unread", per method and budget [the runs that read fewer of a problem's input
                                 columns than it has, the runs that say how many they read] (the table's n_inputs_used
                                 and n_inputs: flash-ansr reads at most as many as its encoder was trained on).
  <out dir>/hist/<metric>.js     per-metric histograms of the same cells (pooled medians and the distribution view),
                                 loaded by the page on demand.
  <out dir>/pp/<method>/...      every problem's value of every continuous metric, one byte each, per method x catalog x
                                 rung x finished run (the Correlation view; write_values), and pp/truth/ the ground
                                 truth's properties per catalog.
  <out dir>/pv/<method>/<rung>/   what paired_cell_at and rank_pair_cell_at read of every problem, exactly: a frame and
                                 one file per key, per method x budget over the problem sets it has finished there
                                 (write_pair_values), for the page to compute both at any budget or time
                                 (results-site/pairstats.js).
  <out dir>/ranks/<key>.js       per method pair x catalog x slot, [n, sum, sum of squares] of the first method's
                                 per-problem superiority on one rank key (the Ranks view);
  <out dir>/paired/<key>.js      per method pair x catalog x slot, one paired key's contrast (the Paired view): for a
                                 rate [n, sum d, sum d^2, better, worse], for a continuous metric the differences and
                                 the superiority; a worst-value metric also as "<key>@answered", over the problems
                                 both methods have a prediction for. A slot is a position, a budget or a time per
                                 problem, every method bracketed over its complete budgets (slot_cells; results.js
                                 "slots" says where each method sits).

LOCAL-ONLY METHODS. The methods named in --public go into the release files the site ships. A method named in
--private is written to --private-dir only, a directory outside the deployed tree (results-site/README.md,
"Local-only methods"), with the same schema; the page merges it when a local build loads it. Such a method is
described in --methods-file, a JSON list of entries shaped like METHODS below, kept outside the repository.
The private methods are written as UNITS, so that results-site/tools/seal.mjs can lock each under a key of its own
and a reader opens exactly the methods they were given:
  <private dir>/m/<method>/   one method: unit.js (its overlay: entry, cells, timing, where it sits at every slot), its
                              histograms, its cells against every public method (ranks/, paired/), its per-problem files
                              (pp/, pred/, pv/; the ground truth's are the release's, public already)
  <private dir>/p/<a>/<b>/    two private methods, a < b: unit.js (no methods of its own) and their cells against each
                              other (ranks/, paired/), which only a reader of both may open
A unit's slots are the release's budgets, the time limits and the budgets of its own methods, never another private
method's. unit.js pushes the overlay onto window.RESULTS_V2_PRIVATE_UNITS, so any number of units load side by side.

usage: site_export_v2.py <root> <release id> <out.js> [--title ...] [--notes ...] [--sizes catalog_mu.json]
       [--public e2e,nesymres-100M,...] [--private KEY[,KEY] --private-dir DIR --methods-file FILE] [--lenient-metadata]

STRICT BY DEFAULT. Every row must name its benchmark, its subset and its problem type (srbf table reads them from the
catalogs, and refuses a catalog it cannot read or a problem without a type); a table whose rows leave them empty is
refused unless --lenient-metadata says to take each catalog's name instead and count an untyped problem as untyped."""
import argparse
import csv
import datetime as dt
import glob
import json
import math
import os
import shutil
import sys
from array import array
from collections import defaultdict
from typing import Any, Iterable, Mapping, NamedTuple
import importlib.util
import numpy as np


def _sibling_module(name: str) -> Any:
    """A module next to this script, loaded from its file. scripts/improvability.py stays OUTSIDE the srbf package:
    srbf table's judge fingerprint hashes every package source, so a site metric in the package would re-judge every
    result file; and importing the package pulls in torch, while the export has to stay within the memory guard."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"_site_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_improvability = _sibling_module("improvability")
improvability, validation_error = _improvability.improvability, _improvability.validation_error

# ---- registries -------------------------------------------------------------------------------------------------
# key, label, param, color, group, provenance, unit-file key, selection rule (how the method picks the
# one answer it submits; that is the method's own business, and the page says whose rule it is)
METHODS = [
    # a learned baseline carries its size in its name, like the Flash-ANSR series: parameters counted from the released
    # checkpoints (E2E model1.pt: embedder 6.2 M + encoder 12.6 M + decoder 74.6 M = 93.5 M; NeSymReS 100M.ckpt: 26.4 M --
    # the "100M" of that file name is the 100 million equations it was trained on, not its size)
    ("e2e", "E2E 93M", "candidates per bag", "#2f6fd0", "baseline", "upstream_default", "e2e",
     "A neural network generates candidate formulas from the data. E2E fits the numbers in each with the BFGS optimizer "
     "and returns the one with the smallest error on the 512 given points."),
    ("nesymres-100M", "NeSymReS 26M", "beam width", "#e8842a", "baseline", "upstream_default", "nesymres",
     "A neural network generates candidate formulas from the data with beam search (it keeps the most probable partial formulas at every step). "
     "NeSymReS fits the numbers in each with the BFGS optimizer and returns the one that fits the 512 given points best."),
    ("PySR", "PySR", "iterations", "#d62728", "baseline", "upstream_default", "pysr",
     "PySR evolves a population of formulas, as a genetic algorithm does. It keeps the best formula of every length found "
     "so far and returns the one its own rule picks from these, a rule that weighs error against length."),
    # Operon (owner 2026-09-30): pyoperon 0.6.1 in its first author's benchmark configuration; the budget counts evaluations.
    # Its colour is the one farthest from every other method's, for full and for colour-deficient vision (indigo).
    ("operon", "Operon", "evaluations", "#4010f0", "baseline", "author_blessed", "operon",
     "Operon evolves a population of formulas, as a genetic algorithm does, and fits the numbers in every candidate as it goes. "
     "It returns the formula its own rule picks from the best ones found, a rule that weighs error against length."),
    # The other baselines (owner 2026-09-30), each with the whole reference machine where it can use it. Their colours are
    # chosen one by one as the farthest from every colour before them, for full and colour-deficient vision.
    ("gpgomea", "GP-GOMEA", "evaluations", "#11aaff", "baseline", "author_blessed", "gpgomea",
     "GP-GOMEA evolves a population of formulas and learns which of their parts belong together, so that it recombines "
     "them as whole units. It returns its best formula, with an intercept and a slope fitted by least squares."),
    ("dsr", "DSR", "batches", "#885577", "baseline", "upstream_default", "dsr",
     "Deep Symbolic Regression: a neural network learns on the problem itself, by trial and error, to write formulas that "
     "fit better. It returns the formula that fits the given points best among all it wrote."),
    ("udsr", "uDSR*", "dso iterations", "#cc22aa", "baseline", "author_blessed", "udsr",
     "Unified Deep Symbolic Regression as publicly released: DSR combined with an evolutionary search and polynomial "
     "fitting. It returns the formula that fits the given points best among all it tried. The asterisk: the paper's "
     "version also uses a pre-trained network and a step from AI Feynman, which were never released."),
    ("rilsrols", "RILS-ROLS", "fit calls", "#9944ff", "baseline", "author_blessed", "rilsrols",
     "RILS-ROLS searches locally around its current formula and fits the numbers in each candidate by ordinary least "
     "squares. It returns the final formula of its search, which weighs error against size."),
    ("qlattice", "QLattice", "epochs", "#ff5577", "baseline", "author_blessed", "qlattice",
     "QLattice draws formulas as graphs from a distribution it learns, and moves that distribution towards the ones that "
     "fit. It returns the best formula by its own ranking, which weighs error against the number of parameters."),
    ("T8-3M", "Flash-ANSR T8-3M", "draws", "#8fcf8a", "flash-ansr", "author_blessed", None, None),
    ("T8-20M", "Flash-ANSR T8-20M", "draws", "#3e9b4a", "flash-ansr", "author_blessed", None, None),
    ("T8-120M", "Flash-ANSR T8-120M", "draws", "#1b5e20", "flash-ansr", "author_blessed", None, None),
    # the hybrid: a rung is a pair (D draws, I iterations) chosen so that both halves take the same time on the reference
    # machine; the ladder is labelled by its draws. The release shows the 120M hybrid (owner 2026-09-29); the 20M one,
    # which it replaces, keeps its entry (a lighter purple) for local exports.
    ("T8-120M-pysr", "Flash-ANSR T8-120M + PySR", "draws", "#7b1fa2", "hybrid", "author_blessed", "hybrid",
     "Flash-ANSR T8-120M generates candidate formulas, and up to 100 of those with the best Flash-ANSR score become PySR's starting population. "
     "PySR's best formulas then join Flash-ANSR's candidates, and Flash-ANSR's rule picks one. At a budget of B, Flash-ANSR generates B "
     "candidates and PySR runs as many iterations as take the same time on our timing workstation, so each budget costs about twice "
     "what Flash-ANSR alone spends at it."),
    ("T8-20M-pysr", "Flash-ANSR T8-20M + PySR", "draws", "#b07cc6", "hybrid", "author_blessed", "hybrid",
     "Flash-ANSR T8-20M generates candidate formulas, and up to 100 of those with the best Flash-ANSR score become PySR's starting population. "
     "PySR's best formulas then join Flash-ANSR's candidates, and Flash-ANSR's rule picks one. At a budget of B, Flash-ANSR generates B "
     "candidates and PySR runs as many iterations as take the same time on our timing workstation, so each budget costs about twice "
     "what Flash-ANSR alone spends at it."),
    ("prior", "Flash-ANSR prior", "draws", "#9a9a9a", "reference", "author_blessed", None,
     "Draws random formulas of the kind Flash-ANSR was trained on, without looking at the data, then fits their constants and "
     "picks one with Flash-ANSR's rule. It shows what guessing plus fitting and selection achieves, and so how much Flash-ANSR "
     "gains by reading the data."),
    # the ceiling: the ground truth itself as the one candidate, fitted by Flash-ANSR's refiner; its rungs are restarts
    ("oracle", "Oracle", "restarts", "#000000", "reference", "author_blessed", "oracle",
     "Is given the true formula with its constants blanked out (exponents are kept) and only has to fit the constants, "
     "the way Flash-ANSR does. It shows how well Flash-ANSR's fitting does when it is given the true form. Its budget is the number of fitting "
     "attempts, each from new random starting values.")]
# How a method is drawn when its colour alone is not the point: the oracle is the ceiling, a dashed line in the ink colour
# of the page (black, or white in the dark theme), like the ground truth's own reference line.
# "off": the explorer leaves the method unchecked by default (owner 2026-09-30: the prior); a link that names it, or its
# checkbox, shows it. The headline charts are not affected.
METHOD_STYLE: dict[str, dict[str, bool]] = {"oracle": {"dash": True, "ink": True}, "prior": {"off": True}}
# Scheduled (owner 2026-09-26): methods whose srbf worker is merged but which the release does not carry yet, shown on
# the Progress page as one line of names, a sentence each on hover. A method leaves the line once the release carries
# it (its key among the published methods), so each key here is the one the method will have in METHODS. Only the
# label and the sentence are published.
SCHEDULED = [
    ("operon", "Operon", "An evolutionary search over formulas that fits the numbers in each candidate as it goes."),
    ("gpgomea", "GP-GOMEA", "An evolutionary search that learns which parts of formulas belong together and recombines "
     "them as whole units."),
    ("dsr", "DSR", "Deep Symbolic Regression: a neural network that learns on the problem itself, by trial and error, to "
     "write formulas that fit better."),
    ("udsr", "uDSR*", "Unified Deep Symbolic Regression as publicly released: DSR combined with an evolutionary search and "
     "polynomial fitting. The asterisk: the paper's version also uses a pre-trained network and a step from AI Feynman, "
     "which were never released."),
    ("rilsrols", "RILS-ROLS", "A local search over formulas that fits their numbers by ordinary least squares."),
    ("qlattice", "QLattice", "Draws formulas as graphs from a distribution it learns, and moves that distribution towards "
     "the ones that fit."),
    ("oracle", "Oracle", "A reference, not a method: it is given the true formula with its constants blanked out (exponents "
     "are kept) and only fits the constants, the way Flash-ANSR does. It shows how well Flash-ANSR's fitting does when it is "
     "given the true form.")]
# Where two methods share a component at different versions, the release says so (Protocol, "Versions").
# The hybrid's sentence is part of a payload only when the hybrid is: a method withheld from the public page is not named
# there either.
_HYBRID_PYSR = ("PySR 2.4.0, with SymbolicRegression.jl 2.4.2. The settings it uses have the same defaults "
                "in both PySR versions. Between these versions, the release notes of both packages list performance improvements, "
                "packaging fixes and optional additions, and no change to the search at the settings used here. ")
RELEASE_VERSIONS = (("PySR", "PySR: version 2.3.0, with SymbolicRegression.jl 2.4.0. "),
                    ("T8-120M-pysr", "The PySR part of Flash-ANSR T8-120M + PySR: " + _HYBRID_PYSR),
                    ("T8-20M-pysr", "The PySR part of Flash-ANSR T8-20M + PySR: " + _HYBRID_PYSR),
                    ("operon", "Operon: pyoperon 0.6.1, in the configuration its first author uses to run it as a benchmark "
                               "baseline. "),
                    ("gpgomea", "GP-GOMEA: the original implementation at the commit SRBench 2021 ran (6a92cb6), in its first "
                                "author's 2021 configuration. "),
                    ("dsr", "DSR and uDSR*: DSO 3.0.0 (deep-symbolic-optimization), with three fixes srbf documents. "),
                    ("rilsrols", "RILS-ROLS: version 1.6.7, the release its authors submitted to SRBench. "),
                    ("qlattice", "QLattice: feyn 3.5.0 (community edition, for non-commercial use). "),
                    "Simplification: SimpliPy (a formula-simplification library), with its rule set acj-4-llm_0.15.")


def release_versions(keys: Any) -> str:
    """The release's "Versions" text for a payload holding the methods ``keys``."""
    return "".join(part if isinstance(part, str) else part[1] for part in RELEASE_VERSIONS
                   if isinstance(part, str) or part[0] in keys)


FLASH_ANSR_SELECTION = ("A neural network generates candidate formulas from the data. Flash-ANSR fits the numbers in each and "
                        "returns the one that best balances error and length: the smallest (n/2) log2 FVU plus the formula's length "
                        "in bits, where n is the number of given points and FVU is the share of their variation the formula leaves "
                        "unexplained.")
# How each budget unit reads next to the method's name.
PARAM_LABEL = {"candidates per bag": "budget: candidate formulas", "beam width": "budget: beam width",
               "iterations": "budget: search iterations", "draws": "budget: candidate formulas",
               "restarts": "budget: fitting attempts",
               # DSO counts its budget in expressions and stops only after whole iterations: the ladders double those
               "batches": "budget: formulas tried, in batches of 1,000",
               "dso iterations": "budget: formulas tried, in iterations of 13,000"}
E2E_DEFAULT_MAX_RUNG = 256   # E2E is reported at its default settings only
# Where a method's ladder ends. Every method's budgets double up to about LADDER_TOP_S seconds per problem on the
# reference machine, where the time axis ends; the ladder has reached its end at the doubling nearest that on a log
# scale, i.e. once a measured time is at least LADDER_TOP_S / sqrt(2) (the next doubling would land further from it).
# A method that cannot run a larger budget ends earlier, for the reason given here. Until its ladder has ended, a
# method stays in progress even when every run planned so far is in.
LADDER_TOP_S = 1000.0
LADDER_END = {"e2e": "E2E runs at its default settings, which allow at most 256 candidates per bag."}
# A budget that ran out of memory on the reference machine is a DNF, and the last budget below it is the method's last
# achievable one (owner 2026-10-07). The timing queue records the first such budget per method; the board copies it to
# <root>/dnf.json ({method: {"rung": budget, ...}}), and main() fills DNF from it: that budget and every larger one are
# not published, Helix's results for them included, and the ladder ends there with the reason.
DNF: dict[str, int] = {}
# Budgets taken out of a method's plan on purpose; they no longer count as open runs.
PLAN_DROPPED = {"T8-20M": {65536}, "T8-120M": {65536}}   # stopped; larger budgets come with a later model (T8-3M's 65,536 is being finished, 2026-10-07)
CATALOG_GROUPS = {
    "physics": ["fastsrb", "feynman", "feynman-bonus", "srsd-dummy", "erbench-phybench", "erbench-densities", "physo-astro", "physo-class"],
    "classical": ["nguyen", "keijzer", "korns", "koza", "livermore", "livermore2", "vladislavleva", "jin", "neat", "pagie", "poly", "nonic", "sine", "meier", "r-rationals", "constant", "grammarvae"],
    "synthetic": ["erbench-syneq", "soose-fc", "soose-nc", "soose-wc"]}
NB = 128
IMPROVABILITY = "improvability_val"   # derived here, not by srbf table: it needs the release's pool (derive_improvability)

# key, label, short, group, kind, higher_is_better (None = 1 is ideal / descriptive), tier, format, histogram (lo, hi, transform), description
# Rate metrics are defined for EVERY problem (a failed prediction is a miss). So are the continuous metrics whose range
# has a worst value (WORST below, the overlaps): a failed prediction takes it. Every other continuous metric
# describes the answers that were made -- R^2, a length, a ratio of lengths can be arbitrarily bad --; the page
# marks a point as hollow when fewer problems than the reader's threshold have a value. Ground-truth descriptors cover
# every problem.
# NO WALL-CLOCK METRIC IS PUBLISHED. Seconds measured where a unit happened to run depend on the node, its GPU
# and whatever shared it, so they are not comparable between methods. The only time this benchmark publishes is
# the reference-machine ladder in timing.json, which the site uses for the time AXIS and nothing else.
METRICS = [
    # ---- was the problem solved? rates over every problem ----
    ("numeric_recovery_val", "Numeric Recovery, Validation", "vNRR", "Numeric Recovery", "rate", True, "main", "pct", None,
     "The share of problems where the predicted formula reproduces the 512 held-out points, which the method never saw, almost exactly: its FVU on those points is at most 2^-23 (about 1.2e-7, the precision of a 32-bit float), where FVU, the fraction of variance unexplained, is the mean squared error divided by the variance of the true values. So its typical error is at most 0.035 % of the true values' standard deviation. Short name: vNRR (v for validation, the held-out points)."),
    ("numeric_recovery_fit", "Numeric Recovery, Support", "fNRR", "Numeric Recovery", "rate", True, "more", "pct", None,
     "The same test on the 512 points the method was given (the support points, which it fits). When fNRR is higher than vNRR, some formulas fit the given points but not the held-out ones. Short name: fNRR (f for fit)."),
    ("numeric_recovery_relative_val", "Fits as Well as the Ground Truth, Validation", "GT-Level vNRR", "Numeric Recovery", "rate", True, "more", "pct", None,
     "The share of problems where the predicted formula fits the held-out points at least as well as the true formula does: its FVU is at most the true formula's, and the bar is never stricter than Numeric Recovery's. It differs from Numeric Recovery only where the data are measurements that the true formula does not reproduce exactly."),
    ("numeric_recovery_relative_fit", "Fits as Well as the Ground Truth, Support", "GT-Level fNRR", "Numeric Recovery", "rate", True, "more", "pct", None,
     "The same test on the 512 given points."),
    ("success", "Successful Prediction Rate", "Success", "Numeric Recovery", "rate", True, "more", "pct", None,
     "The share of problems where the method returned a formula that could be evaluated at all: it was produced and parsed, and its numbers were fitted, without an error."),
    ("symbolic_recovery", "Symbolic Recovery: Structure", "SRRs", "Symbolic Recovery", "rate", True, "main", "pct", None,
     "The share of problems where the predicted formula has the same form as the true formula once every number in both is ignored, exponents included: 2.1 sin(x) matches 5 sin(x), and x^2 also matches x^3. Both formulas are first simplified into a standard form (with SimpliPy), so x + y also matches y + x. Short name: SRRs (s for structure)."),
    ("symbolic_recovery_mask_fittable", "Symbolic Recovery: Structure + Exponents", "SRRe", "Symbolic Recovery", "rate", True, "more", "pct", None,
     "Like SRRs, but only the constants a method fits (coefficients, added terms, constants inside functions) are ignored. Exponents and root indices must match exactly: x^2 and x^3 differ, and an exponent of 1.9999 where the true formula has 2 is a miss. Short name: SRRe (e for exponents)."),
    ("symbolic_recovery_mask_none", "Symbolic Recovery: Structure + All Numbers", "SRRa", "Symbolic Recovery", "rate", True, "more", "pct", None,
     "An SRRe match whose formula, with its fitted numbers, also passes Numeric Recovery on the held-out points: the formula itself was found. Short name: SRRa (a for all numbers)."),
    ("skeleton_match_raw", "Raw Symbolic Recovery", "SRRr", "Symbolic Recovery", "rate", True, "more", "pct", None,
     "Like SRRs, but without simplifying first: the predicted formula must be written exactly like the true one, symbol by symbol, with every number ignored. x*x instead of x^2, or a sum in a different order, is a miss. It is the strictest about how a formula is written, and like SRRs it ignores all numbers. Short name: SRRr (r for raw)."),
    # ---- how good is the fit? the predictions that were made ----
    ("log10_fvu_val", "log10 FVU, Validation", "log10 FVU Val", "Fit Error", "cont", False, "main", "num2", (-17.0, 3.0, None),
     "How much of the variation in the 512 held-out points the formula leaves unexplained (FVU: the mean squared error divided by the variance of the true values), on a log10 scale. 0 is no better than always predicting the average, -2 leaves 1 % unexplained, -7 leaves 0.00001 %. The scale stops at -15.65, the precision of a 64-bit float: an exact fit counts there. A formula that blows up has no finite value: the median counts it as worst, the mean leaves it out."),
    ("log10_fvu_fit", "log10 FVU, Support", "log10 FVU Fit", "Fit Error", "cont", False, "more", "num2", (-17.0, 3.0, None),
     "The same on the 512 given points."),
    ("r2_val", "R², Validation", "R² Val", "Fit Error", "cont", True, "more", "num3", (-1.0, 1.0, None),
     "1 - FVU on the held-out points: 1 is a perfect fit, 0 is no better than always predicting the average, and there is no lower limit. A single formula that blows up could decide an average, so the median is shown whichever statistic you choose."),
    ("r2_fit", "R², Support", "R² Fit", "Fit Error", "cont", True, "more", "num3", (-1.0, 1.0, None),
     "The same on the 512 given points. The median is shown whichever statistic you choose."),
    (IMPROVABILITY, "Improvability, Validation", "Improvability", "Fit Error", "cont", False, "main", "pct", (-1.0, 1.0, None),
     "How far the formula's error on the held-out points is from the best error any method of this release reaches on the "
     "same points, at any budget: (e - e_best) / e, where e is the root mean squared error (Erickson et al. 2025; the mean "
     "over problems is the Mean Improvability). 0 % is the best of the release, 100 % a formula that fails "
     "or blows up. Two formulas that both reproduce the points within float32 precision (FVU at most 2^-23) tie. The best "
     "is taken over this release's methods without the Oracle; where the Oracle beats the best, it scores below 0 %, "
     "down to -100 %: the share of the best error it saves. Problems without held-out points have no value."),
    # ---- comparisons of the prediction with the ground truth ----
    ("mdl_ratio", "MDL Ratio", "MDL Ratio", "Size Compared to the Ground Truth", "cont", None, "main", "ratio", (-4.0, 4.0, "log2"),
     "The length of the predicted formula in bits divided by the length of the true formula. Length in bits (MDL, minimum description length) is how many bits it takes to write the formula down, including the digits of its numbers, measured by SimpliPy on each formula exactly as written, nothing simplified. 1 means as long as the true formula, 2 twice as long. Means are taken on a log scale, so ×2 and ×0.5 cancel."),
    ("expr_length_ratio", "Token Count Ratio", "Token Ratio", "Size Compared to the Ground Truth", "cont", None, "main", "ratio", (-4.0, 4.0, "log2"),
     "The number of symbols in the predicted formula divided by the number in the simplified true formula; every operator, variable and number counts as one symbol. 1 means the same length. Means are taken on a log scale, so ×2 and ×0.5 cancel."),
    ("expr_length_ratio_abserr", "Token Count Mismatch", "|log2 Ratio|", "Size Compared to the Ground Truth", "cont", False, "more", "num2", (0.0, 4.0, None),
     "How far the Token Count Ratio is from 1, in doublings: 0 when both formulas have the same number of symbols, 1 when one has twice as many as the other."),
    ("n_constants_ratio", "Constant Count Ratio", "Constants Ratio", "Size Compared to the Ground Truth", "cont", None, "more", "ratio", (-4.0, 4.0, "log2"),
     "The number of constants (fitted numbers) in the predicted formula divided by the number in the true formula, for problems whose true formula has at least one constant. Means are taken on a log scale, so ×2 and ×0.5 cancel."),
    ("n_constants_delta", "Constant Count Difference", "Constants Diff.", "Size Compared to the Ground Truth", "cont", None, "more", "num1", (-16.0, 16.0, None),
     "The number of constants in the predicted formula minus the number in the true formula."),
    ("total_nestedness_delta", "Function Nesting Difference", "Nesting Diff.", "Size Compared to the Ground Truth", "cont", None, "more", "num1", (-8.0, 8.0, None),
     "The function nesting of the predicted formula minus that of the true formula (see Function Nesting of the Prediction)."),
    ("f1_score", "Token Overlap, F1", "Token F1", "Similarity to the Ground Truth", "cont", True, "more", "num3", (0.0, 1.0, None),
     "How well the symbols of the two formulas overlap, ignoring order and repeats, with every number counted as the same placeholder symbol. F1 combines Precision and Recall below (their harmonic mean); 1 means both formulas use exactly the same symbols."),
    ("precision_score", "Token Overlap, Precision", "Token Precision", "Similarity to the Ground Truth", "cont", True, "more", "num3", (0.0, 1.0, None),
     "The share of the distinct symbols in the predicted formula that also occur in the simplified true formula."),
    ("recall_score", "Token Overlap, Recall", "Token Recall", "Similarity to the Ground Truth", "cont", True, "more", "num3", (0.0, 1.0, None),
     "The share of the distinct symbols in the simplified true formula that also occur in the predicted formula."),
    ("f1_score_unique_variables", "Variable Overlap, F1", "Variables F1", "Similarity to the Ground Truth", "cont", True, "more", "num3", (0.0, 1.0, None),
     "The same as Token Overlap, F1, for the input variables alone: 1 means both formulas use exactly the same variables."),
    ("precision_unique_variables", "Variable Overlap, Precision", "Variables Prec.", "Similarity to the Ground Truth", "cont", True, "more", "num3", (0.0, 1.0, None),
     "The share of the variables in the predicted formula that the true formula also uses."),
    ("recall_unique_variables", "Variable Overlap, Recall", "Variables Recall", "Similarity to the Ground Truth", "cont", True, "more", "num3", (0.0, 1.0, None),
     "The share of the variables in the true formula that the predicted formula also uses."),
    ("edit_distance", "Levenshtein Edit Distance", "Levenshtein", "Similarity to the Ground Truth", "cont", False, "more", "num1", (0.0, 64.0, None),
     "How many symbols must be inserted, deleted or replaced to turn the predicted formula into the simplified true formula (Levenshtein distance). Both are written as sequences of symbols with each operator before its arguments, and every number as the same placeholder."),
    ("edit_distance_norm", "Levenshtein Edit Distance, Normalized", "Levenshtein Norm.", "Similarity to the Ground Truth", "cont", False, "more", "num3", (0.0, 1.0, None),
     "The Levenshtein distance divided by the number of symbols in the longer formula: 0 means identical, 1 means every symbol differs."),
    ("zss_edit_distance", "Tree Edit Distance", "Tree Edit Dist.", "Similarity to the Ground Truth", "cont", False, "more", "num1", (0.0, 128.0, None),
     "The cost of turning the predicted formula's tree into the simplified true formula's tree by inserting, deleting or renaming nodes (Zhang-Shasha tree edit distance). In such a tree each operator is a node, and its arguments are its children. The cost follows the spelling of the node names: each step costs the number of characters it changes, so deleting sin costs 3 and renaming sin to tan costs 2."),
    # ---- properties of ONE expression, the prediction or the ground truth: no comparison ----
    ("predicted_mdl", "MDL of the Prediction", "Prediction MDL", "Expression Properties", "cont", False, "more", "num1", (0.0, 256.0, None),
     "The length of the predicted formula in bits: how many bits it takes to write the formula down (MDL, minimum description length), measured by SimpliPy on the formula exactly as the method wrote it, nothing simplified."),
    ("ground_truth_mdl", "MDL of the Ground Truth", "GT MDL", "Expression Properties", "cont", None, "more", "num1", (0.0, 256.0, None),
     "The length of the true formula in bits, measured the same way, on the formula as its benchmark writes it."),
    ("predicted_skeleton_prefix_length", "Token Count of the Prediction", "Prediction Tokens", "Expression Properties", "cont", False, "more", "num1", (0.0, 64.0, None),
     "The number of symbols in the predicted formula; every operator, variable and number counts as one."),
    ("skeleton_length", "Token Count of the Ground Truth", "GT Tokens", "Expression Properties", "cont", None, "more", "num1", (0.0, 64.0, None),
     "The number of symbols in the simplified true formula."),
    ("predicted_n_constants", "Constant Count of the Prediction", "Prediction Constants", "Expression Properties", "cont", False, "more", "num1", (0.0, 32.0, None),
     "How many constants the method fitted in its formula."),
    ("n_constants", "Constant Count of the Ground Truth", "GT Constants", "Expression Properties", "cont", None, "more", "num1", (0.0, 32.0, None),
     "How many constants the true formula has."),
    ("predicted_total_nestedness", "Function Nesting of the Prediction", "Prediction Nesting", "Expression Properties", "cont", False, "more", "num1", (0.0, 16.0, None),
     "How deeply functions sit inside each other in the predicted formula: the most functions on any path from the outside to a variable. sin(x) counts 1, sin(log(x)) 2, sin(x) + log(x) 1 and sin(x + log(y)) 2."),
    ("total_nestedness", "Function Nesting of the Ground Truth", "GT Nesting", "Expression Properties", "cont", None, "more", "num1", (0.0, 16.0, None),
     "The same for the true formula."),
    ("n_variables", "Variable Count of the Ground Truth", "GT Variables", "Expression Properties", "cont", None, "more", "num1", (0.0, 16.0, None),
     "How many input variables the true formula uses."),
    # ---- what the method reports about its own choice ----
    ("predicted_log_prob", "Log-Probability of the Prediction", "Log-Prob", "Method Internals", "cont", True, "more", "num1", (-64.0, 0.0, None),
     "How probable the chosen formula was under the Flash-ANSR model itself, given the data: the logarithm of the probability of its sequence of symbols. Longer formulas have lower values. Only the Flash-ANSR models report it."),
    # flash-ansr stores its two-part code divided by (n/2) log2 10 (scoring.two_part_strength): the order of the code, on the
    # scale of log10 FVU -- checked on 91,524 T8-120M rows, (score - log10 FVU) / bits = 2 / (512 log2 10) to every digit
    ("predicted_score", "Selection Score", "Score", "Method Internals", "cont", False, "more", "num2", (-17.0, 3.0, None),
     "The score by which Flash-ANSR chose its formula, on the scale of log10 FVU: its two-part code, (n/2) log2 FVU plus the formula's length in bits, divided by (n/2) log2 10. That is the formula's log10 FVU on the n given points plus 2 / (n log2 10) per bit of its length, about 0.0012 per bit at 512 points, so an exact fit 80 bits long scores about -15.56. Lower is better. Only the Flash-ANSR entries report it."),
    ("predicted_pareto_rank", "Pareto Rank of the Prediction", "Pareto Rank", "Method Internals", "cont", False, "more", "num1", (0.0, 64.0, None),
     "Where the chosen formula stands among Flash-ANSR's candidates when they are compared by error and length together. 0 means no other candidate is both more accurate and shorter. 1 means that holds once the candidates at 0 are set aside, and so on. Only the Flash-ANSR entries report it.")]
# A metric that repeats another in EVERY published cell says nothing of its own, so the menu does not list it (its
# numbers stay in the cells). Recovery relative to the ground truth is numeric recovery wherever the targets are
# computed from the ground truth (reference FVU = 0); it is a metric of its own only once a catalog of measured data is in.
# The continuous metrics whose range has a worst value, and that value: a failed prediction takes it, so these are
# read over every problem (the rows carry the value already: srbf.result_processing.WORST_VALUE, checked by the tests).
# The reader may leave the failed predictions out instead. Nothing is exported twice for that: a cell names how many
# of its values were filled in ("w"), and the page takes that many off the sums and out of the histogram bin of the
# worst value. Only a paired contrast cannot be undone that way, so it ships in both readings (key + ANSWERED).
WORST = {"f1_score": 0.0, "precision_score": 0.0, "recall_score": 0.0,
         "f1_score_unique_variables": 0.0, "precision_unique_variables": 0.0, "recall_unique_variables": 0.0}
# Metrics without a bound on the bad side AND with a heavy tail there: one answer decides a mean, so the page reads
# the median whatever the reader chose. R^2 = 1 - FVU is a monotone map of the FVU, so near 1, where its own linear
# histogram cannot tell 0.99 from 0.9999, and below the histogram's lower end, the page reads the order statistic from
# the log10 FVU histogram instead (bins of 0.16 decades).
MEDIAN_ONLY = {"r2_val": "log10_fvu_val", "r2_fit": "log10_fvu_fit"}
# A metric that is undefined for some problems whatever the method does: the problems it could be defined for are the base of
# its share of valid results. (The constant-count ratio needs a ground truth with at least one constant.)
ELIGIBLE = {"n_constants_ratio": lambda row: bool(row.get("n_constants"))}
# Properties of the ground truth alone: defined for every problem with a ground truth, whatever the method did.
EVERY_PROBLEM = {"ground_truth_mdl", "skeleton_length", "n_constants", "total_nestedness", "n_variables"}
# Unbounded metrics a failed run takes the worst value of, in the medians, distributions, ranks and comparisons (owner
# 2026-09-27); their means leave failures out, as ruled.
UNBOUNDED_WORST = {"log10_fvu_val": math.inf, "log10_fvu_fit": math.inf, "r2_val": -math.inf, "r2_fit": -math.inf}
# Comparisons read two recovered predictions as a tie (owner 2026-09-27): FVU <= 2^-23 is Numeric Recovery, so a log10
# FVU is read no lower than log10(2^-23), and an R^2 no higher than 1 - 2^-23. {key: (floor, higher is better)}
RECOVERY_FLOOR = {"log10_fvu_val": (math.log10(2.0 ** -23), False), "log10_fvu_fit": (math.log10(2.0 ** -23), False),
                  "r2_val": (1.0 - 2.0 ** -23, True), "r2_fit": (1.0 - 2.0 ** -23, True)}
# A value a method writes where it did not compute the metric: a placeholder, read as no value. Flash-ANSR ranks by a
# single score unless told to rank by Pareto fronts, and then writes -1 for the front (flash_ansr.scoring.
# PARETO_RANK_NOT_COMPUTED; srbf passes it through: "-1 unless ranked by pareto").
NOT_COMPUTED = {"predicted_pareto_rank": -1.0}
ANSWERED = "@answered"   # suffix of a paired contrast taken over the problems BOTH methods have a prediction for
COPY_OF = {"numeric_recovery_relative_val": "numeric_recovery_val", "numeric_recovery_relative_fit": "numeric_recovery_fit"}


def listed_metrics(cells: dict[str, Any]) -> list[dict[str, Any]]:
    """The metric registry without the entries that copy another metric in every cell of `cells`, and, once the
    release has results, without a method's own report on its choice (Method Internals) that no cell holds: no
    method of the release reports it (a Pareto rank without a Pareto ranking)."""
    held = [cell.get("m") or {} for per_catalog in cells.values() for per_rung in per_catalog.values() for cell in per_rung.values()]
    present = {k for m in held for k in m}

    def unreported(entry: dict[str, Any]) -> bool:
        return bool(held) and entry["group"] == "Method Internals" and entry["key"] not in present

    def copies(key: str, of: str) -> bool:
        seen = False
        for per_catalog in cells.values():
            for per_rung in per_catalog.values():
                for cell in per_rung.values():
                    m = cell.get("m") or {}
                    if key in m or of in m:
                        seen = True
                        if m.get(key) != m.get(of):
                            return False
        return seen
    return [m for m in registry_json() if not unreported(m) and not (m["key"] in COPY_OF and copies(m["key"], COPY_OF[m["key"]]))]


RATE_KEYS = [m[0] for m in METRICS if m[4] == "rate"]
#: Rates that are not defined for a run: the validation rates of a problem without validation points (a data catalog
#: whose authors give no test split, owner 2026-10-17), and the numeric rates of a split whose target is the same value
#: on every point (owner 2026-11-03). srbf's table leaves them empty, and every summary leaves the problem out of them.
VALIDATION_RATES = {"numeric_recovery_val", "numeric_recovery_relative_val", "symbolic_recovery_mask_none"}
FIT_RATES = {"numeric_recovery_fit", "numeric_recovery_relative_fit"}
#: Every metric a split's points decide: undefined for a run without them, or with a target without variance.
VALIDATION_KEYS = VALIDATION_RATES | {"log10_fvu_val", "r2_val"}
FIT_KEYS = FIT_RATES | {"log10_fvu_fit", "r2_fit"}
#: The rates that compare with the ground truth: undefined for a problem without one (gt_kind "none": measured data
#: without a formula), and the table leaves them empty there. A table written before the gt_kind column holds no such
#: mark, and reads as before.
GROUND_TRUTH_RATES = {"symbolic_recovery", "symbolic_recovery_mask_fittable", "symbolic_recovery_mask_none",
                      "numeric_recovery_relative_val", "numeric_recovery_relative_fit", "skeleton_match_raw"}
#: Every metric that compares with the ground truth: no value and no worst value for a problem without one.
GROUND_TRUTH_KEYS = GROUND_TRUTH_RATES | set(WORST) | {
    "mdl_ratio", "edit_distance", "edit_distance_norm", "zss_edit_distance", "expr_length_ratio", "expr_length_ratio_abserr",
    "n_constants_ratio", "n_constants_delta", "total_nestedness_delta"}


def problem_share(runs: list[Mapping[str, Any]], key: str) -> float | None:
    """A problem's share of hits over the runs where the rate is defined; None where it is defined for none."""
    defined = [r[key] for r in runs if r[key] is not None]
    return sum(1.0 if v else 0.0 for v in defined) / len(defined) if defined else None


CONT_KEYS = [m[0] for m in METRICS if m[4] == "cont"]
HIST_SPECS = {m[0]: m[8] for m in METRICS if m[8]}
METRIC_HIGHER = {m[0]: m[5] for m in METRICS}
PAIRED_KEYS = ["numeric_recovery_val", "symbolic_recovery", "success", "log10_fvu_val", "mdl_ratio", "expr_length_ratio", "f1_score"]
# The Ranks view: within every problem the methods are placed 1st, 2nd, ... on one continuous metric, a method without a
# usable prediction last. A mean rank over any set of problems and any roster of methods follows from PAIRWISE outcomes alone
# (rank_i = 1 + sum_j P(j beats i)), and the page averages each pair's chance over catalogs, so that is what ships:
# per pair x catalog x slot, [n problems, then the sum and sum of squares of the first method's per-problem superiority
# per rank key] (owner 2026-09-27). A slot is a rung
# ("64": both methods at that rung) or a time budget ("t3": each method at its largest rung the reference machine
# timed at or under 3 s per problem). The first key is the primary league.
# Every metric that says how good a prediction is can rank: the rates (a hit beats a miss), and every continuous metric
# with a direction or an ideal. Not ranked: R^2, which orders the predictions exactly as the FVU does; the properties of
# the ground truth, the same for every method; and the scores a method gives its own predictions (log-probability,
# selection score, Pareto rank), which mean something else for every method.
RANK_KEYS = ["log10_fvu_val",
             "numeric_recovery_val", "numeric_recovery_fit", "numeric_recovery_relative_val", "numeric_recovery_relative_fit", "success",
             "symbolic_recovery", "symbolic_recovery_mask_fittable", "symbolic_recovery_mask_none", "skeleton_match_raw",
             "log10_fvu_fit",
             "mdl_ratio", "expr_length_ratio", "expr_length_ratio_abserr", "n_constants_ratio", "n_constants_delta", "total_nestedness_delta",
             "f1_score", "precision_score", "recall_score", "f1_score_unique_variables", "precision_unique_variables", "recall_unique_variables",
             "edit_distance", "edit_distance_norm", "zss_edit_distance",
             "predicted_mdl", "predicted_skeleton_prefix_length", "predicted_n_constants", "predicted_total_nestedness"]
# The value a comparison with the ground truth ideally takes, for the metrics without a better direction: a ratio is best
# at 1, a difference at 0.
IDEAL = {"mdl_ratio": 1.0, "expr_length_ratio": 1.0, "n_constants_ratio": 1.0, "n_constants_delta": 0.0, "total_nestedness_delta": 0.0}
TIME_BUDGETS = [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]
# The time slots the Ranks and Paired charts are drawn at (ranks/, paired/): a grid dense enough that a method timed over
# less than a decade still has several points against another -- the R10 preferred numbers, ten per decade, from 0.1 to
# 1000 s -- and every time limit of TIME_BUDGETS (which stays the list the time controls snap to).
R10 = ["1", "1.25", "1.6", "2", "2.5", "3.15", "4", "5", "6.3", "8"]
TIME_SLOTS = sorted({float(f"{m}e{e}") for e in range(-1, 3) for m in R10} | {1000.0} | {float(t) for t in TIME_BUDGETS})


def registry_json() -> list[dict[str, Any]]:
    out = []
    for k, label, short, group, kind, higher, tier, fmt, hist, desc in METRICS:
        m: dict[str, Any] = {"key": k, "label": label, "short": short, "group": group, "kind": kind, "higher": higher, "tier": tier, "fmt": fmt, "desc": desc}
        if hist:
            m["hist"] = {"lo": hist[0], "hi": hist[1], "tf": hist[2]}
        if k in WORST:
            m["worst"] = WORST[k]
        if k in IDEAL:
            m["ideal"] = IDEAL[k]
        if k in MEDIAN_ONLY:
            m["median_via"] = MEDIAN_ONLY[k]
        if k in EVERY_PROBLEM:
            m["every"] = True
        if kind == "cont" and hist:
            m["pp"] = pp_spec(k)   # its grid in the per-problem files (the Correlation view)
        out.append(m)
    return out


# ---- reading rows -----------------------------------------------------------------------------------------------
def fnum(s: str | None) -> float | None:
    if s is None or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


#: The metrics a row holds, in the order a dict of them would iterate (a rate and a value of the same name: one entry).
ROW_KEYS = list(dict.fromkeys(RATE_KEYS + CONT_KEYS))
_ROW_INDEX = {k: i for i, k in enumerate(ROW_KEYS)}


class Row(Mapping[str, Any]):
    """One judged row's metrics, read-only: ``{metric: float | None}`` for every key of ROW_KEYS.

    The values sit in one array of doubles and a bit mask marks the missing ones (None stays None, NaN stays NaN).
    A dict per row took 1.85 kB, 5.3 GB for the board's 2.85 million rows (2026-10-09), and the machine's memory guard
    stopped the export; a Row takes about a quarter of that."""

    __slots__ = ("_values", "_missing", "_undefined")

    def __init__(self, values: Mapping[str, float | None], undefined: Iterable[str] = ()) -> None:
        self._values = array("d", [0.0]) * len(ROW_KEYS)   # allocated exactly (array("d", bytes(...)) over-allocates)
        missing = 0
        for i, k in enumerate(ROW_KEYS):
            v = values.get(k)
            if v is None:
                missing |= 1 << i
            else:
                self._values[i] = v
        self._missing = missing
        # the metrics not defined for this run's problem whatever the method did (load_rows): no worst value there
        self._undefined = sum(1 << _ROW_INDEX[k] for k in set(undefined) if k in _ROW_INDEX)

    def defined(self, key: str) -> bool:
        """Whether `key` is defined for the run's problem: False for a metric the problem cannot have (no validation
        points, a target without variance), where a failed run takes no worst value either."""
        i = _ROW_INDEX.get(key)
        return i is None or not self._undefined >> i & 1

    def __getitem__(self, key: str) -> float | None:
        i = _ROW_INDEX[key]
        return None if self._missing >> i & 1 else self._values[i]

    def get(self, key: str, default: Any = None) -> Any:
        i = _ROW_INDEX.get(key)
        if i is None:
            return default
        return None if self._missing >> i & 1 else self._values[i]

    def __contains__(self, key: object) -> bool:
        return key in _ROW_INDEX

    def derive(self, key: str, value: float | None) -> None:
        """Set a value the export derives from other rows (derive_improvability); the judged values stay as read."""
        i = _ROW_INDEX[key]
        if value is None:
            self._missing |= 1 << i
        else:
            self._values[i] = value
            self._missing &= ~(1 << i)

    def __iter__(self) -> Any:
        return iter(ROW_KEYS)

    def __len__(self) -> int:
        return len(ROW_KEYS)

    def __repr__(self) -> str:
        return f"Row({dict(self)!r})"


Rows = dict[tuple[int, int], Row]   # (draw, row) -> {metric: value}


def defined(run: Mapping[str, Any], key: str) -> bool:
    """Whether `key` is defined for the run's problem (:meth:`Row.defined`); a plain mapping holds no such mark."""
    test = getattr(run, "defined", None)
    return True if test is None else bool(test(key))


def takes_worst(run: Mapping[str, Any], key: str) -> bool:
    """Whether a run counts at the worst value of an unbounded metric (UNBOUNDED_WORST): it failed, has no value, and
    the metric is defined for its problem. A problem without validation points has no validation FVU for any run."""
    v = run.get(key)
    return ((v is None or (isinstance(v, float) and math.isnan(v))) and key in UNBOUNDED_WORST and not run.get("success")
            and defined(run, key))


def load_rows(root: str, benchmarks: dict[str, str] | None = None,
              subsets: dict[str, dict[int, str]] | None = None, strict: bool = False,
              types: dict[str, dict[int, str]] | None = None,
              inputs: dict[tuple[str, str, int], list[int]] | None = None) -> dict[str, dict[tuple[str, int], Rows]]:
    """{method: {(catalog, rung): {(draw, row): {metric: value}}}}: every draw the rows carry (a model is run twice
    with different seeds; a cell averages each problem's runs, see problems_of).

    ``benchmarks``, when given, is filled with {catalog: benchmark} from the rows' benchmark column (srbf table): the
    benchmark each catalog belongs to, which the page averages over. A catalog whose rows name none (rows written
    before the column) is a benchmark of its own; a catalog the rows place in two benchmarks is an error.
    ``subsets``, when given, is filled with {catalog: {row: subset}} from the rows' subset column, where they name one:
    the subset of its benchmark a problem belongs to (problems within subsets within benchmarks); a problem the rows
    place in two subsets is an error. ``types``, when given, is filled the same way from the rows' problem_type column
    (the problem's type: synthetic, scientific, handcrafted or measured), where they name one. With ``strict`` (the
    release's default), a row that names no benchmark, no subset or no problem type is refused: its catalog was not
    read when the table was written (an older table, or srbf table --lenient-metadata), and what publishes must not
    fall back to the catalog's name, nor count a problem as untyped. ``inputs``, when given, is filled with
    {(method, catalog, rung): [runs that read fewer input columns than the problem has, runs that say how many they
    read]} from the rows' n_inputs_used and n_inputs columns."""
    data: dict[str, dict[tuple[str, int], Rows]] = defaultdict(lambda: defaultdict(dict))
    files = sorted(set(glob.glob(os.path.join(root, "rows_full_*.csv")) + glob.glob(os.path.join(root, "*_rows_full.csv"))))
    unnamed: dict[str, set[str]] = defaultdict(set)   # catalog -> the columns its rows leave empty
    for path in files:
        with open(path) as fh:
            for r in csv.DictReader(fh):
                if strict:
                    for column in ("benchmark", "subset", "problem_type"):
                        if not r.get(column):
                            unnamed[r["catalog"]].add(column)
                vals: dict[str, float | None] = {}
                no_val = fnum(r.get("n_validation")) == 0 or fnum(r.get("constant_target_val")) == 1
                no_fit = fnum(r.get("constant_target_fit")) == 1
                no_gt = r.get("gt_kind") == "none"
                undefined = ((VALIDATION_KEYS if no_val else set()) | (FIT_KEYS if no_fit else set())
                             | (GROUND_TRUTH_KEYS if no_gt else set()))
                for k in RATE_KEYS:
                    v = fnum(r.get(k))
                    if v is None and ((no_val and k in VALIDATION_RATES) or (no_fit and k in FIT_RATES)
                                      or (no_gt and k in GROUND_TRUTH_RATES)):
                        vals[k] = None   # not defined for this run (no test split, a target without variance, no ground
                        continue         # truth): not a miss
                    vals[k] = (0.0 if v is None else v) if k in r else None   # a column these rows do not have is no rate of 0
                for k in CONT_KEYS:
                    v = fnum(r.get(k))
                    vals[k] = None if v is not None and NOT_COMPUTED.get(k) == v else v
                data[r["model"]][(r["catalog"], int(r["rung"]))][(int(r.get("draw") or 1), int(r["row"]))] = Row(vals, undefined)
                used = fnum(r.get("n_inputs_used"))
                if inputs is not None and used is not None:
                    given = fnum(r.get("n_inputs"))
                    count = inputs.setdefault((r["model"], r["catalog"], int(r["rung"])), [0, 0])
                    count[0] += int(given is not None and used < given)
                    count[1] += 1
                if benchmarks is not None:
                    catalog = r["catalog"]
                    bench = benchmarks.setdefault(catalog, r.get("benchmark") or catalog)
                    if bench != (r.get("benchmark") or catalog):
                        raise ValueError(f"{path}: catalog {catalog!r} is in two benchmarks, {bench!r} and {r.get('benchmark')!r}")
                if subsets is not None and r.get("subset"):
                    row = int(r["row"])
                    if subsets.setdefault(r["catalog"], {}).setdefault(row, r["subset"]) != r["subset"]:
                        raise ValueError(f"{path}: problem {row} of catalog {r['catalog']!r} is in two subsets, "
                                         f"{subsets[r['catalog']][row]!r} and {r['subset']!r}")
                if types is not None and r.get("problem_type"):
                    row = int(r["row"])
                    if types.setdefault(r["catalog"], {}).setdefault(row, r["problem_type"]) != r["problem_type"]:
                        raise ValueError(f"{path}: problem {row} of catalog {r['catalog']!r} has two problem types, "
                                         f"{types[r['catalog']][row]!r} and {r['problem_type']!r}")
    if unnamed:
        listed = "; ".join(f"{c} (no {' and no '.join(sorted(cols))})" for c, cols in sorted(unnamed.items()))
        raise ValueError(f"the rows of {len(unnamed)} catalog(s) name no benchmark, subset or problem type: {listed}. "
                         "Write the table with srbf table, which reads them from the catalogs, or pass "
                         "--lenient-metadata to take each catalog's name instead and count its problems as untyped")
    return data


# ---- subsets and problem types: the levels between a benchmark and its problems -------------------------------------
# A catalog whose problems lie in several subsets of their benchmark (the authors' parts of it), or in several problem
# types, is averaged part by part, a part being the problems of one subset and one type (benchmarks > types > subsets >
# problems, srbf.aggregate). Its cells, histograms and pair cells are written once more per part under
# "<catalog>/<part>", from its rows restricted to that part, so the page combines them like any cell; its pv/ and pp/
# files stay per catalog, and the page picks a part's problems out of them by "subset_rows".
PART_SEP = "/"
#: Between a subset's name and its type's in the name of a part, where one subset of a catalog spans two types.
TYPE_SEP = ":"
#: The problem types (srbf.aggregate.PROBLEM_TYPES), and the group of a problem without one.
PROBLEM_TYPES = ("synthetic", "scientific", "handcrafted", "measured")
UNTYPED = "untyped"


def catalog_subsets(subsets: Mapping[str, Mapping[int, str]], sizes: Mapping[str, int],
                    types: Mapping[str, Mapping[int, str]] | None = None,
                    held: Mapping[str, Iterable[int]] | None = None) -> dict[str, dict[str, Any]]:
    """{catalog: {"subsets": [part names], "rows": [each row's index into them], "types": [each part's problem type]}}
    for the catalogs of several parts, a part being the problems of one subset and one problem type (a problem the
    rows name no subset for is in the subset named after its catalog; one they name no type for is untyped, None),
    named after its subset, or "<subset>:<type>" where its subset spans two types ("names": each part's subset, then);
    and {catalog: {"subset": name, "type": type}} for a catalog all of whose problems lie in one part (each key only
    where it names something: a subset named otherwise than its catalog, a type).

    ``held`` names the rows the table holds of each catalog (default: every row). A row it does not hold (a catalog
    run on a shard, or still running) is in no part, its "rows" entry None: the table does not say its subset or type,
    and taking it for an untyped problem of the subset named after its catalog would make a part without rows."""
    out: dict[str, dict[str, Any]] = {}
    held_rows = {c: set(rows) for c, rows in held.items()} if held is not None else None
    for c in sorted(set(subsets) | set(types or {})):
        by_row = subsets.get(c, {})
        kinds = (types or {}).get(c, {})
        slashed = sorted({x for x in by_row.values() if PART_SEP in x})
        if slashed:   # the page keys a part's cells "<catalog>/<part>"
            raise ValueError(f"catalog {c!r}: subsets may not contain {PART_SEP!r}: {slashed}")
        odd = sorted({t for t in kinds.values() if t not in PROBLEM_TYPES})
        if odd:
            raise ValueError(f"catalog {c!r}: problem types must be among {PROBLEM_TYPES}, not {odd}")
        n = max(sizes.get(c, 0), max(by_row, default=-1) + 1, max(kinds, default=-1) + 1)
        rows_held = held_rows.get(c, set()) if held_rows is not None else range(n)
        labels = [(by_row.get(i, c), kinds.get(i)) if i in rows_held else None for i in range(n)]
        combos = list(dict.fromkeys(x for x in labels if x is not None))
        if len(combos) > 1:
            spans = {u for u in {u for u, _ in combos} if sum(1 for v, _ in combos if v == u) > 1}
            names = [f"{u}{TYPE_SEP}{t or UNTYPED}" if u in spans else u for u, t in combos]
            if len(set(names)) < len(names):
                raise ValueError(f"catalog {c!r}: its parts' names collide: {names}")
            out[c] = {"subsets": names, "rows": [None if x is None else combos.index(x) for x in labels],
                      "types": [t for _, t in combos]}
            if spans:
                out[c]["names"] = [u for u, _ in combos]
        elif combos:
            one: dict[str, Any] = {}
            if combos[0][0] != c:
                one["subset"] = combos[0][0]
            if combos[0][1]:
                one["type"] = combos[0][1]
            if one:
                out[c] = one
    return out


def part_cells(data: dict[str, dict[tuple[str, int], Rows]], parts: Mapping[str, Mapping[str, Any]]
               ) -> tuple[dict[str, dict[tuple[str, int], Rows]], dict[str, int]]:
    """The rows of every catalog of several subsets, cut by subset: ({method: {("<catalog>/<subset>", rung): rows}},
    {"<catalog>/<subset>": its problems}). A row keeps its (draw, row) key."""
    out: dict[str, dict[tuple[str, int], Rows]] = defaultdict(dict)
    sizes: dict[str, int] = {}
    for c, p in parts.items():
        if "subsets" not in p:
            continue
        for i, name in enumerate(p["subsets"]):
            sizes[c + PART_SEP + name] = sum(1 for j in p["rows"] if j == i)
    for m, cells in data.items():
        for (c, r), rows in cells.items():
            split = parts.get(c)
            if not split or "subsets" not in split:
                continue
            for i, name in enumerate(split["subsets"]):
                keep = {k: v for k, v in rows.items() if (k[1] if isinstance(k, tuple) else k) < len(split["rows"])
                        and split["rows"][k[1] if isinstance(k, tuple) else k] == i}
                if keep:
                    out[m][(c + PART_SEP + name, r)] = keep
    return dict(out), sizes


def with_part_places(at: dict[str, dict[str, dict[str, list[float]]]], parts: Mapping[str, Mapping[str, Any]],
                     data: Mapping[str, Mapping[tuple[str, int], Any]] | None = None
                     ) -> dict[str, dict[str, dict[str, list[float]]]]:
    """The brackets of `at` (brackets()) with every subset of a catalog placed where its catalog is: where the method
    holds rows of that subset at both rungs of the bracket, when ``data`` (part_cells' cells, with the catalogs') is
    given. A method that ran only some of a catalog's problems may hold none of one subset."""
    def holds(m: str, part: str, b: list[float]) -> bool:
        return data is None or ((part, int(b[0])) in data.get(m, {}) and (part, int(b[1])) in data.get(m, {}))

    return {m: {slot: {**per, **{c + PART_SEP + name: b for c, b in per.items() for name in parts.get(c, {}).get("subsets", [])
                                 if holds(m, c + PART_SEP + name, b)}}
                for slot, per in by_slot.items()} for m, by_slot in at.items()}


def improvability_pool(public: list[str]) -> list[str]:
    """The methods whose best error improvability is measured against: the release's public methods, without the
    references (group "reference": the Oracle is given the true formula)."""
    group = {m[0]: m[4] for m in METHODS}
    return [k for k in public if group.get(k) != "reference"]


def derive_improvability(data: dict[str, dict[tuple[str, int], Rows]], pool: list[str], usable_cell: Any) -> None:
    """Every run's improvability (scripts/improvability.py): its validation error against the best error the POOL
    reaches on the same problem and draw (the same held-out points), at any published budget. The pool is the
    release's public methods (improvability_pool), so a private method never moves a public number; a failed run is 1 (its error is
    unbounded); a run on a problem without held-out points, or one no pool method answered, has no value."""
    best: dict[tuple[str, tuple[int, int]], float] = {}
    for key in pool:
        for (c, r), rows in data.get(key, {}).items():
            if not usable_cell(key, r):
                continue
            for k, row in rows.items():
                e = validation_error(row["log10_fvu_val"], bool(row["success"]))
                if e is not None and math.isfinite(e) and e < best.get((c, k), math.inf):
                    best[(c, k)] = e
    for cells in data.values():
        for (c, _r), rows in cells.items():
            for k, row in rows.items():
                row.derive(IMPROVABILITY, improvability(validation_error(row["log10_fvu_val"], bool(row["success"])),
                                                        best.get((c, k))))


# ---- the formulas themselves: the Predictions view ----------------------------------------------------------------
# One file per method x problem set x budget x run x block of PRED_BLOCK problems, written only once that run of the
# cell is complete: a finished file never changes, so the repository grows by each formula once. The ground truth has
# its own files per problem set and block.
PRED_BLOCK = 500
PRED_NUMERIC, PRED_SYMBOLIC = 1, 2   # the flags stored with a prediction


def round_prefix(expr: str) -> str:
    """A prefix expression with every number at 4 significant digits (integers as written): what the page shows."""
    out = []
    for t in expr.split():
        if t.lstrip("-").isdigit():
            out.append(t)
            continue
        try:
            v = float(t)
        except ValueError:
            out.append(t)
            continue
        out.append(f"{v:.4g}" if math.isfinite(v) else t)
    return " ".join(out)


Expressions = dict[tuple[str, str, int, int], dict[int, list[Any] | None]]


def load_expressions(root: str, keys: list[str]) -> tuple[Expressions, dict[str, dict[int, str | None]]]:
    """(pred, truth): pred[(method, catalog, rung, draw)][row] = [expression, flags] for the methods in `keys`, and
    truth[catalog][row] = the ground truth's expression as the benchmark states it, unrounded (the page rounds it; the
    canonical form is computed from it), None for a problem that states none (measured data). Both are empty when the
    rows carry no expressions (a table written before `srbf table` stored them)."""
    pred: Expressions = defaultdict(dict)
    truth: dict[str, dict[int, str | None]] = defaultdict(dict)
    want = set(keys)
    files = sorted(set(glob.glob(os.path.join(root, "rows_full_*.csv")) + glob.glob(os.path.join(root, "*_rows_full.csv"))))
    for path in files:
        with open(path) as fh:
            rd = csv.reader(fh)
            head = next(rd, [])
            if "predicted_expression" not in head:
                continue
            names = ("model", "draw", "catalog", "rung", "row", "success", "numeric_recovery_val", "symbolic_recovery",
                     "predicted_expression", "ground_truth_expression")
            at = {k: head.index(k) for k in names}
            for r in rd:
                cat, row = r[at["catalog"]], int(r[at["row"]])
                gt = r[at["ground_truth_expression"]]
                if truth[cat].get(row) is None:
                    truth[cat][row] = gt or None
                if r[at["model"]] not in want:
                    continue
                expr = r[at["predicted_expression"]] if r[at["success"]] in ("1", "1.0") else ""
                numeric, symbolic = r[at["numeric_recovery_val"]] in ("1", "1.0"), r[at["symbolic_recovery"]] in ("1", "1.0")
                flags = (PRED_NUMERIC if numeric else 0) | (PRED_SYMBOLIC if symbolic else 0)
                key = (r[at["model"]], cat, int(r[at["rung"]]), int(r[at["draw"]] or 1))
                pred[key][row] = [round_prefix(expr), flags] if expr else None
    return pred, truth


def canonical_truths(truth: Mapping[str, Mapping[int, str | None]], engine_name: str, cache_path: str | None,
                     engine: Any = None) -> dict[str, str | None]:
    """Every ground truth in its canonical form: the SimpliPy engine the judge uses (`srbf table`'s default engine)
    simplifies the expression WITH its numbers -- the judge's first step (srbf.result_processing._judged_form, then it
    masks the numbers). Returns {prefix as stated: canonical prefix, or None where the engine refuses it}. Cached in
    `cache_path` per simplipy version and engine: a form depends on nothing else."""
    import simplipy
    tag = f"{getattr(simplipy, '__version__', '?')}|{engine_name}"
    cache: dict[str, Any] = {}
    if cache_path and os.path.exists(cache_path):
        try:
            loaded = json.load(open(cache_path))
            cache = loaded.get("forms", {}) if loaded.get("tag") == tag else {}
        except (OSError, ValueError):
            cache = {}
    todo = sorted({e for rows in truth.values() for e in rows.values() if e and e not in cache})
    if todo:
        engine = engine if engine is not None else simplipy.SimpliPyEngine.load(engine_name, install=True)
        for e in todo:
            try:
                form = engine.simplify(e.split())
                cache[e] = " ".join(map(str, form)) if form is not None else None
            except Exception:  # noqa: BLE001 - an expression the engine refuses has no canonical form; shown as stated
                cache[e] = None
        if cache_path:
            tmp = cache_path + ".tmp"
            with open(tmp, "w") as fh:
                json.dump({"tag": tag, "forms": cache}, fh)
            os.replace(tmp, cache_path)
    return cache


def write_predictions(out_dir: str, rel: str, pred: Expressions, truth: Mapping[str, Mapping[int, str | None]],
                      sizes: dict[str, int], canonical: dict[str, str | None] | None = None) -> dict[str, dict[str, list[int]]]:
    """Write the Predictions view's files next to the release; returns the index the page reads:
    {method: {"catalog|rung": [the runs whose files exist]}}. A run still in progress is left out. A ground truth is
    written as [as stated, canonical form] (both rounded for the page; the canonical form None where there is none),
    and a problem that states none (measured data) as None: the page reads a catalog's truth file before it shows any
    of its problems, so every catalog whose rows the table holds has one, a catalog of data problems included."""
    def put(path: str, key: str, obj: Any) -> None:
        text = "window.RESULTS_V2_PRED=window.RESULTS_V2_PRED||{};(function(){var R=window.RESULTS_V2_PRED;R[%s]=R[%s]||{};R[%s][%s]=%s;})();\n" % (
            json.dumps(rel), json.dumps(rel), json.dumps(rel), json.dumps(key), json.dumps(obj, separators=(",", ":")))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path) and open(path).read() == text:
            return
        with open(path, "w") as fh:
            fh.write(text)

    def blocks(rows: Mapping[int, Any]) -> dict[int, dict[str, Any]]:
        out: dict[int, dict[str, Any]] = defaultdict(dict)
        for i in sorted(rows):
            out[i // PRED_BLOCK][str(i)] = rows[i]
        return out

    index: dict[str, dict[str, list[int]]] = defaultdict(dict)
    for (m, c, r, d), got in sorted(pred.items()):
        if c not in sizes or len(got) < sizes[c]:
            continue
        index[m].setdefault(f"{c}|{r}", []).append(d)
        for b, chunk in blocks(got).items():
            put(os.path.join(out_dir, "pred", m, c, f"{r}.{d}.{b}.js"), f"{m}|{c}|{r}|{d}|{b}", chunk)
    for c, stated in sorted(truth.items()):
        if c in sizes:
            formulas: dict[int, list[str | None] | None] = {}
            for i, e in stated.items():
                form = (canonical or {}).get(e) if e else None
                formulas[i] = [round_prefix(e), round_prefix(form) if form else None] if e else None
            for b, chunk in blocks(formulas).items():
                put(os.path.join(out_dir, "pred", "truth", f"{c}.{b}.js"), f"truth|{c}|{b}", chunk)
    # A method this release no longer holds leaves no files behind: a withheld method would otherwise stay published.
    pred_root = os.path.join(out_dir, "pred")
    for name in sorted(os.listdir(pred_root)) if os.path.isdir(pred_root) else []:
        if name != "truth" and name not in index and os.path.isdir(os.path.join(pred_root, name)):
            shutil.rmtree(os.path.join(pred_root, name))
    return dict(index)


# ---- every problem's values: the Correlation view ----------------------------------------------------------------
# One file per method x problem set x budget x run, written once that run of the cell is complete (as the formulas
# are, so a finished file never changes): every problem's value of every continuous metric, one byte each, so the page
# can set any two metrics against each other problem by problem. A byte is the value's place on a fixed grid over the
# metric's range, in the space its histogram uses (log2 for a ratio): 0..252 the grid, 253 below the range (-inf
# included), 254 above it (+inf included), 255 no value. A whole-number metric is exact over lo..lo+252. A value
# exactly at a bound of its metric -- an exact fit's log10 FVU, an overlap of 0 or 1 -- has the bound's byte to itself:
# another value that would round onto it moves one step inwards, so the page can tell an exact fit from a near one.
# The ground truth's own properties (EVERY_PROBLEM) are one file per problem set.
PP_STEPS, PP_BELOW, PP_ABOVE, PP_NONE = 252, 253, 254, 255
FVU_FLOOR = math.log10(float(np.finfo(float).eps))   # where srbf's log10 FVU stops: every exact fit sits here
INTEGER_KEYS = {"n_constants_delta", "total_nestedness_delta", "edit_distance", "zss_edit_distance", "predicted_skeleton_prefix_length",
                "skeleton_length", "predicted_n_constants", "n_constants", "predicted_total_nestedness", "total_nestedness",
                "n_variables", "predicted_pareto_rank"}
# A grid wider than the histogram's where the values of this release reach far beyond it (99th percentiles: E2E's
# formulas 1,746 bits, MDL ratios to 40 and more).
PP_RANGE = {"predicted_mdl": (0.0, 2016.0), "ground_truth_mdl": (0.0, 504.0), "mdl_ratio": (-8.0, 8.0),
            "predicted_log_prob": (-160.0, 0.0)}
# The bounds a metric's values can reach and pile up at: (lower, upper), None where there is none.
_UNIT = (0.0, 1.0)
PP_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "log10_fvu_val": (FVU_FLOOR, None), "log10_fvu_fit": (FVU_FLOOR, None), "r2_val": (None, 1.0), "r2_fit": (None, 1.0),
    "f1_score": _UNIT, "precision_score": _UNIT, "recall_score": _UNIT, "f1_score_unique_variables": _UNIT,
    "precision_unique_variables": _UNIT, "recall_unique_variables": _UNIT, "edit_distance_norm": _UNIT,
    "expr_length_ratio_abserr": (0.0, None)}
PP_PROBLEM_KEYS = [k for k in CONT_KEYS if k in EVERY_PROBLEM]
PP_RUN_KEYS = [k for k in CONT_KEYS if k not in EVERY_PROBLEM]
PP_SUCCESS, PP_NUMERIC, PP_SYMBOLIC = 1, 2, 4   # the bits of a run's flag byte


def pp_spec(key: str) -> dict[str, Any]:
    """A metric's grid: lo and hi in its transformed space, whether it is a whole number, and its bounds."""
    lo, hi, _tf = HIST_SPECS[key]
    integer = key in INTEGER_KEYS
    lo, hi = (lo, lo + PP_STEPS) if integer else PP_RANGE.get(key, (lo, hi))
    b = PP_BOUNDS.get(key, (None, None))
    return {"lo": lo, "hi": hi, "int": integer, "bounds": [b[0], b[1]]}


def pp_code(v: float | None, key: str, spec: dict[str, Any]) -> int:
    """One value's byte (see above); `v` as the rows hold it, before the metric's transform."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return PP_NONE
    lo_b, hi_b = spec["bounds"]
    if not math.isinf(v):
        v = transform(v, HIST_SPECS[key][2])
        if v is None or math.isnan(v):
            return PP_NONE
    if math.isinf(v):
        return PP_BELOW if v < 0 else PP_ABOVE
    lo, hi = spec["lo"], spec["hi"]
    if v < lo:
        return PP_BELOW
    if v > hi:
        return PP_ABOVE
    if spec["int"]:
        return int(round(v - lo))
    at = lambda x: int(round((x - lo) / (hi - lo) * PP_STEPS))   # noqa: E731 - the grid's byte for x
    c = at(v)
    if lo_b is not None and c == at(lo_b) and v != lo_b:
        c += 1
    if hi_b is not None and c == at(hi_b) and v != hi_b:
        c -= 1
    return c


def pp_codes(vals: np.ndarray, failed: np.ndarray, key: str, spec: dict[str, Any]) -> np.ndarray:
    """pp_code over a whole column at once (NaN = no value), with pp_run_value's worst value for a failed run of an
    unbounded metric: the same bytes, value for value (tests/test_site_export_values.py checks it). `failed` marks the
    failed runs whose problem the metric is defined for (takes_worst)."""
    x = np.asarray(vals, dtype=float).copy()
    if key in UNBOUNDED_WORST:
        x[np.isnan(x) & failed] = UNBOUNDED_WORST[key]
    out = np.full(x.shape, PP_NONE, dtype=np.uint8)
    raw_inf = np.isinf(x)
    t = x.copy()
    tf = HIST_SPECS[key][2]
    if tf in ("log2", "log10"):
        fin = np.isfinite(x)
        pos, zero = fin & (x > 0), fin & (x == 0)
        t[fin] = np.nan
        t[pos] = np.log2(x[pos]) if tf == "log2" else np.log10(x[pos])
        t[zero] = -np.inf
    lo, hi = spec["lo"], spec["hi"]
    with np.errstate(invalid="ignore"):
        below, above = (t < lo), (t > hi)
    out[below] = PP_BELOW
    out[above] = PP_ABOVE
    out[raw_inf & (x < 0)] = PP_BELOW
    out[raw_inf & (x > 0)] = PP_ABOVE
    grid = np.isfinite(t) & ~below & ~above
    if spec["int"]:
        out[grid] = np.round(t[grid] - lo).astype(np.uint8)
        return out
    c = np.round((t[grid] - lo) / (hi - lo) * PP_STEPS).astype(np.int64)
    lo_b, hi_b = spec["bounds"]
    at = lambda b: int(round((b - lo) / (hi - lo) * PP_STEPS))   # noqa: E731 - the grid's byte for a bound
    if lo_b is not None:
        c[(c == at(lo_b)) & (t[grid] != lo_b)] += 1
    if hi_b is not None:
        c[(c == at(hi_b)) & (t[grid] != hi_b)] -= 1
    out[grid] = c.astype(np.uint8)
    return out


def pp_run_value(run: dict[str, Any], key: str) -> float | None:
    """A run's value as the distributions read it: a failed run of an unbounded metric takes its worst value."""
    if takes_worst(run, key):
        return UNBOUNDED_WORST[key]
    return run.get(key)


def pp_bytes(codes: Any) -> str:
    import base64
    return base64.b64encode(bytes(codes) if isinstance(codes, list) else np.asarray(codes, dtype=np.uint8).tobytes()).decode("ascii")


def pp_flags(run: Mapping[str, Any] | None) -> int:
    if run is None:
        return 0
    return ((PP_SUCCESS if run.get("success") else 0) | (PP_NUMERIC if run.get("numeric_recovery_val") else 0)
            | (PP_SYMBOLIC if run.get("symbolic_recovery") else 0))


def write_values(out_dir: str, rel: str, data: dict[str, dict[tuple[str, int], Rows]], keys: list[str],
                 sizes: dict[str, int], with_truth: bool = True) -> dict[str, dict[str, list[int]]]:
    """Write the Correlation view's files next to the release; returns the index the page reads, shaped like the
    Predictions view's: {method: {"catalog|rung": [the runs whose files exist]}}. A run still in progress is left out.
    with_truth=False writes the methods' files only: an overlay reads the ground truth's from the release."""
    def put(path: str, key: str, obj: Any) -> None:
        text = "window.RESULTS_V2_PP=window.RESULTS_V2_PP||{};(function(){var R=window.RESULTS_V2_PP;R[%s]=R[%s]||{};R[%s][%s]=%s;})();\n" % (
            json.dumps(rel), json.dumps(rel), json.dumps(rel), json.dumps(key), json.dumps(obj, separators=(",", ":")))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path) and open(path).read() == text:
            return
        with open(path, "w") as fh:
            fh.write(text)

    specs = {k: pp_spec(k) for k in CONT_KEYS}
    index: dict[str, dict[str, list[int]]] = defaultdict(dict)
    truth: dict[str, dict[int, Mapping[str, Any]]] = defaultdict(dict)   # catalog -> row -> the first run seen
    for m in keys:
        for (c, r), rows in sorted(data.get(m, {}).items()):
            if c not in sizes or not usable(m, r):
                continue
            n = sizes[c]
            for d, rs in sorted(by_draw(rows).items()):
                for i, run in rs.items():
                    truth[c].setdefault(i, run)
                if len(rs) < n:
                    continue
                index[m].setdefault(f"{c}|{r}", []).append(d)
                runs = [rs.get(i) for i in range(n)]
                obj: dict[str, Any] = {"n": n, "s": pp_bytes([pp_flags(run) for run in runs]), "v": {}}
                nan = float("nan")
                for k in PP_RUN_KEYS:
                    vals = np.asarray([nan if run is None or run.get(k) is None else run[k] for run in runs], dtype=float)
                    failed = np.asarray([run is not None and not run.get("success") and defined(run, k) for run in runs], dtype=bool)
                    codes = pp_codes(vals, failed, k, specs[k])
                    if (codes != PP_NONE).any():
                        obj["v"][k] = pp_bytes(codes)
                put(os.path.join(out_dir, "pp", m, c, f"{r}.{d}.js"), f"{m}|{c}|{r}|{d}", obj)
    for c, rows_seen in sorted(truth.items()) if with_truth else []:
        n = sizes[c]
        obj = {"n": n, "v": {k: pp_bytes([pp_code(rows_seen[i].get(k), k, specs[k]) if i in rows_seen else PP_NONE for i in range(n)])
                             for k in PP_PROBLEM_KEYS}}
        put(os.path.join(out_dir, "pp", "truth", f"{c}.js"), f"truth|{c}", obj)
    # A method this release no longer holds leaves no files behind (as for the formulas).
    pp_root = os.path.join(out_dir, "pp")
    for name in sorted(os.listdir(pp_root)) if os.path.isdir(pp_root) else []:
        if name != "truth" and name not in index and os.path.isdir(os.path.join(pp_root, name)):
            shutil.rmtree(os.path.join(pp_root, name))
    return dict(index)


def by_draw(rows: Mapping[Any, Mapping[str, Any]]) -> dict[int, dict[int, Mapping[str, Any]]]:
    """Rows keyed by (draw, row) split per draw; a bare row key counts as draw 1."""
    out: dict[int, dict[int, Mapping[str, Any]]] = defaultdict(dict)
    for k, v in rows.items():
        d, i = k if isinstance(k, tuple) else (1, k)
        out[d][i] = v
    return out


def problems_of(rows: Mapping[Any, Mapping[str, Any]], expected: int | None) -> tuple[dict[int, list[Mapping[str, Any]]], bool, int]:
    """A cell's runs grouped by problem, over every run (draw) the rows hold (owner 2026-09-27: the problem is the unit).
    A problem's value is the mean of the runs it has, and every problem weighs the same, whatever its number of runs, so a
    run still in progress adds precision to the problems it has reached and moves no weight. The cell is complete once
    every problem of the set has at least one run. Returns the problems in row order, completeness and the fewest runs
    a problem has."""
    per: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for key in sorted(rows, key=lambda k: k if isinstance(k, tuple) else (1, k)):
        _d, i = key if isinstance(key, tuple) else (1, key)
        per[i].append(rows[key])
    complete = expected is None or len(per) >= expected
    return dict(sorted(per.items())), complete, min((len(v) for v in per.values()), default=0)


def transform(v: float | None, tf: str | None) -> float | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if tf == "log2":
        return math.log2(v) if v > 0 else (-math.inf if v == 0 else None)
    if tf == "log10":
        return math.log10(v) if v > 0 else (-math.inf if v == 0 else None)
    return v


def hist_of(problems: dict[int, list[Mapping[str, Any]]], key: str, lo: float, hi: float, answered: bool = False) -> list[Any] | None:
    """One histogram of a metric over a cell's problems, in its transformed space. Every problem weighs 1, shared by its
    runs; +-inf is clipped into the edge bins. A failed run of an unbounded metric counts as its worst value (owner
    2026-09-27), and the answered-only reading of a metric with a worst value (WORST) leaves the failed runs out."""
    tf = HIST_SPECS[key][2]
    xs: list[float] = []
    ws: list[float] = []
    for runs in problems.values():
        vals = []
        for r in runs:
            if answered and not r["success"]:
                continue
            v = UNBOUNDED_WORST[key] if takes_worst(r, key) else r[key]
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                v = v if math.isinf(v) else transform(v, tf)
            if v is not None and not math.isnan(v):
                vals.append(v)
        if vals:
            xs.extend(vals)
            ws.extend([1.0 / len(vals)] * len(vals))
    if not xs:
        return None
    # one binning for the whole cell; bincount adds the weights in the order given, as a per-problem loop would
    idx = np.clip(np.floor((np.clip(np.asarray(xs, float), lo, hi) - lo) / (hi - lo) * NB).astype(int), 0, NB - 1)
    acc = np.bincount(idx, weights=np.asarray(ws), minlength=NB)
    if not acc.any():
        return None
    acc = np.round(acc, 4)
    nz = np.nonzero(acc)[0]

    def num(x: float) -> float | int:
        return int(x) if float(x).is_integer() else float(x)

    if nz.size <= NB // 4:
        return [[int(i), num(acc[i])] for i in nz]
    return [num(x) for x in acc]


def hist_file(key: str) -> str:
    """A histogram's file name: the metric's key, an answered-only reading's suffix spelled without the @."""
    return key.replace(ANSWERED, "_answered") + ".js"


def _sums(xs: list[float]) -> list[float]:
    a = np.asarray(xs, float)
    return [round(float(a.sum()), 6), round(float((a * a).sum()), 6)] if a.size else [0.0, 0.0]


def problem_value(runs: list[Mapping[str, Any]], key: str, tf: str | None, answered: bool = False) -> tuple[bool, float | None]:
    """(defined, value): whether any run has a value for `key`, and the mean of its runs' finite values in the metric's
    transformed space (None when none is finite). The answered-only reading skips the failed runs."""
    defined, vals = False, []
    for r in runs:
        if answered and not r["success"]:
            continue
        v = r[key]
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        defined = True
        t = transform(v, tf)
        if t is not None and math.isfinite(t):
            vals.append(t)
    return defined, (sum(vals) / len(vals) if vals else None)


def summarize_cell(rows: Mapping[Any, Mapping[str, Any]], expected: int | None) -> dict[str, Any]:
    """A cell: its problems' values summed per metric, for the page to combine over problem sets.
    A rate: [problems, sum, sum of squares] of the problems' values (a problem's value is its share of hits over its runs).
    Any other metric: [problems with a value, problems with a finite value, sum, sum of squares] in its transformed space
    (a ratio as log2, so its mean is the geometric one); a metric with a worst value (WORST) also in its answered-only
    reading ("a"). "e": the problems a metric can be defined for (ELIGIBLE)."""
    problems, complete, fewest = problems_of(rows, expected)
    cell: dict[str, Any] = {"state": "complete" if complete else "partial", "d": max(1, fewest), "n": len(problems),
                            "ok": int(sum(1 for runs in problems.values() if any(r["success"] for r in runs))), "m": {}}
    for k in RATE_KEYS:
        if any(r[k] is not None for runs in problems.values() for r in runs):
            xs = [x for x in (problem_share(runs, k) for runs in problems.values()) if x is not None]
            cell["m"][k] = [len(xs)] + _sums(xs)
    for k in CONT_KEYS:
        tf = HIST_SPECS[k][2] if k in HIST_SPECS else None
        readings = [(cell["m"], False)] + ([(cell.setdefault("a", {}), True)] if k in WORST else [])
        for target, answered in readings:
            defined, xs = 0, []
            for runs in problems.values():
                has, x = problem_value(runs, k, tf, answered)
                defined += has
                if x is not None:
                    xs.append(x)
            if not defined:
                continue
            target[k] = [defined, len(xs)] + ([0.0, 0.0] if k in MEDIAN_ONLY else _sums(xs))
    for k, eligible in ELIGIBLE.items():
        cell.setdefault("e", {})[k] = int(sum(1 for runs in problems.values() if eligible(runs[0])))
    return cell


def comparison_value(key: str, v: float | None) -> float | None:
    """A value as comparisons read it: two predictions that both meet the recovery criterion (FVU <= 2^-23) tie, whatever
    digits lie below it (owner 2026-09-27)."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if key in RECOVERY_FLOOR:
        floor, higher = RECOVERY_FLOOR[key]
        return min(v, floor) if higher else max(v, floor)
    return v


def superiority(runs_a: list[dict[str, Any]], runs_b: list[dict[str, Any]], key: str, answered: bool = False) -> float | None:
    """On one problem, the share of run pairs the first method wins minus the share it loses (ties count neither), on the
    metric's own terms (rank_score): a failed run is worst, and two recovered runs tie. None without a run pair. The
    reference for the matrices below, which compute the same over every problem of a cell at once."""
    higher, ideal = METRIC_HIGHER[key], IDEAL.get(key)
    ra = [r for r in runs_a if not answered or r["success"]]
    rb = [r for r in runs_b if not answered or r["success"]]
    if not ra or not rb:
        return None
    sa = [rank_score(comparison_value(key, r.get(key)), higher, ideal) for r in ra]
    sb = [rank_score(comparison_value(key, r.get(key)), higher, ideal) for r in rb]
    return sum((x > y) - (y > x) for x in sa for y in sb) / (len(sa) * len(sb))


# A cell's problems as matrices, one row per problem (ascending id) and one column per run, built once per cell and
# metric: the comparisons read each cell against every other method at every budget and time slot. Keyed by the rows'
# id, holding the rows themselves so that the id cannot be reused while the entry lives.
_MATRICES: dict[tuple[Any, ...], tuple[Any, Any]] = {}


def _cached(rows: Mapping[Any, Mapping[str, Any]], tag: tuple[Any, ...], build: Any) -> Any:
    k = (id(rows),) + tag
    hit = _MATRICES.get(k)
    if hit is None or hit[0] is not rows:
        hit = _MATRICES[k] = (rows, build())
    return hit[1]


def _problem_runs(rows: Mapping[Any, Mapping[str, Any]]) -> tuple[np.ndarray, list[list[Mapping[str, Any]]]]:
    def build() -> tuple[np.ndarray, list[list[Mapping[str, Any]]]]:
        per = problems_of(rows, None)[0]
        return np.asarray(list(per), dtype=np.int64), list(per.values())
    return _cached(rows, ("runs",), build)


def _width(runs: list[list[Mapping[str, Any]]]) -> int:
    return max((len(r) for r in runs), default=0)


def score_matrix(rows: dict[Any, dict[str, Any]], key: str, answered: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(problem ids, scores, mask): each run's rank_score of its comparison value, and whether the run takes part (it
    exists, and has succeeded for the answered-only reading)."""
    def build() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ids, runs = _problem_runs(rows)
        higher, ideal = METRIC_HIGHER[key], IDEAL.get(key)
        sc = np.full((len(runs), _width(runs)), -np.inf)
        mask = np.zeros(sc.shape, dtype=bool)
        for i, rs in enumerate(runs):
            for j, r in enumerate(rs):
                if answered and not r["success"]:
                    continue
                mask[i, j] = True
                sc[i, j] = rank_score(comparison_value(key, r.get(key)), higher, ideal)
        return ids, sc, mask
    return _cached(rows, ("score", key, answered), build)


def value_matrix(rows: dict[Any, dict[str, Any]], key: str, answered: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(problem ids, values): each problem's value as problem_value reads it after comparison_value (the mean of its
    runs' finite transformed values; NaN without one)."""
    def build() -> tuple[np.ndarray, np.ndarray]:
        ids, runs = _problem_runs(rows)
        tf = HIST_SPECS[key][2] if key in HIST_SPECS else None
        out = np.full(len(runs), np.nan)
        for i, rs in enumerate(runs):
            x = problem_value([{key: comparison_value(key, r[key]), "success": r["success"]} for r in rs], key, tf, answered)[1]
            if x is not None:
                out[i] = x
        return ids, out
    return _cached(rows, ("value", key, answered), build)


def rate_matrix(rows: dict[Any, dict[str, Any]], key: str) -> tuple[np.ndarray, np.ndarray]:
    """(problem ids, each problem's share of hits over its runs; NaN where the rate is defined for none of them)."""
    def build() -> tuple[np.ndarray, np.ndarray]:
        ids, runs = _problem_runs(rows)
        shares = [problem_share(rs, key) for rs in runs]
        return ids, np.asarray([np.nan if x is None else x for x in shares], dtype=float)
    return _cached(rows, ("rate", key), build)


def _align(ia: np.ndarray, ib: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    common = np.intersect1d(ia, ib)
    return common, np.searchsorted(ia, common), np.searchsorted(ib, common)


def superiority_of(sa: np.ndarray, ma: np.ndarray, sb: np.ndarray, mb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """superiority() over aligned problems at once: (values, defined), the value 0 where no run pair exists."""
    num = np.zeros(sa.shape[0])
    den = np.zeros(sa.shape[0])
    for r in range(sa.shape[1]):
        for q in range(sb.shape[1]):
            both = ma[:, r] & mb[:, q]
            x, y = sa[:, r], sb[:, q]
            num += np.where(both, (x > y).astype(float) - (y > x).astype(float), 0.0)
            den += both
    ok = den > 0
    return np.where(ok, num / np.maximum(den, 1), 0.0), ok


def budget_key(t: float) -> str:
    return "t" + ("%g" % t)


def rank_score(value: float | None, higher: bool | None, ideal: float | None = None) -> float:
    """Oriented so that larger is better; a problem without a usable value scores -inf (placed last). `higher` None
    marks a comparison with an ideal value (IDEAL): a ratio is better the closer it is to 1 on the log scale, a
    difference the closer it is to 0."""
    if value is None or math.isnan(value):
        return -math.inf
    if higher is True:
        return value
    if higher is False:
        return -value
    if ideal == 0.0:
        return -abs(value) if math.isfinite(value) else -math.inf
    return -abs(math.log(value)) if value > 0 and math.isfinite(value) else -math.inf


# ---- two methods at a position: the paired contrasts and the pairwise rank outcomes ------------------------------
# The page reads every method at one position (owner 2026-10-01, 2026-10-05): a budget, or a time per problem on the
# reference machine ("t" + seconds). A method is bracketed over its COMPLETE budgets on a problem set, exactly as the
# page's points() and bracketIn() do (explorer_v2.js): at one of them (within 1e-9 relative: w = 0), or between two
# neighbours in the order of the position, at w = log(x / x1) / log(x2 / x1) (logd below); outside them it has no value. By time,
# a budget sits at the seconds the reference machine measured for it (timing.json), and a budget without a time takes
# no part. A method at a position is a Position: its problems and one term (weight 1) at a budget it ran, or two
# terms, weights 1 - w and w, between two; only the problems it has at both budgets take part then.
# On the problems both methods have, paired_cell_at and rank_pair_cell_at compute what results-site/pairstats.js
# computes in the browser from pv/ (its header states the rule; tests/test_pairstats_parity.py holds the two together):
# a problem's value and share are (1 - w) x_lo + w x_hi, and its superiority is the bilinear mixture of the run-pair
# superiorities over both methods' terms, renormalised over the terms that have a run pair. With one term each, both
# are exactly paired_cell and rank_pair_cell.
class Position(NamedTuple):
    """A method at a position on one problem set: its problems (ascending ids) and its terms, (weight, rows, where each
    of its problems sits among the rows' problems)."""
    ids: np.ndarray
    terms: list[tuple[float, Any, np.ndarray]]


def position(rows_lo: Any, rows_hi: Any = None, w: float = 0.0) -> Position:
    """The method whose rows at its two budgets are rows_lo and rows_hi, at w between them (pairstats.js, at())."""
    if rows_hi is None or rows_hi is rows_lo or w == 0 or w == 1:
        rows = rows_hi if rows_hi is not None and w == 1 else rows_lo
        ids = _problem_runs(rows)[0]
        return Position(ids, [(1.0, rows, np.arange(ids.size))])
    ids, ia, ib = _align(_problem_runs(rows_lo)[0], _problem_runs(rows_hi)[0])
    return Position(ids, [(1 - w, rows_lo, ia), (w, rows_hi, ib)])


def _at_problems(p: Position, j: np.ndarray, table: Any) -> np.ndarray:
    """A per-problem quantity, table(rows) -> one value per problem of the rows, at the problems j of the position."""
    if len(p.terms) == 1:
        return table(p.terms[0][1])[p.terms[0][2][j]]
    (w0, r0, i0), (w1, r1, i1) = p.terms
    return w0 * table(r0)[i0[j]] + w1 * table(r1)[i1[j]]


def _superiority_table(rows_a: Any, rows_b: Any, key: str, answered: bool, cache: dict[Any, Any] | None) -> tuple[Any, ...]:
    """superiority_of over every problem two cells share: (rows_a, rows_b, ids, values, defined). A cache is meant for
    one pair of methods on one problem set; it holds the rows, so that their ids cannot be reused while it lives."""
    k = (id(rows_a), id(rows_b), key, answered)
    hit = cache.get(k) if cache is not None else None
    if hit is None or hit[0] is not rows_a or hit[1] is not rows_b:
        common, ja, jb = _align(_problem_runs(rows_a)[0], _problem_runs(rows_b)[0])
        _, sa, ma = score_matrix(rows_a, key, answered)
        _, sb, mb = score_matrix(rows_b, key, answered)
        hit = (rows_a, rows_b, common) + superiority_of(sa[ja], ma[ja], sb[jb], mb[jb])
        if cache is not None:
            cache[k] = hit
    return hit


def superiority_at(a: Position, b: Position, common: np.ndarray, key: str, answered: bool = False,
                   cache: dict[Any, Any] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """On the problems `common` of both positions: (superiority, defined), the bilinear mixture over their terms."""
    acc, wsum = np.zeros(common.size), np.zeros(common.size)
    for wa, ra, _ia in a.terms:
        for wb, rb, _ib in b.terms:
            _, _, ids, sup, ok = _superiority_table(ra, rb, key, answered, cache)
            j = np.searchsorted(ids, common)
            ww = wa * wb
            acc = acc + np.where(ok[j], ww * sup[j], 0.0)   # a term without a run pair adds nothing: +0.0 changes no sum
            wsum = wsum + np.where(ok[j], ww, 0.0)
    ok = wsum > 0
    return np.where(ok, acc / np.where(ok, wsum, 1.0), 0.0), ok


def paired_cell_at(a: Position, b: Position, cache: dict[Any, Any] | None = None) -> dict[str, Any] | None:
    """Two methods at their positions on the problems both have, one problem at a time over every combination of
    their runs (runs of different methods share the problem, not the points, so pairing them by run number would be
    arbitrary). A rate: [problems, sum, sum of squares of the problems' differences, problems where the first does
    better, worse]. Any other metric: the difference of the problems' values where both have one, [problems, sum, sum
    of squares], then the superiority over every problem (failures worst, recovered runs tied), [problems, sum, sum of
    squares, better, worse]. A metric with a worst value also has its answered-only reading (key + ANSWERED)."""
    common, ja, jb = _align(a.ids, b.ids)
    if not common.size:
        return None
    out: dict[str, Any] = {}
    for k in PAIRED_KEYS:
        if k in RATE_KEYS:
            def share(rows: Any, k: str = k) -> np.ndarray:
                return rate_matrix(rows, k)[1]
            ds = _at_problems(a, ja, share) - _at_problems(b, jb, share)
            ds = ds[np.isfinite(ds)]          # a problem without validation points has no validation rate to compare
            out[k] = [int(ds.size)] + _sums(list(ds)) + [int((ds > 0).sum()), int((ds < 0).sum())]
            continue
        for name, answered in [(k, False)] + ([(k + ANSWERED, True)] if k in WORST else []):
            def value(rows: Any, k: str = k, answered: bool = answered) -> np.ndarray:
                return value_matrix(rows, k, answered)[1]
            va, vb = _at_problems(a, ja, value), _at_problems(b, jb, value)
            both = np.isfinite(va) & np.isfinite(vb)
            ds = (va - vb)[both]
            sup, ok = superiority_at(a, b, common, k, answered, cache)
            ss = sup[ok]
            out[name] = [int(ds.size)] + _sums(list(ds)) + [int(ss.size)] + _sums(list(ss)) + [int((ss > 0).sum()), int((ss < 0).sum())]
    return {"n": int(common.size), "m": out}


def rank_pair_cell_at(a: Position, b: Position, keys: list[str] | None = None, cache: dict[Any, Any] | None = None) -> list[float] | None:
    """[problems both positions have, then (sum, sum of squares) of the per-problem superiority per rank key]: the page
    combines them over problem sets into the chance that one method beats the other on a problem, and places from those."""
    common = _align(a.ids, b.ids)[0]
    if not common.size:
        return None
    out: list[float] = [int(common.size)]
    for k in RANK_KEYS if keys is None else keys:
        out += _sums(list(superiority_at(a, b, common, k, False, cache)[0]))
    return out


def paired_cell(rows_a: dict[Any, dict[str, Any]], rows_b: dict[Any, dict[str, Any]], expected: int | None = None) -> dict[str, Any] | None:
    """paired_cell_at for two methods at budgets they ran."""
    return paired_cell_at(position(rows_a), position(rows_b))


def rank_pair_cell(rows_a: dict[Any, dict[str, Any]], rows_b: dict[Any, dict[str, Any]], expected: int | None = None,
                   keys: list[str] | None = None) -> list[float] | None:
    """rank_pair_cell_at for two methods at budgets they ran."""
    return rank_pair_cell_at(position(rows_a), position(rows_b), keys)


def ref_time(timing: Mapping[str, Any], key: str, r: int) -> float | None:
    """The seconds per problem the reference machine measured for method `key` at budget r (the page's refTime)."""
    t = (timing.get(key) or {}).get(str(r))
    return float(t) if isinstance(t, (int, float)) and not isinstance(t, bool) and t > 0 else None


# The logarithm the brackets use: libm's log and the browser's Math.log may differ in the last bit (on the board's
# reference times they do, for about one bracket in five), and a w that differs in its last bit can tip a sum rounded
# to six decimals. So w is computed with this log, written with + - * / alone, in the same order as pairstats.js's
# logd: the same doubles in both. x = m 2^e with m in [sqrt(1/2), sqrt(2)), log m = 2 atanh((m - 1) / (m + 1)) by
# its series (13 terms, |z| <= 0.172: below double precision), plus e log 2.
LN2 = 0.6931471805599453
SQRT_HALF = 0.7071067811865476
LOG_TERMS = 13


def logd(x: float) -> float:
    """The natural logarithm of a positive finite x, the same double as pairstats.js's logd (within a few ulps of
    math.log)."""
    m, e = math.frexp(x)
    if m < SQRT_HALF:
        m, e = m * 2.0, e - 1
    z = (m - 1.0) / (m + 1.0)
    z2 = z * z
    s = 1.0 / (2 * LOG_TERMS - 1)
    for k in range(LOG_TERMS - 2, -1, -1):
        s = 1.0 / (2 * k + 1) + z2 * s
    return e * LN2 + (2.0 * z) * s


def bracket_in(points: list[tuple[float, int]], x: float) -> tuple[int, int, float] | None:
    """Where x lies among points [(position, budget)] in order (pairstats.js's bracketIn): (r1, r2, w)."""
    if not x > 0:
        return None
    for p, r in points:
        if abs(p - x) <= 1e-9 * x:
            return (r, r, 0.0)
    for (p1, r1), (p2, r2) in zip(points, points[1:]):
        if p1 < x < p2:
            return (r1, r2, logd(x / p1) / logd(p2 / p1))
    return None


def slot_value(slot: str) -> tuple[bool, float]:
    """(by time, the position) of a slot: a budget ("1024") or a time per problem ("t10")."""
    return (True, float(slot[1:])) if slot.startswith("t") else (False, float(slot))


def brackets(data: dict[str, dict[tuple[str, int], Rows]], keys: list[str], sizes: dict[str, int], timing: Mapping[str, Any],
             slots: list[str]) -> dict[str, dict[str, dict[str, list[float]]]]:
    """{method: {slot: {catalog: [r1, r2, w]}}}: every method of `keys` at every slot, on every problem set where it
    has a value there (over its complete, published budgets: the cells the page pools)."""
    out: dict[str, dict[str, dict[str, list[float]]]] = {}
    for m in keys:
        done: dict[str, list[int]] = defaultdict(list)
        for (c, r), rows in sorted(data.get(m, {}).items()):
            if c in sizes and usable(m, r) and rows and problems_of(rows, sizes[c])[1]:
                done[c].append(r)
        at: dict[str, dict[str, list[float]]] = {}
        for slot in slots:
            by_time, x = slot_value(slot)
            for c, rs in sorted(done.items()):
                pts = [(ref_time(timing, m, r), r) if by_time else (float(r), r) for r in rs]
                b = bracket_in(sorted(((p, r) for p, r in pts if p is not None and p > 0), key=lambda pr: pr[0]), x)
                if b is not None:
                    at.setdefault(slot, {})[c] = [b[0], b[1], b[2]]
        out[m] = at
    return out


def stamps(at: dict[str, dict[str, dict[str, list[float]]]]) -> dict[str, dict[str, str]]:
    """A short hash of a method's brackets at each slot over every problem set: an overlay records its public partners'
    (the index's "basis") so that the page can tell when one has moved since the overlay was written."""
    import hashlib
    return {m: {slot: hashlib.sha1(json.dumps(per, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:8]
                for slot, per in at_m.items()} for m, at_m in at.items()}


def slot_cells(data: dict[str, dict[tuple[str, int], Rows]], pairs: list[tuple[str, str]], at: dict[str, dict[str, dict[str, list[float]]]],
               slots: list[str], rank_keys: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Every pair at every slot on every problem set where both methods have a bracket: ({rank key: {pair: {catalog:
    {slot: [n, sum, sum of squares]}}}}, {paired name: {pair: {catalog: {slot: entry}}}}), entry as paired_cell_at's."""
    ranks: dict[str, Any] = {k: {} for k in rank_keys}
    paired: dict[str, Any] = {name: {} for k in PAIRED_KEYS for name in [k] + ([k + ANSWERED] if k in WORST and k not in RATE_KEYS else [])}
    for ka, kb in pairs:
        pk = ka + "|" + kb
        cats = sorted({c for s in slots for c in at.get(ka, {}).get(s, {})} & {c for s in slots for c in at.get(kb, {}).get(s, {})})
        for c in cats:
            cache: dict[Any, Any] = {}
            for slot in slots:
                ba, bb = at.get(ka, {}).get(slot, {}).get(c), at.get(kb, {}).get(slot, {}).get(c)
                if ba is None or bb is None:
                    continue
                pa = position(data[ka][(c, int(ba[0]))], data[ka][(c, int(ba[1]))], ba[2])
                pb = position(data[kb][(c, int(bb[0]))], data[kb][(c, int(bb[1]))], bb[2])
                rc = rank_pair_cell_at(pa, pb, rank_keys, cache)
                pc = paired_cell_at(pa, pb, cache)
                if rc is not None:
                    for i, k in enumerate(rank_keys):
                        ranks[k].setdefault(pk, {}).setdefault(c, {})[slot] = [rc[0], rc[1 + 2 * i], rc[2 + 2 * i]]
                if pc is not None:
                    for name, entry in pc["m"].items():
                        paired[name].setdefault(pk, {}).setdefault(c, {})[slot] = entry
    return ranks, paired


def _write_if_changed(path: str, text: str) -> None:
    """Write `text` unless the file holds it already: a file changes only when its bytes do."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        with open(path) as fh:
            if fh.read() == text:
                return
    with open(path, "w") as fh:
        fh.write(text)


def _prune(root: str, written: set[str]) -> None:
    """Remove every file under `root` this export did not write, and the directories left empty."""
    for d, _sub, files in os.walk(root, topdown=False) if os.path.isdir(root) else []:
        for f in files:
            if os.path.abspath(os.path.join(d, f)) not in written:
                os.remove(os.path.join(d, f))
        if d != root and not os.listdir(d):
            os.rmdir(d)


# ranks/<key>.js and paired/<key>.js: one metric's cells, {name: {pair: {catalog: {slot: ...}}}}, merged pair by pair
# into window.RESULTS_V2_RANKCELLS[release][name] / window.RESULTS_V2_PAIRCELLS[release][name], so a key-opened
# overlay's files add their pairs to the release's whichever loads first. paired/<key>.js of a metric with a worst
# value holds its answered-only reading too (name key + ANSWERED).
CELLS_JS = ("window.%s=window.%s||{};(function(){var R=window.%s,rel=%s;var X=R[rel]=R[rel]||{};var P=%s;"
            "Object.keys(P).forEach(function(k){var Y=X[k]=X[k]||{};Object.keys(P[k]).forEach(function(p){Y[p]=P[k][p];});});})();\n")


def write_slot_cells(out_dir: str, rel: str, ranks: dict[str, Any], paired: dict[str, Any]) -> None:
    """Write ranks/<key>.js and paired/<key>.js (every key, a key without cells too), remove the files of keys no
    longer written, and the single ranks.js and paired.js they replace."""
    def text(var: str, obj: Any) -> str:
        return CELLS_JS % (var, var, var, json.dumps(rel), json.dumps(obj, separators=(",", ":")))
    written: set[str] = set()
    for k, pairs in ranks.items():
        path = os.path.join(out_dir, "ranks", k + ".js")
        written.add(os.path.abspath(path))
        _write_if_changed(path, text("RESULTS_V2_RANKCELLS", {k: pairs}))
    for k in dict.fromkeys(name.split(ANSWERED)[0] for name in paired):
        path = os.path.join(out_dir, "paired", k + ".js")
        written.add(os.path.abspath(path))
        _write_if_changed(path, text("RESULTS_V2_PAIRCELLS", {name: paired[name] for name in (k, k + ANSWERED) if name in paired}))
    for sub in ("ranks", "paired"):
        _prune(os.path.join(out_dir, sub), written)
    for old in ("ranks.js", "paired.js"):
        if os.path.exists(os.path.join(out_dir, old)):
            os.remove(os.path.join(out_dir, old))


# ---- the inputs of paired_cell_at and rank_pair_cell_at, per problem (pv/) ----------------------------------------
# To read the Ranks and Paired views at ANY position the page computes the cells itself (results-site/pairstats.js)
# from what paired_cell_at and rank_pair_cell_at read of each problem, shipped here per method x budget, every problem
# set where the method has finished that budget (its complete cells: the ones the page pools), all of its runs (both
# draws). A view loads one frame and the files of the keys it shows:
#   pv/<method>/<rung>/frame.js  window.RESULTS_V2_PV[release]["method|rung|frame"] = {catalog: {n, ids, k, ok}}
#   pv/<method>/<rung>/<key>.js  window.RESULTS_V2_PV[release]["method|rung|key"] = {catalog: {"s": {key: S},
#                                "v": {key: V, key + ANSWERED: V}, "r": {key: R}}}, for every rank key and paired key
#   n    the number of problems
#   ids  their ids in _problem_runs's order (ascending), as first differences from -1
#   k    each problem's number of runs, in that order; a problem's runs follow each other in "ok" and S
#   ok   per run, 1 where it takes part in the answered-only reading (score_matrix's mask with answered=True); in the
#        other reading every run takes part
#   S    per run, score_matrix's score
#   V    per problem, value_matrix's value (a paired key that is not a rate; one with a worst value, WORST, also in its
#        answered-only reading, key + ANSWERED)
#   R    per problem, rate_matrix's share (a paired rate key)
# The page derives no metric itself. Every column is float64, exactly (-inf, +inf, NaN and the sign of zero
# included), written as the shortest of
#   {"u": U}            a column of one value: U holds it
#   {"u": U, "i": I}    U the distinct values, I each entry's index into U (uint8 when U has at most 256 values, else uint16)
#   {"f": F}            the values themselves
# U, I and F base64, little-endian. The writer checks that the columns mean what the page takes them to mean (every
# run takes part in the reading over all runs, the matrices' padding in none; the answered-only reading of a paired key
# is the shared mask over the same scores), and raises otherwise. The release's index: {method: {rung: [catalogs]}}.
PV_VALUE_KEYS = [k for k in PAIRED_KEYS if k not in RATE_KEYS]
PV_RATE_KEYS = [k for k in PAIRED_KEYS if k in RATE_KEYS]
PV_JS = "window.RESULTS_V2_PV=window.RESULTS_V2_PV||{};(function(){var R=window.RESULTS_V2_PV;R[%s]=R[%s]||{};R[%s][%s]=%s;})();\n"


def _b64(raw: bytes) -> str:
    import base64
    return base64.b64encode(raw).decode("ascii")


def pv_column(x: Any) -> dict[str, str]:
    """One column of a pv file, exactly (see above): distinct values are told apart by their bits, so -0.0 and NaN
    survive the round trip."""
    a = np.ascontiguousarray(np.asarray(x, dtype="<f8").reshape(-1))
    u, inv = np.unique(a.view("<u8"), return_inverse=True)
    vals = _b64(u.astype("<u8").view("<f8").tobytes())
    if u.size == 1:
        return {"u": vals}
    if 1 < u.size <= 65536:
        idx = inv.reshape(-1).astype("<u1" if u.size <= 256 else "<u2")
        if 8 * u.size + idx.nbytes < a.nbytes:
            return {"u": vals, "i": _b64(idx.tobytes())}
    return {"f": _b64(a.tobytes())}


def _pv_runs(rows: dict[Any, dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(problem ids, runs per problem, where the matrices hold a run)."""
    ids, runs = _problem_runs(rows)
    k = np.asarray([len(rs) for rs in runs], dtype=np.int64)
    return ids, k, np.arange(_width(runs))[None, :] < k[:, None]


def _pv_answered(rows: dict[Any, dict[str, Any]], key: str) -> np.ndarray:
    """The answered-only mask (one for every key; checked for the paired keys that read it)."""
    keys = [k for k in PV_VALUE_KEYS if k in WORST] or [key]
    ok = score_matrix(rows, keys[0], True)[2]
    for k in keys:
        _, sc, _mask = score_matrix(rows, k)
        _, sc_a, mask_a = score_matrix(rows, k, True)
        if not np.array_equal(mask_a, ok) or not np.array_equal(sc_a[mask_a].view("<u8"), sc[mask_a].view("<u8")):
            raise ValueError(f"pv: the answered-only reading of {k!r} is not the shared mask over the same scores")
    return ok


def pv_frame(rows: dict[Any, dict[str, Any]]) -> dict[str, Any]:
    """A pv frame's entry for one problem set: n, ids, k, ok."""
    ids, k, exists = _pv_runs(rows)
    ok = _pv_answered(rows, RANK_KEYS[0])
    return {"n": int(ids.size), "ids": pv_column(np.diff(ids, prepend=-1)), "k": pv_column(k), "ok": pv_column(ok[exists])}


def pv_key(rows: dict[Any, dict[str, Any]], key: str) -> dict[str, Any]:
    """A pv key file's entry for one problem set: the key's scores, and its values or shares when it is a paired key."""
    _ids, _k, exists = _pv_runs(rows)
    _, sc, mask = score_matrix(rows, key)
    if not np.array_equal(mask, exists):
        raise ValueError(f"pv: score_matrix({key!r}) does not take part in exactly the runs there are")
    obj: dict[str, Any] = {"s": {key: pv_column(sc[exists])}}
    if key in PV_VALUE_KEYS:
        obj["v"] = {name: pv_column(value_matrix(rows, key, ans)[1]) for name, ans in [(key, False)] + ([(key + ANSWERED, True)] if key in WORST else [])}
    if key in PV_RATE_KEYS:
        obj["r"] = {key: pv_column(rate_matrix(rows, key)[1])}
    return obj


def pv_cell(rows: dict[Any, dict[str, Any]], score_keys: list[str]) -> dict[str, Any]:
    """Everything pv/ holds of one method on one problem set at one budget, as one object: the frame's entry with every
    key's columns merged in (what pairstats.js's decode() reads)."""
    obj = pv_frame(rows)
    obj.update({"s": {}, "v": {}, "r": {}})
    for key in score_keys:
        for part, cols in pv_key(rows, key).items():
            obj[part].update(cols)
    return obj


def write_pair_values(out_dir: str, rel: str, data: dict[str, dict[tuple[str, int], Rows]], keys: list[str],
                      sizes: dict[str, int], rank_keys: list[str] | None = None) -> dict[str, dict[str, list[str]]]:
    """Write pv/ (see above) for the methods `keys`: a frame and one file per key of `rank_keys` (default RANK_KEYS)
    and of PAIRED_KEYS, per method x budget, over the problem sets where the method has finished that budget. Returns
    the index the page reads, {method: {rung: [catalogs]}}. A file is rewritten only when its bytes change; a file this
    call did not write is removed."""
    file_keys = list(dict.fromkeys(list(RANK_KEYS if rank_keys is None else rank_keys) + PAIRED_KEYS))
    index: dict[str, dict[str, list[str]]] = defaultdict(dict)
    written: set[str] = set()
    root = os.path.join(out_dir, "pv")

    def put(path: str, name: str, obj: Any) -> None:
        written.add(os.path.abspath(path))
        _write_if_changed(path, PV_JS % (json.dumps(rel), json.dumps(rel), json.dumps(rel), json.dumps(name), json.dumps(obj, separators=(",", ":"))))
    for m in keys:
        by_rung: dict[int, list[tuple[str, Any]]] = defaultdict(list)
        for (c, r), rows in sorted(data.get(m, {}).items()):
            if c in sizes and usable(m, r) and rows and problems_of(rows, sizes[c])[1]:
                by_rung[r].append((c, rows))
        for r, cells in sorted(by_rung.items()):
            base = os.path.join(root, m, str(r))
            put(os.path.join(base, "frame.js"), f"{m}|{r}|frame", {c: pv_frame(rows) for c, rows in cells})
            for key in file_keys:
                put(os.path.join(base, key + ".js"), f"{m}|{r}|{key}", {c: pv_key(rows, key) for c, rows in cells})
            index[m][str(r)] = [c for c, _ in cells]
    _prune(root, written)
    return dict(index)


def usable(key: str, r: int) -> bool:
    """Whether the release publishes method ``key`` at budget ``r``: any budget it was run at -- a method's ladder is in
    its own unit (DSO samples in batches of 1,000 expressions, so its ladder doubles from 1,000) -- E2E only up to its
    default, and no method at or above a budget that ran out of memory on the reference machine (DNF)."""
    return r >= 1 and not (key == "e2e" and r > E2E_DEFAULT_MAX_RUNG) and not (key in DNF and r >= DNF[key])


def published_rungs(rungs: Any) -> list[int]:
    """The budgets the explorer steps through: every published budget with data, in order."""
    return sorted({int(r) for r in rungs})


# ---- status / catalogs / timing ---------------------------------------------------------------------------------
def planned_cells(root: str, ukey: str | None, publishes: Any) -> set[tuple[int, str, int]] | None:
    """Every (draw, catalog, rung) a method's run plan holds: the unit lists in the root (`units_<ukey>_d<draw>.txt`, or
    the Flash-ANSR series' shared `t8s1_units_draw<draw>.txt`; lines "draw catalog rung [shard]", the shards of a split
    catalog are one cell), over the rungs the release publishes (`publishes(rung)`). None without a plan."""
    plan: set[tuple[int, str, int]] = set()
    for draw in (1, 2):
        path = os.path.join(root, f"units_{ukey}_d{draw}.txt" if ukey else f"t8s1_units_draw{draw}.txt")
        if not os.path.exists(path):
            continue
        for line in open(path):
            p = line.split()
            if len(p) >= 3 and p[2].isdigit() and publishes(int(p[2])):
                plan.add((draw, p[1], int(p[2])))
    return plan or None


def finished_cells(rows_by_cell: dict[tuple[str, int], Any], sizes: dict[str, int], plan: set[tuple[int, str, int]] | None) -> set[tuple[int, str, int]]:
    """Every (draw, catalog, rung) whose rows cover the catalog, the same test that puts a rung in the plots; only the
    planned ones when there is a plan."""
    done = {(d, c, r) for (c, r), rows in rows_by_cell.items() for d, rs in by_draw(rows).items()
            if c in sizes and len(rs) >= sizes[c]}
    return done & plan if plan is not None else done


def status_of(rows_by_cell: dict[tuple[str, int], Any], sizes: dict[str, int], plan: set[tuple[int, str, int]] | None) -> list[int | None]:
    """[finished, planned]: a catalog at one rung in one draw is finished once its rows cover the catalog; counted
    against the plan when there is one."""
    return [len(finished_cells(rows_by_cell, sizes, plan)), len(plan) if plan is not None else None]


def progress_of(rows_by_cell: dict[tuple[str, int], Any], sizes: dict[str, int], plan: set[tuple[int, str, int]] | None) -> dict[str, list[int | None]]:
    """status_of per rung: {rung: [finished, planned]}, over the plan's rungs (without a plan: the rungs with data, and
    no total). The Progress section draws one block per budget from it."""
    done = finished_cells(rows_by_cell, sizes, plan)
    rungs = sorted({r for _, _, r in plan} if plan is not None else {r for _, r in rows_by_cell})
    return {str(r): [sum(1 for x in done if x[2] == r), sum(1 for x in plan if x[2] == r) if plan is not None else None] for r in rungs}


def ladder_end(key: str, timing: dict[str, Any]) -> tuple[str | None, str | None]:
    """(how the method's ladder ended, why): ('declared', reason) for a method that cannot run a larger budget,
    ('reached', None) once a measured time is at least LADDER_TOP_S / sqrt(2), else (None, None): larger budgets to come."""
    if key in DNF:
        label = next((m[1] for m in METHODS if m[0] == key), key)
        return "declared", f"{label} ran out of memory on our timing workstation at budget {DNF[key]:,}, so its ladder ends at the budget below."
    if key in LADDER_END:
        return "declared", LADDER_END[key]
    seconds = [v for v in (timing.get(key) or {}).values() if isinstance(v, (int, float))]
    return ("reached", None) if seconds and max(seconds) >= LADDER_TOP_S / math.sqrt(2) else (None, None)


def progress_summary(methods: list[dict[str, Any]], status: dict[str, list[int | None]], timing: dict[str, Any],
                     scheduled: set[str] | None = None) -> dict[str, Any]:
    """Which methods are finished, in progress and scheduled: the one rule the Results page's progress line and the
    Progress page both show. Finished: every planned run has its results, every budget of the plan a measured time, and
    the ladder has reached its end (ladder_end). In progress: every other published method; `more_budgets` names those
    whose planned runs and times are all in but whose ladder goes on. Scheduled: SCHEDULED's methods the release does
    not carry yet (of those in `scheduled`, when given). In progress runs from the least advanced method to the most: by its largest measured time per problem
    (none first), so the Progress page shows the methods furthest from the end first."""
    finished: list[str] = []
    in_progress: list[str] = []
    more: list[str] = []
    ends: dict[str, dict[str, Any]] = {}
    for m in methods:
        st, budgets, timed = status.get(m["key"]), m.get("budgets") or [], timing.get(m["key"]) or {}
        if st is None:
            continue
        planned_in = st[1] is not None and (st[0] or 0) >= st[1] and bool(budgets) and all(str(b) in timed for b in budgets)
        end, why = ladder_end(m["key"], timing)
        if end:
            ends[m["key"]] = {"end": end, **({"reason": why} if why else {})}
        (finished if planned_in and end else in_progress).append(m["key"])
        if planned_in and not end:
            more.append(m["key"])
    carried = {m["key"] for m in methods}
    reach = {k: max([v for v in (timing.get(k) or {}).values() if isinstance(v, (int, float))], default=0.0) for k in in_progress}
    in_progress = sorted(in_progress, key=lambda k: reach[k])   # stable: equal reach keeps the method order
    return {"finished": finished, "in_progress": in_progress, "more_budgets": more, "ladder": ends,
            "ladder_top_s": LADDER_TOP_S,
            "scheduled": [{"label": label, "note": note} for key, label, note in SCHEDULED
                          if key not in carried and (scheduled is None or key in scheduled)]}


def summary_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """The few kB the Progress page and the guide need (the protocol texts, the progress, the times per budget), so
    neither loads the release's full data."""
    keep = ("key", "label", "color", "budgets", "dash", "ink")
    return {"release": {k: payload["release"].get(k) for k in ("id", "updated", "generated", "scoring", "judge", "versions", "runs")},
            "timing_note": payload.get("timing_note", ""),
            "problem_sets": len(payload["catalogs"]), "problems": sum(c["laws"] for c in payload["catalogs"]),
            "methods": [{k: m[k] for k in keep if k in m} for m in payload["methods"]],
            "status": payload["status"], "progress": payload["progress"], "timing": payload["timing"],
            "summary": payload["summary"]}


def inputs_unread(inputs: Mapping[tuple[str, str, int], list[int]], keys: Iterable[str],
                  usable_cell: Any = lambda _key, _rung: True) -> dict[str, dict[str, list[int]]]:
    """{method: {budget: [runs that read fewer input columns than their problem has, runs that say how many they
    read]}} over every catalog (load_rows' ``inputs``), for the methods ``keys`` at their published budgets; a method
    whose rows never say is left out. flash-ansr reads at most as many columns as its encoder was trained on, the first
    ones, and its answer is scored as returned (ruled 2026-12-02): this is how often that happened."""
    out: dict[str, dict[str, list[int]]] = {}
    wanted = set(keys)
    for (key, _catalog, rung), (short, known) in sorted(inputs.items()):
        if key not in wanted or not usable_cell(key, rung):
            continue
        cell = out.setdefault(key, {}).setdefault(str(rung), [0, 0])
        cell[0] += short
        cell[1] += known
    return out


def catalog_meta(sizes_path: str | None, present: dict[str, int], benchmarks: Mapping[str, str] | None = None,
                 parts: Mapping[str, Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Every catalog the page lists: its problems ("laws"), its group, its ground truths' description lengths, the
    benchmark it belongs to (``benchmarks``; a catalog it does not name is a benchmark of its own), the unit the page
    averages over, and its parts within that benchmark (``parts``, catalog_subsets: "subsets", "subset_rows" and
    "subset_types", with "subset_names" where a part's name is not its subset's; or one "subset" and one "type"; by
    default the catalog is one subset named after itself, untyped)."""
    groups = {c: g for g, cs in CATALOG_GROUPS.items() for c in cs}
    per = json.load(open(sizes_path)).get("per_catalog", {}) if sizes_path and os.path.exists(sizes_path) else {}
    cats: list[dict[str, Any]] = []
    for c in sorted(set(per) | set(present), key=lambda c: (-(len(per.get(c, [])) or present.get(c, 0)), c)):   # size, then name: deterministic
        mu = np.asarray(per.get(c, []), float)
        cats.append({"key": c, "laws": int(mu.size) if mu.size else int(present.get(c, 0)), "group": groups.get(c, "other"),
                     "benchmark": (benchmarks or {}).get(c, c),
                     "mu": [round(float(np.percentile(mu, q)), 1) for q in (25, 50, 75)] if mu.size else None})
        p = (parts or {}).get(c, {})
        if "subsets" in p:
            cats[-1].update(subsets=p["subsets"], subset_rows=p["rows"], subset_types=p["types"])
            if "names" in p:
                cats[-1]["subset_names"] = p["names"]
        else:
            cats[-1].update({k: p[k] for k in ("subset", "type") if k in p})
    return cats


def rel_base(out_dir: str, site_dir: str) -> str:
    return os.path.relpath(out_dir, site_dir).replace(os.sep, "/") + "/"


UNITS_VAR = "RESULTS_V2_PRIVATE_UNITS"   # a private unit's unit.js pushes its overlay onto this list
# what a private directory held before it held units: one overlay for all its methods
LEGACY_OVERLAY = ("results_v2_private.js", "hist", "ranks", "paired", "pp", "pred", "pv")


def prune_units(pdir: str, written: set[str]) -> None:
    """Remove the units under pdir/m/ and pdir/p/ this export did not write (a method no longer private, or gone), and
    the one-overlay layout the units replace. Nothing else under pdir is touched."""
    for sub, depth in (("m", 1), ("p", 2)):
        top = os.path.join(pdir, sub)
        for d in sorted(glob.glob(os.path.join(top, *["*"] * depth))):
            if os.path.isdir(d) and d not in written:
                shutil.rmtree(d)
        for d in sorted(glob.glob(os.path.join(top, "*"))) + [top]:
            if os.path.isdir(d) and not os.listdir(d):
                os.rmdir(d)
    for name in LEGACY_OVERLAY:
        path = os.path.join(pdir, name)
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.exists(path):
            os.remove(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("release")
    ap.add_argument("out")
    ap.add_argument("--title", default=None)
    ap.add_argument("--notes", default="")
    ap.add_argument("--engine", default="acj-4-llm_0.15", help="the SimpliPy engine the judge used (srbf table's default): the ground truths' canonical forms")
    ap.add_argument("--sizes", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results-site", "data", "catalog_mu.json"),
                    help="every catalog's ground-truth description lengths (scripts/catalog_mu.py; default: results-site/data/catalog_mu.json)")
    ap.add_argument("--site-dir", default=None, help="results-site directory (default: two levels above out.js); the private overlay's base path is relative to it (the release's is data/<release>/)")
    ap.add_argument("--public", default=",".join(m[0] for m in METHODS))
    ap.add_argument("--private", default="")
    ap.add_argument("--scheduled", default=",".join(k for k, _, _ in SCHEDULED),
                    help="the SCHEDULED methods this release lists as scheduled (comma-separated keys; '' for none)")
    ap.add_argument("--private-dir", default=None)
    ap.add_argument("--lenient-metadata", action="store_true",
                    help="take a catalog's own name for a row that names no benchmark or subset, and count a row that names "
                         "no problem type as untyped (local builds); by default such rows are refused, since a release "
                         "must not guess them")
    ap.add_argument("--methods-file", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results-site", "private", "methods.json"),
                    help="JSON list of local-only method entries, shaped like METHODS (default: results-site/private/methods.json, if it exists)")
    a = ap.parse_args()
    scheduled = {k for k in a.scheduled.split(",") if k}
    if scheduled - {k for k, _, _ in SCHEDULED}:
        sys.exit(f"--scheduled names methods SCHEDULED does not list: {sorted(scheduled - {k for k, _, _ in SCHEDULED})}")
    if a.methods_file and os.path.exists(a.methods_file):
        METHODS.extend(tuple(entry) for entry in json.load(open(a.methods_file)))
    public = [k for k in a.public.split(",") if k]
    private = [k for k in a.private.split(",") if k]
    known = {m[0] for m in METHODS}
    for k in public + private:
        if k not in known:
            sys.exit(f"unknown method key {k!r}; add it to METHODS")
    if set(public) & set(private):
        sys.exit(f"a method cannot be both public and private: {sorted(set(public) & set(private))}")
    if private and not a.private_dir:
        sys.exit("--private needs --private-dir")
    out_dir = os.path.dirname(os.path.abspath(a.out))
    site_dir = os.path.abspath(a.site_dir) if a.site_dir else os.path.abspath(os.path.join(out_dir, "..", ".."))
    dpath = os.path.join(a.root, "dnf.json")
    if os.path.exists(dpath):
        DNF.update({k: int(v["rung"]) for k, v in json.load(open(dpath)).items() if isinstance(v, dict) and "rung" in v})
    benchmarks: dict[str, str] = {}
    row_subsets: dict[str, dict[int, str]] = {}
    row_types: dict[str, dict[int, str]] = {}
    inputs_read: dict[tuple[str, str, int], list[int]] = {}
    data = load_rows(a.root, benchmarks, row_subsets, strict=not a.lenient_metadata, types=row_types, inputs=inputs_read)
    # how many runs the release makes on each problem: the explorer offers that many in its Predictions view
    runs = len({d for per in data.values() for cell in per.values() for d, _ in cell})
    derive_improvability(data, improvability_pool(public), usable)
    present: dict[str, int] = defaultdict(int)
    for mk in data:
        for (c, r), rows in data[mk].items():
            present[c] = max([present[c]] + [len(rs) for rs in by_draw(rows).values()])
    sizes0 = {c["key"]: c["laws"] for c in catalog_meta(a.sizes, present, benchmarks)}
    held: dict[str, set[int]] = defaultdict(set)     # the rows the table holds of each catalog
    for mk in data:
        for (c, _r), rows in data[mk].items():
            held[c].update(k[1] if isinstance(k, tuple) else k for k in rows)
    parts = catalog_subsets(row_subsets, sizes0, row_types, held)
    cats = catalog_meta(a.sizes, present, benchmarks, parts)
    sizes = {c["key"]: c["laws"] for c in cats}
    pdata, psizes = part_cells(data, parts)   # the catalogs of several parts, cut by part
    data_all = {m: {**data.get(m, {}), **pdata.get(m, {})} for m in set(data) | set(pdata)}
    sizes_all = {**sizes, **psizes}

    tpath0 = os.path.join(a.root, "timing.json")
    timing_all: dict[str, Any] = {}
    if os.path.exists(tpath0):
        timing_all = {k: v for k, v in json.load(open(tpath0)).items() if isinstance(v, dict) and not k.startswith("__")}

    def build(keys: list[str], base: str) -> tuple[dict[str, Any], dict[str, Any]]:
        methods = [m for m in METHODS if m[0] in keys]
        cells: dict[str, Any] = {}
        hists: dict[str, Any] = {k: {} for k in HIST_SPECS}
        status: dict[str, Any] = {}
        progress: dict[str, Any] = {}
        plans: dict[str, set[tuple[int, str, int]] | None] = {}
        for key, label, param, color, group, prov, ukey, _sel in methods:
            cells[key] = {}
            for (c, r), rows in sorted(data_all.get(key, {}).items()):
                if not usable(key, r):
                    continue
                cells[key].setdefault(c, {})[str(r)] = summarize_cell(rows, sizes_all.get(c))
                problems = problems_of(rows, sizes_all.get(c))[0]
                for hk, (lo, hi, _tf) in HIST_SPECS.items():
                    for name, answered in [(hk, False)] + ([(hk + ANSWERED, True)] if hk in WORST else []):
                        h = hist_of(problems, hk, lo, hi, answered)
                        if h is not None:
                            hists.setdefault(name, {}).setdefault(key, {}).setdefault(c, {})[str(r)] = h
            plans[key] = planned_cells(a.root, ukey, lambda r, k=key: usable(k, r) and r not in PLAN_DROPPED.get(k, ()))
            published = {cr: rows for cr, rows in data.get(key, {}).items() if usable(key, cr[1])}
            status[key] = status_of(published, sizes, plans[key])
            progress[key] = progress_of(published, sizes, plans[key])
        unread = inputs_unread(inputs_read, [m[0] for m in methods], usable)
        timing: dict[str, Any] = {}
        timing_note = ""
        tpath = os.path.join(a.root, "timing.json")
        if os.path.exists(tpath):
            t = json.load(open(tpath))
            timing = {k: v for k, v in t.items() if k in keys and isinstance(v, dict)}
            # a DNF budget has no time either, even if the reference machine finished it before a fit's memory error
            timing = {k: {r: x for r, x in v.items() if not str(r).isdigit() or usable(k, int(r))} for k, v in timing.items()}
            timing_note = t.get("note", "")
        listed = listed_metrics(cells)
        payload: dict[str, Any]
        payload = {"schema": 2, "base": base,
                   "release": {"id": a.release, "title": a.title or a.release, "notes": a.notes, "runs": runs, "versions": release_versions(keys), "generated": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
                               "updated": dt.datetime.now().astimezone().isoformat(timespec="minutes"),   # with its offset: shown in the reader's time zone
                               "scoring": "Every method is allowed to return one formula per problem, its prediction, and picks it by its own rule. The ? after a method's name describes that rule; the label beside it says who chose the method's settings.",
                               "judge": "Every prediction is checked the same way against the true formula. Numeric Recovery: it reproduces the 512 held-out points almost exactly (FVU at most 2^-23: a typical error of at most 0.035 % of the true values' spread). Symbolic Recovery: once both formulas are simplified into a standard form, they are identical when their numbers are ignored (so x^2 matches x^3; stricter versions also check exponents and all numbers)."},
                   "catalogs": cats, "rungs": published_rungs(r for per in cells.values() for by_rung in per.values() for r in by_rung), "nb": NB, "metrics": listed, "paired_keys": PAIRED_KEYS, "rank_keys": [k for k in RANK_KEYS if k in {m["key"] for m in listed}],
                   # budget: what one rung of the ladder buys. "candidates" is a count a generative method draws;
                   # PySR's rungs are search iterations, which have no place on the candidate axis of the site.
                   "methods": [{"key": k, "label": l, "param": PARAM_LABEL.get(p, p), "budget": p if p in ("iterations", "seconds", "restarts") else "candidates",
                                "color": col, "group": g, "provenance": prov,
                                "selection": sel or (FLASH_ANSR_SELECTION if g == "flash-ansr" else ""),
                                # the budgets its run plan holds (None without a plan): a budget outside them is never run
                                "budgets": sorted({r for _, _, r in plan}) if (plan := plans.get(k)) else None, **METHOD_STYLE.get(k, {})}
                               for k, l, p, col, g, prov, _, sel in methods],
                   "cells": cells, "status": status, "progress": progress, "timing": timing, "timing_note": timing_note,
                   "inputs_unread": unread}
        payload["summary"] = progress_summary(payload["methods"], status, timing, scheduled)
        return payload, hists

    def write_set(payload: dict[str, Any], hists: dict[str, Any], cells: tuple[dict[str, Any], dict[str, Any]], out_js: str, out_dir: str, var: str, note: str | None) -> None:
        os.makedirs(os.path.join(out_dir, "hist"), exist_ok=True)
        body = json.dumps(payload, separators=(",", ":"))
        _write_if_changed(out_js, f"(window.{var}=window.{var}||[]).push({body});\n" if var == UNITS_VAR else f"window.{var} = {body};\n")
        rel = json.dumps(payload["release"]["id"])
        for hk, per in hists.items():
            lo, hi, _ = HIST_SPECS[hk.split(ANSWERED)[0]]   # an answered-only reading shares its metric's bins
            with open(os.path.join(out_dir, "hist", hist_file(hk)), "w") as fh:
                fh.write("window.RESULTS_V2_HIST=window.RESULTS_V2_HIST||{};(function(){var R=window.RESULTS_V2_HIST;R[%s]=R[%s]||{};var H=R[%s];H[%s]=H[%s]||{lo:%s,hi:%s,nb:%d,cells:{}};Object.assign(H[%s].cells,%s);})();\n" % (
                    rel, rel, rel, json.dumps(hk), json.dumps(hk), lo, hi, NB, json.dumps(hk), json.dumps(per, separators=(",", ":"))))
        write_slot_cells(out_dir, payload["release"]["id"], *cells)
        if note is None:
            return
        with_data = [k for k in payload["cells"] if payload["cells"][k]]
        pairs = {pk for per in cells[0].values() for pk in per}
        print(f"{note}: {out_js} ({os.path.getsize(out_js) // 1024} kB), hist/ {len(hists)} files, ranks/ and paired/ {len(pairs)} pairs; methods with data: {with_data}; status {payload['status']}")

    def order(keys: list[str]) -> list[str]:
        return [m[0] for m in METHODS if m[0] in keys]

    # Every pair at every slot: every budget the page steps through (its "rungs") and every time limit, each method
    # bracketed over its complete budgets (brackets above); D.slots tells the page where every method sits.
    payload, hists = build(public, f"data/{a.release}/")   # where the site serves a release, wherever this export writes it
    slots = [str(r) for r in payload["rungs"]] + [budget_key(t) for t in TIME_SLOTS]
    at = brackets(data, public, sizes, timing_all, slots)
    pub = order(public)
    cells = slot_cells(data_all, [(ka, kb) for i, ka in enumerate(pub) for kb in pub[i + 1:]], with_part_places(at, parts, data_all), slots,
                       payload["rank_keys"])
    payload["slots"] = {"rungs": payload["rungs"], "budgets": [budget_key(t) for t in TIME_SLOTS], "seconds": TIME_SLOTS,
                        "at": at, "stamp": stamps(at), "basis": {}}
    pred_all, truth = load_expressions(a.root, public + private)   # the rows are read once; each side keeps its own
    pred = {k: v for k, v in pred_all.items() if k[0] in public and usable(k[0], k[2])}   # the budgets the release publishes, and no others
    canonical = canonical_truths(truth, a.engine, os.path.join(a.root, "canonical_truth_cache.json"))
    payload["pred"] = write_predictions(out_dir, a.release, pred, truth, sizes, canonical)
    payload["pred_block"] = PRED_BLOCK
    payload["pp"] = write_values(out_dir, a.release, data, public, sizes)
    # what paired_cell_at and rank_pair_cell_at read of every problem, for the page to compute both at any position (pv/)
    payload["pv"] = write_pair_values(out_dir, a.release, data, public, sizes, payload["rank_keys"])
    payload["time_budgets"] = TIME_BUDGETS   # the time limits the Correlations view offers, as the Ranks view does
    write_set(payload, hists, cells, a.out, out_dir, "RESULTS_V2", f"public release {a.release}")
    with open(os.path.join(out_dir, "summary.js"), "w") as fh:   # the Progress page and the guide read this, not results.js
        fh.write("window.RESULTS_V2_SUMMARY = " + json.dumps(summary_payload(payload), separators=(",", ":")) + ";\n")
    if private:
        pdir = os.path.abspath(a.private_dir)
        os.makedirs(pdir, exist_ok=True)
        priv = order(private)
        units = {m: build([m], rel_base(os.path.join(pdir, "m", m), site_dir)) for m in priv}
        own = {m: {str(r) for r in units[m][0]["rungs"]} for m in priv}
        times = [budget_key(t) for t in TIME_SLOTS]
        release_slots = {str(r) for r in payload["rungs"]}
        # every private pair and every private-public pair, computed once over every slot any of them needs (each
        # method bracketed over its complete budgets, as in one overlay), then cut into units: a unit keeps the release's
        # slots, the time limits and its own methods' budgets, so it names no other private method's budget
        pslots = [str(r) for r in sorted(set(payload["rungs"]).union(*(units[m][0]["rungs"] for m in priv)))] + times
        pat = brackets(data, priv + pub, sizes, timing_all, pslots)
        pairs = [(ka, kb) for i, ka in enumerate(priv) for kb in priv[i + 1:]]
        pcells = slot_cells(data_all, pairs + [(ka, kb) for ka in priv for kb in pub], with_part_places(pat, parts, data_all), pslots,
                            payload["rank_keys"])

        def cut(take: Any, keep: set[str]) -> tuple[dict[str, Any], dict[str, Any]]:
            """The cells of the pairs `take(pair key)` accepts, at the slots in `keep`."""
            return tuple({name: {pk: {c: {s: v for s, v in by_slot.items() if s in keep} for c, by_slot in per_cat.items()}
                                 for pk, per_cat in per.items() if take(pk)}
                          for name, per in part.items()} for part in pcells)   # type: ignore[return-value]

        written: set[str] = set()
        for m in priv:
            udir = os.path.join(pdir, "m", m)
            up, uh = units[m]
            keep = release_slots | own[m] | set(times)
            # basis: the release's stamps of the public partners its cells were computed against (fresh while they match)
            up["slots"] = {"rungs": sorted(int(s) for s in release_slots | own[m]), "budgets": times, "seconds": TIME_SLOTS,
                           "at": {m: {s: v for s, v in pat[m].items() if s in keep}}, "stamp": {}, "basis": {m: dict(payload["slots"]["stamp"])}}
            up["pv"] = write_pair_values(udir, a.release, data, [m], sizes, payload["rank_keys"])
            # the Predictions and Correlations views' files (tools/seal.mjs seals them one file at a time); the ground
            # truth's are the release's own, public already, so none are written here
            up["pred"] = write_predictions(udir, a.release, {k: v for k, v in pred_all.items() if k[0] == m and usable(m, k[2])}, {}, sizes)
            up["pred_block"] = PRED_BLOCK
            up["pp"] = write_values(udir, a.release, data, [m], sizes, with_truth=False)
            against_release = cut(lambda pk, m=m: m in pk.split("|") and not set(pk.split("|")) <= set(priv), keep)
            write_set(up, uh, against_release, os.path.join(udir, "unit.js"), udir, UNITS_VAR, None)
            written.add(udir)
        for ka, kb in pairs:
            lo, hi = sorted((ka, kb))
            udir = os.path.join(pdir, "p", lo, hi)
            up = {"schema": 2, "base": rel_base(udir, site_dir), "release": {"id": a.release}, "methods": [], "pair": [lo, hi]}
            between = cut(lambda pk, both={ka, kb}: set(pk.split("|")) == both, release_slots | own[ka] | own[kb] | set(times))
            write_set(up, {}, between, os.path.join(udir, "unit.js"), udir, UNITS_VAR, None)
            written.add(udir)
        prune_units(pdir, written)
        with_data = [m for m in priv if units[m][0]["cells"][m]]
        print(f"private units: {len(priv)} method(s) and {len(pairs)} pair(s) of them in {pdir} (never inside the deployed tree); "
              f"methods with data: {with_data}; status {({m: units[m][0]['status'][m] for m in priv})}")


if __name__ == "__main__":
    main()
