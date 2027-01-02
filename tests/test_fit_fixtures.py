"""srbf's fitter (``srbf.fit``) gives the fits recorded from it, on formula problems of Release 2026-12.

``tests/fixtures/fit`` holds problems with their data and two kinds of cases. An oracle case is one
``srbf.oracle.refit_formula`` of a problem's formula with given settings and seed: the result of its one candidate, every
random draw, and the answers in their order. A refiner case is one ``Refiner.fit`` with a given optimizer and noise on the
starting values. :func:`record_oracle` and :func:`record_refiner` run them, for ``scripts/make_fitter_fixtures.py``, which
writes the fixtures, and for the tests. A change of the fitter that moves an answer fails here; it is recorded anew
together with its reason.

Each problem has 50 points and at most as many constants. The search for a formula with more constants than points is
tested in ``test_fit_levenberg_marquardt.py``.

Compared exactly: tokens, slots, counts, flags, which fits converged, the order of the answers, the spellings, and every
random draw (bit for bit: a seeded fit must draw the same starting values). Compared to 1e-12 relative: constants,
losses, FVUs, prices, scores, predictions and the numbers written into an expression (the tolerance leaves room for a
different CPU's last bits only).

One exception, the fitter's own floor: a perfect fit's residual is round-off, which another CPU or libm computes
differently (an FVU of 0.0 on one machine, 1.2e-32 on another). Below the floor the scorer applies, the fitter cannot
tell such values apart: the score clamps an FVU at float64's epsilon, and the spelling radius clamps the residual at
the same level. So an FVU at or below that epsilon, a fit's loss at or below epsilon times the target's variance, and
the covariance of such a fit compare as equal; above the floor, the 1e-12 holds.
"""
from __future__ import annotations

import gzip
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "fit"
RELATIVE = 1e-12
FLOOR = float(np.finfo(np.float64).eps)     # srbf.fit.scoring.FLOAT64_EPS, the score's floor
BELOW_FLOOR = "below the floor"
_NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?|[-+]?inf|nan")


def _document() -> dict[str, Any]:
    with gzip.open(FIXTURES / "fixtures.json.gz", "rt", encoding="utf-8") as handle:
        return json.load(handle)


DOCUMENT = _document()
CASES = DOCUMENT["cases"]
PROBLEMS = {p["index"]: p for p in DOCUMENT["problems"]}


def _case_id(case: dict[str, Any]) -> str:
    problem = PROBLEMS[case["problem_index"]]
    return f"{problem['catalog']}/{problem['eq_id']}/{case['setting']}"


@pytest.fixture(scope="module")
def engine() -> Any:
    from simplipy import SimpliPyEngine

    return SimpliPyEngine.load(DOCUMENT["engine"], install=True)


@pytest.fixture(scope="module")
def arrays() -> Any:
    with np.load(FIXTURES / "arrays.npz", allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def _plain(value: Any) -> Any:
    """``value`` as the fixtures store it (the generator's ``_plain``)."""
    if hasattr(value, "to_dict") and not isinstance(value, dict):
        return {"__ladder__": _plain(value.to_dict())}
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _close(a: float, b: float) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if a == b:
        return True
    if math.isinf(a) or math.isinf(b):
        return False
    return abs(a - b) <= RELATIVE * max(abs(a), abs(b))


def _floored(value: Any, loss_floor: float) -> Any:
    """``value`` (plain, as the fixtures store it) with every residual-scale number below the fitter's floor replaced
    by one marker: an FVU at or below :data:`FLOOR`, and a fit ``[constants, covariance, loss]`` whose loss is at or
    below ``loss_floor`` keeps its constants, its covariance and loss become the marker."""
    def small(x: Any, floor: float) -> bool:
        return isinstance(x, float) and not isinstance(x, bool) and 0.0 <= x <= floor

    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key == "fvu" and small(item, FLOOR):
                out[key] = BELOW_FLOOR
            elif key == "fits" and isinstance(item, list):
                out[key] = [[fit[0], BELOW_FLOOR, BELOW_FLOOR]
                            if isinstance(fit, list) and len(fit) == 3 and small(fit[2], loss_floor)
                            else _floored(fit, loss_floor) for fit in item]
            else:
                out[key] = _floored(item, loss_floor)
        return out
    if isinstance(value, list):
        return [_floored(item, loss_floor) for item in value]
    return value


def _loss_floor(y: np.ndarray) -> float:
    """The residual floor in the unit of the losses: :data:`FLOOR` times the variance of the finite targets."""
    from srbf.fit import target_variance

    finite = np.asarray(y, dtype=float).ravel()
    finite = finite[np.isfinite(finite)]
    return FLOOR * target_variance(finite) if finite.size else 0.0


def _same(port: Any, reference: Any, path: str, y: np.ndarray) -> str | None:
    """:func:`_mismatch` of two fit records, residuals below the fitter's floor compared as equal."""
    floor = _loss_floor(y)
    return _mismatch(_floored(port, floor), _floored(reference, floor), path)


def test_the_floor_compares_only_what_the_fitter_cannot_tell_apart():
    y = np.array([[1.0], [2.0], [3.0]])
    floor = _loss_floor(y)
    assert _same({"fvu": 0.0}, {"fvu": 1.2e-32}, "r", y) is None
    assert _same({"fvu": 1e-15}, {"fvu": 1.2e-15}, "r", y) is not None              # above the floor: 1e-12 holds
    tiny = [[[1.0, 2.0], [[1e-40]], 0.0]]
    assert _same({"fits": tiny}, {"fits": [[[1.0, 2.0], [[3e-38]], floor / 2]]}, "r", y) is None
    assert _same({"fits": tiny}, {"fits": [[[1.0, 2.5], [[3e-38]], floor / 2]]}, "r", y) is not None   # constants
    assert _same({"fits": tiny}, {"fits": [[[1.0, 2.0], [[3e-38]], floor * 2]]}, "r", y) is not None   # a real loss
    assert _same({"score": -15.6}, {"score": -15.6 * (1 + 1e-9)}, "r", y) is not None


def _as_number(text: str) -> float | None:
    if _NUMBER.fullmatch(text) is None:
        return None
    return float(text)


def _same_text(a: str, b: str) -> bool:
    """Two strings equal outside their numbers, their numbers within the tolerance."""
    if a == b:
        return True
    split_a, split_b = _NUMBER.split(a), _NUMBER.split(b)
    numbers_a, numbers_b = _NUMBER.findall(a), _NUMBER.findall(b)
    return (split_a == split_b and len(numbers_a) == len(numbers_b)
            and all(_close(float(x), float(y)) for x, y in zip(numbers_a, numbers_b)))


def _mismatch(port: Any, reference: Any, path: str = "", exact: bool = False) -> str | None:
    """Where ``port`` differs from ``reference`` (None: nowhere)."""
    if isinstance(reference, dict):
        if not isinstance(port, dict) or set(port) != set(reference):
            return f"{path}: keys {sorted(port) if isinstance(port, dict) else type(port).__name__} != {sorted(reference)}"
        for key in reference:
            found = _mismatch(port[key], reference[key], f"{path}.{key}", exact)
            if found:
                return found
        return None
    if isinstance(reference, list):
        if not isinstance(port, list) or len(port) != len(reference):
            return f"{path}: {port!r} != {reference!r}"[:600]
        for i, (x, y) in enumerate(zip(port, reference)):
            found = _mismatch(x, y, f"{path}[{i}]", exact)
            if found:
                return found
        return None
    if isinstance(reference, bool) or reference is None or isinstance(port, bool) or port is None:
        return None if port is reference or port == reference and type(port) is type(reference) else f"{path}: {port!r} != {reference!r}"
    if isinstance(reference, (int, float)) and isinstance(port, (int, float)):
        if exact:
            same = (port == reference or (math.isnan(port) and math.isnan(reference))) and type(port) is type(reference)
        else:
            same = type(port) is type(reference) and _close(float(port), float(reference))
        return None if same else f"{path}: {port!r} != {reference!r}"
    if isinstance(reference, str) and isinstance(port, str):
        if exact:
            return None if port == reference else f"{path}: {port!r} != {reference!r}"
        x, y = _as_number(port), _as_number(reference)
        if x is not None and y is not None:
            return None if _close(x, y) else f"{path}: {port!r} != {reference!r}"
        return None if _same_text(port, reference) else f"{path}: {port!r} != {reference!r}"
    return f"{path}: {type(port).__name__} {port!r} != {type(reference).__name__} {reference!r}"


def _recording(log: list[list[Any]]) -> Any:
    """A generator class that logs each draw as the fixtures do: ``[name, {args, kwargs}, values]``."""

    class Recording(np.random.RandomState):
        def _logged(self, name: str, args: tuple, kwargs: dict, out: Any) -> Any:
            log.append([name, _plain({"args": list(args), **kwargs}), _plain(np.asarray(out))])
            return out

        def normal(self, *args: Any, **kwargs: Any) -> Any:
            return self._logged("normal", args, kwargs, super().normal(*args, **kwargs))

        def uniform(self, *args: Any, **kwargs: Any) -> Any:
            return self._logged("uniform", args, kwargs, super().uniform(*args, **kwargs))

        def standard_cauchy(self, *args: Any, **kwargs: Any) -> Any:
            return self._logged("standard_cauchy", args, kwargs, super().standard_cauchy(*args, **kwargs))

        def choice(self, *args: Any, **kwargs: Any) -> Any:
            return self._logged("choice", args, kwargs, super().choice(*args, **kwargs))

    return Recording


def record_oracle(problem: dict[str, Any], X: np.ndarray, y: np.ndarray, refine: dict[str, Any], seed: Any,
                  engine: Any) -> dict[str, Any]:
    """The oracle's fit of a problem's formula, plain: its candidate's result and warning, the draws and the answers."""
    import srbf.fit as fit
    import srbf.fit.candidate as candidate
    from srbf.oracle import refit_formula

    log: list[list[Any]] = []
    recording = _recording(log)
    found: dict[str, Any] = {"result": None, "warning": None}

    def refine_candidate(job: dict[str, Any]) -> Any:
        result, warning = candidate.refine_candidate(job)
        found.update(result=_plain(result), warning=warning)
        return result, warning

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(candidate, "_generator", lambda seed: None if seed is None else recording(seed))
        patch.setattr(fit, "refine_candidate", refine_candidate)
        answer = refit_formula(problem["expression"], X, y, engine=engine, refine=fit.RefineConfig.from_mapping(refine),
                               seed=tuple(seed) if isinstance(seed, list) else seed,
                               variable_names=problem["variables"] or None)
    return {**found, "draws": log, "reason": answer.reason,
            "candidates": _plain([{"expression": c.expression, "prefix": c.prefix, "infix": c.infix, "skeleton": c.skeleton,
                                   "constants": c.constants, "fvu": c.fvu, "mdl": c.mdl, "score": c.score,
                                   "n_nodes": c.n_nodes, "pareto_rank": c.pareto_rank, "spelling": c.spelling,
                                   "typed_frozen": c.typed_frozen, "typed_thaw": c.typed_thaw}
                                  for c in answer.candidates])}


def record_refiner(case: dict[str, Any], X: np.ndarray, y: np.ndarray, engine: Any) -> dict[str, Any]:
    """The refiner's fit of a case's candidate, plain: the draws, every restart, and what the first one predicts."""
    from srbf.fit import Refiner

    log: list[list[Any]] = []
    refiner = Refiner(simplipy_engine=engine, n_variables=int(X.shape[1]))
    out: dict[str, Any] = {"error": None, "draws": log}
    try:
        refiner.fit(case["candidate"], X, y, p0=None if case["p0"] is None else np.asarray(case["p0"]),
                    p0_noise=case["p0_noise"], p0_noise_kwargs=case["p0_noise_kwargs"], n_restarts=case["n_restarts"],
                    method=case["method"], converge_error="ignore", refine_scope="fittable",
                    rng=_recording(log)(case["seed"]))
    except Exception as exc:  # noqa: BLE001 - which error a fit raises is part of the record
        return {**out, "error": f"{type(exc).__name__}: {exc}"}
    out.update(fits=_plain([[c, cov, loss] for c, cov, loss in refiner.all_constants_values]),
               valid_fit=bool(refiner.valid_fit), loss=float(refiner.loss))
    if refiner.valid_fit:
        with np.errstate(all="ignore"):
            out["predict"] = _plain(np.asarray(refiner.predict(X[:8]), dtype=float))
        out["transform"] = _plain(refiner.transform(case["candidate"], return_prefix=True))
    return out


ORACLE = [c for c in CASES if c["kind"] == "oracle"]
REFINER = [c for c in CASES if c["kind"] == "refiner"]


def test_the_fixtures_cover_every_stratum():
    """The recorded cases include each kind of fit the fitter has to get right."""
    for stratum in ("merged", "canonical_same_slots", "typed_duplicate", "ladder_replaces", "ladder_beside",
                    "constant_free", "no_fit", "combinations", "scope_all", "refiner"):
        assert DOCUMENT["strata"].get(stratum, 0) > 0, stratum


def _check(found: dict[str, Any], case: dict[str, Any], y: np.ndarray) -> None:
    """``found`` is what ``case`` recorded."""
    draws = _mismatch(found.pop("draws"), case["draws"], "draws", exact=True)
    assert draws is None, draws
    mismatch = _same(found, {key: case[key] for key in found}, "case", y)
    assert mismatch is None, mismatch


@pytest.mark.parametrize("case", ORACLE, ids=_case_id)
def test_the_oracle_gives_the_recorded_fit(case, engine, arrays):
    index = case["problem_index"]
    y = arrays[f"y{index}"]
    _check(record_oracle(PROBLEMS[index], arrays[f"X{index}"], y, case["refine"], case["seed"], engine), case, y)


@pytest.mark.parametrize("case", REFINER, ids=_case_id)
def test_the_refiner_gives_the_recorded_fit(case, engine, arrays):
    index = case["problem_index"]
    y = arrays[f"y{index}"]
    found = record_refiner(case, arrays[f"X{index}"], y, engine)
    if "loss" in found and max(found["loss"], case["loss"]) <= _loss_floor(y):
        found["loss"] = case["loss"]
    _check(found, case, y)


def test_the_oracle_orders_by_the_two_part_code_only():
    from srbf.oracle import TWO_PART, two_part_ranking

    assert two_part_ranking(None) == two_part_ranking({"mode": "mdl"}) == TWO_PART
    for other in ({"mode": "mdl", "mdl_strength": 0.01}, {"mode": "weighted", "weights": {"n_nodes": 0.05}},
                  {"mode": "pareto"}, "mdl"):
        with pytest.raises(ValueError, match="two-part code only|must be a mapping"):
            two_part_ranking(other)
