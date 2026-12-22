"""srbf's fitter (``srbf.fit``) reproduces flash-ansr 0.20.1's candidate path, fit by fit.

The golden fixtures in ``tests/fixtures/fit`` were recorded from flash-ansr 0.20.1 itself, through srbf 0.22.0's oracle,
by ``scripts/make_fitter_fixtures.py``, on formula problems of Release 2026-12. Each oracle case holds the job flash-ansr's
worker was handed, its result, every random draw, the pool and its order under the two-part code; each refiner case one
``Refiner.fit`` with a given optimizer and starting-value noise. The port is run on the same jobs.

SimpliPy 0.16 writes a fraction as one token (``1/2``), where 0.15 wrote three (``/ 1 2``). The cases the document's
``respelled`` key names were rewritten after recording in that one respect: each fraction the reference wrote as
``/ p q`` with two integer leaves is the token ``p/q`` (a skeleton loses the same two positions, an infix writes
``p/q``). Their numbers, counts, prices and draws are the reference's.

The cases the document's ``rerecorded`` key names differ from the reference in more than that, and were reviewed as
intended: their outputs (result, warning, draws, pool, rows, candidates, reason) are srbf's own on SimpliPy 0.16, run
on the reference's job, problem, data and seed. The key gives the reason for each: the 0.16 engine writes another tree
(the same tokens in another order, other node counts, or another fit and price that follow the tree), the ladder's
spelling log writes ``p/(q*s)`` as ``(p/q)/s``, a respelled candidate keeps its unspelled constants fitted, or a
fraction is one fitted slot. Its ``again`` key names the one case recorded once more on SimpliPy 0.16.3, which simplifies
that law further, and why. Every other case is compared to the reference as recorded.

Compared exactly: tokens, slots, counts, flags, which fits converged, the order of the pool, the spellings, and every
random draw (bit for bit: a seeded fit must draw the same starting values). Compared to 1e-12 relative: constants,
losses, FVUs, prices, scores, predictions and the numbers written into an expression (the fits are computed by the same
code on the same versions of numpy and scipy; the tolerance leaves room for a different CPU's last bits only).

The cases :data:`SLOTS_KEPT` names differ from the reference by one rule of srbf's own: under
``refine_scope='placeholders'``, which every re-spelling of the constant ladder is fitted under, a canonical form that
simplifies after the fit keeps its fitted values as ``<constant>`` slots (``srbf.fit.candidate.canonicalize_fitted``),
where flash-ansr 0.20.1 wrote them as fixed numbers. They are compared to the reference under 0.20.1's rule, and checked
to differ from it under srbf's in those slots only. They are not re-recorded: the reference is flash-ansr 0.20.1, and no
flash-ansr release holds this rule beside the rest of 0.20.1's behaviour.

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
    """The residual floor in the target's units: :data:`FLOOR` times the variance of its finite values."""
    finite = np.asarray(y, dtype=float).ravel()
    finite = finite[np.isfinite(finite)]
    return FLOOR * float(np.var(finite)) if finite.size else 0.0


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


def _job(case: dict[str, Any], engine: Any, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    from srbf.fit import ConstantLadderConfig

    job = json.loads(json.dumps(case["job"]))
    ladder = job.get("constant_ladder")
    if isinstance(ladder, dict) and "__ladder__" in ladder:
        job["constant_ladder"] = ConstantLadderConfig.from_mapping(ladder["__ladder__"])
    index = case["problem_index"]
    job.update(simplipy_engine=engine, X=arrays[f"X{index}"], y=arrays[f"y{index}"])
    return job


ORACLE = [c for c in CASES if c["kind"] == "oracle" and c.get("job") is not None]
REFINER = [c for c in CASES if c["kind"] == "refiner"]

_CVGP = "cvgp-trigonometric-control-variable-datasets"
#: The oracle cases whose candidates keep fitted values as slots where flash-ansr 0.20.1 wrote them as numbers (the
#: module docstring), each with the values it keeps.
SLOTS_KEPT = {
    f"{_CVGP}/inv_nv8_nt812_prog_19_totalvars_50_rand_7/restarts4":
        "the ladder's re-spelling collapses: eleven constants stay fitted, among them 0.8683, 0.5035, 0.5331 and 0.795",
    "erbench-oeis/A172045_alpha0.5/restarts4":
        "the re-spelling of the duplicate with the exponents free collapses: its three coefficients stay fitted",
    "livermore2/Livermore2-Vars2-7/restarts4":
        "the ladder's re-spelling collapses: 2.65 and 1.6499999999999997 stay fitted",
    "poly/Poly-5/restarts4":
        "the ladder's re-spelling collapses: the offset 0.5235987755982986 stays fitted",
}


def _rule_of_0201(monkeypatch: Any) -> None:
    """flash-ansr 0.20.1's rule in srbf's fitter: under ``'placeholders'`` every literal of the canonical form is read
    as written, so none is a slot."""
    import srbf.fit.candidate as candidate

    monkeypatch.setattr(candidate, "_take_written", lambda token, remaining: True)


def test_every_case_the_slots_rule_moves_is_an_oracle_case():
    assert set(SLOTS_KEPT) <= {_case_id(c) for c in ORACLE}


def test_the_fixtures_cover_every_stratum():
    """The recorded cases include each kind of fit the port has to get right."""
    for stratum in ("merged", "canonical_same_slots", "typed_duplicate", "ladder_replaces", "ladder_beside",
                    "constant_free", "no_fit", "combinations", "scope_all", "refiner"):
        assert DOCUMENT["strata"].get(stratum, 0) > 0, stratum
    assert DOCUMENT["reference"] == {"srbf": "0.22.0", "flash-ansr": "0.20.1"}


@pytest.mark.parametrize("case", ORACLE, ids=_case_id)
def test_two_part_weights_match_the_reference(case, arrays):
    from srbf.fit import two_part_weights

    y = arrays[f"y{case['problem_index']}"]
    n_points = int(np.isfinite(y[:, 0]).sum())
    assert two_part_weights(n_points) == case["job"]["ranking_weights"]


@pytest.mark.parametrize("case", ORACLE, ids=_case_id)
def test_the_candidate_path_reproduces_the_reference(case, engine, arrays, monkeypatch):
    import srbf.fit.candidate as candidate
    from srbf.fit import Refiner, dedup_respelled, order_rows
    from srbf.oracle import _fitted_rows

    log: list[list[Any]] = []
    recording = _recording(log)
    monkeypatch.setattr(candidate, "_generator", lambda seed: None if seed is None else recording(seed))
    if _case_id(case) in SLOTS_KEPT:
        _rule_of_0201(monkeypatch)
    job = _job(case, engine, arrays)
    numpy_errors = job.get("numpy_errors")
    with np.errstate(all=numpy_errors) if numpy_errors else np.errstate():
        result, warning = candidate.refine_candidate(job)
    assert warning == case["warning"]
    y = arrays[f"y{case['problem_index']}"]
    found = _same(_plain(result), case["result"], "result", y)
    assert found is None, found
    found = _mismatch(log, case["draws"], "draws", exact=True)
    assert found is None, found

    n_points = int(np.isfinite(y[:, 0]).sum())
    pool = dedup_respelled(_fitted_rows(result))
    if case["pool"] is None:
        assert pool == []
        return
    found = _same(_plain(pool), case["pool"], "pool", y)
    assert found is None, found
    rows = order_rows(pool, n_points)
    found = _same(_plain(rows), case["rows"], "rows", y)
    assert found is None, found

    # the candidates the oracle builds from the rows: the fitted expression written out
    problem = PROBLEMS[case["problem_index"]]
    n_inputs = int(arrays[f"X{case['problem_index']}"].shape[1])
    names = problem["variables"]
    mapping = {f"x{i + 1}": str(n) for i, n in enumerate(names)} if names and len(names) == n_inputs else None
    built = []
    for row in rows:
        refiner = Refiner.from_serialized(simplipy_engine=engine, n_variables=n_inputs, expression=list(row["expression"]),
                                          n_inputs=n_inputs, fits=row["fits"],
                                          refine_scope=row.get("refine_scope", case["refine"]["scope"]))
        if not refiner.valid_fit or not refiner.all_constants_values:
            continue
        built.append({"expression": list(row["expression"]),
                      "prefix": list(refiner.transform(list(row["expression"]), return_prefix=True)),
                      "infix": str(refiner.transform(list(row["expression"]), return_prefix=False,
                                                     variable_mapping=mapping)),
                      "constants": np.asarray(refiner.all_constants_values[0][0], dtype=float).ravel().tolist()})
    reference = [{k: c[k] for k in ("expression", "prefix", "infix", "constants")} for c in case["candidates"]]
    found = _mismatch(built, reference, "candidates")
    assert found is None, found


@pytest.mark.parametrize("case", REFINER, ids=_case_id)
def test_the_refiner_reproduces_the_reference(case, engine, arrays):
    from srbf.fit import Refiner

    index = case["problem_index"]
    X, y = arrays[f"X{index}"], arrays[f"y{index}"]
    log: list[list[Any]] = []
    rng = _recording(log)(case["seed"])
    refiner = Refiner(simplipy_engine=engine, n_variables=int(X.shape[1]))
    try:
        refiner.fit(case["candidate"], X, y, p0=None if case["p0"] is None else np.asarray(case["p0"]),
                    p0_noise=case["p0_noise"], p0_noise_kwargs=case["p0_noise_kwargs"], n_restarts=case["n_restarts"],
                    method=case["method"], converge_error="ignore", refine_scope="fittable", rng=rng)
        error = None
    except Exception as exc:  # noqa: BLE001 - the reference's exception, recorded the same way
        error = f"{type(exc).__name__}: {exc}"
    assert error == case["error"]
    found = _mismatch(log, case["draws"], "draws", exact=True)
    assert found is None, found
    if error is not None:
        return
    found = _same({"fits": _plain([[c, cov, loss] for c, cov, loss in refiner.all_constants_values])},
                  {"fits": case["fits"]}, "", y)
    assert found is None, found
    assert refiner.valid_fit == case["valid_fit"]
    assert _close(float(refiner.loss), case["loss"]) or max(float(refiner.loss), case["loss"]) <= _loss_floor(y)
    if "predict" in case:
        with np.errstate(all="ignore"):
            found = _mismatch(_plain(np.asarray(refiner.predict(X[:8]), dtype=float)), case["predict"], "predict")
        assert found is None, found
        found = _mismatch(_plain(refiner.transform(case["candidate"], return_prefix=True)), case["transform"], "transform")
        assert found is None, found


def _oracle_candidates(case: dict[str, Any], engine: Any, arrays: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """srbf's oracle on the case's ground truth, data and seed: its candidates, plain, as the fixtures store them."""
    from dataclasses import fields

    from srbf.fit import RefineConfig
    from srbf.oracle import refit_formula

    settings = dict(case["refine"])
    known = {f.name for f in fields(RefineConfig)}
    # the one setting the port leaves out is a generation pool's; the reference ran it off
    assert {k: settings.pop(k) for k in list(settings) if k not in known} == {"prune_constant_budget": 0.0}
    problem = PROBLEMS[case["problem_index"]]
    index = case["problem_index"]
    seed = tuple(case["seed"]) if isinstance(case["seed"], list) else case["seed"]
    fit = refit_formula(problem["expression"], arrays[f"X{index}"], arrays[f"y{index}"], engine=engine,
                        refine=RefineConfig.from_mapping(settings), seed=seed,
                        variable_names=problem["variables"] or None)
    assert fit.reason == case["reason"]
    return _plain([{"expression": c.expression, "prefix": c.prefix, "infix": c.infix, "skeleton": c.skeleton,
                    "constants": c.constants, "fvu": c.fvu, "mdl": c.mdl, "score": c.score, "n_nodes": c.n_nodes,
                    "pareto_rank": c.pareto_rank, "spelling": c.spelling, "typed_frozen": c.typed_frozen,
                    "typed_thaw": c.typed_thaw} for c in fit.candidates])


@pytest.mark.parametrize("case", ORACLE, ids=_case_id)
def test_the_oracle_reproduces_the_reference(case, engine, arrays, monkeypatch):
    """srbf's oracle (``refit_formula`` on srbf.fit) gives the candidates srbf 0.22.0's oracle gave on flash-ansr 0.20.1,
    field by field, from the problem's ground truth, data and seed (a case :data:`SLOTS_KEPT` names: under 0.20.1's
    rule)."""
    if _case_id(case) in SLOTS_KEPT:
        _rule_of_0201(monkeypatch)
    built = _oracle_candidates(case, engine, arrays)
    found = _same(built, case["candidates"], "candidates", arrays[f"y{case['problem_index']}"])
    assert found is None, found


def _kept_slots(port: dict[str, Any], reference: dict[str, Any], path: str) -> tuple[int, str | None]:
    """How many slots ``port`` keeps where ``reference`` wrote a number, and where else the two differ (None: nowhere).

    The expressions are read side by side: a slot of both holds the same constant; a slot of ``port`` where
    ``reference`` wrote a number holds that number; every other token is the same."""
    expression, written = port["expression"], reference["expression"]
    if len(expression) != len(written):
        return 0, f"{path}.expression: {expression!r} != {written!r}"[:600]
    port_values, reference_values = iter(port["constants"]), iter(reference["constants"])
    kept = 0
    for i, (token, other) in enumerate(zip(expression, written)):
        if token == "<constant>" and other == "<constant>":
            found = _mismatch(next(port_values, None), next(reference_values, None), f"{path}.constants (slot {i})")
        elif token == "<constant>":
            kept += 1
            found = _mismatch(repr(next(port_values, None)), other, f"{path}.expression[{i}] (kept slot)")
        else:
            found = _mismatch(token, other, f"{path}.expression[{i}]")
        if found:
            return kept, found
    if next(port_values, None) is not None or next(reference_values, None) is not None:
        return kept, f"{path}.constants: {port['constants']!r} against {reference['constants']!r}"
    return kept, None


@pytest.mark.parametrize("case", [c for c in ORACLE if _case_id(c) in SLOTS_KEPT], ids=_case_id)
def test_a_listed_case_differs_from_the_reference_in_its_kept_slots_only(case, engine, arrays):
    """Under srbf's rule a case :data:`SLOTS_KEPT` names gives the reference's candidates in the same order, with the same
    realized forms, fits, prices and scores; its expressions keep slots where the reference wrote the fitted numbers,
    and at least one does."""
    built = _oracle_candidates(case, engine, arrays)
    reference = case["candidates"]
    assert len(built) == len(reference)
    y = arrays[f"y{case['problem_index']}"]
    kept = 0
    for i, (port, other) in enumerate(zip(built, reference)):
        rest = {k: v for k, v in port.items() if k not in ("expression", "constants")}
        found = _same(rest, {k: v for k, v in other.items() if k not in ("expression", "constants")},
                      f"candidates[{i}]", y)
        assert found is None, found
        slots, found = _kept_slots(port, other, f"candidates[{i}]")
        assert found is None, found
        kept += slots
    assert kept > 0, "the case is listed, but no candidate keeps a slot the reference wrote as a number"


def test_the_oracle_orders_by_the_two_part_code_only():
    from srbf.oracle import TWO_PART, two_part_ranking

    assert two_part_ranking(None) == two_part_ranking({"mode": "mdl"}) == TWO_PART
    for other in ({"mode": "mdl", "mdl_strength": 0.01}, {"mode": "weighted", "weights": {"n_nodes": 0.05}},
                  {"mode": "pareto"}, "mdl"):
        with pytest.raises(ValueError, match="two-part code only|must be a mapping"):
            two_part_ranking(other)
