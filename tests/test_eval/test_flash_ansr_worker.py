"""The adapter type ``flash_ansr_worker``: a Flash-ANSR checkpoint run by the shipped worker
(srbf/worker/models/flash_ansr_worker.py) in an environment of its own. The config resolves the block into the
worker's options without flash-ansr; the helpers spell every answer so that the judge reads it. The worker itself
needs flash-ansr, so its tests run in the worker's environment, by hand: scripts/smoke_worker_env.sh
(scripts/smoke/, docs/adapters.md)."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from own_prediction_checks import check_the_own_prediction_is_scored, engine, judged, row

import srbf.config as run_config
from srbf.metrics.numeric import fvu
from srbf.worker import srbf_worker_helpers as helpers

ROOT = Path(__file__).resolve().parents[2]


def _block(**extra):
    """A flash_ansr block as the scaling configs write it."""
    block = {
        "type": "flash_ansr_worker", "config_provenance": "author_blessed",
        "python": "{{ROOT}}/envs/flash-ansr-0.19/bin/python", "simplipy_engine": "acj-4-llm_0.16",
        "model_path": "{{ROOT}}/models/psaegert/flash-ansr-v25.0-T8-3M",
        "emission": "fittable", "refine_scope": "fittable", "constant_ladder": True, "complexity": "none", "device": "cuda",
        "evaluation_config": {
            "n_support": 512, "n_restarts": 8, "refiner_method": "curve_fit_lm", "refiner_p0_noise": "normal",
            "refiner_p0_noise_kwargs": {"loc": 0.0, "scale": 5}, "ranking": {"mode": "mdl"}, "prune_constant_budget": 0,
            "generation_config": {"method": "softmax_sampling", "kwargs": {"draws": 1024, "top_k": 0, "max_len": 160}},
            "device": "cuda"},
        "generation_overrides": {"kwargs": {"draws": 64}},
    }
    block.update(extra)
    return block


@pytest.fixture
def no_engine_download(monkeypatch):
    monkeypatch.setattr(run_config, "resolve_simplipy_engine", lambda cfg, adapter_name: object())
    monkeypatch.setenv("SRBF_ROOT", "/bench")


# -- the adapter type -----------------------------------------------------------------------------------------------
def test_the_block_resolves_into_the_workers_options(no_engine_download):
    adapter = run_config.build_model_adapter(_block(precision="bf16", refiner_workers=16))
    assert adapter.worker.name == "flash_ansr_worker.py" and adapter.python == "/bench/envs/flash-ansr-0.19/bin/python"
    options = adapter.options
    assert options["model_path"] == "/bench/models/psaegert/flash-ansr-v25.0-T8-3M"
    assert options["generation"] == {"method": "softmax_sampling", "kwargs": {
        "draws": 64, "top_k": 0, "max_len": 160, "emission": "fittable"}}
    assert options["refine"] == {"n_restarts": 8, "method": "curve_fit_lm", "p0_noise": "normal",
                                 "p0_noise_kwargs": {"loc": 0.0, "scale": 5}, "scope": "fittable",
                                 "prune_constant_budget": 0, "constant_ladder": True}
    assert options["compute"] == {"device": "cuda", "workers": 16, "persistent_pool": True, "precision": "bf16"}
    assert options["ranking"] == {"mode": "mdl"} and options["complexity"] == "none" and options["device"] == "cuda"
    assert "seed" not in options
    json.dumps(options)                                           # the protocol carries JSON


_REFINE_TODAY = {"n_restarts": 8, "method": "curve_fit_lm", "p0_noise": "normal", "p0_noise_kwargs": {"loc": 0.0, "scale": 5},
                 "scope": "fittable", "prune_constant_budget": 0, "constant_ladder": True}


def test_the_priors_held_out_catalogs_are_read_at_the_versions_the_config_names(no_engine_download, tmp_path):
    """The prior beside the checkpoint names its held-out catalogs without a version, which reads the newest one; the
    config's list pins them, and it has to name each of them once and with a version."""
    from srbf.worker.models import flash_ansr_worker as worker

    def options(pools, method="prior_sampling"):
        block = _block()
        generation = {"method": method, "kwargs": {"draws": 8}, "holdout_pools": pools}
        block["evaluation_config"] = {**block["evaluation_config"], "generation_config": generation}
        return run_config.build_model_adapter(block).options["generation"]

    assert options(["b@1", "a@2"]) == {"method": "prior_sampling", "kwargs": {"draws": 64}, "holdout_pools": ["b@1", "a@2"]}
    with pytest.raises(ValueError, match="holdout_pools is for method: prior_sampling"):
        options(["a@2", "b@1"], method="softmax_sampling")

    (tmp_path / "catalog_train.yaml").write_text("type: lample_charton\nholdout_pools: [a, b]\nallow_nan: false\n")
    assert worker._prior_with_versions(str(tmp_path), ["b@1", "a@2"]) == {
        "type": "lample_charton", "holdout_pools": ["b@1", "a@2"], "allow_nan": False}
    for pools in (["a@2"], ["a@2", "b"], ["a@2", "b@"], ["a@2", "b@1", "c@1"], ["a@2", "b@1", "b@3"]):
        with pytest.raises(ValueError, match="each catalog the training prior holds out once"):
            worker._prior_with_versions(str(tmp_path), pools)


def test_a_refine_mapping_reaches_the_worker_as_written(no_engine_download):
    """`refine:` names flash-ansr's RefineConfig fields in flash-ansr's own spelling: srbf forwards them unchanged over
    the fields its own keys set, so an option srbf has no key for (here one only a newer flash-ansr knows) reaches the
    worker, whose flash-ansr checks the names."""
    assert run_config.build_model_adapter(_block()).options["refine"] == _REFINE_TODAY
    mapping = {"value_spans": "freeze_then_free", "typed_spans": "freeze", "error_weights": [1.0, 0.5]}
    options = run_config.build_model_adapter(_block(refine=mapping)).options
    assert options["refine"] == {**_REFINE_TODAY, **mapping}
    json.dumps(options)
    unscoped = {k: v for k, v in _block().items() if k != "refine_scope"}
    assert run_config.build_model_adapter({**unscoped, "refine": {"scope": "all"}}).options["refine"]["scope"] == "all"


@pytest.mark.parametrize("extra, message", [
    ({"refine": {"scope": "all"}}, r"refine_scope and refine\.scope"),
    ({"refine": {"n_restarts": 2}}, r"n_restarts and refine\.n_restarts"),
    ({"refine": {"constant_ladder": False, "method": "lm"}},
     r"constant_ladder and refine\.constant_ladder; refiner_method and refine\.method"),
    ({"refine": "freeze_then_free"}, "must be a mapping"),
    ({"evaluation_overrides": {"refine": {"value_spans": "freeze_then_free"}}}, "belongs in the model_adapter block"),
])
def test_a_refiner_field_named_twice_or_out_of_place_is_refused_by_name(no_engine_download, extra, message):
    with pytest.raises(ValueError, match=message):
        run_config.build_model_adapter(_block(**extra))


@pytest.mark.parametrize("extra, message", [
    ({"python": None}, "requires 'python'"),
    ({"candidate_store_dir": "/x"}, "candidate_store_dir"),
    ({"complexity": "ground_truth"}, "ground truth"),
    ({"complexity": "auto"}, "complexity string"),
    ({"evaluation_config": {**_block()["evaluation_config"], "generation_config": {"method": "oracle"}},
      "generation_overrides": None}, "type: oracle"),
    ({"ranking": {"mode": "mdl", "penalty": 1}}, "unknown keys"),
    ({"node_penalty": 0.1}, "node_penalty"),
])
def test_what_needs_the_ground_truth_or_a_candidate_store_is_refused(no_engine_download, extra, message):
    with pytest.raises(ValueError, match=message):
        run_config.build_model_adapter(_block(**extra))


def test_the_type_needs_no_flash_ansr_in_srbfs_environment():
    script = (
        "import sys\n"
        "sys.modules['flash_ansr'] = None\n"
        "import srbf.config as c\n"
        "c.resolve_simplipy_engine = lambda cfg, adapter_name: object()\n"
        f"block = {_block()!r}\n"
        "print(type(c.build_model_adapter(block)).__name__)\n")
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300,
                          env={**os.environ, "SRBF_ROOT": "/bench",
                               "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")]))})
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "SubprocessAdapter"


def test_the_retired_in_process_types_say_how_to_run_the_checkpoint_now(no_engine_download):
    with pytest.raises(ValueError, match="type: flash_ansr_worker` and `python:"):
        run_config.build_model_adapter({**_block(), "type": "flash_ansr"})
    with pytest.raises(ValueError, match="flash_ansr_hybrid' was removed"):
        run_config.build_model_adapter({"type": "flash_ansr_hybrid"})
    with pytest.raises(ValueError, match="model_adapter.type is required"):
        run_config.build_model_adapter({k: v for k, v in _block().items() if k != "type"})


# -- the helpers ----------------------------------------------------------------------------------------------------
def test_prefix_to_infix_renames_leaves_and_spells_constants_and_signs():
    tokens = ["+", "*", "-1.5", "x1", "-", "pow", "x2", "-0.5", "*", "np.pi", "sin", "x1"]
    assert helpers.prefix_to_infix(tokens, {"x1": "v1", "x2": "v2"}) == \
        "(((-1.5) * v1) + ((v2)**((-0.5)) - (pi * sin(v1))))"
    assert helpers.prefix_to_infix(["*", "np.e", "x1"]) == "(e * x1)"
    with pytest.raises(ValueError, match="substitute placeholders first"):
        helpers.prefix_to_infix(["*", "<constant>", "x1"])
    with pytest.raises(ValueError, match="trailing tokens"):
        helpers.prefix_to_infix(["x1", "x2"])


def test_prefix_to_infix_round_trips_through_the_judge():
    from simplipy import SimpliPyEngine
    engine = SimpliPyEngine.load("acj-4-llm_0.16", install=True)
    for tokens in (["+", "*", "-1.5", "x1", "-", "pow", "x2", "-0.5", "*", "np.pi", "sin", "x1"],
                   ["rootn", "abs", "neg", "x1", "3"], ["/", "inv", "x2", "-", "x1", "-2.5e-17"],
                   ["exp", "*", "np.e", "atanh", "tanh", "x1"]):
        assert engine.read_infix(helpers.prefix_to_infix(tokens)) == tokens


def _judging_engines():
    """The engines srbf judges with: every ``simplipy_engine`` a config names. (The 0.14 line's 23 operators, the
    vocabulary v7 and v23 were trained in, are 23 of the 0.15 and 0.16 lines' 36.)"""
    names = set()
    for path in (ROOT / "configs").rglob("*.yaml"):
        names.update(re.findall(r"simplipy_engine:\s*['\"]?([A-Za-z0-9_.\-]+)", path.read_text()))
    return sorted(names)


@pytest.mark.parametrize("name", _judging_engines())
def test_every_operator_of_a_judging_engine_is_written_and_read_back(name):
    """Every operator of every engine srbf judges with is one the workers' renderer writes, with the engine's arity,
    in a spelling the engine reads back to the same tokens: an operator an engine gains fails here, not in a run."""
    from simplipy import SimpliPyEngine
    engine = SimpliPyEngine.load(name, install=True)
    arity = dict(engine.operator_arity)
    unknown = {op: n for op, n in arity.items() if helpers.OPERATORS.get(op) != n}
    assert not unknown, f"{name}: operators the renderer does not write with the engine's arity: {unknown}"
    names = {"x1": "a", "x2": "b"}
    chained = ["x1"]
    for op, n in sorted(arity.items()):
        tokens = [op] + ["x1", "x2"][:n]
        assert engine.read_infix(helpers.prefix_to_infix(tokens, names)) == [names.get(t, t) for t in tokens], op
        chained = [op] + chained + (["-1.5"] if n == 2 else [])     # every operator inside every other one
    assert engine.read_infix(helpers.prefix_to_infix(chained, names)) == [names.get(t, t) for t in chained]


def test_prefix_to_infix_names_a_token_it_does_not_know_and_brackets_fractions():
    with pytest.raises(ValueError, match="unknown token 'gamma'"):
        helpers.prefix_to_infix(["+", "gamma", "x1"], {"x1": "a"})      # never read as a variable
    assert helpers.prefix_to_infix(["+", "theta", "x1"]) == "(theta + x1)"   # without names the leaves are the caller's
    assert helpers.prefix_to_infix(["+", "x9", "1e-3"], {"x1": "a"}) == "(x9 + 1e-3)"   # a model variable stays
    assert helpers.prefix_to_infix(["/", "x1", "1/3"], {}) == "(x1 / (1/3))"
    assert helpers.prefix_to_infix(["*", "-2/3", "x1"], {}) == "((-2/3) * x1)"
    with pytest.raises(ValueError, match="unknown token 'gamma'"):     # the legacy rewrite names it too
        helpers.respell_legacy_prefix(["mult2", "gamma", "x1"], {"x1": "a"})
    assert helpers.respell_legacy_prefix(["mult2", "theta"]) == ["*", "2", "theta"]
    assert helpers.respell_legacy_prefix(["pow2", "<constant>"], {}) == ["pow", "<constant>", "2"]


def test_every_fraction_simplipy_reads_is_written_and_no_other():
    """SimpliPy (0.16) reads a signed integer over a decimal numeral as one number: ``1/2e35`` is 1/(2*10**35). The
    renderer writes each bracketed, as every fraction, so that the judge reads the same value, and names what SimpliPy
    does not read as a number (a zero or signed denominator, a decimal numerator)."""
    names = {"x1": "a"}
    for token, value in [("1/2e35", 5e-36), ("1/8e27", 1.25e-28), ("-1/1.01", -1 / 1.01), ("7/.5", 14.0),
                         ("7/5.", 1.4), ("1/2.5e-3", 400.0), ("+1/3", 1 / 3), ("-7/4", -1.75)]:
        text = helpers.prefix_to_infix(["*", token, "x1"], names)
        assert text == "((%s) * a)" % token
        assert eval(text, {"a": 1.0}) == pytest.approx(value, rel=1e-15)   # noqa: S307 - the infix of a number
    for token in ["1/0", "1/0.0", "1/0e5", "1/-3", "1/+3", "0.5/3", "1e2/3", "1/2e", "1/."]:
        with pytest.raises(ValueError, match="unknown token %s" % re.escape(repr(token))):
            helpers.prefix_to_infix(["*", token, "x1"], names)


def test_a_non_finite_number_is_written_as_the_literal_the_engine_reads_back():
    """flash-ansr and SimpliPy spell a non-finite number ``float("inf")``, ``float("-inf")``, ``float("nan")`` (a
    fitted constant that overflowed); the renderer writes the literal the engine reads back to that number, so the
    judge sees what the user gets and names the token it does not read."""
    from simplipy import SimpliPyEngine
    engine = SimpliPyEngine.load("acj-4-llm_0.16", install=True)
    names = {"x1": "a"}
    cases = [(["*", 'float("inf")', "x1"], "(inf * a)", ["*", 'float("inf")', "a"]),
             (["*", 'float("-inf")', "x1"], "((-inf) * a)", ["*", "neg", 'float("inf")', "a"]),
             (["+", 'float("nan")', "x1"], "(nan + a)", ["+", 'float("nan")', "a"])]
    for tokens, text, read in cases:
        assert helpers.prefix_to_infix(tokens, names) == text
        assert engine.read_infix(text) == read
    assert helpers.respell_legacy_prefix(["mult2", 'float("inf")'], names) == ["*", "2", 'float("inf")']
    with pytest.raises(ValueError, match="unknown token 'zoo'"):        # SymPy's spellings are no SimpliPy number
        helpers.prefix_to_infix(["*", "zoo", "x1"], names)


class _Candidate:
    def __init__(self, prefix):
        self.expression_prefix, self.constants = prefix, [2.0]
        self.score, self.log_prob, self.mdl, self.n_nodes, self.pareto_rank = 0.1, -1.0, 12000, 3, 0


def _padded_product(X, rank=0):
    """``FitResult.predict`` of ``2*x1 + x3`` on two columns: (n, 1), a column the problem lacks read as 0."""
    import numpy as np

    X = np.pad(np.asarray(X, dtype=float), ((0, 0), (0, 2)))
    return (2.0 * X[:, 0] + X[:, 2]).reshape(-1, 1)


def _t8_fit(monkeypatch, best, others, x_val=(), predict=_padded_product, **model_attrs):
    import types
    from types import SimpleNamespace

    from srbf.worker import RUNNER_PATH
    from srbf.worker.models import flash_ansr_worker as worker

    refine = types.ModuleType("flash_ansr.refine")
    refine.ConvergenceError = type("ConvergenceError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "flash_ansr", types.ModuleType("flash_ansr"))
    monkeypatch.setitem(sys.modules, "flash_ansr.refine", refine)
    monkeypatch.syspath_prepend(str(RUNNER_PATH.parent))       # where the runner puts srbf_worker_helpers
    result = SimpleNamespace(best=_Candidate(best), candidates=[_Candidate(best)] + [_Candidate(p) for p in others],
                             generation_time=0.1, refinement_time=0.2, predict=predict)
    model = SimpleNamespace(fit=lambda *args, **kwargs: result, n_variables=4, **model_attrs)
    state = {"model": model, "autocast": False, "complexity": None, "precision": "fp32", "refiner_workers": 3}
    return worker.fit([[1.0, 2.0], [3.0, 4.0]], [1.0, 2.0], x_val=list(x_val), variables=["a", "b"], meta={}, options={},
                      state=state)


def test_the_score_is_that_of_the_models_predict(monkeypatch):
    import numpy as np

    calls = []
    check_the_own_prediction_is_scored(
        lambda x, y, x_val, **rest: _t8_fit(monkeypatch, ["+", "*", "2.0", "x1", "x2"], [["x2"]], x_val=x_val,
                                            predict=lambda points, rank: calls[-1](points)),
        calls.append, np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([4.0, 10.0]), ["a", "b"])


def test_an_answer_with_a_variable_the_problem_lacks_is_scored_by_the_models_values_and_stays_as_written(monkeypatch, tmp_path):
    """The model read the missing column as 0, and so does its ``predict``: these values are scored. The text keeps the
    variable. It is priced as written, srbf has no value for it, and it is never the law."""
    import numpy as np

    from srbf.candidates import STATUS_JUDGED, CandidateRecorder, iter_candidates
    from srbf.core import EvaluationSample
    from srbf.pricing import price_bits

    x, y = np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([2.0, 6.0])
    x_val, y_val = np.array([[5.0, 6.0], [7.0, 8.0]]), np.array([10.0, 14.0])

    def predict(points, rank):                                   # the first formula as the model reads it, then 2*x1
        return _padded_product(points)

    found = row(lambda x, y, x_val, **rest: _t8_fit(monkeypatch, ["+", "*", "2.0", "x1", "x3"], [["*", "2.0", "x1"]],
                                                    x_val=x_val, predict=predict), x, y, x_val, y_val, ["a", "b"])
    assert found["prediction_success"] is True and found["predicted_expression"] == "((2.0 * x1) + x3)"
    assert found["support_fvu"] == found["validation_fvu"] == 0.0 and found["scored_values"] == "own"
    assert "x3" in found["formula_error"] and "formula_fvu_val" not in found
    assert found["points_replaced_fit"] == found["points_replaced_val"] == 2 and "x3" in found["predicted_expression_prefix"]
    recorder = CandidateRecorder(tmp_path / "run.candidates", engine=engine())
    recorder.record(EvaluationSample(x_support=x, y_support=y.reshape(-1, 1), x_validation=x_val, y_validation=y_val.reshape(-1, 1),
                                     metadata={"variables": ["a", "b"]}), {**found, "eval_row_index": 0})
    recorder.close()
    (stored,) = iter_candidates(tmp_path / "run.candidates")
    assert stored.predicted == 0 and list(stored.status) == [STATUS_JUDGED, STATUS_JUDGED]
    assert stored.bits.tolist() == [price_bits(engine(), prefix) for prefix in stored.prefixes]
    assert np.isfinite(stored.bits).all() and "x3" in stored.prefixes[0]
    assert stored.fvu_val.tolist() == [0.0, 0.0] and stored.own.tolist() == [True, True]
    assert np.isnan(stored.formula_fvu_val[0]) and stored.formula_fvu_val[1] == 0.0 and "x3" in stored.formula_reasons[0]


def test_every_candidate_is_scored_by_the_prediction_with_its_rank(monkeypatch):
    import numpy as np

    x, y = np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([1.0, 3.0])
    problem = (x, y, x + 1.0, y + 1.0, ["a", "b"])
    found = row(lambda x, y, x_val, **rest: _t8_fit(monkeypatch, ["x1"], [["gamma", "x1"], ["x2"]], x_val=x_val,
                                                    predict=lambda points, rank: np.asarray(points)[:, 0] + rank), *problem)
    by = judged(found, *problem)
    # the second of the model's three can't be written and is no candidate; the third keeps its rank
    assert found["candidate_expressions"] == ["a", "b"] and found["candidate_extras"] == {"form": ["x1", "x2"]}
    assert by.fvu_val.tolist() == [0.0, fvu(problem[3], problem[3] + 2.0)] and by.formula_fvu_val[1] == fvu(problem[3], problem[2][:, 1])


def test_the_stored_form_is_predicted_with_by_flash_ansrs_own_function(monkeypatch, tmp_path):
    """With the engine and the width of the checkpoint's config, and without its weights: the directory has none."""
    import sys as system
    import types

    from srbf.worker.models import flash_ansr_worker as worker

    calls = []

    def evaluate_prefix(engine, prefix, X, n_variables):
        calls.append((engine, prefix, X.shape, n_variables))
        return X[:, 0]

    inference, simplipy = types.ModuleType("flash_ansr.inference"), types.ModuleType("simplipy")
    inference.evaluate_prefix = evaluate_prefix
    simplipy.SimpliPyEngine = types.SimpleNamespace(load=lambda name, install: (name, install))
    monkeypatch.setitem(system.modules, "flash_ansr", types.ModuleType("flash_ansr"))
    monkeypatch.setitem(system.modules, "flash_ansr.inference", inference)
    monkeypatch.setitem(system.modules, "simplipy", simplipy)
    for named, loaded in (("acj-4-llm_0.16", "acj-4-llm_0.16"), ("./engine", f"{tmp_path}/./engine")):
        (tmp_path / "model.yaml").write_text(f"simplipy_engine: {named}\nencoder_max_n_variables: 17\n")
        of_form = worker.stored({"model_path": str(tmp_path)})
        assert of_form("+ 2.5 x1")([[1.0, 2.0], [3.0, 4.0]]).tolist() == [1.0, 3.0]
        assert calls[-1] == ((loaded, True), ["+", "2.5", "x1"], (2, 2), 16)


def test_the_worker_writes_every_operator_and_counts_what_it_cannot_write(monkeypatch):
    out = _t8_fit(monkeypatch, ["*", "2.0", "floor", "x1"], [["gamma", "x1"], ["besselj", "x1", "x2"], ["gamma", "x2"]])
    assert out["expression"] == "(2.0 * floor(a))"
    assert out["candidates"] == ["(2.0 * floor(a))", None, "besselj(a, b)", None]
    assert out["extra"]["n_candidates_unwritable"] == 2
    assert out["extra"]["refiner_workers"] == 3          # every row records the pool the fit had
    (reason, count), = out["extra"]["candidates_unwritable_reasons"].items()
    assert count == 2 and reason.startswith("unknown token 'gamma'")


def test_a_candidate_or_an_answer_with_a_non_finite_number_is_written_never_dropped(monkeypatch):
    """A candidate whose fitted constant overflowed is written with the literal and judged; an answer with one is
    returned for the judge (the method's failure there), never raised as srbf's (Unwritable, error_class infra)."""
    out = _t8_fit(monkeypatch, ["sin", "x1"], [["*", 'float("inf")', "x1"], ["+", 'float("nan")', "x2"]])
    assert out["candidates"] == ["sin(a)", "(inf * a)", "(nan + b)"]
    assert out["extra"]["n_candidates_unwritable"] == 0 and out["extra"]["candidates_unwritable_reasons"] == {}
    answer = _t8_fit(monkeypatch, ["*", 'float("-inf")', "x2"], [])
    assert answer["expression"] == "((-inf) * b)" and "error" not in answer


def test_the_refiner_pool_is_the_processs_cpus_never_the_librarys_default(monkeypatch):
    """flash-ansr 0.19 sizes its pool by every core of the machine, 0.20 by the process's: the worker gives it the
    process's CPUs (its affinity mask) unless the config names a number, so both run the same pool."""
    from srbf.worker.models import flash_ansr_worker as worker

    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2, 3, 4}, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    assert worker.refiner_workers(None) == worker.refiner_workers("all") == 5
    assert worker.refiner_workers(0) == 0 and worker.refiner_workers(7) == 7
    for bad in (-1, 2.5, True, "some"):
        with pytest.raises(ValueError, match="compute.workers"):
            worker.refiner_workers(bad)


@pytest.mark.parametrize("fused", [True, False, None, "absent"])
def test_every_row_and_the_info_record_whether_the_qk_norms_ran_fused(monkeypatch, fused):
    """``inference_fused_qk_norm`` is flash-ansr's ``fused_qk_norm`` as the model ran: in the row's extra and in the
    worker's info, None where the model has no such attribute (a flash-ansr without the switch)."""
    import types

    from srbf.worker.models import flash_ansr_worker as worker

    attrs = {} if fused == "absent" else {"fused_qk_norm": fused}
    expected = None if fused == "absent" else fused
    out = _t8_fit(monkeypatch, ["sin", "x1"], [], **attrs)
    assert out["extra"]["inference_fused_qk_norm"] is expected
    for name, version in (("flash_ansr", "0.19.1"), ("simplipy", "0.16.0"), ("torch", "2.5.1")):
        module = types.ModuleType(name)
        module.__version__, module.__file__ = version, __file__
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["torch"].get_num_threads = lambda: 1
    model = types.SimpleNamespace(n_variables=4, **attrs)
    state = {"model": model, "simplipy_engine": "acj-4-llm_0.16", "refiner_workers": 3, "device": "cpu",
             "model_path": "m", "model_sha256": "0" * 64, "precision": "bf16"}
    assert worker.info(state)["inference_fused_qk_norm"] is expected


def test_the_info_records_the_refine_and_generation_settings_as_applied(monkeypatch):
    """The run record keeps the refiner and generation settings as the worker's flash-ansr resolved them (defaults
    filled in), beside the configuration as written; None where the model holds none."""
    import dataclasses
    import types

    from srbf.worker import runner
    from srbf.worker.models import flash_ansr_worker as worker

    @dataclasses.dataclass
    class RefineConfig:
        n_restarts: int = 8
        value_spans: str = "freeze_then_free"
        error_weights: tuple = (1.0, 0.5)

    class SoftmaxSamplingConfig:
        method = "softmax_sampling"

        def as_dict(self):
            return {"draws": 256, "max_len": 160, "top_k": 0}

    for name, version in (("flash_ansr", "0.20.2"), ("simplipy", "0.16.2"), ("torch", "2.15.0")):
        module = types.ModuleType(name)
        module.__version__, module.__file__ = version, __file__
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["torch"].get_num_threads = lambda: 1
    state = {"simplipy_engine": "acj-4-llm_0.16", "refiner_workers": 3, "device": "cpu", "model_path": "m",
             "model_sha256": "0" * 64, "precision": "fp32",
             "model": types.SimpleNamespace(n_variables=4, refine=RefineConfig(), generation_config=SoftmaxSamplingConfig())}
    info = runner._jsonable(worker.info(state))                       # as the runner sends it
    assert info["refine"] == {"n_restarts": 8, "value_spans": "freeze_then_free", "error_weights": [1.0, 0.5]}
    assert info["generation"] == {"method": "softmax_sampling", "kwargs": {"draws": 256, "max_len": 160, "top_k": 0}}
    json.dumps(info)
    bare = worker.info({**state, "model": types.SimpleNamespace(n_variables=4)})
    assert bare["refine"] is None and bare["generation"] is None


def test_an_answer_the_worker_cannot_write_is_srbfs_error_never_a_dropped_row(monkeypatch):
    """The worker raises Unwritable (the runner records srbf's failure, error_class infra) with the fit's time and
    extra; it never returns the answer's row without it, nor names a class itself."""
    from srbf.worker import RUNNER_PATH

    monkeypatch.syspath_prepend(str(RUNNER_PATH.parent))       # where the runner puts srbf_worker_helpers
    from srbf_worker_helpers import Unwritable

    with pytest.raises(Unwritable, match="^the best candidate cannot be written as infix: unknown token 'gamma'") as got:
        _t8_fit(monkeypatch, ["gamma", "x1"], [["sin", "x1"]])
    assert got.value.fit_time >= 0.0 and got.value.extra == {"inputs_used": [0, 1], "refiner_workers": 3}


def test_a_variable_the_problem_does_not_have_is_written_with_a_name_of_its_own(monkeypatch):
    """The model writes any of its variables on any problem. The one beyond the columns never carries a column's name:
    with a second column called x4 the model's fourth variable is x6."""
    assert _t8_fit(monkeypatch, ["+", "x2", "x4"], [["sin", "x3"]])["candidates"] == ["(b + x4)", "sin(x3)"]
    from srbf.worker.models import flash_ansr_worker as worker

    fit = worker.fit
    monkeypatch.setattr(worker, "fit", lambda *args, **kwargs: fit(*args, **{**kwargs, "variables": ["x1", "x4"]}))
    out = _t8_fit(monkeypatch, ["+", "x2", "x4"], [["sin", "x3"]])
    assert out["candidates"] == ["(x4 + x6)", "sin(x5)"]


def test_the_worker_names_the_first_columns_the_encoder_reads():
    from types import SimpleNamespace

    from srbf.worker.models import flash_ansr_worker as worker

    assert worker.inputs_used(SimpleNamespace(n_variables=3), 5) == {"inputs_used": [0, 1, 2]}
    assert worker.inputs_used(SimpleNamespace(n_variables=10), 2) == {"inputs_used": [0, 1]}
    assert worker.inputs_used(SimpleNamespace(), 5) == {}                   # a model that does not say: nothing
