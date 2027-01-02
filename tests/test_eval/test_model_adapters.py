
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from e2e_nesymres_standins import E2ERegressor, nesymres_output
from srbf.core import EvaluationResult, EvaluationSample
from srbf import model_adapters
from srbf import variable_renaming


class _DummyModel:
    def to(self, device: str):  # noqa: D401 - simple stub
        return self

    def eval(self):  # noqa: D401 - simple stub
        return self


class _DummyEngine:
    def infix_to_prefix(self, expression):  # noqa: D401 - simple stub
        return [expression]

    def read_infix(self, expression, convert_expression=True):  # noqa: D401 - simple stub
        return [expression]


@pytest.mark.parametrize(
    "pred_key",
    ["best_bfgs_preds", "best_preds"],
)
def test_extract_first_prediction_handles_empty_sequences(pred_key: str):
    output = {pred_key: [None, None]}
    assert model_adapters._extract_first_prediction(
        output,
        preferred_key=pred_key,
        fallback_key=None,
    ) is None


def test_nesymres_adapter_handles_missing_predictions(monkeypatch):
    monkeypatch.setattr(model_adapters, "_HAVE_NESYMRES", True)

    def failing_fitfunc(X_support, y_fit):  # noqa: D401 - simple stub
        return nesymres_output([], [])

    adapter = model_adapters.NeSymReSAdapter(
        model=_DummyModel(),
        fitfunc=failing_fitfunc,
        simplipy_engine=_DummyEngine(),
    )

    sample = EvaluationSample(
        x_support=np.zeros((1, 1), dtype=float),
        y_support=np.zeros((1, 1), dtype=float),
        x_validation=np.zeros((0, 1), dtype=float),
        y_validation=np.zeros((0, 1), dtype=float),
    )

    adapter.prepare()
    result: EvaluationResult = adapter.evaluate_sample(sample)
    mapping = result.to_mapping()

    assert mapping["prediction_success"] is False
    assert "error" in mapping
    assert "no expression" in mapping["error"].lower()


def test_nesymres_is_handed_every_column_whatever_the_law_uses(monkeypatch):
    """Which columns a law uses is part of the answer. The law below uses x3 and x4; a model that takes three
    inputs is handed the first three columns, as for any other problem, and never the two the law names."""
    monkeypatch.setattr(model_adapters, "_HAVE_NESYMRES", True)

    captured: dict[str, np.ndarray] = {}

    def capture_fitfunc(X_support, y_fit):  # noqa: D401 - simple stub
        captured["support"] = X_support.copy()
        raise RuntimeError("boom")

    adapter = model_adapters.NeSymReSAdapter(
        model=_DummyModel(),
        fitfunc=capture_fitfunc,
        simplipy_engine=_DummyEngine(),
        remove_padding=True,             # accepted, ignored
    )
    adapter._max_variables = 3
    adapter._warned_feature_mismatch = True

    sample = EvaluationSample(
        x_support=np.arange(8, dtype=float).reshape(2, 4),
        y_support=np.zeros((2, 1), dtype=float),
        x_validation=np.zeros((0, 4), dtype=float),
        y_validation=np.zeros((0, 1), dtype=float),
        metadata={
            "variables": ["x1", "x2", "x3", "x4"],
            "skeleton": ["x3", "x4"],
        },
    )

    result = adapter.evaluate_sample(sample)

    np.testing.assert_array_equal(captured["support"], sample.x_support[:, :3])
    assert "variable_names" not in result.values or result.values["variable_names"] != ["x3", "x4"]
    # srbf cut the fourth column, and the failed fit keeps the record of it
    assert result.values["inputs_used"] == [0, 1, 2] and result.values["inputs_cut_by"] == "srbf"


class _FakePySRModel:
    def __init__(self, niterations: int, maxsize: int) -> None:
        self.niterations = niterations
        self.maxsize = maxsize
        self.n_fits = 0

    def fit(self, X, y, variable_names=None):  # noqa: D401 - simple stub
        self.n_fits += 1


def _patch_pysr_factory(monkeypatch):
    from srbf.worker.models import pysr_worker
    created: list[_FakePySRModel] = []

    def fake_create(*, timeout_in_seconds, niterations, maxsize=None,
                    model_selection="best", parsimony=None):
        model = _FakePySRModel(niterations, maxsize)
        created.append(model)
        return model

    monkeypatch.setattr(pysr_worker, "create_model", fake_create)
    monkeypatch.setattr(pysr_worker, "start_julia", lambda threads: threads)   # no Julia here
    return created


def test_pysr_worker_setup_runs_a_warmup_fit_by_default(monkeypatch):
    # Julia's compilation makes the first fit an order-of-magnitude timing outlier; setup() runs
    # before the clock and pays it on a THROWAWAY model so problem 0's fit_time starts warm.
    from srbf.worker.models import pysr_worker
    created = _patch_pysr_factory(monkeypatch)
    options = {"timeout_in_seconds": 10, "niterations": 5}
    state = pysr_worker.load(options)
    assert len(created) == 1 and created[0].n_fits == 0               # load builds the timed model only
    assert pysr_worker.setup(state, options, warmup=False) is None    # the state stays

    assert len(created) == 2                      # the timed model + the warmup model
    timed, warmup = created
    assert timed.niterations == 5 and timed.n_fits == 0   # timed model untouched
    assert warmup.niterations == 1 and warmup.n_fits == 1  # warmup fit happened
    assert state["model"] is timed
    # Benchmark policy: baselines run at their upstream defaults -- maxsize is NOT overridden.
    assert timed.maxsize is None
    assert warmup.maxsize is None


def test_pysr_worker_reports_a_throwaway_fit_that_failed(monkeypatch):
    """The worker names the error in its info and goes on."""
    from srbf.worker.models import pysr_worker
    _patch_pysr_factory(monkeypatch)
    options = {"timeout_in_seconds": 10, "niterations": 5}
    state = pysr_worker.load(options)
    assert "throwaway_fit_error" not in pysr_worker.info(state)       # none was made yet
    pysr_worker.setup(state, options, warmup=False)
    assert pysr_worker.info(state)["throwaway_fit_error"] is None     # made, and it went well

    def broken(self, X, y, variable_names=None):
        raise NameError("name 'nan' is not defined")

    monkeypatch.setattr(_FakePySRModel, "fit", broken)
    pysr_worker.setup(state, options, warmup=False)                   # the worker goes on
    assert pysr_worker.info(state)["throwaway_fit_error"] == "NameError: name 'nan' is not defined"


def test_pysr_worker_warmup_can_be_disabled_and_leaves_it_to_srbfs_warmup_problem(monkeypatch):
    from srbf.worker.models import pysr_worker
    created = _patch_pysr_factory(monkeypatch)
    off = {"timeout_in_seconds": 10, "niterations": 5, "warmup": False}
    pysr_worker.setup(pysr_worker.load(off), off, warmup=False)
    on = {"timeout_in_seconds": 10, "niterations": 5}
    pysr_worker.setup(pysr_worker.load(on), on, warmup=True)          # srbf's warm-up problem compiles the same code

    assert len(created) == 2 and all(model.n_fits == 0 for model in created)   # two timed models, no warmup fit


def test_pysr_workers_julia_threads_are_the_cpus_it_may_run_on(monkeypatch):
    """``threads: "all"`` (the default) is the affinity mask's CPUs, not the machine's: a job's allocation or a lane's
    taskset, so one config gives a whole machine its cores and a packed lane its own. Every row records the count."""
    import numpy as np
    from srbf.worker.models import pysr_worker
    started = []
    monkeypatch.setattr(pysr_worker, "create_model", lambda **kwargs: _FittedPySRModel())
    monkeypatch.setattr(pysr_worker, "start_julia", lambda threads: started.append(threads) or threads)
    monkeypatch.setattr(pysr_worker.os, "sched_getaffinity", lambda pid: {3, 4, 5}, raising=False)
    state = pysr_worker.load({"niterations": 1})
    assert started == [3] and state["julia_threads"] == 3
    X = np.arange(12.0).reshape(-1, 2)
    out = pysr_worker.fit(X.tolist(), list(X[:, 0]), x_val=[], variables=["v1", "v2"], meta={}, options={}, state=state)
    assert out["extra"]["julia_threads"] == 3
    assert pysr_worker.load({"threads": 2})["julia_threads"] == 2 and started[-1] == 2
    for bad in (0, -1, True, "auto", 2.0):
        with pytest.raises(ValueError, match="threads must be"):
            pysr_worker.resolve_threads(bad)


def _fake_pysr(monkeypatch, julia_threads):
    """``pysr`` as the worker imports it: ``PySRRegressor`` and ``pysr.julia_import.jl``, whose ``seval`` answers Julia's
    ``Threads.nthreads()`` with an int."""
    import sys
    import types
    package, julia_import = types.ModuleType("pysr"), types.ModuleType("pysr.julia_import")
    package.PySRRegressor = object
    package.julia_import = julia_import
    julia_import.jl = types.SimpleNamespace(seval=lambda code: julia_threads if code == "Threads.nthreads()" else None)
    monkeypatch.setitem(sys.modules, "pysr", package)
    monkeypatch.setitem(sys.modules, "pysr.julia_import", julia_import)
    monkeypatch.delitem(sys.modules, "juliacall", raising=False)
    for key in ("PYTHON_JULIACALL_THREADS", "JULIA_NUM_THREADS"):
        monkeypatch.delenv(key, raising=False)


def test_pysr_worker_sets_julias_threads_before_juliacall_and_checks_them(monkeypatch):
    import os
    import sys
    from srbf.worker.models import pysr_worker
    _fake_pysr(monkeypatch, 6)
    assert pysr_worker.start_julia(6) == 6
    assert os.environ["PYTHON_JULIACALL_THREADS"] == "6" and os.environ["JULIA_NUM_THREADS"] == "6"
    _fake_pysr(monkeypatch, 64)                       # Julia took the machine's count, not the worker's
    with pytest.raises(RuntimeError, match="Julia started with 64 threads, not 6"):
        pysr_worker.start_julia(6)
    _fake_pysr(monkeypatch, 6)
    monkeypatch.setenv("PYTHON_JULIACALL_THREADS", "6")        # a preset that agrees is kept
    assert pysr_worker.start_julia(6) == 6
    monkeypatch.setenv("JULIA_NUM_THREADS", "16")             # one that does not is refused, never overridden
    with pytest.raises(ValueError, match="JULIA_NUM_THREADS=16 in the worker's environment, but its threads option gives 6"):
        pysr_worker.start_julia(6)
    _fake_pysr(monkeypatch, 6)
    monkeypatch.setitem(sys.modules, "juliacall", object())   # too late to set the threads
    with pytest.raises(RuntimeError, match="juliacall was imported before"):
        pysr_worker.start_julia(6)


def test_pysr_gets_rootn_by_name_and_it_is_defined_once_when_julia_starts(monkeypatch):
    """PySR evaluates an operator given as a definition in every fit; the worker defines it once."""
    import sys
    from srbf.worker.models import pysr_worker
    assert not any("(" in name for name in pysr_worker.UNARY_OPERATORS + pysr_worker.BINARY_OPERATORS)
    assert "rootn" in pysr_worker.BINARY_OPERATORS
    _fake_pysr(monkeypatch, 2)
    evaluated = []
    answer = sys.modules["pysr.julia_import"].jl.seval
    monkeypatch.setattr(sys.modules["pysr.julia_import"].jl, "seval", lambda code: evaluated.append(code) or answer(code))
    pysr_worker.start_julia(2)
    assert evaluated.count(pysr_worker.ROOTN_JULIA) == 1


class _FittedPySRModel:
    """PySRRegressor after fit, as far as the worker reads it: ``equations_`` (a DataFrame with the columns
    ``complexity``, ``loss``, ``score``, ``equation``, ...), ``get_best()`` (one of its rows) and ``predict``."""

    def __init__(self) -> None:
        import pandas as pd
        self.equations_ = pd.DataFrame({
            "complexity": [1, 3, 5], "loss": [1.0, 0.1, 1e-12], "score": [0.0, 1.1, 5.0],
            "equation": ["v1", "(v1 * 2.0)", "((v1 * 2.0) - (v2 * 0.5)) + 1.0"],
            "sympy_format": [None, None, None], "lambda_format": [None, None, None]})

    def fit(self, X, y, variable_names=None):
        self.variable_names = variable_names

    def get_best(self):
        return self.equations_.iloc[2]

    def predict(self, X):
        import numpy as np
        X = np.asarray(X)
        return 2.0 * X[:, 0] - 0.5 * X[:, 1] + 1.0


def test_pysr_worker_returns_the_hall_of_fame_as_candidates():
    import numpy as np
    from srbf.worker.models import pysr_worker
    model = _FittedPySRModel()
    X = np.arange(12.0).reshape(-1, 2)
    out = pysr_worker.fit(X.tolist(), list(2.0 * X[:, 0] - 0.5 * X[:, 1] + 1.0), x_val=[[1.0, 2.0]], variables=["v1", "v2"],
                          meta={}, options={}, state={"model": model, "julia_threads": 4})
    assert out["extra"]["julia_threads"] == 4
    assert out["expression"] == "((v1 * 2.0) - (v2 * 0.5)) + 1.0" and model.variable_names == ["v1", "v2"]
    assert out["candidates"] == list(model.equations_["equation"]) and out["expression"] in out["candidates"]
    assert [e["equation"] for e in out["extra"]["equations"]] == out["candidates"]


def test_pysr_config_builds_a_worker_backed_adapter(monkeypatch):
    # type: pysr takes its own keys and runs the shipped worker in a subprocess.
    from srbf import config as run_config
    from srbf.subprocess_adapter import SubprocessAdapter
    monkeypatch.setattr(run_config, "resolve_simplipy_engine", lambda cfg, adapter_name: _DummyEngine())
    adapter = run_config.build_model_adapter({
        "type": "pysr", "timeout_in_seconds": 30, "niterations": 3, "padding": False,
        "simplipy_engine": "unused", "python": "/opt/pysr-venv/bin/python", "timeout": 120})
    assert isinstance(adapter, SubprocessAdapter)
    assert adapter.worker.name == "pysr_worker.py"
    assert adapter.python == "/opt/pysr-venv/bin/python"
    assert adapter.timeout == 120.0
    assert adapter.drop_unused_variables is False         # `padding` is accepted and ignored: every method sees every column
    assert adapter.options["timeout_in_seconds"] == 30 and adapter.options["niterations"] == 3
    assert adapter.options["maxsize"] is None and adapter.options["warmup"] is True


class TestEmissionConfig:
    """The emission format (a sampling option of flash-ansr 0.17 to 0.20's decoder) reaches the worker only when the
    block names it: a block without the key leaves the installed flash-ansr's own default in force ('fittable' in 0.17
    to 0.20), and a flash-ansr that has no such option is never handed one."""

    @staticmethod
    def _generation(monkeypatch, config_extra: dict, method: str = "softmax_sampling", kwargs=None) -> dict:
        import srbf.config as cfg_mod
        monkeypatch.setattr(cfg_mod, "resolve_simplipy_engine", lambda cfg, adapter_name: object())
        config = {"type": "flash_ansr_worker", "python": "/env/bin/python", "model_path": "/nowhere", "evaluation_config": {
            "n_restarts": 2, "refiner_p0_noise": "normal", "ranking": {"mode": "mdl"},
            "generation_config": {"method": method, "kwargs": dict(kwargs or {"draws": 4})}}}
        config.update(config_extra)
        return cfg_mod.build_model_adapter(config).options["generation"]

    def test_a_block_naming_emission_fittable_sends_exactly_the_kwargs_it_sent_before(self, monkeypatch) -> None:
        assert self._generation(monkeypatch, {"emission": "fittable"}) == {
            "method": "softmax_sampling", "kwargs": {"draws": 4, "emission": "fittable"}}

    def test_a_block_without_emission_sends_no_emission_key(self, monkeypatch) -> None:
        assert self._generation(monkeypatch, {}) == {"method": "softmax_sampling", "kwargs": {"draws": 4}}

    def test_a_block_with_emission_null_sends_no_emission_key(self, monkeypatch) -> None:
        # `emission: null` names no format: nothing is sent, never the string 'None' (which flash-ansr would refuse)
        assert self._generation(monkeypatch, {"emission": None}) == {"method": "softmax_sampling", "kwargs": {"draws": 4}}

    def test_emission_constants_is_still_selectable(self, monkeypatch) -> None:
        assert self._generation(monkeypatch, {"emission": "constants"})["kwargs"]["emission"] == "constants"

    def test_emission_skeleton_is_stored(self, monkeypatch) -> None:
        assert self._generation(monkeypatch, {"emission": "skeleton"})["kwargs"]["emission"] == "skeleton"

    def test_an_emission_in_the_sampling_kwargs_is_passed_as_written(self, monkeypatch) -> None:
        # the generation config's own key is the config's word, with or without the block's
        kwargs = {"draws": 4, "emission": "constants"}
        assert self._generation(monkeypatch, {}, kwargs=kwargs)["kwargs"] == kwargs
        assert self._generation(monkeypatch, {"emission": "fittable"}, kwargs=kwargs)["kwargs"] == kwargs

    def test_prior_sampling_is_never_handed_an_emission(self, monkeypatch) -> None:
        assert self._generation(monkeypatch, {"emission": "fittable"}, method="prior_sampling") == {
            "method": "prior_sampling", "kwargs": {"draws": 4}}


def _shipped_flash_ansr_worker_blocks():
    """Every flash_ansr_worker block of the shipped configs, each run of each experiment resolved (sweeps expanded)."""
    import yaml

    from srbf.config import select_experiment
    from srbf.sweep import resolve_sweeps

    blocks = []
    for path in sorted((Path(__file__).resolve().parents[2] / "configs").glob("**/*.yaml")):
        text = path.read_text(encoding="utf-8")
        if "flash_ansr_worker" not in text:
            continue
        config = yaml.load(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) or {}
        names = list(config.get("experiments") or [None])
        for name in names:
            for resolved, labels in resolve_sweeps(select_experiment(config, name) if name else config):
                block = resolved.get("run", resolved).get("model_adapter") or {}
                if block.get("type") == "flash_ansr_worker":
                    blocks.append((f"{path.name}:{name}:{labels}", block))
    return blocks


def test_every_shipped_sampling_block_names_its_emission_so_its_kwargs_are_unchanged():
    """Before, a softmax block without the key was handed emission='fittable'; now it is handed none. Every shipped
    block names its emission, so every shipped run sends the kwargs it sent before."""
    from srbf.config import flash_ansr_settings

    blocks = _shipped_flash_ansr_worker_blocks()
    assert blocks, "no shipped flash_ansr_worker block found"
    sampling = 0
    for where, block in blocks:
        generation = flash_ansr_settings(block)["generation"]
        if generation["method"] != "softmax_sampling":
            assert "emission" not in generation["kwargs"], where
            continue
        sampling += 1
        assert "emission" in block, f"{where}: a softmax block without emission now sends none"
        assert generation["kwargs"]["emission"] == str(block["emission"]), where
    assert sampling > 0


def test_no_shipped_block_names_a_refine_mapping_so_its_refine_is_unchanged():
    """A block's `refine:` mapping is merged over the refiner fields srbf's keys set. No shipped block names one, so every
    shipped run's refine settings come from srbf's keys alone, as they did before the mapping existed."""
    from srbf.config import _FLASH_ANSR_REFINE_KEYS, flash_ansr_settings

    blocks = _shipped_flash_ansr_worker_blocks()
    assert blocks, "no shipped flash_ansr_worker block found"
    for where, block in blocks:
        assert "refine" not in block, f"{where}: names a refine mapping"
        assert set(flash_ansr_settings(block)["refine"]) <= set(_FLASH_ANSR_REFINE_KEYS.values()), where


class TestRefineScopeConfig:
    """`refine_scope` is a MODEL knob (which literals the refiner may move) and reaches the worker in its `refine`
    options; the default is the predict-vs-refine doctrine ('fittable')."""

    @staticmethod
    def _refine(monkeypatch, config_extra: dict, eval_extra: dict | None = None) -> dict:
        import srbf.config as cfg_mod
        monkeypatch.setattr(cfg_mod, "resolve_simplipy_engine", lambda cfg, adapter_name: object())
        eval_cfg = {"n_restarts": 2, "refiner_p0_noise": "normal", "ranking": {"mode": "mdl"},
                    "generation_config": {"method": "softmax", "kwargs": {}}}
        eval_cfg.update(eval_extra or {})
        config = {"type": "flash_ansr_worker", "python": "/env/bin/python", "model_path": "/nowhere",
                  "evaluation_config": eval_cfg}
        config.update(config_extra)
        return cfg_mod.build_model_adapter(config).options["refine"]

    def test_default_scope_is_fittable(self, monkeypatch) -> None:
        assert self._refine(monkeypatch, {})["scope"] == "fittable"

    def test_adapter_config_overrides_evaluation_config(self, monkeypatch) -> None:
        assert self._refine(monkeypatch, {"refine_scope": "placeholders"}, {"refine_scope": "all"})["scope"] == "placeholders"

    def test_evaluation_config_sets_the_scope(self, monkeypatch) -> None:
        assert self._refine(monkeypatch, {}, {"refine_scope": "all"})["scope"] == "all"


class _SplitEngine:
    """An engine stub whose reader is just whitespace tokenisation (prefix in, prefix out)."""

    # the real engine always carries its vocabulary; the adapters spell sqrt and Abs by it
    operator_arity = {"+": 2, "-": 2, "*": 2, "/": 2, "pow": 2, "rootn": 2, "abs": 1, "sin": 1, "cos": 1, "exp": 1, "log": 1}

    def infix_to_prefix(self, expression):  # noqa: D401 - simple stub
        return str(expression).split()

    def read_infix(self, expression, convert_expression=True):  # noqa: D401 - simple stub
        return str(expression).split()


class TestBaselineVariableDialect:
    """E2E and NeSymReS name the columns they are handed in their own dialect; the ground-truth
    skeleton names the same columns x1, x2, ... positionally. Unmapped, a prediction that IS the law
    shares no variable with it and every symbolic comparison reads zero."""

    def test_columns_are_named_by_position_unless_already_x_names(self) -> None:
        assert variable_renaming.skeleton_variable_names(["v1", "v2", "v3"]) == ["x1", "x2", "x3"]
        assert variable_renaming.skeleton_variable_names(["x3", "x4"]) == ["x3", "x4"]   # unused columns already dropped
        assert variable_renaming.skeleton_variable_names([]) == []
        assert variable_renaming.skeleton_variable_names(None) == []

    def test_e2e_tokens_are_zero_indexed_nesymres_tokens_are_one_indexed(self) -> None:
        names = ["x1", "x2"]
        assert variable_renaming.rename_variable_tokens(
            ["+", "x_0", "*", "<constant>", "x_1"], names, first_index=variable_renaming.E2E_FIRST_INDEX
        ) == ["+", "x1", "*", "<constant>", "x2"]
        assert variable_renaming.rename_variable_tokens(
            ["+", "x_1", "*", "<constant>", "x_2"], names, first_index=variable_renaming.NESYMRES_FIRST_INDEX
        ) == ["+", "x1", "*", "<constant>", "x2"]

    def test_a_variable_the_problem_does_not_have_gets_a_name_no_column_has(self) -> None:
        rename, infix = variable_renaming.rename_variable_tokens, variable_renaming.rename_variables_in_infix
        assert rename(["x_9"], ["x1"], first_index=1) == ["x9"]
        assert rename(["x_4"], ["x1", "x2"], first_index=0) == ["x5"]
        assert rename(None, ["x1"], first_index=1) is None
        # the second column is called x5: the model's second variable is x5, its third to fifth are x6 to x8
        names = ["x1", "x5"]
        assert rename(["x_1", "x_2", "x_3", "x_5"], names, first_index=1) == ["x1", "x5", "x6", "x8"]
        assert infix("x_0 + x_1*x_4", names, first_index=0) == "x1 + x5*x8"
        assert variable_renaming.rename_prediction(["*", "x_1", "x_4"], names, first_index=0) == ["*", "x5", "x8"]
        # a count that starts at 1 has no variable 0
        assert rename(["x_0"], names, first_index=1) == ["x_0"] and infix("x_0", names, first_index=1) == "x_0"

    @pytest.mark.parametrize("columns", [["v1", "v2"], ["x1", "x5"], ["x3"], ["a", "x7", "b"], []])
    def test_the_workers_name_their_variables_by_the_same_rule(self, columns) -> None:
        from srbf.worker.srbf_worker_helpers import variable_names

        written = variable_names(columns, 6)
        assert list(written) == [f"x{i}" for i in range(1, 7)] and len(set(written.values())) == 6
        assert list(written.values())[:len(columns)] == columns
        if not any(c.startswith("x") for c in columns) or all(c.startswith("x") for c in columns):
            names = variable_renaming.skeleton_variable_names(columns)
            read = variable_renaming.rename_named_variables(list(written.values()), columns)
            assert read == [variable_renaming.variable_name(names, i) for i in range(6)]
        assert variable_names(columns) == {f"x{i + 1}": c for i, c in enumerate(columns)}   # no more than the columns

    def test_only_a_variable_numbered_beyond_the_columns_is_missing(self) -> None:
        missing = variable_renaming.missing_variables
        assert missing(["+", "x12", "*", "x2", "+", "x3", "x12"], ["x1", "x2"]) == ["x3", "x12"]
        assert missing(["+", "x1", "x5"], ["x1", "x5"]) == []                   # x5 is the second column
        assert missing(["+", "x5", "x8"], ["x1", "x5"]) == ["x8"]
        # no variable numbered after the columns: a name nobody gave
        assert missing(["foo", "y", "x0", "x_7", "v3", "x2", "2.0", "<constant>"], ["x1", "x5"]) == []

    def test_the_infix_map_leaves_identifiers_that_merely_end_in_a_variable_alone(self) -> None:
        assert variable_renaming.rename_variables_in_infix("mulx_0 + x_0", ["x1"], first_index=0) == "mulx_0 + x1"

    def test_nesymres_adapter_maps_its_prediction_onto_the_ground_truth_names(self, monkeypatch) -> None:
        monkeypatch.setattr(model_adapters, "_HAVE_NESYMRES", True)

        def fitfunc(X_support, y_fit):  # noqa: D401 - simple stub
            return nesymres_output(["x_1 + x_2"], [0.0])

        adapter = model_adapters.NeSymReSAdapter(
            model=_DummyModel(), fitfunc=fitfunc, simplipy_engine=_SplitEngine(), remove_padding=False)
        sample = EvaluationSample(
            x_support=np.ones((2, 2), dtype=float),
            y_support=np.zeros((2, 1), dtype=float),
            x_validation=np.zeros((0, 2), dtype=float),
            y_validation=np.zeros((0, 1), dtype=float),
            metadata={"variables": ["v1", "v2"], "skeleton": ["+", "x1", "x2"]},
        )

        mapping = adapter.evaluate_sample(sample).to_mapping()

        # the engine stub tokenises without reordering, so this is NeSymReS's own infix, mapped
        assert mapping["predicted_skeleton_prefix"] == ["x1", "+", "x2"]
        assert mapping["predicted_expression"] == "x1 + x2"

    def test_an_answer_complex_at_some_points_is_answered_and_nan_exactly_there(self, monkeypatch) -> None:
        """A NeSymReS answer complex at some points is the method's answer, NaN where it has no real value and its real part
        where the imaginary part is exactly 0, and the row is answered (a rerun of the deterministic method would give the
        same answer, so it is no infrastructure failure)."""
        import sympy

        real = model_adapters._real
        np.testing.assert_array_equal(real([1.0, 2 + 1j, 3 + 0j]), [1.0, np.nan, 3.0])
        np.testing.assert_array_equal(real(np.array([1 + 0j, 2 - 1j])), [1.0, np.nan])   # a complex numpy array too
        np.testing.assert_array_equal(real(np.array([sympy.Float(2.5), sympy.I], dtype=object)), [2.5, np.nan])
        assert real([1, 2]).dtype == np.float64
        with pytest.raises((TypeError, ValueError)):
            real([1.0, object()])                                                  # what is no number still raises
        formula = "I*(x_1 - 1) + x_1"
        np.testing.assert_array_equal(model_adapters._nesymres_values([formula], 0, np.array([[1.0], [2.0]])), [1.0, np.nan])

        monkeypatch.setattr(model_adapters, "_HAVE_NESYMRES", True)
        sample = EvaluationSample(
            x_support=np.array([[1.0, 0.0], [2.0, 0.0]]), y_support=np.array([[1.0], [2.0]]),
            x_validation=np.zeros((0, 2), dtype=float), y_validation=np.zeros((0, 1), dtype=float),
            metadata={"variables": ["v1", "v2"], "skeleton": ["+", "x1", "x2"]})
        adapter = model_adapters.NeSymReSAdapter(
            model=_DummyModel(), simplipy_engine=_SplitEngine(), remove_padding=False,
            fitfunc=lambda X, y: nesymres_output([formula], [0.0]))
        row = adapter.evaluate_sample(sample).to_mapping()
        assert row["prediction_success"] and "error" not in row and not row.get("error_class")
        np.testing.assert_array_equal(np.asarray(row["y_pred"]).ravel(), [1.0, np.nan])
        from srbf.benchmark import record_error_class
        record_error_class(row)
        assert row["error_class"] is None

    def test_an_answer_that_cannot_be_evaluated_has_no_values(self, monkeypatch) -> None:
        """It is a miss of the method and never infrastructure: a rerun of the deterministic method would give the same
        answer and fail the same way."""
        monkeypatch.setattr(model_adapters, "_HAVE_NESYMRES", True)
        sample = EvaluationSample(
            x_support=np.array([[1.0, 0.0], [2.0, 0.0]]), y_support=np.array([[1.0], [2.0]]),
            x_validation=np.zeros((0, 2), dtype=float), y_validation=np.zeros((0, 1), dtype=float),
            metadata={"variables": ["v1", "v2"], "skeleton": ["+", "x1", "x2"]})
        adapter = model_adapters.NeSymReSAdapter(
            model=_DummyModel(), simplipy_engine=_SplitEngine(), remove_padding=False,
            fitfunc=lambda X, y: nesymres_output(["x_1 + k_1"], [0.0]))
        row = adapter.evaluate_sample(sample).to_mapping()
        assert row["prediction_success"] and not row.get("error_class") and np.isnan(row["y_pred"]).all()
        assert row["prediction_error"].startswith("NameError") and row["support_fvu"] == np.inf

    def test_e2e_adapter_maps_its_prediction_onto_the_ground_truth_names(self) -> None:
        adapter = model_adapters.E2EAdapter(model_path="unused", simplipy_engine=_SplitEngine())
        adapter._estimator = E2ERegressor([("NoRef", "add x_0 x_1")])
        sample = EvaluationSample(
            x_support=np.ones((2, 2), dtype=float),
            y_support=np.zeros((2, 1), dtype=float),
            x_validation=np.zeros((0, 2), dtype=float),
            y_validation=np.zeros((0, 1), dtype=float),
            metadata={"variables": ["v1", "v2"], "skeleton": ["+", "x1", "x2"]},
        )

        mapping = adapter.evaluate_sample(sample).to_mapping()

        # the engine stub tokenises without reordering, so this is E2E's own infix, mapped
        assert mapping["predicted_skeleton_prefix"] == ["(", "x1", "+", "x2", ")"]

    def test_e2e_adapter_stores_the_expression_e2e_wrote(self) -> None:
        """E2E writes its operators as words; srbf translates the notation and nothing else, so the stored answer is the
        one E2E wrote and the judge prices it as written: (x_0 add x_0) mul 1.0 is not collected to 2.0*x1."""
        from simplipy import SimpliPyEngine

        engine = SimpliPyEngine.load("acj-4-llm_0.16", install=True)
        adapter = model_adapters.E2EAdapter(model_path="unused", simplipy_engine=engine)
        adapter._estimator = E2ERegressor([("NoRef", "mul add x_0 x_0 1.0")])
        sample = EvaluationSample(
            x_support=np.ones((2, 1), dtype=float),
            y_support=np.full((2, 1), 2.0),
            x_validation=np.zeros((0, 1), dtype=float),
            y_validation=np.zeros((0, 1), dtype=float),
            metadata={"variables": ["v1"], "skeleton": ["*", "<constant>", "x1"]},
        )

        mapping = adapter.evaluate_sample(sample).to_mapping()

        assert mapping["predicted_expression"] == "( ( x1 + x1 ) * 1.0 )"
        assert mapping["predicted_expression_prefix"] == ["*", "+", "x1", "x1", "1.0"]
        assert mapping["inputs_used"] == [0]

    def test_e2e_adapter_records_the_columns_e2e_selected(self) -> None:
        """Above ten columns E2E reads the ten most correlated with the target, and the row names them."""
        x = np.random.default_rng(0).normal(size=(512, 12))
        names = [f"v{i + 1}" for i in range(12)]
        sample = EvaluationSample(
            x_support=x, y_support=x @ np.array([[5.0], [0.0], [3.0], [3.0], [3.0], [0.0]] + [[3.0]] * 6),
            x_validation=np.zeros((0, 12), dtype=float), y_validation=np.zeros((0, 1)),
            metadata={"variables": names, "skeleton": ["x1"]},
        )
        adapter = model_adapters.E2EAdapter(model_path="unused", simplipy_engine=_SplitEngine())
        adapter._estimator = E2ERegressor([("NoRef", "x_0")])

        mapping = adapter.evaluate_sample(sample).to_mapping()

        assert adapter._estimator.top_k_features[0][0] == 0                       # x1 first, by its weight
        assert mapping["inputs_used"] == [0, 2, 3, 4, 6, 7, 8, 9, 10, 11]


class TestWorkerVariableDialect:
    """An out-of-process worker is told the problem's variable names and answers in them: PySR says
    v1 on a catalog whose columns are called that, while the ground truth says x1."""

    def test_the_handed_names_map_onto_the_skeletons(self) -> None:
        assert variable_renaming.rename_named_variables(["+", "v1", "*", "<constant>", "v2"], ["v1", "v2"]) == [
            "+", "x1", "*", "<constant>", "x2"]
        assert variable_renaming.rename_named_variables_in_infix("v1 + 2*v2", ["v1", "v2"]) == "x1 + 2*x2"

    def test_a_worker_that_ignores_the_names_is_left_alone(self) -> None:
        # a method may answer in x1, x2 whatever it is handed; those tokens are not the handed names
        assert variable_renaming.rename_named_variables(["+", "x1", "x2"], ["v1", "v2"]) == ["+", "x1", "x2"]
        assert variable_renaming.rename_named_variables(["+", "x3", "x4"], ["x3", "x4"]) == ["+", "x3", "x4"]

    def test_a_longer_name_is_not_eaten_by_a_shorter_one(self) -> None:
        assert variable_renaming.rename_named_variables_in_infix("v1 + v11", ["v1", "v11"]) == "x1 + x2"

    def test_the_map_is_always_a_bijection(self) -> None:
        # a mixed list (one x-name among catalog names) must not send two columns to the same name
        names = variable_renaming.skeleton_variable_names(["v1", "x1"])
        assert names == ["x1", "x2"] and len(set(names)) == 2


def test_an_adapter_from_another_package_is_named_by_its_builder(tmp_path, monkeypatch):
    """`type: package.module:function` builds an adapter that lives outside srbf: no registry entry, no srbf edit."""
    import sys

    from srbf.config import build_model_adapter
    (tmp_path / "my_method_plugin.py").write_text(
        "class Adapter:\n    def __init__(self, config):\n        self.config = config\n\n\n"
        "def build(config):\n    return Adapter(dict(config))\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("my_method_plugin", None)
    adapter = build_model_adapter({"type": "my_method_plugin:build", "config_provenance": "author_blessed", "beam": 4})
    assert adapter.config["beam"] == 4
    import pytest
    with pytest.raises(ValueError, match="cannot import"):
        build_model_adapter({"type": "my_method_plugin:missing"})
    with pytest.raises(ValueError, match="package.module:function"):
        build_model_adapter({"type": "no_such_type"})


def test_the_root_token_is_replaced_in_worker_options_and_in_the_data_source(tmp_path, monkeypatch):
    """`{{ROOT}}` means the same directory wherever a config names a file: worker options and holdouts too."""
    from srbf import config as run_config
    monkeypatch.setenv("SRBF_ROOT", str(tmp_path))
    monkeypatch.setattr(run_config, "resolve_simplipy_engine", lambda cfg, adapter_name: _DummyEngine())
    adapter = run_config.build_model_adapter({
        "type": "subprocess", "worker": "example", "simplipy_engine": "unused",
        "options": {"checkpoint": "{{ROOT}}/models/mine/best.pt", "nested": {"paths": ["{{ROOT}}/a"]}, "beam": 4},
        "env": {"MY_CACHE": "{{ROOT}}/cache"}})
    assert adapter.options == {"checkpoint": f"{tmp_path}/models/mine/best.pt", "nested": {"paths": [f"{tmp_path}/a"]}, "beam": 4}
    assert adapter.env["MY_CACHE"] == f"{tmp_path}/cache"

    seen = {}
    monkeypatch.setattr(run_config.CatalogSource, "from_catalog", classmethod(lambda cls, **kwargs: seen.update(kwargs)))
    run_config.build_catalog_source({"catalog": "{{ROOT}}/catalogs/mine.yaml",
                                     "holdouts": [{"exclude": "{{ROOT}}/models/mine/catalog_train.yaml"}]},
                                    target_size=None, skip=0)
    assert seen["catalog"] == f"{tmp_path}/catalogs/mine.yaml"
    assert seen["holdouts"] == [{"exclude": f"{tmp_path}/models/mine/catalog_train.yaml"}]
    monkeypatch.setenv("HOME", str(tmp_path))
    run_config.build_catalog_source({"catalog": "~/catalogs/mine.yaml"}, target_size=None, skip=0)
    assert seen["catalog"] == f"{tmp_path}/catalogs/mine.yaml"          # and a home-relative path is expanded


class _SlowPredictPySRModel(_FakePySRModel):
    """A fitted PySR model whose predictions take ``delay`` seconds each."""
    delay = 0.2

    def predict(self, X, index=None):
        import time
        time.sleep(self.delay)
        return np.zeros(len(X))

    def get_best(self):
        return {"equation": "x1"}


def test_pysr_worker_times_the_search_and_not_the_predictions(monkeypatch):
    """``fit_time`` is PySR's fit. The worker answers without a prediction and hands the call over for srbf to make."""
    import time

    from srbf.worker.models import pysr_worker
    monkeypatch.setattr(pysr_worker, "create_model", lambda **kwargs: _SlowPredictPySRModel(1, 10))
    monkeypatch.setattr(pysr_worker, "start_julia", lambda threads: threads)
    options = {"niterations": 1}
    state = pysr_worker.load(options)
    X = np.random.default_rng(0).uniform(size=(16, 2))
    started = time.perf_counter()
    out = pysr_worker.fit(X, X[:, 0], x_val=X.tolist(), variables=["x1", "x2"], meta={}, options=options, state=state)
    elapsed = time.perf_counter() - started
    assert out["expression"] == "x1" and out["fit_time"] <= elapsed < _SlowPredictPySRModel.delay
    assert len(out["predict"](None, X.tolist())) == 16 and time.perf_counter() - started >= _SlowPredictPySRModel.delay


@pytest.mark.parametrize("device, variables, asked", [
    ("cuda", {}, ["expandable_segments:True"]), ("cuda:1", {}, ["expandable_segments:True"]), ("cpu", {}, []),
    ("cuda", {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128"}, []), ("cuda", {"PYTORCH_ALLOC_CONF": "backend:native"}, [])])
def test_e2e_lets_torch_grow_its_blocks_of_gpu_memory(monkeypatch, device, variables, asked) -> None:
    """On a GPU, unless the user has said how torch is to allocate: with torch's default, 512 candidates per bag reserve
    more than a card of 24 GiB has."""
    for name in model_adapters.ALLOCATOR_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    calls: list[str] = []
    torch_mod = SimpleNamespace(cuda=SimpleNamespace(memory=SimpleNamespace(_set_allocator_settings=calls.append)))
    model_adapters._grow_memory_segments(torch_mod, device)
    assert calls == asked


def test_torch_has_the_call_for_growing_blocks() -> None:
    torch = pytest.importorskip("torch")
    assert callable(torch.cuda.memory._set_allocator_settings)
