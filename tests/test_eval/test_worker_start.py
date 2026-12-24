"""Every shipped worker starts: srbf's runner loads it, sets it up and asks for its info, as before the first problem of
a run, with a stand-in for the method's library. What a worker's fit does is in the worker's own test file."""
import importlib
import importlib.metadata
import io
import json
import sys
import types
from pathlib import Path

import pytest

from srbf.worker import RUNNER_PATH, models, runner

WORKERS = sorted(path.stem for path in Path(models.__path__[0]).glob("*_worker.py"))


def _module(monkeypatch, name, **attributes):
    module = types.ModuleType(name)
    module.__version__, module.__file__ = "1.2.3", __file__
    vars(module).update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _torch(monkeypatch):
    _module(monkeypatch, "torch", get_num_threads=lambda: 1, set_num_threads=lambda n: None,
            cuda=types.SimpleNamespace(is_available=lambda: False))


class _FlashANSR:
    """The class of every Flash-ANSR version the workers load: what load and info read of it."""
    n_variables = 4
    refiner_workers = 2
    flash_ansr_transformer = types.SimpleNamespace(encoder_max_n_variables=5, beam_search=None)
    expression_space = types.SimpleNamespace(is_valid=None)

    @classmethod
    def load(cls, *args, **kwargs):
        return cls()

    def to(self, device):
        return self

    def eval(self):
        return self


def _flash_ansr(monkeypatch, tmp_path, **options):
    (tmp_path / "model.yaml").write_text("simplipy_engine: an-engine\n")
    _torch(monkeypatch)
    _module(monkeypatch, "simplipy")
    _module(monkeypatch, "flash_ansr", FlashANSR=_FlashANSR, SoftmaxSamplingConfig=dict)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "1.2.3")
    return {"model_path": str(tmp_path), **options}


def _bingo(worker, monkeypatch, tmp_path):
    monkeypatch.setattr(worker, "_require_bingo", lambda: object)
    return {"max_evals": 1000}


def _dso(worker, monkeypatch, tmp_path):
    modules = {"dso": types.SimpleNamespace(__file__="/nonexistent/dso/dso/__init__.py")}
    monkeypatch.setattr(worker, "_require_dso", lambda: modules)
    monkeypatch.setattr(worker, "apply_patches", lambda modules: ["a patch"])
    monkeypatch.setattr(worker, "_cache_numba", lambda cache_dir=None: None)
    _module(monkeypatch, "tensorflow")
    return {"arm": "dsr"}


def _flash_ansr_current(worker, monkeypatch, tmp_path):
    import dataclasses

    @dataclasses.dataclass
    class ComputeConfig:
        workers: int = 0

    options = _flash_ansr(monkeypatch, tmp_path, generation={"method": "softmax_sampling", "kwargs": {"draws": 1}},
                          ranking={"kind": "mdl"})
    _module(monkeypatch, "flash_ansr.estimator_config", ComputeConfig=ComputeConfig)
    _module(monkeypatch, "flash_ansr.flash_ansr", FlashANSR=_FlashANSR)
    _module(monkeypatch, "flash_ansr.utils")
    _module(monkeypatch, "flash_ansr.utils.generation", create_generation_config=lambda method, **kwargs: (method, kwargs))
    monkeypatch.setattr(worker, "_ranking", lambda ranking: ranking)
    return options


def _gpgomea(worker, monkeypatch, tmp_path):
    monkeypatch.setattr(worker, "_require_gpgomea", lambda: object)
    return {"max_evaluations": 1000}


def _operon(worker, monkeypatch, tmp_path):
    monkeypatch.setattr(worker, "_require_operon", lambda: object)
    monkeypatch.setattr(worker, "_require_forest", lambda: object)
    return {"max_evaluations": 1000}


def _pysr(worker, monkeypatch, tmp_path):
    monkeypatch.setattr(worker, "start_julia", lambda threads: threads)
    monkeypatch.setattr(worker, "create_model", lambda **kwargs: kwargs)
    _module(monkeypatch, "pysr")
    return {"timeout_in_seconds": 60, "niterations": 1}


def _qlattice(worker, monkeypatch, tmp_path):
    monkeypatch.setattr(worker, "_require_feyn", lambda: types.SimpleNamespace(__version__="1.2.3"))
    monkeypatch.setattr(worker, "core_limits", dict)
    return {"n_epochs": 1}


def _rilsrols(worker, monkeypatch, tmp_path):
    monkeypatch.setattr(worker, "_require_rilsrols", lambda: object)
    monkeypatch.setattr(worker, "check_full_precision", lambda: None)
    _module(monkeypatch, "sympy")
    return {"max_fit_calls": 1000}


def _tisr(worker, monkeypatch, tmp_path):
    answers = {"Threads.nthreads()": 1, "string(VERSION)": worker.JULIA_VERSION}
    module = types.SimpleNamespace(tisr_tree=lambda: worker.TREE, run=None)
    julia = types.SimpleNamespace(SrbfTiSR=module, seval=lambda code: answers.get(code, lambda source: source))
    monkeypatch.setattr(worker, "_require_julia", lambda threads=1: julia)
    monkeypatch.setattr(worker, "warmup_fit", lambda state: None)           # setup runs it also before srbf's warm-up problem
    return {"generations": 1}


#: What stands in for each worker's library, and the options it starts with. A worker without an entry fails the test.
STAND_INS = {
    "bingo_worker": _bingo,
    "dso_worker": _dso,
    "example_worker": lambda worker, monkeypatch, tmp_path: {},
    "flash_ansr_v23_worker": lambda worker, monkeypatch, tmp_path: _flash_ansr(monkeypatch, tmp_path, choices=1),
    "flash_ansr_v7_worker": lambda worker, monkeypatch, tmp_path: _flash_ansr(monkeypatch, tmp_path),
    "flash_ansr_worker": _flash_ansr_current,
    "gpgomea_worker": _gpgomea,
    "operon_worker": _operon,
    "pysr_worker": _pysr,
    "qlattice_worker": _qlattice,
    "rilsrols_worker": _rilsrols,
    "tisr_worker": _tisr,
}


@pytest.mark.parametrize("name", WORKERS)
def test_a_shipped_worker_starts(name, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(RUNNER_PATH.parent))                    # where the runner puts srbf_worker_helpers
    worker = importlib.import_module("srbf.worker.models." + name)
    options = STAND_INS[name](worker, monkeypatch, tmp_path)
    replies = io.StringIO()
    # warmup: srbf's warm-up problem follows, so that a worker's own throwaway fit isn't needed here
    code = runner.serve(worker, name, io.StringIO(json.dumps({"type": "init", "options": options, "warmup": True}) + "\n"),
                        replies)
    (ready,) = [json.loads(line) for line in replies.getvalue().splitlines()]
    assert ready["type"] == "ready", ready["error"]
    assert code == 0 and ready["worker"] == name and ready["info"]


def test_bingo_s_info_names_the_operators_it_runs(monkeypatch):
    from srbf.worker.models import bingo_worker

    monkeypatch.setattr(bingo_worker, "_require_bingo", lambda: object)
    state = bingo_worker.load({"config": {"operators": ["+", "sin"]}})
    assert bingo_worker.info(state)["operators"] == ["+", "sin"]
    assert bingo_worker.info(bingo_worker.load({}))["operators"] == bingo_worker.AUTHOR_CONFIG["operators"]
