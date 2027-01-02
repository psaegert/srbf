"""What a judge's numbers depend on besides its code: the computer's math library, Python, NumPy with the processor's
kernels it runs, SimpliPy and the engine's rules.

A price, an error or a simplified constant goes through the C math library and NumPy's vectorized functions. Both can
give a value other last digits on another computer: another version of glibc, or a processor for which glibc or NumPy
picks other functions. Every judged problem of a candidate store therefore records its environment
(:func:`srbf.candidates.judge_identity`), and ``srbf table`` compares it with its own
(:func:`srbf.result_checks.mixed_judges`). The facts of :data:`JUDGE_FACTS` belong to the judge itself: with another
SimpliPy or other rules a verdict can differ. The others can move last digits."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
from functools import lru_cache
from pathlib import Path
from typing import Mapping

#: What to say where a fact cannot be read.
UNKNOWN = "unknown"
#: The facts that are part of the judge, as its own source is.
JUDGE_FACTS = ("simplipy", "engine", "rules")
_PROBED = ("sin", "cos", "tan", "exp", "log", "sinh", "cosh", "tanh", "asin", "acos", "atan", "sqrt", "pow")
_NUMPY_NAMES = {"asin": "arcsin", "acos": "arccos", "atan": "arctan", "pow": "power"}


def _math_library() -> str:
    """The C library whose libm this process calls (``glibc 2.39``), or the system that ships it."""
    try:
        named = os.confstr("CS_GNU_LIBC_VERSION")
    except (AttributeError, ValueError, OSError):       # no such call (Windows), or no glibc (macOS, musl)
        named = None
    return named or f"{platform.system()} {platform.mac_ver()[0] or platform.release()}"


def _numpy_kernels() -> str:
    """The processor kernels NumPy dispatches to in this process: of the targets it was built for, those that this
    processor has and ``NPY_DISABLE_CPU_FEATURES`` leaves on."""
    import numpy as np

    core = getattr(np, "_core", None) or getattr(np, "core", None)
    module = getattr(core, "_multiarray_umath", None)
    features, targets = getattr(module, "__cpu_features__", None), getattr(module, "__cpu_dispatch__", None)
    if features is None or targets is None:
        return f"{platform.machine()} {UNKNOWN}"
    return " ".join([platform.machine()] + ([t for t in targets if features.get(t)] or ["baseline"]))


def _math_values() -> str:
    """The sha256 (16 digits) of what this process computes: the elementary functions of the C library and of NumPy at
    20,000 fixed points, and NumPy's sum and variance. It tells apart what the names do not: glibc picks some functions by
    the processor too. Equal digits do not prove that every other value is equal."""
    import numpy as np

    unit = [(i * 0.6180339887498949) % 1.0 for i in range(1, 20001)]       # exact in IEEE arithmetic: the points never differ
    h = hashlib.sha256()
    for name in _PROBED:
        points = unit if name in ("asin", "acos") else [50 * u for u in unit] if name in ("log", "sqrt", "pow") else [
            40 * u - 20 for u in unit]
        second = (2.7,) if name == "pow" else ()
        h.update(np.array([getattr(math, name)(x, *second) for x in points]).tobytes())
        values = getattr(np, _NUMPY_NAMES.get(name, name))(np.array(points), *second)
        h.update(values.tobytes() + np.array([values.sum(), values.var()]).tobytes())
    return h.hexdigest()[:16]


def _rules(engine_name: str) -> str:
    """The sha256 (16 digits) of an engine's config and of the rule files it names. The engine is one this process judges
    with, so it is on disk: a name that is not is never asked of the Hugging Face Hub."""
    import yaml
    from simplipy.asset_manager import get_default_cache_dir, get_path

    if not (Path(engine_name).is_file() or Path(get_default_cache_dir(), "engines", engine_name).is_dir()):
        return UNKNOWN
    try:
        config = Path(get_path(engine_name))
        text = config.read_bytes()
        named = yaml.safe_load(text)
        h = hashlib.sha256(text)
        for key in sorted(k for k, v in named.items() if str(k).startswith("rules") and isinstance(v, str)):
            h.update(key.encode() + b"\0" + (config.parent / named[key]).read_bytes())
    except Exception:  # noqa: BLE001 - a record of what judged: files that cannot be read are said to be unknown
        return UNKNOWN
    return h.hexdigest()[:16]


@lru_cache(maxsize=None)
def _environment(engine_name: str | None) -> tuple[tuple[str, str], ...]:
    import numpy
    import simplipy

    facts = {"math library": _math_library(), "python": platform.python_version(), "numpy": numpy.__version__,
             "numpy kernels": _numpy_kernels(), "math values": _math_values(),
             "simplipy": str(getattr(simplipy, "__version__", UNKNOWN)),
             "engine": str(engine_name or UNKNOWN), "rules": _rules(engine_name) if engine_name else UNKNOWN}
    return tuple(facts.items())


def judge_environment(engine_name: str | None) -> dict[str, str]:
    """The environment this process judges in with the engine ``engine_name``: each fact by its name."""
    return dict(_environment(engine_name))


def environment_id(environment: Mapping[str, str]) -> str:
    """A short name of an environment: equal for equal facts."""
    return hashlib.sha256(json.dumps(dict(environment), sort_keys=True).encode()).hexdigest()[:12]


__all__ = ["JUDGE_FACTS", "UNKNOWN", "environment_id", "judge_environment"]
