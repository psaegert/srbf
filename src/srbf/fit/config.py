"""The settings of a fit: flash-ansr 0.20.1's ``RefineConfig`` (``flash_ansr/estimator_config.py``, tag ``v0.20.1``),
ported with its keys, defaults and checks, without the constant pruning of a generation pool (``prune_constant_budget``)
that no single fit uses."""
from __future__ import annotations

import copy
import numbers
from dataclasses import dataclass, field, fields
from typing import Any, Literal, Mapping

from srbf.fit.refiner import (DEFAULT_REFINE_SCOPE, DEFAULT_TYPED_SPAN_POLICY, P0_NOISES, REFINER_METHODS,
                              TYPED_SPAN_POLICIES, RefinerMethod, RefineScope, TypedSpanPolicy)
from srbf.fit.spelling import ConstantLadderConfig

__all__ = ["NUMPY_ERROR_POLICIES", "RefineConfig"]

NUMPY_ERROR_POLICIES = ("ignore", "warn", "raise", "call", "print", "log")


@dataclass(frozen=True)
class RefineConfig:
    """How a candidate's constants are fitted and re-spelled.

    ``method``, ``n_restarts``, ``p0_noise`` and ``p0_noise_kwargs`` drive the optimizer (8 restarts of
    Levenberg-Marquardt from N(0, 5^2) starting values by default); ``scope`` says which literals a fit may move;
    ``typed_spans`` what happens to a literal in a typed position; ``constant_ladder`` the re-spelling after the fit
    (True: the defaults, False or None: off, a mapping overrides); ``numpy_errors`` numpy's floating-point error policy
    during the fit."""

    method: RefinerMethod = "curve_fit_lm"
    n_restarts: int = 8
    p0_noise: Literal["uniform", "normal", "cauchy", "magspan"] | None = "normal"
    p0_noise_kwargs: Mapping[str, Any] | None = field(default_factory=lambda: {"loc": 0.0, "scale": 5.0})
    scope: RefineScope = DEFAULT_REFINE_SCOPE
    typed_spans: TypedSpanPolicy = DEFAULT_TYPED_SPAN_POLICY
    constant_ladder: Mapping[str, Any] | bool | None = True
    numpy_errors: Literal["ignore", "warn", "raise", "call", "print", "log"] | None = "ignore"

    def __post_init__(self) -> None:
        if self.method not in REFINER_METHODS:
            raise ValueError(f"RefineConfig.method must be one of {REFINER_METHODS}; got {self.method!r}")
        if not isinstance(self.n_restarts, numbers.Integral) or int(self.n_restarts) < 1:
            raise ValueError(f"RefineConfig.n_restarts must be a positive integer; got {self.n_restarts!r}")
        if self.p0_noise is not None and self.p0_noise not in P0_NOISES:
            raise ValueError(f"RefineConfig.p0_noise must be one of {P0_NOISES} or None; got {self.p0_noise!r}")
        if self.scope not in ("placeholders", "fittable", "all"):
            raise ValueError(f"RefineConfig.scope must be 'placeholders', 'fittable' or 'all'; got {self.scope!r}")
        if self.typed_spans not in TYPED_SPAN_POLICIES:
            raise ValueError(f"RefineConfig.typed_spans must be one of {TYPED_SPAN_POLICIES}; got {self.typed_spans!r}")
        if self.numpy_errors is not None and self.numpy_errors not in NUMPY_ERROR_POLICIES:
            raise ValueError(f"RefineConfig.numpy_errors must be one of {NUMPY_ERROR_POLICIES} or None; "
                             f"got {self.numpy_errors!r}")
        object.__setattr__(self, "n_restarts", int(self.n_restarts))
        # the widest scope frees the typed literals too: nothing is left to freeze or to thaw
        if self.scope == "all":
            object.__setattr__(self, "typed_spans", "refine")
        object.__setattr__(self, "p0_noise_kwargs",
                           None if self.p0_noise_kwargs is None else dict(copy.deepcopy(dict(self.p0_noise_kwargs))))
        ConstantLadderConfig.from_mapping(self.constant_ladder)   # a malformed ladder block fails here, not at a fit

    @property
    def ladder(self) -> ConstantLadderConfig | None:
        """The resolved constant ladder (None: off)."""
        return ConstantLadderConfig.from_mapping(self.constant_ladder)

    @classmethod
    def from_mapping(cls, payload: "RefineConfig | Mapping[str, Any] | None") -> "RefineConfig":
        """A config from a mapping of its keys (the defaults for the rest); an unknown key raises."""
        if payload is None:
            return cls()
        if isinstance(payload, RefineConfig):
            return payload
        payload = dict(payload)
        unknown = sorted(set(payload) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown RefineConfig keys: {unknown}; known: {[f.name for f in fields(cls)]}")
        return cls(**payload)

    def as_dict(self) -> dict[str, Any]:
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["p0_noise_kwargs"] = None if self.p0_noise_kwargs is None else dict(self.p0_noise_kwargs)
        out["constant_ladder"] = (dict(self.constant_ladder) if isinstance(self.constant_ladder, Mapping)
                                  else self.constant_ladder)
        return out
