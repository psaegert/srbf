"""Inline ``!sweep`` config cross-products (the named-zip-axes design).

A ``!sweep`` YAML tag marks a value that varies across runs. Two forms:

- ``!sweep [v1, v2, ...]`` -- an ANONYMOUS axis: it forms its own dimension of the cross-product
  (grid) with every other anonymous sweep.
- ``!sweep {name: <axis>, values: [v1, v2, ...]}`` -- a NAMED axis: every ``!sweep`` sharing the same
  ``name`` advances together (element-wise ZIP), so they must be equal length. Different names form
  separate cross-product dimensions.

So the default is a grid product; sharing an axis name collapses those sweeps into one zipped
dimension. The scaling "draw ladder" is one named axis ``ladder`` carried by ``draws``,
``datasets_per_expression`` (a.k.a. ``problems_per_expression``), and the per-rung ``output`` path --
all zipped -- giving N runs with matched (draws, output) tuples and no spurious product.

``resolve_sweeps(config)`` expands a config into ``[(resolved_config, axis_labels), ...]``. The draw
axis (``problems_per_expression``) is orthogonal: a sweep over hyperparameters never multiplies the
number of draws per expression (that is the source's own usage policy, applied per resolved run).

A rung's label (what ``--sweep-filter AXIS=VALUE`` matches) is named by what the rung is, never by the order
the config lists its keys in: the axis's budget sweep (``draws``, ``niterations``, ... :data:`srbf.rungs.
BUDGET_KEYS`) when it has one, else its one swept parameter (``noise``, ``n_support``), else its result file.
A filter that matches no rung is an error (:class:`SweepFilterError`), never zero runs.
"""
from __future__ import annotations

import copy
from itertools import product
from typing import Any, Mapping

import yaml

from srbf.rungs import BUDGET_KEYS, RUNG_FILE_KEYS


class Sweep:
    """A swept value: ``values`` enumerated across runs; ``name`` (optional) zips co-named sweeps."""

    __slots__ = ("values", "name")

    def __init__(self, values: list[Any], name: str | None = None) -> None:
        if not isinstance(values, list) or len(values) == 0:
            raise ValueError("!sweep requires a non-empty list of values")
        self.values = values
        self.name = name

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"Sweep(name={self.name!r}, values={self.values!r})"


def _construct_sweep(loader: yaml.Loader, node: yaml.Node) -> Sweep:
    if isinstance(node, yaml.SequenceNode):
        return Sweep(loader.construct_sequence(node, deep=True))
    if isinstance(node, yaml.MappingNode):
        mapping = loader.construct_mapping(node, deep=True)
        if "values" not in mapping:
            raise ValueError("!sweep mapping form requires a 'values' key (e.g. {name: ladder, values: [...]})")
        name = mapping.get("name", mapping.get("axis"))
        return Sweep(mapping["values"], name=None if name is None else str(name))
    raise ValueError("!sweep must tag a sequence (anonymous axis) or a mapping {name?, values} (named axis)")


def register_sweep_yaml() -> None:
    """Register the ``!sweep`` tag on PyYAML's safe loaders (idempotent).

    ``srbf.paths.load_config`` parses with ``yaml.safe_load`` (the default
    ``SafeLoader``), so registering here lets the shared loader build ``Sweep`` markers; configs
    without ``!sweep`` are unaffected.
    """
    yaml.SafeLoader.add_constructor("!sweep", _construct_sweep)
    yaml.FullLoader.add_constructor("!sweep", _construct_sweep)
    if getattr(yaml, "CSafeLoader", None) is not None:   # libyaml's loader: the same objects, ten times faster
        yaml.CSafeLoader.add_constructor("!sweep", _construct_sweep)


def _collect(node: Any, out: list[Sweep], keys: dict[int, str | None], key: str | None = None) -> None:
    """Every Sweep under ``node``, in order, with the mapping key it sits under (a list inherits its key)."""
    if isinstance(node, Sweep):
        out.append(node)
        keys[id(node)] = key
    elif isinstance(node, Mapping):
        for k, v in node.items():
            _collect(v, out, keys, str(k))
    elif isinstance(node, list):
        for v in node:
            _collect(v, out, keys, key)


def _axis_key(sweep: Sweep, anon_index: int) -> str:
    return sweep.name if sweep.name is not None else f"\x00anon{anon_index}"


def _substitute(node: Any, picks: Mapping[int, int]) -> Any:
    """Deep-copy ``node`` replacing each Sweep with its value at the picked index for its axis."""
    if isinstance(node, Sweep):
        return copy.deepcopy(node.values[picks[id(node)]])
    if isinstance(node, Mapping):
        return {k: _substitute(v, picks) for k, v in node.items()}
    if isinstance(node, list):
        return [_substitute(v, picks) for v in node]
    return copy.deepcopy(node)


def _identifies_rungs(sweep: Sweep) -> bool:
    """True when every rung of ``sweep`` carries a different value, so the value names the rung."""
    seen = {repr(v) for v in sweep.values}
    return len(seen) == len(sweep.values)


def _label_sweep(axis: str, members: list[Sweep], keys: Mapping[int, str | None]) -> Sweep:
    """The sweep whose values label ``axis``'s rungs, chosen by what each sweep is and never by config order.

    Among the sweeps that tell the rungs apart (all of them when none does): the budget sweep (a key of
    :data:`srbf.rungs.BUDGET_KEYS`); else the one swept parameter that is not a rung's file; else the rung's file
    (``output`` before ``worker_log`` before ``hang_log``). Two candidates of the same rank with different values
    would leave the label to config order, so they are an error.
    """
    pool = [s for s in members if _identifies_rungs(s)] or members
    budget = [s for s in pool if keys[id(s)] in BUDGET_KEYS]
    params = [s for s in pool if keys[id(s)] not in BUDGET_KEYS and keys[id(s)] not in RUNG_FILE_KEYS]
    files = sorted((s for s in pool if keys[id(s)] in RUNG_FILE_KEYS), key=lambda s: RUNG_FILE_KEYS.index(keys[id(s)]))
    for rank, tier in (("budget", budget), ("parameter", params)):
        if not tier:
            continue
        if len({tuple(repr(v) for v in s.values) for s in tier}) > 1:
            names = ", ".join(sorted(str(keys[id(s)]) for s in tier))
            raise ValueError(
                f"!sweep axis '{axis}': {names} each name its rungs ({rank} sweeps with different values), so the "
                f"label would depend on config order; give all but one their own axis name"
            )
        return tier[0]
    return files[0]


class SweepFilterError(ValueError):
    """A ``--sweep-filter`` that cannot select rungs: malformed, or matching no rung of the config."""


def parse_sweep_filter(text: str | None) -> dict[str, str] | None:
    """``"ladder=64,noise=0.1"`` as ``{"ladder": "64", "noise": "0.1"}``; ``None`` (every rung) for no filter or an
    empty one. A pair without ``=`` is an error, never dropped: ``--sweep-filter 64`` must not run every rung."""
    if not text or not text.strip():
        return None
    pairs = [p.strip() for p in text.split(",") if p.strip()]
    bad = [p for p in pairs if "=" not in p]
    if bad:
        raise SweepFilterError(f"--sweep-filter {text!r}: {', '.join(repr(b) for b in bad)} is not AXIS=VALUE")
    return dict(p.split("=", 1) for p in pairs) or None


def filter_matches(labels: Mapping[str, Any], sweep_filter: Mapping[str, Any] | None) -> bool:
    """True when a rung with these axis labels passes the filter (values compared as text)."""
    return not sweep_filter or all(k in labels and str(labels[k]) == str(v) for k, v in sweep_filter.items())


def unmatched_filter_message(sweep_filter: Mapping[str, Any], labels: list[Mapping[str, Any]]) -> str:
    """Names a filter that matched no rung and the labels the config's rungs do carry."""
    want = ",".join(f"{k}={v}" for k, v in sweep_filter.items())
    axes: dict[str, list[str]] = {}
    for lab in labels:
        for k, v in lab.items():
            if str(v) not in axes.setdefault(k, []):
                axes[k].append(str(v))
    have = "; ".join(f"{k}={', '.join(vs)}" for k, vs in axes.items()) or "none (the config sweeps no named axis)"
    return f"--sweep-filter {want} matches no rung; the rungs are {have}"


def resolve_sweeps(config: Mapping[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Expand ``!sweep`` markers into ``[(resolved_config, axis_labels), ...]``.

    Named axes zip (equal length required); anonymous axes form the cross-product. ``axis_labels``
    maps each axis name to the value that names the run on that axis (:func:`_label_sweep`): the budget
    sweep (``draws``, not the per-rung ``worker_log`` path listed before it, nor a ``problems_per_expression``
    column that repeats ``10``), else the axis's one swept parameter, else its result file. Anonymous axes
    are omitted from labels, since they have no stable name. A config with no sweeps yields a single
    ``(config, {})``.
    """
    sweeps: list[Sweep] = []
    keys: dict[int, str | None] = {}
    _collect(config, sweeps, keys)
    if not sweeps:
        return [(copy.deepcopy(dict(config)), {})]

    # Assign each Sweep an axis key; named axes are shared (and length-checked), anonymous are unique.
    axis_of: dict[int, str] = {}
    axis_len: dict[str, int] = {}
    members: dict[str, list[Sweep]] = {}
    anon = 0
    for sweep in sweeps:
        if sweep.name is None:
            key = _axis_key(sweep, anon)
            anon += 1
        else:
            key = sweep.name
        axis_of[id(sweep)] = key
        if key in axis_len:
            if axis_len[key] != len(sweep.values):
                raise ValueError(
                    f"!sweep axis '{key}' has inconsistent lengths ({axis_len[key]} vs {len(sweep.values)}); "
                    f"co-named sweeps zip element-wise and must be equal length"
                )
        else:
            axis_len[key] = len(sweep.values)
        members.setdefault(key, []).append(sweep)

    axis_keys = list(axis_len.keys())
    axis_repr = {key: _label_sweep(key, members[key], keys) for key in axis_keys if not key.startswith("\x00anon")}
    runs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for combo in product(*(range(axis_len[k]) for k in axis_keys)):
        index_by_axis = dict(zip(axis_keys, combo))
        picks = {sid: index_by_axis[axis_of[sid]] for sid in axis_of}
        resolved = _substitute(config, picks)
        labels = {
            key: axis_repr[key].values[index_by_axis[key]]
            for key in axis_keys
            if not key.startswith("\x00anon")
        }
        runs.append((resolved, labels))
    return runs


__all__ = ["Sweep", "SweepFilterError", "filter_matches", "parse_sweep_filter", "register_sweep_yaml", "resolve_sweeps",
           "unmatched_filter_message"]
