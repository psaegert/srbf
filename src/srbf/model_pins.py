"""Pinned checkpoints: every file of a model's checkpoint, by its SHA-256, so that the weights a release ran with are the
weights every later run of it loads.

The pins are data, ``models.json`` beside this module. Each entry is one checkpoint, named as configs name it (a Hugging
Face repository's id, or ``<method>/<checkpoint>``), with where its files come from (``source``, and ``revision``, the
commit, when the source is a repository) and the SHA-256 of each file. A ``model_adapter`` block names its checkpoint
as ``model:``, a pin of the table or an inline pin (``{files: {<file>: <sha256>}}``, for a checkpoint srbf does not
ship), and the adapter checks every pinned file before the model is loaded (:func:`check_model`): a file that is
missing or differs stops the run. E2E and NeSymReS load their one published checkpoint when the block names none
(:data:`DEFAULT_PINS`), since loading either runs code from the file.

The frozen set holds the table entry by entry, its ``models`` group (:func:`pin_digests`): a checkpoint added is new,
a file's hash changed is moved. The table is data, not a definition an answer path reaches, so pinning another
checkpoint moves no method's fingerprint.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: The table srbf ships.
PINS_PATH = Path(__file__).with_name("models.json")
#: The adapter types that load a checkpoint, and the pin each loads when its block names none (None: the block must
#: name one). A ``subprocess`` block loads one when its worker's ``options`` give a ``model_path``.
DEFAULT_PINS: dict[str, str | None] = {"flash_ansr_worker": None, "e2e": "e2e/model1", "nesymres": "nesymres/100M"}
_HEX = frozenset("0123456789abcdef")


class ModelPinError(ValueError):
    """A checkpoint that is not the pinned one: a file missing, a file whose SHA-256 differs, or a file the method reads
    that the pin does not name."""


@dataclass(frozen=True)
class ModelPin:
    """One checkpoint: the SHA-256 of each of its files (by file name), and where they come from."""
    name: str
    files: Mapping[str, str] = field(default_factory=dict)
    source: str | None = None
    revision: str | None = None

    @classmethod
    def from_mapping(cls, name: str, entry: Any) -> ModelPin:
        """A pin from a table entry or an inline ``model:`` mapping (``files``, and ``source``/``revision`` if
        known); refuses an entry without files, a hash that is not 64 lowercase hex digits, a file given by path."""
        files = entry.get("files") if isinstance(entry, Mapping) else None
        if not isinstance(files, Mapping) or not files:
            raise ValueError(f"model pin {name!r}: 'files' must map each file of the checkpoint to its SHA-256")
        for file, sha in files.items():
            if os.path.basename(str(file)) != str(file) or str(file) in ("", ".", ".."):
                raise ValueError(f"model pin {name!r}: {file!r} is not a file name; a pin names the checkpoint's "
                                 "files as they lie in its directory")
            if not (isinstance(sha, str) and len(sha) == 64 and set(sha) <= _HEX):
                raise ValueError(f"model pin {name!r}: {file}: {sha!r} is not a SHA-256 (64 lowercase hex digits)")
        source, revision = entry.get("source"), entry.get("revision")
        return cls(name=str(name), files={str(k): str(v) for k, v in sorted(files.items())},
                   source=None if source is None else str(source), revision=None if revision is None else str(revision))

    def record(self, checked: Mapping[str, str]) -> dict[str, Any]:
        """The pin as a run records it beside its provenance, with the hashes the check read."""
        return {"name": self.name, "source": self.source, "revision": self.revision, "files": dict(checked)}


def load_pins(path: str | Path = PINS_PATH) -> dict[str, ModelPin]:
    """The table at ``path`` (srbf's ``models.json`` by default), by name."""
    table = json.loads(Path(path).read_text())
    return {str(name): ModelPin.from_mapping(str(name), entry) for name, entry in table.items()}


def pin_digests(path: str | Path = PINS_PATH) -> dict[str, str]:
    """The table as the frozen set holds it: ``<name>/<file>`` to the file's SHA-256."""
    return {f"{pin.name}/{file}": sha for pin in load_pins(path).values() for file, sha in pin.files.items()}


def resolve_pin(model: Any, *, default: str | None = None, path: str | Path = PINS_PATH) -> ModelPin | None:
    """The pin a ``model_adapter`` block's ``model:`` names: a name of the table at ``path``, an inline pin (a mapping
    with ``files``), or nothing (``default``'s pin when there is one, else None: the checkpoint loads unchecked)."""
    if isinstance(model, ModelPin):
        return model
    if model is None:
        if default is None:
            return None
        model = default
    if isinstance(model, Mapping):
        return ModelPin.from_mapping(str(model.get("name", "inline")), model)
    pins = load_pins(path)
    if str(model) not in pins:
        raise ValueError(f"model: {model!r} is not a pinned checkpoint (srbf/models.json pins "
                         f"{', '.join(sorted(pins))}); give an inline pin {{files: {{<file>: <sha256>}}}} for a "
                         "checkpoint srbf does not ship")
    return pins[str(model)]


def sha256_file(path: str | os.PathLike[str]) -> str:
    """The SHA-256 of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_model(pin: ModelPin, location: str | os.PathLike[str] | Iterable[str | os.PathLike[str]]) -> dict[str, str]:
    """Check a checkpoint against its pin before the method loads it, and return each pinned file's SHA-256.

    ``location`` is where the method reads the checkpoint: its directory (every pinned file in it), or the files it
    reads, each one of the pin's files by its name (E2E's ``model1.pt``; NeSymReS's weights, config and equation
    setting). Raises :class:`ModelPinError` naming every pinned file that is missing or differs, every file the method
    reads that the pin does not name, and every pinned file the method does not read."""
    locations = [location] if isinstance(location, (str, os.PathLike)) else list(location)
    paths: dict[str, str] = {}
    problems = []
    for given in locations:
        where = str(os.fspath(given))
        name = os.path.basename(os.path.normpath(where))
        if name in pin.files and not os.path.isdir(where):
            paths[name] = where
        elif os.path.isfile(where):
            problems.append(f"{where}: the method reads it, and the pin names no file {name!r}")
        else:   # the checkpoint's directory (or where it should be)
            paths.update({file: os.path.join(where, file) for file in pin.files if file not in paths})
    problems += [f"{file}: pinned, and the method reads no such file" for file in pin.files if file not in paths]
    checked = {}
    for file, where in sorted(paths.items()):
        if not os.path.isfile(where):
            problems.append(f"{file}: missing ({where})")
            continue
        checked[file] = sha256_file(where)
        if checked[file] != pin.files[file]:
            problems.append(f"{file}: SHA-256 {checked[file]}, pinned {pin.files[file]} ({where})")
    if problems:
        origin = "" if pin.source is None else f" from {pin.source}" + (f" at {pin.revision}" if pin.revision else "")
        raise ModelPinError(f"checkpoint {pin.name!r} is not the pinned one{origin}, so it is not loaded:\n  "
                            + "\n  ".join(problems))
    return checked


def block_pin(block: Mapping[str, Any]) -> tuple[bool, Any]:
    """Whether a ``model_adapter`` block loads a checkpoint, and the ``model:`` it pins it with (its type's default
    when it names none): a name, an inline mapping, or None."""
    adapter_type = str(block.get("type", "")).lower()
    options = block.get("options")
    loads = (adapter_type in DEFAULT_PINS or block.get("model") is not None
             or (adapter_type == "subprocess" and isinstance(options, Mapping) and "model_path" in options))
    return loads, block.get("model", DEFAULT_PINS.get(adapter_type))


def unpinned_blocks(blocks: Iterable[Mapping[str, Any]], path: str | Path = PINS_PATH) -> list[str]:
    """Why each block that loads a checkpoint is not pinned by srbf's table (empty when all are): it names no pin,
    an inline one, or a name the table does not have. ``<type>: <why>`` per offender."""
    names = set(load_pins(path))
    offenders = []
    for block in blocks:
        loads, model = block_pin(block)
        if not loads:
            continue
        kind = str(block.get("type", ""))
        if model is None:
            offenders.append(f"{kind}: names no model pin")
        elif isinstance(model, Mapping):
            offenders.append(f"{kind}: an inline pin; a shipped config names a pin of srbf/models.json")
        elif str(model) not in names:
            offenders.append(f"{kind}: model {model!r} is not in srbf/models.json")
    return offenders
