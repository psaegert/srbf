"""Named releases of the benchmark: one render of frozen draws under a tag people can cite, and the protocol ids.

**Protocol ids.** The benchmark's protocol (the draws and their acceptance, the judge's engine and metric definitions,
the run rules) is versioned as ``YYYY-MM.dev_N`` (:data:`PROTOCOL_DEV`). N goes up with every change a result can depend
on; a refactor, the docs or one method's adapter do not move it. The month is the calendar month of the change. Every
run records the dev id it ran under (``protocol_dev`` in its provenance). Once a dev id has proven stable, it is
published under a public id ``YYYY-MM.x`` and cited as "Protocol YYYY-MM.x" (:data:`PROTOCOLS`): x is 1 for the first
protocol published from a month and goes up only when the protocol changes again within that month, so public numbers
stay small while the dev ids record every step. Results are published only for runs under a published protocol.

The draws published on 2026-12-05 as "Release 2026-12" (tag ``2026-12``, folder ``draws/2026-12``) are 2026-12.dev_1.
Their record was published before dev ids existed: it keeps its bytes, and its dev id lives beside it in
:data:`RELEASES`.

A release's tag is the month of its release day (``frozen``), set on that day. Its record names the render by the
SHA-256 of its ``manifest.json`` and of the acceptance document the render was made from, so the tag lives beside the
render and never inside it: writing a tag into the manifest would change the hash every result already records. A
result belongs to a release when the ``manifest_sha256`` of its frozen draws (recorded in every row's data-source
identity) is the release's; :func:`release_of` answers that for rows run before or after the record was written. A
render no release names is a pre-release render.

The draws of a release are published as ``<folder>/`` in the Hugging Face dataset repositories that host their
catalogs: the draws of a catalog carry that catalog's license, so they go where the catalog went
(``scripts/publish_frozen_draws.py``). Each folder holds ``manifest.json``, ``attempts.json`` and ``release.json`` (this
record), so a download from any of them checks against the same pins.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = ["PROTOCOL_DEV", "PROTOCOLS", "Release", "RELEASES", "check_protocols", "dev_key", "public_protocol",
           "release_of", "release_record"]

#: The protocol state of this srbf (see the module docstring): bump N with every change a result can depend on, or
#: start the month's ``dev_1`` when the change falls in a new calendar month. Every run records it.
PROTOCOL_DEV = "2026-12.dev_1"

#: The published protocols: public id ``YYYY-MM.x`` -> the dev id it names. An entry is added when a dev has proven
#: stable and is published under that id, and never changes after. Results are published only for runs whose dev id
#: is named here.
PROTOCOLS: dict[str, str] = {}

_PROTOCOL = re.compile(r"(\d{4}-\d{2})\.([1-9]\d*)")
_DEV = re.compile(r"(\d{4}-\d{2})\.dev_([1-9]\d*)")
#: The fields of a ``format_version`` 1 record, as published.
_V1_FIELDS = ("tag", "name", "srbf", "frozen", "manifest_sha256", "attempts_sha256", "catalogs", "problems",
              "rendered_with", "hosts")


def dev_key(dev: str) -> tuple[str, int]:
    """``(month, N)`` of a dev id ``YYYY-MM.dev_N``, the order dev ids are made in."""
    match = _DEV.fullmatch(dev)
    if match is None:
        raise ValueError(f"a dev id reads YYYY-MM.dev_N, got {dev!r}")
    return match.group(1), int(match.group(2))


def check_protocols(protocols: dict[str, str], current_dev: str = PROTOCOL_DEV) -> None:
    """Raise ``ValueError`` unless ``protocols`` (public id -> dev id) follows the scheme: each public id reads
    ``YYYY-MM.x`` and names a dev id of its own month; no dev id has two public ids; within a month the public numbers
    count up from 1 in the order of the dev ids they name; no dev id is newer than ``current_dev``."""
    by_month: dict[str, list[tuple[int, int]]] = {}
    for public, dev in protocols.items():
        match = _PROTOCOL.fullmatch(public)
        if match is None:
            raise ValueError(f"a public protocol id reads YYYY-MM.x, got {public!r}")
        month, n = dev_key(dev)
        if month != match.group(1):
            raise ValueError(f"Protocol {public} names {dev}, a dev id of another month")
        if (month, n) > dev_key(current_dev):
            raise ValueError(f"Protocol {public} names {dev}, newer than this srbf's {current_dev}")
        by_month.setdefault(month, []).append((n, int(match.group(2))))
    if len(set(protocols.values())) != len(protocols):
        raise ValueError("two public protocol ids name one dev id")
    for month, pairs in by_month.items():
        if [x for _, x in sorted(pairs)] != list(range(1, len(pairs) + 1)):
            raise ValueError(f"{month}: the public numbers must count up from 1 in dev order, got {sorted(pairs)}")


check_protocols(PROTOCOLS)


def public_protocol(dev: str) -> str | None:
    """The public id published for the dev id ``dev`` (``YYYY-MM.x``), or None while it has none."""
    dev_key(dev)
    for public, named in PROTOCOLS.items():
        if named == dev:
            return public
    return None


@dataclass(frozen=True)
class Release:
    tag: str                      # the freeze month, YYYY-MM (a second release in one month: YYYY-MMb)
    name: str                     # how its record and pages name it
    dev: str                      # the dev id the draws were rendered and accepted under, YYYY-MM.dev_N
    srbf: str                     # the srbf version that ships it
    frozen: str                   # the release day (ISO date), set on that day; the tag is its month
    manifest_sha256: str          # sha256 of the render's manifest.json
    attempts_sha256: str          # sha256 of the acceptance document the render was made from
    catalogs: int
    problems: int
    rendered_with: dict[str, str] = field(default_factory=dict)
    hosts: dict[str, str] = field(default_factory=dict)   # Hugging Face dataset repo -> folder holding the render
    format_version: int = 1       # the record's format; a later format is defined with the first release that needs it

    def __post_init__(self) -> None:
        dev_key(self.dev)
        if self.format_version != 1:
            raise ValueError(f"release {self.tag}: format_version {self.format_version} is not defined")

    @property
    def protocol(self) -> str | None:
        """The public protocol id of the release's dev id (:func:`public_protocol`), None while it has none."""
        return public_protocol(self.dev)


RELEASES: dict[str, Release] = {
    "2026-12": Release(
        tag="2026-12",
        name="Release 2026-12",
        dev="2026-12.dev_1",
        srbf="0.22.0",
        frozen="2026-12-05",
        manifest_sha256="9f144ad7668aa7cfb88aafb8071a863b9ec8c5a2f2c77f5b372051b147f082ce",
        attempts_sha256="890015b303dc2fc16e3e72d9cd919a09441b13e73305051900f127918e0f8f1b",
        catalogs=88,
        problems=13196,
        rendered_with={"numpy": "2.5.5", "python": "3.13.13", "simplipy": "0.15.1", "symbolic-data": "0.19.0"},
        hosts={"psaegert/symbolic-data-assets": "draws/2026-12",
               "psaegert/symbolic-data-assets-sa": "draws/2026-12"},
    ),
}


def release_of(manifest_sha256: str | None) -> Release | None:
    """The release whose render has this manifest, or ``None`` (a pre-release render, or no frozen draws)."""
    if not manifest_sha256:
        return None
    for release in RELEASES.values():
        if release.manifest_sha256 == manifest_sha256:
            return release
    return None


def release_record(tag: str) -> bytes:
    """``release.json`` of the release ``tag``: the record as published beside its manifest (stable bytes). A
    ``format_version`` 1 record holds the fields it was published with; its dev id lives beside it, in
    :data:`RELEASES`, so its bytes never change."""
    fields = asdict(RELEASES[tag])
    record: dict[str, Any] = {"format": "srbf/release", "format_version": fields.pop("format_version"),
                              **{key: fields[key] for key in _V1_FIELDS}}
    return (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
