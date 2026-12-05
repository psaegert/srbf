"""Named releases of the benchmark: one render of frozen draws under a protocol id people can cite.

**Protocol ids.** The benchmark's protocol (the draws and their acceptance, the judge's engine and metric definitions,
the run rules) is versioned internally as ``YYYY-MM.dev_N`` (:data:`PROTOCOL_DEV`). N goes up with every change a result
can depend on; a refactor, the docs or one method's adapter do not move it. The month is the calendar month of the
change. A release, or a large benchmark run, publishes the current dev under a public id ``YYYY-MM.x``, cited as
"Protocol YYYY-MM.x": x is 1 for the first protocol published from a month and goes up only when the protocol changes
again within that month, so public numbers stay small while the dev ids record every step.

The first release, published on 2026-12-05 as "Release 2026-12" (tag ``2026-12``, folder ``draws/2026-12``), is
Protocol 2026-12.1, which is 2026-12.dev_1. Its record was published before protocol ids existed: it keeps its bytes, and
its protocol id lives beside it in :data:`RELEASES` (``format_version`` 1 records never carry ``protocol`` or ``dev``).
Records published from now on (``format_version`` 2) carry both, and their name is the protocol's.

A release's tag is the month of its release day (``frozen``), set on that day. Its record names the render by the
SHA-256 of its ``manifest.json`` and of the acceptance document the render was made from, so the tag lives beside the
render and never inside it: writing a tag into the manifest would change the hash every result already records. A result belongs to a release when the ``manifest_sha256`` of its frozen draws (recorded in every
row's data-source identity) is the release's; :func:`release_of` answers that for rows run before or after the record
was written. A render no release names is a pre-release render.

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

__all__ = ["PROTOCOL_DEV", "Release", "RELEASES", "dev_key", "release_of", "release_record"]

#: The protocol state of this srbf (see the module docstring): bump N with every change a result can depend on, or
#: start the month's ``dev_1`` when the change falls in a new calendar month.
PROTOCOL_DEV = "2026-12.dev_1"

_PROTOCOL = re.compile(r"(\d{4}-\d{2})\.([1-9]\d*)")
_DEV = re.compile(r"(\d{4}-\d{2})\.dev_([1-9]\d*)")
#: The fields of a ``format_version`` 1 record, as published before protocol ids existed.
_V1_FIELDS = ("tag", "name", "srbf", "frozen", "manifest_sha256", "attempts_sha256", "catalogs", "problems",
              "rendered_with", "hosts")


def dev_key(dev: str) -> tuple[str, int]:
    """``(month, N)`` of a dev id ``YYYY-MM.dev_N``, the order dev ids are made in."""
    match = _DEV.fullmatch(dev)
    if match is None:
        raise ValueError(f"a dev id reads YYYY-MM.dev_N, got {dev!r}")
    return match.group(1), int(match.group(2))


@dataclass(frozen=True)
class Release:
    tag: str                      # the freeze month, YYYY-MM (a second release in one month: YYYY-MMb)
    name: str                     # the name its record and pages carry ("Protocol <protocol>" from format_version 2)
    protocol: str                 # the public protocol id, YYYY-MM.x
    dev: str                      # the internal dev id the protocol id pins, YYYY-MM.dev_N
    srbf: str                     # the srbf version that ships it
    frozen: str                   # the release day (ISO date), set on that day; the tag is its month
    manifest_sha256: str          # sha256 of the render's manifest.json
    attempts_sha256: str          # sha256 of the acceptance document the render was made from
    catalogs: int
    problems: int
    rendered_with: dict[str, str] = field(default_factory=dict)
    hosts: dict[str, str] = field(default_factory=dict)   # Hugging Face dataset repo -> folder holding the render
    format_version: int = 2       # 1: published before protocol ids, its record carries neither protocol nor dev

    def __post_init__(self) -> None:
        protocol, dev = _PROTOCOL.fullmatch(self.protocol), _DEV.fullmatch(self.dev)
        if protocol is None or dev is None:
            raise ValueError(f"release {self.tag}: protocol reads YYYY-MM.x and dev YYYY-MM.dev_N, "
                             f"got {self.protocol!r} and {self.dev!r}")
        if protocol.group(1) != dev.group(1):
            raise ValueError(f"release {self.tag}: protocol {self.protocol} names another month than its dev {self.dev}")
        if self.format_version not in (1, 2):
            raise ValueError(f"release {self.tag}: unknown format_version {self.format_version}")
        if self.format_version >= 2 and self.name != self.title:
            raise ValueError(f"release {self.tag}: a format_version 2 release is named {self.title!r}, got {self.name!r}")

    @property
    def title(self) -> str:
        """How the protocol is cited: ``Protocol YYYY-MM.x``."""
        return f"Protocol {self.protocol}"


RELEASES: dict[str, Release] = {
    "2026-12": Release(
        tag="2026-12",
        name="Release 2026-12",
        protocol="2026-12.1",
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
        format_version=1,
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
    ``format_version`` 1 record holds the fields it was published with, so its bytes never change; from version 2 the
    record also carries ``protocol`` and ``dev``."""
    fields = asdict(RELEASES[tag])
    version = fields.pop("format_version")
    if version == 1:
        fields = {key: fields[key] for key in _V1_FIELDS}
    record: dict[str, Any] = {"format": "srbf/release", "format_version": version, **fields}
    return (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
