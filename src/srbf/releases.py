"""Named releases of the benchmark: one render of frozen draws under a tag people can cite.

A release is named by the month it is released ("Release 2026-12", tag ``2026-12``), set on that day: a release that
slips into the next month takes that month's name, and ``frozen`` (the release day) and the tag move together. Its
record names the render by the SHA-256 of its ``manifest.json`` and of the acceptance document the render was made
from, so the tag lives beside the render and never inside it: writing a tag into the manifest would change the hash every result
already records. A result belongs to a release when the ``manifest_sha256`` of its frozen draws (recorded in every
row's data-source identity) is the release's; :func:`release_of` answers that for rows run before or after the record
was written. A render no release names is a pre-release render.

The draws of a release are published as ``<folder>/`` in the Hugging Face dataset repositories that host their
catalogs: the draws of a catalog carry that catalog's license, so they go where the catalog went
(``scripts/publish_frozen_draws.py``). Each folder holds ``manifest.json``, ``attempts.json`` and ``release.json`` (this
record), so a download from any of them checks against the same pins.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = ["Release", "RELEASES", "release_of", "release_record"]


@dataclass(frozen=True)
class Release:
    tag: str                      # the freeze month, YYYY-MM (a second release in one month: YYYY-MMb)
    name: str                     # how pages and papers name it
    srbf: str                     # the srbf version that ships it
    frozen: str                   # the release day (ISO date), set on that day; the tag is its month
    manifest_sha256: str          # sha256 of the render's manifest.json
    attempts_sha256: str          # sha256 of the acceptance document the render was made from
    catalogs: int
    problems: int
    rendered_with: dict[str, str] = field(default_factory=dict)
    hosts: dict[str, str] = field(default_factory=dict)   # Hugging Face dataset repo -> folder holding the render


RELEASES: dict[str, Release] = {
    "2026-12": Release(
        tag="2026-12",
        name="Release 2026-12",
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
    """``release.json`` of the release ``tag``: the record as published beside its manifest (stable bytes)."""
    release = RELEASES[tag]
    record: dict[str, Any] = {"format": "srbf/release", "format_version": 1, **asdict(release)}
    return (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
