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

**Parts.** A release can hold more than one render. Release 2026-12 was published with the draws of its formula catalogs
alone: its 1,065 data, stored and pinned-point problems (all 314 of its measured problems among them) had no draws,
because the acceptance document covered only the formula problems and the render was cut to them. The draws of those
problems were rendered on 2026-12-06 as the release's **data part** (:class:`Part`), with the same tools and settings
and under the release's protocol, 2026-12.dev_1 (more problems drawn under the same rules change no rule a result
depends on), into their own render with their own manifest, so the formula render keeps its pins and every
result run on it keeps its release. :func:`release_of` gives the release of a manifest of either render, and a
release records how many problems of each problem type it holds over all its renders (``problem_types``), which
``scripts/check_release_complete.py`` checks the renders against.

A release is keyed and tagged by the dev id its draws were accepted and rendered under (``2026-12.dev_2``), and named
by it until it is published; the public name, from :data:`PROTOCOLS`, is set at publication, and its draws are uploaded
only then, into folders named by the public id (``draws/<public id>``, a part's ``draws/<public id>-<part>``), so the
record published beside them carries that name from the start; until then the record names no folder. Two releases never share a dev id, so
no release needs a suffix. Release 2026-12, published before dev ids, keeps its month tag (``2026-12``, the month of
its release day) and its record's bytes (:data:`MONTH_TAGGED`). A record names each render by the SHA-256 of its
``manifest.json`` and of the acceptance document the render was made from, so the tag lives beside the render and never
inside it: writing a tag into the manifest would change the hash every result already records. A result belongs to a
release when the ``manifest_sha256`` of its frozen draws (recorded in every row's data-source identity) is the
release's; :func:`release_of` answers that for rows run before or after the record was written, and no render belongs to
two releases (:func:`check_releases`). A render no release names is a pre-release render.

The draws of a release are published as ``<folder>/`` in the Hugging Face dataset repositories that host their
catalogs: the draws of a catalog carry that catalog's license, so they go where the catalog went
(``scripts/publish_frozen_draws.py``). Each folder holds ``manifest.json``, ``attempts.json`` and ``release.json`` (this
record), so a download from any of them checks against the same pins. A part's folder is ``<folder>-<part name>``
(``draws/2026-12-data``); it holds no ``attempts.json`` when the part was rendered without an acceptance document, and
its ``release.json`` is the part's record (:func:`part_record`), which names the release and the manifest of its first
render.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

__all__ = ["MONTH_TAGGED", "PROTOCOL_DEV", "PROTOCOLS", "OtherRelease", "Part", "Release", "RELEASES",
           "check_draws_protocol", "check_protocols", "check_releases", "dev_key", "part_of",
           "part_record", "public_protocol", "release_of", "release_record"]

#: The protocol state of this srbf (see the module docstring): bump N with every change a result can depend on, or
#: start the month's ``dev_1`` when the change falls in a new calendar month. Every run records it.
PROTOCOL_DEV = "2026-12.dev_1"   # Release 2026-12, both renders (its formula problems and its data part)

#: The published protocols: public id ``YYYY-MM.x`` -> the dev id it names. An entry is added when a dev has proven
#: stable and is published under that id, and never changes after. Results are published only for runs whose dev id
#: is named here.
PROTOCOLS: dict[str, str] = {}

#: The releases published before dev ids, tagged by the month of their release day; their records keep their bytes.
#: Every other release is tagged by its dev id.
MONTH_TAGGED = frozenset({"2026-12"})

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
class Part:
    """A render a release holds beside its first one: its own manifest, its own folder in each repository, the
    release's tag. ``attempts_sha256`` is None for a render without an acceptance document (data, stored and
    pinned-point problems are never checked: each keeps attempt 1)."""
    name: str                     # the part's name, also the suffix of its folder (``draws/<tag>-<name>``)
    dev: str                      # the dev id it was rendered under: the release's own or a later one
    rendered: str                 # the day it was rendered (ISO date)
    manifest_sha256: str
    attempts_sha256: str | None
    catalogs: int
    problems: int
    rendered_with: dict[str, str] = field(default_factory=dict)
    hosts: dict[str, str] = field(default_factory=dict)   # Hugging Face dataset repo -> folder holding the part

    def __post_init__(self) -> None:
        dev_key(self.dev)


@dataclass(frozen=True)
class Release:
    tag: str                      # its key: the dev id (Release 2026-12 alone keeps its month, MONTH_TAGGED)
    name: str                     # how its record and pages name it: the dev id until published, then its public name
    dev: str                      # the dev id the draws were rendered and accepted under, YYYY-MM.dev_N
    srbf: str                     # the srbf version that ships it
    frozen: str                   # the release day (ISO date), set on that day
    manifest_sha256: str          # sha256 of the render's manifest.json
    attempts_sha256: str          # sha256 of the acceptance document the render was made from
    catalogs: int
    problems: int
    rendered_with: dict[str, str] = field(default_factory=dict)
    hosts: dict[str, str] = field(default_factory=dict)   # Hugging Face dataset repo -> folder holding the render
    format_version: int = 1       # the record's format; a later format is defined with the first release that needs it
    parts: tuple[Part, ...] = ()  # renders beside the first one (not in a format_version 1 record: its bytes stay)
    problem_types: dict[str, int] = field(default_factory=dict)   # problems of each type over all the renders

    def __post_init__(self) -> None:
        dev_key(self.dev)
        if self.tag in MONTH_TAGGED:
            if self.tag != dev_key(self.dev)[0]:
                raise ValueError(f"release {self.tag}: tagged by its month, but its dev id {self.dev} is of another")
        elif self.tag != self.dev:
            raise ValueError(f"release {self.tag}: a release is tagged by its dev id ({self.dev}); only "
                             f"{', '.join(sorted(MONTH_TAGGED))}, published before dev ids, keeps a month tag")
        elif self.protocol is None:
            if self.name != self.dev:
                raise ValueError(f"release {self.tag}: named {self.name!r} before it is published; it is named by its "
                                 f"dev id until its public id is set (PROTOCOLS)")
            if self.hosts or any(part.hosts for part in self.parts):
                raise ValueError(f"release {self.tag}: names folders before it is published; its draws are uploaded "
                                 f"at publication, under its public id")
        else:
            if self.protocol not in self.name:
                raise ValueError(f"release {self.tag}: published as {self.protocol}, but named {self.name!r}")
            folders = {folder: self.folder for folder in self.hosts.values()}
            folders.update({folder: f"{self.folder}-{part.name}" for part in self.parts for folder in part.hosts.values()})
            for folder, expected in folders.items():
                if folder != expected:
                    raise ValueError(f"release {self.tag}: published as {self.protocol}, so its folder is {expected!r}, "
                                     f"not {folder!r}")
        if self.format_version != 1:
            raise ValueError(f"release {self.tag}: format_version {self.format_version} is not defined")
        names = [part.name for part in self.parts]
        if len(set(names)) != len(names):
            raise ValueError(f"release {self.tag}: two parts share a name ({names})")
        shas = [self.manifest_sha256, *(part.manifest_sha256 for part in self.parts)]
        if len(set(shas)) != len(shas):
            raise ValueError(f"release {self.tag}: two renders share a manifest")
        for part in self.parts:
            if dev_key(part.dev) < dev_key(self.dev):
                raise ValueError(f"release {self.tag}: part {part.name} names {part.dev}, older than the release's {self.dev}")
        total = self.problems + sum(part.problems for part in self.parts)
        if self.problem_types and sum(self.problem_types.values()) != total:
            raise ValueError(f"release {self.tag}: its problem types count {sum(self.problem_types.values())} problems, "
                             f"its renders {total}")

    @property
    def total_problems(self) -> int:
        """The problems of all the release's renders."""
        return self.problems + sum(part.problems for part in self.parts)

    @property
    def protocol(self) -> str | None:
        """The public protocol id of the release's dev id (:func:`public_protocol`), None while it has none."""
        return public_protocol(self.dev)

    @property
    def folder(self) -> str | None:
        """The folder its first render is published in (a part's: ``<folder>-<part>``): ``draws/<public id>``, and
        ``draws/2026-12`` for the month-tagged Release 2026-12; None before it is published."""
        if self.tag in MONTH_TAGGED:
            return f"draws/{self.tag}"
        return None if self.protocol is None else f"draws/{self.protocol}"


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
        parts=(
            Part(
                name="data",
                dev="2026-12.dev_1",
                rendered="2026-12-06",
                manifest_sha256="14548e11f508e8e1f06318464062ef5c5f84bc28b399adc22feefddce7271002",
                attempts_sha256=None,
                catalogs=91,
                problems=1065,
                rendered_with={"numpy": "2.5.5", "python": "3.13.13", "simplipy": "0.15.1", "symbolic-data": "0.19.0"},
                hosts={"psaegert/symbolic-data-assets": "draws/2026-12-data",
                       "psaegert/symbolic-data-assets-sa": "draws/2026-12-data",
                       "psaegert/symbolic-data-assets-restricted": "draws/2026-12-data"},
            ),
        ),
        problem_types={"synthetic": 10164, "scientific": 3087, "handcrafted": 696, "measured": 314},
    ),
}


def check_releases(releases: dict[str, Release]) -> None:
    """Raise ``ValueError`` unless every release is keyed by its tag, no two releases share a dev id, and no render
    (a release's first, or a :class:`Part`) belongs to two releases, so :func:`release_of` has one answer.

    A render is its manifest. A manifest records the versions it was rendered with, so a re-render under other
    versions is another render even where every array is identical: dev_2's data part (manifest ``838874d5``, SimpliPy
    0.16.1, symbolic-data 0.20.0) is not Release 2026-12's (``14548e11``, SimpliPy 0.15.1, symbolic-data 0.19.0), though
    they draw the same 91 catalogs, and may belong to its own release."""
    owner: dict[str, str] = {}
    devs: dict[str, str] = {}
    for key, release in releases.items():
        if key != release.tag:
            raise ValueError(f"release {release.tag} is keyed as {key!r}")
        if release.dev in devs:
            raise ValueError(f"releases {devs[release.dev]} and {key} share the dev id {release.dev}")
        devs[release.dev] = key
        for sha in (release.manifest_sha256, *(part.manifest_sha256 for part in release.parts)):
            if sha in owner:
                raise ValueError(f"the render with manifest {sha[:8]} belongs to releases {owner[sha]} and {key}")
            owner[sha] = key


check_releases(RELEASES)


def release_of(manifest_sha256: str | None) -> Release | None:
    """The release one of whose renders (its first, or a :class:`Part`) has this manifest, or ``None`` (a pre-release
    render, or no frozen draws)."""
    if not manifest_sha256:
        return None
    for release in RELEASES.values():
        if manifest_sha256 == release.manifest_sha256 or any(p.manifest_sha256 == manifest_sha256 for p in release.parts):
            return release
    return None


class OtherRelease(ValueError):
    """Draws of a release that was made under another protocol than the one this srbf records."""


def check_draws_protocol(manifest_sha256: str | None) -> None:
    """Raise :class:`OtherRelease` when the draws with this manifest belong to a release of another protocol than
    :data:`PROTOCOL_DEV`, the id a run on them would record: the run would be labelled with a protocol whose problems it
    did not pose. A render no release names passes, since nothing says which protocol it was made for (its manifest is
    recorded with every result), and so does a run without frozen draws."""
    release = release_of(manifest_sha256)
    if release is None or PROTOCOL_DEV in {release.dev, *(part.dev for part in release.parts)}:
        return
    raise OtherRelease(
        f"the config's draws (manifest {str(manifest_sha256)[:8]}) are those of {release.name}, protocol "
        f"{release.dev}, and this srbf would record protocol {PROTOCOL_DEV} with their results. Point "
        f"data_source.draws at the draws of {PROTOCOL_DEV}, or run these with the srbf that ships them "
        f"({release.srbf})")


def part_of(manifest_sha256: str | None) -> Part | None:
    """The :class:`Part` whose render has this manifest, or ``None`` (a release's first render, or none)."""
    for release in RELEASES.values():
        for part in release.parts:
            if part.manifest_sha256 == manifest_sha256:
                return part
    return None


def release_record(tag: str) -> bytes:
    """``release.json`` of the release ``tag``: the record as published beside its manifest (stable bytes). A
    ``format_version`` 1 record holds the fields it was published with; its dev id lives beside it, in
    :data:`RELEASES`, so its bytes never change."""
    fields = asdict(RELEASES[tag])
    record: dict[str, Any] = {"format": "srbf/release", "format_version": fields.pop("format_version"),
                              **{key: fields[key] for key in _V1_FIELDS}}
    return (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")


def part_record(tag: str, name: str) -> bytes:
    """``release.json`` of the part ``name`` of the release ``tag``, as published beside the part's manifest (stable
    bytes): the part's pins, and the release it belongs to with the pins of the release's first render."""
    release = RELEASES[tag]
    part = next((p for p in release.parts if p.name == name), None)
    if part is None:
        raise KeyError(f"release {tag} has no part {name!r} (parts: {[p.name for p in release.parts]})")
    record: dict[str, Any] = {"format": "srbf/release-part", "format_version": 1, "release": release.tag,
                              "release_name": release.name, "release_manifest_sha256": release.manifest_sha256,
                              **asdict(part)}
    return (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
