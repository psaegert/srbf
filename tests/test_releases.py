"""A release names its renders of frozen draws by their pins, beside the renders (never inside them), the publish
routes each catalog's draws to the repository its license allows, checking every pin and file on the way, and the
completeness check compares the renders with the problems the release records, type by type."""
from __future__ import annotations

import dataclasses
import datetime
import hashlib
import importlib.util
import json
import os
import re
import sys

import numpy as np
import pytest

from srbf import releases
from srbf.releases import (MONTH_TAGGED, PROTOCOL_DEV, PROTOCOLS, RELEASES, OtherRelease, Part, Release,
                           check_draws_protocol, check_protocols, check_releases, dev_key, part_of, part_record,
                           public_protocol, release_of, release_record)

_HERE = os.path.join(os.path.dirname(__file__), "..", "scripts")
sys.path.insert(0, _HERE)
_SPEC = importlib.util.spec_from_file_location("publish_frozen_draws", os.path.join(_HERE, "publish_frozen_draws.py"))
publish = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = publish          # its dataclasses look their module up by name
_SPEC.loader.exec_module(publish)
_SPEC_C = importlib.util.spec_from_file_location("check_release_complete", os.path.join(_HERE, "check_release_complete.py"))
complete = importlib.util.module_from_spec(_SPEC_C)
_SPEC_C.loader.exec_module(complete)

MAIN, SA, RESTRICTED = "me/assets", "me/assets-sa", "me/assets-restricted"


def test_every_release_is_pinned_and_hosted():
    for tag, release in RELEASES.items():
        assert release.tag == tag and release.name == (f"Release {tag}" if tag in MONTH_TAGGED else release.name)
        if tag not in MONTH_TAGGED and release.protocol is None:  # not published: nothing uploaded, no folder named
            assert not release.hosts and not any(part.hosts for part in release.parts)
            continue
        assert dev_key(release.dev) <= dev_key(PROTOCOL_DEV), f"{tag} names {release.dev}, newer than {PROTOCOL_DEV}"
        for pin in (release.manifest_sha256, release.attempts_sha256):
            assert len(pin) == 64 and int(pin, 16) >= 0
        assert release.folder == f"draws/{tag if tag in MONTH_TAGGED else release.protocol}"   # its public id
        assert release.hosts and all(folder == release.folder for folder in release.hosts.values())
        assert release_of(release.manifest_sha256) is release
        for part in release.parts:
            assert dev_key(release.dev) <= dev_key(part.dev) <= dev_key(PROTOCOL_DEV)
            assert len(part.manifest_sha256) == 64 and int(part.manifest_sha256, 16) >= 0
            assert part.hosts and all(folder == f"{release.hosts.get(r, f'draws/{tag}')}-{part.name}"
                                      for r, folder in part.hosts.items())
            assert release_of(part.manifest_sha256) is release and part_of(part.manifest_sha256) is part
        if release.problem_types:
            assert sum(release.problem_types.values()) == release.total_problems


def test_release_2026_12_holds_every_problem_type_over_its_two_renders():
    """The formula render alone held no measured problem: the data part holds its 1,065 data, stored and pinned-point
    problems, the 314 measured among them, so the two renders hold the release's 14,261 problems."""
    release = RELEASES["2026-12"]
    (data,) = release.parts
    assert (data.name, data.dev, data.catalogs, data.problems, data.attempts_sha256) == ("data", "2026-12.dev_1", 91, 1065, None)
    assert data.manifest_sha256.startswith("14548e11") and release.manifest_sha256.startswith("9f144ad7")
    assert release.problem_types == {"synthetic": 10164, "scientific": 3087, "handcrafted": 696, "measured": 314}
    assert release.total_problems == 14261 == release.problems + data.problems
    assert data.rendered_with == release.rendered_with          # the same tools as the formula render
    assert set(data.hosts) == set(release.hosts) | {"psaegert/symbolic-data-assets-restricted"}


def test_a_part_record_names_its_release_and_keeps_its_bytes():
    data = part_record("2026-12", "data")
    assert data == part_record("2026-12", "data") and data.endswith(b"\n")
    record = json.loads(data)
    assert record["format"] == "srbf/release-part" and record["release"] == "2026-12" and record["name"] == "data"
    assert record["release_manifest_sha256"] == RELEASES["2026-12"].manifest_sha256
    assert record["manifest_sha256"] == RELEASES["2026-12"].parts[0].manifest_sha256 and record["attempts_sha256"] is None
    with pytest.raises(KeyError, match="no part"):
        part_record("2026-12", "other")


def test_a_release_is_tagged_by_its_dev_id_and_release_2026_12_by_its_month():
    """Release 2026-12 was published before dev ids, tagged by the month of its release day; every later release is
    tagged by the dev id its draws were accepted and rendered under, so no release needs a suffix."""
    assert MONTH_TAGGED == {"2026-12"}
    for tag, release in RELEASES.items():
        if tag in MONTH_TAGGED:
            day = datetime.date.fromisoformat(release.frozen)
            assert re.fullmatch(r"\d{4}-\d{2}", tag) and tag == f"{day:%Y-%m}" == dev_key(release.dev)[0]
        else:
            assert tag == release.dev


def _later(**changes):
    """A release after Release 2026-12: one render, its own pins, tagged and named by its dev id unless changed."""
    fields = dict(tag="2026-12.dev_2", name="2026-12.dev_2", dev="2026-12.dev_2", srbf="0.23.0", frozen="2026-12-20",
                  manifest_sha256="a" * 64, attempts_sha256="b" * 64, parts=(), problem_types={}, hosts={})
    return dataclasses.replace(RELEASES["2026-12"], **{**fields, **changes})


def test_a_later_release_is_keyed_and_named_by_its_dev_id_until_it_is_published(monkeypatch):
    release = _later()
    assert (release.tag, release.name, release.protocol) == ("2026-12.dev_2", "2026-12.dev_2", None)
    with pytest.raises(ValueError, match="tagged by its dev id"):
        _later(tag="2026-12b", name="Release 2026-12b")             # the dropped suffix rule
    with pytest.raises(ValueError, match="tagged by its dev id"):
        _later(tag="2026-12.dev_3")
    with pytest.raises(ValueError, match="before it is published"):
        _later(name="Release 2026-12b")
    with pytest.raises(ValueError, match="dev id 2027-01.dev_1 is of another"):
        dataclasses.replace(RELEASES["2026-12"], dev="2027-01.dev_1")
    with pytest.raises(ValueError, match="names folders before it is published"):
        _later(hosts={MAIN: "draws/2026-12.dev_2"})                 # nothing is uploaded before publication
    assert _later().folder is None and RELEASES["2026-12"].folder == "draws/2026-12"
    monkeypatch.setitem(PROTOCOLS, "2026-12.1", "2026-12.dev_2")    # at publication: the public id names it
    data = dataclasses.replace(RELEASES["2026-12"].parts[0], dev="2026-12.dev_2", hosts={MAIN: "draws/2026-12.1-data"})
    published = _later(name="Protocol 2026-12.1", hosts={MAIN: "draws/2026-12.1", SA: "draws/2026-12.1"},
                       parts=(data,), manifest_sha256="a" * 64)
    assert published.protocol == "2026-12.1" and published.folder == "draws/2026-12.1"
    with pytest.raises(ValueError, match="published as 2026-12.1, but named"):
        _later(hosts={MAIN: "draws/2026-12.1"})
    with pytest.raises(ValueError, match="its folder is 'draws/2026-12.1', not 'draws/2026-12.dev_2'"):
        _later(name="Protocol 2026-12.1", hosts={MAIN: "draws/2026-12.dev_2"})
    with pytest.raises(ValueError, match="its folder is 'draws/2026-12.1-data', not 'draws/2026-12.dev_2-data'"):
        _later(name="Protocol 2026-12.1", hosts={MAIN: "draws/2026-12.1"},
               parts=(dataclasses.replace(data, hosts={MAIN: "draws/2026-12.dev_2-data"}),))


def test_a_release_is_published_only_with_its_public_id_release_day_and_folders(monkeypatch):
    """The record of a release exists before publication (its board's configs read its pins), named by its dev id and
    naming no folder; the publish refuses it until its public id, release day and folders are set together."""
    with pytest.raises(publish.Refused, match="not published: it has no public id, no folders yet"):
        publish.Target.of(_later())
    with pytest.raises(publish.Refused, match="no public id, no release day, no folders yet"):
        publish.Target.of(_later(frozen=""))
    monkeypatch.setitem(PROTOCOLS, "2026-12.1", "2026-12.dev_2")
    with pytest.raises(publish.Refused, match="it has no release day yet"):
        publish.Target.of(_later(name="Protocol 2026-12.1", frozen="", hosts={MAIN: "draws/2026-12.1"}))
    target = publish.Target.of(_later(name="Protocol 2026-12.1", hosts={MAIN: "draws/2026-12.1"}))
    unhosted = dataclasses.replace(RELEASES["2026-12"].parts[0], dev="2026-12.dev_2", hosts={})
    published = _later(name="Protocol 2026-12.1", hosts={MAIN: "draws/2026-12.1"}, parts=(unhosted,))
    assert publish.Target.of(published).hosts == {MAIN: "draws/2026-12.1"}
    with pytest.raises(publish.Refused, match="Protocol 2026-12.1, data part is not published: it has no folders yet"):
        publish.Target.of(published, "data")                    # a part names its own folders, or it uploads nowhere
    assert target.hosts == {MAIN: "draws/2026-12.1"} and target.label == "Protocol 2026-12.1"
    assert publish.Target.of(RELEASES["2026-12"]).hosts == RELEASES["2026-12"].hosts


def test_no_render_belongs_to_two_releases():
    """release_of gives one release per render: a registry where two releases hold one manifest, share a dev id or
    key a release by anything but its tag is refused (the shipped registry is checked when srbf.releases loads)."""
    check_releases(RELEASES)
    check_releases({**RELEASES, "2026-12.dev_2": _later()})
    first = RELEASES["2026-12"]
    for sha in (first.manifest_sha256, first.parts[0].manifest_sha256):
        with pytest.raises(ValueError, match=f"manifest {sha[:8]} belongs to releases 2026-12 and 2026-12.dev_2"):
            check_releases({**RELEASES, "2026-12.dev_2": _later(manifest_sha256=sha)})
    with pytest.raises(ValueError, match="share the dev id 2026-12.dev_1"):
        same_dev = _later(tag="2026-12.dev_1", name="2026-12.dev_1", dev="2026-12.dev_1")
        check_releases({**RELEASES, "2026-12.dev_1": same_dev})
    with pytest.raises(ValueError, match="keyed as '2026-12.dev_3'"):
        check_releases({**RELEASES, "2026-12.dev_3": _later()})


def test_a_render_no_release_names_is_a_pre_release():
    assert release_of("0" * 64) is None and release_of(None) is None and release_of("") is None


def test_the_record_is_the_release_in_stable_bytes():
    data = release_record("2026-12")
    assert data == release_record("2026-12") and data.endswith(b"\n")
    record = json.loads(data)
    assert record["format"] == "srbf/release" and record["tag"] == "2026-12"
    assert record["manifest_sha256"] == RELEASES["2026-12"].manifest_sha256


def test_the_published_record_never_changes():
    """release.json of 2026-12 is hosted beside its draws and a release folder is never changed: its dev id, and its
    public id once it has one, live beside the record, never in it."""
    data = release_record("2026-12")
    assert hashlib.sha256(data).hexdigest() == "736bf4bd28d92a8a75a036ef624ac4186622fecfeca943a6436fcea3714df6a9"
    record = json.loads(data)
    assert record["format_version"] == 1 and record["name"] == "Release 2026-12"
    assert "protocol" not in record and "dev" not in record


def test_release_2026_12_is_dev_1_and_has_no_public_id_until_it_is_published(monkeypatch):
    release = RELEASES["2026-12"]
    assert release.dev == "2026-12.dev_1"
    monkeypatch.setattr(releases, "PROTOCOLS", {})
    assert release.protocol is None
    monkeypatch.setattr(releases, "PROTOCOLS", {"2026-12.1": "2026-12.dev_1"})     # the day it is published
    assert release.protocol == "2026-12.1" and public_protocol("2026-12.dev_1") == "2026-12.1"
    assert public_protocol("2026-12.dev_2") is None


def test_the_published_protocols_follow_the_scheme():
    check_protocols(PROTOCOLS)


@pytest.mark.parametrize("protocols, current, message", [
    ({"2026-12.1": "2026-12.dev_1"}, "2026-12.dev_1", None),
    ({"2026-12.1": "2026-12.dev_1", "2026-12.2": "2026-12.dev_4", "2027-01.1": "2027-01.dev_2"}, "2027-01.dev_3", None),
    ({"2026-12": "2026-12.dev_1"}, "2026-12.dev_1", "reads YYYY-MM.x"),
    ({"2026-12.0": "2026-12.dev_1"}, "2026-12.dev_1", "reads YYYY-MM.x"),
    ({"26-12.1": "2026-12.dev_1"}, "2026-12.dev_1", "reads YYYY-MM.x"),
    ({"2026-12.1": "2026-12.1"}, "2026-12.dev_1", "dev id reads"),
    ({"2027-01.1": "2026-12.dev_1"}, "2027-01.dev_1", "another month"),
    ({"2026-12.1": "2026-12.dev_2"}, "2026-12.dev_1", "newer than"),
    ({"2026-12.2": "2026-12.dev_1"}, "2026-12.dev_1", "count up from 1"),
    ({"2026-12.1": "2026-12.dev_3", "2026-12.2": "2026-12.dev_1"}, "2026-12.dev_3", "count up from 1"),
    ({"2026-12.1": "2026-12.dev_1", "2026-12.2": "2026-12.dev_1"}, "2026-12.dev_1", "two public protocol ids"),
])
def test_a_protocol_outside_the_scheme_is_refused(protocols, current, message):
    if message is None:
        check_protocols(protocols, current)
    else:
        with pytest.raises(ValueError, match=message):
            check_protocols(protocols, current)


def test_dev_ids_order_by_month_then_number():
    assert dev_key("2026-12.dev_2") < dev_key("2026-12.dev_10") < dev_key("2027-01.dev_1")
    for bad in ("2026-12.1", "2026-12.dev_0", "2026-12.dev1"):
        with pytest.raises(ValueError):
            dev_key(bad)


def test_a_release_without_a_dev_id_or_in_another_format_is_refused():
    base = RELEASES["2026-12"]
    with pytest.raises(ValueError, match="dev id reads"):
        dataclasses.replace(base, dev="2026-12.1")
    with pytest.raises(ValueError, match="format_version 2"):
        dataclasses.replace(base, format_version=2)


def test_a_release_whose_parts_or_types_do_not_add_up_is_refused():
    base = RELEASES["2026-12"]
    (data,) = base.parts
    with pytest.raises(ValueError, match="problem types count"):
        dataclasses.replace(base, problem_types={**base.problem_types, "measured": 0})
    with pytest.raises(ValueError, match="share a name"):
        dataclasses.replace(base, parts=(data, dataclasses.replace(data, manifest_sha256="1" * 64)))
    with pytest.raises(ValueError, match="share a manifest"):
        dataclasses.replace(base, parts=(dataclasses.replace(data, manifest_sha256=base.manifest_sha256),))
    with pytest.raises(ValueError, match="older than"):
        dataclasses.replace(base, parts=(dataclasses.replace(data, dev="2026-11.dev_9"),),
                            problem_types={})


def test_a_part_under_the_release_s_own_dev_id_or_a_later_one_is_accepted():
    """Release 2026-12's data part was drawn under the release's own rules, so it carries the release's dev id; a part
    rendered after a protocol change carries the later one. Only an older dev id is refused."""
    base = RELEASES["2026-12"]
    (data,) = base.parts
    assert data.dev == base.dev == "2026-12.dev_1"
    for dev in (base.dev, "2026-12.dev_2", "2027-01.dev_1"):
        release = dataclasses.replace(base, parts=(dataclasses.replace(data, dev=dev),))
        assert release.parts[0].dev == dev and release.total_problems == 14261


def _licensing():
    passed = {"cleared": {"license": "MIT (somebody)", "redistribute": "yes"},
              "members": {"license": "mixed", "redistribute": "yes, these members"},
              "noncommercial": {"license": "CC BY-NC 4.0", "redistribute": "yes, restricted repo"},
              "barred": {"license": "none", "redistribute": "no"}}
    return publish.Licensing(version="0.19.0", main_repo=MAIN, sa_repo=SA, restricted_repo=RESTRICTED, passed=passed,
                             shareable=("yes", "yes, these members"), sa_route=("yes, share-alike repo",),
                             restricted_route=("yes, restricted repo",), noticed_main=("old",),
                             sa_catalogs=frozenset({"oeis"}))


def test_draws_go_where_the_license_pass_sends_their_catalog():
    licensing = _licensing()
    assert licensing.route("cleared") == MAIN
    assert licensing.route("old") == MAIN                         # noticed before 2026-11, no license-pass row
    assert licensing.route("oeis") == SA
    assert licensing.route("noncommercial") == RESTRICTED
    for name in ("members", "barred", "unknown"):
        with pytest.raises(SystemExit, match="REFUSED"):
            licensing.route(name)


class _Tools:
    """symbolic-data's member check, over a catalog whose problems are {path: [problems routed elsewhere]}."""

    def __init__(self, found):
        self.found = found

    def member_violations(self, path, row, restricted):
        return list(self.found[path])


def test_a_catalog_cleared_member_by_member_goes_to_main_only_when_it_holds_the_cleared_members(tmp_path):
    licensing = dataclasses.replace(_licensing(), tools=_Tools({"split.npz": [], "unsplit.npz": ["q7: routed to restricted"]}))
    assert licensing.route("members", "split.npz") == MAIN
    with pytest.raises(SystemExit, match="not cleared for the main repository"):
        licensing.route("members", "unsplit.npz")
    with pytest.raises(SystemExit, match="no catalog file"):
        licensing.route("members")                                  # without the catalog file there is nothing to check


@pytest.fixture
def published_2099(monkeypatch):
    """The test release of the publish tests is published: public id 2099-01.1, folders draws/2099-01.1[-<part>]."""
    monkeypatch.setitem(PROTOCOLS, "2099-01.1", "2099-01.dev_1")


def _render(tmp_path, names=("cleared", "old", "oeis")):
    draws = tmp_path / "draws"
    catalogs = {}
    for k, name in enumerate(names):
        (draws / name).mkdir(parents=True)
        data = bytes([k]) * (100 + k)
        (draws / name / "repeat-1.npz").write_bytes(data)
        catalogs[name] = {"name": name, "problems": 2 + k, "version": 3, "source": f"{name}.yaml", "source_sha256": "0" * 64,
                          "files": {"1": {"path": f"{name}/repeat-1.npz", "bytes": len(data),
                                          "sha256": hashlib.sha256(data).hexdigest()}}}
    manifest = {"format": "frozen-draws", "catalogs": catalogs, "rendered_with": {"symbolic-data": "0.19.0"}}
    (draws / "manifest.json").write_text(json.dumps(manifest))
    attempts = tmp_path / "attempts.json"
    attempts.write_text('{"catalogs": {}}')
    release = Release(tag="2099-01.dev_1", name="Protocol 2099-01.1", dev="2099-01.dev_1", srbf="9.9.9",
                      frozen="2099-01-01", manifest_sha256=publish.sha256_file(draws / "manifest.json"),
                      attempts_sha256=publish.sha256_file(attempts), catalogs=len(names),
                      problems=sum(2 + k for k in range(len(names))), rendered_with={"symbolic-data": "0.19.0"},
                      hosts={MAIN: "draws/2099-01.1", SA: "draws/2099-01.1"})
    return draws, attempts, publish.Target.of(release)


@pytest.mark.usefixtures("published_2099")
def test_a_render_with_the_release_pins_plans_one_folder_per_repository(tmp_path, monkeypatch):
    draws, attempts, release = _render(tmp_path)
    monkeypatch.setitem(RELEASES, release.release.tag, release.release)   # release.json is made from the record
    manifest = publish.check_render(release, draws, attempts)
    items, routed = publish.plan(release, draws, attempts, manifest, _licensing())
    assert routed == {MAIN: ["cleared", "old"], SA: ["oeis"]}
    by_repo = {repo: {i.path: i for i in items if i.repo == repo} for repo in routed}
    for repo, files in by_repo.items():
        for name in ("manifest.json", "attempts.json", "release.json", "README.md", "NOTICE.md"):
            assert f"draws/2099-01.1/{name}" in files
        assert all(i.sha256 == hashlib.sha256(i.read()).hexdigest() and i.size == len(i.read()) for i in files.values())
    for name in ("manifest.json", "attempts.json", "release.json"):     # the same pins in every part
        assert by_repo[MAIN][f"draws/2099-01.1/{name}"].sha256 == by_repo[SA][f"draws/2099-01.1/{name}"].sha256
    pinned = ("manifest.json", "attempts.json", "release.json", "README.md", "NOTICE.md")
    assert set(by_repo[MAIN]) - {f"draws/2099-01.1/{n}" for n in pinned} \
        == {"draws/2099-01.1/cleared/repeat-1.npz", "draws/2099-01.1/old/repeat-1.npz"}
    readme_sa = by_repo[SA]["draws/2099-01.1/README.md"].read().decode()
    assert f"catalog: {SA}:oeis@3" in readme_sa and release.manifest_sha256 in readme_sa   # the catalog pinned, by repo
    assert "catalog: cleared@3" in by_repo[MAIN]["draws/2099-01.1/README.md"].read().decode()
    notice_main = by_repo[MAIN]["draws/2099-01.1/NOTICE.md"].read().decode()
    assert "| cleared | 2 | MIT (somebody) |" in notice_main and "| old | 3 | published before 2026-11" in notice_main


@pytest.mark.usefixtures("published_2099")
@pytest.mark.parametrize("damage", ["file", "extra", "attempts", "missing"])
def test_a_render_that_is_not_the_release_is_refused(tmp_path, damage):
    draws, attempts, release = _render(tmp_path)
    if damage == "file":
        (draws / "old" / "repeat-1.npz").write_bytes(b"\x09" * 101)       # same size, other bytes
    elif damage == "extra":
        (draws / "stray.npz").write_bytes(b"x")
    elif damage == "attempts":
        attempts.write_text('{"catalogs": {"x": 1}}')
    else:
        (draws / "cleared" / "repeat-1.npz").unlink()
    with pytest.raises(SystemExit, match="REFUSED"):
        publish.check_render(release, draws, attempts)


@pytest.mark.usefixtures("published_2099")
def test_a_route_the_release_does_not_name_is_refused(tmp_path):
    draws, attempts, release = _render(tmp_path)
    release = dataclasses.replace(release, hosts={MAIN: "draws/2099-01.1"})
    manifest = publish.check_render(release, draws, attempts)
    with pytest.raises(SystemExit, match="does not name"):
        publish.plan(release, draws, attempts, manifest, _licensing())


class _Info:
    def __init__(self, path, sha256):
        self.path, self.lfs, self.blob_id = path, type("Lfs", (), {"sha256": sha256})(), None


class _Hub:
    """get_paths_info of a hub that hosts ``hosted`` ((repository, path) -> sha256)."""

    def __init__(self, hosted):
        self.hosted = hosted

    def get_paths_info(self, repo, paths, repo_type):
        return [_Info(p, self.hosted[repo, p]) for p in paths if (repo, p) in self.hosted]


@pytest.mark.usefixtures("published_2099")
def test_a_publish_is_verified_file_by_file(tmp_path, monkeypatch, capsys):
    draws, attempts, release = _render(tmp_path)
    monkeypatch.setitem(RELEASES, release.release.tag, release.release)
    items, _ = publish.plan(release, draws, attempts, publish.check_render(release, draws, attempts), _licensing())
    complete = {(i.repo, i.path): i.sha256 for i in items}
    publish.verify(items, api=_Hub(complete))
    assert "all" in capsys.readouterr().out
    first, last = sorted(complete)[0], sorted(complete)[-1]
    for hosted in ({p: h for p, h in complete.items() if p != first}, {**complete, last: "0" * 64}):
        with pytest.raises(SystemExit, match="not published as planned"):
            publish.verify(items, api=_Hub(hosted))


@pytest.mark.usefixtures("published_2099")
def test_a_part_without_acceptance_publishes_its_own_record_and_no_attempts(tmp_path, monkeypatch):
    draws, _, target = _render(tmp_path)
    release = dataclasses.replace(target.release, manifest_sha256="1" * 64, parts=(Part(
        name="data", dev="2099-01.dev_2", rendered="2099-01-02", manifest_sha256=target.manifest_sha256,
        attempts_sha256=None, catalogs=target.catalogs, problems=target.problems, rendered_with=target.rendered_with,
        hosts={MAIN: "draws/2099-01.1-data", SA: "draws/2099-01.1-data"}),))
    monkeypatch.setitem(RELEASES, release.tag, release)
    part = publish.Target.of(release, "data")
    with pytest.raises(SystemExit, match="pass no --attempts"):
        publish.check_render(part, draws, tmp_path / "attempts.json")
    with pytest.raises(SystemExit, match="is not the manifest"):
        publish.check_render(publish.Target.of(release), draws, tmp_path / "attempts.json")
    with pytest.raises(SystemExit, match="no part"):
        publish.Target.of(release, "other")
    items, routed = publish.plan(part, draws, None, publish.check_render(part, draws, None), _licensing())
    paths = {(i.repo, i.path): i for i in items}
    assert routed == {MAIN: ["cleared", "old"], SA: ["oeis"]}
    for repo in (MAIN, SA):
        assert (repo, "draws/2099-01.1-data/attempts.json") not in paths
        assert paths[repo, "draws/2099-01.1-data/release.json"].read() == part_record(release.tag, "data")
        readme = paths[repo, "draws/2099-01.1-data/README.md"].read().decode()
        assert "data part" in readme and "no acceptance document" in readme and "draws/2099-01.1`" in readme


def _draws(root, catalogs):
    """A render at ``root`` of ``catalogs`` ({name: [(eq_id, problem_type), ...]}), with real files and hashes."""
    entries = {}
    for name, problems in catalogs.items():
        (root / name).mkdir(parents=True)
        meta = {"catalog": {"name": name}, "problems": [{"eq_id": e, "meta": {"problem_type": t}} for e, t in problems]}
        path = root / name / "repeat-1.npz"
        np.savez(path, _meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))
        entries[name] = {"problems": len(problems), "files": {"1": {"path": f"{name}/repeat-1.npz",
                                                                    "sha256": publish.sha256_file(path)}}}
    (root / "manifest.json").write_text(json.dumps({"catalogs": entries}))
    return publish.sha256_file(root / "manifest.json")


def _two_renders(tmp_path, *, data=None):
    formula = {"f1": [("a", "synthetic"), ("b", "scientific")], "f2": [("c", "handcrafted")]}
    data = data if data is not None else {"d1": [("m", "measured"), ("s", "scientific")]}
    first = _draws(tmp_path / "formula", formula)
    second = _draws(tmp_path / "data", data)
    release = Release(tag="2099-01.dev_1", name="2099-01.dev_1", dev="2099-01.dev_1", srbf="9.9.9", frozen="2099-01-01",
                      manifest_sha256=first, attempts_sha256="0" * 64, catalogs=2, problems=3, parts=(Part(
                          name="data", dev="2099-01.dev_2", rendered="2099-01-02", manifest_sha256=second,
                          attempts_sha256=None, catalogs=1, problems=2),),
                      problem_types={"synthetic": 1, "scientific": 2, "handcrafted": 1, "measured": 1})
    return release, tmp_path / "formula", tmp_path / "data"


def test_the_completeness_check_passes_only_with_every_render_and_type(tmp_path, capsys):
    release, formula, data = _two_renders(tmp_path)
    assert complete.check(release, [formula, data]) == []
    gaps = complete.check(release, [formula])                     # the formula render alone, as first published
    assert any("part data" in g and "not among the renders" in g for g in gaps)
    assert any(g.startswith("type measured: the release records 1 problems, the renders draw 0") for g in gaps)
    assert "<- gap" in capsys.readouterr().out
    assert any("same render" in g for g in complete.check(release, [formula, data, formula]))


@pytest.mark.parametrize("damage", ["twice", "type", "file", "placeholder"])
def test_the_completeness_check_fails_on_a_damaged_render(tmp_path, damage):
    if damage == "twice":                                          # a problem drawn in both renders
        release, formula, data = _two_renders(tmp_path, data={"f1": [("a", "synthetic")], "d1": [("m", "measured")]})
        release = dataclasses.replace(release, problem_types={"synthetic": 2, "scientific": 1, "handcrafted": 1, "measured": 1})
        match = "drawn more than once"
    elif damage == "type":                                         # the right count, one problem of another type
        release, formula, data = _two_renders(tmp_path, data={"d1": [("m", "synthetic"), ("s", "scientific")]})
        match = "type measured"
    else:
        release, formula, data = _two_renders(tmp_path)
        manifest = json.loads((data / "manifest.json").read_text())
        if damage == "file":
            (data / "d1" / "repeat-1.npz").write_bytes(b"x")
            match = "differs from the manifest"
        else:
            manifest["catalogs"]["d1"]["placeholders"] = {"1": 1}
            (data / "manifest.json").write_text(json.dumps(manifest))
            release = dataclasses.replace(release, parts=(dataclasses.replace(
                release.parts[0], manifest_sha256=publish.sha256_file(data / "manifest.json")),))
            match = "placeholders"
    assert any(match in g for g in complete.check(release, [formula, data]))


def test_the_completeness_check_exits_1_on_a_gap(tmp_path, monkeypatch):
    release, formula, data = _two_renders(tmp_path)
    monkeypatch.setitem(RELEASES, release.tag, release)
    assert complete.main(["--release", release.tag, str(formula), str(data)]) == 0
    assert complete.main(["--release", release.tag, str(formula)]) == 1


# ---- a run reads the draws of the protocol it records ---------------------------------------------------------------
def test_draws_of_another_protocols_release_are_refused(monkeypatch):
    release = RELEASES["2026-12"]
    renders = [release.manifest_sha256, *(part.manifest_sha256 for part in release.parts)]
    monkeypatch.setattr(releases, "PROTOCOL_DEV", release.dev)
    for manifest in [*renders, "0" * 64, None]:                         # its own, one no release names, none
        check_draws_protocol(manifest)
    monkeypatch.setattr(releases, "PROTOCOL_DEV", "2026-12.dev_9")
    for manifest in renders:
        with pytest.raises(OtherRelease, match=f"{manifest[:8]}.*Release 2026-12, protocol 2026-12.dev_1.*dev_9"):
            check_draws_protocol(manifest)
    check_draws_protocol("0" * 64)
    # a part rendered under a later protocol makes the release's draws that protocol's too
    later = dataclasses.replace(release, parts=(dataclasses.replace(release.parts[0], dev="2026-12.dev_9"),))
    monkeypatch.setitem(RELEASES, "2026-12", later)
    for manifest in renders:
        check_draws_protocol(manifest)


def test_srbf_run_refuses_them_before_it_loads_the_method(tmp_path, monkeypatch, capsys):
    from srbf import config as run_config
    from srbf.__main__ import main
    from srbf.core import EvaluationResult, EvaluationSample
    from srbf.data_sources import CatalogSource

    manifest, points, built = RELEASES["2026-12"].manifest_sha256, np.zeros((2, 1)), []

    class Source:
        def __iter__(self):
            yield EvaluationSample(x_support=points, y_support=points, x_validation=points, y_validation=points,
                                   metadata={"eval_row_index": 0, "draws_sha256": "d"})

        def size_hint(self):
            return 1

        def draws_identity(self):
            return {"path": "/d.npz", "size": 1, "sha256": "d", "manifest_sha256": manifest}

        draws_identities, check_resume = CatalogSource.draws_identities, CatalogSource.check_resume

    class Adapter:
        def evaluate_sample(self, sample):
            return EvaluationResult({**sample.clone_metadata(), "prediction_success": True})

    monkeypatch.setattr(run_config, "build_catalog_source", lambda *args, **kwargs: Source())
    monkeypatch.setattr(run_config, "build_model_adapter", lambda config: built.append(1) or Adapter())
    out = tmp_path / "r.pkl"
    config = tmp_path / "config.yaml"
    config.write_text(f"run:\n  data_source: {{catalog: toy}}\n  model_adapter: {{type: fake}}\n"
                      f"  runner: {{output: '{out}', candidates: false}}\n")
    monkeypatch.setattr(releases, "PROTOCOL_DEV", "2026-12.dev_9")
    with pytest.raises(SystemExit) as refused:
        main(["run", "-c", str(config)])
    assert str(refused.value).startswith("run: the config's draws (manifest 9f144ad7) are those of Release 2026-12")
    assert "--allow-other-release" in str(refused.value) and not built and not out.exists()
    with pytest.raises(SystemExit) as status:                                    # looking at progress asks nothing
        main(["status", "-c", str(config)])
    assert status.value.code == 1 and "not started" in capsys.readouterr().out
    main(["run", "-c", str(config), "--allow-other-release"])
    assert built and out.exists()
