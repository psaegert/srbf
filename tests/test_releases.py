"""A release names one render of frozen draws by its pins, beside the render (never inside it), and the publish
routes each catalog's draws to the repository its license allows, checking every pin and file on the way."""
from __future__ import annotations

import dataclasses
import datetime
import hashlib
import importlib.util
import json
import os
import re
import sys

import pytest

from srbf.releases import PROTOCOL_DEV, RELEASES, Release, dev_key, release_of, release_record

_HERE = os.path.join(os.path.dirname(__file__), "..", "scripts")
sys.path.insert(0, _HERE)
_SPEC = importlib.util.spec_from_file_location("publish_frozen_draws", os.path.join(_HERE, "publish_frozen_draws.py"))
publish = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = publish          # its dataclasses look their module up by name
_SPEC.loader.exec_module(publish)

MAIN, SA, RESTRICTED = "me/assets", "me/assets-sa", "me/assets-restricted"


def test_every_release_is_pinned_and_hosted():
    for tag, release in RELEASES.items():
        assert release.tag == tag
        # the first release kept the name it was published with; from format_version 2 the name is the protocol's
        assert release.name == (f"Release {tag}" if release.format_version == 1 else release.title)
        for pin in (release.manifest_sha256, release.attempts_sha256):
            assert len(pin) == 64 and int(pin, 16) >= 0
        assert release.hosts and all(folder.endswith(tag) for folder in release.hosts.values())
        assert release_of(release.manifest_sha256) is release


def test_the_tag_is_the_month_of_the_release_day():
    """A release is named on the day it goes public: a slip into the next month renames it (2026-12 -> 2027-01)."""
    for tag, release in RELEASES.items():
        day = datetime.date.fromisoformat(release.frozen)
        assert re.fullmatch(r"\d{4}-\d{2}b?", tag), tag                 # a second release in one month: 2026-12b
        assert tag[:7] == f"{day:%Y-%m}", f"{tag} was released on {release.frozen}: set the tag to that month"


def test_a_render_no_release_names_is_a_pre_release():
    assert release_of("0" * 64) is None and release_of(None) is None and release_of("") is None


def test_the_record_is_the_release_in_stable_bytes():
    data = release_record("2026-12")
    assert data == release_record("2026-12") and data.endswith(b"\n")
    record = json.loads(data)
    assert record["format"] == "srbf/release" and record["tag"] == "2026-12"
    assert record["manifest_sha256"] == RELEASES["2026-12"].manifest_sha256


def test_the_published_record_never_changes():
    """release.json of 2026-12 is hosted beside its draws and a release folder is never changed: the protocol id that
    came later lives beside the record, never in it."""
    data = release_record("2026-12")
    assert hashlib.sha256(data).hexdigest() == "736bf4bd28d92a8a75a036ef624ac4186622fecfeca943a6436fcea3714df6a9"
    record = json.loads(data)
    assert record["format_version"] == 1 and record["name"] == "Release 2026-12"
    assert "protocol" not in record and "dev" not in record


def test_the_first_release_is_protocol_2026_12_1():
    release = RELEASES["2026-12"]
    assert (release.protocol, release.dev, release.title) == ("2026-12.1", "2026-12.dev_1", "Protocol 2026-12.1")


def test_protocol_ids_follow_the_dev_ids():
    """Each published protocol pins one dev id of its own month; within a month the public numbers count up from 1 in
    the order of the devs they pin; no release pins a dev newer than this srbf's."""
    by_month: dict[str, list[Release]] = {}
    for release in RELEASES.values():
        month = release.protocol.split(".")[0]
        assert dev_key(release.dev)[0] == month
        assert dev_key(release.dev) <= dev_key(PROTOCOL_DEV), f"{release.tag} pins {release.dev}, newer than {PROTOCOL_DEV}"
        by_month.setdefault(month, []).append(release)
    for month, releases in by_month.items():
        releases.sort(key=lambda r: dev_key(r.dev))
        assert [int(r.protocol.split(".")[1]) for r in releases] == list(range(1, len(releases) + 1)), month
        assert len({r.dev for r in releases}) == len(releases), f"{month}: two public ids pin one dev"


def test_a_new_record_carries_its_protocol(monkeypatch):
    base = dataclasses.asdict(RELEASES["2026-12"])
    later = Release(**{**base, "tag": "2027-01", "name": "Protocol 2027-01.1", "protocol": "2027-01.1",
                       "dev": "2027-01.dev_3", "frozen": "2027-01-20", "format_version": 2})
    monkeypatch.setitem(RELEASES, "2027-01", later)
    record = json.loads(release_record("2027-01"))
    assert record["format_version"] == 2
    assert (record["name"], record["protocol"], record["dev"]) == ("Protocol 2027-01.1", "2027-01.1", "2027-01.dev_3")


@pytest.mark.parametrize("change, message", [
    ({"name": "Release 2027-01"}, "is named"),
    ({"dev": "2026-12.dev_9"}, "another month"),
    ({"protocol": "27-01.1"}, "protocol reads"),
    ({"dev": "2027-01.dev_0"}, "protocol reads"),
    ({"format_version": 3}, "format_version"),
])
def test_a_malformed_protocol_id_is_refused(change, message):
    base = {**dataclasses.asdict(RELEASES["2026-12"]), "tag": "2027-01", "name": "Protocol 2027-01.1",
            "protocol": "2027-01.1", "dev": "2027-01.dev_1", "format_version": 2}
    with pytest.raises(ValueError, match=message):
        Release(**{**base, **change})


def test_dev_ids_order_by_month_then_number():
    assert dev_key("2026-12.dev_2") < dev_key("2026-12.dev_10") < dev_key("2027-01.dev_1")
    with pytest.raises(ValueError):
        dev_key("2026-12.1")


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
    release = Release(tag="2099-01", name="Protocol 2099-01.1", protocol="2099-01.1", dev="2099-01.dev_1",
                      srbf="9.9.9", frozen="2099-01-01",
                      manifest_sha256=publish.sha256_file(draws / "manifest.json"),
                      attempts_sha256=publish.sha256_file(attempts), catalogs=len(names),
                      problems=sum(2 + k for k in range(len(names))), rendered_with={"symbolic-data": "0.19.0"},
                      hosts={MAIN: "draws/2099-01", SA: "draws/2099-01"})
    return draws, attempts, release


def test_a_render_with_the_release_pins_plans_one_folder_per_repository(tmp_path, monkeypatch):
    draws, attempts, release = _render(tmp_path)
    monkeypatch.setitem(RELEASES, release.tag, release)             # release.json is made from the record
    manifest = publish.check_render(release, draws, attempts)
    items, routed = publish.plan(release, draws, attempts, manifest, _licensing())
    assert routed == {MAIN: ["cleared", "old"], SA: ["oeis"]}
    by_repo = {repo: {i.path: i for i in items if i.repo == repo} for repo in routed}
    for repo, files in by_repo.items():
        for name in ("manifest.json", "attempts.json", "release.json", "README.md", "NOTICE.md"):
            assert f"draws/2099-01/{name}" in files
        assert all(i.sha256 == hashlib.sha256(i.read()).hexdigest() and i.size == len(i.read()) for i in files.values())
    for name in ("manifest.json", "attempts.json", "release.json"):     # the same pins in every part
        assert by_repo[MAIN][f"draws/2099-01/{name}"].sha256 == by_repo[SA][f"draws/2099-01/{name}"].sha256
    assert set(by_repo[MAIN]) - {f"draws/2099-01/{n}" for n in ("manifest.json", "attempts.json", "release.json",
                                                                "README.md", "NOTICE.md")} \
        == {"draws/2099-01/cleared/repeat-1.npz", "draws/2099-01/old/repeat-1.npz"}
    readme_sa = by_repo[SA]["draws/2099-01/README.md"].read().decode()
    assert f"catalog: {SA}:oeis@3" in readme_sa and release.manifest_sha256 in readme_sa   # the catalog pinned, by repo
    assert "catalog: cleared@3" in by_repo[MAIN]["draws/2099-01/README.md"].read().decode()
    notice_main = by_repo[MAIN]["draws/2099-01/NOTICE.md"].read().decode()
    assert "| cleared | 2 | MIT (somebody) |" in notice_main and "| old | 3 | published before 2026-11" in notice_main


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


def test_a_route_the_release_does_not_name_is_refused(tmp_path):
    draws, attempts, release = _render(tmp_path)
    release = dataclasses.replace(release, hosts={MAIN: "draws/2099-01"})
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


def test_a_publish_is_verified_file_by_file(tmp_path, monkeypatch, capsys):
    draws, attempts, release = _render(tmp_path)
    monkeypatch.setitem(RELEASES, release.tag, release)
    items, _ = publish.plan(release, draws, attempts, publish.check_render(release, draws, attempts), _licensing())
    complete = {(i.repo, i.path): i.sha256 for i in items}
    publish.verify(items, api=_Hub(complete))
    assert "all" in capsys.readouterr().out
    first, last = sorted(complete)[0], sorted(complete)[-1]
    for hosted in ({p: h for p, h in complete.items() if p != first}, {**complete, last: "0" * 64}):
        with pytest.raises(SystemExit, match="not published as planned"):
            publish.verify(items, api=_Hub(hosted))
