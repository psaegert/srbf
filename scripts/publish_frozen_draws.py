"""Publish a release's frozen draws to Hugging Face: each catalog's draws in the repository that hosts the catalog.

    python scripts/publish_frozen_draws.py --release 2026-12 [--part NAME] --draws DIR [--attempts FILE]
        --symbolic-data CHECKOUT [--data-catalogs BUILD] [--listing FILE] [--offline] [--execute]

``DIR`` is the render (``manifest.json`` and ``<catalog>/repeat-<r>.npz``), ``FILE`` the acceptance document it was
rendered from (a part rendered without one takes none), ``CHECKOUT`` a symbolic-data checkout at the version that
rendered it (its catalogs and license pass decide where each catalog's draws may go), ``BUILD`` the folder of the
built data catalogs (symbolic-data's ``build/data-catalogs``), which are hosted on Hugging Face only and are not in the
checkout. ``--part`` publishes one of the release's parts (:class:`srbf.releases.Part`) instead of its first render.
Without ``--execute`` nothing is uploaded: the run checks everything and prints what lands where, with sizes and
SHA-256.

Checks, every one of which refuses the publish:

* the manifest and the acceptance document have the release's SHA-256 (``srbf.releases``), the manifest the release's
  catalog and problem counts and the versions it was rendered with, and the checkout is that symbolic-data version;
* every draws file has the size and SHA-256 the manifest records, and the render holds no other file;
* every catalog's source in the checkout has the SHA-256 the manifest records;
* every catalog routes to a repository the release names, by the same license pass that routed the catalogs: the
  share-alike catalogs (``assets_sa``) to the share-alike repository, those the license pass routes to the restricted
  repository there, the others to the main repository when the license pass clears them for it or they are among its
  catalogs noticed before 2026-11; a catalog cleared member by member goes to the main repository only when it holds
  the members cleared for it and no other (symbolic-data's own member check), else it is refused; a restricted
  catalog's every problem carries its terms and statement;
* the notices: the checkout's ``THIRD_PARTY_NOTICES.md`` is current and holds a copyright entry for every catalog whose
  draws go to the main repository and need one, the share-alike ``LICENSE`` names every share-alike catalog, and
  (unless ``--offline``) the hosted notices and license texts are the checkout's.

Each repository's folder gets ``manifest.json``, ``attempts.json`` (when the render has one) and ``release.json`` (the
release record, or a part's record; the same bytes everywhere, so every download checks against the same pins), a
``README.md`` on how to use the draws and a ``NOTICE.md`` naming
each catalog's license, and the draws of the catalogs it hosts. A published release folder is never changed: files
already hosted must have the same bytes, and only missing files are uploaded. ``--verify`` checks a publish afterwards,
read-only: every planned file is hosted with the same bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from srbf.releases import MONTH_TAGGED, RELEASES, Release, part_record, release_record

MANIFEST = "manifest.json"
ATTEMPTS = "attempts.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha1(data: bytes) -> str:
    """The id Git (and the Hub, for a file not stored in LFS) gives a file's bytes."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class Refused(SystemExit):
    def __init__(self, message: str) -> None:
        super().__init__(f"REFUSED: {message}")


@dataclass(frozen=True)
class Licensing:
    """What symbolic-data's publish tools say about where a catalog may be published."""
    version: str
    main_repo: str
    sa_repo: str
    restricted_repo: str
    passed: dict[str, dict]                 # the license pass: catalog -> row
    shareable: tuple[str, ...]              # the main repository's routes
    sa_route: tuple[str, ...]
    restricted_route: tuple[str, ...]
    noticed_main: tuple[str, ...]           # main-repository catalogs noticed before 2026-11 (no license-pass row)
    sa_catalogs: frozenset[str]             # the share-alike catalogs (assets_sa)
    tools: Any = None                       # the main publish tool's module (notices), absent in tests

    def route(self, name: str, source: Path | None = None) -> str:
        row = self.passed.get(name)
        redistribute = None if row is None else row.get("redistribute")
        if name in self.sa_catalogs or redistribute in self.sa_route:
            return self.sa_repo
        if redistribute in self.restricted_route:
            return self.restricted_repo
        if redistribute in self.shareable:
            if redistribute != "yes":
                # a catalog cleared member by member was split at its build: the catalog for the main repository holds
                # the cleared members, its -restricted and -share-alike catalogs the others (symbolic-data's check)
                found = (["no catalog file or no member check to read it with"]
                         if source is None or self.tools is None or not hasattr(self.tools, "member_violations")
                         else self.tools.member_violations(str(source), row, False))
                if found:
                    raise Refused(f"{name}: the license pass clears it member by member ({redistribute!r}) and the "
                                  f"catalog holds problems not cleared for the main repository: {found[:3]}")
            return self.main_repo
        if row is None and name in self.noticed_main:
            return self.main_repo
        raise Refused(f"{name}: the license pass does not clear it for any repository "
                      f"({'no row' if row is None else repr(redistribute)})")

    def license_of(self, name: str) -> str:
        if name in self.sa_catalogs and name not in self.passed:
            return "CC BY-SA 4.0 (see LICENSE at the root of this repository: the legal code and the derivation statement)"
        row = self.passed.get(name)
        if row is None:
            return "published before 2026-11: see THIRD_PARTY_NOTICES.md at the root of this repository"
        return " ".join(str(row.get("license", "")).split())


def load_licensing(checkout: Path) -> Licensing:
    tools = checkout / "tools"
    if not (tools / "publish_catalogs.py").is_file():
        raise Refused(f"{checkout} is not a symbolic-data checkout (no tools/publish_catalogs.py)")
    with (checkout / "pyproject.toml").open("rb") as handle:
        version = tomllib.load(handle)["project"]["version"]
    sys.path.insert(0, str(tools))
    try:
        main = importlib.import_module("publish_catalogs")
        sa = importlib.import_module("publish_catalogs_sa")
        restricted = importlib.import_module("publish_catalogs_restricted")
    finally:
        sys.path.remove(str(tools))
    return Licensing(
        version=str(version), main_repo=main.REPO, sa_repo=sa.REPO, restricted_repo=restricted.REPO,
        passed=main.license_pass(), shareable=tuple(main.SHAREABLE), sa_route=tuple(sa.ROUTE),
        restricted_route=tuple(restricted.ROUTE), noticed_main=tuple(main.NOTICED_BEFORE_2026_11),
        sa_catalogs=frozenset(sa.CATALOGS) | frozenset(sa.NOTICED_BEFORE_2026_11), tools=main)


@dataclass(frozen=True)
class Item:
    repo: str
    path: str                 # path in the repository
    size: int
    sha256: str
    local: Path | None        # a file on disk, or
    data: bytes | None        # bytes made here (release.json, README.md, NOTICE.md)

    def read(self) -> bytes:
        return self.data if self.data is not None else self.local.read_bytes()  # type: ignore[union-attr]


@dataclass(frozen=True)
class Target:
    """What one publish puts up: a release's first render, or one of its parts."""
    release: Release
    part: str | None
    label: str                # how the folder's README and notices name it
    manifest_sha256: str
    attempts_sha256: str | None
    catalogs: int
    problems: int
    rendered_with: dict[str, str]
    hosts: dict[str, str]

    @property
    def record(self) -> bytes:
        """release.json in every folder: the release record, or the part's record."""
        if self.part is None:
            return release_record(self.release.tag)
        return part_record(self.release.tag, self.part)

    @classmethod
    def of(cls, release: Release, part: str | None = None) -> "Target":
        found = None if part is None else next((p for p in release.parts if p.name == part), None)
        if part is not None and found is None:
            raise Refused(f"{release.name} has no part {part!r} (parts: {[p.name for p in release.parts]})")
        hosts = release.hosts if found is None else found.hosts      # a part is uploaded to its own folders
        missing = [what for what, has in (("public id", release.tag in MONTH_TAGGED or release.protocol),
                                          ("release day", release.frozen), ("folders", hosts)) if not has]
        if missing:
            label = release.name if part is None else f"{release.name}, {part} part"
            raise Refused(f"{label} is not published: it has no {', no '.join(missing)} yet (srbf.releases); "
                          f"its draws are uploaded at publication")
        if found is None:
            return cls(release, None, release.name, release.manifest_sha256, release.attempts_sha256, release.catalogs,
                       release.problems, release.rendered_with, release.hosts)
        return cls(release, part, f"{release.name}, {part} part", found.manifest_sha256, found.attempts_sha256,
                   found.catalogs, found.problems, found.rendered_with, found.hosts)


def check_render(target: Target, draws: Path, attempts: Path | None) -> dict[str, Any]:
    manifest_path = draws / MANIFEST
    if sha256_file(manifest_path) != target.manifest_sha256:
        raise Refused(f"{manifest_path} is not the manifest of {target.label} ({target.manifest_sha256[:12]})")
    if target.attempts_sha256 is None:
        if attempts is not None:
            raise Refused(f"{target.label} was rendered without an acceptance document; pass no --attempts")
    elif attempts is None or sha256_file(attempts) != target.attempts_sha256:
        raise Refused(f"{attempts} is not the acceptance document of {target.label} ({target.attempts_sha256[:12]})")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    catalogs = manifest["catalogs"]
    problems = sum(int(entry["problems"]) for entry in catalogs.values())
    if (len(catalogs), problems) != (target.catalogs, target.problems):
        raise Refused(f"the manifest holds {len(catalogs)} catalogs and {problems} problems, {target.label} "
                      f"{target.catalogs} and {target.problems}")
    if manifest.get("rendered_with") != target.rendered_with:
        raise Refused(f"rendered with {manifest.get('rendered_with')}, {target.label} records {target.rendered_with}")
    listed = {MANIFEST}
    for name, entry in sorted(catalogs.items()):
        for info in entry["files"].values():
            path = draws / info["path"]
            listed.add(info["path"])
            if not path.is_file():
                raise Refused(f"{name}: {path} is missing")
            if path.stat().st_size != int(info["bytes"]) or sha256_file(path) != info["sha256"]:
                raise Refused(f"{name}: {path} differs from the manifest")
    present = {p.relative_to(draws).as_posix() for p in draws.rglob("*") if p.is_file()}
    if present - listed:
        raise Refused(f"the render holds files its manifest does not list: {sorted(present - listed)[:5]}")
    return manifest


def check_sources(manifest: dict[str, Any], checkout: Path, licensing: Licensing,
                  data_catalogs: Path | None = None) -> dict[str, Path]:
    """Every catalog's source file, in the checkout or among the built data catalogs, with the SHA-256 the manifest
    records; returns them by catalog."""
    sources = {}
    for name, entry in sorted(manifest["catalogs"].items()):
        folder = "assets_sa" if name in licensing.sa_catalogs else "assets"
        candidates = [checkout / folder / "catalogs" / entry["source"]]
        if data_catalogs is not None:
            candidates += [data_catalogs / entry["source"], data_catalogs / "data" / entry["source"]]
        source = next((c for c in candidates if c.is_file()), None)
        if source is None:
            raise Refused(f"{name}: {entry['source']} is not in the checkout"
                          + ("" if data_catalogs is None else f" or in {data_catalogs}"))
        if sha256_file(source) != entry["source_sha256"]:
            raise Refused(f"{name}: {source} is not the catalog the draws were rendered from")
        sources[name] = source
    return sources


def check_restricted_terms(routed: dict[str, list[str]], sources: dict[str, Path], licensing: Licensing) -> list[str]:
    """Every problem of a catalog whose draws go to the restricted repository carries its terms and statement, as
    symbolic-data's catalog publish requires of the catalog itself."""
    names = routed.get(licensing.restricted_repo, [])
    if not names:
        return []
    if licensing.tools is None or not hasattr(licensing.tools, "member_violations"):
        raise Refused("the restricted draws need symbolic-data's member check (tools/publish_catalogs.py)")
    found = {n: v for n in names for v in [licensing.tools.member_violations(str(sources[n]), licensing.passed.get(n), True)] if v}
    if found:
        raise Refused(f"restricted catalogs without terms and statement on every problem: {sorted(found)[:5]}")
    return [f"{licensing.restricted_repo}: every problem of the {len(names)} catalogs carries its terms and statement"]


def check_notices(checkout: Path, licensing: Licensing, routed: dict[str, list[str]], *, offline: bool) -> list[str]:
    """The notices that go with the draws are current and cover them; returns what was checked, for the listing."""
    done = []
    tools = licensing.tools
    main_names = routed.get(licensing.main_repo, [])
    sa_names = routed.get(licensing.sa_repo, [])
    card = checkout / "assets" / "hf_card" / "THIRD_PARTY_NOTICES.md"
    text = card.read_text(encoding="utf-8")
    if tools.notices(text) != text:
        raise Refused(f"{card} is stale: run python tools/publish_catalogs.py --notices in symbolic-data and "
                      f"publish its card first")
    missing = tools.without_copyright(main_names)
    if missing:
        raise Refused(f"no copyright entry for {missing} (symbolic-data tools/catalog_build/tags/copyrights.json)")
    unlisted = sorted(set(main_names) & set(licensing.noticed_main) - tools.hand_noticed(text))
    if unlisted:
        raise Refused(f"{unlisted} are noticed before 2026-11 but missing from the notices' hand-written table")
    done.append(f"{licensing.main_repo}: THIRD_PARTY_NOTICES.md is current and covers the {len(main_names)} catalogs")
    sa_license = checkout / "assets_sa" / "LICENSE"
    statement = sa_license.read_text(encoding="utf-8")
    unnamed = [name for name in sa_names if name not in statement]
    if unnamed:
        raise Refused(f"assets_sa/LICENSE does not name {unnamed}")
    done.append(f"{licensing.sa_repo}: LICENSE names the {len(sa_names)} share-alike catalogs")
    if offline:
        done.append("hosted notices and catalogs not compared (--offline)")
        return done
    from huggingface_hub import hf_hub_download

    hosted = {
        licensing.main_repo: [("THIRD_PARTY_NOTICES.md", card)]
        + [(f"LICENSES/{lic}.txt", checkout / "assets" / "hf_card" / "LICENSES" / f"{lic}.txt")
           for lic in tools.NOTICE_LICENSES],
        licensing.sa_repo: [("LICENSE", sa_license)],
    }
    problems = []
    for repo, files in hosted.items():
        if not routed.get(repo):
            continue
        for path_in_repo, local in files:
            try:
                remote = Path(hf_hub_download(repo_id=repo, repo_type="dataset", filename=path_in_repo)).read_bytes()
            except Exception:  # noqa: BLE001 - not hosted
                remote = None
            if remote is None:
                problems.append(f"{repo}/{path_in_repo} is not hosted")
            elif remote != local.read_bytes():
                problems.append(f"{repo}/{path_in_repo} differs from the checkout's {local.relative_to(checkout)}")
    if problems:
        raise Refused("the notices that go with the draws are not published; publish the catalogs' cards with "
                      "symbolic-data's tools first:\n  " + "\n  ".join(problems))
    done.append("the hosted notices and license texts are the checkout's")
    return done


def check_hosted_catalogs(manifest: dict[str, Any], routed: dict[str, list[str]]) -> str:
    """Every catalog is hosted, in the repository its draws go to, at the version the draws were rendered from and
    with the same bytes: a run resolves its catalog by name there, and the draws are found by that file's SHA-256."""
    from huggingface_hub import hf_hub_download

    problems = []
    for repo, names in sorted(routed.items()):
        hosted = json.loads(Path(hf_hub_download(repo_id=repo, repo_type="dataset", filename=MANIFEST)).read_text())
        hosted = hosted.get("catalogs", hosted)
        for name in names:
            entry = manifest["catalogs"][name]
            version = (hosted.get(name) or {}).get("versions", {}).get(str(entry["version"]))
            sha = (version or {}).get("sha256", {}).get(entry["source"]) if isinstance(version, dict) else None
            if sha != entry["source_sha256"]:
                state = ("not hosted" if name not in hosted else f"not hosted at version {entry['version']}"
                         if version is None else f"hosted at version {entry['version']} with other bytes")
                problems.append(f"{repo}: {name} {state}")
    if problems:
        raise Refused(f"{len(problems)} of the catalogs are not hosted as the draws were rendered from them; publish "
                      "symbolic-data's catalogs first (tools/publish_catalogs.py, _sa, _restricted):\n  "
                      + "\n  ".join(problems))
    return "every catalog is hosted at the version and with the bytes the draws were rendered from"


def readme(target: Target, repo: str, folder: str, names: list[str], problems: int, others: dict[str, int],
           example: str) -> bytes:
    release = target.release
    pins = f"- `manifest.json`: SHA-256 `{target.manifest_sha256}`\n"
    if target.attempts_sha256 is not None:
        pins += f"- `attempts.json`: SHA-256 `{target.attempts_sha256}`\n"
    same = "`manifest.json`, `attempts.json` and `release.json` are" if target.attempts_sha256 else \
        "`manifest.json` and `release.json` are"
    elsewhere = "".join(f"- {count} catalogs in [`{other}`](https://huggingface.co/datasets/{other}), folder `{folder}`\n"
                        for other, count in sorted(others.items()))
    downloads = "".join(f'hf download {r} --repo-type dataset --include "{folder}/*" --local-dir srbf-data\n'
                        for r in sorted([repo, *others]))
    if target.part is None:
        what = f"""The frozen draws of srbf's {release.name} (srbf {release.srbf}): for every problem of its {target.catalogs} catalogs
({target.problems:,} problems), the one draw every method is evaluated on. A draw holds 512 fitting and 512 held-out
points, the values the benchmark's authors draw anew in every run, and one standard normal noise vector per side.
Each draw is the first of a fixed, seeded sequence of attempts from which the problem's own formula can be recovered
(the acceptance document `attempts.json` records every attempt)."""
    else:
        what = f"""The frozen draws of the {target.part} part of srbf's {release.name}: for every problem of its {target.catalogs} catalogs
({target.problems:,} problems: data catalogs, problems stored with their data and problems with pinned points), the
one draw every method is evaluated on. A draw of a data problem holds at most 512 fitting and 512 held-out rows,
split as its catalog records (each problem's `meta` names the split it follows); a problem without held-out rows is
scored on its fitting rows. Data are not noised. These problems are not
checked by the acceptance (a problem's draw is attempt 1), so the part has no acceptance document. The release's
formula problems are in its first render, folder `{release.folder}`; the two renders together hold the release's
{release.total_problems:,} problems."""
    text = f"""# {target.label}: frozen draws

{what} The draws were rendered by symbolic-data {target.rendered_with.get("symbolic-data")} with SimpliPy
{target.rendered_with.get("simplipy")}.

This folder holds the draws of the {len(names)} catalogs ({problems:,} problems) this repository hosts. The draws of
the other catalogs carry other licenses and are in their own repositories:

{elsewhere}
Download every part into the same folder to get the whole render; {same} the same in every part. The render is pinned
by

{pins}
## Use

```bash
{downloads}```

```yaml
data_source:
  catalog: {example}
  sampling: {{n_support: 512, n_validation: 512, noise: 0.0}}
  draws:
    root: srbf-data/{folder}
    manifest_sha256: {target.manifest_sha256}
```

Name each catalog at the version the draws were rendered from (`catalogs.<name>.version` in `manifest.json`): srbf
finds a catalog's draws by the SHA-256 of the catalog file the run resolves, so a later version of the catalog has no
draws in this release. srbf checks every draws file against the manifest and records the manifest's SHA-256 in every
result, which names the release.

## License

The draws of a catalog are derived from that catalog and are released under its license; `NOTICE.md` names the
license of each catalog in this folder, and the notices and license texts are at the root of this repository.
"""
    return text.encode("utf-8")


def notice(target: Target, repo: str, names: list[str], manifest: dict[str, Any], licensing: Licensing) -> bytes:
    rows = "".join(f"| {name} | {manifest['catalogs'][name]['problems']:,} | {licensing.license_of(name).replace('|', '/')} |\n"
                   for name in names)
    root = ("THIRD_PARTY_NOTICES.md and LICENSES/" if repo == licensing.main_repo else "LICENSE and LICENSES/")
    if repo == licensing.restricted_repo:
        root = "the repository's README and each catalog's statement"
    text = f"""# Notices: {target.label} frozen draws in {repo}

The draws of each catalog below are derived from that catalog (its formulas, and the ranges and values it states)
and are released under the catalog's license. The points, per-run values and noise vectors were drawn for the
release and are released under the same license as the catalog they were drawn for. The copyright notices and
license texts the catalogs' sources require are in {root} at the root of this repository.

| Catalog | Problems | License |
|---|---|---|
{rows}"""
    return text.encode("utf-8")


def plan(target: Target, draws: Path, attempts: Path | None, manifest: dict[str, Any], licensing: Licensing,
         sources: dict[str, Path] | None = None) -> tuple[list[Item], dict[str, list[str]]]:
    routed: dict[str, list[str]] = {}
    for name in sorted(manifest["catalogs"]):
        routed.setdefault(licensing.route(name, (sources or {}).get(name)), []).append(name)
    unnamed = sorted(set(routed) - set(target.hosts))
    if unnamed:
        raise Refused(f"draws route to {unnamed}, which the release record does not name (srbf.releases)")
    record = target.record
    items: list[Item] = []
    for repo in sorted(routed):
        folder, names = target.hosts[repo], routed[repo]
        problems = sum(int(manifest["catalogs"][n]["problems"]) for n in names)
        others = {r: len(n) for r, n in routed.items() if r != repo}
        ex = "fastsrb" if "fastsrb" in names else names[0]
        ex = f"{ex}@{manifest['catalogs'][ex]['version']}"
        if repo != licensing.main_repo:          # a catalog outside the default manifest is named with its repository
            ex = f"{repo}:{ex}"
        made = {"release.json": record,
                "README.md": readme(target, repo, folder, names, problems, others, ex),
                "NOTICE.md": notice(target, repo, names, manifest, licensing)}
        for rel, local in ((MANIFEST, draws / MANIFEST), (ATTEMPTS, attempts)):
            if local is None:
                continue
            items.append(Item(repo, f"{folder}/{rel}", local.stat().st_size, sha256_file(local), local, None))
        for rel, data in made.items():
            items.append(Item(repo, f"{folder}/{rel}", len(data), sha256_bytes(data), None, data))
        for name in names:
            for info in manifest["catalogs"][name]["files"].values():
                items.append(Item(repo, f"{folder}/{info['path']}", int(info["bytes"]), info["sha256"],
                                  draws / info["path"], None))
    return items, routed


def listing(target: Target, items: list[Item], routed: dict[str, list[str]], licensing: Licensing,
            checks: list[str]) -> str:
    lines = [f"{target.label} (tag {target.release.tag}): {target.catalogs} catalogs, {target.problems:,} problems",
             f"manifest {target.manifest_sha256}", f"attempts {target.attempts_sha256 or 'none (no acceptance)'}", ""]
    for repo in (licensing.main_repo, licensing.sa_repo, licensing.restricted_repo):
        mine = [i for i in items if i.repo == repo]
        lines.append(f"== {repo}: {len(routed.get(repo, []))} catalogs, {len(mine)} files, "
                     f"{sum(i.size for i in mine):,} bytes")
        lines += [f"{i.size:>12,}  {i.sha256}  {i.path}" for i in mine]
        lines.append("")
    lines += ["checks:", *(f"- {c}" for c in checks)]
    return "\n".join(lines) + "\n"


def compare(items: list[Item], api: Any) -> dict[str, tuple[list[Item], list[str]]]:
    """Per repository: the planned files not hosted yet, and the hosted ones whose bytes differ (LFS sha256, or the
    git blob of a small file)."""
    out = {}
    for repo in sorted({i.repo for i in items}):
        mine = [i for i in items if i.repo == repo]
        hosted = {info.path: info for info in api.get_paths_info(repo, [i.path for i in mine], repo_type="dataset")}
        missing, different = [], []
        for item in mine:
            info = hosted.get(item.path)
            if info is None:
                missing.append(item)
                continue
            lfs = getattr(info, "lfs", None)
            if not ((lfs.sha256 == item.sha256) if lfs is not None else (info.blob_id == git_blob_sha1(item.read()))):
                different.append(item.path)
        out[repo] = (missing, different)
    return out


def execute(items: list[Item], target: Target) -> None:
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    state = compare(items, api)
    changed = [f"{repo}/{path}" for repo, (_, different) in state.items() for path in different]
    if changed:
        raise Refused(f"{changed} are already published with other bytes; a release folder is never changed")
    for repo, (upload, _) in state.items():
        if not upload:
            print(f"{repo}: every file is already published")
            continue
        ops = [CommitOperationAdd(path_in_repo=i.path, path_or_fileobj=i.data if i.data is not None else str(i.local))
               for i in upload]
        api.create_commit(repo_id=repo, repo_type="dataset", operations=ops,
                          commit_message=f"srbf {target.label}: frozen draws ({len(upload)} files)")
        print(f"{repo}: published {len(upload)} files")


def verify(items: list[Item], api: Any = None) -> None:
    """After the publish: every planned file is hosted with the same bytes (read-only)."""
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    problems = []
    for repo, (missing, different) in compare(items, api).items():
        problems += [f"{repo}/{i.path} is not hosted" for i in missing] + [f"{repo}/{p} has other bytes" for p in different]
        if not missing and not different:
            print(f"{repo}: all {sum(1 for i in items if i.repo == repo)} files hosted with the same bytes")
    if problems:
        raise Refused(f"{len(problems)} files are not published as planned:\n" + "\n".join(problems))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--release", required=True, choices=sorted(RELEASES))
    parser.add_argument("--part", help="one of the release's parts (srbf.releases.Part) instead of its first render")
    parser.add_argument("--draws", required=True, type=Path, help="the render: manifest.json and the draws files")
    parser.add_argument("--attempts", type=Path,
                        help="the acceptance document it was rendered from (none for a part rendered without one)")
    parser.add_argument("--symbolic-data", required=True, type=Path, dest="checkout",
                        help="a symbolic-data checkout at the version that rendered the draws")
    parser.add_argument("--data-catalogs", type=Path,
                        help="the built data catalogs (symbolic-data's build/data-catalogs), hosted on Hugging Face only")
    parser.add_argument("--listing", type=Path, help="also write the listing to this file")
    parser.add_argument("--offline", action="store_true", help="do not compare the hosted notices (dry run only)")
    parser.add_argument("--execute", action="store_true", help="upload (needs a Hugging Face login with write access)")
    parser.add_argument("--verify", action="store_true",
                        help="after the publish: every planned file is hosted with the same bytes (read-only)")
    args = parser.parse_args(argv)
    if (args.execute or args.verify) and args.offline:
        raise Refused("--execute and --verify compare the hosted notices; they cannot run --offline")
    if args.execute and args.verify:
        raise Refused("--verify checks a publish; run it after --execute, not with it")
    target = Target.of(RELEASES[args.release], args.part)
    draws, checkout = (p.expanduser().resolve() for p in (args.draws, args.checkout))
    attempts = None if args.attempts is None else args.attempts.expanduser().resolve()
    data_catalogs = None if args.data_catalogs is None else args.data_catalogs.expanduser().resolve()
    manifest = check_render(target, draws, attempts)
    licensing = load_licensing(checkout)
    if licensing.version != target.rendered_with.get("symbolic-data"):
        raise Refused(f"the checkout is symbolic-data {licensing.version}; the draws were rendered with "
                      f"{target.rendered_with.get('symbolic-data')}")
    sources = check_sources(manifest, checkout, licensing, data_catalogs)
    items, routed = plan(target, draws, attempts, manifest, licensing, sources)
    checks = [f"manifest{' and attempts match' if target.attempts_sha256 else ' matches'} the pins of {target.label}; "
              f"{sum(len(e['files']) for e in manifest['catalogs'].values())} "
              f"draws files match the manifest; no other files",
              f"the {len(manifest['catalogs'])} catalog sources in symbolic-data {licensing.version} match the manifest",
              "routed by the license pass: " + ", ".join(f"{r} {len(n)}" for r, n in sorted(routed.items()))
              + f"; {licensing.restricted_repo} {len(routed.get(licensing.restricted_repo, []))}"]
    refusals = []
    for check in (lambda: check_restricted_terms(routed, sources, licensing),
                  lambda: check_notices(checkout, licensing, routed, offline=args.offline),
                  lambda: [] if args.offline else [check_hosted_catalogs(manifest, routed)]):
        try:
            checks += check()
        except Refused as refused:
            refusals.append(str(refused.code))
    if refusals:
        raise SystemExit("\n".join(refusals))
    text = listing(target, items, routed, licensing, checks)
    print(text, end="")
    if args.listing:
        args.listing.write_text(text, encoding="utf-8")
    if args.verify:
        verify(items)
        return
    if not args.execute:
        print("dry run: nothing uploaded (pass --execute to publish)")
        return
    execute(items, target)


if __name__ == "__main__":
    main()
