#!/usr/bin/env python3
"""Build the development copy of the results site for one release, served under /dev.

  build_dev_site.py SITE OUT --release 2026-12 --keyed-base URL

The copy holds the site's pages, scripts and styles and the release's public payload, data/RELEASE, without its keyed
files (sealed.js and sealed/): the explorer reads those from KEYED_BASE (window.SRBF_KEYED_BASE), a host of their own.
Every other release's payload is left out. Every page reads RELEASE in place of the release the site is built for (the
one explorer.html loads), opens with a line saying it is a development copy, with a link to the main page, and asks
search engines not to index it.

Where a page states a fact of the release the site is built for, PAGE_TEXTS replaces it with the development release's,
from data/RELEASE/facts.json (written with the payload). Each replacement must match exactly as often as it says, so a
page that changes fails the build instead of keeping another release's fact.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import sys
from pathlib import Path

KEYED = ("sealed.js", "sealed")          # the keyed files of a release payload (tools/seal.mjs)
SKIP = {"tests", "private", "tools", "README.md", "build_local.sh"}   # the maintainer's, not the site's
RELEASE_DIR = re.compile(r"\d{4}-\d{2}[a-z]?")     # data/<release>/: a release's payload


def words(text: str) -> str:
    """A pattern for TEXT that matches it across any line breaks and indentation."""
    return r"\s+".join(re.escape(w) for w in text.split())


def page_texts(f: dict) -> dict[str, list[tuple[str, str, int]]]:
    """Per page: (pattern, replacement, how often the pattern must match). F is the release's facts.json."""
    n = lambda v: f"{v:,}"   # noqa: E731
    types = f["problem_types"]
    covered = f"Results so far cover {f['catalogs_with_results']} of the {f['catalogs']} problem sets."
    once = {1: "once", 2: "twice"}[f["repeats"]]   # a release with more runs per problem needs its own wording
    runs = f"Every method is run {once} on every problem."
    step = f["budget_step"]
    words_of = {4: "four", 8: "eight", 16: "sixteen"}   # a release with another step needs its own wording
    times = "twice" if step == 2 else f"{words_of[step]} times"
    return {
        "index.html": [
            (words("6,660 problems from 29 published problem sets"),
             f"{n(f['problems'])} problems from {f['catalogs']} published problem sets", 3),
            # a result of the release the site is built for: this release has none to show without a key
            (r'\s*<div class="home-example-wrap">.*?</figure>\s*</div>', "", 1),
            (words("29 problem sets with 6,660 problems: the Feynman equations, the classic benchmark sets, physics "
                   "collections and machine-generated formulas,"),
             f"{f['catalogs']} problem sets with {n(f['problems'])} problems: the Feynman equations, the classic "
             "benchmark sets, physics collections, machine-generated formulas and measured data,", 1),
            (words("<h2>Release 2026-09</h2>"), f"<h2>{html.escape(f['name'])}</h2>", 1),
            (words("and each is twice the one before,"), f"and each is {times} the one before,", 1),
            (words('<p class="home-text"> E2E, NeSymReS and Flash-ANSR are neural networks') + r".*?</p>",
             f'<p class="home-text">\n        This is the page of the next release while it is being built. {covered}'
             " Results are added as the methods finish; while the release is being built, each opens with a key: in "
             "the explorer, under Methods, &ldquo;open a method with a key&rdquo;.\n      </p>", 1),
        ],
        "guide.html": [
            (words("Each problem is one known formula, with 512 data points given to the method and 512") + r".*?"
             + words("with new points each time."),
             "Most problems are a known formula: the method is given 512 points sampled from the ranges the problem "
             "set specifies, without noise, and 512 held-out points are used only to check the formula it returns. "
             "Problems published as data files keep their authors' data, split and number of points; measured data "
             f"has no known formula. The points were drawn once for the release, and every method is run {once} on "
             "each problem.", 1),
            (words("A problem set counts as done once each of its problems has at least one finished run. Each "
                   "problem is run twice, and its value is the average of its finished runs, so while the second "
                   "runs finish, some problems rest on one run."),
             "A problem set counts as done once each of its problems has its result." if f["repeats"] == 1 else
             "A problem set counts as done once each of its problems has at least one finished run. Each problem is "
             "run twice, and its value is the average of its finished runs, so while the second runs finish, some "
             "problems rest on one run.", 1),
            (words("Each problem is one known formula, the ground truth, taken from one of 29 published problem sets,")
             + r".*?" + words("shows each set on its own."),
             f"Each problem is a set of points and, except for measured data, the formula that produced them (the "
             f"ground truth). The problems come from {f['catalogs']} published problem sets, {n(f['problems'])} in "
             f"total: {n(types['synthetic'])} synthetic, {n(types['scientific'])} scientific, "
             f"{n(types['handcrafted'])} handcrafted and {n(types['measured'])} measured. The points a method is "
             "given (the support set) and the points kept back to check the formula it returns (the validation "
             "set) were drawn once for the release, so every method sees the same data. The "
             '<a href="https://srbf.readthedocs.io/en/latest/benchmarks/#the-srbf-suite" target="_blank" '
             'rel="noopener">documentation</a> lists every problem set with its source. No problem set holds more '
             f"than {n(f['largest_catalog'])} problems; the Problem sets tab of the explorer shows each set on its "
             f"own. {covered}", 1),
            (words("Every method is run twice on every problem, each time with newly sampled points.") + r".*?"
             + words("once the second is complete."),
             runs, 1),
            # which problem sets the board's methods kept out of their training data: a statement about that
            # release's methods
            (r"\s*<p>\s*" + words("Flash-ANSR's training data is generated this way, with all 29 problem sets "
                                  "excluded.") + r".*?</p>", "", 1),
        ],
        "metrics.html": [
            (words(r"each problem is run twice and counts with the average of its runs."),
             "each problem is run once." if f["repeats"] == 1 else
             "each problem is run twice and counts with the average of its runs.", 1),
        ],
        "progress.html": [
            (words("Every problem set is run twice at each budget."),
             f"Every problem set is run {once} at each budget.", 1),
        ],
    }


def notice(release: str) -> str:
    return ('<div class="dev-notice" role="note" style="background:var(--accent-soft);color:var(--ink);'
            'font-size:.9rem;text-align:center;padding:.45rem 1rem;border-bottom:1px solid var(--line)">'
            f"Development copy for Release {html.escape(release)}. The current results are on the "
            '<a href="../">main page</a>.</div>')


def build(site: Path, out: Path, release: str, keyed_base: str) -> None:
    explorer = (site / "explorer.html").read_text(encoding="utf-8")
    m = re.search(r'<script src="data/([^/"]+)/results\.js"', explorer)
    if not m:
        sys.exit("explorer.html loads no data/<release>/results.js")
    board = m.group(1)
    payload = site / "data" / release
    facts_path = payload / "facts.json"
    if not (payload / "results.js").exists() or not facts_path.exists():
        sys.exit(f"{payload} lacks results.js or facts.json")
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    if facts.get("release") != release:
        sys.exit(f"{facts_path} describes release {facts.get('release')}, not {release}")

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for p in site.iterdir():
        if p.name in SKIP or p.name.startswith(".") or p.name.endswith(".local.html") or p.name == "data":
            continue
        if p.is_dir():
            shutil.copytree(p, out / p.name)
        else:
            shutil.copy2(p, out / p.name)
    (out / "data").mkdir()
    for p in (site / "data").iterdir():   # everything but the other releases' payloads (and dotfiles)
        if p.name.startswith("."):
            continue
        if p.is_file():
            shutil.copy2(p, out / "data" / p.name)
        elif p.is_dir() and not RELEASE_DIR.fullmatch(p.name):
            shutil.copytree(p, out / "data" / p.name)
    shutil.copytree(payload, out / "data" / release,
                    ignore=lambda d, names: [x for x in names if x.startswith(".") or (Path(d) == payload and x in KEYED)])

    texts = page_texts(facts)
    head = ('<meta name="robots" content="noindex, nofollow" />\n'
            f"  <script>window.SRBF_KEYED_BASE = {json.dumps(keyed_base)};</script>")
    for page in sorted(out.glob("*.html")):
        s = page.read_text(encoding="utf-8")
        s = s.replace(f"data/{board}/", f"data/{release}/").replace(f"release={board}", f"release={release}")
        for pattern, repl, count in texts.pop(page.name, []):
            s, k = re.subn(pattern, repl.replace("\\", "\\\\"), s, flags=re.S)
            if k != count:
                sys.exit(f"{page.name}: {pattern[:70]!r} matched {k} times, not {count}")
        s, k = re.subn(r"<head>", "<head>\n  " + head, s, count=1)
        s, j = re.subn(r"(<body[^>]*>)", "\\1\n  " + notice(release).replace("\\", "\\\\"), s, count=1)
        if not (k and j):
            sys.exit(f"{page.name}: no <head> or <body> to mark")
        if f"data/{board}/" in s or f"release={board}" in s:
            sys.exit(f"{page.name}: still reads or links {board} after the build")
        page.write_text(s, encoding="utf-8")
    if texts:
        sys.exit(f"PAGE_TEXTS names pages that do not exist: {sorted(texts)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("site", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--release", required=True)
    ap.add_argument("--keyed-base", required=True, help="where the release's keyed files are served (its folder below)")
    a = ap.parse_args()
    build(a.site.resolve(), a.out.resolve(), a.release, a.keyed_base)
    print(f"built {a.out} for release {a.release}")


if __name__ == "__main__":
    main()
