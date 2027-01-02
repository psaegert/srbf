"""The catalog descriptions the site's catalog table reads (results-site/data/catalog_mu.json)."""
import json
from pathlib import Path

RELEASE = "2026-09"


def test_the_catalog_description_lengths_cover_the_release() -> None:
    """One description length per problem of every catalog, as many as the release's data count."""
    from srbf.suites import SRBF_CATALOGS

    data = Path(__file__).parents[1] / "results-site" / "data"
    mu = json.loads((data / "catalog_mu.json").read_text())["per_catalog"]
    release = (data / RELEASE / "results.js").read_text()
    catalogs = json.loads(release[release.index("{"):release.rindex("}") + 1])["catalogs"]
    assert sorted(mu) == sorted(SRBF_CATALOGS) == sorted(c["key"] for c in catalogs)
    assert {c: len(v) for c, v in mu.items()} == {c["key"]: c["laws"] for c in catalogs}
