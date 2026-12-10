"""docs/atlases.md and the bundled CHARM and SARM hierarchies (scripts/gen_atlas_docs.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _generator():
    path = REPO / "scripts" / "gen_atlas_docs.py"
    spec = importlib.util.spec_from_file_location("gen_atlas_docs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_atlases_page_is_up_to_date():
    gen = _generator()
    assert gen.ATLASES_MD.read_text() == gen.render(), (
        "docs/atlases.md is out of date: run python scripts/gen_atlas_docs.py"
    )


@pytest.mark.parametrize("family", ["CHARM", "SARM"])
@pytest.mark.parametrize("level", range(1, 7))
def test_hierarchy_matches_the_level_luts(family, level):
    """The regions valid at a level are that level's LUT: same indices, names, order."""
    gen = _generator()
    rows = gen.valid_at(gen.read_hierarchy(family), level)
    got = [(r["index"], r["name"], r["abbreviation"]) for r in rows]
    assert got == gen.read_level_lut(family, level)


@pytest.mark.parametrize("family", ["CHARM", "SARM"])
def test_every_parent_is_valid_at_the_level_above(family):
    gen = _generator()
    rows = gen.read_hierarchy(family)
    by_index = {r["index"]: r for r in rows}
    for r in rows:
        if r["first_level"] == 1:
            assert r["parent"] is None, r
            continue
        parent = by_index[r["parent"]]
        assert parent["first_level"] <= r["first_level"] - 1 <= parent["last_level"], r
    assert gen.check_hierarchy(family, rows) == []


def test_reference_region_label_is_in_the_hierarchy():
    """The cerebellum reference (SARM3, 251) is a SARM level-3 region of the page."""
    gen = _generator()
    sarm = {r["index"]: r for r in gen.read_hierarchy("SARM")}
    assert sarm[251]["name"] == "cerebellar_cortex"
    assert sarm[251]["first_level"] <= 3 <= sarm[251]["last_level"]
    assert "<code>cerebellar_cortex</code>" in gen.ATLASES_MD.read_text()


def test_hierarchy_files_are_package_data():
    import monkeybiz

    luts = Path(monkeybiz.__file__).parent / "data" / "luts"
    for family in ("CHARM", "SARM"):
        assert (luts / f"{family}_hierarchy.tsv").is_file()
