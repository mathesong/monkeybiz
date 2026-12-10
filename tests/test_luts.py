"""Tests for the normalised atlas look-up tables bundled in monkeybiz/data/luts/."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from monkeybiz.conf import available, load_config, resolve_lut

ATLASES = sorted(
    {
        (atlas.label, atlas.file, atlas.lut)
        for species in available("species")
        for atlas in load_config(species).species.atlases
    }
)
TEMPLATE_ATLASES = [a for a in ATLASES if a[1] != "subject_dseg"]


@pytest.mark.parametrize(("label", "file", "lut"), ATLASES)
def test_lut_is_normalised(label, file, lut):
    table = pd.read_csv(resolve_lut(lut), sep="\t")
    assert list(table.columns) == ["index", "name", "abbreviation"]
    assert pd.api.types.is_integer_dtype(table["index"])
    assert table["index"].is_unique
    names = table["name"]
    assert names.notna().all() and (names.astype(str).str.len() > 0).all()
    assert names.is_unique
    assert not names.str.contains(r"\s|/", regex=True).any(), names[
        names.str.contains(r"\s|/", regex=True)
    ].tolist()


@pytest.mark.slow
@pytest.mark.parametrize(("label", "file", "lut"), TEMPLATE_ATLASES)
def test_every_template_label_is_in_lut(label, file, lut):
    """Every value in the res-2 template dseg has a LUT row (needs tpl-NMT31Sym)."""
    nib = pytest.importorskip("nibabel")
    home = Path(os.environ.get("TEMPLATEFLOW_HOME", "~/.cache/templateflow")).expanduser()
    tpl = load_config("cynomolgus").species.template.id
    image = home / f"tpl-{tpl}" / f"tpl-{tpl}_res-2_{file}.nii.gz"
    if not image.is_file():
        pytest.skip(f"template file not fetched: {image}")
    values = set(np.unique(np.asarray(nib.load(image).dataobj)).astype(int).tolist()) - {0}
    table = pd.read_csv(resolve_lut(lut), sep="\t")
    assert values - set(table["index"]) == set()
