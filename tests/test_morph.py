"""Morphometry tables and the reference-mask array logic (``compute_morph``, semiovale)."""

from __future__ import annotations

import csv
import shutil
import subprocess

import nibabel as nib
import numpy as np
import pytest

from monkeybiz.workflows.anat.morph import MORPH_COLUMNS, compute_morph
from monkeybiz.workflows.anat.refmasks import (
    components_at_least,
    erode,
    erosion_element,
    lowspill_wm_mask,
    semiovale_mask,
    supraventricular_mask,
    world_z,
)
from tests.make_synthetic import SyntheticTruth


def _read_tsv(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _write_lut(path, rows) -> str:
    with open(path, "w") as f:
        f.write("index\tname\tabbreviation\n")
        for index, name in rows:
            f.write(f"{index}\t{name}\t{name[:3]}\n")
    return str(path)


# ---- compute_morph ------------------------------------------------------------------


def test_morph_reproduces_synthetic_truth_volumes(synthetic_bids, tmp_path):
    truth = SyntheticTruth.from_json(synthetic_bids / "truth.json")
    dseg = synthetic_bids / truth.files["t1w_dseg"]
    lut = _write_lut(tmp_path / "lut.tsv", [(e["label"], e["name"]) for e in truth.labels])
    out = compute_morph(str(dseg), lut, str(tmp_path / "desc-preproc_seg-truth_morph.tsv"))

    rows = _read_tsv(out)
    assert list(rows[0]) == list(MORPH_COLUMNS)
    assert [r["name"] for r in rows] == [e["name"] for e in truth.labels]
    for row in rows:
        assert float(row["volume-mm3"]) == truth.volumes_mm3[row["name"]], row
    assert all(float(r["volume-mm3"]) > 0 for r in rows)


def test_morph_keeps_absent_labels_and_ignores_unlisted(tmp_path):
    data = np.zeros((6, 5, 4), dtype=np.float32)  # float-typed labels are rounded
    data[:2] = 3.0
    data[5, 0, 0] = 7.0  # present in the image, not in the LUT: not reported
    affine = np.diag([0.5, 2.0, 1.5, 1.0])
    nib.Nifti1Image(data, affine).to_filename(tmp_path / "dseg.nii.gz")
    lut = _write_lut(tmp_path / "lut.tsv", [(3, "three"), (9, "absent")])

    rows = _read_tsv(compute_morph(str(tmp_path / "dseg.nii.gz"), lut, str(tmp_path / "m.tsv")))
    assert [(r["index"], r["name"]) for r in rows] == [("3", "three"), ("9", "absent")]
    assert float(rows[0]["volume-mm3"]) == 2 * 5 * 4 * 1.5
    assert float(rows[1]["volume-mm3"]) == 0.0


def test_morph_wholebrain_row_is_the_brain_mask(tmp_path):
    """The tissue table ends with the n/a wholebrain row, the brain-mask volume."""
    data = np.zeros((6, 5, 4), dtype=np.uint8)
    data[:2] = 1
    affine = np.diag([0.5, 2.0, 1.5, 1.0])
    nib.Nifti1Image(data, affine).to_filename(tmp_path / "dseg.nii.gz")
    mask = np.zeros_like(data)
    mask[:3] = 1
    nib.Nifti1Image(mask, affine).to_filename(tmp_path / "mask.nii.gz")
    lut = _write_lut(tmp_path / "lut.tsv", [(1, "GM"), (4, "vessels")])
    out = compute_morph(str(tmp_path / "dseg.nii.gz"), lut, str(tmp_path / "m.tsv"),
                        brain_mask=str(tmp_path / "mask.nii.gz"), add_wholebrain=True)
    rows = _read_tsv(out)
    assert [(r["index"], r["name"]) for r in rows] == [
        ("1", "GM"), ("4", "vessels"), ("n/a", "wholebrain")]  # fmt: skip
    assert float(rows[1]["volume-mm3"]) == 0.0  # no vessel voxel: kept with 0
    assert float(rows[2]["volume-mm3"]) == 3 * 5 * 4 * 1.5
    with pytest.raises(ValueError, match="brain mask"):
        compute_morph(str(tmp_path / "dseg.nii.gz"), lut, str(tmp_path / "m.tsv"),
                      add_wholebrain=True)  # fmt: skip


# ---- semiovale array logic ----------------------------------------------------------

SHAPE = (30, 30, 30)
# Rotated storage: voxel i -> world x, k -> world y, j -> world -z (superior is -j).
PERMUTED = np.array(
    [[1.0, 0.0, 0.0, -15.0], [0.0, 0.0, 1.0, -15.0], [0.0, -1.0, 0.0, 15.0], [0, 0, 0, 1]]
)


def _box(lo, hi, shape=SHAPE) -> np.ndarray:
    out = np.zeros(shape, dtype=bool)
    out[tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))] = True
    return out


def _phantom():
    """WM blob with a separate small WM island, a cerebrum that cuts it, a superior mask."""
    main = _box((8, 3, 5), (25, 27, 25))
    island = _box((1, 3, 1), (6, 8, 6))
    wm_prob = np.where(main | island, 0.95, 0.0).astype(np.float32)
    wm_prob[_box((8, 3, 5), (25, 27, 8))] = 0.6  # below the threshold
    cerebrum = ~_box((22, 0, 0), SHAPE)  # the cerebrum ends at i = 22
    superior = _box((0, 0, 0), (30, 15, 30))  # the warped supraventricular mask: j < 15
    return wm_prob, cerebrum, superior


def test_semiovale_keeps_part_above_ventricles_and_erodes():
    wm_prob, cerebrum, superior = _phantom()
    mask, info = semiovale_mask(
        wm_prob,
        cerebrum,
        superior,
        PERMUTED,
        wm_probability_min=0.9,
        above_ventricles=True,
        erode_mm=1.0,
        min_component_mm3=30.0,
    )
    # Candidate: i 8..21, k 8..24, and inside the superior mask j 3..14.
    # One 1 mm voxel of erosion on every face; the island, 3x3x3 = 27 mm3 after erosion,
    # is below the 30 mm3 minimum and dropped.
    np.testing.assert_array_equal(mask, _box((9, 4, 9), (21, 14, 24)))
    assert info["n_above_ventricles"] == 14 * 12 * 17 + 5 * 5 * 5
    assert info["n_kept"] == mask.sum()
    assert info["n_components"] == 1

    # A 20 mm3 minimum keeps both components (the bundled recipe keeps both hemispheres).
    mask, info = semiovale_mask(
        wm_prob,
        cerebrum,
        superior,
        PERMUTED,
        wm_probability_min=0.9,
        above_ventricles=True,
        erode_mm=1.0,
        min_component_mm3=20.0,
    )
    np.testing.assert_array_equal(mask, _box((9, 4, 9), (21, 14, 24)) | _box((2, 4, 2), (5, 7, 5)))
    assert info["n_components"] == 2

    # Without the cut and without erosion: the whole thresholded WM in the cerebrum.
    mask, info = semiovale_mask(
        wm_prob,
        cerebrum,
        None,
        PERMUTED,
        wm_probability_min=0.9,
        above_ventricles=False,
        erode_mm=0.0,
        min_component_mm3=200.0,
    )
    np.testing.assert_array_equal(mask, _box((8, 3, 8), (22, 27, 25)))

    # Without a cerebrum (the bundled layers): the WM beyond i = 22 stays.
    mask, _ = semiovale_mask(
        wm_prob,
        None,
        None,
        PERMUTED,
        wm_probability_min=0.9,
        above_ventricles=False,
        erode_mm=0.0,
        min_component_mm3=200.0,
    )
    np.testing.assert_array_equal(mask, _box((8, 3, 8), (25, 27, 25)))


def test_supraventricular_mask_is_a_template_world_plane(tmp_path, monkeypatch):
    """The cut is made in template space on world z (here an oblique template grid), so
    it follows the template's superior axis whatever the T1w head pose."""
    monkeypatch.chdir(tmp_path)
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
    affine = np.eye(4)
    affine[:3, :3] = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) * 0.8
    affine[:3, 3] = [-12.0, -10.0, 5.0]
    ijk = np.indices(SHAPE).reshape(3, -1).T
    centred = np.linalg.norm(ijk - 14.5, axis=1).reshape(SHAPE)
    ventricles = centred < 3
    nib.Nifti1Image(ventricles.astype(np.uint8), affine).to_filename("vent.nii.gz")
    (out,), top = supraventricular_mask("vent.nii.gz", "supra.nii.gz")
    affine = nib.load("vent.nii.gz").affine  # as stored (float32 in the header)
    z = world_z(affine, ijk).reshape(SHAPE)
    assert top == pytest.approx(z[ventricles].max())
    img = nib.load(out)
    np.testing.assert_allclose(img.affine, affine)
    np.testing.assert_array_equal(np.asanyarray(img.dataobj) > 0, z > top)
    # Cutting along the voxel axis with the largest world-z component (k here) instead
    # would keep a different set.
    k = np.indices(SHAPE)[2]
    assert not np.array_equal(z > top, k > k[ventricles].max())


def test_semiovale_empty_superior_mask_raises():
    wm_prob, cerebrum, _ = _phantom()
    for superior in (None, np.zeros(SHAPE, dtype=bool)):
        with pytest.raises(ValueError, match="supraventricular mask is empty"):
            semiovale_mask(
                wm_prob,
                cerebrum,
                superior,
                PERMUTED,
                wm_probability_min=0.9,
                above_ventricles=True,
                erode_mm=1.0,
                min_component_mm3=20.0,
            )


def test_erosion_element_matches_itk_ball():
    assert erosion_element(1.0, (1.0, 1.0, 1.0)).sum() == 19  # 3x3x3 minus corners
    assert erosion_element(2.0, (1.0, 1.0, 1.0)).sum() == 81
    assert erosion_element(1.0, (0.5, 0.5, 1.0)).shape == (5, 5, 3)
    assert erode(_box((2, 2, 2), (9, 9, 9), (11, 11, 11)), 0.0, (1, 1, 1)).sum() == 343


def test_components_at_least():
    small = _box((0, 0, 0), (2, 2, 2), (8, 8, 8))  # 8 voxels
    big = _box((4, 4, 4), (7, 7, 7), (8, 8, 8))  # 27 voxels
    kept, n = components_at_least(small | big, 10)
    np.testing.assert_array_equal(kept, big)
    assert n == 1
    kept, n = components_at_least(small | big, 8)
    np.testing.assert_array_equal(kept, small | big)
    assert n == 2
    kept, n = components_at_least(np.zeros((3, 3, 3), dtype=bool), 1)
    assert not kept.any() and n == 0


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("ImageMath") is None, reason="ANTs ImageMath not found")
@pytest.mark.parametrize("radius", [1, 2])
def test_erode_matches_imagemath_me(tmp_path, radius):
    rng = np.random.default_rng(3)
    blob = np.zeros((24, 24, 24), dtype=np.uint8)
    blob[4:20, 5:19, 3:21] = 1
    blob[rng.random(blob.shape) < 0.05] = 0  # holes make the erosion non-trivial
    nib.Nifti1Image(blob, np.eye(4)).to_filename(tmp_path / "in.nii.gz")
    subprocess.run(
        [
            "ImageMath",
            "3",
            str(tmp_path / "me.nii.gz"),
            "ME",
            str(tmp_path / "in.nii.gz"),
            str(radius),
        ],
        check=True,
        capture_output=True,
    )
    expected = np.asanyarray(nib.load(tmp_path / "me.nii.gz").dataobj) > 0
    np.testing.assert_array_equal(erode(blob > 0, float(radius), (1.0, 1.0, 1.0)), expected)


# ---- probseg reference regions ---------------------------------------------


def test_probseg_reference_region(tmp_path, monkeypatch):
    """``type: probseg``: the subject posterior of one class at or above the threshold, on
    the T1w grid, with its morph table; the bundled example is not a default."""
    import json

    from monkeybiz.conf import load_config
    from monkeybiz.workflows.anat.refmasks import make_refmasks, probseg_mask

    cfg = load_config("cynomolgus")
    definition = cfg.species.reference_regions.wholegmp50.to_dict()
    assert definition == {"type": "probseg", "class": "GM", "min_probability": 0.5,
                          "default": False,
                          "description": "probabilistic whole-brain grey matter"}  # fmt: skip
    assert "wholegmp50" not in cfg.default_reference_regions

    monkeypatch.chdir(tmp_path)
    affine = np.diag([0.5, 0.5, 0.5, 1.0])
    ramp = np.linspace(0.0, 1.0, 11)[:, None, None] * np.ones((11, 4, 4))  # 0.0 ... 1.0
    paths = []
    for name, data in (("GM", ramp), ("WM", 1 - ramp), ("CSF", np.zeros_like(ramp))):
        paths.append(str(tmp_path / f"label-{name}_probseg.nii.gz"))
        nib.Nifti1Image(data.astype(np.float32), affine).to_filename(paths[-1])
    t1w = tmp_path / "t1w.nii.gz"
    nib.Nifti1Image(np.ones((11, 4, 4), np.float32), affine).to_filename(t1w)
    refs, masks, morphs, qc_json, warnings_json = make_refmasks(
        [["wholegmp50", definition], ["wmp85", {**definition, "class": "WM",
                                                "min_probability": 0.85}]],
        ["label-wholegmp50_desc-ref_mask.nii.gz", "label-wmp85_desc-ref_mask.nii.gz"],
        ["label-wholegmp50_desc-ref_morph.tsv", "label-wmp85_desc-ref_morph.tsv"],
        str(t1w), str(t1w), paths, 1, ["tissue"], [], class_names=["GM", "WM", "CSF"],
    )  # fmt: skip
    gm = np.asanyarray(nib.load(masks[0]).dataobj)
    assert gm.dtype == np.uint8
    np.testing.assert_array_equal(gm, (ramp >= 0.5).astype(np.uint8))  # 6 of 11 slabs
    np.testing.assert_array_equal(probseg_mask(ramp, 0.5), ramp >= 0.5)
    wm = np.asanyarray(nib.load(masks[1]).dataobj)
    assert int(wm.sum()) == 2 * 16  # 1 - ramp >= 0.85: the slabs at 0.0 and 0.1
    qc = json.loads(open(qc_json).read())
    assert qc["wholegmp50"]["n_voxels"] == 6 * 16
    assert qc["wholegmp50"]["volume_mm3"] == pytest.approx(6 * 16 * 0.125)
    assert qc["wholegmp50"]["class"] == "GM" and qc["wholegmp50"]["min_probability"] == 0.5
    assert _read_tsv(morphs[0])[0]["name"] == "wholegmp50"
    assert json.loads(open(warnings_json).read()) == []


def test_probseg_region_schema(tmp_path):
    """The species schema accepts a probseg region and checks its class and threshold."""
    import yaml

    from monkeybiz.conf import ConfigError, load_config
    from monkeybiz.conf.loader import CONF_DIR

    base = yaml.safe_load((CONF_DIR / "species" / "cynomolgus.yaml").read_text())
    for bad in ({"class": "Bone"}, {"min_probability": 0}, {"atlas": "tissue"}):
        data = dict(base)
        data["reference_regions"] = {
            **base["reference_regions"],
            "gmp": {"type": "probseg", "class": "GM", "min_probability": 0.5, "default": False,
                    **bad},
        }  # fmt: skip
        path = tmp_path / "species.yaml"
        path.write_text(yaml.safe_dump(data))
        with pytest.raises(ConfigError, match="gmp"):
            load_config(path)


# ---- low-spill white matter array logic ---------------------------------------------

EYE = np.eye(4)


def _lowspill_phantom():
    """A 40 mm cube of WM with a 4 mm cortex slab at i < 4, a cerebellum at i >= 34
    (infratentorial) and a cortex label next to the WM's other end."""
    shape = (40, 20, 20)
    structures = _box((0, 0, 0), (4, 20, 20), shape) | _box((34, 0, 0), (40, 20, 20), shape)
    wm_prob = np.where(structures, 0.0, 0.95).astype(np.float32)
    labelled = structures.copy()
    infra = _box((34, 0, 0), (40, 20, 20), shape)
    return wm_prob, structures, labelled, infra


def _run(max_spill=0.15, fwhm=3.0, **kw):
    wm_prob, structures, labelled, infra = _lowspill_phantom()
    args = {"wm_probability_min": 0.9, "psf_fwhm_mm": fwhm, "max_spill_frac": max_spill,
            "min_component_mm3": 20.0, **kw}  # fmt: skip
    return lowspill_wm_mask(wm_prob, structures, labelled, infra, EYE, **args)


def test_lowspill_drops_wm_near_grey_matter_and_infratentorial():
    mask, info = _run()
    i = np.flatnonzero(mask[:, 10, 10])  # the centre line: the image edge adds no spill
    # A 3 mm FWHM spills more than 15 % within about 2 mm of the slab: none kept there
    assert i.min() >= 5
    # The WM nearest to the cerebrum's cortex slab is kept, that nearest to the cerebellum
    # (i >= 19, the midpoint between the two labelled blocks) is not
    assert i.max() <= 18
    assert info["n_kept"] == int(mask.sum()) > 0 and info["spill_max"] <= 0.15
    assert info["n_wm"] >= info["n_low_spill"] >= info["n_supratentorial"] >= info["n_kept"]


def test_lowspill_threshold_and_fwhm_change_the_size():
    small, _ = _run(max_spill=0.05)
    large, _ = _run(max_spill=0.30)
    sharp, _ = _run(max_spill=0.05, fwhm=1.5)
    base, _ = _run()
    assert small.sum() < base.sum() < large.sum()
    assert sharp.sum() > small.sum()  # a sharper PSF spills less at the same limit
    assert not (small & ~base).any()  # a lower limit keeps a subset


def test_lowspill_without_infratentorial_labels_keeps_both_ends():
    wm_prob, structures, labelled, _ = _lowspill_phantom()
    mask, info = lowspill_wm_mask(
        wm_prob, structures, labelled, np.zeros_like(structures), EYE,
        wm_probability_min=0.9, psf_fwhm_mm=3.0, max_spill_frac=0.15, min_component_mm3=20.0,
    )  # fmt: skip
    i = np.flatnonzero(mask[:, 10, 10])
    assert i.min() >= 5 and i.max() >= 25


def test_lowspill_empty_when_everything_spills():
    mask, info = _run(max_spill=0.0, fwhm=30.0)
    assert not mask.any() and info["spill_mean"] is None and info["spill_max"] is None
