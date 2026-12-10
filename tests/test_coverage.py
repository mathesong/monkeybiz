"""PET-grid coverage tables: anatomical volume versus realised PET-grid volume.

Numpy inputs: a label image on a 1 mm "T1w" grid with a large compartment and a tiny one
(radius 1.2 mm), its ``morph.tsv``, and the same labels sampled by nearest neighbour at
the voxel centres of a coarser 2.5 mm "PET" grid placed so that no PET voxel centre falls
inside the tiny compartment. The large compartment is covered (fraction close to 1), the
tiny one is lost (fraction 0) and flagged.
"""

from __future__ import annotations

import csv
import json

import nibabel as nib
import numpy as np
import pytest
from scipy import ndimage

from monkeybiz.conf import load_config
from monkeybiz.workflows.anat.morph import compute_morph
from monkeybiz.workflows.pet.atlases_to_pet import (
    COVERAGE_COLUMNS,
    compute_coverage,
    coverage_tables,
)

CFG = load_config("cynomolgus")
MIN_FRAC = CFG.settings.coverage_min_frac
MIN_VOXELS = CFG.settings.min_pet_voxels
T1W_SHAPE = (40, 40, 40)
PET_VOXEL = 2.5
BIG_CENTRE = np.array([20.0, 20.0, 20.0])
BIG_RADIUS = 9.0
# Midway between PET voxel centres (world = 2.5 * index), 2.17 mm from the nearest one.
TINY_CENTRE = np.array([8.75, 8.75, 8.75])
TINY_RADIUS = 1.2


def _write(tmp_path):
    ijk = np.indices(T1W_SHAPE).reshape(3, -1).T.astype(float)  # 1 mm grid, world = index
    labels = np.zeros(len(ijk), dtype=np.int16)
    labels[np.linalg.norm(ijk - BIG_CENTRE, axis=1) <= BIG_RADIUS] = 1
    labels[np.linalg.norm(ijk - TINY_CENTRE, axis=1) <= TINY_RADIUS] = 2
    t1w = labels.reshape(T1W_SHAPE)
    t1w_path = tmp_path / "t1w_dseg.nii.gz"
    nib.Nifti1Image(t1w, np.eye(4)).to_filename(t1w_path)

    pet_shape = tuple(int(s / PET_VOXEL) for s in T1W_SHAPE)
    pet_affine = np.diag([PET_VOXEL] * 3 + [1.0])
    coords = np.indices(pet_shape).reshape(3, -1) * PET_VOXEL  # PET centres in T1w voxels
    pet = ndimage.map_coordinates(t1w, coords, order=0).reshape(pet_shape)
    pet_path = tmp_path / "pet_dseg.nii.gz"
    nib.Nifti1Image(pet.astype(np.int16), pet_affine).to_filename(pet_path)

    lut = tmp_path / "lut.tsv"
    lut.write_text("index\tname\tabbreviation\n1\tbig\tb\n2\ttiny\tt\n3\tabsent\ta\n")
    morph = compute_morph(str(t1w_path), str(lut), str(tmp_path / "morph.tsv"))
    return t1w, pet, pet_path, lut, morph


def _rows(path):
    with open(path, newline="") as f:
        return {r["name"]: r for r in csv.DictReader(f, delimiter="\t")}


def test_coverage_fractions(tmp_path):
    t1w, pet, pet_path, _, morph = _write(tmp_path)
    out, warnings = compute_coverage(
        str(pet_path), morph, str(tmp_path / "cov.tsv"), MIN_FRAC, MIN_VOXELS, "test"
    )
    assert open(out).readline().rstrip("\n").split("\t") == list(COVERAGE_COLUMNS)
    rows = _rows(out)
    assert list(rows) == ["big", "tiny", "absent"]  # morph (LUT) order, every row

    big, tiny, absent = rows["big"], rows["tiny"], rows["absent"]
    assert float(big["volume-mm3-anat"]) == np.sum(t1w == 1)
    assert int(big["n-voxels-pet"]) == np.sum(pet == 1)
    assert float(big["volume-mm3-pet"]) == pytest.approx(np.sum(pet == 1) * PET_VOXEL**3)
    assert float(big["coverage-frac"]) == pytest.approx(
        float(big["volume-mm3-pet"]) / float(big["volume-mm3-anat"])
    )
    assert float(big["coverage-frac"]) == pytest.approx(1.0, abs=0.1)

    assert float(tiny["volume-mm3-anat"]) > 0  # present in T1w space ...
    assert int(tiny["n-voxels-pet"]) == 0  # ... lost on the PET grid
    assert float(tiny["coverage-frac"]) == 0.0

    assert float(absent["volume-mm3-anat"]) == 0.0
    assert float(absent["coverage-frac"]) == 0.0  # defined as 0, no division by zero

    # Only the tiny compartment is flagged as a region; the absent label (no T1w volume)
    # is named in one separate warning, so its missing TAC column is traceable.
    region, absent_warning = warnings
    assert region.startswith("test: region tiny (index 2) has 0 PET voxels")
    assert absent_warning == "test: 1 LUT labels absent from the T1w-space atlas: absent"


def test_few_voxels_flagged_even_when_fraction_is_high(tmp_path):
    _, pet, pet_path, _, _ = _write(tmp_path)
    morph = tmp_path / "morph.tsv"
    n_big = int(np.sum(pet == 1))
    morph.write_text(f"index\tname\tvolume-mm3\n1\tbig\t{n_big * PET_VOXEL**3}\n")
    _, warnings = compute_coverage(
        str(pet_path), str(morph), str(tmp_path / "c.tsv"), MIN_FRAC, n_big + 1
    )
    assert len(warnings) == 1 and "coverage-frac 1.00" in warnings[0]
    _, warnings = compute_coverage(
        str(pet_path), str(morph), str(tmp_path / "c.tsv"), MIN_FRAC, n_big
    )
    assert warnings == []


def test_wholebrain_row_is_the_brain_mask_coverage(tmp_path, monkeypatch):
    """The tissue table's wholebrain row (index n/a) counts the PET-grid brain mask."""
    monkeypatch.chdir(tmp_path)
    t1w, pet, pet_path, lut, _ = _write(tmp_path)
    brain_t1w = tmp_path / "brain_t1w.nii.gz"
    nib.Nifti1Image((t1w > 0).astype(np.uint8), np.eye(4)).to_filename(brain_t1w)
    morph = compute_morph(str(tmp_path / "t1w_dseg.nii.gz"), str(lut), "tissue_morph.tsv",
                          brain_mask=str(brain_t1w), add_wholebrain=True)  # fmt: skip
    brain = tmp_path / "brain.nii.gz"
    nib.Nifti1Image((pet > 0).astype(np.uint8), np.diag([PET_VOXEL] * 3 + [1.0])).to_filename(
        brain)  # fmt: skip
    meta = {"Atlas": "tissue", "AtlasLevel": None, "TemplateRevision": "rev"}
    ((_, _, _, cov_tsv, _),), _, _, _, _, _ = coverage_tables(
        ["tissue"], [], [str(pet_path), str(brain)], [str(lut)], [morph], [meta], [],
        MIN_FRAC, MIN_VOXELS, tissue_index=0)  # fmt: skip
    rows = _rows(cov_tsv)
    assert list(rows) == ["big", "tiny", "absent", "wholebrain"]
    whole = rows["wholebrain"]
    assert whole["index"] == "n/a"
    assert float(whole["volume-mm3-anat"]) == np.sum(t1w > 0)
    assert int(whole["n-voxels-pet"]) == np.sum(pet > 0)
    assert float(whole["coverage-frac"]) == pytest.approx(np.sum(pet > 0) * PET_VOXEL**3
                                                          / np.sum(t1w > 0))  # fmt: skip


def test_coverage_tables_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, _, pet_path, lut, morph = _write(tmp_path)
    mask = tmp_path / "ref.nii.gz"
    img = nib.load(pet_path)
    nib.Nifti1Image((np.asanyarray(img.dataobj) == 1).astype(np.uint8), img.affine).to_filename(
        mask
    )
    ref_morph = tmp_path / "ref_morph.tsv"
    ref_morph.write_text("index\tname\tvolume-mm3\n1\tbigref\t1000.0\n")
    meta = {"Atlas": "tissue", "AtlasLevel": None, "TemplateRevision": "rev"}
    atlases, refs, tissue, brain, qc_json, warnings_json = coverage_tables(
        labels=["tissue"],
        refs=["bigref"],
        warped=[str(pet_path), str(mask), "tissue.nii.gz", "brain.nii.gz"],
        luts=[str(lut)],
        morphs=[morph],
        atlas_meta=[meta],
        ref_meta=[{**meta, "Atlas": "SARM", "AtlasLevel": 3}],
        min_frac=MIN_FRAC,
        min_voxels=MIN_VOXELS,
        ref_morphs=[str(ref_morph)],
    )
    ((label, dseg, lut_out, cov_tsv, cov_json),) = atlases
    assert (label, dseg, lut_out) == ("tissue", str(pet_path), str(lut))
    assert cov_tsv.endswith("desc-preproc_seg-tissue_coverage.tsv")
    sidecar = json.loads(open(cov_json).read())
    assert sidecar["Atlas"] == "tissue" and sidecar["AtlasLevel"] is None
    assert sidecar["CoverageMinFrac"] == MIN_FRAC and sidecar["MinPetVoxels"] == MIN_VOXELS
    assert len(sidecar["Warnings"]) == 2 and "tiny" in sidecar["Warnings"][0]
    assert "absent from the T1w-space atlas: absent" in sidecar["Warnings"][1]

    ((ref, ref_mask, ref_tsv, ref_json),) = refs
    assert (ref, ref_mask) == ("bigref", str(mask))
    assert ref_tsv.endswith("label-bigref_desc-ref_coverage.tsv")
    assert json.loads(open(ref_json).read())["AtlasLevel"] == 3
    assert (tissue, brain) == ("tissue.nii.gz", "brain.nii.gz")
    qc = json.loads(open(qc_json).read())
    assert qc["tissue"]["n_regions"] == 3 and qc["tissue"]["n_absent"] == 1
    assert qc["tissue"]["n_flagged"] == 1  # the tiny region
    assert qc["bigref"]["n_regions"] == 1 and qc["bigref"]["n_absent"] == 0
    assert json.loads(open(warnings_json).read()) == [
        {"stage": "coverage", "message": w} for w in sidecar["Warnings"]
    ]

    with pytest.raises(ValueError, match="PET-grid images"):
        coverage_tables(["tissue"], [], [str(pet_path)], [str(lut)], [morph], [meta], [], 0.5, 10)


def test_reference_regions_use_their_own_thresholds(tmp_path, monkeypatch):
    """A reference region is held to settings.reference_coverage_min_frac and
    reference_min_pet_voxels, and a region below its definition's
    min_volume_mm3 gets a sidecar warning (its TAC sidecar repeats it)."""
    monkeypatch.chdir(tmp_path)
    _, pet, pet_path, lut, morph = _write(tmp_path)
    img = nib.load(pet_path)
    mask = tmp_path / "ref.nii.gz"
    nib.Nifti1Image((pet == 1).astype(np.uint8), img.affine).to_filename(mask)
    n_pet = int((pet == 1).sum())
    pet_mm3 = n_pet * PET_VOXEL**3
    ref_morph = tmp_path / "ref_morph.tsv"
    # Anatomical volume such that the coverage is 0.6: above the atlas rule (0.5), below
    # the reference rule (0.7).
    ref_morph.write_text(f"index\tname\tvolume-mm3\n1\tbigref\t{pet_mm3 / 0.6}\n")
    meta = {"Atlas": "tissue", "AtlasLevel": None, "TemplateRevision": "rev"}

    def run(**kw):
        _, refs, _, _, qc_json, warnings_json = coverage_tables(
            labels=["tissue"],
            refs=["bigref"],
            warped=[str(pet_path), str(mask), "tissue.nii.gz", "brain.nii.gz"],
            luts=[str(lut)],
            morphs=[morph],
            atlas_meta=[meta],
            ref_meta=[meta],
            min_frac=MIN_FRAC,
            min_voxels=MIN_VOXELS,
            ref_morphs=[str(ref_morph)],
            **kw,
        )
        ((_, _, _, ref_json),) = refs
        return (json.loads(open(ref_json).read()), json.loads(open(qc_json).read()),
                json.loads(open(warnings_json).read()))  # fmt: skip

    sidecar, qc, _ = run()  # atlas thresholds (no reference thresholds given)
    assert sidecar["Warnings"] == [] and qc["bigref"]["n_flagged"] == 0
    ref_frac = CFG.settings.reference_coverage_min_frac
    ref_vox = CFG.settings.reference_min_pet_voxels
    assert (ref_frac, ref_vox) == (0.7, 20)
    sidecar, qc, warnings = run(ref_min_frac=ref_frac, ref_min_voxels=ref_vox)
    assert sidecar["CoverageMinFrac"] == ref_frac and sidecar["MinPetVoxels"] == ref_vox
    (flag,) = sidecar["Warnings"]
    assert "bigref" in flag and "coverage-frac 0.60" in flag
    assert qc["bigref"]["n_flagged"] == 1  # the group table's reference column reads this
    assert {"stage": "coverage", "message": flag} in warnings
    # Too few PET voxels, whatever the fraction.
    sidecar, qc, _ = run(ref_min_frac=0.5, ref_min_voxels=n_pet + 1)
    assert qc["bigref"]["n_flagged"] == 1 and f"{n_pet} PET voxels" in sidecar["Warnings"][0]
    # Below the definition's minimum volume: a sidecar warning, not a second stage warning.
    sidecar, qc, warnings = run(ref_min_frac=0.5, ref_min_voxels=1, ref_min_volumes=[1e6])
    (small,) = sidecar["Warnings"]
    assert "below the 1e+06 mm3 minimum of its definition" in small
    assert qc["bigref"]["n_flagged"] == 0
    assert all(w["message"] != small for w in warnings)


def test_eroded_semiovale_passes_the_reference_rules(tmp_path, monkeypatch):
    """A small 1.2 mm semiovale (24 PET voxels,
    0.76 of its 54.5 mm3 on the PET grid) passes the bundled reference rules (20 voxels,
    0.7, 50 mm3); a cropped region at 0.58 coverage is still flagged."""
    monkeypatch.chdir(tmp_path)
    pet_voxel = 1.2
    mask = np.zeros((10, 10, 10), np.uint8)
    mask.flat[:24] = 1
    nib.Nifti1Image(mask, np.diag([pet_voxel] * 3 + [1.0])).to_filename(tmp_path / "ref.nii.gz")
    pet_mm3 = 24 * pet_voxel**3
    settings = CFG.settings
    min_volume = CFG.species.reference_regions.semiovale.min_volume_mm3
    for frac, flagged in ((0.76, False), (0.58, True)):
        morph = tmp_path / f"ref_{frac}.tsv"
        morph.write_text(f"index\tname\tvolume-mm3\n1\tsemiovale\t{pet_mm3 / frac}\n")
        _, refs, _, _, qc_json, _ = coverage_tables(
            [], ["semiovale"], [str(tmp_path / "ref.nii.gz"), "tissue.nii.gz", "brain.nii.gz"],
            [], [], [], [{"Atlas": "tissue"}], MIN_FRAC, MIN_VOXELS, ref_morphs=[str(morph)],
            ref_min_frac=settings.reference_coverage_min_frac,
            ref_min_voxels=settings.reference_min_pet_voxels, ref_min_volumes=[min_volume])
        ((_, _, _, ref_json),) = refs
        warnings = json.loads(open(ref_json).read())["Warnings"]
        assert bool(warnings) is flagged, warnings
        assert json.loads(open(qc_json).read())["semiovale"]["n_flagged"] == int(flagged)
