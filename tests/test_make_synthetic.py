"""Tests for the synthetic PET-BIDS generator (``tests/make_synthetic.py``)."""

import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from scipy import ndimage

from monkeybiz.transforms.convert import is_proper_rotation, transform_points
from tests.make_synthetic import (
    FRAME_DURATIONS,
    MOTION_STEP_FRAMES,
    SyntheticTruth,
    make_synthetic,
)

MAX_BUILD_S = 30.0
MAX_SIZE_BYTES = 20 * 1024**2
PET_SPEC10_FIELDS = (
    "FrameTimesStart",
    "FrameDuration",
    "Units",
    "TimeZero",
    "InjectionStart",
    "ScanStart",
    "ImageDecayCorrected",
    "ImageDecayCorrectionTime",
    "TracerRadionuclide",
    "Manufacturer",
    "TracerName",
    "InjectedRadioactivity",
    "InjectedRadioactivityUnits",
)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Build the motion and no-motion datasets once; return (dir, truth, seconds) pairs."""
    out = {}
    for motion in (True, False):
        d = tmp_path_factory.mktemp(f"syn_motion{motion}")
        t0 = time.perf_counter()
        truth = make_synthetic(d, seed=0, motion=motion)
        out[motion] = (d, truth, time.perf_counter() - t0)
    return out


def _pet(d: Path, truth: SyntheticTruth) -> np.ndarray:
    return np.asarray(nib.load(d / truth.files["pet"]).dataobj)


def _world_centroid(img: nib.Nifti1Image, weights: np.ndarray) -> np.ndarray:
    ijk = np.argwhere(weights > 0)
    w = weights[weights > 0]
    return transform_points(img.affine, (ijk * w[:, None]).sum(0) / w.sum())


def test_builds_quickly_and_small(built):
    d, _, seconds = built[True]
    assert seconds < MAX_BUILD_S
    size = sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
    assert size < MAX_SIZE_BYTES


def test_expected_files_exist(built):
    d, truth, _ = built[True]
    top = [
        "dataset_description.json",
        "participants.tsv",
        "participants.json",
        "sub-01/sub-01_sessions.tsv",
        "README",
        ".bidsignore",
        "truth.json",
    ]
    for rel in [*top, *truth.files.values()]:
        assert (d / rel).is_file(), rel
    assert "**/ct" in (d / ".bidsignore").read_text().splitlines()
    desc = json.loads((d / "dataset_description.json").read_text())
    assert desc["BIDSVersion"] == "1.10.0"


def test_sidecars(built):
    d, truth, _ = built[True]
    pet_json = json.loads((d / truth.files["pet_json"]).read_text())
    for key in PET_SPEC10_FIELDS:
        assert key in pet_json, key
    assert pet_json["Units"] == "kBq/mL"
    assert truth.pet_units == "kBq/mL"
    assert pet_json["FrameDuration"] == list(FRAME_DURATIONS)
    assert pet_json["FrameTimesStart"] == truth.frame_times_start
    assert nib.load(d / truth.files["pet"]).shape == (48, 48, 48, len(FRAME_DURATIONS))
    ct_json = json.loads((d / truth.files["ct_json"]).read_text())
    assert ct_json["Modality"] == "CT" and ct_json["Units"] == "HU"
    assert json.loads((d / truth.files["t1w_json"]).read_text())


def test_bids_layout_indexes_one_pet_one_t1w(built):
    bids = pytest.importorskip("bids")
    d, _, _ = built[True]
    layout = bids.BIDSLayout(d)
    assert len(layout.get(suffix="pet", extension=".nii.gz")) == 1
    assert len(layout.get(suffix="T1w", extension=".nii.gz")) == 1
    assert layout.get_subjects() == ["01"]
    assert layout.get_sessions() == ["01"]


def test_truth_json_round_trip(built):
    d, truth, _ = built[True]
    loaded = SyntheticTruth.from_json(d / "truth.json")
    assert loaded.to_dict() == truth.to_dict()
    assert set(truth.conventions) >= {
        "pet_to_t1w_true",
        "motion.reference_to_frame_ras",
        "motion.frame_to_reference_ras",
    }


def test_truth_volumes_equal_voxel_counts(built):
    d, truth, _ = built[True]
    img = nib.load(d / truth.files["t1w_dseg"])
    dseg = np.asarray(img.dataobj)
    voxel_volume = float(np.prod(img.header.get_zooms()[:3]))
    for entry in truth.labels:
        count = int(np.sum(dseg == entry["label"]))
        assert truth.volumes_mm3[entry["name"]] == pytest.approx(count * voxel_volume)
    assert 130 <= truth.volumes_mm3["striatum"] <= 170
    assert 4 <= truth.volumes_mm3["tiny"] <= 12
    # the tiny compartment is below PET resolution: fewer than 8 PET voxel centres
    # (1.5 mm voxels) fall inside the 8 mm3 blob
    assert truth.pet_grid_voxel_counts["tiny"] < 8


def test_geometry_is_awkward_and_rigid(built):
    d, truth, _ = built[True]
    t1w_affine = nib.load(d / truth.files["t1w"]).affine
    assert np.allclose(t1w_affine, truth.affines["t1w"])
    assert not np.allclose(t1w_affine[:3, :3], np.diag(np.diag(t1w_affine[:3, :3])))
    assert np.allclose(
        nib.load(d / truth.files["ct"]).affine, nib.load(d / truth.files["pet"]).affine
    )
    P = truth.pet_to_t1w_true
    assert is_proper_rotation(P)
    assert np.allclose(P @ truth.t1w_to_pet_true, np.eye(4))
    assert np.linalg.norm(truth.pet_to_t1w_params["translation_mm"]) == pytest.approx(4.0)
    angle = np.degrees(np.arccos((np.trace(P[:3, :3]) - 1) / 2))
    assert angle == pytest.approx(5.0)


def test_pet_and_ct_headers_mimic_the_scanner(built):
    """LAS voxel storage (RAS world), PET fourth zoom 0, CT 4D with a trailing singleton."""
    d, truth, _ = built[True]
    pet, ct = nib.load(d / truth.files["pet"]), nib.load(d / truth.files["ct"])
    for img in (pet, ct):
        diag = np.diag(img.affine)[:3]
        assert list(np.sign(diag)) == [-1.0, -1.0, 1.0]
        assert nib.aff2axcodes(img.affine) == ("L", "P", "S")
        assert np.allclose(img.affine, truth.affines["pet"])
    assert pet.header.get_zooms()[3] == 0.0
    assert ct.ndim == 4 and ct.shape[3] == 1
    assert list(ct.shape) == truth.shapes["ct"]
    assert ct.header.get_zooms()[3] > 0
    # the world geometry is unchanged: the grid centre sits off the head centre in RAS
    centre = transform_points(pet.affine, (np.array(pet.shape[:3]) - 1) / 2)
    assert np.allclose(centre - truth.motion_centre_ras, [1.3, -2.1, 0.7])


def test_participant_and_session_weights(built):
    d, _, _ = built[True]
    participants = (d / "participants.tsv").read_text().splitlines()
    assert participants[0].split("\t")[-1] == "weight"
    assert 3.0 < float(participants[1].split("\t")[-1]) < 12.0
    sessions = (d / "sub-01" / "sub-01_sessions.tsv").read_text().splitlines()
    assert sessions[0].split("\t") == ["session_id", "weight"]
    assert sessions[1].split("\t")[0] == "ses-01"
    assert 3.0 < float(sessions[1].split("\t")[1]) < 12.0


def test_units_parameter_round_trip(built, tmp_path):
    d, truth, _ = built[True]
    bq = make_synthetic(tmp_path / "bq", seed=0, motion=True, units="Bq/mL")
    assert bq.pet_units == "Bq/mL"
    assert SyntheticTruth.from_json(tmp_path / "bq" / "truth.json").pet_units == "Bq/mL"
    assert bq.tacs_kbq_per_ml == truth.tacs_kbq_per_ml
    sidecar = json.loads((tmp_path / "bq" / bq.files["pet_json"]).read_text())
    assert sidecar["Units"] == "Bq/mL"
    np.testing.assert_allclose(_pet(tmp_path / "bq", bq), 1000 * _pet(d, truth), rtol=1e-6)
    with pytest.raises(ValueError, match="units"):
        make_synthetic(tmp_path / "bad", units="MBq/mL")


def test_t1w_and_pet_worlds_related_by_pet_to_t1w_true(built):
    """Each compartment's T1w-grid centroid, mapped through t1w_to_pet_true, is its PET centre."""
    d, truth, _ = built[True]
    img = nib.load(d / truth.files["t1w_dseg"])
    dseg = np.asarray(img.dataobj)
    for name in ("striatum", "wm"):
        label = next(e["label"] for e in truth.labels if e["name"] == name)
        centroid_t1w = _world_centroid(img, (dseg == label).astype(float))
        centroid_pet = transform_points(truth.t1w_to_pet_true, centroid_t1w)
        expected = truth.compartment_geometry[name]["centre_ras"]
        assert np.linalg.norm(centroid_pet - expected) < 0.3, name
    # a wrong direction would miss by about the 4 mm offset
    wrong = transform_points(truth.pet_to_t1w_true, centroid_t1w)
    assert np.linalg.norm(wrong - expected) > 3.0
    t1w = np.asarray(nib.load(d / truth.files["t1w"]).dataobj)
    means = {e["name"]: t1w[dseg == e["label"]].mean() for e in truth.labels}
    assert means["wm"] > means["gm"] > means["csf"] > means["background"]


def test_motion_truth(built):
    _, truth, _ = built[True]
    M = truth.reference_to_frame_ras
    assert len(M) == len(FRAME_DURATIONS)
    for f, (m, minv) in enumerate(zip(M, truth.frame_to_reference_ras, strict=True)):
        assert is_proper_rotation(m)
        assert np.allclose(m @ minv, np.eye(4))
        if f < 4:
            assert np.array_equal(m, np.eye(4))
        else:
            assert not np.allclose(m, np.eye(4))
    params = np.array(truth.motion_params)
    assert np.linalg.norm(params[:, :3], axis=1).max() <= 3.0
    assert np.linalg.norm(params[:, 3:], axis=1).max() <= 3.0
    steps = np.linalg.norm(np.diff(params, axis=0), axis=1)
    a, b = MOTION_STEP_FRAMES
    assert steps.argmax() == a - 1 and b == a + 1
    assert steps[a - 1] > 3 * np.delete(steps, a - 1).max()


def test_no_motion_gives_identity_transforms(built):
    _, truth, _ = built[False]
    for m in truth.reference_to_frame_ras + truth.frame_to_reference_ras:
        assert np.array_equal(m, np.eye(4))
    assert not np.allclose(truth.pet_to_t1w_true, np.eye(4))


def test_unmoved_frames_identical(built):
    (dm, tm, _), (dn, tn, _) = built[True], built[False]
    pet_m, pet_n = _pet(dm, tm), _pet(dn, tn)
    for f in range(4):
        assert np.array_equal(pet_m[..., f], pet_n[..., f])
    assert not np.array_equal(pet_m[..., -1], pet_n[..., -1])


def test_imposed_motion_direction(built):
    """The moved frame's activity centroid is the reference centroid carried by M_f."""
    (dm, tm, _), (dn, tn, _) = built[True], built[False]
    img = nib.load(dm / tm.files["pet"])
    pet_m, pet_n = _pet(dm, tm), _pet(dn, tn)
    for f in (8, 11):  # frames 9 and 12
        floor = 5.0  # kBq/mL, keeps background noise out of the centroid
        c_ref = _world_centroid(img, np.clip(pet_n[..., f] - floor, 0, None))
        c_mov = _world_centroid(img, np.clip(pet_m[..., f] - floor, 0, None))
        expected = transform_points(tm.reference_to_frame_ras[f], c_ref)
        assert np.linalg.norm(c_mov - expected) < 0.2
        wrong = transform_points(tm.frame_to_reference_ras[f], c_ref)
        assert np.linalg.norm(c_mov - wrong) > 1.0


def test_pet_values_match_truth_tacs(built):
    """Deep inside WM (PSF-free) late frames average to the truth TAC, in kBq/mL."""
    d, truth, _ = built[False]
    pet = _pet(d, truth)
    dseg = np.asarray(nib.load(d / truth.files["pet_dseg"]).dataobj)
    wm_label = next(e["label"] for e in truth.labels if e["name"] == "wm")
    core = ndimage.binary_erosion(dseg == wm_label, iterations=3)
    assert core.sum() > 200
    for f in range(6, len(FRAME_DURATIONS)):
        assert pet[core, f].mean() == pytest.approx(truth.tacs_kbq_per_ml["wm"][f], rel=0.03)
    # early short frames are visibly noisier than late long ones
    cv = pet[core].std(0) / pet[core].mean(0)
    assert cv[0] > 0.3 and cv[-1] < 0.1
    peak = np.argmax(truth.tacs_kbq_per_ml["csf"])
    assert truth.frame_mid_times[peak] == pytest.approx(30.0)
    assert 20 < max(truth.tacs_kbq_per_ml["striatum"]) < 300


def test_ct_values(built):
    d, truth, _ = built[True]
    ct = np.asarray(nib.load(d / truth.files["ct"]).dataobj)[..., 0]
    dseg = np.asarray(nib.load(d / truth.files["pet_dseg"]).dataobj)
    label = {e["name"]: e["label"] for e in truth.labels}
    assert ct[ndimage.binary_erosion(dseg == label["skull"])].mean() > 900
    assert abs(ct[ndimage.binary_erosion(dseg == label["wm"])].mean() - 40) < 5
    assert ct[0, 0, 0] < -950


def _digest(d: Path) -> dict[str, str]:
    return {
        str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(d.rglob("*"))
        if p.is_file()
    }


def test_reproducible_for_same_seed(built, tmp_path):
    d, _, _ = built[True]
    make_synthetic(tmp_path / "again", seed=0, motion=True)
    assert _digest(tmp_path / "again") == _digest(d)
    make_synthetic(tmp_path / "other", seed=1, motion=True)
    other = _digest(tmp_path / "other")
    assert (
        other["sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_pet.nii.gz"]
        != _digest(d)["sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_pet.nii.gz"]
    )


@pytest.mark.skipif(shutil.which("bids-validator") is None, reason="bids-validator not on PATH")
def test_bids_validator(built):
    d, _, _ = built[True]
    result = subprocess.run(["bids-validator", str(d)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
