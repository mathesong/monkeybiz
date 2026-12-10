"""The brain-mask refinement (monkeybiz.workflows.anat.brainmask, "Refinement").

Synthetic heads of concentric spheres: WM, GM and CSF inside the brain, then a dark
"bone" band and a bright "scalp" shell, with a warped template mask that bulges dorsally
through the bone into the scalp (a typical failure). The tissue
refinement runs the real Atropos (skipped without ANTs; under a second); the CT clip runs
on a synthetic skull with openings narrower than the closing, which it must close.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from monkeybiz.workflows.anat.brainmask import (
    CT_CLIP_ADVISORY,
    REFINEMENT_STAGE,
    brain_mask_qc,
    clip_brain_mask,
    guard_change,
    mask_from_posterior,
    refine_brain_mask,
    refinement_priors,
)
from monkeybiz.workflows.pet.ct import (
    closed_skull_interior,
    closed_skull_interior_mask,
    cranial_cavity,
)

ZOOMS = (1.0, 1.0, 1.0)
SHAPE = (48, 48, 48)
# Radii (mm) of the synthetic head: WM, GM, CSF (the brain), bone, scalp.
R_WM, R_GM, R_BRAIN, R_BONE, R_SCALP = 8.0, 12.0, 13.5, 16.0, 19.0
# T1w intensities, as tests/make_synthetic.py: WM, GM, CSF, bone, scalp.
T1W = {"wm": 850.0, "gm": 550.0, "csf": 180.0, "bone": 60.0, "scalp": 450.0}
# Refinement settings (the schema defaults) and Atropos settings (cynomolgus).
SETTINGS = {"dilation_mm": 3.0, "min_brain_posterior": 0.5, "closing_mm": 1.0,
            "max_change_frac": 0.25}  # fmt: skip
ATROPOS = {"fwhm_mm": 1.0, "prior_weight": 0.25, "iterations": 5,
           "convergence_threshold": 0.0, "mrf_smoothing": 0.1, "mrf_radius_vox": 1}  # fmt: skip


def _radius(shape=SHAPE, zooms=ZOOMS) -> tuple[np.ndarray, np.ndarray]:
    idx = np.indices(shape).astype(float)
    centre = (np.array(shape) - 1) / 2
    offsets = [(idx[i] - centre[i]) * zooms[i] for i in range(3)]
    return np.sqrt(sum(o**2 for o in offsets)), np.stack(offsets)


def _head(seed: int = 0, bulge: bool = True) -> dict:
    """The synthetic T1w, its compartments, the true brain and the warped mask."""
    from scipy import ndimage

    r, xyz = _radius()
    parts = {
        "wm": r < R_WM,
        "gm": (r >= R_WM) & (r < R_GM),
        "csf": (r >= R_GM) & (r < R_BRAIN),
        "bone": (r >= R_BRAIN) & (r < R_BONE),
        "scalp": (r >= R_BONE) & (r < R_SCALP),
    }
    t1w = np.zeros(SHAPE, np.float32)
    for name, where in parts.items():
        t1w[where] = T1W[name]
    t1w += np.random.default_rng(seed).normal(0, 15, SHAPE).astype(np.float32)
    brain = r < R_BRAIN
    warped = brain.copy()
    if bulge:  # dorsal (+z) bulge through the bone into the scalp
        warped |= (r < R_SCALP - 1) & (xyz[2] > 0) & (np.hypot(xyz[0], xyz[1]) < 7)
    # tissue priors where the tissue is (the bulge has none), smoothed like the template's
    priors = np.stack([parts["gm"], parts["wm"], parts["csf"]], -1).astype(np.float32)
    priors = np.stack([ndimage.gaussian_filter(priors[..., i], 0.42) for i in range(3)], -1)
    return {"t1w": t1w, "parts": parts, "brain": brain, "warped": warped, "priors": priors}


def _save(array, path: Path, zooms=ZOOMS) -> str:
    nib.Nifti1Image(np.asarray(array), np.diag([*zooms, 1.0])).to_filename(path)
    return str(path)


# ---------------------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------------------


def test_refinement_priors_add_an_other_class_from_the_shell():
    head = _head()
    from monkeybiz.workflows.anat.brainmask import dilate_mm

    band = dilate_mm(head["warped"], 3.0, ZOOMS)
    four = refinement_priors(head["priors"], head["warped"], band, 1.0, ZOOMS)
    assert four.shape == (*SHAPE, 4) and four.dtype == np.float32
    np.testing.assert_allclose(four[band].sum(axis=-1), 1.0, rtol=1e-5)
    assert np.all(four[~band] == 0)
    shell = band & ~head["warped"]
    assert four[shell, 3].mean() > 0.9  # the shell is "other"
    assert four[head["parts"]["wm"], 3].max() < 1e-3  # deep brain is not
    # the bulge has no tissue prior: inside the mask, near the shell, it is "other" too
    bulge = head["warped"] & ~head["brain"]
    assert four[bulge, 3].mean() > 0.5


def test_mask_from_posterior_fills_keeps_the_largest_component_and_closes():
    r, _ = _radius()
    posterior = (r < 10).astype(np.float32)
    posterior[r < 3] = 0.0  # a hole
    posterior[2:5, 2:5, 2:5] = 1.0  # a separate island
    mask = mask_from_posterior(posterior, 0.5, 1.0, ZOOMS)
    assert mask[r < 3].all()  # the hole is filled
    assert not mask[2:5, 2:5, 2:5].any()  # the island is gone
    notch = (r < 10) & ~((np.abs(np.indices(SHAPE)[0] - 23.5) < 1) & (r > 8))
    closed = mask_from_posterior(notch.astype(np.float32), 0.5, 1.5, ZOOMS)
    assert closed[r < 9].all()  # a two-voxel notch is closed (its deep part)
    assert not mask_from_posterior(notch.astype(np.float32), 0.5, 0.0, ZOOMS)[r < 9].all()


def test_guard_refuses_large_changes_and_a_new_drop_below_the_minimum():
    r, _ = _radius()
    before = r < 10  # 4.2 mL
    ok = guard_change(before, r < 9.7, 0.25, 0.0, ZOOMS)
    assert ok["accepted"] and ok["reason"] is None and 0 < ok["removed_frac"] < 0.25
    shrink = guard_change(before, r < 8, 0.25, 0.0, ZOOMS)  # removes about half
    assert not shrink["accepted"] and "removes" in shrink["reason"]
    grow = guard_change(before, r < 12, 0.25, 0.0, ZOOMS)
    assert not grow["accepted"] and "adds" in grow["reason"]
    assert guard_change(before, r < 12, 0.25, 0.0, ZOOMS, allow_growth=False)["accepted"]
    # below the species minimum: refused only when the step crosses it
    cross = guard_change(before, r < 9.7, 0.25, 4.0, ZOOMS)
    assert not cross["accepted"] and "below the species minimum" in cross["reason"]
    already = guard_change(r < 9, r < 8.8, 0.25, 4.0, ZOOMS)
    assert already["accepted"]
    assert not guard_change(before, np.zeros_like(before), 0.25, 0.0, ZOOMS)["accepted"]


def test_closed_interior_closes_openings_that_a_small_closing_leaves_open():
    r, xyz = _radius()
    bone = (r >= R_BRAIN) & (r < R_BONE)
    # a foramen magnum (5 mm radius, inferior) and two small foramina (1.5 mm)
    bone &= ~((xyz[2] < 0) & (np.hypot(xyz[0], xyz[1]) < 5))
    bone &= ~((xyz[0] > 0) & (np.hypot(xyz[1], xyz[2]) < 1.5))
    bone &= ~((xyz[1] < 0) & (np.hypot(xyz[0], xyz[2] - 4) < 1.5))
    cavity = r < R_BRAIN
    sealed = closed_skull_interior(bone, ZOOMS, 8.0)
    assert not (sealed & bone).any()
    dice = 2 * np.count_nonzero(sealed & cavity) / (sealed.sum() + cavity.sum())
    assert dice > 0.95, dice
    assert np.count_nonzero(sealed & ~(r < R_BONE)) == 0  # nothing outside the skull
    leaky = closed_skull_interior(bone, ZOOMS, 2.0)  # the foramen magnum stays open
    assert leaky.sum() < 0.1 * cavity.sum()
    assert not closed_skull_interior(np.zeros(SHAPE, bool), ZOOMS, 8.0).any()


# A skull with a neck canal: a 40 mm cavity (radius 20 mm) in 3 mm of bone, a foramen
# magnum of 10 mm diameter at the bottom and a bony canal of the same lumen below it,
# down to the edge of the image (1 mm grid).
CANAL_SHAPE = (64, 64, 84)
CANAL_CENTRE = (31.5, 31.5, 52.0)
R_CAVITY, R_LUMEN = 20.0, 5.0


def _canal_coords(step: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(x, y, z)`` in mm of the canal skull's voxel centres, on a grid of ``step`` mm
    (the 1 mm grid's voxel ``i`` spans ``i - 0.5`` to ``i + 0.5``)."""
    n = [int(round(d / step)) for d in CANAL_SHAPE]
    axes = [(np.arange(k) + 0.5) * step - 0.5 - c for k, c in zip(n, CANAL_CENTRE, strict=True)]
    return np.meshgrid(*axes, indexing="ij")


def _canal_skull(step: float = 1.0) -> dict:
    x, y, z = _canal_coords(step)
    r, rho = np.sqrt(x**2 + y**2 + z**2), np.hypot(x, y)
    bone = (r >= R_CAVITY) & (r < R_CAVITY + 3) & ~((z < 0) & (rho < R_LUMEN))
    bone |= (rho >= R_LUMEN) & (rho < R_LUMEN + 3) & (z < -15) & (r >= R_CAVITY)
    lumen = (rho < R_LUMEN) & (r >= R_CAVITY) & (z < 0)
    # a brain mask with a CSF margin that leaks 20 mm down the canal
    brain = r < R_CAVITY - 2
    leak = (rho < R_LUMEN - 0.5) & (z > -R_CAVITY - 20) & (z < -15)
    return {"bone": bone, "lumen": lumen, "cavity": r < R_CAVITY, "brain": brain,
            "mask": brain | leak, "z": z}  # fmt: skip


def test_cranial_cavity_cuts_the_canal_that_the_closed_interior_keeps():
    """The 8 mm closing joins the canal (narrower than twice the radius) to the closed
    interior; the opening keeps the cavity and cuts the canal off beyond the regrowth (16
    mm from the core, whose front is 12 mm from the centre: 8 mm below the skull base)."""
    skull = _canal_skull()
    closed = closed_skull_interior(skull["bone"], ZOOMS, 8.0)
    below = skull["lumen"] & (skull["z"] < -R_CAVITY - 10)  # 10 mm below the skull base
    assert np.count_nonzero(closed & below) > 0.9 * below.sum()  # the leak path
    cavity, reason = cranial_cavity(closed, skull["mask"], ZOOMS, 8.0, 16.0)
    assert reason is None and not (cavity & ~closed).any()  # only ever intersects
    assert np.count_nonzero(cavity & below) < 0.02 * below.sum()
    dice = 2 * np.count_nonzero(cavity & skull["cavity"]) / (cavity.sum() + skull["cavity"].sum())
    assert dice > 0.97, dice
    # 0 disables it; an opening wider than the cavity finds none
    assert np.array_equal(cranial_cavity(closed, skull["mask"], ZOOMS, 0.0, 0.0)[0], closed)
    none, why = cranial_cavity(closed, skull["mask"], ZOOMS, 25.0, 25.0)
    assert none is None and "is empty" in why


# A cavity with a narrow but connected tip: a 40 mm sphere (radius 20 mm) joined along
# +x to a tube 14 mm wide and 30 mm long (narrower than the 16 mm an 8 mm opening needs)
# and along -x to a canal 6 mm wide and 40 mm long, plus a pocket of interior beyond the
# skull, 4 mm from the sphere (within 16 mm in straight line, not connected).
R_SPHERE, TUBE_W, TUBE_L, CANAL_W, CANAL_L = 20.0, 14.0, 30.0, 6.0, 40.0


def _tipped_interior(zooms=ZOOMS) -> tuple[np.ndarray, list[np.ndarray]]:
    """The interior and the world coordinates (mm, the sphere centre at 0) of its voxels."""
    span = [(-R_SPHERE - CANAL_L - 4, R_SPHERE + TUBE_L + 4), (-R_SPHERE - 12, R_SPHERE + 4),
            (-R_SPHERE - 4, R_SPHERE + TUBE_L + 4)]  # fmt: skip
    axes = [np.arange(lo, hi + z / 2, z) for (lo, hi), z in zip(span, zooms, strict=True)]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    sphere = x**2 + y**2 + z**2 < R_SPHERE**2
    tube = (x >= 0) & (x < R_SPHERE + TUBE_L) & (np.hypot(y, z) < TUBE_W / 2)
    canal = (x <= 0) & (x > -R_SPHERE - CANAL_L) & (np.hypot(y, z) < CANAL_W / 2)
    pocket = (np.abs(x) < 3) & (y > -R_SPHERE - 9) & (y < -R_SPHERE - 4) & (np.abs(z) < 3)
    return sphere | tube | canal | pocket, [x, y, z]


def _reach(region: np.ndarray, coord: np.ndarray, sign: float) -> float:
    """How far (mm) ``region`` extends along ``sign`` times ``coord``."""
    return float((sign * coord[region]).max())


def _core_reach(interior, coord, zooms, opening_mm, sign) -> float:
    from scipy import ndimage

    core = ndimage.distance_transform_edt(np.pad(interior, 12), sampling=zooms)
    core = core[12:-12, 12:-12, 12:-12] > opening_mm
    return _reach(core, coord, sign)


@pytest.mark.parametrize("regrowth", [8.0, 16.0])
def test_cranial_cavity_regrows_the_tip_by_the_regrowth_distance(regrowth):
    """The 8 mm opening keeps only the sphere's core; the cavity then reaches the regrowth
    distance (geodesic, Euclidean) ahead of the core along the tube and the canal, so the
    regrowth, not the opening, decides how much of a narrow tip comes back; it never
    leaves the interior nor jumps through bone to a pocket nearby."""
    interior, (x, y, z) = _tipped_interior()
    sphere = x**2 + y**2 + z**2 < R_SPHERE**2
    mask = sphere
    cavity, reason = cranial_cavity(interior, mask, ZOOMS, 8.0, regrowth)
    assert reason is None and not (cavity & ~interior).any()
    core_tube = _core_reach(interior, x, ZOOMS, 8.0, 1.0)
    core_canal = _core_reach(interior, x, ZOOMS, 8.0, -1.0)
    assert core_tube < R_SPHERE and core_canal < R_SPHERE  # the core is the sphere's
    assert _reach(cavity, x, 1.0) == pytest.approx(core_tube + regrowth, abs=1.0)
    assert _reach(cavity, x, -1.0) == pytest.approx(core_canal + regrowth, abs=1.0)
    assert _reach(cavity, x, -1.0) < R_SPHERE + CANAL_L - 10  # the canal is still cut
    assert not cavity[y < -R_SPHERE - 3].any()  # the pocket beyond the skull stays out
    # the sphere comes back whole at 16 mm; at 8 mm the neighbour-step paths, longer than
    # the straight line off the axes (by up to about 8 %), leave part of its outer shell
    assert cavity[sphere].mean() > (0.99 if regrowth > 8.0 else 0.9)


def test_cranial_cavity_regrowth_is_in_world_units_on_anisotropic_voxels():
    """With 2 mm slices along z the regrowth is still 16 mm along x and along z."""
    zooms = (1.0, 1.0, 2.0)
    interior, (x, y, z) = _tipped_interior(zooms)
    # a second tube, along +z, of the same width
    tube_z = (z >= 0) & (np.hypot(x, y) < TUBE_W / 2)
    interior |= tube_z
    cavity, reason = cranial_cavity(interior, x**2 + y**2 + z**2 < R_SPHERE**2, zooms,
                                    8.0, 16.0)  # fmt: skip
    assert reason is None
    for coord in (x, z):
        core = _core_reach(interior, coord, zooms, 8.0, 1.0)
        assert _reach(cavity, coord, 1.0) == pytest.approx(core + 16.0, abs=2.0), coord


def test_cranial_cavity_rejects_a_regrowth_below_the_opening():
    interior, (x, y, z) = _tipped_interior()
    with pytest.raises(ValueError, match="cavity_regrowth_mm"):
        cranial_cavity(interior, interior, ZOOMS, 8.0, 4.0)
    # without an opening the regrowth is not used
    assert np.array_equal(cranial_cavity(interior, interior, ZOOMS, 0.0, 0.0)[0], interior)


def test_closed_interior_mask_carries_bone_from_a_fine_grid(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r, _ = _radius()
    ct = np.where((r >= R_BRAIN) & (r < R_BONE), 1000.0, 40.0).astype(np.float32)
    ct[r >= R_SCALP] = -1000.0
    fine = _save(ct[..., None], tmp_path / "ct.nii.gz")  # 4D with a trailing singleton
    coarse = nib.Nifti1Image(np.zeros((24, 24, 24), np.float32),
                             np.diag([2.0, 2.0, 2.0, 1.0]))  # fmt: skip
    coarse.affine[:3, 3] = 0.5  # voxel centres of the 2 mm grid on the 1 mm grid's world
    coarse = nib.Nifti1Image(coarse.get_fdata(), coarse.affine)
    coarse.to_filename(tmp_path / "grid.nii.gz")
    out = nib.load(closed_skull_interior_mask(fine, str(tmp_path / "grid.nii.gz"), 400.0, 8.0))
    volume = np.count_nonzero(np.asanyarray(out.dataobj)) * 8.0 / 1000.0
    cavity = 4 / 3 * np.pi * R_BRAIN**3 / 1000.0
    assert 0.7 * cavity < volume < 1.1 * cavity, (volume, cavity)


# ---------------------------------------------------------------------------------------
# The two steps (Function nodes)
# ---------------------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("Atropos") is None, reason="ANTs Atropos not on PATH")
def test_tissue_refinement_removes_the_scalp_of_a_dorsal_bulge(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    head = _head()
    t1w = _save(head["t1w"], tmp_path / "t1w.nii.gz")
    warped = _save(head["warped"].astype(np.uint8), tmp_path / "warped.nii.gz")
    priors = [_save(head["priors"][..., i], tmp_path / f"prior{i}.nii.gz") for i in range(3)]
    mask, candidate, qc_json = refine_brain_mask(
        t1w, warped, priors, SETTINGS["dilation_mm"], SETTINGS["min_brain_posterior"],
        SETTINGS["closing_mm"], SETTINGS["max_change_frac"], 0.0, **ATROPOS, num_threads=1,
    )  # fmt: skip
    qc = json.loads(Path(qc_json).read_text())
    refined = np.asanyarray(nib.load(mask).dataobj) > 0
    assert qc["accepted"] and qc["atropos_error"] is None
    assert np.array_equal(refined, np.asanyarray(nib.load(candidate).dataobj) > 0)
    brain, parts = head["brain"], head["parts"]
    assert np.count_nonzero(brain & ~refined) / brain.sum() < 0.01  # the brain is kept
    assert not (refined & parts["scalp"]).any()  # the bright scalp of the bulge is gone
    bulge = head["warped"] & ~brain
    assert np.count_nonzero(refined & bulge) < 0.4 * bulge.sum()  # dark bone may stay
    assert qc["removed_frac"] > 0.03 and qc["added_frac"] < 0.01

    # without a bulge the refinement changes almost nothing
    head = _head(bulge=False)
    _save(head["t1w"], tmp_path / "t1w.nii.gz")
    _save(head["warped"].astype(np.uint8), tmp_path / "warped.nii.gz")
    os.makedirs(tmp_path / "nobulge")
    monkeypatch.chdir(tmp_path / "nobulge")
    _, _, qc_json = refine_brain_mask(
        t1w, warped, priors, SETTINGS["dilation_mm"], SETTINGS["min_brain_posterior"],
        SETTINGS["closing_mm"], SETTINGS["max_change_frac"], 0.0, **ATROPOS, num_threads=1,
    )  # fmt: skip
    qc = json.loads(Path(qc_json).read_text())
    assert qc["accepted"] and qc["removed_frac"] < 0.01 and qc["added_frac"] < 0.01


@pytest.mark.skipif(shutil.which("Atropos") is None, reason="ANTs Atropos not on PATH")
def test_tissue_refinement_guard_keeps_the_warped_mask(tmp_path, monkeypatch):
    """A refinement that removes more than max_change_frac is not used."""
    monkeypatch.chdir(tmp_path)
    head = _head()
    t1w = _save(head["t1w"], tmp_path / "t1w.nii.gz")
    warped = _save(head["warped"].astype(np.uint8), tmp_path / "warped.nii.gz")
    priors = [_save(head["priors"][..., i], tmp_path / f"prior{i}.nii.gz") for i in range(3)]
    mask, candidate, qc_json = refine_brain_mask(
        t1w, warped, priors, 3.0, 0.5, 1.0, 0.02, 0.0, **ATROPOS, num_threads=1
    )
    qc = json.loads(Path(qc_json).read_text())
    assert not qc["accepted"] and "max_change_frac 0.02" in qc["reason"]
    used = np.asanyarray(nib.load(mask).dataobj) > 0
    assert np.array_equal(used, head["warped"])  # the warped mask is kept
    assert not np.array_equal(np.asanyarray(nib.load(candidate).dataobj) > 0, used)


def _interior_and_mask(tmp_path: Path) -> tuple[str, str, np.ndarray]:
    r, xyz = _radius()
    interior = (r < R_BRAIN).astype(np.float32)
    bulge = (r < R_SCALP - 1) & (xyz[2] > 0) & (np.hypot(xyz[0], xyz[1]) < 7)
    mask = (r < R_BRAIN) | bulge
    return (_save(interior, tmp_path / "interior.nii.gz"),
            _save(mask.astype(np.uint8), tmp_path / "mask.nii.gz"), r)  # fmt: skip


def test_ct_clip_removes_the_bulge_within_the_tolerance(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    interior, mask, r = _interior_and_mask(tmp_path)
    out, _, qc_json = clip_brain_mask(mask, interior, 1.0, 0.25, 0.0)
    qc = json.loads(Path(qc_json).read_text())
    clipped = np.asanyarray(nib.load(out).dataobj) > 0
    assert qc["accepted"] and 0 < qc["removed_frac"] < 0.25 and qc["added_frac"] == 0
    assert clipped[r < R_BRAIN].all()
    assert not clipped[r > R_BRAIN + 1.0 + 1e-6].any()  # the interior plus the tolerance
    assert qc["ct_interior_ml"] == pytest.approx((r < R_BRAIN).sum() / 1000.0)


def _canal_files(tmp_path: Path, step: float = 0.5) -> tuple[str, str, dict]:
    """The closed interior of the canal skull (computed at 1 mm, carried onto a ``step``
    mm T1w grid by nearest neighbour) and the leaking mask on that grid."""
    closed = closed_skull_interior(_canal_skull()["bone"], ZOOMS, 8.0)
    k = int(round(1.0 / step))
    fine = np.kron(closed, np.ones((k, k, k), bool)).astype(np.float32)
    skull = _canal_skull(step)
    zooms = (step,) * 3
    leak = _save(skull["mask"].astype(np.uint8), tmp_path / "leak.nii.gz", zooms)
    return _save(fine, tmp_path / "closed.nii.gz", zooms), leak, skull


def test_ct_clip_cavity_removes_a_leak_into_the_neck_canal(tmp_path, monkeypatch):
    """On a 0.5 mm T1w grid (the cavity at 1 mm): the leak down the canal goes, the brain
    stays, and the opening only ever intersects; 0 reproduces the closed-interior clip."""
    from scipy import ndimage

    from monkeybiz.workflows.anat.brainmask import dilate_mm, largest_component

    monkeypatch.chdir(tmp_path)
    interior, mask, skull = _canal_files(tmp_path)
    before = np.asanyarray(nib.load(mask).dataobj) > 0
    closed = np.asanyarray(nib.load(interior).dataobj) > 0
    out, _, qc_json = clip_brain_mask(mask, interior, 1.0, 0.25, 0.0, 8.0, 1.0, 16.0)
    qc = json.loads(Path(qc_json).read_text())
    clipped = np.asanyarray(nib.load(out).dataobj) > 0
    assert qc["accepted"] and qc["cavity_reason"] is None and qc["cavity_opening_mm"] == 8.0
    assert qc["cavity_regrowth_mm"] == 16.0
    assert clipped[skull["brain"]].all()  # the brain is kept
    # the canal leak is gone below the regrowth (16 mm from the core, whose front is 12 mm
    # from the centre), the tolerance and a working voxel: 12 mm under the base
    assert not clipped[skull["z"] < -R_CAVITY - 12].any()
    assert not (clipped & ~before).any()
    cavity_ml = 4 / 3 * np.pi * R_CAVITY**3 / 1000.0
    assert qc["cavity_ml"] == pytest.approx(cavity_ml, rel=0.05)
    assert qc["ct_interior_ml"] == qc["cavity_ml"] < qc["closed_interior_ml"]
    # the component of the closed interior that holds the mask (a few enclosed voxels of
    # the canal wall are not part of it)
    assert qc["closed_interior_ml"] == pytest.approx(closed.sum() * 0.125 / 1000.0, rel=0.02)
    assert qc["removed_ml"] == pytest.approx((before & ~clipped).sum() * 0.125 / 1000.0)
    assert qc["removed_ml"] > 0.5
    # cavity_opening_mm 0: the closed interior, as before the opening (the leak stays)
    os.makedirs(tmp_path / "zero")
    monkeypatch.chdir(tmp_path / "zero")
    out, _, qc_json = clip_brain_mask(mask, interior, 1.0, 0.25, 0.0, 0.0, 1.0)
    qc = json.loads(Path(qc_json).read_text())
    old = before & dilate_mm(closed, 1.0, (0.5,) * 3)
    old = ndimage.binary_fill_holes(largest_component(old)) & before
    assert np.array_equal(np.asanyarray(nib.load(out).dataobj) > 0, old)
    assert qc["cavity_ml"] is None and qc["cavity_reason"] is None
    assert qc["ct_interior_ml"] == qc["closed_interior_ml"]
    assert (np.asanyarray(nib.load(out).dataobj) > 0)[skull["z"] < -R_CAVITY - 15].any()
    # an opening that finds no cavity: the closed interior is used, with its reason
    os.makedirs(tmp_path / "wide")
    monkeypatch.chdir(tmp_path / "wide")
    _, _, qc_json = clip_brain_mask(mask, interior, 1.0, 0.25, 0.0, 25.0, 1.0, 25.0)
    qc = json.loads(Path(qc_json).read_text())
    assert qc["cavity_ml"] is None and "is empty" in qc["cavity_reason"]
    assert qc["ct_interior_ml"] == qc["closed_interior_ml"]


def test_ct_clip_guard_and_missing_interior(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    interior, mask, r = _interior_and_mask(tmp_path)
    before = np.asanyarray(nib.load(mask).dataobj) > 0
    # a misregistered interior: half of it overlaps the mask
    shifted = np.roll(np.asanyarray(nib.load(interior).dataobj), 12, axis=0)
    bad = _save(shifted, tmp_path / "shifted.nii.gz")
    out, _, qc_json = clip_brain_mask(mask, bad, 1.0, 0.25, 0.0)
    qc = json.loads(Path(qc_json).read_text())
    assert not qc["accepted"] and "removes" in qc["reason"]
    assert np.array_equal(np.asanyarray(nib.load(out).dataobj) > 0, before)
    # refused by the guard and by a failed registration check: both reasons, guard first
    off = _save(np.roll(r < R_BRAIN, 12, axis=0).astype(np.uint8), tmp_path / "off.nii.gz")
    _, _, qc_json = clip_brain_mask(mask, bad, 1.0, 0.25, 0.0, ct_skull_t1w=off,
                                    min_ct_dice=0.8, ct_volume_ratio=[0.8, 1.1])  # fmt: skip
    qc = json.loads(Path(qc_json).read_text())
    assert not qc["accepted"] and qc["registration_check"]["passed"] is False
    assert qc["reason"].index("removes") < qc["reason"].index("registration check failed")
    empty = _save(np.zeros(SHAPE, np.float32), tmp_path / "empty.nii.gz")
    os.makedirs(tmp_path / "empty")
    monkeypatch.chdir(tmp_path / "empty")
    out, _, qc_json = clip_brain_mask(mask, empty, 1.0, 0.25, 0.0)
    qc = json.loads(Path(qc_json).read_text())
    assert not qc["accepted"] and "no CT skull interior" in qc["reason"]
    assert np.array_equal(np.asanyarray(nib.load(out).dataobj) > 0, before)


def test_ct_clip_refused_when_the_registration_check_fails(tmp_path, monkeypatch):
    """A CT to T1w registration whose skull interior misses the mask: the clip keeps the
    mask, says why and records the failed check; an aligned one clips and passes."""
    monkeypatch.chdir(tmp_path)
    interior, mask, r = _interior_and_mask(tmp_path)
    before = np.asanyarray(nib.load(mask).dataobj) > 0
    # the registration's skull interior displaced by half the brain width
    shift = int(R_BRAIN)
    off = _save(np.roll(r < R_BRAIN, shift, axis=0).astype(np.uint8), tmp_path / "off.nii.gz")
    kw = {"min_ct_dice": 0.8, "ct_volume_ratio": [0.8, 1.1]}
    out, _, qc_json = clip_brain_mask(mask, interior, 1.0, 0.25, 0.0, ct_skull_t1w=off, **kw)
    qc = json.loads(Path(qc_json).read_text())
    assert np.array_equal(np.asanyarray(nib.load(out).dataobj) > 0, before)
    assert qc["accepted"] is False and "registration check" in qc["reason"]
    assert qc["registration_check"]["passed"] is False
    assert qc["registration_check"]["dice"] < 0.8
    os.makedirs(tmp_path / "aligned")
    monkeypatch.chdir(tmp_path / "aligned")
    good = _save((r < R_BRAIN).astype(np.uint8), tmp_path / "good.nii.gz")
    out, _, qc_json = clip_brain_mask(mask, interior, 1.0, 0.25, 0.0, ct_skull_t1w=good, **kw)
    qc = json.loads(Path(qc_json).read_text())
    assert qc["accepted"] is True and qc["registration_check"]["passed"] is True
    assert qc["registration_check"]["dice"] > 0.8
    assert not np.array_equal(np.asanyarray(nib.load(out).dataobj) > 0, before)
    # without the skull interior the check is not run
    _, _, qc_json = clip_brain_mask(mask, interior, 1.0, 0.25, 0.0)
    assert json.loads(Path(qc_json).read_text())["registration_check"] is None


def _oversized(tmp_path: Path, scale: float = 1.4) -> tuple[str, str, str, np.ndarray]:
    """The skull interior (the brain), a mask ``scale`` times its volume (an over-scaled
    extraction, also the template mask) and the registration's aligned skull interior."""
    r, _ = _radius()
    interior = _save((r < R_BRAIN).astype(np.float32), tmp_path / "interior.nii.gz")
    mask = _save((r < R_BRAIN * scale ** (1 / 3)).astype(np.uint8), tmp_path / "big.nii.gz")
    skull = _save((r < R_BRAIN).astype(np.uint8), tmp_path / "skull.nii.gz")
    return interior, mask, skull, r


# the registration check limits (cynomolgus) and a synthetic species range around the
# 10.3 mL brain of the synthetic head, widened by a margin of 0.1
CHECK = {"min_ct_dice": 0.8, "ct_volume_ratio": [0.8, 1.1]}


def _rescue_kw(mask: str, skull: str, lo: float, hi: float) -> dict:
    return {**CHECK, "ct_skull_t1w": skull, "template_mask": mask,
            "template_mask_ml_range": [lo * 0.9, hi * 1.1],
            "brain_volume_ml_range": [lo, hi]}  # fmt: skip


def test_ct_clip_lifts_the_cap_when_the_extraction_failed(tmp_path, monkeypatch):
    """A mask 40 % larger than the skull interior, its template mask above the range:
    the clip runs without the cap and without the volume ratio, and is accepted."""
    monkeypatch.chdir(tmp_path)
    interior, mask, skull, r = _oversized(tmp_path)
    out, _, qc_json = clip_brain_mask(mask, interior, 0.0, 0.25, 0.0,
                                      **_rescue_kw(mask, skull, 5.0, 12.0))  # fmt: skip
    qc = json.loads(Path(qc_json).read_text())
    assert qc["accepted"] is True and qc["extraction_failed"] is True
    assert qc["cap_lifted"] is True
    rescue = qc["rescue"]
    assert rescue["attempted"] is True and rescue["within_range"] is True
    assert rescue["removed_frac"] == pytest.approx(0.29, abs=0.02)
    assert rescue["clipped_ml"] == pytest.approx((r < R_BRAIN).sum() / 1000.0)
    assert rescue["range"] == [5.0, 12.0]
    assert qc["registration_check"]["volume_ratio_checked"] is False
    assert qc["registration_check"]["passed"] is True
    assert np.array_equal(np.asanyarray(nib.load(out).dataobj) > 0, r < R_BRAIN)
    # the same mask without the template mask: the 25 % guard (and the ratio) refuse it
    os.makedirs(tmp_path / "plain")
    monkeypatch.chdir(tmp_path / "plain")
    _, _, qc_json = clip_brain_mask(mask, interior, 0.0, 0.25, 0.0, ct_skull_t1w=skull,
                                    **CHECK)  # fmt: skip
    qc = json.loads(Path(qc_json).read_text())
    assert qc["accepted"] is False and qc["reason"].startswith("it removes")
    assert qc["cap_lifted"] is False and qc["extraction_failed"] is False
    assert qc["rescue"] is None
    assert qc["registration_check"]["volume_ratio_checked"] is True
    assert any("times the T1w brain mask" in m for m in qc["registration_check"]["problems"])


def test_ct_rescue_keeps_the_dice_guard(tmp_path, monkeypatch):
    """A failed extraction and a CT registration whose skull misses the mask: the skull
    Dice still refuses the clip, and no rescue is attempted."""
    monkeypatch.chdir(tmp_path)
    interior, mask, _, r = _oversized(tmp_path)
    before = np.asanyarray(nib.load(mask).dataobj) > 0
    off = _save(np.roll(r < R_BRAIN, int(R_BRAIN), axis=0).astype(np.uint8),
                tmp_path / "off.nii.gz")  # fmt: skip
    out, _, qc_json = clip_brain_mask(mask, interior, 0.0, 0.25, 0.0,
                                      **_rescue_kw(mask, off, 5.0, 12.0))  # fmt: skip
    qc = json.loads(Path(qc_json).read_text())
    assert qc["accepted"] is False and qc["cap_lifted"] is True
    assert qc["reason"].startswith("CT to T1w registration check failed")
    assert qc["rescue"]["attempted"] is False
    assert np.array_equal(np.asanyarray(nib.load(out).dataobj) > 0, before)


def test_ct_rescue_refused_when_the_clipped_mask_is_still_out_of_range(tmp_path,
                                                                       monkeypatch):
    """A skull interior larger than the species maximum: the clipped mask stays out of
    range, so the mask before the clip is kept and the reason says why."""
    monkeypatch.chdir(tmp_path)
    interior, mask, skull, _ = _oversized(tmp_path)
    before = np.asanyarray(nib.load(mask).dataobj) > 0
    out, _, qc_json = clip_brain_mask(mask, interior, 0.0, 0.25, 0.0,
                                      **_rescue_kw(mask, skull, 5.0, 9.0))  # fmt: skip
    qc = json.loads(Path(qc_json).read_text())
    assert qc["accepted"] is False
    assert qc["rescue"]["attempted"] is True and qc["rescue"]["within_range"] is False
    assert qc["reason"] == (f"rescue refused: the clipped mask is {qc['after_ml']:.1f} mL, "
                            "outside [5, 9] mL")  # fmt: skip
    assert np.array_equal(np.asanyarray(nib.load(out).dataobj) > 0, before)


def test_check_brain_volume_turns_a_rescue_into_a_rescue_warning(tmp_path, monkeypatch):
    """A failed extraction rescued by the clip: no failure, one counted rescue warning
    with the clipped volume and the removed percentage; without the clip QC the failure
    stays."""
    from monkeybiz.reports.core import warning_tier
    from monkeybiz.workflows.anat.brainmask import (
        BRAIN_EXTRACTION_FAILED,
        CT_RESCUE_WARNING,
        check_brain_volume,
    )

    monkeypatch.chdir(tmp_path)
    interior, mask, skull, r = _oversized(tmp_path)
    _, _, ct_qc = clip_brain_mask(mask, interior, 0.0, 0.25, 0.0,
                                  **_rescue_kw(mask, skull, 5.0, 12.0))  # fmt: skip
    final = _save((r < R_BRAIN).astype(np.uint8), tmp_path / "final.nii.gz")
    kw = {"template_mask": mask, "template_mask_margin_frac": 0.1}
    qc_json, warnings_json = check_brain_volume(final, [5.0, 12.0], ct_qc=ct_qc, **kw)
    qc = json.loads(Path(qc_json).read_text())
    assert qc["brain_extraction_failed"] is False and qc["within_range"] is True
    assert qc["template_mask_within_range"] is False
    assert qc["ct_rescue"] == json.loads(Path(ct_qc).read_text())["rescue"]
    (warning,) = [w for w in json.loads(Path(warnings_json).read_text())
                  if w["stage"] == "brain_extraction"]  # fmt: skip
    assert warning["message"].startswith(CT_RESCUE_WARNING)
    clipped, removed = qc["ct_rescue"]["clipped_ml"], qc["ct_rescue"]["removed_frac"]
    assert f"cut it to {clipped:.1f} mL ({100 * removed:.0f} % removed)" in warning["message"]
    assert warning["message"].endswith("check the brain mask panel.")
    assert warning_tier(warning["stage"], warning["message"]) == "warning"
    qc_json, warnings_json = check_brain_volume(final, [5.0, 12.0], **kw)
    assert json.loads(Path(qc_json).read_text())["brain_extraction_failed"] is True
    assert "ct_rescue" not in json.loads(Path(qc_json).read_text())
    (warning,) = json.loads(Path(warnings_json).read_text())
    assert warning["message"].startswith(BRAIN_EXTRACTION_FAILED)


def test_ct_rescue_needs_an_oversized_template_mask(tmp_path, monkeypatch):
    """A template mask below the widened range is a failure a clip cannot help: no
    rescue, the cap and the ratio kept, and the failure stands in check_brain_volume."""
    from monkeybiz.workflows.anat.brainmask import BRAIN_EXTRACTION_FAILED, check_brain_volume

    monkeypatch.chdir(tmp_path)
    interior, mask, skull, r = _oversized(tmp_path, scale=1.0)
    small = _save((r < R_BRAIN * 0.5).astype(np.uint8), tmp_path / "small.nii.gz")
    _, _, ct_qc = clip_brain_mask(mask, interior, 0.0, 0.25, 0.0,
                                  **_rescue_kw(small, skull, 5.0, 12.0))  # fmt: skip
    qc = json.loads(Path(ct_qc).read_text())
    assert qc["extraction_failed"] is True and qc["rescue_eligible"] is False
    assert "cannot grow" in qc["rescue_ineligible_reason"]
    assert qc["cap_lifted"] is False and qc["rescue"] is None
    assert qc["registration_check"]["volume_ratio_checked"] is True
    qc_json, warnings_json = check_brain_volume(mask, [5.0, 12.0], template_mask=small,
                                                template_mask_margin_frac=0.1,
                                                ct_qc=ct_qc)  # fmt: skip
    assert json.loads(Path(qc_json).read_text())["brain_extraction_failed"] is True
    (warning,) = json.loads(Path(warnings_json).read_text())
    assert warning["message"].startswith(BRAIN_EXTRACTION_FAILED)


def test_ct_rescue_refused_without_a_registration_check(tmp_path, monkeypatch):
    """No skull interior of the registration: no Dice guard, so no rescue."""
    monkeypatch.chdir(tmp_path)
    interior, mask, skull, _ = _oversized(tmp_path)
    before = np.asanyarray(nib.load(mask).dataobj) > 0
    kw = {**_rescue_kw(mask, skull, 5.0, 12.0), "ct_skull_t1w": None}
    out, _, qc_json = clip_brain_mask(mask, interior, 0.0, 0.25, 0.0, **kw)
    qc = json.loads(Path(qc_json).read_text())
    assert qc["accepted"] is False and qc["registration_check"] is None
    assert qc["reason"].startswith("rescue refused: no CT to T1w registration check")
    assert qc["rescue"]["attempted"] is False
    assert np.array_equal(np.asanyarray(nib.load(out).dataobj) > 0, before)


def test_check_brain_volume_keeps_the_failure_of_a_refused_rescue(tmp_path, monkeypatch):
    """A rescue tried and refused (the clipped mask still out of range): the failure
    warning stays and the attempt is recorded."""
    from monkeybiz.workflows.anat.brainmask import (
        BRAIN_EXTRACTION_FAILED,
        CT_RESCUE_WARNING,
        check_brain_volume,
    )

    monkeypatch.chdir(tmp_path)
    interior, mask, skull, _ = _oversized(tmp_path)
    _, _, ct_qc = clip_brain_mask(mask, interior, 0.0, 0.25, 0.0,
                                  **_rescue_kw(mask, skull, 5.0, 9.0))  # fmt: skip
    qc_json, warnings_json = check_brain_volume(mask, [5.0, 9.0], template_mask=mask,
                                                template_mask_margin_frac=0.1,
                                                ct_qc=ct_qc)  # fmt: skip
    qc = json.loads(Path(qc_json).read_text())
    assert qc["brain_extraction_failed"] is True
    assert qc["ct_rescue"]["attempted"] is True and qc["ct_rescue"]["within_range"] is False
    messages = [w["message"] for w in json.loads(Path(warnings_json).read_text())]
    assert any(m.startswith(BRAIN_EXTRACTION_FAILED) for m in messages)
    assert not any(m.startswith(CT_RESCUE_WARNING) for m in messages)


def test_check_brain_volume_of_a_ct_subject_without_a_failure_is_unchanged(tmp_path,
                                                                           monkeypatch):
    """A template mask within its range: the clip QC changes nothing in the verdict."""
    from monkeybiz.workflows.anat.brainmask import check_brain_volume

    monkeypatch.chdir(tmp_path)
    interior, mask, skull, r = _oversized(tmp_path, scale=1.0)
    _, _, ct_qc = clip_brain_mask(mask, interior, 1.0, 0.25, 0.0,
                                  **_rescue_kw(mask, skull, 5.0, 12.0))  # fmt: skip
    kw = {"template_mask": mask, "template_mask_margin_frac": 0.1}
    with_ct = check_brain_volume(mask, [5.0, 12.0], ct_qc=ct_qc, **kw)
    qc = json.loads(Path(with_ct[0]).read_text())
    assert qc["brain_extraction_failed"] is False and qc["ct_rescue"] is None
    assert json.loads(Path(with_ct[1]).read_text()) == []
    os.makedirs(tmp_path / "plain")
    monkeypatch.chdir(tmp_path / "plain")
    plain = json.loads(Path(check_brain_volume(mask, [5.0, 12.0], **kw)[0]).read_text())
    assert {k: v for k, v in qc.items() if k != "ct_rescue"} == plain


def test_brain_mask_qc_volumes_warnings_and_advisory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r, _ = _radius()
    template = _save((r < 12).astype(np.uint8), tmp_path / "template.nii.gz")
    final = _save((r < 11).astype(np.uint8), tmp_path / "final.nii.gz")

    def step(path, accepted, removed, reason=None):
        Path(path).write_text(json.dumps({
            "before_ml": 7.2, "after_ml": 7.2 * (1 - removed), "removed_frac": removed,
            "added_frac": 0.0, "accepted": accepted, "reason": reason}))  # fmt: skip
        return str(path)

    record = {"ct_file": "sub-01_ses-01_ct.nii.gz", "ct_session": "01", "ct_t1w_gap_years": 2.5}
    qc_json, warnings_json, meta, _ = brain_mask_qc(
        template, final, step(tmp_path / "t.json", True, 0.05),
        step(tmp_path / "c.json", True, 0.10), record, 0.05, SETTINGS,
    )  # fmt: skip
    qc = json.loads(Path(qc_json).read_text())
    n = (r < 12).sum()
    assert qc["template_mask_ml"] == pytest.approx(n / 1000.0)
    assert qc["brain_mask_removed_frac"] == pytest.approx(((r < 12) & ~(r < 11)).sum() / n)
    assert qc["tissue_applied"] and qc["ct_applied"] and qc["ct_removed_frac"] == 0.10
    assert qc["ct_record"]["ct_session"] == "01" and qc["settings"] == SETTINGS
    (advisory,) = json.loads(Path(warnings_json).read_text())
    assert advisory["stage"] == REFINEMENT_STAGE
    assert advisory["message"].startswith(CT_CLIP_ADVISORY)
    from monkeybiz.reports.core import warning_tier

    assert warning_tier(advisory["stage"], advisory["message"]) == "advisory"
    assert meta["BrainMaskRefinement"]["CTClipApplied"] is True
    assert "CT skull clip (sub-01_ses-01_ct.nii.gz) applied" in meta["Description"]

    # both steps refused: two counted warnings; no CT: no clip record
    _, warnings_json, meta, _ = brain_mask_qc(
        template, final, step(tmp_path / "t.json", False, 0.4, "it removes 0.4"),
        step(tmp_path / "c.json", False, 0.3, "it removes 0.3"), record, 0.05, SETTINGS,
    )  # fmt: skip
    warnings = json.loads(Path(warnings_json).read_text())
    assert len(warnings) == 2
    assert all(warning_tier(w["stage"], w["message"]) == "warning" for w in warnings)
    qc_json, warnings_json, meta, _ = brain_mask_qc(
        template, final, step(tmp_path / "t.json", True, 0.05), None, None, 0.05, SETTINGS
    )
    qc = json.loads(Path(qc_json).read_text())
    assert qc["ct"] is None and qc["ct_applied"] is None and qc["clipped_ml"] is None
    assert json.loads(Path(warnings_json).read_text()) == []
    assert "no CT clip (no CT)" in meta["Description"]
    _, _, meta, _ = brain_mask_qc(
        template, final, step(tmp_path / "t.json", True, 0.05), None, None, 0.05, SETTINGS,
        no_ct_reason="settings ct.available is false",
    )  # fmt: skip
    assert "no CT clip (settings ct.available is false)" in meta["Description"]


def test_brain_mask_qc_checks_the_interior_and_the_ct_registration(tmp_path, monkeypatch):
    """An open CT interior (above max_interior_ml) and a CT registration whose skull
    interior misses the mask are counted warnings; a good one records its check only.
    The clip advisory names both possible causes."""
    from monkeybiz.reports.core import warning_tier

    monkeypatch.chdir(tmp_path)
    r, _ = _radius()
    template = _save((r < 12).astype(np.uint8), tmp_path / "template.nii.gz")
    refined = _save((r < 11).astype(np.uint8), tmp_path / "refined.nii.gz")
    good = _save((r < 10.8).astype(np.uint8), tmp_path / "skull.nii.gz")
    off = _save(np.roll(r < 10.8, 9, axis=0).astype(np.uint8), tmp_path / "off.nii.gz")
    ct = {"before_ml": 5.6, "after_ml": 5.2, "removed_frac": 0.07, "added_frac": 0.0,
          "accepted": True, "reason": None, "ct_interior_ml": 700.0}  # fmt: skip
    (tmp_path / "c.json").write_text(json.dumps(ct))
    tissue = {"before_ml": 7.2, "after_ml": 5.6, "removed_frac": 0.2, "added_frac": 0.0,
              "accepted": True, "reason": None}  # fmt: skip
    (tmp_path / "t.json").write_text(json.dumps(tissue))
    kw = {"refined_mask": refined, "min_ct_dice": 0.8, "ct_volume_ratio": [0.8, 1.1]}
    record = {"ct_file": "ct.nii.gz"}
    qc_json, warnings_json, _, _ = brain_mask_qc(
        template, refined, str(tmp_path / "t.json"), str(tmp_path / "c.json"), record, 0.05,
        SETTINGS, max_interior_ml=600.0, ct_skull_t1w=good, **kw)  # fmt: skip
    qc = json.loads(Path(qc_json).read_text())
    assert qc["ct_interior_ml"] == 700.0 and qc["max_interior_ml"] == 600.0
    check = qc["ct_registration_check"]
    assert check["dice"] > 0.95 and 0.8 < check["ratio"] < 1.1 and check["min_ct_dice"] == 0.8
    warnings = json.loads(Path(warnings_json).read_text())
    tiers = sorted(warning_tier(w["stage"], w["message"]) for w in warnings)
    assert tiers == ["advisory", "warning"]  # the clip advisory, the open interior
    advisory = next(w for w in warnings if w["message"].startswith(CT_CLIP_ADVISORY))
    assert "tissue-refined" in advisory["message"]
    assert "brain-extraction registration" in advisory["message"]
    assert "CT to T1w registration" in advisory["message"]
    assert any("700 mL" in w["message"] for w in warnings)
    _, warnings_json, _, _ = brain_mask_qc(
        template, refined, str(tmp_path / "t.json"), str(tmp_path / "c.json"), record, 0.05,
        SETTINGS, max_interior_ml=800.0, ct_skull_t1w=off, **kw)  # fmt: skip
    failed = [w for w in json.loads(Path(warnings_json).read_text())
              if w["message"].startswith("Brain-mask CT clip")]  # fmt: skip
    assert failed and all(warning_tier(w["stage"], w["message"]) == "warning" for w in failed)
    assert any("Dice" in w["message"] for w in failed)


def test_brain_mask_qc_carries_the_clip_check_into_the_transform_sidecar(tmp_path,
                                                                        monkeypatch):
    """A clip refused by its own registration check: one warning naming the refused
    clip, the check taken from the clip QC, and the transform sidecar fields."""
    monkeypatch.chdir(tmp_path)
    r, _ = _radius()
    template = _save((r < 12).astype(np.uint8), tmp_path / "template.nii.gz")
    tissue = {"before_ml": 7.2, "after_ml": 7.0, "removed_frac": 0.03, "added_frac": 0.0,
              "accepted": True, "reason": None}  # fmt: skip
    (tmp_path / "t.json").write_text(json.dumps(tissue))
    check = {"dice": 0.41, "ct_skull_interior_ml": 6.5, "brain_ml": 7.0, "ratio": 0.93,
             "passed": False, "problems": ["Dice 0.410 (minimum 0.8)"], "min_ct_dice": 0.8,
             "ct_skull_to_brain_volume_ratio": [0.8, 1.1]}  # fmt: skip
    ct = {"before_ml": 7.0, "after_ml": 5.5, "removed_frac": 0.21, "added_frac": 0.0,
          "accepted": False, "reason": "CT to T1w registration check failed (Dice 0.410)",
          "registration_check": check}  # fmt: skip
    (tmp_path / "c.json").write_text(json.dumps(ct))
    start = {"start": "centroid"}
    qc_json, warnings_json, meta, ct_xfm_meta = brain_mask_qc(
        template, template, str(tmp_path / "t.json"), str(tmp_path / "c.json"),
        {"ct_file": "ct.nii.gz"}, 0.05, SETTINGS, ct_start=start)  # fmt: skip
    assert ct_xfm_meta == {
        "RegistrationCheck": {"Passed": False, "SkullDice": 0.41, "VolumeRatio": 0.93,
                              "MinSkullDice": 0.8, "VolumeRatioRange": [0.8, 1.1],
                              "VolumeRatioChecked": True},
        "ClipApplied": False,
    }  # fmt: skip
    (warning,) = json.loads(Path(warnings_json).read_text())
    assert warning["stage"] == REFINEMENT_STAGE
    assert "CT skull clip of the brain mask was not used" in warning["message"]
    assert "registration check failed" in warning["message"]
    qc = json.loads(Path(qc_json).read_text())
    assert qc["ct_registration_check"] == {**check, "start": start}
    assert meta["BrainMaskRefinement"]["CTClipApplied"] is False
    # a rescue (the cap lifted, the ratio not checked) that passed its Dice: a passing
    # check whose sidecar says the ratio was not checked, and an advisory that says why
    # the clip removed so much
    rescue = {**ct, "accepted": True, "reason": None, "removed_frac": 0.29,
              "cap_lifted": True,
              "registration_check": {**check, "dice": 0.83, "passed": True, "problems": [],
                                     "volume_ratio_checked": False}}  # fmt: skip
    (tmp_path / "r.json").write_text(json.dumps(rescue))
    _, warnings_json, _, ct_xfm_meta = brain_mask_qc(
        template, template, str(tmp_path / "t.json"), str(tmp_path / "r.json"),
        {"ct_file": "ct.nii.gz"}, 0.05, SETTINGS, ct_start=start)  # fmt: skip
    assert ct_xfm_meta["RegistrationCheck"]["Passed"] is True
    assert ct_xfm_meta["RegistrationCheck"]["VolumeRatioChecked"] is False
    assert ct_xfm_meta["ClipApplied"] is True
    (advisory,) = json.loads(Path(warnings_json).read_text())
    assert advisory["message"].startswith(CT_CLIP_ADVISORY)
    assert "change cap was lifted" in advisory["message"]
    # no CT: no transform sidecar fields
    _, _, _, ct_xfm_meta = brain_mask_qc(
        template, template, str(tmp_path / "t.json"), None, None, 0.05, SETTINGS)
    assert ct_xfm_meta == {}


def test_brain_mask_qc_records_the_cavity_and_warns_without_one(tmp_path, monkeypatch):
    """The QC carries the closed interior, the cavity, the opening and the mL removed;
    a clip whose opening found no cavity is a counted warning naming the setting."""
    from monkeybiz.reports.core import warning_tier

    monkeypatch.chdir(tmp_path)
    r, _ = _radius()
    template = _save((r < 12).astype(np.uint8), tmp_path / "template.nii.gz")
    tissue = {"before_ml": 7.2, "after_ml": 7.0, "removed_frac": 0.03, "added_frac": 0.0,
              "accepted": True, "reason": None}  # fmt: skip
    (tmp_path / "t.json").write_text(json.dumps(tissue))
    ct = {"before_ml": 7.0, "after_ml": 6.8, "removed_frac": 0.03, "added_frac": 0.0,
          "accepted": True, "reason": None, "removed_ml": 0.2, "closed_interior_ml": 311.0,
          "cavity_ml": 74.0, "cavity_opening_mm": 8.0, "cavity_regrowth_mm": 16.0,
          "cavity_reason": None, "ct_interior_ml": 74.0}  # fmt: skip
    (tmp_path / "c.json").write_text(json.dumps(ct))
    qc_json, warnings_json, _, _ = brain_mask_qc(
        template, template, str(tmp_path / "t.json"), str(tmp_path / "c.json"),
        {"ct_file": "ct.nii.gz"}, 0.05, SETTINGS, max_interior_ml=250.0)  # fmt: skip
    qc = json.loads(Path(qc_json).read_text())
    keys = ("ct_closed_interior_ml", "ct_cavity_ml", "cavity_opening_mm",
            "cavity_regrowth_mm", "ct_removed_ml", "ct_interior_ml")  # fmt: skip
    assert [qc[k] for k in keys] == [311.0, 74.0, 8.0, 16.0, 0.2, 74.0]
    assert json.loads(Path(warnings_json).read_text()) == []  # 74 mL is within 250 mL
    ct.update(cavity_ml=None, cavity_reason="the closed interior eroded by 8 mm is empty",
              ct_interior_ml=311.0)  # fmt: skip
    (tmp_path / "c.json").write_text(json.dumps(ct))
    _, warnings_json, _, _ = brain_mask_qc(
        template, template, str(tmp_path / "t.json"), str(tmp_path / "c.json"),
        {"ct_file": "ct.nii.gz"}, 0.05, SETTINGS, max_interior_ml=250.0)  # fmt: skip
    warnings = json.loads(Path(warnings_json).read_text())
    assert len(warnings) == 2
    assert all(warning_tier(w["stage"], w["message"]) == "warning" for w in warnings)
    assert any("found no cranial cavity" in w["message"] and "cavity_opening_mm" in w["message"]
               for w in warnings)  # fmt: skip
    assert any("closed skull interior of the brain-mask clip is 311 mL" in w["message"]
               for w in warnings)  # fmt: skip
