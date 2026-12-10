"""The head-cap start of the T1w head-pose search (monkeybiz.workflows.anat.headcap).

On a T1w whose field of view takes in the face and a long neck, the intensity centre of
mass lies far below the brain, and an ``antsAI`` search started there can settle on the
neck. The head cap (the top of the Otsu head mask along the world superior axis) lies on
the brain, and a copy of the search image cut to a sphere around it starts the search
there. The phantom is a brain (two nested ellipsoids) on top of a long neck block,
:func:`_head_and_neck`; the unit tests need no ANTs, the ``slow`` ones run ``antsAI`` and
the orientation check.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess

import nibabel as nib
import numpy as np
import pytest

from monkeybiz.conf import load_config
from monkeybiz.workflows.anat.headcap import (
    crop_sphere,
    head_cap_centre,
    head_cap_start,
    head_mask,
)

CFG = load_config("cynomolgus")
#: The phantom: world grid (mm, RAS, axis-aligned) and its lower corner.
GRID_MM = (160.0, 160.0, 220.0)
GRID_ORIGIN_MM = (-80.0, -80.0, -120.0)
BRAIN_CENTRE = np.array([0.0, 0.0, 60.0])
BRAIN_AXES_MM = (25.0, 30.0, 22.0)
INNER_AXES_MM = (15.0, 18.0, 12.0)
NECK_HALF_WIDTH_MM = 15.0
NECK_Z_MM = (-110.0, 42.0)
NOISE_SD = 0.02
SEED = 0
DEPTH_MM = 50.0
RADIUS_MM = 50.0
#: The oblique-header case: the grid's tilt and a cap shallow enough to show its axis.
OBLIQUE_TILT_DEG = 20.0
SHALLOW_DEPTH_MM = 10.0


def _world(affine: np.ndarray, shape) -> np.ndarray:
    """World (RAS) coordinates of every voxel centre, shape ``(*shape, 3)``."""
    ijk = np.indices(shape).reshape(3, -1).T
    return (ijk @ affine[:3, :3].T + affine[:3, 3]).reshape(*shape, 3)


def _world_distance(affine: np.ndarray, shape, point: np.ndarray) -> np.ndarray:
    return np.linalg.norm(_world(affine, shape) - point, axis=-1)


def _world_com(data: np.ndarray, affine: np.ndarray) -> np.ndarray:
    weights = np.clip(data, 0, None)
    world = _world(affine, data.shape)
    return (world * weights[..., None]).reshape(-1, 3).sum(0) / weights.sum()


def _ellipsoid(world: np.ndarray, centre: np.ndarray, axes) -> np.ndarray:
    return (((world - centre) / np.asarray(axes)) ** 2).sum(-1) <= 1.0


def _head_and_neck(zooms=(2.0, 2.0, 2.0), neck: bool = True, tilt_deg: float = 0.0):
    """A brain on a long neck: ``(data, affine, brain centre)``. ``tilt_deg`` turns the
    voxel grid about the left-right axis through its centre (an oblique header); the
    phantom stays upright in the world."""
    zooms = np.asarray(zooms, dtype=float)
    shape = tuple(int(round(g / z)) for g, z in zip(GRID_MM, zooms, strict=True))
    affine = np.diag([*zooms, 1.0])
    affine[:3, 3] = np.asarray(GRID_ORIGIN_MM) + zooms / 2
    if tilt_deg:
        t = np.radians(tilt_deg)
        turn = np.eye(4)
        turn[1:3, 1:3] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
        centre = np.asarray(GRID_ORIGIN_MM) + np.asarray(GRID_MM) / 2
        turn[:3, 3] = centre - turn[:3, :3] @ centre
        affine = turn @ affine
    world = _world(affine, shape)
    data = np.random.default_rng(SEED).normal(0.0, NOISE_SD, shape).astype(np.float32)
    if neck:
        block = ((np.abs(world[..., 0]) <= NECK_HALF_WIDTH_MM)
                 & (np.abs(world[..., 1]) <= NECK_HALF_WIDTH_MM)
                 & (world[..., 2] >= NECK_Z_MM[0]) & (world[..., 2] <= NECK_Z_MM[1]))  # fmt: skip
        data[block] = 1.0
    data[_ellipsoid(world, BRAIN_CENTRE, BRAIN_AXES_MM)] = 1.0
    data[_ellipsoid(world, BRAIN_CENTRE, INNER_AXES_MM)] = 1.5
    return data, affine, BRAIN_CENTRE.copy()


def _reorder_ria(data: np.ndarray, affine: np.ndarray):
    """The same image with voxel axes right, inferior, anterior (same world)."""
    nk = data.shape[2]
    out = np.ascontiguousarray(data.transpose(0, 2, 1)[:, ::-1, :])
    zx, zy, zz = affine[0, 0], affine[1, 1], affine[2, 2]
    tx, ty, tz = affine[:3, 3]
    new = np.array([[zx, 0, 0, tx], [0, 0, zy, ty], [0, -zz, 0, zz * (nk - 1) + tz],
                    [0, 0, 0, 1.0]])  # fmt: skip
    return out, new


def _save(data: np.ndarray, affine: np.ndarray, path) -> str:
    img = nib.Nifti1Image(data, affine)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    img.to_filename(str(path))
    return str(path)


# --------------------------------------------------------------------------------------
# The head cap and the crop (no ANTs)
# --------------------------------------------------------------------------------------


def test_head_mask_is_the_filled_largest_component():
    data, affine, _ = _head_and_neck()
    data[2:4, 2:4, 2:4] = 1.0  # a separate speck: not the head
    mask = head_mask(data)
    assert mask.dtype == bool
    assert not mask[2:4, 2:4, 2:4].any()
    world = _world(affine, data.shape)
    assert mask[_ellipsoid(world, BRAIN_CENTRE, BRAIN_AXES_MM)].all()
    assert not head_mask(np.zeros((5, 5, 5))).any()
    assert not head_mask(np.full((5, 5, 5), 3.0)).any()


def test_head_cap_centre_finds_the_brain_above_a_neck():
    data, affine, brain = _head_and_neck()
    com = _world_com(data, affine)
    assert brain[2] - com[2] > 25  # the defect: the centre of mass is far below the brain
    centre = head_cap_centre(data, affine, DEPTH_MM)
    assert np.linalg.norm(centre - brain) < 5.0


def test_crop_sphere_is_zero_outside_and_unchanged_inside():
    data, affine, brain = _head_and_neck()
    out = crop_sphere(data, affine, brain, RADIUS_MM)
    dist = _world_distance(affine, data.shape, brain)
    assert out.shape == data.shape and out.dtype == data.dtype
    assert np.all(out[dist > RADIUS_MM] == 0)
    assert np.array_equal(out[dist <= RADIUS_MM], data[dist <= RADIUS_MM])


def test_head_cap_centre_without_a_neck():
    data, affine, brain = _head_and_neck(neck=False)
    assert np.linalg.norm(head_cap_centre(data, affine, DEPTH_MM) - brain) < 5.0


def test_head_cap_uses_the_world_superior_axis():
    data, affine, brain = _head_and_neck(zooms=(0.5 * 4, 1.0 * 4, 0.5 * 4))  # anisotropic
    ria_data, ria_affine = _reorder_ria(data, affine)  # voxel axes R, I, A, same world
    assert np.allclose(_world_com(ria_data, ria_affine), _world_com(data, affine))
    assert head_cap_centre(ria_data, ria_affine, DEPTH_MM) == pytest.approx(
        head_cap_centre(data, affine, DEPTH_MM), abs=1e-6
    )
    assert np.linalg.norm(head_cap_centre(ria_data, ria_affine, DEPTH_MM) - brain) < 5.0
    # an oblique header: the voxel grid turned by 20 degrees about the left-right axis,
    # the head upright in the world. A shallow cap shows the axis: along the world
    # superior axis it agrees with the upright grid within a voxel; along the tilted voxel
    # axis it would lie about 9 mm posterior.
    obl_data, obl_affine, _ = _head_and_neck(tilt_deg=OBLIQUE_TILT_DEG)
    assert head_cap_centre(obl_data, obl_affine, SHALLOW_DEPTH_MM) == pytest.approx(
        head_cap_centre(*_head_and_neck()[:2], SHALLOW_DEPTH_MM), abs=1.5
    )
    assert np.linalg.norm(head_cap_centre(obl_data, obl_affine, DEPTH_MM) - brain) < 5.0


def test_head_cap_centre_of_an_empty_image_is_none():
    assert head_cap_centre(np.zeros((6, 6, 6)), np.eye(4), DEPTH_MM) is None


def test_head_cap_start_falls_back_on_an_empty_image(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = _save(np.zeros((20, 20, 20), np.float32), np.eye(4), tmp_path / "z.nii.gz")
    image, record = head_cap_start(path, [], {"start": "centre of mass"}, "head_cap",
                                   DEPTH_MM, RADIUS_MM)  # fmt: skip
    assert image == path and record["mode"] == "centre_of_mass" and record["fallback"]
    assert record["crop_centre_ras"] is None and record["start"] == "centre of mass"
    json.dumps(record, allow_nan=False)  # the record goes into a JSON file


def test_head_cap_start_records_the_start(tmp_path, monkeypatch):
    """The cropped copy is written; the crop centre lies on the brain and the start point
    is the intensity centre of mass of the written image; a pose file maps both points
    into the T1w world."""
    from monkeybiz.transforms.convert import matrix_to_itk_affine, ras_to_lps
    from monkeybiz.workflows.pet.coreg import centre_of_mass_ras

    monkeypatch.chdir(tmp_path)
    data, affine, brain = _head_and_neck()
    path = _save(data, affine, tmp_path / "lowres.nii.gz")
    rec = {"start": "centre of mass", "rotation_deg": 0.0, "reason": "no orientation check"}
    image, record = head_cap_start(path, [], rec, "head_cap", DEPTH_MM, RADIUS_MM)
    assert image == str(tmp_path / "t1w_lowres_search.nii.gz")
    written = nib.load(image)
    assert np.allclose(written.affine, affine)
    dist = _world_distance(affine, data.shape, np.asarray(record["crop_centre_ras"]))
    assert np.all(np.asanyarray(written.dataobj)[dist > RADIUS_MM] == 0)
    assert {k: record[k] for k in rec} == rec
    assert record["mode"] == "head_cap" and record["fallback"] is None
    assert record["head_cap_depth_mm"] == DEPTH_MM and record["crop_radius_mm"] == RADIUS_MM
    assert record["offset_mm"] == [0.0, 0.0, 0.0]
    assert np.linalg.norm(np.asarray(record["crop_centre_ras"]) - brain) < 5.0
    start = np.asarray(record["start_point_ras"])
    assert np.allclose(start, centre_of_mass_ras(image), atol=1e-4)
    # the search now starts near the brain (the top of the neck is inside the sphere)
    assert abs(start[2] - brain[2]) < 15.0 < brain[2] - _world_com(data, affine)[2]
    json.dumps(record, allow_nan=False)

    # A pose start (posed copy world -> T1w world: 90 degrees about z) moves both points.
    pose = np.array([[0.0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    xfm = str(tmp_path / "orientation_pose.txt")
    matrix_to_itk_affine(ras_to_lps(pose), xfm)
    _, posed = head_cap_start(path, [xfm], rec, "head_cap", DEPTH_MM, RADIUS_MM,
                              out_name="posed.nii.gz")  # fmt: skip
    for key in ("crop_centre_ras", "start_point_ras"):
        assert np.allclose(posed[key], pose[:3, :3] @ np.asarray(record[key]), atol=1e-4)

    # An offset moves the crop centre by that many mm (in the search image's world).
    _, moved = head_cap_start(path, [], rec, "head_cap", DEPTH_MM, RADIUS_MM,
                              offset_mm=[0, 0, -25], out_name="moved.nii.gz")  # fmt: skip
    assert moved["offset_mm"] == [0.0, 0.0, -25.0]
    assert np.allclose(np.asarray(moved["crop_centre_ras"]),
                       np.asarray(record["crop_centre_ras"]) + [0, 0, -25])  # fmt: skip


def test_centre_of_mass_mode_passes_the_image_through(tmp_path, monkeypatch):
    from monkeybiz.workflows.pet.coreg import centre_of_mass_ras

    monkeypatch.chdir(tmp_path)
    data, affine, _ = _head_and_neck()
    path = _save(data, affine, tmp_path / "lowres.nii.gz")
    rec = {"start": "centre of mass"}
    image, record = head_cap_start(path, [], rec, "centre_of_mass", DEPTH_MM, RADIUS_MM)
    assert image == path and record["crop_centre_ras"] is None
    assert record["mode"] == "centre_of_mass" and record["fallback"] is None
    assert np.allclose(record["start_point_ras"], centre_of_mass_ras(path), atol=1e-4)
    assert not (tmp_path / "t1w_lowres_search.nii.gz").exists()
    # with an offset (the retries): a crop around the centre of mass plus the offset
    image, record = head_cap_start(path, [], rec, "centre_of_mass", DEPTH_MM, RADIUS_MM,
                                   offset_mm=[0, 0, 25])  # fmt: skip
    assert image == str(tmp_path / "t1w_lowres_search.nii.gz")
    assert np.allclose(record["crop_centre_ras"],
                       centre_of_mass_ras(path) + [0, 0, 25], atol=1e-4)  # fmt: skip


def test_unknown_mode_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data, affine, _ = _head_and_neck()
    path = _save(data, affine, tmp_path / "lowres.nii.gz")
    with pytest.raises(ValueError, match="head_cap"):
        head_cap_start(path, [], {}, "brain", DEPTH_MM, RADIUS_MM)


# --------------------------------------------------------------------------------------
# The search from the head cap, and the orientation check with the crop (ANTs)
# --------------------------------------------------------------------------------------

needs_ants = pytest.mark.skipif(shutil.which("antsAI") is None, reason="ANTs antsAI not on PATH")
#: The phantom template: the brain ellipsoid pair alone on a 1 mm grid.
TEMPLATE_GRID_MM = (90.0, 100.0, 80.0)
ANTS_SEED = "1"


def _template(tmp_path) -> tuple[str, str]:
    """The phantom template head (brain only, centred on the world origin) and its mask."""
    shape = tuple(int(g) for g in TEMPLATE_GRID_MM)
    affine = np.eye(4)
    affine[:3, 3] = -(np.asarray(shape) - 1) / 2
    world = _world(affine, shape)
    outer = _ellipsoid(world, np.zeros(3), BRAIN_AXES_MM)
    data = np.where(outer, 1.0, 0.0).astype(np.float32)
    data[_ellipsoid(world, np.zeros(3), INNER_AXES_MM)] = 1.5
    head = _save(data, affine, tmp_path / "template_T1w.nii.gz")
    mask = _save(outer.astype(np.uint8), affine, tmp_path / "template_mask.nii.gz")
    return head, mask


@pytest.mark.slow
@needs_ants
def test_search_from_head_cap_lands_on_the_brain(tmp_path, monkeypatch):
    from nipype.interfaces import ants

    from monkeybiz.workflows.anat.brainmask import search_interface_kwargs

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTS_RANDOM_SEED", ANTS_SEED)
    head, mask = _template(tmp_path)
    init = CFG.species.normalisation.brain_extraction.initialisation
    lowres = f"{float(init.resolution_mm):g}"
    fixed = str(tmp_path / "template_lowres.nii.gz")
    subprocess.run(["ResampleImageBySpacing", "3", head, fixed, lowres, lowres, lowres, "1"],
                   check=True, capture_output=True)  # fmt: skip
    data, affine, brain = _head_and_neck()
    moving = _save(data, affine, tmp_path / "phantom.nii.gz")
    search_image, record = head_cap_start(
        moving, [], {"start": "centre of mass"}, str(init.start),
        float(init.head_cap_depth_mm), float(init.crop_radius_mm),
    )
    assert record["mode"] == "head_cap"
    ai = ants.AI(**search_interface_kwargs(CFG, init), fixed_image=fixed,
                 moving_image=search_image)  # fmt: skip
    xfm = ai.run().outputs.output_transform
    warped = str(tmp_path / "warped_mask.nii.gz")
    subprocess.run(["antsApplyTransforms", "-d", "3", "-i", mask, "-r", moving, "-o", warped,
                    "-n", "GenericLabel", "-t", f"[{xfm},1]"],
                   check=True, capture_output=True, env={**os.environ})  # fmt: skip
    out = np.asanyarray(nib.load(warped).dataobj) > 0
    volume_ml = out.sum() * abs(np.linalg.det(affine[:3, :3])) / 1000.0
    lo, hi = CFG.species.brain_volume_ml_range
    assert lo <= volume_ml <= hi
    world = _world(affine, data.shape)
    assert np.linalg.norm(world[out].mean(axis=0) - brain) < 5.0
    truth = _ellipsoid(world, brain, BRAIN_AXES_MM)
    dice = 2 * (out & truth).sum() / (out.sum() + truth.sum())
    assert dice >= 0.8


@pytest.mark.slow
@needs_ants
def test_rotated_header_is_detected_with_the_head_cap_crop(synthetic_bids, tmp_path,
                                                           monkeypatch):  # fmt: skip
    """As tests/test_orientation.py::test_rotated_header_is_detected_and_corrected, with
    every start cut around its own head cap."""
    from tests.test_orientation import (
        R_TRUE,
        _check,
        asymmetric_t1w,
        axis_aligned_template,
        rotated_copy,
    )

    t1w = next(synthetic_bids.glob("sub-01/ses-01/anat/*_T1w.nii.gz"))
    truth = next(synthetic_bids.glob("truth/*_space-T1w_dseg.nii.gz"))
    asym = asymmetric_t1w(t1w, truth, tmp_path / "sub-01_ses-01_T1w.nii.gz")
    template = axis_aligned_template(asym, tmp_path / "asym_template.nii.gz")
    (tmp_path / "rot").mkdir()
    rotated = rotated_copy(asym, tmp_path / "rot" / "sub-01_ses-01_T1w.nii.gz")
    out, qc, warnings, _ = _check(rotated, template, tmp_path / "work", monkeypatch,
                                  start="head_cap", head_cap_depth_mm=DEPTH_MM,
                                  crop_radius_mm=RADIUS_MM)  # fmt: skip
    assert qc["decision"] == "rotated" and qc["applied"] is True
    assert qc["rotation"] == R_TRUE.astype(int).tolist()
    assert qc["margin"] > CFG.species.orientation_check.min_margin
    assert all(s["crop_centre_ras"] is not None for s in qc["starts"])
    assert len(warnings) == 1
