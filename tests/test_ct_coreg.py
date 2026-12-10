"""Fast tests of the CT and PET coregistration workflows (build, helpers; no ANTs runs)."""

from __future__ import annotations

import json

import nibabel as nib
import numpy as np
import pytest

from monkeybiz.conf import load_config
from monkeybiz.transforms.convert import (
    itk_affine_to_matrix,
    lps_to_ras,
    matrix_to_itk_affine,
    ras_to_lps,
    transform_points,
)
from monkeybiz.transforms.registry import CT, PETREF, T1W, WorkflowOutput
from monkeybiz.workflows.pet.coreg import (
    ANAT2PETREF_XFM,
    PETREF2ANAT_XFM,
    coreg_qc,
    init_pet_coreg_wf,
    linear_xfm_files,
    rigid_registration_parameters,
)
from monkeybiz.workflows.pet.ct import (
    CT2ANAT_XFM,
    PETREF2CT_XFM,
    centroid_init,
    ct_head_mask,
    ct_mem_gb,
    downsample_ct,
    header_residual,
    init_ct_coreg_wf,
    mask_centroid_ras,
    pet_to_ct_transform,
    skull_interior,
    skull_interior_mask,
    squeeze_image,
    start_rotations,
    window_ct,
)

CFG = load_config("cynomolgus")
#: --ct-starts rotated: the translation start and the rotated starts (an option).
ROTATED = CFG.with_overrides(**{"settings.ct.registration_starts": "rotated"})
#: The PET voxel size passed to the coregistration builders (the pipeline reads it from
#: the PET header, :func:`~monkeybiz.workflows.pet.coreg.pet_voxel_size_mm`).
VOX = 1.2
NO_CT = CFG.with_overrides(**{"settings.ct.available": False})


def _edges(wf) -> dict:
    return {(u.name, v.name): d["connect"] for u, v, d in wf._graph.edges(data=True)}


def _las_affine(voxel: float, origin: tuple[float, float, float]) -> np.ndarray:
    A = np.diag([-voxel, -voxel, voxel, 1.0])
    A[:3, 3] = origin
    return A


def _sphere(shape, affine, centre_ras, radius_mm) -> np.ndarray:
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    xyz = ijk @ affine[:3, :3].T + affine[:3, 3]
    return np.linalg.norm(xyz - np.asarray(centre_ras), axis=-1) <= radius_mm


def _shell_ct(shape=(60, 60, 60), voxel=1.0, radii=(20.0, 23.0), hole=False) -> np.ndarray:
    """HU image: -1000 air, 40 soft tissue inside, 1000 bone in a spherical shell."""
    c = (np.array(shape) - 1) / 2
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    r = np.linalg.norm((ijk - c) * voxel, axis=-1)
    ct = np.full(shape, -1000.0)
    ct[r <= radii[1]] = 40.0
    ct[(r > radii[0]) & (r <= radii[1])] = 1000.0
    if hole:  # a 'foramen' at the bottom pole, 6 mm across
        bottom = (np.abs(ijk[..., 0] - c[0]) * voxel <= 3) & (
            np.abs(ijk[..., 1] - c[1]) * voxel <= 3
        )
        ct[bottom & (ijk[..., 2] < c[2]) & (r > radii[0])] = 40.0
    return ct


# ---------------------------------------------------------------------------------------
# Workflow construction
# ---------------------------------------------------------------------------------------


def test_rigid_parameters_come_from_config():
    co = CFG.settings.coreg
    p = rigid_registration_parameters(CFG, pet_voxel_mm=VOX)
    vox = VOX
    assert p["transforms"] == ["Rigid"]
    assert p["metric"] == [co.metric]
    assert p["shrink_factors"] == [list(co.shrink_factors)]
    assert p["smoothing_sigmas"] == [[s * vox for s in co.smoothing_sigmas]]
    assert p["sigma_units"] == ["mm"]
    assert p["number_of_iterations"] == [list(co.iterations)]
    assert p["radius_or_number_of_bins"] == [co.radius_or_number_of_bins]
    assert p["sampling_percentage"] == [co.sampling_percentage]
    assert p["convergence_threshold"] == [co.convergence_threshold]
    assert p["num_threads"] == 1  # single-threaded whatever --omp-nthreads
    assert p["use_histogram_matching"] is False
    bad = CFG.with_overrides(**{"settings.coreg.iterations": [100, 50]})
    with pytest.raises(ValueError, match="one entry per level"):
        rigid_registration_parameters(bad, pet_voxel_mm=VOX)


def test_ct_wf_builds():
    wf = init_ct_coreg_wf(CFG, omp_nthreads=2, pet_voxel_mm=VOX)
    expected = {
        "inputnode",
        "outputnode",
        "squeeze_ct",
        "downsample_ct",
        "window_ct",
        "skull_mask",
        "head_mask",
        "petref2ct",
        "t1w_mask_dilated",
        "ct2t1w_init",
        "ct2t1w_starts",
        "ct2t1w_registration",
        "ct2t1w_select",
        "ct2t1w_xfm",
        "ct_qc",
    }
    assert expected == set(wf.list_node_names())
    ct, morph = CFG.settings.ct, CFG.species.ct_morphology
    assert wf.get_node("downsample_ct").inputs.target_mm == ct.downsample_to_mm
    assert wf.get_node("window_ct").inputs.hu_window == list(ct.hu_window)
    skull = wf.get_node("skull_mask").inputs
    assert (skull.bone_threshold_hu, skull.closing_mm, skull.opening_mm) == (
        ct.bone_threshold_hu,
        morph.skull_closing_mm,
        morph.skull_opening_mm,
    )
    p2c = wf.get_node("petref2ct").inputs
    assert p2c.mode == ct.frame_of_reference == "assert"
    assert (p2c.tolerance_mm, p2c.tolerance_deg) == (2.0, 2.0)  # schema defaults
    assert p2c.tolerance_mm == ct.header_tolerance_mm
    assert p2c.tolerance_deg == ct.header_tolerance_deg
    assert wf.get_node("head_mask").inputs.body_threshold_hu == ct.body_threshold_hu
    assert wf.get_node("head_mask").inputs.dilation_mm == morph.ct_head_dilation_mm
    assert p2c.registration_parameters == rigid_registration_parameters(
        CFG, pet_voxel_mm=VOX
    )
    assert wf.get_node("t1w_mask_dilated").inputs.radius_mm == morph.t1w_mask_dilation_mm
    # No PET-intensity mask anywhere in the CT workflow.
    assert set(wf.get_node("inputnode").inputs.copyable_trait_names()) == {
        "ct", "petref", "twa", "t1w_preproc", "t1w_brain_mask"
    }  # fmt: skip
    # The frame check registers the whole-scan TWA (same grid as the petref).
    assert ("twa", "moving") in _edges(wf)[("inputnode", "petref2ct")]
    assert p2c.moving_name == "twa"
    assert wf.get_node("ct2t1w_xfm").inputs.forward_name == CT2ANAT_XFM

    edges = _edges(wf)
    # CT -> T1w: moving = windowed CT, fixed = T1w, initialised from the mask centroids
    # and from rotated copies of that start; the best final MI is kept.
    assert ("t1w_preproc", "fixed_image") in edges[("inputnode", "ct2t1w_registration")]
    assert ("out", "moving_image") in edges[("window_ct", "ct2t1w_registration")]
    assert ("out", "initial_xfm") in edges[("ct2t1w_init", "ct2t1w_starts")]
    assert ("starts", "initial_moving_transform") in edges[
        ("ct2t1w_starts", "ct2t1w_registration")]
    assert ("metric_value", "metric_values") in edges[("ct2t1w_registration", "ct2t1w_select")]
    assert ("forward_transforms", "forward_transforms") in edges[("ct2t1w_select", "ct2t1w_xfm")]
    reg_node = wf.get_node("ct2t1w_registration")
    assert reg_node.iterfield == ["initial_moving_transform"] and reg_node.n_procs == 1
    assert reg_node.inputs.verbose is True  # the final metric value is parsed from it
    # By default the translation start only; --ct-starts rotated adds the rotated starts.
    assert ct.registration_starts == "translation"
    assert wf.get_node("ct2t1w_starts").inputs.rotations_deg == []
    assert wf.get_node("ct2t1w_select").inputs.rotations_deg == []
    rotations = [list(r) for r in ct.t1w_start_rotations_deg]
    rotated = init_ct_coreg_wf(ROTATED, pet_voxel_mm=VOX)
    assert rotated.get_node("ct2t1w_starts").inputs.rotations_deg == rotations
    assert rotated.get_node("ct2t1w_select").inputs.rotations_deg == rotations
    select = wf.get_node("ct2t1w_select").inputs
    assert select.min_improvement == ct.t1w_start_min_improvement
    assert select.min_dice == morph.min_skull_brain_dice  # the plausibility screen
    assert ("out", "ct_skull_mask") in edges[("skull_mask", "ct2t1w_select")]
    # the bone threshold kept for the skull interior goes into the start record
    assert ("record", "skull_interior") in edges[("skull_mask", "ct2t1w_select")]
    skull = wf.get_node("skull_mask").inputs
    assert skull.fallback_hu == [float(t) for t in ct.bone_threshold_fallback_hu]
    assert skull.min_interior_ml == pytest.approx(
        CFG.species.brain_volume_ml_range[0] * morph.skull_to_brain_volume_ratio[0])
    assert ("t1w_brain_mask", "t1w_brain_mask") in edges[("inputnode", "ct2t1w_select")]
    assert ("start", "ct2t1w_start") in edges[("ct2t1w_select", "ct_qc")]
    assert ("qc_json", "qc_json") in edges[("petref2ct", "ct_qc")]
    assert ("out", "qc_json") in edges[("ct_qc", "outputnode")]
    assert ("out", "fixed_image_masks") in edges[("t1w_mask_dilated", "ct2t1w_registration")]
    # The skull mask reads bone on the squeezed (original) grid, written on the resampled one.
    assert ("out", "ct_file") in edges[("squeeze_ct", "skull_mask")]
    assert ("out", "reference_file") in edges[("downsample_ct", "skull_mask")]
    # PETref -> CT: fixed mask = CT head outline (downsampled HU image, PET field of view).
    assert ("out", "ct_file") in edges[("downsample_ct", "head_mask")]
    assert ("petref", "petref") in edges[("inputnode", "head_mask")]
    assert ("out", "ct_head_mask") in edges[("head_mask", "petref2ct")]

    reg = wf.registry
    assert len(reg.transforms()) == 2
    for src, dst, field in ((PETREF, CT, "petref2ct_xfm"), (CT, T1W, "ct2t1w_xfm")):
        t = reg.get(src, dst)
        assert t.path == WorkflowOutput("outputnode", field)
        assert (t.kind, t.convention, t.invertible, t.label_safe) == ("rigid", "itk", True, True)
    assert set(wf.get_node("outputnode").outputs.copyable_trait_names()) >= {
        "petref2ct_xfm",
        "ct2t1w_xfm",
        "qc_json",
        "warnings_json",
    }


def test_ct_wf_refuses_unavailable_ct():
    with pytest.raises(ValueError, match="available is false"):
        init_ct_coreg_wf(NO_CT, pet_voxel_mm=VOX)
    with pytest.raises(ValueError, match="available is false"):
        init_pet_coreg_wf(NO_CT, use_ct_init=True, pet_voxel_mm=VOX)
    init_pet_coreg_wf(NO_CT, use_ct_init=False, pet_voxel_mm=VOX)  # no CT needed


@pytest.mark.parametrize("use_ct_init", [True, False])
def test_pet_coreg_wf_builds(use_ct_init):
    wf = init_pet_coreg_wf(CFG, use_ct_init, omp_nthreads=2, pet_voxel_mm=VOX)
    names = set(wf.list_node_names())
    assert {"registration", "xfm_files", "petref_t1w", "coreg_qc"} <= names
    assert "pet_brain_mask" not in wf.get_node("inputnode").inputs.copyable_trait_names()
    edges = _edges(wf)
    # moving = petref, fixed = T1w
    assert ("t1w_preproc", "fixed_image") in edges[("inputnode", "registration")]
    assert ("petref", "moving_image") in edges[("inputnode", "registration")]
    assert ("out", "fixed_image_masks") in edges[("t1w_mask_dilated", "registration")]
    assert wf.get_node("t1w_mask_dilated").inputs.radius_mm == (
        CFG.settings.coreg.t1w_mask_dilation_mm
    )
    xfms = wf.get_node("xfm_files").inputs
    assert (xfms.forward_name, xfms.inverse_name) == (PETREF2ANAT_XFM, ANAT2PETREF_XFM)
    reg = wf.get_node("registration").inputs
    if use_ct_init:
        assert {"init_chain", "init_chain_xfms", "compose_init"} <= names
        # compose([PETREF, CT, T1W]) in list order: the CT -> T1w hop first.
        assert ("ct2t1w_xfm", "in1") in edges[("inputnode", "init_chain_xfms")]
        assert ("petref2ct_xfm", "in2") in edges[("inputnode", "init_chain_xfms")]
        assert wf.get_node("init_chain").inputs.invert_transform_flags == [False, False]
        assert ("transforms", "transforms") in edges[("init_chain", "compose_init")]
        assert ("output_transform", "initial_moving_transform") in edges[
            ("compose_init", "registration")
        ]
        assert not isinstance(reg.initial_moving_transform_com, int)
        # The CT skull interior goes to T1w through CT -> T1w (nearest neighbour) for
        # the coreg QC Dice.
        skull = wf.get_node("ct_skull_t1w")
        assert skull.inputs.interpolation == "NearestNeighbor"
        assert skull.inputs.invert_transform_flags == [False]
        assert ("ct2t1w_xfm", "in1") in edges[("inputnode", "ct_skull_t1w_xfms")]
        assert ("ct_skull_mask", "input_image") in edges[("inputnode", "ct_skull_t1w")]
        assert ("output_image", "ct_skull_t1w") in edges[("ct_skull_t1w", "coreg_qc")]
        morph = CFG.species.ct_morphology
        assert wf.get_node("coreg_qc").inputs.min_ct_dice == morph.min_skull_brain_dice
        assert wf.get_node("coreg_qc").inputs.ct_volume_ratio == list(
            morph.skull_to_brain_volume_ratio
        )
    else:
        assert "compose_init" not in names and "ct_skull_t1w" not in names
        assert not isinstance(reg.initial_moving_transform_com, int)
        # The antsAI search: petref (moving) against the T1w (fixed), both at the
        # brain-extraction search resolution, within the T1w brain mask dilated by
        # settings.coreg.search_mask_dilation_mm; its result starts the registration.
        init = CFG.species.normalisation.brain_extraction.initialisation
        assert ("output_image", "fixed_image") in edges[("t1w_lowres", "init_search")]
        assert ("output_image", "moving_image") in edges[("petref_lowres", "init_search")]
        assert ("output_image", "fixed_image_mask") in edges[
            ("search_mask_lowres", "init_search")
        ]
        assert ("t1w_brain_mask", "in_file") in edges[("inputnode", "search_mask")]
        assert wf.get_node("search_mask").inputs.radius_mm == (
            CFG.settings.coreg.search_mask_dilation_mm
        )
        for node in ("t1w_lowres", "petref_lowres"):
            assert wf.get_node(node).inputs.out_spacing == (init.resolution_mm,) * 3
        assert ("output_transform", "initial_moving_transform") in edges[
            ("init_search", "registration")
        ]
        assert ("output_transform", "initial_xfm") in edges[("init_search", "coreg_qc")]
        search = wf.get_node("init_search").inputs
        assert search.search_factor == (init.search_factor_deg, init.arc_fraction)
        assert search.num_threads == 1
        assert wf.get_node("coreg_qc").inputs.ct_skull_t1w is None
        assert wf.get_node("coreg_qc").inputs.ct_volume_ratio is None
    qc = wf.get_node("coreg_qc").inputs
    assert qc.contrast_min == CFG.settings.coreg_contrast_min
    assert qc.max_rotation_deg == CFG.settings.coreg.max_initial_to_final_deg
    assert wf.get_node("registration").inputs.num_threads == 1  # determinism
    assert ("warnings_json", "warnings_json") in edges[("coreg_qc", "outputnode")]

    # The petref goes to T1w through the forward coreg transform.
    assert ("forward", "in1") in edges[("xfm_files", "petref_t1w_xfms")]
    assert wf.get_node("petref_t1w").inputs.invert_transform_flags == [False]

    registry = wf.registry
    assert len(registry.transforms()) == 2
    fwd, inv = registry.get(PETREF, T1W), registry.get(T1W, PETREF)
    assert fwd.path == WorkflowOutput("outputnode", "petref2anat_xfm")
    assert inv.path == WorkflowOutput("outputnode", "anat2petref_xfm")
    for t in (fwd, inv):
        assert (t.kind, t.convention, t.invertible, t.label_safe) == ("rigid", "itk", True, True)


def test_registries_merge_without_collision():
    parent = init_ct_coreg_wf(CFG, pet_voxel_mm=VOX).registry.rebased("ct_coreg_wf")
    coreg = init_pet_coreg_wf(CFG, True, pet_voxel_mm=VOX)
    parent.update(coreg.registry.rebased("pet_coreg_wf"))
    assert len(parent.transforms()) == 4
    # T1w -> PETref for labels uses the registered inverse, not an inverted forward hop.
    assert parent.compose_for_labels([T1W, PETREF]) == [
        (WorkflowOutput("pet_coreg_wf.outputnode", "anat2petref_xfm"), False)
    ]


# ---------------------------------------------------------------------------------------
# PET/CT frame of reference
# ---------------------------------------------------------------------------------------


def test_header_residual():
    point = np.array([5.0, -10.0, 15.0])
    assert header_residual(np.eye(4), point) == (0.0, 0.0)
    shift = np.eye(4)
    shift[:3, 3] = [6.0, 0.0, -8.0]  # 10 mm
    mm, deg = header_residual(shift, point)
    assert mm == pytest.approx(10.0) and deg == pytest.approx(0.0, abs=1e-6)
    # 3 degrees about z through the point: no translation there, 3 degrees of rotation.
    a = np.radians(3.0)
    rot = np.eye(4)
    rot[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    about = np.eye(4)
    about[:3, 3] = point
    M = about @ rot @ np.linalg.inv(about)
    mm, deg = header_residual(M, point)
    assert mm == pytest.approx(0.0, abs=1e-9) and deg == pytest.approx(3.0)
    # Away from the axis the same rotation moves the point.
    assert header_residual(M, point + [20.0, 0.0, 0.0])[0] == pytest.approx(
        2 * 20.0 * np.sin(a / 2)
    )


def test_identity_mode_skips_the_check(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    affine = _las_affine(1.0, (30.0, 30.0, -30.0))
    centre = np.array([1.0, 2.0, -3.0])
    mask = _sphere((60, 60, 60), affine, centre, 10.0).astype(np.uint8)
    nib.Nifti1Image(mask, affine).to_filename("skull.nii.gz")
    xfm, qc_json, warnings_json = pet_to_ct_transform(
        "identity", "unused", "unused", "skull.nii.gz", "unused", 2.0, 2.0, {}
    )
    np.testing.assert_allclose(itk_affine_to_matrix(xfm), np.eye(4))
    qc = json.loads(open(qc_json).read())
    assert qc["mode_requested"] == qc["mode_used"] == "identity"
    for key in ("header_residual_mm", "header_residual_deg", "assertion_passed",
                "registered_pet_to_ct_ras", "ct_head_ml"):  # fmt: skip
        assert qc[key] is None
    assert (qc["tolerance_mm"], qc["tolerance_deg"]) == (2.0, 2.0)
    np.testing.assert_allclose(qc["ct_centroid_ras"], centre, atol=0.05)
    np.testing.assert_allclose(qc["reference_point_ras"], qc["ct_centroid_ras"])
    assert json.loads(open(warnings_json).read()) == []
    with pytest.raises(ValueError, match="frame_of_reference"):
        pet_to_ct_transform("nope", "x", "x", "skull.nii.gz", "x", 2.0, 2.0, {})


def test_ct_mem_gb(tmp_path):
    affine = _las_affine(0.5, (0.0, 0.0, 0.0))
    nib.Nifti1Image(np.zeros((64, 64, 32, 1), np.int16), affine).to_filename(tmp_path / "a.nii")
    assert ct_mem_gb(tmp_path / "a.nii") == pytest.approx(2 * 64 * 64 * 32 * 2 / 1024**3)
    (tmp_path / "bad.nii.gz").write_bytes(b"not a NIfTI image")
    assert ct_mem_gb(tmp_path / "bad.nii.gz") is None
    wf = init_ct_coreg_wf(CFG, ct_file=tmp_path / "a.nii", pet_voxel_mm=VOX)
    assert wf.get_node("squeeze_ct").mem_gb == ct_mem_gb(tmp_path / "a.nii")
    assert wf.get_node("inputnode").inputs.ct == str(tmp_path / "a.nii")


def test_centroid_of_masks():
    pet_affine = _las_affine(1.5, (40.0, 30.0, -20.0))
    centre = np.array([5.0, -10.0, 15.0])
    pet = _sphere((48, 48, 48), pet_affine, centre, 12.0)
    np.testing.assert_allclose(mask_centroid_ras(pet, pet_affine), centre, atol=0.05)
    assert mask_centroid_ras(np.zeros_like(pet), pet_affine) is None


# ---------------------------------------------------------------------------------------
# CT preparation helpers
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("hole", [False, True])
def test_skull_interior_of_a_shell(hole):
    ct = _shell_ct(hole=hole)
    cfg = CFG.settings.ct
    mask = skull_interior(ct > cfg.bone_threshold_hu, (1.0, 1.0, 1.0), 2.0, 2.0)
    expected = 4 / 3 * np.pi * 20.0**3
    assert mask.sum() == pytest.approx(expected, rel=0.06)
    c = (np.array(ct.shape) - 1) / 2
    np.testing.assert_allclose(np.argwhere(mask).mean(0), c, atol=0.5)
    # A 3D fill would leak through the hole; the slice-wise fill does not.
    if hole:
        from scipy import ndimage

        bone = ct > cfg.bone_threshold_hu
        assert not (ndimage.binary_fill_holes(bone) & ~bone).any()


def test_skull_interior_excludes_an_orbit_behind_a_5mm_channel():
    """Regression: an orbit-like bony cavity joined to the
    cranial cavity by a channel 5 mm across (optic canal, orbital fissure) must be cut
    off by the species default opening; with 2 mm it leaked into the mask."""
    shape = (80, 60, 60)
    c = np.array([30.0, 29.5, 29.5])
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    r = np.linalg.norm(ijk - c, axis=-1)
    orbit_c = c + [30.0, 0.0, 0.0]
    r_orbit = np.linalg.norm(ijk - orbit_c, axis=-1)
    bone = ((r > 20) & (r <= 23)) | ((r_orbit > 6) & (r_orbit <= 8))
    channel = (
        (ijk[..., 0] >= c[0] + 18)
        & (ijk[..., 0] <= orbit_c[0])
        & (np.abs(ijk[..., 1] - c[1]) <= 2.5)
        & (np.abs(ijk[..., 2] - c[2]) <= 2.5)
    )
    bone &= ~channel
    opening = CFG.species.ct_morphology.skull_opening_mm
    mask = skull_interior(bone, (1.0, 1.0, 1.0), 2.0, opening)
    assert not (mask & (r_orbit <= 6)).any(), "the orbit leaked into the skull interior"
    assert mask.sum() == pytest.approx(4 / 3 * np.pi * 20.0**3, rel=0.06)
    leaky = skull_interior(bone, (1.0, 1.0, 1.0), 2.0, 2.0)
    assert (leaky & (r_orbit <= 6)).any()  # the test does exercise the channel


def test_ct_head_mask_is_the_body_within_the_pet_field_of_view(tmp_path, monkeypatch):
    """The PETref-to-CT fixed mask is the CT head, dilated so that its outline
    is inside the mask, within the PET FOV."""
    monkeypatch.chdir(tmp_path)
    affine = _las_affine(1.0, (30.0, 30.0, -30.0))
    ct = _shell_ct()  # head: soft tissue and skull out to 23 mm, air around
    ct[3:6, 3:6, 3:6] = 40.0  # a small separate object (the bed, a marker)
    nib.Nifti1Image(ct.astype(np.int16), affine).to_filename("ct.nii.gz")
    # PET grid covering the upper half of the CT (z > centre) only.
    pet_affine = affine.copy()
    pet_affine[2, 3] += 30.0
    nib.Nifti1Image(np.zeros((60, 60, 30), np.float32), pet_affine).to_filename("pet.nii.gz")
    out = ct_head_mask("ct.nii.gz", "pet.nii.gz", -150.0, 0.0)
    mask = np.asanyarray(nib.load(out).dataobj) > 0
    head = _shell_ct() > -150
    assert not mask[3:6, 3:6, 3:6].any()  # only the largest component
    assert not mask[:, :, :30].any()  # outside the PET field of view
    np.testing.assert_array_equal(mask[:, :, 30:], head[:, :, 30:])
    # Dilated by 3 mm: the outline (radius 23 mm) is inside, out to 26 mm.
    out = ct_head_mask("ct.nii.gz", "pet.nii.gz", -150.0, 3.0)
    mask = np.asanyarray(nib.load(out).dataobj) > 0
    c = (np.array(ct.shape) - 1) / 2
    r = np.linalg.norm(np.indices(ct.shape).transpose(1, 2, 3, 0) - c, axis=-1)
    upper = np.zeros(ct.shape, dtype=bool)
    upper[:, :, 30:] = True
    assert mask[(r <= 25.0) & upper].all()  # the outline and a margin of air
    assert not mask[(r > 27.0) | ~upper].any()


def test_rigid_parameters_dense_sampling_by_default():
    """``sampling_percentage`` 1 (the default) is dense sampling, not Regular."""
    assert rigid_registration_parameters(CFG, pet_voxel_mm=VOX)["sampling_strategy"] == [
        "None"
    ]
    sparse = CFG.with_overrides(**{"settings.coreg.sampling_percentage": 0.25})
    p = rigid_registration_parameters(sparse, pet_voxel_mm=VOX)
    assert p["sampling_strategy"] == ["Regular"] and p["sampling_percentage"] == [0.25]


def test_skull_interior_mask_carries_thin_bone_to_coarse_grid(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fine_affine = _las_affine(0.5, (30.0, 30.0, -30.0))
    fine = _shell_ct(shape=(120, 120, 120), voxel=0.5, radii=(20.0, 20.8))  # 0.8 mm skull
    nib.Nifti1Image(fine.astype(np.int16), fine_affine).to_filename("fine.nii.gz")
    # Coarse grid: 2 mm, as an averaging resampler would leave the thin skull below 400 HU.
    coarse_affine = _las_affine(2.0, (30.0 - 0.75, 30.0 - 0.75, -30.0 + 0.75))
    nib.Nifti1Image(np.zeros((30, 30, 30), np.float32), coarse_affine).to_filename("c.nii.gz")
    out, _ = skull_interior_mask("fine.nii.gz", "c.nii.gz", 400.0, 2.0, 2.0)
    img = nib.load(out)
    np.testing.assert_allclose(img.affine, coarse_affine)
    mask = np.asanyarray(img.dataobj) > 0
    assert mask.sum() * 8.0 == pytest.approx(4 / 3 * np.pi * 20.0**3, rel=0.25)
    centre_ras = fine_affine[:3, :3] @ ((np.array(fine.shape) - 1) / 2) + fine_affine[:3, 3]
    np.testing.assert_allclose(mask_centroid_ras(mask, img.affine), centre_ras, atol=1.0)


def test_skull_interior_mask_falls_back_to_a_lower_bone_threshold(tmp_path, monkeypatch):
    """A low-density vault (here 300 HU) leaves no enclosed interior at 400 HU; the next
    threshold of the fallback list whose interior is plausible is kept and recorded, and
    select_ct_start carries the record."""
    from monkeybiz.workflows.pet.ct import min_skull_interior_ml

    monkeypatch.chdir(tmp_path)
    ct = _shell_ct(radii=(22.0, 25.0))
    ct[ct == 1000.0] = 300.0
    nib.Nifti1Image(ct.astype(np.int16), np.eye(4)).to_filename("ct.nii.gz")
    sphere_ml = 4 / 3 * np.pi * 22.0**3 / 1000.0
    minimum = min_skull_interior_ml(CFG)
    assert minimum < sphere_ml
    out, record = skull_interior_mask("ct.nii.gz", "ct.nii.gz", 400.0, 2.0, 2.0,
                                      [350.0, 250.0, 200.0], minimum)  # fmt: skip
    assert (np.asanyarray(nib.load(out).dataobj) > 0).sum() / 1000.0 == pytest.approx(
        sphere_ml, rel=0.06)
    assert record["bone_threshold_hu"] == 250.0
    assert [t["bone_threshold_hu"] for t in record["tried"]] == [400.0, 350.0, 250.0]
    assert record["tried"][0]["interior_ml"] < minimum <= record["interior_ml"]
    # none reaches the minimum: the largest interior is kept
    _, record = skull_interior_mask("ct.nii.gz", "ct.nii.gz", 400.0, 2.0, 2.0, [350.0, 250.0],
                                    1e6)  # fmt: skip
    assert record["bone_threshold_hu"] == 250.0 and len(record["tried"]) == 3
    # a closed skull keeps the first threshold
    closed = _shell_ct(radii=(22.0, 25.0))
    nib.Nifti1Image(closed.astype(np.int16), np.eye(4)).to_filename("ct.nii.gz")
    _, record = skull_interior_mask("ct.nii.gz", "ct.nii.gz", 400.0, 2.0, 2.0, [300.0], minimum)
    assert record["bone_threshold_hu"] == 400.0 and len(record["tried"]) == 1
    # the CT to T1w start record carries it
    from monkeybiz.workflows.pet.ct import select_ct_start

    M = np.eye(4)
    matrix_to_itk_affine(ras_to_lps(M), tmp_path / "x.txt")
    _, start = select_ct_start([[str(tmp_path / "x.txt")]], [-0.1], [], 0.002,
                               skull_interior=record)  # fmt: skip
    assert start["skull_interior"]["bone_threshold_hu"] == 400.0


def test_squeeze_window_and_downsample_passthrough(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    affine = _las_affine(1.5, (10.0, 20.0, -5.0))
    data = np.arange(4 * 5 * 6, dtype=np.int16).reshape(4, 5, 6, 1) * 20 - 1000
    img = nib.Nifti1Image(data, affine)
    img.set_sform(affine, code=2)
    img.header.set_zooms((1.5, 1.5, 1.5, 30.58))
    img.to_filename("ct4d.nii.gz")
    out = nib.load(squeeze_image("ct4d.nii.gz"))
    assert out.shape == (4, 5, 6)
    assert out.get_data_dtype() == np.int16
    np.testing.assert_allclose(out.affine, affine)
    np.testing.assert_allclose(out.get_qform(), affine)
    assert int(out.header["sform_code"]) == 2
    np.testing.assert_array_equal(np.asanyarray(out.dataobj), data[..., 0])

    nib.Nifti1Image(np.zeros((4, 5, 6, 2), np.int16), affine).to_filename("ct4d2.nii.gz")
    with pytest.raises(ValueError, match="expected a 3D image"):
        squeeze_image("ct4d2.nii.gz")

    # 1.5 mm is coarser than downsample_to_mm (1.0): no resampling at all.
    assert downsample_ct(str(tmp_path / "ct_3d.nii.gz"), 1.0) == str(tmp_path / "ct_3d.nii.gz")

    windowed = nib.load(window_ct("ct_3d.nii.gz", [-200, 1500]))
    w = np.asanyarray(windowed.dataobj)
    assert w.dtype == np.float32 and w.min() == -200 and w.max() == data.max()


# ---------------------------------------------------------------------------------------
# Transform files
# ---------------------------------------------------------------------------------------


def test_centroid_init_direction(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fixed_affine = _las_affine(1.0, (30.0, 30.0, -30.0))
    moving_affine = _las_affine(1.5, (60.0, 20.0, 0.0))
    fixed_c, moving_c = np.array([2.0, 5.0, -6.0]), np.array([30.0, -10.0, 12.0])
    for name, aff, c in (("f", fixed_affine, fixed_c), ("m", moving_affine, moving_c)):
        mask = _sphere((60, 60, 60), aff, c, 10.0).astype(np.uint8)
        nib.Nifti1Image(mask, aff).to_filename(f"{name}.nii.gz")
    M = itk_affine_to_matrix(centroid_init("f.nii.gz", "m.nii.gz", "init.txt"))
    # ITK resampling direction: fixed world points map to moving world points.
    np.testing.assert_allclose(transform_points(lps_to_ras(M), fixed_c), moving_c, atol=0.3)


def test_linear_xfm_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    c, s = np.cos(0.1), np.sin(0.1)
    M = np.array([[c, -s, 0, 1.0], [s, c, 0, -2.0], [0, 0, 1, 3.0], [0, 0, 0, 1]])
    matrix_to_itk_affine(M, "in.txt")
    fwd, inv = linear_xfm_files(["in.txt"], PETREF2CT_XFM, "inverse.txt")
    np.testing.assert_allclose(itk_affine_to_matrix(fwd), M, atol=1e-12)
    np.testing.assert_allclose(itk_affine_to_matrix(inv) @ M, np.eye(4), atol=1e-12)
    assert linear_xfm_files("in.txt", "only.txt")[1] is None

    flip = M.copy()
    flip[:, 0] *= -1
    matrix_to_itk_affine(flip, "flip.txt")
    with pytest.raises(ValueError, match="not a proper rigid rotation"):
        linear_xfm_files(["flip.txt"], "x.txt")
    with pytest.raises(ValueError, match="one collapsed"):
        linear_xfm_files(["in.txt", "in.txt"], "x.txt")


def test_coreg_qc(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    affine = _las_affine(1.0, (30.0, 30.0, -30.0))
    centre = np.array([0.0, 0.0, 0.0])
    mask = _sphere((60, 60, 60), affine, centre, 10.0).astype(np.uint8)
    for name in ("petref", "t1w", "t1w_mask", "skull_t1w"):
        nib.Nifti1Image(mask, affine).to_filename(f"{name}.nii.gz")
    half = mask.copy()
    half[:30] = 0  # about half the sphere
    nib.Nifti1Image(half, affine).to_filename("skull_half.nii.gz")
    # final: PET -> T1w point map a 3 degree rotation about z and 2 mm along x.
    a = np.radians(3.0)
    final_ras = np.eye(4)
    final_ras[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    final_ras[0, 3] = 2.0
    from monkeybiz.transforms.convert import ras_to_lps

    matrix_to_itk_affine(ras_to_lps(np.linalg.inv(final_ras)), "final.txt")
    matrix_to_itk_affine(np.eye(4), "init.txt")
    files = ["petref.nii.gz", "t1w.nii.gz", "t1w_mask.nii.gz"]
    qc_file, warnings_file = coreg_qc("final.txt", "init.txt", *files, "skull_t1w.nii.gz")
    qc = json.loads(open(qc_file).read())
    assert json.loads(open(warnings_file).read()) == []  # no checks requested
    assert qc["initialisation"] == "ct"
    assert qc["initial_to_final_rotation_deg"] == pytest.approx(3.0, abs=1e-6)
    # measured at the T1w brain centre (the origin) carried into PET world
    assert qc["initial_to_final_translation_mm"] == pytest.approx(2.0, abs=0.05)
    np.testing.assert_allclose(
        transform_points(final_ras, np.array(qc["reference_point_ras"])), centre, atol=0.05
    )
    assert qc["dice_ct_skull_interior_t1w_mask"] == pytest.approx(1.0)
    assert "dice_pet_mask_t1w_mask" not in qc
    np.testing.assert_allclose(qc["final_pet_to_t1w_ras"], final_ras, atol=1e-9)
    assert qc["ct_skull_to_t1w_brain_ratio"] == pytest.approx(1.0)
    assert qc["t1w_brain_ml"] == pytest.approx(mask.sum() / 1000.0)  # 1 mm voxels
    qc = json.loads(open(coreg_qc("final.txt", "init.txt", *files, "skull_half.nii.gz")[0]).read())
    n_half, n_all = int(half.sum()), int(mask.sum())
    assert qc["dice_ct_skull_interior_t1w_mask"] == pytest.approx(2 * n_half / (n_half + n_all))
    qc_file, _ = coreg_qc("final.txt", None, *files)
    qc = json.loads(open(qc_file).read())
    assert qc["initialisation"] == "centre-of-mass"  # identical images: zero COM shift
    assert qc["initial_to_final_translation_mm"] == pytest.approx(2.0, abs=0.05)
    assert qc["dice_ct_skull_interior_t1w_mask"] is None  # no CT
    assert qc["ct_skull_to_t1w_brain_ratio"] is None


def test_coreg_qc_ct_checks(tmp_path, monkeypatch):
    """The species checks of the CT skull interior against the T1w brain mask:
    a CT of a smaller animal (a volume ratio near 0.75) warns on the ratio; a failed CT
    to T1w registration warns on the Dice."""
    monkeypatch.chdir(tmp_path)
    affine = _las_affine(1.0, (30.0, 30.0, -30.0))
    brain = _sphere((60, 60, 60), affine, np.zeros(3), 12.0).astype(np.uint8)
    small = _sphere((60, 60, 60), affine, np.zeros(3), 10.8).astype(np.uint8)  # ~0.73 x
    moved = _sphere((60, 60, 60), affine, np.array([20.0, 0.0, 0.0]), 12.0).astype(np.uint8)
    for name, data in (("petref", brain), ("t1w", brain), ("t1w_mask", brain),
                       ("small", small), ("moved", moved)):  # fmt: skip
        nib.Nifti1Image(data, affine).to_filename(f"{name}.nii.gz")
    matrix_to_itk_affine(np.eye(4), "final.txt")
    files = ["petref.nii.gz", "t1w.nii.gz", "t1w_mask.nii.gz"]
    checks = {"min_ct_dice": 0.8, "ct_volume_ratio": [0.8, 1.1]}

    qc_file, warnings_file = coreg_qc("final.txt", "final.txt", *files, "t1w_mask.nii.gz",
                                      **checks)  # fmt: skip
    assert json.loads(open(warnings_file).read()) == []  # the same mask: Dice 1, ratio 1
    qc = json.loads(open(qc_file).read())
    assert qc["min_ct_dice"] == 0.8 and qc["ct_skull_to_brain_volume_ratio"] == [0.8, 1.1]

    qc_file, warnings_file = coreg_qc("final.txt", "final.txt", *files, "small.nii.gz", **checks)
    qc = json.loads(open(qc_file).read())
    ratio = small.sum() / brain.sum()
    assert qc["ct_skull_to_t1w_brain_ratio"] == pytest.approx(ratio)
    assert qc["dice_ct_skull_interior_t1w_mask"] > 0.8  # nested spheres: Dice fine
    warnings = json.loads(open(warnings_file).read())
    assert len(warnings) == 1 and warnings[0]["stage"] == "coregistration"
    assert f"is {ratio:.2f} times the T1w brain mask" in warnings[0]["message"]
    assert "another animal" in warnings[0]["message"]
    assert "the T1w brain mask is wrong" in warnings[0]["message"]

    _, warnings_file = coreg_qc("final.txt", "final.txt", *files, "moved.nii.gz", **checks)
    warnings = json.loads(open(warnings_file).read())
    assert len(warnings) == 1  # same volume, 20 mm off: the Dice check only
    assert "minimum 0.8" in warnings[0]["message"]
    assert "registration failed" in warnings[0]["message"]


# ---------------------------------------------------------------------------------------
# CT-independent coregistration QC and the no-CT search
# ---------------------------------------------------------------------------------------


def _pet_head(tmp_path, brain_value=3.0, tissue_value=1.0):
    """A petref (1 mm LAS grid): a brain sphere of radius 10 mm inside a head of 16 mm,
    and the T1w brain mask (the same brain sphere) on the same grid."""
    from monkeybiz.workflows.pet.coreg import save_like

    affine = _las_affine(1.0, (30.0, 30.0, -30.0))
    brain = _sphere((60, 60, 60), affine, (0.0, 0.0, 0.0), 10.0)
    head = _sphere((60, 60, 60), affine, (0.0, 0.0, 0.0), 16.0)
    pet = np.where(brain, brain_value, np.where(head, tissue_value, 0.0)).astype(np.float32)
    like = nib.Nifti1Image(pet, affine)
    petref = save_like(pet, like, tmp_path / "petref.nii.gz")
    mask = save_like(brain.astype(np.uint8), like, tmp_path / "mask.nii.gz")
    return petref, mask, affine


def test_brain_contrast_ratio(tmp_path):
    """Brain-to-shell contrast: brain mean over the mean of the two voxels around the
    T1w brain mask carried onto the PET grid by the PET-to-T1w transform."""
    from monkeybiz.workflows.pet.coreg import brain_contrast

    petref, mask, _ = _pet_head(tmp_path)
    c = brain_contrast(petref, mask, np.eye(4))
    assert c["contrast_ratio"] == pytest.approx(3.0)  # the shell is all head tissue
    assert c["n_brain_voxels"] == int(nib.load(mask).get_fdata().sum())
    assert c["n_shell_voxels"] > 0
    # A transform that puts the T1w brain 12 mm off: part of the mask over tissue and
    # air, part of the shell over brain; the ratio falls from 3 to below half of it.
    off = np.eye(4)
    off[0, 3] = -12.0  # PET world -> T1w world: the brain lands at x = +12 in PET
    assert brain_contrast(petref, mask, off)["contrast_ratio"] < 1.5
    # A mask carried entirely outside the image: undefined.
    far = np.eye(4)
    far[0, 3] = 500.0
    assert brain_contrast(petref, mask, far)["contrast_ratio"] is None


def test_coreg_qc_contrast_rotation_and_no_ct_warnings(tmp_path, monkeypatch):
    from monkeybiz.transforms.convert import ras_to_lps

    monkeypatch.chdir(tmp_path)
    petref, mask, _ = _pet_head(tmp_path, brain_value=1.1)  # little brain contrast
    matrix_to_itk_affine(np.eye(4), "final.txt")
    a = np.radians(15.0)  # a 15 degree initial transform: the refinement "rotated" 15
    init = np.eye(4)
    init[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    matrix_to_itk_affine(ras_to_lps(np.linalg.inv(init)), "init.txt")
    qc_file, warnings_file = coreg_qc(
        "final.txt", "init.txt", petref, petref, mask, contrast_min=1.2, max_rotation_deg=10.0
    )
    qc = json.loads(open(qc_file).read())
    assert qc["contrast_ratio"] == pytest.approx(1.1)
    assert qc["contrast_min"] == 1.2 and qc["max_initial_to_final_deg"] == 10.0
    assert qc["initial_to_final_rotation_deg"] == pytest.approx(15.0, abs=1e-4)
    messages = [w["message"] for w in json.loads(open(warnings_file).read())]
    assert len(messages) == 3, messages
    assert messages[0].startswith("no CT check available; verify the PET-on-T1w panel")
    assert "only 1.10 times brighter" in messages[1]
    assert "rotated the PET by 15.0 degrees" in messages[2]
    # Within both limits, with a CT: no warning.
    matrix_to_itk_affine(np.eye(4), "init0.txt")
    petref, mask, _ = _pet_head(tmp_path)
    _, warnings_file = coreg_qc(
        "final.txt", "init0.txt", petref, petref, mask, mask, contrast_min=1.2,
        max_rotation_deg=10.0,
    )  # fmt: skip
    assert json.loads(open(warnings_file).read()) == []


def test_coreg_qc_affine_scale_and_anisotropy(tmp_path, monkeypatch):
    """With dof affine a scale outside affine_scale_range and a
    ratio of the scale factors above affine_max_anisotropy are warnings; rigid ignores
    both."""
    from monkeybiz.transforms.convert import ras_to_lps

    monkeypatch.chdir(tmp_path)
    petref, mask, _ = _pet_head(tmp_path)
    matrix_to_itk_affine(np.eye(4), "init.txt")
    even = np.diag([1.05, 1.05, 1.05, 1.0])  # PET -> T1w point map: 5 % growth
    stretched = np.diag([1.02, 1.08, 1.02, 1.0])  # one axis 6 % more than the others
    for name, M in (("even", even), ("stretched", stretched)):
        matrix_to_itk_affine(ras_to_lps(np.linalg.inv(M)), f"{name}.txt")

    def messages(final, **kw):
        _, w = coreg_qc(f"{final}.txt", "init.txt", petref, petref, mask, mask,
                        scale_range=[0.9, 1.1], max_anisotropy=1.03, **kw)  # fmt: skip
        return [m["message"] for m in json.loads(open(w).read())]

    assert messages("even", dof="affine") == []
    (warning,) = messages("stretched", dof="affine")
    assert "stretches one axis" in warning and "1.059" in warning
    assert "affine_max_anisotropy (1.03)" in warning
    assert messages("stretched", dof="rigid") == []
    qc = json.loads(open("coreg_qc.json").read())
    assert qc["scale_factors"] == pytest.approx([1.08, 1.02, 1.02])
    assert qc["affine_max_anisotropy"] == 1.03


def test_affine_scale_range_must_be_ordered(tmp_path):
    from monkeybiz.conf import ConfigError, load_config

    path = tmp_path / "config.json"
    path.write_text(json.dumps({"coreg": {"affine_scale_range": [1.1, 0.9]}}))
    with pytest.raises(ConfigError, match="affine_scale_range: min 1.1 is not below max 0.9"):
        load_config("cynomolgus", path)


def test_euler_mat_and_search_qc(tmp_path):
    """antsAI writes a binary Euler3DTransform: read as ITK does (ConvertTransformFile
    agrees to 1e-14 on a real one), and the search QC flags a result beyond its range."""
    from scipy.io import savemat

    from monkeybiz.transforms.convert import euler3d_rotation
    from monkeybiz.workflows.anat.brainmask import search_qc
    from monkeybiz.workflows.pet.coreg import rotation_angle_deg, save_like

    angles = np.radians([35.0, -3.0, 7.0])
    centre = np.array([1.0, -2.0, 3.0])
    translation = np.array([40.0, 31.0, -25.0])
    savemat(tmp_path / "ai.mat", {
        "Euler3DTransform_double_3_3": np.r_[angles, translation][:, None],
        "fixed": np.r_[centre, 0.0][:, None],
    })  # fmt: skip
    M = itk_affine_to_matrix(tmp_path / "ai.mat")
    R = euler3d_rotation(angles)
    np.testing.assert_allclose(M[:3, :3], R, atol=1e-12)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    # x -> R (x - c) + c + t
    np.testing.assert_allclose(M[:3, 3], translation + centre - R @ centre, atol=1e-12)
    # ITK's default composition is Rz @ Rx @ Ry
    rx = euler3d_rotation([angles[0], 0, 0])
    ry = euler3d_rotation([0, angles[1], 0])
    rz = euler3d_rotation([0, 0, angles[2]])
    np.testing.assert_allclose(R, rz @ rx @ ry, atol=1e-12)

    # Two images with the same centre of mass: the offset is the translation itself.
    affine = _las_affine(1.0, (30.0, 30.0, -30.0))
    ball = _sphere((60, 60, 60), affine, (0.0, 0.0, 0.0), 8.0).astype(np.float32)
    img = save_like(ball, nib.Nifti1Image(ball, affine), tmp_path / "ball.nii.gz")
    search = {"search_factor_deg": 15.0, "arc_fraction": 0.1, "translation_step_mm": 10.0,
              "translation_range_mm": [0.0, 20.0, 20.0]}  # fmt: skip
    found = search_qc(str(tmp_path / "ai.mat"), img, img, search)
    np.testing.assert_allclose(found["rotation_xyz_deg"], [35.0, -3.0, 7.0], atol=1e-9)
    np.testing.assert_allclose(found["translation_offset_mm"], translation, atol=1e-3)
    assert found["rotation_deg"] == pytest.approx(rotation_angle_deg(M), abs=1e-9)
    assert found["searched_rotation_deg"] == pytest.approx(18.0)
    assert found["on_boundary"] is True
    # Beyond the grid plus one step: 35 degrees about x (arc +-18, step 15) and 31 mm
    # along y (range +-20, step 10); z at -25 mm is within one step; x (range 0) is not
    # judged, even at 40 mm.
    assert len(found["boundary"]) == 2
    assert found["boundary"][0].startswith("rotation about x 35.0 deg, beyond +-33")
    assert found["boundary"][1].startswith("translation along y 31.0 mm, beyond +-30")


def test_rigid_registrations_are_single_threaded_whatever_omp_nthreads():
    """The rigid registrations, the antsAI searches and the brain extraction's quick and
    head registrations run on one thread at any --omp-nthreads (ITK's threaded metric sums
    change the result with the thread count); resampling and N4 keep the requested
    threads."""
    from monkeybiz.workflows.anat.brainmask import init_brain_extraction_wf

    for omp in (1, 8):
        for use_ct in (True, False):
            wf = init_pet_coreg_wf(CFG, use_ct, omp_nthreads=omp, pet_voxel_mm=VOX)
            reg = wf.get_node("registration")
            assert (reg.inputs.num_threads, reg.n_procs) == (1, 1)
            assert reg.inputs.environ == {
                "NSLOTS": "1", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": "1"
            }  # fmt: skip
            if not use_ct:
                search = wf.get_node("init_search")
                assert (search.inputs.num_threads, search.n_procs) == (1, 1)
            assert wf.get_node("petref_t1w").inputs.num_threads == omp
        ct = init_ct_coreg_wf(CFG, omp_nthreads=omp, pet_voxel_mm=VOX)
        ct2t1w = ct.get_node("ct2t1w_registration")
        assert (ct2t1w.inputs.num_threads, ct2t1w.n_procs) == (1, 1)
        petref2ct = ct.get_node("petref2ct")
        assert petref2ct.inputs.registration_parameters["num_threads"] == 1
        assert petref2ct.n_procs == 1
        bex = init_brain_extraction_wf(CFG, omp_nthreads=omp)
        search = bex.get_node("init_search")
        assert (search.inputs.num_threads, search.n_procs) == (1, 1)
        assert search.inputs.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] == "1"
        assert ct2t1w.inputs.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] == "1"
        assert petref2ct.inputs.registration_parameters["environ"][
            "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] == "1"  # fmt: skip
        reg = CFG.species.normalisation.registration
        assert search.inputs.convergence == (
            CFG.species.normalisation.brain_extraction.initialisation.iterations,
            reg.convergence_threshold,
            reg.convergence_window,
        )
        # the quick registration (with its SyN), every retry's and the head registration
        # too (brain extraction module docstring, "Determinism")
        for name in ("template_reg", "head_reg"):
            node = bex.get_node(name)
            assert (node.inputs.num_threads, node.n_procs) == (1, 1), name
            assert node.inputs.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] == "1", name
        kwargs = bex.get_node("quick_reg").inputs.registration_kwargs
        assert kwargs["num_threads"] == 1 and bex.get_node("quick_reg").n_procs == 1
        assert kwargs["environ"]["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] == "1"
        assert bex.get_node("n4_masked").inputs.num_threads == omp  # N4 keeps threads


def test_perturbed_starts_and_multistart_disagreement(tmp_path, monkeypatch):
    """The two starts are the initial transform moved +-shift along z and rotated +-rot
    about x through the brain centroid (T1w world); the disagreement is the largest
    pairwise distance at the brain centroid and the largest pairwise rotation."""
    from monkeybiz.transforms.convert import ras_to_lps
    from monkeybiz.workflows.pet.coreg import (
        multistart_disagreement,
        perturbed_starts,
        rotation_angle_deg,
    )

    monkeypatch.chdir(tmp_path)
    petref, mask, _ = _pet_head(tmp_path)
    init = np.eye(4)
    init[:3, 3] = [2.0, -3.0, 4.0]  # PET -> T1w
    matrix_to_itk_affine(ras_to_lps(np.linalg.inv(init)), "init.txt")
    plus, minus = perturbed_starts("init.txt", mask, 6.0, 6.0)

    def pet_to_t1w(f):
        return np.linalg.inv(lps_to_ras(itk_affine_to_matrix(f)))

    centre = np.zeros(3)  # the brain sphere's centre, T1w world
    for f, sign in ((plus, 1), (minus, -1)):
        m = pet_to_t1w(f)
        assert rotation_angle_deg(m @ np.linalg.inv(init)) == pytest.approx(6.0)
        # the brain centroid moves by the shift only (the rotation is about it)
        moved = transform_points(m @ np.linalg.inv(init), centre)
        np.testing.assert_allclose(moved, [0, 0, sign * 6.0], atol=1e-6)
    maps = [init, pet_to_t1w(plus), pet_to_t1w(minus)]
    mm, deg = multistart_disagreement(maps, centre)
    assert mm == pytest.approx(12.0) and deg == pytest.approx(12.0)
    assert multistart_disagreement([init, init, init], centre) == (0.0, 0.0)


def test_coreg_qc_multistart_warning(tmp_path, monkeypatch):
    from monkeybiz.transforms.convert import ras_to_lps

    monkeypatch.chdir(tmp_path)
    petref, mask, _ = _pet_head(tmp_path)
    matrix_to_itk_affine(np.eye(4), "final.txt")
    matrix_to_itk_affine(np.eye(4), "same.txt")
    off = np.eye(4)
    off[2, 3] = 3.0  # 3 mm along z: more than one 1.2 mm PET voxel
    matrix_to_itk_affine(ras_to_lps(np.linalg.inv(off)), "off.txt")
    settings = {"shift_mm": 6.0, "rot_deg": 6.0, "max_mm": 1.2, "max_deg": 1.0}
    qc_file, warnings_file = coreg_qc(
        "final.txt", "final.txt", petref, petref, mask, mask,
        multistart_xfms=[["same.txt"], ["same.txt"]], multistart=settings,
    )  # fmt: skip
    ms = json.loads(open(qc_file).read())["multistart"]
    assert ms["disagreement_mm"] == pytest.approx(0.0) and ms["max_mm"] == 1.2
    assert json.loads(open(warnings_file).read()) == []
    qc_file, warnings_file = coreg_qc(
        "final.txt", "final.txt", petref, petref, mask, mask,
        multistart_xfms=[["same.txt"], ["off.txt"]], multistart=settings,
    )  # fmt: skip
    ms = json.loads(open(qc_file).read())["multistart"]
    assert ms["disagreement_mm"] == pytest.approx(3.0)
    (w,) = json.loads(open(warnings_file).read())
    assert "not stable" in w["message"] and "3.0 mm" in w["message"]
    # With a CT the check is not run.
    assert json.loads(open(coreg_qc("final.txt", "final.txt", petref, petref, mask,
                                    mask)[0]).read())["multistart"] is None  # fmt: skip


def test_multistart_only_without_ct():
    for use_ct in (True, False):
        wf = init_pet_coreg_wf(CFG, use_ct, omp_nthreads=4, pet_voxel_mm=VOX)
        names = set(wf.list_node_names())
        assert ("multistart_registration" in names) is (not use_ct)
        if not use_ct:
            edges = _edges(wf)
            node = wf.get_node("multistart_registration")
            assert node.iterfield == ["initial_moving_transform"]
            assert node.inputs.num_threads == 1
            assert node.inputs.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] == "1"
            assert ("output_transform", "initial_xfm") in edges[
                ("init_search", "multistart_starts")
            ]
            assert ("out", "fixed_image_masks") in edges[
                ("t1w_mask_dilated", "multistart_registration")
            ]
            assert ("forward_transforms", "multistart_xfms") in edges[
                ("multistart_registration", "coreg_qc")
            ]
            starts = wf.get_node("multistart_starts").inputs
            co = CFG.settings.coreg
            assert (starts.shift_mm, starts.rot_deg) == (
                co.multistart_shift_mm, co.multistart_rot_deg
            )
            qc = wf.get_node("coreg_qc").inputs.multistart
            assert qc["max_deg"] == co.multistart_max_disagreement_deg
            assert qc["max_mm"] == pytest.approx(VOX)


def test_qc_nodes_rerun_when_their_helpers_change(monkeypatch):
    """The QC Function nodes carry a hash of the helper modules they import, so Nipype
    reruns them after an upgrade instead of finding them cached."""
    from monkeybiz.utils import provenance

    wf = init_pet_coreg_wf(CFG, False, pet_voxel_mm=VOX)
    first = wf.get_node("coreg_qc").inputs.code_hash
    assert isinstance(first, str) and len(first) == provenance.HASH_LENGTH
    provenance.helper_source_hash.cache_clear()
    real = provenance.Path.read_bytes
    monkeypatch.setattr(
        provenance.Path, "read_bytes", lambda self: real(self) + b"# changed\n"
    )
    changed = provenance.helper_source_hash(
        "monkeybiz.workflows.pet.coreg",
        "monkeybiz.workflows.pet.ct",
        "monkeybiz.workflows.anat.brainmask",
        "monkeybiz.transforms.convert",
    )
    assert changed != first
    provenance.helper_source_hash.cache_clear()
    monkeypatch.undo()
    from monkeybiz.workflows.anat.brainmask import init_brain_extraction_wf

    assert init_brain_extraction_wf(CFG).get_node("check_brain_volume").inputs.code_hash
    again = init_pet_coreg_wf(CFG, True, pet_voxel_mm=VOX)
    assert again.get_node("coreg_qc").inputs.code_hash == first


def test_rotation_xyz_is_right_handed():
    from monkeybiz.workflows.pet.ct import rotation_xyz

    assert np.allclose(rotation_xyz([90, 0, 0]) @ [0, 1, 0], [0, 0, 1])  # y to z about x
    assert np.allclose(rotation_xyz([0, 90, 0]) @ [0, 0, 1], [1, 0, 0])  # z to x about y
    assert np.allclose(rotation_xyz([0, 0, 90]) @ [1, 0, 0], [0, 1, 0])  # x to y about z
    R = rotation_xyz([10, 20, 30])
    assert np.allclose(R, rotation_xyz([0, 0, 30]) @ rotation_xyz([0, 20, 0])
                       @ rotation_xyz([10, 0, 0]))  # fmt: skip
    assert np.isclose(np.linalg.det(R), 1.0)


def test_ct_t1w_starts_rotate_about_the_brain_centroid(tmp_path, monkeypatch):
    """The first start is the centroid translation; the others rotate the CT about the
    T1w brain-mask centroid after it (the centroid stays where the translation put it)."""
    from monkeybiz.workflows.pet.ct import ct_t1w_starts, rotation_xyz

    monkeypatch.chdir(tmp_path)
    mask = np.zeros((20, 20, 20), np.uint8)
    mask[8:14, 6:12, 9:15] = 1
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-15, 4, 30]
    nib.Nifti1Image(mask, affine).to_filename(tmp_path / "mask.nii.gz")
    shift = np.eye(4)
    shift[:3, 3] = [3.0, -7.0, 11.0]  # fixed T1w point -> moving CT point (RAS)
    matrix_to_itk_affine(ras_to_lps(shift), tmp_path / "init.txt")
    starts = ct_t1w_starts(str(tmp_path / "init.txt"), str(tmp_path / "mask.nii.gz"),
                           [[-60, 0, 0], [0, 0, 30]])  # fmt: skip
    assert len(starts) == 3
    assert np.allclose(itk_affine_to_matrix(starts[0]), ras_to_lps(shift))
    centre = affine[:3, :3] @ np.argwhere(mask).mean(axis=0) + affine[:3, 3]
    for path, angles in zip(starts[1:], ([-60, 0, 0], [0, 0, 30]), strict=True):
        fixed_to_ct = lps_to_ras(itk_affine_to_matrix(path))
        ct_to_t1w = np.linalg.inv(fixed_to_ct)
        assert np.allclose(ct_to_t1w[:3, :3], rotation_xyz(angles))
        # the CT point that the translation put at the centroid stays there
        assert np.allclose(transform_points(ct_to_t1w, centre + shift[:3, 3]), centre)


def test_select_ct_start_keeps_the_translation_unless_clearly_better():
    from monkeybiz.workflows.pet.ct import select_ct_start

    rotations = [[-60, 0, 0], [-30, 0, 0], [30, 0, 0], [60, 0, 0]]
    files = [[f"start{k}.mat"] for k in range(5)]
    # a pose that differs by 45 degrees: -60 wins by 0.008
    kept, start = select_ct_start(files, [-0.1608, -0.1688, -0.1611, -0.1642, None],
                                  rotations, 0.002)  # fmt: skip
    assert kept == ["start1.mat"] and start["chosen"] == 1
    assert start["chosen_rotation_deg"] == [-60.0, 0.0, 0.0]
    assert start["improvement"] == pytest.approx(0.008)
    assert start["metric"][4] is None  # a failed metric value is never chosen
    # a rotated start better by noise only: the translation-only result is kept
    kept, start = select_ct_start(files, [-0.3354, -0.3342, -0.3353, -0.3358, -0.1977],
                                  rotations, 0.002)  # fmt: skip
    assert kept == ["start0.mat"] and start["chosen"] == 0 and start["best"] == 3
    # no rotated starts: the translation only, as before
    kept, start = select_ct_start([["a.mat"]], [-0.2], [], 0.002)
    assert kept == ["a.mat"] and start["rotations_deg"] == [[0.0, 0.0, 0.0]]


def test_start_rotations_are_opt_in():
    """The rotated CT to T1w starts run only with ct.registration_starts rotated."""
    assert CFG.settings.ct.registration_starts == "translation"
    assert start_rotations(CFG) == []
    assert start_rotations(ROTATED) == [[-60.0, 0.0, 0.0], [-30.0, 0.0, 0.0], [30.0, 0.0, 0.0],
                                        [60.0, 0.0, 0.0]]  # fmt: skip
    custom = ROTATED.with_overrides(**{"settings.ct.t1w_start_rotations_deg": [[0, 45, 0]]})
    assert start_rotations(custom) == [[0.0, 45.0, 0.0]]
    assert start_rotations(custom.with_overrides(
        **{"settings.ct.registration_starts": "translation"})) == []


def test_merge_ct_qc_adds_the_start(tmp_path, monkeypatch):
    from monkeybiz.workflows.pet.ct import merge_ct_qc

    monkeypatch.chdir(tmp_path)
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "ct_qc.json").write_text(json.dumps({"mode_used": "identity"}))
    out = merge_ct_qc(str(tmp_path / "in" / "ct_qc.json"), {"chosen": 1})
    assert json.loads(open(out).read()) == {"mode_used": "identity",
                                            "ct_to_t1w_start": {"chosen": 1}}  # fmt: skip
    out = merge_ct_qc(str(tmp_path / "in" / "ct_qc.json"), None)
    assert json.loads(open(out).read())["ct_to_t1w_start"] is None


def test_ct_start_function_nodes_run(tmp_path):
    """ct_t1w_starts, select_ct_start and merge_ct_qc as the Function nodes of the CT
    workflow (their source runs on its own, so every name must be imported inside), with
    the rotated starts (--ct-starts rotated)."""
    wf = init_ct_coreg_wf(ROTATED, pet_voxel_mm=VOX)
    mask = np.zeros((10, 10, 10), np.uint8)
    mask[3:7, 3:7, 3:7] = 1
    nib.Nifti1Image(mask, np.eye(4)).to_filename(tmp_path / "mask.nii.gz")
    matrix_to_itk_affine(np.eye(4), tmp_path / "init.txt")
    starts = wf.get_node("ct2t1w_starts")
    starts.base_dir = str(tmp_path)
    starts.inputs.initial_xfm = str(tmp_path / "init.txt")
    starts.inputs.t1w_brain_mask = str(tmp_path / "mask.nii.gz")
    paths = starts.run().outputs.starts
    assert len(paths) == 1 + len(CFG.settings.ct.t1w_start_rotations_deg)
    select = wf.get_node("ct2t1w_select")
    select.base_dir = str(tmp_path)
    select.inputs.forward_transforms = [[p] for p in paths]
    select.inputs.metric_values = [-0.16, -0.17, -0.16, -0.16, -0.15]
    result = select.run().outputs
    assert result.forward_transforms == [paths[1]] and result.start["chosen"] == 1
    merge = wf.get_node("ct_qc")
    merge.base_dir = str(tmp_path)
    (tmp_path / "qc.json").write_text("{}")
    merge.inputs.qc_json = str(tmp_path / "qc.json")
    merge.inputs.ct2t1w_start = result.start
    out = merge.run().outputs.out
    assert json.loads(open(out).read())["ct_to_t1w_start"]["chosen"] == 1


def test_select_ct_start_screens_implausible_poses(tmp_path, monkeypatch):
    """A result whose CT skull interior misses the T1w brain mask is not kept, however
    good its MI (as a +60 degree start can); when no result is
    plausible the best MI is kept and the QC check warns later."""
    from monkeybiz.workflows.pet.ct import select_ct_start

    monkeypatch.chdir(tmp_path)
    brain = np.zeros((30, 30, 30), np.uint8)
    brain[10:20, 10:20, 10:20] = 1
    nib.Nifti1Image(brain, np.eye(4)).to_filename(tmp_path / "brain.nii.gz")
    nib.Nifti1Image(brain.astype(np.float32), np.eye(4)).to_filename(tmp_path / "t1w.nii.gz")
    nib.Nifti1Image(brain, np.eye(4)).to_filename(tmp_path / "skull.nii.gz")
    xfms = []
    for k, shift in enumerate(([0, 0, 0], [0, 7, 0], [0, 0, 1])):
        M = np.eye(4)
        M[:3, 3] = shift
        matrix_to_itk_affine(ras_to_lps(M), tmp_path / f"x{k}.txt")
        xfms.append([str(tmp_path / f"x{k}.txt")])
    masks = {"ct_skull_mask": str(tmp_path / "skull.nii.gz"),
             "t1w_preproc": str(tmp_path / "t1w.nii.gz"),
             "t1w_brain_mask": str(tmp_path / "brain.nii.gz"), "min_dice": 0.8}  # fmt: skip
    # start 1 (shifted 7 mm, Dice 0.3) has the best MI, start 2 (1 mm, Dice 0.9) the next
    kept, start = select_ct_start(xfms, [-0.160, -0.170, -0.168], [[0, 0, 0], [0, 0, 0]],
                                  0.002, **masks)  # fmt: skip
    assert start["plausible"] == [True, False, True]
    assert start["dice"][0] == pytest.approx(1.0) and start["dice"][1] < 0.8
    assert start["chosen"] == 2 and kept == xfms[2]
    # nothing plausible: the best MI
    kept, start = select_ct_start(xfms, [-0.160, -0.170, -0.168], [[0, 0, 0], [0, 0, 0]],
                                  0.002, **{**masks, "min_dice": 1.01})  # fmt: skip
    assert not any(start["plausible"]) and start["chosen"] == 1
