"""CT and PET to T1w coregistration on the synthetic dataset (slow; needs ANTs).

One Nipype run builds five workflows on the no-motion phantom (``make_synthetic(...,
motion=False)``, so the petref sits in the reference head position that
``pet_to_t1w_true`` is defined for):

* ``ct``: :func:`init_ct_coreg_wf` on the synthetic CT (``assert`` mode, which must pass:
  PET and CT share one grid and affine, so the PET-to-CT registration from the headers
  stays within ``header_tolerance_mm`` and ``header_tolerance_deg`` of identity), and
  ``coreg_ct``: :func:`init_pet_coreg_wf` initialised from its chain;
* ``coreg_search``: :func:`init_pet_coreg_wf` without CT (the ``antsAI`` search start
  and the multi-start agreement check);
* ``coreg_affine`` and ``ct_affine``/``coreg_ct_affine`` (``--coreg-dof
  affine``): the same registrations, without and with the CT, against a T1w whose header
  voxel size is scaled by ``T1W_SCALE`` (1.05: the head 5 % larger in the T1w world,
  about the grid origin); the affine PET to T1w transform must recover the scale within
  1 percent (singular values) and the scaled truth within one PET voxel;
* ``ct_shifted``: the same CT with ``SHIFT_MM`` (10 mm) added to its affine translation,
  so the headers disagree: the registration residual exceeds the tolerance, the
  registered transform must be used and one warning recorded; ``coreg_shifted`` is
  initialised from that chain, and its composed initial transform is checked numerically
  against ``ITK(PETref -> CT) @ ITK(CT -> T1w)``.

The PET-to-CT frame check registers the whole-scan time-weighted average (``twa``;
PETPrep's ``_extract_twa_image`` on the same grid as the petref), which the QC records as
``FrameCheckImage``.

Inputs besides the phantom's own PET, CT and T1w: the petref is the ``twa-window``
reference (the early-window option: the frame-duration-weighted mean of the frames whose
midpoints fall within ``settings.petref.window_min`` after injection, as the pipeline
builds it with HMC off: :func:`~monkeybiz.workflows.pet.petref.extract_reference`); the
T1w brain mask is the truth brain (labels 1 to 5) and ``t1w_preproc`` the raw synthetic
T1w. No PET brain mask is used anywhere. The CT to T1w registration runs from the default
translation start only.

Errors: a recovered PET-to-T1w RAS point map ``R`` against the truth ``T``:
``E = inv(T) @ R``; translation = displacement of the head centre by ``E`` (mm), rotation =
rotation angle of ``E``. Tolerance for the final PET to T1w transform (with and without
CT initialisation, and after the fallback): one PET voxel and 1 degree.

The intermediate CT hops (CT to T1w, the registered PETref to CT of the fallback, and the
composed initialisation) are held to one PET voxel but only ``CT_ROT_TOL_DEG`` (2.5
degrees): the phantom CT is uniform soft tissue inside a thin, nearly concentric
ellipsoidal skull and scalp, so a rotation about the head centre barely changes it and
MI constrains the rotation weakly. Observed on this phantom: translation below 0.35 mm,
rotation 0.2 to 2.0 degrees depending on the sampling seed and thread count (1.7 degrees
for CT to T1w with ``ANTS_SEED`` single-threaded). The PET to T1w refinement removes it.
ANTs runs single-threaded here, so that the seeded run is reproducible.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import load_config
from monkeybiz.transforms.convert import (
    is_proper_rotation,
    itk_affine_to_matrix,
    lps_to_ras,
    transform_points,
)
from monkeybiz.transforms.registry import CT, PETREF, T1W, TransformRegistry
from monkeybiz.workflows.pet.coreg import init_pet_coreg_wf, rotation_angle_deg
from monkeybiz.workflows.pet.ct import init_ct_coreg_wf
from tests.make_synthetic import PET_VOXEL_MM, make_synthetic

pytestmark = pytest.mark.slow

CFG = load_config("cynomolgus")
#: The PET voxel size given to the coregistration workflows (the pipeline reads it from
#: the PET header): a 1.2 mm PET voxel, as the defaults assume.
VOX = 1.2
N_PROCS = min(os.cpu_count() or 1, 16)
OMP_NTHREADS = 1  # single-threaded ANTs: with ANTS_RANDOM_SEED the run is reproducible
ANTS_SEED = "20260926"
TRANS_TOL_MM, ROT_TOL_DEG = PET_VOXEL_MM, 1.0
CT_ROT_TOL_DEG = 2.5  # CT -> T1w hop only; see the module docstring
SEARCH_ROT_TOL_DEG = 5.0  # the antsAI search result itself (2 mm copies, 10 iterations)
SHIFT_MM = np.array([6.0, 0.0, -8.0])  # added to the CT affine translation; norm 10 mm
T1W_SCALE = 1.05  # The T1w header voxel size scaled by this factor
CFG_AFFINE = CFG.with_overrides(**{"settings.coreg.dof": "affine"})
BRAIN_LABELS = (1, 2, 3, 4, 5)

CT_FIELDS = ["petref2ct_xfm", "ct2t1w_xfm", "ct_skull_mask", "qc_json", "warnings_json"]
COREG_FIELDS = ["petref2anat_xfm", "anat2petref_xfm", "petref_t1w", "qc_json", "warnings_json"]


def _inputs(bids: Path, work: Path) -> dict[str, str]:
    from monkeybiz.workflows.pet.petref import extract_reference, window_frames

    work.mkdir(parents=True, exist_ok=True)
    pet = next((bids / "sub-01/ses-01/pet").glob("*_pet.nii.gz"))
    meta = json.loads(pet.with_name(pet.name.replace(".nii.gz", ".json")).read_text())
    cwd = os.getcwd()
    os.chdir(work)
    try:
        frames = window_frames(meta, CFG.settings.petref.window_min)[0]
        assert 1 < len(frames) < len(meta["FrameDuration"])  # an early subset, not all
        petref = extract_reference(
            str(pet), "twa-window", meta["FrameTimesStart"], meta["FrameDuration"], frames
        )
        twa = extract_reference(str(pet), "twa", meta["FrameTimesStart"], meta["FrameDuration"])
    finally:
        os.chdir(cwd)
    seg = nib.load(next(bids.glob("truth/*_space-T1w_dseg.nii.gz")))
    brain = np.isin(np.asanyarray(seg.dataobj), BRAIN_LABELS).astype(np.uint8)
    t1w_mask = work / "t1w_brain_mask.nii.gz"
    nib.Nifti1Image(brain, seg.affine).to_filename(t1w_mask)

    ct = next((bids / "sub-01/ses-01/ct").glob("*_ct.nii.gz"))
    img = nib.load(ct)
    affine = img.affine.copy()
    affine[:3, 3] += SHIFT_MM
    shifted = nib.Nifti1Image(np.asanyarray(img.dataobj), affine, img.header)
    shifted.set_sform(affine, code=1)
    shifted.set_qform(affine, code=1)
    ct_shifted = work / "ct_shifted.nii.gz"
    shifted.to_filename(ct_shifted)
    t1w = next((bids / "sub-01/ses-01/anat").glob("*_T1w.nii.gz"))
    scaled = {}
    for key, path in (("t1w_scaled", t1w), ("t1w_brain_mask_scaled", t1w_mask)):
        img = nib.load(path)
        affine = img.affine.copy()
        affine[:3, :3] *= T1W_SCALE  # world = origin + 1.05 (world - origin)
        out = nib.Nifti1Image(np.asanyarray(img.dataobj), affine, img.header)
        out.set_sform(affine, code=1)
        out.set_qform(affine, code=1)
        scaled[key] = str(work / f"{key}.nii.gz")
        out.to_filename(scaled[key])
    return {
        "petref": str(petref),
        "twa": str(twa),
        "t1w_preproc": str(t1w),
        "t1w_brain_mask": str(t1w_mask),
        "ct": str(ct),
        "ct_shifted": str(ct_shifted),
        **scaled,
    }


def _scale_about_origin(affine: np.ndarray) -> np.ndarray:
    """The RAS map from the T1w world to the scaled-header T1w world (``T1W_SCALE``): a
    scaling about the grid origin, the translation both headers share."""
    origin = np.asarray(affine)[:3, 3]
    S = np.eye(4)
    S[:3, :3] *= T1W_SCALE
    S[:3, 3] = origin - T1W_SCALE * origin
    return S


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Run the five workflows once; return (outputs, truth, wall time, registry)."""
    base = tmp_path_factory.mktemp("ct_coreg")
    bids = base / "bids"
    make_synthetic(bids, seed=0, motion=False)
    truth = json.loads((bids / "truth.json").read_text())
    inputs = _inputs(bids, base / "inputs")

    wf = pe.Workflow(name="ct_coreg_test", base_dir=str(base / "work"))
    wf.config["execution"]["crashdump_dir"] = str(base)
    kw = {"omp_nthreads": OMP_NTHREADS, "pet_voxel_mm": VOX}
    subs = {
        "ct": init_ct_coreg_wf(CFG, name="ct", **kw),
        "ct_shifted": init_ct_coreg_wf(CFG, name="ct_shifted", **kw),
        "coreg_ct": init_pet_coreg_wf(CFG, True, name="coreg_ct", **kw),
        "coreg_search": init_pet_coreg_wf(CFG, False, name="coreg_search", **kw),
        "coreg_shifted": init_pet_coreg_wf(CFG, True, name="coreg_shifted", **kw),
        "coreg_affine": init_pet_coreg_wf(CFG_AFFINE, False, name="coreg_affine", **kw),
        "ct_affine": init_ct_coreg_wf(CFG_AFFINE, name="ct_affine", **kw),
        "coreg_ct_affine": init_pet_coreg_wf(CFG_AFFINE, True, name="coreg_ct_affine", **kw),
    }
    registry = TransformRegistry()
    registry.update(subs["ct"].registry.rebased("ct"))
    registry.update(subs["coreg_ct"].registry.rebased("coreg_ct"))
    for name, sub in subs.items():
        scaled = "affine" in name
        sub.inputs.inputnode.petref = inputs["petref"]
        sub.inputs.inputnode.t1w_preproc = inputs["t1w_scaled" if scaled else "t1w_preproc"]
        sub.inputs.inputnode.t1w_brain_mask = inputs[
            "t1w_brain_mask_scaled" if scaled else "t1w_brain_mask"]  # fmt: skip
    for ct_name in ("ct", "ct_shifted", "ct_affine"):
        subs[ct_name].inputs.inputnode.twa = inputs["twa"]
    subs["ct"].inputs.inputnode.ct = inputs["ct"]
    subs["ct_affine"].inputs.inputnode.ct = inputs["ct"]
    subs["ct_shifted"].inputs.inputnode.ct = inputs["ct_shifted"]
    for ct_name, coreg_name in (("ct", "coreg_ct"), ("ct_shifted", "coreg_shifted"),
                                ("ct_affine", "coreg_ct_affine")):  # fmt: skip
        wf.connect(
            subs[ct_name],
            "outputnode.petref2ct_xfm",
            subs[coreg_name],
            "inputnode.petref2ct_xfm",
        )
        wf.connect(
            subs[ct_name], "outputnode.ct2t1w_xfm", subs[coreg_name], "inputnode.ct2t1w_xfm"
        )
        wf.connect(
            subs[ct_name], "outputnode.ct_skull_mask", subs[coreg_name], "inputnode.ct_skull_mask"
        )
    keys = [(n, f) for n in ("ct", "ct_shifted", "ct_affine") for f in CT_FIELDS]
    keys += [(n, f) for n in ("coreg_ct", "coreg_search", "coreg_shifted", "coreg_affine",
                              "coreg_ct_affine") for f in COREG_FIELDS]  # fmt: skip
    collect = pe.Node(niu.Merge(len(keys), no_flatten=True), name="collect")
    for i, (n, f) in enumerate(keys, start=1):
        wf.connect(subs[n], f"outputnode.{f}", collect, f"in{i}")

    old_seed = os.environ.get("ANTS_RANDOM_SEED")
    os.environ["ANTS_RANDOM_SEED"] = ANTS_SEED
    try:
        start = time.monotonic()
        graph = wf.run(plugin="MultiProc", plugin_args={"n_procs": N_PROCS})
        wall = time.monotonic() - start
    finally:
        if old_seed is None:
            os.environ.pop("ANTS_RANDOM_SEED", None)
        else:
            os.environ["ANTS_RANDOM_SEED"] = old_seed
    (node,) = [n for n in graph.nodes() if n.name == "collect"]
    outputs = {f"{n}.{f}": v for (n, f), v in zip(keys, node.result.outputs.out, strict=True)}
    outputs.update(inputs)
    print(f"\nct/coreg synthetic run: wall time {wall:.1f} s ({N_PROCS} processes)")
    return outputs, truth, wall, registry


def _point_map(xfm: str) -> np.ndarray:
    """RAS src-to-dst point map of an ITK ``Transform(src, dst)`` file."""
    M = itk_affine_to_matrix(xfm)
    assert is_proper_rotation(M)
    return np.linalg.inv(lps_to_ras(M))


def _errors(recovered: np.ndarray, true: np.ndarray, centre: np.ndarray) -> tuple[float, float]:
    E = np.linalg.inv(true) @ recovered
    return (
        float(np.linalg.norm(transform_points(E, centre) - centre)),
        rotation_angle_deg(E),
    )


def _report(label: str, err: tuple[float, float]) -> None:
    print(f"{label:48s} translation {err[0]:.3f} mm  rotation {err[1]:.3f} deg")


def _check(label: str, recovered, true, centre, rot_tol: float = ROT_TOL_DEG) -> None:
    err = _errors(recovered, true, centre)
    _report(label, err)
    assert err[0] <= TRANS_TOL_MM and err[1] <= rot_tol, (label, err)


def test_assert_mode_passes_on_shared_frame(run):
    outputs, truth, _, _ = run
    qc = json.loads(Path(outputs["ct.qc_json"]).read_text())
    print("\nct_qc.json:", json.dumps({k: qc[k] for k in list(qc)[:7]}))
    assert qc["FrameCheckImage"] == "twa"  # The whole-scan TWA, not the petref
    assert qc["mode_requested"] == "assert"
    assert qc["mode_used"] == "identity"
    assert qc["assertion_passed"] is True
    assert qc["header_residual_mm"] <= CFG.settings.ct.header_tolerance_mm
    assert qc["header_residual_deg"] <= CFG.settings.ct.header_tolerance_deg
    assert json.loads(Path(outputs["ct.warnings_json"]).read_text()) == []
    np.testing.assert_allclose(_point_map(outputs["ct.petref2ct_xfm"]), np.eye(4))
    # skull interior = csf + brain ellipsoid, about 26.5 mL
    assert qc["ct_skull_interior_ml"] == pytest.approx(
        4 / 3 * np.pi * 18 * 22 * 16 / 1000, rel=0.15
    )


def test_ct_chain_recovers_truth(run):
    outputs, truth, _, _ = run
    true = np.array(truth["pet_to_t1w_true"])
    centre = np.array(truth["motion_centre_ras"])
    # CT world = PET world (ct_to_pet_true is identity), so CT -> T1w is pet_to_t1w_true.
    ct2t1w = _point_map(outputs["ct.ct2t1w_xfm"])
    ct_true = true @ np.array(truth["ct_to_pet_true"])
    _check("CT -> T1w", ct2t1w, ct_true, centre, CT_ROT_TOL_DEG)
    chain = ct2t1w @ _point_map(outputs["ct.petref2ct_xfm"])
    _check("PETref -> CT -> T1w (initialisation)", chain, true, centre, CT_ROT_TOL_DEG)


@pytest.mark.parametrize("name", ["coreg_ct", "coreg_search"])
def test_pet_to_t1w_recovers_truth(run, name):
    outputs, truth, _, _ = run
    true = np.array(truth["pet_to_t1w_true"])
    centre = np.array(truth["motion_centre_ras"])
    fwd = _point_map(outputs[f"{name}.petref2anat_xfm"])
    _check(f"PETref -> T1w ({name})", fwd, true, centre)
    inv = _point_map(outputs[f"{name}.anat2petref_xfm"])
    np.testing.assert_allclose(inv @ fwd, np.eye(4), atol=1e-5)
    qc = json.loads(Path(outputs[f"{name}.qc_json"]).read_text())
    print(
        f"{name} coreg_qc: init {qc['initialisation']}, initial-to-final "
        f"{qc['initial_to_final_translation_mm']:.3f} mm "
        f"{qc['initial_to_final_rotation_deg']:.3f} deg, "
        f"Dice(CT skull interior, T1w mask) {qc['dice_ct_skull_interior_t1w_mask']}"
    )
    assert qc["initialisation"] == ("ct" if name == "coreg_ct" else "search")
    np.testing.assert_allclose(qc["final_pet_to_t1w_ras"], fwd, atol=1e-6)
    # The phantom's brain is brighter than its scalp: the contrast check passes.
    print(f"{name} contrast ratio {qc['contrast_ratio']:.3f} (minimum {qc['contrast_min']})")
    assert qc["contrast_ratio"] >= qc["contrast_min"] == CFG.settings.coreg_contrast_min
    warnings = json.loads(Path(outputs[f"{name}.warnings_json"]).read_text())
    messages = [w["message"] for w in warnings]
    if name == "coreg_ct":
        # The synthetic skull interior is csf + brain; the T1w mask is the brain labels
        # (csf included), so the two masks overlap closely once CT -> T1w is right.
        assert 0.8 < qc["dice_ct_skull_interior_t1w_mask"] <= 1.0
        assert qc["initialisation_search"] is None
        assert messages == []
    else:
        assert qc["dice_ct_skull_interior_t1w_mask"] is None
        # The search result, the grid it searched and its boundary flag are recorded;
        # without a CT one warning says nothing checks the registration independently.
        found = qc["initialisation_search"]
        print(f"{name} antsAI search: {json.dumps(found)}")
        assert found["searched_rotation_deg"] == pytest.approx(
            CFG.species.normalisation.brain_extraction.initialisation.arc_fraction * 180
        )
        assert found["on_boundary"] is False
        # The search runs on 2 mm copies: its own result is held to two search voxels.
        err = _errors(np.array(qc["initial_pet_to_t1w_ras"]), true, centre)
        _report("antsAI search (initialisation)", err)
        search_mm = CFG.species.normalisation.brain_extraction.initialisation.resolution_mm
        assert err[0] <= 2 * search_mm and err[1] <= SEARCH_ROT_TOL_DEG, err
        # Multi-start agreement: the registrations from the two perturbed
        # starts land on the same result, within one PET voxel and one degree.
        ms = qc["multistart"]
        print(f"{name} multi-start disagreement {ms['disagreement_mm']:.3f} mm "
              f"{ms['disagreement_deg']:.3f} deg (limits {ms['max_mm']} mm, {ms['max_deg']} deg)")
        # (limits: one PET voxel, the VOX passed to the workflow, and 1 degree)
        assert ms["max_mm"] == pytest.approx(VOX)
        assert ms["disagreement_mm"] <= ms["max_mm"]
        assert ms["disagreement_deg"] <= ms["max_deg"] == ROT_TOL_DEG
        assert messages == [m for m in messages if m.startswith("no CT check available")]
        assert len(messages) == 1
    img = nib.load(outputs[f"{name}.petref_t1w"])  # desc-coreg_petref, on the T1w grid
    assert list(img.shape) == truth["shapes"]["t1w"]
    np.testing.assert_allclose(img.affine, truth["affines"]["t1w"], atol=1e-4)


def test_assert_mode_falls_back_on_shifted_header(run):
    outputs, truth, _, _ = run
    qc = json.loads(Path(outputs["ct_shifted.qc_json"]).read_text())
    print("\nct_shifted ct_qc.json:", json.dumps({k: qc[k] for k in list(qc)[:7]}))
    assert qc["mode_used"] == "register"
    assert qc["assertion_passed"] is False
    assert qc["header_residual_mm"] == pytest.approx(10.0, abs=1.0)  # the 10 mm shift
    assert qc["header_residual_mm"] > CFG.settings.ct.header_tolerance_mm
    warnings = json.loads(Path(outputs["ct_shifted.warnings_json"]).read_text())
    assert len(warnings) == 1, warnings  # one warning, no second assertion
    assert "do not share a frame of reference" in warnings[0]["message"]
    assert warnings[0]["stage"] == "ct"

    true = np.array(truth["pet_to_t1w_true"])
    centre = np.array(truth["motion_centre_ras"])
    shift = np.eye(4)
    shift[:3, 3] = SHIFT_MM  # PET world -> shifted CT world
    petref2ct = _point_map(outputs["ct_shifted.petref2ct_xfm"])
    _check("PETref -> CT (registered, shifted CT)", petref2ct, shift, centre, CT_ROT_TOL_DEG)
    ct2t1w = _point_map(outputs["ct_shifted.ct2t1w_xfm"])
    ct_true = true @ np.linalg.inv(shift)
    _check("CT -> T1w (shifted CT)", ct2t1w, ct_true, centre, CT_ROT_TOL_DEG)
    chain = ct2t1w @ petref2ct
    _check("PETref -> CT -> T1w (shifted CT)", chain, true, centre, CT_ROT_TOL_DEG)
    fwd = _point_map(outputs["coreg_shifted.petref2anat_xfm"])
    _check("PETref -> T1w (coreg_shifted)", fwd, true, centre)
    # The composed initial transform of coreg_shifted (ComposeMultiTransform in the
    # registry's list order) is the chain CT -> T1w after PETref -> CT, as point maps:
    # the ITK matrix ITK(PETref -> CT) @ ITK(CT -> T1w). Non-commuting here (10 mm shift
    # and the residual CT -> T1w rotation).
    init = np.array(json.loads(Path(outputs["coreg_shifted.qc_json"]).read_text())[
        "initial_pet_to_t1w_ras"])  # fmt: skip
    np.testing.assert_allclose(init, ct2t1w @ petref2ct, atol=1e-4)
    itk = itk_affine_to_matrix(outputs["ct_shifted.petref2ct_xfm"]) @ itk_affine_to_matrix(
        outputs["ct_shifted.ct2t1w_xfm"]
    )
    np.testing.assert_allclose(np.linalg.inv(lps_to_ras(itk)), init, atol=1e-4)


@pytest.mark.parametrize("name", ["coreg_affine", "coreg_ct_affine"])
def test_affine_recovers_a_scaled_t1w_header(run, name):
    """--coreg-dof affine recovers a T1w whose header is scaled by 1.05, within
    1 percent (every singular value), and the scaled truth within one PET voxel."""
    from monkeybiz.workflows.pet.coreg import scale_factors

    outputs, truth, _, _ = run
    true = _scale_about_origin(nib.load(outputs["t1w_scaled"]).affine) @ np.array(
        truth["pet_to_t1w_true"])  # fmt: skip
    centre = np.array(truth["motion_centre_ras"])
    M = np.linalg.inv(lps_to_ras(itk_affine_to_matrix(outputs[f"{name}.petref2anat_xfm"])))
    factors = scale_factors(M)
    print(f"\n{name}: scale factors {', '.join(f'{f:.4f}' for f in factors)}")
    assert all(abs(f / T1W_SCALE - 1) <= 0.01 for f in factors), factors
    shift = transform_points(M, centre) - transform_points(true, centre)
    print(f"{name}: {np.linalg.norm(shift):.3f} mm from the scaled truth at the head centre")
    assert np.linalg.norm(shift) <= TRANS_TOL_MM
    qc = json.loads(Path(outputs[f"{name}.qc_json"]).read_text())
    assert qc["dof"] == "affine" and qc["scale_factors"] == pytest.approx(factors)
    assert qc["affine_scale_range"] == [0.9, 1.1]
    warnings = [w["message"] for w in json.loads(Path(outputs[f"{name}.warnings_json"])
                                                 .read_text())]  # fmt: skip
    assert not any("settings.coreg.affine_scale_range" in m for m in warnings), warnings
    if name == "coreg_ct_affine":
        ct_factors = qc["ct_to_t1w_scale_factors"]
        print(f"{name}: CT to T1w scale factors {', '.join(f'{f:.4f}' for f in ct_factors)}")
        assert all(abs(f / T1W_SCALE - 1) <= 0.02 for f in ct_factors), ct_factors
    # the inverse written next to it inverts the affine
    inv = itk_affine_to_matrix(outputs[f"{name}.anat2petref_xfm"])
    np.testing.assert_allclose(inv @ itk_affine_to_matrix(outputs[f"{name}.petref2anat_xfm"]),
                               np.eye(4), atol=1e-5)


def test_registry_compose_matches_files(run):
    """The merged registry's PETref -> CT -> T1w chain names the files that were written."""
    _, _, wall, registry = run
    chain = registry.compose([PETREF, CT, T1W])
    assert [(p.node, p.field, inv) for p, inv in chain] == [
        ("ct.outputnode", "ct2t1w_xfm", False),
        ("ct.outputnode", "petref2ct_xfm", False),
    ]
    print(f"wall time {wall:.1f} s")


def test_downsample_ct_only_when_finer(tmp_path, monkeypatch):
    """``ResampleImageBySpacing`` runs for a CT finer than ``downsample_to_mm`` only."""
    from monkeybiz.workflows.pet.ct import downsample_ct, squeeze_image

    monkeypatch.chdir(tmp_path)
    target = float(CFG.settings.ct.downsample_to_mm)
    affine = np.diag([-0.32, -0.32, 0.32, 1.0])  # LAS, as real scanner CTs
    affine[:3, 3] = [20.0, 20.0, -20.0]
    shape = (125, 125, 125)
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    xyz = ijk @ affine[:3, :3].T + affine[:3, 3]
    centre = np.array([1.0, -2.0, 3.0])
    ball = np.linalg.norm(xyz - centre, axis=-1) <= 8.0
    data = np.where(ball, 1000, -1000).astype(np.int16)[..., None]  # trailing singleton
    nib.Nifti1Image(data, affine).to_filename("fine.nii.gz")
    squeezed = squeeze_image("fine.nii.gz")
    out = nib.load(downsample_ct(squeezed, target))
    np.testing.assert_allclose(out.header.get_zooms()[:3], [target] * 3, atol=1e-4)
    np.testing.assert_allclose(np.sign(np.diag(out.affine)[:3]), [-1, -1, 1])
    values = np.asanyarray(out.dataobj)
    bright = np.argwhere(values > 0)
    np.testing.assert_allclose(
        bright.mean(0) @ out.affine[:3, :3].T + out.affine[:3, 3], centre, atol=0.3
    )
    # already coarse enough: the same file comes back
    assert downsample_ct(downsample_ct(squeezed, target), target) == str(
        tmp_path / "ct_downsampled.nii.gz"
    )
