"""The T1w orientation check (monkeybiz.workflows.anat.orientation).

The synthetic head of ``tests/make_synthetic.py`` is nested ellipsoids, symmetric under
the three 180 degree rotations about its axes up to two small compartments and its bias
field: the registration MI of those flipped poses on their overlap is as good as the true
pose's, and the full-domain score (each pose carried into the whole template domain)
must still find the true rotation. With a
cut-off neck and a bright face in the scalp and skull (:func:`asymmetric_t1w`)
every axis rotation is distinguishable, so a copy whose header is rotated by 90 degrees
must be detected and corrected back to the unrotated header exactly. The template is the
image itself on an axis-aligned grid (:func:`axis_aligned_template`), as the phantom
template of ``tests/test_anat_synthetic.py``. The 24 short registrations take about 5 s
per check (ANTs; skipped without it).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from monkeybiz.conf import load_config
from monkeybiz.workflows.anat.orientation import (
    ORIENTATION_STAGE,
    check_t1w_orientation,
    describe_rotation,
    nearest_axis_rotation,
    proper_axis_rotations,
    rewrite_header,
    rotation_axis_text,
    sidecar_meta,
)

CFG = load_config("cynomolgus")
#: A mislabelled header: true world = R @ header world.
R_TRUE = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
#: The asymmetry: the scalp and skull (tests/make_synthetic.py labels) are cut away (set
#: to background) where they lie more than these distances (mm, T1w world) behind and
#: below the head centre, and made bright where they lie in front and below: a cut-off
#: neck and a face. The brain is untouched.
CUT_POSTERIOR_MM = 8.0
CUT_INFERIOR_MM = 0.0
FACE_ANTERIOR_MM = 8.0
FACE_T1W = 900.0
SCALP_SKULL_LABELS = (6, 7)

needs_ants = pytest.mark.skipif(shutil.which("antsRegistration") is None,
                                reason="ANTs antsRegistration not on PATH")  # fmt: skip


def asymmetric_t1w(t1w_file: Path, truth_file: Path, out_file: Path) -> Path:
    """The synthetic T1w with a cut-off neck and a bright face (no longer symmetric)."""
    img = nib.load(t1w_file)
    data = img.get_fdata(dtype=np.float32)
    labels = np.asanyarray(nib.load(truth_file).dataobj)
    ijk = np.indices(data.shape).reshape(3, -1).T
    world = ijk @ img.affine[:3, :3].T + img.affine[:3, 3]
    offset = (world - world[labels.ravel() > 0].mean(axis=0)).reshape(*data.shape, 3)
    outer = np.isin(labels, SCALP_SKULL_LABELS)
    below = offset[..., 2] < -CUT_INFERIOR_MM
    data[outer & below & (offset[..., 1] < -CUT_POSTERIOR_MM)] = 0.0
    data[outer & below & (offset[..., 1] > FACE_ANTERIOR_MM)] = FACE_T1W
    out = nib.Nifti1Image(data, img.affine, img.header)
    out.set_data_dtype(np.float32)
    out.to_filename(out_file)
    return out_file


def axis_aligned_template(t1w_file: Path, out_file: Path) -> Path:
    """``t1w_file`` written on an axis-aligned grid with the same centre (a template)."""
    img = nib.load(t1w_file)
    data = img.get_fdata(dtype=np.float32)
    zooms = np.array(img.header.get_zooms()[:3])
    centre_vox = (np.array(data.shape) - 1) / 2
    centre_world = img.affine[:3, :3] @ centre_vox + img.affine[:3, 3]
    affine = np.diag([*zooms, 1.0])
    affine[:3, 3] = centre_world - zooms * centre_vox
    nib.Nifti1Image(data, affine).to_filename(out_file)
    return out_file


def rotated_copy(t1w_file: Path, out_file: Path) -> Path:
    """A copy whose header is wrong by :data:`R_TRUE` (header world = R.T @ true world)."""
    return Path(rewrite_header(str(t1w_file), R_TRUE.T, str(out_file)))


def _check(t1w: Path, template: Path, workdir: Path, monkeypatch, **overrides):
    oc = CFG.species.orientation_check
    reg = CFG.species.normalisation.registration
    kwargs = dict(
        mode="auto", resolution_mm=oc.resolution_mm, iterations=list(oc.iterations),
        shrink_factors=list(oc.shrink_factors),
        smoothing_sigmas_vox=list(oc.smoothing_sigmas_vox), gradient_step=oc.gradient_step,
        mi_bins=reg.mi_bins, convergence_threshold=reg.convergence_threshold,
        convergence_window=reg.convergence_window, min_margin=oc.min_margin, num_threads=4,
    )  # fmt: skip
    kwargs.update(overrides)
    workdir.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(workdir)
    out, qc, warnings_json, meta = check_t1w_orientation(str(t1w), str(template), **kwargs)
    assert json.loads((workdir / "orientation_qc.json").read_text())["decision"] == qc["decision"]
    return out, qc, json.loads(Path(warnings_json).read_text()), meta


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def phantom(synthetic_bids, tmp_path_factory) -> dict[str, Path]:
    t1w = next(synthetic_bids.glob("sub-01/ses-01/anat/*_T1w.nii.gz"))
    truth = next(synthetic_bids.glob("truth/*_space-T1w_dseg.nii.gz"))
    root = tmp_path_factory.mktemp("orientation")
    asym = asymmetric_t1w(t1w, truth, root / "sub-01_ses-01_T1w.nii.gz")
    (root / "rot").mkdir()
    (root / "sym").mkdir()
    return {
        "asym": asym,
        "asym_template": axis_aligned_template(asym, root / "asym_template.nii.gz"),
        "asym_rotated": rotated_copy(asym, root / "rot" / "sub-01_ses-01_T1w.nii.gz"),
        "sym_template": axis_aligned_template(t1w, root / "sym_template.nii.gz"),
        "sym_rotated": rotated_copy(t1w, root / "sym" / "sub-01_ses-01_T1w.nii.gz"),
    }


# --------------------------------------------------------------------------------------
# Rotations and the header copy (no ANTs)
# --------------------------------------------------------------------------------------


def test_proper_axis_rotations():
    rots = proper_axis_rotations()
    assert len(rots) == 24
    assert np.array_equal(rots[0], np.eye(3))
    assert len({tuple(R.astype(int).ravel()) for R in rots}) == 24
    for R in rots:
        assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)


def test_nearest_axis_rotation_and_text():
    a = np.radians(25.0)  # a head pitch of 25 degrees on top of the header error
    pitch = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Q, residual = nearest_axis_rotation(pitch @ R_TRUE)
    assert np.array_equal(Q, R_TRUE)
    assert residual == pytest.approx(25.0, abs=1e-6)
    assert rotation_axis_text(R_TRUE) == "-90 degrees about the x (left-right) axis"
    assert describe_rotation(R_TRUE) == "header +x is right, +y is inferior, +z is anterior"
    assert rotation_axis_text(np.eye(3)) == "identity"


def test_rewrite_header_copies_the_data_bytes(tmp_path):
    raw = tmp_path / "raw_T1w.nii.gz"
    data = np.arange(4 * 5 * 6, dtype=np.int16).reshape(4, 5, 6)
    affine = np.array([[0.4, 0, 0, -10], [0, 0.4, 0, -20], [0, 0, 0.4, 5], [0, 0, 0, 1]])
    img = nib.Nifti1Image(data, affine)
    img.header.set_slope_inter(0.125, 2.0)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    img.to_filename(raw)
    before = _sha(raw)
    out = Path(rewrite_header(str(raw), R_TRUE, str(tmp_path / "out_T1w.nii.gz")))
    assert _sha(raw) == before  # the raw file is never modified
    new, old = nib.load(out), nib.load(raw)
    expected = np.eye(4)
    expected[:3, :3] = R_TRUE
    assert np.allclose(new.get_sform(), expected @ affine)
    assert np.allclose(new.get_qform(), expected @ affine, atol=1e-6)
    assert int(new.header["qform_code"]) == 1 and int(new.header["sform_code"]) == 1
    assert (new.dataobj.slope, new.dataobj.inter) == (0.125, 2.0)
    assert new.get_data_dtype() == np.int16
    assert np.array_equal(np.asanyarray(new.dataobj), np.asanyarray(old.dataobj))
    old_bytes, new_bytes = gzip.open(raw).read(), gzip.open(out).read()
    assert old_bytes[348:] == new_bytes[348:]


def test_header_mode_skips_the_check(tmp_path, monkeypatch):
    t1w = tmp_path / "raw_T1w.nii.gz"
    nib.Nifti1Image(np.ones((4, 4, 4), np.float32), np.eye(4)).to_filename(t1w)
    out, qc, warnings, meta = _check(t1w, t1w, tmp_path / "work", monkeypatch, mode="header")
    assert out == str(t1w)
    assert qc["decision"] == "not checked" and qc["applied"] is False
    assert warnings == []
    assert not (tmp_path / "work" / "orientation_starts").exists()  # nothing registered
    assert meta == {"T1wOrientation": {"Check": "header", "Decision": "not checked",
                                       "AppliedRotation": None, "Margin": None}}  # fmt: skip


def test_sidecar_meta_records_the_applied_rotation():
    qc = {"mode": "auto", "decision": "rotated", "applied": True,
          "rotation": R_TRUE.astype(int).tolist(), "margin": 0.1}  # fmt: skip
    assert sidecar_meta(qc)["T1wOrientation"]["AppliedRotation"] == R_TRUE.astype(int).tolist()
    qc.update(decision="ambiguous", applied=False)
    assert sidecar_meta(qc)["T1wOrientation"]["AppliedRotation"] is None


# --------------------------------------------------------------------------------------
# The ranking by full-domain MI (registrations and scores faked, no ANTs)
# --------------------------------------------------------------------------------------


def _start_index(path: str) -> int:
    return int(re.search(r"start(\d\d)", Path(path).name).group(1))


@pytest.fixture
def fake_starts(tmp_path, monkeypatch):
    """The check with every ANTs call faked: ``_lowres`` copies the image, each start's
    registration returns ``reg_mi[k]`` and the identity map (so start ``k``'s pose snaps
    to rotation ``k``: 24 different rotations), and the full-domain score of start ``k`` is
    ``full_mi[k]``. Returns ``run(reg_mi, full_mi, **overrides)``, the scored moving
    images collecting in ``run.scored`` (start index -> path, ``mi_bins``)."""
    from monkeybiz.transforms.convert import matrix_to_itk_affine
    from monkeybiz.workflows.anat import orientation as om

    data = np.zeros((24, 24, 24), np.float32)
    ijk = np.indices(data.shape)
    data[((ijk - 11.5) ** 2 / np.array([8.0, 10.0, 7.0])[:, None, None, None] ** 2
          ).sum(axis=0) <= 1] = 100.0  # fmt: skip
    t1w = tmp_path / "sub-01_T1w.nii.gz"
    nib.Nifti1Image(data, np.diag([2.0, 2.0, 2.0, 1.0])).to_filename(t1w)

    def lowres(in_file, out_file, mm, env):
        img = nib.load(in_file)
        nib.Nifti1Image(img.get_fdata(dtype=np.float32), img.affine).to_filename(out_file)
        return out_file

    scores: dict = {}
    scored: dict = {}

    def register(fixed, moving, prefix, env, params):
        xfm = prefix + "fake.txt"
        matrix_to_itk_affine(np.eye(4), xfm)
        return scores["reg"][_start_index(moving)], xfm

    def full_domain(fixed, moving, transforms, workdir, out_name="scored.nii.gz", *,
                    mi_bins):  # fmt: skip
        k = _start_index(moving)
        scored[k] = (moving, mi_bins)
        return scores["full"][k]

    monkeypatch.setattr(om, "_lowres", lowres)
    monkeypatch.setattr(om, "register_start", register)
    monkeypatch.setattr(om, "full_domain_similarity", full_domain)

    def run(reg_mi, full_mi, **overrides):
        scores.update(reg=reg_mi, full=full_mi)
        scored.clear()
        work = tmp_path / f"work{len(list(tmp_path.glob('work*')))}"
        return _check(t1w, t1w, work, monkeypatch, **overrides)

    run.scored = scored
    run.t1w = t1w
    return run


def test_lowest_full_domain_mi_wins(fake_starts):
    """The start with the lowest full-domain score decides, not the one with the best
    registration MI; a start without a score ranks last; the margin is the difference of
    the two best full-domain scores."""
    rotations = proper_axis_rotations()
    reg_mi = [-0.5] * 24
    reg_mi[5] = -0.9  # the best registration MI, but no full-domain score
    reg_mi[3] = -0.4
    full_mi = [-0.3] * 24
    full_mi[5] = None
    full_mi[3], full_mi[7] = -0.6, -0.55
    out, qc, warnings, meta = fake_starts(reg_mi, full_mi)
    assert qc["ranking"] == "full_domain_mi"
    assert qc["rotation"] == rotations[3].astype(int).tolist()
    assert qc["second_rotation"] == rotations[7].astype(int).tolist()
    assert qc["margin"] == pytest.approx(0.05)
    assert qc["best_mi"] == pytest.approx(-0.6) and qc["second_mi"] == pytest.approx(-0.55)
    assert qc["decision"] == "rotated" and [w["stage"] for w in warnings] == [ORIENTATION_STAGE]
    assert meta["T1wOrientation"]["Margin"] == pytest.approx(0.05)
    starts = qc["starts"]
    assert [s["mi"] for s in starts] == pytest.approx(reg_mi)  # the registration MI kept
    assert [s["full_domain_mi"] for s in starts] == full_mi
    # the full-domain score uses the registration's bin count
    assert {bins for _, bins in fake_starts.scored.values()} == {
        int(CFG.species.normalisation.registration.mi_bins)}
    # a full-domain margin below min_margin is ambiguous, whatever the registration MI
    full_mi[7] = -0.59
    _, qc, warnings, _ = fake_starts(reg_mi, full_mi)
    assert qc["decision"] == "ambiguous" and qc["margin"] == pytest.approx(0.01)
    assert "ambiguous" in warnings[0]["message"]


def test_unscored_other_rotation_is_ambiguous(fake_starts):
    """When the best start of another rotation has no full-domain score there is no
    margin evidence: ambiguous, header kept, the warning says so."""
    rotations = proper_axis_rotations()
    full_mi = [None] * 24
    full_mi[3] = -0.6  # the only scored start, a rotation other than the identity
    out, qc, warnings, meta = fake_starts([-0.5] * 24, full_mi)
    assert qc["ranking"] == "full_domain_mi"
    assert qc["rotation"] == rotations[3].astype(int).tolist()
    assert qc["second_rotation"] is not None and qc["second_mi"] is None
    assert qc["margin"] is None
    assert qc["decision"] == "ambiguous" and qc["applied"] is False
    assert out == str(fake_starts.t1w)
    assert [w["stage"] for w in warnings] == [ORIENTATION_STAGE]
    assert "could not be scored" in warnings[0]["message"]
    assert meta["T1wOrientation"]["AppliedRotation"] is None


def test_without_scores_the_registration_mi_ranks(fake_starts):
    rotations = proper_axis_rotations()
    reg_mi = [-0.5] * 24
    reg_mi[0], reg_mi[9] = -0.9, -0.7
    out, qc, warnings, _ = fake_starts(reg_mi, [None] * 24)
    assert qc["ranking"] == "registration_mi"
    assert qc["rotation"] == rotations[0].astype(int).tolist()
    assert qc["second_rotation"] == rotations[9].astype(int).tolist()
    assert qc["margin"] == pytest.approx(0.2)
    assert qc["decision"] == "header" and out == str(fake_starts.t1w) and warnings == []
    assert all(s["full_domain_mi"] is None for s in qc["starts"])


def test_full_domain_score_moves_the_uncropped_image(fake_starts):
    """With the head-cap start each start's registration moves the cropped copy, but the
    score moves the whole low-resolution T1w in that start's pose; without the crop the
    start copy itself is scored."""
    full_mi = [-0.3] * 24
    full_mi[0] = -0.6
    _, qc, _, _ = fake_starts([-0.5] * 24, full_mi, start="head_cap",
                              head_cap_depth_mm=6.0, crop_radius_mm=8.0)  # fmt: skip
    assert qc["decision"] == "header" and qc["ranking"] == "full_domain_mi"
    whole = nib.load(fake_starts.t1w).get_fdata()
    assert sorted(fake_starts.scored) == list(range(24))
    for k, (moving, _) in fake_starts.scored.items():
        posed = nib.load(moving)
        cropped = nib.load(Path(moving).parent / f"start{k:02d}.nii.gz")
        assert Path(moving).name != f"start{k:02d}.nii.gz"
        assert np.array_equal(posed.get_fdata(), whole)  # uncropped
        assert not np.array_equal(cropped.get_fdata(), whole)  # the registration's copy
        assert np.allclose(posed.affine, cropped.affine)  # the same pose
        assert np.allclose(posed.affine[:3, :3], proper_axis_rotations()[k] * 2.0)
    _, qc, _, _ = fake_starts([-0.5] * 24, full_mi)  # centre_of_mass: no crop
    assert all(Path(m).name == f"start{k:02d}.nii.gz"
               for k, (m, _) in fake_starts.scored.items())  # fmt: skip


def test_ranking_record_is_json_safe(fake_starts):
    full_mi = [-0.3 - 0.01 * k for k in range(24)]
    full_mi[23] = float("nan")  # would be the best; a non-finite score is no score
    _, qc, _, _ = fake_starts([-0.5] * 24, full_mi)
    assert qc["starts"][23]["full_domain_mi"] is None
    assert qc["rotation"] == proper_axis_rotations()[22].astype(int).tolist()
    assert qc["margin"] == pytest.approx(0.01)
    assert json.loads(json.dumps(qc, allow_nan=False)) == qc
    work = sorted(fake_starts.t1w.parent.glob("work*"))[-1]
    saved = json.loads((work / "orientation_qc.json").read_text())
    assert saved["ranking"] == "full_domain_mi"
    scores = [s["full_domain_mi"] for s in saved["starts"]]
    assert scores[:23] == pytest.approx(full_mi[:23]) and scores[23] is None
    assert {"mode", "decision", "applied", "rotation", "margin", "best_mi", "second_mi",
            "second_rotation", "pose_rotation", "starts"} <= set(saved)  # fmt: skip
    assert {"start", "mi", "full_domain_mi", "snapped", "pose_angle_deg", "residual_deg",
            "pose_rotation", "crop_centre_ras"} == set(saved["starts"][0])  # fmt: skip


def test_failed_check_has_no_ranking(fake_starts):
    _, qc, warnings, _ = fake_starts([float("nan")] * 24, [None] * 24)
    assert qc["decision"] == "failed" and qc["ranking"] is None
    assert json.loads(json.dumps(qc, allow_nan=False)) == qc
    assert [w["stage"] for w in warnings] == [ORIENTATION_STAGE]


# --------------------------------------------------------------------------------------
# The check on the synthetic head (ANTs)
# --------------------------------------------------------------------------------------


@needs_ants
def test_rotated_header_is_detected_and_corrected(phantom, tmp_path, monkeypatch):
    rotated = phantom["asym_rotated"]
    before = _sha(rotated)
    out, qc, warnings, meta = _check(rotated, phantom["asym_template"], tmp_path, monkeypatch)
    assert qc["decision"] == "rotated" and qc["applied"] is True
    assert qc["rotation"] == R_TRUE.astype(int).tolist()
    assert qc["margin"] > CFG.species.orientation_check.min_margin
    assert len(qc["starts"]) == 24
    assert _sha(rotated) == before  # the raw file is never modified
    assert Path(out).parent == tmp_path and Path(out).name == rotated.name
    # The corrected copy is the unrotated image: same data, same header orientation,
    # so the brain extraction (and its mask) sees exactly the unrotated input.
    fixed, unrotated = nib.load(out), nib.load(phantom["asym"])
    assert np.allclose(fixed.affine, unrotated.affine, atol=1e-4)
    assert np.allclose(fixed.get_qform(), unrotated.get_qform(), atol=1e-4)
    assert np.array_equal(np.asanyarray(fixed.dataobj), np.asanyarray(unrotated.dataobj))
    # one counted warning, naming the rotation
    assert [w["stage"] for w in warnings] == [ORIENTATION_STAGE]
    assert "-90 degrees about the x (left-right) axis" in warnings[0]["message"]
    assert "header +x is right, +y is inferior, +z is anterior" in warnings[0]["message"]
    assert meta["T1wOrientation"]["AppliedRotation"] == R_TRUE.astype(int).tolist()


@needs_ants
def test_correct_header_is_kept_without_warning(phantom, tmp_path, monkeypatch):
    t1w = phantom["asym"]
    out, qc, warnings, meta = _check(t1w, phantom["asym_template"], tmp_path, monkeypatch)
    assert qc["decision"] == "header" and qc["applied"] is False
    assert qc["rotation"] == np.eye(3, dtype=int).tolist()
    assert out == str(t1w)
    assert warnings == []
    assert meta["T1wOrientation"]["AppliedRotation"] is None


def _registration_mi_margin(qc: dict) -> float:
    """The margin of the ranking by the registration MI (the rule before the full-domain
    score): the best start's ``mi`` against the best start snapped to another rotation."""
    valid = [s for s in qc["starts"] if s["mi"] is not None]
    best = min(valid, key=lambda s: s["mi"])
    return min(s["mi"] for s in valid if s["snapped"] != best["snapped"]) - best["mi"]


@needs_ants
def test_symmetric_phantom_is_resolved_by_the_full_domain_score(phantom, tmp_path,
                                                                monkeypatch):  # fmt: skip
    """On the symmetric phantom the 180 degree flips about its axes reach as good a
    registration MI as the true pose on their overlap (below ``min_margin`` apart, so the
    registration MI alone would call it ambiguous), but carried into the whole template
    domain they score clearly worse: the full-domain score finds the true rotation."""
    rotated = phantom["sym_rotated"]
    out, qc, warnings, _ = _check(rotated, phantom["sym_template"], tmp_path, monkeypatch)
    min_margin = CFG.species.orientation_check.min_margin
    assert _registration_mi_margin(qc) < min_margin
    assert qc["ranking"] == "full_domain_mi"
    assert qc["decision"] == "rotated" and qc["rotation"] == R_TRUE.astype(int).tolist()
    assert qc["margin"] > min_margin


@needs_ants
def test_ambiguous_result_keeps_the_header(phantom, tmp_path, monkeypatch):
    # A clear case made ambiguous by the margin threshold: the header is kept.
    rotated = phantom["asym_rotated"]
    out, qc, warnings, _ = _check(rotated, phantom["asym_template"], tmp_path, monkeypatch,
                                  min_margin=10.0)  # fmt: skip
    assert qc["decision"] == "ambiguous" and qc["applied"] is False and out == str(rotated)
    assert qc["rotation"] == R_TRUE.astype(int).tolist()  # the best pose, not applied
    assert [w["stage"] for w in warnings] == [ORIENTATION_STAGE]
    assert "ambiguous" in warnings[0]["message"]


@needs_ants
def test_the_workflow_node_runs(phantom, tmp_path):
    """The node of the brain extraction (a nipype Function node: the function runs from
    its source, so every name it uses must be imported inside it)."""
    from monkeybiz.workflows.anat.brainmask import init_orientation_node

    auto = CFG.with_overrides(**{"settings.t1w_orientation": "auto"})  # the option
    node = init_orientation_node(auto, omp_nthreads=4)
    node.base_dir = str(tmp_path)
    node.inputs.t1w = str(phantom["asym_rotated"])
    node.inputs.template = str(phantom["asym_template"])
    result = node.run()
    assert result.outputs.qc["decision"] == "rotated"
    assert result.outputs.qc["ranking"] == "full_domain_mi"
    valid = [s for s in result.outputs.qc["starts"] if s["mi"] is not None]
    assert valid and all(np.isfinite(s["full_domain_mi"]) for s in valid)
    assert Path(result.outputs.t1w_out).parent == Path(node.output_dir())
    assert CFG.settings.t1w_orientation == "header"  # the default
    header = init_orientation_node(CFG)
    header.base_dir = str(tmp_path)
    header.inputs.t1w = str(phantom["asym_rotated"])
    assert header.run().outputs.t1w_out == str(phantom["asym_rotated"])


def test_pose_search_start(tmp_path, monkeypatch):
    """The head-pose search starts from the orientation check's best pose only when the check
    corrected the header; the composed start maps template points to the T1w
    as the pose does (rotation part), and the image is turned back by that pose."""
    from monkeybiz.transforms.convert import itk_affine_to_matrix, lps_to_ras
    from monkeybiz.workflows.anat.brainmask import pose_search_start, search_initial_transforms
    from monkeybiz.workflows.pet.ct import rotation_xyz

    monkeypatch.chdir(tmp_path)
    data = np.zeros((20, 20, 20), np.float32)
    data[5:15, 6:14, 7:13] = 1
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    nib.Nifti1Image(data, affine).to_filename(tmp_path / "lowres.nii.gz")
    pose = rotation_xyz([20, 0, 0]) @ R_TRUE.T  # template -> raw header world
    qc = {"decision": "rotated", "rotation": R_TRUE.astype(int).tolist(),
          "pose_rotation": pose.tolist()}  # fmt: skip
    moved, xfms, start = pose_search_start(str(tmp_path / "lowres.nii.gz"), qc)
    assert start["start"] == "orientation check pose"
    assert start["rotation_deg"] == pytest.approx(20.0)
    # the posed copy's world is the template orientation; the file maps it back
    back = lps_to_ras(itk_affine_to_matrix(xfms[0]))
    assert np.allclose(back[:3, :3], R_TRUE @ pose)
    assert np.allclose(nib.load(moved).affine[:3, :3], (R_TRUE @ pose).T @ affine[:3, :3])
    assert search_initial_transforms(xfms, "search.mat") == [xfms[0], "search.mat"]
    moved, xfms, start = pose_search_start(str(tmp_path / "lowres.nii.gz"),
                                           {**qc, "decision": "header"})  # fmt: skip
    assert moved == str(tmp_path / "lowres.nii.gz") and xfms == []
    assert start["start"] == "centre of mass"
    assert start["reason"] == "orientation check header: header kept, pose not used"
    from monkeybiz.workflows.anat.brainmask import orientation_check_ran

    assert orientation_check_ran(start)  # the check ran, so the failure hint stays
    for decision in ("ambiguous", "failed", "not checked"):
        moved, xfms, start = pose_search_start(str(tmp_path / "lowres.nii.gz"),
                                               {**qc, "decision": decision})  # fmt: skip
        assert moved == str(tmp_path / "lowres.nii.gz") and xfms == []
        assert start["start"] == "centre of mass"
    assert search_initial_transforms([], "search.mat") == ["search.mat"]


def test_pose_file_resamples_the_t1w_onto_the_posed_copy(tmp_path, monkeypatch):
    """End to end through ANTs: the pose file, as the quick registration composes it
    (:func:`search_initial_transforms` without the search result), carries the T1w onto
    the posed copy's grid, so that a point of the posed copy samples the same anatomy in
    the T1w (a 20 degree pose on a smooth asymmetric image)."""
    from nipype.interfaces import ants
    from scipy import ndimage

    from monkeybiz.workflows.anat.brainmask import pose_search_start, search_initial_transforms
    from monkeybiz.workflows.pet.ct import rotation_xyz

    monkeypatch.chdir(tmp_path)
    data = np.zeros((32, 32, 32), np.float32)
    data[8:24, 10:22, 9:20] = 100.0  # a box
    data[18:23, 20:27, 15:24] = 250.0  # a bright knob off the axes: asymmetric
    data = ndimage.gaussian_filter(data, 1.5)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-31.0, -29.0, -33.0]
    original = tmp_path / "lowres.nii.gz"
    nib.Nifti1Image(data, affine).to_filename(original)
    qc = {"decision": "rotated", "rotation": np.eye(3).astype(int).tolist(),
          "pose_rotation": rotation_xyz([20, 0, 0]).tolist()}  # fmt: skip
    posed, xfms, start = pose_search_start(str(original), qc)
    assert start["rotation_deg"] == pytest.approx(20.0)
    transforms = search_initial_transforms(xfms, "identity")[:-1]  # the pose file only
    assert transforms == xfms and len(xfms) == 1
    out = ants.ApplyTransforms(dimension=3, input_image=str(original),
                               reference_image=posed, transforms=transforms,
                               interpolation="Linear", output_image="resampled.nii.gz",
                               num_threads=1).run(cwd=str(tmp_path))  # fmt: skip
    resampled = nib.load(out.outputs.output_image).get_fdata()
    target = nib.load(posed).get_fdata()
    r = np.corrcoef(resampled.ravel(), target.ravel())[0, 1]
    print(f"correlation of the resampled T1w with the posed copy: {r:.4f}")
    assert r > 0.99
