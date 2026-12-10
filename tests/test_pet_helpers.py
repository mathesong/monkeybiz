"""Fast tests of the PET-side helpers (no workflow execution, no external tools)."""

import json

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from monkeybiz.utils.metadata import (
    check_pet_sidecar,
    frame_times,
    units_scale,
    units_scale_to_kbq_ml,
)
from monkeybiz.workflows.pet.confounds import finalise_confounds
from monkeybiz.workflows.pet.petref import (
    extract_reference,
    resolve_petref_strategy,
    window_frames,
)

SIDECAR = {
    "Units": "kBq/mL",
    "FrameTimesStart": [0, 10, 30],
    "FrameDuration": [10, 20, 60],
    "ImageDecayCorrected": True,
    "ImageDecayCorrectionTime": 0,
}


def test_units_scale():
    assert units_scale_to_kbq_ml("Bq/mL") == 0.001
    assert units_scale_to_kbq_ml("kBq/mL") == 1.0
    with pytest.raises(ValueError, match="MBq/L"):
        units_scale_to_kbq_ml("MBq/L")
    assert units_scale("Bq/mL", "kBq/mL") == 0.001  # the bundled layers' target
    assert units_scale("kBq/mL", "kBq/mL") == 1.0
    assert units_scale("Bq/mL", "Bq/mL") == 1.0
    assert units_scale("kBq/mL", "Bq/mL") == 1000.0
    with pytest.raises(ValueError, match="MBq/L"):
        units_scale("Bq/mL", "MBq/L")


def test_frame_times(tmp_path):
    starts, durs, ends = frame_times(SIDECAR)
    assert starts.tolist() == [0, 10, 30]
    assert durs.tolist() == [10, 20, 60]
    assert ends.tolist() == [10, 30, 90]
    path = tmp_path / "pet.json"
    path.write_text(json.dumps(SIDECAR))
    assert frame_times(path)[2].tolist() == [10, 30, 90]
    with pytest.raises(ValueError, match="FrameDuration"):
        frame_times({"FrameTimesStart": [0]})
    with pytest.raises(ValueError, match="3 entries but FrameDuration has 2"):
        frame_times({"FrameTimesStart": [0, 1, 2], "FrameDuration": [1, 1]})
    with pytest.raises(ValueError, match="positive"):
        frame_times({"FrameTimesStart": [0, 1], "FrameDuration": [1, 0]})


def test_check_pet_sidecar(tmp_path):
    pet = tmp_path / "pet.nii.gz"
    nib.Nifti1Image(np.zeros((2, 2, 2, 3), "float32"), np.eye(4)).to_filename(pet)
    assert check_pet_sidecar(SIDECAR, pet) == []

    nib.Nifti1Image(np.zeros((2, 2, 2, 4), "float32"), np.eye(4)).to_filename(pet)
    assert any("4 frames but the sidecar times 3" in w for w in check_pet_sidecar(SIDECAR, pet))

    bad = {**SIDECAR, "Units": "MBq/L", "ImageDecayCorrected": False}
    del bad["FrameDuration"]
    warnings = check_pet_sidecar(bad)
    assert "PET sidecar lacks FrameDuration" in warnings
    assert any("not decay corrected" in w for w in warnings)
    assert any("'MBq/L' not supported" in w for w in warnings)

    no_time = {k: v for k, v in SIDECAR.items() if k != "ImageDecayCorrectionTime"}
    assert any("ImageDecayCorrectionTime" in w for w in check_pet_sidecar(no_time))


@pytest.mark.parametrize(
    ("requested", "hmc", "n", "used", "warns"),
    [
        ("auto", True, 12, "template", False),
        ("auto", False, 12, "twa", False),
        ("template", True, 12, "template", False),
        ("template", False, 12, "twa", True),
        ("sum", False, 12, "sum", False),
        ("first5min", True, 12, "first5min", False),
        ("twa-window", False, 12, "twa-window", False),
        ("twa-window", True, 12, "twa-window", False),
        ("twa", True, 1, "twa", False),
    ],
)
def test_resolve_petref_strategy(requested, hmc, n, used, warns):
    got, reason, warning = resolve_petref_strategy(requested, hmc, n)
    assert got == used
    assert (warning is not None) == warns
    assert (reason is None) == (requested == used and n > 1)


def test_resolve_petref_strategy_rejects_unknown():
    with pytest.raises(ValueError, match="median"):
        resolve_petref_strategy("median", True, 12)


# A real macaque schedule's first ten frames: 2x30 s, 5x60 s, 3x180 s.
EX_STARTS = [0, 30, 60, 120, 180, 240, 300, 360, 540, 720]
EX_DURATIONS = [30, 30, 60, 60, 60, 60, 60, 180, 180, 180]


def test_window_frames():
    meta = {"FrameTimesStart": EX_STARTS, "FrameDuration": EX_DURATIONS, "InjectionStart": 0}
    assert window_frames(meta, [0, 5]) == ([0, 1, 2, 3, 4, 5], 0.0, [])
    # Midpoints 15, 45, 90, 150, 210, 270, 330, 450, 630, 810 s after the injection.
    assert window_frames(meta, [2, 8])[0] == [3, 4, 5, 6, 7]
    # Injection 60 s after TimeZero: the window moves with it.
    assert window_frames({**meta, "InjectionStart": 60}, [0, 5])[0] == [2, 3, 4, 5, 6]
    frames, _, notes = window_frames(meta, [20, 30])
    assert frames == [0] and "using the first frame" in notes[0]
    no_injection = {k: v for k, v in meta.items() if k != "InjectionStart"}
    frames, injection, notes = window_frames(no_injection, [0, 5])
    assert frames == [0, 1, 2, 3, 4, 5] and injection == 0.0
    assert "lacks InjectionStart" in notes[0]


def test_twa_window_reference_is_the_duration_weighted_mean(tmp_path, monkeypatch):
    """twa-window on a synthetic 4D: known frame values and durations, known mean."""
    rng = np.random.default_rng(0)
    values = rng.uniform(1, 100, size=len(EX_STARTS)).astype("float32")
    data = np.broadcast_to(values, (3, 4, 5, len(values))).copy()
    data[1, 2, 3] *= 2.0
    pet = tmp_path / "sub-01_pet.nii.gz"
    nib.Nifti1Image(data, np.diag([1.2, 1.2, 1.2, 1])).to_filename(pet)
    meta = {"FrameTimesStart": EX_STARTS, "FrameDuration": EX_DURATIONS, "InjectionStart": 0}
    monkeypatch.chdir(tmp_path)

    frames = window_frames(meta, [0, 5])[0]
    out = extract_reference(str(pet), "twa-window", EX_STARTS, EX_DURATIONS, frames)
    img = nib.load(out)
    assert img.shape == (3, 4, 5) and img.get_data_dtype() == np.float32
    np.testing.assert_allclose(img.affine, np.diag([1.2, 1.2, 1.2, 1]))
    w = np.array(EX_DURATIONS[:6], dtype=float)
    expected = float((values[:6] * w).sum() / w.sum())
    got = np.asanyarray(img.dataobj)
    np.testing.assert_allclose(got[0, 0, 0], expected, rtol=1e-6)
    np.testing.assert_allclose(got[1, 2, 3], 2 * expected, rtol=1e-6)

    # With frame edges on the window edges, [0, 5] equals PETPrep's first5min.
    first5 = extract_reference(str(pet), "first5min", EX_STARTS, EX_DURATIONS)
    np.testing.assert_allclose(got, np.asanyarray(nib.load(first5).dataobj), rtol=1e-6)

    # A window of later frames (not starting at frame 0).
    out = extract_reference(str(pet), "twa-window", EX_STARTS, EX_DURATIONS, [3, 4, 5, 6, 7])
    w = np.array(EX_DURATIONS[3:8], dtype=float)
    np.testing.assert_allclose(
        np.asanyarray(nib.load(out).dataobj)[0, 0, 0],
        float((values[3:8] * w).sum() / w.sum()),
        rtol=1e-6,
    )


def test_petref_plan_and_sidecar():
    from monkeybiz.conf import load_config
    from monkeybiz.workflows.pet.petref import petref_metadata, petref_plan

    default = load_config("cynomolgus")
    assert default.settings.petref.strategy == "twa"
    meta = {"FrameTimesStart": EX_STARTS, "FrameDuration": EX_DURATIONS, "InjectionStart": 0}
    assert petref_metadata(default, False, meta) == {"PetrefStrategy": "twa"}
    cfg = default.with_overrides(**{"settings.petref.strategy": "twa-window"})
    plan = petref_plan(cfg, False, meta)
    assert plan["strategy_used"] == "twa-window" and plan["window_min"] == [0.0, 5.0]
    assert plan["frames_used"] == [0, 1, 2, 3, 4, 5] and plan["warnings"] == []
    assert petref_metadata(cfg, False, meta) == {
        "PetrefStrategy": "twa-window",
        "PetrefWindowMin": [0.0, 5.0],
    }
    twa = cfg.with_overrides(**{"settings.petref.strategy": "twa"})
    assert petref_metadata(twa, False, meta) == {"PetrefStrategy": "twa"}
    assert petref_plan(twa, False, meta)["frames_used"] is None


def test_petprep_private_helpers_exist():
    """monkeybiz calls these private PETPrep 0.0.10 functions; fail loudly if they move."""
    from petprep.workflows.pet.fit import (
        _extract_first5min_image,
        _extract_sum_image,
        _extract_twa_image,
        _identity_xforms_path,
        _write_identity_xforms,
    )

    for fn in (
        _extract_first5min_image,
        _extract_sum_image,
        _extract_twa_image,
        _identity_xforms_path,
        _write_identity_xforms,
    ):
        assert callable(fn)


def test_identity_xforms_format(tmp_path, monkeypatch):
    """The HMC-off file is PETPrep's multi-block ITK text, one identity per frame."""
    from monkeybiz.transforms.convert import itk_affines_to_matrices
    from monkeybiz.workflows.pet.hmc import write_identity_xforms

    pet = tmp_path / "sub-01_pet.nii.gz"
    nib.Nifti1Image(np.zeros((2, 2, 2, 5), "float32"), np.eye(4)).to_filename(pet)
    monkeypatch.chdir(tmp_path)
    out = write_identity_xforms(str(pet))
    text = open(out).read()
    assert text.startswith("#Insight Transform File V1.0\n#Transform 0\n")
    assert text.count("Transform: AffineTransform_float_3_3") == 5
    assert text.count("Parameters: 1 0 0 0 1 0 0 0 1 0 0 0") == 5
    for M in itk_affines_to_matrices(out):
        assert np.array_equal(M, np.eye(4))


def test_finalise_confounds(tmp_path, monkeypatch):
    tsv = tmp_path / "in.tsv"
    df = pd.DataFrame(
        {
            "global_signal": [1.0, 2.0, 3.0],
            "framewise_displacement": [np.nan, 0.2, 0.9],
            "rmsd": [np.nan, 0.1, 0.4],
            "trans_x": [0.0, 0.1, 0.5],
            "trans_x_derivative1": [np.nan, 0.1, 0.4],
            "trans_x_power2": [0.0, 0.01, 0.25],
            "trans_x_derivative1_power2": [np.nan, 0.01, 0.16],
            "motion_outlier00": [0, 0, 1],
        }
    )
    df.to_csv(tsv, sep="\t", index=False, na_rep="n/a")
    petprep_meta = {
        "trans_x": {"Description": "Translation along left-right axis.", "Units": "mm"}
    }

    (tmp_path / "node").mkdir()
    monkeypatch.chdir(tmp_path / "node")
    out_tsv, out_json, meta, warnings_json = finalise_confounds(
        str(tsv), petprep_meta, 0.5, 1.5, 30.0
    )

    out = pd.read_csv(out_tsv, sep="\t", na_values="n/a")
    cols = list(out.columns)
    assert cols[cols.index("framewise_displacement") + 1] == "fd_above_threshold"
    assert out["fd_above_threshold"].tolist() == [0, 0, 1]
    assert open(out_tsv).read().splitlines()[1].split("\t")[1] == "n/a"
    assert json.loads(open(out_json).read()) == meta
    assert set(meta) == set(cols)
    assert all(meta[c].get("Description") for c in cols)
    assert meta["trans_x"] == petprep_meta["trans_x"]
    assert "30 mm" in meta["framewise_displacement"]["Description"]
    assert meta["trans_x_derivative1_power2"]["Description"].startswith("Square of the temporal")
    assert "0.5 mm or std_dvars > 1.5" in meta["motion_outlier00"]["Description"]
    assert json.loads(open(warnings_json).read()) == []  # no all-n/a signal column


def test_finalise_confounds_warns_on_all_na_signal_columns(tmp_path, monkeypatch):
    """white_matter can be n/a in every frame (when the
    aCompCor WM mask erodes to nothing); csf survived."""
    nan = np.nan
    df = pd.DataFrame(
        {
            "global_signal": [1.0, 2.0, 3.0],
            "csf": [0.5, 0.6, 0.7],
            "white_matter": [nan, nan, nan],
            "white_matter_derivative1": [nan, nan, nan],
            "csf_wm": [nan, nan, nan],
            "framewise_displacement": [nan, 0.0, 0.0],
        }
    )
    df.to_csv(tmp_path / "in.tsv", sep="\t", index=False, na_rep="n/a")
    petprep_meta = {"global_signal": {"Description": "union of the PET and T1w masks"}}
    monkeypatch.chdir(tmp_path)
    _, out_json, meta, warnings_json = finalise_confounds("in.tsv", petprep_meta, 0.5, 1.5, 30)
    warnings = json.loads(open(warnings_json).read())
    assert [w["stage"] for w in warnings] == ["confounds", "confounds"]
    assert "white_matter" in warnings[0]["message"] and "semiovale" in warnings[0]["message"]
    assert "csf_wm" in warnings[1]["message"]
    # Log-only notes (warnings.json and Diagnostics, not the Summary)
    from monkeybiz.reports.core import is_log_only, warning_tier

    assert all(warning_tier(w["stage"], w["message"]) == "note" for w in warnings)
    assert all(is_log_only(w["stage"], w["message"]) for w in warnings)
    assert meta["Warnings"] == [w["message"] for w in warnings]
    assert json.loads(open(out_json).read())["Warnings"] == meta["Warnings"]
    assert "union" not in meta["global_signal"]["Description"]  # PETPrep's text replaced
    assert "T1w brain mask" in meta["global_signal"]["Description"]


def test_confounds_columns_have_a_fixed_order(tmp_path, monkeypatch):
    """PETPrep's expansion order varies between runs (two real sessions
    differed); the written order does not."""
    from monkeybiz.workflows.pet.confounds import confounds_column_order

    rng = np.random.default_rng(0)
    base = ["global_signal", "csf", "framewise_displacement", "rmsd", "trans_x", "rot_z"]
    cols = [b + e for b in base for e in ("", "_derivative1", "_power2", "_derivative1_power2")
            if not (b in ("framewise_displacement", "rmsd") and e)]  # fmt: skip
    cols += ["motion_outlier01", "motion_outlier00", "zzz_extra", "aaa_extra"]
    expected = [
        "global_signal", "global_signal_derivative1", "global_signal_power2",
        "global_signal_derivative1_power2", "csf", "csf_derivative1", "csf_power2",
        "csf_derivative1_power2", "framewise_displacement", "fd_above_threshold", "rmsd",
        "trans_x", "trans_x_derivative1", "trans_x_power2", "trans_x_derivative1_power2",
        "rot_z", "rot_z_derivative1", "rot_z_power2", "rot_z_derivative1_power2",
        "aaa_extra", "motion_outlier00", "motion_outlier01", "zzz_extra",
    ]  # fmt: skip
    orders = set()
    for i in range(3):
        shuffled = list(rng.permutation(cols))
        df = pd.DataFrame({c: [0.0, 0.5, 1.0] for c in shuffled})
        (tmp_path / f"n{i}").mkdir()
        monkeypatch.chdir(tmp_path / f"n{i}")
        df.to_csv("in.tsv", sep="\t", index=False)
        out_tsv, _, _, _ = finalise_confounds("in.tsv", {}, 0.5, 1.5, 30.0)
        orders.add(tuple(pd.read_csv(out_tsv, sep="\t", nrows=0).columns))
    assert orders == {tuple(expected)}
    assert confounds_column_order(["b", "a", "trans_x"]) == ["trans_x", "a", "b"]


# ---- ANTs HMC helpers --------------------------------------------------------


def test_ants_hmc_initial_frame_and_scaling(tmp_path, monkeypatch):
    """PETPrep's highest-uptake rule on the unscaled frames; scaled frames share a total."""
    from monkeybiz.workflows.pet.hmc_ants import initial_template, scale_frames

    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    files = []
    for i, level in enumerate([1.0, 3.0, 2.0]):
        path = tmp_path / f"frame{i}.nii.gz"
        nib.Nifti1Image((level * rng.random((6, 6, 6))).astype("float32"), np.eye(4)).to_filename(
            path
        )
        files.append(str(path))
    scaled = scale_frames(files)
    totals = [nib.load(f).get_fdata().sum() for f in scaled]
    np.testing.assert_allclose(totals, totals[0], rtol=1e-5)
    template, index, uptake = initial_template(files, "auto", "frame", True, scaled)
    assert index == 1 and np.argmax(uptake) == 1  # from the unscaled frames
    np.testing.assert_array_equal(nib.load(template).get_fdata(), nib.load(scaled[1]).get_fdata())
    assert initial_template(files, 2, "frame", True, None)[1] == 2


def test_ants_hmc_smooth_threshold():
    """fslmaths -fmean edge handling (a constant stays constant) and -thrp semantics."""
    from monkeybiz.workflows.pet.hmc_ants import smooth_threshold

    # A constant stays constant up to round-off (which the threshold of a flat image,
    # its robust range being about zero wide, may zero).
    flat = smooth_threshold(np.full((10, 10, 10), 5.0), (1.2, 1.2, 1.2), 3.5, 0.0)
    assert (flat > 0).mean() > 0.5
    np.testing.assert_allclose(flat[flat > 0], 5.0, rtol=1e-6)
    ramp = np.broadcast_to(np.arange(100.0), (4, 4, 100)).copy()
    out = smooth_threshold(ramp, (1.0, 1.0, 1.0), 1e-3, 0.5)  # no smoothing to speak of
    lo, hi = np.percentile(ramp, [2, 98])
    assert (out[ramp < lo + 0.5 * (hi - lo) - 1] == 0).all()
    assert (out[ramp > lo + 0.5 * (hi - lo) + 1] > 0).all()


@pytest.mark.parametrize("frames", [None, []])
def test_extract_reference_twa_window_needs_frames(tmp_path, monkeypatch, frames):
    """An explicit error, not a numpy one, when no frame index is given."""
    monkeypatch.chdir(tmp_path)
    pet = tmp_path / "pet.nii.gz"
    nib.Nifti1Image(np.ones((2, 2, 2, 3), np.float32), np.eye(4)).to_filename(pet)
    with pytest.raises(ValueError, match="needs at least one frame index"):
        extract_reference(str(pet), "twa-window", [0, 60, 120], [60, 60, 60], frames)


def test_motion_check_qc_measures_the_brain_displacement(tmp_path, monkeypatch):
    """The largest displacement of any brain-mask voxel (translation and
    rotation combined) against settings.motion_check.max_displacement_mm, the rotation
    against max_rotation_deg; the warning names only the exceeded quantity."""
    from monkeybiz.transforms.convert import matrix_to_itk_affine, ras_to_lps
    from monkeybiz.workflows.pet.motion_check import drift_pattern, motion_check_qc

    monkeypatch.chdir(tmp_path)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    petref = tmp_path / "petref.nii.gz"
    nib.Nifti1Image(np.ones((10, 10, 10), np.float32), affine).to_filename(petref)
    brain = tmp_path / "brain.nii.gz"  # the whole grid: centroid (9, 9, 9), corners 9 mm off
    nib.Nifti1Image(np.ones((10, 10, 10), np.uint8), affine).to_filename(brain)
    centre = np.array([9.0, 9.0, 9.0])

    def about_centre(deg: float, shift_y: float = 0.0) -> np.ndarray:
        a = np.radians(deg)
        rot = np.eye(4)
        rot[1:3, 1:3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]  # about x
        rot[:3, 3] = centre - rot[:3, :3] @ centre
        rot[1, 3] += shift_y
        return rot

    def write(maps):
        out = []
        for i, M in enumerate(maps):
            path = tmp_path / f"frame{len(maps)}_{i}.txt"
            matrix_to_itk_affine(ras_to_lps(M), path)  # reference world -> frame world
            out.append([str(path)])
        return out

    kw = {"frames": [6, 8, 11], "mid_times_s": [150.0, 300.0, 930.0], "petref": str(petref),
          "brain_mask": str(brain), "displacement_threshold_mm": 1.2,
          "rotation_threshold_deg": 2.0, "settings": {"metric": "MI"},
          "reference_label": "0 to 5 min"}  # fmt: skip
    drift = about_centre(1.9, -1.0)  # 1 mm at the centroid, 1.9 degrees about it
    corners = np.array([[x, y, z] for x in (0, 18) for y in (0, 18) for z in (0, 18)], float)
    expected = max(np.linalg.norm(drift[:3, :3] @ c + drift[:3, 3] - c) for c in corners)
    qc_json, warnings_json = motion_check_qc(
        write([np.eye(4), about_centre(0.0, -0.3), drift]), **kw)  # fmt: skip
    qc = json.loads(open(qc_json).read())
    assert qc["centre_source"] == "brain mask" and qc["centre_ras"] == pytest.approx(centre)
    assert [f["index"] for f in qc["frames"]] == [6, 8, 11]
    assert qc["frames"][2]["translation_mm"] == pytest.approx(1.0, abs=1e-4)  # centroid
    assert qc["max_displacement_mm"] == pytest.approx(expected, abs=1e-4)
    assert qc["max_displacement_mm"] > 1.2 > qc["max_translation_mm"]  # rotation counts
    assert qc["max_rotation_deg"] == pytest.approx(1.9, abs=1e-3)
    assert qc["displacement_threshold_mm"] == 1.2 and qc["pattern"] == "step"
    (warning,) = json.loads(open(warnings_json).read())
    msg = warning["message"]
    assert warning["stage"] == "motion_check"
    assert msg.startswith("Head drift measured with HMC off: the brain is displaced up to "
                          f"{expected:.1f} mm (frame 12, 16 min) from the PET reference "
                          "(0 to 5 min), a step between frames 9 and 12")  # fmt: skip
    assert "rotated" not in msg and "The outputs are written as usual; consider --hmc" in msg

    # rotation alone above its limit: only the rotation is named, "2 degrees"
    qc_json, warnings_json = motion_check_qc(
        write([about_centre(1.5), about_centre(2.2), about_centre(3.0)]), **kw)  # fmt: skip
    qc = json.loads(open(qc_json).read())
    assert qc["max_displacement_mm"] < 1.2 and qc["pattern"] == "rising"
    (warning,) = json.loads(open(warnings_json).read())
    assert "the head is rotated up to 3.0 degrees (frame 12, 16 min)" in warning["message"]
    assert "displaced" not in warning["message"] and "limit 2 degrees," in warning["message"]
    # within both limits: no warning
    _, warnings_json = motion_check_qc(write([np.eye(4), about_centre(0.5, -0.2)]),
                                       **{**kw, "frames": [6, 8],
                                          "mid_times_s": [150.0, 300.0]})  # fmt: skip
    assert json.loads(open(warnings_json).read()) == []
    assert drift_pattern([0.2, 0.5, 0.9, 1.1]) == ("rising", None)
    assert drift_pattern([0.2, 0.3, 1.5, 1.6]) == ("step", 1)
    assert drift_pattern([1.0, 0.4, 0.5]) == ("varying", None)


def test_motion_check_drift_above_warn_displacement_is_a_counted_warning(tmp_path, monkeypatch):
    """Up to settings.motion_check.warn_displacement_mm (2.0 mm) the drift is
    an advisory (1.9 mm); above it (2.3 mm, an advisory under the old factor 2 x
    1.2 mm) the same stage writes a counted warning, and the QC records the threshold."""
    from monkeybiz.reports.core import warning_tier
    from monkeybiz.transforms.convert import matrix_to_itk_affine, ras_to_lps
    from monkeybiz.workflows.pet.motion_check import (
        DRIFT_ADVISORY,
        DRIFT_WARNING,
        motion_check_qc,
    )

    monkeypatch.chdir(tmp_path)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    petref = tmp_path / "petref.nii.gz"
    nib.Nifti1Image(np.ones((10, 10, 10), np.float32), affine).to_filename(petref)

    def shifted(mm: float) -> list:
        out = []
        for i, dx in enumerate([0.0, mm / 2, mm]):
            M = np.eye(4)
            M[0, 3] = dx  # a pure translation: every voxel moves by dx
            path = tmp_path / f"shift{mm}_{i}.txt"
            matrix_to_itk_affine(ras_to_lps(M), path)
            out.append([str(path)])
        return out

    kw = {"frames": [6, 8, 11], "mid_times_s": [150.0, 300.0, 930.0], "petref": str(petref),
          "brain_mask": None, "displacement_threshold_mm": 1.2,
          "rotation_threshold_deg": 2.0, "settings": {"metric": "MI"},
          "reference_label": "0 to 5 min", "warn_displacement_mm": 2.0}  # fmt: skip
    for mm, prefix, tier in [(1.9, DRIFT_ADVISORY, "advisory"), (2.3, DRIFT_WARNING, "warning")]:
        qc_json, warnings_json = motion_check_qc(shifted(mm), **kw)
        qc = json.loads(open(qc_json).read())
        assert qc["max_displacement_mm"] == pytest.approx(mm, abs=1e-4)
        assert "warn_factor" not in qc and qc["warn_threshold_mm"] == 2.0
        (warning,) = json.loads(open(warnings_json).read())
        assert warning["stage"] == "motion_check"
        assert warning["message"].startswith(f"{prefix}: the brain is displaced up to {mm}")
        assert warning_tier(warning["stage"], warning["message"]) == tier
    assert "more than 2 mm (settings.motion_check.warn_displacement_mm)" in warning["message"]
    assert "rerun with --hmc before modelling small regions" in warning["message"]
    # a threshold of 2.5 mm keeps the same 2.3 mm an advisory
    _, warnings_json = motion_check_qc(shifted(2.3), **{**kw, "warn_displacement_mm": 2.5})
    (warning,) = json.loads(open(warnings_json).read())
    assert warning_tier(warning["stage"], warning["message"]) == "advisory"


def _wholebrain_table(tmp_path, starts, durations, means):
    """The whole-brain TAC as PETPrep's reference-TAC workflow writes it (PET units)."""
    table = tmp_path / "wholebrain_tacs.tsv"
    pd.DataFrame({"frame_start": starts, "frame_end": np.add(starts, durations),
                  "wholebrain": means}).to_csv(table, sep="\t", index=False, na_rep="n/a")
    return str(table)


def test_frame_anomaly_flags_a_truncated_late_frame(tmp_path, monkeypatch):
    """A late frame off the value the two previous late frames predict
    (log-linear over the time gap) by more than settings.late_frames.max_step_frac is
    flagged, in one warning; every frame is recorded."""
    from monkeybiz.workflows.pet.frame_anomaly import frame_anomaly_check

    monkeypatch.chdir(tmp_path)
    starts = [0, 60, 600, 1200, 1800, 2400, 3000, 3600]
    durations = [60, 540, 600, 600, 600, 600, 600, 600]
    mids = np.array(starts) + np.array(durations) / 2
    means = list(50 * np.exp(-mids / 3000))  # a smooth washout
    means[-1] *= 0.6  # the last frame truncated
    table = _wholebrain_table(tmp_path, starts, durations, means)
    qc_json, warnings_json = frame_anomaly_check(table, 1800.0, 0.25, scale=0.001,
                                                 units="kBq/mL")  # fmt: skip
    qc = json.loads(open(qc_json).read())
    assert qc["units"] == "kBq/mL"
    np.testing.assert_allclose([f["brain_mean"] for f in qc["frames"]], np.multiply(means, 0.001))
    assert [f["frame"] for f in qc["frames"]] == list(range(1, 9))
    assert [f["late"] for f in qc["frames"]] == [False] * 4 + [True] * 4
    assert qc["frames"][0]["step_frac"] is None
    # every late frame is checked (leave-one-out); the early ones are not
    assert [f["residual_frac"] is None for f in qc["frames"]] == [True] * 4 + [False] * 4
    assert qc["frames"][4]["residual_frac"] == pytest.approx(0, abs=1e-5)  # backwards
    assert qc["frames"][7]["residual_frac"] == pytest.approx(-0.4, abs=1e-5)
    assert qc["flagged_frames"] == [8]
    assert not any(k.startswith(("late_rise", "last_first", "log_slope")) for k in qc)
    (warning,) = json.loads(open(warnings_json).read())
    assert warning["stage"] == "frame_anomaly"
    assert warning["message"].startswith("possible truncated or corrupt frame(s) 8 (-40 percent)")
    assert "its neighbouring late frames predict" in warning["message"]
    assert "check FrameDuration and the reconstruction" in warning["message"]
    _, warnings_json = frame_anomaly_check(table, 1800.0, 0.5)
    assert json.loads(open(warnings_json).read()) == []


def test_late_window_is_measured_from_injection_start(tmp_path, monkeypatch):
    """``settings.late_frames.after_s`` counts from InjectionStart, as
    petref.window_min does, through one helper; a pre-injection baseline moves the late
    window, and without InjectionStart it falls back to TimeZero with a warning."""
    from monkeybiz.utils.metadata import NO_INJECTION_START, injection_start_s
    from monkeybiz.workflows.pet.frame_anomaly import (
        analyse_late_frames,
        frame_anomaly_check,
        frame_anomaly_node,
    )
    from monkeybiz.workflows.pet.petref import window_frames

    assert injection_start_s({"InjectionStart": 600}, "x") == (600.0, None)
    assert injection_start_s({}, "the window") == (
        0.0, f"{NO_INJECTION_START}; the window is measured from TimeZero")  # fmt: skip
    # petref keeps its own wording through the helper
    meta = {"FrameTimesStart": [0, 600, 1200], "FrameDuration": [600, 600, 600]}
    assert window_frames(meta, [0, 5])[2][0] == (
        f"{NO_INJECTION_START}; the twa-window reference window is measured from TimeZero")

    mids = [600 * k + 300 for k in range(10)]  # 10 frames of 600 s
    means = [50.0] * 10
    assert sum(f["late"] for f in analyse_late_frames(mids, means, 1800, 0.25)["frames"]) == 7
    # 20 min of baseline: late from 1200 + 1800 = 3000 s, as the petref window shifts
    late = [f["late"] for f in analyse_late_frames(mids, means, 1800, 0.25, 1200)["frames"]]
    assert late == [False] * 5 + [True] * 5

    starts = [600 * k for k in range(10)]
    baseline = {"FrameTimesStart": starts, "FrameDuration": [600] * 10, "InjectionStart": 1200}
    from monkeybiz.conf import load_config

    cfg = load_config("cynomolgus")
    node = frame_anomaly_node(cfg, baseline)
    assert node.inputs.injection_start_s == 1200.0 and node.inputs.notes == []
    bare = frame_anomaly_node(cfg, {k: v for k, v in baseline.items() if k != "InjectionStart"})
    assert bare.inputs.injection_start_s == 0.0
    (note,) = bare.inputs.notes
    assert note.startswith(NO_INJECTION_START) and "settings.late_frames.after_s" in note

    monkeypatch.chdir(tmp_path)
    table = _wholebrain_table(tmp_path, starts, [600] * 10, means)
    qc_json, warnings_json = frame_anomaly_check(table, 1800.0, 0.25, 1200.0, [note])
    qc = json.loads(open(qc_json).read())
    assert qc["injection_start_s"] == 1200.0 and qc["after_s"] == 1800.0
    assert [f["late"] for f in qc["frames"]] == [False] * 5 + [True] * 5
    assert json.loads(open(warnings_json).read()) == [{"stage": "frame_anomaly",
                                                        "message": note}]  # fmt: skip


def test_frame_anomaly_is_schedule_aware():
    """A fast washout on long late frames and a first late
    frame after a gap are not anomalies; a 36 percent late rise is not one either (the
    late-rise check was removed, a bolus infusion rises late)."""
    from monkeybiz.workflows.pet.frame_anomaly import analyse_late_frames

    # 15-minute late frames of a washout that falls 30 percent per frame: every
    # consecutive step is beyond 0.25, the log-linear prediction is exact
    mids = [150, 450, 900, 2250, 3150, 4050, 4950, 5850]
    means = [40.0, 60.0, 50.0] + [30.0 * 0.7**k for k in range(5)]
    r = analyse_late_frames(mids, means, 1800, 0.25)
    assert all(abs(f["step_frac"]) > 0.25 for f in r["frames"][4:])
    assert r["flagged_frames"] == []
    # short early frames, then a break and the first late frame long after: the boundary
    # step (-80 percent) is recorded, never thresholded
    mids = [15, 45, 90, 150, 240, 3600, 4200, 4800, 5400]
    means = [5.0, 80.0, 100.0, 90.0, 80.0, 16.0, 15.2, 14.5, 13.8]
    r = analyse_late_frames(mids, means, 1800, 0.25)
    assert r["boundary_step_frac"] == pytest.approx(-0.8)
    assert r["flagged_frames"] == []
    # a 36 percent rise over the late frames (a bolus infusion)
    mids = [600 * k + 300 for k in range(24)]
    means = [100.0, 98.0, 96.0] + [94.0 * (1.36 ** (k / 20)) for k in range(21)]
    r = analyse_late_frames(mids, means, 1800, 0.25)
    assert r["flagged_frames"] == []
    assert set(r) == {"frames", "step_check", "boundary_step_frac", "flagged_frames",
                      "flagged_residuals"}  # fmt: skip
    # a flagged frame is left out of the other frames' fits
    means = [30.0 * 0.9**k for k in range(8)]
    means[5] = 5.0
    r = analyse_late_frames([600 * k + 300 for k in range(8)], means, 0, 0.25)
    assert r["flagged_frames"] == [6]
    assert r["frames"][6]["residual_frac"] == pytest.approx(0, abs=1e-9)


def test_frame_anomaly_names_the_bad_frame_only():
    """A corrupt first or second late frame is the one flagged (the
    leave-one-out fit checks it from the frames after it) and its neighbours are not, on
    a washout and on a late rise."""
    from monkeybiz.workflows.pet.frame_anomaly import analyse_late_frames

    mids = [300.0 * k + 150 for k in range(4)] + [1800.0 + 600 * k + 300 for k in range(16)]
    washout = [80.0, 90.0, 70.0, 60.0] + [50.0 * 0.95**k for k in range(16)]
    for bad in (4, 5):  # the first and the second late frame (0-based index)
        means = list(washout)
        means[bad] *= 0.6
        r = analyse_late_frames(mids, means, 1800, 0.25)
        assert r["flagged_frames"] == [bad + 1], r["flagged_frames"]
    # a 48 percent late rise (a bolus infusion) with a bad second late frame
    means = [80.0, 90.0, 70.0, 60.0] + [40.0 * 1.48 ** (k / 15) for k in range(16)]
    means[5] *= 0.6
    r = analyse_late_frames(mids, means, 1800, 0.25)
    assert r["flagged_frames"] == [6]
    # two bad frames are both flagged
    means = [80.0, 90.0, 70.0, 60.0] + [50.0 * 0.95**k for k in range(16)]
    means[10] *= 0.5
    means[15] *= 1.6
    r = analyse_late_frames(mids, means, 1800, 0.25)
    assert sorted(r["flagged_frames"]) == [11, 16]


def test_frame_anomaly_step_check_needs_four_late_frames():
    """With three late frames a corrupt middle frame would get an
    innocent outer frame flagged, so the step check is not run (and says so); with four,
    a corrupt second late frame is the only one flagged."""
    from monkeybiz.workflows.pet.frame_anomaly import (
        MIN_LATE_FRAMES_FOR_STEP_CHECK,
        analyse_late_frames,
    )

    assert MIN_LATE_FRAMES_FOR_STEP_CHECK == 4
    mids = [300.0, 900.0, 1500.0, 2100.0, 2700.0, 3300.0]
    for factor in (0.4, 0.6, 1.4, 1.6):
        means = [60.0, 55.0, 50.0, 40.0, 38.0, 36.0]
        means[4] *= factor  # the middle of three late frames
        r = analyse_late_frames(mids, means, 1800, 0.25)
        assert r["flagged_frames"] == [] and r["step_check"] == "not run: fewer than 4 late frames"
        assert all(f["residual_frac"] is None for f in r["frames"])
    mids = [300.0, 900.0, 1500.0, 2100.0, 2700.0, 3300.0, 3900.0]
    for factor in (0.4, 0.6, 1.4, 1.6):
        means = [60.0, 55.0, 50.0, 40.0, 38.0, 36.0, 34.2]
        means[4] *= factor  # the second of four late frames
        r = analyse_late_frames(mids, means, 1800, 0.25)
        assert r["step_check"] == "run" and r["flagged_frames"] == [5], (factor, r)


def test_frame_anomaly_rarely_flags_noise():
    """3 percent whole-brain noise on a real macaque schedule (42
    frames, 27 late) flags a frame in fewer than 1 percent of 500 seeded sessions."""
    from monkeybiz.workflows.pet.frame_anomaly import analyse_late_frames

    durations = [30] * 2 + [60] * 5 + [180] * 11 + [360] * 14 + [720] * 10
    starts = np.concatenate([[0], np.cumsum(durations)[:-1]])
    mids = starts + np.array(durations) / 2
    curve = 30 * np.exp(-mids / 3000) + 8
    rng = np.random.default_rng(20260928)
    sessions_flagged = 0
    for _ in range(500):
        means = curve * (1 + 0.03 * rng.standard_normal(curve.size))
        r = analyse_late_frames(mids.tolist(), means.tolist(), 1800, 0.25)
        sessions_flagged += bool(r["flagged_frames"])
    assert sessions_flagged < 5, sessions_flagged


def test_frame_anomaly_does_not_warn_of_a_late_rise(tmp_path, monkeypatch):
    """A rising late whole-brain mean (a bolus infusion) raises no warning; an empty
    brain mask (n/a in the TAC) leaves every frame unchecked."""
    from monkeybiz.workflows.pet.frame_anomaly import frame_anomaly_check

    monkeypatch.chdir(tmp_path)
    starts = [0, 600, 1200, 1800, 2400, 3000, 3600, 4200]
    durations = [600] * 8
    means = [50.0, 40.0, 33.0, 30.0, 31.0, 34.0, 37.0, 40.8]  # +36 % from frame 4 to 8
    table = _wholebrain_table(tmp_path, starts, durations, means)
    qc_json, warnings_json = frame_anomaly_check(table, 1800.0, 0.25)
    qc = json.loads(open(qc_json).read())
    assert qc["flagged_frames"] == [] and "late_rise_frac" not in qc
    assert json.loads(open(warnings_json).read()) == []
    table = _wholebrain_table(tmp_path, starts, durations, [np.nan] * 8)
    qc_json, warnings_json = frame_anomaly_check(table, 1800.0, 0.25)
    qc = json.loads(open(qc_json).read())
    assert all(f["brain_mean"] is None for f in qc["frames"]) and qc["flagged_frames"] == []


def test_update_template_recentres_identical_translations(tmp_path, monkeypatch):
    """The mean-position step of the ANTs HMC engine. Three frames
    registered with the same translation are the same head position: recentred, their
    transforms are the identity and mean_offset_mm is the translation; the last pass (not
    recentred) keeps the translation, and the update is measured on the recentred ones."""
    from monkeybiz.transforms.convert import itk_affine_to_matrix, matrix_to_itk_affine
    from monkeybiz.workflows.pet.hmc_ants import update_template

    monkeypatch.chdir(tmp_path)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    data = np.zeros((12, 12, 12), np.float32)
    data[3:9, 3:9, 3:9] = 1.0
    frames = []
    for k in range(3):
        path = tmp_path / f"frame{k}.nii.gz"
        nib.Nifti1Image(data, affine).to_filename(path)
        frames.append(str(path))
    template = tmp_path / "template.nii.gz"
    nib.Nifti1Image(data, affine).to_filename(template)
    shift = np.eye(4)
    shift[:3, 3] = [1.5, -2.0, 0.5]
    xfms = []
    for k in range(3):
        path = tmp_path / f"reg{k}.txt"
        matrix_to_itk_affine(shift, path)
        xfms.append([str(path)])
    kw = {"in_files": frames, "template": str(template), "init_index": 0, "fixed": False,
          "iscale": False}  # fmt: skip
    offset = float(np.linalg.norm(shift[:3, 3]))

    out, tpl, qc = update_template(xfms, iteration=1, recentre=True, **kw)
    for path in out:
        np.testing.assert_allclose(itk_affine_to_matrix(path), np.eye(4), atol=1e-6)
    assert qc["mean_offset_mm"] == pytest.approx(offset, abs=1e-6)
    assert qc["mean_displacement_mm"] == pytest.approx(0, abs=1e-6)  # from the identity
    assert qc["mean_rotation_deg"] == pytest.approx(0, abs=1e-6) and qc["recentred"] is True
    assert nib.load(tpl).shape == data.shape

    last, _, qc_last = update_template(xfms, iteration=2, recentre=False, previous=out, **kw)
    for path in last:
        np.testing.assert_allclose(itk_affine_to_matrix(path), shift, atol=1e-6)
    assert qc_last["mean_offset_mm"] == pytest.approx(offset, abs=1e-6)
    assert qc_last["max_displacement_mm"] == pytest.approx(0, abs=1e-6)
    assert qc_last["recentred"] is False

    # fixed-frame mode: no mean-position step, the initial frame is the identity
    fixed, _, qc_fixed = update_template(xfms, iteration=1, **{**kw, "fixed": True})
    np.testing.assert_allclose(itk_affine_to_matrix(fixed[0]), np.eye(4), atol=1e-6)
    np.testing.assert_allclose(itk_affine_to_matrix(fixed[1]), shift, atol=1e-6)
    assert qc_fixed["mean_offset_mm"] == 0.0 and qc_fixed["recentred"] is False
