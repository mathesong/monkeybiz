"""PETPrep's HMC, the ANTs HMC engine and the HMC-off path on the synthetic PET (slow).

Each branch (FreeSurfer engine, ANTs engine, HMC off) runs the whole HMC chain once
(HMC, native resampling, petref, confounds) on the synthetic dataset
(``tests/make_synthetic.py``, seed 0). The FreeSurfer engine needs FreeSurfer and FSL;
the ANTs engine needs ANTs only, which the traced external commands of its chain prove. The
confounds' PET-space brain mask is the truth brain on the PET grid (in the pipeline it is
the T1w brain mask carried onto the petref grid; no mask is derived from the PET).

Setup
-----
* ``fwhm_mm`` is scaled to the phantom: the default (3.5 mm) is set for a
  1.2 mm grid, the phantom has 1.5 mm voxels, so ``3.5 * 1.5 / 1.2 = 4.375`` mm (the
  same smoothing in voxels). Every other HMC value is the protocol's, including
  ``start_time_s = 120``: frames 7 to 12 (midpoints 150 to 930 s) are estimated and
  PETPrep gives frames 1 to 6 the transform of frame 7.
* The confounds need T1w inputs; they come from the phantom truth (tissue maps from the
  T1w truth labels, and ``pet_to_t1w_true`` written as the ``Transform(PETREF, T1W)`` ITK
  file). Their accuracy does not affect the motion columns.

How recovery is measured
------------------------
``R_f`` is the recovered frame-to-petref point map (the inverse of the RAS form of block
``f`` of the ITK file) and ``T_f`` the true frame-to-reference map
(``truth.frame_to_reference_ras``, reference = frame 1 position). The HMC template sits
at an unknown position ``X`` (template to reference), ideally ``T_f = X @ R_f`` for every
frame. The truth convention compares ``inv(R_1) @ R_f`` with ``T_f``, which uses frame 1
to fix ``X``; frame 1 is not estimated here (PETPrep pads it with frame 7's transform),
so ``X`` is fixed jointly from all compared frames instead: rotation = the mean rotation
of ``T_f @ inv(R_f)`` and translation = the mean image of the head centre (the usual
trajectory alignment). The error of frame ``f`` is ``E_f = inv(T_f) @ X @ R_f``:
translation = displacement of the head centre by ``E_f`` (in PET voxels), rotation =
rotation angle of ``E_f``. The errors relative to the first estimated frame
(``inv(R_7) @ R_f`` against ``inv(T_7) @ T_f``) are printed as well. The measure is
``recovery_errors`` of ``tests/hmc_eval.py``.

Frames 5 and 6 (tolerance 1.5 voxels and 2 degrees, fewer counts) are estimated only
with an earlier start time; that run is ``test_hmc_early_frames`` and is expected to fail
on this phantom with the FreeSurfer engine (see its docstring). The ANTs engine runs it
and recovers frames 5 and 6 (``test_ants_hmc_early_frames``).
"""

from __future__ import annotations

import gzip
import json
import os
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz import config
from monkeybiz.conf import load_config
from monkeybiz.transforms.convert import (
    itk_affines_to_matrices,
    matrix_to_itk_affine,
    ras_to_lps,
)
from monkeybiz.utils.bids import make_layout
from monkeybiz.workflows.pet.confounds import MOTION_COLUMNS, init_confounds_wf
from monkeybiz.workflows.pet.hmc import init_hmc_wf
from monkeybiz.workflows.pet.hmc_ants import init_hmc_ants_wf
from monkeybiz.workflows.pet.native import init_native_wf
from monkeybiz.workflows.pet.petref import init_petref_wf
from tests.hmc_eval import recovery_errors
from tests.make_synthetic import PET_VOXEL_MM

pytestmark = pytest.mark.slow

BASE_CFG = load_config("cynomolgus")
#: The PET voxel the default hmc.fwhm_mm is set for (1.2 mm): the FWHM
#: is scaled to the synthetic PET's voxels.
DEFAULTS_VOXEL_MM = 1.2
HMC_FWHM_MM = BASE_CFG.settings.hmc.fwhm_mm * PET_VOXEL_MM / DEFAULTS_VOXEL_MM
CFG = BASE_CFG.with_overrides(
    **{"settings.hmc.fwhm_mm": HMC_FWHM_MM, "settings.hmc.engine": "freesurfer"}
)
ANTS_CFG = CFG.with_overrides(**{"settings.hmc.engine": "ants"})
N_PROCS = min(os.cpu_count() or 1, 8)

# Tolerances: frames 7 to 12, and frames 5 to 6 (looser: shorter, noisier frames).
TRANS_TOL_VOX, ROT_TOL_DEG = 0.75, 1.0
EARLY_TRANS_TOL_VOX, EARLY_ROT_TOL_DEG = 1.5, 2.0
# External commands of the HMC-on chain.
TRACED_COMMANDS = {"mri_convert", "fslmaths", "mri_robust_template", "antsApplyTransforms"}
# The same chain with the ANTs engine: ANTs only (antsApplyTransforms is the confounds').
TRACED_COMMANDS_ANTS = {"antsRegistration", "antsApplyTransforms"}

# Phantom truth labels (tests/make_synthetic.py): 1 csf, 2 gm, 3 wm, 4 striatum, 5 tiny.
TISSUE_LABELS = {"GM": (2, 4, 5), "WM": (3,), "CSF": (1,)}
BRAIN_LABELS = (1, 2, 3, 4, 5)

FIELDS = [
    ("hmc_wf", "hmc_xforms"),
    ("hmc_wf", "petref"),
    ("hmc_wf", "motion_params"),
    ("hmc_wf", "hmc_json"),
    ("hmc_wf", "warnings_json"),
    ("pet_native_wf", "pet_native"),
    ("petref_wf", "petref"),
    ("petref_wf", "petref_json"),
    ("confounds_wf", "confounds_file"),
    ("confounds_wf", "confounds_json"),
]


def _pet(bids: Path) -> tuple[Path, dict]:
    pet = next((bids / "sub-01" / "ses-01" / "pet").glob("*_pet.nii.gz"))
    return pet, json.loads(pet.with_name(pet.name.replace(".nii.gz", ".json")).read_text())


def _t1w_inputs(bids: Path, truth: dict, out: Path) -> dict:
    """T1w mask, [GM, WM, CSF] maps and the PETREF-to-T1w ITK file from the phantom truth."""
    out.mkdir(parents=True, exist_ok=True)
    seg_img = nib.load(next(bids.glob("truth/*_space-T1w_dseg.nii.gz")))
    seg = np.asanyarray(seg_img.dataobj).astype(int)
    mask = out / "t1w_mask.nii.gz"
    nib.Nifti1Image(np.isin(seg, BRAIN_LABELS).astype("uint8"), seg_img.affine).to_filename(mask)
    tpms = []
    for name, labels in TISSUE_LABELS.items():
        path = out / f"t1w_{name}_probseg.nii.gz"
        nib.Nifti1Image(np.isin(seg, labels).astype("float32"), seg_img.affine).to_filename(path)
        tpms.append(str(path))
    # Transform(PETREF, T1W) in the ITK convention: the file maps T1w points to PET points.
    xfm = out / "from-petref_to-T1w_mode-image_xfm.txt"
    matrix_to_itk_affine(ras_to_lps(np.linalg.inv(np.array(truth["pet_to_t1w_true"]))), xfm)
    pet_seg_img = nib.load(next(bids.glob("truth/*_space-PET_dseg.nii.gz")))
    pet_mask = out / "pet_brain_mask.nii.gz"
    brain = np.isin(np.asanyarray(pet_seg_img.dataobj).astype(int), BRAIN_LABELS)
    nib.Nifti1Image(brain.astype("uint8"), pet_seg_img.affine).to_filename(pet_mask)
    return {
        "t1w_mask": str(mask),
        "t1w_tpms": tpms,
        "petref2anat_xfm": str(xfm),
        "pet_mask": str(pet_mask),
    }


def _run_chain(cfg, enabled: bool, bids: Path, base_dir: Path) -> tuple[dict, float]:
    """Run HMC, native, petref and confounds; return the output files and the wall time."""
    pet, meta = _pet(bids)
    truth = json.loads((bids / "truth.json").read_text())
    config.execution.layout = make_layout(bids)
    try:
        hmc_wf = init_hmc_wf(cfg, enabled, pet_file=pet, metadata=meta, omp_nthreads=N_PROCS)
        native_wf = init_native_wf(cfg, pet_file=pet, omp_nthreads=N_PROCS)
        petref_wf = init_petref_wf(cfg, hmc_enabled=enabled, metadata=meta)
        confounds_wf = init_confounds_wf(cfg, pet_file=pet)
    finally:
        config.reset()

    wf = pe.Workflow(name="test_wf", base_dir=str(base_dir))
    wf.config["execution"]["crashdump_dir"] = str(base_dir)
    hmc_wf.inputs.inputnode.pet_file = str(pet)
    for field, value in _t1w_inputs(bids, truth, base_dir / "t1w").items():
        setattr(confounds_wf.inputs.inputnode, field, value)
    collect = pe.Node(niu.Merge(len(FIELDS), no_flatten=True), name="collect")
    # fmt: off
    wf.connect([
        (hmc_wf, native_wf, [("outputnode.petref", "inputnode.petref"),
                             ("outputnode.hmc_xforms", "inputnode.motion_xfm")]),
        (hmc_wf, petref_wf, [("outputnode.template", "inputnode.hmc_petref")]),
        (native_wf, petref_wf, [("outputnode.pet_native", "inputnode.pet_native")]),
        (native_wf, confounds_wf, [("outputnode.pet_native", "inputnode.pet")]),
        (petref_wf, confounds_wf, [("outputnode.petref", "inputnode.petref")]),
        (hmc_wf, confounds_wf, [("outputnode.hmc_xforms", "inputnode.motion_xfm")]),
    ])
    # fmt: on
    sub = {"hmc_wf": hmc_wf, "pet_native_wf": native_wf, "petref_wf": petref_wf}
    sub["confounds_wf"] = confounds_wf
    for i, (wf_name, field) in enumerate(FIELDS, start=1):
        wf.connect(sub[wf_name], f"outputnode.{field}", collect, f"in{i}")
    start = time.monotonic()
    graph = wf.run(plugin="MultiProc", plugin_args={"n_procs": N_PROCS})
    wall = time.monotonic() - start
    (node,) = [n for n in graph.nodes() if n.name == "collect"]
    keys = [f"{w}.{f}" for w, f in FIELDS]
    return dict(zip(keys, node.result.outputs.out, strict=True)), wall


def _print_errors(title: str, errors: dict) -> None:
    print(f"\n{title}")
    print("frame  joint: trans (vox)  rot (deg) | anchored on first frame: trans (vox)  rot (deg)")
    for f, (t, r) in errors["joint"].items():
        ta, ra = errors["anchored"][f]
        print(f"{f:5d}  {t:18.3f}  {r:9.3f} | {ta:36.3f}  {ra:9.3f}")


def _traced_commands(work: Path) -> set[str]:
    return {p.read_text().split()[0] for p in work.rglob("command.txt") if p.read_text().strip()}


@pytest.fixture(scope="module")
def hmc_on(synthetic_bids, tmp_path_factory):
    base = tmp_path_factory.mktemp("hmc_on")
    outputs, wall = _run_chain(CFG, True, synthetic_bids, base)
    print(f"\nHMC-on chain wall time: {wall:.1f} s (fwhm {HMC_FWHM_MM:.3f} mm)")
    return outputs, base


@pytest.fixture(scope="module")
def hmc_off(synthetic_bids, tmp_path_factory):
    base = tmp_path_factory.mktemp("hmc_off")
    outputs, wall = _run_chain(CFG, False, synthetic_bids, base)
    print(f"\nHMC-off chain wall time: {wall:.1f} s")
    return outputs, base


@pytest.fixture(scope="module")
def hmc_on_ants(synthetic_bids, tmp_path_factory):
    base = tmp_path_factory.mktemp("hmc_on_ants")
    outputs, wall = _run_chain(ANTS_CFG, True, synthetic_bids, base)
    print(f"\nHMC-on chain wall time, ANTs engine: {wall:.1f} s (fwhm {HMC_FWHM_MM:.3f} mm)")
    return outputs, base


def _check_recovery(outputs: dict, truth: dict, engine: str) -> None:
    """The HMC-on checks shared by both engines (frames 7 to 12, the tolerances above)."""
    info = json.loads(Path(outputs["hmc_wf.hmc_json"]).read_text())
    assert info["hmc_applied"] is True
    assert info["engine"] == engine
    assert info["first_estimated_frame"] == 7

    blocks = itk_affines_to_matrices(outputs["hmc_wf.hmc_xforms"])
    assert len(blocks) == 12
    for M in blocks[:6]:  # PETPrep pads the unestimated frames with frame 7's transform
        np.testing.assert_array_equal(M, blocks[6])

    frames = list(range(6, 12))  # frames 7 to 12, 0-based
    errors = recovery_errors(outputs["hmc_wf.hmc_xforms"], truth, frames)
    _print_errors(f"HMC recovery ({engine}), frames 7 to 12 (start time 120 s)", errors)
    for f, (trans, rot) in errors["joint"].items():
        assert trans <= TRANS_TOL_VOX, f"frame {f}: translation error {trans:.3f} voxel"
        assert rot <= ROT_TOL_DEG, f"frame {f}: rotation error {rot:.3f} degrees"


def test_hmc_recovers_synthetic_motion(hmc_on, synthetic_bids):
    truth = json.loads((synthetic_bids / "truth.json").read_text())
    _check_recovery(hmc_on[0], truth, "freesurfer")


def test_ants_hmc_recovers_synthetic_motion(hmc_on_ants, synthetic_bids):
    truth = json.loads((synthetic_bids / "truth.json").read_text())
    _check_recovery(hmc_on_ants[0], truth, "ants")
    info = json.loads(Path(hmc_on_ants[0]["hmc_wf.hmc_json"]).read_text())
    n_iter = ANTS_CFG.settings.hmc.ants.iterations
    assert [it["iteration"] for it in info["iterations"]] == list(range(1, n_iter + 1))
    # The loop settles: the last template iteration moves the frames by a tenth of the
    # first one's displacement at most (the later ones are at the noise floor).
    moves = [it["mean_displacement_mm"] for it in info["iterations"]]
    assert moves[-1] < 0.1 * moves[0], moves
    assert json.loads(Path(hmc_on_ants[0]["hmc_wf.warnings_json"]).read_text()) == []


def test_hmc_on_outputs(hmc_on, synthetic_bids):
    outputs, base = hmc_on
    pet, _ = _pet(synthetic_bids)
    petref = nib.load(outputs["petref_wf.petref"])
    native = nib.load(outputs["pet_native_wf.pet_native"])
    assert native.shape == (*petref.shape, 12)
    np.testing.assert_allclose(native.affine, petref.affine, atol=1e-4)
    # The default petref with HMC on is the twa-window image of the corrected series.
    assert json.loads(Path(outputs["petref_wf.petref_json"]).read_text())["strategy_used"] == (
        "twa-window"
    )

    conf = pd.read_csv(outputs["confounds_wf.confounds_file"], sep="\t", na_values="n/a")
    fd = conf["framewise_displacement"]
    assert np.isnan(fd[0]) and np.isfinite(fd[1:]).all()
    assert (conf["fd_above_threshold"] == (fd > CFG.settings.fd_threshold_mm)).all()
    # The abrupt step between frames 8 and 9 (about 1.3 mm and 1.3 degrees) is flagged.
    assert conf["fd_above_threshold"][8] == 1
    assert conf[MOTION_COLUMNS].abs().to_numpy().max() > 0.01
    meta = json.loads(Path(outputs["confounds_wf.confounds_json"]).read_text())
    assert set(meta) == set(conf.columns)

    commands = _traced_commands(base)
    print(f"\nexternal commands (command.txt): {sorted(commands)}")
    assert commands == TRACED_COMMANDS


def _frame_blocks_layout(path: str) -> list[str]:
    """The ITK file without its numbers: header, block titles, transform types."""
    return [ln.split(":")[0] if ":" in ln else ln for ln in Path(path).read_text().splitlines()]


def test_ants_hmc_outputs(hmc_on_ants, hmc_on, synthetic_bids):
    """Same files as the FreeSurfer engine, and not one FreeSurfer or FSL command."""
    import shutil

    outputs, base = hmc_on_ants
    fs_outputs, _ = hmc_on
    # The same ITK multi-block format (nitransforms' ITKLinearTransformArray) and grid.
    assert _frame_blocks_layout(outputs["hmc_wf.hmc_xforms"]) == _frame_blocks_layout(
        fs_outputs["hmc_wf.hmc_xforms"]
    )
    assert "AffineTransform_float_3_3" in Path(outputs["hmc_wf.hmc_xforms"]).read_text()
    for key in ("hmc_wf.petref", "petref_wf.petref"):
        ants_img, fs_img = nib.load(outputs[key]), nib.load(fs_outputs[key])
        assert ants_img.shape == fs_img.shape, key
        np.testing.assert_allclose(ants_img.affine, fs_img.affine, atol=1e-4)
    native = nib.load(outputs["pet_native_wf.pet_native"])
    assert native.shape == nib.load(fs_outputs["pet_native_wf.pet_native"]).shape

    conf = pd.read_csv(outputs["confounds_wf.confounds_file"], sep="\t", na_values="n/a")
    fd = conf["framewise_displacement"]
    assert np.isnan(fd[0]) and np.isfinite(fd[1:]).all()
    assert conf["fd_above_threshold"][8] == 1  # the abrupt step between frames 8 and 9
    motion = pd.read_csv(outputs["hmc_wf.motion_params"], sep="\t")
    assert list(motion.columns) == list(
        pd.read_csv(fs_outputs["hmc_wf.motion_params"], sep="\t").columns
    )

    commands = _traced_commands(base)
    print(f"\nexternal commands, ANTs engine (command.txt): {sorted(commands)}")
    assert commands == TRACED_COMMANDS_ANTS
    for home in (os.environ.get("FREESURFER_HOME"), os.environ.get("FSLDIR")):
        if not home:
            continue
        for command in commands:
            resolved = shutil.which(command)
            assert resolved and not resolved.startswith(home), (command, resolved)


def _run_hmc_ants(cfg, bids: Path, base_dir: Path) -> dict:
    """Run the ANTs HMC workflow alone; return its output files."""
    pet, meta = _pet(bids)
    wf = init_hmc_ants_wf(cfg, pet_file=pet, metadata=meta)
    wf.base_dir = str(base_dir)
    wf.config["execution"]["crashdump_dir"] = str(base_dir)
    wf.inputs.inputnode.pet_file = str(pet)
    graph = wf.run(plugin="MultiProc", plugin_args={"n_procs": N_PROCS})
    nodes = {n.name: n for n in graph.nodes()}
    final, qc = nodes["finalise"].result.outputs, nodes["qc_outputs"].result.outputs
    return {
        "xforms": final.xforms,
        "petref": final.petref,
        "motion_params": nodes["motion_params"].result.outputs.out_file,
        "hmc_json": qc.hmc_json,
    }


def test_ants_hmc_is_deterministic(hmc_on_ants, synthetic_bids, tmp_path):
    """A second run of the ANTs engine gives byte-identical transforms, QC, motion
    parameters and petref (header and voxels; the gzip layer carries a time stamp)."""
    first, _ = hmc_on_ants
    again = _run_hmc_ants(ANTS_CFG, synthetic_bids, tmp_path)
    assert Path(again["xforms"]).read_bytes() == Path(first["hmc_wf.hmc_xforms"]).read_bytes()
    assert Path(again["hmc_json"]).read_bytes() == Path(first["hmc_wf.hmc_json"]).read_bytes()
    # FSLMotionParams gzips its table; the gzip header holds a time stamp.
    assert gzip.decompress(Path(again["motion_params"]).read_bytes()) == gzip.decompress(
        Path(first["hmc_wf.motion_params"]).read_bytes()
    )
    a, b = nib.load(again["petref"]), nib.load(first["hmc_wf.petref"])
    assert a.header.binaryblock == b.header.binaryblock
    assert np.asanyarray(a.dataobj).tobytes() == np.asanyarray(b.dataobj).tobytes()


@pytest.mark.parametrize(
    "metric",
    [
        pytest.param(
            "MeanSquares",
            marks=pytest.mark.xfail(
                strict=True,
                reason="phantom and metric limitation (MI passes on the same data): frames "
                "5 and 6 are recovered (1.24 and 1.02 "
                "degrees, 0.04 voxel at most) but frames 11 and 12 end 1.10 and 1.12 "
                "degrees off (tolerance 1.0); see the test docstring",
            ),
        ),
        "MI",
    ],
)
def test_ants_hmc_early_frames(synthetic_bids, tmp_path, metric):
    """Frames 5 and 6 within 1.5 voxels and 2 degrees with the ANTs engine (start 60 s).

    The run the FreeSurfer engine fails on this phantom (``test_hmc_early_frames``). With
    the ANTs engine it runs, and frames 5 and 6 are within their tolerance with either
    metric. With the default MeanSquares metric frames 11 and 12 end at 1.10 and 1.12
    degrees, over the 1 degree of frames 7 to 12 (translation 0.03 voxel): the rotations of this
    nearly symmetric phantom are weakly determined, and more so for an intensity-difference
    cost when the early frames' bright CSF shell changes the image; with MI every frame
    passes. The runs are deterministic, so the outcome is too.
    """
    cfg = ANTS_CFG.with_overrides(
        **{"settings.hmc.start_time_s": 60, "settings.hmc.ants.metric": metric}
    )
    truth = json.loads((synthetic_bids / "truth.json").read_text())
    out = _run_hmc_ants(cfg, synthetic_bids, tmp_path)
    assert json.loads(Path(out["hmc_json"]).read_text())["first_estimated_frame"] == 5
    errors = recovery_errors(out["xforms"], truth, list(range(4, 12)))
    _print_errors(f"HMC recovery (ants, {metric}), frames 5 to 12 (start time 60 s)", errors)
    for f, (trans, rot) in errors["joint"].items():
        early = f in (5, 6)
        assert trans <= (EARLY_TRANS_TOL_VOX if early else TRANS_TOL_VOX), f
        assert rot <= (EARLY_ROT_TOL_DEG if early else ROT_TOL_DEG), f


def test_hmc_off_outputs(hmc_off, hmc_on, synthetic_bids):
    from petprep.workflows.pet.fit import _write_identity_xforms

    outputs, _ = hmc_off
    pet, meta = _pet(synthetic_bids)
    info = json.loads(Path(outputs["hmc_wf.hmc_json"]).read_text())
    assert info["hmc_applied"] is False and info["petref_strategy"] == "twa-window"

    # Identity transforms, byte-identical to PETPrep's --hmc-off file.
    xforms = Path(outputs["hmc_wf.hmc_xforms"])
    reference = _write_identity_xforms(12, xforms.parent / "petprep_reference.tfm")
    assert xforms.read_bytes() == Path(reference).read_bytes()
    assert all(np.array_equal(M, np.eye(4)) for M in itk_affines_to_matrices(xforms))

    # Native series = input up to the spline interpolation; petref = duration-weighted
    # mean of the frames whose midpoints fall within the 0 to 5 min window (twa-window).
    raw = nib.load(pet)
    raw_data = raw.get_fdata(dtype=np.float32)
    native = nib.load(outputs["pet_native_wf.pet_native"])
    np.testing.assert_allclose(native.affine, raw.affine, atol=1e-4)
    np.testing.assert_allclose(native.get_fdata(), raw_data, atol=1e-3 * raw_data.max())
    starts, durations = np.array(meta["FrameTimesStart"]), np.array(meta["FrameDuration"])
    in_window = starts + durations / 2 - meta["InjectionStart"] <= 300
    assert 1 < in_window.sum() < in_window.size
    window = np.average(raw_data[..., in_window], axis=-1, weights=durations[in_window])
    petref = nib.load(outputs["petref_wf.petref"]).get_fdata()
    np.testing.assert_allclose(petref, window, atol=1e-3 * window.max())

    # Confounds: motion columns zero (round-off), same columns as the HMC-on table apart
    # from the data-dependent motion_outlierXX spike columns.
    conf = pd.read_csv(outputs["confounds_wf.confounds_file"], sep="\t", na_values="n/a")
    motion = conf[[*MOTION_COLUMNS, "framewise_displacement", "rmsd"]].iloc[1:]
    assert motion.abs().to_numpy().max() < 1e-6
    assert (conf["fd_above_threshold"] == 0).all()
    assert np.abs(pd.read_csv(outputs["hmc_wf.motion_params"], sep="\t").to_numpy()).max() < 1e-6
    on = pd.read_csv(hmc_on[0]["confounds_wf.confounds_file"], sep="\t", nrows=0)

    def base_columns(columns):
        return [c for c in columns if not c.startswith("motion_outlier")]

    assert base_columns(conf.columns) == base_columns(on.columns)


@pytest.mark.xfail(
    strict=True,
    reason="phantom limitation: with start time 60 s (frames 5 to 12 estimated) "
    "mri_robust_template fails ('Images do not overlap') or converges on a flipped "
    "solution; see the test docstring",
)
def test_hmc_early_frames(synthetic_bids, tmp_path):
    """Frames 5 and 6 within 1.5 voxels and 2 degrees, with start time 60 s.

    Observed with PETPrep 0.0.10 and FreeSurfer 7.4.1: at the phantom-scaled
    4.375 mm (and at 3.5, 4, 5 and 6 mm) ``mri_robust_template`` stops with "All entries
    are zero! Images do not overlap"; at 2.5 mm it converges with frame 10 rotated by
    180 degrees; at 2 and 3 mm it runs but later frames are off by up to 4.1 and 1.6
    degrees; 5.5 mm happens to run within tolerance while 5 and 6 mm crash, so no width
    is a robust choice. Whether it crashes also changes with 0.01-level differences in the
    smoothed frames.
    Two properties of the phantom cause it: the nested ellipsoids are axis-aligned and
    nearly symmetric (rotations are weakly determined, and a 180 degree flip fits
    almost as well), and in the early frames the blood-like CSF shell is above the 20
    percent threshold while in the later frames it is not, so the thresholded images
    change shape during the series. Two real macaque frames processed the same way
    register without error.
    """
    cfg = CFG.with_overrides(**{"settings.hmc.start_time_s": 60})
    pet, meta = _pet(synthetic_bids)
    truth = json.loads((synthetic_bids / "truth.json").read_text())
    hmc_wf = init_hmc_wf(cfg, True, pet_file=pet, metadata=meta, omp_nthreads=N_PROCS)
    assert hmc_wf.get_node("hmc_json").inputs.data["first_estimated_frame"] == 5
    hmc_wf.base_dir = str(tmp_path)
    hmc_wf.config["execution"]["crashdump_dir"] = str(tmp_path)
    hmc_wf.inputs.inputnode.pet_file = str(pet)
    graph = hmc_wf.run(plugin="MultiProc", plugin_args={"n_procs": N_PROCS})
    (node,) = [n for n in graph.nodes() if n.name == "motion_params"]
    xforms = node.inputs.xfm_file
    errors = recovery_errors(xforms, truth, list(range(4, 12)))
    _print_errors("HMC recovery, frames 5 to 12 (start time 60 s)", errors)
    for f, (trans, rot) in errors["joint"].items():
        early = f in (5, 6)
        assert trans <= (EARLY_TRANS_TOL_VOX if early else TRANS_TOL_VOX), f
        assert rot <= (EARLY_ROT_TOL_DEG if early else ROT_TOL_DEG), f
