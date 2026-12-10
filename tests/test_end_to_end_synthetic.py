"""``monkeybiz SYN OUT participant`` end to end on the synthetic dataset (slow; ANTs, FSL, FS).

Two command-line runs share one working directory: the plain default command (HMC off,
the whole-scan ``twa`` petref, the T1w header trusted, the CT to T1w registration from
the translation start only), and ``--hmc`` with the options a study with mislabelled
headers and very different head poses uses (``--petref twa-window --t1w-orientation
auto --ct-starts rotated``; the anatomy therefore runs twice). Both run the real
``monkeybiz`` command in a subprocess, with:

* ``tests/data/species_synthetic.yaml``: the cynomolgus template block and
  normalisation, a ``phantom`` atlas (the synthetic compartments csf, gm, wm, striatum,
  tiny) and the subject ``tissue`` segmentation, reference regions ``wholegm`` (tissue
  GM) and ``whitematter`` (tissue WM), both ``labels`` type;
* ``TEMPLATEFLOW_HOME`` pointing at a phantom ``tpl-NMT31Sym`` made from the synthetic
  head (``tests/test_anat_synthetic.py::_phantom_templateflow``) plus the phantom atlas.
  The synthetic head is nested ellipsoids, not a macaque: against the real NMT31Sym the
  brain mask and segmentation vary from run to run (38 and 59 mL observed), so
  neither the morphometry truth nor the brain-volume warning could be asserted. With the
  phantom template the phantom brain is 26.5 mL, inside the synthetic species file's
  range (``tests/data/species_synthetic.yaml``), so no brain-extraction warning is raised.

Checks: every derivative of this configuration exists under PETPrep's names; every
sidecar has ``Sources`` (every ``bids::`` URI resolves to a written file, every
``bids:raw:`` URI to a raw file) and ``ConfigFiles``; the PETFit contract as for
PETPrep output (with monkeybiz's subset rule); the ``morph.tsv`` volumes are the voxel
counts of the T1w-space atlas (anatomical, never PET-grid) and, for the interior phantom
compartments, the synthetic truth; ``tiny`` is named in the coverage and TAC
``Warnings``; ``log/warnings.json`` holds the coverage warning and no brain-extraction one,
``log/qc.json`` every stage's QC and ``log/timings.json`` the stage timings; the PET-space
``desc-brain_mask`` is the T1w brain mask on the petref grid (no PET-derived mask); with HMC
off the confounds' motion columns are zero and with HMC on they are not. A third run on a
copy of the dataset whose CT is not a NIfTI crashes in the CT stage and must still write
partial ``warnings.json``, ``qc.json`` (with the anatomy) and ``timings.json``.

Reports: both runs write ``sub-01.html`` with every section and every figure it
references (the Head motion section only with ``--hmc``); the crashed run writes one too, with
the crash file in the summary, diagnostics and Errors, and ``--reports-only`` rebuilds
it.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from monkeybiz.utils.contract import read_petfit_view
from monkeybiz.utils.metadata import units_scale
from tests.make_synthetic import SyntheticTruth
from tests.test_anat_synthetic import ANTS_SEED, CFG, _phantom_templateflow, _synthetic_t1w
from tests.test_outputs_contract import assert_contract

pytestmark = pytest.mark.slow

REPO = Path(__file__).resolve().parent.parent
SPECIES = REPO / "tests" / "data" / "species_synthetic.yaml"
N_PROCS = "4"
OMP = "2"
ATLASES = ("phantom", "tissue")
REFS = ("wholegm", "whitematter")
INTERIOR = ("wm", "striatum", "tiny")  # boundary compartments bleed (see test_atlases_synthetic)
MAX_REL_VOLUME_ERROR = 0.05
MOTION = ("trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z")

ANAT = "sub-01/anat/sub-01_"
PET = "sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_"
EXPECTED = [
    f"{ANAT}desc-preproc_T1w.nii.gz",
    f"{ANAT}desc-brain_mask.nii.gz",
    f"{ANAT}desc-template_mask.nii.gz",
    f"{ANAT}dseg.nii.gz",
    *(f"{ANAT}label-{c}_probseg.nii.gz" for c in ("GM", "WM", "CSF")),
    f"{ANAT}space-NMT31Sym_desc-preproc_T1w.nii.gz",
    f"{ANAT}from-T1w_to-NMT31Sym_mode-image_xfm.h5",
    f"{ANAT}from-NMT31Sym_to-T1w_mode-image_xfm.h5",
    *(f"{ANAT}desc-preproc_seg-{a}_{s}" for a in ATLASES
      for s in ("dseg.nii.gz", "dseg.tsv", "morph.tsv")),
    *(f"{ANAT}label-{r}_desc-ref_{s}" for r in REFS for s in ("mask.nii.gz", "morph.tsv")),
    f"{PET}desc-hmc_petref.nii.gz",
    f"{PET}from-orig_to-petref_mode-image_xfm.txt",
    f"{PET}space-T1w_desc-coreg_petref.nii.gz",
    f"{PET}from-petref_to-T1w_mode-image_xfm.txt",
    f"{PET}from-ct_to-T1w_mode-image_xfm.txt",
    f"{PET}from-petref_to-ct_mode-image_xfm.txt",
    f"{PET}desc-brain_mask.nii.gz",
    f"{PET}desc-preproc_pet.nii.gz",
    f"{PET}desc-tissue_dseg.nii.gz",
    *(f"{PET}desc-preproc_seg-{a}_{s}" for a in ATLASES
      for s in ("dseg.nii.gz", "coverage.tsv", "tacs.tsv")),
    *(f"{PET}label-{r}_desc-{s}" for r in REFS
      for s in ("ref_mask.nii.gz", "ref_coverage.tsv", "preproc_tacs.tsv")),
    f"{PET}label-wholebrain_desc-preproc_tacs.tsv",  # The whole-brain TAC
    f"{PET}label-wholebrain_desc-preproc_tacs.json",
    f"{PET}desc-confounds_timeseries.tsv",
    "dataset_description.json",
    "logs/CITATION.md",
    "logs/CITATION.bib",
    "sub-01/ses-01/log/warnings.json",
    "sub-01/ses-01/log/qc.json",
    "sub-01/ses-01/log/timings.json",
]  # fmt: skip


def _phantom_home(bids: Path, home: Path) -> Path:
    """The phantom template plus the phantom atlas (truth labels 1 to 5)."""
    home = _phantom_templateflow(bids, home)
    tpl = CFG.species.template
    out = home / f"tpl-{tpl.id}"
    ref = nib.load(out / f"tpl-{tpl.id}_res-{tpl.atlas_res_index}_{tpl.t1w}.nii.gz")
    _, truth = _synthetic_t1w(bids)
    labels = np.asanyarray(nib.load(truth).dataobj).astype(np.int16)
    labels[labels > 5] = 0  # the brain compartments (tests/make_synthetic.py COMPARTMENTS)
    nib.Nifti1Image(labels, ref.affine).to_filename(
        out / f"tpl-{tpl.id}_res-{tpl.atlas_res_index}_atlas-PHANTOM_dseg.nii.gz"
    )
    return home


def _monkeybiz(
    bids: Path, out: Path, work: Path, home: Path, *extra: str, returncode: int = 0
) -> subprocess.CompletedProcess:
    env = {**os.environ, "TEMPLATEFLOW_HOME": str(home), "ANTS_RANDOM_SEED": ANTS_SEED}
    cmd = [
        sys.executable, "-m", "monkeybiz.cli.run", str(bids), str(out), "participant",
        "--nprocs", N_PROCS, "--omp-nthreads", OMP, "-w", str(work),
        "--species-file", str(SPECIES), "--random-seed", "20260926", *extra,
    ]  # fmt: skip
    start = time.monotonic()
    proc = subprocess.run(cmd, env=env, cwd=REPO, capture_output=True, text=True)
    wall = time.monotonic() - start
    assert proc.returncode == returncode, proc.stdout[-4000:] + proc.stderr[-4000:]
    print(f"\nmonkeybiz {' '.join(extra) or '(HMC off)'}: {wall:.0f} s")
    return proc


#: The HMC run's options (module docstring); the HMC-off run is the plain default.
OPTIONS = ("--petref", "twa-window", "--t1w-orientation", "auto", "--ct-starts", "rotated")


@pytest.fixture(scope="module")
def runs(synthetic_bids, tmp_path_factory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("e2e")
    home = _phantom_home(synthetic_bids, base / "templateflow")
    outs = {"hmc": base / "out_hmc", "nohmc": base / "out_nohmc"}
    _monkeybiz(synthetic_bids, outs["hmc"], base / "work", home, "--hmc", *OPTIONS)
    _monkeybiz(synthetic_bids, outs["nohmc"], base / "work", home)
    return outs


@pytest.mark.parametrize("run", ["hmc", "nohmc"])
def test_every_derivative_exists(runs, run):
    out = runs[run]
    missing = [f for f in EXPECTED if not (out / f).is_file()]
    assert not missing, missing


@pytest.mark.parametrize("run", ["hmc", "nohmc"])
def test_every_sidecar_has_sources(runs, run, synthetic_bids):
    out = runs[run]
    derivatives = [
        p
        for p in out.glob("sub-01/**/*")
        if p.is_file() and p.suffix != ".json" and not {"log", "figures"} & set(p.parts)
    ]
    assert derivatives
    for path in derivatives:
        sidecar = path.parent / (path.name.split(".")[0] + ".json")
        assert sidecar.is_file(), f"no sidecar for {path.name}"
        meta = json.loads(sidecar.read_text())
        assert meta.get("Sources"), f"{sidecar.name}: no Sources"
        assert [f["layer"] for f in meta["ConfigFiles"]] == ["species", "settings"]
        settings = meta["ConfigFiles"][1]
        # the path as monkeybiz saw it (inside a container: the mounted output folder)
        recorded = Path(settings["path"])
        assert recorded.parent.name == "logs" and (out / "logs" / recorded.name).is_file()
        for uri in meta["Sources"]:
            assert uri.startswith("bids:"), f"{sidecar.name}: {uri} is not a BIDS URI"
            if uri.startswith("bids::"):
                assert (out / uri[len("bids::") :]).is_file(), f"{sidecar.name}: {uri}"
            elif uri.startswith("bids:raw:"):
                assert (synthetic_bids / uri[len("bids:raw:") :]).is_file(), uri


@pytest.mark.parametrize("run", ["hmc", "nohmc"])
def test_petfit_contract(runs, run):
    assert_contract(read_petfit_view(runs[run]), monkeybiz=True)


def _tsv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def test_morph_volumes_are_anatomical_and_match_truth(runs, synthetic_bids):
    out = runs["nohmc"]
    truth = SyntheticTruth.from_json(synthetic_bids / "truth.json")
    for atlas in ATLASES:
        rows = _tsv(out / f"{ANAT}desc-preproc_seg-{atlas}_morph.tsv")
        img = nib.load(out / f"{ANAT}desc-preproc_seg-{atlas}_dseg.nii.gz")
        labels = np.asanyarray(img.dataobj)
        voxel = float(np.prod(img.header.get_zooms()[:3]))
        for row in rows:  # T1w-grid voxel counts: anatomical, never the PET grid
            if row["name"] == "wholebrain":  # The tissue table's brain-mask row
                assert atlas == "tissue" and row["index"] == "n/a"
                brain = nib.load(out / f"{ANAT}desc-brain_mask.nii.gz")
                count = int(np.count_nonzero(np.asanyarray(brain.dataobj)))
            else:
                count = int(np.count_nonzero(labels == int(row["index"])))
            assert float(row["volume-mm3"]) == pytest.approx(count * voxel), row
    phantom = {r["name"]: float(r["volume-mm3"]) for r in _tsv(
        out / f"{ANAT}desc-preproc_seg-phantom_morph.tsv")}  # fmt: skip
    report = {c: (phantom[c], truth.volumes_mm3[c]) for c in phantom}
    print("phantom morph volumes (monkeybiz, truth):", report)
    # A doubled anatomical volume would be a brain-extraction
    # registration at the wrong scale; its scale factors say so when it recurs.
    qc = json.loads((out / "sub-01/ses-01/log/qc.json").read_text())
    scales = qc["anat_wf.anat_preproc_wf"]["brain_volume"]["quick_registration_scale_factors"]
    for compartment in INTERIOR:
        got, want = phantom[compartment], truth.volumes_mm3[compartment]
        assert abs(got - want) / want < MAX_REL_VOLUME_ERROR, (compartment, got, want, scales)


@pytest.mark.parametrize("run", ["hmc", "nohmc"])
def test_tiny_compartment_is_flagged(runs, run):
    out = runs[run]
    coverage = json.loads((out / f"{PET}desc-preproc_seg-phantom_coverage.json").read_text())
    tacs = json.loads((out / f"{PET}desc-preproc_seg-phantom_tacs.json").read_text())
    for meta in (coverage, tacs):
        assert any("region tiny " in w for w in meta["Warnings"]), meta["Warnings"]
    for ref in REFS:  # built from the subject tissue segmentation
        for f in ("desc-ref_mask", "desc-ref_coverage", "desc-preproc_tacs"):
            meta = json.loads((out / f"{PET}label-{ref}_{f}.json").read_text())
            assert meta["SegmentationMethod"] in ("atropos", "template-prior"), (ref, f)
        meta = json.loads((out / f"{ANAT}label-{ref}_desc-ref_morph.json").read_text())
        assert "SegmentationMethod" in meta
    assert coverage["Atlas"] == "PHANTOM" and "TemplateRevision" in coverage
    assert tacs["Units"] == "kBq/mL" and tacs["body_weight"] == pytest.approx(5.4)


@pytest.mark.parametrize("run", ["hmc", "nohmc"])
def test_wholebrain_tac_is_the_brain_mean_figure(runs, run):
    """Label-wholebrain_desc-preproc_tacs.tsv is the mean of desc-preproc_pet inside
    desc-brain_mask per frame, in kBq/mL, and the frame-anomaly QC (the report's
    whole-brain figure) holds the same numbers."""
    out = runs[run]
    tac = pd.read_csv(out / f"{PET}label-wholebrain_desc-preproc_tacs.tsv", sep="\t")
    assert list(tac.columns) == ["frame_start", "frame_end", "wholebrain"]
    pet = nib.load(out / f"{PET}desc-preproc_pet.nii.gz")
    mask = np.asanyarray(nib.load(out / f"{PET}desc-brain_mask.nii.gz").dataobj) > 0
    scale = units_scale(json.loads((out / f"{PET}desc-preproc_pet.json").read_text())["Units"])
    np.testing.assert_allclose(tac["wholebrain"], pet.get_fdata()[mask].mean(axis=0) * scale,
                               rtol=1e-6)  # fmt: skip
    sidecar = json.loads((out / f"{PET}label-wholebrain_desc-preproc_tacs.json").read_text())
    assert sidecar["Units"] == "kBq/mL" and "Atlas" not in sidecar
    assert sidecar["Sources"] == [f"bids::{PET}desc-preproc_pet.nii.gz",
                                  f"bids::{PET}desc-brain_mask.nii.gz"]  # fmt: skip
    qc = json.loads((out / "sub-01/ses-01/log/qc.json").read_text())
    fa = qc["pet_ses_01_trc_18FSYNTH_wf.frame_anomaly"]
    assert fa["units"] == "kBq/mL"
    np.testing.assert_allclose([f["brain_mean"] for f in fa["frames"]], tac["wholebrain"],
                               rtol=1e-15, atol=0)  # fmt: skip


@pytest.mark.parametrize("run", ["hmc", "nohmc"])
def test_tissue_tacs_have_vessels_and_wholebrain(runs, run):
    """The tissue segmentation is a partition into GM, WM, CSF and vessels (the
    phantom template has no vessel label, so that label is empty: a morph row of 0 and no
    TAC column, named in the coverage warnings), and the tissue TAC table ends with the
    whole-brain TAC, the same numbers as label-wholebrain_desc-preproc_tacs.tsv."""
    out = runs[run]
    dseg = np.asanyarray(nib.load(out / f"{ANAT}dseg.nii.gz").dataobj)
    brain = np.asanyarray(nib.load(out / f"{ANAT}desc-brain_mask.nii.gz").dataobj) > 0
    assert set(np.unique(dseg[~brain])) <= {0}
    assert set(np.unique(dseg)) <= {0, 1, 2, 3, 4}
    lut = _tsv(out / f"{ANAT}desc-preproc_seg-tissue_dseg.tsv")
    assert [(r["index"], r["name"]) for r in lut] == [
        ("1", "GM"), ("2", "WM"), ("3", "CSF"), ("4", "vessels")]  # fmt: skip
    morph = {r["name"]: r for r in _tsv(out / f"{ANAT}desc-preproc_seg-tissue_morph.tsv")}
    assert list(morph) == ["GM", "WM", "CSF", "vessels", "wholebrain"]
    assert float(morph["vessels"]["volume-mm3"]) == 0.0
    tac = pd.read_csv(out / f"{PET}desc-preproc_seg-tissue_tacs.tsv", sep="\t")
    assert list(tac.columns) == ["frame_start", "frame_end", "GM", "WM", "CSF", "wholebrain"]
    whole = pd.read_csv(out / f"{PET}label-wholebrain_desc-preproc_tacs.tsv", sep="\t")
    np.testing.assert_array_equal(tac["wholebrain"], whole["wholebrain"])  # one computation
    coverage = {r["name"]: r for r in _tsv(out / f"{PET}desc-preproc_seg-tissue_coverage.tsv")}
    mask_pet = np.asanyarray(nib.load(out / f"{PET}desc-brain_mask.nii.gz").dataobj) > 0
    assert int(coverage["wholebrain"]["n-voxels-pet"]) == int(mask_pet.sum())
    sidecar = json.loads((out / f"{PET}desc-preproc_seg-tissue_tacs.json").read_text())
    assert any("absent from the T1w-space atlas: vessels" in w for w in sidecar["Warnings"])
    assert not any("look-up table" in w for w in sidecar["Warnings"])  # wholebrain is known


@pytest.mark.parametrize("run", ["hmc", "nohmc"])
def test_logs_warnings_timings_and_citation(runs, run):
    out = runs[run]
    log = json.loads((out / "sub-01/ses-01/log/warnings.json").read_text())
    assert log["partial"] is False and log["crash_files"] == []
    warnings = log["warnings"]
    assert all(set(w) == {"stage", "message"} for w in warnings)
    assert not any(w["stage"] == "brain_extraction" for w in warnings), warnings
    assert any(w["stage"] == "coverage" and "tiny" in w["message"] for w in warnings)
    timings = json.loads((out / "sub-01/ses-01/log/timings.json").read_text())
    assert timings["partial"] is False
    stages = timings["stages"]
    assert any(s.endswith(".hmc_wf") for s in stages) and "anat_wf.anat_preproc_wf" in stages
    assert all(v["nodes"] > 0 for v in stages.values())
    assert "monkeybiz" in (out / "logs/CITATION.md").read_text()
    assert "@article{nmt2," in (out / "logs/CITATION.bib").read_text()
    desc = json.loads((out / "dataset_description.json").read_text())
    assert desc["GeneratedBy"][0]["Name"] == "monkeybiz"
    seg = json.loads((out / f"{ANAT}dseg.json").read_text())
    assert seg["SegmentationMethod"] in ("atropos", "template-prior")


QC_STAGES = {
    "inputs",  # The T1w age
    "anat_wf.anat_preproc_wf",
    "anat_wf.refmasks_wf",
    *(f"pet_ses_01_trc_18FSYNTH_wf.{s}" for s in (
        "hmc_wf", "petref_wf", "ct_coreg_wf", "pet_coreg_wf", "atlases_to_pet_wf",
        "frame_anomaly", "ref_tacs_wf")),  # Late-frame checks, roughness
}  # fmt: skip


@pytest.mark.parametrize("run", ["hmc", "nohmc"])
def test_qc_json_reaches_the_output(runs, run):
    qc = json.loads((runs[run] / "sub-01/ses-01/log/qc.json").read_text())
    # The head-drift measurement runs with HMC off only
    stages = QC_STAGES | ({"pet_ses_01_trc_18FSYNTH_wf.motion_check_wf"} if run == "nohmc"
                          else set())  # fmt: skip
    assert set(qc) == stages, set(qc) ^ stages
    anat = qc["anat_wf.anat_preproc_wf"]
    assert {"brain_volume", "jacobian", "segmentation"} <= set(anat)
    # The phantom template is the phantom itself, so the brain
    # extraction's quick registration is close to the identity in scale (a doubled
    # anatomy is about 1.26 per axis, outside species...brain_extraction.scale_range)
    bv = anat["brain_volume"]
    print(f"brain-extraction scale factors ({run}):", bv["quick_registration_scale_factors"])
    assert bv["quick_registration_scale_range"] == [0.8, 1.25]
    assert bv["quick_registration_scale_within_range"] is True
    assert all(abs(f - 1) < 0.05 for f in bv["quick_registration_scale_factors"])
    assert anat["segmentation"]["segmentation_method"] in ("atropos", "template-prior")
    pet = "pet_ses_01_trc_18FSYNTH_wf"
    ct = qc[f"{pet}.ct_coreg_wf"]
    # The phantom moves in frames 5 to 12 (up to about 3 mm and 3 degrees), so neither
    # the time-weighted average nor the HMC template sits exactly at the CT pose: the
    # 'assert' check may fall back to the registration (observed 1.8 to 2.1 mm and 2.4
    # to 2.5 degrees against the 2 mm / 2 degree tolerance). Either way it is consistent
    # and says so once.
    print(f"ct_qc ({run}):", {k: ct[k] for k in list(ct)[:5]})
    assert ct["mode_requested"] == "assert"
    assert ct["assertion_passed"] is (ct["mode_used"] == "identity")
    assert ct["header_residual_mm"] >= 0 and ct["header_residual_deg"] >= 0
    log = json.loads((runs[run] / "sub-01/ses-01/log/warnings.json").read_text())
    ct_warnings = [w for w in log["warnings"] if w["stage"] == "ct"]
    assert len(ct_warnings) == (0 if ct["assertion_passed"] else 1), ct_warnings
    assert 0 < qc[f"{pet}.pet_coreg_wf"]["dice_ct_skull_interior_t1w_mask"] <= 1
    assert qc[f"{pet}.hmc_wf"]["hmc_applied"] is (run == "hmc")
    assert qc[f"{pet}.atlases_to_pet_wf"]["phantom"]["n_flagged"] >= 1  # tiny


#: Largest error of the refined brain mask's volume against the phantom brain (labels 1
#: to 5, 26.5 mL), as a fraction of it.
MAX_BRAIN_VOLUME_ERROR = 0.05


def test_brain_mask_refinement_with_ct(runs, synthetic_bids):
    """The synthetic phantom has a CT with a skull: the tissue refinement and the CT clip
    both run, the final mask is within a few percent of the phantom brain and no further
    from it than the warped template mask, and the CT is registered to the T1w once (in
    the anatomical stage; the PET stage writes that same transform)."""
    out = runs["nohmc"]
    truth = SyntheticTruth.from_json(synthetic_bids / "truth.json")
    brain_ml = sum(truth.volumes_mm3[c] for c in ("csf", "gm", "wm", "striatum", "tiny")) / 1e3
    qc = json.loads((out / "sub-01/ses-01/log/qc.json").read_text())
    bm = qc["anat_wf.anat_preproc_wf"]["brainmask"]
    keys = ("template_mask_ml", "refined_ml", "clipped_ml", "brain_mask_ml",
            "brain_mask_removed_frac", "tissue_applied", "ct_applied")  # fmt: skip
    print("brain mask refinement:", {k: bm[k] for k in keys}, "truth", brain_ml)
    assert bm["tissue_applied"] is True and bm["ct_applied"] is True
    assert bm["ct_record"]["ct_file"] == "sub-01_ses-01_ct.nii.gz"
    final_error = abs(bm["brain_mask_ml"] - brain_ml) / brain_ml
    template_error = abs(bm["template_mask_ml"] - brain_ml) / brain_ml
    assert final_error < MAX_BRAIN_VOLUME_ERROR, (bm["brain_mask_ml"], brain_ml)
    assert final_error <= template_error + 0.01, (final_error, template_error)
    for name in ("brain", "template"):
        img = nib.load(out / f"{ANAT}desc-{name}_mask.nii.gz")
        ml = np.count_nonzero(np.asanyarray(img.dataobj)) * np.prod(img.header.get_zooms()[:3])
        assert ml / 1e3 == pytest.approx(bm["brain_mask_ml" if name == "brain"
                                            else "template_mask_ml"])  # fmt: skip
    meta = json.loads((out / f"{ANAT}desc-brain_mask.json").read_text())
    assert meta["BrainMaskRefinement"]["CTClipApplied"] is True
    # The HMC run (OPTIONS) with --t1w-orientation auto: the orientation check ran first;
    # the synthetic species' min_margin is above the phantom's margin, so it is
    # ambiguous: header kept, one warning, recorded everywhere.
    opt = runs["hmc"]
    opt_qc = json.loads((opt / "sub-01/ses-01/log/qc.json").read_text())
    opt_bm = opt_qc["anat_wf.anat_preproc_wf"]["brainmask"]
    orientation = opt_bm["orientation_check"]
    assert orientation["decision"] == "ambiguous" and len(orientation["starts"]) == 24
    log = json.loads((opt / "sub-01/ses-01/log/warnings.json").read_text())
    assert [w["stage"] for w in log["warnings"]].count("orientation") == 1
    for name in ("desc-preproc_T1w", "desc-brain_mask", "dseg"):
        sidecar = json.loads((opt / f"{ANAT}{name}.json").read_text())
        assert sidecar["T1wOrientation"]["Decision"] == "ambiguous", name
        assert sidecar["T1wOrientation"]["AppliedRotation"] is None
    # --ct-starts rotated: the anatomical CT to T1w registration ran from the translation
    # and the rotated starts; its choice is recorded with the registration check.
    start = opt_bm["ct_registration_check"]["start"]
    assert len(start["metric"]) == 1 + len(CFG.settings.ct.t1w_start_rotations_deg)
    assert start["chosen"] in range(len(start["metric"]))
    # in both runs the PET stage reused the anatomical transform: no start of its own
    for q in (qc, opt_qc):
        assert q["pet_ses_01_trc_18FSYNTH_wf.ct_coreg_wf"]["ct_to_t1w_start"] is None
    assert "bids:raw:sub-01/ses-01/ct/sub-01_ses-01_ct.nii.gz" in meta["Sources"]
    assert f"bids::{ANAT}desc-template_mask.nii.gz" in meta["Sources"]
    tpl_meta = json.loads((out / f"{ANAT}desc-template_mask.json").read_text())
    assert "before the brain-mask refinement" in tpl_meta["Description"]
    # one CT to T1w registration: the anatomical stage's, written by the PET stage
    work = out.parent / "work"
    regs = [p for p in work.rglob("ct2t1w_registration") if p.is_dir()]
    assert regs and all("brain_extraction_wf" in str(p) for p in regs), regs
    (anat_xfm,) = [p for p in work.rglob("from-ct_to-T1w_mode-image_xfm.txt")
                   if "brain_extraction_wf" in str(p)]  # fmt: skip
    assert (out / f"{PET}from-ct_to-T1w_mode-image_xfm.txt").read_text() == anat_xfm.read_text()
    assert (out / "sub-01" / "figures" / "sub-01_desc-brainmasksummary_T1w.html").is_file()


def test_default_run_skips_the_options(runs):
    """The defaults: the T1w header is trusted (no check, no orientation warning), the CT
    to T1w registration runs from the translation start only, and the petref is the
    whole-scan time-weighted average."""
    out = runs["nohmc"]
    qc = json.loads((out / "sub-01/ses-01/log/qc.json").read_text())
    bm = qc["anat_wf.anat_preproc_wf"]["brainmask"]
    assert bm["orientation_check"]["decision"] == "not checked"
    log = json.loads((out / "sub-01/ses-01/log/warnings.json").read_text())
    assert not [w for w in log["warnings"] if w["stage"] == "orientation"]
    sidecar = json.loads((out / f"{ANAT}desc-brain_mask.json").read_text())
    assert sidecar["T1wOrientation"]["Check"] == "header"
    assert sidecar["T1wOrientation"]["Decision"] == "not checked"
    start = bm["ct_registration_check"]["start"]
    assert len(start["metric"]) == 1 and start["chosen"] == 0
    petref = json.loads((out / f"{PET}desc-hmc_petref.json").read_text())
    assert petref["PetrefStrategy"] == "twa" and "PetrefWindowMin" not in petref
    opt = json.loads((runs["hmc"] / f"{PET}desc-hmc_petref.json").read_text())
    assert opt["PetrefStrategy"] == "twa-window" and opt["PetrefWindowMin"] == [0, 5]


@pytest.mark.parametrize("run", ["hmc", "nohmc"])
def test_pet_brain_mask_is_the_warped_t1w_mask(runs, run):
    out = runs[run]
    anat = nib.load(out / f"{ANAT}desc-brain_mask.nii.gz")
    pet = nib.load(out / f"{PET}desc-brain_mask.nii.gz")
    anat_mm3 = np.count_nonzero(np.asanyarray(anat.dataobj)) * np.prod(anat.header.get_zooms()[:3])
    n_pet = np.count_nonzero(np.asanyarray(pet.dataobj))
    expected = anat_mm3 / np.prod(pet.header.get_zooms()[:3])
    print(f"PET-space brain mask: {n_pet} voxels, T1w mask / PET voxel {expected:.0f}")
    assert abs(n_pet - expected) / expected < 0.05
    ref = nib.load(out / f"{PET}desc-hmc_petref.nii.gz")
    np.testing.assert_allclose(pet.affine, ref.affine, atol=1e-4)  # on the petref grid


def test_same_files_with_and_without_hmc(runs):
    def files(out):
        return {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}

    skip = ("/log/", "logs/", "figures/")
    hmc, nohmc = (
        {f for f in files(runs[r]) if not any(s in f for s in skip)} for r in ("hmc", "nohmc")
    )
    assert hmc == nohmc, (sorted(hmc - nohmc), sorted(nohmc - hmc))


def test_motion_columns(runs):
    off = pd.read_csv(runs["nohmc"] / f"{PET}desc-confounds_timeseries.tsv", sep="\t",
                      na_values="n/a")  # fmt: skip
    assert np.nanmax(np.abs(off[list(MOTION)].to_numpy())) < 1e-6
    assert np.nanmax(np.abs(off["framewise_displacement"].to_numpy())) < 1e-6
    on = pd.read_csv(runs["hmc"] / f"{PET}desc-confounds_timeseries.tsv", sep="\t",
                     na_values="n/a")  # fmt: skip
    assert np.nanmax(np.abs(on[list(MOTION)].to_numpy())) > 0.1  # the phantom moves


REPORT_SECTIONS = [
    "Summary", "Anatomical", "Head motion", "Coregistration", "Atlases in PET space",
    "Time-activity curves", "Diagnostics", "Methods", "Errors",
]  # fmt: skip


def _check_report(out: Path, sections=REPORT_SECTIONS) -> str:
    """``sub-01.html`` has every section, and every figure it references exists."""
    import re

    text = (out / "sub-01.html").read_text()
    for section in sections:
        assert f'<h1 class="sub-report-title pt-5 ps-4">{section}</h1>' in text, section
    refs = re.findall(r'(?:data|src)="\./([^"]+)"', text)
    assert refs
    missing = [r for r in refs if not (out / r).is_file()]
    assert not missing, missing
    assert not re.search(r"\{(subject|space|run_uuid|out_dir)\}", text)
    assert "Could not find metadata" not in text
    return text


@pytest.mark.parametrize("run", ["hmc", "nohmc"])
def test_subject_report(runs, run):
    out = runs[run]
    sections = REPORT_SECTIONS if run == "hmc" else [s for s in REPORT_SECTIONS
                                                      if s != "Head motion"]  # fmt: skip
    text = _check_report(out, sections)
    assert ('<h1 class="sub-report-title pt-5 ps-4">Head motion</h1>' in text) is (run == "hmc")
    figures = {p.name for p in (out / "sub-01" / "figures").iterdir()}
    stem = "sub-01_ses-01_trc-18FSYNTH_"
    expected = {
        "sub-01_desc-brain_mask.svg", "sub-01_dseg.svg", "sub-01_space-NMT31Sym_T1w.svg",
        "sub-01_desc-summary_T1w.html", "sub-01_desc-diagnostics_T1w.html",
        f"{stem}desc-coreg_pet.svg", f"{stem}desc-ct_pet.svg",
        f"{stem}desc-ref_pet.svg", f"{stem}desc-coverage_pet.html",
        *(f"{stem}desc-{d}_seg-{a}_pet.svg" for d in ("atlasrois", "tacs") for a in ATLASES),
    }  # fmt: skip
    motion = {f"{stem}desc-hmc_pet.svg",  # PETPrep's MotionPlot
              f"{stem}desc-motion_pet.svg", f"{stem}desc-hmcsummary_pet.html"}
    if run == "hmc":
        expected |= motion
        assert "Estimated rigid parameters per frame" in text  # the collapsed table
    else:  # HMC off: no Head motion section, one line in the Summary
        assert not motion & figures, sorted(motion & figures)
        assert "Head motion correction was not applied" in text
    assert expected <= figures, sorted(expected - figures)
    assert "region tiny" in text  # a warning with its stage, in the summary
    assert "--species" in text  # the command line
    assert ("Head motion correction was applied" in text) is (run == "hmc")
    assert "anat_wf.anat_preproc_wf" in text  # per-stage wall time
    # The coregistration and atlas panels name the reference image, and the TAC
    # panel is an interactive <object> (a <title> per curve, one hover script).
    reference = {"hmc": "time-weighted average, 0 to 5 min",  # OPTIONS: twa-window
                 "nohmc": "time-weighted average of the whole scan"}[run]
    assert text.count(f"PET reference: {reference}") == 2
    tacs = out / "sub-01" / "figures" / f"{stem}desc-tacs_seg-phantom_pet.svg"
    assert f'type="image/svg+xml" data="./sub-01/figures/{tacs.name}"' in text
    svg = tacs.read_text()
    assert svg.count("<script") == 1 and svg.count("<title>") == svg.count('class="tac"') > 1
    # The ROI panels flicker on hover to the T1w on the PET grid, contours fixed.
    assert "hover to see the ROIs over the T1w" in text
    for name in [*(f"{stem}desc-atlasrois_seg-{a}_pet.svg" for a in ATLASES),
                 f"{stem}desc-ref_pet.svg"]:  # fmt: skip
        svg = (out / "sub-01" / "figures" / name).read_text()
        assert "data-monkeybiz-placeholder" not in svg, name
        under, rest = svg.split('class="foreground-svg"')
        assert "<!-- T1w -->" in under and "<!-- PET -->" in rest, name
        assert f'type="image/svg+xml" data="./sub-01/figures/{name}"' in text, name


def test_crash_writes_partial_logs(synthetic_bids, tmp_path):
    """A real crash in one PET stage (an unreadable CT): exit 1, crash file printed,
    partial warnings.json and timings.json with the anatomy that did finish.
    """
    import shutil

    bids = shutil.copytree(synthetic_bids, tmp_path / "bids")
    (ct,) = bids.glob("sub-01/ses-01/ct/*_ct.nii.gz")
    ct.write_bytes(b"not a NIfTI image")  # non-empty, so the plan uses it
    home = _phantom_home(bids, tmp_path / "templateflow")
    out = tmp_path / "out"
    proc = _monkeybiz(bids, out, tmp_path / "work", home, returncode=1)

    (run_dir,) = (out / "sub-01" / "log").iterdir()  # per-subject crashdump_dir
    crashes = sorted(run_dir.glob("crash-*.txt"))
    assert crashes and any("squeeze_ct" in c.name for c in crashes), crashes
    for crash in crashes:
        assert f"Crash file: {crash}" in proc.stderr

    log = json.loads((out / "sub-01/ses-01/log/warnings.json").read_text())
    assert log["partial"] is True
    assert log["crash_files"] == [str(c) for c in crashes]
    assert not any(w["stage"] == "brain_extraction" for w in log["warnings"]), log["warnings"]
    assert any(w["stage"] == "inputs" for w in log["warnings"]), log["warnings"]  # kept
    timings = json.loads((out / "sub-01/ses-01/log/timings.json").read_text())
    assert timings["partial"] is True and timings["crash_files"] == log["crash_files"]
    qc = json.loads((out / "sub-01/ses-01/log/qc.json").read_text())
    assert "anat_wf.anat_preproc_wf" in qc  # the anatomy finished
    assert "brain_volume" in qc["anat_wf.anat_preproc_wf"]
    assert "pet_ses_01_trc_18FSYNTH_wf.ct_coreg_wf" not in qc  # the CT stage crashed
    anat = timings["stages"]["anat_wf.anat_preproc_wf"]
    assert anat["nodes"] > 0 and anat["wall_s"] > 0
    assert "pet_ses_01_trc_18FSYNTH_wf.ct_coreg_wf" in timings["stages"]

    # The report is written after the crash, and --reports-only rebuilds it. The crash
    # stops the PET branch before coregistration: no atlases on the PET grid, no TACs.
    # HMC is off (the default): no Head motion section either.
    crashed = [s for s in REPORT_SECTIONS if s not in ("Head motion", "Atlases in PET space",
                                                       "Time-activity curves")]
    text = _check_report(out, crashed)
    assert "This run did not finish" in text and str(crashes[0]) in text
    assert "One or more execution steps failed" in text  # PETPrep's Errors section
    (out / "sub-01.html").unlink()
    _monkeybiz(bids, out, tmp_path / "work", home, "--reports-only")
    text = _check_report(out, crashed)
    assert str(crashes[0]) in text
