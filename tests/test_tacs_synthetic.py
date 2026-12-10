"""Atlases into PET space, coverage and TACs on the synthetic dataset (slow; needs ANTs).

The phantom is written without motion and in Bq/mL (``make_synthetic(...,
motion=False, units="Bq/mL")``), so the end-to-end units conversion is exercised: the
truth TACs are in kBq/mL, the image is 1000 times larger.

What runs: :func:`init_atlases_to_pet_wf`, :func:`init_tacs_wf` and
:func:`init_ref_tacs_wf` in one Nipype graph. What is given instead of computed by the
earlier stages:

* the T1w-space atlas is the truth label image ``truth/*_space-T1w_dseg`` (labels at T1w
  voxel centres) passed as the ``tissue`` atlas with a LUT of the phantom compartments,
  and its ``morph.tsv`` is :func:`compute_morph` on it;
* the reference region ``wholegm`` is the truth ``gm`` label, the T1w brain mask the
  truth brain (labels 1 to 5);
* ``Transform(T1W -> PETREF)`` is the exact ``pet_to_t1w_true`` written as an ITK file
  (in the registry convention the file of ``Transform(T1W, PETREF)`` maps petref points to
  T1w points, which is ``pet_to_t1w_true`` in LPS), so any error in the direction of the
  hop shows up as label disagreement with the truth PET-grid labels;
* ``desc-preproc_pet`` is the raw PET (with HMC off PETPrep's ``ResampleSeries`` returns
  it up to spline round-off; no motion here) and the petref its frame mean.

Checks: the warped labels agree with the truth labels at PET voxel centres (so the
direction of the hop is right); PETPrep's ``resample_pet`` is a copy; the coverage table
flags ``tiny``; TAC columns are LUT names; the sidecars say kBq/mL (flat and nested).

TAC accuracy. The target is TACs within 10 percent of the truth TACs on frames
longer than 60 s. The truth TACs are the pure compartment concentrations, but the
phantom PET is blurred by a 2 mm FWHM PSF on 1.5 mm voxels and its shells are 2 to 4 mm
thick, so the mean over any label is pulled towards its neighbours by 10 to 100 percent
(gm -11 to -13, wm +9 to +10, csf +14 to +106, striatum -25 to -28 percent, measured):
partial volume, which no mean-over-label extraction can remove. The test therefore
compares each TAC with the partial-volume-aware expectation, the noiseless phantom image
rebuilt here exactly as :func:`make_synthetic` builds it (supersampled fractions, PSF),
in kBq/mL, averaged over the same PET-grid label: every compartment with at least
``settings.min_pet_voxels`` voxels must agree within 10 percent and within four standard
errors of the noise (``variance = noise_variance_scale * value / duration`` per voxel),
which checks the extraction and the Bq/mL to kBq/mL scaling. Because the expectation
is averaged over the same warped label, it says nothing about where the label lands;
``test_labels_land_on_truth`` checks that. The errors against the raw truth are
printed for the report.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from nipype.pipeline import engine as pe
from scipy import ndimage

from monkeybiz.conf import load_config
from monkeybiz.transforms.convert import matrix_to_itk_affine, ras_to_lps
from monkeybiz.workflows.anat.morph import compute_morph
from monkeybiz.workflows.pet.atlases_to_pet import init_atlases_to_pet_wf
from monkeybiz.workflows.pet.coreg import coreg_registry
from monkeybiz.workflows.pet.tacs import init_ref_tacs_wf, init_tacs_wf
from tests import make_synthetic as syn

pytestmark = pytest.mark.slow

CFG = load_config("cynomolgus")
N_PROCS = min(os.cpu_count() or 1, 8)
REF = "wholegm"
GM_LABEL = 2
BRAIN_LABELS = (1, 2, 3, 4, 5)
LONG_FRAME_S = 60.0  # frames longer than this are compared with the truth
RTOL = 0.10  # relative error allowed against the partial-volume-aware expectation
Z_MAX = 4.0  # and in standard errors of the noise
MIN_LABEL_AGREEMENT = 0.9  # fraction of truth PET-grid voxels per label with the same label


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("tacs_synthetic")
    bids = root / "bids"
    truth = syn.make_synthetic(bids, seed=0, motion=False, units="Bq/mL")
    inputs = root / "inputs"
    inputs.mkdir()

    names = {lab["label"]: lab["name"] for lab in truth.labels}
    lut = inputs / "phantom_lut.tsv"
    lut.write_text(
        "index\tname\tabbreviation\n"
        + "".join(f"{i}\t{n}\t{n}\n" for i, n in sorted(names.items()) if i)
    )
    t1w_dseg = bids / truth.files["t1w_dseg"]
    dseg_img = nib.load(t1w_dseg)
    labels = np.asanyarray(dseg_img.dataobj)
    gm = inputs / "label-wholegm_desc-ref_mask.nii.gz"
    nib.Nifti1Image((labels == GM_LABEL).astype(np.uint8), dseg_img.affine).to_filename(gm)
    brain = inputs / "desc-brain_mask.nii.gz"
    nib.Nifti1Image(np.isin(labels, BRAIN_LABELS).astype(np.uint8), dseg_img.affine).to_filename(
        brain
    )
    morph = compute_morph(str(t1w_dseg), str(lut), str(inputs / "morph.tsv"))
    gm_lut = inputs / "wholegm_lut.tsv"
    gm_lut.write_text(f"index\tname\n1\t{REF}\n")
    gm_morph = compute_morph(str(gm), str(gm_lut), str(inputs / "gm_morph.tsv"))

    xfm = inputs / "from-T1w_to-petref_mode-image_xfm.txt"
    matrix_to_itk_affine(ras_to_lps(truth.pet_to_t1w_true), xfm)
    pet = bids / truth.files["pet"]
    pet_img = nib.load(pet)
    petref = inputs / "petref.nii.gz"
    nib.Nifti1Image(pet_img.get_fdata().mean(-1).astype(np.float32), pet_img.affine).to_filename(
        petref
    )
    metadata = json.loads((bids / truth.files["pet_json"]).read_text())

    a2p = init_atlases_to_pet_wf(
        CFG, ["tissue"], [REF], coreg_registry("outputnode", "fwd", "inv"), omp_nthreads=1
    )
    a2p.inputs.inputnode.petref = str(petref)
    a2p.inputs.inputnode.t1w2petref_xfm = str(xfm)
    a2p.inputs.inputnode.atlases = [("tissue", str(t1w_dseg), str(lut))]
    a2p.inputs.inputnode.morph = [morph]
    a2p.inputs.inputnode.refs = [(REF, str(gm), gm_morph)]
    a2p.inputs.inputnode.t1w_dseg = str(t1w_dseg)
    a2p.inputs.inputnode.t1w_mask = str(brain)
    tacs = init_tacs_wf(CFG, ["tissue"])
    ref_tacs = init_ref_tacs_wf(CFG, [REF])
    for sub in (tacs, ref_tacs):
        sub.inputs.inputnode.pet = str(pet)
        sub.inputs.inputnode.metadata = metadata
        sub.inputs.inputnode.body_weight = syn.WEIGHT_KG
    wf = pe.Workflow(name="tacs_synthetic", base_dir=str(root / "work"))
    # fmt: off
    wf.connect([
        (a2p, tacs, [("outputnode.atlases", "inputnode.atlases")]),
        (a2p, ref_tacs, [("outputnode.refs", "inputnode.refs")]),
    ])
    # fmt: on
    start = time.perf_counter()
    graph = wf.run(plugin="MultiProc", plugin_args={"n_procs": N_PROCS})
    wall = time.perf_counter() - start
    nodes = {n.fullname: n for n in graph.nodes()}

    def out(name):
        return nodes[f"tacs_synthetic.{name}"].result.outputs

    return {
        "truth": truth,
        "bids": bids,
        "wall_s": wall,
        "coverage": out("atlases_to_pet_wf.coverage"),
        "tacs": out("tacs_wf.merge_tacs").out,
        "tacs_json": out("tacs_wf.merge_tacs_json").out,
        "ref_tacs": out("ref_tacs_wf.merge_tacs").out,
        "ref_tacs_json": out("ref_tacs_wf.merge_tacs_json").out,
        "resample_pet": out("tacs_wf.pet_tacs_tissue_wf.resample_pet").resampled_pet,
        "names": names,
        "noiseless": _noiseless_frames(truth),
    }


def _noiseless_frames(truth) -> np.ndarray:
    """The phantom PET before motion and noise, as :func:`make_synthetic` builds it (kBq/mL)."""
    affine = syn._pet_affine()
    sub = syn.label_at(syn._voxel_world(affine, syn.PET_SHAPE, syn.PET_SUPERSAMPLE))
    fractions = np.stack([(sub == lab).mean(-1) for lab in syn.LABEL_ORDER])
    sigma = syn.PET_PSF_FWHM_MM / (2 * np.sqrt(2 * np.log(2))) / syn.PET_VOXEL_MM
    blurred = np.stack([ndimage.gaussian_filter(f, sigma, mode="constant") for f in fractions])
    names = {lab["label"]: lab["name"] for lab in truth.labels}
    tacs = np.stack([truth.tacs_kbq_per_ml[names[lab]] for lab in syn.LABEL_ORDER])
    return np.einsum("lf,lxyz->xyzf", tacs, blurred)


def test_wall_time_reported(run, record_property):
    record_property("wall_s", run["wall_s"])
    print(f"\nTAC workflows wall time: {run['wall_s']:.1f} s")


def test_labels_land_on_truth(run):
    truth = run["truth"]
    ((label, dseg, _, _, _),) = run["coverage"].atlases
    warped = np.asanyarray(nib.load(dseg).dataobj)
    true = np.asanyarray(nib.load(run["bids"] / truth.files["pet_dseg"]).dataobj)
    assert warped.shape == true.shape
    np.testing.assert_allclose(nib.load(dseg).affine, truth.affines["pet"], atol=1e-4)
    # The always-warped tissue segmentation is the same truth dseg here.
    tissue = np.asanyarray(nib.load(run["coverage"].tissue_dseg).dataobj)
    np.testing.assert_array_equal(tissue, warped)
    for lab, name in run["names"].items():
        if lab == 0 or name == "tiny":
            continue
        agreement = np.mean(warped[true == lab] == lab)
        print(f"{name}: {agreement:.3f} of truth PET voxels carry the label")
        assert agreement >= MIN_LABEL_AGREEMENT, name


def test_pet_resampling_is_a_copy(run):
    # The dseg shares the PET's grid, so PETPrep's resample_pet did not interpolate.
    pet = nib.load(run["bids"] / run["truth"].files["pet"])
    copy = nib.load(run["resample_pet"])
    np.testing.assert_array_equal(copy.get_fdata(), pet.get_fdata())


def test_coverage_flags_tiny(run):
    ((_, _, _, cov_tsv, cov_json),) = run["coverage"].atlases
    cov = pd.read_csv(cov_tsv, sep="\t").set_index("name")
    print("\n" + cov.to_string())
    warnings = json.loads(Path(cov_json).read_text())["Warnings"]
    assert any("region tiny " in w for w in warnings)
    for name in ("gm", "wm", "csf", "scalp"):
        assert cov.loc[name, "coverage-frac"] == pytest.approx(1.0, abs=0.1), name
        assert not any(f"region {name} " in w for w in warnings)


def _check_units(tsv, js):
    sidecar = json.loads(Path(js).read_text())
    assert sidecar["Units"] == "kBq/mL"
    assert sidecar["radioactivity"] == {"Units": "kBq/mL"}
    assert sidecar["body_weight"] == pytest.approx(syn.WEIGHT_KG)
    assert sidecar["InjectedRadioactivity"] == syn.INJECTED_RADIOACTIVITY_MBQ
    assert sidecar["InjectedRadioactivityUnits"] == "MBq"
    assert sidecar["TemplateRevision"] == CFG.species.template.revision
    return sidecar


def test_tacs_match_truth(run):
    truth = run["truth"]
    (tsv,), (js,) = run["tacs"], run["tacs_json"]
    sidecar = _check_units(tsv, js)
    assert sidecar["Atlas"] == "tissue" and sidecar["AtlasLevel"] is None
    assert any("tiny" in w for w in sidecar["Warnings"])
    df = pd.read_csv(tsv, sep="\t")
    region_cols = list(df.columns[2:])
    lut_names = [n for lab, n in sorted(run["names"].items()) if lab]
    assert set(region_cols) <= set(lut_names)
    assert set(lut_names) - set(region_cols) <= {"tiny"}  # tiny may vanish on the PET grid

    durs = np.array(truth.frame_durations)
    long = durs > LONG_FRAME_S
    ((_, dseg, _, _, _),) = run["coverage"].atlases
    labels = np.asanyarray(nib.load(dseg).dataobj)
    print(f"\nrelative error per compartment on frames longer than {LONG_FRAME_S:g} s")
    results = {}
    for lab, name in sorted(run["names"].items()):
        if name not in region_cols:
            continue
        got = df[name].to_numpy()
        mask = labels == lab
        rel_truth, rel, z = _errors(got, np.asarray(truth.tacs_kbq_per_ml[name]), mask, run)
        print(
            f"{name:>10} ({mask.sum()} voxels): vs truth "
            f"{np.array2string(rel_truth[long], precision=3)}; vs PV-aware "
            f"{np.array2string(rel[long], precision=4)} "
            f"({np.array2string(z[long], precision=2)} SE)"
        )
        results[name] = (rel[long], z[long], int(mask.sum()))
    checked = [n for n, (_, _, nvox) in results.items() if nvox >= CFG.settings.min_pet_voxels]
    assert {"csf", "gm", "wm", "striatum", "skull", "scalp"} <= set(checked)
    for name in checked:
        rel, z, _ = results[name]
        np.testing.assert_array_less(np.abs(rel), RTOL, err_msg=name)
        np.testing.assert_array_less(np.abs(z), Z_MAX, err_msg=name)


def _errors(got, true, mask, run):
    """Relative error against the truth and against the PV-aware expectation, and z."""
    durs = np.array(run["truth"].frame_durations)
    expected = run["noiseless"][mask].mean(0)
    se = np.sqrt(syn.NOISE_VARIANCE_SCALE * expected / durs / mask.sum())
    return (got - true) / true, (got - expected) / expected, (got - expected) / se


def test_ref_tac_matches_gm(run):
    truth = run["truth"]
    (tsv,), (js,) = run["ref_tacs"], run["ref_tacs_json"]
    assert Path(tsv).name == f"label-{REF}_desc-preproc_tacs.tsv"
    sidecar = _check_units(tsv, js)
    assert sidecar["Atlas"] == "tissue"
    df = pd.read_csv(tsv, sep="\t")
    assert list(df.columns) == ["frame_start", "frame_end", REF]
    long = np.array(truth.frame_durations) > LONG_FRAME_S
    (mask_file,) = [m for _, m, _, _ in run["coverage"].refs]
    mask = np.asanyarray(nib.load(mask_file).dataobj) > 0
    true = np.asarray(truth.tacs_kbq_per_ml["gm"])
    rel_truth, rel, z = _errors(df[REF].to_numpy(), true, mask, run)
    print(
        f"\n{REF} ({mask.sum()} voxels): vs gm truth "
        f"{np.array2string(rel_truth[long], precision=3)}"
        f"; vs PV-aware {np.array2string(rel[long], precision=4)}"
        f" ({np.array2string(z[long], precision=2)} SE)"
    )
    np.testing.assert_array_less(np.abs(rel[long]), RTOL)
    np.testing.assert_array_less(np.abs(z[long]), Z_MAX)
