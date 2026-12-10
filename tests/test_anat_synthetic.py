"""End-to-end runs of the anatomical workflow on the synthetic T1w (slow; needs ANTs).

The synthetic head is a set of nested ellipsoids, not a macaque, so the real NMT31Sym
template cannot register to it meaningfully: its brain mask spills onto skull and scalp
and its volume varies from run to run (38 and 59 mL observed against a 26.5 mL phantom
brain; Dice about 0.6 in the 59 mL run). Two runs are therefore made:

* ``phantom template``: a test-only TemplateFlow home whose ``tpl-NMT31Sym`` files are
  made from the phantom itself (the synthetic T1w and its truth labels written on an
  axis-aligned grid, so the registration still has a rotation and shift to recover). The
  undilated brain mask must then match the truth brain, the brain is about 26 mL (below the
  cynomolgus range) so the brain-volume warning must be raised and the brain extraction
  retried from one translated start (``retry_offsets_mm`` ``[[0, 0, 25]]``, one retry keeps
  the run short) and called failed, a failure-level warning by construction (whichever
  start was kept must still land on the phantom brain), and a second run with
  ``use_atropos=False`` must take and record the template-prior fallback, whose dseg
  must agree with the phantom truth tissue (this checks the std2anat direction end to
  end).
* ``NMT31Sym``: the real pinned template, asserting only that the workflow completes,
  writes every output with a non-empty brain mask and that the QC files agree with the
  warnings list.
* ``rotated header``: the phantom made asymmetric (a cut-off neck and a bright face,
  ``tests/test_orientation.py::asymmetric_t1w``; the nested ellipsoids alone are
  nearly symmetric under 180 degree rotations, yet the orientation check resolves the
  plain phantom with the default margin, and the phantom-template run holds it ambiguous
  only through :data:`PHANTOM_AMBIGUOUS_MIN_MARGIN`) and a phantom template made from it;
  a copy whose
  header is rotated by 90 degrees must be detected and corrected, and its brain mask
  must match the unrotated run's.

Both runs set ``ANTS_RANDOM_SEED`` so the ANTs sampling is reproducible.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import load_config
from monkeybiz.workflows.anat.base import OUTPUT_FIELDS as ALL_OUTPUT_FIELDS
from monkeybiz.workflows.anat.base import init_anat_preproc_wf

#: The outputs without a CT (ct2t1w_xfm exists only with the brain-mask clip's CT).
OUTPUT_FIELDS = [f for f in ALL_OUTPUT_FIELDS if f != "ct2t1w_xfm"]

pytestmark = pytest.mark.slow

#: The orientation check is an option (--t1w-orientation auto); these runs exercise it
#: (the default, header, skips it and is run end to end by the synthetic e2e test).
CFG = load_config("cynomolgus").with_overrides(**{"settings.t1w_orientation": "auto"})
#: An orientation-check ``min_margin`` above every margin the phantom gives against its
#: own template (0.08 by full-domain MI), for the runs that pin the ambiguous path.
PHANTOM_AMBIGUOUS_MIN_MARGIN = 1.0
N_PROCS = min(os.cpu_count() or 1, 16)
OMP_NTHREADS = min(N_PROCS, 8)

# Phantom truth labels (tests/make_synthetic.py COMPARTMENTS) to NMT v2 tissue dseg values
# (1 CSF, 2 cortical GM, 3 subcortical GM, 4 WM): csf, gm, wm, striatum, tiny.
PHANTOM_TO_NMT_TISSUE = {1: 1, 2: 2, 3: 4, 4: 3, 5: 2}
PHANTOM_BRAIN_LABELS = list(PHANTOM_TO_NMT_TISSUE)
# The same phantom labels as subject tissue classes (luts/tissue.tsv: 1 GM, 2 WM, 3 CSF).
PHANTOM_TO_SUBJECT_TISSUE = {1: 3, 2: 1, 3: 2, 4: 1, 5: 1}
# Minimum agreement of the --no-atropos (template-prior) dseg with the phantom truth
# tissue inside the truth brain. Observed: 0.92 with std2anat; warping the priors with
# anat2std instead (the wrong direction) gives 0.73.
MIN_TISSUE_AGREEMENT = 0.85
ANTS_SEED = "20260926"


def _synthetic_t1w(bids: Path) -> tuple[Path, Path]:
    t1w = next(bids.glob("sub-01/ses-01/anat/*_T1w.nii.gz"))
    truth = next(bids.glob("truth/*_space-T1w_dseg.nii.gz"))
    return t1w, truth


def _phantom_templateflow(bids: Path, home: Path, t1w_file: Path | None = None) -> Path:
    """Write tpl-NMT31Sym files made from the phantom (or ``t1w_file``, the phantom with
    other intensities) on an axis-aligned grid."""
    tpl = CFG.species.template
    phantom_t1w, truth_file = _synthetic_t1w(bids)
    t1w_file = t1w_file or phantom_t1w
    t1w = nib.load(t1w_file)
    labels = np.asanyarray(nib.load(truth_file).dataobj).astype(np.int16)
    data = t1w.get_fdata(dtype=np.float32)
    # Same voxel size and grid centre, no obliquity: the template world is the subject
    # world rotated about the grid centre.
    zooms = np.array(t1w.header.get_zooms()[:3])
    centre_vox = (np.array(data.shape) - 1) / 2
    centre_world = t1w.affine[:3, :3] @ centre_vox + t1w.affine[:3, 3]
    affine = np.diag([*zooms, 1.0])
    affine[:3, 3] = centre_world - zooms * centre_vox

    brain = np.isin(labels, PHANTOM_BRAIN_LABELS)
    tissue = np.zeros(labels.shape, dtype=np.uint8)
    for phantom_label, nmt_value in PHANTOM_TO_NMT_TISSUE.items():
        tissue[labels == phantom_label] = nmt_value
    images = {
        tpl.t1w: data,
        tpl.t1w_brain: data * brain,
        tpl.brain_mask: brain.astype(np.uint8),
        tpl.tissue_priors.dseg: tissue,
    }
    out = home / f"tpl-{tpl.id}"
    out.mkdir(parents=True)
    for res in {tpl.registration_res_index, tpl.atlas_res_index}:
        for stem, array in images.items():
            img = nib.Nifti1Image(array, affine)
            img.to_filename(out / f"tpl-{tpl.id}_res-{res}_{stem}.nii.gz")
    return home


def _run(anat_wf, t1w: Path, base_dir: Path) -> SimpleNamespace:
    """Run ``anat_wf`` and return its outputnode fields (identity nodes leave the graph)."""
    wf = pe.Workflow(name="test_wf", base_dir=str(base_dir))
    wf.config["execution"]["crashdump_dir"] = str(base_dir)
    collect = pe.Node(niu.Merge(len(OUTPUT_FIELDS), no_flatten=True), name="collect")
    wf.connect(
        [
            (
                anat_wf,
                collect,
                [(f"outputnode.{f}", f"in{i + 1}") for i, f in enumerate(OUTPUT_FIELDS)],
            )
        ]
    )
    anat_wf.inputs.inputnode.t1w = str(t1w)
    graph = wf.run(plugin="MultiProc", plugin_args={"n_procs": N_PROCS})
    (node,) = [n for n in graph.nodes() if n.name == "collect"]
    return SimpleNamespace(**dict(zip(OUTPUT_FIELDS, node.result.outputs.out, strict=True)))


def _check_outputs(outputs) -> dict[str, dict]:
    """Every output exists; returns the QC JSONs keyed by file name."""
    assert isinstance(outputs.mask_meta, dict) and "BrainMaskRefinement" in outputs.mask_meta
    for field in OUTPUT_FIELDS:
        if field in ("mask_meta", "ct_xfm_meta", "orientation_meta"):  # sidecar fields
            continue
        value = getattr(outputs, field)
        paths = value if isinstance(value, list) else [value]
        assert paths, f"{field} is empty"
        for path in paths:
            assert Path(path).is_file() and Path(path).stat().st_size > 0, (field, path)
    assert len(outputs.probseg) == 3
    assert len(outputs.qc_json) == 5
    mask = np.asanyarray(nib.load(outputs.brain_mask).dataobj) > 0
    assert mask.any(), "brain mask is empty"
    return {Path(p).name: json.loads(Path(p).read_text()) for p in outputs.qc_json}


def test_anat_wf_on_phantom_template(synthetic_bids, tmp_path, monkeypatch):
    t1w, truth_file = _synthetic_t1w(synthetic_bids)
    home = _phantom_templateflow(synthetic_bids, tmp_path / "templateflow")
    monkeypatch.setenv("TEMPLATEFLOW_HOME", str(home))
    monkeypatch.setenv("ANTS_RANDOM_SEED", ANTS_SEED)

    # one retry (from the crop centre 25 mm superior) keeps the run short; the
    # orientation check's margin on the phantom (0.077 by full-domain MI: the identity) is
    # held below min_margin, so the check is ambiguous and the head-pose search starts
    # from the centre of mass, the path this test pins
    cfg = CFG.with_overrides(**{
        "species.normalisation.brain_extraction.initialisation.retry_offsets_mm": [[0, 0, 25]],
        "species.orientation_check.min_margin": PHANTOM_AMBIGUOUS_MIN_MARGIN,
    })  # fmt: skip
    wf = init_anat_preproc_wf(cfg, use_atropos=True, omp_nthreads=OMP_NTHREADS)
    outputs = _run(wf, t1w, tmp_path / "work")
    qc = _check_outputs(outputs)

    # The (undilated) template brain mask lands on the phantom brain, and the tissue
    # refinement (no CT here) keeps it there.
    truth = np.isin(np.asanyarray(nib.load(truth_file).dataobj), PHANTOM_BRAIN_LABELS)
    for path in (outputs.template_mask, outputs.brain_mask):
        mask = np.asanyarray(nib.load(path).dataobj) > 0
        dice = 2 * np.count_nonzero(mask & truth) / (mask.sum() + truth.sum())
        print(f"{Path(path).name}: {mask.sum()} voxels, Dice with the truth {dice:.3f}")
        assert dice > 0.85, dice
        assert np.count_nonzero(truth & ~mask) / truth.sum() < 0.02
    refinement = qc["brainmask_qc.json"]
    assert refinement["tissue_applied"] is True and refinement["ct"] is None
    assert refinement["brain_mask_removed_frac"] < 0.1
    assert refinement["brain_mask_ml"] == pytest.approx(
        np.count_nonzero(np.asanyarray(nib.load(outputs.brain_mask).dataobj)) / 1000.0
    )

    # About 26 mL of phantom brain is below the cynomolgus range: the warped template mask
    # is out of range, so the brain extraction is retried from the head registration's
    # affine (the head registration gave a mask) and from the one offset and, still out
    # of range, called failed (a failure-level warning by construction).
    volume = qc["brain_volume_qc.json"]
    start = volume["initialisation_search"]["start"]
    retry = start["retry"]
    print("brain-extraction retry:", json.dumps(retry, indent=1))
    print("kept start full-domain MI:", volume["initialisation_search"]["full_domain_mi"])
    assert [c["start"] for c in retry["candidates"]] == [
        "centre of mass", "head registration", "centre of mass"] and retry["reasons"]
    assert all(c["error"] is None for c in retry["candidates"])
    # the head-registration start runs no search, so it has no full-domain score
    assert [c["full_domain_mi"] is None for c in retry["candidates"]] == [False, True, False]
    assert all(isinstance(c["masked_mi"], float) for c in retry["candidates"])
    assert retry["masked_mi"] == retry["candidates"][0]["masked_mi"]
    assert volume["kept_masked_mi"] == retry["candidates"][retry["chosen"]]["masked_mi"]
    assert volume["brain_extraction_failed"] is True
    assert volume["template_mask_within_range"] is False
    # The quick registration to the phantom-made template stays within the scale range.
    # Its affine is not the identity scale: within the fixed mask (the phantom brain
    # dilated by the cynomolgus 3 mm, which on this 64 mm phantom reaches the thin scalp
    # ring and the background) the affine shrinks the template (determinant 0.76 measured
    # with the seeded, single-threaded run, largest factor 0.93; 3 mm on 4 threads gave
    # 0.771, so the dilation, not the thread count, moved it from 0.60 at 5 mm; 1.00
    # unmasked, 1.05 undilated, 1.00 at 10 mm) and SyN restores the mask (the Dice
    # above). On the real T1w images of the development record (F15) the mask
    # shrinks the affine of the unaffected animals only slightly (unmasked / masked
    # determinant 0.97 to 1.08, median 1.03).
    print("brain-extraction scale factors:", volume["quick_registration_scale_factors"])
    assert volume["quick_registration_scale_within_range"] is True
    affine = volume["quick_registration_affine"]
    assert volume["fixed_mask_dilation_mm"] == CFG.species.normalisation.brain_extraction \
        .fixed_mask_dilation_mm  # fmt: skip
    assert affine["det"] == pytest.approx(0.76, abs=0.05)
    # the head-versus-brain check, whose registration ran from the first start, has no
    # ratio exactly when a retry start won (which start wins rests on a small MI margin)
    ratio = volume.get("head_brain_det_ratio")
    assert (ratio is None) is bool(retry["retry_won"])
    if retry["retry_won"]:
        assert volume["head_brain_check"] == "skipped: a retry start won"
    assert volume["within_range"] is False
    assert volume["brain_volume_ml"] < CFG.species.brain_volume_ml_range[0]
    warnings = json.loads(Path(outputs.warnings_json).read_text())
    assert any(w["stage"] == "brain_extraction" for w in warnings)
    assert all(set(w) == {"stage", "message"} for w in warnings)
    from monkeybiz.workflows.anat.brainmask import BRAIN_EXTRACTION_FAILED

    assert len([w for w in warnings if w["message"].startswith(BRAIN_EXTRACTION_FAILED)]) == 1
    # The orientation check, ambiguous by the margin above, keeps the header and warns.
    orientation = refinement["orientation_check"]
    assert orientation["decision"] == "ambiguous" and orientation["applied"] is False
    assert [w for w in warnings if w["stage"] == "orientation"]
    assert nib.load(outputs.t1w_preproc).affine == pytest.approx(nib.load(t1w).affine)
    assert outputs.orientation_meta["T1wOrientation"]["AppliedRotation"] is None

    assert qc["segmentation_qc.json"]["segmentation_method"] in {"atropos", "template-prior"}
    # The normalisation carries the template brain mask onto the phantom brain.
    assert qc["template_mask_qc.json"]["template_mask_dice"] > 0.9
    assert qc["template_mask_qc.json"]["within_range"] is True
    jac = qc["jacobian_qc.json"]
    assert 0 < jac["jacobian_min"] <= jac["jacobian_max"]
    assert "frac_outside_0.5_2" in jac

    # --no-atropos: same working directory, so only the segmentation nodes rerun.
    wf = init_anat_preproc_wf(cfg, use_atropos=False, omp_nthreads=OMP_NTHREADS)
    outputs = _run(wf, t1w, tmp_path / "work")
    seg = _check_outputs(outputs)["segmentation_qc.json"]
    assert seg["segmentation_method"] == "template-prior"
    assert "--no-atropos" in seg["fallback_reason"]
    assert seg["atropos_gm_fraction"] is None
    labels = np.asanyarray(nib.load(outputs.dseg).dataobj)
    assert set(np.unique(labels)) <= {0, 1, 2, 3} and (labels > 0).any()

    # The template-prior dseg matches the phantom tissue: checks the std2anat direction
    # end to end (priors built in template space, warped to the T1w grid).
    truth_labels = np.asanyarray(nib.load(truth_file).dataobj)
    expected = np.zeros_like(labels)
    for phantom_label, tissue in PHANTOM_TO_SUBJECT_TISSUE.items():
        expected[truth_labels == phantom_label] = tissue
    agreement = np.mean(labels[truth] == expected[truth])
    dice = {
        c: 2
        * np.count_nonzero((labels == c) & (expected == c))
        / (np.count_nonzero(labels == c) + np.count_nonzero(expected == c))
        for c in (1, 2, 3)
    }
    print(f"template-prior tissue agreement {agreement:.3f}, Dice per class {dice}")
    assert agreement > MIN_TISSUE_AGREEMENT, (agreement, dice)


def test_anat_wf_on_nmt_template(synthetic_bids, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTS_RANDOM_SEED", ANTS_SEED)
    from monkeybiz.utils.templates import template_path

    tpl = CFG.species.template
    try:
        template_path(CFG, tpl.t1w, tpl.registration_res_index)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    t1w, _ = _synthetic_t1w(synthetic_bids)
    wf = init_anat_preproc_wf(CFG, use_atropos=True, omp_nthreads=OMP_NTHREADS)
    outputs = _run(wf, t1w, tmp_path / "work")
    qc = _check_outputs(outputs)
    warnings = json.loads(Path(outputs.warnings_json).read_text())
    # the symmetric phantom against the macaque template: the orientation check must not
    # rotate its header (ambiguous or confirmed, never a confident rotation)
    assert qc["brainmask_qc.json"]["orientation_check"]["decision"] != "rotated"
    # the volume warning only (a scale-factor warning of the same stage also occurs with
    # the real template on the phantom: 0.795 on one axis in one run)
    volume_warned = any(w["stage"] == "brain_extraction"
                        and w["message"].startswith("Brain mask volume")
                        for w in warnings)  # fmt: skip
    assert volume_warned is (not qc["brain_volume_qc.json"]["within_range"])


def test_anat_wf_corrects_a_rotated_header(synthetic_bids, tmp_path, monkeypatch):
    from tests.test_orientation import R_TRUE, asymmetric_t1w, rotated_copy

    phantom, truth_file = _synthetic_t1w(synthetic_bids)
    (tmp_path / "rot").mkdir()
    t1w = asymmetric_t1w(phantom, truth_file, tmp_path / phantom.name)
    rotated = rotated_copy(t1w, tmp_path / "rot" / phantom.name)
    home = _phantom_templateflow(synthetic_bids, tmp_path / "templateflow", t1w)
    monkeypatch.setenv("TEMPLATEFLOW_HOME", str(home))
    monkeypatch.setenv("ANTS_RANDOM_SEED", ANTS_SEED)

    results = {}
    for label, path in (("unrotated", t1w), ("rotated", rotated)):
        wf = init_anat_preproc_wf(CFG, use_atropos=True, omp_nthreads=OMP_NTHREADS)
        outputs = _run(wf, path, tmp_path / f"work_{label}")
        qc = _check_outputs(outputs)
        warnings = json.loads(Path(outputs.warnings_json).read_text())
        results[label] = (outputs, qc["brainmask_qc.json"]["orientation_check"], warnings)

    outputs, orientation, warnings = results["unrotated"]
    assert orientation["decision"] == "header"
    assert not [w for w in warnings if w["stage"] == "orientation"]
    outputs, orientation, warnings = results["rotated"]
    assert orientation["decision"] == "rotated"
    assert orientation["rotation"] == R_TRUE.astype(int).tolist()
    assert len([w for w in warnings if w["stage"] == "orientation"]) == 1
    assert outputs.orientation_meta["T1wOrientation"]["AppliedRotation"] == orientation[
        "rotation"]
    # every T1w-space output of the rotated run is in the unrotated T1w space
    unrotated = results["unrotated"][0]
    for field in ("t1w_preproc", "brain_mask", "dseg"):
        a, b = nib.load(getattr(outputs, field)), nib.load(getattr(unrotated, field))
        assert a.affine == pytest.approx(b.affine, abs=1e-4), field
    masks = [np.asanyarray(nib.load(o.brain_mask).dataobj) > 0 for o in (outputs, unrotated)]
    dice = 2 * np.count_nonzero(masks[0] & masks[1]) / (masks[0].sum() + masks[1].sum())
    print(f"brain mask, rotated-header run against the unrotated run: Dice {dice:.4f}")
    assert dice > 0.98, dice


#: Brain extraction outputs read by :func:`_run_brain_extraction`.
BEX_FIELDS = ["template_mask", "brain_mask", "qc_json"]


def _run_brain_extraction(bex_wf, t1w: Path, base_dir: Path) -> SimpleNamespace:
    """Run the brain extraction workflow alone and return :data:`BEX_FIELDS`."""
    wf = pe.Workflow(name="bex_test_wf", base_dir=str(base_dir))
    wf.config["execution"]["crashdump_dir"] = str(base_dir)
    collect = pe.Node(niu.Merge(len(BEX_FIELDS), no_flatten=True), name="collect")
    wf.connect([(bex_wf, collect,
                 [(f"outputnode.{f}", f"in{i + 1}") for i, f in enumerate(BEX_FIELDS)])])
    bex_wf.inputs.inputnode.t1w = str(t1w)
    graph = wf.run(plugin="MultiProc", plugin_args={"n_procs": N_PROCS})
    (node,) = [n for n in graph.nodes() if n.name == "collect"]
    return SimpleNamespace(**dict(zip(BEX_FIELDS, node.result.outputs.out, strict=True)))


def test_brain_extraction_retries_from_the_head_registration(
        synthetic_bids, tmp_path, monkeypatch):
    """A head/brain Dice minimum above any real overlap (0.999) forces the Dice retry on
    a correct subject (the phantom against its own template, its brain made plausible by
    a species range around it): the retry fires for the Dice alone, the head-registration
    start runs second (no search), every start carries a masked MI, the start kept lies
    in the range and the final brain mask is within 2 mL of the unforced run's. One crop
    offset (an empty ``retry_offsets_mm`` disables the retry) keeps the run short."""
    from monkeybiz.workflows.anat.brainmask import init_brain_extraction_wf

    t1w, _ = _synthetic_t1w(synthetic_bids)
    home = _phantom_templateflow(synthetic_bids, tmp_path / "templateflow")
    monkeypatch.setenv("TEMPLATEFLOW_HOME", str(home))
    monkeypatch.setenv("ANTS_RANDOM_SEED", ANTS_SEED)
    base = {
        "species.brain_volume_ml_range": [15, 45],  # the phantom brain, about 26 mL
        "species.normalisation.brain_extraction.initialisation.retry_offsets_mm": [[0, 0, 25]],
        "species.orientation_check.min_margin": PHANTOM_AMBIGUOUS_MIN_MARGIN,
    }
    work = tmp_path / "work"

    def run(min_dice):
        cfg = CFG.with_overrides(**base, **(
            {"species.normalisation.brain_extraction.min_head_brain_dice": min_dice}
            if min_dice is not None else {}))  # fmt: skip
        out = _run_brain_extraction(
            init_brain_extraction_wf(cfg, omp_nthreads=OMP_NTHREADS), t1w, work)
        brain = nib.load(out.brain_mask)
        ml = np.count_nonzero(np.asanyarray(brain.dataobj)) * float(
            np.prod(brain.header.get_zooms()[:3])) / 1000.0
        return json.loads(Path(out.qc_json).read_text()), ml

    forced, forced_ml = run(0.999)
    unforced, unforced_ml = run(None)
    retry = forced["initialisation_search"]["start"]["retry"]
    print("forced retry:", json.dumps(retry, indent=1))
    print(f"final brain mask: forced {forced_ml:.2f} mL, unforced {unforced_ml:.2f} mL")
    (reason,) = retry["reasons"]
    assert reason.startswith("the head and brain registrations disagree"), reason
    assert retry["min_head_brain_dice"] == pytest.approx(0.999)
    assert isinstance(retry["head_brain_dice"], float) and retry["head_brain_dice"] < 0.999
    starts = [c["start"] for c in retry["candidates"]]
    assert starts[:2] == ["centre of mass", "head registration"] and len(starts) == 3
    assert all(c["error"] is None for c in retry["candidates"])
    assert all(isinstance(c["masked_mi"], float) for c in retry["candidates"])
    assert retry["candidates"][1]["full_domain_mi"] is None
    # the head start kept (lowest masked MI; single-threaded, so the same on every run):
    # no search transform, the QC still records the start and its retry
    assert retry["chosen"] == 1 and retry["retry_won"] is True
    assert "rotation_xyz_deg" not in forced["initialisation_search"]
    assert forced["initialisation_search"]["start"]["start"] == "head registration"
    assert forced["template_mask_within_range"] is True
    assert forced["head_brain_dice"] == pytest.approx(retry["head_brain_dice"])
    assert isinstance(forced["kept_masked_mi"], float)
    # the unforced run: the default minimum, no retry, the same QC keys for the Dice
    unforced_retry = unforced["initialisation_search"]["start"]["retry"]
    assert unforced_retry["reasons"] == [] and unforced_retry["candidates"] == []
    assert unforced["head_brain_dice"] == pytest.approx(retry["head_brain_dice"])
    assert abs(forced_ml - unforced_ml) < 2.0
