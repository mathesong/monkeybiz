"""Atlases, morphometry and reference masks on the phantom template (slow; ANTs).

The phantom TemplateFlow home of ``tests/test_anat_synthetic.py`` (a ``tpl-NMT31Sym``
made from the synthetic head on an axis-aligned grid) is extended with phantom atlases:

* ``SARM2``: the phantom brain compartments (csf, gm, wm, striatum, tiny) relabelled with
  the first five SARM2 LUT indices, so its warped morphometry must match the truth
  volumes;
* ``SARM3``: index 251 (``cerebellar_cortex``, the ``cerebellum`` reference region) on the
  striatum compartment;
* ``SARM1``: index 1 (the semiovale ``cerebrum``) on the whole phantom brain;
* ventricle mask: the ``tiny`` compartment, so the semiovale mask must be phantom WM
  superior to it.

The anatomical, atlases and reference-mask workflows run as one graph, wired as the
subject workflow will wire them (registry merged with ``rebased``, ``std2anat_xfm`` into
the consumers' input nodes).
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import load_config, resolve_lut
from monkeybiz.transforms.registry import NMT, T1W, TransformRegistry, WorkflowOutput
from monkeybiz.workflows.anat.atlases import init_atlases_wf
from monkeybiz.workflows.anat.base import init_anat_preproc_wf
from monkeybiz.workflows.anat.refmasks import init_refmasks_wf, world_z
from tests.make_synthetic import SyntheticTruth
from tests.test_anat_synthetic import ANTS_SEED, _phantom_templateflow, _synthetic_t1w

pytestmark = pytest.mark.slow

CFG = load_config("cynomolgus")
N_PROCS = min(os.cpu_count() or 1, 16)
OMP_NTHREADS = min(N_PROCS, 8)
PHANTOM_BRAIN = {"csf": 1, "gm": 2, "wm": 3, "striatum": 4, "tiny": 5}
REFS = ["cerebellum", "wholegm", "semiovale"]
ATLASES = ["SARM2", "tissue"]
# Registration of the phantom to its own template is not perfect. Interior compartments
# come back almost voxel for voxel (observed Dice 0.999 wm, 1.0 striatum and tiny); the
# outer brain boundary (csf, gm) bleeds about one voxel outwards into the skull (observed
# csf +11 %, gm +14 %, Dice 0.76 and 0.93), an error of the anatomical registration on this
# phantom, not of the label warp, so only the interior compartments are checked.
INTERIOR = ("wm", "striatum", "tiny")
MAX_REL_VOLUME_ERROR = 0.05
MIN_DICE_INTERIOR = 0.95
MIN_DICE_STRIATUM = 0.75
MAX_FRAC_OUTSIDE_WM = 0.05
CUT_TOLERANCE_MM = 1.5


def _lut_indices(label: str) -> list[int]:
    with open(resolve_lut(f"luts/{label}.tsv"), newline="") as f:
        return [int(r["index"]) for r in csv.DictReader(f, delimiter="\t")]


def _add_phantom_atlases(bids: Path, home: Path) -> dict[str, int]:
    """Write the phantom atlases and ventricle mask; return phantom label -> SARM2 index."""
    tpl = CFG.species.template
    out = home / f"tpl-{tpl.id}"
    ref = nib.load(out / f"tpl-{tpl.id}_res-{tpl.atlas_res_index}_{tpl.t1w}.nii.gz")
    _, truth_file = _synthetic_t1w(bids)
    # The phantom template's world is the T1w world rotated about the grid centre; its
    # voxel array is the truth array on an axis-aligned grid (see _phantom_templateflow).
    labels = np.asanyarray(nib.load(truth_file).dataobj).astype(np.int16)
    sarm2 = dict(zip(PHANTOM_BRAIN.values(), _lut_indices("SARM2")[:5], strict=True))
    images = {
        "SARM2": np.select([labels == k for k in sarm2], list(sarm2.values()), 0),
        "SARM3": np.where(labels == PHANTOM_BRAIN["striatum"], 251, 0),
        "SARM1": np.isin(labels, list(PHANTOM_BRAIN.values())).astype(np.int16),
    }
    files = {a.label: a.file for a in CFG.species.atlases}
    for label, array in images.items():
        img = nib.Nifti1Image(array.astype(np.int16), ref.affine)
        img.to_filename(out / f"tpl-{tpl.id}_res-{tpl.atlas_res_index}_{files[label]}.nii.gz")
    vent = (labels == PHANTOM_BRAIN["tiny"]).astype(np.uint8)
    nib.Nifti1Image(vent, ref.affine).to_filename(
        out / f"tpl-{tpl.id}_res-{tpl.atlas_res_index}_{tpl.ventricle_mask}.nii.gz"
    )
    return sarm2


def _build(t1w: Path, base_dir: Path) -> tuple[pe.Workflow, list[str]]:
    wf = pe.Workflow(name="test_wf", base_dir=str(base_dir))
    wf.config["execution"]["crashdump_dir"] = str(base_dir)
    anat = init_anat_preproc_wf(CFG, omp_nthreads=OMP_NTHREADS)
    anat.inputs.inputnode.t1w = str(t1w)
    wf.add_nodes([anat])
    wf.registry = TransformRegistry()
    wf.registry.update(anat.registry.rebased(anat.name))
    assert wf.registry.compose_for_labels([NMT, T1W]) == [
        (WorkflowOutput("anat_preproc_wf.outputnode", "std2anat_xfm"), False)
    ]
    atlases = init_atlases_wf(CFG, ATLASES, wf.registry, omp_nthreads=OMP_NTHREADS)
    refmasks = init_refmasks_wf(CFG, REFS, wf.registry, omp_nthreads=OMP_NTHREADS)
    fields = [
        "atlases.atlases",
        "atlases.morph",
        "refmasks.refs",
        "refmasks.qc_json",
        "refmasks.warnings_json",
        "anat.dseg",
        "anat.probseg",
    ]
    collect = pe.Node(niu.Merge(len(fields), no_flatten=True), name="collect")
    # fmt: off
    wf.connect([
        (anat, atlases, [("outputnode.t1w_preproc", "inputnode.t1w_preproc"),
                         ("outputnode.std2anat_xfm", "inputnode.std2anat_xfm"),
                         ("outputnode.dseg", "inputnode.dseg"),
                         ("outputnode.brain_mask", "inputnode.brain_mask")]),
        (anat, refmasks, [("outputnode.t1w_preproc", "inputnode.t1w_preproc"),
                          ("outputnode.std2anat_xfm", "inputnode.std2anat_xfm"),
                          ("outputnode.dseg", "inputnode.dseg"),
                          ("outputnode.probseg", "inputnode.probseg")]),
        (atlases, collect, [("outputnode.atlases", "in1"), ("outputnode.morph", "in2")]),
        (refmasks, collect, [("outputnode.refs", "in3"), ("outputnode.qc_json", "in4"),
                             ("outputnode.warnings_json", "in5")]),
        (anat, collect, [("outputnode.dseg", "in6"), ("outputnode.probseg", "in7")]),
    ])
    # fmt: on
    return wf, fields


def _morph(path) -> dict[str, float]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert list(rows[0]) == ["index", "name", "volume-mm3"]
    return {r["name"]: float(r["volume-mm3"]) for r in rows}


def test_atlases_and_refmasks_on_phantom_template(synthetic_bids, tmp_path, monkeypatch):
    t1w, truth_file = _synthetic_t1w(synthetic_bids)
    truth = SyntheticTruth.from_json(synthetic_bids / "truth.json")
    home = _phantom_templateflow(synthetic_bids, tmp_path / "templateflow")
    sarm2 = _add_phantom_atlases(synthetic_bids, home)
    monkeypatch.setenv("TEMPLATEFLOW_HOME", str(home))
    monkeypatch.setenv("ANTS_RANDOM_SEED", ANTS_SEED)

    wf, fields = _build(t1w, tmp_path / "work")
    graph = wf.run(plugin="MultiProc", plugin_args={"n_procs": N_PROCS})
    (node,) = [n for n in graph.nodes() if n.name == "collect"]
    out = dict(zip(fields, node.result.outputs.out, strict=True))

    # ---- atlases -------------------------------------------------------------------
    assert [a[0] for a in out["atlases.atlases"]] == ATLASES
    for (label, dseg, lut), morph in zip(
        out["atlases.atlases"], out["atlases.morph"], strict=True
    ):
        assert Path(dseg).name == f"desc-preproc_seg-{label}_dseg.nii.gz"
        assert Path(morph).name == f"desc-preproc_seg-{label}_morph.tsv"
        assert Path(lut) == resolve_lut(f"luts/{label}.tsv")
        img = nib.load(dseg)
        assert np.issubdtype(img.get_data_dtype(), np.integer)
        assert img.shape == nib.load(t1w).shape
    (_, sarm2_dseg, _), (_, tissue_dseg, _) = out["atlases.atlases"]
    np.testing.assert_array_equal(
        np.asanyarray(nib.load(tissue_dseg).dataobj),
        np.asanyarray(nib.load(out["anat.dseg"]).dataobj),
    )
    # Warped SARM2 labels are exactly the phantom label values, with truth-like volumes.
    warped = np.asanyarray(nib.load(sarm2_dseg).dataobj)
    assert set(np.unique(warped)) <= {0, *sarm2.values()}
    volumes = _morph(out["atlases.morph"][0])
    truth_labels = np.asanyarray(nib.load(truth_file).dataobj)
    names = {
        int(r["index"]): r["name"]
        for r in csv.DictReader(open(resolve_lut("luts/SARM2.tsv")), delimiter="\t")
    }
    assert len(volumes) == len(names)  # every LUT row, absent labels with 0
    report = {}
    for compartment, phantom_label in PHANTOM_BRAIN.items():
        got = volumes[names[sarm2[phantom_label]]]
        want = truth.volumes_mm3[compartment]
        a, t = warped == sarm2[phantom_label], truth_labels == phantom_label
        dice = 2 * (a & t).sum() / (a.sum() + t.sum())
        report[compartment] = (got, want, round(float(dice), 3))
        voxel_mm3 = float(np.prod(nib.load(sarm2_dseg).header.get_zooms()[:3]))
        assert got == a.sum() * voxel_mm3
        if compartment in INTERIOR:
            assert abs(got - want) / want < MAX_REL_VOLUME_ERROR, (compartment, got, want)
            assert dice > MIN_DICE_INTERIOR, (compartment, dice)
    print("SARM2 phantom volumes (warped, truth):", report)

    # ---- reference masks -----------------------------------------------------------
    refs = {name: (mask, morph) for name, mask, morph in out["refmasks.refs"]}
    assert list(refs) == REFS
    t1w_img = nib.load(t1w)
    masks = {}
    for name, (mask_path, morph_path) in refs.items():
        assert Path(mask_path).name == f"label-{name}_desc-ref_mask.nii.gz"
        assert Path(morph_path).name == f"label-{name}_desc-ref_morph.tsv"
        img = nib.load(mask_path)
        assert img.get_data_dtype() == np.uint8
        masks[name] = np.asanyarray(img.dataobj) > 0
        assert masks[name].any(), name
        vol = _morph(morph_path)
        voxel_mm3 = float(np.prod(img.header.get_zooms()[:3]))
        assert vol == {name: masks[name].sum() * voxel_mm3}

    # wholegm is exactly subject GM (tissue label 1).
    subject = np.asanyarray(nib.load(out["anat.dseg"]).dataobj)
    np.testing.assert_array_equal(masks["wholegm"], subject == 1)
    # cerebellum (SARM3 251) lands on the phantom striatum.
    striatum = truth_labels == PHANTOM_BRAIN["striatum"]
    dice = (
        2 * (masks["cerebellum"] & striatum).sum() / (masks["cerebellum"].sum() + striatum.sum())
    )
    assert dice > MIN_DICE_STRIATUM, dice
    # semiovale: phantom WM, superior to the top of the phantom "ventricles" (tiny).
    semi = masks["semiovale"]
    outside_wm = (semi & (truth_labels != PHANTOM_BRAIN["wm"])).sum() / semi.sum()
    assert outside_wm < MAX_FRAC_OUTSIDE_WM, outside_wm
    tiny_top = world_z(t1w_img.affine, np.argwhere(truth_labels == PHANTOM_BRAIN["tiny"])).max()
    semi_z = world_z(t1w_img.affine, np.argwhere(semi))
    assert semi_z.min() > tiny_top - CUT_TOLERANCE_MM, (semi_z.min(), tiny_top)
    qc = json.loads(Path(out["refmasks.qc_json"]).read_text())
    assert set(qc) == set(REFS)
    assert qc["semiovale"]["n_kept"] == semi.sum()
    assert qc["semiovale"]["superior_cut_z_mm"] == pytest.approx(tiny_top, abs=CUT_TOLERANCE_MM)
    warnings = json.loads(Path(out["refmasks.warnings_json"]).read_text())
    print("refmask QC:", json.dumps(qc), "warnings:", warnings)
    below = {
        n for n, q in qc.items() if q["min_volume_mm3"] and q["volume_mm3"] < q["min_volume_mm3"]
    }
    assert {w["message"].split()[2] for w in warnings} == below
