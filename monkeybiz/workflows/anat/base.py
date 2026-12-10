"""Anatomical preprocessing: N4, brain extraction, normalisation to NMT31Sym, segmentation.

.. autofunction:: init_anat_preproc_wf

Sub-workflows: :func:`~monkeybiz.workflows.anat.brainmask.init_brain_extraction_wf`,
:func:`~monkeybiz.workflows.anat.normalisation.init_normalisation_wf` and
:func:`~monkeybiz.workflows.anat.segmentation.init_segmentation_wf`. Every number comes
from the species definition (``species.normalisation``, ``species.brain_volume_ml_range``,
``species.gm_fraction_range``, ``species.template``). With ``settings.t1w_orientation:
auto`` (an option), before N4 the brain extraction checks the T1w header's orientation
labels against the template
(:mod:`monkeybiz.workflows.anat.orientation`, ``species.orientation_check``,
``settings.t1w_orientation``); when it corrects them, every step after it reads a
working-directory copy of the T1w with the corrected header.

Transform registry
------------------
The workflow carries a :class:`~monkeybiz.transforms.registry.TransformRegistry` as
``wf.registry`` with the two composite transforms of the T1w to template registration
(moving T1w, fixed template): ``Transform(src=T1W, dst=NMT)`` and
``Transform(src=NMT, dst=T1W)``, both ``nonlinear``, ``itk``, ``label_safe``. The files do
not exist when the graph is built, so their paths are graph-time references,
``WorkflowOutput("outputnode", "anat2std_xfm")`` and
``WorkflowOutput("outputnode", "std2anat_xfm")``. Following the relativity rule of
:mod:`monkeybiz.transforms.registry`, ``"outputnode"`` is relative to this workflow; a
parent merges ``wf.registry.rebased(wf.name)`` (node ``"anat_preproc_wf.outputnode"``)
and connects a composed chain with :func:`monkeybiz.transforms.nipype.connect_chain`.

The brain-extraction quick registration (template head to T1w, the outputs of
``brain_extraction_wf.quick_reg``: the first start's ``template_reg`` or a retry's) only
carries the template brain mask (and the
refinement's tissue priors) onto the T1w. Its transform is internal to that workflow and
deliberately not registered: every consumer must use the T1w to template transforms
above.

The CT to T1w registration of the brain-mask clip (``brain_extraction_wf.ct_t1w_wf``,
with a CT) is ``Transform(CT -> T1W)`` in that workflow's own registry, which the clip
uses to carry the CT skull interior onto the T1w. It is not merged into ``wf.registry``:
the ``CT`` space is per session, and the PET workflow of each session registers its own
``Transform(CT -> T1W)`` (for the session of this CT it receives this file,
``outputnode.ct2t1w_xfm``, instead of registering again:
:func:`~monkeybiz.workflows.pet.ct.init_ct_coreg_wf` ``ct2t1w_precomputed``).

Warnings and QC files
---------------------
Warnings are plain JSON files so the reports can read them later. ``warnings.json`` (the
``warnings_json`` output) is a list of ``{"stage": str, "message": str}`` objects, empty
when nothing needs attention; ``stage`` is ``brain_extraction``, ``segmentation`` or
``normalisation`` (a brain-extraction search that ended on its boundary is a
``brain_extraction`` warning), ``brainmask`` (a brain-mask refinement step refused
by its guard, and the advisory of a CT clip that removed much of the mask) or
``orientation`` (the T1w orientation check applied a rotation to the header, or was
ambiguous: :mod:`monkeybiz.workflows.anat.orientation`). Nothing that writes a warning
fails the workflow.

``qc_json`` is a list of five small metric files:

* ``brain_volume_qc.json``: ``brain_volume_ml`` (float), ``brain_volume_ml_range``
  ([min, max]), ``within_range`` (bool), ``initialisation_search`` (where the ``antsAI``
  head-pose search ended, the searched range and a boundary flag:
  :func:`~monkeybiz.workflows.anat.brainmask.search_qc`) and
  ``quick_registration_rotation_deg`` (the head pose relative to the template), and
  the quick and unmasked head registrations' affines with the head-versus-brain check
  (:func:`~monkeybiz.workflows.anat.brainmask.check_brain_volume`).
* ``jacobian_qc.json``: ``jacobian_min``, ``jacobian_max`` (floats),
  ``frac_outside_<min>_<max>`` (float, fraction of template-brain voxels whose SyN
  Jacobian determinant is outside ``jacobian_range``; ``frac_outside_0.5_2`` with the
  bundled species files), ``jacobian_range`` ([min, max]), ``n_voxels`` (int).
* ``segmentation_qc.json``: ``segmentation_method`` (``"atropos"`` or
  ``"template-prior"``), ``gm_fraction`` (GM / (GM + WM + CSF) in the brain mask, of the
  segmentation in use), ``gm_fraction_range`` ([min, max]), ``atropos_gm_fraction``
  (float or null), ``atropos_error`` (str or null), ``fallback_reason`` (str or null).
* ``template_mask_qc.json``: ``template_mask_dice`` (Dice of the template brain mask
  carried onto the T1w by the normalisation with the T1w brain mask),
  ``min_template_mask_dice``, ``within_range`` (bool).
* ``brainmask_qc.json``: the brain-mask refinement, volumes before and after each step,
  the fractions removed, the CT used and the guard decisions, and the T1w orientation
  check (``orientation_check``)
  (:func:`~monkeybiz.workflows.anat.brainmask.brain_mask_qc`).
"""

from __future__ import annotations

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig
from monkeybiz.transforms.registry import (
    NMT,
    T1W,
    Transform,
    TransformRegistry,
    WorkflowOutput,
)
from monkeybiz.workflows.anat.brainmask import init_brain_extraction_wf
from monkeybiz.workflows.anat.normalisation import init_normalisation_wf
from monkeybiz.workflows.anat.segmentation import init_segmentation_wf

OUTPUT_FIELDS = [
    "t1w_preproc",
    "brain_mask",
    "template_mask",
    "mask_meta",
    "ct_xfm_meta",
    "orientation_meta",
    "ct2t1w_xfm",
    "t1w_brain",
    "dseg",
    "probseg",
    "anat2std_xfm",
    "std2anat_xfm",
    "t1w_std",
    "jacobian",
    "qc_json",
    "warnings_json",
]


def init_anat_preproc_wf(
    cfg: MonkeybizConfig,
    *,
    use_atropos: bool = True,
    omp_nthreads: int = 1,
    anat_ct=None,
    no_ct_reason: str = "no CT",
    name: str = "anat_preproc_wf",
) -> pe.Workflow:
    """Build the anatomical preprocessing workflow for one T1w.

    Inputs (``inputnode``):
        t1w: Raw T1w image.

    Outputs (``outputnode``): see ``OUTPUT_FIELDS``; ``probseg`` and ``qc_json`` are
    lists, ``warnings_json`` is one merged ``warnings.json``. ``orientation_meta`` is the
    ``T1wOrientation`` sidecar field of every anatomical derivative
    (:mod:`monkeybiz.workflows.anat.orientation`; ``t1w_preproc`` and everything after it
    carry the corrected header when the check rotated it). ``brain_mask`` is the
    refined mask and ``template_mask`` the warped template mask before the refinement;
    ``mask_meta`` the ``desc-brain_mask`` sidecar fields; ``ct_xfm_meta`` the
    ``from-ct_to-T1w`` transform sidecar fields (the registration check verdict and
    whether the clip was applied; empty without a CT); ``ct2t1w_xfm`` (with
    ``anat_ct`` only) ``Transform(CT -> T1W)`` of the clip's CT
    (:mod:`monkeybiz.workflows.anat.brainmask`).

    Args:
        cfg: Loaded configuration.
        use_atropos: False for ``--no-atropos`` (template-prior segmentation).
        omp_nthreads: Threads for each ANTs call (``--omp-nthreads``).
        anat_ct: The subject's CT for the brain-mask clip
            (:class:`~monkeybiz.utils.bids.AnatCT`), or None.
        no_ct_reason: Without ``anat_ct``, why there is no clip.
        name: Workflow name.

    Returns:
        The workflow, with ``wf.registry`` holding the T1w/template transforms.
    """
    from monkeybiz.utils.boilerplate import anat_desc

    wf = pe.Workflow(name=name)
    wf.__desc__ = anat_desc(cfg, ct=anat_ct is not None, use_atropos=use_atropos,
                            ct_no_pet=anat_ct is not None and anat_ct.pet is None)  # fmt: skip

    inputnode = pe.Node(niu.IdentityInterface(fields=["t1w"]), name="inputnode")
    outputnode = pe.Node(niu.IdentityInterface(fields=OUTPUT_FIELDS), name="outputnode")

    brain_wf = init_brain_extraction_wf(cfg, omp_nthreads=omp_nthreads, anat_ct=anat_ct,
                                        no_ct_reason=no_ct_reason)  # fmt: skip
    norm_wf = init_normalisation_wf(cfg, omp_nthreads=omp_nthreads)
    seg_wf = init_segmentation_wf(cfg, use_atropos=use_atropos, omp_nthreads=omp_nthreads)

    # one QC file per sub-workflow; warnings from brain extraction and segmentation
    merge_qc = pe.Node(niu.Merge(5), name="merge_qc")
    merge_warnings = pe.Node(niu.Merge(5), name="merge_warnings")
    write_warnings = pe.Node(
        niu.Function(function=concat_warnings, input_names=["in_files"], output_names=["out"]),
        name="write_warnings",
    )

    # fmt: off
    wf.connect([
        (inputnode, brain_wf, [("t1w", "inputnode.t1w")]),
        (brain_wf, norm_wf, [("outputnode.t1w_brain", "inputnode.t1w_brain"),
                             ("outputnode.brain_mask", "inputnode.brain_mask"),
                             ("outputnode.t1w_preproc", "inputnode.t1w_preproc"),
                             ("outputnode.init_xfm", "inputnode.init_xfm")]),
        (brain_wf, seg_wf, [("outputnode.t1w_brain", "inputnode.t1w_brain"),
                            ("outputnode.brain_mask", "inputnode.brain_mask")]),
        (norm_wf, seg_wf, [("outputnode.std2anat_xfm", "inputnode.std2anat_xfm")]),
        (brain_wf, merge_qc, [("outputnode.qc_json", "in1")]),
        (norm_wf, merge_qc, [("outputnode.qc_json", "in2")]),
        (seg_wf, merge_qc, [("outputnode.qc_json", "in3")]),
        (norm_wf, merge_qc, [("outputnode.mask_qc_json", "in4")]),
        (brain_wf, merge_qc, [("outputnode.mask_qc_json", "in5")]),
        (brain_wf, merge_warnings, [("outputnode.warnings_json", "in1")]),
        (seg_wf, merge_warnings, [("outputnode.warnings_json", "in2")]),
        (norm_wf, merge_warnings, [("outputnode.warnings_json", "in3")]),
        (brain_wf, merge_warnings, [("outputnode.mask_warnings_json", "in4")]),
        (brain_wf, merge_warnings, [("outputnode.orientation_warnings_json", "in5")]),
        (merge_warnings, write_warnings, [("out", "in_files")]),
        (brain_wf, outputnode, [("outputnode.t1w_preproc", "t1w_preproc"),
                                ("outputnode.brain_mask", "brain_mask"),
                                ("outputnode.template_mask", "template_mask"),
                                ("outputnode.mask_meta", "mask_meta"),
                                ("outputnode.ct_xfm_meta", "ct_xfm_meta"),
                                ("outputnode.orientation_meta", "orientation_meta"),
                                ("outputnode.t1w_brain", "t1w_brain")]),
        (norm_wf, outputnode, [("outputnode.anat2std_xfm", "anat2std_xfm"),
                               ("outputnode.std2anat_xfm", "std2anat_xfm"),
                               ("outputnode.t1w_std", "t1w_std"),
                               ("outputnode.jacobian", "jacobian")]),
        (seg_wf, outputnode, [("outputnode.dseg", "dseg"),
                              ("outputnode.probseg", "probseg")]),
        (merge_qc, outputnode, [("out", "qc_json")]),
        (write_warnings, outputnode, [("out", "warnings_json")]),
    ])
    # fmt: on
    if anat_ct is not None:
        wf.connect(brain_wf, "outputnode.ct2t1w_xfm", outputnode, "ct2t1w_xfm")

    # antsRegistration in normalisation_wf: moving = T1w brain, fixed = template brain.
    moving, fixed = T1W, NMT
    wf.registry = TransformRegistry()
    for src, dst, field in ((moving, fixed, "anat2std_xfm"), (fixed, moving, "std2anat_xfm")):
        wf.registry.add(
            Transform(
                src=src,
                dst=dst,
                path=WorkflowOutput("outputnode", field),
                kind="nonlinear",
                convention="itk",
                invertible=False,
                label_safe=True,
            )
        )
    return wf


def concat_warnings(in_files: list) -> str:
    """Concatenate warnings lists into ``warnings.json`` in the working directory."""
    import json
    import os

    merged = []
    for path in in_files:
        with open(path) as f:
            merged.extend(json.load(f))
    out = os.path.abspath("warnings.json")
    with open(out, "w") as f:
        json.dump(merged, f, indent=2)
    return out
