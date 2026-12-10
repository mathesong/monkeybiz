"""One PET series: HMC to TACs, with every PET derivative sink.

.. autofunction:: init_pet_wf

Stages (child workflows, in dependency order): ``hmc_wf``
(:func:`~monkeybiz.workflows.pet.hmc.init_hmc_wf`), ``pet_native_wf``
(:func:`~monkeybiz.workflows.pet.native.init_native_wf`), ``petref_wf``
(:func:`~monkeybiz.workflows.pet.petref.init_petref_wf`), ``ct_coreg_wf`` when the session
has a usable CT and CT initialisation is on (:mod:`~monkeybiz.workflows.pet.ct`),
``pet_coreg_wf`` (:mod:`~monkeybiz.workflows.pet.coreg`), ``motion_check_wf`` when HMC
is off and the series has two frames or more
(:mod:`~monkeybiz.workflows.pet.motion_check`; nothing is resampled), the T1w brain mask carried
onto the petref grid through the final coregistration (``t1w_mask_tfm``:
``FixHeaderApplyTransforms`` with ``GenericLabel`` interpolation), which is the PET-space
``desc-brain_mask`` and the confounds' brain mask (PETPrep unites it with a mask
thresholded from the PET; monkeybiz derives no mask from PET intensity, see
``docs/deviations-from-petprep.md``), ``wholebrain_tac_wf`` (the whole-brain TAC inside
that mask, :func:`~monkeybiz.workflows.pet.tacs.init_wholebrain_tac_wf`; series of two
frames or more, or any series at ``--level full``) feeding ``frame_anomaly``
(:mod:`~monkeybiz.workflows.pet.frame_anomaly`, two frames or more), ``atlases_to_pet_wf``
(:mod:`~monkeybiz.workflows.pet.atlases_to_pet`), ``tacs_wf`` and ``ref_tacs_wf``
(:mod:`~monkeybiz.workflows.pet.tacs`) and ``confounds_wf``
(:mod:`~monkeybiz.workflows.pet.confounds`, series of three frames or more, as PETPrep).

Transforms. ``wf.registry`` merges the registries of ``hmc_wf``, ``ct_coreg_wf`` and
``pet_coreg_wf``, each rebased on its name. When the session's CT is the one the
anatomical workflow registered for its brain-mask clip (``ct2t1w_from_anat``), the
``Transform(CT -> T1W)`` file arrives through ``inputnode.ct2t1w_xfm`` and
``ct_coreg_wf`` registers it as its own output without registering the images again.
Every transform a child consumes reaches it through its ``inputnode``, connected with
:func:`~monkeybiz.transforms.nipype.connect_transform` from the registry entry of that exact
hop (``PETorig -> PETref`` into the native resampling and the confounds, ``PETref -> CT``
and ``CT -> T1w`` into the coregistration, ``T1w -> PETref`` into ``atlases_to_pet_wf``,
``PETref -> T1w`` into the confounds); the CT skull-interior mask goes from
``ct_coreg_wf`` to the coregistration QC; the T1w brain mask warp is wired with
:func:`~monkeybiz.transforms.nipype.connect_chain` from
``registry.compose_for_labels([T1W, PETREF])``.

``--level`` (PETPrep's semantics, adapted):

* ``minimal``: ``from-orig_to-petref_mode-image_xfm.txt``, ``desc-hmc_petref``,
  ``desc-brain_mask`` (the T1w brain mask on the petref grid),
  ``from-petref_to-T1w_mode-image_xfm.txt``,
  ``space-T1w_desc-coreg_petref`` and, with a CT, ``from-petref_to-ct_mode-image_xfm.txt``
  and ``from-ct_to-T1w_mode-image_xfm.txt``;
* ``resampling``: also ``desc-preproc_pet`` and the labels on the petref grid:
  ``desc-preproc_seg-<atlas>_dseg``, ``label-<ref>_desc-ref_mask``, ``desc-tissue_dseg``;
* ``full``: also ``desc-preproc_seg-<atlas>_coverage.tsv``,
  ``label-<ref>_desc-ref_coverage.tsv``, ``desc-preproc_seg-<atlas>_tacs.tsv``,
  ``label-<ref>_desc-preproc_tacs.tsv``, ``label-wholebrain_desc-preproc_tacs.tsv`` (the
  whole-brain TAC, ``Sources`` the series and ``desc-brain_mask``; also the ``wholebrain``
  column of the ``tissue`` TAC table),
  ``desc-confounds_timeseries.tsv``.

Every sidecar has ``Sources`` (BIDS URIs; derivative files named by the ``bids::`` URI
their sink writes) and ``ConfigFiles``; atlas-derived files add ``Atlas``,
``AtlasLevel``, ``TemplateRevision``, and files derived from the subject segmentation
(the ``tissue`` atlas, ``desc-tissue_dseg``, and reference regions built from the tissue
atlas or the WM probability map) add ``SegmentationMethod``.

Memory. The Python nodes that load the whole dynamic series (the HMC-off and petref
time-weighted averages, PETPrep's ``resample_pet`` and ``tac`` nodes) declare PETPrep's
``estimate_pet_mem_usage(pet_file)["largemem"]``; ``squeeze_ct`` declares the CT size
(:func:`~monkeybiz.workflows.pet.ct.ct_mem_gb`).

QC. Each stage's QC file is copied to ``<run log>/qc/<pet wf>.<stage>.json``
(:func:`~monkeybiz.workflows.base.add_stage_qc`): ``hmc_wf`` (``hmc.json``),
``petref_wf`` (``petref.json``), ``ct_coreg_wf`` (``ct_qc.json``), ``pet_coreg_wf``
(``coreg_qc.json``), ``motion_check_wf`` (``motion_check.json``, HMC off),
``frame_anomaly`` (``frame_anomaly.json``, :mod:`~monkeybiz.workflows.pet.frame_anomaly`),
``atlases_to_pet_wf`` (``coverage_qc.json``) and ``ref_tacs_wf`` (``ref_tacs_qc.json``,
the reference TAC roughness); the session's
``log/qc.json`` merges them (:func:`~monkeybiz.workflows.base.write_session_log`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig
from monkeybiz.interfaces.bids import (
    SinkContext,
    add_sink,
    derivative_uri,
    sidecar_metadata_node,
)
from monkeybiz.transforms.nipype import connect_chain, connect_transform
from monkeybiz.transforms.registry import CT, PETORIG, PETREF, T1W, TransformRegistry

INPUT_FIELDS = [
    "t1w_preproc",
    "t1w_mask",
    "t1w_dseg",
    "t1w_tpms",
    "atlases",
    "morph",
    "refs",
    "seg_meta",
]


def _levels(level: str) -> tuple[bool, bool]:
    from monkeybiz.workflows.base import at_level

    return at_level(level, "resampling"), at_level(level, "full")


def init_pet_wf(
    cfg: MonkeybizConfig,
    pet_run: Any,
    *,
    anat_uris: dict[str, Any],
    ct_file: str | Path | None,
    ctx: SinkContext,
    ct2t1w_from_anat: bool = False,
    atlas_labels: list[str],
    ref_names: list[str],
    warnings_dir: Path | None = None,
    level: str = "full",
    hmc_enabled: bool = False,
    body_weight: float | None = None,
    n_runs: int = 1,
    omp_nthreads: int = 1,
    name: str = "pet_wf",
    subject_meta: dict[str, Any] | None = None,
) -> pe.Workflow:
    """Build the processing of one PET series and its derivative sinks.

    Inputs (``inputnode``): the anatomical outputs of
    :func:`~monkeybiz.workflows.base.init_anat_wf` (``INPUT_FIELDS``). Outputs
    (``outputnode``): ``warnings``, the list of this series' warnings files (the
    per-stage copies in ``warnings_dir`` when given), and ``qc``, the list of its QC
    copies (module docstring; empty without ``warnings_dir``).

    Args:
        cfg: Configuration (settings and the subject's species).
        pet_run: The :class:`~monkeybiz.utils.bids.PetRun` (path, sidecar, session).
        anat_uris: ``bids::`` URIs of the anatomical derivatives (``anat_wf.uris``),
            written into the PET sidecars' ``Sources``.
        ct_file: The session's CT when it initialises the coregistration, else None
            (the caller decides: CT present, ``settings.ct.available``, no
            ``--no-ct-init``).
        ctx: Sink context.
        ct2t1w_from_anat: The anatomical workflow registered ``ct_file`` to the T1w
            already (the CT of its brain-mask clip,
            :func:`~monkeybiz.workflows.base.reuses_anat_ct`): ``inputnode.ct2t1w_xfm``
            receives that ``Transform(CT -> T1W)`` and the CT workflow passes it through
            instead of registering again.
        atlas_labels: ``--seg`` atlases.
        ref_names: ``--ref-mask-name`` regions.
        warnings_dir: Where each stage's ``warnings_json`` is copied as soon as it exists
            (:func:`~monkeybiz.workflows.base.add_stage_warnings`); None keeps the
            work-directory files.
        level: ``--level`` (module docstring).
        hmc_enabled: ``--hmc``.
        body_weight: Body weight (kg) for the TAC sidecars, or None.
        n_runs: PET series of the subject (unused: the methods text says "Each PET run").
        omp_nthreads: Threads per process.
        name: Workflow name (PETPrep's ``pet_<entities>_wf``).
        subject_meta: Sidecar fields of every derivative of this series (such as the
            ``SurrogateAnatomy`` record of a subject with a surrogate T1w); a sink's
            own ``meta`` takes priority.

    Returns:
        The workflow, with ``wf.registry`` (module docstring).
    """
    from niworkflows.interfaces.fixes import FixHeaderApplyTransforms
    from petprep.utils.misc import estimate_pet_mem_usage
    from petprep.workflows.pet.outputs import prepare_timing_parameters

    from monkeybiz.utils.boilerplate import (
        clear_desc,
        coreg_desc,
        ct_t1w_desc,
        hmc_off_desc,
        pet_postdesc,
        pet_section,
        regions_to_pet_desc,
        tacs_desc,
        take_desc,
    )
    from monkeybiz.utils.metadata import TAC_UNITS, frame_times
    from monkeybiz.workflows.anat.atlases import atlas_entries, is_subject_atlas
    from monkeybiz.workflows.anat.refmasks import uses_subject_segmentation
    from monkeybiz.workflows.pet.atlases_to_pet import (
        atlas_metadata,
        init_atlases_to_pet_wf,
        ref_metadata,
    )
    from monkeybiz.workflows.pet.confounds import init_confounds_wf
    from monkeybiz.workflows.pet.coreg import init_pet_coreg_wf, pet_voxel_size_mm
    from monkeybiz.workflows.pet.ct import init_ct_coreg_wf
    from monkeybiz.workflows.pet.hmc import init_hmc_wf
    from monkeybiz.workflows.pet.native import init_native_wf
    from monkeybiz.workflows.pet.petref import init_petref_wf, petref_metadata
    from monkeybiz.workflows.pet.tacs import (
        WHOLEBRAIN_LABEL,
        init_ref_tacs_wf,
        init_tacs_wf,
        init_wholebrain_tac_wf,
    )
    from monkeybiz.workflows.reports import (
        figure_warnings_prefix,
        init_atlas_reports_wf,
        init_coreg_reports_wf,
        init_motion_reports_wf,
        init_tac_reports_wf,
    )

    resampling, full = _levels(level)
    pet_file = Path(pet_run.path)
    metadata = dict(pet_run.sidecar)
    n_frames = frame_times(metadata)[0].size
    refs = list(dict.fromkeys(ref_names))
    labels = [a.label for a in atlas_entries(cfg, atlas_labels)] if atlas_labels else []
    largemem = float(estimate_pet_mem_usage(str(pet_file))[1]["largemem"])

    wf = pe.Workflow(name=name)
    wf.__postdesc__ = pet_postdesc()  # the PET section (__desc__) is composed at the end
    reuse_ct = ct2t1w_from_anat and ct_file is not None
    inputnode = pe.Node(
        niu.IdentityInterface(fields=[*INPUT_FIELDS, *(["ct2t1w_xfm"] if reuse_ct else [])]),
        name="inputnode",
    )
    outputnode = pe.Node(niu.IdentityInterface(fields=["warnings", "qc"]), name="outputnode")

    # ---- fit: HMC, native series, petref, CT, coregistration ------------------------
    hmc = init_hmc_wf(
        cfg, hmc_enabled, pet_file=pet_file, metadata=metadata, omp_nthreads=omp_nthreads
    )
    hmc.inputs.inputnode.pet_file = str(pet_file)
    native = init_native_wf(cfg, pet_file=pet_file, omp_nthreads=omp_nthreads)
    petref = init_petref_wf(
        cfg, hmc_enabled=hmc_enabled and n_frames > 1, metadata=metadata, mem_gb=largemem
    )
    voxel_mm = pet_voxel_size_mm(pet_file)  # from the header, not a setting
    coreg = init_pet_coreg_wf(
        cfg, ct_file is not None, pet_voxel_mm=voxel_mm, omp_nthreads=omp_nthreads
    )
    children = [hmc, native, petref, coreg]
    ct = None
    if ct_file is not None:
        ct = init_ct_coreg_wf(
            cfg, pet_voxel_mm=voxel_mm, ct_file=ct_file, ct2t1w_precomputed=reuse_ct,
            omp_nthreads=omp_nthreads,
        )  # fmt: skip
        children.append(ct)
    wf.add_nodes(children)
    if reuse_ct:
        wf.connect(inputnode, "ct2t1w_xfm", ct, "inputnode.ct2t1w_xfm")

    wf.registry = TransformRegistry()
    for child in (hmc, ct, coreg):
        if child is not None:
            wf.registry.update(child.registry.rebased(child.name))

    connect_transform(wf, wf.registry, PETORIG, PETREF, native, "inputnode.motion_xfm")
    # fmt: off
    wf.connect([
        (hmc, native, [("outputnode.petref", "inputnode.petref")]),
        (hmc, petref, [("outputnode.template", "inputnode.hmc_petref")]),
        (native, petref, [("outputnode.pet_native", "inputnode.pet_native")]),
        (petref, coreg, [("outputnode.petref", "inputnode.petref")]),
        (inputnode, coreg, [("t1w_preproc", "inputnode.t1w_preproc"),
                            ("t1w_mask", "inputnode.t1w_brain_mask")]),
    ])
    # fmt: on
    if ct is not None:
        # fmt: off
        wf.connect([
            (petref, ct, [("outputnode.petref", "inputnode.petref"),
                          ("outputnode.twa", "inputnode.twa")]),
            (inputnode, ct, [("t1w_preproc", "inputnode.t1w_preproc"),
                             ("t1w_mask", "inputnode.t1w_brain_mask")]),
            (ct, coreg, [("outputnode.ct_skull_mask", "inputnode.ct_skull_mask")]),
        ])
        # fmt: on
        connect_transform(wf, wf.registry, PETREF, CT, coreg, "inputnode.petref2ct_xfm")
        connect_transform(wf, wf.registry, CT, T1W, coreg, "inputnode.ct2t1w_xfm")

    # desc-brain_mask: the T1w brain mask on the petref grid (no PET-intensity mask).
    t1w_mask_pet = pe.Node(
        FixHeaderApplyTransforms(interpolation="GenericLabel", dimension=3),
        name="t1w_mask_tfm",
    )
    connect_chain(wf, wf.registry.compose_for_labels([T1W, PETREF]), t1w_mask_pet)
    # fmt: off
    wf.connect([
        (inputnode, t1w_mask_pet, [("t1w_mask", "input_image")]),
        (petref, t1w_mask_pet, [("outputnode.petref", "reference_image")]),
    ])
    # fmt: on

    warnings = [
        (hmc, "outputnode.warnings_json"),
        (petref, "outputnode.warnings_json"),
        (coreg, "outputnode.warnings_json"),
    ]
    qc = [
        (hmc, "outputnode.hmc_json"),
        (petref, "outputnode.petref_json"),
        (coreg, "outputnode.qc_json"),
    ]
    if ct is not None:
        warnings.append((ct, "outputnode.warnings_json"))
        qc.append((ct, "outputnode.qc_json"))
    wholebrain = motion_check = to_pet = None
    if n_frames > 1 or full:  # the whole-brain TAC: the frame-anomaly input, a TAC file
        wholebrain = init_wholebrain_tac_wf(cfg, finalise=full, mem_gb=largemem)
        wholebrain.inputs.inputnode.metadata = metadata
        wholebrain.inputs.inputnode.body_weight = body_weight
        # fmt: off
        wf.connect([
            (native, wholebrain, [("outputnode.pet_native", "inputnode.pet")]),
            (t1w_mask_pet, wholebrain, [("output_image", "inputnode.brain_mask")]),
        ])
        # fmt: on
    if n_frames > 1:  # a late frame whose whole-brain mean jumps (truncated, corrupt)
        from monkeybiz.workflows.pet.frame_anomaly import frame_anomaly_node

        anomaly = frame_anomaly_node(cfg, metadata)
        wf.connect(wholebrain, "outputnode.timeseries", anomaly, "timeseries")
        warnings.append((anomaly, "warnings_json"))
        qc.append((anomaly, "qc_json"))
    if not hmc_enabled and n_frames > 1:  # the head-motion check (no resampling)
        from monkeybiz.workflows.pet.motion_check import init_motion_check_wf

        motion_check = init_motion_check_wf(cfg, metadata=metadata, pet_file=pet_file)
        # fmt: off
        wf.connect([
            (petref, motion_check, [("outputnode.petref", "inputnode.petref")]),
            (t1w_mask_pet, motion_check, [("output_image", "inputnode.brain_mask")]),
        ])
        # fmt: on
        warnings.append((motion_check, "outputnode.warnings_json"))
        qc.append((motion_check, "outputnode.qc_json"))

    # ---- fit sinks (every level) ----------------------------------------------------
    kw: dict[str, Any] = {"source_file": pet_file}

    def sink(sink_name, in_file, ext, meta=None, **entities):
        merged = {**(subject_meta or {}), **(meta or {})}
        return add_sink(
            wf, sink_name, ctx, in_file=in_file, ext=ext, meta=merged, **kw, **entities
        )

    xfm = {"mode": "image", "suffix": "xfm"}
    # HmcEngine: which engine estimated the motion (monkeybiz; only when HMC ran).
    hmc_meta = {"HmcEngine": cfg.settings.hmc.engine} if hmc_enabled and n_frames > 1 else {}
    ds_hmc = sink(
        "ds_hmc_xfm",
        (hmc, "outputnode.hmc_xforms"),
        ".txt",
        sources=[pet_file],
        **({"meta": hmc_meta} if hmc_meta else {}),
        rename_to="from-orig_to-petref_mode-image_xfm.txt",  # identity file is .tfm
        **{"from": "orig", "to": "petref"},
        **xfm,
    )
    ds_petref = sink(
        "ds_petref",
        (petref, "outputnode.petref"),
        ".nii.gz",
        sources=[pet_file, derivative_uri(ds_hmc)],
        meta={**petref_metadata(cfg, hmc_enabled and n_frames > 1, metadata), **hmc_meta},
        desc="hmc",
        suffix="petref",
    )
    petref_uri = derivative_uri(ds_petref)
    ct_sources = []
    if ct is not None:
        ds_petref2ct = sink(
            "ds_petref2ct_xfm",
            (ct, "outputnode.petref2ct_xfm"),
            ".txt",
            sources=[petref_uri, ct_file],
            **{"from": "petref", "to": "ct"},
            **xfm,
        )
        ds_ct2t1w = sink(
            "ds_ct2t1w_xfm",
            (ct, "outputnode.ct2t1w_xfm"),
            ".txt",
            sources=[ct_file, anat_uris["t1w_preproc"]],
            **{"from": "ct", "to": "T1w"},
            **xfm,
        )
        ct_sources = [derivative_uri(ds_petref2ct), derivative_uri(ds_ct2t1w)]
    ds_coreg = sink(
        "ds_coreg_xfm",
        (coreg, "outputnode.petref2anat_xfm"),
        ".txt",
        sources=[petref_uri, anat_uris["t1w_preproc"], *ct_sources],
        **{"from": "petref", "to": "T1w"},
        **xfm,
    )
    coreg_uri = derivative_uri(ds_coreg)
    sink(
        "ds_coreg_petref",
        (coreg, "outputnode.petref_t1w"),
        ".nii.gz",
        sources=[petref_uri, coreg_uri, anat_uris["t1w_preproc"]],
        space="T1w",
        desc="coreg",
        suffix="petref",
    )
    ds_mask = sink(
        "ds_petmask",
        (t1w_mask_pet, "output_image"),
        ".nii.gz",
        sources=[anat_uris["t1w_mask"], coreg_uri, petref_uri],
        desc="brain",
        suffix="mask",
    )
    mask_uri = derivative_uri(ds_mask)

    # ---- resampling: preprocessed series and labels on the petref grid ---------------
    to_pet = None
    if resampling:
        ds_pet = sink(
            "ds_pet",
            (native, "outputnode.pet_native"),
            ".nii.gz",
            sources=[pet_file, derivative_uri(ds_hmc), petref_uri],
            meta={
                **prepare_timing_parameters(metadata),
                "TaskName": metadata.get("TaskName"),
                "Units": metadata.get("Units"),
                **hmc_meta,
            },
            desc="preproc",
            suffix="pet",
        )
        pet_uri = derivative_uri(ds_pet)
        if labels or refs:
            to_pet = init_atlases_to_pet_wf(
                cfg, labels, refs, wf.registry, omp_nthreads=omp_nthreads
            )
            connect_transform(wf, wf.registry, T1W, PETREF, to_pet, "inputnode.t1w2petref_xfm")
            # fmt: off
            wf.connect([
                (petref, to_pet, [("outputnode.petref", "inputnode.petref")]),
                (inputnode, to_pet, [("atlases", "inputnode.atlases"),
                                     ("morph", "inputnode.morph"),
                                     ("refs", "inputnode.refs"),
                                     ("t1w_dseg", "inputnode.t1w_dseg"),
                                     ("t1w_mask", "inputnode.t1w_mask")]),
            ])
            # fmt: on
            warnings.append((to_pet, "outputnode.warnings_json"))
            qc.append((to_pet, "outputnode.qc_json"))
            sink(
                "ds_tissue_pet",
                (to_pet, "outputnode.tissue_dseg_pet"),
                ".nii.gz",
                sources=[anat_uris["dseg"], coreg_uri, petref_uri],
                meta_dict=(inputnode, "seg_meta"),
                desc="tissue",
                suffix="dseg",
            )

        dseg_uris, ref_mask_uris = {}, {}
        for i, label in enumerate(labels):
            (entry,) = atlas_entries(cfg, [label])
            extra = {"meta_dict": (inputnode, "seg_meta")} if is_subject_atlas(entry) else {}
            pick = pe.Node(niu.Select(index=i), name=f"select_dseg_{label}")
            wf.connect(to_pet, "outputnode.dseg", pick, "inlist")
            ds = sink(
                f"ds_dseg_{label}",
                (pick, "out"),
                ".nii.gz",
                sources=[anat_uris["atlas"][label], coreg_uri, petref_uri],
                meta=atlas_metadata(cfg, label),
                desc="preproc",
                seg=label,
                suffix="dseg",
                **extra,
            )
            dseg_uris[label] = derivative_uri(ds)
        subject_refs = {r: uses_subject_segmentation(cfg, r) for r in refs}
        for i, ref in enumerate(refs):
            pick = pe.Node(niu.Select(index=i), name=f"select_refmask_{ref}")
            wf.connect(to_pet, "outputnode.ref_mask", pick, "inlist")
            ds = sink(
                f"ds_refmask_{ref}",
                (pick, "out"),
                ".nii.gz",
                sources=[anat_uris["ref_mask"][ref], coreg_uri, petref_uri],
                meta=ref_metadata(cfg, ref),
                label=ref,
                desc="ref",
                suffix="mask",
                **({"meta_dict": (inputnode, "seg_meta")} if subject_refs[ref] else {}),
            )
            ref_mask_uris[ref] = derivative_uri(ds)

    # ---- full: coverage, TACs, confounds --------------------------------------------
    if full:
        tissue_labels = {a.label for a in atlas_entries(cfg, labels) if is_subject_atlas(a)}
        if labels:
            tacs = init_tacs_wf(cfg, labels, mem_gb=largemem)
            tacs.inputs.inputnode.metadata = metadata
            tacs.inputs.inputnode.body_weight = body_weight
            # fmt: off
            wf.connect([
                (native, tacs, [("outputnode.pet_native", "inputnode.pet")]),
                (to_pet, tacs, [("outputnode.atlases", "inputnode.atlases")]),
            ])
            # fmt: on
            if tissue_labels:  # the tissue table's wholebrain column (one computation)
                wf.connect(wholebrain, "outputnode.timeseries", tacs, "inputnode.wholebrain")
        if refs:
            ref_tacs = init_ref_tacs_wf(cfg, refs, mem_gb=largemem)
            ref_tacs.inputs.inputnode.metadata = metadata
            ref_tacs.inputs.inputnode.body_weight = body_weight
            # fmt: off
            wf.connect([
                (native, ref_tacs, [("outputnode.pet_native", "inputnode.pet")]),
                (to_pet, ref_tacs, [("outputnode.refs", "inputnode.refs")]),
            ])
            # fmt: on
            warnings.append((ref_tacs, "outputnode.warnings_json"))
            qc.append((ref_tacs, "outputnode.qc_json"))

        def json_meta(node_name, source, index, subject_derived):
            pick = pe.Node(niu.Select(index=index), name=f"select_{node_name}")
            wf.connect(*source, pick, "inlist")
            meta = sidecar_metadata_node(f"meta_{node_name}")
            wf.connect(pick, "out", meta, "json_file")
            if subject_derived:
                wf.connect(inputnode, "seg_meta", meta, "extra")
            return meta

        for i, label in enumerate(labels):
            tissue = label in tissue_labels
            brain = [mask_uri] if tissue else []  # the tissue tables' wholebrain region
            for stem, workflow, field, suffix, sources in (
                ("coverage", to_pet, "coverage", "coverage",
                 [dseg_uris.get(label), anat_uris["morph"][label], *brain]),
                ("tacs", tacs, "tacs", "tacs", [pet_uri, dseg_uris.get(label), *brain]),
            ):  # fmt: skip
                pick = pe.Node(niu.Select(index=i), name=f"select_{stem}_{label}")
                wf.connect(workflow, f"outputnode.{field}", pick, "inlist")
                json_field = "coverage_json" if stem == "coverage" else "tacs_json"
                meta = json_meta(f"{stem}_json_{label}", (workflow, f"outputnode.{json_field}"),
                                 i, tissue)
                sink(
                    f"ds_{stem}_{label}",
                    (pick, "out"),
                    ".tsv",
                    sources=sources,
                    meta_dict=(meta, "meta"),
                    desc="preproc",
                    seg=label,
                    suffix=suffix,
                )
        for i, ref in enumerate(refs):
            for stem, workflow, field, desc, sources in (
                ("refcoverage", to_pet, "ref_coverage", "ref",
                 [ref_mask_uris.get(ref), anat_uris["ref_morph"][ref]]),
                ("reftacs", ref_tacs, "tacs", "preproc", [pet_uri, ref_mask_uris.get(ref)]),
            ):  # fmt: skip
                pick = pe.Node(niu.Select(index=i), name=f"select_{stem}_{ref}")
                wf.connect(workflow, f"outputnode.{field}", pick, "inlist")
                json_field = "ref_coverage_json" if stem == "refcoverage" else "tacs_json"
                meta = json_meta(f"{stem}_json_{ref}", (workflow, f"outputnode.{json_field}"),
                                 i, subject_refs[ref])
                sink(
                    f"ds_{stem}_{ref}",
                    (pick, "out"),
                    ".tsv",
                    sources=sources,
                    meta_dict=(meta, "meta"),
                    label=ref,
                    desc=desc,
                    suffix="coverage" if stem == "refcoverage" else "tacs",
                )

        meta = sidecar_metadata_node(f"meta_tacs_json_{WHOLEBRAIN_LABEL}")
        wf.connect(wholebrain, "outputnode.tacs_json", meta, "json_file")
        sink(
            f"ds_tacs_{WHOLEBRAIN_LABEL}",
            (wholebrain, "outputnode.tacs"),
            ".tsv",
            sources=[pet_uri, mask_uri],
            meta_dict=(meta, "meta"),
            label=WHOLEBRAIN_LABEL,
            desc="preproc",
            suffix="tacs",
        )

        if n_frames > 2:  # PETPrep builds its confounds only for 3 frames or more
            confounds = init_confounds_wf(cfg, pet_file=pet_file)
            connect_transform(wf, wf.registry, PETORIG, PETREF, confounds, "inputnode.motion_xfm")
            connect_transform(
                wf, wf.registry, PETREF, T1W, confounds, "inputnode.petref2anat_xfm"
            )
            # fmt: off
            wf.connect([
                (native, confounds, [("outputnode.pet_native", "inputnode.pet")]),
                (t1w_mask_pet, confounds, [("output_image", "inputnode.pet_mask")]),
                (petref, confounds, [("outputnode.petref", "inputnode.petref")]),
                (inputnode, confounds, [("t1w_mask", "inputnode.t1w_mask"),
                                        ("t1w_tpms", "inputnode.t1w_tpms")]),
            ])
            # fmt: on
            warnings.append((confounds, "outputnode.warnings_json"))
            sink(
                "ds_confounds",
                (confounds, "outputnode.confounds_file"),
                ".tsv",
                sources=[pet_uri, mask_uri, derivative_uri(ds_hmc)],
                meta_dict=(confounds, "outputnode.confounds_metadata"),
                desc="confounds",
                suffix="timeseries",
            )

    # ---- report figures (monkeybiz.workflows.reports) ------------------------------
    starts, durations, _ = frame_times(metadata)
    wprefix = figure_warnings_prefix(warnings_dir, name)
    coreg_rpt = init_coreg_reports_wf(cfg, ctx=ctx, pet_file=pet_file, with_ct=ct is not None,
                                      warnings_prefix=wprefix,
                                      surrogate=bool(subject_meta))  # fmt: skip
    # fmt: off
    wf.connect([
        (inputnode, coreg_rpt, [("t1w_preproc", "inputnode.t1w_preproc"),
                                ("t1w_mask", "inputnode.t1w_mask")]),
        (coreg, coreg_rpt, [("outputnode.petref_t1w", "inputnode.petref_t1w")]),
    ])
    # fmt: on
    if ct is not None:
        wf.connect(ct, "outputnode.ct_preproc", coreg_rpt, "inputnode.ct_preproc")
        connect_transform(wf, wf.registry, CT, T1W, coreg_rpt, "inputnode.ct2t1w_xfm")
    with_confounds = full and n_frames > 2
    if hmc_enabled and n_frames > 1:  # the Head motion section only when HMC ran
        motion_rpt = init_motion_reports_wf(
            cfg, ctx=ctx, pet_file=pet_file,
            frame_starts=starts.tolist(), frame_durations=durations.tolist(),
            with_confounds=with_confounds, warnings_prefix=wprefix,
        )  # fmt: skip
        wf.connect(native, "outputnode.pet_native", motion_rpt, "inputnode.pet_native")
        if with_confounds:
            wf.connect(confounds, "outputnode.confounds_file",
                       motion_rpt, "inputnode.confounds_file")  # fmt: skip
    if to_pet is not None:
        atlas_rpt = init_atlas_reports_wf(cfg, ctx=ctx, pet_file=pet_file, atlas_labels=labels,
                                          ref_names=refs, warnings_prefix=wprefix)  # fmt: skip
        connect_transform(wf, wf.registry, T1W, PETREF, atlas_rpt,
                          "inputnode.t1w2petref_xfm")  # fmt: skip
        # fmt: off
        wf.connect([
            (inputnode, atlas_rpt, [("t1w_preproc", "inputnode.t1w_preproc")]),
            (petref, atlas_rpt, [("outputnode.petref", "inputnode.petref")]),
            (t1w_mask_pet, atlas_rpt, [("output_image", "inputnode.brain_mask")]),
            (to_pet, atlas_rpt, [("outputnode.dseg", "inputnode.dseg"),
                                 ("outputnode.ref_mask", "inputnode.ref_mask")]),
        ])
        # fmt: on
    if full and labels:
        tac_rpt = init_tac_reports_wf(ctx=ctx, pet_file=pet_file, atlas_labels=labels,
                                      ref_names=refs, units=TAC_UNITS,
                                      warnings_prefix=wprefix)  # fmt: skip
        wf.connect(tacs, "outputnode.tacs", tac_rpt, "inputnode.tacs")
        if refs:
            wf.connect(ref_tacs, "outputnode.tacs", tac_rpt, "inputnode.ref_tacs")

    # ---- methods text (pet.md): the paragraphs in reading order -------------------
    # The HMC, reference image and drift paragraphs come from their workflows (which know
    # the frame mode, the strategy used and the frames checked); the others from the
    # settings. Every sub-workflow's own text is then cleared.
    hmc_text, petref_text = take_desc(hmc), take_desc(petref)
    # a single-frame run has no drift check: its empty paragraph keeps the role
    drift_text = take_desc(motion_check) or hmc_off_desc(cfg, None)
    parts = [hmc_text, petref_text] if hmc_text else [petref_text, drift_text]
    if ct is not None:  # the same paragraph as the anatomy's clip, written once
        parts.append(ct_t1w_desc(cfg))
    parts.append(coreg_desc(cfg, ct is not None))
    if to_pet is not None:
        parts.append(regions_to_pet_desc(cfg, atlases=bool(labels), refs=bool(refs)))
    if full:
        parts.append(tacs_desc(atlases=bool(labels), refs=bool(refs),
                               wholebrain=wholebrain is not None, units=TAC_UNITS))
    clear_desc(wf)
    wf.__desc__ = pet_section(parts)

    from monkeybiz.workflows.base import add_stage_qc, add_stage_warnings

    merge = pe.Node(niu.Merge(len(warnings)), name="merge_warnings")
    for i, source in enumerate(warnings, start=1):
        wf.connect(*add_stage_warnings(wf, source, warnings_dir), merge, f"in{i}")
    wf.connect(merge, "out", outputnode, "warnings")
    if warnings_dir is None:
        outputnode.inputs.qc = []
    else:
        merge_qc = pe.Node(niu.Merge(len(qc)), name="merge_qc")
        for i, source in enumerate(qc, start=1):
            wf.connect(*add_stage_qc(wf, source, warnings_dir), merge_qc, f"in{i}")
        wf.connect(merge_qc, "out", outputnode, "qc")
    return wf
