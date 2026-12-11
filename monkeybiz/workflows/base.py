"""Top-level, subject and anatomical workflows, with the anatomical derivative sinks.

.. autofunction:: init_monkeybiz_wf
.. autofunction:: init_single_subject_wf
.. autofunction:: init_anat_wf

Graph
-----
``monkeybiz_<major>_<minor>_wf`` holds one ``sub_<label>_wf`` per subject with anatomical
outputs (subject outcome ``process`` or ``anat_only``,
:class:`~monkeybiz.utils.bids.ProcessingPlan`); planned skips get a log line and nothing
else. A subject workflow holds:

* ``anat_wf`` (:func:`init_anat_wf`), built once per subject from one T1w: anatomical
  preprocessing, the ``--seg`` atlases and the reference masks in T1w space (from
  ``--level resampling``), and their sinks under ``sub-<label>/anat/`` without a ``ses``
  entity (PETPrep's layout, which PETFit's pairing needs). Every anatomical sidecar
  records ``SourceT1wChecksum``, the T1w content checksum
  (:func:`~monkeybiz.utils.checksum.image_content_sha256`). When ``--anat-derivatives``
  matched the subject (:mod:`monkeybiz.utils.anat_reuse`), ``anat_wf`` is
  :func:`init_anat_reuse_wf` instead: one node copies the source study's anatomical
  derivatives under this subject's label and hands the copies to the PET workflows
  through the same ``outputnode`` fields, and the anatomical workflow does not run;
* one ``pet_<entities>_wf`` per PET series of every processed session
  (:func:`~monkeybiz.workflows.pet.base.init_pet_wf`), fed the anatomical outputs
  through its ``inputnode``;
* one ``log_<session>`` node per processed session (:func:`write_session_log`), which
  writes ``sub-<label>/[ses-<label>/]log/warnings.json`` and ``qc.json``; an
  ``anat_only`` subject (no PET workflow) has one ``log_anatonly`` node writing
  ``sub-<label>/log/warnings.json`` and ``qc.json`` for the anatomy. Every
  ``warnings_json`` is copied, as soon as its stage has produced it, to
  ``sub-<label>/log/<run_uuid>/warnings/<workflow>.<stage>.json``
  (:func:`add_stage_warnings`), and every stage QC file to
  ``sub-<label>/log/<run_uuid>/qc/<workflow>.<stage>.json`` (:func:`add_stage_qc`), so
  what the finished stages produced is on disk even when another stage crashes; the log
  node merges those files (and the input notes). After a crash the command line calls
  the same function with ``partial=True``, and it writes ``timings.json`` next to
  ``warnings.json`` in both cases (:mod:`monkeybiz.cli.run`).

``qc.json``
-----------
One JSON object per session whose top-level keys are stage names,
``<workflow>.<stage>`` (the naming of ``timings.json``), in ``stage_roots`` order; each
value is that stage's QC file as written by the stage (see the stage's module):

* ``inputs`` (first; PET sessions only): the T1w used, its ``acq_time``, per PET series
  its ``acq_time`` and ``T1wAgeAtPetYears``, the session's largest ``T1wAgeAtPetYears``
  and ``t1w_max_age_years`` (:func:`t1w_age_check`);
* ``anat_wf.anat_preproc_wf``: ``{"brain_volume": ..., "jacobian": ...,
  "segmentation": ...}`` (``brain_volume_qc.json``, ``jacobian_qc.json``,
  ``segmentation_qc.json`` of :mod:`monkeybiz.workflows.anat.base`; ``segmentation``
  holds ``segmentation_method``);
* ``anat_wf.refmasks_wf``: ``refmasks_qc.json`` (per region);
* ``anat_wf.anat_reuse`` (reused anatomy only): ``ReusedFrom``, ``SourceT1wChecksum``,
  ``RawT1w`` (the source raw T1w); the two stages above are then the source run's own
  QC, copied;
* ``pet_<entities>_wf.hmc_wf``: ``hmc.json``; ``pet_<entities>_wf.petref_wf``:
  ``petref.json``; ``pet_<entities>_wf.ct_coreg_wf``: ``ct_qc.json`` (with a CT);
  ``pet_<entities>_wf.pet_coreg_wf``: ``coreg_qc.json``;
  ``pet_<entities>_wf.atlases_to_pet_wf``: ``coverage_qc.json`` (coverage summary per
  atlas and reference region; ``--level resampling`` and above).

A stage that did not finish has no key (after a crash ``qc.json`` holds what finished;
``warnings.json`` says whether the session is partial).

Transform registries
--------------------
``anat_wf.registry`` is the anatomical registry rebased on ``anat_preproc_wf``. For every
PET series the subject workflow keeps a merged registry
(``wf.run_registries[<pet wf name>]``): the anatomical one rebased on ``anat_wf`` updated
with the PET workflow's registry rebased on its name (``TransformRegistry.update``; each
series has its own ``PETref``, so series are never merged with each other). Building it
checks that the whole chain ``PETref -> T1w -> NMT31Sym`` composes. No transform is
registered twice: every workflow registers what it produces, and consumers receive files
through their ``inputnode`` (:func:`monkeybiz.transforms.nipype.connect_transform`).

The CT of the brain-mask clip (``SubjectPlan.anat_ct``, used unless ``settings.ct.available``
is false or the anatomy is reused) is registered to the T1w inside the anatomical
workflow; that ``Transform(CT -> T1W)`` stays in the anatomical CT workflow's own
registry (the ``CT`` space is per session) and reaches the PET workflow of the same CT
(:func:`reuses_anat_ct`) as ``anat_wf.outputnode.ct2t1w_xfm`` into its
``inputnode.ct2t1w_xfm``, where its CT workflow registers it in place of a second
registration.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig
from monkeybiz.interfaces.bids import (
    SinkContext,
    add_sink,
    derivative_uri,
    segmentation_method,
)
from monkeybiz.transforms.nipype import connect_transform
from monkeybiz.transforms.registry import (
    NMT,
    PETREF,
    T1W,
    Transform,
    TransformRegistry,
    WorkflowOutput,
)
from monkeybiz.utils.templates import check_registration_resolution, template_path

LOGGER = logging.getLogger("monkeybiz.workflow")

LEVELS = ("minimal", "resampling", "full")
#: ``Description`` of the ``desc-template_mask`` sidecar.
TEMPLATE_MASK_DESCRIPTION = (
    "The species template brain mask carried onto the T1w by the brain-extraction "
    "registration, before the brain-mask refinement (tissue refinement, then the CT skull "
    "clip when a CT exists). desc-brain_mask is the refined mask that every output uses; "
    "this one is written so the two can be compared."
)

ANAT_OUTPUT_FIELDS = [
    "t1w_preproc",
    "t1w_mask",
    "t1w_dseg",
    "t1w_tpms",
    "atlases",
    "morph",
    "refs",
    "seg_meta",
    "warnings",
    "qc",
]


def at_level(level: str, needed: str) -> bool:
    """True when ``--level level`` includes the outputs of ``needed``."""
    return LEVELS.index(level) >= LEVELS.index(needed)


def workflow_name(version: str) -> str:
    """``monkeybiz_<major>_<minor>_wf``, as PETPrep names its top workflow."""
    parts = (version.split(".") + ["0", "0"])[:2]
    return "monkeybiz_" + "_".join(p if p.isdigit() else "0" for p in parts) + "_wf"


def pet_workflow_name(pet_file: str | Path) -> str:
    """PETPrep's ``_get_wf_name(pet_file, "pet")``: entities between ``sub`` and suffix.

    ``sub-01_ses-01_trc-X_pet.nii.gz`` gives ``pet_ses_01_trc_X_wf``. (Reimplemented:
    importing ``petprep.workflows.pet.base`` pulls in PETPrep's whole PET package.)
    """
    stem = Path(pet_file).name.split(".")[0]
    return f"pet_{'_'.join(stem.split('_')[1:-1]).replace('-', '_')}_wf"


def session_log_dir(output_dir: Path, subject: str, session: str | None) -> Path:
    """``<out>/sub-<s>/[ses-<s>/]log``: where ``warnings.json`` and ``timings.json`` go."""
    path = Path(output_dir) / f"sub-{subject}"
    if session:
        path /= f"ses-{session}"
    return path / "log"


# ---------------------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------------------


def init_monkeybiz_wf(cfg: MonkeybizConfig, plan) -> pe.Workflow:
    """Build the whole run: one subject workflow per subject with anatomical outputs.

    Settings are read from :mod:`monkeybiz.config` (as PETPrep's ``init_petprep_wf``
    reads ``petprep.config``): ``workflow.level``, ``seg``, ``ref_mask_name``,
    ``hmc_off``, ``ct_init``, ``use_atropos``, ``nipype.omp_nthreads``,
    ``execution.monkeybiz_dir``, ``work_dir``, ``run_uuid``, ``dataset_links``.

    Each subject is built with its own configuration, ``cfg`` with the subject's species
    (:func:`~monkeybiz.utils.bids.subject_config`), and its configuration snapshot
    ``sub-<label>/log/<run_uuid>/monkeybiz.toml`` records that species and the atlases
    and reference regions it resolved (:func:`subject_snapshot`).

    Args:
        cfg: The run's configuration (``config.monkeybiz.layers``; without a species
            under ``--species auto``).
        plan: The :class:`~monkeybiz.utils.bids.ProcessingPlan` (species assigned).

    Returns:
        The workflow (``base_dir`` is the working directory). Each subject workflow's
        ``crashdump_dir`` is ``<out>/sub-<label>/log/<run_uuid>``, as in PETPrep.

    Raises:
        ValueError: The registration template's voxel size is not the species
            definition's ``template.registration_res_mm``
            (:func:`check_registration_resolution`).
    """
    from monkeybiz import __version__, config
    from monkeybiz.utils.bids import subject_config

    checked: set[str] = set()
    wf = pe.Workflow(name=workflow_name(__version__))
    wf.base_dir = str(config.execution.work_dir)
    output_dir = Path(config.execution.monkeybiz_dir)
    for entry in plan.skipped:
        LOGGER.log(25, "Skipping %s: %s", entry.label, entry.reason)

    by_subject: dict[str, list] = {}
    for entry in plan.processed:
        by_subject.setdefault(entry.subject, []).append(entry)
    wf.run_registries = {}
    for subject_plan in plan.with_anatomy:
        subject = subject_plan.subject
        sub_cfg = subject_config(cfg, subject_plan)
        if sub_cfg.species is None:
            raise ValueError(f"sub-{subject}: no species (monkeybiz.utils.bids.assign_species)")
        if sub_cfg.species_file.sha256 not in checked:
            check_registration_resolution(sub_cfg)
            checked.add(sub_cfg.species_file.sha256)
        subject_wf = init_single_subject_wf(
            sub_cfg, subject, by_subject.get(subject, []), subject_plan=subject_plan
        )
        log_dir = output_dir / f"sub-{subject}" / "log" / config.execution.run_uuid
        subject_wf.config["execution"]["crashdump_dir"] = str(log_dir)
        for node in subject_wf._get_all_nodes():
            node.config = dict(subject_wf.config)
        log_dir.mkdir(parents=True, exist_ok=True)
        subject_snapshot(sub_cfg, subject_plan, log_dir / "monkeybiz.toml")
        wf.add_nodes([subject_wf])
        wf.run_registries[subject_wf.name] = subject_wf.run_registries
    return wf


def selected_atlases(cfg: MonkeybizConfig) -> list[str]:
    """``--seg``, or the default atlases of ``cfg``'s species."""
    from monkeybiz import config

    return list(config.workflow.seg or cfg.default_atlases)


def selected_refs(cfg: MonkeybizConfig) -> list[str]:
    """``--ref-mask-name``, or the default reference regions of ``cfg``'s species."""
    from monkeybiz import config

    return list(config.workflow.ref_mask_name or cfg.default_reference_regions)


def subject_snapshot(cfg: MonkeybizConfig, subject_plan, path: Path) -> Path:
    """Write the configuration snapshot of one subject (``monkeybiz.toml``).

    The run's :mod:`monkeybiz.config` with this subject's configuration: its species
    (``monkeybiz.species``, ``layers.species``, the species entry of ``config_files``)
    and the atlases and reference regions it resolved (``workflow.seg``,
    ``workflow.ref_mask_name``). The run's own values are restored afterwards.
    """
    from monkeybiz import config

    saved = (config.monkeybiz.layers, config.monkeybiz.species, config.monkeybiz.config_files,
             config.workflow.seg, config.workflow.ref_mask_name)  # fmt: skip
    try:
        config.monkeybiz.layers = cfg
        if subject_plan.species is not None:
            config.monkeybiz.species = str(subject_plan.species)
        config.monkeybiz.config_files = [f.to_dict() for f in cfg.config_files]
        config.workflow.seg = selected_atlases(cfg)
        config.workflow.ref_mask_name = selected_refs(cfg)
        config.to_filename(path)
    finally:
        (config.monkeybiz.layers, config.monkeybiz.species, config.monkeybiz.config_files,
         config.workflow.seg, config.workflow.ref_mask_name) = saved  # fmt: skip
    return path


def init_single_subject_wf(
    cfg: MonkeybizConfig, subject: str, entries: list, subject_plan=None
) -> pe.Workflow:
    """Build one subject: anatomy once, one PET workflow per series of each session.

    Args:
        cfg: The subject's configuration (settings and its species).
        subject: Subject label without ``sub-``.
        entries: The subject's processed :class:`~monkeybiz.utils.bids.PlanEntry` items
            (empty for an ``anat_only`` subject: anatomy only).
        subject_plan: The subject's :class:`~monkeybiz.utils.bids.SubjectPlan` (T1w,
            anatomical reuse); derived from ``entries`` when None.

    Returns:
        ``sub_<label>_wf`` with ``run_registries`` (see the module docstring).
    """
    from monkeybiz import config
    from monkeybiz.utils.bids import lookup_body_weight
    from monkeybiz.utils.boilerplate import COPYRIGHT_POSTDESC, header_desc, with_surrogate
    from monkeybiz.workflows.pet.base import init_pet_wf

    level = config.workflow.level
    atlas_labels = selected_atlases(cfg)
    ref_names = selected_refs(cfg)
    omp = int(config.nipype.omp_nthreads or 1)
    ctx = SinkContext(
        output_dir=Path(config.execution.monkeybiz_dir),
        dataset_links=dict(config.execution.dataset_links or {}),
        config_files=[f.to_dict() for f in cfg.config_files],
    )

    from monkeybiz.utils.anat_reuse import subject_checksum
    from monkeybiz.utils.bids import SubjectPlan

    if subject_plan is None:
        subject_plan = SubjectPlan(subject, "process", t1w=entries[0].data.t1w)
    t1w = subject_plan.t1w
    record = subject_plan.surrogate
    anat_cfg = cfg
    if record is not None:
        # A surrogate's header is written by the pipeline (the bridge places the donor in
        # the target CT world): the orientation check, made for mislabelled scanner
        # headers, would misread a tilted CT pose as a mislabel. Header mode, always.
        from monkeybiz.workflows.anat.surrogate_write import SURROGATE_T1W_ORIENTATION

        record = {**record, "T1wOrientation": SURROGATE_T1W_ORIENTATION}
        if cfg.settings.t1w_orientation != SURROGATE_T1W_ORIENTATION:
            anat_cfg = cfg.with_overrides(
                **{"settings.t1w_orientation": SURROGATE_T1W_ORIENTATION})
    for entry in entries:
        if entry.data.t1w is not None and entry.data.t1w != t1w:
            LOGGER.log(
                25,
                "sub-%s: one T1w per subject; %s uses %s rather than %s",
                subject,
                entry.label,
                t1w.name,
                entry.data.t1w.name,
            )

    wf = pe.Workflow(name=f"sub_{subject}_wf")
    wf.__desc__ = header_desc()
    wf.__postdesc__ = COPYRIGHT_POSTDESC

    warnings_dir = (
        ctx.output_dir / f"sub-{subject}" / "log" / config.execution.run_uuid / "warnings"
    )
    anat_atlases = atlas_labels if at_level(level, "resampling") else []
    anat_refs = ref_names if at_level(level, "resampling") else []
    anat_meta = t1w_age_metadata(entries, t1w)
    if record is not None:
        anat_meta = {**anat_meta, "SurrogateAnatomy": record}
    subject_meta = {"SurrogateAnatomy": record} if record is not None else None
    plan_notes = list(subject_plan.log_warnings)
    if record is not None:
        plan_notes.insert(0, surrogate_warning(record))
    # The CT of the brain-mask clip (one per subject), unless CT use is off.
    anat_ct = subject_plan.anat_ct if cfg.settings.ct.available else None
    if subject_plan.anat_ct is not None:
        no_ct_reason = "settings ct.available is false"
    elif subject_plan.has_pet:
        no_ct_reason = "no session with a usable CT and a PET series"
    else:
        no_ct_reason = "no selected session (or subject-level ct/) with a usable CT"
    if subject_plan.anat_reuse is not None:
        anat_ct = None  # the anatomy is copied, nothing is registered
        anat_wf = init_anat_reuse_wf(
            anat_cfg,
            subject_plan.anat_reuse,
            subject,
            ctx=ctx,
            warnings_dir=warnings_dir,
            atlas_labels=anat_atlases,
            ref_names=anat_refs,
            t1w=t1w,
            omp_nthreads=omp,
            anat_meta=anat_meta,
        )
    else:
        anat_wf = init_anat_wf(
            anat_cfg,
            t1w,
            ctx=ctx,
            warnings_dir=warnings_dir,
            atlas_labels=anat_atlases,
            ref_names=anat_refs,
            level=level,
            use_atropos=config.workflow.use_atropos,
            omp_nthreads=omp,
            t1w_checksum=subject_checksum(subject_plan),
            anat_meta=anat_meta,
            anat_ct=anat_ct,
            no_ct_reason=no_ct_reason,
        )
    if record is not None:  # the anatomy rests on a donor's T1w: say so first
        # described with the run's settings, not the surrogate's header mode, so that its
        # paragraphs are those of the acquired subjects; the surrogate paragraph says
        # what differs
        from monkeybiz.utils.boilerplate import anat_section

        if subject_plan.anat_reuse is not None:
            methods = anat_section(cfg, atlas_labels=anat_atlases, ref_names=anat_refs,
                                   reused_version=str(subject_plan.anat_reuse.study.version),
                                   subject=subject)  # fmt: skip
        else:
            methods = anat_section(
                cfg, ct=anat_ct is not None, use_atropos=config.workflow.use_atropos,
                ct_no_pet=anat_ct is not None and anat_ct.pet is None,
                atlas_labels=anat_atlases, ref_names=anat_refs,
            )  # fmt: skip
        anat_wf.__desc__ = with_surrogate(methods, record, cfg, subject)
    wf.add_nodes([anat_wf])

    wf.run_registries = {}
    for entry in entries:
        pet_names = []
        for run in entry.data.pet:
            ct = entry.data.ct_for(run.session)
            use_ct = ct is not None and config.workflow.ct_init and cfg.settings.ct.available
            reuse_ct = use_ct and reuses_anat_ct(anat_ct, ct, run.path)
            pet_wf = init_pet_wf(
                cfg,
                run,
                anat_uris=anat_wf.uris,
                ct_file=ct if use_ct else None,
                ct2t1w_from_anat=reuse_ct,
                ctx=ctx,
                warnings_dir=warnings_dir,
                atlas_labels=atlas_labels,
                ref_names=ref_names,
                level=level,
                hmc_enabled=not config.workflow.hmc_off,
                body_weight=lookup_body_weight(config.execution.bids_dir, subject, run.session),
                n_runs=sum(len(e.data.pet) for e in entries),
                omp_nthreads=omp,
                name=pet_workflow_name(run.path),
                subject_meta=subject_meta,
            )
            # fmt: off
            wf.connect([
                (anat_wf, pet_wf, [(f"outputnode.{f}", f"inputnode.{f}")
                                   for f in ANAT_OUTPUT_FIELDS
                                   if f not in ("warnings", "qc")]),
            ])
            # fmt: on
            if reuse_ct:  # this session's CT is the brain-mask clip's: one registration
                wf.connect(anat_wf, "outputnode.ct2t1w_xfm", pet_wf, "inputnode.ct2t1w_xfm")
            registry = TransformRegistry()
            registry.update(anat_wf.registry.rebased(anat_wf.name))
            registry.update(pet_wf.registry.rebased(pet_wf.name))
            registry.compose([PETREF, T1W, NMT])  # the whole chain resolves
            wf.run_registries[pet_wf.name] = registry
            pet_names.append(pet_wf.name)

        log = pe.Node(
            niu.Function(
                function=write_session_log,
                input_names=["notes", "out_file", "warnings_dir", "stage_roots", "ready",
                             "inputs_qc"],
                output_names=["out"],
            ),
            name=f"log_{entry.session or 'nosession'}",
            run_without_submitting=True,
            overwrite=True,  # writes into the output directory: never skipped as cached
        )  # fmt: skip
        inputs_qc, age_notes = t1w_age_check(cfg, entry.data, t1w, surrogate=record is not None)
        log.inputs.notes = [{"stage": "inputs", "message": n} for n in entry.data.notes]
        log.inputs.notes += age_notes
        log.inputs.notes += plan_notes
        log.inputs.inputs_qc = inputs_qc
        log.inputs.out_file = str(
            session_log_dir(ctx.output_dir, subject, entry.session) / "warnings.json"
        )
        log.inputs.warnings_dir = str(warnings_dir)
        log.inputs.stage_roots = [anat_wf.name, *pet_names]
        roots = [anat_wf, *(wf.get_node(name) for name in pet_names)]
        ready = pe.Node(niu.Merge(2 * len(roots)), name=f"merge_warnings_{log.name}")
        for i, root in enumerate(roots):
            wf.connect(root, "outputnode.warnings", ready, f"in{2 * i + 1}")
            wf.connect(root, "outputnode.qc", ready, f"in{2 * i + 2}")
        wf.connect(ready, "out", log, "ready")
    if not entries:  # anat_only: the anatomy's log goes to sub-<label>/log/
        log = pe.Node(
            niu.Function(
                function=write_session_log,
                input_names=["notes", "out_file", "warnings_dir", "stage_roots", "ready",
                             "inputs_qc"],
                output_names=["out"],
            ),
            name="log_anatonly",
            run_without_submitting=True,
            overwrite=True,
        )
        log.inputs.notes = [{"stage": "inputs", "message": f"T1w {t1w.name}"}]
        if subject_plan.reason:
            log.inputs.notes.insert(0, {"stage": "inputs", "message": subject_plan.reason})
        log.inputs.notes += plan_notes
        log.inputs.out_file = str(session_log_dir(ctx.output_dir, subject, None) / "warnings.json")
        log.inputs.warnings_dir = str(warnings_dir)
        log.inputs.stage_roots = [anat_wf.name]
        ready = pe.Node(niu.Merge(2), name="merge_warnings_log_anatonly")
        wf.connect(anat_wf, "outputnode.warnings", ready, "in1")
        wf.connect(anat_wf, "outputnode.qc", ready, "in2")
        wf.connect(ready, "out", log, "ready")
    return wf


def reuses_anat_ct(anat_ct, ct: Path | None, pet_file: Path) -> bool:
    """Whether a PET series' CT to T1w transform is the anatomical workflow's.

    True when ``ct`` is the CT of the brain-mask clip (``anat_ct``,
    :class:`~monkeybiz.utils.bids.AnatCT`) and the series has the voxel size the
    anatomical registration used (that of ``anat_ct.pet``, the unit of its smoothing
    sigmas), so the same registration would be computed again.
    """
    from monkeybiz.workflows.pet.coreg import pet_voxel_size_mm

    if anat_ct is None or anat_ct.pet is None or ct is None or Path(ct) != Path(anat_ct.ct):
        return False
    return pet_voxel_size_mm(pet_file) == pet_voxel_size_mm(anat_ct.pet)


def add_stage_warnings(
    wf: pe.Workflow, source: tuple, warnings_dir: Path | None
) -> tuple[Any, str]:
    """Copy one stage's ``warnings_json`` into ``warnings_dir`` as soon as it exists.

    The copy is ``<warnings_dir>/<wf.name>.<stage>.json`` (``stage`` is the name of the
    source node or workflow), written by a ``stage_warnings_<stage>`` node that depends
    on that stage only. Returns the ``(node, field)`` of the copy, or ``source`` itself
    when ``warnings_dir`` is None.
    """
    if warnings_dir is None:
        return source
    stage = source[0].name
    node = pe.Node(
        niu.Function(
            function=copy_stage_warnings, input_names=["in_file", "out_file"], output_names=["out"]
        ),
        name=f"stage_warnings_{stage}",
        run_without_submitting=True,
    )
    node.inputs.out_file = str(Path(warnings_dir) / f"{wf.name}.{stage}.json")
    wf.connect(source[0], source[1], node, "in_file")
    return node, "out"


# Re-executed by Nipype from its source: builtin annotations only, imports in the body.
def copy_stage_warnings(in_file: str, out_file: str) -> str:
    """Copy a warnings list to ``out_file`` (Function node of :func:`add_stage_warnings`)."""
    import os
    import shutil

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    shutil.copyfile(in_file, out_file)
    return out_file


def qc_dir_of(warnings_dir: str | Path) -> Path:
    """The per-stage QC copies' directory: ``qc/`` next to ``warnings_dir``."""
    return Path(warnings_dir).parent / "qc"


def add_stage_qc(wf: pe.Workflow, source: tuple, warnings_dir: Path) -> tuple[Any, str]:
    """Copy one stage's QC file (or list of files) into the run's ``qc/`` directory.

    As :func:`add_stage_warnings`: the copy is ``<qc_dir_of(warnings_dir)>/<wf.name>.
    <stage>.json``, written by a ``stage_qc_<stage>`` node that depends on that stage
    only (:func:`copy_stage_qc`). Returns the ``(node, field)`` of the copy.
    """
    stage = source[0].name
    node = pe.Node(
        niu.Function(function=copy_stage_qc, input_names=["in_file", "out_file"],
                     output_names=["out"]),
        name=f"stage_qc_{stage}",
        run_without_submitting=True,
    )  # fmt: skip
    node.inputs.out_file = str(qc_dir_of(warnings_dir) / f"{wf.name}.{stage}.json")
    wf.connect(source[0], source[1], node, "in_file")
    return node, "out"


def copy_stage_qc(in_file, out_file: str) -> str:
    """Write one stage's QC as a single JSON file (Function node of :func:`add_stage_qc`).

    ``in_file`` is one JSON file (copied as is) or a list of them, merged into
    ``{<name>: content}`` with ``<name>`` the file name without ``.json`` and a trailing
    ``_qc`` (``brain_volume_qc.json`` gives ``brain_volume``).
    """
    import json
    import os

    def read(path):
        with open(path) as f:
            return json.load(f)

    if isinstance(in_file, list | tuple):
        data = {}
        for path in in_file:
            name = os.path.basename(path).removesuffix(".json").removesuffix("_qc")
            data[name] = read(path)
    else:
        data = read(in_file)
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(data, f, indent=2)
    return out_file


def t1w_age_metadata(entries: list, t1w: Path) -> dict[str, Any]:
    """Anatomical sidecar fields on the T1w's age: ``T1wAcquisitionTime`` and
    ``T1wAgeAtPetYears`` (``{<PET file name>: years}`` for every PET series of this run
    the anatomy serves; one T1w serves every session of a subject), each left out when
    unknown."""
    meta: dict[str, Any] = {}
    ages: dict[str, float] = {}
    for entry in entries:
        t1w_time = entry.data.acq_times.get(Path(t1w))
        if t1w_time is not None:
            meta["T1wAcquisitionTime"] = t1w_time.isoformat()
        for run in entry.data.pet:
            age = entry.data.t1w_age_years(run.path, t1w)
            if age is not None:
                ages[Path(run.path).name] = round(age, 3)
    if ages:
        meta["T1wAgeAtPetYears"] = ages
    return meta


def surrogate_warning(record: dict) -> dict:
    """The counted warning of a subject whose anatomy is a surrogate T1w.

    Args:
        record: The ``SurrogateAnatomy`` record of the surrogate's sidecar.

    Returns:
        ``{"stage": SURROGATE_STAGE, "message": ...}`` naming the donor, the scale, the
        bridge and the transform kind.
    """
    from monkeybiz.utils.bids import SURROGATE_STAGE

    donor = record["Donor"]
    message = (
        f"anatomy is a surrogate from donor {donor['Subject']} of {donor['StudyPath']} "
        f"(scale {record['Scale']:.3f}, {record['Bridge']} bridge, {record['Transform']})"
    )
    return {"stage": SURROGATE_STAGE, "message": message}


def t1w_age_check(
    cfg: MonkeybizConfig, data, t1w: Path, surrogate: bool = False
) -> tuple[dict, list[dict]]:
    """The ``inputs`` stage of a session's ``qc.json`` and its T1w-age warnings.

    The age of the subject's T1w at each PET series of the session
    (:meth:`~monkeybiz.utils.bids.SubjectData.t1w_age_years`, from the ``acq_time`` of the
    ``*_scans.tsv`` files; a T1w without a row, such as one kept at subject level, its
    JSON sidecar's: :func:`~monkeybiz.utils.bids.acquisition_time`). A gap above
    ``species.t1w_max_age_years`` (either way) is one warning (stage ``t1w_age``); an
    unknown gap is a note (stage ``inputs``).

    Returns:
        ``({"t1w", "t1w_acq_time", "pet": {<PET file>: {"acq_time",
        "T1wAgeAtPetYears"}}, "T1wAgeAtPetYears", "t1w_max_age_years"}, [warnings])``;
        the session-level ``T1wAgeAtPetYears`` is the largest gap in magnitude (None when
        none is known). With ``surrogate`` the T1w has no acquisition time: every age is
        None, ``t1w_age`` is ``"not applicable (surrogate)"`` and there are no warnings.
    """
    max_age = float(cfg.species.t1w_max_age_years)
    if surrogate:
        from monkeybiz.utils.bids import SURROGATE_TIME_SOURCE

        pets = {}
        for run in data.pet:
            pet_time = data.acq_times.get(Path(run.path))
            pets[Path(run.path).name] = {
                "acq_time": pet_time.isoformat() if pet_time else None,
                "T1wAgeAtPetYears": None,
            }
        return {
            "t1w": Path(t1w).name,
            "t1w_acq_time": None,
            "pet": pets,
            "T1wAgeAtPetYears": None,
            "t1w_max_age_years": max_age,
            "t1w_age": SURROGATE_TIME_SOURCE,
        }, []
    t1w_time = data.acq_times.get(Path(t1w))
    pets, messages, ages = {}, [], []
    for run in data.pet:
        age = data.t1w_age_years(run.path, t1w)
        pet_time = data.acq_times.get(Path(run.path))
        pets[Path(run.path).name] = {
            "acq_time": pet_time.isoformat() if pet_time else None,
            "T1wAgeAtPetYears": None if age is None else round(age, 3),
        }
        if age is None:
            messages.append({"stage": "inputs", "message":
                f"T1w age at PET unknown for {Path(run.path).name}: no acq_time for the "
                "T1w or the PET in the *_scans.tsv files"})  # fmt: skip
            continue
        ages.append(age)
        if abs(age) > max_age:
            when = "older" if age >= 0 else "newer"
            messages.append({"stage": "t1w_age", "message":
                f"The T1w {Path(t1w).name} ({t1w_time.date().isoformat()}) is "
                f"{abs(age):.1f} years {when} than the PET {Path(run.path).name} "
                f"({pet_time.date().isoformat()}), more than species.t1w_max_age_years "
                f"({max_age:g}): the head and brain may have changed; check the "
                "PET-on-T1w panel and the coregistration QC"})  # fmt: skip
    qc = {
        "t1w": Path(t1w).name,
        "t1w_acq_time": t1w_time.isoformat() if t1w_time else None,
        "pet": pets,
        "T1wAgeAtPetYears": round(max(ages, key=abs), 3) if ages else None,
        "t1w_max_age_years": max_age,
    }
    return qc, messages


def write_session_log(
    notes: list,
    out_file: str,
    warnings_dir: str,
    stage_roots: list,
    ready: list | None = None,
    partial: bool = False,
    crash_files: list | None = None,
    inputs_qc: dict | None = None,
) -> str:
    """Write a session's ``log/warnings.json`` and ``log/qc.json`` from the stage copies.

    Reads ``<warnings_dir>/<root>.*.json`` for every workflow in ``stage_roots`` (the
    subject's anatomical workflow and the session's PET workflows), in that order, after
    the input-collection ``notes`` (``{"stage": "inputs", ...}``); a warning repeated in
    several files is kept once. ``qc.json`` (next to ``out_file``) merges
    ``<qc_dir_of(warnings_dir)>/<root>.*.json`` the same way, keyed by the file stem
    ``<root>.<stage>`` (module docstring). ``ready`` only orders the node after the stage
    copies. The command line calls this function directly after a crash, with
    ``partial`` and the session's crash file paths. ``inputs_qc`` (the T1w age at PET,
    :func:`t1w_age_check`) becomes the ``inputs`` stage of ``qc.json``, before the others.

    Output: ``{"partial": bool, "crash_files": [str], "warnings": [{"stage", "message"}]}``.
    """
    import glob
    import json
    import os

    merged = list(notes or [])
    qc = {"inputs": inputs_qc} if inputs_qc else {}
    qc_dir = os.path.join(os.path.dirname(os.path.normpath(warnings_dir)), "qc")
    for root in stage_roots:
        for path in sorted(glob.glob(os.path.join(warnings_dir, f"{root}.*.json"))):
            with open(path) as f:
                for w in json.load(f):
                    if w not in merged:
                        merged.append(w)
        for path in sorted(glob.glob(os.path.join(qc_dir, f"{root}.*.json"))):
            with open(path) as f:
                qc[os.path.basename(path).removesuffix(".json")] = json.load(f)
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    out = {"partial": bool(partial), "crash_files": list(crash_files or [])}
    with open(out_file, "w") as f:
        json.dump({**out, "warnings": merged}, f, indent=2)
    with open(os.path.join(os.path.dirname(out_file), "qc.json"), "w") as f:
        json.dump(qc, f, indent=2)
    return out_file


# ---------------------------------------------------------------------------------------
# Anatomy
# ---------------------------------------------------------------------------------------


def merge_dicts(first: dict | None, second: dict | None) -> dict:
    """``{**first, **second}`` (Function node; None counts as empty)."""
    return {**(first or {}), **(second or {})}


def init_anat_wf(
    cfg: MonkeybizConfig,
    t1w: Path,
    *,
    ctx: SinkContext,
    atlas_labels: list[str],
    ref_names: list[str],
    warnings_dir: Path | None = None,
    level: str = "full",
    use_atropos: bool = True,
    omp_nthreads: int = 1,
    name: str = "anat_wf",
    t1w_checksum: str | None = None,
    anat_meta: dict[str, Any] | None = None,
    anat_ct=None,
    no_ct_reason: str = "no CT",
) -> pe.Workflow:
    """Anatomical preprocessing, atlases and reference masks in T1w space, with sinks.

    Outputs (``outputnode``): ``t1w_preproc``, ``t1w_mask``, ``t1w_dseg``, ``t1w_tpms``
    (tissue probability maps in tissue-LUT order), ``atlases`` (``(label, dseg, lut)``),
    ``morph``, ``refs`` (``(name, mask, morph)``), ``seg_meta``
    (``{"SegmentationMethod": ...}``), ``warnings`` (list of warnings files, the
    per-stage copies when ``warnings_dir`` is given) and ``qc`` (the per-stage QC
    copies, :func:`add_stage_qc`; empty without ``warnings_dir``), and with ``anat_ct``
    ``ct2t1w_xfm`` (``Transform(CT -> T1W)`` of that CT, which the PET workflow of its
    session reuses).

    Derivatives (``sub-<label>/anat/``, no ``ses`` entity): ``desc-preproc_T1w``,
    ``desc-brain_mask`` (the refined mask), ``desc-template_mask`` (the warped template
    mask before the refinement), ``dseg``, ``label-<class>_probseg``, the two
    ``from-T1w_to-NMT31Sym`` / ``from-NMT31Sym_to-T1w`` ``_mode-image_xfm.h5``; from
    ``resampling``: ``desc-preproc_seg-<atlas>_dseg.nii.gz`` (and the LUT as ``.tsv``),
    ``desc-preproc_seg-<atlas>_morph.tsv``, ``label-<ref>_desc-ref_mask.nii.gz``,
    ``label-<ref>_desc-ref_morph.tsv``; at ``full``: ``space-NMT31Sym_desc-preproc_T1w``.

    Args:
        cfg: The subject's configuration (settings and species).
        t1w: The subject's raw T1w.
        ctx: Sink context.
        atlas_labels: Atlases to bring into T1w space (empty: none).
        ref_names: Reference regions to build (empty: none).
        warnings_dir: Where each stage's warnings are copied (:func:`add_stage_warnings`);
            the QC files go to ``qc/`` next to it (:func:`add_stage_qc`).
        level: ``--level``.
        use_atropos: ``--no-atropos`` gives False.
        omp_nthreads: Threads per ANTs call.
        name: Workflow name.
        t1w_checksum: The T1w content checksum written as ``SourceT1wChecksum`` into
            every sidecar; computed from ``t1w`` when None.
        anat_meta: Further fields for every anatomical sidecar, next to ``Sources``
            (``T1wAcquisitionTime``, ``T1wAgeAtPetYears``: :func:`t1w_age_metadata`).
        anat_ct: The subject's CT for the brain-mask clip
            (:class:`~monkeybiz.utils.bids.AnatCT`), or None.
        no_ct_reason: Without ``anat_ct``, why there is no clip (QC, sidecar, report).

    Returns:
        The workflow; ``wf.registry`` (anatomical transforms, rebased) and ``wf.uris``
        (``bids::`` URIs of the anatomical derivatives, for PET sidecars).
    """
    from monkeybiz.conf import resolve_lut
    from monkeybiz.utils.boilerplate import anat_section, clear_desc
    from monkeybiz.utils.checksum import image_content_sha256
    from monkeybiz.workflows.anat.atlases import atlas_entries, init_atlases_wf, is_subject_atlas
    from monkeybiz.workflows.anat.base import init_anat_preproc_wf
    from monkeybiz.workflows.anat.segmentation import tissue_classes
    from monkeybiz.workflows.pet.atlases_to_pet import atlas_metadata
    from monkeybiz.workflows.reports import figure_warnings_prefix, init_anat_reports_wf

    tpl = cfg.species.template
    wf = pe.Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=["t1w"]), name="inputnode")
    inputnode.inputs.t1w = str(t1w)
    outputnode = pe.Node(niu.IdentityInterface(fields=[*ANAT_OUTPUT_FIELDS, "ct2t1w_xfm"]),
                         name="outputnode")  # fmt: skip

    anat = init_anat_preproc_wf(cfg, use_atropos=use_atropos, omp_nthreads=omp_nthreads,
                                anat_ct=anat_ct, no_ct_reason=no_ct_reason)  # fmt: skip
    # The whole anatomical section (anat.md); the sub-workflows' own descriptions are
    # cleared before returning (boilerplate.clear_desc).
    wf.__desc__ = anat_section(
        cfg, ct=anat_ct is not None, use_atropos=use_atropos,
        ct_no_pet=anat_ct is not None and anat_ct.pet is None,
        atlas_labels=atlas_labels, ref_names=ref_names,
    )  # fmt: skip
    wf.registry = anat.registry.rebased(anat.name)
    seg_meta = pe.Node(
        niu.Function(function=segmentation_method, input_names=["qc_json"], output_names=["meta"]),
        name="segmentation_method",
        run_without_submitting=True,
    )
    # fmt: off
    wf.connect([
        (inputnode, anat, [("t1w", "inputnode.t1w")]),
        (anat, seg_meta, [("outputnode.qc_json", "qc_json")]),
        (anat, outputnode, [("outputnode.t1w_preproc", "t1w_preproc"),
                            ("outputnode.brain_mask", "t1w_mask"),
                            ("outputnode.dseg", "t1w_dseg"),
                            ("outputnode.probseg", "t1w_tpms")]),
        (seg_meta, outputnode, [("meta", "seg_meta")]),
    ])
    # fmt: on
    if anat_ct is not None:
        wf.connect(anat, "outputnode.ct2t1w_xfm", outputnode, "ct2t1w_xfm")

    anat_kw: dict[str, Any] = {"source_file": t1w, "dismiss_entities": ("session",)}
    uris: dict[str, Any] = {"atlas": {}, "morph": {}, "ref_mask": {}, "ref_morph": {}}

    checksum = t1w_checksum or image_content_sha256(t1w)
    # Every anatomical sidecar records the T1w orientation check (T1wOrientation), known
    # at run time; merged with a sink's own run-time fields (one node per source).
    orientation = (anat, "outputnode.orientation_meta")
    merged_meta: dict[tuple, pe.Node] = {}

    def with_orientation(meta_dict):
        if meta_dict is None:
            return orientation
        key = (meta_dict[0].name, meta_dict[1])
        if key not in merged_meta:
            node = pe.Node(
                niu.Function(function=merge_dicts, input_names=["first", "second"],
                             output_names=["out"]),
                name=f"orientation_meta_{len(merged_meta)}",
                run_without_submitting=True,
            )  # fmt: skip
            wf.connect([(meta_dict[0], node, [(meta_dict[1], "first")]),
                        (orientation[0], node, [(orientation[1], "second")])])  # fmt: skip
            merged_meta[key] = node
        return (merged_meta[key], "out")

    def sink(sink_name, in_file, ext, meta=None, meta_dict=None, **kw):
        meta = {**(meta or {}), "SourceT1wChecksum": checksum, **(anat_meta or {})}
        return add_sink(wf, sink_name, ctx, in_file=in_file, ext=ext, meta=meta,
                        meta_dict=with_orientation(meta_dict), **anat_kw, **kw)  # fmt: skip

    ds_t1w = sink(
        "ds_t1w_preproc",
        (anat, "outputnode.t1w_preproc"),
        ".nii.gz",
        sources=[t1w],
        meta={"SkullStripped": False},
        desc="preproc",
        suffix="T1w",
    )
    t1w_uri = uris["t1w_preproc"] = derivative_uri(ds_t1w)
    tpl_mask = template_path(cfg, tpl.brain_mask, tpl.registration_res_index)
    ds_tpl_mask = sink(
        "ds_t1w_template_mask",
        (anat, "outputnode.template_mask"),
        ".nii.gz",
        sources=[t1w_uri, tpl_mask],
        meta={"Type": "Brain", "Description": TEMPLATE_MASK_DESCRIPTION},
        desc="template",
        suffix="mask",
    )
    uris["t1w_template_mask"] = derivative_uri(ds_tpl_mask)
    ds_mask = sink(
        "ds_t1w_mask",
        (anat, "outputnode.brain_mask"),
        ".nii.gz",
        sources=[t1w_uri, uris["t1w_template_mask"], tpl_mask,
                 *([anat_ct.ct] if anat_ct is not None else [])],
        meta={"Type": "Brain"},
        meta_dict=(anat, "outputnode.mask_meta"),
        desc="brain",
        suffix="mask",
    )  # fmt: skip
    uris["t1w_mask"] = derivative_uri(ds_mask)
    if anat_ct is not None:
        where = f"session {anat_ct.session}" if anat_ct.session else "subject level"
        ds_ct2t1w = sink(
            "ds_ct2t1w_xfm",
            (anat, "outputnode.ct2t1w_xfm"),
            ".txt",
            sources=[anat_ct.ct, t1w_uri],
            meta={"Description": f"Registration of the CT {anat_ct.ct.name} ({where}) to "
                                 "the T1w: the registration that carries the CT cranial "
                                 "cavity onto the T1w for the brain-mask clip; the "
                                 "registration check verdict and whether the clip was "
                                 "applied are in RegistrationCheck and ClipApplied.",
                  "CT": anat_ct.to_qc()},
            meta_dict=(anat, "outputnode.ct_xfm_meta"),
            **{"from": "ct", "to": "T1w"},
            mode="image",
            suffix="xfm",
        )  # fmt: skip
        uris["ct2t1w_xfm"] = derivative_uri(ds_ct2t1w)
    ds_dseg = sink(
        "ds_dseg",
        (anat, "outputnode.dseg"),
        ".nii.gz",
        sources=[t1w_uri],
        meta_dict=(seg_meta, "meta"),
        suffix="dseg",
    )
    dseg_uri = uris["dseg"] = derivative_uri(ds_dseg)
    for i, (_, class_name) in enumerate(tissue_classes(cfg)):
        pick = pe.Node(niu.Select(index=i), name=f"select_probseg_{class_name}")
        wf.connect(anat, "outputnode.probseg", pick, "inlist")
        ds_probseg = sink(
            f"ds_probseg_{class_name}",
            (pick, "out"),
            ".nii.gz",
            sources=[t1w_uri],
            meta_dict=(seg_meta, "meta"),
            label=class_name,
            suffix="probseg",
        )
        uris.setdefault("probseg", {})[class_name] = derivative_uri(ds_probseg)
    xfm_uris = {}
    for field, src, dst in (("anat2std_xfm", T1W, NMT), ("std2anat_xfm", NMT, T1W)):
        ds = sink(
            f"ds_{field}",
            (anat, f"outputnode.{field}"),
            ".h5",
            sources=[t1w_uri, template_path(cfg, tpl.t1w_brain, tpl.registration_res_index)],
            suffix="xfm",
            mode="image",
            **{"from": src.name, "to": dst.name},
        )
        xfm_uris[field] = derivative_uri(ds)
    if at_level(level, "full"):
        sink(
            "ds_t1w_std",
            (anat, "outputnode.t1w_std"),
            ".nii.gz",
            sources=[t1w_uri, xfm_uris["anat2std_xfm"]],
            meta={"SkullStripped": False},
            space=tpl.id,
            desc="preproc",
            suffix="T1w",
        )

    reports = init_anat_reports_wf(cfg, ctx=ctx, t1w=t1w,
                                   warnings_prefix=figure_warnings_prefix(warnings_dir, name))
    # fmt: off
    wf.connect([
        (anat, reports, [("outputnode.t1w_preproc", "inputnode.t1w_preproc"),
                         ("outputnode.brain_mask", "inputnode.t1w_mask"),
                         ("outputnode.template_mask", "inputnode.template_mask"),
                         ("outputnode.dseg", "inputnode.t1w_dseg"),
                         ("outputnode.qc_json", "inputnode.anat_qc")]),
    ])
    # fmt: on
    connect_transform(wf, wf.registry, T1W, NMT, reports, "inputnode.anat2std_xfm")

    warnings = pe.Node(niu.Merge(2), name="merge_warnings")
    wf.connect(*add_stage_warnings(wf, (anat, "outputnode.warnings_json"), warnings_dir),
               warnings, "in1")  # fmt: skip
    wf.connect(warnings, "out", outputnode, "warnings")
    qc = None
    if warnings_dir is None:
        outputnode.inputs.qc = []
    else:
        qc = pe.Node(niu.Merge(2), name="merge_qc")
        wf.connect(*add_stage_qc(wf, (anat, "outputnode.qc_json"), warnings_dir), qc, "in1")
        wf.connect(qc, "out", outputnode, "qc")

    if atlas_labels:
        entries = atlas_entries(cfg, atlas_labels)
        atlases = init_atlases_wf(cfg, atlas_labels, wf.registry, omp_nthreads=omp_nthreads)
        connect_transform(wf, wf.registry, NMT, T1W, atlases, "inputnode.std2anat_xfm")
        # fmt: off
        wf.connect([
            (anat, atlases, [("outputnode.t1w_preproc", "inputnode.t1w_preproc"),
                             ("outputnode.dseg", "inputnode.dseg"),
                             ("outputnode.brain_mask", "inputnode.brain_mask")]),
            (atlases, outputnode, [("outputnode.atlases", "atlases"),
                                   ("outputnode.morph", "morph")]),
        ])
        # fmt: on
        for i, entry in enumerate(entries):
            label = entry.label
            subject_atlas = is_subject_atlas(entry)
            origin = (
                dseg_uri
                if subject_atlas
                else template_path(cfg, entry.file, tpl.atlas_res_index)
            )
            pick_dseg = pe.Node(niu.Select(index=i), name=f"select_dseg_{label}")
            pick_morph = pe.Node(niu.Select(index=i), name=f"select_morph_{label}")
            wf.connect(atlases, "outputnode.dseg", pick_dseg, "inlist")
            wf.connect(atlases, "outputnode.morph", pick_morph, "inlist")
            extra = {"meta_dict": (seg_meta, "meta")} if subject_atlas else {}
            ds_atlas = sink(
                f"ds_atlas_{label}",
                (pick_dseg, "out"),
                ".nii.gz",
                sources=[t1w_uri, origin, *([] if subject_atlas else [xfm_uris["std2anat_xfm"]])],
                meta=atlas_metadata(cfg, label),
                desc="preproc",
                seg=label,
                suffix="dseg",
                **extra,
            )
            uris["atlas"][label] = derivative_uri(ds_atlas)
            sink(
                f"ds_lut_{label}",
                str(resolve_lut(entry.lut)),
                ".tsv",
                sidecar=False,
                desc="preproc",
                seg=label,
                suffix="dseg",
            )
            ds_morph = sink(
                f"ds_morph_{label}",
                (pick_morph, "out"),
                ".tsv",
                # the tissue table's wholebrain row is the brain-mask volume
                sources=[uris["atlas"][label], *([uris["t1w_mask"]] if subject_atlas else [])],
                meta=atlas_metadata(cfg, label),
                desc="preproc",
                seg=label,
                suffix="morph",
            )
            uris["morph"][label] = derivative_uri(ds_morph)

    if ref_names:
        connect_refmasks(
            wf,
            cfg,
            ref_names,
            wf.registry,
            (anat, {"t1w_preproc": "outputnode.t1w_preproc", "dseg": "outputnode.dseg",
                    "probseg": "outputnode.probseg"}),  # fmt: skip
            outputnode,
            sink,
            uris,
            t1w_uri,
            {"meta_dict": (seg_meta, "meta")},
            warnings,
            qc,
            warnings_dir,
            omp_nthreads,
        )
    else:
        outputnode.inputs.refs = []
    if not atlas_labels:
        outputnode.inputs.atlases = []
        outputnode.inputs.morph = []

    clear_desc(wf)
    wf.uris = uris
    return wf


def connect_refmasks(
    wf: pe.Workflow,
    cfg: MonkeybizConfig,
    ref_names: list[str],
    registry: TransformRegistry,
    source: tuple,
    outputnode: pe.Node,
    sink: Any,
    uris: dict,
    t1w_uri: str,
    seg_kw: dict,
    warnings: pe.Node,
    qc: pe.Node | None,
    warnings_dir: Path | None,
    omp_nthreads: int,
) -> pe.Workflow:
    """Build the reference masks in ``wf``, sink them and record their warnings and QC.

    Shared by :func:`init_anat_wf` and, when the species definition of a reused study differs,
    :func:`init_anat_reuse_wf`.

    Args:
        wf: The anatomical workflow.
        cfg: The subject's configuration (settings and species).
        ref_names: Reference regions.
        registry: Holds ``Transform(NMT -> T1W)`` (the ``std2anat`` transform).
        source: ``(node, {"t1w_preproc": field, "dseg": field, "probseg": field})``.
        outputnode: Receives ``refs``.
        sink: The workflow's sink function (``sink(name, in_file, ext, meta=None, **kw)``).
        uris: The workflow's ``uris`` (``dseg`` and ``probseg`` read, ``ref_mask`` and
            ``ref_morph`` filled).
        t1w_uri: ``bids::`` URI of the preprocessed T1w.
        seg_kw: Sink keywords of the files built from the subject segmentation
            (``meta_dict`` of the segmentation method, or ``meta``).
        warnings: ``Merge`` node whose ``in2`` takes the warnings.
        qc: ``Merge`` node whose ``in2`` takes the QC copy, or None.
        warnings_dir: Per-stage warnings folder.
        omp_nthreads: Threads per ANTs call.

    Returns:
        The reference-mask workflow.
    """
    from monkeybiz.workflows.anat.atlases import atlas_entries, is_subject_atlas
    from monkeybiz.workflows.anat.refmasks import (
        WM_CLASS,
        init_refmasks_wf,
        region_atlases,
        uses_subject_segmentation,
    )
    from monkeybiz.workflows.pet.atlases_to_pet import ref_metadata

    tpl = cfg.species.template
    node, fields = source
    refmasks = init_refmasks_wf(cfg, ref_names, registry, omp_nthreads=omp_nthreads)
    connect_transform(wf, registry, NMT, T1W, refmasks, "inputnode.std2anat_xfm")
    # fmt: off
    wf.connect([
        (node, refmasks, [(fields["t1w_preproc"], "inputnode.t1w_preproc"),
                          (fields["dseg"], "inputnode.dseg"),
                          (fields["probseg"], "inputnode.probseg")]),
        (refmasks, outputnode, [("outputnode.refs", "refs")]),
    ])
    # fmt: on
    wf.connect(
        *add_stage_warnings(wf, (refmasks, "outputnode.warnings_json"), warnings_dir),
        warnings,
        "in2",
    )
    if qc is not None:
        wf.connect(*add_stage_qc(wf, (refmasks, "outputnode.qc_json"), warnings_dir),
                   qc, "in2")  # fmt: skip
    regions = cfg.species.reference_regions
    for i, ref in enumerate(dict.fromkeys(ref_names)):
        origins = []
        for atlas in region_atlases(regions[ref]):
            (entry,) = atlas_entries(cfg, [atlas])
            origins.append(
                uris["dseg"]
                if is_subject_atlas(entry)
                else template_path(cfg, entry.file, tpl.atlas_res_index)
            )
        if regions[ref].type == "probseg":  # the thresholded class probability map
            origins.append(uris["probseg"][regions[ref]["class"]])
        if regions[ref].type == "recipe":  # WM probability (semiovale: and the ventricles)
            origins.append(uris["probseg"][WM_CLASS])
            if regions[ref].get("above_ventricles"):
                origins.append(template_path(cfg, tpl.ventricle_mask, tpl.atlas_res_index))
        seg = dict(seg_kw) if uses_subject_segmentation(cfg, ref) else {}
        meta = {**ref_metadata(cfg, ref), **seg.pop("meta", {})}
        pick_mask = pe.Node(niu.Select(index=i), name=f"select_refmask_{ref}")
        pick_morph = pe.Node(niu.Select(index=i), name=f"select_refmorph_{ref}")
        wf.connect(refmasks, "outputnode.mask", pick_mask, "inlist")
        wf.connect(refmasks, "outputnode.morph", pick_morph, "inlist")
        ds_ref = sink(
            f"ds_refmask_{ref}",
            (pick_mask, "out"),
            ".nii.gz",
            sources=[t1w_uri, *dict.fromkeys(origins)],
            meta=meta,
            label=ref,
            desc="ref",
            suffix="mask",
            **seg,
        )
        uris["ref_mask"][ref] = derivative_uri(ds_ref)
        ds_refmorph = sink(
            f"ds_refmorph_{ref}",
            (pick_morph, "out"),
            ".tsv",
            sources=[uris["ref_mask"][ref]],
            meta=meta,
            label=ref,
            desc="ref",
            suffix="morph",
            **seg,
        )
        uris["ref_morph"][ref] = derivative_uri(ds_refmorph)
    return refmasks



# ---------------------------------------------------------------------------------------
# Reused anatomy (--anat-derivatives)
# ---------------------------------------------------------------------------------------

REUSE_OUTPUT_FIELDS = [*ANAT_OUTPUT_FIELDS, "anat2std_xfm", "std2anat_xfm", "template_mask"]
#: Outputs of a reused subject that come from the rebuilt reference masks, not the copy.
REBUILT_FIELDS = ("refs", "warnings", "qc")


def init_anat_reuse_wf(
    cfg: MonkeybizConfig,
    match,
    subject: str,
    *,
    ctx: SinkContext,
    atlas_labels: list[str],
    ref_names: list[str],
    warnings_dir: Path | None = None,
    name: str = "anat_wf",
    t1w: Path | None = None,
    omp_nthreads: int = 1,
    anat_meta: dict[str, Any] | None = None,
) -> pe.Workflow:
    """Stand in for :func:`init_anat_wf` with another study's anatomical derivatives.

    One ``anat_reuse`` node (:func:`reuse_anat_outputs`) copies the matched source
    subject's anatomical derivatives under ``subject``
    (:func:`~monkeybiz.utils.anat_reuse.copy_anat_derivatives`), with the source run's
    anatomical QC and warnings, and returns the copied files in the fields of
    :func:`init_anat_wf`'s ``outputnode`` plus the two template transforms and the
    copied ``desc-template_mask`` (``None`` when the source has none). Nothing is
    recomputed: ``t1w_tpms`` are the copied ``probseg`` images in tissue-class order,
    ``atlases`` pair each copied ``desc-preproc_seg-<atlas>_dseg`` with its copied LUT,
    ``seg_meta`` is the source ``dseg.json`` ``SegmentationMethod``.

    When the source's species definition differs from this run's
    (``match.species_change``), the reference masks are not copied but rebuilt
    from the copies (:func:`_rebuild_refmasks`), since their definitions live in that
    definition; the reuse warnings then name the change.

    Args:
        cfg: The subject's configuration (settings and species).
        match: The :class:`~monkeybiz.utils.anat_reuse.AnatMatch`.
        subject: This run's subject label.
        ctx: Sink context (output directory).
        atlas_labels: Atlases the PET workflows need.
        ref_names: Reference regions the PET workflows need.
        warnings_dir: This run's per-stage warnings folder.
        name: Workflow name (``anat_wf``, so the session logs keep their stage names).
        t1w: This subject's raw T1w (the report figures' entities).
        omp_nthreads: Threads per ANTs call (the reference-mask rebuild only).
        anat_meta: This run's ``T1wAcquisitionTime`` and ``T1wAgeAtPetYears``
            (:func:`t1w_age_metadata`), written into the copied sidecars in place of the
            source study's (whose PET is not this study's).

    Returns:
        The workflow, with ``registry`` (the copied transforms, as ``WorkflowOutput`` of
        ``outputnode``) and ``uris`` (``bids::`` URIs of the copies) as
        :func:`init_anat_wf`.

    Raises:
        ValueError: The copies would miss a file the PET workflows need.
    """
    import json

    from monkeybiz.utils.anat_reuse import anat_roles, match_to_dict, planned_files
    from monkeybiz.utils.boilerplate import anat_section, clear_desc
    from monkeybiz.workflows.anat.segmentation import tissue_classes

    planned = planned_files(match, ctx.output_dir, subject)
    rebuild = bool(match.species_change and ref_names)
    roles, missing = anat_roles(
        [dst for _, dst in planned], cfg, atlas_labels, [] if rebuild else ref_names
    )
    if missing:
        raise ValueError(
            f"sub-{subject}: reused anatomy from {match.describe()} misses {', '.join(missing)}"
        )
    source_of = {dst: src for src, dst in planned}
    seg_meta = {}
    dseg_json = source_of[roles["t1w_dseg"]].with_name(
        source_of[roles["t1w_dseg"]].name.replace(".nii.gz", ".json")
    )
    if dseg_json.is_file():
        method = json.loads(dseg_json.read_text()).get("SegmentationMethod")
        seg_meta = {"SegmentationMethod": method} if method else {}

    def rel(path: Path) -> str:
        return path.relative_to(ctx.output_dir).as_posix()

    outputs = {
        "t1w_preproc": str(roles["t1w_preproc"]),
        "t1w_mask": str(roles["t1w_mask"]),
        "t1w_dseg": str(roles["t1w_dseg"]),
        "t1w_tpms": [str(p) for p in roles["t1w_tpms"]],
        "atlases": [(label, str(roles["atlases"][label][0]), str(roles["atlases"][label][1]))
                    for label in atlas_labels],  # fmt: skip
        "morph": [str(roles["atlases"][label][2]) for label in atlas_labels],
        "refs": [] if rebuild else [
            (ref, str(roles["refs"][ref][0]), str(roles["refs"][ref][1])) for ref in ref_names
        ],
        "seg_meta": seg_meta,
        "anat2std_xfm": str(roles["anat2std_xfm"]),
        "std2anat_xfm": str(roles["std2anat_xfm"]),
    }
    # The copied template mask (anatomy made since the brain-mask refinement): a second
    # contour of the Brain mask panel. It reaches the figures through the graph, once the
    # copy has run; as a build-time path it would have to exist before the copy.
    template_mask = next((dst for _, dst in planned
                          if dst.name.endswith("_desc-template_mask.nii.gz")), None)  # fmt: skip
    if template_mask is not None:
        outputs["template_mask"] = str(template_mask)

    wf = pe.Workflow(name=name)
    # The source run's processing, described with this run's settings (anat.md).
    wf.__desc__ = anat_section(cfg, atlas_labels=atlas_labels, ref_names=ref_names,
                               reused_version=str(match.study.version),
                               subject=subject)  # fmt: skip
    reuse = pe.Node(
        niu.Function(
            function=reuse_anat_outputs,
            input_names=["match", "output_dir", "subject", "warnings_dir", "outputs",
                         "anat_meta"],
            output_names=REUSE_OUTPUT_FIELDS,
        ),
        name="anat_reuse",
        run_without_submitting=True,
        overwrite=True,  # writes into the output directory: never skipped as cached
    )
    reuse.inputs.match = match_to_dict(match)
    reuse.inputs.output_dir = str(ctx.output_dir)
    reuse.inputs.subject = subject
    reuse.inputs.warnings_dir = str(warnings_dir) if warnings_dir is not None else None
    reuse.inputs.outputs = outputs
    reuse.inputs.anat_meta = dict(anat_meta or {})
    outputnode = pe.Node(niu.IdentityInterface(fields=REUSE_OUTPUT_FIELDS), name="outputnode")
    direct = [f for f in REUSE_OUTPUT_FIELDS if not rebuild or f not in REBUILT_FIELDS]
    wf.connect([(reuse, outputnode, [(f, f) for f in direct])])

    def xfm_registry(node: str) -> TransformRegistry:
        registry = TransformRegistry()
        for src, dst, fld in ((T1W, NMT, "anat2std_xfm"), (NMT, T1W, "std2anat_xfm")):
            registry.add(Transform(src=src, dst=dst, path=WorkflowOutput(node, fld),
                                   kind="nonlinear", convention="itk", invertible=False,
                                   label_safe=True))  # fmt: skip
        return registry

    wf.registry = xfm_registry("outputnode")
    if rebuild:
        _rebuild_refmasks(wf, cfg, match, subject, ctx, ref_names, reuse, outputnode,
                          roles, seg_meta, xfm_registry(reuse.name), warnings_dir, t1w,
                          omp_nthreads)  # fmt: skip

    from monkeybiz.workflows.reports import figure_warnings_prefix, init_anat_reports_wf

    reports = init_anat_reports_wf(
        cfg, ctx=ctx, t1w=t1w or f"sub-{subject}/anat/sub-{subject}_T1w.nii.gz",
        warnings_prefix=figure_warnings_prefix(warnings_dir, name),
        with_template_mask=template_mask is not None,
    )
    if template_mask is not None:
        wf.connect(reuse, "template_mask", reports, "inputnode.template_mask")
        # the copied QC (its brain_volume entry) gives the search-start panel its start
        wf.connect(reuse, "qc", reports, "inputnode.anat_qc")
    # fmt: off
    wf.connect([
        (outputnode, reports, [("t1w_preproc", "inputnode.t1w_preproc"),
                               ("t1w_mask", "inputnode.t1w_mask"),
                               ("t1w_dseg", "inputnode.t1w_dseg")]),
    ])
    # fmt: on
    connect_transform(wf, wf.registry, T1W, NMT, reports, "inputnode.anat2std_xfm")

    clear_desc(wf)
    uris: dict[str, Any] = wf.uris if rebuild else {}
    uris.update({
        "t1w_preproc": f"bids::{rel(roles['t1w_preproc'])}",
        "t1w_mask": f"bids::{rel(roles['t1w_mask'])}",
        "dseg": f"bids::{rel(roles['t1w_dseg'])}",
        "probseg": {name: f"bids::{rel(path)}"
                    for (_, name), path in zip(tissue_classes(cfg), roles["t1w_tpms"],
                                               strict=True)},  # fmt: skip
        "atlas": {k: f"bids::{rel(v[0])}" for k, v in roles["atlases"].items()},
        "morph": {k: f"bids::{rel(v[2])}" for k, v in roles["atlases"].items()},
    })  # fmt: skip
    if not rebuild:
        uris["ref_mask"] = {k: f"bids::{rel(v[0])}" for k, v in roles["refs"].items()}
        uris["ref_morph"] = {k: f"bids::{rel(v[1])}" for k, v in roles["refs"].items()}
    wf.uris = uris
    return wf


def _rebuild_refmasks(
    wf: pe.Workflow,
    cfg: MonkeybizConfig,
    match,
    subject: str,
    ctx: SinkContext,
    ref_names: list[str],
    reuse: pe.Node,
    outputnode: pe.Node,
    roles: dict,
    seg_meta: dict,
    registry: TransformRegistry,
    warnings_dir: Path | None,
    t1w: Path | None,
    omp_nthreads: int,
) -> None:
    """Rebuild the reference masks of a reused subject (the species definition changed).

    :func:`connect_refmasks` on the copied ``t1w_preproc``, ``dseg``, ``probseg`` and
    ``std2anat`` transform (read from the ``anat_reuse`` node, whose files exist once it
    has run); the masks are sunk like a fresh run's. ``warnings`` and ``qc`` of the
    outputnode are the reuse node's lists plus the reference-mask stage's copies.
    """
    from monkeybiz.workflows.anat.segmentation import tissue_classes

    def rel(path: Path) -> str:
        return path.relative_to(ctx.output_dir).as_posix()

    raw = t1w or f"sub-{subject}/anat/sub-{subject}_T1w.nii.gz"
    anat_kw: dict[str, Any] = {"source_file": raw, "dismiss_entities": ("session",)}

    def sink(sink_name, in_file, ext, meta=None, **kw):
        meta = {**(meta or {}), "SourceT1wChecksum": match.checksum,
                **(getattr(reuse.inputs, "anat_meta", None) or {})}  # fmt: skip
        return add_sink(wf, sink_name, ctx, in_file=in_file, ext=ext, meta=meta, **anat_kw, **kw)

    wf.uris = {
        "dseg": f"bids::{rel(roles['t1w_dseg'])}",
        "probseg": {name: f"bids::{rel(path)}"
                    for (_, name), path in zip(tissue_classes(cfg), roles["t1w_tpms"],
                                               strict=True)},  # fmt: skip
        "ref_mask": {},
        "ref_morph": {},
    }
    warnings = pe.Node(niu.Merge(2), name="merge_warnings")
    wf.connect(reuse, "warnings", warnings, "in1")
    wf.connect(warnings, "out", outputnode, "warnings")
    qc = None
    if warnings_dir is None:
        outputnode.inputs.qc = []
    else:
        qc = pe.Node(niu.Merge(2), name="merge_qc")
        wf.connect(reuse, "qc", qc, "in1")
        wf.connect(qc, "out", outputnode, "qc")
    connect_refmasks(
        wf,
        cfg,
        ref_names,
        registry,
        (reuse, {"t1w_preproc": "t1w_preproc", "dseg": "t1w_dseg", "probseg": "t1w_tpms"}),
        outputnode,
        sink,
        wf.uris,
        f"bids::{rel(roles['t1w_preproc'])}",
        {"meta": dict(seg_meta)},
        warnings,
        qc,
        warnings_dir,
        omp_nthreads,
    )


# Re-executed by Nipype from its source: builtin annotations only, imports in the body.
def reuse_anat_outputs(
    match: dict, output_dir: str, subject: str, warnings_dir, outputs: dict,
    anat_meta: dict | None = None,
) -> tuple:  # fmt: skip
    """Copy the matched anatomy and return :func:`init_anat_reuse_wf`'s output fields.

    ``outputs`` holds the destination paths computed at build time; ``warnings`` and
    ``qc`` are the per-stage copies written into this run's log folders; ``template_mask``
    is ``None`` only for a plan without one, which an accepted source never is (a source
    without ``desc-template_mask`` is refused in :mod:`monkeybiz.utils.anat_reuse`).
    """
    import glob
    import os

    from monkeybiz.utils.anat_reuse import copy_anat_derivatives, match_from_dict

    copy_anat_derivatives(match_from_dict(match), output_dir, subject, warnings_dir,
                          anat_meta=anat_meta)  # fmt: skip
    warnings, qc = [], []
    if warnings_dir:
        warnings = sorted(glob.glob(os.path.join(warnings_dir, "anat_wf.*.json")))
        qc_dir = os.path.join(os.path.dirname(os.path.normpath(warnings_dir)), "qc")
        qc = sorted(glob.glob(os.path.join(qc_dir, "anat_wf.*.json")))
    fields = ["t1w_preproc", "t1w_mask", "t1w_dseg", "t1w_tpms", "atlases", "morph", "refs",
              "seg_meta"]  # fmt: skip
    return (*(outputs[f] for f in fields), warnings, qc,
            outputs["anat2std_xfm"], outputs["std2anat_xfm"],
            outputs.get("template_mask"))  # fmt: skip
