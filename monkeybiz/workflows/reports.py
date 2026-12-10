"""Per-stage report workflows: the image reportlets of ``sub-<label>.html``.

Each builder returns a small workflow (``*_reports_wf``) that receives one stage's
outputs through its ``inputnode``, draws the figures with the interfaces of
:mod:`monkeybiz.interfaces.reports` (or niworkflows' and PETPrep's own reportlet
interfaces) and writes them to ``<out>/sub-<label>/figures/`` with PETPrep's sink
(``datatype="figures"``, no sidecar). Names come from
:data:`monkeybiz.reports.core.REPORTLETS`, the same list the report config queries and
``--reports-only`` rebuilds from.

* :func:`init_anat_reports_wf`: brain mask over the T1w (``desc-brain_mask``), the top
  of the brain (``desc-vertex_T1w``), the brain extraction's search start
  (``desc-searchstart_T1w``), tissue segmentation
  (``dseg``) and normalisation flicker (``space-<template>_T1w``);
* :func:`init_motion_reports_wf`: PETPrep's HMC animation (``desc-hmc_pet``) and the
  motion and FD traces (``desc-motion_pet``, from the confounds); built only when HMC ran
  on a multi-frame series (with HMC off the report has no Head motion section);
* :func:`init_coreg_reports_wf`: petref over T1w flicker (``desc-coreg_pet``) and, with a
  CT, the CT over T1w flicker (``desc-ct_pet``);
* :func:`init_atlas_reports_wf`: each atlas's regions on the PET grid
  (``desc-atlasrois_seg-<atlas>_pet``) and the reference regions (``desc-ref_pet``),
  over the petref and, on hover, over the T1w resampled onto the PET grid;
* :func:`init_tac_reports_wf`: each atlas's TACs with the reference regions
  (``desc-tacs_seg-<atlas>_pet``).

Transforms reach these workflows through their ``inputnode`` from the registry of the
calling workflow (``Transform(T1W -> template)``, ``Transform(CT -> T1W)``,
``Transform(T1W -> PETREF)``).

No figure fails the run: every plotting node is a guarded interface
(:class:`~monkeybiz.interfaces.reports.FigureGuard`; niworkflows' and PETPrep's through
:mod:`monkeybiz.interfaces.reportlets`) that writes a placeholder panel on error. Given
``warnings_prefix`` (``<run warnings folder>/<stage root>.``, :func:`figure_warnings_prefix`),
each node also writes its ``warnings.json`` entry to
``<prefix><report workflow>.<node>.json``, which the session log merges like any stage's
warnings. Every figure sink reruns in every run (``overwrite``), because each run first
clears the figures it will remake (:func:`clear_run_figures`).
"""

from __future__ import annotations

from pathlib import Path

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig
from monkeybiz.interfaces.bids import SinkContext, add_sink

_RPT = {"mem_gb": 1.0}


def figure_warnings_prefix(warnings_dir: str | Path | None, root: str) -> str | None:
    """``<warnings_dir>/<root>.``: where the figure nodes of stage root ``root`` (the
    anatomical or a PET workflow) write their warnings; None without ``warnings_dir``."""
    return None if warnings_dir is None else f"{Path(warnings_dir) / root}."


def _guard(wf: pe.Workflow, node: pe.Node, figure: str, warnings_prefix: str | None) -> None:
    """Name ``node``'s figure and, with ``warnings_prefix``, its warnings file."""
    node.inputs.figure = figure
    if warnings_prefix:
        node.inputs.warnings_file = f"{warnings_prefix}{wf.name}.{node.name}.json"


def _sink(wf, name, ctx, source, source_file, reportlet, template=None, **extra):
    from monkeybiz.reports.core import REPORTLETS, reportlet_entities

    dismiss = ("session",) if REPORTLETS[reportlet]["kind"] == "anat" else ()
    sink = add_sink(wf, name, ctx, in_file=source, source_file=source_file,
                    ext=REPORTLETS[reportlet]["ext"], sidecar=False, dismiss_entities=dismiss,
                    **reportlet_entities(reportlet, template, **extra))  # fmt: skip
    sink.overwrite = True  # the run cleared its figures (clear_run_figures): always rewrite
    return sink


def clear_run_figures(
    output_dir: str | Path, subject: str, sessions: list[str | None]
) -> list[Path]:
    """Delete the figures a run of ``subject`` will remake, before it starts.

    The anatomical reportlets (every name not ending in ``_pet``) and the PET ones of
    every session in ``sessions`` (None: a dataset without sessions, whose PET
    reportlets are all the subject's); the PET reportlets of the subject's other sessions
    stay. A figure left over from an earlier run into the same output (a CT panel after a
    ``--no-ct-init`` rerun) would otherwise be shown as this run's. The text reportlets
    are rewritten at assembly anyway.

    Returns:
        The files deleted.
    """
    figures = Path(output_dir) / f"sub-{subject}" / "figures"
    if not figures.is_dir():
        return []
    prefixes = [f"sub-{subject}_ses-{s}_" for s in sessions if s]
    removed = []
    for path in sorted(figures.iterdir()):
        if not path.is_file():
            continue
        if "_desc-surrogatect_" in path.name:  # made by pass 2, not remade by pass 3
            continue
        pet = path.name.split(".")[0].endswith("_pet")
        if not pet or None in sessions or path.name.startswith(tuple(prefixes)):
            path.unlink()
            removed.append(path)
    return removed


def init_anat_reports_wf(
    cfg: MonkeybizConfig,
    *,
    ctx: SinkContext,
    t1w: str | Path,
    name: str = "anat_reports_wf",
    warnings_prefix: str | None = None,
    with_template_mask: bool = True,
) -> pe.Workflow:
    """Anatomical figures. Inputs: ``t1w_preproc``, ``t1w_mask``, ``template_mask`` (the
    warped template mask before the refinement, a second contour of the Brain mask panel;
    left unconnected for reused anatomy, which then shows the final mask alone),
    ``t1w_dseg``, ``anat2std_xfm`` and ``anat_qc`` (the anatomical QC files, whose
    ``brain_volume_qc.json`` gives the search start of the search-start panel).

    Args:
        cfg: Configuration (the species' template files and tissue LUT).
        ctx: Sink context.
        t1w: The raw T1w (the figures' entities, without ``ses``).
        name: Workflow name.
        warnings_prefix: :func:`figure_warnings_prefix` (module docstring).
        with_template_mask: Draw the Brain mask panel with the template mask's contour
            too (``inputnode.template_mask`` connected), the search-start panel
            (:class:`~monkeybiz.interfaces.reports.SearchStartRPT`) and the vertex panel
            (:class:`~monkeybiz.interfaces.reports.VertexRPT`); False shows the final
            mask alone (niworkflows' ``SimpleShowMaskRPT``) and neither panel.
    """
    from monkeybiz.conf import resolve_lut
    from monkeybiz.interfaces.reportlets import SafeShowMaskRPT
    from monkeybiz.interfaces.reports import (
        BRAIN_MASK_NAME,
        TEMPLATE_MASK_NAME,
        LabelContoursRPT,
        NormalisationRPT,
        SearchStartRPT,
        VertexRPT,
    )
    from monkeybiz.utils.templates import template_path
    from monkeybiz.workflows.anat.atlases import is_subject_atlas

    tpl = cfg.species.template
    wf = pe.Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(fields=["t1w_preproc", "t1w_mask", "template_mask", "t1w_dseg",
                                      "anat2std_xfm", "anat_qc"]),
        name="inputnode",
    )  # fmt: skip
    if with_template_mask:  # the final mask (red) over the template mask
        mask_rpt = pe.Node(
            LabelContoursRPT(brain_name=BRAIN_MASK_NAME, mask_names=[TEMPLATE_MASK_NAME]),
            name="mask_rpt", **_RPT,
        )  # fmt: skip
    else:
        mask_rpt = pe.Node(SafeShowMaskRPT(), name="mask_rpt", **_RPT)
    tissue = next(a for a in cfg.species.atlases if is_subject_atlas(a))
    seg_rpt = pe.Node(LabelContoursRPT(lut_file=str(resolve_lut(tissue.lut))), name="seg_rpt",
                      **_RPT)  # fmt: skip
    norm_rpt = pe.Node(
        NormalisationRPT(
            template_t1w=str(template_path(cfg, tpl.t1w, tpl.registration_res_index)),
            template_mask=str(template_path(cfg, tpl.brain_mask, tpl.registration_res_index)),
        ),
        name="norm_rpt",
        **_RPT,
    )
    _guard(wf, mask_rpt, "brainmask", warnings_prefix)
    _guard(wf, seg_rpt, "dseg", warnings_prefix)
    _guard(wf, norm_rpt, "normalisation", warnings_prefix)
    if with_template_mask:
        # fmt: off
        wf.connect([
            (inputnode, mask_rpt, [("t1w_preproc", "in_file"), ("t1w_mask", "brain_mask"),
                                   ("template_mask", "in_masks"),
                                   ("template_mask", "bbox_mask")]),
        ])
        # fmt: on
        search_rpt = pe.Node(SearchStartRPT(), name="search_start_rpt", **_RPT)
        _guard(wf, search_rpt, "searchstart", warnings_prefix)
        wf.connect([(inputnode, search_rpt, [("t1w_preproc", "t1w"),
                                             ("template_mask", "template_mask"),
                                             ("anat_qc", "qc_files")])])  # fmt: skip
        _sink(wf, "ds_report_searchstart", ctx, (search_rpt, "out_report"), t1w, "searchstart")
        vertex_rpt = pe.Node(VertexRPT(), name="vertex_rpt", **_RPT)
        _guard(wf, vertex_rpt, "vertex", warnings_prefix)
        wf.connect([(inputnode, vertex_rpt, [("t1w_preproc", "t1w"), ("t1w_mask", "brain_mask"),
                                             ("template_mask", "template_mask")])])  # fmt: skip
        _sink(wf, "ds_report_vertex", ctx, (vertex_rpt, "out_report"), t1w, "vertex")
    else:
        wf.connect([(inputnode, mask_rpt, [("t1w_preproc", "background_file"),
                                           ("t1w_mask", "mask_file")])])  # fmt: skip
    # fmt: off
    wf.connect([
        (inputnode, seg_rpt, [("t1w_preproc", "in_file"), ("t1w_dseg", "in_dseg"),
                              ("t1w_mask", "brain_mask")]),
        (inputnode, norm_rpt, [("t1w_preproc", "t1w"), ("t1w_mask", "t1w_mask"),
                               ("anat2std_xfm", "anat2std_xfm")]),
    ])
    # fmt: on
    _sink(wf, "ds_report_brainmask", ctx, (mask_rpt, "out_report"), t1w, "brainmask")
    _sink(wf, "ds_report_dseg", ctx, (seg_rpt, "out_report"), t1w, "dseg")
    _sink(wf, "ds_report_norm", ctx, (norm_rpt, "out_report"), t1w, "normalisation", tpl.id)
    return wf


def init_motion_reports_wf(
    cfg: MonkeybizConfig,
    *,
    ctx: SinkContext,
    pet_file: str | Path,
    frame_starts: list[float],
    frame_durations: list[float],
    with_confounds: bool,
    name: str = "motion_reports_wf",
    warnings_prefix: str | None = None,
) -> pe.Workflow:
    """Head-motion figures, for a series whose HMC ran. Inputs: ``pet_native`` (the
    corrected series) and ``confounds_file``.

    PETPrep's ``MotionPlot`` (original: the raw series ``pet_file``) always; the traces
    (:class:`~monkeybiz.interfaces.reports.MotionTracesRPT`) when ``with_confounds``.
    ``warnings_prefix``: :func:`figure_warnings_prefix`.
    """
    from monkeybiz.interfaces.reports import MotionTracesRPT

    wf = pe.Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=["pet_native", "confounds_file"]),
                        name="inputnode")  # fmt: skip
    from monkeybiz.interfaces.reportlets import SafeMotionPlot

    motion_plot = pe.Node(SafeMotionPlot(original_pet=str(pet_file)), name="motion_plot",
                          mem_gb=2.0)  # fmt: skip
    _guard(wf, motion_plot, "hmc", warnings_prefix)
    wf.connect(inputnode, "pet_native", motion_plot, "corrected_pet")
    if with_confounds:
        wf.connect(inputnode, "confounds_file", motion_plot, "fd_file")
    _sink(wf, "ds_report_hmc", ctx, (motion_plot, "svg_file"), pet_file, "hmc")
    if with_confounds:
        traces = pe.Node(
            MotionTracesRPT(
                frame_starts=[float(v) for v in frame_starts],
                frame_durations=[float(v) for v in frame_durations],
                fd_threshold_mm=float(cfg.settings.fd_threshold_mm),
            ),
            name="motion_traces",
            **_RPT,
        )
        _guard(wf, traces, "motion", warnings_prefix)
        wf.connect(inputnode, "confounds_file", traces, "confounds_file")
        _sink(wf, "ds_report_motion", ctx, (traces, "out_report"), pet_file, "motion")
    return wf


def init_coreg_reports_wf(
    cfg: MonkeybizConfig,
    *,
    ctx: SinkContext,
    pet_file: str | Path,
    with_ct: bool,
    name: str = "coreg_reports_wf",
    warnings_prefix: str | None = None,
    surrogate: bool = False,
) -> pe.Workflow:
    """Coregistration figures. Inputs: ``t1w_preproc``, ``t1w_mask``, ``petref_t1w``
    (the petref on the T1w grid), and with a CT ``ct_preproc`` and ``ct2t1w_xfm``.
    ``warnings_prefix``: :func:`figure_warnings_prefix`. With ``surrogate`` the coregistration
    figure is sunk a second time as the ``surrogatepet`` panel of the Surrogate anatomy
    section (no second figure node)."""
    from monkeybiz.interfaces.reportlets import SafeBeforeAfterRPT
    from monkeybiz.interfaces.reports import CTOverlayRPT

    wf = pe.Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(
            fields=["t1w_preproc", "t1w_mask", "petref_t1w", "ct_preproc", "ct2t1w_xfm"]
        ),
        name="inputnode",
    )
    coreg_rpt = pe.Node(
        SafeBeforeAfterRPT(before_label="T1w", after_label="PET", dismiss_affine=True),
        name="coreg_rpt",
        **_RPT,
    )
    _guard(wf, coreg_rpt, "coreg", warnings_prefix)
    # fmt: off
    wf.connect([
        (inputnode, coreg_rpt, [("t1w_preproc", "before"), ("petref_t1w", "after"),
                                ("t1w_mask", "wm_seg")]),
    ])
    # fmt: on
    _sink(wf, "ds_report_coreg", ctx, (coreg_rpt, "out_report"), pet_file, "coreg")
    if surrogate:
        _sink(wf, "ds_report_surrogatepet", ctx, (coreg_rpt, "out_report"), pet_file,
              "surrogatepet")  # fmt: skip
    if with_ct:
        ct_rpt = pe.Node(CTOverlayRPT(hu_window=[float(v) for v in cfg.settings.ct.hu_window]),
                         name="ct_rpt", **_RPT)  # fmt: skip
        _guard(wf, ct_rpt, "ct", warnings_prefix)
        # fmt: off
        wf.connect([
            (inputnode, ct_rpt, [("ct_preproc", "ct"), ("ct2t1w_xfm", "ct2t1w_xfm"),
                                 ("t1w_preproc", "t1w"), ("t1w_mask", "t1w_mask")]),
        ])
        # fmt: on
        _sink(wf, "ds_report_ct", ctx, (ct_rpt, "out_report"), pet_file, "ct")
    return wf


def init_atlas_reports_wf(
    cfg: MonkeybizConfig,
    *,
    ctx: SinkContext,
    pet_file: str | Path,
    atlas_labels: list[str],
    ref_names: list[str],
    name: str = "atlas_reports_wf",
    warnings_prefix: str | None = None,
) -> pe.Workflow:
    """Atlas and reference-region figures on the PET grid. Inputs: ``petref``, ``dseg``
    (the PET-space atlases, in ``atlas_labels`` order), ``ref_mask`` (in ``ref_names``
    order), ``brain_mask`` (the T1w brain mask on the PET grid: every panel is cropped
    to its bounding box and cut through it, so the brain fills the panel rather than the
    PET field of view), ``t1w_preproc`` and ``t1w2petref_xfm``
    (``Transform(T1W -> PETREF)`` from the caller's registry).
    ``warnings_prefix``: :func:`figure_warnings_prefix`.

    Every panel shows the contours over the petref and, on mouse hover, flickers to the
    same contours over the T1w on the PET grid. That image is made once here
    (``t1w_petgrid``, Lanczos, as the coregistration carries the petref onto the T1w)
    and kept in the working directory; it is not a derivative. The node is guarded
    (:class:`~monkeybiz.interfaces.reports.GuardedResampleRPT`): when the resampling
    fails it writes a ``report`` warning and no image, and every panel shows the PET
    only; the run goes on."""
    from monkeybiz.conf import resolve_lut
    from monkeybiz.interfaces.reports import GuardedResampleRPT, LabelContoursRPT
    from monkeybiz.transforms.nipype import connect_chain
    from monkeybiz.transforms.registry import PETREF, T1W, TransformRegistry, WorkflowOutput
    from monkeybiz.workflows.anat.atlases import atlas_entries
    from monkeybiz.workflows.pet.coreg import coreg_kind, rigid_transform

    wf = pe.Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=["petref", "dseg", "ref_mask",
                                                      "brain_mask", "t1w_preproc",
                                                      "t1w2petref_xfm"]),
                        name="inputnode")  # fmt: skip
    # The T1w on the PET grid, the hover state of every panel (one resampling per series;
    # guarded: on failure a warning and PET-only panels).
    t1w_pet = pe.Node(GuardedResampleRPT(interpolation="LanczosWindowedSinc"),
                      name="t1w_petgrid", **_RPT)  # fmt: skip
    _guard(wf, t1w_pet, "T1w on the PET grid", warnings_prefix)
    wf.connect([(inputnode, t1w_pet, [("t1w_preproc", "input_image"),
                                      ("petref", "reference_image")])])  # fmt: skip
    registry = TransformRegistry()  # the caller's Transform(T1W -> PETREF), at inputnode
    registry.add(rigid_transform(T1W, PETREF, WorkflowOutput("inputnode", "t1w2petref_xfm"),
                                 coreg_kind(cfg)))  # fmt: skip
    connect_chain(wf, registry.compose([T1W, PETREF]), t1w_pet)
    entries = atlas_entries(cfg, atlas_labels) if atlas_labels else []
    for i, entry in enumerate(entries):
        pick = pe.Node(niu.Select(index=i), name=f"select_dseg_{entry.label}")
        rpt = pe.Node(LabelContoursRPT(lut_file=str(resolve_lut(entry.lut)), title=entry.label),
                      name=f"atlas_rpt_{entry.label}", **_RPT)  # fmt: skip
        _guard(wf, rpt, f"atlasrois seg-{entry.label}", warnings_prefix)
        # fmt: off
        wf.connect([
            (inputnode, pick, [("dseg", "inlist")]),
            (inputnode, rpt, [("petref", "in_file"), ("brain_mask", "crop_mask")]),
            (pick, rpt, [("out", "in_dseg")]),
            (t1w_pet, rpt, [("out_file", "hover_file")]),
        ])
        # fmt: on
        _sink(wf, f"ds_report_atlas_{entry.label}", ctx, (rpt, "out_report"), pet_file,
              "atlasrois", seg=entry.label)  # fmt: skip
    if ref_names:
        rpt = pe.Node(LabelContoursRPT(mask_names=list(ref_names), title="reference regions"),
                      name="ref_rpt", **_RPT)  # fmt: skip
        _guard(wf, rpt, "ref", warnings_prefix)
        wf.connect([(inputnode, rpt, [("petref", "in_file"), ("ref_mask", "in_masks"),
                                      ("brain_mask", "crop_mask")]),
                    (t1w_pet, rpt, [("out_file", "hover_file")])])  # fmt: skip
        _sink(wf, "ds_report_ref", ctx, (rpt, "out_report"), pet_file, "ref")
    return wf


def init_tac_reports_wf(
    *,
    ctx: SinkContext,
    pet_file: str | Path,
    atlas_labels: list[str],
    ref_names: list[str],
    units: str,
    name: str = "tac_reports_wf",
    warnings_prefix: str | None = None,
) -> pe.Workflow:
    """TAC figures. Inputs: ``tacs`` (one file per atlas, ``atlas_labels`` order) and
    ``ref_tacs`` (one file per reference region, ``ref_names`` order; may be empty).
    ``warnings_prefix``: :func:`figure_warnings_prefix`."""
    from monkeybiz.interfaces.reports import TACsRPT

    wf = pe.Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=["tacs", "ref_tacs"]), name="inputnode")
    for i, label in enumerate(atlas_labels):
        pick = pe.Node(niu.Select(index=i), name=f"select_tacs_{label}")
        rpt = pe.Node(TACsRPT(ref_names=list(ref_names), title=label, units=units),
                      name=f"tacs_rpt_{label}", **_RPT)  # fmt: skip
        _guard(wf, rpt, f"tacs seg-{label}", warnings_prefix)
        # fmt: off
        wf.connect([
            (inputnode, pick, [("tacs", "inlist")]),
            (pick, rpt, [("out", "tacs_file")]),
        ])
        # fmt: on
        if ref_names:
            wf.connect(inputnode, "ref_tacs", rpt, "ref_tacs")
        _sink(wf, f"ds_report_tacs_{label}", ctx, (rpt, "out_report"), pet_file, "tacs",
              seg=label)  # fmt: skip
    return wf
