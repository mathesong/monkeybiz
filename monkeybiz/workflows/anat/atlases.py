"""Template atlases in T1w space, with their morphometry tables.

.. autofunction:: init_atlases_wf

Each requested atlas (``species.atlases``, chosen with ``--seg``) is a template label
image (``file`` is a template stem, read at ``species.template.atlas_res_index``) warped
onto the native T1w grid with ``antsApplyTransforms --interpolation GenericLabel``
through ``Transform(src=NMT, dst=T1W)``. The ``tissue`` atlas (``file: subject_dseg``) is
the subject segmentation of :mod:`monkeybiz.workflows.anat.segmentation` and is passed
through unchanged (its ``morph.tsv`` has one more row, ``wholebrain``, the brain-mask
volume: :func:`~monkeybiz.workflows.anat.morph.compute_morph`). Every atlas comes with the
bundled normalised LUT
(``monkeybiz/data/luts/<label>.tsv``, columns ``index``, ``name``, ``abbreviation``),
never TemplateFlow's, so that TAC columns and ``morph.tsv`` names are the LUT ``name``.

Transform wiring
----------------
The workflow consumes ``std2anat_xfm`` through its ``inputnode`` and registers nothing.
At build time it asks the registry it is given (the anatomical workflow's, or a parent's
rebased one) for ``registry.compose_for_labels([NMT, T1W])``, which checks that every hop
is ``label_safe`` and fixes the order and invert flags (:func:`std2anat_label_chain`). That
chain must be the single forward ``NMT -> T1W`` composite, so it is re-pointed at
``inputnode.std2anat_xfm`` and wired with :func:`monkeybiz.transforms.nipype.connect_chain`
on *this* workflow (``connect_chain`` needs its destination node directly in the workflow
that resolves the chain, which a child workflow cannot do for its parent's references).
The parent connects the file that the registry names (for the anatomical workflow,
``anat_preproc_wf.outputnode.std2anat_xfm``) to ``inputnode.std2anat_xfm``.

Output names follow PETPrep 0.0.10 (``desc`` before ``seg``, no ``ses`` entity):
``desc-preproc_seg-<atlas>_dseg.nii.gz`` and ``desc-preproc_seg-<atlas>_morph.tsv``; the
derivative sinks add the ``sub-<label>_`` prefix.
"""

from __future__ import annotations

from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig, resolve_lut
from monkeybiz.transforms.nipype import connect_chain
from monkeybiz.transforms.registry import NMT, T1W, TransformRegistry, WorkflowOutput
from monkeybiz.utils.templates import template_path
from monkeybiz.workflows.anat.morph import init_morph_node
from monkeybiz.workflows.anat.segmentation import SUBJECT_DSEG

OUTPUT_FIELDS = ["atlases", "dseg", "lut", "morph"]


def atlas_dseg_name(label: str) -> str:
    """Basename of an atlas in T1w space (PETPrep entity order, no subject prefix)."""
    return f"desc-preproc_seg-{label}_dseg.nii.gz"


def atlas_morph_name(label: str) -> str:
    """Basename of an atlas's ``morph.tsv``."""
    return f"desc-preproc_seg-{label}_morph.tsv"


def atlas_entries(cfg: MonkeybizConfig, labels: list[str]) -> list:
    """Return the ``species.atlases`` entries for ``labels``, in the order given.

    Raises:
        ValueError: A label is not an atlas of the species definition, or no label is given.
    """
    by_label = {a.label: a for a in cfg.species.atlases}
    unknown = [lab for lab in labels if lab not in by_label]
    if unknown:
        raise ValueError(f"Unknown atlas label(s) {unknown}; known: {', '.join(by_label)}")
    if not labels:
        raise ValueError("No atlas requested")
    return [by_label[lab] for lab in dict.fromkeys(labels)]


def is_subject_atlas(entry) -> bool:
    """True for the atlas that is the subject segmentation (passed through, not warped)."""
    return entry.file == SUBJECT_DSEG


def std2anat_label_chain(registry: TransformRegistry) -> list[tuple[WorkflowOutput, bool]]:
    """Validate the template-to-T1w label chain and re-point it at ``inputnode``.

    ``registry.compose_for_labels([NMT, T1W])`` raises unless every hop is ``label_safe``.
    The result must be one hop applied without inversion (the ``NMT -> T1W`` composite);
    it is returned as ``[(WorkflowOutput("inputnode", "std2anat_xfm"), False)]`` for
    :func:`monkeybiz.transforms.nipype.connect_chain` inside the consuming workflow.

    Raises:
        TransformNotFound, NotInvertible, NotLabelSafe: From the registry.
        ValueError: The chain is not a single forward hop.
    """
    chain = registry.compose_for_labels([NMT, T1W])
    if len(chain) != 1 or chain[0][1]:
        raise ValueError(
            f"Expected one forward {NMT.name} -> {T1W.name} transform for labels, got {chain}"
        )
    return [(WorkflowOutput("inputnode", "std2anat_xfm"), False)]


def init_label_warp(
    wf: pe.Workflow,
    registry: TransformRegistry,
    images: list[str] | None,
    out_names: list[str],
    *,
    omp_nthreads: int = 1,
    name: str = "warp_labels",
) -> pe.MapNode:
    """Add a ``GenericLabel`` warp of template label images onto ``inputnode.t1w_preproc``.

    ``wf`` must have an ``inputnode`` with ``t1w_preproc`` and ``std2anat_xfm``. The
    output images are integer typed (``antsApplyTransforms -u int``) and named
    ``out_names`` (same order as ``images``). With ``images=None`` the caller connects
    the MapNode's ``input_image`` (a list) itself.

    Returns:
        The ``ApplyTransforms`` MapNode (output ``output_image``, a list in input order).
    """
    warp = pe.MapNode(
        ants.ApplyTransforms(
            dimension=3,
            interpolation="GenericLabel",
            default_value=0,
            args="-u int",
            num_threads=omp_nthreads,
        ),
        iterfield=["input_image", "output_image"],
        name=name,
        n_procs=omp_nthreads,
    )
    if images is not None:
        warp.inputs.input_image = list(images)
    warp.inputs.output_image = list(out_names)
    wf.connect(wf.get_node("inputnode"), "t1w_preproc", warp, "reference_image")
    connect_chain(wf, std2anat_label_chain(registry), warp)
    return warp


def init_atlases_wf(
    cfg: MonkeybizConfig,
    atlas_labels: list[str],
    registry: TransformRegistry,
    *,
    omp_nthreads: int = 1,
    name: str = "atlases_wf",
) -> pe.Workflow:
    """Bring the requested atlases into T1w space and measure their label volumes.

    Inputs (``inputnode``):
        t1w_preproc: Preprocessed T1w; its grid is the output grid.
        std2anat_xfm: ITK composite ``Transform(src=NMT, dst=T1W)`` (the file the
            registry names for that hop; see the module docstring).
        dseg: Subject tissue segmentation (used when ``tissue`` is requested).
        brain_mask: T1w brain mask (the ``wholebrain`` row of the ``tissue`` morph table;
            used when ``tissue`` is requested).

    Outputs (``outputnode``), each in ``atlas_labels`` order:
        atlases: List of ``(label, dseg_path, lut_path)``.
        dseg: T1w-space label images, ``desc-preproc_seg-<label>_dseg.nii.gz``.
        lut: Bundled normalised LUT of each atlas.
        morph: ``desc-preproc_seg-<label>_morph.tsv`` (``index``, ``name``,
            ``volume-mm3``; see :func:`~monkeybiz.workflows.anat.morph.compute_morph`).

    Args:
        cfg: Loaded configuration.
        atlas_labels: Atlas labels from ``--seg`` (``species.atlases[].label``).
        registry: Registry holding ``Transform(NMT, T1W)``, used only to validate the
            label chain (see :func:`std2anat_label_chain`).
        omp_nthreads: Threads for each ANTs call.
        name: Workflow name.
    """
    entries = atlas_entries(cfg, atlas_labels)
    labels = [a.label for a in entries]
    template_atlases = [a for a in entries if not is_subject_atlas(a)]
    subject_atlases = [a for a in entries if is_subject_atlas(a)]
    tpl = cfg.species.template

    from monkeybiz.utils.boilerplate import atlases_desc

    wf = pe.Workflow(name=name)
    wf.__desc__ = atlases_desc(cfg, atlas_labels)

    inputnode = pe.Node(
        niu.IdentityInterface(fields=["t1w_preproc", "std2anat_xfm", "dseg", "brain_mask"]),
        name="inputnode",
    )
    outputnode = pe.Node(niu.IdentityInterface(fields=OUTPUT_FIELDS), name="outputnode")
    wf.add_nodes([inputnode])

    collect = pe.Node(
        niu.Function(
            function=collect_atlases,
            input_names=[
                "labels",
                "luts",
                "dseg_names",
                "warped_labels",
                "warped",
                "subject_dseg",
            ],
            output_names=["atlases", "dseg", "lut"],
        ),
        name="collect_atlases",
    )
    collect.inputs.labels = labels
    collect.inputs.luts = [str(resolve_lut(a.lut)) for a in entries]
    collect.inputs.dseg_names = [atlas_dseg_name(lab) for lab in labels]
    collect.inputs.warped_labels = [a.label for a in template_atlases]

    if template_atlases:
        warp = init_label_warp(
            wf,
            registry,
            [str(template_path(cfg, a.file, tpl.atlas_res_index)) for a in template_atlases],
            [atlas_dseg_name(a.label) for a in template_atlases],
            omp_nthreads=omp_nthreads,
            name="warp_atlases",
        )
        wf.connect(warp, "output_image", collect, "warped")
    if subject_atlases:
        wf.connect(inputnode, "dseg", collect, "subject_dseg")

    morph = init_morph_node("morph", iterfield=["dseg", "lut", "out_tsv", "add_wholebrain"])
    morph.inputs.out_tsv = [atlas_morph_name(lab) for lab in labels]
    morph.inputs.add_wholebrain = [is_subject_atlas(a) for a in entries]
    if subject_atlases:
        wf.connect(inputnode, "brain_mask", morph, "brain_mask")

    # fmt: off
    wf.connect([
        (collect, morph, [("dseg", "dseg"), ("lut", "lut")]),
        (collect, outputnode, [("atlases", "atlases"), ("dseg", "dseg"), ("lut", "lut")]),
        (morph, outputnode, [("morph_tsv", "morph")]),
    ])
    # fmt: on
    return wf


# Re-executed by Nipype from its source: builtin annotations only, imports in the body.
def collect_atlases(
    labels: list,
    luts: list,
    dseg_names: list,
    warped_labels: list,
    warped: list | None = None,
    subject_dseg: str | None = None,
) -> tuple:
    """Order the atlas images as ``labels``; copy the subject dseg under its atlas name.

    Nipype passes only the inputs that are defined, hence the ``None`` defaults. Every
    label not in ``warped_labels`` is the subject atlas: ``subject_dseg`` is copied to
    its entry of ``dseg_names`` in the working directory.

    Returns:
        ``(atlases, dsegs, luts)`` with ``atlases`` a list of ``(label, dseg, lut)``.
    """
    import os
    import shutil

    by_label = dict(zip(warped_labels, warped or [], strict=True))
    dsegs = []
    for label, dseg_name in zip(labels, dseg_names, strict=True):
        if label not in by_label:
            out = os.path.abspath(dseg_name)
            shutil.copyfile(subject_dseg, out)
            by_label[label] = out
        dsegs.append(by_label[label])
    atlases = [(lab, d, lut) for lab, d, lut in zip(labels, dsegs, luts, strict=True)]
    return atlases, dsegs, list(luts)
