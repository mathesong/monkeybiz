"""T1w-space atlases, reference masks and brain mask on the petref grid, with coverage.

.. autofunction:: init_atlases_to_pet_wf

Every T1w-space label image of the subject (the ``--seg`` atlases, the reference-region
masks, the subject tissue segmentation and the T1w brain mask) is carried onto the petref grid with
``antsApplyTransforms --interpolation GenericLabel`` (integer output). The resampler is
niworkflows' ``FixHeaderApplyTransforms``, as PETPrep uses for its T1w mask in PET space
(``petprep.workflows.pet.fit``, ``t1w_mask_tfm``): it copies the reference header's
affine onto the output, so the PET-grid labels share the exact affine of the petref and
of ``desc-preproc_pet``. That is what makes the resampling steps inside PETPrep's TAC
workflows (``resample_pet``, ``resample_mask``) no-ops, so the dynamic series is
resampled only once.

Transform wiring
----------------
The workflow consumes ``Transform(T1W -> PETREF)`` (registered by
:func:`~monkeybiz.workflows.pet.coreg.init_pet_coreg_wf` as ``from-T1w_to-petref``, the
inverse of the coregistration) through ``inputnode.t1w2petref_xfm`` and registers
nothing. At build time :func:`t1w2petref_label_chain` asks the registry it is given for
``registry.compose_for_labels([T1W, PETREF])`` and checks that it is the single forward
rigid hop; the chain is then re-pointed at ``inputnode.t1w2petref_xfm`` and wired with
:func:`monkeybiz.transforms.nipype.connect_chain`, exactly as
:mod:`monkeybiz.workflows.anat.atlases` does for ``NMT -> T1W``.

Coverage
--------
``morph.tsv`` volumes are anatomical (T1w-grid) volumes; TACs are means over the
PET-grid realisation of the same labels. The coverage table
``desc-preproc_seg-<atlas>_coverage.tsv`` (a suffix PETFit ignores) quantifies the
difference, one row per ``morph.tsv`` row (LUT order): ``index``, ``name``,
``volume-mm3-anat`` (the morph volume), ``volume-mm3-pet`` (PET voxel count times the PET
voxel volume), ``n-voxels-pet`` and ``coverage-frac`` (``volume-mm3-pet /
volume-mm3-anat``, 0 when the anatomical volume is 0). A region present in the T1w
(``volume-mm3-anat > 0``) is flagged when ``coverage-frac < settings.coverage_min_frac``
or ``n-voxels-pet < settings.min_pet_voxels``; regions absent from the T1w are not
flagged (they are absent from the TACs too). The flags are the ``Warnings`` list of the
coverage JSON (``desc-preproc_seg-<atlas>_coverage.json``), which the TAC sidecar
repeats; regions are never removed from the TAC table. LUT labels absent from the
T1w-space atlas are listed in one further warning per atlas ("N LUT labels absent from
the T1w-space atlas: ..."), so that every LUT name missing from the TAC columns is either
named in the sidecar ``Warnings`` or has a ``morph.tsv`` volume of 0 and that warning.
The ``wholebrain`` row of the ``tissue`` morph table (index ``n/a``, the T1w brain mask)
is measured on the PET-grid brain mask: its coverage is the brain-mask coverage.
Reference regions get the same table (``label-<ref>_desc-ref_coverage.tsv``, one row)
so their TAC sidecars carry the same kind of warning, with stricter thresholds
(``settings.reference_coverage_min_frac``, ``settings.reference_min_pet_voxels``: a
reference TAC is the denominator of every outcome); a reference region below its
definition's ``min_volume_mm3`` also gets a sidecar warning (:func:`coverage_tables`).

A reference region whose anatomical volume is 0 gets one warning, "reference region
<ref> is empty in T1w space: its TAC is undefined (n/a)", instead of the absent-label
warning; :func:`~monkeybiz.workflows.pet.tacs.finalise_tacs` then adds no second
"empty on the PET grid" warning for it.

QC (``qc_json``, ``coverage_qc.json``): for every atlas and reference region,
``n_regions`` (rows), ``n_flagged`` (regions flagged by the rule above), ``n_absent``
(rows with anatomical volume 0), ``min_coverage_frac`` (over the regions present in T1w
space; null if none) and ``volume_mm3_pet`` (total over the rows), keyed by atlas label
or region name.

Output names (no subject or PET entities; the derivative sinks add them): PET-grid
atlases ``desc-preproc_seg-<atlas>_dseg.nii.gz``, reference masks
``label-<ref>_desc-ref_mask.nii.gz``, subject tissue segmentation
``desc-tissue_dseg.nii.gz`` (always, whether or not ``tissue`` is a ``--seg``
atlas; when it is, the warped ``seg-tissue`` atlas is reused rather than warping the
same image twice), T1w brain mask ``desc-anatbrain_mask.nii.gz``.
"""

from __future__ import annotations

import re

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig
from monkeybiz.transforms.nipype import connect_chain
from monkeybiz.transforms.registry import PETREF, T1W, TransformRegistry, WorkflowOutput
from monkeybiz.utils.provenance import helper_source_hash
from monkeybiz.workflows.anat.atlases import atlas_entries, is_subject_atlas

INPUT_FIELDS = ["petref", "t1w2petref_xfm", "atlases", "morph", "refs", "t1w_dseg", "t1w_mask"]
OUTPUT_FIELDS = [
    "atlases",
    "dseg",
    "lut",
    "coverage",
    "coverage_json",
    "refs",
    "ref_mask",
    "ref_coverage",
    "ref_coverage_json",
    "tissue_dseg_pet",
    "brain_mask",
    "qc_json",
    "warnings_json",
]
COVERAGE_COLUMNS = (
    "index",
    "name",
    "volume-mm3-anat",
    "volume-mm3-pet",
    "n-voxels-pet",
    "coverage-frac",
)
BRAIN_MASK_NAME = "desc-anatbrain_mask.nii.gz"
TISSUE_DSEG_NAME = "desc-tissue_dseg.nii.gz"


def pet_dseg_name(label: str) -> str:
    """Basename of an atlas on the petref grid."""
    return f"desc-preproc_seg-{label}_dseg.nii.gz"


def coverage_name(label: str) -> str:
    """Basename of an atlas's coverage table (PETPrep entity order: ``desc`` before ``seg``)."""
    return f"desc-preproc_seg-{label}_coverage.tsv"


def pet_ref_mask_name(ref: str) -> str:
    """Basename of a reference-region mask on the petref grid."""
    return f"label-{ref}_desc-ref_mask.nii.gz"


def ref_coverage_name(ref: str) -> str:
    """Basename of a reference region's coverage table."""
    return f"label-{ref}_desc-ref_coverage.tsv"


def atlas_metadata(cfg: MonkeybizConfig, label: str) -> dict:
    """Sidecar fields of an atlas-derived file: ``Atlas``, ``AtlasLevel``, ``TemplateRevision``.

    ``Atlas`` and ``AtlasLevel`` are read from the atlas's template file stem in the
    species definition (``atlas-CHARM_desc-level2_dseg`` gives ``"CHARM"`` and 2; a stem
    without ``desc-level<n>`` gives a null level). The subject atlas (``tissue``) is
    ``Atlas: "<label>"`` with a null level.
    """
    (entry,) = atlas_entries(cfg, [label])
    atlas, level = label, None
    if not is_subject_atlas(entry):
        match = re.search(r"atlas-([A-Za-z0-9]+)", entry.file)
        atlas = match.group(1) if match else label
        match = re.search(r"desc-level(\d+)", entry.file)
        level = int(match.group(1)) if match else None
    return {
        "Atlas": atlas,
        "AtlasLevel": level,
        "TemplateRevision": cfg.species.template.revision,
    }


def ref_metadata(cfg: MonkeybizConfig, ref: str) -> dict:
    """Atlas fields of a reference region: those of the atlas its definition uses.

    A recipe without a ``cerebrum`` atlas is built from the subject segmentation only,
    so it takes the fields of the subject atlas (``tissue``), as does the ``lowspill_wm``
    recipe: its voxels are subject white matter, the template atlases only say where the
    grey matter is.
    """
    from monkeybiz.workflows.anat.refmasks import region_atlases

    definition = cfg.species.reference_regions[ref]
    atlases = region_atlases(definition)
    if definition.type == "recipe" and definition.recipe == "lowspill_wm":
        atlases = []
    if not atlases:
        atlases = [a.label for a in cfg.species.atlases if is_subject_atlas(a)][:1]
    (atlas,) = atlases
    return atlas_metadata(cfg, atlas)


def t1w2petref_label_chain(registry: TransformRegistry) -> list[tuple[WorkflowOutput, bool]]:
    """Validate the T1w-to-petref label chain and re-point it at ``inputnode``.

    ``registry.compose_for_labels([T1W, PETREF])`` raises unless the hop is
    ``label_safe``; it must be one linear (rigid, or affine with ``--coreg-dof affine``)
    transform applied without inversion (the registered ``from-T1w_to-petref`` file). Returned as
    ``[(WorkflowOutput("inputnode", "t1w2petref_xfm"), False)]``.

    Raises:
        TransformNotFound, NotInvertible, NotLabelSafe: From the registry.
        ValueError: The chain is not a single forward rigid hop.
    """
    chain = registry.compose_for_labels([T1W, PETREF])
    if len(chain) != 1 or chain[0][1] or registry.get(T1W, PETREF).kind not in ("rigid",
                                                                                "affine"):
        raise ValueError(
            f"Expected one forward linear {T1W.name} -> {PETREF.name} transform for labels, "
            f"got {chain}"
        )
    return [(WorkflowOutput("inputnode", "t1w2petref_xfm"), False)]


def init_atlases_to_pet_wf(
    cfg: MonkeybizConfig,
    atlas_labels: list[str],
    ref_names: list[str],
    registry: TransformRegistry,
    *,
    omp_nthreads: int = 1,
    name: str = "atlases_to_pet_wf",
) -> pe.Workflow:
    """Carry the T1w-space label images onto the petref grid and measure their coverage.

    Inputs (``inputnode``):
        petref: PET reference image; its grid is the output grid (the grid of
            ``desc-preproc_pet``).
        t1w2petref_xfm: ``from-T1w_to-petref_mode-image_xfm.txt``,
            ``Transform(T1W -> PETREF)`` (see the module docstring).
        atlases: ``(label, dseg, lut)`` list from
            :func:`~monkeybiz.workflows.anat.atlases.init_atlases_wf` (any order; matched
            by label).
        morph: That workflow's ``morph`` list (``atlas_labels`` order).
        refs: ``(name, mask, morph)`` list from
            :func:`~monkeybiz.workflows.anat.refmasks.init_refmasks_wf` (any order).
        t1w_dseg: Subject tissue segmentation in T1w space (always carried over).
        t1w_mask: T1w brain mask.

    Outputs (``outputnode``), atlases in ``atlas_labels`` order, references in
    ``ref_names`` order:
        atlases: ``(label, dseg, lut, coverage_tsv, coverage_json)`` list, the input of
            :func:`~monkeybiz.workflows.pet.tacs.init_tacs_wf`.
        dseg, lut, coverage, coverage_json: The same, one list per field.
        refs: ``(name, mask, coverage_tsv, coverage_json)`` list, the input of
            :func:`~monkeybiz.workflows.pet.tacs.init_ref_tacs_wf`.
        ref_mask, ref_coverage, ref_coverage_json: The same, one list per field.
        tissue_dseg_pet: The subject tissue segmentation on the petref grid.
        brain_mask: The T1w brain mask on the petref grid.
        warnings_json: ``[{"stage": "coverage", "message": str}]``, one entry per
            flagged region.

    Args:
        cfg: Loaded configuration (``settings.coverage_min_frac``,
            ``settings.min_pet_voxels``, atlas metadata).
        atlas_labels: Atlas labels from ``--seg``.
        ref_names: Reference regions from ``--ref-mask-name`` (may be empty).
        registry: Registry holding ``Transform(T1W, PETREF)``, used only to validate the
            label chain (:func:`t1w2petref_label_chain`).
        omp_nthreads: Threads for each ANTs call.
        name: Workflow name.
    """
    from niworkflows.interfaces.fixes import FixHeaderApplyTransforms

    labels = [a.label for a in atlas_entries(cfg, atlas_labels)]
    regions = cfg.species.reference_regions
    unknown = [n for n in ref_names if n not in regions]
    if unknown:
        raise ValueError(f"Unknown reference region(s) {unknown}; known: {', '.join(regions)}")
    refs = list(dict.fromkeys(ref_names))
    chain = t1w2petref_label_chain(registry)
    # The subject atlas is t1w_dseg itself: when it is a --seg atlas, reuse its warp.
    subject = [i for i, a in enumerate(atlas_entries(cfg, atlas_labels)) if is_subject_atlas(a)]
    tissue_index = subject[0] if subject else None

    from monkeybiz.utils.boilerplate import regions_to_pet_desc

    wf = pe.Workflow(name=name)
    wf.__desc__ = regions_to_pet_desc(cfg, atlases=bool(labels), refs=bool(refs))

    inputnode = pe.Node(niu.IdentityInterface(fields=INPUT_FIELDS), name="inputnode")
    outputnode = pe.Node(niu.IdentityInterface(fields=OUTPUT_FIELDS), name="outputnode")
    wf.add_nodes([inputnode])

    gather = pe.Node(
        niu.Function(
            function=gather_label_images,
            input_names=[
                "labels",
                "refs",
                "atlases",
                "ref_entries",
                "t1w_dseg",
                "t1w_mask",
                "include_tissue",
            ],
            output_names=["images", "luts", "ref_morphs"],
        ),
        name="gather_label_images",
    )
    gather.inputs.labels = labels
    gather.inputs.refs = refs
    gather.inputs.include_tissue = tissue_index is None

    warp = pe.MapNode(
        FixHeaderApplyTransforms(
            dimension=3,
            interpolation="GenericLabel",
            default_value=0,
            args="-u int",
            num_threads=omp_nthreads,
        ),
        iterfield=["input_image", "output_image"],
        name="warp_labels",
        n_procs=omp_nthreads,
    )
    warp.inputs.output_image = (
        [pet_dseg_name(lab) for lab in labels]
        + [pet_ref_mask_name(r) for r in refs]
        + ([TISSUE_DSEG_NAME] if tissue_index is None else [])
        + [BRAIN_MASK_NAME]
    )
    connect_chain(wf, chain, warp)

    coverage = pe.Node(
        niu.Function(
            function=coverage_tables,
            input_names=[
                "labels",
                "refs",
                "warped",
                "luts",
                "morphs",
                "ref_morphs",
                "atlas_meta",
                "ref_meta",
                "min_frac",
                "min_voxels",
                "tissue_index",
                "ref_min_frac",
                "ref_min_voxels",
                "ref_min_volumes",
                "code_hash",
            ],
            output_names=[
                "atlases",
                "refs",
                "tissue_dseg",
                "brain_mask",
                "qc_json",
                "warnings_json",
            ],
        ),
        name="coverage",
    )
    coverage.inputs.labels = labels
    coverage.inputs.refs = refs
    coverage.inputs.atlas_meta = [atlas_metadata(cfg, lab) for lab in labels]
    coverage.inputs.ref_meta = [ref_metadata(cfg, r) for r in refs]
    coverage.inputs.min_frac = float(cfg.settings.coverage_min_frac)
    coverage.inputs.min_voxels = int(cfg.settings.min_pet_voxels)
    coverage.inputs.tissue_index = tissue_index
    coverage.inputs.ref_min_frac = float(cfg.settings.reference_coverage_min_frac)
    coverage.inputs.ref_min_voxels = int(cfg.settings.reference_min_pet_voxels)
    coverage.inputs.ref_min_volumes = [regions[r].get("min_volume_mm3") for r in refs]
    coverage.inputs.code_hash = helper_source_hash("monkeybiz.workflows.pet.atlases_to_pet")

    unpack = pe.Node(
        niu.Function(
            function=unpack_entries,
            input_names=["atlases", "refs"],
            output_names=[
                "dseg",
                "lut",
                "coverage",
                "coverage_json",
                "ref_mask",
                "ref_coverage",
                "ref_coverage_json",
            ],
        ),
        name="unpack",
    )

    # fmt: off
    wf.connect([
        (inputnode, gather, [("atlases", "atlases"),
                             ("refs", "ref_entries"),
                             ("t1w_dseg", "t1w_dseg"),
                             ("t1w_mask", "t1w_mask")]),
        (inputnode, warp, [("petref", "reference_image")]),
        (gather, warp, [("images", "input_image")]),
        (inputnode, coverage, [("morph", "morphs")]),
        (gather, coverage, [("luts", "luts"), ("ref_morphs", "ref_morphs")]),
        (warp, coverage, [("output_image", "warped")]),
        (coverage, unpack, [("atlases", "atlases"), ("refs", "refs")]),
        (coverage, outputnode, [("atlases", "atlases"),
                                ("refs", "refs"),
                                ("tissue_dseg", "tissue_dseg_pet"),
                                ("brain_mask", "brain_mask"),
                                ("qc_json", "qc_json"),
                                ("warnings_json", "warnings_json")]),
        (unpack, outputnode, [("dseg", "dseg"),
                              ("lut", "lut"),
                              ("coverage", "coverage"),
                              ("coverage_json", "coverage_json"),
                              ("ref_mask", "ref_mask"),
                              ("ref_coverage", "ref_coverage"),
                              ("ref_coverage_json", "ref_coverage_json")]),
    ])
    # fmt: on
    return wf


# ---------------------------------------------------------------------------------------
# Node functions. Re-executed by Nipype from their source: builtin annotations only,
# imports in the body.
# ---------------------------------------------------------------------------------------


def gather_label_images(
    labels: list,
    refs: list,
    atlases: list,
    ref_entries: list | None = None,
    t1w_dseg=None,
    t1w_mask=None,
    include_tissue: bool = True,
) -> tuple:
    """Order the T1w-space label images as the warp's output names expect.

    Args:
        labels: Atlas labels, in output order.
        refs: Reference-region names, in output order.
        atlases: ``(label, dseg, lut)`` entries (any order).
        ref_entries: ``(name, mask, morph)`` entries (any order; omitted when ``refs``
            is empty).
        t1w_dseg: Subject tissue segmentation.
        t1w_mask: T1w brain mask.
        include_tissue: False when the subject atlas is among ``labels`` (its dseg is
            ``t1w_dseg``, already in the list).

    Returns:
        ``(images, luts, ref_morphs)``: the atlas dsegs, then the reference masks, then
        the tissue segmentation (if ``include_tissue``) and the brain mask; the atlas
        LUTs; the reference morph tables.

    Raises:
        ValueError: A requested atlas or reference region is missing from the inputs.
    """
    by_label = {a[0]: a for a in atlases}
    by_ref = {r[0]: r for r in ref_entries or []}
    missing = [lab for lab in labels if lab not in by_label]
    missing += [r for r in refs if r not in by_ref]
    if missing:
        raise ValueError(f"No T1w-space image for {missing}")
    if t1w_dseg is None or t1w_mask is None:
        raise ValueError("t1w_dseg and t1w_mask must both be connected")
    images = [by_label[lab][1] for lab in labels] + [by_ref[r][1] for r in refs]
    images += [t1w_dseg, t1w_mask] if include_tissue else [t1w_mask]
    return images, [by_label[lab][2] for lab in labels], [by_ref[r][2] for r in refs]


def compute_coverage(
    pet_dseg: str,
    morph_tsv: str,
    out_tsv: str,
    min_frac: float,
    min_voxels: int,
    context: str = "",
    reference: bool = False,
    masks: dict | None = None,
) -> tuple:
    """Write the coverage table of one label image on the PET grid.

    One row per ``morph_tsv`` row (``index``, ``name``, ``volume-mm3``), in its order;
    see the module docstring for the columns and the flag rule. A row whose ``name`` is
    a key of ``masks`` (the ``wholebrain`` row, index ``n/a``) counts the non-zero voxels
    of that PET-grid mask instead of a label of ``pet_dseg``.

    Args:
        pet_dseg: Label image on the PET grid (values rounded to integers).
        morph_tsv: The anatomical ``morph.tsv`` of the same labels.
        out_tsv: Output path; a relative path is taken from the working directory.
        min_frac: ``settings.coverage_min_frac``.
        min_voxels: ``settings.min_pet_voxels``.
        context: Prefix of each warning (for example the atlas label).
        reference: A reference-region mask (one row): an anatomical volume of 0 gives
            one "empty in T1w space" warning instead of the absent-label warning.
        masks: ``{name: PET-grid mask}`` of the rows that are a mask, not a label.

    Returns:
        ``(path, warnings)``: the absolute path of the table and human-readable
        warnings: one per flagged region, then one listing the LUT labels absent from
        the T1w-space image (``volume-mm3 == 0``), if any.
    """
    import csv
    import os

    import nibabel as nib
    import numpy as np

    img = nib.load(pet_dseg)
    labels = np.rint(np.asanyarray(img.dataobj)).astype(np.int64)
    voxel_mm3 = float(np.prod(img.header.get_zooms()[:3]))
    values, counts = np.unique(labels, return_counts=True)
    count_of = dict(zip(values.tolist(), counts.tolist(), strict=True))

    with open(morph_tsv, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    prefix = f"{context}: " if context else ""
    warnings = []
    absent = []
    out = os.path.abspath(out_tsv)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(
            ["index", "name", "volume-mm3-anat", "volume-mm3-pet", "n-voxels-pet", "coverage-frac"]
        )
        for row in rows:
            index = row["index"]
            anat = float(row["volume-mm3"])
            if row["name"] in (masks or {}):
                n_pet = int(np.count_nonzero(np.asanyarray(nib.load(masks[row["name"]]).dataobj)))
            else:
                index = int(index)
                n_pet = int(count_of.get(index, 0))
            pet = n_pet * voxel_mm3
            frac = pet / anat if anat > 0 else 0.0
            writer.writerow([index, row["name"], anat, pet, n_pet, frac])
            if anat <= 0:
                absent.append(row["name"])
            if anat > 0 and (frac < min_frac or n_pet < min_voxels):
                warnings.append(
                    f"{prefix}region {row['name']} (index {index}) has {n_pet} PET voxels "
                    f"({pet:.1f} mm3, coverage-frac {frac:.2f} of {anat:.1f} mm3 in T1w "
                    f"space); thresholds: coverage-frac {min_frac:g}, {min_voxels} voxels"
                )
    if absent and reference:
        warnings.extend(
            f"reference region {name} is empty in T1w space: its TAC is undefined (n/a)"
            for name in absent
        )
    elif absent:
        warnings.append(
            f"{prefix}{len(absent)} LUT labels absent from the T1w-space atlas: "
            + ", ".join(absent)
        )
    return out, warnings


def coverage_tables(
    labels: list,
    refs: list,
    warped: list,
    luts: list,
    morphs: list,
    atlas_meta: list,
    ref_meta: list,
    min_frac: float,
    min_voxels: int,
    ref_morphs: list | None = None,
    tissue_index: int | None = None,
    ref_min_frac: float | None = None,
    ref_min_voxels: int | None = None,
    ref_min_volumes: list | None = None,
    code_hash: str | None = None,
) -> tuple:
    """Coverage tables and JSONs for every atlas and reference region.

    Reference regions use their own, stricter thresholds ``ref_min_frac`` and
    ``ref_min_voxels`` (``settings.reference_coverage_min_frac``,
    ``settings.reference_min_pet_voxels``; None: the atlas thresholds). A reference region
    whose anatomical volume is below its definition's ``min_volume_mm3``
    (``ref_min_volumes``, one per region, None for no minimum) gets one more entry in its
    coverage JSON ``Warnings`` (so in its TAC sidecar), not in ``warnings_json``: the
    reference-mask stage already raised that warning. ``code_hash`` is unused (it reruns
    the node when this module changes: :func:`monkeybiz.utils.provenance.helper_source_hash`).

    ``warped`` holds the PET-grid atlases (``labels`` order), then the reference masks
    (``refs`` order), then the tissue segmentation (absent when ``tissue_index`` names
    the subject atlas among ``labels``, whose warp is reused) and the brain mask. The
    coverage JSON
    of each image holds ``Warnings`` (from :func:`compute_coverage`),
    ``CoverageMinFrac``, ``MinPetVoxels``, ``Sources`` (the PET-grid image and the
    anatomical morph table) and the atlas fields of ``atlas_meta`` / ``ref_meta``.

    Returns:
        ``(atlases, refs, tissue_dseg, brain_mask, qc_json, warnings_json)`` with
        ``atlases`` a list of ``(label, dseg, lut, coverage_tsv, coverage_json)``,
        ``refs`` a list of ``(name, mask, coverage_tsv, coverage_json)`` and ``qc_json``
        the ``coverage_qc.json`` summary (module docstring).
    """
    import csv
    import json
    import os

    from monkeybiz.workflows.anat.morph import WHOLEBRAIN_LABEL
    from monkeybiz.workflows.pet.atlases_to_pet import (
        compute_coverage,
        coverage_name,
        ref_coverage_name,
    )

    n_atlas, n_ref = len(labels), len(refs)
    n_images = n_atlas + n_ref + (2 if tissue_index is None else 1)
    if len(warped) != n_images:
        raise ValueError(f"Expected {n_images} PET-grid images, got {len(warped)}")
    all_warnings = []
    summary = {}

    def one(image, morph, tsv_name, meta, context, reference=False, min_volume=None,
            masks=None):  # fmt: skip
        frac_min = min_frac if not reference or ref_min_frac is None else ref_min_frac
        vox_min = min_voxels if not reference or ref_min_voxels is None else ref_min_voxels
        tsv, warnings = compute_coverage(
            image, morph, tsv_name, frac_min, vox_min, context, reference, masks
        )
        with open(tsv, newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        present = [r for r in rows if float(r["volume-mm3-anat"]) > 0]
        sidecar_only = [
            f"reference region {r['name']} is {float(r['volume-mm3-anat']):.1f} mm3 in T1w "
            f"space, below the {float(min_volume):g} mm3 minimum of its definition: its "
            "TAC comes from too small a region to be used"
            for r in present
            if min_volume is not None and float(r["volume-mm3-anat"]) < float(min_volume)
        ]
        summary[context] = {
            "n_regions": len(rows),
            "n_flagged": sum(
                float(r["coverage-frac"]) < frac_min or int(r["n-voxels-pet"]) < vox_min
                for r in present
            ),
            "n_absent": len(rows) - len(present),
            "min_coverage_frac": min((float(r["coverage-frac"]) for r in present), default=None),
            "volume_mm3_pet": sum(float(r["volume-mm3-pet"]) for r in rows),
        }
        sidecar = {
            **meta,
            "Sources": [image, morph],
            "CoverageMinFrac": frac_min,
            "MinPetVoxels": vox_min,
            "Warnings": warnings + sidecar_only,
        }
        js = os.path.splitext(tsv)[0] + ".json"
        with open(js, "w") as f:
            json.dump(sidecar, f, indent=2)
        all_warnings.extend({"stage": "coverage", "message": w} for w in warnings)
        return tsv, js

    out_atlases = []
    for i, label in enumerate(labels):
        masks = {WHOLEBRAIN_LABEL: warped[-1]} if i == tissue_index else None
        tsv, js = one(warped[i], morphs[i], coverage_name(label), atlas_meta[i], label,
                      masks=masks)  # fmt: skip
        out_atlases.append((label, warped[i], luts[i], tsv, js))
    out_refs = []
    for j, ref in enumerate(refs):
        image = warped[n_atlas + j]
        min_volume = ref_min_volumes[j] if ref_min_volumes else None
        tsv, js = one(
            image, ref_morphs[j], ref_coverage_name(ref), ref_meta[j], ref, True, min_volume
        )
        out_refs.append((ref, image, tsv, js))

    qc_json = os.path.abspath("coverage_qc.json")
    with open(qc_json, "w") as f:
        json.dump(summary, f, indent=2)
    warnings_json = os.path.abspath("coverage_warnings.json")
    with open(warnings_json, "w") as f:
        json.dump(all_warnings, f, indent=2)
    tissue = warped[-2] if tissue_index is None else warped[tissue_index]
    return out_atlases, out_refs, tissue, warped[-1], qc_json, warnings_json


def unpack_entries(atlases: list, refs: list) -> tuple:
    """Split the ``atlases`` and ``refs`` entry lists into one list per field."""

    def column(entries, i):
        return [e[i] for e in entries]

    return (
        column(atlases, 1),
        column(atlases, 2),
        column(atlases, 3),
        column(atlases, 4),
        column(refs, 1),
        column(refs, 2),
        column(refs, 3),
    )
