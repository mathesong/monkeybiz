"""Reference-region masks in T1w space, with their morphometry tables.

.. autofunction:: init_refmasks_wf

Every definition lives in ``species.reference_regions`` (never in code):

* ``type: labels``: the union of ``indices`` of one atlas in T1w space.
* ``type: recipe, recipe: semiovale`` (centrum semiovale approximation,
  :func:`semiovale_mask`): subject WM probability >= ``wm_probability_min``, inside the
  cerebrum when one is given (``cerebrum.atlas`` / ``cerebrum.indices``; optional),
  optionally only superior to the top of the template ventricle mask
  (``species.template.ventricle_mask``; see "Superior" below), eroded by ``erode_mm``,
  every face-connected component of at least ``min_component_mm3`` kept. A macaque
  centrum semiovale is a few millimetres thick: keeping only the largest component after
  a 1 mm erosion leaves one hemisphere of some tens of mm3, too few PET voxels for a
  usable TAC. The bundled species erode 1.2 mm (one PET voxel) and keep every component
  of at least 20 mm3, with a minimum volume of 50 mm3 (all VERIFY: defaults tuned on
  macaque data; check them for your tracer and scanner). The
  bundled species definitions give no ``cerebrum``: no NMT v2 atlas labels the cerebral
  white matter (SARM level 1 ``tel`` holds 4 % of it, which leaves the recipe empty), and
  everything above the ventricles is supratentorial in the template anyway.
* ``type: recipe, recipe: lowspill_wm`` (white matter with little grey-matter spill-in,
  :func:`lowspill_wm_mask`): the subject WM voxels (probability >= ``wm_probability_min``)
  outside the ``structures`` (the union of their atlas labels: the subject grey matter
  and the template atlases' cortex and nuclei), where the binary structures mask
  smoothed by a Gaussian of ``psf_fwhm_mm`` FWHM (the PET's point-spread function) is at
  most ``max_spill_frac``: the fraction of a voxel's PET signal estimated to come from
  grey matter. A candidate whose nearest labelled structure (among the structures'
  template atlases) is one of the ``infratentorial`` labels (midbrain, cerebellum, pons,
  medulla) is left out, so no cerebellar or brainstem white matter is kept. Every
  face-connected component of at least ``min_component_mm3`` is kept. Unlike the
  semiovale recipe there is no plane cut and no erosion, so the thin and isolated white
  matter under the cortex is kept wherever the spill-in is low. The bundled species use
  3 mm FWHM and 15 % (VERIFY: set the FWHM to your scanner's measured resolution).
* ``type: probseg`` (option; :func:`probseg_mask`): the subject posterior probability of
  one tissue class (``class``: GM, WM or CSF, the ``label-<class>_probseg`` image) at
  least ``min_probability``, on the T1w grid like the ``labels`` type. For example
  ``wholegmp50`` in the cynomolgus layer, to compare with the hard-label ``wholegm``.

Atlases needed only for masks
-----------------------------
The workflow warps the template atlases its regions refer to itself (for example SARM3
for ``cerebellum`` and SARM1 for the semiovale ``cerebrum``), independently of ``--seg``:
they are intermediate images, never written as ``seg-<atlas>`` derivatives. An atlas that
is also requested with ``--seg`` is therefore warped twice (once here, once in
:func:`~monkeybiz.workflows.anat.atlases.init_atlases_wf`); that is a few seconds of
``antsApplyTransforms`` against keeping the two workflows independent. The subject
atlas (``tissue``) is the ``dseg`` input. Transform wiring is that of
:mod:`monkeybiz.workflows.anat.atlases` (``std2anat_xfm`` through the ``inputnode``,
validated with ``registry.compose_for_labels([NMT, T1W])``).

"Superior"
----------
Superior is the template's superior axis, so the cut is made in template space: the
supraventricular mask (:func:`supraventricular_mask`) holds the template voxels whose
world z (RAS+ mm, voxel centre) is strictly greater than the largest world z of any
ventricle-mask voxel, and it is warped onto the T1w grid like the atlases. The T1w's
own world z is not the brain's superior axis: a macaque's head pose in the scanner
varies by tens of degrees, and a world-z cut on the T1w keeps no voxel there.

Erosion
-------
Erosion uses the structuring element of ANTs ``ImageMath ME`` (ITK
``BinaryBallStructuringElement``): voxel offsets ``d`` with
``sum((d_i / (r_i + 0.5))**2) <= 1``, where ``r_i = round(erode_mm / voxel size_i)``
voxels. It is done in numpy so that the whole recipe is one plain function;
``tests/test_morph.py`` checks it against ``ImageMath ME`` (slow test).

Outputs follow PETPrep: ``label-<ref>_desc-ref_mask.nii.gz`` (uint8, 0/1) and
``label-<ref>_desc-ref_morph.tsv`` (``index`` 1, ``name`` ``<ref>``, ``volume-mm3``).
A mask smaller than its ``min_volume_mm3`` (when the definition sets one), or empty, is a
warning, never a failure. ``warnings_json`` follows :mod:`monkeybiz.workflows.anat.base`
(stage ``refmasks``); ``qc_json`` (``refmasks_qc.json``) maps each region to its
``volume_mm3``, ``n_voxels``, ``min_volume_mm3`` and, for the recipe, the voxel counts
after each step and the superior cut height (template world z, mm).
"""

from __future__ import annotations

import numpy as np
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig
from monkeybiz.transforms.registry import TransformRegistry
from monkeybiz.utils.provenance import helper_source_hash
from monkeybiz.utils.templates import template_path
from monkeybiz.workflows.anat.atlases import atlas_entries, init_label_warp, is_subject_atlas
from monkeybiz.workflows.anat.segmentation import tissue_classes

OUTPUT_FIELDS = ["refs", "mask", "morph", "qc_json", "warnings_json"]
RECIPES = ("semiovale", "lowspill_wm")
WM_CLASS = "WM"  # tissue LUT name of the class whose probseg the semiovale recipe uses


def ref_mask_name(ref: str) -> str:
    """Basename of a reference-region mask (PETPrep naming, no subject prefix)."""
    return f"label-{ref}_desc-ref_mask.nii.gz"


def ref_morph_name(ref: str) -> str:
    """Basename of a reference region's ``morph.tsv``."""
    return f"label-{ref}_desc-ref_morph.tsv"


def region_atlases(definition) -> list[str]:
    """Atlas labels a reference-region definition refers to (none for a semiovale recipe
    without a ``cerebrum``, nor for a probability threshold)."""
    if definition.type == "labels":
        return [definition.atlas]
    if definition.type == "probseg":
        return []
    if definition.recipe == "lowspill_wm":
        atlases = [s["atlas"] for s in definition.structures]
        return list(dict.fromkeys([*atlases, definition.infratentorial["atlas"]]))
    cerebrum = definition.get("cerebrum")
    return [cerebrum["atlas"]] if cerebrum else []


def uses_subject_segmentation(cfg: MonkeybizConfig, ref: str) -> bool:
    """True when region ``ref`` is built from the subject segmentation.

    A ``labels`` region on the subject atlas (``tissue``), a recipe (the semiovale
    recipe thresholds the subject WM probability map) or a ``probseg`` region. Its files
    then carry the segmentation's ``SegmentationMethod``.
    """
    from monkeybiz.workflows.anat.atlases import atlas_entries, is_subject_atlas

    definition = cfg.species.reference_regions[ref]
    if definition.type in ("recipe", "probseg"):
        return True
    return any(is_subject_atlas(e) for e in atlas_entries(cfg, region_atlases(definition)))


def required_atlases(cfg: MonkeybizConfig, ref_names: list[str]) -> list[str]:
    """Atlas labels needed to build ``ref_names``, in first-use order."""
    regions = cfg.species.reference_regions
    return list(dict.fromkeys(a for n in ref_names for a in region_atlases(regions[n])))


# ---------------------------------------------------------------------------------------
# Array logic (plain numpy functions)
# ---------------------------------------------------------------------------------------


def world_z(affine: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    """World (RAS+) z in mm of voxel centres ``ijk`` (shape ``(n, 3)``)."""
    affine = np.asarray(affine, dtype=float)
    return np.asarray(ijk, dtype=float) @ affine[2, :3] + affine[2, 3]


def superior_to(mask: np.ndarray, reference: np.ndarray, affine: np.ndarray) -> tuple:
    """Keep the voxels of ``mask`` strictly superior to every voxel of ``reference``.

    Args:
        mask: Boolean image.
        reference: Non-empty boolean image on the same grid (the ventricle mask).
        affine: Voxel-to-world (RAS+) affine of the grid.

    Returns:
        ``(kept, top_z)``: the boolean result and the cut height (world z, mm).

    Raises:
        ValueError: ``reference`` is empty.
    """
    ref_ijk = np.argwhere(reference)
    if ref_ijk.size == 0:
        raise ValueError("the ventricle mask is empty in T1w space")
    top = float(world_z(affine, ref_ijk).max())
    ijk = np.argwhere(mask)
    kept = np.zeros(mask.shape, dtype=bool)
    above = ijk[world_z(affine, ijk) > top]
    kept[tuple(above.T)] = True
    return kept, top


def erosion_element(erode_mm: float, zooms) -> np.ndarray:
    """ITK ball structuring element (as ``ImageMath ME``) for ``erode_mm`` on ``zooms``."""
    radii = [int(round(erode_mm / z)) for z in zooms]
    grid = np.ogrid[tuple(slice(-r, r + 1) for r in radii)]
    return sum((g / (r + 0.5)) ** 2 for g, r in zip(grid, radii, strict=True)) <= 1.0


def erode(mask: np.ndarray, erode_mm: float, zooms) -> np.ndarray:
    """Binary erosion with :func:`erosion_element` (outside the image counts as background)."""
    from scipy import ndimage

    if erode_mm <= 0:
        return mask.astype(bool)
    return ndimage.binary_erosion(mask, structure=erosion_element(erode_mm, zooms))


def components_at_least(mask: np.ndarray, min_voxels: float) -> tuple[np.ndarray, int]:
    """Every face-connected component of ``mask`` with at least ``min_voxels`` voxels.

    Returns:
        ``(kept, n_components)``: the boolean union of the kept components and their
        number (empty in, empty out).
    """
    from scipy import ndimage

    labels, n = ndimage.label(mask)
    if n == 0:
        return np.zeros(mask.shape, dtype=bool), 0
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    keep = np.flatnonzero(counts >= max(min_voxels, 1))
    return np.isin(labels, keep), int(keep.size)


def semiovale_mask(
    wm_prob: np.ndarray,
    cerebrum: np.ndarray | None,
    superior: np.ndarray | None,
    affine: np.ndarray,
    *,
    wm_probability_min: float,
    above_ventricles: bool,
    erode_mm: float,
    min_component_mm3: float,
) -> tuple[np.ndarray, dict]:
    """Centrum semiovale approximation on one grid (see the module docstring).

    Steps: ``wm_prob >= wm_probability_min``, inside ``cerebrum`` (when given), inside
    ``superior`` (the warped supraventricular mask; when ``above_ventricles``), eroded by
    ``erode_mm`` (:func:`erode`, voxel sizes from ``affine``), every face-connected
    component of at least ``min_component_mm3`` kept (:func:`components_at_least`).

    Args:
        wm_prob: Subject WM probability map.
        cerebrum: Boolean cerebrum mask, or None for no restriction.
        superior: Boolean supraventricular mask on this grid (may be None when
            ``above_ventricles`` is false).
        affine: Voxel-to-world (RAS+) affine shared by all inputs.
        wm_probability_min: WM probability threshold.
        above_ventricles: Apply the superior cut.
        erode_mm: Erosion radius in mm (0 for none).
        min_component_mm3: Smallest component kept, in mm3.

    Returns:
        ``(mask, info)``: boolean mask and a dict with the voxel counts after each step
        (``n_wm_cerebrum``, ``n_above_ventricles``, ``n_eroded``, ``n_kept``) and the
        number of components kept (``n_components``).

    Raises:
        ValueError: ``above_ventricles`` is true and ``superior`` is missing or empty.
    """
    affine = np.asarray(affine, dtype=float)
    zooms = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    mask = np.asarray(wm_prob) >= wm_probability_min
    if cerebrum is not None:
        mask &= np.asarray(cerebrum, dtype=bool)
    info: dict = {"n_wm_cerebrum": int(mask.sum())}
    if above_ventricles:
        if superior is None or not np.any(superior):
            raise ValueError("the supraventricular mask is empty in T1w space")
        mask &= np.asarray(superior, dtype=bool)
    info["n_above_ventricles"] = int(mask.sum())
    mask = erode(mask, erode_mm, zooms)
    info["n_eroded"] = int(mask.sum())
    voxel_mm3 = float(np.prod(zooms))
    mask, info["n_components"] = components_at_least(mask, min_component_mm3 / voxel_mm3)
    info["n_kept"] = int(mask.sum())
    return mask, info


#: FWHM to Gaussian sigma: FWHM = 2 sqrt(2 ln 2) sigma.
FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def lowspill_wm_mask(
    wm_prob: np.ndarray,
    structures: np.ndarray,
    labelled: np.ndarray,
    infratentorial: np.ndarray,
    affine: np.ndarray,
    *,
    wm_probability_min: float,
    psf_fwhm_mm: float,
    max_spill_frac: float,
    min_component_mm3: float,
) -> tuple[np.ndarray, dict]:
    """White matter with little grey-matter spill-in, on one grid (module docstring).

    Steps: ``wm_prob >= wm_probability_min`` outside ``structures``; the spill-in map is
    ``structures`` (0/1) smoothed by a Gaussian of ``psf_fwhm_mm`` FWHM (per axis in
    voxels from ``affine``; outside the image counts as no structure); a candidate is
    kept where the map is at most ``max_spill_frac``; a candidate whose nearest
    ``labelled`` voxel (Euclidean, in mm) is ``infratentorial`` is dropped; every
    face-connected component of at least ``min_component_mm3`` is kept.

    Args:
        wm_prob: Subject WM probability map.
        structures: Boolean mask of the grey-matter structures.
        labelled: Boolean mask of the labelled voxels the nearest structure is chosen
            among (the structures' template atlases).
        infratentorial: Boolean mask of the infratentorial labels (within ``labelled``).
        affine: Voxel-to-world (RAS+) affine shared by all inputs.
        wm_probability_min: WM probability threshold.
        psf_fwhm_mm: FWHM of the Gaussian point-spread function, mm.
        max_spill_frac: Largest spill-in fraction kept.
        min_component_mm3: Smallest component kept, in mm3.

    Returns:
        ``(mask, info)``: boolean mask and a dict with the voxel counts after each step
        (``n_wm``, ``n_low_spill``, ``n_supratentorial``, ``n_kept``), the number of
        components kept (``n_components``) and the spill-in fraction over the kept voxels
        (``spill_mean``, ``spill_max``; None when the mask is empty).
    """
    from scipy import ndimage

    affine = np.asarray(affine, dtype=float)
    zooms = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    structures = np.asarray(structures, dtype=bool)
    mask = (np.asarray(wm_prob) >= wm_probability_min) & ~structures
    info: dict = {"n_wm": int(mask.sum())}
    sigma = psf_fwhm_mm * FWHM_TO_SIGMA / zooms
    spill = ndimage.gaussian_filter(structures.astype(np.float32), sigma=sigma, mode="constant")
    mask &= spill <= max_spill_frac
    info["n_low_spill"] = int(mask.sum())
    labelled = np.asarray(labelled, dtype=bool)
    infratentorial = np.asarray(infratentorial, dtype=bool) & labelled
    if infratentorial.any() and mask.any():
        nearest = ndimage.distance_transform_edt(
            ~labelled, sampling=zooms, return_distances=False, return_indices=True
        )
        mask &= ~infratentorial[tuple(nearest)]
    info["n_supratentorial"] = int(mask.sum())
    voxel_mm3 = float(np.prod(zooms))
    mask, info["n_components"] = components_at_least(mask, min_component_mm3 / voxel_mm3)
    info["n_kept"] = int(mask.sum())
    kept = spill[mask]
    info["spill_mean"] = float(kept.mean()) if kept.size else None
    info["spill_max"] = float(kept.max()) if kept.size else None
    return mask, info


def probseg_mask(probability: np.ndarray, min_probability: float) -> np.ndarray:
    """``type: probseg``: the voxels whose posterior probability is at least
    ``min_probability`` (boolean)."""
    return np.asarray(probability, dtype=np.float64) >= float(min_probability)


def supraventricular_mask(ventricle_mask: str, out_name: str) -> tuple[list, float]:
    """Template-space mask of everything superior to the ventricles (Function node).

    Every voxel of the ``ventricle_mask`` grid whose world z is strictly greater than
    the largest world z of a ventricle voxel (:func:`superior_to`).

    Returns:
        ``([mask path], top_z)``: the mask as a one-element list (for the label-warp
        MapNode) and the cut height in template world z (mm).

    Raises:
        ValueError: The ventricle mask is empty.
    """
    import os

    import nibabel as nib
    import numpy as np

    from monkeybiz.workflows.anat.refmasks import superior_to

    img = nib.load(ventricle_mask)
    ventricles = np.asanyarray(img.dataobj) > 0
    kept, top = superior_to(np.ones(ventricles.shape, dtype=bool), ventricles, img.affine)
    out = os.path.abspath(out_name)
    mask = nib.Nifti1Image(kept.astype(np.uint8), img.affine)
    mask.set_data_dtype(np.uint8)
    mask.to_filename(out)
    return [out], top


# ---------------------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------------------


def init_refmasks_wf(
    cfg: MonkeybizConfig,
    ref_names: list[str],
    registry: TransformRegistry,
    *,
    omp_nthreads: int = 1,
    name: str = "refmasks_wf",
) -> pe.Workflow:
    """Build the reference-region masks ``ref_names`` in T1w space.

    Inputs (``inputnode``):
        t1w_preproc: Preprocessed T1w; its grid is the output grid.
        std2anat_xfm: ITK composite ``Transform(src=NMT, dst=T1W)`` (see
            :mod:`monkeybiz.workflows.anat.atlases`).
        dseg: Subject tissue segmentation (the ``tissue`` atlas).
        probseg: Subject tissue probability maps in tissue-LUT order.

    Outputs (``outputnode``), each in ``ref_names`` order:
        refs: List of ``(name, mask_path, morph_path)``.
        mask: ``label-<ref>_desc-ref_mask.nii.gz``.
        morph: ``label-<ref>_desc-ref_morph.tsv``.
        qc_json: ``refmasks_qc.json``.
        warnings_json: Warnings list (stage ``refmasks``).

    Args:
        cfg: Loaded configuration.
        ref_names: Reference regions from ``--ref-mask-name``.
        registry: Registry holding ``Transform(NMT, T1W)``, used to validate the label
            chain.
        omp_nthreads: Threads for each ANTs call.
        name: Workflow name.
    """
    regions = cfg.species.reference_regions
    unknown = [n for n in ref_names if n not in regions]
    if unknown:
        raise ValueError(f"Unknown reference region(s) {unknown}; known: {', '.join(regions)}")
    if not ref_names:
        raise ValueError("No reference region requested")
    ref_names = list(dict.fromkeys(ref_names))
    for n in ref_names:
        if regions[n].type == "recipe" and regions[n].recipe not in RECIPES:
            raise ValueError(f"Reference region {n!r}: unknown recipe {regions[n].recipe!r}")

    tpl = cfg.species.template
    needed = required_atlases(cfg, ref_names)
    entries = atlas_entries(cfg, needed) if needed else []  # probseg regions need none
    subject = [a.label for a in entries if is_subject_atlas(a)]
    template_atlases = [a for a in entries if not is_subject_atlas(a)]
    keys = [a.label for a in template_atlases]
    images = [str(template_path(cfg, a.file, tpl.atlas_res_index)) for a in template_atlases]
    out_names = [f"space-T1w_seg-{a.label}_dseg.nii.gz" for a in template_atlases]
    cut = any(regions[n].type == "recipe" and regions[n].get("above_ventricles")
              for n in ref_names)  # fmt: skip
    class_names = [n for _, n in tissue_classes(cfg)]

    from monkeybiz.utils.boilerplate import refs_desc

    wf = pe.Workflow(name=name)
    wf.__desc__ = refs_desc(cfg, ref_names)

    inputnode = pe.Node(
        niu.IdentityInterface(fields=["t1w_preproc", "std2anat_xfm", "dseg", "probseg"]),
        name="inputnode",
    )
    outputnode = pe.Node(niu.IdentityInterface(fields=OUTPUT_FIELDS), name="outputnode")
    wf.add_nodes([inputnode])

    build = pe.Node(
        niu.Function(
            function=make_refmasks,
            input_names=[
                "refs",
                "mask_names",
                "morph_names",
                "reference",
                "subject_dseg",
                "probseg",
                "wm_index",
                "class_names",
                "subject_labels",
                "image_keys",
                "warped",
                "superior_mask",
                "superior_cut_z_mm",
                "code_hash",
            ],
            output_names=["refs", "masks", "morphs", "qc_json", "warnings_json"],
        ),
        name="make_refmasks",
    )
    # the description is methods text only: left out so it never reruns the node
    build.inputs.refs = [[n, {k: v for k, v in regions[n].to_dict().items() if k != "description"}]
                         for n in ref_names]  # fmt: skip
    build.inputs.mask_names = [ref_mask_name(n) for n in ref_names]
    build.inputs.morph_names = [ref_morph_name(n) for n in ref_names]
    build.inputs.wm_index = class_names.index(WM_CLASS)
    build.inputs.class_names = class_names
    build.inputs.subject_labels = subject
    build.inputs.image_keys = keys
    build.inputs.code_hash = helper_source_hash(
        "monkeybiz.workflows.anat.refmasks", "monkeybiz.workflows.anat.morph"
    )

    if images:
        warp = init_label_warp(
            wf, registry, images, out_names, omp_nthreads=omp_nthreads, name="warp_labels"
        )
        wf.connect(warp, "output_image", build, "warped")
    if cut:
        supra = pe.Node(
            niu.Function(
                function=supraventricular_mask,
                input_names=["ventricle_mask", "out_name"],
                output_names=["out", "top_z"],
            ),
            name="supraventricular_mask",
        )
        supra.inputs.ventricle_mask = str(
            template_path(cfg, tpl.ventricle_mask, tpl.atlas_res_index)
        )
        supra.inputs.out_name = "desc-supraventricular_mask.nii.gz"
        warp_supra = init_label_warp(
            wf,
            registry,
            None,
            ["space-T1w_desc-supraventricular_mask.nii.gz"],
            omp_nthreads=omp_nthreads,
            name="warp_supraventricular",
        )
        wf.connect(supra, "out", warp_supra, "input_image")
        wf.connect(warp_supra, "output_image", build, "superior_mask")
        wf.connect(supra, "top_z", build, "superior_cut_z_mm")

    # fmt: off
    wf.connect([
        (inputnode, build, [("t1w_preproc", "reference"),
                            ("dseg", "subject_dseg"),
                            ("probseg", "probseg")]),
        (build, outputnode, [("refs", "refs"),
                             ("masks", "mask"),
                             ("morphs", "morph"),
                             ("qc_json", "qc_json"),
                             ("warnings_json", "warnings_json")]),
    ])
    # fmt: on
    return wf


# Re-executed by Nipype from its source: builtin annotations only, imports in the body.
def make_refmasks(
    refs: list,
    mask_names: list,
    morph_names: list,
    reference: str,
    subject_dseg: str,
    probseg: list,
    wm_index: int,
    subject_labels: list,
    image_keys: list,
    warped: list | None = None,
    superior_mask: list | None = None,
    superior_cut_z_mm: float | None = None,
    code_hash: str | None = None,
    class_names: list | None = None,
) -> tuple:
    """Build each reference mask, its ``morph.tsv``, the QC JSON and the warnings.

    Args:
        refs: ``[name, definition]`` pairs (``species.reference_regions`` entries).
        mask_names: Output mask basename per region.
        morph_names: Output morph basename per region.
        reference: T1w image defining the output grid.
        subject_dseg: Subject tissue segmentation (the atlases in ``subject_labels``).
        probseg: Subject tissue probability maps.
        wm_index: Position of the WM map in ``probseg``.
        class_names: Tissue class of each ``probseg`` map, in order (``type: probseg``).
        subject_labels: Atlas labels that mean the subject segmentation.
        image_keys: Atlas label of each ``warped`` image.
        warped: T1w-space template images, in ``image_keys`` order (Nipype omits the
            input when nothing was warped).
        superior_mask: The warped supraventricular mask, a one-element list (omitted
            when no recipe makes the superior cut).
        superior_cut_z_mm: Its cut height in template world z (mm), for the QC.
        code_hash: Unused; reruns the node when the helper modules change
            (:func:`monkeybiz.utils.provenance.helper_source_hash`).

    Returns:
        ``(refs, masks, morphs, qc_json, warnings_json)``, ``refs`` a list of
        ``(name, mask, morph)``.
    """
    import json
    import os

    import nibabel as nib
    import numpy as np

    from monkeybiz.workflows.anat.morph import compute_morph
    from monkeybiz.workflows.anat.refmasks import (
        lowspill_wm_mask,
        probseg_mask,
        semiovale_mask,
    )

    ref_img = nib.load(reference)
    shape, affine = ref_img.shape[:3], ref_img.affine
    voxel_mm3 = float(np.prod(ref_img.header.get_zooms()[:3]))
    paths = dict(zip(image_keys, warped or [], strict=True))
    paths.update({label: subject_dseg for label in subject_labels})

    def load(path, dtype):
        img = nib.load(path)
        if img.shape[:3] != shape or not np.allclose(img.affine, affine, atol=1e-4):
            raise ValueError(f"{path} is not on the grid of {reference}")
        return np.asanyarray(img.dataobj).astype(dtype)

    def labels_of(atlas, indices):
        return np.isin(np.rint(load(paths[atlas], np.float64)).astype(np.int64), indices)

    warnings, qc, out_refs = [], {}, []
    for (name, d), mask_name, morph_name in zip(refs, mask_names, morph_names, strict=True):
        info = {}
        if d["type"] == "labels":
            mask = labels_of(d["atlas"], d["indices"])
        elif d["type"] == "probseg":
            index = list(class_names or []).index(d["class"])
            mask = probseg_mask(load(probseg[index], np.float32), d["min_probability"])
            info = {"class": d["class"], "min_probability": float(d["min_probability"])}
        elif d["recipe"] == "lowspill_wm":
            structures = np.zeros(shape, dtype=bool)
            labelled = np.zeros(shape, dtype=bool)
            for entry in d["structures"]:
                values = np.rint(load(paths[entry["atlas"]], np.float64)).astype(np.int64)
                part = np.isin(values, entry["indices"]) if entry.get("indices") else values > 0
                structures |= part
                if entry["atlas"] not in subject_labels:
                    labelled |= values > 0
            infra = d["infratentorial"]
            infra_values = np.rint(load(paths[infra["atlas"]], np.float64)).astype(np.int64)
            labelled |= infra_values > 0
            mask, info = lowspill_wm_mask(
                load(probseg[wm_index], np.float32),
                structures,
                labelled,
                np.isin(infra_values, infra["indices"]),
                affine,
                wm_probability_min=d["wm_probability_min"],
                psf_fwhm_mm=d["psf_fwhm_mm"],
                max_spill_frac=d["max_spill_frac"],
                min_component_mm3=d["min_component_mm3"],
            )
        else:  # recipe: semiovale (recipes are checked when the workflow is built)
            wm_prob = load(probseg[wm_index], np.float32)
            cerebrum = None
            if d.get("cerebrum"):
                cerebrum = labels_of(d["cerebrum"]["atlas"], d["cerebrum"]["indices"])
            superior = None
            if d["above_ventricles"] and superior_mask:
                superior = load(superior_mask[0], np.float32) > 0
            try:  # only an empty superior mask raises here: warn, write an empty mask
                mask, info = semiovale_mask(
                    wm_prob,
                    cerebrum,
                    superior,
                    affine,
                    wm_probability_min=d["wm_probability_min"],
                    above_ventricles=d["above_ventricles"],
                    erode_mm=d["erode_mm"],
                    min_component_mm3=d["min_component_mm3"],
                )
                info["superior_cut_z_mm"] = (
                    superior_cut_z_mm if d["above_ventricles"] else None
                )
            except ValueError as exc:
                mask = np.zeros(shape, dtype=bool)
                info = {"error": str(exc)}
                warnings.append(
                    {"stage": "refmasks", "message": f"Reference region {name}: {exc}."}
                )
        mask_path = os.path.abspath(mask_name)
        img = nib.Nifti1Image(mask.astype(np.uint8), affine, ref_img.header)
        img.set_data_dtype(np.uint8)
        img.to_filename(mask_path)
        lut = os.path.abspath(f"label-{name}_lut.tsv")
        with open(lut, "w") as f:
            f.write(f"index\tname\n1\t{name}\n")
        morph_path = compute_morph(mask_path, lut, morph_name)

        n_voxels = int(mask.sum())
        volume = n_voxels * voxel_mm3
        min_volume = d.get("min_volume_mm3")
        if n_voxels == 0:
            warnings.append({"stage": "refmasks", "message": f"Reference region {name} is empty."})
        elif min_volume is not None and volume < min_volume:
            warnings.append(
                {
                    "stage": "refmasks",
                    "message": f"Reference region {name} is {volume:.1f} mm3, below the "
                    f"{min_volume:g} mm3 minimum of its definition.",
                }
            )
        qc[name] = {
            "volume_mm3": volume,
            "n_voxels": n_voxels,
            "min_volume_mm3": min_volume,
            **info,
        }
        out_refs.append((name, mask_path, morph_path))

    qc_json = os.path.abspath("refmasks_qc.json")
    with open(qc_json, "w") as f:
        json.dump(qc, f, indent=2)
    warnings_json = os.path.abspath("refmasks_warnings.json")
    with open(warnings_json, "w") as f:
        json.dump(warnings, f, indent=2)
    masks = [m for _, m, _ in out_refs]
    morphs = [m for _, _, m in out_refs]
    return out_refs, masks, morphs, qc_json, warnings_json
