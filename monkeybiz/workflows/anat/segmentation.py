"""Subject tissue segmentation with Atropos and template tissue priors.

.. autofunction:: init_segmentation_wf

NMT v2 ships no tissue probability maps, only a categorical tissue dseg, so the priors are
built from it (:func:`build_tissue_priors`, as ``species.template.tissue_priors``
describes), carried to the T1w with ``Transform(src=NMT, dst=T1W)`` (linear
interpolation) and used by Atropos (``PriorProbabilityImages``, ``prior_weighting`` from
``species.normalisation.prior_weight``). The classes, their order and their labels come
from the subject tissue LUT (the ``subject_dseg`` atlas entry, ``luts/tissue.tsv``:
1 GM, 2 WM, 3 CSF, 4 vessels).

Blood vessels (label :data:`VESSELS`, 4) are not an Atropos class. The template dseg is
warped onto the T1w with ``GenericLabel`` interpolation (``warp_tissue_dseg``) and its
``species.template.tissue_priors.vessels`` values, inside the brain mask, become label 4 of
the segmentation in use (Atropos or template prior), replacing whichever class Atropos
gave those voxels, so the segmentation stays a partition. The probability maps
(``probseg``) stay the three Atropos posteriors (or warped priors).

Fallback: when Atropos fails, when its GM fraction GM / (GM + WM + CSF) inside the brain
mask (after the vessels are taken out: vessels count in neither numerator nor
denominator) falls outside ``species.gm_fraction_range``, or when ``use_atropos`` is false
(``--no-atropos``), the segmentation is the argmax of the warped priors and the QC JSON
records ``segmentation_method: "template-prior"``.
With ``species.force_atropos`` (``--force-atropos``) there is no fallback: an Atropos GM
fraction outside the range is kept with a warning, and an Atropos failure stops the run.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence

import numpy as np
from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig, resolve_lut
from monkeybiz.utils.templates import template_path

SUBJECT_DSEG = "subject_dseg"  # atlases[].file value of the subject Atropos segmentation
#: Tissue LUT name of the blood-vessel label (from the template, not an Atropos class).
VESSELS = "vessels"


def tissue_labels(cfg: MonkeybizConfig) -> list[tuple[int, str]]:
    """Return ``(label, name)`` of every label of the tissue LUT, in label order.

    The LUT is the one the species YAML gives for the ``subject_dseg`` atlas. Its labels
    must be 1..N and its names exactly the keys of
    ``species.template.tissue_priors.classes`` (the Atropos classes, labels 1..K) plus
    :data:`VESSELS` (after them).

    Raises:
        ValueError: The LUT does not fit the species definition.
    """
    luts = [a.lut for a in cfg.species.atlases if a.file == SUBJECT_DSEG]
    if len(luts) != 1:
        raise ValueError(f"Expected one atlas with file '{SUBJECT_DSEG}', found {len(luts)}")
    with open(resolve_lut(luts[0]), newline="") as f:
        rows = sorted((int(r["index"]), r["name"]) for r in csv.DictReader(f, delimiter="\t"))
    labels = [label for label, _ in rows]
    if labels != list(range(1, len(rows) + 1)):
        raise ValueError(f"Tissue LUT {luts[0]} labels must be 1..N, got {labels}")
    classes = set(cfg.species.template.tissue_priors.classes)
    names = [name for _, name in rows]
    if set(names) != classes | {VESSELS} or names[-1] != VESSELS:
        raise ValueError(
            f"Tissue LUT names {names} must be the tissue_priors.classes "
            f"{sorted(classes)} followed by {VESSELS!r}"
        )
    return rows


def tissue_classes(cfg: MonkeybizConfig) -> list[tuple[int, str]]:
    """Return ``(label, name)`` of the Atropos tissue classes in label order (1..K).

    The tissue LUT rows (:func:`tissue_labels`) without :data:`VESSELS`: the classes that
    have a prior, a posterior and a ``label-<class>_probseg`` image.
    """
    return [(label, name) for label, name in tissue_labels(cfg) if name != VESSELS]


def vessels_label(cfg: MonkeybizConfig) -> int:
    """The tissue LUT label of :data:`VESSELS` (4 with the bundled LUT)."""
    return next(label for label, name in tissue_labels(cfg) if name == VESSELS)


def build_tissue_priors(
    dseg: np.ndarray,
    brain_mask: np.ndarray,
    class_values: Sequence[Sequence[int]],
    fwhm_mm: float,
    zooms: Sequence[float],
) -> np.ndarray:
    """Turn a categorical tissue segmentation into smooth priors that sum to one.

    Each class is the binary union of its dseg values, Gaussian-smoothed with the given
    FWHM (mm, converted per axis with ``zooms``), then all classes are renormalised to sum
    to one inside ``brain_mask`` and set to zero outside it. A mask voxel that no class
    reaches after smoothing gets equal probability for every class.

    Args:
        dseg: Integer label image.
        brain_mask: Boolean (or 0/1) brain mask on the same grid.
        class_values: For each class, the dseg values that belong to it.
        fwhm_mm: Smoothing FWHM in mm; 0 means no smoothing.
        zooms: Voxel size in mm per axis.

    Returns:
        Float32 array of shape ``dseg.shape + (n_classes,)``.
    """
    from scipy import ndimage

    mask = np.asarray(brain_mask) > 0
    sigma_vox = [fwhm_mm / np.sqrt(8.0 * np.log(2.0)) / z for z in zooms[: dseg.ndim]]
    priors = np.zeros(dseg.shape + (len(class_values),), dtype=np.float32)
    for i, values in enumerate(class_values):
        binary = np.isin(dseg, list(values)).astype(np.float32)
        priors[..., i] = ndimage.gaussian_filter(binary, sigma_vox) if fwhm_mm > 0 else binary
    total = priors.sum(axis=-1)
    reached = mask & (total > 0)
    priors[reached] /= total[reached][:, None]
    priors[mask & ~reached] = 1.0 / len(class_values)
    priors[~mask] = 0.0
    return priors


def init_segmentation_wf(
    cfg: MonkeybizConfig,
    *,
    use_atropos: bool = True,
    omp_nthreads: int = 1,
    name: str = "segmentation_wf",
) -> pe.Workflow:
    """Segment the brain-extracted T1w into the tissue classes of the tissue LUT.

    Inputs (``inputnode``):
        t1w_brain: Brain-extracted, bias-corrected T1w (native grid).
        brain_mask: T1w brain mask.
        std2anat_xfm: ITK composite ``Transform(src=NMT, dst=T1W)``.
        use_atropos: Run Atropos (default from the ``use_atropos`` argument); false goes
            straight to the template-prior fallback.

    Outputs (``outputnode``):
        dseg: Tissue labels (1 GM, 2 WM, 3 CSF, 4 vessels), native grid.
        probseg: One probability map per Atropos class, in label order.
        qc_json: ``segmentation_qc.json`` (see :func:`select_segmentation`).
        warnings_json: Warnings list (see :mod:`monkeybiz.workflows.anat.base`).

    Args:
        cfg: Loaded configuration.
        use_atropos: Default of ``inputnode.use_atropos`` (``--no-atropos`` sets false).
        omp_nthreads: Threads for each ANTs call.
        name: Workflow name.
    """
    tpl = cfg.species.template
    norm = cfg.species.normalisation
    classes = tissue_classes(cfg)
    class_names = [n for _, n in classes]

    from monkeybiz.utils.boilerplate import segmentation_desc

    wf = pe.Workflow(name=name)
    wf.__desc__ = segmentation_desc(cfg, use_atropos)

    inputnode = pe.Node(
        niu.IdentityInterface(fields=["t1w_brain", "brain_mask", "std2anat_xfm", "use_atropos"]),
        name="inputnode",
    )
    inputnode.inputs.use_atropos = use_atropos
    outputnode = pe.Node(
        niu.IdentityInterface(fields=["dseg", "probseg", "qc_json", "warnings_json"]),
        name="outputnode",
    )

    template_priors = pe.Node(
        niu.Function(
            function=make_template_priors,
            input_names=["dseg", "brain_mask", "class_names", "class_values", "fwhm_mm"],
            output_names=["priors"],
        ),
        name="template_priors",
    )
    res = tpl.atlas_res_index
    template_priors.inputs.dseg = str(template_path(cfg, tpl.tissue_priors.dseg, res))
    template_priors._mem_gb = priors_mem_gb(template_priors.inputs.dseg)
    template_priors.inputs.brain_mask = str(template_path(cfg, tpl.brain_mask, res))
    template_priors.inputs.class_names = class_names
    template_priors.inputs.class_values = [list(tpl.tissue_priors.classes[n]) for n in class_names]
    template_priors.inputs.fwhm_mm = tpl.tissue_priors.smoothing_mm

    warp_tissue_dseg = pe.Node(
        ants.ApplyTransforms(
            dimension=3,
            interpolation="GenericLabel",
            default_value=0,
            args="-u int",
            num_threads=omp_nthreads,
        ),
        name="warp_tissue_dseg",
        n_procs=omp_nthreads,
    )
    warp_tissue_dseg.inputs.input_image = template_priors.inputs.dseg
    warp_tissue_dseg.inputs.output_image = "space-T1w_desc-template_dseg.nii.gz"

    warp_priors = pe.MapNode(
        ants.ApplyTransforms(
            dimension=3, interpolation="Linear", float=True, num_threads=omp_nthreads
        ),
        iterfield=["input_image"],
        name="warp_priors",
        n_procs=omp_nthreads,
    )

    atropos = pe.Node(
        niu.Function(
            function=run_atropos,
            input_names=[
                "t1w_brain",
                "brain_mask",
                "priors",
                "use_atropos",
                "prior_weight",
                "iterations",
                "convergence_threshold",
                "mrf_smoothing",
                "mrf_radius_vox",
                "num_threads",
            ],
            output_names=["dseg", "probseg", "error"],
        ),
        name="atropos",
        n_procs=omp_nthreads,
    )
    atropos.inputs.prior_weight = norm.prior_weight
    atropos.inputs.iterations = norm.atropos.iterations
    atropos.inputs.convergence_threshold = norm.atropos.convergence_threshold
    atropos.inputs.mrf_smoothing = norm.atropos.mrf_smoothing
    atropos.inputs.mrf_radius_vox = norm.atropos.mrf_radius_vox
    atropos.inputs.num_threads = omp_nthreads

    select = pe.Node(
        niu.Function(
            function=select_segmentation,
            input_names=[
                "atropos_dseg",
                "atropos_probseg",
                "atropos_error",
                "use_atropos",
                "priors",
                "brain_mask",
                "class_names",
                "gm_fraction_range",
                "force_atropos",
                "vessel_dseg",
                "vessel_values",
                "vessel_label",
            ],
            output_names=["dseg", "probseg", "qc_json", "warnings_json"],
        ),
        name="select_segmentation",
    )
    select.inputs.class_names = class_names
    select.inputs.gm_fraction_range = list(cfg.species.gm_fraction_range)
    select.inputs.force_atropos = bool(cfg.species.force_atropos)
    select.inputs.vessel_values = list(tpl.tissue_priors.vessels)
    select.inputs.vessel_label = vessels_label(cfg)

    # fmt: off
    wf.connect([
        (template_priors, warp_priors, [("priors", "input_image")]),
        (inputnode, warp_tissue_dseg, [("t1w_brain", "reference_image"),
                                       (("std2anat_xfm", _as_list), "transforms")]),
        (warp_tissue_dseg, select, [("output_image", "vessel_dseg")]),
        (inputnode, warp_priors, [("t1w_brain", "reference_image"),
                                  (("std2anat_xfm", _as_list), "transforms")]),
        (inputnode, atropos, [("t1w_brain", "t1w_brain"),
                              ("brain_mask", "brain_mask"),
                              ("use_atropos", "use_atropos")]),
        (warp_priors, atropos, [("output_image", "priors")]),
        (atropos, select, [("dseg", "atropos_dseg"),
                           ("probseg", "atropos_probseg"),
                           ("error", "atropos_error")]),
        (inputnode, select, [("use_atropos", "use_atropos"),
                             ("brain_mask", "brain_mask")]),
        (warp_priors, select, [("output_image", "priors")]),
        (select, outputnode, [("dseg", "dseg"),
                              ("probseg", "probseg"),
                              ("qc_json", "qc_json"),
                              ("warnings_json", "warnings_json")]),
    ])
    # fmt: on
    return wf


# Function-node and connection helpers are re-executed by Nipype from their source, so
# their annotations must only use builtins and their imports live inside the body.
def _as_list(item: str) -> list:
    return [item]


def priors_mem_gb(dseg: str) -> float:
    """Memory (GB) of :func:`make_template_priors` on the template grid of ``dseg``.

    About 32 bytes per voxel (three float32 classes, their smoothing temporaries and the
    inputs), read from the header only; 1.4 GB for the 0.25 mm NMT31Sym grid.
    """
    import nibabel as nib

    return 32 * int(np.prod(nib.load(dseg).shape[:3], dtype=np.uint64)) / 1024**3


def make_template_priors(
    dseg: str, brain_mask: str, class_names: list, class_values: list, fwhm_mm: float
) -> list:
    """Write one template-space prior per class (see :func:`build_tissue_priors`)."""
    import os

    import nibabel as nib
    import numpy as np

    from monkeybiz.workflows.anat.segmentation import build_tissue_priors

    seg_img = nib.load(dseg)
    mask_img = nib.load(brain_mask)
    if seg_img.shape[:3] != mask_img.shape[:3] or not np.allclose(seg_img.affine, mask_img.affine):
        raise ValueError(f"{dseg} and {brain_mask} are not on the same grid")
    priors = build_tissue_priors(
        np.asanyarray(seg_img.dataobj),
        np.asanyarray(mask_img.dataobj),
        class_values,
        fwhm_mm,
        seg_img.header.get_zooms()[:3],
    )
    out = []
    for i, name in enumerate(class_names):
        img = nib.Nifti1Image(priors[..., i], seg_img.affine, seg_img.header)
        img.set_data_dtype(np.float32)
        path = os.path.abspath(f"tpl_label-{name}_probseg.nii.gz")
        img.to_filename(path)
        out.append(path)
    return out


def run_atropos(
    t1w_brain: str,
    brain_mask: str,
    priors: list,
    use_atropos: bool,
    prior_weight: float,
    iterations: int,
    convergence_threshold: float,
    mrf_smoothing: float,
    mrf_radius_vox: int,
    num_threads: int,
) -> tuple:
    """Run Atropos with prior-probability initialisation; never raises.

    Returns:
        ``(dseg, probseg, error)``: the Atropos label image and posteriors in class order,
        or ``(None, [], message)`` when Atropos was skipped (``use_atropos`` false) or
        failed.
    """
    import os
    import shutil

    from nipype.interfaces.ants import Atropos

    if not use_atropos:
        return None, [], "skipped (use_atropos is false)"
    for i, prior in enumerate(priors, start=1):
        shutil.copyfile(prior, f"prior_{i:02d}.nii.gz")
    atropos = Atropos(
        dimension=3,
        intensity_images=[t1w_brain],
        mask_image=brain_mask,
        initialization="PriorProbabilityImages",
        prior_image=os.path.abspath("prior_%02d.nii.gz"),
        number_of_tissue_classes=len(priors),
        prior_weighting=prior_weight,
        likelihood_model="Gaussian",
        mrf_smoothing_factor=mrf_smoothing,
        mrf_radius=[mrf_radius_vox] * 3,
        n_iterations=iterations,
        convergence_threshold=convergence_threshold,
        save_posteriors=True,
        output_posteriors_name_template="atropos_posterior_%02d.nii.gz",
        out_classified_image_name="atropos_dseg.nii.gz",
        num_threads=num_threads,
    )
    try:
        result = atropos.run()
    except Exception as exc:  # any Atropos failure triggers the template-prior fallback
        return None, [], f"{type(exc).__name__}: {exc}"
    posteriors = sorted(result.outputs.posteriors)
    if len(posteriors) != len(priors):
        return None, [], f"Atropos wrote {len(posteriors)} posteriors for {len(priors)} classes"
    return result.outputs.classified_image, posteriors, None


def select_segmentation(
    atropos_dseg: str,
    atropos_probseg: list,
    atropos_error: str,
    use_atropos: bool,
    priors: list,
    brain_mask: str,
    class_names: list,
    gm_fraction_range: list,
    force_atropos: bool = False,
    vessel_dseg: str | None = None,
    vessel_values: list | None = None,
    vessel_label: int | None = None,
) -> tuple:
    """Accept the Atropos result or fall back to the argmax of the warped priors.

    The fallback probseg maps are the warped priors renormalised to sum to one inside
    ``brain_mask`` (zero outside); a mask voxel that no warped prior reaches gets equal
    probabilities and label 0 in the dseg.

    Vessels: with ``vessel_dseg`` (the template dseg on the T1w grid), its
    ``vessel_values`` voxels inside ``brain_mask`` get ``vessel_label`` in the dseg of
    either method (written to ``tissue_dseg.nii.gz``), replacing the class they had; the
    probseg maps are unchanged.

    The GM fraction is GM / (GM + WM + CSF) voxel counts inside ``brain_mask`` (GM is the
    class named ``"GM"``), counted after the vessels are labelled, so vessel voxels are in
    neither the numerator nor the denominator. Writes ``segmentation_qc.json`` with
    ``segmentation_method`` (``"atropos"`` or ``"template-prior"``), ``gm_fraction``,
    ``gm_fraction_range``, ``atropos_gm_fraction`` (null when Atropos did not run),
    ``atropos_error`` and ``fallback_reason`` (null when Atropos was accepted),
    ``force_atropos`` and ``vessels_mm3`` (the vessel label's volume, null without
    ``vessel_dseg``), plus ``segmentation_warnings.json``. With ``force_atropos`` an
    Atropos GM fraction outside the range is kept (with a warning) and an Atropos failure
    raises ``RuntimeError``.

    Returns:
        ``(dseg, probseg, qc_json, warnings_json)``.
    """
    import json
    import os

    import nibabel as nib
    import numpy as np

    mask_img = nib.load(brain_mask)
    mask = np.asanyarray(mask_img.dataobj) > 0
    gm_label = class_names.index("GM") + 1
    lo, hi = (float(v) for v in gm_fraction_range)
    vessels = None
    if vessel_dseg is not None:
        template = np.rint(np.asanyarray(nib.load(vessel_dseg).dataobj)).astype(np.int64)
        if template.shape[:3] != mask.shape:
            raise ValueError(f"{vessel_dseg} is not on the grid of {brain_mask}")
        vessels = mask & np.isin(template, list(vessel_values or []))

    def with_vessels(labels):
        if vessels is None:
            return labels
        labels = np.asarray(labels).astype(np.uint8)
        labels[vessels] = int(vessel_label)
        return labels

    def gm_fraction(labels):
        labelled = mask & (labels >= 1) & (labels <= len(class_names))
        n = np.count_nonzero(labelled)
        return float(np.count_nonzero(labelled & (labels == gm_label)) / n) if n else 0.0

    warnings = []
    atropos_gm = None
    reason = None
    if not use_atropos:
        reason = "Atropos disabled (--no-atropos)"
    elif atropos_error:
        if force_atropos:
            raise RuntimeError(
                f"Atropos failed and --force-atropos disables the template-prior "
                f"fallback: {atropos_error}"
            )
        reason = f"Atropos failed: {atropos_error}"
    else:
        atropos_labels = with_vessels(np.asanyarray(nib.load(atropos_dseg).dataobj))
        atropos_gm = gm_fraction(atropos_labels)
        if not lo <= atropos_gm <= hi:
            implausible = (
                f"Atropos GM fraction {atropos_gm:.3f} is outside the plausible species "
                f"range [{lo:g}, {hi:g}]"
            )
            if force_atropos:
                warnings.append(
                    {
                        "stage": "segmentation",
                        "message": f"{implausible}; kept because of --force-atropos.",
                    }
                )
            else:
                reason = implausible

    if reason is None:
        method, dseg, probseg = "atropos", atropos_dseg, list(atropos_probseg)
        fraction = atropos_gm
        labels = atropos_labels
    else:
        method = "template-prior"
        if use_atropos:
            warnings.append(
                {
                    "stage": "segmentation",
                    "message": f"{reason}; using the warped template priors instead.",
                }
            )
        stack = np.stack([np.asanyarray(nib.load(p).dataobj, dtype=np.float32) for p in priors])
        stack = np.clip(stack, 0.0, None)  # interpolation can leave tiny negatives
        stack[:, ~mask] = 0.0
        total = stack.sum(axis=0)
        reached = mask & (total > 0)
        labels = np.where(reached, np.argmax(stack, axis=0) + 1, 0).astype(np.uint8)
        labels = with_vessels(labels)
        # Renormalise to sum to one in the mask; mask voxels no warped prior reaches get
        # equal probabilities and stay unlabelled (0) rather than being forced into a class.
        stack[:, reached] /= total[reached]
        stack[:, mask & ~reached] = 1.0 / len(class_names)
        dseg = os.path.abspath("template_prior_dseg.nii.gz")
        seg_img = nib.Nifti1Image(labels, mask_img.affine, mask_img.header)
        seg_img.set_data_dtype(np.uint8)
        seg_img.to_filename(dseg)
        probseg = []
        for i, name in enumerate(class_names):
            path = os.path.abspath(f"template_prior_label-{name}_probseg.nii.gz")
            img = nib.Nifti1Image(stack[i], mask_img.affine, mask_img.header)
            img.set_data_dtype(np.float32)
            img.to_filename(path)
            probseg.append(path)
        fraction = gm_fraction(labels)
        if not lo <= fraction <= hi:
            warnings.append(
                {
                    "stage": "segmentation",
                    "message": f"Template-prior GM fraction {fraction:.3f} is outside the "
                    f"plausible species range [{lo:g}, {hi:g}]; check the brain mask and "
                    "the normalisation.",
                }
            )

    if vessels is not None and method == "atropos":  # the Atropos labels plus the vessels
        dseg = os.path.abspath("tissue_dseg.nii.gz")
        seg_img = nib.Nifti1Image(labels.astype(np.uint8), mask_img.affine, mask_img.header)
        seg_img.set_data_dtype(np.uint8)
        seg_img.to_filename(dseg)
    voxel_mm3 = float(np.prod(mask_img.header.get_zooms()[:3]))
    qc = {
        "segmentation_method": method,
        "gm_fraction": fraction,
        "gm_fraction_range": [lo, hi],
        "atropos_gm_fraction": atropos_gm,
        "atropos_error": atropos_error or None,
        "fallback_reason": reason,
        "force_atropos": bool(force_atropos),
        "vessels_mm3": None if vessels is None else float(vessels.sum() * voxel_mm3),
    }
    qc_json = os.path.abspath("segmentation_qc.json")
    with open(qc_json, "w") as f:
        json.dump(qc, f, indent=2)
    warnings_json = os.path.abspath("segmentation_warnings.json")
    with open(warnings_json, "w") as f:
        json.dump(warnings, f, indent=2)
    return dseg, probseg, qc_json, warnings_json
