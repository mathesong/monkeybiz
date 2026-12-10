"""ANTs head motion correction engine (``--hmc-engine ants``): no FreeSurfer, no FSL.

.. autofunction:: init_hmc_ants_wf

The robust-template loop PETPrep drives through FreeSurfer's ``mri_robust_template``
(``petprep.workflows.pet.hmc``), rebuilt from numpy/scipy and
``antsRegistration``, with the same output files as the FreeSurfer engine
(:func:`~monkeybiz.workflows.pet.hmc.init_hmc_wf`), so everything downstream is
unchanged.

Algorithm (PETPrep's option in brackets)
----------------------------------------
1. Frame selection [``get_start_frame``]: frames whose midpoint follows
   ``hmc.start_time_s`` are estimated; the earlier ones receive the transform of the
   first estimated frame [``update_list_transforms``].
2. Preprocessing of the selected frames [``fslmaths -kernel gauss -fmean`` then
   ``fslmaths -thrp``]: Gaussian smoothing with FWHM ``hmc.fwhm_mm`` as a normalised
   convolution (zero outside the image, divided by the smoothed image of ones, which is
   what ``-fmean`` does at the edges, matching fslmaths), then every voxel below
   ``hmc.threshold_frac`` of the robust range (the 2nd to 98th percentile,
   :data:`ROBUST_RANGE_PCT`, as FSL defines it) is zeroed.
3. Initial template [``--inittp``]: the selected frame ``hmc.init_frame`` (an index into
   the *selected* frames, as PETPrep's ``--inittp``) or, under ``auto``, the frame with
   the largest voxel sum after thresholding [``_find_highest_uptake_frame``]; with
   ``hmc.ants.init_template: mean`` the mean of the preprocessed frames [``--inittp 0``].
4. Intensity scaling [``--iscale``] (``hmc.ants.iscale``): every preprocessed frame is
   scaled to the geometric mean of the frame totals, so the frames meet the template at
   one intensity level.
5. ``hmc.ants.iterations`` template iterations [mri_robust_template's loop]: every frame
   (moving) is registered to the template (fixed) by one rigid ``antsRegistration`` stage
   (``settings.hmc.ants``: MI by default, which recovers the known motion of a kinetic
   phantom best, ``docs/usage.md``; MeanSquares is the
   intensity-difference cost mri_robust_template minimises robustly; dense sampling;
   single-threaded, the frames in parallel as MapNode jobs; the metric restricted to the
   template's non-zero voxels dilated by ``hmc.ants.mask_dilation_mm``, about 2.5 times
   faster than the whole field of view), starting from its transform of the previous
   iteration. The transforms are then moved to the mean head position
   [mri_robust_template's unbiased template: the mean transform becomes the identity] and
   the template becomes the mean of the aligned frames [``--average 0``]. The last pass is
   not moved: its transforms are the registrations to the last template, as
   mri_robust_template's LTAs (whose mean is not exactly the identity either), which
   brings the two engines closer.
   With ``hmc.init_frame_fix`` [``--fixtp --noit``] there is one pass, the template
   stays the initial frame and that frame's transform is the identity.
6. Outputs: one ITK text file with one ``AffineTransform_float_3_3`` block per frame of
   the whole series, written by nitransforms' ``ITKLinearTransformArray`` exactly as
   PETPrep's ``LTAList2ITK`` writes it; block ``f`` maps template-grid points (LPS) to frame
   ``f`` points, which is what ``antsRegistration`` writes with the template fixed and
   the frame moving and what ``Transform(PETORIG, PETREF)`` holds (registry docstring). The
   template grid is the PET grid (mri_robust_template ``--cras`` on frames sharing one
   geometry gives the same grid). ``template`` is the last pass's template: the mean of
   the aligned preprocessed (smoothed, thresholded and, with ``iscale``, intensity-scaled)
   frames, or the preprocessed initial frame in fixed-frame mode, which is what
   ``--petref template`` uses, as PETPrep uses mri_robust_template's template.
   ``petref`` (the grid the series is resampled onto) is that template rebuilt
   from the raw, unsmoothed frames (``hmc_petref.nii.gz`` of the ``finalise`` node; with
   ``iscale`` each frame is scaled before averaging, so it is not a physical mean);
   ``motion_params`` come from PETPrep's ``FSLMotionParams`` on the transforms, as with
   the FreeSurfer engine.

PETPrep's memory policy (``hmc.memory_policy: auto``; ``plan_hmc_resource_policy``) fixes
the initial frame when more than 40 frames are selected or the estimated memory reaches
32 GB, and may subsample: a guard for ``mri_robust_template``'s memory, applied to the
FreeSurfer engine only (:func:`~monkeybiz.workflows.pet.hmc.init_hmc_wf`). The ANTs
engine needs no such safeguard (one frame pair per job): it iterates unless
``hmc.init_frame_fix`` is set, whatever the frame count, and never subsamples. What the
policy would decide for the FreeSurfer engine is recorded in ``hmc.json``
(``freesurfer_memory_policy``) for information (the two engines are not interchangeable
in either mode, so the mode follows the user's choice, not a FreeSurfer memory guard).

Node graph
----------
``validate_pet -> split_frames -> select_frames -> preprocess (MapNode) -> init_template
-> [template_mask_1] -> register_1 (MapNode) -> update_template_1 -> [template_mask_2] ->
register_2 -> ... -> update_template_N -> finalise -> motion_params``; ``collect_qc``
gathers the iteration QC into ``qc_outputs`` (``hmc_json`` and ``warnings_json``).
External commands: ``antsRegistration`` only.

QC
--
``hmc.json`` holds the FreeSurfer engine's fields (``engine: "ants"``,
``subsample_threshold`` null, ``fixed_frame`` true when ``hmc.init_frame_fix`` is set,
``fixed_by_memory_policy`` always false), ``freesurfer_memory_policy`` (with
``memory_policy: auto``: ``would_fix_frame``, ``reason`` and ``estimated_memory_gb`` of
PETPrep's policy, which this engine does not follow), the ``hmc.ants`` settings (``ants``),
``n_passes`` (registration passes run: ``hmc.ants.iterations``, or 1 in fixed-frame
mode), ``init_index`` (0-based among the selected frames) and ``iterations``: per pass
``mean_displacement_mm`` and ``max_displacement_mm`` (how far each frame's transform
moved the template's intensity centroid compared with the previous pass, the identity
before the first; always measured on the recentred transforms, so the last pass, which
is not recentred, is comparable), ``mean_rotation_deg``, ``mean_offset_mm`` (distance of
the frames' mean transform from the identity at that centroid; the last pass keeps this
offset in its transforms) and ``recentred``. A last pass whose mean displacement exceeds
``hmc.ants.update_warn_mm`` is a warning.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig

os.environ.setdefault("NIPYPE_NO_ET", "1")

#: FSL's robust range (``fslmaths -thrp``, ``fslstats -r``): 2nd and 98th percentile.
ROBUST_RANGE_PCT = (2.0, 98.0)
#: Gaussian FWHM to sigma.
FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def ants_hmc_registration_parameters(cfg: MonkeybizConfig) -> dict[str, Any]:
    """``ants.Registration`` inputs of the per-frame rigid stage (``settings.hmc.ants``).

    Images, the initial transform and the output prefix are not included. Single-threaded
    for determinism (as every rigid registration of monkeybiz,
    :data:`~monkeybiz.workflows.pet.coreg.RIGID_NUM_THREADS`).
    """
    from monkeybiz.workflows.pet.coreg import RIGID_NUM_THREADS, SINGLE_THREAD_ENV

    a = cfg.settings.hmc.ants
    levels = len(a.shrink_factors)
    if len(a.smoothing_sigmas) != levels or len(a.registration_iterations) != levels:
        raise ValueError(
            "settings.hmc.ants: shrink_factors, smoothing_sigmas and registration_iterations "
            f"need one entry per level, got {a.shrink_factors}, {a.smoothing_sigmas}, "
            f"{a.registration_iterations}"
        )
    return {
        "dimension": 3,
        "transforms": ["Rigid"],
        "transform_parameters": [(float(a.gradient_step),)],
        "metric": [a.metric],
        "metric_weight": [1.0],
        "radius_or_number_of_bins": [int(a.radius_or_number_of_bins)],
        "sampling_strategy": ["None" if a.sampling_percentage >= 1 else "Regular"],
        "sampling_percentage": [float(a.sampling_percentage)],
        "number_of_iterations": [[int(n) for n in a.registration_iterations]],
        "convergence_threshold": [float(a.convergence_threshold)],
        "convergence_window_size": [int(a.convergence_window)],
        "shrink_factors": [[int(s) for s in a.shrink_factors]],
        "smoothing_sigmas": [[float(s) for s in a.smoothing_sigmas]],
        "sigma_units": ["vox"],
        "winsorize_lower_quantile": float(a.winsorize_quantiles[0]),
        "winsorize_upper_quantile": float(a.winsorize_quantiles[1]),
        "use_histogram_matching": False,
        "collapse_output_transforms": True,
        "float": True,
        "verbose": False,
        "num_threads": RIGID_NUM_THREADS,
        "environ": dict(SINGLE_THREAD_ENV),
    }


# ---- numerical helpers (imported by the Function nodes) ---------------------------------


def smooth_threshold(data: np.ndarray, zooms, fwhm_mm: float, threshold_frac: float):
    """PETPrep's HMC preprocessing without FSL: Gaussian ``-fmean`` smoothing, ``-thrp``.

    Args:
        data: One frame.
        zooms: Voxel sizes (mm) of its three axes.
        fwhm_mm: Gaussian FWHM (``hmc.fwhm_mm``).
        threshold_frac: Fraction of the robust range below which voxels are zeroed
            (``hmc.threshold_frac``; PETPrep's ``thresh`` node gets ``100 *`` it).

    Returns:
        The smoothed, thresholded frame (float32).
    """
    from scipy import ndimage

    data = np.asarray(data, dtype=np.float64)
    sigma = [fwhm_mm * FWHM_TO_SIGMA / float(z) for z in zooms]
    smoothed = ndimage.gaussian_filter(data, sigma, mode="constant")
    weight = ndimage.gaussian_filter(np.ones_like(data), sigma, mode="constant")
    smoothed = smoothed / weight
    lo, hi = np.percentile(smoothed, ROBUST_RANGE_PCT)
    smoothed[smoothed < lo + threshold_frac * (hi - lo)] = 0
    return smoothed.astype(np.float32)


def rigid_mean(matrices: list[np.ndarray], centre: np.ndarray) -> np.ndarray:
    """Mean of rigid 4x4 point maps: mean rotation, and the mean image of ``centre``."""
    from scipy.spatial.transform import Rotation

    R = Rotation.from_matrix([M[:3, :3] for M in matrices]).mean().as_matrix()
    target = np.mean([M[:3, :3] @ centre + M[:3, 3] for M in matrices], axis=0)
    out = np.eye(4)
    out[:3, :3] = R
    out[:3, 3] = target - R @ centre
    return out


def centroid_lps(img) -> np.ndarray:
    """Intensity-weighted centroid of an image in LPS physical coordinates (mm)."""
    data = np.asanyarray(img.dataobj).astype(np.float64)
    weights = np.clip(data, 0, None)
    total = weights.sum()
    idx = np.indices(data.shape).reshape(3, -1)
    if total > 0:
        vox = idx @ weights.ravel() / total
    else:
        vox = (np.array(data.shape) - 1) / 2
    ras = img.affine[:3, :3] @ vox + img.affine[:3, 3]
    return ras * np.array([-1.0, -1.0, 1.0])


def resample_to_template(frame, template, M_lps: np.ndarray) -> np.ndarray:
    """Resample ``frame`` onto the ``template`` grid with the ITK point map ``M_lps``.

    ``M_lps`` maps template points to frame points (LPS), as the HMC transforms do.
    Trilinear interpolation, zero outside the frame.
    """
    from scipy import ndimage

    from monkeybiz.transforms.convert import lps_to_ras

    vox2vox = np.linalg.inv(frame.affine) @ lps_to_ras(M_lps) @ template.affine
    data = np.asanyarray(frame.dataobj).astype(np.float64)
    return ndimage.affine_transform(
        data, vox2vox[:3, :3], offset=vox2vox[:3, 3], order=1, mode="constant", cval=0.0
    )


def mean_of_aligned(frames, template, matrices, iscale: bool) -> tuple[np.ndarray, list]:
    """Mean of the frames aligned onto the template grid, optionally intensity scaled.

    With ``iscale`` each aligned frame is multiplied by ``g / total_f`` (``total_f`` its
    voxel sum, ``g`` the geometric mean of the totals), so the frames enter the mean at a
    common level and the mean keeps the level of the series.

    Returns:
        The mean (float64) and the scale factors.
    """
    aligned = [
        resample_to_template(f, template, M).astype(np.float32)
        for f, M in zip(frames, matrices, strict=True)
    ]
    scales = [1.0] * len(aligned)
    if iscale:
        totals = np.array([max(float(a.sum()), np.finfo(float).tiny) for a in aligned])
        g = float(np.exp(np.mean(np.log(totals))))
        scales = [g / t for t in totals]
    mean = np.zeros(aligned[0].shape, dtype=np.float64)
    for s, a in zip(scales, aligned, strict=True):
        mean += s * a
    return mean / len(aligned), [float(s) for s in scales]


# ---- Function nodes ---------------------------------------------------------------------


def split_frames(in_file: str) -> list:
    """Write every frame of the 4D ``in_file`` as a float32 3D NIfTI (Function node)."""
    import os

    import nibabel as nib
    import numpy as np

    img = nib.load(in_file)
    header = img.header.copy()
    header.set_data_dtype(np.float32)
    out = []
    for i in range(img.shape[3]):
        data = np.asanyarray(img.dataobj[..., i]).astype(np.float32)
        frame = nib.Nifti1Image(data, img.affine, header)
        frame.header.set_data_shape(data.shape)
        path = os.path.abspath(f"frame_{i:04d}.nii.gz")
        frame.to_filename(path)
        out.append(path)
    return out


def preprocess_frame(in_file: str, fwhm_mm: float, threshold_frac: float) -> str:
    """Smooth and threshold one frame (MapNode; :func:`smooth_threshold`)."""
    import os

    import nibabel as nib

    from monkeybiz.workflows.pet.hmc_ants import smooth_threshold

    img = nib.load(in_file)
    data = smooth_threshold(img.get_fdata(), img.header.get_zooms()[:3], fwhm_mm, threshold_frac)
    name = os.path.basename(in_file).replace(".nii.gz", "_smooth_thresh.nii.gz")
    out = os.path.abspath(name)
    nib.Nifti1Image(data, img.affine, img.header).to_filename(out)
    return out


def scale_frames(in_files: list) -> list:
    """Scale every frame to the geometric mean of the frame totals (Function node).

    ``hmc.ants.iscale``: the frames reach the registration at one intensity level, as
    ``mri_robust_template --iscale`` brings them to the template's, which an
    intensity-difference metric (``MeanSquares``) needs; MI (the default) is unaffected,
    but the template is the mean of the scaled frames either way.
    """
    import os

    import nibabel as nib
    import numpy as np

    imgs = [nib.load(f) for f in in_files]
    data = [img.get_fdata(dtype=np.float32) for img in imgs]
    totals = np.array([max(float(d.sum(dtype=np.float64)), np.finfo(float).tiny) for d in data])
    g = float(np.exp(np.mean(np.log(totals))))
    out = []
    for f, img, d, t in zip(in_files, imgs, data, totals, strict=True):
        path = os.path.abspath(os.path.basename(f).replace(".nii.gz", "_iscale.nii.gz"))
        nib.Nifti1Image((d * (g / t)).astype(np.float32), img.affine, img.header).to_filename(path)
        out.append(path)
    return out


def initial_template(
    in_files: list,
    init_frame,
    init_template: str,
    iscale: bool,
    template_files: list | None = None,
) -> tuple:
    """The initial template and the initial frame (Function node).

    Args:
        in_files: The preprocessed (smoothed, thresholded) selected frames: the initial
            frame is chosen among them, by PETPrep's own ``_find_highest_uptake_frame``
            under ``auto`` (the largest voxel sum).
        init_frame: ``hmc.init_frame`` (``auto`` or an index into the selected frames).
        init_template: ``frame`` or ``mean`` (``hmc.ants.init_template``).
        iscale: Intensity-scale the frames of a ``mean`` template.
        template_files: The frames the template is taken from (the intensity-scaled
            frames with ``hmc.ants.iscale``; ``in_files`` when None). Their totals are
            all equal, so the uptake is never read from them.

    Returns:
        ``(template, init_index, uptake)``: the template file, the 0-based index of the
        initial frame and every frame's voxel sum.
    """
    import os

    import nibabel as nib
    import numpy as np
    from petprep.workflows.pet.hmc import _find_highest_uptake_frame

    from monkeybiz.workflows.pet.hmc_ants import mean_of_aligned

    uptake = [float(np.sum(nib.load(f).get_fdata(dtype=np.float32))) for f in in_files]
    if init_frame in (None, "auto"):
        index = _find_highest_uptake_frame(list(in_files)) - 1  # PETPrep's is 1-based
    else:
        index = int(init_frame)
    imgs = [nib.load(f) for f in (template_files or in_files)]
    out = os.path.abspath("template_0.nii.gz")
    if init_template == "mean":
        mean, _ = mean_of_aligned(imgs, imgs[index], [np.eye(4)] * len(imgs), iscale)
        like = imgs[index]
        nib.Nifti1Image(mean.astype(np.float32), like.affine, like.header).to_filename(out)
    else:
        imgs[index].to_filename(out)
    return out, index, uptake


def template_mask(template: str, dilation_mm: float) -> str:
    """The template's support (non-zero voxels) dilated by ``dilation_mm`` (Function node).

    The fixed-image mask of the next registration pass: dense sampling then visits only
    the head and a margin around it instead of the whole field of view.
    """
    import os

    import nibabel as nib
    import numpy as np
    from scipy import ndimage

    img = nib.load(template)
    support = np.asanyarray(img.dataobj) > 0
    if dilation_mm > 0 and support.any():
        zooms = img.header.get_zooms()[:3]
        support = ndimage.distance_transform_edt(~support, sampling=zooms) <= dilation_mm
    out = os.path.abspath(os.path.basename(template).replace(".nii.gz", "_mask.nii.gz"))
    nib.Nifti1Image(support.astype(np.uint8), img.affine).to_filename(out)
    return out


def update_template(
    forward_transforms: list,
    in_files: list,
    template: str,
    init_index: int,
    fixed: bool,
    iscale: bool,
    iteration: int,
    previous: list | None = None,
    recentre: bool = True,
) -> tuple:
    """Move the transforms to the mean head position and rebuild the template.

    Function node run after each registration pass.

    Args:
        forward_transforms: ``antsRegistration`` outputs, one list of one file per frame.
        in_files: The preprocessed frames (moving images).
        template: This pass's template (the fixed image); its grid is kept.
        init_index: The initial frame among ``in_files``.
        fixed: Fixed-frame mode (``hmc.init_frame_fix``; never PETPrep's memory policy):
            no mean-position step, the initial frame's transform is the identity and the
            template stays the initial frame.
        iscale: Intensity-scale the frames before averaging.
        iteration: 1-based pass number (file names, QC).
        previous: The previous pass's output transforms (None for the first pass).
        recentre: Move the transforms to the mean head position (every pass but the
            last: the final transforms are the registrations to the last template).

    Returns:
        ``(xfms, template, qc)``: one ITK text transform per frame (template to frame,
        zero centre), the new template, and the QC dictionary of this pass.
    """
    import os

    import nibabel as nib
    import numpy as np
    from scipy.spatial.transform import Rotation

    from monkeybiz.transforms.convert import (
        is_proper_rotation,
        itk_affine_to_matrix,
        matrix_to_itk_affine,
    )
    from monkeybiz.workflows.pet.hmc_ants import centroid_lps, mean_of_aligned, rigid_mean

    files = [f[0] if isinstance(f, list | tuple) else f for f in forward_transforms]
    matrices = [itk_affine_to_matrix(f) for f in files]
    for f, M in zip(files, matrices, strict=True):
        if not is_proper_rotation(M):
            raise ValueError(f"{f} is not a proper rigid rotation:\n{M}")
    tpl = nib.load(template)
    centre = centroid_lps(tpl)
    offset_mm = 0.0
    if fixed:
        matrices[init_index] = np.eye(4)
        centred = matrices
    else:
        mean_xfm = rigid_mean(matrices, centre)
        offset_mm = float(np.linalg.norm(mean_xfm[:3, :3] @ centre + mean_xfm[:3, 3] - centre))
        to_mean = np.linalg.inv(mean_xfm)
        centred = [M @ to_mean for M in matrices]
        if recentre:
            matrices = centred

    # The update is measured on the recentred transforms whether or not this pass keeps
    # them (the previous passes' were recentred), so the offset of the last pass's mean
    # from the identity (mean_offset_mm) is not counted as an update.
    prev = [np.eye(4)] * len(matrices)
    if previous:
        prev = [itk_affine_to_matrix(f) for f in previous]
    moves = [
        float(np.linalg.norm((M[:3, :3] @ centre + M[:3, 3]) - (P[:3, :3] @ centre + P[:3, 3])))
        for M, P in zip(centred, prev, strict=True)
    ]
    turns = [
        float(np.degrees(Rotation.from_matrix(M[:3, :3] @ P[:3, :3].T).magnitude()))
        for M, P in zip(centred, prev, strict=True)
    ]

    xfms = []
    for k, M in enumerate(matrices):
        path = os.path.abspath(f"iter{iteration}_frame{k:03d}.txt")
        matrix_to_itk_affine(M, path)
        xfms.append(path)

    out = os.path.abspath(f"template_{iteration}.nii.gz")
    if fixed:
        tpl.to_filename(out)
    else:
        mean, _ = mean_of_aligned([nib.load(f) for f in in_files], tpl, matrices, iscale)
        nib.Nifti1Image(mean.astype(np.float32), tpl.affine, tpl.header).to_filename(out)
    qc = {
        "iteration": iteration,
        "mean_displacement_mm": float(np.mean(moves)),
        "max_displacement_mm": float(np.max(moves)),
        "mean_rotation_deg": float(np.mean(turns)),
        "mean_offset_mm": offset_mm,
        "recentred": bool(recentre and not fixed),
    }
    return xfms, out, qc


def finalise(raw_frames: list, xfms: list, start_idx: int, template: str, iscale: bool) -> tuple:
    """Write PETPrep's per-frame ITK file and the petref (Function node).

    Args:
        raw_frames: Every frame of the series, unsmoothed.
        xfms: The last pass's transforms, one per selected frame (template to frame).
        start_idx: Index of the first selected frame; the frames before it receive the
            first selected frame's transform (PETPrep's ``update_list_transforms``).
        template: The final template (its grid is the petref grid).
        iscale: Intensity-scale the frames before averaging.

    Returns:
        ``(xforms, petref)``: the ITK multi-block file (nitransforms'
        ``ITKLinearTransformArray``, as PETPrep's ``LTAList2ITK``) and the mean of the
        aligned raw selected frames.
    """
    import os

    import nibabel as nib
    import nitransforms as nt
    import numpy as np

    from monkeybiz.transforms.convert import itk_affine_to_matrix, lps_to_ras
    from monkeybiz.workflows.pet.hmc_ants import mean_of_aligned

    matrices = [itk_affine_to_matrix(f) for f in xfms]
    padded = [matrices[0]] * int(start_idx) + matrices
    if len(padded) != len(raw_frames):
        raise ValueError(f"{len(padded)} transforms for {len(raw_frames)} frames")
    ras = np.stack([lps_to_ras(M) for M in padded], axis=0)
    xforms = os.path.abspath("hmc_xforms.txt")
    nt.io.itk.ITKLinearTransformArray.from_ras(ras).to_filename(xforms)

    tpl = nib.load(template)
    selected = [nib.load(f) for f in raw_frames[int(start_idx) :]]
    mean, _ = mean_of_aligned(selected, tpl, matrices, iscale)
    header = selected[0].header.copy()
    header.set_data_dtype(np.float32)
    petref = os.path.abspath("hmc_petref.nii.gz")
    nib.Nifti1Image(mean.astype(np.float32), tpl.affine, header).to_filename(petref)
    return xforms, petref


def qc_outputs(
    info: dict, warnings: list, iterations: list, init_index: int, update_warn_mm: float
) -> tuple:
    """Write ``hmc.json`` and ``warnings.json`` with the per-iteration QC (Function node)."""
    import json
    import os

    info = {**info, "init_index": int(init_index), "iterations": list(iterations)}
    warnings = list(warnings)
    last = iterations[-1] if iterations else None
    if last and len(iterations) > 1 and last["mean_displacement_mm"] > update_warn_mm:
        warnings.append(
            {
                "stage": "hmc",
                "message": f"ANTs HMC had not settled after {len(iterations)} iterations: "
                f"the last one still moved the frames by {last['mean_displacement_mm']:.2f} "
                f"mm on average (hmc.ants.update_warn_mm {update_warn_mm:g}); consider "
                "raising hmc.ants.iterations",
            }
        )
    out = []
    for data, name in ((info, "hmc.json"), (warnings, "warnings.json")):
        path = os.path.abspath(name)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        out.append(path)
    return tuple(out)


# ---- workflow ---------------------------------------------------------------------------


def _function(func, inputs: list[str], outputs: list[str], name: str, **kw) -> pe.Node:
    return pe.Node(
        niu.Function(function=func, input_names=inputs, output_names=outputs), name=name, **kw
    )


def init_hmc_ants_wf(
    cfg: MonkeybizConfig,
    omp_nthreads: int = 1,
    *,
    pet_file: str | Path,
    metadata: Mapping[str, Any],
    name: str = "hmc_wf",
) -> pe.Workflow:
    """Build the ANTs head motion correction workflow (module docstring).

    Same ``inputnode`` (``pet_file``) and ``outputnode`` fields
    (:data:`~monkeybiz.workflows.pet.hmc.OUTPUT_FIELDS`) and the same registry entry as
    :func:`~monkeybiz.workflows.pet.hmc.init_hmc_wf`'s HMC-on branch, which calls this
    function for ``hmc.engine: ants``.

    Args:
        cfg: Loaded configuration (``settings.hmc`` and ``settings.hmc.ants``).
        omp_nthreads: Unused: every registration is single-threaded and the frames run
            in parallel (kept for the signature of the other workflows).
        pet_file: The raw 4D PET (frame count at build time).
        metadata: Its sidecar (frame timing).
        name: Workflow name.

    Returns:
        The workflow, with ``wf.registry`` holding ``Transform(PETORIG, PETREF)``.
    """
    from nipype.interfaces import ants
    from niworkflows.interfaces.header import ValidateImage
    from petprep.interfaces.confounds import FSLMotionParams
    from petprep.workflows.pet.hmc import get_start_frame, plan_hmc_resource_policy

    from monkeybiz.utils.boilerplate import hmc_ants_desc
    from monkeybiz.utils.metadata import frame_times
    from monkeybiz.workflows.pet.hmc import (
        OUTPUT_FIELDS,
        _largemem_gb,
        _n_frames,
        hmc_info,
        hmc_registry,
    )

    hmc = cfg.settings.hmc
    a = hmc.ants
    largemem = _largemem_gb(pet_file)  # the nodes holding every selected frame
    starts, durations, _ = frame_times(metadata)
    n_frames = _n_frames(pet_file)
    info, warnings = hmc_info(cfg, True, pet_file=pet_file, metadata=metadata)
    start_idx = get_start_frame(durations.tolist(), float(hmc.start_time_s), starts.tolist())
    n_selected = n_frames - start_idx
    fixed = bool(hmc.init_frame_fix)  # never PETPrep's memory policy (module docstring)
    if hmc.memory_policy == "auto":
        policy = plan_hmc_resource_policy(
            str(pet_file),
            start_time=float(hmc.start_time_s),
            frame_durations=durations.tolist(),
            frame_start_times=starts.tolist(),
            fixed_frame=fixed,
        )
        info["freesurfer_memory_policy"] = {
            "would_fix_frame": bool(policy["auto_limited"]),
            "reason": policy["reason"] or None,
            "estimated_memory_gb": float(policy["estimated_memory_gb"]),
        }
    if hmc.init_frame not in (None, "auto") and int(hmc.init_frame) >= n_selected:
        raise ValueError(
            f"hmc.init_frame {hmc.init_frame} indexes the frames after hmc.start_time_s "
            f"({n_selected} of them)"
        )
    n_iter = 1 if fixed else int(a.iterations)
    info.update(
        engine="ants",
        first_estimated_frame=start_idx + 1,
        fixed_frame=fixed,
        n_passes=n_iter,
        subsample_threshold=None,
        ants=a.to_dict(),
    )
    if start_idx == n_frames - 1:
        warnings.append(
            {
                "stage": "hmc",
                "message": f"no frame midpoint after start time {hmc.start_time_s} s: "
                "motion is estimated on the last frame only",
            }
        )

    wf = pe.Workflow(name=name)
    wf.__desc__ = hmc_ants_desc(cfg, fixed=fixed, n_passes=n_iter)

    inputnode = pe.Node(niu.IdentityInterface(fields=["pet_file"]), name="inputnode")
    outputnode = pe.Node(niu.IdentityInterface(fields=OUTPUT_FIELDS), name="outputnode")
    validate_pet = pe.Node(ValidateImage(), name="validate_pet")
    split = _function(split_frames, ["in_file"], ["out"], name="split_frames")
    select = pe.Node(niu.Select(index=list(range(start_idx, n_frames))), name="select_frames")
    preprocess = pe.MapNode(
        niu.Function(
            function=preprocess_frame,
            input_names=["in_file", "fwhm_mm", "threshold_frac"],
            output_names=["out"],
        ),
        iterfield=["in_file"],
        name="preprocess",
    )
    preprocess.inputs.fwhm_mm = float(hmc.fwhm_mm)
    preprocess.inputs.threshold_frac = float(hmc.threshold_frac)
    init = _function(
        initial_template,
        ["in_files", "init_frame", "init_template", "iscale", "template_files"],
        ["template", "init_index", "uptake"],
        name="init_template",
        mem_gb=largemem,
    )
    init.inputs.init_frame = hmc.init_frame
    init.inputs.init_template = "frame" if fixed else a.init_template
    init.inputs.iscale = bool(a.iscale)
    # fmt: off
    wf.connect([
        (inputnode, validate_pet, [("pet_file", "in_file")]),
        (validate_pet, split, [("out_file", "in_file")]),
        (split, select, [("out", "inlist")]),
        (select, preprocess, [("out", "in_file")]),
    ])
    # fmt: on
    frames_src = (preprocess, "out")  # the moving images of every pass
    if a.iscale:
        scale = _function(
            scale_frames, ["in_files"], ["out"], name="scale_frames", mem_gb=largemem
        )
        wf.connect(preprocess, "out", scale, "in_files")
        frames_src = (scale, "out")
    wf.connect(preprocess, "out", init, "in_files")  # the uptake of the unscaled frames
    if a.iscale:
        wf.connect(scale, "out", init, "template_files")

    reg_params = ants_hmc_registration_parameters(cfg)
    collect_qc = pe.Node(niu.Merge(n_iter), name="collect_qc")
    template_src, xfm_src = (init, "template"), None
    for i in range(1, n_iter + 1):
        iterfield = ["moving_image"] + (["initial_moving_transform"] if xfm_src else [])
        register = pe.MapNode(
            ants.Registration(**reg_params, output_transform_prefix="hmc_"),
            iterfield=iterfield,
            name=f"register_{i}",
            n_procs=1,
        )
        update = _function(
            update_template,
            [
                "forward_transforms",
                "in_files",
                "template",
                "init_index",
                "fixed",
                "iscale",
                "iteration",
                "previous",
                "recentre",
            ],
            ["xfms", "template", "qc"],
            name=f"update_template_{i}",
            mem_gb=largemem,
        )
        update.inputs.fixed = fixed
        update.inputs.iscale = bool(a.iscale)
        update.inputs.iteration = i
        update.inputs.recentre = i < n_iter
        # fmt: off
        wf.connect([
            (frames_src[0], register, [(frames_src[1], "moving_image")]),
            (template_src[0], register, [(template_src[1], "fixed_image")]),
            (register, update, [("forward_transforms", "forward_transforms")]),
            (frames_src[0], update, [(frames_src[1], "in_files")]),
            (template_src[0], update, [(template_src[1], "template")]),
            (init, update, [("init_index", "init_index")]),
            (update, collect_qc, [("qc", f"in{i}")]),
        ])
        # fmt: on
        if a.mask_dilation_mm is not None:
            mask = _function(
                template_mask, ["template", "dilation_mm"], ["out"], name=f"template_mask_{i}"
            )
            mask.inputs.dilation_mm = float(a.mask_dilation_mm)
            # fmt: off
            wf.connect([
                (template_src[0], mask, [(template_src[1], "template")]),
                (mask, register, [("out", "fixed_image_masks")]),
            ])
            # fmt: on
        if xfm_src:
            # fmt: off
            wf.connect([
                (xfm_src[0], register, [(xfm_src[1], "initial_moving_transform")]),
                (xfm_src[0], update, [(xfm_src[1], "previous")]),
            ])
            # fmt: on
        template_src, xfm_src = (update, "template"), (update, "xfms")

    final = _function(
        finalise,
        ["raw_frames", "xfms", "start_idx", "template", "iscale"],
        ["xforms", "petref"],
        name="finalise",
        mem_gb=largemem,
    )
    final.inputs.start_idx = start_idx
    final.inputs.iscale = bool(a.iscale)
    motion_params = pe.Node(FSLMotionParams(), name="motion_params")
    qc = _function(
        qc_outputs,
        ["info", "warnings", "iterations", "init_index", "update_warn_mm"],
        ["hmc_json", "warnings_json"],
        name="qc_outputs",
    )
    qc.inputs.info = info
    qc.inputs.warnings = warnings
    qc.inputs.update_warn_mm = float(a.update_warn_mm)
    # fmt: off
    wf.connect([
        (split, final, [("out", "raw_frames")]),
        (xfm_src[0], final, [(xfm_src[1], "xfms")]),
        (template_src[0], final, [(template_src[1], "template")]),
        (final, motion_params, [("xforms", "xfm_file"), ("petref", "petref_file")]),
        (collect_qc, qc, [("out", "iterations")]),
        (init, qc, [("init_index", "init_index")]),
        (final, outputnode, [("xforms", "hmc_xforms"), ("petref", "petref")]),
        (template_src[0], outputnode, [(template_src[1], "template")]),
        (motion_params, outputnode, [("out_file", "motion_params")]),
        (qc, outputnode, [("hmc_json", "hmc_json"), ("warnings_json", "warnings_json")]),
    ])
    # fmt: on
    wf.registry = hmc_registry()
    return wf
