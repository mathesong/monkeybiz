"""Full-domain similarity of a registration pose.

``antsAI`` and ``antsRegistration`` score a pose on the overlap of the two images only,
so a pose that pushes most of one image outside the other (the head shifted off the
template, the neck on the brain) can score well on what little overlaps.
:func:`full_domain_similarity` scores the pose over the whole domain of the fixed image
instead: the moving image is carried into that domain through the pose and counted as 0
outside its own field of view, and the Mattes mutual information is measured over every
voxel. A good brain-extraction search pose scores clearly lower (better) than a runaway
pose; the magnitude depends on the field of view and the contrast, so the score ranks poses of one
image and is not compared with a threshold.

The full-domain score alone can prefer a start whose head overlaps well but whose
registration over-scales or misplaces the brain. :func:`masked_similarity` scores a
candidate's own affine (the quick registration's, not the search pose) the same way but
only inside the template brain mask dilated by
``species.normalisation.brain_extraction.fixed_mask_dilation_mm`` (the quick
registration's first fixed mask), the region the registration is meant to align; the
start with the lowest masked score is kept and the full-domain score breaks ties and
stands in when no masked score exists
(:func:`~monkeybiz.workflows.anat.brainmask.pick_start`). It separated the correct
starts from the over-scaled ones where the full-domain score did not (the development
record). Like the full-domain score it ranks candidates of one image and is not
compared with a threshold, except by the advisory that reports it, whose floor
(``max_masked_mi``) was measured with a 3 mm dilation.

Both ANTs calls of each function run single-threaded
(:data:`~monkeybiz.workflows.pet.coreg.SINGLE_THREAD_ENV`), so a choice between starts
made on these scores never depends on the thread scheduling (ITK's multi-threaded metric
reduction changes the value with the thread count;
:mod:`monkeybiz.workflows.anat.brainmask`, "Determinism").

Every import is inside the function: it runs in Nipype Function nodes.
"""

from __future__ import annotations


def full_domain_similarity(
    fixed: str,
    moving: str,
    transforms: list[str],
    workdir: str,
    out_name: str = "scored.nii.gz",
    *,
    mi_bins: int,
) -> float | None:
    """Mattes MI of ``moving`` carried into ``fixed``'s domain through ``transforms``.

    ``antsApplyTransforms`` (``transforms`` as ANTs takes them: the last applied first,
    none inverted; linear; 0 outside ``moving``'s field of view) writes
    ``workdir/out_name``, then ``MeasureImageSimilarity`` gives the Mattes MI with
    ``mi_bins`` bins over every voxel of ``fixed`` (no sampling). Lower (more negative)
    is more similar. Both run on one thread (module docstring).

    Args:
        fixed: The reference image (its grid is the domain).
        moving: The image the pose moves (whole, not cropped).
        transforms: The pose, fixed to moving point mapping (an ``antsAI`` result).
        workdir: Where both ANTs calls run (created).
        out_name: File name of the resampled ``moving``.
        mi_bins: Histogram bins (the callers in
            :mod:`~monkeybiz.workflows.anat.brainmask` pass the bins of the ``antsAI``
            search metric, ``ai_kwargs["metric"][1]``).

    Returns:
        The metric value, or None when either call fails (never raises).
    """
    import os

    from nipype.interfaces import ants

    from monkeybiz.workflows.pet.coreg import SINGLE_THREAD_ENV

    one_thread = {"num_threads": 1, "environ": dict(SINGLE_THREAD_ENV)}
    try:
        os.makedirs(workdir, exist_ok=True)
        moved = ants.ApplyTransforms(
            dimension=3, input_image=os.path.abspath(moving),
            reference_image=os.path.abspath(fixed),
            transforms=[os.path.abspath(t) for t in transforms], interpolation="Linear",
            default_value=0, float=True, output_image=out_name, **one_thread,
        ).run(cwd=workdir).outputs.output_image  # fmt: skip
        result = ants.MeasureImageSimilarity(
            dimension=3, metric="Mattes", fixed_image=os.path.abspath(fixed),
            moving_image=moved, metric_weight=1.0, radius_or_number_of_bins=int(mi_bins),
            sampling_strategy="None", sampling_percentage=1.0, **one_thread,
        ).run(cwd=workdir)  # fmt: skip
        return float(result.outputs.similarity)
    except Exception:  # noqa: BLE001 - a missing score is recorded, never raised
        return None


def masked_similarity(
    fixed: str,
    moving: str,
    affine: str,
    fixed_mask: str,
    workdir: str,
    *,
    mi_bins: int,
) -> float | None:
    """Mattes MI of ``moving`` carried into ``fixed``'s grid, over ``fixed_mask`` only.

    ``antsApplyTransforms`` (one forward transform ``affine``, not inverted; linear; 0
    outside ``moving``'s field of view) writes ``workdir/masked_scored.nii.gz``, then
    ``MeasureImageSimilarity`` gives the Mattes MI with ``mi_bins`` bins over the voxels
    inside ``fixed_mask`` (no sampling). Lower (more negative) is more similar. Both run
    on one thread (module docstring).

    Args:
        fixed: The reference image (its grid is the domain).
        moving: The image the affine moves.
        affine: The candidate's affine, fixed to moving point mapping.
        fixed_mask: Mask on ``fixed``'s grid; only its voxels enter the metric (the
            callers pass the template brain mask dilated by ``fixed_mask_dilation_mm``).
        workdir: Where both ANTs calls run (created).
        mi_bins: Histogram bins (the callers in
            :mod:`~monkeybiz.workflows.anat.brainmask` pass the bins of the ``antsAI``
            search metric, ``ai_kwargs["metric"][1]``).

    Returns:
        The metric value, or None when either call fails (never raises).
    """
    import os

    from nipype.interfaces import ants

    from monkeybiz.workflows.pet.coreg import SINGLE_THREAD_ENV

    one_thread = {"num_threads": 1, "environ": dict(SINGLE_THREAD_ENV)}
    try:
        os.makedirs(workdir, exist_ok=True)
        moved = ants.ApplyTransforms(
            dimension=3, input_image=os.path.abspath(moving),
            reference_image=os.path.abspath(fixed),
            transforms=[os.path.abspath(affine)], interpolation="Linear",
            default_value=0, float=True, output_image="masked_scored.nii.gz", **one_thread,
        ).run(cwd=workdir).outputs.output_image  # fmt: skip
        result = ants.MeasureImageSimilarity(
            dimension=3, metric="Mattes", fixed_image=os.path.abspath(fixed),
            moving_image=moved, fixed_image_mask=os.path.abspath(fixed_mask),
            metric_weight=1.0, radius_or_number_of_bins=int(mi_bins),
            sampling_strategy="None", sampling_percentage=1.0, **one_thread,
        ).run(cwd=workdir)  # fmt: skip
        return float(result.outputs.similarity)
    except Exception:  # noqa: BLE001 - a missing score is recorded, never raised
        return None
