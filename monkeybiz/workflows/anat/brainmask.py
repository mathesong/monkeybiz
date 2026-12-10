"""Template-prior brain extraction of the T1w.

.. autofunction:: init_brain_extraction_wf

Steps: the T1w orientation check (the raw T1w, or a working copy with a corrected header:
:func:`init_orientation_node`); N4 on that T1w; a quick registration of the N4 T1w
(moving) to the template whole-head T1w (fixed), whose inverse carries the template brain
mask onto the T1w grid (``GenericLabel``). The registration starts from an ``antsAI``
rigid search (rotations and translations,
``species.normalisation.brain_extraction.initialisation``) run on copies of both images
resampled to ``initialisation.resolution_mm``, then runs rigid, affine and SyN stages on
the coarsest levels of the species pyramid
(``species.normalisation.brain_extraction``). The template is the fixed image so that the
metric is computed over the template's tight head field of view; with the T1w fixed,
its face and neck would take part in the metric and, from a centre-of-mass start, the
template brain can land over the orbits. That undilated
warped mask is the ``template_mask`` output (``desc-template_mask``); a copy dilated by
one voxel restricts the second N4 on the raw T1w (giving ``t1w_preproc``). The refined
mask (below) is the ``brain_mask`` output and the one whose volume is checked against
``species.brain_volume_ml_range`` (outside it a warning is written but nothing fails);
``t1w_brain`` is ``t1w_preproc`` times that mask dilated by one voxel, a safety margin so
the brain edge is never cut off the images that registration and Atropos see.

Refinement
----------
The template brain mask includes a CSF margin and follows the quick registration, which
can be imprecise at the vertex: the warped mask can bulge dorsally into dura and
scalp, unnoticed by the volume check (still in range) and by Atropos (which runs inside
the mask and labels scalp as tissue). Two steps refine it
(``species.brain_mask_refinement``), each checked by the same guard
(:func:`guard_change`): a step that removes or adds more than ``max_change_frac`` of
its input, or takes the volume below the lower end of ``species.brain_volume_ml_range``
from at or above it, is not used (its input is kept) and a warning (stage
:data:`REFINEMENT_STAGE`) is written, since a refinement that removes a quarter of the
brain is a failure, not a fix.

1. Tissue refinement, always (:func:`refine_brain_mask`), as ANTs brain extraction does:
   Atropos on ``t1w_preproc`` inside the warped mask dilated by ``dilation_mm``, with four
   classes: the three tissue priors of the segmentation
   (:func:`~monkeybiz.workflows.anat.segmentation.make_template_priors`, carried onto the
   T1w by the quick registration like the mask) and an "other" prior, the dilated shell
   outside the warped mask smoothed like the tissue priors, all renormalised to sum to
   one (:func:`refinement_priors`); prior weight, iterations and MRF from
   ``species.normalisation``. The voxels whose three tissue posteriors sum above
   ``min_brain_posterior`` are kept, holes filled, the largest connected component kept
   and the mask closed by ``closing_mm`` (:func:`mask_from_posterior`). The tissue
   Atropos of the segmentation is unchanged and runs inside the final mask.
2. CT skull clip, when the subject has a CT (``anat_ct``,
   :func:`~monkeybiz.utils.bids.choose_anat_ct`: the session CT acquired closest to the
   T1w, a CT-only one for a subject without PET). The CT is registered rigidly to the
   T1w here (:func:`~monkeybiz.workflows.pet.ct.init_ct_t1w_wf`: the PET workflow's CT
   preparation and CT to T1w registration, same parameters, smoothing in units of the
   PET voxel or, without PET, of ``settings.ct.no_pet_voxel_mm``, single-threaded,
   fixed mask the tissue-refined mask dilated by
   ``species.ct_morphology.t1w_mask_dilation_mm``), and the PET workflow of that session
   reuses the transform. The closed skull interior is the
   bone (``settings.ct.bone_threshold_hu``) closed with radius ``ct_closing_mm``
   (dilation, 3D hole filling, erosion back) without the bone
   (:func:`~monkeybiz.workflows.pet.ct.closed_skull_interior`), carried onto the T1w grid
   through ``Transform(CT -> T1W)``; the clip keeps its component that overlaps the mask
   most. The closing closes the vault and the convexity, not the skull base: the closed
   interior runs through the foramen magnum into the neck canal and the face, several
   times the brain volume. The clip therefore
   separates the cranial cavity from it with an opening of ``cavity_opening_mm``
   (:func:`~monkeybiz.workflows.pet.ct.cranial_cavity`, on a working grid of
   ``settings.ct.downsample_to_mm``, :func:`cavity_on_grid`): eroded by that radius, the
   component holding the brain-mask centroid, regrown inside the closed interior by a
   geodesic distance of ``cavity_regrowth_mm`` (larger than the radius, so a frontal pole
   too narrow for the erosion comes back); the neck canal, narrower than twice the radius,
   stays cut off beyond that distance (with a sphinx-like head pose, which puts the back
   of the brain at the foramen magnum, soft tissue behind the skull can pass the closed
   interior and is removed by the cavity). The cavity is dilated by ``ct_tolerance_mm``
   (the registration error) and intersected with the refined mask
   (:func:`clip_brain_mask`). What the clip still does not police: the orbits, where the
   bone is thin or absent on a low-dose CT, and any region where the CT to T1w
   registration is off by more than the tolerance. ``cavity_opening_mm`` 0 uses the
   closed interior without the opening. An interior of the clip above
   ``max_interior_ratio`` times the species brain-volume maximum is a warning (an open
   interior: the clip trimmed little). The anatomical CT registration is checked as the
   PET coregistration checks it (:func:`~monkeybiz.workflows.pet.coreg.ct_skull_check`:
   the registration's skull interior against the tissue-refined mask, Dice and volume
   ratio), since with ``--anat-only`` or ``--no-ct-init`` no PET stage does.

Rescue of a failed extraction: when the warped template mask lies above the species
range widened by ``template_mask_margin_frac`` (the extraction is declared failed, as
:func:`check_brain_volume` declares it, and oversized: a mask below the range stays a
failure, since a clip only removes), the clip runs without the change cap and without
the volume-ratio test of the registration check, keeping the volume floor and the skull
Dice. The cap protects a mask believed correct; once the extraction is declared failed it
protects nothing, while the skull Dice still tells a usable CT registration from a bad
one (a mask in the wrong place fails it). The clipped mask is used only when its volume
lies within ``species.brain_volume_ml_range``; :func:`check_brain_volume` then clears
``brain_extraction_failed`` and writes the counted :data:`CT_RESCUE_WARNING` instead of
:data:`BRAIN_EXTRACTION_FAILED`, and the transform sidecar's ``RegistrationCheck`` records
``VolumeRatioChecked`` false.

``brainmask_qc.json`` (:func:`brain_mask_qc`) records the volumes before and after each
step, the fractions removed, the closed interior and the cranial cavity, the CT used and
its date gap to the T1w, and the guard decisions; a clip that removes more than
``settings.brain_mask_refinement.advisory_removed_frac`` adds an advisory
(:data:`CT_CLIP_ADVISORY`).

The quick registration only moves a mask; its transform is not registered (the T1w to
template transforms come from :mod:`monkeybiz.workflows.anat.normalisation`). Its affine
part (T1w to template head, the template grid of the normalisation) is the ``init_xfm``
output, which starts the normalisation: from a centre-of-mass start, a head rotated by
some 20 to 30 degrees from the template can make the normalisation put the cerebellum
behind the head.

Head-pose search start
----------------------
When the orientation check corrected the header (decision ``rotated``), the search starts
from the check's best rigid pose (:func:`pose_search_start`): the low-resolution T1w is
turned by the inverse of that pose (the head tilt left after the snap to an axis rotation)
and the quick registration composes that turn with the search result
(:func:`search_initial_transforms`). From the centre of mass alone a large tilt lies
beyond the search's rotation grid ("Search QC"). With ``--t1w-orientation header`` (the
default), or a check that kept the header
(``header``, ``ambiguous`` or ``failed``), the low-resolution T1w keeps its header
orientation: a confirmed header is trusted, and a pose found by the check on a correct
header (for example a head pitched strongly in the scanner, whose pose would replace the
head-cap start and can put the brain extraction on the skull base) does not start the
search.

``antsAI`` starts from the translation that aligns the intensity centres of mass of the
two images. On a T1w whose field of view takes in the face and a long neck that centre
lies far below the brain (by a centimetre or more), and a search started
there can settle on the neck. So, with
``species.normalisation.brain_extraction.initialisation.start`` ``head_cap`` (the
default), the search moves a copy of that (possibly posed) image that is zero outside a
sphere of ``crop_radius_mm`` around the head cap, the centroid of the top
``head_cap_depth_mm`` of the Otsu head mask along the world superior axis
(:func:`~monkeybiz.workflows.anat.headcap.head_cap_start`): its centre of mass, where the
search starts, lies near the brain and the neck takes no part in the metric. The quick
registration still runs on the whole N4 T1w. ``centre_of_mass`` moves the uncropped copy
(the plain search inputs). An image without a head foreground falls back
to the centre-of-mass start with a recorded reason. ``initialisation_search.start`` in
``brain_volume_qc.json`` records the start: the pose start, ``mode``, the crop centre
(``crop_centre_ras``) and the search's start point (``start_point_ras``, both in the T1w
world) and any ``fallback``; the search's angles and offsets are relative to that start
point.

Search QC
---------
``brain_volume_qc.json`` records where the ``antsAI`` search ended (:func:`search_qc`:
rotation about each axis, translation offset from the search's start, the centre of mass
of the image it moved, and its norm ``start_to_result_mm``, the searched range and the
axes beyond it, split into ``rotation_boundary`` and ``translation_boundary``) and the
rotation of the quick registration's affine and its scale factors
(``quick_registration_scale_factors``, the singular values of its linear part, template
to T1w). With the default search (an arc of +-18 degrees about each axis sampled in 15
degree steps, translations of +-0, 20, 20 mm in 10 mm steps, then 10 local iterations
from each start) the starts cover poses within about 15 degrees and 20 mm of the
search's start and the local optimisation reaches about one step beyond, still
correctly, so an axis counts as beyond the grid only more than one step out.

Retry (:func:`retry_quick_registration`, node ``quick_reg``): when the warped template
brain mask is outside ``species.brain_volume_ml_range``, the search ended beyond its
translation grid, or a scale factor of the quick registration's affine lies outside
``species.normalisation.brain_extraction.scale_range`` (:func:`retry_reasons`; a correct
pose whose masked registration over-scaled the template), or the head and brain registrations
disagree (the template
brain mask carried onto the T1w by the affine of the unmasked head registration,
``head_reg``, "Fixed mask and head check", overlaps the first start's with a Dice,
``head_brain_dice``, below ``species.normalisation.brain_extraction.min_head_brain_dice``:
a masked registration caught in a wrong basin, which the volume and scale checks can
miss), the search and the quick registration run again. The first retry, when the head
registration gave a mask (a Dice was measured), starts from its affine alone (no
search, no pose: start ``"head registration"``, offset ``[0, 0, 0]``; one quick
registration). Then the retries start from the crop centre moved by each of
``species.normalisation.brain_extraction.initialisation.retry_offsets_mm``
(:func:`_run_candidate`). When the first start came from the orientation check's pose
(decision ``rotated``), the plain header start runs first among the retries: the
head-cap crop of the low-resolution T1w before the pose, searched and registered
without the pose transform, that is the start without the pose, on the header the check
corrected (header mode's first start). When the first start already is the
plain header (every decision but ``rotated``), no such candidate is added. The crop
offsets all compose the same pose and can all end in the same over-scaled basin while
the plain header start lies in the scale range; so whenever the retry runs, auto mode's
candidate set contains that start. The start kept (:func:`pick_start`) is,
among the starts whose scale factors lie in that range and whose carried mask is not
below the widened volume range (failing that, those not below it, then those in the
scale range, then all), the one whose own quick-registration affine scores the lowest masked
Mattes MI (:func:`~monkeybiz.workflows.anat.posescore.masked_similarity`: the N4 T1w
carried onto the template grid through that affine, measured inside the template brain
mask dilated by ``species.normalisation.brain_extraction.fixed_mask_dilation_mm``, the
quick registration's first fixed mask; ``masked_mi``). The full-domain Mattes MI of
the search pose breaks a tie and ranks alone when no start has a masked score
(:func:`~monkeybiz.workflows.anat.posescore.full_domain_similarity`: the whole,
uncropped T1w copy carried into the template domain through the search result, 0
outside its field of view): ``antsAI`` scores a pose on the overlap only, so a pose
that pushes the head off the template (the neck on the brain) can win there, while over
the whole domain a good pose scores clearly lower (better) than a runaway one. The mask volume
nearest the middle of the range
decides only when no start has a score. A retry is a full ``antsAI`` search plus the
Rigid, Affine and SyN quick registration, so the default five offsets cost up to five
times that stage again, plus one quick registration from the head registration's affine
(one more search with the plain header start), on implausible
subjects only. ``initialisation_search.start.retry`` records the reasons, every start
tried (``start``, the orientation check pose or the centre of mass, offset, warped mask
volume, translation boundary, score, scale factors and whether they lie in the range,
error), the start kept, whether a retry won and the first start's score;
``initialisation_search.full_domain_mi`` is the kept start's score (None for the
head-registration start, which ran no search). Every start tried records its
``masked_mi``, and the first start's is scored even when no retry runs (one more
``MeasureImageSimilarity``, ``retry.masked_mi``), so ``brain_volume_qc.json`` records
``kept_masked_mi`` and the ``max_masked_mi`` advisory applies on every subject;
``brain_volume_qc.json`` also records ``head_brain_dice`` (the first start),
``head_brain_dice_kept`` (the kept start against the same head mask) and
``kept_masked_mi``.
``retry_offsets_mm`` empty: no retry.

Warnings (stage ``brain_extraction``): the final brain mask outside the volume range; the
warped template mask still outside it after every start, :data:`BRAIN_EXTRACTION_FAILED`
(``brain_extraction_failed`` in the QC; the brain mask, segmentation and normalisation
are not usable, the anatomy is refused by ``--anat-derivatives``, and the message names
``--t1w-orientation auto``, since a mislabelled header in the default header mode fails
this way); the search beyond its translation grid, :data:`SEARCH_TRANSLATION_WARNING`;
a scale factor outside ``species.normalisation.brain_extraction.scale_range`` (the
template brain mask carried at the wrong size); the kept start's head/brain Dice still
below ``min_head_brain_dice``, :data:`HEAD_BRAIN_DICE_WARNING` (both mask volumes and the
Dice; it refuses ``--anat-derivatives`` reuse). A kept start whose masked MI lies above
``species.normalisation.brain_extraction.max_masked_mi`` (no start fits the template
brain; the brain mask is probably wrong) is the advisory
:data:`NO_START_FITS_ADVISORY`. A search beyond its rotation grid is an
advisory, :data:`SEARCH_ROTATION_ADVISORY` (not counted and not refusing reuse: the
local optimisation continues past the grid, and the brain mask and template-mask Dice
judge the result). A pose far outside the grid fails loudly (a T1w header rotated 90
degrees gives a brain mask far below the volume range and a low template-mask Dice). Such
header errors are corrected before this step by the orientation check
(:func:`init_orientation_node`, :mod:`monkeybiz.workflows.anat.orientation`), whose
output both N4 nodes read. The search runs single-threaded (:data:`SEARCH_NUM_THREADS`).

Determinism
-----------
The quick registration (``template_reg``, rigid, affine and SyN, and the same call of
every retry, :func:`_run_candidate`) and the unmasked head registration (``head_reg``) run
single-threaded (:data:`QUICK_REG_NUM_THREADS`, with
:data:`~monkeybiz.workflows.pet.coreg.SINGLE_THREAD_ENV` in their environment) whatever
``--omp-nthreads``, like the search. Their Mattes MI is dense and ``ANTS_RANDOM_SEED`` is
set, so the only run-to-run variation left is ITK's multi-threaded metric reduction:
with several threads (Nipype sets ``NSLOTS`` from ``num_threads``, which ITK honours) the
scale factors of the affine can vary between reruns of the same command, enough to flip
a start between basins, while one thread gives bit-identical transforms and masks. The
cost on the 2 mm template grid is about three times the 4-thread wall time per start. The
masked and full-domain MI that rank the starts
(:mod:`~monkeybiz.workflows.anat.posescore`) run single-threaded too, so the node
``quick_reg`` holds one process slot. Everything downstream that keeps
``--omp-nthreads`` (N4 in the mask, Atropos, the normalisation's SyN) is still not
bitwise reproducible.

Fixed mask and head check
-------------------------
Every stage of the quick registration (rigid, affine, SyN; the first start and every
retry) is restricted to a fixed mask, the template brain mask dilated by
``species.normalisation.brain_extraction.fixed_mask_dilation_mm``
(:func:`fixed_brain_mask`, nodes ``fixed_mask`` and ``fixed_masks``). Unmasked, the
metric covers the whole template head, and on animals with a thick scalp and temporal
muscle over the vertex it can stretch the template brain through the dark skull band
into the muscle (an over-scaled affine and an oversized mask, which Atropos then labels
tissue), inside the scale and volume ranges. Beside it an unmasked rigid plus affine
registration (``head_reg``) runs
from the same start; :func:`check_brain_volume` records both affines
(:func:`affine_scales_shears`: per-axis scales, shears, determinant), the template brain
mask volume each implies (its volume times the determinant) and the ratio of the head
determinant to the brain determinant. A ratio above
``species.normalisation.brain_extraction.max_head_brain_det_ratio`` is the advisory
:data:`HEAD_BRAIN_DISAGREEMENT` (not counted, never refusing reuse: the brain mask
follows the masked registration, and the ratio only says the whole-head fit is larger,
as a thick scalp makes it; the report's vertex panel shows the top of the brain). When a
retry start won, the head registration ran from the first start and the check is
skipped (``head_brain_check``); a brain affine with a determinant <= 0 (a reflection)
leaves no ratio, and ``head_brain_check`` says so.
"""

from __future__ import annotations

import numpy as np
from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig
from monkeybiz.utils.provenance import helper_source_hash
from monkeybiz.utils.templates import template_path
from monkeybiz.workflows.anat.headcap import head_cap_start
from monkeybiz.workflows.anat.normalisation import registration_parameters

#: Outputs of :func:`init_brain_extraction_wf`.
OUTPUT_FIELDS = [
    "t1w_preproc",
    "brain_mask",
    "template_mask",
    "t1w_brain",
    "init_xfm",
    "ct2t1w_xfm",
    "qc_json",
    "mask_qc_json",
    "warnings_json",
    "mask_warnings_json",
    "mask_meta",
    "ct_xfm_meta",
    "orientation_warnings_json",
    "orientation_meta",
]

#: Threads of the antsAI search, whatever ``--omp-nthreads`` (ITK's multi-threaded metric
#: reduction changes the result with the thread count; see
#: :mod:`monkeybiz.workflows.pet.coreg`, "Determinism").
SEARCH_NUM_THREADS = 1
#: Threads of the quick registration (``template_reg`` and every retry's) and of the
#: unmasked head registration (``head_reg``), whatever ``--omp-nthreads``, for the same
#: reason (module docstring, "Determinism").
QUICK_REG_NUM_THREADS = 1
#: Start of the counted warning of a warped template brain mask outside
#: ``species.brain_volume_ml_range`` after every start (:func:`check_brain_volume`); stage
#: ``brain_extraction``, which refuses ``--anat-derivatives`` reuse.
BRAIN_EXTRACTION_FAILED = "Brain extraction failed"
#: Start of the counted warning of a failed extraction rescued by the CT skull clip
#: (:func:`check_brain_volume`; module docstring, "Refinement").
CT_RESCUE_WARNING = "Brain extraction rescued by the CT clip"
#: Start of the counted warning of a quick-registration affine with a scale factor outside
#: ``species.normalisation.brain_extraction.scale_range`` (:func:`check_brain_volume`).
SCALE_RANGE_WARNING = "The quick registration of the brain extraction scales the template by"
#: Start of the counted warning of a search that ended beyond its translation grid.
SEARCH_TRANSLATION_WARNING = (
    "The antsAI head-pose search of the brain extraction ended on its translation boundary"
)
#: Start of the advisory of a search that ended beyond its rotation grid
#: (:data:`monkeybiz.reports.core.ADVISORY_MESSAGES`).
SEARCH_ROTATION_ADVISORY = (
    "The antsAI head-pose search of the brain extraction ended beyond its rotation grid"
)
#: Start of the advisory of an unmasked head registration that scales the template more
#: than the masked quick registration (:data:`monkeybiz.reports.core.ADVISORY_MESSAGES`).
HEAD_BRAIN_DISAGREEMENT = "The head and brain registrations of the brain extraction disagree"
#: Start of the counted warning of a kept start whose template brain mask overlaps the
#: one the head registration carries by a Dice below
#: ``species.normalisation.brain_extraction.min_head_brain_dice``
#: (:data:`monkeybiz.reports.core.WARNING_MESSAGES`: it begins like the advisory
#: :data:`HEAD_BRAIN_DISAGREEMENT` and is counted, refusing ``--anat-derivatives``).
HEAD_BRAIN_DICE_WARNING = (
    "The head and brain registrations of the brain extraction disagree on the brain mask"
)
#: Start of the advisory of a kept start whose masked Mattes MI lies above
#: ``species.normalisation.brain_extraction.max_masked_mi``
#: (:data:`monkeybiz.reports.core.ADVISORY_MESSAGES`).
NO_START_FITS_ADVISORY = "No start of the head-pose search fits the template brain"
#: The start-record reasons of an orientation check that ran but did not give the start
#: (:func:`pose_search_start`, :func:`orientation_check_ran`).
ORIENTATION_CHECK_RAN_REASONS = ("orientation check ambiguous", "orientation check failed",
                                  "orientation check header: header kept, pose not used")
#: What to do after :data:`BRAIN_EXTRACTION_FAILED` when the header was trusted
#: (``--t1w-orientation header``) and when the orientation check ran.
HEADER_FAILED_HINT = (
    "A T1w whose header orientation is mislabelled fails this way: check the brain mask "
    "and search-start figures and rerun with --t1w-orientation auto."
)
ORIENTATION_FAILED_HINT = (
    "The orientation check already ran (--t1w-orientation auto): check its decision in "
    "the Anatomical QC table and the brain mask and search-start figures; when the "
    "decision is ambiguous or failed, or the pose shown is wrong, correct the T1w header "
    "orientation by hand and rerun, otherwise check the T1w itself (field of view, "
    "contrast, a species that does not match the brain volume range)."
)
#: ``reason`` of the plain header start's record (:func:`retry_quick_registration`).
PLAIN_HEADER_REASON = "plain header start: a retry without the orientation check pose"


def search_settings(init) -> dict:
    """The antsAI search settings of an ``initialisation`` block, as a plain dict."""
    return {
        "search_factor_deg": float(init.search_factor_deg),
        "arc_fraction": float(init.arc_fraction),
        "translation_step_mm": float(init.translation_step_mm),
        "translation_range_mm": [float(v) for v in init.translation_range_mm],
    }


def search_interface_kwargs(cfg: MonkeybizConfig, init) -> dict:
    """The ``ants.AI`` keyword arguments of a rigid search for an ``initialisation`` block.

    Mattes MI with dense sampling and the metric settings of
    ``species.normalisation.registration``, single-threaded (:data:`SEARCH_NUM_THREADS`,
    the environment included); images and masks are left to the caller.
    """
    from monkeybiz.workflows.pet.coreg import SINGLE_THREAD_ENV

    reg = cfg.species.normalisation.registration
    return {
        "dimension": 3,
        # Dense sampling: with Regular sampling (random jitter) some ANTS_RANDOM_SEED
        # values can send the search far off the head (an empty brain mask).
        "metric": ("Mattes", int(reg.mi_bins), "None", 1.0),
        "transform": ("Rigid", float(reg.linear_gradient_step)),
        "search_factor": (float(init.search_factor_deg), float(init.arc_fraction)),
        "search_grid": (
            float(init.translation_step_mm),
            tuple(float(v) for v in init.translation_range_mm),
        ),
        "convergence": (
            int(init.iterations),
            float(reg.convergence_threshold),
            int(reg.convergence_window),
        ),
        "principal_axes": False,
        "num_threads": SEARCH_NUM_THREADS,
        "environ": dict(SINGLE_THREAD_ENV),
    }


def init_search_node(cfg: MonkeybizConfig, init, name: str = "init_search") -> pe.Node:
    """An ``antsAI`` rigid search node for an ``initialisation`` block (single-threaded;
    :func:`search_interface_kwargs`); images and masks are connected by the caller."""
    return pe.Node(
        ants.AI(**search_interface_kwargs(cfg, init)), name=name, n_procs=SEARCH_NUM_THREADS
    )


def search_qc(search_xfm: str, fixed_image: str, moving_image: str, search: dict) -> dict:
    """Where the ``antsAI`` search ended, and whether it ended on its boundary.

    ``antsAI`` starts from the translation that aligns the intensity centres of mass of
    the two (unmasked) images and tries every rotation of the grid (steps of
    ``search_factor_deg`` within +-``arc_fraction`` * 180 degrees about each axis) with
    every translation offset of the grid (steps of ``translation_step_mm`` within
    +-``translation_range_mm`` per axis), then optimises locally from each start. The
    result is on the boundary when a rotation angle lies more than one rotation step
    beyond the searched arc, or a translation offset (from the centre-of-mass start) more
    than one translation step beyond the searched range along an axis that was searched:
    the local optimisation from an edge start of the grid reaches about one step beyond
    it on correct results, so a result further out means that the best pose
    may lie outside the search.

    Args:
        search_xfm: The ``antsAI`` output (ITK ``Euler3DTransform``, binary ``.mat``).
        fixed_image: The fixed image the search ran on.
        moving_image: The moving image the search ran on.
        search: :func:`search_settings`.

    Returns:
        ``rotation_xyz_deg`` (Euler angles about the ITK x, y, z axes, LPS),
        ``rotation_deg`` (total angle), ``translation_offset_mm`` (from the
        centre-of-mass start of ``moving_image``, the image the search moved, LPS),
        ``searched_rotation_deg`` (half arc), ``searched_translation_mm``,
        ``rotation_step_deg``, ``translation_step_mm``, ``on_boundary`` and ``boundary``
        (the axes on the boundary, readable), split into ``rotation_boundary`` and
        ``translation_boundary``, and ``start_to_result_mm`` (the norm of
        ``translation_offset_mm``).
    """
    import numpy as np
    from scipy.io import loadmat

    from monkeybiz.workflows.pet.coreg import centre_of_mass_ras

    mat = loadmat(search_xfm)
    key = next(k for k in mat if k.startswith("Euler3DTransform_"))
    params = mat[key].ravel()
    angles = np.degrees(params[:3])
    lps = np.array([-1.0, -1.0, 1.0])
    start = centre_of_mass_ras(moving_image) * lps - centre_of_mass_ras(fixed_image) * lps
    offset = params[3:6] - start
    half_arc = float(search["arc_fraction"]) * 180.0
    ranges = [float(v) for v in search["translation_range_mm"]]
    rot_limit = half_arc + float(search["search_factor_deg"])
    step = float(search["translation_step_mm"])
    rotation_boundary = [
        f"rotation about {axis} {a:.1f} deg, beyond +-{rot_limit:g} (the searched "
        f"+-{half_arc:g} plus one step)"
        for axis, a in zip("xyz", angles, strict=True)
        if abs(a) > rot_limit
    ]
    translation_boundary = [
        f"translation along {axis} {t:.1f} mm, beyond +-{r + step:g} (the searched "
        f"+-{r:g} plus one step)"
        for axis, t, r in zip("xyz", offset, ranges, strict=True)
        if r > 0 and abs(t) > r + step
    ]
    boundary = rotation_boundary + translation_boundary
    from monkeybiz.transforms.convert import euler3d_rotation

    rot = euler3d_rotation(params[:3])
    angle = float(np.degrees(np.arccos(np.clip((np.trace(rot) - 1.0) / 2.0, -1.0, 1.0))))
    return {
        "rotation_xyz_deg": [float(a) for a in angles],
        "rotation_deg": angle,
        "translation_offset_mm": [float(t) for t in offset],
        "searched_rotation_deg": half_arc,
        "searched_translation_mm": ranges,
        "rotation_step_deg": float(search["search_factor_deg"]),
        "translation_step_mm": float(search["translation_step_mm"]),
        "on_boundary": bool(boundary),
        "boundary": boundary,
        "rotation_boundary": rotation_boundary,
        "translation_boundary": translation_boundary,
        "start_to_result_mm": float(np.linalg.norm(offset)),
    }


def pose_search_start(moving_image: str, orientation_qc: dict | None) -> tuple:
    """Where the brain extraction's head-pose search starts (Function node).

    When the orientation check corrected the header (decision ``rotated``), its best
    pose (``pose_rotation``, template world to the raw header
    world, followed by the applied correction ``rotation``) is the start: the low-resolution
    T1w copy is rotated by the inverse of that pose about its intensity centre of mass, so
    that the ``antsAI`` search runs around the template orientation, and the inverse
    rotation is returned as an ITK file for the quick registration to compose in front of
    the search result (:func:`search_initial_transforms`). Otherwise (``--t1w-orientation
    header``, a check that kept the header: ``header``, ambiguous or failed) the search
    starts as in header mode, from the centre of mass: the copy is returned
    unchanged and no file.

    Returns:
        ``(moving_image, start_xfms, start)``: the image the search moves, ``[]`` or the
        ITK file of the pose (rotated copy world to T1w world, as a resampling transform),
        and the QC record ``{"start": "orientation check pose" | "centre of mass",
        "rotation_deg", "reason"}``.
    """
    import os

    import nibabel as nib
    import numpy as np
    from scipy import ndimage

    from monkeybiz.transforms.convert import matrix_to_itk_affine, ras_to_lps
    from monkeybiz.workflows.anat.orientation import angle_deg

    oc = orientation_qc or {}
    pose, applied = oc.get("pose_rotation"), oc.get("rotation")
    if oc.get("decision") != "rotated" or pose is None or applied is None:
        if oc.get("decision") == "header":
            reason = "orientation check header: header kept, pose not used"
        else:
            reason = (f"orientation check {oc.get('decision')}" if oc
                      else "no orientation check")  # fmt: skip
        return moving_image, [], {"start": "centre of mass", "rotation_deg": 0.0,
                                  "reason": reason}  # fmt: skip
    # template world -> T1w world (the corrected header) rotation of the best pose
    residual = np.asarray(applied, dtype=float) @ np.asarray(pose, dtype=float)
    img = nib.load(moving_image)
    data = np.asanyarray(img.dataobj).astype(np.float32)
    ijk = np.asarray(ndimage.center_of_mass(np.where(data > 0, data, 0.0)))
    centre = img.affine[:3, :3] @ ijk + img.affine[:3, 3]
    S = np.eye(4)
    S[:3, :3] = residual.T
    S[:3, 3] = centre - residual.T @ centre
    out = nib.Nifti1Image(data, S @ img.affine)
    out.set_qform(S @ img.affine, code=1)
    out.set_sform(S @ img.affine, code=1)
    moved = os.path.abspath("t1w_lowres_posed.nii.gz")
    out.to_filename(moved)
    xfm = os.path.abspath("orientation_pose.txt")
    matrix_to_itk_affine(ras_to_lps(np.linalg.inv(S)), xfm)
    return moved, [xfm], {"start": "orientation check pose",
                          "rotation_deg": angle_deg(residual),
                          "reason": f"orientation check {oc.get('decision')}"}  # fmt: skip


def search_initial_transforms(start_xfms: list, search_xfm: str) -> list:
    """The quick registration's initial moving transforms (Function node): the pose
    start, if any, then the search result (ANTs applies the last one first, so a
    template point goes through the search result and then through the pose)."""
    return [*list(start_xfms or []), search_xfm]


def fixed_brain_mask(
    template_mask: str, dilation_mm: float, code_hash: str | None = None
) -> str:
    """The quick registration's fixed mask (Function node ``fixed_mask``; module
    docstring, "Fixed mask and head check"): ``template_mask`` dilated by ``dilation_mm``
    (Euclidean, the template's voxel sizes, :func:`dilate_mm`), ``uint8``; 0 writes the
    mask unchanged. ``code_hash`` is unused (it reruns the node when the helper modules
    change: :func:`monkeybiz.utils.provenance.helper_source_hash`).

    Returns:
        The absolute path of ``template_brain_mask_dilated.nii.gz``.
    """
    import os

    import nibabel as nib
    import numpy as np

    from monkeybiz.workflows.anat.brainmask import dilate_mm
    from monkeybiz.workflows.pet.coreg import save_like

    img = nib.load(template_mask)
    mask = np.asanyarray(img.dataobj) > 0
    dilated = dilate_mm(mask, float(dilation_mm), img.header.get_zooms()[:3])
    return save_like(dilated.astype(np.uint8), img,
                     os.path.abspath("template_brain_mask_dilated.nii.gz"))  # fmt: skip


def stage_masks(mask: str, n_stages: int) -> list:
    """``mask`` once per registration stage (Function node ``fixed_masks``)."""
    return [mask] * int(n_stages)


def affine_scales_shears(M: np.ndarray) -> dict:
    """Axis scales, shears and determinant of a 4x4 RAS affine (template to T1w).

    The linear part ``A`` is decomposed as ``A = Q @ U`` (QR, ``Q`` orthogonal, ``U``
    upper triangular with a positive diagonal): ``U``'s diagonal is the scale of each
    template axis (left-right, anterior-posterior, superior-inferior), its off-diagonal
    terms over the diagonal the shears.

    Returns:
        ``{"scales_ras": [LR, AP, SI], "shears": [xy, xz, yz], "max_abs_shear",
        "det"}``.
    """
    A = np.asarray(M, dtype=float)[:3, :3]
    _, U = np.linalg.qr(A)
    signs = np.where(np.diag(U) < 0, -1.0, 1.0)
    U = signs[:, None] * U
    shears = [U[0, 1] / U[0, 0], U[0, 2] / U[0, 0], U[1, 2] / U[1, 1]]
    return {"scales_ras": [float(U[i, i]) for i in range(3)],
            "shears": [float(v) for v in shears],
            "max_abs_shear": float(max(abs(v) for v in shears)),
            "det": float(np.linalg.det(A))}  # fmt: skip


def affine_scale_factors(affine_xfm: str) -> list[float] | None:
    """The scale factors (singular values, largest first) of an ITK affine file, the
    quick registration's (template to T1w; as :func:`check_brain_volume` records them);
    None when the file cannot be read."""
    from monkeybiz.transforms.convert import itk_affine_to_matrix
    from monkeybiz.workflows.pet.coreg import scale_factors

    try:
        return scale_factors(itk_affine_to_matrix(affine_xfm))
    except (OSError, ValueError, KeyError):
        return None


def scales_within_range(scales: list | None, scale_range: list | None) -> bool | None:
    """Every factor of ``scales`` inside ``scale_range``; None without either."""
    if scales is None or scale_range is None:
        return None
    lo, hi = (float(v) for v in scale_range)
    return all(lo <= float(f) <= hi for f in scales)


def retry_reasons(
    template_mask_ml: float,
    volume_range_ml: list,
    found: dict,
    scales: list | None = None,
    scale_range: list | None = None,
    template_mask_margin_frac: float = 0.0,
    head_brain_dice: float | None = None,
    min_head_brain_dice: float | None = None,
) -> list[str]:
    """Why the quick registration is retried from other starts (module docstring, "Search
    QC"): the warped template brain mask outside ``volume_range_ml`` widened by
    ``template_mask_margin_frac`` of each
    bound (the template-mask plausibility range of :func:`check_brain_volume`), the search ended on
    its translation boundary (``found``: :func:`search_qc`), a scale factor of the
    quick registration's affine (``scales``, :func:`affine_scale_factors`) outside
    ``scale_range`` (the factor named is the largest when one lies above the range, else
    the smallest), or the head and brain registrations disagree: the Dice of the
    template brain masks they carry onto the T1w (``head_brain_dice``,
    :func:`mask_dice`) below ``min_head_brain_dice`` (None for either: not checked).
    Empty: no retry."""
    lo, hi = (float(v) for v in volume_range_ml)
    margin = float(template_mask_margin_frac)
    lo, hi = lo * (1 - margin), hi * (1 + margin)
    reasons = []
    if not lo <= float(template_mask_ml) <= hi:
        reasons.append(f"the warped template brain mask is {float(template_mask_ml):.1f} mL, "
                       f"outside [{lo:g}, {hi:g}] mL")  # fmt: skip
    if found.get("translation_boundary"):
        reasons.append("the search ended on its translation boundary ("
                       + "; ".join(found["translation_boundary"]) + ")")  # fmt: skip
    if scales_within_range(scales, scale_range) is False:
        s_lo, s_hi = (float(v) for v in scale_range)
        which, factor = (("largest", max(scales)) if max(scales) > s_hi
                         else ("smallest", min(scales)))  # fmt: skip
        reasons.append(f"the quick registration's {which} scale factor is {float(factor):.3f}, "
                       f"outside the range [{s_lo:g}, {s_hi:g}]")  # fmt: skip
    if (head_brain_dice is not None and min_head_brain_dice is not None
            and float(head_brain_dice) < float(min_head_brain_dice)):  # fmt: skip
        reasons.append("the head and brain registrations disagree: the template brain masks "
                       f"they carry overlap with Dice {float(head_brain_dice):.3f}, below "
                       f"{float(min_head_brain_dice):g}")  # fmt: skip
    return reasons


def mask_dice(mask_a: str, mask_b: str) -> float | None:
    """Dice overlap of two mask files on the same grid (non-zero voxels); None when
    either is empty or the grids differ."""
    import nibabel as nib
    import numpy as np

    a = np.asanyarray(nib.load(mask_a).dataobj) > 0
    b = np.asanyarray(nib.load(mask_b).dataobj) > 0
    if a.shape != b.shape:
        return None
    na, nb = int(np.count_nonzero(a)), int(np.count_nonzero(b))
    if na == 0 or nb == 0:
        return None
    return float(2.0 * np.count_nonzero(a & b) / (na + nb))


def warp_head_mask(template_brain_mask: str, n4_t1w: str, head_affine: str,
                   workdir: str) -> str:
    """The template brain mask carried onto the N4 T1w through the unmasked head
    registration's affine (``head_reg``; template to T1w is its forward affine
    inverted, as ``warp_mask`` applies the quick registration's), ``GenericLabel``,
    single-threaded, into ``workdir/head_mask.nii.gz``; raises when ANTs fails."""
    import os

    from nipype.interfaces import ants

    from monkeybiz.workflows.pet.coreg import SINGLE_THREAD_ENV

    os.makedirs(workdir, exist_ok=True)
    return ants.ApplyTransforms(
        dimension=3, input_image=os.path.abspath(template_brain_mask),
        reference_image=os.path.abspath(n4_t1w), interpolation="GenericLabel",
        transforms=[os.path.abspath(head_affine)], invert_transform_flags=[True],
        output_image="head_mask.nii.gz", num_threads=1, environ=dict(SINGLE_THREAD_ENV),
    ).run(cwd=workdir).outputs.output_image  # fmt: skip


def orientation_check_ran(start: dict | None) -> bool:
    """Whether the T1w orientation check ran before the head-pose search, from the start
    record of :func:`pose_search_start` (kept by :func:`head_cap_start`): its pose was the
    start, or its decision was header (kept), ambiguous or failed, or the first start of
    the retry record (:func:`retry_quick_registration`) came from its pose (a kept
    head-registration or plain header start after a rotated header). False for
    ``--t1w-orientation header`` and for a record without the check."""
    start = start or {}
    first = ((start.get("retry") or {}).get("candidates") or [{}])[0] or {}
    return (start.get("start") == "orientation check pose"
            or start.get("reason") in ORIENTATION_CHECK_RAN_REASONS
            or first.get("start") == "orientation check pose")  # fmt: skip


def kept_plain_header_start(retry: dict | None) -> bool:
    """Whether the start kept by :func:`retry_quick_registration` (its ``retry`` record)
    is the plain header start: a retry won whose candidate started from the centre of
    mass while the first start came from the orientation check's pose."""
    retry = retry or {}
    candidates = retry.get("candidates") or []
    chosen = int(retry.get("chosen") or 0)
    if not retry.get("retry_won") or not 0 < chosen < len(candidates):
        return False
    return (candidates[chosen].get("start") == "centre of mass"
            and candidates[0].get("start") == "orientation check pose")  # fmt: skip


def pick_start(candidates: list[dict], volume_range_ml: list, *,
               template_mask_margin_frac: float) -> int:
    """The index of the candidate start to keep (module docstring, "Search QC").

    Among the candidates without an ``error``: the lowest ``masked_mi`` (the masked
    Mattes MI of the candidate's own affine inside the template brain mask dilated by
    ``fixed_mask_dilation_mm``,
    :func:`~monkeybiz.workflows.anat.posescore.masked_similarity`) among those whose
    ``scale_within_range`` is not False and whose ``template_mask_ml`` is not below the
    lower bound of ``volume_range_ml`` widened by ``template_mask_margin_frac`` (the
    range of :func:`retry_reasons`; :func:`retry_quick_registration` passes the species
    ``brain_volume_ml_range`` and the species margin). A candidate without either key, or
    with None, counts as qualifying. The margin is keyword-only and required, so that
    no caller can rank against the unwidened range by omitting it. When no candidate
    qualifies on both, the lowest among those not below the volume range, then among
    those inside the scale range, then of all scored candidates. A mask below the
    widened range is never a brain (a degenerate affine can keep its scale factors in
    range while carrying a mask of a few millilitres, and its masked MI is then
    meaningless). The upper bound is not applied:
    a mask above it can be the correct brain of an animal larger than the species range
    (consistent starts can carry masks just above the widened range while a runaway
    pose lies inside it), which the scale rule and the volume
    check still flag. The ``full_domain_mi`` (the full-domain similarity of the search
    pose, :func:`~monkeybiz.workflows.anat.posescore.full_domain_similarity`) breaks a tie
    on ``masked_mi`` and ranks instead when no candidate has a ``masked_mi``. Above the
    lower bound the warped mask volume does not rank (it is a poor pose signal: an
    oversized mask comes from the quick registration, and the only in-range retry can
    be a runaway pose). When no candidate has either
    score, the ``template_mask_ml`` nearest the middle of ``volume_range_ml`` (not
    widened). The earliest wins a tie; 0 (the first start) when no candidate qualifies.
    """
    usable = [(i, c) for i, c in enumerate(candidates) if not c.get("error")]
    v_lo = float(volume_range_ml[0]) * (1 - float(template_mask_margin_frac))

    def not_below(c: dict) -> bool:
        ml = c.get("template_mask_ml")
        return ml is None or float(ml) >= v_lo

    def in_scale(c: dict) -> bool:
        return c.get("scale_within_range") is not False

    def ranked(key: str, tiebreak: str | None) -> int | None:
        scored = [(float(c[key]), float(c.get(tiebreak) if c.get(tiebreak) is not None
                                        else float("inf")) if tiebreak else 0.0, i)
                  for i, c in usable if c.get(key) is not None]  # fmt: skip
        for keep in (lambda c: not_below(c) and in_scale(c), not_below, in_scale):
            pool = [t for t in scored if keep(candidates[t[2]])]
            if pool:
                return min(pool)[2]
        return min(scored)[2] if scored else None

    for key, tiebreak in (("masked_mi", "full_domain_mi"), ("full_domain_mi", None)):
        chosen = ranked(key, tiebreak)
        if chosen is not None:
            return chosen
    middle = sum(float(v) for v in volume_range_ml) / 2.0
    sized = [(abs(float(c["template_mask_ml"]) - middle), i) for i, c in usable
             if c.get("template_mask_ml") is not None]  # fmt: skip
    return min(sized)[1] if sized else 0


def _run_candidate(
    search_fixed: str,
    search_image: str,
    start_xfms: list,
    n4_t1w: str,
    template_brain_mask: str,
    ai_kwargs: dict,
    registration_kwargs: dict,
    workdir: str,
    posed_moving: str | None = None,
    fixed_masks: list | None = None,
    scale_range: list | None = None,
    initial_affine: str | None = None,
    masked_fixed_mask: str | None = None,
) -> dict:
    """One start of the quick registration (:func:`retry_quick_registration`): the
    ``antsAI`` search of ``search_image``, the quick registration of the N4 T1w started
    from it (after the pose, ``start_xfms``; with ``fixed_masks``, one per stage, as the
    first start's ``fixed_image_masks``) and the template brain mask carried onto the
    T1w (``GenericLabel``), each run in ``workdir``, the search pose's full-domain
    Mattes MI (:func:`~monkeybiz.workflows.anat.posescore.full_domain_similarity`) on
    ``posed_moving``, the uncropped image the crop was cut from (None without it), and
    the scale factors of the quick registration's affine
    (:func:`affine_scale_factors`) with whether they lie in ``scale_range``
    (:func:`scales_within_range`, None without it). With ``initial_affine`` (the head
    registration's affine) no search runs: the registration starts from that affine
    alone (``search_xfm`` and ``full_domain_mi`` None). With ``masked_fixed_mask`` the
    masked Mattes MI of the registration's own affine
    (:func:`~monkeybiz.workflows.anat.posescore.masked_similarity`, the N4 T1w on the
    template grid inside that mask) is ``masked_mi`` (None without it). Both scores use
    the bins of the search metric (``ai_kwargs["metric"][1]``).

    Returns:
        ``{"search_xfm", "forward_transforms", "reverse_transforms",
        "reverse_invert_flags", "template_mask", "full_domain_mi", "masked_mi",
        "scale_factors", "scale_within_range"}``.
    """
    import os

    from nipype.interfaces import ants

    from monkeybiz.workflows.anat import posescore
    from monkeybiz.workflows.anat.brainmask import affine_scale_factors, scales_within_range

    os.makedirs(workdir, exist_ok=True)
    if initial_affine:  # the head registration's affine: no search
        search_xfm = None
        initial = [initial_affine]
    else:
        ai = ants.AI(**ai_kwargs, fixed_image=search_fixed, moving_image=search_image).run(
            cwd=workdir
        )
        search_xfm = ai.outputs.output_transform
        initial = [*list(start_xfms or []), search_xfm]
    masks = {"fixed_image_masks": list(fixed_masks)} if fixed_masks else {}
    reg = ants.Registration(**registration_kwargs, **masks, moving_image=n4_t1w,
                            initial_moving_transform=initial).run(cwd=workdir)  # fmt: skip
    out = reg.outputs
    warp = ants.ApplyTransforms(
        dimension=3, input_image=template_brain_mask, reference_image=n4_t1w,
        interpolation="GenericLabel", transforms=list(out.reverse_transforms),
        invert_transform_flags=list(out.reverse_invert_flags),
        num_threads=int(registration_kwargs.get("num_threads", 1)),
    ).run(cwd=workdir)  # fmt: skip
    score = None
    if posed_moving and search_xfm:
        score = posescore.full_domain_similarity(
            search_fixed, posed_moving, [search_xfm], workdir, "full_domain_moving.nii.gz",
            mi_bins=int(ai_kwargs["metric"][1]))  # fmt: skip
    masked = None
    if masked_fixed_mask:
        masked = posescore.masked_similarity(
            registration_kwargs["fixed_image"], n4_t1w, list(out.forward_transforms)[0],
            masked_fixed_mask, workdir, mi_bins=int(ai_kwargs["metric"][1]))  # fmt: skip
    scales = affine_scale_factors(list(out.forward_transforms)[0])
    return {"search_xfm": search_xfm, "forward_transforms": list(out.forward_transforms),
            "reverse_transforms": list(out.reverse_transforms),
            "reverse_invert_flags": list(out.reverse_invert_flags),
            "template_mask": warp.outputs.output_image, "full_domain_mi": score,
            "masked_mi": masked, "scale_factors": scales,
            "scale_within_range": scales_within_range(scales, scale_range)}  # fmt: skip


def retry_quick_registration(
    template_mask: str,
    forward_transforms: list,
    reverse_transforms: list,
    reverse_invert_flags: list,
    search_xfm: str,
    search_image: str,
    search_start: dict,
    search_fixed: str,
    posed_moving: str,
    start_xfms: list,
    n4_t1w: str,
    template_brain_mask: str,
    volume_range_ml: list,
    search: dict,
    ai_kwargs: dict,
    registration_kwargs: dict,
    retry_offsets_mm: list,
    mode: str,
    head_cap_depth_mm: float,
    crop_radius_mm: float,
    code_hash: str | None = None,
    fixed_masks: list | None = None,
    scale_range: list | None = None,
    unposed_moving: str | None = None,
    template_mask_margin_frac: float = 0.0,
    head_affine: str | None = None,
    min_head_brain_dice: float | None = None,
    fixed_image: str | None = None,
) -> tuple:
    """The quick registration, retried from other starts when it is implausible
    (Function node ``quick_reg``; module docstring, "Search QC").

    The first start's outputs (the ``template_reg``, ``warp_mask``, ``init_search`` and
    ``head_cap_start`` nodes) are kept when :func:`retry_reasons` gives none, or when
    ``retry_offsets_mm`` is empty. With ``head_affine`` (the unmasked head registration's
    affine, ``head_reg``) the template brain mask it carries onto the T1w
    (:func:`warp_head_mask`, into ``first/head_mask.nii.gz``) is compared with the first
    start's (:func:`mask_dice`, ``head_brain_dice``), and a Dice below
    ``min_head_brain_dice`` is a retry reason; a failed warp or an empty head mask leaves
    no Dice. When the retry runs and there is a Dice, the first retry, into ``retry1/``,
    is the quick registration started from ``head_affine`` alone (no search, no pose; start
    ``"head registration"``, offset ``[0, 0, 0]``, the first start's search image and
    record). Then, when the first start came from the
    orientation check's pose (``start_xfms`` not empty) and ``unposed_moving`` is given,
    the plain header start runs, into the next ``retry<k>/``: the head-cap crop of
    ``unposed_moving`` (the low-resolution T1w before :func:`pose_search_start`) at
    offset ``[0, 0, 0]``, searched, registered and scored with no pose transform: the
    start without the pose, on the header the orientation check corrected
    (exactly header mode's first start). Then, for each
    offset ``k``, the search image is cut again around the crop centre moved by that
    offset (:func:`~monkeybiz.workflows.anat.headcap.head_cap_start` on ``posed_moving``, into
    ``retry<k>/``, after the plain header start when there is one) and the search, quick
    registration and mask warp run again (:func:`_run_candidate`; the registration with
    ``fixed_masks``, the ``template_reg`` node's ``fixed_image_masks``, so that a retry
    registers exactly like the first start); the start kept is :func:`pick_start`'s
    among the first and every retry. The quick registration collapses its initial
    transforms into its affine, so the kept start's ``forward_transforms`` carry its own
    pose (none for the plain header start). The
    scale factors of each start's affine (the first start's ``forward_transforms[0]``,
    :func:`affine_scale_factors`) are checked against ``scale_range`` (None: not
    checked). A retry whose ANTs call fails is recorded with its error and never kept.
    The first start's search pose is always scored
    (:func:`~monkeybiz.workflows.anat.posescore.full_domain_similarity`, in ``first/``),
    and so is the first start's own affine, by the masked Mattes MI
    (:func:`~monkeybiz.workflows.anat.posescore.masked_similarity`, ``masked_mi``: the N4
    T1w on the template grid, ``fixed_image``, inside ``fixed_masks[0]``, the template
    brain mask dilated by ``fixed_mask_dilation_mm``; in ``first/``; None without
    ``fixed_masks``), so that a subject with no retry has a kept score too. When the
    retry runs, every retry start's affine is scored the same way, and
    :func:`pick_start` ranks that score first. Both scores use the bins of the search
    metric (``ai_kwargs["metric"][1]``). ``head_brain_dice_kept`` is the Dice of the
    head mask with the kept start's template mask (the head registration is not rerun).
    ``code_hash`` is unused (it reruns the node when the helper modules change).

    Returns:
        ``(template_mask, forward_transforms, reverse_transforms, reverse_invert_flags,
        search_xfm, search_image, search_start)`` of the start kept, ``search_start``
        being its head-cap record with ``retry``: ``{"reasons", "candidates" (each
        ``{"start", "offset_mm", "template_mask_ml", "translation_boundary",
        "full_domain_mi", "masked_mi", "scale_factors", "scale_within_range", "error"}``,
        ``start`` ``"orientation check pose"``, ``"centre of mass"`` or ``"head
        registration"``, the first start at index 0, then the head-registration start,
        then the plain header start, each when there is one), "chosen", "retry_won",
        "full_domain_mi" (the first start's score), "masked_mi" (the first start's masked
        MI, also without a retry), "head_brain_dice" (the first
        start's), "head_brain_dice_kept", "min_head_brain_dice"}``. The
        head-registration start, when kept, gives ``search_xfm`` None.
    """
    import os

    import nibabel as nib
    import numpy as np

    from monkeybiz.workflows.anat import brainmask as bm
    from monkeybiz.workflows.anat import posescore
    from monkeybiz.workflows.anat.headcap import head_cap_start

    def volume_ml(path):
        img = nib.load(path)
        voxel_ml = abs(np.linalg.det(img.affine[:3, :3])) / 1000.0
        return float(np.count_nonzero(np.asanyarray(img.dataobj)) * voxel_ml)

    first = {"template_mask": template_mask, "forward_transforms": list(forward_transforms),
             "reverse_transforms": list(reverse_transforms),
             "reverse_invert_flags": list(reverse_invert_flags), "search_xfm": search_xfm,
             "search_image": search_image, "search_start": dict(search_start or {})}  # fmt: skip
    first_ml = volume_ml(template_mask)
    found = bm.search_qc(search_xfm, search_fixed, search_image, search)
    first_scales = bm.affine_scale_factors(list(forward_transforms)[0])
    first_dir = os.path.abspath("first")
    # the template brain mask carried by the head registration's affine, against the
    # first start's (module docstring, "Search QC"); a failed warp leaves no Dice
    head_mask = head_dice = None
    if head_affine:
        try:
            head_mask = bm.warp_head_mask(template_brain_mask, n4_t1w, head_affine, first_dir)
            head_dice = bm.mask_dice(head_mask, template_mask)
        except Exception:  # noqa: BLE001 - a failed head mask leaves the test out
            head_mask = head_dice = None
    reasons = bm.retry_reasons(first_ml, volume_range_ml, found, first_scales, scale_range,
                               template_mask_margin_frac, head_dice, min_head_brain_dice)
    first_mi = posescore.full_domain_similarity(
        search_fixed, posed_moving, [search_xfm], first_dir,
        "full_domain_moving.nii.gz", mi_bins=int(ai_kwargs["metric"][1]))  # fmt: skip
    masked_fixed = list(fixed_masks)[0] if fixed_masks else None
    # the first start's masked MI, always (module docstring, "Search QC"): the kept
    # start's score and the max_masked_mi advisory when no retry runs
    first_masked = None
    reference = fixed_image or (registration_kwargs or {}).get("fixed_image")
    if masked_fixed and reference:
        first_masked = posescore.masked_similarity(
            reference, n4_t1w, list(forward_transforms)[0], masked_fixed, first_dir,
            mi_bins=int(ai_kwargs["metric"][1]))  # fmt: skip
    starts = [first]
    candidates = []
    first_start = (search_start or {}).get("start", "centre of mass")
    if reasons and retry_offsets_mm:
        # (start, image the crop is cut from, pose transforms, start record, offset)
        retries = []
        if head_dice is not None:  # an empty head mask (Dice None): no head start
            # the head registration's affine as the start: no search (module docstring,
            # "Search QC")
            retries.append(("head registration", None, [],
                            {**dict(search_start or {}), "start": "head registration",
                             "offset_mm": [0.0, 0.0, 0.0]}, [0.0, 0.0, 0.0]))  # fmt: skip
        if start_xfms and unposed_moving:
            # the plain header start: the start without the pose, on the header the check
            # corrected (module docstring, "Search QC")
            retries.append(("centre of mass", unposed_moving, [],
                            {"start": "centre of mass", "rotation_deg": 0.0,
                             "reason": bm.PLAIN_HEADER_REASON}, [0.0, 0.0, 0.0]))  # fmt: skip
        retries += [(first_start, posed_moving, list(start_xfms or []), search_start,
                     [float(v) for v in offset]) for offset in retry_offsets_mm]  # fmt: skip
        candidates.append({"start": first_start, "offset_mm": [0.0, 0.0, 0.0],
                           "template_mask_ml": first_ml,
                           "translation_boundary": bool(found["translation_boundary"]),
                           "full_domain_mi": first_mi, "masked_mi": first_masked,
                           "scale_factors": first_scales,
                           "scale_within_range": bm.scales_within_range(first_scales,
                                                                        scale_range),
                           "error": None})  # fmt: skip
        for k, (start, moving, xfms, start_record, offset) in enumerate(retries, start=1):
            entry = {"start": start, "offset_mm": offset, "template_mask_ml": None,
                     "translation_boundary": False, "full_domain_mi": None,
                     "masked_mi": None, "scale_factors": None, "scale_within_range": None,
                     "error": None}  # fmt: skip
            workdir = os.path.abspath(f"retry{k}")
            os.makedirs(workdir, exist_ok=True)
            try:
                if start == "head registration":
                    image, record = search_image, start_record
                    out = bm._run_candidate(search_fixed, image, [], n4_t1w,
                                            template_brain_mask, ai_kwargs,
                                            registration_kwargs, workdir=workdir,
                                            posed_moving=None, fixed_masks=fixed_masks,
                                            scale_range=scale_range,
                                            initial_affine=head_affine,
                                            masked_fixed_mask=masked_fixed)  # fmt: skip
                else:
                    image, record = head_cap_start(
                        moving, xfms, start_record, mode, head_cap_depth_mm,
                        crop_radius_mm, entry["offset_mm"],
                        out_name=f"retry{k}/search.nii.gz",
                    )  # fmt: skip
                    out = bm._run_candidate(search_fixed, image, xfms, n4_t1w,
                                            template_brain_mask, ai_kwargs,
                                            registration_kwargs, workdir=workdir,
                                            posed_moving=moving, fixed_masks=fixed_masks,
                                            scale_range=scale_range,
                                            masked_fixed_mask=masked_fixed)  # fmt: skip
                entry["template_mask_ml"] = volume_ml(out["template_mask"])
                entry["full_domain_mi"] = out.get("full_domain_mi")
                entry["masked_mi"] = out.get("masked_mi")
                entry["scale_factors"] = out.get("scale_factors")
                entry["scale_within_range"] = out.get("scale_within_range")
                if out.get("search_xfm"):
                    entry["translation_boundary"] = bool(
                        bm.search_qc(out["search_xfm"], search_fixed, image, search)[
                            "translation_boundary"])  # fmt: skip
                starts.append({k: out[k] for k in ("template_mask", "forward_transforms",
                                                   "reverse_transforms",
                                                   "reverse_invert_flags", "search_xfm")}
                              | {"search_image": image, "search_start": record})  # fmt: skip
            except Exception as exc:  # noqa: BLE001 - a failed retry is recorded, not raised
                entry["error"] = f"{type(exc).__name__}: {exc}"
                starts.append(None)
            candidates.append(entry)
    chosen = (bm.pick_start(candidates, volume_range_ml,
                             template_mask_margin_frac=template_mask_margin_frac)
              if candidates else 0)  # fmt: skip
    kept = starts[chosen]
    kept_dice = head_dice
    if chosen != 0:
        kept_dice = bm.mask_dice(head_mask, kept["template_mask"]) if head_mask else None
    record = {**kept["search_start"],
              "retry": {"reasons": reasons, "candidates": candidates, "chosen": chosen,
                        "retry_won": chosen != 0, "full_domain_mi": first_mi,
                        "masked_mi": first_masked,
                        "head_brain_dice": head_dice, "head_brain_dice_kept": kept_dice,
                        "min_head_brain_dice": (None if min_head_brain_dice is None
                                                else float(min_head_brain_dice))}}  # fmt: skip
    return (kept["template_mask"], kept["forward_transforms"], kept["reverse_transforms"],
            kept["reverse_invert_flags"], kept["search_xfm"], kept["search_image"],
            record)  # fmt: skip


def init_orientation_node(cfg: MonkeybizConfig, omp_nthreads: int = 1) -> pe.Node:
    """The T1w orientation check (:mod:`monkeybiz.workflows.anat.orientation`) as a node.

    Input ``t1w``; outputs ``t1w_out`` (the T1w every later step reads: the raw file, or
    the working-directory copy with the corrected header), ``qc``, ``warnings_json`` and
    ``meta``. The 24 short registrations are single-threaded and run ``omp_nthreads`` at
    a time.
    """
    from monkeybiz.workflows.anat.orientation import check_t1w_orientation

    oc = cfg.species.orientation_check
    reg = cfg.species.normalisation.registration
    tpl = cfg.species.template
    node = pe.Node(
        niu.Function(
            function=check_t1w_orientation,
            input_names=["t1w", "template", "mode", "resolution_mm", "iterations",
                         "shrink_factors", "smoothing_sigmas_vox", "gradient_step", "mi_bins",
                         "convergence_threshold", "convergence_window", "min_margin",
                         "num_threads", "code_hash", "start", "head_cap_depth_mm",
                         "crop_radius_mm"],
            output_names=["t1w_out", "qc", "warnings_json", "meta"],
        ),
        name="t1w_orientation",
        n_procs=omp_nthreads,
    )  # fmt: skip
    node.inputs.template = str(template_path(cfg, tpl.t1w, tpl.registration_res_index))
    node.inputs.mode = str(cfg.settings.t1w_orientation)
    node.inputs.resolution_mm = float(oc.resolution_mm)
    node.inputs.iterations = [int(n) for n in oc.iterations]
    node.inputs.shrink_factors = [int(n) for n in oc.shrink_factors]
    node.inputs.smoothing_sigmas_vox = [float(v) for v in oc.smoothing_sigmas_vox]
    node.inputs.gradient_step = float(oc.gradient_step)
    node.inputs.mi_bins = int(reg.mi_bins)
    node.inputs.convergence_threshold = float(reg.convergence_threshold)
    node.inputs.convergence_window = int(reg.convergence_window)
    node.inputs.min_margin = float(oc.min_margin)
    node.inputs.num_threads = int(omp_nthreads)
    init = cfg.species.normalisation.brain_extraction.initialisation
    node.inputs.start = str(init.start)
    node.inputs.head_cap_depth_mm = float(init.head_cap_depth_mm)
    node.inputs.crop_radius_mm = float(init.crop_radius_mm)
    node.inputs.code_hash = helper_source_hash(
        "monkeybiz.workflows.anat.orientation",
        "monkeybiz.workflows.anat.headcap",
        "monkeybiz.workflows.anat.posescore",
        "monkeybiz.workflows.pet.coreg",
        "monkeybiz.transforms.convert",
    )
    return node


def _n4(cfg: MonkeybizConfig, omp_nthreads: int) -> ants.N4BiasFieldCorrection:
    n4 = cfg.species.normalisation.n4
    return ants.N4BiasFieldCorrection(
        dimension=3,
        shrink_factor=n4.shrink_factor,
        n_iterations=list(n4.iterations),
        convergence_threshold=n4.convergence_threshold,
        bspline_fitting_distance=n4.bspline_fitting_distance_mm,
        copy_header=True,
        num_threads=omp_nthreads,
    )


def init_brain_extraction_wf(
    cfg: MonkeybizConfig,
    *,
    omp_nthreads: int = 1,
    anat_ct=None,
    no_ct_reason: str = "no CT",
    name: str = "brain_extraction_wf",
) -> pe.Workflow:
    """Bias-correct and brain-extract the T1w with the template brain mask as prior.

    Inputs (``inputnode``):
        t1w: Raw T1w (native grid).

    Outputs (``outputnode``):
        t1w_preproc: N4-corrected whole-head T1w, native grid.
        brain_mask: Binary brain mask (the refined mask: module docstring, "Refinement").
        template_mask: The warped template brain mask, before the refinement.
        t1w_brain: ``t1w_preproc`` masked by ``brain_mask`` dilated by one voxel.
        init_xfm: The affine (ITK ``.mat``) of the quick registration, T1w to template.
        ct2t1w_xfm: With ``anat_ct``, ``Transform(CT -> T1W)`` of that CT
            (``from-ct_to-T1w_mode-image_xfm.txt``); undefined otherwise.
        qc_json: ``brain_volume_qc.json`` (see :func:`check_brain_volume`).
        mask_qc_json: ``brainmask_qc.json`` (see :func:`brain_mask_qc`).
        warnings_json: Warnings list (see :mod:`monkeybiz.workflows.anat.base`).
        mask_warnings_json: The refinement's warnings (stage :data:`REFINEMENT_STAGE`).
        mask_meta: Sidecar fields of ``desc-brain_mask`` (:func:`brain_mask_qc`).
        orientation_warnings_json: The T1w orientation check's warnings (stage
            :data:`~monkeybiz.workflows.anat.orientation.ORIENTATION_STAGE`).
        orientation_meta: ``T1wOrientation`` for every anatomical sidecar
            (:func:`~monkeybiz.workflows.anat.orientation.sidecar_meta`).

    Args:
        cfg: Loaded configuration.
        omp_nthreads: Threads for each ANTs call.
        anat_ct: The subject's CT for the skull clip
            (:class:`~monkeybiz.utils.bids.AnatCT`), or None (no clip).
        no_ct_reason: Without ``anat_ct``, why there is no clip (QC, sidecar, report).
        name: Workflow name.
    """
    from monkeybiz.workflows.pet.coreg import SINGLE_THREAD_ENV

    tpl = cfg.species.template
    bex = cfg.species.normalisation.brain_extraction
    res = tpl.registration_res_index
    fixed_image = template_path(cfg, tpl.t1w, res)  # fixed: template whole head
    template_mask = template_path(cfg, tpl.brain_mask, res)

    from monkeybiz.utils.boilerplate import (
        brain_extraction_desc,
        ct_clip_desc,
        ct_t1w_desc,
        refinement_desc,
    )

    wf = pe.Workflow(name=name)
    wf.__desc__ = " ".join([
        brain_extraction_desc(cfg), refinement_desc(cfg, anat_ct is not None),
        *([ct_t1w_desc(cfg, no_pet=anat_ct.pet is None), ct_clip_desc(cfg, True)]
          if anat_ct is not None else []),
    ])  # fmt: skip

    inputnode = pe.Node(niu.IdentityInterface(fields=["t1w"]), name="inputnode")
    outputnode = pe.Node(niu.IdentityInterface(fields=OUTPUT_FIELDS), name="outputnode")

    orient = init_orientation_node(cfg, omp_nthreads)
    n4_initial = pe.Node(_n4(cfg, omp_nthreads), name="n4_initial", n_procs=omp_nthreads)
    init = bex.initialisation
    lowres = float(init.resolution_mm)
    template_lowres = pe.Node(
        ants.ResampleImageBySpacing(
            dimension=3,
            input_image=str(fixed_image),
            out_spacing=(lowres, lowres, lowres),
            apply_smoothing=True,
        ),
        name="template_lowres",
    )
    t1w_lowres = pe.Node(
        ants.ResampleImageBySpacing(
            dimension=3, out_spacing=(lowres, lowres, lowres), apply_smoothing=True
        ),
        name="t1w_lowres",
    )
    init_search = init_search_node(cfg, init)
    # The search starts from the orientation check's best pose when the check confirmed
    # or corrected the header (module docstring, "Head-pose search start").
    pose_start = pe.Node(
        niu.Function(function=pose_search_start,
                     input_names=["moving_image", "orientation_qc"],
                     output_names=["moving_image", "start_xfms", "start"]),
        name="search_start",
    )  # fmt: skip
    # The search moves a copy cut around the head cap (module docstring, "Head-pose
    # search start"; monkeybiz.workflows.anat.headcap).
    head_cap = pe.Node(
        niu.Function(function=head_cap_start,
                     input_names=["moving_image", "start_xfms", "start_record", "mode",
                                  "head_cap_depth_mm", "crop_radius_mm", "offset_mm",
                                  "out_name", "code_hash"],
                     output_names=["search_image", "record"]),
        name="head_cap_start",
    )  # fmt: skip
    head_cap.inputs.mode = str(init.start)
    head_cap.inputs.head_cap_depth_mm = float(init.head_cap_depth_mm)
    head_cap.inputs.crop_radius_mm = float(init.crop_radius_mm)
    head_cap.inputs.code_hash = helper_source_hash(
        "monkeybiz.workflows.anat.headcap",
        "monkeybiz.workflows.pet.coreg",
        "monkeybiz.transforms.convert",
    )
    initial_xfms = pe.Node(
        niu.Function(function=search_initial_transforms, input_names=["start_xfms", "search_xfm"],
                     output_names=["out"]),
        name="initial_transforms",
    )  # fmt: skip
    # single-threaded whatever omp_nthreads (module docstring, "Determinism")
    params = registration_parameters(
        cfg,
        ["Rigid", "Affine", "SyN"],
        [bex.affine_iterations, bex.affine_iterations, bex.syn_iterations],
        QUICK_REG_NUM_THREADS,
    )
    params.pop("initial_moving_transform_com")  # started from the antsAI search instead
    params["environ"] = dict(SINGLE_THREAD_ENV)
    template_reg = pe.Node(
        ants.Registration(
            **params, fixed_image=str(fixed_image), output_transform_prefix="t1w2tpl_"
        ),
        name="template_reg",
        n_procs=QUICK_REG_NUM_THREADS,
    )
    # Every stage restricted to the template brain mask, dilated (module docstring,
    # "Fixed mask and head check").
    fixed_mask = pe.Node(
        niu.Function(function=fixed_brain_mask,
                     input_names=["template_mask", "dilation_mm", "code_hash"],
                     output_names=["out_file"]),
        name="fixed_mask",
    )  # fmt: skip
    fixed_mask.inputs.template_mask = str(template_mask)
    fixed_mask.inputs.dilation_mm = float(bex.fixed_mask_dilation_mm)
    fixed_mask.inputs.code_hash = helper_source_hash(
        "monkeybiz.workflows.anat.brainmask", "monkeybiz.workflows.pet.coreg"
    )
    fixed_masks = pe.Node(
        niu.Function(function=stage_masks, input_names=["mask", "n_stages"],
                     output_names=["out"]),
        name="fixed_masks",
    )  # fmt: skip
    fixed_masks.inputs.n_stages = len(params["transforms"])
    # The unmasked rigid plus affine registration of the head-versus-brain check, from
    # the same start.
    head_params = registration_parameters(
        cfg, ["Rigid", "Affine"], [bex.affine_iterations] * 2, QUICK_REG_NUM_THREADS
    )
    head_params.pop("initial_moving_transform_com")
    head_params["environ"] = dict(SINGLE_THREAD_ENV)
    head_reg = pe.Node(
        ants.Registration(
            **head_params, fixed_image=str(fixed_image), output_transform_prefix="head2tpl_"
        ),
        name="head_reg",
        n_procs=QUICK_REG_NUM_THREADS,
    )
    head_init_xfm = pe.Node(niu.Select(index=0), name="head_init_xfm")
    warp_mask = pe.Node(
        ants.ApplyTransforms(
            dimension=3,
            input_image=str(template_mask),
            interpolation="GenericLabel",
            num_threads=omp_nthreads,
        ),
        name="warp_mask",
        n_procs=omp_nthreads,
    )
    # Retried from other starts when implausible (module docstring, "Search QC");
    # every consumer of the quick registration reads this node. One process slot: every
    # ANTs call in it is single-threaded and the retries run one after another (module
    # docstring, "Determinism").
    quick_reg = pe.Node(
        niu.Function(function=retry_quick_registration,
                     input_names=["template_mask", "forward_transforms", "reverse_transforms",
                                  "reverse_invert_flags", "search_xfm", "search_image",
                                  "search_start", "search_fixed", "posed_moving", "start_xfms",
                                  "n4_t1w", "template_brain_mask", "volume_range_ml", "search",
                                  "ai_kwargs", "registration_kwargs", "retry_offsets_mm",
                                  "mode", "head_cap_depth_mm", "crop_radius_mm", "code_hash",
                                  "fixed_masks", "scale_range", "unposed_moving",
                                  "template_mask_margin_frac", "head_affine",
                                  "min_head_brain_dice", "fixed_image"],
                     output_names=["template_mask", "forward_transforms",
                                   "reverse_transforms", "reverse_invert_flags", "search_xfm",
                                   "search_image", "search_start"]),
        name="quick_reg",
        n_procs=QUICK_REG_NUM_THREADS,
    )  # fmt: skip
    quick_reg.inputs.template_brain_mask = str(template_mask)
    quick_reg.inputs.volume_range_ml = list(cfg.species.brain_volume_ml_range)
    quick_reg.inputs.scale_range = list(bex.scale_range)
    quick_reg.inputs.template_mask_margin_frac = float(bex.template_mask_margin_frac)
    quick_reg.inputs.min_head_brain_dice = float(bex.min_head_brain_dice)
    quick_reg.inputs.fixed_image = str(fixed_image)
    quick_reg.inputs.search = search_settings(init)
    quick_reg.inputs.ai_kwargs = search_interface_kwargs(cfg, init)
    quick_reg.inputs.registration_kwargs = {
        **params, "fixed_image": str(fixed_image), "output_transform_prefix": "t1w2tpl_"
    }
    quick_reg.inputs.retry_offsets_mm = [[float(v) for v in o] for o in init.retry_offsets_mm]
    quick_reg.inputs.mode = str(init.start)
    quick_reg.inputs.head_cap_depth_mm = float(init.head_cap_depth_mm)
    quick_reg.inputs.crop_radius_mm = float(init.crop_radius_mm)
    quick_reg.inputs.code_hash = helper_source_hash(
        "monkeybiz.workflows.anat.brainmask",
        "monkeybiz.workflows.anat.headcap",
        "monkeybiz.workflows.anat.posescore",
        "monkeybiz.workflows.pet.coreg",
        "monkeybiz.transforms.convert",
    )
    init_xfm = pe.Node(niu.Select(index=0), name="init_xfm")  # the collapsed affine
    dilate_template = pe.Node(
        ants.ImageMath(operation="MD", op2="1", copy_header=True), name="dilate_template"
    )
    dilate_mask = pe.Node(
        ants.ImageMath(operation="MD", op2="1", copy_header=True), name="dilate_mask"
    )
    n4_masked = pe.Node(_n4(cfg, omp_nthreads), name="n4_masked", n_procs=omp_nthreads)
    apply_mask = pe.Node(ants.ImageMath(operation="m", copy_header=True), name="apply_mask")
    check_volume = pe.Node(
        niu.Function(
            function=check_brain_volume,
            input_names=[
                "brain_mask",
                "volume_range_ml",
                "search_xfm",
                "search_fixed",
                "search_moving",
                "search",
                "affine_xfm",
                "scale_range",
                "code_hash",
                "search_start",
                "template_mask",
                "head_affine_xfm",
                "template_brain_mask",
                "max_head_brain_det_ratio",
                "fixed_mask_dilation_mm",
                "template_mask_margin_frac",
                "min_head_brain_dice",
                "max_masked_mi",
                "ct_qc",
            ],
            output_names=["qc_json", "warnings_json"],
        ),
        name="check_brain_volume",
    )
    check_volume.inputs.code_hash = helper_source_hash(
        "monkeybiz.workflows.anat.brainmask",
        "monkeybiz.workflows.pet.coreg",
        "monkeybiz.transforms.convert",
    )
    check_volume.inputs.volume_range_ml = list(cfg.species.brain_volume_ml_range)
    check_volume.inputs.search = search_settings(init)
    check_volume.inputs.scale_range = list(bex.scale_range)
    check_volume.inputs.template_brain_mask = str(template_mask)
    check_volume.inputs.max_head_brain_det_ratio = float(bex.max_head_brain_det_ratio)
    check_volume.inputs.fixed_mask_dilation_mm = float(bex.fixed_mask_dilation_mm)
    check_volume.inputs.template_mask_margin_frac = float(bex.template_mask_margin_frac)
    check_volume.inputs.min_head_brain_dice = float(bex.min_head_brain_dice)
    check_volume.inputs.max_masked_mi = float(bex.max_masked_mi)

    # fmt: off
    wf.connect([
        (inputnode, orient, [("t1w", "t1w")]),
        (orient, n4_initial, [("t1w_out", "input_image")]),
        (orient, outputnode, [("warnings_json", "orientation_warnings_json"),
                              ("meta", "orientation_meta")]),
        (n4_initial, t1w_lowres, [("output_image", "input_image")]),
        (template_lowres, init_search, [("output_image", "fixed_image")]),
        (t1w_lowres, pose_start, [("output_image", "moving_image")]),
        (orient, pose_start, [("qc", "orientation_qc")]),
        (pose_start, head_cap, [("moving_image", "moving_image"),
                                ("start_xfms", "start_xfms"),
                                ("start", "start_record")]),
        (head_cap, init_search, [("search_image", "moving_image")]),
        (pose_start, initial_xfms, [("start_xfms", "start_xfms")]),
        (init_search, initial_xfms, [("output_transform", "search_xfm")]),
        (initial_xfms, template_reg, [("out", "initial_moving_transform")]),
        (n4_initial, template_reg, [("output_image", "moving_image")]),
        (fixed_mask, fixed_masks, [("out_file", "mask")]),
        (fixed_masks, template_reg, [("out", "fixed_image_masks")]),
        (fixed_masks, quick_reg, [("out", "fixed_masks")]),
        (initial_xfms, head_reg, [("out", "initial_moving_transform")]),
        (n4_initial, head_reg, [("output_image", "moving_image")]),
        (head_reg, head_init_xfm, [("forward_transforms", "inlist")]),
        (head_init_xfm, check_volume, [("out", "head_affine_xfm")]),
        # the head/brain Dice and the head-registration start of a retry (module
        # docstring, "Search QC"): the retry waits for the head registration
        (head_init_xfm, quick_reg, [("out", "head_affine")]),
        (n4_initial, warp_mask, [("output_image", "reference_image")]),
        (template_reg, warp_mask, [("reverse_transforms", "transforms"),
                                   ("reverse_invert_flags", "invert_transform_flags")]),
        (warp_mask, quick_reg, [("output_image", "template_mask")]),
        (template_reg, quick_reg, [("forward_transforms", "forward_transforms"),
                                   ("reverse_transforms", "reverse_transforms"),
                                   ("reverse_invert_flags", "reverse_invert_flags")]),
        (init_search, quick_reg, [("output_transform", "search_xfm")]),
        (head_cap, quick_reg, [("search_image", "search_image"),
                               ("record", "search_start")]),
        (template_lowres, quick_reg, [("output_image", "search_fixed")]),
        (pose_start, quick_reg, [("moving_image", "posed_moving"),
                                 ("start_xfms", "start_xfms")]),
        (n4_initial, quick_reg, [("output_image", "n4_t1w")]),
        # the low-resolution T1w before the pose start: the plain header start of a retry
        (t1w_lowres, quick_reg, [("output_image", "unposed_moving")]),
        (quick_reg, init_xfm, [("forward_transforms", "inlist")]),
        (init_xfm, outputnode, [("out", "init_xfm")]),
        (quick_reg, dilate_template, [("template_mask", "op1")]),
        (orient, n4_masked, [("t1w_out", "input_image")]),
        (dilate_template, n4_masked, [("output_image", "mask_image")]),
        (n4_masked, apply_mask, [("output_image", "op1")]),
        (dilate_mask, apply_mask, [("output_image", "op2")]),
        (quick_reg, check_volume, [("search_xfm", "search_xfm"),
                                   ("search_image", "search_moving"),
                                   ("search_start", "search_start"),
                                   ("template_mask", "template_mask")]),
        (template_lowres, check_volume, [("output_image", "search_fixed")]),
        (init_xfm, check_volume, [("out", "affine_xfm")]),
        (n4_masked, outputnode, [("output_image", "t1w_preproc")]),
        (quick_reg, outputnode, [("template_mask", "template_mask")]),
        (apply_mask, outputnode, [("output_image", "t1w_brain")]),
        (check_volume, outputnode, [("qc_json", "qc_json"),
                                    ("warnings_json", "warnings_json")]),
    ])
    # fmt: on
    final = _add_refinement(wf, cfg, anat_ct, quick_reg, n4_initial, n4_masked, outputnode,
                            omp_nthreads, no_ct_reason)  # fmt: skip
    wf.connect(orient, "qc", wf.get_node("brainmask_qc"), "orientation_qc")
    # fmt: off
    wf.connect([
        (final[0], dilate_mask, [(final[1], "op1")]),
        (final[0], check_volume, [(final[1], "brain_mask")]),
        (final[0], outputnode, [(final[1], "brain_mask")]),
    ])
    # fmt: on
    if anat_ct is not None:  # the CT clip's QC: a rescued extraction (without a CT unset)
        wf.connect(final[0], "qc_json", check_volume, "ct_qc")
    return wf


def _add_refinement(
    wf: pe.Workflow,
    cfg: MonkeybizConfig,
    anat_ct,
    quick_reg: pe.Node,
    n4_initial: pe.Node,
    n4_masked: pe.Node,
    outputnode: pe.Node,
    omp_nthreads: int,
    no_ct_reason: str = "no CT",
) -> tuple[pe.Node, str]:
    """Add the tissue refinement and, with ``anat_ct``, the CT skull clip to ``wf``.

    ``quick_reg`` (:func:`retry_quick_registration`) gives the warped template mask and
    the quick registration's inverse of the start kept.

    Returns:
        ``(node, field)`` of the final brain mask.
    """
    from monkeybiz.workflows.anat.segmentation import (
        make_template_priors,
        priors_mem_gb,
        tissue_classes,
    )

    tpl = cfg.species.template
    norm = cfg.species.normalisation
    ref = cfg.species.brain_mask_refinement
    min_volume_ml = float(cfg.species.brain_volume_ml_range[0])
    class_names = [n for _, n in tissue_classes(cfg)]
    res = tpl.atlas_res_index

    template_priors = pe.Node(
        niu.Function(
            function=make_template_priors,
            input_names=["dseg", "brain_mask", "class_names", "class_values", "fwhm_mm"],
            output_names=["priors"],
        ),
        name="template_priors",
    )
    template_priors.inputs.dseg = str(template_path(cfg, tpl.tissue_priors.dseg, res))
    template_priors._mem_gb = priors_mem_gb(template_priors.inputs.dseg)
    template_priors.inputs.brain_mask = str(template_path(cfg, tpl.brain_mask, res))
    template_priors.inputs.class_names = class_names
    template_priors.inputs.class_values = [list(tpl.tissue_priors.classes[n]) for n in class_names]
    template_priors.inputs.fwhm_mm = tpl.tissue_priors.smoothing_mm
    # the quick registration's inverse, as the template brain mask (quick_reg)
    warp_priors = pe.MapNode(
        ants.ApplyTransforms(
            dimension=3, interpolation="Linear", float=True, num_threads=omp_nthreads
        ),
        iterfield=["input_image"],
        name="warp_priors",
        n_procs=omp_nthreads,
    )
    refine = pe.Node(
        niu.Function(
            function=refine_brain_mask,
            input_names=["t1w", "warped_mask", "priors", "dilation_mm", "min_brain_posterior",
                         "closing_mm", "max_change_frac", "min_volume_ml", "fwhm_mm",
                         "prior_weight", "iterations", "convergence_threshold",
                         "mrf_smoothing", "mrf_radius_vox", "num_threads"],
            output_names=["mask", "candidate", "qc_json"],
        ),
        name="refine_tissue",
        n_procs=omp_nthreads,
    )  # fmt: skip
    refine.inputs.dilation_mm = float(ref.dilation_mm)
    refine.inputs.min_brain_posterior = float(ref.min_brain_posterior)
    refine.inputs.closing_mm = float(ref.closing_mm)
    refine.inputs.max_change_frac = float(ref.max_change_frac)
    refine.inputs.min_volume_ml = min_volume_ml
    refine.inputs.fwhm_mm = float(tpl.tissue_priors.smoothing_mm)
    refine.inputs.prior_weight = float(norm.prior_weight)
    refine.inputs.iterations = int(norm.atropos.iterations)
    refine.inputs.convergence_threshold = float(norm.atropos.convergence_threshold)
    refine.inputs.mrf_smoothing = float(norm.atropos.mrf_smoothing)
    refine.inputs.mrf_radius_vox = int(norm.atropos.mrf_radius_vox)
    refine.inputs.num_threads = omp_nthreads
    qc = pe.Node(
        niu.Function(
            function=brain_mask_qc,
            input_names=["template_mask", "brain_mask", "tissue_qc", "ct_qc", "ct_record",
                         "advisory_removed_frac", "settings", "no_ct_reason",
                         "max_interior_ml", "refined_mask", "ct_skull_t1w", "min_ct_dice",
                         "ct_volume_ratio", "orientation_qc", "ct_start"],
            output_names=["qc_json", "warnings_json", "meta", "ct_xfm_meta"],
        ),
        name="brainmask_qc",
    )  # fmt: skip
    qc.inputs.advisory_removed_frac = float(
        cfg.settings.brain_mask_refinement.advisory_removed_frac
    )
    qc.inputs.settings = {k: float(v) for k, v in ref.to_dict().items()}
    qc.inputs.ct_qc = None
    qc.inputs.ct_record = anat_ct.to_qc() if anat_ct is not None else None
    qc.inputs.no_ct_reason = no_ct_reason
    qc.inputs.max_interior_ml = float(ref.max_interior_ratio) * float(
        cfg.species.brain_volume_ml_range[1]
    )
    for field in ("ct_skull_t1w", "min_ct_dice", "ct_volume_ratio", "ct_start"):
        setattr(qc.inputs, field, None)
    # fmt: off
    wf.connect([
        (template_priors, warp_priors, [("priors", "input_image")]),
        (n4_initial, warp_priors, [("output_image", "reference_image")]),
        (quick_reg, warp_priors, [("reverse_transforms", "transforms"),
                                  ("reverse_invert_flags", "invert_transform_flags")]),
        (n4_masked, refine, [("output_image", "t1w")]),
        (quick_reg, refine, [("template_mask", "warped_mask")]),
        (warp_priors, refine, [("output_image", "priors")]),
        (quick_reg, qc, [("template_mask", "template_mask")]),
        (refine, qc, [("qc_json", "tissue_qc"), ("mask", "refined_mask")]),
        (qc, outputnode, [("qc_json", "mask_qc_json"),
                          ("warnings_json", "mask_warnings_json"),
                          ("meta", "mask_meta"),
                          ("ct_xfm_meta", "ct_xfm_meta")]),
    ])
    # fmt: on
    final: tuple[pe.Node, str] = (refine, "mask")
    if anat_ct is not None:
        final = _add_ct_clip(wf, cfg, anat_ct, refine, n4_masked, qc, outputnode, min_volume_ml,
                             quick_reg)  # fmt: skip
    wf.connect(final[0], final[1], qc, "brain_mask")
    return final


def _add_ct_clip(
    wf: pe.Workflow,
    cfg: MonkeybizConfig,
    anat_ct,
    refine: pe.Node,
    n4_masked: pe.Node,
    qc: pe.Node,
    outputnode: pe.Node,
    min_volume_ml: float,
    quick_reg: pe.Node,
) -> tuple[pe.Node, str]:
    """Add the CT to T1w registration and the CT skull clip (module docstring) to ``wf``.

    ``quick_reg`` gives the warped template brain mask, whose volume tells the clip
    whether the extraction failed (the rescue, module docstring "Refinement").

    Returns:
        ``(node, field)`` of the clipped brain mask.
    """
    from monkeybiz.transforms.nipype import connect_chain
    from monkeybiz.transforms.registry import CT, T1W
    from monkeybiz.workflows.pet.coreg import pet_voxel_size_mm
    from monkeybiz.workflows.pet.ct import closed_skull_interior_mask, init_ct_t1w_wf

    ref = cfg.species.brain_mask_refinement
    # Without PET (an anatomy-only subject) a setting stands in for the PET voxel size.
    unit = (pet_voxel_size_mm(anat_ct.pet) if anat_ct.pet is not None
            else float(cfg.settings.ct.no_pet_voxel_mm))  # fmt: skip
    ct_wf = init_ct_t1w_wf(cfg, pet_voxel_mm=unit, ct_file=anat_ct.ct)
    wf.add_nodes([ct_wf])
    interior = pe.Node(
        niu.Function(
            function=closed_skull_interior_mask,
            input_names=["ct_file", "reference_file", "bone_threshold_hu", "closing_mm",
                         "code_hash"],
            output_names=["out"],
        ),
        name="ct_closed_interior",
        mem_gb=4,
    )
    interior.inputs.code_hash = helper_source_hash(
        "monkeybiz.workflows.pet.ct", "monkeybiz.workflows.pet.coreg"
    )
    interior.inputs.bone_threshold_hu = float(cfg.settings.ct.bone_threshold_hu)
    interior.inputs.closing_mm = float(ref.ct_closing_mm)
    # The interior onto the T1w grid through Transform(CT -> T1W) (the CT workflow's own
    # registry; linear, thresholded at INTERIOR_INSIDE by clip_brain_mask).
    interior_t1w = pe.Node(
        ants.ApplyTransforms(dimension=3, interpolation="Linear", float=True),
        name="ct_interior_t1w",
    )
    chain = ct_wf.registry.rebased(ct_wf.name).compose_for_labels([CT, T1W])
    connect_chain(wf, chain, interior_t1w)
    # The registration's own skull interior on the T1w grid, for its check (as the PET
    # coregistration QC carries it: nearest neighbour).
    skull_t1w = pe.Node(
        ants.ApplyTransforms(dimension=3, interpolation="NearestNeighbor",
                             output_image="ct_skull_interior_t1w.nii.gz"),
        name="ct_skull_t1w",
    )  # fmt: skip
    connect_chain(wf, chain, skull_t1w)
    morph = cfg.species.ct_morphology
    qc.inputs.min_ct_dice = float(morph.min_skull_brain_dice)
    qc.inputs.ct_volume_ratio = [float(v) for v in morph.skull_to_brain_volume_ratio]
    clip = pe.Node(
        niu.Function(
            function=clip_brain_mask,
            input_names=["brain_mask", "interior", "tolerance_mm", "max_change_frac",
                         "min_volume_ml", "opening_mm", "working_mm", "regrowth_mm",
                         "code_hash", "ct_skull_t1w", "min_ct_dice", "ct_volume_ratio",
                         "template_mask", "template_mask_ml_range", "brain_volume_ml_range"],
            output_names=["mask", "candidate", "qc_json"],
        ),
        name="ct_clip",
    )  # fmt: skip
    clip.inputs.tolerance_mm = float(ref.ct_tolerance_mm)
    clip.inputs.max_change_frac = float(ref.max_change_frac)
    clip.inputs.min_volume_ml = min_volume_ml
    clip.inputs.opening_mm = float(ref.cavity_opening_mm)
    clip.inputs.regrowth_mm = float(ref.cavity_regrowth_mm)
    # the registration check that refuses the clip (the limits the QC node receives)
    clip.inputs.min_ct_dice = qc.inputs.min_ct_dice
    clip.inputs.ct_volume_ratio = qc.inputs.ct_volume_ratio
    # the rescue of a failed extraction: the template mask range as check_brain_volume
    # declares the failure (widened by the margin), the species range for its acceptance
    lo, hi = (float(v) for v in cfg.species.brain_volume_ml_range)
    margin = float(cfg.species.normalisation.brain_extraction.template_mask_margin_frac)
    clip.inputs.template_mask_ml_range = [lo * (1 - margin), hi * (1 + margin)]
    clip.inputs.brain_volume_ml_range = [lo, hi]
    clip.inputs.code_hash = helper_source_hash(
        "monkeybiz.workflows.anat.brainmask",
        "monkeybiz.workflows.pet.ct",
        "monkeybiz.workflows.pet.coreg",
    )
    # the cavity's working grid: that of the closed interior (the downsampled CT)
    clip.inputs.working_mm = float(cfg.settings.ct.downsample_to_mm)
    # fmt: off
    wf.connect([
        (n4_masked, ct_wf, [("output_image", "inputnode.t1w_preproc")]),
        (refine, ct_wf, [("mask", "inputnode.t1w_brain_mask")]),
        (ct_wf, interior, [("outputnode.ct_3d", "ct_file"),
                           ("outputnode.ct_grid", "reference_file")]),
        (interior, interior_t1w, [("out", "input_image")]),
        (n4_masked, interior_t1w, [("output_image", "reference_image")]),
        (refine, clip, [("mask", "brain_mask")]),
        (quick_reg, clip, [("template_mask", "template_mask")]),
        (interior_t1w, clip, [("output_image", "interior")]),
        (clip, qc, [("qc_json", "ct_qc")]),
        (ct_wf, skull_t1w, [("outputnode.ct_skull_mask", "input_image")]),
        (n4_masked, skull_t1w, [("output_image", "reference_image")]),
        (skull_t1w, qc, [("output_image", "ct_skull_t1w")]),
        (skull_t1w, clip, [("output_image", "ct_skull_t1w")]),
        (ct_wf, qc, [("outputnode.ct2t1w_start", "ct_start")]),
        (ct_wf, outputnode, [("outputnode.ct2t1w_xfm", "ct2t1w_xfm")]),
    ])
    # fmt: on
    return clip, "mask"


def check_brain_volume(
    brain_mask: str,
    volume_range_ml: list[float],
    search_xfm: str | None = None,
    search_fixed: str | None = None,
    search_moving: str | None = None,
    search: dict | None = None,
    affine_xfm: str | None = None,
    scale_range: list | None = None,
    code_hash: str | None = None,
    search_start: dict | None = None,
    template_mask: str | None = None,
    head_affine_xfm: str | None = None,
    template_brain_mask: str | None = None,
    max_head_brain_det_ratio: float | None = None,
    fixed_mask_dilation_mm: float | None = None,
    template_mask_margin_frac: float = 0.0,
    min_head_brain_dice: float | None = None,
    max_masked_mi: float | None = None,
    ct_qc: str | None = None,
) -> tuple[str, str]:
    """Check the brain-mask volume against the species range and record the pose search.

    Never fails. Writes ``brain_volume_qc.json`` (``brain_volume_ml``,
    ``brain_volume_ml_range``, ``within_range``; with ``template_mask``, the warped
    template brain mask of the start kept, ``template_mask_ml``,
    ``template_mask_within_range``, ``template_mask_ml_range`` (the species range widened
    by ``template_mask_margin_frac`` of each bound, 0 for none; the brain-mask volume
    keeps the unwidened range) and ``brain_extraction_failed``; with the search inputs
    also ``initialisation_search``, the :func:`search_qc` of the ``antsAI`` search (its
    angles and offsets relative to the search's start) with ``start``, where the search
    started (``search_start``, the record of
    :func:`~monkeybiz.workflows.anat.headcap.head_cap_start` with the ``retry`` of
    :func:`retry_quick_registration`), and with ``affine_xfm``
    ``quick_registration_rotation_deg``, the rotation angle of the quick registration's
    affine, T1w to template: the head pose, and ``quick_registration_scale_factors``, the
    singular values of its linear part, with ``quick_registration_scale_range`` and
    ``quick_registration_scale_within_range`` when ``scale_range`` is given, and
    ``quick_registration_affine``, its :func:`affine_scales_shears` with
    ``scale_factors``; with ``template_brain_mask`` ``brain_affine_mask_ml``, the template
    brain mask volume times its determinant; with ``head_affine_xfm``, the affine of the
    unmasked head registration, ``head_registration_affine``, ``head_affine_mask_ml`` and
    ``head_brain_det_ratio``, head determinant over brain determinant, with
    ``max_head_brain_det_ratio``, or, when a retry start won (the head registration ran
    from the first start), ``head_brain_check`` saying it was skipped (or, for a brain
    affine with a determinant <= 0, why the ratio was not computed);
    ``fixed_mask_dilation_mm`` as given; module docstring, "Fixed mask and head check")
    and ``brain_volume_warnings.json`` (a warnings list, stage ``brain_extraction``: the
    volume outside its range; the warped template mask outside that range,
    :data:`BRAIN_EXTRACTION_FAILED`; the search beyond its translation grid,
    :data:`SEARCH_TRANSLATION_WARNING`; the search beyond its rotation grid, the advisory
    :data:`SEARCH_ROTATION_ADVISORY`; a scale factor outside ``scale_range``; the
    determinant ratio above ``max_head_brain_det_ratio``, the advisory
    :data:`HEAD_BRAIN_DISAGREEMENT`, also logged). From the ``retry`` record of
    ``search_start`` (:func:`retry_quick_registration`) the QC also records
    ``head_brain_dice`` (the first start's), ``head_brain_dice_kept`` and
    ``kept_masked_mi`` (the kept start's ``masked_mi``), each when measured, with
    ``min_head_brain_dice`` and ``max_masked_mi`` as given; a kept Dice below
    ``min_head_brain_dice`` is the counted warning :data:`HEAD_BRAIN_DICE_WARNING`
    (both mask volumes and the Dice), a ``kept_masked_mi`` above ``max_masked_mi`` the
    advisory :data:`NO_START_FITS_ADVISORY` (both logged). Without a search transform
    (the head-registration start kept, which ran no search) ``initialisation_search``
    holds only ``start`` and ``full_domain_mi``.
    With ``ct_qc`` (the QC JSON of :func:`clip_brain_mask`) the QC records ``ct_rescue``
    (its ``rescue``); a rescue attempted and accepted clears ``brain_extraction_failed``
    and replaces the :data:`BRAIN_EXTRACTION_FAILED` warning by the counted
    :data:`CT_RESCUE_WARNING` (the clipped volume and the fraction removed).
    ``code_hash`` is unused (it reruns the node when the helper modules change:
    :func:`monkeybiz.utils.provenance.helper_source_hash`).

    Returns:
        Absolute paths of the QC JSON and the warnings JSON.
    """
    import json
    import logging
    import os

    import numpy as np

    from monkeybiz.transforms.convert import itk_affine_to_matrix, lps_to_ras
    from monkeybiz.workflows.anat.brainmask import (
        BRAIN_EXTRACTION_FAILED,
        CT_RESCUE_WARNING,
        HEAD_BRAIN_DICE_WARNING,
        HEAD_BRAIN_DISAGREEMENT,
        HEADER_FAILED_HINT,
        NO_START_FITS_ADVISORY,
        ORIENTATION_FAILED_HINT,
        SCALE_RANGE_WARNING,
        SEARCH_ROTATION_ADVISORY,
        SEARCH_TRANSLATION_WARNING,
        affine_scales_shears,
        image_volume_ml,
        kept_plain_header_start,
        orientation_check_ran,
        search_qc,
    )
    from monkeybiz.workflows.pet.coreg import scale_factors

    volume_ml = image_volume_ml  # the formula clip_brain_mask declares the failure with

    volume = volume_ml(brain_mask)
    lo, hi = (float(v) for v in volume_range_ml)
    within = lo <= volume <= hi
    warnings = []
    if not within:
        warnings.append(
            {
                "stage": "brain_extraction",
                "message": f"Brain mask volume {volume:.1f} mL is outside the plausible "
                f"species range [{lo:g}, {hi:g}] mL; check the brain mask.",
            }
        )
    qc = {"brain_volume_ml": volume, "brain_volume_ml_range": [lo, hi], "within_range": within}
    start = search_start or {}
    retry = start.get("retry") or {}
    if start.get("mode") is None:  # a record without the head-cap start
        start_text = f"the {start.get('start', 'centre of mass')} start"
    elif start.get("start") == "head registration":
        start_text = "the head registration's affine (a retry without a search)"
    else:
        start_text = (f"the {str(start['mode']).replace('_', '-')} start"
                      + (" after the orientation check pose"
                         if start.get("start") == "orientation check pose" else ""))
        if kept_plain_header_start(retry):
            start_text += " (the plain header start, a retry without the orientation check pose)"
        elif retry.get("retry_won"):
            offset = ", ".join(f"{float(v):g}" for v in start.get("offset_mm") or [])
            start_text += f" moved by [{offset}] mm (a retry)"
    clip = None
    if ct_qc:
        with open(ct_qc) as f:
            clip = json.load(f)
        qc["ct_rescue"] = clip.get("rescue")
    rescue = (clip or {}).get("rescue") or {}
    rescued = bool(rescue.get("attempted") and clip.get("accepted"))
    if template_mask:
        template_ml = volume_ml(template_mask)
        margin = float(template_mask_margin_frac)
        t_lo, t_hi = lo * (1 - margin), hi * (1 + margin)
        template_ok = t_lo <= template_ml <= t_hi
        rescued = rescued and template_ml > t_hi  # only an oversized mask is clipped back
        qc.update(template_mask_ml=template_ml, template_mask_within_range=template_ok,
                  template_mask_ml_range=[t_lo, t_hi],
                  brain_extraction_failed=not (template_ok or rescued))  # fmt: skip
        if not template_ok and rescued:
            message = (
                f"{CT_RESCUE_WARNING}: the warped template brain mask is "
                f"{template_ml:.1f} mL, outside [{t_lo:g}, {t_hi:g}] mL (the brain "
                "extraction failed), and the CT skull clip, run without its change cap, "
                f"cut it to {float(rescue['clipped_ml']):.1f} mL "
                f"({100 * float(rescue['removed_frac']):.0f} % removed), within the "
                f"species range [{lo:g}, {hi:g}] mL; check the brain mask panel."
            )
            warnings.append({"stage": "brain_extraction", "message": message})
            logging.getLogger("monkeybiz.workflow").warning(message)
        elif not template_ok:
            n = max(len(retry.get("candidates") or []), 1)
            warnings.append({
                "stage": "brain_extraction",
                "message": f"{BRAIN_EXTRACTION_FAILED}: the warped template brain mask is "
                f"{template_ml:.1f} mL, outside the plausible species range "
                f"[{t_lo:g}, {t_hi:g}] mL, after {n} start{'s' if n > 1 else ''} of the "
                f"head-pose search (the one kept: {start_text}). The brain mask, "
                "segmentation and normalisation of this T1w are not usable, and the "
                "anatomy will not be offered for --anat-derivatives reuse. "
                + (ORIENTATION_FAILED_HINT if orientation_check_ran(start)
                   else HEADER_FAILED_HINT),
            })  # fmt: skip
    kept = (retry.get("candidates") or [])[int(retry.get("chosen") or 0):][:1]
    if not search_xfm and search_start and search_fixed and search_moving and search:
        # the head-registration start kept: no search ran, the start record stays
        qc["initialisation_search"] = {"full_domain_mi": None, "start": search_start}
    if search_xfm and search_fixed and search_moving and search:
        found = search_qc(search_xfm, search_fixed, search_moving, search)
        # the score of the pose found describes: the start kept (the first start's is
        # retry.full_domain_mi)
        found["full_domain_mi"] = (kept[0].get("full_domain_mi") if kept
                                   else retry.get("full_domain_mi"))  # fmt: skip
        found["start"] = search_start
        qc["initialisation_search"] = found
        if found["translation_boundary"]:
            warnings.append({
                "stage": "brain_extraction",
                "message": f"{SEARCH_TRANSLATION_WARNING} "
                f"({'; '.join(found['translation_boundary'])}, from {start_text}): the "
                "head may lie outside the searched range "
                "(species.normalisation.brain_extraction.initialisation); check the "
                "brain mask and the template-mask Dice.",
            })  # fmt: skip
        if found["rotation_boundary"]:
            warnings.append({
                "stage": "brain_extraction",
                "message": f"{SEARCH_ROTATION_ADVISORY} "
                f"({'; '.join(found['rotation_boundary'])}, from {start_text}): the local "
                "optimisation reached a head pose turned further than the search grid; "
                "the result stands when the brain mask and the template-mask Dice pass.",
            })  # fmt: skip
    if affine_xfm:
        M = itk_affine_to_matrix(affine_xfm)
        u, _, vt = np.linalg.svd(M[:3, :3])  # rotation part of the affine (polar)
        cos = (np.trace(u @ vt) - 1.0) / 2.0
        qc["quick_registration_rotation_deg"] = float(np.degrees(np.arccos(np.clip(cos, -1, 1))))
        factors = scale_factors(M)
        qc["quick_registration_scale_factors"] = factors
        if scale_range is not None:
            s_lo, s_hi = (float(v) for v in scale_range)
            s_ok = all(s_lo <= f <= s_hi for f in factors)
            qc["quick_registration_scale_range"] = [s_lo, s_hi]
            qc["quick_registration_scale_within_range"] = s_ok
            if not s_ok:
                warnings.append(
                    {
                        "stage": "brain_extraction",
                        "message": f"{SCALE_RANGE_WARNING} "
                        f"{', '.join(f'{f:.3f}' for f in factors)} "
                        f"(singular values), outside [{s_lo:g}, {s_hi:g}] "
                        "(species.normalisation.brain_extraction.scale_range): the brain "
                        "mask was carried onto the T1w at the wrong size; check the brain "
                        "mask and the brain volume.",
                    }
                )
        qc["quick_registration_affine"] = {**affine_scales_shears(lps_to_ras(M)),
                                           "scale_factors": factors}  # fmt: skip
        if fixed_mask_dilation_mm is not None:
            qc["fixed_mask_dilation_mm"] = float(fixed_mask_dilation_mm)
        template_ml = volume_ml(template_brain_mask) if template_brain_mask else None
        brain_det = qc["quick_registration_affine"]["det"]
        if template_ml is not None:
            qc["brain_affine_mask_ml"] = template_ml * brain_det
        if head_affine_xfm and retry.get("retry_won"):
            qc["head_brain_check"] = "skipped: a retry start won"
        elif head_affine_xfm:
            H = itk_affine_to_matrix(head_affine_xfm)
            head = {**affine_scales_shears(lps_to_ras(H)), "scale_factors": scale_factors(H)}
            qc["head_registration_affine"] = head
            if template_ml is not None:
                qc["head_affine_mask_ml"] = template_ml * head["det"]
            ratio = head["det"] / brain_det if brain_det > 0 else None
            qc["head_brain_det_ratio"] = ratio
            if ratio is None:  # a reflection, which the scale factors cannot show
                qc["head_brain_check"] = (
                    "not computed: the quick registration's affine has determinant "
                    f"{brain_det:.3f} <= 0 (a reflection)"
                )
            if max_head_brain_det_ratio is not None:
                limit = float(max_head_brain_det_ratio)
                qc["max_head_brain_det_ratio"] = limit
                if ratio is not None and ratio > limit:
                    ml = ((f" (template brain mask {qc['head_affine_mask_ml']:.1f} mL on the "
                           "T1w)", f" ({qc['brain_affine_mask_ml']:.1f} mL)")
                          if template_ml is not None else ("", ""))  # fmt: skip
                    message = (
                        f"{HEAD_BRAIN_DISAGREEMENT}: the unmasked head registration (rigid "
                        f"and affine) scales the template by a determinant of "
                        f"{head['det']:.3f}{ml[0]}, the brain registration restricted to "
                        f"the template brain mask by {brain_det:.3f}{ml[1]}, a ratio of "
                        f"{ratio:.2f}, above {limit:g} "
                        "(species.normalisation.brain_extraction.max_head_brain_det_ratio). "
                        "The brain mask follows the brain registration; a thick scalp or "
                        "temporal muscle over the vertex makes the whole-head fit larger. "
                        "Check the report's top-of-the-brain (vertex) panel for scalp or "
                        "muscle inside the brain mask."
                    )
                    warnings.append({"stage": "brain_extraction", "message": message})
                    logging.getLogger("monkeybiz.workflow").warning(message)
    # the head/brain Dice and the masked MI of the kept start (module docstring, "Search
    # QC"); recorded when measured
    for key in ("head_brain_dice", "head_brain_dice_kept"):
        if retry.get(key) is not None:
            qc[key] = float(retry[key])
    if min_head_brain_dice is not None:
        qc["min_head_brain_dice"] = float(min_head_brain_dice)
    # the kept candidate's, else (no retry ran) the first start's
    kept_mi = kept[0].get("masked_mi") if kept else retry.get("masked_mi")
    if kept_mi is not None:
        qc["kept_masked_mi"] = float(kept_mi)
    if max_masked_mi is not None:
        qc["max_masked_mi"] = float(max_masked_mi)
    dice_kept = qc.get("head_brain_dice_kept")
    if (dice_kept is not None and min_head_brain_dice is not None
            and dice_kept < float(min_head_brain_dice)):  # fmt: skip
        volumes = ""
        if head_affine_xfm and template_brain_mask and template_mask:
            head_ml = volume_ml(template_brain_mask) * float(
                np.linalg.det(lps_to_ras(itk_affine_to_matrix(head_affine_xfm))[:3, :3]))
            volumes = (f" (the head registration's {head_ml:.1f} mL, the kept start's "
                       f"{volume_ml(template_mask):.1f} mL)")  # fmt: skip
        message = (
            f"{HEAD_BRAIN_DICE_WARNING}: the template brain masks carried onto the T1w by "
            "the unmasked head registration's affine and by the kept start of the masked "
            f"quick registration{volumes} overlap with Dice {dice_kept:.3f}, below "
            f"{float(min_head_brain_dice):g} "
            "(species.normalisation.brain_extraction.min_head_brain_dice), after "
            f"{max(len(retry.get('candidates') or []), 1)} start(s) (the one kept: "
            f"{start_text}). One of the two registrations is wrong; check the brain mask "
            "and search-start figures. The anatomy will not be offered for "
            "--anat-derivatives reuse."
        )
        warnings.append({"stage": "brain_extraction", "message": message})
        logging.getLogger("monkeybiz.workflow").warning(message)
    if (kept_mi is not None and max_masked_mi is not None
            and float(kept_mi) > float(max_masked_mi)):  # fmt: skip
        message = (
            f"{NO_START_FITS_ADVISORY}: the kept start's quick-registration affine scores "
            f"a masked Mattes MI of {float(kept_mi):.3f} inside the dilated template "
            "brain mask, "
            f"above {float(max_masked_mi):g} "
            "(species.normalisation.brain_extraction.max_masked_mi): the brain mask is "
            "probably wrong; check the brain mask and search-start figures."
        )
        warnings.append({"stage": "brain_extraction", "message": message})
        logging.getLogger("monkeybiz.workflow").warning(message)
    qc_json = os.path.abspath("brain_volume_qc.json")
    with open(qc_json, "w") as f:
        json.dump(qc, f, indent=2)
    warnings_json = os.path.abspath("brain_volume_warnings.json")
    with open(warnings_json, "w") as f:
        json.dump(warnings, f, indent=2)
    return qc_json, warnings_json


# ---------------------------------------------------------------------------------------
# Brain-mask refinement (module docstring, "Refinement")
# ---------------------------------------------------------------------------------------

#: Stage of the refinement's warnings and advisories in ``warnings.json``.
REFINEMENT_STAGE = "brainmask"
#: Start of the advisory written when the CT clip removes much of the mask
#: (:data:`monkeybiz.reports.core.ADVISORY_MESSAGES`).
CT_CLIP_ADVISORY = "The CT skull clip removed"
#: A T1w voxel is inside the CT skull interior when the linearly interpolated binary
#: interior is at least this value (half the voxel: the partial-volume midpoint; a
#: definition, not a tuned threshold).
INTERIOR_INSIDE = 0.5


def mask_volume_ml(mask: np.ndarray, zooms) -> float:
    """Volume in mL of the non-zero voxels of ``mask`` (``zooms`` in mm)."""
    return float(np.count_nonzero(mask) * np.prod([float(z) for z in zooms[:3]]) / 1000.0)


def image_volume_ml(path: str) -> float:
    """Volume in mL of the non-zero voxels of the image at ``path`` (voxel volume from
    the affine). The one formula that declares a failed extraction, in
    :func:`check_brain_volume` and :func:`clip_brain_mask`."""
    import nibabel as nib

    img = nib.load(path)
    voxel_ml = abs(float(np.linalg.det(img.affine[:3, :3]))) / 1000.0  # mm3 per mL
    return float(np.count_nonzero(np.asanyarray(img.dataobj)) * voxel_ml)


def largest_component(mask: np.ndarray) -> np.ndarray:
    """The largest connected component (face connectivity) of a boolean mask."""
    from scipy import ndimage

    labels, n = ndimage.label(np.asarray(mask, dtype=bool))
    if n <= 1:
        return labels > 0
    return labels == np.argmax(np.bincount(labels.ravel())[1:]) + 1


def dilate_mm(mask: np.ndarray, radius_mm: float, zooms) -> np.ndarray:
    """``mask`` dilated by ``radius_mm`` (Euclidean distance in mm)."""
    from scipy import ndimage

    mask = np.asarray(mask, dtype=bool)
    if radius_mm <= 0 or not mask.any():
        return mask
    return ndimage.distance_transform_edt(~mask, sampling=[float(z) for z in zooms[:3]]) <= (
        radius_mm
    )


def refinement_priors(
    tissue_priors: np.ndarray,
    warped_mask: np.ndarray,
    band: np.ndarray,
    fwhm_mm: float,
    zooms,
) -> np.ndarray:
    """The four priors of the refinement Atropos: the tissue classes and "other".

    ``tissue_priors`` (``(X, Y, Z, K)``, the template tissue priors carried onto the T1w,
    zero outside the template brain) are kept; the "other" prior is the shell of ``band``
    outside ``warped_mask``, Gaussian-smoothed with ``fwhm_mm`` (FWHM, mm). All ``K + 1``
    are clipped at zero, renormalised to sum to one inside ``band`` and zero outside it;
    a ``band`` voxel no prior reaches gets equal probabilities.

    Returns:
        Float32 array ``(X, Y, Z, K + 1)``, "other" last.
    """
    from scipy import ndimage

    band = np.asarray(band, dtype=bool)
    shell = (band & ~np.asarray(warped_mask, dtype=bool)).astype(np.float32)
    if fwhm_mm > 0:
        sigma = [fwhm_mm / np.sqrt(8.0 * np.log(2.0)) / float(z) for z in zooms[:3]]
        shell = ndimage.gaussian_filter(shell, sigma)
    stack = np.concatenate(
        [np.clip(np.asarray(tissue_priors, dtype=np.float32), 0.0, None), shell[..., None]],
        axis=-1,
    )
    stack[~band] = 0.0
    total = stack.sum(axis=-1)
    reached = band & (total > 0)
    stack[reached] /= total[reached][:, None]
    stack[band & ~reached] = 1.0 / stack.shape[-1]
    return stack


def mask_from_posterior(
    brain_posterior: np.ndarray, threshold: float, closing_mm: float, zooms
) -> np.ndarray:
    """The refined mask: ``brain_posterior > threshold``, holes filled, the largest
    connected component, closed by ``closing_mm`` (0: no closing) and holes filled."""
    from scipy import ndimage

    from monkeybiz.workflows.pet.ct import _ellipsoid

    mask = ndimage.binary_fill_holes(np.asarray(brain_posterior) > threshold)
    mask = largest_component(mask)
    if closing_mm > 0 and mask.any():
        se = _ellipsoid(closing_mm, tuple(float(z) for z in zooms[:3]))
        pad = max(se.shape) // 2 + 1
        mask = ndimage.binary_closing(np.pad(mask, pad), se)[pad:-pad, pad:-pad, pad:-pad] | mask
    return ndimage.binary_fill_holes(mask)


def guard_change(
    before: np.ndarray,
    after: np.ndarray,
    max_change_frac: float,
    min_volume_ml: float,
    zooms,
    allow_growth: bool = True,
) -> dict:
    """Whether a refinement step may replace ``before`` by ``after`` (module docstring).

    The step is refused when it removes more than ``max_change_frac`` of ``before``'s
    voxels, adds more than that fraction (when ``allow_growth``; a clip cannot add), or
    takes the volume below ``min_volume_ml`` from at or above it (a mask already below
    the minimum is not judged by it).

    Returns:
        ``{"before_ml", "after_ml", "removed_frac", "added_frac", "accepted", "reason"}``
        (``reason`` None when accepted).
    """

    before = np.asarray(before, dtype=bool)
    after = np.asarray(after, dtype=bool)
    n = max(int(before.sum()), 1)
    removed = float(np.count_nonzero(before & ~after) / n)
    added = float(np.count_nonzero(after & ~before) / n)
    before_ml, after_ml = mask_volume_ml(before, zooms), mask_volume_ml(after, zooms)
    reason = None
    if not after.any():
        reason = "the result is empty"
    elif removed > max_change_frac:
        reason = (f"it removes {removed:.3f} of the mask, more than "
                  f"max_change_frac {max_change_frac:g}")  # fmt: skip
    elif allow_growth and added > max_change_frac:
        reason = (f"it adds {added:.3f} of the mask, more than "
                  f"max_change_frac {max_change_frac:g}")  # fmt: skip
    elif after_ml < min_volume_ml <= before_ml:
        reason = (f"it takes the mask from {before_ml:.1f} to {after_ml:.1f} mL, below the "
                  f"species minimum {min_volume_ml:g} mL")  # fmt: skip
    return {"before_ml": before_ml, "after_ml": after_ml, "removed_frac": removed,
            "added_frac": added, "accepted": reason is None, "reason": reason}  # fmt: skip


def refine_brain_mask(
    t1w: str,
    warped_mask: str,
    priors: list,
    dilation_mm: float,
    min_brain_posterior: float,
    closing_mm: float,
    max_change_frac: float,
    min_volume_ml: float,
    fwhm_mm: float,
    prior_weight: float,
    iterations: int,
    convergence_threshold: float,
    mrf_smoothing: float,
    mrf_radius_vox: int,
    num_threads: int = 1,
) -> tuple:
    """Tissue refinement of the warped template brain mask (Function node).

    Atropos (:func:`~monkeybiz.workflows.anat.segmentation.run_atropos`) on ``t1w`` inside
    ``warped_mask`` dilated by ``dilation_mm``, with the tissue ``priors`` (on the T1w
    grid) and an "other" class (:func:`refinement_priors`); the refined mask is
    :func:`mask_from_posterior` of the summed tissue posteriors. :func:`guard_change`
    decides whether it replaces the warped mask; an Atropos failure keeps the warped mask.

    Returns:
        ``(mask, candidate, qc_json)``: the mask to use (``brainmask_tissue.nii.gz``, the
        refined mask or a copy of the warped one), the refined mask as computed
        (``brainmask_tissue_candidate.nii.gz``; the warped mask when Atropos failed) and
        ``brainmask_tissue_qc.json`` (:func:`guard_change` keys, ``atropos_error``).
    """
    import json
    import os

    import nibabel as nib
    import numpy as np

    from monkeybiz.workflows.anat.brainmask import (
        dilate_mm,
        guard_change,
        mask_from_posterior,
        refinement_priors,
    )
    from monkeybiz.workflows.anat.segmentation import run_atropos
    from monkeybiz.workflows.pet.coreg import save_like

    ref = nib.load(warped_mask)
    zooms = ref.header.get_zooms()[:3]
    warped = np.asanyarray(ref.dataobj) > 0
    band = dilate_mm(warped, float(dilation_mm), zooms)
    stack = np.stack([np.asanyarray(nib.load(p).dataobj, dtype=np.float32) for p in priors],
                     axis=-1)  # fmt: skip
    if stack.shape[:3] != warped.shape:
        raise ValueError(f"The tissue priors are not on the grid of {warped_mask}")
    four = refinement_priors(stack, warped, band, float(fwhm_mm), zooms)
    band_file = save_like(band.astype(np.uint8), ref, os.path.abspath("refine_band.nii.gz"))
    prior_files = []
    for i in range(four.shape[-1]):
        prior_files.append(save_like(four[..., i], ref,
                                     os.path.abspath(f"refine_prior_{i + 1:02d}.nii.gz")))
    _, posteriors, error = run_atropos(
        t1w, band_file, prior_files, True, float(prior_weight), int(iterations),
        float(convergence_threshold), float(mrf_smoothing), int(mrf_radius_vox),
        int(num_threads),
    )  # fmt: skip
    if error:
        candidate = warped
    else:
        brain = sum(np.asanyarray(nib.load(p).dataobj, dtype=np.float32)
                    for p in posteriors[: stack.shape[-1]])  # fmt: skip
        candidate = mask_from_posterior(brain * band, float(min_brain_posterior),
                                        float(closing_mm), zooms)  # fmt: skip
    qc = guard_change(warped, candidate, float(max_change_frac), float(min_volume_ml), zooms)
    if error:
        qc.update(accepted=False, reason=f"Atropos failed: {error}")
    qc["atropos_error"] = error or None
    used = candidate if qc["accepted"] else warped
    cand = save_like(candidate.astype(np.uint8), ref,
                     os.path.abspath("brainmask_tissue_candidate.nii.gz"))  # fmt: skip
    mask = save_like(used.astype(np.uint8), ref, os.path.abspath("brainmask_tissue.nii.gz"))
    qc_json = os.path.abspath("brainmask_tissue_qc.json")
    with open(qc_json, "w") as f:
        json.dump(qc, f, indent=2)
    return mask, cand, qc_json


def cavity_on_grid(
    interior: np.ndarray,
    brain_mask: np.ndarray,
    zooms,
    opening_mm: float,
    working_mm: float,
    regrowth_mm: float,
) -> tuple[np.ndarray | None, str | None]:
    """:func:`~monkeybiz.workflows.pet.ct.cranial_cavity` at a working resolution.

    ``interior`` and ``brain_mask`` (boolean, on a grid of voxel size ``zooms``) are
    resampled (linear, :data:`INTERIOR_INSIDE`) to an isotropic grid of
    ``max(working_mm, largest voxel)`` mm aligned with theirs, the cavity is computed
    there and carried back: a voxel of the original grid is in the cavity when it is
    within one working voxel of it (linear value above zero) and in ``interior``, so the
    cavity follows the fine edge of the interior and never adds a voxel to it.

    Returns:
        ``(cavity, reason)`` as :func:`~monkeybiz.workflows.pet.ct.cranial_cavity`, the
        cavity on the grid of ``interior``.
    """
    from scipy import ndimage

    from monkeybiz.workflows.pet.ct import cranial_cavity

    interior = np.asarray(interior, dtype=bool)
    step = max(float(working_mm), *(float(z) for z in zooms[:3]))
    scale = np.array([float(z) for z in zooms[:3]]) / step  # working voxels per voxel
    shape = tuple(int(np.ceil(n * f)) for n, f in zip(interior.shape, scale, strict=True))

    def down(mask: np.ndarray) -> np.ndarray:
        values = ndimage.affine_transform(np.asarray(mask, dtype=np.float32), 1.0 / scale,
                                          output_shape=shape, order=1)  # fmt: skip
        return values >= INTERIOR_INSIDE

    cavity, reason = cranial_cavity(down(interior), down(brain_mask), (step,) * 3, opening_mm,
                                    regrowth_mm)  # fmt: skip
    if cavity is None:
        return None, reason
    up = ndimage.affine_transform(cavity.astype(np.float32), scale, output_shape=interior.shape,
                                  order=1) > 0  # fmt: skip
    return up & interior, None


def _most_overlapping(region: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The connected component of ``region`` that overlaps ``mask`` most (empty if none)."""
    from scipy import ndimage

    labels, n = ndimage.label(region)
    overlap = np.bincount(labels[mask], minlength=n + 1)[1:] if n else np.zeros(0)
    if not overlap.size or overlap.max() == 0:
        return np.zeros_like(mask)
    return labels == int(np.argmax(overlap)) + 1


def clip_brain_mask(
    brain_mask: str,
    interior: str,
    tolerance_mm: float,
    max_change_frac: float,
    min_volume_ml: float,
    opening_mm: float = 0.0,
    working_mm: float = 1.0,
    regrowth_mm: float = 0.0,
    code_hash: str | None = None,
    ct_skull_t1w: str | None = None,
    min_ct_dice: float | None = None,
    ct_volume_ratio: list | None = None,
    template_mask: str | None = None,
    template_mask_ml_range: list | None = None,
    brain_volume_ml_range: list | None = None,
) -> tuple:
    """CT skull clip of the brain mask (Function node).

    ``interior`` is the closed CT skull interior carried onto the T1w grid (linear
    interpolation; voxels at :data:`INTERIOR_INSIDE` or above are inside). Its connected
    component that overlaps ``brain_mask`` most is the closed interior; with
    ``opening_mm`` above zero the cranial cavity is separated from it
    (:func:`cavity_on_grid` at ``working_mm``, the core regrown by ``regrowth_mm``; the
    component overlapping the mask most). That interior (the cavity, or the closed
    interior when ``opening_mm`` is 0 or no cavity was found) is dilated by
    ``tolerance_mm`` and the mask is intersected with it; the largest connected component
    of the result, holes filled, is the clipped mask.
    :func:`guard_change` (no growth) decides whether it replaces the mask; without any
    interior overlapping the mask nothing is clipped. With ``ct_skull_t1w`` (the CT to
    T1w registration's own skull interior on the T1w grid) and ``min_ct_dice``, the
    registration is checked first (:func:`~monkeybiz.workflows.pet.coreg.ct_skull_check`
    against ``brain_mask``, with ``ct_volume_ratio``): a failed check refuses the clip,
    as a guard does.

    Rescue (module docstring, "Refinement"): with ``template_mask`` (the warped template
    brain mask) and ``template_mask_ml_range`` (the species range widened by
    ``template_mask_margin_frac``), a template mask outside that range is a failed
    extraction (as :func:`check_brain_volume` declares it, :func:`image_volume_ml`); one
    above it (a clip only removes, so a too-small mask stays a failure) is eligible for
    the rescue, given ``brain_volume_ml_range``. The guard then runs with the
    change cap lifted (the volume floor kept) and the registration check without its
    volume-ratio test (Dice only); the clip passing both is accepted only when its
    volume lies within ``brain_volume_ml_range`` (the unwidened species range). A mask
    much larger than the skull interior fails the Dice guard (about 1.5 times its volume
    at a ``min_ct_dice`` of 0.8) and is not rescued; the design accepts this.

    ``code_hash`` is unused (it reruns the node when the helper modules change).

    Returns:
        ``(mask, candidate, qc_json)``: the mask to use (``brainmask_ct.nii.gz``), the
        clipped mask as computed (``brainmask_ct_candidate.nii.gz``) and
        ``brainmask_ct_qc.json`` (:func:`guard_change` keys; ``removed_ml``, the mL the
        candidate removes; ``closed_interior_ml``, the closed interior component;
        ``cavity_ml``, the cavity (null when ``opening_mm`` is 0 or none was found);
        ``cavity_opening_mm``; ``cavity_regrowth_mm``; ``cavity_reason``, why no cavity
        was found (null otherwise); ``ct_interior_ml``, the interior the clip used; all
        on the T1w grid; ``registration_check``, the check of the CT to T1w registration
        with ``passed``, ``problems``, its limits ``min_ct_dice`` and
        ``ct_skull_to_brain_volume_ratio`` and ``volume_ratio_checked``, null when it was
        not run; ``extraction_failed``; ``rescue_eligible`` and
        ``rescue_ineligible_reason`` (why a failed extraction is not eligible, null
        otherwise); ``cap_lifted``, whether the guard ran without the change cap;
        ``rescue``, null unless eligible, else ``attempted``
        (the clip passed the guard and the registration check), ``clipped_ml``,
        ``within_range``, ``removed_frac`` and ``range``, the unwidened species range).
    """
    import json
    import os

    import nibabel as nib
    import numpy as np
    from scipy import ndimage

    from monkeybiz.workflows.anat.brainmask import (
        INTERIOR_INSIDE,
        _most_overlapping,
        cavity_on_grid,
        dilate_mm,
        guard_change,
        image_volume_ml,
        largest_component,
        mask_volume_ml,
    )
    from monkeybiz.workflows.pet.coreg import ct_skull_check, save_like

    ref = nib.load(brain_mask)
    zooms = ref.header.get_zooms()[:3]
    mask = np.asanyarray(ref.dataobj) > 0
    inside = np.asanyarray(nib.load(interior).dataobj, dtype=np.float32) >= INTERIOR_INSIDE
    if inside.shape[:3] != mask.shape:
        raise ValueError(f"{interior} is not on the grid of {brain_mask}")
    closed = _most_overlapping(inside.reshape(mask.shape), mask)
    kept, cavity_ml, cavity_reason = closed, None, None
    extraction_failed, rescue_eligible, rescue_reason = False, False, None
    if template_mask and template_mask_ml_range is not None:
        t_lo, t_hi = (float(v) for v in template_mask_ml_range)
        template_ml = image_volume_ml(template_mask)
        extraction_failed = not t_lo <= template_ml <= t_hi
        # A clip only removes: it can bring back an oversized mask, not an undersized one.
        if extraction_failed and template_ml < t_lo:
            rescue_reason = (f"the warped template mask is {template_ml:.1f} mL, below "
                             f"{t_lo:g} mL: a clip cannot grow it")  # fmt: skip
        elif extraction_failed and brain_volume_ml_range is None:
            rescue_reason = "no species brain volume range was given"
        else:
            rescue_eligible = extraction_failed
    # After a declared failure the cap protects nothing (the mask is not believed
    # correct); guard_change offers no "no cap", so the fraction 1.0 lifts it.
    cap_frac = 1.0 if rescue_eligible else float(max_change_frac)
    if closed.any():
        if opening_mm > 0:
            cavity, cavity_reason = cavity_on_grid(closed, mask, zooms, float(opening_mm),
                                                   float(working_mm),
                                                   float(regrowth_mm))  # fmt: skip
            if cavity is not None:
                kept = _most_overlapping(cavity, mask)
                cavity_ml = mask_volume_ml(kept, zooms)
        clipped = mask & dilate_mm(kept, float(tolerance_mm), zooms)
        clipped = ndimage.binary_fill_holes(largest_component(clipped)) & mask
        qc = guard_change(mask, clipped, cap_frac, float(min_volume_ml), zooms,
                          allow_growth=False)  # fmt: skip
    else:
        clipped = mask
        qc = guard_change(mask, mask, float(max_change_frac), float(min_volume_ml), zooms)
        qc.update(accepted=False, reason="no CT skull interior overlaps the brain mask")
    qc["removed_ml"] = mask_volume_ml(mask & ~clipped, zooms)
    qc["closed_interior_ml"] = mask_volume_ml(closed, zooms)
    qc["cavity_ml"] = cavity_ml
    qc["cavity_opening_mm"] = float(opening_mm)
    qc["cavity_regrowth_mm"] = float(regrowth_mm)
    qc["cavity_reason"] = cavity_reason
    qc["ct_interior_ml"] = mask_volume_ml(kept, zooms)
    check = None
    if ct_skull_t1w and min_ct_dice is not None:
        # a too-large mask fails the volume ratio by construction: in rescue the ratio is
        # what is being fixed, and the skull Dice alone tells a usable registration
        ratio_limits = None if rescue_eligible else ct_volume_ratio
        check, problems = ct_skull_check(ct_skull_t1w, brain_mask, min_ct_dice,
                                         ratio_limits)  # fmt: skip
        check.update(passed=not problems, problems=problems, min_ct_dice=min_ct_dice,
                     ct_skull_to_brain_volume_ratio=ct_volume_ratio,
                     volume_ratio_checked=ratio_limits is not None)  # fmt: skip
        if problems:
            failed = "CT to T1w registration check failed (" + "; ".join(problems) + ")"
            # a guard that already refused the clip keeps its reason first
            reason = failed if qc["accepted"] else f"{qc['reason']}; {failed}"
            qc.update(accepted=False, reason=reason)
    qc["registration_check"] = check
    qc["extraction_failed"] = extraction_failed
    qc["rescue_eligible"] = rescue_eligible
    qc["rescue_ineligible_reason"] = rescue_reason
    qc["cap_lifted"] = rescue_eligible
    rescue = None
    if rescue_eligible:
        lo, hi = (float(v) for v in brain_volume_ml_range)
        attempted = bool(qc["accepted"]) and check is not None
        within = lo <= qc["after_ml"] <= hi
        rescue = {"attempted": attempted, "clipped_ml": qc["after_ml"],
                  "within_range": within, "removed_frac": qc["removed_frac"],
                  "range": [lo, hi]}  # fmt: skip
        if qc["accepted"] and check is None:
            qc.update(accepted=False, reason="rescue refused: no CT to T1w registration "
                      "check (the skull Dice guard) was run")  # fmt: skip
        elif attempted and not within:
            qc.update(accepted=False, reason=f"rescue refused: the clipped mask is "
                      f"{qc['after_ml']:.1f} mL, outside [{lo:g}, {hi:g}] mL")  # fmt: skip
    qc["rescue"] = rescue
    used = clipped if qc["accepted"] else mask
    cand = save_like(clipped.astype(np.uint8), ref,
                     os.path.abspath("brainmask_ct_candidate.nii.gz"))  # fmt: skip
    out = save_like(used.astype(np.uint8), ref, os.path.abspath("brainmask_ct.nii.gz"))
    qc_json = os.path.abspath("brainmask_ct_qc.json")
    with open(qc_json, "w") as f:
        json.dump(qc, f, indent=2)
    return out, cand, qc_json


def brain_mask_qc(
    template_mask: str,
    brain_mask: str,
    tissue_qc: str,
    ct_qc: str | None = None,
    ct_record: dict | None = None,
    advisory_removed_frac: float | None = None,
    settings: dict | None = None,
    no_ct_reason: str = "no CT",
    max_interior_ml: float | None = None,
    refined_mask: str | None = None,
    ct_skull_t1w: str | None = None,
    min_ct_dice: float | None = None,
    ct_volume_ratio: list | None = None,
    orientation_qc: dict | None = None,
    ct_start: dict | None = None,
) -> tuple:
    """The brain-mask refinement QC, warnings and sidecar fields (Function node).

    Writes ``brainmask_qc.json``: ``template_mask_ml`` (the warped template mask),
    ``tissue`` (the tissue step, :func:`refine_brain_mask`), ``ct`` (the clip,
    :func:`clip_brain_mask`; null without a CT), ``ct_record`` (which CT, its session and
    date gap: :meth:`~monkeybiz.utils.bids.AnatCT.to_qc`), ``refined_ml`` and
    ``clipped_ml`` (each step's result as computed), ``tissue_removed_frac``,
    ``tissue_added_frac``, ``ct_removed_frac`` (each relative to the step's input),
    ``brain_mask_ml`` (the final mask), ``brain_mask_removed_frac`` and
    ``brain_mask_added_frac`` (the final mask against the warped one),
    ``tissue_applied``, ``ct_applied``, ``settings`` (the refinement settings),
    ``no_ct_reason`` (why there is no clip, null with one), ``ct_removed_ml`` (the mL the
    clip removes, as computed), ``ct_closed_interior_ml`` (the closed skull interior
    component on the T1w grid), ``ct_cavity_ml`` and ``cavity_opening_mm`` (the cranial
    cavity separated from it and the radius of the opening; the cavity null when the
    radius is 0 or no cavity was found), ``ct_interior_ml`` and ``max_interior_ml`` (the
    interior the clip used, the cavity or the closed interior, and its limit) and
    ``ct_registration_check`` (with a CT: the check of the anatomical CT to T1w
    registration, :func:`~monkeybiz.workflows.pet.coreg.ct_skull_check` of
    ``ct_skull_t1w``, the registration's own skull interior on the T1w grid, against
    ``refined_mask``, the clip's input, so the clip does not grade itself; taken from the
    clip's QC, which runs it, when there, else computed here; with ``passed``, its limits
    ``min_ct_dice`` and ``ct_volume_ratio``, and ``start``, the start of that registration:
    ``ct_start``, :func:`~monkeybiz.workflows.pet.ct.select_ct_start`), and
    ``orientation_check`` (``orientation_qc``: the T1w orientation check that ran before
    the brain extraction, :func:`~monkeybiz.workflows.anat.orientation.check_t1w_orientation`;
    null when not given). And ``brainmask_warnings.json``: a warning
    (stage :data:`REFINEMENT_STAGE`) for each step refused by its guard, for a clip
    without a cranial cavity (the opening found none: the closed interior was used), for a
    clip interior above ``max_interior_ml`` (open: the clip then trims little) and for a
    failed registration check the clip did not run itself (one it ran refused the clip:
    the refused-clip warning names it), and an advisory (:data:`CT_CLIP_ADVISORY`) when the applied
    clip removed more than ``advisory_removed_frac`` of the tissue-refined mask.

    Returns:
        ``(qc_json, warnings_json, meta, ct_xfm_meta)``: ``meta`` holds the
        ``desc-brain_mask`` sidecar fields ``Description`` and ``BrainMaskRefinement``;
        ``ct_xfm_meta`` the ``from-ct_to-T1w`` transform sidecar fields
        ``RegistrationCheck`` (``Passed``, ``SkullDice``, ``VolumeRatio``,
        ``MinSkullDice``, ``VolumeRatioRange``, ``VolumeRatioChecked``, false when the
        clip rescued a failed extraction and skipped the ratio; absent when the check was
        not run) and
        ``ClipApplied`` (empty without a CT).
    """
    import json
    import os

    import nibabel as nib
    import numpy as np

    from monkeybiz.workflows.anat.brainmask import (
        CT_CLIP_ADVISORY,
        REFINEMENT_STAGE,
        mask_volume_ml,
    )
    from monkeybiz.workflows.pet.coreg import ct_skull_check

    def read(path):
        if not path:
            return None
        with open(path) as f:
            return json.load(f)

    tpl_img = nib.load(template_mask)
    zooms = tpl_img.header.get_zooms()[:3]
    warped = np.asanyarray(tpl_img.dataobj) > 0
    final = np.asanyarray(nib.load(brain_mask).dataobj) > 0
    n = max(int(warped.sum()), 1)
    tissue, ct = read(tissue_qc), read(ct_qc)
    record = dict(ct_record or {})
    warnings = []
    if not tissue["accepted"]:
        warnings.append({"stage": REFINEMENT_STAGE, "message":
            f"The tissue refinement of the brain mask was not used ({tissue['reason']}): "
            "the warped template mask was kept; check the brain mask panel."})  # fmt: skip
    if ct is not None and not ct["accepted"]:
        warnings.append({"stage": REFINEMENT_STAGE, "message":
            f"The CT skull clip of the brain mask was not used ({ct['reason']}; CT "
            f"{record.get('ct_file')}): the unclipped mask was kept; check the brain "
            "mask panel and the CT to T1w registration."})  # fmt: skip
    if (ct is not None and ct["accepted"] and advisory_removed_frac is not None
            and ct["removed_frac"] > advisory_removed_frac):  # fmt: skip
        warnings.append({"stage": REFINEMENT_STAGE, "message":
            f"{CT_CLIP_ADVISORY} {ct['removed_frac']:.3f} of the tissue-refined brain mask "
            f"({ct['before_ml'] - ct['after_ml']:.1f} mL outside the cranial cavity of CT "
            f"{record.get('ct_file')}), more than "
            f"settings.brain_mask_refinement.advisory_removed_frac "
            f"({advisory_removed_frac:g}): "
            + ("the change cap was lifted because the brain extraction had failed (the "
               "warped template mask was above its range; a rescue: the skull Dice was "
               "checked, the volume ratio was not); "
               if ct.get("cap_lifted") else
               "either the brain-extraction registration put that much of the template "
               "mask outside the skull (the mask before the clip was displaced or "
               "oversized), or the CT to T1w registration is off (see "
               "ct_registration_check in brainmask_qc.json); ")
            + "check that the final contour of the brain mask panel follows the brain, "
            "and the Spatial normalisation panel."})  # fmt: skip
    interior_ml = None if ct is None else ct.get("ct_interior_ml")
    if ct is not None and ct.get("cavity_reason"):
        warnings.append({"stage": REFINEMENT_STAGE, "message":
            "The CT skull clip of the brain mask found no cranial cavity "
            f"({ct['cavity_reason']}; species.brain_mask_refinement.cavity_opening_mm "
            f"{ct.get('cavity_opening_mm')}): it used the closed skull interior, which is "
            "open at the skull base, so a mask that leaks into the neck or the face was not "
            f"clipped; CT {record.get('ct_file')}."})  # fmt: skip
    if interior_ml is not None and max_interior_ml is not None and interior_ml > max_interior_ml:
        what = "cranial cavity" if ct.get("cavity_ml") is not None else "closed skull interior"
        warnings.append({"stage": REFINEMENT_STAGE, "message":
            f"The CT {what} of the brain-mask clip is {interior_ml:.0f} mL, more than "
            f"{max_interior_ml:g} mL (species.brain_mask_refinement.max_interior_ratio "
            "times the species brain-volume maximum): it is open (the opening "
            "species.brain_mask_refinement.cavity_opening_mm did not separate it from the "
            "neck canal, thin bone below settings.ct.bone_threshold_hu, or a CT that does not "
            "cover the skull), so the clip trimmed little; "
            f"CT {record.get('ct_file')}."})  # fmt: skip
    check = None
    if ct is not None and ct.get("registration_check") is not None:
        # The clip ran the check (a failed one refused it: its warning above says why).
        check = dict(ct["registration_check"], start=ct_start)
    elif ct is not None and ct_skull_t1w and refined_mask:
        check, problems = ct_skull_check(ct_skull_t1w, refined_mask, min_ct_dice,
                                         ct_volume_ratio)  # fmt: skip
        check.update(passed=not problems, problems=problems, min_ct_dice=min_ct_dice,
                     ct_skull_to_brain_volume_ratio=ct_volume_ratio,
                     volume_ratio_checked=ct_volume_ratio is not None, start=ct_start)
        warnings += [{"stage": REFINEMENT_STAGE, "message":
                      f"Brain-mask CT clip (CT {record.get('ct_file')}): {m}; the clip may "
                      "have cut the brain mask in the wrong place."} for m in problems]
    ct_xfm_meta = {}
    if ct is not None:
        if check is not None:
            ct_xfm_meta["RegistrationCheck"] = {
                "Passed": bool(check["passed"]),
                "SkullDice": check["dice"],
                "VolumeRatio": check["ratio"],
                "MinSkullDice": check["min_ct_dice"],
                "VolumeRatioRange": check["ct_skull_to_brain_volume_ratio"],
                # false in a rescue (module docstring, "Refinement"); without the key
                # the ratio was checked whenever it had limits
                "VolumeRatioChecked": bool(check.get(
                    "volume_ratio_checked",
                    check["ct_skull_to_brain_volume_ratio"] is not None)),
            }
        ct_xfm_meta["ClipApplied"] = bool(ct["accepted"])
    qc = {
        "template_mask_ml": mask_volume_ml(warped, zooms),
        "refined_ml": tissue["after_ml"],
        "tissue_removed_frac": tissue["removed_frac"],
        "tissue_added_frac": tissue["added_frac"],
        "tissue_applied": bool(tissue["accepted"]),
        "clipped_ml": None if ct is None else ct["after_ml"],
        "ct_removed_frac": None if ct is None else ct["removed_frac"],
        "ct_applied": None if ct is None else bool(ct["accepted"]),
        "brain_mask_ml": mask_volume_ml(final, zooms),
        "brain_mask_removed_frac": float(np.count_nonzero(warped & ~final) / n),
        "brain_mask_added_frac": float(np.count_nonzero(final & ~warped) / n),
        "advisory_removed_frac": advisory_removed_frac,
        "tissue": tissue,
        "ct": ct,
        "ct_record": record or None,
        "settings": dict(settings or {}),
        "no_ct_reason": no_ct_reason if ct is None else None,
        "ct_removed_ml": None if ct is None else ct.get("removed_ml"),
        "ct_closed_interior_ml": None if ct is None else ct.get("closed_interior_ml"),
        "ct_cavity_ml": None if ct is None else ct.get("cavity_ml"),
        "cavity_opening_mm": None if ct is None else ct.get("cavity_opening_mm"),
        "cavity_regrowth_mm": None if ct is None else ct.get("cavity_regrowth_mm"),
        "ct_interior_ml": interior_ml,
        "max_interior_ml": max_interior_ml,
        "ct_registration_check": check,
        "orientation_check": orientation_qc,
    }
    steps = ["tissue refinement " + ("applied" if tissue["accepted"] else "not used")]
    if ct is None:
        steps.append(f"no CT clip ({no_ct_reason})")
    else:
        steps.append(f"CT skull clip ({record.get('ct_file')}) "
                     + ("applied" if ct["accepted"] else "not used"))  # fmt: skip
    meta = {
        "Description": "Brain mask: the species template brain mask carried onto the T1w "
        "by the brain-extraction registration, then " + "; ".join(steps) + ".",
        "BrainMaskRefinement": {
            "TissueRefinementApplied": bool(tissue["accepted"]),
            "CTClipApplied": None if ct is None else bool(ct["accepted"]),
            "CTFile": record.get("ct_file"),
            "CTSession": record.get("ct_session"),
            "CTToT1wGapYears": record.get("ct_t1w_gap_years"),
            "TemplateMaskVolumeML": round(qc["template_mask_ml"], 3),
            "BrainMaskVolumeML": round(qc["brain_mask_ml"], 3),
        },
    }
    qc_json = os.path.abspath("brainmask_qc.json")
    with open(qc_json, "w") as f:
        json.dump(qc, f, indent=2)
    warnings_json = os.path.abspath("brainmask_warnings.json")
    with open(warnings_json, "w") as f:
        json.dump(warnings, f, indent=2)
    return qc_json, warnings_json, meta, ct_xfm_meta
