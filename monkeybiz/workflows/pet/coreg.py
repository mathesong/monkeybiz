"""PETref to T1w rigid coregistration.

.. autofunction:: init_pet_coreg_wf

Registration
------------
One ``antsRegistration`` Rigid stage, the petref moving and ``t1w_preproc`` fixed, with the
T1w brain mask dilated by ``settings.coreg.t1w_mask_dilation_mm`` as the fixed mask. Every
number comes from ``settings.coreg`` (:func:`rigid_registration_parameters`; the smoothing
sigmas are given in PET voxels and converted to mm with the PET voxel size read from the
PET header, :func:`pet_voxel_size_mm`, so the schedule does not depend on the T1w voxel
size). The same parameters are used by the two
CT registrations of :mod:`monkeybiz.workflows.pet.ct`.

Initialisation
--------------
``use_ct_init=True``: the CT chain. The workflow receives the two CT transform files
through ``inputnode.petref2ct_xfm`` and ``inputnode.ct2t1w_xfm`` (it does not register
them: :func:`~monkeybiz.workflows.pet.ct.init_ct_coreg_wf` does). A local registry that
mirrors those two registrations, pointed at the ``inputnode`` fields, gives
``compose([PETREF, CT, T1W])``; :func:`~monkeybiz.transforms.nipype.connect_chain` feeds
that list, in its order, to ``ComposeMultiTransform``, which writes one affine used as
``--initial-moving-transform``.

``use_ct_init=False`` (``--no-ct-init``, no CT, or ``ct.available: false``): an ``antsAI``
rigid search of the petref (moving) against ``t1w_preproc`` (fixed), both resampled to
``species.normalisation.brain_extraction.initialisation.resolution_mm`` and the metric
restricted to the T1w brain mask dilated by ``settings.coreg.search_mask_dilation_mm``
(20 mm: brain, skull and scalp), with the rotation and translation grid of that same
``initialisation`` block (:func:`~monkeybiz.workflows.anat.brainmask.init_search_node`,
the brain-extraction search machinery). Its result is the initial transform. ANTs'
centre-of-mass alignment of the two whole images is no start: it can end a centimetre
or more off (the whole-head PET's centre of mass is far from the T1w's), while from the
search the registration ends within a fraction of a millimetre of the CT-initialised
result. A tight mask (5 or 10 mm) does not hold the search, which can end on the body;
15 to 30 mm work: the outline of the head, not the brain, is what the whole-head PET
shares with the T1w.

Determinism
-----------
Every rigid registration (this one, PETref to CT and CT to T1w in
:mod:`~monkeybiz.workflows.pet.ct`) and both ``antsAI`` searches (this one and the brain
extraction's) run single-threaded (:data:`RIGID_NUM_THREADS`,
:data:`~monkeybiz.workflows.anat.brainmask.SEARCH_NUM_THREADS`) whatever
``--omp-nthreads``, with ``ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1`` as well as
``NSLOTS=1`` in their environment (:data:`SINGLE_THREAD_ENV`): ITK's multi-threaded
metric reduction changes the result with the thread count (by millimetres between fresh
runs). They take
seconds to a few minutes on small masked images. So do the brain extraction's quick
registration (rigid, affine and SyN) and its head registration
(:mod:`monkeybiz.workflows.anat.brainmask`, "Determinism"). N4, the normalisation's SyN,
Atropos and resampling keep ``--omp-nthreads`` and are not bitwise reproducible across
runs even at a fixed ``--omp-nthreads`` (brain-mask volumes can differ in the second
decimal of a millilitre), so neither is anything downstream of them.

Multi-start agreement (no CT)
-----------------------------
Without a CT nothing independent checks the result. The brain-to-shell contrast of
:func:`brain_contrast` catches gross failures only (a registration centimetres off, far
outside the head), not errors of 1 to 2 cm: with the whole-scan reference a shift of the
correct transform by 1 to 2 cm can even raise the ratio, and with the early-window
reference shifts of that size and large rotations lower it but stay above any useful
threshold. The check that
does react to an unstable or ambiguous basin is agreement between restarts:
:func:`perturbed_starts` moves the ``antsAI`` result by
+-``settings.coreg.multistart_shift_mm`` along the inferior-superior axis and rotates it
by +-``settings.coreg.multistart_rot_deg`` about the left-right axis (T1w world, through
the brain centroid), the same single-threaded rigid
registration runs from both starts (``multistart_registration``), and
:func:`multistart_disagreement` measures the largest pairwise distance of the three
results at the brain centroid and the largest pairwise rotation. Above one PET voxel or
``settings.coreg.multistart_max_disagreement_deg`` a warning says the registration is not
stable. The mandatory "no CT check available" warning and the PET-on-T1w panel remain
the safeguard; the multi-start check only makes an unstable result visible.

Degrees of freedom
------------------
``settings.coreg.dof`` (``--coreg-dof``) is ``rigid`` by default. ``affine`` adds an
Affine stage after the Rigid one (same metric, pyramid, iterations and gradient step;
:func:`registration_parameters`), for an animal whose T1w predates growth; the CT to T1w
registration of :mod:`~monkeybiz.workflows.pet.ct` follows the same setting, the PETref to
CT frame check stays rigid. The transforms are then registered with ``kind="affine"``
(still label safe and invertible), the written files are checked for an axis flip
rather than for a proper rotation, the fixed mask is the T1w brain mask dilated by
``settings.coreg.affine_mask_dilation_mm`` (10 mm) instead of ``t1w_mask_dilation_mm``
(5 mm; with it the affine registration can shrink the PET by more than 10 %, the mask
edge cutting through the scalp whose outline constrains the scale), and
the QC records the scale factors (singular values
of the linear part, :func:`scale_factors`) of the final transform and of the CT hop;
a factor outside ``settings.coreg.affine_scale_range`` or a ratio of the largest to the
smallest factor above ``settings.coreg.affine_max_anisotropy`` is a warning. A factor
above 1 maps the PET (or CT) head larger into the T1w, so a T1w taken before growth
gives factors below 1. The option is experimental: with a T1w many years older than
the PET both affine transforms can stretch one axis beyond the anisotropy limit, in
opposite directions of scale, and lower the CT skull-interior Dice. Rotation angles in
the QC are those of the rotation part (polar decomposition) of an affine transform.

Transform registry
------------------
``wf.registry`` holds ``Transform(PETREF -> T1W)`` at
``WorkflowOutput("outputnode", "petref2anat_xfm")`` (the ``antsRegistration`` forward
transform, moving petref to fixed T1w: ``from-petref_to-T1w_mode-image_xfm.txt``, no
``desc``, as PETPrep writes it) and its inverse ``Transform(T1W -> PETREF)`` at
``WorkflowOutput("outputnode", "anat2petref_xfm")``
(``from-T1w_to-petref_mode-image_xfm.txt``); both rigid (``affine`` with
``settings.coreg.dof: affine``), ITK, invertible and label safe.
Both files are single-transform ITK text files with a zero centre, and the rigid
transform is checked to be a proper rotation (no axis flip). The petref is carried onto
the T1w grid through ``wf.registry.compose([PETREF, T1W])``; with CT initialisation the
CT skull-interior mask is carried onto it through the local CT chain's
``compose_for_labels([CT, T1W])`` (nearest neighbour).

QC file
-------
``qc_json`` (``coreg_qc.json``): ``initialisation`` (``"ct"``, ``"search"`` or, for a
direct call without an initial transform, ``"centre-of-mass"``),
``initial_to_final_translation_mm`` (distance between the images of the reference point
under the initial and the final transform), ``initial_to_final_rotation_deg`` (rotation
angle of ``final @ inv(initial)``) with its limit ``max_initial_to_final_deg``
(``settings.coreg``), ``reference_point_ras`` (the T1w brain-mask centroid carried into
PET world by the final transform, so the translation is measured at the brain),
``contrast_ratio`` (:func:`brain_contrast`: mean petref intensity inside the T1w brain
mask carried onto the PET grid by the final transform over the mean in the 2-voxel shell
around it; the check that needs no CT) with its minimum ``contrast_min``
(``settings.coreg_contrast_min``) and the details in ``contrast``,
``initialisation_search`` (without CT: where the ``antsAI`` search ended, the searched
range and a boundary flag, :func:`~monkeybiz.workflows.anat.brainmask.search_qc`; null
with CT), ``dice_ct_skull_interior_t1w_mask`` (Dice between the CT skull-interior mask
carried onto the T1w grid through ``Transform(CT -> T1W)`` and the T1w brain mask: an
independent two-modality check of the CT hop; null without CT), ``initial_pet_to_t1w_ras``
and ``final_pet_to_t1w_ras`` (4x4 RAS point maps from PET world to T1w world), ``dof``,
``scale_factors`` (of the final transform; ``[1, 1, 1]`` up to round-off when rigid),
``ct_to_t1w_scale_factors`` (with CT initialisation) and ``affine_scale_range``. With CT
initialisation also ``ct_skull_interior_ml_t1w`` and ``t1w_brain_ml`` (the two masks of
the Dice, on the T1w grid) and ``ct_skull_to_t1w_brain_ratio`` (their volume ratio),
with the ranges they were checked against (``min_ct_dice``,
``ct_skull_to_brain_volume_ratio``); null without CT.

Warnings (``warnings_json``, ``[{"stage": "coregistration", "message": str}]``): with CT
initialisation, one when the Dice is below ``species.ct_morphology.min_skull_brain_dice``
(the CT to T1w registration failed, or the CT is not this animal's) and one when the
volume ratio is outside ``species.ct_morphology.skull_to_brain_volume_ratio`` (a CT of
another animal, a skull-interior mask that leaked, or a wrong T1w brain mask). Without
CT, always one "no CT check available; verify the
PET-on-T1w panel", and one when the search ended on its boundary. Either way, one when the
contrast is below its minimum and one when the initial-to-final rotation exceeds its limit
(a rigid refinement from a good start moves little, while one from a poor start, such
as a centre-of-mass start, can rotate by tens of degrees and end centimetres off). """

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig
from monkeybiz.transforms.nipype import connect_chain
from monkeybiz.transforms.registry import (
    CT,
    PETREF,
    T1W,
    Space,
    Transform,
    TransformRegistry,
    WorkflowOutput,
)
from monkeybiz.utils.provenance import helper_source_hash

# File names of the two coregistration transforms (PETPrep's names, no desc entity).
PETREF2ANAT_XFM = "from-petref_to-T1w_mode-image_xfm.txt"
ANAT2PETREF_XFM = "from-T1w_to-petref_mode-image_xfm.txt"

INPUT_FIELDS = [
    "petref",
    "t1w_preproc",
    "t1w_brain_mask",
    "petref2ct_xfm",
    "ct2t1w_xfm",
    "ct_skull_mask",
]
#: Threads of every rigid registration and antsAI search, whatever ``--omp-nthreads``:
#: ITK's multi-threaded metric reduction changes with the thread count, and so does the
#: result (module docstring, "Determinism").
RIGID_NUM_THREADS = 1
#: Environment of every single-threaded ANTs node. Nipype sets only ``NSLOTS`` for
#: ``num_threads``; ``ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS`` is ITK's own variable and
#: wins over any value inherited from the user's shell.
SINGLE_THREAD_ENV = {"NSLOTS": "1", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": "1"}
#: Width, in petref voxels, of the shell around the brain in :func:`brain_contrast` (the
#: definition of the check that ``settings.coreg_contrast_min`` is calibrated on).
CONTRAST_SHELL_VOXELS = 2

OUTPUT_FIELDS = ["petref2anat_xfm", "anat2petref_xfm", "petref_t1w", "qc_json", "warnings_json"]


def rigid_transform(
    src: Space, dst: Space, path: Path | WorkflowOutput, kind: str = "rigid"
) -> Transform:
    """A linear ITK ``Transform(src -> dst)`` as ``antsRegistration`` writes it.

    ``src`` is the moving image's space and ``dst`` the fixed image's. ``kind`` is
    ``"rigid"`` or ``"affine"`` (``settings.coreg.dof``); both are invertible and label
    safe.
    """
    return Transform(
        src=src,
        dst=dst,
        path=path,
        kind=kind,
        convention="itk",
        invertible=True,
        label_safe=True,
    )


def kind_of_dof(dof: str) -> str:
    """The registry ``kind`` of a linear transform registered with ``dof``.

    Args:
        dof: ``rigid``, ``affine`` or ``similarity`` (:func:`registration_parameters`).

    Returns:
        ``"rigid"`` for ``rigid``, else ``"affine"`` (the registry ``kind`` literal has no
        ``similarity``: a Rigid plus one global scale is an affine map).
    """
    return "rigid" if dof == "rigid" else "affine"


def coreg_kind(cfg: MonkeybizConfig) -> str:
    """The registry ``kind`` of the PETref to T1w and CT to T1w transforms."""
    return kind_of_dof(cfg.settings.coreg.dof)


def pet_voxel_size_mm(pet_file: str | Path) -> float:
    """The mean voxel size (mm) of the PET's three spatial axes, from its header.

    Rounded to 0.1 micrometre, so a float32 header (1.2000000477) gives the same
    ``antsRegistration`` command, and the same cached node, as the value 1.2.
    """
    import nibabel as nib

    zooms = nib.load(str(pet_file)).header.get_zooms()[:3]
    return round(float(np.mean([float(z) for z in zooms])), 4)


def registration_parameters(
    cfg: MonkeybizConfig, dof: str | None = None, *, pet_voxel_mm: float
) -> dict[str, Any]:
    """``ants.Registration`` inputs of the PETref to T1w and CT to T1w registrations.

    :func:`rigid_registration_parameters`, plus for ``dof == "affine"`` (default
    ``settings.coreg.dof``) an Affine stage after the Rigid one with the same settings,
    or for ``dof == "similarity"`` a Similarity stage (Rigid plus one global scale; the
    surrogate T1w's CT to donor T1w registration) after it in the same way.

    Args:
        cfg: Loaded configuration (``settings.coreg``).
        dof: ``rigid``, ``affine`` or ``similarity``; None is ``settings.coreg.dof``.
        pet_voxel_mm: Mean PET voxel size, the unit of the smoothing sigmas.

    Returns:
        The ``ants.Registration`` keyword inputs.
    """
    params = rigid_registration_parameters(cfg, pet_voxel_mm=pet_voxel_mm)
    dof = dof or cfg.settings.coreg.dof
    if dof not in ("rigid", "affine", "similarity"):
        raise ValueError(f"registration dof must be rigid, affine or similarity, got {dof!r}")
    if dof == "rigid":
        return params
    for key in ("transform_parameters", "metric", "metric_weight", "radius_or_number_of_bins",
                "sampling_strategy", "sampling_percentage", "number_of_iterations",
                "convergence_threshold", "convergence_window_size", "shrink_factors",
                "smoothing_sigmas", "sigma_units"):  # fmt: skip
        params[key] = params[key] * 2
    params["transforms"] = ["Rigid", "Similarity" if dof == "similarity" else "Affine"]
    return params


def fixed_mask_dilation_mm(cfg: MonkeybizConfig) -> float:
    """Dilation (mm) of the T1w brain mask that is the PETref to T1w fixed mask:
    ``settings.coreg.t1w_mask_dilation_mm``, or ``affine_mask_dilation_mm`` with dof
    affine (the scale needs the head outline inside the mask)."""
    co = cfg.settings.coreg
    return float(co.affine_mask_dilation_mm if co.dof == "affine" else co.t1w_mask_dilation_mm)


def scale_factors(M: np.ndarray) -> list[float]:
    """Scale factors of a linear 4x4 map: singular values of its 3x3 part, largest first."""
    return [float(v) for v in np.linalg.svd(np.asarray(M, dtype=float)[:3, :3],
                                            compute_uv=False)]  # fmt: skip


def rigid_registration_parameters(
    cfg: MonkeybizConfig, *, pet_voxel_mm: float
) -> dict[str, Any]:
    """Return ``ants.Registration`` inputs for one rigid stage from ``settings.coreg``.

    Images, masks, the initial transform and the output prefix are not included. The
    registration is single-threaded (:data:`RIGID_NUM_THREADS`, module docstring).
    ``pet_voxel_mm`` (:func:`pet_voxel_size_mm`) converts the smoothing sigmas, given in
    PET voxels, to mm.
    """
    co = cfg.settings.coreg
    levels = len(co.shrink_factors)
    if len(co.smoothing_sigmas) != levels or len(co.iterations) != levels:
        raise ValueError(
            "settings.coreg: shrink_factors, smoothing_sigmas and iterations need one entry "
            f"per level, got {co.shrink_factors}, {co.smoothing_sigmas}, {co.iterations}"
        )
    pet_voxel_mm = float(pet_voxel_mm)
    return {
        "dimension": 3,
        "transforms": ["Rigid"],
        "transform_parameters": [(float(co.gradient_step),)],
        "metric": [co.metric],
        "metric_weight": [1.0],
        "radius_or_number_of_bins": [int(co.radius_or_number_of_bins)],
        # 1.0 is dense sampling (every voxel, deterministic); a fraction is Regular
        # sampling, whose random jitter can move the PET-to-CT registration by
        # centimetres from seed to seed.
        "sampling_strategy": ["None" if co.sampling_percentage >= 1 else "Regular"],
        "sampling_percentage": [float(co.sampling_percentage)],
        "number_of_iterations": [[int(n) for n in co.iterations]],
        "convergence_threshold": [float(co.convergence_threshold)],
        "convergence_window_size": [int(co.convergence_window)],
        "shrink_factors": [[int(s) for s in co.shrink_factors]],
        "smoothing_sigmas": [[float(s) * pet_voxel_mm for s in co.smoothing_sigmas]],
        "sigma_units": ["mm"],
        "winsorize_lower_quantile": float(co.winsorize_quantiles[0]),
        "winsorize_upper_quantile": float(co.winsorize_quantiles[1]),
        "use_histogram_matching": False,  # multi-modal
        "collapse_output_transforms": True,
        "float": True,
        "verbose": False,
        "num_threads": RIGID_NUM_THREADS,
        "environ": dict(SINGLE_THREAD_ENV),
    }


def save_like(data: np.ndarray, like: Any, path: str | Path) -> str:
    """Save ``data`` with the affine of the image ``like`` (sform and qform set alike)."""
    import nibabel as nib

    img = nib.Nifti1Image(data, like.affine)
    code = int(like.header["sform_code"]) or int(like.header["qform_code"]) or 1
    img.set_sform(like.affine, code=code)
    img.set_qform(like.affine, code=code)
    img.header.set_xyzt_units("mm")
    img.to_filename(str(path))
    return str(Path(path).resolve())


def dilate_mask(
    in_file: str, radius_mm: float, out_name: str, code_hash: str | None = None
) -> str:
    """Dilate a binary mask by ``radius_mm`` (Euclidean, in mm; Function node).

    ``code_hash`` is unused (it reruns the node when the helper modules change:
    :func:`monkeybiz.utils.provenance.helper_source_hash`).
    """
    import os

    import nibabel as nib
    import numpy as np
    from scipy import ndimage

    from monkeybiz.workflows.pet.coreg import save_like

    img = nib.load(in_file)
    mask = np.asanyarray(img.dataobj) > 0
    if radius_mm > 0 and mask.any():
        zooms = img.header.get_zooms()[:3]
        mask = ndimage.distance_transform_edt(~mask, sampling=zooms) <= radius_mm
    return save_like(mask.astype(np.uint8), img, os.path.abspath(out_name))


def linear_xfm_files(
    forward_transforms: list, forward_name: str, inverse_name: str | None = None,
    kind: str = "rigid", code_hash: str | None = None,
) -> tuple[str, str | None]:  # fmt: skip
    """Write an ``antsRegistration`` linear output as ITK text, and optionally its inverse.

    Function node. ``forward_transforms`` must hold one linear transform (the collapsed
    ``0GenericAffine.mat``). The files have a zero centre
    (:func:`~monkeybiz.transforms.convert.matrix_to_itk_affine`). ``kind="rigid"``
    requires a proper rotation; ``kind="affine"`` only a positive determinant (no axis
    flip).

    ``code_hash`` is unused (it reruns the node when the helper modules change:
    :func:`monkeybiz.utils.provenance.helper_source_hash`).

    Raises:
        ValueError: More than one transform, or the rotation is not proper (an axis
            flip, or for ``rigid`` a matrix that is not a rotation).
    """
    import os

    import numpy as np

    from monkeybiz.transforms.convert import (
        is_proper_rotation,
        itk_affine_to_matrix,
        matrix_to_itk_affine,
    )

    files = forward_transforms if isinstance(forward_transforms, list) else [forward_transforms]
    if len(files) != 1:
        raise ValueError(f"Expected one collapsed linear transform, got {files}")
    M = itk_affine_to_matrix(files[0])
    if kind == "affine":
        if not np.linalg.det(M[:3, :3]) > 0:
            raise ValueError(f"{files[0]} flips an axis (determinant <= 0):\n{M}")
    elif not is_proper_rotation(M):
        raise ValueError(f"{files[0]} is not a proper rigid rotation:\n{M}")
    forward = os.path.abspath(forward_name)
    matrix_to_itk_affine(M, forward)
    inverse = None
    if inverse_name:
        inverse = os.path.abspath(inverse_name)
        matrix_to_itk_affine(np.linalg.inv(M), inverse)
    return forward, inverse


def centre_of_mass_ras(image: str) -> np.ndarray:
    """Intensity-weighted centre of mass of an image in world RAS (as ANTs' ``[f, m, 1]``)."""
    import nibabel as nib
    from scipy import ndimage

    img = nib.load(image)
    data = np.asanyarray(img.dataobj).astype(np.float64).reshape(img.shape[:3])
    ijk = np.asarray(ndimage.center_of_mass(data))
    return img.affine[:3, :3] @ ijk + img.affine[:3, 3]


def rotation_angle_deg(M: np.ndarray) -> float:
    """Rotation angle (degrees) of the 3x3 part of a 4x4 matrix.

    The rotation part of the polar decomposition (``U @ V.T`` of its SVD), so that the
    scale and shear of an affine transform do not count as rotation; for a rigid
    matrix it is the matrix itself.
    """
    A = np.asarray(M, dtype=float)[:3, :3]
    U, _, Vt = np.linalg.svd(A)
    R = U @ Vt
    cos = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def brain_contrast(petref: str, t1w_brain_mask: str, pet_to_t1w_ras: np.ndarray) -> dict:
    """Brain-to-shell contrast of the petref under a PET-to-T1w transform.

    The T1w brain mask is carried onto the petref grid (nearest neighbour, through the
    RAS point map ``pet_to_t1w_ras`` from PET world to T1w world); the shell is the
    :data:`CONTRAST_SHELL_VOXELS` petref voxels around it (face connectivity, one
    dilation step per voxel). A PET-to-T1w
    transform that puts the brain over the head's soft tissue, the neck or air lowers
    the ratio. It reads intensities inside a T1w-derived mask, so it is a QC number, not
    a PET-intensity mask.

    Returns:
        ``contrast_ratio`` (mean inside / mean in the shell; None when either region is
        empty or the shell mean is not positive), ``brain_mean``, ``shell_mean``,
        ``n_brain_voxels``, ``n_shell_voxels``.
    """
    import nibabel as nib
    from scipy import ndimage

    pet = nib.load(petref)
    data = np.asanyarray(pet.dataobj).astype(np.float64).reshape(pet.shape[:3])
    mask_img = nib.load(t1w_brain_mask)
    mask = np.asanyarray(mask_img.dataobj) > 0
    ijk = np.indices(data.shape).reshape(3, -1).T
    world = ijk @ pet.affine[:3, :3].T + pet.affine[:3, 3]
    t1w = world @ pet_to_t1w_ras[:3, :3].T + pet_to_t1w_ras[:3, 3]
    inv = np.linalg.inv(mask_img.affine)
    vox = np.rint(t1w @ inv[:3, :3].T + inv[:3, 3]).astype(np.int64)
    inside = np.all((vox >= 0) & (vox < np.array(mask.shape)), axis=1)
    brain = np.zeros(data.size, dtype=bool)
    brain[inside] = mask[tuple(vox[inside].T)]
    brain = brain.reshape(data.shape)
    shell = ndimage.binary_dilation(brain, iterations=CONTRAST_SHELL_VOXELS) & ~brain
    brain_mean = float(data[brain].mean()) if brain.any() else None
    shell_mean = float(data[shell].mean()) if shell.any() else None
    ratio = None
    if brain_mean is not None and shell_mean is not None and shell_mean > 0:
        ratio = brain_mean / shell_mean
    return {
        "contrast_ratio": ratio,
        "brain_mean": brain_mean,
        "shell_mean": shell_mean,
        "n_brain_voxels": int(brain.sum()),
        "n_shell_voxels": int(shell.sum()),
    }


def perturbed_starts(
    initial_xfm: str, t1w_brain_mask: str, shift_mm: float, rot_deg: float
) -> list:
    """Two starts for the multi-start agreement check (module docstring; Function node).

    The initial transform (``antsAI`` result, ITK, fixed T1w to moving PET) is moved in
    T1w world by ``P`` and by ``P``'s mirror: a rotation of ``+rot_deg`` (``-rot_deg``)
    about the left-right axis through the T1w brain-mask centroid followed by a
    translation of ``+shift_mm`` (``-shift_mm``) along the inferior-superior axis. The
    starts are written as ITK text files, ``multistart_plus.txt`` and
    ``multistart_minus.txt``.
    """
    import os

    import nibabel as nib
    import numpy as np

    from monkeybiz.transforms.convert import (
        itk_affine_to_matrix,
        lps_to_ras,
        matrix_to_itk_affine,
        ras_to_lps,
    )
    from monkeybiz.workflows.pet.ct import mask_centroid_ras

    pet_to_t1w = np.linalg.inv(lps_to_ras(itk_affine_to_matrix(initial_xfm)))
    mask = nib.load(t1w_brain_mask)
    centre = mask_centroid_ras(np.asanyarray(mask.dataobj) > 0, mask.affine)
    if centre is None:
        centre = np.zeros(3)
    out = []
    for sign, name in ((1.0, "plus"), (-1.0, "minus")):
        a = np.radians(sign * float(rot_deg))
        rot = np.eye(4)
        rot[1:3, 1:3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]  # about R-L (x)
        about = np.eye(4)
        about[:3, 3] = centre - rot[:3, :3] @ centre
        shift = np.eye(4)
        shift[2, 3] = sign * float(shift_mm)  # inferior-superior (z)
        moved = shift @ about @ rot @ pet_to_t1w
        path = os.path.abspath(f"multistart_{name}.txt")
        matrix_to_itk_affine(ras_to_lps(np.linalg.inv(moved)), path)
        out.append(path)
    return out


def multistart_disagreement(maps: list, point_t1w_ras: np.ndarray) -> tuple[float, float]:
    """Largest pairwise disagreement of PET-to-T1w RAS point maps.

    Returns:
        ``(mm, deg)``: the largest distance between the images, under two of the maps, of
        the PET point that the first map sends to ``point_t1w_ras`` (the brain centroid),
        and the largest rotation angle of ``M_i @ inv(M_j)``.
    """
    from monkeybiz.transforms.convert import transform_points

    x = transform_points(np.linalg.inv(maps[0]), point_t1w_ras)
    mm = deg = 0.0
    for i, a in enumerate(maps):
        for b in maps[i + 1 :]:
            mm = max(mm, float(np.linalg.norm(transform_points(a, x) - transform_points(b, x))))
            deg = max(deg, rotation_angle_deg(a @ np.linalg.inv(b)))
    return mm, deg


def coreg_qc(
    final_xfm: str,
    initial_xfm: str | None,
    petref: str,
    t1w_preproc: str,
    t1w_brain_mask: str,
    ct_skull_t1w: str | None = None,
    min_ct_dice: float | None = None,
    ct_volume_ratio: list | None = None,
    contrast_min: float | None = None,
    max_rotation_deg: float | None = None,
    search_fixed: str | None = None,
    search_moving: str | None = None,
    search: dict | None = None,
    multistart_xfms: list | None = None,
    multistart: dict | None = None,
    code_hash: str | None = None,
    dof: str = "rigid",
    scale_range: list | None = None,
    ct2t1w_xfm: str | None = None,
    max_anisotropy: float | None = None,
) -> tuple[str, str]:
    """Write ``coreg_qc.json`` and ``coreg_warnings.json`` (module docstring; Function node).

    ``initial_xfm`` is the composed CT affine (CT initialisation) or the ``antsAI``
    search result (``search_fixed``, ``search_moving`` and ``search`` given; no CT).
    ``min_ct_dice`` and ``ct_volume_ratio`` (``[min, max]``) are the species checks of
    the CT skull interior against the T1w brain mask, ``contrast_min`` the setting's
    brain-to-shell contrast minimum and ``max_rotation_deg`` the largest plausible
    initial-to-final rotation; None skips a check. ``multistart_xfms`` are the results
    of the registrations from the perturbed starts (no CT) and ``multistart`` their
    settings (``shift_mm``, ``rot_deg``, ``max_mm``, ``max_deg``). ``dof`` is
    ``settings.coreg.dof``; with ``affine`` a scale factor of the final transform (or of
    ``ct2t1w_xfm``, the CT hop) outside ``scale_range`` is a warning, and so is a ratio of
    the largest to the smallest factor above ``max_anisotropy``. ``code_hash`` is
    unused: it changes with the helper modules' source so that Nipype reruns the node
    after an upgrade (:func:`monkeybiz.utils.provenance.helper_source_hash`).
    """
    import json
    import os

    import nibabel as nib
    import numpy as np

    from monkeybiz.transforms.convert import itk_affine_to_matrix, lps_to_ras, transform_points
    from monkeybiz.workflows.anat.brainmask import search_qc
    from monkeybiz.workflows.pet.coreg import (
        brain_contrast,
        centre_of_mass_ras,
        ct_skull_check,
        multistart_disagreement,
        rotation_angle_deg,
        scale_factors,
    )
    from monkeybiz.workflows.pet.ct import mask_centroid_ras

    def pet_to_t1w(xfm: str) -> np.ndarray:
        # ITK file of Transform(PETREF, T1W): its point map goes from T1w to PET (LPS).
        return np.linalg.inv(lps_to_ras(itk_affine_to_matrix(xfm)))

    final = pet_to_t1w(final_xfm)
    searched = bool(search_fixed and search_moving and search)
    initialisation = "search" if searched else "ct"
    initial = pet_to_t1w(initial_xfm) if initial_xfm else np.eye(4)
    if not initial_xfm:  # no initial transform: ANTs' centre-of-mass start
        initialisation = "centre-of-mass"
        initial[:3, 3] = centre_of_mass_ras(t1w_preproc) - centre_of_mass_ras(petref)

    t1w_mask = nib.load(t1w_brain_mask)
    b = np.asanyarray(t1w_mask.dataobj) > 0
    brain = mask_centroid_ras(b, t1w_mask.affine)
    if brain is None:
        brain = centre_of_mass_ras(t1w_preproc)
    centre = transform_points(np.linalg.inv(final), brain)  # the brain centre, PET world
    shift = transform_points(final, centre) - transform_points(initial, centre)
    rotation = rotation_angle_deg(final @ np.linalg.inv(initial))

    dice = skull_ml = brain_ml = ratio = None
    warnings = []
    if ct_skull_t1w:
        check, warnings = ct_skull_check(ct_skull_t1w, t1w_brain_mask, min_ct_dice,
                                         ct_volume_ratio)  # fmt: skip
        dice, skull_ml = check["dice"], check["ct_skull_interior_ml"]
        brain_ml, ratio = check["brain_ml"], check["ratio"]
    else:
        warnings.append(
            "no CT check available; verify the PET-on-T1w panel (the PET to T1w "
            "registration has no independent check without a CT)"
        )

    contrast = brain_contrast(petref, t1w_brain_mask, final)
    c = contrast["contrast_ratio"]
    if contrast_min is not None and (c is None or c < contrast_min):
        shown = "undefined" if c is None else f"{c:.2f}"
        warnings.append(
            f"The PET reference is only {shown} times brighter inside the T1w brain mask "
            f"(carried onto the PET) than in the 2-voxel shell around it (minimum "
            f"{contrast_min:g}, settings.coreg_contrast_min): the PET to T1w registration "
            "may have missed the brain (or this tracer's brain uptake is low: lower "
            "coreg_contrast_min in a --config file)"
        )
    if max_rotation_deg is not None and rotation > max_rotation_deg:
        warnings.append(
            f"The rigid PET to T1w registration rotated the PET by {rotation:.1f} degrees "
            f"from its {initialisation} initialisation (more than {max_rotation_deg:g}, "
            "settings.coreg.max_initial_to_final_deg): a rigid refinement from a good start "
            "moves little, so the start or the result is probably wrong"
        )
    agreement = None
    if multistart_xfms and multistart:
        files = [f[0] if isinstance(f, list | tuple) else f for f in multistart_xfms]
        maps = [final] + [pet_to_t1w(f) for f in files]
        mm, deg = multistart_disagreement(maps, brain)
        agreement = {**multistart, "disagreement_mm": mm, "disagreement_deg": deg,
                     "final_pet_to_t1w_ras": [m.tolist() for m in maps[1:]]}  # fmt: skip
        if mm > float(multistart["max_mm"]) or deg > float(multistart["max_deg"]):
            warnings.append(
                f"The PET to T1w registration is not stable: restarted from starts moved "
                f"+-{float(multistart['shift_mm']):g} mm and +-{float(multistart['rot_deg']):g} "
                f"degrees it ended up to {mm:.1f} mm (at the brain centroid) and {deg:.1f} "
                f"degrees apart (limits {float(multistart['max_mm']):g} mm, "
                f"{float(multistart['max_deg']):g} degree"
                f"{'' if float(multistart['max_deg']) == 1 else 's'}): the metric has more "
                "than one "
                "minimum near the result, so the result may be wrong; verify the PET-on-T1w "
                "panel"
            )
    scales = scale_factors(final)
    ct_scales = scale_factors(pet_to_t1w(ct2t1w_xfm)) if ct2t1w_xfm else None
    if dof == "affine" and scale_range is not None:
        lo, hi = (float(v) for v in scale_range)
        for what, factors in (("PET to T1w", scales), ("CT to T1w", ct_scales)):
            if factors is not None and not all(lo <= f <= hi for f in factors):
                warnings.append(
                    f"The affine {what} transform scales by "
                    f"{', '.join(f'{f:.3f}' for f in factors)} (singular values), outside "
                    f"settings.coreg.affine_scale_range [{lo:g}, {hi:g}]: more likely a "
                    "failed registration than growth; verify the PET-on-T1w panel"
                )
            if (factors is not None and max_anisotropy is not None
                    and max(factors) / min(factors) > max_anisotropy):  # fmt: skip
                warnings.append(
                    f"The affine {what} transform stretches one axis: its scale factors "
                    f"{', '.join(f'{f:.3f}' for f in factors)} differ by a ratio of "
                    f"{max(factors) / min(factors):.3f}, above "
                    f"settings.coreg.affine_max_anisotropy ({max_anisotropy:g}); growth scales "
                    "the head about evenly, so verify the PET-on-T1w panel"
                )
    found = None
    if searched:
        found = search_qc(initial_xfm, search_fixed, search_moving, search)
        if found["on_boundary"]:
            warnings.append(
                "The antsAI search that initialised the PET to T1w registration ended on "
                f"its boundary ({'; '.join(found['boundary'])}): the right pose may lie "
                "outside the searched range; verify the PET-on-T1w panel"
            )

    out = os.path.abspath("coreg_qc.json")
    with open(out, "w") as f:
        json.dump(
            {
                "initialisation": initialisation,
                "initial_to_final_translation_mm": float(np.linalg.norm(shift)),
                "initial_to_final_rotation_deg": rotation,
                "max_initial_to_final_deg": None
                if max_rotation_deg is None
                else float(max_rotation_deg),
                "reference_point_ras": centre.tolist(),
                "dice_ct_skull_interior_t1w_mask": dice,
                "ct_skull_interior_ml_t1w": skull_ml,
                "t1w_brain_ml": brain_ml,
                "ct_skull_to_t1w_brain_ratio": ratio,
                "min_ct_dice": None if min_ct_dice is None else float(min_ct_dice),
                "ct_skull_to_brain_volume_ratio": None
                if ct_volume_ratio is None
                else [float(v) for v in ct_volume_ratio],
                "contrast_ratio": c,
                "contrast_min": None if contrast_min is None else float(contrast_min),
                "contrast": contrast,
                "initialisation_search": found,
                "multistart": agreement,
                "initial_pet_to_t1w_ras": initial.tolist(),
                "final_pet_to_t1w_ras": final.tolist(),
                "dof": dof,
                "scale_factors": scales,
                "ct_to_t1w_scale_factors": ct_scales,
                "affine_scale_range": None
                if scale_range is None
                else [float(v) for v in scale_range],
                "affine_max_anisotropy": None
                if max_anisotropy is None
                else float(max_anisotropy),
            },
            f,
            indent=2,
        )
    warnings_json = os.path.abspath("coreg_warnings.json")
    with open(warnings_json, "w") as f:
        json.dump([{"stage": "coregistration", "message": m} for m in warnings], f, indent=2)
    return out, warnings_json


def ct_skull_check(
    ct_skull_t1w: str,
    t1w_brain_mask: str,
    min_ct_dice: float | None = None,
    ct_volume_ratio: list | None = None,
) -> tuple[dict, list[str]]:
    """The two-modality check of a CT to T1w registration (coregistration QC).

    The registration's CT skull interior (:func:`~monkeybiz.workflows.pet.ct.skull_interior`)
    carried onto the T1w grid against the T1w brain mask: their Dice and the ratio of
    their volumes, each checked against its species limit
    (``species.ct_morphology.min_skull_brain_dice``, ``skull_to_brain_volume_ratio``; None
    skips a check). Used by :func:`coreg_qc` and by the anatomical brain-mask clip
    (:func:`~monkeybiz.workflows.anat.brainmask.brain_mask_qc`).

    Returns:
        ``({"dice", "ct_skull_interior_ml", "brain_ml", "ratio"}, [warning messages])``.
    """
    import nibabel as nib

    t1w_mask = nib.load(t1w_brain_mask)
    b = np.asanyarray(t1w_mask.dataobj) > 0
    a = np.asanyarray(nib.load(ct_skull_t1w).dataobj) > 0
    total = int(a.sum() + b.sum())
    dice = 2.0 * float(np.logical_and(a, b).sum()) / total if total else None
    voxel_ml = abs(float(np.linalg.det(t1w_mask.affine[:3, :3]))) / 1000.0
    skull_ml, brain_ml = float(a.sum()) * voxel_ml, float(b.sum()) * voxel_ml
    ratio = skull_ml / brain_ml if brain_ml else None
    warnings = []
    if min_ct_dice is not None and dice is not None and dice < min_ct_dice:
        warnings.append(
            f"The CT skull interior carried onto the T1w overlaps the T1w brain mask "
            f"with Dice {dice:.3f} (minimum {min_ct_dice:g}): the CT to T1w "
            "registration failed, or the CT is not this animal's (a head pose that "
            "differs by tens of degrees between the PET/CT and the MR: --ct-starts "
            "rotated registers from rotated starts too)"
        )
    if ct_volume_ratio is not None and ratio is not None:
        lo, hi = (float(v) for v in ct_volume_ratio)
        if not lo <= ratio <= hi:
            warnings.append(
                f"The CT skull interior ({skull_ml:.1f} mL) is {ratio:.2f} times the "
                f"T1w brain mask ({brain_ml:.1f} mL), outside the species range "
                f"[{lo:g}, {hi:g}]: the CT may belong to another animal (a swapped "
                "file), the skull-interior mask leaked, or the T1w brain mask is wrong"
            )
    check = {"dice": dice, "ct_skull_interior_ml": skull_ml, "brain_ml": brain_ml,
             "ratio": ratio}  # fmt: skip
    return check, warnings


def coreg_registry(
    node: str, forward: str, inverse: str, kind: str = "rigid"
) -> TransformRegistry:
    """``Transform(PETREF -> T1W)`` at ``node.forward`` and its inverse at ``node.inverse``.

    The registration's moving image is the petref and its fixed image the T1w; ``kind``
    is ``rigid`` or ``affine`` (:func:`coreg_kind`).
    """
    moving, fixed = PETREF, T1W
    registry = TransformRegistry()
    registry.add(rigid_transform(moving, fixed, WorkflowOutput(node, forward), kind))
    registry.add(rigid_transform(fixed, moving, WorkflowOutput(node, inverse), kind))
    return registry


def ct_chain_registry(
    petref2ct: WorkflowOutput, ct2t1w: WorkflowOutput, ct2t1w_kind: str = "rigid"
) -> TransformRegistry:
    """The two CT hops as :func:`~monkeybiz.workflows.pet.ct.init_ct_coreg_wf` registers them.

    Used locally (never attached to ``wf.registry``) to compose the CT initialisation
    from files received through an ``inputnode``. PETref to CT is always rigid; CT to
    T1w is ``ct2t1w_kind`` (:func:`coreg_kind`).
    """
    registry = TransformRegistry()
    registry.add(rigid_transform(PETREF, CT, petref2ct))
    registry.add(rigid_transform(CT, T1W, ct2t1w, ct2t1w_kind))
    return registry


def _connect_search(
    wf: pe.Workflow,
    cfg: MonkeybizConfig,
    inputnode: pe.Node,
    registration: pe.Node,
    qc: pe.Node,
    fixed_mask: pe.Node,
    pet_voxel_mm: float,
) -> None:
    """The no-CT start: an ``antsAI`` search of the petref against the T1w, and the
    multi-start agreement check (module docstring)."""
    from monkeybiz.workflows.anat.brainmask import init_search_node, search_settings

    init = cfg.species.normalisation.brain_extraction.initialisation
    lowres = float(init.resolution_mm)
    spacing = (lowres, lowres, lowres)
    t1w_lowres = pe.Node(
        ants.ResampleImageBySpacing(dimension=3, out_spacing=spacing, apply_smoothing=True),
        name="t1w_lowres",
    )
    petref_lowres = pe.Node(
        ants.ResampleImageBySpacing(dimension=3, out_spacing=spacing, apply_smoothing=True),
        name="petref_lowres",
    )
    search_mask = pe.Node(
        niu.Function(
            function=dilate_mask,
            input_names=["in_file", "radius_mm", "out_name"],
            output_names=["out"],
        ),
        name="search_mask",
    )
    search_mask.inputs.radius_mm = float(cfg.settings.coreg.search_mask_dilation_mm)
    search_mask.inputs.out_name = "t1w_brain_mask_search.nii.gz"
    search_mask_lowres = pe.Node(
        ants.ApplyTransforms(
            dimension=3,
            transforms=["identity"],
            interpolation="NearestNeighbor",
            output_image="t1w_brain_mask_search_lowres.nii.gz",
        ),
        name="search_mask_lowres",
    )
    # antsAI: moving = petref, fixed = T1w, as the registration it starts.
    search = init_search_node(cfg, init, name="init_search")
    qc.inputs.search = search_settings(init)
    # fmt: off
    wf.connect([
        (inputnode, t1w_lowres, [("t1w_preproc", "input_image")]),
        (inputnode, petref_lowres, [("petref", "input_image")]),
        (inputnode, search_mask, [("t1w_brain_mask", "in_file")]),
        (search_mask, search_mask_lowres, [("out", "input_image")]),
        (t1w_lowres, search_mask_lowres, [("output_image", "reference_image")]),
        (t1w_lowres, search, [("output_image", "fixed_image")]),
        (petref_lowres, search, [("output_image", "moving_image")]),
        (search_mask_lowres, search, [("output_image", "fixed_image_mask")]),
        (search, registration, [("output_transform", "initial_moving_transform")]),
        (search, qc, [("output_transform", "initial_xfm")]),
        (t1w_lowres, qc, [("output_image", "search_fixed")]),
        (petref_lowres, qc, [("output_image", "search_moving")]),
    ])
    # fmt: on

    co = cfg.settings.coreg
    starts = pe.Node(
        niu.Function(
            function=perturbed_starts,
            input_names=["initial_xfm", "t1w_brain_mask", "shift_mm", "rot_deg"],
            output_names=["starts"],
        ),
        name="multistart_starts",
    )
    starts.inputs.shift_mm = float(co.multistart_shift_mm)
    starts.inputs.rot_deg = float(co.multistart_rot_deg)
    # The same single-threaded rigid registration as the main one, from each start.
    restart = pe.MapNode(
        ants.Registration(
            **registration_parameters(cfg, pet_voxel_mm=pet_voxel_mm),
            output_transform_prefix="petref2t1w_",
        ),
        iterfield=["initial_moving_transform"],
        name="multistart_registration",
        n_procs=RIGID_NUM_THREADS,
    )
    qc.inputs.multistart = {
        "shift_mm": float(co.multistart_shift_mm),
        "rot_deg": float(co.multistart_rot_deg),
        "max_mm": float(pet_voxel_mm),
        "max_deg": float(co.multistart_max_disagreement_deg),
    }
    # fmt: off
    wf.connect([
        (search, starts, [("output_transform", "initial_xfm")]),
        (inputnode, starts, [("t1w_brain_mask", "t1w_brain_mask")]),
        (starts, restart, [("starts", "initial_moving_transform")]),
        (inputnode, restart, [("t1w_preproc", "fixed_image"),
                              ("petref", "moving_image")]),
        (fixed_mask, restart, [("out", "fixed_image_masks")]),
        (restart, qc, [("forward_transforms", "multistart_xfms")]),
    ])
    # fmt: on


def init_pet_coreg_wf(
    cfg: MonkeybizConfig,
    use_ct_init: bool,
    *,
    pet_voxel_mm: float,
    omp_nthreads: int = 1,
    name: str = "pet_coreg_wf",
) -> pe.Workflow:
    """Build the PETref to T1w coregistration (rigid, or affine with ``settings.coreg.dof``).

    Inputs (``inputnode``):
        petref: PET reference image (moving).
        t1w_preproc: Bias-corrected whole-head T1w (fixed).
        t1w_brain_mask: T1w brain mask.
        petref2ct_xfm: ``from-petref_to-ct`` file (``use_ct_init`` only).
        ct2t1w_xfm: ``from-ct_to-T1w`` file (``use_ct_init`` only).
        ct_skull_mask: CT skull-interior mask (``use_ct_init`` only; for the QC Dice).

    Outputs (``outputnode``):
        petref2anat_xfm: ``from-petref_to-T1w_mode-image_xfm.txt``,
            ``Transform(PETREF -> T1W)``.
        anat2petref_xfm: ``from-T1w_to-petref_mode-image_xfm.txt``,
            ``Transform(T1W -> PETREF)``.
        petref_t1w: The petref on the T1w grid (``desc-coreg_petref``, for reports only).
        qc_json: ``coreg_qc.json`` (module docstring).
        warnings_json: ``coreg_warnings.json`` (module docstring).

    Args:
        cfg: Loaded configuration (``settings.coreg``,
            ``species.ct_morphology`` for the CT checks,
            ``species.normalisation.brain_extraction.initialisation`` for the no-CT
            search, ``settings.coreg_contrast_min``).
        use_ct_init: Initialise from the CT chain (decided by the caller: a CT exists,
            ``settings.ct.available`` and no ``--no-ct-init``); otherwise an ``antsAI``
            search (module docstring).
        pet_voxel_mm: Mean PET voxel size from the PET header (:func:`pet_voxel_size_mm`):
            the unit of the smoothing sigmas and the translation limit of the
            multi-start agreement check.
        omp_nthreads: Threads of the report resampling (``petref_t1w``, the CT skull
            interior onto the T1w); the registration and the search are single-threaded.
        name: Workflow name.

    Returns:
        The workflow, with ``wf.registry`` holding the two PETref/T1w transforms.

    Raises:
        ValueError: ``use_ct_init`` with ``settings.ct.available: false``.
    """
    if use_ct_init and not cfg.settings.ct.available:
        raise ValueError("use_ct_init=True but settings.ct.available is false")
    co = cfg.settings.coreg

    from monkeybiz.utils.boilerplate import coreg_desc

    wf = pe.Workflow(name=name)
    wf.__desc__ = coreg_desc(cfg, use_ct_init)
    kind = coreg_kind(cfg)

    inputnode = pe.Node(niu.IdentityInterface(fields=INPUT_FIELDS), name="inputnode")
    outputnode = pe.Node(niu.IdentityInterface(fields=OUTPUT_FIELDS), name="outputnode")

    fixed_mask = pe.Node(
        niu.Function(
            function=dilate_mask,
            input_names=["in_file", "radius_mm", "out_name"],
            output_names=["out"],
        ),
        name="t1w_mask_dilated",
    )
    fixed_mask.inputs.radius_mm = fixed_mask_dilation_mm(cfg)
    fixed_mask.inputs.out_name = "t1w_brain_mask_dilated.nii.gz"

    # antsRegistration: moving = petref, fixed = T1w (so src = PETREF, dst = T1W).
    registration = pe.Node(
        ants.Registration(
            **registration_parameters(cfg, pet_voxel_mm=pet_voxel_mm),
            output_transform_prefix="petref2t1w_",
        ),
        name="registration",
        n_procs=RIGID_NUM_THREADS,
    )
    xfms = pe.Node(
        niu.Function(
            function=linear_xfm_files,
            input_names=["forward_transforms", "forward_name", "inverse_name", "kind"],
            output_names=["forward", "inverse"],
        ),
        name="xfm_files",
    )
    xfms.inputs.forward_name = PETREF2ANAT_XFM
    xfms.inputs.inverse_name = ANAT2PETREF_XFM
    xfms.inputs.kind = kind
    qc = pe.Node(
        niu.Function(
            function=coreg_qc,
            input_names=[
                "final_xfm",
                "initial_xfm",
                "petref",
                "t1w_preproc",
                "t1w_brain_mask",
                "ct_skull_t1w",
                "min_ct_dice",
                "ct_volume_ratio",
                "contrast_min",
                "max_rotation_deg",
                "search_fixed",
                "search_moving",
                "search",
                "multistart_xfms",
                "multistart",
                "code_hash",
                "dof",
                "scale_range",
                "ct2t1w_xfm",
                "max_anisotropy",
            ],
            output_names=["out", "warnings_json"],
        ),
        name="coreg_qc",
    )
    qc.inputs.dof = co.dof
    qc.inputs.scale_range = [float(v) for v in co.affine_scale_range]
    qc.inputs.max_anisotropy = float(co.affine_max_anisotropy)
    qc.inputs.code_hash = helper_source_hash(
        "monkeybiz.workflows.pet.coreg",
        "monkeybiz.workflows.pet.ct",
        "monkeybiz.workflows.anat.brainmask",
        "monkeybiz.transforms.convert",
    )
    qc.inputs.contrast_min = float(cfg.settings.coreg_contrast_min)
    qc.inputs.max_rotation_deg = float(co.max_initial_to_final_deg)

    # fmt: off
    wf.connect([
        (inputnode, fixed_mask, [("t1w_brain_mask", "in_file")]),
        (inputnode, registration, [("t1w_preproc", "fixed_image"),
                                   ("petref", "moving_image")]),
        (fixed_mask, registration, [("out", "fixed_image_masks")]),
        (registration, xfms, [("forward_transforms", "forward_transforms")]),
        (xfms, outputnode, [("forward", "petref2anat_xfm"),
                            ("inverse", "anat2petref_xfm")]),
        (xfms, qc, [("forward", "final_xfm")]),
        (inputnode, qc, [("petref", "petref"),
                         ("t1w_preproc", "t1w_preproc"),
                         ("t1w_brain_mask", "t1w_brain_mask")]),
    ])
    # fmt: on

    if use_ct_init:
        ct_chain = ct_chain_registry(
            WorkflowOutput("inputnode", "petref2ct_xfm"),
            WorkflowOutput("inputnode", "ct2t1w_xfm"),
            kind,
        )
        chain = ct_chain.compose([PETREF, CT, T1W])
        if any(inverse for _, inverse in chain):
            # ComposeMultiTransform's Nipype interface takes no invert flags.
            raise ValueError(f"CT initialisation chain needs an inverse hop: {chain}")
        init_chain = pe.Node(
            niu.IdentityInterface(fields=["transforms", "invert_transform_flags"]),
            name="init_chain",
        )
        connect_chain(wf, chain, init_chain)
        compose_init = pe.Node(
            ants.ComposeMultiTransform(dimension=3, output_transform="petref2t1w_init.txt"),
            name="compose_init",
        )
        # CT skull interior on the T1w grid (coreg QC Dice).
        skull_t1w = pe.Node(
            ants.ApplyTransforms(
                dimension=3,
                interpolation="NearestNeighbor",
                output_image="ct_skull_interior_t1w.nii.gz",
                num_threads=omp_nthreads,
            ),
            name="ct_skull_t1w",
            n_procs=omp_nthreads,
        )
        connect_chain(wf, ct_chain.compose_for_labels([CT, T1W]), skull_t1w)
        # fmt: off
        wf.connect([
            (init_chain, compose_init, [("transforms", "transforms")]),
            (compose_init, registration, [("output_transform", "initial_moving_transform")]),
            (compose_init, qc, [("output_transform", "initial_xfm")]),
            (inputnode, skull_t1w, [("ct_skull_mask", "input_image"),
                                    ("t1w_preproc", "reference_image")]),
            (skull_t1w, qc, [("output_image", "ct_skull_t1w")]),
            (inputnode, qc, [("ct2t1w_xfm", "ct2t1w_xfm")]),
        ])
        # fmt: on
        morph = cfg.species.ct_morphology
        qc.inputs.min_ct_dice = float(morph.min_skull_brain_dice)
        qc.inputs.ct_volume_ratio = [float(v) for v in morph.skull_to_brain_volume_ratio]
        qc.inputs.search_fixed = None
        qc.inputs.search_moving = None
        qc.inputs.search = None
        qc.inputs.multistart_xfms = None
        qc.inputs.multistart = None
    else:
        _connect_search(wf, cfg, inputnode, registration, qc, fixed_mask, pet_voxel_mm)
        qc.inputs.ct_skull_t1w = None
        qc.inputs.min_ct_dice = None
        qc.inputs.ct_volume_ratio = None
        qc.inputs.ct2t1w_xfm = None

    wf.registry = coreg_registry("outputnode", "petref2anat_xfm", "anat2petref_xfm", kind)
    # The same transforms read from the node that writes them (routing through outputnode
    # and back into this workflow would be a cycle in Nipype's node graph).
    internal = coreg_registry("xfm_files", "forward", "inverse", kind)

    petref_t1w = pe.Node(
        ants.ApplyTransforms(
            dimension=3,
            interpolation="LanczosWindowedSinc",
            float=True,
            output_image="desc-coreg_petref.nii.gz",
            num_threads=omp_nthreads,
        ),
        name="petref_t1w",
        n_procs=omp_nthreads,
    )
    wf.connect(inputnode, "petref", petref_t1w, "input_image")
    wf.connect(inputnode, "t1w_preproc", petref_t1w, "reference_image")
    connect_chain(wf, internal.compose([PETREF, T1W]), petref_t1w)
    # fmt: off
    wf.connect([
        (petref_t1w, outputnode, [("output_image", "petref_t1w")]),
        (qc, outputnode, [("out", "qc_json"), ("warnings_json", "warnings_json")]),
    ])
    # fmt: on
    return wf
