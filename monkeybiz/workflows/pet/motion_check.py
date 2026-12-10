"""Head-drift measurement when head motion correction is off (the monkeybiz default).

.. autofunction:: init_motion_check_wf

The animals are anaesthetised, so HMC is off by default and identity transforms are
written (:mod:`monkeybiz.workflows.pet.hmc`). That is an assumption; this stage measures
how far the head drifts without changing anything: nothing is resampled, no transform is
registered and the series written is the same.

Procedure
---------
1. Frames (:func:`check_frames`, at build time): ``settings.motion_check.n_frames``
   frames spread evenly by index from the first frame whose midpoint follows
   ``settings.hmc.start_time_s`` (PETPrep's ``get_start_frame``, as the HMC) to the last
   frame; all of them when there are fewer.
2. Preprocessing (:func:`prepare_frames`): the chosen raw frames and the PET reference are
   smoothed and thresholded as the ANTs HMC engine preprocesses its frames
   (:func:`~monkeybiz.workflows.pet.hmc_ants.smooth_threshold`: Gaussian FWHM
   ``settings.hmc.fwhm_mm``, then voxels below ``settings.hmc.threshold_frac`` of the
   robust range zeroed). The fixed mask is the smoothed reference's support dilated by
   ``settings.hmc.ants.mask_dilation_mm`` (none when null), as the ANTs HMC does.
3. Registration (``register`` MapNode): each frame (moving) to the reference (fixed),
   one rigid ``antsRegistration`` stage with the ANTs HMC engine's pyramid, optimiser and
   sampling (:func:`~monkeybiz.workflows.pet.hmc_ants.ants_hmc_registration_parameters`)
   but ``settings.motion_check.metric`` (MI: the reference, an average over many frames
   and with ``twa-window`` an early one, has a different contrast from single late
   frames), single-threaded
   (:data:`~monkeybiz.workflows.pet.coreg.RIGID_NUM_THREADS`).
4. QC (:func:`motion_check_qc`): per frame the largest displacement of any voxel of the
   brain mask (the T1w brain mask carried onto the PET, ``desc-brain_mask``) under the
   registered transform, translation and rotation combined as framewise displacement
   combines them (:func:`max_displacement_mm`; the reference's intensity centroid alone
   when the mask is empty), the displacement of the brain centroid and the rotation
   angle; their maxima.

QC and warnings
---------------
``qc_json`` (``motion_check.json``, stage ``motion_check_wf`` of ``qc.json``):
``reference`` (``"petref"``) and ``reference_label`` (``"whole scan"`` for ``twa``, for
example ``"0 to 5 min"`` for ``twa-window``, else the strategy),
``metric``, ``fwhm_mm``, ``start_time_s``, ``centre_ras`` and ``centre_source``
(``"brain mask"`` or ``"petref centroid"``), ``frames`` (per checked frame: 0-based
``index``, ``mid_time_s``, ``displacement_mm``, ``translation_mm`` (centroid),
``rotation_deg``), ``max_displacement_mm``, ``max_translation_mm``,
``max_rotation_deg``, ``displacement_threshold_mm``
(``settings.motion_check.max_displacement_mm``, one PET voxel) and
``rotation_threshold_deg`` (``settings.motion_check.max_rotation_deg``),
``warn_threshold_mm`` (``settings.motion_check.warn_displacement_mm``) and ``pattern``
(``"rising"``, ``"step"`` or ``"varying"``, :func:`drift_pattern`). ``warnings_json``:
one entry (stage ``motion_check``) when a maximum is above its threshold, naming only
the exceeded quantity and describing the drift (the outputs are written as usual). Two
tiers: up to ``warn_threshold_mm`` it is an advisory (starts :data:`DRIFT_ADVISORY`;
shown, not counted), above it a counted warning (starts :data:`DRIFT_WARNING`; the late
frames are well off the atlas regions and small-region TACs are affected). The loader
requires ``warn_displacement_mm`` to be at least ``max_displacement_mm``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig
from monkeybiz.utils.metadata import frame_times

INPUT_FIELDS = ["pet_file", "petref", "brain_mask"]
OUTPUT_FIELDS = ["qc_json", "warnings_json"]
#: A step (not a drift): the largest increase between consecutive checked frames is at
#: least this fraction of the largest displacement (:func:`drift_pattern`).
STEP_FRACTION = 0.6
#: The start of the drift message: an advisory (not counted) up to
#: ``settings.motion_check.warn_displacement_mm``, a counted warning above it
#: (:data:`~monkeybiz.reports.core.WARNING_MESSAGES` keys the tier on these words).
DRIFT_ADVISORY = "Head drift measured with HMC off"
DRIFT_WARNING = "Large head drift measured with HMC off"


def check_frames(metadata: Mapping[str, Any], start_time_s: float, n_frames: int) -> list[int]:
    """The 0-based frames the check registers (module docstring, step 1).

    Args:
        metadata: The PET sidecar (``FrameTimesStart``, ``FrameDuration``).
        start_time_s: ``settings.hmc.start_time_s``.
        n_frames: ``settings.motion_check.n_frames``.

    Returns:
        Sorted unique frame indices; empty for a single-frame PET.
    """
    from petprep.workflows.pet.hmc import get_start_frame

    starts, durations, _ = frame_times(metadata)
    total = int(starts.size)
    if total < 2:
        return []
    first = get_start_frame(durations.tolist(), float(start_time_s), starts.tolist())
    picks = np.rint(np.linspace(first, total - 1, max(int(n_frames), 1))).astype(int)
    return sorted({int(i) for i in picks})


def motion_parameters_registration(cfg: MonkeybizConfig) -> dict[str, Any]:
    """``ants.Registration`` inputs of the check: the ANTs HMC stage (pyramid, optimiser,
    sampling) with ``settings.motion_check.metric``."""
    from monkeybiz.workflows.pet.hmc_ants import ants_hmc_registration_parameters

    params = ants_hmc_registration_parameters(cfg)
    params["metric"] = [cfg.settings.motion_check.metric]
    return params


def max_displacement_mm(M: np.ndarray, points: np.ndarray) -> float:
    """Largest distance a point of ``points`` (``(n, 3)``, world mm) moves under the 4x4
    point map ``M``: translation and rotation combined."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    moved = pts @ np.asarray(M)[:3, :3].T + np.asarray(M)[:3, 3]
    return float(np.linalg.norm(moved - pts, axis=1).max())


def drift_pattern(displacements: list, step_fraction: float = STEP_FRACTION) -> tuple:
    """How the displacement evolves over the checked frames.

    Returns:
        ``("step", i)`` when the largest increase between consecutive checked frames
        (from position ``i`` to ``i + 1``) is at least ``step_fraction`` of the largest
        displacement, else ``("rising", None)`` when the last frame is displaced at
        least as far as the first, else ``("varying", None)``.
    """
    d = [float(v) for v in displacements]
    if len(d) >= 2 and max(d) > 0:
        jumps = np.diff(d)
        i = int(np.argmax(jumps))
        if jumps[i] >= step_fraction * max(d):
            return "step", i
    return ("rising", None) if len(d) < 2 or d[-1] >= d[0] else ("varying", None)


def _degrees(value: float) -> str:
    return f"{value:g} degree" + ("" if value == 1 else "s")


# Re-executed by Nipype from its source: builtin annotations only, imports in the body.
def prepare_frames(
    pet_file: str,
    petref: str,
    frames: list,
    fwhm_mm: float,
    threshold_frac: float,
    mask_dilation_mm: float | None = None,
) -> tuple:
    """Smooth and threshold the chosen frames and the reference (Function node).

    Returns:
        ``(moving, fixed, fixed_mask)``: one file per frame, the preprocessed reference
        and its dilated support (None without ``mask_dilation_mm``).
    """
    import os

    import nibabel as nib
    import numpy as np
    from scipy import ndimage

    from monkeybiz.workflows.pet.hmc_ants import smooth_threshold

    def write(data, like, name):
        out = os.path.abspath(name)
        img = nib.Nifti1Image(np.asarray(data, dtype=np.float32), like.affine)
        img.set_sform(like.affine, code=1)
        img.set_qform(like.affine, code=1)
        img.to_filename(out)
        return out

    pet = nib.load(pet_file)
    ref = nib.load(petref)
    zooms = ref.header.get_zooms()[:3]
    ref_data = np.asanyarray(ref.dataobj).astype(np.float64).reshape(ref.shape[:3])
    fixed_data = smooth_threshold(ref_data, zooms, fwhm_mm, threshold_frac)
    fixed = write(fixed_data, ref, "petref_smooth_thresh.nii.gz")
    mask = None
    if mask_dilation_mm is not None:
        support = fixed_data > 0
        if mask_dilation_mm > 0 and support.any():
            support = ndimage.distance_transform_edt(~support, sampling=zooms) <= mask_dilation_mm
        mask = write(support.astype(np.uint8), ref, "petref_mask.nii.gz")
    moving = []
    frame_zooms = pet.header.get_zooms()[:3]
    for i in frames:
        data = np.asanyarray(pet.dataobj[..., int(i)]).astype(np.float64)
        pre = smooth_threshold(data, frame_zooms, fwhm_mm, threshold_frac)
        moving.append(write(pre, pet, f"frame_{int(i):04d}_smooth_thresh.nii.gz"))
    return moving, fixed, mask


# Re-executed by Nipype from its source: builtin annotations only, imports in the body.
def motion_check_qc(
    forward_transforms: list,
    frames: list,
    mid_times_s: list,
    petref: str,
    brain_mask: str | None,
    displacement_threshold_mm: float,
    rotation_threshold_deg: float,
    settings: dict,
    reference_label: str = "PET reference",
    warn_displacement_mm: float | None = None,
) -> tuple:
    """Write ``motion_check.json`` and its warning (module docstring; Function node).

    ``forward_transforms`` holds, per checked frame, the registration's forward transform
    (frame moving, reference fixed): its ITK point map goes from the reference grid to
    the frame, so a head that moved by ``M`` gives ``M`` (identity without motion).
    ``warn_displacement_mm`` is ``settings.motion_check.warn_displacement_mm``; None
    keeps every drift an advisory.
    """
    import json
    import os

    import nibabel as nib
    import numpy as np

    from monkeybiz.transforms.convert import itk_affine_to_matrix, lps_to_ras, transform_points
    from monkeybiz.workflows.pet.coreg import centre_of_mass_ras, rotation_angle_deg
    from monkeybiz.workflows.pet.ct import mask_centroid_ras
    from monkeybiz.workflows.pet.motion_check import (
        DRIFT_ADVISORY,
        DRIFT_WARNING,
        _degrees,
        drift_pattern,
        max_displacement_mm,
    )

    centre, source, points = None, "petref centroid", None
    if brain_mask:
        img = nib.load(brain_mask)
        inside = np.asanyarray(img.dataobj) > 0
        centre = mask_centroid_ras(inside, img.affine)
        if centre is not None:
            ijk = np.argwhere(inside)
            points = ijk @ img.affine[:3, :3].T + img.affine[:3, 3]
            source = "brain mask"
    if centre is None:
        centre = centre_of_mass_ras(petref)
    if points is None:
        points = centre[None, :]
    rows = []
    for index, mid, files in zip(frames, mid_times_s, forward_transforms, strict=True):
        path = files[0] if isinstance(files, list | tuple) else files
        M = lps_to_ras(itk_affine_to_matrix(path))  # reference world -> frame world
        rows.append({
            "index": int(index), "mid_time_s": float(mid),
            "displacement_mm": max_displacement_mm(M, points),
            "translation_mm": float(np.linalg.norm(transform_points(M, centre) - centre)),
            "rotation_deg": rotation_angle_deg(M),
        })  # fmt: skip
    max_mm = max((r["displacement_mm"] for r in rows), default=None)
    max_deg = max((r["rotation_deg"] for r in rows), default=None)
    pattern, step = drift_pattern([r["displacement_mm"] for r in rows])
    warnings = []
    warn_mm = None if warn_displacement_mm is None else float(warn_displacement_mm)
    over_mm = rows and max_mm > displacement_threshold_mm
    over_deg = rows and max_deg > rotation_threshold_deg
    large = bool(over_mm) and warn_mm is not None and max_mm > warn_mm
    if over_mm or over_deg:
        worst_mm = max(rows, key=lambda r: r["displacement_mm"])
        worst_deg = max(rows, key=lambda r: r["rotation_deg"])
        parts = []
        if over_mm:
            parts.append(f"the brain is displaced up to {max_mm:.1f} mm (frame "
                         f"{worst_mm['index'] + 1}, {worst_mm['mid_time_s'] / 60:.0f} min)")
        if over_deg:
            parts.append(f"{'rotated' if over_mm else 'the head is rotated'} up to "
                         f"{max_deg:.1f} degrees (frame {worst_deg['index'] + 1}, "
                         f"{worst_deg['mid_time_s'] / 60:.0f} min)")  # fmt: skip
        if pattern == "step":
            a, b = rows[step]["index"] + 1, rows[step + 1]["index"] + 1
            how = f"a step between frames {a} and {b}"
        else:
            how = "rising over the scan" if pattern == "rising" else "varying over the scan"
        limits = []
        if over_mm:
            limits.append(f"{displacement_threshold_mm:g} mm, "
                          "settings.motion_check.max_displacement_mm, one PET voxel")
        if over_deg:
            limits.append(f"{_degrees(rotation_threshold_deg)}, "
                          "settings.motion_check.max_rotation_deg")
        head = f"{DRIFT_WARNING if large else DRIFT_ADVISORY}: {' and '.join(parts)} from "
        if large:
            tail = (f"; more than {warn_mm:g} mm "
                    "(settings.motion_check.warn_displacement_mm): late frames are "
                    "misaligned with the atlas regions by more than a PET voxel and the "
                    "TACs of small regions are affected. Part may be the contrast "
                    "difference between the reference and late frames. Check the "
                    "PET-on-T1w overlay of late frames and rerun with --hmc before "
                    "modelling small regions")  # fmt: skip
        else:
            tail = ("; above one PET voxel late frames are blurred against the atlas "
                    "regions. Part may be the contrast difference between the reference "
                    "and late frames. The outputs are written as usual; consider --hmc if "
                    "small regions matter")
        warnings.append(f"{head}the PET reference ({reference_label}), {how} (limit "
                        f"{'; '.join(limits)}){tail}")  # fmt: skip
    qc = {
        **settings,
        "reference": "petref",
        "reference_label": reference_label,
        "centre_ras": [float(v) for v in centre],
        "centre_source": source,
        "frames": rows,
        "max_displacement_mm": max_mm,
        "max_translation_mm": max((r["translation_mm"] for r in rows), default=None),
        "max_rotation_deg": max_deg,
        "displacement_threshold_mm": float(displacement_threshold_mm),
        "rotation_threshold_deg": float(rotation_threshold_deg),
        "warn_threshold_mm": warn_mm,
        "pattern": pattern,
    }
    qc_json = os.path.abspath("motion_check.json")
    with open(qc_json, "w") as f:
        json.dump(qc, f, indent=2)
    warnings_json = os.path.abspath("motion_check_warnings.json")
    with open(warnings_json, "w") as f:
        json.dump([{"stage": "motion_check", "message": m} for m in warnings], f, indent=2)
    return qc_json, warnings_json


def init_motion_check_wf(
    cfg: MonkeybizConfig,
    *,
    metadata: Mapping[str, Any],
    pet_file: str | Path | None = None,
    mem_gb: float | None = None,
    name: str = "motion_check_wf",
) -> pe.Workflow:
    """Build the head-motion check (module docstring). Call only when HMC is off.

    Inputs (``inputnode``):
        pet_file: The raw 4D PET.
        petref: The PET reference (``petref_wf``).
        brain_mask: The T1w brain mask on the petref grid (``desc-brain_mask``).

    Outputs (``outputnode``): ``qc_json`` and ``warnings_json`` (module docstring).

    Args:
        cfg: Loaded configuration (``settings.motion_check``, ``settings.hmc``,
            ``settings.petref`` for the reference's name).
        metadata: The PET sidecar (frame timing).
        pet_file: The raw PET, set as ``inputnode.pet_file`` when given.
        mem_gb: Memory of the frame preparation node (it reads single frames).
        name: Workflow name.

    Raises:
        ValueError: A single-frame PET (nothing to check).
    """
    from monkeybiz.workflows.pet.coreg import RIGID_NUM_THREADS
    from monkeybiz.workflows.pet.petref import petref_plan

    hmc, mc = cfg.settings.hmc, cfg.settings.motion_check
    frames = check_frames(metadata, hmc.start_time_s, mc.n_frames)
    if not frames:
        raise ValueError("motion check needs a PET with at least two frames")
    starts, durations, _ = frame_times(metadata)
    mids = [float(starts[i] + durations[i] / 2) for i in frames]

    wf = pe.Workflow(name=name)
    from monkeybiz.utils.boilerplate import hmc_off_desc

    wf.__desc__ = hmc_off_desc(cfg, len(frames))
    inputnode = pe.Node(niu.IdentityInterface(fields=INPUT_FIELDS), name="inputnode")
    if pet_file is not None:
        inputnode.inputs.pet_file = str(pet_file)
    outputnode = pe.Node(niu.IdentityInterface(fields=OUTPUT_FIELDS), name="outputnode")

    prepare = pe.Node(
        niu.Function(
            function=prepare_frames,
            input_names=["pet_file", "petref", "frames", "fwhm_mm", "threshold_frac",
                         "mask_dilation_mm"],
            output_names=["moving", "fixed", "fixed_mask"],
        ),
        name="prepare_frames",
    )  # fmt: skip
    if mem_gb is not None:
        prepare._mem_gb = float(mem_gb)
    prepare.inputs.frames = frames
    prepare.inputs.fwhm_mm = float(hmc.fwhm_mm)
    prepare.inputs.threshold_frac = float(hmc.threshold_frac)
    dilation = hmc.ants.mask_dilation_mm
    prepare.inputs.mask_dilation_mm = None if dilation is None else float(dilation)

    register = pe.MapNode(
        ants.Registration(**motion_parameters_registration(cfg),
                          output_transform_prefix="frame2petref_"),
        iterfield=["moving_image"],
        name="register",
        n_procs=RIGID_NUM_THREADS,
    )  # fmt: skip
    qc = pe.Node(
        niu.Function(
            function=motion_check_qc,
            input_names=["forward_transforms", "frames", "mid_times_s", "petref",
                         "brain_mask", "displacement_threshold_mm", "rotation_threshold_deg",
                         "settings", "reference_label", "warn_displacement_mm"],
            output_names=["qc_json", "warnings_json"],
        ),
        name="motion_check_qc",
    )  # fmt: skip
    qc.inputs.frames = frames
    qc.inputs.mid_times_s = mids
    qc.inputs.displacement_threshold_mm = float(mc.max_displacement_mm)
    qc.inputs.rotation_threshold_deg = float(mc.max_rotation_deg)
    qc.inputs.warn_displacement_mm = float(mc.warn_displacement_mm)
    plan = petref_plan(cfg, False, metadata)
    window = plan["window_min"]
    used = plan["strategy_used"]
    qc.inputs.reference_label = (f"{window[0]:g} to {window[1]:g} min" if window
                                 else "whole scan" if used == "twa" else used)  # fmt: skip
    qc.inputs.settings = {
        "metric": mc.metric,
        "fwhm_mm": float(hmc.fwhm_mm),
        "start_time_s": float(hmc.start_time_s),
        "n_frames_requested": int(mc.n_frames),
    }
    # fmt: off
    wf.connect([
        (inputnode, prepare, [("pet_file", "pet_file"), ("petref", "petref")]),
        (prepare, register, [("moving", "moving_image"), ("fixed", "fixed_image")]),
        (register, qc, [("forward_transforms", "forward_transforms")]),
        (inputnode, qc, [("petref", "petref"), ("brain_mask", "brain_mask")]),
        (qc, outputnode, [("qc_json", "qc_json"), ("warnings_json", "warnings_json")]),
    ])
    # fmt: on
    if dilation is not None:
        wf.connect(prepare, "fixed_mask", register, "fixed_image_masks")
    return wf
