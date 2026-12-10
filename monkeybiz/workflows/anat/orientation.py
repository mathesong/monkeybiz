"""Header-independent check of the T1w orientation labels, before brain extraction.

.. autofunction:: check_t1w_orientation

Why
---
A T1w whose header labels the anatomical axes wrongly (a wrong subject position entered
at the scanner console: an animal lying sphinx-like in a scanner told it is head first
supine gives header +z anterior and header +y inferior) is 90 degrees away from the
template. The brain extraction's head-pose search covers about +-18 degrees (it reaches
about +-33) and cannot recover that: such images give brain masks far outside the
plausible range. Widening the search does not help either (with +-90 degrees it still
fails on such images and can break a good one). So the labels are checked first.

How
---
Both the T1w and the template head (``species.template.t1w``, the fixed image of the
brain extraction) are resampled to ``species.orientation_check.resolution_mm`` with
smoothing. The T1w is then rotated about its intensity centre of mass by each of the 24
proper axis rotations (:func:`proper_axis_rotations`; never the 24 improper ones, a
mirror: a mislabelled subject position is always a proper rotation, and left and right
cannot be told apart on near-symmetric anatomy). With the head-cap start
(``species.normalisation.brain_extraction.initialisation.start``, the default) each rotated
copy is then cut to a sphere of ``crop_radius_mm`` around its head cap, the top
``head_cap_depth_mm`` of the head mask along the superior axis of that start's own world
(:mod:`monkeybiz.workflows.anat.headcap`), so that a face and neck in the field of view do
not draw the centre-of-mass start below the brain. Each start is cut around its own head
cap, not around the header's: before the check the header's superior axis may be the
animal's anterior or posterior, and a single cut along it would centre every start on the
face for exactly the images the check exists for (the identity start is cut around the
head cap of the header world, as the brain extraction's search copy is without a pose
start). A short rigid Mattes-MI
registration to the template runs from each start (:func:`registration_command`: one
level per entry of ``species.orientation_check.iterations``, a centre-of-mass start,
single-threaded, the starts in parallel over ``--omp-nthreads``). Each final pose (template
world to the T1w header world) is snapped to the nearest of the 24 rotations
(:func:`nearest_axis_rotation`): the rotation ``Q`` for which ``Q @ header world`` is the
true world, up to the head tilt that the brain extraction's search then handles. The
registration's own MI is computed on that start's crop, a different image for each start,
so the starts are ranked by another score instead: the whole low-resolution T1w in the
start's pose, carried into the template domain through its final pose and counted as 0
outside its field of view, scored by the Mattes MI over every template voxel
(:func:`~monkeybiz.workflows.anat.posescore.full_domain_similarity`, the bins of
``species.normalisation.registration.mi_bins``). The start with the best (lowest) score
decides ``Q``; the ``margin`` is the score difference to the best start whose pose snaps
to another rotation. A start without a score (the scoring failed, or not finite) ranks
last, and when that best start of another rotation has none, there is no margin and the
check is ``ambiguous``; only when no start has a score does the registration MI rank them
(``ranking`` in the QC).

Decision (``decision`` in the QC):

* ``header``: ``Q`` is the identity; nothing changes.
* ``rotated``: ``Q`` is not the identity and the margin is at least
  ``species.orientation_check.min_margin``: the header (qform and sform, ``Q @ affine``)
  is rewritten once into a working-directory copy (:func:`rewrite_header`; the data
  bytes are copied unchanged, the raw file is never modified), which N4, the brain
  extraction, the CT clip and every T1w-space output use, so the CT and PET
  coregistration and all T1w-space derivatives agree. A warning (stage
  :data:`ORIENTATION_STAGE`) names the rotation every time.
* ``ambiguous``: the margin is below ``min_margin``, or the best start of another rotation
  could not be scored: the header is kept and a warning is written.
* ``failed``: no registration gave a metric value: the header is kept and a warning is
  written.

The check is an option: ``settings.t1w_orientation`` (``--t1w-orientation``) ``header``,
the default, skips it (decision ``not checked``); ``auto`` runs it, for data whose
headers may be wrong (it costs about 15 s per subject).

QC (``orientation_check`` of ``brainmask_qc.json``, :func:`check_t1w_orientation`) and the
``T1wOrientation`` field of every anatomical sidecar (:func:`sidecar_meta`) record the
decision, the rotation and the margin.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

# check_t1w_orientation (a Function node) calls it through this module
from monkeybiz.workflows.anat.posescore import full_domain_similarity  # noqa: F401

#: Warning stage of the orientation check.
ORIENTATION_STAGE = "orientation"
#: ``settings.t1w_orientation`` values.
MODES = ("auto", "header")
#: Names of the RAS world axis directions, for the warning text.
_AXIS_NAMES = (("right", "left"), ("anterior", "posterior"), ("superior", "inferior"))
_AXIS_LINES = ("left-right", "posterior-anterior", "inferior-superior")


def proper_axis_rotations() -> list[np.ndarray]:
    """The 24 proper rotations that map the coordinate axes onto coordinate axes.

    Signed permutation matrices with determinant +1, the identity first.
    """
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            R = np.zeros((3, 3))
            for row, (col, sign) in enumerate(zip(perm, signs, strict=True)):
                R[row, col] = sign
            if np.isclose(np.linalg.det(R), 1.0):
                out.append(R)
    return out


def rotation_part(M: np.ndarray) -> np.ndarray:
    """The rotation of the polar decomposition of the 3x3 part of ``M``."""
    U, _, Vt = np.linalg.svd(np.asarray(M, dtype=float)[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:  # never for a rigid registration result
        U[:, -1] *= -1
        R = U @ Vt
    return R


def angle_deg(R: np.ndarray) -> float:
    """Rotation angle (degrees) of a 3x3 rotation matrix."""
    cos = (np.trace(np.asarray(R, dtype=float)[:3, :3]) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def nearest_axis_rotation(R: np.ndarray) -> tuple[np.ndarray, float]:
    """The axis rotation (:func:`proper_axis_rotations`) nearest to the rotation ``R``.

    Returns:
        ``(Q, residual_deg)``: the nearest axis rotation and the angle between it and ``R``.
    """
    R = rotation_part(R)
    best = max(proper_axis_rotations(), key=lambda Q: float(np.trace(Q.T @ R)))
    return best, angle_deg(best.T @ R)


def describe_rotation(Q: np.ndarray) -> str:
    """Readable text for a header correction ``Q`` (``true world = Q @ header world``).

    For example ``"header +x is right, +y is inferior, +z is anterior"``.
    """
    Q = np.rint(np.asarray(Q, dtype=float)).astype(int)
    parts = []
    for col, name in enumerate("xyz"):
        row = int(np.flatnonzero(Q[:, col])[0])
        direction = _AXIS_NAMES[row][0 if Q[row, col] > 0 else 1]
        parts.append(f"+{name} is {direction}")
    return "header " + ", ".join(parts)


def rotation_axis_text(Q: np.ndarray) -> str:
    """Angle and axis of a rotation (right-handed, RAS world), for example
    ``"-90 degrees about the x (left-right) axis"``."""
    Q = np.asarray(Q, dtype=float)
    angle = angle_deg(Q)
    if angle < 1e-6:
        return "identity"
    w, v = np.linalg.eig(Q)
    axis = np.real(v[:, int(np.argmin(np.abs(w - 1.0)))])
    if angle < 179.9:  # the sign of the axis is fixed by the antisymmetric part
        anti = np.array([Q[2, 1] - Q[1, 2], Q[0, 2] - Q[2, 0], Q[1, 0] - Q[0, 1]])
        if float(anti @ axis) < 0:
            axis = -axis
    axis = axis / np.abs(axis).max()
    named = [i for i, a in enumerate(axis) if abs(a) > 1e-6]
    if len(named) == 1:
        i = named[0]
        signed = angle if axis[i] > 0 or angle >= 179.9 else -angle
        return f"{signed:.0f} degrees about the {'xyz'[i]} ({_AXIS_LINES[i]}) axis"
    vec = ", ".join(f"{a:g}" for a in np.round(axis, 3))
    return f"{angle:.0f} degrees about the axis ({vec})"


def rewrite_header(in_file: str, rotation: np.ndarray, out_file: str) -> str:
    """Copy ``in_file`` to ``out_file`` with ``rotation @ affine`` in qform and sform.

    The rotation is about the world origin and applied to each coded transform (qform
    and sform keep their codes; an image with neither gets both, code 1, from its
    best affine). Only the header block changes: the extension and data bytes are
    copied unchanged, so the data, its type and its scaling stay those of the raw file.
    """
    import gzip
    import io

    import nibabel as nib

    img = nib.load(in_file)
    opener = gzip.open if str(in_file).endswith(".gz") else open
    with opener(in_file, "rb") as f:
        raw = f.read()
    # The header as stored (nibabel's image header no longer holds the data scaling).
    hdr = type(img.header).from_fileobj(io.BytesIO(raw))
    R4 = np.eye(4)
    R4[:3, :3] = np.asarray(rotation, dtype=float)
    qform, qcode = hdr.get_qform(coded=True)
    sform, scode = hdr.get_sform(coded=True)
    if not qcode and not scode:
        qform = sform = img.affine
        qcode = scode = 1
    if qcode:
        hdr.set_qform(R4 @ qform, code=int(qcode))
    if scode:
        hdr.set_sform(R4 @ sform, code=int(scode))
    block = hdr.binaryblock
    writer = gzip.open if str(out_file).endswith(".gz") else open
    with writer(out_file, "wb") as f:
        f.write(block + raw[len(block):])
    return str(Path(out_file).resolve())


def registration_command(
    fixed: str,
    moving: str,
    prefix: str,
    *,
    iterations: list,
    shrink_factors: list,
    smoothing_sigmas_vox: list,
    gradient_step: float,
    mi_bins: int,
    convergence_threshold: float,
    convergence_window: int,
) -> list[str]:
    """The ``antsRegistration`` command of one start (centre-of-mass start, rigid MI)."""
    levels = (len(iterations), len(shrink_factors), len(smoothing_sigmas_vox))
    if len(set(levels)) != 1:
        raise ValueError(
            "species.orientation_check: iterations, shrink_factors and smoothing_sigmas_vox "
            f"need one entry per level, got {iterations}, {shrink_factors}, "
            f"{smoothing_sigmas_vox}"
        )
    return [
        "antsRegistration", "-d", "3", "--float", "1",
        "-r", f"[{fixed},{moving},1]",
        "-m", f"Mattes[{fixed},{moving},1,{int(mi_bins)},None]",
        "-t", f"Rigid[{float(gradient_step):g}]",
        "-c", f"[{'x'.join(str(int(n)) for n in iterations)},"
              f"{float(convergence_threshold):g},{int(convergence_window)}]",
        "-f", "x".join(str(int(s)) for s in shrink_factors),
        "-s", "x".join(f"{float(s):g}" for s in smoothing_sigmas_vox) + "vox",
        "-o", prefix, "-v", "1",
    ]  # fmt: skip


def register_start(
    fixed: str, moving: str, prefix: str, env: dict, params: dict
) -> tuple[float, str | None]:
    """Run one start's registration (:func:`registration_command` with ``params``).

    Returns:
        ``(mi, xfm)``: the final metric value (:func:`final_metric`) and the transform
        file, or ``(nan, None)`` when the registration failed.
    """
    import os
    import subprocess

    from monkeybiz.workflows.anat import orientation as om

    cmd = om.registration_command(fixed, moving, prefix, **params)
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    xfm = prefix + "0GenericAffine.mat"
    if result.returncode != 0 or not os.path.exists(xfm):
        return float("nan"), None
    return om.final_metric(result.stdout), xfm


def rank_key(record: dict, key: str) -> tuple[bool, float]:
    """Sort key of a start record by ``record[key]``, lowest first, None last."""
    value = record.get(key)
    return (value is None, 0.0 if value is None else float(value))


def final_metric(stdout: str) -> float:
    """The metric value of the last iteration in ``antsRegistration -v 1`` output (NaN if
    there is none)."""
    values = [
        line.split(",")[2]
        for line in stdout.splitlines()
        if "DIAGNOSTIC," in line and "Iteration" not in line
    ]
    try:
        return float(values[-1])
    except (IndexError, ValueError):
        return float("nan")


def _lowres(in_file: str, out_file: str, mm: float, env: dict) -> str:
    """A float copy of ``in_file`` (3D) resampled to ``mm`` with smoothing."""
    import subprocess

    import nibabel as nib

    img = nib.load(in_file)
    data = np.asanyarray(img.dataobj, dtype=np.float32)
    data = data.reshape(data.shape[:3])
    copy = nib.Nifti1Image(data, img.affine)
    copy.set_qform(img.affine, code=1)
    copy.set_sform(img.affine, code=1)
    copy.to_filename(out_file)
    subprocess.run(
        ["ResampleImageBySpacing", "3", out_file, out_file, *[f"{mm:g}"] * 3, "1"],
        check=True, capture_output=True, env=env,
    )  # fmt: skip
    return out_file


def _centre_of_mass(path: str) -> np.ndarray:
    """World (RAS) intensity centre of mass of the positive voxels."""
    import nibabel as nib
    from scipy import ndimage

    img = nib.load(path)
    data = np.asanyarray(img.dataobj).astype(np.float64)
    ijk = np.asarray(ndimage.center_of_mass(np.where(data > 0, data, 0.0)))
    return img.affine[:3, :3] @ ijk + img.affine[:3, 3]


def sidecar_meta(qc: dict) -> dict:
    """``T1wOrientation`` of the anatomical sidecars, from an orientation QC record."""
    return {
        "T1wOrientation": {
            "Check": qc.get("mode"),
            "Decision": qc.get("decision"),
            "AppliedRotation": qc.get("rotation") if qc.get("applied") else None,
            "Margin": qc.get("margin"),
        }
    }


def check_t1w_orientation(
    t1w: str,
    template: str,
    mode: str,
    resolution_mm: float,
    iterations: list,
    shrink_factors: list,
    smoothing_sigmas_vox: list,
    gradient_step: float,
    mi_bins: int,
    convergence_threshold: float,
    convergence_window: int,
    min_margin: float,
    num_threads: int = 1,
    code_hash: str | None = None,
    start: str = "centre_of_mass",
    head_cap_depth_mm: float | None = None,
    crop_radius_mm: float | None = None,
) -> tuple[str, dict, str, dict]:
    """Check the T1w orientation labels against the template (module docstring).

    Function node. ``code_hash`` is unused (it reruns the node when this module changes).
    ``start`` ``"head_cap"`` cuts each start image to a sphere of ``crop_radius_mm`` around
    the head cap (top ``head_cap_depth_mm`` of the head mask) of that start's own world
    (:mod:`monkeybiz.workflows.anat.headcap`); ``"centre_of_mass"`` leaves them whole.

    Returns:
        ``(t1w_out, qc, warnings_json, meta)``: the T1w every later step uses (the raw
        path, or the working-directory copy with the corrected header), the QC record
        (``mode``, ``decision``, ``applied``, ``rotation`` (3x3, ``true = Q @ header``),
        ``rotation_deg``, ``rotation_text``, ``description``, ``pose_rotation`` (the
        rotation of the best final pose, template world to header world, which starts
        the brain extraction's head-pose search), ``pose_angle_deg`` (best
        final pose from the header), ``residual_deg`` (from the snapped rotation),
        ``best_mi``, ``second_mi``, ``second_rotation``, ``margin`` (null when every
        start snapped to one rotation, or when the best start of another rotation has no
        full-domain score, which is ``ambiguous``), ``ranking`` (``"full_domain_mi"``,
        ``"registration_mi"`` when no start has a full-domain score, null when the check
        failed; ``best_mi``, ``second_mi`` and ``margin`` are in that score),
        ``min_margin``,
        ``resolution_mm``, ``seconds`` and ``starts``, one entry per start, with ``mi``
        (the registration's final MI), ``full_domain_mi`` (the module docstring; null
        when it failed) and ``crop_centre_ras``, the crop centre in the T1w header world
        or null without a crop), the path of the warnings list (stage
        :data:`ORIENTATION_STAGE`) and the sidecar fields (:func:`sidecar_meta`).
    """
    import json
    import os
    import time
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    import nibabel as nib
    import numpy as np

    from monkeybiz.transforms.convert import itk_affine_to_matrix, lps_to_ras
    from monkeybiz.workflows.anat import orientation as om
    from monkeybiz.workflows.anat.headcap import START_MODES, crop_sphere, head_cap_centre
    from monkeybiz.workflows.pet.coreg import SINGLE_THREAD_ENV

    if mode not in om.MODES:
        raise ValueError(f"settings.t1w_orientation must be one of {om.MODES}, got {mode!r}")
    if start not in START_MODES:
        raise ValueError(f"the orientation check start must be one of {START_MODES}, "
                         f"got {start!r}")  # fmt: skip
    if start == "head_cap" and (head_cap_depth_mm is None or crop_radius_mm is None):
        raise ValueError("the head-cap start needs head_cap_depth_mm and crop_radius_mm")
    name = Path(t1w).name
    warnings: list[dict] = []
    qc: dict = {"mode": mode, "t1w": name, "min_margin": float(min_margin),
                "resolution_mm": float(resolution_mm)}  # fmt: skip
    out = t1w
    if mode == "header":
        qc.update(decision="not checked", applied=False, rotation=None, margin=None)
    else:
        env = {**os.environ, **SINGLE_THREAD_ENV}
        start_time = time.time()
        work = os.path.abspath("orientation_starts")
        os.makedirs(work, exist_ok=True)
        fixed = om._lowres(template, os.path.join(work, "template.nii.gz"), resolution_mm, env)
        moving = om._lowres(t1w, os.path.join(work, "t1w.nii.gz"), resolution_mm, env)
        small = nib.load(moving)
        small_data = np.asanyarray(small.dataobj)
        centre = om._centre_of_mass(moving)
        rotations = om.proper_axis_rotations()
        starts, wholes, crop_centres = [], [], []
        for k, R in enumerate(rotations):
            S = np.eye(4)
            S[:3, :3] = R
            S[:3, 3] = centre - R @ centre  # about the centre of mass
            path = os.path.join(work, f"start{k:02d}.nii.gz")
            # the uncropped copy in this start's pose, for the full-domain score
            whole = os.path.join(work, f"start{k:02d}_whole.nii.gz")
            data, crop_centre = small_data, None
            if start == "head_cap":
                # the head cap of this start's world: before the check, the header's
                # superior axis may be the animal's anterior or posterior
                cap = head_cap_centre(small_data, S @ small.affine, float(head_cap_depth_mm))
                if cap is not None:
                    data = crop_sphere(small_data, S @ small.affine, cap, float(crop_radius_mm))
                    back = np.linalg.inv(S)  # start world -> T1w header world
                    crop_centre = [float(v) for v in back[:3, :3] @ cap + back[:3, 3]]
            copies = [(data, path)]
            if data is small_data:
                whole = path  # no crop: the start copy is already whole
            else:
                copies.append((small_data, whole))
            for image, out_file in copies:
                img = nib.Nifti1Image(image, S @ small.affine)
                img.set_qform(S @ small.affine, code=1)
                img.set_sform(S @ small.affine, code=1)
                img.to_filename(out_file)
            starts.append((S, path, os.path.join(work, f"start{k:02d}_")))
            wholes.append(whole)
            crop_centres.append(crop_centre)
        params = dict(iterations=iterations, shrink_factors=shrink_factors,
                      smoothing_sigmas_vox=smoothing_sigmas_vox, gradient_step=gradient_step,
                      mi_bins=mi_bins, convergence_threshold=convergence_threshold,
                      convergence_window=convergence_window)  # fmt: skip
        with ThreadPoolExecutor(max(1, int(num_threads))) as pool:
            results = list(pool.map(
                lambda st: om.register_start(fixed, st[1], st[2], env, params), starts))
        records = []
        for k, ((S, _, _), (mi, xfm)) in enumerate(zip(starts, results, strict=True)):
            record = {"start": rotations[k].astype(int).tolist(), "mi": None,
                      "full_domain_mi": None, "snapped": None, "pose_angle_deg": None,
                      "residual_deg": None, "pose_rotation": None,
                      "crop_centre_ras": crop_centres[k]}  # fmt: skip
            if xfm is not None and np.isfinite(mi):
                # template world -> T1w header world: undo the start rotation after the
                # registration's map (template world -> rotated T1w world)
                pose = np.linalg.inv(S) @ lps_to_ras(itk_affine_to_matrix(xfm))
                rot = om.rotation_part(pose)
                Q, residual = om.nearest_axis_rotation(rot.T)
                record.update(mi=float(mi), snapped=Q.astype(int).tolist(),
                              pose_angle_deg=om.angle_deg(rot), residual_deg=residual,
                              pose_rotation=rot.tolist())  # fmt: skip
                # the whole image in this start's pose, carried into the template domain
                # through the final pose (one at a time: nipype changes directory)
                score = om.full_domain_similarity(
                    fixed, wholes[k], [xfm], work, f"start{k:02d}_full_domain.nii.gz",
                    mi_bins=int(mi_bins))  # fmt: skip
                if score is not None and np.isfinite(score):  # NaN ranks and saves as None
                    record["full_domain_mi"] = float(score)
            records.append(record)
        qc["seconds"] = round(time.time() - start_time, 1)
        qc["starts"] = records
        valid = [r for r in records if r["mi"] is not None]
        # every start's score is of the same image, the whole T1w: rank by it; only
        # when no start has one, by the registration MI (each start's own crop)
        key = ("full_domain_mi" if any(r["full_domain_mi"] is not None for r in valid)
               else "mi")  # fmt: skip
        if not valid:
            qc.update(decision="failed", applied=False, rotation=None, margin=None,
                      ranking=None)  # fmt: skip
            warnings.append({"stage": om.ORIENTATION_STAGE, "message": (
                f"The T1w orientation check failed (no registration of {name} to the "
                "template gave a metric value); the header orientation was kept "
                "unchecked. Check the T1w orientation in the brain mask panel.")})  # fmt: skip
        else:
            qc["ranking"] = "full_domain_mi" if key == "full_domain_mi" else "registration_mi"
            ranked = sorted(valid, key=lambda r: om.rank_key(r, key))  # None last
            best = ranked[0]
            second = next((r for r in ranked if r["snapped"] != best["snapped"]), None)
            # another rotation without a score gives no margin evidence: ambiguous
            unscored = second is not None and second[key] is None
            margin = second[key] - best[key] if second and not unscored else None
            Q = np.asarray(best["snapped"], dtype=float)
            qc.update(
                rotation=best["snapped"],
                rotation_deg=om.angle_deg(Q),
                rotation_text=om.rotation_axis_text(Q),
                description=om.describe_rotation(Q),
                pose_angle_deg=best["pose_angle_deg"],
                pose_rotation=best["pose_rotation"],
                residual_deg=best["residual_deg"],
                best_mi=best[key],
                second_mi=second[key] if second else None,
                second_rotation=second["snapped"] if second else None,
                margin=margin,
            )
            identity = bool(np.allclose(Q, np.eye(3)))
            if unscored or (margin is not None and margin < float(min_margin)):
                qc.update(decision="ambiguous", applied=False)
                alt = np.asarray(second["snapped"], dtype=float)
                if unscored:
                    why = (f"and the next ({om.rotation_axis_text(alt)}) could not be "
                           "scored (the full-domain MI failed), so there is no margin")
                else:
                    why = (f"and the next ({om.rotation_axis_text(alt)}, MI "
                           f"{second[key]:.3f}) differ by {margin:.3f}, below "
                           f"species.orientation_check.min_margin {float(min_margin):g}")
                warnings.append({"stage": om.ORIENTATION_STAGE, "message": (
                    f"The T1w orientation check was ambiguous: the best pose "
                    f"({om.rotation_axis_text(Q)} from the header, MI {best[key]:.3f}) "
                    f"{why}, so the header of {name} was kept. Check the "
                    "T1w orientation in the brain mask panel; if the header is wrong, "
                    "correct it in the source file.")})  # fmt: skip
            elif identity:
                qc.update(decision="header", applied=False)
            else:
                qc.update(decision="rotated", applied=True)
                out = om.rewrite_header(t1w, Q, os.path.abspath(name))
                margin_text = (f"margin {margin:.3f} over the next pose" if margin is not None
                               else "every start agreed")  # fmt: skip
                warnings.append({"stage": om.ORIENTATION_STAGE, "message": (
                    f"The T1w header orientation was corrected: {name} matches the "
                    f"template only after a rotation of {om.rotation_axis_text(Q)} "
                    f"({om.describe_rotation(Q)}; R = {best['snapped']}, "
                    f"{margin_text}). Every output uses the corrected header (qform and "
                    "sform R @ affine; the raw file is unchanged). Fix the source header "
                    "(for example the subject position entered at the scanner), or use "
                    "--t1w-orientation header to keep it.")})  # fmt: skip
    qc_path = os.path.abspath("orientation_qc.json")
    with open(qc_path, "w") as f:
        json.dump(qc, f, indent=2)
    warnings_path = os.path.abspath("orientation_warnings.json")
    with open(warnings_path, "w") as f:
        json.dump(warnings, f, indent=2)
    return out, qc, warnings_path, om.sidecar_meta(qc)
