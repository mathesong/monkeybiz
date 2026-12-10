"""Writing the surrogate T1w: the image, its sidecar, the candidate log and the CT panel.

The candidates of :mod:`monkeybiz.workflows.anat.surrogate` arrive as rows (one per donor,
pool order) with their bridge files. :func:`write_surrogate` guards and ranks them
(:func:`~monkeybiz.workflows.anat.surrogate_scores.guard_reasons`,
:func:`~monkeybiz.workflows.anat.surrogate_scores.rank_candidates`) and writes, in this
order:

1. with an accepted candidate, the removal of an earlier surrogate image and sidecar,
   then the bridge of every accepted candidate with its sidecar (``Sources``,
   ``Candidate``, ``Donor``),
   ``<out>/sourcedata/sub-<s>/anat/surrogate_bridges/cand-<NN>_from-ct_to-T1w_mode-image_xfm.txt``
   (``NN`` the 1-based pool index);
2. the candidate table, ``<out>/sub-<s>/log/<run_uuid>/surrogate_candidates.json``,
   always, also when no candidate is accepted (then nothing else is written);
3. the image ``sub-<s>_T1w.nii.gz``, produced into a temporary file in its folder;
4. the sidecar ``sub-<s>_T1w.json`` (its ``SurrogateAnatomy`` record);
5. the temporary image moved onto ``sub-<s>_T1w.nii.gz`` (``os.replace``);
6. the CT panel ``<out>/sub-<s>/figures/sub-<s>_desc-surrogatect_T1w.svg`` (a
   placeholder when it cannot be drawn: a figure never fails the generation).

The sidecar is in place before the image, so a reader never sees an image without its
sidecar (:func:`~monkeybiz.utils.bids.load_surrogate` uses the pair only when both
exist); and a failure while the image is produced (an ANTs error, truncated donor data, a
full disk) leaves no image at all, never an earlier one beside the new sidecar. Every
JSON file holds ``null`` where a score is not finite, never ``NaN``.

Geometry
--------
The bridge ``M`` is the RAS point map from target CT world to donor T1w world
(``Transform(CT -> T1W)``, :func:`~monkeybiz.transforms.convert.point_map_ras`). A donor
voxel at world ``A @ ijk`` (``A`` the donor affine) sits at ``inv(M) @ A @ ijk`` in the
target CT world (:func:`surrogate_affine`).

* ``similarity`` (:func:`write_similarity_surrogate`): a similarity is exactly a header
  change. The donor's stored voxels are kept unchanged (same dtype, same scaling) and the
  qform and the sform are both set to ``inv(M) @ A``, so ``pixdim`` follows the scale. No
  resampling.
* ``affine`` (:func:`write_affine_surrogate`): a shear or an anisotropic scale cannot be
  stored in a qform, so the donor T1w is resampled (Lanczos, float32) onto a grid with
  the donor's shape and the header of the similarity part of ``M``
  (:func:`similarity_part`), through the registry's chain ``[T1W, CT]`` (the bridge with
  its inverse flag).
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from monkeybiz import __version__
from monkeybiz.interfaces.reports import placeholder_svg, plot_ct_overlay
from monkeybiz.transforms.convert import point_map_ras
from monkeybiz.transforms.registry import CT, T1W, Transform, TransformRegistry
from monkeybiz.utils.bids import (
    SURROGATE_BRIDGES_DIR,
    surrogate_sidecar_path,
    surrogate_t1w_path,
    write_json_atomic,
)
from monkeybiz.utils.surrogate_pool import Donor
from monkeybiz.workflows.anat.surrogate import CT_TO_CT
from monkeybiz.workflows.anat.surrogate_scores import (
    REGISTRATION_FAILED,
    guard_reasons,
    rank_candidates,
)
from monkeybiz.workflows.base import session_log_dir

LOGGER = logging.getLogger("monkeybiz.surrogate")

#: The accepted bridges, in :data:`~monkeybiz.utils.bids.SURROGATE_BRIDGES_DIR`.
BRIDGE_NAME = "cand-{index:02d}_from-ct_to-T1w_mode-image_xfm.txt"
BRIDGE_GLOB = "cand-*_from-ct_to-T1w_mode-image_xfm.*"
#: The candidate table, in ``<out>/sub-<s>/log/<run_uuid>/``.
CANDIDATES_LOG = "surrogate_candidates.json"
#: The CT panel, in ``<out>/sub-<s>/figures/`` (reportlet ``surrogatect``).
CT_PANEL = "sub-{subject}_desc-surrogatect_T1w.svg"
SIMILARITY, AFFINE = "similarity", "affine"
#: ``Scores`` of the ``SurrogateAnatomy`` record: record key -> row key.
RECORD_SCORES = {
    "CavitySurfaceDistanceMm": "cavity_surface_distance_mm",
    "CavityDice": "cavity_dice",
    "SkullDice": "skull_dice",
    "SkullVolumeRatio": "skull_volume_ratio",
    "BoneCorrelation": "bone_correlation",
}


# --------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------


def surrogate_affine(donor_affine: np.ndarray, ct_to_t1w_ras: np.ndarray) -> np.ndarray:
    """The affine of the donor's voxels in the target CT world.

    Args:
        donor_affine: The donor T1w affine (voxels to donor T1w world, RAS).
        ct_to_t1w_ras: The bridge's RAS point map from target CT world to donor T1w world.

    Returns:
        ``inv(ct_to_t1w_ras) @ donor_affine``: donor voxels to target CT world.
    """
    return np.linalg.inv(np.asarray(ct_to_t1w_ras, float)) @ np.asarray(donor_affine, float)


def similarity_part(M: np.ndarray) -> np.ndarray:
    """The similarity closest to a 4x4 affine ``M``.

    The rotation of the polar decomposition of the linear part (from its singular value
    decomposition), times the geometric mean of the scales (the cube root of ``|det|``),
    with the same translation.

    Args:
        M: A 4x4 affine with a linear part of positive determinant.

    Returns:
        The 4x4 similarity.
    """
    M = np.asarray(M, dtype=float)
    U, S, Vt = np.linalg.svd(M[:3, :3])
    out = np.eye(4)
    out[:3, :3] = float(np.prod(S)) ** (1.0 / 3.0) * (U @ Vt)
    out[:3, 3] = M[:3, 3]
    return out


def _bridge(bridge_xfm: str | Path) -> Transform:
    """The bridge file as ``Transform(CT -> T1W)`` (ITK, affine)."""
    return Transform(CT, T1W, Path(bridge_xfm), "affine", "itk", True, True)


def _write_temporary(img: Any, out_file: str | Path) -> Path:
    """Save ``img`` to a temporary file in the folder of ``out_file`` (removed on failure).

    Returns:
        The temporary file; :func:`_commit` moves it onto ``out_file``.
    """
    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = ".nii.gz" if out.name.endswith(".nii.gz") else out.suffix
    fd, tmp = tempfile.mkstemp(prefix=f".{out.name}.", suffix=suffix, dir=out.parent)
    os.close(fd)
    try:
        img.to_filename(tmp)
        os.chmod(tmp, 0o644)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return Path(tmp)


def _commit(tmp: Path, out_file: str | Path) -> str:
    """Move the temporary file onto ``out_file`` (``os.replace``; removed on failure)."""
    try:
        os.replace(tmp, out_file)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return str(out_file)


def _set_geometry(img: Any, affine: np.ndarray, like_header: Any) -> None:
    """qform and sform both ``affine``, with the code :func:`~monkeybiz.workflows.pet.coreg.
    save_like` uses (the sform code of ``like_header``, else its qform code, else 1)."""
    code = int(like_header["sform_code"]) or int(like_header["qform_code"]) or 1
    img.set_sform(affine, code=code)
    img.set_qform(affine, code=code)


def write_similarity_surrogate(donor_t1w: str, bridge_xfm: str, out_file: str) -> str:
    """The surrogate of a similarity bridge: the donor T1w with a new header.

    Args:
        donor_t1w: The donor ``desc-preproc_T1w``.
        bridge_xfm: The bridge, ``Transform(CT -> T1W)`` (ITK).
        out_file: The surrogate T1w (written through a temporary file).

    Returns:
        ``out_file``.
    """
    return _commit(_write_temporary(_similarity_image(donor_t1w, bridge_xfm), out_file),
                   out_file)  # fmt: skip


def _similarity_image(donor_t1w: str, bridge_xfm: str) -> Any:
    """The image of :func:`write_similarity_surrogate` (not saved)."""
    import nibabel as nib

    img = nib.load(donor_t1w)
    proxy = img.dataobj
    A = surrogate_affine(img.affine, point_map_ras(_bridge(bridge_xfm)))
    # The stored voxels as they are; the scaling set again on the new header (nibabel
    # moves it to the proxy on load and would otherwise compute a new one).
    raw = proxy.get_unscaled() if hasattr(proxy, "get_unscaled") else np.asanyarray(proxy)
    out = nib.Nifti1Image(raw, A, header=img.header.copy())
    out.header.set_slope_inter(getattr(proxy, "slope", 1.0), getattr(proxy, "inter", 0.0))
    _set_geometry(out, A, img.header)
    return out


def write_affine_surrogate(donor_t1w: str, bridge_xfm: str, out_file: str) -> str:
    """The surrogate of an affine bridge: the donor T1w resampled into the target frame.

    The grid has the donor's shape and the header of :func:`similarity_part` of the bridge;
    ``antsApplyTransforms`` (LanczosWindowedSinc) carries the donor T1w onto it through
    the registry's chain ``[T1W, CT]``; the result is float32.

    Args:
        donor_t1w: The donor ``desc-preproc_T1w``.
        bridge_xfm: The bridge, ``Transform(CT -> T1W)`` (ITK).
        out_file: The surrogate T1w (written through a temporary file).

    Returns:
        ``out_file``.
    """
    return _commit(_write_temporary(_affine_image(donor_t1w, bridge_xfm), out_file),
                   out_file)  # fmt: skip


def _affine_image(donor_t1w: str, bridge_xfm: str) -> Any:
    """The image of :func:`write_affine_surrogate` (resampled, not saved)."""
    import nibabel as nib
    from niworkflows.interfaces.fixes import FixHeaderApplyTransforms

    img = nib.load(donor_t1w)
    hop = _bridge(bridge_xfm)
    A = surrogate_affine(img.affine, similarity_part(point_map_ras(hop)))
    registry = TransformRegistry()
    registry.add(hop)
    chain = registry.compose([T1W, CT])
    with tempfile.TemporaryDirectory() as tmp:
        grid = nib.Nifti1Image(np.zeros(img.shape[:3], np.uint8), A)
        _set_geometry(grid, A, img.header)
        grid.to_filename(str(Path(tmp) / "grid.nii.gz"))
        resampled = FixHeaderApplyTransforms(
            input_image=str(donor_t1w),
            reference_image=str(Path(tmp) / "grid.nii.gz"),
            transforms=[str(path) for path, _ in chain],
            invert_transform_flags=[inverse for _, inverse in chain],
            interpolation="LanczosWindowedSinc",
            output_image=str(Path(tmp) / "resampled.nii.gz"),
            dimension=3,
            float=True,
        ).run().outputs.output_image
        data = np.asanyarray(nib.load(resampled).dataobj).astype(np.float32)
    out = nib.Nifti1Image(data, A)
    _set_geometry(out, A, img.header)
    out.header.set_xyzt_units("mm")
    return out


# --------------------------------------------------------------------------------------
# Record, sidecar and writing
# --------------------------------------------------------------------------------------


#: The T1w orientation mode of a surrogate subject's anatomical workflow, whatever
#: ``settings.t1w_orientation`` says: the surrogate header is written by the pipeline (the
#: bridge places the donor in the target CT world), so it is correct by construction; the
#: orientation check is for mislabelled scanner headers.
SURROGATE_T1W_ORIENTATION = "header"


def surrogate_record(
    row: dict,
    *,
    transform: str,
    rank_by: str,
    n_candidates: int,
    n_accepted: int,
    anchor_uri: str,
    subject: str,
) -> dict:
    """The ``SurrogateAnatomy`` record of the chosen candidate.

    Args:
        row: The chosen candidate row.
        transform: ``settings.surrogate.transform``.
        rank_by: ``settings.surrogate.rank_by``.
        n_candidates: Candidates in the table.
        n_accepted: Candidates accepted by the guards.
        anchor_uri: The anchor CT, ``bids:raw:`` URI.
        subject: The target subject label (with or without ``sub-``).

    Returns:
        The record (keys of the shared vocabulary).
    """
    s = subject.removeprefix("sub-")
    return {
        "Surrogate": True,
        "SurrogateT1w": f"bids::sourcedata/sub-{s}/anat/sub-{s}_T1w.nii.gz",
        "Donor": dict(row["donor"]),
        "Bridge": row["bridge"],
        "Transform": transform,
        "Scale": row["scale"],
        "ScaleFactors": list(row["scale_factors"]),
        "RankBy": rank_by,
        "Scores": {key: row.get(field) for key, field in RECORD_SCORES.items()},
        "Candidates": int(n_candidates),
        "Accepted": int(n_accepted),
        "AnchorCT": anchor_uri,
        "T1wOrientation": SURROGATE_T1W_ORIENTATION,
    }


def candidates_log_path(output_dir: Path, subject: str, run_uuid: str) -> Path:
    """``<out>/sub-<s>/log/<run_uuid>/surrogate_candidates.json``."""
    return session_log_dir(output_dir, subject, None) / run_uuid / CANDIDATES_LOG


def _judged(row: dict, transform: str, guards: dict) -> dict:
    """The row with ``accepted`` and ``reason`` (a failed registration keeps its reason)."""
    row = dict(row)
    row.setdefault("bridge_xfm", None)
    if row.get("status") == REGISTRATION_FAILED:
        row["accepted"] = False
        row.setdefault("reason", REGISTRATION_FAILED)
        return row
    reasons = guard_reasons(row, transform=transform, **guards)
    row["accepted"], row["reason"] = not reasons, "; ".join(reasons)
    return row


def _sources(donor: Donor, bridge: str, anchor_uri: str) -> list[str]:
    """The chosen donor's T1w and brain mask, the anchor CT, and the CT to CT bridge's files."""
    sources = [donor.uri(donor.t1w_preproc), donor.uri(donor.brain_mask), anchor_uri]
    if bridge == CT_TO_CT and donor.ct is not None and donor.ct2t1w_xfm is not None:
        sources += [donor.uri(donor.ct), donor.uri(donor.ct2t1w_xfm)]
    return sources


def _bridge_sidecar(row: dict, donor: Donor, anchor_uri: str) -> dict:
    """The sidecar of an accepted candidate's bridge: ``Sources``, ``Candidate``, ``Donor``.

    ``Sources``: the anchor CT, the donor ``desc-preproc_T1w`` and, for a CT to CT bridge,
    the donor's raw CT and its CT to T1w transform.
    """
    sources = [anchor_uri, donor.uri(donor.t1w_preproc)]
    if row["bridge"] == CT_TO_CT and donor.ct is not None and donor.ct2t1w_xfm is not None:
        sources += [donor.uri(donor.ct), donor.uri(donor.ct2t1w_xfm)]
    return {"Sources": sources, "Candidate": int(row["index"]), "Donor": donor.identity()}


def _json_safe(value: Any) -> Any:
    """``value`` with every non-finite float replaced by None (JSON ``null``, never NaN)."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, float | np.floating) and not np.isfinite(value):
        return None
    return value


def _ct_panel(figure: Path, ct_window: str, bridge: Path, donor: Donor,
              hu_window: list[float]) -> None:  # fmt: skip
    """The CT panel; a placeholder with the error when it cannot be drawn."""
    figure.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            drawn = plot_ct_overlay(str(ct_window), str(bridge), str(donor.t1w_preproc),
                                    str(donor.brain_mask), str(Path(tmp) / figure.name),
                                    hu_window)  # fmt: skip
            shutil.move(drawn, figure)
    except Exception as exc:  # noqa: BLE001 - a figure never fails the generation
        LOGGER.warning("Surrogate CT panel %s could not be drawn: %s: %s; a placeholder is "
                       "shown", figure.name, type(exc).__name__, exc)  # fmt: skip
        placeholder_svg(figure, figure.name, exc)


def write_surrogate(
    rows: list[dict],
    bridges: list[str | None],
    *,
    donors: list[Donor],
    subject: str,
    output_dir: Path,
    run_uuid: str,
    transform: str,
    rank_by: str,
    guards: dict,
    anchor: dict,
    pose: dict | None,
    cavity_qc: dict,
    config_files: list,
    ct_window: str,
    hu_window: list[float],
) -> Path | None:
    """Guard, rank and write the surrogate T1w (module docstring for the order).

    Never raises for rejected or failed candidates.

    Args:
        rows: Candidate rows in pool order (:func:`~monkeybiz.workflows.anat.surrogate.
            register_candidates`).
        bridges: The bridge file of each row (None for a failed registration).
        donors: The pool, in pool order (row ``index`` ``i`` is ``donors[i - 1]``).
        subject: The target subject label (with or without ``sub-``).
        output_dir: The derivatives folder.
        run_uuid: This run's identifier (the log folder).
        transform: ``settings.surrogate.transform`` (``similarity`` or ``affine``).
        rank_by: ``settings.surrogate.rank_by``.
        guards: ``min_dice``, ``volume_ratio``, ``scale_range`` and ``max_anisotropy``
            (:func:`~monkeybiz.workflows.anat.surrogate_scores.guard_reasons`).
        anchor: The ``AnchorCT`` sidecar object: ``URI``, ``SourceChecksum``,
            ``Session``, ``AcquisitionTime``, ``Reason``.
        pose: The ``PoseSearch`` record, or None when no pose search ran.
        cavity_qc: The target cavity QC (``TargetCavity``).
        config_files: The ``ConfigFiles`` sidecar value.
        ct_window: The target's windowed CT (the CT panel's moving image).
        hu_window: ``settings.ct.hu_window`` (the CT panel's intensity window).

    Returns:
        The surrogate T1w, or None when no candidate is accepted (only the candidate
        table is written then).

    Raises:
        ValueError: ``transform`` is neither ``similarity`` nor ``affine``.
    """
    if transform not in (SIMILARITY, AFFINE):
        raise ValueError(f"transform must be {SIMILARITY} or {AFFINE}, got {transform!r}")
    subject = subject.removeprefix("sub-")
    output_dir = Path(output_dir)
    files = {row["index"]: xfm for row, xfm in zip(rows, bridges, strict=True)}
    ranked = rank_candidates([_judged(row, transform, guards) for row in rows], rank_by)
    accepted = [row for row in ranked if row["accepted"]]
    t1w = surrogate_t1w_path(output_dir, subject)
    sidecar_path = surrogate_sidecar_path(output_dir, subject)
    bridge_dir = t1w.parent / SURROGATE_BRIDGES_DIR
    if accepted:
        # An earlier generation's files go first, so a failure below cannot leave an old
        # image beside a new sidecar (or the reverse) as a usable pair.
        t1w.unlink(missing_ok=True)
        sidecar_path.unlink(missing_ok=True)
        bridge_dir.mkdir(parents=True, exist_ok=True)
        for stale in bridge_dir.glob(BRIDGE_GLOB):
            stale.unlink()
        for row in accepted:
            name = BRIDGE_NAME.format(index=row["index"])
            shutil.copyfile(files[row["index"]], bridge_dir / name)
            write_json_atomic((bridge_dir / name).with_suffix(".json"), _bridge_sidecar(
                row, donors[row["index"] - 1], anchor["URI"]))  # fmt: skip
            row["bridge_xfm"] = f"{SURROGATE_BRIDGES_DIR}/{name}"
    log = candidates_log_path(output_dir, subject, run_uuid)
    write_json_atomic(log, _json_safe({"subject": subject, "rank_by": rank_by,
                                       "rows": ranked}))  # fmt: skip
    if not accepted:
        LOGGER.warning("sub-%s: no surrogate candidate accepted of %d; the table is in %s",
                       subject, len(ranked), log)  # fmt: skip
        return None
    chosen = accepted[0]
    donor = donors[chosen["index"] - 1]
    bridge = bridge_dir / BRIDGE_NAME.format(index=chosen["index"])
    sidecar = {
        "SurrogateAnatomy": surrogate_record(
            chosen, transform=transform, rank_by=rank_by, n_candidates=len(ranked),
            n_accepted=len(accepted), anchor_uri=anchor["URI"], subject=subject),
        "SurrogateCandidates": ranked,
        "AnchorCT": dict(anchor),
        "TargetCavity": cavity_qc,
        "PoseSearch": pose,
        "Sources": _sources(donor, chosen["bridge"], anchor["URI"]),
        "GeneratedBy": [{"Name": "monkeybiz", "Version": __version__}],
        "ConfigFiles": [dict(entry) for entry in config_files],
    }  # fmt: skip
    # The image is produced first (a temporary file), then the sidecar is written, then
    # the image is moved into place: a failure before the move leaves no image at all.
    image = _similarity_image if transform == SIMILARITY else _affine_image
    tmp = _write_temporary(image(str(donor.t1w_preproc), str(bridge)), t1w)
    try:
        write_json_atomic(sidecar_path, _json_safe(sidecar))
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _commit(tmp, t1w)
    LOGGER.info("sub-%s: surrogate T1w from %s (rank 1 of %d accepted, %d candidates)",
                subject, donor.describe(), len(accepted), len(ranked))  # fmt: skip
    figure = output_dir / f"sub-{subject}" / "figures" / CT_PANEL.format(subject=subject)
    _ct_panel(figure, ct_window, bridge, donor, hu_window)
    return t1w
