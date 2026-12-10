"""Shared helpers for measuring head motion correction against a phantom's truth.

Used by ``tests/test_hmc_recovery.py`` (the synthetic phantom of
``tests/make_synthetic.py``, whose ``truth.json`` holds ``frame_to_reference_ras``,
``reference_to_frame_ras``, ``motion_centre_ras`` and ``voxel_sizes_mm``).

How recovery is measured
------------------------
``R_f`` is the recovered frame-to-petref point map (the inverse of the RAS form of block
``f`` of the ITK file) and ``T_f`` the true frame-to-reference map
(``truth.frame_to_reference_ras``, reference = frame 1 position). The HMC template sits
at an unknown position ``X`` (template to reference), ideally ``T_f = X @ R_f`` for every
frame. ``X`` is fixed jointly from all compared frames (:func:`joint_alignment`):
rotation = the mean rotation of ``T_f @ inv(R_f)`` and translation = the mean image of the
motion centre (the usual trajectory alignment). The error of frame ``f`` is ``E_f =
inv(T_f) @ X @ R_f``: translation = displacement of the motion centre by ``E_f`` (in PET
voxels), rotation = rotation angle of ``E_f``. The errors relative to the first compared
frame (``inv(R_a) @ R_f`` against ``inv(T_a) @ T_f``) are the ``anchored`` ones.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from monkeybiz.transforms.convert import itk_affines_to_matrices, lps_to_ras


def recovered_maps(xforms_file: str | Path) -> list[np.ndarray]:
    """``R_f`` (frame to petref, RAS) of every block of an HMC transform file."""
    return [np.linalg.inv(lps_to_ras(M)) for M in itk_affines_to_matrices(xforms_file)]


def joint_alignment(
    R: list[np.ndarray], T: list[np.ndarray], centre: np.ndarray, frames: list[int]
) -> np.ndarray:
    """``X`` (template to reference) from the compared ``frames`` (0-based)."""
    c = np.asarray(centre, float)
    Y = [T[f] @ np.linalg.inv(R[f]) for f in frames]
    X = np.eye(4)
    X[:3, :3] = Rotation.from_matrix([y[:3, :3] for y in Y]).mean().as_matrix()
    X[:3, 3] = np.mean([y[:3, :3] @ c + y[:3, 3] for y in Y], axis=0) - X[:3, :3] @ c
    return X


def recovery_errors(xforms_file: str, truth: dict, frames: list[int]) -> dict[str, dict]:
    """Per-frame errors (module docstring); ``frames`` are 0-based frame indices.

    Returns ``{"joint": {frame: (trans_vox, rot_deg)}, "anchored": {...}}`` keyed by
    1-based frame; translations in PET voxels (``truth["voxel_sizes_mm"]["pet"]``).
    """
    R = recovered_maps(xforms_file)
    T = [np.array(M) for M in truth["frame_to_reference_ras"]]
    c = np.array(truth["motion_centre_ras"])
    voxel = float(truth["voxel_sizes_mm"]["pet"])

    def err(E: np.ndarray) -> tuple[float, float]:
        trans = np.linalg.norm(E[:3, :3] @ c + E[:3, 3] - c) / voxel
        return float(trans), float(np.degrees(Rotation.from_matrix(E[:3, :3]).magnitude()))

    X = joint_alignment(R, T, c, frames)
    a = frames[0]
    out: dict[str, dict] = {"joint": {}, "anchored": {}}
    for f in frames:
        out["joint"][f + 1] = err(np.linalg.inv(T[f]) @ X @ R[f])
        rel_est = np.linalg.inv(R[a]) @ R[f]
        rel_true = np.linalg.inv(T[a]) @ T[f]
        out["anchored"][f + 1] = err(np.linalg.inv(rel_true) @ rel_est)
    return out

