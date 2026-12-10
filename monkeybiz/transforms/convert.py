"""Read, write and convert linear transforms between ITK/ANTs and FreeSurfer LTA.

Coordinate conventions
----------------------
* NIfTI affines (sform/qform, as returned by nibabel) map voxel indices to **RAS**
  world coordinates (x increases to the Right, y to Anterior, z to Superior).
* ITK and ANTs work in **LPS** physical coordinates (x to Left, y to Posterior). A RAS
  point becomes LPS by negating x and y; a 4x4 matrix is converted by conjugating with
  ``F = diag(-1, -1, 1, 1)`` (:func:`ras_to_lps`, :func:`lps_to_ras`; ``F`` is its own
  inverse, so both functions compute ``F @ M @ F``).
* An ITK ``MatrixOffsetTransformBase`` (and its subclasses ``AffineTransform`` and so on)
  text file stores ``Parameters`` (the 3x3 matrix ``A`` row-major, then a translation
  ``t``) and ``FixedParameters`` (the centre of rotation ``c``). It maps a point ``x`` to
  ``A @ (x - c) + t + c``, i.e. ``A @ x + offset`` with ``offset = t + c - A @ c``. All
  matrices in this module are full 4x4 homogeneous matrices with that offset.
* An ITK/ANTs file is a *resampling* transform: its point map goes from the reference
  (fixed, destination) grid to the moving (source) image. An LTA of type 1
  (``LINEAR_RAS_TO_RAS``) stores the forward RAS point map from its ``src`` volume to
  its ``dst`` volume. :func:`point_map_ras` puts both on the same footing; the registry
  module docstring states how this maps onto ``Transform(src, dst)``.
* FreeSurfer 7.4.1 ``lta_convert --initk`` ignores ``FixedParameters``: pass it only
  files with a zero centre, as :func:`matrix_to_itk_affine` writes by default.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import nibabel as nib
import numpy as np

if TYPE_CHECKING:
    from monkeybiz.transforms.registry import Transform

_FLIP = np.diag([-1.0, -1.0, 1.0, 1.0])
_ITK_LINEAR = ("MatrixOffsetTransformBase_", "AffineTransform_")
_ITK_EULER = "Euler3DTransform_"


def ras_to_lps(M: np.ndarray) -> np.ndarray:
    """Convert a 4x4 point map between RAS coordinates to one between LPS coordinates."""
    return _FLIP @ np.asarray(M, dtype=float) @ _FLIP


def lps_to_ras(M: np.ndarray) -> np.ndarray:
    """Convert a 4x4 point map between LPS coordinates to one between RAS coordinates."""
    return _FLIP @ np.asarray(M, dtype=float) @ _FLIP


def transform_points(M: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Apply the 4x4 matrix ``M`` to points ``xyz`` of shape ``(3,)`` or ``(n, 3)``."""
    xyz = np.asarray(xyz, dtype=float)
    return xyz @ M[:3, :3].T + M[:3, 3]


def is_proper_rotation(M: np.ndarray, atol: float = 1e-5) -> bool:
    """Return True if the 3x3 part of ``M`` is orthonormal with determinant +1.

    A rigid transform whose rotation has determinant -1 contains an axis flip (a
    reflection), which no physical head movement or rigid registration can produce.
    The check is for flips and gross non-rigidity, not float precision: the default
    ``atol`` accepts rotations written with six significant digits (as PETPrep's ITK
    files are), and a 1.1 scaling is still rejected.
    """
    R = np.asarray(M, dtype=float)[:3, :3]
    return bool(np.allclose(R.T @ R, np.eye(3), atol=atol) and np.linalg.det(R) > 0)


def _itk_params_to_matrix(params: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    A = params[:9].reshape(3, 3)
    M = np.eye(4)
    M[:3, :3] = A
    M[:3, 3] = params[9:12] + fixed - A @ fixed
    return M


def euler3d_rotation(angles: np.ndarray, compute_zyx: bool = False) -> np.ndarray:
    """3x3 rotation of an ITK ``Euler3DTransform`` from its angles (radians, about x, y, z).

    ITK composes ``Rz @ Rx @ Ry`` by default and ``Rz @ Ry @ Rx`` when ``ComputeZYX`` is
    set (the fourth fixed parameter of the transform).
    """
    ax, ay, az = (float(a) for a in angles)
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx if compute_zyx else rz @ rx @ ry


def itk_affines_to_matrices(path: str | Path) -> list[np.ndarray]:
    """Read every linear transform of an ITK text file as a 4x4 LPS matrix.

    PETPrep's per-frame HMC file (``from-orig_to-petref``) holds one block per frame.
    """
    matrices: list[np.ndarray] = []
    name = params = None
    for line in Path(path).read_text().splitlines():
        key, _, value = line.partition(":")
        if key == "Transform":
            name = value.strip()
            if not name.startswith(_ITK_LINEAR):
                raise ValueError(f"{path}: unsupported ITK transform type {name!r}")
        elif key == "Parameters":
            params = np.array(value.split(), dtype=float)
        elif key == "FixedParameters":
            if name is None or params is None or params.size != 12:
                raise ValueError(f"{path}: malformed transform block before {line!r}")
            matrices.append(_itk_params_to_matrix(params, np.array(value.split(), float)))
            name = params = None
    if not matrices:
        raise ValueError(f"{path}: no ITK linear transform found")
    return matrices


def itk_affine_to_matrix(path: str | Path) -> np.ndarray:
    """Read a single ITK linear transform (``.txt``, or ANTs binary ``.mat``) as 4x4 LPS.

    The returned matrix is the file's own point map, applied as ITK applies it (from the
    reference grid's physical space to the moving image's physical space).
    """
    path = Path(path)
    if path.suffix == ".mat":
        from scipy.io import loadmat

        mat = loadmat(str(path))
        keys = [k for k in mat if k.startswith((*_ITK_LINEAR, _ITK_EULER))]
        if len(keys) != 1:
            raise ValueError(f"{path}: expected one ITK linear transform, found {keys}")
        params, fixed = mat[keys[0]].ravel(), mat["fixed"].ravel()
        if keys[0].startswith(_ITK_EULER):  # antsAI writes Euler3DTransform (Rigid)
            zyx = bool(fixed[3]) if fixed.size > 3 else False
            params = np.r_[euler3d_rotation(params[:3], zyx).ravel(), params[3:6]]
            fixed = fixed[:3]
        return _itk_params_to_matrix(params, fixed)
    matrices = itk_affines_to_matrices(path)
    if len(matrices) != 1:
        raise ValueError(f"{path}: holds {len(matrices)} transforms; expected one")
    return matrices[0]


def matrix_to_itk_affine(
    M: np.ndarray, path: str | Path, centre: np.ndarray | None = None
) -> None:
    """Write a 4x4 LPS matrix as an ITK ``MatrixOffsetTransformBase_double_3_3`` text file.

    Args:
        M: Point map in LPS, as ITK will apply it (reference grid to moving image).
        path: Output ``.txt`` file.
        centre: Centre of rotation to store in ``FixedParameters`` (default origin). The
            translation is adjusted so that the transform is ``M`` whatever the centre.
    """
    M = np.asarray(M, dtype=float)
    c = np.zeros(3) if centre is None else np.asarray(centre, dtype=float)
    A = M[:3, :3]
    t = M[:3, 3] - c + A @ c
    fmt = " ".join
    Path(path).write_text(
        "#Insight Transform File V1.0\n#Transform 0\n"
        "Transform: MatrixOffsetTransformBase_double_3_3\n"
        f"Parameters: {fmt(f'{v:.17g}' for v in [*A.ravel(), *t])}\n"
        f"FixedParameters: {fmt(f'{v:.17g}' for v in c)}\n"
    )


def _lta_vox2ras(info: dict[str, str]) -> np.ndarray:
    dims = np.array(info["volume"].split(), dtype=float)
    Mdc = np.column_stack([np.array(info[k].split(), float) for k in ("xras", "yras", "zras")])
    MD = Mdc * np.array(info["voxelsize"].split(), dtype=float)
    A = np.eye(4)
    A[:3, :3] = MD
    A[:3, 3] = np.array(info["cras"].split(), dtype=float) - MD @ (dims / 2)
    return A


def lta_to_matrix(path: str | Path) -> np.ndarray:
    """Read a FreeSurfer LTA as the 4x4 RAS point map from its src to its dst volume.

    Type 1 (``LINEAR_RAS_TO_RAS``) is returned as stored; type 0 (``LINEAR_VOX_TO_VOX``)
    is converted to RAS with the volume geometry stored in the file.
    """
    lines = [ln.split("#")[0].strip() for ln in Path(path).read_text().splitlines()]
    header = {k.strip(): v for k, _, v in (ln.partition("=") for ln in lines[:4])}
    lta_type = int(header["type"])
    start = lines.index("1 4 4") + 1
    M = np.array([ln.split() for ln in lines[start : start + 4]], dtype=float)
    if lta_type == 1:
        return M
    if lta_type != 0:
        raise ValueError(f"{path}: LTA type {lta_type} is not supported (only 0 and 1)")
    info: dict[str, dict[str, str]] = {"src": {}, "dst": {}}
    block = None
    for ln in lines[start + 4 :]:
        if ln in ("src volume info", "dst volume info"):
            block = ln.split()[0]
        elif block and "=" in ln:
            key, value = (s.strip() for s in ln.split("=", 1))
            info[block][key] = value
    return _lta_vox2ras(info["dst"]) @ M @ np.linalg.inv(_lta_vox2ras(info["src"]))


def _lta_volume_info(img: nib.spatialimages.SpatialImage | str | Path) -> str:
    filename = str(Path(img).resolve()) if isinstance(img, str | Path) else img.get_filename()
    if isinstance(img, str | Path):
        img = nib.load(img)
    A = img.affine
    zooms = np.linalg.norm(A[:3, :3], axis=0)
    Mdc = A[:3, :3] / zooms
    cras = A[:3, :3] @ (np.array(img.shape[:3]) / 2) + A[:3, 3]

    def row(v: np.ndarray) -> str:
        return " ".join(f"{x:.15e}" for x in v)

    return (
        f"valid = 1  # volume info valid\nfilename = {filename or ''}\n"
        f"volume = {' '.join(str(n) for n in img.shape[:3])}\n"
        f"voxelsize = {row(zooms)}\nxras   = {row(Mdc[:, 0])}\n"
        f"yras   = {row(Mdc[:, 1])}\nzras   = {row(Mdc[:, 2])}\ncras   = {row(cras)}\n"
    )


def matrix_to_lta(
    M: np.ndarray,
    src_img: nib.spatialimages.SpatialImage | str | Path,
    dst_img: nib.spatialimages.SpatialImage | str | Path,
    path: str | Path,
) -> None:
    """Write the RAS point map ``M`` (src to dst) as a type 1 FreeSurfer LTA."""
    matrix = "\n".join(" ".join(f"{v:.15e}" for v in r) for r in np.asarray(M, float))
    Path(path).write_text(
        "type      = 1 # LINEAR_RAS_TO_RAS\nnxforms   = 1\n"
        "mean      = 0.0000 0.0000 0.0000\nsigma     = 1.0000\n1 4 4\n"
        f"{matrix}\nsrc volume info\n{_lta_volume_info(src_img)}"
        f"dst volume info\n{_lta_volume_info(dst_img)}"
    )


def point_map_ras(t: Transform) -> np.ndarray:
    """Return the 4x4 RAS matrix mapping ``t.src`` world points to ``t.dst`` world points."""
    if t.kind not in ("rigid", "affine"):
        raise ValueError(f"{t.path}: point_map_ras needs a single linear transform, not {t.kind}")
    if t.convention == "lta":
        return lta_to_matrix(t.path)
    return np.linalg.inv(lps_to_ras(itk_affine_to_matrix(t.path)))
