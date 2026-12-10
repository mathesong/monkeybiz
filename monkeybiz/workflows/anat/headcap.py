"""Where the T1w head-pose search starts: the head cap.

.. autofunction:: head_cap_start

``antsAI`` starts its search from the translation that aligns the intensity centres of
mass of the two images. On a T1w whose field of view takes in the face and a long neck,
the centre of mass of the head lies far below the brain (by a centimetre or more), and
from there the search can settle on the neck, where the template
head matches the image better than over the brain. The top of the head does not move
with the field of view: the "head cap" is the top ``head_cap_depth_mm`` of the head mask
along the world superior axis, and its centroid lies on the brain. The search therefore
moves a copy of the low-resolution T1w that is zero outside a sphere of
``crop_radius_mm`` around the head-cap centre
(``species.normalisation.brain_extraction.initialisation``: ``start``,
``head_cap_depth_mm``, ``crop_radius_mm``), so that its centre of mass, where the search
starts, lies near the brain and the neck takes no part in the metric.

The head mask has no tuned constants: the voxels above the Otsu threshold, their largest
connected component, holes filled (:func:`head_mask`). The superior axis is the world's
(RAS +z of the image affine), never a voxel axis, so voxel order, obliquity and
anisotropic voxels do not change the head cap. An image without two distinct values has
no head mask; the search then starts from the centre of mass of the uncropped image and
the start record says why.

Every import of :func:`head_cap_start` is inside it: it runs as a Nipype Function node.
"""

from __future__ import annotations

import numpy as np

#: ``initialisation.start`` values.
START_MODES = ("head_cap", "centre_of_mass")


def head_mask(data: np.ndarray) -> np.ndarray:
    """The head: voxels above the Otsu threshold, largest component, holes filled.

    Args:
        data: The image (3D).

    Returns:
        A boolean mask of ``data``'s shape; all False when ``data`` has fewer than two
        distinct finite values (Otsu is undefined).
    """
    import numpy as np
    from scipy import ndimage
    from skimage.filters import threshold_otsu

    data = np.asarray(data, dtype=np.float64)
    finite = data[np.isfinite(data)]
    if finite.size == 0 or finite.min() == finite.max():
        return np.zeros(data.shape, dtype=bool)
    foreground = np.nan_to_num(data, nan=finite.min()) > threshold_otsu(finite)
    labels, n = ndimage.label(foreground)
    if n == 0:
        return np.zeros(data.shape, dtype=bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return ndimage.binary_fill_holes(labels == int(np.argmax(sizes)))


def head_cap_centre(data: np.ndarray, affine: np.ndarray, depth_mm: float) -> np.ndarray | None:
    """World (RAS) centroid of the top ``depth_mm`` of the head mask.

    The head-mask voxels (:func:`head_mask`) whose world z (RAS superior) lies within
    ``depth_mm`` of the highest head-mask voxel's world z.

    Returns:
        The centroid (3,), or None when the head mask is empty.
    """
    import numpy as np

    from monkeybiz.workflows.anat.headcap import head_mask

    mask = head_mask(data)
    if not mask.any():
        return None
    affine = np.asarray(affine, dtype=float)
    world = np.argwhere(mask) @ affine[:3, :3].T + affine[:3, 3]
    cap = world[world[:, 2] >= world[:, 2].max() - float(depth_mm)]
    return cap.mean(axis=0)


def crop_sphere(
    data: np.ndarray, affine: np.ndarray, centre_ras: np.ndarray, radius_mm: float
) -> np.ndarray:
    """``data`` set to zero where the voxel centre lies farther than ``radius_mm`` (world
    mm) from ``centre_ras``; same shape and dtype."""
    import numpy as np

    affine = np.asarray(affine, dtype=float)
    i, j, k = np.ogrid[: data.shape[0], : data.shape[1], : data.shape[2]]
    offset = np.asarray(centre_ras, dtype=float) - affine[:3, 3]
    dist2 = sum(
        (affine[axis, 0] * i + affine[axis, 1] * j + affine[axis, 2] * k - offset[axis]) ** 2
        for axis in range(3)
    )
    out = np.array(data, copy=True)
    out[dist2 > float(radius_mm) ** 2] = 0
    return out


def head_cap_start(
    moving_image: str,
    start_xfms: list,
    start_record: dict,
    mode: str,
    head_cap_depth_mm: float,
    crop_radius_mm: float,
    offset_mm: list | None = None,
    out_name: str = "t1w_lowres_search.nii.gz",
    code_hash: str | None = None,
) -> tuple[str, dict]:
    """The image the head-pose search moves, cut around its start (Function node).

    ``mode`` ``"head_cap"``: the crop centre is the head-cap centre
    (:func:`head_cap_centre`) of ``moving_image``; ``"centre_of_mass"``: its intensity
    centre of mass (used with an offset only, by retries). ``offset_mm`` (RAS mm in
    ``moving_image``'s world) moves the crop centre. ``moving_image`` is zeroed outside
    the sphere of ``crop_radius_mm`` around the crop centre and written to
    ``os.path.abspath(out_name)``. With ``"centre_of_mass"`` and no offset (or an all-zero
    one) ``moving_image`` is returned unchanged, as is an image without a head mask in
    ``"head_cap"`` mode (then ``mode`` ``"centre_of_mass"`` and ``fallback`` say so).

    Args:
        moving_image: The low-resolution T1w the search moves (after the pose start).
        start_xfms: ``[]`` or the pose file of
            :func:`~monkeybiz.workflows.anat.brainmask.pose_search_start`
            (``moving_image`` world to T1w world).
        start_record: The start record of ``pose_search_start``.
        mode: ``species.normalisation.brain_extraction.initialisation.start``.
        head_cap_depth_mm: ``initialisation.head_cap_depth_mm``.
        crop_radius_mm: ``initialisation.crop_radius_mm``.
        offset_mm: Offset of the crop centre (RAS mm), or None.
        out_name: File name of the cropped copy.
        code_hash: Unused (it reruns the node when the helper modules change:
            :func:`monkeybiz.utils.provenance.helper_source_hash`).

    Returns:
        ``(search_image, record)``: the image for ``antsAI`` and ``start_record`` with
        ``mode``, ``head_cap_depth_mm``, ``crop_radius_mm``, ``offset_mm``,
        ``crop_centre_ras`` (None without a crop), ``start_point_ras`` (the intensity
        centre of mass of ``search_image``, where ``antsAI`` starts) and ``fallback``
        (None or the reason the head cap was not used); both points in the T1w world
        (through the pose of ``start_xfms`` when there is one).
    """
    import os

    import nibabel as nib
    import numpy as np

    from monkeybiz.transforms.convert import itk_affine_to_matrix, lps_to_ras
    from monkeybiz.workflows.anat.headcap import START_MODES, crop_sphere, head_cap_centre
    from monkeybiz.workflows.pet.coreg import centre_of_mass_ras, save_like

    if mode not in START_MODES:
        raise ValueError(
            "species.normalisation.brain_extraction.initialisation.start must be one of "
            f"{START_MODES}, got {mode!r}"
        )
    offset = [float(v) for v in (offset_mm if offset_mm is not None else (0.0, 0.0, 0.0))]
    pose = lps_to_ras(itk_affine_to_matrix(start_xfms[0])) if start_xfms else np.eye(4)

    def t1w_world(point):
        if point is None or not np.all(np.isfinite(point)):
            return None
        return [float(v) for v in pose[:3, :3] @ np.asarray(point, float) + pose[:3, 3]]

    record = {**(start_record or {}), "mode": mode,
              "head_cap_depth_mm": float(head_cap_depth_mm),
              "crop_radius_mm": float(crop_radius_mm), "offset_mm": offset,
              "crop_centre_ras": None, "start_point_ras": None, "fallback": None}  # fmt: skip
    img = nib.load(moving_image)
    data = np.asanyarray(img.dataobj).reshape(img.shape[:3])
    centre = None
    if mode == "head_cap":
        centre = head_cap_centre(data, img.affine, float(head_cap_depth_mm))
        if centre is None:
            record.update(mode="centre_of_mass",
                          fallback="no head foreground (Otsu); centre-of-mass start")  # fmt: skip
    elif any(offset):
        centre = centre_of_mass_ras(moving_image)
    search_image = moving_image
    if centre is not None:
        centre = np.asarray(centre, float) + np.asarray(offset)
        cropped = crop_sphere(data, img.affine, centre, float(crop_radius_mm))
        search_image = save_like(cropped, img, os.path.abspath(out_name))
        record["crop_centre_ras"] = t1w_world(centre)
    with np.errstate(invalid="ignore", divide="ignore"):
        record["start_point_ras"] = t1w_world(centre_of_mass_ras(search_image))
    return search_image, record
