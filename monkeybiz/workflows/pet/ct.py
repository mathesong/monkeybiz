"""CT preparation, PETref to CT and CT to T1w transforms.

.. autofunction:: init_ct_coreg_wf
.. autofunction:: init_ct_t1w_wf

The chain is written as ``PETref -> CT -> T1w`` and each hop is established, never
assumed: in the default ``assert`` mode the PET and CT sharing a frame of reference is
checked by a short rigid registration. Nothing here uses a PET-intensity brain mask (on
a whole-head field of view it is the head and neck, not the brain).

CT preparation
--------------
1. :func:`squeeze_image`: the CT becomes 3D (the PMOD exports are ``X x Y x Z x 1``) with
   the same affine written to both sform and qform (so nibabel and ITK read one world).
2. :func:`downsample_ct`: ``ResampleImageBySpacing`` (ANTs, with smoothing) to
   ``settings.ct.downsample_to_mm``, only along axes whose voxel is finer than that;
   a CT that is already coarse enough is passed through unchanged.
3. :func:`window_ct`: intensities clipped to ``settings.ct.hu_window`` (the image the two
   registrations see).
4. :func:`ct_head_mask`: the head (body), ``CT > settings.ct.body_threshold_hu`` on the
   downsampled grid, largest connected component, holes filled, dilated by
   ``species.ct_morphology.ct_head_dilation_mm`` (so the skin-air boundary lies inside the
   mask) and restricted to the voxels inside the petref field of view at the header
   position.
5. :func:`skull_interior_mask`: bone is ``CT > settings.ct.bone_threshold_hu`` on the
   original grid (thin macaque skull falls below bone values once averaged into 1 mm
   voxels) carried onto the downsampled grid; closed by
   ``species.ct_morphology.skull_closing_mm``; the interior is every non-bone voxel
   enclosed by bone in an axial, coronal or sagittal slice (2D hole filling: the skull is
   open at the foramina, so a 3D fill leaks); opened by
   ``species.ct_morphology.skull_opening_mm``; largest connected component, holes filled.
   An interior below the smallest plausible one (:func:`min_skull_interior_ml`: a thin
   or low-density vault left holes at that threshold) is made again at the lower
   thresholds of ``settings.ct.bone_threshold_fallback_hu`` in turn.

The brain-mask clip uses another interior (:func:`closed_skull_interior`): the bone
closed by ``species.brain_mask_refinement.ct_closing_mm`` (dilation, 3D hole filling,
erosion back), every enclosed component kept; the clip keeps the one overlapping the
brain mask. That closed interior is open at the skull base (it runs through the foramen
magnum into the neck canal and the face), so the clip then separates the cranial cavity
from it (:func:`cranial_cavity`: an opening of
``species.brain_mask_refinement.cavity_opening_mm``).

Transform(PETREF -> CT)
-----------------------
:func:`pet_to_ct_transform`, by ``settings.ct.frame_of_reference``:

* ``identity``: the headers are trusted (both images are in world coordinates, so the
  transform is identity). No registration runs and nothing is checked.
* ``register``: a rigid registration, the whole-scan time-weighted average (``twa``,
  on the petref grid) moving and windowed CT fixed, started from
  the header position (identity), fixed mask the CT head mask (no mask if it is empty),
  with the parameters of :func:`~monkeybiz.workflows.pet.coreg.rigid_registration_parameters`.
  The registered transform is always used. The head outline is what constrains this
  registration, so the mask must contain it: inside the skull the CT is nearly uniform
  and the brain contrast of a whole-head tracer is low. A skull-interior fixed mask lets
  the result wander by centimetres and tens of degrees between random seeds, and an
  undilated head mask (outline on its edge) can rotate the result by tens of degrees;
  the dilated head mask, like no mask at all, keeps the result within about a voxel and
  a couple of degrees. The moving image is the whole-scan TWA, not the
  petref, because the head outline constrains this check and an early-window
  petref (``twa-window``) carries little signal outside the brain (the residual
  rotation grows with it); both images share
  one grid, so the registered transform applies to the petref unchanged. ``ct_qc.json`` records
  ``FrameCheckImage: "twa"``.
* ``assert``: the same registration, then its displacement from identity
  (:func:`header_residual`): the translation of the CT skull-interior centroid (mm; the
  centre of the CT grid if the interior is empty) and the rotation angle (degrees). If
  both are within ``settings.ct.header_tolerance_mm`` and
  ``settings.ct.header_tolerance_deg``, the headers are trusted and identity is used;
  otherwise the registered transform is used and one warning is recorded.

Transform(CT -> T1W)
--------------------
The anatomical workflow registers one CT per subject to the T1w for its brain-mask clip
(:func:`init_ct_t1w_wf`: the same preparation and registration nodes, no frame check;
:mod:`monkeybiz.workflows.anat.brainmask`); the PET workflow of that CT's session then
builds :func:`init_ct_coreg_wf` with ``ct2t1w_precomputed`` and passes that file through
instead of registering again. Every other session registers its own CT here.

Rigid ``antsRegistration`` (plus an Affine stage with ``settings.coreg.dof: affine``,
:func:`~monkeybiz.workflows.pet.coreg.registration_parameters`; the transform is then
registered as ``kind="affine"``), windowed CT moving and ``t1w_preproc`` fixed, fixed mask the
T1w brain mask dilated by ``species.ct_morphology.t1w_mask_dilation_mm`` (brain plus a skull
margin), started from the translation that aligns the CT skull-interior centroid with
the T1w brain-mask centroid (:func:`centroid_init`; the CT field of view holds much of the
body, so a centre-of-mass initialisation would be meaningless). With
``settings.ct.registration_starts: rotated`` (``--ct-starts rotated``; by default the
translation start only, :func:`start_rotations`) it also starts from rotated copies of
that start (:func:`ct_t1w_starts`: each rotation of ``settings.ct.t1w_start_rotations_deg``
about the T1w brain-mask centroid; -60, -30, 30 and 60 degrees about the left-right axis
unless changed). The same registration runs from every start (a ``MapNode``, each run
single-threaded) and :func:`select_ct_start` keeps, among the plausible results (CT
skull interior overlapping the T1w brain mask with at least
``species.ct_morphology.min_skull_brain_dice``; all results when none is), the one with
the best final MI, unless it improves on the translation-only result by less than
``settings.ct.t1w_start_min_improvement``. The skull-interior Dice therefore also screens
the starts; it stays a check, since a registration none of whose starts reaches it keeps
its best-MI result and the QC warns. The head pose differs between the PET/CT and
the MR of an animal, usually by up to about 20 degrees (from the translation the
registration converges), but by 45 degrees or more, mostly about the left-right axis,
for an animal scanned sphinx-like in the MR: from the translation only the registration
then stops short (a low CT skull-interior Dice), while a rotated start reaches the right
pose with a better MI. The rotated starts are opt-in because they cost one more full
registration each and only such a head pose needs them; the symptom is a low CT skull
Dice warning. A rotated start can also end in a wrong pose with a slightly better MI
than the right one, hence the plausibility screen; the starts cover both directions.
The coarsest pyramid level alone does not tell the poses apart, hence full
registrations. A start
whose registration raises an error fails the whole ``MapNode`` and so the CT stage (not
seen: every start rotates about the brain centroid inside a whole-head CT); a failed
metric value (NaN) is only skipped by :func:`select_ct_start`.

The surrogate T1w stage (a subject with PET and CT but no MR) reuses this registration
to bring its CT to a donor animal's T1w: it passes ``dof="similarity"`` to
:func:`_ct_to_t1w` (a Similarity stage, Rigid plus one global scale, after the Rigid
one, registered as ``kind="affine"``) and ``rotations_from``, a node output that feeds
the start rotations of ``ct2t1w_starts`` and ``ct2t1w_select`` in place of the static
:func:`start_rotations` list. Today's PET and CT workflows pass neither.

Transform registry
------------------
``wf.registry`` holds ``Transform(PETREF -> CT)`` at
``WorkflowOutput("outputnode", "petref2ct_xfm")`` (``from-petref_to-ct_mode-image_xfm.txt``)
and ``Transform(CT -> T1W)`` at ``WorkflowOutput("outputnode", "ct2t1w_xfm")``
(``from-ct_to-T1w_mode-image_xfm.txt``), rigid (CT to T1w affine with
``settings.coreg.dof: affine``), ITK, invertible and label safe;
``src`` is the moving image of the registration and ``dst`` the fixed one.

Both registrations run single-threaded whatever ``--omp-nthreads``
(:data:`~monkeybiz.workflows.pet.coreg.RIGID_NUM_THREADS`; see
:mod:`~monkeybiz.workflows.pet.coreg`, "Determinism").

QC and warnings
---------------
``qc_json`` (``ct_qc.json``): ``FrameCheckImage`` (``"twa"``: the image registered to
the CT); ``mode_requested``; ``mode_used`` (``identity`` or
``register``: which transform was written); ``header_residual_mm`` and
``header_residual_deg`` (displacement of the registered transform from identity; null in
``identity`` mode); ``assertion_passed`` (``assert`` mode: both residuals within
tolerance; null in the other modes); ``tolerance_mm``, ``tolerance_deg``;
``reference_point_ras`` (where the translation was measured); ``ct_centroid_ras``
(skull-interior centroid, null for an empty mask); ``ct_skull_interior_ml``;
``ct_head_ml`` (volume of the fixed mask of the registration, null in ``identity`` mode);
``registered_pet_to_ct_ras`` (4x4 RAS point map from PET world to CT world of the
registration, null in ``identity`` mode); ``ct_to_t1w_start`` (the chosen start of the CT
to T1w registration, :func:`select_ct_start`; null when the anatomical workflow
registered this CT, whose start is then in ``brainmask_qc.json``). ``warnings_json``
(``ct_warnings.json``):
``[{"stage": "ct", "message": str}]``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig
from monkeybiz.transforms.registry import CT, PETREF, T1W, TransformRegistry, WorkflowOutput
from monkeybiz.workflows.pet.coreg import (
    RIGID_NUM_THREADS,
    coreg_kind,
    dilate_mask,
    kind_of_dof,
    linear_xfm_files,
    registration_parameters,
    rigid_registration_parameters,
    rigid_transform,
)

PETREF2CT_XFM = "from-petref_to-ct_mode-image_xfm.txt"
CT2ANAT_XFM = "from-ct_to-T1w_mode-image_xfm.txt"
MODES = ("assert", "identity", "register")

INPUT_FIELDS = ["ct", "petref", "twa", "t1w_preproc", "t1w_brain_mask"]
#: What the PETref to CT frame check registers (``FrameCheckImage`` of ``ct_qc.json``).
FRAME_CHECK_IMAGE = "twa"
OUTPUT_FIELDS = [
    "petref2ct_xfm",
    "ct2t1w_xfm",
    "ct_preproc",
    "ct_skull_mask",
    "qc_json",
    "warnings_json",
]


# --------------------------------------------------------------------------------------
# NumPy helpers
# --------------------------------------------------------------------------------------


def mask_centroid_ras(mask: np.ndarray, affine: np.ndarray) -> np.ndarray | None:
    """World (RAS) centroid of the non-zero voxels of ``mask``, or None if it is empty."""
    ijk = np.argwhere(np.asarray(mask) > 0)
    if ijk.size == 0:
        return None
    return affine[:3, :3] @ ijk.mean(axis=0) + affine[:3, 3]


def header_residual(pet_to_ct_ras: np.ndarray, point_ras: np.ndarray) -> tuple[float, float]:
    """Displacement of a PET-to-CT point map from identity.

    Args:
        pet_to_ct_ras: 4x4 RAS point map from PET world to CT world (the point map of a
            registered ``Transform(PETREF -> CT)``).
        point_ras: Where the translation is measured (the CT skull-interior centroid).

    Returns:
        ``(translation_mm, rotation_deg)``: how far ``point_ras`` moves, and the
        rotation angle of the map.
    """
    from monkeybiz.transforms.convert import transform_points
    from monkeybiz.workflows.pet.coreg import rotation_angle_deg

    point = np.asarray(point_ras, dtype=float)
    shift = transform_points(np.asarray(pet_to_ct_ras), point) - point
    return float(np.linalg.norm(shift)), rotation_angle_deg(pet_to_ct_ras)


def _ellipsoid(radius_mm: float, zooms: tuple[float, ...]) -> np.ndarray:
    """Structuring element: voxels within ``radius_mm`` of the centre (anisotropic grid)."""
    half = [int(np.floor(radius_mm / z)) for z in zooms]
    grid = np.meshgrid(
        *[np.arange(-h, h + 1) * z for h, z in zip(half, zooms, strict=True)], indexing="ij"
    )
    return sum(g**2 for g in grid) <= radius_mm**2 + 1e-9


def skull_interior(
    bone: np.ndarray, zooms: tuple[float, ...], closing_mm: float, opening_mm: float
) -> np.ndarray:
    """Skull-interior mask from a bone mask (algorithm in the module docstring)."""
    from scipy import ndimage

    bone = np.asarray(bone, dtype=bool)
    if closing_mm > 0:
        se = _ellipsoid(closing_mm, zooms)
        pad = max(se.shape) // 2 + 1
        padded = np.pad(bone, pad)
        bone = ndimage.binary_closing(padded, se)[pad:-pad, pad:-pad, pad:-pad] | bone
    enclosed = np.zeros_like(bone)
    for axis in range(3):
        for i in range(bone.shape[axis]):
            index = [slice(None)] * 3
            index[axis] = i
            index = tuple(index)
            enclosed[index] |= ndimage.binary_fill_holes(bone[index])
    interior = enclosed & ~bone
    if opening_mm > 0:
        interior = ndimage.binary_opening(interior, _ellipsoid(opening_mm, zooms))
    labels, n = ndimage.label(interior)
    if n == 0:
        return interior
    largest = np.argmax(np.bincount(labels.ravel())[1:]) + 1
    return ndimage.binary_fill_holes(labels == largest)


def body_mask(ct: np.ndarray, threshold_hu: float) -> np.ndarray:
    """Head (body) mask: largest connected component of ``ct > threshold_hu``, holes filled."""
    from scipy import ndimage

    body = np.asarray(ct) > threshold_hu
    labels, n = ndimage.label(body)
    if n == 0:
        return body
    largest = np.argmax(np.bincount(labels.ravel())[1:]) + 1
    return ndimage.binary_fill_holes(labels == largest)


# --------------------------------------------------------------------------------------
# Function nodes
# --------------------------------------------------------------------------------------


def squeeze_image(in_file: str) -> str:
    """Write ``in_file`` as a 3D image, dropping trailing singleton dimensions (Function node).

    The data type is kept (float64 becomes float32) and the affine nibabel reads is
    written to both sform and qform.

    Raises:
        ValueError: A trailing dimension is not a singleton (a genuinely 4D image).
    """
    import os

    import nibabel as nib
    import numpy as np

    from monkeybiz.workflows.pet.coreg import save_like

    img = nib.load(in_file)
    if len(img.shape) < 3 or any(n != 1 for n in img.shape[3:]):
        raise ValueError(f"{in_file}: expected a 3D image (or 3D x 1), got shape {img.shape}")
    data = np.asanyarray(img.dataobj).reshape(img.shape[:3])
    if data.dtype == np.float64:
        data = data.astype(np.float32)
    return save_like(data, img, os.path.abspath("ct_3d.nii.gz"))


def downsample_ct(in_file: str, target_mm: float) -> str:
    """``ResampleImageBySpacing`` to ``target_mm`` along axes finer than it (Function node).

    Axes already at least ``target_mm`` keep their spacing; if none is finer, ``in_file``
    is returned unchanged.
    """
    import os

    import nibabel as nib
    from nipype.interfaces.ants import ResampleImageBySpacing

    zooms = [float(z) for z in nib.load(in_file).header.get_zooms()[:3]]
    if all(z >= target_mm for z in zooms):
        return in_file
    out = os.path.abspath("ct_downsampled.nii.gz")
    ResampleImageBySpacing(
        dimension=3,
        input_image=in_file,
        output_image=out,
        out_spacing=tuple(max(z, target_mm) for z in zooms),
        apply_smoothing=True,
    ).run()
    return out


def window_ct(in_file: str, hu_window: list) -> str:
    """Clip the CT to ``[low, high]`` Hounsfield units, as float32 (Function node)."""
    import os

    import nibabel as nib
    import numpy as np

    from monkeybiz.workflows.pet.coreg import save_like

    img = nib.load(in_file)
    lo, hi = (float(v) for v in hu_window)
    data = np.clip(np.asanyarray(img.dataobj).astype(np.float32), lo, hi)
    return save_like(data, img, os.path.abspath("ct_windowed.nii.gz"))


def closed_skull_interior(
    bone: np.ndarray, zooms: tuple[float, ...], closing_mm: float
) -> np.ndarray:
    """Skull interior of the brain-mask clip: the non-bone voxels the closed skull encloses.

    The bone mask is dilated by ``closing_mm`` (Euclidean distance, so gaps in the vault
    narrower than twice the radius, sutures and thin bone, are closed), its holes are
    filled in 3D, and the filled volume is eroded back by ``closing_mm``; the interior is
    that volume without the bone. The large openings of the skull base (the foramen
    magnum) are not closed: the interior runs on into the neck and the face (several
    times the brain volume), and
    :func:`cranial_cavity` separates the cranial cavity from it. Unlike
    :func:`skull_interior` (the registration's interior: 2D filling, an opening and the
    largest component, which keep the orbits out), every enclosed component is kept: the
    caller keeps the one that overlaps the brain mask.

    Args:
        bone: Boolean bone mask.
        zooms: Voxel size in mm per axis.
        closing_mm: Closing radius in mm.

    Returns:
        Boolean interior mask on the grid of ``bone``.
    """
    from scipy import ndimage

    bone = np.asarray(bone, dtype=bool)
    if not bone.any():
        return np.zeros_like(bone)
    pad = int(np.ceil(closing_mm / min(zooms))) + 2
    padded = np.pad(bone, pad)
    if closing_mm > 0:
        dilated = ndimage.distance_transform_edt(~padded, sampling=zooms) <= closing_mm
    else:
        dilated = padded
    filled = ndimage.binary_fill_holes(dilated)
    if closing_mm > 0:
        filled = ndimage.distance_transform_edt(filled, sampling=zooms) > closing_mm
    interior = (filled | ndimage.binary_fill_holes(padded)) & ~padded
    return interior[pad:-pad, pad:-pad, pad:-pad]



def geodesic_reach(
    region: np.ndarray, seed: np.ndarray, zooms: tuple[float, ...], limit_mm: float
) -> np.ndarray:
    """The voxels of ``region`` within a geodesic distance of ``limit_mm`` of ``seed``.

    The distance is the length in mm of the shortest path from ``seed`` that stays in
    ``region``, stepping between the 26 neighbours of each voxel with the Euclidean length
    of the step (``zooms``; Dijkstra on that graph), so it follows a narrow passage and
    never crosses a voxel outside ``region``. Off the axes and the diagonals such a path is
    longer than the straight line (by up to about 8 %), so the reach is slightly shorter
    there. Only voxels within ``limit_mm`` of ``seed``
    in a straight line can be reached, so the graph is built on those alone.

    Args:
        region: Boolean region the paths stay in.
        seed: Boolean start voxels (those outside ``region`` are ignored).
        zooms: Voxel size in mm per axis.
        limit_mm: The largest distance kept.

    Returns:
        Boolean array: ``seed & region`` and every voxel of ``region`` reached within
        ``limit_mm``.
    """
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    region = np.asarray(region, dtype=bool)
    seed = np.asarray(seed, dtype=bool) & region
    if not seed.any():
        return seed
    zooms = np.array([float(z) for z in zooms[:3]])
    near = region & (ndimage.distance_transform_edt(~seed, sampling=zooms) <= limit_mm)
    points = np.argwhere(near)
    index = np.full(region.shape, -1, dtype=np.int64)
    index[tuple(points.T)] = np.arange(len(points))
    shape = np.array(region.shape)
    rows, cols, weights = [], [], []
    for offset in np.ndindex(3, 3, 3):
        offset = np.array(offset) - 1
        if tuple(offset) <= (0, 0, 0):  # each undirected edge once
            continue
        other = points + offset
        valid = np.all((other >= 0) & (other < shape), axis=1)
        j = np.full(len(points), -1, dtype=np.int64)
        j[valid] = index[tuple(other[valid].T)]
        keep = j >= 0
        rows.append(np.flatnonzero(keep))
        cols.append(j[keep])
        weights.append(np.full(int(keep.sum()), float(np.linalg.norm(offset * zooms))))
    n = len(points)
    graph = coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(n, n)).tocsr()  # fmt: skip
    sources = index[seed]
    dist = dijkstra(graph, directed=False, indices=sources, limit=float(limit_mm),
                    min_only=True)  # fmt: skip
    out = np.zeros(region.shape, dtype=bool)
    out[tuple(points[np.isfinite(dist) & (dist <= limit_mm)].T)] = True
    return out | seed


def cranial_cavity(
    interior: np.ndarray,
    brain_mask: np.ndarray,
    zooms: tuple[float, ...],
    opening_mm: float,
    regrowth_mm: float,
) -> tuple[np.ndarray | None, str | None]:
    """The cranial cavity: the part of a closed skull interior that holds the brain.

    The closed interior (:func:`closed_skull_interior`) runs through the foramen magnum
    into the neck canal and through the skull base into the face. An opening separates
    the cavity from them: the interior is eroded by ``opening_mm`` (Euclidean distance),
    which disconnects every passage narrower than twice that radius; the eroded component
    that contains the centroid of ``brain_mask`` (else the one overlapping it most) is the
    core. The cavity is every interior voxel within a geodesic distance of
    ``regrowth_mm`` of the core (:func:`geodesic_reach`: paths that stay in the interior),
    so it regrows into the corners the erosion rounded off and a ``regrowth_mm`` length
    of a tip too narrow for the erosion (a narrow frontal pole), but not beyond that
    length down a passage the erosion cut. The result never leaves ``interior``.

    Args:
        interior: Boolean closed skull interior.
        brain_mask: Boolean brain mask on the same grid (picks the component).
        zooms: Voxel size in mm per axis.
        opening_mm: Radius of the opening in mm; 0 returns ``interior`` unchanged.
        regrowth_mm: Geodesic distance in mm the core is regrown by; at least
            ``opening_mm`` (unused when ``opening_mm`` is 0).

    Returns:
        ``(cavity, reason)``: the boolean cavity and None, or None and why there is none
        (the eroded interior is empty or does not overlap the brain mask).

    Raises:
        ValueError: ``regrowth_mm`` below ``opening_mm`` (the regrowth would not even
            restore the corners the erosion rounded off).
    """
    from scipy import ndimage

    interior = np.asarray(interior, dtype=bool)
    if opening_mm <= 0:
        return interior, None
    if regrowth_mm < opening_mm:
        raise ValueError(f"cavity_regrowth_mm {regrowth_mm:g} is below cavity_opening_mm "
                         f"{opening_mm:g}")  # fmt: skip
    brain_mask = np.asarray(brain_mask, dtype=bool)
    pad = int(np.ceil(opening_mm / min(zooms))) + 2
    inside = np.pad(interior, pad)
    mask = np.pad(brain_mask, pad)
    core = ndimage.distance_transform_edt(inside, sampling=zooms) > opening_mm
    labels, n = ndimage.label(core)
    if n == 0:
        return None, f"the closed interior eroded by {opening_mm:g} mm is empty"
    seed = 0
    if mask.any():
        centroid = np.rint(ndimage.center_of_mass(mask)).astype(int)
        seed = int(labels[tuple(centroid)])
    if seed == 0:
        overlap = np.bincount(labels[mask], minlength=n + 1)[1:]
        if overlap.max() == 0:
            return None, (f"the closed interior eroded by {opening_mm:g} mm does not "
                          "overlap the brain mask")  # fmt: skip
        seed = int(np.argmax(overlap)) + 1
    cavity = geodesic_reach(inside, labels == seed, zooms, float(regrowth_mm))
    return cavity[pad:-pad, pad:-pad, pad:-pad], None


def min_skull_interior_ml(cfg: MonkeybizConfig) -> float:
    """Smallest plausible CT skull interior in mL: the lower ends of
    ``species.brain_volume_ml_range`` and ``species.ct_morphology.skull_to_brain_volume_ratio``
    multiplied (below it :func:`skull_interior_mask` tries a lower bone threshold)."""
    return float(cfg.species.brain_volume_ml_range[0]) * float(
        cfg.species.ct_morphology.skull_to_brain_volume_ratio[0]
    )


def bone_on_grid(ct_file: str, reference_file: str, bone_threshold_hu: float) -> np.ndarray:
    """Bone of ``ct_file`` (``> bone_threshold_hu`` on its own grid) on the reference grid.

    Each bone voxel is carried to the ``reference_file`` voxel containing its centre, so
    thin bone survives a coarser grid (it would fall below bone values once averaged).
    """
    import nibabel as nib

    ct = nib.load(ct_file)
    ref = nib.load(reference_file)
    shape = np.array(ref.shape[:3])
    bone = np.zeros(tuple(shape), dtype=bool)
    to_ref = np.linalg.inv(ref.affine) @ ct.affine
    data = ct.dataobj
    slab = 32
    for k0 in range(0, ct.shape[2], slab):
        block = np.asanyarray(data[:, :, k0 : k0 + slab]) > bone_threshold_hu
        while block.ndim > 3:  # a trailing singleton dimension
            block = block[..., 0]
        ijk = np.argwhere(block)
        if not ijk.size:
            continue
        ijk[:, 2] += k0
        dst = np.rint(ijk @ to_ref[:3, :3].T + to_ref[:3, 3]).astype(int)
        keep = np.all((dst >= 0) & (dst < shape), axis=1)
        bone[tuple(dst[keep].T)] = True
    return bone


def skull_interior_mask(
    ct_file: str,
    reference_file: str,
    bone_threshold_hu: float,
    closing_mm: float,
    opening_mm: float,
    fallback_hu: list | None = None,
    min_interior_ml: float | None = None,
) -> tuple:
    """CT skull-interior mask on the grid of ``reference_file`` (Function node).

    Bone voxels are found on ``ct_file`` (the 3D CT on its original grid) and carried to
    the reference grid (:func:`bone_on_grid`); then :func:`skull_interior`. A thin skull
    whose vault falls below ``bone_threshold_hu`` leaves holes, and the interior shrinks
    to whatever the remaining bone still encloses: when the interior is below
    ``min_interior_ml``, the lower thresholds of ``fallback_hu`` are tried in turn and
    the first whose interior reaches it is kept (the largest interior when none does).
    An empty mask is written if no enclosed region is found (the assertion then fails).

    Returns:
        ``(out, record)``: the mask file and ``{"bone_threshold_hu", "interior_ml",
        "min_interior_ml", "tried"}`` (the threshold kept, its interior in mL, the
        minimum, and every threshold tried with its interior), which
        :func:`select_ct_start` adds to its record as ``skull_interior``.
    """
    import os

    import nibabel as nib
    import numpy as np

    from monkeybiz.workflows.pet.coreg import save_like
    from monkeybiz.workflows.pet.ct import bone_on_grid, skull_interior

    ref = nib.load(reference_file)
    zooms = tuple(float(z) for z in ref.header.get_zooms()[:3])
    voxel_ml = float(np.prod(zooms)) / 1000.0
    tried, masks = [], []
    for threshold in [float(bone_threshold_hu), *[float(t) for t in fallback_hu or []]]:
        masks.append(skull_interior(bone_on_grid(ct_file, reference_file, threshold), zooms,
                                    closing_mm, opening_mm))  # fmt: skip
        tried.append({"bone_threshold_hu": threshold,
                      "interior_ml": float(masks[-1].sum()) * voxel_ml})  # fmt: skip
        if min_interior_ml is None or tried[-1]["interior_ml"] >= float(min_interior_ml):
            break
    reached = min_interior_ml is None or tried[-1]["interior_ml"] >= float(min_interior_ml)
    # the last threshold tried reached the minimum, or none did: the largest interior
    k = len(tried) - 1 if reached else int(np.argmax([t["interior_ml"] for t in tried]))
    mask, kept = masks[k], tried[k]
    out = save_like(mask.astype(np.uint8), ref, os.path.abspath("ct_skull_interior_mask.nii.gz"))
    return out, {"bone_threshold_hu": kept["bone_threshold_hu"],
                 "interior_ml": kept["interior_ml"],
                 "min_interior_ml": None if min_interior_ml is None else float(min_interior_ml),
                 "tried": tried}  # fmt: skip


def closed_skull_interior_mask(
    ct_file: str,
    reference_file: str,
    bone_threshold_hu: float,
    closing_mm: float,
    code_hash: str | None = None,
) -> str:
    """The brain-mask clip's skull interior on the grid of ``reference_file`` (Function node).

    :func:`bone_on_grid` then :func:`closed_skull_interior`; written as ``uint8``.
    ``code_hash`` is unused (it reruns the node when the helper modules change:
    :func:`monkeybiz.utils.provenance.helper_source_hash`).
    """
    import os

    import nibabel as nib
    import numpy as np

    from monkeybiz.workflows.pet.coreg import save_like
    from monkeybiz.workflows.pet.ct import bone_on_grid, closed_skull_interior

    ref = nib.load(reference_file)
    bone = bone_on_grid(ct_file, reference_file, bone_threshold_hu)
    zooms = tuple(float(z) for z in ref.header.get_zooms()[:3])
    mask = closed_skull_interior(bone, zooms, closing_mm)
    return save_like(mask.astype(np.uint8), ref, os.path.abspath("ct_closed_interior_mask.nii.gz"))


def ct_head_mask(
    ct_file: str, petref: str, body_threshold_hu: float, dilation_mm: float
) -> str:
    """CT head mask within the petref field of view, on the grid of ``ct_file`` (Function node).

    :func:`body_mask` of ``ct_file`` (the downsampled CT, in HU) dilated by
    ``dilation_mm`` (so the head outline is inside the mask), keeping only the voxels
    whose centre falls inside the petref grid at the header position (the PET usually
    covers the head and neck of a CT that covers much more).
    """
    import os

    import nibabel as nib
    import numpy as np
    from scipy import ndimage

    from monkeybiz.workflows.pet.coreg import save_like
    from monkeybiz.workflows.pet.ct import _ellipsoid, body_mask

    ct = nib.load(ct_file)
    pet = nib.load(petref)
    ijk = np.indices(ct.shape[:3]).reshape(3, -1).T
    to_pet = np.linalg.inv(pet.affine) @ ct.affine
    pet_ijk = ijk @ to_pet[:3, :3].T + to_pet[:3, 3]
    inside = np.all((pet_ijk > -0.5) & (pet_ijk < np.array(pet.shape[:3]) - 0.5), axis=1)
    mask = body_mask(np.asanyarray(ct.dataobj), body_threshold_hu)
    if dilation_mm > 0:
        zooms = tuple(float(z) for z in ct.header.get_zooms()[:3])
        mask = ndimage.binary_dilation(mask, _ellipsoid(dilation_mm, zooms))
    mask &= inside.reshape(ct.shape[:3])
    return save_like(mask.astype(np.uint8), ct, os.path.abspath("ct_head_mask.nii.gz"))


def centroid_init(
    fixed_mask: str, moving_mask: str, out_name: str, code_hash: str | None = None
) -> str:
    """Translation aligning the mask centroids, as an ITK initial moving transform.

    Function node. The file maps fixed world points to moving world points (ITK's
    resampling direction). An empty mask gives the identity. ``code_hash`` is unused (it
    reruns the node when the helper modules change).
    """
    import os

    import nibabel as nib
    import numpy as np

    from monkeybiz.transforms.convert import matrix_to_itk_affine, ras_to_lps
    from monkeybiz.workflows.pet.ct import mask_centroid_ras

    centres = []
    for path in (fixed_mask, moving_mask):
        img = nib.load(path)
        centres.append(mask_centroid_ras(np.asanyarray(img.dataobj) > 0, img.affine))
    M = np.eye(4)
    if all(c is not None for c in centres):
        M[:3, 3] = centres[1] - centres[0]
    out = os.path.abspath(out_name)
    matrix_to_itk_affine(ras_to_lps(M), out)
    return out


def rotation_xyz(angles_deg) -> np.ndarray:
    """``Rz @ Ry @ Rx`` (3x3) for rotations of ``angles_deg = [x, y, z]`` degrees about the
    world (RAS) axes, the x rotation applied first."""
    out = np.eye(3)
    for axis, deg in enumerate(angles_deg):
        a = np.radians(float(deg))
        c, s = np.cos(a), np.sin(a)
        i, j = [k for k in range(3) if k != axis]
        R = np.eye(3)
        R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
        if axis == 1:  # about y the right-handed sign is the other way round
            R[i, j], R[j, i] = s, -s
        out = R @ out
    return out


def start_rotations(cfg: MonkeybizConfig) -> list[list[float]]:
    """The rotated starts of the CT to T1w registration (degrees, ``[x, y, z]`` each):
    ``settings.ct.t1w_start_rotations_deg`` with ``settings.ct.registration_starts:
    rotated`` (``--ct-starts rotated``), none (the translation start only) by default."""
    ct_cfg = cfg.settings.ct
    if ct_cfg.registration_starts != "rotated":
        return []
    return [[float(a) for a in r] for r in ct_cfg.t1w_start_rotations_deg]


def ct_t1w_starts(initial_xfm: str, t1w_brain_mask: str, rotations_deg: list) -> list:
    """The starts of the CT to T1w registration (Function node; module docstring).

    The first start is ``initial_xfm`` (:func:`centroid_init`: a translation); each
    further one is that start followed, in T1w world, by the rotation ``[x, y, z]`` of
    ``rotations_deg`` (degrees, :func:`rotation_xyz`) about the T1w brain-mask centroid.
    Written as ITK files ``ct2t1w_start<k>.txt`` (fixed T1w to moving CT).
    """
    import os
    import shutil

    import nibabel as nib
    import numpy as np

    from monkeybiz.transforms.convert import (
        itk_affine_to_matrix,
        lps_to_ras,
        matrix_to_itk_affine,
        ras_to_lps,
    )
    from monkeybiz.workflows.pet.ct import mask_centroid_ras, rotation_xyz

    first = os.path.abspath("ct2t1w_start0.txt")
    shutil.copyfile(initial_xfm, first)
    ct_to_t1w = np.linalg.inv(lps_to_ras(itk_affine_to_matrix(initial_xfm)))
    mask = nib.load(t1w_brain_mask)
    centre = mask_centroid_ras(np.asanyarray(mask.dataobj) > 0, mask.affine)
    if centre is None:
        centre = np.zeros(3)
    out = [first]
    for k, angles in enumerate(rotations_deg, start=1):
        about = np.eye(4)
        about[:3, :3] = rotation_xyz(angles)
        about[:3, 3] = centre - about[:3, :3] @ centre
        path = os.path.abspath(f"ct2t1w_start{k}.txt")
        matrix_to_itk_affine(ras_to_lps(np.linalg.inv(about @ ct_to_t1w)), path)
        out.append(path)
    return out


def select_ct_start(
    forward_transforms: list,
    metric_values: list,
    rotations_deg: list,
    min_improvement: float,
    ct_skull_mask: str | None = None,
    t1w_preproc: str | None = None,
    t1w_brain_mask: str | None = None,
    min_dice: float | None = None,
    skull_interior: dict | None = None,
) -> tuple:
    """The CT to T1w registration result to keep (Function node; module docstring).

    Each result is first screened for plausibility: the CT skull interior
    (``ct_skull_mask``) carried onto the T1w grid (``t1w_preproc``, nearest neighbour)
    must overlap the T1w brain mask with a Dice of at least ``min_dice``
    (``species.ct_morphology.min_skull_brain_dice``, the coregistration QC's limit; no
    screen when the masks are not given). Among the plausible results (all of them when
    none is) the one with the best (lowest) final MI is kept, unless it improves on the
    result of the first start (the centroid translation, if plausible) by less than
    ``min_improvement``: then the first start's result is kept. The MI alone does not
    tell the poses apart: a rotated start can end in a wrong pose (a low Dice) with a
    slightly better MI than the right one.

    Returns:
        ``(forward_transforms, start)``: the kept result (a one-file list) and the QC
        record ``{"rotations_deg", "metric", "dice", "plausible", "chosen",
        "chosen_rotation_deg", "best", "min_improvement", "improvement", "min_dice",
        "skull_interior"}``
        (``rotations_deg``, ``metric``, ``dice`` and ``plausible`` one entry per start,
        the first ``[0, 0, 0]``; ``skull_interior`` as given, the bone thresholds record
        of :func:`skull_interior_mask`, or None).
    """
    import math
    import os

    from nipype.interfaces.ants import ApplyTransforms

    from monkeybiz.workflows.pet.coreg import SINGLE_THREAD_ENV, ct_skull_check

    rotations = [[0.0, 0.0, 0.0]] + [[float(a) for a in r] for r in rotations_deg]
    metric = [None if v is None or not math.isfinite(float(v)) else float(v)
              for v in metric_values]  # fmt: skip
    files_of = [f if isinstance(f, list) else [f] for f in forward_transforms]
    dice: list = [None] * len(metric)
    if ct_skull_mask and t1w_preproc and t1w_brain_mask and min_dice is not None:
        for k, files in enumerate(files_of):
            if metric[k] is None:
                continue
            carried = ApplyTransforms(
                dimension=3, input_image=ct_skull_mask, reference_image=t1w_preproc,
                transforms=files, interpolation="NearestNeighbor",
                output_image=os.path.abspath(f"ct_skull_t1w_start{k}.nii.gz"),
                num_threads=1, environ=dict(SINGLE_THREAD_ENV),
            ).run().outputs.output_image  # fmt: skip
            dice[k] = ct_skull_check(carried, t1w_brain_mask)[0]["dice"]
    plausible = [metric[k] is not None and (dice[k] is None or dice[k] >= float(min_dice))
                 for k in range(len(metric))]  # fmt: skip
    valid = [k for k, ok in enumerate(plausible) if ok]
    if not valid:  # none plausible: the best MI, and the QC check warns
        valid = [k for k, v in enumerate(metric) if v is not None]
    best = min(valid, key=lambda k: metric[k]) if valid else 0
    chosen = best
    improvement = None
    if 0 in valid and metric[best] is not None:
        improvement = metric[0] - metric[best]
        if improvement < float(min_improvement):
            chosen = 0
    start = {"rotations_deg": rotations, "metric": metric, "dice": dice,
             "plausible": plausible, "chosen": chosen,
             "chosen_rotation_deg": rotations[chosen], "best": best,
             "min_improvement": float(min_improvement), "improvement": improvement,
             "min_dice": None if min_dice is None else float(min_dice),
             "skull_interior": skull_interior}  # fmt: skip
    return files_of[chosen], start


def merge_ct_qc(qc_json: str, ct2t1w_start: dict | None) -> str:
    """``ct_qc.json`` with ``ct_to_t1w_start`` (:func:`select_ct_start`) added (Function
    node)."""
    import json
    import os

    with open(qc_json) as f:
        qc = json.load(f)
    qc["ct_to_t1w_start"] = ct2t1w_start
    out = os.path.abspath("ct_qc.json")
    with open(out, "w") as f:
        json.dump(qc, f, indent=2)
    return out


def pet_to_ct_transform(
    mode: str,
    petref: str,
    ct_windowed: str,
    ct_skull_mask: str,
    ct_head_mask: str,
    tolerance_mm: float,
    tolerance_deg: float,
    registration_parameters: dict,
    moving: str | None = None,
    moving_name: str = "petref",
) -> tuple[str, str, str]:
    """Establish ``Transform(PETREF -> CT)`` by ``mode`` (module docstring; Function node).

    ``ct_head_mask`` is the fixed mask of the registration (unused in ``identity`` mode);
    ``ct_skull_mask`` gives the point where the translation is measured. ``moving`` is
    the image registered to the CT (the whole-scan TWA, on the grid of ``petref``, so
    the transform is the petref's; ``petref`` itself when None) and ``moving_name`` is
    recorded as ``FrameCheckImage``.

    Raises:
        ValueError: An unknown mode, or ``moving`` not on the grid of ``petref``.

    Returns:
        ``from-petref_to-ct_mode-image_xfm.txt``, ``ct_qc.json``, ``ct_warnings.json``.
    """
    import json
    import os

    import nibabel as nib
    import numpy as np
    from nipype.interfaces.ants import Registration

    from monkeybiz.transforms.convert import (
        itk_affine_to_matrix,
        lps_to_ras,
        matrix_to_itk_affine,
    )
    from monkeybiz.workflows.pet.coreg import linear_xfm_files
    from monkeybiz.workflows.pet.ct import PETREF2CT_XFM, header_residual, mask_centroid_ras

    if mode not in ("assert", "identity", "register"):
        raise ValueError(f"frame_of_reference {mode!r} not one of assert, identity, register")
    if moving is None:
        moving, moving_name = petref, "petref"
    else:
        ref_img, mov_img = nib.load(petref), nib.load(moving)
        if ref_img.shape[:3] != mov_img.shape[:3] or not np.allclose(
            ref_img.affine, mov_img.affine, atol=1e-4
        ):
            raise ValueError(f"{moving} is not on the grid of the petref {petref}")
    ct = nib.load(ct_skull_mask)
    ct_mask = np.asanyarray(ct.dataobj) > 0
    ct_centre = mask_centroid_ras(ct_mask, ct.affine)
    point = ct_centre
    if point is None:  # no skull interior: measure at the centre of the CT grid
        point = ct.affine[:3, :3] @ ((np.array(ct.shape[:3]) - 1) / 2) + ct.affine[:3, 3]

    warnings = []
    out = os.path.abspath(PETREF2CT_XFM)
    itk = registered = residual_mm = residual_deg = passed = head_ml = None
    if mode != "identity":
        kwargs = dict(registration_parameters)
        head = nib.load(ct_head_mask)
        n_head = int(np.count_nonzero(np.asanyarray(head.dataobj)))
        head_ml = n_head * abs(np.linalg.det(head.affine[:3, :3])) / 1000.0
        if n_head:
            kwargs["fixed_image_masks"] = [ct_head_mask]
        else:
            warnings.append("The CT head mask is empty: PETref to CT registered without a mask")
        # moving = petref, fixed = CT, no initial transform (the header position): the
        # forward transform is Transform(PETREF -> CT).
        result = Registration(
            fixed_image=ct_windowed,
            moving_image=moving,
            output_transform_prefix="petref2ct_",
            **kwargs,
        ).run()
        itk, _ = linear_xfm_files(result.outputs.forward_transforms, "petref2ct_registered.txt")
        registered = np.linalg.inv(lps_to_ras(itk_affine_to_matrix(itk)))
        residual_mm, residual_deg = header_residual(registered, point)

    if mode == "assert":
        passed = bool(residual_mm <= tolerance_mm and residual_deg <= tolerance_deg)
        if not passed:
            warnings.append(
                "A rigid PET-to-CT registration from the image headers moved the PET by "
                f"{residual_mm:.1f} mm and {residual_deg:.1f} degrees at the CT "
                f"skull-interior centroid (tolerance {tolerance_mm:g} mm, {tolerance_deg:g} "
                "degrees): PET and CT do not share a frame of reference (or the CT is not "
                "this session's: check for a swapped file); the registered "
                "Transform(PETref -> CT) was used"
            )
    use_registered = mode == "register" or (mode == "assert" and not passed)
    mode_used = "register" if use_registered else "identity"
    matrix_to_itk_affine(itk_affine_to_matrix(itk) if use_registered else np.eye(4), out)
    if not ct_mask.any():
        warnings.append("No enclosed skull interior was found in the CT")

    qc = {
        "FrameCheckImage": moving_name,
        "mode_requested": mode,
        "mode_used": mode_used,
        "header_residual_mm": residual_mm,
        "header_residual_deg": residual_deg,
        "assertion_passed": passed,
        "tolerance_mm": float(tolerance_mm),
        "tolerance_deg": float(tolerance_deg),
        "reference_point_ras": [float(v) for v in point],
        "ct_centroid_ras": None if ct_centre is None else [float(v) for v in ct_centre],
        "ct_skull_interior_ml": float(ct_mask.sum() * abs(np.linalg.det(ct.affine[:3, :3])))
        / 1000.0,
        "ct_head_ml": head_ml,
        "registered_pet_to_ct_ras": None if registered is None else registered.tolist(),
    }
    qc_json = os.path.abspath("ct_qc.json")
    with open(qc_json, "w") as f:
        json.dump(qc, f, indent=2)
    warnings_json = os.path.abspath("ct_warnings.json")
    with open(warnings_json, "w") as f:
        json.dump([{"stage": "ct", "message": m} for m in warnings], f, indent=2)
    return out, qc_json, warnings_json


# --------------------------------------------------------------------------------------
# Workflow
# --------------------------------------------------------------------------------------


def _function(function: Any, inputs: list[str], outputs: list[str], name: str, **kw) -> pe.Node:
    return pe.Node(
        niu.Function(function=function, input_names=inputs, output_names=outputs), name=name, **kw
    )


def ct_mem_gb(ct_file: str | Path) -> float | None:
    """Memory (GB) of :func:`squeeze_image` on ``ct_file``: the data plus one written copy.

    Read from the header only; None when the file cannot be read (the ``squeeze_ct`` node
    then keeps Nipype's default and reports the unreadable file itself).
    """
    import nibabel as nib

    try:
        img = nib.load(str(ct_file))
        nvox = int(np.prod(img.shape, dtype=np.uint64))
        itemsize = min(np.dtype(img.get_data_dtype()).itemsize, 4)  # float64 -> float32
    except Exception:  # noqa: BLE001 - any unreadable CT
        return None
    return 2 * nvox * itemsize / 1024**3


def _ct_preparation(
    wf: pe.Workflow, cfg: MonkeybizConfig, inputnode: pe.Node, ct_file: str | Path | None
) -> dict[str, pe.Node]:
    """Add the CT preparation (module docstring, steps 1, 2, 3 and 5) to ``wf``.

    Returns:
        ``{"squeeze", "downsample", "window", "skull"}``: the 3D CT, the downsampled CT,
        the windowed CT and the registration's skull-interior mask (on the downsampled
        grid).
    """
    ct_cfg = cfg.settings.ct
    morph = cfg.species.ct_morphology
    squeeze = _function(squeeze_image, ["in_file"], ["out"], "squeeze_ct")
    if ct_file is not None:
        inputnode.inputs.ct = str(ct_file)
        mem = ct_mem_gb(ct_file)
        if mem is not None:
            squeeze._mem_gb = mem
    downsample = _function(downsample_ct, ["in_file", "target_mm"], ["out"], "downsample_ct")
    downsample.inputs.target_mm = float(ct_cfg.downsample_to_mm)
    window = _function(window_ct, ["in_file", "hu_window"], ["out"], "window_ct")
    window.inputs.hu_window = [float(v) for v in ct_cfg.hu_window]
    skull = _function(
        skull_interior_mask,
        ["ct_file", "reference_file", "bone_threshold_hu", "closing_mm", "opening_mm",
         "fallback_hu", "min_interior_ml"],
        ["out", "record"],
        "skull_mask",
        mem_gb=4,
    )
    skull.inputs.bone_threshold_hu = float(ct_cfg.bone_threshold_hu)
    skull.inputs.fallback_hu = [float(t) for t in ct_cfg.bone_threshold_fallback_hu]
    skull.inputs.min_interior_ml = min_skull_interior_ml(cfg)
    skull.inputs.closing_mm = float(morph.skull_closing_mm)
    skull.inputs.opening_mm = float(morph.skull_opening_mm)
    # fmt: off
    wf.connect([
        (inputnode, squeeze, [("ct", "in_file")]),
        (squeeze, downsample, [("out", "in_file")]),
        (downsample, window, [("out", "in_file")]),
        (squeeze, skull, [("out", "ct_file")]),
        (downsample, skull, [("out", "reference_file")]),
    ])
    # fmt: on
    return {"squeeze": squeeze, "downsample": downsample, "window": window, "skull": skull}


def _ct_to_t1w(
    wf: pe.Workflow,
    cfg: MonkeybizConfig,
    inputnode: pe.Node,
    prep: dict[str, pe.Node],
    pet_voxel_mm: float,
    *,
    dof: str | None = None,
    rotations_from: tuple[pe.Node, str] | None = None,
) -> tuple[pe.Node, pe.Node]:
    """Add the CT to T1w registration (module docstring, ``Transform(CT -> T1W)``) to ``wf``.

    Args:
        wf: Workflow the nodes are added to.
        cfg: Loaded configuration.
        inputnode: Node with the ``t1w_preproc`` and ``t1w_brain_mask`` outputs.
        prep: The CT preparation nodes; ``window`` and ``skull`` give ``out``.
        pet_voxel_mm: Mean PET voxel size, the unit of the smoothing sigmas.
        dof: Degrees of freedom (:func:`~monkeybiz.workflows.pet.coreg.registration_parameters`);
            None keeps ``settings.coreg.dof``.
        rotations_from: ``(node, output)`` giving the start rotations (degrees), connected
            to ``ct2t1w_starts`` and ``ct2t1w_select`` instead of :func:`start_rotations`.

    Returns:
        ``(xfm, select)``: the node whose ``forward`` output is
        ``from-ct_to-T1w_mode-image_xfm.txt``, and the node whose ``start`` output is the
        QC record of the chosen start (:func:`select_ct_start`).
    """
    morph = cfg.species.ct_morphology
    ct_cfg = cfg.settings.ct
    fixed_mask = _function(
        dilate_mask, ["in_file", "radius_mm", "out_name"], ["out"], "t1w_mask_dilated"
    )
    fixed_mask.inputs.radius_mm = float(morph.t1w_mask_dilation_mm)
    fixed_mask.inputs.out_name = "t1w_brain_mask_dilated.nii.gz"
    init = _function(
        centroid_init, ["fixed_mask", "moving_mask", "out_name"], ["out"], "ct2t1w_init"
    )
    init.inputs.out_name = "ct2t1w_init.txt"
    rotations = None if rotations_from else start_rotations(cfg)
    starts = _function(
        ct_t1w_starts, ["initial_xfm", "t1w_brain_mask", "rotations_deg"], ["starts"],
        "ct2t1w_starts",
    )
    if rotations_from is None:
        starts.inputs.rotations_deg = rotations
    # antsRegistration: moving = CT, fixed = T1w (so src = CT, dst = T1W), from each start
    # (verbose, for the final metric value).
    params = {**registration_parameters(cfg, dof, pet_voxel_mm=pet_voxel_mm), "verbose": True}
    ct2t1w = pe.MapNode(
        ants.Registration(**params, output_transform_prefix="ct2t1w_"),
        iterfield=["initial_moving_transform"],
        name="ct2t1w_registration",
        n_procs=RIGID_NUM_THREADS,
    )
    select = _function(
        select_ct_start,
        ["forward_transforms", "metric_values", "rotations_deg", "min_improvement",
         "ct_skull_mask", "t1w_preproc", "t1w_brain_mask", "min_dice", "skull_interior"],
        ["forward_transforms", "start"],
        "ct2t1w_select",
    )  # fmt: skip
    if rotations_from is None:
        select.inputs.rotations_deg = rotations
    select.inputs.min_improvement = float(ct_cfg.t1w_start_min_improvement)
    select.inputs.min_dice = float(morph.min_skull_brain_dice)
    ct2t1w_xfm = _function(
        linear_xfm_files,
        ["forward_transforms", "forward_name", "inverse_name", "kind"],
        ["forward", "inverse"],
        "ct2t1w_xfm",
    )
    ct2t1w_xfm.inputs.forward_name = CT2ANAT_XFM
    ct2t1w_xfm.inputs.inverse_name = None
    ct2t1w_xfm.inputs.kind = kind_of_dof(dof or cfg.settings.coreg.dof)
    # fmt: off
    wf.connect([
        (inputnode, fixed_mask, [("t1w_brain_mask", "in_file")]),
        (inputnode, init, [("t1w_brain_mask", "fixed_mask")]),
        (prep["skull"], init, [("out", "moving_mask")]),
        (init, starts, [("out", "initial_xfm")]),
        (inputnode, starts, [("t1w_brain_mask", "t1w_brain_mask")]),
        (inputnode, ct2t1w, [("t1w_preproc", "fixed_image")]),
        (prep["window"], ct2t1w, [("out", "moving_image")]),
        (fixed_mask, ct2t1w, [("out", "fixed_image_masks")]),
        (starts, ct2t1w, [("starts", "initial_moving_transform")]),
        (ct2t1w, select, [("forward_transforms", "forward_transforms"),
                          ("metric_value", "metric_values")]),
        (prep["skull"], select, [("out", "ct_skull_mask"), ("record", "skull_interior")]),
        (inputnode, select, [("t1w_preproc", "t1w_preproc"),
                             ("t1w_brain_mask", "t1w_brain_mask")]),
        (select, ct2t1w_xfm, [("forward_transforms", "forward_transforms")]),
    ])
    # fmt: on
    if rotations_from is not None:
        node, output = rotations_from
        wf.connect([
            (node, starts, [(output, "rotations_deg")]),
            (node, select, [(output, "rotations_deg")]),
        ])  # fmt: skip
    return ct2t1w_xfm, select


def init_ct_coreg_wf(
    cfg: MonkeybizConfig,
    *,
    pet_voxel_mm: float,
    ct_file: str | Path | None = None,
    ct2t1w_precomputed: bool = False,
    omp_nthreads: int = 1,
    name: str = "ct_coreg_wf",
) -> pe.Workflow:
    """Build the CT workflow: ``Transform(PETREF -> CT)`` and ``Transform(CT -> T1W)``.

    Inputs (``inputnode``):
        ct: Same-session CT (3D, or 3D with a trailing singleton dimension), in HU.
        petref: PET reference image.
        twa: Time-weighted average of the whole PET series on the petref grid (the
            moving image of the frame check; module docstring).
        t1w_preproc: Bias-corrected whole-head T1w.
        t1w_brain_mask: T1w brain mask.
        ct2t1w_xfm: Only with ``ct2t1w_precomputed``: the ``Transform(CT -> T1W)`` file
            the anatomical workflow registered for this CT (:func:`init_ct_t1w_wf`).

    Outputs (``outputnode``):
        petref2ct_xfm: ``from-petref_to-ct_mode-image_xfm.txt``, ``Transform(PETREF -> CT)``.
        ct2t1w_xfm: ``from-ct_to-T1w_mode-image_xfm.txt``, ``Transform(CT -> T1W)``
            (rigid, or affine with ``settings.coreg.dof: affine``).
        ct_preproc: The 3D, downsampled, windowed CT the registrations used.
        ct_skull_mask: CT skull-interior mask on the ``ct_preproc`` grid.
        qc_json: ``ct_qc.json`` (module docstring).
        warnings_json: ``ct_warnings.json`` (module docstring).

    Args:
        cfg: Loaded configuration (``settings.ct``, ``settings.coreg``,
            ``species.ct_morphology``).
        pet_voxel_mm: Mean PET voxel size from the PET header
            (:func:`~monkeybiz.workflows.pet.coreg.pet_voxel_size_mm`), the unit of the
            smoothing sigmas.
        ct_file: The CT, when known at build time: set as ``inputnode.ct`` and used to
            declare the memory of ``squeeze_ct`` (:func:`ct_mem_gb`).
        ct2t1w_precomputed: True when the anatomical workflow already registered this CT
            to the T1w with the same parameters (the CT of its brain-mask clip,
            :mod:`monkeybiz.workflows.anat.brainmask`): ``inputnode.ct2t1w_xfm`` is passed
            through instead of registering again.
        omp_nthreads: Unused: both registrations are single-threaded (module
            docstring); kept so that every workflow builder takes it.
        name: Workflow name.

    Returns:
        The workflow, with ``wf.registry`` holding the two CT transforms.

    Raises:
        ValueError: ``settings.ct.available`` is false (the caller must not build this
            workflow then), or an unknown ``frame_of_reference``.
    """
    ct_cfg = cfg.settings.ct
    if not ct_cfg.available:
        raise ValueError("settings.ct.available is false: no CT may be used")
    if ct_cfg.frame_of_reference not in MODES:
        raise ValueError(f"settings.ct.frame_of_reference must be one of {MODES}")
    # the frame check: always rigid
    reg_params = rigid_registration_parameters(cfg, pet_voxel_mm=pet_voxel_mm)
    kind = coreg_kind(cfg)
    morph = cfg.species.ct_morphology

    from monkeybiz.utils.boilerplate import ct_frame_desc, ct_t1w_desc

    wf = pe.Workflow(name=name)
    wf.__desc__ = ct_t1w_desc(cfg) + "\n\n" + ct_frame_desc(cfg)

    fields = [*INPUT_FIELDS, *(["ct2t1w_xfm"] if ct2t1w_precomputed else [])]
    inputnode = pe.Node(niu.IdentityInterface(fields=fields), name="inputnode")
    outputnode = pe.Node(niu.IdentityInterface(fields=OUTPUT_FIELDS), name="outputnode")

    prep = _ct_preparation(wf, cfg, inputnode, ct_file)
    head = _function(
        ct_head_mask,
        ["ct_file", "petref", "body_threshold_hu", "dilation_mm"],
        ["out"],
        "head_mask",
    )
    head.inputs.body_threshold_hu = float(ct_cfg.body_threshold_hu)
    head.inputs.dilation_mm = float(morph.ct_head_dilation_mm)

    petref2ct = _function(
        pet_to_ct_transform,
        [
            "mode",
            "petref",
            "ct_windowed",
            "ct_skull_mask",
            "ct_head_mask",
            "tolerance_mm",
            "tolerance_deg",
            "registration_parameters",
            "moving",
            "moving_name",
        ],
        ["xfm", "qc_json", "warnings_json"],
        "petref2ct",
        n_procs=RIGID_NUM_THREADS,
    )
    petref2ct.inputs.moving_name = FRAME_CHECK_IMAGE
    petref2ct.inputs.mode = ct_cfg.frame_of_reference
    petref2ct.inputs.tolerance_mm = float(ct_cfg.header_tolerance_mm)
    petref2ct.inputs.tolerance_deg = float(ct_cfg.header_tolerance_deg)
    petref2ct.inputs.registration_parameters = reg_params

    # fmt: off
    wf.connect([
        (inputnode, petref2ct, [("petref", "petref"), ("twa", "moving")]),
        (prep["window"], petref2ct, [("out", "ct_windowed")]),
        (prep["skull"], petref2ct, [("out", "ct_skull_mask")]),
        (prep["downsample"], head, [("out", "ct_file")]),
        (inputnode, head, [("petref", "petref")]),
        (head, petref2ct, [("out", "ct_head_mask")]),
        (petref2ct, outputnode, [("xfm", "petref2ct_xfm"),
                                 ("warnings_json", "warnings_json")]),
        (prep["window"], outputnode, [("out", "ct_preproc")]),
        (prep["skull"], outputnode, [("out", "ct_skull_mask")]),
    ])
    # fmt: on
    if ct2t1w_precomputed:
        wf.connect(inputnode, "ct2t1w_xfm", outputnode, "ct2t1w_xfm")
    else:
        ct2t1w_xfm, select = _ct_to_t1w(wf, cfg, inputnode, prep, pet_voxel_mm)
        wf.connect(ct2t1w_xfm, "forward", outputnode, "ct2t1w_xfm")
    # ct_qc.json with the chosen start of the CT to T1w registration (null when the
    # anatomical workflow registered this CT: its start is in brainmask_qc.json)
    merge_qc = _function(merge_ct_qc, ["qc_json", "ct2t1w_start"], ["out"], "ct_qc")
    wf.connect(petref2ct, "qc_json", merge_qc, "qc_json")
    if ct2t1w_precomputed:
        merge_qc.inputs.ct2t1w_start = None
    else:
        wf.connect(select, "start", merge_qc, "ct2t1w_start")
    wf.connect(merge_qc, "out", outputnode, "qc_json")

    wf.registry = TransformRegistry()
    # PETref -> CT: moving petref, fixed CT (identity or registered); CT -> T1w: moving
    # CT, fixed T1w (registered here, or by the anatomical workflow with the same
    # parameters and passed through).
    wf.registry.add(rigid_transform(PETREF, CT, WorkflowOutput("outputnode", "petref2ct_xfm")))
    wf.registry.add(rigid_transform(CT, T1W, WorkflowOutput("outputnode", "ct2t1w_xfm"), kind))
    return wf


#: Outputs of :func:`init_ct_t1w_wf`.
CT_T1W_OUTPUT_FIELDS = [
    "ct2t1w_xfm", "ct2t1w_start", "ct_3d", "ct_grid", "ct_preproc", "ct_skull_mask",
]


def init_ct_t1w_wf(
    cfg: MonkeybizConfig,
    *,
    pet_voxel_mm: float,
    ct_file: str | Path | None = None,
    name: str = "ct_t1w_wf",
) -> pe.Workflow:
    """The CT preparation and the CT to T1w registration alone, for the anatomical workflow.

    The same nodes and registration parameters as :func:`init_ct_coreg_wf`, without the
    PETref to CT frame check; the PET workflow of that session reuses the transform
    (``ct2t1w_precomputed``). Its fixed mask is the tissue-refined brain mask (dilated by
    ``species.ct_morphology.t1w_mask_dilation_mm``), where the other sessions register
    against the final, clipped mask: the dilation makes the difference small, but the
    transforms are not bitwise those the PET workflow would compute.

    Inputs (``inputnode``): ``ct``, ``t1w_preproc``, ``t1w_brain_mask``.

    Outputs (``outputnode``): ``ct2t1w_xfm`` (``Transform(CT -> T1W)``), ``ct2t1w_start``
    (the QC record of its chosen start, :func:`select_ct_start`), ``ct_3d`` (the
    CT as 3D, original grid), ``ct_grid`` (the downsampled CT, the grid of the skull
    masks), ``ct_preproc`` (windowed) and ``ct_skull_mask`` (the registration's skull
    interior).

    Args:
        cfg: Loaded configuration.
        pet_voxel_mm: Voxel size of the session's PET (the unit of the smoothing
            sigmas, :func:`~monkeybiz.workflows.pet.coreg.rigid_registration_parameters`).
        ct_file: The CT (set as ``inputnode.ct``).
        name: Workflow name.

    Returns:
        The workflow; ``wf.registry`` holds ``Transform(CT -> T1W)`` at
        ``WorkflowOutput("outputnode", "ct2t1w_xfm")`` (moving CT, fixed T1w).
    """
    wf = pe.Workflow(name=name)
    inputnode = pe.Node(
        niu.IdentityInterface(fields=["ct", "t1w_preproc", "t1w_brain_mask"]), name="inputnode"
    )
    outputnode = pe.Node(niu.IdentityInterface(fields=CT_T1W_OUTPUT_FIELDS), name="outputnode")
    prep = _ct_preparation(wf, cfg, inputnode, ct_file)
    ct2t1w_xfm, select = _ct_to_t1w(wf, cfg, inputnode, prep, pet_voxel_mm)
    # fmt: off
    wf.connect([
        (ct2t1w_xfm, outputnode, [("forward", "ct2t1w_xfm")]),
        (select, outputnode, [("start", "ct2t1w_start")]),
        (prep["squeeze"], outputnode, [("out", "ct_3d")]),
        (prep["downsample"], outputnode, [("out", "ct_grid")]),
        (prep["window"], outputnode, [("out", "ct_preproc")]),
        (prep["skull"], outputnode, [("out", "ct_skull_mask")]),
    ])
    # fmt: on
    wf.registry = TransformRegistry()
    wf.registry.add(
        rigid_transform(CT, T1W, WorkflowOutput("outputnode", "ct2t1w_xfm"), coreg_kind(cfg))
    )
    return wf
