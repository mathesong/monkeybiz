"""Scores, guards, ranking and the shape prefilter for surrogate T1w donors.

A subject with PET and CT but no MR receives a surrogate T1w from the donor animal whose
braincase best matches the subject's CT skull. Each donor in the pool is registered to the
target CT (the bridge, target CT world to donor T1w world); this module scores the result
with pure numpy and scipy, so the registration code (and its tests) stay separate.

Scores, computed in donor T1w space:

- **Cavity surface distance** (``cavity_surface_distance_mm``, the default ranking):
  the mean symmetric surface distance in mm between the target's cranial cavity carried
  into donor space and the donor's brain mask (:func:`surface_distance_mm`). Lower is
  better. It measures shape: how far, on average, one boundary lies from the other.
- **Cavity Dice** (``cavity_dice``, the alternative ranking ``rank_by: dice``): the
  volume overlap of the same two masks (:func:`dice`).
- **Skull Dice** and **skull to brain volume ratio**: the target's skull interior
  against the donor brain mask, the same quantities as the CT skull check of the PET to
  T1w coregistration. They are guards (:func:`guard_reasons`), not ranking scores, with
  the species limits ``ct_morphology.min_skull_brain_dice`` and
  ``ct_morphology.skull_to_brain_volume_ratio``.
- **Bridge scale** (:func:`bridge_scale`): the isotropic donor-to-target scale and its
  anisotropy, guarded by ``surrogate.scale_range`` and ``surrogate.max_anisotropy``.
- **Bone correlation** (:func:`bone_correlation`): for CT-to-CT bridges only, the
  correlation of the two CTs within the bone, a tiebreak.

Why the cavity is ranked and not the skull interior: the skull interior the registration
uses is truncated at the skull base and the orbits (it holds less than the whole brain),
so a surface distance on it would measure the
truncation, not the shape of the braincase. The cranial cavity
(:func:`target_cranial_cavity`) is the closed skull interior with the neck canal and the
face passages cut off, the same machinery that clips the T1w brain mask to the CT
(:func:`~monkeybiz.workflows.anat.brainmask.cavity_on_grid`), seeded at the skull
interior instead of a brain mask, since the target has no brain mask.

The shape prefilter (:func:`shape_descriptor`, :func:`keep_candidates`) compares
scale-free principal-axis shapes of the skull interiors, so a large pool can be cut to the
``k`` most similar shapes before any registration; size differences are left to the
registration's scale.

Every limit is an argument: the values live in the settings schema and the species
definition.
"""

from __future__ import annotations

import numpy as np

from monkeybiz.workflows.anat.brainmask import _most_overlapping, cavity_on_grid
from monkeybiz.workflows.pet.coreg import scale_factors

#: ``rank_by`` values and the row key each one sorts on (``True``: larger is better).
RANK_KEYS = {
    "cavity_surface_distance": ("cavity_surface_distance_mm", False),
    "dice": ("cavity_dice", True),
}
#: Status of a candidate whose registration failed (its reason is kept as given).
REGISTRATION_FAILED = "registration failed"
#: Guard message when the target CT and the donor brain do not overlap at all.
NO_OVERLAP = "no overlap between the target CT and the donor brain"


def target_cranial_cavity(
    closed_interior: np.ndarray,
    skull_interior: np.ndarray,
    zooms: tuple[float, ...],
    opening_mm: float,
    working_mm: float,
    regrowth_mm: float,
) -> tuple[np.ndarray, str | None]:
    """The target's cranial cavity, seeded at its skull interior.

    The skull interior plays the brain mask's role in the existing machinery: the
    component of ``closed_interior`` overlapping it most is the closed interior,
    :func:`~monkeybiz.workflows.anat.brainmask.cavity_on_grid` cuts the cavity from it
    (seeded at the skull-interior centroid, else the component overlapping it most),
    and the cavity's component overlapping the skull interior most is kept.

    Args:
        closed_interior: Boolean closed skull interior of the target CT.
        skull_interior: Boolean skull interior on the same grid (the seed).
        zooms: Voxel size in mm per axis.
        opening_mm: Radius of the opening in mm (species
            ``brain_mask_refinement.cavity_opening_mm``).
        working_mm: Working resolution in mm of the cavity computation.
        regrowth_mm: Geodesic regrowth of the eroded core in mm (species
            ``brain_mask_refinement.cavity_regrowth_mm``).

    Returns:
        ``(cavity, None)``, or ``(skull_interior, reason)`` when no cavity is found, so a
        truncated CT still ranks and its table says why.
    """
    skull = np.asarray(skull_interior, dtype=bool)
    closed = _most_overlapping(np.asarray(closed_interior, dtype=bool), skull)
    if not closed.any():
        why = "the closed interior does not overlap the skull interior"
    else:
        cavity, why = cavity_on_grid(closed, skull, zooms, opening_mm, working_mm, regrowth_mm)
        if cavity is not None:
            cavity = _most_overlapping(cavity, skull)
            if cavity.any():
                return cavity, None
            why = "the cavity does not overlap the skull interior"
    return skull, f"no cranial cavity ({why}); the skull interior is used"


def _boundary(mask: np.ndarray) -> np.ndarray:
    """Boundary voxels of ``mask``: the mask minus its erosion with a face cross."""
    from scipy import ndimage

    cross = ndimage.generate_binary_structure(3, 1)
    return mask & ~ndimage.binary_erosion(mask, structure=cross)


def surface_distance_mm(a: np.ndarray, b: np.ndarray, zooms: tuple[float, ...]) -> float | None:
    """Mean symmetric surface distance in mm between two boolean masks on one grid.

    The boundary of each mask is the mask minus its erosion with a face cross; each
    boundary voxel of one mask contributes its Euclidean distance (in mm, ``zooms``) to
    the nearest boundary voxel of the other, and the result is the sum of both
    directions over the total number of boundary voxels.

    Args:
        a: Boolean mask.
        b: Boolean mask on the same grid.
        zooms: Voxel size in mm per axis.

    Returns:
        The distance, 0.0 for identical masks, or None when either mask is empty.
    """
    from scipy import ndimage

    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if not a.any() or not b.any():
        return None
    sampling = [float(z) for z in zooms[:3]]
    ba, bb = _boundary(a), _boundary(b)
    d_to_b = ndimage.distance_transform_edt(~bb, sampling=sampling)[ba]
    d_to_a = ndimage.distance_transform_edt(~ba, sampling=sampling)[bb]
    return float((d_to_b.sum() + d_to_a.sum()) / (d_to_b.size + d_to_a.size))


def dice(a: np.ndarray, b: np.ndarray) -> float | None:
    """Dice overlap of two boolean masks.

    Args:
        a: Boolean mask.
        b: Boolean mask on the same grid.

    Returns:
        ``2 |a & b| / (|a| + |b|)``, or None when either mask is empty.
    """
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    na, nb = int(np.count_nonzero(a)), int(np.count_nonzero(b))
    if na == 0 or nb == 0:
        return None
    return float(2.0 * np.count_nonzero(a & b) / (na + nb))


def bridge_scale(ct_to_t1w_ras: np.ndarray) -> tuple[float, list[float], float]:
    """Donor-to-target scale of a bridge.

    Args:
        ct_to_t1w_ras: 4x4 RAS point map ``M`` from target CT world to donor T1w world.

    Returns:
        ``(scale, factors, anisotropy)``: the cube root of ``|det|`` of the linear part
        of ``inv(M)`` (surrogate size over donor size), the singular values of that part
        (largest first, :func:`~monkeybiz.workflows.pet.coreg.scale_factors`) and the
        largest over the smallest of them.
    """
    inverse = np.linalg.inv(np.asarray(ct_to_t1w_ras, dtype=float))
    factors = scale_factors(inverse)
    scale = float(abs(np.linalg.det(inverse[:3, :3])) ** (1.0 / 3.0))
    return scale, factors, float(max(factors) / min(factors))


def bone_correlation(moving: np.ndarray, fixed: np.ndarray, bone: np.ndarray) -> float | None:
    """Pearson correlation of two images within a boolean bone mask.

    Returns:
        The correlation, or None when the mask has fewer than two voxels, either image is
        constant there or a value is not finite.
    """
    bone = np.asarray(bone, dtype=bool)
    if np.count_nonzero(bone) < 2:
        return None
    m = np.asarray(moving, dtype=float)[bone]
    f = np.asarray(fixed, dtype=float)[bone]
    if not (np.isfinite(m).all() and np.isfinite(f).all()):
        return None
    m, f = m - m.mean(), f - f.mean()
    denominator = float(np.sqrt((m * m).sum() * (f * f).sum()))
    if denominator == 0.0:
        return None
    return float((m * f).sum() / denominator)


def guard_reasons(
    row: dict,
    *,
    min_dice: float,
    volume_ratio: list[float],
    scale_range: list[float],
    max_anisotropy: float,
    transform: str,
) -> list[str]:
    """Why a registered candidate row is rejected (empty when it passes every guard).

    The guards, in order: skull Dice at least ``min_dice``; skull to brain volume ratio
    within ``volume_ratio``; scale within ``scale_range``; for ``transform == "affine"``
    only, anisotropy at most ``max_anisotropy``. A row with no skull Dice or no cavity
    surface distance (the masks do not overlap or one is empty) gives the no-overlap
    message in place of the Dice guard; a non-finite value counts as missing there and
    as outside its range in the other guards. Rows whose registration failed are not passed
    here (the caller keeps their reason).

    Args:
        row: Candidate row (keys ``skull_dice``, ``skull_volume_ratio``, ``scale``,
            ``anisotropy``, ``cavity_surface_distance_mm``).
        min_dice: Species ``ct_morphology.min_skull_brain_dice``.
        volume_ratio: Species ``ct_morphology.skull_to_brain_volume_ratio`` ``[lo, hi]``.
        scale_range: Settings ``surrogate.scale_range`` ``[lo, hi]``.
        max_anisotropy: Settings ``surrogate.max_anisotropy``.
        transform: Settings ``surrogate.transform`` (``"similarity"`` or ``"affine"``).

    Returns:
        The guard messages, in the order above.
    """
    reasons = []
    d = row.get("skull_dice")
    if not _finite(d) or not _finite(row.get("cavity_surface_distance_mm")):
        reasons.append(NO_OVERLAP)
    elif d < min_dice:
        reasons.append(f"skull Dice {d:.3f} below species ct_morphology.min_skull_brain_dice "
                       f"{min_dice:g}")  # fmt: skip
    r = row.get("skull_volume_ratio")
    lo, hi = volume_ratio
    if r is not None and not (_finite(r) and lo <= r <= hi):
        reasons.append(f"skull to brain volume ratio {r:.2f} outside species "
                       f"ct_morphology.skull_to_brain_volume_ratio [{lo:g}, {hi:g}]")  # fmt: skip
    s = row.get("scale")
    lo, hi = scale_range
    if s is not None and not (_finite(s) and lo <= s <= hi):
        reasons.append(f"scale {s:.3f} outside surrogate.scale_range [{lo:g}, {hi:g}]")
    a = row.get("anisotropy")
    if transform == "affine" and a is not None and not (_finite(a) and a <= max_anisotropy):
        reasons.append(f"anisotropy {a:.3f} above surrogate.max_anisotropy {max_anisotropy:g}")
    return reasons


def _finite(value) -> bool:
    """True for a finite number (None and NaN are not)."""
    return value is not None and bool(np.isfinite(float(value)))


def _is_accepted(row: dict) -> bool:
    return bool(row.get("accepted")) and row.get("status") != REGISTRATION_FAILED


def rank_candidates(rows: list[dict], rank_by: str) -> list[dict]:
    """Rank candidate rows; returns new rows, the input is not changed.

    Accepted rows come first, sorted by ``cavity_surface_distance_mm`` ascending
    (``rank_by == "cavity_surface_distance"``) or ``cavity_dice`` descending
    (``"dice"``), ties by ``bone_correlation`` descending (None last), then ``index``;
    they get ``rank`` 1..n and ``chosen`` true only on rank 1. Rejected rows (by the
    guards or ``registration failed``) follow in ``index`` order with ``rank`` None,
    ``chosen`` false and their ``reason`` unchanged. An accepted row with a missing or
    non-finite score sorts after every finite one.

    Args:
        rows: Candidate rows (keys ``index``, ``accepted``, ``status``, the rank key and
            ``bone_correlation``).
        rank_by: ``"cavity_surface_distance"`` or ``"dice"`` (settings
            ``surrogate.rank_by``).

    Returns:
        New rows, accepted first in rank order, with ``rank`` and ``chosen`` set.

    Raises:
        ValueError: ``rank_by`` is not a known ranking.
    """
    if rank_by not in RANK_KEYS:
        raise ValueError(f"rank_by {rank_by!r} is not one of {sorted(RANK_KEYS)}")
    key, larger_is_better = RANK_KEYS[rank_by]

    def order(row: dict) -> tuple:
        value = float(row[key]) if _finite(row.get(key)) else np.inf
        if larger_is_better and np.isfinite(value):
            value = -value
        bone = row.get("bone_correlation")
        return (value, not _finite(bone), -float(bone) if _finite(bone) else 0.0,
                row["index"])  # fmt: skip

    accepted = sorted((dict(r) for r in rows if _is_accepted(r)), key=order)
    rejected = sorted((dict(r) for r in rows if not _is_accepted(r)), key=lambda r: r["index"])
    for rank, row in enumerate(accepted, start=1):
        row["rank"], row["chosen"] = rank, rank == 1
    for row in rejected:
        row["rank"], row["chosen"] = None, False
    return accepted + rejected


def shape_descriptor(mask: np.ndarray, zooms: tuple[float, ...]) -> np.ndarray:
    """Scale-free principal-axis shape of a boolean mask.

    The square roots of the eigenvalues of the covariance of the mask's voxel
    coordinates in mm (``zooms``), largest first, divided by their geometric mean, so
    two masks of the same shape and different size have the same descriptor.

    Args:
        mask: Boolean 3D mask.
        zooms: Voxel size in mm per axis.

    Returns:
        The three descriptor values, or three NaN when the mask has no extent along
        some axis (empty, a single voxel, a one-voxel slab or line).
    """
    ndim = 3  # spatial axes
    undefined = np.full(ndim, np.nan)
    coords = np.argwhere(np.asarray(mask, dtype=bool))
    if coords.shape[0] <= ndim:
        return undefined
    coords = coords * np.array([float(z) for z in zooms[:ndim]])
    eigenvalues = np.linalg.eigvalsh(np.cov(coords, rowvar=False))
    # an eigenvalue within rounding error of zero (relative to the largest) is a flat axis
    if not eigenvalues.min() > np.finfo(float).eps * ndim * eigenvalues.max():
        return undefined
    axes = np.sqrt(eigenvalues)[::-1]
    mean = np.exp(np.log(axes).mean())
    if not (np.isfinite(mean) and mean > 0):
        return undefined
    return axes / mean


def keep_candidates(target: np.ndarray, donors: list[np.ndarray], k: int) -> list[int]:
    """Indices of the ``k`` donors whose shape descriptor is nearest the target's.

    Nearest by Euclidean distance between descriptors, ties by index; a non-finite
    distance (an undefined descriptor) sorts after every finite one, so a non-finite
    target keeps the first ``k`` donors by index.

    Args:
        target: The target's :func:`shape_descriptor`.
        donors: The donors' descriptors, in pool order.
        k: How many donors to keep.

    Returns:
        The kept indices in index order; all of them when ``k`` is at least the number
        of donors.
    """
    target = np.asarray(target, dtype=float)
    distances = [float(np.linalg.norm(np.asarray(d, dtype=float) - target)) for d in donors]
    distances = [d if np.isfinite(d) else np.inf for d in distances]
    nearest = sorted(range(len(donors)), key=lambda i: (distances[i], i))[:k]
    return sorted(nearest)
