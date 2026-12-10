"""Tests for the surrogate scores, guards, ranking and shape prefilter (pure numpy)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from monkeybiz.workflows.anat.surrogate_scores import (
    NO_OVERLAP,
    bone_correlation,
    bridge_scale,
    dice,
    guard_reasons,
    keep_candidates,
    rank_candidates,
    shape_descriptor,
    surface_distance_mm,
    target_cranial_cavity,
)


def _grid_mm(shape, zooms):
    """World coordinates (mm) of every voxel centre, one array per axis."""
    return [np.arange(n) * float(z) for n, z in zip(shape, zooms, strict=True)]


def _ellipsoid(shape=(64, 72, 60), centre=None, semi=(20, 25, 18), zooms=(1, 1, 1)):
    """Boolean ellipsoid with semi-axes ``semi`` (mm) centred at ``centre`` (mm)."""
    if centre is None:
        centre = [n * float(z) / 2 for n, z in zip(shape, zooms, strict=True)]
    x, y, z = np.meshgrid(*_grid_mm(shape, zooms), indexing="ij")
    return (((x - centre[0]) / semi[0]) ** 2 + ((y - centre[1]) / semi[1]) ** 2
            + ((z - centre[2]) / semi[2]) ** 2) <= 1.0  # fmt: skip


def _ball(shape, centre, radius_mm, zooms):
    """Boolean ball of ``radius_mm`` centred at ``centre`` (mm)."""
    return _ellipsoid(shape, centre, (radius_mm,) * 3, zooms)


def _row(index, csd=1.0, skull_dice=0.9, ratio=0.9, scale=1.0, bone=None, aniso=1.0):
    """A registered candidate row with the given scores."""
    return {
        "index": index, "donor": {"Subject": f"sub-d{index}"}, "bridge": "ct-to-t1w",
        "scale": scale, "scale_factors": [scale] * 3, "anisotropy": aniso,
        "cavity_surface_distance_mm": csd,
        "cavity_dice": None if csd is None else 1.0 - csd / 10.0,
        "skull_dice": skull_dice, "skull_volume_ratio": ratio, "bone_correlation": bone,
        "metric": -0.5, "status": "registered", "accepted": None, "reason": "",
        "rank": None, "chosen": False, "bridge_xfm": None,
    }  # fmt: skip


def test_surface_distance_of_concentric_balls():
    z = (1.0, 1.0, 1.0)
    a, b = _ball((60,) * 3, (30,) * 3, 10, z), _ball((60,) * 3, (30,) * 3, 12, z)
    assert surface_distance_mm(a, a, z) == 0.0
    assert surface_distance_mm(a, b, z) == pytest.approx(2.0, abs=0.5)
    assert surface_distance_mm(a, np.zeros_like(a), z) is None


def test_surface_distance_is_in_mm_on_anisotropic_grids():
    z = (1.0, 1.0, 2.0)
    shape = (60, 60, 30)
    a, b = _ball(shape, (30,) * 3, 10, z), _ball(shape, (30,) * 3, 12, z)
    assert surface_distance_mm(a, b, z) == pytest.approx(2.0, abs=0.5)
    assert surface_distance_mm(b, a, z) == pytest.approx(surface_distance_mm(a, b, z))


def test_dice_and_scale():
    a = _ball((40,) * 3, (20,) * 3, 8, (1, 1, 1))
    assert dice(a, a) == 1.0 and dice(a, np.zeros_like(a)) is None
    M = np.diag([1.05, 1.05, 1.05, 1.0])  # target CT world -> donor T1w world
    scale, factors, aniso = bridge_scale(M)
    assert scale == pytest.approx(1 / 1.05) and aniso == pytest.approx(1.0)
    assert factors == pytest.approx([1 / 1.05] * 3)


def test_bridge_scale_anisotropy():
    M = np.diag([1.0, 1.25, 0.8, 1.0])
    M[:3, 3] = [5.0, -3.0, 2.0]  # a translation does not change the scale
    scale, factors, aniso = bridge_scale(M)
    assert scale == pytest.approx(1.0)
    assert factors == pytest.approx([1.25, 1.0, 0.8])
    assert aniso == pytest.approx(1.25 / 0.8)


def test_bone_correlation():
    rng = np.random.default_rng(0)
    fixed = rng.normal(size=(10, 10, 10))
    bone = np.zeros(fixed.shape, dtype=bool)
    bone[2:8, 2:8, 2:8] = True
    assert bone_correlation(2 * fixed + 1, fixed, bone) == pytest.approx(1.0)
    assert bone_correlation(-fixed, fixed, bone) == pytest.approx(-1.0)
    assert bone_correlation(fixed, fixed, np.zeros_like(bone)) is None
    assert bone_correlation(np.ones_like(fixed), fixed, bone) is None


def _cavity_phantom():
    """Closed interior (ellipsoid and a neck tube), skull interior, and the parts."""
    shape, zooms = (64, 72, 96), (1, 1, 1)
    centre = (32.0, 36.0, 60.0)
    semi = (20.0, 25.0, 18.0)
    ellipsoid = _ellipsoid(shape, centre, semi, zooms)
    x, y, z = np.meshgrid(*_grid_mm(shape, zooms), indexing="ij")
    bottom = centre[2] - semi[2]
    radial = np.hypot(x - centre[0], y - centre[1])
    tube = (radial <= 6.0) & (z <= centre[2]) & (z >= bottom - 30.0)
    skull = _ellipsoid(shape, centre, tuple(s - 2.0 for s in semi), zooms)
    return ellipsoid | tube, skull, ellipsoid, tube & ~ellipsoid, z, bottom


def test_target_cavity_cuts_the_neck_and_is_seeded_at_the_skull_interior():
    # closed interior: ellipsoid (semi-axes 20, 25, 18 mm) plus a 6 mm radius tube 30 mm down;
    # skull interior: the ellipsoid shrunk by 2 mm; opening 8 mm, working grid 1 mm
    closed, skull, ellipsoid, tube_only, z, bottom = _cavity_phantom()
    cavity, reason = target_cranial_cavity(closed, skull, (1, 1, 1), 8.0, 1.0, 16.0)
    assert reason is None
    assert cavity[tuple(np.rint(ndimage.center_of_mass(skull)).astype(int))]
    assert cavity[ellipsoid].mean() > 0.95
    # the regrowth reaches at most regrowth_mm down the cut passage: the tube beyond
    # that length is cut off, and most of the tube is not in the cavity
    beyond = tube_only & (z < bottom - 16.0)
    assert beyond.any() and cavity[beyond].mean() < 0.1
    assert cavity[tube_only].mean() < 0.5
    assert not (cavity & ~closed).any()


def test_target_cavity_falls_back_to_the_skull_interior():
    _, skull, *_ = _cavity_phantom()
    cavity, reason = target_cranial_cavity(np.zeros_like(skull), skull, (1, 1, 1), 8.0, 1.0,
                                           16.0)  # fmt: skip
    assert np.array_equal(cavity, skull) and "skull interior is used" in reason


def test_target_cavity_falls_back_when_the_erosion_empties_the_interior():
    _, skull, *_ = _cavity_phantom()
    cavity, reason = target_cranial_cavity(skull, skull, (1, 1, 1), 40.0, 1.0, 40.0)
    assert np.array_equal(cavity, skull)
    assert reason.startswith("no cranial cavity (") and "is empty" in reason


def test_guards_and_ranking():
    rows = [_row(1, csd=1.2, skull_dice=0.90, ratio=0.9, scale=0.95),
            _row(2, csd=0.8, skull_dice=0.70, ratio=0.9, scale=0.95),   # Dice guard
            _row(3, csd=0.9, skull_dice=0.88, ratio=0.9, scale=0.70),   # scale guard
            _row(4, csd=0.9, skull_dice=0.91, ratio=0.9, scale=1.00, bone=0.5),
            _row(5, csd=0.9, skull_dice=0.91, ratio=0.9, scale=1.00, bone=0.7)]  # fmt: skip
    for r in rows:
        reasons = guard_reasons(r, min_dice=0.8, volume_ratio=[0.8, 1.1],
                                scale_range=[0.8, 1.25], max_anisotropy=1.15,
                                transform="similarity")  # fmt: skip
        r["accepted"], r["reason"] = not reasons, "; ".join(reasons)
    ranked = rank_candidates(rows, "cavity_surface_distance")
    assert [r["index"] for r in ranked] == [5, 4, 1, 2, 3]
    failed = {**_row(6), "status": "registration failed", "accepted": False,
              "reason": "registration failed: RuntimeError: x"}  # fmt: skip
    ranked = rank_candidates([*rows, failed], "cavity_surface_distance")
    assert ranked[-1]["index"] == 6 and ranked[-1]["rank"] is None
    assert ranked[-1]["reason"] == "registration failed: RuntimeError: x"
    assert [r["rank"] for r in ranked] == [1, 2, 3, None, None, None]
    assert [r["chosen"] for r in ranked] == [True, False, False, False, False, False]
    assert ranked[3]["reason"].startswith("skull Dice 0.700 below")
    assert ranked[4]["reason"] == "scale 0.700 outside surrogate.scale_range [0.8, 1.25]"
    assert [r["index"] for r in rank_candidates(rows, "dice")][:3] == [5, 4, 1]  # by cavity_dice
    assert rows[0]["rank"] is None  # the input rows are not changed


def test_guard_messages():
    row = _row(1, skull_dice=0.5, ratio=1.3, scale=1.4, aniso=1.3)
    assert guard_reasons(row, min_dice=0.8, volume_ratio=[0.8, 1.1], scale_range=[0.8, 1.25],
                         max_anisotropy=1.15, transform="affine") == [
        "skull Dice 0.500 below species ct_morphology.min_skull_brain_dice 0.8",
        "skull to brain volume ratio 1.30 outside species "
        "ct_morphology.skull_to_brain_volume_ratio [0.8, 1.1]",
        "scale 1.400 outside surrogate.scale_range [0.8, 1.25]",
        "anisotropy 1.300 above surrogate.max_anisotropy 1.15",
    ]  # fmt: skip
    none = _row(2, csd=None, skull_dice=None)
    assert guard_reasons(none, min_dice=0.8, volume_ratio=[0.8, 1.1], scale_range=[0.8, 1.25],
                         max_anisotropy=1.15, transform="similarity") == [
        "no overlap between the target CT and the donor brain"]  # fmt: skip


def test_anisotropy_guard_only_for_affine():
    row = _row(1, aniso=1.3)
    kw = {"min_dice": 0.8, "volume_ratio": [0.8, 1.1], "scale_range": [0.8, 1.25],
          "max_anisotropy": 1.15}  # fmt: skip
    assert guard_reasons(row, transform="similarity", **kw) == []
    assert guard_reasons(row, transform="affine", **kw) == [
        "anisotropy 1.300 above surrogate.max_anisotropy 1.15"]
    assert guard_reasons(_row(2, aniso=1.1), transform="affine", **kw) == []


def test_rank_candidates_rejects_an_unknown_rank_by():
    with pytest.raises(ValueError, match="rank_by"):
        rank_candidates([_row(1)], "volume")


def test_shape_prefilter_ignores_size():
    shape = (80, 96, 72)
    target = shape_descriptor(_ellipsoid(shape, semi=(20, 25, 18)), (1, 1, 1))
    donors = [shape_descriptor(_ellipsoid(shape, semi=s), (1, 1, 1)) for s in
              [(10, 12.5, 9), (20, 20, 20), (30, 37.5, 27)]]  # half size, sphere, 1.5x size
    assert keep_candidates(target, donors, 2) == [0, 2]
    assert np.prod(target) == pytest.approx(1.0)
    assert list(target) == sorted(target, reverse=True)


def test_shape_descriptor_is_in_mm():
    # the same 20 mm ball on a 1 mm and on a (1, 1, 2) mm grid is a sphere in both
    iso = shape_descriptor(_ball((48,) * 3, (24,) * 3, 20, (1, 1, 1)), (1, 1, 1))
    aniso = shape_descriptor(_ball((48, 48, 24), (24,) * 3, 20, (1, 1, 2)), (1, 1, 2))
    assert iso == pytest.approx([1, 1, 1], abs=0.02)
    assert aniso == pytest.approx([1, 1, 1], abs=0.05)


def test_keep_candidates_ties_and_small_pools():
    target = np.array([1.2, 1.0, 0.8])
    donors = [np.array([1.0, 1.0, 1.0]), target.copy(), target.copy(), np.array([1.0, 1.0, 1.0])]
    assert keep_candidates(target, donors, 1) == [1]
    assert keep_candidates(target, donors, 3) == [0, 1, 2]
    assert keep_candidates(target, donors, 10) == [0, 1, 2, 3]


def test_shape_descriptor_of_degenerate_masks_is_undefined():
    z = (1, 1, 1)
    empty = np.zeros((10, 10, 10), dtype=bool)
    single = empty.copy()
    single[5, 5, 5] = True
    slab = empty.copy()
    slab[:, :, 5] = True
    tilted = np.zeros((20, 20, 20), dtype=bool)
    for i in range(20):
        tilted[i, :, i] = True  # a one-voxel plane not aligned with the axes
    for mask in (empty, single, slab, tilted):
        d = shape_descriptor(mask, z)
        assert d.shape == (3,) and np.isnan(d).all()


def test_keep_candidates_puts_undefined_descriptors_last():
    target = np.array([1.2, 1.0, 0.8])
    nan = np.full(3, np.nan)
    donors = [nan, np.array([1.0, 1.0, 1.0]), np.array([2.0, 1.0, 0.5]), target.copy()]
    assert keep_candidates(target, donors, 3) == [1, 2, 3]
    assert keep_candidates(target, donors, 4) == [0, 1, 2, 3]
    assert keep_candidates(nan, donors, 2) == [0, 1]


def test_guards_reject_non_finite_values():
    kw = {"min_dice": 0.8, "volume_ratio": [0.8, 1.1], "scale_range": [0.8, 1.25],
          "max_anisotropy": 1.15, "transform": "affine"}  # fmt: skip
    nan = float("nan")
    assert guard_reasons(_row(1, skull_dice=nan), **kw) == [NO_OVERLAP]
    assert guard_reasons(_row(2, csd=nan), **kw) == [NO_OVERLAP]
    assert guard_reasons(_row(3, ratio=nan), **kw) == [
        "skull to brain volume ratio nan outside species "
        "ct_morphology.skull_to_brain_volume_ratio [0.8, 1.1]"]
    assert guard_reasons(_row(4, scale=nan), **kw) == [
        "scale nan outside surrogate.scale_range [0.8, 1.25]"]
    assert guard_reasons(_row(5, aniso=nan), **kw) == [
        "anisotropy nan above surrogate.max_anisotropy 1.15"]


def test_rank_candidates_puts_non_finite_scores_last():
    rows = [_row(1, csd=float("nan")), _row(2, csd=1.5), _row(3, csd=1.0)]
    rows[0]["cavity_dice"] = float("nan")
    for r in rows:
        r["accepted"] = True
    assert [r["index"] for r in rank_candidates(rows, "cavity_surface_distance")] == [3, 2, 1]
    assert [r["index"] for r in rank_candidates(rows, "dice")] == [3, 2, 1]
