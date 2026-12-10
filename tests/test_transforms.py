"""Tests for the transform registry and the ITK/LTA conversions.

The synthetic images have non-axis-aligned sform/qform (15 degree rotations about two
axes), anisotropic non-unit voxels and non-zero origins. A known rigid transform ``RIGID``
maps ``src`` world (RAS) points to ``dst`` world points; landmark voxels of ``src`` are
pushed through every conversion and must land where ``RIGID`` says, to 1e-6 mm. LPS
coordinates are computed independently here (negate x and y) so that a wrong axis
convention inside ``convert`` cannot cancel itself out.
"""

import shutil
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from monkeybiz.transforms.convert import (
    is_proper_rotation,
    itk_affine_to_matrix,
    itk_affines_to_matrices,
    lps_to_ras,
    lta_to_matrix,
    matrix_to_itk_affine,
    matrix_to_lta,
    point_map_ras,
    ras_to_lps,
    transform_points,
)
from monkeybiz.transforms.registry import (
    CT,
    NMT,
    PETORIG,
    PETREF,
    T1W,
    NotInvertible,
    NotLabelSafe,
    Space,
    Transform,
    TransformNotFound,
    TransformRegistry,
)

SRC, MID, DST = Space("src"), Space("mid"), Space("dst")


def rotation(axis: int, degrees: float) -> np.ndarray:
    """4x4 rotation about world axis 0 (x), 1 (y) or 2 (z)."""
    a = np.deg2rad(degrees)
    i, j = [k for k in range(3) if k != axis]
    R = np.eye(4)
    R[i, i] = R[j, j] = np.cos(a)
    R[i, j], R[j, i] = -np.sin(a), np.sin(a)
    return R


def rigid(rx: float, ry: float, rz: float, t: tuple[float, float, float]) -> np.ndarray:
    M = rotation(2, rz) @ rotation(1, ry) @ rotation(0, rx)
    M[:3, 3] = t
    return M


def grid_affine(rot: np.ndarray, zooms, shape, centre) -> np.ndarray:
    """Voxel-to-RAS affine with rotation ``rot``, voxel sizes ``zooms``, centred on ``centre``."""
    A = rot.copy()
    A[:3, :3] = rot[:3, :3] * np.asarray(zooms, float)
    A[:3, 3] = np.asarray(centre, float) - A[:3, :3] @ ((np.asarray(shape) - 1) / 2)
    return A


def make_image(affine: np.ndarray, shape, data=None) -> nib.Nifti1Image:
    img = nib.Nifti1Image(np.zeros(shape, np.float32) if data is None else data, affine)
    img.set_sform(affine, code=1)
    img.set_qform(affine, code=1)
    return img


SRC_SHAPE, DST_SHAPE = (48, 40, 32), (60, 56, 50)
SRC_AFFINE = grid_affine(
    rotation(0, 15) @ rotation(2, 15), (1.2, 1.5, 2.0), SRC_SHAPE, (5.0, -10.0, 8.0)
)
DST_AFFINE = grid_affine(
    rotation(1, 15) @ rotation(2, -15), (1.0, 1.1, 0.9), DST_SHAPE, (8.0, -6.0, 10.0)
)
LANDMARKS_IJK = np.array([[3, 5, 2], [40, 33, 25], [10, 30, 28]])
LANDMARKS_SRC = transform_points(SRC_AFFINE, LANDMARKS_IJK)
RIGID = rigid(10.0, -7.0, 20.0, (4.0, -6.5, 3.25))  # src RAS points -> dst RAS points
MIN_VOXEL = 0.9  # smallest voxel edge of either grid, mm
TOL = 1e-6


def lps(xyz: np.ndarray) -> np.ndarray:
    """RAS points to LPS points, written out independently of ``convert``."""
    return np.asarray(xyz) * np.array([-1.0, -1.0, 1.0])


def flipped(M: np.ndarray) -> np.ndarray:
    """``M`` with an injected axis flip: the first column of the rotation negated."""
    F = M.copy()
    F[:3, 0] *= -1
    return F


def write_itk(M_ras: np.ndarray, path: Path, centre=None) -> Transform:
    """Write the ITK file of ``Transform(SRC, DST)`` whose RAS point map is ``M_ras``."""
    matrix_to_itk_affine(ras_to_lps(np.linalg.inv(M_ras)), path, centre=centre)
    return Transform(SRC, DST, path, "rigid", "itk", invertible=True, label_safe=True)


def write_lta(M_ras: np.ndarray, path: Path) -> Transform:
    src, dst = make_image(SRC_AFFINE, SRC_SHAPE), make_image(DST_AFFINE, DST_SHAPE)
    matrix_to_lta(M_ras, src, dst, path)
    return Transform(SRC, DST, path, "rigid", "lta", invertible=True, label_safe=True)


def via_itk(M: np.ndarray, tmp_path: Path) -> np.ndarray:
    return point_map_ras(write_itk(M, tmp_path / "xfm.txt", centre=(3.0, -2.0, 11.0)))


def via_lta(M: np.ndarray, tmp_path: Path) -> np.ndarray:
    return point_map_ras(write_lta(M, tmp_path / "xfm.lta"))


def via_lps(M: np.ndarray, tmp_path: Path) -> np.ndarray:
    return lps_to_ras(ras_to_lps(M))


ROUTES = pytest.mark.parametrize("route", [via_itk, via_lta, via_lps], ids=["itk", "lta", "lps"])


# --- conventions -------------------------------------------------------------------------


def test_synthetic_grids_are_oblique_and_anisotropic():
    for A in (SRC_AFFINE, DST_AFFINE):
        zooms = np.linalg.norm(A[:3, :3], axis=0)
        assert len(set(np.round(zooms, 6))) == 3 and not np.allclose(zooms, 1)
        assert np.count_nonzero(np.abs(A[:3, :3] / zooms) > 1e-9) > 5  # not axis aligned
        assert np.linalg.norm(A[:3, 3]) > 1
    assert np.allclose(make_image(SRC_AFFINE, SRC_SHAPE).get_qform(), SRC_AFFINE, atol=1e-4)


def test_ras_to_lps_negates_x_and_y():
    T = np.eye(4)
    T[:3, 3] = [1.0, 2.0, 3.0]
    assert np.allclose(ras_to_lps(T)[:3, 3], [-1.0, -2.0, 3.0])
    M_lps = ras_to_lps(RIGID)
    assert np.allclose(
        transform_points(M_lps, lps(LANDMARKS_SRC)),
        lps(transform_points(RIGID, LANDMARKS_SRC)),
        atol=TOL,
    )
    assert np.allclose(lps_to_ras(M_lps), RIGID, atol=1e-12)


def test_transform_points_single_and_many():
    many = transform_points(RIGID, LANDMARKS_SRC)
    assert many.shape == (3, 3)
    assert np.allclose(transform_points(RIGID, LANDMARKS_SRC[1]), many[1])


@ROUTES
def test_landmarks_round_trip(route, tmp_path):
    expected = transform_points(RIGID, LANDMARKS_SRC)
    M = route(RIGID, tmp_path)
    err = np.linalg.norm(transform_points(M, LANDMARKS_SRC) - expected, axis=1)
    assert err.max() < TOL
    assert is_proper_rotation(M)


@ROUTES
def test_axis_flip_is_detected(route, tmp_path):
    expected = transform_points(RIGID, LANDMARKS_SRC)
    M = route(flipped(RIGID), tmp_path)
    err = np.linalg.norm(transform_points(M, LANDMARKS_SRC) - expected, axis=1)
    assert err.min() > MIN_VOXEL, err
    assert not is_proper_rotation(M)


def test_is_proper_rotation():
    assert is_proper_rotation(RIGID)
    assert not is_proper_rotation(flipped(RIGID))
    assert not is_proper_rotation(np.diag([1.0, 1.0, 1.1, 1.0]))  # scaling is not rigid


# --- ITK text files ----------------------------------------------------------------------


def test_itk_file_is_the_inverse_point_map_in_lps(tmp_path):
    """The ITK file of Transform(src, dst) maps dst LPS points to src LPS points."""
    t = write_itk(RIGID, tmp_path / "xfm.txt")
    M_lps = itk_affine_to_matrix(t.path)
    dst_points = transform_points(RIGID, LANDMARKS_SRC)
    assert np.allclose(transform_points(M_lps, lps(dst_points)), lps(LANDMARKS_SRC), atol=TOL)
    text = t.path.read_text()
    assert "Transform: MatrixOffsetTransformBase_double_3_3" in text
    assert text.startswith("#Insight Transform File V1.0\n#Transform 0\n")


def test_itk_centre_of_rotation(tmp_path):
    """offset = translation + centre - A @ centre, checked on a hand-written file."""
    A = rigid(5.0, 12.0, -30.0, (0, 0, 0))[:3, :3]
    t, c = np.array([1.0, -2.0, 0.5]), np.array([10.0, -20.0, 30.0])
    path = tmp_path / "centred.txt"
    path.write_text(
        "#Insight Transform File V1.0\n#Transform 0\nTransform: AffineTransform_double_3_3\n"
        f"Parameters: {' '.join(repr(float(v)) for v in [*A.ravel(), *t])}\n"
        f"FixedParameters: {' '.join(repr(float(v)) for v in c)}\n"
    )
    M = itk_affine_to_matrix(path)
    x = np.array([7.0, 8.0, -9.0])
    assert np.allclose(transform_points(M, x), A @ (x - c) + t + c, atol=1e-12)
    out = tmp_path / "rewritten.txt"
    matrix_to_itk_affine(M, out, centre=c)
    assert out.read_text().splitlines()[-1] == "FixedParameters: 10 -20 30"
    assert np.allclose(itk_affine_to_matrix(out), M, atol=1e-12)


def test_petprep_style_multi_transform_file(tmp_path):
    path = tmp_path / "hmc.txt"
    block = (
        "#Transform {i}\nTransform: AffineTransform_float_3_3\n"
        "Parameters: 1 0 0 0 1 0 0 0 1 {i} 0 0\nFixedParameters: 0 0 0\n"
    )
    path.write_text(
        "#Insight Transform File V1.0\n" + "\n".join(block.format(i=i) for i in (0, 1))
    )
    frames = itk_affines_to_matrices(path)
    assert [m[0, 3] for m in frames] == [0.0, 1.0]
    with pytest.raises(ValueError, match="2 transforms"):
        itk_affine_to_matrix(path)


def test_itk_rejects_unsupported_type(tmp_path):
    path = tmp_path / "euler.txt"
    path.write_text("Transform: Euler3DTransform_double_3_3\nParameters: 0 0 0 0 0 0\n")
    with pytest.raises(ValueError, match="unsupported"):
        itk_affines_to_matrices(path)


# --- LTA files ---------------------------------------------------------------------------


def test_lta_geometry_matches_nifti_affines(tmp_path):
    """Rewrite our LTA as type 0 (vox2vox) and read it back through the stored geometry."""
    path = tmp_path / "xfm.lta"
    write_lta(RIGID, path)
    vox2vox = np.linalg.inv(DST_AFFINE) @ RIGID @ SRC_AFFINE
    lines = path.read_text().splitlines()
    lines[0] = "type      = 0 # LINEAR_VOX_TO_VOX"
    lines[5:9] = [" ".join(f"{v:.15e}" for v in row) for row in vox2vox]
    path.write_text("\n".join(lines) + "\n")
    assert np.allclose(lta_to_matrix(path), RIGID, atol=TOL)


def test_itk_and_lta_agree_on_the_same_transform(tmp_path):
    M_itk = point_map_ras(write_itk(RIGID, tmp_path / "xfm.txt"))
    M_lta = point_map_ras(write_lta(RIGID, tmp_path / "xfm.lta"))
    assert np.allclose(M_itk, M_lta, atol=TOL)


# --- registry ----------------------------------------------------------------------------


def xfm(src, dst, name, kind="rigid", convention="itk", invertible=True, label_safe=True):
    return Transform(src, dst, Path(name), kind, convention, invertible, label_safe)


def test_space_constants():
    assert [s.name for s in (PETORIG, PETREF, CT, T1W, NMT)] == [
        "PETorig",
        "PETref",
        "CT",
        "T1w",
        "NMT31Sym",
    ]


def test_compose_lists_the_last_hop_first():
    reg = TransformRegistry()
    reg.add(xfm(PETREF, T1W, "petref2t1w.txt"))
    reg.add(xfm(T1W, NMT, "t1w2nmt.h5", kind="nonlinear", invertible=False))
    # Command-line order: the last hop (T1w to NMT) first, see the registry docstring.
    assert reg.compose([PETREF, T1W, NMT]) == [
        (Path("t1w2nmt.h5"), False),
        (Path("petref2t1w.txt"), False),
    ]


def test_compose_through_reversed_transform_sets_inverse_flag():
    reg = TransformRegistry()
    reg.add(xfm(T1W, PETREF, "t1w2petref.txt"))
    reg.add(xfm(T1W, NMT, "t1w2nmt.h5", kind="nonlinear", invertible=False))
    assert reg.compose([PETREF, T1W, NMT]) == [
        (Path("t1w2nmt.h5"), False),
        (Path("t1w2petref.txt"), True),
    ]
    assert reg.compose([T1W, PETREF]) == [(Path("t1w2petref.txt"), False)]


def test_compose_prefers_the_stored_direction():
    reg = TransformRegistry()
    reg.add(xfm(T1W, NMT, "t1w2nmt.h5", kind="nonlinear", invertible=False))
    reg.add(xfm(NMT, T1W, "nmt2t1w.h5", kind="nonlinear", invertible=False))
    assert reg.compose([NMT, T1W]) == [(Path("nmt2t1w.h5"), False)]


def test_non_invertible_in_reverse_raises():
    reg = TransformRegistry()
    reg.add(xfm(T1W, NMT, "t1w2nmt.h5", kind="nonlinear", invertible=False))
    with pytest.raises(NotInvertible, match="t1w2nmt.h5"):
        reg.compose([NMT, T1W])


def test_missing_transform_raises():
    reg = TransformRegistry()
    reg.add(xfm(PETREF, CT, "petref2ct.txt"))
    with pytest.raises(TransformNotFound, match="CT and T1w"):
        reg.compose([PETREF, CT, T1W])
    with pytest.raises(TransformNotFound):
        reg.get(CT, PETREF)
    assert reg.get(PETREF, CT).path == Path("petref2ct.txt")
    with pytest.raises(ValueError, match="at least two"):
        reg.compose([PETREF])


def test_compose_for_labels_refuses_unsafe_transform():
    reg = TransformRegistry()
    reg.add(xfm(PETREF, T1W, "petref2t1w.txt"))
    reg.add(xfm(T1W, NMT, "t1w2nmt.h5", kind="nonlinear", invertible=False, label_safe=False))
    assert reg.compose_for_labels([PETREF, T1W]) == [(Path("petref2t1w.txt"), False)]
    with pytest.raises(NotLabelSafe, match="t1w2nmt.h5"):
        reg.compose_for_labels([PETREF, T1W, NMT])


def test_registry_rejects_bad_transforms():
    reg = TransformRegistry()
    reg.add(xfm(PETREF, T1W, "a.txt"))
    with pytest.raises(ValueError, match="already registered"):
        reg.add(xfm(PETREF, T1W, "b.txt"))
    with pytest.raises(ValueError, match="itself"):
        xfm(T1W, T1W, "c.txt")
    with pytest.raises(ValueError, match="separate Transform"):
        xfm(T1W, NMT, "d.h5", kind="nonlinear", invertible=True)


def test_transforms_lists_every_registered_transform():
    reg = TransformRegistry()
    assert reg.transforms() == []
    a, b = xfm(PETREF, T1W, "petref2t1w.txt"), xfm(T1W, NMT, "t1w2nmt.txt")
    reg.add(a)
    reg.add(b)
    assert reg.transforms() == [a, b]
    reg.transforms().clear()  # a copy: the registry is unchanged
    assert reg.transforms() == [a, b]


def test_update_merges_and_rejects_duplicates():
    anat, pet = TransformRegistry(), TransformRegistry()
    anat.add(xfm(T1W, NMT, "t1w2nmt.h5", kind="nonlinear", invertible=False))
    pet.add(xfm(PETREF, T1W, "petref2t1w.txt"))
    pet.update(anat)
    assert pet.compose([PETREF, T1W, NMT]) == [
        (Path("t1w2nmt.h5"), False),
        (Path("petref2t1w.txt"), False),
    ]
    assert len(anat.transforms()) == 1
    with pytest.raises(ValueError, match="already registered"):
        pet.update(anat)


def test_compose_refuses_formats_ants_cannot_apply():
    reg = TransformRegistry()
    reg.add(xfm(PETORIG, PETREF, "hmc.txt", kind="per-frame-rigid"))
    reg.add(xfm(PETREF, CT, "petref2ct.lta", convention="lta"))
    with pytest.raises(ValueError, match="per-frame-rigid"):
        reg.compose([PETORIG, PETREF])
    with pytest.raises(ValueError, match="lta"):
        reg.compose([PETREF, CT])


# --- external tools (skipped when absent) ------------------------------------------------

needs_lta_convert = pytest.mark.skipif(
    shutil.which("lta_convert") is None, reason="FreeSurfer lta_convert not on PATH"
)
needs_ants = pytest.mark.skipif(
    shutil.which("antsApplyTransforms") is None, reason="ANTs not on PATH"
)


def run(cmd: str) -> None:
    """Run a command line (the test paths contain no spaces)."""
    subprocess.run(cmd.split(), check=True, capture_output=True, text=True)


@needs_lta_convert
def test_lta_convert_round_trip(tmp_path):
    src, dst = tmp_path / "src.nii.gz", tmp_path / "dst.nii.gz"
    make_image(SRC_AFFINE, SRC_SHAPE).to_filename(src)
    make_image(DST_AFFINE, DST_SHAPE).to_filename(dst)
    ours_lta, ours_itk = tmp_path / "ours.lta", tmp_path / "ours.txt"
    matrix_to_lta(RIGID, src, dst, ours_lta)
    write_itk(RIGID, ours_itk)  # lta_convert --initk ignores the centre (FreeSurfer 7.4.1)

    run(f"lta_convert --inlta {ours_lta} --outlta {tmp_path / 'fs.lta'}")
    assert np.allclose(lta_to_matrix(tmp_path / "fs.lta"), RIGID, atol=TOL)
    # FreeSurfer's ITK file for our LTA is our ITK file for the same Transform(src, dst).
    run(f"lta_convert --inlta {ours_lta} --outitk {tmp_path / 'fs.txt'}")
    assert np.allclose(
        itk_affine_to_matrix(tmp_path / "fs.txt"), itk_affine_to_matrix(ours_itk), atol=TOL
    )
    run(f"lta_convert --initk {ours_itk} --src {src} --trg {dst} --outlta {tmp_path / 'k.lta'}")
    assert np.allclose(lta_to_matrix(tmp_path / "k.lta"), RIGID, atol=1e-5)  # float32
    # Type 0 (vox2vox) goes through the volume geometry we wrote; FreeSurfer keeps
    # geometry in float32, hence the looser tolerance.
    run(f"lta_convert --inlta {ours_lta} --outlta {tmp_path / 'v.lta'} --ltavox2vox")
    assert "LINEAR_VOX_TO_VOX" in (tmp_path / "v.lta").read_text()
    assert np.allclose(lta_to_matrix(tmp_path / "v.lta"), RIGID, atol=1e-4)


@needs_ants
def test_ants_points_follow_the_itk_file(tmp_path):
    """antsApplyTransformsToPoints applies the file's point map: dst LPS to src LPS."""
    t = write_itk(RIGID, tmp_path / "xfm.txt", centre=(3.0, -2.0, 11.0))
    dst_points = transform_points(RIGID, LANDMARKS_SRC)
    header = "x,y,z,t\n"
    (tmp_path / "in.csv").write_text(
        header + "".join(f"{x:.17g},{y:.17g},{z:.17g},0\n" for x, y, z in lps(dst_points))
    )
    run(f"antsApplyTransformsToPoints -d 3 -i {tmp_path}/in.csv -o {tmp_path}/out.csv -t {t.path}")
    out = np.loadtxt(tmp_path / "out.csv", delimiter=",", skiprows=1)[:, :3]
    assert np.allclose(out, lps(LANDMARKS_SRC), atol=1e-4)
    assert np.allclose(
        out, transform_points(itk_affine_to_matrix(t.path), lps(dst_points)), atol=1e-4
    )


@needs_ants
def test_ants_writes_mat_we_can_read(tmp_path):
    t = write_itk(RIGID, tmp_path / "xfm.txt", centre=(3.0, -2.0, 11.0))
    make_image(DST_AFFINE, DST_SHAPE).to_filename(tmp_path / "dst.nii.gz")
    dst = tmp_path / "dst.nii.gz"
    run(f"antsApplyTransforms -d 3 -i {dst} -r {dst} -t {t.path} -o Linear[{tmp_path}/xfm.mat]")
    assert np.allclose(
        itk_affine_to_matrix(tmp_path / "xfm.mat"), itk_affine_to_matrix(t.path), atol=1e-6
    )


def blob_image(centre_ijk, sigma_mm: float = 2.5) -> nib.Nifti1Image:
    """A Gaussian blob on the src grid, centred on a landmark voxel."""
    ijk = np.indices(SRC_SHAPE).reshape(3, -1).T
    d = transform_points(SRC_AFFINE, ijk) - transform_points(SRC_AFFINE, centre_ijk)
    data = np.exp(-(d**2).sum(1) / (2 * sigma_mm**2)).reshape(SRC_SHAPE).astype(np.float32)
    return make_image(SRC_AFFINE, SRC_SHAPE, data)


def resample(tmp_path: Path, transforms: list[tuple[Path, bool]]) -> np.ndarray:
    """Resample the blob onto the dst grid with antsApplyTransforms; return its centroid."""
    ts = " ".join(f"-t [{path},1]" if inverse else f"-t {path}" for path, inverse in transforms)
    run(
        f"antsApplyTransforms -d 3 -e 0 -n Linear -i {tmp_path}/blob.nii.gz"
        f" -r {tmp_path}/dst.nii.gz -o {tmp_path}/out.nii.gz {ts}"
    )
    data = np.asarray(nib.load(tmp_path / "out.nii.gz").dataobj)
    ijk = np.indices(DST_SHAPE).reshape(3, -1).T
    w = data.reshape(-1)
    return (transform_points(DST_AFFINE, ijk) * w[:, None]).sum(0) / w.sum()


BLOB_IJK = np.array([22, 18, 15])


@needs_ants
def test_ants_resamples_src_into_dst_with_registry_transform(tmp_path):
    """compose([src, dst]) resamples a src image so the landmark lands at RIGID(x)."""
    blob_image(BLOB_IJK).to_filename(tmp_path / "blob.nii.gz")
    make_image(DST_AFFINE, DST_SHAPE).to_filename(tmp_path / "dst.nii.gz")
    reg = TransformRegistry()
    reg.add(write_itk(RIGID, tmp_path / "xfm.txt", centre=(3.0, -2.0, 11.0)))
    expected = transform_points(RIGID, transform_points(SRC_AFFINE, BLOB_IJK))
    offset_from_centre = (
        transform_points(np.linalg.inv(DST_AFFINE), expected) - np.subtract(DST_SHAPE, 1) / 2
    )
    assert np.all(np.abs(offset_from_centre) < 15)  # well inside the dst grid

    transforms = reg.compose([SRC, DST])
    assert transforms == [(tmp_path / "xfm.txt", False)]
    assert np.linalg.norm(resample(tmp_path, transforms) - expected) < 0.25
    # The opposite direction lands far away, so the check above really tests direction.
    wrong = resample(tmp_path, [(tmp_path / "xfm.txt", True)])
    assert np.linalg.norm(wrong - expected) > 5


@needs_ants
def test_ants_two_hop_order_and_inverse_flag(tmp_path):
    """compose([src, mid, dst]) with the second hop stored reversed and non-zero centre."""
    blob_image(BLOB_IJK).to_filename(tmp_path / "blob.nii.gz")
    make_image(DST_AFFINE, DST_SHAPE).to_filename(tmp_path / "dst.nii.gz")
    M_sm = rigid(0.0, 0.0, 35.0, (6.0, 0.0, 0.0))  # src -> mid
    M_md = rigid(35.0, 0.0, 0.0, (0.0, -6.0, 3.0))  # mid -> dst
    reg = TransformRegistry()
    matrix_to_itk_affine(ras_to_lps(np.linalg.inv(M_sm)), tmp_path / "sm.txt")
    reg.add(Transform(SRC, MID, tmp_path / "sm.txt", "rigid", "itk", True, True))
    # Stored as Transform(dst, mid): its ITK file maps mid points to dst points.
    matrix_to_itk_affine(ras_to_lps(M_md), tmp_path / "dm.txt", centre=(-4.0, 6.0, 2.0))
    reg.add(Transform(DST, MID, tmp_path / "dm.txt", "rigid", "itk", True, True))

    transforms = reg.compose([SRC, MID, DST])
    assert transforms == [(tmp_path / "dm.txt", True), (tmp_path / "sm.txt", False)]
    x = transform_points(SRC_AFFINE, BLOB_IJK)
    expected = transform_points(M_md @ M_sm, x)
    assert np.linalg.norm(resample(tmp_path, transforms) - expected) < 0.25
    # The hops do not commute, so the reversed list lands elsewhere.
    assert np.linalg.norm(transform_points(M_sm @ M_md, x) - expected) > 4
    assert np.linalg.norm(resample(tmp_path, transforms[::-1]) - expected) > 4


@needs_ants
def test_compose_multi_transform_in_registry_order(tmp_path):
    """The CT initialisation of the coregistration, pinned numerically (fast).

    ``compose([PETREF, CT, T1W])`` of the coregistration's CT chain, fed in list order to
    ``ComposeMultiTransform`` (as ``init_pet_coreg_wf`` does), must give the ITK matrix
    ``ITK(PETref -> CT) @ ITK(CT -> T1w)``: the point map T1w -> CT -> PETref, the
    resampling direction of ``Transform(PETREF -> T1W)``. Two non-commuting rigids, so
    the wrong order gives a different matrix.
    """
    from nipype.interfaces.ants import ComposeMultiTransform

    from monkeybiz.workflows.pet.coreg import ct_chain_registry

    pet_to_ct = rigid(10.0, -5.0, 20.0, (4.0, -7.0, 12.0))  # RAS point maps
    ct_to_t1w = rigid(-15.0, 8.0, 3.0, (-9.0, 2.0, 5.0))
    a, b = tmp_path / "petref2ct.txt", tmp_path / "ct2t1w.txt"
    matrix_to_itk_affine(ras_to_lps(np.linalg.inv(pet_to_ct)), a)
    matrix_to_itk_affine(ras_to_lps(np.linalg.inv(ct_to_t1w)), b)
    chain = ct_chain_registry(a, b).compose([PETREF, CT, T1W])
    assert chain == [(b, False), (a, False)]  # antsApplyTransforms order: last hop first

    out = ComposeMultiTransform(
        dimension=3,
        transforms=[str(p) for p, _ in chain],
        output_transform=str(tmp_path / "petref2t1w_init.txt"),
    ).run().outputs.output_transform
    A, B = itk_affine_to_matrix(a), itk_affine_to_matrix(b)
    assert not np.allclose(A @ B, B @ A, atol=1e-3)  # the order matters
    assert np.allclose(itk_affine_to_matrix(out), A @ B, atol=1e-4)
    assert np.allclose(
        np.linalg.inv(lps_to_ras(itk_affine_to_matrix(out))), ct_to_t1w @ pet_to_ct, atol=1e-4
    )
