"""Synthetic PET-BIDS dataset with exactly known geometry, kinetics, motion and volumes.

``make_synthetic(out_dir, seed, motion, units)`` writes one subject (``sub-01``), one
session (``ses-01``) with a T1w, a CT (BEP024 ``ct/`` layout, listed in ``.bidsignore``)
and a 12-frame PET, plus ``participants.tsv`` and ``sub-01_sessions.tsv`` (both with a
``weight`` column in kg), ``truth.json`` and truth label images under ``truth/``. Run it as
a script with ``python tests/make_synthetic.py OUT_DIR [--seed N] [--no-motion]
[--units Bq/mL]``.

Geometry
--------
All coordinates are world (RAS, mm). The phantom is a set of nested axis-aligned
ellipsoids defined in the *PET world*, the world of the PET and CT headers with the head
in its reference position (frame 1, which is also the CT position). PET and CT share one
grid and one affine (axis aligned, off-centre origin, head not centred in the grid).

The PET and CT headers mimic a real small-animal PET/CT scanner: voxels are
stored LAS (negative x and y direction cosines, the world stays RAS), the PET header's
fourth zoom is 0, and the CT is 4D with a trailing singleton dimension and a non-zero
fourth zoom. Only the storage order changes; every world-space quantity in the truth is
independent of it.

The T1w has its own oblique grid (64 cubed, 1 mm, direction cosines ``Rz(7) @ Rx(10)``)
and its own world. Without any offset the two worlds would coincide (the compartments
live in one common coordinate system); on top of that a known rigid offset
``pet_to_t1w_true`` (5 degrees about an oblique axis through the head centre, then 4 mm)
is imposed, so a PET-world point ``x`` sits at ``pet_to_t1w_true @ x`` in the T1w world.
The T1w is rendered by pulling every T1w voxel back to the PET world through the inverse.

Kinetics and noise
------------------
Each compartment has an analytic TAC (blood-like gamma-variate peak with bi-exponential
washout, specific-binding slow rise, reference fast rise to a plateau, near-zero
background). The truth TACs are exact frame averages (``scipy.integrate.quad`` over each
frame divided by its duration). The PET is built from 3x3x3-supersampled partial-volume
fractions blurred by a Gaussian PSF, so voxel values differ from the truth TACs near
boundaries. Noise is Gaussian with variance ``NOISE_VARIANCE_SCALE * value / duration``
and clipped at zero, so short early frames are visibly noisy.

Motion
------
Frames 5 to 12 are rigidly moved (``MOTION_PARAMS``; rotation about the head centre,
abrupt step between frames 8 and 9) by resampling the noiseless reference-position frame
with ``scipy.ndimage.affine_transform`` before the noise is added. Frames without motion
are not resampled, and the noise draws do not depend on ``motion``, so frame 1 (and every
unmoved frame) is bit-identical between ``motion=True`` and ``motion=False``.

Reproducibility: all randomness comes from ``numpy.random.default_rng(seed)`` in a fixed
order, and gzip streams carry no timestamp, so a given seed yields identical bytes.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy import integrate, ndimage

from monkeybiz.transforms.convert import is_proper_rotation, transform_points

# --------------------------------------------------------------------------------------
# Constants: every number the phantom uses lives here.
# --------------------------------------------------------------------------------------

SUBJECT = "01"
SESSION = "01"
TRACER_LABEL = "18FSYNTH"

# Head centre in the PET world (reference position). Rotations of the motion and of the
# PET-to-T1w offset are about this point.
HEAD_CENTRE_RAS = np.array([4.0, -12.0, 20.0])

# PET and CT grid (shared): axis aligned, the grid centre deliberately off the head centre.
PET_SHAPE = (48, 48, 48)
PET_VOXEL_MM = 1.5
PET_GRID_CENTRE_OFFSET_MM = np.array([1.3, -2.1, 0.7])  # grid centre minus head centre
PET_PSF_FWHM_MM = 2.0
PET_SUPERSAMPLE = 3  # sub-voxels per axis for partial-volume fractions (PET and CT)

# T1w grid: oblique direction cosines Rz(T1W_ROT_Z_DEG) @ Rx(T1W_ROT_X_DEG), 1 mm voxels.
T1W_SHAPE = (64, 64, 64)
T1W_VOXEL_MM = 1.0
T1W_ROT_X_DEG = 10.0
T1W_ROT_Z_DEG = 7.0
T1W_GRID_CENTRE_OFFSET_MM = np.array([0.6, -0.9, 0.4])  # in T1w world, from mapped head centre
T1W_SUPERSAMPLE = 2  # sub-voxels per axis for partial-volume intensities
T1W_NOISE_SD = 15.0
# Multiplicative bias field 1 + gx * dx/L + gz * dz/L + q * (r/L)^2 in PET-world offsets
# from the head centre, L = T1W_BIAS_LENGTH_MM.
T1W_BIAS_GRADIENT = np.array([0.08, 0.0, -0.06])
T1W_BIAS_QUADRATIC = 0.04
T1W_BIAS_LENGTH_MM = 30.0

# CT
CT_NOISE_SD_HU = 8.0
CT_FOURTH_ZOOM = 30.58  # as in a real CT header (644 x 644 x 880 x 1)

# Scanner-mimicking header details (see the module docstring).
STORAGE_AXIS_SIGNS = np.array([-1.0, -1.0, 1.0])  # LAS voxel storage, RAS world
PET_FOURTH_ZOOM = 0.0

# Subject weight (kg), written to participants.tsv and sub-01_sessions.tsv.
WEIGHT_KG = 5.4

# Known rigid offset between the PET world and the T1w world: rotate about the head
# centre by PET_TO_T1W_ROT_DEG around PET_TO_T1W_AXIS, then translate.
PET_TO_T1W_ROT_DEG = 5.0
PET_TO_T1W_AXIS = np.array([0.0, 0.6, 0.8])
PET_TO_T1W_TRANSLATION_MM = np.array([2.4, -2.56, 1.92])  # norm 4.0 mm

# Frames (s). Scan and injection both start at TimeZero.
FRAME_DURATIONS = (10, 10, 20, 20, 30, 30, 60, 60, 120, 120, 300, 300)
N_FRAMES = len(FRAME_DURATIONS)

# Motion per frame: (tx, ty, tz) mm of the head centre and (rx, ry, rz) degrees, rotation
# R = Rz(rz) @ Ry(ry) @ Rx(rx) about the head centre. Frames 1 to 4 are the reference
# position. Step between frames 8 and 9. Largest translation norm 2.92 mm, largest
# rotation 2.92 degrees.
MOTION_PARAMS = (
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.3, -0.2, 0.2, 0.3, -0.2, 0.2),
    (0.4, -0.3, 0.3, 0.4, -0.3, 0.3),
    (0.5, -0.4, 0.4, 0.5, -0.4, 0.4),
    (0.6, -0.4, 0.4, 0.6, -0.4, 0.4),
    (1.8, -1.3, 1.3, 1.8, -1.3, 1.3),
    (1.9, -1.4, 1.4, 1.9, -1.4, 1.4),
    (2.0, -1.5, 1.4, 1.9, -1.5, 1.5),
    (2.0, -1.5, 1.5, 2.0, -1.5, 1.5),
)
MOTION_STEP_FRAMES = (8, 9)  # 1-based frames either side of the abrupt step

NOISE_VARIANCE_SCALE = 40.0  # kBq/mL * s: variance = scale * value / frame duration

# TAC shape families, t in s from injection, values in kBq/mL:
#   blood:      amp * (t/tp)^a * exp(a * (1 - t/tp)) for t <= tp, then
#               amp * (f * exp(-(t-tp)/tau1) + (1-f) * exp(-(t-tp)/tau2))
#   specific:   amp * (1 - exp(-t/tau))            (slow rise to a plateau)
#   reference:  amp * (1 - exp(-t/tau))            (fast rise, flat plateau)
#   background: amp * (1 - exp(-t/tau))            (amp near zero)
BLOOD_PEAK_S = 30.0
BLOOD_GAMMA_SHAPE = 3.0
BLOOD_FAST_FRACTION = 0.8
BLOOD_TAU_FAST_S = 40.0
BLOOD_TAU_SLOW_S = 600.0

# Compartments. Nesting order: each row overwrites the label of the rows before it where
# its ellipsoid contains the point. Centres are offsets (mm) from HEAD_CENTRE_RAS, semi-axes
# along the PET-world x, y, z axes. t1w: T1w intensity (a.u.); ct: CT value (HU).
# fmt: off
COMPARTMENTS: tuple[dict[str, Any], ...] = (
    dict(label=0, name="background", centre=None, semi_axes=None,
         tac=("background", {"amp": 0.2, "tau": 20.0}), t1w=0.0, ct=-1000.0),
    dict(label=7, name="scalp", centre=(0.0, 0.0, 0.0), semi_axes=(24.0, 28.0, 22.0),
         tac=("blood", {"amp": 40.0}), t1w=450.0, ct=40.0),
    dict(label=6, name="skull", centre=(0.0, 0.0, 0.0), semi_axes=(21.0, 25.0, 19.0),
         tac=("background", {"amp": 2.0, "tau": 60.0}), t1w=60.0, ct=1000.0),
    dict(label=1, name="csf", centre=(0.0, 0.0, 0.0), semi_axes=(18.0, 22.0, 16.0),
         tac=("blood", {"amp": 120.0}), t1w=180.0, ct=40.0),
    dict(label=2, name="gm", centre=(0.0, 0.0, 0.0), semi_axes=(16.0, 20.0, 14.0),
         tac=("reference", {"amp": 45.0, "tau": 25.0}), t1w=550.0, ct=40.0),
    dict(label=3, name="wm", centre=(0.0, 0.0, 0.0), semi_axes=(12.0, 16.0, 10.0),
         tac=("reference", {"amp": 25.0, "tau": 40.0}), t1w=850.0, ct=40.0),
    dict(label=4, name="striatum", centre=(6.0, 5.0, 1.0), semi_axes=(2.5, 4.5, 3.2),
         tac=("specific", {"amp": 140.0, "tau": 360.0}), t1w=650.0, ct=40.0),
    dict(label=5, name="tiny", centre=(-6.3, -4.6, 2.2), semi_axes=(1.24, 1.24, 1.24),
         tac=("specific", {"amp": 180.0, "tau": 240.0}), t1w=400.0, ct=40.0),
)
# fmt: on
LABEL_ORDER = sorted(c["label"] for c in COMPARTMENTS)

TIME_ZERO = "12:00:00"
INJECTED_RADIOACTIVITY_MBQ = 150.0

CONVENTIONS = {
    "world": "All coordinates are world RAS millimetres; all matrices are 4x4 and act on "
    "column vectors [x, y, z, 1].",
    "pet_world": "World of the PET and CT headers. The phantom is defined here with the "
    "head in its reference position (frame 1, frames 1 to 4 unmoved, and the CT).",
    "object_to_pet_world": "Identity by construction: compartments are defined directly in "
    "PET world coordinates.",
    "ct_to_pet_true": "Identity: CT and PET share grid, affine and frame of reference, and "
    "the CT is in the reference head position.",
    "pet_to_t1w_true": "Maps a PET-world point (reference head position) to the T1w-world "
    "point of the same anatomy: y_t1w = pet_to_t1w_true @ x_pet. It is point_map_ras of a "
    "perfect Transform(PETREF, T1W) in the registry convention (src to dst), given the "
    "PET reference is in the frame 1 head position. Without the imposed rigid offset it "
    "would be identity (the compartments share one coordinate system); the offset is "
    "rotate PET_TO_T1W_ROT_DEG about the axis through the head centre, then translate. "
    "t1w_to_pet_true is its inverse.",
    "motion.reference_to_frame_ras": "Per frame f (list index f-1): maps the world position "
    "of a point in the reference head position (frame 1) to its world position in frame "
    "f: y_f = M_f @ x_ref. Frame f's image is I_f(y) = I_ref(inv(M_f) @ y).",
    "motion.frame_to_reference_ras": "Inverse of reference_to_frame_ras: maps a world point "
    "in frame f to the reference head position. This is point_map_ras of a perfect "
    "Transform(PETORIG frame f, PETREF), i.e. what an HMC 'from-orig_to-petref' "
    "transform of frame f should equal when the PET reference is in the frame 1 "
    "position. If the recovered reference sits elsewhere, compare "
    "inv(R_1) @ R_f against this matrix (R = recovered frame-to-reference maps).",
    "motion.params": "(tx, ty, tz) in mm = displacement of the head centre, (rx, ry, rz) in "
    "degrees with R = Rz(rz) @ Ry(ry) @ Rx(rx) applied about motion.centre_ras: "
    "M = T(centre + t) @ R @ T(-centre).",
    "tacs_kbq_per_ml": "Exact frame averages of the analytic compartment concentration: "
    "integral over [start, start + duration] divided by duration (scipy quad). Voxel "
    "values differ by partial volume (PSF) and noise.",
    "volumes_mm3": "True volume = voxel count of the label evaluated at T1w voxel centres "
    "(truth/*_space-T1w_dseg) times the T1w voxel volume. analytic_volumes_mm3 are the "
    "continuous ellipsoid volumes, for reference only.",
    "pet_grid": "pet_grid_voxel_counts: labels at PET voxel centres (truth/*_space-PET_dseg, "
    "reference position). pet_partial_volumes_mm3: sum of 3x3x3-supersampled fractions "
    "times PET voxel volume, before the PSF.",
    "noise": "Gaussian, variance = noise_variance_scale * value / frame duration (value in "
    "kBq/mL, duration in s), added after motion resampling, then clipped at zero. The "
    "clipping biases the mean of low-count early frames upwards (about +20 percent in WM "
    "in frame 1); frames from 60 s on are unbiased to within 1 percent.",
    "pet_units": "Units of the written PET image and its sidecar. For 'Bq/mL' the image is "
    "the 'kBq/mL' image times 1000; tacs_kbq_per_ml are always in kBq/mL.",
    "frames": "Frame indices in lists are 0-based positions of 1-based frames 1 to 12; "
    "times in s relative to TimeZero (= injection = scan start).",
}


# --------------------------------------------------------------------------------------
# Truth record
# --------------------------------------------------------------------------------------


@dataclass
class SyntheticTruth:
    """Everything the generator knows exactly; also written as ``out_dir/truth.json``.

    Matrices are ``numpy`` arrays here and nested lists in the JSON. See ``conventions``
    for the direction of every transform.
    """

    seed: int
    motion: bool
    conventions: dict[str, str]
    labels: list[dict[str, Any]]
    compartment_geometry: dict[str, dict[str, Any]]
    volumes_mm3: dict[str, float]
    t1w_voxel_counts: dict[str, int]
    analytic_volumes_mm3: dict[str, float | None]
    pet_grid_voxel_counts: dict[str, int]
    pet_partial_volumes_mm3: dict[str, float]
    frame_times_start: list[float]
    frame_durations: list[float]
    frame_mid_times: list[float]
    tacs_kbq_per_ml: dict[str, list[float]]
    motion_params: list[list[float]]
    motion_centre_ras: np.ndarray
    reference_to_frame_ras: list[np.ndarray]
    frame_to_reference_ras: list[np.ndarray]
    pet_to_t1w_true: np.ndarray
    t1w_to_pet_true: np.ndarray
    pet_to_t1w_params: dict[str, Any]
    object_to_pet_world: np.ndarray
    ct_to_pet_true: np.ndarray
    affines: dict[str, np.ndarray]
    shapes: dict[str, list[int]]
    voxel_sizes_mm: dict[str, float]
    pet_psf_fwhm_mm: float
    noise_variance_scale: float
    files: dict[str, str] = field(default_factory=dict)
    pet_units: str = "kBq/mL"

    _MATRIX_KEYS = (
        "motion_centre_ras",
        "pet_to_t1w_true",
        "t1w_to_pet_true",
        "object_to_pet_world",
        "ct_to_pet_true",
    )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict (arrays become nested lists)."""
        return _jsonable(asdict(self))

    def write(self, path: Path) -> None:
        """Write the truth as JSON to ``path``."""
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def from_json(cls, path: str | Path) -> SyntheticTruth:
        """Read ``truth.json`` back, with matrices as ``numpy`` arrays."""
        d = json.loads(Path(path).read_text())
        for key in cls._MATRIX_KEYS:
            d[key] = np.asarray(d[key], dtype=float)
        for key in ("reference_to_frame_ras", "frame_to_reference_ras"):
            d[key] = [np.asarray(m, dtype=float) for m in d[key]]
        d["affines"] = {k: np.asarray(v, dtype=float) for k, v in d["affines"].items()}
        return cls(**d)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    return obj


# --------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------


def _rot(axis: str, deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _axis_angle(axis: np.ndarray, deg: float) -> np.ndarray:
    """Rodrigues rotation matrix about the unit vector along ``axis``."""
    k = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = np.radians(deg)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _rigid_about(R: np.ndarray, t: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """4x4 ``T(centre + t) @ R @ T(-centre)``: rotate about ``centre``, then translate."""
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = centre + t - R @ centre
    return M


def _motion_matrix(params: tuple[float, ...]) -> np.ndarray:
    tx, ty, tz, rx, ry, rz = params
    R = _rot("z", rz) @ _rot("y", ry) @ _rot("x", rx)
    return _rigid_about(R, np.array([tx, ty, tz]), HEAD_CENTRE_RAS)


def _pet_affine() -> np.ndarray:
    """LAS-stored axis-aligned affine whose grid centre is off the head centre."""
    A = np.diag([*(PET_VOXEL_MM * STORAGE_AXIS_SIGNS), 1.0])
    centre_vox = (np.array(PET_SHAPE) - 1) / 2
    A[:3, 3] = HEAD_CENTRE_RAS + PET_GRID_CENTRE_OFFSET_MM - A[:3, :3] @ centre_vox
    return A


def _pet_to_t1w() -> np.ndarray:
    R = _axis_angle(PET_TO_T1W_AXIS, PET_TO_T1W_ROT_DEG)
    return _rigid_about(R, PET_TO_T1W_TRANSLATION_MM, HEAD_CENTRE_RAS)


def _t1w_affine(pet_to_t1w: np.ndarray) -> np.ndarray:
    A = np.eye(4)
    A[:3, :3] = _rot("z", T1W_ROT_Z_DEG) @ _rot("x", T1W_ROT_X_DEG) * T1W_VOXEL_MM
    centre_world = transform_points(pet_to_t1w, HEAD_CENTRE_RAS) + T1W_GRID_CENTRE_OFFSET_MM
    centre_vox = (np.array(T1W_SHAPE) - 1) / 2
    A[:3, 3] = centre_world - A[:3, :3] @ centre_vox
    return A


def _voxel_world(affine: np.ndarray, shape: tuple[int, ...], supersample: int) -> np.ndarray:
    """World coordinates of ``supersample``^3 sub-voxel centres, shape ``(*shape, s^3, 3)``."""
    s = supersample
    sub = (np.arange(s) + 0.5) / s - 0.5
    offs = np.stack(np.meshgrid(sub, sub, sub, indexing="ij"), -1).reshape(-1, 3)
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    pts = ijk[..., None, :] + offs  # (*shape, s^3, 3)
    return transform_points(affine, pts.reshape(-1, 3)).reshape(*shape, s**3, 3)


def label_at(xyz: np.ndarray) -> np.ndarray:
    """Compartment label at PET-world points ``xyz`` (reference head position)."""
    xyz = np.asarray(xyz, dtype=float)
    labels = np.zeros(xyz.shape[:-1], dtype=np.int16)
    for comp in COMPARTMENTS:
        if comp["semi_axes"] is None:
            continue
        d = (xyz - (HEAD_CENTRE_RAS + np.array(comp["centre"]))) / np.array(comp["semi_axes"])
        labels[np.einsum("...i,...i->...", d, d) <= 1.0] = comp["label"]
    return labels


# --------------------------------------------------------------------------------------
# Kinetics
# --------------------------------------------------------------------------------------


def _tac_function(shape: str, p: dict[str, float]):
    if shape == "blood":
        tp, a = BLOOD_PEAK_S, BLOOD_GAMMA_SHAPE
        f, t1, t2 = BLOOD_FAST_FRACTION, BLOOD_TAU_FAST_S, BLOOD_TAU_SLOW_S

        def blood(t: float) -> float:
            if t <= tp:
                return p["amp"] * (t / tp) ** a * np.exp(a * (1 - t / tp))
            return p["amp"] * (f * np.exp(-(t - tp) / t1) + (1 - f) * np.exp(-(t - tp) / t2))

        return blood
    if shape in ("specific", "reference", "background"):
        return lambda t: p["amp"] * (1 - np.exp(-t / p["tau"]))
    raise ValueError(f"unknown TAC shape {shape!r}")


def frame_times() -> tuple[np.ndarray, np.ndarray]:
    """Return ``(frame_times_start, frame_durations)`` in s."""
    dur = np.array(FRAME_DURATIONS, dtype=float)
    return np.concatenate([[0.0], np.cumsum(dur)[:-1]]), dur


def true_tacs() -> dict[int, np.ndarray]:
    """Exact frame-averaged concentration (kBq/mL) per label."""
    starts, durs = frame_times()
    out = {}
    for comp in COMPARTMENTS:
        fn = _tac_function(*comp["tac"])
        vals = []
        for s, d in zip(starts, durs, strict=True):
            pts = [BLOOD_PEAK_S] if s < BLOOD_PEAK_S < s + d else None
            integral, _ = integrate.quad(fn, s, s + d, points=pts, limit=200, epsabs=1e-10)
            vals.append(integral / d)
        out[comp["label"]] = np.array(vals)
    return out


# --------------------------------------------------------------------------------------
# Writers
# --------------------------------------------------------------------------------------


def _save_nifti(
    data: np.ndarray,
    affine: np.ndarray,
    path: Path,
    units: str = "mm",
    fourth_zoom: float | None = None,
) -> None:
    """Save with sform and qform set to ``affine`` and a timestamp-free gzip stream.

    ``fourth_zoom`` sets the header's fourth zoom of a 4D image (nibabel's default is 1).
    """
    img = nib.Nifti1Image(data, affine)
    img.set_sform(affine, code=1)
    img.set_qform(affine, code=1)
    if data.ndim == 4:
        img.header.set_xyzt_units("mm", "sec")
        if fourth_zoom is not None:
            img.header.set_zooms((*img.header.get_zooms()[:3], fourth_zoom))
    else:
        img.header.set_xyzt_units(units)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = img.to_bytes()
    with open(path, "wb") as fh, gzip.GzipFile(filename="", fileobj=fh, mode="wb", mtime=0) as gz:
        gz.write(raw)


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(obj), indent=2) + "\n")


def _pet_sidecar(starts: np.ndarray, durs: np.ndarray, units: str) -> dict[str, Any]:
    return {
        "Manufacturer": "Synthetic",
        "ManufacturersModelName": "monkeybiz phantom",
        "Units": units,
        "BodyPart": "Brain",
        "TracerName": "SYNTH",
        "TracerRadionuclide": "F18",
        "InjectedRadioactivity": INJECTED_RADIOACTIVITY_MBQ,
        "InjectedRadioactivityUnits": "MBq",
        "InjectedMass": 1.0,
        "InjectedMassUnits": "ug",
        "SpecificRadioactivity": INJECTED_RADIOACTIVITY_MBQ,
        "SpecificRadioactivityUnits": "MBq/ug",
        "ModeOfAdministration": "bolus",
        "TimeZero": TIME_ZERO,
        "ScanStart": 0,
        "InjectionStart": 0,
        "FrameTimesStart": starts,
        "FrameDuration": durs,
        "AcquisitionMode": "list mode",
        "ImageDecayCorrected": True,
        "ImageDecayCorrectionTime": 0,
        "ReconMethodName": "synthetic",
        "ReconMethodParameterLabels": ["none"],
        "ReconMethodParameterUnits": ["none"],
        "ReconMethodParameterValues": [0],
        "ReconFilterType": "none",
        "AttenuationCorrection": "none (synthetic)",
    }


# --------------------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------------------


def make_synthetic(
    out_dir: Path, seed: int = 0, motion: bool = True, units: str = "kBq/mL"
) -> SyntheticTruth:
    """Write the synthetic PET-BIDS dataset to ``out_dir`` and return its truth.

    Args:
        out_dir: Dataset root (created if needed; existing files are overwritten).
        seed: Seed for ``numpy.random.default_rng``; controls all noise.
        motion: If False, frames 5 to 12 are not moved and all motion matrices are identity.
        units: PET image units, ``"kBq/mL"`` or ``"Bq/mL"``. ``"Bq/mL"`` multiplies the
            written PET by 1000 and sets the sidecar ``Units``; the truth TACs stay in
            kBq/mL.

    Returns:
        The ``SyntheticTruth``, also written to ``out_dir / "truth.json"``.
    """
    scale = {"kBq/mL": 1.0, "Bq/mL": 1000.0}.get(units)
    if scale is None:
        raise ValueError(f"units must be 'kBq/mL' or 'Bq/mL', not {units!r}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)  # draw order: T1w, CT, PET frames 1..12
    names = {c["label"]: c["name"] for c in COMPARTMENTS}
    by_label = {c["label"]: c for c in COMPARTMENTS}

    pet_affine = _pet_affine()
    pet_to_t1w = _pet_to_t1w()
    t1w_to_pet = np.linalg.inv(pet_to_t1w)
    t1w_affine = _t1w_affine(pet_to_t1w)
    ses = f"sub-{SUBJECT}/ses-{SESSION}"
    stem = f"sub-{SUBJECT}_ses-{SESSION}"
    files = {
        "t1w": f"{ses}/anat/{stem}_T1w.nii.gz",
        "t1w_json": f"{ses}/anat/{stem}_T1w.json",
        "ct": f"{ses}/ct/{stem}_ct.nii.gz",
        "ct_json": f"{ses}/ct/{stem}_ct.json",
        "pet": f"{ses}/pet/{stem}_trc-{TRACER_LABEL}_pet.nii.gz",
        "pet_json": f"{ses}/pet/{stem}_trc-{TRACER_LABEL}_pet.json",
        "t1w_dseg": f"truth/{stem}_space-T1w_dseg.nii.gz",
        "pet_dseg": f"truth/{stem}_space-PET_dseg.nii.gz",
    }

    # ---- T1w: labels at voxel centres (truth), supersampled intensities -------------
    t1w_centres = _voxel_world(t1w_affine, T1W_SHAPE, 1)[..., 0, :]
    t1w_dseg = label_at(transform_points(t1w_to_pet, t1w_centres.reshape(-1, 3)))
    t1w_dseg = t1w_dseg.reshape(T1W_SHAPE)
    sub_pts = transform_points(
        t1w_to_pet, _voxel_world(t1w_affine, T1W_SHAPE, T1W_SUPERSAMPLE).reshape(-1, 3)
    )
    intensity_lut = np.zeros(max(LABEL_ORDER) + 1)
    for lab in LABEL_ORDER:
        intensity_lut[lab] = by_label[lab]["t1w"]
    t1w = intensity_lut[label_at(sub_pts)].reshape(*T1W_SHAPE, -1).mean(-1)
    rel = transform_points(t1w_to_pet, t1w_centres.reshape(-1, 3)) - HEAD_CENTRE_RAS
    rel = (rel / T1W_BIAS_LENGTH_MM).reshape(*T1W_SHAPE, 3)
    bias = 1 + rel @ T1W_BIAS_GRADIENT + T1W_BIAS_QUADRATIC * np.sum(rel**2, -1)
    t1w = t1w * bias + rng.normal(0.0, T1W_NOISE_SD, T1W_SHAPE)
    t1w = np.clip(np.rint(t1w), 0, None).astype(np.int16)

    # ---- PET grid: partial-volume fractions in the reference position ----------------
    pet_sub = label_at(_voxel_world(pet_affine, PET_SHAPE, PET_SUPERSAMPLE))
    fractions = np.stack([(pet_sub == lab).mean(-1) for lab in LABEL_ORDER])
    pet_centres = _voxel_world(pet_affine, PET_SHAPE, 1)[..., 0, :]
    pet_dseg = label_at(pet_centres)

    # ---- CT: same grid and affine as PET, reference position ------------------------
    hu = np.array([by_label[lab]["ct"] for lab in LABEL_ORDER])
    ct = np.tensordot(hu, fractions, axes=1) + rng.normal(0.0, CT_NOISE_SD_HU, PET_SHAPE)
    ct = np.rint(ct).astype(np.int16)

    # ---- PET: blurred fractions x TACs, motion, noise ------------------------------
    starts, durs = frame_times()
    tacs = true_tacs()
    sigma_vox = PET_PSF_FWHM_MM / (2 * np.sqrt(2 * np.log(2))) / PET_VOXEL_MM
    blurred = np.stack([ndimage.gaussian_filter(f, sigma_vox, mode="constant") for f in fractions])
    tac_matrix = np.stack([tacs[lab] for lab in LABEL_ORDER])  # (labels, frames)
    motion_params = [tuple(p) if motion else (0.0,) * 6 for p in MOTION_PARAMS]
    ref_to_frame = [_motion_matrix(p) for p in motion_params]
    inv_pet_affine = np.linalg.inv(pet_affine)
    pet = np.empty((*PET_SHAPE, N_FRAMES), dtype=np.float32)
    for f in range(N_FRAMES):
        frame = np.tensordot(tac_matrix[:, f], blurred, axes=1)
        M = ref_to_frame[f]
        if not np.allclose(M, np.eye(4)):
            # output voxel v holds the reference image at inv(A) inv(M) A v
            vox_map = inv_pet_affine @ np.linalg.inv(M) @ pet_affine
            frame = np.clip(ndimage.affine_transform(frame, vox_map, order=3), 0, None)
        z = rng.standard_normal(PET_SHAPE)
        frame = frame + np.sqrt(NOISE_VARIANCE_SCALE * frame / durs[f]) * z
        pet[..., f] = np.clip(frame, 0, None)

    # ---- Write -------------------------------------------------------------------
    _save_nifti(t1w, t1w_affine, out_dir / files["t1w"])
    _save_nifti(ct[..., None], pet_affine, out_dir / files["ct"], fourth_zoom=CT_FOURTH_ZOOM)
    if scale != 1.0:
        pet = pet * np.float32(scale)
    _save_nifti(pet, pet_affine, out_dir / files["pet"], fourth_zoom=PET_FOURTH_ZOOM)
    _save_nifti(t1w_dseg, t1w_affine, out_dir / files["t1w_dseg"])
    _save_nifti(pet_dseg, pet_affine, out_dir / files["pet_dseg"])
    _write_json(
        out_dir / files["t1w_json"],
        {
            "Modality": "MR",
            "Manufacturer": "Synthetic",
            "ManufacturersModelName": "monkeybiz phantom",
            "MagneticFieldStrength": 3,
        },
    )
    _write_json(
        out_dir / files["ct_json"],
        {
            "Modality": "CT",
            "Units": "HU",
            "Manufacturer": "Synthetic",
            "ManufacturersModelName": "monkeybiz phantom",
            "BodyPart": "Brain",
        },
    )
    _write_json(out_dir / files["pet_json"], _pet_sidecar(starts, durs, units))
    _write_json(
        out_dir / "dataset_description.json",
        {
            "Name": "monkeybiz synthetic macaque PET phantom",
            "BIDSVersion": "1.10.0",
            "DatasetType": "raw",
            "License": "CC0",
            "Authors": ["monkeybiz developers"],
            "GeneratedBy": [
                {
                    "Name": "monkeybiz tests/make_synthetic.py",
                    "Description": (
                        f"make_synthetic(seed={seed}, motion={motion}, units={units!r})"
                    ),
                }
            ],
        },
    )
    (out_dir / "participants.tsv").write_text(
        "participant_id\tspecies\tsex\tweight\n"
        f"sub-{SUBJECT}\tmacaca fascicularis\tF\t{WEIGHT_KG}\n"
    )
    _write_json(
        out_dir / "participants.json",
        {
            "species": {"Description": "Species (synthetic phantom)"},
            "sex": {"Description": "Sex", "Levels": {"F": "female", "M": "male"}},
            "weight": {"Description": "Body weight", "Units": "kg"},
        },
    )
    (out_dir / f"sub-{SUBJECT}" / f"sub-{SUBJECT}_sessions.tsv").write_text(
        f"session_id\tweight\nses-{SESSION}\t{WEIGHT_KG}\n"
    )
    (out_dir / "README").write_text(
        "Synthetic macaque PET phantom generated by monkeybiz tests/make_synthetic.py.\n"
        "Ground truth is in truth.json and truth/.\n"
    )
    (out_dir / ".bidsignore").write_text("**/ct\n*_ct.nii.gz\n*_ct.json\ntruth.json\ntruth/\n")

    # ---- Truth --------------------------------------------------------------------
    t1w_vox_vol = T1W_VOXEL_MM**3
    pet_vox_vol = PET_VOXEL_MM**3
    t1w_counts = {names[lab]: int(np.sum(t1w_dseg == lab)) for lab in LABEL_ORDER}
    analytic = _analytic_volumes()
    truth = SyntheticTruth(
        seed=seed,
        motion=motion,
        conventions=CONVENTIONS,
        labels=[
            {
                "label": lab,
                "name": names[lab],
                "tac_shape": by_label[lab]["tac"][0],
                "tac_params": by_label[lab]["tac"][1],
                "t1w_intensity": by_label[lab]["t1w"],
                "ct_hu": by_label[lab]["ct"],
            }
            for lab in LABEL_ORDER
        ],
        compartment_geometry={
            c["name"]: {
                "centre_ras": HEAD_CENTRE_RAS + np.array(c["centre"]),
                "semi_axes_mm": list(c["semi_axes"]),
                "nesting_rank": i,
            }
            for i, c in enumerate(COMPARTMENTS)
            if c["semi_axes"] is not None
        },
        volumes_mm3={k: v * t1w_vox_vol for k, v in t1w_counts.items()},
        t1w_voxel_counts=t1w_counts,
        analytic_volumes_mm3=analytic,
        pet_grid_voxel_counts={names[lab]: int(np.sum(pet_dseg == lab)) for lab in LABEL_ORDER},
        pet_partial_volumes_mm3={
            names[lab]: float(fractions[i].sum() * pet_vox_vol)
            for i, lab in enumerate(LABEL_ORDER)
        },
        frame_times_start=starts.tolist(),
        frame_durations=durs.tolist(),
        frame_mid_times=(starts + durs / 2).tolist(),
        tacs_kbq_per_ml={names[lab]: tacs[lab].tolist() for lab in LABEL_ORDER},
        motion_params=[list(p) for p in motion_params],
        motion_centre_ras=HEAD_CENTRE_RAS.copy(),
        reference_to_frame_ras=ref_to_frame,
        frame_to_reference_ras=[np.linalg.inv(M) for M in ref_to_frame],
        pet_to_t1w_true=pet_to_t1w,
        t1w_to_pet_true=t1w_to_pet,
        pet_to_t1w_params={
            "rotation_deg": PET_TO_T1W_ROT_DEG,
            "rotation_axis": PET_TO_T1W_AXIS / np.linalg.norm(PET_TO_T1W_AXIS),
            "rotation_centre_ras": HEAD_CENTRE_RAS.copy(),
            "translation_mm": PET_TO_T1W_TRANSLATION_MM.copy(),
        },
        object_to_pet_world=np.eye(4),
        ct_to_pet_true=np.eye(4),
        affines={"pet": pet_affine, "ct": pet_affine.copy(), "t1w": t1w_affine},
        shapes={"pet": [*PET_SHAPE, N_FRAMES], "ct": [*PET_SHAPE, 1], "t1w": list(T1W_SHAPE)},
        voxel_sizes_mm={"pet": PET_VOXEL_MM, "ct": PET_VOXEL_MM, "t1w": T1W_VOXEL_MM},
        pet_psf_fwhm_mm=PET_PSF_FWHM_MM,
        noise_variance_scale=NOISE_VARIANCE_SCALE,
        files=files,
        pet_units=units,
    )
    for M in [*truth.reference_to_frame_ras, pet_to_t1w]:
        assert is_proper_rotation(M), "generator produced a non-rigid transform"
    truth.write(out_dir / "truth.json")
    return truth


def _analytic_volumes() -> dict[str, float | None]:
    """Continuous volumes of each compartment (outer ellipsoid minus nested ones)."""
    vol: dict[str, float | None] = {c["name"]: 0.0 for c in COMPARTMENTS}
    shells = [c for c in COMPARTMENTS if c["semi_axes"] is not None]
    ellipsoid = {c["name"]: 4 / 3 * np.pi * float(np.prod(c["semi_axes"])) for c in shells}
    # The nesting is strict for the concentric shells; the two blobs sit inside wm.
    order = ["scalp", "skull", "csf", "gm", "wm"]
    for outer, inner in zip(order, order[1:], strict=False):
        vol[outer] = ellipsoid[outer] - ellipsoid[inner]
    vol["striatum"] = ellipsoid["striatum"]
    vol["tiny"] = ellipsoid["tiny"]
    vol["wm"] = ellipsoid["wm"] - ellipsoid["striatum"] - ellipsoid["tiny"]
    vol["background"] = None  # the rest of whichever field of view: not defined
    return vol


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: ``python tests/make_synthetic.py OUT_DIR``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-motion", action="store_true")
    parser.add_argument("--units", choices=["kBq/mL", "Bq/mL"], default="kBq/mL")
    args = parser.parse_args(argv)
    t0 = time.perf_counter()
    make_synthetic(args.out_dir, seed=args.seed, motion=not args.no_motion, units=args.units)
    print(f"wrote {args.out_dir} in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
