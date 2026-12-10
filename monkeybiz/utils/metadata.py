"""PET sidecar helpers: frame timing, sanity checks and unit conversion.

The frame timing keys are the BIDS PET ones PETPrep reads (``FrameTimesStart`` and
``FrameDuration``, in seconds relative to ``TimeZero``). Units: monkeybiz writes TACs in
:data:`TAC_UNITS`, kBq/mL, whatever the input units; :func:`units_scale` gives the
factor that takes PET values in the sidecar's ``Units`` to those units.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

# Multiplicative factor from each accepted ``Units`` string to kBq/mL. BIDS PET allows
# only activity concentrations here; anything else is refused rather than guessed.
KBQ_ML_SCALE = {"Bq/mL": 0.001, "kBq/mL": 1.0}

#: The units of every TAC monkeybiz writes (always); image derivatives keep the
#: input units.
TAC_UNITS = "kBq/mL"

# Sidecar keys monkeybiz relies on; a missing one is a warning (BIDS PET requires all).
REQUIRED_FIELDS = ("FrameTimesStart", "FrameDuration", "Units", "ImageDecayCorrected")


def _as_dict(sidecar: Mapping[str, Any] | str | Path) -> Mapping[str, Any]:
    if isinstance(sidecar, str | Path):
        return json.loads(Path(sidecar).read_text())
    return sidecar


def units_scale(units: str, target: str = "kBq/mL") -> float:
    """Return the factor that converts PET values in ``units`` to ``target``.

    Args:
        units: The sidecar ``Units`` value, ``"Bq/mL"`` or ``"kBq/mL"``.
        target: The units to convert to (:data:`TAC_UNITS`), one of the same.

    Returns:
        ``KBQ_ML_SCALE[units] / KBQ_ML_SCALE[target]``: to kBq/mL 0.001 for Bq/mL and 1.0
        for kBq/mL; to Bq/mL 1.0 for Bq/mL and 1000.0 for kBq/mL.

    Raises:
        ValueError: For any other value of either (the message names it).
    """
    try:
        return KBQ_ML_SCALE[units] / KBQ_ML_SCALE[target]
    except (KeyError, TypeError):
        bad = units if units not in KBQ_ML_SCALE else target
        raise ValueError(
            f"PET Units {bad!r} not supported; expected one of {sorted(KBQ_ML_SCALE)}"
        ) from None


def units_scale_to_kbq_ml(units: str) -> float:
    """Return the factor that converts PET values in ``units`` to kBq/mL (:func:`units_scale`)."""
    return units_scale(units, "kBq/mL")


#: The start of the note written when a time window measured from ``InjectionStart``
#: falls back to ``TimeZero`` (:func:`injection_start_s`).
NO_INJECTION_START = "PET sidecar lacks InjectionStart"


def injection_start_s(metadata: Mapping[str, Any], what: str) -> tuple[float, str | None]:
    """``InjectionStart`` (s from ``TimeZero``), the origin of every time window of the
    settings (``petref.window_min``, ``late_frames.after_s``).

    Args:
        metadata: The PET sidecar.
        what: The window measured, for the note (for example "the twa-window reference
            window").

    Returns:
        ``(injection_start_s, note)``: without ``InjectionStart`` 0 (``TimeZero``) and the
        note to record as a warning, else the value and None.
    """
    injection = metadata.get("InjectionStart")
    if injection is None:
        return 0.0, f"{NO_INJECTION_START}; {what} is measured from TimeZero"
    return float(injection), None


def frame_times(
    sidecar: Mapping[str, Any] | str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return frame start times, durations and end times (seconds) from a PET sidecar.

    Args:
        sidecar: The PET JSON sidecar, as a dictionary or a path.

    Returns:
        ``(starts, durations, ends)`` as float arrays, ``ends = starts + durations``.

    Raises:
        ValueError: If ``FrameTimesStart`` or ``FrameDuration`` is missing, their lengths
            differ, a duration is not positive or the start times decrease (the same
            conditions PETPrep's reference-image helpers reject).
    """
    meta = _as_dict(sidecar)
    missing = [k for k in ("FrameTimesStart", "FrameDuration") if meta.get(k) is None]
    if missing:
        raise ValueError(f"PET sidecar lacks {', '.join(missing)}")
    starts = np.atleast_1d(np.asarray(meta["FrameTimesStart"], dtype=float))
    durations = np.atleast_1d(np.asarray(meta["FrameDuration"], dtype=float))
    if starts.shape != durations.shape:
        raise ValueError(
            f"FrameTimesStart has {starts.size} entries but FrameDuration has {durations.size}"
        )
    if np.any(durations <= 0):
        raise ValueError(f"FrameDuration values must be positive: {durations.tolist()}")
    if np.any(np.diff(starts) < 0):
        raise ValueError(f"FrameTimesStart must be non-decreasing: {starts.tolist()}")
    return starts, durations, starts + durations


def check_pet_sidecar(
    sidecar: Mapping[str, Any] | str | Path, pet_file: str | Path | None = None
) -> list[str]:
    """Return human-readable warnings about a PET sidecar; an empty list means all is well.

    Checks: required fields present (:data:`REQUIRED_FIELDS`), frame timing consistent
    (see :func:`frame_times`) and, when ``pet_file`` is given, one frame per NIfTI volume;
    the image is decay corrected (``ImageDecayCorrected`` true, with an
    ``ImageDecayCorrectionTime``); ``Units`` is one of :data:`KBQ_ML_SCALE`.

    Args:
        sidecar: The PET JSON sidecar, as a dictionary or a path.
        pet_file: The PET NIfTI, to compare its frame count with the sidecar.
    """
    meta = _as_dict(sidecar)
    warnings = [f"PET sidecar lacks {k}" for k in REQUIRED_FIELDS if k not in meta]

    n_timing = None
    try:
        n_timing = frame_times(meta)[0].size
    except ValueError as exc:
        if "lacks" not in str(exc):  # missing keys are already reported above
            warnings.append(str(exc))
    if pet_file is not None and n_timing is not None:
        import nibabel as nib

        shape = nib.load(str(pet_file)).shape
        n_frames = shape[3] if len(shape) > 3 else 1
        if n_frames != n_timing:
            warnings.append(
                f"{Path(pet_file).name} has {n_frames} frames but the sidecar times {n_timing}"
            )

    if meta.get("ImageDecayCorrected") is False:
        warnings.append(
            "ImageDecayCorrected is false: the PET is not decay corrected, and neither "
            "are the TACs"
        )
    elif meta.get("ImageDecayCorrected") is True and "ImageDecayCorrectionTime" not in meta:
        warnings.append("ImageDecayCorrected is true but ImageDecayCorrectionTime is missing")

    if "Units" in meta and meta["Units"] not in KBQ_ML_SCALE:
        warnings.append(
            f"PET Units {meta['Units']!r} not supported; expected one of {sorted(KBQ_ML_SCALE)}"
        )
    return warnings
