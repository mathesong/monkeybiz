"""Shared helpers of the surrogate T1w tests: an example record and a saved surrogate.

A plain module (not conftest fixtures) so that every surrogate test imports the same
``example_record`` and ``save_surrogate``.
"""

import json
import shutil
from pathlib import Path

from monkeybiz.utils.bids import surrogate_sidecar_path, surrogate_t1w_path


def example_record() -> dict:
    """The shared-vocabulary ``SurrogateAnatomy`` example (donor ``sub-07`` of ``/study``)."""
    return {
        "Surrogate": True,
        "SurrogateT1w": "bids::sourcedata/sub-01/anat/sub-01_T1w.nii.gz",
        "Donor": {
            "StudyPath": "/study",
            "DerivativesPath": "/study/derivatives/monkeybiz",
            "Subject": "sub-07",
            "RawT1w": "sub-07/anat/sub-07_T1w.nii.gz",
            "SourceT1wChecksum": "0" * 64,
            "MonkeybizVersion": "0.0.1",
        },
        "Bridge": "ct-to-t1w",
        "Transform": "similarity",
        "Scale": 0.962,
        "ScaleFactors": [0.962, 0.962, 0.962],
        "RankBy": "cavity_surface_distance",
        "Scores": {"CavitySurfaceDistanceMm": 0.81, "CavityDice": 0.93, "SkullDice": 0.90,
                   "SkullVolumeRatio": 0.89, "BoneCorrelation": None},
        "Candidates": 20,
        "Accepted": 18,
        "AnchorCT": "bids:raw:sub-01/ses-01/ct/sub-01_ses-01_ct.nii.gz",
        "T1wOrientation": "header",
    }


def save_surrogate(out: Path, subject: str, record: dict, t1w_source: Path) -> Path:
    """Save a surrogate T1w as pass 2 would: the image and its sidecar.

    Args:
        out: The derivatives folder.
        subject: Subject label without ``sub-``.
        record: The ``SurrogateAnatomy`` record of the sidecar.
        t1w_source: The image copied as the surrogate T1w.

    Returns:
        The surrogate T1w path.
    """
    t1w = surrogate_t1w_path(out, subject)
    t1w.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(t1w_source, t1w)
    surrogate_sidecar_path(out, subject).write_text(json.dumps({"SurrogateAnatomy": record}))
    return t1w


def mark_surrogate_anatomy(out: Path, subject: str, record: dict) -> Path:
    """Record ``record`` in the subject's ``desc-preproc_T1w`` sidecar, as the anatomical
    workflow of a surrogate subject does (the flag the report and group table read).

    Args:
        out: The derivatives folder.
        subject: Subject label without ``sub-``.
        record: The ``SurrogateAnatomy`` record.

    Returns:
        The sidecar path.
    """
    path = out / f"sub-{subject}" / "anat" / f"sub-{subject}_desc-preproc_T1w.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        data = {}
    path.write_text(json.dumps({**data, "SurrogateAnatomy": record}))
    return path
