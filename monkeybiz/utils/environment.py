"""Checks of the software environment: whether the FreeSurfer HMC engine can run here.

``--hmc`` with ``hmc.engine: freesurfer`` runs PETPrep's own head motion correction,
which calls FreeSurfer and FSL programs (:data:`FREESURFER_HMC_TOOLS`) and needs a
FreeSurfer licence. When any of them is missing the command line stops at once
(:func:`freesurfer_engine_usable`, called by ``monkeybiz/cli/parser.py``), naming what is
missing, rather than failing inside the workflow.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

#: The external programs of PETPrep's HMC (``hmc.engine: freesurfer``).
FREESURFER_HMC_TOOLS = ("mri_convert", "mri_robust_template", "fslmaths")
def _license_candidates(
    fs_license_file: str | Path | None = None,
) -> list[tuple[str, Path | None]]:
    """Every place a FreeSurfer licence is looked for, in order, as ``(source, path)``.

    The path is None when its source is unset (no ``--fs-license-file``, no
    ``$FS_LICENSE``, no ``$FREESURFER_HOME``).
    """
    env_license = os.getenv("FS_LICENSE")
    home = os.getenv("FREESURFER_HOME")
    return [
        ("--fs-license-file", Path(fs_license_file) if fs_license_file else None),
        ("$FS_LICENSE", Path(env_license) if env_license else None),
        ("$FREESURFER_HOME/license.txt", Path(home) / "license.txt" if home else None),
        ("$FREESURFER_HOME/.license", Path(home) / ".license" if home else None),
    ]


def find_fs_license(fs_license_file: str | Path | None = None) -> Path | None:
    """The FreeSurfer licence file, or None when there is none.

    Looked for in this order: ``fs_license_file`` (``--fs-license-file``),
    ``$FS_LICENSE``, ``$FREESURFER_HOME/license.txt``, ``$FREESURFER_HOME/.license``.
    The first candidate that is an existing file wins.
    """
    for _, candidate in _license_candidates(fs_license_file):
        if candidate is not None and candidate.is_file():
            return candidate
    return None


def license_search_description(fs_license_file: str | Path | None = None) -> str:
    """The places :func:`find_fs_license` tried, with the actual paths, for an error.

    For example ``--fs-license-file not given; $FS_LICENSE=/data/lic.txt (not a file);
    $FREESURFER_HOME not set``.
    """
    tried = []
    home_seen = False
    for source, path in _license_candidates(fs_license_file):
        if source.startswith("$FREESURFER_HOME"):
            if path is None:
                if not home_seen:
                    tried.append("$FREESURFER_HOME not set")
                home_seen = True
                continue
            tried.append(f"{path} (not a file)")
        elif path is None:
            tried.append(f"{source} {'not given' if source.startswith('--') else 'not set'}")
        else:
            tried.append(f"{source}={path} (not a file)")
    return "; ".join(tried)


def freesurfer_engine_usable(
    fs_license_file: str | Path | None = None,
) -> tuple[bool, str | None]:
    """Whether the FreeSurfer HMC engine can run: its tools on ``PATH`` and a licence.

    Args:
        fs_license_file: ``--fs-license-file``, looked at first (:func:`find_fs_license`).

    Returns:
        ``(True, None)`` when every program of :data:`FREESURFER_HMC_TOOLS` is on ``PATH``
        and a licence file is found; else ``(False, reason)``, the reason naming the
        missing programs and, when there is no licence, every path that was tried.
    """
    missing = [t for t in FREESURFER_HMC_TOOLS if shutil.which(t) is None]
    reasons = []
    if missing:
        reasons.append(f"{', '.join(missing)} not on PATH (FreeSurfer and FSL)")
    if find_fs_license(fs_license_file) is None:
        reasons.append(
            f"no FreeSurfer licence found (tried: {license_search_description(fs_license_file)})"
        )
    if reasons:
        return False, "; ".join(reasons)
    return True, None
