"""Resolve species-template file stems to files in the local TemplateFlow home."""

from __future__ import annotations

import json
import os
from pathlib import Path

from monkeybiz.conf import MonkeybizConfig


def templateflow_home() -> Path:
    """Return ``$TEMPLATEFLOW_HOME``, or TemplateFlow's default ``~/.cache/templateflow``."""
    env = os.environ.get("TEMPLATEFLOW_HOME")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "templateflow"


def template_path(cfg: MonkeybizConfig, stem: str, res_index: int) -> Path:
    """Return the template image ``tpl-<id>_res-<n>_<stem>.nii.gz``.

    Args:
        cfg: Loaded configuration; the template id comes from ``cfg.species.template.id``.
        stem: File stem as written in the species YAML, for example ``"desc-brain_mask"``.
        res_index: TemplateFlow ``res`` entity (an index, not mm).

    Returns:
        Absolute path of the file inside ``<TEMPLATEFLOW_HOME>/tpl-<id>/``.

    Raises:
        FileNotFoundError: The file is not in the TemplateFlow home, or is empty.
    """
    tpl = cfg.species.template.id
    path = templateflow_home() / f"tpl-{tpl}" / f"tpl-{tpl}_res-{res_index}_{stem}.nii.gz"
    if not path.is_file() or path.stat().st_size == 0:
        # TemplateFlow's client creates zero-byte placeholders until a file is fetched.
        state = "empty (a TemplateFlow placeholder)" if path.is_file() else "not found"
        raise FileNotFoundError(
            f"Template file {state}: {path}. Fetch the pinned template with "
            "docker/fetch-templateflow.sh (or point TEMPLATEFLOW_HOME at a TemplateFlow "
            f"home holding tpl-{tpl})."
        )
    return path.resolve()


def check_registration_resolution(cfg: MonkeybizConfig) -> None:
    """Check ``template.registration_res_mm`` against the resolved registration template.

    Reads the voxel size of ``template.t1w`` at ``template.registration_res_index`` from
    its header (no data loaded).

    Raises:
        FileNotFoundError: The template file is not in the TemplateFlow home.
        ValueError: A voxel dimension differs from ``registration_res_mm`` by more than
            0.1 percent (the message names both and the file).
    """
    import nibabel as nib

    tpl = cfg.species.template
    path = template_path(cfg, tpl.t1w, tpl.registration_res_index)
    zooms = [float(z) for z in nib.load(path).header.get_zooms()[:3]]
    expected = float(tpl.registration_res_mm)
    if any(abs(z - expected) > 1e-3 * expected for z in zooms):
        raise ValueError(
            f"species template.registration_res_mm is {expected:g} mm, but {path.name} "
            f"(res-{tpl.registration_res_index}) has {' x '.join(f'{z:g}' for z in zooms)} "
            "mm voxels: fix registration_res_mm or registration_res_index in the species "
            "layer"
        )


def template_name(cfg: MonkeybizConfig) -> str:
    """Return the ``Name`` from the template's ``template_description.json``.

    Falls back to the template id when the file or the field is missing.
    """
    tpl = cfg.species.template.id
    desc = templateflow_home() / f"tpl-{tpl}" / "template_description.json"
    try:
        return str(json.loads(desc.read_text())["Name"])
    except (OSError, ValueError, KeyError):
        return tpl
