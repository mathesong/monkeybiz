"""PET reference image (petref).

.. autofunction:: init_petref_wf

Strategies
----------
The strategy is ``settings.petref.strategy``; the command line's ``--petref`` overrides
that setting, so ``cfg`` already carries it. The image functions are PETPrep's own,
imported from ``petprep.workflows.pet.fit`` (``_extract_twa_image``,
``_extract_sum_image``, ``_extract_first5min_image``; private names, so
``tests/test_pet_helpers.py`` checks they still exist in the installed PETPrep). They
run on the motion-corrected series on the petref grid (``pet_native``), as PETPrep runs
them on its ``corrected_pet_for_report``. :func:`resolve_petref_strategy` maps the
requested strategy to the one used:

* ``template``: the HMC template (the HMC workflow's ``template``: mri_robust_template's
  template, or the ANTs engine's final preprocessed template). With HMC off there is no
  template, so ``twa`` is used and a warning is recorded, exactly as PETPrep does.
* ``twa`` (the default): PETPrep's time-weighted average of the whole series.
* ``twa-window`` (monkeybiz, an option for tracers whose late frames lose structure):
  the frame-duration-weighted mean of
  the frames whose midpoints fall within ``settings.petref.window_min`` (``[start, end]``
  minutes after the sidecar's ``InjectionStart``; ``--twa-window``). On a schedule whose
  frame edges fall on the window edges, ``[0, 5]`` gives PETPrep's ``first5min`` image
  (which weights by the part of each frame inside the first 300 s after ``TimeZero``). If
  no frame midpoint falls within the window, the first frame is used and a warning is
  recorded; a sidecar without ``InjectionStart`` measures the window from ``TimeZero``,
  with a warning. The frames are chosen at build time (:func:`window_frames`).
* ``sum``, ``first5min``: unchanged.
* ``auto``: PETPrep builds all four candidates and keeps the one with the lowest
  PET-to-T1w registration cost. monkeybiz does not run those four coregistrations; it
  uses ``template`` with HMC on (the image PETPrep writes as ``desc-hmc_petref`` whatever
  the selection) and ``twa`` with HMC off (PETPrep's HMC-off ``template`` candidate is the
  time-weighted average of the uncorrected series). Recorded in
  ``docs/deviations-from-petprep.md``.
* A single-frame PET is its own reference (PETPrep's functions return the input).

Every strategy yields an image on the grid of ``pet_native`` (the HMC template grid, or
the raw PET grid with HMC off), so the petref and the native series share one space,
``PETREF`` in the transform registry. This workflow registers no transform.

PET brain mask
--------------
This workflow builds no brain mask. monkeybiz derives nothing from PET intensity: on
a whole-head field of view with a tracer whose brain uptake is not dominant
(a TSPO tracer, for example), PETPrep's smooth-and-threshold mask is the whole head and
neck, many times the brain volume. ``desc-brain_mask`` in PET space is the T1w
brain mask carried onto the petref grid (:mod:`monkeybiz.workflows.pet.base`). PETPrep's
own HMC internals keep whatever masks they build for themselves.

Whole-scan TWA
--------------
``outputnode.twa`` is the time-weighted average of the whole series (PETPrep's ``twa``)
on the same grid: the petref itself when the strategy used is ``twa``, else a second
image built alongside (``twa`` node). The PETref to CT frame check registers it rather
than the petref (:mod:`monkeybiz.workflows.pet.ct`): the head outline constrains that
check, and an early-window reference shows little of it.

Warnings and QC files
---------------------
``petref_json`` (``petref.json``): ``strategy_requested``, ``strategy_used``, ``reason``
(why they differ, or null), ``hmc_applied``, and for ``twa-window`` ``window_min``,
``injection_start_s`` and ``frames_used`` (0-based frame indices; null otherwise). The
petref sidecar records ``PetrefStrategy`` and, for ``twa-window``, ``PetrefWindowMin``
(:func:`petref_metadata`). ``warnings_json`` (``warnings.json``) is a list
of ``{"stage": "petref", "message": str}`` objects, as in the anatomical workflow.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig
from monkeybiz.utils.metadata import frame_times, injection_start_s

STRATEGIES = ("twa-window", "template", "twa", "sum", "first5min", "auto")


def resolve_petref_strategy(
    strategy: str, hmc_enabled: bool, n_frames: int
) -> tuple[str, str | None, str | None]:
    """Map a requested petref strategy to the one monkeybiz uses (see module docstring).

    Args:
        strategy: One of :data:`STRATEGIES`.
        hmc_enabled: Whether head motion correction runs (and a template exists).
        n_frames: Number of PET frames.

    Returns:
        ``(used, reason, warning)``: the strategy used, why it differs from the request
        (or None), and a warning to record (or None; only an explicit ``template`` with
        HMC off warns, as in PETPrep).
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"petref strategy {strategy!r} not one of {STRATEGIES}")
    if n_frames < 2:
        # PETPrep's reference functions return a 3D input unchanged.
        return "twa", "single-frame PET: the image is its own reference", None
    if strategy == "auto":
        if hmc_enabled:
            return (
                "template",
                "auto: candidate selection by PET-to-T1w registration cost is not "
                "reproduced; the HMC template is the image PETPrep writes as desc-hmc_petref",
                None,
            )
        return "twa", "auto with HMC off: PETPrep's template candidate is the TWA", None
    if strategy == "template" and not hmc_enabled:
        reason = "template requested but HMC is off, so there is no motion template"
        return "twa", reason, f"{reason}; using the time-weighted average instead"
    return strategy, None, None


def window_frames(
    metadata: Mapping[str, Any], window_min: Sequence[float]
) -> tuple[list[int], float, list[str]]:
    """Choose the frames of the ``twa-window`` reference (see the module docstring).

    Args:
        metadata: The PET sidecar (``FrameTimesStart``, ``FrameDuration``,
            ``InjectionStart``, all in seconds relative to ``TimeZero``).
        window_min: ``[start, end]`` in minutes after ``InjectionStart``.

    Returns:
        ``(frames, injection_start_s, warnings)``: the 0-based indices of the frames whose
        midpoints fall within the window (``[0]`` when none does), the injection time used
        and the warnings to record.
    """
    starts, durations, _ = frame_times(metadata)
    injection, note = injection_start_s(metadata, "the twa-window reference window")
    warnings = [note] if note else []
    lo, hi = (60.0 * float(v) for v in window_min)
    mids = starts + durations / 2.0 - float(injection)
    frames = np.flatnonzero((mids >= lo) & (mids <= hi)).tolist()
    if not frames:
        frames = [0]
        warnings.append(
            f"no frame midpoint within {window_min[0]:g} to {window_min[1]:g} min after "
            "InjectionStart; using the first frame as the PET reference"
        )
    return frames, float(injection), warnings


def extract_reference(
    pet_file: str,
    strategy: str,
    frame_start_times: list,
    frame_durations: list,
    frames: list | None = None,
) -> str:
    """Build a reference image for ``strategy`` (Function node).

    ``twa``, ``sum`` and ``first5min`` are PETPrep's functions; ``twa-window`` is the
    frame-duration-weighted mean of ``frames`` (0-based indices, :func:`window_frames`).
    ``template`` is not handled here (it is the HMC output). The image is written to the
    node's working directory.

    Raises:
        ValueError: ``twa-window`` without frames (``frames`` None or empty; the caller
            chooses them with :func:`window_frames`, which never returns none).
    """
    import os
    from pathlib import Path

    from petprep.workflows.pet.fit import (
        _extract_first5min_image,
        _extract_sum_image,
        _extract_twa_image,
    )

    out_dir = Path(os.getcwd())
    if strategy == "twa-window":
        import nibabel as nib
        import numpy as np

        img = nib.load(pet_file)
        if img.ndim < 4 or img.shape[-1] == 1:
            return pet_file
        if frames is None or len(frames) == 0:
            raise ValueError(
                f"extract_reference: the twa-window reference of {pet_file} needs at least "
                "one frame index (window_frames chooses them), got none"
            )
        frames = np.asarray(frames, dtype=int)
        first, last = int(frames.min()), int(frames.max())
        data = np.asanyarray(img.dataobj[..., first : last + 1])[..., frames - first]
        weights = np.asarray(frame_durations, dtype=float)[frames]
        mean = np.average(data, axis=-1, weights=weights).astype(np.float32)
        hdr = img.header.copy()
        hdr.set_data_shape(mean.shape)
        hdr.set_data_dtype(np.float32)
        hdr.set_slope_inter(1.0, 0.0)
        stem = Path(pet_file)
        while stem.suffix:
            stem = stem.with_suffix("")
        out_file = out_dir / f"{stem.name}_twawindowref.nii.gz"
        img.__class__(mean, img.affine, hdr).to_filename(out_file)
        return str(out_file)
    if strategy == "twa":
        return _extract_twa_image(pet_file, out_dir, frame_start_times, frame_durations)
    if strategy == "sum":
        return _extract_sum_image(pet_file, out_dir)
    if strategy == "first5min":
        return _extract_first5min_image(pet_file, out_dir, frame_start_times, frame_durations)
    raise ValueError(f"extract_reference cannot build a {strategy!r} reference")


def petref_plan(
    cfg: MonkeybizConfig, hmc_enabled: bool, metadata: Mapping[str, Any]
) -> dict[str, Any]:
    """Decide the petref at build time: the ``petref.json`` contents plus ``warnings``.

    Args:
        cfg: Loaded configuration (``settings.petref``).
        hmc_enabled: Whether head motion correction runs.
        metadata: The PET sidecar.

    Returns:
        ``{strategy_requested, strategy_used, reason, hmc_applied, window_min,
        injection_start_s, frames_used, warnings}`` (module docstring); ``warnings`` is a
        list of messages.
    """
    starts = frame_times(metadata)[0]
    requested = cfg.settings.petref.strategy
    used, reason, warning = resolve_petref_strategy(requested, hmc_enabled, starts.size)
    plan: dict[str, Any] = {
        "strategy_requested": requested,
        "strategy_used": used,
        "reason": reason,
        "hmc_applied": hmc_enabled,
        "window_min": None,
        "injection_start_s": None,
        "frames_used": None,
        "warnings": [warning] if warning else [],
    }
    if used == "twa-window":
        window = [float(v) for v in cfg.settings.petref.window_min]
        frames, injection, notes = window_frames(metadata, window)
        plan.update(window_min=window, injection_start_s=injection, frames_used=frames)
        plan["warnings"] += notes
    return plan


def petref_metadata(
    cfg: MonkeybizConfig, hmc_enabled: bool, metadata: Mapping[str, Any]
) -> dict[str, Any]:
    """The petref sidecar fields: ``PetrefStrategy`` and, for twa-window, ``PetrefWindowMin``."""
    plan = petref_plan(cfg, hmc_enabled, metadata)
    meta: dict[str, Any] = {"PetrefStrategy": plan["strategy_used"]}
    if plan["window_min"] is not None:
        meta["PetrefWindowMin"] = plan["window_min"]
    return meta


def write_json(data: object, filename: str) -> str:
    """Write ``data`` as JSON to ``filename`` in the working directory; return its path."""
    import json
    import os

    out = os.path.abspath(filename)
    with open(out, "w") as f:
        json.dump(data, f, indent=2)
    return out


def init_petref_wf(
    cfg: MonkeybizConfig,
    *,
    hmc_enabled: bool,
    metadata: Mapping[str, Any],
    mem_gb: float | None = None,
    name: str = "petref_wf",
) -> pe.Workflow:
    """Build the PET reference image.

    Inputs (``inputnode``):
        hmc_petref: ``template`` output of :func:`~monkeybiz.workflows.pet.hmc.init_hmc_wf`
            (the robust template, PETPrep's ``template`` candidate).
        pet_native: Motion-corrected series on the petref grid (``pet_native`` output of
            :func:`~monkeybiz.workflows.pet.native.init_native_wf`).

    Outputs (``outputnode``):
        petref: The reference image (``desc-hmc_petref`` in the derivatives).
        twa: The whole-scan time-weighted average on the same grid (module docstring).
        petref_json: ``petref.json`` (module docstring).
        warnings_json: ``warnings.json`` (module docstring).

    Args:
        cfg: Loaded configuration (``settings.petref.strategy``).
        hmc_enabled: Whether the HMC workflow estimated motion (a template exists).
        metadata: The PET sidecar (frame timing).
        mem_gb: Memory declared on the ``reference`` node, which loads the whole series
            (PETPrep's ``estimate_pet_mem_usage(pet_file)["largemem"]``); None keeps
            Nipype's default.
        name: Workflow name.

    Returns:
        The workflow. It needs no ``petprep.config`` values.
    """
    starts, durations, _ = frame_times(metadata)
    plan = petref_plan(cfg, hmc_enabled, metadata)
    used, warnings = plan["strategy_used"], plan.pop("warnings")

    from monkeybiz.utils.boilerplate import petref_desc

    wf = pe.Workflow(name=name)
    wf.__desc__ = petref_desc(used, hmc_enabled, int(starts.size), plan.get("window_min"))
    inputnode = pe.Node(
        niu.IdentityInterface(fields=["hmc_petref", "pet_native"]), name="inputnode"
    )
    outputnode = pe.Node(
        niu.IdentityInterface(fields=["petref", "twa", "petref_json", "warnings_json"]),
        name="outputnode",
    )

    if used == "template":
        reference = pe.Node(niu.IdentityInterface(fields=["out"]), name="reference")
        wf.connect(inputnode, "hmc_petref", reference, "out")
    else:
        reference = pe.Node(
            niu.Function(
                function=extract_reference,
                input_names=[
                    "pet_file",
                    "strategy",
                    "frame_start_times",
                    "frame_durations",
                    "frames",
                ],
                output_names=["out"],
            ),
            name="reference",
        )
        if mem_gb is not None:
            reference._mem_gb = float(mem_gb)
        reference.inputs.strategy = used
        reference.inputs.frame_start_times = starts.tolist()
        reference.inputs.frame_durations = durations.tolist()
        reference.inputs.frames = plan["frames_used"]
        wf.connect(inputnode, "pet_native", reference, "pet_file")

    if used == "twa":
        wf.connect(reference, "out", outputnode, "twa")
    else:  # the frame check's image, alongside the reference (same grid)
        twa = pe.Node(
            niu.Function(
                function=extract_reference,
                input_names=["pet_file", "strategy", "frame_start_times", "frame_durations"],
                output_names=["out"],
            ),
            name="twa",
        )
        if mem_gb is not None:
            twa._mem_gb = float(mem_gb)
        twa.inputs.strategy = "twa"
        twa.inputs.frame_start_times = starts.tolist()
        twa.inputs.frame_durations = durations.tolist()
        wf.connect(inputnode, "pet_native", twa, "pet_file")
        wf.connect(twa, "out", outputnode, "twa")

    petref_json = pe.Node(
        niu.Function(function=write_json, input_names=["data", "filename"], output_names=["out"]),
        name="petref_json",
    )
    petref_json.inputs.filename = "petref.json"
    petref_json.inputs.data = plan
    warnings_json = pe.Node(
        niu.Function(function=write_json, input_names=["data", "filename"], output_names=["out"]),
        name="warnings_json",
    )
    warnings_json.inputs.filename = "warnings.json"
    warnings_json.inputs.data = [{"stage": "petref", "message": m} for m in warnings]

    # fmt: off
    wf.connect([
        (reference, outputnode, [("out", "petref")]),
        (petref_json, outputnode, [("out", "petref_json")]),
        (warnings_json, outputnode, [("out", "warnings_json")]),
    ])
    # fmt: on
    return wf
