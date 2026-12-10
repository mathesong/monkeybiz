"""PET head motion correction (HMC), on or off, with the FreeSurfer or the ANTs engine.

.. autofunction:: init_hmc_wf

HMC on, ``hmc.engine: freesurfer``
----------------------------------
PETPrep's ``init_pet_hmc_wf`` (``petprep.workflows.pet.hmc``) is imported and called
with the settings' values, exactly as PETPrep's ``init_pet_fit_wf`` calls it:
``fwhm = hmc.fwhm_mm``, ``start_time =
hmc.start_time_s``, ``initial_frame = hmc.init_frame``, ``memory_policy =
hmc.memory_policy``, the frame timing lists from the PET sidecar, and, when the memory
policy is ``auto``, ``fixed_frame``, ``subsample_threshold`` and ``mem_gb`` from
PETPrep's ``plan_hmc_resource_policy``. The factory has no argument for the
intensity threshold; its ``thresh`` node input is set to ``100 * hmc.threshold_frac``
after building. Its input is the PET validated by niworkflows' ``ValidateImage``
(PETPrep's ``val_pet``). Frames whose midpoint precedes ``start_time`` are not
estimated: PETPrep gives them the transform of the first estimated frame.

HMC on, ``hmc.engine: ants`` (``--hmc-engine ants``)
-------------------------------------------------
:func:`~monkeybiz.workflows.pet.hmc_ants.init_hmc_ants_wf`: the same robust-template
procedure with numpy/scipy and ``antsRegistration`` (no FreeSurfer, no FSL), returned
in place of this module's workflow with the same fields, file formats and registry.

HMC off (the monkeybiz default)
-------------------------------
A small workflow mimicking PETPrep's ``--hmc-off``: PETPrep's own
``_write_identity_xforms`` writes one identity ``AffineTransform_float_3_3`` block per
frame (nitransforms ``LinearTransformsMapping(...).to_filename(fmt='itk')``, the same
multi-block text format the HMC writes), and the reference image is built from the
unaligned frames with the configured strategy through PETPrep's reference functions
(:func:`~monkeybiz.workflows.pet.petref.resolve_petref_strategy`; ``auto`` and
``template`` become ``twa``; ``twa-window`` uses the frames of
:func:`~monkeybiz.workflows.pet.petref.window_frames`). Unlike PETPrep, which computes
both at graph-build time in its working directory, they are produced in nodes (Nipype
caching applies).

Both branches
-------------
Same output fields: ``hmc_xforms`` (one ITK text file, one block per frame, mapping the
petref grid to each original frame: ``from-orig_to-petref_mode-image_xfm.txt``),
``petref`` (the grid the series is resampled onto), ``template`` (the image
``--petref template`` uses: PETPrep's robust template, the ANTs engine's final
preprocessed template; with HMC off the same image as ``petref``), ``motion_params`` (PETPrep's
``FSLMotionParams`` on those transforms: ``trans_x/y/z`` in mm, ``rot_x/y/z`` in rad; zero
up to round-off when HMC is off), ``hmc_json`` and ``warnings_json``. A single-frame
PET always takes the HMC-off branch (PETPrep does not run HMC on a 3D image).

``hmc_json`` (``hmc.json``): ``hmc_applied`` (bool), ``engine`` (``freesurfer``,
``ants``, or null when HMC did not run), ``reason`` (why HMC did not run, or
null), ``n_frames``, ``first_estimated_frame`` (1-based; frames before it carry its
transform) or null, ``start_time_s``, ``fwhm_mm``, ``threshold_pct``, ``init_frame``,
``fixed_frame``, ``subsample_threshold``, ``memory_policy``, ``fixed_by_memory_policy``
and ``fixed_frame_warning`` (FreeSurfer engine only: PETPrep's memory policy forced
fixed-frame mode, :func:`fixed_frame_warning`, also a warning of stage ``hmc`` and a line
of the report Summary; the ANTs engine records the policy's decision in
``freesurfer_memory_policy`` and does not follow it), ``petref_strategy`` (HMC off
only: the strategy used for the unaligned reference), and with the ANTs engine ``ants``
(its settings), ``n_passes``, ``init_index`` and ``iterations`` (per-pass QC). ``warnings_json``
(``warnings.json``): ``[{"stage": "metadata" | "hmc", "message": str}]``, including the
:func:`~monkeybiz.utils.metadata.check_pet_sidecar` findings.

Transform registry
------------------
``wf.registry`` holds ``Transform(PETORIG -> PETREF, kind="per-frame-rigid",
convention="itk", label_safe=False)`` at ``WorkflowOutput("outputnode", "hmc_xforms")``,
registered by every branch (:func:`hmc_registry`). The registry refuses to pass a per-frame file to
``antsApplyTransforms``; it is applied by PETPrep's ``ResampleSeries``
(:func:`~monkeybiz.workflows.pet.native.init_native_wf`).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig
from monkeybiz.transforms.registry import (
    PETORIG,
    PETREF,
    Transform,
    TransformRegistry,
    WorkflowOutput,
)
from monkeybiz.utils.metadata import check_pet_sidecar, frame_times
from monkeybiz.workflows.pet.petref import (
    extract_reference,
    resolve_petref_strategy,
    window_frames,
    write_json,
)

os.environ.setdefault("NIPYPE_NO_ET", "1")

OUTPUT_FIELDS = ["hmc_xforms", "petref", "template", "motion_params", "hmc_json", "warnings_json"]


def fixed_frame_warning(reason: str, detail: str = "") -> str:
    """The warning (stage ``hmc``, and ``fixed_frame_warning`` in ``hmc.json``) when
    PETPrep's memory policy forces the FreeSurfer engine into fixed-frame mode (the ANTs
    engine does not follow the policy, :mod:`~monkeybiz.workflows.pet.hmc_ants`)."""
    return (f"PETPrep's HMC memory policy fixed the initial frame ({reason}){detail}: the "
            "FreeSurfer engine made one pass against that frame instead of iterating the "
            "template. The ANTs engine (--hmc-engine ants, the default) iterates whatever "
            "the frame count; the engines are not interchangeable (docs/usage.md, head "
            "motion correction); --hmc-memory-policy off keeps FreeSurfer iterating if "
            "the memory allows")


def write_identity_xforms(in_file: str) -> str:
    """Write one identity ITK transform per frame of ``in_file`` (Function node).

    Calls PETPrep's ``_write_identity_xforms`` and ``_identity_xforms_path``
    (``petprep.workflows.pet.fit``), so the file is byte-identical to PETPrep's.
    """
    import os

    import nibabel as nib
    from petprep.workflows.pet.fit import _identity_xforms_path, _write_identity_xforms

    shape = nib.load(in_file).shape
    n_frames = shape[3] if len(shape) > 3 else 1
    return str(_write_identity_xforms(n_frames, _identity_xforms_path(in_file, os.getcwd())))


def _n_frames(pet_file: str | Path) -> int:
    import nibabel as nib

    shape = nib.load(str(pet_file)).shape
    return shape[3] if len(shape) > 3 else 1


def _largemem_gb(pet_file: str | Path) -> float:
    """PETPrep's ``estimate_pet_mem_usage(pet_file)["largemem"]`` (GB)."""
    from petprep.utils.misc import estimate_pet_mem_usage

    return float(estimate_pet_mem_usage(str(pet_file))[1]["largemem"])


def hmc_info(
    cfg: MonkeybizConfig,
    enabled: bool,
    *,
    pet_file: str | Path,
    metadata: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """The build-time ``hmc.json`` fields and warnings shared by both engines.

    ``info["hmc_applied"]`` is False when HMC is off or the PET has a single frame
    (then a warning says HMC was skipped). ``info["engine"]`` is ``settings.hmc.engine``
    when HMC is applied, else None.
    """
    hmc = cfg.settings.hmc
    n_frames = _n_frames(pet_file)
    warnings = [{"stage": "metadata", "message": m} for m in check_pet_sidecar(metadata, pet_file)]
    info: dict[str, Any] = {
        "hmc_applied": bool(enabled),
        "engine": hmc.engine if enabled else None,
        "reason": None if enabled else "HMC disabled (--hmc-off, the monkeybiz default)",
        "n_frames": n_frames,
        "first_estimated_frame": None,
        "start_time_s": float(hmc.start_time_s),
        "fwhm_mm": float(hmc.fwhm_mm),
        "threshold_pct": 100 * float(hmc.threshold_frac),
        "init_frame": hmc.init_frame,
        "fixed_frame": bool(hmc.init_frame_fix),
        "subsample_threshold": None,
        "memory_policy": hmc.memory_policy,
        "fixed_by_memory_policy": False,
        "fixed_frame_warning": None,
    }
    if enabled and n_frames < 2:
        info.update(
            hmc_applied=False, engine=None, reason="single-frame PET: nothing to correct"
        )
        warnings.append(
            {"stage": "hmc", "message": "HMC requested on a single-frame PET; skipped"}
        )
    return info, warnings


def hmc_registry() -> TransformRegistry:
    """The registry of every HMC workflow: ``Transform(PETORIG, PETREF)`` (per frame)."""
    registry = TransformRegistry()
    registry.add(
        Transform(
            src=PETORIG,
            dst=PETREF,
            path=WorkflowOutput("outputnode", "hmc_xforms"),
            kind="per-frame-rigid",
            convention="itk",
            invertible=True,  # rigid per frame; ResampleSeries takes an inverse flag
            label_safe=False,
        )
    )
    return registry


def init_hmc_wf(
    cfg: MonkeybizConfig,
    enabled: bool,
    *,
    pet_file: str | Path,
    metadata: Mapping[str, Any],
    omp_nthreads: int = 1,
    name: str = "hmc_wf",
) -> pe.Workflow:
    """Build the head motion correction workflow (PETPrep's HMC, ANTs HMC, or identities).

    Inputs (``inputnode``):
        pet_file: The raw 4D PET (the same file as ``pet_file``).

    Outputs (``outputnode``): see ``OUTPUT_FIELDS`` and the module docstring.

    Call after :mod:`monkeybiz.config` is initialised: this function calls
    :func:`monkeybiz.config.populate_petprep_config` before building PETPrep's
    workflow. ``init_pet_hmc_wf`` itself reads no ``petprep.config`` value, so nothing
    in particular needs populating for this workflow.

    Args:
        cfg: Loaded configuration (``settings.hmc``, including ``engine``;
            ``settings.petref.strategy``).
        enabled: Run HMC (``--hmc``); False writes identity transforms.
        pet_file: The raw PET, read at build time (frame count, memory policy).
        metadata: Its sidecar (frame timing; checked with ``check_pet_sidecar``).
        omp_nthreads: Threads for ``mri_robust_template`` (``--omp-nthreads``; the ANTs
            engine runs one single-threaded registration per frame instead).
        name: Workflow name.

    Returns:
        The workflow, with ``wf.registry`` holding ``Transform(PETORIG, PETREF)``.
    """
    from niworkflows.interfaces.header import ValidateImage
    from petprep.interfaces.confounds import FSLMotionParams

    from monkeybiz.config import populate_petprep_config

    populate_petprep_config()

    hmc = cfg.settings.hmc
    starts, durations, _ = frame_times(metadata)
    n_frames = _n_frames(pet_file)
    info, warnings = hmc_info(cfg, enabled, pet_file=pet_file, metadata=metadata)
    enabled = info["hmc_applied"]
    if enabled and hmc.engine == "ants":
        from monkeybiz.workflows.pet.hmc_ants import init_hmc_ants_wf

        return init_hmc_ants_wf(
            cfg, omp_nthreads, pet_file=pet_file, metadata=metadata, name=name
        )

    wf = pe.Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=["pet_file"]), name="inputnode")
    outputnode = pe.Node(niu.IdentityInterface(fields=OUTPUT_FIELDS), name="outputnode")
    validate_pet = pe.Node(ValidateImage(), name="validate_pet")
    motion_params = pe.Node(FSLMotionParams(), name="motion_params")
    wf.connect(inputnode, "pet_file", validate_pet, "in_file")

    if enabled:
        from petprep.utils.misc import estimate_pet_mem_usage
        from petprep.workflows.pet.hmc import (
            get_start_frame,
            init_pet_hmc_wf,
            plan_hmc_resource_policy,
        )

        _, mem_gb = estimate_pet_mem_usage(str(pet_file))
        if hmc.memory_policy == "auto":
            policy = plan_hmc_resource_policy(
                str(pet_file),
                start_time=float(hmc.start_time_s),
                frame_durations=durations.tolist(),
                frame_start_times=starts.tolist(),
                fixed_frame=bool(hmc.init_frame_fix),
            )
            if policy["auto_limited"]:
                guard = fixed_frame_warning(
                    policy["reason"], f"; subsample threshold {policy['subsample_threshold']}"
                )
                info.update(fixed_by_memory_policy=True, fixed_frame_warning=guard)
                warnings.append({"stage": "hmc", "message": guard})
        else:
            policy = {
                "planned_memory_gb": mem_gb["filesize"],
                "fixed_frame": bool(hmc.init_frame_fix),
                "subsample_threshold": None,
            }
        start_idx = get_start_frame(durations.tolist(), float(hmc.start_time_s), starts.tolist())
        info.update(
            first_estimated_frame=start_idx + 1,
            fixed_frame=bool(policy["fixed_frame"]),
            subsample_threshold=policy["subsample_threshold"],
        )
        if start_idx == n_frames - 1:
            warnings.append(
                {
                    "stage": "hmc",
                    "message": f"no frame midpoint after start time {hmc.start_time_s} s: "
                    "PETPrep estimates motion on the last frame only",
                }
            )

        pet_hmc_wf = init_pet_hmc_wf(
            mem_gb=max(mem_gb["filesize"], policy["planned_memory_gb"]),
            omp_nthreads=omp_nthreads,
            fwhm=float(hmc.fwhm_mm),
            start_time=float(hmc.start_time_s),
            frame_durations=durations.tolist(),
            frame_start_times=starts.tolist(),
            initial_frame=hmc.init_frame,
            fixed_frame=bool(policy["fixed_frame"]),
            subsample_threshold=policy["subsample_threshold"],
            memory_policy=hmc.memory_policy,
            name="pet_hmc_wf",
        )
        # PETPrep hard-codes 20 percent; the settings set it.
        pet_hmc_wf.get_node("thresh").inputs.thresh = 100 * float(hmc.threshold_frac)
        # monkeybiz's methods paragraph replaces PETPrep's (docs/deviations-from-petprep.md)
        from monkeybiz.utils.boilerplate import hmc_freesurfer_desc

        pet_hmc_wf.__desc__ = None
        wf.__desc__ = hmc_freesurfer_desc(
            cfg, fixed=bool(policy["fixed_frame"]),
            subsample_threshold=policy["subsample_threshold"],
            fixed_by_policy=bool(info.get("fixed_by_memory_policy")),
        )  # fmt: skip
        # fmt: off
        wf.connect([
            (validate_pet, pet_hmc_wf, [("out_file", "inputnode.pet_file")]),
            (pet_hmc_wf, outputnode, [("outputnode.xforms", "hmc_xforms"),
                                      ("outputnode.petref", "petref"),
                                      ("outputnode.petref", "template")]),
            (pet_hmc_wf, motion_params, [("outputnode.xforms", "xfm_file"),
                                         ("outputnode.petref", "petref_file")]),
        ])
        # fmt: on
    else:
        used, reason, warning = resolve_petref_strategy(
            cfg.settings.petref.strategy, False, n_frames
        )
        info["petref_strategy"] = used
        if warning:
            warnings.append({"stage": "hmc", "message": warning})
        # No paragraph of its own: the reference image (petref) and the drift
        # measurement (motion_check) paragraphs say that HMC was not applied.
        identity_xforms = pe.Node(
            niu.Function(
                function=write_identity_xforms, input_names=["in_file"], output_names=["out"]
            ),
            name="identity_xforms",
        )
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
            mem_gb=_largemem_gb(pet_file),  # loads the whole series (float64)
        )
        reference.inputs.strategy = used
        reference.inputs.frame_start_times = starts.tolist()
        reference.inputs.frame_durations = durations.tolist()
        if used == "twa-window":
            # Its warnings (no frame in the window, no InjectionStart) are petref_wf's.
            reference.inputs.frames = window_frames(metadata, cfg.settings.petref.window_min)[0]
        # fmt: off
        wf.connect([
            (validate_pet, identity_xforms, [("out_file", "in_file")]),
            (validate_pet, reference, [("out_file", "pet_file")]),
            (identity_xforms, outputnode, [("out", "hmc_xforms")]),
            (reference, outputnode, [("out", "petref"), ("out", "template")]),
            (identity_xforms, motion_params, [("out", "xfm_file")]),
            (reference, motion_params, [("out", "petref_file")]),
        ])
        # fmt: on

    hmc_json = pe.Node(
        niu.Function(function=write_json, input_names=["data", "filename"], output_names=["out"]),
        name="hmc_json",
    )
    hmc_json.inputs.data = info
    hmc_json.inputs.filename = "hmc.json"
    warnings_json = pe.Node(
        niu.Function(function=write_json, input_names=["data", "filename"], output_names=["out"]),
        name="warnings_json",
    )
    warnings_json.inputs.data = warnings
    warnings_json.inputs.filename = "warnings.json"
    # fmt: off
    wf.connect([
        (motion_params, outputnode, [("out_file", "motion_params")]),
        (hmc_json, outputnode, [("out", "hmc_json")]),
        (warnings_json, outputnode, [("out", "warnings_json")]),
    ])
    # fmt: on

    wf.registry = hmc_registry()
    return wf
