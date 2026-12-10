"""The surrogate T1w stage: target CT preparation, pose search and candidate bridges.

A subject with PET and a CT but no MR receives a surrogate T1w from the donor animal
whose braincase best matches the subject's CT skull (``--surrogate-anat``). This module
prepares the target CT, registers it to every donor of the pool (the bridge) and scores
each result; :func:`generate_surrogate` (built on these functions) guards, ranks and
writes the surrogate.

Graph shape
-----------
No Nipype graph spans the candidates and no ``MapNode`` loops over them, so that one
donor never fails its target. Per target, Python code runs:

1. :func:`init_surrogate_target_wf`, the target's own CT preparation (its failure is a
   crash of that target, not a candidate row);
2. :func:`search_pose` (``settings.ct.registration_starts: rotated`` only), the head pose
   of the target CT against one donor T1w;
3. :func:`register_candidates`, which runs one small standalone workflow per candidate
   (:func:`init_candidate_wf`, every input set statically to files that already exist)
   with ``plugin="Linear"``, in its own working folder
   (``<base_dir>/cand_<NN>``, cached across reruns) and crash folder
   (``<base_dir>/cand_<NN>/crash``, never one of the run's crash files).

Candidates run concurrently in a pool of ``n_procs`` worker processes (``fork``). Not
threads: Nipype changes the working directory of the process to run each node, and the
nodes write their outputs relative to it, so two workflows run in two threads of one
process could write into each other's folders. Each registration is single-threaded
(:data:`~monkeybiz.workflows.pet.coreg.RIGID_NUM_THREADS`).

Target preparation
------------------
:func:`init_surrogate_target_wf`: the CT preparation of the CT workflows
(:func:`~monkeybiz.workflows.pet.ct._ct_preparation`: 3D, downsampled to
``settings.ct.downsample_to_mm``, windowed, the registration's skull interior); the
brain-mask clip's closed skull interior
(:func:`~monkeybiz.workflows.pet.ct.closed_skull_interior_mask`,
``species.brain_mask_refinement.ct_closing_mm``); and the cranial cavity
(:func:`target_cavity_mask`, :func:`~monkeybiz.workflows.anat.surrogate_scores.
target_cranial_cavity` with ``species.brain_mask_refinement.cavity_opening_mm`` and
``cavity_regrowth_mm``), which the scores rank.

Bridges
-------
:func:`candidate_bridge` picks, by ``settings.surrogate.bridge``, how the target CT
reaches the donor T1w:

* ``ct-to-t1w``: the CT to T1w registration of the CT workflows
  (:func:`~monkeybiz.workflows.pet.ct._ct_to_t1w`) with ``dof`` the
  ``settings.surrogate.transform`` (a Similarity or an Affine stage after the Rigid
  one) and the start rotations of the pose search; target windowed CT moving, donor
  ``desc-preproc_T1w`` fixed, fixed mask the donor brain mask dilated by
  ``species.ct_morphology.t1w_mask_dilation_mm``. Registered as
  ``Transform(CT -> T1W)``, ``kind="affine"``.
* ``ct-to-ct``: the donor's own CT, prepared as the target's, and an ``antsRegistration``
  with the same parameters, target windowed CT moving, donor windowed CT fixed, fixed
  mask the donor skull interior dilated by ``species.ct_morphology.t1w_mask_dilation_mm``,
  from the translation aligning the skull-interior centroids (no rotated starts: two
  CTs acquired with one scanner set-up share their pose). ``Transform(CT -> CTDONOR)`` at that
  output and
  ``Transform(CTDONOR -> T1W)`` at the donor's CT to T1w file (``rigid`` when its matrix
  is a proper rotation, else ``affine``).

Fixed-mask dilation of the bridge: the CT to T1w registration's fixed mask is dilated by
``species.ct_morphology.t1w_mask_dilation_mm`` whatever ``settings.coreg.dof`` (only the
PETref to T1w registration switches to ``settings.coreg.affine_mask_dilation_mm`` for an
affine dof). Its default is the width ``settings.coreg.affine_mask_dilation_mm`` was
chosen for (a mask wide enough to take in the head outline, which constrains a scale;
see that key's description), so the bridge, which estimates a scale, uses it unchanged.

Both bridges carry the target cavity and skull interior onto the donor T1w grid
(nearest neighbour, through the composed chain) and write the bridge as one ITK file
(``ComposeMultiTransform``, ``bridge_ct2t1w.txt``); :func:`score_candidate` scores it.

Failure isolation
-----------------
A candidate whose workflow raises (an ANTs non-zero exit, unreadable donor data such as
a truncated gzip, any node error), or whose result fails :func:`check_candidate`,
becomes a row with ``status: "registration failed"`` and
``reason: "registration failed: <error>"``, where ``<error>`` is the exception type and
the last non-empty line of its message (not truncated), plus the path of the crash file
when Nipype wrote one; the others proceed. The pose search is isolated the same way.

Before its workflow is built, a candidate reads the donor images the workflow uses in
full with nibabel (:func:`check_donor_images`: the ``desc-preproc_T1w``, the
``desc-brain_mask`` and, for ``ct-to-ct``, the donor's raw CT; one full read of each per
candidate), and the pose search reads its donor's images the same way. ITK reads a
truncated gzip as zeros with exit code 0, so without this read a truncated donor T1w would be
registered against half a head, could be accepted, and as the chosen donor would fail
the target when the surrogate is written.
"""

from __future__ import annotations

import logging
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig
from monkeybiz.interfaces.bids import SinkContext
from monkeybiz.transforms.convert import is_proper_rotation, itk_affine_to_matrix
from monkeybiz.transforms.nipype import connect_chain
from monkeybiz.transforms.registry import CT, CTDONOR, T1W, TransformRegistry, WorkflowOutput
from monkeybiz.utils.bids import AnatCT
from monkeybiz.utils.provenance import helper_source_hash
from monkeybiz.utils.surrogate_pool import Donor
from monkeybiz.workflows.anat.surrogate_scores import REGISTRATION_FAILED
from monkeybiz.workflows.pet.coreg import (
    RIGID_NUM_THREADS,
    SINGLE_THREAD_ENV,
    dilate_mask,
    kind_of_dof,
    linear_xfm_files,
    registration_parameters,
    rigid_transform,
)
from monkeybiz.workflows.pet.ct import (
    _ct_preparation,
    _ct_to_t1w,
    _function,
    centroid_init,
    closed_skull_interior_mask,
)

LOGGER = logging.getLogger("monkeybiz.surrogate")

#: Row ``status`` values.
REGISTERED, FAILED = "registered", REGISTRATION_FAILED
#: Bridge names (``bridge`` of a row, ``Bridge`` of the ``SurrogateAnatomy`` record).
CT_TO_T1W, CT_TO_CT = "ct-to-t1w", "ct-to-ct"
#: Outputs of :func:`init_surrogate_target_wf`.
TARGET_FIELDS = ["ct_3d", "ct_grid", "ct_window", "ct_skull", "ct_cavity", "cavity_qc"]
#: The target files a candidate workflow reads (``target`` of :func:`init_candidate_wf`).
CANDIDATE_TARGET = ("ct_window", "ct_skull", "ct_cavity")
#: Score keys of a row (all None in a failed row).
SCORE_KEYS = ("scale", "scale_factors", "anisotropy", "cavity_surface_distance_mm",
              "cavity_dice", "skull_dice", "skull_volume_ratio", "bone_correlation",
              "metric")  # fmt: skip
#: Scores that must be finite in a registered row (:func:`check_candidate`).
CHECKED_KEYS = ("metric", "scale", "anisotropy", "cavity_surface_distance_mm",
                "cavity_dice", "skull_dice", "skull_volume_ratio")  # fmt: skip
#: Working folders of a candidate and of a pose-search attempt, under ``base_dir``.
CANDIDATE_DIR = "cand_{index:02d}"
POSE_DIR = "pose_{index:02d}"
CRASH_DIR = "crash"
CAVITY_MASK = "ct_cavity_mask.nii.gz"
BRIDGE_XFM = "bridge_ct2t1w.txt"
CT2CTDONOR_XFM = "ct2ctdonor.txt"
OUTPUT_FIELDS = ["row", "bridge_xfm", "metric"]
#: The modules whose helpers the body of each wrapped Function node calls (the
#: ``code_hash`` of the node, :func:`monkeybiz.utils.provenance.helper_source_hash`).
HASHED_MODULES = {
    "closed_interior": ("monkeybiz.workflows.pet.ct", "monkeybiz.workflows.pet.coreg"),
    "ctdonor_mask_dilated": ("monkeybiz.workflows.pet.coreg",),
    "ct2ct_init": ("monkeybiz.workflows.pet.ct", "monkeybiz.transforms.convert"),
    "ct2ct_xfm": ("monkeybiz.transforms.convert",),
}


def _code_hash() -> str:
    """The ``code_hash`` of this module's Function nodes (every helper module they call)."""
    return helper_source_hash(
        "monkeybiz.workflows.anat.surrogate",
        "monkeybiz.workflows.anat.surrogate_scores",
        "monkeybiz.workflows.anat.brainmask",
        "monkeybiz.workflows.pet.ct",
        "monkeybiz.workflows.pet.coreg",
        "monkeybiz.transforms.convert",
        "monkeybiz.transforms.registry",
    )


# --------------------------------------------------------------------------------------
# Target preparation
# --------------------------------------------------------------------------------------


def target_cavity_mask(
    closed_interior: str,
    skull_interior: str,
    opening_mm: float,
    working_mm: float,
    regrowth_mm: float,
    code_hash: str | None = None,
) -> tuple[str, dict]:
    """The target CT's cranial cavity on the CT grid (Function node).

    :func:`~monkeybiz.workflows.anat.surrogate_scores.target_cranial_cavity` of the
    closed interior seeded at the skull interior; the skull interior itself when no
    cavity is found (``reason`` says why).

    Args:
        closed_interior: The closed skull interior (downsampled CT grid).
        skull_interior: The registration's skull interior on the same grid.
        opening_mm: ``species.brain_mask_refinement.cavity_opening_mm``.
        working_mm: Working resolution (``settings.ct.downsample_to_mm``).
        regrowth_mm: ``species.brain_mask_refinement.cavity_regrowth_mm``.
        code_hash: Unused; reruns the node when the helper modules change
            (:func:`monkeybiz.utils.provenance.helper_source_hash`).

    Returns:
        ``(ct_cavity_mask.nii.gz, {"cavity_ml", "skull_interior_ml", "reason"})``.
    """
    import os

    import nibabel as nib
    import numpy as np

    from monkeybiz.workflows.anat.brainmask import mask_volume_ml
    from monkeybiz.workflows.anat.surrogate import CAVITY_MASK
    from monkeybiz.workflows.anat.surrogate_scores import target_cranial_cavity
    from monkeybiz.workflows.pet.coreg import save_like

    img = nib.load(closed_interior)
    closed = np.asanyarray(img.dataobj) > 0
    skull = np.asanyarray(nib.load(skull_interior).dataobj) > 0
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    cavity, reason = target_cranial_cavity(
        closed, skull, zooms, float(opening_mm), float(working_mm), float(regrowth_mm)
    )
    out = save_like(cavity.astype(np.uint8), img, os.path.abspath(CAVITY_MASK))
    qc = {"cavity_ml": mask_volume_ml(cavity, zooms),
          "skull_interior_ml": mask_volume_ml(skull, zooms), "reason": reason}  # fmt: skip
    return out, qc


def init_surrogate_target_wf(
    cfg: MonkeybizConfig, *, ct_file: Path, name: str = "target_wf"
) -> pe.Workflow:
    """The target CT's preparation for the surrogate T1w stage (module docstring).

    Args:
        cfg: The target subject's configuration.
        ct_file: The target's anchor CT (set as ``inputnode.ct``).
        name: Workflow name.

    Returns:
        The workflow; ``outputnode`` has :data:`TARGET_FIELDS`: ``ct_3d`` (the CT as 3D),
        ``ct_grid`` (downsampled), ``ct_window`` (windowed), ``ct_skull`` (the
        registration's skull interior), ``ct_cavity`` (the cranial cavity) and
        ``cavity_qc`` (:func:`target_cavity_mask`).
    """
    ct_cfg = cfg.settings.ct
    ref = cfg.species.brain_mask_refinement
    wf = pe.Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=["ct"]), name="inputnode")
    outputnode = pe.Node(niu.IdentityInterface(fields=TARGET_FIELDS), name="outputnode")
    prep = _ct_preparation(wf, cfg, inputnode, ct_file)
    closed = _function(
        closed_skull_interior_mask,
        ["ct_file", "reference_file", "bone_threshold_hu", "closing_mm", "code_hash"],
        ["out"],
        "closed_interior",
    )
    closed.inputs.code_hash = helper_source_hash(*HASHED_MODULES["closed_interior"])
    closed.inputs.bone_threshold_hu = float(ct_cfg.bone_threshold_hu)
    closed.inputs.closing_mm = float(ref.ct_closing_mm)
    cavity = _function(
        target_cavity_mask,
        ["closed_interior", "skull_interior", "opening_mm", "working_mm", "regrowth_mm",
         "code_hash"],
        ["out", "qc"],
        "cavity",
    )  # fmt: skip
    cavity.inputs.opening_mm = float(ref.cavity_opening_mm)
    cavity.inputs.regrowth_mm = float(ref.cavity_regrowth_mm)
    cavity.inputs.working_mm = float(ct_cfg.downsample_to_mm)
    cavity.inputs.code_hash = _code_hash()
    # fmt: off
    wf.connect([
        (prep["squeeze"], closed, [("out", "ct_file")]),
        (prep["downsample"], closed, [("out", "reference_file")]),
        (closed, cavity, [("out", "closed_interior")]),
        (prep["skull"], cavity, [("out", "skull_interior")]),
        (prep["squeeze"], outputnode, [("out", "ct_3d")]),
        (prep["downsample"], outputnode, [("out", "ct_grid")]),
        (prep["window"], outputnode, [("out", "ct_window")]),
        (prep["skull"], outputnode, [("out", "ct_skull")]),
        (cavity, outputnode, [("out", "ct_cavity"), ("qc", "cavity_qc")]),
    ])
    # fmt: on
    return wf


# --------------------------------------------------------------------------------------
# Candidate workflows
# --------------------------------------------------------------------------------------


def candidate_bridge(donor: Donor, setting: str) -> str | None:
    """The bridge of one donor under ``settings.surrogate.bridge``.

    Args:
        donor: The donor.
        setting: ``auto`` (``ct-to-ct`` when the donor has a CT and its CT to T1w
            transform, else ``ct-to-t1w``), ``ct`` (``ct-to-ct``, or None when the donor
            has no CT: the caller leaves it out with a note) or ``t1w`` (``ct-to-t1w``).

    Returns:
        ``"ct-to-ct"``, ``"ct-to-t1w"`` or None.
    """
    has_ct = donor.ct is not None and donor.ct2t1w_xfm is not None
    if setting == "t1w":
        return CT_TO_T1W
    if setting == "ct":
        return CT_TO_CT if has_ct else None
    if setting == "auto":
        return CT_TO_CT if has_ct else CT_TO_T1W
    raise ValueError(f"settings.surrogate.bridge must be auto, ct or t1w, got {setting!r}")


def _identity(name: str, **values: Any) -> pe.Node:
    """An ``IdentityInterface`` node with its fields set statically."""
    node = pe.Node(niu.IdentityInterface(fields=list(values)), name=name)
    for field, value in values.items():
        setattr(node.inputs, field, value)
    return node


def _static_inputs(donor: Donor, target: dict[str, str]) -> dict[str, pe.Node]:
    """The donor T1w (``inputnode``) and the target files (``<key>_in``, field ``out``).

    ``skull_in`` also has the field ``record`` (None: the target skull interior's bone
    thresholds are in the target preparation's record, not in each candidate's start).
    """
    nodes = {"inputnode": _identity("inputnode", t1w_preproc=str(donor.t1w_preproc),
                                    t1w_brain_mask=str(donor.brain_mask))}  # fmt: skip
    for key in CANDIDATE_TARGET:
        short = key.removeprefix("ct_")
        extra = {"record": None} if short == "skull" else {}
        nodes[short] = _identity(f"{short}_in", out=str(target[key]), **extra)
    return nodes


def chosen_metric(start: dict) -> float | None:
    """The chosen start's final registration metric (Function node).

    Args:
        start: The QC record of :func:`~monkeybiz.workflows.pet.ct.select_ct_start`.

    Returns:
        The metric of ``start["chosen"]``, or None when that registration failed.
    """
    return start["metric"][start["chosen"]]


def _ct_to_ct(
    wf: pe.Workflow,
    cfg: MonkeybizConfig,
    donor: Donor,
    nodes: dict[str, pe.Node],
    transform: str,
    pet_voxel_mm: float,
) -> tuple[pe.Node, pe.Node, dict[str, pe.Node]]:
    """Add the donor CT's preparation and the target CT to donor CT registration.

    Returns:
        ``(xfm, registration, prep)``: the node whose ``forward`` output is
        ``Transform(CT -> CTDONOR)``, the registration (``metric_value``) and the donor
        CT's preparation nodes.
    """
    morph = cfg.species.ct_morphology
    donor_in = _identity("donor_ct_in", ct=str(donor.ct))
    prep = _ct_preparation(wf, cfg, donor_in, donor.ct)
    fixed_mask = _function(
        dilate_mask, ["in_file", "radius_mm", "out_name", "code_hash"], ["out"],
        "ctdonor_mask_dilated",
    )
    fixed_mask.inputs.code_hash = helper_source_hash(*HASHED_MODULES["ctdonor_mask_dilated"])
    fixed_mask.inputs.radius_mm = float(morph.t1w_mask_dilation_mm)
    fixed_mask.inputs.out_name = "ctdonor_skull_interior_dilated.nii.gz"
    init = _function(
        centroid_init, ["fixed_mask", "moving_mask", "out_name", "code_hash"], ["out"],
        "ct2ct_init",
    )
    init.inputs.code_hash = helper_source_hash(*HASHED_MODULES["ct2ct_init"])
    init.inputs.out_name = "ct2ctdonor_init.txt"
    # antsRegistration: moving = target CT, fixed = donor CT (src = CT, dst = CTDONOR).
    params = {**registration_parameters(cfg, transform, pet_voxel_mm=pet_voxel_mm),
              "verbose": True}  # fmt: skip
    registration = pe.Node(
        ants.Registration(**params, output_transform_prefix="ct2ctdonor_"),
        name="ct2ct_registration",
        n_procs=RIGID_NUM_THREADS,
    )
    xfm = _function(
        linear_xfm_files,
        ["forward_transforms", "forward_name", "inverse_name", "kind", "code_hash"],
        ["forward", "inverse"],
        "ct2ct_xfm",
    )
    xfm.inputs.code_hash = helper_source_hash(*HASHED_MODULES["ct2ct_xfm"])
    xfm.inputs.forward_name = CT2CTDONOR_XFM
    xfm.inputs.inverse_name = None
    xfm.inputs.kind = kind_of_dof(transform)
    # fmt: off
    wf.connect([
        (prep["skull"], fixed_mask, [("out", "in_file")]),
        (prep["skull"], init, [("out", "fixed_mask")]),
        (nodes["skull"], init, [("out", "moving_mask")]),
        (prep["window"], registration, [("out", "fixed_image")]),
        (nodes["window"], registration, [("out", "moving_image")]),
        (fixed_mask, registration, [("out", "fixed_image_masks")]),
        (init, registration, [("out", "initial_moving_transform")]),
        (registration, xfm, [("forward_transforms", "forward_transforms")]),
    ])
    # fmt: on
    return xfm, registration, prep


def init_candidate_wf(
    cfg: MonkeybizConfig,
    donor: Donor,
    index: int,
    *,
    bridge: str,
    transform: str,
    pet_voxel_mm: float,
    rotations: list,
    target: dict[str, str],
    name: str,
) -> pe.Workflow:
    """One candidate's bridge registration and scores (module docstring, "Bridges").

    Args:
        cfg: The target subject's configuration.
        donor: The donor.
        index: The donor's 1-based position in the pool.
        bridge: ``ct-to-t1w`` or ``ct-to-ct`` (:func:`candidate_bridge`).
        transform: ``similarity`` or ``affine`` (``settings.surrogate.transform``).
        pet_voxel_mm: Mean PET voxel size, the unit of the smoothing sigmas.
        rotations: Start rotations of the CT to T1w bridge (degrees, :func:`search_pose`);
            unused by the CT to CT bridge.
        target: The target files ``ct_window``, ``ct_skull`` and ``ct_cavity``
            (:func:`init_surrogate_target_wf`).
        name: Workflow name.

    Returns:
        The workflow; ``outputnode`` has ``row`` (:func:`score_candidate`),
        ``bridge_xfm`` (``bridge_ct2t1w.txt``, ``Transform(CT -> T1W)``) and ``metric``
        (the final registration metric). ``wf.registry`` holds the bridge's hops.

    Raises:
        ValueError: An unknown bridge, or a donor CT to T1w transform that flips an axis.
    """
    if bridge not in (CT_TO_T1W, CT_TO_CT):
        raise ValueError(f"bridge must be {CT_TO_T1W} or {CT_TO_CT}, got {bridge!r}")
    kind = kind_of_dof(transform)
    wf = pe.Workflow(name=name)
    nodes = _static_inputs(donor, target)
    inputnode = nodes["inputnode"]
    outputnode = pe.Node(niu.IdentityInterface(fields=OUTPUT_FIELDS), name="outputnode")
    wf.registry = TransformRegistry()
    score = _function(
        score_candidate,
        ["index", "donor", "bridge", "cavity_t1w", "skull_t1w", "brain_mask", "bridge_xfm",
         "ct_on_donor_ct", "donor_ct_grid", "donor_ct_3d", "bone_threshold_hu",
         "code_hash"],
        ["row"],
        "score",
    )  # fmt: skip
    score.inputs.index = int(index)
    score.inputs.donor = donor.identity()
    score.inputs.bridge = bridge
    score.inputs.brain_mask = str(donor.brain_mask)
    score.inputs.code_hash = _code_hash()

    if bridge == CT_TO_T1W:
        pose_in = _identity("pose_in", rotations=[[float(a) for a in r] for r in rotations])
        _, select = _ct_to_t1w(
            wf, cfg, inputnode, {"window": nodes["window"], "skull": nodes["skull"]},
            pet_voxel_mm, dof=transform, rotations_from=(pose_in, "rotations"),
        )  # fmt: skip
        wf.registry.add(rigid_transform(CT, T1W, WorkflowOutput("ct2t1w_xfm", "forward"), kind))
        metric = _function(chosen_metric, ["start"], ["metric"], "chosen_metric")
        wf.connect([
            (select, metric, [("start", "start")]),
            (metric, outputnode, [("metric", "metric")]),
        ])  # fmt: skip
        path = [CT, T1W]
        score.inputs.ct_on_donor_ct = None
        score.inputs.donor_ct_grid = None
        score.inputs.donor_ct_3d = None
        score.inputs.bone_threshold_hu = None
    else:
        _, registration, prep = _ct_to_ct(wf, cfg, donor, nodes, transform, pet_voxel_mm)
        donor_xfm = itk_affine_to_matrix(donor.ct2t1w_xfm)
        donor_kind = "rigid" if is_proper_rotation(donor_xfm) else "affine"
        wf.registry.add(rigid_transform(CT, CTDONOR, WorkflowOutput("ct2ct_xfm", "forward"),
                                        kind))  # fmt: skip
        wf.registry.add(rigid_transform(CTDONOR, T1W, donor.ct2t1w_xfm, donor_kind))
        path = [CT, CTDONOR, T1W]
        # The target CT on the donor CT grid, for the bone correlation.
        ct_on_donor = pe.Node(
            ants.ApplyTransforms(dimension=3, interpolation="Linear", float=True,
                                 output_image="ct_on_donor_ct.nii.gz",
                                 num_threads=RIGID_NUM_THREADS,
                                 environ=dict(SINGLE_THREAD_ENV)),
            name="ct_on_donor_ct",
        )  # fmt: skip
        connect_chain(wf, wf.registry.compose([CT, CTDONOR]), ct_on_donor)
        score.inputs.bone_threshold_hu = float(cfg.settings.ct.bone_threshold_hu)
        # fmt: off
        wf.connect([
            (nodes["window"], ct_on_donor, [("out", "input_image")]),
            (prep["window"], ct_on_donor, [("out", "reference_image")]),
            (ct_on_donor, score, [("output_image", "ct_on_donor_ct")]),
            (prep["window"], score, [("out", "donor_ct_grid")]),
            (prep["squeeze"], score, [("out", "donor_ct_3d")]),
            (registration, outputnode, [("metric_value", "metric")]),
        ])
        # fmt: on
    chain = wf.registry.compose_for_labels(path)
    for key in ("cavity", "skull"):
        carried = pe.Node(
            ants.ApplyTransforms(dimension=3, interpolation="NearestNeighbor",
                                 output_image=f"{key}_t1w.nii.gz", num_threads=RIGID_NUM_THREADS,
                                 environ=dict(SINGLE_THREAD_ENV)),
            name=f"{key}_t1w",
        )  # fmt: skip
        connect_chain(wf, chain, carried)
        wf.connect([
            (nodes[key], carried, [("out", "input_image")]),
            (inputnode, carried, [("t1w_preproc", "reference_image")]),
            (carried, score, [("output_image", f"{key}_t1w")]),
        ])  # fmt: skip
    # The bridge as one file, as init_pet_coreg_wf composes its CT initialisation.
    if any(inverse for _, inverse in chain):
        # ComposeMultiTransform's Nipype interface takes no invert flags.
        raise ValueError(f"Surrogate bridge chain needs an inverse hop: {chain}")
    bridge_chain = pe.Node(
        niu.IdentityInterface(fields=["transforms", "invert_transform_flags"]),
        name="bridge_chain",
    )
    connect_chain(wf, chain, bridge_chain)
    compose = pe.Node(
        ants.ComposeMultiTransform(dimension=3, output_transform=BRIDGE_XFM),
        name="compose_bridge",
    )
    # fmt: off
    wf.connect([
        (bridge_chain, compose, [("transforms", "transforms")]),
        (compose, score, [("output_transform", "bridge_xfm")]),
        (compose, outputnode, [("output_transform", "bridge_xfm")]),
        (score, outputnode, [("row", "row")]),
    ])
    # fmt: on
    return wf


def init_pose_wf(
    cfg: MonkeybizConfig,
    *,
    donor: Donor,
    pet_voxel_mm: float,
    target: dict[str, str],
    name: str = "pose_wf",
) -> pe.Workflow:
    """The pose search: the rigid CT to T1w registration from the rotated starts.

    The target windowed CT moving, ``donor``'s T1w fixed, from the translation and each
    rotation of :func:`~monkeybiz.workflows.pet.ct.start_rotations`.

    Args:
        cfg: The target subject's configuration.
        donor: The CT-to-T1w donor whose T1w is the fixed image.
        pet_voxel_mm: Mean PET voxel size, the unit of the smoothing sigmas.
        target: The target files (:func:`init_surrogate_target_wf`).
        name: Workflow name.

    Returns:
        The workflow; ``outputnode`` has ``start`` (the QC record of
        :func:`~monkeybiz.workflows.pet.ct.select_ct_start`) and ``ct2t1w_xfm``.
    """
    wf = pe.Workflow(name=name)
    nodes = _static_inputs(donor, target)
    outputnode = pe.Node(
        niu.IdentityInterface(fields=["start", "ct2t1w_xfm"]), name="outputnode"
    )
    xfm, select = _ct_to_t1w(
        wf, cfg, nodes["inputnode"], {"window": nodes["window"], "skull": nodes["skull"]},
        pet_voxel_mm, dof="rigid",
    )  # fmt: skip
    wf.registry = TransformRegistry()
    wf.registry.add(rigid_transform(CT, T1W, WorkflowOutput("ct2t1w_xfm", "forward")))
    wf.connect([
        (select, outputnode, [("start", "start")]),
        (xfm, outputnode, [("forward", "ct2t1w_xfm")]),
    ])  # fmt: skip
    return wf


def pose_rotations(start: dict) -> list:
    """The start rotations of the CT-to-T1w candidates from the pose search.

    Args:
        start: The pose search's chosen start (:func:`~monkeybiz.workflows.pet.ct.
            select_ct_start`).

    Returns:
        ``[]`` when the translation start won (``chosen_rotation_deg`` all zeros), else
        ``[chosen_rotation_deg]``: each candidate registers from the translation and at
        most one rotated start.
    """
    chosen = [float(a) for a in start["chosen_rotation_deg"]]
    return [chosen] if any(chosen) else []


# --------------------------------------------------------------------------------------
# Scores and checks
# --------------------------------------------------------------------------------------


def score_candidate(
    index: int,
    donor: dict,
    bridge: str,
    cavity_t1w: str,
    skull_t1w: str,
    brain_mask: str,
    bridge_xfm: str,
    ct_on_donor_ct: str | None = None,
    donor_ct_grid: str | None = None,
    donor_ct_3d: str | None = None,
    bone_threshold_hu: float | None = None,
    code_hash: str | None = None,
) -> dict:
    """One candidate row from its registration (Function node).

    Args:
        index: The donor's 1-based position in the pool.
        donor: ``Donor.identity()``.
        bridge: ``ct-to-t1w`` or ``ct-to-ct``.
        cavity_t1w: The target cranial cavity on the donor T1w grid.
        skull_t1w: The target skull interior on the donor T1w grid.
        brain_mask: The donor brain mask.
        bridge_xfm: The bridge, ``Transform(CT -> T1W)`` (ITK).
        ct_on_donor_ct: CT to CT: the target windowed CT on the donor CT grid.
        donor_ct_grid: CT to CT: the donor's windowed CT (downsampled grid): the grid of
            the bone mask and the fixed image of the bone correlation.
        donor_ct_3d: CT to CT: the donor CT on its own grid (where bone is found).
        bone_threshold_hu: CT to CT: ``settings.ct.bone_threshold_hu``.
        code_hash: Unused; reruns the node when the helper modules change.

    Returns:
        The row with ``index``, ``donor``, ``bridge``, the scores (``skull_dice`` and
        ``skull_volume_ratio`` from :func:`~monkeybiz.workflows.pet.coreg.ct_skull_check`
        without limits; ``cavity_dice`` and ``cavity_surface_distance_mm`` on the donor
        T1w grid; ``scale``, ``scale_factors`` and ``anisotropy`` from
        :func:`~monkeybiz.workflows.anat.surrogate_scores.bridge_scale`;
        ``bone_correlation``, None for CT to T1w), ``metric`` None (set by
        :func:`run_candidate`) and ``status: "registered"``. ``accepted``, ``reason``,
        ``rank``, ``chosen`` and ``bridge_xfm`` are left to the writer.
    """
    from pathlib import Path

    import nibabel as nib
    import numpy as np

    from monkeybiz.transforms.convert import point_map_ras
    from monkeybiz.transforms.registry import CT, T1W, Transform
    from monkeybiz.workflows.anat.surrogate import CT_TO_CT, REGISTERED
    from monkeybiz.workflows.anat.surrogate_scores import (
        bone_correlation,
        bridge_scale,
        dice,
        surface_distance_mm,
    )
    from monkeybiz.workflows.pet.coreg import ct_skull_check
    from monkeybiz.workflows.pet.ct import bone_on_grid

    check, _ = ct_skull_check(skull_t1w, brain_mask)
    mask_img = nib.load(brain_mask)
    brain = np.asanyarray(mask_img.dataobj) > 0
    cavity = np.asanyarray(nib.load(cavity_t1w).dataobj) > 0
    zooms = tuple(float(z) for z in mask_img.header.get_zooms()[:3])
    hop = Transform(CT, T1W, Path(bridge_xfm), "affine", "itk", True, True)
    scale, factors, anisotropy = bridge_scale(point_map_ras(hop))
    correlation = None
    if bridge == CT_TO_CT and ct_on_donor_ct and donor_ct_grid and donor_ct_3d:
        bone = bone_on_grid(donor_ct_3d, donor_ct_grid, float(bone_threshold_hu))
        moving = np.asanyarray(nib.load(ct_on_donor_ct).dataobj)
        fixed = np.asanyarray(nib.load(donor_ct_grid).dataobj)
        correlation = bone_correlation(moving, fixed, bone)
    return {
        "index": int(index),
        "donor": dict(donor),
        "bridge": bridge,
        "scale": scale,
        "scale_factors": factors,
        "anisotropy": anisotropy,
        "cavity_surface_distance_mm": surface_distance_mm(cavity, brain, zooms),
        "cavity_dice": dice(cavity, brain),
        "skull_dice": check["dice"],
        "skull_volume_ratio": check["ratio"],
        "bone_correlation": correlation,
        "metric": None,
        "status": REGISTERED,
    }


def _finite(value: Any) -> bool:
    return value is not None and math.isfinite(float(value))


def check_candidate(row: dict, bridge_xfm: str) -> None:
    """Check that a registered candidate is usable.

    Args:
        row: The candidate row (:func:`score_candidate`, ``metric`` set).
        bridge_xfm: The bridge file.

    Raises:
        ValueError: The bridge file is unreadable, not finite or has a determinant not
            above 0; or ``metric`` (the chosen start's final metric), a scale factor or
            a guard input or score is None or not finite.
    """
    import numpy as np

    try:
        M = itk_affine_to_matrix(bridge_xfm)
    except (OSError, ValueError) as exc:
        raise ValueError(f"the bridge {bridge_xfm} is unreadable: {exc}") from exc
    if not np.isfinite(M).all():
        raise ValueError(f"the bridge {bridge_xfm} is not finite")
    det = float(np.linalg.det(M[:3, :3]))
    if not det > 0:
        raise ValueError(f"the bridge {bridge_xfm} has determinant {det:g} (not above 0)")
    for key in CHECKED_KEYS:
        if not _finite(row.get(key)):
            raise ValueError(f"{key} is {row.get(key)} (not finite)")
    factors = row.get("scale_factors") or []
    if not factors or not all(_finite(f) for f in factors):
        raise ValueError(f"scale_factors are {factors} (not finite)")


def failed_row(index: int, donor: Donor, bridge: str, error: str) -> dict:
    """The row of a candidate whose registration failed.

    Args:
        index: The donor's 1-based position in the pool.
        donor: The donor.
        bridge: The bridge it was registered with.
        error: The error (exception type and message line, crash file).

    Returns:
        A row with every score key None, ``status: "registration failed"``,
        ``accepted`` False and ``reason: "registration failed: <error>"``.
    """
    row: dict[str, Any] = {"index": int(index), "donor": donor.identity(), "bridge": bridge}
    row.update(dict.fromkeys(SCORE_KEYS))
    row.update(status=FAILED, accepted=False, reason=f"{FAILED}: {error}", rank=None,
               chosen=False, bridge_xfm=None)  # fmt: skip
    return row


# --------------------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------------------


def _error_text(exc: BaseException, crash_dir: Path, since: float) -> str:
    """``<type>: <last non-empty message line>``, plus the newest crash file since ``since``."""
    lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
    text = f"{type(exc).__name__}: {lines[-1]}" if lines else type(exc).__name__
    try:
        found = [(p.stat().st_mtime, p) for p in crash_dir.glob("crash-*")]
    except OSError:  # the folder or a crash file vanished: the error is still reported
        found = []
    crashes = sorted((mtime, p) for mtime, p in found if mtime >= since)
    if crashes:
        text += f" (crash file {crashes[-1][1]})"
    return text


def _run_wf(wf: pe.Workflow, base_dir: Path, crash_dir: Path | None = None) -> Any:
    """Run ``wf`` with ``Linear`` in ``base_dir``.

    Crash files go to ``crash_dir``, by default ``base_dir/crash``.

    Returns:
        The values connected to its ``outputnode``, by field. Nipype drops identity
        nodes from the graph it executes, so they are read from the nodes feeding it.
    """
    base_dir.mkdir(parents=True, exist_ok=True)
    wf.base_dir = str(base_dir)
    wf.config["execution"].update({
        "crashdump_dir": str(base_dir / CRASH_DIR if crash_dir is None else crash_dir),
        "crashfile_format": "txt",
        "stop_on_first_crash": True,
    })  # fmt: skip
    graph = wf.run(plugin="Linear")
    executed = {n.name: n for n in graph.nodes()}
    values = {}
    for src, _, data in wf._graph.in_edges(wf.get_node("outputnode"), data=True):
        outputs = executed[src.name].result.outputs
        for src_field, dst_field in data["connect"]:
            values[dst_field] = getattr(outputs, src_field)
    return SimpleNamespace(**values)


def check_donor_images(donor: Donor, bridge: str) -> None:
    """Read each donor image the candidate workflow uses in full (module docstring).

    Args:
        donor: The donor.
        bridge: ``ct-to-t1w`` or ``ct-to-ct`` (the donor's raw CT is read for the latter).

    Raises:
        ValueError: An image cannot be read in full, naming it, with the exception type
            and the first line of its message.
    """
    import nibabel as nib
    import numpy as np

    images = [donor.t1w_preproc, donor.brain_mask]
    if bridge == CT_TO_CT:
        images.append(donor.ct)
    for path in images:
        try:
            np.asanyarray(nib.load(str(path)).dataobj)
        except Exception as e:  # noqa: BLE001 - any read failure fails the candidate
            first = next((line.strip() for line in str(e).splitlines() if line.strip()), "")
            detail = f"{type(e).__name__}: {first}" if first else type(e).__name__
            raise ValueError(f"donor image cannot be read in full: {path} ({detail})") from e


def run_candidate(
    cfg: MonkeybizConfig,
    donor: Donor,
    index: int,
    *,
    bridge: str,
    transform: str,
    pet_voxel_mm: float,
    rotations: list,
    target: dict[str, str],
    base_dir: Path,
) -> tuple[dict, str]:
    """Build, run and check one candidate's workflow (:func:`init_candidate_wf`).

    Args:
        cfg: The target subject's configuration.
        donor: The donor.
        index: The donor's 1-based position in the pool.
        bridge: ``ct-to-t1w`` or ``ct-to-ct``.
        transform: ``similarity`` or ``affine``.
        pet_voxel_mm: Mean PET voxel size.
        rotations: Start rotations of a CT to T1w bridge.
        target: The target files.
        base_dir: The candidate's working folder (``<base>/cand_<NN>``).

    Returns:
        ``(row, bridge file)``, the row's ``metric`` set.

    Raises:
        Exception: Any failure of :func:`check_donor_images`, the build, the run or
            :func:`check_candidate`.
    """
    check_donor_images(donor, bridge)
    wf = init_candidate_wf(cfg, donor, index, bridge=bridge, transform=transform,
                           pet_voxel_mm=pet_voxel_mm, rotations=rotations, target=target,
                           name=f"{CANDIDATE_DIR.format(index=index)}_wf")  # fmt: skip
    outputs = _run_wf(wf, Path(base_dir))
    row = dict(outputs.row)
    metric = outputs.metric
    row["metric"] = None if metric is None else float(metric)
    check_candidate(row, outputs.bridge_xfm)
    return row, str(outputs.bridge_xfm)


def _candidate_job(
    cfg: MonkeybizConfig, donor: Donor, index: int, bridge: str, kwargs: dict, cand_dir: Path
) -> tuple[dict, str | None, str | None]:
    """One candidate in a worker process: ``(row, bridge file, error)``; never raises."""
    since = time.time()
    try:
        row, xfm = run_candidate(cfg, donor, index, bridge=bridge, base_dir=cand_dir, **kwargs)
    except Exception as exc:  # noqa: BLE001 - any failure is this candidate's row
        error = _error_text(exc, cand_dir / CRASH_DIR, since)
        return failed_row(index, donor, bridge, error), None, error
    return row, xfm, None


def register_candidates(
    cfg: MonkeybizConfig,
    donors: list[Donor],
    bridges: list[str],
    *,
    transform: str,
    pet_voxel_mm: float,
    rotations: list,
    target: dict[str, str],
    base_dir: Path,
    n_procs: int,
) -> tuple[list[dict], list[str | None]]:
    """Register every donor of the pool, each candidate isolated (module docstring).

    Args:
        cfg: The target subject's configuration.
        donors: The pool, in pool order.
        bridges: The bridge of each donor (:func:`candidate_bridge`).
        transform: ``settings.surrogate.transform``.
        pet_voxel_mm: Mean PET voxel size.
        rotations: Start rotations of the CT to T1w bridges (:func:`search_pose`).
        target: The target files (:func:`init_surrogate_target_wf`).
        base_dir: ``<work>/surrogate/sub-<s>``; candidate ``NN`` runs in ``cand_<NN>``.
        n_procs: Candidates run at the same time (worker processes).

    Returns:
        ``(rows, bridge files)`` in pool order; a failed candidate's row has
        ``status: "registration failed"`` and its bridge file is None. Never raises for
        a candidate.
    """
    base_dir = Path(base_dir)
    kwargs = {"transform": transform, "pet_voxel_mm": pet_voxel_mm,
              "rotations": rotations, "target": target}  # fmt: skip
    jobs = [(index, donor, bridge, base_dir / CANDIDATE_DIR.format(index=index))
            for index, (donor, bridge) in enumerate(zip(donors, bridges, strict=True),
                                                    start=1)]  # fmt: skip
    results: list[tuple[dict, str | None]] = []
    since = time.time()
    context = multiprocessing.get_context("fork")
    workers = max(min(int(n_procs), len(jobs)), 1)  # no idle worker is forked
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = [pool.submit(_candidate_job, cfg, donor, index, bridge, kwargs, cand_dir)
                   for index, donor, bridge, cand_dir in jobs]  # fmt: skip
        for (index, donor, bridge, cand_dir), future in zip(jobs, futures, strict=True):
            try:
                row, xfm, error = future.result()
            except Exception as exc:  # noqa: BLE001 - a worker that died
                error = _error_text(exc, cand_dir / CRASH_DIR, since)
                row, xfm = failed_row(index, donor, bridge, error), None
            if error is not None:
                LOGGER.warning("Surrogate candidate %d (%s, %s): registration failed: %s",
                               index, donor.describe(), bridge, error)  # fmt: skip
            results.append((row, xfm))
    return [row for row, _ in results], [xfm for _, xfm in results]


def _run_pose(
    cfg: MonkeybizConfig,
    donor: Donor,
    *,
    pet_voxel_mm: float,
    target: dict[str, str],
    base_dir: Path,
) -> dict:
    """Run the pose search against ``donor`` (:func:`init_pose_wf`).

    Returns:
        The chosen start (:func:`~monkeybiz.workflows.pet.ct.select_ct_start`).

    Raises:
        ValueError: A donor image cannot be read in full (:func:`check_donor_images`),
            or the chosen start's final metric is not finite.
    """
    check_donor_images(donor, CT_TO_T1W)
    wf = init_pose_wf(cfg, donor=donor, pet_voxel_mm=pet_voxel_mm, target=target)
    start = _run_wf(wf, Path(base_dir)).start
    if not _finite(chosen_metric(start)):
        raise ValueError("no start of the pose search has a finite final metric")
    return start


def search_pose(
    cfg: MonkeybizConfig,
    donors: list[Donor],
    bridges: list[str],
    *,
    pet_voxel_mm: float,
    target: dict[str, str],
    base_dir: Path,
) -> dict | None:
    """The head pose of the target CT, for the start rotations of the candidates.

    Only with ``settings.ct.registration_starts: rotated``. The rigid CT to T1w
    registration from every start of :func:`~monkeybiz.workflows.pet.ct.start_rotations`
    runs against the first CT-to-T1w donor in pool order (donors scanned with one MR set-up
    usually share their head pose), and on a failure against the next one, each failure recorded.

    Args:
        cfg: The target subject's configuration.
        donors: The pool, in pool order.
        bridges: The bridge of each donor.
        pet_voxel_mm: Mean PET voxel size.
        target: The target files.
        base_dir: ``<work>/surrogate/sub-<s>``; attempt ``NN`` runs in ``pose_<NN>``.

    Returns:
        None when no search runs (translation starts, or no CT-to-T1w donor); else the
        ``PoseSearch`` record ``{"donor", "start", "rotations", "failed"}``:
        ``donor`` (``Donor.identity()``) and ``start`` of the successful attempt (None
        when every attempt failed), ``rotations`` (:func:`pose_rotations`; ``[]`` when
        every attempt failed) and ``failed``, ``[{"donor", "reason"}]``.
    """
    if cfg.settings.ct.registration_starts != "rotated":
        return None
    pose_donors = [(index, donor) for index, (donor, bridge)
                   in enumerate(zip(donors, bridges, strict=True), start=1)
                   if bridge == CT_TO_T1W]  # fmt: skip
    if not pose_donors:
        return None
    failed = []
    for index, donor in pose_donors:
        pose_dir = Path(base_dir) / POSE_DIR.format(index=index)
        since = time.time()
        try:
            start = _run_pose(cfg, donor, pet_voxel_mm=pet_voxel_mm, target=target,
                              base_dir=pose_dir)  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - try the next donor
            reason = f"{FAILED}: {_error_text(exc, pose_dir / CRASH_DIR, since)}"
            LOGGER.warning("Surrogate pose search against %s: %s", donor.describe(), reason)
            failed.append({"donor": donor.identity(), "reason": reason})
            continue
        return {"donor": donor.identity(), "start": start, "rotations": pose_rotations(start),
                "failed": failed}  # fmt: skip
    LOGGER.warning("Surrogate pose search: every attempt failed; the candidates register "
                   "from the translation start only")  # fmt: skip
    return {"donor": None, "start": None, "rotations": [], "failed": failed}


# --------------------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------------------


def _raw_uri(path: Path, raw_root: Path | None, subject: str) -> str:
    """``bids:raw:<path relative to the raw dataset>`` (from ``sub-<s>`` without a root).

    Raises:
        ValueError: ``path`` is neither under ``raw_root`` nor under a ``sub-<s>`` folder.
    """
    path = Path(path).absolute()
    if raw_root is not None and path.is_relative_to(Path(raw_root).absolute()):
        rel = path.relative_to(Path(raw_root).absolute())
    else:
        parts = path.parts
        if f"sub-{subject}" not in parts:
            raise ValueError(f"cannot make a bids:raw: URI of {path}: it is not under the "
                             f"raw dataset and has no sub-{subject} folder")  # fmt: skip
        rel = Path(*parts[parts.index(f"sub-{subject}"):])
    return f"bids:raw:{rel.as_posix()}"


def anchor_record(anchor_ct: AnatCT, raw_root: Path | None, subject: str) -> dict:
    """The ``AnchorCT`` sidecar object of the surrogate T1w.

    Args:
        anchor_ct: The target's anchor CT.
        raw_root: The raw dataset (``DatasetLinks`` ``raw``), or None.
        subject: The target subject label without ``sub-``.

    Returns:
        ``{"URI", "SourceChecksum", "Session", "AcquisitionTime", "Reason"}``.
    """
    from monkeybiz.utils.checksum import image_content_sha256

    when = anchor_ct.ct_acq_time
    return {"URI": _raw_uri(anchor_ct.ct, raw_root, subject),
            "SourceChecksum": image_content_sha256(anchor_ct.ct),
            "Session": anchor_ct.session or None,
            "AcquisitionTime": when.isoformat() if when else None,
            "Reason": anchor_ct.reason}  # fmt: skip


def generate_surrogate(
    cfg: MonkeybizConfig,
    *,
    subject: str,
    anchor_ct: AnatCT,
    donors: list[Donor],
    ctx: SinkContext,
    work_dir: Path,
    run_uuid: str,
    n_procs: int,
) -> tuple[Path | None, Path]:
    """Generate one target's surrogate T1w (module docstring, "Graph shape").

    In order: the target's preparation (:func:`init_surrogate_target_wf`, working folder
    ``<work>/surrogate/sub-<s>``, crash files in ``<out>/sub-<s>/log/<run_uuid>``); the
    bridge of each donor (:func:`candidate_bridge`; a donor without one is left out with
    a logged note); the pose search (:func:`search_pose`, rotated starts only); the
    candidates (:func:`register_candidates`, from this process, ``n_procs`` at a time);
    and :func:`~monkeybiz.workflows.anat.surrogate_write.write_surrogate`. The index of a
    candidate is its position among the donors kept, in pool order, everywhere.

    Args:
        cfg: The target subject's configuration.
        subject: The target subject label (with or without ``sub-``).
        anchor_ct: The target's anchor CT (its session's first PET sets the smoothing).
        donors: The target's pool, in pool order.
        ctx: The run's sink context (output folder, ``DatasetLinks``, ``ConfigFiles``).
        work_dir: The run's working directory.
        run_uuid: This run's identifier.
        n_procs: Candidates registered at the same time.

    Returns:
        ``(surrogate T1w or None, candidate table)``: None when no candidate was accepted
        (every one failed its registration or was rejected by the guards).

    Raises:
        RuntimeError: The target's own preparation workflow failed (its crash file is in
            ``<out>/sub-<s>/log/<run_uuid>``).
        OSError: The anchor CT cannot be read for its checksum
            (:func:`anchor_record`), or ``write_surrogate`` cannot copy a bridge or write
            a JSON file or the image (for example a full disk).
        Exception: Producing the image failed in ``write_surrogate`` (an
            ``antsApplyTransforms`` error of the affine transform, truncated donor data);
            no image is left then.
        ValueError: The anchor CT has no ``bids:raw:`` path (:func:`_raw_uri`).

        S10 treats every one of these as a crash of this target: the other targets go
        on. A candidate's failure never raises (it is a ``registration failed`` row).
    """
    from monkeybiz.workflows.anat import surrogate_write
    from monkeybiz.workflows.pet.coreg import pet_voxel_size_mm

    subject = subject.removeprefix("sub-")
    settings = cfg.settings.surrogate
    output_dir = Path(ctx.output_dir)
    base_dir = Path(work_dir) / "surrogate" / f"sub-{subject}"
    crash_dir = output_dir / f"sub-{subject}" / "log" / run_uuid
    # Before any registration: a CT that cannot be named or read fails at once.
    anchor = anchor_record(anchor_ct, ctx.dataset_links.get("raw"), subject)
    wf = init_surrogate_target_wf(cfg, ct_file=anchor_ct.ct)
    outputs = _run_wf(wf, base_dir, crash_dir=crash_dir)
    target = {key: str(getattr(outputs, key)) for key in CANDIDATE_TARGET}
    kept, bridges = [], []
    for donor in donors:
        bridge = candidate_bridge(donor, settings.bridge)
        if bridge is None:
            LOGGER.log(25, "sub-%s: surrogate donor %s left out: settings.surrogate.bridge "
                       "is %s and it has no CT", subject, donor.describe(),
                       settings.bridge)  # fmt: skip
            continue
        kept.append(donor)
        bridges.append(bridge)
    pet_voxel_mm = pet_voxel_size_mm(anchor_ct.pet)
    pose = None
    if cfg.settings.ct.registration_starts == "rotated":
        pose = search_pose(cfg, kept, bridges, pet_voxel_mm=pet_voxel_mm, target=target,
                           base_dir=base_dir)  # fmt: skip
    rows, xfms = register_candidates(
        cfg, kept, bridges, transform=settings.transform, pet_voxel_mm=pet_voxel_mm,
        rotations=pose["rotations"] if pose else [], target=target, base_dir=base_dir,
        n_procs=n_procs)  # fmt: skip
    morph = cfg.species.ct_morphology
    guards = {"min_dice": float(morph.min_skull_brain_dice),
              "volume_ratio": [float(v) for v in morph.skull_to_brain_volume_ratio],
              "scale_range": [float(v) for v in settings.scale_range],
              "max_anisotropy": float(settings.max_anisotropy)}  # fmt: skip
    path = surrogate_write.write_surrogate(
        rows, xfms, donors=kept, subject=subject, output_dir=output_dir, run_uuid=run_uuid,
        transform=settings.transform, rank_by=settings.rank_by, guards=guards,
        anchor=anchor, pose=pose,
        cavity_qc=dict(outputs.cavity_qc), config_files=list(ctx.config_files),
        ct_window=target["ct_window"],
        hu_window=[float(v) for v in cfg.settings.ct.hu_window])  # fmt: skip
    return path, surrogate_write.candidates_log_path(output_dir, subject, run_uuid)
