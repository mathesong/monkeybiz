"""T1w to template (NMT31Sym) normalisation with antsRegistration.

.. autofunction:: init_normalisation_wf

The brain-extracted T1w (moving) is registered to the template brain (fixed,
``template.t1w_brain`` at ``template.registration_res_index``) with rigid and affine stages
(MI) and a SyN stage (CC), both images masked, started from the affine of the
brain-extraction registration (``inputnode.init_xfm``; a centre-of-mass start is not
enough for a head pitched tens of degrees from the template). Every number comes from
``species.normalisation`` (see :func:`registration_parameters`). The forward composite
transform is ``Transform(src=T1W, dst=NMT)`` (moving to fixed) and the inverse composite is
``Transform(src=NMT, dst=T1W)``; :func:`monkeybiz.workflows.anat.base.init_anat_preproc_wf`
registers both.

The Jacobian determinant QC uses only the SyN displacement field (the composite is
disassembled into its affine and displacement-field parts), as ANTs does, so the global
brain-size difference between subject and template does not dominate the metric.

The template-mask QC (:func:`template_mask_qc`) carries the template brain mask onto the
T1w with ``std2anat`` and compares it with the T1w brain mask (Dice); below
``species.normalisation.min_template_mask_dice`` a warning is written. It catches a
normalisation that lands in the wrong place, which neither the Jacobian nor the brain
volume does.
"""

from __future__ import annotations

from typing import Any

from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig
from monkeybiz.transforms.registry import NMT, T1W
from monkeybiz.utils.templates import template_path

# Names of the composite transform files (registry spaces, PETPrep/nipreps naming).
ANAT2STD_XFM = f"from-{T1W.name}_to-{NMT.name}_mode-image_xfm.h5"
STD2ANAT_XFM = f"from-{NMT.name}_to-{T1W.name}_mode-image_xfm.h5"


def registration_parameters(
    cfg: MonkeybizConfig,
    stages: list[str],
    iterations: list[list[int]],
    omp_nthreads: int = 1,
) -> dict[str, Any]:
    """Return ``nipype.interfaces.ants.Registration`` inputs for the given stages.

    Linear stages (``Rigid``, ``Affine``) use MI with regular sampling; ``SyN`` uses CC.
    Every stage runs the coarsest ``len(iterations[i])`` levels of
    ``species.normalisation.shrink_factors`` and ``smoothing_sigmas`` (all stages of one
    call must use the same number of levels).

    Args:
        cfg: Loaded configuration.
        stages: antsRegistration transform names, for example ``["Rigid", "Affine", "SyN"]``.
        iterations: Iterations per level for each stage.
        omp_nthreads: Threads for antsRegistration.

    Returns:
        Keyword arguments for ``ants.Registration`` (images and masks not included).
    """
    norm = cfg.species.normalisation
    reg = norm.registration
    n_levels = {len(its) for its in iterations}
    if len(n_levels) != 1:
        raise ValueError(f"All stages must use the same number of levels: {iterations}")
    (levels,) = n_levels
    params, metric, radius, strategy, percentage = [], [], [], [], []
    for stage in stages:
        if stage == "SyN":
            params.append((reg.syn_gradient_step, reg.syn_update_variance, reg.syn_total_variance))
            metric.append("CC")
            radius.append(reg.cc_radius)
            strategy.append("None")
            percentage.append(None)
        else:
            params.append((reg.linear_gradient_step,))
            metric.append("MI")
            radius.append(reg.mi_bins)
            # 1.0 is dense sampling (deterministic); Regular sampling jitters with the
            # random seed, which can move the brain mask by millilitres between runs.
            dense = reg.mi_sampling_percentage >= 1
            strategy.append("None" if dense else "Regular")
            percentage.append(1.0 if dense else reg.mi_sampling_percentage)
    n = len(stages)
    return {
        "dimension": 3,
        "transforms": list(stages),
        "transform_parameters": params,
        "metric": metric,
        "metric_weight": [1.0] * n,
        "radius_or_number_of_bins": radius,
        "sampling_strategy": strategy,
        "sampling_percentage": percentage,
        "number_of_iterations": [list(its) for its in iterations],
        "convergence_threshold": [reg.convergence_threshold] * n,
        "convergence_window_size": [reg.convergence_window] * n,
        "shrink_factors": [list(norm.shrink_factors[:levels])] * n,
        "smoothing_sigmas": [list(norm.smoothing_sigmas[:levels])] * n,
        "sigma_units": ["vox"] * n,
        "winsorize_lower_quantile": reg.winsorize_quantiles[0],
        "winsorize_upper_quantile": reg.winsorize_quantiles[1],
        "use_histogram_matching": True,
        # [fixed, moving, 1]: align the centres of mass before the first stage
        "initial_moving_transform_com": 1,
        "collapse_output_transforms": True,
        "float": True,
        "verbose": False,  # antsRegistration default verbosity, -v 0
        "num_threads": omp_nthreads,
    }


def init_normalisation_wf(
    cfg: MonkeybizConfig, *, omp_nthreads: int = 1, name: str = "normalisation_wf"
) -> pe.Workflow:
    """Register the brain-extracted T1w to the template brain.

    Inputs (``inputnode``):
        t1w_brain: Brain-extracted, bias-corrected T1w (moving).
        brain_mask: T1w brain mask (moving mask).
        init_xfm: Initial moving transform (T1w to template affine, ITK).
        t1w_preproc: Whole-head bias-corrected T1w, resampled to template space as
            ``t1w_std``.

    Outputs (``outputnode``):
        anat2std_xfm: ITK composite ``from-T1w_to-NMT31Sym_mode-image_xfm.h5``,
            ``Transform(src=T1W, dst=NMT)``.
        std2anat_xfm: ITK composite ``from-NMT31Sym_to-T1w_mode-image_xfm.h5``,
            ``Transform(src=NMT, dst=T1W)``.
        t1w_std: ``t1w_preproc`` on the template registration grid.
        jacobian: Jacobian determinant of the SyN displacement field (template grid).
        qc_json: ``jacobian_qc.json`` (see :func:`jacobian_qc`).
        mask_qc_json: ``template_mask_qc.json`` (see :func:`template_mask_qc`).
        warnings_json: Warnings list (stage ``normalisation``).

    Args:
        cfg: Loaded configuration.
        omp_nthreads: Threads for each ANTs call.
        name: Workflow name.
    """
    tpl = cfg.species.template
    reg = cfg.species.normalisation.registration
    res = tpl.registration_res_index
    fixed_image = template_path(cfg, tpl.t1w_brain, res)  # fixed: template brain
    fixed_mask = template_path(cfg, tpl.brain_mask, res)

    from monkeybiz.utils.boilerplate import normalisation_desc

    wf = pe.Workflow(name=name)
    wf.__desc__ = normalisation_desc(cfg)

    inputnode = pe.Node(
        niu.IdentityInterface(fields=["t1w_brain", "brain_mask", "t1w_preproc", "init_xfm"]),
        name="inputnode",
    )
    outputnode = pe.Node(
        niu.IdentityInterface(
            fields=[
                "anat2std_xfm",
                "std2anat_xfm",
                "t1w_std",
                "jacobian",
                "qc_json",
                "mask_qc_json",
                "warnings_json",
            ]
        ),
        name="outputnode",
    )

    stages = ["Rigid", "Affine", "SyN"]
    params = registration_parameters(
        cfg,
        stages,
        [reg.rigid_iterations, reg.affine_iterations, reg.syn_iterations],
        omp_nthreads,
    )
    params.pop("initial_moving_transform_com")  # started from inputnode.init_xfm
    registration = pe.Node(
        ants.Registration(
            **params,
            fixed_image=str(fixed_image),
            fixed_image_masks=[str(fixed_mask)] * len(stages),
            write_composite_transform=True,
            output_warped_image=True,
            output_transform_prefix="anat2std_",
        ),
        name="registration",
        n_procs=omp_nthreads,
    )
    moving_masks = pe.Node(
        niu.Function(function=_repeat, input_names=["item", "n"], output_names=["out"]),
        name="moving_masks",
    )
    moving_masks.inputs.n = len(stages)

    name_fwd = pe.Node(niu.Rename(format_string=ANAT2STD_XFM), name="name_anat2std_xfm")
    name_inv = pe.Node(niu.Rename(format_string=STD2ANAT_XFM), name="name_std2anat_xfm")

    t1w_std = pe.Node(
        ants.ApplyTransforms(
            dimension=3,
            reference_image=str(template_path(cfg, tpl.t1w, res)),
            interpolation="LanczosWindowedSinc",
            float=True,
            num_threads=omp_nthreads,
        ),
        name="t1w_std",
        n_procs=omp_nthreads,
    )

    split_xfm = pe.Node(
        niu.Function(
            function=displacement_field_of,
            input_names=["composite"],
            output_names=["displacement_field"],
        ),
        name="split_xfm",
    )
    jacobian = pe.Node(
        ants.CreateJacobianDeterminantImage(imageDimension=3, outputImage="jacobian.nii.gz"),
        name="jacobian",
    )
    jacobian_stats = pe.Node(
        niu.Function(
            function=jacobian_qc,
            input_names=["jacobian", "template_mask", "jacobian_range"],
            output_names=["qc_json"],
        ),
        name="jacobian_qc",
    )
    jacobian_stats.inputs.template_mask = str(fixed_mask)
    jacobian_stats.inputs.jacobian_range = list(cfg.species.normalisation.jacobian_range)
    mask_t1w = pe.Node(
        ants.ApplyTransforms(
            dimension=3,
            input_image=str(fixed_mask),
            interpolation="GenericLabel",
            num_threads=omp_nthreads,
        ),
        name="template_mask_t1w",
        n_procs=omp_nthreads,
    )
    mask_qc = pe.Node(
        niu.Function(
            function=template_mask_qc,
            input_names=["warped_mask", "brain_mask", "min_dice"],
            output_names=["qc_json", "warnings_json"],
        ),
        name="template_mask_qc",
    )
    mask_qc.inputs.min_dice = float(cfg.species.normalisation.min_template_mask_dice)

    # fmt: off
    wf.connect([
        (inputnode, registration, [("t1w_brain", "moving_image"),
                                   (("init_xfm", _as_list), "initial_moving_transform")]),
        (inputnode, moving_masks, [("brain_mask", "item")]),
        (moving_masks, registration, [("out", "moving_image_masks")]),
        (registration, name_fwd, [("composite_transform", "in_file")]),
        (registration, name_inv, [("inverse_composite_transform", "in_file")]),
        (inputnode, t1w_std, [("t1w_preproc", "input_image")]),
        (name_fwd, t1w_std, [(("out_file", _as_list), "transforms")]),
        (name_fwd, split_xfm, [("out_file", "composite")]),
        (split_xfm, jacobian, [("displacement_field", "deformationField")]),
        (jacobian, jacobian_stats, [("jacobian_image", "jacobian")]),
        (name_fwd, outputnode, [("out_file", "anat2std_xfm")]),
        (name_inv, outputnode, [("out_file", "std2anat_xfm")]),
        (t1w_std, outputnode, [("output_image", "t1w_std")]),
        (jacobian, outputnode, [("jacobian_image", "jacobian")]),
        (jacobian_stats, outputnode, [("qc_json", "qc_json")]),
        (inputnode, mask_t1w, [("t1w_preproc", "reference_image")]),
        (name_inv, mask_t1w, [(("out_file", _as_list), "transforms")]),
        (mask_t1w, mask_qc, [("output_image", "warped_mask")]),
        (inputnode, mask_qc, [("brain_mask", "brain_mask")]),
        (mask_qc, outputnode, [("qc_json", "mask_qc_json"),
                               ("warnings_json", "warnings_json")]),
    ])
    # fmt: on
    return wf


# Function-node and connection helpers are re-executed by Nipype from their source, so
# their annotations must only use builtins.
def _repeat(item: str, n: int) -> list:
    return [item] * n


def _as_list(item: str) -> list:
    return [item]


def displacement_field_of(composite: str) -> str:
    """Return the SyN displacement field of an ANTs composite (affine then field).

    Runs ``CompositeTransformUtil --disassemble`` in the working directory. Nipype's
    ``CompositeTransformUtil`` interface expects older ANTs output names
    (``00_<prefix>_...``); ANTs 2.6 writes ``<prefix>_01_DisplacementFieldTransform.nii.gz``,
    so the field is found by suffix.
    """
    import glob
    import os
    import subprocess

    subprocess.run(["CompositeTransformUtil", "--disassemble", composite, "part"], check=True)
    fields = glob.glob(os.path.abspath("*DisplacementFieldTransform.nii.gz"))
    if len(fields) != 1:
        raise RuntimeError(f"Expected one displacement field in {composite}, found {fields}")
    return fields[0]


def jacobian_qc(jacobian: str, template_mask: str, jacobian_range: list[float]) -> str:
    """Summarise a Jacobian determinant map inside the template brain mask.

    Writes ``jacobian_qc.json`` in the working directory with ``jacobian_min``,
    ``jacobian_max``, ``frac_outside_<min>_<max>`` (the fraction of mask voxels outside
    ``jacobian_range``, for example ``frac_outside_0.5_2``), ``jacobian_range`` and
    ``n_voxels``.

    Returns:
        Absolute path of the JSON file.
    """
    import json
    import os

    import nibabel as nib
    import numpy as np

    jac = np.asanyarray(nib.load(jacobian).dataobj, dtype=np.float64)
    mask = np.asanyarray(nib.load(template_mask).dataobj) > 0
    if jac.shape[:3] != mask.shape[:3]:
        raise ValueError(
            f"Jacobian grid {jac.shape} differs from the template mask grid {mask.shape}"
        )
    values = jac.reshape(mask.shape)[mask]
    lo, hi = (float(v) for v in jacobian_range)
    qc = {
        "jacobian_min": float(values.min()),
        "jacobian_max": float(values.max()),
        f"frac_outside_{lo:g}_{hi:g}": float(np.mean((values < lo) | (values > hi))),
        "jacobian_range": [lo, hi],
        "n_voxels": int(values.size),
    }
    out = os.path.abspath("jacobian_qc.json")
    with open(out, "w") as f:
        json.dump(qc, f, indent=2)
    return out


def template_mask_qc(warped_mask: str, brain_mask: str, min_dice: float) -> tuple[str, str]:
    """Dice of the template brain mask carried onto the T1w with the T1w brain mask.

    Writes ``template_mask_qc.json`` (``template_mask_dice``, ``min_template_mask_dice``,
    ``within_range``) and ``normalisation_warnings.json`` (a warning when the Dice is
    below ``min_dice``) in the working directory.

    Returns:
        Absolute paths of the QC JSON and the warnings JSON.
    """
    import json
    import os

    import nibabel as nib
    import numpy as np

    a = np.asanyarray(nib.load(warped_mask).dataobj) > 0
    b = np.asanyarray(nib.load(brain_mask).dataobj) > 0
    if a.shape != b.shape:
        raise ValueError(f"Warped template mask grid {a.shape} differs from {b.shape}")
    total = int(a.sum() + b.sum())
    dice = float(2 * np.count_nonzero(a & b) / total) if total else 0.0
    within = dice >= min_dice
    warnings = []
    if not within:
        warnings.append(
            {
                "stage": "normalisation",
                "message": f"The template brain mask carried onto the T1w by the normalisation "
                f"overlaps the T1w brain mask with Dice {dice:.3f} (minimum {min_dice:g}): "
                "either the brain mask is misplaced (check the brain mask and head-pose search "
                "panels) or the normalisation failed; every atlas and reference region may be "
                "misplaced.",
            }
        )
    qc_json = os.path.abspath("template_mask_qc.json")
    with open(qc_json, "w") as f:
        json.dump(
            {"template_mask_dice": dice, "min_template_mask_dice": float(min_dice),
             "within_range": within},
            f,
            indent=2,
        )
    warnings_json = os.path.abspath("normalisation_warnings.json")
    with open(warnings_json, "w") as f:
        json.dump(warnings, f, indent=2)
    return qc_json, warnings_json
