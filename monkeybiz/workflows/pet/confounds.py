"""PET confounds: PETPrep's confounds workflow with the species head radius.

.. autofunction:: init_confounds_wf

PETPrep's ``init_pet_confs_wf`` (``petprep.workflows.pet.confounds``) is imported
whole: motion parameters (``FSLMotionParams``: ``trans_x/y/z`` in mm, ``rot_x/y/z`` in
rad), framewise displacement (``FramewiseDisplacement``), RMSD (``FSLRMSDeviation``),
DVARS, global/CSF/WM signals, their derivatives and squares, and ``motion_outlierXX``
spike columns. PETPrep's FD radius is a node input (50 mm by default), not
a literal, so FD is not reimplemented: the ``fdisp`` node's ``radius`` is set to
``species.head_radius_mm``. Thresholds come from the settings:
``fd_threshold_mm`` (PETPrep's ``--fd-spike-threshold``) and ``dvars_threshold``
(``--dvars-spike-threshold``). RMSD keeps PETPrep's hard-coded 80 mm sphere (not a
trait; changing it would mean reimplementing the interface).

The columns are written in a fixed order (:func:`confounds_column_order`: PETPrep's
order where known, then alphabetical; PETPrep's own expansion order varies from run to
run). monkeybiz adds one column after ``framewise_displacement``: ``fd_above_threshold``, 1
where FD exceeds ``fd_threshold_mm`` (0 in the first frame, whose FD is ``n/a``), and
writes a JSON sidecar with a ``Description`` for every column (PETPrep's own metadata
kept where it exists, except ``global_signal``, whose mask here is the T1w brain mask
carried to PET space, not PETPrep's union with a PET-derived mask). A signal column
(``global_signal``, ``csf``, ``white_matter``, ``csf_wm``) that is ``n/a`` in every frame
(its mask is empty on the PET grid; PETPrep's aCompCor white-matter mask, built for
human white matter, often erodes to nothing at macaque scale and 1.2 mm PET voxels) is
named in a note (stage ``confounds``, ``outputnode.warnings_json``; a log-only note,
:data:`~monkeybiz.reports.core.NOTE_MESSAGES`: in ``warnings.json`` and the report's
Diagnostics, not counted and not in the Summary) and under ``Warnings`` in the
sidecar. With HMC off the transforms are identities, so the six motion parameters, FD
and RMSD are zero up to round-off (about 1e-15, as with PETPrep's ``--hmc-off``);
DVARS and the signal columns are computed from the data as usual, so
``motion_outlierXX`` columns can still appear from ``std_dvars``.

PETPrep's confound-correlation figure (the ``conf_corr_plot`` node and its sink
``ds_report_conf_corr``, ``desc-confoundcorr_pet``) is removed from the imported
workflow: the reports carry no confound-correlation figure. Its methods
paragraph (``__desc__``, which describes tCompCor, aCompCor and crown regressors besides
FD, DVARS and the global signals; no CompCor or crown column is in the confounds file) is
removed too, so the
citation boilerplate and the report's Methods say nothing about the confounds file,
which is still written.

Inputs (``inputnode``, PETPrep's names): ``pet`` (the native series, ``pet_native``),
``pet_mask`` (the PET-space brain mask: the T1w brain mask on the petref grid),
``petref``, ``motion_xfm`` (``hmc_xforms``),
``t1w_mask``, ``t1w_tpms`` (T1w-space probability maps as a list in the order GM, WM,
CSF), ``petref2anat_xfm`` (the ITK file of ``Transform(PETREF, T1W)``; PETPrep applies
it with ``invert_transform_flags=[True]`` to bring the T1w masks onto the PET grid, as
``registry.compose([T1W, PETREF])`` would). Outputs (``outputnode``):
``confounds_file`` (``desc-confounds_timeseries.tsv``), ``confounds_json``
(``desc-confounds_timeseries.json``), ``confounds_metadata`` (the same as a dictionary),
``crown_mask``. PETPrep builds this workflow only for series with at least 3 frames.
"""

from __future__ import annotations

import os
from pathlib import Path

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig

os.environ.setdefault("NIPYPE_NO_ET", "1")

INPUT_FIELDS = [
    "pet",
    "pet_mask",
    "petref",
    "motion_xfm",
    "t1w_mask",
    "t1w_tpms",
    "petref2anat_xfm",
]
OUTPUT_FIELDS = [
    "confounds_file",
    "confounds_json",
    "confounds_metadata",
    "crown_mask",
    "warnings_json",
]
#: Signal columns whose all-n/a values are warned about (their masks can be empty).
SIGNAL_COLUMNS = ["global_signal", "csf", "white_matter", "csf_wm"]
MOTION_COLUMNS = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]
#: PETPrep's base confound columns in the order its workflow joins them, with monkeybiz's
#: ``fd_above_threshold`` after ``framewise_displacement``.
BASE_COLUMN_ORDER = [
    "global_signal",
    "csf",
    "white_matter",
    "csf_wm",
    "std_dvars",
    "dvars",
    "framewise_displacement",
    "fd_above_threshold",
    "rmsd",
    *MOTION_COLUMNS,
]
#: Expansions of a base column, in the order they follow it.
EXPANSION_ORDER = ["", "_derivative1", "_power2", "_derivative1_power2"]


def confounds_column_order(columns: list[str]) -> list[str]:
    """A deterministic column order: PETPrep's where known, then alphabetical.

    PETPrep's expansion step (derivatives and squares) writes the expansions of each
    column in an order that can vary between sessions, so the order is
    fixed here: every column of :data:`BASE_COLUMN_ORDER` followed by its expansions in
    :data:`EXPANSION_ORDER`, then every other column (the ``motion_outlierXX`` spike
    regressors among them) in alphabetical order.
    """
    present = set(columns)
    known = [b + e for b in BASE_COLUMN_ORDER for e in EXPANSION_ORDER if b + e in present]
    return known + sorted(present - set(known))


def finalise_confounds(
    confounds_file: str,
    metadata: dict,
    fd_threshold_mm: float,
    dvars_threshold: float,
    head_radius_mm: float,
) -> tuple:
    """Add ``fd_above_threshold``, fix the column order and describe every column.

    Function node; the order is :func:`confounds_column_order`. A signal column of
    :data:`SIGNAL_COLUMNS` that is ``n/a`` in every frame is warned about (module
    docstring); the sidecar then has a ``Warnings`` list.

    Args:
        confounds_file: PETPrep's confounds TSV.
        metadata: PETPrep's ``confounds_metadata`` dictionary.
        fd_threshold_mm: FD threshold in mm (settings).
        dvars_threshold: Standardised DVARS threshold (settings).
        head_radius_mm: FD head radius in mm (species definition).

    Returns:
        ``(tsv_path, json_path, metadata, warnings_json)`` written to the working
        directory; ``warnings_json`` is a list of ``{"stage": "confounds", ...}``.
    """
    import json
    import os
    import re

    import pandas as pd

    df = pd.read_csv(confounds_file, sep="\t", na_values="n/a")
    flags = (df["framewise_displacement"] > fd_threshold_mm).astype(int)
    df.insert(df.columns.get_loc("framewise_displacement") + 1, "fd_above_threshold", flags)
    from monkeybiz.workflows.pet.confounds import SIGNAL_COLUMNS, confounds_column_order

    df = df[confounds_column_order(list(df.columns))]
    empty = [c for c in SIGNAL_COLUMNS if c in df.columns and df[c].isna().all()]
    messages = [
        f"confound column {c} (and its derivatives and squares) is n/a in every frame: "
        "its mask is empty on the PET grid"
        + (
            " (the aCompCor white-matter mask erodes to nothing at macaque scale; use the "
            "semiovale reference TAC as the white-matter signal)"
            if c == "white_matter"
            else ""
        )
        for c in empty
    ]

    base = {
        "global_signal": "Mean PET signal within the T1w brain mask carried to PET space "
        "(the PET-space desc-brain_mask; no PET-derived mask is united with it).",
        "csf": "Mean PET signal within the CSF mask (T1w CSF probability above 0.99, "
        "away from grey matter) projected to PET space.",
        "white_matter": "Mean PET signal within the white-matter mask (T1w WM probability "
        "above 0.99, away from grey matter) projected to PET space.",
        "csf_wm": "Mean PET signal within the union of the CSF and white-matter masks.",
        "dvars": "DVARS: root mean square of the frame-to-frame signal change in the brain mask.",
        "std_dvars": "Standardised DVARS (DVARS divided by its expected value under "
        "temporal independence).",
        "framewise_displacement": "Framewise displacement: sum of the absolute "
        "frame-to-frame changes of the six motion parameters, rotations converted to mm "
        f"on a sphere of radius {head_radius_mm:g} mm (species head radius). n/a in the "
        "first frame.",
        "fd_above_threshold": f"1 where framewise_displacement exceeds {fd_threshold_mm:g} "
        "mm (setting fd_threshold_mm), else 0 (0 in the first frame). monkeybiz addition.",
        "rmsd": "Root mean square deviation between consecutive frames (Jenkinson), "
        "PETPrep's FSLRMSDeviation with an 80 mm sphere. n/a in the first frame.",
        "trans_x": "Translation along left-right axis.",
        "trans_y": "Translation along anterior-posterior axis.",
        "trans_z": "Translation along superior-inferior axis.",
        "rot_x": 'Rotation about left-right axis. Also known as "pitch".',
        "rot_y": 'Rotation about anterior-posterior axis. Also known as "roll".',
        "rot_z": 'Rotation about superior-inferior axis. Also known as "yaw".',
    }
    units = {"framewise_displacement": "mm", "rmsd": "mm", "dvars": "PET units"}
    units.update({c: "mm" for c in ("trans_x", "trans_y", "trans_z")})
    units.update({c: "rad" for c in ("rot_x", "rot_y", "rot_z")})

    out_meta = {}
    for col in df.columns:
        entry = dict(metadata.get(col, {}))
        m = re.fullmatch(r"(.+?)(_derivative1)?(_power2)?", col)
        stem, deriv, power = m.groups()
        if col.startswith("motion_outlier"):
            entry["Description"] = (
                "Spike regressor: 1 in the frame flagged as a motion outlier "
                f"(framewise_displacement > {fd_threshold_mm:g} mm or std_dvars > "
                f"{dvars_threshold:g}), 0 elsewhere."
            )
        elif col == "global_signal":  # PETPrep's text describes a union monkeybiz lacks
            entry["Description"] = base[col]
        elif col in base:
            entry.setdefault("Description", base[col])
            if col in units:
                entry.setdefault("Units", units[col])
        elif stem in base:
            deriv_of = f"temporal derivative (backward difference) of {stem}"
            if deriv and power:
                entry["Description"] = f"Square of the {deriv_of}."
            elif deriv:
                entry["Description"] = f"{deriv_of[0].upper()}{deriv_of[1:]}."
            else:
                entry["Description"] = f"Square of {stem}."
        out_meta[col] = entry
    if messages:
        out_meta["Warnings"] = messages

    tsv = os.path.abspath("desc-confounds_timeseries.tsv")
    df.to_csv(tsv, sep="\t", index=False, na_rep="n/a")
    out_json = os.path.abspath("desc-confounds_timeseries.json")
    with open(out_json, "w") as f:
        json.dump(out_meta, f, indent=2)
    warnings_json = os.path.abspath("confounds_warnings.json")
    with open(warnings_json, "w") as f:
        json.dump([{"stage": "confounds", "message": m} for m in messages], f, indent=2)
    return tsv, out_json, out_meta, warnings_json


def init_confounds_wf(
    cfg: MonkeybizConfig,
    *,
    pet_file: str | Path,
    name: str = "confounds_wf",
) -> pe.Workflow:
    """Build PETPrep's confounds workflow with monkeybiz's radius, thresholds and column.

    Call after :mod:`monkeybiz.config` is initialised: this function calls
    :func:`monkeybiz.config.populate_petprep_config` before building
    (``init_pet_confs_wf`` reads no ``petprep.config`` value itself).

    Args:
        cfg: Loaded configuration (``species.head_radius_mm``,
            ``settings.fd_threshold_mm``, ``settings.dvars_threshold``).
        pet_file: The raw PET (memory estimate).
        name: Workflow name.

    Returns:
        The workflow (fields in the module docstring).
    """
    from monkeybiz import config

    config.populate_petprep_config()
    from petprep.utils.misc import estimate_pet_mem_usage
    from petprep.workflows.pet.confounds import init_pet_confs_wf

    _, mem_gb = estimate_pet_mem_usage(str(pet_file))
    fd_th = float(cfg.settings.fd_threshold_mm)
    dvars_th = float(cfg.settings.dvars_threshold)
    radius = float(cfg.species.head_radius_mm)

    wf = pe.Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=INPUT_FIELDS), name="inputnode")
    outputnode = pe.Node(niu.IdentityInterface(fields=OUTPUT_FIELDS), name="outputnode")

    pet_confs_wf = init_pet_confs_wf(
        mem_gb=mem_gb["largemem"],
        regressors_dvars_th=dvars_th,
        regressors_fd_th=fd_th,
        freesurfer=False,
        name="pet_confs_wf",
    )
    pet_confs_wf.get_node("fdisp").inputs.radius = radius
    # No confound-correlation figure in the reports: PETPrep's plot and
    # its sink are taken out of the workflow; the confounds TSV and sidecar stay.
    pet_confs_wf.remove_nodes([pet_confs_wf.get_node("conf_corr_plot"),
                               pet_confs_wf.get_node("ds_report_conf_corr")])  # fmt: skip
    # Nor a methods paragraph: PETPrep's describes CompCor and crown regressors.
    pet_confs_wf.__desc__ = None

    finalise = pe.Node(
        niu.Function(
            function=finalise_confounds,
            input_names=[
                "confounds_file",
                "metadata",
                "fd_threshold_mm",
                "dvars_threshold",
                "head_radius_mm",
            ],
            output_names=[
                "confounds_file",
                "confounds_json",
                "confounds_metadata",
                "warnings_json",
            ],
        ),
        name="finalise_confounds",
    )
    finalise.inputs.fd_threshold_mm = fd_th
    finalise.inputs.dvars_threshold = dvars_th
    finalise.inputs.head_radius_mm = radius

    # fmt: off
    wf.connect([
        (inputnode, pet_confs_wf, [(f, f"inputnode.{f}") for f in INPUT_FIELDS]),
        (pet_confs_wf, finalise, [("outputnode.confounds_file", "confounds_file"),
                                  ("outputnode.confounds_metadata", "metadata")]),
        (pet_confs_wf, outputnode, [("outputnode.crown_mask", "crown_mask")]),
        (finalise, outputnode, [("confounds_file", "confounds_file"),
                                ("confounds_json", "confounds_json"),
                                ("confounds_metadata", "confounds_metadata"),
                                ("warnings_json", "warnings_json")]),
    ])
    # fmt: on
    return wf
