"""Regional and reference-region TACs in kBq/mL (``TAC_UNITS``), from PETPrep's workflows.

.. autofunction:: init_tacs_wf
.. autofunction:: init_ref_tacs_wf
.. autofunction:: init_wholebrain_tac_wf

Imported from PETPrep
---------------------
For each atlas, PETPrep's ``init_pet_tacs_wf`` (``petprep.workflows.pet.tacs``) is
built unchanged and fed the motion-corrected series on the petref grid
(``desc-preproc_pet``), the atlas on the same grid (from
:func:`~monkeybiz.workflows.pet.atlases_to_pet.init_atlases_to_pet_wf`) and the bundled
normalised LUT (``monkeybiz/data/luts/<label>.tsv``); for each reference region,
``init_pet_ref_tacs_wf`` (``petprep.workflows.pet.ref_tacs``) with the PET-grid mask and
``ref_mask_name`` set to the region name. Both need a JSON *path* with
``FrameTimesStart`` and ``FrameDuration`` (``metadata``); :func:`write_metadata` writes
the PET sidecar dictionary to one. Because the labels share the exact affine and grid of
the series, their internal resampling (``resample_pet``, ``resample_mask``) is a copy.
``ExtractTACs`` takes the LUT's first two columns as index and name,
reading both as strings, so the TAC columns are the LUT ``name`` values verbatim
(a numeric name such as ``29`` stays ``29``), in ascending label order, for the
labels present on the PET grid; a region with no PET voxel has no column (it is named
in the coverage ``Warnings``). PETPrep builds only one reference-TAC workflow here, not
the second one on the uncorrected series.

The ``tissue`` atlas table has one more column after its LUT regions (GM, WM, CSF,
vessels), ``wholebrain``: the whole-brain TAC's raw table is merged into it before the
rescaling (:func:`finalise_tacs`, ``extra_timeseries``), so the column holds exactly the
numbers of ``label-wholebrain_desc-preproc_tacs.tsv``, and its ``morph.tsv`` and coverage
table have the matching ``wholebrain`` row (the brain mask). The column is added only
when the coverage table lists ``wholebrain`` (anatomy reused from an output made before
the row existed has none, and PETFit pairs a TAC column only with a morph name).

The whole-brain TAC (:func:`init_wholebrain_tac_wf`) is the same reference-TAC workflow
run on the T1w brain mask carried onto the PET grid (``desc-brain_mask``), with the
region name :data:`WHOLEBRAIN_LABEL`. It is not a reference region: it is not in the
species definition, has no mask, morphometry or coverage file of its own and no volume,
coverage or roughness check. Its raw table feeds the frame-anomaly check
(:mod:`~monkeybiz.workflows.pet.frame_anomaly`) at every level, and at ``--level full``
it is finalised as the reference TACs are, to ``label-wholebrain_desc-preproc_tacs.tsv``
(its sidecar has no ``Atlas``, ``AtlasLevel`` or ``TemplateRevision``: the brain mask
comes from the anatomical workflow, not from an atlas).

Added by monkeybiz
------------------
:func:`finalise_tacs` rescales every region column (not ``frame_start`` and
``frame_end``) by ``units_scale(metadata["Units"], units)``, where ``units`` is
:data:`~monkeybiz.utils.metadata.TAC_UNITS` (``kBq/mL``, always; the
functions also accept ``Bq/mL``),
and writes the table as
PETPrep writes it (tab separated, ``n/a`` for missing values) under PETPrep's name,
``desc-preproc_seg-<atlas>_tacs.tsv`` or ``label-<ref>_desc-preproc_tacs.tsv``, with a
sidecar of the same stem. Sidecar (:func:`tac_sidecar`):

* PETPrep's keys: ``prepare_timing_parameters(metadata)`` (``FrameTimesStart``,
  ``FrameDuration``, ``InjectedRadioactivity``, ``InjectedRadioactivityUnits``) and
  ``TaskName`` (null when absent), as PETPrep's ``ds_pet_tacs`` sink writes them;
* ``Units`` and ``radioactivity: {"Units": ...}``, both the TAC units (``kBq/mL``;
  the nested field is what PETFit's combined-regions path reads,
  ``docs/petfit-contract.md``);
* ``Sources`` (the series and the PET-grid label image; the sinks replace them with
  BIDS URIs), ``Atlas``, ``AtlasLevel``, ``TemplateRevision`` (from the coverage JSON;
  left out of the whole-brain TAC, which has none);
* ``Warnings``: the warnings of the coverage JSON (low-coverage regions, LUT labels
  absent from the T1w-space atlas, a reference region empty in T1w space), plus any TAC
  column that is not a LUT name and, for a reference region (or the whole-brain mask)
  not already reported empty, an empty mask on the PET grid;
* ``Roughness`` (reference regions only; :func:`tac_roughness`): the RMS of the second
  differences of the TAC over the frames whose midpoint is at least
  ``settings.late_frames.after_s`` after ``InjectionStart`` (from ``TimeZero``, with a
  warning forwarded to stage ``tacs``, when the sidecar lacks it:
  :func:`~monkeybiz.utils.metadata.injection_start_s`), divided by their mean; null
  without a second difference; ``RoughnessWorstFrame`` and ``RoughnessWorstShare`` (the
  frame at the centre of the largest second difference and its share of the sum of
  squares). Above ``settings.late_frames.max_roughness`` it is an advisory naming that
  frame (in ``Warnings``, and stage ``tacs`` of the session log, where it is shown but
  not counted as a warning: a reference TAC can be smoothed before modelling and is
  often not used when blood data exist), except for a region
  that already failed its volume or coverage check (any warning in its coverage JSON:
  its TAC is already marked unusable). When the worst share exceeds
  ``settings.late_frames.roughness_single_frame_share`` one frame drives the roughness
  and the advisory is one sentence pointing at those frames and the frame-anomaly
  warning; the values stay in the sidecar either way. The reference-TAC workflow's
  ``qc_json`` (``ref_tacs_qc.json``, stage ``ref_tacs_wf`` of ``qc.json``) holds per
  region ``roughness``, ``n_frames``, ``worst_frame``, ``worst_share``, ``after_s``,
  ``max`` and ``failed_checks`` (the region failed its volume or coverage check, so its
  roughness is not judged; the report shows "n/a (region failed)");
* ``InjectedRadioactivity`` and ``InjectedRadioactivityUnits`` from the PET sidecar and
  ``body_weight`` (``inputnode.body_weight``, from
  :func:`monkeybiz.utils.bids.lookup_body_weight`), the PET metadata PETFit reads from
  the TAC sidecar. Each is **omitted** when unknown, never written as null: PETFit 0.1.3
  reads a JSON null as a zero-length value and ``create_petfit_combined_tacs`` then
  fails ("`bodyweight` must be size N or 1, not 0").
"""

from __future__ import annotations

import os

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig
from monkeybiz.utils.boilerplate import tacs_desc
from monkeybiz.utils.metadata import TAC_UNITS
from monkeybiz.workflows.anat.atlases import atlas_entries, is_subject_atlas
from monkeybiz.workflows.anat.morph import WHOLEBRAIN_LABEL

os.environ.setdefault("NIPYPE_NO_ET", "1")

TAC_INPUT_FIELDS = ["pet", "metadata", "atlases", "body_weight", "wholebrain"]
REF_TAC_INPUT_FIELDS = ["pet", "metadata", "refs", "body_weight"]
OUTPUT_FIELDS = ["tacs", "tacs_json"]
REF_OUTPUT_FIELDS = [*OUTPUT_FIELDS, "qc_json", "warnings_json"]
WHOLEBRAIN_INPUT_FIELDS = ["pet", "metadata", "brain_mask", "body_weight"]
WHOLEBRAIN_OUTPUT_FIELDS = ["timeseries", *OUTPUT_FIELDS]
#: Start of the roughness message in a TAC sidecar's ``Warnings`` (and the session log,
#: where it is an advisory: :data:`~monkeybiz.reports.core.ADVISORY_MESSAGES`).
ROUGHNESS_WARNING = "reference TAC roughness"
#: The end of every roughness message: why a rough reference TAC is not a failure.
ROUGHNESS_ADVICE = (
    "; an advisory, not a failure: the reference TAC can be smoothed before modelling, "
    "and a reference region is often not used when blood data exist"
)
# Sidecar keys PETFit reads that must be left out, not null, when unknown (module docstring).
OMIT_WHEN_UNKNOWN = ("InjectedRadioactivity", "InjectedRadioactivityUnits", "body_weight")


def tacs_name(label: str) -> str:
    """Basename of an atlas's TAC table (PETPrep 0.0.10's real name, no subject prefix)."""
    return f"desc-preproc_seg-{label}_tacs.tsv"


def ref_tacs_name(ref: str) -> str:
    """Basename of a reference region's TAC table (PETPrep's name, no subject prefix)."""
    return f"label-{ref}_desc-preproc_tacs.tsv"


def _metadata_node() -> pe.Node:
    node = pe.Node(
        niu.Function(
            function=write_metadata, input_names=["metadata"], output_names=["metadata_json"]
        ),
        name="write_metadata",
    )
    return node


def _finalise_node(name: str, out_tsv: str, units: str) -> pe.Node:
    node = pe.Node(
        niu.Function(
            function=finalise_tacs,
            input_names=[
                "timeseries",
                "metadata",
                "label_image",
                "lut",
                "coverage_json",
                "pet",
                "body_weight",
                "out_tsv",
                "units",
                "roughness_after_s",
                "roughness_max",
                "roughness_single_frame_share",
                "extra_timeseries",
                "coverage_tsv",
            ],
            output_names=["tacs", "tacs_json"],
        ),
        name=name,
    )
    node.inputs.out_tsv = out_tsv
    node.inputs.units = units
    return node


def _select_node(name: str, key: str, fields: list[str]) -> pe.Node:
    node = pe.Node(
        niu.Function(function=select_entry, input_names=["entries", "key"], output_names=fields),
        name=name,
    )
    node.inputs.key = key
    return node


def init_tacs_wf(
    cfg: MonkeybizConfig,
    atlas_labels: list[str],
    *,
    mem_gb: float | None = None,
    name: str = "tacs_wf",
) -> pe.Workflow:
    """Extract one TAC table per atlas with PETPrep's ``init_pet_tacs_wf``, in kBq/mL.

    Inputs (``inputnode``):
        pet: ``desc-preproc_pet`` (motion-corrected series on the petref grid).
        metadata: The PET sidecar dictionary (``Units``, frame timing, injection).
        atlases: ``(label, dseg, lut, coverage_tsv, coverage_json)`` list from
            :func:`~monkeybiz.workflows.pet.atlases_to_pet.init_atlases_to_pet_wf`
            (matched by label).
        body_weight: Body weight in kg, or None.
        wholebrain: The whole-brain TAC's raw table
            (:func:`init_wholebrain_tac_wf` ``outputnode.timeseries``), merged into the
            ``tissue`` atlas table as its ``wholebrain`` column; needed only when
            ``tissue`` is among the atlases.

    Outputs (``outputnode``), in ``atlas_labels`` order:
        tacs: ``desc-preproc_seg-<atlas>_tacs.tsv``.
        tacs_json: The sidecar of each (module docstring).

    Args:
        cfg: Loaded configuration (checks the atlas labels).
        atlas_labels: Atlas labels from ``--seg``.
        mem_gb: Memory declared on PETPrep's ``resample_pet`` and ``tac`` nodes, which
            load the whole series (PETPrep's ``estimate_pet_mem_usage(pet)["largemem"]``);
            None keeps PETPrep's values.
        name: Workflow name.
    """
    from monkeybiz import config

    config.populate_petprep_config()
    from petprep.workflows.pet.tacs import init_pet_tacs_wf

    entries = atlas_entries(cfg, atlas_labels)
    labels = [a.label for a in entries]
    subject = {a.label for a in entries if is_subject_atlas(a)}
    units = TAC_UNITS
    wf = pe.Workflow(name=name)
    wf.__desc__ = tacs_desc(atlases=True, refs=False, wholebrain=bool(subject), units=units)
    inputnode = pe.Node(niu.IdentityInterface(fields=TAC_INPUT_FIELDS), name="inputnode")
    inputnode.inputs.body_weight = None
    outputnode = pe.Node(niu.IdentityInterface(fields=OUTPUT_FIELDS), name="outputnode")
    meta = _metadata_node()
    merge_tsv = pe.Node(niu.Merge(len(labels)), name="merge_tacs")
    merge_json = pe.Node(niu.Merge(len(labels)), name="merge_tacs_json")
    wf.connect(inputnode, "metadata", meta, "metadata")

    for i, label in enumerate(labels, start=1):
        select = _select_node(
            f"select_{label}", label, ["dseg", "lut", "coverage_tsv", "coverage_json"]
        )
        tac_wf = init_pet_tacs_wf(name=f"pet_tacs_{label}_wf")
        if mem_gb is not None:  # both load the series; Node.mem_gb has no setter
            for node in ("resample_pet", "tac"):
                tac_wf.get_node(node)._mem_gb = float(mem_gb)
        finalise = _finalise_node(f"finalise_{label}", tacs_name(label), units)
        # fmt: off
        wf.connect([
            (inputnode, select, [("atlases", "entries")]),
            (inputnode, tac_wf, [("pet", "inputnode.pet_anat")]),
            (select, tac_wf, [("dseg", "inputnode.segmentation"),
                              ("lut", "inputnode.dseg_tsv")]),
            (meta, tac_wf, [("metadata_json", "inputnode.metadata")]),
            (tac_wf, finalise, [("outputnode.timeseries", "timeseries")]),
            (inputnode, finalise, [("metadata", "metadata"),
                                   ("pet", "pet"),
                                   ("body_weight", "body_weight")]),
            (select, finalise, [("dseg", "label_image"),
                                ("lut", "lut"),
                                ("coverage_json", "coverage_json")]),
            (finalise, merge_tsv, [("tacs", f"in{i}")]),
            (finalise, merge_json, [("tacs_json", f"in{i}")]),
        ])
        # fmt: on
        if label in subject:  # the tissue table: plus the whole-brain column
            wf.connect(inputnode, ("wholebrain", _as_list), finalise, "extra_timeseries")
            wf.connect(select, "coverage_tsv", finalise, "coverage_tsv")
    wf.connect(merge_tsv, "out", outputnode, "tacs")
    wf.connect(merge_json, "out", outputnode, "tacs_json")
    return wf


def _as_list(item: str) -> list:
    return [item]


def init_ref_tacs_wf(
    cfg: MonkeybizConfig,
    ref_names: list[str],
    *,
    mem_gb: float | None = None,
    name: str = "ref_tacs_wf",
) -> pe.Workflow:
    """Extract one reference TAC per region with PETPrep's ``init_pet_ref_tacs_wf``.

    Inputs (``inputnode``):
        pet: ``desc-preproc_pet``.
        metadata: The PET sidecar dictionary.
        refs: ``(name, mask, coverage_tsv, coverage_json)`` list from
            :func:`~monkeybiz.workflows.pet.atlases_to_pet.init_atlases_to_pet_wf`.
        body_weight: Body weight in kg, or None.

    Outputs (``outputnode``), in ``ref_names`` order:
        tacs: ``label-<ref>_desc-preproc_tacs.tsv`` (one region column named ``<ref>``).
        tacs_json: The sidecar of each (with ``Roughness``).
        qc_json: ``ref_tacs_qc.json`` (the roughness per region; module docstring).
        warnings_json: The roughness advisories and the missing-InjectionStart warning
            (stage ``tacs``).

    Args:
        cfg: Loaded configuration (checks the region names).
        ref_names: Reference regions from ``--ref-mask-name``.
        mem_gb: Memory declared on PETPrep's ``tac`` node (as :func:`init_tacs_wf`).
        name: Workflow name.
    """
    from monkeybiz import config

    regions = cfg.species.reference_regions
    unknown = [n for n in ref_names if n not in regions]
    if unknown:
        raise ValueError(f"Unknown reference region(s) {unknown}; known: {', '.join(regions)}")
    refs = list(dict.fromkeys(ref_names))
    if not refs:
        raise ValueError("No reference region requested")
    if WHOLEBRAIN_LABEL in refs:
        raise ValueError(
            f"Reference region name {WHOLEBRAIN_LABEL!r} is reserved for the whole-brain TAC "
            "(label-wholebrain_desc-preproc_tacs.tsv); rename it in the species definition"
        )

    config.populate_petprep_config()
    from petprep.workflows.pet.ref_tacs import init_pet_ref_tacs_wf

    units = TAC_UNITS
    wf = pe.Workflow(name=name)
    wf.__desc__ = tacs_desc(atlases=False, refs=True, wholebrain=False, units=units)
    inputnode = pe.Node(niu.IdentityInterface(fields=REF_TAC_INPUT_FIELDS), name="inputnode")
    inputnode.inputs.body_weight = None
    outputnode = pe.Node(niu.IdentityInterface(fields=REF_OUTPUT_FIELDS), name="outputnode")
    rough = cfg.settings.late_frames
    meta = _metadata_node()
    merge_tsv = pe.Node(niu.Merge(len(refs)), name="merge_tacs")
    merge_json = pe.Node(niu.Merge(len(refs)), name="merge_tacs_json")
    wf.connect(inputnode, "metadata", meta, "metadata")

    for i, ref in enumerate(refs, start=1):
        select = _select_node(f"select_{ref}", ref, ["mask", "coverage_tsv", "coverage_json"])
        tac_wf = init_pet_ref_tacs_wf(name=f"pet_ref_tacs_{ref}_wf")
        tac_wf.inputs.inputnode.ref_mask_name = ref
        if mem_gb is not None:
            tac_wf.get_node("tac")._mem_gb = float(mem_gb)
        finalise = _finalise_node(f"finalise_{ref}", ref_tacs_name(ref), units)
        finalise.inputs.roughness_after_s = float(rough.after_s)
        finalise.inputs.roughness_max = float(rough.max_roughness)
        finalise.inputs.roughness_single_frame_share = float(rough.roughness_single_frame_share)
        # fmt: off
        wf.connect([
            (inputnode, select, [("refs", "entries")]),
            (inputnode, tac_wf, [("pet", "inputnode.pet_anat")]),
            (select, tac_wf, [("mask", "inputnode.mask_file")]),
            (meta, tac_wf, [("metadata_json", "inputnode.metadata")]),
            (tac_wf, finalise, [("outputnode.timeseries", "timeseries")]),
            (inputnode, finalise, [("metadata", "metadata"),
                                   ("pet", "pet"),
                                   ("body_weight", "body_weight")]),
            (select, finalise, [("mask", "label_image"),
                                ("coverage_json", "coverage_json")]),
            (finalise, merge_tsv, [("tacs", f"in{i}")]),
            (finalise, merge_json, [("tacs_json", f"in{i}")]),
        ])
        # fmt: on
    qc = pe.Node(
        niu.Function(function=ref_tacs_qc,
                     input_names=["tacs_json", "refs", "after_s", "max_roughness"],
                     output_names=["qc_json", "warnings_json"]),
        name="ref_tacs_qc",
    )  # fmt: skip
    qc.inputs.refs = refs
    qc.inputs.after_s = float(rough.after_s)
    qc.inputs.max_roughness = float(rough.max_roughness)
    wf.connect(merge_tsv, "out", outputnode, "tacs")
    wf.connect(merge_json, "out", outputnode, "tacs_json")
    wf.connect(merge_json, "out", qc, "tacs_json")
    wf.connect(qc, "qc_json", outputnode, "qc_json")
    wf.connect(qc, "warnings_json", outputnode, "warnings_json")
    return wf


def init_wholebrain_tac_wf(
    cfg: MonkeybizConfig,
    *,
    finalise: bool,
    mem_gb: float | None = None,
    name: str = "wholebrain_tac_wf",
) -> pe.Workflow:
    """The whole-brain TAC: PETPrep's ``init_pet_ref_tacs_wf`` on the PET-space brain mask.

    Inputs (``inputnode``):
        pet: ``desc-preproc_pet``.
        metadata: The PET sidecar dictionary.
        brain_mask: ``desc-brain_mask`` (the T1w brain mask on the petref grid).
        body_weight: Body weight in kg, or None.

    Outputs (``outputnode``):
        timeseries: PETPrep's table (``frame_start``, ``frame_end``, ``wholebrain``), in
            the PET units: the input of the frame-anomaly check.
        tacs: ``label-wholebrain_desc-preproc_tacs.tsv`` in kBq/mL
            (``finalise`` only).
        tacs_json: Its sidecar (``finalise`` only; no roughness, no atlas fields).

    Args:
        cfg: Loaded configuration.
        finalise: Write the TAC file and sidecar (``--level full``); else only the table.
        mem_gb: Memory declared on PETPrep's ``tac`` node (as :func:`init_tacs_wf`).
        name: Workflow name.
    """
    from monkeybiz import config

    config.populate_petprep_config()
    from petprep.workflows.pet.ref_tacs import init_pet_ref_tacs_wf

    wf = pe.Workflow(name=name)
    inputnode = pe.Node(niu.IdentityInterface(fields=WHOLEBRAIN_INPUT_FIELDS),
                        name="inputnode")  # fmt: skip
    inputnode.inputs.body_weight = None
    outputnode = pe.Node(niu.IdentityInterface(fields=WHOLEBRAIN_OUTPUT_FIELDS),
                         name="outputnode")  # fmt: skip
    meta = _metadata_node()
    tac_wf = init_pet_ref_tacs_wf(name=f"pet_ref_tacs_{WHOLEBRAIN_LABEL}_wf")
    tac_wf.inputs.inputnode.ref_mask_name = WHOLEBRAIN_LABEL
    if mem_gb is not None:
        tac_wf.get_node("tac")._mem_gb = float(mem_gb)
    # fmt: off
    wf.connect([
        (inputnode, meta, [("metadata", "metadata")]),
        (inputnode, tac_wf, [("pet", "inputnode.pet_anat"),
                             ("brain_mask", "inputnode.mask_file")]),
        (meta, tac_wf, [("metadata_json", "inputnode.metadata")]),
        (tac_wf, outputnode, [("outputnode.timeseries", "timeseries")]),
    ])
    # fmt: on
    if finalise:
        final = _finalise_node(f"finalise_{WHOLEBRAIN_LABEL}", ref_tacs_name(WHOLEBRAIN_LABEL),
                               TAC_UNITS)  # fmt: skip
        final.inputs.coverage_json = None
        # fmt: off
        wf.connect([
            (tac_wf, final, [("outputnode.timeseries", "timeseries")]),
            (inputnode, final, [("metadata", "metadata"),
                                ("pet", "pet"),
                                ("brain_mask", "label_image"),
                                ("body_weight", "body_weight")]),
            (final, outputnode, [("tacs", "tacs"), ("tacs_json", "tacs_json")]),
        ])
        # fmt: on
    return wf


def ref_tacs_qc(tacs_json: list, refs: list, after_s: float, max_roughness: float) -> tuple:
    """``ref_tacs_qc.json`` and the roughness advisories of the reference TACs (Function node).

    Reads ``Roughness`` and the roughness advisory (:data:`ROUGHNESS_WARNING`) of each
    sidecar in ``tacs_json`` (``refs`` order).
    """
    import json
    import os

    from monkeybiz.utils.metadata import NO_INJECTION_START
    from monkeybiz.workflows.pet.tacs import ROUGHNESS_WARNING

    qc, warnings = {}, []
    for ref, path in zip(refs, tacs_json, strict=True):
        with open(path) as f:
            sidecar = json.load(f)
        failed = any(not w.startswith((ROUGHNESS_WARNING, NO_INJECTION_START))
                     for w in sidecar.get("Warnings", []))  # fmt: skip
        qc[ref] = {
            "roughness": sidecar.get("Roughness"),
            "failed_checks": failed,
            "n_frames": sidecar.get("RoughnessFrames"),
            "worst_frame": sidecar.get("RoughnessWorstFrame"),
            "worst_share": sidecar.get("RoughnessWorstShare"),
            "after_s": float(after_s),
            "max": float(max_roughness),
        }
        warnings += [{"stage": "tacs", "message": w} for w in sidecar.get("Warnings", [])
                     if w.startswith((ROUGHNESS_WARNING, NO_INJECTION_START))
                     and {"stage": "tacs", "message": w} not in warnings]  # fmt: skip
    qc_json = os.path.abspath("ref_tacs_qc.json")
    with open(qc_json, "w") as f:
        json.dump(qc, f, indent=2)
    warnings_json = os.path.abspath("ref_tacs_warnings.json")
    with open(warnings_json, "w") as f:
        json.dump(warnings, f, indent=2)
    return qc_json, warnings_json


# ---------------------------------------------------------------------------------------
# Sidecar and rescaling (plain functions, tested directly)
# ---------------------------------------------------------------------------------------


def tac_sidecar(
    metadata: dict,
    *,
    sources: list,
    atlas_fields: dict,
    warnings: list,
    body_weight: float | None,
    units: str = "kBq/mL",
) -> dict:
    """Return the TAC sidecar (keys listed in the module docstring).

    The keys of :data:`OMIT_WHEN_UNKNOWN` are dropped when their value is None.

    Args:
        metadata: The PET sidecar dictionary.
        sources: ``Sources`` entries.
        atlas_fields: ``Atlas``, ``AtlasLevel``, ``TemplateRevision``.
        warnings: The ``Warnings`` list.
        body_weight: Body weight in kg, or None.
        units: The TAC units (``TAC_UNITS``).
    """
    from petprep.workflows.pet.outputs import prepare_timing_parameters

    sidecar = {
        **prepare_timing_parameters(dict(metadata)),
        "TaskName": metadata.get("TaskName"),
        "InjectedRadioactivity": metadata.get("InjectedRadioactivity"),
        "InjectedRadioactivityUnits": metadata.get("InjectedRadioactivityUnits"),
        "body_weight": body_weight,
        "Units": units,
        "radioactivity": {"Units": units},
        "Sources": list(sources),
        "Atlas": atlas_fields.get("Atlas"),
        "AtlasLevel": atlas_fields.get("AtlasLevel"),
        "TemplateRevision": atlas_fields.get("TemplateRevision"),
        "Warnings": list(warnings),
    }
    for key in OMIT_WHEN_UNKNOWN:
        if sidecar[key] is None:
            del sidecar[key]
    return sidecar


def tac_roughness(
    values, frame_start, frame_end, after_s: float, injection_start_s: float = 0.0
) -> tuple[float | None, int, int | None, float | None]:
    """Roughness of a TAC: RMS of the second differences over the mean, late frames only.

    Args:
        values: The TAC, one value per frame.
        frame_start: Frame start times (s from TimeZero).
        frame_end: Frame end times (s).
        after_s: Frames whose midpoint is at least this many seconds after
            ``injection_start_s`` enter.
        injection_start_s: ``InjectionStart`` (s from TimeZero), the origin of ``after_s``.

    Returns:
        ``(roughness, n_frames, worst_frame, worst_share)``: ``sqrt(mean(d2**2)) /
        mean(v)`` over the late frames, with ``d2[i] = v[i+1] - 2 v[i] + v[i-1]`` taken
        only over three consecutive frames that all have a value (a missing frame splits
        the curve, no difference spans it); the number of late frames with a value; the
        frame (1-based) at the centre of the largest absolute second difference and that
        difference's share of the sum of squares (1.0: a single-frame jump makes all of
        the roughness). Roughness (and the rest) None without a second difference or with
        a mean that is not positive. The second difference ignores the frame spacing:
        late frames of a schedule are usually of equal length.
    """
    import numpy as np

    v = np.asarray(values, dtype=float)
    mid = (np.asarray(frame_start, dtype=float) + np.asarray(frame_end, dtype=float)) / 2
    late = mid - float(injection_start_s) >= float(after_s)
    finite = late & np.isfinite(v)
    n = int(finite.sum())
    centres = [i for i in range(1, v.size - 1) if finite[i - 1] and finite[i] and finite[i + 1]]
    if not centres:
        return None, n, None, None
    mean = float(v[finite].mean())
    if not mean > 0:
        return None, n, None, None
    d2 = np.array([v[i + 1] - 2 * v[i] + v[i - 1] for i in centres])
    worst = int(np.argmax(np.abs(d2)))
    share = float(d2[worst] ** 2 / np.sum(d2**2)) if np.any(d2) else 0.0
    return float(np.sqrt(np.mean(d2**2)) / mean), n, centres[worst] + 1, share


def rescale_tacs(in_tsv: str, out_tsv: str, scale: float) -> list[str]:
    """Multiply every region column of a PETPrep TAC table by ``scale``; return the regions.

    ``frame_start`` and ``frame_end`` are kept; the table is written as PETPrep writes
    it (tab separated, no index, ``n/a`` for missing values). Region names are read as
    strings (the header row), so numeric names survive unchanged.
    """
    import pandas as pd

    df = pd.read_csv(in_tsv, sep="\t", na_values=["n/a"])
    regions = [c for c in df.columns if c not in ("frame_start", "frame_end")]
    df[regions] = df[regions].astype(float) * scale
    df.to_csv(out_tsv, sep="\t", index=False, na_rep="n/a")
    return regions


# Re-executed by Nipype from its source: builtin annotations only, imports in the body.
def finalise_tacs(
    timeseries: str,
    metadata: dict,
    label_image: str,
    coverage_json: str | None,
    pet: str,
    out_tsv: str,
    lut: str | None = None,
    body_weight: float | None = None,
    units: str = "kBq/mL",
    roughness_after_s: float | None = None,
    roughness_max: float | None = None,
    roughness_single_frame_share: float | None = None,
    extra_timeseries: list | None = None,
    coverage_tsv: str | None = None,
) -> tuple:
    """Rescale PETPrep's TAC table to ``units`` and write it with its sidecar.

    Args:
        timeseries: PETPrep's TAC table (``outputnode.timeseries``).
        metadata: The PET sidecar dictionary (``Units`` decides the scale).
        label_image: The PET-grid atlas or mask the TACs come from.
        coverage_json: Its coverage JSON (atlas fields and ``Warnings``); None for the
            whole-brain TAC, whose sidecar then has no atlas fields.
        pet: The series the TACs come from.
        out_tsv: Output basename.
        lut: The atlas LUT; region columns that are not LUT names are warned about.
            None for a reference region, whose mask is checked for being empty instead.
        body_weight: Body weight in kg, or None.
        units: The TAC units (``TAC_UNITS``), ``kBq/mL`` or ``Bq/mL``.
        roughness_after_s: Reference regions: the start of the frames whose roughness
            is recorded (``Roughness``, :func:`tac_roughness`); None records none.
        roughness_max: Above it the roughness is a warning; None warns never. No warning
            for a region whose coverage JSON already has one (failed volume or coverage).
        roughness_single_frame_share: Above this worst share the warning is the short
            one-frame sentence; None always writes the full diagnosis.
        extra_timeseries: Further PETPrep TAC tables (the whole-brain TAC's) whose region
            columns are appended to ``timeseries`` before the rescaling, when the
            coverage table ``coverage_tsv`` lists them (all of them without one). Their
            frames must be those of ``timeseries``. They are not LUT names and are not
            warned about.
        coverage_tsv: The coverage table of ``label_image`` (``extra_timeseries`` only).

    Returns:
        ``(tacs, tacs_json)`` absolute paths.

    Raises:
        ValueError: ``Units`` is missing or not convertible to ``units``, or an
            ``extra_timeseries`` table has other frames.
    """
    import csv
    import json
    import os

    import nibabel as nib
    import numpy as np
    import pandas as pd

    from monkeybiz.utils.metadata import injection_start_s, units_scale
    from monkeybiz.workflows.pet.tacs import (
        ROUGHNESS_ADVICE,
        ROUGHNESS_WARNING,
        rescale_tacs,
        tac_roughness,
        tac_sidecar,
    )

    scale = units_scale(metadata.get("Units"), units)
    out = os.path.abspath(out_tsv)
    extra = []
    if extra_timeseries:
        frames = ["frame_start", "frame_end"]
        table = pd.read_csv(timeseries, sep="\t", na_values=["n/a"])
        listed = None
        if coverage_tsv is not None:
            with open(coverage_tsv, newline="") as f:
                listed = {row["name"] for row in csv.DictReader(f, delimiter="\t")}
        for path in extra_timeseries:
            more = pd.read_csv(path, sep="\t", na_values=["n/a"])
            if more.shape[0] != table.shape[0] or not np.allclose(
                more[frames].to_numpy(float), table[frames].to_numpy(float)
            ):
                raise ValueError(f"{path} has other frames than {timeseries}")
            for column in more.columns:
                if column not in frames and (listed is None or column in listed):
                    table[column] = more[column].to_numpy()
                    extra.append(column)
        timeseries = os.path.abspath("merged_timeseries.tsv")
        table.to_csv(timeseries, sep="\t", index=False, na_rep="n/a")
    regions = rescale_tacs(timeseries, out, scale)

    coverage = {}
    if coverage_json is not None:
        with open(coverage_json) as f:
            coverage = json.load(f)
    warnings = list(coverage.get("Warnings", []))
    if lut is not None:
        with open(lut, newline="") as f:
            names = {row["name"] for row in csv.DictReader(f, delimiter="\t")}
        unknown = [r for r in regions if r not in names and r not in extra]
        if unknown:
            warnings.append(
                f"TAC column(s) {unknown} are labels of the segmentation missing from its "
                f"look-up table {os.path.basename(lut)}"
            )
    elif not any("is empty in T1w space" in w for w in warnings) and not np.any(
        np.rint(np.asanyarray(nib.load(label_image).dataobj)) > 0
    ):  # one warning for a region already empty in T1w space (coverage JSON)
        warnings.append(
            f"{'brain' if coverage_json is None else 'reference'} mask empty on the PET grid "
            f"({regions[0]}): the TAC is undefined (n/a)"
        )

    roughness = n_rough = None
    if lut is None and roughness_after_s is not None:
        df = pd.read_csv(out, sep="\t", na_values=["n/a"])
        injection, note = injection_start_s(
            metadata, "the reference TAC roughness window (settings.late_frames.after_s)"
        )
        roughness, n_rough, worst, share = tac_roughness(
            df[regions[0]], df["frame_start"], df["frame_end"], roughness_after_s,
            injection)  # fmt: skip
        failed = bool(warnings)  # the coverage JSON (or the empty mask) already warned
        if note:
            warnings.append(note)
        if (roughness is not None and roughness_max is not None and roughness > roughness_max
                and not failed):  # fmt: skip
            head = (f"{ROUGHNESS_WARNING} {roughness:.3f} ({regions[0]}) is above "
                    "settings.late_frames.max_roughness")  # fmt: skip
            if roughness_single_frame_share is not None and share > roughness_single_frame_share:
                warnings.append(
                    f"{head} ({roughness_max:g}), driven by one jump at frames {worst - 1} to "
                    f"{worst + 1} "
                    f"({100 * share:.0f} % of the sum of squares): see the frame-anomaly "
                    f"warning and the TAC figure{ROUGHNESS_ADVICE}"
                )
            else:
                warnings.append(
                    f"{head} ({roughness_max:g}; RMS of the second differences over the mean, "
                    f"{n_rough} frames after {roughness_after_s:g} s from InjectionStart); "
                    "the largest second "
                    f"difference is at frames {worst - 1} to {worst + 1} ({100 * share:.0f} % "
                    "of the sum of "
                    "squares): the region has too few PET voxels, the reference TAC is noisy, "
                    "or one frame jumps (for example a truncated last frame); check the TAC "
                    f"figure{ROUGHNESS_ADVICE}"
                )

    sidecar = tac_sidecar(
        metadata,
        sources=[pet, label_image],
        atlas_fields=coverage,
        warnings=warnings,
        body_weight=body_weight,
        units=units,
    )
    if coverage_json is None:  # the whole-brain TAC: no atlas behind the brain mask
        for key in ("Atlas", "AtlasLevel", "TemplateRevision"):
            sidecar.pop(key)
    if lut is None and roughness_after_s is not None:
        sidecar["Roughness"] = roughness
        sidecar["RoughnessFrames"] = n_rough
        sidecar["RoughnessWorstFrame"] = worst
        sidecar["RoughnessWorstShare"] = share
    out_json = os.path.splitext(out)[0] + ".json"
    with open(out_json, "w") as f:
        json.dump(sidecar, f, indent=2)
    return out, out_json


def write_metadata(metadata: dict) -> str:
    """Write the PET sidecar dictionary to ``pet_metadata.json`` (PETPrep's TAC input)."""
    import json
    import os

    out = os.path.abspath("pet_metadata.json")
    with open(out, "w") as f:
        json.dump(dict(metadata), f, indent=2)
    return out


def select_entry(entries: list, key: str) -> tuple:
    """Return the fields after the key of the entry whose first element is ``key``.

    Raises:
        ValueError: No entry has that key.
    """
    for entry in entries:
        if entry[0] == key:
            return tuple(entry[1:])
    raise ValueError(f"No entry for {key!r} in {[e[0] for e in entries]}")
