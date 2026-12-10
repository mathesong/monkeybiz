"""Command-line entry point: ``monkeybiz bids_dir output_dir participant [options]``.

Mirrors ``petprep.cli.run.main``: parse the command line into :mod:`monkeybiz.config`,
initialise it and build the processing plan, then give every subject its species
(:func:`~monkeybiz.utils.bids.assign_species`: ``--species``, ``--species-file`` or, by
default, ``participants.tsv``; a subject of unknown species is skipped) and check that
the ``--seg`` and ``--ref-mask-name`` values exist for each subject's species
(:func:`check_selection`); with ``--anat-derivatives`` every subject's
T1w is then looked up in the source studies (:func:`~monkeybiz.utils.anat_reuse.match_plan`,
which may write its checksum cache, except under ``--dry-run``). ``--dry-run`` prints the
plan and exits without writing anything. Otherwise the effective settings are written to
``logs/settings-<sha256>.json`` (:meth:`~monkeybiz.conf.MonkeybizConfig.write_settings`;
its path and checksum go into every sidecar's ``ConfigFiles``), the derivatives'
``dataset_description.json``, ``.bidsignore`` and ``logs/`` are written, the
configuration snapshot goes to
``<work_dir>/<run_uuid>/config.toml`` (PETPrep's location), the workflow is built
(:func:`~monkeybiz.workflows.base.init_monkeybiz_wf`), the citation boilerplate is
written to ``logs/CITATION.{md,bib,html}`` (``--boilerplate-only`` stops here) and the
workflow runs with Nipype's ``MultiProc`` plugin (``--nprocs``, ``--mem``).

Crashes are handled as PETPrep handles them: text crash files (``crashfile_format:
txt``) in ``<out>/sub-<label>/log/<run_uuid>/``, Nipype carries on with the independent
branches unless ``--stop-on-first-crash`` is given, and the command exits non-zero after
printing every crash file path of this run. ``timings.json`` goes next to each
session's ``warnings.json`` in ``<out>/sub-<label>/[ses-<label>/]log/``: from the
executed graph after a successful run (:func:`write_timings`, and ``warnings.json`` and
``qc.json`` are merged again, :func:`refresh_session_logs`, to pick up the warnings of
report figures that ran after the session's log node), and after a crash from the node
result files in the working directory, with ``warnings.json`` rebuilt from the stages
that finished (:func:`write_partial_logs`; both marked ``"partial": true`` with the
crash file paths, unless the only crashes are report figure nodes).

Before the workflow runs, the figures the run will remake are deleted
(:func:`~monkeybiz.workflows.reports.clear_run_figures`), so a report never shows a
figure of an earlier run as this run's.

Surrogate T1w (``--surrogate-anat``, ``--surrogate-subjects``): a run has up to three
passes, after the settings are written once.

1. Pass 1: the ordinary run above of every subject with a T1w (raw, or a surrogate saved
   by an earlier run), when there is one.
2. Pass 2 (:func:`generate_surrogates`), when a subject waits for a surrogate T1w and
   neither ``--boilerplate-only`` nor ``--reports-only`` is given: the donor pool is
   built once, after pass 1, so its anatomy counts (:func:`surrogate_donors`: species
   filter and, with ``settings.surrogate.max_candidates``, :func:`shape_prefilter`),
   and each target is generated in turn in this process
   (:func:`~monkeybiz.workflows.anat.surrogate.generate_surrogate` forks its candidate
   registrations, so no Nipype plugin or thread pool may be running). A target without
   a donor, or whose candidates all failed or were rejected, is skipped with a counted
   ``surrogate_anatomy`` warning in its session logs (:func:`write_skip_warning`); a
   target whose own preparation raises is a crash (its crash files are printed, the
   exception is a counted warning) and the next target runs. The description is then
   written again with the donor studies' ``DatasetLinks``.
3. Pass 3: :func:`plan_run` of the subjects with a new surrogate, the description
   written again (their ``SurrogateAnatomy``) and the ordinary run of their own graph.

``--seg`` and ``--ref-mask-name`` are checked against the species of every subject,
those waiting for a surrogate included, before pass 1 (:func:`check_selection`).

The exit code is 1 when pass 1, a target's own preparation or pass 3 crashed, else 0: a
skipped session or target never fails the run, and a candidate that fails its
registration is a row of the candidate table (its crash file stays in the working
directory). ``--dry-run`` prints the plan with the donor pool line
(:func:`pool_summary`) and writes nothing.
"""

from __future__ import annotations

import gc
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from monkeybiz import __version__
from monkeybiz.conf.loader import settings_file_name, species_file_name
from monkeybiz.utils.surrogate_pool import donor_pool, donors_for

if TYPE_CHECKING:
    from monkeybiz.conf import MonkeybizConfig
    from monkeybiz.utils.bids import AnatCT, ProcessingPlan
    from monkeybiz.utils.surrogate_pool import Donor


def _table(rows: list[list[str]]) -> list[str]:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return lines


def _per_species(subject_cfgs: dict[str, MonkeybizConfig], chosen: list[str] | None,
                 default) -> str:  # fmt: skip
    """``--seg`` / ``--ref-mask-name`` for the plan text: the list, or each species' defaults."""
    if chosen:
        return ", ".join(chosen)
    by_species = {c.species_name: default(c) for c in subject_cfgs.values()}
    if not by_species:
        return "the species' defaults (no subject to process)"
    return "; ".join(f"{name}: {', '.join(v)}" for name, v in by_species.items())


def format_plan(
    plan: ProcessingPlan,
    cfg: MonkeybizConfig,
    *,
    ct_init: bool,
    hmc_on: bool,
    atlases: list[str] | None,
    ref_regions: list[str] | None,
    subject_cfgs: dict[str, MonkeybizConfig] | None = None,
    surrogate: bool | frozenset[str] = False,
    pool_line: str | None = None,
) -> str:
    """Render the processing plan as the ``--dry-run`` text.

    Args:
        plan: The :class:`~monkeybiz.utils.bids.ProcessingPlan` (species assigned).
        cfg: The run's :class:`~monkeybiz.conf.MonkeybizConfig`.
        ct_init: Whether CT initialisation is enabled (``--no-ct-init`` disables it).
        hmc_on: Whether head-motion correction runs.
        atlases: ``--seg``, or None for each species' defaults.
        ref_regions: ``--ref-mask-name``, or None for each species' defaults.
        subject_cfgs: ``{subject: configuration}`` of the subjects with anatomy
            (:func:`subject_configs`); computed when None.
        surrogate: The surrogate T1w selection (``surrogate_selection`` of the CLI):
            False (off), True (auto) or the named subjects.
        pool_line: The donor pool line of the "Surrogate anatomy" block
            (:func:`pool_summary`), or None.

    Returns:
        A settings block (the species definitions, config file and effective settings
        with checksums, overrides, HMC, atlases, reference regions), one table row per
        PET series of a processed session (with the subject's species), one row per
        skipped session and one per anatomy-only subject, a summary line, and the
        anatomy of every subject with anatomical outputs ("anat: run" with the CT of its
        brain-mask clip, or "anat: reused from <path>") with the reasons candidate source
        subjects were not used. A session waiting for a surrogate T1w has its own row
        and is counted on its own line; a saved surrogate T1w is marked ``(surrogate)``;
        when the surrogate T1w is on or a subject waits for one, a "Surrogate anatomy"
        block lists the passes and each waiting subject's anchor CT.
    """
    subject_cfgs = subject_configs(plan, cfg) if subject_cfgs is None else subject_cfgs
    out = [f"monkeybiz v{__version__} dry run", "", "Configuration files:"]
    species_files = {c.species_file.sha256: c.species_file for c in subject_cfgs.values()}
    if cfg.species is None:
        out.append("  species   auto: each participant's species column of participants.tsv")
    for f in species_files.values() if subject_cfgs else [cfg.species_file] * bool(cfg.species):
        where = f.path or ("logs/" + species_file_name(str(f.name), f.sha256)
                           + " (merged with the config file's species group, written by the "
                           "run)")  # fmt: skip
        out.append(f"  species   {f.name}: {where}  sha256:{f.sha256}")
    for f in cfg.config_files:
        if f.layer == "config":
            out.append(f"  config    {f.path}  sha256:{f.sha256}")
    settings = cfg.settings_record
    where = settings.path or "logs/" + settings_file_name(settings.sha256)
    out.append(f"  settings  {where} (written by the run)  sha256:{settings.sha256}")
    overrides = cfg.overrides.to_dict()
    out.append(
        "Overrides: "
        + (", ".join(f"{k}={v!r}" for k, v in overrides.items()) if overrides else "none")
    )
    out.append(f"HMC: {'on' if hmc_on else 'off'}")
    out.append(f"Atlases: {_per_species(subject_cfgs, atlases, lambda c: c.default_atlases)}")
    out.append("Reference regions: "
               + _per_species(subject_cfgs, ref_regions, lambda c: c.default_reference_regions))
    out.append("")

    hmc = "on" if hmc_on else "off"
    rows = [["subject", "session", "status", "species", "PET", "T1w used", "CT used", "HMC",
             "anat"]]  # fmt: skip

    def anat(subject: str) -> str:
        sub = plan.subjects.get(subject)
        if sub is None or not sub.runs_anatomy:
            return "-"
        return "reused" if sub.anat_reuse is not None else "run"

    def species(subject: str) -> str:
        sub_cfg = subject_cfgs.get(subject)
        if sub_cfg is not None:
            return sub_cfg.species_name
        sub = plan.subjects.get(subject)
        return str(sub.species) if sub is not None and sub.species is not None else "-"

    def t1w_name(subject: str, t1w) -> str:
        if not t1w:
            return "-"
        sub = plan.subjects.get(subject)
        return f"{t1w.name} (surrogate)" if sub is not None and sub.surrogate else t1w.name

    for e in plan.entries:
        ses = e.session or "-"
        t1w = t1w_name(e.subject, e.data.t1w)
        if e.action == "surrogate":
            pets = [r.path.name for r in e.data.pet] or ["-"]
            ct = e.data.ct_for(e.session)
            rows.append([f"sub-{e.subject}", ses, "surrogate: pass 2, then pass 3",
                         species(e.subject), pets[0], "-", ct.name if ct else "-", hmc,
                         "-"])  # fmt: skip
            continue
        if e.action == "skip":
            if plan.covered_by_anat_only(e):
                continue
            pets = [r.path.name for r in e.data.pet] or ["-"]
            rows.append([f"sub-{e.subject}", ses, f"skip: {e.reason}", "-", pets[0], t1w, "-",
                         "-", "-"])  # fmt: skip
            continue
        for run in e.data.pet:
            ct = e.data.ct_for(run.session)
            if ct is None:
                ct_text = f"none ({e.data.ct_missing.get(run.session or '', 'no CT file')})"
            elif not ct_init:
                ct_text = f"not used (--no-ct-init; {ct.name})"
            else:
                ct_text = ct.name
            rows.append([f"sub-{e.subject}", ses, "process", species(e.subject), run.path.name,
                         t1w, ct_text, hmc, anat(e.subject)])  # fmt: skip
    for sub in plan.anat_only:
        rows.append([f"sub-{sub.subject}", "-", f"anat only: {sub.reason}", species(sub.subject),
                     "-", t1w_name(sub.subject, sub.t1w), "-", "-",
                     anat(sub.subject)])  # fmt: skip
    out.extend(_table(rows))
    out.append("")
    out.append(
        f"{len(plan.processed)} session(s) to process, {len(plan.skipped)} skipped "
        "(skipped sessions never fail the run)."
    )
    waiting = [e for e in plan.entries if e.action == "surrogate"]
    if waiting:
        out.append(f"{len(waiting)} session(s) wait for a surrogate T1w (pass 2).")
    if plan.anat_only:
        out.append(f"{len(plan.anat_only)} subject(s) with anatomical outputs only.")
    if surrogate or plan.surrogate_pending:
        out.append("")
        out.extend(_surrogate_block(plan, surrogate, pool_line))
    if plan.with_anatomy:
        out.append("")
        out.append("Anatomy:")
    for sub in plan.with_anatomy:
        out.append(f"  sub-{sub.subject}: species {species(sub.subject)} ({sub.species_source})")
        match = sub.anat_reuse
        if match is not None:
            out.append(f"  sub-{sub.subject}: anat: reused from {match.study.derivatives} "
                       f"(sub-{match.subject}, monkeybiz {match.study.version}; same T1w "
                       f"content as {match.raw_t1w})")  # fmt: skip
        else:
            out.append(f"  sub-{sub.subject}: anat: run from "
                       f"{t1w_name(sub.subject, sub.t1w)}")  # fmt: skip
            out.append(f"  sub-{sub.subject}: brain-mask clip: {_anat_ct_text(sub, cfg)}")
        out.extend(f"    note: {note}" for note in sub.anat_notes)
    return "\n".join(out)


def _surrogate_block(
    plan: ProcessingPlan, surrogate: bool | frozenset[str], pool_line: str | None = None
) -> list[str]:
    """The dry run's "Surrogate anatomy" block: the passes, the waiting subjects, the pool."""
    if surrogate is True:
        mode = "auto"
    elif surrogate:
        mode = "subjects " + " ".join(sorted(surrogate))
    else:
        mode = "off"
    out = [f"Surrogate anatomy: {mode}",
           f"  pass 1: ordinary run of {len(plan.with_anatomy)} subject(s) with a T1w"]
    pending = plan.surrogate_pending
    if not pending:
        out.append("  pass 2: no subject waits for a surrogate T1w")
        return out
    for sub in pending:
        anchor = sub.anat_ct
        out.append(f"  pass 2: surrogate T1w for sub-{sub.subject} (anchor CT "
                   f"{anchor.ct.name}: {anchor.reason})")  # fmt: skip
    if pool_line:
        out.append(pool_line)
    out.append(f"  pass 3: ordinary run of those {len(pending)} subject(s)")
    return out


def _anat_ct_text(sub, cfg: MonkeybizConfig) -> str:
    """The CT of a subject's brain-mask clip, for the dry run (``SubjectPlan.anat_ct``)."""
    anat_ct = sub.anat_ct
    if not cfg.settings.ct.available:
        return "no CT (settings ct.available is false; tissue refinement only)"
    if anat_ct is None:
        return "no CT (tissue refinement only)"
    gap = anat_ct.gap_years
    when = f", {gap:+.1f} years from the T1w" if gap is not None else ""
    return f"{anat_ct.ct.name} ({anat_ct.reason}{when})"


def plan_run(
    cfg: MonkeybizConfig, participant_labels: list[str] | None = None
) -> tuple[ProcessingPlan, dict[str, MonkeybizConfig]]:
    """The processing plan of the run in :mod:`monkeybiz.config`, species assigned.

    :func:`~monkeybiz.utils.bids.plan_processing` (with the saved surrogate T1w images
    of the output folder and the ``--surrogate-anat`` / ``--surrogate-subjects``
    selection), then
    :func:`~monkeybiz.utils.bids.assign_species`, :func:`check_selection` and, with
    ``--anat-derivatives``, :func:`_match_anatomy`.

    Args:
        cfg: The run's configuration.
        participant_labels: The subjects to plan instead of
            ``config.execution.participant_label`` (pass 3 plans the surrogate subjects
            only).

    Returns:
        ``(plan, {subject: configuration})`` of the subjects with anatomical outputs.

    Raises:
        ValueError: An unknown participant label, a ``--surrogate-subjects`` label
            outside the user's participant selection (checked only without
            ``participant_labels``), or a ``--seg`` / ``--ref-mask-name``
            value a subject's species does not define.
    """
    from monkeybiz import config
    from monkeybiz.cli.parser import surrogate_selection
    from monkeybiz.utils.bids import assign_species, plan_processing, subject_config

    labels = (participant_labels if participant_labels is not None
              else config.execution.participant_label)  # fmt: skip
    surrogate = surrogate_selection(config.workflow.surrogate_anat,
                                    config.workflow.surrogate_subjects)  # fmt: skip
    if isinstance(surrogate, frozenset) and participant_labels is None:
        # Checked against the user's selection only: pass 3 plans a subset of it.
        selected = ({str(s).removeprefix("sub-") for s in labels} if labels
                    else set(config.execution.layout.get_subjects()))  # fmt: skip
        outside = sorted(surrogate - selected)
        if outside:
            raise ValueError(
                f"--surrogate-subjects {' '.join(outside)}: not among the selected participants"
            )
    plan = plan_processing(
        config.execution.layout,
        labels,
        config.execution.session_label,
        config.execution.bids_filters,
        anat_only=config.workflow.anat_only,
        output_dir=config.execution.monkeybiz_dir,
        surrogate=surrogate,
        ct_available=cfg.settings.ct.available,
    )
    assign_species(plan, config.execution.bids_dir, str(config.monkeybiz.species))
    subject_cfgs = subject_configs(plan, cfg)
    # The subjects waiting for a surrogate T1w too: they reach a graph only in pass 3.
    check_selection({**subject_cfgs, **{s.subject: subject_config(cfg, s)
                                        for s in plan.surrogate_pending}})  # fmt: skip
    if config.execution.anat_derivatives:
        _match_anatomy(plan, cfg)
    return plan, subject_cfgs


def subject_configs(plan: ProcessingPlan, cfg: MonkeybizConfig) -> dict[str, MonkeybizConfig]:
    """``{subject: configuration}`` of every subject with anatomical outputs."""
    from monkeybiz.utils.bids import subject_config

    return {sub.subject: subject_config(cfg, sub) for sub in plan.with_anatomy}


def check_selection(subject_cfgs: dict[str, MonkeybizConfig]) -> None:
    """Check ``--seg`` and ``--ref-mask-name`` against every subject's species.

    Under ``--species auto`` the flags accept the atlases and regions of every bundled
    species; a subject whose species lacks one would otherwise fail at build time.

    Raises:
        ValueError: Naming the subject, its species, the missing values and the
            species' own.
    """
    from monkeybiz import config

    problems = []
    for subject, sub_cfg in subject_cfgs.items():
        sp = sub_cfg.species
        for flag, chosen, known in (
            ("--seg", config.workflow.seg, [a.label for a in sp.atlases]),
            ("--ref-mask-name", config.workflow.ref_mask_name, list(sp.reference_regions)),
        ):
            missing = [v for v in chosen or [] if v not in known]
            if missing:
                problems.append(
                    f"sub-{subject} ({sp.name}): {flag} {' '.join(missing)} is not defined "
                    f"for this species (defined: {', '.join(known)})"
                )
    if problems:
        raise ValueError("; ".join(problems))


def _match_anatomy(plan: ProcessingPlan, cfg: MonkeybizConfig) -> None:
    """Attach ``--anat-derivatives`` matches to ``plan``; add the used studies' links."""
    from monkeybiz import config
    from monkeybiz.utils.anat_reuse import match_plan
    from monkeybiz.workflows.base import at_level

    resampling = at_level(config.workflow.level, "resampling")
    links = dict(config.execution.dataset_links or {})
    existing = _existing_links()  # links an earlier run or another participant's job wrote
    used = match_plan(
        plan,
        list(config.execution.anat_derivatives),
        cfg,
        resampling=resampling,
        work_dir=Path(config.execution.work_dir),
        taken_links=set(links),
        existing_links={k: v for k, v in existing.items() if k not in links},
        write_cache=not config.execution.dry_run,
        force=bool(config.execution.anat_derivatives_force),
    )
    config.execution.dataset_links = {**links, **used}


def anatomical_sources(
    plan: ProcessingPlan,
    bids_dir,
    subject_cfgs: dict[str, MonkeybizConfig] | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, dict]:
    """``AnatomicalSources`` of ``dataset_description.json``, per subject with anatomy.

    ``T1w`` (``bids:raw:`` URI of the raw T1w; ``bids::`` URI relative to ``output_dir``
    when the T1w lies under it, a surrogate), ``SourceT1wChecksum``, ``Species`` (the
    Latin name of the subject's species definition, when known), for reused anatomy
    ``ReusedFrom`` and, for a surrogate T1w, its ``SurrogateAnatomy`` record.
    """
    from monkeybiz.utils.anat_reuse import subject_checksum

    out = {}
    for sub in plan.with_anatomy:
        t1w = Path(sub.t1w)
        if output_dir is not None and t1w.is_relative_to(output_dir):
            uri = f"bids::{t1w.relative_to(output_dir).as_posix()}"
        else:
            uri = f"bids:raw:{t1w.relative_to(bids_dir).as_posix()}"
        entry = {"T1w": uri, "SourceT1wChecksum": subject_checksum(sub)}
        if sub.surrogate is not None:
            entry["SurrogateAnatomy"] = sub.surrogate
        sub_cfg = (subject_cfgs or {}).get(sub.subject)
        if sub_cfg is not None and sub_cfg.species is not None:
            entry["Species"] = sub_cfg.species.species_latin
        if sub.anat_reuse is not None:
            entry["ReusedFrom"] = sub.anat_reuse.reused_from()
        out[f"sub-{sub.subject}"] = entry
    return out


# ---------------------------------------------------------------------------------------
# Surrogate T1w: the donor pool and pass 2
# ---------------------------------------------------------------------------------------

#: The note logged before pass 2 under ``settings.t1w_orientation: auto``.
SURROGATE_ORIENTATION_NOTE = (
    "the orientation check does not run on a surrogate T1w (pass 3 uses header mode): "
    "its header is written by the pipeline, the bridge places the donor in the CT world"
)


def generate_surrogate(cfg: MonkeybizConfig, **kwargs):
    """:func:`monkeybiz.workflows.anat.surrogate.generate_surrogate`, imported when called.

    A module-level name of this module, so that pass 2 (:func:`generate_surrogates`)
    can be tested without ANTs; the workflow modules load Nipype, which the command
    line does not need for ``--help`` or ``--dry-run``.
    """
    from monkeybiz.workflows.anat.surrogate import generate_surrogate as generate

    return generate(cfg, **kwargs)


def _existing_links() -> dict:
    """``DatasetLinks`` of the output's ``dataset_description.json`` (``{}`` when absent)."""
    import json

    from monkeybiz import config

    try:
        description = Path(config.execution.monkeybiz_dir) / "dataset_description.json"
        existing = json.loads(description.read_text()).get("DatasetLinks", {})
    except (OSError, ValueError, AttributeError):
        existing = {}
    return existing if isinstance(existing, dict) else {}


def _donor_pool(plan: ProcessingPlan, write_cache: bool) -> tuple[list[Donor], list[str]]:
    """The run's donor pool (:func:`~monkeybiz.utils.surrogate_pool.donor_pool`).

    The current study (this run's output folder) and the ``--anat-derivatives`` studies;
    a study already linked by ``--anat-derivatives`` reuse keeps its link name.
    """
    from monkeybiz import config

    links = dict(config.execution.dataset_links or {})
    work_dir = config.execution.work_dir
    return donor_pool(
        Path(config.execution.bids_dir),
        Path(config.execution.monkeybiz_dir),
        [Path(d) for d in config.execution.anat_derivatives or []],
        selected=set(plan.subjects),
        work_dir=Path(work_dir) if work_dir else None,
        write_cache=write_cache,
        force=bool(config.execution.anat_derivatives_force),
        taken_links=set(links),
        existing_links={**_existing_links(), **links},
    )


def _working_grid(img, target_mm: float):
    """An empty image on ``img``'s field of view at ``target_mm`` along finer axes.

    The grid of the CT preparation's downsampling
    (:func:`~monkeybiz.workflows.pet.ct.downsample_ct`): an axis finer than
    ``target_mm`` gets ``target_mm``, the others keep their spacing; the first voxel
    centre and the orientation are kept.
    """
    import nibabel as nib
    import numpy as np

    zooms = np.array([float(z) for z in img.header.get_zooms()[:3]])
    shape = np.array(img.shape[: len(zooms)], dtype=float)
    new_zooms = np.maximum(zooms, float(target_mm))
    new_shape = np.ceil(shape * zooms / new_zooms).astype(int)
    affine = np.array(img.affine, dtype=float)
    affine[:3, :3] = affine[:3, :3] * (new_zooms / zooms)
    out = nib.Nifti1Image(np.zeros(tuple(new_shape), dtype=np.uint8), affine)
    out.header.set_zooms(tuple(new_zooms))
    return out


def shape_prefilter(
    cfg: MonkeybizConfig, anchor_ct: AnatCT, donors: list[Donor], k: int
) -> list[Donor]:
    """The ``k`` donors whose brain-mask shape is closest to the target's cranial cavity.

    The target cavity is computed as the target preparation computes it, on a grid at
    ``settings.ct.downsample_to_mm`` (:func:`_working_grid`):
    :func:`~monkeybiz.workflows.pet.ct.bone_on_grid` (``settings.ct.bone_threshold_hu``),
    :func:`~monkeybiz.workflows.pet.ct.closed_skull_interior`
    (``species.brain_mask_refinement.ct_closing_mm``),
    :func:`~monkeybiz.workflows.pet.ct.skull_interior`
    (``species.ct_morphology.skull_closing_mm`` and ``skull_opening_mm``), then
    :func:`~monkeybiz.workflows.anat.surrogate_scores.target_cranial_cavity`
    (``species.brain_mask_refinement.cavity_opening_mm`` and ``cavity_regrowth_mm``).
    Each donor's descriptor is that of its ``desc-brain_mask``; an unreadable mask has
    an undefined descriptor and sorts last
    (:func:`~monkeybiz.workflows.anat.surrogate_scores.keep_candidates`).

    Args:
        cfg: The target subject's configuration.
        anchor_ct: The target's anchor CT.
        donors: The target's donors, in pool order.
        k: ``settings.surrogate.max_candidates``.

    Returns:
        The kept donors, in pool order.
    """
    import tempfile

    import nibabel as nib
    import numpy as np

    from monkeybiz.workflows.anat.surrogate_scores import (
        keep_candidates,
        shape_descriptor,
        target_cranial_cavity,
    )
    from monkeybiz.workflows.pet.ct import bone_on_grid, closed_skull_interior, skull_interior

    ct_cfg = cfg.settings.ct
    refine = cfg.species.brain_mask_refinement
    morph = cfg.species.ct_morphology
    working_mm = float(ct_cfg.downsample_to_mm)
    grid = _working_grid(nib.load(str(anchor_ct.ct)), working_mm)
    with tempfile.TemporaryDirectory() as tmp:  # bone_on_grid reads the grid from a file
        grid_file = Path(tmp) / "grid.nii.gz"
        nib.save(grid, str(grid_file))
        bone = bone_on_grid(str(anchor_ct.ct), str(grid_file), float(ct_cfg.bone_threshold_hu))
    zooms = tuple(float(z) for z in grid.header.get_zooms()[:3])
    closed = closed_skull_interior(bone, zooms, float(refine.ct_closing_mm))
    skull = skull_interior(bone, zooms, float(morph.skull_closing_mm),
                           float(morph.skull_opening_mm))  # fmt: skip
    cavity, _ = target_cranial_cavity(closed, skull, zooms, float(refine.cavity_opening_mm),
                                      working_mm, float(refine.cavity_regrowth_mm))  # fmt: skip
    target = shape_descriptor(cavity, zooms)
    descriptors = []
    for donor in donors:
        try:
            mask = nib.load(str(donor.brain_mask))
            descriptors.append(shape_descriptor(
                np.asanyarray(mask.dataobj) > 0,
                tuple(float(z) for z in mask.header.get_zooms()[:3])))  # fmt: skip
        except Exception:  # noqa: BLE001 - an unreadable mask sorts last
            descriptors.append(np.full(target.shape, np.nan))
    return [donors[i] for i in keep_candidates(target, descriptors, k)]


def surrogate_donors(
    plan: ProcessingPlan, cfg: MonkeybizConfig, *, write_cache: bool
) -> tuple[dict[str, list[Donor]], list[str], dict[str, Path]]:
    """The donors of every subject waiting for a surrogate T1w.

    The pool is built once (:func:`_donor_pool`); each waiting subject keeps the donors
    of its species (:func:`~monkeybiz.utils.surrogate_pool.donors_for`, with its
    configuration from :func:`~monkeybiz.utils.bids.subject_config`) and, with
    ``settings.surrogate.max_candidates = k`` and more than ``k`` donors, the ``k``
    the shape prefilter picks (:func:`shape_prefilter`; when the prefilter fails, every
    donor is kept, with a note, and the target's own preparation in
    :func:`generate_surrogate` reports the failure).

    Args:
        plan: The run's plan.
        cfg: The run's configuration.
        write_cache: False under ``--dry-run`` (the checksum cache is not written).

    Returns:
        ``(donors, notes, links)``: ``{subject: donors in pool order}``, why candidates
        were left out (the pool's notes, then each subject's as ``sub-<s>: <note>``)
        and ``{link name: derivatives folder}`` of the other studies whose donors are
        used.
    """
    from monkeybiz.utils.bids import subject_config

    pool, notes = _donor_pool(plan, write_cache)
    notes = list(notes)
    k = cfg.settings.surrogate.max_candidates
    donors: dict[str, list[Donor]] = {}
    links: dict[str, Path] = {}
    for sub in plan.surrogate_pending:
        sub_cfg = subject_config(cfg, sub)
        kept, why = donors_for(pool, sub_cfg)
        notes.extend(f"sub-{sub.subject}: {n}" for n in why)
        if k is not None and len(kept) > int(k):
            try:
                chosen = shape_prefilter(sub_cfg, sub.anat_ct, kept, int(k))
            except Exception as exc:  # noqa: BLE001 - the target's preparation reports it
                notes.append(f"sub-{sub.subject}: the shape prefilter failed "
                             f"({type(exc).__name__}: {exc}); every donor is "
                             "registered")  # fmt: skip
            else:
                notes.append(f"sub-{sub.subject}: {len(chosen)} of {len(kept)} donor(s) kept "
                             f"by shape (settings.surrogate.max_candidates {k})")  # fmt: skip
                kept = chosen
        donors[sub.subject] = kept
        links.update({d.study.link: d.study.derivatives for d in kept if d.study.link})
    return donors, notes, links


def pool_summary(plan: ProcessingPlan, cfg: MonkeybizConfig) -> str:
    """The dry run's donor pool line (pool built without writing the checksum cache).

    ``p`` counts the selected subjects with a raw T1w whose anatomical derivatives pass
    1 will write and that are not yet donors of this study.
    """
    pool, _ = _donor_pool(plan, write_cache=False)
    current = [d for d in pool if not d.study.link]
    have = {d.subject for d in current}
    here = {d.checksum for d in current}
    other = {d.checksum for d in pool} - here  # one T1w counts once, whatever the copies
    after = [s for s in plan.with_anatomy if s.surrogate is None and s.subject not in have]
    settings = cfg.settings.surrogate
    return (f"  donor pool: {len(here) + len(other)} donor(s) by distinct T1w ({len(here)} of "
            f"this study, {len(other)} more from --anat-derivatives; {len(after)} after pass "
            f"1); bridge {settings.bridge}, transform {settings.transform}, rank by "
            f"{settings.rank_by}")  # fmt: skip


def write_skip_warning(
    output_dir: Path,
    plan: ProcessingPlan,
    subject: str,
    message: str | None,
    *,
    crash_files: list[Path] | None = None,
) -> list[Path]:
    """Write the outcome of a surrogate target that never reached pass 3 into its logs.

    ``{"partial": false, "crash_files": [], "warnings": [{"stage": "surrogate_anatomy",
    "message": message}]}`` as ``warnings.json`` in
    :func:`~monkeybiz.workflows.base.session_log_dir` of each of the subject's PET
    sessions, so the group report counts it. With ``crash_files`` (the target's own
    preparation crashed) the log is ``"partial": true`` with those paths (possibly none,
    for a failure outside Nipype), so the group report shows a crash; ``message`` then
    names the exception. A None ``message`` writes no warning entry.

    Returns:
        The files written.
    """
    from monkeybiz.utils.bids import SURROGATE_STAGE, write_json_atomic
    from monkeybiz.workflows.base import session_log_dir

    content = {"partial": crash_files is not None,
               "crash_files": [str(c) for c in crash_files or []],
               "warnings": ([] if message is None
                            else [{"stage": SURROGATE_STAGE, "message": message}])}  # fmt: skip
    sessions = list(dict.fromkeys(e.session for e in plan.entries
                                  if e.subject == subject and e.data.pet))  # fmt: skip
    return [write_json_atomic(session_log_dir(Path(output_dir), subject, ses) / "warnings.json",
                              content, indent=2)
            for ses in sessions]  # fmt: skip


def _no_candidate_message(log_file: Path) -> str:
    """The counted warning of a target whose candidates all failed or were rejected."""
    import json

    from monkeybiz.workflows.anat.surrogate_scores import REGISTRATION_FAILED

    try:
        rows = json.loads(Path(log_file).read_text()).get("rows", [])
    except (OSError, ValueError, AttributeError):
        rows = []
    failed = sum(1 for r in rows if r.get("status") == REGISTRATION_FAILED)
    rejected = sum(1 for r in rows if r.get("status") != REGISTRATION_FAILED
                   and not r.get("accepted"))  # fmt: skip
    return (f"no surrogate T1w: none of the {len(rows)} candidate(s) was accepted ({failed} "
            f"registration failed, {rejected} rejected by the guards); the table is in "
            f"{log_file}")  # fmt: skip


def generate_surrogates(cfg: MonkeybizConfig, plan: ProcessingPlan, log) -> tuple[list[str], int]:
    """Pass 2: generate the surrogate T1w of every waiting subject, one after another.

    Runs in the main process, before any Nipype plugin of pass 3 starts:
    :func:`generate_surrogate` forks its candidate registrations itself. The pool is
    built once (:func:`surrogate_donors`), the used donor studies are added to
    ``config.execution.dataset_links``. A subject without a donor is skipped with a
    counted warning (:func:`write_skip_warning`) and never reaches a graph. A target
    whose own preparation raises is a crash: its crash files are printed and the next
    target runs; its logs carry the exception as a counted warning. A target with no
    accepted candidate is skipped with a counted warning
    naming the candidate table.

    Args:
        cfg: The run's configuration (settings written).
        plan: The run's plan.
        log: The command-line logger.

    Returns:
        ``(subjects with a usable surrogate T1w afterwards, exit code)``: 1 when a
        target's own preparation crashed, else 0 (a skip never fails the run).
    """
    from monkeybiz import config
    from monkeybiz.interfaces.bids import SinkContext
    from monkeybiz.utils.bids import load_surrogate, subject_config, surrogate_sidecar_path

    out = Path(config.execution.monkeybiz_dir)
    run_uuid = config.execution.run_uuid
    donors, notes, links = surrogate_donors(plan, cfg, write_cache=True)
    for note in notes:
        log.log(25, "Surrogate donor pool: %s", note)  # shown at the default level
    config.execution.dataset_links = {**(config.execution.dataset_links or {}), **links}
    if cfg.settings.t1w_orientation == "auto":
        log.log(25, "Surrogate T1w: %s", SURROGATE_ORIENTATION_NOTE)
    generated, code = [], 0
    for sub in plan.surrogate_pending:
        subject = sub.subject
        target = donors.get(subject, [])
        if not target:
            message = f"no surrogate T1w: no donor in the pool ({'; '.join(notes) or 'no notes'})"
            log.warning("sub-%s: %s", subject, message)
            write_skip_warning(out, plan, subject, message)
            continue
        sub_cfg = subject_config(cfg, sub)
        log.log(25, "sub-%s: generating a surrogate T1w from %d donor(s)", subject, len(target))
        try:
            path, table = generate_surrogate(
                sub_cfg, subject=subject, anchor_ct=sub.anat_ct, donors=target,
                ctx=SinkContext(output_dir=out,
                                dataset_links=dict(config.execution.dataset_links or {}),
                                config_files=[f.to_dict() for f in sub_cfg.config_files]),
                work_dir=Path(config.execution.work_dir), run_uuid=run_uuid,
                n_procs=int(config.nipype.nprocs))  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - one target never stops the others
            code = 1
            crashes = sorted((out / f"sub-{subject}" / "log" / run_uuid).glob("crash-*"))
            log.critical("sub-%s: the surrogate T1w failed (%s: %s); %d crash file(s)",
                         subject, type(exc).__name__, exc, len(crashes))  # fmt: skip
            for crash in crashes:
                print(f"Crash file: {crash}", file=sys.stderr)
            if not crashes:
                print(f"sub-{subject}: the surrogate T1w failed without a crash file: {exc}",
                      file=sys.stderr)  # fmt: skip
            write_skip_warning(out, plan, subject,
                               f"the surrogate T1w failed ({type(exc).__name__}: {exc})",
                               crash_files=crashes)  # fmt: skip
            continue
        if path is None:
            message = _no_candidate_message(table)
            log.warning("sub-%s: %s", subject, message)
            write_skip_warning(out, plan, subject, message)
            continue
        if load_surrogate(out, subject) is None:
            message = (f"no surrogate T1w: {path} was written but its sidecar "
                       f"{surrogate_sidecar_path(out, subject)} failed validation (no usable "
                       "SurrogateAnatomy record); the subject is not processed")  # fmt: skip
            log.warning("sub-%s: %s", subject, message)
            write_skip_warning(out, plan, subject, message)
            continue
        log.log(25, "sub-%s: surrogate T1w written to %s", subject, path)
        generated.append(subject)
    return generated, code


def _write_outputs_description(
    cfg: MonkeybizConfig, plan: ProcessingPlan, subject_cfgs: dict[str, MonkeybizConfig]
) -> None:
    """Write ``dataset_description.json``, ``.bidsignore`` and the configuration snapshot.

    ``AnatomicalSources`` of ``plan`` (with each surrogate subject's ``SurrogateAnatomy``)
    is merged into the existing description, with ``DatasetLinks``
    (``config.execution.dataset_links``); the snapshot goes to
    ``<work_dir>/<run_uuid>/config.toml``. ``Species``, ``Template`` and the species
    definitions also name the subjects waiting for a surrogate T1w (pass 3 processes
    them with their species), so the donor pool of pass 2 reads this study's template.
    """
    from monkeybiz import config
    from monkeybiz.utils.bids import subject_config, write_bidsignore, write_derivative_description

    log = config.loggers.cli
    deriv_dir = Path(config.execution.monkeybiz_dir)
    env = config.environment
    write_derivative_description(
        config.execution.bids_dir,
        deriv_dir,
        cfg,
        config.execution.dataset_links,
        tool_versions={
            "PETPrep": env.petprep_version,
            "Nipype": env.nipype_version,
            "ANTs": env.ants_version,
            "FreeSurfer": env.freesurfer_version,
            "FSL": env.fsl_version,
        },
        anatomical_sources=anatomical_sources(
            plan, config.execution.bids_dir, subject_cfgs, config.execution.monkeybiz_dir
        ),
        subject_cfgs=[*subject_cfgs.values(),
                      *(subject_config(cfg, s) for s in plan.surrogate_pending
                        if s.subject not in subject_cfgs)],
    )  # fmt: skip
    write_bidsignore(deriv_dir)
    config_file = Path(config.execution.work_dir) / config.execution.run_uuid / "config.toml"
    config.to_filename(config_file)
    log.log(25, "Configuration written to %s", config_file)


def _clean_directory(path: Path) -> None:
    for child in path.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


def main(argv: list[str] | None = None) -> int:
    """Run monkeybiz from the command line (the three passes of the module docstring).

    Args:
        argv: Arguments without the program name; ``sys.argv[1:]`` when None.

    Returns:
        The exit code: 0 on success, including runs where some sessions or surrogate
        targets are skipped; 1 when pass 1, a target's own preparation in pass 2 or
        pass 3 crashed; 2 for an invalid selection.
    """
    from monkeybiz import config
    from monkeybiz.cli.parser import parse_args, surrogate_selection
    from monkeybiz.utils.boilerplate import clear_citation

    opts = parse_args(argv)
    log = config.loggers.cli
    config.from_dict({}, init=("execution", "monkeybiz"))
    cfg = config.monkeybiz.layers

    if opts.analysis_level == "group":
        return _group(log)

    try:
        plan, subject_cfgs = plan_run(cfg)
    except ValueError as exc:
        print(f"monkeybiz: error: {exc}", file=sys.stderr)
        return 2
    config.execution.processing_groups = plan.processing_groups()

    if config.execution.dry_run:
        print(
            format_plan(
                plan,
                cfg,
                ct_init=config.workflow.ct_init,
                hmc_on=not config.workflow.hmc_off,
                atlases=config.workflow.seg,
                ref_regions=config.workflow.ref_mask_name,
                subject_cfgs=subject_cfgs,
                surrogate=surrogate_selection(config.workflow.surrogate_anat,
                                              config.workflow.surrogate_subjects),
                pool_line=pool_summary(plan, cfg) if plan.surrogate_pending else None,
            )
        )
        return 0

    if config.execution.reports_only:
        return _reports_only(plan, log)

    if not plan.with_anatomy and not plan.surrogate_pending:
        # Skipped sessions never fail the run, even when all of them are skipped (for
        # example one cluster job per participant on a subject without a T1w). Nothing
        # is written: no dataset_description.json, logs/ or config snapshot.
        if plan.skipped:
            log.log(
                25,
                "Nothing to process; every selected session is skipped: "
                + "; ".join(f"{e.label}: {e.reason}" for e in plan.skipped),
            )
        else:
            log.log(25, "Nothing to process: no session matches the selection.")
        return 0

    work_dir = Path(config.execution.work_dir)
    if opts.clean_workdir and work_dir.exists():
        log.info("Clearing previous monkeybiz working directory: %s", work_dir)
        _clean_directory(work_dir)
    config.from_dict({}, init=("nipype", "seeds"))

    Path(config.execution.log_dir).mkdir(parents=True, exist_ok=True)
    cfg, settings_file = cfg.write_settings(config.execution.log_dir)
    log.log(25, "Effective settings written to %s", settings_file)
    config.monkeybiz.layers = cfg
    config.monkeybiz.config_files = [f.to_dict() for f in cfg.config_files]
    subject_cfgs = subject_configs(plan, cfg)
    species_files = {c.species_file.sha256: c.species_file for c in subject_cfgs.values()}
    log.log(
        25,
        "Configuration: "
        + ", ".join(f"{f.layer} {f.name + ' ' if f.name else ''}{f.path} (sha256 "
                    f"{f.sha256[:12]})"
                    for f in [*species_files.values(),
                              *(f for f in cfg.config_files if f.layer != "species")])
        + (f"; overrides {cfg.overrides.to_dict()}" if len(cfg.overrides) else ""),
    )  # fmt: skip
    work_dir.mkdir(parents=True, exist_ok=True)
    _write_outputs_description(cfg, plan, subject_cfgs)
    clear_citation(config.execution.log_dir)  # each pass merges into this run's text

    # Pass 1: the subjects with a T1w (raw or a saved surrogate).
    code = _build_and_run(cfg, plan, log) if plan.with_anatomy else 0

    # Pass 2: a surrogate T1w for every waiting subject, in this process, one by one.
    if not plan.surrogate_pending:
        return code
    if config.execution.boilerplate_only:
        log.log(25, "--boilerplate-only: no surrogate T1w is generated for %s",
                ", ".join(f"sub-{s.subject}" for s in plan.surrogate_pending))  # fmt: skip
        return code
    # Pass 2 forks: under --stop-on-first-crash Nipype may re-raise before its pass-1
    # executor is shut down; collecting it now joins its threads before the fork.
    gc.collect()
    generated, pass2_code = generate_surrogates(cfg, plan, log)
    code = max(code, pass2_code)
    # The donor studies' DatasetLinks the new surrogate sidecars cite, before pass 3.
    _write_outputs_description(cfg, plan, subject_cfgs)
    if not generated:
        return code

    # Pass 3: the subjects with a new surrogate T1w, as an ordinary run of their own.
    try:
        plan3, subject_cfgs3 = plan_run(cfg, participant_labels=generated)
    except ValueError as exc:
        log.critical("Pass 3 (surrogate subjects) could not be planned: %s", exc)
        return 1
    config.execution.processing_groups = plan3.processing_groups()
    _write_outputs_description(cfg, plan3, subject_cfgs3)
    return max(code, _build_and_run(cfg, plan3, log))


def _group(log) -> int:
    """``group``: write ``group.tsv`` and ``group.html`` from the existing output folder.

    ``--level`` and every participant-selection flag are irrelevant here: the group
    report scans every ``sub-<label>`` already in the output directory, whether its run
    finished, crashed or is missing some sessions (each row says so; see
    :mod:`monkeybiz.reports.group`).
    """
    from monkeybiz import config
    from monkeybiz.reports.group import generate_group_report

    out = Path(config.execution.monkeybiz_dir)
    if not out.is_dir():
        log.error("group: output directory does not exist: %s", out)
        return 1
    tsv_path, html_path = generate_group_report(out)
    log.log(25, "Group report written to %s and %s", tsv_path, html_path)
    return 0


def _reports_only(plan: ProcessingPlan, log) -> int:
    """``--reports-only``: rebuild every selected subject's report from OUT and WORK.

    Nothing is run and nothing but ``sub-<label>/figures/`` and ``sub-<label>.html`` is
    written. Each report describes the subject's newest run (its log folder and
    configuration snapshot, :func:`monkeybiz.reports.core.find_run`); the figures are
    remade from the derivatives, so this also works for a crashed run (partial
    logs).
    """
    from monkeybiz import config
    from monkeybiz.reports.core import generate_reports

    out = Path(config.execution.monkeybiz_dir)
    labels = [s.subject for s in plan.with_anatomy]
    subjects = [s for s in labels if (out / f"sub-{s}").is_dir()]
    for missing in sorted(set(labels) - set(subjects)):
        log.warning("--reports-only: no output for sub-%s in %s", missing, out)
    if not subjects:
        log.error("--reports-only: no subject output found in %s", out)
        return 1
    failed = generate_reports(
        subjects, out, run_uuid=None, work_dir=config.execution.work_dir, rebuild=True
    )
    return 1 if failed else 0


def _write_reports(plan: ProcessingPlan, log) -> None:
    """Write every processed subject's ``sub-<label>.html`` for this run (never raises)."""
    from monkeybiz import config
    from monkeybiz.reports.core import generate_reports

    try:
        failed = generate_reports(
            [s.subject for s in plan.with_anatomy],
            Path(config.execution.monkeybiz_dir),
            run_uuid=config.execution.run_uuid,
            work_dir=config.execution.work_dir,
        )
    except Exception as exc:  # noqa: BLE001 - never hide the run's own outcome
        log.error("Report generation failed: %s", exc)
        return
    if failed:
        log.error("Report generation was not successful for: %s", ", ".join(failed))


def _build_and_run(cfg: MonkeybizConfig, plan: ProcessingPlan, log) -> int:
    from monkeybiz import config
    from monkeybiz.utils.boilerplate import write_citation
    from monkeybiz.workflows.base import init_monkeybiz_wf

    try:
        wf = init_monkeybiz_wf(cfg, plan)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        log.critical("monkeybiz workflow construction failed: %s", exc)
        return 1
    log.log(25, "monkeybiz workflow graph with %d nodes built", len(wf._get_all_nodes()))
    # Merged: pass 3 adds its subjects' paragraphs to pass 1's (cleared at the run start).
    citation = write_citation(wf, config.execution.log_dir, merge=True)
    if config.execution.boilerplate_only:
        log.log(25, "Boilerplate written to %s", citation)
        return 0
    if config.execution.write_graph:
        wf.write_graph(graph2use="colored", format="svg", simple_form=True)

    from monkeybiz.workflows.reports import clear_run_figures

    out = Path(config.execution.monkeybiz_dir)
    for sub in plan.with_anatomy:
        sessions = [e.session for e in plan.processed if e.subject == sub.subject]
        removed = clear_run_figures(out, sub.subject, sessions)
        if removed:
            log.info("sub-%s: %d figure(s) of an earlier run removed", sub.subject, len(removed))
    log.log(25, "monkeybiz started!")
    start = datetime.now().astimezone()
    try:
        graph = wf.run(**config.nipype.get_plugin())
    except Exception as exc:  # Nipype raises RuntimeError after running what it could
        crashes = crash_files(out, config.execution.run_uuid, start)
        # Only this pass's subjects: the passes of one run share its crash folders. The
        # subject is the first part under the output folder, never a parent folder's name.
        mine = {f"sub-{s.subject}" for s in plan.with_anatomy}
        crashes = [c for c in crashes
                   if c.parent.name == "logs" or c.relative_to(out).parts[0] in mine]  # fmt: skip
        log.critical("monkeybiz failed: %d crash file(s) written", len(crashes))
        log.debug("Nipype error: %s", exc)
        # The crash paths first: they must be printed even if writing the logs fails.
        for crash in crashes:
            print(f"Crash file: {crash}", file=sys.stderr)
        if not crashes:
            print(f"monkeybiz failed without a crash file: {exc}", file=sys.stderr)
        try:
            for path in write_partial_logs(wf, start, crashes):
                log.log(25, "Partial log written to %s", path)
        except Exception as log_exc:  # noqa: BLE001 - never hide the crash behind this
            log.error("Could not write the partial logs: %s", log_exc)
        _write_reports(plan, log)
        return 1
    for path in write_timings(graph, start):
        log.info("Stage timings written to %s", path)
    for path in refresh_session_logs(graph):
        log.info("Session log written to %s", path)
    _write_reports(plan, log)
    log.log(
        25,
        "monkeybiz finished successfully! Works derived from this run should include "
        "the boilerplate text found in %s.",
        citation,
    )
    return 0


def crash_files(output_dir: Path, run_uuid: str, run_start: datetime) -> list[Path]:
    """Crash files of this run only.

    ``sub-*/log/<run_uuid>/crash-*`` (the per-subject crash directories are run specific)
    and any ``logs/crash-*`` (Nipype's global crash directory) modified since
    ``run_start``.
    """
    found = sorted(output_dir.glob(f"sub-*/log/{run_uuid}/crash-*"))
    since = run_start.timestamp()
    found += sorted(
        p for p in (output_dir / "logs").glob("crash-*") if p.stat().st_mtime >= since
    )
    return found


def _runtimes(result) -> list:
    runtime = getattr(result, "runtime", None)
    if runtime is None:
        return []
    return list(runtime) if isinstance(runtime, list) else [runtime]


def stage_timings(entries, run_start: datetime) -> dict[str, dict]:
    """Aggregate ``(stage, result)`` pairs into per-stage timings.

    Per stage: ``wall_s`` (first start to last end of the nodes that ran in this run,
    so it includes the scheduler's idle time), ``node_s`` (sum of their durations),
    ``nodes``, ``cached`` (nodes whose result predates ``run_start``, reused from the
    working directory) and ``peak_mem_gb`` (the largest ``mem_peak_gb`` of a node that
    ran, as Nipype's ``--resource-monitor`` records it; null without the monitor).
    """
    stages: dict[str, dict] = {}
    for name, result in entries:
        stage = stages.setdefault(
            name, {"starts": [], "ends": [], "node_s": 0.0, "nodes": 0, "cached": 0, "mem": []}
        )
        stage["nodes"] += 1
        for rt in _runtimes(result):
            try:
                begin = datetime.fromisoformat(rt.startTime).astimezone()
                end = datetime.fromisoformat(rt.endTime).astimezone()
            except (AttributeError, TypeError, ValueError):
                continue
            if begin < run_start:
                stage["cached"] += 1
                continue
            stage["starts"].append(begin)
            stage["ends"].append(end)
            stage["node_s"] += float(getattr(rt, "duration", 0.0) or 0.0)
            mem = getattr(rt, "mem_peak_gb", None)
            if isinstance(mem, (int, float)):
                stage["mem"].append(float(mem))
    return {
        name: {
            "wall_s": round((max(s["ends"]) - min(s["starts"])).total_seconds(), 3)
            if s["starts"]
            else 0.0,
            "node_s": round(s["node_s"], 3),
            "nodes": s["nodes"],
            "cached": s["cached"],
            "peak_mem_gb": round(max(s["mem"]), 3) if s["mem"] else None,
        }
        for name, s in sorted(stages.items())
    }


def _stage_name(root: str, rest: list[str]) -> str:
    """``<root>.<child workflow>``, or ``<root>.nodes`` for a node directly in ``root``."""
    return f"{root}.{rest[0]}" if len(rest) > 1 else f"{root}.nodes"


def _write_timings_file(
    out_file: Path,
    stages: dict,
    run_start: datetime,
    crashes: list | None = None,
    partial: bool = False,
) -> Path:
    """Write ``timings.json``.

    Top-level keys: ``partial`` (bool: the session did not finish, after a crash),
    ``crash_files`` (the session's crash file paths), ``run_start`` (ISO 8601, timezone
    aware), ``run_wall_s`` (seconds from ``run_start`` to writing the file) and
    ``stages`` (``{"<root>.<child workflow>": {"wall_s", "node_s", "nodes", "cached",
    "peak_mem_gb"}}``,
    :func:`stage_timings`).

    Args:
        out_file: The file to write.
        stages: Per-stage timings.
        run_start: When the run started.
        crashes: The session's crash files (None or empty when it has none).
        partial: Whether the session did not finish.
    """
    import json

    out = {
        "partial": bool(partial),
        "crash_files": [str(c) for c in crashes or []],
        "run_start": run_start.isoformat(),
        "run_wall_s": round((datetime.now().astimezone() - run_start).total_seconds(), 3),
        "stages": stages,
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(out, indent=2) + "\n")
    return out_file


def write_timings(graph, run_start: datetime) -> list[Path]:
    """Write ``timings.json`` for every session, from the executed Nipype graph.

    Each session's ``log_<session>`` node carries the session's ``stage_roots`` (the
    anatomical workflow and the session's PET workflows) and the path of its
    ``warnings.json``. A stage is ``<root>.<child workflow>`` (``anat_wf.anat_preproc_wf``,
    ``pet_..._wf.hmc_wf``); nodes directly in a root (sinks, masks) form ``<root>.nodes``
    (see :func:`stage_timings`).

    Args:
        graph: The graph returned by ``Workflow.run``.
        run_start: When the run started, timezone aware (earlier results are cached).

    Returns:
        The files written.
    """
    nodes = list(graph.nodes())
    written = []
    for log_node in (n for n in nodes if n.name.startswith("log_")):
        roots = getattr(log_node.inputs, "stage_roots", None)
        out_file = getattr(log_node.inputs, "out_file", None)
        if not isinstance(roots, list) or not isinstance(out_file, str):
            continue
        prefix = log_node.fullname.rsplit(".", 1)[0]
        entries = []
        for node in nodes:
            root = next((r for r in roots if node.fullname.startswith(f"{prefix}.{r}.")), None)
            if root is None:
                continue
            try:
                result = node.result
            except Exception:  # noqa: BLE001 - a node without a readable result is not timed
                result = None
            rest = node.fullname[len(f"{prefix}.{root}.") :].split(".")
            entries.append((_stage_name(root, rest), result))
        stages = stage_timings(entries, run_start)
        timings = Path(out_file).with_name("timings.json")
        written.append(_write_timings_file(timings, stages, run_start))
    return written


def refresh_session_logs(graph) -> list[Path]:
    """Merge every session's ``warnings.json`` and ``qc.json`` again after a finished run.

    A session's log node waits for its stages, not for the report figures, so a figure
    that failed after it ran (a placeholder panel and its warning,
    :class:`~monkeybiz.interfaces.reports.FigureGuard`) would be missing from the log;
    this runs :func:`~monkeybiz.workflows.base.write_session_log` once more with the log
    node's own inputs.

    Returns:
        The ``warnings.json`` files written.
    """
    from monkeybiz.workflows.base import write_session_log

    written = []
    for node in (n for n in graph.nodes() if n.name.startswith("log_")):
        inputs = node.inputs
        roots, out_file = getattr(inputs, "stage_roots", None), getattr(inputs, "out_file", None)
        if not isinstance(roots, list) or not isinstance(out_file, str):
            continue
        out = write_session_log(notes=inputs.notes, out_file=out_file,
                                warnings_dir=inputs.warnings_dir, stage_roots=roots,
                                inputs_qc=_defined(inputs, "inputs_qc"))  # fmt: skip
        written.append(Path(out))
    return written


def _defined(inputs, name: str):
    """A Nipype node input's value, or None when it is not set (``Undefined``)."""
    from nipype.interfaces.base import isdefined

    value = getattr(inputs, name, None)
    return value if isdefined(value) else None


def _work_dir_results(subject_dir: Path, roots: list[str]):
    """``(stage, result)`` for every node result file under the session's workflows.

    Reads ``result_<node>.pklz`` in the working directory (``<work>/<top>/<subject>/
    <root>/.../<node>/``); MapNode iterations (``mapflow``) are counted with their
    MapNode.
    """
    from nipype.utils.filemanip import loadpkl

    for root in roots:
        base = subject_dir / root
        for path in sorted(base.rglob("result_*.pklz")):
            rel = path.relative_to(base).parts[:-1]
            if "mapflow" in rel:
                continue
            try:
                result = loadpkl(path)
            except Exception:  # noqa: BLE001 - an unreadable result is not timed
                result = None
            yield _stage_name(root, list(rel)), result


def crash_node(crash: Path) -> str | None:
    """The full node name in a text crash file (its ``Node: <fullname>`` line), or None."""
    try:
        with open(crash, errors="replace") as f:
            first = f.readline()
    except OSError:
        return None
    return first[len("Node: ") :].strip() if first.startswith("Node: ") else None


def session_crashes(crashes: list[Path], subject_wf: str, roots: list[str]) -> list[Path]:
    """The crash files of one session: nodes under one of its ``stage_roots``.

    A crash belongs to the session when its node is ``...<subject_wf>.<root>.<...>`` for a
    root of the session (the anatomical workflow is shared by the subject's sessions). A
    crash file without a readable ``Node:`` line (a ``pklz`` file) is kept when it is in
    the subject's crash directory, so it is never lost.
    """
    subject = subject_wf.removeprefix("sub_").removesuffix("_wf")
    out = []
    for crash in crashes:
        node = crash_node(crash)
        if node is None:
            if f"sub-{subject}" in Path(crash).parts:
                out.append(crash)
        elif any(f"{subject_wf}.{root}." in f".{node}" for root in roots):
            out.append(crash)
    return out


def write_partial_logs(wf, run_start: datetime, crashes: list[Path]) -> list[Path]:
    """After a crash, write every session's ``warnings.json``, ``qc.json`` and ``timings.json``.

    Uses what exists: the per-stage warnings and QC copies of the stages that finished
    (:func:`~monkeybiz.workflows.base.write_session_log`) and the node result files in
    the working directory. Each session lists only its own crash files
    (:func:`session_crashes`) and is ``"partial": true`` only when it has one that is not
    a report figure's (:func:`~monkeybiz.reports.core.is_figure_crash`) or its log node
    did not run in this run; a session that finished keeps ``"partial": false``.

    Returns:
        The files written.
    """
    from nipype.pipeline import engine as pe

    from monkeybiz.reports.core import is_figure_crash
    from monkeybiz.workflows.base import write_session_log

    written = []
    for subject in (n for n in wf._graph.nodes() if isinstance(n, pe.Workflow)):
        subject_dir = Path(wf.base_dir) / wf.name / subject.name
        for node in subject._graph.nodes():
            if isinstance(node, pe.Workflow) or not node.name.startswith("log_"):
                continue
            inputs = node.inputs
            own = [str(c) for c in session_crashes(crashes, subject.name, inputs.stage_roots)]
            result = subject_dir / node.name / f"result_{node.name}.pklz"
            finished = result.is_file() and result.stat().st_mtime >= run_start.timestamp()
            partial = any(not is_figure_crash(c) for c in own) or not finished
            out = write_session_log(
                notes=inputs.notes,
                out_file=inputs.out_file,
                warnings_dir=inputs.warnings_dir,
                stage_roots=inputs.stage_roots,
                partial=partial,
                crash_files=own,
                inputs_qc=_defined(inputs, "inputs_qc"),
            )
            stages = stage_timings(_work_dir_results(subject_dir, inputs.stage_roots), run_start)
            timings = Path(out).with_name("timings.json")
            written += [
                Path(out),
                Path(out).with_name("qc.json"),
                _write_timings_file(timings, stages, run_start, own, partial),
            ]
    return written


if __name__ == "__main__":
    sys.exit(main())
