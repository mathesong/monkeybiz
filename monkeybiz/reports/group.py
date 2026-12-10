"""The group-level report: ``<out>/group.tsv`` and ``<out>/group.html``.

``monkeybiz BIDS OUT group`` (``--level`` is irrelevant at this level) writes one row per
subject and session, built from the same per-session logs the subject report reads
(``log/qc.json``, ``warnings.json``, ``timings.json``, the confounds TSV): mean and
maximum FD, the fraction of the acquisition time above the FD threshold of the settings,
coregistration Dice, centroid displacement and brain-to-shell contrast (the check that
needs no CT; badged below the minimum of the settings), the CT mode used with the PET-to-CT header
residual (translation and rotation) and the CT skull-interior to T1w brain volume ratio,
the normalisation Dice with the template brain mask, the Jacobian extremes, the GM
fraction and segmentation method, the number of coverage-flagged regions and the names of
the flagged reference regions, the warnings (their number, and each one's stage and
message: an expandable cell in the HTML, the ``warnings`` column of the TSV, semicolon
separated) and whether the session crashed. It also has the T1w age at the PET
(``t1w_age_years``, badged above ``species.t1w_max_age_years``), the head drift with HMC
off (``motion_check_max_mm``, the largest brain-voxel displacement, and
``motion_check_max_deg``, badged above their limits), the largest reference TAC
roughness (``ref_tac_roughness_max``, badged above ``settings.late_frames.max_roughness``;
regions that failed their volume or coverage check are left out, "n/a (region failed)"
when no other has a value) and
the frames flagged by the frame-anomaly check (``frame_anomaly_frames``).
The ``species`` (the subject's species definition) and ``settings_sha256`` (the first 12
hex digits of the checksum of the run's effective settings, ``logs/settings-<sha>.json``)
columns show which rows were processed alike: rows of different tracers or injection
protocols processed with different ``--config`` files differ there.
The CT columns and the reference-region column make a swapped CT and a reference region
outside the PET field of view recognisable from this table alone.

Nothing here re-parses the logs: :func:`~monkeybiz.reports.core.collect_subject` and its
helpers do that; this module only reduces the result to one row per
subject/session/PET series.

A subject with several sessions gets one row each (the anatomical numbers, shared by
every session of a run, are read from that session's own merged QC, so a session that
crashed before the anatomical stage still shows what it has); a session with several PET
series (rare) gets one row per series. A subject or session with no recorded log at all
still gets a row, with a note, rather than silently vanishing from the table.

Default sort: rows with a crash or a warning first (the flagged tier), then by the
number of warnings (most first), then by the outlier score. Only the warning tier counts
(:func:`~monkeybiz.reports.core.warning_tier`): notes (the input and anatomical-reuse
notes, the empty-confound-column note, :data:`~monkeybiz.reports.core.NOTE_STAGES`)
are left out of the table, and advisories (the T1w age, the head drift with HMC off up
to ``settings.motion_check.warn_displacement_mm``, the reference TAC roughness) are
listed in the warnings cell and the ``warnings`` column but are not counted in
``n_warnings`` (``n_advisories`` counts them), do not colour the row and do not put it
in the flagged tier. The outlier score is the largest robust z-score (median and MAD,
the MAD floored per metric) across the numeric columns, so outliers surface first.
``outlier_on`` names the metric that gives the score. The ``outlier`` badge needs more:
a score above ``badge_threshold`` on a metric with at least ``min_values`` values (with
only a few clean sessions every animal would be an "outlier" on some metric with a tiny
MAD). The numbers are in ``monkeybiz/data/group_outliers.json``. The HTML is a single
self-contained page (inline CSS, a little sorting JavaScript, no external assets); every
row links to ``sub-<label>.html`` next to it.
"""

from __future__ import annotations

import csv
import html
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from monkeybiz.interfaces.reports import fd_summary
from monkeybiz.reports.core import (
    ROUGHNESS_FAILED,
    Series,
    SubjectLogs,
    _float,
    _frames,
    _pet_metadata,
    _stage_of,
    _tsv_rows,
    collect_subject,
    is_figure_crash,
    is_real_warning,
    motion_check_values,
    ref_region_failed,
    reference_coverage_keys,
    series_t1w_age,
    session_inputs,
    surrogate_sidecar,
    warning_tier,
)

#: Numeric columns considered for the outlier score (attribute name -> TSV/HTML label).
NUMERIC_FIELDS: list[tuple[str, str]] = [
    ("fd_mean_mm", "mean FD (mm)"),
    ("fd_max_mm", "max FD (mm)"),
    ("frac_time_above_fd", "time above FD threshold"),
    ("coreg_dice", "coreg Dice (CT skull interior vs T1w mask)"),
    ("centroid_displacement_mm", "centroid displacement, initial to final (mm)"),
    ("coreg_contrast", "coreg contrast (PET brain / shell)"),
    ("ct_residual_mm", "PET-to-CT header residual (mm)"),
    ("ct_residual_deg", "PET-to-CT header residual (degrees)"),
    ("ct_brain_ratio", "CT skull interior / T1w brain volume"),
    ("normalisation_dice", "normalisation Dice (template brain mask)"),
    ("jacobian_min", "Jacobian min"),
    ("jacobian_max", "Jacobian max"),
    ("gm_fraction", "GM fraction"),
    ("n_regions_below_coverage", "regions below coverage threshold"),
    ("motion_check_max_mm", "head drift with HMC off, largest brain displacement (mm)"),
    ("ref_tac_roughness_max", "largest reference TAC roughness"),
]

#: ``group.tsv`` column of a :data:`NUMERIC_FIELDS` attribute, where the two differ.
_TSV_NAME: dict[str, str] = {
    "frac_time_above_fd": "frac_time_above_fd_threshold",
    "coreg_dice": "coreg_dice_ct_skull_interior",
    "centroid_displacement_mm": "coreg_centroid_displacement_mm",
    "coreg_contrast": "coreg_contrast_ratio",
    "ct_residual_mm": "ct_header_residual_mm",
    "ct_residual_deg": "ct_header_residual_deg",
    "ct_brain_ratio": "ct_skull_to_t1w_brain_ratio",
    "normalisation_dice": "normalisation_dice_template_mask",
}

#: Badge threshold, minimum number of values and per-metric MAD floors of the outlier
#: score (module docstring).
OUTLIER_RULES: dict[str, Any] = json.loads(
    (Path(__file__).parent.parent / "data" / "group_outliers.json").read_text()
)


@dataclass
class GroupRow:
    """One row of the group table: a subject, session and (if any) PET series."""

    subject: str
    session: str | None
    series: str | None
    crashed: bool = False
    warnings: list[tuple[str, str]] = field(default_factory=list)  # (stage, message), real
    notes: list[str] = field(default_factory=list)
    fd_mean_mm: float | None = None
    fd_max_mm: float | None = None
    frac_time_above_fd: float | None = None
    coreg_dice: float | None = None
    centroid_displacement_mm: float | None = None
    coreg_contrast: float | None = None
    coreg_contrast_min: float | None = None
    ct_mode: str | None = None
    ct_residual_mm: float | None = None
    ct_residual_deg: float | None = None
    ct_brain_ratio: float | None = None
    ct_tolerance_mm: float | None = None
    ct_tolerance_deg: float | None = None
    ct_brain_ratio_range: list[float] | None = None
    normalisation_dice: float | None = None
    brain_mask_removed_frac: float | None = None
    jacobian_min: float | None = None
    jacobian_max: float | None = None
    gm_fraction: float | None = None
    segmentation_method: str | None = None
    n_regions_below_coverage: int | None = None
    ref_regions_below_coverage: list[str] | None = None
    t1w_age_years: float | None = None
    t1w_max_age_years: float | None = None
    motion_check_max_mm: float | None = None
    motion_check_max_deg: float | None = None
    motion_check_limits: tuple[float | None, float | None] | None = None
    motion_check_warn_mm: float | None = None
    ref_tac_roughness_max: float | None = None
    ref_tac_roughness_limit: float | None = None
    ref_tac_roughness_failed: list[str] = field(default_factory=list)
    frame_anomaly_frames: list[int] | None = None
    species: str | None = None
    settings_sha256: str | None = None  # first 12 hex digits
    surrogate: str | None = None  # "<donor> of <study>, scale s" for a surrogate T1w
    outlier_score: float = 0.0
    outlier_on: str | None = None  # the NUMERIC_FIELDS attribute giving outlier_score
    outlier: bool = False  # badged (module docstring)

    @property
    def n_warnings(self) -> int:
        """The number of warnings (notes and advisories are not counted)."""
        return sum(warning_tier(s, m) == "warning" for s, m in self.warnings)

    @property
    def n_advisories(self) -> int:
        """The number of advisories (shown, not counted as warnings)."""
        return sum(warning_tier(s, m) == "advisory" for s, m in self.warnings)

    @property
    def flagged(self) -> bool:
        """Whether this row sorts into the "surface first" group (a crash or a warning)."""
        return self.crashed or self.n_warnings > 0

    @property
    def report_href(self) -> str:
        """The subject report, relative to ``group.html`` (both at the output root)."""
        return f"sub-{self.subject}.html"

    @property
    def row_label(self) -> str:
        """``sub-<label>[ ses-<label>][ <series>]``, the row's name in the tables."""
        parts = [f"sub-{self.subject}"]
        if self.session:
            parts.append(f"ses-{self.session}")
        if self.series:
            parts.append(self.series)
        return " ".join(parts)


# ---------------------------------------------------------------------------------------
# Collecting one row per subject, session and PET series
# ---------------------------------------------------------------------------------------


def _frame_durations(logs: SubjectLogs, series: Series) -> list[float]:
    """Frame durations (seconds) of ``series``: the PET sidecar, else a TAC TSV's
    ``frame_start``/``frame_end`` (the sidecar is missing on some partial runs)."""
    meta = _pet_metadata(logs, series)
    _, durations = _frames(meta)
    if durations:
        return durations
    for tsv in sorted(series.pet_dir(logs.output_dir).glob(f"{series.prefix}_*tacs.tsv")):
        rows = _tsv_rows(tsv)
        if not rows or not {"frame_start", "frame_end"} <= rows[0].keys():
            continue
        out = []
        for r in rows:
            start, end = _float(r.get("frame_start")), _float(r.get("frame_end"))
            if start is None or end is None:
                return []
            out.append(end - start)
        return out
    return []


def _series_label(series: Series, subject: str, session: str | None) -> str:
    root = f"sub-{subject}" + (f"_ses-{session}" if session else "")
    if series.prefix.startswith(root + "_"):
        return series.prefix[len(root) + 1 :]
    return series.prefix


def _anat_fields(logs: SubjectLogs) -> dict[str, Any]:
    anat = _stage_of(logs, "anat_preproc_wf")
    seg = anat.get("segmentation") or {}
    jac = anat.get("jacobian") or {}
    tm = anat.get("template_mask") or {}
    bm = anat.get("brainmask") or {}
    return {
        "brain_mask_removed_frac": _float(bm.get("brain_mask_removed_frac")),
        "gm_fraction": _float(seg.get("gm_fraction")),
        "segmentation_method": seg.get("segmentation_method"),
        "jacobian_min": _float(jac.get("jacobian_min")),
        "jacobian_max": _float(jac.get("jacobian_max")),
        "normalisation_dice": _float(tm.get("template_mask_dice")),
    }, bool(anat)


def _fd_fields(logs: SubjectLogs, series: Series, notes: list[str]) -> dict[str, Any]:
    confounds = series.derivative(logs.output_dir, "desc-confounds_timeseries.tsv")
    if not confounds.is_file():
        notes.append("no confounds file (HMC/FD stage not reached, or --level below full)")
        return {"fd_mean_mm": None, "fd_max_mm": None, "frac_time_above_fd": None}
    threshold = logs.settings.get("fd_threshold_mm")
    durations = _frame_durations(logs, series)
    # fd_mean/fd_max do not depend on the threshold; 0.0 is a safe stand-in when unknown.
    st = fd_summary(str(confounds), durations, float(threshold) if threshold is not None else 0.0)
    frac_time_above = None
    if threshold is None:
        notes.append("FD threshold unknown (no configuration snapshot)")
    elif st["s_above"] is None:
        notes.append("frame durations unknown or not one per confounds row: fraction of "
                     "time above threshold not computed")
    else:
        total = sum(durations)
        frac_time_above = st["s_above"] / total if total else None
    return {"fd_mean_mm": st["fd_mean"], "fd_max_mm": st["fd_max"],
            "frac_time_above_fd": frac_time_above}  # fmt: skip


def _series_row(
    logs: SubjectLogs, session_label: str | None, series: Series | None,
    crashed: bool, warnings: list[tuple[str, str]], notes: list[str],
    anat_fields: dict[str, Any],
) -> GroupRow:  # fmt: skip
    row_notes = list(notes)
    if series is None:
        return GroupRow(subject=logs.subject, session=session_label, series=None,
                        crashed=crashed, warnings=list(warnings), notes=row_notes,
                        **anat_fields)  # fmt: skip

    fd_fields = _fd_fields(logs, series, row_notes)
    coreg = _stage_of(logs, "pet_coreg_wf", series)
    if not coreg:
        row_notes.append("no coregistration QC")
    ct = _stage_of(logs, "ct_coreg_wf", series)
    if not ct:
        row_notes.append("no CT stage (no CT, --no-ct-init, or ct.available false)")
    cov = _stage_of(logs, "atlases_to_pet_wf", series)
    n_flagged = ref_flagged = None
    if cov:
        cov = {k: v for k, v in cov.items() if isinstance(v, dict)}
        refs = reference_coverage_keys(logs, series, cov)
        # Atlases only; the reference regions have their own column.
        n_flagged = sum(int(v.get("n_flagged", 0) or 0) for k, v in cov.items()
                        if k not in refs)  # fmt: skip
        ref_flagged = [r for r in refs if isinstance(cov.get(r), dict)
                       and int(cov[r].get("n_flagged", 0) or 0) > 0]  # fmt: skip
    else:
        row_notes.append("no coverage QC (atlas stage not reached, or --level below resampling)")
    mc = _stage_of(logs, "motion_check_wf", series)
    anomaly = _stage_of(logs, "frame_anomaly", series)
    rough = {k: v for k, v in _stage_of(logs, "ref_tacs_wf", series).items()
             if isinstance(v, dict)}  # fmt: skip
    rough_failed = sorted(k for k, v in rough.items() if _float(v.get("roughness")) is not None
                          and ref_region_failed(logs, series, k))  # fmt: skip
    rough_values = [_float(v.get("roughness")) for k, v in rough.items() if k not in rough_failed]
    rough_values = [v for v in rough_values if v is not None]
    limits = [_float(v.get("max")) for v in rough.values() if _float(v.get("max")) is not None]

    return GroupRow(
        subject=logs.subject, session=session_label,
        series=_series_label(series, logs.subject, session_label),
        crashed=crashed, warnings=list(warnings), notes=row_notes,
        coreg_dice=_float(coreg.get("dice_ct_skull_interior_t1w_mask")) if coreg else None,
        centroid_displacement_mm=_float(coreg.get("initial_to_final_translation_mm"))
        if coreg else None,  # fmt: skip
        coreg_contrast=_float(coreg.get("contrast_ratio")) if coreg else None,
        coreg_contrast_min=_float(coreg.get("contrast_min")) if coreg else None,
        ct_mode=ct.get("mode_used") if ct else None,
        ct_residual_mm=_float(ct.get("header_residual_mm")) if ct else None,
        ct_residual_deg=_float(ct.get("header_residual_deg")) if ct else None,
        ct_brain_ratio=_float(coreg.get("ct_skull_to_t1w_brain_ratio")) if coreg else None,
        ct_tolerance_mm=_float(ct.get("tolerance_mm")) if ct else None,
        ct_tolerance_deg=_float(ct.get("tolerance_deg")) if ct else None,
        ct_brain_ratio_range=coreg.get("ct_skull_to_brain_volume_ratio") if coreg else None,
        n_regions_below_coverage=n_flagged,
        ref_regions_below_coverage=ref_flagged,
        t1w_age_years=series_t1w_age(logs, series),
        t1w_max_age_years=_float(session_inputs(logs, series).get("t1w_max_age_years")),
        motion_check_max_mm=motion_check_values(mc)[0] if mc else None,
        motion_check_max_deg=motion_check_values(mc)[1] if mc else None,
        motion_check_limits=motion_check_values(mc)[2:] if mc else None,
        motion_check_warn_mm=_float(mc.get("warn_threshold_mm")) if mc else None,
        ref_tac_roughness_max=max(rough_values) if rough_values else None,
        ref_tac_roughness_limit=limits[0] if limits else None,
        ref_tac_roughness_failed=rough_failed,
        frame_anomaly_frames=(list(anomaly.get("flagged_frames") or [])
                              if anomaly else None),  # fmt: skip
        **fd_fields, **anat_fields,
    )  # fmt: skip


def _subject_rows(logs: SubjectLogs) -> list[GroupRow]:
    if not logs.sessions:
        # No session ever wrote log/warnings.json; the run may still have crashed before
        # doing so (logs.crash_files() also scans the run's own log/<run_uuid>/crash-*).
        crashes = logs.crash_files()
        notes = ["no session log found (log/warnings.json missing)"]
        if crashes:
            notes.append(f"{len(crashes)} crash file(s): " + ", ".join(crashes))
        return [GroupRow(subject=logs.subject, session=None, series=None,
                         crashed=bool(crashes), notes=notes, **_config_fields(logs))]  # fmt: skip
    rows = []
    for session in logs.sessions:
        crash_files = session.warnings.get("crash_files") or []
        partial = bool(session.warnings.get("partial", False))
        real_warnings = [(str(w.get("stage", "?")), str(w.get("message", "")))
                         for w in session.warnings.get("warnings", [])
                         if is_real_warning(w.get("stage"), w.get("message", ""))]  # fmt: skip
        figure_crashes = [c for c in crash_files if is_figure_crash(c)]
        crash_files = [c for c in crash_files if c not in figure_crashes]
        notes = []
        if crash_files:
            notes.append(f"{len(crash_files)} crash file(s)")
        elif partial:
            notes.append("run did not finish (no crash file recorded)")
        if figure_crashes:  # a missing figure, not a crashed session
            notes.append(f"{len(figure_crashes)} report figure crash file(s)")
        anat_fields, has_anat = _anat_fields(logs)
        if not has_anat:
            notes.append("no anatomical QC recorded")
        series_list = [s for s in logs.series if s.session == session.session]
        crashed = bool(crash_files) or partial
        if not series_list:
            notes.append("no PET series in this session")
            rows.append(_series_row(logs, session.session, None, crashed,
                                    real_warnings, notes, anat_fields))  # fmt: skip
        else:
            for series in series_list:
                rows.append(_series_row(logs, session.session, series, crashed,
                                        real_warnings, notes, anat_fields))  # fmt: skip
    for row in rows:
        for key, value in _config_fields(logs).items():
            setattr(row, key, value)
    return rows


def _config_fields(logs: SubjectLogs) -> dict[str, str | None]:
    """``species`` and ``settings_sha256`` of the subject's run (its snapshot)."""
    species = (logs.get("monkeybiz", "layers", "species", "name")
               or next((f.get("name") for f in logs.get("monkeybiz", "config_files") or []
                        if f.get("layer") == "species"), None))  # fmt: skip
    sha = next((f.get("sha256") for f in logs.get("monkeybiz", "config_files") or []
                if f.get("layer") == "settings"), None)  # fmt: skip
    rec = surrogate_sidecar(logs).get("SurrogateAnatomy")
    donor = (rec or {}).get("Donor") or {}
    surrogate = (f"{donor.get('Subject')} of {donor.get('StudyPath')}, scale "
                 f"{float(rec.get('Scale')):.3f}" if rec and rec.get("Scale") is not None
                 else None)  # fmt: skip
    return {"species": species, "settings_sha256": sha[:12] if sha else None,
            "surrogate": surrogate}


def collect_group(output_dir: str | Path) -> list[GroupRow]:
    """One :class:`GroupRow` per subject, session and PET series found in ``output_dir``.

    Args:
        output_dir: The monkeybiz derivatives folder (``sub-<label>/`` subfolders).

    Returns:
        Unsorted rows (see :func:`sort_group_rows`).
    """
    output_dir = Path(output_dir)
    subjects = sorted(p.name.removeprefix("sub-") for p in output_dir.glob("sub-*")
                      if p.is_dir())  # fmt: skip
    rows: list[GroupRow] = []
    for subject in subjects:
        logs = collect_subject(output_dir, subject)
        rows.extend(_subject_rows(logs))
    return rows


# ---------------------------------------------------------------------------------------
# Outlier score and default sort
# ---------------------------------------------------------------------------------------


def _robust_z(values: list[float | None], mad_floor: float = 0.0) -> list[float | None]:
    """Robust z-scores ``|v - median| / (1.4826 * max(MAD, mad_floor))``; None for a
    missing value, 0.0 with fewer than two values or no spread."""
    present = [v for v in values if v is not None]
    if len(present) < 2:
        return [0.0 if v is not None else None for v in values]
    med = statistics.median(present)
    scale = 1.4826 * max(statistics.median(abs(v - med) for v in present), mad_floor)
    if scale == 0:
        return [0.0 if v is not None else None for v in values]
    return [abs(v - med) / scale if v is not None else None for v in values]


def sort_group_rows(rows: list[GroupRow]) -> list[GroupRow]:
    """Rows with a crash or a warning first, then by the number of warnings (advisories
    and notes not counted), then by the outlier score.

    Mutates each row's ``outlier_score`` (the largest robust z-score across
    :data:`NUMERIC_FIELDS` that the row has a value for, each metric's MAD floored by
    :data:`OUTLIER_RULES`; 0.0 with none), ``outlier_on`` (the metric giving it) and
    ``outlier`` (a score above the badge threshold on a metric with at least the minimum
    number of values), and returns the sorted list; ties break on subject, session and
    series so the order is deterministic.
    """
    floors = OUTLIER_RULES["mad_floor"]
    threshold = float(OUTLIER_RULES["badge_threshold"])
    min_values = int(OUTLIER_RULES["min_values"])
    for attr, _ in NUMERIC_FIELDS:
        values = [getattr(r, attr) for r in rows]
        enough = sum(v is not None for v in values) >= min_values
        z = _robust_z(values, float(floors.get(attr, 0.0)))
        for r, zi in zip(rows, z, strict=True):
            if zi is None:
                continue
            if zi > r.outlier_score:
                r.outlier_score, r.outlier_on = zi, attr
            if enough and zi > threshold:
                r.outlier = True
    return sorted(rows, key=lambda r: (
        0 if r.flagged else 1, -r.n_warnings, -r.outlier_score, r.subject, r.session or "",
        r.series or ""
    ))  # fmt: skip


def outlier_label(row: GroupRow) -> str | None:
    """The ``group.tsv`` column of the metric giving ``row.outlier_score`` (None: none)."""
    if row.outlier_on is None:
        return None
    return _TSV_NAME.get(row.outlier_on, row.outlier_on)


# ---------------------------------------------------------------------------------------
# group.tsv
# ---------------------------------------------------------------------------------------

_TSV_COLUMNS: list[tuple[str, str, Any]] = [
    ("subject", "subject", lambda r: f"sub-{r.subject}"),
    ("session", "session", lambda r: f"ses-{r.session}" if r.session else "n/a"),
    ("series", "series", lambda r: r.series or "n/a"),
    ("crashed", "crashed", lambda r: r.crashed),
    ("n_warnings", "number of warnings (advisories not counted)", lambda r: r.n_warnings),
    ("n_advisories", "number of advisories (T1w age, head drift, reference TAC roughness, "
     "CT skull clip)",
     lambda r: r.n_advisories),
    ("warnings", "the warnings and advisories, stage: message, semicolon separated",
     lambda r: _warnings_text(r) or "n/a"),
    ("fd_mean_mm", "mean FD (mm)", lambda r: r.fd_mean_mm),
    ("fd_max_mm", "max FD (mm)", lambda r: r.fd_max_mm),
    ("frac_time_above_fd_threshold", "fraction of time above FD threshold",
     lambda r: r.frac_time_above_fd),
    ("coreg_dice_ct_skull_interior", "coreg Dice (CT skull interior vs T1w mask)",
     lambda r: r.coreg_dice),
    ("coreg_centroid_displacement_mm", "coreg centroid displacement, initial to final (mm)",
     lambda r: r.centroid_displacement_mm),
    ("coreg_contrast_ratio", "coreg contrast: PET brain mean / 2-voxel shell mean",
     lambda r: r.coreg_contrast),
    ("ct_mode_used", "CT mode used", lambda r: r.ct_mode or "n/a"),
    ("ct_header_residual_mm", "PET-to-CT registration from the headers: translation (mm)",
     lambda r: r.ct_residual_mm),
    ("ct_header_residual_deg", "PET-to-CT registration from the headers: rotation (degrees)",
     lambda r: r.ct_residual_deg),
    ("ct_skull_to_t1w_brain_ratio", "CT skull-interior volume / T1w brain-mask volume",
     lambda r: r.ct_brain_ratio),
    ("normalisation_dice_template_mask", "normalisation Dice (template brain mask)",
     lambda r: r.normalisation_dice),
    ("brain_mask_removed_frac", "fraction of the warped template brain mask removed by "
     "the brain-mask refinement (tissue, CT skull clip)", lambda r: r.brain_mask_removed_frac),
    ("jacobian_min", "Jacobian min", lambda r: r.jacobian_min),
    ("jacobian_max", "Jacobian max", lambda r: r.jacobian_max),
    ("gm_fraction", "GM fraction", lambda r: r.gm_fraction),
    ("segmentation_method", "segmentation method", lambda r: r.segmentation_method or "n/a"),
    ("n_regions_below_coverage", "regions below coverage threshold",
     lambda r: r.n_regions_below_coverage),
    ("ref_regions_below_coverage", "reference regions below coverage threshold",
     lambda r: _names(r.ref_regions_below_coverage)),
    ("t1w_age_years", "years from the T1w to the PET acquisition", lambda r: r.t1w_age_years),
    ("motion_check_max_mm", "head drift (HMC off): largest brain-voxel displacement (mm)",
     lambda r: r.motion_check_max_mm),
    ("motion_check_max_deg", "head drift (HMC off): largest rotation (degrees)",
     lambda r: r.motion_check_max_deg),
    ("ref_tac_roughness_max", "largest reference TAC roughness",
     lambda r: r.ref_tac_roughness_max),
    ("frame_anomaly_frames", "late frames whose whole-brain mean jumps (1-based)",
     lambda r: _frames_cell(r.frame_anomaly_frames)),
    ("species", "species definition", lambda r: r.species or "n/a"),
    ("settings_sha256", "effective settings checksum (first 12 hex digits)",
     lambda r: r.settings_sha256 or "n/a"),
    ("surrogate", "surrogate T1w: donor, its study and the scale", lambda r: r.surrogate or "n/a"),
    ("outlier_score", "outlier score (largest robust z-score)",
     lambda r: round(r.outlier_score, 3)),
    ("outlier_on", "the column giving the outlier score", lambda r: outlier_label(r)),
    ("outlier", "outlier badge (score above the badge threshold, enough values)",
     lambda r: r.outlier),
    ("notes", "notes", lambda r: "; ".join(r.notes) or "n/a"),
    ("report", "report", lambda r: r.report_href),
]  # fmt: skip


def _warnings_text(row: GroupRow) -> str:
    """The row's warnings as ``stage: message; stage: message`` (empty if none)."""
    return "; ".join(f"{stage}: {message}" for stage, message in row.warnings)


def _names(names: list[str] | None) -> str | None:
    """A list of region names as one cell: comma separated, "none" if empty, None if unknown."""
    if names is None:
        return None
    return ",".join(names) if names else "none"


def _cell(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def write_group_tsv(rows: list[GroupRow], path: str | Path) -> Path:
    """Write ``group.tsv``: one row per :class:`GroupRow`, in the order given."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow([name for name, _, _ in _TSV_COLUMNS])
        for r in rows:
            writer.writerow([_cell(fn(r)) for _, _, fn in _TSV_COLUMNS])
    return path


# ---------------------------------------------------------------------------------------
# group.html
# ---------------------------------------------------------------------------------------

_CSS = """
:root { color-scheme: light; }
body { font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; margin: 2rem;
       color: #1a1a1a; background: #fff; }
h1 { font-size: 1.4rem; margin-bottom: 0.2rem; }
.subtitle { color: #555; margin-top: 0; margin-bottom: 1rem; font-size: 0.9rem; }
table { border-collapse: collapse; width: 100%; font-size: 0.85rem; }
caption { caption-side: bottom; text-align: left; color: #555; font-size: 0.8rem;
          padding-top: 0.5rem; }
thead th { position: sticky; top: 0; background: #2a3f5f; color: #fff; text-align: left;
           padding: 0.4rem 0.6rem; cursor: pointer; user-select: none; white-space: nowrap; }
thead th:hover { background: #3a527a; }
thead th.sorted-asc::after { content: " \\25B2"; }
thead th.sorted-desc::after { content: " \\25BC"; }
tbody td { padding: 0.35rem 0.6rem; border-bottom: 1px solid #e2e2e2; white-space: nowrap; }
tbody td.notes { white-space: normal; color: #555; font-size: 0.8rem; max-width: 22rem; }
tbody td.warnings { white-space: normal; font-size: 0.8rem; min-width: 12rem;
                    max-width: 32rem; }
td.warnings summary { cursor: pointer; white-space: nowrap; }
td.warnings ul { margin: 0.3rem 0 0 0; padding-left: 1.1rem; }
td.warnings code { font-size: 0.75rem; color: #7a4d00; }
tbody tr:nth-child(even) { background: #f7f8fa; }
tbody tr.row-crashed { background: #fbdada; }
tbody tr.row-warning { background: #fdf3d0; }
tbody tr:hover { outline: 2px solid #2a3f5f; outline-offset: -2px; }
a { color: #1a5fb4; }
.badge { display: inline-block; padding: 0.05rem 0.4rem; border-radius: 0.7rem;
         font-size: 0.75rem; font-weight: 600; }
.badge-crashed { background: #c01c28; color: #fff; }
.badge-warning { background: #e5a50a; color: #1a1a1a; }
.badge-ok { background: #26a269; color: #fff; }
.badge-outside { background: #c64600; color: #fff; }
.badge-outlier { background: #613583; color: #fff; }
"""

_JS = """
document.querySelectorAll("table.group-table thead th[data-col]").forEach(function (th) {
  th.addEventListener("click", function () {
    var table = th.closest("table");
    var tbody = table.querySelector("tbody");
    var rows = Array.prototype.slice.call(tbody.querySelectorAll("tr"));
    var col = Number(th.getAttribute("data-col"));
    var asc = th.getAttribute("data-asc") !== "true";
    table.querySelectorAll("thead th").forEach(function (h) {
      h.removeAttribute("data-asc");
      h.classList.remove("sorted-asc", "sorted-desc");
    });
    th.setAttribute("data-asc", String(asc));
    th.classList.add(asc ? "sorted-asc" : "sorted-desc");
    rows.sort(function (a, b) {
      var av = a.children[col].getAttribute("data-value") || "";
      var bv = b.children[col].getAttribute("data-value") || "";
      var an = parseFloat(av), bn = parseFloat(bv);
      var cmp = (!isNaN(an) && !isNaN(bn)) ? an - bn : av.localeCompare(bv);
      return asc ? cmp : -cmp;
    });
    rows.forEach(function (r) { tbody.appendChild(r); });
  });
});
"""


def _e(value: Any) -> str:
    return html.escape(str(value))


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return _e(value)


def _sort_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def _outside(text: str, title: str) -> str:
    """A cell value outside the range recorded in the QC (the "outside" badge)."""
    return f'<span class="badge badge-outside" title="{_e(title)}">{text}</span>'


def _residual(row: GroupRow) -> str:
    if row.ct_residual_mm is None:
        return "n/a"
    text = f"{row.ct_residual_mm:.3g} mm, {_fmt(row.ct_residual_deg)} deg"
    tol_mm, tol_deg = row.ct_tolerance_mm, row.ct_tolerance_deg
    if (tol_mm is not None and row.ct_residual_mm > tol_mm) or (
        tol_deg is not None and row.ct_residual_deg is not None and row.ct_residual_deg > tol_deg
    ):
        return _outside(text, f"tolerance {_fmt(tol_mm)} mm, {_fmt(tol_deg)} deg")
    return text


def _ratio(row: GroupRow) -> str:
    text = _fmt(row.ct_brain_ratio)
    rng = row.ct_brain_ratio_range
    if row.ct_brain_ratio is None or not rng or len(rng) < 2:
        return text
    lo, hi = float(rng[0]), float(rng[1])
    if not lo <= row.ct_brain_ratio <= hi:
        return _outside(text, f"species range [{lo:g}, {hi:g}]")
    return text


def _contrast(row: GroupRow) -> str:
    text = _fmt(row.coreg_contrast)
    lo = row.coreg_contrast_min
    if row.coreg_contrast is not None and lo is not None and row.coreg_contrast < lo:
        return _outside(text, f"below the minimum {lo:g} (coreg_contrast_min)")
    return text


def _flagged_refs(row: GroupRow) -> str:
    names = _names(row.ref_regions_below_coverage)
    if names is None or names == "none":
        return names or "n/a"
    return _outside(_e(names), "below the reference-region coverage rule of the settings")


def _t1w_age(row: GroupRow) -> str:
    if row.t1w_age_years is None:
        return "n/a"
    text = f"{row.t1w_age_years:.1f}"
    lim = row.t1w_max_age_years
    if lim is not None and abs(row.t1w_age_years) > lim:
        return _outside(text, f"above species.t1w_max_age_years {lim:g}")
    return text


def _motion_check(row: GroupRow) -> str:
    if row.motion_check_max_mm is None:
        return "n/a"
    text = f"{row.motion_check_max_mm:.3g} mm, {_fmt(row.motion_check_max_deg)} deg"
    lim_mm, lim_deg = row.motion_check_limits or (None, None)
    warn_mm = row.motion_check_warn_mm
    if warn_mm is not None and row.motion_check_max_mm > warn_mm:
        return _outside(text, f"above settings.motion_check.warn_displacement_mm "
                        f"({_fmt(warn_mm)} mm): a counted warning")  # fmt: skip
    if (lim_mm is not None and row.motion_check_max_mm > lim_mm) or (
        lim_deg is not None and row.motion_check_max_deg is not None
        and row.motion_check_max_deg > lim_deg
    ):
        return _outside(text, f"limits {_fmt(lim_mm)} mm, {_fmt(lim_deg)} deg")
    return text


def _frames_cell(frames: list[int] | None) -> str | None:
    """Flagged frames as one cell: comma separated, "none" if empty, None if unknown."""
    if frames is None:
        return None
    return ",".join(str(f) for f in frames) if frames else "none"


def _frame_anomaly(row: GroupRow) -> str:
    text = _frames_cell(row.frame_anomaly_frames)
    if text is None or text == "none":
        return text or "n/a"
    return _outside(_e(text), "above settings.late_frames.max_step_frac")


def _roughness(row: GroupRow) -> str:
    if row.ref_tac_roughness_max is None and row.ref_tac_roughness_failed:
        return ROUGHNESS_FAILED
    text = _fmt(row.ref_tac_roughness_max)
    lim = row.ref_tac_roughness_limit
    if row.ref_tac_roughness_max is not None and lim is not None and (
        row.ref_tac_roughness_max > lim
    ):
        return _outside(text, f"above settings.late_frames.max_roughness {lim:g} "
                        "(an advisory)")  # fmt: skip
    return text


def _outlier(row: GroupRow) -> str:
    """The outlier score, the metric giving it and, when badged, the ``outlier`` badge."""
    if row.outlier_on is None:
        return _fmt(row.outlier_score)
    text = f"{_fmt(row.outlier_score)} ({_e(outlier_label(row))})"
    if row.outlier:
        return (f'<span class="badge badge-outlier" title="robust z-score above '
                f'{float(OUTLIER_RULES["badge_threshold"]):g}">outlier</span> {text}')
    return text


def _warnings_cell(row: GroupRow) -> str:
    """The row's warnings in an expandable cell: the count, then stage and message."""
    if not row.warnings:
        return "0"
    items = "".join(
        f"<li><code>{_e(stage)}</code> "
        + ("<em>(advisory)</em> " if warning_tier(stage, message) == "advisory" else "")
        + f"{_e(message)}</li>"
        for stage, message in row.warnings
    )
    summary = f"{row.n_warnings} warning(s)"
    if row.n_advisories:
        summary += f", {row.n_advisories} advisory"
    return f"<details><summary>{summary}</summary><ul>{items}</ul></details>"


def _status_badge(row: GroupRow) -> str:
    if row.crashed:
        return '<span class="badge badge-crashed">crashed</span>'
    if row.n_warnings > 0:
        return f'<span class="badge badge-warning">{row.n_warnings} warning(s)</span>'
    return '<span class="badge badge-ok">ok</span>'


_HTML_COLUMNS: list[tuple[str, Any, Any]] = [
    ("subject", lambda r: f"sub-{r.subject}", lambda r: r.subject),
    ("session", lambda r: f"ses-{r.session}" if r.session else "-", lambda r: r.session or ""),
    ("series", lambda r: r.series or "-", lambda r: r.series or ""),
    ("status", _status_badge, lambda r: 1 if r.crashed else (0.5 if r.n_warnings else 0)),
    ("outlier score", lambda r: _outlier(r), lambda r: r.outlier_score),
    ("mean FD (mm)", lambda r: _fmt(r.fd_mean_mm), lambda r: r.fd_mean_mm),
    ("max FD (mm)", lambda r: _fmt(r.fd_max_mm), lambda r: r.fd_max_mm),
    ("time above FD thr.", lambda r: _fmt(r.frac_time_above_fd), lambda r: r.frac_time_above_fd),
    ("coreg Dice", lambda r: _fmt(r.coreg_dice), lambda r: r.coreg_dice),
    ("centroid disp. (mm)", lambda r: _fmt(r.centroid_displacement_mm),
     lambda r: r.centroid_displacement_mm),
    ("coreg contrast", _contrast, lambda r: r.coreg_contrast),
    ("CT mode", lambda r: r.ct_mode or "n/a", lambda r: r.ct_mode or ""),
    ("CT header residual", lambda r: _residual(r), lambda r: r.ct_residual_mm),
    ("CT/brain volume", lambda r: _ratio(r), lambda r: r.ct_brain_ratio),
    ("norm. Dice", lambda r: _fmt(r.normalisation_dice), lambda r: r.normalisation_dice),
    ("brain mask removed", lambda r: _fmt(r.brain_mask_removed_frac),
     lambda r: r.brain_mask_removed_frac),
    ("Jacobian min", lambda r: _fmt(r.jacobian_min), lambda r: r.jacobian_min),
    ("Jacobian max", lambda r: _fmt(r.jacobian_max), lambda r: r.jacobian_max),
    ("GM fraction", lambda r: _fmt(r.gm_fraction), lambda r: r.gm_fraction),
    ("segmentation", lambda r: r.segmentation_method or "n/a",
     lambda r: r.segmentation_method or ""),
    ("regions below coverage", lambda r: _fmt(r.n_regions_below_coverage),
     lambda r: r.n_regions_below_coverage),
    ("reference regions below coverage", lambda r: _flagged_refs(r),
     lambda r: _names(r.ref_regions_below_coverage) or ""),
    ("T1w age (years)", _t1w_age, lambda r: r.t1w_age_years),
    ("motion check (HMC off)", _motion_check, lambda r: r.motion_check_max_mm),
    ("ref. TAC roughness (max)", _roughness, lambda r: r.ref_tac_roughness_max),
    ("frame anomaly", _frame_anomaly, lambda r: _frames_cell(r.frame_anomaly_frames) or ""),
    ("species", lambda r: _e(r.species or "n/a"), lambda r: r.species or ""),
    ("settings", lambda r: _e(r.settings_sha256 or "n/a"), lambda r: r.settings_sha256 or ""),
    ("surrogate T1w", lambda r: _e(r.surrogate or "n/a"), lambda r: r.surrogate or ""),
    ("warnings", _warnings_cell, lambda r: r.n_warnings),
    ("report", lambda r: f'<a href="{_e(r.report_href)}">{_e(r.report_href)}</a>',
     lambda r: r.report_href),
]  # fmt: skip


_CELL_CLASS = {"warnings": ' class="warnings"'}


def render_group_html(rows: list[GroupRow], output_dir: str | Path) -> str:
    """Render ``group.html``: a sortable table, one row per :class:`GroupRow`.

    Args:
        rows: Sorted rows (:func:`sort_group_rows`); rendered in the order given.
        output_dir: The monkeybiz derivatives folder (only used to count subjects).
    """
    n_subjects = len({r.subject for r in rows})
    n_crashed = sum(1 for r in rows if r.crashed)
    n_warned = sum(1 for r in rows if r.n_warnings and not r.crashed)
    n_outliers = sum(1 for r in rows if r.outlier)
    threshold = float(OUTLIER_RULES["badge_threshold"])
    min_values = int(OUTLIER_RULES["min_values"])

    head_cells = "".join(
        f'<th data-col="{i}">{_e(name)}</th>' for i, (name, _, _) in enumerate(_HTML_COLUMNS)
    ) + f'<th data-col="{len(_HTML_COLUMNS)}">notes</th>'  # fmt: skip

    body_rows = []
    for r in rows:
        cls = "row-crashed" if r.crashed else ("row-warning" if r.n_warnings else "")
        cells = "".join(
            f'<td{_CELL_CLASS.get(name, "")} data-value="{_e(_sort_value(sort_fn(r)))}">'
            f"{display_fn(r)}</td>"
            for name, display_fn, sort_fn in _HTML_COLUMNS
        )
        notes = "; ".join(r.notes) or "n/a"
        cells += f'<td class="notes">{_e(notes)}</td>'
        body_rows.append(f'<tr class="{cls}">{cells}</tr>')

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>monkeybiz group report</title>
<style>{_CSS}</style>
</head>
<body>
<h1>monkeybiz group report</h1>
<p class="subtitle">{_e(Path(output_dir).absolute())}: {n_subjects} subject(s),
{len(rows)} row(s), {n_crashed} crashed, {n_warned} with warnings (no crash),
{n_outliers} outlier(s). Sorted with crashed and warned rows first, then by the number
of warnings, then by the outlier score (the largest robust z-score across the numeric
columns, the column giving it in brackets); the outlier badge needs a score above
{threshold:g} on a column with at least {min_values} values. Advisories (the T1w age,
the head drift with HMC off, the reference TAC roughness) are listed in the warnings cell
but not counted. Click a column heading to sort.</p>
<table class="group-table">
<thead><tr>{head_cells}</tr></thead>
<tbody>
{"".join(body_rows)}
</tbody>
<caption>A blank cell (n/a) means the value was not recorded: the stage did not run,
crashed before writing it, or the run predates this configuration. See the notes column
and the linked subject report for why.</caption>
</table>
<script>{_JS}</script>
</body>
</html>
"""  # fmt: skip


# ---------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------


def generate_group_report(output_dir: str | Path) -> tuple[Path, Path]:
    """Write ``<output_dir>/group.tsv`` and ``<output_dir>/group.html``.

    Args:
        output_dir: The monkeybiz derivatives folder.

    Returns:
        ``(tsv_path, html_path)``.
    """
    output_dir = Path(output_dir)
    rows = sort_group_rows(collect_group(output_dir))
    tsv_path = write_group_tsv(rows, output_dir / "group.tsv")
    html_path = output_dir / "group.html"
    html_path.write_text(render_group_html(rows, output_dir))
    return tsv_path, html_path
