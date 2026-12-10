"""The subject report ``<out>/sub-<label>.html``: reportlets and assembly.

:func:`generate_reports` is PETPrep's ``petprep.reports.core.generate_reports`` for
monkeybiz: nireports' ``Report`` with this package's ``reports/config.yaml`` (sections
Summary, Surrogate anatomy (only for a subject whose T1w is a surrogate), Anatomical,
Head motion (only for a series whose HMC ran), Coregistration,
Atlases in PET space, Time-activity curves, Diagnostics, Methods, Errors), reading the
reportlets of ``<out>/sub-<label>/figures/``. The command line calls it after every
participant run, whether the run finished or crashed, and ``--reports-only`` calls it on
its own.

Reportlets (:data:`REPORTLETS`, the one list of names; the report config queries
exactly these):

* image figures (SVG) are made during the run by the per-stage report workflows of
  :mod:`monkeybiz.workflows.reports` from the stage outputs;
  :func:`rebuild_figures` makes the same figures from the derivatives
  (``--reports-only``);
* text reportlets (HTML) are written here at assembly time, from the session logs
  (``log/qc.json``, ``log/warnings.json``, ``log/timings.json``, written after the
  workflow ran), the configuration snapshot of the run (``<work>/<run_uuid>/config.toml``,
  or its copy ``sub-<label>/log/<run_uuid>/monkeybiz.toml``) and the TSV derivatives
  (confounds, coverage, morphometry): the summary with every warning, the anatomical and
  per-series QC tables, and the diagnostics (per-stage wall time, environment, crash
  files, paths and the effective configuration). They are always rewritten, so a report
  regenerated after a crash shows the partial logs.

Which run. A subject's log folders are ``sub-<label>/log/<run_uuid>/``; the report
describes the run given (the current one) or, without one, the newest folder that holds
a configuration snapshot. The Errors section lists that folder's crash files, in
PETPrep's format. A session whose ``timings.json`` ``run_start`` belongs to another run
(a session not processed by the described run keeps its earlier logs) is named in the
Summary with the run it comes from (:func:`run_of_session`).

Nothing here fails the report for one bad input: a text reportlet that raises is
replaced by an alert with the error (:func:`write_text_reportlets`), a figure that cannot
be rebuilt by a placeholder panel (:func:`rebuild_figures`), and a crash of a report
figure node alone does not make the run "did not finish" (:func:`is_figure_crash`).
"""

from __future__ import annotations

import html
import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("monkeybiz.reports")

REPORT_SPEC = Path(__file__).with_name("config.yaml")

#: Every reportlet of the report: name -> (entities, kind). ``kind`` is ``anat`` (one per
#: subject, no session) or ``pet`` (one per PET series); ``made`` says who writes it:
#: ``workflow`` (an SVG of a report workflow, rebuilt by --reports-only), ``assembly``
#: (HTML written by this module), ``surrogate`` (an SVG written with the surrogate T1w by
#: :func:`~monkeybiz.workflows.anat.surrogate_write.write_surrogate`, never rebuilt).
#: There is no carpet plot and no confound-correlation figure.
REPORTLETS: dict[str, dict[str, Any]] = {
    "summary": {"entities": {"desc": "summary", "suffix": "T1w"}, "kind": "anat",
                "ext": ".html", "made": "assembly"},
    "surrogatect": {"entities": {"desc": "surrogatect", "suffix": "T1w"}, "kind": "anat",
                    "ext": ".svg", "made": "surrogate"},
    "surrogate": {"entities": {"desc": "surrogate", "suffix": "T1w"}, "kind": "anat",
                  "ext": ".html", "made": "assembly"},
    "surrogatepet": {"entities": {"desc": "surrogatepet", "suffix": "pet"}, "kind": "pet",
                     "ext": ".svg", "made": "workflow"},
    "anatqc": {"entities": {"desc": "anatqc", "suffix": "T1w"}, "kind": "anat",
               "ext": ".html", "made": "assembly"},
    "brainmask": {"entities": {"desc": "brain", "suffix": "mask"}, "kind": "anat",
                  "ext": ".svg", "made": "workflow"},
    "brainmasksummary": {"entities": {"desc": "brainmasksummary", "suffix": "T1w"},
                         "kind": "anat", "ext": ".html", "made": "assembly"},
    "vertex": {"entities": {"desc": "vertex", "suffix": "T1w"}, "kind": "anat",
               "ext": ".svg", "made": "workflow"},
    "searchstart": {"entities": {"desc": "searchstart", "suffix": "T1w"}, "kind": "anat",
                    "ext": ".svg", "made": "workflow"},
    "segmentation": {"entities": {"desc": "segmentation", "suffix": "T1w"}, "kind": "anat",
                     "ext": ".html", "made": "assembly"},
    "dseg": {"entities": {"suffix": "dseg"}, "kind": "anat", "ext": ".svg",
             "made": "workflow"},
    "normalisation": {"entities": {"space": "<template>", "suffix": "T1w"}, "kind": "anat",
                      "ext": ".svg", "made": "workflow"},
    "hmcsummary": {"entities": {"desc": "hmcsummary", "suffix": "pet"}, "kind": "pet",
                   "ext": ".html", "made": "assembly"},
    "hmc": {"entities": {"desc": "hmc", "suffix": "pet"}, "kind": "pet", "ext": ".svg",
            "made": "workflow"},
    "motion": {"entities": {"desc": "motion", "suffix": "pet"}, "kind": "pet",
               "ext": ".svg", "made": "workflow"},
    "coregsummary": {"entities": {"desc": "coregsummary", "suffix": "pet"}, "kind": "pet",
                     "ext": ".html", "made": "assembly"},
    "coreg": {"entities": {"desc": "coreg", "suffix": "pet"}, "kind": "pet", "ext": ".svg",
              "made": "workflow"},
    "ct": {"entities": {"desc": "ct", "suffix": "pet"}, "kind": "pet", "ext": ".svg",
           "made": "workflow"},
    "coverage": {"entities": {"desc": "coverage", "suffix": "pet"}, "kind": "pet",
                 "ext": ".html", "made": "assembly"},
    "atlasrois": {"entities": {"desc": "atlasrois", "suffix": "pet"}, "kind": "pet",
                  "ext": ".svg", "made": "workflow", "per_atlas": True},
    "ref": {"entities": {"desc": "ref", "suffix": "pet"}, "kind": "pet", "ext": ".svg",
            "made": "workflow"},
    "refregions": {"entities": {"desc": "refregions", "suffix": "pet"}, "kind": "pet",
                   "ext": ".html", "made": "assembly"},
    "brainmean": {"entities": {"desc": "brainmean", "suffix": "pet"}, "kind": "pet",
                  "ext": ".html", "made": "assembly"},
    "tacs": {"entities": {"desc": "tacs", "suffix": "pet"}, "kind": "pet", "ext": ".svg",
             "made": "workflow", "per_atlas": True},
    "diagnostics": {"entities": {"desc": "diagnostics", "suffix": "T1w"}, "kind": "anat",
                    "ext": ".html", "made": "assembly"},
}  # fmt: skip


def reportlet_entities(name: str, template: str | None = None, **extra: str) -> dict:
    """The sink entities of reportlet ``name`` (``datatype="figures"`` included).

    ``template`` fills the normalisation figure's ``space``; ``extra`` adds entities
    (``seg=<atlas>`` for the per-atlas figures).
    """
    ents = dict(REPORTLETS[name]["entities"])
    if ents.get("space") == "<template>":
        ents["space"] = template
    return {"datatype": "figures", **ents, **extra}


def figure_relpath(like: str, name: str, template: str | None = None, **extra: str) -> str:
    """Path (relative to the output directory) of reportlet ``name`` of a source file.

    ``like`` is any path ending in a BIDS file name of the source (the raw PET series
    or T1w, or a fake ``sub-<s>/[ses-<x>/]pet/<prefix>_pet.nii.gz``); the name is built
    exactly as the report workflows' sinks build it
    (:func:`~monkeybiz.interfaces.bids.derivative_relpath`).
    """
    from monkeybiz.interfaces.bids import derivative_relpath

    spec = REPORTLETS[name]
    dismiss = ("session",) if spec["kind"] == "anat" else ()
    return derivative_relpath(like, spec["ext"], dismiss,
                              **reportlet_entities(name, template, **extra))  # fmt: skip


# ---------------------------------------------------------------------------------------
# Collecting a subject's logs
# ---------------------------------------------------------------------------------------


@dataclass
class Series:
    """One PET series of the subject, found from its derivatives or its logs."""

    prefix: str  # sub-<s>_ses-<x>_trc-<t>... (the raw PET name without _pet.nii.gz)
    session: str | None
    workflow: str  # pet_<entities>_wf, the qc.json / timings.json stage root

    @property
    def like(self) -> str:
        """The raw PET path relative to the dataset root, for derivative naming."""
        ses = f"ses-{self.session}/" if self.session else ""
        return f"{self.prefix.split('_')[0]}/{ses}pet/{self.prefix}_pet.nii.gz"

    def pet_dir(self, output_dir: Path) -> Path:
        """The series' ``pet/`` folder in the output directory."""
        path = output_dir / self.prefix.split("_")[0]
        return (path / f"ses-{self.session}" if self.session else path) / "pet"

    def derivative(self, output_dir: Path, rest: str) -> Path:
        """The derivative ``<prefix>_<rest>`` of this series (``rest``: entities and suffix)."""
        return self.pet_dir(output_dir) / f"{self.prefix}_{rest}"


@dataclass
class SessionLog:
    """A session's ``log/`` folder: ``qc.json``, ``warnings.json``, ``timings.json``."""

    session: str | None
    log_dir: Path
    qc: dict = field(default_factory=dict)
    warnings: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)


@dataclass
class SubjectLogs:
    """Everything the report reads about one subject."""

    subject: str
    output_dir: Path
    run_uuid: str | None
    snapshot: dict
    snapshot_path: Path | None
    snapshot_copies: list[Path]
    sessions: list[SessionLog]
    series: list[Series]
    description: dict

    @property
    def qc(self) -> dict:
        """All sessions' ``qc.json`` merged (the anatomical stages are shared)."""
        out: dict = {}
        for s in self.sessions:
            out.update(s.qc)
        return out

    @property
    def crash_dir(self) -> Path | None:
        """The run's log folder ``sub-<label>/log/<run_uuid>/`` (crash files), or None."""
        if self.run_uuid is None:
            return None
        return self.output_dir / f"sub-{self.subject}" / "log" / self.run_uuid

    def crash_files(self) -> list[str]:
        """Crash files of the sessions' logs and of the run's crash folder."""
        found: list[str] = []
        for s in self.sessions:
            found += [c for c in s.warnings.get("crash_files", []) if c not in found]
        if self.crash_dir is not None and self.crash_dir.is_dir():
            found += [str(p) for p in sorted(self.crash_dir.glob("crash*"))
                      if str(p) not in found]  # fmt: skip
        return found

    def get(self, *keys: str, default: Any = None) -> Any:
        """A value of the configuration snapshot (``get("workflow", "hmc_off")``)."""
        node: Any = self.snapshot
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    @property
    def settings(self) -> dict[str, Any]:
        """The run's effective settings (snapshot ``monkeybiz.layers.settings``)."""
        settings = self.get("monkeybiz", "layers", "settings", default={})
        return settings if isinstance(settings, dict) else {}

    @property
    def template(self) -> str | None:
        """The template id of the run (``NMT31Sym``), from the snapshot or the description."""
        return self.get("monkeybiz", "layers", "species", "template", "id") or _template_id(
            self.description.get("Template")
        )


def _template_id(template: Any) -> str | None:
    """The id of a description's ``Template``: one entry, or the first id of a list (the
    description lists every template its subjects used)."""
    entries = template if isinstance(template, list) else [template]
    return next((t["id"] for t in entries if isinstance(t, dict) and t.get("id")), None)


def _session_label(session: SessionLog) -> str:
    return f"ses-{session.session}" if session.session else "subject"


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _read_toml(path: Path | None) -> dict:
    if path is None or not path.is_file():
        return {}
    import toml

    try:
        return toml.loads(path.read_text())
    except (OSError, ValueError, toml.TomlDecodeError):
        return {}


def find_run(output_dir: Path, subject: str, run_uuid: str | None = None) -> str | None:
    """``run_uuid`` when its log folder exists, else the newest run folder of the subject.

    Run folders are ``sub-<label>/log/<run_uuid>/`` with a ``monkeybiz.toml`` snapshot;
    run identifiers start with a time stamp, so the newest sorts last.
    """
    log = Path(output_dir) / f"sub-{subject}" / "log"
    if run_uuid and (log / run_uuid).is_dir():
        return run_uuid
    runs = sorted(p.parent.name for p in log.glob("*/monkeybiz.toml"))
    return runs[-1] if runs else run_uuid


def run_time(run_uuid: str | None) -> datetime | None:
    """When a run was created: the ``%Y%m%d-%H%M%S`` stamp of its identifier (local time,
    as ``monkeybiz.config`` writes it), or None."""
    try:
        return datetime.strptime(str(run_uuid)[:15], "%Y%m%d-%H%M%S").astimezone()
    except ValueError:
        return None


def run_of_session(session: SessionLog, runs: list[str]) -> str | None:
    """The run (among ``runs``) whose session log this is: the newest run created no later
    than the session's ``timings.json`` ``run_start``; None when unknown."""
    try:
        start = datetime.fromisoformat(session.timings["run_start"]).astimezone()
    except (KeyError, TypeError, ValueError):
        return None
    created = [(t, r) for r in runs if (t := run_time(r)) is not None and t <= start]
    return max(created)[1] if created else None


#: Nodes of the report figure workflows (:mod:`monkeybiz.workflows.reports`).
FIGURE_WORKFLOW_MARK = "_reports_wf."


def is_figure_crash(crash: str | Path) -> bool:
    """Whether a text crash file is a report figure node's (its ``Node:`` line names a
    node inside a ``*_reports_wf``): a missing figure, not an unfinished run."""
    try:
        with open(crash, errors="replace") as f:
            first = f.readline()
    except OSError:
        return False
    return first.startswith("Node: ") and FIGURE_WORKFLOW_MARK in first


def pet_workflow_of(prefix: str) -> str:
    """``pet_<entities>_wf`` of a series prefix (PETPrep's ``_get_wf_name``)."""
    return f"pet_{'_'.join(prefix.split('_')[1:]).replace('-', '_')}_wf"


def collect_subject(
    output_dir: str | Path,
    subject: str,
    run_uuid: str | None = None,
    work_dir: str | Path | None = None,
) -> SubjectLogs:
    """Read a subject's logs, configuration snapshot and PET series.

    Args:
        output_dir: The monkeybiz derivatives folder.
        subject: Label without ``sub-``.
        run_uuid: The run to describe (see :func:`find_run`).
        work_dir: The working directory holding ``<run_uuid>/config.toml``; the
            snapshot recorded in the run's log folder is used when it is not there.
    """
    output_dir = Path(output_dir).absolute()
    sub_dir = output_dir / f"sub-{subject}"
    run_uuid = find_run(output_dir, subject, run_uuid)
    copies = []
    if run_uuid:
        copies.append(sub_dir / "log" / run_uuid / "monkeybiz.toml")
    candidates = []
    if work_dir is not None and run_uuid:
        candidates.append(Path(work_dir) / run_uuid / "config.toml")
    candidates += copies
    snapshot_path = next((p for p in candidates if p.is_file()), None)
    snapshot = _read_toml(snapshot_path)
    if snapshot and work_dir is None and run_uuid:  # the recorded working directory
        recorded = Path(snapshot.get("execution", {}).get("work_dir", "")) / run_uuid
        if (recorded / "config.toml").is_file():
            snapshot_path = recorded / "config.toml"
    # The subject's copy names its species and the atlases and reference regions that
    # species resolved (the run's snapshot has none under --species auto): its
    # ``monkeybiz`` and ``workflow`` sections describe this subject.
    subject_copy = _read_toml(copies[0]) if copies and copies[0].is_file() else {}
    for section in ("monkeybiz", "workflow"):
        if section in subject_copy:
            snapshot[section] = subject_copy[section]

    sessions = []
    log_dirs = [sub_dir / "log"] + sorted(sub_dir.glob("ses-*/log"))
    for log_dir in log_dirs:
        if not (log_dir / "warnings.json").is_file():
            continue
        ses = log_dir.parent.name[len("ses-"):] if log_dir.parent.name.startswith("ses-") \
            else None  # fmt: skip
        sessions.append(SessionLog(ses, log_dir, _read_json(log_dir / "qc.json"),
                                   _read_json(log_dir / "warnings.json"),
                                   _read_json(log_dir / "timings.json")))  # fmt: skip

    prefixes: dict[str, str | None] = {}
    for ref in sorted(sub_dir.glob("**/pet/*_desc-hmc_petref.nii.gz")):
        prefix = ref.name[: -len("_desc-hmc_petref.nii.gz")]
        ses = ref.parent.parent.name
        prefixes[prefix] = ses[len("ses-"):] if ses.startswith("ses-") else None
    series = [Series(p, s, pet_workflow_of(p)) for p, s in prefixes.items()]
    known = {s.workflow for s in series}
    for sess in sessions:  # a series that crashed before its petref: from the logs
        for key in [*sess.qc, *sess.timings.get("stages", {})]:
            root = key.split(".")[0]
            if root.startswith("pet_") and root not in known:
                known.add(root)
                series.append(Series(f"sub-{subject}_{root[4:-3]}", sess.session, root))
    return SubjectLogs(
        subject=subject,
        output_dir=output_dir,
        run_uuid=run_uuid,
        snapshot=snapshot,
        snapshot_path=snapshot_path,
        snapshot_copies=[p for p in copies if p.is_file()],
        sessions=sessions,
        series=series,
        description=_read_json(output_dir / "dataset_description.json"),
    )


# ---------------------------------------------------------------------------------------
# HTML helpers
# ---------------------------------------------------------------------------------------


def _e(value: Any) -> str:
    return html.escape(str(value))


def _num(value: Any, fmt: str = ".3g", unit: str = "") -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):{fmt}}{unit}"
    except (TypeError, ValueError):
        return _e(value)


def _table(header: list[str], rows: list[list[Any]], raw: bool = False) -> str:
    """A Bootstrap table; cells are escaped unless ``raw``."""
    cell = (lambda v: str(v)) if raw else _e
    head = "".join(f"<th>{_e(h)}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{cell(c)}</td>" for c in r) + "</tr>" for r in rows)
    return (f'<table class="table table-sm table-striped"><thead><tr>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table>")  # fmt: skip


def _deg(value: Any) -> str:
    """``"1 degree"``, ``"2 degrees"`` (``_num`` with the unit in the right number)."""
    v = _float(value)
    return _num(v, "g", " degree" if v == 1 else " degrees")


def _dl(items: list[tuple[str, Any]], raw: bool = False) -> str:
    """A list of ``name: value`` lines (PETPrep's ``elem-desc`` list style)."""
    cell = (lambda v: str(v)) if raw else _e
    lines = "".join(f"<li><strong>{_e(k)}</strong>: {cell(v)}</li>" for k, v in items)
    return f'<ul class="elem-desc">{lines}</ul>'


def _alert(kind: str, text: str) -> str:
    return f'<p class="alert alert-{kind}" role="alert">{text}</p>'


def _h(text: str) -> str:
    return f'<h4 class="mt-3">{_e(text)}</h4>'


def _code(value: Any) -> str:
    return f"<code>{_e(value)}</code>"


def _stage_of(logs: SubjectLogs, stage: str, series: Series | None = None) -> dict:
    key = f"{series.workflow}.{stage}" if series else f"anat_wf.{stage}"
    return logs.qc.get(key) or {}


def _pet_metadata(logs: SubjectLogs, series: Series) -> dict:
    meta = _read_json(series.derivative(logs.output_dir, "desc-preproc_pet.json"))
    if meta.get("FrameDuration"):
        return meta
    raw = _raw_file(logs, meta.get("Sources", []), "_pet.nii.gz")
    if raw is not None:
        raw_meta = _read_json(Path(str(raw).replace(".nii.gz", ".json")))
        return {**raw_meta, **{k: v for k, v in meta.items() if v is not None}}
    return meta


def _raw_file(logs: SubjectLogs, sources: list[str], suffix: str) -> Path | None:
    """The raw file among a sidecar's ``Sources`` (``bids:raw:...``) ending in ``suffix``."""
    raw_root = logs.description.get("DatasetLinks", {}).get("raw") or logs.get(
        "execution", "bids_dir"
    )
    for uri in sources:
        if uri.startswith("bids:raw:") and uri.endswith(suffix) and raw_root:
            path = Path(raw_root) / uri[len("bids:raw:"):]
            if path.is_file():
                return path
    return None


def _frames(meta: dict) -> tuple[list[float], list[float]]:
    starts = [float(v) for v in meta.get("FrameTimesStart") or []]
    durations = [float(v) for v in meta.get("FrameDuration") or []]
    return starts, durations


# ---------------------------------------------------------------------------------------
# Text reportlets
# ---------------------------------------------------------------------------------------


def _config_rows(logs: SubjectLogs) -> list[list[str]]:
    import hashlib

    rows = []
    files = logs.get("monkeybiz", "config_files") or logs.description.get("ConfigFiles", [])
    for f in files:
        path = Path(f.get("path", ""))
        if not f.get("path"):
            state = '<span class="text-danger">not written</span>'
        elif path.is_file():
            now = hashlib.sha256(path.read_bytes()).hexdigest()
            state = ('<span class="text-success">unchanged</span>' if now == f.get("sha256")
                     else f'<span class="text-danger">changed since the run (now {now[:12]})'
                     "</span>")  # fmt: skip
        else:
            state = '<span class="text-danger">file no longer exists</span>'
        name = f" ({_e(f['name'])})" if f.get("name") else ""
        rows.append([_e(f.get("layer")) + name, _code(path), _code(f.get("sha256")), state])
    return rows


def surrogate_sidecar(logs: SubjectLogs) -> dict:
    """The sidecar of the subject's surrogate T1w (``SurrogateAnatomy``,
    ``SurrogateCandidates``, ...), or ``{}`` for a subject whose anatomy is a raw T1w.

    Whether the subject is a surrogate subject is what its anatomy used: the
    ``SurrogateAnatomy`` record of its ``desc-preproc_T1w`` sidecar (or of its
    ``AnatomicalSources`` entry). A saved surrogate the planner ignored (the subject has a
    raw T1w) or the orphan of a skipped target has no such record and is not read. The
    record returned is the anatomy's; the saved sidecar adds the candidate table.
    """
    from monkeybiz.utils.bids import surrogate_sidecar_path

    sub = f"sub-{logs.subject}"
    t1w_json = _read_json(logs.output_dir / sub / "anat" / f"{sub}_desc-preproc_T1w.json")
    record = t1w_json.get("SurrogateAnatomy")
    if not isinstance(record, dict):
        entry = logs.description.get("AnatomicalSources", {}).get(sub, {})
        record = entry.get("SurrogateAnatomy") if isinstance(entry, dict) else None
    if not isinstance(record, dict):
        return {}
    data = _read_json(surrogate_sidecar_path(logs.output_dir, logs.subject))
    return {**data, "SurrogateAnatomy": record}


def _donor_text(donor: dict) -> str:
    return f"{donor.get('Subject', '?')} of {donor.get('StudyPath', '?')}"


def surrogate_html(logs: SubjectLogs) -> str:
    """The Surrogate anatomy reportlet: the alert, what the surrogate is made of and the
    candidate table (every donor tried, the rejected ones with their reason)."""
    side = surrogate_sidecar(logs)
    rec = side.get("SurrogateAnatomy") or {}
    donor = rec.get("Donor") or {}
    scale = _num(rec.get("Scale"), ".3f")
    anchor = side.get("AnchorCT") or {}
    cavity = side.get("TargetCavity") or {}
    pose = side.get("PoseSearch")
    if isinstance(pose, dict):
        start = pose.get("start")
        pose_text = (f"against donor {_donor_text(pose.get('donor') or {})}: "
                     f"{_start_text(start)}" if isinstance(start, dict) else
                     "every attempt failed (the candidates registered from the translation "
                     "start only)") + f"; {len(pose.get('failed') or [])} failed attempt(s)"
    else:
        pose_text = "not run"
    parts = [_alert("warning",
        "<strong>Surrogate anatomy.</strong> This subject has no MR image; its T1w is "
        f"donor {_e(_donor_text(donor))}'s T1w carried into the subject's CT frame at scale "
        f"{scale} ({_e(rec.get('Bridge'))} bridge, {_e(rec.get('Transform'))} transform). "
        "Every anatomical and PET output rests on it.")]  # fmt: skip
    factors = ", ".join(_num(v, ".3f") for v in rec.get("ScaleFactors") or [])
    parts.append(_dl([
        ("Donor", f"{_donor_text(donor)}, T1w {donor.get('RawT1w', '?')} "
                  f"(sha256 {str(donor.get('SourceT1wChecksum', '?'))[:12]})"),
        ("Bridge", rec.get("Bridge")),
        ("Transform", rec.get("Transform")),
        ("Scale", f"{scale} (factors {factors or 'n/a'})"),
        ("Ranked by", rec.get("RankBy")),
        ("Candidates", f"{rec.get('Accepted')} accepted of {rec.get('Candidates')}"),
        ("Anchor CT", f"{anchor.get('URI') or rec.get('AnchorCT')}"
                      + (f" ({anchor['Reason']})" if anchor.get("Reason") else "")),
        ("Target cavity", f"{_num(cavity.get('cavity_ml'), '.1f', ' mL')}"
                          + (f" ({cavity['reason']})" if cavity.get("reason") else "")),
        ("Pose search", pose_text),
    ]))  # fmt: skip
    rows = []
    for c in side.get("SurrogateCandidates") or []:
        d = c.get("donor") or {}
        rows.append([
            c.get("rank") if c.get("rank") is not None else "-", d.get("StudyPath", "?"),
            d.get("Subject", "?"), c.get("bridge") or "-", _num(c.get("scale"), ".3f"),
            _num(c.get("cavity_surface_distance_mm"), ".2f"), _num(c.get("cavity_dice"), ".3f"),
            _num(c.get("skull_dice"), ".3f"), _num(c.get("skull_volume_ratio"), ".3f"),
            _num(c.get("bone_correlation"), ".3f"), "yes" if c.get("accepted") else "no",
            c.get("reason") or "", "yes" if c.get("chosen") else "",
        ])  # fmt: skip
    parts.append(_h("Candidates"))
    parts.append(_table(["rank", "study", "subject", "bridge", "scale", "cavity distance (mm)",
                         "cavity Dice", "skull Dice", "volume ratio", "bone correlation",
                         "accepted", "reason", "chosen"], rows))  # fmt: skip
    parts.append("<p>The T1w orientation check does not run on a surrogate T1w (header "
                 "mode, whatever <code>t1w_orientation</code> says): its header is written "
                 "by the pipeline, the bridge places the donor in the CT world.</p>")
    return "\n".join(parts)


def summary_html(logs: SubjectLogs) -> str:
    """The Summary reportlet: the run, its configuration and every warning."""
    get = logs.get
    layers = get("monkeybiz", "layers", default={}) or {}
    species = layers.get("species", {}) or {}
    settings = logs.settings
    files = logs.get("monkeybiz", "config_files") or []
    config_file = next((f for f in files if f.get("layer") == "config"), None)
    settings_file = next((f for f in files if f.get("layer") == "settings"), None)
    tpl = species.get("template", {}) or logs.description.get("Template", {})
    if isinstance(tpl, list):  # a description of several species
        tpl = tpl[0] if tpl else {}
    env = get("environment", default={}) or {}
    wf = get("workflow", default={}) or {}
    crashes = logs.crash_files()
    figure_crashes = [c for c in crashes if is_figure_crash(c)]
    partial = [s for s in logs.sessions if s.warnings.get("partial")]
    parts = []
    if len(crashes) > len(figure_crashes) or partial:
        parts.append(_alert("danger",
            f"<strong>This run did not finish.</strong> {len(crashes)} crash file(s); "
            f"{len(partial)} session log(s) are partial. The crash files are listed in "
            "Diagnostics and Errors."))  # fmt: skip
    elif figure_crashes:
        parts.append(_alert("warning",
            "<strong>The run finished, but report figure node(s) crashed</strong> "
            f"({len(figure_crashes)} crash file(s), listed in Diagnostics and Errors); "
            "those figures are missing, the derivatives are complete."))  # fmt: skip
    elif not logs.sessions:
        parts.append(_alert("warning", "No session log (<code>log/warnings.json</code>) "
                            "was found for this subject."))  # fmt: skip
    else:
        parts.append(_alert("success", "The run finished; every session log is complete."))
    hmc_series = [s for s in logs.series if hmc_ran(logs, s)]
    hmc_on = bool(hmc_series) or (not logs.series and not wf.get("hmc_off", True))
    if not hmc_on:
        why = ("off, the monkeybiz default; <code>--hmc</code> turns it on"
               if wf.get("hmc_off", True) else
               "requested, but not run: a single-frame PET, or the stage recorded that it "
               "was skipped")  # fmt: skip
        parts.append(_alert("secondary",
            f"Head motion correction was not applied ({why}), so the report has no Head "
            "motion section."))  # fmt: skip
    for s in hmc_series:  # the fixed-frame guard, from hmc.json
        guard = _stage_of(logs, "hmc_wf", s).get("fixed_frame_warning")
        if guard:
            parts.append(_alert("warning", f"<strong>{_e(s.prefix)}:</strong> {_e(guard)}."))

    runs = sorted(p.name for p in (logs.output_dir / f"sub-{logs.subject}" / "log").glob("*")
                  if p.is_dir() and run_time(p.name) is not None)  # fmt: skip
    other = [(s, run_of_session(s, runs)) for s in logs.sessions]
    other = [(s, r) for s, r in other if logs.run_uuid and r and r != logs.run_uuid]
    if other:
        parts.append(_alert("warning",
            "<strong>Session log(s) from another run:</strong> "
            + "; ".join(f"{_e(_session_label(s))} comes from run {_code(r)} (started "
                        f"{_e(s.timings.get('run_start'))})" for s, r in other)
            + f". This report describes run {_code(logs.run_uuid)}; those sessions were "
            "not processed by it, and their QC and figures come from the run named."))  # fmt: skip
    starts = sorted(s.timings.get("run_start") for s in logs.sessions
                    if s.timings.get("run_start"))  # fmt: skip
    parts.append(_dl([
        ("Subject", f"sub-{logs.subject}"),
        ("Sessions", ", ".join(f"ses-{s.session}" if s.session else "(no session)"
                               for s in logs.sessions) or "none"),
        ("Run", f"{logs.run_uuid or 'unknown'}"
                + (f", started {starts[0]}" if starts else "")),
        ("Species", f"{species.get('name', get('monkeybiz', 'species', default='?'))} "
                    f"({species.get('species_latin', logs.description.get('Species', '?'))})"),
        ("Settings", (f"config file {config_file.get('path')}" if config_file
                      else "built-in defaults (no --config file)")
                     + (f"; effective settings sha256 {settings_file['sha256'][:12]}"
                        if settings_file else "")),
        ("Template", f"{tpl.get('id', '?')}, revision {tpl.get('revision', '?')}"),
        *([] if not hmc_on else [
            ("Head motion correction",
             f"on ({wf.get('hmc_engine') or 'freesurfer'} engine"
             + f", FWHM {wf.get('hmc_fwhm')} mm, start {wf.get('hmc_start_time')} s)")]),
        ("Atlases", ", ".join(wf.get("seg") or []) or "none"),
        ("Reference regions", ", ".join(wf.get("ref_mask_name") or []) or "none"),
        ("CT initialisation", ("on" if wf.get("ct_init", True) else "off (--no-ct-init)")
         + f"; CT frame of reference mode "
           f"{settings.get('ct', {}).get('frame_of_reference', '?')}"),
        ("Processing level", wf.get("level", "?")),
    ]))  # fmt: skip
    parts.append(_h("Command line"))
    parts.append('<pre style="white-space: pre-wrap; word-break: break-all;">'
                 f"{_e(get('execution', 'cmdline', default='not recorded'))}</pre>")
    parts.append(_h("Software versions"))
    parts.append(_dl([
        ("monkeybiz", env.get("version", "?")),
        ("PETPrep", env.get("petprep_version", "?")),
        ("Nipype", env.get("nipype_version", "?")),
        ("ANTs", env.get("ants_version", "?")),
        ("FreeSurfer", env.get("freesurfer_version", "?")),
        ("FSL", env.get("fsl_version", "?")),
        ("TemplateFlow client", env.get("templateflow_version", "?")),
        ("Python", env.get("python_version", "not recorded")),
    ]))  # fmt: skip
    parts.append(_h("Configuration files"))
    parts.append(_table(["layer", "path", "sha256", "on disk now"], _config_rows(logs),
                        raw=True))  # fmt: skip
    overrides = get("monkeybiz", "overrides", default={}) or {}
    parts.append(_dl([("Command-line overrides", ", ".join(
        f"{k} = {v!r}" for k, v in overrides.items()) or "none")]))  # fmt: skip

    anat_src = dict(logs.description.get("AnatomicalSources", {}).get(f"sub-{logs.subject}",
                                                                      {}))  # fmt: skip
    t1w_json = _read_json(logs.output_dir / f"sub-{logs.subject}" / "anat"
                          / f"sub-{logs.subject}_desc-preproc_T1w.json")  # fmt: skip
    anat_src.setdefault("T1w", next((u for u in t1w_json.get("Sources", [])
                                     if u.startswith("bids:raw:")), "not recorded"))
    anat_src.setdefault("SourceT1wChecksum", t1w_json.get("SourceT1wChecksum", "not recorded"))
    reuse = _stage_of(logs, "anat_reuse")
    anat_items = [("T1w", anat_src.get("T1w", "not recorded")),
                  ("T1w content checksum", anat_src.get("SourceT1wChecksum", "not recorded"))]
    if reuse:
        src = reuse.get("ReusedFrom", {})
        anat_items.append(("Anatomy", f"reused from {src.get('DerivativesPath')} "
                           f"({src.get('Subject')}, monkeybiz {src.get('MonkeybizVersion')})"))
    surrogate = surrogate_sidecar(logs).get("SurrogateAnatomy")
    if surrogate:
        donor_text = _donor_text(surrogate.get("Donor") or {})
        anat_items.append(("Anatomy", f"surrogate from donor {donor_text} (scale "
                           f"{_num(surrogate.get('Scale'), '.3f')}, "
                           f"{surrogate.get('Bridge')} bridge)"))
    for sess in logs.sessions:
        age_line = t1w_age_line(sess)
        if age_line:
            label = f" ({_session_label(sess)})" if len(logs.sessions) > 1 else ""
            anat_items.append((f"T1w age at PET{label}", age_line))
    parts.append(_h("Anatomy"))
    parts.append(_dl(anat_items))

    if logs.series:
        rows = []
        for s in logs.series:
            meta = _pet_metadata(logs, s)
            starts_s, durations = _frames(meta)
            hmc = _stage_of(logs, "hmc_wf", s)
            ct = _stage_of(logs, "ct_coreg_wf", s)
            n = len(durations) or hmc.get("n_frames")
            duration = (starts_s[-1] + durations[-1]) / 60 if durations else None
            if ct:
                passed = ct.get("assertion_passed")
                ct_text = (f"{ct.get('mode_requested')}: used {ct.get('mode_used')}"
                           + ("" if passed is None else
                              f", assertion {'passed' if passed else 'failed'}"))
            else:
                ct_text = "no CT stage (no CT, --no-ct-init or ct.available false)"
            dose = meta.get("InjectedRadioactivity")
            age = series_t1w_age(logs, s)
            rows.append([
                s.prefix, s.session or "-", n if n is not None else "n/a",
                _num(duration, ".1f", " min"),
                "applied" if hmc.get("hmc_applied") else "off",
                petref_description(logs, s), ct_text,
                f"{dose} {meta.get('InjectedRadioactivityUnits', '')}" if dose else "n/a",
                _num(age, ".1f", " years"),
            ])  # fmt: skip
        parts.append(_h("PET series"))
        parts.append(_table(["series", "session", "frames", "scan duration", "HMC",
                             "PET reference", "CT", "injected", "T1w age at PET"],
                            rows))  # fmt: skip
        checks = [(s, _stage_of(logs, "motion_check_wf", s)) for s in logs.series]
        for s, mc in checks:
            if mc:
                parts.append(motion_check_line(s, mc))

    parts.append(_h("Warnings"))
    parts.append(warnings_table(logs))
    return "\n".join(parts)


def _session_of(logs: SubjectLogs, series: Series) -> SessionLog | None:
    return next((x for x in logs.sessions if x.session == series.session), None)


def session_inputs(logs: SubjectLogs, series: Series) -> dict:
    """The ``inputs`` stage of the series' session ``qc.json`` (T1w age), or ``{}``."""
    sess = _session_of(logs, series)
    inputs = sess.qc.get("inputs") if sess else None
    return inputs if isinstance(inputs, dict) else {}


def series_t1w_age(logs: SubjectLogs, series: Series) -> float | None:
    """The T1w age at this series' PET (years), from the session ``qc.json`` ``inputs``."""
    inputs = session_inputs(logs, series)
    pet = (inputs.get("pet") or {}).get(f"{series.prefix}_pet.nii.gz") or {}
    age = _float(pet.get("T1wAgeAtPetYears"))
    return age if age is not None else _float(inputs.get("T1wAgeAtPetYears"))


def t1w_age_line(session: SessionLog) -> str | None:
    """"9.1 years (T1w 2016-05-21, PET 2025-06-16; limit 5 years)", or None without the
    ``inputs`` stage."""
    inputs = session.qc.get("inputs")
    if not isinstance(inputs, dict):
        return None
    if inputs.get("t1w_age"):  # a surrogate T1w has no acquisition time
        return str(inputs["t1w_age"])
    age = _float(inputs.get("T1wAgeAtPetYears"))
    limit = _float(inputs.get("t1w_max_age_years"))
    t1w_date = (inputs.get("t1w_acq_time") or "")[:10] or "not recorded"
    pet_dates = sorted({(p.get("acq_time") or "")[:10] or "not recorded"
                        for p in (inputs.get("pet") or {}).values()})  # fmt: skip
    if age is None:
        return f"unknown (T1w {t1w_date}, PET {', '.join(pet_dates) or 'not recorded'})"
    flag = " (above the species limit)" if limit is not None and abs(age) > limit else ""
    return (f"{age:.1f} years{flag} (T1w {t1w_date}, PET {', '.join(pet_dates)}; limit "
            f"{_num(limit, 'g', ' years')}, species.t1w_max_age_years)")  # fmt: skip


def motion_check_values(mc: dict) -> tuple:
    """``(max displacement mm, max rotation deg, mm limit, deg limit)`` of a motion-check
    QC."""
    mm = _float(mc.get("max_displacement_mm"))
    lim_mm = _float(mc.get("displacement_threshold_mm"))
    return mm, _float(mc.get("max_rotation_deg")), lim_mm, _float(mc.get("rotation_threshold_deg"))


def motion_check_line(series: Series, mc: dict) -> str:
    """The Summary line of the head-drift measurement (HMC off) of one series."""
    mm, deg, lim_mm, lim_deg = motion_check_values(mc)
    ok = None if None in (mm, deg, lim_mm, lim_deg) else (mm <= lim_mm and deg <= lim_deg)
    warn_mm = _float(mc.get("warn_threshold_mm"))
    large = mm is not None and warn_mm is not None and mm > warn_mm and ok is False
    frames = ", ".join(str(int(f["index"]) + 1) for f in mc.get("frames") or [])
    reference = mc.get("reference_label")
    text = (f"<strong>Head drift</strong> (HMC off; {_e(series.prefix)}): frames "
            f"{_e(frames or 'none')} registered to the PET reference"
            + (f" ({_e(reference)})" if reference else "")
            + f": the brain is displaced up to {_num(mm, '.2f', ' mm')} and rotated up to "
            f"{_num(deg, '.2f', ' degrees')} (limits {_num(lim_mm, 'g', ' mm')}, "
            f"{_deg(lim_deg)})"
            + ("." if ok is not False else
               f": more than {_num(warn_mm, 'g', ' mm')} "
               "(settings.motion_check.warn_displacement_mm), a counted warning: late "
               "frames are misaligned with the "
               "atlas regions and the TACs of small regions are affected; rerun with "
               "<code>--hmc</code> before modelling small regions." if large else
               ": late frames are blurred against the atlas regions; the outputs are "
               "written as usual, consider <code>--hmc</code> if small regions "
               "matter."))  # fmt: skip
    kind = "danger" if large else ("success" if ok else ("warning" if ok is False else
                                                         "secondary"))  # fmt: skip
    return _alert(kind, text)


#: ``warnings.json`` entries come in three tiers, decided by their stage (and, for some
#: stages, the start of the message); ``docs/reports.md`` has the table of every source:
#:
#: * **note** (:data:`NOTE_STAGES`, :data:`NOTE_MESSAGES`): an informational fact, not
#:   something that went wrong: ``inputs`` (the input-collection notes, such as which T1w
#:   was chosen among several) and ``anat_reuse`` (the anatomy was copied from another
#:   study: provenance, shown in the Summary's Anatomy list and the Anatomical section),
#:   listed apart in the Summary; and the confounds note of a signal column that is n/a
#:   in every frame, kept in the log only (:func:`is_log_only`: ``warnings.json`` and the
#:   report's Diagnostics, not the Summary). Notes are left out of the group table.
#: * **advisory** (:data:`ADVISORY_STAGES`, :data:`ADVISORY_MESSAGES`): a measured
#:   condition of the data that does not make an output wrong and that a user may accept
#:   for a whole cohort: ``t1w_age`` (the T1w predates the PET by more than the species
#:   limit), ``motion_check`` (head drift measured with HMC off), the reference TAC
#:   roughness of stage ``tacs`` (a rough reference TAC can be smoothed before modelling,
#:   and a reference region is often not used when blood data exist) and a CT skull clip
#:   of stage ``brainmask`` that removed much of the brain mask (the clip fixed it; the
#:   advisory says the registration was imprecise there), and a brain-extraction head-pose
#:   search of stage ``brain_extraction`` that ended beyond its rotation grid (the local
#:   optimisation continues past the grid; the brain mask and template-mask Dice judge
#:   the result) or whose unmasked head registration disagrees with the masked brain
#:   registration (the brain mask follows the brain registration). Shown in the
#:   Summary and in the group table's warnings cell, but not counted in ``n_warnings``,
#:   not colouring the group row and not putting it in the flagged tier. A head drift
#:   above ``settings.motion_check.warn_displacement_mm`` is not advisory
#:   (:data:`WARNING_MESSAGES`).
#: * **warning**: everything else. Counted, coloured, and the rows carrying one sort first.
NOTE_STAGES = frozenset({"inputs", "anat_reuse"})
#: Notes of other stages, kept in the log only: stage -> message prefixes.
NOTE_MESSAGES: dict[str, tuple[str, ...]] = {"confounds": ("confound column ",)}
ADVISORY_STAGES = frozenset({"t1w_age", "motion_check"})
#: Advisory entries of other stages: stage -> message prefixes (the reference TAC
#: roughness, :data:`~monkeybiz.workflows.pet.tacs.ROUGHNESS_WARNING`, a CT skull
#: clip that removed much of the brain mask,
#: :data:`~monkeybiz.workflows.anat.brainmask.CT_CLIP_ADVISORY`, and a head-pose search
#: beyond its rotation grid,
#: :data:`~monkeybiz.workflows.anat.brainmask.SEARCH_ROTATION_ADVISORY`, and an unmasked
#: head registration that scales the template more than the masked brain registration,
#: :data:`~monkeybiz.workflows.anat.brainmask.HEAD_BRAIN_DISAGREEMENT`).
ADVISORY_MESSAGES: dict[str, tuple[str, ...]] = {
    "tacs": ("reference TAC roughness",),
    "brainmask": ("The CT skull clip removed",),  # brainmask.CT_CLIP_ADVISORY
    "brain_extraction": (
        # brainmask.SEARCH_ROTATION_ADVISORY
        "The antsAI head-pose search of the brain extraction ended beyond its rotation grid",
        # brainmask.HEAD_BRAIN_DISAGREEMENT
        "The head and brain registrations of the brain extraction disagree",
        # brainmask.NO_START_FITS_ADVISORY
        "No start of the head-pose search fits the template brain",
    ),
}
#: Counted warnings that an advisory stage or prefix would otherwise cover: stage ->
#: message prefixes (the large head drift,
#: :data:`~monkeybiz.workflows.pet.motion_check.DRIFT_WARNING`, and the head/brain Dice
#: of the brain extraction, :data:`~monkeybiz.workflows.anat.brainmask.HEAD_BRAIN_DICE_WARNING`,
#: and a failed extraction rescued by the CT skull clip,
#: :data:`~monkeybiz.workflows.anat.brainmask.CT_RESCUE_WARNING`).
WARNING_MESSAGES: dict[str, tuple[str, ...]] = {
    "motion_check": ("Large head drift measured with HMC off",),
    # brainmask.HEAD_BRAIN_DICE_WARNING: begins like the advisory HEAD_BRAIN_DISAGREEMENT
    "brain_extraction": (
        "The head and brain registrations of the brain extraction disagree on the brain mask",
        # brainmask.CT_RESCUE_WARNING: a rescued extraction, counted so it is looked at
        "Brain extraction rescued by the CT clip",
    ),
}


def warning_tier(stage: str | None, message: str = "") -> str:
    """The tier of a ``warnings.json`` entry: ``"note"``, ``"advisory"`` or ``"warning"``
    (the three tiers are described above :data:`NOTE_STAGES`)."""
    message = str(message)
    if stage in NOTE_STAGES or message.startswith(NOTE_MESSAGES.get(stage, ())):
        return "note"
    if message.startswith(WARNING_MESSAGES.get(stage, ())):
        return "warning"
    if stage in ADVISORY_STAGES or message.startswith(ADVISORY_MESSAGES.get(stage, ())):
        return "advisory"
    return "warning"


def is_real_warning(stage: str | None, message: str = "") -> bool:
    """Whether a ``warnings.json`` entry is not a note (a warning or an advisory;
    :func:`warning_tier` separates those two)."""
    return warning_tier(stage, message) != "note"


def is_log_only(stage: str | None, message: str = "") -> bool:
    """Whether a note is kept out of the report Summary (:data:`NOTE_MESSAGES`): it is in
    ``warnings.json`` and the report's Diagnostics only."""
    return str(message).startswith(NOTE_MESSAGES.get(stage, ()))


def _session_messages(logs: SubjectLogs) -> dict[tuple[str, str], list[str]]:
    """``(stage, message) -> sessions`` of every ``warnings.json`` entry (repeats merged)."""
    seen: dict[tuple[str, str], list[str]] = {}
    for s in logs.sessions:
        label = f"ses-{s.session}" if s.session else "subject"
        for w in s.warnings.get("warnings", []):
            key = (str(w.get("stage", "?")), str(w.get("message", "")))
            seen.setdefault(key, [])
            if label not in seen[key]:
                seen[key].append(label)
    return seen


def warnings_table(logs: SubjectLogs) -> str:
    """Every warning, advisory and note of every session with the stage that raised it
    (repeats merged; log-only notes left out, :func:`is_log_only`); only the warnings are
    counted."""
    tiers: dict[str, dict] = {"note": {}, "advisory": {}, "warning": {}}
    for k, v in _session_messages(logs).items():
        if not is_log_only(*k):
            tiers[warning_tier(*k)][k] = v
    real, advisory, notes = tiers["warning"], tiers["advisory"], tiers["note"]
    out = []
    if real:
        out.append(_alert("warning", f"{len(real)} warning(s) raised."))
        out.append(_table(["stage", "message", "sessions"],
                          [[k[0], k[1], ", ".join(v)] for k, v in real.items()]))  # fmt: skip
    else:
        out.append(_alert("success", "No warning was raised."))
    if advisory:
        out.append(_alert("secondary", f"{len(advisory)} advisory message(s): measured "
                          "conditions of the data that do not make an output wrong (not "
                          "counted as warnings)."))  # fmt: skip
        out.append(_table(["stage", "advisory", "sessions"],
                          [[k[0], k[1], ", ".join(v)] for k, v in advisory.items()]))  # fmt: skip
    if notes:
        out.append(_table(["notes (not warnings)", "sessions"],
                          [[k[1], ", ".join(v)] for k, v in notes.items()]))  # fmt: skip
    return "\n".join(out)


def anatqc_html(logs: SubjectLogs) -> str:
    """Anatomical QC: reuse, brain volume, template-mask Dice, Jacobian, GM fraction."""
    qc = _stage_of(logs, "anat_preproc_wf")
    reuse = _stage_of(logs, "anat_reuse")
    parts = []
    if reuse:
        src = reuse.get("ReusedFrom", {})
        parts.append(_alert("info", (
            "<strong>Anatomy reused.</strong> The anatomical derivatives were copied from "
            f"{_code(src.get('DerivativesPath'))} (subject {_e(src.get('Subject'))}, "
            f"monkeybiz {_e(src.get('MonkeybizVersion'))}, study {_code(src.get('StudyPath'))}), "
            f"matched on the content of the raw T1w {_code(reuse.get('RawT1w'))} "
            f"(checksum {_code(reuse.get('SourceT1wChecksum'))}). The QC values below are "
            "that run's; the anatomical workflow did not run here."
            + ("" if reuse.get("source_qc_found", True) else
               " The source run's QC files were not found.")
        )))  # fmt: skip
    if not qc:
        parts.append(_alert("warning", "No anatomical QC was recorded (the anatomical "
                            "stage did not finish, or its QC was not found)."))  # fmt: skip
        return "\n".join(parts)
    rows = []
    orientation = (qc.get("brainmask") or {}).get("orientation_check")
    if orientation:
        rows.append(_orientation_row(orientation))
    bv = qc.get("brain_volume", {})
    rescue = bv.get("ct_rescue") or {}
    removed = None if rescue.get("removed_frac") is None else 100 * rescue["removed_frac"]
    if rescue.get("attempted") and rescue.get("within_range"):
        parts.append(_alert("warning", (
            "<strong>Brain extraction rescued by the CT clip.</strong> The species "
            "template brain mask carried onto the T1w was "
            f"{_num(bv.get('template_mask_ml'), '.1f', ' mL')}, above its range; "
            "the CT cranial cavity clip (change cap lifted, CT to T1w "
            "skull Dice checked) brought it to "
            f"{_num(rescue.get('clipped_ml'), '.1f', ' mL')}, inside "
            f"{_expected(rescue.get('range'), unit=' mL')}, removing "
            f"{_num(removed, '.1f', ' %')} of the mask. Check that the final contour of "
            "the brain mask panel follows the brain and the Spatial normalisation panel."
        )))  # fmt: skip
    if bv.get("brain_extraction_failed"):
        from monkeybiz.workflows.anat.brainmask import orientation_check_ran

        rng = bv.get("template_mask_ml_range") or bv.get("brain_volume_ml_range") or []
        start = (bv.get("initialisation_search") or {}).get("start") or {}
        n = max(len((start.get("retry") or {}).get("candidates") or []), 1)
        tried = "from every start tried" if n > 1 else "from the only start tried"
        parts.append(_alert("danger", (
            "<strong>Brain extraction failed.</strong> The species template brain mask "
            f"carried onto the T1w is {_num(bv.get('template_mask_ml'), '.1f', ' mL')}, "
            f"outside {_expected(rng, unit=' mL')}, {tried} ({n}) of the head-pose "
            "search: the brain mask, segmentation and normalisation are not usable, and "
            "the anatomy is not offered for --anat-derivatives reuse. See the search-start "
            "figure; "
            + ("the orientation check already ran: see its decision in the table below; "
               "when it is ambiguous or failed, or the pose shown is wrong, correct the "
               "T1w header orientation by hand and rerun, otherwise check the T1w itself."
               if orientation_check_ran(start) else
               "a mislabelled T1w header fails this way (rerun with "
               "<code>--t1w-orientation auto</code>).")
        )))  # fmt: skip
    if bv:
        rows.append(["brain volume", _num(bv.get("brain_volume_ml"), ".1f", " mL"),
                     _expected(bv.get("brain_volume_ml_range"), unit=" mL"),
                     _ok(bv.get("within_range"))])  # fmt: skip
    tm = qc.get("template_mask", {})
    if tm:
        rows.append(["template-mask Dice", _num(tm.get("template_mask_dice"), ".3f"),
                     _expected(tm.get("min_template_mask_dice"), ">= "),
                     _ok(tm.get("within_range"))])  # fmt: skip
    jac = qc.get("jacobian", {})
    if jac:
        lo, hi = (jac.get("jacobian_range") or [0.5, 2.0])[:2]
        frac = jac.get(f"frac_outside_{lo:g}_{hi:g}", jac.get("frac_outside_0.5_2"))
        rows.append(["Jacobian minimum", _num(jac.get("jacobian_min"), ".3f"), "", ""])
        rows.append(["Jacobian maximum", _num(jac.get("jacobian_max"), ".3f"), "", ""])
        rows.append([f"fraction of brain voxels with Jacobian outside [{lo:g}, {hi:g}]",
                     _num(100 * frac if frac is not None else None, ".2f", " %"), "", ""])
    found = bv.get("initialisation_search") if bv else None
    if isinstance(found, dict):
        rows.extend(_start_rows(found))
    # a search ran (the head-registration start runs none)
    if isinstance(found, dict) and "rotation_xyz_deg" in found:
        rows.append(_search_row(
            "brain extraction antsAI search: rotation about x, y, z and translation from "
            "the search start", found, rotation_advisory=True))  # fmt: skip
    if bv and bv.get("quick_registration_rotation_deg") is not None:
        rows.append(["head pose: rotation of the quick T1w-to-template registration",
                     _num(bv.get("quick_registration_rotation_deg"), ".1f", " degrees"),
                     "", ""])  # fmt: skip
    if bv and bv.get("quick_registration_scale_factors"):
        ok = bv.get("quick_registration_scale_within_range")
        rows.append(["brain extraction: scale factors of the quick registration (template "
                     "to T1w, singular values)",
                     ", ".join(f"{float(f):.3f}" for f in bv["quick_registration_scale_factors"]),
                     _expected(bv.get("quick_registration_scale_range")),
                     "" if ok is None else _ok(ok)])  # fmt: skip
    if bv:
        rows.extend(_head_brain_rows(bv))
    bm = qc.get("brainmask", {})
    if bm:
        rows.append(["brain mask: warped template mask, before the refinement",
                     _num(bm.get("template_mask_ml"), ".1f", " mL"), "", ""])  # fmt: skip
        rows.append(["brain mask: removed by the refinement (fraction of the template mask)",
                     _num(bm.get("brain_mask_removed_frac"), ".3f"), "", ""])  # fmt: skip
        if bm.get("ct_removed_frac") is not None:
            limit = bm.get("advisory_removed_frac")
            ok = bm.get("ct_removed_frac") <= limit if limit is not None else None
            rows.append(["brain mask: removed by the CT skull clip (fraction of the "
                         "tissue-refined mask)",
                         _num(bm.get("ct_removed_frac"), ".3f"), _expected(limit, "<= "),
                         "" if ok is None else (_ok(True) if ok else
                         '<span class="text-secondary">advisory</span>')])  # fmt: skip
        clip = bm.get("ct") or {}
        if clip.get("cap_lifted"):
            rescue = bv.get("ct_rescue") or clip.get("rescue") or {}
            text = ("cap lifted: the extraction had failed (the warped template mask was "
                    "above its range); the skull Dice was checked, the volume ratio was not")
            if clip.get("removed_frac") is not None:
                text += f"; removed {_num(100 * clip['removed_frac'], '.1f', ' %')} of the mask"
            if rescue:
                accepted = rescue.get("attempted") and rescue.get("within_range")
                text += (f"; clipped mask {_num(rescue.get('clipped_ml'), '.1f', ' mL')}, "
                         + ("accepted" if accepted else "refused"))
            rows.append(["brain mask: CT clip after a failed brain extraction", _e(text),
                         "", ""])  # fmt: skip
        elif clip.get("rescue_ineligible_reason"):
            rows.append(["brain mask: CT clip rescue not possible",
                         _e(clip["rescue_ineligible_reason"]), "", ""])  # fmt: skip
        if bm.get("ct_closed_interior_ml") is not None:
            rows.append(["brain mask: CT closed skull interior (open at the skull base)",
                         _num(bm.get("ct_closed_interior_ml"), ".0f", " mL"), "",
                         ""])  # fmt: skip
        if bm.get("ct_interior_ml") is not None:
            cap = bm.get("max_interior_ml")
            cavity = bm.get("ct_cavity_ml") is not None
            regrowth = (f", regrowth {_num(bm['cavity_regrowth_mm'], 'g', ' mm')}"
                        if bm.get("cavity_regrowth_mm") is not None else "")  # fmt: skip
            label = (f"brain mask: CT cranial cavity of the clip (opening "
                     f"{_num(bm.get('cavity_opening_mm'), 'g', ' mm')}{regrowth})" if cavity
                     else "brain mask: CT skull interior of the clip (open at the skull base)")
            rows.append([label, _num(bm.get("ct_interior_ml"), ".0f", " mL"),
                         _expected(cap, "<= ", " mL"),
                         "" if cap is None else _ok(bm["ct_interior_ml"] <= cap)])  # fmt: skip
        check = bm.get("ct_registration_check") or {}
        if check.get("dice") is not None:
            dmin = check.get("min_ct_dice")
            rows.append(["brain mask: CT to T1w registration, Dice of the CT skull interior "
                         "with the tissue-refined mask", _num(check.get("dice"), ".3f"),
                         _expected(dmin, ">= "),
                         "" if dmin is None else _ok(check["dice"] >= dmin)])  # fmt: skip
        start = check.get("start") or {}
        if start.get("chosen") is not None:
            rows.append(["brain mask: CT to T1w registration start (best MI among the "
                         "starts whose CT skull interior reaches the Dice limit)",
                         _e(_start_text(start)), "", ""])  # fmt: skip
        if check.get("ratio") is not None:
            rng = check.get("ct_skull_to_brain_volume_ratio")
            ok = None if not rng else rng[0] <= check["ratio"] <= rng[1]
            skipped = check.get("volume_ratio_checked") is False
            rows.append(["brain mask: CT to T1w registration, CT skull interior / mask volume",
                         _num(check.get("ratio"), ".2f"), _expected(rng),
                         "not checked (rescue)" if skipped else
                         "" if ok is None else _ok(ok)])  # fmt: skip
    seg = qc.get("segmentation", {})
    if seg:
        rows.append(["GM fraction, GM / (GM + WM + CSF), vessels excluded",
                     _num(seg.get("gm_fraction"), ".3f"),
                     _expected(seg.get("gm_fraction_range")), ""])  # fmt: skip
        rows.append(["segmentation method", _e(seg.get("segmentation_method")), "", ""])
        if seg.get("vessels_mm3") is not None:  # the template vessel label
            rows.append(["blood vessels (template label warped to the T1w)",
                         _num(seg.get("vessels_mm3"), ".0f", " mm3"), "", ""])  # fmt: skip
    parts.append(_table(["measure", "value", "expected", "check"], rows, raw=True))
    return "\n".join(parts)


def _head_brain_rows(bv: dict) -> list[list]:
    """The quick registration's affine and the head-versus-brain check
    (``brain_volume_qc.json``; ``brainmask.check_brain_volume``); a key that is absent
    (reused or older anatomy) leaves its row out."""
    rows = []
    brain = bv.get("quick_registration_affine") or {}
    if brain.get("scales_ras"):
        rows.append(["brain extraction: quick registration scales LR, AP, SI and determinant "
                     "(template to T1w)", ", ".join(_num(v, ".3f") for v in brain["scales_ras"])
                     + f"; {_num(brain.get('det'), '.3f')}", "", ""])  # fmt: skip
        rows.append(["brain extraction: largest shear of the quick registration",
                     _num(brain.get("max_abs_shear"), ".3f"), "", ""])  # fmt: skip
    if bv.get("fixed_mask_dilation_mm") is not None:
        rows.append(["brain extraction: fixed mask (template brain dilated by)",
                     _num(bv["fixed_mask_dilation_mm"], "g", " mm"), "", ""])  # fmt: skip
    head = bv.get("head_registration_affine") or {}
    if head.get("det") is not None:
        rows.append(["brain extraction: head registration (unmasked) determinant and "
                     "template mask volume", f"{_num(head['det'], '.3f')}; "
                     f"{_num(bv.get('head_affine_mask_ml'), '.1f', ' mL')}", "", ""])  # fmt: skip
    if brain.get("det") is not None and bv.get("brain_affine_mask_ml") is not None:
        rows.append(["brain extraction: brain registration determinant and template mask "
                     "volume", f"{_num(brain['det'], '.3f')}; "
                     f"{_num(bv['brain_affine_mask_ml'], '.1f', ' mL')}", "", ""])  # fmt: skip
    first_dice, kept_dice = bv.get("head_brain_dice"), bv.get("head_brain_dice_kept")
    if first_dice is not None:
        floor = bv.get("min_head_brain_dice")
        text = f"first start {_num(first_dice, '.3f')}"
        if kept_dice is not None and kept_dice != first_dice:
            text += f", kept {_num(kept_dice, '.3f')}"
        final = first_dice if kept_dice is None else kept_dice
        if floor is None:
            check = ""
        elif final >= floor:
            check = _ok(True) if final == first_dice else "retry"
        else:
            check = _ok(False)
        rows.append(["brain extraction: head / brain mask agreement (Dice)", text,
                     _expected(floor, ">= "), check])  # fmt: skip
    if bv.get("kept_masked_mi") is not None:
        limit = bv.get("max_masked_mi")
        rows.append(["brain extraction: masked MI of the kept start",
                     _num(bv["kept_masked_mi"], ".3f"), _expected(limit, "<= "),
                     "" if limit is None else (
                         _ok(True) if bv["kept_masked_mi"] <= limit else
                         '<span class="text-secondary">advisory</span>')])  # fmt: skip
    label = "brain extraction: head / brain determinant ratio"
    if bv.get("head_brain_det_ratio") is not None:
        ratio, limit = bv["head_brain_det_ratio"], bv.get("max_head_brain_det_ratio")
        check = "" if limit is None else (
            _ok(True) if ratio <= limit else '<span class="text-secondary">advisory</span>')
        rows.append([label, _num(ratio, ".2f"), _expected(limit, "<= "), check])
    elif bv.get("head_brain_check"):
        rows.append([label, _e(bv["head_brain_check"]), "", ""])
    return rows


def _search_row(label: str, found: dict, rotation_advisory: bool = False) -> list:
    """A QC table row for an ``antsAI`` search (``brainmask.search_qc``).

    ``rotation_advisory`` (the brain extraction's search): the check fails on the
    translation boundary only and a rotation beyond the grid shows as "advisory"; a
    record without the split lists (anatomy of an earlier run) is judged on
    ``on_boundary``. Without it (the PET searches) any boundary fails.
    """
    rot = ", ".join(f"{float(a):.1f}" for a in found.get("rotation_xyz_deg") or [])
    off = ", ".join(f"{float(t):.1f}" for t in found.get("translation_offset_mm") or [])
    ranges = ", ".join(f"{float(r):g}" for r in found.get("searched_translation_mm") or [])
    searched = (f"grid +-{_num(found.get('searched_rotation_deg'), 'g')} degrees "
                f"(steps of {_num(found.get('rotation_step_deg'), 'g')}) and +-[{ranges}] mm "
                f"(steps of {_num(found.get('translation_step_mm'), 'g')}); within one step "
                "beyond it passes")  # fmt: skip
    value = f"[{rot}] degrees, [{off}] mm"
    if found.get("boundary"):
        value += " (" + _e("; ".join(found["boundary"])) + ")"
    check = _ok(not found.get("on_boundary"))
    if rotation_advisory and "translation_boundary" in found:
        check = _ok(not found["translation_boundary"])
        if not found["translation_boundary"] and found.get("rotation_boundary"):
            check = '<span class="text-secondary">advisory</span>'
    return [label, value, searched, check]


def _start_rows(found: dict) -> list[list]:
    """The Anatomical QC rows of where the brain extraction's search started
    (``initialisation_search.start`` of ``brain_volume_qc.json``: the head-cap record and
    its ``retry``); none for a record of an earlier run (no ``mode``)."""
    from monkeybiz.workflows.anat.brainmask import kept_plain_header_start

    start = found.get("start")
    if not isinstance(start, dict) or start.get("mode") is None:
        return []
    if start["mode"] == "head_cap":
        text = (f"head cap (centroid of the top "
                f"{_num(start.get('head_cap_depth_mm'), 'g', ' mm')} of the head mask)")
    else:
        text = "centre of mass"
    if start.get("start") == "orientation check pose":
        text += (", after the orientation check pose "
                 f"({_num(start.get('rotation_deg'), '.1f', ' degrees')})")
    if start.get("fallback"):
        text += f" ({start['fallback']})"
    if start.get("start") == "head registration":
        text = (f"the head registration's affine (no search); the start point and crop "
                f"below are the first start's: {text}")

    def point(values):
        return "[" + ", ".join(f"{float(v):.1f}" for v in values) + "]" if values else "n/a"

    rows = [["brain extraction start", _e(text), "", ""],
            ["brain extraction start point (T1w world, RAS mm)",
             point(start.get("start_point_ras")), "", ""]]  # fmt: skip
    if start.get("crop_centre_ras") is not None:
        crop = (f"{_num(start.get('crop_radius_mm'), 'g', ' mm')} around "
                f"{point(start.get('crop_centre_ras'))}")
    else:
        crop = "no crop (the whole image)"
    rows.append(["brain extraction crop radius", crop, "", ""])
    if found.get("start_to_result_mm") is not None:
        rows.append(["brain extraction: distance from the search start to its result",
                     _num(found.get("start_to_result_mm"), ".1f", " mm"), "", ""])  # fmt: skip
    retry = start.get("retry") or {}
    if found.get("full_domain_mi") is not None or "full_domain_mi" in retry:
        # found: the start kept; retry.full_domain_mi: the first start
        first = retry.get("full_domain_mi", found.get("full_domain_mi"))
        text = f"first start {_num(first, '.3f')}"
        if retry.get("retry_won") and start.get("start") == "head registration":
            text += ", retry kept the head registration's affine (no search, not scored)"
        elif retry.get("retry_won"):
            text += f", retry kept {_num(found.get('full_domain_mi'), '.3f')}"
        masked = any(c.get("masked_mi") is not None for c in retry.get("candidates") or [])
        role = "breaks ties" if masked else "ranks the starts"
        rows.append(["brain extraction: full-domain similarity of the search pose (Mattes "
                     f"MI; lower is better, {role})", text, "", ""])  # fmt: skip
    if retry:
        candidates = retry.get("candidates") or []
        if not retry.get("reasons"):
            text, ok = "not needed", True
        elif not candidates:
            text, ok = f"not run (no retry offsets): {'; '.join(retry['reasons'])}", False
        else:
            chosen = candidates[int(retry.get("chosen") or 0)]
            offset = ", ".join(f"{float(v):g}" for v in chosen.get("offset_mm") or [])
            vols = ", ".join(_num(c.get("template_mask_ml"), ".1f") if not c.get("error")
                             else "failed" for c in candidates)  # fmt: skip
            scores = ", ".join(_num(c.get("full_domain_mi"), ".3f") if not c.get("error")
                               else "failed" for c in candidates)  # fmt: skip
            ranked = any(c.get("masked_mi") is not None for c in candidates)
            won = ("the retry from the plain header start (no orientation check pose) kept"
                   if kept_plain_header_start(retry)
                   else "the retry from the head registration's affine kept"
                   if retry.get("retry_won") and chosen.get("start") == "head registration"
                   else f"the retry from the start moved by [{offset}] mm kept"
                   if retry.get("retry_won") else "the first start kept")  # fmt: skip
            if ranked and retry.get("retry_won"):
                won += " (lowest masked MI within the scale range)"
            text = (f"{len(candidates)} starts ({'; '.join(retry['reasons'])}); {won} "
                    f"(warped template mask per start: {vols} mL; full-domain MI: {scores}")
            if ranked:
                masked = ", ".join(_num(c.get("masked_mi"), ".3f") if not c.get("error")
                                   else "failed" for c in candidates)  # fmt: skip
                text += f"; masked MI per start: {masked}"
            if any(c.get("scale_factors") for c in candidates):
                largest = ", ".join(_num(max(c["scale_factors"]), ".3f")
                                    if c.get("scale_factors") else "n/a"
                                    for c in candidates)  # fmt: skip
                text += f"; largest scale factor per start: {largest}"
            text += ")"
            ok = None
        rows.append(["brain extraction retry", _e(text), "",
                     "" if ok is None else _ok(ok)])  # fmt: skip
    return rows


def _orientation_text(oc: dict) -> str:
    """The orientation check's decision in words (``orientation_check`` of
    ``brainmask_qc.json``)."""
    decision = oc.get("decision")
    margin = oc.get("margin")
    margin_text = "" if margin is None else f", margin {_num(margin, '.3f')}"
    if decision == "not checked":
        return "not checked (the header is trusted; --t1w-orientation auto checks it)"
    if decision == "rotated":
        return (f"header corrected: {oc.get('rotation_text')} ({oc.get('description')}; "
                f"R = {oc.get('rotation')}{margin_text})")  # fmt: skip
    if decision == "header":
        return f"header confirmed{margin_text}"
    if decision == "ambiguous":
        return (f"ambiguous, header kept (best pose {oc.get('rotation_text')}"
                f"{margin_text})")  # fmt: skip
    return f"{decision}, header kept"


def _orientation_row(oc: dict) -> list:
    """A QC table row for the T1w orientation check."""
    ok = None if oc.get("decision") == "not checked" else oc.get("decision") == "header"
    check = "" if ok is None else (_ok(True) if ok else
                                   '<span class="text-danger fw-bold">CHECK</span>')  # fmt: skip
    limit = oc.get("min_margin")
    return ["T1w orientation check: the header against the template (24 axis rotations)",
            _e(_orientation_text(oc)),
            "" if limit is None else f"margin >= {_num(limit, 'g')}", check]  # fmt: skip


def _start_text(start: dict) -> str:
    """The chosen start of the CT to T1w registration (``select_ct_start``)."""
    rot = start.get("chosen_rotation_deg") or [0, 0, 0]
    angles = ", ".join(f"{float(a):g}" for a in rot)
    metrics = start.get("metric") or []
    best = metrics[start["chosen"]] if start.get("chosen") is not None and metrics else None
    dice = start.get("dice") or []
    chosen_dice = dice[start["chosen"]] if start.get("chosen") is not None and dice else None
    dice_text = "" if chosen_dice is None else f", Dice {_num(chosen_dice, '.3f')}"
    if len(metrics) == 1:
        return (f"the translation start only (MI {_num(best, '.4f')}{dice_text}; "
                "--ct-starts rotated adds rotated starts)" + _skull_text(start))  # fmt: skip
    return (f"start {start.get('chosen')} of {len(metrics)} (rotation [{angles}] degrees "
            f"about x, y, z; MI {_num(best, '.4f')}{dice_text})" + _skull_text(start))  # fmt: skip


def _skull_text(start: dict) -> str:
    """The bone threshold of the CT skull interior when it is not the first one tried
    (``skull_interior`` of the start record, :func:`~monkeybiz.workflows.pet.ct.
    skull_interior_mask`), and whether any threshold reached the plausible minimum."""
    record = start.get("skull_interior") or {}
    tried = [t for t in record.get("tried") or [] if isinstance(t, dict)]
    if not tried:
        return ""
    text = ""
    if record.get("bone_threshold_hu") != tried[0].get("bone_threshold_hu"):
        text = (f"; skull interior at {_num(record.get('bone_threshold_hu'), 'g')} HU "
                f"({_num(record.get('interior_ml'), '.1f')} mL; "
                f"{_num(tried[0].get('interior_ml'), '.1f')} mL at "
                f"{_num(tried[0].get('bone_threshold_hu'), 'g')} HU)")  # fmt: skip
    minimum, interior = record.get("min_interior_ml"), record.get("interior_ml")
    if minimum is not None and interior is not None and interior < minimum:
        text += (f"; no bone threshold reached the plausible interior of "
                 f"{_num(minimum, 'g')} mL, the largest interior is used")  # fmt: skip
    return text


def _expected(value: Any, prefix: str = "", unit: str = "") -> str:
    """An "expected" cell: ``[lo, hi]`` or a single bound; empty when not recorded."""
    if value is None:
        return ""
    if isinstance(value, list | tuple):
        return f"[{', '.join(_num(v, 'g') for v in value)}]{unit}"
    return f"{prefix}{_num(value, 'g')}{unit}"


def _ok(flag: Any) -> str:
    if flag is None:
        return ""
    return ('<span class="text-success">pass</span>' if flag
            else '<span class="text-danger fw-bold">FAIL</span>')  # fmt: skip


def brainmasksummary_html(logs: SubjectLogs) -> str:
    """The line under the Brain mask panel: the T1w orientation check, the volumes before
    and after each refinement step, what each removed, and the guard decisions
    (``brainmask_qc.json``)."""
    bm = _stage_of(logs, "anat_preproc_wf").get("brainmask", {})
    if not bm:
        return _alert("secondary", "No brain-mask refinement was recorded (the anatomical "
                      "stage did not finish, or the anatomy predates the refinement).")
    tissue = bm.get("tissue") or {}
    ct = bm.get("ct")
    record = bm.get("ct_record") or {}

    def step(name: str, s: dict, removed: str) -> str:
        text = (f"{name}: {_num(s.get('before_ml'), '.1f')} to "
                f"{_num(s.get('after_ml'), '.1f')} mL, removed "
                f"{_num(s.get('removed_frac'), '.3f')}{removed}")  # fmt: skip
        if s.get("accepted"):
            return text + " (applied)"
        return (text + ' <span class="text-danger fw-bold">(not used: '
                f'{_e(s.get("reason"))})</span>')  # fmt: skip

    orientation = bm.get("orientation_check") or {}
    prefix = []
    if orientation:
        text = f"T1w orientation: {_e(_orientation_text(orientation))}."
        if orientation.get("decision") in {"rotated", "ambiguous", "failed"}:
            text = f'<span class="text-danger fw-bold">{text}</span>'
        prefix.append(text)
    parts = [
        *prefix,
        f"Template mask {_num(bm.get('template_mask_ml'), '.1f')} mL (blue contour); "
        f"final brain mask {_num(bm.get('brain_mask_ml'), '.1f')} mL (red contour), "
        f"{_num(bm.get('brain_mask_removed_frac'), '.3f')} of the template mask removed and "
        f"{_num(bm.get('brain_mask_added_frac'), '.3f')} added.",
        step("Tissue refinement", tissue,
             f", added {_num(tissue.get('added_frac'), '.3f')}") + ".",
    ]
    if ct is None:
        parts.append(f"CT skull clip: not run ({_e(bm.get('no_ct_reason') or 'no CT')}).")
    else:
        gap = record.get("ct_t1w_gap_years")
        when = f", {_num(gap, '.1f')} years from the T1w" if gap is not None else ""
        removed = f" ({_num(ct.get('removed_ml'), '.1f')} mL)"
        if ct.get("cavity_ml") is not None:
            regrown = (f", regrown by {_num(ct['cavity_regrowth_mm'], 'g')} mm,"
                       if ct.get("cavity_regrowth_mm") is not None else "")  # fmt: skip
            interior = (f"{removed} outside the cranial cavity of "
                        f"{_num(ct.get('cavity_ml'), '.1f')} mL (an opening of "
                        f"{_num(ct.get('cavity_opening_mm'), 'g')} mm{regrown} separated it "
                        "from the "
                        f"{_num(ct.get('closed_interior_ml'), '.0f')} mL closed skull "
                        "interior)")  # fmt: skip
        elif ct.get("closed_interior_ml") is not None:
            interior = (f"{removed} outside the closed skull interior of "
                        f"{_num(ct.get('closed_interior_ml'), '.0f')} mL (no cranial cavity: "
                        f"{_e(ct.get('cavity_reason') or 'cavity_opening_mm 0')})")  # fmt: skip
        else:  # a clip recorded before the cranial cavity
            interior = ""
        name = (f"CT skull clip ({_code(record.get('ct_file'))}, "
                f"{_e(record.get('ct_choice'))}{when})")  # fmt: skip
        parts.append(step(name, ct, interior) + ".")
    return _alert("info", " ".join(parts))


def segmentation_html(logs: SubjectLogs) -> str:
    """The segmentation method, with a banner when the template-prior fallback was used."""
    seg = _stage_of(logs, "anat_preproc_wf").get("segmentation", {})
    method = seg.get("segmentation_method")
    if method is None:
        return _alert("warning", "The segmentation method was not recorded.")
    if method == "template-prior":
        reason = seg.get("fallback_reason") or seg.get("atropos_error") or "not recorded"
        return _alert("warning",
            "<strong>Template-prior fallback.</strong> The tissue segmentation below is "
            "the species template's tissue priors warped to the T1w, not an Atropos "
            f"segmentation of this T1w. Reason: {_e(reason)}. Template-prior GM fraction "
            f"{_num(seg.get('gm_fraction'), '.3f')}.")  # fmt: skip
    return _alert("info", f"Segmentation method: <strong>{_e(method)}</strong> "
                  f"(GM fraction {_num(seg.get('gm_fraction'), '.3f')}).")  # fmt: skip


def hmc_ran(logs: SubjectLogs, series: Series) -> bool:
    """Whether the report has a Head motion section for ``series``.

    Only when HMC ran: the HMC QC says ``hmc_applied``, or HMC was requested
    (``workflow.hmc_off`` false) and the stage wrote no QC (it did not finish; the
    section says so). With HMC off the Summary carries one line instead.
    """
    hmc = _stage_of(logs, "hmc_wf", series)
    if hmc:
        return bool(hmc.get("hmc_applied"))
    return logs.get("workflow", "hmc_off", default=True) is False


def hmcsummary_html(logs: SubjectLogs, series: Series) -> str:
    """Head motion (HMC ran): the HMC settings, FD statistics against the settings'
    threshold and, collapsed, the estimated rigid parameters of every frame."""
    from monkeybiz.interfaces.reports import fd_summary

    hmc = _stage_of(logs, "hmc_wf", series)
    threshold = logs.settings.get("fd_threshold_mm")
    parts = []
    if not hmc:
        parts.append(_alert("warning", "The head-motion stage did not finish or wrote no QC."))
    else:
        parts.append(_alert("info",
            "<strong>Head motion correction was applied</strong> ("
            + ("ANTs engine, PETPrep's robust-template procedure"
               if hmc.get("engine") == "ants" else "PETPrep's HMC")
            + ": FWHM "
            f"{_num(hmc.get('fwhm_mm'), 'g', ' mm')}, estimation from "
            f"{_num(hmc.get('start_time_s'), 'g', ' s')}, first estimated frame "
            f"{_e(hmc.get('first_estimated_frame'))}, initial frame {_e(hmc.get('init_frame'))})."
        ))  # fmt: skip
    confounds = series.derivative(logs.output_dir, "desc-confounds_timeseries.tsv")
    if confounds.is_file() and threshold is not None:
        starts, durations = _frames(_pet_metadata(logs, series))
        st = fd_summary(str(confounds), durations, float(threshold))
        parts.append(_table(["measure", "value"], [
            ["FD threshold (setting fd_threshold_mm)", _num(st["threshold_mm"], "g", " mm")],
            ["frames above the threshold",
             f"{st['n_above']} of {st['n_frames']} ({st['pct_above']:.1f} %)"],
            ["time above the threshold (cumulative)",
             _num(st["s_above"], ".0f", " s") if st["s_above"] is not None
             else "n/a (no frame timing, or not one duration per confounds row)"],
            ["maximum FD (frames 2 to N; frame 1 has no FD)", _num(st["fd_max"], ".3f", " mm")],
            ["mean FD (frames 2 to N)", _num(st["fd_mean"], ".3f", " mm")],
        ]))  # fmt: skip
        parts.append(motion_parameters_html(confounds, starts, durations))
    else:
        parts.append(_alert("secondary", "No confounds file: FD statistics need "
                            "<code>--level full</code> and at least three frames."))  # fmt: skip
    return "\n".join(parts)


def motion_parameters_html(
    confounds: Path, starts: list[float], durations: list[float]
) -> str:
    """The estimated rigid parameters per frame from the confounds TSV, collapsed.

    Translations in mm and rotations in degrees (the TSV has radians), with the frame's
    start and mid time when the frame timing matches the confounds rows, and FD.
    """
    import math

    rows_in = _tsv_rows(confounds)
    timed = len(starts) == len(durations) == len(rows_in)
    rows = []
    for k, r in enumerate(rows_in):
        cells = [k + 1]
        cells += ([_num(starts[k], ".0f"), _num((starts[k] + durations[k] / 2) / 60, ".2f")]
                  if timed else ["n/a", "n/a"])  # fmt: skip
        for col in ("trans_x", "trans_y", "trans_z"):
            cells.append(_num(_float(r.get(col)), ".3f"))
        for col in ("rot_x", "rot_y", "rot_z"):
            rad = _float(r.get(col))
            cells.append(_num(None if rad is None else math.degrees(rad), ".3f"))
        cells.append(_num(_float(r.get("framewise_displacement")), ".3f"))
        rows.append(cells)
    table = _table(["frame", "start (s)", "mid (min)", "trans x (mm)", "trans y (mm)",
                    "trans z (mm)", "rot x (deg)", "rot y (deg)", "rot z (deg)", "FD (mm)"],
                   rows)  # fmt: skip
    return (f"<details><summary>Estimated rigid parameters per frame ({len(rows)} frames, "
            "from <code>desc-confounds_timeseries.tsv</code>)</summary>"
            f"{table}</details>")  # fmt: skip


#: How each petref strategy is named in the report (``PetrefStrategy`` of the sidecar).
PETREF_NAMES = {
    "twa": "time-weighted average of the whole scan",
    "sum": "sum of all frames",
    "first5min": "time-weighted average of the first 5 min (PETPrep's first5min)",
    "template": "the head-motion correction template",
}


def petref_description(logs: SubjectLogs, series: Series) -> str:
    """The PET reference in words, from the petref sidecar (``PetrefStrategy``,
    ``PetrefWindowMin``) or, without one, the petref QC: "time-weighted average, 0 to
    5 min" for ``twa-window``."""
    meta = _read_json(series.derivative(logs.output_dir, "desc-hmc_petref.json"))
    qc = _stage_of(logs, "petref_wf", series)
    strategy = meta.get("PetrefStrategy") or qc.get("strategy_used")
    window = meta.get("PetrefWindowMin") or qc.get("window_min")
    if strategy == "twa-window" and window and len(window) == 2:
        return f"time-weighted average, {float(window[0]):g} to {float(window[1]):g} min"
    if strategy is None:
        return "not recorded"
    return PETREF_NAMES.get(strategy, str(strategy))


def petref_line(logs: SubjectLogs, series: Series) -> str:
    """The line naming the PET reference above the panels that show it."""
    return (f"<p>PET reference: {_e(petref_description(logs, series))} (the image shown "
            "in the panels below).</p>")  # fmt: skip


def coregsummary_html(logs: SubjectLogs, series: Series) -> str:
    """Coregistration: initial versus final (centroid displacement and rotation), Dice,
    and the CT frame-of-reference check (CT skull-interior centroid displacement)."""
    coreg = _stage_of(logs, "pet_coreg_wf", series)
    ct = _stage_of(logs, "ct_coreg_wf", series)
    parts = [petref_line(logs, series)]
    if not coreg:
        parts.append(_alert("warning", "The coregistration stage did not finish or wrote "
                            "no QC."))  # fmt: skip
    else:
        dice = coreg.get("dice_ct_skull_interior_t1w_mask")
        min_dice = _float(coreg.get("min_ct_dice"))
        ratio = _float(coreg.get("ct_skull_to_t1w_brain_ratio"))
        ratio_range = coreg.get("ct_skull_to_brain_volume_ratio")
        rot = _float(coreg.get("initial_to_final_rotation_deg"))
        max_rot = _float(coreg.get("max_initial_to_final_deg"))
        contrast = _float(coreg.get("contrast_ratio"))
        contrast_min = _float(coreg.get("contrast_min"))
        rows = [
            ["initialisation", _e(coreg.get("initialisation")), "", ""],
            ["centroid displacement, initial to final (the T1w brain-mask centroid under "
             "the initial and the final transform)",
             _num(coreg.get("initial_to_final_translation_mm"), ".2f", " mm"), "", ""],
            ["initial to final: rotation",
             _num(coreg.get("initial_to_final_rotation_deg"), ".2f", " degrees"),
             f"<= {max_rot:g} degrees" if max_rot is not None else "",
             _ok(rot <= max_rot) if rot is not None and max_rot is not None else ""],
            ["contrast: mean PET inside the T1w brain mask / mean in the 2-voxel shell "
             "around it (catches a registration that missed the brain, not a 1 to 2 cm "
             "error)",
             _num(contrast, ".3f"),
             f">= {contrast_min:g}" if contrast_min is not None else "",
             _ok(contrast >= contrast_min)
             if contrast is not None and contrast_min is not None else ""],
            ["Dice, CT skull interior (via CT to T1w) and T1w brain mask",
             _num(dice, ".3f") if dice is not None else "n/a (no CT initialisation)",
             f">= {min_dice:g}" if min_dice is not None else "",
             _ok(dice >= min_dice) if dice is not None and min_dice is not None else ""],
        ]  # fmt: skip
        if ratio is not None:
            lo, hi = (ratio_range or [None, None])[:2]
            rows.append([
                "CT skull interior volume / T1w brain mask volume (a CT of another animal "
                "rarely matches)",
                f"{ratio:.2f} ({_num(coreg.get('ct_skull_interior_ml_t1w'), '.1f', ' mL')} / "
                f"{_num(coreg.get('t1w_brain_ml'), '.1f', ' mL')})",
                f"[{lo:g}, {hi:g}]" if lo is not None else "",
                _ok(lo <= ratio <= hi) if lo is not None else "",
            ])  # fmt: skip
        ms = coreg.get("multistart")
        if isinstance(ms, dict):
            mm, deg = _float(ms.get("disagreement_mm")), _float(ms.get("disagreement_deg"))
            lim_mm, lim_deg = _float(ms.get("max_mm")), _float(ms.get("max_deg"))
            ok = None
            if None not in (mm, deg, lim_mm, lim_deg):
                ok = mm <= lim_mm and deg <= lim_deg
            rows.append([
                "multi-start agreement (no CT): largest disagreement of the registrations "
                f"restarted +-{_num(ms.get('shift_mm'), 'g')} mm and "
                f"+-{_num(ms.get('rot_deg'), 'g')} degrees away",
                f"{_num(mm, '.2f', ' mm')}, {_num(deg, '.2f', ' degrees')}",
                f"<= {_num(lim_mm, 'g', ' mm')}, {_deg(lim_deg)}",
                _ok(ok)])  # fmt: skip
        if coreg.get("dof") == "affine":
            lo, hi = (coreg.get("affine_scale_range") or [None, None])[:2]
            for label, key in (("PET to T1w", "scale_factors"),
                               ("CT to T1w", "ct_to_t1w_scale_factors")):  # fmt: skip
                factors = coreg.get(key)
                if not factors:
                    continue
                ok = None if lo is None else all(lo <= float(f) <= hi for f in factors)
                rows.append([
                    f"affine {label}: scale factors (singular values of the linear part; "
                    "--coreg-dof affine)",
                    ", ".join(f"{float(f):.3f}" for f in factors),
                    f"[{lo:g}, {hi:g}]" if lo is not None else "", _ok(ok)])  # fmt: skip
        found = coreg.get("initialisation_search")
        if isinstance(found, dict):
            rows.append(_search_row(
                "antsAI search (no CT): rotation about x, y, z and translation from the "
                "centre-of-mass start", found))  # fmt: skip
        parts.append(_table(["measure", "value", "expected", "check"], rows, raw=True))
    if ct:
        passed = ct.get("assertion_passed")
        rows = [
            ["image registered to the CT (frame check)",
             _e({"twa": "time-weighted average of the whole scan"}.get(
                 ct.get("FrameCheckImage"), ct.get("FrameCheckImage") or "PET reference"))],
            ["mode requested (setting ct.frame_of_reference)", _e(ct.get("mode_requested"))],
            ["mode used", _e(ct.get("mode_used"))],
            ["PET to CT registration from identity (translation of the CT skull-interior "
             "centroid, rotation)",
             f"{_num(ct.get('header_residual_mm'), '.2f', ' mm')}, "
             f"{_num(ct.get('header_residual_deg'), '.2f', ' degrees')} (tolerance "
             f"{_num(ct.get('tolerance_mm'), 'g', ' mm')}, "
             f"{_deg(ct.get('tolerance_deg'))})"],
            ["shared frame of reference assertion",
             "n/a" if passed is None else _ok(passed)],
            ["CT skull interior volume", _num(ct.get("ct_skull_interior_ml"), ".1f", " mL")],
        ]  # fmt: skip
        start = ct.get("ct_to_t1w_start", "absent")
        if isinstance(start, dict) and start.get("chosen") is not None:
            start_text = _e(_start_text(start))
        elif start is None:
            start_text = "the anatomical stage's registration (see Anatomical QC)"
        else:
            start_text = "not recorded"
        rows.append(["CT to T1w registration start (best MI among the starts whose CT skull "
                     "interior reaches the Dice limit)", start_text])  # fmt: skip
        parts.append(_h("CT"))
        parts.append(_table(["measure", "value"], rows, raw=True))
    elif coreg:
        parts.append(_alert("secondary", "No CT was used for this series (no CT file, "
                            "--no-ct-init, or the setting ct.available false)."))  # fmt: skip
    return "\n".join(parts)


def _tsv_rows(path: Path) -> list[dict]:
    import csv

    if not path.is_file():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if out != out else out


def _coverage_json(logs: SubjectLogs, series: Series, name: str) -> dict:
    """The coverage JSON of an atlas or reference region ``name`` (empty when absent)."""
    for rest in (f"desc-preproc_seg-{name}_coverage.json", f"label-{name}_desc-ref_coverage.json"):
        meta = _read_json(series.derivative(logs.output_dir, rest))
        if meta:
            return meta
    return {}


def reference_coverage_keys(logs: SubjectLogs, series: Series, cov: dict) -> list[str]:
    """The keys of a coverage QC summary that are reference regions, not atlases.

    The run's ``workflow.ref_mask_name`` (configuration snapshot); without a snapshot,
    the keys that have a reference-region coverage JSON
    (``label-<name>_desc-ref_coverage.json``).
    """
    refs = logs.get("workflow", "ref_mask_name", default=None)
    if refs:
        return [k for k in cov if k in refs]
    return [
        k for k in cov
        if series.derivative(logs.output_dir, f"label-{k}_desc-ref_coverage.json").is_file()
    ]  # fmt: skip


def coverage_html(logs: SubjectLogs, series: Series) -> str:
    """Coverage: per-atlas summary and the regions the pipeline flagged.

    The coverage rule is applied once, by the pipeline
    (:func:`~monkeybiz.workflows.pet.atlases_to_pet.compute_coverage`): the counts come
    from the coverage summary in ``qc.json`` (``n_flagged``, ``n_absent``) and the
    flagged regions from each coverage JSON's ``Warnings``, never recomputed here.
    """
    cov = _stage_of(logs, "atlases_to_pet_wf", series)
    sets = logs.settings
    parts = [petref_line(logs, series), _dl([
        ("Atlas thresholds (settings)",
         f"coverage fraction >= {_num(sets.get('coverage_min_frac'), 'g')}, PET voxels "
         f">= {_num(sets.get('min_pet_voxels'), 'g')}"),
        ("Reference-region thresholds (settings)",
         f"coverage fraction >= {_num(sets.get('reference_coverage_min_frac'), 'g')}, "
         f"PET voxels >= {_num(sets.get('reference_min_pet_voxels'), 'g')}"),
    ])]  # fmt: skip
    if not cov:
        parts.append(_alert("warning", "No coverage QC (the atlas stage did not finish, "
                            "or --level is below resampling)."))  # fmt: skip
        return "\n".join(parts)
    summary = {k: v for k, v in cov.items() if isinstance(v, dict)}
    parts.append(_table(["atlas or reference region", "regions", "flagged", "absent",
                         "lowest coverage", "PET volume"],
                        [[k, v.get("n_regions"), v.get("n_flagged"), v.get("n_absent"),
                          _num(v.get("min_coverage_frac"), ".3f"),
                          _num(v.get("volume_mm3_pet"), ".0f", " mm3")]
                         for k, v in summary.items()]))  # fmt: skip
    refs = set(reference_coverage_keys(logs, series, summary))
    # Atlases only: a reference region has its own table (a cerebellum outside the FOV
    # would otherwise count once for its atlas label and once as a reference region).
    n_flagged = sum(int(v.get("n_flagged") or 0) for k, v in summary.items() if k not in refs)
    messages = [[name, w] for name in summary
                for w in _coverage_json(logs, series, name).get("Warnings", [])]  # fmt: skip
    if n_flagged:
        parts.append(_alert("warning", f"{n_flagged} atlas region(s) below the coverage "
                            "thresholds (listed with their numbers below; reference "
                            "regions are checked in their own table)."))  # fmt: skip
    else:
        parts.append(_alert("success", "Every atlas region passes the coverage thresholds."))
    if messages:
        parts.append(_table(["atlas or reference region", "warning (coverage JSON)"],
                            messages))  # fmt: skip
    return "\n".join(parts)


def _ref_thresholds(logs: SubjectLogs, series: Series, ref: str) -> tuple:
    """The coverage thresholds a reference region was checked against.

    Those recorded in its coverage JSON (``CoverageMinFrac``, ``MinPetVoxels``), else the
    settings' reference thresholds.
    """
    meta = _read_json(series.derivative(logs.output_dir, f"label-{ref}_desc-ref_coverage.json"))
    sets = logs.settings
    frac = _float(meta.get("CoverageMinFrac"))
    vox = _float(meta.get("MinPetVoxels"))
    if frac is None:
        frac = _float(sets.get("reference_coverage_min_frac"))
    if vox is None:
        vox = _float(sets.get("reference_min_pet_voxels"))
    return frac, vox


def ref_region_failed(logs: SubjectLogs, series: Series, ref: str) -> bool:
    """Whether a reference region failed its volume or coverage check, so its TAC
    roughness is not judged (the pipeline suppresses its roughness warning).

    ``failed_checks`` of the ``ref_tacs_wf`` QC; without it, the region's volume check
    (``refmasks_wf``) or coverage check (``atlases_to_pet_wf``).
    """
    rq = _stage_of(logs, "ref_tacs_wf", series).get(ref)
    if isinstance(rq, dict) and "failed_checks" in rq:
        return bool(rq["failed_checks"])
    qc = _stage_of(logs, "refmasks_wf").get(ref)
    if isinstance(qc, dict):
        vol, minimum = _float(qc.get("volume_mm3")), _float(qc.get("min_volume_mm3"))
        if vol is not None and minimum is not None and vol < minimum:
            return True
    cov = _stage_of(logs, "atlases_to_pet_wf", series).get(ref)
    return isinstance(cov, dict) and int(cov.get("n_flagged", 0) or 0) > 0


#: The roughness cell of a region that failed its checks (:func:`ref_region_failed`).
ROUGHNESS_FAILED = "n/a (region failed)"


def refregions_html(logs: SubjectLogs, series: Series) -> str:
    """Reference regions: T1w volume, PET volume and voxels, coverage, minimum volume.

    The coverage check is the pipeline's (``n_flagged`` of the region in the coverage
    summary of ``qc.json``), not recomputed; the thresholds shown are those recorded in
    the region's coverage JSON (:func:`_ref_thresholds`).
    """
    refs = _stage_of(logs, "refmasks_wf")
    cov_qc = _stage_of(logs, "atlases_to_pet_wf", series)
    rough_qc = _stage_of(logs, "ref_tacs_wf", series)
    names = list(logs.get("workflow", "ref_mask_name", default=[]) or refs)
    min_frac = min_vox = None
    rows = []
    failed = []
    empty = []
    for ref in names:
        qc = refs.get(ref, {}) if isinstance(refs.get(ref), dict) else {}
        cov = _tsv_rows(series.derivative(logs.output_dir, f"label-{ref}_desc-ref_coverage.tsv"))
        c = cov[0] if cov else {}
        vol = _float(qc.get("volume_mm3")) or _float(c.get("volume-mm3-anat"))
        minimum = _float(qc.get("min_volume_mm3"))
        check = "" if minimum is None or vol is None else _ok(vol >= minimum)
        frac, vox = _float(c.get("coverage-frac")), _float(c.get("n-voxels-pet"))
        min_frac, min_vox = _ref_thresholds(logs, series, ref)
        summary = cov_qc.get(ref) if isinstance(cov_qc.get(ref), dict) else {}
        cov_check = ""
        if c and _float(c.get("volume-mm3-anat")) == 0.0:
            # Empty in T1w space: not a coverage problem (the coverage rule and the group
            # table skip it too); its TAC is n/a.
            cov_check = '<span class="text-danger fw-bold">empty in T1w space</span>'
            empty.append(ref)
        elif summary.get("n_flagged") is not None:
            covered = int(summary["n_flagged"]) == 0
            cov_check = _ok(covered)
            if not covered:
                failed.append(ref)
        elif c:
            cov_check = "n/a (no coverage summary)"
        rq = rough_qc.get(ref) if isinstance(rough_qc.get(ref), dict) else {}
        rough, rough_max = _float(rq.get("roughness")), _float(rq.get("max"))
        rough_text = _num(rough, ".3f")
        if rough is not None and ref_region_failed(logs, series, ref):
            rough_text = ROUGHNESS_FAILED  # one message for one fact: the check above
        elif rough is not None and rough_max is not None:
            # An advisory, not a failure (warning_tier): no red FAIL.
            rough_text += (" " + _ok(True) if rough <= rough_max else
                           ' <span class="text-warning fw-bold">above the limit '
                           "(advisory)</span>")  # fmt: skip
        rows.append([_e(ref), _num(vol, ".1f"),
                     _num(minimum, "g") if minimum is not None else "-",
                     check, _num(c.get("volume-mm3-pet"), ".1f"),
                     _num(vox, ".0f"), _num(frac, ".3f"), cov_check, rough_text])
    if not rows:
        return _alert("secondary", "No reference region was built.")
    parts = []
    if failed:
        parts.append(_alert("danger",
            f"<strong>Reference region(s) not covered by the PET field of view:</strong> "
            f"{_e(', '.join(failed))} (coverage fraction below {_num(min_frac, 'g')} or "
            f"fewer than {_num(min_vox, 'g')} PET voxels, the reference-region thresholds "
            "of the settings). Their TACs below come from too few voxels and should "
            "not be used; the TAC figures draw them dashed."))  # fmt: skip
    if empty:
        parts.append(_alert("warning",
            f"<strong>Reference region(s) empty in T1w space:</strong> "
            f"{_e(', '.join(empty))}. The region has no voxel in the anatomical mask "
            "(see the Anatomical warnings); its TAC is undefined (n/a)."))  # fmt: skip
    parts.append(_table(["reference region", "T1w volume (mm3)", "minimum (mm3)", "check",
                         "PET volume (mm3)", "PET voxels", "coverage", "coverage check",
                         "TAC roughness"],
                        rows, raw=True))  # fmt: skip
    after = next((_float(v.get("after_s")) for v in rough_qc.values() if isinstance(v, dict)),
                 None)  # fmt: skip
    limit = next((_float(v.get("max")) for v in rough_qc.values() if isinstance(v, dict)),
                 None)  # fmt: skip
    if after is not None:
        parts.append(f"<p>TAC roughness: RMS of the second differences of the reference TAC "
                     f"over its mean, frames after {after:g} s from InjectionStart (maximum "
                     f"{_num(limit, 'g')}, settings.late_frames.max_roughness); n/a with "
                     "fewer than three such frames. Above the maximum it is an advisory, "
                     "not a warning: the reference TAC can be smoothed before modelling, "
                     "and a reference region is often not used when blood data exist.</p>"
                     )  # fmt: skip
    return "\n".join(parts)


def _svg_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    """Round tick values covering ``[lo, hi]`` (about ``n`` of them)."""
    import math

    span = hi - lo if hi > lo else abs(hi) or 1.0
    raw = span / max(n - 1, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    first = math.ceil(lo / step) * step
    return [first + k * step for k in range(int((hi - first) / step + 1e-9) + 1)]


def brainmean_svg(frames: list[dict], after_s: float | None, flagged: list) -> str:
    """A small inline SVG of the whole-brain mean per frame against the frame midpoint.

    The late window (midpoint after ``after_s``) is shaded and flagged frames are red
    circles.
    """
    pts = [(float(f["mid_time_s"]) / 60, float(f["brain_mean"]), int(f["frame"]))
           for f in frames if f.get("brain_mean") is not None]  # fmt: skip
    if len(pts) < 2:
        return ""
    w, h, left, right, top, bottom = 640, 220, 64, 12, 10, 36
    x_max = max(p[0] for p in pts) * 1.02 or 1.0
    y_max = max(p[1] for p in pts) * 1.05 or 1.0
    y_min = min(0.0, min(p[1] for p in pts))

    def x(v: float) -> float:
        return left + (w - left - right) * v / x_max

    def y(v: float) -> float:
        return top + (h - top - bottom) * (1 - (v - y_min) / (y_max - y_min))

    out = [f'<svg viewBox="0 0 {w} {h}" style="max-width: {w}px; width: 100%;" '
           'role="img" aria-label="whole-brain mean per frame" font-size="11">']
    if after_s is not None and after_s / 60 < x_max:
        out.append(f'<rect x="{x(after_s / 60):.1f}" y="{top}" '
                   f'width="{x(x_max) - x(after_s / 60):.1f}" height="{h - top - bottom}" '
                   'fill="#eef3fb"><title>late frames</title></rect>')
    for v in _svg_ticks(0, x_max):
        out.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{h - bottom}" '
                   f'y2="{h - bottom + 4}" stroke="#555"/><text x="{x(v):.1f}" '
                   f'y="{h - bottom + 16}" text-anchor="middle">{v:g}</text>')
    for v in _svg_ticks(y_min, y_max / 1.05):
        out.append(f'<line x1="{left - 4}" x2="{left}" y1="{y(v):.1f}" y2="{y(v):.1f}" '
                   f'stroke="#555"/><text x="{left - 6}" y="{y(v) + 4:.1f}" '
                   f'text-anchor="end">{v:.4g}</text>')
    out.append(f'<line x1="{left}" x2="{w - right}" y1="{h - bottom}" y2="{h - bottom}" '
               f'stroke="#555"/><line x1="{left}" x2="{left}" y1="{top}" '
               f'y2="{h - bottom}" stroke="#555"/>')
    out.append(f'<text x="{(left + w - right) / 2:.0f}" y="{h - 4}" '
               'text-anchor="middle">frame midpoint (min)</text>')
    line = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b, _ in pts)
    out.append(f'<polyline points="{line}" fill="none" stroke="#1f5fa8" stroke-width="1.5"/>')
    for a, b, f in pts:
        bad = f in flagged
        out.append(f'<circle cx="{x(a):.1f}" cy="{y(b):.1f}" r="{3.5 if bad else 2}" '
                   f'fill="{"#c0392b" if bad else "#1f5fa8"}"><title>frame {f}, '
                   f'{a:.1f} min: {b:.4g}</title></circle>')
    out.append("</svg>")
    return "".join(out)


def brainmean_html(logs: SubjectLogs, series: Series) -> str:
    """The whole-brain mean per frame (the frame-anomaly QC, the values of the whole-brain
    TAC file) with the step check."""
    fa = _stage_of(logs, "frame_anomaly", series)
    if not fa:
        return _alert("secondary", "No frame-anomaly QC for this series (a single "
                      "frame).")  # fmt: skip
    frames = [f for f in fa.get("frames") or [] if isinstance(f, dict)]
    flagged = list(fa.get("flagged_frames") or [])
    after = _float(fa.get("after_s"))
    injection = _float(fa.get("injection_start_s")) or 0.0
    shade = None if after is None else after + injection  # the axis is time from TimeZero
    parts = [brainmean_svg(frames, shade, flagged)]
    # "units" is the TAC units
    units = fa.get("units") or _pet_metadata(logs, series).get("Units", "PET units")
    from monkeybiz.workflows.pet.tacs import WHOLEBRAIN_LABEL, ref_tacs_name

    tac = series.derivative(logs.output_dir, ref_tacs_name(WHOLEBRAIN_LABEL))
    text = (f"Mean of the series inside the T1w brain mask on the PET grid, per frame "
            f"({_e(units)})"
            + (f", the whole-brain TAC {_code(tac.name)}" if tac.is_file() else "")
            + f"; late frames (midpoint after {_num(after, 'g', ' s')} from "
            "InjectionStart, settings.late_frames.after_s) shaded. ")  # fmt: skip
    if flagged:
        text += (f"Frame(s) {_e(', '.join(str(f) for f in flagged))} (red) are more than "
                 f"{_num(_float(fa.get('max_step_frac')), 'g')} off the value their "
                 "neighbouring late frames predict. ")  # fmt: skip
    elif "max_step_frac" in fa:
        text += "No late frame jumps from the local trend. "
    parts.append(_alert("warning" if flagged else "success", text))
    return "\n".join(p for p in parts if p)


def _duration(seconds: Any) -> str:
    s = _float(seconds)
    if s is None:
        return "n/a"
    m, sec = divmod(int(round(s)), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{sec:02d}" if h else f"{m:d}:{sec:02d}"


def diagnostics_html(logs: SubjectLogs) -> str:
    """Diagnostics: crash files, log-only notes, paths, environment, wall time per stage,
    full config."""
    get = logs.get
    env = get("environment", default={}) or {}
    nip = get("nipype", default={}) or {}
    ex = get("execution", default={}) or {}
    parts = []
    crashes = logs.crash_files()
    parts.append(_h("Crash files"))
    if crashes:
        parts.append(_alert("danger", f"{len(crashes)} crash file(s):"))
        parts.append("<ul>" + "".join(f"<li>{_code(c)}</li>" for c in crashes) + "</ul>")
    else:
        parts.append(_alert("success", "No crash file."))

    log_only = {k: v for k, v in _session_messages(logs).items() if is_log_only(*k)}
    if log_only:
        parts.append(_h("Log-only notes"))
        rows = [[k[0], k[1], ", ".join(v)] for k, v in log_only.items()]
        parts.append(_table(["stage", "note (in warnings.json, not a warning)", "sessions"],
                            rows))  # fmt: skip

    parts.append(_h("Paths"))
    work_now = logs.snapshot_path
    parts.append(_dl([
        ("Output directory (this report)", _code(logs.output_dir)),
        ("Output directory (recorded)", _code(ex.get("output_dir", "not recorded"))),
        ("Working directory (recorded)", _code(ex.get("work_dir", "not recorded"))),
        ("Configuration snapshot (config.toml)",
         _code(work_now) if work_now else "not found"),
        ("Snapshot copy in the log folder",
         ", ".join(_code(p) for p in logs.snapshot_copies) or "none"),
        ("Crash folder", _code(logs.crash_dir) if logs.crash_dir else "unknown"),
        ("Raw BIDS dataset", _code(ex.get("bids_dir", "not recorded"))),
        ("Nipype log folder", _code(ex.get("log_dir", "not recorded"))),
    ], raw=True))  # fmt: skip

    parts.append(_h("Environment"))
    plugin_args = nip.get("plugin_args", {}) or {}
    parts.append(_dl([
        ("Host", env.get("hostname", "not recorded")),
        ("CPUs available", env.get("cpu_count", "?")),
        ("Free memory at start", _num(env.get("free_mem"), ".1f", " GB")),
        ("Memory overcommit", f"{env.get('overcommit_policy', '?')} "
                              f"(limit {env.get('overcommit_limit', '?')})"),
        ("Execution environment", env.get("exec_env", "?")
         + (f", Docker {env['exec_docker_version']}" if env.get("exec_docker_version") else "")),
        ("Nipype plugin", f"{nip.get('plugin', '?')} "
                          f"({', '.join(f'{k}={v}' for k, v in plugin_args.items())})"),
        ("Processes (--nprocs)", nip.get("nprocs", "?")),
        ("Threads per process (--omp-nthreads)", nip.get("omp_nthreads", "?")),
        ("Memory limit (--mem)", _num(nip.get("memory_gb"), "g", " GB")
         if nip.get("memory_gb") else "none"),
        ("Resource monitor", "on" if nip.get("resource_monitor") else
         "off (no peak memory per stage; --resource-monitor turns it on)"),
        ("Stop on first crash", nip.get("stop_on_first_crash", "?")),
        ("Random seeds", ", ".join(f"{k} {v}" for k, v in (get("seeds", default={}) or
                                                           {}).items()) or "not recorded"),
    ]))  # fmt: skip

    parts.append(_h("Wall time per stage"))
    for s in logs.sessions:
        t = s.timings
        label = f"ses-{s.session}" if s.session else "subject (anatomy only)"
        if not t:
            parts.append(_alert("warning", f"{_e(label)}: no timings.json."))
            continue
        head = (f"<p><strong>{_e(label)}</strong>: started {_e(t.get('run_start', '?'))}, "
                f"run wall time {_duration(t.get('run_wall_s'))}"
                + (' <span class="badge bg-danger">partial</span>' if t.get("partial") else "")
                + f" (<code>{_e(s.log_dir / 'timings.json')}</code>)</p>")  # fmt: skip
        rows = []
        for name, st in (t.get("stages") or {}).items():
            rows.append([name, _duration(st.get("wall_s")), _duration(st.get("node_s")),
                         st.get("nodes"), st.get("cached"),
                         _num(st.get("peak_mem_gb"), ".2f", " GB")
                         if st.get("peak_mem_gb") is not None else "n/a"])
        parts.append(head)
        parts.append(_table(["stage", "wall time", "node time (sum)", "nodes", "cached",
                             "peak memory"], rows))  # fmt: skip

    parts.append(_h("Effective configuration"))
    text = logs.snapshot_path.read_text() if logs.snapshot_path else "not found"
    parts.append(f"<details><summary>{_e(logs.snapshot_path or 'config.toml')}</summary>"
                 f"<pre>{_e(text)}</pre></details>")  # fmt: skip
    if logs.settings:
        files = logs.get("monkeybiz", "config_files") or []
        written = next((f.get("path") for f in files if f.get("layer") == "settings"), "")
        parts.append(f"<details><summary>Effective settings ({_e(written or 'snapshot')})"
                     f"</summary><pre>{_e(json.dumps(logs.settings, indent=2, sort_keys=True))}"
                     "</pre></details>")  # fmt: skip
    return "\n".join(parts)


def write_text_reportlets(logs: SubjectLogs) -> list[Path]:
    """Write every HTML reportlet of the subject into ``sub-<label>/figures/``.

    Each reportlet is guarded on its own: one that raises (an unexpected value in a log)
    is written as an alert with the error, and the others are unaffected.
    """
    anat_like = f"sub-{logs.subject}/anat/sub-{logs.subject}_T1w.nii.gz"
    out = []

    def write(rel: str, maker, *args) -> None:
        try:
            text = maker(logs, *args)
        except Exception as exc:  # noqa: BLE001 - one reportlet never stops the report
            LOGGER.warning("Reportlet %s failed: %s: %s", rel, type(exc).__name__, exc)
            text = _alert("danger", f"<strong>This section could not be written</strong> "
                          f"({_e(type(exc).__name__)}: {_e(exc)}). The logs it reads are in "
                          f"{_code(logs.output_dir / f'sub-{logs.subject}')}.")  # fmt: skip
        path = logs.output_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")
        out.append(path)

    for name, maker in (("summary", summary_html), ("anatqc", anatqc_html),
                        ("brainmasksummary", brainmasksummary_html),
                        ("segmentation", segmentation_html),
                        ("diagnostics", diagnostics_html)):  # fmt: skip
        write(figure_relpath(anat_like, name), maker)
    if surrogate_sidecar(logs):
        write(figure_relpath(anat_like, "surrogate"), surrogate_html)
    for s in logs.series:
        if hmc_ran(logs, s):
            write(figure_relpath(s.like, "hmcsummary"), hmcsummary_html, s)
        else:  # no Head motion section; a reportlet left by an earlier run with HMC goes
            (logs.output_dir / figure_relpath(s.like, "hmcsummary")).unlink(missing_ok=True)
        write(figure_relpath(s.like, "coregsummary"), coregsummary_html, s)
        if _stage_of(logs, "atlases_to_pet_wf", s) or s.derivative(
            logs.output_dir, "desc-preproc_pet.nii.gz"
        ).is_file():
            write(figure_relpath(s.like, "coverage"), coverage_html, s)
        if any(s.pet_dir(logs.output_dir).glob(f"{s.prefix}_label-*_desc-preproc_tacs.tsv")):
            write(figure_relpath(s.like, "refregions"), refregions_html, s)
        if _stage_of(logs, "frame_anomaly", s):
            write(figure_relpath(s.like, "brainmean"), brainmean_html, s)
    return out


# ---------------------------------------------------------------------------------------
# Rebuilding the figures from the derivatives (--reports-only)
# ---------------------------------------------------------------------------------------


def _template_file(logs: SubjectLogs, key: str) -> Path | None:
    from monkeybiz.utils.templates import templateflow_home

    tpl = logs.get("monkeybiz", "layers", "species", "template", default={}) or {}
    if not tpl.get("id") or not tpl.get(key):
        return None
    home = Path(logs.get("execution", "templateflow_home", default="") or templateflow_home())
    if not (home / f"tpl-{tpl['id']}").is_dir():
        home = templateflow_home()
    res = tpl.get("registration_res_index", 1)
    path = home / f"tpl-{tpl['id']}" / f"tpl-{tpl['id']}_res-{res}_{tpl[key]}.nii.gz"
    return path if path.is_file() else None


def rebuild_figures(logs: SubjectLogs) -> tuple[list[Path], list[str]]:
    """Make every workflow figure the derivatives allow, into ``sub-<label>/figures/``.

    The same plotting functions as the report workflows
    (:mod:`monkeybiz.interfaces.reports`), fed the derivatives: the T1w, brain mask,
    ``dseg`` and template transform; per series the petref, the PET-space atlases and
    reference masks, the TACs and, only when HMC was applied (the Head motion section),
    the confounds for the motion traces and the raw series (``Sources`` of
    ``desc-preproc_pet.json``) and the corrected one for the HMC animation; with HMC off
    head-motion figures left by an earlier run with HMC are deleted. The atlas and reference
    region panels flicker on hover to the T1w on the PET grid, resampled once per series
    into a temporary folder through the written ``from-petref_to-T1w`` transform
    (:func:`~monkeybiz.interfaces.reports.t1w_on_pet_grid`); without that transform (or
    the T1w, or the petref) they show the PET only, with a note. A failed resampling
    here gives placeholder panels (inside the guarded figure), where the run's guarded
    ``t1w_petgrid`` node gives PET-only panels and a warning. A figure whose inputs are
    missing (a crashed stage, a lower ``--level``) is skipped with a note; one whose
    plotting fails is written as a placeholder panel with the error
    (:func:`~monkeybiz.interfaces.reports.placeholder_svg`).

    Returns:
        ``(written, notes)``.
    """
    from functools import cache

    from monkeybiz.conf.loader import resolve_lut
    from monkeybiz.interfaces import reports as rp

    out_dir = logs.output_dir
    sub = f"sub-{logs.subject}"
    anat = out_dir / sub / "anat"
    written: list[Path] = []
    notes: list[str] = []
    anat_like = f"{sub}/anat/{sub}_T1w.nii.gz"

    def run(rel: str, maker, *inputs: Path | None) -> None:
        missing = [str(p) for p in inputs if p is None or not Path(p).is_file()]
        if missing:
            notes.append(f"{Path(rel).name}: skipped, missing {', '.join(missing)}")
            return
        with tempfile.TemporaryDirectory(prefix="monkeybiz-report-") as tmp:
            tmp_file = Path(tmp) / "figure.svg"
            try:
                maker(str(tmp_file))
            except Exception as exc:  # noqa: BLE001 - one figure never stops the report
                notes.append(f"{Path(rel).name}: failed ({type(exc).__name__}: {exc}); "
                             "placeholder written")
                LOGGER.warning("Report figure %s failed: %s", rel, exc)
                rp.placeholder_svg(tmp_file, Path(rel).name, exc)
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tmp_file, dst)
            written.append(dst)

    t1w = anat / f"{sub}_desc-preproc_T1w.nii.gz"
    mask = anat / f"{sub}_desc-brain_mask.nii.gz"
    template_mask = anat / f"{sub}_desc-template_mask.nii.gz"
    dseg = anat / f"{sub}_dseg.nii.gz"
    xfm = None
    if logs.template:
        xfm = anat / f"{sub}_from-T1w_to-{logs.template}_mode-image_xfm.h5"
    tissue_lut = anat / f"{sub}_desc-preproc_seg-tissue_dseg.tsv"
    if not tissue_lut.is_file():
        tissue_lut = resolve_lut("luts/tissue.tsv")

    if template_mask.is_file():  # the final mask over the template mask (refinement)
        run(figure_relpath(anat_like, "brainmask"),
            lambda f: rp.plot_label_contours(
                str(t1w), [(rp.BRAIN_MASK_NAME, str(mask)),
                           (rp.TEMPLATE_MASK_NAME, str(template_mask))],
                f, bbox=str(template_mask), colours=["r", rp.SERIES_COLOURS[0]]),
            t1w, mask, template_mask)  # fmt: skip
    else:  # anatomy written before the refinement
        run(figure_relpath(anat_like, "brainmask"),
            lambda f: _show_mask(str(t1w), str(mask), f), t1w, mask)  # fmt: skip
    run(figure_relpath(anat_like, "dseg"),
        lambda f: rp.plot_label_contours(
            str(t1w), [("brain", str(mask)), *rp.label_masks(str(dseg), rp.read_lut(tissue_lut))],
            f, bbox=str(mask), colours=["r", *rp.SERIES_COLOURS]), t1w, mask, dseg)  # fmt: skip
    found = (_stage_of(logs, "anat_preproc_wf").get("brain_volume") or {}).get(
        "initialisation_search") or {}
    start = found.get("start") if isinstance(found, dict) else None
    searchstart = figure_relpath(anat_like, "searchstart")
    if isinstance(start, dict) and start.get("start_point_ras"):
        run(searchstart,
            lambda f: rp.plot_search_start(str(t1w), str(template_mask), start, f),
            t1w, template_mask)  # fmt: skip
    else:  # anatomy made before the search start was recorded
        notes.append(f"{Path(searchstart).name}: skipped, no search start recorded in the "
                     "anatomical QC")  # fmt: skip
    run(figure_relpath(anat_like, "vertex"),  # needs the template mask (refinement)
        lambda f: rp.plot_vertex(str(t1w), str(mask), str(template_mask), f),
        t1w, mask, template_mask)  # fmt: skip
    tpl_t1w, tpl_mask = _template_file(logs, "t1w"), _template_file(logs, "brain_mask")
    if logs.template:
        run(figure_relpath(anat_like, "normalisation", logs.template),
            lambda f: rp.plot_normalisation(str(t1w), str(mask), str(xfm), str(tpl_t1w),
                                            str(tpl_mask), f),
            t1w, mask, xfm, tpl_t1w, tpl_mask)  # fmt: skip

    sets = logs.settings
    atlases = list(logs.get("workflow", "seg", default=[]) or [])
    refs = list(logs.get("workflow", "ref_mask_name", default=[]) or [])
    kind = "affine" if (sets.get("coreg") or {}).get("dof") == "affine" else "rigid"
    # The T1w on each series' PET grid (the ROI panels' hover state) lives here.
    with tempfile.TemporaryDirectory(prefix="monkeybiz-report-") as scratch:
        for s in logs.series:
            d = lambda rest, s=s: s.derivative(out_dir, rest)  # noqa: E731
            petref = d("desc-hmc_petref.nii.gz")
            pet_brain = d("desc-brain_mask.nii.gz")  # the T1w brain mask on the PET grid
            pet_brain = str(pet_brain) if pet_brain.is_file() else None  # crop when present
            petref2t1w = d("from-petref_to-T1w_mode-image_xfm.txt")
            hover = None  # made once, by the first ROI panel that needs it
            missing = [f.name for f in (petref2t1w, t1w, petref) if not f.is_file()]
            if not missing:
                hover = cache(lambda p=petref, x=petref2t1w, s=s: rp.t1w_on_pet_grid(
                    str(t1w), str(p), str(x), str(Path(scratch) / f"{s.prefix}_t1w.nii.gz"),
                    kind))  # fmt: skip
            elif atlases or refs:
                notes.append(f"{s.prefix}: ROI panels show the PET only (missing "
                             f"{', '.join(missing)} to put the T1w on the PET grid)")
            hmc = _stage_of(logs, "hmc_wf", s)
            meta = _pet_metadata(logs, s)
            starts, durations = _frames(meta)
            confounds = d("desc-confounds_timeseries.tsv")
            if hmc.get("hmc_applied"):  # the Head motion section only when HMC ran
                if confounds.is_file() and sets.get("fd_threshold_mm") is not None:
                    run(figure_relpath(s.like, "motion"),
                        lambda f, c=confounds, a=starts, b=durations: rp.plot_motion_traces(
                            str(c), a, b, float(sets["fd_threshold_mm"]), f),
                        confounds)  # fmt: skip
                preproc = d("desc-preproc_pet.nii.gz")
                raw = _raw_file(logs, _read_json(d("desc-preproc_pet.json")).get("Sources", []),
                                "_pet.nii.gz")  # fmt: skip
                run(figure_relpath(s.like, "hmc"),
                    lambda f, r=raw, p=preproc, c=confounds: _motion_plot(r, p, c, f),
                    raw, preproc)  # fmt: skip
            else:  # figures left by an earlier run with HMC go
                for name in ("motion", "hmc"):
                    (out_dir / figure_relpath(s.like, name)).unlink(missing_ok=True)
            coreg = d("space-T1w_desc-coreg_petref.nii.gz")
            run(figure_relpath(s.like, "coreg"),
                lambda f, c=coreg: _before_after(str(t1w), str(c), str(mask), f),
                t1w, coreg, mask)  # fmt: skip
            ct_xfm = d("from-ct_to-T1w_mode-image_xfm.txt")
            if ct_xfm.is_file():
                ct = _raw_file(logs, _read_json(d("from-ct_to-T1w_mode-image_xfm.json"))
                               .get("Sources", []), "_ct.nii.gz")  # fmt: skip
                window = sets.get("ct", {}).get("hu_window")
                run(figure_relpath(s.like, "ct"),
                    lambda f, c=ct, x=ct_xfm, w=window: rp.plot_ct_overlay(
                        str(c), str(x), str(t1w), str(mask), f, tuple(w) if w else None),
                    ct, ct_xfm, t1w, mask)  # fmt: skip
            for atlas in atlases:
                atlas_dseg = d(f"desc-preproc_seg-{atlas}_dseg.nii.gz")
                if not atlas_dseg.is_file():
                    continue
                lut = rp.read_lut(anat / f"{sub}_desc-preproc_seg-{atlas}_dseg.tsv")
                run(figure_relpath(s.like, "atlasrois", seg=atlas),
                    lambda f, a=atlas_dseg, lu=lut, name=atlas, p=petref, c=pet_brain, h=hover:
                        rp.plot_label_contours(str(p), rp.label_masks(str(a), lu), f, title=name,
                                               crop=c, hover_background=h() if h else None),
                    petref, atlas_dseg)  # fmt: skip
                tacs = d(f"desc-preproc_seg-{atlas}_tacs.tsv")
                ref_tacs = [(r, str(d(f"label-{r}_desc-preproc_tacs.tsv"))) for r in refs
                            if d(f"label-{r}_desc-preproc_tacs.tsv").is_file()]  # fmt: skip
                units = _read_json(d(f"desc-preproc_seg-{atlas}_tacs.json")).get("Units")
                run(figure_relpath(s.like, "tacs", seg=atlas),
                    lambda f, t=tacs, rt=ref_tacs, name=atlas, u=units: rp.plot_tacs(
                        str(t), f, rt, title=name, units=u), tacs)  # fmt: skip
            ref_masks = [(r, str(d(f"label-{r}_desc-ref_mask.nii.gz"))) for r in refs
                         if d(f"label-{r}_desc-ref_mask.nii.gz").is_file()]  # fmt: skip
            if ref_masks:
                run(figure_relpath(s.like, "ref"),
                    lambda f, m=ref_masks, p=petref, c=pet_brain, h=hover: rp.plot_label_contours(
                        str(p), m, f, title="reference regions", crop=c,
                        hover_background=h() if h else None),
                    petref)  # fmt: skip
    return written, notes


def _show_mask(background: str, mask: str, out_file: str) -> str:
    from niworkflows.interfaces.reportlets.masks import SimpleShowMaskRPT

    return _run_report(SimpleShowMaskRPT(background_file=background, mask_file=mask),
                       out_file)  # fmt: skip


def _before_after(t1w: str, petref_t1w: str, mask: str, out_file: str) -> str:
    """PETPrep's ``desc-coreg_pet`` reportlet (``SimpleBeforeAfterRPT``)."""
    from niworkflows.interfaces.reportlets.registration import SimpleBeforeAfterRPT

    iface = SimpleBeforeAfterRPT(before=t1w, after=petref_t1w, wm_seg=mask,
                                 before_label="T1w", after_label="PET",
                                 dismiss_affine=True)  # fmt: skip
    return _run_report(iface, out_file)


def _run_report(iface, out_file: str) -> str:
    iface.inputs.out_report = str(Path(out_file).with_name("report.svg"))
    cwd = Path(out_file).parent
    old = Path.cwd()
    try:
        os.chdir(cwd)
        result = iface.run()
    finally:
        os.chdir(old)
    shutil.copyfile(result.outputs.out_report, out_file)
    return out_file


def _motion_plot(raw: Path, preproc: Path, confounds: Path, out_file: str) -> str:
    """PETPrep's ``MotionPlot`` (``desc-hmc_pet``)."""
    from petprep.interfaces.motion import MotionPlot

    iface = MotionPlot(original_pet=str(raw), corrected_pet=str(preproc))
    if confounds.is_file():
        iface.inputs.fd_file = str(confounds)
    result = iface.run(cwd=str(Path(out_file).parent))
    shutil.copyfile(result.outputs.svg_file, out_file)
    return out_file


# ---------------------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------------------


def generate_report(
    output_dir: str | Path,
    subject: str,
    run_uuid: str | None = None,
    work_dir: str | Path | None = None,
    rebuild: bool = False,
) -> Path:
    """Write ``<output_dir>/sub-<subject>.html``.

    Args:
        output_dir: The monkeybiz derivatives folder.
        subject: Label without ``sub-``.
        run_uuid: The run to describe (:func:`find_run`).
        work_dir: Working directory holding the configuration snapshot.
        rebuild: Remake the image figures from the derivatives first
            (:func:`rebuild_figures`; ``--reports-only``).

    Returns:
        The report file.
    """
    from nireports.assembler.report import Report

    logs = collect_subject(output_dir, subject, run_uuid, work_dir)
    if rebuild:
        written, notes = rebuild_figures(logs)
        LOGGER.info("sub-%s: %d figure(s) rebuilt", subject, len(written))
        for note in notes:
            LOGGER.info("sub-%s: %s", subject, note)
    write_text_reportlets(logs)
    # No run folder at all: the Errors section reads the subject's log folder itself
    # rather than a folder named "null" (nireports' stand-in for None).
    robj = Report(
        str(logs.output_dir),
        logs.run_uuid or "",
        bootstrap_file=REPORT_SPEC,
        out_filename="report.html",
        reportlets_dir=None,
        plugins=None,
        plugin_meta=None,
        metadata=None,
        subject=subject,
    )
    robj.generate_report()
    return robj.out_filename


def generate_reports(
    subjects: list[str],
    output_dir: str | Path,
    run_uuid: str | None = None,
    work_dir: str | Path | None = None,
    rebuild: bool = False,
) -> list[str]:
    """:func:`generate_report` for every subject; returns the subjects that failed.

    A failure is logged with its traceback in ``<out>/logs/report-<run>-<subject>.err``
    (PETPrep's convention) and never raised: a report must not hide the run's own
    outcome.
    """
    import traceback

    failed = []
    for subject in subjects:
        subject = subject.removeprefix("sub-")
        try:
            path = generate_report(output_dir, subject, run_uuid, work_dir, rebuild)
            LOGGER.log(25, "Report written to %s", path)
        except Exception:  # noqa: BLE001 - reported, the run's outcome stands
            err = Path(output_dir) / "logs" / f"report-{run_uuid}-{subject}.err"
            err.parent.mkdir(parents=True, exist_ok=True)
            err.write_text(traceback.format_exc())
            LOGGER.error("Report generation failed for sub-%s; see %s", subject, err)
            failed.append(subject)
    return failed
