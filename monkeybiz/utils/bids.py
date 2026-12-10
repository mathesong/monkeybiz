"""Collect the PET, T1w and CT inputs of a BIDS dataset and plan what to process.

``collect_data`` gathers one subject's inputs (optionally restricted to one session);
``plan_processing`` turns a dataset into a list of (subject, session) entries marked
``process`` or ``skip`` with a reason, plus one outcome per subject (``process``,
``anat_only`` or ``skip``):

- a session is processed only if the subject has a T1w somewhere (any session) and the
  session has PET; otherwise it is skipped with a logged reason and never fails the run;
- a subject with a T1w and no PET in any session is ``anat_only``: its anatomical
  workflow runs and writes the anatomical derivatives ("no PET found; anatomical
  outputs only"), and its PET-less sessions are not reported as skips (its single
  ``anat_only`` row says it all, :meth:`ProcessingPlan.covered_by_anat_only`);
  ``--anat-only`` makes every subject with a T1w ``anat_only`` and marks
  its PET sessions skipped; a subject with no T1w is skipped;
- the T1w may come from a different session than the PET (one T1w per subject); with
  several T1w images the one acquired closest to the PET is chosen (``acq_time`` of the
  ``*_scans.tsv`` files, :func:`acquisition_time`), the same-session one only breaking a
  tie, and the old order (same session, then first by session and run) when the times
  are not recorded;
- CT is optional: a missing or zero-byte CT file is treated as no CT, with a note;
- the anatomical workflow of a subject uses one CT for its brain-mask clip
  (:func:`choose_anat_ct`): the session CT acquired closest to the subject's T1w among
  the selected sessions with a usable CT and a PET series (``SubjectPlan.anat_ct``), or,
  for a subject without any PET series, among those with a usable CT (and a
  subject-level ``ct/``).

Surrogate T1w. A subject with PET but no T1w anywhere is planned in this order: a raw T1w
always wins (a saved surrogate is then ignored with a counted warning); else a surrogate
T1w saved under the derivatives' ``sourcedata/`` (:func:`load_surrogate`, image and
sidecar both present) is used like a raw T1w, with the anchor CT its sidecar records
(:func:`anchor_from_record`); else, when ``--surrogate-anat`` or ``--surrogate-subjects``
enables the subject and the CT is in use, its PET sessions are ``surrogate`` (generated
in pass 2, processed in pass 3) with the anchor CT of :func:`choose_anchor_ct`; else the
subject is skipped (:data:`SKIP_NO_T1W`, :data:`SKIP_SURROGATE_NO_CT_USE` or
:data:`SKIP_NO_T1W_NO_CT`).

Species. Every subject with anatomical outputs gets a species definition
(:func:`assign_species`, after planning): the one given with ``--species NAME`` or
``--species-file``, or under ``--species auto`` (the default) the one its ``species``
column in ``participants.tsv`` names (:func:`monkeybiz.conf.species_for`). A subject whose
species is missing there or not in the autodetection table is skipped with a logged
reason naming the accepted names and ``--species``, like a subject without a T1w; the
run goes on with the others. :func:`subject_config` gives a subject's configuration.

Anatomical reuse (``--anat-derivatives``) is attached to the subject outcomes after
planning by :func:`monkeybiz.utils.anat_reuse.match_plan`.

CT discovery. CT images follow the BEP024 layout (``sub-<s>/[ses-<s>/]ct/*_ct.nii[.gz]``),
which is not part of released BIDS and is usually listed in ``.bidsignore``. Whether
PyBIDS indexes such files depends on how the layout was built (validation on or off), so
CT files are globbed directly under ``layout.root`` instead of being queried from the
layout. This keeps CT discovery independent of the layout's indexer settings and of the
``.bidsignore`` contents.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

LOGGER = logging.getLogger("monkeybiz.bids")

NIFTI_EXTENSIONS = [".nii", ".nii.gz"]
#: :func:`acquisition_time` source of a time read from the file's JSON sidecar.
SIDECAR_TIME = "sidecar"

# PETPrep's recommended PyBIDS ignore list (petprep.config.execution.init), plus
# ``derivatives`` so that an output directory inside the raw dataset is never indexed.
_IGNORE_PATTERNS = (
    "code",
    "stimuli",
    "sourcedata",
    "models",
    "derivatives",
    re.compile(r"^\."),
    re.compile(r"sub-[a-zA-Z0-9]+(/ses-[a-zA-Z0-9]+)?/(beh|dwi|eeg|ieeg|meg|func|perf)"),
)

SKIP_NO_T1W = "no T1w for subject"
SKIP_NO_PET = "no PET in session"
SKIP_ANAT_ONLY = "--anat-only (PET not processed)"
SKIP_NO_PET_SELECTED = "no selected session has PET"
ANAT_ONLY_NO_PET = "no PET found; anatomical outputs only"
ANAT_ONLY_FLAG = "--anat-only; anatomical outputs only"

#: Stage of the counted warnings about a surrogate T1w.
SURROGATE_STAGE = "surrogate_anatomy"
SURROGATE_PENDING = "no T1w; a surrogate T1w is generated in pass 2 and processed in pass 3"
SKIP_NO_T1W_NO_CT = "no T1w for subject and no session with a CT and PET for a surrogate T1w"
SKIP_SURROGATE_NO_CT_USE = (
    "no T1w for subject; a surrogate T1w needs the CT (settings ct.available is false)"
)
#: Folder of the accepted bridges, next to the surrogate T1w.
SURROGATE_BRIDGES_DIR = "surrogate_bridges"
#: ``AnatCT.t1w_time_source`` of a surrogate subject's anchor CT.
SURROGATE_TIME_SOURCE = "not applicable (surrogate)"
#: ``AnatCT.reason`` of a CT chosen for a subject without any PET series (rule 2 of
#: :func:`choose_anat_ct`).
NO_PET_CT_REASON = "the subject has no PET series; CT used on its own"
_RAW_URI = "bids:raw:"


@dataclass(frozen=True)
class PetRun:
    """One PET series.

    Attributes:
        path: Absolute path of the PET NIfTI.
        sidecar: Merged JSON metadata (BIDS inheritance applied by PyBIDS).
        session: Session label without the ``ses-`` prefix, or None.
        entities: PyBIDS entities of the file (``subject``, ``session``, ``tracer``, ...).
    """

    path: Path
    sidecar: dict[str, Any]
    session: str | None
    entities: dict[str, Any]


@dataclass
class SubjectData:
    """Inputs of one subject (or one session of a subject).

    Attributes:
        subject: Subject label without the ``sub-`` prefix.
        pet: PET series, sorted by path.
        t1w: The subject's T1w, possibly from another session, or None.
        ct: CT image per session label (``""`` for a dataset without sessions). Missing
            and zero-byte files are not included.
        ct_missing: Why a session with PET has no usable CT (``"no CT file"``,
            ``"empty CT file <name>"`` or ``"missing CT file <name>"``), keyed like ``ct``.
        notes: Human-readable notes (T1w choice, CT problems), also logged.
        acq_times: Acquisition time of the PET series and of every T1w candidate
            (:func:`acquisition_time`; None when not recorded), keyed by path.
    """

    subject: str
    pet: list[PetRun] = field(default_factory=list)
    t1w: Path | None = None
    ct: dict[str, Path] = field(default_factory=dict)
    ct_missing: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    acq_times: dict[Path, datetime | None] = field(default_factory=dict)

    def t1w_age_years(self, pet: Path, t1w: Path | None = None) -> float | None:
        """Years from the T1w's acquisition to the PET's (:func:`age_years`), or None.

        ``t1w`` defaults to the chosen one (:attr:`t1w`). Both times come from
        :attr:`acq_times` (every T1w candidate and PET series collected); a file that is
        not there, or has no recorded time, gives None.
        """
        t1w = t1w or self.t1w
        if t1w is None:
            return None
        return age_years(self.acq_times.get(Path(t1w)), self.acq_times.get(Path(pet)))

    def ct_for(self, session: str | None) -> Path | None:
        """Return the CT of ``session`` (None for a dataset without sessions), if any."""
        return self.ct.get(session or "")

    def _note(self, message: str, level: int = logging.INFO) -> None:
        self.notes.append(message)
        LOGGER.log(level, "sub-%s: %s", self.subject, message)


@dataclass(frozen=True)
class PlanEntry:
    """What happens to one (subject, session).

    Attributes:
        subject: Subject label without prefix.
        session: Session label without prefix, or None for a dataset without sessions.
        action: ``"process"``, ``"skip"`` or ``"surrogate"`` (waits for a surrogate
            T1w: generated in pass 2, processed in pass 3).
        reason: Why the session is skipped or waits (empty when processed).
        data: The collected inputs of this session.
    """

    subject: str
    session: str | None
    action: Literal["process", "skip", "surrogate"]
    reason: str
    data: SubjectData

    @property
    def label(self) -> str:
        """``sub-<s>[_ses-<s>]``."""
        return f"sub-{self.subject}" + (f"_ses-{self.session}" if self.session else "")


@dataclass(frozen=True)
class AnatCT:
    """The CT the anatomical workflow of a subject uses (:func:`choose_anat_ct`).

    Attributes:
        session: Its session label (``""`` for a dataset without sessions).
        ct: The CT image.
        pet: The session's first PET series (by path): its voxel size sets the smoothing
            of the CT to T1w registration (:mod:`monkeybiz.workflows.pet.ct`). None for a
            CT-only choice (a subject without PET), when ``settings.ct.no_pet_voxel_mm``
            stands in for the PET voxel size.
        ct_acq_time: When the CT was acquired (:func:`acquisition_time`), or None.
        t1w_acq_time: When the T1w was acquired, or None.
        n_candidates: Sessions with a usable CT (and PET, unless ``pet`` is None) that
            were considered.
        reason: How it was chosen, readable.
        t1w_time_source: Where the T1w time was read (:func:`acquisition_time`).
    """

    session: str
    ct: Path
    pet: Path | None
    ct_acq_time: datetime | None = None
    t1w_acq_time: datetime | None = None
    n_candidates: int = 1
    reason: str = ""
    t1w_time_source: str = "not recorded"

    @property
    def gap_years(self) -> float | None:
        """Years from the T1w to the CT (negative when the CT is older), or None."""
        return age_years(self.t1w_acq_time, self.ct_acq_time)

    def to_qc(self) -> dict[str, Any]:
        """The record written into the brain-mask QC and the anatomical sidecars."""
        gap = self.gap_years
        return {
            "ct_file": self.ct.name,
            "ct_session": self.session or None,
            "ct_acq_time": self.ct_acq_time.isoformat() if self.ct_acq_time else None,
            "t1w_acq_time": self.t1w_acq_time.isoformat() if self.t1w_acq_time else None,
            "t1w_acq_time_source": self.t1w_time_source,
            "ct_t1w_gap_years": None if gap is None else round(gap, 3),
            "ct_candidates": int(self.n_candidates),
            "ct_choice": self.reason,
        }


def choose_anat_ct(
    root: str | Path, entries: list, t1w: Path | None, *, subject_has_pet: bool = True
) -> AnatCT | None:
    """The CT of the anatomical workflow's brain-mask clip: one per subject.

    Rule 1: among the sessions of ``entries`` (the subject's selected sessions, processed or not)
    that have a usable CT (:attr:`SubjectData.ct`) and a PET series, the one whose CT was
    acquired closest in time to ``t1w`` (:func:`acquisition_time`; a CT without its own
    ``acq_time`` takes its session's, a T1w without a ``scans.tsv`` row, such as one kept
    at subject level, its sidecar's, which the reason then says). CTs without a recorded
    time come after the rest,
    and ties (or no times at all) go to the first session by label, so the choice is
    deterministic. A CT whose header cannot be read is not a candidate (a note on its
    session): it would otherwise stop the anatomy of the whole subject, where it only
    stops its own session's PET workflow.

    Rule 2, only when rule 1 finds nothing and the subject has no PET series at all
    (``subject_has_pet`` False, the whole subject whatever the session selection): every
    session of ``entries`` with a usable CT, and a subject-level ``ct/`` folder, ranked
    the same way, with ``pet`` None (``settings.ct.no_pet_voxel_mm`` then stands in for
    the PET voxel size). A subject with PET elsewhere never uses a CT-only session.

    Args:
        root: The raw dataset root.
        entries: The subject's :class:`PlanEntry` items.
        t1w: The subject's T1w.
        subject_has_pet: Whether the subject has a PET series in any session.

    Returns:
        The :class:`AnatCT`, or None when no session qualifies or there is no T1w.
    """
    if t1w is None:
        return None
    root = Path(root)
    t1w_time, t1w_source = acquisition_time(root, t1w)
    candidates = _anat_ct_candidates(root, entries, need_pet=True)
    prefix = ""
    if not candidates and not subject_has_pet:
        candidates = _anat_ct_candidates(root, entries, need_pet=False)
        prefix = NO_PET_CT_REASON
    if not candidates:
        return None

    def gap(item) -> float:
        when = item[3]
        if when is None or t1w_time is None:
            return float("inf")
        return abs((when - t1w_time).total_seconds())

    ranked = sorted(candidates, key=lambda c: (gap(c), c[0]))
    ses, ct, pet, ct_time = ranked[0]
    if len(candidates) == 1:
        reason = prefix or "the only session with a CT"
    elif gap(ranked[0]) != float("inf"):
        reason = f"acquired closest to the T1w of {len(candidates)} sessions with a CT"
        if t1w_source == SIDECAR_TIME:
            reason += "; T1w time from its JSON sidecar, no scans.tsv acq_time"
    else:
        reason = f"first by session of {len(candidates)} sessions with a CT (no acq_time)"
    if prefix and len(candidates) > 1:
        reason = f"{prefix}; {reason}"
    return AnatCT(session=ses, ct=ct, pet=pet, ct_acq_time=ct_time, t1w_acq_time=t1w_time,
                  n_candidates=len(candidates), reason=reason,
                  t1w_time_source=t1w_source)  # fmt: skip


def _anat_ct_candidates(root: Path, entries: list, *, need_pet: bool) -> list[tuple]:
    """The ``(session, CT, first PET or None, CT time)`` candidates of :func:`choose_anat_ct`.

    With ``need_pet`` only sessions with a PET series; without it every session of
    ``entries`` with a usable CT plus a subject-level ``ct/`` folder (session ``""``),
    which the per-session entries of a dataset with sessions do not collect.
    """
    candidates = []
    for e in entries:
        ses = e.session or ""
        ct = e.data.ct.get(ses)
        pets = sorted(Path(r.path) for r in e.data.pet)
        if ct is None or (need_pet and not pets):
            continue
        if not _ct_header_loads(Path(ct), e.data):
            continue
        candidates.append((ses, Path(ct), pets[0] if pets else None,
                           acquisition_time(root, ct)[0]))  # fmt: skip
    if need_pet or not entries or any(c[0] == "" for c in candidates):
        return candidates
    data = entries[0].data
    if not entries[0].session:
        return candidates  # no sessions: the collection already covered ct/ (and its notes)
    level = SubjectData(subject=data.subject)  # the notes go to the first entry's data
    _collect_ct(root, level, None, [], pattern="ct/*_ct.nii*")
    data.notes.extend(level.notes)  # already logged by _collect_ct
    ct = level.ct.get("")
    if ct is not None and _ct_header_loads(ct, data):
        candidates.append(("", ct, None, acquisition_time(root, ct)[0]))
    return candidates


def _ct_header_loads(ct: Path, data: SubjectData) -> bool:
    """Whether a CT header loads (nibabel); a note on ``data`` when it does not."""
    try:
        import nibabel as nib

        nib.load(str(ct))
    except Exception as exc:  # noqa: BLE001 - any unreadable CT
        data._note(f"CT {ct.name} cannot be read ({type(exc).__name__}); not used for the "
                   "brain-mask clip", logging.WARNING)  # fmt: skip
        return False
    return True


def surrogate_t1w_path(output_dir: str | Path, subject: str) -> Path:
    """Where a subject's surrogate T1w is saved: ``<out>/sourcedata/sub-<s>/anat/``."""
    subject = _strip(subject, "sub-")
    return Path(output_dir, "sourcedata", f"sub-{subject}", "anat",
                f"sub-{subject}_T1w.nii.gz")  # fmt: skip


def surrogate_sidecar_path(output_dir: str | Path, subject: str) -> Path:
    """The JSON sidecar of :func:`surrogate_t1w_path` (its ``SurrogateAnatomy`` record)."""
    t1w = surrogate_t1w_path(output_dir, subject)
    return t1w.with_name(t1w.name.removesuffix(".nii.gz") + ".json")


def load_surrogate(output_dir: str | Path, subject: str) -> dict | None:
    """The ``SurrogateAnatomy`` record of a subject's saved surrogate T1w, if usable.

    A surrogate is used only when both the image and its sidecar exist and the sidecar
    parses with a ``SurrogateAnatomy`` object holding an ``AnchorCT`` string, a ``Donor``
    object with ``Subject`` and ``StudyPath``, a numeric ``Scale`` and ``Bridge`` and
    ``Transform`` strings (what the counted surrogate warning names): a half-written or
    hand-edited pair counts as no surrogate.

    Args:
        output_dir: The derivatives folder.
        subject: Subject label, with or without ``sub-``.

    Returns:
        The record, or None.
    """
    import json

    t1w = surrogate_t1w_path(output_dir, subject)
    sidecar = surrogate_sidecar_path(output_dir, subject)
    if not (t1w.is_file() and sidecar.is_file()):
        return None
    try:
        record = json.loads(sidecar.read_text()).get("SurrogateAnatomy")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(record, dict) or not isinstance(record.get("AnchorCT"), str):
        return None
    donor = record.get("Donor")
    if not isinstance(donor, dict) or not all(k in donor for k in ("Subject", "StudyPath")):
        return None
    scale = record.get("Scale")
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        return None
    if not all(isinstance(record.get(k), str) for k in ("Bridge", "Transform")):
        return None
    return record


def _surrogate_files_exist(output_dir: str | Path, subject: str) -> bool:
    """Whether the surrogate T1w image or its sidecar exists."""
    return (surrogate_t1w_path(output_dir, subject).exists()
            or surrogate_sidecar_path(output_dir, subject).exists())  # fmt: skip


def _session_label(folder: Path) -> str:
    """The session label of a ``ses-<s>`` folder, ``""`` for a subject folder."""
    return folder.name.removeprefix("ses-") if folder.name.startswith("ses-") else ""


def _session_pets(folder: Path) -> list[Path]:
    """The PET images of a session (or subject) folder, sorted by name."""
    return sorted((p for p in (folder / "pet").glob("*_pet.nii*")
                   if p.name.endswith((".nii", ".nii.gz"))), key=lambda p: p.name)  # fmt: skip


def _readable_ct(path: Path, subject: str) -> bool:
    """Whether a CT exists, is not empty and its header loads (nibabel)."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        import nibabel as nib

        nib.load(str(path))
    except Exception as exc:  # noqa: BLE001 - any unreadable CT
        LOGGER.warning("sub-%s: CT %s cannot be read (%s); not a surrogate anchor",
                       subject, path.name, type(exc).__name__)  # fmt: skip
        return False
    return True


def choose_anchor_ct(root: str | Path, subject: str) -> AnatCT | None:
    """The anchor CT of a subject's surrogate T1w: the earliest across all its sessions.

    Every ``sub-<s>/[ses-*/]ct/*_ct.nii[.gz]`` of the subject is a candidate, whatever
    ``--session-label`` selects (so every per-session job agrees), when it exists, is
    not empty, its header loads and its session folder has a PET image; the first CT by
    name of a session stands for it. The earliest by acquisition time
    (:func:`acquisition_time`) wins, CTs without a recorded time after the rest, ties
    by session label.

    Args:
        root: The raw dataset root.
        subject: Subject label, with or without ``sub-``.

    Returns:
        The :class:`AnatCT` (its ``pet`` the session's first PET by name), or None when no
        session qualifies.
    """
    root = Path(root)
    subject = _strip(subject, "sub-")
    sub_dir = root / f"sub-{subject}"
    paths = sorted([*sub_dir.glob("ct/*_ct.nii*"), *sub_dir.glob("ses-*/ct/*_ct.nii*")])
    candidates: dict[str, tuple[Path, Path, datetime | None]] = {}
    for path in paths:
        if not path.name.endswith((".nii", ".nii.gz")):
            continue
        ses = _session_label(path.parent.parent)
        if ses in candidates:
            continue
        pets = _session_pets(path.parent.parent)
        if not pets or not _readable_ct(path, subject):
            continue
        candidates[ses] = (path, pets[0], acquisition_time(root, path)[0])
    if not candidates:
        return None
    ranked = sorted(candidates.items(),
                    key=lambda c: (c[1][2] is None, c[1][2] or datetime.min, c[0]))  # fmt: skip
    ses, (ct, pet, ct_time) = ranked[0]
    n = len(candidates)
    if n == 1:
        reason = "the only session with a CT and PET (surrogate anchor)"
    elif ct_time is not None:
        reason = f"acquired earliest of {n} sessions with a CT and PET (surrogate anchor)"
    else:
        reason = (f"first by session of {n} sessions with a CT and PET (no acq_time; "
                  "surrogate anchor)")
    return AnatCT(session=ses, ct=ct, pet=pet, ct_acq_time=ct_time, t1w_acq_time=None,
                  n_candidates=n, reason=reason,
                  t1w_time_source=SURROGATE_TIME_SOURCE)  # fmt: skip


def anchor_from_record(root: str | Path, record: dict) -> AnatCT | None:
    """The anchor CT a saved surrogate's ``SurrogateAnatomy`` record names (``AnchorCT``).

    Args:
        root: The raw dataset root.
        record: The ``SurrogateAnatomy`` record (:func:`load_surrogate`).

    Returns:
        The :class:`AnatCT`, or None when the recorded CT is gone, empty or unreadable,
        or its session has no PET image any more.
    """
    root = Path(root)
    uri = str(record.get("AnchorCT") or "")
    if not uri.startswith(_RAW_URI):
        return None
    ct = root / uri.removeprefix(_RAW_URI)
    parts = Path(uri.removeprefix(_RAW_URI)).parts
    subject = parts[0].removeprefix("sub-") if parts else ""
    if not _readable_ct(ct, subject):
        return None
    pets = _session_pets(ct.parent.parent)
    if not pets:
        return None
    return AnatCT(session=_session_label(ct.parent.parent), ct=ct, pet=pets[0],
                  ct_acq_time=acquisition_time(root, ct)[0], t1w_acq_time=None,
                  n_candidates=1, reason="the anchor CT of the saved surrogate T1w",
                  t1w_time_source=SURROGATE_TIME_SOURCE)  # fmt: skip


@dataclass
class SubjectPlan:
    """What happens to one subject as a whole.

    Attributes:
        subject: Subject label without prefix.
        outcome: ``"process"`` (anatomy and at least one PET session), ``"anat_only"``
            (anatomy only), ``"skip"`` or ``"surrogate"`` (no T1w; a surrogate T1w is
            generated in pass 2 and the subject processed in pass 3).
        reason: Why the subject is ``anat_only``, skipped or waiting (empty when
            processed).
        t1w: The T1w its anatomical workflow uses, or None.
        anat_reuse: The :class:`~monkeybiz.utils.anat_reuse.AnatMatch` whose derivatives
            replace the anatomical workflow, or None (set by ``match_plan``).
        anat_notes: Why candidate source subjects were not used (``match_plan``).
        t1w_checksum: Content checksum of ``t1w``
            (:func:`~monkeybiz.utils.checksum.image_content_sha256`), once computed.
        species: The subject's species definition, a bundled name or a species file
            path (:func:`assign_species`); None before assignment or when skipped.
        species_source: Where ``species`` came from (``participants.tsv species
            'Macaca fascicularis'``, ``--species cynomolgus``, ``--species-file``).
        anat_ct: The CT of the brain-mask clip (:func:`choose_anat_ct`), or None. For a
            surrogate subject, the anchor CT (:func:`choose_anchor_ct`,
            :func:`anchor_from_record`).
        surrogate: The saved ``SurrogateAnatomy`` record of a subject whose T1w is a
            saved surrogate (:func:`load_surrogate`), or None.
        log_warnings: Counted warnings (``{"stage", "message"}``) added to every session
            log of the subject.
        has_pet: Whether the subject has a PET series in any session, selected or not
            (set for a subject that runs its anatomy; it decides :func:`choose_anat_ct`'s
            rule 2 and the no-CT reason).
    """

    subject: str
    outcome: Literal["process", "anat_only", "skip", "surrogate"]
    reason: str = ""
    t1w: Path | None = None
    anat_reuse: Any = None
    anat_notes: list[str] = field(default_factory=list)
    t1w_checksum: str | None = None
    species: str | None = None
    species_source: str = ""
    anat_ct: AnatCT | None = None
    surrogate: dict | None = None
    log_warnings: list[dict] = field(default_factory=list)
    has_pet: bool = True

    @property
    def runs_anatomy(self) -> bool:
        """Whether the subject gets anatomical outputs (run or reused)."""
        return self.outcome in ("process", "anat_only")


@dataclass
class ProcessingPlan:
    """Every selected (subject, session), each planned as ``process`` or ``skip``.

    ``subjects`` holds one :class:`SubjectPlan` per selected subject, in order.
    """

    entries: list[PlanEntry] = field(default_factory=list)
    subjects: dict[str, SubjectPlan] = field(default_factory=dict)

    @property
    def processed(self) -> list[PlanEntry]:
        """Entries that will be processed."""
        return [e for e in self.entries if e.action == "process"]

    def covered_by_anat_only(self, entry: PlanEntry) -> bool:
        """Whether ``entry`` is a PET-less session of an anatomy-only subject.

        Such a session is no skip worth reporting: the subject has no PET anywhere and
        its single ``anat_only`` row says so.
        """
        sub = self.subjects.get(entry.subject)
        return (entry.action == "skip" and entry.reason == SKIP_NO_PET
                and sub is not None and sub.outcome == "anat_only"
                and not sub.has_pet)  # fmt: skip

    @property
    def skipped(self) -> list[PlanEntry]:
        """Entries that will be skipped, except the PET-less sessions of a subject that
        has no PET anywhere and runs anatomy only (:meth:`covered_by_anat_only`)."""
        return [e for e in self.entries
                if e.action == "skip" and not self.covered_by_anat_only(e)]  # fmt: skip

    @property
    def surrogate_pending(self) -> list[SubjectPlan]:
        """Subjects waiting for a surrogate T1w (pass 2, then processed in pass 3)."""
        return [s for s in self.subjects.values() if s.outcome == "surrogate"]

    @property
    def anat_only(self) -> list[SubjectPlan]:
        """Subjects whose anatomical workflow runs without any PET workflow."""
        return [s for s in self.subjects.values() if s.outcome == "anat_only"]

    @property
    def with_anatomy(self) -> list[SubjectPlan]:
        """Subjects that get anatomical outputs (``process`` and ``anat_only``)."""
        return [s for s in self.subjects.values() if s.runs_anatomy]

    def processing_groups(self) -> list[str]:
        """PETPrep's serialised ``processing_groups``: ``sub-<s>_ses-<s>`` per processed
        entry, ``sub-<s>`` per anatomy-only subject."""
        return [e.label for e in self.processed] + [f"sub-{s.subject}" for s in self.anat_only]


def make_layout(bids_dir: str | Path, database_dir: str | Path | None = None):
    """Index a BIDS dataset the way PETPrep does (no validation, PETPrep's ignore list).

    Args:
        bids_dir: Root of the raw BIDS dataset.
        database_dir: Optional PyBIDS database folder; in memory when None.

    Returns:
        A ``bids.layout.BIDSLayout``.
    """
    from bids.layout import BIDSLayout
    from bids.layout.index import BIDSLayoutIndexer

    kwargs = {}
    if database_dir is not None:
        Path(database_dir).mkdir(parents=True, exist_ok=True)
        kwargs = {"database_path": str(database_dir), "reset_database": True}
    indexer = BIDSLayoutIndexer(validate=False, ignore=list(_IGNORE_PATTERNS))
    return BIDSLayout(str(bids_dir), validate=False, indexer=indexer, **kwargs)


def _strip(label: str, prefix: str) -> str:
    return label.removeprefix(prefix)


def _sort_key(f) -> tuple[str, int, str]:
    ents = f.get_entities()
    run = ents.get("run", 0)
    return (str(ents.get("session", "")), int(run) if str(run).isdigit() else 0, f.path)


def _parse_acq_time(value: str | None) -> datetime | None:
    """A BIDS ``acq_time`` (``YYYY-MM-DDThh:mm:ss[.ffffff][Z]``), or None for ``n/a``."""
    if value is None or str(value).strip() in ("", "n/a", "N/A", "NaN", "nan"):
        return None
    try:
        parsed = datetime.fromisoformat(str(value).strip())
    except ValueError:
        return None
    return parsed.replace(tzinfo=None)


def _tsv_column(path: Path, key_column: str, key: str, column: str) -> str | None:
    import csv

    if not path.is_file():
        return None
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row.get(key_column) == key:
                return row.get(column)
    return None


def _sidecar_time(path: Path) -> datetime | None:
    """``AcquisitionDateTime`` of the JSON sidecar next to ``path``, else its
    ``AcquisitionDate`` with ``AcquisitionTime`` (the date alone at midnight), or None."""
    import json

    name = path.name
    for ext in NIFTI_EXTENSIONS[::-1]:  # .nii.gz before .nii
        if name.endswith(ext):
            name = name[: -len(ext)]
            break
    sidecar = path.with_name(name + ".json")
    try:
        meta = json.loads(sidecar.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict):
        return None
    value = _parse_acq_time(meta.get("AcquisitionDateTime"))
    if value is not None:
        return value
    date = meta.get("AcquisitionDate")
    if not date:
        return None
    time = meta.get("AcquisitionTime")
    return _parse_acq_time(f"{date}T{time}" if time else str(date))


def acquisition_time(root: str | Path, path: str | Path) -> tuple[datetime | None, str]:
    """When a raw file was acquired, from the dataset's ``*_scans.tsv`` (and sessions.tsv).

    The ``acq_time`` of ``path`` in the ``sub-<s>[_ses-<s>]_scans.tsv`` of its session
    (or subject, without sessions), whose ``filename`` column is relative to that
    folder. For a PET or CT file without one, the session's ``acq_time`` in
    ``sub-<s>_sessions.tsv`` (a session is defined by its PET scan, and its CT is the
    PET's attenuation scan; never used for a T1w, which may be years older than the
    session it is filed under, for example a 2016 T1w filed under a 2025 session). For
    an anatomical file (``anat/``) without one, its JSON sidecar
    (:data:`SIDECAR_TIME`): ``AcquisitionDateTime``, else ``AcquisitionDate`` with
    ``AcquisitionTime``, as dcm2niix writes them; a T1w kept at subject level
    (``sub-<s>/anat/``, no session) often has no ``scans.tsv`` row.

    Args:
        root: The raw dataset root.
        path: The file (absolute or relative to ``root``).

    Returns:
        ``(time, source)``: the time (naive, a trailing ``Z`` dropped) or None, and
        ``"scans.tsv"``, ``"sessions.tsv"``, ``"sidecar"`` or ``"not recorded"``. An
        absolute path outside ``root`` (a surrogate T1w) is ``(None, "not recorded")``.
    """
    root = Path(root)
    path = Path(path)
    if path.is_absolute() and not path.is_relative_to(root):
        return None, "not recorded"
    rel = path.relative_to(root) if path.is_absolute() else path
    parts = rel.parts
    if not parts or not parts[0].startswith("sub-"):
        return None, "not recorded"
    subject = parts[0]
    session = parts[1] if len(parts) > 2 and parts[1].startswith("ses-") else None
    folder = root / subject / session if session else root / subject
    stem = f"{subject}_{session}" if session else subject
    in_folder = Path(*rel.parts[2 if session else 1 :]).as_posix()
    value = _parse_acq_time(
        _tsv_column(folder / f"{stem}_scans.tsv", "filename", in_folder, "acq_time")
    )
    if value is not None:
        return value, "scans.tsv"
    if session and len(parts) > 2 and parts[2] in ("pet", "ct"):
        value = _parse_acq_time(_tsv_column(
            root / subject / f"{subject}_sessions.tsv", "session_id", session, "acq_time"
        ))  # fmt: skip
        if value is not None:
            return value, "sessions.tsv"
    if "anat" in parts[1:-1]:
        value = _sidecar_time(root / rel)
        if value is not None:
            return value, SIDECAR_TIME
    return None, "not recorded"


def age_years(earlier: datetime | None, later: datetime | None) -> float | None:
    """Years from ``earlier`` to ``later`` (days / 365.25), or None when either is unknown."""
    if earlier is None or later is None:
        return None
    return (later - earlier).total_seconds() / 86400.0 / 365.25


def _date(value: datetime | None) -> str:
    return value.date().isoformat() if value is not None else "date not recorded"


def _choose_t1w(
    layout, data: SubjectData, session: str | None, filters: dict,
    pet_paths: list[Path] | None = None,
) -> None:  # fmt: skip
    """Choose the subject's T1w (module docstring): the one acquired closest to the PET.

    ``pet_paths`` are the PET series the T1w serves (default: ``data.pet``). Candidates
    are ranked by their largest time gap to those PET series, candidates without a
    recorded time after the rest; ties go to the one of ``session``, then to the first
    by session and run. Without any PET time the order is the old one (same session,
    then first by session and run).
    """
    query = {"suffix": "T1w", "extension": NIFTI_EXTENSIONS, **filters}
    # Like PETPrep, no datatype constraint for the T1w query; always subject-wide.
    candidates = sorted(layout.get(subject=data.subject, **query), key=_sort_key)
    if not candidates:
        return
    root = Path(layout.root)
    sources = {}
    for f in candidates:
        data.acq_times[Path(f.path)], sources[Path(f.path)] = acquisition_time(root, f.path)
    pets = [Path(p) for p in (pet_paths if pet_paths is not None else [r.path for r in data.pet])]
    for p in pets:
        if p not in data.acq_times:
            data.acq_times[p] = acquisition_time(root, p)[0]
    pet_times = [data.acq_times[p] for p in pets if data.acq_times.get(p) is not None]

    def gap(f) -> float:
        t = data.acq_times[Path(f.path)]
        if t is None or not pet_times:
            return float("inf")
        return max(abs((pt - t).total_seconds()) for pt in pet_times)

    def rank(item) -> tuple:
        i, f = item
        same_ses = bool(session) and f.get_entities().get("session") == session
        return (gap(f), 0 if same_ses else 1, i)

    ranked = sorted(enumerate(candidates), key=rank)
    chosen = ranked[0][1]
    data.t1w = Path(chosen.path)
    ses = chosen.get_entities().get("session")
    same = bool(session) and ses == session
    timed = gap(chosen) != float("inf")
    t1w_time = data.acq_times[data.t1w]
    if timed and len(candidates) > 1:
        why = "acquired closest to the PET"
    elif same:
        why = "same session"
    elif session and ses:
        why = f"from ses-{ses}; no T1w in ses-{session}"
    else:
        why = "first by session and run"
    if len(candidates) > 1 and pet_times:
        why += f"; T1w {_date(t1w_time)}, PET {', '.join(_date(t) for t in pet_times)}"
        if sources[data.t1w] == SIDECAR_TIME:
            why += " (T1w time from its JSON sidecar)"
    if len(candidates) > 1 or (session and ses and ses != session):
        data._note(f"T1w {data.t1w.name} ({why}; {len(candidates)} T1w available)", 25)
    else:  # the only T1w: logged, not a note (it would be a note row in every report)
        LOGGER.debug("sub-%s: T1w %s (%s)", data.subject, data.t1w.name, _date(t1w_time))


def _collect_ct(
    root: Path, data: SubjectData, session: str | None, pet_sessions, pattern: str | None = None
) -> None:
    """Add the usable CT of each session to ``data.ct`` (notes for the rest).

    ``pattern`` (relative to the subject folder) overrides the session's own glob, as for
    the subject-level ``ct/`` folder of :func:`_anat_ct_candidates`.
    """
    sub_dir = root / f"sub-{data.subject}"
    if pattern is None:
        pattern = f"ses-{session}/ct/*_ct.nii*" if session else "**/ct/*_ct.nii*"
    for path in sorted(sub_dir.glob(pattern)):
        if not path.name.endswith((".nii", ".nii.gz")):
            continue
        ses_dir = path.parent.parent.name
        ses = ses_dir.removeprefix("ses-") if ses_dir.startswith("ses-") else ""
        if ses in data.ct:
            data._note(
                f"several CT files in {ses_dir}; using {data.ct[ses].name}", logging.WARNING
            )
            continue
        if not path.exists():  # e.g. a broken symlink (git-annex content not fetched)
            data.ct_missing[ses] = f"missing CT file {path.name}"
            data._note(f"CT {path.name} is a broken link; treated as no CT", logging.WARNING)
            continue
        if path.stat().st_size == 0:
            data.ct_missing[ses] = f"empty CT file {path.name}"
            data._note(f"CT {path.name} is empty (zero bytes); treated as no CT", logging.WARNING)
            continue
        data.ct[ses] = path
        data.ct_missing.pop(ses, None)  # an earlier empty/broken file in this session
    for ses in pet_sessions:
        if ses not in data.ct and ses not in data.ct_missing:
            data.ct_missing[ses] = "no CT file"
            where = f"ses-{ses}" if ses else "the subject"
            data._note(
                f"no CT for {where}; PET to T1w coregistration without CT initialisation", 25
            )


def collect_data(
    layout,
    subject: str,
    session: str | None = None,
    bids_filters: dict[str, dict[str, Any]] | None = None,
) -> SubjectData:
    """Collect the PET series, T1w and CT images of one subject.

    Args:
        layout: A ``bids.layout.BIDSLayout`` of the raw dataset (see :func:`make_layout`).
        subject: Subject label, with or without the ``sub-`` prefix.
        session: Restrict PET and CT to this session (with or without ``ses-``). The T1w
            is always searched subject-wide.
        bids_filters: PETPrep-style filters keyed by query name; ``pet`` and ``t1w``
            entries are applied to the PET and T1w queries.

    Returns:
        The collected :class:`SubjectData`. If the subject has several T1w images, the
        one acquired closest to the PET is chosen (``*_scans.tsv`` ``acq_time``; the one
        of ``session`` breaks a tie; without recorded times the one of ``session``, else
        the first by session then run); the choice is logged with both dates and
        recorded in ``notes``. ``acq_times`` holds the PET and T1w acquisition times.
        Missing or zero-byte CT files are left out with a note.
    """
    filters = bids_filters or {}
    data = SubjectData(subject=_strip(subject, "sub-"))
    session = _strip(session, "ses-") if session else None

    pet_query = {
        "datatype": "pet",
        "suffix": "pet",
        "extension": NIFTI_EXTENSIONS,
        **filters.get("pet", {}),
    }
    if session:
        pet_query["session"] = session
    for f in sorted(layout.get(subject=data.subject, **pet_query), key=lambda f: f.path):
        ents = f.get_entities()
        data.pet.append(
            PetRun(
                path=Path(f.path),
                sidecar=dict(f.get_metadata()),
                session=ents.get("session"),
                entities=dict(ents),
            )
        )

    _choose_t1w(layout, data, session, filters.get("t1w", {}))
    pet_sessions = sorted({run.session or "" for run in data.pet})
    _collect_ct(Path(layout.root), data, session, pet_sessions)
    return data


def plan_processing(
    layout,
    participant_labels: list[str] | None = None,
    session_labels: list[str] | None = None,
    bids_filters: dict[str, dict[str, Any]] | None = None,
    anat_only: bool = False,
    *,
    output_dir: str | Path | None = None,
    surrogate: bool | frozenset[str] = False,
    ct_available: bool = True,
) -> ProcessingPlan:
    """Decide, for every selected (subject, session), whether to process or skip it.

    Args:
        layout: A ``bids.layout.BIDSLayout`` of the raw dataset.
        participant_labels: Subjects to consider (prefix optional); all when None.
        session_labels: Sessions to consider (prefix optional); all when None.
        bids_filters: PETPrep-style filters, passed to :func:`collect_data`.
        anat_only: ``--anat-only``: every subject with a T1w is ``anat_only`` and its
            PET sessions are skipped (reason ``"--anat-only (PET not processed)"``).
        output_dir: The derivatives folder, where saved surrogate T1w images are looked
            up (:func:`load_surrogate`); none are when None.
        surrogate: The subjects a surrogate T1w may be generated for: True for every
            one, a set of labels, or False (``surrogate_selection`` of the CLI).
        ct_available: The settings' ``ct.available``; a surrogate T1w needs the CT.

    Returns:
        A :class:`ProcessingPlan` with one entry per (subject, session) found. A session
        is skipped with reason ``"no PET in session"`` when it has no PET. A subject with
        PET and no T1w in any session follows the surrogate precedence of the module
        docstring: a saved surrogate T1w is used like a raw one, else its PET sessions
        are ``surrogate`` (pass 2, then pass 3) when enabled, the CT is in use and a
        session has a CT and PET (:func:`choose_anchor_ct`), else they are skipped
        (``"no T1w for subject"`` or the surrogate reasons). Each selected subject with
        at least one selected session also gets a :class:`SubjectPlan`: ``process``
        when a session is processed, ``anat_only`` when it has a T1w and no PET in any
        session (or with ``anat_only``), ``surrogate`` when it waits for a surrogate
        T1w, else ``skip``.

    Raises:
        ValueError: If a requested participant label is not in the dataset (as PETPrep).
    """
    all_subjects = layout.get_subjects()
    subjects = [_strip(s, "sub-") for s in participant_labels] if participant_labels else None
    if subjects is None:
        subjects = sorted(all_subjects)
    missing = sorted(set(subjects) - set(all_subjects))
    if missing:
        raise ValueError(
            "One or more participant labels were not found in the BIDS directory: "
            + ", ".join(missing)
        )
    wanted_sessions = {_strip(s, "ses-") for s in session_labels} if session_labels else None

    plan = ProcessingPlan()
    seen_sessions: set[str | None] = set()
    for subject in subjects:
        sessions = sorted(layout.get_sessions(subject=subject)) or [None]
        if wanted_sessions is not None:
            sessions = [s for s in sessions if s in wanted_sessions]
        collected = [(s, collect_data(layout, subject, s, bids_filters)) for s in sessions]
        seen_sessions.update(sessions)
        choice = _surrogate_choice(layout.root, subject, [d for _, d in collected],
                                   output_dir, surrogate, ct_available)  # fmt: skip
        entries = []
        for session, data in collected:
            if not data.pet:
                action, reason = "skip", SKIP_NO_PET
            elif data.t1w is None:
                action = "surrogate" if choice.pending else "skip"
                reason = choice.reason
            elif anat_only:
                action, reason = "skip", SKIP_ANAT_ONLY
            else:
                action, reason = "process", ""
            entry = PlanEntry(subject, session, action, reason, data)
            if action == "surrogate":
                LOGGER.log(25, "%s: %s", entry.label, reason)
            entries.append(entry)
        plan.entries.extend(entries)
        if entries:
            _plan_subject(plan, layout, subject, entries, bids_filters, anat_only, choice,
                          output_dir)  # fmt: skip
        for entry in entries:
            if entry.action == "skip" and entry.reason != SKIP_ANAT_ONLY:
                level = logging.INFO if plan.covered_by_anat_only(entry) else logging.WARNING
                LOGGER.log(level, "Skipping %s: %s", entry.label, entry.reason)
    if wanted_sessions is not None:
        unmatched = sorted(wanted_sessions - seen_sessions)
        if unmatched:
            LOGGER.warning(
                "no sessions match --session-label %s for participant(s) %s",
                " ".join(unmatched),
                " ".join(subjects),
            )
    return plan


@dataclass
class _SurrogateChoice:
    """The surrogate precedence of one subject (module docstring).

    Attributes:
        needed: The subject has PET and no raw T1w.
        record: The saved surrogate's record (:func:`load_surrogate`), or None.
        pending: A surrogate T1w is generated in pass 2.
        anchor: The anchor CT of a pending surrogate (:func:`choose_anchor_ct`).
        reason: The entry reason of the PET sessions without a T1w.
    """

    needed: bool = False
    record: dict | None = None
    pending: bool = False
    anchor: AnatCT | None = None
    reason: str = SKIP_NO_T1W


def _surrogate_choice(
    root, subject: str, datas: list[SubjectData], output_dir, surrogate, ct_available: bool
) -> _SurrogateChoice:
    """Apply the surrogate precedence to a subject's collected sessions.

    A saved surrogate T1w becomes the ``t1w`` of every session with PET (with a note).
    """
    record = load_surrogate(output_dir, subject) if output_dir is not None else None
    needed = any(d.pet and d.t1w is None for d in datas)
    choice = _SurrogateChoice(needed=needed, record=record)
    if not needed:
        return choice
    if record is not None:
        t1w = surrogate_t1w_path(output_dir, subject)
        donor = record["Donor"]
        for d in datas:
            if d.pet:
                d.t1w = t1w
                d._note(f"T1w: saved surrogate {t1w.name} (donor {donor['Subject']} of "
                        f"{donor['StudyPath']})", 25)  # fmt: skip
        return choice
    enabled = surrogate is True or (isinstance(surrogate, frozenset) and subject in surrogate)
    if not enabled:
        return choice
    if not ct_available:
        choice.reason = SKIP_SURROGATE_NO_CT_USE
        return choice
    choice.anchor = choose_anchor_ct(root, subject)
    if choice.anchor is None:
        choice.reason = SKIP_NO_T1W_NO_CT
        return choice
    choice.pending, choice.reason = True, SURROGATE_PENDING
    if output_dir is not None and _surrogate_files_exist(output_dir, subject):
        LOGGER.warning("sub-%s: the surrogate T1w files under %s are incomplete; a new "
                       "surrogate is generated", subject,
                       surrogate_t1w_path(output_dir, subject).parent)  # fmt: skip
    return choice


def _plan_subject(
    plan: ProcessingPlan, layout, subject: str, entries: list[PlanEntry], bids_filters,
    anat_only: bool, choice: _SurrogateChoice, output_dir,
) -> None:  # fmt: skip
    """Add the :class:`SubjectPlan` of a subject (and its CT) to ``plan``."""
    if choice.pending:
        plan.subjects[subject] = SubjectPlan(subject, "surrogate", SURROGATE_PENDING,
                                             anat_ct=choice.anchor)  # fmt: skip
        return
    if choice.needed and choice.record is not None:
        t1w = surrogate_t1w_path(output_dir, subject)
        if any(e.action == "process" for e in entries):
            sub = SubjectPlan(subject, "process", t1w=t1w)
        else:
            sub = SubjectPlan(subject, "anat_only", ANAT_ONLY_FLAG, t1w=t1w)
        sub.surrogate = choice.record
        sub.anat_ct = anchor_from_record(layout.root, choice.record)
        plan.subjects[subject] = sub
        if sub.anat_ct is None:
            skip_subject(plan, sub, f"the saved surrogate T1w's anchor CT "
                         f"{choice.record.get('AnchorCT')} is missing, empty or "
                         "unreadable, or its session has no PET series (delete "
                         f"{t1w} to generate a new surrogate)")  # fmt: skip
        return
    if choice.needed:
        plan.subjects[subject] = SubjectPlan(subject, "skip", choice.reason)
        return
    sub = plan.subjects[subject] = _subject_plan(layout, subject, entries, bids_filters,
                                                 anat_only)  # fmt: skip
    if sub.runs_anatomy:
        # Whole subject, no PET filter: the anatomy must not depend on a selection.
        sub.has_pet = any(e.data.pet for e in entries) or _subject_has_pet(
            layout, subject, None)
        sub.anat_ct = choose_anat_ct(layout.root, entries, sub.t1w,
                                     subject_has_pet=sub.has_pet)  # fmt: skip
    raw_t1w = sub.t1w or next((e.data.t1w for e in entries if e.data.t1w), None)
    if choice.record is not None and raw_t1w is not None:
        message = (f"a saved surrogate T1w {surrogate_t1w_path(output_dir, subject)} is "
                   f"ignored: the subject has a raw T1w ({raw_t1w.name}); delete it to "
                   "silence this warning")  # fmt: skip
        sub.log_warnings.append({"stage": SURROGATE_STAGE, "message": message})
        LOGGER.warning("sub-%s: %s", subject, message)


def _subject_plan(
    layout, subject: str, entries: list[PlanEntry], bids_filters, anat_only: bool
) -> SubjectPlan:
    """The subject outcome from its session entries (see :func:`plan_processing`).

    The T1w of an ``anat_only`` subject is chosen subject-wide (first by session, then
    run), as :func:`collect_data` does without a session. A subject with several
    processed sessions gets the T1w closest to all of their PET series (the smallest
    largest gap, :func:`_choose_t1w`); with one, that session's choice.
    """
    processed = [e for e in entries if e.action == "process"]
    filters = bids_filters or {}
    if processed:
        # One T1w per subject: the one closest to all of its processed PET series.
        pets = [run.path for e in processed for run in e.data.pet]
        if len(processed) == 1:
            return SubjectPlan(subject, "process", t1w=processed[0].data.t1w)
        whole = SubjectData(subject=subject)
        _choose_t1w(layout, whole, processed[0].session, filters.get("t1w", {}), pets)
        return SubjectPlan(subject, "process", t1w=whole.t1w or processed[0].data.t1w)
    whole = SubjectData(subject=subject)
    _choose_t1w(layout, whole, None, filters.get("t1w", {}))
    has_pet = _subject_has_pet(layout, subject, bids_filters)
    if whole.t1w is None:
        return SubjectPlan(subject, "skip", SKIP_NO_T1W)
    if anat_only:
        plan = SubjectPlan(subject, "anat_only", ANAT_ONLY_FLAG, t1w=whole.t1w)
    elif has_pet:
        return SubjectPlan(subject, "skip", SKIP_NO_PET_SELECTED, t1w=whole.t1w)
    else:
        plan = SubjectPlan(subject, "anat_only", ANAT_ONLY_NO_PET, t1w=whole.t1w)
    LOGGER.log(25, "sub-%s: %s (T1w %s)", subject, plan.reason, whole.t1w.name)
    return plan


def _subject_has_pet(layout, subject: str, bids_filters) -> bool:
    """Whether the subject has a PET series in any session (no session filter)."""
    pet_query = {"datatype": "pet", "suffix": "pet", "extension": NIFTI_EXTENSIONS,
                 **(bids_filters or {}).get("pet", {})}  # fmt: skip
    return bool(layout.get(subject=subject, **pet_query))


def participant_species(bids_dir: str | Path, subject: str) -> str | None:
    """The ``species`` value of ``sub-<subject>`` in ``participants.tsv``, or None."""
    return _tsv_column(Path(bids_dir) / "participants.tsv", "participant_id",
                       f"sub-{subject}", "species")  # fmt: skip


def species_skip_reason(value: str | None) -> str:
    """Why a subject is skipped under ``--species auto``, naming the accepted values."""
    from monkeybiz.conf.loader import accepted_species_names

    accepted = ", ".join(accepted_species_names())
    if value is None or str(value).strip() in ("", "n/a", "N/A"):
        what = "no species in participants.tsv"
    else:
        what = f"species {str(value).strip()!r} in participants.tsv is not a known species"
    return (f"{what} (accepted: {accepted}; or choose the species with --species or "
            "--species-file)")  # fmt: skip


def skip_subject(plan: ProcessingPlan, sub: SubjectPlan, reason: str) -> None:
    """Mark a subject and its planned sessions skipped with ``reason`` (logged)."""
    sub.outcome, sub.reason = "skip", reason
    plan.entries = [
        replace(e, action="skip", reason=reason)
        if e.subject == sub.subject and e.action in ("process", "surrogate")
        else e
        for e in plan.entries
    ]
    LOGGER.warning("Skipping sub-%s: %s", sub.subject, reason)


def assign_species(plan: ProcessingPlan, bids_dir: str | Path, species: str) -> None:
    """Give every subject with anatomical outputs its species (module docstring).

    Args:
        plan: The :class:`ProcessingPlan`; ``SubjectPlan.species`` is set (also for the
            subjects waiting for a surrogate T1w), and a subject
            whose species is unknown under ``auto`` is skipped (:func:`skip_subject`).
        bids_dir: The raw dataset (its ``participants.tsv``).
        species: ``--species`` (``auto`` or a bundled name) or the ``--species-file`` path.
    """
    from monkeybiz.conf import AUTO, species_for

    for sub in [*plan.with_anatomy, *plan.surrogate_pending]:
        if species != AUTO:
            sub.species = species
            sub.species_source = (f"--species {species}" if "/" not in str(species)
                                  else f"--species-file {species}")  # fmt: skip
            continue
        value = participant_species(bids_dir, sub.subject)
        name = species_for(value)
        if name is None:
            skip_subject(plan, sub, species_skip_reason(value))
            continue
        sub.species = name
        sub.species_source = f"participants.tsv species {str(value).strip()!r}"


def subject_config(cfg, sub: SubjectPlan):
    """The configuration of one subject: ``cfg`` with the subject's species (if any)."""
    return cfg if sub.species is None else cfg.with_species(sub.species)


CODE_URL = "https://github.com/mathesong/monkeybiz"

# PETPrep's .bidsignore for its derivatives (petprep.utils.bids.write_bidsignore).
_DERIV_BIDSIGNORE = (
    "*.html",
    "logs/",
    "figures/",
    "*_xfm.*",
    "*.surf.gii",
    "*_petref.nii.gz",
    "*_pet.pet.gii",
    "*_mixing.tsv",
    "*_timeseries.tsv",
    "*_tacs.tsv",
    "anat_checksums.json",  # monkeybiz: --anat-derivatives checksum cache
)


def write_bidsignore(deriv_dir: str | Path) -> None:
    """Write PETPrep's derivative ``.bidsignore`` into ``deriv_dir``."""
    (Path(deriv_dir) / ".bidsignore").write_text("\n".join(_DERIV_BIDSIGNORE) + "\n")


def write_json_atomic(path: str | Path, data: Any, indent: int = 4) -> Path:
    """Write ``data`` as JSON to ``path`` through a temporary file and ``os.replace``.

    A reader (another participant's job sharing the output folder) sees the old file or
    the new one, never a half-written one.
    """
    import json
    import os
    import tempfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(data, indent=indent) + "\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def _read_description(path: Path) -> tuple[int | None, dict]:
    """``(mtime_ns, content)`` of an existing ``dataset_description.json`` (None, {})."""
    import json

    try:
        return path.stat().st_mtime_ns, json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None, {}


def write_derivative_description(
    bids_dir: str | Path,
    deriv_dir: str | Path,
    cfg,
    dataset_links: dict[str, Any] | None = None,
    tool_versions: dict[str, str | None] | None = None,
    anatomical_sources: dict[str, dict[str, Any]] | None = None,
    subject_cfgs: list | None = None,
) -> dict[str, Any]:
    """Write ``dataset_description.json`` of the derivatives (PETPrep's writer).

    Args:
        bids_dir: The raw dataset (its ``DatasetDOI`` and ``License`` are carried over).
        deriv_dir: The derivatives root.
        cfg: The run's :class:`~monkeybiz.conf.MonkeybizConfig` (``ConfigFiles`` and,
            when the command line changed any value, ``ConfigOverrides`` come from it).
        subject_cfgs: The configurations of this run's subjects (their species); ``cfg``
            alone when None. ``Species`` is the Latin name of every species of this run
            and of the existing description (one string when there is one, else a sorted
            list), ``Template`` the id and revision of their templates and of the existing
            description's (a list when they differ), and ``ConfigFiles`` lists each
            species definition used, then the config file and the effective settings.
        dataset_links: ``DatasetLinks``; the ``templateflow`` entry is written as the
            TemplateFlow URL, as PETPrep does.
        tool_versions: ``{name: version}`` of the software monkeybiz runs (PETPrep,
            Nipype, ANTs, FreeSurfer, FSL); each known version becomes a further
            ``GeneratedBy`` entry after monkeybiz's own (unknown ones are left out).
        anatomical_sources: ``{"sub-<s>": {"T1w", "SourceT1wChecksum"[, "ReusedFrom"]}}``
            of this run's subjects, merged into the ``AnatomicalSources`` of an existing
            description (runs of single participants share one output folder); links of
            an existing description are kept too. The merge is written atomically
            (:func:`write_json_atomic`) and done once more when another job rewrote the
            description while this one was merging, so concurrent jobs keep each
            other's subjects.

    Returns:
        The description written.
    """
    import json
    import os

    from monkeybiz import __version__

    generated_by: dict[str, Any] = {
        "Name": "monkeybiz",
        "Version": __version__,
        "CodeURL": CODE_URL,
    }
    # Keys that can only be set by the environment (as PETPrep's PETPREP_DOCKER_TAG).
    if "MONKEYBIZ_DOCKER_TAG" in os.environ:
        generated_by["Container"] = {
            "Type": "docker",
            "Tag": f"mathesong/monkeybiz:{os.environ['MONKEYBIZ_DOCKER_TAG']}",
        }
    if "MONKEYBIZ_SINGULARITY_URL" in os.environ:
        generated_by["Container"] = {
            "Type": "singularity",
            "URI": os.environ["MONKEYBIZ_SINGULARITY_URL"],
        }
    desc: dict[str, Any] = {
        "Name": "monkeybiz - PETPrep-compatible PET preprocessing for macaques",
        "BIDSVersion": "1.4.0",
        "DatasetType": "derivative",
        "GeneratedBy": [
            generated_by,
            *(
                {"Name": name, "Version": str(version)}
                for name, version in (tool_versions or {}).items()
                if version
            ),
        ],
    }
    out_file = Path(deriv_dir, "dataset_description.json")
    orig_file = Path(bids_dir) / "dataset_description.json"
    orig = json.loads(orig_file.read_text()) if orig_file.exists() else {}
    if "DatasetDOI" in orig:
        doi = orig["DatasetDOI"]
        desc["SourceDatasets"] = [{"URL": f"https://doi.org/{doi}", "DOI": doi}]
    if "License" in orig:
        desc["License"] = orig["License"]
    cfgs = [c for c in (subject_cfgs or [cfg]) if c.species is not None]
    run_templates = [(c.species.template.id, c.species.template.revision) for c in cfgs]
    species_files = list({f.sha256: f for c in cfgs for f in c.config_files
                          if f.layer == "species"}.values())  # fmt: skip
    desc["ConfigFiles"] = [f.to_dict() for f in species_files] + [
        f.to_dict() for f in cfg.config_files if f.layer != "species"
    ]
    if len(cfg.overrides):
        desc["ConfigOverrides"] = cfg.overrides.to_dict()
    run_species = [c.species.species_latin for c in cfgs]

    def merged(previous: dict) -> dict:
        out = dict(desc)
        before = previous.get("Species") or []
        names = sorted(set([before] if isinstance(before, str) else before) | set(run_species))
        if names:
            out["Species"] = names[0] if len(names) == 1 else names
        # the templates of the existing description and of this run, like Species: a run
        # without a subject of known species (a surrogate-only pass 1) keeps them
        before = previous.get("Template") or []
        before = before if isinstance(before, list) else [before]
        known = [(t.get("id"), t.get("revision")) for t in before
                 if isinstance(t, dict) and t.get("id")]  # fmt: skip
        templates = list(dict.fromkeys([*known, *run_templates]))
        if templates:
            tpl = [{"id": i, "revision": r} for i, r in templates]
            out["Template"] = tpl[0] if len(tpl) == 1 else tpl
        if dataset_links:
            out["DatasetLinks"] = {
                **previous.get("DatasetLinks", {}),
                **{k: str(v) for k, v in dataset_links.items()},
            }
            if "templateflow" in dataset_links:
                out["DatasetLinks"]["templateflow"] = (
                    "https://github.com/templateflow/templateflow"
                )
        sources = {**previous.get("AnatomicalSources", {}), **(anatomical_sources or {})}
        if sources:
            out["AnatomicalSources"] = dict(sorted(sources.items()))
        return out

    mtime, previous = _read_description(out_file)
    result = merged(previous)
    if _read_description(out_file)[0] != mtime:  # another job wrote it meanwhile: again
        result = merged(_read_description(out_file)[1])
    write_json_atomic(out_file, result)
    return result


# Column names PETFit's create_petfit_combined_tacs accepts for body weight in
# participants.tsv, in its order (docs/petfit-contract.md); monkeybiz reads the same ones
# from participants.tsv and sessions.tsv.
WEIGHT_COLUMNS = ("bodyweight", "body_weight", "BodyWeight", "weight", "Weight", "Body_Weight")


def _tsv_weight(path: Path, id_column: str, row_id: str) -> float | None:
    """Numeric weight of row ``row_id`` in a BIDS TSV, or None (missing file, row or value).

    ``n/a``, an empty cell, ``NaN`` and ``nan`` are unknown values (None).
    """
    import csv
    import math

    if not path.is_file():
        return None
    with open(path, newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        column = next((c for c in WEIGHT_COLUMNS if c in (reader.fieldnames or [])), None)
        if column is None:
            return None
        for row in reader:
            if row.get(id_column) == row_id:
                try:
                    value = float(row[column])
                except (TypeError, ValueError):  # "n/a", empty
                    return None
                return None if math.isnan(value) else value  # "NaN", "nan"
    return None


def lookup_body_weight(
    bids_dir: str | Path, subject: str, session: str | None = None
) -> float | None:
    """Body weight (kg) of a subject at a session, for the TAC sidecar's ``body_weight``.

    The session's row of ``sub-<subject>/sub-<subject>_sessions.tsv`` is used first
    (weight changes between sessions), then the subject's
    row of ``participants.tsv``. The weight column is the first of
    :data:`WEIGHT_COLUMNS` present (``weight`` in both example datasets). A missing
    file, row or column, or a non-numeric value such as ``n/a``, gives None.

    Args:
        bids_dir: The raw BIDS dataset.
        subject: Subject label, with or without ``sub-``.
        session: Session label, with or without ``ses-``, or None.
    """
    root = Path(bids_dir)
    subject = _strip(subject, "sub-")
    if session:
        session = _strip(session, "ses-")
        sessions_tsv = root / f"sub-{subject}" / f"sub-{subject}_sessions.tsv"
        weight = _tsv_weight(sessions_tsv, "session_id", f"ses-{session}")
        if weight is not None:
            return weight
    return _tsv_weight(root / "participants.tsv", "participant_id", f"sub-{subject}")
