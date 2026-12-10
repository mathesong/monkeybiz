"""Reuse anatomical derivatives of another study, matched by T1w content, never by label.

The same animals are often scanned in many studies with the same MR image, and each
study names the animal differently (``sub-01`` here, ``sub-07`` there). ``--anat-derivatives
STUDY_DIR [STUDY_DIR ...]`` lets a run take a previous study's anatomical outputs
instead of running the anatomical workflow again.

Source studies (:func:`load_source_study`). A ``STUDY_DIR`` is a whole study folder: a
raw BIDS dataset with monkeybiz derivatives under ``derivatives/`` (the folder whose
``dataset_description.json`` has ``GeneratedBy[0].Name == "monkeybiz"``; with several,
the newest by ``GeneratedBy`` version, then by the description's modification time, and
the choice is logged). A monkeybiz derivatives folder is accepted too; its raw dataset is
then its ``DatasetLinks.raw``.

Matching (:func:`find_match`, :func:`match_plan`). The current subject's T1w content
checksum (:func:`~monkeybiz.utils.checksum.image_content_sha256`) is compared with the
checksum of every RAW T1w of each source study (``sub-*/[ses-*/]anat/*_T1w.nii[.gz]``),
in the order the studies are given; subject labels play no part. Source checksums are
cached in ``<source derivatives>/anat_checksums.json`` (in ``<work_dir>/anat_checksums/``
when that folder is not writable), keyed by real path and invalidated by size,
modification time and a change of the checksum version; the cache is merged with what
another job wrote meanwhile and replaced atomically, and ``--dry-run`` never writes it.
A raw match is used only when:

* the source's ``GeneratedBy[0].Version`` shares major and minor with the running
  monkeybiz version (:func:`compatibility`; otherwise the whole study is reported and
  not used, unless ``--anat-derivatives-force``, which uses it with a warning);
* the matched source subject was processed with the current subject's species and
  template (:func:`species_compatibility`, per subject, since a run may mix species):
  the source species is the ``Species`` of the subject's ``AnatomicalSources`` entry, or
  the description's ``Species`` when it names one species (outputs of earlier
  versions); the template (id and revision) must be one of the description's
  ``Template``. When the species is the same but its definition's sha256 differs
  (:func:`species_definition_change`: the species entry of the ``ConfigFiles`` of the
  source subject's preprocessed T1w sidecar, else of the description when it lists one
  species definition; the reference-region definitions may differ), the subject is used
  but the reference masks are rebuilt by the run from the reused ``probseg``, ``dseg``
  and template transform instead of copied, with a warning; a subject whose derivatives
  lack those inputs is not used;
* the matched source subject has a ``desc-template_mask`` (anatomy made since the
  brain-mask refinement; without it, its ``desc-brain_mask`` is the unrefined template
  mask, and it is refused unless ``--anat-derivatives-force``);
* the matched source subject has complete anatomical derivatives: preprocessed T1w,
  brain mask, ``dseg``, both template transforms, one ``probseg`` per tissue class and,
  from ``--level resampling``, every requested atlas (``dseg`` image, LUT and
  ``morph.tsv``) and reference region (mask and ``morph.tsv``);
* those derivatives were made from the matched raw T1w: the preprocessed T1w sidecar's
  ``SourceT1wChecksum`` equals the checksum, or (for outputs written before checksums
  were recorded) its ``Sources`` name that raw file;
* the source subject's run raised no ``brain_extraction`` or ``normalisation`` warning
  (:func:`source_qc_problems`: its anatomical per-stage warnings copies and its session
  ``warnings.json`` files), unless ``--anat-derivatives-force``: a wrong brain mask or
  template transform would otherwise be copied silently.

Every rejected candidate is reported (logged and kept in ``SubjectPlan.anat_notes``);
no match at all is logged at level 25.

Copy and relabel (:func:`copy_anat_derivatives`, run inside the workflow). Every file of
``<source>/sub-<old>/anat/`` is written to ``<out>/sub-<new>/anat/`` with ``sub-<old>``
replaced by ``sub-<new>`` in its name (entity boundaries only: ``sub-1`` never touches
``sub-10``). NIfTI and HDF5 files are hard-linked when source and output share a file
system (copied otherwise) and never modified; niworkflows' sink unlinks before writing,
so a later run into the same output cannot write through the link. TSV files are
rewritten with the same relabelling of their text. JSON sidecars are relabelled, then
``Sources`` becomes the one file they were copied from as a ``bids:<link>:`` URI (the
source study's monkeybiz derivatives, added to ``DatasetLinks`` under ``<link>``; a
study already in the output's ``DatasetLinks`` keeps its name, so per-participant jobs
agree, :func:`_link_name`),
``ReusedFrom`` records the source study, derivatives folder, subject and monkeybiz
version, and ``SourceT1wChecksum`` the matched checksum. The source's per-stage
anatomical QC and warnings copies (``sub-<old>/log/<run>/{qc,warnings}/anat_wf.*.json``,
newest run) are copied into this run's log folders, so the session ``qc.json`` keeps the
anatomical stages, plus ``anat_wf.anat_reuse.json`` describing the reuse.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from monkeybiz.utils.checksum import (
    CHECKSUM_VERSION,
    image_content_sha256,
)

LOGGER = logging.getLogger("monkeybiz.anat_reuse")

CACHE_NAME = "anat_checksums.json"
#: Source warning stages that refuse a reuse (unless ``--anat-derivatives-force``).
REFUSING_STAGES = frozenset({"brain_extraction", "normalisation"})
#: The reference-mask stage's log copy (``qc/`` and ``warnings/``), not copied when the
#: masks are rebuilt.
REFMASKS_LOG = "anat_wf.refmasks_wf.json"
_T1W_GLOBS = (
    "sub-*/anat/*_T1w.nii",
    "sub-*/anat/*_T1w.nii.gz",
    "sub-*/ses-*/anat/*_T1w.nii",
    "sub-*/ses-*/anat/*_T1w.nii.gz",
)


# ---------------------------------------------------------------------------------------
# Source studies
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceStudy:
    """A study whose monkeybiz anatomical derivatives may be reused.

    Attributes:
        root: The raw BIDS dataset (the study folder given on the command line, or the
            ``DatasetLinks.raw`` of a monkeybiz derivatives folder given directly).
        derivatives: The monkeybiz derivatives folder.
        version: ``GeneratedBy[0].Version`` of the derivatives.
        description: The derivatives' ``dataset_description.json``.
        link: The ``DatasetLinks`` name of ``derivatives`` in this run's outputs.
    """

    root: Path
    derivatives: Path
    version: str
    description: dict = field(hash=False, compare=False)
    link: str = ""


def _is_monkeybiz(folder: Path) -> dict | None:
    desc_file = folder / "dataset_description.json"
    if not desc_file.is_file():
        return None
    try:
        desc = json.loads(desc_file.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    gen = desc.get("GeneratedBy") or [{}]
    return desc if str(gen[0].get("Name", "")).lower() == "monkeybiz" else None


def _version_key(version: str):
    from packaging.version import InvalidVersion, Version

    try:
        return (1, Version(version))
    except InvalidVersion:
        return (0, Version("0"))


def load_source_study(study_dir: str | Path) -> SourceStudy:
    """Find the monkeybiz derivatives of a study folder (module docstring).

    Raises:
        ValueError: No monkeybiz derivatives, or no raw dataset for a derivatives
            folder given directly.
    """
    study = Path(study_dir).absolute()
    desc = _is_monkeybiz(study)
    if desc is not None:  # a monkeybiz derivatives folder given directly
        raw = (desc.get("DatasetLinks") or {}).get("raw")
        if not raw or not Path(raw).is_dir():
            raise ValueError(f"{study}: monkeybiz derivatives without a DatasetLinks.raw folder")
        version = str(desc["GeneratedBy"][0].get("Version", ""))
        return SourceStudy(Path(raw), study, version, desc)
    candidates = []
    for folder in sorted((study / "derivatives").glob("*")):
        desc = _is_monkeybiz(folder) if folder.is_dir() else None
        if desc is not None:
            version = str(desc["GeneratedBy"][0].get("Version", ""))
            mtime = (folder / "dataset_description.json").stat().st_mtime
            candidates.append(((_version_key(version), mtime), folder, version, desc))
    if not candidates:
        raise ValueError(f"{study}: no monkeybiz derivatives under {study / 'derivatives'}")
    candidates.sort(key=lambda c: c[0])
    _, folder, version, desc = candidates[-1]
    if len(candidates) > 1:
        LOGGER.log(
            25,
            "%s: %d monkeybiz derivatives folders; using the newest, %s (%s)",
            study,
            len(candidates),
            folder.name,
            version,
        )
    return SourceStudy(study, folder, version, desc)


def same_minor_version(version: str | None, running: str) -> bool:
    """Whether two monkeybiz versions share major and minor (``0.2.0`` and ``0.2.3``, or
    ``0.1.1.dev2``, but not ``0.2.0``); an unparseable version shares nothing."""
    import re

    def major_minor(v: str | None) -> tuple[str, str] | None:
        m = re.match(r"(\d+)\.(\d+)(?:\D|$)", str(v or ""))
        return (m.group(1), m.group(2)) if m else None

    ours = major_minor(running)
    return ours is not None and major_minor(version) == ours


#: Why a source without ``desc-template_mask`` is not reused: its anatomy predates the
#: brain-mask refinement (tissue refinement and CT skull clip,
#: :mod:`monkeybiz.workflows.anat.brainmask`), so its ``desc-brain_mask`` is the
#: unrefined template mask.
UNREFINED_MASK_REASON = (
    "its brain mask predates the brain-mask refinement (tissue refinement and CT skull "
    "clip; there is no desc-template_mask), so it is the unrefined template mask; run its "
    "anatomy again"
)


def compatibility(study: SourceStudy, force: bool = False) -> str:
    """Why ``study`` cannot serve this run, or ``""`` (the species and template are
    checked per subject, :func:`species_compatibility`).

    The monkeybiz version (``GeneratedBy[0].Version``) must share major and minor with
    the running one (:func:`same_minor_version`; a patch release does not change the
    anatomical workflow's outputs, and the source's QC gate, :func:`source_qc_problems`,
    is the real protection): a different minor version may have made a different brain
    mask or template transform. With ``force`` (``--anat-derivatives-force``) a version
    difference is logged as a warning and the study is used.
    """
    from monkeybiz import __version__

    if not same_minor_version(study.version, __version__):
        why = (f"made by monkeybiz {study.version}, not this run's {__version__} major and "
               "minor version")  # fmt: skip
        if not force:
            return f"{why} (--anat-derivatives-force reuses it anyway)"
        LOGGER.warning(
            "--anat-derivatives %s: %s; used because of --anat-derivatives-force",
            study.root,
            why,
        )
    return ""


def _source_qc_warnings(derivatives: Path, subject: str) -> list[str]:
    """The source subject's counted ``brain_extraction`` and ``normalisation`` warnings
    (:func:`source_qc_problems`), rescues included, each once as ``"<stage>: <message>"``."""
    from monkeybiz.reports.core import warning_tier

    entries: list = []
    _, stage_files = _source_logs_of(derivatives, subject)
    session_logs = sorted((derivatives / f"sub-{subject}").glob("**/log/warnings.json"))
    for path in [*stage_files, *session_logs]:
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        entries.extend(data.get("warnings", []) if isinstance(data, dict) else data)
    problems = [
        f"{e.get('stage')}: {e.get('message')}"
        for e in entries
        if isinstance(e, dict) and e.get("stage") in REFUSING_STAGES
        and warning_tier(e.get("stage"), str(e.get("message", ""))) != "advisory"
    ]
    return list(dict.fromkeys(problems))


def _is_rescue(problem: str) -> bool:
    from monkeybiz.workflows.anat.brainmask import CT_RESCUE_WARNING

    return problem.startswith(f"brain_extraction: {CT_RESCUE_WARNING}")


def _superseded_by_rescue(problem: str) -> bool:
    """Whether ``problem`` describes the extraction a CT rescue superseded: the
    quick-registration scale factor outside its range, the head/brain Dice below its
    floor and the no-start-fits advisory (the rescue's skull Dice guard and volume range
    vouch for the clipped mask)."""
    from monkeybiz.workflows.anat.brainmask import (
        HEAD_BRAIN_DICE_WARNING,
        NO_START_FITS_ADVISORY,
        SCALE_RANGE_WARNING,
    )

    prefixes = (SCALE_RANGE_WARNING, HEAD_BRAIN_DICE_WARNING, NO_START_FITS_ADVISORY)
    return problem.startswith(tuple(f"brain_extraction: {p}" for p in prefixes))


def source_qc_problems(derivatives: Path, subject: str) -> list[str]:
    """The source subject's ``brain_extraction`` and ``normalisation`` warnings.

    Read from the newest run's anatomical per-stage warnings copies
    (``sub-<subject>/log/<run>/warnings/anat_wf.*.json``) and from every session log
    (``sub-<subject>/[ses-*/]log/warnings.json``); each message once, as
    ``"<stage>: <message>"``. Advisories of those stages
    (:func:`monkeybiz.reports.core.warning_tier`, such as a head-pose search that ended
    beyond its rotation grid) do not count; a failed brain extraction does. A failed
    extraction rescued by the CT skull clip
    (:data:`~monkeybiz.workflows.anat.brainmask.CT_RESCUE_WARNING`, counted in the
    report) does not refuse either: its final mask passed the species range and the CT
    registration guard (:func:`source_qc_rescues` gives it, for the reuse note). With a
    rescue, the warnings of the extraction the clip superseded do not refuse either: the
    quick-registration scale factor outside its range
    (:data:`~monkeybiz.workflows.anat.brainmask.SCALE_RANGE_WARNING`), the head/brain Dice
    (:data:`~monkeybiz.workflows.anat.brainmask.HEAD_BRAIN_DICE_WARNING`) and the
    no-start-fits advisory. Every other warning, every ``normalisation`` warning included,
    still refuses.
    """
    found = _source_qc_warnings(derivatives, subject)
    rescued = any(_is_rescue(p) for p in found)
    return [p for p in found
            if not _is_rescue(p) and not (rescued and _superseded_by_rescue(p))]  # fmt: skip


def source_qc_rescues(derivatives: Path, subject: str) -> list[str]:
    """The source subject's CT rescue warnings (:func:`source_qc_problems`), as
    ``"<stage>: <message>"``: reused, with a note quoting them."""
    return [p for p in _source_qc_warnings(derivatives, subject) if _is_rescue(p)]


def _templates(desc: dict) -> list[tuple[Any, Any]]:
    template = desc.get("Template") or {}
    entries = template if isinstance(template, list) else [template]
    return [(t.get("id"), t.get("revision")) for t in entries if isinstance(t, dict)]


def source_species(study: SourceStudy, subject: str) -> str | None:
    """The Latin species name the source subject was processed as, or None.

    Its ``AnatomicalSources`` entry's ``Species``, else the description's ``Species``
    when that is one name (a description of one species).
    """
    desc = study.description
    entry = (desc.get("AnatomicalSources") or {}).get(f"sub-{subject}") or {}
    if isinstance(entry.get("Species"), str):
        return entry["Species"]
    species = desc.get("Species")
    return species if isinstance(species, str) else None


def species_compatibility(study: SourceStudy, subject: str, cfg) -> str:
    """Why the source subject cannot serve a subject of ``cfg``'s species, or ``""``.

    The source species (:func:`source_species`) must be the species' Latin name, and the
    species' template (id and revision) one of the description's ``Template``.
    """
    latin = cfg.species.species_latin
    found = source_species(study, subject)
    if found is None:
        return "the source records no species for this subject"
    if found != latin:
        return f"species {found!r} differs from this subject's {latin!r}"
    tpl = cfg.species.template
    templates = _templates(study.description)
    if (tpl.id, tpl.revision) not in templates:
        shown = ", ".join(f"{i} revision {r}" for i, r in templates) or "none"
        return f"template {shown} differs from this subject's {tpl.id} revision {tpl.revision}"
    return ""


def _species_record(meta: dict) -> dict | None:
    entries = [f for f in meta.get("ConfigFiles") or [] if f.get("layer") == "species"]
    return entries[0] if len(entries) == 1 else None


def species_definition_change(study: SourceStudy, preproc_json: Path | None, cfg) -> str:
    """Why the source subject's species definition differs from ``cfg``'s, or ``""``.

    Compares the ``sha256`` of the species entry of the ``ConfigFiles`` of the source's
    preprocessed T1w sidecar (``preproc_json``; the description's when the sidecar has
    none and the description lists one species definition) with ``cfg``'s. The
    reference-region definitions (the semiovale recipe, for example) live in that
    definition, so the source's reference masks may not be this run's.
    """
    current = cfg.species_file
    if current is None:
        return ""
    recorded = None
    if preproc_json is not None:
        try:
            recorded = _species_record(json.loads(preproc_json.read_text()))
        except (OSError, json.JSONDecodeError, AttributeError):
            recorded = None
    if recorded is None:
        recorded = _species_record(study.description)
    if recorded is None:
        return "the source records no species definition checksum"
    if recorded.get("sha256") != current.sha256:
        return (
            f"its species definition {recorded.get('path')} (sha256 "
            f"{str(recorded.get('sha256'))[:12]}...) differs from this subject's "
            f"{current.path} (sha256 {current.sha256[:12]}...)"
        )
    return ""


def is_ref_file(name: str) -> bool:
    """Whether a derivative file name is a reference-region mask, morph table or sidecar."""
    entities, suffix, _ = parse_name(name)
    return entities.get("desc") == "ref" and "label" in entities and suffix in ("mask", "morph")


def _cache_file(study: SourceStudy, work_dir: Path | None) -> Path:
    if os.access(study.derivatives, os.W_OK):
        return study.derivatives / CACHE_NAME
    key = hashlib.sha256(str(study.root).encode()).hexdigest()[:16]
    return Path(work_dir or ".") / "anat_checksums" / f"{key}.json"


def _cache_entries(cache_file: Path) -> dict:
    try:
        cached = json.loads(cache_file.read_text())
        return cached.get("t1w", {}) if cached.get("version") == CHECKSUM_VERSION else {}
    except (OSError, json.JSONDecodeError, AttributeError):
        return {}


def source_checksums(
    study: SourceStudy, work_dir: Path | None = None, write_cache: bool = True
) -> dict[str, str]:
    """Content checksum of every raw T1w of ``study``, keyed by path relative to its root.

    Cached (module docstring) by the file's real path (symbolic links resolved, so a
    study folder of links shares the entries of the dataset it points to); an entry is
    recomputed when the file's size or modification time changed. New entries are
    merged into the cache as it is on disk when writing (another job may have added
    its own) and the file is replaced atomically; ``write_cache=False`` (``--dry-run``)
    reads the cache and never writes it.
    """
    from monkeybiz.utils.bids import write_json_atomic

    cache_file = _cache_file(study, work_dir)
    entries = _cache_entries(cache_file)
    out, changed = {}, False
    paths = sorted({p for pattern in _T1W_GLOBS for p in study.root.glob(pattern)})
    for path in paths:
        if not path.is_file():  # a broken link (annexed content not fetched)
            continue
        key = str(path.resolve())
        st = path.stat()
        entry = entries.get(key)
        if not entry or entry.get("size") != st.st_size or entry.get("mtime_ns") != st.st_mtime_ns:
            entry = {
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "sha256": image_content_sha256(path),
            }
            entries[key] = entry
            changed = True
        out[path.relative_to(study.root).as_posix()] = entry["sha256"]
    if changed and write_cache:
        payload = {
            "description": "Content checksums of raw T1w images, by real path (monkeybiz "
            "--anat-derivatives cache)",
            "version": CHECKSUM_VERSION,
            "t1w": {**_cache_entries(cache_file), **entries},
        }
        try:
            write_json_atomic(cache_file, payload, indent=2)
        except OSError as exc:
            LOGGER.debug("Could not write the checksum cache %s: %s", cache_file, exc)
    return out


# ---------------------------------------------------------------------------------------
# Derivative files of a subject
# ---------------------------------------------------------------------------------------


def parse_name(name: str) -> tuple[dict[str, str], str, str]:
    """``(entities, suffix, extension)`` of a BIDS file name (``.nii.gz`` kept whole)."""
    stem, _, ext = name.partition(".")
    *parts, suffix = stem.split("_")
    entities = dict(p.split("-", 1) for p in parts if "-" in p)
    return entities, suffix, f".{ext}" if ext else ""


def find_file(files: list[Path], suffix: str, ext: str, **entities: str | None) -> Path | None:
    """The first of ``files`` with this suffix, extension and entities.

    An entity given as None must be absent; entities not given are ignored.
    """
    for path in sorted(files):
        ents, suf, e = parse_name(path.name)
        if suf != suffix or e != ext:
            continue
        if all(ents.get(k.rstrip("_")) == v for k, v in entities.items()):
            return path
    return None


def anat_roles(
    files: list[Path], cfg, atlas_labels: list[str], ref_names: list[str]
) -> tuple[dict[str, Any], list[str]]:
    """Map the anatomical outputs the PET workflows need to files; list what is missing.

    Returns:
        ``(roles, missing)``: ``roles`` has ``t1w_preproc``, ``t1w_mask``, ``t1w_dseg``,
        ``anat2std_xfm``, ``std2anat_xfm``, ``t1w_std`` (may be None), ``t1w_tpms``
        (tissue-class order), ``atlases`` (``label: (dseg, lut, morph)``) and ``refs``
        (``name: (mask, morph)``); ``missing`` names every required file not found.
    """
    from monkeybiz.workflows.anat.segmentation import tissue_classes

    tpl = cfg.species.template.id
    roles: dict[str, Any] = {
        "t1w_preproc": find_file(files, "T1w", ".nii.gz", desc="preproc", space=None),
        "t1w_mask": find_file(files, "mask", ".nii.gz", desc="brain", label=None),
        "t1w_dseg": find_file(files, "dseg", ".nii.gz", desc=None, seg=None),
        "anat2std_xfm": find_file(files, "xfm", ".h5", from_="T1w", to=tpl),
        "std2anat_xfm": find_file(files, "xfm", ".h5", from_=tpl, to="T1w"),
        "t1w_std": find_file(files, "T1w", ".nii.gz", desc="preproc", space=tpl),
    }
    missing = [
        k
        for k in ("t1w_preproc", "t1w_mask", "t1w_dseg", "anat2std_xfm", "std2anat_xfm")
        if roles[k] is None
    ]
    roles["t1w_tpms"] = []
    for _, name in tissue_classes(cfg):
        path = find_file(files, "probseg", ".nii.gz", label=name)
        roles["t1w_tpms"].append(path)
        if path is None:
            missing.append(f"label-{name}_probseg")
    roles["atlases"], roles["refs"] = {}, {}
    for label in atlas_labels:
        found = tuple(
            find_file(files, suffix, ext, desc="preproc", seg=label)
            for suffix, ext in (("dseg", ".nii.gz"), ("dseg", ".tsv"), ("morph", ".tsv"))
        )
        roles["atlases"][label] = found
        missing += [
            f"seg-{label} {n}"
            for n, f in zip(("dseg", "LUT", "morph"), found, strict=True)
            if f is None
        ]
    for ref in ref_names:
        found = tuple(
            find_file(files, suffix, ext, desc="ref", label=ref)
            for suffix, ext in (("mask", ".nii.gz"), ("morph", ".tsv"))
        )
        roles["refs"][ref] = found
        missing += [
            f"label-{ref} {n}" for n, f in zip(("mask", "morph"), found, strict=True) if f is None
        ]
    return roles, missing


def subject_anat_files(derivatives: Path, subject: str) -> list[Path]:
    """Every file of ``<derivatives>/sub-<subject>/anat/`` named ``sub-<subject>_*``."""
    folder = derivatives / f"sub-{subject}" / "anat"
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.name.startswith(f"sub-{subject}_")
    )


# ---------------------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AnatMatch:
    """A source subject whose anatomical derivatives replace the anatomical workflow.

    Attributes:
        study: The source study.
        subject: The SOURCE subject label (without ``sub-``).
        raw_t1w: The matched raw T1w, relative to ``study.root``.
        checksum: The shared T1w content checksum.
        species_change: Why the source subject's species definition differs from this
            subject's (:func:`species_definition_change`), or ``""``: the reference
            masks are then rebuilt instead of copied.
    """

    study: SourceStudy
    subject: str
    raw_t1w: str
    checksum: str
    species_change: str = ""

    def reused_from(self) -> dict[str, str]:
        """The ``ReusedFrom`` value of the copied sidecars and ``AnatomicalSources``."""
        return {
            "StudyPath": str(self.study.root),
            "DerivativesPath": str(self.study.derivatives),
            "Subject": f"sub-{self.subject}",
            "MonkeybizVersion": self.study.version,
        }

    def describe(self) -> str:
        """``<study> (sub-<old>, monkeybiz <version>)``."""
        return f"{self.study.root} (sub-{self.subject}, monkeybiz {self.study.version})"


def _made_from(anat_json: Path, raw_rel: str, checksum: str) -> bool:
    """Whether the derivatives described by ``anat_json`` were made from the raw T1w.

    A recorded ``SourceT1wChecksum`` must equal ``checksum``; without one, ``Sources``
    must name ``raw_rel``.
    """
    try:
        meta = json.loads(anat_json.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    if "SourceT1wChecksum" in meta:
        return meta["SourceT1wChecksum"] == checksum
    return any(str(s).split(":", 2)[-1] == raw_rel for s in meta.get("Sources", []))


def find_match(
    checksum: str,
    studies: list[SourceStudy],
    cfg,
    atlas_labels: list[str],
    ref_names: list[str],
    work_dir: Path | None = None,
    write_cache: bool = True,
    force: bool = False,
) -> tuple[AnatMatch | None, list[str]]:
    """The first usable source subject whose raw T1w has content ``checksum``.

    Args:
        checksum: The current T1w's content checksum.
        studies: Compatible source studies, in command-line order.
        cfg: The subject's configuration (species: tissue classes, template, species
            definition checksum).
        atlas_labels: Atlases the run needs (empty below ``--level resampling``).
        ref_names: Reference regions the run needs (empty below ``resampling``).
        work_dir: Fallback checksum cache location.
        write_cache: False under ``--dry-run`` (:func:`source_checksums`).
        force: ``--anat-derivatives-force``: a source whose anatomical QC warned
            (:func:`source_qc_problems`), or one without ``desc-template_mask``
            (:data:`UNREFINED_MASK_REASON`), is used, with a note, instead of refused.

    Returns:
        ``(match, notes)``: ``notes`` explains every raw match that was not used (and a
        forced one).
    """
    notes = []
    for study in studies:
        for rel, digest in source_checksums(study, work_dir, write_cache).items():
            if digest != checksum:
                continue
            source_sub = Path(rel).parts[0].removeprefix("sub-")
            where = f"{study.root}: sub-{source_sub} ({rel})"
            why = species_compatibility(study, source_sub, cfg)
            if why:
                notes.append(f"{where} has the same T1w, but {why}; not used")
                continue
            files = subject_anat_files(study.derivatives, source_sub)
            preproc = find_file(files, "T1w", ".nii.gz", desc="preproc", space=None)
            change = species_definition_change(
                study,
                preproc.with_name(preproc.name.replace(".nii.gz", ".json")) if preproc else None,
                cfg,
            )
            rebuild = bool(change and ref_names)
            roles, missing = anat_roles(files, cfg, atlas_labels, [] if rebuild else ref_names)
            if missing and rebuild:
                notes.append(
                    f"{where} has the same T1w, but {change}, and its "
                    "reference masks cannot be rebuilt from its derivatives (missing "
                    f"{', '.join(missing)}); not used"
                )
                continue
            if missing:
                notes.append(
                    f"{where} has the same T1w but incomplete anatomical "
                    f"derivatives (missing {', '.join(missing)}); not used"
                )
                continue
            if find_file(files, "mask", ".nii.gz", desc="template", label=None) is None:
                if not force:
                    notes.append(f"{where} has the same T1w, but {UNREFINED_MASK_REASON}; "
                                 "not used (--anat-derivatives-force reuses it anyway)")
                    continue
                notes.append(f"{where}: {UNREFINED_MASK_REASON}; used because of "
                             "--anat-derivatives-force")  # fmt: skip
            sidecar = roles["t1w_preproc"].with_name(
                roles["t1w_preproc"].name.replace(".nii.gz", ".json")
            )
            if not _made_from(sidecar, rel, checksum):
                notes.append(
                    f"{where} has the same T1w but its anatomical derivatives were "
                    "made from another T1w; not used"
                )
                continue
            problems = source_qc_problems(study.derivatives, source_sub)
            if problems and not force:
                notes.append(
                    f"{where} has the same T1w but its anatomical QC warned "
                    f"({'; '.join(problems)}); not used (--anat-derivatives-force reuses "
                    "it anyway)"
                )
                continue
            if problems:
                notes.append(
                    f"{where}: its anatomical QC warned ({'; '.join(problems)}); used "
                    "because of --anat-derivatives-force"
                )
            for rescue in source_qc_rescues(study.derivatives, source_sub):
                notes.append(f"{where}: {rescue}; used (the rescued mask passed the "
                             "species range and the CT registration check)")  # fmt: skip
            if change and ref_names:
                LOGGER.warning(
                    "--anat-derivatives %s: %s; its reference masks will be rebuilt, not "
                    "copied", where, change,
                )  # fmt: skip
            return AnatMatch(study, source_sub, rel, checksum, change), notes
    return None, notes


def _link_name(study: SourceStudy, taken: set[str], existing: dict | None = None) -> str:
    """The ``DatasetLinks`` name of a source study: ``anat<folder name>[<n>]``.

    ``existing`` (the output's ``DatasetLinks``, from an earlier run or another
    participant's job) wins: a link already pointing at this study's derivatives keeps
    its name, so every job writes the same name for the same study; a name taken by
    another folder is skipped.
    """
    for name, path in (existing or {}).items():
        try:
            if Path(str(path)).resolve() == study.derivatives.resolve():
                return name
        except (OSError, RuntimeError):
            continue
    taken = set(taken) | set(existing or {})
    base = re.sub(r"[^A-Za-z0-9]+", "", study.root.name) or "study"
    name, i = f"anat{base}", 2
    while name in taken:
        name, i = f"anat{base}{i}", i + 1
    return name


def match_plan(
    plan,
    study_dirs: list[Path],
    cfg,
    atlas_labels: list[str] | None = None,
    ref_names: list[str] | None = None,
    work_dir: Path | None = None,
    taken_links: set[str] | None = None,
    existing_links: dict[str, str] | None = None,
    write_cache: bool = True,
    force: bool = False,
    resampling: bool = True,
) -> dict[str, Path]:
    """Look up every subject with anatomical outputs in the source studies.

    Sets ``t1w_checksum``, ``anat_reuse`` and ``anat_notes`` on each
    :class:`~monkeybiz.utils.bids.SubjectPlan` of ``plan.with_anatomy``. Each subject is
    matched with its own configuration (:func:`~monkeybiz.utils.bids.subject_config`,
    its species).

    Args:
        plan: The :class:`~monkeybiz.utils.bids.ProcessingPlan` (species assigned).
        study_dirs: ``--anat-derivatives`` folders.
        cfg: The run's configuration.
        atlas_labels: Atlases the run needs; None: each subject's
            (:func:`~monkeybiz.workflows.base.selected_atlases`, none below
            ``resampling``).
        ref_names: Reference regions the run needs; None: each subject's.
        work_dir: Fallback checksum cache location.
        taken_links: ``DatasetLinks`` names already used (``raw``, ``templateflow``).
        existing_links: The output's existing ``DatasetLinks`` (:func:`_link_name`).
        write_cache: False under ``--dry-run``: the checksum cache is not written.
        force: ``--anat-derivatives-force`` (:func:`compatibility`, :func:`find_match`).
        resampling: ``--level`` is ``resampling`` or ``full`` (atlases and reference
            regions are needed); used when ``atlas_labels`` or ``ref_names`` is None.

    Returns:
        ``{link name: source derivatives folder}`` of the studies actually used, for
        ``DatasetLinks``.

    Raises:
        ValueError: A folder has no monkeybiz derivatives.
    """
    from monkeybiz.utils.bids import subject_config
    from monkeybiz.workflows.base import selected_atlases, selected_refs

    taken = set(taken_links or ())
    studies = []
    for folder in study_dirs:
        study = load_source_study(folder)
        why = compatibility(study, force)
        if why:
            LOGGER.warning("--anat-derivatives %s: %s; not used", study.root, why)
            for sub in plan.with_anatomy:
                sub.anat_notes.append(f"{study.root}: {why}; not used")
            continue
        study = replace(study, link=_link_name(study, taken, existing_links))
        taken.add(study.link)
        studies.append(study)
    used: dict[str, Path] = {}
    for sub in plan.with_anatomy:
        checksum = subject_checksum(sub)
        sub_cfg = subject_config(cfg, sub)
        atlases = atlas_labels
        if atlases is None:
            atlases = selected_atlases(sub_cfg) if resampling else []
        refs = ref_names
        if refs is None:
            refs = selected_refs(sub_cfg) if resampling else []
        match, notes = find_match(
            checksum, studies, sub_cfg, atlases, refs, work_dir, write_cache, force
        )
        sub.anat_notes.extend(notes)
        for note in notes:
            LOGGER.warning("sub-%s: %s", sub.subject, note)
        if match is None:
            LOGGER.log(
                25,
                "sub-%s: no anatomical derivatives match T1w %s (content sha256 "
                "%s...) in %s; the anatomical workflow runs",
                sub.subject,
                sub.t1w.name,
                checksum[:12],
                ", ".join(str(s.root) for s in studies) or "no usable study",
            )
            continue
        sub.anat_reuse = match
        used[match.study.link] = match.study.derivatives
        LOGGER.log(
            25, "sub-%s: anatomical derivatives reused from %s", sub.subject, match.describe()
        )
    return used


def subject_checksum(sub) -> str:
    """The content checksum of a subject plan's T1w, computed once."""
    if getattr(sub, "t1w_checksum", None) is None:
        sub.t1w_checksum = image_content_sha256(sub.t1w)
    return sub.t1w_checksum


# ---------------------------------------------------------------------------------------
# Copy with relabelling
# ---------------------------------------------------------------------------------------


def relabel(text: str, old: str, new: str) -> str:
    """Replace the entity ``sub-<old>`` by ``sub-<new>`` (whole labels only).

    Applied to whole file names and to the whole text of TSV and JSON files, so a
    ``sub-<old>`` inside an absolute path is rewritten too: a path into the source
    study (a QC file's input, a work-directory ``Sources`` entry) then names the new
    label and no longer points at a real file. Such paths are informational only;
    ``Sources`` of every copied sidecar is replaced after relabelling by the real source
    file (``bids:<link>:``).
    """
    return re.sub(rf"(?<![A-Za-z0-9])sub-{re.escape(old)}(?![A-Za-z0-9])", f"sub-{new}", text)


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def planned_files(match: AnatMatch, output_dir: Path, subject: str) -> list[tuple[Path, Path]]:
    """``(source file, destination)`` of every anatomical derivative to copy.

    The reference-region files are left out when the species definition changed
    (``match.species_change``): the run rebuilds them.
    """
    dst_dir = Path(output_dir) / f"sub-{subject}" / "anat"
    return [
        (src, dst_dir / relabel(src.name, match.subject, subject))
        for src in subject_anat_files(match.study.derivatives, match.subject)
        if not (match.species_change and is_ref_file(src.name))
    ]


def _source_logs(match: AnatMatch) -> tuple[list[Path], list[Path]]:
    """The newest source run's per-stage anatomical ``qc`` and ``warnings`` copies."""
    return _source_logs_of(match.study.derivatives, match.subject)


def _source_logs_of(derivatives: Path, subject: str) -> tuple[list[Path], list[Path]]:
    log_dir = derivatives / f"sub-{subject}" / "log"
    for run in sorted((p for p in log_dir.glob("*") if p.is_dir()), reverse=True):
        qc = sorted((run / "qc").glob("anat_wf.*.json"))
        if qc:
            return qc, sorted((run / "warnings").glob("anat_wf.*.json"))
    return [], []


def _described_file(sidecar: Path) -> Path:
    """The data file a sidecar describes (the image before a same-stem ``.tsv``)."""
    stem = sidecar.name.split(".")[0]
    data = sorted(
        (p for p in sidecar.parent.glob(f"{stem}.*") if p.name != sidecar.name),
        key=lambda p: (p.name.endswith(".tsv"), p.name),
    )
    return data[0] if data else sidecar


def copy_anat_derivatives(
    match: AnatMatch,
    output_dir: str | Path,
    subject: str,
    warnings_dir: str | Path | None = None,
    anat_meta: dict | None = None,
) -> dict[Path, Path]:
    """Copy the matched subject's anatomical derivatives under ``subject`` (module docs).

    Args:
        match: The match.
        output_dir: This run's derivatives root.
        subject: The NEW subject label.
        warnings_dir: This run's per-stage warnings folder (the QC copies go to ``qc/``
            next to it); the source's anatomical stage copies and
            ``anat_wf.anat_reuse.json`` are written there. None skips the logs.
        anat_meta: This run's ``T1wAcquisitionTime`` and ``T1wAgeAtPetYears``; the
            source's own ``T1wAgeAtPetYears`` (the age at another study's PET) is dropped.

    Returns:
        ``{source file: written file}``.
    """
    written = {}
    reused_from = match.reused_from()
    for src, dst in planned_files(match, Path(output_dir), subject):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.name.endswith(".json"):
            meta = json.loads(relabel(src.read_text(), match.subject, subject))
            rel = _described_file(src).relative_to(match.study.derivatives).as_posix()
            meta["Sources"] = [f"bids:{match.study.link}:{rel}"]
            meta["ReusedFrom"] = reused_from
            meta["SourceT1wChecksum"] = match.checksum
            meta.pop("T1wAgeAtPetYears", None)  # the source study's PET, not this one's
            meta.update(anat_meta or {})
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.write_text(json.dumps(meta, indent=2, sort_keys=True))
        elif src.name.endswith(".tsv"):
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.write_text(relabel(src.read_text(), match.subject, subject))
        else:
            _link_or_copy(src, dst)
        written[src] = dst
    if warnings_dir is not None:
        _copy_logs(match, subject, Path(warnings_dir))
    return written


def _copy_logs(match: AnatMatch, subject: str, warnings_dir: Path) -> None:
    from monkeybiz import __version__

    qc_dir = warnings_dir.parent / "qc"
    qc_files, warning_files = _source_logs(match)
    if match.species_change:  # the reference masks are rebuilt: not the source's QC
        qc_files = [f for f in qc_files if f.name != REFMASKS_LOG]
        warning_files = [f for f in warning_files if f.name != REFMASKS_LOG]
    for files, folder in ((qc_files, qc_dir), (warning_files, warnings_dir)):
        folder.mkdir(parents=True, exist_ok=True)
        for src in files:
            (folder / src.name).write_text(relabel(src.read_text(), match.subject, subject))
    info = {
        "ReusedFrom": match.reused_from(),
        "SourceT1wChecksum": match.checksum,
        "RawT1w": match.raw_t1w,
        "source_qc_found": bool(qc_files),
    }
    (qc_dir / "anat_wf.anat_reuse.json").write_text(json.dumps(info, indent=2))
    # Stage "anat_reuse" is a note, not a warning (reports.core.NOTE_STAGES): reuse is
    # provenance. A missing source QC is a real warning, under its own stage.
    entries = [{"stage": "anat_reuse",
                "message": f"anatomical derivatives reused from {match.describe()}"}]
    # only reachable with --anat-derivatives-force
    if not same_minor_version(match.study.version, __version__):
        entries.append({"stage": "anat_reuse_version",
                        "message": f"anatomical derivatives reused from {match.study.root} "
                        f"were made by monkeybiz {match.study.version}, not this run's "
                        f"{__version__} (--anat-derivatives-force)"})
    if not qc_files:
        entries.append({"stage": "anat_reuse_qc",
                        "message": f"anatomical derivatives reused from {match.study.root}, "
                        "but the source run's anatomical QC was not found: the anatomical "
                        "QC tables are empty"})
    if match.species_change:
        entries.append(
            {
                "stage": "species_layer",
                "message": f"anatomical derivatives reused from {match.study.root}, but "
                f"{match.species_change}: the reference masks were rebuilt with this "
                "subject's species definition from the reused segmentation and template "
                "transform; "
                "the other anatomical derivatives are the source's",
            }
        )
    (warnings_dir / "anat_wf.anat_reuse.json").write_text(json.dumps(entries, indent=2))


def match_to_dict(match: AnatMatch) -> dict:
    """A JSON-safe form of ``match`` (Nipype node input)."""
    s = match.study
    return {
        "study": {
            "root": str(s.root),
            "derivatives": str(s.derivatives),
            "version": s.version,
            "link": s.link,
        },
        "subject": match.subject,
        "raw_t1w": match.raw_t1w,
        "checksum": match.checksum,
        "species_change": match.species_change,
    }


def match_from_dict(d: dict) -> AnatMatch:
    """Inverse of :func:`match_to_dict`."""
    s = d["study"]
    study = SourceStudy(
        Path(s["root"]),
        Path(s["derivatives"]),
        s["version"],
        {},
        s["link"],
    )
    return AnatMatch(study, d["subject"], d["raw_t1w"], d["checksum"],
                     d.get("species_change", ""))  # fmt: skip
