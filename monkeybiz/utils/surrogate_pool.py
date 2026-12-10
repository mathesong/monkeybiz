"""The donor pool of surrogate T1w images, admitted like reused anatomy, deduplicated by content.

A subject with PET and a CT but no MR gets a surrogate T1w made from a donor animal's
anatomy (``--surrogate-anat``). The donors are subjects whose anatomical derivatives
already exist, in the current study and in the ``--anat-derivatives`` study folders;
discovery and admission reuse :mod:`monkeybiz.utils.anat_reuse`.

Studies (:func:`donor_pool`). The current study comes first (:func:`current_study`: the
raw dataset with this run's output folder as its derivatives, ``link=""``), then each
``--anat-derivatives`` folder in command-line order (:func:`~monkeybiz.utils.anat_reuse.
load_source_study`, with its ``DatasetLinks`` name from
:func:`~monkeybiz.utils.anat_reuse._link_name`). A folder that is not a monkeybiz study,
or a study refused by :func:`~monkeybiz.utils.anat_reuse.compatibility` (another minor
version, unless ``force``), contributes a note and no donor.

Candidates. Every raw T1w of each study (:func:`~monkeybiz.utils.anat_reuse.
source_checksums`), keyed by its content checksum. Identity is that checksum, never the
subject label. The pool keeps every admitted copy; :func:`donors_for` deduplicates after
the species filter: the first species-compatible copy of a checksum (the same animal and
image in another study, or the same study given twice) is the donor, later ones add the
note ``"<where>: same T1w as <first> (deduplicated)"``. The current study's donors
therefore win over those of the other studies, and earlier studies over later ones. A
copy that is not admitted or not compatible never blocks a later copy of its image.

Admission. Each refusal is a note naming the donor and the reason; nothing raises:

* the subject has a ``desc-preproc_T1w`` (no ``space``) and a ``desc-brain_mask`` (no
  ``label``), and both load with nibabel. Only the header is read (fast): a file whose
  data block is truncated passes here and fails its registration later, where it becomes
  a ``registration failed`` row of the candidate table;
* the subject has a ``desc-template_mask``: without it its anatomy predates the
  brain-mask refinement and its ``desc-brain_mask`` is the unrefined template mask, which
  would bias the cavity and skull scores that rank and guard the candidates
  (:data:`~monkeybiz.utils.anat_reuse.UNREFINED_MASK_REASON`); refused unless ``force``,
  which admits it with a note;
* the preprocessed T1w sidecar has no ``SurrogateAnatomy`` (a surrogate is never a donor);
* the derivatives were made from this raw T1w
  (:func:`~monkeybiz.utils.anat_reuse._made_from`);
* the subject's anatomical QC raised no ``brain_extraction`` or ``normalisation``
  warning (:func:`~monkeybiz.utils.anat_reuse.source_qc_problems`), unless ``force``
  (``--anat-derivatives-force``), which admits it with a note; a failed extraction
  rescued by the CT skull clip is admitted, with a note quoting the rescue warning (the
  size warnings of the extraction it superseded do not refuse it either).

A current-study subject with a raw T1w and no anatomical derivatives in the output
folder is noted as not selected in this run, or as one whose run did not produce them.

Species (:func:`donors_for`). The pool is filtered per target subject: a donor is kept
when :func:`~monkeybiz.utils.anat_reuse.species_compatibility` accepts it for the
target's configuration (same species and template).

Donor CT (:func:`find_donor_ct`). For the CT-to-CT bridge, a donor's raw CT and its
CT-to-T1w transform are found through the transform's sidecar. The transforms are
``sub-<s>/anat/*_from-ct_to-T1w_mode-image_xfm.txt`` (the anatomical workflow's, written
for a subject with a usable CT) then ``sub-<s>/**/pet/*_from-ct_to-T1w_mode-image_xfm.txt``
(the PET sessions'), each sorted. A transform whose sidecar records a failed registration
check (``RegistrationCheck.Passed`` false: the CT skull interior it carries missed the T1w
brain mask, so the clip refused it) is passed over, and so is every other transform whose
sidecar names the same raw CT (a PET session that reused the anatomical registration holds
the same matrix without the check): a wrong matrix would carry the donor anatomy onto the
target CT in the wrong place. The study's own CT comes first: the first transform whose
``.json`` lists a ``bids:raw:`` CT (``*_ct.nii[.gz]``) that exists in the study and is not
empty. Only when none does, the first transform copied from another study by
``--anat-derivatives`` (its ``Sources`` a ``bids:<link>:`` transform, ``<link>`` in the
derivatives' ``DatasetLinks``) whose linked sidecar names a raw CT that exists in the
linked study (and does not record a failed check), followed one link deep: that CT with
this study's copy of the transform (the same matrix: the T1w is the same image). Every
other case passes to the next transform; a donor without one (or whose only transforms
failed their check) is a CT-to-T1w candidate.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Set
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from monkeybiz.utils.anat_reuse import (
    UNREFINED_MASK_REASON,
    SourceStudy,
    _link_name,
    _made_from,
    compatibility,
    find_file,
    load_source_study,
    source_checksums,
    source_qc_problems,
    source_qc_rescues,
    species_compatibility,
    subject_anat_files,
)

if TYPE_CHECKING:
    from monkeybiz.conf import MonkeybizConfig

LOGGER = logging.getLogger("monkeybiz.surrogate_pool")

#: The ``desc-preproc_T1w`` sidecar key that marks a surrogate anatomy.
SURROGATE_KEY = "SurrogateAnatomy"
_CT_SUFFIXES = ("_ct.nii.gz", "_ct.nii")
_CT_XFM_SUFFIX = "_from-ct_to-T1w_mode-image_xfm.txt"
#: Where a subject's CT-to-T1w transforms are, in search order: the anatomical
#: workflow's (a subject without PET, or anatomy reused from another study), then the
#: PET sessions'.
_CT_XFM_GLOBS = (f"anat/*{_CT_XFM_SUFFIX}", f"**/pet/*{_CT_XFM_SUFFIX}")


@dataclass(frozen=True)
class Donor:
    """A subject whose anatomy may be registered onto a target CT as a surrogate T1w.

    Attributes:
        study: The study holding the donor's derivatives (``link`` is ``""`` for the
            current study).
        subject: The donor's subject label in that study (without ``sub-``).
        raw_t1w: The donor's raw T1w, relative to ``study.root``.
        checksum: The raw T1w content checksum (the donor's identity).
        t1w_preproc: The donor's ``desc-preproc_T1w``.
        brain_mask: The donor's ``desc-brain_mask``.
        ct: The donor's raw CT, for the CT-to-CT bridge (:func:`find_donor_ct`), or None.
        ct2t1w_xfm: The donor's CT-to-T1w transform, or None.
    """

    study: SourceStudy
    subject: str
    raw_t1w: str
    checksum: str
    t1w_preproc: Path
    brain_mask: Path
    ct: Path | None = None
    ct2t1w_xfm: Path | None = None

    def identity(self) -> dict[str, str]:
        """The ``Donor`` object of the ``SurrogateAnatomy`` record and candidate rows."""
        return {
            "StudyPath": str(self.study.root),
            "DerivativesPath": str(self.study.derivatives),
            "Subject": f"sub-{self.subject}",
            "RawT1w": self.raw_t1w,
            "SourceT1wChecksum": self.checksum,
            "MonkeybizVersion": self.study.version,
        }

    def describe(self) -> str:
        """``<study>: sub-<s> (<raw T1w>)``, the donor as notes name it."""
        return f"{self.study.root}: sub-{self.subject} ({self.raw_t1w})"

    def uri(self, path: Path) -> str:
        """A BIDS URI of one of the donor's files.

        A file of the derivatives is ``bids::<rel>`` in the current study (``link`` is
        ``""``) and ``bids:<link>:<rel>`` in another; a raw file of the current study is
        ``bids:raw:<rel>``. Any other path (a raw file of another study, which has no
        ``DatasetLinks`` entry) is returned as an absolute path.
        """
        path = Path(path).absolute()
        if path.is_relative_to(self.study.derivatives):
            rel = path.relative_to(self.study.derivatives).as_posix()
            return f"bids:{self.study.link}:{rel}"
        if not self.study.link and path.is_relative_to(self.study.root):
            return f"bids:raw:{path.relative_to(self.study.root).as_posix()}"
        return str(path)


def current_study(bids_dir: Path, output_dir: Path) -> SourceStudy:
    """The current study as a donor source: the raw dataset and this run's outputs.

    Args:
        bids_dir: The raw BIDS dataset.
        output_dir: This run's derivatives folder (may not exist yet).

    Returns:
        ``SourceStudy(bids_dir, output_dir, <running version>, <output description or
        {}>, link="")``.
    """
    from monkeybiz import __version__

    output_dir = Path(output_dir).absolute()
    try:
        description = json.loads((output_dir / "dataset_description.json").read_text())
    except (OSError, json.JSONDecodeError):
        description = {}
    if not isinstance(description, dict):
        description = {}
    return SourceStudy(Path(bids_dir).absolute(), output_dir, __version__, description, link="")


def _readable(path: Path) -> str:
    """Why nibabel cannot load the image header of ``path``, or ``""``."""
    import nibabel as nib

    try:
        nib.load(str(path))
    except Exception as exc:  # noqa: BLE001 - any nibabel failure means unreadable
        return f"{type(exc).__name__}: {exc}"
    return ""


def _sidecar(image: Path) -> Path:
    return image.with_name(image.name.split(".")[0] + ".json")


def _admit(
    study: SourceStudy,
    subject: str,
    rel: str,
    checksum: str,
    force: bool,
    no_files_note: str,
) -> tuple[Donor | None, list[str]]:
    """The donor for one raw T1w of ``study``, or None, with the notes (module docstring)."""
    where = f"{study.root}: sub-{subject} ({rel})"
    files = subject_anat_files(study.derivatives, subject)
    if not files:
        return None, [no_files_note]
    preproc = find_file(files, "T1w", ".nii.gz", desc="preproc", space=None)
    mask = find_file(files, "mask", ".nii.gz", desc="brain", label=None)
    required = (("desc-preproc_T1w", preproc), ("desc-brain_mask", mask))
    missing = [name for name, path in required if path is None]
    if missing:
        return None, [f"{where}: no {' or '.join(missing)}; not a donor"]
    notes = []
    if find_file(files, "mask", ".nii.gz", desc="template", label=None) is None:
        if not force:
            return None, [f"{where}: {UNREFINED_MASK_REASON}; not a donor "
                          "(--anat-derivatives-force admits it anyway)"]  # fmt: skip
        notes.append(f"{where}: {UNREFINED_MASK_REASON}; a donor because of "
                     "--anat-derivatives-force")  # fmt: skip
    for image in (preproc, mask):
        why = _readable(image)
        if why:
            return None, [f"{where}: {image.name} cannot be read ({why}); not a donor"]
    try:
        meta = json.loads(_sidecar(preproc).read_text())
    except (OSError, json.JSONDecodeError):
        meta = {}
    if isinstance(meta, dict) and SURROGATE_KEY in meta:
        return None, [f"{where}: its anatomy is a surrogate ({SURROGATE_KEY} in "
                      f"{_sidecar(preproc).name}); a surrogate is never a donor"]  # fmt: skip
    if not _made_from(_sidecar(preproc), rel, checksum):
        return None, [f"{where}: its anatomical derivatives were made from another T1w; "
                      "not a donor"]  # fmt: skip
    problems = source_qc_problems(study.derivatives, subject)
    if problems and not force:
        return None, [f"{where}: its anatomical QC warned ({'; '.join(problems)}); not a "
                      "donor (--anat-derivatives-force admits it anyway)"]  # fmt: skip
    if problems:
        notes.append(f"{where}: its anatomical QC warned ({'; '.join(problems)}); a donor "
                     "because of --anat-derivatives-force")  # fmt: skip
    for rescue in source_qc_rescues(study.derivatives, subject):
        notes.append(f"{where}: {rescue}; a donor (the rescued mask passed the species "
                     "range and the CT registration check)")  # fmt: skip
    found = find_donor_ct(study, subject)
    ct, xfm = found if found else (None, None)
    return Donor(study, subject, rel, checksum, preproc, mask, ct, xfm), notes


def donor_pool(
    bids_dir: Path,
    output_dir: Path,
    study_dirs: list[Path],
    *,
    selected: set[str],
    work_dir: Path | None,
    write_cache: bool,
    force: bool = False,
    taken_links: Set[str] = frozenset(),
    existing_links: dict | None = None,
) -> tuple[list[Donor], list[str]]:
    """Every admitted copy of a donor in the current study and the ``--anat-derivatives`` studies.

    Copies of the same T1w (same checksum) are all kept; :func:`donors_for` deduplicates
    them after the species filter, so a refused first copy does not hide a usable one.

    Args:
        bids_dir: The raw BIDS dataset of this run.
        output_dir: This run's derivatives folder (the current study's derivatives).
        study_dirs: ``--anat-derivatives`` folders, in command-line order.
        selected: Labels of the subjects this run processes (without ``sub-``); only
            changes the note of a current-study subject without derivatives.
        work_dir: Fallback checksum cache location
            (:func:`~monkeybiz.utils.anat_reuse.source_checksums`).
        write_cache: False under ``--dry-run``: the checksum cache is not written.
        force: ``--anat-derivatives-force``: another minor version and a QC warning are
            admitted with a note instead of refused.
        taken_links: ``DatasetLinks`` names already used (``raw``, ``templateflow``).
        existing_links: The output's existing ``DatasetLinks``
            (:func:`~monkeybiz.utils.anat_reuse._link_name`).

    Returns:
        ``(pool, notes)``: the donors in pool order (current study first, then the
        studies in command-line order, each by raw T1w path) and why every other
        candidate was left out.
    """
    notes: list[str] = []
    studies = [current_study(bids_dir, output_dir)]
    taken = set(taken_links)
    for folder in study_dirs:
        try:
            study = load_source_study(folder)
        except ValueError as exc:
            notes.append(f"{exc}; no donor from it")
            continue
        why = compatibility(study, force)
        if why:
            notes.append(f"{study.root}: {why}; no donor from it")
            continue
        study = replace(study, link=_link_name(study, taken, existing_links))
        taken.add(study.link)
        studies.append(study)
    pool: list[Donor] = []
    for study in studies:
        current = not study.link
        for rel, checksum in source_checksums(study, work_dir, write_cache).items():
            subject = Path(rel).parts[0].removeprefix("sub-")
            where = f"{study.root}: sub-{subject} ({rel})"
            if current:
                why = ("not selected in this run" if subject not in selected
                       else "its run did not produce them")  # fmt: skip
                no_files = (f"sub-{subject}: no anatomical derivatives in "
                            f"{study.derivatives} ({why})")  # fmt: skip
            else:
                no_files = f"{where}: no anatomical derivatives in {study.derivatives}"
            donor, why_not = _admit(study, subject, rel, checksum, force, no_files)
            notes.extend(why_not)
            if donor is not None:
                pool.append(donor)
    return pool, notes


def donors_for(pool: list[Donor], cfg: MonkeybizConfig) -> tuple[list[Donor], list[str]]:
    """The donors of ``pool`` that can serve a target of ``cfg``'s species, one per T1w.

    The first species-compatible copy of each T1w content checksum is kept; a later
    compatible copy adds the note ``"<where>: same T1w as <first> (deduplicated)"``.

    Args:
        pool: The donor pool (:func:`donor_pool`).
        cfg: The target subject's configuration (its species and template).

    Returns:
        ``(donors, notes)``: the donors kept, in pool order, and why each other one
        was left out (:func:`~monkeybiz.utils.anat_reuse.species_compatibility`).
    """
    kept, notes = [], []
    first: dict[str, str] = {}
    for donor in pool:
        why = species_compatibility(donor.study, donor.subject, cfg)
        if why:
            notes.append(f"{donor.describe()}: {why}; not a donor for this subject")
        elif donor.checksum in first:
            notes.append(f"{donor.describe()}: same T1w as {first[donor.checksum]} "
                         "(deduplicated)")  # fmt: skip
        else:
            first[donor.checksum] = donor.describe()
            kept.append(donor)
    return kept, notes


def _read_sidecar(sidecar: Path) -> dict:
    """A sidecar's fields; empty when unreadable or not a JSON object."""
    try:
        meta = json.loads(sidecar.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return meta if isinstance(meta, dict) else {}


def _sources(meta: dict) -> list[str]:
    """The ``Sources`` of a sidecar (:func:`_read_sidecar`) as strings; empty when not a list."""
    sources = meta.get("Sources")
    return [str(s) for s in sources] if isinstance(sources, list) else []


def _check_failed(meta: dict) -> bool:
    """Whether a transform sidecar records a failed CT to T1w registration check."""
    check = meta.get("RegistrationCheck")
    return isinstance(check, dict) and check.get("Passed") is False


def _raw_ct_of(study: SourceStudy, sources: list[str]) -> Path | None:
    """The first ``bids:raw:`` CT of ``sources`` that exists in ``study.root``, not empty."""
    for source in sources:
        if not source.startswith("bids:raw:") or not source.endswith(_CT_SUFFIXES):
            continue
        ct = study.root / source.removeprefix("bids:raw:")
        try:
            if ct.is_file() and ct.stat().st_size:
                return ct
        except OSError:
            continue
    return None


def _linked_ct_of(study: SourceStudy, sources: list[str]) -> Path | None:
    """The raw CT of a transform copied from another study, one link deep, or None.

    A ``bids:<link>:<rel>`` source ending in the transform's suffix, ``<link>`` a key of
    ``DatasetLinks`` in the study's derivatives ``dataset_description.json`` (a relative
    path resolves against the derivatives folder): the linked folder is loaded as a
    study, the linked transform's own sidecar is read and its ``bids:raw:`` CT in the
    linked study's root is returned. A linked sidecar whose sources are links again is
    not followed. Every failure gives None.
    """
    try:
        links = json.loads((study.derivatives / "dataset_description.json").read_text())
        links = links.get("DatasetLinks") or {}
    except (OSError, json.JSONDecodeError, AttributeError):
        return None
    if not isinstance(links, dict):
        return None
    for source in sources:
        parts = source.split(":", 2)
        if len(parts) != 3 or parts[0] != "bids" or not parts[2].endswith(_CT_XFM_SUFFIX):
            continue
        target = links.get(parts[1])
        if not parts[1] or not target:
            continue
        try:
            linked = load_source_study(study.derivatives / str(target))
        except (OSError, ValueError):
            continue
        meta = _read_sidecar((linked.derivatives / parts[2]).with_suffix(".json"))
        if _check_failed(meta):  # the copy may predate the check; the original records it
            continue
        ct = _raw_ct_of(linked, _sources(meta))
        if ct is not None:
            return ct
    return None


def find_donor_ct(study: SourceStudy, subject: str) -> tuple[Path, Path] | None:
    """The donor's raw CT and its CT-to-T1w transform, or None (module docstring).

    Args:
        study: The donor's study.
        subject: The donor's subject label (without ``sub-``).

    Returns:
        ``(raw CT, from-ct_to-T1w transform)``: the first transform (``anat/`` before
        ``pet/``, each sorted; a transform whose sidecar records a failed registration
        check, ``RegistrationCheck.Passed`` false, is passed over, and so is every other
        transform whose sidecar names the same raw CT, a PET session's own registration of
        that CT included: conservative by design) whose sidecar names a
        raw CT that exists in ``study.root`` and is not empty; failing that, the first
        whose sidecar links to a transform of another study whose raw CT exists there (the
        CT of that study, with this study's copy of the transform).
    """
    folder = study.derivatives / f"sub-{subject}"
    xfms = [x for pattern in _CT_XFM_GLOBS for x in sorted(folder.glob(pattern))]
    metas = {xfm: _read_sidecar(xfm.with_suffix(".json")) for xfm in xfms}
    sources = {xfm: _sources(metas[xfm]) for xfm in xfms}
    # A PET session that reused the anatomical registration holds the same failed matrix
    # without the check, so every transform naming a raw CT whose check failed goes too,
    # also one the PET session registered itself (conservative by design).
    failed = {src for xfm in xfms if _check_failed(metas[xfm]) for src in sources[xfm]
              if src.startswith("bids:raw:") and src.endswith(_CT_SUFFIXES)}  # fmt: skip
    xfms = [xfm for xfm in xfms if not _check_failed(metas[xfm])
            and not failed.intersection(sources[xfm])]  # fmt: skip
    for resolve in (_raw_ct_of, _linked_ct_of):
        for xfm in xfms:
            ct = resolve(study, sources[xfm])
            if ct is not None:
                return ct, xfm
    return None
