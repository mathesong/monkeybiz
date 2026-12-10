"""Pure-Python reader of the PETFit contract for a PETPrep-style derivatives tree.

Reproduces, without pandas or any R dependency, the file discovery and
tacs/morph pairing logic that PETFit 0.1.3 (R) actually implements in
``find_tacs_folders``, ``create_tacs_morph_mapping`` and
``extract_bids_attributes_from_filename`` (see ``docs/petfit-contract.md`` for
the full derivation). It reads a PETPrep output directory and monkeybiz's own
output directory alike, so keep this module dependency-light
(``csv``, ``json``, ``pathlib``, ``re``, ``dataclasses`` only).
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

#: BIDS entities read by petfit::extract_bids_attributes_from_filename.
ENTITY_KEYS: tuple[str, ...] = (
    "sub",
    "ses",
    "trc",
    "rec",
    "task",
    "run",
    "desc",
    "seg",
    "label",
)

_ENTITY_RE = re.compile(r"([a-zA-Z]+)-([a-zA-Z0-9]+)")
_DESC_TAIL_RE = re.compile(r"_desc-[^_]+.*$")
_TACS_SUFFIX_RE = re.compile(r"_tacs\.tsv$")
_COMBINED_REGIONS_RE = re.compile(r"desc-combinedregions_tacs\.tsv$")


def extract_bids_attributes_from_filename(path: Path) -> dict[str, str | None]:
    """Parse a derivatives filename the way petfit's R function does.

    Entities are matched with the order-independent regex
    ``([a-zA-Z]+)-([a-zA-Z0-9]+)`` against the whole basename (so
    ``desc-preproc_seg-gtm`` and ``seg-gtm_desc-preproc`` parse identically),
    filling ``None`` for any of :data:`ENTITY_KEYS` that is absent. A ``pet``
    identifier is derived by stripping the ``_desc-...`` tail (everything from
    the first ``_desc-`` to the end of the filename) and, failing that, a
    trailing ``_tacs.tsv``.

    Args:
        path: Path to a ``*_tacs.tsv`` or ``*_morph.tsv`` file.

    Returns:
        A dict with one key per entry in :data:`ENTITY_KEYS` plus ``pet``.
    """
    name = path.name
    attrs: dict[str, str] = {}
    for key, value in _ENTITY_RE.findall(name):
        attrs[key] = value  # a repeated key keeps its last match, as in R
    result: dict[str, str | None] = {key: attrs.get(key) for key in ENTITY_KEYS}
    pet = _DESC_TAIL_RE.sub("", name)
    pet = _TACS_SUFFIX_RE.sub("", pet)
    result["pet"] = pet
    return result


def find_tacs_folders(derivatives_dir: Path) -> list[Path]:
    """Reproduce petfit::find_tacs_folders.

    Immediate subdirectories of ``derivatives_dir`` (typically subject
    directories) that contain, anywhere below them, at least one
    ``*_tacs.tsv`` file that is not a ``desc-combinedregions_tacs.tsv``.

    Args:
        derivatives_dir: A PETPrep-style derivatives directory.

    Returns:
        Sorted list of qualifying subdirectories. Empty if none qualify
        (petfit itself raises in that case; this reader leaves that decision
        to the caller).
    """
    if not derivatives_dir.is_dir():
        return []
    subdirs = sorted(p for p in derivatives_dir.iterdir() if p.is_dir())

    def has_tacs(subdir: Path) -> bool:
        return any(
            not _COMBINED_REGIONS_RE.search(f.name) for f in subdir.rglob("*_tacs.tsv")
        )

    return [subdir for subdir in subdirs if has_tacs(subdir)]


def _list_tacs_files(subject_dir: Path) -> list[Path]:
    return sorted(
        f for f in subject_dir.rglob("*_tacs.tsv") if not _COMBINED_REGIONS_RE.search(f.name)
    )


def _list_morph_files(subject_dir: Path) -> list[Path]:
    return sorted(subject_dir.rglob("*_morph.tsv"))


def _match_key(attrs: dict[str, str | None]) -> str | None:
    return attrs["seg"] if attrs["seg"] is not None else attrs["label"]


def _pair_tacs_and_morph(
    tacs_files: list[Path], morph_files: list[Path]
) -> dict[Path, Path | None]:
    """Reproduce petfit::create_tacs_morph_mapping's join for one subject folder.

    Pairing key is ``coalesce(seg, label)`` plus ``sub``; ``ses`` and ``run``
    must agree only where both the tacs and morph filename carry that entity.
    When several morph files match, the first (by sorted path) wins, mirroring
    the R code's ``dplyr::slice(1)`` after grouping by ``tacs_path``. A tacs
    file with neither ``seg`` nor ``label`` is not part of petfit's mapping at
    all; here it simply maps to ``None`` rather than being dropped, so every
    discovered tacs file still gets an entry in :class:`PetfitView`.
    """
    morph_attrs = [(path, extract_bids_attributes_from_filename(path)) for path in morph_files]
    pairing: dict[Path, Path | None] = {}
    for tacs_path in tacs_files:
        tacs_attrs = extract_bids_attributes_from_filename(tacs_path)
        key = _match_key(tacs_attrs)
        if key is None:
            pairing[tacs_path] = None
            continue
        candidates = [
            morph_path
            for morph_path, m_attrs in morph_attrs
            if _match_key(m_attrs) == key
            and m_attrs["sub"] == tacs_attrs["sub"]
            and (
                m_attrs["ses"] is None
                or tacs_attrs["ses"] is None
                or m_attrs["ses"] == tacs_attrs["ses"]
            )
            and (
                m_attrs["run"] is None
                or tacs_attrs["run"] is None
                or m_attrs["run"] == tacs_attrs["run"]
            )
        ]
        pairing[tacs_path] = candidates[0] if candidates else None
    return pairing


def _read_tsv_header(path: Path) -> list[str]:
    with path.open(newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        return next(reader, [])


def _read_tsv_column(path: Path, column: str) -> list[str]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return [row[column] for row in reader if column in row]


def _read_sidecar(tacs_path: Path) -> dict | None:
    json_path = tacs_path.with_suffix(".json")
    if not json_path.exists():
        return None
    with json_path.open() as handle:
        return json.load(handle)


@dataclass(frozen=True)
class TacsEntry:
    """One ``*_tacs.tsv`` file plus everything PETFit pairs with it.

    Attributes:
        tacs_path: Path to the ``*_tacs.tsv`` file.
        entities: Parsed BIDS entities (see :data:`ENTITY_KEYS`) plus ``pet``.
        columns: The tacs file's header row, in file order.
        morph_path: The paired ``*_morph.tsv`` file, or ``None`` if the tacs
            file carries neither ``seg`` nor ``label``, or no morph file
            matched.
        morph_columns: The paired morph file's header row, or ``None``.
        morph_names: The paired morph file's ``name`` column values, in row
            order, or ``None`` if there is no pairing or no ``name`` column.
        sidecar: The parsed ``*_tacs.json`` sidecar next to the tacs file, or
            ``None`` if it does not exist.
        tacs_units_nested: The sidecar's nested ``radioactivity.Units`` value (the
            only units field ``petfit:::detect_original_tac_units`` reads), or
            ``None`` if the sidecar or that field is absent.
    """

    tacs_path: Path
    entities: dict[str, str | None]
    columns: list[str]
    morph_path: Path | None
    morph_columns: list[str] | None
    morph_names: list[str] | None
    sidecar: dict | None
    tacs_units_nested: str | None = None


@dataclass(frozen=True)
class PetfitView:
    """The view of a derivatives directory that PETFit's R functions build.

    Attributes:
        derivatives_dir: The directory this view was read from.
        entries: One :class:`TacsEntry` per discovered ``*_tacs.tsv`` file.
    """

    derivatives_dir: Path
    entries: list[TacsEntry]

    @property
    def tacs_files(self) -> list[Path]:
        """All discovered tacs file paths, in the same order as ``entries``."""
        return [entry.tacs_path for entry in self.entries]


def _nested_units(sidecar: dict | None) -> str | None:
    radioactivity = (sidecar or {}).get("radioactivity")
    return radioactivity.get("Units") if isinstance(radioactivity, dict) else None


def read_petfit_view(derivatives_dir: Path) -> PetfitView:
    """Read a PETPrep-style derivatives directory the way PETFit does.

    Discovers subject directories with :func:`find_tacs_folders`, then within
    each one pairs every ``*_tacs.tsv`` file with its ``*_morph.tsv`` file
    following :func:`_pair_tacs_and_morph`, and reads each file's header row
    (and the morph file's ``name`` column, and the tacs sidecar JSON).

    Args:
        derivatives_dir: A PETPrep-style (or monkeybiz) derivatives directory,
            e.g. a PETPrep or a monkeybiz output directory.

    Returns:
        A :class:`PetfitView` with one entry per discovered tacs file.
    """
    derivatives_dir = Path(derivatives_dir)
    entries: list[TacsEntry] = []
    for subject_dir in find_tacs_folders(derivatives_dir):
        tacs_files = _list_tacs_files(subject_dir)
        morph_files = _list_morph_files(subject_dir)
        pairing = _pair_tacs_and_morph(tacs_files, morph_files)
        for tacs_path in tacs_files:
            morph_path = pairing.get(tacs_path)
            morph_columns = _read_tsv_header(morph_path) if morph_path else None
            morph_names = (
                _read_tsv_column(morph_path, "name")
                if morph_path and morph_columns and "name" in morph_columns
                else None
            )
            sidecar = _read_sidecar(tacs_path)
            entries.append(
                TacsEntry(
                    tacs_path=tacs_path,
                    entities=extract_bids_attributes_from_filename(tacs_path),
                    columns=_read_tsv_header(tacs_path),
                    morph_path=morph_path,
                    morph_columns=morph_columns,
                    morph_names=morph_names,
                    sidecar=sidecar,
                    tacs_units_nested=_nested_units(sidecar),
                )
            )
    return PetfitView(derivatives_dir=derivatives_dir, entries=entries)
