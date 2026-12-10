"""Tests for monkeybiz/utils/contract.py against the PETFit contract.

Runs against every derivatives directory named in ``DERIVATIVES_DIR_FIXTURES``
(fixture names, each skipping when its directory is absent): a PETPrep output
(``petprep_reference_dir``, set ``MONKEYBIZ_PETPREP_REFERENCE`` to a PETPrep derivatives
directory) and a monkeybiz output of the synthetic dataset (``monkeybiz_synthetic_dir``,
set ``MONKEYBIZ_SYNTHETIC_OUT`` to a monkeybiz output directory, for example the
``out_hmc`` directory the end-to-end test leaves in its pytest temporary directory).
The assertions are plain functions so that ``tests/test_end_to_end_synthetic.py`` runs
the same ones on its fresh output (:func:`assert_contract`). See
docs/petfit-contract.md for the R function backing each claim.

Region columns: on PETPrep output the TAC columns and the paired morph
``name`` column are the same set. On monkeybiz output the TAC columns are a subset of
the morph names, and every morph name missing from the TAC columns either has
``volume-mm3`` 0 or is named in the TAC sidecar ``Warnings`` (a label present in the
T1w-space atlas but absent from the PET grid has no TAC column; PETFit drops it with the
rest of the non-intersecting names).
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from monkeybiz.utils.contract import PetfitView, TacsEntry, read_petfit_view

#: Fixtures (each returning a derivatives directory, skipping when absent) that
#: every contract test runs against.
DERIVATIVES_DIR_FIXTURES: list[str] = ["petprep_reference_dir", "monkeybiz_synthetic_dir"]

#: The subset of those that are monkeybiz output directories: they must also satisfy the
#: "monkeybiz additions" of docs/petfit-contract.md, and their region columns follow the
#: subset rule instead of strict equality.
MONKEYBIZ_DIR_FIXTURES: list[str] = ["monkeybiz_synthetic_dir"]


def assert_monkeybiz_additions(view: PetfitView) -> None:
    """Assert what monkeybiz adds to the PETFit contract, for one output directory.

    Every TAC sidecar carries the flat ``Units`` and the nested
    ``radioactivity.Units`` field (the one ``petfit:::detect_original_tac_units``
    reads), both ``"kBq/mL"``.
    """
    assert view.entries, f"{view.derivatives_dir}: no tacs files found"
    for entry in view.entries:
        assert entry.sidecar is not None, f"{entry.tacs_path}: no sidecar JSON found"
        assert entry.sidecar.get("Units") == "kBq/mL", f"{entry.tacs_path}: flat Units"
        assert entry.tacs_units_nested == "kBq/mL", (
            f"{entry.tacs_path}: radioactivity.Units is {entry.tacs_units_nested!r}, "
            "expected 'kBq/mL'"
        )


def assert_finds_tacs(view: PetfitView) -> None:
    """find_tacs_folders / create_tacs_morph_mapping must find something."""
    assert len(view.tacs_files) >= 1, f"{view.derivatives_dir}: no tacs files"


def assert_frame_columns_first(view: PetfitView) -> None:
    """calculate_segmentation_mean_tac selects frame_start/frame_end by name, but
    PETPrep always writes them first; check both the presence (what petfit needs) and
    the PETPrep ordering (what monkeybiz must reproduce).
    """
    for entry in view.entries:
        assert entry.columns[:2] == ["frame_start", "frame_end"], (
            f"{entry.tacs_path}: expected frame_start, frame_end as the first two "
            f"columns, got {entry.columns[:2]}"
        )
        assert len(entry.columns[2:]) >= 1, f"{entry.tacs_path}: no region columns found"


def _paired(view: PetfitView) -> list[TacsEntry]:
    paired = [entry for entry in view.entries if entry.morph_path is not None]
    assert paired, "no tacs file paired with a morph file"
    return paired


def assert_morph_columns(view: PetfitView) -> None:
    """get_region_volumes_from_morph / calculate_segmentation_mean_tac need index,
    name and volume-mm3 in every paired morph.tsv.
    """
    for entry in _paired(view):
        assert entry.morph_columns is not None
        missing = {"index", "name", "volume-mm3"} - set(entry.morph_columns)
        assert not missing, (
            f"{entry.morph_path}: missing required morph.tsv columns {missing} "
            f"(has {entry.morph_columns})"
        )


def _named_in(name: str, warnings: list[str]) -> bool:
    pattern = re.compile(rf"(?<![\w]){re.escape(name)}(?![\w])")
    return any(pattern.search(w) for w in warnings)


def assert_region_columns(view: PetfitView, *, strict: bool) -> None:
    """Region columns against the paired morph ``name`` column (module docstring).

    PETFit intersects the two silently and drops whatever does not match, warning only
    if the intersection is empty (docs/petfit-contract.md, "Required TSV columns").

    Args:
        view: The PETFit view.
        strict: Same set (PETPrep output); otherwise the monkeybiz subset
            rule.
    """
    for entry in _paired(view):
        region_columns = set(entry.columns[2:])
        morph_names = set(entry.morph_names or [])
        where = f"{entry.tacs_path} vs {entry.morph_path}"
        if strict:
            assert region_columns == morph_names, (
                f"{where}: only in tacs {sorted(region_columns - morph_names)}, "
                f"only in morph {sorted(morph_names - region_columns)}"
            )
            continue
        assert region_columns <= morph_names, (
            f"{where}: TAC columns not in morph.tsv {sorted(region_columns - morph_names)}"
        )
        with entry.morph_path.open(newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        volumes = {r["name"]: float(r["volume-mm3"]) for r in rows}
        warnings = list((entry.sidecar or {}).get("Warnings", []))
        unexplained = [
            name
            for name in sorted(morph_names - region_columns)
            if volumes[name] != 0 and not _named_in(name, warnings)
        ]
        assert not unexplained, (
            f"{where}: morph names without a TAC column, a zero volume or a sidecar "
            f"warning: {unexplained}"
        )


def assert_injected_radioactivity(view: PetfitView) -> None:
    """extract_pet_metadata_from_tacs_json reads InjectedRadioactivity from the flat
    top-level sidecar next to the tacs.tsv.
    """
    for entry in view.entries:
        assert entry.sidecar is not None, f"{entry.tacs_path}: no sidecar JSON found"
        assert "InjectedRadioactivity" in entry.sidecar, (
            f"{entry.tacs_path}: sidecar missing InjectedRadioactivity"
        )


def assert_contract(view: PetfitView, *, monkeybiz: bool) -> None:
    """Every contract item; ``monkeybiz`` adds the monkeybiz additions and subset rule."""
    assert_finds_tacs(view)
    assert_frame_columns_first(view)
    assert_morph_columns(view)
    assert_region_columns(view, strict=not monkeybiz)
    assert_injected_radioactivity(view)
    if monkeybiz:
        assert_monkeybiz_additions(view)


@pytest.fixture(params=DERIVATIVES_DIR_FIXTURES)
def contract_case(request: pytest.FixtureRequest) -> tuple[PetfitView, bool]:
    """``(view, is_monkeybiz)`` of one derivatives directory (skips if absent)."""
    view = read_petfit_view(request.getfixturevalue(request.param))
    return view, request.param in MONKEYBIZ_DIR_FIXTURES


def test_finds_at_least_one_tacs_file(contract_case) -> None:
    assert_finds_tacs(contract_case[0])


def test_tacs_columns_start_with_frame_start_and_frame_end(contract_case) -> None:
    assert_frame_columns_first(contract_case[0])


def test_paired_morph_files_have_required_columns(contract_case) -> None:
    assert_morph_columns(contract_case[0])


def test_region_columns_match_morph_names(contract_case) -> None:
    view, is_monkeybiz = contract_case
    assert_region_columns(view, strict=not is_monkeybiz)


def test_sidecar_has_injected_radioactivity(contract_case) -> None:
    assert_injected_radioactivity(contract_case[0])


@pytest.mark.parametrize("fixture_name", MONKEYBIZ_DIR_FIXTURES)
def test_monkeybiz_additions(fixture_name: str, request: pytest.FixtureRequest) -> None:
    """monkeybiz output directories also satisfy the monkeybiz additions."""
    assert_monkeybiz_additions(read_petfit_view(request.getfixturevalue(fixture_name)))


def _write_tsv(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join("\t".join(row) + "\n" for row in rows))


def test_session_pet_pairs_with_subject_level_anat(tmp_path: Path) -> None:
    """A tacs file under ses-B/pet/ pairs with a ses-less morph file under anat/,
    as monkeybiz writes them (docs/petfit-contract.md, "monkeybiz additions").
    """
    tacs = tmp_path / "sub-01/ses-B/pet/sub-01_ses-B_desc-preproc_seg-x_tacs.tsv"
    morph = tmp_path / "sub-01/anat/sub-01_desc-preproc_seg-x_morph.tsv"
    _write_tsv(tacs, [["frame_start", "frame_end", "a+b"], ["0", "10", "1.5"]])
    _write_tsv(morph, [["index", "name", "volume-mm3"], ["1", "a+b", "100.0"]])
    sidecar = {"Units": "kBq/mL", "radioactivity": {"Units": "kBq/mL"},
               "InjectedRadioactivity": 1.0}
    tacs.with_suffix(".json").write_text(json.dumps(sidecar))

    view = read_petfit_view(tmp_path)
    assert [e.tacs_path for e in view.entries] == [tacs]
    (entry,) = view.entries
    assert entry.entities["ses"] == "B"
    assert entry.morph_path == morph
    assert entry.morph_names == ["a+b"]
    assert entry.tacs_units_nested == "kBq/mL"
    assert_monkeybiz_additions(view)


def test_nested_units_absent_is_none(petprep_reference_dir: Path) -> None:
    """PETPrep writes only the flat Units field, so the nested value is None."""
    view = read_petfit_view(petprep_reference_dir)
    assert view.entries
    assert all(e.tacs_units_nested is None for e in view.entries)
    with pytest.raises(AssertionError):
        assert_monkeybiz_additions(view)


def test_subset_rule_on_monkeybiz_output(tmp_path: Path) -> None:
    """Missing TAC columns are fine when their volume is 0 or a warning names them."""
    tacs = tmp_path / "sub-01/pet/sub-01_desc-preproc_seg-x_tacs.tsv"
    morph = tmp_path / "sub-01/anat/sub-01_desc-preproc_seg-x_morph.tsv"
    _write_tsv(tacs, [["frame_start", "frame_end", "a", "b"], ["0", "10", "1", "2"]])
    rows = [["index", "name", "volume-mm3"], ["1", "a", "5"], ["2", "b", "5"],
            ["3", "c", "0"], ["4", "tiny", "8.0"]]
    _write_tsv(morph, rows)
    sidecar = {"Units": "kBq/mL", "radioactivity": {"Units": "kBq/mL"},
               "InjectedRadioactivity": 1.0,
               "Warnings": ["x: region tiny (index 4) has 0 PET voxels"]}
    tacs.with_suffix(".json").write_text(json.dumps(sidecar))
    view = read_petfit_view(tmp_path)
    assert_contract(view, monkeybiz=True)
    with pytest.raises(AssertionError):
        assert_region_columns(view, strict=True)

    sidecar["Warnings"] = ["x: region tinyish has 0 PET voxels"]  # not a whole-name match
    tacs.with_suffix(".json").write_text(json.dumps(sidecar))
    with pytest.raises(AssertionError, match="tiny"):
        assert_region_columns(read_petfit_view(tmp_path), strict=False)
