"""Tests for BIDS input collection and processing plans (``monkeybiz/utils/bids.py``)."""

import json
import logging
import shutil
from pathlib import Path

import pytest

from monkeybiz.conf import load_config
from monkeybiz.utils.bids import (
    SKIP_NO_PET,
    SKIP_NO_T1W,
    SKIP_NO_T1W_NO_CT,
    SKIP_SURROGATE_NO_CT_USE,
    SURROGATE_PENDING,
    SURROGATE_STAGE,
    acquisition_time,
    age_years,
    anchor_from_record,
    choose_anat_ct,
    choose_anchor_ct,
    collect_data,
    load_surrogate,
    make_layout,
    plan_processing,
    surrogate_sidecar_path,
    surrogate_t1w_path,
    write_derivative_description,
)
from tests.surrogate_helpers import example_record, save_surrogate

SES = "sub-01/ses-01"


@pytest.fixture
def bids_copy(synthetic_bids, tmp_path) -> Path:
    """A writable copy of the synthetic dataset."""
    return Path(shutil.copytree(synthetic_bids, tmp_path / "bids"))


def _add_session(root: Path, ses: str, *, pet: bool = False, t1w: bool = False) -> None:
    """Copy ses-01's PET and/or T1w into a new session, renaming the entities."""
    for datatype, wanted in (("pet", pet), ("anat", t1w)):
        if not wanted:
            continue
        dst = root / f"sub-01/ses-{ses}/{datatype}"
        dst.mkdir(parents=True)
        for f in (root / SES / datatype).iterdir():
            shutil.copy(f, dst / f.name.replace("ses-01", f"ses-{ses}"))


def test_collect_data_finds_pet_t1w_and_ct(synthetic_bids):
    data = collect_data(make_layout(synthetic_bids), "sub-01")
    assert data.subject == "01"
    assert len(data.pet) == 1
    run = data.pet[0]
    assert run.path == synthetic_bids / SES / "pet/sub-01_ses-01_trc-18FSYNTH_pet.nii.gz"
    assert run.session == "01"
    assert run.entities["tracer"] == "18FSYNTH"
    assert len(run.sidecar["FrameDuration"]) == 12
    assert data.t1w == synthetic_bids / SES / "anat/sub-01_ses-01_T1w.nii.gz"
    assert data.ct == {"01": synthetic_bids / SES / "ct/sub-01_ses-01_ct.nii.gz"}
    assert data.ct_for("01") == data.ct["01"]
    assert data.ct_missing == {}


def test_collect_data_session_argument_accepts_prefix(synthetic_bids):
    data = collect_data(make_layout(synthetic_bids), "01", session="ses-01")
    assert [r.session for r in data.pet] == ["01"]
    assert data.ct_for("01") is not None


def test_zero_byte_ct_is_excluded_with_a_note(bids_copy, caplog):
    ct = bids_copy / SES / "ct/sub-01_ses-01_ct.nii.gz"
    ct.write_bytes(b"")
    with caplog.at_level(logging.WARNING, logger="monkeybiz"):
        data = collect_data(make_layout(bids_copy), "01")
    assert data.ct == {}
    assert data.ct_missing == {"01": f"empty CT file {ct.name}"}
    assert any("zero bytes" in n for n in data.notes)
    assert "zero bytes" in caplog.text


def test_valid_ct_clears_earlier_empty_ct_reason(bids_copy):
    ct_dir = bids_copy / SES / "ct"
    (ct_dir / "sub-01_ses-01_acq-a_ct.nii.gz").write_bytes(b"")  # sorts first, empty
    data = collect_data(make_layout(bids_copy), "01")
    assert data.ct == {"01": ct_dir / "sub-01_ses-01_ct.nii.gz"}
    assert data.ct_missing == {}
    assert any("zero bytes" in n for n in data.notes)


def test_missing_ct_is_noted(bids_copy):
    shutil.rmtree(bids_copy / SES / "ct")
    data = collect_data(make_layout(bids_copy), "01")
    assert data.ct == {}
    assert data.ct_missing == {"01": "no CT file"}
    assert any("no CT" in n for n in data.notes)


def test_subject_without_t1w_is_skipped(bids_copy):
    shutil.rmtree(bids_copy / SES / "anat")
    plan = plan_processing(make_layout(bids_copy))
    assert [(e.subject, e.session, e.action, e.reason) for e in plan.entries] == [
        ("01", "01", "skip", SKIP_NO_T1W)
    ]
    assert plan.processed == []


def test_t1w_from_another_session_is_used(bids_copy):
    _add_session(bids_copy, "02", pet=True)
    plan = plan_processing(make_layout(bids_copy))
    assert [(e.session, e.action) for e in plan.entries] == [("01", "process"), ("02", "process")]
    ses02 = plan.entries[1].data
    assert ses02.t1w.name == "sub-01_ses-01_T1w.nii.gz"
    assert any("from ses-01" in n for n in ses02.notes)
    # ses-02 has no CT of its own; the ses-01 CT is never borrowed.
    assert ses02.ct_for("02") is None
    assert ses02.ct_missing == {"02": "no CT file"}


def test_same_session_t1w_is_preferred(bids_copy):
    _add_session(bids_copy, "02", pet=True, t1w=True)
    layout = make_layout(bids_copy)
    assert collect_data(layout, "01", "02").t1w.name == "sub-01_ses-02_T1w.nii.gz"
    assert collect_data(layout, "01", "01").t1w.name == "sub-01_ses-01_T1w.nii.gz"
    # Without a session, the first by session then run.
    assert collect_data(layout, "01").t1w.name == "sub-01_ses-01_T1w.nii.gz"


PET_NAME = "pet/sub-01_ses-01_trc-18FSYNTH_pet.nii.gz"


def _scans(root: Path, ses: str, acq: dict[str, str]) -> None:
    """Write ``sub-01_ses-<ses>_scans.tsv`` with an ``acq_time`` per file."""
    lines = ["filename\tacq_time", *(f"{k}\t{v}" for k, v in acq.items())]
    (root / f"sub-01/ses-{ses}/sub-01_ses-{ses}_scans.tsv").write_text("\n".join(lines) + "\n")


def test_nearest_t1w_by_acquisition_time(bids_copy, caplog):
    """Of two T1w images, the one acquired closest to the PET is used, even from
    another session; the choice is logged with both dates."""
    _add_session(bids_copy, "02", t1w=True)  # a later T1w, filed in its own session
    _scans(bids_copy, "01", {PET_NAME: "2025-06-16T11:57:52",
                             "anat/sub-01_ses-01_T1w.nii.gz": "2010-01-01T10:00:00"})
    _scans(bids_copy, "02", {"anat/sub-01_ses-02_T1w.nii.gz": "2024-12-01T09:00:00Z"})
    with caplog.at_level(logging.INFO, logger="monkeybiz"):
        plan = plan_processing(make_layout(bids_copy))
    (entry,) = plan.processed
    assert entry.data.t1w.name == "sub-01_ses-02_T1w.nii.gz"
    assert plan.subjects["01"].t1w == entry.data.t1w
    (note,) = [n for n in entry.data.notes if n.startswith("T1w ")]
    assert "acquired closest to the PET" in note
    assert "T1w 2024-12-01" in note and "PET 2025-06-16" in note
    assert "2024-12-01" in caplog.text
    pet = bids_copy / SES / PET_NAME
    assert entry.data.t1w_age_years(pet) == pytest.approx(197 / 365.25, abs=0.01)
    older = bids_copy / SES / "anat/sub-01_ses-01_T1w.nii.gz"
    assert entry.data.t1w_age_years(pet, older) == pytest.approx(15.45, abs=0.01)


def test_same_session_t1w_breaks_a_tie_and_times_fall_back(bids_copy):
    _add_session(bids_copy, "02", pet=True, t1w=True)
    same = "2020-05-05T10:00:00"
    _scans(bids_copy, "01", {PET_NAME: "2021-05-05T10:00:00",
                             "anat/sub-01_ses-01_T1w.nii.gz": same})
    _scans(bids_copy, "02", {"anat/sub-01_ses-02_T1w.nii.gz": same})
    layout = make_layout(bids_copy)
    # Equal gaps: the same-session T1w wins.
    assert collect_data(layout, "01", "01").t1w.name == "sub-01_ses-01_T1w.nii.gz"
    # ses-02's PET has no acq_time: the old order (same session first).
    data = collect_data(layout, "01", "02")
    assert data.t1w.name == "sub-01_ses-02_T1w.nii.gz"
    assert data.t1w_age_years(data.pet[0].path) is None


def test_subject_t1w_is_closest_to_all_sessions(bids_copy):
    """One T1w per subject: with several processed sessions, the T1w whose largest gap to
    their PET is smallest, even where one session alone would choose another."""
    _add_session(bids_copy, "02", pet=True, t1w=True)
    _scans(bids_copy, "01", {PET_NAME: "2025-01-01T10:00:00",
                             "anat/sub-01_ses-01_T1w.nii.gz": "2026-01-01T10:00:00"})
    _scans(bids_copy, "02", {"pet/sub-01_ses-02_trc-18FSYNTH_pet.nii.gz": "2020-01-01T10:00:00",
                             "anat/sub-01_ses-02_T1w.nii.gz": "2022-01-01T10:00:00"})
    plan = plan_processing(make_layout(bids_copy))
    first, second = plan.processed
    # Per session: ses-01's PET is 1 year from its own T1w, 3 from ses-02's.
    assert first.data.t1w.name == "sub-01_ses-01_T1w.nii.gz"
    assert second.data.t1w.name == "sub-01_ses-02_T1w.nii.gz"
    # Subject: ses-01's T1w is 6 years from ses-02's PET; ses-02's T1w at most 3 from both.
    assert plan.subjects["01"].t1w.name == "sub-01_ses-02_T1w.nii.gz"
    t1w = plan.subjects["01"].t1w
    assert first.data.t1w_age_years(first.data.pet[0].path, t1w) == pytest.approx(3.0, abs=0.01)


def test_acquisition_time_sources(bids_copy):
    pet = bids_copy / SES / PET_NAME
    t1w = bids_copy / SES / "anat/sub-01_ses-01_T1w.nii.gz"
    assert acquisition_time(bids_copy, pet) == (None, "not recorded")
    # sessions.tsv gives the PET's time (a session is its PET scan), never the T1w's.
    (bids_copy / "sub-01/sub-01_sessions.tsv").write_text(
        "session_id\tacq_time\tweight\nses-01\t2025-06-16T11:57:52\t5.4\n")
    time, source = acquisition_time(bids_copy, pet)
    assert (time.isoformat(), source) == ("2025-06-16T11:57:52", "sessions.tsv")
    assert acquisition_time(bids_copy, t1w) == (None, "not recorded")
    _scans(bids_copy, "01", {"anat/sub-01_ses-01_T1w.nii.gz": "n/a", PET_NAME: "2025-06-17"})
    assert acquisition_time(bids_copy, t1w)[0] is None
    assert acquisition_time(bids_copy, pet)[1] == "scans.tsv"
    assert age_years(None, time) is None
    assert age_years(time.replace(year=2016), time) == pytest.approx(9.0, abs=0.01)
    # A CT without its own acq_time takes its session's, like the PET.
    ct = bids_copy / SES / "ct/sub-01_ses-01_ct.nii.gz"
    assert acquisition_time(bids_copy, ct)[1] == "sessions.tsv"


def _add_ct_session(root: Path, ses: str) -> None:
    """A session with PET and its own CT (copies of ses-01's)."""
    _add_session(root, ses, pet=True)
    dst = root / f"sub-01/ses-{ses}/ct"
    dst.mkdir(parents=True)
    for f in (root / SES / "ct").iterdir():
        shutil.copy(f, dst / f.name.replace("ses-01", f"ses-{ses}"))


def test_anat_ct_is_the_ct_nearest_in_time_to_the_t1w(bids_copy):
    """One CT per subject for the brain-mask clip: the session CT acquired closest to the
    T1w; a CT without acq_time takes its session's; ties and unknown times go to the
    first session by label."""
    _add_ct_session(bids_copy, "02")
    _add_ct_session(bids_copy, "03")
    _scans(bids_copy, "01", {"anat/sub-01_ses-01_T1w.nii.gz": "2020-01-01T10:00:00",
                             "ct/sub-01_ses-01_ct.nii.gz": "2025-01-01T10:00:00"})
    _scans(bids_copy, "03", {"ct/sub-01_ses-03_ct.nii.gz": "2023-06-01T10:00:00"})
    (bids_copy / "sub-01/sub-01_sessions.tsv").write_text(
        "session_id\tacq_time\nses-02\t2021-01-01T10:00:00\n")  # ses-02's CT: session time
    plan = plan_processing(make_layout(bids_copy))
    anat_ct = plan.subjects["01"].anat_ct
    assert anat_ct.session == "02"
    assert anat_ct.ct.name == "sub-01_ses-02_ct.nii.gz"
    assert anat_ct.pet.name == "sub-01_ses-02_trc-18FSYNTH_pet.nii.gz"
    assert anat_ct.gap_years == pytest.approx(1.0, abs=0.01)
    assert anat_ct.n_candidates == 3 and "closest to the T1w" in anat_ct.reason
    qc = anat_ct.to_qc()
    assert qc["ct_session"] == "02" and qc["ct_t1w_gap_years"] == pytest.approx(1.0, abs=0.01)
    assert qc["ct_acq_time"] == "2021-01-01T10:00:00"
    # --anat-only: PET sessions are skipped, the CT is still chosen
    plan = plan_processing(make_layout(bids_copy), anat_only=True)
    assert plan.subjects["01"].outcome == "anat_only"
    assert plan.subjects["01"].anat_ct.session == "02"
    # --session-label: only the selected sessions are candidates
    plan = plan_processing(make_layout(bids_copy), session_labels=["01", "03"])
    assert plan.subjects["01"].anat_ct.session == "03"


def test_subject_level_t1w_takes_its_time_from_the_sidecar(bids_copy):
    """A T1w at subject level (``sub-01/anat``, no session, no scans.tsv row): its
    acquisition time comes from its JSON sidecar, for the CT choice (with its own reason)
    and for the T1w age at the PET."""
    anat = bids_copy / "sub-01/anat"
    anat.mkdir()
    shutil.move(bids_copy / SES / "anat/sub-01_ses-01_T1w.nii.gz", anat / "sub-01_T1w.nii.gz")
    shutil.rmtree(bids_copy / SES / "anat")
    sidecar = {"Modality": "MR", "AcquisitionDateTime": "2021-01-01T10:54:34.545000"}
    (anat / "sub-01_T1w.json").write_text(json.dumps(sidecar))
    _add_ct_session(bids_copy, "02")
    _scans(bids_copy, "01", {PET_NAME: "2025-01-01T10:00:00",
                             "ct/sub-01_ses-01_ct.nii.gz": "2025-01-01T10:00:00"})
    _scans(bids_copy, "02", {"pet/sub-01_ses-02_trc-18FSYNTH_pet.nii.gz": "2022-01-01T10:00:00",
                             "ct/sub-01_ses-02_ct.nii.gz": "2022-01-01T10:00:00"})
    t1w = anat / "sub-01_T1w.nii.gz"
    time, source = acquisition_time(bids_copy, t1w)
    assert (time.isoformat(), source) == ("2021-01-01T10:54:34.545000", "sidecar")
    plan = plan_processing(make_layout(bids_copy))
    sub = plan.subjects["01"]
    assert sub.t1w == t1w
    anat_ct = sub.anat_ct
    assert anat_ct.session == "02" and anat_ct.n_candidates == 2
    assert "acquired closest to the T1w of 2 sessions with a CT" in anat_ct.reason
    assert "from its JSON sidecar" in anat_ct.reason and "no acq_time" not in anat_ct.reason
    qc = anat_ct.to_qc()
    assert qc["t1w_acq_time_source"] == "sidecar"
    assert qc["ct_t1w_gap_years"] == pytest.approx(1.0, abs=0.01)
    first = next(e for e in plan.processed if e.session == "01")
    pet = bids_copy / SES / PET_NAME
    assert first.data.t1w_age_years(pet, t1w) == pytest.approx(4.0, abs=0.01)
    # AcquisitionDate with AcquisitionTime when there is no AcquisitionDateTime; a
    # scans.tsv row, when there is one, wins over the sidecar
    sidecar = {"AcquisitionDate": "2020-06-01", "AcquisitionTime": "09:30:00"}
    (anat / "sub-01_T1w.json").write_text(json.dumps(sidecar))
    assert acquisition_time(bids_copy, t1w)[0].isoformat() == "2020-06-01T09:30:00"
    (bids_copy / "sub-01/sub-01_scans.tsv").write_text(
        "filename\tacq_time\nanat/sub-01_T1w.nii.gz\t2019-01-01T08:00:00\n")
    assert acquisition_time(bids_copy, t1w) == (acquisition_time(bids_copy, t1w)[0], "scans.tsv")
    assert acquisition_time(bids_copy, t1w)[0].year == 2019
    # no time in the sidecar: not recorded (the PET's sessions.tsv is never used for it)
    (bids_copy / "sub-01/sub-01_scans.tsv").unlink()
    (anat / "sub-01_T1w.json").write_text(json.dumps({"Modality": "MR"}))
    assert acquisition_time(bids_copy, t1w) == (None, "not recorded")


def test_anat_ct_without_times_or_ct(bids_copy):
    _add_ct_session(bids_copy, "02")
    layout = make_layout(bids_copy)
    plan = plan_processing(layout)
    anat_ct = plan.subjects["01"].anat_ct
    assert anat_ct.session == "01" and anat_ct.gap_years is None  # first by session
    assert "no acq_time" in anat_ct.reason
    entries = [e for e in plan.entries if e.subject == "01"]
    assert choose_anat_ct(bids_copy, entries, None) is None  # no T1w
    # an unreadable CT is not a candidate (it would stop the whole anatomy)
    (bids_copy / SES / "ct/sub-01_ses-01_ct.nii.gz").write_bytes(b"not a NIfTI image")
    plan = plan_processing(make_layout(bids_copy))
    assert plan.subjects["01"].anat_ct.session == "02"
    assert any("cannot be read" in n for e in plan.entries for n in e.data.notes)
    shutil.rmtree(bids_copy / SES / "ct")
    shutil.rmtree(bids_copy / "sub-01/ses-02/ct")
    plan = plan_processing(make_layout(bids_copy))
    assert plan.subjects["01"].anat_ct is None


def test_anat_ct_of_a_subject_without_pet(bids_copy):
    """A subject with a T1w and a CT but no PET anywhere gets the CT for its clip."""
    shutil.rmtree(bids_copy / "sub-01/ses-01/pet")
    plan = plan_processing(make_layout(bids_copy))
    sub = plan.subjects["01"]
    assert sub.outcome == "anat_only"
    assert sub.anat_ct is not None and sub.anat_ct.pet is None
    assert sub.anat_ct.ct.name == "sub-01_ses-01_ct.nii.gz"
    assert "no PET series" in sub.anat_ct.reason
    assert sub.anat_ct.to_qc()["ct_choice"] == sub.anat_ct.reason


def test_anat_ct_without_pet_ranks_several_cts_and_finds_a_subject_level_ct(bids_copy):
    """Rule 2 ranks CT-only sessions like rule 1; a subject-level ct/ is a candidate."""
    shutil.rmtree(bids_copy / SES / "pet")
    dst = bids_copy / "sub-01/ses-02/ct"
    dst.mkdir(parents=True)
    for f in (bids_copy / SES / "ct").iterdir():
        shutil.copy(f, dst / f.name.replace("ses-01", "ses-02"))
    plan = plan_processing(make_layout(bids_copy))
    anat_ct = plan.subjects["01"].anat_ct
    assert anat_ct.pet is None and anat_ct.n_candidates == 2
    assert anat_ct.reason.startswith("the subject has no PET series; CT used on its own; ")
    # only a subject-level CT
    shutil.rmtree(dst.parent)
    shutil.move(bids_copy / SES / "ct", bids_copy / "sub-01/ct")
    plan = plan_processing(make_layout(bids_copy))
    anat_ct = plan.subjects["01"].anat_ct
    assert anat_ct.session == "" and anat_ct.ct.parent == bids_copy / "sub-01/ct"
    assert anat_ct.reason == "the subject has no PET series; CT used on its own"


def test_subject_level_ct_without_pet_skips_empty_files_and_notes_several(bids_copy):
    """The subject-level ct/ folder follows the session rules: an empty file is no CT
    (with a note) and the next one is tried; several files give a note, first by name."""
    shutil.rmtree(bids_copy / SES / "pet")
    level = bids_copy / "sub-01/ct"
    level.mkdir()
    shutil.move(bids_copy / SES / "ct/sub-01_ses-01_ct.nii.gz", level / "sub-01_b_ct.nii.gz")
    shutil.rmtree(bids_copy / SES / "ct")
    (level / "sub-01_a_ct.nii.gz").write_bytes(b"")
    plan = plan_processing(make_layout(bids_copy))
    anat_ct = plan.subjects["01"].anat_ct
    assert anat_ct.ct == level / "sub-01_b_ct.nii.gz" and anat_ct.session == ""
    notes = [n for e in plan.entries for n in e.data.notes]
    assert any("sub-01_a_ct.nii.gz is empty (zero bytes)" in n for n in notes)
    shutil.copy(level / "sub-01_b_ct.nii.gz", level / "sub-01_a_ct.nii.gz")
    plan = plan_processing(make_layout(bids_copy))
    assert plan.subjects["01"].anat_ct.ct == level / "sub-01_a_ct.nii.gz"
    notes = [n for e in plan.entries for n in e.data.notes]
    assert any("several CT files in sub-01; using sub-01_a_ct.nii.gz" in n for n in notes)


def test_anat_ct_of_a_subject_without_sessions_or_pet(bids_copy):
    """A dataset without sessions: the CT in sub-<label>/ct/ is chosen, session ""."""
    sub = bids_copy / "sub-01"
    for datatype in ("anat", "ct"):
        shutil.move(sub / "ses-01" / datatype, sub / datatype)
        for f in (sub / datatype).iterdir():
            f.rename(f.with_name(f.name.replace("_ses-01", "")))
    for other in sub.iterdir():
        if other.name.startswith("ses-") or other.name.endswith("_scans.tsv"):
            shutil.rmtree(other) if other.is_dir() else other.unlink()
    plan = plan_processing(make_layout(bids_copy))
    plan_sub = plan.subjects["01"]
    assert plan_sub.outcome == "anat_only" and plan_sub.has_pet is False
    assert plan_sub.anat_ct.session == "" and plan_sub.anat_ct.ct == sub / "ct/sub-01_ct.nii.gz"
    assert plan_sub.anat_ct.reason == "the subject has no PET series; CT used on its own"


def test_zero_byte_only_ct_of_a_subject_without_sessions_is_noted_once(bids_copy):
    sub = bids_copy / "sub-01"
    for datatype in ("anat", "ct"):
        shutil.move(sub / "ses-01" / datatype, sub / datatype)
        for f in (sub / datatype).iterdir():
            f.rename(f.with_name(f.name.replace("_ses-01", "")))
    for other in sub.iterdir():
        if other.name.startswith("ses-") or other.name.endswith("_scans.tsv"):
            shutil.rmtree(other) if other.is_dir() else other.unlink()
    (sub / "ct/sub-01_ct.nii.gz").write_bytes(b"")
    plan = plan_processing(make_layout(bids_copy))
    assert plan.subjects["01"].anat_ct is None
    notes = [n for e in plan.entries for n in e.data.notes if "empty" in n]
    assert len(notes) == 1, notes


def test_has_pet_ignores_a_pet_filter(bids_copy):
    """A filter file excluding the PET does not change what the anatomy does."""
    plan = plan_processing(make_layout(bids_copy), bids_filters={"pet": {"tracer": "other"}},
                           anat_only=True)
    sub = plan.subjects["01"]
    assert sub.outcome == "anat_only" and sub.has_pet is True


def test_ct_only_session_is_not_used_when_the_subject_has_pet(bids_copy):
    """--anat-only on a CT-only session: no clip while the subject has PET elsewhere."""
    _add_session(bids_copy, "02", pet=True)  # ses-02: PET, no CT
    shutil.rmtree(bids_copy / "sub-01/ses-02/ct", ignore_errors=True)
    shutil.rmtree(bids_copy / "sub-01/ses-01/pet")  # ses-01: CT, no PET
    plan = plan_processing(make_layout(bids_copy), session_labels=["01"], anat_only=True)
    assert plan.subjects["01"].outcome == "anat_only"
    assert plan.subjects["01"].anat_ct is None


def test_anat_ct_without_sidecar(bids_copy):
    shutil.rmtree(bids_copy / "sub-01/ses-01/pet")
    (bids_copy / SES / "ct/sub-01_ses-01_ct.json").unlink()
    plan = plan_processing(make_layout(bids_copy))
    assert plan.subjects["01"].anat_ct.ct_acq_time is None


def test_session_without_pet_is_skipped(bids_copy):
    _add_session(bids_copy, "02", t1w=True)
    plan = plan_processing(make_layout(bids_copy))
    assert [(e.session, e.action, e.reason) for e in plan.entries] == [
        ("01", "process", ""),
        ("02", "skip", SKIP_NO_PET),
    ]
    assert plan.processing_groups() == ["sub-01_ses-01"]


def test_labels_filter_and_unknown_participant(synthetic_bids):
    layout = make_layout(synthetic_bids)
    assert len(plan_processing(layout, ["sub-01"], ["ses-01"]).processed) == 1
    assert plan_processing(layout, ["01"], ["02"]).entries == []
    with pytest.raises(ValueError, match="not found"):
        plan_processing(layout, ["99"])


def test_bids_filters_restrict_pet(synthetic_bids):
    layout = make_layout(synthetic_bids)
    data = collect_data(layout, "01", bids_filters={"pet": {"tracer": "other"}})
    assert data.pet == []


def test_derivative_description(synthetic_bids, tmp_path):
    cfg = load_config("cynomolgus").with_overrides(
        **{"settings.hmc.fwhm_mm": 4.0}
    )
    links = {"raw": synthetic_bids, "templateflow": Path("/tf")}
    write_derivative_description(synthetic_bids, tmp_path, cfg, links)
    desc = json.loads((tmp_path / "dataset_description.json").read_text())
    assert desc["DatasetType"] == "derivative"
    assert desc["BIDSVersion"]
    assert desc["GeneratedBy"][0]["Name"] == "monkeybiz"
    assert desc["GeneratedBy"][0]["CodeURL"] == "https://github.com/mathesong/monkeybiz"
    assert desc["GeneratedBy"][0]["Version"]
    assert desc["Species"] == "Macaca fascicularis"
    assert desc["Template"] == {
        "id": "NMT31Sym",
        "revision": cfg.species.template.revision,
    }
    assert [f["layer"] for f in desc["ConfigFiles"]] == ["species", "settings"]
    assert desc["ConfigFiles"][0]["name"] == "cynomolgus"
    assert desc["ConfigFiles"][1]["sha256"] == cfg.settings_sha256
    assert all(len(f["sha256"]) == 64 for f in desc["ConfigFiles"])
    assert desc["ConfigOverrides"] == {"settings.hmc.fwhm_mm": 4.0}
    assert desc["DatasetLinks"]["templateflow"] == "https://github.com/templateflow/templateflow"


def test_derivative_description_of_several_species(synthetic_bids, tmp_path):
    """Under --species auto the run's subjects may differ in species: every species
    is listed, and a later job's species is added to the description, not substituted."""
    run = load_config()
    cyno, rhesus = run.with_species("cynomolgus"), run.with_species("rhesus")
    write_derivative_description(synthetic_bids, tmp_path, run, subject_cfgs=[cyno, rhesus])
    desc = json.loads((tmp_path / "dataset_description.json").read_text())
    assert desc["Species"] == ["Macaca fascicularis", "Macaca mulatta"]
    assert desc["Template"]["id"] == "NMT31Sym"  # one template for both
    assert [(f["layer"], f.get("name")) for f in desc["ConfigFiles"]] == [
        ("species", "cynomolgus"), ("species", "rhesus"), ("settings", None)]  # fmt: skip
    out = tmp_path / "one"
    out.mkdir()
    write_derivative_description(synthetic_bids, out, run, subject_cfgs=[cyno])
    assert json.loads((out / "dataset_description.json").read_text())["Species"] == (
        "Macaca fascicularis"
    )
    write_derivative_description(synthetic_bids, out, run, subject_cfgs=[rhesus])
    assert json.loads((out / "dataset_description.json").read_text())["Species"] == [
        "Macaca fascicularis", "Macaca mulatta"]  # fmt: skip


def test_derivative_description_keeps_the_template_of_a_run_without_species(synthetic_bids,
                                                                            tmp_path):
    """A run with no subject of known species (the first write of a surrogate-only run
    under --species auto) keeps the existing description's Template; the donor pool reads
    it to admit this study's subjects."""
    run = load_config()  # --species auto: no species yet
    cyno = run.with_species("cynomolgus")
    write_derivative_description(synthetic_bids, tmp_path, run, subject_cfgs=[cyno])
    first = json.loads((tmp_path / "dataset_description.json").read_text())["Template"]
    assert first["id"] == "NMT31Sym"
    write_derivative_description(synthetic_bids, tmp_path, run, subject_cfgs=[])
    desc = json.loads((tmp_path / "dataset_description.json").read_text())
    assert desc["Template"] == first
    assert desc["Species"] == "Macaca fascicularis"


def _species_plan(bids: Path, species: str = "auto"):
    from monkeybiz.utils.bids import assign_species

    plan = plan_processing(make_layout(bids))
    assign_species(plan, bids, species)
    return plan


def test_species_is_read_from_participants_tsv(synthetic_bids):
    plan = _species_plan(synthetic_bids)
    sub = plan.subjects["01"]
    assert (sub.outcome, sub.species) == ("process", "cynomolgus")
    assert sub.species_source == "participants.tsv species 'macaca fascicularis'"
    forced = _species_plan(synthetic_bids, "rhesus").subjects["01"]
    assert (forced.species, forced.species_source) == ("rhesus", "--species rhesus")


@pytest.mark.parametrize("value, what", [
    ("Callithrix jacchus", "species 'Callithrix jacchus' in participants.tsv is not a known"),
    ("n/a", "no species in participants.tsv"),
    (None, "no species in participants.tsv"),
])  # fmt: skip
def test_unknown_species_skips_the_subject(synthetic_bids, tmp_path, value, what, caplog):
    """A participant of unknown species is skipped with a reason naming the accepted
    names and --species, like a subject without a T1w; the run is not an error."""
    import shutil

    synthetic_bids = Path(shutil.copytree(synthetic_bids, tmp_path / "bids"))
    tsv = synthetic_bids / "participants.tsv"
    lines = tsv.read_text().splitlines()
    if value is None:  # no species column at all
        rows = [line.split("\t") for line in lines]
        lines = ["\t".join(r[:1] + r[2:]) for r in rows]
    else:
        lines[1] = lines[1].replace("macaca fascicularis", value)
    tsv.write_text("\n".join(lines) + "\n")
    with caplog.at_level("WARNING"):
        plan = _species_plan(synthetic_bids)
    sub = plan.subjects["01"]
    assert sub.outcome == "skip" and sub.species is None
    assert sub.reason.startswith(what)
    assert "accepted: Macaca fascicularis, Macaca mulatta" in sub.reason
    assert "--species" in sub.reason
    assert not plan.processed and not plan.with_anatomy
    assert all(e.action == "skip" and e.reason == sub.reason for e in plan.entries)
    assert f"Skipping sub-01: {sub.reason}" in caplog.text
    # --species forces one and needs no participants.tsv entry
    assert _species_plan(synthetic_bids, "cynomolgus").subjects["01"].outcome == "process"


# --- surrogate T1w planning ------------------------------------------------------------


def _record() -> dict:
    return example_record()


def _save_surrogate(out: Path, subject: str, record: dict) -> Path:
    """A saved surrogate whose image is a small synthetic T1w."""
    import nibabel as nib
    import numpy as np

    src = out.parent / "surrogate_source_T1w.nii.gz"
    if not src.exists():
        src.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(np.ones((4, 4, 4), dtype=np.float32), np.eye(4)), src)
    return save_surrogate(out, subject, record, src)


def test_no_t1w_with_ct_is_pending_when_enabled(bids_copy, tmp_path):
    shutil.rmtree(bids_copy / SES / "anat")
    plan = plan_processing(make_layout(bids_copy), output_dir=tmp_path / "out", surrogate=True)
    (sub,) = plan.surrogate_pending
    assert sub.outcome == "surrogate" and sub.anat_ct.ct.name == "sub-01_ses-01_ct.nii.gz"
    assert [e.action for e in plan.entries] == ["surrogate"] and plan.processed == []
    assert plan.with_anatomy == [] and plan.skipped == []
    assert sub.reason == SURROGATE_PENDING and plan.entries[0].reason == SURROGATE_PENDING
    assert sub.anat_ct.reason == "the only session with a CT and PET (surrogate anchor)"
    assert sub.anat_ct.t1w_time_source == "not applicable (surrogate)"
    # named with --surrogate-subjects
    plan = plan_processing(make_layout(bids_copy), output_dir=tmp_path / "out",
                           surrogate=frozenset({"01"}))
    assert [s.subject for s in plan.surrogate_pending] == ["01"]


def test_no_t1w_is_skipped_when_off_or_not_named(bids_copy, tmp_path):
    shutil.rmtree(bids_copy / SES / "anat")
    for flag in (False, frozenset({"99"})):
        plan = plan_processing(make_layout(bids_copy), output_dir=tmp_path, surrogate=flag)
        assert [(e.action, e.reason) for e in plan.entries] == [("skip", SKIP_NO_T1W)]


def test_no_ct_and_ct_unavailable_reasons(bids_copy, tmp_path):
    shutil.rmtree(bids_copy / SES / "anat")
    plan = plan_processing(make_layout(bids_copy), output_dir=tmp_path, surrogate=True,
                           ct_available=False)
    assert [(e.action, e.reason) for e in plan.entries] == [("skip", SKIP_SURROGATE_NO_CT_USE)]
    assert plan.subjects["01"].outcome == "skip"
    assert plan.subjects["01"].reason == SKIP_SURROGATE_NO_CT_USE
    shutil.rmtree(bids_copy / SES / "ct")
    plan = plan_processing(make_layout(bids_copy), output_dir=tmp_path, surrogate=True)
    assert [(e.action, e.reason) for e in plan.entries] == [("skip", SKIP_NO_T1W_NO_CT)]
    assert plan.subjects["01"].reason == SKIP_NO_T1W_NO_CT


def test_saved_surrogate_is_used_without_flag(bids_copy, tmp_path):
    shutil.rmtree(bids_copy / SES / "anat")
    record = _record()
    _save_surrogate(tmp_path / "out", "01", record)
    plan = plan_processing(make_layout(bids_copy), output_dir=tmp_path / "out")
    (sub,) = plan.with_anatomy
    assert sub.t1w == surrogate_t1w_path(tmp_path / "out", "01") and sub.surrogate == record
    assert plan.processed[0].data.t1w == sub.t1w and sub.anat_ct is not None
    assert sub.anat_ct.ct == bids_copy / SES / "ct/sub-01_ses-01_ct.nii.gz"
    assert sub.anat_ct.pet.name == "sub-01_ses-01_trc-18FSYNTH_pet.nii.gz"
    assert any("saved surrogate sub-01_T1w.nii.gz (donor sub-07 of /study)" in n
               for n in plan.processed[0].data.notes)
    assert sub.log_warnings == []


def test_saved_surrogate_with_missing_anchor_ct_is_skipped(bids_copy, tmp_path):
    shutil.rmtree(bids_copy / SES / "anat")
    shutil.rmtree(bids_copy / SES / "ct")
    _save_surrogate(tmp_path / "out", "01", _record())
    plan = plan_processing(make_layout(bids_copy), output_dir=tmp_path / "out", surrogate=True)
    sub = plan.subjects["01"]
    assert sub.outcome == "skip" and plan.processed == []
    assert ("anchor CT bids:raw:sub-01/ses-01/ct/sub-01_ses-01_ct.nii.gz is missing, "
            "empty or unreadable, or its session has no PET series") in sub.reason
    assert str(surrogate_t1w_path(tmp_path / "out", "01")) in sub.reason
    assert [e.reason for e in plan.entries] == [sub.reason]
    assert anchor_from_record(bids_copy, _record()) is None


def test_raw_t1w_wins_over_saved_surrogate(bids_copy, tmp_path):
    _save_surrogate(tmp_path / "out", "01", _record())
    (sub,) = plan_processing(make_layout(bids_copy), output_dir=tmp_path / "out").with_anatomy
    assert sub.t1w.parent.name == "anat" and "sourcedata" not in sub.t1w.parts
    assert [w["stage"] for w in sub.log_warnings] == [SURROGATE_STAGE]
    path = surrogate_t1w_path(tmp_path / "out", "01")
    assert sub.log_warnings[0]["message"] == (
        f"a saved surrogate T1w {path} is ignored: the subject has a raw T1w "
        "(sub-01_ses-01_T1w.nii.gz); delete it to silence this warning")
    assert sub.surrogate is None


def test_surrogate_without_sidecar_is_not_used(bids_copy, tmp_path, caplog):
    shutil.rmtree(bids_copy / SES / "anat")
    _save_surrogate(tmp_path / "out", "01", _record())
    surrogate_sidecar_path(tmp_path / "out", "01").unlink()
    plan = plan_processing(make_layout(bids_copy), output_dir=tmp_path / "out", surrogate=True)
    (sub,) = plan.surrogate_pending
    assert sub.surrogate is None and "are incomplete" in caplog.text
    plan = plan_processing(make_layout(bids_copy), output_dir=tmp_path / "out")  # flag off
    assert [e.reason for e in plan.entries] == [SKIP_NO_T1W]


def test_load_surrogate_needs_image_and_parsable_sidecar(tmp_path):
    out = tmp_path / "out"
    assert load_surrogate(out, "01") is None
    _save_surrogate(out, "01", _record())
    assert load_surrogate(out, "01") == _record()
    sidecar = surrogate_sidecar_path(out, "01")
    assert sidecar == surrogate_t1w_path(out, "01").with_name("sub-01_T1w.json")
    assert surrogate_t1w_path(out, "01") == out / "sourcedata/sub-01/anat/sub-01_T1w.nii.gz"
    sidecar.write_text("{not json")
    assert load_surrogate(out, "01") is None
    sidecar.write_text(json.dumps({"Other": 1}))
    assert load_surrogate(out, "01") is None
    for donor in ("sub-07", {"Subject": "sub-07"}):  # hand-edited: not a usable record
        sidecar.write_text(json.dumps({"SurrogateAnatomy": {**_record(), "Donor": donor}}))
        assert load_surrogate(out, "01") is None
    # Scale, Bridge and Transform name the surrogate in its counted warning
    for key, value in (("Scale", None), ("Scale", "0.9"), ("Bridge", None),
                       ("Transform", 3)):  # fmt: skip
        record = {**_record(), key: value}
        if value is None:
            del record[key]
        sidecar.write_text(json.dumps({"SurrogateAnatomy": record}))
        assert load_surrogate(out, "01") is None, (key, value)
    _save_surrogate(out, "01", _record())
    surrogate_t1w_path(out, "01").unlink()
    assert load_surrogate(out, "01") is None


def test_anchor_ct_is_earliest_across_sessions(bids_copy):
    _add_ct_session(bids_copy, "02")
    anchor = choose_anchor_ct(bids_copy, "01")  # no times: first by session label
    assert anchor.session == "01" and anchor.n_candidates == 2
    assert anchor.reason == ("first by session of 2 sessions with a CT and PET "
                             "(no acq_time; surrogate anchor)")
    _scans(bids_copy, "01", {"ct/sub-01_ses-01_ct.nii.gz": "2025-01-01T10:00:00"})
    _scans(bids_copy, "02", {"ct/sub-01_ses-02_ct.nii.gz": "2022-01-01T10:00:00"})
    anchor = choose_anchor_ct(bids_copy, "01")
    assert anchor.session == "02" and anchor.ct.name == "sub-01_ses-02_ct.nii.gz"
    assert anchor.pet.name == "sub-01_ses-02_trc-18FSYNTH_pet.nii.gz"
    assert anchor.ct_acq_time.year == 2022 and anchor.t1w_acq_time is None
    assert anchor.reason == "acquired earliest of 2 sessions with a CT and PET (surrogate anchor)"
    # a zero-byte CT is not a candidate
    (bids_copy / "sub-01/ses-02/ct/sub-01_ses-02_ct.nii.gz").write_bytes(b"")
    anchor = choose_anchor_ct(bids_copy, "01")
    assert anchor.session == "01" and anchor.n_candidates == 1
    assert anchor.reason == "the only session with a CT and PET (surrogate anchor)"
    # neither is an unreadable one, nor a CT whose session has no PET
    (bids_copy / SES / "ct/sub-01_ses-01_ct.nii.gz").write_bytes(b"not a NIfTI image")
    assert choose_anchor_ct(bids_copy, "01") is None


def test_anchor_ct_needs_a_pet_in_its_session(bids_copy):
    shutil.rmtree(bids_copy / SES / "pet")
    assert choose_anchor_ct(bids_copy, "01") is None


def test_anchor_ct_ignores_session_label(bids_copy, tmp_path):
    # ses-02 with PET but no CT; --session-label 02 still anchors on ses-01's CT
    shutil.rmtree(bids_copy / SES / "anat")
    _add_session(bids_copy, "02", pet=True)
    plan = plan_processing(make_layout(bids_copy), session_labels=["02"],
                           output_dir=tmp_path, surrogate=True)
    assert plan.surrogate_pending[0].anat_ct.session == "01"
    assert [(e.session, e.action) for e in plan.entries] == [("02", "surrogate")]


def test_acquisition_time_outside_root_is_not_recorded(bids_copy, tmp_path):
    assert acquisition_time(bids_copy, tmp_path / "sub-01_T1w.nii.gz") == (None, "not recorded")


def test_anat_only_subject_has_no_session_skip_warning(bids_copy, caplog):
    """No PET anywhere: the PET-less session is no skip, no warning, not in skipped."""
    shutil.rmtree(bids_copy / "sub-01/ses-01/pet")
    with caplog.at_level(logging.INFO):
        plan = plan_processing(make_layout(bids_copy))
    assert plan.subjects["01"].outcome == "anat_only"
    assert plan.skipped == []
    assert not [r for r in caplog.records
                if r.levelno >= logging.WARNING and "Skipping" in r.getMessage()]  # fmt: skip


def test_partly_pet_subject_keeps_the_skip_for_the_pet_less_session(bids_copy, caplog):
    _add_session(bids_copy, "02", t1w=True)
    with caplog.at_level(logging.INFO):
        plan = plan_processing(make_layout(bids_copy))
    assert [e.session for e in plan.skipped] == ["02"]
    assert any(r.levelno == logging.WARNING and "ses-02" in r.getMessage()
               for r in caplog.records)  # fmt: skip
