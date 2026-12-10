"""The surrogate donor pool (``monkeybiz/utils/surrogate_pool.py``).

The current study is the synthetic dataset with a fake output folder holding ``sub-01``
anatomical derivatives (real images, so nibabel loads them); the other study is the
synthetic dataset relabelled ``sub-07`` (the same T1w image under another label) from
``tests/test_anat_reuse.py``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from monkeybiz import __version__
from monkeybiz.conf import load_config
from monkeybiz.utils.anat_reuse import load_source_study
from monkeybiz.utils.surrogate_pool import (
    current_study,
    donor_pool,
    donors_for,
    find_donor_ct,
)
from tests.test_anat_reuse import CFG, make_source_study

RAW_T1W = "sub-01/ses-01/anat/sub-01_ses-01_T1w.nii.gz"


def _readable(root: Path, label: str = "07") -> Path:
    """Replace the placeholder preprocessed T1w and brain mask by real images."""
    t1w = root / f"sub-{label}" / "ses-01" / "anat" / f"sub-{label}_ses-01_T1w.nii.gz"
    anat = root / "derivatives" / "monkeybiz" / f"sub-{label}" / "anat"
    for name in ("desc-preproc_T1w.nii.gz", "desc-brain_mask.nii.gz"):
        shutil.copy2(t1w, anat / f"sub-{label}_{name}")
    return root


def _fake_output(synthetic_bids: Path, out: Path) -> Path:
    """A current-study output with readable ``sub-01`` anatomical derivatives."""
    anat = out / "sub-01" / "anat"
    anat.mkdir(parents=True)
    for name in ("desc-preproc_T1w", "desc-brain_mask", "desc-template_mask"):
        shutil.copy2(synthetic_bids / RAW_T1W, anat / f"sub-01_{name}.nii.gz")
    (anat / "sub-01_desc-preproc_T1w.json").write_text(
        json.dumps({"Sources": [f"bids:raw:{RAW_T1W}"]})
    )
    tpl = CFG.species.template
    (out / "dataset_description.json").write_text(
        json.dumps(
            {
                "Name": "monkeybiz",
                "DatasetType": "derivative",
                "GeneratedBy": [{"Name": "monkeybiz", "Version": __version__}],
                "Template": {"id": tpl.id, "revision": tpl.revision},
                "AnatomicalSources": {"sub-01": {"Species": CFG.species.species_latin}},
            }
        )
    )
    return out


def test_current_study_reads_the_output_description(synthetic_bids, tmp_path):
    out = _fake_output(synthetic_bids, tmp_path / "out")
    study = current_study(synthetic_bids, out)
    assert (study.root, study.derivatives, study.version, study.link) == (
        synthetic_bids,
        out,
        __version__,
        "",
    )
    assert "AnatomicalSources" in study.description
    assert current_study(synthetic_bids, tmp_path / "none").description == {}


def test_pool_keeps_every_copy_and_donors_for_deduplicates_current_study_first(
    synthetic_bids, tmp_path
):
    study = _readable(make_source_study(synthetic_bids, tmp_path / "study"))  # same T1w as sub-01
    out = _fake_output(synthetic_bids, tmp_path / "out")
    pool, _ = donor_pool(synthetic_bids, out, [study], selected={"01"}, work_dir=tmp_path,
                         write_cache=False)  # fmt: skip
    assert [(d.study.root, d.subject) for d in pool] == [
        (synthetic_bids, "01"),
        (study, "07"),
    ]
    assert pool[0].checksum == pool[1].checksum
    donors, notes = donors_for(pool, CFG)
    assert [(d.study.root, d.subject) for d in donors] == [(synthetic_bids, "01")]
    assert any("deduplicated" in n and "same T1w as" in n for n in notes)
    assert donors[0].uri(donors[0].t1w_preproc).startswith("bids::sub-01/anat/")


def test_donors_for_keeps_a_compatible_second_copy_when_the_first_is_refused(
    synthetic_bids, tmp_path
):
    first = _readable(make_source_study(synthetic_bids, tmp_path / "first", "07"), "07")
    second = _readable(make_source_study(synthetic_bids, tmp_path / "second", "08"), "08")
    desc_file = first / "derivatives" / "monkeybiz" / "dataset_description.json"
    desc = json.loads(desc_file.read_text())
    desc["Species"] = "Macaca mulatta"
    desc_file.write_text(json.dumps(desc))
    pool, _ = donor_pool(synthetic_bids, tmp_path / "empty_out", [first, second], selected=set(),
                         work_dir=tmp_path, write_cache=False)  # fmt: skip
    assert [d.subject for d in pool] == ["07", "08"]
    donors, notes = donors_for(pool, CFG)
    assert [(d.study.root, d.subject) for d in donors] == [(second, "08")]
    assert any("sub-07" in n and "Macaca mulatta" in n and "not a donor" in n for n in notes)
    assert not any("deduplicated" in n for n in notes)


def test_pool_takes_the_other_study_when_the_current_one_has_no_derivatives(
    synthetic_bids, tmp_path
):
    study = _readable(make_source_study(synthetic_bids, tmp_path / "study"))
    pool, notes = donor_pool(synthetic_bids, tmp_path / "empty_out", [study], selected=set(),
                             work_dir=tmp_path, write_cache=False)  # fmt: skip
    assert [d.subject for d in pool] == ["07"]
    donor = pool[0]
    assert donor.study.link.startswith("anat")
    assert donor.uri(donor.brain_mask) == (
        f"bids:{donor.study.link}:sub-07/anat/sub-07_desc-brain_mask.nii.gz"
    )
    identity = donor.identity()
    assert identity == {
        "StudyPath": str(donor.study.root),
        "DerivativesPath": str(donor.study.derivatives),
        "Subject": "sub-07",
        "RawT1w": "sub-07/ses-01/anat/sub-07_ses-01_T1w.nii.gz",
        "SourceT1wChecksum": donor.checksum,
        "MonkeybizVersion": __version__,
    }
    assert not any("deduplicated" in n for n in notes)


def test_unreadable_donor_is_left_out_with_a_note(synthetic_bids, tmp_path):
    study = make_source_study(synthetic_bids, tmp_path / "study")  # placeholder bytes
    pool, notes = donor_pool(synthetic_bids, tmp_path / "empty_out", [study], selected=set(),
                             work_dir=tmp_path, write_cache=False)  # fmt: skip
    assert pool == [] and any("sub-07" in n and "cannot be read" in n for n in notes)


def test_surrogate_derivatives_are_never_donors(synthetic_bids, tmp_path):
    study = _readable(make_source_study(synthetic_bids, tmp_path / "study"))
    sidecar = (study / "derivatives" / "monkeybiz" / "sub-07" / "anat"
               / "sub-07_desc-preproc_T1w.json")  # fmt: skip
    meta = json.loads(sidecar.read_text())
    meta["SurrogateAnatomy"] = {"Surrogate": True}
    sidecar.write_text(json.dumps(meta))
    pool, notes = donor_pool(synthetic_bids, tmp_path / "empty_out", [study], selected=set(),
                             work_dir=tmp_path, write_cache=False)  # fmt: skip
    assert pool == []
    assert any("sub-07" in n and "is a surrogate" in n for n in notes)


def test_unselected_current_subject_without_derivatives_is_noted(synthetic_bids, tmp_path):
    out = tmp_path / "empty_out"
    pool, notes = donor_pool(synthetic_bids, out, [], selected=set(), work_dir=tmp_path,
                             write_cache=False)  # fmt: skip
    assert pool == []
    assert f"sub-01: no anatomical derivatives in {out} (not selected in this run)" in notes
    _, notes = donor_pool(synthetic_bids, out, [], selected={"01"}, work_dir=tmp_path,
                          write_cache=False)  # fmt: skip
    assert any("(its run did not produce them)" in n for n in notes)


def test_qc_warned_donor_is_refused_unless_forced(synthetic_bids, tmp_path):
    study = _readable(make_source_study(synthetic_bids, tmp_path / "study"))
    warn = next((study / "derivatives" / "monkeybiz" / "sub-07" / "log").glob("*/warnings"))
    (warn / "anat_wf.anat_preproc_wf.json").write_text(
        json.dumps([{"stage": "brain_extraction", "message": "the mask leaks"}])
    )
    kw = {"selected": set(), "work_dir": tmp_path, "write_cache": False}
    pool, notes = donor_pool(synthetic_bids, tmp_path / "empty_out", [study], **kw)
    assert pool == [] and any("the mask leaks" in n for n in notes)
    pool, _ = donor_pool(synthetic_bids, tmp_path / "empty_out", [study], force=True, **kw)
    assert [d.subject for d in pool] == ["07"]


def test_ct_rescued_donor_is_admitted_and_a_failed_one_refused(synthetic_bids, tmp_path):
    from monkeybiz.workflows.anat.brainmask import BRAIN_EXTRACTION_FAILED, CT_RESCUE_WARNING

    study = _readable(make_source_study(synthetic_bids, tmp_path / "study"))
    warn = next((study / "derivatives" / "monkeybiz" / "sub-07" / "log").glob("*/warnings"))
    message = f"{CT_RESCUE_WARNING}: cut it to 70.2 mL (21 % removed)"
    (warn / "anat_wf.anat_preproc_wf.json").write_text(
        json.dumps([{"stage": "brain_extraction", "message": message}])
    )
    kw = {"selected": set(), "work_dir": tmp_path, "write_cache": False}
    pool, notes = donor_pool(synthetic_bids, tmp_path / "empty_out", [study], **kw)
    assert [d.subject for d in pool] == ["07"]
    assert any(message in n and "a donor" in n for n in notes)
    (warn / "anat_wf.anat_preproc_wf.json").write_text(
        json.dumps([{"stage": "brain_extraction", "message": f"{BRAIN_EXTRACTION_FAILED}: x"}])
    )
    pool, _ = donor_pool(synthetic_bids, tmp_path / "empty_out", [study], **kw)
    assert pool == []


def test_rescued_donor_with_the_superseded_size_warnings_is_admitted(synthetic_bids,
                                                                     tmp_path):
    """A rescued donor whose extraction also carried the scale-factor, head/brain Dice and
    no-start-fits warnings is admitted; the same three without the rescue refuse it."""
    from monkeybiz.workflows.anat.brainmask import (
        CT_RESCUE_WARNING,
        HEAD_BRAIN_DICE_WARNING,
        NO_START_FITS_ADVISORY,
        SCALE_RANGE_WARNING,
    )

    study = _readable(make_source_study(synthetic_bids, tmp_path / "study"))
    warn = next((study / "derivatives" / "monkeybiz" / "sub-07" / "log").glob("*/warnings"))
    size = [{"stage": "brain_extraction", "message": m} for m in (
        f"{SCALE_RANGE_WARNING} 1.140, 1.120, 1.090", f"{HEAD_BRAIN_DICE_WARNING}: 0.612",
        f"{NO_START_FITS_ADVISORY}: -0.150")]  # fmt: skip
    rescue = {"stage": "brain_extraction", "message": f"{CT_RESCUE_WARNING}: cut it to 70.2 mL"}
    stage = warn / "anat_wf.anat_preproc_wf.json"
    kw = {"selected": set(), "work_dir": tmp_path, "write_cache": False}
    stage.write_text(json.dumps([*size, rescue]))
    pool, _ = donor_pool(synthetic_bids, tmp_path / "empty_out", [study], **kw)
    assert [d.subject for d in pool] == ["07"]
    stage.write_text(json.dumps(size))
    pool, _ = donor_pool(synthetic_bids, tmp_path / "empty_out", [study], **kw)
    assert pool == []


def test_incompatible_study_gives_a_note_and_no_donor(synthetic_bids, tmp_path):
    study = _readable(make_source_study(synthetic_bids, tmp_path / "study"))
    desc_file = study / "derivatives" / "monkeybiz" / "dataset_description.json"
    desc = json.loads(desc_file.read_text())
    desc["GeneratedBy"][0]["Version"] = "9.9.0"
    desc_file.write_text(json.dumps(desc))
    pool, notes = donor_pool(synthetic_bids, tmp_path / "empty_out", [study], selected=set(),
                             work_dir=tmp_path, write_cache=False)  # fmt: skip
    assert pool == [] and any("9.9.0" in n for n in notes)


def test_species_filter(synthetic_bids, tmp_path):
    out = _fake_output(synthetic_bids, tmp_path / "out")
    pool, _ = donor_pool(synthetic_bids, out, [], selected={"01"}, work_dir=tmp_path,
                         write_cache=False)  # fmt: skip
    kept, notes = donors_for(pool, CFG)
    assert kept == pool and notes == []
    kept, notes = donors_for(pool, load_config("rhesus"))
    assert kept == []
    assert any("Macaca fascicularis" in n and "Macaca mulatta" in n for n in notes)


def _write_ct_xfm(root: Path, ct_rel: str, where: str = "pet") -> Path:
    """A CT-to-T1w transform of ``sub-07`` naming ``ct_rel``: under the session's
    ``pet/`` folder, or (``where="anat"``) under ``anat/`` as the anatomical workflow
    writes it."""
    sub = root / "derivatives" / "monkeybiz" / "sub-07"
    folder, prefix = {"pet": (sub / "ses-01" / "pet", "sub-07_ses-01_trc-x"),
                      "anat": (sub / "anat", "sub-07")}[where]  # fmt: skip
    folder.mkdir(parents=True, exist_ok=True)
    xfm = folder / f"{prefix}_from-ct_to-T1w_mode-image_xfm.txt"
    xfm.write_text("#Insight Transform File V1.0\n")
    xfm.with_suffix(".json").write_text(
        json.dumps({"Sources": [f"bids:raw:{ct_rel}",
                                "bids::sub-07/anat/sub-07_desc-preproc_T1w.nii.gz"]})
    )  # fmt: skip
    return xfm


def test_find_donor_ct_reads_the_transform_sidecar(synthetic_bids, tmp_path):
    root = make_source_study(synthetic_bids, tmp_path / "study")
    study = load_source_study(root)
    ct_rel = "sub-07/ses-01/ct/sub-07_ses-01_ct.nii.gz"
    assert (root / ct_rel).is_file()
    assert find_donor_ct(study, "07") is None
    xfm = _write_ct_xfm(root, ct_rel)
    assert find_donor_ct(study, "07") == (root / ct_rel, xfm)
    for sources in (None, "bids:raw:x", {"a": 1}):
        meta = {"Sources": sources}
        xfm.with_suffix(".json").write_text(json.dumps(meta))
        assert find_donor_ct(study, "07") is None
    xfm = _write_ct_xfm(root, ct_rel)
    (root / ct_rel).write_bytes(b"")
    assert find_donor_ct(study, "07") is None
    (root / ct_rel).unlink()
    assert find_donor_ct(study, "07") is None


def _add_dataset_link(derivatives: Path, name: str, target: Path) -> None:
    """Set ``DatasetLinks[name]`` in the derivatives' ``dataset_description.json``."""
    desc_file = derivatives / "dataset_description.json"
    desc = json.loads(desc_file.read_text())
    desc.setdefault("DatasetLinks", {})[name] = str(target)
    desc_file.write_text(json.dumps(desc))


def test_find_donor_ct_reads_the_anat_transform(synthetic_bids, tmp_path):
    root = make_source_study(synthetic_bids, tmp_path / "study")
    study = load_source_study(root)
    ct_rel = "sub-07/ses-01/ct/sub-07_ses-01_ct.nii.gz"
    xfm = _write_ct_xfm(root, ct_rel, where="anat")
    assert find_donor_ct(study, "07") == (root / ct_rel, xfm)
    pet_xfm = _write_ct_xfm(root, ct_rel)  # a pet/ one too: anat/ wins
    assert find_donor_ct(study, "07") == (root / ct_rel, xfm)
    xfm.unlink()
    xfm.with_suffix(".json").unlink()
    assert find_donor_ct(study, "07") == (root / ct_rel, pet_xfm)


def test_find_donor_ct_passes_over_a_failed_registration_check(synthetic_bids, tmp_path):
    """A transform whose sidecar says its registration check failed is not used (the donor
    is then a CT-to-T1w candidate); a passed check, or none recorded (an older run), is."""
    root = make_source_study(synthetic_bids, tmp_path / "study")
    study = load_source_study(root)
    ct_rel = "sub-07/ses-01/ct/sub-07_ses-01_ct.nii.gz"
    xfm = _write_ct_xfm(root, ct_rel, where="anat")
    sidecar = xfm.with_suffix(".json")
    meta = json.loads(sidecar.read_text())
    check = {"SkullDice": 0.41, "VolumeRatio": 0.93, "MinSkullDice": 0.8,
             "VolumeRatioRange": [0.8, 1.1]}  # fmt: skip
    sidecar.write_text(json.dumps({**meta, "RegistrationCheck": {**check, "Passed": False},
                                   "ClipApplied": False}))  # fmt: skip
    assert find_donor_ct(study, "07") is None
    # a PET session's copy of the same CT's registration (the reused, failed matrix)
    pet_xfm = _write_ct_xfm(root, ct_rel)
    assert find_donor_ct(study, "07") is None
    # a PET session's registration of another CT is still used
    other_rel = "sub-07/ses-01/ct/sub-07_ses-01_rec-other_ct.nii.gz"
    shutil.copy(root / ct_rel, root / other_rel)
    pet_xfm = _write_ct_xfm(root, other_rel)
    assert find_donor_ct(study, "07") == (root / other_rel, pet_xfm)
    pet_xfm.unlink()
    pet_xfm.with_suffix(".json").unlink()
    sidecar.write_text(json.dumps({**meta, "RegistrationCheck": {**check, "Passed": True},
                                   "ClipApplied": True}))  # fmt: skip
    assert find_donor_ct(study, "07") == (root / ct_rel, xfm)
    sidecar.write_text(json.dumps(meta))
    assert find_donor_ct(study, "07") == (root / ct_rel, xfm)


def _fail_check(xfm: Path) -> None:
    sidecar = xfm.with_suffix(".json")
    meta = json.loads(sidecar.read_text())
    sidecar.write_text(json.dumps({**meta, "RegistrationCheck": {"Passed": False}}))


def test_pool_admits_a_donor_whose_only_transform_failed_as_ct_to_t1w(synthetic_bids, tmp_path):
    """A failed check drops the CT, not the donor (bridge CT to T1w); two copies, both with
    failed or absent transforms, give one donor."""
    ct_rel = "sub-07/ses-01/ct/sub-07_ses-01_ct.nii.gz"
    first = _readable(make_source_study(synthetic_bids, tmp_path / "first"))
    second = _readable(make_source_study(synthetic_bids, tmp_path / "second"))
    _fail_check(_write_ct_xfm(first, ct_rel, where="anat"))  # the second copy has none
    pool, _ = donor_pool(synthetic_bids, tmp_path / "empty_out", [first, second],
                         selected=set(), work_dir=tmp_path, write_cache=False)  # fmt: skip
    assert len(pool) == 2 and all(d.ct is None for d in pool)
    donors, _ = donors_for(pool, CFG)
    assert [(d.study.root, d.subject, d.ct) for d in donors] == [(first, "07", None)]
    _fail_check(_write_ct_xfm(second, ct_rel, where="anat"))
    pool, _ = donor_pool(synthetic_bids, tmp_path / "empty_out", [first, second],
                         selected=set(), work_dir=tmp_path, write_cache=False)  # fmt: skip
    donors, _ = donors_for(pool, CFG)
    assert [(d.subject, d.ct) for d in donors] == [("07", None)]
    assert find_donor_ct(load_source_study(first), "07") is None


def test_find_donor_ct_prefers_own_study_ct_then_follows_the_link(synthetic_bids, tmp_path):
    """A reused animal: the study's own CT first; the source study's CT through the link."""
    source = make_source_study(synthetic_bids, tmp_path / "source_study")
    source_ct = "sub-07/ses-01/ct/sub-07_ses-01_ct.nii.gz"
    _write_ct_xfm(source, source_ct, where="anat")
    study_root = make_source_study(synthetic_bids, tmp_path / "study")  # the PET study
    deriv = study_root / "derivatives" / "monkeybiz"
    _add_dataset_link(deriv, "anatsource", source / "derivatives" / "monkeybiz")
    copied = deriv / "sub-07/anat/sub-07_from-ct_to-T1w_mode-image_xfm.txt"
    shutil.copy(
        source / "derivatives/monkeybiz/sub-07/anat/sub-07_from-ct_to-T1w_mode-image_xfm.txt",
        copied,
    )
    link_source = "bids:anatsource:sub-07/anat/sub-07_from-ct_to-T1w_mode-image_xfm.txt"
    copied.with_suffix(".json").write_text(json.dumps({"Sources": [link_source]}))
    study = load_source_study(study_root)
    own_ct = "sub-07/ses-01/ct/sub-07_ses-01_ct.nii.gz"
    pet_xfm = _write_ct_xfm(study_root, own_ct)
    assert find_donor_ct(study, "07") == (study_root / own_ct, pet_xfm)  # own study first
    pet_xfm.unlink()
    pet_xfm.with_suffix(".json").unlink()
    assert find_donor_ct(study, "07") == (source / source_ct, copied)  # the fallback
    linked = source / "derivatives/monkeybiz/sub-07/anat/sub-07_from-ct_to-T1w_mode-image_xfm.json"
    linked_meta = json.loads(linked.read_text())
    linked.write_text(json.dumps({**linked_meta, "RegistrationCheck": {"Passed": False}}))
    assert find_donor_ct(study, "07") is None  # the original's failed check counts
    linked.write_text(json.dumps(linked_meta))
    (source / source_ct).unlink()
    assert find_donor_ct(study, "07") is None
    _add_dataset_link(deriv, "anatsource", tmp_path / "nowhere")  # bad link: None, no raise
    assert find_donor_ct(study, "07") is None


def test_pool_donor_carries_its_ct(synthetic_bids, tmp_path):
    root = _readable(make_source_study(synthetic_bids, tmp_path / "study"))
    ct_rel = "sub-07/ses-01/ct/sub-07_ses-01_ct.nii.gz"
    xfm = _write_ct_xfm(root, ct_rel)
    pool, _ = donor_pool(synthetic_bids, tmp_path / "empty_out", [root], selected=set(),
                         work_dir=tmp_path, write_cache=False)  # fmt: skip
    assert (pool[0].ct, pool[0].ct2t1w_xfm) == (root / ct_rel, xfm)


def test_donor_without_template_mask_is_refused_unless_forced(synthetic_bids, tmp_path):
    study = _readable(make_source_study(synthetic_bids, tmp_path / "study"))
    anat = study / "derivatives" / "monkeybiz" / "sub-07" / "anat"
    (anat / "sub-07_desc-template_mask.nii.gz").unlink()
    kw = {"selected": set(), "work_dir": tmp_path, "write_cache": False}
    pool, notes = donor_pool(synthetic_bids, tmp_path / "empty_out", [study], **kw)
    assert pool == []
    assert any("sub-07" in n and "brain-mask refinement" in n and "not a donor" in n
               for n in notes)  # fmt: skip
    pool, notes = donor_pool(synthetic_bids, tmp_path / "empty_out", [study], force=True, **kw)
    assert [d.subject for d in pool] == ["07"]
    assert any("brain-mask refinement" in n and "because of --anat-derivatives-force" in n
               for n in notes)  # fmt: skip
