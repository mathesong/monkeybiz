"""Anatomical reuse across studies and anatomy-only plans (no execution).

``monkeybiz/utils/anat_reuse.py``, the ``anat_only`` subject outcome of
``monkeybiz/utils/bids.py`` and their command-line and workflow wiring. The source study
here is the synthetic dataset relabelled ``sub-07`` (same T1w image under another label)
with placeholder anatomical derivatives: matching, copying and graph building never read
the derivative images.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from monkeybiz import __version__
from monkeybiz.conf import load_config
from monkeybiz.utils import anat_reuse
from monkeybiz.utils.anat_reuse import (
    copy_anat_derivatives,
    find_file,
    load_source_study,
    match_plan,
    parse_name,
    relabel,
    source_checksums,
)
from monkeybiz.utils.bids import (
    ANAT_ONLY_FLAG,
    ANAT_ONLY_NO_PET,
    SKIP_ANAT_ONLY,
    SKIP_NO_PET,
    SKIP_NO_T1W,
    make_layout,
    plan_processing,
    write_derivative_description,
)

CFG = load_config("cynomolgus")
ATLASES = list(CFG.default_atlases)
REFS = list(CFG.default_reference_regions)


def relabel_dataset(src: Path, dst: Path, old: str, new: str) -> Path:
    """Copy a BIDS dataset with subject ``old`` renamed ``new`` (paths, JSON and TSV)."""
    for path in sorted(src.rglob("*")):
        if path.is_dir():
            continue
        rel = relabel(path.relative_to(src).as_posix(), old, new)
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix in (".json", ".tsv"):
            out.write_text(relabel(path.read_text(), old, new))
        else:
            shutil.copy2(path, out)
    return dst


def _anat_names(cfg=CFG, atlases=ATLASES, refs=REFS) -> list[str]:
    from monkeybiz.workflows.anat.segmentation import tissue_classes

    tpl = cfg.species.template.id
    names = [
        "desc-preproc_T1w.nii.gz",
        "desc-brain_mask.nii.gz",
        "desc-template_mask.nii.gz",  # the warped template mask, before the refinement
        "dseg.nii.gz",
        f"space-{tpl}_desc-preproc_T1w.nii.gz",
        f"from-T1w_to-{tpl}_mode-image_xfm.h5",
        f"from-{tpl}_to-T1w_mode-image_xfm.h5",
    ]
    names += [f"label-{c}_probseg.nii.gz" for _, c in tissue_classes(cfg)]
    for a in atlases:
        names += [f"desc-preproc_seg-{a}_{s}" for s in ("dseg.nii.gz", "dseg.tsv", "morph.tsv")]
    for r in refs:
        names += [f"label-{r}_desc-ref_{s}" for s in ("mask.nii.gz", "morph.tsv")]
    return names


def make_source_study(synthetic_bids: Path, root: Path, label: str = "07") -> Path:
    """A study folder: the synthetic dataset as ``sub-<label>`` plus placeholder
    monkeybiz anatomical derivatives and per-stage anatomical QC/warnings copies."""
    relabel_dataset(synthetic_bids, root, "01", label)
    deriv = root / "derivatives" / "monkeybiz"
    anat = deriv / f"sub-{label}" / "anat"
    anat.mkdir(parents=True)
    raw_t1w = f"sub-{label}/ses-01/anat/sub-{label}_ses-01_T1w.nii.gz"
    for name in _anat_names():
        path = anat / f"sub-{label}_{name}"
        if name.endswith(".tsv"):
            path.write_text(f"index\tname\n1\tregion of sub-{label}\n")
        else:
            path.write_bytes(b"placeholder " + name.encode())
        if name.endswith(".nii.gz") or name.endswith(".h5") or "morph" in name:
            meta = {
                "Sources": [f"bids:raw:{raw_t1w}"]
                if name == "desc-preproc_T1w.nii.gz"
                else [f"bids::sub-{label}/anat/sub-{label}_desc-preproc_T1w.nii.gz"],
                "Note": f"made for sub-{label}, not sub-{label}0",
            }
            if name == "dseg.nii.gz":
                meta["SegmentationMethod"] = "atropos"
            path.with_name(path.name.split(".")[0] + ".json").write_text(json.dumps(meta))
    run = deriv / f"sub-{label}" / "log" / "20260101-000000_x"
    for kind in ("qc", "warnings"):
        (run / kind).mkdir(parents=True)
        for stage in ("anat_preproc_wf", "refmasks_wf"):
            content = (
                {"stage": stage, "subject": f"sub-{label}"}
                if kind == "qc"
                else [{"stage": "segmentation", "message": f"sub-{label} GM fraction high"}]
            )
            (run / kind / f"anat_wf.{stage}.json").write_text(json.dumps(content))
    tpl = CFG.species.template
    (deriv / "dataset_description.json").write_text(
        json.dumps(
            {
                "Name": "monkeybiz",
                "BIDSVersion": "1.4.0",
                "DatasetType": "derivative",
                "GeneratedBy": [{"Name": "monkeybiz", "Version": __version__}],
                "DatasetLinks": {"raw": str(root)},
                "Species": CFG.species.species_latin,
                "Template": {"id": tpl.id, "revision": tpl.revision},
                "ConfigFiles": [f.to_dict() for f in CFG.config_files],
            }
        )
    )
    return root


@pytest.fixture
def source_study(synthetic_bids, tmp_path) -> Path:
    return make_source_study(synthetic_bids, tmp_path / "study")


def _plan(bids: Path, **kw):
    return plan_processing(make_layout(bids), **kw)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def test_relabel_touches_whole_entities_only():
    text = "sub-M1_desc-preproc_T1w bids::sub-M1/anat/x sub-M10_T1w sub-M1a nosub-M1"
    assert relabel(text, "M1", "07") == (
        "sub-07_desc-preproc_T1w bids::sub-07/anat/x sub-M10_T1w sub-M1a nosub-M1"
    )


def test_parse_name_and_find_file(tmp_path):
    assert parse_name("sub-1_from-T1w_to-NMT31Sym_mode-image_xfm.h5") == (
        {"sub": "1", "from": "T1w", "to": "NMT31Sym", "mode": "image"},
        "xfm",
        ".h5",
    )
    files = [
        tmp_path / n
        for n in ("sub-1_desc-preproc_T1w.nii.gz", "sub-1_space-NMT31Sym_desc-preproc_T1w.nii.gz")
    ]
    assert find_file(files, "T1w", ".nii.gz", desc="preproc", space=None) == files[0]
    assert find_file(files, "T1w", ".nii.gz", space="NMT31Sym") == files[1]
    assert find_file(files, "mask", ".nii.gz") is None


def test_study_folder_or_derivatives_folder(source_study, tmp_path):
    study = load_source_study(source_study)
    assert study.root == source_study
    assert study.derivatives == source_study / "derivatives" / "monkeybiz"
    assert study.version == __version__
    direct = load_source_study(source_study / "derivatives" / "monkeybiz")
    assert direct.root == source_study and direct.derivatives == study.derivatives
    with pytest.raises(ValueError, match="no monkeybiz derivatives"):
        load_source_study(tmp_path)


def test_newest_monkeybiz_derivatives_are_chosen(source_study):
    deriv = source_study / "derivatives"
    newer = shutil.copytree(deriv / "monkeybiz", deriv / "monkeybiz-new")
    desc = json.loads((newer / "dataset_description.json").read_text())
    desc["GeneratedBy"][0]["Version"] = "0.2.0"
    (newer / "dataset_description.json").write_text(json.dumps(desc))
    other = deriv / "petprep"
    other.mkdir()
    (other / "dataset_description.json").write_text('{"GeneratedBy": [{"Name": "PETPrep"}]}')
    assert load_source_study(source_study).derivatives == newer


def test_checksums_are_cached(source_study, monkeypatch):
    study = load_source_study(source_study)
    first = source_checksums(study)
    assert list(first) == ["sub-07/ses-01/anat/sub-07_ses-01_T1w.nii.gz"]
    assert (study.derivatives / "anat_checksums.json").is_file()

    def boom(path):
        raise AssertionError(f"recomputed {path}")

    monkeypatch.setattr(anat_reuse, "image_content_sha256", boom)
    assert source_checksums(study) == first


# --------------------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------------------


def test_match_by_content_not_label(synthetic_bids, source_study):
    plan = _plan(synthetic_bids)
    used = match_plan(plan, [source_study], CFG, ATLASES, REFS, taken_links={"raw"})
    sub = plan.subjects["01"]
    assert sub.anat_reuse is not None, sub.anat_notes
    assert sub.anat_reuse.subject == "07"
    assert sub.anat_reuse.raw_t1w == "sub-07/ses-01/anat/sub-07_ses-01_T1w.nii.gz"
    assert used == {"anatstudy": source_study / "derivatives" / "monkeybiz"}
    assert sub.anat_notes == []


def test_species_or_template_mismatch_is_reported(synthetic_bids, source_study):
    desc_file = source_study / "derivatives" / "monkeybiz" / "dataset_description.json"
    desc = json.loads(desc_file.read_text())
    desc["Template"]["revision"] = "other"
    desc_file.write_text(json.dumps(desc))
    plan = _plan(synthetic_bids)
    assert match_plan(plan, [source_study], CFG, ATLASES, REFS) == {}
    sub = plan.subjects["01"]
    assert sub.anat_reuse is None
    assert any("revision other differs" in n for n in sub.anat_notes), sub.anat_notes
    desc["Template"]["revision"] = CFG.species.template.revision
    desc["Species"] = "Macaca mulatta"
    desc_file.write_text(json.dumps(desc))
    plan = _plan(synthetic_bids)
    match_plan(plan, [source_study], CFG, ATLASES, REFS)
    assert any("species 'Macaca mulatta' differs from this subject's 'Macaca fascicularis'"
               in n for n in plan.subjects["01"].anat_notes)  # fmt: skip


def test_species_is_compared_per_subject(synthetic_bids, source_study):
    """A run may mix species, so the source subject's own species decides: its
    AnatomicalSources entry wins over the description's Species (a list for a
    multi-species study, which alone decides nothing)."""
    desc_file = source_study / "derivatives" / "monkeybiz" / "dataset_description.json"
    desc = json.loads(desc_file.read_text())
    desc["Species"] = ["Macaca fascicularis", "Macaca mulatta"]
    desc_file.write_text(json.dumps(desc))
    plan = _plan(synthetic_bids)
    match_plan(plan, [source_study], CFG, ATLASES, REFS)
    assert plan.subjects["01"].anat_reuse is None
    assert any("records no species for this subject" in n
               for n in plan.subjects["01"].anat_notes)  # fmt: skip
    desc["AnatomicalSources"] = {"sub-07": {"Species": "Macaca fascicularis"}}
    desc_file.write_text(json.dumps(desc))
    plan = _plan(synthetic_bids)
    match_plan(plan, [source_study], CFG, ATLASES, REFS)
    assert plan.subjects["01"].anat_reuse is not None
    desc["AnatomicalSources"] = {"sub-07": {"Species": "Macaca mulatta"}}
    desc_file.write_text(json.dumps(desc))
    plan = _plan(synthetic_bids)
    match_plan(plan, [source_study], CFG, ATLASES, REFS)
    assert plan.subjects["01"].anat_reuse is None
    # the subject's own species (rhesus) matches it
    plan = _plan(synthetic_bids)
    plan.subjects["01"].species = "rhesus"
    match_plan(plan, [source_study], load_config(), ATLASES, REFS)
    assert plan.subjects["01"].anat_reuse is not None


def test_species_definition_checksum_comes_from_the_source_sidecar(source_study, tmp_path):
    """The species checksum of the source subject's preprocessed T1w sidecar (its own
    species) wins over the description's ConfigFiles."""
    from monkeybiz.utils.anat_reuse import species_definition_change

    study = load_source_study(source_study)
    sidecar = source_study / "derivatives/monkeybiz/sub-07/anat/sub-07_desc-preproc_T1w.json"
    meta = json.loads(sidecar.read_text())
    assert species_definition_change(study, sidecar, CFG) == ""  # no sidecar record: desc
    meta["ConfigFiles"] = [{"layer": "species", "name": "cynomolgus", "path": "/old.yaml",
                            "sha256": "0" * 64}]  # fmt: skip
    sidecar.write_text(json.dumps(meta))
    change = species_definition_change(study, sidecar, CFG)
    assert "its species definition /old.yaml (sha256 000000000000...) differs" in change


#: A monkeybiz version of another minor release than the running one.
OTHER_VERSION = "{}.{}.0".format(__version__.split(".")[0], int(__version__.split(".")[1]) + 1)


def _set_source_version(source_study: Path, version: str) -> None:
    desc_file = source_study / "derivatives" / "monkeybiz" / "dataset_description.json"
    desc = json.loads(desc_file.read_text())
    desc["GeneratedBy"][0]["Version"] = version
    desc_file.write_text(json.dumps(desc))


def test_other_monkeybiz_version_is_refused(synthetic_bids, source_study):
    _set_source_version(source_study, OTHER_VERSION)
    plan = _plan(synthetic_bids)
    assert match_plan(plan, [source_study], CFG, ATLASES, REFS) == {}
    sub = plan.subjects["01"]
    assert sub.anat_reuse is None
    (note,) = sub.anat_notes
    assert f"made by monkeybiz {OTHER_VERSION}, not this run's {__version__}" in note
    assert "--anat-derivatives-force" in note
    # The version alone says nothing about the brain mask: the desc-template_mask gate
    # (next test) is what refuses an unrefined mask.
    assert "predates the brain-mask refinement" not in note


def test_source_without_a_template_mask_is_refused(synthetic_bids, source_study):
    """Anatomy made before the brain-mask refinement has no desc-template_mask: its
    desc-brain_mask is the unrefined template mask. Refused with the reason in the log,
    used with --anat-derivatives-force."""
    (source_study / "derivatives/monkeybiz/sub-07/anat/sub-07_desc-template_mask.nii.gz"
     ).unlink()  # fmt: skip
    plan = _plan(synthetic_bids)
    assert match_plan(plan, [source_study], CFG, ATLASES, REFS) == {}
    (note,) = plan.subjects["01"].anat_notes
    assert "predates the brain-mask refinement" in note and "not used" in note
    plan = _plan(synthetic_bids)
    match_plan(plan, [source_study], CFG, ATLASES, REFS, force=True)
    assert plan.subjects["01"].anat_reuse is not None
    assert any("--anat-derivatives-force" in n for n in plan.subjects["01"].anat_notes)


def test_same_minor_version_is_reused_without_force(synthetic_bids, source_study, tmp_path):
    """A patch release does not invalidate a study's anatomy; the
    source is reused when it shares major and minor with the running version, with no
    version warning, and refused otherwise (test above)."""
    from monkeybiz.utils.anat_reuse import same_minor_version

    major, minor = __version__.split(".")[:2]
    patch = f"{major}.{minor}.99"
    assert same_minor_version(patch, __version__)
    assert same_minor_version(f"{major}.{minor}.0.dev3+g1234", __version__)
    assert not same_minor_version(f"{major}.{int(minor) + 1}.0", __version__)
    assert not same_minor_version(f"{int(major) + 1}.{minor}.0", __version__)
    assert not same_minor_version(None, __version__) and not same_minor_version("x", __version__)
    _set_source_version(source_study, patch)
    plan = _plan(synthetic_bids)
    match_plan(plan, [source_study], CFG, ATLASES, REFS)
    match = plan.subjects["01"].anat_reuse
    assert match is not None and match.study.version == patch
    warnings_dir = tmp_path / "out/sub-01/log/run/warnings"
    copy_anat_derivatives(match, tmp_path / "out", "01", warnings_dir)
    entries = json.loads((warnings_dir / "anat_wf.anat_reuse.json").read_text())
    assert [e["stage"] for e in entries] == ["anat_reuse"]
    assert f"monkeybiz {patch}" in entries[0]["message"]


def test_forced_other_version_is_used_with_a_warning(
    synthetic_bids, source_study, tmp_path, caplog
):
    _set_source_version(source_study, OTHER_VERSION)
    plan = _plan(synthetic_bids)
    with caplog.at_level("WARNING", logger="monkeybiz"):
        match_plan(plan, [source_study], CFG, ATLASES, REFS, force=True)
    match = plan.subjects["01"].anat_reuse
    assert match is not None and match.study.version == OTHER_VERSION
    assert "used because of --anat-derivatives-force" in caplog.text
    warnings_dir = tmp_path / "out/sub-01/log/run/warnings"
    copy_anat_derivatives(match, tmp_path / "out", "01", warnings_dir)
    entries = json.loads((warnings_dir / "anat_wf.anat_reuse.json").read_text())
    (forced,) = [e for e in entries if e["stage"] == "anat_reuse_version"]
    assert f"monkeybiz {OTHER_VERSION}" in forced["message"]


@pytest.mark.parametrize("where", ["stage_copy", "session_log"])
def test_source_with_a_brain_extraction_warning_is_refused(synthetic_bids, source_study, where):
    sub_dir = source_study / "derivatives/monkeybiz/sub-07"
    entry = {"stage": "brain_extraction", "message": "brain volume 30 mL is implausible"}
    if where == "stage_copy":
        stage = sub_dir / "log/20260101-000000_x/warnings/anat_wf.anat_preproc_wf.json"
        stage.write_text(json.dumps([entry]))
    else:
        log = sub_dir / "ses-01/log/warnings.json"
        log.parent.mkdir(parents=True)
        log.write_text(json.dumps({"partial": False, "warnings": [entry]}))
    plan = _plan(synthetic_bids)
    assert match_plan(plan, [source_study], CFG, ATLASES, REFS) == {}
    sub = plan.subjects["01"]
    assert sub.anat_reuse is None
    (note,) = sub.anat_notes
    assert "brain_extraction: brain volume 30 mL is implausible" in note and "not used" in note
    plan = _plan(synthetic_bids)  # the flag overrides it, with a note
    match_plan(plan, [source_study], CFG, ATLASES, REFS, force=True)
    sub = plan.subjects["01"]
    assert sub.anat_reuse is not None
    (note,) = sub.anat_notes
    assert "used because of --anat-derivatives-force" in note


def test_source_qc_problems_ignores_advisories(source_study):
    """A rotation-boundary advisory of the brain extraction does not refuse a reuse; a
    failed brain extraction does."""
    from monkeybiz.workflows.anat.brainmask import (
        BRAIN_EXTRACTION_FAILED,
        SEARCH_ROTATION_ADVISORY,
    )

    deriv = source_study / "derivatives/monkeybiz"
    stage = deriv / "sub-07/log/20260101-000000_x/warnings/anat_wf.anat_preproc_wf.json"
    advisory = {"stage": "brain_extraction",
                "message": f"{SEARCH_ROTATION_ADVISORY} (rotation about x 34.8 deg)"}
    failed = {"stage": "brain_extraction",
              "message": f"{BRAIN_EXTRACTION_FAILED}: the warped template brain mask is 1.7 mL"}
    stage.write_text(json.dumps([advisory, failed]))
    assert anat_reuse.source_qc_problems(deriv, "07") == [
        f"brain_extraction: {failed['message']}"]


def test_source_with_a_ct_rescue_is_reused_and_a_failed_one_refused(synthetic_bids,
                                                                    source_study):
    """A failed extraction rescued by the CT clip is reused, with a note quoting the
    rescue; the failure warning still refuses."""
    from monkeybiz.workflows.anat.brainmask import BRAIN_EXTRACTION_FAILED, CT_RESCUE_WARNING

    deriv = source_study / "derivatives/monkeybiz"
    stage = deriv / "sub-07/log/20260101-000000_x/warnings/anat_wf.anat_preproc_wf.json"
    rescue = {"stage": "brain_extraction",
              "message": f"{CT_RESCUE_WARNING}: cut it to 70.2 mL (21 % removed)"}  # fmt: skip
    stage.write_text(json.dumps([rescue]))
    assert anat_reuse.source_qc_problems(deriv, "07") == []
    assert anat_reuse.source_qc_rescues(deriv, "07") == [f"brain_extraction: {rescue['message']}"]
    plan = _plan(synthetic_bids)
    match_plan(plan, [source_study], CFG, ATLASES, REFS)
    sub = plan.subjects["01"]
    assert sub.anat_reuse is not None
    (note,) = sub.anat_notes
    assert rescue["message"] in note and "used" in note
    failed = {"stage": "brain_extraction",
              "message": f"{BRAIN_EXTRACTION_FAILED}: the warped template brain mask is 1.7 mL"}
    stage.write_text(json.dumps([failed]))
    plan = _plan(synthetic_bids)
    match_plan(plan, [source_study], CFG, ATLASES, REFS)
    assert plan.subjects["01"].anat_reuse is None


def _superseded_warnings() -> list[dict]:
    """The scale-factor warning, the head/brain Dice warning and the no-start-fits
    advisory of an extraction a CT rescue superseded."""
    from monkeybiz.workflows.anat.brainmask import (
        HEAD_BRAIN_DICE_WARNING,
        NO_START_FITS_ADVISORY,
        SCALE_RANGE_WARNING,
    )

    return [{"stage": "brain_extraction", "message": m} for m in (
        f"{SCALE_RANGE_WARNING} 1.140, 1.120, 1.090 (singular values), outside [0.8, 1.05]",
        f"{HEAD_BRAIN_DICE_WARNING}: overlap with Dice 0.612, below 0.75",
        f"{NO_START_FITS_ADVISORY}: the kept start's affine scores -0.150")]  # fmt: skip


def test_rescue_supersedes_the_size_warnings_of_its_extraction(synthetic_bids, source_study):
    """With a CT rescue, the scale-factor, head/brain Dice and no-start-fits warnings of
    the superseded extraction do not refuse reuse; without the rescue they do, and a
    normalisation warning refuses even with the rescue."""
    from monkeybiz.workflows.anat.brainmask import CT_RESCUE_WARNING

    deriv = source_study / "derivatives/monkeybiz"
    stage = deriv / "sub-07/log/20260101-000000_x/warnings/anat_wf.anat_preproc_wf.json"
    rescue = {"stage": "brain_extraction",
              "message": f"{CT_RESCUE_WARNING}: cut it to 70.2 mL (21 % removed)"}  # fmt: skip
    stage.write_text(json.dumps([*_superseded_warnings(), rescue]))
    assert anat_reuse.source_qc_problems(deriv, "07") == []
    plan = _plan(synthetic_bids)
    match_plan(plan, [source_study], CFG, ATLASES, REFS)
    assert plan.subjects["01"].anat_reuse is not None
    stage.write_text(json.dumps(_superseded_warnings()))
    problems = anat_reuse.source_qc_problems(deriv, "07")
    assert len(problems) == 2  # the advisory never counts
    plan = _plan(synthetic_bids)
    match_plan(plan, [source_study], CFG, ATLASES, REFS)
    assert plan.subjects["01"].anat_reuse is None
    norm = {"stage": "normalisation", "message": "template Dice 0.61 below 0.8"}
    stage.write_text(json.dumps([*_superseded_warnings(), rescue, norm]))
    assert anat_reuse.source_qc_problems(deriv, "07") == [f"normalisation: {norm['message']}"]


def test_incomplete_derivatives_are_reported(synthetic_bids, source_study):
    anat = source_study / "derivatives/monkeybiz/sub-07/anat"
    (anat / "sub-07_desc-brain_mask.nii.gz").unlink()
    (anat / "sub-07_label-wholegm_desc-ref_morph.tsv").unlink()
    plan = _plan(synthetic_bids)
    match_plan(plan, [source_study], CFG, ATLASES, REFS)
    sub = plan.subjects["01"]
    assert sub.anat_reuse is None
    (note,) = sub.anat_notes
    assert "incomplete" in note and "t1w_mask" in note and "label-wholegm morph" in note
    # Below --level resampling the atlases and reference regions are not needed.
    (anat / "sub-07_desc-brain_mask.nii.gz").write_bytes(b"x")
    plan = _plan(synthetic_bids)
    match_plan(plan, [source_study], CFG, [], [])
    assert plan.subjects["01"].anat_reuse is not None


def test_derivatives_of_another_t1w_are_reported(synthetic_bids, source_study):
    sidecar = source_study / "derivatives/monkeybiz/sub-07/anat/sub-07_desc-preproc_T1w.json"
    sidecar.write_text(json.dumps({"Sources": ["bids:raw:sub-07/ses-02/anat/other_T1w.nii.gz"]}))
    plan = _plan(synthetic_bids)
    match_plan(plan, [source_study], CFG, ATLASES, REFS)
    assert plan.subjects["01"].anat_reuse is None
    assert "made from another T1w" in plan.subjects["01"].anat_notes[0]
    # A recorded checksum decides when present.
    checksum = anat_reuse.image_content_sha256(plan.subjects["01"].t1w)
    sidecar.write_text(json.dumps({"Sources": [], "SourceT1wChecksum": checksum}))
    plan = _plan(synthetic_bids)
    match_plan(plan, [source_study], CFG, ATLASES, REFS)
    assert plan.subjects["01"].anat_reuse is not None


def test_other_t1w_does_not_match(synthetic_bids, source_study, tmp_path, caplog):
    import nibabel as nib
    import numpy as np

    t1w = source_study / "sub-07/ses-01/anat/sub-07_ses-01_T1w.nii.gz"
    img = nib.load(t1w)
    data = np.asarray(img.dataobj).copy()
    data[0, 0, 0] += 1
    nib.Nifti1Image(data, img.affine, img.header).to_filename(t1w)
    plan = _plan(synthetic_bids)
    with caplog.at_level(25, logger="monkeybiz"):
        match_plan(plan, [source_study], CFG, ATLASES, REFS)
    assert plan.subjects["01"].anat_reuse is None
    assert "no anatomical derivatives match T1w" in caplog.text


# --------------------------------------------------------------------------------------
# Copy with relabelling
# --------------------------------------------------------------------------------------


def test_copy_relabels_and_rewrites_sidecars(synthetic_bids, source_study, tmp_path):
    plan = _plan(synthetic_bids)
    match_plan(plan, [source_study], CFG, ATLASES, REFS)
    match = plan.subjects["01"].anat_reuse
    out = tmp_path / "out"
    warnings_dir = out / "sub-01/log/run/warnings"
    written = copy_anat_derivatives(match, out, "01", warnings_dir)
    anat = out / "sub-01/anat"
    assert len(written) == len(
        list((source_study / "derivatives/monkeybiz/sub-07/anat").iterdir())
    )
    assert sorted(p.name for p in anat.iterdir()) == sorted(
        relabel(p.name, "07", "01") for p in written
    )
    assert not any("sub-07" in p.name for p in anat.iterdir())
    src_t1w = source_study / "derivatives/monkeybiz/sub-07/anat/sub-07_desc-preproc_T1w.nii.gz"
    dst_t1w = anat / "sub-01_desc-preproc_T1w.nii.gz"
    assert dst_t1w.read_bytes() == src_t1w.read_bytes()
    assert dst_t1w.stat().st_ino == src_t1w.stat().st_ino  # hard link, same file system
    assert (anat / "sub-01_desc-template_mask.nii.gz").is_file()  # both masks are copied
    meta = json.loads((anat / "sub-01_desc-brain_mask.json").read_text())
    assert meta["Sources"] == ["bids:anatstudy:sub-07/anat/sub-07_desc-brain_mask.nii.gz"]
    assert meta["ReusedFrom"] == {
        "StudyPath": str(source_study),
        "DerivativesPath": str(source_study / "derivatives/monkeybiz"),
        "Subject": "sub-07",
        "MonkeybizVersion": __version__,
    }
    assert meta["SourceT1wChecksum"] == match.checksum
    assert meta["Note"] == "made for sub-01, not sub-070"  # entities only
    lut = (anat / "sub-01_desc-preproc_seg-CHARM2_dseg.tsv").read_text()
    assert "region of sub-01" in lut
    qc = json.loads((out / "sub-01/log/run/qc/anat_wf.anat_preproc_wf.json").read_text())
    assert qc == {"stage": "anat_preproc_wf", "subject": "sub-01"}
    reuse = json.loads((warnings_dir / "anat_wf.anat_reuse.json").read_text())
    assert "reused from" in reuse[0]["message"]
    assert (warnings_dir.parent / "qc/anat_wf.anat_reuse.json").is_file()
    # Copying again replaces the files (and never writes through the link).
    copy_anat_derivatives(match, out, "01", warnings_dir)
    assert src_t1w.read_bytes().startswith(b"placeholder")


def test_derivative_description_merges_anatomical_sources(synthetic_bids, tmp_path):
    links = {"raw": synthetic_bids, "templateflow": Path("/tf")}
    first = {"sub-01": {"T1w": "bids:raw:a", "SourceT1wChecksum": "1"}}
    write_derivative_description(synthetic_bids, tmp_path, CFG, links, anatomical_sources=first)
    second = {"sub-02": {"T1w": "bids:raw:b", "SourceT1wChecksum": "2", "ReusedFrom": {}}}
    write_derivative_description(
        synthetic_bids, tmp_path, CFG, {**links, "anatx": Path("/x")}, anatomical_sources=second
    )
    desc = json.loads((tmp_path / "dataset_description.json").read_text())
    assert desc["AnatomicalSources"] == {**first, **second}
    assert desc["DatasetLinks"]["anatx"] == "/x"


def test_derivative_description_merges_a_concurrent_write(synthetic_bids, tmp_path, monkeypatch):
    """Another participant's job rewrites the description while this one merges;
    the merge is redone, so neither job's subject is lost, and the write is atomic (no
    temporary file left behind)."""
    from monkeybiz.utils import bids

    links = {"raw": synthetic_bids}
    write_derivative_description(synthetic_bids, tmp_path, CFG, links,
                                 anatomical_sources={"sub-01": {"T1w": "a"}})  # fmt: skip
    real, calls = bids._read_description, []

    def racing(path):
        out = real(path)
        if not calls:  # the other job writes right after this job's first read
            import time

            time.sleep(0.01)
            other = {**out[1], "AnatomicalSources": {**out[1]["AnatomicalSources"],
                                                     "sub-03": {"T1w": "c"}}}  # fmt: skip
            path.write_text(json.dumps(other))
        calls.append(path)
        return out

    monkeypatch.setattr(bids, "_read_description", racing)
    write_derivative_description(synthetic_bids, tmp_path, CFG, links,
                                 anatomical_sources={"sub-02": {"T1w": "b"}})  # fmt: skip
    desc = json.loads((tmp_path / "dataset_description.json").read_text())
    assert set(desc["AnatomicalSources"]) == {"sub-01", "sub-02", "sub-03"}
    assert [p.name for p in tmp_path.iterdir()] == ["dataset_description.json"]


def test_link_name_is_seeded_from_the_existing_description(source_study, tmp_path):
    """Two per-participant jobs name the same source study the same way: a study already
    in the output's DatasetLinks keeps its name; a name held by another folder is skipped."""
    study = load_source_study(source_study)
    base = anat_reuse._link_name(study, {"raw"})
    assert base == "anatstudy"
    assert anat_reuse._link_name(study, {"raw"}, {"anatold": str(study.derivatives)}) == "anatold"
    assert anat_reuse._link_name(study, {"raw"}, {"anatstudy": str(tmp_path)}) == "anatstudy2"


def test_checksum_cache_merges_and_can_be_skipped(source_study):
    study = load_source_study(source_study)
    cache = study.derivatives / "anat_checksums.json"
    source_checksums(study, write_cache=False)
    assert not cache.exists()
    source_checksums(study)
    data = json.loads(cache.read_text())
    data["t1w"]["/elsewhere/sub-99_T1w.nii.gz"] = {"size": 1, "mtime_ns": 1, "sha256": "x"}
    cache.write_text(json.dumps(data))
    (source_study / "sub-07" / "ses-01" / "anat" / "sub-07_ses-01_T1w.nii.gz").touch()
    source_checksums(study)  # recomputes its own entry, keeps the other job's
    assert "/elsewhere/sub-99_T1w.nii.gz" in json.loads(cache.read_text())["t1w"]


# --------------------------------------------------------------------------------------
# Anatomy-only plans
# --------------------------------------------------------------------------------------


@pytest.fixture
def no_pet(synthetic_bids, tmp_path) -> Path:
    bids = Path(shutil.copytree(synthetic_bids, tmp_path / "nopet"))
    shutil.rmtree(bids / "sub-01/ses-01/pet")
    return bids


def test_t1w_without_pet_is_anat_only(no_pet):
    plan = _plan(no_pet)
    assert [(e.session, e.action, e.reason) for e in plan.entries] == [("01", "skip", SKIP_NO_PET)]
    sub = plan.subjects["01"]
    assert (sub.outcome, sub.reason) == ("anat_only", ANAT_ONLY_NO_PET)
    assert sub.t1w.name == "sub-01_ses-01_T1w.nii.gz"
    assert plan.processing_groups() == ["sub-01"]


def test_anat_only_flag(synthetic_bids):
    plan = _plan(synthetic_bids, anat_only=True)
    assert [(e.action, e.reason) for e in plan.entries] == [("skip", SKIP_ANAT_ONLY)]
    assert (plan.subjects["01"].outcome, plan.subjects["01"].reason) == (
        "anat_only",
        ANAT_ONLY_FLAG,
    )
    assert plan.processed == []


def test_no_t1w_is_still_skipped(synthetic_bids, tmp_path):
    bids = Path(shutil.copytree(synthetic_bids, tmp_path / "bids"))
    shutil.rmtree(bids / "sub-01/ses-01/anat")
    for kw in ({}, {"anat_only": True}):
        plan = _plan(bids, **kw)
        assert (plan.subjects["01"].outcome, plan.subjects["01"].reason) == ("skip", SKIP_NO_T1W)
        assert plan.with_anatomy == []


def test_processed_subject_outcome(synthetic_bids):
    sub = _plan(synthetic_bids).subjects["01"]
    assert (sub.outcome, sub.reason, sub.anat_reuse) == ("process", "", None)


# --------------------------------------------------------------------------------------
# Command line and workflow graph
# --------------------------------------------------------------------------------------


def _needs_template():
    from monkeybiz.utils.templates import template_path

    tpl = CFG.species.template
    try:
        template_path(CFG, tpl.t1w, tpl.registration_res_index)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


def _main(bids, tmp_path, *extra):
    from monkeybiz.cli.run import main

    return main(
        [str(bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path / "work"), *extra]
    )


def test_dry_run_reports_reuse(synthetic_bids, source_study, tmp_path, capsys):
    assert (
        _main(synthetic_bids, tmp_path, "--dry-run", "--anat-derivatives", str(source_study)) == 0
    )
    out = capsys.readouterr().out
    deriv = source_study / "derivatives" / "monkeybiz"
    assert f"sub-01: anat: reused from {deriv} (sub-07, monkeybiz {__version__}" in out
    assert "  reused" in out  # table column
    assert not (tmp_path / "out").exists()
    # --dry-run writes nothing, not even the source study's checksum cache
    assert not (deriv / "anat_checksums.json").exists()
    assert not (tmp_path / "work" / "anat_checksums").exists()


def test_dry_run_reports_anat_only(no_pet, tmp_path, capsys):
    assert _main(no_pet, tmp_path, "--dry-run") == 0
    out = capsys.readouterr().out
    assert f"anat only: {ANAT_ONLY_NO_PET}" in out
    assert "1 subject(s) with anatomical outputs only." in out
    assert "sub-01: anat: run from sub-01_ses-01_T1w.nii.gz" in out
    # no PET anywhere: the CT is used on its own for the clip
    assert ("sub-01: brain-mask clip: sub-01_ses-01_ct.nii.gz (the subject has no PET "
            "series; CT used on its own)") in out


def test_dry_run_names_the_brain_mask_clip_ct(synthetic_bids, tmp_path, capsys):
    assert _main(synthetic_bids, tmp_path, "--dry-run", "--anat-only") == 0
    out = capsys.readouterr().out
    assert ("sub-01: brain-mask clip: sub-01_ses-01_ct.nii.gz (the only session with a CT"
            in out)  # fmt: skip


def _build(bids, tmp_path, *extra):
    from monkeybiz import config
    from monkeybiz.cli.parser import parse_args
    from monkeybiz.cli.run import plan_run
    from monkeybiz.workflows.base import init_monkeybiz_wf

    parse_args(
        [str(bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path / "work"), *extra]
    )
    config.from_dict({}, init=("execution", "monkeybiz"))
    config.from_dict({}, init=("nipype",))
    try:
        plan, _ = plan_run(config.monkeybiz.layers)
        return init_monkeybiz_wf(config.monkeybiz.layers, plan), plan
    finally:
        config.reset()


def test_reused_anatomy_replaces_the_anatomical_workflow(synthetic_bids, source_study, tmp_path):
    from monkeybiz.transforms.registry import NMT, PETREF, T1W

    _needs_template()
    wf, _ = _build(synthetic_bids, tmp_path, "--anat-derivatives", str(source_study))
    names = wf.list_node_names()
    assert "sub_01_wf.anat_wf.anat_reuse" in names
    assert not any(".anat_preproc_wf." in n or ".ds_t1w_preproc" in n for n in names)
    assert any(n.startswith("sub_01_wf.pet_ses_01_trc_18FSYNTH_wf.tacs_wf.") for n in names)
    (registries,) = wf.run_registries.values()
    (registry,) = registries.values()
    chain = registry.compose([PETREF, T1W, NMT])
    assert chain[0][0].node == "anat_wf.outputnode"
    reuse = wf.get_node("sub_01_wf.anat_wf.anat_reuse")
    outputs = reuse.inputs.outputs
    out = tmp_path / "out"
    assert outputs["t1w_preproc"] == str(out / "sub-01/anat/sub-01_desc-preproc_T1w.nii.gz")
    assert [a[0] for a in outputs["atlases"]] == ATLASES
    assert outputs["atlases"][0][2].endswith("sub-01_desc-preproc_seg-CHARM2_dseg.tsv")
    assert [r[0] for r in outputs["refs"]] == REFS
    assert outputs["seg_meta"] == {"SegmentationMethod": "atropos"}
    # The copied template mask is the Brain mask panel's second contour; no CT is
    # registered (nothing anatomical runs), so the PET stage registers its own CT.
    # It reaches the figures from the copy, not as a build-time path.
    assert outputs["template_mask"] == str(out / "sub-01/anat/sub-01_desc-template_mask.nii.gz")
    anat_wf = wf.get_node("sub_01_wf.anat_wf")
    edges = {(u.name, v.name): d["connect"] for u, v, d in anat_wf._graph.edges(data=True)}
    assert ("template_mask", "inputnode.template_mask") in edges[("anat_reuse", "anat_reports_wf")]
    # the search-start panel reads the copied QC (its brain_volume entry)
    assert ("qc", "inputnode.anat_qc") in edges[("anat_reuse", "anat_reports_wf")]
    assert "sub_01_wf.pet_ses_01_trc_18FSYNTH_wf.ct_coreg_wf.ct2t1w_registration" in names
    # PET sidecars name the copies.
    ds = wf.get_node("sub_01_wf.pet_ses_01_trc_18FSYNTH_wf.sources_ds_coreg_petref")
    assert "bids::sub-01/anat/sub-01_desc-preproc_T1w.nii.gz" in [
        getattr(ds.inputs, f"in{i}") for i in range(1, 4)
    ]


def test_reused_anatomy_expands_into_an_empty_output_directory(
    synthetic_bids, source_study, tmp_path
):
    """The graph of a first reuse run expands before the copy has written anything: the
    copied template mask reaches the report figures through the graph, not as a path
    that must already exist (Nipype checks file inputs while it removes identity nodes)."""
    from nipype.pipeline.engine.utils import generate_expanded_graph

    _needs_template()
    wf, _ = _build(synthetic_bids, tmp_path, "--anat-derivatives", str(source_study))
    out = tmp_path / "out"
    assert not (out / "sub-01/anat/sub-01_desc-template_mask.nii.gz").exists()
    assert "template_mask" in wf.get_node("sub_01_wf.anat_wf.anat_reuse").inputs.outputs
    generate_expanded_graph(wf._create_flat_graph())


def test_run_anatomy_sidecars_record_checksum(synthetic_bids, tmp_path):
    from monkeybiz.utils.checksum import image_content_sha256

    _needs_template()
    wf, plan = _build(synthetic_bids, tmp_path)
    checksum = image_content_sha256(plan.subjects["01"].t1w)
    for sink in (
        "ds_t1w_preproc",
        "ds_t1w_mask",
        "ds_dseg",
        "ds_anat2std_xfm",
        "ds_atlas_CHARM2",
        "ds_refmorph_wholegm",
    ):
        node = wf.get_node(f"sub_01_wf.anat_wf.{sink}")
        assert node.interface._metadata["SourceT1wChecksum"] == checksum, sink


@pytest.mark.parametrize("case", ["no_pet", "flag"])
def test_anat_only_builds_no_pet_workflow(case, synthetic_bids, no_pet, tmp_path):
    _needs_template()
    bids, extra = (no_pet, ()) if case == "no_pet" else (synthetic_bids, ("--anat-only",))
    wf, _ = _build(bids, tmp_path, *extra)
    names = wf.list_node_names()
    assert not any(".pet_" in n for n in names)
    assert "sub_01_wf.anat_wf.anat_preproc_wf.outputnode" in names
    log = wf.get_node("sub_01_wf.log_anatonly")
    assert log.inputs.out_file == str(tmp_path / "out/sub-01/log/warnings.json")
    assert log.inputs.stage_roots == ["anat_wf"]


def _source_made_with_other_species_layer(source_study, tmp_path) -> None:
    """Record, in the source description, a species definition that differs from this run's
    (a copy of the bundled cynomolgus.yaml with an older semiovale erosion)."""
    from monkeybiz.conf.loader import CONF_DIR

    text = (CONF_DIR / "species" / "cynomolgus.yaml").read_text()
    assert "erode_mm: 1.2" in text
    other = tmp_path / "cynomolgus_old.yaml"
    other.write_text(text.replace("erode_mm: 1.2", "erode_mm: 0.5"))
    old = load_config(other)
    desc_file = source_study / "derivatives" / "monkeybiz" / "dataset_description.json"
    desc = json.loads(desc_file.read_text())
    desc["ConfigFiles"] = [f.to_dict() for f in old.config_files]
    desc_file.write_text(json.dumps(desc))


def test_species_layer_change_rebuilds_the_reference_masks(synthetic_bids, source_study, tmp_path):
    """A source made with another species layer is still reused, but its
    reference masks are not copied: the run rebuilds them (and says so)."""
    from monkeybiz.utils.anat_reuse import planned_files, species_definition_change

    _source_made_with_other_species_layer(source_study, tmp_path)
    study = load_source_study(source_study)
    change = species_definition_change(study, None, CFG)
    assert "cynomolgus_old.yaml" in change and "differs from this subject's" in change
    plan = _plan(synthetic_bids)
    match_plan(plan, [source_study], CFG, ATLASES, REFS)
    match = plan.subjects["01"].anat_reuse
    assert match is not None and match.species_change == change
    planned = [src.name for src, _ in planned_files(match, tmp_path / "out", "01")]
    assert planned and not any("desc-ref" in n for n in planned)
    assert any("desc-preproc_T1w" in n for n in planned)

    # The copy leaves out the reference masks and the source's reference-mask QC, and
    # warns (a real warning stage, not the anat_reuse note).
    warnings_dir = tmp_path / "log" / "warnings"
    copy_anat_derivatives(match, tmp_path / "out", "01", warnings_dir)
    assert not list((tmp_path / "out" / "sub-01" / "anat").glob("*desc-ref*"))
    assert not (warnings_dir / "anat_wf.refmasks_wf.json").exists()
    assert not (warnings_dir.parent / "qc" / "anat_wf.refmasks_wf.json").exists()
    entries = json.loads((warnings_dir / "anat_wf.anat_reuse.json").read_text())
    assert [e["stage"] for e in entries] == ["anat_reuse", "species_layer"]
    assert "reference masks were rebuilt" in entries[1]["message"]


def test_species_layer_change_without_rebuild_inputs_refuses(
    synthetic_bids, source_study, tmp_path
):
    _source_made_with_other_species_layer(source_study, tmp_path)
    (source_study / "derivatives/monkeybiz/sub-07/anat/sub-07_label-WM_probseg.nii.gz").unlink()
    plan = _plan(synthetic_bids)
    match_plan(plan, [source_study], CFG, ATLASES, REFS)
    sub = plan.subjects["01"]
    assert sub.anat_reuse is None
    (note,) = sub.anat_notes
    assert "species definition" in note and "cannot be rebuilt" in note
    assert "label-WM_probseg" in note and note.endswith("not used")


def test_unchanged_species_layer_copies_the_reference_masks(synthetic_bids, source_study):
    from monkeybiz.utils.anat_reuse import species_definition_change

    assert species_definition_change(load_source_study(source_study), None, CFG) == ""
    plan = _plan(synthetic_bids)
    match_plan(plan, [source_study], CFG, ATLASES, REFS)
    assert plan.subjects["01"].anat_reuse.species_change == ""


def test_reuse_with_a_changed_species_layer_builds_the_reference_masks(
    synthetic_bids, source_study, tmp_path
):
    _needs_template()
    _source_made_with_other_species_layer(source_study, tmp_path)
    wf, _ = _build(synthetic_bids, tmp_path, "--anat-derivatives", str(source_study))
    names = wf.list_node_names()
    assert "sub_01_wf.anat_wf.anat_reuse" in names
    assert not any(".anat_preproc_wf." in n for n in names)  # the anatomy is still reused
    assert any(n.startswith("sub_01_wf.anat_wf.refmasks_wf.") for n in names)
    for ref in REFS:
        assert f"sub_01_wf.anat_wf.ds_refmask_{ref}" in names
    reuse = wf.get_node("sub_01_wf.anat_wf.anat_reuse")
    assert reuse.inputs.outputs["refs"] == []
    assert reuse.inputs.match["species_change"]
    # The rebuilt masks start from the reused segmentation and template transform.
    anat = wf.get_node("sub_01_wf.anat_wf")
    edges = {(u.name, v.name): d["connect"] for u, v, d in anat._graph.edges(data=True)}
    refmasks_in = [c for (u, v), c in edges.items() if u == "anat_reuse" and v == "refmasks_wf"]
    connected = {dst for conns in refmasks_in for _, dst in conns}
    assert {"inputnode.t1w_preproc", "inputnode.dseg", "inputnode.probseg"} <= connected


def test_versionless_checksum_cache_is_recomputed(source_study, monkeypatch):
    """A cache without the current checksum ``version`` is not trusted: it is
    recomputed and rewritten with the version."""
    from monkeybiz.utils.checksum import CHECKSUM_VERSION

    cache = source_study / "derivatives" / "monkeybiz" / anat_reuse.CACHE_NAME
    study = load_source_study(source_study)
    fresh = source_checksums(study)
    entries = json.loads(cache.read_text())["t1w"]
    stale = {k: {**v, "sha256": "0" * 64} for k, v in entries.items()}
    cache.write_text(json.dumps({"t1w": stale}))  # no version
    calls = []
    real = anat_reuse.image_content_sha256
    monkeypatch.setattr(anat_reuse, "image_content_sha256",
                        lambda p: calls.append(p) or real(p))  # fmt: skip
    assert source_checksums(study) == fresh
    assert len(calls) == len(entries)  # every entry recomputed
    rewritten = json.loads(cache.read_text())
    assert rewritten["version"] == CHECKSUM_VERSION == 2
    assert {v["sha256"] for v in rewritten["t1w"].values()} == set(fresh.values())
    calls.clear()
    assert source_checksums(study) == fresh and calls == []  # versioned: read from cache
