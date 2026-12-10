"""Citation boilerplate assembly (monkeybiz/utils/boilerplate.py)."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest
from nipype.pipeline import engine as pe

from monkeybiz.conf import load_config
from monkeybiz.utils.boilerplate import (
    anat_desc,
    anat_section,
    citation_bib,
    coreg_desc,
    hmc_ants_desc,
    hmc_freesurfer_desc,
    hmc_off_desc,
    pet_section,
    petref_desc,
    render_citation,
    sections,
    strip_tags,
    surrogate_desc,
    visit_desc,
    with_surrogate,
)
from tests.surrogate_helpers import example_record

CFG = load_config("cynomolgus")
WAIVER = "### Copyright Waiver"


def check_prose(text: str) -> None:
    """The style rules every rendering obeys (module docstring of boilerplate.py); the
    assembly tags of a function's output are removed first."""
    text = strip_tags(text)
    assert "{" not in text and "}" not in text, "unformatted placeholder"
    assert "  " not in text, "double space"
    assert "\u2014" not in text, "em-dash"
    assert "``" not in text, "double backticks"
    assert not re.search(r"\ba (8|11|18|8\d|8\d\d)\b", text), "article error (a 8)"
    assert not re.search(r"\ban (?!8|11|18)\d", text), "article error (an 4)"
    assert not re.search(r"\b1 (degrees|frames|iterations|starts)\b", text), "plural after 1"
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    for para in paragraphs:
        assert "\n" not in para.strip(), f"hard line break inside a paragraph: {para[:80]}"
        assert not para.startswith(": "), "definition-list artefact"
    assert len(paragraphs) == len(set(paragraphs)), "repeated paragraph"


def test_sections_render_without_placeholders():
    assert {"Heading", "Brain extraction", "CT registration", "CT clip", "Surrogate anatomy",
            "Reference regions"} <= set(sections("anat.md"))  # fmt: skip
    assert {"Heading", "HMC, ANTs engine", "HMC off", "Coregistration", "TACs",
            "PET-to-CT assert"} <= set(sections("pet.md"))  # fmt: skip
    for text in (anat_section(CFG, ct=True, atlas_labels=["CHARM2", "SARM3", "tissue"],
                              ref_names=["cerebellum", "wholegm", "semiovale", "wholegmp50"]),
                 anat_section(CFG, reused_version="0.0.1", atlas_labels=["tissue"]),
                 coreg_desc(CFG, True), coreg_desc(CFG, False),
                 surrogate_desc(example_record(), CFG),
                 surrogate_desc({**example_record(), "Bridge": "ct-to-ct",
                                 "Transform": "affine", "RankBy": "dice"}, CFG)):  # fmt: skip
        check_prose(text)
    # The PET-to-CT sentence follows settings.ct.frame_of_reference; no PET brain mask.
    for mode, phrase in (("assert", "the headers were trusted"),
                         ("identity", "share the scanner's frame of reference"),
                         ("register", "rigid registration of the time-weighted average")):
        text = coreg_desc(CFG.with_overrides(**{"settings.ct.frame_of_reference": mode}), True)
        assert phrase in text
        assert "PET brain mask" not in text
    text = anat_desc(CFG, ct=True)
    assert "Macaca fascicularis" in text and "[@atropos]" in text and "[@n4]" in text


def test_numbers_follow_the_settings():
    """Every number comes from a setting or species value: changing one changes the text."""
    cfg = CFG.with_overrides(**{
        "settings.ct.bone_threshold_hu": 450, "settings.ct.bone_threshold_fallback_hu": [350],
        "species.brain_mask_refinement.ct_closing_mm": 7,
        "species.normalisation.brain_extraction.fixed_mask_dilation_mm": 4,
        "species.brain_mask_refinement.max_change_frac": 0.3,
        "species.ct_morphology.min_skull_brain_dice": 0.75,
    })  # fmt: skip
    text = anat_desc(cfg, ct=True)
    assert "voxels above 450 HU, lowered in turn to 350 HU" in text
    assert "closed with a radius of 7 mm" in text
    assert "template brain mask dilated by 4 mm" in text
    assert "at most 30 % of the mask's voxels" in text
    assert "Dice coefficient below 0.75" in text
    assert "allowed to remove more than 30 % of the mask" in text
    assert "When the carried template brain mask was above the widened volume range" in text
    assert "the volume-ratio test was not applied" in text


def test_brain_extraction_describes_search_retry_and_pick():
    text = anat_desc(CFG, ct=False)
    assert "`antsAI` search" in text and "top 50 mm of the head" in text
    assert ("from the head registration's own affine (when the head registration had given "
            "a brain mask) and from 5 further starts, displaced from the crop centre") in text
    assert "mm" not in text.split("displaced from the crop centre")[0].split("repeated")[-1]
    assert "Dice coefficient below 0.75" in text
    assert ("outside 40.5 to 99 mL: the plausible brain volume for *Macaca fascicularis*, "
            "45 to 90 mL, widened by 10 %") in text
    assert "outside 0.8 to 1.05" in text
    assert "best masked mutual information with the template brain" in text
    # the antsAI parameters in words; only the searched translation axes are named
    assert "rotation step of 15 degrees over an arc of 36 degrees about each axis" in text
    assert ("translation step of 10 mm over a range of 20 mm along the anterior-posterior "
            "and superior-inferior axes") in text
    assert "orientation check" not in text  # header mode
    assert "two steps" not in text and "cranial cavity" not in text  # no CT: no clip
    auto = anat_desc(CFG.with_overrides(**{"settings.t1w_orientation": "auto"}))
    assert "24 rotations" in auto and "margin of at least 0.03" in auto
    assert "started from the head pose that the check had found" in auto
    assert "without the check's pose was also tried" in auto
    assert auto.count("T1-weighted (T1w)") == 1
    none = CFG.with_overrides(
        **{"species.normalisation.brain_extraction.initialisation.retry_offsets_mm": []})
    assert "further starts" not in anat_desc(none)


def test_ct_clip_and_registration_check():
    text = anat_desc(CFG, ct=True)
    assert "refined in two steps" in text and "In the second step" in text
    assert ("For the clip, and in sessions with PET for the PET coregistration below, each CT "
            "was registered") in text
    # the two steps, then the registration the clip uses; the two skull interiors told apart
    assert text.index("In the first step") < text.index("In the second step") < text.index(
        "For the clip, and in sessions")
    assert "without the lower fallback thresholds of the registration's skull interior" in text
    # the closed interior goes onto the T1w before the cavity is cut from it
    assert text.index("which was carried onto the T1w") < text.index("foramen magnum")
    assert "The clip was not applied when the CT-to-T1w registration failed its check" in text
    assert "recorded with the CT-to-T1w transform" in text
    assert "foramen magnum" in text and "geodesic distance of 16 mm" in text
    # the anatomy-only CT: the PET voxel stand-in is said
    assert "voxel size of 1.2 mm" in anat_desc(CFG, ct=True, ct_no_pet=True)
    assert "voxel size of 1.2 mm" not in text
    no_cavity = CFG.with_overrides(**{"species.brain_mask_refinement.cavity_opening_mm": 0})
    assert "foramen magnum" not in anat_desc(no_cavity, ct=True)


def test_orientation_check_and_ct_starts_in_the_methods():
    """Both are options: the default methods text has neither; the opt-in values
    (--t1w-orientation auto, --ct-starts rotated) add their sentences."""
    header = anat_desc(CFG, ct=True)
    assert "24 rotations" not in header and "The T1-weighted (T1w) image was corrected" in header
    assert "rotated by" not in header
    cfg = CFG.with_overrides(**{"settings.t1w_orientation": "auto",
                                "settings.ct.registration_starts": "rotated"})  # fmt: skip
    text = anat_desc(cfg, ct=True)
    assert ("from 4 further starts rotated by -60, -30, 30 and 60 degrees about the left-right "
            "axis") in text
    assert "improved on its metric value by less than 0.002" in text
    none = cfg.with_overrides(**{"settings.ct.t1w_start_rotations_deg": []})
    assert "further starts rotated" not in anat_desc(none, ct=True)


def test_segmentation_variants():
    assert "fallback was recorded" in anat_desc(CFG)
    forced = anat_desc(CFG.with_overrides(**{"species.force_atropos": True}))
    assert "kept whatever its GM fraction" in forced and "fallback" not in forced
    assert "without Atropos" in anat_desc(CFG, use_atropos=False)


def test_reference_regions_in_words():
    """Each region named once, in words from the species definition, with its name."""
    text = anat_section(CFG, ref_names=["cerebellum", "wholegm", "semiovale", "wholegmp50"])
    assert ("The cerebellar grey matter region (`cerebellum`) was label 251 (cerebellar "
            "cortex)") in text
    assert "(`wholegm`) was the GM label of the subject's tissue segmentation" in text
    assert "(`semiovale`) was approximated by the voxels with a subject WM probability" in text
    assert "(`wholegmp50`) was the set of voxels whose subject GM probability" in text
    assert "(cerebellum, wholegm" not in text
    check_prose(text)


def test_hmc_paragraphs():
    """The ANTs paragraph follows init_frame_fix; the FreeSurfer one PETPrep's policy."""
    iterated = hmc_ants_desc(CFG)
    fixed = hmc_ants_desc(
        CFG.with_overrides(**{"settings.hmc.init_frame_fix": True, "settings.hmc.init_frame": 2})
    )
    for text in (iterated, fixed):
        check_prose(text)
        assert "[@mri_robust_template]" in text and "implemented with ANTs alone" in text
    n_iter = CFG.settings.hmc.ants.iterations
    assert f"repeated for {n_iter} iterations in total" in iterated
    assert "highest uptake" in iterated and "Mattes mutual information" in iterated
    assert "kept as the template throughout" in fixed and "the 3rd of these frames" in fixed
    assert "3.5 mm FWHM" in iterated and "20 %" in iterated
    fs = hmc_freesurfer_desc(CFG, fixed=True, subsample_threshold=128, fixed_by_policy=True)
    check_prose(fs)
    assert "memory policy" in fs and "subsampling above 128" in fs
    off = strip_tags(hmc_off_desc(CFG, 4))
    assert off.startswith("Head motion correction was not applied") and "4 frames" in off
    assert "1 frame after" in hmc_off_desc(CFG, 1)
    affine = coreg_desc(CFG.with_overrides(**{"settings.coreg.dof": "affine"}), False)
    assert "scale factors of the affine transform were recorded" in affine
    from monkeybiz.utils.boilerplate import atlases_desc

    assert "CHARM level 2 [@nmt2] atlas of NMT31Sym was carried" in atlases_desc(CFG, ["CHARM2"])
    assert "[@ants, RRID:SCR_004757]" in header_desc_text()


def header_desc_text() -> str:
    from monkeybiz.utils.boilerplate import header_desc

    return header_desc()


def test_petref_and_pet_section():
    assert "all frames of the uncorrected series" in petref_desc("twa", False, 10)
    window = petref_desc("twa-window", True, 10, [0, 5])
    assert "motion-corrected" in window and "between 0 and 5 min after injection" in window
    assert "single frame" in petref_desc("twa", False, 1)
    one = render_citation([pet_section(["First.", "Second."])])
    assert one.startswith("### PET data preprocessing\n\nEach PET run was processed as "
                          "follows. First.")


def test_surrogate_paragraph():
    anat = anat_section(CFG, ct=True)
    text = render_citation([with_surrogate(anat, example_record(), CFG, "03")])
    check_prose(text)
    paragraphs = text.split("\n\n")
    assert paragraphs[0] == "### Anatomical data preprocessing"
    assert paragraphs[1].startswith("One subject (sub-03) had no MR image of its own")
    assert "similarity transform (rigid with one global scale; scale 0.962)" in text
    assert "Dice coefficient of at least 0.8" in paragraphs[1]
    assert "T1w" not in paragraphs[1]  # the section defines the abbreviation after it
    assert text.count("T1-weighted (T1w)") == 1
    assert "sub-07" not in text
    assert "orientation check" not in paragraphs[1]
    auto = CFG.with_overrides(**{"settings.t1w_orientation": "auto"})
    assert "not applied to the surrogate image" in surrogate_desc(example_record(), auto)


def test_visit_desc_walks_plain_workflows_once():
    top = pe.Workflow(name="top")
    a, b = pe.Workflow(name="a"), pe.Workflow(name="b")
    top.__desc__, a.__desc__, b.__desc__ = "Top.", "Same.\n\nOwn A.", "Same."
    top.__postdesc__ = "End."
    inner = pe.Workflow(name="inner")
    inner.__desc__ = "Inner."
    a.add_nodes([inner])
    top.add_nodes([a, b])
    assert visit_desc(top) == "Top.\n\nSame.\n\nOwn A.\n\nInner.\n\nEnd.\n"


def test_visit_desc_puts_the_waiver_last():
    from monkeybiz.utils.boilerplate import COPYRIGHT_POSTDESC

    top = pe.Workflow(name="top")
    one, two = pe.Workflow(name="one"), pe.Workflow(name="two")
    one.__desc__, two.__desc__ = "Head.\n\nOne.", "Head.\n\nTwo."
    one.__postdesc__ = two.__postdesc__ = COPYRIGHT_POSTDESC
    top.add_nodes([one, two])
    text = visit_desc(top)
    assert text.index("Two.") < text.index(WAIVER)
    assert text.count(WAIVER) == 1 and text.rstrip().endswith("### References")


def _subject_parts(cfg, *, ct: bool, runs: list[int], surrogate: str | None = None):
    """The text parts of one subject as its workflows write them (``runs``: the frame
    counts of its PET runs)."""
    from monkeybiz.utils.boilerplate import (
        COPYRIGHT_POSTDESC,
        header_desc,
        pet_postdesc,
    )

    anat = anat_section(cfg, ct=ct, atlas_labels=["CHARM2", "tissue"],
                        ref_names=["cerebellum", "wholegm"])  # fmt: skip
    if surrogate:
        anat = with_surrogate(anat, example_record(), cfg, surrogate)
    parts = [header_desc(), anat]
    for n_frames in runs:
        drift = hmc_off_desc(cfg, 4 if n_frames > 1 else None)
        parts += [pet_section([petref_desc("twa", False, n_frames), drift,
                               coreg_desc(cfg, ct)]), pet_postdesc()]  # fmt: skip
    return parts + [COPYRIGHT_POSTDESC]


def test_mixed_subjects_read_as_one_methods_section(tmp_path):
    """Subjects that differ (a CT or not, a surrogate T1w or not, one run or two, one
    single-frame run), written in two passes as a run with a surrogate writes them: one
    heading per section, every paragraph in its section, each role once in the wording
    that holds for every subject, nothing after the resampling paragraph but the waiver."""
    from monkeybiz.utils.boilerplate import write_citation

    def wf_of(parts):
        top = pe.Workflow(name="run")
        top.__desc__ = "\n\n".join(parts)
        return top

    first = (_subject_parts(CFG, ct=True, runs=[10])
             + _subject_parts(CFG, ct=False, runs=[10, 1]))  # fmt: skip
    second = _subject_parts(CFG, ct=True, runs=[10], surrogate="03")
    text = render_citation(first + second)
    check_prose(text)
    assert "<!--" not in text
    paragraphs = text.split("\n\n")
    anat, pet = (paragraphs.index("### Anatomical data preprocessing"),
                 paragraphs.index("### PET data preprocessing"))  # fmt: skip
    waiver = paragraphs.index(WAIVER)
    resampling = next(i for i, p in enumerate(paragraphs) if p.startswith("All resamplings"))
    assert paragraphs[0].startswith("Results included") and 0 < anat < pet < resampling
    assert resampling == waiver - 1  # nothing after it but the waiver
    assert text.count("### Anatomical") == text.count("### PET") == 1
    assert paragraphs[anat + 1].startswith("One subject (sub-03) had no MR image")
    anatomy_words = ("refined", "clipped", "normalised", "Atropos", "Reference regions")
    assert not any(w in p for p in paragraphs[pet:] for w in anatomy_words)
    # the wording that holds for every subject, and never both of a contradicting pair
    assert "refined in up to two steps" in text and "when the subject had a CT" in text
    assert "refined in two steps" not in text and "The refinement was used only" not in text
    assert paragraphs[pet + 1].startswith("Each PET run was processed as follows.")
    assert "The subject's PET run" not in text
    assert "For a PET run with a CT acquired in the same session" in text
    assert "The registration was initialised by the CT acquired" not in text
    assert "Without CT initialisation" in text
    assert "For a PET run with a CT, the PET-to-CT transform" in text
    assert text.index("Without CT initialisation") < text.index("The change between the initial")
    assert "A PET image with a single frame served as its own reference image" in text
    assert "up to 4 frames" in text
    assert text.count("Each CT was registered") + text.count("For the clip, and in sessions") == 1

    # written in two passes, as the surrogate subjects' pass 3 adds to pass 1
    write_citation(wf_of(first), tmp_path)
    write_citation(wf_of(second), tmp_path, merge=True)
    assert (tmp_path / "CITATION.md").read_text() == text


def test_citation_bib_keeps_cited_petprep_entries_and_ours():
    bib = citation_bib("Nipype (@nipype1) and ANTs [@ants] from TemplateFlow [@templateflow].")
    assert "@article{nipype1," in bib and "@article{ants," in bib
    assert "@article{templateflow," in bib
    assert "@article{fmriprep1," not in bib  # not cited
    for key in ("nmt2", "sarm", "atropos"):
        assert bib.count(f"@article{{{key},") == 1
    assert "@article{charm," not in bib  # CHARM is cited as nmt2 (one Jung et al. 2021 entry)


def test_every_cited_key_has_an_entry():
    """Every [@key] and (@key) of every rendering resolves in CITATION.bib."""
    from monkeybiz.utils.boilerplate import _CITE, atlases_desc, header_desc

    texts = [header_desc(), anat_section(CFG, ct=True, atlas_labels=["CHARM2", "SARM3"],
                                         ref_names=["cerebellum"]),
             hmc_ants_desc(CFG), hmc_freesurfer_desc(CFG, False)]  # fmt: skip
    markdown = "\n\n".join(texts)
    bib = citation_bib(markdown)
    for key in set(_CITE.findall(markdown)):
        assert f"{{{key}," in bib, key
    atlases = atlases_desc(CFG, ["CHARM2", "SARM2", "tissue"])
    assert "CHARM level 2 [@nmt2] and SARM level 2 [@sarm] atlases" in atlases


# --------------------------------------------------------------------------------------
# Whole runs: the built workflow's text for a representative set of option combinations
# --------------------------------------------------------------------------------------


def _needs_template():
    from monkeybiz.utils.templates import template_path

    tpl = CFG.species.template
    try:
        template_path(CFG, tpl.t1w, tpl.registration_res_index)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


def _variant(synthetic_bids: Path, tmp_path: Path, *, no_ct=False, no_pet=False,
             two_runs=False) -> Path:  # fmt: skip
    root = Path(shutil.copytree(synthetic_bids, tmp_path / "bids"))
    ses = root / "sub-01/ses-01"
    if no_ct:
        shutil.rmtree(ses / "ct")
    if no_pet:
        shutil.rmtree(ses / "pet")
    if two_runs:
        for f in sorted((ses / "pet").iterdir()):
            if "_pet." in f.name:
                shutil.copy(f, f.with_name(f.name.replace("_pet.", "_run-2_pet.")))
                f.rename(f.with_name(f.name.replace("_pet.", "_run-1_pet.")))
    return root


def _render(bids: Path, tmp_path: Path, *extra: str) -> str:
    from monkeybiz import config
    from monkeybiz.cli.parser import parse_args
    from monkeybiz.cli.run import plan_run
    from monkeybiz.workflows.base import init_monkeybiz_wf

    parse_args([str(bids), str(tmp_path / "out"), "participant",
                "-w", str(tmp_path / "work"), *extra])  # fmt: skip
    config.from_dict({}, init=("execution", "monkeybiz"))
    config.from_dict({}, init=("nipype",))
    plan, _ = plan_run(config.monkeybiz.layers)
    config.monkeybiz.layers, _ = config.monkeybiz.layers.write_settings(config.execution.log_dir)
    try:
        return visit_desc(init_monkeybiz_wf(config.monkeybiz.layers, plan))
    finally:
        config.reset()


#: name -> (dataset variant, command-line options, expected phrases, absent phrases)
COMBINATIONS = {
    "default": ({}, [], ["PET data preprocessing", "Head motion correction was not applied",
                         "refined in two steps", "PET-to-CT transform was taken from the image",
                         "kBq/mL", "all frames of the uncorrected series"],
                ["24 rotations", "further starts rotated", "Without CT initialisation"]),
    "early_window": ({}, ["--petref", "twa-window", "--twa-window", "0", "5",
                        "--t1w-orientation", "auto", "--ct-starts", "rotated"],
                   ["24 rotations", "between 0 and 5 min after injection",
                    "further starts rotated by -60, -30, 30 and 60 degrees"], []),
    "anatomy only": ({"no_pet": True}, [],
                     ["For the clip, and in sessions with PET", "voxel size of 1.2 mm",
                      "Reference regions"],
                     ["PET data preprocessing", "All resamplings"]),
    "no CT": ({"no_ct": True}, ["--hmc"],
              ["Without CT initialisation", "Head motion was estimated", "motion-corrected"],
              ["CT was registered", "CT registered", "cranial cavity", "head drift"]),
    "no CT init": ({}, ["--no-ct-init", "--coreg-dof", "affine"],
                   ["Without CT initialisation", "For the clip, and in sessions with PET",
                    "The PET-to-T1w registration was affine rather than rigid"],
                   ["PET-to-CT transform"]),
    "two runs, FreeSurfer HMC": ({"two_runs": True}, ["--hmc", "--hmc-engine", "freesurfer"],
                                 ["Each PET run was processed", "PETPrep's robust-template"],
                                 ["head drift"]),
    "probability region, no Atropos": ({}, ["--ref-mask-name", "wholegmp50", "--no-atropos"],
                                       ["(`wholegmp50`)", "without Atropos"],
                                       ["(`cerebellum`)"]),
}


@pytest.mark.parametrize("name", list(COMBINATIONS))
def test_rendered_methods_read_as_one_section(name, synthetic_bids, tmp_path):
    """The whole CITATION text of a built run, for each option combination: the style
    rules hold, every expected paragraph is there and no paragraph of another option."""
    _needs_template()
    variant, flags, present, absent = COMBINATIONS[name]
    text = _render(_variant(synthetic_bids, tmp_path, **variant), tmp_path, *flags)
    check_prose(text)
    assert "<!--" not in text
    assert text.startswith("Results included in this manuscript")
    assert text.count(WAIVER) == 1 and text.rstrip().endswith("### References")
    assert text.index("### Anatomical data preprocessing") < text.index(WAIVER)
    if "PET data preprocessing" in text:
        assert text.index("### Anatomical") < text.index("### PET data preprocessing")
    for phrase in present:
        assert phrase in text, phrase
    for phrase in absent:
        assert phrase not in text, phrase
    # said once: HMC off, the units, each reference region's name
    assert text.count("Head motion correction was not applied") <= 1
    assert text.count("reported in kBq/mL") <= 1
    for ref in ("cerebellum", "wholegm", "semiovale"):
        assert text.count(f"(`{ref}`)") <= 1
