"""The subject report: config, reportlet names, and assembly on a small fake output.

The fake output is a crashed session with reused anatomy: tiny images, the three session
logs (partial, one crash file), a configuration snapshot, TSV derivatives. The report is
assembled with the figures rebuilt from those derivatives (``--reports-only``), so every
reportlet path runs except the template normalisation (no template here) and the head
motion figures (HMC off: no Head motion section; a variant with HMC on checks it).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import toml
import yaml

from monkeybiz.reports.core import REPORT_SPEC, REPORTLETS

SECTIONS = [
    "Summary", "Surrogate anatomy", "Anatomical", "Head motion", "Coregistration",
    "Atlases in PET space", "Time-activity curves", "Diagnostics", "Methods", "Errors",
]  # fmt: skip


def _queries() -> list[dict]:
    spec = yaml.safe_load(REPORT_SPEC.read_text())
    return [r["bids"] for s in spec["sections"] for r in s["reportlets"] if "bids" in r]


def _matches(query: dict, entities: dict) -> bool:
    wanted = {k: v for k, v in query.items() if k not in ("datatype", "regex_search",
                                                          "extension")}  # fmt: skip
    ents = {k: (".*" if v == "<template>" else v) for k, v in entities.items()}
    return wanted == ents


def test_config_sections_in_order():
    spec = yaml.safe_load(REPORT_SPEC.read_text())
    assert spec["package"] == "monkeybiz"
    assert [s["name"] for s in spec["sections"]] == SECTIONS
    customs = [r.get("custom") for s in spec["sections"] for r in s["reportlets"]]
    assert "boilerplate" in customs and "errors" in customs
    for query in _queries():
        assert query["datatype"] == "figures"


def test_no_carpet_or_confound_correlation_figure():
    """The report has neither a carpet plot nor a confound
    correlation figure, in the config or in the reportlet list."""
    text = REPORT_SPEC.read_text().lower()
    assert "carpet" not in text and "confoundcorr" not in text
    for spec in REPORTLETS.values():
        assert spec["entities"].get("desc") not in ("carpetplot", "confoundcorr")


def test_every_queried_reportlet_exists_in_code():
    queries = _queries()
    for query in queries:
        hits = [n for n, spec in REPORTLETS.items() if _matches(query, spec["entities"])]
        assert len(hits) == 1, (query, hits)
    for name, spec in REPORTLETS.items():  # and every reportlet is in the report
        assert any(_matches(q, spec["entities"]) for q in queries), name


def test_workflow_reportlets_have_sinks():
    """Every ``workflow`` reportlet is written by a sink of monkeybiz.workflows.reports."""
    source = (Path(__file__).parent.parent / "monkeybiz/workflows/reports.py").read_text()
    names = set(re.findall(r'(?:pet_file|t1w),\s*"(\w+)"', source))
    made = {n for n, s in REPORTLETS.items() if s["made"] == "workflow"}
    assert made == names, made ^ names


def _img(path: Path, data: np.ndarray, zoom: float = 2.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.Nifti1Image(data, np.diag([zoom, zoom, zoom, 1.0])).to_filename(path)
    return path


def _tsv(path: Path, header: list[str], rows: list[list]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["\t".join(header)] + ["\t".join(str(v) for v in r) for r in rows]
    path.write_text("\n".join(lines) + "\n")
    return path


RUN = "20260927-000000_00000000-0000-0000-0000-000000000000"
CRASH = """Node: monkeybiz_0_1_wf.sub_01_wf.pet_ses_01_trc_X_wf.ct_coreg_wf.squeeze_ct
Working directory: /work/monkeybiz_0_1_wf/sub_01_wf/pet_ses_01_trc_X_wf/ct_coreg_wf/squeeze_ct

Node inputs:

in_file = /bids/sub-01/ses-01/ct/sub-01_ses-01_ct.nii.gz

Traceback (most recent call last):
  File "squeeze.py", line 1, in squeeze
nibabel.filebasedimages.ImageFileError: Cannot work out file type of "ct.nii.gz"
"""


@pytest.fixture
def fake_output(tmp_path) -> Path:
    """A crashed, reused-anatomy output of sub-01 ses-01 (see the module docstring)."""
    out = tmp_path / "out"
    rng = np.random.default_rng(0)
    shape = (24, 24, 20)
    head = np.zeros(shape, dtype=np.float32)
    head[4:20, 4:20, 3:17] = 100 + rng.normal(0, 5, (16, 16, 14))
    brain = np.zeros(shape, dtype=np.uint8)
    brain[7:17, 7:17, 5:15] = 1
    dseg = brain.copy()
    dseg[9:15, 9:15, 7:13] = 2
    dseg[11:13, 11:13, 9:11] = 3
    anat = out / "sub-01" / "anat"
    _img(anat / "sub-01_desc-preproc_T1w.nii.gz", head)
    _img(anat / "sub-01_desc-brain_mask.nii.gz", brain)
    _img(anat / "sub-01_dseg.nii.gz", dseg.astype(np.int16))
    _tsv(anat / "sub-01_desc-preproc_seg-phantom_dseg.tsv", ["index", "name"],
         [[1, "cortex"], [2, "white"], [3, "core"]])  # fmt: skip
    (anat / "sub-01_desc-preproc_T1w.json").write_text(json.dumps({
        "Sources": ["bids:raw:sub-01/anat/sub-01_T1w.nii.gz"], "SourceT1wChecksum": "abc123"}))

    prefix = "sub-01_ses-01_trc-X"
    pet = out / "sub-01" / "ses-01" / "pet"
    _img(pet / f"{prefix}_desc-hmc_petref.nii.gz", head)
    (pet / f"{prefix}_desc-hmc_petref.json").write_text(json.dumps({
        "PetrefStrategy": "twa-window", "PetrefWindowMin": [0.0, 5.0], "Sources": []}))
    _img(pet / f"{prefix}_space-T1w_desc-coreg_petref.nii.gz", head)
    _img(pet / f"{prefix}_desc-preproc_seg-phantom_dseg.nii.gz", dseg.astype(np.int16))
    _img(pet / f"{prefix}_label-wholegm_desc-ref_mask.nii.gz", (dseg == 1).astype(np.uint8))
    n = 4
    (pet / f"{prefix}_desc-preproc_pet.json").write_text(json.dumps({
        "FrameTimesStart": [0, 60, 120, 300], "FrameDuration": [60, 60, 180, 300],
        "Units": "Bq/mL", "Sources": []}))  # fmt: skip
    _tsv(pet / f"{prefix}_desc-confounds_timeseries.tsv",
         ["framewise_displacement", "trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"],
         [["n/a", 0, 0, 0, 0, 0, 0], [0.2, 0.1, 0, 0, 0, 0, 0], [0.9, 0.5, 0, 0, 0.01, 0, 0],
          [0.1, 0.4, 0, 0, 0, 0, 0]])  # fmt: skip
    times = [[0, 60], [60, 120], [120, 300], [300, 600]]
    _tsv(pet / f"{prefix}_desc-preproc_seg-phantom_tacs.tsv",
         ["frame_start", "frame_end", "cortex", "white", "core"],
         [[*t, i + 1, i + 2, i + 3] for i, t in enumerate(times)])  # fmt: skip
    (pet / f"{prefix}_desc-preproc_seg-phantom_tacs.json").write_text('{"Units": "kBq/mL"}')
    _tsv(pet / f"{prefix}_label-wholegm_desc-preproc_tacs.tsv",
         ["frame_start", "frame_end", "wholegm"], [[*t, 2 * i] for i, t in enumerate(times)])
    _tsv(pet / f"{prefix}_desc-preproc_seg-phantom_coverage.tsv",
         ["index", "name", "volume-mm3-anat", "volume-mm3-pet", "n-voxels-pet", "coverage-frac"],
         [[1, "cortex", 500, 490, 60, 0.98], [3, "core", 16, 4, 1, 0.25]])  # fmt: skip
    (pet / f"{prefix}_desc-preproc_seg-phantom_coverage.json").write_text(json.dumps({
        "CoverageMinFrac": 0.5, "MinPetVoxels": 10, "Warnings": [
            "phantom: region core (index 3) has 1 PET voxels (4.0 mm3, coverage-frac 0.25 "
            "of 16.0 mm3 in T1w space); thresholds: coverage-frac 0.5, 10 voxels"]}))
    _tsv(pet / f"{prefix}_label-wholegm_desc-ref_coverage.tsv",
         ["index", "name", "volume-mm3-anat", "volume-mm3-pet", "n-voxels-pet", "coverage-frac"],
         [[1, "wholegm", 500, 495, 61, 0.99]])  # fmt: skip
    _img(pet / f"{prefix}_desc-brain_mask.nii.gz", brain)  # the T1w brain mask, PET grid

    run_dir = out / "sub-01" / "log" / RUN
    run_dir.mkdir(parents=True)
    crash = run_dir / "crash-20260927-000001-me-squeeze_ct-abc.txt"
    crash.write_text(CRASH)
    snapshot = {
        "environment": {"version": "0.0.1", "petprep_version": "0.0.10", "hostname": "box",
                        "cpu_count": 8},
        "execution": {"cmdline": "monkeybiz bids out participant --participant-label 01",
                      "work_dir": str(tmp_path / "work"), "output_dir": str(out),
                      "run_uuid": RUN},
        "workflow": {"hmc_off": True, "seg": ["phantom"], "ref_mask_name": ["wholegm"],
                     "level": "full", "ct_init": True},
        "nipype": {"plugin": "MultiProc", "nprocs": 4, "plugin_args": {"maxtasksperchild": 1}},
        "monkeybiz": {
            "species": "synthetic", "config_file": str(tmp_path / "study.json"),
            "config_files": [{"layer": "species", "name": "synthetic",
                              "path": str(tmp_path / "gone.yaml"), "sha256": "0" * 64},
                             {"layer": "config", "path": str(tmp_path / "study.json"),
                              "sha256": "1" * 64},
                             {"layer": "settings", "path": str(out / "logs" / "settings.json"),
                              "sha256": "2" * 64}],
            "layers": {"settings": {"fd_threshold_mm": 0.5, "coverage_min_frac": 0.5,
                                    "min_pet_voxels": 10},
                       "species": {"name": "synthetic", "species_latin": "Macaca synthetica",
                                   "template": {"id": "NOTPL"}}},
        },
    }  # fmt: skip
    (run_dir / "monkeybiz.toml").write_text(toml.dumps(snapshot))

    log = out / "sub-01" / "ses-01" / "log"
    log.mkdir(parents=True)
    wf = "pet_ses_01_trc_X_wf"
    qc = {
        "anat_wf.anat_preproc_wf": {
            "brain_volume": {"brain_volume_ml": 30.0, "brain_volume_ml_range": [45, 100],
                             "within_range": False},
            "jacobian": {"jacobian_min": 0.4, "jacobian_max": 2.2, "frac_outside_0.5_2": 0.01,
                         "jacobian_range": [0.5, 2.0]},
            "segmentation": {"segmentation_method": "template-prior", "gm_fraction": 0.6,
                             "fallback_reason": "Atropos GM fraction 0.9 is implausible",
                             "vessels_mm3": 117.25},
        },
        "anat_wf.anat_reuse": {"ReusedFrom": {"StudyPath": "/studies/A",
                                              "DerivativesPath": "/studies/A/derivatives/mb",
                                              "Subject": "sub-07", "MonkeybizVersion": "0.1"},
                               "SourceT1wChecksum": "abc123", "RawT1w": "sub-07/anat/x.nii.gz"},
        "anat_wf.refmasks_wf": {"wholegm": {"volume_mm3": 500.0, "min_volume_mm3": None}},
        f"{wf}.hmc_wf": {"hmc_applied": False, "reason": "HMC disabled", "n_frames": n},
        f"{wf}.atlases_to_pet_wf": {"phantom": {"n_regions": 2, "n_flagged": 1, "n_absent": 0,
                                                "min_coverage_frac": 0.25}},
    }  # fmt: skip
    (log / "qc.json").write_text(json.dumps(qc))
    (log / "warnings.json").write_text(json.dumps({
        "partial": True, "crash_files": [str(crash)],
        "warnings": [{"stage": "brain_extraction", "message": "Brain volume 30 mL is low"},
                     {"stage": "coverage", "message": "region core covers 25 %"}]}))
    (log / "timings.json").write_text(json.dumps({
        "partial": True, "crash_files": [str(crash)], "run_start": "2026-09-27T00:00:00+02:00",
        "run_wall_s": 125.0, "stages": {
            "anat_wf.anat_preproc_wf": {"wall_s": 100.0, "node_s": 90.0, "nodes": 5,
                                        "cached": 0, "peak_mem_gb": 1.5},
            f"{wf}.ct_coreg_wf": {"wall_s": 3.0, "node_s": 1.0, "nodes": 1, "cached": 0,
                                  "peak_mem_gb": None}}}))  # fmt: skip
    (out / "dataset_description.json").write_text(json.dumps({"Name": "x"}))
    return out


def test_report_of_a_crashed_run_with_reused_anatomy(fake_output):
    from monkeybiz.reports.core import collect_subject, generate_report, rebuild_figures

    logs = collect_subject(fake_output, "01")
    assert logs.run_uuid == RUN and [s.prefix for s in logs.series] == ["sub-01_ses-01_trc-X"]
    written, notes = rebuild_figures(logs)
    names = {p.name for p in written}
    prefix = "sub-01_ses-01_trc-X"
    assert {"sub-01_desc-brain_mask.svg", "sub-01_dseg.svg",
            f"{prefix}_desc-coreg_pet.svg", f"{prefix}_desc-atlasrois_seg-phantom_pet.svg",
            f"{prefix}_desc-tacs_seg-phantom_pet.svg", f"{prefix}_desc-ref_pet.svg"} <= names
    assert f"{prefix}_desc-motion_pet.svg" not in names  # HMC off: no head-motion figure
    assert any("space-NOTPL_T1w.svg: skipped" in n for n in notes), notes

    report = generate_report(fake_output, "01")
    assert report == fake_output / "sub-01.html"
    text = report.read_text()
    for section in SECTIONS:
        present = f'<h1 class="sub-report-title pt-5 ps-4">{section}</h1>' in text
        # HMC off: no Head motion section; an ordinary subject: no Surrogate anatomy one
        assert present is (section not in ("Head motion", "Surrogate anatomy")), section
    assert "Head motion correction was not applied" in text  # one line in the Summary
    assert not (fake_output / "sub-01" / "figures" / f"{prefix}_desc-hmcsummary_pet.html"
                ).exists()  # fmt: skip
    for needle in (
        "This run did not finish",  # summary status
        "monkeybiz bids out participant --participant-label 01",  # command line
        "Brain volume 30 mL is low",  # every warning with its stage
        "brain_extraction",
        "Anatomy reused",  # reused anatomy, with ReusedFrom
        "/studies/A/derivatives/mb",
        "Template-prior fallback",
        "GM fraction, GM / (GM + WM + CSF), vessels excluded",
        "117 mm3",  # The template vessel volume
        "file no longer exists",  # config file checksum check
        "species (synthetic)",  # the species definition by name
        f"config file {fake_output.parent / 'study.json'}",  # the Summary's Settings row
        "effective settings sha256 222222222222",
        "Effective settings (",  # the settings themselves, in the diagnostics
        "region core (index 3) has 1 PET voxels",  # the coverage JSON's warning
        str(logs.crash_files()[0]),  # crash file path in the diagnostics
        "1:40",  # per-stage wall time
        "One or more execution steps failed",  # PETPrep's Errors section
        "Effective configuration",
    ):
        assert needle in text, needle
    for ref in re.findall(r'(?:data|src)="\./([^"]+)"', text):  # every figure resolves
        assert (fake_output / ref).is_file(), ref
    # The TAC panel is an <object> (its hover script runs; an <img> would not run it).
    tacs = f"sub-01/figures/{prefix}_desc-tacs_seg-phantom_pet.svg"
    assert f'<object class="svg-reportlet" type="image/svg+xml" data="./{tacs}"' in text
    svg = (fake_output / tacs).read_text()
    assert svg.count("<title>") == 4 and "<script" in svg  # cortex, white, core, wholegm


IDENTITY_ITK = """#Insight Transform File V1.0
#Transform 0
Transform: AffineTransform_double_3_3
Parameters: 1 0 0 0 1 0 0 0 1 0 0 0
FixedParameters: 0 0 0
"""


def test_roi_panels_flicker_to_the_t1w(fake_output):
    """The atlas and reference-region panels flicker on hover to the T1w on the PET
    grid (``--reports-only`` resamples it through the written ``from-petref_to-T1w``);
    without that transform they show the PET only, with a note."""
    from monkeybiz.reports.core import collect_subject, generate_report, rebuild_figures

    prefix = "sub-01_ses-01_trc-X"
    figures = fake_output / "sub-01" / "figures"
    panels = [figures / f"{prefix}_desc-atlasrois_seg-phantom_pet.svg",
              figures / f"{prefix}_desc-ref_pet.svg"]  # fmt: skip
    _, notes = rebuild_figures(collect_subject(fake_output, "01"))
    assert any("ROI panels show the PET only" in n for n in notes), notes
    assert not any("foreground-svg" in p.read_text() for p in panels)

    pet = fake_output / "sub-01" / "ses-01" / "pet"
    (pet / f"{prefix}_from-petref_to-T1w_mode-image_xfm.txt").write_text(IDENTITY_ITK)
    _, notes = rebuild_figures(collect_subject(fake_output, "01"))
    assert not any("PET only" in n or "failed" in n for n in notes), notes
    for panel in panels:
        svg = panel.read_text()
        assert "@keyframes flickerAnimation" in svg and "<!-- T1w -->" in svg, panel.name
        under, rest = svg.split('class="foreground-svg"')
        assert "<!-- PET -->" in rest and "<!-- T1w -->" in under
    text = generate_report(fake_output, "01").read_text()
    for panel in panels:  # an <object>, so the hover runs (an <img> would not)
        rel = f"sub-01/figures/{panel.name}"
        assert f'<object class="svg-reportlet" type="image/svg+xml" data="./{rel}"' in text
    assert text.count("hover to see the ROIs over the T1w") == 2


def test_settings_of_a_run(tmp_path):
    """The report reads the run's effective settings from the snapshot."""
    from monkeybiz.reports.core import SubjectLogs

    logs = SubjectLogs.__new__(SubjectLogs)
    logs.snapshot = {"monkeybiz": {"layers": {"settings": {"fd_threshold_mm": 0.5}}}}
    assert logs.settings == {"fd_threshold_mm": 0.5}
    logs.snapshot = {}
    assert logs.settings == {}


def test_template_of_a_description_with_several_templates():
    """The description lists every template its subjects used: the report takes the first
    id of a list as of a single entry."""
    from monkeybiz.reports.core import SubjectLogs

    logs = SubjectLogs.__new__(SubjectLogs)
    logs.snapshot = {}
    logs.description = {"Template": [{"id": "NMT31Sym", "revision": "a"},
                                      {"id": "NMT31Sym", "revision": "b"}]}  # fmt: skip
    assert logs.template == "NMT31Sym"
    logs.description = {"Template": {"id": "NMT31Sym", "revision": "a"}}
    assert logs.template == "NMT31Sym"
    logs.description = {}
    assert logs.template is None


def test_start_text_names_the_bone_threshold_of_the_skull_interior():
    """The CT to T1w start text says when the skull interior came from a fallback bone
    threshold, and when no threshold reached the plausible interior."""
    from monkeybiz.reports.core import _start_text

    start = {"chosen_rotation_deg": [0, 0, 0], "metric": [-0.1], "dice": [0.81], "chosen": 0}
    assert "skull interior" not in _start_text(start)
    kept_first = {"bone_threshold_hu": 400.0, "interior_ml": 58.3, "min_interior_ml": 36.0,
                  "tried": [{"bone_threshold_hu": 400.0, "interior_ml": 58.3}]}  # fmt: skip
    assert "skull interior" not in _start_text({**start, "skull_interior": kept_first})
    fallback = {"bone_threshold_hu": 300.0, "interior_ml": 50.2, "min_interior_ml": 36.0,
                "tried": [{"bone_threshold_hu": 400.0, "interior_ml": 8.4},
                          {"bone_threshold_hu": 300.0, "interior_ml": 50.2}]}  # fmt: skip
    text = _start_text({**start, "skull_interior": fallback})
    assert "skull interior at 300 HU (50.2 mL; 8.4 mL at 400 HU)" in text
    assert "no bone threshold reached" not in text
    short = {"bone_threshold_hu": 200.0, "interior_ml": 27.6, "min_interior_ml": 36.0,
             "tried": [{"bone_threshold_hu": 400.0, "interior_ml": 1.9},
                       {"bone_threshold_hu": 300.0, "interior_ml": 3.2},
                       {"bone_threshold_hu": 200.0, "interior_ml": 27.6}]}  # fmt: skip
    text = _start_text({**start, "skull_interior": short})
    assert "skull interior at 200 HU" in text
    assert "no bone threshold reached the plausible interior of 36 mL" in text
    # the first threshold kept although short of the minimum (no fallback configured)
    alone = {"bone_threshold_hu": 400.0, "interior_ml": 1.9, "min_interior_ml": 36.0,
             "tried": [{"bone_threshold_hu": 400.0, "interior_ml": 1.9}]}  # fmt: skip
    text = _start_text({**start, "skull_interior": alone})
    assert "skull interior at" not in text
    assert "no bone threshold reached the plausible interior of 36 mL" in text
    # a malformed record does not raise
    for bad in ({"tried": [{}]}, {"tried": ["x"]}, {"bone_threshold_hu": 300.0, "tried": [{}]}):
        _start_text({**start, "skull_interior": bad})


def test_head_motion_section_when_hmc_ran(fake_output):
    """With HMC on, the Head motion section has the summary, the traces and a collapsed
    per-frame table of the six rigid parameters (rotations in degrees); a stale
    head-motion figure of an HMC-off rebuild is deleted again when HMC is off."""
    from monkeybiz.reports.core import generate_report

    prefix = "sub-01_ses-01_trc-X"
    log = fake_output / "sub-01" / "ses-01" / "log"
    qc = json.loads((log / "qc.json").read_text())
    qc["pet_ses_01_trc_X_wf.hmc_wf"] = {"hmc_applied": True, "fwhm_mm": 3.5,
                                        "start_time_s": 120, "n_frames": 4}
    (log / "qc.json").write_text(json.dumps(qc))
    (snap,) = (fake_output / "sub-01" / "log").glob("*/monkeybiz.toml")
    snapshot = toml.loads(snap.read_text())
    snapshot["workflow"]["hmc_off"] = False
    snap.write_text(toml.dumps(snapshot))

    text = generate_report(fake_output, "01", rebuild=True).read_text()
    assert '<h1 class="sub-report-title pt-5 ps-4">Head motion</h1>' in text
    assert "Head motion correction was applied" in text
    assert "Head motion correction was not applied" not in text
    figures = fake_output / "sub-01" / "figures"
    assert (figures / f"{prefix}_desc-motion_pet.svg").is_file()
    summary = (figures / f"{prefix}_desc-hmcsummary_pet.html").read_text()
    assert "1 of 4" in summary and "180 s" in summary  # frames and time above 0.5 mm
    assert "<details><summary>Estimated rigid parameters per frame (4 frames" in summary
    assert "rot x (deg)" in summary and "0.573" in summary  # 0.01 rad in degrees
    assert "0.500" in summary  # trans_x of frame 3

    qc["pet_ses_01_trc_X_wf.hmc_wf"]["hmc_applied"] = False  # back to HMC off
    (log / "qc.json").write_text(json.dumps(qc))
    snapshot["workflow"]["hmc_off"] = True
    snap.write_text(toml.dumps(snapshot))
    text = generate_report(fake_output, "01", rebuild=True).read_text()
    assert '<h1 class="sub-report-title pt-5 ps-4">Head motion</h1>' not in text
    assert not (figures / f"{prefix}_desc-motion_pet.svg").exists()
    assert not (figures / f"{prefix}_desc-hmcsummary_pet.html").exists()


def test_coreg_and_reference_region_checks(fake_output):
    """The Coregistration QC shows the CT skull-interior to T1w brain volume ratio
    against its species range, and the reference-region table fails a region the PET
    field of view does not cover (with a banner: its TAC must not be used)."""
    from monkeybiz.reports.core import (
        collect_subject,
        coregsummary_html,
        coverage_html,
        refregions_html,
    )

    log = fake_output / "sub-01" / "ses-01" / "log"
    qc = json.loads((log / "qc.json").read_text())
    qc["pet_ses_01_trc_X_wf.pet_coreg_wf"] = {
        "initialisation": "ct", "initial_to_final_translation_mm": 4.8,
        "initial_to_final_rotation_deg": 7.4, "dice_ct_skull_interior_t1w_mask": 0.843,
        "min_ct_dice": 0.8, "ct_skull_interior_ml_t1w": 51.0, "t1w_brain_ml": 66.8,
        "ct_skull_to_t1w_brain_ratio": 0.763, "ct_skull_to_brain_volume_ratio": [0.8, 1.1],
        "max_initial_to_final_deg": 10.0, "contrast_ratio": 1.01, "contrast_min": 1.03,
        "multistart": {"shift_mm": 6.0, "rot_deg": 6.0, "max_mm": 1.2, "max_deg": 1.0,
                       "disagreement_mm": 4.2, "disagreement_deg": 0.5}}
    # The coverage check is the pipeline's (n_flagged of the coverage summary), never
    # recomputed from the TSV (the rule lives in one place).
    qc["pet_ses_01_trc_X_wf.atlases_to_pet_wf"]["wholegm"] = {"n_regions": 1, "n_flagged": 1}
    (log / "qc.json").write_text(json.dumps(qc))
    prefix = "sub-01_ses-01_trc-X"
    pet = fake_output / "sub-01" / "ses-01" / "pet"
    _tsv(pet / f"{prefix}_label-wholegm_desc-ref_coverage.tsv",
         ["index", "name", "volume-mm3-anat", "volume-mm3-pet", "n-voxels-pet", "coverage-frac"],
         [[1, "wholegm", 4175, 13.8, 8, 0.003]])  # fmt: skip

    logs = collect_subject(fake_output, "01")
    series = logs.series[0]
    coreg = coregsummary_html(logs, series)
    # The panels name the reference image (the petref sidecar's strategy).
    assert "PET reference: time-weighted average, 0 to 5 min" in coreg
    assert "PET reference: time-weighted average, 0 to 5 min" in coverage_html(logs, series)
    assert "0.76 (51.0 mL / 66.8 mL)" in coreg
    assert "[0.8, 1.1]" in coreg and "FAIL" in coreg
    assert ">= 0.8" in coreg  # the Dice passes its minimum
    # The CT-independent contrast check (fails here) and the rotation limit (passes)
    assert "missed the brain" in coreg and ">= 1.03" in coreg
    assert "&lt;= 10 degrees" in coreg or "<= 10 degrees" in coreg
    assert "multi-start agreement" in coreg and "4.20 mm, 0.50 degrees" in coreg
    assert coreg.count("FAIL") == 3  # the volume ratio, the contrast, the multi-start
    refs = refregions_html(logs, series)
    assert "not covered by the PET field of view" in refs and "wholegm" in refs
    assert "coverage check" in refs and "FAIL" in refs
    assert "empty in T1w space" not in refs
    qc["pet_ses_01_trc_X_wf.atlases_to_pet_wf"]["wholegm"]["n_flagged"] = 0
    (log / "qc.json").write_text(json.dumps(qc))
    refs = refregions_html(collect_subject(fake_output, "01"), series)
    assert "not covered by the PET field of view" not in refs  # the pipeline's verdict
    qc["pet_ses_01_trc_X_wf.atlases_to_pet_wf"]["wholegm"]["n_flagged"] = 1
    (log / "qc.json").write_text(json.dumps(qc))

    # A reference region empty in T1w space is not a coverage failure: its own wording,
    # no field-of-view banner (the coverage rule and the group column skip it too).
    _tsv(pet / f"{prefix}_label-wholegm_desc-ref_coverage.tsv",
         ["index", "name", "volume-mm3-anat", "volume-mm3-pet", "n-voxels-pet", "coverage-frac"],
         [[1, "wholegm", 0, 0, 0, 0]])  # fmt: skip
    refs = refregions_html(collect_subject(fake_output, "01"), series)
    assert "empty in T1w space" in refs and "its TAC is undefined" in refs
    assert "not covered by the PET field of view" not in refs and "FAIL" not in refs

    # The reference thresholds, as recorded in the coverage JSON: 80 % coverage
    # and 200 voxels pass the atlas rule (0.5, 10) but fail the reference rule (0.9, 100).
    _tsv(pet / f"{prefix}_label-wholegm_desc-ref_coverage.tsv",
         ["index", "name", "volume-mm3-anat", "volume-mm3-pet", "n-voxels-pet", "coverage-frac"],
         [[1, "wholegm", 432, 345.6, 200, 0.8]])  # fmt: skip
    (pet / f"{prefix}_label-wholegm_desc-ref_coverage.json").write_text(
        json.dumps({"CoverageMinFrac": 0.9, "MinPetVoxels": 100}))
    refs = refregions_html(collect_subject(fake_output, "01"), series)
    assert "not covered by the PET field of view" in refs and "FAIL" in refs
    assert "coverage fraction below 0.9" in refs and "fewer than 100 PET voxels" in refs


def test_failed_reference_tac_is_dashed(tmp_path):
    """A reference region that failed its volume or coverage check (its TAC sidecar has
    Warnings) is drawn dashed and labelled "(failed check)"."""
    from monkeybiz.interfaces.reports import plot_tacs, ref_tac_failed

    frames = ["frame_start\tframe_end", "0\t60", "60\t180", "180\t600"]
    (tmp_path / "atlas_tacs.tsv").write_text(
        "\n".join([frames[0] + "\ta\tb"] + [f + f"\t{i}\t{2 * i}" for i, f in
                                            enumerate(frames[1:], 1)]) + "\n")  # fmt: skip
    refs = []
    for name, warnings in (("cerebellum", []), ("semiovale", ["below the minimum"])):
        tsv = tmp_path / f"label-{name}_desc-preproc_tacs.tsv"
        tsv.write_text("\n".join([frames[0] + f"\t{name}"]
                                 + [f + "\t1.5" for f in frames[1:]]) + "\n")  # fmt: skip
        tsv.with_suffix(".json").write_text(json.dumps({"Warnings": warnings}))
        refs.append((name, str(tsv)))
    assert [ref_tac_failed(p) for _, p in refs] == [False, True]
    assert ref_tac_failed(str(tmp_path / "missing.tsv")) is False
    # the roughness warning and the InjectionStart note are not failed checks
    from monkeybiz.utils.metadata import NO_INJECTION_START
    from monkeybiz.workflows.pet.tacs import ROUGHNESS_WARNING

    noted = tmp_path / "label-wholegm_desc-preproc_tacs.tsv"
    noted.write_text("x\n")
    noted.with_suffix(".json").write_text(json.dumps(
        {"Warnings": [ROUGHNESS_WARNING + " 0.2 above 0.1", NO_INJECTION_START + " x"]}))
    assert ref_tac_failed(str(noted)) is False
    svg = Path(plot_tacs(str(tmp_path / "atlas_tacs.tsv"), str(tmp_path / "t.svg"), refs,
                         title="SARM2", units="kBq/mL")).read_text()  # fmt: skip
    assert "reference: semiovale (failed check)" in svg
    assert "reference: cerebellum (failed check)" not in svg
    assert "reference: cerebellum" in svg
    assert "stroke-dasharray" in svg  # the dashed line
    # Interactive. A <title> and data-region for every curve (two atlas regions,
    # two reference regions), one inline script, the corner label, no external asset.
    for name in ("a", "b", "reference: cerebellum", "reference: semiovale (failed check)"):
        assert f"<title>{name}</title>" in svg, name
        assert f'<path class="tac-line" data-region="{name}"' in svg, name
    assert svg.count("<title>") == 4 and svg.count('<g id="tac-') == 4
    assert svg.count("<script") == 1 and "<![CDATA[" in svg and 'id="tac-label"' in svg
    assert "mouseenter" in svg and '"units": "kBq/mL"' in svg
    assert "http" not in svg.split("<script")[1].replace("http://www.w3.org", "")
    import xml.dom.minidom

    xml.dom.minidom.parseString(svg.encode())  # still well-formed XML
    # The workflow node draws the same interactive figure (one function, both paths).
    from monkeybiz.interfaces.reports import TACsRPT

    node = TACsRPT(tacs_file=str(tmp_path / "atlas_tacs.tsv"), ref_tacs=[p for _, p in refs],
                   ref_names=[n for n, _ in refs], title="SARM2", units="kBq/mL")  # fmt: skip
    (tmp_path / "node").mkdir()
    out = Path(node.run(cwd=str(tmp_path / "node")).outputs.out_report).read_text()
    assert out.count("<title>") == 4 and out.count("<script") == 1
    assert "<title>reference: semiovale (failed check)</title>" in out
    # An explicit list overrides the sidecars.
    svg = Path(plot_tacs(str(tmp_path / "atlas_tacs.tsv"), str(tmp_path / "u.svg"), refs,
                         failed=[])).read_text()  # fmt: skip
    assert "(failed check)" not in svg and "stroke-dasharray" not in svg


def test_task26_summary_and_qc_lines(fake_output):
    """The Summary shows the T1w age at PET, the PET reference with its window
    and the head-motion check (HMC off); the Coregistration section the affine scale
    factors and the image of the CT frame check; the reference table the TAC roughness."""
    from monkeybiz.reports.core import (
        collect_subject,
        coregsummary_html,
        refregions_html,
        summary_html,
    )

    log = fake_output / "sub-01" / "ses-01" / "log"
    qc = json.loads((log / "qc.json").read_text())
    wf = "pet_ses_01_trc_X_wf"
    qc = {"inputs": {"t1w": "sub-01_T1w.nii.gz", "t1w_acq_time": "2009-12-12T13:55:47",
                     "pet": {"sub-01_ses-01_trc-X_pet.nii.gz": {
                         "acq_time": "2026-05-20T12:04:46", "T1wAgeAtPetYears": 16.435}},
                     "T1wAgeAtPetYears": 16.435, "t1w_max_age_years": 5.0}, **qc}
    qc[f"{wf}.motion_check_wf"] = {
        "frames": [{"index": 6, "displacement_mm": 0.2, "rotation_deg": 0.1},
                   {"index": 11, "displacement_mm": 2.4, "rotation_deg": 1.8}],
        "max_displacement_mm": 2.4, "max_rotation_deg": 1.8, "reference_label": "0 to 5 min",
        "displacement_threshold_mm": 1.2, "rotation_threshold_deg": 2.0}
    qc[f"{wf}.pet_coreg_wf"] = {"initialisation": "ct", "dof": "affine",
                                "scale_factors": [1.052, 1.049, 1.047],
                                "ct_to_t1w_scale_factors": [1.2, 1.0, 1.0],
                                "affine_scale_range": [0.9, 1.1]}
    qc[f"{wf}.ct_coreg_wf"] = {"FrameCheckImage": "twa", "mode_requested": "assert",
                               "mode_used": "identity", "assertion_passed": True}
    qc[f"{wf}.ref_tacs_wf"] = {"wholegm": {"roughness": 0.034, "n_frames": 9,
                                           "after_s": 1800.0, "max": 0.1}}
    (log / "qc.json").write_text(json.dumps(qc))

    logs = collect_subject(fake_output, "01")
    series = logs.series[0]
    summary = summary_html(logs)
    assert "T1w age at PET</strong>: 16.4 years (above the species limit)" in summary
    assert "T1w 2009-12-12, PET 2026-05-20; limit 5 years" in summary
    assert "<td>time-weighted average, 0 to 5 min</td>" in summary  # the window
    assert "<td>16.4 years</td>" in summary
    assert ("Head drift</strong> (HMC off; sub-01_ses-01_trc-X): frames 7, 12 registered to "
            "the PET reference (0 to 5 min): the brain is displaced up to 2.40 mm") in summary
    assert "1.80 degrees (limits 1.2 mm, 2 degrees): late frames are blurred" in summary
    assert 'alert-warning" role="alert"><strong>Head drift' in summary  # an advisory
    # above settings.motion_check.warn_displacement_mm: a counted warning (danger)
    qc[f"{wf}.motion_check_wf"].update({"warn_threshold_mm": 2.0, "max_displacement_mm": 3.1})
    (log / "qc.json").write_text(json.dumps(qc))
    large = summary_html(collect_subject(fake_output, "01"))
    assert 'alert-danger" role="alert"><strong>Head drift' in large
    assert ("more than 2 mm (settings.motion_check.warn_displacement_mm), a counted "
            "warning") in large
    assert "rerun with <code>--hmc</code> before modelling small regions." in large
    coreg = coregsummary_html(logs, series)
    assert "1.052, 1.049, 1.047" in coreg and "affine CT to T1w" in coreg
    assert coreg.count("FAIL") == 1  # the CT hop's 1.2 is outside [0.9, 1.1]
    assert "time-weighted average of the whole scan" in coreg
    refs = refregions_html(logs, series)
    assert "TAC roughness" in refs and "0.034" in refs
    assert "frames after 1800 s from InjectionStart" in refs


def test_task26_group_columns(fake_output):
    from monkeybiz.reports.group import collect_group, render_group_html, write_group_tsv

    log = fake_output / "sub-01" / "ses-01" / "log"
    qc = json.loads((log / "qc.json").read_text())
    wf = "pet_ses_01_trc_X_wf"
    qc["inputs"] = {"T1wAgeAtPetYears": 9.07, "t1w_max_age_years": 5.0,
                    "pet": {"sub-01_ses-01_trc-X_pet.nii.gz": {"T1wAgeAtPetYears": 9.07}}}
    qc[f"{wf}.motion_check_wf"] = {"max_displacement_mm": 0.61, "max_rotation_deg": 0.4,
                                   "displacement_threshold_mm": 1.2,
                                   "rotation_threshold_deg": 2.0}
    qc[f"{wf}.frame_anomaly"] = {"flagged_frames": [40], "max_step_frac": 0.25}
    qc[f"{wf}.ref_tacs_wf"] = {"cerebellum": {"roughness": 0.02, "max": 0.1},
                               "semiovale": {"roughness": 0.15, "max": 0.1}}
    (log / "qc.json").write_text(json.dumps(qc))
    (row,) = collect_group(fake_output)
    assert (row.t1w_age_years, row.motion_check_max_mm, row.ref_tac_roughness_max) == (
        9.07, 0.61, 0.15)  # fmt: skip
    assert row.frame_anomaly_frames == [40]
    text = write_group_tsv([row], fake_output / "group.tsv").read_text()
    header, body = [line.split("\t") for line in text.strip("\n").split("\n")]
    cells = dict(zip(header, body, strict=True))
    assert cells["t1w_age_years"] == "9.07"
    assert cells["motion_check_max_mm"] == "0.61" and cells["motion_check_max_deg"] == "0.4"
    assert cells["frame_anomaly_frames"] == "40"
    assert cells["ref_tac_roughness_max"] == "0.15" and "late_rise_frac" not in cells
    html = render_group_html([row], fake_output)
    assert 'title="above species.t1w_max_age_years 5">9.1</span>' in html
    assert ">0.61 mm, 0.4 deg</td>" in html  # within the limits: no badge
    assert 'title="above settings.late_frames.max_step_frac">40</span>' in html
    assert ('title="above settings.late_frames.max_roughness 0.1 (an advisory)">0.15</span>'
            in html)
    assert "max_late_rise_frac" not in html and "late rise" not in html


def test_summary_lists_advisories_apart_from_warnings(fake_output):
    """The Summary counts only the warnings; advisories get their own table.
    The reference TAC roughness is an advisory, the empty confound column a
    log-only note (Diagnostics, not the Summary)."""
    from monkeybiz.reports.core import (
        collect_subject,
        diagnostics_html,
        is_real_warning,
        warning_tier,
        warnings_table,
    )
    from monkeybiz.utils.metadata import NO_INJECTION_START
    from monkeybiz.workflows.pet.tacs import ROUGHNESS_WARNING

    assert warning_tier("t1w_age") == warning_tier("motion_check") == "advisory"
    assert warning_tier("motion_check", "Large head drift measured with HMC off: 3 mm") == (
        "warning")  # fmt: skip
    empty = "confound column csf is n/a in every frame"
    assert warning_tier("confounds", empty) == "note" and not is_real_warning("confounds", empty)
    assert warning_tier("confounds", "something else") == "warning"
    assert warning_tier("tacs", f"{ROUGHNESS_WARNING} 0.185 (wholegm) is above") == "advisory"
    assert warning_tier("tacs", f"{NO_INJECTION_START}: TimeZero used") == "warning"
    assert warning_tier("inputs") == "note" and warning_tier("frame_anomaly") == "warning"
    assert warning_tier("refmasks", "Reference region semiovale is 343.0 mm3") == "warning"
    log = fake_output / "sub-01" / "ses-01" / "log"
    data = json.loads((log / "warnings.json").read_text())
    data["warnings"] = [{"stage": "t1w_age", "message": "The T1w is 9.1 years older"},
                        {"stage": "frame_anomaly", "message": "possible truncated frame 40"},
                        {"stage": "tacs", "message": f"{ROUGHNESS_WARNING} 0.104 (semiovale)"},
                        {"stage": "confounds", "message": empty}]  # fmt: skip
    (log / "warnings.json").write_text(json.dumps(data))
    logs = collect_subject(fake_output, "01")
    html = warnings_table(logs)
    assert "1 warning(s) raised." in html and "2 advisory message(s)" in html
    assert html.index("possible truncated frame 40") < html.index("advisory message")
    assert html.index("9.1 years older") > html.index("advisory message")
    assert html.index("0.104 (semiovale)") > html.index("advisory message")
    assert "confound column" not in html  # log only
    diag = diagnostics_html(logs)
    assert "Log-only notes" in diag and empty in diag


def test_brainmean_reportlet(fake_output):
    """The whole-brain mean per frame, with the step check, in the Time-activity
    section, the values in the units the QC records, and the whole-brain TAC file named
    when it exists."""
    from monkeybiz.reports.core import brainmean_html, collect_subject

    log = fake_output / "sub-01" / "ses-01" / "log"
    qc = json.loads((log / "qc.json").read_text())
    frames = [{"frame": k + 1, "mid_time_s": 600.0 * k + 300, "brain_mean": m}
              for k, m in enumerate([50.0, 40.0, 33.0, 30.0, 31.0, 34.0, 37.0, 22.0])]
    qc["pet_ses_01_trc_X_wf.frame_anomaly"] = {
        "after_s": 1800.0, "max_step_frac": 0.25, "prediction": "x",
        "frames": frames, "flagged_frames": [8], "units": "kBq/mL"}
    (log / "qc.json").write_text(json.dumps(qc))
    logs = collect_subject(fake_output, "01")
    html = brainmean_html(logs, logs.series[0])
    assert html.startswith("<svg") and html.count("<circle") == 8
    assert html.count('fill="#c0392b"') == 1  # the flagged frame
    assert "stroke-dasharray" not in html  # no late-rise line
    assert "Frame(s) 8 (red)" in html and "late rise" not in html.lower()
    assert "per frame (kBq/mL); late frames" in html  # no TAC file in this output
    assert "alert-warning" in html
    tac = logs.series[0].derivative(fake_output, "label-wholebrain_desc-preproc_tacs.tsv")
    tac.write_text("frame_start\tframe_end\twholebrain\n")
    html = brainmean_html(logs, logs.series[0])
    assert (f"per frame (kBq/mL), the whole-brain TAC <code>{tac.name}</code>; late frames"
            in html)


@pytest.mark.parametrize("recorded", [True, False])
def test_roughness_of_a_failed_reference_region_is_not_judged(fake_output, recorded):
    """A region that failed its volume or coverage check has its
    roughness warning suppressed by the pipeline; the reference table and the group table
    show "n/a (region failed)" instead of a second badge. ``recorded``: the ref_tacs_wf
    QC's failed_checks; else (runs before it) the region's volume check."""
    from monkeybiz.reports.core import collect_subject, refregions_html
    from monkeybiz.reports.group import collect_group, render_group_html, write_group_tsv

    log = fake_output / "sub-01" / "ses-01" / "log"
    qc = json.loads((log / "qc.json").read_text())
    wf = "pet_ses_01_trc_X_wf"
    qc["anat_wf.refmasks_wf"] = {"wholegm": {"volume_mm3": 341.2, "min_volume_mm3": 500}}
    qc[f"{wf}.ref_tacs_wf"] = {"wholegm": {"roughness": 0.208, "max": 0.1, "after_s": 1800.0,
                                           **({"failed_checks": True} if recorded else {})}}
    (log / "qc.json").write_text(json.dumps(qc))
    logs = collect_subject(fake_output, "01")
    refs = refregions_html(logs, logs.series[0])
    assert "<td>n/a (region failed)</td>" in refs and "0.208" not in refs
    (row,) = collect_group(fake_output)
    assert row.ref_tac_roughness_max is None and row.ref_tac_roughness_failed == ["wholegm"]
    html = render_group_html([row], fake_output)
    assert ">n/a (region failed)</td>" in html and "max_roughness 0.1" not in html
    text = write_group_tsv([row], fake_output / "group.tsv").read_text()
    header, body = [line.split("\t") for line in text.strip("\n").split("\n")]
    assert dict(zip(header, body, strict=True))["ref_tac_roughness_max"] == "n/a"

    # a region that passed its checks is judged as before
    qc["anat_wf.refmasks_wf"] = {"wholegm": {"volume_mm3": 900.0, "min_volume_mm3": 500}}
    qc[f"{wf}.ref_tacs_wf"]["wholegm"]["failed_checks"] = False
    (log / "qc.json").write_text(json.dumps(qc))
    logs = collect_subject(fake_output, "01")
    refs = refregions_html(logs, logs.series[0])
    assert "0.208" in refs and "region failed" not in refs
    (row,) = collect_group(fake_output)
    assert row.ref_tac_roughness_max == 0.208 and row.ref_tac_roughness_failed == []
    assert ('title="above settings.late_frames.max_roughness 0.1 (an advisory)">0.208</span>'
            in render_group_html([row], fake_output))
    # above the limit is an advisory in the reference table, not a red FAIL
    assert "0.208 <span class=\"text-warning fw-bold\">above the limit (advisory)</span>" in refs
    assert "FAIL" not in refs.split("TAC roughness")[-1]


def test_brain_mask_refinement_in_the_report_and_the_group_table(fake_output):
    """The Brain mask panel draws the final and the template mask; the line under it gives
    the volumes and what each step removed; the Anatomical QC table and the group table
    carry the removed fractions; the CT clip advisory is an advisory."""
    from monkeybiz.reports.core import (
        anatqc_html,
        brainmasksummary_html,
        collect_subject,
        rebuild_figures,
        warning_tier,
        write_text_reportlets,
    )
    from monkeybiz.reports.group import collect_group, render_group_html, write_group_tsv
    from monkeybiz.workflows.anat.brainmask import CT_CLIP_ADVISORY

    anat = fake_output / "sub-01" / "anat"
    brain = np.asanyarray(nib.load(anat / "sub-01_desc-brain_mask.nii.gz").dataobj)
    template = brain.copy()
    template[7:17, 7:17, 15:17] = 1  # a dorsal bulge the refinement removed
    _img(anat / "sub-01_desc-template_mask.nii.gz", template)
    log = fake_output / "sub-01" / "ses-01" / "log"
    qc = json.loads((log / "qc.json").read_text())
    qc["anat_wf.anat_preproc_wf"]["brainmask"] = {
        "template_mask_ml": 83.5, "refined_ml": 82.0, "clipped_ml": 75.6,
        "brain_mask_ml": 75.6, "tissue_removed_frac": 0.02, "tissue_added_frac": 0.002,
        "ct_removed_frac": 0.078, "brain_mask_removed_frac": 0.0957,
        "brain_mask_added_frac": 0.001, "tissue_applied": True, "ct_applied": True,
        "advisory_removed_frac": 0.05,
        "tissue": {"before_ml": 83.5, "after_ml": 82.0, "removed_frac": 0.02,
                   "added_frac": 0.002, "accepted": True, "reason": None},
        "ct": {"before_ml": 82.0, "after_ml": 75.6, "removed_frac": 0.078, "added_frac": 0.0,
               "accepted": True, "reason": None, "ct_interior_ml": 80.1},
        "ct_record": {"ct_file": "sub-01_ses-01_ct.nii.gz", "ct_session": "01",
                      "ct_t1w_gap_years": 9.1, "ct_choice": "the only session with a CT"},
        "ct_interior_ml": 351.8, "max_interior_ml": 600.0,
        "ct_registration_check": {"dice": 0.887, "ratio": 0.90, "min_ct_dice": 0.8,
                                  "ct_skull_to_brain_volume_ratio": [0.8, 1.1]},
    }  # fmt: skip
    (log / "qc.json").write_text(json.dumps(qc))
    message = f"{CT_CLIP_ADVISORY} 0.078 of the brain mask (6.4 mL outside)"
    assert warning_tier("brainmask", message) == "advisory"
    assert warning_tier("brainmask", "The tissue refinement of the brain mask was not used") == (
        "warning")  # fmt: skip
    data = json.loads((log / "warnings.json").read_text())
    data["warnings"].append({"stage": "brainmask", "message": message})
    (log / "warnings.json").write_text(json.dumps(data))

    logs = collect_subject(fake_output, "01")
    line = brainmasksummary_html(logs)
    for needle in ("Template mask 83.5 mL", "final brain mask 75.6 mL", "0.096 of the template",
                   "Tissue refinement: 83.5 to 82.0 mL, removed 0.020, added 0.002 (applied)",
                   "sub-01_ses-01_ct.nii.gz", "9.1 years from the T1w",
                   "82.0 to 75.6 mL, removed 0.078 (applied)"):  # fmt: skip
        assert needle in line, needle
    table = anatqc_html(logs)
    assert "warped template mask, before the refinement" in table and "83.5 mL" in table
    assert "removed by the CT skull clip" in table and "advisory" in table
    assert "352 mL" in table and "open at the skull base" in table
    assert "0.887" in table and "CT skull interior / mask volume" in table
    written = {p.name for p in write_text_reportlets(logs)}
    assert "sub-01_desc-brainmasksummary_T1w.html" in written
    figures, _ = rebuild_figures(logs)
    svg = next(p for p in figures if p.name == "sub-01_desc-brain_mask.svg").read_text()
    assert "template mask (before refinement)" in svg and "brain mask (final)" in svg

    (row,) = collect_group(fake_output)
    assert row.brain_mask_removed_frac == pytest.approx(0.0957)
    assert row.n_advisories >= 1
    text = write_group_tsv([row], fake_output / "group.tsv").read_text()
    header, body = [line.split("\t") for line in text.strip("\n").split("\n")]
    assert dict(zip(header, body, strict=True))["brain_mask_removed_frac"] == "0.0957"
    assert "brain mask removed" in render_group_html([row], fake_output)

    # the clip separated the cranial cavity: the line and the table show its volume next
    # to the closed interior's
    bm = qc["anat_wf.anat_preproc_wf"]["brainmask"]
    bm["ct"].update(removed_ml=6.4, closed_interior_ml=311.0, cavity_ml=74.4,
                    cavity_opening_mm=8.0, cavity_regrowth_mm=16.0, cavity_reason=None,
                    ct_interior_ml=74.4)  # fmt: skip
    bm.update(ct_closed_interior_ml=311.0, ct_cavity_ml=74.4, cavity_opening_mm=8.0,
              cavity_regrowth_mm=16.0, ct_interior_ml=74.4, max_interior_ml=250.0,
              ct_removed_ml=6.4)  # fmt: skip
    (log / "qc.json").write_text(json.dumps(qc))
    logs = collect_subject(fake_output, "01")
    line = brainmasksummary_html(logs)
    assert ("82.0 to 75.6 mL, removed 0.078 (6.4 mL) outside the cranial cavity of 74.4 mL "
            "(an opening of 8 mm, regrown by 16 mm, separated it from the 311 mL closed "
            "skull interior) (applied)") in line
    table = anatqc_html(logs)
    assert ("CT cranial cavity of the clip (opening 8 mm, regrowth 16 mm)" in table
            and "74 mL" in table)  # fmt: skip
    assert "CT closed skull interior (open at the skull base)" in table and "311 mL" in table
    # no cavity found: the closed interior and the reason
    bm["ct"].update(cavity_ml=None, cavity_reason="the closed interior eroded by 8 mm is empty")
    (log / "qc.json").write_text(json.dumps(qc))
    line = brainmasksummary_html(collect_subject(fake_output, "01"))
    assert ("outside the closed skull interior of 311 mL (no cranial cavity: the closed interior "
            "eroded by 8 mm is empty)") in line

    # a step refused by its guard is shown in red with the reason
    qc["anat_wf.anat_preproc_wf"]["brainmask"]["ct"].update(
        accepted=False, reason="it removes 0.400 of the mask")
    (log / "qc.json").write_text(json.dumps(qc))
    line = brainmasksummary_html(collect_subject(fake_output, "01"))
    assert "not used: it removes 0.400 of the mask" in line
    # no clip: the reason is named (CT use switched off is not "no CT")
    qc["anat_wf.anat_preproc_wf"]["brainmask"].update(
        ct=None, no_ct_reason="settings ct.available is false")
    (log / "qc.json").write_text(json.dumps(qc))
    line = brainmasksummary_html(collect_subject(fake_output, "01"))
    assert "CT skull clip: not run (settings ct.available is false)" in line


def test_t1w_orientation_check_in_the_report(fake_output):
    """The orientation check's decision is the first line under the Brain mask panel and
    the first row of the Anatomical QC table; a corrected header is flagged; the CT to
    T1w registration start is listed; the orientation warning is a counted warning."""
    from monkeybiz.reports.core import (
        anatqc_html,
        brainmasksummary_html,
        collect_subject,
        warning_tier,
    )

    log = fake_output / "sub-01" / "ses-01" / "log"
    qc = json.loads((log / "qc.json").read_text())
    rotation = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    qc["anat_wf.anat_preproc_wf"]["brainmask"] = {
        "template_mask_ml": 78.6, "brain_mask_ml": 75.0, "brain_mask_removed_frac": 0.05,
        "brain_mask_added_frac": 0.0,
        "tissue": {"before_ml": 78.6, "after_ml": 75.0, "removed_frac": 0.05,
                   "added_frac": 0.0, "accepted": True, "reason": None},
        "ct": None, "no_ct_reason": "no CT",
        "orientation_check": {
            "mode": "auto", "decision": "rotated", "applied": True, "rotation": rotation,
            "rotation_text": "-90 degrees about the x (left-right) axis",
            "description": "header +x is right, +y is inferior, +z is anterior",
            "margin": 0.116, "min_margin": 0.03},
        "ct_registration_check": {"dice": 0.88, "min_ct_dice": 0.8, "start": {
            "chosen": 1, "chosen_rotation_deg": [-60, 0, 0],
            "metric": [-0.1608, -0.1688, -0.1611]}},
    }  # fmt: skip
    (log / "qc.json").write_text(json.dumps(qc))
    logs = collect_subject(fake_output, "01")
    line = brainmasksummary_html(logs)
    assert line.index("T1w orientation: header corrected") < line.index("Template mask")
    assert "header +x is right, +y is inferior, +z is anterior" in line
    assert "text-danger" in line.split("Template mask")[0]
    table = anatqc_html(logs)
    assert "T1w orientation check" in table and "margin 0.116" in table
    assert "margin >= 0.03" in table and "CHECK" in table
    assert "start 1 of 3 (rotation [-60, 0, 0] degrees about x, y, z; MI -0.1688)" in table
    assert warning_tier("orientation", "The T1w header orientation was corrected") == "warning"
    # a session that registered its own CT shows its start in the Coregistration QC table
    from monkeybiz.reports.core import coregsummary_html

    series = logs.series[0]
    qc[f"{series.workflow}.ct_coreg_wf"] = {"mode_used": "identity", "ct_to_t1w_start": {
        "chosen": 1, "chosen_rotation_deg": [-60, 0, 0],
        "metric": [-0.167, -0.1663], "dice": [0.69, 0.91]}}  # fmt: skip
    (log / "qc.json").write_text(json.dumps(qc))
    coreg = coregsummary_html(collect_subject(fake_output, "01"), series)
    assert "start 1 of 2 (rotation [-60, 0, 0] degrees about x, y, z; MI -0.1663, Dice 0.910)" in (
        coreg)  # fmt: skip
    # confirmed header: a pass, no red text
    qc["anat_wf.anat_preproc_wf"]["brainmask"]["orientation_check"].update(
        decision="header", applied=False, rotation_text="identity", margin=0.214)
    (log / "qc.json").write_text(json.dumps(qc))
    logs = collect_subject(fake_output, "01")
    assert "T1w orientation: header confirmed, margin 0.214." in brainmasksummary_html(logs)
    assert "text-danger" not in brainmasksummary_html(logs).split("Template mask")[0]
    # --t1w-orientation header (the default)
    qc["anat_wf.anat_preproc_wf"]["brainmask"]["orientation_check"].update(
        decision="not checked", margin=None)
    # the default translation start only
    qc["anat_wf.anat_preproc_wf"]["brainmask"]["ct_registration_check"]["start"] = {
        "chosen": 0, "chosen_rotation_deg": [0, 0, 0], "metric": [-0.1569], "dice": [0.887]}
    (log / "qc.json").write_text(json.dumps(qc))
    table = anatqc_html(collect_subject(fake_output, "01"))
    assert "not checked (the header is trusted; --t1w-orientation auto checks it)" in table
    assert ("the translation start only (MI -0.1569, Dice 0.887; --ct-starts rotated adds "
            "rotated starts)") in table  # fmt: skip


def _start_record(retry_won: bool = True) -> dict:
    """The search-start record of ``brain_volume_qc.json`` (``initialisation_search.start``)."""
    candidates = [
        {"offset_mm": [0.0, 0.0, 0.0], "template_mask_ml": 1.7, "translation_boundary": False,
         "full_domain_mi": -0.064, "error": None},
        {"offset_mm": [0.0, 0.0, 25.0], "template_mask_ml": 71.2,
         "translation_boundary": False, "full_domain_mi": -0.529, "error": None},
    ]  # fmt: skip
    return {
        "start": "centre of mass", "rotation_deg": 0.0, "reason": "no orientation check",
        "mode": "head_cap", "head_cap_depth_mm": 50.0, "crop_radius_mm": 50.0,
        "offset_mm": [0.0, 0.0, 25.0] if retry_won else [0.0, 0.0, 0.0],
        "crop_centre_ras": [1.0, -10.0, 30.0], "start_point_ras": [1.5, -12.0, 28.0],
        "fallback": None,
        "retry": {"reasons": ["the warped template brain mask is 1.7 mL, outside [45, 100] mL"],
                  "candidates": candidates, "chosen": 1 if retry_won else 0,
                  "retry_won": retry_won, "full_domain_mi": -0.064},
    }  # fmt: skip


def _search(start: dict | None) -> dict:
    found = {"rotation_xyz_deg": [30.1, 0.0, 0.0], "rotation_deg": 30.1,
             "translation_offset_mm": [0.0, 3.0, 4.0], "searched_rotation_deg": 18.0,
             "searched_translation_mm": [0.0, 20.0, 20.0], "rotation_step_deg": 15.0,
             "translation_step_mm": 10.0, "on_boundary": False, "boundary": []}  # fmt: skip
    if start is not None:
        retry = start.get("retry") or {}
        kept = (retry.get("candidates") or [{}])[retry.get("chosen", 0)]
        found.update(rotation_boundary=[], translation_boundary=[], start_to_result_mm=5.0,
                     full_domain_mi=kept.get("full_domain_mi"), start=start)  # fmt: skip
    return found


def test_anatqc_shows_the_search_start(fake_output):
    """The Anatomical QC table shows where the brain extraction's search started, its
    crop, the distance to its result and the retry; a failed brain extraction is a danger
    alert; a rotation beyond the grid is an advisory in the check column."""
    from monkeybiz.reports.core import anatqc_html, collect_subject

    log = fake_output / "sub-01" / "ses-01" / "log"
    qc = json.loads((log / "qc.json").read_text())
    bv = qc["anat_wf.anat_preproc_wf"]["brain_volume"]
    bv.update(initialisation_search=_search(_start_record()), template_mask_ml=71.2,
              template_mask_within_range=True, brain_extraction_failed=False)  # fmt: skip
    qc["anat_wf.anat_preproc_wf"]["template_mask"] = {
        "template_mask_dice": 0.87, "min_template_mask_dice": 0.9, "within_range": False}
    (log / "qc.json").write_text(json.dumps(qc))
    table = anatqc_html(collect_subject(fake_output, "01"))
    for needle in ("brain extraction start", "head cap", "50 mm",
                   "brain extraction start point (T1w world, RAS mm)", "[1.5, -12.0, 28.0]",
                   "brain extraction crop radius",
                   "brain extraction: distance from the search start to its result", "5.0 mm",
                   "brain extraction retry", "[0, 0, 25]",
                   "brain extraction: full-domain similarity of the search pose (Mattes MI",
                   "first start -0.064, retry kept -0.529",
                   "translation from the search start"):  # fmt: skip
        assert needle in table, needle
    assert "Brain extraction failed" not in table
    row = next(r for r in table.split("<tr>") if "template-mask Dice" in r)
    assert "0.870" in row and "0.9" in row  # the minimum is shown with the value
    # a rotation beyond the grid: advisory; the brain extraction failed: danger alert
    bv["initialisation_search"].update(
        on_boundary=True, boundary=["rotation about x 40.0 deg"],
        rotation_boundary=["rotation about x 40.0 deg"])  # fmt: skip
    bv.update(brain_extraction_failed=True, template_mask_ml=1.7,
              template_mask_within_range=False,
              template_mask_ml_range=[40.5, 99])  # fmt: skip
    (log / "qc.json").write_text(json.dumps(qc))
    table = anatqc_html(collect_subject(fake_output, "01"))
    assert 'alert-danger' in table and "Brain extraction failed" in table
    # the alert quotes the widened limits the verdict used, as the warning does
    alert = table[table.index("Brain extraction failed"):]
    assert "40.5" in alert.split("</div>")[0]
    # an older QC without the widened range falls back to the species range
    del bv["template_mask_ml_range"]
    bv["brain_volume_ml_range"] = [45, 90]
    (log / "qc.json").write_text(json.dumps(qc))
    older = anatqc_html(collect_subject(fake_output, "01"))
    assert "45" in older[older.index("Brain extraction failed"):].split("</div>")[0]
    assert "from every start tried (2)" in table
    assert "<code>--t1w-orientation auto</code>" in table  # the header was trusted
    # the orientation check ran: no advice to turn it on
    bv["initialisation_search"]["start"].update(start="orientation check pose",
                                                reason="orientation check header")  # fmt: skip
    (log / "qc.json").write_text(json.dumps(qc))
    table = anatqc_html(collect_subject(fake_output, "01"))
    assert "the orientation check already ran" in table
    assert "<code>--t1w-orientation auto</code>" not in table
    search_row = next(r for r in table.split("<tr>") if "translation from the search start" in r)
    assert "advisory" in search_row and "FAIL" not in search_row


def test_anatqc_retry_row_shows_an_over_scaled_start(fake_output):
    """A retry for an over-scaled quick registration: the retry row gives the reason and
    the largest scale factor of every start (n/a for a start recorded without one)."""
    from monkeybiz.reports.core import anatqc_html, collect_subject

    log = fake_output / "sub-01" / "ses-01" / "log"
    qc = json.loads((log / "qc.json").read_text())
    start = _start_record()
    reason = ("the quick registration's largest scale factor is 1.272, outside the range "
              "[0.8, 1.05]")  # fmt: skip
    start["retry"]["reasons"] = [reason]
    start["retry"]["candidates"][0].update(scale_factors=[1.272, 0.95, 0.9],
                                           scale_within_range=False)  # fmt: skip
    bv = qc["anat_wf.anat_preproc_wf"]["brain_volume"]
    bv.update(initialisation_search=_search(start), template_mask_ml=71.2,
              template_mask_within_range=True, brain_extraction_failed=False)  # fmt: skip
    (log / "qc.json").write_text(json.dumps(qc))
    table = anatqc_html(collect_subject(fake_output, "01"))
    row = next(r for r in table.split("<tr>") if "brain extraction retry" in r)
    assert reason.replace("'", "&#x27;") in row or reason in row
    assert "largest scale factor per start: 1.272, n/a" in row


def test_anatqc_failure_without_retry_offsets(fake_output):
    """Reasons for a retry but no retry offsets: one start, the retry row says so and the
    failure alert counts one start."""
    from monkeybiz.reports.core import anatqc_html, collect_subject

    log = fake_output / "sub-01" / "ses-01" / "log"
    qc = json.loads((log / "qc.json").read_text())
    start = _start_record(retry_won=False)
    start["retry"].update(candidates=[], chosen=0)
    bv = qc["anat_wf.anat_preproc_wf"]["brain_volume"]
    bv.update(initialisation_search=_search(start) | {"full_domain_mi": -0.064},
              template_mask_ml=1.7, template_mask_within_range=False,
              brain_extraction_failed=True)  # fmt: skip
    (log / "qc.json").write_text(json.dumps(qc))
    table = anatqc_html(collect_subject(fake_output, "01"))
    assert "not run (no retry offsets)" in table
    assert "from the only start tried (1)" in table
    assert "first start -0.064" in table and "retry kept" not in table


def test_search_start_record_and_panel(tmp_path):
    """The panel's start comes from brain_volume_qc.json (a run) or the brain_volume entry
    of the per-stage QC copy (reused anatomy); without a start it says so."""
    from monkeybiz.interfaces.reports import SearchStartRPT, search_start_record

    record = _start_record() | {"start_point_ras": [30.0, 30.0, 34.0],
                                "crop_centre_ras": [32.0, 30.0, 38.0]}
    run_qc = tmp_path / "run" / "brain_volume_qc.json"
    run_qc.parent.mkdir()
    run_qc.write_text(json.dumps({"initialisation_search": {"start": record}}))
    other = tmp_path / "run" / "jacobian_qc.json"
    other.write_text(json.dumps({"jacobian_min": 0.5}))
    assert search_start_record([str(other), str(run_qc)]) == record
    stage = tmp_path / "reuse" / "anat_wf.anat_preproc_wf.json"
    stage.parent.mkdir()
    stage.write_text(json.dumps({"brain_volume": {"initialisation_search": {"start": record}}}))
    assert search_start_record([str(stage)]) == record
    old = tmp_path / "old" / "anat_wf.anat_preproc_wf.json"
    old.parent.mkdir()
    old.write_text(json.dumps({"brain_volume": {"initialisation_search": {
        "start": {"start": "centre of mass"}}}}))
    assert search_start_record([str(old)]) is None

    head = np.zeros((30, 30, 30), dtype=np.float32)
    head[5:25, 5:25, 5:25] = 100.0
    brain = np.zeros(head.shape, dtype=np.uint8)
    brain[10:20, 10:20, 12:22] = 1
    t1w = _img(tmp_path / "t1w.nii.gz", head)
    mask = _img(tmp_path / "mask.nii.gz", brain)
    for qc_file, drawn in ((stage, True), (old, False)):
        work = tmp_path / f"rpt_{qc_file.parent.name}"
        work.mkdir()
        res = SearchStartRPT(t1w=str(t1w), template_mask=str(mask),
                             qc_files=[str(qc_file)]).run(cwd=str(work))  # fmt: skip
        svg = Path(res.outputs.out_report).read_text()
        assert ("No head-pose search start was recorded" in svg) is (not drawn)
        assert "data-monkeybiz-placeholder" not in svg


def test_anatqc_without_start_record_renders(fake_output):
    """Anatomy from an earlier run (no start record, no new keys): the table renders
    without the new rows."""
    from monkeybiz.reports.core import anatqc_html, collect_subject

    log = fake_output / "sub-01" / "ses-01" / "log"
    qc = json.loads((log / "qc.json").read_text())
    qc["anat_wf.anat_preproc_wf"]["brain_volume"]["initialisation_search"] = _search(None)
    (log / "qc.json").write_text(json.dumps(qc))
    table = anatqc_html(collect_subject(fake_output, "01"))
    assert "brain volume" in table and "translation from the search start" in table
    for needle in ("brain extraction start point", "brain extraction crop radius",
                   "brain extraction retry", "Brain extraction failed", "full-domain"):
        assert needle not in table, needle


def test_rebuild_figures_skips_search_start_without_record(fake_output):
    from monkeybiz.reports.core import collect_subject, rebuild_figures

    anat = fake_output / "sub-01" / "anat"
    _img(anat / "sub-01_desc-template_mask.nii.gz",
         np.asanyarray(nib.load(anat / "sub-01_desc-brain_mask.nii.gz").dataobj))
    written, notes = rebuild_figures(collect_subject(fake_output, "01"))
    assert "sub-01_desc-searchstart_T1w.svg" not in {p.name for p in written}
    assert any("searchstart" in n and "skipped" in n for n in notes), notes
    # with the record, the panel is drawn
    log = fake_output / "sub-01" / "ses-01" / "log"
    qc = json.loads((log / "qc.json").read_text())
    qc["anat_wf.anat_preproc_wf"]["brain_volume"]["initialisation_search"] = _search(
        _start_record() | {"start_point_ras": [24.0, 24.0, 20.0],
                           "crop_centre_ras": [24.0, 24.0, 22.0]})
    (log / "qc.json").write_text(json.dumps(qc))
    written, notes = rebuild_figures(collect_subject(fake_output, "01"))
    assert "sub-01_desc-searchstart_T1w.svg" in {p.name for p in written}, notes


@pytest.mark.parametrize("crop", [True, False])
def test_plot_search_start_writes_svg(tmp_path, crop):
    from monkeybiz.interfaces.reports import plot_search_start

    head = np.zeros((30, 30, 30), dtype=np.float32)
    head[5:25, 5:25, 5:25] = 100.0
    brain = np.zeros(head.shape, dtype=np.uint8)
    brain[10:20, 10:20, 12:22] = 1
    t1w = _img(tmp_path / "t1w.nii.gz", head)
    mask = _img(tmp_path / "mask.nii.gz", brain)
    start = _start_record() | {"start_point_ras": [30.0, 30.0, 34.0],
                               "crop_centre_ras": [32.0, 30.0, 38.0] if crop else None}
    out = plot_search_start(str(t1w), str(mask), start, str(tmp_path / "start.svg"))
    text = Path(out).read_text()
    assert text.lstrip().startswith("<?xml") or "<svg" in text[:500]
    assert "head cap" in text
    # The vertex panel's size: the report draws every panel at full width, so nilearn's
    # small default figure was magnified, its title too large and clipped on the right.
    assert 'viewBox="0 0 720 324"' in text[:2000]


def _head_brain_qc(ratio_head_det: float = 1.0) -> dict:
    """The head-versus-brain keys of ``brain_volume_qc.json``."""
    def affine(det):
        return {"scales_ras": [det, 1.0, 1.0], "shears": [0.01, -0.02, 0.03],
                "max_abs_shear": 0.03, "det": det, "scale_factors": [1.0, 1.0, det]}

    return {"quick_registration_affine": affine(0.8),
            "head_registration_affine": affine(ratio_head_det),
            "brain_affine_mask_ml": 64.0, "head_affine_mask_ml": 80.0 * ratio_head_det,
            "head_brain_det_ratio": ratio_head_det / 0.8, "max_head_brain_det_ratio": 1.1,
            "fixed_mask_dilation_mm": 5.0}  # fmt: skip


def test_anatqc_shows_head_brain_check(fake_output):
    """The quick registration's scales, shear and determinant, the fixed mask and the
    head-versus-brain determinant ratio; a ratio above the maximum is an advisory, never
    FAIL; without the keys (older or reused anatomy) the rows are left out."""
    from monkeybiz.reports.core import anatqc_html, collect_subject

    log = fake_output / "sub-01" / "ses-01" / "log"
    qc = json.loads((log / "qc.json").read_text())
    bv = qc["anat_wf.anat_preproc_wf"]["brain_volume"]
    rows = ("brain extraction: quick registration scales LR, AP, SI and determinant "
            "(template to T1w)", "brain extraction: largest shear of the quick registration",
            "brain extraction: fixed mask (template brain dilated by)",
            "brain extraction: head registration (unmasked) determinant and template mask "
            "volume", "brain extraction: brain registration determinant and template mask "
            "volume", "brain extraction: head / brain determinant ratio")  # fmt: skip
    table = anatqc_html(collect_subject(fake_output, "01"))
    for row in rows:
        assert row not in table, row
    bv.update(_head_brain_qc(1.0))  # ratio 1.25 > 1.1
    (log / "qc.json").write_text(json.dumps(qc))
    table = anatqc_html(collect_subject(fake_output, "01"))
    for row in rows:
        assert row in table, row
    for needle in ("0.800, 1.000, 1.000; 0.800", "0.030", "5 mm", "64.0 mL", "80.0 mL",
                   "1.25", "<= 1.1"):  # fmt: skip
        assert needle in table, needle
    ratio_row = next(r for r in table.split("<tr>") if "head / brain determinant ratio" in r)
    assert "advisory" in ratio_row and "FAIL" not in ratio_row
    bv.update(_head_brain_qc(0.84))  # ratio 1.05
    (log / "qc.json").write_text(json.dumps(qc))
    table = anatqc_html(collect_subject(fake_output, "01"))
    ratio_row = next(r for r in table.split("<tr>") if "head / brain determinant ratio" in r)
    assert "pass" in ratio_row
    # a retry won: the check was not run
    for key in ("head_registration_affine", "head_affine_mask_ml", "head_brain_det_ratio"):
        bv.pop(key)
    bv["head_brain_check"] = "skipped: a retry start won"
    (log / "qc.json").write_text(json.dumps(qc))
    table = anatqc_html(collect_subject(fake_output, "01"))
    ratio_row = next(r for r in table.split("<tr>") if "head / brain determinant ratio" in r)
    assert "skipped: a retry start won" in ratio_row
    assert "head registration (unmasked)" not in table


def test_rebuild_figures_writes_the_vertex_panel(fake_output):
    """The vertex panel is made from desc-brain_mask and desc-template_mask; without the
    template mask it is skipped with a note."""
    from monkeybiz.reports.core import collect_subject, rebuild_figures

    anat = fake_output / "sub-01" / "anat"
    written, notes = rebuild_figures(collect_subject(fake_output, "01"))
    assert "sub-01_desc-vertex_T1w.svg" not in {p.name for p in written}
    assert any("vertex" in n and "skipped" in n for n in notes), notes
    brain = np.asanyarray(nib.load(anat / "sub-01_desc-brain_mask.nii.gz").dataobj)
    template = brain.copy()
    template[7:17, 7:17, 15] = 1  # the template mask one slice higher
    _img(anat / "sub-01_desc-template_mask.nii.gz", template)
    written, notes = rebuild_figures(collect_subject(fake_output, "01"))
    (svg,) = [p for p in written if p.name == "sub-01_desc-vertex_T1w.svg"]
    text = svg.read_text()
    assert "<svg" in text[:500] and "data-monkeybiz-placeholder" not in text


def test_plot_vertex_slices(tmp_path):
    """Sagittal through the brain-mask centroid's x, coronal through the y of the mask's
    highest voxel, both cropped to the mask."""
    from monkeybiz.interfaces.reports import VertexRPT, plot_vertex, vertex_cuts

    head = np.zeros((30, 30, 30), dtype=np.float32)
    head[3:27, 3:27, 3:27] = 100.0
    brain = np.zeros(head.shape, dtype=np.uint8)
    brain[10:20, 8:22, 8:20] = 1
    brain[12, 18, 20] = 1  # the highest voxel, at y index 18
    t1w = _img(tmp_path / "t1w.nii.gz", head)
    mask = _img(tmp_path / "mask.nii.gz", brain)
    x, y = vertex_cuts(str(mask))
    affine = nib.load(mask).affine
    centroid = affine[:3, :3] @ np.argwhere(brain).mean(axis=0) + affine[:3, 3]
    assert x == pytest.approx(centroid[0])
    assert y == pytest.approx((affine @ [12, 18, 20, 1])[1])
    out = plot_vertex(str(t1w), str(mask), str(mask), str(tmp_path / "vertex.svg"))
    assert "<svg" in Path(out).read_text()[:500]
    # cropped with a margin in mm, so the skull band and scalp above the brain show
    from monkeybiz.interfaces import reports as rp

    margins = []
    real_crop = rp.crop_to_mask

    def spy(imgs, mask, margin=rp.CROP_MARGIN_VOXELS, margin_mm=None):
        margins.append(margin_mm)
        return real_crop(imgs, mask, margin, margin_mm=margin_mm)

    rp.crop_to_mask = spy
    try:
        plot_vertex(str(t1w), str(mask), str(mask), str(tmp_path / "vertex2.svg"))
    finally:
        rp.crop_to_mask = real_crop
    assert margins == [rp.VERTEX_MARGIN_MM]
    res = VertexRPT(t1w=str(t1w), brain_mask=str(mask), template_mask=str(mask)).run(
        cwd=str(tmp_path))
    assert "data-monkeybiz-placeholder" not in Path(res.outputs.out_report).read_text()


def _add_surrogate(out: Path) -> None:
    """Make sub-01 a surrogate subject: the sidecar (three candidates, one rejected), the
    counted warning and the session's ``inputs`` stage."""
    from monkeybiz.utils.bids import surrogate_sidecar_path
    from tests.surrogate_helpers import example_record, mark_surrogate_anatomy

    donor = example_record()["Donor"]
    mark_surrogate_anatomy(out, "01", example_record())

    def row(index, rank, accepted, reason, chosen=False):
        return {"index": index, "donor": {**donor, "Subject": f"sub-{index:02d}"},
                "bridge": "ct-to-t1w", "scale": 0.962, "cavity_surface_distance_mm": 0.81,
                "cavity_dice": 0.93, "skull_dice": 0.9, "skull_volume_ratio": 0.89,
                "bone_correlation": None, "status": "registered", "accepted": accepted,
                "reason": reason, "rank": rank, "chosen": chosen}  # fmt: skip

    path = surrogate_sidecar_path(out, "01")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "SurrogateAnatomy": example_record(),
        "SurrogateCandidates": [
            row(7, 1, True, "", True), row(8, 2, True, ""),
            row(9, None, False, "scale 1.4 outside surrogate.scale_range [0.8, 1.2]")],
        "AnchorCT": {"URI": "bids:raw:sub-01/ses-01/ct/x.nii.gz", "Reason": "the only CT"},
        "TargetCavity": {"cavity_ml": 61.2, "reason": "within range"},
        "PoseSearch": None}))  # fmt: skip
    log = out / "sub-01" / "ses-01" / "log"
    qc = json.loads((log / "qc.json").read_text())
    qc["inputs"] = {"t1w_age": "not applicable (surrogate)", "T1wAgeAtPetYears": None}
    (log / "qc.json").write_text(json.dumps(qc))
    data = json.loads((log / "warnings.json").read_text())
    data["warnings"].append({"stage": "surrogate_anatomy", "message":
                             "anatomy is a surrogate from donor sub-07 of /study (scale "
                             "0.962, ct-to-t1w bridge, similarity)"})  # fmt: skip
    (log / "warnings.json").write_text(json.dumps(data))


def test_surrogate_section_and_summary(fake_output):
    from monkeybiz.reports.core import collect_subject, summary_html, surrogate_html

    _add_surrogate(fake_output)
    logs = collect_subject(fake_output, "01", RUN)
    html_text = surrogate_html(logs)
    assert "Surrogate anatomy." in html_text and "scale 0.962" in html_text
    assert html_text.count("<tr>") == 1 + 3 and "outside surrogate.scale_range" in html_text
    assert "Pose search</strong>: not run" in html_text
    assert "surrogate from donor sub-07" in summary_html(logs)
    assert "not applicable (surrogate)" in summary_html(logs)


def test_surrogate_pose_search_line_in_words(fake_output):
    from monkeybiz.reports.core import collect_subject, surrogate_html
    from monkeybiz.utils.bids import surrogate_sidecar_path

    _add_surrogate(fake_output)
    path = surrogate_sidecar_path(fake_output, "01")
    side = json.loads(path.read_text())
    start = {"rotations_deg": [[0, 0, 0], [30, 0, 0]], "metric": [-0.41, -0.52],
             "dice": [0.61, 0.88], "plausible": [False, True], "chosen": 1,
             "chosen_rotation_deg": [30.0, 0.0, 0.0], "best": 1}  # fmt: skip
    side["PoseSearch"] = {"donor": {"Subject": "sub-07", "StudyPath": "/study"},
                          "start": start, "rotations": [[30.0, 0.0, 0.0]],
                          "failed": [{"donor": {}, "reason": "registration failed: x"}]}
    path.write_text(json.dumps(side))
    html_text = surrogate_html(collect_subject(fake_output, "01", RUN))
    assert ("Pose search</strong>: against donor sub-07 of /study: start 1 of 2 (rotation "
            "[30, 0, 0] degrees about x, y, z; MI -0.5200, Dice 0.880); 1 failed "
            "attempt(s)") in html_text
    assert "rotations_deg" not in html_text


def test_surrogate_reportlet_is_written_only_with_a_sidecar(fake_output):
    from monkeybiz.reports.core import collect_subject, write_text_reportlets

    written = write_text_reportlets(collect_subject(fake_output, "01", RUN))
    assert not any("desc-surrogate_" in p.name for p in written)
    _add_surrogate(fake_output)
    written = write_text_reportlets(collect_subject(fake_output, "01", RUN))
    assert any("desc-surrogate_" in p.name for p in written)


def test_stale_surrogate_sidecar_is_not_a_surrogate(fake_output):
    """A raw T1w plus a stale saved surrogate (ignored by the planner): the anatomy did
    not use it, so no Surrogate anatomy section and no surrogate Anatomy line."""
    from monkeybiz.reports.core import (
        collect_subject,
        summary_html,
        surrogate_sidecar,
        write_text_reportlets,
    )
    from tests.surrogate_helpers import example_record, save_surrogate

    source = fake_output / "sub-01" / "anat" / "sub-01_desc-preproc_T1w.nii.gz"
    save_surrogate(fake_output, "01", example_record(), source)
    logs = collect_subject(fake_output, "01", RUN)
    assert surrogate_sidecar(logs) == {}
    assert "surrogate from donor" not in summary_html(logs)
    written = write_text_reportlets(logs)
    assert not any("desc-surrogate_" in p.name for p in written)


def test_clear_run_figures_keeps_the_surrogate_panel(tmp_path):
    from monkeybiz.workflows.reports import clear_run_figures

    fig = tmp_path / "sub-01" / "figures"
    fig.mkdir(parents=True)
    keep = fig / "sub-01_desc-surrogatect_T1w.svg"
    keep.write_text("x")
    gone = fig / "sub-01_desc-brain_mask.svg"
    gone.write_text("x")
    clear_run_figures(tmp_path, "01", [None])
    assert keep.exists() and not gone.exists()


def test_surrogate_warning_is_counted(fake_output):
    from monkeybiz.reports.core import collect_subject, warnings_table

    _add_surrogate(fake_output)
    table = warnings_table(collect_subject(fake_output, "01", RUN))
    assert "surrogate_anatomy" in table and "anatomy is a surrogate from donor sub-07" in table


def _write_bv(fake_output, **updates) -> None:
    log = fake_output / "sub-01" / "ses-01" / "log"
    qc = json.loads((log / "qc.json").read_text())
    qc["anat_wf.anat_preproc_wf"]["brain_volume"].update(updates)
    (log / "qc.json").write_text(json.dumps(qc))


def test_anatqc_shows_head_brain_dice_masked_mi_and_the_head_registration_retry(fake_output):
    """A retry won by the head registration's affine: the Dice row (first and kept, with
    the retry mark), the masked MI of the kept start, and the retry text (no offset)."""
    from monkeybiz.reports.core import anatqc_html, collect_subject

    start = _start_record()
    cands = start["retry"]["candidates"]
    cands[0]["masked_mi"] = -0.120
    cands[1].update(masked_mi=-0.338, start="head registration", offset_mm=[0.0, 0.0, 0.0])
    _write_bv(fake_output, initialisation_search=_search(start), template_mask_ml=71.2,
              template_mask_within_range=True, brain_extraction_failed=False,
              head_brain_dice=0.602, head_brain_dice_kept=0.960, min_head_brain_dice=0.75,
              kept_masked_mi=-0.338, max_masked_mi=-0.185)  # fmt: skip
    table = anatqc_html(collect_subject(fake_output, "01"))
    row = next(r for r in table.split("<tr>") if "head / brain mask agreement" in r)
    assert "first start 0.602, kept 0.960" in row and ">= 0.75" in row and "retry" in row
    row = next(r for r in table.split("<tr>") if "masked MI of the kept start" in r)
    assert "-0.338" in row and "<= -0.185" in row and "pass" in row
    row = next(r for r in table.split("<tr>") if "brain extraction retry" in r)
    assert "the retry from the head registration&#x27;s affine kept" in row
    assert "moved by" not in row
    assert "lowest masked MI within the scale range" in row
    assert "masked MI per start: -0.120, -0.338" in row


def test_anatqc_masked_mi_above_its_limit_is_an_advisory(fake_output):
    from monkeybiz.reports.core import anatqc_html, collect_subject

    _write_bv(fake_output, kept_masked_mi=-0.1, max_masked_mi=-0.185,
              head_brain_dice=0.5, head_brain_dice_kept=0.5, min_head_brain_dice=0.75)  # fmt: skip
    table = anatqc_html(collect_subject(fake_output, "01"))
    row = next(r for r in table.split("<tr>") if "masked MI of the kept start" in r)
    assert "advisory" in row
    row = next(r for r in table.split("<tr>") if "head / brain mask agreement" in r)
    assert "FAIL" in row and "kept" not in row.split("first start")[1].split("</td>")[0]


def test_anatqc_shows_a_ct_rescue(fake_output):
    """A rescued extraction: the amber alert replaces the red one, and the CT clip row
    says the cap was lifted, the removed percentage and that the ratio was not checked."""
    from monkeybiz.reports.core import anatqc_html, collect_subject

    log = fake_output / "sub-01" / "ses-01" / "log"
    rescue = {"attempted": True, "clipped_ml": 78.0, "within_range": True,
              "removed_frac": 0.35, "range": [45.0, 100.0]}  # fmt: skip
    _write_bv(fake_output, ct_rescue=rescue, brain_extraction_failed=False,
              template_mask_ml=120.0, brain_volume_ml_range=[45.0, 100.0])  # fmt: skip
    qc = json.loads((log / "qc.json").read_text())
    qc["anat_wf.anat_preproc_wf"].setdefault("brainmask", {}).update(
        template_mask_ml=120.0, brain_mask_removed_frac=0.4, ct_removed_frac=0.35,
        ct={"cap_lifted": True, "removed_frac": 0.35, "rescue": rescue},
        ct_registration_check={"dice": 0.9, "min_ct_dice": 0.8, "ratio": 1.4,
                               "ct_skull_to_brain_volume_ratio": [1.0, 1.2],
                               "volume_ratio_checked": False})  # fmt: skip
    (log / "qc.json").write_text(json.dumps(qc))
    table = anatqc_html(collect_subject(fake_output, "01"))
    assert "Brain extraction rescued by the CT clip" in table
    assert "Brain extraction failed" not in table and "alert-warning" in table
    row = next(r for r in table.split("<tr>") if "after a failed brain extraction" in r)
    assert "cap lifted: the extraction had failed" in row and "35.0 %" in row
    assert "not checked (rescue)" in table


def test_anatqc_shows_a_refused_ct_rescue(fake_output):
    """A rescue attempted but outside the species range: the red failure alert stays, no
    amber alert, and the CT clip row says the clipped mask was refused."""
    from monkeybiz.reports.core import anatqc_html, collect_subject

    log = fake_output / "sub-01" / "ses-01" / "log"
    rescue = {"attempted": True, "clipped_ml": 104.0, "within_range": False,
              "removed_frac": 0.13, "range": [45.0, 100.0]}  # fmt: skip
    _write_bv(fake_output, ct_rescue=rescue, brain_extraction_failed=True,
              template_mask_ml=120.0, brain_volume_ml_range=[45.0, 100.0])  # fmt: skip
    qc = json.loads((log / "qc.json").read_text())
    qc["anat_wf.anat_preproc_wf"].setdefault("brainmask", {}).update(
        template_mask_ml=120.0, brain_mask_removed_frac=0.13, ct_removed_frac=0.13,
        ct={"cap_lifted": True, "removed_frac": 0.13, "rescue": rescue})  # fmt: skip
    (log / "qc.json").write_text(json.dumps(qc))
    table = anatqc_html(collect_subject(fake_output, "01"))
    assert "Brain extraction failed" in table and "alert-danger" in table
    assert "Brain extraction rescued by the CT clip" not in table
    row = next(r for r in table.split("<tr>") if "after a failed brain extraction" in r)
    assert "clipped mask 104.0 mL, refused" in row


def test_anatqc_describes_a_kept_head_registration_start(fake_output):
    """The head registration's affine kept: the start row says no search ran, the
    full-domain row says the masked MI ranked (it breaks ties) and never reads n/a, and
    the search-start figure title carries the note."""
    from monkeybiz.interfaces.reports import search_start_title
    from monkeybiz.reports.core import anatqc_html, collect_subject

    start = _start_record()
    start.update(start="head registration", offset_mm=[0.0, 0.0, 0.0])
    cands = start["retry"]["candidates"]
    cands[0]["masked_mi"] = -0.120
    cands[1].update(masked_mi=-0.338, start="head registration", offset_mm=[0.0, 0.0, 0.0],
                    full_domain_mi=None)  # fmt: skip
    found = {"full_domain_mi": None, "start": start}  # no search ran
    _write_bv(fake_output, initialisation_search=found, template_mask_ml=71.2,
              template_mask_within_range=True, brain_extraction_failed=False)  # fmt: skip
    table = anatqc_html(collect_subject(fake_output, "01"))
    row = next(r for r in table.split("<tr>") if "brain extraction start<" in r)
    assert "the head registration&#x27;s affine (no search)" in row
    row = next(r for r in table.split("<tr>") if "full-domain similarity" in r)
    assert "breaks ties" in row and "ranks the starts" not in row and "n/a" not in row
    assert "retry kept the head registration's affine (no search, not scored)" in row
    title = search_start_title(start)
    assert "head registration's affine kept (no search)" in title
    assert "moved by" not in title


def test_anatqc_shows_why_a_rescue_was_not_possible(fake_output):
    from monkeybiz.reports.core import anatqc_html, collect_subject

    log = fake_output / "sub-01" / "ses-01" / "log"
    qc = json.loads((log / "qc.json").read_text())
    qc["anat_wf.anat_preproc_wf"].setdefault("brainmask", {}).update(
        template_mask_ml=1.7, brain_mask_removed_frac=0.0,
        ct={"cap_lifted": False, "extraction_failed": True, "rescue_eligible": False,
            "rescue_ineligible_reason": "the warped template mask is 1.7 mL, below 45 mL: "
            "a clip cannot grow it"}, ct_removed_frac=0.0)  # fmt: skip
    (log / "qc.json").write_text(json.dumps(qc))
    table = anatqc_html(collect_subject(fake_output, "01"))
    assert "a clip cannot grow it" in table


def test_anatqc_leaves_out_rows_whose_keys_are_absent(fake_output):
    """Older or reused anatomy: none of the new rows, and no 'None' in the table."""
    from monkeybiz.reports.core import anatqc_html, collect_subject

    table = anatqc_html(collect_subject(fake_output, "01"))
    for label in ("head / brain mask agreement", "masked MI of the kept start",
                  "after a failed brain extraction", "rescue not possible",
                  "rescued by the CT clip"):  # fmt: skip
        assert label not in table
    assert "None" not in table
