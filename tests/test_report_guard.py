"""A report figure never fails the run, and the other report
safeguards: stale figures cleared per run, sessions from another run flagged, a text
reportlet guarded on its own, FD statistics on one frame set, PET-grid figures cropped.

Figure failures are forced with ``monkeypatch`` on the plotting function (or on the
niworkflows/PETPrep method that draws), then the interface, a Nipype workflow holding it,
and ``--reports-only``'s rebuild are run as they run for real.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from tests.test_reports import CRASH, RUN, fake_output  # noqa: F401 - the fixture

PREFIX = "sub-01_ses-01_trc-X"


def _boom(*args, **kwargs):
    raise RuntimeError("matplotlib fell over")


def _tacs(tmp_path: Path) -> Path:
    tsv = tmp_path / "tacs.tsv"
    tsv.write_text("frame_start\tframe_end\ta\n0\t60\t1\n60\t120\t2\n")
    return tsv


def test_failing_plot_gives_placeholder_and_warning(tmp_path, monkeypatch):
    from monkeybiz.interfaces import reports as rp

    monkeypatch.setattr(rp, "plot_tacs", _boom)
    warnings_file = tmp_path / "warnings" / "pet_wf.tac_reports_wf.tacs_rpt_X.json"
    iface = rp.TACsRPT(tacs_file=str(_tacs(tmp_path)), figure="tacs seg-X",
                       warnings_file=str(warnings_file))  # fmt: skip
    result = iface.run(cwd=str(tmp_path))
    svg = Path(result.outputs.out_report).read_text()
    assert rp.PLACEHOLDER_MARK in svg
    assert "RuntimeError: matplotlib fell over" in svg and "tacs seg-X" in svg
    entries = json.loads(warnings_file.read_text())
    assert entries == [rp.figure_warning("tacs seg-X", "RuntimeError: matplotlib fell over")]
    assert entries[0]["stage"] == "report"


def test_guard_inputs_do_not_change_the_hash(tmp_path):
    """``figure`` and ``warnings_file`` (which names the run) never rerun a cached node."""
    from monkeybiz.interfaces.reports import TACsRPT

    tsv = str(_tacs(tmp_path))
    a = TACsRPT(tacs_file=tsv, figure="a", warnings_file="/run1/w.json")
    b = TACsRPT(tacs_file=tsv, figure="b", warnings_file="/run2/w.json")
    assert a.inputs.get_hashval()[1] == b.inputs.get_hashval()[1]


def test_niworkflows_and_petprep_reportlets_are_guarded(tmp_path, monkeypatch):
    from niworkflows.interfaces.reportlets.masks import SimpleShowMaskRPT
    from petprep.interfaces.motion import MotionPlot

    from monkeybiz.interfaces.reportlets import SafeMotionPlot, SafeShowMaskRPT
    from monkeybiz.interfaces.reports import PLACEHOLDER_MARK

    img = tmp_path / "img.nii.gz"
    nib.Nifti1Image(np.ones((4, 4, 4), np.float32), np.eye(4)).to_filename(img)
    monkeypatch.setattr(SimpleShowMaskRPT, "_generate_report", _boom)
    mask = SafeShowMaskRPT(background_file=str(img), mask_file=str(img), figure="brainmask")
    (tmp_path / "a").mkdir()
    out = mask.run(cwd=str(tmp_path / "a")).outputs.out_report
    assert PLACEHOLDER_MARK in Path(out).read_text()

    monkeypatch.setattr(MotionPlot, "_run_interface", _boom)
    (tmp_path / "b").mkdir()
    plot = SafeMotionPlot(original_pet=str(img), corrected_pet=str(img), figure="hmc")
    out = plot.run(cwd=str(tmp_path / "b")).outputs.svg_file
    assert PLACEHOLDER_MARK in Path(out).read_text()


def test_workflow_with_a_failing_figure_finishes(tmp_path, monkeypatch):
    """A report workflow whose figure raises runs to the end (no Nipype crash) and sinks
    the placeholder; the warning lands in the per-stage warnings folder."""

    from monkeybiz.interfaces import reports as rp
    from monkeybiz.interfaces.bids import SinkContext
    from monkeybiz.workflows.reports import figure_warnings_prefix, init_tac_reports_wf

    monkeypatch.setattr(rp, "plot_tacs", _boom)
    out = tmp_path / "out"
    warnings_dir = out / "sub-01" / "log" / RUN / "warnings"
    ctx = SinkContext(output_dir=out, dataset_links={}, config_files=[])
    wf = init_tac_reports_wf(
        ctx=ctx, pet_file=f"sub-01/ses-01/pet/{PREFIX}_pet.nii.gz", atlas_labels=["X"],
        ref_names=[], units="kBq/mL",
        warnings_prefix=figure_warnings_prefix(warnings_dir, "pet_ses_01_trc_X_wf"),
    )  # fmt: skip
    wf.base_dir = str(tmp_path / "work")
    wf.inputs.inputnode.tacs = [str(_tacs(tmp_path))]
    wf.run(plugin="Linear")  # raises on any node crash
    figure = out / "sub-01" / "figures" / f"{PREFIX}_desc-tacs_seg-X_pet.svg"
    assert rp.PLACEHOLDER_MARK in figure.read_text()
    (written,) = warnings_dir.glob("pet_ses_01_trc_X_wf.*.json")
    assert json.loads(written.read_text())[0]["stage"] == "report"
    sink = [n for n in wf._get_all_nodes() if n.name.startswith("ds_report")][0]
    assert sink.overwrite is True  # rewritten every run (the run cleared its figures)


def test_placeholder_in_rebuilt_report(fake_output, monkeypatch):  # noqa: F811
    """``--reports-only``: a figure whose plotting fails is a placeholder panel in the
    report, and the rest of the report is built."""
    from monkeybiz.interfaces import reports as rp
    from monkeybiz.reports.core import generate_report

    monkeypatch.setattr(rp, "plot_tacs", _boom)
    report = generate_report(fake_output, "01", rebuild=True)
    figure = fake_output / "sub-01" / "figures" / f"{PREFIX}_desc-tacs_seg-phantom_pet.svg"
    assert rp.PLACEHOLDER_MARK in figure.read_text()
    assert f"figures/{figure.name}" in report.read_text()


def test_figure_crash_alone_is_not_an_unfinished_run(fake_output):  # noqa: F811
    from monkeybiz.reports.core import collect_subject, is_figure_crash, summary_html

    log = fake_output / "sub-01" / "ses-01" / "log"
    crash = Path(json.loads((log / "warnings.json").read_text())["crash_files"][0])
    assert not is_figure_crash(crash)
    crash.write_text(CRASH.replace("ct_coreg_wf.squeeze_ct", "tac_reports_wf.tacs_rpt_X"))
    assert is_figure_crash(crash)
    for name in ("warnings.json", "timings.json"):  # the session itself finished
        data = json.loads((log / name).read_text())
        data["partial"] = False
        (log / name).write_text(json.dumps(data))
    text = summary_html(collect_subject(fake_output, "01"))
    assert "did not finish" not in text
    assert "report figure node(s) crashed" in text


def test_session_from_another_run_is_flagged(fake_output):  # noqa: F811
    from monkeybiz.reports.core import collect_subject, run_of_session, summary_html

    newer = "20260928-120000_11111111-1111-1111-1111-111111111111"
    (fake_output / "sub-01" / "log" / newer).mkdir()
    (fake_output / "sub-01" / "log" / newer / "monkeybiz.toml").write_text(
        (fake_output / "sub-01" / "log" / RUN / "monkeybiz.toml").read_text())
    logs = collect_subject(fake_output, "01")
    assert logs.run_uuid == newer
    session = logs.sessions[0]  # run_start 2026-09-27T00:00:00+02:00: the older run
    runs = [RUN, newer]
    assert run_of_session(session, runs) == RUN
    text = summary_html(logs)
    assert "Session log(s) from another run" in text and RUN in text
    assert "Session log(s) from another run" not in summary_html(
        collect_subject(fake_output, "01", RUN))


def test_failing_text_reportlet_is_an_alert(fake_output, monkeypatch):  # noqa: F811
    from monkeybiz.reports import core

    monkeypatch.setattr(core, "coregsummary_html", _boom)
    written = core.write_text_reportlets(core.collect_subject(fake_output, "01"))
    by_name = {p.name: p.read_text() for p in written}
    assert "could not be written" in by_name[f"{PREFIX}_desc-coregsummary_pet.html"]
    assert "matplotlib fell over" in by_name[f"{PREFIX}_desc-coregsummary_pet.html"]
    assert "could not be written" not in by_name["sub-01_desc-summary_T1w.html"]


def test_errors_section_without_a_run(fake_output):  # noqa: F811
    """No run folder at all: the Errors path is the log folder, not ``log/null``."""
    import shutil

    from monkeybiz.reports.core import generate_report

    shutil.rmtree(fake_output / "sub-01" / "log" / RUN)
    text = generate_report(fake_output, "01").read_text()
    assert "log/null" not in text and "log/None" not in text


def test_clear_run_figures(tmp_path):
    from monkeybiz.workflows.reports import clear_run_figures

    figures = tmp_path / "sub-01" / "figures"
    figures.mkdir(parents=True)
    names = ["sub-01_desc-brain_mask.svg", "sub-01_desc-summary_T1w.html",
             "sub-01_ses-A_trc-X_desc-ct_pet.svg", "sub-01_ses-B_trc-X_desc-ct_pet.svg"]
    for name in names:
        (figures / name).write_text("x")
    removed = {p.name for p in clear_run_figures(tmp_path, "01", ["A"])}
    assert removed == set(names[:3])
    assert [p.name for p in figures.iterdir()] == [names[3]]
    (figures / "sub-01_trc-X_desc-ct_pet.svg").write_text("x")  # a dataset without sessions
    assert {p.name for p in clear_run_figures(tmp_path, "01", [None])} == {
        names[3], "sub-01_trc-X_desc-ct_pet.svg"}
    assert clear_run_figures(tmp_path, "02", ["A"]) == []


def test_refresh_session_logs_picks_up_late_figure_warnings(tmp_path):
    from monkeybiz.cli.run import refresh_session_logs

    warnings_dir = tmp_path / "log" / RUN / "warnings"
    warnings_dir.mkdir(parents=True)
    (warnings_dir / "pet_wf.tac_reports_wf.tacs_rpt_X.json").write_text(json.dumps(
        [{"stage": "report", "message": "report figure tacs seg-X failed"}]))
    out_file = tmp_path / "ses-01" / "log" / "warnings.json"
    node = SimpleNamespace(name="log_01", inputs=SimpleNamespace(
        notes=[], out_file=str(out_file), warnings_dir=str(warnings_dir),
        stage_roots=["anat_wf", "pet_wf"]))  # fmt: skip
    graph = SimpleNamespace(nodes=lambda: [node, SimpleNamespace(name="other")])
    assert refresh_session_logs(graph) == [out_file]
    data = json.loads(out_file.read_text())
    assert data["partial"] is False and data["warnings"][0]["stage"] == "report"


def test_fd_summary_frame_set_and_timing_mismatch(tmp_path):
    from monkeybiz.interfaces.reports import fd_summary

    tsv = tmp_path / "c.tsv"
    tsv.write_text("framewise_displacement\nn/a\n0.2\n0.9\n0.1\n")
    st = fd_summary(str(tsv), [60, 60, 180, 300], 0.5)
    assert st["fd_max"] == pytest.approx(0.9) and st["fd_mean"] == pytest.approx(0.4)
    assert st["s_above"] == pytest.approx(180)
    assert fd_summary(str(tsv), [60, 60], 0.5)["s_above"] is None  # not one per row
    assert fd_summary(str(tsv), [], 0.5)["s_above"] is None


def test_label_contours_cropped_to_the_brain(tmp_path):
    from monkeybiz.interfaces.reports import CROP_MARGIN_VOXELS, crop_to_mask, plot_label_contours

    shape = (40, 40, 30)
    back = nib.Nifti1Image(np.random.default_rng(0).random(shape).astype(np.float32),
                           np.diag([1.2, 1.2, 1.2, 1]))  # fmt: skip
    brain = np.zeros(shape, np.uint8)
    brain[15:25, 12:22, 10:18] = 1
    brain_img = nib.Nifti1Image(brain, back.affine)
    region = nib.Nifti1Image((brain * (np.indices(shape)[0] < 20)).astype(np.uint8),
                             back.affine)  # fmt: skip
    cropped = crop_to_mask([back, region], brain_img)
    m = CROP_MARGIN_VOXELS
    assert cropped[0].shape == (10 + 2 * m, 10 + 2 * m, 8 + 2 * m)
    assert np.allclose(cropped[0].affine[:3, 3], back.affine[:3, :3] @ [15 - m, 12 - m, 10 - m])
    out = plot_label_contours(back, [("left", region)], str(tmp_path / "c.svg"), crop=brain_img)
    assert Path(out).stat().st_size > 0
    other = nib.Nifti1Image(np.ones((5, 5, 5), np.uint8), np.eye(4))  # another grid: no crop
    assert crop_to_mask([other], brain_img)[0] is other


def test_crop_margin_in_mm():
    """``margin_mm`` is converted per axis with the mask's voxel sizes (rounded up), and
    the crop stops at the image edge."""
    from monkeybiz.interfaces.reports import crop_to_mask

    shape = (40, 40, 40)
    affine = np.diag([0.5, 1.0, 2.0, 1.0])
    back = nib.Nifti1Image(np.zeros(shape, np.float32), affine)
    brain = np.zeros(shape, np.uint8)
    brain[15:25, 15:25, 15:25] = 1
    (cropped,) = crop_to_mask([back], nib.Nifti1Image(brain, affine), margin_mm=5.0)
    # 5 mm: 10 voxels of 0.5 mm, 5 of 1 mm, 3 of 2 mm (2.5 rounded up)
    assert cropped.shape == (10 + 2 * 10, 10 + 2 * 5, 10 + 2 * 3)
    (edge,) = crop_to_mask([back], nib.Nifti1Image(brain, affine), margin_mm=100.0)
    assert edge.shape == shape


def _contours(svg: str) -> list[tuple[str, str]]:
    """``(path, stroke colour)`` of every contour (matplotlib's ``QuadContourSet`` groups)."""
    import re

    out = []
    for group in re.findall(r'<g id="QuadContourSet_\d+">(.*?)</g>', svg, re.S):
        out += re.findall(r'd="([^"]+)"[^>]*stroke: (#\w+)', group)
    return out


def _pet_and_t1w(shape=(40, 40, 30)):
    rng = np.random.default_rng(0)
    affine = np.diag([1.2, 1.2, 1.2, 1])
    pet = nib.Nifti1Image(rng.random(shape).astype(np.float32), affine)
    # the T1w as antsApplyTransforms writes it onto the PET grid: header off in the last digits
    t1w = nib.Nifti1Image(5 * rng.random(shape).astype(np.float32), affine + 1e-5)
    brain = np.zeros(shape, np.uint8)
    brain[10:30, 10:30, 5:25] = 1
    regions = []
    for name, sl in (("left", np.s_[12:20, 12:28, 8:20]), ("right", np.s_[20:28, 12:28, 8:20])):
        data = np.zeros(shape, np.uint8)
        data[sl] = 1
        regions.append((name, nib.Nifti1Image(data, affine)))
    return pet, t1w, nib.Nifti1Image(brain, affine), regions


def test_roi_panel_flickers_to_the_t1w_with_the_same_contours(tmp_path):
    """At rest the ROIs over the PET (nireports' foreground, paused at opacity 1), on
    hover the same contours over the T1w (the background), each state labelled."""
    from monkeybiz.interfaces.reports import FLICKER_LABELS, plot_label_contours

    pet, t1w, brain, regions = _pet_and_t1w()
    out = plot_label_contours(pet, regions, str(tmp_path / "f.svg"), title="atlas",
                              crop=brain, hover_background=t1w)  # fmt: skip
    svg = Path(out).read_text()
    # the flicker markup of the coregistration panel (compose_view)
    assert "@keyframes flickerAnimation" in svg and ".foreground-svg:hover" in svg
    assert svg.count('class="background-svg"') == 1 and svg.count('class="foreground-svg"') == 1
    under, rest = svg.split('class="foreground-svg"')
    assert min(under.count("<image"), rest.count("<image")) >= 21  # both: 3 rows x 7 cuts
    assert "<!-- T1w -->" in under and "<!-- PET -->" in rest  # the corner labels
    assert FLICKER_LABELS == ("PET", "T1w")
    assert "<!-- atlas -->" in under  # the legend once, below both states
    contours = _contours(rest)
    assert contours and contours == _contours(under)  # the contours are fixed
    assert {c for _, c in contours} == {"#2a78d6", "#eb6834"}

    plain = Path(plot_label_contours(pet, regions, str(tmp_path / "p.svg"), crop=brain))
    assert "foreground-svg" not in plain.read_text()  # without a hover image: as before


def test_roi_panel_hover_image_on_another_grid_is_a_placeholder(tmp_path):
    """A hover image off the PET grid fails the figure (guarded), never the run."""
    from monkeybiz.interfaces.reports import PLACEHOLDER_MARK, LabelContoursRPT, on_grid

    pet, _, brain, regions = _pet_and_t1w()
    other = nib.Nifti1Image(np.ones((20, 20, 15), np.float32), np.diag([2.4, 2.4, 2.4, 1]))
    with pytest.raises(ValueError, match="not on the grid"):
        on_grid(other, pet)
    files = {}
    for name, img in [("pet", pet), ("brain", brain), ("other", other), *regions]:
        files[name] = str(tmp_path / f"{name}.nii.gz")
        img.to_filename(files[name])
    iface = LabelContoursRPT(in_file=files["pet"], in_masks=[files["left"]],
                             crop_mask=files["brain"], hover_file=files["other"],
                             figure="ref")  # fmt: skip
    out = iface.run(cwd=str(tmp_path)).outputs.out_report
    assert PLACEHOLDER_MARK in Path(out).read_text()


def test_failing_t1w_on_pet_grid_gives_pet_only_panels(tmp_path, monkeypatch):
    """The guarded ``t1w_petgrid`` node of a run never fails it: on error a
    ``report`` warning, no image, and the ROI panels drawn PET-only (no flicker)."""
    from monkeybiz.conf import load_config
    from monkeybiz.interfaces import reports as rp
    from monkeybiz.interfaces.bids import SinkContext
    from monkeybiz.workflows.reports import figure_warnings_prefix, init_atlas_reports_wf
    from tests.test_reports import IDENTITY_ITK

    monkeypatch.setattr(rp, "_apply", _boom)
    pet, t1w, brain, regions = _pet_and_t1w()
    files = {}
    for name, img in [("pet", pet), ("t1w", t1w), ("brain", brain), *regions]:
        files[name] = str(tmp_path / f"{name}.nii.gz")
        img.to_filename(files[name])
    xfm = tmp_path / "xfm.txt"
    xfm.write_text(IDENTITY_ITK)
    out = tmp_path / "out"
    warnings_dir = out / "sub-01" / "log" / RUN / "warnings"
    ctx = SinkContext(output_dir=out, dataset_links={}, config_files=[])
    wf = init_atlas_reports_wf(
        load_config(), ctx=ctx, pet_file=f"sub-01/ses-01/pet/{PREFIX}_pet.nii.gz",
        atlas_labels=[], ref_names=["left", "right"],
        warnings_prefix=figure_warnings_prefix(warnings_dir, "pet_ses_01_trc_X_wf"),
    )  # fmt: skip
    wf.base_dir = str(tmp_path / "work")
    i = wf.inputs.inputnode
    i.petref, i.brain_mask, i.t1w_preproc = files["pet"], files["brain"], files["t1w"]
    i.ref_mask, i.t1w2petref_xfm = [files["left"], files["right"]], str(xfm)
    wf.run(plugin="Linear")  # raises on any node crash
    svg = (out / "sub-01" / "figures" / f"{PREFIX}_desc-ref_pet.svg").read_text()
    assert rp.PLACEHOLDER_MARK not in svg and "foreground-svg" not in svg  # PET only
    assert _contours(svg)
    (written,) = warnings_dir.glob("pet_ses_01_trc_X_wf.atlas_reports_wf.t1w_petgrid.json")
    (entry,) = json.loads(written.read_text())
    assert entry["stage"] == "report"
    assert entry["message"] == rp.HOVER_FAILED.format(
        error="RuntimeError: matplotlib fell over")


def test_guarded_resample_writes_the_t1w_on_the_pet_grid(tmp_path):
    """Without an error the guarded resampler gives the image on the reference grid."""
    from monkeybiz.interfaces.reports import GuardedResampleRPT
    from tests.test_reports import IDENTITY_ITK

    pet, t1w, _, _ = _pet_and_t1w()
    pet.to_filename(tmp_path / "pet.nii.gz")
    t1w.to_filename(tmp_path / "t1w.nii.gz")
    (tmp_path / "xfm.txt").write_text(IDENTITY_ITK)
    res = GuardedResampleRPT(input_image=str(tmp_path / "t1w.nii.gz"),
                             reference_image=str(tmp_path / "pet.nii.gz"),
                             transforms=[str(tmp_path / "xfm.txt")],
                             invert_transform_flags=[True]).run(cwd=str(tmp_path))  # fmt: skip
    assert nib.load(res.outputs.out_file).shape == pet.shape
