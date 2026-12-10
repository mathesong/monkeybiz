"""The group-level report: one row per subject/session, sorted so outliers surface first.

A fake output directory with five subjects: two unremarkable one-session runs, one
session that crashed after writing its own (partial) log, one with a clear FD outlier,
and one whose run crashed before any session ever wrote a log at all (only its top-level
``log/<run_uuid>/`` exists, with the configuration snapshot and a crash file). Every file
the group builder reads (``qc.json``, ``warnings.json``, the confounds TSV, the PET
sidecar, the configuration snapshot) is written directly, as :mod:`tests.test_reports`
does for the subject report; :mod:`monkeybiz.reports.group` reuses
:mod:`monkeybiz.reports.core`'s own readers, so this only has to exercise them, not
duplicate their parsing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import toml

RUN = "20260927-000000_00000000-0000-0000-0000-000000000000"


def _tsv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["\t".join(header)] + ["\t".join(str(v) for v in r) for r in rows]
    path.write_text("\n".join(lines) + "\n")


def _snapshot(out: Path, subject: str) -> None:
    run_dir = out / f"sub-{subject}" / "log" / RUN
    run_dir.mkdir(parents=True)
    if subject == "04":  # a snapshot without species or config-file records
        snapshot = {"monkeybiz": {"layers": {"settings": {"fd_threshold_mm": 0.5}}}}
    else:
        snapshot = {"monkeybiz": {
            "layers": {"settings": {"fd_threshold_mm": 0.5}, "species": {"name": "cynomolgus"}},
            "config_files": [{"layer": "species", "name": "cynomolgus", "path": "/x.yaml",
                              "sha256": "1" * 64},
                             {"layer": "settings", "path": "/out/logs/settings-abc.json",
                              "sha256": "abcdef123456" + "0" * 52}]}}  # fmt: skip
    (run_dir / "monkeybiz.toml").write_text(toml.dumps(snapshot))


def _normal_session(out: Path, subject: str, fd: list, jacobian: tuple, coreg_dice: float,
                    centroid_mm: float = 1.0, warnings: list | None = None) -> None:
    """A finished session: anatomical and PET QC, a confounds TSV, no warnings (or the
    ``warnings.json`` entries given)."""
    _snapshot(out, subject)
    prefix = f"sub-{subject}_ses-01_trc-X"
    wf = "pet_ses_01_trc_X_wf"
    pet = out / f"sub-{subject}" / "ses-01" / "pet"
    (pet / f"{prefix}_desc-hmc_petref.nii.gz").parent.mkdir(parents=True, exist_ok=True)
    (pet / f"{prefix}_desc-hmc_petref.nii.gz").touch()
    (pet / f"{prefix}_desc-preproc_pet.json").write_text(json.dumps({
        "FrameTimesStart": [0, 60, 120, 180], "FrameDuration": [60, 60, 60, 60],
        "Sources": []}))  # fmt: skip
    _tsv(pet / f"{prefix}_desc-confounds_timeseries.tsv",
         ["framewise_displacement"], [[v] for v in fd])  # fmt: skip

    log = out / f"sub-{subject}" / "ses-01" / "log"
    log.mkdir(parents=True)
    qc = {
        "anat_wf.anat_preproc_wf": {
            "jacobian": {"jacobian_min": jacobian[0], "jacobian_max": jacobian[1]},
            "segmentation": {"segmentation_method": "atropos", "gm_fraction": 0.6},
            "template_mask": {"template_mask_dice": 0.95},
        },
        f"{wf}.pet_coreg_wf": {"dice_ct_skull_interior_t1w_mask": coreg_dice,
                               "initial_to_final_translation_mm": centroid_mm},  # fmt: skip
        f"{wf}.ct_coreg_wf": {"mode_used": "identity"},
        f"{wf}.atlases_to_pet_wf": {"phantom": {"n_regions": 4, "n_flagged": 0}},
    }  # fmt: skip
    (log / "qc.json").write_text(json.dumps(qc))
    (log / "warnings.json").write_text(json.dumps(
        {"partial": False, "crash_files": [], "warnings": warnings or []}))
    (log / "timings.json").write_text(json.dumps(
        {"partial": False, "crash_files": [], "run_start": "2026-09-27T00:00:00+02:00",
         "run_wall_s": 10.0, "stages": {}}))  # fmt: skip


def _crashed_before_any_log(out: Path, subject: str) -> None:
    """A subject whose run crashed before any session ever wrote its own log folder.

    Only ``log/<run_uuid>/`` exists (the configuration snapshot, written up front when
    the subject workflow is built, and a crash file); there is no ``log/warnings.json``
    or ``ses-*/log/warnings.json`` anywhere, so :func:`collect_subject` finds no session
    at all. The crash must still be found through ``SubjectLogs.crash_files()``, which
    also scans this run folder.
    """
    run_dir = out / f"sub-{subject}" / "log" / RUN
    run_dir.mkdir(parents=True)
    (run_dir / "monkeybiz.toml").write_text(toml.dumps({"monkeybiz": {}}))
    crash = run_dir / "crash-20260927-000002-me-anat_wf-abc.txt"
    crash.write_text("Node: monkeybiz_wf.sub_wf.anat_wf\n")


def _crashed_session(out: Path, subject: str) -> None:
    """A session that crashed before the anatomical stage even finished."""
    run_dir = out / f"sub-{subject}" / "log" / RUN
    run_dir.mkdir(parents=True)
    crash = run_dir / "crash-20260927-000001-me-anat_preproc-abc.txt"
    crash.write_text("Node: monkeybiz_wf.sub_wf.anat_wf.anat_preproc_wf\n")
    log = out / f"sub-{subject}" / "ses-01" / "log"
    log.mkdir(parents=True)
    (log / "qc.json").write_text("{}")
    (log / "warnings.json").write_text(json.dumps(
        {"partial": True, "crash_files": [str(crash)], "warnings": []}))
    (log / "timings.json").write_text(json.dumps(
        {"partial": True, "crash_files": [str(crash)], "run_start": "2026-09-27T00:00:00+02:00",
         "run_wall_s": 2.0, "stages": {}}))  # fmt: skip


def fake_group_output(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    _normal_session(out, "01", [0.0, 0.03, 0.05, 0.07], (0.55, 2.0), 0.85)
    _crashed_session(out, "02")
    _normal_session(out, "03", [0.0, 5.0, 6.0, 4.0], (0.30, 2.0), 0.85)  # the FD outlier
    _normal_session(out, "04", [0.0, 0.02, 0.04, 0.06], (0.56, 2.1), 0.84)
    _crashed_before_any_log(out, "05")
    (out / "dataset_description.json").write_text(json.dumps({"Name": "x"}))
    return out


def test_collect_group_rows():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out = fake_group_output(Path(tmp))
        from monkeybiz.reports.group import collect_group

        rows = collect_group(out)
        by_subject = {r.subject: r for r in rows}
        assert set(by_subject) == {"01", "02", "03", "04", "05"}
        assert all(r.session == "01" for r in rows if r.subject != "05")

        row01 = by_subject["01"]
        assert row01.crashed is False
        assert row01.fd_mean_mm == pytest.approx(0.05)
        assert row01.fd_max_mm == pytest.approx(0.07)
        assert row01.coreg_dice == pytest.approx(0.85)
        assert row01.jacobian_min == pytest.approx(0.55)
        assert row01.gm_fraction == pytest.approx(0.6)
        assert row01.segmentation_method == "atropos"
        assert row01.normalisation_dice == pytest.approx(0.95)
        assert row01.ct_mode == "identity"
        assert row01.n_regions_below_coverage == 0
        assert row01.frac_time_above_fd == 0.0  # every frame below the 0.5 mm threshold
        assert (row01.species, row01.settings_sha256) == ("cynomolgus", "abcdef123456")
        row04 = by_subject["04"]  # no config-file records: the FD threshold still read
        assert row04.frac_time_above_fd == 0.0
        assert (row04.species, row04.settings_sha256) == (None, None)

        row02 = by_subject["02"]
        assert row02.crashed is True
        assert row02.fd_mean_mm is None
        assert any("crash file" in n for n in row02.notes)
        assert any("no PET series" in n for n in row02.notes)
        assert any("no anatomical QC" in n for n in row02.notes)

        row05 = by_subject["05"]
        assert row05.session is None
        assert row05.crashed is True  # found via SubjectLogs.crash_files(), not warnings.json
        assert any("crash file" in n for n in row05.notes)
        assert any("crash-20260927-000002" in n for n in row05.notes)


def test_group_tsv_columns_and_sort_order():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out = fake_group_output(Path(tmp))
        from monkeybiz.reports.group import (
            _TSV_COLUMNS,
            collect_group,
            sort_group_rows,
            write_group_tsv,
        )

        rows = sort_group_rows(collect_group(out))
        labels = [r.subject for r in rows]
        assert set(labels[:2]) == {"02", "05"}  # both crashed: always first, either order
        assert labels[2] == "03"  # the FD outlier: largest robust z-score among the rest
        assert rows[2].outlier_on in ("fd_mean_mm", "fd_max_mm", "frac_time_above_fd")
        assert not any(r.outlier for r in rows)  # three FD values: too few for a badge

        tsv_path = write_group_tsv(rows, out / "group.tsv")
        text = tsv_path.read_text()
        lines = text.strip("\n").split("\n")
        header = lines[0].split("\t")
        assert header == [name for name, _, _ in _TSV_COLUMNS]
        assert "outlier_on" in header and "outlier" in header
        body = [line.split("\t") for line in lines[1:]]
        assert [row[header.index("subject")] for row in body] == [f"sub-{s}" for s in labels]
        assert body[0][header.index("crashed")] == "true"
        assert body[1][header.index("crashed")] == "true"


def test_group_html_has_sortable_table_and_report_links():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out = fake_group_output(Path(tmp))
        from monkeybiz.reports.group import generate_group_report

        tsv_path, html_path = generate_group_report(out)
        assert tsv_path == out / "group.tsv" and tsv_path.is_file()
        assert html_path == out / "group.html"
        text = html_path.read_text()
        assert "<table" in text and "<script>" in text
        for subject in ("01", "02", "03", "04", "05"):
            assert f'href="sub-{subject}.html"' in text
        # the default order (crashed rows, then the outlier) is baked into the row order
        crashed_positions = [text.index(f'href="sub-{s}.html"') for s in ("02", "05")]
        outlier_position = text.index('href="sub-03.html"')
        assert max(crashed_positions) < outlier_position
        assert outlier_position < text.index('href="sub-01.html"')
        assert "badge-crashed" in text  # the status badge for sub-02 and sub-05


def test_group_rows_show_a_swapped_ct_and_an_uncovered_reference_region(tmp_path):
    """Deliberate failures, as the group table must show
    them: a CT from another session (large PET-to-CT header residual, CT skull interior
    much smaller than the T1w brain) and a reference region outside the PET field of view
    (named)."""
    from monkeybiz.reports.group import collect_group, write_group_tsv

    out = tmp_path / "out"
    for subject in ("01", "02", "03"):
        _normal_session(out, subject, [0.0, 0.01, 0.02, 0.03], (0.55, 2.0), 0.9)
        snap = out / f"sub-{subject}" / "log" / RUN / "monkeybiz.toml"
        snapshot = toml.loads(snap.read_text())
        snapshot["workflow"] = {"ref_mask_name": ["cerebellum", "wholegm"]}
        snap.write_text(toml.dumps(snapshot))
        qc_path = out / f"sub-{subject}" / "ses-01" / "log" / "qc.json"
        qc = json.loads(qc_path.read_text())
        wf = "pet_ses_01_trc_X_wf"
        qc[f"{wf}.ct_coreg_wf"].update({"header_residual_mm": 1.2, "header_residual_deg": 0.7,
                                        "tolerance_mm": 2.0, "tolerance_deg": 2.0})
        qc[f"{wf}.pet_coreg_wf"].update({"ct_skull_to_t1w_brain_ratio": 0.9,
                                         "ct_skull_to_brain_volume_ratio": [0.8, 1.1]})
        qc[f"{wf}.atlases_to_pet_wf"].update({
            "cerebellum": {"n_regions": 1, "n_flagged": 0},
            "wholegm": {"n_regions": 1, "n_flagged": 0}})  # fmt: skip
        if subject == "02":  # another animal's CT in this session
            qc[f"{wf}.ct_coreg_wf"].update({"mode_used": "register",
                                            "header_residual_mm": 11.8,
                                            "header_residual_deg": 6.2})  # fmt: skip
            qc[f"{wf}.pet_coreg_wf"]["ct_skull_to_t1w_brain_ratio"] = 0.77
        if subject == "03":  # PET cropped above the cerebellum
            qc[f"{wf}.atlases_to_pet_wf"]["cerebellum"]["n_flagged"] = 1
            qc[f"{wf}.atlases_to_pet_wf"]["phantom"]["n_flagged"] = 3
        qc_path.write_text(json.dumps(qc))

    rows = {r.subject: r for r in collect_group(out)}
    assert rows["01"].ct_residual_mm == pytest.approx(1.2)
    assert rows["01"].ref_regions_below_coverage == []
    assert rows["02"].ct_mode == "register"
    assert rows["02"].ct_residual_mm == pytest.approx(11.8)
    assert rows["02"].ct_residual_deg == pytest.approx(6.2)
    assert rows["02"].ct_brain_ratio == pytest.approx(0.77)
    assert rows["03"].ref_regions_below_coverage == ["cerebellum"]
    assert rows["03"].n_regions_below_coverage == 3  # atlases only: phantom 3, not cerebellum

    text = write_group_tsv(list(rows.values()), out / "group.tsv").read_text()
    lines = [line.split("\t") for line in text.strip("\n").split("\n")]
    header, body = lines[0], {r[0]: r for r in lines[1:]}
    col = header.index
    assert body["sub-02"][col("ct_header_residual_mm")] == "11.8"
    assert body["sub-02"][col("ct_skull_to_t1w_brain_ratio")] == "0.77"
    assert body["sub-03"][col("ref_regions_below_coverage")] == "cerebellum"
    assert body["sub-01"][col("ref_regions_below_coverage")] == "none"

    from monkeybiz.reports.group import render_group_html, sort_group_rows

    html = render_group_html(sort_group_rows(list(rows.values())), out)
    # values outside the ranges recorded in qc.json carry the "outside" badge, others not
    assert 'badge-outside" title="tolerance 2 mm, 2 deg">11.8 mm, 6.2 deg</span>' in html
    assert 'badge-outside" title="species range [0.8, 1.1]">0.77</span>' in html
    assert ">1.2 mm, 0.7 deg</td>" in html and ">0.9</td>" in html
    assert ('badge-outside" title="below the reference-region coverage rule of the settings">'
            "cerebellum<") in html
    assert html.count("badge-outside\"") == 3


def test_group_shows_the_coreg_contrast_and_badges_it_below_the_minimum(tmp_path):
    """The CT-independent contrast check is a group column, badged when below the
    minimum recorded in the session's coreg QC."""
    from monkeybiz.reports.group import collect_group, render_group_html, write_group_tsv

    out = tmp_path / "out"
    for subject, contrast in (("01", 1.11), ("02", 0.42)):
        _normal_session(out, subject, [0.0, 0.01, 0.02, 0.03], (0.55, 2.0), 0.9)
        qc_path = out / f"sub-{subject}" / "ses-01" / "log" / "qc.json"
        qc = json.loads(qc_path.read_text())
        qc["pet_ses_01_trc_X_wf.pet_coreg_wf"].update(
            {"contrast_ratio": contrast, "contrast_min": 1.03})
        qc_path.write_text(json.dumps(qc))
    rows = {r.subject: r for r in collect_group(out)}
    assert rows["01"].coreg_contrast == pytest.approx(1.11)
    assert rows["02"].coreg_contrast_min == pytest.approx(1.03)
    text = write_group_tsv(list(rows.values()), out / "group.tsv").read_text()
    header, *body = [line.split("\t") for line in text.strip("\n").split("\n")]
    assert [r[header.index("coreg_contrast_ratio")] for r in body] == ["1.11", "0.42"]
    html = render_group_html(list(rows.values()), out)
    assert 'badge-outside" title="below the minimum 1.03 (coreg_contrast_min)">0.42</span>' in html
    assert ">1.11</td>" in html


def test_clean_cohort_has_no_outlier_badge(tmp_path):
    """Three clean sessions (centroid displacements 0.83, 2.43 and 0.87 mm) give no
    outlier badge: the MAD is floored per metric and a badge needs at least five values.
    The score still names the metric that gives it."""
    from monkeybiz.reports.group import collect_group, render_group_html, sort_group_rows

    out = tmp_path / "out"
    for subject, centroid, jac in (("01", 0.83, (0.55, 2.58)), ("02", 2.43, (0.49, 2.70)),
                                   ("03", 0.87, (0.33, 2.51))):  # fmt: skip
        _normal_session(out, subject, [0.0, 0.0, 0.0, 0.0], jac, 0.9, centroid_mm=centroid)
    rows = sort_group_rows(collect_group(out))
    assert not any(r.outlier for r in rows)
    assert all(r.outlier_score < 3.5 for r in rows)
    v2 = next(r for r in rows if r.subject == "02")
    assert v2.outlier_on == "centroid_displacement_mm"
    html = render_group_html(rows, out)
    assert 'class="badge badge-outlier"' not in html
    assert "0 outlier(s)" in html
    assert "coreg_centroid_displacement_mm" in html  # the metric named next to the score


def test_outlier_badge_with_enough_rows(tmp_path):
    """Six sessions, one with 5 mm frames: only that row is badged, on an FD column."""
    from monkeybiz.reports.group import collect_group, render_group_html, sort_group_rows

    out = tmp_path / "out"
    for i in range(5):
        _normal_session(out, f"0{i}", [0.0, 0.02 + 0.01 * i, 0.04, 0.05], (0.55, 2.0), 0.9)
    _normal_session(out, "09", [0.0, 5.0, 6.0, 4.0], (0.55, 2.0), 0.9)
    rows = sort_group_rows(collect_group(out))
    assert rows[0].subject == "09" and rows[0].outlier
    assert rows[0].outlier_on in ("fd_mean_mm", "fd_max_mm", "frac_time_above_fd")
    assert [r.subject for r in rows if r.outlier] == ["09"]
    html = render_group_html(rows, out)
    assert html.count('class="badge badge-outlier"') == 1


def test_reused_anatomy_counts_no_warning(tmp_path):
    """The anatomical-reuse entry is a note, like the input notes, so a
    reused subject has the same warning count (and sort tier) as a fresh run."""
    from monkeybiz.reports.group import collect_group

    out = tmp_path / "out"
    _normal_session(out, "01", [0.0, 0.01, 0.02, 0.03], (0.55, 2.0), 0.9)
    _normal_session(out, "02", [0.0, 0.01, 0.02, 0.03], (0.55, 2.0), 0.9, warnings=[
        {"stage": "inputs", "message": "T1w sub-02_T1w.nii.gz (from ses-02; 2 T1w available)"},
        {"stage": "anat_reuse", "message": "anatomical derivatives reused from /s/A"}])
    rows = {r.subject: r for r in collect_group(out)}
    assert rows["02"].n_warnings == rows["01"].n_warnings == 0
    assert not rows["02"].flagged


def test_reference_coverage_keys_without_a_configuration_snapshot(tmp_path):
    """Without ``workflow.ref_mask_name`` the reference regions are the keys with a
    ``label-<name>_desc-ref_coverage.json``, so the atlas count stays atlases only."""
    from types import SimpleNamespace

    from monkeybiz.reports.core import reference_coverage_keys

    (tmp_path / "x_label-cerebellum_desc-ref_coverage.json").write_text("{}")
    series = SimpleNamespace(derivative=lambda out, rest: out / f"x_{rest}")
    cov = {"SARM2": {}, "cerebellum": {}}
    no_snapshot = SimpleNamespace(get=lambda *a, default=None: default, output_dir=tmp_path)
    assert reference_coverage_keys(no_snapshot, series, cov) == ["cerebellum"]
    snapshot = SimpleNamespace(get=lambda *a, default=None: ["SARM2"], output_dir=tmp_path)
    assert reference_coverage_keys(snapshot, series, cov) == ["SARM2"]


def test_group_shows_each_warning_with_its_stage(tmp_path):
    """A row shows its warnings (stage and message), not only their number: an
    expandable cell in group.html and the ``warnings`` column of group.tsv (semicolon
    separated). Notes are not warnings and are not listed."""
    from monkeybiz.reports.group import generate_group_report

    out = tmp_path / "out"
    _normal_session(out, "01", [0.0, 0.01, 0.02, 0.03], (0.55, 2.0), 0.9)
    _normal_session(out, "02", [0.0, 0.01, 0.02, 0.03], (0.55, 2.0), 0.9, warnings=[
        {"stage": "brain_extraction", "message": "Brain volume 30 mL < 45 mL"},
        {"stage": "coverage", "message": "region core covers 25 %"},
        {"stage": "inputs", "message": "T1w from ses-02"},
        {"stage": "t1w_age", "message": "The T1w is 9.1 years older"}])  # fmt: skip
    tsv_path, html_path = generate_group_report(out)
    text = html_path.read_text()
    assert "<details><summary>2 warning(s), 1 advisory</summary>" in text
    assert "<code>brain_extraction</code> Brain volume 30 mL &lt; 45 mL" in text
    assert "region core covers 25 %" in text and "T1w from ses-02" not in text
    assert "<code>t1w_age</code> <em>(advisory)</em> The T1w is 9.1 years older" in text
    lines = [line.split("\t") for line in tsv_path.read_text().strip("\n").split("\n")]
    header, body = lines[0], {r[0]: r for r in lines[1:]}
    col = header.index("warnings")
    assert header[col - 2:col] == ["n_warnings", "n_advisories"]
    assert body["sub-02"][col] == ("brain_extraction: Brain volume 30 mL < 45 mL; "
                                   "coverage: region core covers 25 %; "
                                   "t1w_age: The T1w is 9.1 years older")  # fmt: skip
    assert body["sub-02"][col - 2:col] == ["2", "1"] and body["sub-01"][col] == "n/a"


def test_advisories_do_not_flag_a_row_and_the_frame_anomaly_row_sorts_first(tmp_path):
    """The T1w age,
    the head drift and the reference TAC roughness are advisories (shown, not counted,
    not colouring the row and not putting it in the flagged tier) and the empty confound
    column is a log-only note (not in the table); the frame-anomaly session sorts first,
    and 01, whose only warning is its roughness, is not flagged."""
    from monkeybiz.reports.group import collect_group, generate_group_report, sort_group_rows

    age = {"stage": "t1w_age", "message": "The T1w is 9.1 years older than the PET"}
    drift = {"stage": "motion_check", "message": "Head drift measured with HMC off: 1.7 mm"}
    wm = {"stage": "confounds", "message": "confound column white_matter (and its "
          "derivatives and squares) is n/a in every frame: its mask is empty"}  # fmt: skip
    out = tmp_path / "out"
    # 01 has the largest outlier score (FD), which must not lift it above 03
    _normal_session(out, "01", [0.0, 5.0, 6.0, 4.0], (0.55, 2.0), 0.9, warnings=[
        age, wm, drift, {"stage": "tacs", "message": "reference TAC roughness 0.117"}])
    _normal_session(out, "02", [0.0, 0.01, 0.02, 0.03], (0.55, 2.0), 0.9, warnings=[age])
    _normal_session(out, "03", [0.0, 0.01, 0.02, 0.03], (0.55, 2.0), 0.9, warnings=[
        age, {"stage": "refmasks", "message": "semiovale is 341.2 mm3"}, wm,
        {"stage": "confounds", "message": "confound column csf_wm is n/a in every frame"},
        {"stage": "frame_anomaly", "message": "possible truncated or corrupt frame(s) 40"},
        drift, {"stage": "tacs", "message": "reference TAC roughness 0.199, driven by one"},
        {"stage": "tacs", "message": "reference TAC roughness 0.185, driven by one"}])
    rows = sort_group_rows(collect_group(out))
    assert [r.subject for r in rows] == ["03", "01", "02"]
    assert [(r.n_warnings, r.n_advisories, r.flagged) for r in rows] == [
        (2, 4, True), (0, 3, False), (0, 1, False)]  # fmt: skip
    assert rows[1].outlier_score > rows[0].outlier_score
    _, html_path = generate_group_report(out)
    html = html_path.read_text()
    assert "confound column" not in html
    assert "<em>(advisory)</em> reference TAC roughness 0.117" in html
    v1 = next(line for line in html.split("<tr") if "sub-01.html" in line)
    assert 'badge-ok">ok</span>' in v1 and "0 warning(s), 3 advisory" in v1
    v2 = next(line for line in html.split("<tr") if "sub-02.html" in line)
    assert 'class=""' in v2 and 'badge-ok">ok</span>' in v2
    assert "0 warning(s), 1 advisory" in v2


def test_large_head_drift_is_a_counted_warning_in_the_group_table(tmp_path):
    """A drift above
    settings.motion_check.warn_displacement_mm (2.0 mm) is counted, puts the row in the
    flagged tier and gets its own badge; below it the same stage stays an advisory."""
    from monkeybiz.reports.group import collect_group, render_group_html, sort_group_rows

    out = tmp_path / "out"
    small = {"stage": "motion_check", "message": "Head drift measured with HMC off: 1.9 mm"}
    large = {"stage": "motion_check",
             "message": "Large head drift measured with HMC off: 2.3 mm"}  # fmt: skip
    for subject, warning, mm in [("01", small, 1.9), ("02", large, 2.3)]:
        _normal_session(out, subject, [0.0, 0.01, 0.02, 0.03], (0.55, 2.0), 0.9,
                        warnings=[warning])  # fmt: skip
        log = out / f"sub-{subject}" / "ses-01" / "log"
        qc = json.loads((log / "qc.json").read_text())
        qc["pet_ses_01_trc_X_wf.motion_check_wf"] = {
            "max_displacement_mm": mm, "max_rotation_deg": 0.5,
            "displacement_threshold_mm": 1.2, "rotation_threshold_deg": 2.0,
            "warn_threshold_mm": 2.0}  # fmt: skip
        (log / "qc.json").write_text(json.dumps(qc))
    rows = sort_group_rows(collect_group(out))
    assert [(r.subject, r.n_warnings, r.n_advisories, r.flagged) for r in rows] == [
        ("02", 1, 0, True), ("01", 0, 1, False)]  # fmt: skip
    html = render_group_html(rows, out)
    assert ('title="above settings.motion_check.warn_displacement_mm (2 mm): a '
            'counted warning">2.3 mm, 0.5 deg</span>') in html
    assert 'title="limits 1.2 mm, 2 deg">1.9 mm, 0.5 deg</span>' in html
    v2 = next(line for line in html.split("<tr") if "sub-02.html" in line)
    assert "1 warning(s)</summary>" in v2 and "(advisory)" not in v2


def test_group_row_names_the_donor(tmp_path):
    from monkeybiz.reports.group import (
        collect_group,
        render_group_html,
        write_group_tsv,
    )
    from tests.surrogate_helpers import example_record, mark_surrogate_anatomy, save_surrogate

    out = fake_group_output(tmp_path)
    source = tmp_path / "t1w.nii.gz"
    source.write_bytes(b"x")
    save_surrogate(out, "01", example_record(), source)
    mark_surrogate_anatomy(out, "01", example_record())
    save_surrogate(out, "03", example_record(), source)  # stale: sub-03's anatomy is raw
    rows = collect_group(out)
    by_subject = {r.subject: r for r in rows}
    assert by_subject["01"].surrogate == "sub-07 of /study, scale 0.962"
    assert by_subject["03"].surrogate is None
    tsv = write_group_tsv(rows, tmp_path / "g.tsv").read_text().strip("\n").split("\n")
    header = tsv[0].split("\t")
    col = header.index("surrogate")
    cells = {line.split("\t")[header.index("subject")]: line.split("\t")[col] for line in tsv[1:]}
    assert cells["sub-01"] == "sub-07 of /study, scale 0.962" and cells["sub-03"] == "n/a"
    assert "sub-07 of /study, scale 0.962" in render_group_html(rows, out)
