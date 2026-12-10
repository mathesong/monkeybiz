"""TAC extraction through PETPrep's TAC workflows, rescaled to kBq/mL (``TAC_UNITS``).

A 4D array with a two-label segmentation runs through :func:`init_tacs_wf` and
:func:`init_ref_tacs_wf` (PETPrep's workflows plus monkeybiz's rescaling node). TACs are
always written in kBq/mL: Bq/mL input TACs are the voxel means divided by 1000 and
kBq/mL input is unchanged.
The sidecar states the target units both flat and nested. One LUT name is purely numeric
(as some atlases use) to check that it stays a string column name.
"""

from __future__ import annotations

import json

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from monkeybiz.conf import load_config

CFG = load_config("cynomolgus")
STARTS = [0.0, 30.0, 90.0]
DURATIONS = [30.0, 60.0, 120.0]
LUT_NAMES = {1: "GM", 2: "29"}  # "29": a purely numeric region name


def _inputs(tmp_path, units: str):
    """Write a 6x6x6x3 series, a two-label dseg, its LUT, a mask and coverage JSONs."""
    rng = np.random.default_rng(0)
    affine = np.diag([-1.5, -1.5, 1.5, 1.0])
    affine[:3, 3] = [10.0, 12.0, -4.0]
    dseg = np.zeros((6, 6, 6), dtype=np.int32)
    dseg[1:3, 1:5, 1:5] = 1
    dseg[3:5, 1:5, 1:5] = 2
    data = rng.uniform(1.0, 50.0, (6, 6, 6, 3)).astype(np.float32)
    scale = 1000.0 if units == "Bq/mL" else 1.0
    pet = tmp_path / "pet.nii.gz"
    nib.Nifti1Image(data * np.float32(scale), affine).to_filename(pet)
    seg = tmp_path / "dseg.nii.gz"
    nib.Nifti1Image(dseg, affine).to_filename(seg)
    mask = tmp_path / "mask.nii.gz"
    nib.Nifti1Image((dseg == 1).astype(np.uint8), affine).to_filename(mask)
    lut = tmp_path / "lut.tsv"
    lut.write_text(
        "index\tname\tabbreviation\n" + "".join(f"{i}\t{n}\tx{i}\n" for i, n in LUT_NAMES.items())
    )
    cov = tmp_path / "coverage.json"
    cov.write_text(
        json.dumps(
            {
                "Atlas": "tissue",
                "AtlasLevel": None,
                "TemplateRevision": CFG.species.template.revision,
                "Warnings": ["tissue: region 29 is small"],
            }
        )
    )
    metadata = {
        "Units": units,
        "FrameTimesStart": STARTS,
        "FrameDuration": DURATIONS,
        "InjectionStart": 0,
        "InjectedRadioactivity": 150.0,
        "InjectedRadioactivityUnits": "MBq",
        "TracerName": "SYNTH",
    }
    expected = {n: data[dseg == i].mean(axis=0) for i, n in LUT_NAMES.items()}
    return pet, seg, mask, lut, cov, metadata, expected


def _run(wf, tmp_path):
    wf.base_dir = str(tmp_path / "work")
    nodes = {n.name: n for n in wf.run().nodes()}  # identity nodes are not executed
    return nodes["merge_tacs"].result.outputs.out, nodes["merge_tacs_json"].result.outputs.out


def _check_sidecar(sidecar, body_weight, target="kBq/mL"):
    assert sidecar["Units"] == target
    assert sidecar["radioactivity"] == {"Units": target}
    assert sidecar["FrameTimesStart"] == STARTS
    assert sidecar["FrameDuration"] == DURATIONS
    assert sidecar["InjectedRadioactivity"] == 150.0
    assert sidecar["InjectedRadioactivityUnits"] == "MBq"
    assert sidecar["TaskName"] is None
    if body_weight is None:  # unknown: omitted, never null (PETFit fails on null)
        assert "body_weight" not in sidecar
    else:
        assert sidecar["body_weight"] == body_weight
    assert sidecar["Atlas"] == "tissue"
    assert sidecar["AtlasLevel"] is None
    assert sidecar["TemplateRevision"] == CFG.species.template.revision
    assert sidecar["Warnings"] == ["tissue: region 29 is small"]
    assert len(sidecar["Sources"]) == 2


@pytest.mark.parametrize("units", ["Bq/mL", "kBq/mL"])
def test_tacs_wf_units(tmp_path, units):
    from monkeybiz.utils.metadata import TAC_UNITS
    from monkeybiz.workflows.pet.tacs import init_tacs_wf

    target = TAC_UNITS
    assert target == "kBq/mL"  # every TAC in kBq/mL
    pet, seg, _, lut, cov, metadata, expected = _inputs(tmp_path, units)
    # The whole-brain TAC's raw table (PET units) and the coverage table listing it.
    scale = 1000.0 if units == "Bq/mL" else 1.0
    brain = [7.0, 11.0, 13.0]
    wholebrain = tmp_path / "wholebrain_timeseries.tsv"
    wholebrain.write_text("frame_start\tframe_end\twholebrain\n" + "".join(
        f"{s:g}\t{s + d:g}\t{v * scale:g}\n" for s, d, v in zip(STARTS, DURATIONS, brain,
                                                               strict=True)))  # fmt: skip
    cov_tsv = tmp_path / "coverage.tsv"
    cov_tsv.write_text("index\tname\n1\tGM\n2\t29\nn/a\twholebrain\n")
    wf = init_tacs_wf(CFG, ["tissue"])
    wf.inputs.inputnode.pet = str(pet)
    wf.inputs.inputnode.metadata = metadata
    wf.inputs.inputnode.atlases = [("tissue", str(seg), str(lut), str(cov_tsv), str(cov))]
    wf.inputs.inputnode.body_weight = 5.4
    wf.inputs.inputnode.wholebrain = str(wholebrain)
    (tsv,), (js,) = _run(wf, tmp_path)

    assert tsv.endswith("desc-preproc_seg-tissue_tacs.tsv")
    assert js == tsv.replace(".tsv", ".json")
    header = open(tsv).readline().rstrip("\n").split("\t")
    # LUT names verbatim, then the whole-brain column of the tissue table
    assert header == ["frame_start", "frame_end", "GM", "29", "wholebrain"]
    df = pd.read_csv(tsv, sep="\t")
    np.testing.assert_allclose(df["frame_start"], STARTS)
    np.testing.assert_allclose(df["frame_end"], np.add(STARTS, DURATIONS))
    for name, values in expected.items():  # kBq/mL whatever the input units
        np.testing.assert_allclose(df[name], values, rtol=1e-5)
    np.testing.assert_allclose(df["wholebrain"], brain, rtol=1e-6)  # kBq/mL too
    _check_sidecar(json.loads(open(js).read()), 5.4, target)  # no "not a LUT name" warning


def test_wholebrain_column_only_when_the_coverage_lists_it(tmp_path, monkeypatch):
    """Anatomy reused from an output made before the wholebrain morph row gives a
    coverage table without it, and then the tissue table gets no wholebrain column (PETFit
    pairs a TAC column only with a morph name); other frames are an error."""
    from monkeybiz.workflows.pet.tacs import finalise_tacs

    monkeypatch.chdir(tmp_path)
    (tmp_path / "in.tsv").write_text("frame_start\tframe_end\tGM\n0\t60\t1000\n60\t120\t2000\n")
    (tmp_path / "wb.tsv").write_text("frame_start\tframe_end\twholebrain\n0\t60\t3000\n"
                                     "60\t120\t4000\n")  # fmt: skip
    (tmp_path / "lut.tsv").write_text("index\tname\n1\tGM\n")
    (tmp_path / "cov.json").write_text(json.dumps({"Atlas": "tissue", "Warnings": []}))
    (tmp_path / "old.tsv").write_text("index\tname\n1\tGM\n")
    (tmp_path / "new.tsv").write_text("index\tname\n1\tGM\nn/a\twholebrain\n")
    args = (str(tmp_path / "in.tsv"), {"Units": "Bq/mL"}, "seg", str(tmp_path / "cov.json"),
            "pet", "x_tacs.tsv")  # fmt: skip
    kw = {"lut": str(tmp_path / "lut.tsv"), "extra_timeseries": [str(tmp_path / "wb.tsv")]}
    out, _ = finalise_tacs(*args, coverage_tsv=str(tmp_path / "old.tsv"), **kw)
    assert list(pd.read_csv(out, sep="\t").columns) == ["frame_start", "frame_end", "GM"]
    out, _ = finalise_tacs(*args, coverage_tsv=str(tmp_path / "new.tsv"), **kw)
    df = pd.read_csv(out, sep="\t")
    assert list(df.columns) == ["frame_start", "frame_end", "GM", "wholebrain"]
    np.testing.assert_allclose(df["wholebrain"], [3.0, 4.0])
    (tmp_path / "wb.tsv").write_text("frame_start\tframe_end\twholebrain\n0\t30\t3000\n"
                                     "30\t120\t4000\n")  # fmt: skip
    with pytest.raises(ValueError, match="other frames"):
        finalise_tacs(*args, coverage_tsv=str(tmp_path / "new.tsv"), **kw)


@pytest.mark.parametrize("units", ["Bq/mL", "kBq/mL"])
def test_ref_tacs_wf_units(tmp_path, units):
    from monkeybiz.workflows.pet.tacs import init_ref_tacs_wf

    pet, _, mask, _, cov, metadata, expected = _inputs(tmp_path, units)
    wf = init_ref_tacs_wf(CFG, ["wholegm"])
    wf.inputs.inputnode.pet = str(pet)
    wf.inputs.inputnode.metadata = metadata
    wf.inputs.inputnode.refs = [("wholegm", str(mask), "unused.tsv", str(cov))]
    (tsv,), (js,) = _run(wf, tmp_path)

    assert tsv.endswith("label-wholegm_desc-preproc_tacs.tsv")
    df = pd.read_csv(tsv, sep="\t")
    assert list(df.columns) == ["frame_start", "frame_end", "wholegm"]
    np.testing.assert_allclose(df["wholegm"], expected["GM"], rtol=1e-5)
    sidecar = json.loads(open(js).read())
    _check_sidecar(sidecar, None)  # body weight unknown: omitted
    # Three frames, none after settings.late_frames.after_s (1800 s).
    assert sidecar["Roughness"] is None and sidecar["RoughnessFrames"] == 0


@pytest.mark.parametrize("units", ["Bq/mL", "kBq/mL"])
def test_wholebrain_tac_is_the_frame_anomaly_input(tmp_path, units, monkeypatch):
    """The whole-brain TAC is PETPrep's reference TAC inside desc-brain_mask, in
    kBq/mL, with no atlas fields and no roughness; the frame-anomaly check reads the
    same table, so its brain_mean holds the numbers of the TAC file (to the 16 digits
    pandas writes)."""
    from monkeybiz.workflows.pet.frame_anomaly import frame_anomaly_check, frame_anomaly_node
    from monkeybiz.workflows.pet.tacs import init_wholebrain_tac_wf

    pet, _, mask, _, _, metadata, _ = _inputs(tmp_path, units)
    data = np.asanyarray(nib.load(pet).dataobj, dtype=float)
    brain = np.asanyarray(nib.load(mask).dataobj) > 0
    expected = data[brain].mean(axis=0) * (0.001 if units == "Bq/mL" else 1.0)  # kBq/mL
    wf = init_wholebrain_tac_wf(CFG, finalise=True)
    wf.inputs.inputnode.pet = str(pet)
    wf.inputs.inputnode.metadata = metadata
    wf.inputs.inputnode.brain_mask = str(mask)
    wf.base_dir = str(tmp_path / "work")
    nodes = {n.name: n for n in wf.run().nodes()}
    tsv, js = (nodes["finalise_wholebrain"].result.outputs.get()[k] for k in ("tacs", "tacs_json"))
    raw = nodes["tac"].result.outputs.out_file  # PETPrep's table, the PET units

    assert tsv.endswith("label-wholebrain_desc-preproc_tacs.tsv")
    df = pd.read_csv(tsv, sep="\t")
    assert list(df.columns) == ["frame_start", "frame_end", "wholebrain"]
    np.testing.assert_allclose(df["wholebrain"], expected, rtol=1e-12)
    sidecar = json.loads(open(js).read())
    assert sidecar["Units"] == "kBq/mL" and sidecar["radioactivity"] == {"Units": "kBq/mL"}
    assert sidecar["Sources"] == [str(pet), str(mask)] and sidecar["Warnings"] == []
    for key in ("Atlas", "AtlasLevel", "TemplateRevision", "Roughness"):
        assert key not in sidecar, key
    assert sidecar["InjectedRadioactivity"] == 150.0

    node = frame_anomaly_node(CFG, metadata)
    assert node.inputs.units == "kBq/mL"
    monkeypatch.chdir(tmp_path)
    qc_json, _ = frame_anomaly_check(raw, node.inputs.after_s, node.inputs.max_step_frac,
                                     node.inputs.injection_start_s, node.inputs.notes,
                                     node.inputs.scale, node.inputs.units)  # fmt: skip
    qc = json.loads(open(qc_json).read())
    assert qc["units"] == "kBq/mL"
    np.testing.assert_allclose([f["brain_mean"] for f in qc["frames"]], df["wholebrain"],
                               rtol=1e-15, atol=0)  # fmt: skip
    assert [f["mid_time_s"] for f in qc["frames"]] == list(
        np.add(STARTS, np.divide(DURATIONS, 2)))


def test_wholebrain_is_a_reserved_reference_name():
    from monkeybiz.workflows.pet.tacs import init_ref_tacs_wf

    regions = CFG.species.to_dict()["reference_regions"]
    regions["wholebrain"] = regions["wholegm"]
    cfg = CFG.with_overrides(**{"species.reference_regions": regions})
    with pytest.raises(ValueError, match="'wholebrain' is reserved for the whole-brain TAC"):
        init_ref_tacs_wf(cfg, ["wholebrain"])


def test_tac_roughness_smooth_and_noisy():
    """RMS of the second differences over the mean, late frames only."""
    from monkeybiz.workflows.pet.tacs import tac_roughness

    starts = np.arange(0, 7200, 600.0)
    ends = starts + 600
    mid = (starts + ends) / 2
    smooth = 20 + 5 * np.exp(-mid / 3000)  # slow washout: second differences tiny
    rough, n, _, _ = tac_roughness(smooth, starts, ends, 1800)
    assert n == 9  # midpoints 2100 ... 6900 s
    assert rough < 0.005
    noisy = smooth * (1 + 0.1 * np.random.default_rng(1).standard_normal(starts.size))
    assert 0.1 < tac_roughness(noisy, starts, ends, 1800)[0] < 0.5  # about 2.4 x 10 %
    alternating = np.where(np.arange(starts.size) % 2, 11.0, 9.0)  # +-10 %, the worst case
    assert tac_roughness(alternating, starts, ends, 0)[0] == pytest.approx(0.4)
    assert tac_roughness(smooth, starts, ends, 6500) == (None, 1, None, None)  # too few
    assert tac_roughness(np.zeros(starts.size), starts, ends, 0)[0] is None  # mean 0
    # A truncated last frame is one jump, named, with its share
    truncated = np.full(starts.size, 10.0)
    truncated[-1] = 6.3
    r, n, worst, share = tac_roughness(truncated, starts, ends, 1800)
    assert worst == 11 and share == pytest.approx(1.0)  # centred on frame 11 of 12
    assert r == pytest.approx(3.7 / np.sqrt(7) / np.mean(truncated[3:]))  # 7 differences
    # a missing frame splits the curve: no second difference spans it
    gap = smooth.copy()
    gap[6] = np.nan
    r_gap, n_gap, _, _ = tac_roughness(gap, starts, ends, 1800)
    assert n_gap == 8 and r_gap < 0.005


META = {"Units": "kBq/mL", "InjectionStart": 0}


def test_finalise_records_reference_roughness(tmp_path, monkeypatch):
    from monkeybiz.workflows.pet.tacs import (
        ROUGHNESS_ADVICE,
        ROUGHNESS_WARNING,
        finalise_tacs,
        ref_tacs_qc,
    )

    monkeypatch.chdir(tmp_path)
    mask = tmp_path / "mask.nii.gz"
    nib.Nifti1Image(np.ones((3, 3, 3), np.uint8), np.eye(4)).to_filename(mask)
    cov = tmp_path / "cov.json"
    cov.write_text(json.dumps({"Atlas": "tissue", "AtlasLevel": None, "Warnings": []}))
    rows = "".join(f"{t}\t{t + 600}\t{v}\n" for t, v in
                   zip(range(0, 6000, 600), [5, 9, 10, 10, 13, 8, 13, 8, 13, 8], strict=True))
    (tmp_path / "in.tsv").write_text("frame_start\tframe_end\tsemiovale\n" + rows)
    kw = {"roughness_after_s": 1800, "roughness_max": 0.1, "roughness_single_frame_share": 0.8}
    out, js = finalise_tacs(str(tmp_path / "in.tsv"), META, str(mask), str(cov),
                            "pet", "ref_tacs.tsv", **kw)
    sidecar = json.loads(open(js).read())
    assert sidecar["Roughness"] > 0.1 and sidecar["RoughnessFrames"] == 7
    assert sidecar["RoughnessWorstFrame"] in range(4, 10)
    assert 0 < sidecar["RoughnessWorstShare"] < 1
    (warning,) = sidecar["Warnings"]
    assert warning.startswith(ROUGHNESS_WARNING)
    assert "settings.late_frames.max_roughness" in warning
    assert f"at frames {sidecar['RoughnessWorstFrame'] - 1} to" in warning
    assert "a truncated last frame" in warning
    qc_json, warnings_json = ref_tacs_qc([js], ["semiovale"], 1800.0, 0.1)
    qc = json.loads(open(qc_json).read())
    assert qc["semiovale"]["roughness"] == pytest.approx(sidecar["Roughness"])
    assert qc["semiovale"]["max"] == 0.1 and qc["semiovale"]["n_frames"] == 7
    assert qc["semiovale"]["failed_checks"] is False
    assert json.loads(open(warnings_json).read()) == [{"stage": "tacs", "message": warning}]
    # An advisory that says why it is not a failure
    from monkeybiz.reports.core import warning_tier

    assert warning.endswith(ROUGHNESS_ADVICE) and "smoothed before modelling" in warning
    assert "blood data" in warning and warning_tier("tacs", warning) == "advisory"
    # One frame driving the roughness (a truncated last frame) gives one sentence
    flat = "".join(f"{t}\t{t + 600}\t{v}\n" for t, v in
                   zip(range(0, 6000, 600), [5, 9] + [10] * 7 + [6.3], strict=True))
    (tmp_path / "trunc.tsv").write_text("frame_start\tframe_end\tsemiovale\n" + flat)
    _, js3 = finalise_tacs(str(tmp_path / "trunc.tsv"), META, str(mask),
                           str(cov), "pet", "trunc_tacs.tsv", **kw)
    sidecar3 = json.loads(open(js3).read())
    assert sidecar3["RoughnessWorstShare"] == pytest.approx(1.0)
    (short,) = sidecar3["Warnings"]
    assert short.startswith(ROUGHNESS_WARNING) and "driven by one jump at frames 8 to 10" in short
    assert "see the frame-anomaly warning" in short and "too few PET voxels" not in short
    assert short.endswith(ROUGHNESS_ADVICE)
    # No roughness warning for a region that already failed its volume or coverage
    # check (its coverage JSON warns), but the values stay in the sidecar
    failed = tmp_path / "failed.json"
    failed.write_text(json.dumps({"Atlas": "tissue", "AtlasLevel": None, "Warnings": [
        "reference region semiovale is 341.2 mm3 in T1w space, below the 500 mm3 minimum"]}))
    _, js4 = finalise_tacs(str(tmp_path / "in.tsv"), META, str(mask),
                           str(failed), "pet", "failed_tacs.tsv", **kw)
    sidecar4 = json.loads(open(js4).read())
    assert sidecar4["Roughness"] == pytest.approx(sidecar["Roughness"])
    assert not any(w.startswith(ROUGHNESS_WARNING) for w in sidecar4["Warnings"])
    qc_json4, warnings_json4 = ref_tacs_qc([js4], ["semiovale"], 1800.0, 0.1)
    assert json.loads(open(qc_json4).read())["semiovale"]["failed_checks"] is True
    assert json.loads(open(warnings_json4).read()) == []
    # an atlas TAC (with a LUT) records no roughness
    lut = tmp_path / "lut.tsv"
    lut.write_text("index\tname\n1\tsemiovale\n")
    _, js2 = finalise_tacs(str(tmp_path / "in.tsv"), META, str(mask), str(cov),
                           "pet", "atlas_tacs.tsv", lut=str(lut))
    assert "Roughness" not in json.loads(open(js2).read())


def test_roughness_window_is_measured_from_injection_start(tmp_path, monkeypatch):
    """``settings.late_frames.after_s`` counts from InjectionStart, as
    petref.window_min does; a pre-injection baseline moves the window, and without
    InjectionStart the window falls back to TimeZero with a note forwarded to stage tacs."""
    from monkeybiz.utils.metadata import NO_INJECTION_START
    from monkeybiz.workflows.pet.tacs import finalise_tacs, ref_tacs_qc, tac_roughness

    starts = list(range(0, 6000, 600))  # 10 frames of 600 s, midpoints 300 to 5700 s
    ends = [t + 600 for t in starts]
    values = [5, 9, 10, 10, 13, 8, 13, 8, 13, 8]
    assert tac_roughness(values, starts, ends, 1800)[1] == 7  # midpoints from 1800 s
    # 20 min of baseline before the injection: late frames from 1200 + 1800 = 3000 s
    assert tac_roughness(values, starts, ends, 1800, injection_start_s=1200)[1] == 5

    monkeypatch.chdir(tmp_path)
    mask = tmp_path / "mask.nii.gz"
    nib.Nifti1Image(np.ones((3, 3, 3), np.uint8), np.eye(4)).to_filename(mask)
    cov = tmp_path / "cov.json"
    cov.write_text(json.dumps({"Atlas": "tissue", "AtlasLevel": None, "Warnings": []}))
    rows = "".join(f"{t}\t{e}\t{v}\n" for t, e, v in zip(starts, ends, values, strict=True))
    (tmp_path / "in.tsv").write_text("frame_start\tframe_end\tsemiovale\n" + rows)
    kw = {"roughness_after_s": 1800, "roughness_max": 10.0}
    _, js = finalise_tacs(str(tmp_path / "in.tsv"), {"Units": "kBq/mL", "InjectionStart": 1200},
                          str(mask), str(cov), "pet", "baseline_tacs.tsv", **kw)  # fmt: skip
    sidecar = json.loads(open(js).read())
    assert sidecar["RoughnessFrames"] == 5 and sidecar["Warnings"] == []
    _, js2 = finalise_tacs(str(tmp_path / "in.tsv"), {"Units": "kBq/mL"}, str(mask), str(cov),
                           "pet", "noinj_tacs.tsv", **kw)  # fmt: skip
    sidecar2 = json.loads(open(js2).read())
    assert sidecar2["RoughnessFrames"] == 7
    (note,) = sidecar2["Warnings"]
    assert note == (f"{NO_INJECTION_START}; the reference TAC roughness window "
                    "(settings.late_frames.after_s) is measured from TimeZero")  # fmt: skip
    _, warnings_json = ref_tacs_qc([js2, js2], ["a", "b"], 1800.0, 10.0)
    assert json.loads(open(warnings_json).read()) == [{"stage": "tacs", "message": note}]


def test_finalise_rejects_unknown_units(tmp_path):
    from monkeybiz.workflows.pet.tacs import finalise_tacs

    tsv = tmp_path / "in_tacs.tsv"
    tsv.write_text("frame_start\tframe_end\tGM\n0\t10\t1.0\n")
    with pytest.raises(ValueError, match="not supported"):
        finalise_tacs(str(tsv), {"Units": "Bq/cc"}, "seg", "cov.json", "pet", "out.tsv")


def test_finalise_warns_on_columns_outside_lut(tmp_path, monkeypatch):
    from monkeybiz.workflows.pet.tacs import finalise_tacs

    monkeypatch.chdir(tmp_path)
    tsv = tmp_path / "in_tacs.tsv"
    tsv.write_text("frame_start\tframe_end\tGM\tlabel_9\n0\t10\t1000\t2000\n")
    lut = tmp_path / "lut.tsv"
    lut.write_text("index\tname\n1\tGM\n")
    cov = tmp_path / "cov.json"
    cov.write_text(json.dumps({"Atlas": "tissue", "AtlasLevel": None, "Warnings": []}))
    out, js = finalise_tacs(
        str(tsv), {"Units": "Bq/mL"}, "seg", str(cov), "pet", "x_tacs.tsv", lut=str(lut)
    )
    assert pd.read_csv(out, sep="\t").iloc[0].tolist() == [0, 10, 1.0, 2.0]
    (warning,) = json.loads(open(js).read())["Warnings"]
    assert "label_9" in warning


def test_sidecar_omits_unknown_petfit_keys():
    from monkeybiz.workflows.pet.tacs import tac_sidecar

    meta = {"Units": "Bq/mL", "FrameTimesStart": [0], "FrameDuration": [10]}
    sidecar = tac_sidecar(meta, sources=[], atlas_fields={}, warnings=[], body_weight=None)
    for key in ("InjectedRadioactivity", "InjectedRadioactivityUnits", "body_weight"):
        assert key not in sidecar
    assert sidecar["Units"] == "kBq/mL" and sidecar["radioactivity"] == {"Units": "kBq/mL"}
    meta.update(InjectedRadioactivity=None, InjectedRadioactivityUnits="MBq")  # null in JSON
    sidecar = tac_sidecar(meta, sources=[], atlas_fields={}, warnings=[], body_weight=5.0)
    assert "InjectedRadioactivity" not in sidecar
    assert sidecar["InjectedRadioactivityUnits"] == "MBq" and sidecar["body_weight"] == 5.0


def test_finalise_warns_on_empty_reference_mask(tmp_path, monkeypatch):
    from monkeybiz.workflows.pet.tacs import finalise_tacs

    monkeypatch.chdir(tmp_path)
    tsv = tmp_path / "in_tacs.tsv"
    tsv.write_text("frame_start\tframe_end\twholegm\n0\t10\tn/a\n")
    mask = tmp_path / "mask.nii.gz"
    nib.Nifti1Image(np.zeros((3, 3, 3), np.uint8), np.eye(4)).to_filename(mask)
    cov = tmp_path / "cov.json"
    cov.write_text(json.dumps({"Atlas": "tissue", "AtlasLevel": None, "Warnings": ["w"]}))
    out, js = finalise_tacs(
        str(tsv), {"Units": "kBq/mL"}, str(mask), str(cov), "pet", "ref_tacs.tsv"
    )
    assert open(out).read().splitlines()[1] == "0\t10\tn/a"
    warnings = json.loads(open(js).read())["Warnings"]
    assert warnings[0] == "w"
    assert "reference mask empty on the PET grid (wholegm)" in warnings[1]
    _, js = finalise_tacs(str(tsv), {"Units": "kBq/mL"}, str(mask), None, "pet", "wb_tacs.tsv")
    assert json.loads(open(js).read())["Warnings"] == [
        "brain mask empty on the PET grid (wholegm): the TAC is undefined (n/a)"]


def test_lookup_body_weight(synthetic_bids, tmp_path):
    from monkeybiz.utils.bids import lookup_body_weight

    # Synthetic: weight in both TSVs.
    assert lookup_body_weight(synthetic_bids, "01", "01") == pytest.approx(5.4)
    assert lookup_body_weight(synthetic_bids, "sub-01", None) == pytest.approx(5.4)
    # sessions.tsv wins over participants.tsv; n/a there falls back to participants.tsv.
    (tmp_path / "participants.tsv").write_text("participant_id\tweight\nsub-A\t6.0\n")
    (tmp_path / "sub-A").mkdir()
    ses = tmp_path / "sub-A" / "sub-A_sessions.tsv"
    ses.write_text("session_id\tweight\nses-1\t5.0\nses-2\tn/a\n")
    assert lookup_body_weight(tmp_path, "A", "1") == 5.0
    assert lookup_body_weight(tmp_path, "A", "ses-2") == 6.0
    assert lookup_body_weight(tmp_path, "B", "1") is None
    # NaN, nan and empty cells are unknown, like n/a.
    for value in ("NaN", "nan", ""):
        ses.write_text(f"session_id\tweight\nses-1\t{value}\n")
        assert lookup_body_weight(tmp_path, "A", "1") == 6.0  # participants.tsv
    (tmp_path / "participants.tsv").write_text("participant_id\tweight\nsub-A\tNaN\n")
    assert lookup_body_weight(tmp_path, "A", "1") is None


def test_small_semiovale_takes_the_failed_region_path(tmp_path, monkeypatch):
    """A semiovale below the bundled 50 mm3 minimum is a counted refmasks warning, a
    coverage-JSON and TAC-sidecar warning, a failed check in ref_tacs_qc (roughness not
    judged) and a dashed "(failed check)" curve."""
    from monkeybiz.interfaces.reports import plot_tacs, ref_tac_failed
    from monkeybiz.reports.core import warning_tier
    from monkeybiz.workflows.anat.refmasks import make_refmasks
    from monkeybiz.workflows.pet.atlases_to_pet import coverage_tables
    from monkeybiz.workflows.pet.tacs import finalise_tacs, ref_tacs_qc

    monkeypatch.chdir(tmp_path)
    semiovale = CFG.species.reference_regions.semiovale
    assert (semiovale.erode_mm, semiovale.min_volume_mm3) == (1.2, 50)
    # T1w space, 1 mm voxels: a 36-voxel region labelled 2 in a subject dseg
    dseg = np.zeros((12, 12, 12), np.uint8)
    dseg[2:8, 2:5, 2:4] = 2
    nib.Nifti1Image(dseg, np.eye(4)).to_filename(tmp_path / "dseg.nii.gz")
    definition = {"type": "labels", "atlas": "tissue", "indices": [2], "default": True,
                  "min_volume_mm3": semiovale.min_volume_mm3}  # fmt: skip
    refs, masks, morphs, _, warnings_json = make_refmasks(
        [["semiovale", definition]], ["label-semiovale_desc-ref_mask.nii.gz"],
        ["label-semiovale_desc-ref_morph.tsv"], str(tmp_path / "dseg.nii.gz"),
        str(tmp_path / "dseg.nii.gz"), [], 1, ["tissue"], [])  # fmt: skip
    (warning,) = json.loads(open(warnings_json).read())
    assert warning["stage"] == "refmasks" and "below the 50 mm3 minimum" in warning["message"]
    assert warning_tier(warning["stage"], warning["message"]) == "warning"  # counted

    meta = {"Atlas": "tissue", "AtlasLevel": None, "TemplateRevision": "rev"}
    brain = tmp_path / "brain.nii.gz"
    nib.Nifti1Image(np.ones((12, 12, 12), np.uint8), np.eye(4)).to_filename(brain)
    _, ((_, mask, _, cov_json),), _, _, _, _ = coverage_tables(
        [], ["semiovale"], [masks[0], str(tmp_path / "dseg.nii.gz"), str(brain)], [], [], [],
        [meta], 0.5, 10, ref_morphs=morphs, ref_min_frac=0.9, ref_min_voxels=10,
        ref_min_volumes=[semiovale.min_volume_mm3])  # fmt: skip
    assert any("below the 50 mm3 minimum" in w
               for w in json.loads(open(cov_json).read())["Warnings"])  # fmt: skip

    rows = "".join(f"{s}\t{s + 600}\t{v}\n" for s, v in zip(range(0, 6000, 600),
                   [5, 9, 10, 10, 13, 8, 13, 8, 13, 8], strict=True))  # fmt: skip
    (tmp_path / "in.tsv").write_text("frame_start\tframe_end\tsemiovale\n" + rows)
    tsv, js = finalise_tacs(str(tmp_path / "in.tsv"), META, mask, cov_json, "pet",
                            "label-semiovale_desc-preproc_tacs.tsv", roughness_after_s=0.0,
                            roughness_max=0.01)  # fmt: skip
    sidecar = json.loads(open(js).read())
    assert any("below the 50 mm3 minimum" in w for w in sidecar["Warnings"])
    assert not any(w.startswith("reference TAC roughness") for w in sidecar["Warnings"])
    qc_json, _ = ref_tacs_qc([js], ["semiovale"], 0.0, 0.01)
    assert json.loads(open(qc_json).read())["semiovale"]["failed_checks"] is True
    assert ref_tac_failed(tsv)
    (tmp_path / "atlas.tsv").write_text("frame_start\tframe_end\tGM\n" + "".join(
        f"{s}\t{s + 600}\t{v}\n" for s, v in zip(range(0, 6000, 600), range(10),
                                                 strict=True)))  # fmt: skip
    svg = plot_tacs(str(tmp_path / "atlas.tsv"), str(tmp_path / "tacs.svg"),
                    [("semiovale", tsv)], title="tissue", units="kBq/mL")  # fmt: skip
    assert "reference: semiovale (failed check)" in open(svg).read()
