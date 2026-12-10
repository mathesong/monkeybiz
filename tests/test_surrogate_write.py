"""Writing the surrogate T1w (``monkeybiz/workflows/anat/surrogate_write.py``).

The header geometry of the two transforms, the write order of the candidates log, the
sidecar and the image, and the all-rejected path. Only the affine resampling needs ANTs
(``slow``); the CT panel is replaced by a fake in the default tests.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from monkeybiz import __version__
from monkeybiz.transforms.convert import matrix_to_itk_affine, ras_to_lps
from monkeybiz.utils.anat_reuse import SourceStudy
from monkeybiz.utils.bids import (
    SURROGATE_BRIDGES_DIR,
    load_surrogate,
    surrogate_sidecar_path,
    surrogate_t1w_path,
)
from monkeybiz.utils.checksum import image_content_sha256
from monkeybiz.utils.surrogate_pool import Donor
from monkeybiz.workflows.anat import surrogate_write
from monkeybiz.workflows.anat.surrogate import REGISTERED, failed_row
from monkeybiz.workflows.anat.surrogate_write import (
    similarity_part,
    surrogate_affine,
    surrogate_record,
    write_affine_surrogate,
    write_similarity_surrogate,
    write_surrogate,
)

GUARDS = {"min_dice": 0.8, "volume_ratio": [0.8, 1.1], "scale_range": [0.8, 1.25],
          "max_anisotropy": 1.15}  # fmt: skip
ANCHOR = {"URI": "bids:raw:sub-T/ses-1/ct/sub-T_ses-1_ct.nii.gz", "SourceChecksum": "c" * 64,
          "Session": "1", "AcquisitionTime": None, "Reason": "the only session"}  # fmt: skip
SIDECAR_KEYS = {"SurrogateAnatomy", "SurrogateCandidates", "AnchorCT", "TargetCavity",
                "PoseSearch", "Sources", "GeneratedBy", "ConfigFiles"}  # fmt: skip


def _img(path: Path, data: np.ndarray, affine: np.ndarray | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.Nifti1Image(data, np.eye(4) if affine is None else affine).to_filename(str(path))
    return path


def _rotation(deg: float, axis: int) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    i, j = [k for k in range(3) if k != axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def _oblique_affine(zooms=(0.5, 0.5, 0.6)) -> np.ndarray:
    A = np.eye(4)
    A[:3, :3] = _rotation(20, 2) @ _rotation(-10, 0) @ np.diag(zooms)
    A[:3, 3] = (-5.0, 7.0, -3.0)
    return A


def _similarity(scale: float, deg: float, shift) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = scale * _rotation(deg, 1) @ _rotation(deg / 2, 2)
    M[:3, 3] = shift
    return M


def _itk_file(path: Path, M: np.ndarray) -> Path:
    """``Transform(CT -> T1W)`` whose RAS point map (target CT to donor T1w) is ``M``."""
    matrix_to_itk_affine(ras_to_lps(np.linalg.inv(M)), path)
    return path


def test_similarity_header_rewrite(tmp_path):
    donor = _img(tmp_path / "d.nii.gz", np.random.default_rng(0).random((20, 22, 18)),
                 affine=_oblique_affine(zooms=(0.5, 0.5, 0.6)))  # fmt: skip
    M = _similarity(scale=1.08, deg=12, shift=(3, -2, 5))  # target CT world -> donor T1w world
    bridge = _itk_file(tmp_path / "b.txt", M)  # Transform(CT -> T1W) file
    out_path = write_similarity_surrogate(str(donor), str(bridge), str(tmp_path / "s.nii.gz"))
    out = nib.load(out_path)
    expected = np.linalg.inv(M) @ nib.load(donor).affine
    assert np.allclose(out.get_sform(), expected, atol=1e-4)
    assert np.allclose(out.get_qform(), expected, atol=1e-4)
    assert np.allclose(out.header.get_zooms()[:3], np.array([0.5, 0.5, 0.6]) / 1.08, atol=1e-5)
    assert np.array_equal(np.asanyarray(out.dataobj), np.asanyarray(nib.load(donor).dataobj))
    assert image_content_sha256(out_path) != image_content_sha256(donor)


def test_similarity_rewrite_keeps_stored_dtype_and_scaling(tmp_path):
    raw = (np.random.default_rng(1).random((6, 7, 8)) * 1000).astype(np.int16)
    img = nib.Nifti1Image(raw, np.eye(4))
    img.header.set_slope_inter(0.37, 2.5)
    img.to_filename(str(tmp_path / "d.nii.gz"))
    bridge = _itk_file(tmp_path / "b.txt", _similarity(0.95, 5, (1, 2, 3)))
    out = nib.load(write_similarity_surrogate(str(tmp_path / "d.nii.gz"), str(bridge),
                                              str(tmp_path / "s.nii.gz")))  # fmt: skip
    assert out.get_data_dtype() == np.int16
    assert np.array_equal(out.dataobj.get_unscaled(), raw)
    assert out.dataobj.slope == pytest.approx(0.37) and out.dataobj.inter == 2.5
    assert not list(tmp_path.glob(".*"))  # no temporary file left


def test_similarity_part():
    M = np.eye(4)
    M[:3, :3] = _rotation(30, 0) @ np.diag([1.2, 1.0, 0.9])
    M[:3, 3] = (1, 2, 3)
    S = similarity_part(M)
    s = abs(np.linalg.det(M[:3, :3])) ** (1 / 3)
    R = S[:3, :3] / s
    assert np.allclose(R.T @ R, np.eye(3)) and np.linalg.det(R) > 0
    assert np.allclose(S[:3, 3], M[:3, 3]) and np.allclose(S[3], [0, 0, 0, 1])
    sim = _similarity(1.1, 20, (0, 1, 0))
    assert np.allclose(similarity_part(sim), sim)


def test_surrogate_affine():
    M, A = _similarity(1.1, 10, (1, 0, 0)), _oblique_affine()
    assert np.allclose(surrogate_affine(A, M), np.linalg.inv(M) @ A)


@pytest.mark.slow
def test_affine_surrogate_is_resampled(tmp_path):
    shape = (40, 40, 40)
    data = np.zeros(shape, np.float32)
    data[10:30, 10:30, 10:30] = 100.0
    data[24:28, 12:16, 20:24] = 1000.0  # a bright point of the donor brain
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    affine[:3, 3] = -19.5
    donor = _img(tmp_path / "d.nii.gz", data, affine)
    M = np.eye(4)
    M[:3, :3] = _rotation(10, 2) @ np.diag([1.12, 1.0, 0.92])  # anisotropic
    M[:3, 3] = (2.0, -1.0, 1.5)
    bridge = _itk_file(tmp_path / "b.txt", M)
    out = nib.load(write_affine_surrogate(str(donor), str(bridge), str(tmp_path / "s.nii.gz")))
    assert np.allclose(out.get_qform(), out.get_sform(), atol=1e-4)
    assert out.get_data_dtype() == np.float32
    assert out.shape == shape
    point = affine @ np.r_[25.5, 13.5, 21.5, 1.0]  # centre of the bright point, donor world
    expected = np.linalg.inv(M) @ point
    bright = np.argwhere(np.asanyarray(out.dataobj) > 550.0)  # above half the point's value
    found = out.affine @ np.r_[bright.mean(axis=0), 1.0]
    voxel = float(np.linalg.norm(out.affine[:3, 0]))  # isotropic grid
    assert np.linalg.norm(found[:3] - expected[:3]) <= voxel
    assert not list(tmp_path.glob(".*"))


# --------------------------------------------------------------------------------------
# write_surrogate
# --------------------------------------------------------------------------------------


def _donor(root: Path, label: str) -> Donor:
    study = SourceStudy(root=root, derivatives=root / "derivatives" / "monkeybiz",
                        version=__version__, description={})  # fmt: skip
    anat = study.derivatives / f"sub-{label}" / "anat"
    ball = np.zeros((12, 12, 12), np.float32)
    ball[3:9, 3:9, 3:9] = 1.0
    t1w = _img(anat / f"sub-{label}_desc-preproc_T1w.nii.gz", ball * 100, np.diag([2, 2, 2, 1.0]))
    mask = _img(anat / f"sub-{label}_desc-brain_mask.nii.gz", ball.astype(np.uint8),
                np.diag([2, 2, 2, 1.0]))  # fmt: skip
    return Donor(study=study, subject=label, raw_t1w=f"sub-{label}/anat/sub-{label}_T1w.nii.gz",
                 checksum=label * 32, t1w_preproc=t1w, brain_mask=mask)  # fmt: skip


def _row(index: int, donor: Donor, *, scale: float = 1.0, distance: float = 1.0) -> dict:
    return {"index": index, "donor": donor.identity(), "bridge": "ct-to-t1w", "scale": scale,
            "scale_factors": [scale] * 3, "anisotropy": 1.0,
            "cavity_surface_distance_mm": distance, "cavity_dice": 0.9, "skull_dice": 0.9,
            "skull_volume_ratio": 0.9, "bone_correlation": None, "metric": -0.5,
            "status": REGISTERED}  # fmt: skip


def _kwargs(tmp_path: Path, donors: list[Donor]) -> dict:
    ct = _img(tmp_path / "work" / "ct_windowed.nii.gz", np.zeros((8, 8, 8), np.float32))
    return {"donors": donors, "subject": "T", "output_dir": tmp_path / "out", "run_uuid": "RUN",
            "transform": "similarity", "rank_by": "cavity_surface_distance", "guards": GUARDS,
            "anchor": dict(ANCHOR), "pose": None,
            "cavity_qc": {"cavity_ml": 70.0, "skull_interior_ml": 60.0, "reason": ""},
            "config_files": [{"layer": "settings", "path": "/x.json", "sha256": "s"}],
            "ct_window": str(ct), "hu_window": [-500.0, 1500.0]}  # fmt: skip


@pytest.fixture
def fake_panel(monkeypatch):
    calls = []

    def fake(ct, xfm, t1w, mask, out_file, hu_window=None):
        calls.append((ct, xfm, t1w, mask, hu_window))
        Path(out_file).write_text("<svg/>")
        return out_file

    monkeypatch.setattr(surrogate_write, "plot_ct_overlay", fake)
    return calls


def test_write_surrogate_writes_sidecar_then_image(tmp_path, monkeypatch, fake_panel):
    donors = [_donor(tmp_path / f"s{i}", f"0{i}") for i in range(1, 5)]
    rows = [_row(1, donors[0], distance=2.0), _row(2, donors[1], scale=1.5),
            failed_row(3, donors[2], "ct-to-t1w", "RuntimeError: ANTs exited (crash file /c)"),
            _row(4, donors[3], distance=0.5)]  # fmt: skip
    bridges = [str(_itk_file(tmp_path / f"b{i}.txt", _similarity(1.0, 0, (0, 0, 0))))
               for i in (1, 2)] + [None]  # fmt: skip
    bridges.append(str(_itk_file(tmp_path / "b4.txt", _similarity(1.02, 3, (1, 0, 0)))))
    order = []
    replace = os.replace

    def recording_replace(src, dst):
        order.append(Path(dst).name)
        return replace(src, dst)

    monkeypatch.setattr(os, "replace", recording_replace)
    out = tmp_path / "out"
    result = write_surrogate(rows, bridges, **_kwargs(tmp_path, donors))
    assert result == surrogate_t1w_path(out, "T") and result.is_file()
    sidecar_path = surrogate_sidecar_path(out, "T")
    sidecar = json.loads(sidecar_path.read_text())
    assert set(sidecar) == SIDECAR_KEYS
    record = sidecar["SurrogateAnatomy"]
    assert record["Candidates"] == 4 and record["Accepted"] == 2
    assert record["Donor"] == donors[3].identity() and record["Transform"] == "similarity"
    assert record["SurrogateT1w"] == "bids::sourcedata/sub-T/anat/sub-T_T1w.nii.gz"
    assert record["AnchorCT"] == ANCHOR["URI"]
    ranked = sidecar["SurrogateCandidates"]
    assert [r["index"] for r in ranked] == [4, 1, 2, 3]
    assert [r["rank"] for r in ranked] == [1, 2, None, None]
    assert [r["chosen"] for r in ranked] == [True, False, False, False]
    failed = ranked[3]
    assert failed["status"] == "registration failed"
    assert failed["reason"] == "registration failed: RuntimeError: ANTs exited (crash file /c)"
    assert "outside surrogate.scale_range" in ranked[2]["reason"] and not ranked[2]["accepted"]
    assert ranked[0]["reason"] == "" and ranked[0]["accepted"]
    bridge_dir = result.parent / SURROGATE_BRIDGES_DIR
    name = "cand-{:02d}_from-ct_to-T1w_mode-image_xfm.txt"
    assert sorted(p.name for p in bridge_dir.glob("*.txt")) == [name.format(1), name.format(4)]
    bridge_json = json.loads((bridge_dir / name.format(4)).with_suffix(".json").read_text())
    assert bridge_json == {"Sources": [ANCHOR["URI"], donors[3].uri(donors[3].t1w_preproc)],
                           "Candidate": 4, "Donor": donors[3].identity()}  # fmt: skip
    assert len(list(bridge_dir.glob("*.json"))) == 2
    assert ranked[0]["bridge_xfm"] == f"{SURROGATE_BRIDGES_DIR}/{name.format(4)}"
    assert ranked[2]["bridge_xfm"] is None and ranked[3]["bridge_xfm"] is None
    assert sidecar["AnchorCT"] == ANCHOR and sidecar["PoseSearch"] is None
    assert sidecar["TargetCavity"]["cavity_ml"] == 70.0
    assert sidecar["GeneratedBy"] == [{"Name": "monkeybiz", "Version": __version__}]
    assert sidecar["ConfigFiles"][0]["layer"] == "settings"
    assert sidecar["Sources"] == [donors[3].uri(donors[3].t1w_preproc),
                                  donors[3].uri(donors[3].brain_mask), ANCHOR["URI"]]
    log = out / "sub-T" / "log" / "RUN" / "surrogate_candidates.json"
    table = json.loads(log.read_text())
    assert table["subject"] == "T" and table["rank_by"] == "cavity_surface_distance"
    assert table["rows"] == ranked
    figure = out / "sub-T" / "figures" / "sub-T_desc-surrogatect_T1w.svg"
    assert figure.is_file()
    assert fake_panel[0][1] == str(bridge_dir / name.format(4))
    assert fake_panel[0][2] == str(donors[3].t1w_preproc)
    assert fake_panel[0][4] == [-500.0, 1500.0]
    # candidates log, then the sidecar, then the image
    assert order.index("surrogate_candidates.json") < order.index(sidecar_path.name)
    assert order.index(sidecar_path.name) < order.index(result.name)
    assert not list(result.parent.glob(".*"))  # no temporary file left


def test_write_surrogate_ct_to_ct_sources(tmp_path, fake_panel):
    donor = _donor(tmp_path / "s1", "01")
    ct = _img(donor.study.root / "sub-01" / "ses-1" / "ct" / "sub-01_ses-1_ct.nii.gz",
              np.zeros((4, 4, 4), np.float32))  # fmt: skip
    pet = donor.study.derivatives / "sub-01" / "ses-1" / "pet"
    xfm = pet / "sub-01_ses-1_from-ct_to-T1w_mode-image_xfm.txt"
    xfm.parent.mkdir(parents=True)
    matrix_to_itk_affine(np.eye(4), xfm)
    donor = Donor(**{**donor.__dict__, "ct": ct, "ct2t1w_xfm": xfm})
    row = {**_row(1, donor), "bridge": "ct-to-ct", "bone_correlation": 0.8}
    bridge = str(_itk_file(tmp_path / "b1.txt", np.eye(4)))
    result = write_surrogate([row], [bridge], **_kwargs(tmp_path, [donor]))
    sources = json.loads(surrogate_sidecar_path(tmp_path / "out", "T").read_text())["Sources"]
    assert result is not None
    assert sources[3:] == [donor.uri(ct), donor.uri(xfm)]
    record = json.loads(surrogate_sidecar_path(tmp_path / "out", "T").read_text())
    assert record["SurrogateAnatomy"]["Bridge"] == "ct-to-ct"
    assert record["SurrogateAnatomy"]["Scores"]["BoneCorrelation"] == 0.8


def test_write_surrogate_panel_failure_is_a_placeholder(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no display")

    monkeypatch.setattr(surrogate_write, "plot_ct_overlay", broken)
    donor = _donor(tmp_path / "s1", "01")
    bridge = str(_itk_file(tmp_path / "b1.txt", np.eye(4)))
    result = write_surrogate([_row(1, donor)], [bridge], **_kwargs(tmp_path, [donor]))
    assert result is not None and result.is_file()
    figure = tmp_path / "out" / "sub-T" / "figures" / "sub-T_desc-surrogatect_T1w.svg"
    assert "no display" in figure.read_text() and "placeholder" in figure.read_text()


def _bare_donor(label: str) -> Donor:
    """A donor whose files are never read (the all-rejected path reads none)."""
    root = Path("/study")
    study = SourceStudy(root=root, derivatives=root / "derivatives" / "monkeybiz",
                        version=__version__, description={})  # fmt: skip
    return Donor(study=study, subject=label, raw_t1w=f"sub-{label}/anat/sub-{label}_T1w.nii.gz",
                 checksum=label * 32, t1w_preproc=root / "t1w.nii.gz",
                 brain_mask=root / "mask.nii.gz")  # fmt: skip


def _bad_row(index: int) -> dict:
    return _row(index, _bare_donor(f"0{index}"), scale=2.0)


def _failed_row(index: int) -> dict:
    return failed_row(index, _bare_donor(f"0{index}"), "ct-to-t1w", "ValueError: truncated")


def test_write_surrogate_all_rejected_writes_table_and_skips(tmp_path, fake_panel):
    kwargs = _kwargs(tmp_path, [_bare_donor("01"), _bare_donor("02")])
    result = write_surrogate([_bad_row(1), _failed_row(2)], [None, None], **kwargs)
    assert result is None
    table = json.loads((tmp_path / "out/sub-T/log/RUN/surrogate_candidates.json").read_text())
    assert [r["status"] for r in table["rows"]] == ["registered", "registration failed"]
    assert all(r["accepted"] is False and r["rank"] is None for r in table["rows"])
    assert not surrogate_t1w_path(tmp_path / "out", "T").exists()
    assert not surrogate_sidecar_path(tmp_path / "out", "T").exists()
    assert not (tmp_path / "out/sourcedata").exists()
    assert not (tmp_path / "out/sub-T/figures").exists() and fake_panel == []


def test_surrogate_record_matches_the_shared_vocabulary(tmp_path):
    donor = _donor(tmp_path / "s1", "07")
    row = {**_row(3, donor, scale=0.962), "scale_factors": [0.97, 0.96, 0.955],
           "cavity_surface_distance_mm": 0.81, "cavity_dice": 0.93}  # fmt: skip
    record = surrogate_record(row, transform="similarity", rank_by="cavity_surface_distance",
                              n_candidates=20, n_accepted=18, anchor_uri=ANCHOR["URI"],
                              subject="T")  # fmt: skip
    assert set(record) == {"Surrogate", "SurrogateT1w", "Donor", "Bridge", "Transform",
                           "Scale", "ScaleFactors", "RankBy", "Scores", "Candidates",
                           "Accepted", "AnchorCT", "T1wOrientation"}  # fmt: skip
    assert record["Surrogate"] is True and record["Scale"] == 0.962
    assert record["Scores"] == {"CavitySurfaceDistanceMm": 0.81, "CavityDice": 0.93,
                                "SkullDice": 0.9, "SkullVolumeRatio": 0.9,
                                "BoneCorrelation": None}  # fmt: skip
    assert record["Donor"]["Subject"] == "sub-07"


@pytest.mark.parametrize("failing", ["image", "sidecar"])
def test_failed_image_write_leaves_no_usable_pair(tmp_path, monkeypatch, fake_panel, failing):
    out = tmp_path / "out"
    orphan = surrogate_t1w_path(out, "T")  # an earlier generation's image, no sidecar
    _img(orphan, np.ones((4, 4, 4), np.float32))
    if failing == "image":
        def broken(*args):
            raise RuntimeError("antsApplyTransforms exited with code 1")

        monkeypatch.setattr(surrogate_write, "_similarity_image", broken)
    else:
        real = surrogate_write.write_json_atomic

        def broken(path, data, *args):
            if Path(path) == surrogate_sidecar_path(out, "T"):
                raise OSError("No space left on device")
            return real(path, data, *args)

        monkeypatch.setattr(surrogate_write, "write_json_atomic", broken)
    donor = _donor(tmp_path / "s1", "01")
    bridge = str(_itk_file(tmp_path / "b1.txt", np.eye(4)))
    with pytest.raises((RuntimeError, OSError)):
        write_surrogate([_row(1, donor)], [bridge], **_kwargs(tmp_path, [donor]))
    assert load_surrogate(out, "T") is None
    assert not orphan.exists()
    assert not list(orphan.parent.glob(".*"))  # the temporary image is removed


def test_non_finite_scores_are_written_as_null(tmp_path, fake_panel):
    donors = [_donor(tmp_path / "s1", "01"), _donor(tmp_path / "s2", "02")]
    bad = {**_row(2, donors[1], scale=2.0), "cavity_dice": float("nan"),
           "bone_correlation": np.float64("inf")}  # fmt: skip
    bridges = [str(_itk_file(tmp_path / f"b{i}.txt", np.eye(4))) for i in (1, 2)]
    write_surrogate([_row(1, donors[0]), bad], bridges, **_kwargs(tmp_path, donors))
    log = tmp_path / "out" / "sub-T" / "log" / "RUN" / "surrogate_candidates.json"
    sidecar = surrogate_sidecar_path(tmp_path / "out", "T")
    for text in (log.read_text(), sidecar.read_text()):
        assert "NaN" not in text and "Infinity" not in text
    rejected = json.loads(log.read_text())["rows"][1]
    assert rejected["cavity_dice"] is None and rejected["bone_correlation"] is None
    assert not rejected["accepted"]
