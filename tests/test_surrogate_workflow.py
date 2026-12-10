"""The surrogate T1w stage's workflows (``monkeybiz/workflows/anat/surrogate.py``).

Build tests and the per-candidate isolation only: nothing here runs ANTs (the
end-to-end runs are slow tests). The donors are tiny NIfTI images written by
:func:`_donor`; the target files are tiny existing masks.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from monkeybiz import __version__
from monkeybiz.conf import load_config
from monkeybiz.transforms.convert import matrix_to_itk_affine
from monkeybiz.transforms.registry import CT, CTDONOR, T1W
from monkeybiz.utils.anat_reuse import SourceStudy
from monkeybiz.utils.provenance import helper_source_hash
from monkeybiz.utils.surrogate_pool import Donor
from monkeybiz.workflows.anat import surrogate
from monkeybiz.workflows.anat.surrogate import (
    FAILED,
    REGISTERED,
    TARGET_FIELDS,
    candidate_bridge,
    check_candidate,
    failed_row,
    init_candidate_wf,
    init_pose_wf,
    init_surrogate_target_wf,
    pose_rotations,
    register_candidates,
    score_candidate,
    search_pose,
)

CFG = load_config("cynomolgus")
ROTATED = CFG.with_overrides(**{"settings.ct.registration_starts": "rotated"})
SCORE_KEYS = ("scale", "scale_factors", "anisotropy", "cavity_surface_distance_mm",
              "cavity_dice", "skull_dice", "skull_volume_ratio", "bone_correlation",
              "metric")  # fmt: skip


def _image(path: Path, data: np.ndarray, zoom: float = 2.0) -> Path:
    affine = np.diag([zoom, zoom, zoom, 1.0])
    affine[:3, 3] = -zoom * (np.array(data.shape) - 1) / 2
    nib.Nifti1Image(data, affine).to_filename(str(path))
    return path


def _ball(shape=(16, 16, 16), radius=5.0) -> np.ndarray:
    ijk = np.indices(shape).astype(float)
    centre = (np.array(shape) - 1) / 2
    return (np.sqrt(((ijk.T - centre) ** 2).sum(-1)).T <= radius).astype(np.uint8)


def _xfm(path: Path, matrix: np.ndarray | None = None) -> Path:
    matrix_to_itk_affine(np.eye(4) if matrix is None else matrix, path)
    return path


def _donor(root: Path, label: str, *, with_ct: bool = False) -> Donor:
    """A donor with a tiny T1w and brain mask, and with ``with_ct`` a CT and identity xfm."""
    root.mkdir(parents=True, exist_ok=True)
    study = SourceStudy(root=root, derivatives=root / "derivatives" / "monkeybiz",
                        version=__version__, description={})  # fmt: skip
    ball = _ball()
    t1w = _image(root / f"sub-{label}_desc-preproc_T1w.nii.gz", ball.astype(np.float32) * 100)
    mask = _image(root / f"sub-{label}_desc-brain_mask.nii.gz", ball)
    ct = xfm = None
    if with_ct:
        ct = _image(root / f"sub-{label}_ct.nii.gz", ball.astype(np.float32) * 1000)
        xfm = _xfm(root / f"sub-{label}_from-ct_to-T1w_mode-image_xfm.txt")
    return Donor(study=study, subject=label, raw_t1w=f"sub-{label}/anat/sub-{label}_T1w.nii.gz",
                 checksum=label * 32, t1w_preproc=t1w, brain_mask=mask, ct=ct,
                 ct2t1w_xfm=xfm)  # fmt: skip


@pytest.fixture
def donors(tmp_path):
    return _donor(tmp_path / "a", "07"), _donor(tmp_path / "b", "08", with_ct=True)


@pytest.fixture
def target(tmp_path):
    ball = _ball()
    folder = tmp_path / "target"
    folder.mkdir()
    return {
        "ct_window": str(_image(folder / "ct_windowed.nii.gz", ball.astype(np.float32))),
        "ct_skull": str(_image(folder / "ct_skull_interior_mask.nii.gz", ball)),
        "ct_cavity": str(_image(folder / "ct_cavity_mask.nii.gz", ball)),
    }


def _good_row(index: int, donor: Donor) -> dict:
    row = {key: 1.0 for key in SCORE_KEYS}
    row.update(index=index, donor=donor.identity(), bridge="ct-to-t1w", status=REGISTERED,
               scale_factors=[1.0, 1.0, 1.0], bone_correlation=None)  # fmt: skip
    return row


def test_target_wf_builds(tmp_path):
    ct_path = _image(tmp_path / "ct.nii.gz", _ball().astype(np.float32))
    wf = init_surrogate_target_wf(CFG, ct_file=ct_path)
    assert {"squeeze_ct", "downsample_ct", "window_ct", "skull_mask", "closed_interior",
            "cavity"} <= set(wf.list_node_names())  # fmt: skip
    ref = CFG.species.brain_mask_refinement
    cavity = wf.get_node("cavity")
    assert cavity.inputs.opening_mm == ref.cavity_opening_mm
    assert cavity.inputs.regrowth_mm == ref.cavity_regrowth_mm
    assert cavity.inputs.working_mm == CFG.settings.ct.downsample_to_mm
    assert wf.get_node("closed_interior").inputs.closing_mm == ref.ct_closing_mm
    assert wf.get_node("closed_interior").inputs.code_hash == helper_source_hash(
        "monkeybiz.workflows.pet.ct", "monkeybiz.workflows.pet.coreg")  # fmt: skip
    assert wf.get_node("inputnode").inputs.ct == str(ct_path)
    assert set(TARGET_FIELDS) == set(wf.get_node("outputnode").outputs.copyable_trait_names())


def test_ct_to_t1w_candidate_builds_and_composes(donors, target):
    donor, _ = donors
    wf = init_candidate_wf(CFG, donor, 1, bridge="ct-to-t1w", transform="similarity",
                           pet_voxel_mm=1.2, rotations=[], target=target,
                           name="cand_01_wf")  # fmt: skip
    assert wf.registry.get(CT, T1W).kind == "affine"
    assert wf.get_node("ct2t1w_registration").inputs.transforms == ["Rigid", "Similarity"]
    assert wf.get_node("inputnode").inputs.t1w_brain_mask == str(donor.brain_mask)
    assert wf.get_node("cavity_in").inputs.out == target["ct_cavity"]
    assert wf.get_node("cavity_t1w").inputs.interpolation == "NearestNeighbor"
    assert wf.get_node("pose_in").inputs.rotations == []
    names = set(wf.list_node_names())
    assert {"compose_bridge", "skull_t1w", "score", "outputnode"} <= names
    assert "ct_on_donor_ct" not in names and "squeeze_ct" not in names
    # The bridge's fixed mask: the species CT to T1w dilation (report: dilation decision).
    dilation = CFG.species.ct_morphology.t1w_mask_dilation_mm
    assert wf.get_node("t1w_mask_dilated").inputs.radius_mm == dilation
    assert wf.get_node("score").inputs.code_hash


def test_ct_to_ct_candidate_chains_through_the_donor_ct(donors, target):
    _, ct_donor = donors
    wf = init_candidate_wf(CFG, ct_donor, 2, bridge="ct-to-ct", transform="similarity",
                           pet_voxel_mm=1.2, rotations=[], target=target,
                           name="cand_02_wf")  # fmt: skip
    chain = wf.registry.compose_for_labels([CT, CTDONOR, T1W])
    assert chain[0] == (ct_donor.ct2t1w_xfm, False) and len(chain) == 2
    assert "squeeze_ct" in wf.list_node_names()  # the donor CT's own preparation
    assert wf.registry.get(CT, CTDONOR).kind == "affine"
    assert wf.registry.get(CTDONOR, T1W).kind == "rigid"
    reg = wf.get_node("ct2ct_registration")
    assert reg.inputs.transforms == ["Rigid", "Similarity"]
    assert wf.get_node("ct_on_donor_ct").inputs.interpolation == "Linear"
    assert wf.get_node("donor_ct_in").inputs.ct == str(ct_donor.ct)
    assert "ct2t1w_registration" not in wf.list_node_names()
    # every wrapped helper reruns when the modules its body calls change
    pinned = {
        "ctdonor_mask_dilated": ("monkeybiz.workflows.pet.coreg",),
        "ct2ct_init": ("monkeybiz.workflows.pet.ct", "monkeybiz.transforms.convert"),
        "ct2ct_xfm": ("monkeybiz.transforms.convert",),
    }
    for node, modules in pinned.items():
        assert wf.get_node(node).inputs.code_hash == helper_source_hash(*modules)


def test_candidate_bridge_setting(donors):
    donor, ct_donor = donors
    assert candidate_bridge(ct_donor, "auto") == "ct-to-ct"
    assert candidate_bridge(donor, "auto") == "ct-to-t1w"
    assert candidate_bridge(donor, "ct") is None
    assert candidate_bridge(ct_donor, "t1w") == "ct-to-t1w"
    assert candidate_bridge(ct_donor, "ct") == "ct-to-ct"


def test_pose_rotations():
    assert pose_rotations({"chosen_rotation_deg": [0.0, 0.0, 0.0]}) == []
    assert pose_rotations({"chosen_rotation_deg": [-30.0, 0.0, 0.0]}) == [[-30.0, 0.0, 0.0]]


def test_pose_wf_builds_rigid_with_the_rotated_starts(donors, target):
    donor, _ = donors
    wf = init_pose_wf(ROTATED, donor=donor, pet_voxel_mm=1.2, target=target)
    assert wf.get_node("ct2t1w_registration").inputs.transforms == ["Rigid"]
    expected = [[float(a) for a in r] for r in ROTATED.settings.ct.t1w_start_rotations_deg]
    assert wf.get_node("ct2t1w_starts").inputs.rotations_deg == expected


def test_score_candidate_on_synthetic_masks(tmp_path, donors):
    # cavity and skull interior = brain mask (same file): skull_dice 1, ratio 1, distance 0,
    # identity bridge: scale 1, anisotropy 1, bone_correlation None, status "registered"
    donor, _ = donors
    mask = str(donor.brain_mask)
    bridge = str(_xfm(tmp_path / "bridge.txt"))
    row = score_candidate(3, donor.identity(), "ct-to-t1w", mask, mask, mask, bridge)
    assert row["skull_dice"] == pytest.approx(1.0)
    assert row["skull_volume_ratio"] == pytest.approx(1.0)
    assert row["cavity_dice"] == pytest.approx(1.0)
    assert row["cavity_surface_distance_mm"] == pytest.approx(0.0)
    assert row["scale"] == pytest.approx(1.0) and row["anisotropy"] == pytest.approx(1.0)
    assert row["scale_factors"] == pytest.approx([1.0, 1.0, 1.0])
    assert row["bone_correlation"] is None and row["status"] == REGISTERED
    assert row["index"] == 3 and row["donor"] == donor.identity() and row["bridge"] == "ct-to-t1w"


def test_score_candidate_bone_correlation(tmp_path, donors):
    _, ct_donor = donors
    mask = str(ct_donor.brain_mask)
    bridge = str(_xfm(tmp_path / "bridge.txt"))
    noise = np.random.default_rng(0).normal(size=(16, 16, 16)).astype(np.float32)
    ct = _image(tmp_path / "ct.nii.gz", np.where(_ball() > 0, 1000 + 100 * noise, 0))
    row = score_candidate(1, ct_donor.identity(), "ct-to-ct", mask, mask, mask, bridge,
                          ct_on_donor_ct=str(ct), donor_ct_grid=str(ct), donor_ct_3d=str(ct),
                          bone_threshold_hu=400.0)  # fmt: skip
    assert row["bone_correlation"] == pytest.approx(1.0)


def test_register_candidates_isolates_a_failing_candidate(tmp_path, monkeypatch, donors,
                                                         target):
    d1, _ = donors
    d2, d3 = _donor(tmp_path / "c", "09"), _donor(tmp_path / "d", "10")

    def fake_run(cfg, donor, index, **kw):
        if index == 2:
            raise RuntimeError("antsRegistration exited with code 1\n  ...\nITK ERROR: bad header")
        return _good_row(index, donor), str(_xfm(tmp_path / f"bridge_{index}.txt"))

    monkeypatch.setattr(surrogate, "run_candidate", fake_run)
    rows, bridges = register_candidates(CFG, [d1, d2, d3], ["ct-to-t1w"] * 3,
                                        transform="similarity", pet_voxel_mm=1.2,
                                        rotations=[], target=target, base_dir=tmp_path,
                                        n_procs=2)  # fmt: skip
    assert [r["status"] for r in rows] == ["registered", "registration failed", "registered"]
    assert rows[1]["reason"].startswith("registration failed: RuntimeError")
    assert "ITK ERROR: bad header" in rows[1]["reason"] and rows[1]["accepted"] is False
    assert bridges[1] is None and bridges[0] and bridges[2]
    assert [r["index"] for r in rows] == [1, 2, 3]
    assert rows[1]["donor"] == d2.identity()
    assert all(rows[1][key] is None for key in SCORE_KEYS)


def test_failed_row_has_every_score_null(donors):
    donor, _ = donors
    row = failed_row(4, donor, "ct-to-ct", "ValueError: no")
    assert row["status"] == FAILED and row["reason"] == "registration failed: ValueError: no"
    assert all(row[key] is None for key in SCORE_KEYS)
    assert row["accepted"] is False and row["rank"] is None and row["chosen"] is False
    assert row["bridge_xfm"] is None and row["index"] == 4 and row["bridge"] == "ct-to-ct"


def test_run_candidate_failure_names_the_crash_file(tmp_path, donors, target):
    # An unreadable target skull interior fails the candidate's workflow at run time (no
    # ANTs is reached: the first node to read it, the centroid start, is a Python node);
    # the row names the crash file.
    donor, _ = donors
    Path(target["ct_skull"]).write_bytes(b"not a nifti")
    rows, bridges = register_candidates(CFG, [donor], ["ct-to-t1w"], transform="similarity",
                                        pet_voxel_mm=1.2, rotations=[], target=target,
                                        base_dir=tmp_path / "work", n_procs=1)  # fmt: skip
    assert rows[0]["status"] == FAILED and bridges == [None]
    assert "crash file" in rows[0]["reason"]
    assert rows[0]["reason"].startswith("registration failed: ")
    assert str(tmp_path / "work" / "cand_01" / "crash") in rows[0]["reason"]


@pytest.mark.parametrize("which", ["t1w_preproc", "brain_mask", "ct"])
def test_truncated_donor_image_is_a_failed_candidate(tmp_path, donors, target, which):
    # ITK reads a truncated gzip as zeros with exit code 0; the candidate reads the donor
    # images in full first, so the row names the file (no workflow, no ANTs).
    _, donor = donors  # the donor with a CT, registered with the ct-to-ct bridge
    path = getattr(donor, which)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    assert nib.load(str(path)).shape  # the header still reads
    rows, bridges = register_candidates(CFG, [donor], ["ct-to-ct"], transform="similarity",
                                        pet_voxel_mm=1.2, rotations=[], target=target,
                                        base_dir=tmp_path / "work", n_procs=1)  # fmt: skip
    assert rows[0]["status"] == FAILED and bridges == [None]
    assert rows[0]["reason"].startswith(f"registration failed: ValueError: donor image "
                                        f"cannot be read in full: {path} (OSError: ")  # fmt: skip
    assert "Expected" in rows[0]["reason"] and "bytes" in rows[0]["reason"]  # nibabel's counts
    assert not (tmp_path / "work" / "cand_01").exists()


def test_check_donor_images_reads_the_ct_only_for_ct_to_ct(donors):
    _, donor = donors
    donor.ct.write_bytes(b"not a nifti")
    surrogate.check_donor_images(donor, "ct-to-t1w")
    with pytest.raises(ValueError, match="donor image cannot be read in full"):
        surrogate.check_donor_images(donor, "ct-to-ct")


def test_search_pose_skips_without_rotated_starts(tmp_path, donors, target):
    assert search_pose(CFG, list(donors), ["ct-to-t1w", "ct-to-ct"], pet_voxel_mm=1.2,
                       target=target, base_dir=tmp_path) is None  # fmt: skip


def test_search_pose_falls_back_to_the_next_donor(tmp_path, monkeypatch, donors, target):
    d1, ct_donor = donors
    d3 = _donor(tmp_path / "c", "09")
    tried = []

    def fake_pose(cfg, donor, **kw):
        tried.append(donor.subject)
        if donor is d1:
            raise RuntimeError("antsRegistration exited with code 1")
        return {"chosen_rotation_deg": [-60.0, 0.0, 0.0]}

    monkeypatch.setattr(surrogate, "_run_pose", fake_pose)
    record = search_pose(ROTATED, [d1, ct_donor, d3], ["ct-to-t1w", "ct-to-ct", "ct-to-t1w"],
                         pet_voxel_mm=1.2, target=target, base_dir=tmp_path)  # fmt: skip
    assert tried == ["07", "09"]  # the CT-to-CT donor is not a pose donor
    assert record["donor"] == d3.identity() and record["rotations"] == [[-60.0, 0.0, 0.0]]
    assert record["failed"][0]["donor"] == d1.identity()
    assert record["failed"][0]["reason"].startswith("registration failed: RuntimeError")


def test_search_pose_skips_a_truncated_donor(tmp_path, monkeypatch, donors, target):
    # The pose search reads its donor's images in full first: a truncated first donor is
    # a failed attempt naming the file, and the next donor is tried (no ANTs: the pose
    # workflow run is replaced).
    from types import SimpleNamespace

    d1, _ = donors
    d2 = _donor(tmp_path / "c", "09")
    data = d1.t1w_preproc.read_bytes()
    d1.t1w_preproc.write_bytes(data[: len(data) // 2])
    built = []

    def fake_init(cfg, *, donor, **kw):
        built.append(donor.subject)
        return donor

    start = {"chosen": 0, "metric": [-1.0], "chosen_rotation_deg": [-60.0, 0.0, 0.0]}
    monkeypatch.setattr(surrogate, "init_pose_wf", fake_init)
    monkeypatch.setattr(surrogate, "_run_wf", lambda wf, base_dir: SimpleNamespace(start=start))
    record = search_pose(ROTATED, [d1, d2], ["ct-to-t1w", "ct-to-t1w"], pet_voxel_mm=1.2,
                         target=target, base_dir=tmp_path)  # fmt: skip
    assert built == ["09"]  # no pose workflow for the truncated donor
    assert record["donor"] == d2.identity() and record["start"] == start
    (fail,) = record["failed"]
    assert fail["donor"] == d1.identity()
    assert fail["reason"].startswith(f"registration failed: ValueError: donor image cannot be "
                                     f"read in full: {d1.t1w_preproc} (OSError: ")  # fmt: skip


def test_search_pose_every_attempt_failed(tmp_path, monkeypatch, donors, target):
    def fake_pose(cfg, donor, **kw):
        raise ValueError("bad")

    monkeypatch.setattr(surrogate, "_run_pose", fake_pose)
    record = search_pose(ROTATED, [donors[0]], ["ct-to-t1w"], pet_voxel_mm=1.2,
                         target=target, base_dir=tmp_path)  # fmt: skip
    assert record["donor"] is None and record["start"] is None and record["rotations"] == []
    assert len(record["failed"]) == 1


def test_unusable_transform_is_a_failed_registration(tmp_path, donors):
    # check_candidate raises ValueError for a bridge file with NaN parameters, for a
    # determinant <= 0, for a non-finite metric and for a row whose skull_dice is None
    donor, _ = donors
    good = str(_xfm(tmp_path / "good.txt"))
    check_candidate(_good_row(1, donor), good)
    nan = tmp_path / "nan.txt"
    nan.write_text(Path(good).read_text().replace("Parameters: 1", "Parameters: nan", 1))
    with pytest.raises(ValueError):
        check_candidate(_good_row(1, donor), str(nan))
    flip = str(_xfm(tmp_path / "flip.txt", np.diag([-1.0, 1.0, 1.0, 1.0])))
    with pytest.raises(ValueError, match="determinant"):
        check_candidate(_good_row(1, donor), flip)
    with pytest.raises(ValueError, match="metric"):
        check_candidate({**_good_row(1, donor), "metric": float("nan")}, good)
    with pytest.raises(ValueError, match="skull_dice"):
        check_candidate({**_good_row(1, donor), "skull_dice": None}, good)
    with pytest.raises(ValueError):
        check_candidate(_good_row(1, donor), str(tmp_path / "missing.txt"))


def _double(x):
    return 2 * x


def test_run_wf_reads_the_values_connected_to_the_outputnode(tmp_path):
    # Nipype drops identity nodes from the graph it executes; the outputs are read from
    # the nodes that feed the outputnode.
    from nipype.interfaces import utility as niu
    from nipype.pipeline import engine as pe

    wf = pe.Workflow(name="w")
    double = pe.Node(niu.Function(function=_double, input_names=["x"], output_names=["y"]),
                     name="double")  # fmt: skip
    double.inputs.x = 21
    outputnode = pe.Node(niu.IdentityInterface(fields=["row"]), name="outputnode")
    wf.connect(double, "y", outputnode, "row")
    assert surrogate._run_wf(wf, tmp_path / "run").row == 42
    assert (tmp_path / "run" / "w" / "double").is_dir()


# --------------------------------------------------------------------------------------
# generate_surrogate
# --------------------------------------------------------------------------------------


def _anchor(tmp_path: Path):
    from monkeybiz.utils.bids import AnatCT

    ses = tmp_path / "bids" / "sub-T" / "ses-1"
    for folder in ("ct", "pet"):
        (ses / folder).mkdir(parents=True)
    ct = _image(ses / "ct" / "sub-T_ses-1_ct.nii.gz", _ball().astype(np.float32) * 1000)
    pet = _image(ses / "pet" / "sub-T_ses-1_pet.nii.gz", np.zeros((4, 4, 4), np.float32),
                 zoom=1.5)  # fmt: skip
    return AnatCT(session="1", ct=ct, pet=pet, reason="the only session with a CT and PET")


def test_generate_surrogate_wires_the_steps(tmp_path, monkeypatch, donors, target):
    from types import SimpleNamespace

    from monkeybiz.interfaces.bids import SinkContext
    from monkeybiz.workflows.anat import surrogate_write

    no_ct, with_ct = donors
    calls: dict[str, list] = {"run": [], "pose": [], "register": [], "write": []}
    qc = {"cavity_ml": 70.0, "skull_interior_ml": 60.0, "reason": ""}

    def fake_run(wf, base_dir, crash_dir=None):
        calls["run"].append((wf.name, base_dir, crash_dir))
        return SimpleNamespace(**target, ct_3d="ct3d", ct_grid="grid", cavity_qc=qc)

    def fake_pose(cfg, donors, bridges, **kw):
        calls["pose"].append(([d.subject for d in donors], bridges))
        return {"donor": None, "start": None, "rotations": [[-60.0, 0.0, 0.0]], "failed": []}

    def fake_register(cfg, donors, bridges, **kw):
        calls["register"].append(([d.subject for d in donors], bridges, kw))
        rows = [failed_row(i, d, b, "RuntimeError: x")
                for i, (d, b) in enumerate(zip(donors, bridges, strict=True), start=1)]
        return rows, [None] * len(rows)

    def fake_write(rows, bridges, **kw):
        calls["write"].append((rows, bridges, kw))
        return None

    monkeypatch.setattr(surrogate, "_run_wf", fake_run)
    monkeypatch.setattr(surrogate, "search_pose", fake_pose)
    monkeypatch.setattr(surrogate, "register_candidates", fake_register)
    monkeypatch.setattr(surrogate_write, "write_surrogate", fake_write)
    anchor = _anchor(tmp_path)
    out = tmp_path / "out"
    files = [{"layer": "settings", "path": "/x", "sha256": "s"}]
    ctx = SinkContext(output_dir=out, dataset_links={"raw": tmp_path / "bids"},
                      config_files=files)  # fmt: skip
    cfg = CFG.with_overrides(**{"settings.surrogate.bridge": "ct"})
    result, log = surrogate.generate_surrogate(
        cfg, subject="T", anchor_ct=anchor, donors=[no_ct, with_ct], ctx=ctx,
        work_dir=tmp_path / "work", run_uuid="RUN", n_procs=3)  # fmt: skip
    assert result is None
    assert log == out / "sub-T" / "log" / "RUN" / "surrogate_candidates.json"
    (name, base_dir, crash_dir), = calls["run"]
    assert base_dir == tmp_path / "work" / "surrogate" / "sub-T"
    assert crash_dir == out / "sub-T" / "log" / "RUN"
    assert calls["pose"] == []  # translation starts: no pose search
    (subjects, bridges, kw), = calls["register"]
    assert subjects == ["08"] and bridges == ["ct-to-ct"]  # the donor without a CT dropped
    assert kw["n_procs"] == 3 and kw["rotations"] == [] and kw["pet_voxel_mm"] == 1.5
    assert kw["target"] == target and kw["transform"] == cfg.settings.surrogate.transform
    (rows, xfms, wkw), = calls["write"]
    assert [r["status"] for r in rows] == ["registration failed"] and xfms == [None]
    assert wkw["donors"] == [with_ct] and wkw["pose"] is None and wkw["cavity_qc"] == qc
    assert wkw["anchor"]["URI"] == "bids:raw:sub-T/ses-1/ct/sub-T_ses-1_ct.nii.gz"
    assert wkw["anchor"]["Session"] == "1" and len(wkw["anchor"]["SourceChecksum"]) == 64
    assert wkw["ct_window"] == target["ct_window"] and wkw["output_dir"] == out
    morph = cfg.species.ct_morphology
    assert wkw["guards"] == {
        "min_dice": morph.min_skull_brain_dice,
        "volume_ratio": list(morph.skull_to_brain_volume_ratio),
        "scale_range": list(cfg.settings.surrogate.scale_range),
        "max_anisotropy": cfg.settings.surrogate.max_anisotropy,
    }
    assert wkw["config_files"] == [{"layer": "settings", "path": "/x", "sha256": "s"}]

    # rotated starts: the pose search runs and its rotations reach the candidates
    calls.update(pose=[], register=[], write=[])
    rotated = cfg.with_overrides(**{"settings.ct.registration_starts": "rotated",
                                    "settings.surrogate.bridge": "t1w"})  # fmt: skip
    surrogate.generate_surrogate(
        rotated, subject="T", anchor_ct=anchor, donors=[no_ct, with_ct], ctx=ctx,
        work_dir=tmp_path / "work", run_uuid="RUN", n_procs=1)  # fmt: skip
    assert calls["pose"] == [(["07", "08"], ["ct-to-t1w", "ct-to-t1w"])]
    assert calls["register"][0][2]["rotations"] == [[-60.0, 0.0, 0.0]]
    assert calls["write"][0][2]["pose"]["rotations"] == [[-60.0, 0.0, 0.0]]


def test_raw_uri_without_a_subject_folder_names_the_path(tmp_path):
    with pytest.raises(ValueError, match="ct.nii.gz"):
        surrogate._raw_uri(tmp_path / "ct.nii.gz", None, "T")
