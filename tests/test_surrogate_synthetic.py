"""The surrogate T1w end to end on the synthetic phantom (slow; ANTs).

The target is the synthetic dataset without its T1w (PET and CT only). The donors are
studies made from the phantom by ``tests/make_surrogate_donor.py``: the phantom head
scaled by a known factor and rotated by 10 degrees about the left-right axis, so the
true bridge from the target CT world to the donor T1w world is known (``D @ P``) and the
surrogate's ``Scale`` must be ``1 / scale``.

* ``test_bridge_recovers_the_scale``: pass 2 alone (``plan_run``, ``surrogate_donors``,
  ``generate_surrogate``) on a one-donor pool, once per bridge (``t1w``: the CT-to-T1w
  registration against the donor T1w; ``ct``: the CT-to-CT registration against the
  donor's own CT, its transform under the donor's ``pet/`` folder or, as an anatomy-only
  run writes it, under ``anat/``). The scale within 1 %, a qform equal to the sform, and
  the donor brain mask under the surrogate header on the target truth brain (Dice above
  0.9).
* ``test_corrupt_donor_yields_registration_failed_row``: three donors (scales 1.04, 1.08
  and 1.12, one study each), the 1.08 donor's ``desc-preproc_T1w`` truncated to half its
  bytes: it becomes a ``registration failed`` row and the best of the other two is chosen.
* ``test_end_to_end_surrogate_subject``: ``main()`` with ``--surrogate-anat auto`` on the
  target, with the phantom template and the synthetic species layer of
  ``tests/test_end_to_end_synthetic.py`` (the phantom is not macaque anatomy), the donor
  without a CT (``bridge auto`` then takes the CT-to-T1w bridge): passes 2 and 3 write the
  surrogate, its record in the anatomical sidecar, the TAC sidecar and
  ``AnatomicalSources``, the counted ``surrogate_anatomy`` warning and the report section.

Observed (32-core machine, the tests under ``taskset -c 0-7``, ``n_procs`` 4):

* scale error (``Scale * 1.08 - 1``): +0.45 % with the ct-to-t1w bridge (Scale 0.93011
  against 0.92593; scale factors equal to 1e-7), -0.02 % with the ct-to-ct bridge (Scale
  0.92574); brain Dice in target world 1.0000 for both (the residual moves the mask by
  about 0.1 mm at the brain edge, below the half voxel nearest-neighbour sampling resolves;
  the same check gives 0.978, 0.958 and 0.916 for a 0.5, 1 and 2 mm shift and 0.81 for the
  donor's own header). Cavity surface distance 0.47 and 0.43 mm, cavity Dice 0.97.
* corrupt-donor run: sub-11 (1.04) chosen, Scale 0.966 (true 0.962), surface distance
  0.456 mm; sub-13 (1.12) rank 2, Scale 0.897 (true 0.893), 0.491 mm; sub-12 (the
  truncated 1.08 donor) a ``registration failed`` row, reason ``ValueError: donor image
  cannot be read in full: <its desc-preproc_T1w> (OSError: Expected ...)``. Before the
  candidates read the donor images in full, ITK read the truncated gzip as zeros with
  exit code 0 and sub-12 was registered against half a head (metric -0.43 against -1.07,
  Scale 0.933, 0.512 mm) and accepted, ranked 3.
* wall time: generate_surrogate 12 s (ct-to-t1w, one donor), 10 s (ct-to-ct, one donor),
  14 s (three donors); the whole ``main()`` run 283 s; the four tests 327 s.
"""

from __future__ import annotations

import json
import multiprocessing
import shutil
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from monkeybiz.utils.bids import load_surrogate, surrogate_sidecar_path, surrogate_t1w_path
from tests.make_surrogate_donor import BRAIN_LABELS, make_donor_study
from tests.make_synthetic import SyntheticTruth, label_at

pytestmark = pytest.mark.slow

SCALE = 1.08  # the donor head 8 % larger
ROTATION_DEG = 10.0
N_PROCS = 4
MIN_BRAIN_DICE = 0.9
ANTS_SEED = "20260926"


@pytest.fixture(autouse=True)
def _clean_config():
    """Each test parses its own command line; restore the start method PETPrep changes."""
    from monkeybiz import config

    start_method = multiprocessing.get_start_method(allow_none=True)
    yield
    config.reset()
    multiprocessing.set_start_method(start_method, force=True)


@pytest.fixture
def target_bids(synthetic_bids, tmp_path) -> Path:
    """The synthetic dataset without its T1w: sub-01 has PET and CT only."""
    bids = Path(shutil.copytree(synthetic_bids, tmp_path / "target"))
    shutil.rmtree(bids / "sub-01/ses-01/anat")
    return bids


def _run_generation(target_bids: Path, studies, tmp_path: Path, bridge: str) -> dict | None:
    """Pass 2 for sub-01 alone; the surrogate's ``SurrogateAnatomy`` record or None."""
    from monkeybiz import config
    from monkeybiz.cli.parser import parse_args
    from monkeybiz.cli.run import generate_surrogate, plan_run, surrogate_donors
    from monkeybiz.interfaces.bids import SinkContext
    from monkeybiz.utils.bids import subject_config

    studies = [studies] if isinstance(studies, Path) else list(studies)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"surrogate": {"bridge": bridge}}))
    out, work = tmp_path / "out", tmp_path / "work"
    parse_args([str(target_bids), str(out), "participant", "-w", str(work),
                "--surrogate-anat", "auto", "--anat-derivatives", *map(str, studies),
                "--config", str(settings)])  # fmt: skip
    config.from_dict({}, init=("execution", "monkeybiz"))
    cfg = config.monkeybiz.layers
    plan, _ = plan_run(cfg)
    (sub,) = plan.surrogate_pending
    assert sub.subject == "01"
    donors, notes, links = surrogate_donors(plan, cfg, write_cache=True)
    assert len(donors["01"]) == len(studies), notes
    sub_cfg = subject_config(cfg, sub)
    ctx = SinkContext(output_dir=out,
                      dataset_links={**(config.execution.dataset_links or {}), **links},
                      config_files=[f.to_dict() for f in sub_cfg.config_files])  # fmt: skip
    start = time.monotonic()
    generate_surrogate(sub_cfg, subject="01", anchor_ct=sub.anat_ct, donors=donors["01"],
                       ctx=ctx, work_dir=work, run_uuid=config.execution.run_uuid,
                       n_procs=N_PROCS)  # fmt: skip
    print(f"\ngenerate_surrogate ({bridge} bridge, {len(studies)} donor(s)): "
          f"{time.monotonic() - start:.0f} s")
    return load_surrogate(out, "01")


def _truncate(path: Path) -> None:
    """Rewrite ``path`` with the first half of its bytes."""
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])


def _brain_dice_in_target_world(surrogate_img, study: Path, synthetic: Path) -> float:
    """Dice of the donor brain mask under the surrogate header and the target truth brain.

    Sampled on the target T1w grid of the synthetic dataset: each voxel centre is taken
    to the target CT (PET) world through the truth T1w-to-PET map, where the truth
    brain is ``label_at`` in labels 1 to 5, and into the donor mask's voxels through the
    inverse of the surrogate affine (the donor mask shares the donor T1w's grid; nearest
    neighbour, outside the grid is background).
    """
    truth = SyntheticTruth.from_json(synthetic / "truth.json")
    (mask_file,) = (study / "derivatives/monkeybiz").glob("sub-*/anat/*_desc-brain_mask.nii.gz")
    mask = np.asanyarray(nib.load(mask_file).dataobj) > 0
    shape = truth.shapes["t1w"]
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    ijk = np.concatenate([ijk.reshape(-1, 3), np.ones((ijk[..., 0].size, 1))], 1)
    pet_world = (truth.t1w_to_pet_true @ truth.affines["t1w"] @ ijk.T).T
    target = np.isin(label_at(pet_world[:, :3]), BRAIN_LABELS)
    vox = np.rint((np.linalg.inv(surrogate_img.affine) @ pet_world.T).T[:, :3]).astype(int)
    inside = np.all((vox >= 0) & (vox < mask.shape), axis=1)
    donor = np.zeros(len(vox), dtype=bool)
    donor[inside] = mask[tuple(vox[inside].T)]
    return float(2 * np.sum(target & donor) / (np.sum(target) + np.sum(donor)))


@pytest.mark.parametrize(
    "bridge,with_ct,ct_transform",
    [("t1w", False, "pet"), ("ct", True, "pet"), ("ct", True, "anat")],
)
def test_bridge_recovers_the_scale(
    synthetic_bids, target_bids, tmp_path, bridge, with_ct, ct_transform
):
    study, D = make_donor_study(synthetic_bids, tmp_path / "study", label="07", scale=SCALE,
                                rotation_deg=ROTATION_DEG, with_ct=with_ct,
                                ct_transform=ct_transform)  # fmt: skip
    record = _run_generation(target_bids, study, tmp_path, bridge=bridge)
    assert record is not None
    dice = _brain_dice_in_target_world(
        nib.load(surrogate_t1w_path(tmp_path / "out", "01")), study, synthetic_bids)
    print(f"{bridge} bridge: Scale {record['Scale']:.5f} (true {1 / SCALE:.5f}, error "
          f"{record['Scale'] * SCALE - 1:+.4%}), ScaleFactors {record['ScaleFactors']}, "
          f"brain Dice {dice:.4f}, Scores {record['Scores']}")  # fmt: skip
    assert record["Bridge"] == {"t1w": "ct-to-t1w", "ct": "ct-to-ct"}[bridge]
    assert record["Scale"] == pytest.approx(1 / SCALE, rel=0.01)
    s = nib.load(surrogate_t1w_path(tmp_path / "out", "01"))
    assert np.allclose(s.get_qform(), s.get_sform(), atol=1e-4)
    # the donor brain mask under the surrogate header overlaps the target truth brain
    assert dice > MIN_BRAIN_DICE


def test_corrupt_donor_yields_registration_failed_row(synthetic_bids, target_bids, tmp_path):
    """Heterogeneous donors: three donors (scales 1.04, 1.08, 1.12, one study each, given
    in that order with --anat-derivatives); the 1.08 donor's desc-preproc_T1w.nii.gz is
    truncated to half its bytes (a truncated gzip: its header still reads, so the pool
    admits it, and its registration fails)."""
    studies = [make_donor_study(synthetic_bids, tmp_path / f"s{k}", label=f"1{k}", scale=s,
                                rotation_deg=ROTATION_DEG, with_ct=False)[0]
               for k, s in enumerate((1.04, 1.08, 1.12), start=1)]  # fmt: skip
    _truncate(studies[1] / "derivatives/monkeybiz/sub-12/anat/sub-12_desc-preproc_T1w.nii.gz")
    record = _run_generation(target_bids, studies, tmp_path, bridge="t1w")
    assert record is not None and record["Candidates"] == 3
    sidecar = surrogate_sidecar_path(tmp_path / "out", "01")
    table = json.loads(sidecar.read_text())["SurrogateCandidates"]
    for r in table:
        print(f"{r['index']} {r['donor']['Subject']} {r['status']} scale {r['scale']} "
              f"csd {r['cavity_surface_distance_mm']} accepted {r['accepted']} rank "
              f"{r['rank']} chosen {r['chosen']} reason {r['reason']!r}")  # fmt: skip
    bad = next(r for r in table if r["donor"]["Subject"] == "sub-12")
    assert bad["status"] == "registration failed"
    assert bad["reason"].startswith("registration failed: ")
    assert bad["accepted"] is False and bad["rank"] is None
    good = [r for r in table if r["status"] == "registered" and r["accepted"]]
    best = min(good, key=lambda r: r["cavity_surface_distance_mm"])
    assert record["Donor"]["Subject"] == best["donor"]["Subject"] != "sub-12"


def test_end_to_end_surrogate_subject(synthetic_bids, target_bids, tmp_path, monkeypatch):
    from monkeybiz.cli.run import main
    from tests.test_end_to_end_synthetic import SPECIES, _phantom_home

    home = _phantom_home(synthetic_bids, tmp_path / "templateflow")
    monkeypatch.setenv("TEMPLATEFLOW_HOME", str(home))
    monkeypatch.setenv("ANTS_RANDOM_SEED", ANTS_SEED)
    study, _ = make_donor_study(synthetic_bids, tmp_path / "study", label="07", scale=SCALE,
                                rotation_deg=ROTATION_DEG, with_ct=False)  # fmt: skip
    out = tmp_path / "out"
    start = time.monotonic()
    assert main([str(target_bids), str(out), "participant", "-w", str(tmp_path / "w"),
                 "--surrogate-anat", "auto", "--anat-derivatives", str(study),
                 "--nprocs", str(N_PROCS), "--omp-nthreads", "2",
                 "--species-file", str(SPECIES), "--random-seed", ANTS_SEED]) == 0
    print(f"\nmain() with --surrogate-anat auto: {time.monotonic() - start:.0f} s")
    assert surrogate_t1w_path(out, "01").is_file()
    anat = json.loads((out / "sub-01/anat/sub-01_desc-preproc_T1w.json").read_text())
    assert anat["SurrogateAnatomy"]["Surrogate"] is True
    assert anat["Sources"] == ["bids::sourcedata/sub-01/anat/sub-01_T1w.nii.gz"]
    tacs = next((out / "sub-01/ses-01/pet").glob("*_label-wholebrain_desc-preproc_tacs.json"))
    assert "SurrogateAnatomy" in json.loads(tacs.read_text())
    desc = json.loads((out / "dataset_description.json").read_text())
    assert "SurrogateAnatomy" in desc["AnatomicalSources"]["sub-01"]
    warnings = json.loads((out / "sub-01/ses-01/log/warnings.json").read_text())["warnings"]
    assert "surrogate_anatomy" in [w["stage"] for w in warnings]
    report = (out / "sub-01.html").read_text()
    assert "Surrogate anatomy" in report and "desc-surrogatect_T1w.svg" in report
