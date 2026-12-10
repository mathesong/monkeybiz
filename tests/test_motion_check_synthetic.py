"""The head-motion check (HMC off) on the synthetic PET, with and without motion (slow).

:func:`~monkeybiz.workflows.pet.motion_check.init_motion_check_wf` runs on the
moving phantom (``make_synthetic(..., motion=True)``: frames 5 to 12 moved, up to 2.9 mm
and 2.9 degrees, an abrupt step between frames 8 and 9) and on the no-motion phantom
(same seed, frames never moved). Inputs as the pipeline gives them with HMC off: the raw
PET, the ``twa-window`` petref (the early-window option) built from the unaligned frames
(:func:`~monkeybiz.workflows.pet.petref.extract_reference`) and the truth brain on the
PET grid (in the pipeline the T1w brain mask carried onto the petref grid). ``fwhm_mm``
is scaled to the phantom's 1.5 mm voxels as in ``tests/test_hmc_recovery.py``.

Expected: on the moving phantom a brain voxel is displaced more than
``settings.motion_check.max_displacement_mm`` (1.2 mm, one PET voxel), with one
``motion_check`` drift warning; the no-motion phantom stays below both limits (1.2 mm
and ``settings.motion_check.max_rotation_deg``, 2 degrees) and warns not.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import load_config
from monkeybiz.workflows.pet.motion_check import init_motion_check_wf
from monkeybiz.workflows.pet.petref import extract_reference, window_frames
from tests.make_synthetic import PET_VOXEL_MM, make_synthetic

pytestmark = pytest.mark.slow

BASE_CFG = load_config("cynomolgus")
#: The PET voxel the default hmc.fwhm_mm is set for (1.2 mm).
DEFAULTS_VOXEL_MM = 1.2
CFG = BASE_CFG.with_overrides(**{"settings.hmc.fwhm_mm": BASE_CFG.settings.hmc.fwhm_mm
                                 * PET_VOXEL_MM / DEFAULTS_VOXEL_MM,
                                 "settings.petref.strategy": "twa-window"})  # fmt: skip
BRAIN_LABELS = (1, 2, 3, 4, 5)
N_PROCS = min(os.cpu_count() or 1, 8)


def _inputs(bids: Path, work: Path) -> dict[str, str]:
    work.mkdir(parents=True, exist_ok=True)
    pet = next((bids / "sub-01/ses-01/pet").glob("*_pet.nii.gz"))
    meta = json.loads(pet.with_name(pet.name.replace(".nii.gz", ".json")).read_text())
    cwd = os.getcwd()
    os.chdir(work)
    try:
        frames = window_frames(meta, CFG.settings.petref.window_min)[0]
        petref = extract_reference(str(pet), "twa-window", meta["FrameTimesStart"],
                                   meta["FrameDuration"], frames)  # fmt: skip
    finally:
        os.chdir(cwd)
    seg = nib.load(next(bids.glob("truth/*_space-PET_dseg.nii.gz")))
    brain = np.isin(np.asanyarray(seg.dataobj), BRAIN_LABELS).astype(np.uint8)
    mask = work / "brain_mask_pet.nii.gz"
    nib.Nifti1Image(brain, seg.affine).to_filename(mask)
    return {"pet_file": str(pet), "petref": str(petref), "brain_mask": str(mask),
            "metadata": meta}  # fmt: skip


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    base = tmp_path_factory.mktemp("motion_check")
    wf = pe.Workflow(name="motion_check_test", base_dir=str(base / "work"))
    wf.config["execution"]["crashdump_dir"] = str(base)
    names = ("moving", "still")
    collect = pe.Node(niu.Merge(4, no_flatten=True), name="collect")
    for i, (name, motion) in enumerate(zip(names, (True, False), strict=True)):
        bids = base / f"bids_{name}"
        make_synthetic(bids, seed=0, motion=motion)
        inputs = _inputs(bids, base / f"inputs_{name}")
        sub = init_motion_check_wf(CFG, metadata=inputs["metadata"], name=name)
        for field in ("pet_file", "petref", "brain_mask"):
            setattr(sub.inputs.inputnode, field, inputs[field])
        wf.connect(sub, "outputnode.qc_json", collect, f"in{2 * i + 1}")
        wf.connect(sub, "outputnode.warnings_json", collect, f"in{2 * i + 2}")
    start = time.monotonic()
    graph = wf.run(plugin="MultiProc", plugin_args={"n_procs": N_PROCS})
    wall = time.monotonic() - start
    (node,) = [n for n in graph.nodes() if n.name == "collect"]
    out = node.result.outputs.out
    results = {}
    for i, name in enumerate(names):
        results[name] = (json.loads(Path(out[2 * i]).read_text()),
                         json.loads(Path(out[2 * i + 1]).read_text()))  # fmt: skip
    print(f"\nmotion check synthetic run: wall time {wall:.1f} s")
    return results


def _report(name: str, qc: dict) -> None:
    for f in qc["frames"]:
        print(f"{name}: frame {f['index'] + 1:2d} ({f['mid_time_s']:.0f} s) "
              f"{f['displacement_mm']:.3f} mm (centroid {f['translation_mm']:.3f} mm) "
              f"{f['rotation_deg']:.3f} deg")  # fmt: skip
    print(f"{name}: max {qc['max_displacement_mm']:.3f} mm, {qc['max_rotation_deg']:.3f} deg,"
          f" pattern {qc['pattern']}")


def test_moving_phantom_warns(run):
    qc, warnings = run["moving"]
    _report("moving", qc)
    assert [f["index"] for f in qc["frames"]] == [6, 8, 9, 11]
    assert qc["centre_source"] == "brain mask"
    assert qc["max_displacement_mm"] > qc["displacement_threshold_mm"] == 1.2
    (warning,) = warnings
    assert warning["stage"] == "motion_check"
    assert warning["message"].startswith("Head drift measured with HMC off: the brain is "
                                         "displaced up to")  # fmt: skip
    assert "from the PET reference (0 to 5 min)" in warning["message"]


def test_still_phantom_does_not_warn(run):
    qc, warnings = run["still"]
    _report("still", qc)
    assert qc["max_displacement_mm"] < qc["displacement_threshold_mm"]
    assert qc["max_rotation_deg"] < qc["rotation_threshold_deg"] == 2.0
    assert warnings == []
