"""Anatomical reuse and anatomy-only runs end to end on the synthetic dataset (slow).

Runs the real ``monkeybiz`` command (the harness of ``tests/test_end_to_end_synthetic.py``:
phantom template, synthetic species layer, fixed ``--random-seed``):

1. ``fresh``: the synthetic dataset, anatomy and PET (``OUT1``);
2. ``reuse``: the same dataset with ``--anat-derivatives OUT1`` in a new working
   directory: the anatomical workflow must not run, the anatomical files must be the
   copies with rewritten ``Sources``, and the PET outputs must equal the fresh run's;
3. ``renamed``: a second study holding the same T1w as ``sub-02``, with
   ``--anat-derivatives OUT1 --anat-only``: the match ignores the label and the copies
   are named ``sub-02``;
4. ``anat_only``: the synthetic dataset with ``--anat-only`` (working directory of
   ``fresh``, so the anatomy is cached): no ``pet/`` directory;
5. ``no_pet``: the synthetic dataset without its PET: the anatomical workflow runs and
   the run completes with anatomical outputs only;
6. ``species``: ``--anat-derivatives OUT1 --anat-only`` with a species layer whose
   ``whitematter`` reference region differs (WM plus CSF): the anatomy is reused, but the
   reference masks are rebuilt from the reused segmentation, with a warning.

Every run uses ``--omp-nthreads 1``: with several threads ITK's thread pool changes the
summation order of the dense MI metric from run to run, so two fresh runs with the same
seed can give slightly different CT-to-T1w registrations (here at 2 threads); one
thread makes the registrations reproducible, so the reused run's PET outputs can be
compared with the fresh run's exactly.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from monkeybiz.utils.bids import ANAT_ONLY_FLAG, ANAT_ONLY_NO_PET
from tests.test_anat_reuse import relabel_dataset
from tests.test_end_to_end_synthetic import EXPECTED, SPECIES, _monkeybiz, _phantom_home

pytestmark = pytest.mark.slow

ANAT_FILES = [f for f in EXPECTED if f.startswith("sub-01/anat/")]
PET_DIR = "sub-01/ses-01/pet"
ONE_THREAD = ("--omp-nthreads", "1")  # overrides the harness's value (last one wins)
TAC_RTOL = 1e-6


@pytest.fixture(scope="module")
def runs(synthetic_bids, tmp_path_factory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("reuse")
    home = _phantom_home(synthetic_bids, base / "templateflow")
    out = {
        name: base / f"out_{name}"
        for name in ("fresh", "reuse", "renamed", "anat_only", "no_pet", "species")
    }
    out["work_reuse"] = base / "work_reuse"
    fresh = str(out["fresh"])
    _monkeybiz(synthetic_bids, out["fresh"], base / "work", home, *ONE_THREAD)
    _monkeybiz(synthetic_bids, out["reuse"], out["work_reuse"], home, *ONE_THREAD,
               "--anat-derivatives", fresh)  # fmt: skip
    study2 = relabel_dataset(synthetic_bids, base / "study2", "01", "02")
    _monkeybiz(study2, out["renamed"], base / "work_renamed", home, *ONE_THREAD,
               "--anat-derivatives", fresh, "--anat-only")  # fmt: skip
    _monkeybiz(synthetic_bids, out["anat_only"], base / "work", home, *ONE_THREAD, "--anat-only")
    no_pet = Path(shutil.copytree(synthetic_bids, base / "no_pet_bids"))
    shutil.rmtree(no_pet / PET_DIR)
    _monkeybiz(no_pet, out["no_pet"], base / "work_no_pet", home, *ONE_THREAD)
    text = SPECIES.read_text()
    old = "  whitematter:\n    type: labels\n    atlas: tissue\n    indices: [2]"
    assert old in text
    species = base / "species_changed.yaml"
    species.write_text(text.replace(old, old.replace("[2]", "[2, 3]")))
    out["work_species"] = base / "work_species"
    _monkeybiz(synthetic_bids, out["species"], out["work_species"], home, *ONE_THREAD,
               "--species-file", str(species), "--anat-derivatives", fresh,
               "--anat-only")  # fmt: skip
    return out


def _resolve(uri: str, out: Path) -> Path:
    """The file a ``bids:`` URI of ``out``'s sidecars names (via its DatasetLinks)."""
    _, name, rel = uri.split(":", 2)
    if not name:
        return out / rel
    links = json.loads((out / "dataset_description.json").read_text())["DatasetLinks"]
    return Path(links[name]) / rel


def test_reuse_skips_the_anatomical_workflow(runs):
    work = runs["work_reuse"]
    assert not list(work.rglob("anat_preproc_wf")), "the anatomical workflow ran"
    assert list(work.rglob("anat_reuse"))
    timings = json.loads((runs["reuse"] / "sub-01/ses-01/log/timings.json").read_text())
    assert not any(s.startswith("anat_wf.anat_preproc_wf") for s in timings["stages"])


def test_reused_files_and_sidecars(runs):
    fresh, reuse = runs["fresh"], runs["reuse"]
    missing = [f for f in EXPECTED if not (reuse / f).is_file()]
    assert not missing, missing
    desc = json.loads((reuse / "dataset_description.json").read_text())
    ((link, target),) = [(k, v) for k, v in desc["DatasetLinks"].items() if k.startswith("anat")]
    assert Path(target) == fresh
    source = desc["AnatomicalSources"]["sub-01"]
    assert source["ReusedFrom"]["Subject"] == "sub-01"
    assert source["ReusedFrom"]["DerivativesPath"] == str(fresh)
    for f in ANAT_FILES:
        new, old = reuse / f, fresh / f
        assert new.read_bytes() == old.read_bytes(), f
        if f.endswith("_dseg.tsv"):
            continue  # the LUT shares the image's sidecar
        meta = json.loads(new.with_name(new.name.split(".")[0] + ".json").read_text())
        assert meta["Sources"] == [f"bids:{link}:{f}"], (f, meta["Sources"])
        assert _resolve(meta["Sources"][0], reuse) == old
        assert meta["ReusedFrom"]["Subject"] == "sub-01"
        assert meta["SourceT1wChecksum"] == source["SourceT1wChecksum"]
        fresh_meta = json.loads(old.with_name(old.name.split(".")[0] + ".json").read_text())
        assert fresh_meta["SourceT1wChecksum"] == source["SourceT1wChecksum"]


def test_every_reuse_sidecar_source_resolves(runs):
    out = runs["reuse"]
    for sidecar in out.glob("sub-01/**/*.json"):
        if "log" in sidecar.parts:
            continue
        for uri in json.loads(sidecar.read_text())["Sources"]:
            if uri.startswith(("bids::", "bids:anat")):
                assert _resolve(uri, out).is_file(), (sidecar.name, uri)


def test_reused_pet_outputs_equal_the_fresh_run(runs):
    fresh, reuse = runs["fresh"] / PET_DIR, runs["reuse"] / PET_DIR
    names = sorted(p.name for p in fresh.iterdir())
    assert names == sorted(p.name for p in reuse.iterdir())
    worst = 0.0
    for name in (n for n in names if n.endswith("_tacs.tsv")):
        a = pd.read_csv(fresh / name, sep="\t", na_values="n/a")
        b = pd.read_csv(reuse / name, sep="\t", na_values="n/a")
        assert list(a.columns) == list(b.columns)
        num = a.select_dtypes("number").columns
        np.testing.assert_allclose(b[num], a[num], rtol=TAC_RTOL, atol=1e-6, err_msg=name)
        denom = np.abs(a[num].to_numpy()).clip(min=1e-6)
        worst = max(worst, float(np.nanmax(np.abs(b[num].to_numpy() - a[num].to_numpy()) / denom)))
    print(f"\nlargest relative TAC difference, reuse vs fresh: {worst:.2e}")
    qc = json.loads((runs["reuse"] / "sub-01/ses-01/log/qc.json").read_text())
    assert {"anat_wf.anat_preproc_wf", "anat_wf.refmasks_wf", "anat_wf.anat_reuse"} <= set(qc)


def test_other_label_matches_and_is_renamed(runs):
    out = runs["renamed"]
    anat = out / "sub-02" / "anat"
    names = sorted(p.name for p in anat.iterdir())
    assert names == sorted(
        p.name.replace("sub-01", "sub-02") for p in (runs["fresh"] / "sub-01/anat").iterdir()
    )
    assert not (out / "sub-01").exists()
    assert not list(out.rglob("pet"))
    for sidecar in anat.glob("*.json"):
        meta = json.loads(sidecar.read_text())
        assert meta["ReusedFrom"]["Subject"] == "sub-01"
        assert all(s.split(":", 2)[2].startswith("sub-01/anat/sub-01_") for s in meta["Sources"])
        rest = {k: v for k, v in meta.items() if k not in ("ReusedFrom", "Sources")}
        assert "sub-01" not in json.dumps(rest), sidecar.name
    for tsv in anat.glob("*.tsv"):
        assert "sub-01" not in tsv.read_text()
    desc = json.loads((out / "dataset_description.json").read_text())
    assert set(desc["AnatomicalSources"]) == {"sub-02"}
    assert desc["AnatomicalSources"]["sub-02"]["T1w"].startswith("bids:raw:sub-02/")
    qc = json.loads((out / "sub-02/log/qc.json").read_text())
    assert qc["anat_wf.anat_reuse"]["ReusedFrom"]["Subject"] == "sub-01"
    log = json.loads((out / "sub-02/log/warnings.json").read_text())
    assert log["partial"] is False
    assert any(w["stage"] == "anat_reuse" for w in log["warnings"])


@pytest.mark.parametrize("run", ["anat_only", "no_pet"])
def test_anatomy_only_runs(runs, run):
    out = runs[run]
    missing = [f for f in ANAT_FILES if not (out / f).is_file()]
    assert not missing, missing
    assert not list(out.rglob("pet")), "a pet/ directory was written"
    log = json.loads((out / "sub-01/log/warnings.json").read_text())
    assert log["partial"] is False
    # The synthetic species range covers the phantom brain: no brain-extraction warning.
    assert not any(w["stage"] == "brain_extraction" for w in log["warnings"]), log["warnings"]
    reason = {"anat_only": ANAT_ONLY_FLAG, "no_pet": ANAT_ONLY_NO_PET}[run]
    assert {"stage": "inputs", "message": reason} in log["warnings"], log["warnings"]
    qc = json.loads((out / "sub-01/log/qc.json").read_text())
    assert {"anat_wf.anat_preproc_wf", "anat_wf.refmasks_wf"} <= set(qc)
    timings = json.loads((out / "sub-01/log/timings.json").read_text())
    assert "anat_wf.anat_preproc_wf" in timings["stages"]
    desc = json.loads((out / "dataset_description.json").read_text())
    assert set(desc["AnatomicalSources"]) == {"sub-01"}


def test_changed_species_layer_rebuilds_the_reference_masks(runs):
    """The anatomy is copied, the reference masks are rebuilt with this run's species
    layer (whitematter = tissue labels 2 and 3 instead of 2), and a warning says so."""
    import nibabel as nib

    out, fresh = runs["species"], runs["fresh"]
    work = runs["work_species"]
    assert not list(work.rglob("anat_preproc_wf")), "the anatomical workflow ran"
    assert list(work.rglob("refmasks_wf")), "the reference masks were not rebuilt"
    anat = out / "sub-01" / "anat"
    for f in ("desc-preproc_T1w.nii.gz", "dseg.nii.gz", "desc-brain_mask.nii.gz"):
        copy, source = anat / f"sub-01_{f}", fresh / f"sub-01/anat/sub-01_{f}"
        assert copy.read_bytes() == source.read_bytes(), f
    dseg = np.asanyarray(nib.load(anat / "sub-01_dseg.nii.gz").dataobj)
    wm = np.asanyarray(nib.load(anat / "sub-01_label-whitematter_desc-ref_mask.nii.gz").dataobj)
    old = np.asanyarray(
        nib.load(fresh / "sub-01/anat/sub-01_label-whitematter_desc-ref_mask.nii.gz").dataobj
    )
    np.testing.assert_array_equal(wm > 0, np.isin(dseg, [2, 3]))
    np.testing.assert_array_equal(old > 0, dseg == 2)
    meta = json.loads((anat / "sub-01_label-whitematter_desc-ref_mask.json").read_text())
    assert "ReusedFrom" not in meta  # built here, not copied
    t1w_meta = json.loads((anat / "sub-01_desc-preproc_T1w.json").read_text())
    assert t1w_meta["ReusedFrom"]["Subject"] == "sub-01"
    log = json.loads((out / "sub-01/log/warnings.json").read_text())
    assert log["partial"] is False
    (w,) = [w for w in log["warnings"] if w["stage"] == "species_layer"]
    assert "reference masks were rebuilt" in w["message"]
    qc = json.loads((out / "sub-01/log/qc.json").read_text())
    assert {"anat_wf.anat_reuse", "anat_wf.refmasks_wf"} <= set(qc)
