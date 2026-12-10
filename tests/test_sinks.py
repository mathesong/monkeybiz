"""Derivative sinks: predicted paths, entity order, Sources and ConfigFiles (no ANTs)."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.interfaces.bids import (
    DerivativesDataSink,
    SinkContext,
    add_sink,
    derivative_relpath,
    derivative_uri,
    sidecar_metadata,
)

T1W = "sub-01/ses-01/anat/sub-01_ses-01_T1w.nii.gz"
PET = "sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_pet.nii.gz"

# (source, extension, dismiss_entities, entities, expected path relative to the output)
CASES = [
    (T1W, ".nii.gz", ("session",), {"desc": "preproc", "seg": "CHARM2", "suffix": "dseg"},
     "sub-01/anat/sub-01_desc-preproc_seg-CHARM2_dseg.nii.gz"),
    (T1W, ".tsv", ("session",), {"desc": "preproc", "seg": "CHARM2", "suffix": "morph"},
     "sub-01/anat/sub-01_desc-preproc_seg-CHARM2_morph.tsv"),
    (T1W, ".nii.gz", (), {"space": "T1w", "seg": "CHARM2", "suffix": "dseg"},
     "sub-01/ses-01/anat/sub-01_ses-01_space-T1w_seg-CHARM2_dseg.nii.gz"),
    (T1W, ".nii.gz", ("session",), {"label": "wholegm", "desc": "ref", "suffix": "mask"},
     "sub-01/anat/sub-01_label-wholegm_desc-ref_mask.nii.gz"),
    (T1W, ".h5", ("session",), {"from": "T1w", "to": "NMT31Sym", "mode": "image",
                                "suffix": "xfm"},
     "sub-01/anat/sub-01_from-T1w_to-NMT31Sym_mode-image_xfm.h5"),
    (PET, ".tsv", (), {"desc": "preproc", "seg": "tissue", "suffix": "tacs"},
     "sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_desc-preproc_seg-tissue_tacs.tsv"),
    (PET, ".tsv", (), {"label": "wholegm", "desc": "preproc", "suffix": "tacs"},
     "sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_label-wholegm_desc-preproc_tacs.tsv"),
    (PET, ".nii.gz", (), {"desc": "preproc", "seg": "tissue", "suffix": "dseg"},
     "sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_desc-preproc_seg-tissue_dseg.nii.gz"),
    (PET, ".nii.gz", (), {"label": "wholegm", "desc": "ref", "suffix": "mask"},
     "sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_label-wholegm_desc-ref_mask.nii.gz"),
    (PET, ".nii.gz", (), {"desc": "brain", "suffix": "mask"},
     "sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_desc-brain_mask.nii.gz"),
    (PET, ".tsv", (), {"desc": "preproc", "seg": "tissue", "suffix": "coverage"},
     "sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_desc-preproc_seg-tissue_coverage.tsv"),
    (PET, ".tsv", (), {"label": "wholegm", "desc": "ref", "suffix": "coverage"},
     "sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_label-wholegm_desc-ref_coverage.tsv"),
    (PET, ".txt", (), {"from": "orig", "to": "petref", "mode": "image", "suffix": "xfm"},
     "sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_from-orig_to-petref_mode-image_xfm.txt"),
    (PET, ".txt", (), {"from": "ct", "to": "T1w", "mode": "image", "suffix": "xfm"},
     "sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_from-ct_to-T1w_mode-image_xfm.txt"),
    (PET, ".nii.gz", (), {"space": "T1w", "desc": "coreg", "suffix": "petref"},
     "sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_space-T1w_desc-coreg_petref.nii.gz"),
    (PET, ".nii.gz", (), {"desc": "tissue", "suffix": "dseg"},
     "sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_desc-tissue_dseg.nii.gz"),
    (PET, ".tsv", (), {"desc": "confounds", "suffix": "timeseries"},
     "sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_desc-confounds_timeseries.tsv"),
]  # fmt: skip


@pytest.fixture
def bids_files(tmp_path) -> Path:
    root = tmp_path / "bids"
    for rel in (T1W, PET):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"")
    return root


@pytest.mark.parametrize(("source", "ext", "dismiss", "entities", "expected"), CASES)
def test_predicted_path_equals_written_path(
    bids_files, tmp_path, source, ext, dismiss, entities, expected
):
    source_file = bids_files / source
    assert derivative_relpath(source_file, ext, dismiss, **entities) == expected

    in_file = tmp_path / f"in{ext}"
    if ext == ".nii.gz":
        nib.Nifti1Image(np.zeros((2, 2, 2), dtype=np.uint8), np.eye(4)).to_filename(in_file)
    else:
        in_file.write_text("x\n")
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    sink = DerivativesDataSink(
        base_directory=str(out),
        check_hdr=False,
        allowed_entities=tuple(k for k in ("seg",) if k in entities),
        dismiss_entities=list(dismiss),
        **entities,
    )
    sink.inputs.in_file = str(in_file)
    sink.inputs.source_file = str(source_file)
    written = Path(sink.run().outputs.out_file)
    assert written.relative_to(out).as_posix() == expected


def test_add_sink_writes_sources_and_config_files(bids_files, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    in_file = tmp_path / "desc-preproc_seg-x_tacs.tsv"
    in_file.write_text("frame_start\tframe_end\ta\n0\t1\t2\n")
    ctx = SinkContext(
        output_dir=out,
        dataset_links={"raw": bids_files},
        config_files=[{"layer": "species", "path": "/x.yaml", "sha256": "0" * 64}],
    )
    wf = pe.Workflow(name="wf", base_dir=str(tmp_path / "work"))
    src = pe.Node(niu.IdentityInterface(fields=["f"]), name="src")
    src.inputs.f = str(in_file)
    other = "bids::sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_desc-preproc_pet.nii.gz"
    ds = add_sink(
        wf,
        "ds_tacs",
        ctx,
        in_file=(src, "f"),
        source_file=bids_files / PET,
        ext=".tsv",
        sources=[bids_files / PET, other],
        meta={"Atlas": "CHARM", "AtlasLevel": 2},
        desc="preproc",
        seg="x",
        suffix="tacs",
    )
    assert derivative_uri(ds) == (
        "bids::sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_desc-preproc_seg-x_tacs.tsv"
    )
    wf.run()
    written = out / ds.derivative
    assert written.read_text() == in_file.read_text()
    sidecar = json.loads(written.with_suffix(".json").read_text())
    assert sidecar["Sources"] == [
        "bids:raw:sub-01/ses-01/pet/sub-01_ses-01_trc-18FSYNTH_pet.nii.gz",
        other,
    ]
    assert sidecar["ConfigFiles"] == ctx.config_files
    assert sidecar["Atlas"] == "CHARM" and sidecar["AtlasLevel"] == 2


def test_sidecar_metadata_drops_work_directory_sources(tmp_path):
    js = tmp_path / "x.json"
    js.write_text(json.dumps({"Sources": ["/work/a.nii.gz"], "Units": "kBq/mL"}))
    assert sidecar_metadata(str(js), {"SegmentationMethod": "atropos"}) == {
        "Units": "kBq/mL",
        "SegmentationMethod": "atropos",
    }
