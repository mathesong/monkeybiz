"""A donor study made from the synthetic phantom at a known scale and rotation.

``make_donor_study`` turns the synthetic dataset (``tests/make_synthetic.py``) into a
study folder with one subject whose head is the phantom's, scaled and rotated by a known
similarity, and monkeybiz anatomical derivatives that the surrogate donor pool admits
(``monkeybiz/utils/surrogate_pool.py``): a ``desc-preproc_T1w`` made from the raw T1w (its
sidecar's ``Sources`` and ``SourceT1wChecksum``), a ``desc-brain_mask`` (the truth brain,
labels 1 to 5), a ``desc-template_mask`` (the same image: the pool refuses anatomy
without one) and a ``dataset_description.json`` whose ``AnatomicalSources`` records the
subject's species. With ``with_ct`` the donor also has a raw CT and an identity CT-to-T1w
transform whose sidecar names that CT, which the CT-to-CT bridge reads: under the
session's ``pet/`` folder (``ct_transform="pet"``, as a PET run writes it) or under
``anat/`` (``"anat"``, as an anatomy-only run writes it).

Geometry. ``P`` is the synthetic truth PET-to-T1w map (rigid, ``pet_to_t1w_true``) and
``D`` a scale by ``scale`` about the head centre in T1w world (``P`` applied to the PET-world
head centre ``HEAD_CENTRE_RAS``) composed with a rotation of ``rotation_deg`` about the
left-right axis through the same point. The donor T1w keeps the synthetic T1w's voxels
under the affine ``D @ A_t1w`` and the donor CT the synthetic CT's voxels under
``D @ P @ A_ct``, so the donor CT and the donor T1w share one world and the donor's
CT-to-T1w transform is the identity. A target CT world point ``x`` (the synthetic PET and
CT world) sits at ``D @ P @ x`` in the donor T1w world: that is the true bridge.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np

from monkeybiz import __version__
from monkeybiz.conf import load_config
from monkeybiz.transforms.convert import matrix_to_itk_affine, transform_points
from monkeybiz.utils.checksum import image_content_sha256
from tests.make_synthetic import (
    CT_FOURTH_ZOOM,
    HEAD_CENTRE_RAS,
    TRACER_LABEL,
    SyntheticTruth,
    _rot,
    _save_nifti,
)

#: The truth labels of the brain (tests/make_synthetic.py COMPARTMENTS: csf, gm, wm,
#: striatum, tiny).
BRAIN_LABELS = (1, 2, 3, 4, 5)
SPECIES = "cynomolgus"


def donor_similarity(truth: SyntheticTruth, scale: float, rotation_deg: float) -> np.ndarray:
    """``D``: scale and rotate about the head centre in T1w world (module docstring)."""
    centre = transform_points(truth.pet_to_t1w_true, HEAD_CENTRE_RAS)
    D = np.eye(4)
    D[:3, :3] = scale * _rot("x", rotation_deg)
    D[:3, 3] = centre - D[:3, :3] @ centre
    return D


def make_donor_study(
    synthetic_bids: Path,
    root: Path,
    *,
    label: str,
    scale: float,
    rotation_deg: float,
    with_ct: bool,
    ct_transform: str = "pet",
) -> tuple[Path, np.ndarray]:
    """Write a one-subject donor study made from the synthetic phantom.

    Args:
        synthetic_bids: The synthetic dataset (``make_synthetic``), read only.
        root: The study folder to create.
        label: The donor's subject label (without ``sub-``).
        scale: The donor head's size over the phantom's (1.08: 8 % larger).
        rotation_deg: The rotation about the left-right axis, degrees.
        with_ct: Also write a raw CT and the identity CT-to-T1w transform.
        ct_transform: Where that transform goes: ``"pet"`` (the session's PET folder)
            or ``"anat"`` (the subject's anatomical folder).

    Returns:
        ``(root, D @ P)``: the study folder and the true RAS point map from target CT
        world to donor T1w world.
    """
    root = Path(root)
    truth = SyntheticTruth.from_json(synthetic_bids / "truth.json")
    P = truth.pet_to_t1w_true
    D = donor_similarity(truth, scale, rotation_deg)
    sub = f"sub-{label}"

    t1w_src = nib.load(synthetic_bids / truth.files["t1w"])
    labels = np.asanyarray(nib.load(synthetic_bids / truth.files["t1w_dseg"]).dataobj)
    t1w_affine = D @ t1w_src.affine
    raw_rel = f"{sub}/ses-01/anat/{sub}_ses-01_T1w.nii.gz"
    raw_t1w = root / raw_rel
    _save_nifti(np.asanyarray(t1w_src.dataobj), t1w_affine, raw_t1w)
    checksum = image_content_sha256(raw_t1w)
    (root / "dataset_description.json").write_text(json.dumps(
        {"Name": f"synthetic donor {sub}", "BIDSVersion": "1.10.0", "DatasetType": "raw"}))
    (root / "participants.tsv").write_text(
        f"participant_id\tspecies\n{sub}\tmacaca fascicularis\n")

    deriv = root / "derivatives" / "monkeybiz"
    anat = deriv / sub / "anat"
    anat.mkdir(parents=True)
    preproc = anat / f"{sub}_desc-preproc_T1w.nii.gz"
    shutil.copy(raw_t1w, preproc)
    preproc.with_name(f"{sub}_desc-preproc_T1w.json").write_text(json.dumps(
        {"Sources": [f"bids:raw:{raw_rel}"], "SourceT1wChecksum": checksum}))
    brain = np.isin(labels, BRAIN_LABELS).astype(np.uint8)
    for desc in ("brain", "template"):
        mask = anat / f"{sub}_desc-{desc}_mask.nii.gz"
        _save_nifti(brain, t1w_affine, mask)
        mask.with_name(f"{sub}_desc-{desc}_mask.json").write_text(json.dumps(
            {"Sources": [f"bids::{sub}/anat/{preproc.name}"]}))

    if with_ct:
        ct_src = nib.load(synthetic_bids / truth.files["ct"])
        ct_rel = f"{sub}/ses-01/ct/{sub}_ses-01_ct.nii.gz"
        _save_nifti(np.asanyarray(ct_src.dataobj), D @ P @ ct_src.affine, root / ct_rel,
                    fourth_zoom=CT_FOURTH_ZOOM)
        (root / ct_rel).with_name(f"{sub}_ses-01_ct.json").write_text(
            json.dumps({"Modality": "CT", "Units": "HU"}))
        if ct_transform == "anat":
            xfm = anat / f"{sub}_from-ct_to-T1w_mode-image_xfm.txt"
            sources = [f"bids:raw:{ct_rel}", f"bids::{sub}/anat/{preproc.name}"]
        else:
            pet = deriv / sub / "ses-01" / "pet"
            pet.mkdir(parents=True)
            xfm = pet / f"{sub}_ses-01_trc-{TRACER_LABEL}_from-ct_to-T1w_mode-image_xfm.txt"
            sources = [f"bids:raw:{ct_rel}"]
        matrix_to_itk_affine(np.eye(4), xfm)
        xfm.with_suffix(".json").write_text(json.dumps({"Sources": sources}))

    cfg = load_config(SPECIES)
    tpl = cfg.species.template
    (deriv / "dataset_description.json").write_text(json.dumps(
        {
            "Name": "monkeybiz",
            "BIDSVersion": "1.4.0",
            "DatasetType": "derivative",
            "GeneratedBy": [{"Name": "monkeybiz", "Version": __version__}],
            "DatasetLinks": {"raw": str(root)},
            "Species": cfg.species.species_latin,
            "Template": {"id": tpl.id, "revision": tpl.revision},
            "ConfigFiles": [f.to_dict() for f in cfg.config_files],
            "AnatomicalSources": {sub: {"Species": cfg.species.species_latin}},
        }
    ))
    return root, D @ P
