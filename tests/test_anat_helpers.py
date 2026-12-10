"""Pure-Python helpers of the anatomical workflows (no ANTs)."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from monkeybiz.conf import load_config
from monkeybiz.workflows.anat.segmentation import (
    build_tissue_priors,
    tissue_classes,
    tissue_labels,
    vessels_label,
)

CFG = load_config("cynomolgus")


def _dseg():
    dseg = np.zeros((20, 20, 20), dtype=np.uint8)
    dseg[4:16, 4:16, 4:16] = 1  # CSF
    dseg[5:15, 5:15, 5:15] = 2  # cortical GM
    dseg[8:12, 8:12, 8:12] = 4  # WM
    dseg[6, 6, 6] = 3  # subcortical GM
    dseg[14, 14, 5] = 5  # vessel
    return dseg


def test_priors_binarise_without_smoothing():
    dseg = _dseg()
    mask = dseg > 0
    priors = build_tissue_priors(dseg, mask, [[2, 3], [4], [1, 5]], 0.0, (1.0, 1.0, 1.0))
    assert priors.shape == (20, 20, 20, 3) and priors.dtype == np.float32
    assert np.array_equal(priors[..., 0] == 1, np.isin(dseg, [2, 3]))
    assert np.array_equal(priors[..., 1] == 1, dseg == 4)
    assert np.array_equal(priors[..., 2] == 1, np.isin(dseg, [1, 5]))


def test_priors_smoothed_sum_to_one_inside_mask_and_zero_outside():
    dseg = np.zeros((40, 40, 40), dtype=np.uint8)
    dseg[:20, :20, :20] = _dseg()
    mask = np.zeros(dseg.shape, dtype=bool)
    mask[3:17, 3:17, 3:17] = True  # includes a background shell reached by smoothing
    mask[39, 39, 39] = True  # an isolated mask voxel no class reaches
    priors = build_tissue_priors(dseg, mask, [[2, 3], [4], [1, 5]], 1.0, (0.5, 0.5, 0.5))
    np.testing.assert_allclose(priors[mask].sum(axis=-1), 1.0, rtol=1e-5)
    assert np.all(priors[~mask] == 0)
    np.testing.assert_allclose(priors[39, 39, 39], 1 / 3)
    # Smoothing softens the WM core boundary but the core stays mostly WM.
    assert 0.5 < priors[9, 9, 9, 1] < 1.0
    assert 0 < priors[7, 9, 9, 1] < 0.5


def test_tissue_classes_follow_the_lut():
    assert tissue_classes(CFG) == [(1, "GM"), (2, "WM"), (3, "CSF")]  # the Atropos classes
    assert tissue_labels(CFG) == [(1, "GM"), (2, "WM"), (3, "CSF"), (4, "vessels")]
    assert vessels_label(CFG) == 4


def test_select_segmentation_vessels_stay_a_partition(tmp_path, monkeypatch):
    """Template vessel voxels inside the brain mask become label 4 of either method's
    dseg, removed from the class they had; the GM fraction leaves them out entirely."""
    from monkeybiz.workflows.anat.segmentation import select_segmentation

    monkeypatch.chdir(tmp_path)
    shape = (10, 10, 10)
    mask = np.zeros(shape, dtype=np.uint8)
    mask[:, :, :5] = 1
    priors = []
    for i, name in enumerate(["GM", "WM", "CSF"]):
        p = np.zeros(shape, dtype=np.float32)
        p[..., :5] = 0.2
        p[i * 3 : i * 3 + 3, :, :5] = 0.6  # rows 0-2 GM, 3-5 WM, 6-8 CSF, row 9 tie -> GM
        priors.append(_write(tmp_path / f"p{name}.nii.gz", p))
    mask_file = _write(tmp_path / "mask.nii.gz", mask)
    template = np.full(shape, 4, dtype=np.int16)  # template WM ...
    template[0:2, :, :] = 5  # ... with vessels over two GM rows, inside and outside the mask
    template_file = _write(tmp_path / "template.nii.gz", template)
    names = ["GM", "WM", "CSF"]
    vessels = {"vessel_dseg": template_file, "vessel_values": [5], "vessel_label": 4}

    for atropos, error, use in ((None, "skipped", False), ("atropos", None, True)):
        atropos_file = None
        if atropos:  # an Atropos result equal to the prior argmax
            labels = np.zeros(shape, dtype=np.uint8)
            for row, label in zip(range(10), [1, 1, 1, 2, 2, 2, 3, 3, 3, 1], strict=True):
                labels[row, :, :5] = label
            atropos_file = _write(tmp_path / "atropos.nii.gz", labels)
        dseg, probseg, qc_json, _ = select_segmentation(
            atropos_file, priors if atropos else [], error, use, priors, mask_file, names,
            [0.1, 0.9], **vessels)  # fmt: skip
        qc = json.loads(open(qc_json).read())
        assert qc["segmentation_method"] == ("atropos" if atropos else "template-prior")
        out = np.asanyarray(nib.load(dseg).dataobj)
        assert np.all(out[0:2, :, :5] == 4)  # vessels, inside the mask only
        assert np.all(out[mask == 0] == 0)
        assert set(np.unique(out[mask > 0])) == {1, 2, 3, 4}  # one label per brain voxel
        # GM rows 2 and 9 (rows 0-1 are vessels now) over the 8 non-vessel rows
        assert qc["gm_fraction"] == pytest.approx(2 / 8)
        assert qc["vessels_mm3"] == pytest.approx(2 * 10 * 5)
        assert len(probseg) == 3  # the Atropos classes only
    assert dseg != atropos_file  # the Atropos labels are rewritten with the vessels


def _write(path, data, zoom=1.0):
    nib.Nifti1Image(data, np.diag([zoom, zoom, zoom, 1.0])).to_filename(path)
    return str(path)


def test_template_mask_margin(tmp_path, monkeypatch):
    from monkeybiz.workflows.anat.brainmask import check_brain_volume

    monkeypatch.chdir(tmp_path)
    brain = np.zeros((40, 40, 40), dtype=np.uint8)
    brain[:30, :30, :30] = 1  # 27 mL, inside the range
    template = np.zeros((50, 50, 50), dtype=np.uint8)
    template.flat[:90200] = 1  # 90.2 mL, 0.2 mL over the limit
    paths = (_write(tmp_path / "b.nii.gz", brain), _write(tmp_path / "t.nii.gz", template))
    qc_json, warnings_json = check_brain_volume(
        paths[0], [45, 90], template_mask=paths[1], template_mask_margin_frac=0.1)
    qc = json.loads(open(qc_json).read())
    assert qc["template_mask_within_range"] is True
    assert qc["brain_extraction_failed"] is False
    assert qc["template_mask_ml_range"] == pytest.approx([40.5, 99.0])
    assert qc["brain_volume_ml_range"] == [45, 90]
    assert not any("template brain mask" in w["message"]
                   for w in json.loads(open(warnings_json).read()))
    qc_json, warnings_json = check_brain_volume(paths[0], [45, 90], template_mask=paths[1])
    qc = json.loads(open(qc_json).read())
    assert qc["template_mask_within_range"] is False
    assert qc["brain_extraction_failed"] is True
    assert any("template brain mask" in w["message"]
               for w in json.loads(open(warnings_json).read()))


def test_brain_volume_warning(tmp_path, monkeypatch):
    from monkeybiz.workflows.anat.brainmask import check_brain_volume

    monkeypatch.chdir(tmp_path)
    mask = np.zeros((40, 40, 40), dtype=np.uint8)
    mask[:30, :30, :30] = 1  # 27000 voxels of 1 mm3 = 27 mL
    qc_json, warnings_json = check_brain_volume(_write(tmp_path / "m.nii.gz", mask), [45, 100])
    qc = json.loads(open(qc_json).read())
    assert qc["brain_volume_ml"] == pytest.approx(27.0)
    assert qc["within_range"] is False
    warnings = json.loads(open(warnings_json).read())
    assert [w["stage"] for w in warnings] == ["brain_extraction"]
    _, warnings_json = check_brain_volume(_write(tmp_path / "m.nii.gz", mask), [20, 30])
    assert json.loads(open(warnings_json).read()) == []


def test_brain_volume_qc_records_the_pose_search(tmp_path, monkeypatch):
    """The antsAI search result, its searched range and boundary flag, and the quick
    registration's rotation are recorded; a search on its boundary is a warning."""
    from scipy.io import savemat

    from monkeybiz.reports.core import warning_tier
    from monkeybiz.transforms.convert import matrix_to_itk_affine
    from monkeybiz.workflows.anat.brainmask import (
        SEARCH_ROTATION_ADVISORY,
        SEARCH_TRANSLATION_WARNING,
        check_brain_volume,
        search_settings,
    )

    monkeypatch.chdir(tmp_path)
    mask = np.zeros((40, 40, 40), dtype=np.uint8)
    mask[5:35, 5:35, 5:35] = 1
    image = _write(tmp_path / "img.nii.gz", mask.astype(np.float32))
    search = search_settings(CFG.species.normalisation.brain_extraction.initialisation)

    def run(angles_deg, affine_deg, translation=(0.0, 0.0, 0.0)):
        savemat("ai.mat", {"Euler3DTransform_double_3_3": np.r_[np.radians(angles_deg),
                                                               translation][:, None],
                           "fixed": np.zeros((4, 1))})  # fmt: skip
        a = np.radians(affine_deg)
        affine = np.eye(4)
        affine[1:3, 1:3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        affine[:3, :3] *= 1.1  # the affine's scaling does not count as rotation
        matrix_to_itk_affine(affine, "affine.txt")
        qc_json, warnings_json = check_brain_volume(
            _write(tmp_path / "m.nii.gz", mask), [20, 30], "ai.mat", image, image, search,
            "affine.txt",
        )  # fmt: skip
        return json.loads(open(qc_json).read()), json.loads(open(warnings_json).read())

    qc, warnings = run([10.0, 0.0, 0.0], 12.0)
    found = qc["initialisation_search"]
    assert found["rotation_xyz_deg"] == pytest.approx([10.0, 0.0, 0.0])
    assert found["on_boundary"] is False and warnings == []
    assert found["searched_rotation_deg"] == pytest.approx(18.0)
    assert found["searched_translation_mm"] == [0.0, 20.0, 20.0]
    assert qc["quick_registration_rotation_deg"] == pytest.approx(12.0)
    # a head pose beyond the searched arc but within one step, and correct
    qc, warnings = run([-26.8, 0.0, 0.0], 28.4)
    assert qc["initialisation_search"]["on_boundary"] is False and warnings == []
    qc, warnings = run([-40.0, 0.0, 0.0], 41.0)
    found = qc["initialisation_search"]
    assert found["on_boundary"] is True  # kept: the PET coregistration warns on it
    assert found["rotation_boundary"] and found["translation_boundary"] == []
    # beyond the rotation grid only: an advisory, not a counted warning
    (w,) = warnings
    assert w["stage"] == "brain_extraction"
    assert w["message"].startswith(SEARCH_ROTATION_ADVISORY)
    assert "rotation about x -40.0 deg, beyond +-33" in w["message"]
    assert warning_tier(w["stage"], w["message"]) == "advisory"
    # a translation beyond the grid (z range 20 mm plus one 10 mm step): a counted warning
    qc, warnings = run([0.0, 0.0, 0.0], 0.0, translation=[0.0, 0.0, 40.0])
    found = qc["initialisation_search"]
    assert found["rotation_boundary"] == [] and found["translation_boundary"]
    (w,) = warnings
    assert w["message"].startswith(SEARCH_TRANSLATION_WARNING)
    assert "translation along z 40.0 mm" in w["message"]
    assert warning_tier(w["stage"], w["message"]) == "warning"
    assert found["start_to_result_mm"] == pytest.approx(
        float(np.linalg.norm(found["translation_offset_mm"])))
    assert found["start_to_result_mm"] == pytest.approx(40.0)


def _mask_ml(path, ml: float):
    """Write a binary mask of ``ml`` mL on a 2 mm grid (125 voxels per mL)."""
    mask = np.zeros((40, 40, 40), dtype=np.uint8)
    mask.reshape(-1)[: int(round(ml * 125))] = 1
    nib.Nifti1Image(mask, np.diag([2.0, 2.0, 2.0, 1.0])).to_filename(path)
    return str(path)


def _euler_mat(path, translation=(0.0, 0.0, 0.0)):
    """An antsAI result (ITK Euler3DTransform, binary .mat): no rotation, ``translation``."""
    from scipy.io import savemat

    savemat(str(path), {"Euler3DTransform_double_3_3": np.r_[0.0, 0.0, 0.0, translation][:, None],
                        "fixed": np.zeros((4, 1))})  # fmt: skip
    return str(path)


def test_retry_reasons_and_pick_start():
    from monkeybiz.workflows.anat.brainmask import pick_start, retry_reasons

    assert retry_reasons(1.7, [45, 100], {"translation_boundary": []})
    assert retry_reasons(70, [45, 100], {"translation_boundary": ["translation along y 40.0 mm"]})
    assert retry_reasons(70, [45, 100], {"translation_boundary": []}) == []
    # the lowest full-domain MI wins
    scored = [{"template_mask_ml": 1.7, "full_domain_mi": -0.06},
              {"template_mask_ml": 72, "full_domain_mi": -0.45},
              {"template_mask_ml": 60, "full_domain_mi": -0.62}]  # fmt: skip
    assert pick_start(scored, [45, 100], template_mask_margin_frac=0.0) == 2
    # above the range the volume does not rank: the lowest MI above the range wins over
    # a start inside it (a correct pose can give a mask above the range, while an
    # in-range start may be a runaway pose)
    out_of_range = [{"template_mask_ml": 106.9, "full_domain_mi": -0.457},
                    {"template_mask_ml": 86.8, "full_domain_mi": -0.247},
                    {"template_mask_ml": 106.8, "full_domain_mi": -0.469}]  # fmt: skip
    assert pick_start(out_of_range, [45, 100], template_mask_margin_frac=0.0) == 2
    # a start above the range beats one below it, whatever their MI
    none_in = [{"template_mask_ml": 1.7, "full_domain_mi": -0.06},
               {"template_mask_ml": 30, "full_domain_mi": -0.70},
               {"template_mask_ml": 120, "full_domain_mi": -0.45}]  # fmt: skip
    assert pick_start(none_in, [45, 100], template_mask_margin_frac=0.0) == 2
    # every start below the range: the lowest MI of all
    assert pick_start(none_in[:2], [45, 100], template_mask_margin_frac=0.0) == 1
    # a candidate without a score is not compared with the scored ones
    partly = [{"template_mask_ml": 1.7, "full_domain_mi": -0.06},
              {"template_mask_ml": 72, "full_domain_mi": None}]  # fmt: skip
    assert pick_start(partly, [45, 100], template_mask_margin_frac=0.0) == 0
    # a tie keeps the earlier start, whatever the volume inside the range
    tie = [{"template_mask_ml": 1.7, "full_domain_mi": -0.4},
           {"template_mask_ml": 50, "full_domain_mi": -0.5},
           {"template_mask_ml": 70, "full_domain_mi": -0.5}]  # fmt: skip
    assert pick_start(tie, [45, 100], template_mask_margin_frac=0.0) == 1
    # no scores (the similarity call failed everywhere): the volume nearest the middle
    candidates = [{"template_mask_ml": 1.7}, {"template_mask_ml": 80}, {"template_mask_ml": 70}]
    assert pick_start(candidates, [45, 100], template_mask_margin_frac=0.0) == 2
    # a tie keeps the earlier start (70 and 75 are both 2.5 mL from the middle, 72.5)
    tie = [{"template_mask_ml": 1.7}, {"template_mask_ml": 75}, {"template_mask_ml": 70}]
    assert pick_start(tie, [45, 100], template_mask_margin_frac=0.0) == 1
    # a failed candidate is never chosen, even with the best score
    failed = [{"template_mask_ml": 1.7, "full_domain_mi": -0.1},
              {"template_mask_ml": 70, "full_domain_mi": -0.9, "error": "boom"}]  # fmt: skip
    assert pick_start(failed, [45, 100], template_mask_margin_frac=0.0) == 0


def test_retry_reason_and_pick_start_for_an_over_scaled_registration():
    """A quick registration scaling the template outside ``scale_range`` is a retry reason
    (a correct pose whose masked registration over-scaled, the full-run evidence of the
    development record), and a start whose scale is out of range is kept only when every
    scored start is."""
    from monkeybiz.workflows.anat.brainmask import pick_start, retry_reasons

    found = {"translation_boundary": []}
    reasons = retry_reasons(70, [45, 90], found, scales=[1.0, 1.14, 1.0], scale_range=[0.8, 1.05])
    assert reasons == ["the quick registration's largest scale factor is 1.140, outside the "
                       "range [0.8, 1.05]"]  # fmt: skip
    # a factor below the range names the smallest
    reasons = retry_reasons(70, [45, 90], found, scales=[0.95, 0.9, 0.7], scale_range=[0.8, 1.05])
    assert reasons == ["the quick registration's smallest scale factor is 0.700, outside the "
                       "range [0.8, 1.05]"]  # fmt: skip
    assert retry_reasons(70, [45, 90], found, scales=[1.0, 1.04, 0.85],
                         scale_range=[0.8, 1.05]) == []  # fmt: skip
    assert retry_reasons(70, [45, 90], found, scales=None, scale_range=[0.8, 1.05]) == []
    assert retry_reasons(70, [45, 90], found, scales=[1.0, 1.14, 1.0]) == []
    # with the volume: both reasons, the volume first
    reasons = retry_reasons(94.4, [45, 90], found, scales=[1.272, 0.9, 0.9],
                            scale_range=[0.8, 1.05])  # fmt: skip
    assert len(reasons) == 2 and "94.4 mL" in reasons[0] and "1.272" in reasons[1]

    def cand(ml, mi, ok="absent"):
        return {"template_mask_ml": ml, "full_domain_mi": mi} | (
            {} if ok == "absent" else {"scale_within_range": ok})

    # an over-scaled start with the best MI loses to an in-range start with a worse MI
    over = [cand(94.4, -0.47, False), cand(149.1, -0.25, True), cand(73.8, -0.46, True)]
    assert pick_start(over, [45, 90], template_mask_margin_frac=0.0) == 2
    # every scored start over-scaled: the lowest MI of all
    both_over = [cand(94.4, -0.47, False), cand(99.0, -0.52, False)]
    assert pick_start(both_over, [45, 90], template_mask_margin_frac=0.0) == 1
    # a start without the key (or with None: no affine to measure) counts as in range
    unknown = [cand(94.4, -0.60, False), cand(70.0, -0.45), cand(71.0, -0.50, None)]
    assert pick_start(unknown, [45, 90], template_mask_margin_frac=0.0) == 2
    # an in-range start that failed is never kept
    failed = [{"template_mask_ml": 94.4, "full_domain_mi": -0.47, "scale_within_range": False},
              {"template_mask_ml": 70.0, "full_domain_mi": -0.50, "scale_within_range": True,
               "error": "boom"}]  # fmt: skip
    assert pick_start(failed, [45, 90], template_mask_margin_frac=0.0) == 0


def _retry_inputs(tmp_path, primary_ml):
    """The primary outputs of the quick registration and the search, for
    ``retry_quick_registration``: a 2 mm head image the retries crop (centre-of-mass mode,
    so no head mask is needed)."""
    head = np.zeros((40, 40, 40), dtype=np.float32)
    head[8:32, 8:32, 8:32] = 100.0
    image = tmp_path / "t1w_lowres.nii.gz"
    nib.Nifti1Image(head, np.diag([2.0, 2.0, 2.0, 1.0])).to_filename(image)
    from monkeybiz.workflows.anat.brainmask import search_interface_kwargs

    search = search_settings_of_cfg()
    init = CFG.species.normalisation.brain_extraction.initialisation
    return dict(
        template_mask=_mask_ml(tmp_path / "primary_mask.nii.gz", primary_ml),
        forward_transforms=["primary_affine.mat", "primary_warp.nii.gz"],
        reverse_transforms=["primary_affine.mat", "primary_inverse.nii.gz"],
        reverse_invert_flags=[True, False],
        search_xfm=_euler_mat(tmp_path / "primary_ai.mat"),
        search_image=str(image),
        search_start={"start": "centre of mass", "mode": "centre_of_mass"},
        search_fixed=str(image), posed_moving=str(image), start_xfms=[],
        n4_t1w=str(image), template_brain_mask=str(image), volume_range_ml=[45, 100],
        search=search, ai_kwargs=search_interface_kwargs(CFG, init), registration_kwargs={},
        retry_offsets_mm=[list(o) for o in CFG.species.normalisation.brain_extraction
                          .initialisation.retry_offsets_mm],
        mode="centre_of_mass", head_cap_depth_mm=50.0, crop_radius_mm=50.0,
    )  # fmt: skip


def search_settings_of_cfg() -> dict:
    from monkeybiz.workflows.anat.brainmask import search_settings

    return search_settings(CFG.species.normalisation.brain_extraction.initialisation)


def test_retry_runs_only_when_needed(tmp_path, monkeypatch):
    """No retry when the warped template mask is in range and the search did not end on
    its translation boundary; otherwise every offset is tried and the start with the
    lowest full-domain MI is kept (the volume nearest the middle of the range only when no
    start has a score); a failing start is recorded."""
    from monkeybiz.workflows.anat import brainmask as bm
    from monkeybiz.workflows.anat import posescore

    monkeypatch.chdir(tmp_path)
    calls = []
    volumes = iter([])  # (mL, full-domain MI) per retry; mL None: the ANTs call fails
    first_mi = {"value": -0.06}

    def fake(search_fixed, search_image, start_xfms, n4_t1w, template_brain_mask, ai_kwargs,
             registration_kwargs, workdir, posed_moving=None, fixed_masks=None,
             scale_range=None, initial_affine=None, masked_fixed_mask=None):  # fmt: skip
        calls.append((search_image, workdir, posed_moving, fixed_masks, scale_range))
        ml, mi, *scale_ok = next(volumes)  # scale_ok: the start's scale_within_range
        if ml is None:
            raise RuntimeError("antsRegistration failed")
        return {"search_xfm": _euler_mat(Path(workdir) / "ai.mat"),
                "forward_transforms": [f"{workdir}/affine.mat", f"{workdir}/warp.nii.gz"],
                "reverse_transforms": [f"{workdir}/affine.mat", f"{workdir}/inverse.nii.gz"],
                "reverse_invert_flags": [True, False],
                "template_mask": _mask_ml(Path(workdir) / "mask.nii.gz", ml),
                "full_domain_mi": mi, "scale_factors": None,
                "scale_within_range": scale_ok[0] if scale_ok else None}  # fmt: skip

    def score(fixed, moving, transforms, workdir, out_name="scored.nii.gz", *, mi_bins):
        assert mi_bins == CFG.species.normalisation.registration.mi_bins
        return first_mi["value"]  # the first start's pose (the retries' come from fake)

    monkeypatch.setattr(bm, "_run_candidate", fake)
    monkeypatch.setattr(posescore, "full_domain_similarity", score)
    # in range, not on the boundary: no retry, the primary outputs unchanged
    inputs = _retry_inputs(tmp_path, 70.0)
    out = bm.retry_quick_registration(**inputs)
    assert calls == []
    assert list(out[:6]) == [inputs[k] for k in ("template_mask", "forward_transforms",
                                                 "reverse_transforms", "reverse_invert_flags",
                                                 "search_xfm", "search_image")]  # fmt: skip
    retry = out[6]["retry"]
    assert retry == {"reasons": [], "candidates": [], "chosen": 0, "retry_won": False,
                     "full_domain_mi": -0.06, "masked_mi": None, "head_brain_dice": None,
                     "head_brain_dice_kept": None, "min_head_brain_dice": None}  # fmt: skip

    # a 1 mL warped mask: the five default offsets are tried; the 72 mL start has the
    # lowest full-domain MI and wins (not the volume nearest the middle, 70 mL)
    volumes = iter([(30.0, -0.10), (72.0, -0.55), (120.0, -0.12), (70.0, -0.48), (50.0, -0.20)])
    inputs = _retry_inputs(tmp_path, 1.0) | {"fixed_masks": ["fixed_mask.nii.gz"] * 3}
    out = bm.retry_quick_registration(**inputs)
    assert len(calls) == 5
    assert all(c[2] == inputs["posed_moving"] for c in calls)  # scored on the whole image
    # every retry registers with the first start's fixed masks
    assert all(c[3] == ["fixed_mask.nii.gz"] * 3 for c in calls)
    record = out[6]
    retry = record["retry"]
    assert retry["reasons"] and len(retry["candidates"]) == 6
    assert [c["template_mask_ml"] for c in retry["candidates"]] == pytest.approx(
        [1.0, 30.0, 72.0, 120.0, 70.0, 50.0])
    assert [c["full_domain_mi"] for c in retry["candidates"]] == pytest.approx(
        [-0.06, -0.10, -0.55, -0.12, -0.48, -0.20])
    assert retry["candidates"][0]["offset_mm"] == [0.0, 0.0, 0.0]
    assert retry["chosen"] == 2 and retry["retry_won"] is True
    assert all(c["error"] is None for c in retry["candidates"])
    assert out[0].endswith("retry2/mask.nii.gz")
    assert out[1][0].endswith("retry2/affine.mat")
    assert out[5].endswith("retry2/search.nii.gz") and out[5] == calls[1][0]
    assert record["offset_mm"] == retry["candidates"][2]["offset_mm"] == [0.0, -25.0, 0.0]
    assert record["start"] == "centre of mass"  # the pose keys are kept

    # reasons but no retry offsets: recorded, nothing run
    calls.clear()
    out = bm.retry_quick_registration(**{**_retry_inputs(tmp_path, 1.0), "retry_offsets_mm": []})
    assert calls == []
    retry = out[6]["retry"]
    assert retry["reasons"] and retry["candidates"] == [] and retry["chosen"] == 0
    assert retry["retry_won"] is False and out[0].endswith("primary_mask.nii.gz")

    # a start whose ANTs call fails is recorded with its error and never chosen
    volumes = iter([(None, None), (40.0, -0.3), (30.0, -0.2), (20.0, -0.1)])
    out = bm.retry_quick_registration(**_retry_inputs(tmp_path, 1.0))
    retry = out[6]["retry"]
    assert "antsRegistration failed" in retry["candidates"][1]["error"]
    assert retry["candidates"][1]["template_mask_ml"] is None
    assert retry["chosen"] == 2

    # no score anywhere (the similarity calls failed): the volume rule decides
    first_mi["value"] = None
    volumes = iter([(30.0, None), (60.0, None), (72.0, None), (120.0, None)])
    out = bm.retry_quick_registration(**_retry_inputs(tmp_path, 1.0))
    retry = out[6]["retry"]
    assert retry["full_domain_mi"] is None and retry["chosen"] == 3

    # a first start in the volume range whose affine over-scales the template (1.14 along
    # one axis, a real ITK file): retried, the over-scaled retry with the best MI passed
    # over for the in-range one
    from monkeybiz.transforms.convert import matrix_to_itk_affine

    first_mi["value"] = -0.47
    affine = tmp_path / "over_affine.txt"
    matrix_to_itk_affine(np.diag([1.0, 1.0, 1.14, 1.0]), affine)
    calls.clear()
    volumes = iter([(70.0, -0.50, False), (72.0, -0.46, True), (120.0, -0.12, True),
                    (71.0, -0.30, True), (80.0, -0.20, True)])  # fmt: skip
    inputs = _retry_inputs(tmp_path, 70.0) | {
        "forward_transforms": [str(affine), "primary_warp.nii.gz"],
        "scale_range": [0.8, 1.05]}  # fmt: skip
    out = bm.retry_quick_registration(**inputs)
    assert all(c[4] == [0.8, 1.05] for c in calls) and len(calls) == 5
    retry = out[6]["retry"]
    assert retry["reasons"] == ["the quick registration's largest scale factor is 1.140, "
                                "outside the range [0.8, 1.05]"]  # fmt: skip
    first = retry["candidates"][0]
    assert first["scale_factors"] == pytest.approx([1.14, 1.0, 1.0])
    assert first["scale_within_range"] is False
    assert [c["scale_within_range"] for c in retry["candidates"]] == [False, False, True,
                                                                      True, True, True]
    assert retry["chosen"] == 2 and retry["retry_won"] is True
    # without scale_range (or an affine that cannot be read) no scale reason, as before
    calls.clear()
    out = bm.retry_quick_registration(**{**inputs, "scale_range": None})
    assert calls == [] and out[6]["retry"]["reasons"] == []


def test_retry_adds_the_plain_header_start_after_an_orientation_pose(tmp_path, monkeypatch):
    """When the search started from the orientation check's pose (``start_xfms`` not
    empty) and the retry fires, the plain header start (the head-cap crop of the un-posed
    low-resolution T1w, no pose transform) runs first among the retries, before the crop
    offsets; every candidate records its start, the record is JSON-safe, and when the
    plain header start is kept the node's outputs are its own, registered without the
    pose. Header mode (``start_xfms`` empty) gets no new candidate."""
    from monkeybiz.transforms.convert import matrix_to_itk_affine, ras_to_lps
    from monkeybiz.workflows.anat import brainmask as bm
    from monkeybiz.workflows.anat import posescore
    from monkeybiz.workflows.anat.headcap import head_cap_centre
    from monkeybiz.workflows.pet.coreg import centre_of_mass_ras

    monkeypatch.chdir(tmp_path)
    calls = []
    results = iter([])  # (mL, full-domain MI, scale_within_range) per retry

    def fake(search_fixed, search_image, start_xfms, n4_t1w, template_brain_mask, ai_kwargs,
             registration_kwargs, workdir, posed_moving=None, fixed_masks=None,
             scale_range=None, initial_affine=None, masked_fixed_mask=None):  # fmt: skip
        calls.append({"search_image": search_image, "start_xfms": list(start_xfms),
                      "workdir": workdir, "posed_moving": posed_moving})  # fmt: skip
        ml, mi, scale_ok = next(results)
        return {"search_xfm": _euler_mat(Path(workdir) / "ai.mat"),
                "forward_transforms": [f"{workdir}/affine.mat", f"{workdir}/warp.nii.gz"],
                "reverse_transforms": [f"{workdir}/affine.mat", f"{workdir}/inverse.nii.gz"],
                "reverse_invert_flags": [True, False],
                "template_mask": _mask_ml(Path(workdir) / "mask.nii.gz", ml),
                "full_domain_mi": mi, "scale_factors": [1.0, 1.0, 1.0],
                "scale_within_range": scale_ok}  # fmt: skip

    monkeypatch.setattr(bm, "_run_candidate", fake)
    monkeypatch.setattr(posescore, "full_domain_similarity",
                        lambda *a, **k: -0.72)  # the first start's score  # fmt: skip
    # the posed copy and the un-posed one differ (a pose turned the posed copy)
    unposed = tmp_path / "t1w_lowres_unposed.nii.gz"
    head = np.zeros((40, 40, 40), dtype=np.float32)
    head[10:34, 8:32, 8:32] = 100.0
    nib.Nifti1Image(head, np.diag([2.0, 2.0, 2.0, 1.0])).to_filename(unposed)
    # a pose that is not the identity (20 degrees about x and a shift), so a pose leaking
    # into the plain header start would move its crop centre and start point
    from monkeybiz.workflows.pet.ct import rotation_xyz

    pose = tmp_path / "orientation_pose.txt"
    pose_matrix = np.eye(4)
    pose_matrix[:3, :3] = rotation_xyz([20, 0, 0])
    pose_matrix[:3, 3] = [5.0, -30.0, 12.0]
    matrix_to_itk_affine(ras_to_lps(pose_matrix), pose)
    over = tmp_path / "over_affine.txt"
    matrix_to_itk_affine(np.diag([1.0, 1.0, 1.147, 1.0]), over)
    posed_start = {"start": "orientation check pose", "rotation_deg": 20.0,
                   "reason": "orientation check header", "mode": "head_cap"}
    inputs = _retry_inputs(tmp_path, 86.4) | {
        "mode": "head_cap", "start_xfms": [str(pose)], "search_start": posed_start,
        "unposed_moving": str(unposed), "forward_transforms": [str(over), "warp.nii.gz"],
        "scale_range": [0.8, 1.05]}  # fmt: skip
    n_offsets = len(inputs["retry_offsets_mm"])
    # the plain header start is the only one in the scale range
    results = iter([(67.5, -0.70, True)] + [(87.0, -0.71, False)] * n_offsets)
    out = bm.retry_quick_registration(**inputs)
    record = out[6]
    retry = record["retry"]
    json.dumps(record)  # JSON-safe
    candidates = retry["candidates"]
    assert len(candidates) == n_offsets + 2 and len(calls) == n_offsets + 1
    assert [c["start"] for c in candidates] == (
        ["orientation check pose", "centre of mass"]
        + ["orientation check pose"] * n_offsets)  # fmt: skip
    assert [c["offset_mm"] for c in candidates[:2]] == [[0.0, 0.0, 0.0]] * 2
    assert [c["offset_mm"] for c in candidates[2:]] == [
        [float(v) for v in o] for o in inputs["retry_offsets_mm"]]  # fmt: skip
    # the plain header start: the un-posed image, searched and scored with no pose
    header = calls[0]
    assert header["start_xfms"] == [] and header["posed_moving"] == str(unposed)
    assert header["search_image"].endswith("retry1/search.nii.gz")  # the head-cap crop
    assert header["workdir"].endswith("retry1")
    # the crop offsets: the posed image after the pose, as before
    assert all(c["start_xfms"] == [str(pose)] for c in calls[1:])
    assert all(c["posed_moving"] == inputs["posed_moving"] for c in calls[1:])
    # kept: the plain header start, its outputs, registered without the pose
    assert retry["chosen"] == 1 and retry["retry_won"] is True
    assert out[0].endswith("retry1/mask.nii.gz")
    assert out[1] == [f"{header['workdir']}/affine.mat", f"{header['workdir']}/warp.nii.gz"]
    assert out[4].endswith("retry1/ai.mat") and out[5] == header["search_image"]
    assert record["start"] == "centre of mass" and record["rotation_deg"] == 0.0
    assert record["offset_mm"] == [0.0, 0.0, 0.0] and record["mode"] == "head_cap"
    # its crop centre and start point are those of the un-posed image, in its own world
    # (the pose would have moved both by its rotation and its 33 mm shift)
    unposed_img = nib.load(unposed)
    centre = head_cap_centre(np.asanyarray(unposed_img.dataobj), unposed_img.affine,
                             inputs["head_cap_depth_mm"])  # fmt: skip
    assert record["crop_centre_ras"] == pytest.approx(list(centre))
    assert record["start_point_ras"] == pytest.approx(list(centre_of_mass_ras(out[5])))
    posed_point = pose_matrix[:3, :3] @ np.asarray(record["start_point_ras"]) + pose_matrix[:3, 3]
    assert not np.allclose(posed_point, record["start_point_ras"], atol=1.0)

    # header mode: no new candidate, the candidates as before
    calls.clear()
    results = iter([(87.0, -0.71, False)] * n_offsets)
    out = bm.retry_quick_registration(**{**inputs, "start_xfms": [],
                                         "search_start": {"start": "centre of mass",
                                                          "mode": "centre_of_mass"}})
    candidates = out[6]["retry"]["candidates"]
    assert len(candidates) == n_offsets + 1 and len(calls) == n_offsets
    assert [c["start"] for c in candidates] == ["centre of mass"] * (n_offsets + 1)
    assert [c["offset_mm"] for c in candidates[1:]] == [
        [float(v) for v in o] for o in inputs["retry_offsets_mm"]]  # fmt: skip
    assert calls[0]["workdir"].endswith("retry1")


def test_the_kept_plain_header_start_is_named_in_the_qc_and_report(tmp_path, monkeypatch):
    """A kept plain header start reads as such in the QC warnings, the Anatomical QC
    rows and the search-start panel title, not as a start moved by [0, 0, 0] mm."""
    from monkeybiz.interfaces.reports import search_start_title
    from monkeybiz.reports.core import _start_rows

    retry = {"reasons": ["x"], "chosen": 1, "retry_won": True, "full_domain_mi": -0.72,
             "candidates": [{"start": "orientation check pose", "offset_mm": [0, 0, 0]},
                            {"start": "centre of mass", "offset_mm": [0, 0, 0]},
                            {"start": "orientation check pose", "offset_mm": [0, 25, 0]}]}
    start = {"start": "centre of mass", "mode": "head_cap", "offset_mm": [0.0, 0.0, 0.0],
             "retry": retry}
    title = search_start_title(start)
    assert "plain header start" in title and "moved by" not in title
    rows = _start_rows({"start": start})
    (row,) = [r for r in rows if r[0] == "brain extraction retry"]
    assert "plain header start" in row[1] and "moved by" not in row[1]
    # a crop offset kept reads as before
    moved = {**start, "start": "orientation check pose", "offset_mm": [0.0, 25.0, 0.0],
             "retry": {**retry, "chosen": 2}}
    assert "moved by [0, 25, 0] mm" in search_start_title(moved)
    # the QC warning that names the start kept
    from monkeybiz.workflows.anat.brainmask import BRAIN_EXTRACTION_FAILED, check_brain_volume

    monkeypatch.chdir(tmp_path)
    _, warnings_json = check_brain_volume(
        _mask_ml(tmp_path / "brain.nii.gz", 70.0), [45, 100],
        template_mask=_mask_ml(tmp_path / "template.nii.gz", 1.0), search_start=start)
    (failed,) = [w for w in json.loads(open(warnings_json).read())
                 if w["message"].startswith(BRAIN_EXTRACTION_FAILED)]  # fmt: skip
    assert "plain header start" in failed["message"] and "moved by" not in failed["message"]


def test_full_domain_similarity_never_raises(tmp_path):
    """A failing ANTs call (here a missing transform) gives None, not an exception."""
    from monkeybiz.workflows.anat.posescore import full_domain_similarity

    image = _mask_ml(tmp_path / "image.nii.gz", 10.0)
    assert full_domain_similarity(image, image, [str(tmp_path / "missing.mat")],
                                  str(tmp_path / "work"), mi_bins=32) is None  # fmt: skip


def test_full_domain_similarity_is_single_threaded(tmp_path, monkeypatch):
    """Both ANTs calls of the full-domain score run on one ITK thread, so a choice
    between starts never depends on the thread scheduling."""
    from types import SimpleNamespace

    from nipype.interfaces import ants

    from monkeybiz.workflows.anat.posescore import full_domain_similarity
    from monkeybiz.workflows.pet.coreg import SINGLE_THREAD_ENV

    seen = []

    def fake(outputs):
        def make(**kwargs):
            seen.append(kwargs)
            return SimpleNamespace(run=lambda cwd: SimpleNamespace(outputs=outputs))
        return make

    monkeypatch.setattr(ants, "ApplyTransforms",
                        fake(SimpleNamespace(output_image="moved.nii.gz")))  # fmt: skip
    monkeypatch.setattr(ants, "MeasureImageSimilarity",
                        fake(SimpleNamespace(similarity=-0.5)))  # fmt: skip
    score = full_domain_similarity("fixed.nii.gz", "moving.nii.gz", ["xfm.mat"],
                                   str(tmp_path), mi_bins=32)  # fmt: skip
    assert score == -0.5 and len(seen) == 2
    for kwargs in seen:
        assert kwargs["num_threads"] == 1 and kwargs["environ"] == SINGLE_THREAD_ENV


@pytest.mark.slow
def test_full_domain_similarity_ranks_poses(tmp_path):
    """The pose that aligns the images scores lower (better) than one 20 mm off, and the
    transform is applied in the direction ANTs gives it (fixed to moving points)."""
    from monkeybiz.transforms.convert import matrix_to_itk_affine
    from monkeybiz.workflows.anat.posescore import full_domain_similarity

    head = np.zeros((48, 48, 48), dtype=np.float32)
    head[10:38, 12:36, 8:40] = 50.0
    head[16:32, 18:30, 14:34] = 120.0
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    fixed = tmp_path / "fixed.nii.gz"
    nib.Nifti1Image(head, affine).to_filename(fixed)
    moved = np.roll(head, 5, axis=2)  # the moving image is the fixed one 10 mm superior
    moving = tmp_path / "moving.nii.gz"
    nib.Nifti1Image(moved, affine).to_filename(moving)
    scores = {}
    for name, shift in (("right", 10.0), ("wrong", -10.0), ("far", 30.0)):
        xfm = np.eye(4)
        xfm[2, 3] = shift  # fixed (RAS) to moving point mapping
        matrix_to_itk_affine(np.diag([-1, -1, 1, 1]) @ xfm @ np.diag([-1, -1, 1, 1]),
                             str(tmp_path / f"{name}.txt"))  # fmt: skip
        scores[name] = full_domain_similarity(
            str(fixed), str(moving), [str(tmp_path / f"{name}.txt")], str(tmp_path / name),
            mi_bins=32)  # fmt: skip
    print(scores)
    assert scores["right"] < scores["wrong"] - 0.1
    assert scores["right"] < scores["far"] - 0.1


def test_brain_volume_qc_records_the_kept_start_score(tmp_path, monkeypatch):
    """``initialisation_search`` describes the start kept, its ``full_domain_mi`` too; the
    first start's score stays in ``retry.full_domain_mi``."""
    from monkeybiz.workflows.anat.brainmask import check_brain_volume

    monkeypatch.chdir(tmp_path)
    head = np.zeros((40, 40, 40), dtype=np.float32)
    head[8:32, 8:32, 8:32] = 100.0
    image = tmp_path / "img.nii.gz"
    nib.Nifti1Image(head, np.diag([2.0, 2.0, 2.0, 1.0])).to_filename(image)
    retry = {"reasons": ["x"], "chosen": 1, "retry_won": True, "full_domain_mi": -0.06,
             "candidates": [{"full_domain_mi": -0.06}, {"full_domain_mi": -0.55}]}
    brain = _mask_ml(tmp_path / "brain.nii.gz", 70.0)
    for start, expected in (({"mode": "head_cap", "retry": retry}, -0.55),
                            ({"mode": "head_cap", "retry": {**retry, "candidates": [],
                                                            "chosen": 0, "retry_won": False}},
                             -0.06)):  # fmt: skip
        qc_json, _ = check_brain_volume(brain, [45, 100], _euler_mat(tmp_path / "ai.mat"),
                                        str(image), str(image), search_settings_of_cfg(),
                                        search_start=start)  # fmt: skip
        found = json.loads(open(qc_json).read())["initialisation_search"]
        assert found["full_domain_mi"] == pytest.approx(expected)
        assert found["start"]["retry"]["full_domain_mi"] == pytest.approx(-0.06)


def test_brain_extraction_failed_is_a_counted_warning(tmp_path, monkeypatch):
    """A warped template brain mask outside the species range (a search that failed,
    a mislabelled header in the default header mode) is a counted warning that names
    --t1w-orientation auto (unless the orientation check already ran), whatever the
    final brain mask volume."""
    from monkeybiz.reports.core import warning_tier
    from monkeybiz.workflows.anat.brainmask import BRAIN_EXTRACTION_FAILED, check_brain_volume

    monkeypatch.chdir(tmp_path)
    brain = _mask_ml(tmp_path / "brain.nii.gz", 70.0)
    template = _mask_ml(tmp_path / "template.nii.gz", 1.0)
    start = {"mode": "head_cap", "retry": {"reasons": ["x"], "chosen": 0, "retry_won": False,
                                           "candidates": [{}] * 5}}  # fmt: skip
    qc_json, warnings_json = check_brain_volume(brain, [45, 100], template_mask=template,
                                                search_start=start)  # fmt: skip
    qc = json.loads(open(qc_json).read())
    assert qc["brain_extraction_failed"] is True
    assert qc["template_mask_ml"] == pytest.approx(1.0)
    assert qc["template_mask_within_range"] is False
    (failed,) = [w for w in json.loads(open(warnings_json).read())
                 if w["message"].startswith(BRAIN_EXTRACTION_FAILED)]  # fmt: skip
    assert failed["stage"] == "brain_extraction"
    assert "--t1w-orientation auto" in failed["message"]
    assert "--anat-derivatives" in failed["message"] and "5 starts" in failed["message"]
    assert warning_tier(failed["stage"], failed["message"]) == "warning"
    # no retry (reasons, no offsets): one start
    one = {"mode": "head_cap", "retry": {"reasons": ["x"], "candidates": [], "chosen": 0,
                                         "retry_won": False}}  # fmt: skip
    _, warnings_json = check_brain_volume(brain, [45, 100], template_mask=template,
                                          search_start=one)  # fmt: skip
    (failed,) = [w for w in json.loads(open(warnings_json).read())
                 if w["message"].startswith(BRAIN_EXTRACTION_FAILED)]  # fmt: skip
    assert "after 1 start of" in failed["message"]
    # the orientation check ran (its pose, or an ambiguous or failed decision): the
    # message does not ask for it again
    for record in ({"start": "orientation check pose", "reason": "orientation check rotated"},
                   {"start": "centre of mass", "reason": "orientation check ambiguous"}):
        _, warnings_json = check_brain_volume(brain, [45, 100], template_mask=template,
                                              search_start={**one, **record})  # fmt: skip
        (failed,) = [w for w in json.loads(open(warnings_json).read())
                     if w["message"].startswith(BRAIN_EXTRACTION_FAILED)]  # fmt: skip
        assert "rerun with --t1w-orientation auto" not in failed["message"]
        assert "orientation check already ran" in failed["message"]
    # in range: no failure
    qc_json, warnings_json = check_brain_volume(
        brain, [45, 100], template_mask=_mask_ml(tmp_path / "ok.nii.gz", 70.0))
    assert json.loads(open(qc_json).read())["brain_extraction_failed"] is False
    assert json.loads(open(warnings_json).read()) == []


def test_jacobian_qc(tmp_path, monkeypatch):
    from monkeybiz.workflows.anat.normalisation import jacobian_qc

    monkeypatch.chdir(tmp_path)
    jac = np.ones((10, 10, 10), dtype=np.float32)
    jac[0, 0, :4] = [0.4, 2.5, 0.6, 1.9]
    mask = np.zeros_like(jac, dtype=np.uint8)
    mask[0, 0, :] = 1  # 10 voxels, 2 outside [0.5, 2]
    jac[5, 5, 5] = 100.0  # outside the mask, ignored
    qc = json.loads(
        open(
            jacobian_qc(
                _write(tmp_path / "j.nii.gz", jac), _write(tmp_path / "m.nii.gz", mask), [0.5, 2.0]
            )
        ).read()
    )
    assert qc["jacobian_min"] == pytest.approx(0.4)
    assert qc["jacobian_max"] == pytest.approx(2.5)
    assert qc["frac_outside_0.5_2"] == pytest.approx(0.2)
    assert qc["n_voxels"] == 10


def test_template_mask_qc(tmp_path, monkeypatch):
    """A misplaced normalisation (low Dice with the T1w mask) is a warning."""
    from monkeybiz.workflows.anat.normalisation import template_mask_qc

    monkeypatch.chdir(tmp_path)
    brain = np.zeros((20, 20, 20), dtype=np.uint8)
    brain[5:15, 5:15, 5:15] = 1
    shifted = np.roll(brain, 6, axis=2)  # 4 of 10 slices overlap: Dice 0.4
    qc_json, warnings_json = template_mask_qc(
        _write(tmp_path / "w.nii.gz", shifted), _write(tmp_path / "b.nii.gz", brain), 0.9
    )
    qc = json.loads(open(qc_json).read())
    assert qc["template_mask_dice"] == pytest.approx(0.4)
    assert qc["within_range"] is False
    warned = json.loads(open(warnings_json).read())
    assert [w["stage"] for w in warned] == ["normalisation"]
    for needle in ("the brain mask is misplaced", "or the normalisation failed",
                   "brain mask and head-pose search panels", "Dice 0.400 (minimum 0.9)"):
        assert needle in warned[0]["message"], needle
    qc_json, warnings_json = template_mask_qc(
        _write(tmp_path / "w.nii.gz", brain), _write(tmp_path / "b.nii.gz", brain), 0.9
    )
    assert json.loads(open(qc_json).read())["template_mask_dice"] == pytest.approx(1.0)
    assert json.loads(open(warnings_json).read()) == []


def test_select_segmentation_fallback_and_acceptance(tmp_path, monkeypatch):
    from monkeybiz.workflows.anat.segmentation import select_segmentation

    monkeypatch.chdir(tmp_path)
    shape = (10, 10, 10)
    mask = np.zeros(shape, dtype=np.uint8)
    mask[:, :, :5] = 1
    priors = []
    for i, name in enumerate(["GM", "WM", "CSF"]):
        p = np.zeros(shape, dtype=np.float32)
        p[..., :5] = 0.2
        p[i * 3 : i * 3 + 3, :, :5] = 0.6  # rows 0-2 GM, 3-5 WM, 6-8 CSF, row 9 tie -> GM
        priors.append(_write(tmp_path / f"p{name}.nii.gz", p))
    mask_file = _write(tmp_path / "mask.nii.gz", mask)
    names = ["GM", "WM", "CSF"]

    # --no-atropos: template prior, no warning when its GM fraction is plausible.
    dseg, probseg, qc_json, warnings_json = select_segmentation(
        None, [], "skipped", False, priors, mask_file, names, [0.35, 0.45]
    )
    qc = json.loads(open(qc_json).read())
    assert qc["segmentation_method"] == "template-prior"
    assert qc["gm_fraction"] == pytest.approx(0.4)
    labels = np.asanyarray(nib.load(dseg).dataobj)
    assert set(np.unique(labels[mask > 0])) == {1, 2, 3} and np.all(labels[mask == 0] == 0)
    assert len(probseg) == 3 and json.loads(open(warnings_json).read()) == []
    total = sum(np.asanyarray(nib.load(p).dataobj) for p in probseg)
    np.testing.assert_allclose(total[mask > 0], 1.0, rtol=1e-6)
    assert np.all(total[mask == 0] == 0)

    # Atropos result with an implausible GM fraction: fallback plus a warning.
    atropos = np.where(mask > 0, 2, 0).astype(np.uint8)  # all WM
    atropos_file = _write(tmp_path / "atropos.nii.gz", atropos)
    _, _, qc_json, warnings_json = select_segmentation(
        atropos_file, priors, None, True, priors, mask_file, names, [0.35, 0.45]
    )
    qc = json.loads(open(qc_json).read())
    assert qc["segmentation_method"] == "template-prior"
    assert qc["atropos_gm_fraction"] == 0.0
    assert [w["stage"] for w in json.loads(open(warnings_json).read())] == ["segmentation"]

    # --force-atropos: the implausible Atropos result is kept, with a warning.
    kept, _, qc_json, warnings_json = select_segmentation(
        atropos_file, priors, None, True, priors, mask_file, names, [0.35, 0.45], True
    )
    qc = json.loads(open(qc_json).read())
    assert kept == atropos_file and qc["segmentation_method"] == "atropos"
    assert qc["gm_fraction"] == 0.0 and qc["fallback_reason"] is None
    assert qc["force_atropos"] is True
    (warning,) = json.loads(open(warnings_json).read())
    assert "outside the plausible" in warning["message"]
    assert "--force-atropos" in warning["message"]
    # ... and an Atropos failure stops the run instead of falling back.
    with pytest.raises(RuntimeError, match="boom"):
        select_segmentation(
            None, [], "RuntimeError: boom", True, priors, mask_file, names, [0.35, 0.45], True
        )

    # Atropos failure: fallback plus a warning naming the error.
    _, _, qc_json, warnings_json = select_segmentation(
        None, [], "RuntimeError: boom", True, priors, mask_file, names, [0.35, 0.45]
    )
    assert json.loads(open(qc_json).read())["segmentation_method"] == "template-prior"
    assert "boom" in json.loads(open(warnings_json).read())[0]["message"]

    # A plausible Atropos result is accepted.
    good = np.asanyarray(nib.load(dseg).dataobj)
    good_file = _write(tmp_path / "good.nii.gz", good)
    out_dseg, out_prob, qc_json, _ = select_segmentation(
        good_file, priors, None, True, priors, mask_file, names, [0.35, 0.45]
    )
    assert json.loads(open(qc_json).read())["segmentation_method"] == "atropos"
    assert out_dseg == good_file and out_prob == priors


def test_template_path(tmp_path, monkeypatch):
    from monkeybiz.utils.templates import template_path

    monkeypatch.setenv("TEMPLATEFLOW_HOME", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="tpl-NMT31Sym_res-2_T1w.nii.gz"):
        template_path(CFG, "T1w", 2)
    target = tmp_path / "tpl-NMT31Sym" / "tpl-NMT31Sym_res-2_T1w.nii.gz"
    target.parent.mkdir()
    target.write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="empty .*fetch-templateflow.sh"):
        template_path(CFG, "T1w", 2)
    target.write_bytes(b"\x1f\x8b")
    assert template_path(CFG, "T1w", 2) == target.resolve()


def test_registration_resolution_check(tmp_path, monkeypatch):
    from monkeybiz.utils.templates import check_registration_resolution

    tpl = CFG.species.template
    monkeypatch.setenv("TEMPLATEFLOW_HOME", str(tmp_path))
    res = tpl.registration_res_index
    target = tmp_path / "tpl-NMT31Sym" / f"tpl-NMT31Sym_res-{res}_T1w.nii.gz"
    target.parent.mkdir()
    zooms = [tpl.registration_res_mm] * 3
    nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.diag([*zooms, 1.0])).to_filename(target)
    check_registration_resolution(CFG)  # 0.5 mm file, 0.5 mm in the layer
    wrong = CFG.with_overrides(**{"species.template.registration_res_mm": 0.25})
    with pytest.raises(ValueError, match=r"registration_res_mm is 0.25 mm.*0.5 x 0.5 x 0.5"):
        check_registration_resolution(wrong)


def test_brain_volume_qc_records_the_quick_registration_scale(tmp_path, monkeypatch):
    """The scale factors of the brain extraction's quick registration
    are recorded, and a factor outside species...brain_extraction.scale_range warns."""
    from monkeybiz.transforms.convert import matrix_to_itk_affine
    from monkeybiz.workflows.anat.brainmask import check_brain_volume

    monkeypatch.chdir(tmp_path)
    mask = np.zeros((20, 20, 20), np.uint8)
    mask[5:15, 5:15, 5:15] = 1
    nib.Nifti1Image(mask, np.diag([2.0, 2.0, 2.0, 1.0])).to_filename(tmp_path / "m.nii.gz")
    for scale, ok in ((1.05, True), (1.26, False)):  # 1.26 per axis doubles the volume
        xfm = tmp_path / f"a{scale}.txt"
        matrix_to_itk_affine(np.diag([scale, scale * 0.98, scale * 1.01, 1.0]), str(xfm))
        qc_json, warnings_json = check_brain_volume(
            str(tmp_path / "m.nii.gz"), [1.0, 100.0], affine_xfm=str(xfm),
            scale_range=[0.8, 1.25])  # fmt: skip
        qc = json.loads(open(qc_json).read())
        assert qc["quick_registration_scale_factors"] == pytest.approx(
            sorted([scale, scale * 0.98, scale * 1.01], reverse=True))
        assert qc["quick_registration_scale_range"] == [0.8, 1.25]
        assert qc["quick_registration_scale_within_range"] is ok
        warnings = json.loads(open(warnings_json).read())
        assert bool(warnings) is not ok
        if not ok:
            assert "species.normalisation.brain_extraction.scale_range" in warnings[0]["message"]


def test_fixed_brain_mask_is_the_template_dilated_by_the_key(tmp_path, monkeypatch):
    """The quick registration's fixed mask is the template brain mask dilated by
    species.normalisation.brain_extraction.fixed_mask_dilation_mm (Euclidean, mm)."""
    from monkeybiz.workflows.anat.brainmask import dilate_mm, fixed_brain_mask

    monkeypatch.chdir(tmp_path)
    seed = np.zeros((30, 30, 30), dtype=np.uint8)
    seed[15, 15, 15] = 1
    path = _write(tmp_path / "template_mask.nii.gz", seed, zoom=0.5)
    radius = CFG.species.normalisation.brain_extraction.fixed_mask_dilation_mm
    assert radius == 3  # cynomolgus (the schema default is 5)
    out = fixed_brain_mask(path, radius)
    assert out == str(tmp_path / "template_brain_mask_dilated.nii.gz")
    img = nib.load(out)
    data = np.asanyarray(img.dataobj)
    assert data.dtype == np.uint8
    assert np.allclose(img.affine, nib.load(path).affine)
    assert np.array_equal(data.astype(bool), dilate_mm(seed, 3.0, (0.5,) * 3))
    assert data[21, 15, 15] == 1  # 3.0 mm from the seed
    assert data[22, 15, 15] == 0  # 3.5 mm
    unchanged = np.asanyarray(nib.load(fixed_brain_mask(path, 0)).dataobj)
    assert np.array_equal(unchanged, seed)


def test_affine_scales_shears():
    from monkeybiz.workflows.anat.brainmask import affine_scales_shears

    M = np.diag([1.1, 0.9, 1.0, 1.0])
    out = affine_scales_shears(M)
    assert out["scales_ras"] == pytest.approx([1.1, 0.9, 1.0])
    assert out["shears"] == pytest.approx([0.0, 0.0, 0.0])
    assert out["max_abs_shear"] == pytest.approx(0.0)
    assert out["det"] == pytest.approx(0.99)
    a = np.radians(30.0)
    rot = np.eye(4)
    rot[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    rotated = affine_scales_shears(rot @ M)
    assert rotated["scales_ras"] == pytest.approx([1.1, 0.9, 1.0])
    assert rotated["max_abs_shear"] == pytest.approx(0.0, abs=1e-9)
    assert rotated["det"] == pytest.approx(0.99)
    # a shear of the second axis along the first
    sheared = np.diag([1.0, 1.0, 1.0, 1.0])
    sheared[0, 1] = 0.1
    assert affine_scales_shears(sheared)["shears"] == pytest.approx([0.1, 0.0, 0.0])


def test_head_brain_disagreement_is_an_advisory(tmp_path, monkeypatch):
    """The unmasked head registration scaling the template more than the masked brain
    registration (determinant ratio above max_head_brain_det_ratio) is an advisory: not
    counted, never refusing reuse; skipped when a retry start won."""
    from monkeybiz.reports.core import warning_tier
    from monkeybiz.transforms.convert import matrix_to_itk_affine
    from monkeybiz.utils.anat_reuse import source_qc_problems
    from monkeybiz.workflows.anat.brainmask import HEAD_BRAIN_DISAGREEMENT, check_brain_volume

    monkeypatch.chdir(tmp_path)
    brain = _mask_ml(tmp_path / "brain.nii.gz", 70.0)
    template = _mask_ml(tmp_path / "template_brain.nii.gz", 80.0)

    def affine(name, det):
        path = tmp_path / f"{name}.txt"
        matrix_to_itk_affine(np.diag([det, 1.0, 1.0, 1.0]), str(path))
        return str(path)

    max_ratio = CFG.species.normalisation.brain_extraction.max_head_brain_det_ratio
    assert max_ratio == pytest.approx(1.10)
    kwargs = dict(template_brain_mask=template, max_head_brain_det_ratio=max_ratio,
                  fixed_mask_dilation_mm=5.0)  # fmt: skip
    qc_json, warnings_json = check_brain_volume(
        brain, [45, 100], affine_xfm=affine("brain", 0.80),
        head_affine_xfm=affine("head", 1.00), **kwargs)  # fmt: skip
    qc = json.loads(open(qc_json).read())
    assert qc["head_brain_det_ratio"] == pytest.approx(1.25)
    assert qc["max_head_brain_det_ratio"] == pytest.approx(1.10)
    assert qc["fixed_mask_dilation_mm"] == pytest.approx(5.0)
    assert qc["brain_affine_mask_ml"] == pytest.approx(80.0 * 0.80)
    assert qc["head_affine_mask_ml"] == pytest.approx(80.0 * 1.00)
    assert qc["quick_registration_affine"]["det"] == pytest.approx(0.80)
    assert qc["quick_registration_affine"]["scales_ras"] == pytest.approx([0.8, 1.0, 1.0])
    assert qc["quick_registration_affine"]["scale_factors"] == pytest.approx([1.0, 1.0, 0.8])
    assert qc["head_registration_affine"]["det"] == pytest.approx(1.00)
    warnings = json.loads(open(warnings_json).read())
    (entry,) = [w for w in warnings if w["message"].startswith(HEAD_BRAIN_DISAGREEMENT)]
    assert entry["stage"] == "brain_extraction"
    assert warning_tier(entry["stage"], entry["message"]) == "advisory"
    for needle in ("0.800", "1.000", "64.0 mL", "80.0 mL", "1.25",
                   "max_head_brain_det_ratio", "vertex"):  # fmt: skip
        assert needle in entry["message"], needle
    log = tmp_path / "source" / "sub-01" / "log"
    log.mkdir(parents=True)
    (log / "warnings.json").write_text(json.dumps({"warnings": [entry]}))
    assert source_qc_problems(tmp_path / "source", "01") == []
    # within the limit: no advisory
    _, warnings_json = check_brain_volume(
        brain, [45, 100], affine_xfm=affine("brain", 1.00),
        head_affine_xfm=affine("head", 1.05), **kwargs)  # fmt: skip
    assert not [w for w in json.loads(open(warnings_json).read())
                if w["message"].startswith(HEAD_BRAIN_DISAGREEMENT)]  # fmt: skip
    # a retry start won: the head registration ran from the first start, no check
    won = {"mode": "head_cap", "offset_mm": [0, 0, 25],
           "retry": {"reasons": ["x"], "candidates": [{}, {}], "chosen": 1,
                     "retry_won": True}}  # fmt: skip
    qc_json, warnings_json = check_brain_volume(
        brain, [45, 100], affine_xfm=affine("brain", 0.80),
        head_affine_xfm=affine("head", 1.00), search_start=won, **kwargs)  # fmt: skip
    qc = json.loads(open(qc_json).read())
    assert qc["head_brain_check"] == "skipped: a retry start won"
    assert "head_brain_det_ratio" not in qc and "head_registration_affine" not in qc
    assert qc["brain_affine_mask_ml"] == pytest.approx(64.0)
    assert not [w for w in json.loads(open(warnings_json).read())
                if w["message"].startswith(HEAD_BRAIN_DISAGREEMENT)]  # fmt: skip


def test_head_brain_check_records_a_reflected_brain_affine(tmp_path, monkeypatch):
    """A quick-registration affine with a determinant <= 0 (a reflection, which the
    singular-value scale check cannot see) leaves no ratio; the record says why and the
    Anatomical QC table shows it."""
    from monkeybiz.reports.core import _head_brain_rows
    from monkeybiz.transforms.convert import matrix_to_itk_affine
    from monkeybiz.workflows.anat.brainmask import HEAD_BRAIN_DISAGREEMENT, check_brain_volume

    monkeypatch.chdir(tmp_path)
    brain = _mask_ml(tmp_path / "brain.nii.gz", 70.0)

    def affine(name, diag):
        path = tmp_path / f"{name}.txt"
        matrix_to_itk_affine(np.diag([*diag, 1.0]), str(path))
        return str(path)

    qc_json, warnings_json = check_brain_volume(
        brain, [45, 100], affine_xfm=affine("brain", [-1.0, 1.0, 1.0]),
        head_affine_xfm=affine("head", [1.0, 1.0, 1.0]), max_head_brain_det_ratio=1.1)
    qc = json.loads(open(qc_json).read())
    assert qc["head_brain_det_ratio"] is None
    assert qc["head_brain_check"].startswith("not computed")
    assert "-1.000 <= 0 (a reflection)" in qc["head_brain_check"]
    assert not [w for w in json.loads(open(warnings_json).read())
                if w["message"].startswith(HEAD_BRAIN_DISAGREEMENT)]  # fmt: skip
    (row,) = [r for r in _head_brain_rows(qc) if r[0].endswith("determinant ratio")]
    assert "a reflection" in row[1]


def test_run_candidate_registers_with_the_fixed_masks(tmp_path, monkeypatch):
    """A retry start's quick registration gets the fixed masks of the first start."""
    from types import SimpleNamespace

    from nipype.interfaces import ants

    from monkeybiz.workflows.anat import brainmask as bm

    seen = {}

    def fake(name, outputs):
        class Fake:
            def __init__(self, **kwargs):
                seen[name] = kwargs

            def run(self, cwd=None):
                return SimpleNamespace(outputs=SimpleNamespace(**outputs))
        return Fake

    monkeypatch.setattr(ants, "AI", fake("ai", {"output_transform": "ai.mat"}))
    monkeypatch.setattr(ants, "Registration", fake("reg", {
        "forward_transforms": ["a.mat", "w.nii.gz"], "reverse_transforms": ["a.mat", "i.nii.gz"],
        "reverse_invert_flags": [True, False]}))  # fmt: skip
    monkeypatch.setattr(ants, "ApplyTransforms", fake("warp", {"output_image": "m.nii.gz"}))
    masks = ["fixed.nii.gz"] * 3
    bm._run_candidate("f.nii.gz", "s.nii.gz", [], "n4.nii.gz", "tm.nii.gz", {},
                      {"transforms": ["Rigid", "Affine", "SyN"]}, str(tmp_path),
                      fixed_masks=masks)  # fmt: skip
    assert seen["reg"]["fixed_image_masks"] == masks
    bm._run_candidate("f.nii.gz", "s.nii.gz", [], "n4.nii.gz", "tm.nii.gz", {},
                      {"transforms": ["Rigid", "Affine", "SyN"]}, str(tmp_path))  # fmt: skip
    assert "fixed_image_masks" not in seen["reg"]


def test_retry_reasons_template_margin():
    from monkeybiz.workflows.anat.brainmask import retry_reasons

    assert retry_reasons(90.2, [45, 90], {}, template_mask_margin_frac=0.1) == []
    assert len(retry_reasons(90.2, [45, 90], {})) == 1


def test_pick_start_prefers_the_lowest_masked_mi_within_the_scale_range():
    from monkeybiz.workflows.anat.brainmask import pick_start

    cands = [
        {"masked_mi": -0.15, "full_domain_mi": -0.56, "scale_within_range": False},
        {"masked_mi": -0.34, "full_domain_mi": -0.48, "scale_within_range": True},
        {"masked_mi": -0.30, "full_domain_mi": -0.50, "scale_within_range": True},
    ]
    assert pick_start(cands, [45, 90], template_mask_margin_frac=0.0) == 1


def test_pick_start_falls_back_to_all_candidates_then_to_full_domain_mi():
    from monkeybiz.workflows.anat.brainmask import pick_start

    cands = [{"masked_mi": -0.10, "full_domain_mi": -0.5, "scale_within_range": False},
             {"masked_mi": -0.20, "full_domain_mi": -0.4, "scale_within_range": False}]
    assert pick_start(cands, [45, 90], template_mask_margin_frac=0.0) == 1
    cands = [{"masked_mi": None, "full_domain_mi": -0.5, "scale_within_range": True},
             {"masked_mi": None, "full_domain_mi": -0.6, "scale_within_range": True}]
    assert pick_start(cands, [45, 90], template_mask_margin_frac=0.0) == 1
    # one scored, one not: the scored one wins
    cands = [{"masked_mi": None, "full_domain_mi": -0.9, "scale_within_range": True},
             {"masked_mi": -0.25, "full_domain_mi": -0.4, "scale_within_range": True}]
    assert pick_start(cands, [45, 90], template_mask_margin_frac=0.0) == 1
    # a scored out-of-range candidate beats an unscored in-range one (the masked MI ranks
    # first; the scale range filters the scored candidates only)
    cands = [{"masked_mi": None, "full_domain_mi": -0.9, "scale_within_range": True},
             {"masked_mi": -0.25, "full_domain_mi": -0.4, "scale_within_range": False}]
    assert pick_start(cands, [45, 90], template_mask_margin_frac=0.0) == 1
    # a tie on masked_mi breaks on full_domain_mi
    cands = [{"masked_mi": -0.3, "full_domain_mi": -0.4, "scale_within_range": True},
             {"masked_mi": -0.3, "full_domain_mi": -0.6, "scale_within_range": True}]
    assert pick_start(cands, [45, 90], template_mask_margin_frac=0.0) == 1


def test_pick_start_prefers_starts_not_below_the_volume_range_and_inside_the_scale_range():
    """A degenerate affine can keep its scale factors in range while carrying a tiny mask;
    its masked MI is then meaningless, so the preferred pool also requires the warped mask
    not below the widened volume range. A mask above it can be a large brain and still
    qualifies."""
    from monkeybiz.workflows.anat.brainmask import pick_start

    def cand(ml, mi, ok=True):
        return {"template_mask_ml": ml, "masked_mi": mi, "full_domain_mi": -0.4,
                "scale_within_range": ok}  # fmt: skip

    # (a) an in-scale 0.6 mL mask with the best masked MI loses to an in-scale start
    # above the lower bound with a worse masked MI
    cands = [cand(0.6, -0.60), cand(66.0, -0.30), cand(68.0, -0.25)]
    assert pick_start(cands, [45, 90], template_mask_margin_frac=0.1) == 1
    # (b) none qualifies on both: an out-of-scale start above the lower bound beats an
    # in-scale start below it (the 103 mL brain of an animal larger than the range)
    cands = [cand(103.3, -0.32, False), cand(0.6, -0.60, True), cand(103.2, -0.31, False)]
    assert pick_start(cands, [45, 90], template_mask_margin_frac=0.1) == 0
    # a start above the upper bound still qualifies: it beats an in-range runaway pose
    # with a worse masked MI
    cands = [cand(104.7, -0.335, False), cand(97.9, -0.098, False)]
    assert pick_start(cands, [45, 90], template_mask_margin_frac=0.1) == 0
    cands = [cand(150.0, -0.40), cand(70.0, -0.30)]
    assert pick_start(cands, [45, 90], template_mask_margin_frac=0.1) == 0
    # (c) every start below the lower bound: the scale-only rule holds, then all scored
    cands = [cand(0.6, -0.60, False), cand(10.0, -0.30, True), cand(20.0, -0.20, True)]
    assert pick_start(cands, [45, 90], template_mask_margin_frac=0.1) == 1
    cands = [cand(0.6, -0.60, False), cand(10.0, -0.30, False)]
    assert pick_start(cands, [45, 90], template_mask_margin_frac=0.1) == 0
    # the lower bound is inclusive and widened by the margin: 40.5 mL is not below
    cands = [cand(40.4, -0.60), cand(40.5, -0.30)]
    assert pick_start(cands, [45, 90], template_mask_margin_frac=0.1) == 1
    # without the margin the bound is the one given
    cands = [cand(44.0, -0.60), cand(70.0, -0.30)]
    assert pick_start(cands, [45, 90], template_mask_margin_frac=0.0) == 1
    # (d) a start without template_mask_ml, or with None, counts as not below
    cands = [cand(0.6, -0.60), {"masked_mi": -0.30, "scale_within_range": True},
             cand(None, -0.40)]  # fmt: skip
    assert pick_start(cands, [45, 90], template_mask_margin_frac=0.1) == 2


def test_masked_similarity_calls_ants_single_threaded(tmp_path, monkeypatch):
    """The masked score passes the mask, runs on one thread and never raises."""
    from types import SimpleNamespace

    from nipype.interfaces import ants

    from monkeybiz.workflows.anat.posescore import masked_similarity
    from monkeybiz.workflows.pet.coreg import SINGLE_THREAD_ENV

    seen = {}

    def fake(name, outputs, fail=False):
        def make(**kwargs):
            seen[name] = kwargs

            def run(cwd):
                if fail:
                    raise RuntimeError("ants failed")
                return SimpleNamespace(outputs=outputs)
            return SimpleNamespace(run=run)
        return make

    monkeypatch.setattr(ants, "ApplyTransforms",
                        fake("apply", SimpleNamespace(output_image="moved.nii.gz")))  # fmt: skip
    monkeypatch.setattr(ants, "MeasureImageSimilarity",
                        fake("measure", SimpleNamespace(similarity=-0.3)))  # fmt: skip
    score = masked_similarity("fixed.nii.gz", "moving.nii.gz", "xfm.mat", "mask.nii.gz",
                              str(tmp_path), mi_bins=32)  # fmt: skip
    assert score == -0.3
    assert seen["measure"]["fixed_image_mask"].endswith("mask.nii.gz")
    assert seen["measure"]["sampling_strategy"] == "None"
    assert len(seen["apply"]["transforms"]) == 1
    assert not seen["apply"].get("invert_transform_flags")
    for kwargs in seen.values():
        assert kwargs["num_threads"] == 1 and kwargs["environ"] == SINGLE_THREAD_ENV

    monkeypatch.setattr(ants, "MeasureImageSimilarity",
                        fake("measure", None, fail=True))  # fmt: skip
    assert masked_similarity("fixed.nii.gz", "moving.nii.gz", "xfm.mat", "mask.nii.gz",
                             str(tmp_path), mi_bins=32) is None  # fmt: skip


def test_retry_reasons_fire_on_head_brain_dice_below_the_minimum():
    from monkeybiz.workflows.anat.brainmask import retry_reasons

    found = {"translation_boundary": []}
    assert retry_reasons(70, [45, 90], found, head_brain_dice=0.702, min_head_brain_dice=0.75) == [
        "the head and brain registrations disagree: the template brain masks they carry "
        "overlap with Dice 0.702, below 0.75"]  # fmt: skip
    for dice, minimum in ((0.794, 0.75), (None, 0.75), (0.5, None)):
        assert retry_reasons(70, [45, 90], found, head_brain_dice=dice,
                             min_head_brain_dice=minimum) == []  # fmt: skip


def test_mask_dice(tmp_path):
    from monkeybiz.workflows.anat.brainmask import mask_dice

    a = _mask_ml(tmp_path / "a.nii.gz", 40.0)
    b = _mask_ml(tmp_path / "b.nii.gz", 70.0)
    assert mask_dice(a, b) == pytest.approx(2 * 40 / 110)
    assert mask_dice(a, a) == pytest.approx(1.0)
    assert mask_dice(a, _mask_ml(tmp_path / "e.nii.gz", 0.0)) is None


def _head_retry_fakes(monkeypatch, results, head_ml=40.0, warp_fails=False):
    """Fake ANTs for the head-registration retry: ``_run_candidate`` from ``results``
    ((mL, full-domain MI, masked MI) per retry), the head mask warp writing ``head_ml``
    mL (or raising), the masked similarity of the first start -0.12."""
    from monkeybiz.workflows.anat import brainmask as bm
    from monkeybiz.workflows.anat import posescore

    calls = []

    def fake(search_fixed, search_image, start_xfms, n4_t1w, template_brain_mask, ai_kwargs,
             registration_kwargs, workdir, posed_moving=None, fixed_masks=None,
             scale_range=None, initial_affine=None, masked_fixed_mask=None):  # fmt: skip
        calls.append({"search_image": search_image, "start_xfms": list(start_xfms),
                      "workdir": workdir, "posed_moving": posed_moving,
                      "initial_affine": initial_affine,
                      "masked_fixed_mask": masked_fixed_mask})  # fmt: skip
        ml, mi, masked = next(results)
        return {"search_xfm": None if initial_affine else _euler_mat(Path(workdir) / "ai.mat"),
                "forward_transforms": [f"{workdir}/affine.mat", f"{workdir}/warp.nii.gz"],
                "reverse_transforms": [f"{workdir}/affine.mat", f"{workdir}/inverse.nii.gz"],
                "reverse_invert_flags": [True, False],
                "template_mask": _mask_ml(Path(workdir) / "mask.nii.gz", ml),
                "full_domain_mi": None if initial_affine else mi, "masked_mi": masked,
                "scale_factors": [1.0, 1.0, 1.0], "scale_within_range": True}  # fmt: skip

    def warp(template_brain_mask, n4_t1w, head_affine, workdir):
        if warp_fails:
            raise RuntimeError("antsApplyTransforms failed")
        Path(workdir).mkdir(parents=True, exist_ok=True)
        return _mask_ml(Path(workdir) / "head_mask.nii.gz", head_ml)

    masked_calls = []

    def masked(fixed, moving, affine, fixed_mask, workdir, *, mi_bins):
        masked_calls.append((fixed, moving, affine, fixed_mask, workdir))
        return -0.12

    monkeypatch.setattr(bm, "_run_candidate", fake)
    monkeypatch.setattr(bm, "warp_head_mask", warp)
    monkeypatch.setattr(posescore, "full_domain_similarity", lambda *a, **k: -0.30)
    monkeypatch.setattr(posescore, "masked_similarity", masked)
    return calls, masked_calls


def test_retry_adds_the_head_registration_candidate_first_and_scores_every_candidate(
        tmp_path, monkeypatch):
    """A first start whose template mask disagrees with the head registration's (Dice
    below the minimum) is retried; the head-registration start (no search, the head
    affine as the only initial transform) is candidate 1, before the offsets; every
    candidate carries ``masked_mi``, the lowest of which is kept; the kept start's Dice
    is recomputed against the same head mask."""
    from monkeybiz.workflows.anat import brainmask as bm

    monkeypatch.chdir(tmp_path)
    n_offsets = len(CFG.species.normalisation.brain_extraction.initialisation.retry_offsets_mm)
    results = iter([(45.0, None, -0.33)] + [(72.0, -0.40, -0.15)] * n_offsets)
    calls, masked_calls = _head_retry_fakes(monkeypatch, results, head_ml=40.0)
    head_affine = str(tmp_path / "head2tpl_0GenericAffine.mat")
    inputs = _retry_inputs(tmp_path, 70.0) | {
        "fixed_masks": ["fixed_mask.nii.gz"] * 3, "head_affine": head_affine,
        "min_head_brain_dice": 0.75, "fixed_image": "tpl_T1w.nii.gz",
        # the species margin, as the workflow passes it: the 45 mL head start sits on
        # the unwidened lower bound
        "template_mask_margin_frac": 0.1}  # fmt: skip
    out = bm.retry_quick_registration(**inputs)
    record = out[6]
    json.dumps(record)  # JSON-safe
    retry = record["retry"]
    assert retry["head_brain_dice"] == pytest.approx(2 * 40 / 110)  # 0.727
    assert retry["reasons"] == [
        "the head and brain registrations disagree: the template brain masks they carry "
        f"overlap with Dice {2 * 40 / 110:.3f}, below 0.75"]  # fmt: skip
    candidates = retry["candidates"]
    assert len(candidates) == n_offsets + 2 and len(calls) == n_offsets + 1
    assert candidates[1]["start"] == "head registration"
    assert candidates[1]["offset_mm"] == [0, 0, 0]
    assert candidates[1]["full_domain_mi"] is None
    assert candidates[1]["translation_boundary"] is False
    assert all("masked_mi" in c for c in candidates)
    assert [c["masked_mi"] for c in candidates] == pytest.approx(
        [-0.12, -0.33] + [-0.15] * n_offsets)  # fmt: skip
    # the head start: the head affine alone, no pose, no search scoring
    head = calls[0]
    assert head["initial_affine"] == head_affine and head["start_xfms"] == []
    assert head["posed_moving"] is None and head["workdir"].endswith("retry1")
    assert head["search_image"] == inputs["search_image"]
    assert all(c["initial_affine"] is None for c in calls[1:])
    assert all(c["masked_fixed_mask"] == "fixed_mask.nii.gz" for c in calls)
    # the first start's masked MI: its own affine on the template grid, in first/
    ((fixed, moving, affine, mask, workdir),) = masked_calls
    assert (fixed, moving, affine, mask) == ("tpl_T1w.nii.gz", inputs["n4_t1w"],
                                             "primary_affine.mat", "fixed_mask.nii.gz")
    assert workdir.endswith("first")
    # kept: the head start (lowest masked MI), its outputs, no search transform
    assert retry["chosen"] == 1 and retry["retry_won"] is True
    assert out[0].endswith("retry1/mask.nii.gz") and out[4] is None
    assert out[5] == inputs["search_image"]
    assert record["start"] == "head registration" and record["offset_mm"] == [0.0, 0.0, 0.0]
    assert record["mode"] == "centre_of_mass"  # the first start's record, copied
    assert retry["head_brain_dice_kept"] == pytest.approx(2 * 40 / 85)
    assert retry["min_head_brain_dice"] == pytest.approx(0.75)
    assert not bm.kept_plain_header_start(retry)


def test_run_candidate_from_the_head_affine_skips_the_search(tmp_path, monkeypatch):
    """With ``initial_affine`` no antsAI search runs and the registration starts from
    that affine alone; with ``masked_fixed_mask`` the masked MI of its own affine is
    recorded."""
    from types import SimpleNamespace

    from nipype.interfaces import ants

    from monkeybiz.workflows.anat import brainmask as bm
    from monkeybiz.workflows.anat import posescore

    seen = {}

    def fake(name, outputs):
        class Fake:
            def __init__(self, **kwargs):
                seen[name] = kwargs

            def run(self, cwd=None):
                return SimpleNamespace(outputs=SimpleNamespace(**outputs))
        return Fake

    monkeypatch.setattr(ants, "AI", fake("ai", {"output_transform": "ai.mat"}))
    monkeypatch.setattr(ants, "Registration", fake("reg", {
        "forward_transforms": ["a.mat", "w.nii.gz"], "reverse_transforms": ["a.mat", "i.nii.gz"],
        "reverse_invert_flags": [True, False]}))  # fmt: skip
    monkeypatch.setattr(ants, "ApplyTransforms", fake("warp", {"output_image": "m.nii.gz"}))
    scored = []
    monkeypatch.setattr(posescore, "masked_similarity",
                        lambda *a, **k: scored.append((a, k)) or -0.3)  # fmt: skip
    monkeypatch.setattr(posescore, "full_domain_similarity",
                        lambda *a, **k: pytest.fail("no search pose to score"))  # fmt: skip
    out = bm._run_candidate("f.nii.gz", "s.nii.gz", [], "n4.nii.gz", "tm.nii.gz",
                            {"metric": ["Mattes", 32]},
                            {"fixed_image": "tpl.nii.gz", "transforms": ["Rigid"]},
                            str(tmp_path), posed_moving="posed.nii.gz",
                            initial_affine="head.mat",
                            masked_fixed_mask="fm.nii.gz")  # fmt: skip
    assert "ai" not in seen
    assert seen["reg"]["initial_moving_transform"] == ["head.mat"]
    assert out["search_xfm"] is None and out["full_domain_mi"] is None
    assert out["masked_mi"] == pytest.approx(-0.3)
    ((args, kwargs),) = scored
    assert args == ("tpl.nii.gz", "n4.nii.gz", "a.mat", "fm.nii.gz", str(tmp_path))
    assert kwargs == {"mi_bins": 32}


def test_retry_without_a_head_affine_or_with_a_failing_head_warp_still_runs(
        tmp_path, monkeypatch):
    """Without ``head_affine`` there is no Dice and no head start, and the offsets run
    when another reason fires; a head mask warp that fails leaves no Dice and no head
    start, raises nothing, and the offsets still run."""
    from monkeybiz.workflows.anat import brainmask as bm

    monkeypatch.chdir(tmp_path)
    n_offsets = len(CFG.species.normalisation.brain_extraction.initialisation.retry_offsets_mm)
    # no head affine; a failing warp; a warp that gives an empty head mask
    for case in ("none", "fails", "empty"):
        results = iter([(72.0, -0.40, -0.25)] * n_offsets)
        calls, _ = _head_retry_fakes(monkeypatch, results, warp_fails=case == "fails",
                                     head_ml=0.0 if case == "empty" else 40.0)  # fmt: skip
        inputs = _retry_inputs(tmp_path, 1.0) | {  # a 1 mL mask: retried for its volume
            "min_head_brain_dice": 0.75,
            "head_affine": None if case == "none" else str(tmp_path / "head.mat")}  # fmt: skip
        retry = bm.retry_quick_registration(**inputs)[6]["retry"]
        assert retry["head_brain_dice"] is None and retry["head_brain_dice_kept"] is None
        assert len(retry["reasons"]) == 1 and "1.0 mL" in retry["reasons"][0]
        assert len(calls) == n_offsets
        assert all(c["initial_affine"] is None for c in calls)
        assert "head registration" not in [c["start"] for c in retry["candidates"]]
        # no fixed masks: no masked score for the first start
        assert retry["candidates"][0]["masked_mi"] is None


def test_check_brain_volume_warns_on_a_kept_start_below_the_dice_minimum_and_advises_on_masked_mi(
        tmp_path, monkeypatch):
    """A kept start whose head/brain Dice is below the minimum is a counted
    brain_extraction warning quoting both mask volumes and the Dice (refusing reuse); a
    kept masked MI above the maximum is an advisory; the QC records both."""
    from monkeybiz.reports.core import warning_tier
    from monkeybiz.transforms.convert import matrix_to_itk_affine
    from monkeybiz.utils.anat_reuse import source_qc_problems
    from monkeybiz.workflows.anat.brainmask import (
        HEAD_BRAIN_DICE_WARNING,
        NO_START_FITS_ADVISORY,
        check_brain_volume,
    )

    monkeypatch.chdir(tmp_path)
    brain = _mask_ml(tmp_path / "brain.nii.gz", 70.0)
    template = _mask_ml(tmp_path / "template_brain.nii.gz", 80.0)
    kept_mask = _mask_ml(tmp_path / "kept.nii.gz", 66.0)

    def affine(name, det):
        path = tmp_path / f"{name}.txt"
        matrix_to_itk_affine(np.diag([det, 1.0, 1.0, 1.0]), str(path))
        return str(path)

    def run(dice, kept_mi):
        start = {"start": "head registration", "mode": "head_cap", "offset_mm": [0, 0, 0],
                 "retry": {"reasons": ["x"], "chosen": 1, "retry_won": True,
                           "head_brain_dice": 0.55, "head_brain_dice_kept": dice,
                           "min_head_brain_dice": 0.75,
                           "candidates": [{"masked_mi": -0.05}, {"masked_mi": kept_mi}]}}
        qc_json, warnings_json = check_brain_volume(
            brain, [45, 100], affine_xfm=affine("brain", 0.85),
            head_affine_xfm=affine("head", 1.00), template_brain_mask=template,
            template_mask=kept_mask, search_start=start, min_head_brain_dice=0.75,
            max_masked_mi=-0.185)  # fmt: skip
        return json.loads(open(qc_json).read()), json.loads(open(warnings_json).read())

    qc, warnings = run(0.60, -0.10)
    assert qc["head_brain_dice"] == pytest.approx(0.55)
    assert qc["head_brain_dice_kept"] == pytest.approx(0.60)
    assert qc["min_head_brain_dice"] == pytest.approx(0.75)
    assert qc["kept_masked_mi"] == pytest.approx(-0.10)
    assert qc["max_masked_mi"] == pytest.approx(-0.185)
    (dice,) = [w for w in warnings if w["message"].startswith(HEAD_BRAIN_DICE_WARNING)]
    assert dice["stage"] == "brain_extraction"
    assert warning_tier(dice["stage"], dice["message"]) == "warning"
    for needle in ("0.600", "0.75", "80.0 mL", "66.0 mL", "min_head_brain_dice",
                   "the head registration's affine (a retry"):  # fmt: skip
        assert needle in dice["message"], needle
    (advisory,) = [w for w in warnings if w["message"].startswith(NO_START_FITS_ADVISORY)]
    assert warning_tier(advisory["stage"], advisory["message"]) == "advisory"
    assert "-0.100" in advisory["message"] and "-0.185" in advisory["message"]
    log = tmp_path / "source" / "sub-01" / "log"
    log.mkdir(parents=True)
    (log / "warnings.json").write_text(json.dumps({"warnings": [dice, advisory]}))
    (problem,) = source_qc_problems(tmp_path / "source", "01")
    assert HEAD_BRAIN_DICE_WARNING in problem
    # a good kept start: neither
    qc, warnings = run(0.80, -0.30)
    assert not [w for w in warnings if w["message"].startswith(
        (HEAD_BRAIN_DICE_WARNING, NO_START_FITS_ADVISORY))]  # fmt: skip
    assert qc["kept_masked_mi"] == pytest.approx(-0.30)


def test_first_start_masked_mi_is_scored_without_a_retry(tmp_path, monkeypatch):
    """A first start that needs no retry is still scored once by the masked MI (inside
    the first fixed mask, on its own affine), recorded as ``retry.masked_mi``; the check
    then writes it as ``kept_masked_mi`` and advises when it lies above the maximum."""
    from monkeybiz.workflows.anat import brainmask as bm
    from monkeybiz.workflows.anat.brainmask import NO_START_FITS_ADVISORY, check_brain_volume

    monkeypatch.chdir(tmp_path)
    calls, masked_calls = _head_retry_fakes(monkeypatch, iter([]))
    inputs = _retry_inputs(tmp_path, 70.0) | {
        "fixed_masks": ["dilated_mask.nii.gz", "b.nii.gz", "c.nii.gz"],
        "fixed_image": "tpl_T1w.nii.gz"}  # fmt: skip
    record = bm.retry_quick_registration(**inputs)[6]
    retry = record["retry"]
    assert calls == [] and retry["candidates"] == [] and retry["reasons"] == []
    assert retry["masked_mi"] == pytest.approx(-0.12)
    ((fixed, _, affine, mask, workdir),) = masked_calls
    assert (fixed, mask) == ("tpl_T1w.nii.gz", "dilated_mask.nii.gz")
    assert affine == inputs["forward_transforms"][0] and workdir.endswith("first")
    brain = _mask_ml(tmp_path / "brain.nii.gz", 70.0)
    for value, advised in ((-0.12, True), (-0.30, False)):
        start = {"start": "centre of mass", "retry": {**retry, "masked_mi": value}}
        qc_json, warnings_json = check_brain_volume(
            brain, [45, 100], search_start=start, max_masked_mi=-0.185)  # fmt: skip
        qc = json.loads(open(qc_json).read())
        warnings = json.loads(open(warnings_json).read())
        assert qc["kept_masked_mi"] == pytest.approx(value)
        assert any(w["message"].startswith(NO_START_FITS_ADVISORY)
                   for w in warnings) is advised  # fmt: skip


def test_check_brain_volume_keeps_the_start_record_of_a_kept_head_start(tmp_path, monkeypatch):
    """The head-registration start ran no search (``search_xfm`` None): the QC still
    records the start and its retry under ``initialisation_search``."""
    from monkeybiz.workflows.anat.brainmask import check_brain_volume

    monkeypatch.chdir(tmp_path)
    image = _mask_ml(tmp_path / "image.nii.gz", 70.0)
    start = {"start": "head registration", "mode": "head_cap", "offset_mm": [0, 0, 0],
             "retry": {"reasons": ["x"], "chosen": 1, "retry_won": True,
                       "candidates": [{}, {"start": "head registration"}]}}
    qc_json, _ = check_brain_volume(image, [45, 100], search_xfm=None, search_fixed=image,
                                    search_moving=image, search=search_settings_of_cfg(),
                                    search_start=start)  # fmt: skip
    found = json.loads(open(qc_json).read())["initialisation_search"]
    assert found == {"full_domain_mi": None, "start": start}


def test_orientation_check_ran_for_a_kept_retry_after_the_orientation_pose():
    """A kept head-registration or plain header start after a rotated header (the first
    start from the orientation check's pose) still reads as the check having run, so a
    failed extraction does not tell the user to rerun with --t1w-orientation auto; a
    header-mode run stays False."""
    from monkeybiz.workflows.anat.brainmask import PLAIN_HEADER_REASON, orientation_check_ran

    rotated = {"start": "orientation check pose", "reason": "orientation check rotated",
               "mode": "head_cap"}
    assert orientation_check_ran(rotated)
    candidates = [{"start": "orientation check pose"}, {"start": "head registration"},
                  {"start": "centre of mass"}]
    retry = {"reasons": ["x"], "candidates": candidates, "retry_won": True}
    head = {**rotated, "start": "head registration", "retry": {**retry, "chosen": 1}}
    plain = {"start": "centre of mass", "rotation_deg": 0.0, "reason": PLAIN_HEADER_REASON,
             "mode": "head_cap", "retry": {**retry, "chosen": 2}}
    assert orientation_check_ran(head) and orientation_check_ran(plain)
    # header mode (--t1w-orientation header): never, kept head start included
    header_candidates = [{"start": "centre of mass"}, {"start": "head registration"}]
    header = {"start": "head registration", "mode": "head_cap",
              "retry": {"reasons": ["x"], "candidates": header_candidates, "chosen": 1,
                        "retry_won": True}}
    assert not orientation_check_ran(header)
    assert not orientation_check_ran({"start": "centre of mass", "mode": "head_cap",
                                      "retry": {"candidates": []}})
    assert not orientation_check_ran(None)
