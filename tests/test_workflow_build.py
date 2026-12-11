"""Workflow construction tests (no execution)."""

from pathlib import Path

import numpy as np
import pytest
from nipype.interfaces.base import isdefined

from monkeybiz.conf import load_config
from monkeybiz.transforms.registry import CT, NMT, T1W, WorkflowOutput
from monkeybiz.utils.provenance import helper_source_hash
from monkeybiz.workflows.pet.petref import window_frames

CFG = load_config("cynomolgus")
#: The early-window PET reference (an option; the default is the whole-scan TWA).
WINDOW = CFG.with_overrides(**{"settings.petref.strategy": "twa-window"})


def _needs_template():
    from monkeybiz.utils.templates import template_path

    tpl = CFG.species.template
    try:
        template_path(CFG, tpl.t1w, tpl.registration_res_index)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


def test_anat_wf_builds():
    _needs_template()
    from monkeybiz.workflows.anat.base import OUTPUT_FIELDS, init_anat_preproc_wf

    wf = init_anat_preproc_wf(CFG, omp_nthreads=2)
    names = set(wf.list_node_names())
    expected = {
        "inputnode",
        "outputnode",
        "brain_extraction_wf.n4_initial",
        "brain_extraction_wf.template_lowres",
        "brain_extraction_wf.t1w_lowres",
        "brain_extraction_wf.head_cap_start",
        "brain_extraction_wf.init_search",
        "brain_extraction_wf.template_reg",
        "brain_extraction_wf.warp_mask",
        "brain_extraction_wf.quick_reg",
        "brain_extraction_wf.dilate_mask",
        "brain_extraction_wf.n4_masked",
        "brain_extraction_wf.apply_mask",
        "brain_extraction_wf.check_brain_volume",
        "normalisation_wf.registration",
        "normalisation_wf.t1w_std",
        "normalisation_wf.split_xfm",
        "normalisation_wf.jacobian",
        "normalisation_wf.jacobian_qc",
        "segmentation_wf.template_priors",
        "segmentation_wf.warp_priors",
        "segmentation_wf.warp_tissue_dseg",  # The template vessels
        "segmentation_wf.atropos",
        "segmentation_wf.select_segmentation",
        "write_warnings",
    }
    assert expected <= names, expected - names
    assert set(wf.get_node("outputnode").outputs.copyable_trait_names()) == set(OUTPUT_FIELDS)
    # Vessels from the template dseg (GenericLabel), label 4 of the tissue segmentation
    vessels = wf.get_node("segmentation_wf.warp_tissue_dseg").inputs
    assert vessels.interpolation == "GenericLabel"
    assert vessels.input_image.endswith("_desc-tissue_dseg.nii.gz")
    select = wf.get_node("segmentation_wf.select_segmentation").inputs
    assert (select.vessel_values, select.vessel_label) == ([5], 4)
    assert select.class_names == ["GM", "WM", "CSF"]
    priors = wf.get_node("segmentation_wf.template_priors").inputs
    assert priors.class_values == [[2, 3], [4], [1]]  # CSF without the vessels

    fwd, inv = wf.registry.get(T1W, NMT), wf.registry.get(NMT, T1W)
    assert len(wf.registry.transforms()) == 2
    for t, field in ((fwd, "anat2std_xfm"), (inv, "std2anat_xfm")):
        assert (t.kind, t.convention, t.invertible, t.label_safe) == (
            "nonlinear",
            "itk",
            False,
            True,
        )
        assert t.path == WorkflowOutput("outputnode", field)
    # The label path from the template to the T1w is the inverse composite, no inversion.
    assert wf.registry.compose_for_labels([NMT, T1W]) == [(inv.path, False)]


def test_registration_schedule_comes_from_config():
    _needs_template()
    from monkeybiz.workflows.anat.base import init_anat_preproc_wf

    norm = CFG.species.normalisation
    wf = init_anat_preproc_wf(CFG, omp_nthreads=3)
    reg = wf.get_node("normalisation_wf.registration")
    assert reg.inputs.transforms == ["Rigid", "Affine", "SyN"]
    assert reg.inputs.metric == ["MI", "MI", "CC"]
    # Dense sampling by default (mi_sampling_percentage 1): seed-independent.
    assert reg.inputs.sampling_strategy == ["None", "None", "None"]
    assert reg.inputs.shrink_factors == [list(norm.shrink_factors)] * 3
    assert reg.inputs.smoothing_sigmas == [list(norm.smoothing_sigmas)] * 3
    assert reg.inputs.write_composite_transform is True
    assert reg.inputs.float is True
    assert reg.inputs.num_threads == 3

    quick = wf.get_node("brain_extraction_wf.template_reg")
    n = len(norm.brain_extraction.affine_iterations)
    # The T1w is the moving image (the template's tight head field of view is
    # the metric domain), started from an antsAI search, with a rigid stage first.
    assert quick.inputs.transforms == ["Rigid", "Affine", "SyN"]
    assert quick.inputs.shrink_factors == [list(norm.shrink_factors[:n])] * 3
    assert quick.inputs.smoothing_sigmas == [list(norm.smoothing_sigmas[:n])] * 3
    assert Path(quick.inputs.fixed_image[0]).name.endswith("_T1w.nii.gz")
    bex_wf = wf.get_node("brain_extraction_wf")
    bex_edges = {(u.name, v.name): d["connect"] for u, v, d in bex_wf._graph.edges(data=True)}
    # the search result, after the orientation check's pose when there is one
    assert ("output_transform", "search_xfm") in bex_edges[("init_search", "initial_transforms")]
    assert ("start_xfms", "start_xfms") in bex_edges[("search_start", "initial_transforms")]
    assert ("out", "initial_moving_transform") in bex_edges[
        ("initial_transforms", "template_reg")
    ]
    # the search moves a copy cut around the head cap (after the pose start)
    assert ("search_start", "init_search") not in bex_edges
    assert {("moving_image", "moving_image"), ("start_xfms", "start_xfms"),
            ("start", "start_record")} <= set(
        bex_edges[("search_start", "head_cap_start")])  # fmt: skip
    assert ("search_image", "moving_image") in bex_edges[("head_cap_start", "init_search")]
    # the retry node after the quick registration: every consumer reads its outputs
    assert ("output_image", "template_mask") in bex_edges[("warp_mask", "quick_reg")]
    assert {("forward_transforms", "forward_transforms"),
            ("reverse_transforms", "reverse_transforms"),
            ("reverse_invert_flags", "reverse_invert_flags")} <= set(
        bex_edges[("template_reg", "quick_reg")])  # fmt: skip
    assert ("output_transform", "search_xfm") in bex_edges[("init_search", "quick_reg")]
    assert {("search_image", "search_image"), ("record", "search_start")} <= set(
        bex_edges[("head_cap_start", "quick_reg")])  # fmt: skip
    assert {("moving_image", "posed_moving"), ("start_xfms", "start_xfms")} <= set(
        bex_edges[("search_start", "quick_reg")])  # fmt: skip
    assert ("output_image", "n4_t1w") in bex_edges[("n4_initial", "quick_reg")]
    # the un-posed low-resolution T1w, for the plain header start of the retry
    assert ("output_image", "unposed_moving") in bex_edges[("t1w_lowres", "quick_reg")]
    assert ("output_image", "search_fixed") in bex_edges[("template_lowres", "quick_reg")]
    assert ("forward_transforms", "inlist") in bex_edges[("quick_reg", "init_xfm")]
    assert {("search_image", "search_moving"), ("search_start", "search_start"),
            ("search_xfm", "search_xfm"), ("template_mask", "template_mask")} <= set(
        bex_edges[("quick_reg", "check_brain_volume")])  # fmt: skip
    assert ("head_cap_start", "check_brain_volume") not in bex_edges
    assert ("init_search", "check_brain_volume") not in bex_edges
    assert ("template_reg", "init_xfm") not in bex_edges
    assert ("template_mask", "op1") in bex_edges[("quick_reg", "dilate_template")]
    assert ("template_mask", "template_mask") in bex_edges[("quick_reg", "outputnode")]
    assert ("reverse_transforms", "transforms") in bex_edges[("quick_reg", "warp_priors")]
    assert ("template_mask", "warped_mask") in bex_edges[("quick_reg", "refine_tissue")]
    assert ("template_mask", "template_mask") in bex_edges[("quick_reg", "brainmask_qc")]
    for consumer in ("warp_priors", "refine_tissue", "brainmask_qc", "dilate_template",
                     "outputnode"):
        assert ("template_reg", consumer) not in bex_edges, consumer
        assert ("warp_mask", consumer) not in bex_edges, consumer
    quick_reg = wf.get_node("brain_extraction_wf.quick_reg")
    init_species = norm.brain_extraction.initialisation
    assert quick_reg.inputs.retry_offsets_mm == [list(o) for o in init_species.retry_offsets_mm]
    assert quick_reg.inputs.volume_range_ml == list(CFG.species.brain_volume_ml_range)
    assert quick_reg.inputs.mode == "head_cap"
    assert quick_reg.inputs.registration_kwargs["transforms"] == ["Rigid", "Affine", "SyN"]
    assert "initial_moving_transform_com" not in quick_reg.inputs.registration_kwargs
    assert quick_reg.inputs.ai_kwargs["num_threads"] == 1
    assert isinstance(quick_reg.inputs.code_hash, str) and quick_reg.inputs.code_hash
    # the head/brain Dice and the head-registration start of a retry: the head affine
    assert ("out", "head_affine") in bex_edges[("head_init_xfm", "quick_reg")]
    assert ("out", "head_affine_xfm") in bex_edges[("head_init_xfm", "check_brain_volume")]
    assert quick_reg.inputs.min_head_brain_dice == 0.75
    assert quick_reg.inputs.fixed_image == quick.inputs.fixed_image[0]
    check_volume = wf.get_node("brain_extraction_wf.check_brain_volume")
    assert check_volume.inputs.min_head_brain_dice == 0.75
    assert check_volume.inputs.max_masked_mi == -0.185
    head_cap = wf.get_node("brain_extraction_wf.head_cap_start")
    assert head_cap.inputs.mode == "head_cap"
    assert head_cap.inputs.head_cap_depth_mm == 50 and head_cap.inputs.crop_radius_mm == 50
    # reruns when the helpers change (headcap.py, coreg.centre_of_mass_ras and save_like,
    # the ITK conversion)
    assert head_cap.inputs.code_hash == helper_source_hash(
        "monkeybiz.workflows.anat.headcap", "monkeybiz.workflows.pet.coreg",
        "monkeybiz.transforms.convert")  # fmt: skip
    # the fixed mask reruns when dilate_mm or save_like change
    fixed_mask = wf.get_node("brain_extraction_wf.fixed_mask")
    assert fixed_mask.inputs.code_hash == helper_source_hash(
        "monkeybiz.workflows.anat.brainmask", "monkeybiz.workflows.pet.coreg")  # fmt: skip
    orient = wf.get_node("brain_extraction_wf.t1w_orientation")
    assert orient.inputs.start == "head_cap"
    assert orient.inputs.head_cap_depth_mm == 50 and orient.inputs.crop_radius_mm == 50
    assert ("qc", "orientation_qc") in bex_edges[("t1w_orientation", "search_start")]
    assert ("search_start", "check_brain_volume") not in bex_edges
    assert ("output_image", "moving_image") in bex_edges[("n4_initial", "template_reg")]
    assert ("reverse_transforms", "transforms") in bex_edges[("template_reg", "warp_mask")]
    search = wf.get_node("brain_extraction_wf.init_search")
    init = norm.brain_extraction.initialisation
    assert search.inputs.transform == ("Rigid", norm.registration.linear_gradient_step)
    assert search.inputs.search_factor == (init.search_factor_deg, init.arc_fraction)
    assert search.inputs.metric[2:] == ("None", 1.0)  # dense: deterministic

    # The normalisation starts from the brain-extraction affine, not from the
    # centres of mass.
    assert not isdefined(reg.inputs.initial_moving_transform_com)
    edges = {(u.name, v.name): d["connect"] for u, v, d in wf._graph.edges(data=True)}
    assert ("outputnode.init_xfm", "inputnode.init_xfm") in edges[
        ("brain_extraction_wf", "normalisation_wf")
    ]
    norm_edges = {
        (u.name, v.name): d["connect"]
        for u, v, d in wf.get_node("normalisation_wf")._graph.edges(data=True)
    }
    (conn,) = [
        c for c in norm_edges[("inputnode", "registration")] if c[1] == "initial_moving_transform"
    ]
    assert conn[0][0] == "init_xfm"
    assert wf.get_node("brain_extraction_wf.init_xfm").inputs.index == [0]

    n4 = wf.get_node("brain_extraction_wf.n4_initial")
    assert n4.inputs.shrink_factor == norm.n4.shrink_factor
    assert n4.inputs.n_iterations == list(norm.n4.iterations)

    seg = wf.get_node("segmentation_wf.inputnode")
    assert seg.inputs.use_atropos is True
    no_atropos = init_anat_preproc_wf(CFG, use_atropos=False)
    assert no_atropos.get_node("segmentation_wf.inputnode").inputs.use_atropos is False


def test_quick_registration_fixed_mask_and_head_check():
    """The quick registration (and every retry of it) is restricted to the template brain
    mask dilated by fixed_mask_dilation_mm in every stage; an unmasked rigid plus affine
    registration from the same start feeds the head-versus-brain check."""
    _needs_template()
    from monkeybiz.utils.templates import template_path
    from monkeybiz.workflows.anat.base import init_anat_preproc_wf

    norm = CFG.species.normalisation
    tpl = CFG.species.template
    wf = init_anat_preproc_wf(CFG, omp_nthreads=2)
    bex_wf = wf.get_node("brain_extraction_wf")
    edges = {(u.name, v.name): d["connect"] for u, v, d in bex_wf._graph.edges(data=True)}
    fixed_mask = wf.get_node("brain_extraction_wf.fixed_mask")
    assert fixed_mask.inputs.dilation_mm == norm.brain_extraction.fixed_mask_dilation_mm
    assert fixed_mask.inputs.template_mask == str(
        template_path(CFG, tpl.brain_mask, tpl.registration_res_index))
    assert ("out_file", "mask") in edges[("fixed_mask", "fixed_masks")]
    template_reg = wf.get_node("brain_extraction_wf.template_reg")
    fixed_masks = wf.get_node("brain_extraction_wf.fixed_masks")
    assert fixed_masks.inputs.n_stages == len(template_reg.inputs.transforms) == 3
    assert ("out", "fixed_image_masks") in edges[("fixed_masks", "template_reg")]
    # every retry registers exactly like the first start: same parameters, same masks
    quick_reg = wf.get_node("brain_extraction_wf.quick_reg")
    assert ("out", "fixed_masks") in edges[("fixed_masks", "quick_reg")]
    from nipype.interfaces import ants

    kwargs = quick_reg.inputs.registration_kwargs
    retry = ants.Registration(**kwargs).inputs
    for key in kwargs:
        assert getattr(retry, key) == getattr(template_reg.inputs, key), key
    assert "fixed_image_masks" not in kwargs  # a run-time input, through fixed_masks
    # the unmasked head registration, from the quick registration's start
    head_reg = wf.get_node("brain_extraction_wf.head_reg")
    assert head_reg.inputs.transforms == ["Rigid", "Affine"]
    assert not isdefined(head_reg.inputs.fixed_image_masks)
    assert not isdefined(head_reg.inputs.fixed_image_mask)
    assert not isdefined(head_reg.inputs.moving_image_masks)
    assert not isdefined(head_reg.inputs.initial_moving_transform_com)
    assert head_reg.inputs.fixed_image == template_reg.inputs.fixed_image
    assert ("out", "initial_moving_transform") in edges[("initial_transforms", "head_reg")]
    assert ("output_image", "moving_image") in edges[("n4_initial", "head_reg")]
    assert ("forward_transforms", "inlist") in edges[("head_reg", "head_init_xfm")]
    assert ("out", "head_affine_xfm") in edges[("head_init_xfm", "check_brain_volume")]
    quick = wf.get_node("brain_extraction_wf.quick_reg")
    assert quick.inputs.template_mask_margin_frac == pytest.approx(0.1)
    check = wf.get_node("brain_extraction_wf.check_brain_volume")
    assert check.inputs.max_head_brain_det_ratio == pytest.approx(1.10)
    assert check.inputs.template_mask_margin_frac == pytest.approx(0.1)
    assert check.inputs.fixed_mask_dilation_mm == norm.brain_extraction.fixed_mask_dilation_mm
    assert check.inputs.template_brain_mask == fixed_mask.inputs.template_mask
    # the tighter cynomolgus ranges
    assert tuple(norm.brain_extraction.scale_range) == (0.8, 1.05)
    assert check.inputs.scale_range == [0.8, 1.05]
    assert CFG.species.brain_volume_ml_range[1] == 90


def test_anat_reports_search_start_panel(synthetic_bids, tmp_path):
    """The search-start panel is drawn with the template mask (a fresh run, or reused
    anatomy that has one), fed the anatomical QC files; not without the template mask."""
    _needs_template()
    from monkeybiz.interfaces.bids import SinkContext
    from monkeybiz.workflows.reports import init_anat_reports_wf

    ctx = SinkContext(output_dir=tmp_path / "out")
    t1w = "sub-01/anat/sub-01_T1w.nii.gz"
    wf = init_anat_reports_wf(CFG, ctx=ctx, t1w=t1w)
    edges = {(u.name, v.name): d["connect"] for u, v, d in wf._graph.edges(data=True)}
    assert {("t1w_preproc", "t1w"), ("template_mask", "template_mask"),
            ("anat_qc", "qc_files")} <= set(edges[("inputnode", "search_start_rpt")])
    assert ("out_report", "in_file") in edges[("search_start_rpt", "ds_report_searchstart")]
    wf = init_anat_reports_wf(CFG, ctx=ctx, t1w=t1w, with_template_mask=False)
    assert "search_start_rpt" not in wf.list_node_names()
    # a run connects the anatomical workflow's QC files to the panel
    run = _build_run(synthetic_bids, tmp_path)
    anat = run.get_node("sub_01_wf.anat_wf")
    edges = {(u.name, v.name): d["connect"] for u, v, d in anat._graph.edges(data=True)}
    assert ("outputnode.qc_json", "inputnode.anat_qc") in edges[("anat_preproc_wf",
                                                                  "anat_reports_wf")]


def test_anat_reports_vertex_panel(tmp_path):
    """The vertex panel (final and template masks at the top of the brain) is drawn only
    with the template mask."""
    _needs_template()
    from monkeybiz.interfaces.bids import SinkContext
    from monkeybiz.workflows.reports import init_anat_reports_wf

    ctx = SinkContext(output_dir=tmp_path / "out")
    t1w = "sub-01/anat/sub-01_T1w.nii.gz"
    wf = init_anat_reports_wf(CFG, ctx=ctx, t1w=t1w)
    edges = {(u.name, v.name): d["connect"] for u, v, d in wf._graph.edges(data=True)}
    assert {("t1w_preproc", "t1w"), ("t1w_mask", "brain_mask"),
            ("template_mask", "template_mask")} <= set(edges[("inputnode", "vertex_rpt")])
    assert ("out_report", "in_file") in edges[("vertex_rpt", "ds_report_vertex")]
    wf = init_anat_reports_wf(CFG, ctx=ctx, t1w=t1w, with_template_mask=False)
    assert "vertex_rpt" not in wf.list_node_names()


def test_search_start_mode_and_the_pet_search():
    """``initialisation.start`` sets the head-cap node's mode; the PETref to T1w search
    without a CT shares the block but keeps its centre-of-mass start (no head-cap node)."""
    _needs_template()
    from monkeybiz.workflows.anat.brainmask import init_brain_extraction_wf
    from monkeybiz.workflows.pet.coreg import init_pet_coreg_wf

    com = CFG.with_overrides(
        **{"species.normalisation.brain_extraction.initialisation.start": "centre_of_mass"}
    )
    for cfg, mode in ((CFG, "head_cap"), (com, "centre_of_mass")):
        bex = init_brain_extraction_wf(cfg)
        assert bex.get_node("head_cap_start").inputs.mode == mode
        assert bex.get_node("t1w_orientation").inputs.start == mode
    pet = init_pet_coreg_wf(CFG, False, pet_voxel_mm=1.5)
    assert "head_cap_start" not in pet.list_node_names()
    edges = {(u.name, v.name): d["connect"] for u, v, d in pet._graph.edges(data=True)}
    assert edges[("petref_lowres", "init_search")] == [("output_image", "moving_image")]


def test_atlases_wf_builds():
    _needs_template()
    from monkeybiz.conf import resolve_lut
    from monkeybiz.transforms.registry import TransformRegistry
    from monkeybiz.workflows.anat.atlases import OUTPUT_FIELDS, init_atlases_wf
    from monkeybiz.workflows.anat.base import init_anat_preproc_wf

    anat = init_anat_preproc_wf(CFG)
    wf = init_atlases_wf(CFG, ["SARM2", "tissue", "CHARM2"], anat.registry, omp_nthreads=2)
    assert set(wf.get_node("outputnode").outputs.copyable_trait_names()) == set(OUTPUT_FIELDS)
    assert not hasattr(wf, "registry")  # a consumer registers nothing

    warp = wf.get_node("warp_atlases")
    assert warp.inputs.interpolation == "GenericLabel"
    assert warp.inputs.invert_transform_flags == [False]
    assert warp.inputs.num_threads == 2
    assert warp.inputs.output_image == [
        "desc-preproc_seg-SARM2_dseg.nii.gz",
        "desc-preproc_seg-CHARM2_dseg.nii.gz",
    ]
    res = CFG.species.template.atlas_res_index
    assert [p.split("/")[-1] for p in warp.inputs.input_image] == [
        f"tpl-NMT31Sym_res-{res}_atlas-SARM_desc-level2_dseg.nii.gz",
        f"tpl-NMT31Sym_res-{res}_atlas-CHARM_desc-level2_dseg.nii.gz",
    ]
    # The transform list comes from inputnode.std2anat_xfm through connect_chain's Merge.
    merge = wf.get_node("warp_atlases_xfms")
    edges = {(u.name, v.name): d["connect"] for u, v, d in wf._graph.edges(data=True)}
    assert ("std2anat_xfm", "in1") in edges[("inputnode", "warp_atlases_xfms")]
    assert ("out", "transforms") in edges[(merge.name, "warp_atlases")]
    assert ("t1w_preproc", "reference_image") in edges[("inputnode", "warp_atlases")]
    assert ("dseg", "subject_dseg") in edges[("inputnode", "collect_atlases")]

    collect = wf.get_node("collect_atlases")
    assert collect.inputs.labels == ["SARM2", "tissue", "CHARM2"]
    assert collect.inputs.luts == [
        str(resolve_lut(f"luts/{lab}.tsv")) for lab in ("SARM2", "tissue", "CHARM2")
    ]
    assert wf.get_node("morph").inputs.out_tsv == [
        f"desc-preproc_seg-{lab}_morph.tsv" for lab in ("SARM2", "tissue", "CHARM2")
    ]
    # The tissue table's wholebrain row, from the brain mask
    assert wf.get_node("morph").inputs.add_wholebrain == [False, True, False]
    assert ("brain_mask", "brain_mask") in edges[("inputnode", "morph")]

    # Only the subject atlas: nothing to warp.
    tissue_only = init_atlases_wf(CFG, ["tissue"], anat.registry)
    assert "warp_atlases" not in tissue_only.list_node_names()

    with pytest.raises(ValueError, match="Unknown atlas"):
        init_atlases_wf(CFG, ["NOPE"], anat.registry)
    with pytest.raises(LookupError):  # no NMT -> T1w transform registered
        init_atlases_wf(CFG, ["SARM2"], TransformRegistry())


def test_refmasks_wf_builds():
    _needs_template()
    from monkeybiz.workflows.anat.base import init_anat_preproc_wf
    from monkeybiz.workflows.anat.refmasks import (
        OUTPUT_FIELDS,
        init_refmasks_wf,
        required_atlases,
    )

    anat = init_anat_preproc_wf(CFG)
    refs = CFG.default_reference_regions
    assert refs == ["cerebellum", "wholegm", "semiovale", "lowspillwm"]
    # Atlases needed for masks only (not in the default --seg list) are warped here.
    # The semiovale recipe has no cerebrum atlas; lowspillwm's structures are the
    # subject GM and the level-1 CHARM and SARM labels.
    assert required_atlases(CFG, refs) == ["SARM3", "tissue", "CHARM1", "SARM1"]
    assert not {"SARM3", "CHARM1", "SARM1"} & set(CFG.default_atlases)

    wf = init_refmasks_wf(CFG, refs, anat.registry)
    assert set(wf.get_node("outputnode").outputs.copyable_trait_names()) == set(OUTPUT_FIELDS)
    warp = wf.get_node("warp_labels")
    assert warp.inputs.interpolation == "GenericLabel"
    assert warp.inputs.invert_transform_flags == [False]
    assert warp.inputs.output_image == [f"space-T1w_seg-{a}_dseg.nii.gz"
                                        for a in ("SARM3", "CHARM1", "SARM1")]  # fmt: skip
    build = wf.get_node("make_refmasks")
    assert build.inputs.image_keys == ["SARM3", "CHARM1", "SARM1"]
    lowspill = dict(build.inputs.refs)["lowspillwm"]
    assert (lowspill["psf_fwhm_mm"], lowspill["max_spill_frac"]) == (3.0, 0.15)
    # The superior cut is made in template space and warped like a label image.
    supra = wf.get_node("supraventricular_mask")
    ventricles = CFG.species.template.ventricle_mask
    assert supra.inputs.ventricle_mask.endswith(f"_{ventricles}.nii.gz")
    warp_supra = wf.get_node("warp_supraventricular")
    assert warp_supra.inputs.interpolation == "GenericLabel"
    edges = {(u.name, v.name): d["connect"] for u, v, d in wf._graph.edges(data=True)}
    assert ("out", "input_image") in edges[("supraventricular_mask", "warp_supraventricular")]
    assert ("output_image", "superior_mask") in edges[("warp_supraventricular", "make_refmasks")]
    assert ("top_z", "superior_cut_z_mm") in edges[("supraventricular_mask", "make_refmasks")]
    assert build.inputs.subject_labels == ["tissue"]
    assert build.inputs.wm_index == 1  # luts/tissue.tsv: 1 GM, 2 WM, 3 CSF
    assert build.inputs.mask_names == [f"label-{r}_desc-ref_mask.nii.gz" for r in refs]
    assert build.inputs.morph_names == [f"label-{r}_desc-ref_morph.tsv" for r in refs]
    semiovale = dict(build.inputs.refs)["semiovale"]
    # the definition without its methods-text description (never a node input)
    assert semiovale == {k: v for k, v in CFG.species.reference_regions.semiovale.to_dict().items()
                         if k != "description"}  # fmt: skip

    # lowspillwm alone: no superior cut, its two template atlases warped.
    alone = init_refmasks_wf(CFG, ["lowspillwm"], anat.registry)
    assert "supraventricular_mask" not in alone.list_node_names()
    assert alone.get_node("make_refmasks").inputs.image_keys == ["CHARM1", "SARM1"]

    # wholegm alone needs no template image.
    gm_only = init_refmasks_wf(CFG, ["wholegm"], anat.registry)
    assert "warp_labels" not in gm_only.list_node_names()
    with pytest.raises(ValueError, match="Unknown reference region"):
        init_refmasks_wf(CFG, ["nope"], anat.registry)


def test_label_chain_rejects_unsafe_transforms():
    from pathlib import Path

    from monkeybiz.transforms.registry import NotLabelSafe, Transform, TransformRegistry
    from monkeybiz.workflows.anat.atlases import std2anat_label_chain

    registry = TransformRegistry()
    registry.add(
        Transform(
            src=NMT,
            dst=T1W,
            path=Path("x.h5"),
            kind="nonlinear",
            convention="itk",
            invertible=False,
            label_safe=False,
        )
    )
    with pytest.raises(NotLabelSafe):
        std2anat_label_chain(registry)


# --------------------------------------------------------------------------------------
# PET workflows. The factories read the PET file at build time, so they use the
# synthetic dataset (built once per session, about 2 s).
# --------------------------------------------------------------------------------------


def _pet(synthetic_bids):
    import json

    pet = next((synthetic_bids / "sub-01" / "ses-01" / "pet").glob("*_pet.nii.gz"))
    return pet, json.loads(pet.with_name(pet.name.replace(".nii.gz", ".json")).read_text())


def _hmc_registry_ok(wf):
    from monkeybiz.transforms.registry import PETORIG, PETREF

    assert len(wf.registry.transforms()) == 1
    t = wf.registry.get(PETORIG, PETREF)
    assert (t.kind, t.convention, t.label_safe) == ("per-frame-rigid", "itk", False)
    assert t.path == WorkflowOutput("outputnode", "hmc_xforms")
    # A per-frame file can never reach antsApplyTransforms through the registry.
    with pytest.raises(ValueError, match="per-frame-rigid"):
        wf.registry.compose([PETORIG, PETREF])


def test_hmc_wf_builds_enabled(synthetic_bids):
    from monkeybiz.workflows.pet.hmc import OUTPUT_FIELDS, init_hmc_wf

    pet, meta = _pet(synthetic_bids)
    cfg = CFG.with_overrides(
        **{
            "settings.hmc.engine": "freesurfer",
            "settings.hmc.threshold_frac": 0.3,
            "settings.hmc.fwhm_mm": 4.0,
        }
    )
    wf = init_hmc_wf(cfg, True, pet_file=pet, metadata=meta, omp_nthreads=3)
    names = set(wf.list_node_names())
    expected = {
        "inputnode",
        "outputnode",
        "validate_pet",
        "motion_params",
        "hmc_json",
        "warnings_json",
        "pet_hmc_wf.split_frames",
        "pet_hmc_wf.smooth",
        "pet_hmc_wf.thresh",
        "pet_hmc_wf.est_robust_hmc",
        "pet_hmc_wf.convert_lta2itk",
    }
    assert expected <= names, expected - names
    assert "identity_xforms" not in names
    assert set(wf.get_node("outputnode").outputs.copyable_trait_names()) == set(OUTPUT_FIELDS)
    assert wf.get_node("pet_hmc_wf.thresh").inputs.thresh == pytest.approx(30.0)
    assert wf.get_node("pet_hmc_wf.smooth").inputs.fwhm == 4.0
    assert wf.get_node("pet_hmc_wf.est_robust_hmc").inputs.num_threads == 3
    info = wf.get_node("hmc_json").inputs.data
    assert info["hmc_applied"] is True
    # protocol start 120 s: frame 7 (120 to 180 s, midpoint 150 s) is the first estimated
    assert info["first_estimated_frame"] == 7
    assert wf.get_node("warnings_json").inputs.data == []
    _hmc_registry_ok(wf)


def test_hmc_wf_builds_ants_engine(synthetic_bids):
    """hmc.engine ants: the ANTs workflow in place of PETPrep's, same fields and registry."""
    from nipype.interfaces import ants

    from monkeybiz.workflows.pet.hmc import OUTPUT_FIELDS, init_hmc_wf

    pet, meta = _pet(synthetic_bids)
    cfg = CFG.with_overrides(
        **{
            "settings.hmc.engine": "ants",
            "settings.hmc.threshold_frac": 0.3,
            "settings.hmc.fwhm_mm": 4.0,
            "settings.hmc.ants.iterations": 2,
        }
    )
    wf = init_hmc_wf(cfg, True, pet_file=pet, metadata=meta, omp_nthreads=3)
    names = set(wf.list_node_names())
    expected = {
        "inputnode", "outputnode", "validate_pet", "split_frames", "select_frames",
        "preprocess", "init_template", "register_1", "update_template_1", "register_2",
        "update_template_2", "finalise", "motion_params", "collect_qc", "qc_outputs",
        "template_mask_1", "template_mask_2", "scale_frames",
    }  # fmt: skip
    assert names == expected, names ^ expected
    assert set(wf.get_node("outputnode").outputs.copyable_trait_names()) == set(OUTPUT_FIELDS)
    # Frames 7 to 12 are estimated (protocol start 120 s); the early ones get frame 7's.
    assert wf.get_node("select_frames").inputs.index == list(range(6, 12))
    assert wf.get_node("finalise").inputs.start_idx == 6
    assert wf.get_node("preprocess").inputs.threshold_frac == pytest.approx(0.3)
    assert wf.get_node("preprocess").inputs.fwhm_mm == 4.0
    for i in (1, 2):
        reg = wf.get_node(f"register_{i}")
        assert isinstance(reg.interface, ants.Registration)
        assert reg.inputs.num_threads == 1 and reg.n_procs == 1  # frames run in parallel
        assert reg.inputs.metric == ["MI"] and reg.inputs.transforms == ["Rigid"]
        assert reg.inputs.sampling_strategy == ["None"]  # dense: seed-independent
        assert reg.inputs.number_of_iterations == [[1000, 500, 250]]
    # the second pass starts from the first pass's transforms and template (and its mask)
    edges = {(u.name, v.name) for u, v in wf._graph.edges()}
    assert {("update_template_1", "register_2"), ("update_template_1", "template_mask_2"),
            ("preprocess", "scale_frames"), ("scale_frames", "register_1"),
            ("preprocess", "init_template"), ("scale_frames", "init_template"),
            ("template_mask_2", "register_2"), ("init_template", "template_mask_1")} <= edges
    assert wf.get_node("template_mask_1").inputs.dilation_mm == 6.0
    # every pass but the last moves the transforms to the mean head position
    assert wf.get_node("update_template_1").inputs.recentre is True
    assert wf.get_node("update_template_2").inputs.recentre is False
    unmasked = init_hmc_wf(
        cfg.with_overrides(**{"settings.hmc.ants.mask_dilation_mm": None}), True,
        pet_file=pet, metadata=meta,
    )  # fmt: skip
    assert not any(n.startswith("template_mask") for n in unmasked.list_node_names())
    # No FreeSurfer or FSL interface anywhere in the graph.
    for node in wf._graph.nodes():
        module = type(node.interface).__module__
        assert not module.startswith(("nipype.interfaces.freesurfer", "nipype.interfaces.fsl"))
    info = wf.get_node("qc_outputs").inputs.info
    assert info["hmc_applied"] is True and info["engine"] == "ants"
    assert info["first_estimated_frame"] == 7 and info["ants"]["iterations"] == 2
    assert info["n_passes"] == 2 and "repeated for 2 iterations" in wf.__desc__
    assert info["fixed_by_memory_policy"] is False and info["fixed_frame_warning"] is None
    # --petref template takes the last pass's preprocessed template, the
    # raw-frame mean (finalise) stays the grid the series is resampled onto
    assert ("template", "template") in wf._graph.get_edge_data(
        wf.get_node("update_template_2"), wf.get_node("outputnode"))["connect"]
    assert ("petref", "petref") in wf._graph.get_edge_data(
        wf.get_node("finalise"), wf.get_node("outputnode"))["connect"]
    _hmc_registry_ok(wf)

    fixed = init_hmc_wf(
        cfg.with_overrides(**{"settings.hmc.init_frame_fix": True, "settings.hmc.init_frame": 2}),
        True, pet_file=pet, metadata=meta,
    )  # fmt: skip
    assert "register_2" not in fixed.list_node_names()  # --fixtp --noit: one pass
    assert fixed.get_node("init_template").inputs.init_frame == 2
    with pytest.raises(ValueError, match="init_frame"):
        init_hmc_wf(cfg.with_overrides(**{"settings.hmc.init_frame": 6}), True,
                    pet_file=pet, metadata=meta)  # fmt: skip


def test_hmc_ants_ignores_the_memory_policy(synthetic_bids, monkeypatch):
    """PETPrep's memory policy (more than 40 selected frames) fixes
    the frame of the FreeSurfer engine only, with its warning; the ANTs engine iterates,
    warns not, and records the policy's decision in hmc.json for information."""
    import petprep.workflows.pet.hmc as petprep_hmc

    from monkeybiz.workflows.pet.hmc import init_hmc_wf

    real = petprep_hmc.plan_hmc_resource_policy

    def limited(*args, **kwargs):  # the policy PETPrep plans for 48 selected frames
        return {**real(*args, **kwargs), "auto_limited": True, "fixed_frame": True,
                "reason": "48 selected frames"}  # fmt: skip

    monkeypatch.setattr(petprep_hmc, "plan_hmc_resource_policy", limited)
    pet, meta = _pet(synthetic_bids)
    cfg = CFG.with_overrides(**{"settings.hmc.engine": "ants"})
    n_iter = cfg.settings.hmc.ants.iterations
    assert cfg.settings.hmc.init_frame_fix is False and n_iter > 1
    wf = init_hmc_wf(cfg, True, pet_file=pet, metadata=meta)
    assert f"register_{n_iter}" in wf.list_node_names()
    info = wf.get_node("qc_outputs").inputs.info
    assert info["fixed_frame"] is False and info["n_passes"] == n_iter
    assert info["fixed_by_memory_policy"] is False and info["fixed_frame_warning"] is None
    assert info["freesurfer_memory_policy"]["would_fix_frame"] is True
    assert info["freesurfer_memory_policy"]["reason"] == "48 selected frames"
    assert not [w for w in wf.get_node("qc_outputs").inputs.warnings if w["stage"] == "hmc"]
    assert f"repeated for {n_iter} iterations in total" in wf.__desc__
    assert "kept fixed" not in wf.__desc__

    # the FreeSurfer engine follows the policy (PETPrep's own behaviour) and says so
    fs = init_hmc_wf(cfg.with_overrides(**{"settings.hmc.engine": "freesurfer"}), True,
                     pet_file=pet, metadata=meta)  # fmt: skip
    fs_info = fs.get_node("hmc_json").inputs.data
    assert fs_info["fixed_by_memory_policy"] is True and fs_info["fixed_frame"] is True
    guard = fs_info["fixed_frame_warning"]
    assert "memory policy fixed the initial frame (48 selected frames)" in guard
    assert "the FreeSurfer engine made one pass" in guard
    assert "The ANTs engine (--hmc-engine ants, the default) iterates" in guard
    assert "docs/usage.md" in guard and "provisional" not in guard

    # an explicit --hmc-init-frame-fix still gives the ANTs engine one pass
    fixed = init_hmc_wf(cfg.with_overrides(**{"settings.hmc.init_frame_fix": True}), True,
                        pet_file=pet, metadata=meta)  # fmt: skip
    assert fixed.get_node("qc_outputs").inputs.info["n_passes"] == 1
    # memory_policy off: the policy is not consulted, nothing recorded
    off = init_hmc_wf(cfg.with_overrides(**{"settings.hmc.memory_policy": "off"}), True,
                      pet_file=pet, metadata=meta)  # fmt: skip
    off_info = off.get_node("qc_outputs").inputs.info
    assert off_info["n_passes"] == n_iter and "freesurfer_memory_policy" not in off_info


def test_hmc_wf_builds_disabled(synthetic_bids):
    from monkeybiz.workflows.pet.hmc import OUTPUT_FIELDS, init_hmc_wf

    pet, meta = _pet(synthetic_bids)
    wf = init_hmc_wf(CFG, False, pet_file=pet, metadata=meta)
    names = set(wf.list_node_names())
    assert {"identity_xforms", "reference", "motion_params", "hmc_json"} <= names
    assert not any(n.startswith("pet_hmc_wf") for n in names)
    assert set(wf.get_node("outputnode").outputs.copyable_trait_names()) == set(OUTPUT_FIELDS)
    # the default strategy 'twa' with HMC off: the whole series, no frame selection
    reference = wf.get_node("reference")
    assert reference.inputs.strategy == "twa"
    assert not isdefined(reference.inputs.frames)
    info = wf.get_node("hmc_json").inputs.data
    assert info["hmc_applied"] is False and info["petref_strategy"] == "twa"
    # 'twa-window' with HMC off: the frames of the 0 to 5 min window
    window = init_hmc_wf(WINDOW, False, pet_file=pet, metadata=meta)
    assert window.get_node("reference").inputs.strategy == "twa-window"
    assert window.get_node("reference").inputs.frames == window_frames(meta, [0, 5])[0]
    assert window.get_node("hmc_json").inputs.data["petref_strategy"] == "twa-window"
    auto = init_hmc_wf(
        CFG.with_overrides(**{"settings.petref.strategy": "auto"}), False, pet_file=pet,
        metadata=meta,
    )  # fmt: skip
    # 'auto' with HMC off: PETPrep's template candidate, the TWA
    assert auto.get_node("reference").inputs.strategy == "twa"
    _hmc_registry_ok(wf)

    tpl = init_hmc_wf(
        CFG.with_overrides(**{"settings.petref.strategy": "template"}),
        False,
        pet_file=pet,
        metadata=meta,
    )
    assert tpl.get_node("warnings_json").inputs.data[0]["stage"] == "hmc"


def test_native_wf_builds(synthetic_bids):
    from monkeybiz import config
    from monkeybiz.utils.bids import make_layout
    from monkeybiz.workflows.pet.native import init_native_wf

    pet, meta = _pet(synthetic_bids)
    config.reset()  # other tests may have left a layout behind
    try:
        with pytest.raises(RuntimeError, match="layout"):
            init_native_wf(CFG, pet_file=pet)
        config.execution.layout = make_layout(synthetic_bids)
        wf = init_native_wf(CFG, pet_file=pet, omp_nthreads=2)
    finally:
        config.reset()
    assert {"validate_pet", "petref_pet", "inputnode", "outputnode"} <= set(wf.list_node_names())
    assert set(wf.get_node("inputnode").inputs.copyable_trait_names()) >= {"petref", "motion_xfm"}
    assert wf.get_node("outputnode").inputs.metadata["Units"] == meta["Units"]
    resample = wf.get_node("petref_pet")
    assert (resample.inputs.order, resample.inputs.mode, resample.inputs.prefilter) == (
        3,
        "nearest",
        True,
    )


def test_petref_wf_builds(synthetic_bids):
    from monkeybiz.workflows.pet.petref import init_petref_wf

    _, meta = _pet(synthetic_bids)
    # With HMC on the default petref is still the whole-scan TWA (the HMC template is
    # only the motion reference); 'template' selects the HMC template itself.
    default_on = init_petref_wf(CFG, hmc_enabled=True, metadata=meta)
    assert default_on.get_node("petref_json").inputs.data["strategy_used"] == "twa"
    # the reference is the TWA itself: no second image for the frame check
    assert "twa" not in default_on.list_node_names()
    assert default_on.get_node("reference").inputs.strategy == "twa"
    assert "mean of all frames of the motion-corrected series" in default_on.__desc__
    on = init_petref_wf(
        CFG.with_overrides(**{"settings.petref.strategy": "template"}),
        hmc_enabled=True,
        metadata=meta,
    )
    assert on.get_node("petref_json").inputs.data["strategy_used"] == "template"
    assert on.get_node("reference").interface.__class__.__name__ == "IdentityInterface"
    # No PET-intensity brain mask: the workflow builds the reference image only.
    assert "brain_mask" not in on.list_node_names()
    assert set(on.get_node("outputnode").outputs.copyable_trait_names()) == {
        "petref", "twa", "petref_json", "warnings_json"
    }  # fmt: skip

    window = init_petref_wf(WINDOW, hmc_enabled=False, metadata=meta)
    assert "twa" in window.list_node_names()  # the frame check's whole-scan TWA
    data = window.get_node("petref_json").inputs.data
    assert data["strategy_used"] == "twa-window" and data["window_min"] == [0.0, 5.0]
    assert window.get_node("reference").inputs.frames == data["frames_used"]
    assert data["frames_used"] == window_frames(meta, [0, 5])[0]
    assert window.get_node("warnings_json").inputs.data == []
    late = init_petref_wf(
        WINDOW.with_overrides(**{"settings.petref.window_min": [500, 600]}),
        hmc_enabled=False,
        metadata=meta,
    )
    (warning,) = late.get_node("warnings_json").inputs.data
    assert warning["stage"] == "petref" and "first frame" in warning["message"]
    assert late.get_node("reference").inputs.frames == [0]

    off = init_petref_wf(
        CFG.with_overrides(**{"settings.petref.strategy": "sum"}),
        hmc_enabled=False,
        metadata=meta,
        mem_gb=3.5,
    )
    assert off.get_node("reference").inputs.strategy == "sum"
    assert off.get_node("reference").mem_gb == 3.5
    assert off.get_node("warnings_json").inputs.data == []


def test_confounds_wf_builds(synthetic_bids, tmp_path):
    from monkeybiz.workflows.pet.confounds import INPUT_FIELDS, OUTPUT_FIELDS, init_confounds_wf

    pet, _ = _pet(synthetic_bids)
    wf = init_confounds_wf(CFG, pet_file=pet)
    assert set(wf.get_node("inputnode").inputs.copyable_trait_names()) == set(INPUT_FIELDS)
    assert set(wf.get_node("outputnode").outputs.copyable_trait_names()) == set(OUTPUT_FIELDS)
    assert wf.get_node("pet_confs_wf.fdisp").inputs.radius == CFG.species.head_radius_mm
    spikes = wf.get_node("pet_confs_wf.spike_regressors")
    assert spikes.inputs.fd_thresh == CFG.settings.fd_threshold_mm
    assert spikes.inputs.dvars_thresh == CFG.settings.dvars_threshold
    # No confound-correlation figure: PETPrep's plot and sink are gone.
    names = wf.list_node_names()
    assert not any(n.endswith(("conf_corr_plot", "ds_report_conf_corr")) for n in names)
    fin = wf.get_node("finalise_confounds")
    assert fin.inputs.head_radius_mm == CFG.species.head_radius_mm
    # No methods paragraph (PETPrep's describes CompCor and crown regressors)
    from monkeybiz.utils.boilerplate import visit_desc

    assert wf.get_node("pet_confs_wf").__desc__ is None
    assert "CompCor" not in visit_desc(wf) and "confounding" not in visit_desc(wf)


# --------------------------------------------------------------------------------------
# Atlases into PET space and TACs.
# --------------------------------------------------------------------------------------


def _coreg_registry():
    from monkeybiz.workflows.pet.coreg import coreg_registry

    return coreg_registry("outputnode", "petref2anat_xfm", "anat2petref_xfm")


def test_atlases_to_pet_wf_builds():
    from monkeybiz.workflows.pet.atlases_to_pet import (
        INPUT_FIELDS,
        OUTPUT_FIELDS,
        init_atlases_to_pet_wf,
    )

    labels, refs = ["SARM2", "tissue", "CHARM3"], ["cerebellum", "wholegm"]
    wf = init_atlases_to_pet_wf(CFG, labels, refs, _coreg_registry(), omp_nthreads=2)
    assert set(wf.get_node("inputnode").inputs.copyable_trait_names()) == set(INPUT_FIELDS)
    assert set(wf.get_node("outputnode").outputs.copyable_trait_names()) == set(OUTPUT_FIELDS)
    assert not hasattr(wf, "registry")  # a consumer registers nothing

    warp = wf.get_node("warp_labels")
    assert type(warp.interface).__name__ == "FixHeaderApplyTransforms"
    assert warp.inputs.interpolation == "GenericLabel"
    assert warp.inputs.invert_transform_flags == [False]
    assert warp.inputs.num_threads == 2
    assert warp.inputs.output_image == [
        "desc-preproc_seg-SARM2_dseg.nii.gz",
        "desc-preproc_seg-tissue_dseg.nii.gz",
        "desc-preproc_seg-CHARM3_dseg.nii.gz",
        "label-cerebellum_desc-ref_mask.nii.gz",
        "label-wholegm_desc-ref_mask.nii.gz",
        "desc-anatbrain_mask.nii.gz",  # tissue is a --seg atlas: warped once, reused
    ]
    assert wf.get_node("gather_label_images").inputs.include_tissue is False
    assert wf.get_node("coverage").inputs.tissue_index == 1
    edges = {(u.name, v.name): d["connect"] for u, v, d in wf._graph.edges(data=True)}
    assert ("t1w2petref_xfm", "in1") in edges[("inputnode", "warp_labels_xfms")]
    assert ("out", "transforms") in edges[("warp_labels_xfms", "warp_labels")]
    assert ("petref", "reference_image") in edges[("inputnode", "warp_labels")]
    assert ("t1w_dseg", "t1w_dseg") in edges[("inputnode", "gather_label_images")]
    assert ("tissue_dseg", "tissue_dseg_pet") in edges[("coverage", "outputnode")]

    cov = wf.get_node("coverage")
    assert cov.inputs.min_frac == CFG.settings.coverage_min_frac
    assert cov.inputs.min_voxels == CFG.settings.min_pet_voxels
    rev = CFG.species.template.revision
    assert cov.inputs.atlas_meta == [
        {"Atlas": "SARM", "AtlasLevel": 2, "TemplateRevision": rev},
        {"Atlas": "tissue", "AtlasLevel": None, "TemplateRevision": rev},
        {"Atlas": "CHARM", "AtlasLevel": 3, "TemplateRevision": rev},
    ]
    assert [m["AtlasLevel"] for m in cov.inputs.ref_meta] == [3, None]  # SARM3, tissue

    # The tissue segmentation is carried over even when tissue is not a --seg atlas.
    no_refs = init_atlases_to_pet_wf(CFG, ["CHARM2"], [], _coreg_registry())
    assert no_refs.get_node("warp_labels").inputs.output_image == [
        "desc-preproc_seg-CHARM2_dseg.nii.gz",
        "desc-tissue_dseg.nii.gz",
        "desc-anatbrain_mask.nii.gz",
    ]
    with pytest.raises(ValueError, match="Unknown reference region"):
        init_atlases_to_pet_wf(CFG, ["tissue"], ["nope"], _coreg_registry())
    with pytest.raises(ValueError, match="Unknown atlas"):
        init_atlases_to_pet_wf(CFG, ["NOPE"], [], _coreg_registry())


def test_atlases_to_pet_label_chain_checks():
    from pathlib import Path

    from monkeybiz.transforms.registry import (
        PETREF,
        NotLabelSafe,
        Transform,
        TransformNotFound,
        TransformRegistry,
    )
    from monkeybiz.workflows.pet.atlases_to_pet import t1w2petref_label_chain

    assert t1w2petref_label_chain(_coreg_registry()) == [
        (WorkflowOutput("inputnode", "t1w2petref_xfm"), False)
    ]
    with pytest.raises(TransformNotFound):
        t1w2petref_label_chain(TransformRegistry())

    def only(**kw):
        registry = TransformRegistry()
        base = dict(path=Path("x.txt"), convention="itk", invertible=True, label_safe=True)
        registry.add(Transform(**{**base, **kw}))
        return registry

    # Only the forward coreg registered: the chain would need an inversion.
    with pytest.raises(ValueError, match="forward linear"):
        t1w2petref_label_chain(only(src=PETREF, dst=T1W, kind="rigid"))
    # --coreg-dof affine: an affine coregistration carries the labels too.
    assert t1w2petref_label_chain(only(src=T1W, dst=PETREF, kind="affine")) == [
        (WorkflowOutput("inputnode", "t1w2petref_xfm"), False)
    ]
    with pytest.raises(ValueError, match="forward linear"):
        t1w2petref_label_chain(only(src=T1W, dst=PETREF, kind="nonlinear", invertible=False))
    with pytest.raises(NotLabelSafe):
        t1w2petref_label_chain(only(src=T1W, dst=PETREF, kind="rigid", label_safe=False))


def test_tacs_wf_builds():
    from monkeybiz.workflows.pet.tacs import OUTPUT_FIELDS, TAC_INPUT_FIELDS, init_tacs_wf

    wf = init_tacs_wf(CFG, ["SARM2", "tissue"])
    assert set(wf.get_node("inputnode").inputs.copyable_trait_names()) == set(TAC_INPUT_FIELDS)
    assert set(wf.get_node("outputnode").outputs.copyable_trait_names()) == set(OUTPUT_FIELDS)
    names = set(wf.list_node_names())
    for label in ("SARM2", "tissue"):
        # PETPrep's workflow, imported unchanged.
        assert {
            f"pet_tacs_{label}_wf.resample_pet",
            f"pet_tacs_{label}_wf.tac",
            f"select_{label}",
            f"finalise_{label}",
        } <= names
        tac = wf.get_node(f"pet_tacs_{label}_wf.tac")
        assert type(tac.interface).__module__ == "petprep.interfaces.tacs"
        assert wf.get_node(f"finalise_{label}").inputs.out_tsv == (
            f"desc-preproc_seg-{label}_tacs.tsv"
        )
    # Only the tissue table gets the whole-brain column
    edges = {(u.name, v.name): d["connect"] for u, v, d in wf._graph.edges(data=True)}
    assert any(src[0] == "wholebrain" for src, _ in edges[("inputnode", "finalise_tissue")])
    assert ("coverage_tsv", "coverage_tsv") in edges[("select_tissue", "finalise_tissue")]
    assert all(src[0] != "wholebrain" if isinstance(src, tuple) else src != "wholebrain"
               for src, _ in edges[("inputnode", "finalise_SARM2")])  # fmt: skip


def test_ref_tacs_wf_builds():
    from monkeybiz.workflows.pet.tacs import REF_TAC_INPUT_FIELDS, init_ref_tacs_wf

    wf = init_ref_tacs_wf(CFG, ["cerebellum", "semiovale"])
    assert set(wf.get_node("inputnode").inputs.copyable_trait_names()) == set(REF_TAC_INPUT_FIELDS)
    for ref in ("cerebellum", "semiovale"):
        tac_wf = wf.get_node(f"pet_ref_tacs_{ref}_wf")
        assert tac_wf.get_node("inputnode").inputs.ref_mask_name == ref
        assert type(tac_wf.get_node("tac").interface).__name__ == "ExtractRefTAC"
        assert wf.get_node(f"finalise_{ref}").inputs.out_tsv == (
            f"label-{ref}_desc-preproc_tacs.tsv"
        )
    with pytest.raises(ValueError, match="Unknown reference region"):
        init_ref_tacs_wf(CFG, ["nope"])


def _build_run(synthetic_bids, tmp_path, *extra):
    """Build the whole run the way ``main`` does (no execution)."""
    from monkeybiz import config
    from monkeybiz.cli.parser import parse_args
    from monkeybiz.cli.run import plan_run
    from monkeybiz.workflows.base import init_monkeybiz_wf

    parse_args([str(synthetic_bids), str(tmp_path / "out"), "participant",
                "-w", str(tmp_path / "work"), *extra])  # fmt: skip
    config.from_dict({}, init=("execution", "monkeybiz"))
    config.from_dict({}, init=("nipype",))
    plan, _ = plan_run(config.monkeybiz.layers)
    # as main: the effective settings are written first (their path goes into sidecars)
    config.monkeybiz.layers, _ = config.monkeybiz.layers.write_settings(config.execution.log_dir)
    try:
        return init_monkeybiz_wf(config.monkeybiz.layers, plan)
    finally:
        config.reset()


@pytest.fixture
def surrogate_bids(synthetic_bids, tmp_path):
    """The synthetic dataset without sub-01's T1w and a saved surrogate in ``tmp_path/out``."""
    import shutil

    from tests.surrogate_helpers import example_record, save_surrogate

    bids = Path(shutil.copytree(synthetic_bids, tmp_path / "bids"))
    (t1w_source,) = sorted((bids / "sub-01/ses-01/anat").glob("*_T1w.nii.gz"))
    kept = tmp_path / "surrogate_source_T1w.nii.gz"
    shutil.copy(t1w_source, kept)
    shutil.rmtree(bids / "sub-01/ses-01/anat")
    save_surrogate(tmp_path / "out", "01", example_record(), kept)
    return bids


def test_surrogate_subject_sidecars_and_logs(surrogate_bids, tmp_path):
    _needs_template()
    wf = _build_run(surrogate_bids, tmp_path)
    t1w = wf.get_node("sub_01_wf.anat_wf.ds_t1w_preproc")
    assert t1w.interface._metadata["SurrogateAnatomy"]["Surrogate"] is True
    tacs = wf.get_node(f"{PET_WF}.ds_tacs_wholebrain")
    assert tacs.interface._metadata["SurrogateAnatomy"]["Bridge"] == "ct-to-t1w"
    morph = [n for n in wf.list_node_names() if n.split(".")[-1].startswith("ds_morph_")]
    assert morph and all("SurrogateAnatomy" in wf.get_node(n).interface._metadata for n in morph)
    log = wf.get_node("sub_01_wf.log_01").inputs
    notes = log.notes
    assert any(n["stage"] == "surrogate_anatomy" and n["message"].startswith(
        "anatomy is a surrogate from donor sub-07") for n in notes)
    assert log.inputs_qc["t1w_age"] == "not applicable (surrogate)"
    assert not any("T1w age at PET unknown" in n["message"] for n in notes)


def _orientation_mode(wf) -> str:
    (name,) = [n for n in wf.list_node_names() if n.endswith(".t1w_orientation")]
    return wf.get_node(name).inputs.mode


def test_surrogate_subject_skips_orientation_check(surrogate_bids, synthetic_bids, tmp_path):
    """Pass 3 of a surrogate subject builds with orientation mode header when auto is asked
    (the surrogate header is written by the pipeline); an ordinary subject keeps auto."""
    _needs_template()
    wf = _build_run(surrogate_bids, tmp_path, "--t1w-orientation", "auto")
    assert _orientation_mode(wf) == "header"
    t1w = wf.get_node("sub_01_wf.anat_wf.ds_t1w_preproc")
    assert t1w.interface._metadata["SurrogateAnatomy"]["T1wOrientation"] == "header"
    ordinary = _build_run(synthetic_bids, tmp_path / "o", "--t1w-orientation", "auto")
    assert _orientation_mode(ordinary) == "auto"


def test_surrogate_subject_sinks_the_pet_panel_twice(surrogate_bids, synthetic_bids, tmp_path):
    _needs_template()
    wf = _build_run(surrogate_bids, tmp_path)
    flat = wf._create_flat_graph()
    (panel,) = [n for n in flat.nodes() if n.name == "ds_report_surrogatepet"]
    (coreg,) = [n for n in flat.nodes() if n.name == "ds_report_coreg"]
    source = lambda sink: {u.fullname for u in flat.predecessors(sink)  # noqa: E731
                           if u.name == "coreg_rpt"}
    assert source(panel) and source(panel) == source(coreg)
    assert "ds_report_surrogatepet" not in _sinks(_build_run(synthetic_bids, tmp_path / "o"))


def test_ordinary_subject_has_no_surrogate_fields(synthetic_bids, tmp_path):
    _needs_template()
    wf = _build_run(synthetic_bids, tmp_path)
    assert "SurrogateAnatomy" not in wf.get_node(
        "sub_01_wf.anat_wf.ds_t1w_preproc").interface._metadata


def test_surrogate_subject_citation_paragraph(surrogate_bids, synthetic_bids, tmp_path):
    """The boilerplate of a surrogate subject says its T1w is borrowed from a donor (no
    animal or study name); an ordinary subject's does not."""
    from monkeybiz.utils.boilerplate import visit_desc

    _needs_template()
    text = visit_desc(_build_run(surrogate_bids, tmp_path))
    assert "had no MR image of its own" in text
    assert "similarity transform (rigid with one global scale; scale 0.962)" in text
    assert "registering the subject's CT to the donor's T1-weighted image" in text
    assert "sub-07" not in text and "/study" not in text
    # one Methods section: the surrogate paragraph opens the anatomy, the style rules hold
    from tests.test_boilerplate import check_prose

    check_prose(text)
    assert "### Anatomical data preprocessing\n\nOne subject (sub-01) had no MR image" in text
    assert text.count("T1-weighted (T1w)") == 1
    assert "had no MR image" not in visit_desc(_build_run(synthetic_bids, tmp_path / "o"))


def _sinks(wf) -> set[str]:
    return {n.split(".")[-1] for n in wf.list_node_names() if n.split(".")[-1].startswith("ds_")}


FIT_SINKS = {
    "ds_hmc_xfm", "ds_petref", "ds_petref2ct_xfm", "ds_ct2t1w_xfm", "ds_coreg_xfm",
    "ds_coreg_petref", "ds_petmask", "ds_t1w_preproc", "ds_t1w_mask", "ds_t1w_template_mask",
    "ds_dseg",
    "ds_probseg_GM", "ds_probseg_WM", "ds_probseg_CSF", "ds_anat2std_xfm", "ds_std2anat_xfm",
    # report figures (monkeybiz.workflows.reports)
    "ds_report_brainmask", "ds_report_vertex", "ds_report_searchstart", "ds_report_dseg",
    "ds_report_norm",
    "ds_report_coreg", "ds_report_ct",
}  # fmt: skip


@pytest.mark.parametrize("level", ["minimal", "resampling", "full"])
def test_level_gates_sinks(synthetic_bids, tmp_path, level):
    _needs_template()
    wf = _build_run(synthetic_bids, tmp_path, "--level", level, "--seg", "CHARM2",
                    "--seg", "tissue", "--ref-mask-name", "wholegm")  # fmt: skip
    resampling = {
        "ds_pet", "ds_tissue_pet", "ds_dseg_CHARM2", "ds_dseg_tissue", "ds_refmask_wholegm",
        "ds_atlas_CHARM2", "ds_atlas_tissue", "ds_lut_CHARM2", "ds_lut_tissue",
        "ds_morph_CHARM2", "ds_morph_tissue", "ds_refmorph_wholegm",
        "ds_report_atlas_CHARM2", "ds_report_atlas_tissue", "ds_report_ref",
    }  # fmt: skip
    full = {
        "ds_t1w_std", "ds_coverage_CHARM2", "ds_coverage_tissue", "ds_tacs_CHARM2",
        "ds_tacs_tissue", "ds_refcoverage_wholegm", "ds_reftacs_wholegm", "ds_confounds",
        "ds_tacs_wholebrain",  # The whole-brain TAC, not a reference region
        "ds_report_tacs_CHARM2", "ds_report_tacs_tissue",  # HMC off: no ds_report_motion
    }  # fmt: skip
    expected = FIT_SINKS | (resampling if level != "minimal" else set())
    expected |= full if level == "full" else set()
    # ds_refmask_<ref> is in both the anatomical (T1w) and the PET (petref grid) workflow.
    assert _sinks(wf) == expected


def test_run_registry_and_ownership(synthetic_bids, tmp_path):
    """Each PET run's merged registry resolves PETref -> T1w -> NMT31Sym; no hop twice."""
    from monkeybiz.transforms.registry import CT, PETORIG, PETREF

    _needs_template()
    wf = _build_run(synthetic_bids, tmp_path)
    (subject,) = wf.run_registries.values()
    (registry,) = subject.values()
    hops = {(t.src, t.dst) for t in registry.transforms()}
    assert hops == {
        (PETORIG, PETREF), (PETREF, CT), (CT, T1W), (PETREF, T1W), (T1W, PETREF),
        (T1W, NMT), (NMT, T1W),
    }  # fmt: skip
    chain = registry.compose([PETREF, T1W, NMT])
    assert [p.node for p, _ in chain] == [
        "anat_wf.anat_preproc_wf.outputnode",
        "pet_ses_01_trc_18FSYNTH_wf.pet_coreg_wf.outputnode",
    ]


def test_sidecars_record_species_and_settings(synthetic_bids, tmp_path):
    """Every sidecar's ConfigFiles names the subject's species definition (autodetected
    from participants.tsv) and the effective settings with their checksums; the
    coregistration smoothing uses the PET header's voxel size (1.5 mm synthetic voxels)."""
    from monkeybiz import config

    _needs_template()
    config_json = tmp_path / "c.json"
    config_json.write_text('{"late_frames": {"max_roughness": 0.2}}')
    wf = _build_run(synthetic_bids, tmp_path, "--config", str(config_json))
    anat = wf.get_node("sub_01_wf.anat_wf.ds_t1w_preproc").interface._metadata["ConfigFiles"]
    pet = wf.get_node(f"{PET_WF}.ds_petref").interface._metadata["ConfigFiles"]
    assert anat == pet
    assert [(f["layer"], f.get("name")) for f in anat] == [
        ("species", "cynomolgus"), ("config", None), ("settings", None)]  # fmt: skip
    settings = anat[2]
    assert settings["path"].startswith(str(tmp_path / "out" / "logs" / "settings-"))
    assert settings["sha256"] != load_config().settings_sha256  # the file changed a value
    assert config.monkeybiz.layers is None  # _build_run resets the configuration
    reg = wf.get_node(f"{PET_WF}.pet_coreg_wf.registration")
    assert reg.inputs.smoothing_sigmas == [[3.0, 1.5, 0.0]]


def test_no_ct_init_builds_without_ct_workflow(synthetic_bids, tmp_path):
    _needs_template()
    wf = _build_run(synthetic_bids, tmp_path, "--no-ct-init", "--level", "minimal")
    names = wf.list_node_names()
    assert not any(".ct_coreg_wf." in n for n in names)
    # only the anatomical copy (the clip keeps its CT); the PET stage writes none
    assert wf.get_node("sub_01_wf.anat_wf.ds_ct2t1w_xfm") is not None
    assert wf.get_node("sub_01_wf.pet_ses_01_trc_18FSYNTH_wf.ds_ct2t1w_xfm") is None


PET_WF = "sub_01_wf.pet_ses_01_trc_18FSYNTH_wf"
#: The CT to T1w registration of the brain-mask clip (monkeybiz.workflows.anat.brainmask).
ANAT_CT_WF = "sub_01_wf.anat_wf.anat_preproc_wf.brain_extraction_wf.ct_t1w_wf"


def test_roi_panels_hover_t1w_resampled_once(synthetic_bids, tmp_path):
    """One node per series puts the T1w on the PET grid through
    ``Transform(T1W -> PETREF)`` for every ROI panel's hover state; not a derivative."""
    _needs_template()
    wf = _build_run(synthetic_bids, tmp_path)
    resamplers = [n for n in wf.list_node_names() if n.endswith("t1w_petgrid")]
    assert resamplers == [f"{PET_WF}.atlas_reports_wf.t1w_petgrid"]
    rpt = wf.get_node(f"{PET_WF}.atlas_reports_wf")
    node = rpt.get_node("t1w_petgrid")
    assert node.inputs.interpolation == "LanczosWindowedSinc"
    assert node.inputs.invert_transform_flags == [False]
    edges = {(u.name, v.name): d["connect"] for u, v, d in rpt._graph.edges(data=True)}
    assert ("t1w2petref_xfm", "in1") in edges[("inputnode", "t1w_petgrid_xfms")]
    assert {("t1w_preproc", "input_image"), ("petref", "reference_image")} <= set(
        edges[("inputnode", "t1w_petgrid")]
    )
    users = {v for (u, v) in edges if u == "t1w_petgrid"}
    panels = {n for n in rpt.list_node_names() if n.startswith("atlas_rpt_") or n == "ref_rpt"}
    assert panels and users == panels  # every panel, and no sink
    for panel in panels:
        assert edges[("t1w_petgrid", panel)] == [("out_file", "hover_file")]
    pet_wf = wf.get_node(PET_WF)
    edges = {(u.name, v.name): d["connect"] for u, v, d in pet_wf._graph.edges(data=True)}
    assert ("t1w_preproc", "inputnode.t1w_preproc") in edges[("inputnode", "atlas_reports_wf")]
    assert ("outputnode.anat2petref_xfm", "inputnode.t1w2petref_xfm") in edges[
        ("pet_coreg_wf", "atlas_reports_wf")
    ]


def test_pet_brain_mask_is_the_t1w_mask(synthetic_bids, tmp_path):
    """desc-brain_mask in PET space: the T1w mask on the petref grid, no PET mask."""
    _needs_template()
    wf = _build_run(synthetic_bids, tmp_path)
    names = wf.list_node_names()
    assert not any(n.endswith(("merge_mask", "petref_wf.brain_mask")) for n in names)
    tfm = wf.get_node(f"{PET_WF}.t1w_mask_tfm")
    assert tfm.inputs.interpolation == "GenericLabel"
    pet_wf = wf.get_node(PET_WF)
    edges = {(u.name, v.name): d["connect"] for u, v, d in pet_wf._graph.edges(data=True)}
    assert ("output_image", "in_file") in edges[("t1w_mask_tfm", "ds_petmask")]
    assert ("output_image", "inputnode.pet_mask") in edges[("t1w_mask_tfm", "confounds_wf")]
    assert ("t1w_mask", "input_image") in edges[("inputnode", "t1w_mask_tfm")]
    # The CT skull interior reaches the coregistration QC; no PET mask reaches CT/coreg.
    assert ("outputnode.ct_skull_mask", "inputnode.ct_skull_mask") in edges[
        ("ct_coreg_wf", "pet_coreg_wf")
    ]
    for (_, dst), conns in edges.items():
        assert not any("pet_brain_mask" in c for pair in conns for c in pair), dst


def test_stage_qc_copies_feed_the_session_log(synthetic_bids, tmp_path):
    _needs_template()
    wf = _build_run(synthetic_bids, tmp_path)
    names = set(wf.list_node_names())
    for stage in ("hmc_wf", "petref_wf", "ct_coreg_wf", "pet_coreg_wf", "atlases_to_pet_wf",
                  "motion_check_wf", "ref_tacs_wf", "frame_anomaly"):  # fmt: skip
        node = wf.get_node(f"{PET_WF}.stage_qc_{stage}")
        assert node.inputs.out_file.endswith(f"/qc/pet_ses_01_trc_18FSYNTH_wf.{stage}.json")
    for stage in ("anat_preproc_wf", "refmasks_wf"):
        assert f"sub_01_wf.anat_wf.stage_qc_{stage}" in names
    subject = wf.get_node("sub_01_wf")
    edges = {(u.name, v.name): d["connect"] for u, v, d in subject._graph.edges(data=True)}
    ready = edges[("pet_ses_01_trc_18FSYNTH_wf", "merge_warnings_log_01")]
    assert ("outputnode.qc", "in4") in ready and ("outputnode.warnings", "in3") in ready


def test_heavy_nodes_declare_memory(synthetic_bids, tmp_path):
    """mem_gb from PETPrep's estimate (series), the CT header and the template grid."""
    from petprep.utils.misc import estimate_pet_mem_usage

    from monkeybiz.workflows.anat.segmentation import priors_mem_gb
    from monkeybiz.workflows.pet.ct import ct_mem_gb

    _needs_template()
    wf = _build_run(synthetic_bids, tmp_path, "--seg", "CHARM2", "--ref-mask-name", "wholegm")
    pet = next(synthetic_bids.glob("sub-01/ses-01/pet/*_pet.nii.gz"))
    largemem = estimate_pet_mem_usage(str(pet))[1]["largemem"]
    for name in (
        "hmc_wf.reference",
        "petref_wf.reference",
        "tacs_wf.pet_tacs_CHARM2_wf.resample_pet",
        "tacs_wf.pet_tacs_CHARM2_wf.tac",
        "ref_tacs_wf.pet_ref_tacs_wholegm_wf.tac",
        "wholebrain_tac_wf.pet_ref_tacs_wholebrain_wf.tac",
    ):
        assert wf.get_node(f"{PET_WF}.{name}").mem_gb == pytest.approx(largemem), name
    ct = next(synthetic_bids.glob("sub-01/ses-01/ct/*_ct.nii.gz"))
    assert wf.get_node(f"{PET_WF}.ct_coreg_wf.squeeze_ct").mem_gb == pytest.approx(ct_mem_gb(ct))
    priors = wf.get_node("sub_01_wf.anat_wf.anat_preproc_wf.segmentation_wf.template_priors")
    assert priors.mem_gb == pytest.approx(priors_mem_gb(priors.inputs.dseg))


def test_every_figure_node_is_guarded(synthetic_bids, tmp_path):
    """Every node whose output a figure sink writes carries the
    figure guard, with its warnings file in the run's per-stage warnings folder under its
    stage root, and every figure sink reruns every run (the run cleared its figures)."""
    from monkeybiz.interfaces.reports import FigureGuard

    _needs_template()
    wf = _build_run(synthetic_bids, tmp_path, "--hmc", "--seg", "CHARM2",
                    "--ref-mask-name", "wholegm")  # fmt: skip
    flat = wf._create_flat_graph()
    sinks = [n for n in flat.nodes() if n.name.startswith("ds_report")]
    assert {"ds_report_hmc", "ds_report_motion", "ds_report_brainmask", "ds_report_coreg",
            "ds_report_ct", "ds_report_tacs_CHARM2"} <= {n.name for n in sinks}
    assert "ds_report_conf_corr" not in {n.name for n in sinks}
    for sink in sinks:
        assert sink.overwrite is True, sink.fullname
        (source,) = [u for u in flat.predecessors(sink) if not u.name.startswith("sources_")]
        assert isinstance(source.interface, FigureGuard), source.fullname
        root = sink.fullname.split(".")[2]  # monkeybiz_..._wf.sub_01_wf.<root>...
        warnings_file = source.inputs.warnings_file
        assert f"/warnings/{root}." in warnings_file, (source.fullname, warnings_file)


# ---------------------------------------------------------------------------------------
# Affine option, motion check, whole-scan TWA frame check, T1w age
# ---------------------------------------------------------------------------------------


def _pet_edges(wf) -> dict:
    pet_wf = wf.get_node(PET_WF)
    return {(u.name, v.name): d["connect"] for u, v, d in pet_wf._graph.edges(data=True)}


def test_coreg_dof_affine_builds(synthetic_bids, tmp_path):
    """--coreg-dof affine: Rigid then Affine for PETref -> T1w and CT -> T1w, registered as
    affine; the PETref -> CT frame check stays rigid; the whole chain still composes."""
    from monkeybiz.transforms.registry import PETREF
    from monkeybiz.workflows.pet.coreg import (
        registration_parameters,
        rigid_registration_parameters,
    )

    _needs_template()
    wf = _build_run(synthetic_bids, tmp_path, "--coreg-dof", "affine")
    reg = wf.get_node(f"{PET_WF}.pet_coreg_wf.registration").inputs
    assert reg.transforms == ["Rigid", "Affine"]
    assert reg.metric == ["MI", "MI"] and reg.number_of_iterations == [[1000, 500, 250]] * 2
    assert reg.num_threads == 1
    # the session's CT is the brain-mask clip's: registered once, in the anatomical stage
    ct2t1w = wf.get_node(f"{ANAT_CT_WF}.ct2t1w_registration").inputs
    assert ct2t1w.transforms == ["Rigid", "Affine"]
    assert wf.get_node(f"{PET_WF}.ct_coreg_wf.ct2t1w_registration") is None
    p2c = wf.get_node(f"{PET_WF}.ct_coreg_wf.petref2ct").inputs
    assert p2c.registration_parameters["transforms"] == ["Rigid"]
    assert wf.get_node(f"{PET_WF}.pet_coreg_wf.xfm_files").inputs.kind == "affine"
    assert wf.get_node(f"{ANAT_CT_WF}.ct2t1w_xfm").inputs.kind == "affine"
    qc = wf.get_node(f"{PET_WF}.pet_coreg_wf.coreg_qc").inputs
    assert qc.dof == "affine" and qc.scale_range == [0.9, 1.1]
    # the affine fixed mask takes in the head outline (10 mm, not the rigid 5 mm)
    assert wf.get_node(f"{PET_WF}.pet_coreg_wf.t1w_mask_dilated").inputs.radius_mm == 10.0
    (registry,) = next(iter(wf.run_registries.values())).values()
    assert registry.get(PETREF, T1W).kind == "affine"
    assert registry.get(T1W, PETREF).kind == "affine"
    assert registry.get(CT, T1W).kind == "affine"
    assert registry.get(PETREF, CT).kind == "rigid"
    assert registry.get(T1W, PETREF).label_safe
    registry.compose([PETREF, T1W, NMT])
    # rigid by default; the affine parameters double every per-stage list
    rigid = rigid_registration_parameters(CFG, pet_voxel_mm=1.2)
    assert registration_parameters(CFG, pet_voxel_mm=1.2) == rigid
    affine = registration_parameters(CFG, "affine", pet_voxel_mm=1.2)
    assert affine["transforms"] == ["Rigid", "Affine"]
    assert affine["smoothing_sigmas"] == rigid["smoothing_sigmas"] * 2


def test_linear_xfm_files_and_scale_helpers(tmp_path, monkeypatch):
    import numpy as np

    from monkeybiz.transforms.convert import itk_affine_to_matrix, matrix_to_itk_affine
    from monkeybiz.workflows.pet.coreg import linear_xfm_files, rotation_angle_deg, scale_factors

    monkeypatch.chdir(tmp_path)
    a = np.radians(10.0)
    rot = np.eye(4)
    rot[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    scaled = rot @ np.diag([1.05, 1.05, 1.05, 1.0])
    scaled[:3, 3] = [1.0, -2.0, 3.0]
    matrix_to_itk_affine(scaled, tmp_path / "scaled.txt")
    with pytest.raises(ValueError, match="not a proper rigid rotation"):
        linear_xfm_files([str(tmp_path / "scaled.txt")], "f.txt")
    fwd, inv = linear_xfm_files([str(tmp_path / "scaled.txt")], "f.txt", "i.txt", "affine")
    np.testing.assert_allclose(itk_affine_to_matrix(fwd), scaled, atol=1e-6)
    np.testing.assert_allclose(itk_affine_to_matrix(inv) @ scaled, np.eye(4), atol=1e-6)
    matrix_to_itk_affine(np.diag([-1.0, 1.0, 1.0, 1.0]), tmp_path / "flip.txt")
    with pytest.raises(ValueError, match="flips an axis"):
        linear_xfm_files([str(tmp_path / "flip.txt")], "g.txt", kind="affine")
    assert scale_factors(scaled) == pytest.approx([1.05, 1.05, 1.05])
    # the rotation of an affine map is its polar rotation part: the scale is not rotation
    assert rotation_angle_deg(scaled) == pytest.approx(10.0)
    assert rotation_angle_deg(rot) == pytest.approx(10.0)


def test_motion_check_only_with_hmc_off(synthetic_bids, tmp_path):
    from monkeybiz.workflows.pet.motion_check import check_frames

    _needs_template()
    wf = _build_run(synthetic_bids, tmp_path)
    mc = wf.get_node(f"{PET_WF}.motion_check_wf")
    assert mc is not None
    edges = _pet_edges(wf)
    assert ("outputnode.petref", "inputnode.petref") in edges[("petref_wf", "motion_check_wf")]
    assert ("output_image", "inputnode.brain_mask") in edges[("t1w_mask_tfm", "motion_check_wf")]
    reg = mc.get_node("register")
    assert reg.inputs.metric == [CFG.settings.motion_check.metric] == ["MI"]
    assert reg.inputs.transforms == ["Rigid"]
    assert reg.inputs.num_threads == 1 and reg.inputs.sampling_strategy == ["None"]  # dense
    prep = mc.get_node("prepare_frames").inputs
    hmc = CFG.settings.hmc
    assert (prep.fwhm_mm, prep.threshold_frac) == (hmc.fwhm_mm, hmc.threshold_frac)
    # 12 synthetic frames, midpoints 5 ... 930 s: frame 7 (index 6, 150 s) is the first
    # after 120 s; four frames spread from it to the last.
    assert prep.frames == [6, 8, 9, 11]
    qc = mc.get_node("motion_check_qc").inputs
    # One PET voxel of displacement, not the frame-to-frame FD threshold
    assert qc.displacement_threshold_mm == CFG.settings.motion_check.max_displacement_mm == 1.2
    assert qc.rotation_threshold_deg == CFG.settings.motion_check.max_rotation_deg == 2.0
    assert qc.warn_displacement_mm == CFG.settings.motion_check.warn_displacement_mm == 2.0
    assert qc.reference_label == "whole scan"  # the default petref, twa
    anomaly = wf.get_node(f"{PET_WF}.frame_anomaly")
    late = CFG.settings.late_frames
    assert anomaly.inputs.after_s == late.after_s == 1800
    assert anomaly.inputs.max_step_frac == late.max_step_frac == 0.25
    assert anomaly.inputs.units == "kBq/mL"  # TAC_UNITS
    edges = _pet_edges(wf)
    # The check reads the whole-brain TAC, PETPrep's reference TAC in desc-brain_mask
    assert ("outputnode.timeseries", "timeseries") in edges[("wholebrain_tac_wf",
                                                             "frame_anomaly")]  # fmt: skip
    assert ("output_image", "inputnode.brain_mask") in edges[("t1w_mask_tfm",
                                                               "wholebrain_tac_wf")]  # fmt: skip
    assert ("outputnode.pet_native", "inputnode.pet") in edges[("pet_native_wf",
                                                                 "wholebrain_tac_wf")]  # fmt: skip
    assert ("outputnode.tacs", "in_file") in edges[("wholebrain_tac_wf", "ds_tacs_wholebrain")]
    # The same table is the tissue TACs' wholebrain column
    assert ("outputnode.timeseries", "inputnode.wholebrain") in edges[("wholebrain_tac_wf",
                                                                       "tacs_wf")]  # fmt: skip
    # --petref template reads the HMC template, the grid is the petref
    assert ("outputnode.template", "inputnode.hmc_petref") in edges[("hmc_wf", "petref_wf")]
    assert ("outputnode.petref", "inputnode.petref") in edges[("hmc_wf", "pet_native_wf")]
    assert check_frames({"FrameTimesStart": [0], "FrameDuration": [60]}, 120, 4) == []
    assert check_frames({"FrameTimesStart": [0, 60, 120], "FrameDuration": [60] * 3}, 0, 4) == [
        0, 1, 2]  # fmt: skip
    hmc_on = _build_run(synthetic_bids, tmp_path / "hmc", "--hmc", "--hmc-engine", "ants")
    assert not any(".motion_check_wf." in n for n in hmc_on.list_node_names())


def test_probseg_reference_region_builds(synthetic_bids, tmp_path):
    """--ref-mask-name wholegmp50 (type probseg) builds like a labels region; its
    sidecar Sources name the GM probability map."""
    _needs_template()
    wf = _build_run(synthetic_bids, tmp_path, "--ref-mask-name", "wholegmp50")
    build = wf.get_node("sub_01_wf.anat_wf.refmasks_wf.make_refmasks")
    assert build.inputs.class_names == ["GM", "WM", "CSF"]
    assert dict(build.inputs.refs)["wholegmp50"]["type"] == "probseg"
    assert {"ds_refmask_wholegmp50", "ds_refmorph_wholegmp50", "ds_reftacs_wholegmp50"} <= (
        _sinks(wf))  # fmt: skip
    uris = wf.get_node("sub_01_wf.anat_wf.sources_ds_refmask_wholegmp50").inputs
    sources = [str(v) for k, v in uris.get().items() if k.startswith("in")]
    assert any(s.endswith("_label-GM_probseg.nii.gz") for s in sources), sources


def test_tissue_tables_name_the_brain_mask_in_sources(synthetic_bids, tmp_path):
    """The tissue morph, coverage and TAC tables have a wholebrain region (the brain
    mask), so their sidecar Sources name the brain mask; other atlases' do not."""
    _needs_template()
    wf = _build_run(synthetic_bids, tmp_path, "--seg", "CHARM2", "--seg", "tissue")

    def sources(node):
        inputs = wf.get_node(node).inputs
        return [str(v) for k, v in inputs.get().items() if k.startswith("in")]

    assert any(s.endswith("_desc-brain_mask.nii.gz")
               for s in sources("sub_01_wf.anat_wf.sources_ds_morph_tissue"))  # fmt: skip
    assert not any(s.endswith("_desc-brain_mask.nii.gz")
                   for s in sources("sub_01_wf.anat_wf.sources_ds_morph_CHARM2"))  # fmt: skip
    for stem in ("coverage", "tacs"):
        pet = sources(f"{PET_WF}.sources_ds_{stem}_tissue")
        assert any(s.endswith("trc-18FSYNTH_desc-brain_mask.nii.gz") for s in pet), pet
        other = sources(f"{PET_WF}.sources_ds_{stem}_CHARM2")
        assert not any(s.endswith("desc-brain_mask.nii.gz") for s in other), other


def test_brain_mask_refinement_builds(synthetic_bids, tmp_path):
    """The tissue refinement always, the CT clip with the subject's CT; every number from
    species.brain_mask_refinement; the CT transform through the CT workflow's registry;
    the final mask everywhere downstream and the warped mask as desc-template_mask."""
    from monkeybiz.workflows.anat.base import init_anat_preproc_wf

    _needs_template()
    ref = CFG.species.brain_mask_refinement
    wf = init_anat_preproc_wf(CFG, omp_nthreads=2)  # no CT: tissue refinement only
    bex = "brain_extraction_wf"
    refine = wf.get_node(f"{bex}.refine_tissue").inputs
    assert (refine.dilation_mm, refine.min_brain_posterior, refine.closing_mm,
            refine.max_change_frac) == (ref.dilation_mm, ref.min_brain_posterior,
                                        ref.closing_mm, ref.max_change_frac)  # fmt: skip
    assert refine.min_volume_ml == CFG.species.brain_volume_ml_range[0]
    assert refine.prior_weight == CFG.species.normalisation.prior_weight
    assert wf.get_node(f"{bex}.ct_t1w_wf") is None and wf.get_node(f"{bex}.ct_clip") is None
    qc = wf.get_node(f"{bex}.brainmask_qc").inputs
    assert qc.advisory_removed_frac == CFG.settings.brain_mask_refinement.advisory_removed_frac
    assert qc.ct_qc is None and qc.ct_record is None and qc.ct_skull_t1w is None
    assert qc.max_interior_ml == ref.max_interior_ratio * CFG.species.brain_volume_ml_range[1]
    bex_wf = wf.get_node(bex)
    edges = {(u.name, v.name): d["connect"] for u, v, d in bex_wf._graph.edges(data=True)}
    assert ("mask", "brain_mask") in edges[("refine_tissue", "outputnode")]
    assert ("mask", "op1") in edges[("refine_tissue", "dilate_mask")]  # t1w_brain
    assert ("mask", "brain_mask") in edges[("refine_tissue", "check_brain_volume")]
    # without a CT the volume check reads no clip QC (its input unset)
    assert not any(dst == "ct_qc" for _, dst in edges.get(("refine_tissue",
                                                           "check_brain_volume"), []))  # fmt: skip
    assert ("template_mask", "template_mask") in edges[("quick_reg", "outputnode")]
    assert ("output_image", "mask_image") not in edges.get(("dilate_mask", "n4_masked"), [])

    # With the synthetic CT: the clip after the refinement, the same CT registration as
    # the PET stage's (single-threaded), and the PET stage reuses its transform.
    run = _build_run(synthetic_bids, tmp_path)
    anat = "sub_01_wf.anat_wf.anat_preproc_wf.brain_extraction_wf"
    clip = run.get_node(f"{anat}.ct_clip").inputs
    assert (clip.tolerance_mm, clip.max_change_frac) == (ref.ct_tolerance_mm,
                                                         ref.max_change_frac)  # fmt: skip
    assert (clip.opening_mm, clip.regrowth_mm) == (ref.cavity_opening_mm,
                                                   ref.cavity_regrowth_mm)  # fmt: skip
    interior = run.get_node(f"{anat}.ct_closed_interior").inputs
    assert interior.closing_mm == ref.ct_closing_mm
    assert interior.bone_threshold_hu == CFG.settings.ct.bone_threshold_hu
    # reruns when bone_on_grid, closed_skull_interior or save_like change
    assert interior.code_hash == helper_source_hash(
        "monkeybiz.workflows.pet.ct", "monkeybiz.workflows.pet.coreg")  # fmt: skip
    qc = run.get_node(f"{anat}.brainmask_qc").inputs
    record = qc.ct_record
    assert record["ct_file"] == "sub-01_ses-01_ct.nii.gz" and record["ct_session"] == "01"
    # the anatomical CT registration is checked as the PET coregistration checks it
    morph = CFG.species.ct_morphology
    assert qc.min_ct_dice == morph.min_skull_brain_dice
    assert qc.ct_volume_ratio == list(morph.skull_to_brain_volume_ratio)
    assert run.get_node(f"{anat}.ct_skull_t1w").inputs.interpolation == "NearestNeighbor"
    reg = run.get_node(f"{ANAT_CT_WF}.ct2t1w_registration")
    assert reg.inputs.num_threads == 1 and reg.n_procs == 1
    assert reg.inputs.smoothing_sigmas == [[3.0, 1.5, 0.0]]  # the PET's 1.5 mm voxels
    names = run.list_node_names()
    assert not any(n.startswith(f"{PET_WF}.ct_coreg_wf.ct2t1w") for n in names)
    assert f"{PET_WF}.ct_coreg_wf.petref2ct" in names  # the frame check still runs
    subject = run.get_node("sub_01_wf")
    edges = {(u.name, v.name): d["connect"] for u, v, d in subject._graph.edges(data=True)}
    assert ("outputnode.ct2t1w_xfm", "inputnode.ct2t1w_xfm") in edges[
        ("anat_wf", "pet_ses_01_trc_18FSYNTH_wf")
    ]
    (registry,) = run.run_registries.values()
    (registry,) = registry.values()
    ct2t1w = registry.get(CT, T1W)  # the PET stage's entry: the file it received
    assert ct2t1w.path.node.endswith("ct_coreg_wf.outputnode")
    # the interior is carried by the CT workflow's own Transform(CT -> T1W)
    bex_wf = run.get_node(anat)
    edges = {(u.name, v.name): d["connect"] for u, v, d in bex_wf._graph.edges(data=True)}
    assert ("outputnode.ct2t1w_xfm", "in1") in edges[("ct_t1w_wf", "ct_interior_t1w_xfms")]
    assert ("mask", "brain_mask") in edges[("ct_clip", "outputnode")]
    sink = run.get_node("sub_01_wf.anat_wf.ds_t1w_template_mask").interface
    assert sink.inputs.desc == "template" and "Description" in sink._metadata
    assert "ds_t1w_template_mask" in _sinks(run)


def test_ct_clip_without_ct_init_and_without_ct(synthetic_bids, tmp_path):
    """--no-ct-init keeps the anatomical clip (the PET stage builds no CT workflow);
    settings ct.available false uses no CT anywhere."""
    _needs_template()
    anat = "sub_01_wf.anat_wf.anat_preproc_wf.brain_extraction_wf"
    wf = _build_run(synthetic_bids, tmp_path, "--no-ct-init")
    assert wf.get_node(f"{anat}.ct_clip") is not None
    assert not any(".ct_coreg_wf." in n for n in wf.list_node_names())
    config_json = tmp_path / "c.json"
    config_json.write_text('{"ct": {"available": false}}')
    wf = _build_run(synthetic_bids, tmp_path / "noct", "--config", str(config_json))
    assert wf.get_node(f"{anat}.ct_clip") is None
    qc = wf.get_node(f"{anat}.brainmask_qc").inputs
    assert qc.ct_record is None and qc.no_ct_reason == "settings ct.available is false"


def test_ct_clip_of_a_subject_without_pet(synthetic_bids, tmp_path):
    """An anatomy-only subject with a CT registers it with settings.ct.no_pet_voxel_mm as
    the smoothing unit; without its CT the no-CT reason does not mention PET."""
    import shutil

    _needs_template()
    anat = "sub_01_wf.anat_wf.anat_preproc_wf.brain_extraction_wf"
    bids = Path(shutil.copytree(synthetic_bids, tmp_path / "bids"))
    shutil.rmtree(bids / "sub-01/ses-01/pet")
    wf = _build_run(bids, tmp_path, "--participant-label", "01")
    reg = wf.get_node(f"{ANAT_CT_WF}.ct2t1w_registration")
    unit = CFG.settings.ct.no_pet_voxel_mm
    assert reg.inputs.smoothing_sigmas == [[2 * unit, unit, 0.0]]
    record = wf.get_node(f"{anat}.brainmask_qc").inputs.ct_record
    assert record["ct_file"] == "sub-01_ses-01_ct.nii.gz" and "no PET" in record["ct_choice"]
    assert not any(n.startswith("sub_01_wf.pet_") for n in wf.list_node_names())
    shutil.rmtree(bids / "sub-01/ses-01/ct")
    wf = _build_run(bids, tmp_path / "noct", "--participant-label", "01")
    assert wf.get_node(f"{anat}.ct_clip") is None
    qc = wf.get_node(f"{anat}.brainmask_qc").inputs
    assert qc.ct_record is None
    assert qc.no_ct_reason == "no selected session (or subject-level ct/) with a usable CT"


def test_anat_wf_sinks_the_ct_transform_with_a_ct(synthetic_bids, tmp_path):
    _needs_template()
    wf = _build_run(synthetic_bids, tmp_path)
    node = wf.get_node("sub_01_wf.anat_wf.ds_ct2t1w_xfm")
    assert node is not None
    uris = wf.get_node("sub_01_wf.anat_wf.sources_ds_ct2t1w_xfm").inputs
    sources = [str(v) for k, v in uris.get().items() if k.startswith("in")]
    assert any(s.endswith("ses-01/ct/sub-01_ses-01_ct.nii.gz") for s in sources), sources
    assert any(s.endswith("anat/sub-01_desc-preproc_T1w.nii.gz") for s in sources), sources
    name = str(node.derivative)
    assert "from-ct_to-T1w_mode-image_xfm" in name
    assert "/anat/" in name and "/pet/" not in name
    meta = node.interface._metadata
    assert "brain-mask clip" in meta["Description"]
    assert "sub-01_ses-01_ct" in meta["Description"]
    assert "RegistrationCheck and ClipApplied" in meta["Description"]
    assert meta["CT"]["ct_session"] == "01"
    # the check verdict at run time: the anatomical outputnode's ct_xfm_meta, merged with
    # the orientation fields
    run_anat = wf.get_node("sub_01_wf.anat_wf")
    edges = {(u.name, v.name): d["connect"] for u, v, d in run_anat._graph.edges(data=True)}
    (merge,) = [u for (u, v), c in edges.items()
                if v == "ds_ct2t1w_xfm" and any(dst == "meta_dict" for _, dst in c)]
    assert ("outputnode.ct_xfm_meta", "first") in edges[("anat_preproc_wf", merge)]
    bex = wf.get_node("sub_01_wf.anat_wf.anat_preproc_wf.brain_extraction_wf")
    edges = {(u.name, v.name): d["connect"] for u, v, d in bex._graph.edges(data=True)}
    assert ("ct_xfm_meta", "ct_xfm_meta") in edges[("brainmask_qc", "outputnode")]
    assert ("output_image", "ct_skull_t1w") in edges[("ct_skull_t1w", "ct_clip")]
    clip = bex.get_node("ct_clip").inputs
    morph = CFG.species.ct_morphology
    assert clip.min_ct_dice == morph.min_skull_brain_dice
    assert clip.ct_volume_ratio == list(morph.skull_to_brain_volume_ratio)
    # the rescue of a failed extraction: the template mask, its widened range, the
    # species range; the volume check reads the clip's QC
    assert ("template_mask", "template_mask") in edges[("quick_reg", "ct_clip")]
    assert clip.brain_volume_ml_range == [45, 90]
    lo, hi = CFG.species.brain_volume_ml_range
    m = CFG.species.normalisation.brain_extraction.template_mask_margin_frac
    assert clip.template_mask_ml_range == pytest.approx([lo * (1 - m), hi * (1 + m)])
    assert ("qc_json", "ct_qc") in edges[("ct_clip", "check_brain_volume")]


def test_anat_wf_ct_transform_sink_of_a_dataset_without_sessions(synthetic_bids, tmp_path):
    """No sessions, no PET: the transform sink exists and says "(subject level)"."""
    import shutil

    _needs_template()
    bids = Path(shutil.copytree(synthetic_bids, tmp_path / "bids"))
    sub = bids / "sub-01"
    shutil.rmtree(sub / "ses-01/pet")
    for datatype in ("anat", "ct"):
        shutil.move(sub / "ses-01" / datatype, sub / datatype)
        for f in (sub / datatype).iterdir():
            f.rename(f.with_name(f.name.replace("_ses-01", "")))
    for other in sub.iterdir():
        if other.name.startswith("ses-") or other.name.endswith("_scans.tsv"):
            shutil.rmtree(other) if other.is_dir() else other.unlink()
    wf = _build_run(bids, tmp_path, "--participant-label", "01")
    node = wf.get_node("sub_01_wf.anat_wf.ds_ct2t1w_xfm")
    assert node is not None
    assert "(subject level)" in node.interface._metadata["Description"]


def test_anat_wf_has_no_ct_transform_sink_without_ct(synthetic_bids, tmp_path):
    _needs_template()
    config_json = tmp_path / "c.json"
    config_json.write_text('{"ct": {"available": false}}')
    import shutil

    bids = Path(shutil.copytree(synthetic_bids, tmp_path / "bids"))
    shutil.rmtree(bids / "sub-01/ses-01/pet")  # anatomy-only, as the neighbouring test
    wf = _build_run(bids, tmp_path, "--config", str(config_json))
    assert wf.get_node("sub_01_wf.anat_wf.ds_ct2t1w_xfm") is None


def test_reuses_anat_ct_needs_the_same_ct_and_voxel_size(synthetic_bids, tmp_path):
    import nibabel as nib

    from monkeybiz.utils.bids import AnatCT
    from monkeybiz.workflows.base import reuses_anat_ct

    pet = next(synthetic_bids.glob("sub-01/ses-01/pet/*_pet.nii.gz"))
    ct = next(synthetic_bids.glob("sub-01/ses-01/ct/*_ct.nii.gz"))
    anat_ct = AnatCT(session="01", ct=ct, pet=pet)
    assert reuses_anat_ct(anat_ct, ct, pet)
    assert not reuses_anat_ct(None, ct, pet)
    assert not reuses_anat_ct(anat_ct, tmp_path / "other_ct.nii.gz", pet)
    assert not reuses_anat_ct(AnatCT(session="01", ct=ct, pet=None), ct, pet)  # CT-only
    img = nib.load(pet)
    other = nib.Nifti1Image(np.zeros((4, 4, 4, 2), np.float32), img.affine * [[2], [2], [2], [1]])
    other.to_filename(tmp_path / "pet2.nii.gz")
    assert not reuses_anat_ct(anat_ct, ct, tmp_path / "pet2.nii.gz")  # another voxel size


def test_t1w_orientation_check_builds(synthetic_bids, tmp_path):
    """The orientation check runs before N4 (both N4 nodes read its output), its numbers
    come from species.orientation_check, its QC goes into brainmask_qc.json, its warnings
    into the anatomical warnings, and every anatomical sidecar carries T1wOrientation;
    the node is there in the default header mode too (it passes the T1w through), and
    --t1w-orientation auto switches the check on."""
    _needs_template()
    oc = CFG.species.orientation_check
    wf = _build_run(synthetic_bids, tmp_path, "--t1w-orientation", "auto")
    anat = "sub_01_wf.anat_wf.anat_preproc_wf"
    bex = f"{anat}.brain_extraction_wf"
    node = wf.get_node(f"{bex}.t1w_orientation")
    inputs = node.inputs
    assert inputs.mode == "auto" != CFG.settings.t1w_orientation
    assert (inputs.resolution_mm, inputs.iterations, inputs.shrink_factors,
            inputs.smoothing_sigmas_vox, inputs.gradient_step, inputs.min_margin) == (
        oc.resolution_mm, list(oc.iterations), list(oc.shrink_factors),
        list(oc.smoothing_sigmas_vox), oc.gradient_step, oc.min_margin)  # fmt: skip
    assert inputs.mi_bins == CFG.species.normalisation.registration.mi_bins
    res = CFG.species.template.registration_res_index
    assert inputs.template.endswith(f"_res-{res}_T1w.nii.gz")
    bex_wf = wf.get_node(bex)
    edges = {(u.name, v.name): d["connect"] for u, v, d in bex_wf._graph.edges(data=True)}
    assert ("t1w", "t1w") in edges[("inputnode", "t1w_orientation")]
    assert ("t1w_out", "input_image") in edges[("t1w_orientation", "n4_initial")]
    assert ("t1w_out", "input_image") in edges[("t1w_orientation", "n4_masked")]
    assert ("inputnode", "n4_initial") not in edges and ("inputnode", "n4_masked") not in edges
    assert ("qc", "orientation_qc") in edges[("t1w_orientation", "brainmask_qc")]
    anat_wf = wf.get_node(anat)
    edges = {(u.name, v.name): d["connect"] for u, v, d in anat_wf._graph.edges(data=True)}
    assert ("outputnode.orientation_warnings_json", "in5") in edges[
        ("brain_extraction_wf", "merge_warnings")]
    # every anatomical sidecar: T1wOrientation, directly or merged with the sink's own
    run_anat = wf.get_node("sub_01_wf.anat_wf")
    meta_from = {v.name: u.name for u, v, d in run_anat._graph.edges(data=True)
                 if any(dst == "meta_dict" for _, dst in d["connect"])}  # fmt: skip
    assert meta_from["ds_t1w_preproc"] == "anat_preproc_wf"
    assert meta_from["ds_anat2std_xfm"] == "anat_preproc_wf"
    for sink in ("ds_t1w_mask", "ds_dseg", "ds_probseg_GM"):  # own run-time fields too
        assert meta_from[sink].startswith("orientation_meta_"), (sink, meta_from[sink])
    direct = [run_anat.get_node(n) for n in _sinks(run_anat)]  # report sinks are nested
    sidecars = {n.name for n in direct if n is not None and n.interface._metadata}
    assert sidecars and sidecars <= set(meta_from), sidecars - set(meta_from)
    wf = _build_run(synthetic_bids, tmp_path / "header")
    assert wf.get_node(f"{bex}.t1w_orientation").inputs.mode == "header"
    assert CFG.settings.t1w_orientation == "header"  # the default


def test_similarity_registration_parameters():
    from monkeybiz.workflows.pet.coreg import kind_of_dof, registration_parameters
    rigid = registration_parameters(CFG, "rigid", pet_voxel_mm=1.2)
    sim = registration_parameters(CFG, "similarity", pet_voxel_mm=1.2)
    assert sim["transforms"] == ["Rigid", "Similarity"]
    assert sim["shrink_factors"] == rigid["shrink_factors"] * 2
    assert sim["smoothing_sigmas"] == rigid["smoothing_sigmas"] * 2
    assert registration_parameters(CFG, pet_voxel_mm=1.2) == rigid  # default dof unchanged
    kinds = [kind_of_dof(d) for d in ("rigid", "similarity", "affine")]
    assert kinds == ["rigid", "affine", "affine"]


def test_ct_to_t1w_with_similarity_and_connected_rotations():
    from nipype.interfaces import utility as niu
    from nipype.pipeline import engine as pe

    from monkeybiz.workflows.pet.ct import _ct_to_t1w
    wf = pe.Workflow(name="w")
    inputnode = pe.Node(
        niu.IdentityInterface(fields=["t1w_preproc", "t1w_brain_mask"]), name="inputnode"
    )
    prep = {
        k: pe.Node(niu.IdentityInterface(fields=["out"]), name=f"{k}_in")
        for k in ("window", "skull")
    }
    pose = pe.Node(niu.IdentityInterface(fields=["rotations"]), name="pose_in")
    xfm, _select = _ct_to_t1w(wf, CFG, inputnode, prep, 1.2, dof="similarity",
                             rotations_from=(pose, "rotations"))
    assert wf.get_node("ct2t1w_registration").inputs.transforms == ["Rigid", "Similarity"]
    assert xfm.inputs.kind == "affine"
    sources = {(u.name, v.name) for u, v in wf._graph.edges()}
    assert ("pose_in", "ct2t1w_starts") in sources and ("pose_in", "ct2t1w_select") in sources


def _clone_subject(bids: Path, label: str) -> Path:
    """A copy of sub-01 as ``sub-<label>`` (files renamed, a participants row added)."""
    import shutil

    src, dst = bids / "sub-01", bids / f"sub-{label}"
    shutil.copytree(src, dst)
    for f in sorted(dst.rglob("*sub-01*"), key=lambda p: -len(p.parts)):
        f.rename(f.with_name(f.name.replace("sub-01", f"sub-{label}")))
    rows = (bids / "participants.tsv").read_text().splitlines()
    row = rows[1].replace("sub-01", f"sub-{label}", 1)
    (bids / "participants.tsv").write_text("\n".join([*rows, row]) + "\n")
    return dst


def test_mixed_subjects_citation(synthetic_bids, tmp_path):
    """A whole run whose subjects differ: sub-01 with a T1w, a CT and one run; sub-02 with
    a T1w, no CT and two runs; sub-03 with a surrogate T1w. One heading per section, every
    paragraph in its section, the wording that holds for all of them, the waiver last."""
    import shutil

    from monkeybiz.utils.boilerplate import visit_desc
    from tests.surrogate_helpers import example_record, save_surrogate
    from tests.test_boilerplate import check_prose

    _needs_template()
    bids = Path(shutil.copytree(synthetic_bids, tmp_path / "bids"))
    two = _clone_subject(bids, "02") / "ses-01"
    shutil.rmtree(two / "ct")
    for f in sorted((two / "pet").iterdir()):
        if "_pet." in f.name:
            shutil.copy(f, f.with_name(f.name.replace("_pet.", "_run-2_pet.")))
            f.rename(f.with_name(f.name.replace("_pet.", "_run-1_pet.")))
    three = _clone_subject(bids, "03") / "ses-01"
    (t1w,) = sorted((three / "anat").glob("*_T1w.nii.gz"))
    kept = tmp_path / "surrogate_source_T1w.nii.gz"
    shutil.copy(t1w, kept)
    shutil.rmtree(three / "anat")
    save_surrogate(tmp_path / "out", "03", example_record(), kept)
    text = visit_desc(_build_run(bids, tmp_path))
    check_prose(text)
    paragraphs = text.split("\n\n")
    anat = paragraphs.index("### Anatomical data preprocessing")
    pet = paragraphs.index("### PET data preprocessing")
    resampling = next(i for i, p in enumerate(paragraphs) if p.startswith("All resamplings"))
    assert 0 < anat < pet < resampling and paragraphs[resampling + 1] == "### Copyright Waiver"
    assert paragraphs[anat + 1].startswith("One subject (sub-03) had no MR image")
    assert not any(w in p for p in paragraphs[pet:] for w in ("refined", "normalised"))
    assert "refined in up to two steps" in text and "refined in two steps" not in text
    assert paragraphs[pet + 1].startswith("Each PET run was processed as follows.")
    assert "For a PET run with a CT acquired in the same session" in text
    assert "Without CT initialisation" in text
