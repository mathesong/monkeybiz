"""Citation boilerplate: ``logs/CITATION.md`` and ``CITATION.bib``, as PETPrep writes them.

The text is one Methods section for the whole run: an opening paragraph (software and
versions), one anatomical section, one PET section, PETPrep's resampling paragraph and the
copyright waiver. Its sources:

* :func:`header_desc`, the subject workflow's ``__desc__``;
* ``monkeybiz/data/boilerplate/anat.md``: the anatomical section, assembled by
  :func:`anat_section` (heading, orientation check, bias correction and brain
  extraction, the mask refinement in two steps, tissue then CT clip, the CT registration
  the clip uses, normalisation, segmentation, atlases and reference regions; a surrogate
  subject's paragraph, :func:`with_surrogate`, and a reused-anatomy paragraph open the
  section), set as the anatomical workflow's ``__desc__``;
* ``monkeybiz/data/boilerplate/pet.md``: the PET section, assembled by
  :func:`pet_section` from the paragraphs in order (head motion correction, reference
  image, drift measurement, CT registration, PET-to-CT transform, coregistration and its
  initialisation, regions on the PET grid, TACs), set as each PET workflow's
  ``__desc__``; the HMC, reference image and drift paragraphs are built by those
  workflows (:func:`take_desc` collects them);
* ``monkeybiz/data/boilerplate/petprep_hmc.md``: PETPrep's resampling ``__postdesc__``,
  the only PETPrep paragraph kept word for word (:func:`pet_postdesc`);
* :data:`COPYRIGHT_POSTDESC`, the subject workflow's ``__postdesc__``.

Every sub-workflow's own ``__desc__`` is cleared once its parent has collected it
(:func:`clear_desc`), so the order is the one written here, not the graph's. Every number
in the text comes from the settings or the species definition through a placeholder.

Subjects and runs differ (a CT or not, a surrogate T1w, a single-frame run), so every
paragraph whose wording depends on them carries a tag (:func:`tag`: an HTML comment with
its role, the wording that holds for all, and its section). :func:`render_citation`
sorts the paragraphs of every subject and run into the sections, keeps one paragraph per
role (its own wording when all agree, the shared wording when they differ) and removes
the tags. A run with surrogate subjects collects text twice, once per pass with a graph;
the parts are kept in ``logs/`` (:data:`PARTS_FILE`) and rendered together.

``CITATION.bib`` holds PETPrep's own entries (``petprep/data/boilerplate.bib``) for every
key the text cites, followed by ``monkeybiz/data/boilerplate/monkeybiz.bib`` (NMT v2,
CHARM (both Jung et al. 2021, one entry), SARM, Atropos). ``CITATION.html`` is
rendered with ``pandoc`` when it is installed, as PETPrep does; a missing ``pandoc`` is a
logged warning.
"""

from __future__ import annotations

import csv
import logging
import re
from functools import cache
from pathlib import Path

from monkeybiz.conf import MonkeybizConfig
from monkeybiz.conf.loader import DATA_DIR

LOGGER = logging.getLogger("monkeybiz.boilerplate")
BOILERPLATE_DIR = DATA_DIR / "boilerplate"
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
#: ``Atlas`` sidecar value -> key in ``monkeybiz.bib`` (CHARM is published with NMT v2).
ATLAS_BIB_KEYS = {"CHARM": "nmt2", "SARM": "sarm"}
_CITE = re.compile(r"@([A-Za-z0-9_:./-]+[A-Za-z0-9_])")
_ONE_DEGREES = re.compile(r"(?<![\d.])1 degrees")
#: ANTs metric names -> words.
METRIC_NAMES = {
    "MI": "Mattes mutual information",
    "Mattes": "Mattes mutual information",
    "CC": "cross-correlation",
    "MeanSquares": "mean squares",
    "GC": "global correlation",
}
#: World (RAS) axes in words.
AXES = ("left-right", "anterior-posterior", "superior-inferior")


# --------------------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------------------


@cache
def sections(filename: str) -> dict[str, str]:
    """``{heading: text}`` of a boilerplate file (``## `` headings; HTML comments dropped)."""
    text = _COMMENT.sub("", (BOILERPLATE_DIR / filename).read_text())
    out: dict[str, str] = {}
    heading = None
    for line in text.splitlines():
        if line.startswith("## "):
            heading = line[3:].strip()
            out[heading] = ""
        elif heading is not None:
            out[heading] += line + "\n"
    return {k: v.strip() for k, v in out.items()}


def _section(filename: str, heading: str, **fields) -> str:
    """A section of ``filename`` with its fields filled (``1 degrees`` made singular)."""
    return _ONE_DEGREES.sub("1 degree", sections(filename)[heading].format(**fields))


def metric_name(metric: str) -> str:
    """An ANTs metric in words (``MI`` is Mattes mutual information)."""
    return METRIC_NAMES.get(str(metric), f"the {metric} metric")


def counted(n: int, singular: str, plural: str | None = None) -> str:
    """``"1 frame"``, ``"4 frames"``."""
    return f"{n} {singular if n == 1 else (plural or singular + 's')}"


def _ordinal(n: int) -> str:
    """``1st``, ``2nd``, ``3rd``, ``11th``."""
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def join_words(items: list[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    items = list(items)
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _paragraphs(*parts: str) -> str:
    """Non-empty parts as paragraphs (stripped, blank line between), ending in one."""
    return "\n\n".join(p.strip() for p in parts if p and p.strip()) + "\n\n"


# --------------------------------------------------------------------------------------
# Opening paragraph
# --------------------------------------------------------------------------------------


def header_desc() -> str:
    """The opening paragraph: monkeybiz, PETPrep, Nipype and ANTs with their versions."""
    from monkeybiz import __version__, config

    env = config.environment
    ants = f"ANTs {env.ants_version}" if env.ants_version else "ANTs"
    return tag(
        "Results included in this manuscript come from preprocessing performed using "
        f"*monkeybiz* {__version__}, a macaque adaptation of *PETPrep*. It imports the PET "
        f"workflows of *PETPrep* {env.petprep_version}, which derives from *fMRIPrep* "
        "(@fmriprep1; @fmriprep2; RRID:SCR_016216), and is based on *Nipype* "
        f"{env.nipype_version} (@nipype1; @nipype2; RRID:SCR_002502). Image registration, "
        f"bias-field correction and tissue segmentation used {ants} "
        "[@ants, RRID:SCR_004757].", "opening", section="opening",
    ) + "\n\n"


# --------------------------------------------------------------------------------------
# Anatomy
# --------------------------------------------------------------------------------------


def orientation_desc(cfg: MonkeybizConfig) -> str:
    """The T1w orientation check paragraph (empty with ``settings.t1w_orientation:
    header``)."""
    if cfg.settings.t1w_orientation == "header":
        return ""
    oc = cfg.species.orientation_check
    return _section("anat.md", "Orientation check", template_id=cfg.species.template.id,
                    resolution_mm=float(oc.resolution_mm),
                    min_margin=float(oc.min_margin))  # fmt: skip


def _translation_desc(ranges: list) -> str:
    """``"20 mm along the anterior-posterior and superior-inferior axes"``: the searched
    translation range of each axis that is searched (equal ranges said once)."""
    searched = [(AXES[i], float(r)) for i, r in enumerate(ranges) if float(r)]
    if not searched:
        return "0 mm (no translation)"
    if len({r for _, r in searched}) == 1:
        axes = join_words([a for a, _ in searched])
        return f"{searched[0][1]:g} mm along the {axes} {'axes' if len(searched) > 1 else 'axis'}"
    return join_words([f"{r:g} mm along the {a} axis" for a, r in searched])


def brain_extraction_desc(cfg: MonkeybizConfig) -> str:
    """The bias-correction and brain-extraction paragraph (``anat.md``)."""
    from monkeybiz.utils.templates import template_name

    sp = cfg.species
    norm = sp.normalisation
    bex = norm.brain_extraction
    init = bex.initialisation
    auto = cfg.settings.t1w_orientation != "header"
    search = _section(
        "anat.md", "Head-cap search" if init.start == "head_cap" else "Centre-of-mass search",
        search_mm=float(init.resolution_mm), arc_deg=360.0 * float(init.arc_fraction),
        arc_fraction=float(init.arc_fraction), step_deg=float(init.search_factor_deg),
        translation_desc=_translation_desc(init.translation_range_mm),
        translation_step_mm=float(init.translation_step_mm),
        crop_radius_mm=float(init.crop_radius_mm),
        head_cap_depth_mm=float(init.head_cap_depth_mm),
    )  # fmt: skip
    if auto:
        search += " " + sections("anat.md")["Pose start"]
    retry = ""
    if init.retry_offsets_mm:
        lo, hi = (float(v) for v in sp.brain_volume_ml_range)
        margin = float(bex.template_mask_margin_frac)
        retry = _section(
            "anat.md", "Retry", n_offsets=counted(len(init.retry_offsets_mm), "further start"),
            min_head_brain_dice=float(bex.min_head_brain_dice), mask_low=lo * (1 - margin),
            mask_high=hi * (1 + margin), margin_pct=100 * margin,
            scale_low=float(bex.scale_range[0]), scale_high=float(bex.scale_range[1]),
            species_latin=sp.species_latin, brain_min=lo, brain_max=hi,
            plain_start_clause=(sections("anat.md")["Plain header start"] + " ") if auto else "",
        )  # fmt: skip
    name = template_name(cfg)
    if name.startswith("The "):
        name = "t" + name[1:]
    return _section(
        "anat.md", "Brain extraction",
        t1w_subject="The T1w" if auto else "The T1-weighted (T1w)",
        n4_distance_mm=float(norm.n4.bspline_fitting_distance_mm),
        template_id=sp.template.id, template_name=name, search_clause=search,
        n_quick_levels=len(bex.affine_iterations),
        fixed_mask_mm=float(bex.fixed_mask_dilation_mm), retry_clause=retry,
    ).replace("  ", " ")  # fmt: skip


def refinement_desc(cfg: MonkeybizConfig, ct: bool | None) -> str:
    """The tissue refinement paragraph; ``ct`` True: two steps, False: one, None (reused
    anatomy, not known): up to two."""
    sp = cfg.species
    ref = sp.brain_mask_refinement
    steps = {True: " in two steps", False: "", None: " in up to two steps"}[ct]
    text = _section(
        "anat.md", "Tissue refinement", refine_steps_clause=steps,
        max_change_pct=100 * float(ref.max_change_frac),
        brain_min=float(sp.brain_volume_ml_range[0]), species_latin=sp.species_latin,
        tissue_step_clause="In the first step," if ct is not False else "",
        refine_dilation_mm=float(ref.dilation_mm),
        refine_posterior=float(ref.min_brain_posterior),
        refine_closing_mm=float(ref.closing_mm),
    ).replace("refined .", "refined.").replace("  ", " ")  # fmt: skip
    if ct is False:
        text = text.replace("The brain mask was then refined. A step was used only if it",
                            "The brain mask was then refined. The refinement was used only "
                            "if it").replace("Otherwise the mask before that step was kept",
                                             "Otherwise the unrefined mask was kept")  # fmt: skip
    return text


def _tagged_refinement(cfg: MonkeybizConfig, ct: bool | None) -> str:
    """:func:`refinement_desc`, tagged: with subjects that differ in having a CT, the
    conditional wording (``ct`` None) holds for all."""
    return tag(refinement_desc(cfg, ct), "refinement", alt=refinement_desc(cfg, None))


def ct_clip_desc(cfg: MonkeybizConfig, ct: bool | None) -> str:
    """The CT clip paragraph (``ct`` None: reused anatomy, said conditionally)."""
    sp = cfg.species
    ref = sp.brain_mask_refinement
    morph = sp.ct_morphology
    opening = float(ref.cavity_opening_mm)
    cavity = ""
    if opening > 0:
        cavity = _section("anat.md", "Cranial cavity", opening_mm=opening,
                          regrowth_mm=float(ref.cavity_regrowth_mm)) + " "  # fmt: skip
    text = _section(
        "anat.md", "CT clip",
        clip_intro_clause=("In the second step," if ct
                           else "In the second step, when the subject had a CT,"),
        ct_owner_clause="the subject's CT" if ct else "its CT",
        bone_hu=float(cfg.settings.ct.bone_threshold_hu),
        ct_closing_mm=float(ref.ct_closing_mm), cavity_clause=cavity,
        interior_name="cranial cavity" if opening > 0 else "closed skull interior",
        ct_tolerance_mm=float(ref.ct_tolerance_mm),
        max_change_pct=100 * float(ref.max_change_frac),
        min_dice=float(morph.min_skull_brain_dice),
        ratio_low=float(morph.skull_to_brain_volume_ratio[0]),
        ratio_high=float(morph.skull_to_brain_volume_ratio[1]),
    )  # fmt: skip
    return text


def brain_volume_desc(cfg: MonkeybizConfig) -> str:
    """The brain-volume quality-control sentence (``anat.md``)."""
    sp = cfg.species
    return _section("anat.md", "Brain volume check", species_latin=sp.species_latin,
                    brain_min=float(sp.brain_volume_ml_range[0]),
                    brain_max=float(sp.brain_volume_ml_range[1]))  # fmt: skip


def _rotations_desc(rotations: list[list[float]]) -> str:
    """``" and from 4 further starts rotated by -60, -30, 30 and 60 degrees about the
    left-right axis"`` (or a count when the rotations are about several axes)."""
    axes = {i for r in rotations for i in range(3) if float(r[i])}
    n = counted(len(rotations), "further start")
    if len(axes) == 1:
        (axis,) = axes
        angles = join_words([f"{float(r[axis]):g}" for r in rotations])
        return f", and from {n} rotated by {angles} degrees about the {AXES[axis]} axis"
    return f", and from {n} rotated about the T1w brain-mask centroid"


def ct_t1w_desc(cfg: MonkeybizConfig, no_pet: bool = False, for_clip: bool = False) -> str:
    """The CT to T1w registration paragraph (``anat.md``, "CT registration"), shared by
    the anatomical CT clip and the PET coregistration (the same text, written once).

    Args:
        cfg: The configuration.
        no_pet: The CT belongs to a subject without PET (its smoothing unit is
            ``settings.ct.no_pet_voxel_mm``).
        for_clip: Introduce it as what the brain-mask clip needs (anatomical section).

    Returns:
        The paragraph, tagged (key ``ct registration``): the PET section leaves it out
        when the anatomical section has it.
    """
    from monkeybiz.workflows.pet.ct import min_skull_interior_ml, start_rotations

    ct, co = cfg.settings.ct, cfg.settings.coreg
    morph = cfg.species.ct_morphology
    fallback = [float(t) for t in ct.bone_threshold_fallback_hu]
    fallback_clause = ""
    if fallback:
        fallback_clause = (
            f", lowered in turn to {join_words([f'{t:g}' for t in fallback])} HU when the "
            f"skull interior at {float(ct.bone_threshold_hu):g} HU was smaller than "
            f"{min_skull_interior_ml(cfg):g} mL"
        )
    rotations = start_rotations(cfg)
    select = ""
    if rotations:
        select = _section("anat.md", "CT start selection",
                          min_dice=float(morph.min_skull_brain_dice),
                          min_improvement=float(ct.t1w_start_min_improvement))  # fmt: skip
        select = " " + select
    no_pet_clause = ""
    if no_pet:
        no_pet_clause = " " + _section("anat.md", "CT without PET",
                                       no_pet_voxel_mm=float(ct.no_pet_voxel_mm))
    registration = ("A rigid `antsRegistration`" if co.dof == "rigid"
                    else "An `antsRegistration` with a rigid and an affine stage")  # fmt: skip
    intro = ("For the clip, and in sessions with PET for the PET coregistration below, each "
             "CT was registered to the bias-corrected T1w as follows."
             if for_clip else "Each CT was registered to the bias-corrected T1w.")
    text = _section(
        "anat.md", "CT registration", ct_intro_clause=intro, ct_mm=float(ct.downsample_to_mm),
        hu_low=float(ct.hu_window[0]), hu_high=float(ct.hu_window[1]),
        skull_closing_mm=float(morph.skull_closing_mm),
        skull_opening_mm=float(morph.skull_opening_mm),
        bone_hu=float(ct.bone_threshold_hu), fallback_clause=fallback_clause,
        ct_registration_clause=registration, metric_name=metric_name(co.metric),
        coreg_levels=len(co.shrink_factors),
        ct_dilation_mm=float(morph.t1w_mask_dilation_mm),
        starts_clause=_rotations_desc(rotations) if rotations else "",
        select_clause=select, no_pet_clause=no_pet_clause,
    )  # fmt: skip
    return tag(text, "ct registration")


def segmentation_desc(cfg: MonkeybizConfig, use_atropos: bool = True) -> str:
    """The tissue segmentation paragraph (``--no-atropos``, ``--force-atropos``)."""
    sp = cfg.species
    fields = dict(template_id=sp.template.id,
                  prior_smoothing_mm=float(sp.template.tissue_priors.smoothing_mm),
                  prior_weight=float(sp.normalisation.prior_weight),
                  gm_min=float(sp.gm_fraction_range[0]),
                  gm_max=float(sp.gm_fraction_range[1]))  # fmt: skip
    if not use_atropos:
        return _section("anat.md", "Segmentation without Atropos", **fields)
    fallback = "Segmentation forced" if sp.force_atropos else "Segmentation fallback"
    return _section("anat.md", "Segmentation", **fields,
                    fallback_clause=_section("anat.md", fallback, **fields))


def normalisation_desc(cfg: MonkeybizConfig) -> str:
    """The normalisation paragraph (``anat.md``)."""
    sp = cfg.species
    return _section("anat.md", "Normalisation", template_id=sp.template.id,
                    n_levels=len(sp.normalisation.shrink_factors))


def anat_desc(
    cfg: MonkeybizConfig,
    *,
    ct: bool | None = False,
    use_atropos: bool = True,
    ct_no_pet: bool = False,
) -> str:
    """The anatomical processing paragraphs (``anat.md``), heading first.

    Args:
        cfg: The configuration.
        ct: The subject has a CT for the brain-mask clip; None when not known (anatomy
            reused from another run: the clip is described conditionally).
        use_atropos: False for ``--no-atropos``.
        ct_no_pet: The clip's CT has no PET (anatomy-only subject).
    """
    parts = [sections("anat.md")["Heading"], orientation_desc(cfg),
             brain_extraction_desc(cfg), _tagged_refinement(cfg, ct)]  # fmt: skip
    # the clip (or an empty paragraph of the same role, so that a subject without a CT
    # turns the clip of the others into its conditional wording), then the CT
    # registration it uses
    clip = ct_clip_desc(cfg, ct) if ct is not False else ""
    parts.append(tag(clip, "ct clip", alt=ct_clip_desc(cfg, None)))
    if ct:
        parts.append(ct_t1w_desc(cfg, no_pet=ct_no_pet, for_clip=True))
    parts += [brain_volume_desc(cfg) + " " + normalisation_desc(cfg),
              segmentation_desc(cfg, use_atropos)]  # fmt: skip
    return _paragraphs(*parts)


def atlases_desc(cfg: MonkeybizConfig, atlas_labels: list[str]) -> str:
    """The atlas paragraph: the template atlases with their citations
    (:data:`ATLAS_BIB_KEYS`), the subject tissue atlas and the regional volumes."""
    from monkeybiz.workflows.anat.atlases import atlas_entries, is_subject_atlas
    from monkeybiz.workflows.pet.atlases_to_pet import atlas_metadata

    if not atlas_labels:
        return ""
    entries = atlas_entries(cfg, atlas_labels)
    names = []
    for entry in entries:
        if is_subject_atlas(entry):
            continue
        meta = atlas_metadata(cfg, entry.label)
        name = meta["Atlas"] + (f" level {meta['AtlasLevel']}" if meta["AtlasLevel"] else "")
        key = ATLAS_BIB_KEYS.get(meta["Atlas"])
        names.append(name + (f" [@{key}]" if key else ""))
    parts = []
    if names:
        noun = "atlas" if len(names) == 1 else "atlases"
        parts.append(_section("anat.md", "Atlases", atlas_list=f"{join_words(names)} {noun}",
                              verb="was" if len(names) == 1 else "were",
                              template_id=cfg.species.template.id))
    if any(is_subject_atlas(e) for e in entries):
        parts.append(sections("anat.md")["Tissue atlas"])
    parts.append(sections("anat.md")["Regional volumes"])
    return " ".join(parts)


def _lut_names(cfg: MonkeybizConfig, atlas_label: str) -> dict[int, str]:
    from monkeybiz.conf import resolve_lut
    from monkeybiz.workflows.anat.atlases import atlas_entries

    (entry,) = atlas_entries(cfg, [atlas_label])
    with open(resolve_lut(entry.lut), newline="") as f:
        return {int(r["index"]): r["name"].replace("_", " ")
                for r in csv.DictReader(f, delimiter="\t")}  # fmt: skip


def _region_sentence(cfg: MonkeybizConfig, name: str) -> str:
    """One reference region in words, from its species definition."""
    from monkeybiz.workflows.anat.atlases import atlas_entries, is_subject_atlas
    from monkeybiz.workflows.pet.atlases_to_pet import atlas_metadata

    region = cfg.species.reference_regions[name]
    description = region.get("description")
    subject = (f"The {description} region (`{name}`)" if description
               else f"The `{name}` region")  # fmt: skip
    if region.type == "labels":
        names = _lut_names(cfg, region.atlas)
        indices = [int(i) for i in region.indices]
        (entry,) = atlas_entries(cfg, [region.atlas])
        if is_subject_atlas(entry):
            labels = join_words([names.get(i, str(i)) for i in indices])
            return (f"{subject} was the {labels} label{'s' if len(indices) > 1 else ''} of "
                    "the subject's tissue segmentation.")  # fmt: skip
        meta = atlas_metadata(cfg, region.atlas)
        atlas = meta["Atlas"] + (f" level {meta['AtlasLevel']}" if meta["AtlasLevel"] else "")
        labels = join_words([f"{i} ({names[i]})" if i in names else str(i) for i in indices])
        what = f"label {labels}" if len(indices) == 1 else f"the union of labels {labels}"
        return (f"{subject} was {what} of the {atlas} atlas, carried onto the T1w with the "
                "inverse of the T1w-to-template transform.")  # fmt: skip
    if region.type == "probseg":
        return (f"{subject} was the set of voxels whose subject {region['class']} "
                f"probability was at least {float(region.min_probability):g}.")
    if region.recipe == "lowspill_wm":
        return (f"{subject} was the white matter with little grey-matter spill-in: the "
                "voxels with a subject WM probability of at least "
                f"{float(region.wm_probability_min):g}, outside the grey-matter structures "
                "(the subject's grey matter and the cortical and subcortical atlas labels), "
                "where the binary structures mask smoothed by a Gaussian point-spread "
                f"function of {float(region.psf_fwhm_mm):g} mm FWHM was at most "
                f"{float(region.max_spill_frac):g}. White matter closest to the midbrain, "
                "cerebellum, pons or medulla was excluded, and every connected component of "
                f"at least {float(region.min_component_mm3):g} mm³ was kept.")
    # recipe (semiovale)
    cerebrum = region.get("cerebrum")
    within = ""
    if cerebrum:
        within = (f", within labels {join_words([str(i) for i in cerebrum['indices']])} of "
                  f"the {cerebrum['atlas']} atlas")  # fmt: skip
    above = (" that lay above the top of the template's ventricle mask. This cut was made in "
             "template space and carried onto the T1w") if region.above_ventricles else ""
    return (f"{subject} was approximated by the voxels with a subject WM probability of at "
            f"least {float(region.wm_probability_min):g}{within}{above}. The selection was "
            f"eroded by {float(region.erode_mm):g} mm, and every connected component of at "
            f"least {float(region.min_component_mm3):g} mm³ was kept.")


def refs_desc(cfg: MonkeybizConfig, ref_names: list[str]) -> str:
    """The reference-region paragraph: every region in words (its species definition's
    ``description``) with its name once."""
    if not ref_names:
        return ""
    regions = " ".join(_region_sentence(cfg, n) for n in dict.fromkeys(ref_names))
    return _section("anat.md", "Reference regions", regions_clause=regions)


def anat_section(
    cfg: MonkeybizConfig,
    *,
    ct: bool | None = False,
    use_atropos: bool = True,
    ct_no_pet: bool = False,
    atlas_labels: list[str] | None = None,
    ref_names: list[str] | None = None,
    reused_version: str | None = None,
    subject: str | None = None,
) -> str:
    """The whole anatomical section: :func:`anat_desc`, the atlases and the reference
    regions; with ``reused_version`` (anatomy reused from another run, ``--anat-
    derivatives``) the reuse paragraph (naming ``subject``, the label without ``sub-``)
    at the top of the section and the clip said conditionally.
    """
    text = anat_desc(cfg, ct=None if reused_version else ct, use_atropos=use_atropos,
                     ct_no_pet=ct_no_pet)  # fmt: skip
    if reused_version:
        who = f"subject sub-{subject}" if subject else "one subject"
        reuse = _section("anat.md", "Reused anatomy", version=reused_version,
                         reuse_subject_clause=who)  # fmt: skip
        text = _paragraphs(text, tag(reuse, reuse, section="anat-top"))
    return _paragraphs(text, atlases_desc(cfg, atlas_labels or []),
                       refs_desc(cfg, ref_names or []))  # fmt: skip


#: ``SurrogateAnatomy`` record values -> words of the "Surrogate anatomy" paragraph.
SURROGATE_TRANSFORM_DESC = {
    "similarity": "similarity transform (rigid with one global scale; scale {scale:.3f})",
    "affine": "full affine transform (overall scale {scale:.3f})",
}
SURROGATE_BRIDGE_DESC = {
    "ct-to-t1w": "registering the subject's CT to the donor's T1-weighted image",
    "ct-to-ct": ("registering the subject's CT to the donor's CT and composing that with "
                 "the donor's CT-to-T1w transform"),
}
SURROGATE_RANK_DESC = {
    "cavity_surface_distance": ("the lowest mean symmetric surface distance between the "
                                "two masks"),
    "dice": "the highest Dice coefficient of the two masks",
}


def surrogate_desc(
    record: dict, cfg: MonkeybizConfig | None = None, subject: str | None = None
) -> str:
    """The "Surrogate anatomy" paragraph of ``anat.md`` for a ``SurrogateAnatomy`` record.

    It names the subject (``subject``, the label without ``sub-``; "One subject" when
    None), how the donor was chosen and placed (transform, scale, bridge) and, with
    ``cfg``, the guards a candidate passed and whether the orientation check (which the
    surrogate skips) is in the text; never the donor animal or its study. The paragraph
    is tagged to open the anatomical section and spells out "T1-weighted", so it reads
    the same before the section's own first mention of the T1w.
    """
    transform, bridge, rank = record.get("Transform"), record.get("Bridge"), record.get("RankBy")
    guards = ""
    if cfg is not None:
        morph, sur = cfg.species.ct_morphology, cfg.settings.surrogate
        anisotropy = (f", with an anisotropy of at most {float(sur.max_anisotropy):g}"
                      if transform == "affine" else "")  # fmt: skip
        guards = _section(
            "anat.md", "Surrogate guards", min_dice=float(morph.min_skull_brain_dice),
            ratio_low=float(morph.skull_to_brain_volume_ratio[0]),
            ratio_high=float(morph.skull_to_brain_volume_ratio[1]),
            scale_low=float(sur.scale_range[0]), scale_high=float(sur.scale_range[1]),
            anisotropy_clause=anisotropy,
        )  # fmt: skip
    orientation = ""
    if cfg is not None and cfg.settings.t1w_orientation != "header":
        orientation = sections("anat.md")["Surrogate orientation"]
        orientation = " " + orientation.strip()
    scale = float(record["Scale"])
    transform_text = SURROGATE_TRANSFORM_DESC.get(
        transform, f"{transform} transform (overall scale {{scale:.3f}})").format(scale=scale)
    text = _section(
        "anat.md", "Surrogate anatomy",
        subject_clause=f"One subject (sub-{subject})" if subject else "One subject",
        orientation_clause=orientation,
        candidates=record.get("Candidates", "the"),
        accepted=record.get("Accepted", "some"),
        rank_desc=SURROGATE_RANK_DESC.get(rank, f"ranked by {rank}"),
        guards_clause=guards,
        transform_desc=transform_text,
        bridge_desc=SURROGATE_BRIDGE_DESC.get(bridge, f"the {bridge} bridge"),
    )  # fmt: skip
    text = text.replace("  ", " ")
    return tag(text, text, section="anat-top") + "\n\n"


def with_surrogate(
    anat_text: str, record: dict, cfg: MonkeybizConfig | None = None,
    subject: str | None = None,
) -> str:
    """``anat_text`` with the surrogate paragraph (:func:`surrogate_desc`), which opens
    the anatomical section of ``CITATION.md``."""
    return _paragraphs(anat_text, surrogate_desc(record, cfg, subject))


# --------------------------------------------------------------------------------------
# PET
# --------------------------------------------------------------------------------------


def hmc_ants_desc(
    cfg: MonkeybizConfig, fixed: bool | None = None, n_passes: int | None = None
) -> str:
    """The ANTs HMC paragraph (``pet.md``) for ``settings.hmc`` (``--hmc-engine ants``).

    Args:
        cfg: The configuration (``settings.hmc`` and ``settings.hmc.ants``).
        fixed: The fixed-frame mode actually used (``hmc.init_frame_fix``; the ANTs
            engine does not follow PETPrep's memory policy); ``hmc.init_frame_fix`` when
            None.
        n_passes: The number of registration passes actually run; ``hmc.ants.iterations``
            when None (1 in fixed-frame mode).
    """
    hmc = cfg.settings.hmc
    a = hmc.ants
    fixed = bool(hmc.init_frame_fix) if fixed is None else bool(fixed)
    if n_passes is None:
        n_passes = 1 if fixed else int(a.iterations)
    if fixed:
        template = sections("pet.md")["Template, fixed initial frame"]
    else:
        template = _section("pet.md", "Template, iterated",
                            iterations=counted(int(n_passes), "iteration"))
    mask = ""
    if a.mask_dilation_mm is not None:
        mask = (", with the metric restricted to the template's non-zero voxels dilated by "
                f"{float(a.mask_dilation_mm):g} mm")
    return _section(
        "pet.md", "HMC, ANTs engine", start_time_s=float(hmc.start_time_s),
        fwhm_mm=float(hmc.fwhm_mm), threshold_pct=100 * float(hmc.threshold_frac),
        preprocessing_clause=join_words(
            [f"smoothed with a Gaussian kernel of {float(hmc.fwhm_mm):g} mm FWHM",
             f"thresholded at {100 * float(hmc.threshold_frac):g} % of their robust intensity "
             "range", *(["scaled to a common intensity level"] if a.iscale else [])]),
        metric_name=metric_name(a.metric), n_levels=len(a.shrink_factors), mask_clause=mask,
        init_desc=_init_frame_desc(cfg, mean=a.init_template == "mean" and not fixed),
        template_clause=template,
    )  # fmt: skip


def _init_frame_desc(cfg: MonkeybizConfig, mean: bool = False) -> str:
    hmc = cfg.settings.hmc
    if mean:
        return "the mean of these frames"
    if hmc.init_frame in (None, "auto"):
        return "the frame with the highest uptake after thresholding"
    return f"the {_ordinal(int(hmc.init_frame) + 1)} of these frames"


def hmc_freesurfer_desc(
    cfg: MonkeybizConfig, fixed: bool, subsample_threshold: int | None = None,
    fixed_by_policy: bool = False,
) -> str:
    """The FreeSurfer-engine HMC paragraph (``pet.md``; PETPrep's ``init_pet_hmc_wf``).

    Args:
        cfg: The configuration (``settings.hmc``).
        fixed: The initial frame was kept fixed.
        subsample_threshold: ``mri_robust_template --subsample`` threshold, or None.
        fixed_by_policy: PETPrep's memory policy fixed the frame.
    """
    hmc = cfg.settings.hmc
    fixed_clause = ""
    if fixed:
        fixed_clause = (", which was kept fixed throughout because of the number of frames or "
                        "the memory needed (PETPrep's memory policy)" if fixed_by_policy
                        else ", which was kept fixed throughout")  # fmt: skip
    subsample = ""
    if subsample_threshold is not None:
        subsample = (" Because of the size of the series, `mri_robust_template` was run with "
                     f"subsampling above {int(subsample_threshold)} voxels per axis.")
    return _section(
        "pet.md", "HMC, FreeSurfer engine", start_time_s=float(hmc.start_time_s),
        fwhm_mm=float(hmc.fwhm_mm), threshold_pct=100 * float(hmc.threshold_frac),
        init_desc=_init_frame_desc(cfg), fixed_clause=fixed_clause,
        subsample_clause=subsample,
    )  # fmt: skip


def petref_desc(
    used: str, hmc_on: bool, n_frames: int, window_min: list | None = None
) -> str:
    """The PET reference image paragraph for the strategy used (``pet.md``)."""
    if n_frames < 2:
        return tag(sections("pet.md")["Reference, single frame"], "reference image",
                   alt=sections("pet.md")["Reference, single frame, some runs"])
    series = "motion-corrected" if hmc_on else "uncorrected"
    heading = {"twa": "Reference, whole scan", "twa-window": "Reference, window",
               "template": "Reference, template", "sum": "Reference, sum",
               "first5min": "Reference, first five minutes"}[used]  # fmt: skip
    window = window_min or [0, 0]
    return tag(_section("pet.md", heading, series=series, window_start=float(window[0]),
                        window_end=float(window[1])), "reference image")  # fmt: skip


def hmc_off_desc(cfg: MonkeybizConfig, n_check_frames: int | None) -> str:
    """The HMC-off paragraph with the head-drift measurement (``pet.md``), tagged: runs
    that check different numbers of frames (or none, ``n_check_frames`` None: a
    single-frame PET) share the wording "up to N frames"."""
    hmc, mc = cfg.settings.hmc, cfg.settings.motion_check

    def text(frames: str, were: str) -> str:
        return _section(
            "pet.md", "HMC off", frames=frames, were=were,
            start_time_s=float(hmc.start_time_s), metric_name=metric_name(mc.metric),
            fwhm_mm=float(hmc.fwhm_mm), threshold_pct=100 * float(hmc.threshold_frac),
            max_displacement_mm=float(mc.max_displacement_mm),
            max_rotation_deg=float(mc.max_rotation_deg),
        ).replace("1 frame spread over the scan", "1 frame")  # fmt: skip

    alt = text("up to " + counted(int(mc.n_frames), "frame"), "were").replace(
        "up to 1 frame spread over the scan", "1 frame")
    if n_check_frames is None:
        return tag("", "head drift", alt=alt)
    n = int(n_check_frames)
    return tag(text(counted(n, "frame"), "was" if n == 1 else "were"), "head drift", alt=alt)


def ct_frame_desc(cfg: MonkeybizConfig) -> str:
    """The PET-to-CT sentences of ``pet.md`` for ``settings.ct.frame_of_reference``."""
    ct, co = cfg.settings.ct, cfg.settings.coreg
    return _section(
        "pet.md", f"PET-to-CT {ct.frame_of_reference}", metric_name=metric_name(co.metric),
        body_hu=float(ct.body_threshold_hu),
        ct_head_dilation_mm=float(cfg.species.ct_morphology.ct_head_dilation_mm),
        ct_tolerance_mm=float(ct.header_tolerance_mm),
        ct_tolerance_deg=float(ct.header_tolerance_deg),
    )  # fmt: skip


def coreg_desc(cfg: MonkeybizConfig, use_ct: bool) -> str:
    """The coregistration paragraphs (``pet.md``), tagged: the PET-to-CT transform
    (:func:`ct_frame_desc`) when the CT initialises the registration, the registration,
    and its CT or search initialisation."""
    from monkeybiz.workflows.pet.coreg import fixed_mask_dilation_mm

    co = cfg.settings.coreg
    search = ""
    if not use_ct:
        search = _section(
            "pet.md", "Search initialisation",
            search_mm=float(
                cfg.species.normalisation.brain_extraction.initialisation.resolution_mm),
            search_dilation_mm=float(co.search_mask_dilation_mm),
            shift_mm=float(co.multistart_shift_mm), rot_deg=float(co.multistart_rot_deg),
            max_deg=float(co.multistart_max_disagreement_deg),
        )  # fmt: skip
    affine = ""
    if co.dof == "affine":  # the CT hop says its own stages (ct_t1w_desc)
        affine = " " + _section("pet.md", "Affine coregistration", hops="PET-to-T1w registration",
                                verb="was", noun="transform")  # fmt: skip
    base = _section(
        "pet.md", "Coregistration",
        coreg_kind_clause="a rigid" if co.dof == "rigid" else "an affine",
        metric_name=metric_name(co.metric), coreg_levels=len(co.shrink_factors),
        coreg_dilation_mm=fixed_mask_dilation_mm(cfg), affine_clause=affine,
    )  # fmt: skip
    # Every run has each role, empty when it does not apply, so that runs with and
    # without a CT turn the CT-initialisation paragraph into its conditional wording.
    ct_init = sections("pet.md")["CT initialisation"]
    paragraphs = [
        tag(ct_frame_desc(cfg) if use_ct else "", "pet to ct",
            alt="For a PET run with a CT, t" + ct_frame_desc(cfg)[1:]),
        tag(base, "coregistration"),
        tag(ct_init if use_ct else "", "ct initialisation",
            alt=sections("pet.md")["CT initialisation, some runs"]),
        tag(search, "search initialisation"),
        tag(sections("pet.md")["Coregistration change"], "coregistration change"),
    ]
    return "\n\n".join(paragraphs)


def regions_to_pet_desc(cfg: MonkeybizConfig, atlases: bool = True, refs: bool = True) -> str:
    """The paragraph on the atlases and reference regions on the PET grid (``pet.md``),
    with the coverage flags of each; empty with neither."""
    s = cfg.settings
    if not (atlases or refs):
        return ""
    regions = [w for w, on in (("the atlases", atlases), ("the reference regions", refs)) if on]
    flags = []
    if atlases:
        flags.append(_section("pet.md", "Atlas region flag", min_pet_voxels=int(s.min_pet_voxels),
                              coverage_min_frac=float(s.coverage_min_frac)))
    if refs:
        flags.append(_section(
            "pet.md", "Reference region flag",
            reference_min_pet_voxels=int(s.reference_min_pet_voxels),
            reference_coverage_min_frac=float(s.reference_coverage_min_frac)))
    return _section(
        "pet.md", "Regions on the PET grid",
        regions_clause=_capitalised(join_words(regions + ["the brain mask"])) + " were",
        flag_clause=" ".join(flags),
    )  # fmt: skip


def tacs_desc(atlases: bool, refs: bool, wholebrain: bool, units: str = "kBq/mL") -> str:
    """The TAC paragraph (``pet.md``): which regions, and the units (``TAC_UNITS``)."""
    regions = [r for r, on in (("the voxels of each atlas label", atlases),
                               ("each reference region", refs),
                               ("the brain mask", wholebrain)) if on]  # fmt: skip
    if not regions:
        return ""
    other, verb = ("Bq/mL", "divided") if units == "kBq/mL" else ("kBq/mL", "multiplied")
    return _section("pet.md", "TACs", tac_regions=join_words(regions), units=units,
                    other_units=other, verb=verb)  # fmt: skip


def pet_section(parts: list[str]) -> str:
    """The PET section of one run: the heading, then ``parts`` as paragraphs
    (:func:`render_citation` opens it with "Each PET run was processed as follows.")."""
    return _paragraphs(sections("pet.md")["Heading"], *parts)


def pet_postdesc() -> str:
    """PETPrep's resampling ``__postdesc__`` (``petprep_hmc.md``)."""
    text = sections("petprep_hmc.md")["Resampling (PET workflow `__postdesc__`)"]
    return "\n\n" + tag(text, "resampling", section="post") + "\n\n"


# --------------------------------------------------------------------------------------
# Collection
# --------------------------------------------------------------------------------------


#: The subject workflow's ``__postdesc__``: the copyright waiver and the references
#: heading, always the end of ``CITATION.md``.
COPYRIGHT_POSTDESC = (
    "\n\n### Copyright Waiver\n\n"
    "The above boilerplate text was automatically generated by monkeybiz with the "
    "express intention that users should copy and paste this text into their "
    "manuscripts *unchanged*. It is released under the "
    "[CC0](https://creativecommons.org/publicdomain/zero/1.0/) license. The paragraph on "
    "resampling, where it appears, is PETPrep's own boilerplate, also released under "
    "CC0.\n\n"
    "### References\n\n"
)


def _waiver_paragraphs() -> list[str]:
    return [p.strip() for p in COPYRIGHT_POSTDESC.split("\n\n") if p.strip()]


#: The sections of ``CITATION.md``, in order (``anat-top``: the paragraphs that open the
#: anatomical section, such as a surrogate subject's; ``post``: PETPrep's resampling).
SECTIONS = ("opening", "anat-top", "anat", "pet", "post")
_TAG = re.compile(r"<!--mb:([A-Za-z0-9+/=]*)-->")


def tag(text: str, key: str, alt: str | None = None, section: str | None = None) -> str:
    """One paragraph with its assembly tag (an HTML comment :func:`render_citation` reads
    and removes).

    Args:
        text: The paragraph as it reads for this subject or run ("" for a paragraph the
            subject or run does not have, so that another one's is known to differ).
        key: The paragraph's role (the same for every subject or run).
        alt: The wording that holds for every subject or run when their ``text`` differ
            (None: ``text`` itself).
        section: One of :data:`SECTIONS`; None: the section of the heading above.
    """
    import base64
    import json

    meta = {"k": key, "a": None if alt is None else alt.strip(), "s": section}
    code = base64.b64encode(json.dumps(meta).encode()).decode()
    return f"<!--mb:{code}-->{text.strip()}"


def _untag(paragraph: str) -> tuple[dict, str]:
    import base64
    import json

    match = _TAG.match(paragraph)
    if not match:
        return {}, paragraph
    return json.loads(base64.b64decode(match.group(1))), paragraph[match.end():].strip()


def strip_tags(text: str) -> str:
    """``text`` without its assembly tags (:func:`tag`)."""
    return _TAG.sub("", text)


def _resolve(items: list[tuple[str, str | None]]) -> list[str]:
    """The paragraphs of one key: its text when every subject or run has the same one,
    else each distinct ``alt`` (an alt that another one extends is left out)."""
    texts = list(dict.fromkeys(text for text, _ in items))
    if len(texts) == 1:
        return [texts[0]] if texts[0] else []
    alts = [a for a in dict.fromkeys(text if alt is None else alt for text, alt in items) if a]
    return [a for a in alts if not any(b != a and b.startswith(a) for b in alts)]


def render_citation(parts: list[str]) -> str:
    """``CITATION.md`` from the collected text parts (:func:`collect_parts`).

    Paragraphs are sorted into :data:`SECTIONS` (by their tag, else by the heading above
    them), grouped by key and resolved (:func:`_resolve`): one paragraph per role,
    whatever the number of subjects and runs, in the order the roles first appear. The
    output is the opening, the anatomical section under its heading, the PET section
    under its heading (opened by "Each PET run was processed as follows."; a role
    already written in the anatomical section is not repeated), PETPrep's resampling
    paragraph and the copyright waiver, last.
    """
    headings = {sections("anat.md")["Heading"]: "anat", sections("pet.md")["Heading"]: "pet"}
    waiver = _waiver_paragraphs()
    groups: dict[str, dict[str, list]] = {s: {} for s in SECTIONS}
    has_waiver, current = False, "opening"
    for part in parts:
        for raw in (p.strip() for p in part.split("\n\n")):
            if not raw:
                continue
            if raw in headings:
                current = headings[raw]
                continue
            if raw in waiver:
                has_waiver = True
                continue
            meta, text = _untag(raw)
            section = meta.get("s") or current
            groups[section].setdefault(meta.get("k") or text, []).append((text, meta.get("a")))
    out: list[str] = []

    def emit(section: str, skip_keys=()) -> list[str]:
        paragraphs = []
        for key, items in groups[section].items():
            if key in skip_keys:
                continue
            for para in _resolve(items):
                if para not in out and para not in paragraphs:
                    paragraphs.append(para)
        return paragraphs

    out += emit("opening")
    anat_keys = {k for s in ("anat-top", "anat") for k, v in groups[s].items() if _resolve(v)}
    anat = emit("anat-top") + emit("anat")
    if anat:
        out += [sections("anat.md")["Heading"], *anat]
    pet = emit("pet", skip_keys=anat_keys)
    if pet:
        pet[0] = sections("pet.md")["Each run"] + " " + pet[0]
        out += [sections("pet.md")["Heading"], *pet]
    out += emit("post")
    if has_waiver:
        out += waiver
    return "\n\n".join(out) + "\n"


def clear_citation(logs_dir: str | Path) -> None:
    """Delete ``CITATION.md``, ``.bib``, ``.html`` and the collected parts
    (:data:`PARTS_FILE`) of an earlier run from ``logs_dir``."""
    for name in ("CITATION.md", "CITATION.bib", "CITATION.html", PARTS_FILE):
        (Path(logs_dir) / name).unlink(missing_ok=True)


#: The text parts collected so far in this run (``logs/``), which a later pass extends.
PARTS_FILE = "CITATION.parts.json"


def collect_parts(wf) -> list[str]:
    """``__desc__`` / ``__postdesc__`` of ``wf`` and its sub-workflows, as niworkflows'
    ``LiterateWorkflow.visit_desc`` walks them: the workflow's ``__desc__``, every
    sub-workflow in topological order, then its ``__postdesc__``."""
    return _visit_parts(wf)


def visit_desc(wf) -> str:
    """The ``CITATION.md`` text of ``wf`` (:func:`render_citation` of
    :func:`collect_parts`)."""
    return render_citation(collect_parts(wf))


def _visit_parts(wf) -> list[str]:
    from nipype.pipeline import engine as pe

    parts = [getattr(wf, "__desc__", None)]
    for node in pe.utils.topological_sort(wf._graph)[0]:
        if isinstance(node, pe.Workflow):
            parts.extend(_visit_parts(node))
    parts.append(getattr(wf, "__postdesc__", None))
    return [p for p in parts if p]


def clear_desc(wf, keep_self: bool = True) -> None:
    """Remove ``__desc__`` and ``__postdesc__`` from every sub-workflow of ``wf`` (and
    from ``wf`` itself unless ``keep_self``): its parent has collected the text."""
    from nipype.pipeline import engine as pe

    if not keep_self:
        wf.__desc__ = None
        wf.__postdesc__ = None
    for node in wf._graph.nodes():
        if isinstance(node, pe.Workflow):
            clear_desc(node, keep_self=False)


def take_desc(wf) -> str:
    """The text of ``wf`` and its sub-workflows (:func:`visit_desc`, without the final
    newline), then cleared from all of them (:func:`clear_desc`)."""
    if wf is None:
        return ""
    text = "\n\n".join(p.strip() for p in _visit_parts(wf) if p.strip())
    clear_desc(wf, keep_self=False)
    return text


# --------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------


def _bib_entries(text: str) -> dict[str, str]:
    """``{key: entry}`` of a BibTeX file (entries start with ``@type{key,``)."""
    entries: dict[str, str] = {}
    for chunk in re.split(r"\n(?=@)", "\n" + text):
        match = re.match(r"\s*@\w+\{([^,]+),", chunk)
        if match:
            entries[match.group(1).strip()] = chunk.strip() + "\n"
    return entries


def citation_bib(markdown: str) -> str:
    """``CITATION.bib``: PETPrep's entries cited by ``markdown``, then monkeybiz's."""
    from petprep import data as petprep_data

    petprep_bib = _bib_entries(petprep_data.load.readable("boilerplate.bib").read_text())
    ours = (BOILERPLATE_DIR / "monkeybiz.bib").read_text()
    own_keys = set(_bib_entries(ours))
    cited = dict.fromkeys(_CITE.findall(markdown))
    chosen = [petprep_bib[k] for k in cited if k in petprep_bib and k not in own_keys]
    return "\n".join(chosen) + "\n" + ours


def write_citation(wf, logs_dir: str | Path, merge: bool = False) -> Path:
    """Write ``CITATION.md``, ``CITATION.bib`` and, with ``pandoc``, ``CITATION.html``.

    Args:
        wf: The built monkeybiz workflow.
        logs_dir: ``<out>/logs``.
        merge: Add the text parts of ``wf`` to those already collected in ``logs_dir``
            (:data:`PARTS_FILE`) and render them together, instead of replacing them.
            The run clears the files first (:func:`clear_citation`), so only its own
            passes are merged.

    Returns:
        The path of ``CITATION.md``.
    """
    import shutil
    import subprocess

    logs_dir = Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    import json

    files = {ext: logs_dir / f"CITATION.{ext}" for ext in ("md", "bib", "html")}
    parts_file = logs_dir / PARTS_FILE
    parts = json.loads(parts_file.read_text()) if merge and parts_file.is_file() else []
    clear_citation(logs_dir)
    parts += collect_parts(wf)
    parts_file.write_text(json.dumps(parts))
    markdown = render_citation(parts)
    files["md"].write_text(markdown)
    files["bib"].write_text(citation_bib(markdown))
    pandoc = shutil.which("pandoc")
    if pandoc is None:
        LOGGER.warning("pandoc not found: CITATION.html not written")
        return files["md"]
    cmd = [
        pandoc,
        "-s",
        "--bibliography",
        str(files["bib"]),
        "--citeproc",
        "--metadata",
        'pagetitle="monkeybiz citation boilerplate"',
        str(files["md"]),
        "-o",
        str(files["html"]),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=30, capture_output=True)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        LOGGER.warning("Could not generate CITATION.html (%s): %s", " ".join(cmd), exc)
    return files["md"]
