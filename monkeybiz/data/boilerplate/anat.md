<!--
monkeybiz's own methods paragraphs for the anatomy, released under CC0 like PETPrep's
boilerplate. Assembled by monkeybiz.utils.boilerplate into logs/CITATION.md together with
pet.md and PETPrep's resampling paragraph (petprep_hmc.md). Fields in braces are filled
with str.format from the settings and species in effect (never typed-in numbers); the
clauses in braces whose name ends in _clause are built by boilerplate.py from options.
Everything between "## " headings is one section, selected by its heading. Write every
number after a noun ("a radius of {x} mm"), never after an article, so no "a 8 mm" can
appear.
-->

## Heading

### Anatomical data preprocessing

## Surrogate anatomy

{subject_clause} had no MR image of its own, so its anatomy was taken from a surrogate: the T1-weighted image of another animal of the same species (the donor). The donor was chosen among {candidates} candidates, {accepted} of which passed the registration checks, as the one whose brain mask best matched the cranial cavity of the subject's CT ({rank_desc}). {guards_clause} The donor's T1-weighted image was placed in the space of the subject's CT by a {transform_desc}, obtained by {bridge_desc}.{orientation_clause} All anatomical processing described below was run on this surrogate image as on an acquired one, so every anatomical and PET result of that subject depends on it.

## Surrogate guards

A candidate passed when the subject's CT skull interior, carried onto the donor's image, overlapped the donor brain mask with a Dice coefficient of at least {min_dice:g} and a volume ratio between {ratio_low:g} and {ratio_high:g}. The overall scale of its registration also had to lie between {scale_low:g} and {scale_high:g}{anisotropy_clause}.

## Surrogate orientation

 The orientation check described below was not applied to the surrogate image, whose header monkeybiz writes itself.

## Orientation check

The anatomical orientation labels in the header of the T1-weighted (T1w) image were first checked against the head of the {template_id} template. Copies of both images were resampled to {resolution_mm:g} mm. The T1w copy was rotated by each of the 24 rotations that map the coordinate axes onto one another, and each rotated copy was registered rigidly to the template (Mattes mutual information). The resulting poses were ranked by the mutual information of the whole T1w over the whole template domain. When a rotation other than the identity ranked first, by a margin of at least {min_margin:g}, the orientation in the header was corrected; the image data were not changed.

## Brain extraction

{t1w_subject} image was corrected for intensity non-uniformity with `N4BiasFieldCorrection` [@n4] (B-spline fitting distance of {n4_distance_mm:g} mm). The anatomical template was {template_id}, the version of {template_name} [@nmt2] distributed with TemplateFlow [@templateflow]. A brain mask was obtained by registering the corrected T1w to the template head and carrying the template brain mask back onto the T1w (`GenericLabel` interpolation).

{search_clause} The search result initialised rigid, affine and symmetric normalisation (SyN) stages on the {n_quick_levels} coarsest levels of the registration pyramid, with the metric restricted to the template brain mask dilated by {fixed_mask_mm:g} mm. {retry_clause} The non-uniformity correction was then repeated within the carried template brain mask, dilated by one voxel.

## Head-cap search

The registration started from a rigid `antsAI` search on copies of both images resampled to {search_mm:g} mm. The search used a rotation step of {step_deg:g} degrees over an arc of {arc_deg:g} degrees about each axis (`antsAI` arc fraction {arc_fraction:g} of the full circle), and a translation step of {translation_step_mm:g} mm over a range of {translation_desc}. So that the face and neck could not draw the search away from the brain, the T1w copy was limited to a sphere with a radius of {crop_radius_mm:g} mm around the centroid of the top {head_cap_depth_mm:g} mm of the head.

## Centre-of-mass search

The registration started from a rigid `antsAI` search on copies of both images resampled to {search_mm:g} mm, starting from the alignment of their intensity centres of mass. The search used a rotation step of {step_deg:g} degrees over an arc of {arc_deg:g} degrees about each axis (`antsAI` arc fraction {arc_fraction:g} of the full circle), and a translation step of {translation_step_mm:g} mm over a range of {translation_desc}.

## Pose start

When the orientation check had corrected the header, the search started from the head pose that the check had found.

## Retry

When the first start was implausible, the search and registration were repeated from the head registration's own affine (when the head registration had given a brain mask) and from {n_offsets}, displaced from the crop centre. A start was implausible when the carried template brain mask was outside {mask_low:g} to {mask_high:g} mL: the plausible brain volume for *{species_latin}*, {brain_min:g} to {brain_max:g} mL, widened by {margin_pct:g} %. It was also implausible when the search ended at the edge of its translation range, when a scale factor of the affine part lay outside {scale_low:g} to {scale_high:g}, or when the brain masks carried by the head and the brain registrations overlapped with a Dice coefficient below {min_head_brain_dice:g}. {plain_start_clause}Among the starts whose scale factors lay within the scale range above and whose carried mask volume was not below the widened range (failing that, those not below the range, then those within the scale range, then all of them), the one whose affine gave the best masked mutual information with the template brain was kept. A carried template mask still outside the widened volume range was flagged as a failed brain extraction.

## Plain header start

When the orientation check had corrected the header, the start from the corrected header without the check's pose was also tried.

## Tissue refinement

The brain mask was then refined {refine_steps_clause}. A step was used only if it removed or added at most {max_change_pct:g} % of the mask's voxels and did not take its volume below {brain_min:g} mL, the lower end of the plausible range for *{species_latin}*. Otherwise the mask before that step was kept. {tissue_step_clause} `Atropos` [@atropos] classified the voxels within the mask dilated by {refine_dilation_mm:g} mm into the three brain tissue classes and a fourth class for the tissue around the brain. Its priors came from the template and from the shell outside the mask. The voxels whose summed brain-tissue posterior exceeded {refine_posterior:g} were kept, and the largest connected component was closed with a radius of {refine_closing_mm:g} mm and its holes were filled.

## CT clip

{clip_intro_clause} the brain mask was clipped to the cranial cavity of {ct_owner_clause} (the CT acquired closest in time to the T1w), using the registration of the CT to the T1w described below. The clip used its own skull interior, made at the bone threshold alone (voxels above {bone_hu:g} HU, without the lower fallback thresholds of the registration's skull interior) and closed more strongly. The bone was closed with a radius of {ct_closing_mm:g} mm, and the non-bone voxels it enclosed formed the closed skull interior, which was carried onto the T1w. {cavity_clause}The {interior_name} was then dilated by {ct_tolerance_mm:g} mm and intersected with the mask. The clip was not applied when the CT-to-T1w registration failed its check: a Dice coefficient below {min_dice:g} between the registered CT skull interior and the tissue-refined mask, or a ratio of their volumes outside {ratio_low:g} to {ratio_high:g}. The outcome of this check was recorded with the CT-to-T1w transform. When the carried template brain mask was above the widened volume range, so that the brain extraction had been declared failed, the clip was allowed to remove more than {max_change_pct:g} % of the mask provided the registration check's Dice test passed; the volume-ratio test was not applied, and the result was accepted only within the plausible volume range.

## Cranial cavity

That interior continues through the foramen magnum into the neck and the face, so the cranial cavity was separated from it on the T1w grid. The interior was eroded with a radius of {opening_mm:g} mm, the eroded component holding the brain-mask centroid was kept, and this component was regrown within the interior up to a geodesic distance of {regrowth_mm:g} mm.

## Brain volume check

The volume of the final brain mask was compared with the plausible range for *{species_latin}* ({brain_min:g} to {brain_max:g} mL) for quality control.

## CT registration

{ct_intro_clause} The CT was resampled to {ct_mm:g} mm where its voxels were finer, and its intensities were limited to {hu_low:g} to {hu_high:g} HU. Bone was taken as the voxels above {bone_hu:g} HU{fallback_clause}. The skull interior of this registration was the set of non-bone voxels enclosed by bone in an axial, coronal or sagittal slice, after a closing of the bone with a radius of {skull_closing_mm:g} mm. The interior was then opened with a radius of {skull_opening_mm:g} mm, and its largest connected component was kept. {ct_registration_clause} ({metric_name}, {coreg_levels}-level pyramid) then moved the CT onto the T1w, with the metric restricted to the T1w brain mask dilated by {ct_dilation_mm:g} mm. It started from the translation that aligned the centroid of the CT skull interior with that of the T1w brain mask{starts_clause}.{select_clause}{no_pet_clause}

## CT start selection

 Among the results whose CT skull interior overlapped the T1w brain mask with a Dice coefficient of at least {min_dice:g} (all results if none did), the one with the best final metric value was kept. A plausible translation-only result was kept instead when the best result improved on its metric value by less than {min_improvement:g}.

## CT without PET

 For a subject without PET, the registration's smoothing, which is set in units of the PET voxel size, used a voxel size of {no_pet_voxel_mm:g} mm.

## Normalisation

The brain-extracted T1w was then normalised to the {template_id} brain with `antsRegistration`, starting from the affine part of the brain-extraction registration. Rigid and affine stages with mutual information were followed by a SyN stage [@ants] with cross-correlation, over a {n_levels}-level pyramid with both images masked. The Jacobian determinant of the SyN displacement field was computed for quality control, and the template brain mask carried back onto the T1w was compared with the subject's brain mask (Dice coefficient).

## Segmentation

Grey matter (GM), white matter (WM) and cerebrospinal fluid (CSF) were segmented within the brain mask with `Atropos` [@atropos]. Atropos was initialised by, and weighted towards (prior weight {prior_weight:g}), tissue priors made from the {template_id} tissue segmentation, smoothed with a Gaussian kernel of {prior_smoothing_mm:g} mm FWHM and warped onto the T1w. Blood vessels were taken from the template tissue segmentation warped onto the T1w and given a label of their own. {fallback_clause}

## Segmentation fallback

When Atropos failed, or the GM fraction of its segmentation (vessels excluded) fell outside {gm_min:g} to {gm_max:g}, the most probable class of the warped priors was used instead, and the fallback was recorded.

## Segmentation forced

The Atropos segmentation was kept whatever its GM fraction (the plausible range, {gm_min:g} to {gm_max:g}, only raised a warning).

## Segmentation without Atropos

Grey matter (GM), white matter (WM) and cerebrospinal fluid (CSF) were labelled within the brain mask without Atropos, as the most probable class of tissue priors. The priors were made from the {template_id} tissue segmentation, smoothed with a Gaussian kernel of {prior_smoothing_mm:g} mm FWHM and warped onto the T1w. Blood vessels were taken from the template tissue segmentation warped onto the T1w and given a label of their own.

## Atlases

The {atlas_list} of {template_id} {verb} carried onto the native T1w grid with the inverse of the T1w-to-template transform (`antsApplyTransforms`, `GenericLabel` interpolation).

## Tissue atlas

The subject's tissue segmentation (GM, WM, CSF and vessels) was used as a further atlas, together with a whole-brain region (the brain mask).

## Regional volumes

Regional volumes (voxel count times voxel volume) were computed in T1w space for every label of each atlas.

## Reference regions

Reference regions were defined in T1w space. {regions_clause}

## Reused anatomy

For {reuse_subject_clause}, the anatomical derivatives (preprocessed T1w, brain mask, tissue segmentation, the transforms between the T1w and the template, the atlases and reference regions in T1w space) were reused from an earlier *monkeybiz* run of another study (monkeybiz {version}), matched on the content of the raw T1w image. That run processed them as described here.
