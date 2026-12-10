<!--
monkeybiz's own methods paragraphs for the PET series, released under CC0 like PETPrep's
boilerplate. Assembled by monkeybiz.utils.boilerplate (see anat.md for the conventions):
fields in braces come from the settings and species in effect, clauses ending in _clause
are built from the options. PETPrep's own resampling paragraph is in petprep_hmc.md.
-->

## Heading

### PET data preprocessing

## Each run

Each PET run was processed as follows.

## HMC, ANTs engine

Head motion was estimated with a robust-template procedure modelled on FreeSurfer's `mri_robust_template` [@mri_robust_template], as PETPrep uses it, but implemented with ANTs alone. The frames whose midpoint followed {start_time_s:g} s were {preprocessing_clause}. Each of these frames was registered rigidly to a template with `antsRegistration` ({metric_name}, {n_levels}-level pyramid){mask_clause}. The template was initialised as {init_desc}. {template_clause} Earlier frames were given the transform of the first estimated frame.

## Template, iterated

The template was then rebuilt as the mean of the aligned frames, centred on the mean head position, and registration and averaging were repeated for {iterations} in total.

## Template, fixed initial frame

The initial frame was kept as the template throughout, in a single registration pass.

## HMC, FreeSurfer engine

Head motion was estimated with PETPrep's robust-template procedure, which uses FreeSurfer's `mri_robust_template` [@mri_robust_template]. The frames whose midpoint followed {start_time_s:g} s were smoothed with a Gaussian kernel of {fwhm_mm:g} mm FWHM and thresholded at {threshold_pct:g} % of their robust intensity range. Each of these frames was registered rigidly to a robust template initialised as {init_desc}{fixed_clause}. Earlier frames were given the transform of the first estimated frame.{subsample_clause}

## Reference, whole scan

The PET reference image was the frame-duration-weighted mean of all frames of the {series} series.

## Reference, window

The PET reference image was the frame-duration-weighted mean of the frames of the {series} series whose midpoints fell between {window_start:g} and {window_end:g} min after injection.

## Reference, template

The PET reference image was the final template of the head motion correction.

## Reference, sum

The PET reference image was the sum of all frames of the {series} series.

## Reference, first five minutes

The PET reference image was the frame-duration-weighted mean of the first five minutes of the {series} series.

## Reference, single frame

The PET image had a single frame, which served as its own reference image; head motion correction did not apply.

## Reference, single frame, some runs

A PET image with a single frame served as its own reference image, and head motion correction did not apply to it.

## HMC off

Head motion correction was not applied. To measure head drift instead, {frames} spread over the scan after {start_time_s:g} s {were} registered rigidly to the PET reference image ({metric_name}). Before registration, the frames and the reference were smoothed with a Gaussian kernel of {fwhm_mm:g} mm FWHM and thresholded at {threshold_pct:g} % of their robust intensity range. The largest displacement of any voxel of the brain mask was compared with {max_displacement_mm:g} mm, and the rotation with {max_rotation_deg:g} degrees, for quality control; the PET series was not changed.

## Coregistration

The PET reference image was coregistered to the bias-corrected T1w with {coreg_kind_clause} `antsRegistration` ({metric_name}, {coreg_levels}-level pyramid), with the metric restricted to the T1w brain mask dilated by {coreg_dilation_mm:g} mm.{affine_clause}

## CT initialisation

The registration was initialised by the CT acquired in the same session as the PET: the PET-to-CT and CT-to-T1w transforms were composed into one affine transform. As an independent check of the CT-to-T1w transform, the CT skull interior carried onto the T1w was compared with the T1w brain mask (Dice coefficient and volume ratio).

## CT initialisation, some runs

For a PET run with a CT acquired in the same session, the registration was initialised by that CT: the PET-to-CT and CT-to-T1w transforms were composed into one affine transform. As an independent check of the CT-to-T1w transform, the CT skull interior carried onto the T1w was compared with the T1w brain mask (Dice coefficient and volume ratio).

## PET-to-CT assert

The PET-to-CT transform was taken from the image headers after a check: the time-weighted average of the whole PET series was registered rigidly to the CT ({metric_name}), starting from the headers. This registration was restricted to the CT head (voxels above {body_hu:g} HU, largest connected component, holes filled) dilated by {ct_head_dilation_mm:g} mm, within the PET field of view. When it moved the PET by at most {ct_tolerance_mm:g} mm at the centroid of the CT skull interior and by at most {ct_tolerance_deg:g} degrees, the headers were trusted; otherwise the registered transform was used and a warning was recorded.

## PET-to-CT identity

The PET and the CT were taken to share the scanner's frame of reference, so the PET-to-CT transform was the identity given by the image headers.

## PET-to-CT register

The PET-to-CT transform came from a rigid registration of the time-weighted average of the whole PET series to the CT ({metric_name}), starting from the image headers. This registration was restricted to the CT head (voxels above {body_hu:g} HU, largest connected component, holes filled) dilated by {ct_head_dilation_mm:g} mm, within the PET field of view.

## Search initialisation

Without CT initialisation, the registration started from a rigid `antsAI` search of rotations and translations of the PET reference against the T1w, on copies resampled to {search_mm:g} mm and restricted to the T1w brain mask dilated by {search_dilation_mm:g} mm. To check its stability, the registration was repeated from two further starts, displaced by {shift_mm:g} mm along the superior-inferior axis and rotated by {rot_deg:g} degrees about the left-right axis, one in each direction. The registration was flagged as unstable when the three results disagreed by more than one PET voxel or {max_deg:g} degrees.

## Coregistration change

The change between the initial and the final transform of the coregistration was recorded for quality control.

## Affine coregistration

The {hops} {verb} affine rather than rigid (a rigid stage followed by an affine stage with the same settings), to allow for growth between the MR and the PET acquisitions. The scale factors of the affine {noun} were recorded for quality control.

## Regions on the PET grid

{regions_clause} carried from T1w space onto the grid of the PET reference image with the inverse of the coregistration (`antsApplyTransforms`, `GenericLabel` interpolation). For every region, the volume on the PET grid was compared with the volume in T1w space. {flag_clause}

## Atlas region flag

An atlas region was flagged when it covered fewer than {min_pet_voxels} PET voxels or less than {coverage_min_frac:g} of its anatomical volume.

## Reference region flag

A reference region was flagged when it covered fewer than {reference_min_pet_voxels} PET voxels or less than {reference_coverage_min_frac:g} of its anatomical volume.

## TACs

Time-activity curves (TACs) were extracted with PETPrep's TAC workflows from the PET series on the grid of the reference image. Each TAC was the mean, frame by frame, over {tac_regions}. TACs are reported in {units}; values in {other_units} were {verb} by 1000, and the image derivatives keep the units of the input PET.
