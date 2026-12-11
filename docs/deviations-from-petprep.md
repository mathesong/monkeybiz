# Deviations from PETPrep

monkeybiz does things the way PETPrep 0.0.10 does unless PETPrep's approach cannot apply
to anaesthetised macaques. Every deliberate difference is listed here with what PETPrep
does, what monkeybiz does and why.

## Head motion correction off by default, `--hmc` / `--hmc-off`

- **PETPrep:** HMC runs by default; `--hmc-off` disables it. There is no `--hmc` flag.
- **monkeybiz:** HMC is off by default; `--hmc` turns it on and `--hmc-off` (PETPrep's
  flag) states the default explicitly, so PETPrep command lines still work. PETPrep's
  HMC tuning flags (`--hmc-fwhm`, `--hmc-start-time`, `--hmc-init-frame`, and the
  others) keep their names; their defaults are the settings under `hmc` (built-in, or
  a `--config` file).
- **Why:** the animals are anaesthetised and head-fixed, so motion is negligible and HMC
  mostly adds registration noise and runtime.

## Head-drift measurement and frame-anomaly check with HMC off

- **PETPrep:** with `--hmc-off` motion is neither estimated nor measured.
- **monkeybiz:** with HMC off (the default) `motion_check_wf` registers
  `settings.motion_check.n_frames` frames (4) spread over the scan after
  `hmc.start_time_s` rigidly to the PET reference (the ANTs HMC engine's smoothing and
  pyramid, mutual information, single-threaded) and reports the largest displacement of
  any brain-mask voxel (translation and rotation combined) and the largest rotation
  (`qc.json` stage `motion_check_wf`, the report Summary, the group table), with a drift
  advisory above `settings.motion_check.max_displacement_mm` (one PET voxel) or
  `max_rotation_deg` (shown, not counted as a warning), and a counted warning above
  `settings.motion_check.warn_displacement_mm` (2 mm). Nothing is resampled and no
  transform is written: the outputs are those of PETPrep's `--hmc-off`. A late-frame
  check (stage `frame_anomaly`, every PET series) reads the whole-brain mean of every
  frame (the whole-brain TAC, `label-wholebrain_desc-preproc_tacs.tsv`, which PETPrep
  does not write): a late frame off the value its neighbouring late frames predict (a
  leave-one-out log-linear fit over the time gap) by more than
  `settings.late_frames.max_step_frac` is a warning; the report plots the mean per frame.
  A rising late mean is not checked: a bolus infusion rises late.
- **Why:** HMC off is an assumption about anaesthetised animals; a zero FD cannot show
  when it is wrong, and a few rigid registrations cost seconds.

## Identity transforms and petref written even with HMC off

- **PETPrep:** with `--hmc-off`, the identity HMC transforms and the petref are computed in
  the working directory only; `ds_hmc_wf` and `ds_petref_wf` are not built, so neither file
  reaches the derivatives.
- **monkeybiz:** always writes `from-orig_to-petref_mode-image_xfm.txt` (identity when HMC
  is off), the petref, a confounds file whose motion columns are zero, and a note in the
  report.
- **Why:** downstream tools see the same set of files whether or not HMC ran, so nothing
  downstream needs an HMC-on and an HMC-off code path.
- **Also:** PETPrep computes the identity file and the uncorrected-series reference at
  graph-build time; monkeybiz calls the same PETPrep functions inside Nipype nodes, so the
  files live in the working directory with the rest and follow Nipype caching. The file
  contents are unchanged (the identity file is byte-identical, tested).

## Head motion correction with ANTs by default (`--hmc-engine ants`)

- **PETPrep:** HMC is its `init_pet_hmc_wf`: `mri_convert` splits the frames, `fslmaths`
  smooths (`-kernel gauss -fmean`) and thresholds (`-thrp 20`) the frames after
  `--hmc-start-time`, FreeSurfer's `mri_robust_template --satit --iscale --average 0
  --cras --inittp <k>` builds the template and the per-frame LTAs, the earlier frames get
  the first estimated transform, and `LTAList2ITK` writes one ITK file. It needs
  FreeSurfer, FSL and a FreeSurfer licence.
- **monkeybiz:** `--hmc` runs by default the same procedure without FreeSurfer or FSL
  (`monkeybiz/workflows/pet/hmc_ants.py`, setting `hmc.engine: ants`): the frames are
  split, smoothed and thresholded in numpy/scipy (within 0.03 of fslmaths on a frame
  whose maximum is 182; the robust range is FSL's 2nd to 98th percentile), the initial
  frame is chosen by PETPrep's rule, and `hmc.ants.iterations` (5) passes register every
  frame rigidly to the template with `antsRegistration` (MI by default, MeanSquares as
  an option, on frames scaled to one intensity level, as `--iscale`; dense sampling;
  single-threaded; the metric
  restricted to the template's support dilated by 6 mm), move the transforms (every pass
  but the last) to the mean head position (mri_robust_template's unbiased template) and
  rebuild the template as the mean of the aligned frames. The transform file is written by the same nitransforms call as
  `LTAList2ITK`, with the same padding, direction and grid. `--hmc-engine freesurfer` runs
  PETPrep's workflow unchanged. The sidecars record `HmcEngine`.
- **Why:** HMC then needs neither FreeSurfer (nor its licence) nor FSL, and the image
  can leave both out (`WITH_FREESURFER=0`, [containers.md](containers.md)). The engine and
  its metric were chosen on simulated dynamic PET with known motion (a slow drift and a
  step, realistic kinetics, frame timing and noise), where the ANTs engine with mutual
  information recovered the motion of the late frames best, in both the iterated and
  the fixed-frame mode, ahead of the FreeSurfer engine and of ANTs with MeanSquares. On
  real data the engines can differ by a millimetre or more, and real data cannot say
  which is right, so use one engine throughout a study.
- **Also different:** (1) with `--petref template` (and `auto` with HMC on) the
  `desc-hmc_petref` is, as in PETPrep, the robust template itself: the ANTs engine's
  last-pass template, the mean of the aligned preprocessed (smoothed, thresholded,
  intensity-scaled) frames, or the preprocessed initial frame in fixed-frame mode. The engine's other image, the template rebuilt from the raw, unsmoothed
  frames (`hmc_petref.nii.gz` of its `finalise` node, each frame intensity-scaled first
  with `iscale`, so not a physical mean), is only the grid the series is resampled onto,
  the same grid as the template. (2)
  PETPrep's memory policy (fixed frame and `--subsample` above 40 frames or 32 GB) guards
  `mri_robust_template`'s memory, which the ANTs engine does not need (one frame pair per
  job). It applies to the FreeSurfer engine only, as in PETPrep; the ANTs engine
  iterates unless `--hmc-init-frame-fix` is given, whatever the frame count, and never
  subsamples (the two engines are not interchangeable in either mode, so the mode
  follows the user's choice, not a FreeSurfer memory guard). `hmc.json`
  of the ANTs engine records what the policy would have decided
  (`freesurfer_memory_policy`); with the FreeSurfer engine `fixed_by_memory_policy`,
  `fixed_frame_warning`, a warning of stage `hmc` and the report Summary say that the
  frame was fixed. (3) mri_robust_template stops
  iterating when the updates fall below 0.03; the ANTs engine runs a fixed number of
  iterations and warns when the last one still moved the frames by more than
  `hmc.ants.update_warn_mm` (0.3 mm). (4) The passes and their updates are in the
  HMC QC (`hmc.json`: `n_passes`, `iterations`).

## TACs in kBq/mL, with a nested units field

- **PETPrep:** has no unit handling. TACs are voxel means in whatever units the input PET
  has, and the TAC sidecar copies the flat `Units` string from the raw PET sidecar.
- **monkeybiz:** TACs are always written in kBq/mL (Bq/mL input is divided by 1000 at TAC
  extraction; image derivatives keep the input units). The TAC sidecar carries both the
  flat `"Units": "kBq/mL"` and the nested `"radioactivity": {"Units": "kBq/mL"}`.
- **Why:** one unit across datasets. The nested field is what
  `petfit:::detect_original_tac_units` reads; without it PETFit assumes Bq and
  `create_petfit_combined_tacs` would scale kBq/mL values by 0.001 again
  (`docs/petfit-contract.md`).

## ANTs anatomical pipeline against NMT31Sym instead of FreeSurfer against MNI

- **PETPrep:** the anatomical side is sMRIPrep: FreeSurfer `recon-all` surfaces and
  segmentations, and normalisation to the human MNI152 templates.
- **monkeybiz:** reimplements the anatomical side with ANTs (brain extraction,
  Atropos tissue segmentation with template priors, nonlinear registration) against the
  NMT v2 symmetric macaque template (`tpl-NMT31Sym`), with the CHARM and SARM atlases
  and the subject tissue segmentation as the segmentations for morphometry and TACs.
  The brain mask is the template brain mask carried to the T1w by a registration that
  starts from an `antsAI` head-pose search. Every step is checked against the species
  definition: brain volume (`brain_volume_ml_range`), the Dice of the template brain mask
  with the T1w brain mask (`normalisation.min_template_mask_dice`), the SyN Jacobian,
  and the Atropos GM fraction (`gm_fraction_range`). An Atropos result outside the GM
  range, or an Atropos failure, is replaced by the warped template priors with a
  warning (`SegmentationMethod: template-prior`, the "template-prior fallback" of the
  report); `--no-atropos` uses the priors from the start. `--force-atropos`
  (`species.force_atropos`) disables the fallback for old or unusual T1w images: the
  Atropos result is kept whatever its GM fraction (the warning is still recorded) and an
  Atropos failure stops the run.
- **Why:** FreeSurfer's `recon-all` and the MNI templates are built for human brains and
  do not work on macaque anatomy. PETPrep's PET-side workflows (HMC, native resampling,
  TACs, confounds) are imported unchanged.

## Brain extraction search start: the head cap, and retries from other starts

- **PETPrep:** sMRIPrep's brain extraction (niworkflows `antsBrainExtraction`) starts
  its template registration from one `antsAI` search around the centres of mass of the
  whole images, and keeps its result whatever it looks like.
- **monkeybiz:** the `antsAI` head-pose search moves a copy of the T1w cut to a sphere
  (`species.normalisation.brain_extraction.initialisation.crop_radius_mm`) around the
  head cap, the top `head_cap_depth_mm` of the head mask along the world superior axis
  (`initialisation.start: head_cap`; `centre_of_mass` uses the centre of mass of the whole
  T1w instead). When
  the carried template mask is outside `brain_volume_ml_range` widened by
  `normalisation.brain_extraction.template_mask_margin_frac`, the search ended on its
  translation boundary, a scale factor of the quick registration is outside
  `normalisation.brain_extraction.scale_range`, or the template brain masks carried onto
  the T1w by the unmasked head registration and by the masked brain registration overlap
  with a Dice coefficient below `normalisation.brain_extraction.min_head_brain_dice`, the
  quick registration is retried from a candidate set: the head registration's own affine
  first (when the head registration gave a mask), then the search and the registration from the crop centre moved by each of
  `initialisation.retry_offsets_mm` and, when the orientation check (`auto` mode)
  corrected the header, the plain header start. Among the starts within the scale range
  and whose mask volume is not below the widened range (failing that, those not below
  the range, then those within the scale range, then all), the one whose own affine
  gives the lowest masked Mattes MI
  (the T1w carried onto the template grid, measured inside the dilated template brain
  mask) is kept; every start is recorded in
  `brain_volume_qc.json`, and a template mask still outside the range after every start
  is the warning "Brain extraction failed" (judged against the same widened range), which
  refuses `--anat-derivatives` reuse.
- **Why:** on a macaque T1w the field of view holds much neck, jaw and muscle around a
  small brain, so the centre of mass of the whole image lies well below the brain and a
  search from it can settle on the wrong part of the head; the top of the head is a
  stable landmark close to the brain. One start can still fail on an unusual head pose
  or a thick scalp, which the volume, boundary and scale checks detect, so the
  registration is retried rather than left with an unusable mask; the masked score
  compares the registered affines on the brain itself, which the search pose's overlap
  score, computed on the crop each search saw, cannot.

## T1w orientation check before the anatomical workflow (`--t1w-orientation auto`, an option)

- **PETPrep:** trusts the T1w header (sMRIPrep conforms the image to RAS by its header);
  a header whose anatomical labels are wrong goes through unnoticed.
- **monkeybiz:** trusts the header by default too (`settings.t1w_orientation: header`).
  With `--t1w-orientation auto`, before N4 and the brain extraction, the T1w is compared with the
  template head in each of the 24 proper axis rotations (a short rigid MI registration
  from each, at `species.orientation_check.resolution_mm`, single-threaded, run in
  parallel); the poses are ranked by the full-domain MI (the whole T1w carried in each
  final pose into the whole template domain) and the best is snapped to the nearest axis
  rotation. When that is not the identity and the margin to the next pose is at least
  `species.orientation_check.min_margin`, a working-directory copy of the T1w with the
  header rotated (qform and sform `R @ affine`, data bytes unchanged) is used by every
  later step, and a warning (stage `orientation`) names the rotation. A smaller margin
  keeps the header, with a warning. The raw file is never
  modified; `desc-preproc_T1w` and every T1w-space output carry the corrected header,
  and each anatomical sidecar records the decision (`T1wOrientation`). A surrogate T1w
  (a subject without an MR image, `--surrogate-anat`) always keeps its header: the
  pipeline wrote it (the donor placed in the subject's CT world, in the head pose of the
  PET/CT bed), and on a tilted pose the check could mistake the tilt for a mislabel.
- **Why:** macaque T1w images are acquired in animal positions that scanner software
  does not describe well: an animal lying sphinx-like in a scanner told "head first
  supine" gives a header rotated by 90 degrees about the left-right axis. The
  brain-extraction search covers about +-18 degrees and cannot recover that (the brain
  mask comes out at a few mL or far too large); widening the search does not fix such
  images and breaks correct ones. Correcting the header once, at
  the start, keeps the T1w, the CT and the PET in one correctly labelled space. It is an
  option, not the default, because it costs about 15 s per subject and can be ambiguous
  on a nearly symmetric head; it is for data whose headers may be wrong.

## Quick brain-extraction registration with a fixed brain mask

- **PETPrep:** antsBrainExtraction's (and so sMRIPrep's) quick template registration is
  unmasked: the metric covers the whole template head.
- **monkeybiz:** restricts every stage of that registration (rigid, affine, SyN) to the
  template brain mask dilated by
  `species.normalisation.brain_extraction.fixed_mask_dilation_mm`, and records an
  unmasked rigid plus affine registration beside it for comparison: the ratio of its
  determinant to the masked one above `max_head_brain_det_ratio` is an advisory (it does
  not count as a warning and does not refuse `--anat-derivatives` reuse), shown with a
  panel of the top of the brain in the report.
- **Why:** on macaques with a thick scalp and temporal muscle over the vertex the
  unmasked mutual information stretched the template brain through the skull into the
  muscle (scales well above 1.1 on one axis), while staying inside the plausible scale
  and volume ranges, and Atropos then labelled the muscle as tissue.

## Brain-mask refinement: tissue refinement and a CT skull clip

- **PETPrep:** takes the anatomical brain mask from sMRIPrep and does not refine it; the
  CT plays no part in the anatomy.
- **monkeybiz:** the template brain mask carried onto the T1w is refined in two guarded
  steps: a four-class Atropos tissue refinement (as ANTs brain extraction does), then,
  when the subject has a CT, a clip to the CT cranial cavity (the bone closed, then the
  cavity separated from the neck canal by a morphological opening). One CT per subject (the
  session CT acquired closest to the T1w) is registered to the T1w in the anatomical
  stage, with the PET stage's CT code and parameters, and the PET workflow of that
  session reuses the transform. The refined mask is `desc-brain_mask`; the carried mask
  is also written, as `desc-template_mask`. The CT to T1w transform of the clip is kept
  as an anatomical derivative, `anat/sub-<label>_from-ct_to-T1w_mode-image_xfm.txt`, for
  every subject with a CT, PET or not (PETPrep has no subject-level CT registration; the
  copy under `pet/` keeps its name and is unchanged). A step that removes or adds more than
  `species.brain_mask_refinement.max_change_frac` of the mask, or takes it below the
  species volume minimum, or whose CT to T1w registration fails its check (Dice and volume
  ratio of the CT skull interior with the mask), is not used (warning, stage `brainmask`).
- **Why:** the template mask follows the brain-extraction registration, which can be
  imprecise at the vertex: the mask can bulge into dura and scalp (several mL outside the
  CT skull interior) while its volume stays plausible, and Atropos,
  which runs inside the mask, labelled the scalp as tissue; the whole-brain TAC, the
  tissue segmentation, the GM fraction and the PET-space brain mask all inherited it.

## Normalised bundled LUTs, with `Full_Name` as the region name

- **PETPrep:** passes the segmentation's look-up table to `ExtractTACs`, which names each
  TAC column (and `morph.tsv` row) from the LUT's second column.
- **monkeybiz:** passes its own normalised LUTs from `monkeybiz/data/luts/` (columns
  `index`, `name`, `abbreviation`, written by `scripts/normalise_luts.py`), never the
  TemplateFlow originals. For CHARM and SARM `name` is the `Full_Name` column.
  Whitespace and `/` in names are replaced by `_`.
- **Why:** the TemplateFlow LUTs' second column is an abbreviation, several of which contain `/`. One
  normalised format keeps TAC columns and `morph.tsv` names identical, which PETFit needs
  to pair them.

## PET-space brain mask: the T1w brain mask, no PET-derived mask

- **PETPrep:** `desc-brain_mask` in PET space is the union of a mask thresholded from the
  PET reference (`_smooth_binarize(petref, fwhm=10.0, thresh=20.0)`, largest connected
  component) and the T1w brain mask carried onto the PET grid (`t1w_mask_tfm`, then
  `merge_mask`); the confounds use it.
- **monkeybiz:** `desc-brain_mask` in PET space (and the confounds' brain mask) is the
  T1w brain mask carried onto the petref grid through the final PET to T1w
  coregistration (`FixHeaderApplyTransforms`, `GenericLabel`). Nothing in monkeybiz
  derives a brain mask from PET intensity; PETPrep's HMC internals keep the masks they
  build for themselves. The CT frame-of-reference check and the coregistration QC use no
  PET mask either (see the coregistration entry).
- **Why:** on a whole-head field of view with a tracer whose brain uptake is not dominant
  the smooth-and-threshold mask is the whole head and neck (several hundred mL, its
  centroid centimetres below the brain), and no smoothing or
  threshold finds the brain because the brain is not the hottest structure. United with
  the T1w mask it would make `global_signal`, DVARS and the crown mask head-and-neck
  quantities.

## Species head radius for framewise displacement

- **PETPrep:** `FramewiseDisplacement` converts rotations to millimetres with its default
  radius of 50 mm (a human head).
- **monkeybiz:** sets the `fdisp` node's `radius` from the species definition
  (`head_radius_mm`, 30 mm for cynomolgus and rhesus).
- **Why:** a macaque brain is roughly 30 mm in radius; 50 mm would overstate the
  displacement caused by a given rotation by about two thirds.

## PET reference image: `twa` by default, a `twa-window` option, `auto` without the four candidate registrations

- **PETPrep:** `--petref auto` (the default) builds four candidates (the HMC template, and
  the time-weighted average, sum and first-5-minute images of a motion-corrected copy of
  the series), coregisters each to the T1w and keeps the one with the lowest cost. With HMC
  off, the template candidate is the time-weighted average of the uncorrected series.
- **monkeybiz:** the default is PETPrep's whole-scan time-weighted average `twa`, with
  HMC on or off. monkeybiz adds the strategy `twa-window` (`--petref twa-window`, implied
  by `--twa-window START END`): the frame-duration-weighted
  mean of the frames whose midpoints fall within `settings.petref.window_min` (`[0, 5]`
  minutes after `InjectionStart` by default). If no
  frame midpoint falls within the window the first frame is used, with a warning. On a
  schedule whose frame edges fall on the window edges, `[0, 5]` is PETPrep's `first5min`
  image (which weights each frame by its part of the first 300 s after `TimeZero`). The
  petref sidecar records `PetrefStrategy` and, for `twa-window`, `PetrefWindowMin`. With HMC on, PETPrep's
  HMC template is built unchanged and used as the motion reference; it is the petref only
  with `--petref template`. `auto` is the HMC template with HMC on (the image PETPrep
  writes as `desc-hmc_petref` whatever the selection) and the time-weighted average with
  HMC off (the image PETPrep's HMC-off template candidate is). `template`, `twa`, `sum`
  and `first5min` behave as in PETPrep (`template` with HMC off becomes `twa` with a
  warning, as in PETPrep), using PETPrep's own image functions. They are computed from
  the native motion-corrected series (`desc-preproc_pet`), not from a second resampled
  copy; both come from `ResampleSeries` with the same transforms onto the same grid.
- **Why:** the petref is what the PET to T1w coregistration registers and what the report
  panels show. The whole-scan average has the most counts and shows the head outline, the
  better reference for most tracers; `twa-window` is for a tracer whose late frames lose
  structure, since its early frames carry flow-like contrast across the brain while the
  whole-scan average is dominated by the long late frames. The four coregistrations of
  `auto` exist to choose
  among PETPrep's registration methods, which monkeybiz replaces with its CT-initialised
  ANTs coregistration; the dynamic series is resampled only once.

## Confounds: `fd_above_threshold`, a description for every column, thresholds in the settings

- **PETPrep:** frames are flagged only through the `motion_outlierXX` spike columns (FD
  above `--fd-spike-threshold` or standardised DVARS above `--dvars-spike-threshold`), and
  the sidecar describes only the six motion parameters and the four mean signals.
- **monkeybiz:** keeps PETPrep's table and adds `fd_above_threshold` (1 where FD exceeds
  the settings' `fd_threshold_mm`) after `framewise_displacement`, and writes a
  `Description` for every column. The two thresholds come from the settings
  (`fd_threshold_mm`, `dvars_threshold`; 0.5 mm and 1.5, PETPrep's defaults).
- **Why:** an FD-only flag can be read without untangling the DVARS-driven spikes, which in
  PET follow the tracer kinetics (in a PETPrep run of a human dataset most frames can be
  flagged that way).

## PET to T1w coregistration: ANTs rigid, initialised from the CT

- **PETPrep:** `--pet2anat-method auto` (the default) runs FreeSurfer `mri_coreg` and an
  ANTs registration and keeps the better one; `mri_coreg`, `mri_robust_register`, `ants`
  and `identity` can be chosen. No CT is used.
- **monkeybiz:** one rigid `antsRegistration` (MI) of the petref to the bias-corrected
  T1w, restricted to the dilated T1w brain mask, with the pyramid and every other number
  from the settings (`coreg`; smoothing given in PET voxels and converted to mm).
  When a same-session CT is available (and `--no-ct-init` is not given) it is initialised
  from the chain `PETref -> CT -> T1w`. `Transform(PETref -> CT)` depends on
  `settings.ct.frame_of_reference`: in the default `assert` mode a rigid PET-to-CT
  registration runs from the header position (fixed mask: the CT head,
  `settings.ct.body_threshold_hu`,
  dilated by `species.ct_morphology.ct_head_dilation_mm` so that the head outline is inside
  it, within the PET field of view; with the skull interior as the mask the registration
  could wander by more than a centimetre between random seeds); when its displacement from
  identity is within `settings.ct.header_tolerance_mm` (at the skull-interior centroid) and
  `header_tolerance_deg`, the headers are trusted and identity is used, otherwise the
  registered transform is used with one warning (`identity` trusts the headers without
  a check, `register` always uses the registration); that registration moves the
  time-weighted average of the whole scan, on the petref grid, whatever the petref
  strategy (an early-window petref shows little of the head outline that constrains
  this check; `ct_qc.json` records `FrameCheckImage: twa`). `Transform(CT -> T1w)` is a
  rigid MI registration started from the translation that aligns the CT skull interior
  with the T1w brain; with `--ct-starts rotated` (`settings.ct.registration_starts`, an
  option that costs about 5 to 15 minutes per CT) also from rotated copies of that start
  (`settings.ct.t1w_start_rotations_deg`, -60 to 60 degrees about the left-right axis),
  keeping, among the results whose CT skull interior overlaps the T1w brain mask with at
  least `species.ct_morphology.min_skull_brain_dice`, the best final MI unless it beats
  the translation-only result by less than `settings.ct.t1w_start_min_improvement` (the
  head pose of an animal can differ by some 45 degrees between PET/CT and MR, and from
  the translation only the registration can stop more than 30 degrees short). The coregistration QC (`coreg_qc.json`) records the initial-to-final
  difference and the Dice between the CT skull interior carried to the T1w through
  `Transform(CT -> T1w)` and the T1w brain mask. Without a CT it starts from an
  `antsAI` rotation and translation search of the petref against the T1w on 2 mm copies,
  restricted to the T1w brain mask dilated by `settings.coreg.search_mask_dilation_mm`
  (the search of the brain extraction; ANTs' centre-of-mass start can end centimetres
  off on a whole-head field of view), and a warning says that no CT check is available. With or
  without CT the QC also records the brain-to-shell contrast of the petref under the
  final transform (`settings.coreg_contrast_min`; it catches gross failures only, such
  as a registration that missed the brain, not errors of 1 to 2 cm) and warns above
  `settings.coreg.max_initial_to_final_deg` of initial-to-final rotation. Without a CT the
  registration is also rerun from two perturbed starts (+-`multistart_shift_mm` along
  the inferior-superior axis, +-`multistart_rot_deg` about the left-right axis) and a
  warning is written when the three results disagree by more than one PET voxel or
  `multistart_max_disagreement_deg`; the "no CT check" warning and the PET-on-T1w panel
  remain the safeguard. The two CT
  transforms are written as `from-petref_to-ct_mode-image_xfm.txt` and
  `from-ct_to-T1w_mode-image_xfm.txt`; the coregistration keeps PETPrep's name,
  `from-petref_to-T1w_mode-image_xfm.txt` (only this direction is written, as in
  PETPrep; the inverse exists in the working directory only).
- **Option:** `--coreg-dof affine` (`settings.coreg.dof`, rigid by default)
  adds an Affine stage after the Rigid one for PETref to T1w and CT to T1w (the PETref
  to CT check stays rigid), for an animal whose T1w predates growth. The transforms are
  registered as affine (label safe), the PETref to T1w fixed mask is dilated by
  `coreg.affine_mask_dilation_mm` (10 mm) instead of 5 mm (with 5 mm the affine
  registration of the synthetic phantom shrank the PET by 11 to 15 %; with 10 mm it
  recovered a 1.05 header scale within 0.5 %), and the scale factors are recorded and
  checked against `coreg.affine_scale_range` and `coreg.affine_max_anisotropy` (the
  ratio of the largest to the smallest factor). PETPrep offers only rigid (6 dof) and
  bbregister-style options. Experimental: an affine transform also absorbs whatever else
  looks like a scale, so the anisotropy limit can be exceeded and the CT Dice fall; the
  T1w-age advisory does not suggest it.
- **Why:** `mri_coreg` and the human defaults behind `auto` assume a human head; the CT
  images bone, which MR and PET barely show, so it gives an independent, anatomy-based
  starting point and a check on the final registration. The PET and CT come from one
  scanner session, so their geometry is asserted by a check rather than assumed.

## Reproducibility: single-threaded rigid registrations

- **PETPrep:** every ANTs call gets `--omp-nthreads` threads.
- **monkeybiz:** the rigid registrations (PETref to CT, CT to T1w and PETref to T1w, plus
  the two multi-start restarts of PETref to T1w without a CT), both `antsAI` searches
  (brain
  extraction, and the PETref to T1w start without a CT) and the brain extraction's quick
  registration (rigid, affine and SyN, every start) and unmasked head registration run
  single-threaded whatever
  `--omp-nthreads` (`NSLOTS=1` and `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1`); N4, the SyN
  normalisation, Atropos and resampling keep `--omp-nthreads`. The confounds TSV columns are
  written in
  a fixed order (PETPrep's where known, then alphabetical).
- **Why:** ITK's multi-threaded metric sums change with the thread count, and so do the
  results: between two multi-threaded runs of the same session the PET-to-CT header
  residual can move by half a millimetre and small-region TACs by tens of percent, and
  a quick brain-extraction registration can land in a different optimum altogether.
  Single-threaded, two runs give identical transforms. The rigid registrations take
  seconds to a few minutes on small masked images; the brain extraction search takes
  about two minutes single-threaded, and its quick registration about two and a half.
  The threaded stages (N4, SyN, Atropos, resampling, and so everything downstream of
  them) are not bitwise reproducible across runs, even at a fixed `--omp-nthreads`
  (brain-mask volumes differ by well under 0.1 %). PETPrep's confounds workflow writes
  the derivative and square columns in a varying order between sessions.

## Python warnings not suppressed (`PETPREP_DEV=1`)

- **PETPrep:** a release build replaces `warnings.warn` with a function that logs to the
  `py.warnings` logger, and sets `PYTHONWARNINGS=ignore`.
- **monkeybiz:** sets `PETPREP_DEV=1` before importing PETPrep, which skips that
  replacement; Python warnings are shown as usual.
- **Why:** PETPrep's replacement does not accept the `skip_file_prefixes` keyword that
  matplotlib 3.11 passes on Python 3.12, so any matplotlib warning raised `TypeError` and
  crashed PETPrep's confounds correlation plot.

## Command line: sessions skipped per session, repeatable `--seg` and `--ref-mask-name`, `--dry-run`

- **PETPrep:** drops a whole *subject* lacking PET or T1w with a warning and errors when
  no subject is left; `--seg` and `--ref-mask-name` take one value each; there is no dry
  run; `analysis_level` accepts only `participant`.
- **monkeybiz:** plans each (subject, session): a session is skipped with a logged reason
  (`no T1w for subject`, `no PET in session`) and the run continues; the T1w may come from
  any session of the subject. With several T1w images PETPrep takes the first; monkeybiz
  takes the one acquired closest to the PET (`acq_time` of the `*_scans.tsv` files, the
  same-session one breaking a tie; the order by session and run without recorded
  times), records the
  gap as `T1wAgeAtPetYears` (session `qc.json`, anatomical sidecars, report, group
  table) and warns above `species.t1w_max_age_years` (lab animals are often imaged once
  by MR and by PET for years afterwards). A subject with a T1w and no PET is not dropped: its
  anatomical workflow runs (PETPrep's `--anat-only` behaviour, without the flag);
  `--anat-only` does this for every subject with a T1w. `--seg` and `--ref-mask-name` are
  repeatable (defaults from
  each subject's species definition). `--dry-run` prints the plan (with each subject's
  species), the settings and the config file checksums and writes nothing. `--config`,
  `--species`, `--species-file`, `--no-ct-init`, `--no-atropos`, `--force-atropos`,
  `--twa-window`, `--coreg-dof`, `--t1w-orientation` and `--ct-starts` are additions (see "Configuration: one optional
  settings file, species from participants.tsv" below); `--hmc-init-frame-fix` also has
  a `--no-` form because its default comes from the settings. `group` writes the group table (see "Group
  table" below). `--output-spaces` is recorded in the config but does not change
  outputs (the dynamic PET is resampled only once, on its native grid). PETPrep flags for
  features monkeybiz lacks (FreeSurfer surfaces, PVC, MNI spaces, carbon tracking, ...)
  are not offered; `--notrack` and `--low-mem` are accepted and do nothing, and
  `--derivatives` only
  adds its folders to `DatasetLinks` (anatomy reuse is `--anat-derivatives`, below).
  The parser is monkeybiz's own copy of PETPrep's groups, flag names and help texts:
  building PETPrep's parser contacts PyPI and GitHub, and monkeybiz sets
  `NIPYPE_NO_ET=1` before importing Nipype or PETPrep so that nothing phones home.
  `--help` shows the defaults of the settings in effect (a pre-parser reads `--config`,
  `--species` and `--species-file` first), and a flag that changes a setting is recorded
  as an override. Flags cannot be abbreviated (`allow_abbrev=False`;
  PETPrep's parser allows it): `--no-hm` or `--twa` would otherwise be taken for a
  longer flag and bypass the `--no-hmc` guard and the `--twa-window` implication.
- **Why:** some animals have no T1w, a study often needs several atlases and reference
  regions per run, and the rest has no macaque equivalent.
- **Also:** `dataset_description.json` adds `Species`, `Template`, `ConfigFiles` and,
  when the command line changed a setting, `ConfigOverrides`, and a
  `Species` per subject under `AnatomicalSources`.

## Configuration: one optional settings file, species from `participants.tsv`

- **PETPrep:** has no configuration file: every processing choice is a command-line
  flag with a default in `petprep.config`, and the species is always human.
- **monkeybiz:** the processing settings (head motion correction, PET reference, CT,
  coregistration, QC thresholds) are defined, with a built-in default each, in
  `monkeybiz/conf/schema/settings.schema.json`. PETPrep's flags keep their names and
  change them for one run; everything else is reached through one optional
  `--config FILE.json`, grouped as the schema, validated when monkeybiz starts (an
  unknown key or a wrong value stops it with the key's path). Precedence: flag, then
  file, then default. The effective settings are written to
  `logs/settings-<sha>.json`, and their path and sha256 go into every sidecar's
  `ConfigFiles`, the description and the report. The species definition (template,
  atlases, reference regions) is bundled per species and chosen per participant from
  the BIDS `species` column of `participants.tsv` (`--species auto`, the default;
  `Macaca fascicularis` is `cynomolgus`, `Macaca mulatta` `rhesus`); a participant of
  missing or unknown species is skipped with a logged reason, as one without a T1w is.
  `--species NAME` forces one, `--species-file` loads a custom definition, and a
  `species` group in the config file changes single species values (merged onto each
  participant's definition and validated; the merged definition is written to
  `logs/species-<name>-<sha>.json` and its checksum recorded).
  `examples/settings_example.json` spells out the built-in defaults.
- **Why:** users run the container on many measurements with different tracers and
  injection protocols; a study-specific YAML inside the package would have to be
  installed or mounted for every one, while the command line plus one small JSON file
  covers each case. The macaque species differ in template and atlases, which PETPrep
  never needs to choose; BIDS already records the species.

## Anatomical reuse matched by T1w content, `--anat-derivatives`

- **PETPrep:** reuses precomputed sMRIPrep anatomical derivatives given with
  `--derivatives`, looked up by the subject label of the current dataset.
- **monkeybiz:** `--anat-derivatives STUDY_DIR ...` takes whole study folders (raw data
  plus monkeybiz derivatives) and matches the current T1w against every raw T1w of the
  source study by a content checksum (voxel data and affine), never by subject label. The
  matched subject's anatomical derivatives are copied under the new label, with `Sources`
  pointing at the source study (`bids:<link>:` URIs, the study added to `DatasetLinks`),
  `ReusedFrom` and `SourceT1wChecksum`; species or template revision mismatches and
  incomplete derivatives are reported and not used, and so are (unless
  `--anat-derivatives-force`) a source made by another monkeybiz minor version (a patch
  difference is accepted) and a source
  subject whose brain extraction or normalisation raised a warning (a failed brain
  extraction, the template brain mask outside the template-mask plausibility range (the species volume range widened by `template_mask_margin_frac`) from every start tried,
  among them); advisories of those stages (a head-pose search that ended beyond its
  rotation grid) do not refuse. `--derivatives` is kept for PETPrep
  command lines and only adds its folders to `DatasetLinks`. Every anatomical sidecar
  records `SourceT1wChecksum`, and
  `dataset_description.json` lists `AnatomicalSources` per subject. See
  [usage.md](usage.md#reusing-anatomical-derivatives-across-studies).
- **Why:** the same animals are often scanned with the same MR image in many studies,
  where each study names the animal differently, so a label lookup would miss every reuse (or
  worse, pick another animal that happens to share a label).

## Surrogate T1w for subjects without an MR image, `--surrogate-anat`

- **PETPrep:** has no route for a subject without an anatomical image; such a subject is
  not processed.
- **monkeybiz:** with `--surrogate-anat auto` (or `--surrogate-subjects`) a subject with
  PET and a CT but no T1w gets a surrogate T1w taken from another animal. Every donor of the
  pool (this study and the `--anat-derivatives` studies, deduplicated by T1w content,
  species-filtered, never a surrogate) is registered to the subject's CT with a rigid
  transform plus one global scale (the bridge: CT to CT where the donor has a CT, else CT
  to T1w), scored on how well the subject's cranial cavity fits the donor brain mask,
  guarded (skull Dice, volume ratio, scale, and anisotropy for the affine option), and the
  best donor's T1w is written to `sourcedata/` with a header that carries the scale. A run
  has three passes: the subjects with a T1w; the surrogates (one subject at a time, its
  candidates in parallel); the subjects with a new surrogate. Precedence: a raw T1w always
  wins (a saved surrogate is then ignored with a warning), else a saved surrogate is used
  (also without the flag), else the flag generates one, else the subject is skipped with
  the logged reason. The PET to T1w coregistration stays rigid; the scale is in the
  surrogate, never in a cross-subject PET registration. Flagged in: `SurrogateAnatomy` in
  every sidecar of the subject (anatomical, PET and TAC), a counted warning of stage
  `surrogate_anatomy` in every session, the Surrogate anatomy section of the report with
  the full candidate table, and the `surrogate` column of the group table. The donor
  identity is the raw T1w content checksum. See [surrogate.md](surrogate.md) and
  [usage.md](usage.md#subjects-without-an-mr-image-surrogate-t1w).
- **Why:** the CT fixes the size of a head and the MR is not always available. Scale from
  the bone, shape from the donor, is the best that can be done without a subject image, and
  it is far better than losing the subject, as long as it is never mistaken for the
  subject's own anatomy.

## TACs on the native PET grid, with the labels carried to PET space

- **PETPrep:** resamples the motion-corrected series to T1w space (`pet_anat_wf`) and
  then again onto the segmentation grid inside `init_pet_tacs_wf` (`resample_pet`), and
  extracts the TACs there; the reference-region mask is moved onto the PET by header
  affines only (`resample_mask`).
- **monkeybiz:** leaves the series on the petref grid (`desc-preproc_pet`) and carries
  the T1w-space atlases, reference masks and T1w brain mask onto that grid instead, with
  `antsApplyTransforms --interpolation GenericLabel` through the registry's
  `Transform(T1w -> PETref)` (niworkflows' `FixHeaderApplyTransforms`, as PETPrep uses for
  its T1w mask in PET space, so the labels share the series' exact affine). PETPrep's
  `init_pet_tacs_wf` and `init_pet_ref_tacs_wf` are then called unchanged; their internal
  resampling steps see matching grids and copy.
- **Why:** the dynamic PET is resampled exactly once, and region means
  are taken over PET voxels rather than over interpolated values on a finer grid.
- **Also:** only one reference-TAC workflow is built per region, from the corrected
  series; PETPrep's `init_pet_fit_wf` builds a second one on the raw series that writes
  the same file name.

## PET-grid coverage tables and low-coverage warnings

- **PETPrep:** no equivalent; `morph.tsv` volumes and TACs come from the same T1w-space
  segmentation.
- **monkeybiz:** writes `desc-preproc_seg-<atlas>_coverage.tsv` per atlas (and
  `label-<ref>_desc-ref_coverage.tsv` per reference region) with `index`, `name`,
  `volume-mm3-anat` (the `morph.tsv` volume), `volume-mm3-pet`, `n-voxels-pet` and
  `coverage-frac`, and a JSON whose `Warnings` names every region below
  `settings.coverage_min_frac` or `settings.min_pet_voxels` (atlas regions) or below the
  stricter `settings.reference_coverage_min_frac` and `reference_min_pet_voxels`
  (reference regions, 0.7 and 20 voxels at 1.2 mm: a reference region is the denominator
  of every outcome, and whole GM at 58 % coverage can give a TAC some 20 % off, while an
  eroded semiovale can lose up to a quarter of its volume through label resampling
  alone);
  a reference region below its definition's `min_volume_mm3` gets one more entry. The
  thresholds used are recorded in the JSON (`CoverageMinFrac`, `MinPetVoxels`), and the
  subject and group reports read the pipeline's verdict (the JSON and the coverage
  summary in `qc.json`) rather than applying the rule again. The TAC sidecar repeats the
  warnings; regions are never dropped from the TAC table. A region with no PET voxel has
  no TAC column (PETPrep's `ExtractTACs` only reports labels present in the image); LUT
  labels absent from the T1w-space atlas are listed in one further warning per atlas, so
  every LUT name missing from the TAC columns is traceable from the sidecar; a reference
  region with no anatomical volume gets one "empty in T1w space" warning instead. The
  subject tissue segmentation is always carried to the PET grid, whether or not `tissue`
  is a `--seg` atlas; when it is, its one warp serves both files. An atlas
  used by both `--seg` and a reference region (SARM3 for `cerebellum`) is warped to the
  T1w twice, once per workflow: a few seconds of
  `antsApplyTransforms` against coupling the two workflows (documented choice).
- **Why:** morphometry is anatomical, TACs are PET-grid means; at macaque
  scale small regions cover a handful of PET voxels, and the table makes the difference
  visible. The `_coverage` suffix is not read by PETFit.

## Reference regions: species definitions, centrum semiovale recipe

- **PETPrep:** `--ref-mask-name` names one region of the segmentation (FreeSurfer or
  a TemplateFlow atlas); one reference TAC.
- **monkeybiz:** every reference region is defined in the species definition
  (`species.reference_regions`), either as atlas labels or as a recipe; the defaults are
  cerebellar grey matter (SARM3), whole-brain grey matter (the subject tissue
  segmentation) and a centrum semiovale approximation. The semiovale recipe takes the
  subject WM probability at or above `wm_probability_min`, superior to the top of the
  template ventricles, erodes it by `erode_mm` (1.2 mm, one PET voxel) and keeps every
  connected component of at least `min_component_mm3` (20 mm3); keeping the largest
  component only leaves one hemisphere of some 40 to 100 mm3, too few PET voxels for a
  usable TAC. Both numbers, and the 50 mm3 `min_volume_mm3`, are marked VERIFY. A
  reference region below its `min_volume_mm3` or below the reference coverage
  thresholds is still written, with `Warnings` in its TAC sidecar, and the TAC figure
  draws it dashed and labelled "(failed check)" so the figure agrees with the
  reference-region table. A third type, `probseg` (an option), thresholds the
  subject posterior of one class (`class` GM, WM or CSF, at least `min_probability`);
  the cynomolgus definition defines `wholegmp50` (not a default) to compare with the
  hard-label `wholegm` (not `wholegm_p50`: region names are BIDS labels, letters and
  digits only). A second recipe, `lowspill_wm` (the default region `lowspillwm`), keeps
  the subject white matter whose estimated grey-matter spill-in is low: the binary
  grey-matter structures (subject GM, CHARM and SARM level 1) are smoothed by a Gaussian
  of `psf_fwhm_mm` (3 mm, `--lowspillwm-fwhm`) and white matter at most
  `max_spill_frac` (0.15, `--lowspillwm-spill-threshold`) is kept, without the white
  matter nearest to the midbrain, cerebellum, pons or medulla (SARM level 1); no plane
  cut and no erosion. Every reference TAC records its roughness (`Roughness`, the RMS of
  the second differences over the mean after `settings.late_frames.after_s`), with an
  advisory above `settings.late_frames.max_roughness` (shown, not counted as a warning: a
  reference TAC can be smoothed before modelling and is often not used when blood data
  exist; none for a region that already failed its volume or coverage check; one
  sentence when a single frame drives it); PETPrep records nothing of the kind.
- **Why:** these reference regions have no FreeSurfer or atlas label in the macaque
  templates (no NMT v2 atlas labels the cerebral white matter); defining them in the species definition
  keeps species knowledge out of code.

## TAC sidecar: provenance, atlas, warnings and body weight

- **PETPrep:** the TAC sidecar has `FrameTimesStart`, `FrameDuration`,
  `InjectedRadioactivity`, `InjectedRadioactivityUnits`, `TaskName` and the raw `Units`.
- **monkeybiz:** the same keys (from PETPrep's `prepare_timing_parameters`, `Units` set
  to `kBq/mL`, see above) plus `radioactivity.Units`, `Sources`, `Atlas`, `AtlasLevel`
  (the CHARM or SARM level, null otherwise), `TemplateRevision`, `Warnings` and
  `body_weight` (kg, from the session's row of `sub-<label>_sessions.tsv`, else the
  subject's row of `participants.tsv`). `body_weight`, `InjectedRadioactivity` and
  `InjectedRadioactivityUnits` are omitted when unknown, never written as null: PETFit
  0.1.3 reads a JSON null as a zero-length value and `create_petfit_combined_tacs` then
  fails ("`bodyweight` must be size N or 1, not 0"). A reference TAC whose mask is
  empty gets one `Warnings` entry saying so (empty in T1w space, or else on the PET
  grid).
- **Why:** every derivative records its sources, and atlas-derived files their atlas,
  level and template revision, so that each number can be traced; `body_weight`, `InjectedRadioactivity` and
  `InjectedRadioactivityUnits` are what PETFit reads from the TAC sidecar
  ([petfit-contract.md](petfit-contract.md)); weight is per session because it changes between scans.

## NMT31Sym template, no MNI spaces, no surfaces, no PETSurfer, no PVC

- **PETPrep:** normalises to MNI152 templates (always `MNI152NLin2009cAsym`), resamples
  the PET into standard spaces, and offers FreeSurfer surfaces, CIFTI outputs, PETSurfer
  (`--pvc-tool petsurfer`) and partial-volume correction.
- **monkeybiz:** the only template is `tpl-NMT31Sym`, at the revision pinned in
  `monkeybiz/data/templateflow/MANIFEST.json` (recorded as `Template` in
  `dataset_description.json` and `TemplateRevision` in atlas-derived sidecars). The T1w is
  written in NMT space (`space-NMT31Sym_desc-preproc_T1w`) with both composite
  transforms; the dynamic PET stays on its native grid. No surfaces, CIFTI, PETSurfer or
  PVC.
- **Why:** MNI templates and FreeSurfer surface reconstruction are human; NMT v2 is the
  macaque standard with CHARM and SARM in register, and resampling the dynamic PET only
  once rules out standard-space PET outputs.

## `--level` gating

- **PETPrep:** `minimal` builds only the fit workflow; `resampling` adds native
  resampling (but does not write `desc-preproc_pet`); `full` adds everything else and
  writes the native `desc-preproc_pet` only when `run`/`petref` is an output space.
- **monkeybiz:** `minimal` writes the anatomical preprocessing and transforms, the HMC
  transforms, `desc-hmc_petref`, the PET-space brain mask and the coregistration (and CT)
  transforms; `resampling` adds `desc-preproc_pet`, the atlases and reference masks in T1w
  space with their `morph.tsv`, and the same labels on the petref grid; `full` adds the
  NMT-space T1w, coverage tables, TACs and confounds.
- **Why:** `desc-preproc_pet` on the native grid is the only resampled series monkeybiz
  has, so it belongs to the resampling level; morphometry needs the
  T1w-space atlases, which are only built when something uses them.

## Tissue segmentation with a vessels label, tissue TACs with a whole-brain column

- **PETPrep:** the T1w `dseg` has the sMRIPrep classes 1 GM, 2 WM, 3 CSF; its TAC tables
  have one column per segmentation label and its `morph.tsv` one row per label.
- **monkeybiz:** the subject tissue segmentation (`dseg`, the `tissue` atlas) has a fourth
  label, 4 `vessels`: the NMT v2 blood-vessel label (`species.template.tissue_priors.vessels`)
  warped onto the T1w, inside the brain mask, replacing the Atropos (or template-prior)
  class of those voxels so the segmentation stays a partition. Vessels are not an Atropos
  class (no prior, no `probseg`; the three `probseg` maps are unchanged) and are left out
  of the GM-fraction check (GM / (GM + WM + CSF)). The `tissue` TAC table has one more
  column after its labels, `wholebrain` (the brain-mask mean, the numbers of
  `label-wholebrain_desc-preproc_tacs.tsv`), and its `morph.tsv` and coverage table the
  matching row `wholebrain` with index `n/a` (no label of the segmentation).
- **Why:** the vasculature and the CSF are separate regions, and GM, WM, CSF, vessels
  and whole brain come in one table. The `wholebrain` morph row keeps the PETFit
  rule that every TAC column is a morph name ([petfit-contract.md](petfit-contract.md)); PETFit reads
  neither the `index` column nor `dseg.tsv`.

## Derivatives PETPrep does not write, and `space-T1w_desc-coreg_petref`

- **PETPrep:** writes no label images in `pet/`; `desc-coreg_petref` is the PET-grid
  reference image used for coregistration (`petprep/data/io_spec.json`). Its anatomical
  segmentations come from sMRIPrep/FreeSurfer.
- **monkeybiz:** also writes, in `pet/`, the atlases, reference masks and subject tissue
  segmentation on the petref grid (`desc-preproc_seg-<atlas>_dseg`,
  `label-<ref>_desc-ref_mask`, `desc-tissue_dseg`), the coverage tables, and the CT
  transforms (`from-petref_to-ct_mode-image_xfm.txt`, `from-ct_to-T1w_mode-image_xfm.txt`).
  The petref resampled onto the T1w grid for the coregistration report is written as
  `space-T1w_desc-coreg_petref`. The atlas LUT is
  written next to each T1w-space atlas as `desc-preproc_seg-<atlas>_dseg.tsv`, as PETPrep
  does.
- **Why:** the PET-grid labels are what the TACs are means over; without
  `space-T1w` the T1w-grid petref would claim PETPrep's PET-grid `desc-coreg_petref` name,
  and PETPrep's derivative reader (`--derivatives`) would take it for a PET-grid image.

## Sidecars: `ConfigFiles`, `SegmentationMethod`, atlas fields, `bids::` sources

- **PETPrep:** most sidecars hold only `Sources`, usually the raw PET or T1w.
- **monkeybiz:** every sidecar holds `Sources` (BIDS URIs: `bids:raw:` for raw inputs,
  `bids:templateflow:` for template files, `bids::` for the derivative files it was made
  from, including the transforms used) and `ConfigFiles` (the subject's species
  definition, with its name, the `--config` file when given and the effective settings,
  each with its path and sha256). Atlas-derived files add `Atlas`, `AtlasLevel`,
  `TemplateRevision`; files derived from the subject segmentation (`dseg`, `probseg`,
  the `tissue` atlas, `desc-tissue_dseg`, and the masks, `morph.tsv`, coverage tables and
  TACs of reference regions built from the tissue atlas or the WM probability map, such
  as `wholegm` and `semiovale`) add `SegmentationMethod` (`atropos` or `template-prior`).
  Work-directory `Sources` in the TAC and coverage sidecars are
  replaced with the BIDS URIs of the derivative files.
- **Why:** every derivative can be traced to its inputs (`Sources`), atlas-derived files
  to their atlas, level and template revision, and tissue-derived files to the
  segmentation that made them (`SegmentationMethod`, for the template-prior fallback);
  the checksums make any derivative traceable to the exact
  species definition and effective settings.

## Per-session `log/warnings.json`, `log/qc.json` and `log/timings.json`

- **PETPrep:** logs go to `sub-<label>/log/<run_uuid>/` (config snapshot and crash
  files); warnings are only in the Nipype log and QC numbers only in the reports.
- **monkeybiz:** the same per-subject crash directory and config snapshot
  (`monkeybiz.toml`, which also records the command line and the ANTs, FreeSurfer and
  FSL versions; `dataset_description.json` lists those versions in `GeneratedBy`), plus,
  in `sub-<label>/[ses-<label>/]log/`:
  - `warnings.json`: `{"partial", "crash_files", "warnings"}`, every warning of the
    session as `{"stage", "message"}`, with the notes (stages `inputs` and `anat_reuse`,
    shown apart and not counted as warnings); a report figure that failed adds a
    `report` warning, merged again after a finished run because figures may finish
    after the session's log node;
  - `qc.json`: every stage QC file of the session, keyed by stage name
    (`anat_wf.anat_preproc_wf` with brain volume, Jacobian and segmentation,
    `anat_wf.refmasks_wf`, and per PET series `<pet wf>.hmc_wf`, `.petref_wf`,
    `.ct_coreg_wf`, `.pet_coreg_wf`, `.atlases_to_pet_wf` with the coverage summary);
  - `timings.json`: top-level keys `partial`, `crash_files`, `run_start`, `run_wall_s`
    and `stages` (wall and node time per stage, cached nodes counted apart).
  Each stage's warnings and QC files are also copied to
  `sub-<label>/log/<run_uuid>/warnings/` and `.../qc/` as soon as the stage produces
  them, so after a crash the three files are still written from what finished. A session
  is marked `"partial": true`, with its own crash file paths, only when one of its
  stages crashed (a report figure node's crash does not count) or it did not finish; a
  session that finished stays `"partial": false`.
- **Why:** reports carry every warning, the software versions, the command line and the
  per-stage wall time; the report and the inspection scripts read these files from the
  output directory.

## Citation boilerplate

- **PETPrep:** `logs/CITATION.{md,bib,html,tex}` from its workflows' `__desc__`: an
  opening paragraph, a PET preamble written as a definition list ("PET data
  preprocessing" then ": For each of the N PET runs ..."), the segmentation and
  reference-region sentences, the HMC, confounds and resampling paragraphs, and the
  copyright waiver.
- **monkeybiz:** `logs/CITATION.{md,bib,html}` written as one Methods section in
  monkeybiz's own words, with ordinary Markdown headings ("Anatomical data
  preprocessing", "PET data preprocessing"): the anatomical paragraphs
  (`monkeybiz/data/boilerplate/anat.md`) and the PET paragraphs
  (`monkeybiz/data/boilerplate/pet.md`) in reading order (reference image, head motion
  correction or the drift measurement, CT registration, coregistration, regions on the
  PET grid, TACs), then PETPrep's resampling paragraph word for word
  (`petprep_hmc.md`, only its line breaks removed) and the copyright waiver, which says
  that this paragraph is PETPrep's. PETPrep's PET preamble, its reference-region
  sentences and its HMC paragraph are replaced by monkeybiz's text; its segmentation
  sentence (FreeSurfer or TemplateFlow atlases) and its confounds paragraph (tCompCor,
  aCompCor and crown regressors that are not in the confounds file, which is still
  written) are left out. The text is one section per part for the whole run: where subjects
  or runs differ (a CT or not, a surrogate T1w, one run or several), each paragraph is
  written once in a wording that holds for all of them; the reference regions are named in words from their species definition
  (`description`), each with its output name once. `CITATION.bib` holds PETPrep's
  entries for the cited keys plus NMT v2, CHARM, SARM and Atropos. No LaTeX
  version.
- **Why:** monkeybiz's HMC default (off, with a drift measurement) and its reference
  regions differ from PETPrep's, so PETPrep's preamble ("Robust head motion estimation
  and correction were not carried out after generating a reference image ...") and its
  one-sentence-per-region text described the run badly, and the mix of PETPrep's
  definition list, hard line breaks and repeated statements did not read as one Methods
  section a manuscript can take unchanged. PETPrep's words are kept only where PETPrep's
  own code does the work and the paragraph reads well (the resampling of the series).

## Subject report (`sub-<label>.html`)

- **PETPrep:** nireports' `Report` with `data/reports-spec.yml`: Summary, Anatomical, one
  PET section (summary, validation, carpet plot, HMC animation, confound correlations,
  coregistration, atlas regions, reference mask), and About (Methods, Errors). Every
  reportlet is a node of the workflow; subjects with more than
  `--aggregate-session-reports` sessions get split anatomical and per-session reports.
- **monkeybiz:** the same assembler, the same config keys and PETPrep's reportlets
  where they apply (niworkflows `SimpleShowMaskRPT` and `SimpleBeforeAfterRPT` with
  PETPrep's `desc-coreg_pet` settings, PETPrep's `MotionPlot` as `desc-hmc_pet`, the
  boilerplate and PETPrep's crash-file Errors format), with
  the sections Summary, Anatomical, Head motion, Coregistration,
  Atlases in PET space, Time-activity curves, Diagnostics, Methods, Errors (config
  `monkeybiz/reports/config.yaml`). Image figures are drawn during the run by one small
  report workflow per stage (`monkeybiz/workflows/reports.py`); the text reportlets
  (summary with every warning, the QC tables, diagnostics with per-stage wall time,
  environment, crash files, paths and the effective configuration) are written when the
  report is assembled, after the session logs exist, and the report is assembled after
  a crash too. `--reports-only` rebuilds every figure from the derivatives and the
  logs (PETPrep's only re-aggregates existing reportlets). One report per subject
  whatever the number of sessions. No carpet plot, no confound-correlation figure
  (PETPrep's `conf_corr_plot` node and its sink are removed from the imported
  confounds workflow, the confounds TSV and sidecar stay) and no BIDS-validation
  reportlet.
  The Head motion section appears only for a series whose HMC ran (with HMC off the Summary has one line instead of zero traces), and adds a collapsed table
  of the estimated rigid parameters per frame. PETPrep's HMC animation keeps its fixed
  3 mm (human) red FD segments; the monkeybiz
  motion traces use the setting `fd_threshold_mm`. `environment.hostname` and
  `environment.python_version` are added to the configuration snapshot for the
  diagnostics. A figure never fails the run: when a figure node's plotting raises
  (monkeybiz's reportlet interfaces and guarded subclasses of niworkflows'
  `SimpleShowMaskRPT` and `SimpleBeforeAfterRPT`, and PETPrep's `MotionPlot`), the node
  writes a placeholder panel with the error text and a warning (stage `report`), and
  the run exits 0 if nothing else failed; PETPrep lets a reportlet crash the run. Each
  run deletes the figures it will remake before it starts (the anatomical ones and those
  of its sessions), so a figure of an earlier run into the same output (a CT panel
  after a `--no-ct-init` rerun) is never shown as this run's. The PET-grid atlas and
  reference-region figures are cropped to the brain, and flicker on mouse hover between
  the contours over the PET reference and the same contours over the T1w resampled onto
  the PET grid (nireports' `compose_view`, as the coregistration panel; one resampling
  per series in the working directory, not a derivative). PETPrep shows the ROIs over
  the PET only.
- **Why:** a report carries enough to fix a failure:
  the warnings, timings and crash files exist only once the workflow has run or
  crashed, so they cannot be node outputs; the anatomical figures are for template-prior
  brain extraction, a species template and an optional template-prior segmentation, not
  FreeSurfer; a report must be possible from the outputs alone (`--reports-only`); and a
  region that looks misplaced on a low-contrast late-frame PET is judged against the
  anatomy without leaving the panel.

## Group table (`group` analysis level)

- **PETPrep:** `analysis_level` accepts only `participant`; there is no group output.
- **monkeybiz:** `monkeybiz BIDS OUT group` reads every `sub-<label>` in the output
  folder (finished, crashed or partial) and writes `group.tsv` and a sortable
  `group.html`: one row per subject, session and PET series with FD, coregistration
  (CT Dice, centroid displacement, brain-to-shell contrast), the CT mode and header
  residual, the CT skull-interior to brain volume ratio, normalisation Dice, Jacobian
  extremes, GM fraction and segmentation method, regions below coverage, the reference
  regions below coverage, the warnings (number, and each stage and message) and whether
  the session crashed. Rows
  with a crash or a real warning come first (notes such as the input and anatomical
  reuse notes do not count), then rows by an outlier score: the largest robust z-score
  across the numeric columns, each column's MAD floored by a difference too small to
  matter (`monkeybiz/data/group_outliers.json`, VERIFY), with `outlier_on` naming the
  column that gives it. The `outlier` badge needs a score above 3.5 on a column with at
  least five values (with fewer, on a few clean sessions every animal is an "outlier" on
  some column with a tiny MAD). A crash of a report figure node alone is a note, not a
  crashed row.
- **Why:** a study of a handful of animals needs one place to see which session to look
  at first; the columns are those that show the common failures (a rotated T1w header, a
  swapped CT, a cropped PET field of view) at a glance.
