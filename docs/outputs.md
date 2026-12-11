# Outputs

monkeybiz writes its derivatives in PETPrep's layout and with PETPrep's file names, so
that PETFit (and anything else written for PETPrep output) reads them unchanged. This
page lists every file with what it holds, and explains the points where a monkeybiz
output needs more care than its name suggests: morphometry versus TACs versus coverage,
units, and the sidecar fields.

The examples use a subject `sub-01` with one session, `ses-01`, and a PET series with
tracer label `18Ftracer`, processed with the default settings (substitute your own
folders):

```
monkeybiz BIDS_DIR BIDS_DIR/derivatives/monkeybiz participant \
    --participant-label 01 -w WORK_DIR --nprocs 8 --omp-nthreads 4
```

## The output folder at a glance

```
OUTPUT_DIR/
  dataset_description.json
  .bidsignore
  logs/CITATION.md, CITATION.bib, CITATION.html, CITATION.parts.json
  sub-01.html                      the subject report
  group.tsv, group.html            the group table (after "monkeybiz ... group")
  sub-01/
    anat/                          anatomy: one per subject, no session entity
    figures/                       the report's figures
    log/<run_uuid>/                one folder per run: configuration snapshot, crash files
    ses-01/
      pet/                         PET derivatives of the session
      log/                         warnings.json, qc.json, timings.json of the session
```

A dataset without sessions has `sub-<label>/pet/` and `sub-<label>/log/` directly. A
subject processed for its anatomy only (a T1w and no PET, or `--anat-only`) has `anat/`,
`figures/` and `log/` and no `pet/` folder; its `warnings.json`, `qc.json` and
`timings.json` sit in `sub-<label>/log/`.

## Top level

| File | Meaning |
|---|---|
| `dataset_description.json` | BIDS derivative description. `GeneratedBy` lists monkeybiz, PETPrep, Nipype, ANTs, FreeSurfer and FSL with their versions; `DatasetLinks` names the raw dataset (`raw`), TemplateFlow and every study the anatomy was reused from; `Species` (the Latin name, or a sorted list when the output holds several species); `Template` (`id` and `revision`, the checksum of the pinned template manifest); `ConfigFiles` (path and sha256 of every species definition used, the `--config` file when given, and the effective settings file); `ConfigOverrides` when a command-line flag changed a setting (for example `--hmc`); `AnatomicalSources` (each subject's raw T1w, its content checksum, its `Species`, and `ReusedFrom` when the anatomy was reused). |
| `logs/settings-<sha>.json` | The effective settings of a run (built-in defaults, then the `--config` file, then the command-line flags), as sorted JSON; the file name carries the first 12 hex digits of its sha256, which every sidecar's `ConfigFiles` records. Runs with the same effective settings share one file. |
| `.bidsignore` | Tells the BIDS validator to skip the files it does not know (reports, logs, figures, transforms, TAC tables and others). |
| `logs/CITATION.md` (`.bib`, `.html`) | The methods text to paste into a paper, with the references: one Methods section for the whole run, an anatomical and a PET part, in monkeybiz's words except PETPrep's resampling paragraph (PETPrep's confounds paragraph, which describes CompCor and crown regressors not in the confounds file, is left out). Where subjects or runs differ (a CT or not, one run or several) each paragraph is written once in a wording that holds for all; a subject whose T1w is a surrogate gets a paragraph saying so (how the donor was chosen and placed, without naming the donor). One file covers every subject of the run, those of pass 3 included; `CITATION.parts.json` holds the collected text the passes add to. |
| `sub-<label>.html` | The subject report; see [reports.md](reports.md). Written after every participant run, also after a crash. |
| `group.tsv`, `group.html` | The group QC table, one row per subject, session and PET series; see [reports.md](reports.md), which describes every column (among them `n_advisories`, `brain_mask_removed_frac`, `motion_check_max_mm`, `frame_anomaly_frames`, `t1w_age_years` and `ref_tac_roughness_max`; outputs of earlier versions may also have a `late_rise_frac` column, which is no longer written). Written by `monkeybiz BIDS_DIR OUTPUT_DIR group`. |
| `sourcedata/sub-<label>/anat/` | Only with `--surrogate-anat`: the surrogate T1w of a subject that has no MR image, `sub-<label>_T1w.nii.gz` with its sidecar `sub-<label>_T1w.json` (the `SurrogateAnatomy` record, the candidate table `SurrogateCandidates`, `AnchorCT`, `TargetCavity` and `PoseSearch`; see "Sidecar fields"). The image is the donor's T1w with a header that carries the scale (a resampled image for `surrogate.transform: affine`). It is the input of the subject's anatomical workflow, so it is kept apart from the derivatives. The sidecar is written before the image, and a pair with only one of the two files is not used. `surrogate_bridges/cand-<NN>_from-ct_to-T1w_mode-image_xfm.txt` holds the bridge of every accepted candidate (`NN` the two-digit position of the donor among the donors kept, in pool order), each with its own sidecar (`Sources`, `Candidate`, `Donor`); the chosen one is the candidate with `chosen: true`. Delete the folder to have the next run with the flag generate a new surrogate. |
| `anat_checksums.json` | Only in an output that another study's `--anat-derivatives` has searched: a cache of the content checksums of that study's raw T1w images. Safe to delete. |

## Anatomical derivatives: `sub-<label>/anat/`

The anatomy has no session entity, as in PETPrep: each subject has one T1w-based anatomy,
built from one T1w (which may come from a different session than the PET; the choice is
logged and shown in the report). Every PET session of the subject is registered to it,
and PETFit pairs each session's TACs with these morphometry tables.

| File | Meaning |
|---|---|
| `sub-<label>_desc-preproc_T1w.nii.gz` | The T1w after bias-field correction (N4), not skull-stripped, on the T1w's own grid. Every other `anat/` image is on this grid, except the NMT-space T1w. When the orientation check (`--t1w-orientation auto`) corrected the T1w header ([usage.md](usage.md#the-t1w-orientation)), this file and every other T1w-space output carry the corrected header (`T1wOrientation` in the sidecars), not the raw file's. |
| `sub-<label>_desc-brain_mask.nii.gz` | Brain mask, the one every output uses: the NMT v2 template brain mask carried onto the T1w by the brain-extraction registration, refined by a tissue classification and, when the subject has a CT, clipped to the CT cranial cavity (the closed skull interior separated from the neck canal by an opening; each step only when its guard accepts it; [usage.md](usage.md#the-brain-mask)). The sidecar's `BrainMaskRefinement` says which steps were applied, which CT was used and the volumes; `Sources` name the template mask below and the CT. |
| `sub-<label>_from-ct_to-T1w_mode-image_xfm.txt` | The registration of the subject's CT to the T1w (an ANTs affine file), the one that carries the CT cranial cavity to clip `desc-brain_mask`. Written for every subject with a usable CT, with or without PET; the sidecar's `CT` record names the CT file and session, `Sources` the raw CT and `desc-preproc_T1w`, `RegistrationCheck` the verdict of the registration check and `ClipApplied` whether the clip was applied (see "Sidecar fields"). The surrogate donor pool reads it, and passes over a transform whose check failed (with any other transform of the same CT). |
| `sub-<label>_desc-template_mask.nii.gz` | The template brain mask as the brain-extraction registration carried it onto the T1w, before the refinement, written so it can be compared with `desc-brain_mask` (the report draws both). Nothing else uses it. |
| `sub-<label>_dseg.nii.gz` | Subject tissue segmentation: 1 GM, 2 WM, 3 CSF (Atropos with template priors, or the warped template priors when Atropos was rejected; the sidecar's `SegmentationMethod` says which) and 4 vessels: the NMT v2 blood-vessel label carried onto the T1w (`GenericLabel`), inside the brain mask, replacing the class Atropos gave those voxels, so every brain voxel has one label. The vessels are not an Atropos class and are left out of the GM-fraction check. |
| `sub-<label>_label-GM_probseg.nii.gz` (`WM`, `CSF`) | Tissue probability maps from the same segmentation (the three Atropos classes; no vessel map). |
| `sub-<label>_space-NMT31Sym_desc-preproc_T1w.nii.gz` | The T1w resampled into NMT v2 symmetric template space, for checking the normalisation. |
| `sub-<label>_from-T1w_to-NMT31Sym_mode-image_xfm.h5` | Composite ANTs transform (rigid, affine and SyN) from the T1w to the template. |
| `sub-<label>_from-NMT31Sym_to-T1w_mode-image_xfm.h5` | Its inverse, from the template to the T1w (used to bring the atlases to the subject). |
| `sub-<label>_desc-preproc_seg-<atlas>_dseg.nii.gz` | Atlas `<atlas>` (for example `CHARM2`, `SARM2`, `tissue`) in T1w space. Template atlases are warped through the inverse normalisation with label interpolation (`GenericLabel`); `tissue` is the subject segmentation itself. |
| `sub-<label>_desc-preproc_seg-<atlas>_dseg.tsv` | The atlas look-up table: `index`, `name`, `abbreviation`. |
| `sub-<label>_desc-preproc_seg-<atlas>_morph.tsv` | Morphometry: `index`, `name`, `volume-mm3`, the volume of each region in T1w space. The `tissue` table has the rows `GM`, `WM`, `CSF`, `vessels` and `wholebrain` (index `n/a`, the volume of `desc-brain_mask`). |
| `sub-<label>_label-<ref>_desc-ref_mask.nii.gz` | Reference region `<ref>` (`cerebellum`, `wholegm`, `semiovale`, `lowspillwm` by default; `wholegmp50`, GM probability of at least 0.5, as an option) in T1w space. `semiovale` is a recipe of the species definition: subject WM probability of at least 0.9 above the template ventricles, eroded 1.2 mm, every piece of at least 20 mm3 kept; below 50 mm3 it is flagged (all three VERIFY). `lowspillwm` is subject WM probability of at least 0.9 outside the grey-matter structures where the structures mask smoothed by the PET point-spread function (3 mm FWHM) is at most 0.15, without white matter nearest to the midbrain, cerebellum, pons or medulla, every piece of at least 20 mm3 kept (VERIFY). |
| `sub-<label>_label-<ref>_desc-ref_morph.tsv` | Its volume in T1w space (`index`, `name`, `volume-mm3`; one row). |

Every image and table has a JSON sidecar (see "Sidecar fields" below).

## PET derivatives: `sub-<label>/[ses-<label>/]pet/`

Every file name starts with the raw PET entities, for example
`sub-01_ses-01_trc-18Ftracer_`. One set per PET series.

| File | Meaning |
|---|---|
| `desc-preproc_pet.nii.gz` | The dynamic PET, motion corrected when HMC ran (otherwise the input series with identity transforms applied), on the native PET grid. Resampled exactly once; nothing is put into standard space. Keeps the input units (its sidecar's `Units`). |
| `desc-hmc_petref.nii.gz` | The PET reference image: by default the time-weighted average of the whole scan (`twa`); `--petref twa-window` (or `--twa-window START END`) gives the frame-duration-weighted mean of the frames whose midpoints fall within a window after the injection (0 to 5 min by default), and `--petref` chooses another strategy. Whether or not HMC ran. Its sidecar records `PetrefStrategy` and, for `twa-window`, `PetrefWindowMin`. It is what the coregistration registers, and everything in PET space is on its grid. |
| `desc-brain_mask.nii.gz` | The T1w brain mask carried onto the PET grid through the final coregistration (no mask is derived from PET intensity). |
| `desc-preproc_seg-<atlas>_dseg.nii.gz` | Atlas `<atlas>` on the PET grid: the T1w-space atlas carried through the coregistration with label interpolation. The TACs are means over these labels. |
| `label-<ref>_desc-ref_mask.nii.gz` | Reference region `<ref>` on the PET grid. |
| `desc-tissue_dseg.nii.gz` | The subject tissue segmentation (1 GM, 2 WM, 3 CSF, 4 vessels) on the PET grid, always written. |
| `desc-preproc_seg-<atlas>_tacs.tsv` | Regional time-activity curves: `frame_start`, `frame_end` (seconds), then one column per region, named by the atlas LUT `name`. Values in kBq/mL. The `tissue` table's columns are `GM`, `WM`, `CSF`, `vessels` and `wholebrain`, the last one the same numbers as `label-wholebrain_desc-preproc_tacs.tsv` (one computation). A region with no voxel on the PET grid has no column (for example `vessels` when the template's vessel label lands nowhere), and the sidecar's `Warnings` say why. |
| `label-<ref>_desc-preproc_tacs.tsv` | Reference-region TAC: `frame_start`, `frame_end`, and one column named after the region. kBq/mL. |
| `label-wholebrain_desc-preproc_tacs.tsv` | The whole-brain TAC: the mean of the series inside `desc-brain_mask` (the T1w brain mask on the PET grid) per frame, extracted as the reference TACs are; `frame_start`, `frame_end`, `wholebrain`. kBq/mL. The values of the report's "Whole-brain mean per frame" figure and the input of the frame-anomaly check. Not a reference region: no mask, `morph.tsv` or coverage file of its own (its volume and coverage are the `wholebrain` rows of the `tissue` morph and coverage tables), no roughness check, and its sidecar has no `Atlas`, `AtlasLevel` or `TemplateRevision` (`Sources`: the series and `desc-brain_mask`). `--level full`; the name `wholebrain` is reserved (no reference region may use it). |
| `desc-preproc_seg-<atlas>_coverage.tsv` | Coverage table, one row per region: `index`, `name`, `volume-mm3-anat` (the `morph.tsv` volume), `volume-mm3-pet`, `n-voxels-pet`, `coverage-frac`. The `tissue` table's `wholebrain` row is the coverage of the brain mask on the PET grid. |
| `label-<ref>_desc-ref_coverage.tsv` | The same for a reference region. |
| `desc-confounds_timeseries.tsv` | PETPrep's confounds (global, CSF and WM signals, DVARS, framewise displacement, the six motion parameters with derivatives and squares, spike regressors `motion_outlierNN`) plus `fd_above_threshold`. With HMC off the motion parameters and FD are zero. The `motion_outlierNN` columns are not a motion measure: they flag frames by FD or by standardised DVARS, and in PET the DVARS spikes follow the tracer kinetics (14 of 40 frames of a validation session flagged with HMC off). `fd_above_threshold` is the motion flag. `global_signal` is the mean in the T1w brain mask carried to PET space. The `white_matter` column (PETPrep's aCompCor white-matter mask: WM probability above 0.99, eroded, away from grey matter) is not reliable at macaque scale: at 1.2 mm PET voxels the mask often erodes to nothing and the column and its expansions are `n/a` in every frame (on most sessions of the validation cohort); use the semiovale reference TAC as the white-matter signal. Any signal column that is `n/a` in every frame is named in a log-only note (stage `confounds`: in `warnings.json` and the report's Diagnostics, not counted and not in the Summary) and under `Warnings` in the JSON. The JSON describes every column. |
| `from-orig_to-petref_mode-image_xfm.txt` | Head-motion transforms, one ITK affine per frame, from each original frame to the petref. Identity for every frame when HMC is off. When HMC ran, its sidecar (and those of `desc-hmc_petref` and `desc-preproc_pet`) records `HmcEngine`: `ants` or `freesurfer` (`--hmc-engine`). |
| `from-petref_to-T1w_mode-image_xfm.txt` | The PET to T1w coregistration (rigid, ITK; affine with `--coreg-dof affine`). |
| `from-petref_to-ct_mode-image_xfm.txt` | PET to CT (sessions with a CT used for initialisation): identity when the PET and CT headers were confirmed to share a frame of reference, else the registered transform. |
| `from-ct_to-T1w_mode-image_xfm.txt` | CT to T1w (rigid; affine with `--coreg-dof affine`), the other half of the CT chain that initialises the coregistration. |
| `space-T1w_desc-coreg_petref.nii.gz` | The petref resampled onto the T1w grid through the final coregistration, for the report's PET-on-T1w check. |

What `--level` changes: `minimal` writes the anatomical preprocessing and transforms,
the HMC transforms, the petref, the PET brain mask and the coregistration (and CT)
transforms; `resampling` adds `desc-preproc_pet`, the atlases and reference masks with
their `morph.tsv`, and the labels on the PET grid; `full` (the default) adds the
NMT-space T1w, the coverage tables, the TACs and the confounds.

### Transforms

Transform names follow PETPrep exactly: `from-<a>_to-<b>_mode-image_xfm` with no `desc`
entity. The files are ITK/ANTs transforms, so

```
antsApplyTransforms -i <image in a> -r <grid in b> -t <from-a_to-b file>
```

resamples an image from space `a` onto a grid in space `b`. For example the petref is
brought onto the T1w with `-r sub-01/anat/sub-01_desc-preproc_T1w.nii.gz -t
..._from-petref_to-T1w_mode-image_xfm.txt`, and a template-space image onto the T1w with
the `from-NMT31Sym_to-T1w` file. Only one direction of the PET to T1w coregistration is
written, as in PETPrep; use it with the inverse flag (`-t [file,1]`) for the other way.

## Morphometry, TACs and coverage: three views of one atlas

The same atlas labels exist twice for every session: on the T1w grid (`anat/`) and on
the PET grid (`pet/`). The three tables read different realisations of them:

- **`morph.tsv` volumes are anatomical, T1w-space volumes.** They are the size of each
  region as delineated on the subject's T1w (0.5 mm or so voxels). This is the volume
  to use as a region size, for example as the weight when PETFit combines regions.
- **`tacs.tsv` values are means over the PET-grid realisation of the same labels.** The
  atlas is carried onto the PET grid (1.2 mm voxels on a typical small-animal scanner) and each TAC
  value is the mean of the PET voxels carrying the label in that frame. At macaque scale
  a small region covers a handful of PET voxels, and a region at the edge of the field of
  view may be partly or wholly outside it.
- **`coverage.tsv` quantifies the difference.** `volume-mm3-anat` is the `morph.tsv`
  volume, `volume-mm3-pet` the volume of the PET voxels that carry the label,
  `n-voxels-pet` their number, and `coverage-frac` the ratio of the two volumes. A
  well-covered region has a fraction near 1 (small departures either way come from the
  coarser grid); a region cut by the field of view has a small fraction.

monkeybiz never reports PET-grid volumes as `morph.tsv`, and never drops a region from
a TAC table. A region below the coverage rule of the settings is flagged instead: in the
coverage JSON's `Warnings`, in the TAC sidecar's `Warnings`, in the report and in the
group table. The atlas rule is `coverage_min_frac` 0.5 and `min_pet_voxels` 10; the
stricter reference-region rule is `reference_coverage_min_frac` 0.7 and
`reference_min_pet_voxels` 20 (the thresholds used are recorded in the coverage JSON as
`CoverageMinFrac` and `MinPetVoxels`). Two cases leave a column out of the TAC table:
a region with no PET voxel at all has no column (PETPrep's TAC extraction only reports
labels present on the grid), and a LUT label that is absent from the atlas in T1w space
has no column either; both are named in the sidecar's `Warnings`.

## Region names

Region names (the `name` column of the LUT, the `morph.tsv` rows and the TAC column
headers) come from the normalised look-up tables bundled in `monkeybiz/data/luts/`, not
from TemplateFlow's originals. For CHARM and SARM `name` is the full region name
(`anterior_cingulate_gyrus`, `cerebellar_cortex`). Spaces and `/` in names are replaced
by `_`. [atlases.md](atlases.md) shows the regions of each atlas level. `tissue` has `GM`, `WM`, `CSF`. The same `name` appears in
`morph.tsv`, `coverage.tsv` and `tacs.tsv`, which is how PETFit pairs a TAC with its
volume.

## Units

- **TACs are in kBq/mL**, whatever the input. A PET in Bq/mL is divided by 1000 when the
  TACs are extracted. The TAC sidecar records the unit twice: a flat
  `"Units": "kBq/mL"` (as PETPrep writes it) and a nested
  `"radioactivity": {"Units": "kBq/mL"}`, which is the field PETFit reads to detect the
  unit. Without the nested field PETFit assumes Bq and would scale the values by 0.001
  again. The unit is always `kBq/mL`; it is not a setting.
- **Image derivatives keep the input units** (`desc-preproc_pet`, `desc-hmc_petref`);
  the `desc-preproc_pet` sidecar's `Units` is the raw PET's.
- Frame times (`frame_start`, `frame_end`, `FrameTimesStart`, `FrameDuration`) are in
  seconds, volumes in mm3, `InjectedRadioactivity` in the unit of
  `InjectedRadioactivityUnits` (copied from the raw PET sidecar), `body_weight` in kg.

## Sidecar fields

Every derivative has a JSON sidecar with at least:

- `Sources`: BIDS URIs of the files it was made from. `bids:raw:` is the raw dataset,
  `bids:templateflow:` a template file, `bids::` another file of this output (the
  transforms used are listed too). Reused anatomy points at the source study with its
  own link name (`bids:<link>:`), listed in `DatasetLinks`.
- `ConfigFiles`: `[{layer, [name,] path, sha256}]` of the subject's species definition
  (`layer` `species`, `name` the definition's name, for example `cynomolgus`), the
  `--config` file (`config`, when given) and the effective settings
  (`settings`, `logs/settings-<sha>.json`), so any derivative can be traced to the exact
  configuration and species.

Depending on the file:

| Field | On | Meaning |
|---|---|---|
| `Atlas`, `AtlasLevel`, `TemplateRevision` | atlas-derived files (dseg, morph, coverage, TACs, reference regions built from an atlas) | The atlas family (`CHARM`, `SARM`, `tissue`), its level (null for `tissue`) and the pinned template revision. |
| `SegmentationMethod` | files derived from the subject segmentation (`dseg`, `probseg`, the `tissue` atlas, `wholegm`, `semiovale` and `lowspillwm`) | `atropos`, or `template-prior` when the Atropos result was rejected or `--no-atropos` was given. |
| `SourceT1wChecksum` | every anatomical file | Content checksum of the raw T1w it was made from (used to match anatomy across studies). |
| `RegistrationCheck`, `ClipApplied` | the anatomical `from-ct_to-T1w` transform | The check of the CT to T1w registration, the CT skull interior it carries onto the T1w against the tissue-refined brain mask: `Passed`, `SkullDice` (their Dice), `VolumeRatio` (skull interior over brain mask volume), `MinSkullDice` and `VolumeRatioRange` (the species limits, `species.ct_morphology`). A failed check refuses the brain-mask clip; `ClipApplied` is whether the clip was applied (false also when a guard refused it). |
| `T1wOrientation` | every anatomical file | The T1w orientation check: `Check` (`header`, the default, or `auto` with `--t1w-orientation auto`), `Decision` (`header`: the header fits; `rotated`: the header was corrected; `ambiguous` or `failed`: the header was kept with a warning; `not checked`), `AppliedRotation` (the 3x3 rotation R applied to the header, true world = R @ header world, or null) and `Margin` (the full-domain MI margin of the decision). |
| `T1wAcquisitionTime`, `T1wAgeAtPetYears` | every anatomical file | When the T1w was acquired (`acq_time` of its `*_scans.tsv`, else its JSON sidecar's `AcquisitionDateTime`) and, per PET series of this run (`{<PET file name>: years}`), the years from the T1w to the PET. Left out when not recorded. |
| `SurrogateAnatomy` | every file of a subject whose T1w is a surrogate (anatomical, PET, TAC, morphometry) and the surrogate's own sidecar | `Surrogate` (true), `SurrogateT1w` (its `bids::` URI), `Donor` (`StudyPath`, `DerivativesPath`, `Subject`, `RawT1w` relative to the study, `SourceT1wChecksum`, `MonkeybizVersion`), `Bridge` (`ct-to-t1w` or `ct-to-ct`), `Transform` (`similarity` or `affine`), `Scale` (donor-to-subject isotropic scale: the cube root of the determinant of the linear part of the inverse bridge) and `ScaleFactors` (its singular values), `RankBy`, `Scores` (`CavitySurfaceDistanceMm`, `CavityDice`, `SkullDice`, `SkullVolumeRatio`, `BoneCorrelation`, null for a CT to T1w bridge), `Candidates` and `Accepted` (counts), `AnchorCT` (the `bids:raw:` URI of the CT used), `T1wOrientation` (`header`: the orientation check never runs on a surrogate, whose header the pipeline wrote). For a surrogate subject the effective settings, their checksum and `ConfigFiles` record `t1w_orientation` as given (for example `auto`), while the `T1wOrientation` fields record what actually ran (`header`). |
| `SurrogateCandidates` | the surrogate T1w's sidecar | One row per donor kept, in pool order: `index`, `donor`, `bridge`, `scale`, `scale_factors`, `anisotropy`, the scores (`cavity_surface_distance_mm`, `cavity_dice`, `skull_dice`, `skull_volume_ratio`, `bone_correlation`, `metric`), `status` (`registered` or `registration failed`; a failed row has every score null), `accepted`, `reason` (empty when accepted, else the guard messages or `registration failed: <error>`), `rank`, `chosen` and `bridge_xfm` (null unless accepted). |
| `ReusedFrom` | anatomical files copied by `--anat-derivatives` | Source study, derivatives folder, subject label and monkeybiz version. |
| `Warnings` | TAC and coverage sidecars | Every region below the coverage rule, reference regions below their minimum volume, empty regions, LUT labels absent from the atlas, a reference TAC rougher than `settings.late_frames.max_roughness` (an advisory in the session log, not a counted warning; not for a region that already failed its volume or coverage check). An empty list when all is well. |
| `Roughness`, `RoughnessFrames`, `RoughnessWorstFrame`, `RoughnessWorstShare` | reference-region TAC sidecars | `Roughness`: RMS of the second differences of the TAC over its mean, on the frames whose midpoint follows `settings.late_frames.after_s` (1800 s after `InjectionStart`); `RoughnessFrames`: the number of those frames with a value (`Roughness` is null with fewer than three). `RoughnessWorstFrame`: the frame (1-based) at the centre of the largest absolute second difference, which spans that frame and its two neighbours. `RoughnessWorstShare`: that difference's share of the sum of squared second differences (1.0: one jump makes all of the roughness, for example a truncated last frame; above `late_frames.roughness_single_frame_share`, 0.8, the advisory is the one-frame sentence). |
| `CoverageMinFrac`, `MinPetVoxels` | coverage sidecars | The coverage thresholds applied. |
| `Units`, `radioactivity.Units` | TAC sidecars | `kBq/mL` (see Units). |
| `FrameTimesStart`, `FrameDuration` | TAC and PET sidecars | Frame timing in seconds, from the raw PET sidecar. |
| `InjectedRadioactivity`, `InjectedRadioactivityUnits` | TAC and PET sidecars | Copied from the raw PET sidecar. |
| `body_weight` | TAC sidecars | kg, from the session's row of `sub-<label>_sessions.tsv`, else the subject's row of `participants.tsv`; the first column present of `bodyweight`, `body_weight`, `BodyWeight`, `weight`, `Weight`, `Body_Weight`. |
| `SkullStripped` | `desc-preproc_T1w` | Always false. |

**Unknown values are omitted, never written as null.** When a body weight or the
injected activity is not in the raw data, the key is left out of the TAC sidecar.
PETFit reads a JSON null as an empty value and then fails when combining TACs; a missing
key it handles as unknown. (`TaskName: null` is PETPrep's own field, copied unchanged.)

## Logs

Per session (or per subject for anatomy-only runs), in `sub-<label>/[ses-<label>/]log/`:

- **`warnings.json`**: `{"partial": ..., "crash_files": [...], "warnings": [...]}`.
  `partial` is true when a stage of the session crashed or did not finish;
  `crash_files` lists that session's crash files; each warning is
  `{"stage": ..., "message": ...}`. Entries with stage `inputs` (for example which T1w
  was used, or that its age at the PET is not recorded) and `anat_reuse` are notes, not
  warnings: the report and the group table show them apart and do not count them. A
  T1w older than `species.t1w_max_age_years` is a warning of stage `t1w_age`.
- **`qc.json`**: one key per stage, named `<workflow>.<stage>`, holding that stage's
  QC numbers:
  - `inputs` (first; PET sessions): the T1w used and its `t1w_acq_time`, per PET series
    its `acq_time` and `T1wAgeAtPetYears`, the session's `T1wAgeAtPetYears` (the largest)
    and `t1w_max_age_years`;
  - `anat_wf.anat_preproc_wf`: `brain_volume` (brain mask volume in mL, the species
    range; `template_mask_ml`, the warped template brain mask of the start kept, with
    `template_mask_within_range`, `template_mask_ml_range` (the species range widened by
    `template_mask_margin_frac`) and `brain_extraction_failed` (true when it is outside
    that widened range: a counted warning that refuses `--anat-derivatives` reuse);
    `initialisation_search`, the brain-extraction head-pose search: its rotation and
    translation from the search start, `rotation_boundary` and `translation_boundary`
    (the axes beyond the grid, readable), `start_to_result_mm`, `full_domain_mi` (the
    full-domain Mattes MI of the kept start's search pose, lower is better) and `start`
    (where the search started: the orientation check pose, `mode` (`head_cap` or
    `centre_of_mass`), `crop_centre_ras` and `start_point_ras` in the T1w world, RAS mm,
    `offset_mm`, `fallback`, and `retry`: `reasons`, `candidates` (per start tried:
    `start`, `orientation check pose` or `centre of mass`, `offset_mm`,
    `template_mask_ml`, `translation_boundary`, `full_domain_mi`, `scale_factors` and
    `scale_within_range` of its quick registration, `error`; the first start at index 0
    and, when it came from the orientation check pose, the plain header start, the
    centre-of-mass start without that pose, at index 1, before the crop offsets),
    `chosen`, `retry_won` and `full_domain_mi`, the first start's score); the rotation of
    the quick registration
    and `quick_registration_scale_factors`, the singular values of its affine, template
    to T1w, with `quick_registration_scale_range` and
    `quick_registration_scale_within_range`; `quick_registration_affine`, that affine's
    `scales_ras` (left-right, anterior-posterior, superior-inferior, from a QR
    decomposition), `shears`, `max_abs_shear`, `det` and `scale_factors`;
    `fixed_mask_dilation_mm`, the dilation of the template brain mask the quick
    registration ran within; `head_registration_affine`, the same for the unmasked rigid
    plus affine head registration; `brain_affine_mask_ml` and `head_affine_mask_ml`, the
    template brain mask volume times each determinant; `head_brain_det_ratio`, head over
    brain determinant, with `max_head_brain_det_ratio` (above it an advisory), or
    `head_brain_check` when the check was skipped because a retry start won or not
    computed because the brain affine's determinant is not positive, a reflection),
    `jacobian` (SyN Jacobian extremes and
    the fraction outside [0.5, 2]), `segmentation` (method, GM fraction, and why Atropos
    was rejected if it was), `template_mask` (Dice of the template brain mask carried
    to the T1w with the T1w brain mask), `brainmask` (the brain-mask refinement: volumes
    and removed fractions of each step, the guard decisions, the clip's CT, its closed
    skull interior and cranial cavity (`ct_closed_interior_ml`, `ct_cavity_ml`,
    `cavity_opening_mm`, `cavity_regrowth_mm`, `ct_removed_ml`) and
    `ct_registration_check`, the check of the anatomical CT to T1w registration with
    its chosen `start`; and `orientation_check`, the T1w orientation check: `mode`,
    `decision`, `applied`, `rotation` (true world = R @ header world), `rotation_text`,
    `description` (where each header axis really points), `pose_angle_deg` and
    `residual_deg` (the best pose from the header and from the snapped rotation),
    `ranking` (`full_domain_mi`: the starts are ranked by the Mattes MI of the whole T1w
    carried in each start's final pose into the whole template domain; `registration_mi`
    only when no start could be scored, then by the registration's own final MI; null
    when the check failed),
    `best_mi`, `second_mi` (in the score named by `ranking`), `second_rotation`,
    `margin` (`second_mi` minus `best_mi`; null when every start snapped to one rotation,
    or when the best start of another rotation could not be scored, which is
    `ambiguous`), `min_margin`, `seconds` and the 24 `starts`
    with their registration's final MI (`mi`), their full-domain MI (`full_domain_mi`,
    null when it could not be computed), snapped rotation and crop centre);
  - `anat_wf.refmasks_wf`: volume and voxel count of each reference region, its minimum
    volume, and for `semiovale` and `lowspillwm` the size after each step of the
    recipe (for `lowspillwm` also the mean and largest spill-in fraction of the kept
    voxels, `spill_mean` and `spill_max`);
  - `anat_wf.anat_reuse` (reused anatomy only): where the anatomy came from; the two
    stages above are then the source run's own QC;
  - `pet_<entities>_wf.hmc_wf`: whether HMC ran and with which settings;
    `fixed_by_memory_policy` and `fixed_frame_warning` when PETPrep's memory policy
    forced the FreeSurfer engine into fixed-frame mode; with the ANTs engine (which does
    not follow the policy) `freesurfer_memory_policy` records what the policy would have
    decided (`would_fix_frame`, `reason`, `estimated_memory_gb`);
  - `pet_<entities>_wf.petref_wf`: the petref strategy requested and used;
  - `pet_<entities>_wf.ct_coreg_wf` (with a CT): the PET-to-CT frame-of-reference check
    (`FrameCheckImage`: `twa`, the whole-scan time-weighted average registered to the CT;
    mode requested and used, header residual in mm and degrees, tolerance, CT
    skull-interior volume) and `ct_to_t1w_start` (the starts of the CT to T1w
    registration, the translation start only unless `--ct-starts rotated`, their final
    MI and the chosen one; null when the session reuses the
    anatomical stage's CT registration, whose start is in `brainmask`);
  - `pet_<entities>_wf.pet_coreg_wf`: initialisation (`ct` or `search`), the initial to
    final difference, the CT skull-interior Dice and volume ratio with the T1w brain
    mask, the brain-to-shell contrast, and without a CT the search result and the
    multi-start agreement; `dof` (`rigid` or `affine`), `scale_factors` (singular values
    of the final transform), `ct_to_t1w_scale_factors` (with a CT) and
    `affine_scale_range`, `affine_max_anisotropy`;
  - `pet_<entities>_wf.motion_check_wf` (HMC off): the head drift, per checked frame
    (`index`, 0-based, `mid_time_s`) `displacement_mm` (the largest of any brain-mask
    voxel), `translation_mm` (of the brain centroid) and `rotation_deg`;
    `max_displacement_mm`, `max_translation_mm`, `max_rotation_deg`, the two limits
    (`displacement_threshold_mm`, `rotation_threshold_deg`), `warn_threshold_mm`
    (`settings.motion_check.warn_displacement_mm`; above it the drift is a counted
    warning, below it an advisory; runs before commit 22195a0 also recorded `warn_factor`),
    `pattern` (`rising`, `step` or `varying`)
    and `reference_label`;
  - `pet_<entities>_wf.frame_anomaly`: the late-frame check. Per frame (every frame,
    1-based `frame`) `mid_time_s`, `brain_mean` (the mean inside the T1w brain mask on
    the PET grid, in `units`: the values of `label-wholebrain_desc-preproc_tacs.tsv`),
    `late`, `step_frac` (relative change from the previous frame),
    `predicted` and `residual_frac` (the value the frame's unflagged late neighbours
    predict, a log-linear fit over up to two on each side with the frame left out, and
    the relative residual; null for the early frames); `boundary_step_frac` (the step
    into the late window, recorded only), `flagged_frames` (1-based, in the order
    flagged), `after_s`, `injection_start_s` (the origin of `after_s`, s from
    `TimeZero`), `max_step_frac`, `units` (`kBq/mL`, or the PET `Units` when
    they cannot be converted), `prediction` (the rule in words) and `step_check` (`run`,
    or `not run: fewer than 4 late frames`);
  - `pet_<entities>_wf.atlases_to_pet_wf`: per atlas and reference region, the number of
    regions, how many are flagged or absent, the smallest coverage fraction;
  - `pet_<entities>_wf.ref_tacs_wf`: per reference region its TAC `roughness`,
    `n_frames`, `worst_frame` (the frame at the centre of the largest second difference),
    `worst_share` (its share of the sum of squares), `after_s`, `max`
    (`settings.late_frames.max_roughness`) and `failed_checks` (the region failed its
    volume or coverage check, so its roughness is not judged);

  A stage that did not finish has no key.
- **`timings.json`**: `partial`, `crash_files`, `run_start`, `run_wall_s` and `stages`:
  per stage the wall time, the summed node time, the number of nodes run and cached,
  and the peak memory when `--resource-monitor` was on.

Per run, in `sub-<label>/log/<run_uuid>/` (`<run_uuid>` starts with the date and time):
`surrogate_candidates.json` (only when a surrogate T1w was generated or attempted: the
candidate table of the run, also when no candidate was accepted; the same rows as
`SurrogateCandidates` of the sidecar),
`monkeybiz.toml` (the configuration snapshot: command line, every setting, the subject's
species definition and the effective settings after overrides, the atlases and reference
regions of that species, software versions), the text crash files of that run
(`crash-*.txt`), and `warnings/` and `qc/` with each stage's file as soon as the stage
finished, so the logs above can be rebuilt after a crash.

## Figures

`sub-<label>/figures/` holds the report's panels (SVG) and text reportlets (HTML). They
are for the report, not for analysis; `--reports-only` redraws them from the
derivatives.

For a subject whose T1w is a surrogate (the procedure is in [surrogate.md](surrogate.md)) there are three more, written in pass 2 or 3 (see
[usage.md](usage.md#subjects-without-an-mr-image-surrogate-t1w)):

- `sub-<label>_desc-surrogate_T1w.html`: the Surrogate anatomy reportlet (donor, scale,
  bridge, the candidate table).
- `sub-<label>_desc-surrogatect_T1w.svg`: the subject's CT in the chosen donor's T1w space
  with the donor brain-mask contour. It is made in pass 2 and is kept when the figures are
  cleared for a rerun.
- `<series>_desc-surrogatepet_pet.svg`: the PET reference on the surrogate T1w, one per
  series.
