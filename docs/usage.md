# Using monkeybiz

This page is the user guide: what monkeybiz needs as input, the command, what it
processes and skips, the species and the settings, the working directory, and every flag.
What the outputs mean is in [outputs.md](outputs.md); how to read the QC reports is in
[reports.md](reports.md). How to run it in a container is in
[containers.md](containers.md); `monkeybiz-docker` takes exactly the command line
described here.

## The command

```
monkeybiz BIDS_DIR OUTPUT_DIR participant [options]
```

For example, to process one animal with the built-in settings (no configuration file is
needed; the species comes from `participants.tsv`):

```
monkeybiz BIDS_DIR BIDS_DIR/derivatives/monkeybiz participant \
    --participant-label 01 -w WORK_DIR --nprocs 8 --omp-nthreads 4
```

In the examples on this page, substitute your own folders: `BIDS_DIR` is the BIDS
dataset, `BIDS_DIR/derivatives/monkeybiz` the output folder (any folder works) and `WORK_DIR` a
scratch folder for intermediate files.

Without `--participant-label` every subject is processed. `OUTPUT_DIR` is usually
`BIDS_DIR/derivatives/monkeybiz`; it must not be `BIDS_DIR` itself, and the working
directory (`-w`) must not be inside `BIDS_DIR`. Keep the working directory on a local
disk with space to spare (about 3 GB for one session of 42 frames).

Before a long run, check what will happen:

```
monkeybiz BIDS_DIR BIDS_DIR/derivatives/monkeybiz participant --dry-run
```

`--dry-run` prints the species definitions, the config file and the effective settings
with their checksums, the overrides, and one row per session (processed or skipped, and
why) with the subject's species and the PET, T1w and CT each session will use; it writes
nothing. `monkeybiz --help` lists every option with the defaults in effect
(`monkeybiz --config FILE.json --help` shows the file's values).

After the participant runs, one command writes the group QC table:

```
monkeybiz BIDS_DIR BIDS_DIR/derivatives/monkeybiz group
```

## Input data

A BIDS dataset with, per subject:

- **PET**: `sub-<label>/[ses-<label>/]pet/*_pet.nii[.gz]` with its JSON sidecar. The
  sidecar needs `FrameTimesStart` and `FrameDuration` (seconds) and `Units`, which must
  be `Bq/mL` or `kBq/mL` (anything else stops the TAC extraction with a message naming
  the value). `InjectedRadioactivity` and `InjectedRadioactivityUnits` are copied to
  the TAC sidecars when present.
- **T1w**: `sub-<label>/[ses-<label>/]anat/*_T1w.nii[.gz]`, in any session or at subject
  level (`sub-<label>/anat/`, no session). One T1w per subject is used for all its
  sessions (see "Which T1w, and how old it is"). Its acquisition time is the `acq_time` of
  its row in the `*_scans.tsv` of its folder; a T1w without a row (a subject-level T1w
  often has none) takes it from its JSON sidecar: `AcquisitionDateTime`, else
  `AcquisitionDate` with `AcquisitionTime`, as dcm2niix writes them. The time chooses
  the T1w and the CT of the brain-mask clip and gives the T1w age at the PET; without
  one both choices fall back to the order by session and the age is not recorded.
- **CT** (optional): `sub-<label>/[ses-<label>/]ct/*_ct.nii[.gz]` (the BEP024 layout,
  which is not part of released BIDS, so list `ct/` in the dataset's `.bidsignore`). A
  same-session CT initialises and checks the PET to T1w registration.
- **Body weight** (optional): in kg, in `sub-<label>/sub-<label>_sessions.tsv` (per
  session, used first) or `participants.tsv`. The first of these columns present is
  used: `bodyweight`, `body_weight`, `BodyWeight`, `weight`, `Weight`, `Body_Weight`. It
  goes into the TAC sidecars for PETFit.

## What is processed and what is skipped

monkeybiz plans every (subject, session) before it builds anything, and a skipped session
never fails the run:

| Situation | What happens |
|---|---|
| Subject has a T1w (in any session) and the session has PET | The session is processed. |
| Subject has no T1w anywhere | Every session is skipped: "no T1w for subject". (A PET-only pipeline is planned separately.) |
| `--species auto` (the default) and the subject's `species` in `participants.tsv` is missing or not a known species | Every session is skipped, with the accepted names (`Macaca fascicularis`, `Macaca mulatta`) and `--species` in the reason. See "The species". |
| Session has no PET, but another session of the subject does | That session is skipped: "no PET in session". |
| Subject has a T1w and no PET at all | The anatomy is processed ("no PET found; anatomical outputs only"). See "Anatomy-only runs". |
| `--anat-only` | Every subject with a T1w gets its anatomy only; PET sessions are skipped. |
| Session has no CT, or the CT file is empty (zero bytes) or a broken link | Processed without CT: the PET to T1w registration starts from a search instead, with a note in the log and a warning in the report ("no CT check available"). |
| `--session-label` | Only the named sessions are processed; the T1w is still searched subject-wide. |

The dry run shows the plan; the log of the real run repeats every skip with its reason.

### Which T1w, and how old it is

A subject gets one T1w for all its sessions. With several T1w images monkeybiz uses the
one acquired closest to the PET: the `acq_time` of each file in the session's
`*_scans.tsv` (for the PET, the session's `acq_time` in `sub-<label>_sessions.tsv` when
the scans file has none; for a T1w, its JSON sidecar's `AcquisitionDateTime` when the
scans file has none). A same-session T1w wins only a tie; without recorded times the
same-session T1w is used, else the first by session and run. The choice is logged with
both dates.

The gap from the T1w to the PET is recorded as `T1wAgeAtPetYears` (the session
`log/qc.json`, stage `inputs`, and every anatomical sidecar), shown in the report
Summary and in the group table (`t1w_age_years`). Above `species.t1w_max_age_years`
(5 years; VERIFY) an advisory (stage `t1w_age`: shown in the Summary and the group
table, not counted as a warning) says the head and brain may have changed since the MR
image. Where animals are imaged once by MR and scanned by PET for years afterwards, most
sessions carry it; it is a reminder to look at the registration panels, not a fault.

When the T1w predates growth, `--coreg-dof affine` (setting `coreg.dof`) lets the
PET to T1w and CT to T1w registrations scale: an affine stage follows the rigid one,
with the same metric and schedule and a wider fixed mask
(`coreg.affine_mask_dilation_mm`, 10 mm, so that the head outline, which is what
constrains the scale, is inside it). The report and `qc.json` show the scale factors
(singular values of the linear part); a factor outside `coreg.affine_scale_range`
([0.9, 1.1]; VERIFY), or a ratio of the largest to the smallest above
`coreg.affine_max_anisotropy` (1.03; VERIFY, growth scales about evenly), is a warning.
A factor below 1 maps the PET head smaller into the T1w, which is what a T1w taken
before growth needs. It is experimental, never a default: an affine transform also
absorbs whatever else looks like a scale (contrast differences, a partial head outline),
and the PET to T1w and CT to T1w factors can then disagree in size and even in direction.
Use it only when the rigid result is visibly off, and check that the two sets of factors
agree and that the CT skull-interior Dice does not fall. The PET to CT frame check stays
rigid (one scanner session).

## Choosing atlases and reference regions

`--seg` and `--ref-mask-name` choose what TACs and volumes are extracted. Repeat the
flag for several; giving it replaces the default list:

```
monkeybiz BIDS_DIR BIDS_DIR/derivatives/monkeybiz participant \
    --participant-label 01 --seg CHARM3 --seg SARM3 --ref-mask-name cerebellum --dry-run
```

The atlases are CHARM levels 1 to 6 (cortex, coarse to fine), SARM levels 1 to 6
(subcortex, coarse to fine) and `tissue` (the subject's own GM, WM and CSF segmentation
plus the template's blood vessels; its TAC file also has a `wholebrain` column). The
defaults are `CHARM2`, `SARM2` and `tissue`. [atlases.md](atlases.md) explains how to
choose a level (finer levels give smaller regions, and so noisier TACs on the PET grid)
and shows the region hierarchy of each atlas. The reference regions are defined in the species definition: `cerebellum`
(cerebellar grey matter, SARM level 3), `wholegm` (whole-brain grey matter from the
subject segmentation), `semiovale` (a centrum semiovale approximation: white
matter above the lateral ventricles, eroded 1.2 mm) and `lowspillwm` (low-spill white matter: supratentorial white matter whose estimated grey-matter spill-in, the grey-matter mask smoothed by a 3 mm FWHM point-spread function, is at most 15 %; `--lowspillwm-fwhm` and `--lowspillwm-spill-threshold` change the two numbers); all four by default.
The semiovale is small in a macaque (tens to a few hundred mm3): the plane cut and the
erosion leave only the core of each hemisphere. `lowspillwm` is several times larger
because it keeps the thin white matter under the cortex wherever the spill-in is low,
and it never includes cerebellar or brainstem white matter. The cynomolgus definition also
defines `wholegmp50` (not a default): the subject's GM posterior probability of at least
0.5, a reference-region type (`probseg`, with `class` and `min_probability`) to compare
with the hard-label `wholegm`. Atlases and regions come
from NMT v2 in TemplateFlow, pinned to a fixed revision; nothing is downloaded at run
time.

Each reference TAC's roughness (the RMS of its second differences over its mean, frames
after `settings.late_frames.after_s`, 1800 s after `InjectionStart`) is recorded as `Roughness` in the TAC
sidecar and shown in the report's reference table and the group table
(`ref_tac_roughness_max`); above `settings.late_frames.max_roughness` (0.1; VERIFY) it is
an advisory (shown, not counted as a warning: a rough reference TAC can be smoothed
before modelling, and with blood data a reference region is often not used), except for
a region that already failed its volume or coverage check. When one second difference
makes more than `late_frames.roughness_single_frame_share` (0.8; VERIFY) of the sum of
squares, one frame drives the roughness and the advisory is one sentence pointing at the
frame-anomaly warning.

## Head motion correction

HMC is **off by default**: the animals are anaesthetised and head-fixed, motion is
negligible, and HMC mostly adds registration noise and about 15 minutes per session.
With HMC off, monkeybiz still writes identity motion transforms, a PET reference and a
confounds file whose motion columns are zero (as PETPrep's `--hmc-off` does), so the
outputs have the same files either way. To turn it on:

```
monkeybiz BIDS_DIR BIDS_DIR/derivatives/monkeybiz participant \
    --participant-label 01 -w WORK_DIR --nprocs 8 --omp-nthreads 4 --hmc
```

`--hmc-fwhm`, `--hmc-start-time`, `--hmc-init-frame`, `--hmc-init-frame-fix` and
`--hmc-memory-policy` tune it, with PETPrep's meanings; their defaults are the settings
under `hmc` (a `--config` file can change them). PETPrep's memory policy (fixed frame and subsampling above 40 selected
frames or 32 GB) guards `mri_robust_template`'s memory and applies to the FreeSurfer
engine only: the ANTs engine iterates its template unless `--hmc-init-frame-fix` is
given, whatever the frame count (`hmc.json` records what the policy would have decided). With HMC off, framewise displacement is zero by construction; instead the
**head drift** is measured without correcting it: `settings.motion_check.n_frames`
frames (4) spread over the scan after `--hmc-start-time` are registered rigidly to the
PET reference (the HMC smoothing, mutual information, single-threaded; nothing is
resampled). The largest displacement of any brain voxel (translation and rotation
combined, as FD combines them) and the largest rotation are in `qc.json` (stage
`motion_check_wf`), the report Summary and the group table (`motion_check_max_mm`,
`motion_check_max_deg`). Above `settings.motion_check.max_displacement_mm` (1.2 mm, one
PET voxel; VERIFY) or `max_rotation_deg` (2 degrees; VERIFY) an advisory (stage
`motion_check`, shown but not counted as a warning) describes the drift (rising over the
scan, or a step between two frames); above `settings.motion_check.warn_displacement_mm`
(2 mm; VERIFY) it is a counted warning, because late frames that far off the atlas
regions affect the TACs of small regions. It is a displacement from
the 0 to 5 min reference, not a frame-to-frame FD, and part of it may be the contrast
difference between early and late frames. The outputs are written as usual; rerun with `--hmc`
if small regions matter.

The **late-frame check** reads the whole-brain mean (the T1w brain mask on the PET
grid) of every frame; the report shows it per frame in the Time-activity section. The
frame-anomaly check compares each frame after `settings.late_frames.after_s` (1800 s
after `InjectionStart`, like the PET reference window; from `TimeZero`, with a warning,
when the sidecar lacks it) with the value its neighbouring late frames predict (a straight line in log space,
least-squares fitted over the time of up to two unflagged late frames on each side with
the frame itself left out, so a long frame or a gap in the schedule is allowed for;
every late frame is checked, the worst one is flagged first and the fits are repeated
without it, so one bad frame does not make its neighbours look bad; with fewer than
four late frames the step check is not run, and `frame_anomaly.json` says so in
`step_check`; the step into the late window is recorded only); a residual above `late_frames.max_step_frac` (25 %; VERIFY)
warns of a possibly truncated or corrupt frame (stage `frame_anomaly`; group column
`frame_anomaly_frames`). A truncated frame (an acquisition stopped early, a frame
whose duration in the sidecar is wrong) typically falls tens of percent below its
prediction, while intact late frames stay within a few percent. The
whole-brain mean per frame is also written as a TAC,
`label-wholebrain_desc-preproc_tacs.tsv` (`--level full`, kBq/mL), and plotted in the
report. A rising late mean is not checked: it is expected after a bolus infusion.

`--hmc-engine` chooses how the motion is estimated (setting `hmc.engine`):

- `ants` (the default, with its mutual information metric): PETPrep's robust-template procedure (smoothing, threshold,
  initial frame, template iterations, padding of the early frames) rebuilt with
  numpy/scipy and ANTs' `antsRegistration`. It needs neither FreeSurfer nor FSL, and so
  no FreeSurfer licence. Its settings are under `hmc.ants` in the settings (iterations,
  metric, schedule; set them in a `--config` file).
- `freesurfer`: PETPrep's own HMC workflow, which calls FreeSurfer's
  `mri_robust_template` and FSL's `fslmaths`, so it needs FreeSurfer, FSL and a
  FreeSurfer licence, looked for in `--fs-license-file`, `$FS_LICENSE`,
  `$FREESURFER_HOME/license.txt` and `$FREESURFER_HOME/.license`, in this order;
  monkeybiz stops at once, naming the missing programs or the places searched for the
  licence, when any of them is missing.

Both write the same files in the same formats, and the sidecars of the motion
transforms, `desc-hmc_petref` and `desc-preproc_pet` record `HmcEngine`. The engines are
not interchangeable: on real data their motion estimates can differ by a millimetre or
more, and real data cannot say which is right, so use one engine throughout a study. On
simulated data with known motion the ANTs engine with its default mutual information
metric recovers the motion best. With HMC off neither is called.

## PET reference image

The PET reference (`desc-hmc_petref`) is what the PET to T1w coregistration registers
and what the report's PET panels show. By default it is `twa`, PETPrep's time-weighted
average of the whole scan: it has the most counts, so the least noise, and shows the head
outline as well as the brain, which makes it the better reference for most tracers.
`--petref twa-window` (setting `petref.strategy: twa-window`) uses instead the
frame-duration-weighted mean of the frames whose midpoints fall within a window after
`InjectionStart` (`--twa-window START END` in minutes, setting `petref.window_min`,
`[0, 5]` by default; giving the window implies `twa-window`). Use it for a tracer whose
late frames lose structure (uptake concentrated in a few regions, or nearly uniform):
its early frames carry flow-like contrast across the whole brain. PETPrep's other
strategies (`template`, `sum`, `first5min`, `auto`) are also available. The sidecar of
`desc-hmc_petref` records `PetrefStrategy` and, for `twa-window`, `PetrefWindowMin`.
With `--hmc` the HMC template is still built as PETPrep builds it and used as the
motion reference; it becomes the petref only with `--petref template`.

`--petref template` is not the recommended reference with either engine. As in PETPrep,
the image it gives is the robust template of the motion correction: smoothed with the
HMC kernel (`--hmc-fwhm`, 3.5 mm) and thresholded at `hmc.threshold_frac` (20 %) of the
robust range, so its background and part of the shell around the brain are zero. As the
moving image of the PET to T1w coregistration it is blurrier than a time-weighted
average, and the brain-to-shell contrast check (`coreg_contrast_min`) does not measure
what it assumes on a partly zeroed shell. Keep `twa` (or `twa-window`) and use
`template` only to reproduce a PETPrep run.

## CT

A same-session CT is used whenever it exists. The PET and CT come from the same
scanner, so their headers normally share a frame of reference; monkeybiz checks this
with a PET-to-CT registration (setting `ct.frame_of_reference`, `assert` by
default) and then initialises the PET to T1w registration from the chain PET to CT to
T1w. The CT also gives an independent check of the result: its skull interior must
match the T1w brain mask. `--no-ct-init` ignores the CT in the PET workflow and starts
the PET to T1w registration from a rotation and translation search instead, as for
sessions without a CT; there is then no independent check, and the report says so (the
brain-mask clip below still uses the CT; the setting `ct.available: false` turns every
use of the CT off). The PET-to-CT check registers the time-weighted average of the whole
scan (on the petref grid, so the transform is the petref's) whatever the petref
strategy: the head outline is what constrains it, and an early-window petref shows
little of it (`ct_qc.json` records `FrameCheckImage: twa`).

The CT to T1w registration runs from the translation that aligns the CT skull interior
with the T1w brain. The head of an anaesthetised animal can lie quite differently in the
PET/CT and in the MR (an animal scanned sphinx-like in the MR and lying flat in the
PET/CT can be some 45 degrees apart); from the translation alone such a registration stops short and the CT
skull Dice of the anatomical or coregistration QC warns. For such data,
`--ct-starts rotated` (setting `ct.registration_starts: rotated`; default `translation`)
also runs it from rotated copies of that start (setting `ct.t1w_start_rotations_deg`:
-60, -30, 30 and 60 degrees about the left-right axis by default). It costs one more
full rigid registration per rotated start, about 5 to 15 minutes per CT (they run in
parallel, one process slot each), which is why it is not the default. Of the results
whose CT skull interior overlaps the T1w brain mask with a Dice of
at least `species.ct_morphology.min_skull_brain_dice` (all of them when none does), it
keeps the one with the best final mutual information, unless it beats the
translation-only result by less than `ct.t1w_start_min_improvement`. From the
translation alone a pose difference of that size can stop far short; and the mutual
information alone does not always tell the poses apart (a rotated start can end in a
wrong pose with a mutual information as good as the right one), hence the Dice screen. The coregistration QC
still checks the same Dice: when no start reaches it, the warning fires. The chosen start is
recorded (`ct_to_t1w_start` in `ct_qc.json`, `ct_registration_check.start` in
`brainmask_qc.json`).

When the CT to T1w check fails or the skull interior is too small, see
[troubleshooting.md](troubleshooting.md) for what to change on a rerun.

## The T1w orientation

The anatomical labels in a T1w header can be wrong: an animal lying sphinx-like in a
scanner told it is head first supine gives a header whose "superior" is anterior and
whose "anterior" is inferior, 90 degrees away from the truth. Nothing downstream can
recover that (the brain extraction searches about +-18 degrees). By default monkeybiz
trusts the header, as PETPrep does. `--t1w-orientation auto` (setting
`t1w_orientation: auto`) checks it: use it when a header may be wrong, that is when the
brain mask is a few mL or far above the species `brain_volume_ml_range`, when the
template-mask Dice warns, or for images from a scanner whose console position was
entered wrongly. Before anything else the T1w is then compared with the template head in
each of the 24 axis rotations (a short rigid registration from each, at
`species.orientation_check.resolution_mm`, about 15 s on 8 threads). When a rotation
other than the identity fits best (the whole T1w in that pose against the whole template
domain, by mutual information) by a margin of at
least `species.orientation_check.min_margin`, monkeybiz writes a copy of the T1w with the
corrected header (qform and sform; the data are unchanged, the raw file is never
touched) in the working directory, uses it everywhere (so `desc-preproc_T1w` and every
T1w-space output carry the corrected header, and the CT and PET registrations see the
true anatomy), and writes a warning (stage `orientation`) naming the rotation. Fix the
source: correct the header in the dataset (qform and sform = R @ affine, with R from the
warning) or, better, have the subject position entered correctly at the scanner. A
margin below `min_margin` is ambiguous: the header is kept and a warning says so (check
the brain mask panel); on a nearly symmetric head the check can be ambiguous although
the header is right. The decision, the rotation and the margin are in `brainmask_qc.json`
(`orientation_check`), in the report under the brain mask panel, and in the
`T1wOrientation` field of every anatomical sidecar. When the check corrected
the header, the brain extraction's head-pose search starts from the check's best pose
rather than from the centre of mass (when it confirmed the header, the search starts as
in header mode, since a head pose that is real is not a header error), so a tilt left after the 90 degree correction lies within the search's reach (`initialisation_search.start`
in `brain_volume_qc.json`). When that start gives an implausible brain extraction, the
retry also runs the plain header start (the start without the pose, on the corrected
header, which is what the default header mode would have run), so whenever the retry
runs, `--t1w-orientation auto` also tries the start the header mode would have used. Only proper rotations are tried: a
mislabelled subject position never mirrors the image, and left and right cannot be told
apart on a near-symmetric head.

What to do when the header or the brain extraction is wrong is in
[troubleshooting.md](troubleshooting.md).

## The brain mask

The brain mask starts as the species template's brain mask carried onto the T1w by the
brain-extraction registration. That registration can be imprecise at the top of the
head, and the carried mask then reaches into the dura and the scalp while its volume
stays plausible; the tissue segmentation runs inside the mask and would label the scalp
as tissue. Two steps refine the mask (every number in `species.brain_mask_refinement`):
a tissue refinement, always (a four-class Atropos segmentation in the mask dilated by
`dilation_mm`, the three tissue classes plus an "other" class for what surrounds the
brain; the voxels whose tissue probability exceeds `min_brain_posterior` stay), and,
when the subject has a CT, a clip to the CT cranial cavity, widened by `ct_tolerance_mm`
for the registration error. The bone closed with `ct_closing_mm` encloses an interior
that is open at the skull base (it runs through the foramen magnum into the neck canal
and the face), so the clip separates the cranial cavity from it with an opening of
`cavity_opening_mm` (8 mm: an erosion that cuts the narrower neck canal off), then a
regrowth inside the interior by a path length of `cavity_regrowth_mm` (16 mm, which
brings back a frontal pole too narrow for the erosion and leaves the canal cut beyond that
length); the cavity and the closed interior it came from are in
`brainmask_qc.json` and on the report's brain-mask line, and `cavity_opening_mm: 0`
clips to the closed interior instead. What the clip still does not police: the orbits,
where the bone is thin or absent on a low-dose CT, and any region where the CT to T1w
registration is off by more than the tolerance; the front and the bottom of the brain
are worth a look in the report. One CT serves the subject's anatomy: the session CT acquired closest in time to
the T1w among the selected sessions (`--session-label` can therefore change it, as it
can change the T1w; the choice and its date gap are in `brainmask_qc.json` and the
report); the anatomical stage registers it rigidly to the T1w, checks that registration
as the PET coregistration QC does (`ct_registration_check`), and the PET workflow of that
session reuses the transform instead of registering again. A step that would remove or add more than
`max_change_frac` of the mask, take its volume below the species minimum, or (the CT clip)
rest on a CT to T1w registration that failed that check, is not used and a warning says so. The final mask is `desc-brain_mask`, used everywhere
downstream (segmentation, morphometry, the PET-space brain mask and whole-brain TAC);
the carried template mask is kept as `desc-template_mask` for comparison, and the
report draws both. A clip that removed more than
`settings.brain_mask_refinement.advisory_removed_frac` of the mask is an advisory (the
mask before the clip was displaced or oversized; the clip is still applied).

When a refinement step was refused or removed too much, or the mask is misplaced, see
[troubleshooting.md](troubleshooting.md) for the settings to change on a rerun.

Flags may not be abbreviated: `--twa 0 10` or `--no-hm` is an error, not a shorthand for
`--twa-window` or another flag.

## Configuration

A run is configured by the species of each animal and by the settings. Neither needs a
file for the default case, so a container run on a new dataset needs only the command
line.

### The species

The species definition holds everything about the animal: the template, the atlases and
their look-up tables, the reference-region definitions, the brain volume and GM fraction
plausibility ranges, the head radius for framewise displacement, and the registration
settings of the anatomical side. Two are bundled, `cynomolgus` and `rhesus`
(`monkeybiz/conf/species/`).

`--species auto` (the default) reads each participant's species from the `species` column
of `participants.tsv`, the BIDS binomial name, ignoring case:

| `participants.tsv` `species` | Definition |
|---|---|
| `Macaca fascicularis` | `cynomolgus` |
| `Macaca mulatta` | `rhesus` |

The table is `monkeybiz/conf/species/autodetect.json`. A participant whose species is
missing (no column, an empty value or `n/a`) or not in the table is skipped with a logged
reason that names the accepted values and `--species`, as a subject without a T1w is:
the run goes on with the other participants and does not fail. One run can mix species;
every subject is processed with its own.

`--species cynomolgus` (or `rhesus`) forces one species for every participant of the
run, whatever `participants.tsv` says. `--species-file FILE` loads a custom definition
(copy `monkeybiz/conf/species/cynomolgus.yaml`; it is checked against
`monkeybiz/conf/schema/species.schema.json`) for every participant. A new species needs
a template in TemplateFlow and its atlases; expect to validate the brain extraction and
the reference regions on your data.

A single species value can also be changed without a species file: the config file's
`species` group (see [Species values in the config file](#species-values-in-the-config-file)).

The species used is recorded per subject: in every sidecar's `ConfigFiles` (the species
entry has the definition's `name`, path and sha256), in `dataset_description.json`
(`AnatomicalSources.<subject>.Species`; `Species` lists every species of the output), in
the subject's configuration snapshot and in the report.

### The settings

Everything else (head motion correction, the PET reference, CT handling and the rigid
registrations, the head-drift, late-frame and coverage checks, the FD and DVARS
thresholds) is a setting. `monkeybiz/conf/schema/settings.schema.json` lists every
setting with its description, its unit and its built-in default (the table under
[Every setting](#every-setting) below is generated from it). The defaults were tuned on
macaque data; those marked VERIFY should be checked for your tracer and scanner (see
[A new tracer, injection protocol or scanner](#a-new-tracer-injection-protocol-or-scanner)). They are grouped:

| Group | What it sets |
|---|---|
| `hmc` (and `hmc.ants`) | head motion correction and the ANTs engine |
| `petref` | the PET reference strategy and window |
| `ct` | CT use, the PET-to-CT frame check, HU window and thresholds |
| `coreg` | the rigid (or affine) registrations, the no-CT search and multi-start check |
| `coreg_contrast_min` | the coregistration contrast minimum |
| `motion_check` | the head-drift check with HMC off |
| `late_frames` | the frame-anomaly and roughness checks of the late frames |
| `coverage_min_frac`, `min_pet_voxels`, `reference_coverage_min_frac`, `reference_min_pet_voxels` | the coverage rules on the PET grid |
| `fd_threshold_mm`, `dvars_threshold` | the confound thresholds |

This page names a setting `settings.<group>.<key>` (for example
`settings.hmc.fwhm_mm`). The PET voxel size is not a setting (it is read from each PET
header), nor are the TAC units (always kBq/mL) or the tracer (in the PET sidecar).

Two ways change a setting, and a command-line flag wins over the file:

- **Command-line flags** for what changes from one measurement to the next: `--hmc` /
  `--hmc-off`, `--hmc-fwhm` and the other HMC flags, `--petref`, `--twa-window`,
  `--coreg-dof`, `--t1w-orientation`, `--ct-starts`, `--force-atropos` (a species
  value).
- **One optional config file**, `--config FILE.json`, for everything else. It is JSON,
  grouped exactly as the schema, and every key is optional; a key left out keeps its
  default, also inside a group:

  ```
  {"hmc": {"fwhm_mm": 4.0}, "petref": {"strategy": "twa-window", "window_min": [0, 10]},
   "coreg_contrast_min": 1.2}
  ```

  [examples/settings_example.json](../examples/settings_example.json) spells out the
  built-in defaults as a starting point, and
  [examples/README.md](../examples/README.md) explains it. An empty file sets nothing.

The file is checked when monkeybiz starts, and a wrong key or value stops it before
anything runs, with the file and the key's path named; every error is listed:

```
monkeybiz: error: invalid configuration:
.../study.json: $.hmc: Additional properties are not allowed ('fwhm' was unexpected)
.../study.json: $.hmc.fwhm_mm: 'wide' is not of type 'number'
```

A flag whose value differs from the file's (or the default) is an override: the dry run
prints it (`Overrides: settings.hmc.enabled=True, settings.hmc.fwhm_mm=4.0`), and it is
recorded in `dataset_description.json` as `ConfigOverrides` and shown in the report.

### Species values in the config file

The config file may also change values of the species definition, in a top-level
`species` group, so a study need not copy a whole species file for one number. The group
is grouped as the species definition (every key is in
[Every species key](#every-species-key) below), for example a larger semiovale erosion and
a lower minimum volume for this study:

```
{
  "hmc": {"fwhm_mm": 4.0},
  "species": {
    "reference_regions": {"semiovale": {"erode_mm": 1.0, "min_volume_mm3": 30}}
  }
}
```

The group is merged onto the species definition of each participant (the one
`participants.tsv` selects, or `--species`, `--species-file`) before it is checked: a
group merges into a group key by key (here every other `semiovale` key, and every other
region, keeps its value), and anything else replaces the value, a list included
(`"cerebellum": {"indices": [251, 252]}` replaces the indices, it does not add to them).
A key the definition lacks is added, so the group can define a new reference region in
full. A key the species schema does not allow is an error naming it with its path in the
config file, before anything runs:

```
monkeybiz: error: invalid configuration:
.../study.json: $.species.reference_regions.semiovale.erode: unknown key (not in the species definition schema)
.../study.json: $.species.reference_regions.semiovale.erode_mm: 'wide' is not of type 'number'
```

Under `--species auto` the group applies to every participant's species; a key that one
species lacks (`wholegmp50` exists for `cynomolgus` only) stops the run when a
participant of that species is planned.

The merged definition is what is recorded and checksummed: its canonical JSON is written
to `logs/species-<name>-<first 12 hex digits of its sha256>.json` next to the settings
file, and the species entry of every sidecar's `ConfigFiles` names that file and its
sha256 (the dry run shows the checksum). A species group therefore changes the species
checksum: anatomy reused with `--anat-derivatives` from an output made without the same
group is treated as made with another species definition, as for any species difference
(the anatomy is reused, the reference masks are rebuilt, with a warning). A command-line
species flag (`--force-atropos`) is an override on top, recorded as `ConfigOverrides`, not
in the checksum.

### Every setting

<!-- BEGIN settings reference: generated by scripts/gen_cli_docs.py, do not edit -->

Every key of `monkeybiz/conf/schema/settings.schema.json` with its built-in default and the first sentence of its description (the schema has the rest, with the reasoning behind each value). A dotted path is a nested key of the config file: `hmc.ants.metric` is `{"hmc": {"ants": {"metric": ...}}}`. VERIFY marks a default tuned on macaque data; check it for your tracer and scanner.

| Setting | Type | Default | Description |
|---|---|---|---|
| `hmc.enabled` | boolean | `false` | Run head motion correction. |
| `hmc.fwhm_mm` | number | `3.5` | Smoothing FWHM in mm applied to frames before motion estimation (PETPrep --hmc-fwhm). |
| `hmc.threshold_frac` | number | `0.2` | Fraction of the robust intensity range used to threshold frames when choosing the initial frame. |
| `hmc.start_time_s` | number | `120` | Frames starting before this time (s) are not motion-corrected (PETPrep --hmc-start-time). |
| `hmc.init_frame` | integer or `"auto"` | `"auto"` | Initial frame index for motion estimation, or 'auto' for the frame with highest uptake (PETPrep --hmc-init-frame). |
| `hmc.init_frame_fix` | boolean | `false` | Keep the initial frame fixed during robust template estimation (PETPrep --hmc-init-frame-fix). |
| `hmc.memory_policy` | one of `"auto"`, `"off"` | `"auto"` | PETPrep --hmc-memory-policy: 'auto' enables fixed-frame and subsampling safeguards for high-memory scans (above 40 selected frames or 32 GB), 'off' disables them. |
| `hmc.engine` | one of `"freesurfer"`, `"ants"` | `"ants"` | HMC engine (--hmc-engine). |
| `hmc.ants.iterations` | integer | `5` | Template iterations (register every frame to the template, then rebuild the template), mri_robust_template's loop (at most 6 iterations there, stopping earlier when the updates fall below 0.03). |
| `hmc.ants.init_template` | one of `"frame"`, `"mean"` | `"frame"` | Initial template: 'frame' (the frame hmc.init_frame, or the highest-uptake thresholded frame when it is 'auto', as PETPrep's --inittp) or 'mean' (the mean of the selected preprocessed frames, mri_robust_template --inittp 0). init_frame_fix always starts from the frame. |
| `hmc.ants.iscale` | boolean | `true` | Scale every frame's intensity to a common level before averaging into the template (mri_robust_template --iscale, which PETPrep passes): factor = geometric mean of the frame totals / frame total. |
| `hmc.ants.metric` | one of `"MI"`, `"Mattes"`, `"MeanSquares"`, `"CC"` | `"MI"` | antsRegistration similarity metric. |
| `hmc.ants.radius_or_number_of_bins` | integer | `32` | Metric parameter: histogram bins for MI and Mattes, neighbourhood radius (voxels) for CC. |
| `hmc.ants.sampling_percentage` | number | `1.0` | Fraction of template voxels sampled by the metric: 1 is dense sampling (every voxel, deterministic whatever the random seed); a smaller value is ANTs' Regular sampling (random jitter, so results change with --random-seed). |
| `hmc.ants.gradient_step` | number | `0.1` | Rigid stage gradient step. |
| `hmc.ants.shrink_factors` | array of integers | `[4, 2, 1]` | Shrink factors per level, coarse to fine. |
| `hmc.ants.smoothing_sigmas` | array of numbers | `[2, 1, 0]` | Additional smoothing sigmas per level, coarse to fine, in voxels of the PET frame (on top of hmc.fwhm_mm). |
| `hmc.ants.registration_iterations` | array of integers | `[1000, 500, 250]` | Optimiser iterations per level; same length as shrink_factors. |
| `hmc.ants.convergence_threshold` | number | `1e-06` | Convergence threshold of each level. |
| `hmc.ants.convergence_window` | integer | `10` | Convergence window size (iterations) of each level. |
| `hmc.ants.winsorize_quantiles` | array of 2 numbers | `[0.005, 0.995]` | [lower, upper] intensity quantiles at which both images are winsorised. |
| `hmc.ants.mask_dilation_mm` | number or null | `6.0` | Fixed-image mask of every registration pass: the template's non-zero voxels (after the threshold) dilated by this many mm, so the dense metric visits the head and a margin rather than the whole field of view (several times faster, with transforms that differ negligibly from the unmasked registration). null: no mask, as mri_robust_template. |
| `hmc.ants.update_warn_mm` | number | `0.3` | Warn (stage hmc) when the mean displacement of the template's intensity centroid between the last two passes exceeds this many mm: the loop had not settled. |
| `petref.strategy` | one of `"twa"`, `"twa-window"`, `"auto"`, `"template"`, `"sum"`, `"first5min"` | `"twa"` | --petref strategy: PETPrep's auto, template, twa (whole scan), sum or first5min, or monkeybiz's twa-window (the frame-duration-weighted mean of the frames whose midpoints fall within window_min after InjectionStart). |
| `petref.window_min` | array of 2 numbers | `[0, 5]` | twa-window: [start, end] in minutes after InjectionStart; the frames whose midpoints fall within it make the reference. |
| `t1w_orientation` | one of `"header"`, `"auto"` | `"header"` | Orientation of the T1w (--t1w-orientation): 'header' (default) trusts the header, as PETPrep does. |
| `ct.available` | boolean | `true` | Whether to use a same-session CT: false means never use a CT even if one exists; true means use it when present. |
| `ct.frame_of_reference` | one of `"assert"`, `"identity"`, `"register"` | `"assert"` | How Transform(PETref -&gt; CT) is obtained: 'identity' trusts the headers without a check, 'register' always uses a rigid PETref to CT registration started from the headers, 'assert' runs that registration and uses identity when its displacement from identity is within header_tolerance_mm and header_tolerance_deg, otherwise the registered transform with one warning. |
| `ct.header_tolerance_mm` | number | `2.0` | 'assert' mode: largest translation in mm, at the CT skull-interior centroid, of the rigid PETref to CT registration (fixed mask: the CT head mask) started from the image headers for the headers to be trusted (identity used). |
| `ct.header_tolerance_deg` | number | `2.0` | 'assert' mode: largest rotation in degrees of that registration for the headers to be trusted. |
| `ct.hu_window` | array of 2 numbers | `[-200, 1500]` | [low, high] Hounsfield-unit window applied to the CT before registration (soft tissue through bone). (VERIFY) |
| `ct.downsample_to_mm` | number | `1.0` | Target isotropic CT voxel size in mm for registration and for the working grid of the brain-mask clip's cranial cavity. |
| `ct.no_pet_voxel_mm` | number | `1.2` | Stands in for the PET voxel size as the unit of the CT to T1w registration's smoothing sigmas when the subject has no PET series (anatomy-only subjects). |
| `ct.body_threshold_hu` | number | `-150` | Hounsfield-unit threshold above which a CT voxel is body (not air), for the CT head mask: the largest connected component above it, holes filled, dilated by species.ct_morphology.ct_head_dilation_mm, within the PET field of view. |
| `ct.bone_threshold_hu` | number | `400` | Hounsfield-unit threshold above which a CT voxel is bone, for the skull-interior mask. |
| `ct.bone_threshold_fallback_hu` | array of numbers | `[300, 200]` | Lower bone thresholds for the CT to T1w registration's skull-interior mask, tried in turn when the interior at bone_threshold_hu is smaller than the smallest plausible one (the lower ends of species.brain_volume_ml_range and species.ct_morphology.skull_to_brain_volume_ratio multiplied): a thin or low-density skull vault falls partly below bone_threshold_hu and leaves holes, so the interior shrinks to what the remaining bone still encloses, and both the start of the registration (the interior's centroid) and its plausibility check go wrong. (VERIFY) |
| `ct.registration_starts` | one of `"translation"`, `"rotated"` | `"translation"` | Starts of the CT to T1w registration (--ct-starts): 'translation' (default) registers once, from the translation that aligns the CT skull-interior centroid with the T1w brain-mask centroid. |
| `ct.t1w_start_rotations_deg` | array of array of 3 numbers | `[[-60, 0, 0], [-30, 0, 0], [30, 0, 0], [60, 0, 0]]` | registration_starts 'rotated': the rotated starts of the CT to T1w registration, besides the centroid translation: each [x, y, z] is a rotation in degrees about the T1w left-right, posterior-anterior and inferior-superior axes through the T1w brain-mask centroid (x applied first), composed with that translation. |
| `ct.t1w_start_min_improvement` | number | `0.002` | registration_starts 'rotated': smallest improvement of the final MI (ANTs metric value, lower is better) over the translation-only start for a rotated start's CT to T1w result to be kept instead. (VERIFY) |
| `coreg.dof` | one of `"rigid"`, `"affine"` | `"rigid"` | Degrees of freedom of the PETref to T1w and CT to T1w registrations (--coreg-dof): 'rigid' (6, the default) or 'affine' (12: an Affine stage with the same metric, pyramid, iterations and gradient step after the Rigid stage). |
| `coreg.affine_scale_range` | array of 2 numbers | `[0.9, 1.1]` | dof affine: plausible [min, max] scale factor (singular value of the linear part) of the PETref to T1w and CT to T1w transforms; a factor outside it is a warning (a change that large is more likely a failed registration than growth). (VERIFY) |
| `coreg.affine_max_anisotropy` | number | `1.03` | dof affine: largest plausible ratio of the largest to the smallest scale factor of an affine transform; above it a warning (growth scales the head about evenly; a stretched axis points to a failed registration). (VERIFY) |
| `coreg.affine_mask_dilation_mm` | number | `10.0` | dof affine: dilation in mm of the T1w brain mask used as the fixed mask of the PETref to T1w registration, in place of t1w_mask_dilation_mm. (VERIFY) |
| `coreg.shrink_factors` | array of integers | `[4, 2, 1]` | Shrink factors per level, coarse to fine (applied to the fixed image). |
| `coreg.smoothing_sigmas` | array of numbers | `[2, 1, 0]` | Smoothing sigmas per level, coarse to fine, in PET voxels (the voxel size in the PET header, mean of the three axes); converted to mm so the schedule is the same whatever the T1w or CT voxel size. |
| `coreg.metric` | one of `"MI"`, `"Mattes"`, `"CC"`, `"GC"`, `"MeanSquares"` | `"MI"` | antsRegistration similarity metric of all three rigid registrations. |
| `coreg.iterations` | array of integers | `[1000, 500, 250]` | Iterations per level; same length as shrink_factors. |
| `coreg.radius_or_number_of_bins` | integer | `32` | antsRegistration metric parameter: histogram bins for MI and Mattes, neighbourhood radius (voxels) for CC. |
| `coreg.sampling_percentage` | number | `1.0` | Fraction of fixed-image points sampled for the metric: 1 is dense sampling (every voxel of the fixed mask, deterministic), a smaller value is ANTs' Regular sampling (a regular grid with random jitter). |
| `coreg.gradient_step` | number | `0.1` | Rigid stage gradient step. |
| `coreg.convergence_threshold` | number | `1e-06` | Convergence threshold of each level. |
| `coreg.convergence_window` | integer | `10` | Convergence window size (iterations) of each level. |
| `coreg.winsorize_quantiles` | array of 2 numbers | `[0.005, 0.995]` | [lower, upper] intensity quantiles at which both images are winsorised. |
| `coreg.t1w_mask_dilation_mm` | number | `5.0` | Dilation in mm of the T1w brain mask used as the fixed mask of the PETref to T1w registration. |
| `coreg.search_mask_dilation_mm` | number | `20.0` | Without a CT: dilation in mm of the T1w brain mask that restricts the antsAI rigid search of the petref against the T1w (the search that starts the PETref to T1w registration; its rotation and translation grid is species.normalisation.brain_extraction.initialisation). |
| `coreg.multistart_shift_mm` | number | `6.0` | Without a CT, the multi-start agreement check (the coregistration check that needs no CT): the rigid PETref to T1w registration is rerun from two starts, the antsAI result moved by +- this many mm along the inferior-superior axis and rotated by +-multistart_rot_deg about the left-right axis; the three results must agree within one PET voxel (the mean voxel size in the PET header, at the T1w brain centroid) and multistart_max_disagreement_deg. (VERIFY) |
| `coreg.multistart_rot_deg` | number | `6.0` | Rotation in degrees of the two perturbed starts of the multi-start agreement check (see multistart_shift_mm). (VERIFY) |
| `coreg.multistart_max_disagreement_deg` | number | `1.0` | Largest rotation in degrees between any two of the three multi-start results before a warning is written (the translation limit is one PET voxel). (VERIFY) |
| `coreg.max_initial_to_final_deg` | number | `10.0` | Coregistration QC: largest plausible rotation (degrees) between the initial transform (CT chain or antsAI search) and the final PETref to T1w registration; above it a warning is written (a rigid refinement from a good start moves little; a large rotation means a poor start, from which the result can end centimetres off). (VERIFY) |
| `coreg_contrast_min` | number | `1.03` | Coregistration QC, the check that needs no CT: smallest acceptable ratio of the mean petref intensity inside the T1w brain mask (carried onto the PET by the final PETref to T1w transform) to the mean in the 2-voxel shell around it; below it a warning is written (the registration may have missed the brain). (VERIFY) |
| `surrogate.bridge` | one of `"auto"`, `"ct"`, `"t1w"` | `"auto"` | Which transform links the target CT to a donor's T1w: auto uses the CT-to-CT bridge where a donor has a CT and its CT-to-T1w transform on disk, else CT-to-T1w; ct or t1w force one. |
| `surrogate.transform` | one of `"similarity"`, `"affine"` | `"similarity"` | similarity (rigid plus one global scale; the surrogate keeps the donor voxels with a rewritten header) or affine (the surrogate is resampled). |
| `surrogate.rank_by` | one of `"cavity_surface_distance"`, `"dice"` | `"cavity_surface_distance"` | cavity_surface_distance: mean symmetric surface distance (mm) between the target's CT cranial cavity carried into donor T1w space and the donor brain mask, lower is better; dice: Dice of the same two masks. |
| `surrogate.max_candidates` | integer or `null` | `null` | null registers every donor; k keeps the k donors whose brain-mask shape (scale-free principal-axis ratios) is closest to the target cavity's, so size is never the criterion. |
| `surrogate.scale_range` | array of 2 numbers | `[0.8, 1.25]` | [min, max] of the donor-to-target scale; a candidate outside is rejected. |
| `surrogate.max_anisotropy` | number | `1.15` | affine only: largest over smallest scale factor; above it a candidate is rejected. |
| `brain_mask_refinement.advisory_removed_frac` | number | `0.05` | An advisory (stage brainmask, shown, not counted as a warning, never refusing the clip) is written when the CT skull clip removes more than this fraction of the tissue-refined brain mask: the brain-extraction registration put that much of the mask outside the skull (the mask before the clip was displaced or oversized), or the CT to T1w registration is off (check the Brain mask and Spatial normalisation panels and ct_registration_check in brainmask_qc.json). (VERIFY) |
| `motion_check.n_frames` | integer | `4` | Frames registered, spread evenly by index from the first frame whose midpoint follows hmc.start_time_s to the last frame. (VERIFY) |
| `motion_check.max_displacement_mm` | number | `1.2` | Largest displacement in mm of any voxel of the brain mask (the T1w brain mask on the PET grid) under a checked frame's registration to the PET reference before an advisory is written (shown in the Summary and the group table, not counted in n_warnings). (VERIFY) |
| `motion_check.max_rotation_deg` | number | `2.0` | Largest rotation in degrees of a checked frame before an advisory is written. (VERIFY) |
| `motion_check.warn_displacement_mm` | number | `2.0` | Largest brain-voxel displacement in mm (as max_displacement_mm) above which the drift is a counted warning rather than an advisory: the late frames are well off the atlas regions and the TACs of small regions are affected. (VERIFY) |
| `motion_check.metric` | one of `"MI"`, `"Mattes"`, `"MeanSquares"`, `"CC"` | `"MI"` | antsRegistration similarity metric of the check. |
| `late_frames.after_s` | number | `1800` | Frames whose midpoint is at least this many seconds after InjectionStart are late frames. |
| `late_frames.max_step_frac` | number | `0.25` | Frame-anomaly check: largest relative residual of a late frame's whole-brain mean from the value its neighbouring late frames predict (a straight line in log space, least-squares fitted over the time of up to two unflagged late frames on each side, the frame itself left out and robust to one bad neighbour; every late frame is checked, the worst one flagged first; with fewer than 4 late frames the step check is not run and the QC says so). (VERIFY) |
| `late_frames.max_roughness` | number | `0.1` | Largest acceptable roughness of a reference-region TAC over the late frames: the RMS of the second differences of its values divided by their mean (a smooth curve gives about 0; independent frame noise of relative size f gives about 2.4 f). (VERIFY) |
| `late_frames.roughness_single_frame_share` | number | `0.8` | When the largest second difference makes more than this share of the sum of squares, one frame drives the roughness and the advisory is one sentence naming that frame and pointing at the frame-anomaly warning (the full values stay in the sidecar). (VERIFY) |
| `coverage_min_frac` | number | `0.5` | Regions whose PET-grid volume divided by anatomical volume falls below this fraction are flagged as low coverage. |
| `min_pet_voxels` | integer | `10` | Regions with fewer PET voxels than this are flagged as low coverage. |
| `reference_coverage_min_frac` | number | `0.7` | Coverage rule of the reference regions (stricter than coverage_min_frac: a reference TAC is the denominator of every outcome): a reference region whose PET-grid volume divided by its anatomical volume falls below this fraction is flagged, in the reference-region coverage table, the TAC sidecar Warnings, the report and the group table. (VERIFY) |
| `reference_min_pet_voxels` | integer | `20` | Reference regions with fewer PET voxels than this are flagged as failed (as reference_coverage_min_frac). (VERIFY) |
| `fd_threshold_mm` | number | `0.5` | Framewise displacement threshold in mm (after rotation-to-mm conversion with the species head radius) above which a frame is flagged. |
| `dvars_threshold` | number | `1.5` | Standardised DVARS threshold above which a frame is flagged as a motion outlier (PETPrep --dvars-spike-threshold, default 1.5). |

<!-- END settings reference -->

### Every species key

<!-- BEGIN species reference: generated by scripts/gen_cli_docs.py, do not edit -->

Every key of the bundled species definitions (`monkeybiz/conf/species/*.yaml`, with the defaults of `monkeybiz/conf/schema/species.schema.json` filled in), with each species' value and the first sentence of its description (the schema and the YAML comments have the rest). A dotted path is a nested key of the config file's `species` group: `reference_regions.semiovale.erode_mm` is `{"species": {"reference_regions": {"semiovale": {"erode_mm": ...}}}}`. A list (`atlases`) is replaced as a whole. VERIFY marks a default tuned on macaque data; check it for your tracer and scanner.

| Key | Type | `cynomolgus` | `rhesus` | Description |
|---|---|---|---|---|
| `name` | string | `"cynomolgus"` | `"rhesus"` | Short species name used in reports and dataset_description.json (for example 'cynomolgus'). |
| `species_latin` | string | `"Macaca fascicularis"` | `"Macaca mulatta"` | Latin binomial of the species (for example 'Macaca fascicularis'). |
| `head_radius_mm` | number | `30` | `30` | Head radius in mm used to convert rotations to displacement for framewise displacement (FD). |
| `brain_volume_ml_range` | array of 2 numbers | `[45, 90]` | `[70, 120]` | Plausible [min, max] brain volume in mL; brain extraction outside this range raises a warning. |
| `gm_fraction_range` | array of 2 numbers | `[0.45, 0.75]` | `[0.45, 0.75]` | Plausible [min, max] grey-matter fraction, GM / (GM + WM + CSF) within the brain mask, the blood vessels (template.tissue_priors.vessels, their own label) excluded from numerator and denominator; Atropos results outside this range fall back to the template-prior segmentation (unless force_atropos). |
| `t1w_max_age_years` | number | `5` | `5` | Largest plausible gap in years between the T1w's acquisition and the PET's (acq_time of the *_scans.tsv files; for a T1w without a row, its JSON sidecar's AcquisitionDateTime; either direction); above it a warning (stage t1w_age) says the head and brain may have changed since the MR image (growth in young animals, atrophy in old ones); it is an advisory in the reports (shown, not counted as a warning). (VERIFY) |
| `template.id` | string | `"NMT31Sym"` | `"NMT31Sym"` | TemplateFlow template identifier without the 'tpl-' prefix (for example 'NMT31Sym'). |
| `template.revision` | string | `"manifest-sha256:bb25f6447780c58c71cd9d76a326535794f77b51272b2f26bc1aaff077cc0235"` | `"manifest-sha256:bb25f6447780c58c71cd9d76a326535794f77b51272b2f26bc1aaff077cc0235"` | Pinned template revision recorded in derivative sidecars. |
| `template.registration_res_index` | integer | `2` | `2` | TemplateFlow 'res' entity (an index, not mm) of the template volumes used for registration. |
| `template.registration_res_mm` | number | `0.5` | `0.5` | Expected isotropic voxel size in mm of the registration-resolution template (registration_res_index); checked against the voxel size of the resolved template T1w when the workflow is built, and a mismatch stops the run. |
| `template.atlas_res_index` | integer | `2` | `2` | TemplateFlow 'res' entity of the volumes from which atlases and tissue priors are warped (the finest available). |
| `template.t1w` | string | `"T1w"` | `"T1w"` | Stem of the whole-head template T1w. |
| `template.t1w_brain` | string | `"desc-brain_T1w"` | `"desc-brain_T1w"` | Stem of the skull-stripped template T1w. |
| `template.brain_mask` | string | `"desc-brain_mask"` | `"desc-brain_mask"` | Stem of the binary template brain mask. |
| `template.ventricle_mask` | string | `"desc-ventricles_mask"` | `"desc-ventricles_mask"` | Stem of the binary template ventricle mask (used by the semiovale recipe). |
| `template.cerebellum_mask` | string | `"desc-cerebellum_mask"` | `"desc-cerebellum_mask"` | Stem of the binary whole-cerebellum template mask. |
| `template.tissue_priors.dseg` | string | `"desc-tissue_dseg"` | `"desc-tissue_dseg"` | Stem of the template categorical tissue segmentation. |
| `template.tissue_priors.classes.GM` | array of integers | `[2, 3]` | `[2, 3]` | Template dseg values counted as grey matter. |
| `template.tissue_priors.classes.WM` | array of integers | `[4]` | `[4]` | Template dseg values counted as white matter. |
| `template.tissue_priors.classes.CSF` | array of integers | `[1]` | `[1]` | Template dseg values counted as cerebrospinal fluid (not the blood vessels, which are their own label). |
| `template.tissue_priors.vessels` | array of integers | `[5]` | `[5]` | Template dseg values of the blood vessels. |
| `template.tissue_priors.smoothing_mm` | number | `1.0` | `1.0` | Gaussian smoothing FWHM in mm applied to each binarised class before renormalisation. |
| `template.intermediate_template` | string or null | `null` | `null` | Optional documentation key: an intermediate template identifier for a future two-step normalisation. |
| `atlases` | array of object | 13: `CHARM1`, `CHARM2`, `CHARM3`, `CHARM4`, `CHARM5`, `CHARM6`, `SARM1`, `SARM2`, `SARM3`, `SARM4`, `SARM5`, `SARM6`, `tissue` | 13: `CHARM1`, `CHARM2`, `CHARM3`, `CHARM4`, `CHARM5`, `CHARM6`, `SARM1`, `SARM2`, `SARM3`, `SARM4`, `SARM5`, `SARM6`, `tissue` | Label images available for morphometry and TACs, selectable with --seg. |
| `normalisation.shrink_factors` | array of integers | `[8, 4, 2, 1]` | `[8, 4, 2, 1]` | antsRegistration shrink factors per level, coarse to fine. |
| `normalisation.smoothing_sigmas` | array of numbers | `[3, 2, 1, 0]` | `[3, 2, 1, 0]` | antsRegistration smoothing sigmas (voxels) per level; same length as shrink_factors. |
| `normalisation.prior_weight` | number | `0.25` | `0.25` | Atropos prior weighting (0 = ignore priors, 1 = priors only). |
| `normalisation.n4.shrink_factor` | integer | `4` | `4` | N4 shrink factor (-s). |
| `normalisation.n4.iterations` | array of integers | `[50, 50, 50, 50]` | `[50, 50, 50, 50]` | Iterations per fitting level; the list length is the number of levels (-c [i1xi2x...]). |
| `normalisation.n4.convergence_threshold` | number | `1e-07` | `1e-07` | N4 convergence threshold (-c [..., threshold]). |
| `normalisation.n4.bspline_fitting_distance_mm` | number | `60` | `60` | B-spline mesh spacing in mm for the bias field (-b [distance]). |
| `normalisation.brain_extraction.affine_iterations` | array of integers | `[1000, 500, 250]` | `[1000, 500, 250]` | Rigid- and affine-stage iterations for the coarsest levels; same length as syn_iterations, at most as long as shrink_factors. |
| `normalisation.brain_extraction.syn_iterations` | array of integers | `[100, 70, 30]` | `[100, 70, 30]` | SyN-stage iterations for the coarsest levels; same length as affine_iterations. |
| `normalisation.brain_extraction.scale_range` | array of 2 numbers | `[0.8, 1.05]` | `[0.8, 1.25]` | Plausible [min, max] scale factor (singular value of the linear part) of the quick registration's affine, which maps template points to T1w points (below 1: the T1w head is smaller than the template's). (VERIFY) |
| `normalisation.brain_extraction.fixed_mask_dilation_mm` | number | `3` | `5` | The quick registration runs, in every stage, with a fixed mask: the template brain mask dilated by this distance (mm; 0: undilated). (VERIFY) |
| `normalisation.brain_extraction.max_head_brain_det_ratio` | number | `1.1` | `1.1` | Head-versus-brain check: an unmasked rigid plus affine registration of the T1w to the template whole head runs beside the masked quick registration, from the same start; the ratio of its affine's determinant to the quick registration's affine determinant (template to T1w) above this value is an advisory (stage brain_extraction; not counted and not refusing --anat-derivatives reuse): the whole-head fit scales the template more than the brain fit, as it does on a thick scalp, so check the vertex panel for scalp or muscle inside the mask. (VERIFY) |
| `normalisation.brain_extraction.min_head_brain_dice` | number | `0.75` | `0.75` | Head-versus-brain agreement of the first start: the Dice overlap of the template brain mask carried into T1w space by the unmasked head registration's affine and by the masked quick registration's affine of the first start. (VERIFY) |
| `normalisation.brain_extraction.max_masked_mi` | number | `-0.185` | `-0.185` | Masked Mattes MI of the kept start's affine (the T1w on the template grid against the template, inside the template brain mask dilated by fixed_mask_dilation_mm) above which an advisory says that no start fits the template brain (stage brain_extraction; not counted). -0.185 (VERIFY), set for fixed_mask_dilation_mm 3: correct candidates score below it, wrong ones above; an advisory because the margin is small. |
| `normalisation.brain_extraction.template_mask_margin_frac` | number | `0.1` | `0.1` | The warped template brain mask is judged against the species brain-volume range widened by this fraction of each bound (lower bound times 1 minus the fraction, upper bound times 1 plus it); outside it the brain extraction is declared failed. (VERIFY) |
| `normalisation.brain_extraction.initialisation.start` | one of `"head_cap"`, `"centre_of_mass"` | `"head_cap"` | `"head_cap"` | T1w brain extraction only: where the head-pose search starts: head_cap, the centre of mass of a copy of the T1w cut to a sphere of crop_radius_mm around the head cap (the top head_cap_depth_mm of the Otsu head mask along the world superior axis), or centre_of_mass, the centre of mass of the uncropped copy. (VERIFY) |
| `normalisation.brain_extraction.initialisation.head_cap_depth_mm` | number | `50` | `50` | T1w brain extraction only: depth (mm) below the top of the head mask, along the world superior axis, of the head cap whose centroid is the centre of the crop. (VERIFY) |
| `normalisation.brain_extraction.initialisation.crop_radius_mm` | number | `50` | `50` | T1w brain extraction only: radius (mm) of the sphere around the crop centre outside which the copy the search moves is set to zero. (VERIFY) |
| `normalisation.brain_extraction.initialisation.retry_offsets_mm` | array of array of 3 numbers | `[[0, 25, 0], [0, -25, 0], [0, 0, 25], [0, 0, -25], [0, -50, 20]]` | `[[0, 25, 0], [0, -25, 0], [0, 0, 25], [0, 0, -25], [0, -50, 20]]` | T1w brain extraction only: offsets (RAS mm) of the crop centre from which the head-pose search and the quick registration are retried when the warped template brain mask is outside the template-mask plausibility range (brain_volume_ml_range widened by template_mask_margin_frac), the search ended on its translation boundary, a scale factor of the quick registration's affine is outside scale_range or the head/brain Dice of the first start is below min_head_brain_dice; among the starts whose scale factors lie in scale_range and whose mask volume is not below the widened range (failing that, those not below it, then those in scale_range, then all of them), the candidates are ranked by the masked Mattes MI of their own affine (lowest is best; the full-domain Mattes MI of the antsAI pose, the whole T1w carried into the template domain with 0 outside its field of view, breaks ties), the mask volume nearest the middle of the range deciding only when no start has a score. (VERIFY) |
| `normalisation.brain_extraction.initialisation.resolution_mm` | number | `2.0` | `2.0` | Isotropic voxel size (mm) of the template and T1w copies the search runs on. |
| `normalisation.brain_extraction.initialisation.search_factor_deg` | number | `15.0` | `15.0` | Rotation step (degrees) of the search (antsAI -s [step, .]). |
| `normalisation.brain_extraction.initialisation.arc_fraction` | number | `0.1` | `0.1` | Fraction of the full circle searched about each axis (antsAI -s [., fraction]). |
| `normalisation.brain_extraction.initialisation.translation_step_mm` | number | `10.0` | `10.0` | Translation step (mm) of the search grid (antsAI -g [step, .]). |
| `normalisation.brain_extraction.initialisation.translation_range_mm` | array of 3 numbers | `[0.0, 20.0, 20.0]` | `[0.0, 20.0, 20.0]` | Translation search extent (mm) along x, y, z (antsAI -g [., AxBxC]). |
| `normalisation.brain_extraction.initialisation.iterations` | integer | `10` | `10` | Optimiser iterations from each start (antsAI -c [n, ., .]). |
| `normalisation.atropos.iterations` | integer | `5` | `5` | Maximum number of EM iterations (-c [iterations, .]). |
| `normalisation.atropos.convergence_threshold` | number | `0.0` | `0.0` | EM convergence threshold (-c [., threshold]). |
| `normalisation.atropos.mrf_smoothing` | number | `0.1` | `0.1` | MRF smoothing factor (-m [smoothing, .]). |
| `normalisation.atropos.mrf_radius_vox` | integer | `1` | `1` | Isotropic MRF neighbourhood radius in voxels (-m [., RxRxR]). |
| `normalisation.jacobian_range` | array of 2 numbers | `[0.5, 2.0]` | `[0.5, 2.0]` | Plausible [min, max] Jacobian determinant of the SyN displacement field; the QC JSON reports the fraction of template-brain voxels outside it. |
| `normalisation.registration.rigid_iterations` | array of integers | `[1000, 500, 250, 100]` | `[1000, 500, 250, 100]` | Rigid-stage iterations per pyramid level; same length as shrink_factors. |
| `normalisation.registration.affine_iterations` | array of integers | `[1000, 500, 250, 100]` | `[1000, 500, 250, 100]` | Affine-stage iterations per pyramid level; same length as shrink_factors. |
| `normalisation.registration.syn_iterations` | array of integers | `[100, 70, 50, 20]` | `[100, 70, 50, 20]` | SyN-stage iterations per pyramid level; same length as shrink_factors. |
| `normalisation.registration.linear_gradient_step` | number | `0.1` | `0.1` | Gradient step of the rigid and affine stages (Rigid[step], Affine[step]). |
| `normalisation.registration.syn_gradient_step` | number | `0.1` | `0.1` | SyN gradient step (SyN[step, ., .]). |
| `normalisation.registration.syn_update_variance` | number | `3.0` | `3.0` | SyN update field variance in voxel space (SyN[., update, .]). |
| `normalisation.registration.syn_total_variance` | number | `0.0` | `0.0` | SyN total field variance in voxel space (SyN[., ., total]). |
| `normalisation.registration.mi_bins` | integer | `32` | `32` | Number of histogram bins of the MI metric (linear stages). |
| `normalisation.registration.mi_sampling_percentage` | number | `1.0` | `1.0` | Fraction of voxels sampled by the MI metric: 1 is dense sampling (every voxel, deterministic), a smaller value is ANTs' Regular sampling (jittered by the random seed). |
| `normalisation.registration.cc_radius` | integer | `4` | `4` | Neighbourhood radius in voxels of the CC metric (SyN stage). |
| `normalisation.registration.convergence_threshold` | number | `1e-06` | `1e-06` | Convergence threshold of every stage (-c [..., threshold, window]). |
| `normalisation.registration.convergence_window` | integer | `10` | `10` | Convergence window size of every stage. |
| `normalisation.registration.winsorize_quantiles` | array of 2 numbers | `[0.005, 0.995]` | `[0.005, 0.995]` | [lower, upper] intensity quantiles for winsorising both images (--winsorize-image-intensities). |
| `normalisation.min_template_mask_dice` | number | `0.9` | `0.9` | Normalisation QC: smallest acceptable Dice between the template brain mask carried onto the T1w by the normalisation (std2anat) and the T1w brain mask; below it a warning is written (the atlases are then misplaced). |
| `reference_regions.cerebellum.type` | `"labels"` | `"labels"` | `"labels"` | Always 'labels'. |
| `reference_regions.cerebellum.description` | string | `"cerebellar grey matter"` | `"cerebellar grey matter"` | Optional: the region in words for the methods text (logs/CITATION.md), a lower-case noun phrase such as 'cerebellar grey matter'; the text then names the region as 'the &lt;description&gt; region' with its name in parentheses. |
| `reference_regions.cerebellum.atlas` | string | `"SARM3"` | `"SARM3"` | Label of an entry in 'atlases'. |
| `reference_regions.cerebellum.indices` | array of integers | `[251]` | `[251]` | Atlas index values whose union forms the region. |
| `reference_regions.cerebellum.default` | boolean | `true` | `true` | Whether the region is processed when --ref-mask-name is not given. |
| `reference_regions.wholegm.type` | `"labels"` | `"labels"` | `"labels"` | Always 'labels'. |
| `reference_regions.wholegm.description` | string | `"whole-brain grey matter"` | `"whole-brain grey matter"` | Optional: the region in words for the methods text (logs/CITATION.md), a lower-case noun phrase such as 'cerebellar grey matter'; the text then names the region as 'the &lt;description&gt; region' with its name in parentheses. |
| `reference_regions.wholegm.atlas` | string | `"tissue"` | `"tissue"` | Label of an entry in 'atlases'. |
| `reference_regions.wholegm.indices` | array of integers | `[1]` | `[1]` | Atlas index values whose union forms the region. |
| `reference_regions.wholegm.default` | boolean | `true` | `true` | Whether the region is processed when --ref-mask-name is not given. |
| `reference_regions.semiovale.type` | `"recipe"` | `"recipe"` | `"recipe"` | Always 'recipe'. |
| `reference_regions.semiovale.description` | string | `"centrum semiovale"` | `"centrum semiovale"` | Optional: the region in words for the methods text (logs/CITATION.md), a lower-case noun phrase such as 'cerebellar grey matter'; the text then names the region as 'the &lt;description&gt; region' with its name in parentheses. |
| `reference_regions.semiovale.recipe` | `"semiovale"` | `"semiovale"` | `"semiovale"` | Recipe name. |
| `reference_regions.semiovale.erode_mm` | number | `1.2` | `1.2` | Erosion radius in mm applied to the candidate mask (per axis rounded to whole T1w voxels, round(erode_mm / voxel size), so on a 0.5 mm grid 1.0 and 1.2 mm erode the same two voxels). (VERIFY) |
| `reference_regions.semiovale.min_component_mm3` | number | `20` | `20` | Connected components (face connectivity) of the eroded mask smaller than this many mm3 are dropped; every larger one is kept. (VERIFY) |
| `reference_regions.semiovale.wm_probability_min` | number | `0.9` | `0.9` | Minimum subject WM probability for a voxel to be included. |
| `reference_regions.semiovale.above_ventricles` | boolean | `true` | `true` | Keep only voxels superior to the top of the template ventricle mask (cut in template space, then warped to the T1w). |
| `reference_regions.semiovale.min_volume_mm3` | number | `50` | `50` | Warn when the anatomical-space mask volume is below this many mm3. (VERIFY) |
| `reference_regions.semiovale.default` | boolean | `true` | `true` | Whether the region is processed when --ref-mask-name is not given. |
| `reference_regions.lowspillwm.type` | `"recipe"` | `"recipe"` | `"recipe"` | Always 'recipe'. |
| `reference_regions.lowspillwm.description` | string | `"low-spill white matter"` | `"low-spill white matter"` | Optional: the region in words for the methods text (logs/CITATION.md), a lower-case noun phrase such as 'cerebellar grey matter'; the text then names the region as 'the &lt;description&gt; region' with its name in parentheses. |
| `reference_regions.lowspillwm.recipe` | `"lowspill_wm"` | `"lowspill_wm"` | `"lowspill_wm"` | Recipe name. |
| `reference_regions.lowspillwm.wm_probability_min` | number | `0.9` | `0.9` | Minimum subject WM probability for a voxel to be a candidate. |
| `reference_regions.lowspillwm.psf_fwhm_mm` | number | `3.0` | `3.0` | FWHM in mm of the Gaussian point-spread function of the PET that smooths the binary structures mask into the spill-in map. (VERIFY) |
| `reference_regions.lowspillwm.max_spill_frac` | number | `0.15` | `0.15` | Largest estimated spill-in fraction (0 to 1) of a kept WM voxel: the value of the smoothed structures mask there. (VERIFY) |
| `reference_regions.lowspillwm.structures` | array of object | 3: `?`, `?`, `?` | 3: `?`, `?`, `?` | The grey-matter structures whose signal spills into the white matter: the union of these atlas labels in T1w space (every non-zero label of an entry without indices). |
| `reference_regions.lowspillwm.infratentorial.atlas` | string | `"SARM1"` | `"SARM1"` | Label of an entry in 'atlases'. |
| `reference_regions.lowspillwm.infratentorial.indices` | array of integers | `[162, 204, 279]` | `[162, 204, 279]` | Atlas index values of the infratentorial structures. |
| `reference_regions.lowspillwm.min_component_mm3` | number | `20` | `20` | Connected components (face connectivity) of the kept WM smaller than this many mm3 are dropped. (VERIFY) |
| `reference_regions.lowspillwm.min_volume_mm3` | number | `50` | `50` | Optional: warn when the anatomical-space mask volume is below this many mm3. |
| `reference_regions.lowspillwm.default` | boolean | `true` | `true` | Whether the region is processed when --ref-mask-name is not given. |
| `reference_regions.wholegmp50.type` | `"probseg"` | `"probseg"` | not set | Always 'probseg'. |
| `reference_regions.wholegmp50.description` | string | `"probabilistic whole-brain grey matter"` | not set | Optional: the region in words for the methods text (logs/CITATION.md), a lower-case noun phrase such as 'cerebellar grey matter'; the text then names the region as 'the &lt;description&gt; region' with its name in parentheses. |
| `reference_regions.wholegmp50.class` | one of `"GM"`, `"WM"`, `"CSF"` | `"GM"` | not set | Tissue class of the subject segmentation whose probability map is thresholded. |
| `reference_regions.wholegmp50.min_probability` | number | `0.5` | not set | Smallest posterior probability of a voxel in the region (inclusive), for example 0.5. |
| `reference_regions.wholegmp50.default` | boolean | `false` | not set | Whether the region is processed when --ref-mask-name is not given. |
| `force_atropos` | boolean | `false` | `false` | Use the Atropos segmentation even when its GM fraction is outside gm_fraction_range (the warning is still recorded); an Atropos failure then stops the run instead of falling back to the template-prior segmentation. |
| `ct_morphology.skull_closing_mm` | number | `2.0` | `2.0` | Radius in mm of the morphological closing of the bone mask before the skull interior is filled; bridges sutures and thin, porous bone. |
| `ct_morphology.skull_opening_mm` | number | `3.0` | `3.0` | Radius in mm of the morphological opening of the filled skull interior; cuts narrow channels (foramina, the optic canals and orbital fissures that join the orbits to the cranial cavity) before the largest connected component is kept. |
| `ct_morphology.t1w_mask_dilation_mm` | number | `10.0` | `10.0` | Dilation in mm of the T1w brain mask used as the fixed mask of the CT to T1w registration (brain plus the skull, whose bone is what the CT contributes). |
| `ct_morphology.ct_head_dilation_mm` | number | `10.0` | `10.0` | Dilation in mm of the CT head mask (settings.ct.body_threshold_hu), the fixed mask of the PETref to CT frame check in the 'assert' and 'register' modes: the dilation puts the head outline, which constrains that registration, inside the mask. |
| `ct_morphology.min_skull_brain_dice` | number | `0.8` | `0.8` | Coregistration QC: smallest acceptable Dice between the CT skull interior carried onto the T1w (CT to T1w registration) and the T1w brain mask; below it a warning is written (the CT to T1w registration failed, or the CT is not this animal's). |
| `ct_morphology.skull_to_brain_volume_ratio` | array of 2 numbers | `[0.8, 1.1]` | `[0.8, 1.1]` | Coregistration QC: plausible [min, max] ratio of the CT skull-interior volume to the T1w brain-mask volume (both on the T1w grid); outside it a warning is written (a CT of another animal, or a skull-interior mask that leaked). |
| `orientation_check.resolution_mm` | number | `2.0` | `2.0` | Isotropic voxel size (mm) of the T1w and template copies the 24 registrations run on. |
| `orientation_check.iterations` | array of integers | `[100, 50]` | `[100, 50]` | Iterations per level of each short rigid registration; same length as shrink_factors and smoothing_sigmas_vox. |
| `orientation_check.shrink_factors` | array of integers | `[2, 1]` | `[2, 1]` | Shrink factors per level, coarse to fine, of each short registration. |
| `orientation_check.smoothing_sigmas_vox` | array of numbers | `[1, 0]` | `[1, 0]` | Smoothing sigmas per level (voxels of the resolution_mm copies) of each short registration. |
| `orientation_check.gradient_step` | number | `0.2` | `0.2` | Gradient step of the short rigid registrations (Rigid[step]); the MI bins and the convergence threshold and window are those of normalisation.registration. |
| `orientation_check.min_margin` | number | `0.03` | `0.03` | Smallest full-domain MI margin (the whole T1w carried in each start's final pose into the whole template domain, monkeybiz.workflows.anat.posescore) between the best start and the best start whose pose snaps to another axis rotation for the decision to be trusted; below it the header is kept and a warning is written (ambiguous). (VERIFY) |
| `brain_mask_refinement.dilation_mm` | number | `3.0` | `3.0` | Tissue refinement: the refinement Atropos runs inside the warped template mask dilated by this many mm, with a fourth 'other' class whose prior is the dilated shell outside the warped mask, so the mask edge can move outwards or inwards by about this much. (VERIFY) |
| `brain_mask_refinement.min_brain_posterior` | number | `0.5` | `0.5` | Tissue refinement: a voxel stays in the refined mask when the summed posterior of the three brain classes (GM, WM, CSF) exceeds this value; holes are then filled and the largest connected component kept. (VERIFY) |
| `brain_mask_refinement.closing_mm` | number | `1.0` | `1.0` | Tissue refinement: radius in mm of the morphological closing of the refined mask (0: none). (VERIFY) |
| `brain_mask_refinement.max_change_frac` | number | `0.25` | `0.25` | Guard of both refinements: a step whose result removes more than this fraction of its input mask, or adds more than this fraction (tissue refinement), or takes the mask below the lower end of brain_volume_ml_range, is not used (the step's input mask is kept) and a warning (stage brainmask) is written: a refinement that removes a quarter of the brain is a failure, not a fix. (VERIFY) |
| `brain_mask_refinement.ct_closing_mm` | number | `8.0` | `8.0` | CT skull clip: radius in mm of the closing (dilation, 3D hole filling, erosion) of the CT bone mask (settings.ct.bone_threshold_hu) whose enclosed non-bone voxels are the closed skull interior. (VERIFY) |
| `brain_mask_refinement.cavity_opening_mm` | number | `8.0` | `8.0` | CT skull clip: radius in mm of the opening that separates the cranial cavity from the closed skull interior (which runs into the neck canal and the face): the closed interior is eroded by this radius (a ball) and the eroded component containing the brain-mask centroid (else the one overlapping the mask most) is the core, so passages narrower than twice the radius (the foramen magnum and the neck canal below it) are cut off; the core is then regrown within the closed interior by cavity_regrowth_mm. (VERIFY) |
| `brain_mask_refinement.cavity_regrowth_mm` | number | `16.0` | `16.0` | CT skull clip: geodesic distance in mm by which the core of the opening (cavity_opening_mm) is regrown within the closed interior: the cranial cavity is every closed-interior voxel whose shortest path to the core, staying inside the closed interior (Euclidean steps between neighbouring voxels), is at most this long (a path of neighbour steps is up to about 8 % longer than the straight line off the axes and the diagonals, so the oblique reach is a little under this value). (VERIFY) |
| `brain_mask_refinement.max_interior_ratio` | number | `1.5` | `1.5` | CT skull clip: an interior of the clip (the cranial cavity, or the closed interior when cavity_opening_mm is 0 or no cavity was found) larger than this many times the upper end of brain_volume_ml_range is a warning (stage brainmask): it is open (the opening did not separate the cavity from the neck canal, thin bone below settings.ct.bone_threshold_hu, a CT that does not cover the skull), so the clip trims little. (VERIFY) |
| `brain_mask_refinement.ct_tolerance_mm` | number | `1.0` | `1.0` | CT skull clip: the skull interior carried onto the T1w is dilated by this many mm before the brain mask is intersected with it, so the error of the rigid CT to T1w registration does not cut brain. (VERIFY) |

<!-- END species reference -->

### What is recorded

The effective settings (defaults, then the file, then the flags) are written, as sorted
JSON, to `logs/settings-<first 12 hex digits of their sha256>.json` in the output folder
at the start of the run. Every sidecar's `ConfigFiles` lists, with path and sha256, the
subject's species definition, the config file (when given) and that settings file, so
two outputs made with the same effective settings carry the same settings checksum
whatever file or flags produced them. `dataset_description.json` has the same list (with
every species definition of the output), and the report shows it, says whether each file
changed on disk since the run, and prints the effective settings under Diagnostics.

### A new tracer, injection protocol or scanner

Start from the defaults, run a few sessions, and look at the report. Settings that
often need a look (all VERIFY):

- **`coreg_contrast_min`** (1.03) is the smallest acceptable ratio of PET signal inside
  the brain to the shell around it, and goes with the PET reference. With the whole-scan
  reference (`twa`, the default) it is a gross-failure detector: for a tracer with little
  brain uptake, correct registrations give ratios only a little above 1, and a
  registration that missed the brain gives about 1 or less. An early-window reference
  (`twa-window`) raises the contrast of correct registrations well above that and allows
  a stricter minimum (for example 1.5): look at the `coreg_contrast` of a few sessions
  you have checked by eye, and set the minimum some 15 % below the lowest. No single
  minimum flags every error of a few millimetres or degrees; the checks with the CT and
  the PET-on-T1w panel are for those.
- **`petref.strategy`** and **`petref.window_min`** (`--petref`, `--twa-window`): the
  whole-scan average (`twa`, the default) suits most tracers; for one whose late frames
  lose structure, `twa-window` with a window in which the tracer shows the anatomy.
- **`late_frames`** (`after_s`, the step and roughness limits): your frame schedule and
  kinetics.
- **Another scanner.** The PET voxel size comes from the header (the rigid registration
  smoothing is given in PET voxels and converted with it, and the multi-start check
  uses one voxel as its limit). Set `motion_check.max_displacement_mm` to about one PET
  voxel (and `motion_check.warn_displacement_mm`, the counted warning, 2 mm by default,
  to at least that), keep `reference_min_pet_voxels` (20 voxels at 1.2 mm) at roughly the same
  volume, check `ct.hu_window` and `ct.bone_threshold_hu` on your CT, and set
  `ct.available` to false for a scanner without CT.

## Working directory, reruns and resuming

The working directory (`-w`, default `work` in the current directory) holds every
intermediate file, in PETPrep's layout (`<work>/monkeybiz_<version>_wf/sub_<label>_wf/`),
plus a configuration snapshot per run. Nipype caches each step there: rerunning the
same command with the same working directory reuses every step whose inputs have not
changed, so

- after a crash, fix the cause and rerun the same command: finished stages are not
  recomputed (the anatomy alone takes about 5 minutes per subject);
- adding an atlas (`--seg`) or changing a TAC-side setting reruns only what depends on
  it;
- after a monkeybiz update, use a new working directory (see "Upgrading monkeybiz").

When you change an option that decides which derivatives exist (CT versus no CT with
`--no-ct-init`, the atlases with `--seg`, the reference regions, `--level`, HMC on or
off), write to a new output folder. A rerun into the same output folder overwrites the
files it writes again but does not remove the stale derivatives of the earlier run: a
`from-ct_to-T1w` transform from a CT run, for example, survives a `--no-ct-init` rerun,
with a sidecar that looks current, next to a report that says no CT was used.

The working directory can be deleted after a successful run; the outputs do not need
it. `--reports-only` redraws the report figures from the outputs alone; `-w` is optional there, and
only used to find the run's configuration snapshot, which falls back to the copy in
`sub-<label>/log/<run_uuid>/monkeybiz.toml`.
`--clean-workdir` empties it before the run; do not use it while another monkeybiz
job uses the same directory. `--stop-on-first-crash` stops the whole run at the first
failure; without it, independent branches (other sessions, other subjects) carry on and
the command exits non-zero at the end with the crash files listed.

## Performance

`--nprocs` (processes in parallel) and `--omp-nthreads` (threads per process) control
the load. On a 32-core workstation a session of 40 to 54 frames takes 7 to 8 minutes at
`--nprocs 8 --omp-nthreads 4` with HMC off (most of it the anatomy), and about 19
minutes with HMC on with the FreeSurfer engine; the ANTs engine's HMC stage takes about
9 minutes against the FreeSurfer engine's 19 (the frames are registered in parallel, one
single-threaded registration per process slot). Memory is modest: the largest peak
Nipype's resource monitor recorded in testing was about 10 GB for the whole process
tree. `--mem` caps the memory Nipype schedules
against. `--t1w-orientation auto` adds about 15 s per subject; with `--ct-starts
rotated` the CT to T1w registration runs from five starts (in parallel, one process
slot each), so each CT costs about five times the CPU time of one registration (typically 2 to 6
minutes each, longer from a start that ends in a wrong pose). `--resource-monitor` records peak memory per stage in `timings.json` (and
writes `.proc-*` files to the current directory, so start the run from a scratch
folder). The rigid registrations and the brain extraction's quick registration run
single-threaded whatever `--omp-nthreads`, for reproducibility.

## Reports

Every participant run writes `OUTPUT_DIR/sub-<label>.html`; the `group` level writes
`group.tsv` and `group.html`. How to read them, and a checklist for the common
failures, is in [reports.md](reports.md).

## Anatomy-only runs

A subject with a T1w and no PET in any session is valid input: its anatomical workflow
runs and writes the anatomical derivatives under `sub-<label>/anat/`, with its logs
(`warnings.json`, `qc.json`, `timings.json`) in `sub-<label>/log/`. The plan and the log
say "no PET found; anatomical outputs only". When such a subject has a CT (in any
selected session, or in a subject-level `ct/` folder), the CT is registered to the T1w and clips
the brain mask as it does for a PET subject, and the CT to T1w transform is kept with the
anatomical derivatives. Several CTs are ranked as for a PET subject (the one acquired
closest to the T1w). Without a PET series the smoothing of that registration is in units
of `ct.no_pet_voxel_mm` instead of the PET voxel size, and the brain-mask QC records the
choice as "the subject has no PET series; CT used on its own". A CT-only session of a
subject that has PET in another session is not used for the clip, whichever sessions
`--session-label` or `--anat-only` select. A subject without a T1w is still skipped
with a logged reason.

`--anat-only` (the fMRIPrep and PETPrep flag) runs the anatomical workflow of every
selected subject with a T1w and ignores PET: no PET workflow is built and no `pet/`
directory is written. Use it to prepare the anatomy of animals ahead of their PET
studies, or to build a source study for the reuse below.

## Reusing anatomical derivatives across studies

The same animals are often scanned in many studies with the same MR image, under
different subject labels. `--anat-derivatives STUDY_DIR [STUDY_DIR ...]` lets a run take the
anatomical outputs of an earlier monkeybiz run instead of registering the T1w again:

```
monkeybiz /data/NEWSTUDY /data/NEWSTUDY/derivatives/monkeybiz participant \
    --anat-derivatives /data/OLDSTUDY /data/OTHERSTUDY
```

Each `STUDY_DIR` is a whole study folder: the raw BIDS dataset with its monkeybiz outputs
somewhere under `derivatives/` (found by `GeneratedBy[0].Name == "monkeybiz"` in their
`dataset_description.json`; with several, the newest version is used and the choice is
logged). A monkeybiz output folder can be given directly as well; its raw dataset is then
the `DatasetLinks.raw` of its description.

How a subject is matched:

1. The content checksum of the current subject's T1w (the stored voxel data and the
   affine rounded to 1e-4 mm, so a re-exported header or a recompressed file still
   matches) is compared with the checksum of every raw T1w of each source study. Subject
   labels play no part: `sub-01` here can match `sub-07` there. Source checksums are
   cached in `<source derivatives>/anat_checksums.json` (or in the working directory when
   that folder is read-only), so repeated lookups are cheap.
2. A match is used only when the source subject was processed as the same species (its
   `AnatomicalSources` entry's `Species`; compared per subject, since a run may mix
   species) with the
   same template revision, its subject has complete anatomical derivatives (the
   preprocessed T1w, brain mask, segmentation, probability maps, both template
   transforms and, from `--level resampling`, every atlas and reference region this run
   needs), and those derivatives were made from the matched T1w. Every rejected candidate
   is reported in the log and in the dry-run output; without a usable match the
   anatomical workflow runs as usual.
   Three more gates protect against copying a wrong brain mask or template transform:
   the source must have been made by a monkeybiz version with the same major and minor
   number as this run (`GeneratedBy[0].Version`: derivatives of 0.0.1 are reused by
   0.0.3, not by a 0.1 release, whose anatomical workflow may make a different brain mask or
   template transform); the source subject must have a `desc-template_mask` (written
   next to every refined brain mask, [The brain mask](#the-brain-mask); a source without
   one is refused and the log says so; run its anatomy again); and the source subject's run must have raised no
   `brain_extraction` or `normalisation` warning (advisories do not count: a head-pose
   search that ended beyond its rotation grid does not refuse the reuse; a failed
   brain extraction, the template brain mask outside the species volume range, widened by
   `template_mask_margin_frac`, from every start tried, does). `--anat-derivatives-force` overrides
   these gates, and is the
   expected flag after a minor upgrade when you have checked that the source anatomy is
   still what you want; the reuse then carries a warning (in the log, the dry-run notes
   and, for a version difference, the session's warnings). Look at the source's
   brain-mask and normalisation figures before forcing. The same flag reuses anatomy
   refused for a warning that turned out harmless, for example a head-pose search that
   ended beyond its translation grid with a correct result.
3. On a match, every file of the source subject's `anat/` folder is copied (hard-linked
   when on the same file system) into this run's output under the new subject label:
   `sub-<old>` becomes `sub-<new>` in file names and inside TSV and JSON files. Images
   and transforms are never modified. Each sidecar's `Sources` names the file it was
   copied from as a `bids:<link>:` URI, with the source derivatives added to this
   dataset's `DatasetLinks`, and gains `ReusedFrom` (source study, derivatives folder,
   subject and monkeybiz version) and `SourceT1wChecksum`. The source run's anatomical QC
   is copied into the session `log/qc.json`, next to an `anat_wf.anat_reuse` entry, and
   `warnings.json` notes the reuse. The PET workflows then run on the copies.

The dry-run table shows `reused` or `run` in its `anat` column, followed by one
`anat: reused from <path>` or `anat: run from <T1w>` line per subject.

Every anatomical sidecar written by monkeybiz records `SourceT1wChecksum`, and
`dataset_description.json` lists, under `AnatomicalSources`, each subject's raw T1w, its
checksum and, when reused, `ReusedFrom`.

Keep the atlases of the source run in mind: the copies are the source run's files. The
reference regions are compared through the species definition: when the source subject
was made with a species definition whose sha256 (the species entry of the `ConfigFiles`
of its preprocessed T1w sidecar, or of the source `dataset_description.json` when the
sidecar has none) differs from this subject's, the anatomy is still reused but the
reference masks are rebuilt from the reused segmentation and template transform, with a
warning; a source subject that lacks those files is not used. A `species` group in the
config file changes that checksum (it is part of the species definition), so it counts
as a species difference here. The settings (their checksum) play no part in the match:
anatomy made with other CT or orientation settings (`settings.ct.*`,
`settings.t1w_orientation`) is reused as it is, so rerun the anatomy in the source study,
or run without `--anat-derivatives`, when those settings must apply.

Reuse is provenance, not a problem: the report lists it under Anatomy and among the
notes, not as a warning. Per-participant jobs writing into one output folder at the same
time keep each other's entries: `dataset_description.json` and the checksum cache are
merged and replaced atomically, and a source study already linked in the output's
`DatasetLinks` keeps its link name. `--dry-run` never writes the checksum cache.

## Subjects without an MR image: surrogate T1w

Some animals have a PET and a CT but no MR image. With `--surrogate-anat auto` monkeybiz
gives such a subject a surrogate T1w: the T1w of another animal (the donor) whose braincase
best matches the subject's CT skull, scaled to the subject's size through the CT. The
ordinary anatomical and PET workflows then run on it, and every output of the subject says
that its anatomy is a surrogate.

```
monkeybiz /data/NEWSTUDY /data/NEWSTUDY/derivatives/monkeybiz participant \
    --surrogate-anat auto --anat-derivatives /data/OLDSTUDY
```

For the step-by-step procedure, from a library of MR images to a processed subject, see
[surrogate.md](surrogate.md); this section is the reference. When no donor is accepted
or the donor looks wrong, see [troubleshooting.md](troubleshooting.md#9-surrogate-no-donor-accepted-a-wrong-donor-or-a-failing-bridge).

Use it when the alternative is to lose the subject, and read the results with the limits
below in mind. The default, `--surrogate-anat off`, skips such a subject with the logged
reason. `--surrogate-subjects LABEL [LABEL ...]` turns the surrogate on for the named
subjects only; it cannot be combined with `--surrogate-anat auto`. A surrogate needs the
CT: with `ct.available: false` in the settings the subject is skipped with that reason, and
so is a subject with no session that has both a CT and a PET. A subject that has a T1w in
any session never gets a surrogate.

### The three passes

1. Pass 1 is the ordinary run of every subject with a T1w (a raw one, or a surrogate saved
   by an earlier run).
2. Pass 2 builds the donor pool once, after pass 1 (so the anatomy of this run counts), and
   generates the surrogate of each waiting subject, one subject at a time, with that
   subject's candidates registered in parallel (`--nprocs`).
3. Pass 3 runs the ordinary workflows of the subjects that now have a surrogate.

Process each subject that waits for a surrogate in a single job: two concurrent jobs of
the same subject (for example one per session with `--session-label`) would both run pass
2 and could pair one job's surrogate image with the other's sidecar. Per-participant jobs
are fine.

`--dry-run` shows which subjects wait for a surrogate, the anchor CT of each and the donor
pool line, and writes nothing. `--boilerplate-only` and `--reports-only` do not run pass 2.

### The donor pool

The donors are the subjects whose monkeybiz anatomical derivatives exist: those of this
study (its output folder) and those of every `--anat-derivatives` study. A donor must be
admitted like reused anatomy (complete derivatives made from its raw T1w, same minor
version, no brain-extraction or normalisation warning), and in addition must have a
`desc-template_mask` (written next to every refined brain mask): a donor without one is
refused, because its brain mask may be unrefined and would bias the scores.
`--anat-derivatives-force` overrides these gates and the pool says so in its notes. The
pool is filtered to the subject's species and template, then deduplicated by the content
checksum of the raw T1w (the same animal in several studies counts once, the first
compatible copy: the current study first, then the studies in command-line order), and
never contains a surrogate. Subject
labels play no part. Every refusal is a note in the log, and the dry run prints the pool
line. A subject of this study that has a raw T1w but no derivatives in the output folder
is left out with a note (not selected in this run, or its run did not produce them); with
per-participant jobs the donors of this study are therefore the ones whose jobs finished
before pass 2 starts, so give the other studies' derivatives with `--anat-derivatives` or
run the donors first.

### The bridges

Each donor is a candidate. The bridge is the transform from the subject's CT to the donor's
T1w. `surrogate.bridge: auto` (the default) uses a CT to CT bridge where the donor has a CT
and its CT to T1w transform on disk whose registration check did not fail (two CTs from
the same scanner share their pose and contrast), else the CT to T1w registration of the CT workflows; `ct` and `t1w` force one.
Under `ct` a donor without a CT is left out and named in the log.

A donor's CT and its transform come from the donor's anatomical outputs (any subject with
a usable CT has one there, PET or not), otherwise from its PET sessions. A library of
animals processed with `--anat-only`, whose animals have a CT, therefore gives CT to CT
bridges. When a study reuses a library animal's anatomy with `--anat-derivatives`, the copied
transform leads to the source study's CT: the donor's own CT in this study is used first
(it was acquired in the same position as its PET), and the source study's CT only when the
donor's own study has none. A donor whose CT is missing or empty is a CT to T1w candidate.
Both registrations are rigid plus one global scale (`surrogate.transform: similarity`, the
default) or a full affine (`affine`, which resamples the donor T1w and checks the
anisotropy). The scale is the donor-to-target size ratio, estimated from the bone. The PET
registration that follows is rigid, as always.

The candidates are numbered by their position among the donors kept, in pool order. A
candidate whose registration fails (a truncated donor file, an ANTs error, a non-finite
metric) is a `registration failed` row with its error and the others go on.

### Ranking and guards

Every candidate whose registration succeeded is scored in donor T1w space, whether the guards then accept or reject it. The score that ranks is
`surrogate.rank_by`: `cavity_surface_distance` (the default; the mean symmetric surface
distance in mm between the subject's cranial cavity and the donor brain mask, lower is
better) or `dice` (the Dice of the same two masks). The cavity, the closed skull interior
without the neck canal and the face passages, is used rather than the skull interior the
registration uses, because that one is cut at the skull base and the orbits. Four guards
reject a candidate, each with a reason in the candidate table:

| Guard | Key |
|---|---|
| skull Dice at least this | species `ct_morphology.min_skull_brain_dice` |
| skull to brain volume ratio inside this range | species `ct_morphology.skull_to_brain_volume_ratio` |
| scale inside this range | `surrogate.scale_range` |
| anisotropy at most this (affine only) | `surrogate.max_anisotropy` |

With `surrogate.max_candidates: k` only the k donors whose brain shape (scale-free principal
axes) is closest to the subject's cavity are registered, so size is never the criterion.
The default registers every donor. The scale range and the anisotropy limit were set on
macaque data (see the settings descriptions): the scale range is a backstop for gross
misregistrations, which the skull Dice also catches.

### Head pose

The CT of a subject is usually in a different head pose from the donor's MR. If the
candidate table shows low skull Dice for every donor, add `--ct-starts rotated`: the pose
is searched once, on one donor, and the rotated starts are used for all candidates (the CT
to CT bridge shares its pose and does not use them). The T1w orientation check never runs
on a surrogate, whatever `--t1w-orientation` says: pass 3 trusts the surrogate's header,
which the pipeline wrote itself (the bridge places the donor in the subject's CT world, so
the surrogate carries the head pose of the PET/CT bed, which can be tilted tens of
degrees). The check is meant for mislabelled scanner headers, and on a tilted CT pose it
could misread the tilt as a mislabel. The sidecar records `T1wOrientation: header`.

### The result and reruns

The surrogate is written under `<out>/sourcedata/sub-<label>/anat/`, with a sidecar that
holds the `SurrogateAnatomy` record, the whole candidate table (`SurrogateCandidates`) and
the anchor CT. The accepted bridges are kept in `surrogate_bridges/`. The candidate table
is also written to `sub-<label>/log/<run_uuid>/surrogate_candidates.json`, and the report
shows it in its Surrogate anatomy section. See [outputs.md](outputs.md).

A saved surrogate is reused by later runs, also without `--surrogate-anat`, so a rerun does
not pick another donor. A raw T1w always wins: if the subject has one later, the saved
surrogate is ignored with a counted warning (delete it to silence the warning). Deleting
the surrogate image and sidecar (the folder `sourcedata/sub-<label>/`) makes the next run
with the flag generate a new one. A surrogate with only one of the two files is not used:
with the flag on and a usable CT, a new one is generated (the log warns that the files were
incomplete; the warning is not counted); without the flag the subject is skipped with "no
T1w for subject". A saved surrogate whose anchor CT is missing or unreadable, or whose
session has no PET, is not used either: the subject is skipped with a message that
names the CT and tells you to delete the surrogate so that the next run with the flag
generates a new one.

A subject whose pool is empty, or whose candidates all failed or were rejected, is skipped
with a counted `surrogate_anatomy` warning in its logs and the other subjects go on. The
exit code is 0 for such a skip and 1 when a subject's own preparation crashed (its crash
files are printed). The CT used is the anchor CT, the earliest CT across all the subject's
sessions that has a PET, whatever `--session-label` selects.

### Limits

The surrogate is another animal's brain. Its overall size is the subject's, set by the
bone, but its shape is the donor's beyond one global scale: sulci, ventricles and the
proportions of the lobes differ, so small regions are biased and the volumes in
`morph.tsv` are the donor's scaled, not the subject's. Large regions, the reference
regions and whole-brain values suffer least: when a surrogate is compared with the same
animal's own MR, reference-region and whole-brain TACs typically agree within a few
percent and the brain masks overlap closely, while single small parcels can be off by
tens of percent. A CT to CT bridge does better than a CT to T1w bridge. The
white-matter reference region (semiovale) follows the donor's white matter most closely
and can be empty for a small animal. The registration of the PET to the surrogate is
rigid and is checked by the CT as for any subject, but the CT checks the skull, not the
brain it contains. Do not pool a surrogate subject silently with MR-based subjects:
filter on `SurrogateAnatomy` (see [petfit-contract.md](petfit-contract.md)). A subject
can get no surrogate at all (every candidate rejected by the guards; it is then skipped
with a counted warning), and a surrogate's brain extraction can fail in pass 3 (a
counted warning in its report): read the report's warnings before using a surrogate
subject.

## Upgrading monkeybiz

Use a new working directory (`-w`) after upgrading monkeybiz. Nipype reuses a cached node
when its inputs and its own code are unchanged, not when a module it calls has changed;
the QC nodes carry a hash of their helper modules, but other nodes do not.

Anatomy made by another minor version is not reused by `--anat-derivatives` without
`--anat-derivatives-force` (see
[Reusing anatomical derivatives across studies](#reusing-anatomical-derivatives-across-studies)).
A config file that names a key the new version does not know stops the run with the key
and its path named, before anything runs.

## Flag reference

`monkeybiz --help` prints the same list.

<!-- BEGIN flag reference: generated by scripts/gen_cli_docs.py, do not edit -->

Defaults below are the built-in ones (no `--config` file, `--species auto`). Flags whose default comes from the settings (the HMC flags, `--petref`, `--twa-window`, `--coreg-dof`) show the value of a `--config` file in `monkeybiz --config FILE.json --help`, and `--seg` and `--ref-mask-name` show a species' own defaults with that species forced, for example `monkeybiz --species rhesus --help`.

### Positional arguments

- `bids_dir`: The root folder of a BIDS valid dataset (sub-XXXXX folders should be found at the top level in this folder).
- `output_dir`: The output path for the outcomes of preprocessing and visual reports.
- `analysis_level`: Processing stage to be run: "participant" preprocesses each subject; "group" writes the group QC table (group.tsv, group.html) from the subject outputs already in output_dir (see BIDS-Apps specification). One of `participant`, `group`.

### Options for filtering BIDS queries

- `--participant-label PARTICIPANT_LABEL [PARTICIPANT_LABEL ...]` (also `--participant_label`): A space delimited list of participant identifiers or a single identifier (the sub- prefix can be removed)
- `--session-label SESSION_LABEL [SESSION_LABEL ...]`: A space delimited list of session identifiers or a single identifier (the ses- prefix can be removed)
- `--bids-filter-file FILE`: A JSON file describing custom BIDS input filters using PyBIDS, keyed by query name ("pet", "t1w"). For further details, please check out https://petprep.readthedocs.io/en/latest/faq.html#how-do-I-select-only-certain-files-to-be-input-to-PETPrep.
- `--derivatives PACKAGE=PATH [PACKAGE=PATH ...]` (also `-d`): Accepted for compatibility with PETPrep command lines: each PATH is recorded in the output's DatasetLinks (as `--derivatives name=/path`), but nothing is reused from it. To reuse anatomy, use --anat-derivatives.
- `--anat-derivatives STUDY_DIR [STUDY_DIR ...]`: Reuse the anatomical outputs of earlier monkeybiz runs: each STUDY_DIR is a study folder (raw BIDS data with monkeybiz derivatives under derivatives/) or a monkeybiz output folder. A subject whose T1w has the same image content as a raw T1w of a study (content checksum; subject labels are ignored) gets that study subject's anatomical derivatives copied under its own label, and its anatomical workflow does not run.
- `--anat-derivatives-force`: Reuse --anat-derivatives outputs that would otherwise be refused: made by a monkeybiz version of another major or minor number (a patch difference is accepted without it), or from a subject whose brain extraction or normalisation raised a warning. The reuse is recorded as a warning.

### Options to handle performance

- `--nprocs NPROCS` (also `--nthreads`, `--n_cpus`, `--n-cpus`): Maximum number of threads across all processes.
- `--omp-nthreads OMP_NTHREADS`: Maximum number of threads per-process.
- `--mem MEMORY_MB` (also `--mem_mb`, `--mem-mb`): Upper bound memory limit for monkeybiz processes.
- `--low-mem`: Accepted for compatibility with PETPrep command lines; has no effect.

### Options for performing only a subset of the workflow

- `--level {minimal,resampling,full}`: Processing level; may be 'minimal' (nothing that can be recomputed), 'resampling' (recomputable targets that aid in resampling) or 'full' (all target outputs). Default: `full`.
- `--anat-only`: Run anatomical workflows only (every selected subject with a T1w; PET is ignored). Without it, a subject with a T1w and no PET gets anatomical outputs only.
- `--boilerplate-only` (also `--boilerplate_only`): Generate boilerplate only.
- `--reports-only`: Only generate reports, don't run workflows: rebuild each selected subject's figures and sub-&lt;label&gt;.html from the existing output directory, for the subject's newest run, finished or crashed. -w is optional here (only used to find the run's configuration snapshot; the copy in the subject's log folder is used otherwise).

### Workflow configuration

- `--output-spaces [OUTPUT_SPACES ...]`: Standard and non-standard spaces to resample anatomical and PET images to, in PETPrep's grammar ``<SPACE>[:cohort-<label>][:res-<resolution>][...]``. Recorded in the run configuration; monkeybiz resamples the dynamic PET only once (native PET grid) and writes anatomical derivatives in T1w and NMT31Sym space regardless.
- `--config FILE.json`: Settings file (JSON), grouped as monkeybiz/conf/schema/settings.schema.json, for example {"hmc": {"fwhm_mm": 3.5}, "petref": {"strategy": "twa-window", "window_min": [0, 5]}}. Every key is optional (an unknown key is an error); the others keep their built-in defaults, and a flag given on the command line wins over the file. examples/settings_example.json is a worked example. The effective settings are written to logs/settings-&lt;checksum&gt;.json and their checksum to every sidecar.
- `--species {auto,cynomolgus,rhesus}`: Species definition. 'auto' reads each participant's species from the species column of participants.tsv (Macaca fascicularis: cynomolgus; Macaca mulatta: rhesus; case is ignored); a participant whose species is missing or not one of these is skipped with a logged reason. A bundled name forces that species for every participant. Default: `auto`.
- `--species-file FILE`: A custom species definition (YAML in the format of the bundled monkeybiz/conf/species/*.yaml, validated against monkeybiz/conf/schema/species.schema.json), used for every participant instead of --species.
- `--no-ct-init`: Do not use the CT to initialise the PET to T1w registration (an antsAI rotation and translation search of the PET against the T1w instead; nothing then checks the result independently). By default the CT initialises it whenever the session has a CT. The brain-mask clip of the anatomy still uses the CT; the setting ct.available false (--config) turns every use of the CT off.
- `--coreg-dof {rigid,affine}`: Degrees of freedom of the PET to T1w and CT to T1w registrations (setting coreg.dof). 'affine' adds an affine stage after the rigid one, for an animal whose T1w predates growth; the scale factors are reported and checked against coreg.affine_scale_range. Experimental, never the default: with a much older T1w its scale factors can be anisotropic. Default: `rigid`.
- `--t1w-orientation {header,auto}`: How the T1w orientation is established (setting t1w_orientation). 'header' trusts the header, as PETPrep does. 'auto' checks the header's anatomical labels against the template before brain extraction (the 24 axis rotations, species orientation_check); when a rotation other than the identity fits clearly better, the pipeline uses a working copy of the T1w with the corrected header (the raw file is never changed) and writes a warning naming the rotation. Use 'auto' when a header may be wrong: a brain mask of a few mL or far above the species range, a template-mask Dice warning, or a scanner whose console position was entered wrongly. It costs about 15 s per subject; on a nearly symmetric head the check can be ambiguous (the header is then kept, with a warning). Default: `header`.
- `--ct-starts {translation,rotated}`: Starts of the CT to T1w registration (setting ct.registration_starts). 'translation' registers once, from the translation that aligns the CT skull interior with the T1w brain. 'rotated' also registers from rotated copies of that start (setting ct.t1w_start_rotations_deg, [x, y, z] degrees: [[-60, 0, 0], [-30, 0, 0], [30, 0, 0], [60, 0, 0]]) and keeps the best result whose CT skull interior overlaps the T1w brain mask. Use 'rotated' when the head pose differs by tens of degrees between the PET/CT and the MR; the symptom is a low CT skull Dice warning. It costs one more rigid registration per rotated start, about 5 to 15 minutes per CT. Default: `translation`.
- `--surrogate-anat {off,auto}`: Give a subject with PET and CT but no T1w a surrogate T1w: the donor T1w whose braincase best matches the subject's CT skull, scaled to the subject through the CT (donors: this study's subjects with a T1w and the --anat-derivatives studies). 'off' (default) skips such subjects. The surrogate is written to &lt;output_dir&gt;/sourcedata/ and reused by later runs; every output of the subject is flagged. Settings: the surrogate group of --config. Default: `off`.
- `--surrogate-subjects LABEL [LABEL ...]`: Turn the surrogate T1w on for these subjects only (instead of --surrogate-anat auto).
- `--random-seed SEED`: Initialize the random seed for the workflow: the ANTs (antsRegistration, antsAI, Atropos), NumPy and FreeSurfer seeds are derived from it. With the same seed the single-threaded rigid registrations are reproducible; N4, SyN, Atropos and resampling are multi-threaded and still differ slightly between runs.

### Options for head motion correction

- `--hmc`: Run head-motion correction. Off by default for anaesthetised animals (setting hmc.enabled).
- `--hmc-off`: Disable head-motion correction (PETPrep's flag): identity transforms and zero motion confounds are written.
- `--hmc-fwhm HMC_FWHM`: FWHM for Gaussian smoothing applied during head-motion estimation. Default: `3.5`.
- `--hmc-start-time HMC_START_TIME`: Time (in seconds) after which head-motion estimation is performed. Default: `120`.
- `--hmc-init-frame [HMC_INIT_FRAME]`: Initial frame index for head-motion estimation; omit or use 'auto' to select the frame with highest uptake. Default: `auto`.
- `--hmc-init-frame-fix`, `--no-hmc-init-frame-fix`: Keep the chosen initial reference frame fixed during head-motion estimation. Default: `--no-hmc-init-frame-fix`.
- `--hmc-memory-policy {auto,off}`: Policy for automatic HMC memory safeguards. 'auto' estimates robust-template memory from the PET data and enables fixed-frame/subsample safeguards for high-risk scans; 'off' disables these automatic safeguards. They apply to --hmc-engine freesurfer only: the ants engine iterates whatever the frame count unless --hmc-init-frame-fix. Default: `auto`.
- `--hmc-engine {freesurfer,ants}`: Head-motion correction engine (monkeybiz; setting hmc.engine). 'ants' runs PETPrep's robust-template procedure with ANTs antsRegistration and needs neither FreeSurfer nor FSL; 'freesurfer' is PETPrep's own HMC (FSL fslmaths and FreeSurfer mri_robust_template; needs both and a FreeSurfer licence). Both write the same files. 'ants' (with the MI metric) recovers the known motion of a kinetic phantom best, hence the default; 'freesurfer' restores PETPrep's HMC. Default: `ants`.
- `--petref {twa,twa-window,template,sum,first5min,auto}`: Strategy for generating the PET reference. 'twa' computes the time-weighted average of the whole scan: the most counts and the head outline, the better reference for most tracers. 'twa-window' (monkeybiz) is the time-weighted average of the frames whose midpoints fall within --twa-window, for a tracer whose late frames lose structure (early frames carry flow-like contrast). 'auto' evaluates multiple strategies to select the best reference. 'template' uses the motion correction template, 'sum' produces a summed image of the motion-corrected series, and 'first5min' averages the early (0-5 minute) portion of the acquisition. Default: `twa`.
- `--twa-window START END`: Window of the 'twa-window' PET reference, in minutes after InjectionStart (setting petref.window_min); implies --petref twa-window. Default: `0 5`.

### Segmentation options

- `--seg ATLAS`: Atlas to extract TACs and volumes for; repeat the flag for several atlases (choices: CHARM1, CHARM2, CHARM3, CHARM4, CHARM5, CHARM6, SARM1, SARM2, SARM3, SARM4, SARM5, SARM6, tissue). The number is the level, 1 coarse to 6 fine; docs/atlases.md shows the regions of each level. Default: each participant's species' defaults: CHARM2 SARM2 tissue for every bundled species.
- `--no-atropos`: Skip Atropos and use the warped template tissue prior as the subject segmentation. By default the T1w is segmented with Atropos.
- `--force-atropos`: Always use the Atropos segmentation: no fallback to the template tissue prior when its GM fraction is outside the species definition's gm_fraction_range (the warning is still recorded) or when Atropos fails (the run stops). For old or unusual T1w images.

### Options for reference mask generation

- `--ref-mask-name REGION`: Predefined reference region (species definition); repeat the flag for several regions (choices: cerebellum, wholegm, semiovale, lowspillwm, wholegmp50). Not defined for every bundled species: wholegmp50; a participant whose species lacks a requested region stops the run before anything is written. Default: each participant's species' defaults: cerebellum wholegm semiovale lowspillwm for every bundled species.
- `--lowspillwm-fwhm MM` (also `--lowspillwm_fwhm`): FWHM in mm of the PET point-spread function used by the lowspillwm reference region (low-spill white matter): the grey-matter mask is smoothed by it to estimate the spill-in of each white-matter voxel (species setting reference_regions.lowspillwm.psf_fwhm_mm). Set it to your scanner's measured resolution. Default: each participant's species' value: 3 for every bundled species.
- `--lowspillwm-spill-threshold FRACTION` (also `--lowspillwm_spillthreshold`): Largest estimated grey-matter spill-in fraction (0 to 1) of a white-matter voxel kept in the lowspillwm reference region (species setting reference_regions.lowspillwm.max_spill_frac). Lower is purer and smaller. Default: each participant's species' value: 0.15 for every bundled species.

### Specific options for FreeSurfer preprocessing

- `--fs-license-file FILE`: Path to FreeSurfer license key file, needed by --hmc with --hmc-engine freesurfer (the default ants engine needs none); without this flag $FS_LICENSE, $FREESURFER_HOME/license.txt and $FREESURFER_HOME/.license are tried, and the run stops at once if none exists. Get it (for free) by registering at https://surfer.nmr.mgh.harvard.edu/registration.html.

### Other options

- `--version`: show program's version number and exit.
- `--verbose` (also `-v`): Increases log verbosity for each occurrence, debug level is -vvv.
- `--work-dir WORK_DIR` (also `-w`): Path where intermediate results should be stored. Default: `work` in the current directory.
- `--clean-workdir`: Clears working directory of contents. Use of this flag is not recommended when running concurrent processes of monkeybiz.
- `--resource-monitor`: Enable Nipype's resource monitoring to keep track of memory and CPU usage.
- `--write-graph`: Write workflow graph.
- `--stop-on-first-crash`: Force stopping on first crash, even if a work directory was specified.
- `--notrack`: Accepted for compatibility with PETPrep command lines; monkeybiz never sends tracking information.
- `--dry-run`: Print what would be processed (inputs and species per subject and session, settings and configuration files) and exit without writing anything.

<!-- END flag reference -->
