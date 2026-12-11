# Reading the reports

monkeybiz writes two kinds of QC report: one page per subject (`sub-<label>.html`) and
one table for the whole study (`group.tsv` and `group.html`). The group table tells you
which session to look at first; the subject report tells you what went wrong and where.
Every number in both comes from the session logs (`log/qc.json`, `log/warnings.json`,
`log/timings.json`; see [outputs.md](outputs.md#logs)), so the reports and the logs never
disagree.

The numbers quoted on this page for clean and failed sessions are typical values from
macaque data, including deliberately broken inputs (a rotated T1w header, a swapped CT,
a cropped PET), each of which is recognisable from the group table and the subject
report alone. Use them as orientation, not as limits.

## The subject report

Every participant run ends with `OUTPUT_DIR/sub-<label>.html`, also after a crash. One
report per subject, whatever the number of sessions. Its sections, top to bottom:

- **Summary.** A banner saying whether the run finished (green), finished with a report
  figure missing (yellow) or did not finish (red, with the number of crash files). Then
  the species (the subject's definition and its Latin name), the settings (the `--config`
  file or "built-in defaults", and the checksum of the effective settings), HMC,
  atlases, reference regions, CT initialisation and processing level, the exact command
  line, the software versions, the configuration files with their sha256 (the species
  definition, the config file and the effective settings file, and whether each file on
  disk has changed since the run), the command-line overrides, the T1w used and its checksum (and where the anatomy was
  reused from), the T1w age at each session's PET (with both dates), one row per PET
  series (frames, duration, HMC, PET reference with its window, CT mode, injected
  activity, T1w age at PET), with HMC off one head-motion check line per series, and
  **every warning** with the stage that raised it and the
  sessions it concerns. Messages come in three tiers (the table under
  [What counts as a warning](#what-counts-as-a-warning) lists every source):
  **warnings** (counted, and they put the group row first), **advisories** (the T1w age,
  the head drift with HMC off up to `settings.motion_check.warn_displacement_mm`, the
  reference TAC roughness, a CT skull clip that removed much of the brain mask: measured
  conditions that do not make an output wrong, listed
  in their own table and not counted) and **notes** (which T1w was chosen, anatomy
  reuse: listed apart; the note of a confound column that is n/a in every frame is kept
  in the log only, under Diagnostics). With HMC on, the Head motion correction line
  names the engine, and when PETPrep's memory policy
  forced the FreeSurfer engine into fixed-frame mode a yellow line says so (the ANTs
  engine does not follow the policy).
- **Surrogate anatomy** (only for a subject whose T1w is a surrogate). A warning banner
  (this subject has no MR image; every output rests on the donor), the donor, its study and
  raw T1w, the bridge, the transform, the scale and its factors, the ranking, the number of
  candidates accepted, the anchor CT, the target cavity volume and the pose search; the
  *Candidates* table (every donor tried, with its scores, whether it was accepted, the reason
  for a rejection and which one was chosen); the subject's CT on the donor T1w (flicker) and
  the PET reference on the surrogate T1w, one panel per series. Read it first: a chosen
  donor with a low skull Dice, a scale near the end of its range, or a runner-up that is
  nearly as good, all say how much to trust the anatomy.
- **Anatomical.** *Anatomical QC* table (the T1w orientation check first: "not
  checked" by default; with `--t1w-orientation auto` the header confirmed, corrected (CHECK, with the rotation and where each header axis really
  points) or ambiguous, with its margin against `species.orientation_check.min_margin`:
  the difference in full-domain MI between the best pose and the best pose of another
  rotation, each start's whole T1w carried into the whole template domain;
  brain volume against the species range,
  template-mask Dice with its minimum (a low value means the brain mask is misplaced or the
  normalisation failed), Jacobian extremes, where the brain extraction's head-pose
  search started ("brain extraction start": the head cap, the centroid of the top of the
  head mask, or the centre of mass, after the orientation check pose when the check
  corrected the header; for a kept head-registration start, the head registration's
  affine with no search, the point and crop being the first start's; the start point in
  the T1w world; the crop radius around the crop centre; the distance from the start to
  the search result; the full-domain similarity of the search pose, Mattes MI, lower is
  better, of the first start and of a retry that was kept, which breaks ties when the
  starts carry a masked MI; and
  "brain extraction retry": not needed, or the reasons, the starts tried with their warped
  mask volumes, scores and largest scale factors and which one was kept: a crop offset,
  or the plain header start, the start without the orientation check pose), the
  brain-extraction head-pose search
  (rotation and translation from the search start; FAIL only beyond the translation
  grid, "advisory" beyond the rotation grid),
  the scale factors of the brain extraction's quick registration against
  `species.normalisation.brain_extraction.scale_range`, its scales along the left-right,
  anterior-posterior and superior-inferior axes with its determinant and its largest
  shear, the fixed mask it ran within (the template brain dilated by
  `fixed_mask_dilation_mm`), the determinant of the unmasked head registration and of the
  masked brain registration with the template brain mask volume each implies, their
  ratio against `max_head_brain_det_ratio` ("advisory" above it, never FAIL; "skipped: a
  retry start won" when the head registration ran from another start; rows left out for
  reused or older anatomy without these values), "brain extraction: head / brain mask
  agreement (Dice)" (the first start's, the kept start's) against `min_head_brain_dice`
  (below it a counted warning, "retry" when a retry restored it), "brain extraction:
  masked MI of the kept start" (scored on every subject, with or without a retry) against
  `max_masked_mi` ("advisory" above it, never FAIL),
  the CT clip rows "brain mask: CT clip after a failed brain extraction" (cap lifted; the
  rescue's clipped volume, accepted or refused) and "brain mask: CT clip rescue not
  possible" (with the reason), the CT registration check's volume-ratio row marked "not
  checked (rescue)" in a rescue, the volume of the template
  brain mask before the refinement and the fractions the refinement and the CT clip
  removed, the CT to T1w registration check with its chosen start, GM fraction,
  segmentation method; with the expected range, and PASS or FAIL
  where there is a check; above the table an amber "Brain extraction rescued by the CT
  clip" alert when the CT clip brought an oversized template mask into the species range
  (a counted warning of the same name), and a red "Brain extraction failed" alert when the
  template brain mask carried onto the T1w is outside the template-mask plausibility range (the species volume range widened by `template_mask_margin_frac`) from
  every start tried (the alert gives the number; one when no retry ran): the brain mask, segmentation and normalisation are then not usable and
  the anatomy is not offered for `--anat-derivatives` reuse), the *Brain mask* over the
  T1w (the final mask in red, the
  template mask carried onto the T1w before the refinement in blue, and a line under it
  opening with the orientation check (in red when the header was corrected or the check
  was ambiguous), then the volumes before and after the tissue refinement and the CT
  skull clip, what
  each removed, the CT used and its date gap to the T1w, and in red a step its guard
  refused, with the reason, including a CT clip refused because the CT to T1w
  registration failed its check), the *Top of the brain* panel (a sagittal slice through the
  brain mask's centroid and a coronal slice through its highest point, cut to the two
  masks plus 10 mm, so the skull band and the scalp above the brain are in view, with the
  final mask in red and the template mask in blue: scalp or temporal muscle inside either
  contour means the template was stretched, and a correct mask stops below the skull
  band; drawn when the template mask exists), the *Brain extraction search start* (a sagittal slice of
  the bias-corrected T1w through the start point of the head-pose search, a cross at the
  start point, the circle where the crop sphere cuts the slice and the warped template
  brain mask's contour; the title gives the start mode and, when a retry was kept, its
  offset or the plain header start; for reused anatomy made before the start was recorded the run writes a panel
  that says so, and `--reports-only` skips the figure with a note), the *Tissue segmentation* (with a yellow banner when
  the template-prior fallback was used, and why), and the *Spatial normalisation* panel
  (hover to switch between the T1w in template space and the template).
- **Head motion** (per PET series, only when HMC ran; with HMC off, the default, the
  section is absent and the Summary says "Head motion correction was not applied").
  *Head motion summary*: the HMC settings, the FD threshold, the number and percentage
  of frames above it, the time above it, maximum and mean FD, and a collapsed table of
  the estimated rigid parameters of every frame (translations in mm, rotations in
  degrees, FD) read from the confounds file. Then PETPrep's before-and-after animation
  and the motion traces (translation, rotation, FD per frame, threshold dashed, frames
  above it shaded).
- **Coregistration** (per PET series). A line naming the PET reference shown in the
  panels ("PET reference: time-weighted average of the whole scan" for the default
  `twa`, "time-weighted average, 0 to 5 min" for `twa-window`, from the petref sidecar). *PET to T1w coregistration QC* table: the
  initialisation (`ct` or `search`), how far the final registration moved from its
  start, the brain-to-shell contrast, the CT skull interior Dice and volume ratio with
  the T1w brain mask (with a CT), the multi-start agreement and the search result
  (without a CT), and with `--coreg-dof affine` the scale factors of the affine
  transforms; then a *CT* table (the PET-to-CT frame-of-reference check, naming the
  image registered to the CT: the whole-scan time-weighted average). Below it,
  the *PET to anatomical visualization* (the petref on the T1w, flickering against the
  T1w, both with the T1w brain contour) and, with a CT, the *CT to T1w registration*
  flicker.
- **Atlases in PET space** (per PET series). The same PET reference line, then
  *Coverage of the atlas regions on the PET grid*: one row per atlas and reference region (regions, flagged, absent, smallest
  coverage) and every coverage warning. Then the contours of each atlas and of the
  reference regions over the PET reference. Hover over a panel to see the same contours
  over the T1w: the panel flickers between the PET (labelled "PET") and the T1w
  resampled onto the PET grid (labelled "T1w"), with the contours fixed, so a region
  that looks misplaced on the PET can be checked against the anatomy. The T1w on the
  PET grid is made once per series in the working directory (it is not a derivative);
  `--reports-only` makes it again from the written `from-petref_to-T1w` transform.
  If that resampling fails during a run, the panels show the PET only and the Summary
  has a `report` warning; under `--reports-only` the panels become placeholders with
  the error.
- **Time-activity curves** (per PET series). *Reference regions* table: T1w volume,
  minimum volume and check, PET volume, PET voxels, coverage and coverage check, and the
  TAC roughness with its check ("n/a (region failed)" when the region failed its own
  checks), with a
  red banner when a reference region is not covered by the field of view. Then the
  *Whole-brain mean per frame* (the mean inside the T1w brain mask on the PET grid, in
  kBq/mL: the values of the whole-brain TAC file
  `label-wholebrain_desc-preproc_tacs.tsv`; late frames shaded, a flagged frame in red,
  with the step check in one line below). Then one TAC
  plot per atlas: every region thin and grey, the reference regions bold and coloured,
  and a reference region that failed a check dashed and labelled "(failed check)".
  Hover over a curve to highlight it (the others dim) and read its region name and the
  value of the frame nearest the pointer in the top-right corner; the browser's tooltip
  also names the region. The figure file works on its own too (open it from the "Get
  figure file" link).
- **Diagnostics.** Crash files, the log-only notes (in `warnings.json`, not in the
  Summary), paths (output, working directory, configuration snapshot), environment (machine, threads, memory, Nipype settings), the wall time of
  every stage per session, the whole effective configuration and the effective settings.
- **Methods.** The citation boilerplate (`logs/CITATION.md`): one Methods section, an
  anatomical part and a PET part, that describes exactly the options of the run (HMC on
  or off, CT or not, the reference image, the orientation check, the reference regions)
  with every number taken from the settings and the species definition in effect. It
  has no confounds paragraph: PETPrep's describes CompCor and crown regressors that
  monkeybiz does not write (the confounds file itself is still written, see
  [outputs.md](outputs.md)).
- **Errors.** The crash files of the run, as PETPrep shows them.

Figures live in `sub-<label>/figures/`. Each run deletes the figures it will remake
before it starts, so no figure of an earlier run is shown as this run's. A figure that
cannot be drawn never stops the run: the report shows a placeholder panel with the
error, and the Summary lists it as a warning with stage `report`.

To rebuild the reports of existing outputs without running anything (after a monkeybiz
update, or after deleting `figures/`), every figure is redrawn from the outputs:

```
monkeybiz BIDS_DIR OUTPUT_DIR participant --participant-label 01 --reports-only
```

`-w WORK_DIR` is optional: it is only used to find the run's configuration snapshot
(`WORK_DIR/<run_uuid>/config.toml`); without it the copy in
`sub-<label>/log/<run_uuid>/monkeybiz.toml` is used.

The report then describes the subject's newest run (`sub-<label>/log/<run_uuid>/`),
finished or crashed.

### What counts as a warning

Every message of `warnings.json`, by the stage that raises it (and, where one stage
raises more than one kind, the start of the message). Only **warnings** are counted
(`n_warnings`), colour the group row and put it first; **advisories** are shown in the
Summary and the group table but not counted; **notes** are left out of the group table.
For the anatomical warnings, [troubleshooting.md](troubleshooting.md) says which settings
and flags to change on a rerun.

| Stage | Message | Tier |
|---|---|---|
| `inputs` | which T1w was chosen among several, a missing or empty CT file, an unknown T1w age | note |
| `anat_reuse` | the anatomy was copied from another study (`--anat-derivatives`) | note |
| `surrogate_anatomy` | "anatomy is a surrogate from donor ... (scale ..., ... bridge, ...)": the subject has no MR image (every session of the subject); "a saved surrogate T1w ... is ignored": the subject has a raw T1w now; "no surrogate T1w: none of the n candidate(s) was accepted ..." or "no surrogate T1w: no donor in the pool (...)": the subject was skipped | warning |
| `confounds` | a signal column (`global_signal`, `csf`, `white_matter`, `csf_wm`) is n/a in every frame | note, log only: `warnings.json` and Diagnostics, not the Summary |
| `t1w_age` | the T1w predates the PET by more than `species.t1w_max_age_years` (5 years) | advisory |
| `motion_check` | "Head drift measured with HMC off": above `settings.motion_check.max_displacement_mm` (1.2 mm) or `max_rotation_deg` (2 degrees), up to `warn_displacement_mm` (2 mm) | advisory |
| `motion_check` | "Large head drift measured with HMC off": above `settings.motion_check.warn_displacement_mm` (2 mm) | warning |
| `tacs` | "reference TAC roughness ...": above `settings.late_frames.max_roughness` (0.1) | advisory |
| `brainmask` | "The CT skull clip removed ...": the clip removed more than `settings.brain_mask_refinement.advisory_removed_frac` (0.05) of the brain mask (the clip is applied; the mask before it was displaced or oversized, or the CT registration is off) | advisory |
| `brainmask` | a brain-mask refinement step (tissue refinement, CT clip) refused by its guard: the step's input mask was kept; a CT clip without a cranial cavity (the opening `species.brain_mask_refinement.cavity_opening_mm` found none: the closed interior was used); a CT cranial cavity above `species.brain_mask_refinement.max_interior_ratio` times the species maximum brain volume (open: the clip trimmed little); the check of the anatomical CT to T1w registration failed (Dice or volume ratio of the CT skull interior with the mask), which refuses the clip | warning |
| `orientation` | (only with `--t1w-orientation auto`) "The T1w header orientation was corrected": the T1w matched the template only after an axis rotation, which was applied to a working copy of its header (every output uses it; the raw file is unchanged); "The T1w orientation check was ambiguous" (margin below `species.orientation_check.min_margin`, 0.03: the header was kept); the check failed (no registration result) | warning |
| `tacs` | the PET sidecar lacks `InjectionStart` (the late window is measured from `TimeZero`) | warning |
| `refmasks` | a reference region below its minimum volume, or empty | warning |
| `frame_anomaly` | a possibly truncated or corrupt late frame | warning |
| `coverage` | a region below the coverage rule on the PET grid | warning |
| `brain_extraction` | "The antsAI head-pose search of the brain extraction ended beyond its rotation grid" (the local optimisation turned the head further than the search grid; the brain mask and the template-mask Dice judge the result); "The head and brain registrations of the brain extraction disagree" (the unmasked head registration's determinant over the masked brain registration's above `species.normalisation.brain_extraction.max_head_brain_det_ratio`; check the *Top of the brain* panel) | advisory |
| `brain_extraction` | "Brain extraction failed": the warped template brain mask is outside `species.brain_volume_ml_range` widened by `species.normalisation.brain_extraction.template_mask_margin_frac` after every start of the head-pose search (refuses `--anat-derivatives` reuse); the search ended on its translation boundary; a quick-registration scale factor outside `species.normalisation.brain_extraction.scale_range` | warning |
| `brain_extraction`, `normalisation`, `segmentation` | anatomical QC outside its range, the template-prior fallback | warning |
| `coregistration`, `ct` | a coregistration QC failure, no CT check available, the PET-to-CT frame-of-reference check | warning |
| `metadata`, `petref`, `hmc` | a PET sidecar problem, a PET reference or HMC problem | warning |
| `anat_reuse_version`, `anat_reuse_qc`, `species_layer` | reused anatomy of another version, without its QC, or of another species definition | warning |
| `report` | a report figure could not be drawn | warning |

## The group table

```
monkeybiz BIDS_DIR OUTPUT_DIR group
```

reads the subject outputs already in `OUTPUT_DIR` (finished, crashed or partial) and
writes `group.tsv` and `group.html`: one row per subject, session and PET series. It
takes under a second; run it again whenever subjects are added. The table lists only
subjects with outputs (a `sub-<label>` folder in `OUTPUT_DIR`): a subject whose job never
ran, or failed before writing anything, is invisible, so check the row count against
the subjects you submitted.

Rows with a crash or a warning come first (advisories and notes do not count), the
rows with more warnings before those with fewer. Within that order rows are sorted by an
outlier score: for
each numeric column, the robust z-score of the row (distance from the median in units of
the median absolute deviation, MAD), and the largest of these across the columns.
`outlier_on` names the column that gives the score. The `outlier` badge (and the
`outlier` column) needs a score above 3.5 on a column with at least five values; each
column's MAD is floored at a difference too small to matter
(`monkeybiz/data/group_outliers.json`, marked VERIFY), so a small study whose values agree closely does not badge its normal
differences. In `group.html` click a column heading to sort, and follow the link at the
end of a row to the subject report. Orange badges mark a value outside the range the
pipeline checks (CT header residual above the tolerance, CT/brain volume ratio outside
the species range, coreg contrast below `coreg_contrast_min`, a reference region below
coverage, a T1w older than the species limit, a head drift or a reference TAC roughness
above its limit, a frame flagged by the frame-anomaly check).

| `group.tsv` column | Meaning |
|---|---|
| `subject`, `session`, `series` | The row. |
| `crashed` | A stage of this session crashed (a crash of a report figure alone does not count). |
| `n_warnings` | Warnings of the session (notes and advisories not counted). Only warnings colour the row and put it in the "surface first" tier; rows are sorted by this count within the tier. |
| `n_advisories` | Advisories: measured conditions that do not make an output wrong and that a user may accept for a whole cohort (the T1w age, the head drift with HMC off up to `settings.motion_check.warn_displacement_mm`, the reference TAC roughness). A larger drift is a counted warning. |
| `warnings` | The warnings and advisories, each as `stage: message`, separated by `; ` (n/a when none; notes are left out). In `group.html` the warnings cell expands to the same list, advisories marked "(advisory)". |
| `fd_mean_mm`, `fd_max_mm` | Mean and maximum framewise displacement. Zero with HMC off. |
| `frac_time_above_fd_threshold` | Fraction of the acquisition time spent above the FD threshold of the settings (`fd_threshold_mm`). |
| `coreg_dice_ct_skull_interior` | Dice of the CT skull interior (carried to the T1w) with the T1w brain mask; n/a without a CT. Typical for correct sessions: 0.875 to 0.94. Warning below 0.8. |
| `coreg_centroid_displacement_mm` | How far the final PET to T1w registration moved the brain from its start (CT chain or search). Typical for correct sessions: 0.8 to 2.4 mm with a CT. |
| `coreg_contrast_ratio` | Mean PET inside the T1w brain mask over the mean in the shell around it, under the final transform. Catches a registration that missed the brain, not a 1 to 2 cm error. |
| `ct_mode_used` | `identity` (the PET and CT headers share a frame of reference, confirmed), `register` (they did not, the registered PET-to-CT transform was used) or n/a (no CT). |
| `ct_header_residual_mm`, `ct_header_residual_deg` | How far the PET-to-CT check moved the PET from its header position. Tolerance 2 mm and 2 degrees by default. |
| `ct_skull_to_t1w_brain_ratio` | CT skull-interior volume over T1w brain-mask volume. Species range 0.8 to 1.1. |
| `normalisation_dice_template_mask` | Dice of the template brain mask carried to the T1w with the T1w brain mask. Warning below 0.9 (`species.normalisation.min_template_mask_dice`). |
| `brain_mask_removed_frac` | Fraction of the template brain mask (as the brain extraction carried it onto the T1w) that the brain-mask refinement removed (tissue refinement and CT clip together). A few percent (about 0.05) is the template's CSF margin; about 0.1 or more points at a mask that bulged into the scalp. |
| `jacobian_min`, `jacobian_max` | Extremes of the SyN Jacobian determinant in the brain. |
| `gm_fraction`, `segmentation_method` | GM fraction of the brain and `atropos` or `template-prior`. |
| `n_regions_below_coverage` | Atlas regions below the coverage rule (reference regions are counted in `ref_regions_below_coverage`, not here). |
| `ref_regions_below_coverage` | The reference regions among them, by name, or `none`. |
| `t1w_age_years` | Years from the T1w acquisition to the PET's (`acq_time` of the `*_scans.tsv` files); badged above `species.t1w_max_age_years` (5). |
| `motion_check_max_mm`, `motion_check_max_deg` | With HMC off: the head drift, the largest displacement of any brain voxel from the PET reference and the largest rotation; badged above `settings.motion_check.max_displacement_mm` (1.2 mm) or `max_rotation_deg` (2 degrees), with its own badge above `settings.motion_check.warn_displacement_mm` (2 mm), where the drift is a counted warning. n/a with HMC on (FD is then in the FD columns). |
| `frame_anomaly_frames` | Late frames whose whole-brain mean is off the value their neighbouring late frames predict by more than `settings.late_frames.max_step_frac` (25 %), or `none`; badged when any. |
| `species` | The subject's species definition (for example `cynomolgus`; from `participants.tsv` under `--species auto`). |
| `settings_sha256` | The first 12 hex digits of the checksum of the run's effective settings (`logs/settings-<sha>.json`): rows processed with the same settings share it, rows of a study run with another `--config` file or other flags differ. |
| `ref_tac_roughness_max` | The largest reference TAC roughness (RMS of the second differences over the mean, frames after 1800 s from `InjectionStart`) of the regions that passed their volume and coverage checks; badged above `settings.late_frames.max_roughness` (0.1; an advisory, not counted); "n/a (region failed)" in the HTML (n/a in the TSV) when only failed regions have a value. |
| `outlier_score`, `outlier_on`, `outlier` | See above. |
| `notes` | Notes about the row (for example a session without a log). |
| `report` | The subject report. |

## Triage checklist

Start from the group table, then open the subject report of every row with a crash, a
warning or an outlier badge. For each problem below: where it shows, what it looks like,
and what to do.

### The run crashed

- **Group table:** `crashed` is true; the row is at the top with a red badge.
- **Report:** red banner at the top of the Summary. The crash files are listed under
  Diagnostics and Errors, with the node that failed and the Python traceback; a stage
  that crashed has no key in `qc.json` and its QC tables say "did not finish".
- **Do:** read the crash file. After fixing the cause, rerun the same command with the
  same working directory (`-w`): finished stages are reused.

### Registration failed

A mis-registered PET gives wrong TACs for every region. There are two registrations to
check: the PET to T1w coregistration and the T1w to template normalisation (which places
the atlases).

- **Group table:** for the coregistration, a low `coreg_dice_ct_skull_interior`
  (below 0.8; a 90 degree failure gave 0.071), a large
  `coreg_centroid_displacement_mm`, a `coreg_contrast_ratio` with an orange badge. For
  the normalisation, `normalisation_dice_template_mask` below 0.9 (the same failure gave
  0.736; wholly wrong brain masks score about 0.86, correct runs typically 0.93 to
  0.97). Usually several warnings.
- **Report:** Summary warnings from the stages `coregistration`, `brain_extraction` or
  `normalisation`; FAIL in the Coregistration QC table or the Anatomical QC table. Then
  look at the *PET to anatomical visualization*: the PET head must sit on the T1w head,
  with the brain inside the T1w brain contour in both views. For the anatomy, check the
  *Brain mask* panel (the mask on the brain, not on the orbits or the neck) and the
  *Spatial normalisation* panel (the template contour on the subject's brain).
- **Do, for the anatomy:** if the T1w header is wildly off (a 90 degree rotation
  defeats the head-pose search; the symptoms are a brain mask of a few mL or far above
  the species range and a template-mask Dice warning), rerun with
  `--t1w-orientation auto` (the header is trusted by default): the orientation check
  corrects it and says so (see "The T1w orientation was corrected" below); when it is
  ambiguous, fix the header and rerun. A 20 degree offset is handled by the head-pose
  search. A "Brain extraction failed" warning means the template
  brain mask never landed on the brain, from the head-cap start or any retry: look at
  the *Brain extraction search start* panel (a start on the face or the back of the
  head points at a mislabelled header) and rerun with `--t1w-orientation auto`; when
  that run already used it, look at the orientation decision in the Anatomical QC table
  and correct the T1w header by hand if the decision is ambiguous or failed or the pose
  is wrong.
  A head-pose search that ended beyond its rotation grid is an advisory, not a warning:
  the local optimisation continues past the grid, and the brain mask and the
  template-mask Dice judge the result; a search beyond its translation grid is a
  warning (and triggers the retry), as is a quick registration that scales the template
  outside `species.normalisation.brain_extraction.scale_range` (a start out of that
  range is kept only when every start is).
- **Do, for a CT to T1w failure** (a low Dice in `ct_registration_check` or the
  Coregistration QC table, with a T1w and CT that look right): the head pose may differ
  between the scanners by tens of degrees, and from the translation start (the default)
  the registration stops short. Rerun with `--ct-starts rotated` (about 5 to 15 minutes
  more per CT): it also starts from rotated copies
  (`settings.ct.t1w_start_rotations_deg`, -60 to 60 degrees about the left-right axis by
  default). `start` in the check lists the final MI and the skull-interior Dice of every
  start (a start counts only with a Dice of at least
  `species.ct_morphology.min_skull_brain_dice`). If none reaches it, add starts (for
  example about another axis) in a `--config` file and rerun.
- **Do, for a PET to T1w failure when the anatomy looks right:** first check the CT.
  Look at the CT table (mode used, header residual, assertion) and the CT to T1w
  flicker: a `register` mode with a large residual, or a CT skull that does not fit the
  T1w, points at a wrong or swapped CT file (see "Swapped CT" below). Then rerun the
  subject with `--no-ct-init` into another output folder and compare: the initial to
  final difference in the Coregistration QC table, and the PET-on-T1w panel. If the
  no-CT registration lands on the brain and the CT one does not, the CT chain is at
  fault; if both fail, look at the PET reference (a very low brain uptake, or a
  cropped field of view) and at the petref strategy (`--petref`, `--twa-window`).

### Segmentation fell back to the template priors

- **Group table:** `segmentation_method` is `template-prior`; `gm_fraction` is that of
  the template priors.
- **Report:** a yellow *Template-prior fallback* banner in the Anatomical section, above
  the tissue segmentation panel, with the reason (usually an Atropos GM fraction outside
  the species `gm_fraction_range`, or Atropos failing), and a `segmentation` warning in
  the Summary.
- **Do:** the fallback is safe (the warped template priors are a reasonable
  segmentation), but it changes `wholegm`, `semiovale` and the `tissue` atlas. Look at the
  tissue panel: if Atropos was right and the range too tight for your animals, widen
  `gm_fraction_range` in a copy of the species definition (`--species-file`), or rerun
  with `--force-atropos`
  (Atropos kept whatever its GM fraction; the warning stays). A T1w with 1 mm voxels
  along one axis can give a GM fraction above 0.7, close to the bundled ceiling of 0.75
  (VERIFY).

### The T1w orientation was corrected

Only with `--t1w-orientation auto` (by default the header is trusted).

- **Report:** an `orientation` warning in the Summary ("The T1w header orientation was
  corrected: ... matches the template only after a rotation of ..."), the first line
  under the Brain mask panel in red, CHECK in the first row of the Anatomical QC table.
- **What happened:** the header's anatomical labels were wrong (typically a subject
  position entered at the scanner that does not match the animal: header +z anterior,
  +y inferior for a sphinx-like animal in a scanner told "head first supine"). monkeybiz
  rotated the header of a working copy by the rotation R named in the warning and used
  that copy everywhere; the outputs are correct and `desc-preproc_T1w` carries the
  corrected header.
- **Do:** check the Brain mask panel (the brain upright, the mask on it). Then fix the
  source, so that other software reads the image correctly too: set qform and sform of
  the raw T1w to R @ affine (and record it in the dataset's CHANGES), or reconvert with
  the right subject position, and ask the imaging site to enter the real position.
- **Ambiguous** ("The T1w orientation check was ambiguous"): the two best poses (of
  different rotations, ranked by their full-domain MI, the whole T1w carried into the
  whole template domain) were within `species.orientation_check.min_margin`; the header
  was kept. If the brain mask
  and the normalisation are right, nothing is wrong. If they are not, look at the T1w in
  a viewer in world coordinates (is the vault up, the face anterior?) and fix the header.

### The brain mask was refined, or a refinement step refused

- **Group table:** `brain_mask_removed_frac` well above the other sessions' (a few percent is
  the template's CSF margin); an advisory "The CT skull clip removed ..." of stage
  `brainmask`, or a `brainmask` warning that a step was not used.
- **Report:** the Brain mask panel shows the final mask in red over the template mask in
  blue; the line under it gives the volumes and what each step removed, and names a
  refused step in red with the reason.
- **Do:** an advisory means the clip removed more than
  `settings.brain_mask_refinement.advisory_removed_frac` of the tissue-refined mask. Either
  the brain-extraction registration put that much of the mask outside the skull (a
  dorsal bulge into the scalp: the clip removes some 0.06 of the mask; a displaced
  template mask: nearer 0.2, where the clip pulls a wrong mask back inside the skull
  and the final volume can look plausible, so check the Spatial normalisation panel too)
  and the clip fixed it, or the CT to T1w registration is off and the clip cut brain. Tell
  them apart by eye: the red contour must still follow the brain at the vertex; and
  `ct_registration_check` in `brainmask_qc.json` (`qc.json`) gives the Dice and volume
  ratio of the CT skull interior with the mask (a `brainmask` warning when they fail),
  which exists also in an `--anat-only` run.
- A refused step left its input mask in place. A refused tissue refinement (removing or
  adding more than `species.brain_mask_refinement.max_change_frac`) usually means an
  unusual T1w contrast. A refused CT clip means the CT to T1w registration failed its
  check (the reason says so; see `ct_registration_check`, and with a PET stage the CT to
  T1w panel), or that it would have removed too much: a registration that is off, the CT
  of another animal, or an interior that is too small (bone missing
  from the vault: lower `settings.ct.bone_threshold_hu`; the registration's own skull
  interior already falls back to `settings.ct.bone_threshold_fallback_hu`, recorded as
  `skull_interior` in the start record of `ct_registration_check`). The opposite, an
  interior that leaks, never refuses the clip: the clip then removes little and passes; a
  `brainmask` warning says so when the interior of the clip (the cranial cavity) is above
  `species.brain_mask_refinement.max_interior_ratio` times the species maximum brain
  volume (the opening `species.brain_mask_refinement.cavity_opening_mm` did not separate
  the cavity from the neck canal), or when the opening found no cavity at all (the clip
  then used the closed interior, open at the skull base).
- The clip uses the cranial cavity: the closed CT skull interior is open at the skull
  base, and an opening of `species.brain_mask_refinement.cavity_opening_mm` separates the
  cavity from the neck canal, its core regrown inside the interior by a path length of
  `species.brain_mask_refinement.cavity_regrowth_mm` (by default twice the radius, so a narrow
  frontal pole is kept; the brain-mask line under the panel gives both volumes, the
  regrowth and the mL the clip removed). What it still does not police: the orbits, where the bone is
  thin or absent on a low-dose CT, and any region where the CT to T1w registration is off
  by more than `species.brain_mask_refinement.ct_tolerance_mm`. Check the front and the
  bottom of the brain in the Brain mask panel. Compare `desc-brain_mask` with
  `desc-template_mask` when in doubt.
- A crash under `brain_extraction_wf.ct_t1w_wf` (the anatomical CT registration, or a CT
  whose data cannot be read) stops the subject's whole anatomy, and so every session:
  remove that CT, or set `ct.available` false in a `--config` file, and run again.

### Low coverage

- **Group table:** `n_regions_below_coverage` above zero; a named region in
  `ref_regions_below_coverage` (orange badge) is the serious case, because a reference
  region is the denominator of every outcome.
- **Report:** *Atlases in PET space*, the coverage table and the list of coverage
  warnings name every flagged region with its coverage fraction and PET voxel count. In
  *Time-activity curves*, the *Reference regions* table shows FAIL in the coverage check
  column and a red banner says the TAC should not be used; the TAC plot draws that
  region dashed.
- **Do:** check the atlas contours on the PET: is the region outside the field of view
  (see "Cropped field of view") or just small? Flagged regions stay in the TAC tables;
  leave them out of the analysis, or choose another reference region. A reference region
  below its minimum volume (`min_volume_mm3` of its definition) gets the same treatment: a `refmasks` warning, FAIL in the Reference regions table, a dashed
  curve, and a `Warnings` entry in its TAC sidecar.

### High motion

- **Group table:** `fd_mean_mm`, `fd_max_mm` and `frac_time_above_fd_threshold`.
- **Report:** *Head motion* section (with `--hmc`): the summary table (frames and time
  above the FD threshold), the per-frame parameters and the motion traces, with frames
  above the threshold shaded.
- **Important:** HMC is off by default, and with HMC off motion is not corrected:
  every FD column is zero and the report has no Head motion section. A zero FD with HMC
  off says nothing about the animal. What does, with HMC off, is the **head drift**:
  `motion_check_max_mm` and `motion_check_max_deg` in the group table, one line in the
  report Summary and an advisory (stage `motion_check`) above the limits. It registers
  four frames spread over the scan to the PET reference without resampling anything.
  Its numbers include registration noise between the reference and a single late
  frame (a few tenths of a millimetre and of a degree with no motion at all). The `motion_outlierNN` columns of the confounds file are not a
  motion measure either, even with HMC off: they also flag frames by standardised DVARS,
  which in PET follows the tracer kinetics (a third of the frames can be flagged with HMC
  off). Use `fd_above_threshold` (and FD) as the motion flag. If you suspect
  motion (a restless animal, a TAC with a sudden step, a blurred PET reference), rerun
  that subject with `--hmc`. For an anaesthetised, head-fixed animal FD with HMC on
  typically stays below the 0.5 mm threshold in every frame.

### Old T1w (the MR image predates the PET by years)

- **Group table:** `t1w_age_years` (badged above `species.t1w_max_age_years`, 5 years).
- **Report:** Summary, Anatomy list ("T1w age at PET", with both dates) and the PET
  series table; an advisory of stage `t1w_age` (listed with the warnings, not counted).
- **What it means:** the head and brain may have changed since the MR image: growth in
  a young animal (a smaller brain and skull in the T1w), atrophy in an old one. A rigid
  PET to T1w registration cannot absorb a size change, so the atlas regions sit slightly
  off at the edges. Check the PET-on-T1w panel. The T1w used is the one closest in time
  to the PET (the choice is a note in the Summary when there were several).
- **What to do:** check the PET-on-T1w panel and the coregistration QC; where animals are
  imaged once by MR and scanned by PET for years, most sessions carry this advisory, and
  it alone is not a failure. `--coreg-dof affine` exists but is experimental: it can
  stretch one axis beyond the anisotropy limit and lower the CT Dice, so compare it with
  the rigid result.

### Affine scale factors (`--coreg-dof affine`)

- **Report:** Coregistration table, "affine PET to T1w: scale factors" (and "affine CT
  to T1w" with a CT): the singular values of the linear part, checked against
  `settings.coreg.affine_scale_range` ([0.9, 1.1]) and `coreg.affine_max_anisotropy`
  (1.03); a warning when outside.
- **What it means:** 1.05 means the PET head is mapped 5 % larger into the T1w (the
  T1w head is the larger); a T1w taken before growth gives factors below 1. A factor
  outside the range, or three factors far apart, is more likely a failed registration
  than growth: check the
  PET-on-T1w panel, and fall back to the rigid default if it looks worse. The scale is
  measured on a fixed mask that takes in the head outline
  (`coreg.affine_mask_dilation_mm`, 10 mm).

### Head drift with HMC off

- **Group table:** `motion_check_max_mm` (largest brain-voxel displacement) and
  `motion_check_max_deg`.
- **Report:** one Summary line per series (green within the limits, yellow above, red
  above `settings.motion_check.warn_displacement_mm`), naming the checked frames; a
  message of stage `motion_check` that says how far and when the brain is displaced, and
  whether it rises over the scan or steps between two frames. Up to
  `warn_displacement_mm` (2 mm, VERIFY) it is an advisory: listed with the warnings, not
  counted. Above it ("Large head drift ...") it is a counted warning: the group row is
  flagged and sorts first.
- **What it means:** above one PET voxel (1.2 mm) late frames are blurred against the
  atlas regions; the outputs are written as usual. Part of the number may be the contrast
  difference between the reference (with `twa-window`, an early one) and a late frame. A
  drift that rises steadily over the scan is the typical pattern of a head slowly
  settling.
- **What to do:** if small regions matter, rerun the subject with `--hmc` and compare
  their TACs; above the warning threshold do that before modelling small regions. A step between two frames (the animal moved once) matters more than a
  slow drift.

### Truncated or corrupt frame

- **Group table:** `frame_anomaly_frames`.
- **Report:** a warning of stage `frame_anomaly`: "possible truncated or corrupt
  frame(s) N (X percent)", and the frame in red in the "Whole-brain mean per frame"
  figure of the Time-activity section.
- **What it means:** the whole-brain mean of a late frame is more than 25 % off the
  value its neighbouring late frames predict (a straight line in log space fitted over
  up to two frames on each side, the frame left out, so long frames and gaps in the
  schedule are allowed for, and a bad frame does not make its neighbours look bad), where the
  kinetics change slowly: a frame cut short while `FrameDuration` gives its full length,
  a corrupt reconstruction, or a frame of another scan. A truncated last frame is
  typically tens of percent below its prediction.
- **What to do:** check `FrameDuration` and the reconstruction log of that frame; the
  frame also makes the reference TACs rough (below). If the frame is wrong, drop it
  (PETFit's frame selection) rather than using its values.

### Late rise of the whole-brain activity

monkeybiz does not check whether the late whole-brain mean rises: after a bolus infusion
(`ModeOfAdministration: bolus-infusion`) a rising late activity is expected. The late
whole-brain curve is in the "Whole-brain mean per frame" figure and in
`label-wholebrain_desc-preproc_tacs.tsv`, to be judged by eye against the injection
protocol.

### Rough reference TAC

- **Group table:** `ref_tac_roughness_max` (badged above
  `settings.late_frames.max_roughness`; a region that failed its volume or coverage
  check is left out, and the cell reads "n/a (region failed)" when no other region has a
  value). An advisory: it does not count as a warning or flag the row.
- **Report:** Reference regions table, "TAC roughness" column with "pass" or "above the
  limit (advisory)" ("n/a (region failed)" for a region that failed its volume or
  coverage check, which is already marked in the same row); an advisory of stage `tacs`
  and an entry in the TAC sidecar `Warnings`.
- **What it means:** the reference TAC jumps from frame to frame after 30 min (the RMS
  of its second differences is more than 10 % of its mean). The advisory names the frames
  of the largest second difference and its share of the sum of squares. Above
  `late_frames.roughness_single_frame_share` (80 %) the advisory is one sentence: a
  single-frame jump (for example a truncated last frame: check the frame-anomaly
  warning), not a noisy region. A region that already failed its volume or coverage
  check gets no roughness advisory (its TAC is already marked unusable; the value is in
  its sidecar). Otherwise, spread over many frames it is too few PET
  voxels (compare the region's PET voxels and coverage in the same table), or motion.
- **Why only an advisory:** a rough reference TAC can be smoothed before modelling, and
  with blood data a reference region is often not used at all, so it does not make an
  output wrong. If the reference-tissue model is the analysis, smooth the reference TAC,
  prefer another region, or drop the bad frame.

### No CT for the session

- **Group table:** `ct_mode_used`, `coreg_dice_ct_skull_interior`, the CT residual and
  the CT/brain ratio are n/a; one warning more than usual.
- **Report:** the Summary lists "coregistration: no CT check available; verify the
  PET-on-T1w panel". The Coregistration QC table shows `initialisation` `search`, the
  antsAI search result and the multi-start agreement (FAIL when the registration
  restarted 6 mm and 6 degrees away ends elsewhere), and says that no CT was used.
- **Do:** look at the *PET to anatomical visualization* for every such session: without
  a CT nothing checks the registration independently. The contrast and the multi-start
  agreement catch a registration that missed the brain or is unstable, not one that is
  1 to 2 cm off. When the no-CT search lands on the brain it usually agrees with the CT
  path within a fraction of a millimetre. The same applies to runs with `--no-ct-init`.

### Swapped CT (the CT of another animal or session)

- **Group table:** `ct_mode_used` is `register`, a large `ct_header_residual_mm` and
  `_deg` (for example 12 mm and 6 degrees, against under 2 mm on correct sessions), a
  `ct_skull_to_t1w_brain_ratio` outside 0.8 to 1.1, both with
  orange badges, and a lower `coreg_dice_ct_skull_interior`.
- **Report:** Summary warnings saying that the PET and CT do not share a frame of
  reference "or the CT is not this session's: check for a swapped file", and that the
  CT skull interior is too large or small for the T1w brain ("the CT may belong to
  another animal"). The CT table shows the frame-of-reference assertion FAIL; the
  Coregistration QC table shows the volume ratio FAIL.
- **Do:** check which CT file the session has (the dry run lists it). The final PET to
  T1w registration can still recover from the bad start, but do not rely on it: fix the
  file and rerun. A swap between two animals of similar size shows only the residual and
  a lower Dice.

### Surrogate anatomy

The procedure that leads here is in [surrogate.md](surrogate.md).

- **Group table:** the `surrogate` column names the donor, its study and the scale (n/a for a
  subject with an MR image); one warning more than usual from stage `surrogate_anatomy`. A
  subject that was skipped has a log with the warning and no row of PET outputs.
- **Report:** the Surrogate anatomy section at the top, and the counted warning in the
  Summary. The Anatomy line of the Summary names the donor.
- **Do:** open the candidate table. Check that the chosen donor's skull Dice is not near its
  limit and that its scale is plausible; a table where every donor has a low skull Dice
  points at the head pose (rerun with `--ct-starts rotated`), one where every donor was
  rejected for its scale suggests a CT of another animal (see Swapped CT). Check the CT panel: the donor
  brain contour should sit inside the CT skull everywhere. Remember that the shape is the
  donor's: report regional volumes of such subjects as approximate, and keep them apart from
  subjects with an MR image when pooling.

### Cropped field of view

- **Group table:** many `n_regions_below_coverage` (for example every cerebellar region
  when the PET is cut above the cerebellum), usually a reference region in
  `ref_regions_below_coverage` (`cerebellum`), many warnings.
- **Report:** the coverage table in *Atlases in PET space* lists the regions outside the
  field of view (absent regions have no TAC column); the atlas contours show where the
  PET ends; the *Reference regions* table has FAIL and the red banner.
- **Do:** do not use the flagged regions or reference region; the cerebellar TAC from
  a few voxels left at the edge can be off by more than 100 %. Note that a region can lose a large
  part of its volume and still pass the atlas rule (whole GM at 58 % coverage passes the
  0.5 atlas rule, with a TAC that can be some 20 % off; as a reference region it fails
  the stricter 0.7 rule).

## Limitations to keep in mind

- **Several defaults are marked VERIFY** in the settings schema and the species
  definitions: the
  semiovale recipe (erode 1.2 mm, components of at least 20 mm3, minimum volume 50 mm3), the GM fraction
  ceiling (0.75), the reference-region coverage rule (0.7 and 20 PET voxels), the
  species brain volume range and head radius, the N4 fitting distance, the coreg contrast
  minimum (1.03 with the whole-scan reference; an early-window reference allows a
  stricter value), the multi-start limits and the group outlier floors. They were tuned
  on macaque data; check them for your tracer and scanner.
- **The semiovale is small with the 1.2 mm erosion.** In a cynomolgus brain it is
  typically some 50 to 200 mm3 (a few dozen voxels on a 1.2 mm PET grid; several times
  larger at a 0.5 mm erosion). It can sit just above the reference rules (50 mm3, 20 PET
  voxels, coverage 0.7), so run-to-run variation can flag it. A small reference
  region gives a rougher TAC (an advisory); change the erosion
  (`species.reference_regions.semiovale.erode_mm`, for example in the config file's
  `species` group) for a larger region, or use the low-spill white matter region
  (`lowspillwm`), several times larger at a similar spill-in.
- **`lowspillwm` depends on the PET resolution.** Its spill-in estimate smooths the
  grey-matter mask by a Gaussian of `--lowspillwm-fwhm` (3 mm by default, VERIFY), and
  keeps white matter whose estimate is at most `--lowspillwm-spill-threshold` (0.15).
  A larger FWHM or a lower threshold gives a purer, smaller region. Set the FWHM to your
  scanner's measured resolution for the reconstruction used.
- **The contrast check is a gross-failure check only.** It flags a registration that
  missed the brain, not one that is 1 to 2 cm off.
- **Sessions without a CT carry a warning** by design: nothing checks their
  coregistration independently, so look at the PET-on-T1w panel.
- **Runs are not bitwise reproducible.** The rigid registrations are single-threaded
  and reproducible, but N4, SyN, Atropos and resampling are multi-threaded, and their
  results change slightly between runs even at the same `--omp-nthreads` (brain-mask
  volumes typically differ by well under 0.1 % and reference-region volumes by under
  1 %). See
  [deviations-from-petprep.md](deviations-from-petprep.md), "Reproducibility".
