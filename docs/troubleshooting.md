# Troubleshooting: what to change on a rerun

This page starts from what the report or the group table says when an anatomical step did
not work, and lists the settings and flags to change on a rerun, in the order to try
them. It assumes you have read the subject report ([reports.md](reports.md) explains every
panel and warning). The reference for each setting is in [usage.md](usage.md); this page
says when to reach for it.

Every section has the same parts: the symptom as the report words it; what the pipeline
did by default and why; what to try, in order, with the default and the direction to
move; how to see in the report whether it worked; and what not to do.

**How keys and flags are named here.** A processing setting is written
`settings.<group>.<key>` (for example `settings.ct.bone_threshold_hu`): it goes in the
`--config` file as `{"ct": {"bone_threshold_hu": 300}}`. A value of the species
definition is written `species.<path>` (for example
`species.ct_morphology.min_skull_brain_dice`): it goes in the same file under a top-level
`species` group, as `{"species": {"ct_morphology": {"min_skull_brain_dice": 0.75}}}` (see
[Species values in the config file](usage.md#species-values-in-the-config-file)). A flag
is written with its dashes (`--ct-starts`). A test checks that every backticked dotted
name with these prefixes, and every backticked flag, exists, so keep the prefixes when
you edit this page. Inside a sentence that has already given a full path, a single key
such as `head_cap_depth_mm` is shorthand for its neighbour in that path; the test does
not check those, nor the default values quoted.

Numbers quoted below are typical of cynomolgus macaques on a small-animal PET/CT; treat
them as orders of magnitude for your own data.

Contents:

1. [The CT to T1w registration check fails](#1-the-ct-to-t1w-registration-check-fails)
2. [The CT skull interior is implausibly small](#2-the-ct-skull-interior-is-implausibly-small)
3. [An anatomy-only subject with a CT](#3-an-anatomy-only-subject-with-a-ct)
4. [The CT clip removed too much, or was refused](#4-the-ct-clip-removed-too-much-or-was-refused)
5. [The brain mask is misplaced, or the brain extraction failed](#5-the-brain-mask-is-misplaced-or-the-brain-extraction-failed)
6. [The header labels the anatomy wrongly](#6-the-header-labels-the-anatomy-wrongly)
7. [The grey-matter check refused the segmentation](#7-the-grey-matter-check-refused-the-segmentation)
8. [A brain volume or scale warning on an animal that is fine](#8-a-brain-volume-or-scale-warning-on-an-animal-that-is-fine)
9. [Surrogate: no donor accepted, a wrong donor, or a failing bridge](#9-surrogate-no-donor-accepted-a-wrong-donor-or-a-failing-bridge)
10. [How to rerun one subject with a changed setting](#10-how-to-rerun-one-subject-with-a-changed-setting)

## 1. The CT to T1w registration check fails

**Symptom.** A warning that "The CT skull interior carried onto the T1w overlaps the T1w
brain mask with Dice 0.6xx (minimum 0.8): the CT to T1w registration failed, or the CT is
not this animal's", often with the `brainmask` warning "The CT skull clip of the brain
mask was not used (CT to T1w registration check failed (...))". In the group table a low
`coreg_dice_ct_skull_interior`. In the Anatomical QC table the row "brain mask: CT to
T1w registration, Dice of the CT skull interior with the tissue-refined mask" is FAIL
(the row "... CT skull interior / mask volume" may be FAIL too), and the row "brain
mask: CT to T1w registration start" reads "the translation start only (MI ..., Dice ...;
--ct-starts rotated adds rotated starts)".

**What the pipeline did.** By default the CT is registered to the T1w once, from the
translation that puts the CT skull interior's centroid on the T1w brain mask's centroid.
The check then compares the CT skull interior, carried onto the T1w, with the T1w brain
mask: their Dice must reach `species.ct_morphology.min_skull_brain_dice` (0.8) and their
volume ratio must lie in `species.ct_morphology.skull_to_brain_volume_ratio` ([0.8,
1.1]). When the check fails, the brain mask is not clipped to the CT (the unclipped mask
is kept), the anatomical CT to T1w transform's sidecar records `RegistrationCheck` with
`Passed: false` and `ClipApplied: false`, and a surrogate donor pool does not use that
transform as a CT to CT bridge.

The check compares the CT interior with the tissue-refined brain mask, so a misplaced
brain mask fails it as well, and then the transform's sidecar says `Passed: false` for a
correct registration: look at the template-mask Dice and section 5 before blaming the
CT.

The usual cause is the head pose: an anaesthetised animal can lie tens of degrees
differently on the PET/CT bed and in the MR scanner, and from a translation alone the
registration stops short. This is common when the CTs come from the PET/CT bed and the
MR images from another scanner: a pose difference of some 45 degrees can stop more than
30 degrees short.

**What to try, in order.**

1. `--ct-starts rotated` (setting `settings.ct.registration_starts`, default
   `translation`). The registration also runs from rotated copies of the start
   (`settings.ct.t1w_start_rotations_deg`, -60, -30, 30 and 60 degrees about the
   left-right axis), and the result with the best final mutual information among those
   whose Dice reaches `species.ct_morphology.min_skull_brain_dice` is kept, provided it
   improves the mutual information of the translation start by at least
   `settings.ct.t1w_start_min_improvement` (0.002). It costs
   about 5 to 15 minutes more per CT. It fixes most pose failures (a Dice from below
   0.5 to above 0.9, for example); a CT that still fails usually has the problem of
   section 2.
2. If every start still fails and the CT to T1w flicker (with a PET stage) or the brain
   mask panel suggests a rotation about another axis, add starts in
   `settings.ct.t1w_start_rotations_deg`, for example `[0, 0, 30]` and `[0, 0, -30]`
   about the inferior-superior axis, or a larger angle about left-right. Each start is
   one more rigid registration. The default starts are about left-right because that is
   how an animal's head pose usually differs between beds.
3. If the registration is right by eye but the check still fails, the skull interior is
   the problem, not the pose: see section 2.

**How to see it worked.** In the Anatomical QC table the Dice row and the volume-ratio
row of the CT to T1w registration read "pass", and the start row names the rotation
kept ("start 2 of 5 (rotation [-60, 0, 0] degrees about
x, y, z; MI ..., Dice 0.93)"). `ct_registration_check.start` in `brainmask_qc.json` lists
the final MI and Dice of every start. The brain-mask line under the Brain mask panel no
does not name a refused clip, and the transform sidecar has `RegistrationCheck.Passed:
true`.

**What not to do.** Do not lower `species.ct_morphology.min_skull_brain_dice` or widen
`species.ct_morphology.skull_to_brain_volume_ratio` to make a failing check pass. A
genuinely misregistered CT can sit just below the limit too (a Dice near 0.7 from
every start), and its clip, had it been applied, would remove a fifth of the brain mask
from inside the cortex.
The Dice limit is also what screens the rotated starts: lowered, it lets a start that
ends in a wrong pose with an equally good mutual information win. When no start passes,
the safe outcome is the one the pipeline already gives: no clip, a warning, and the
tissue-refined mask. A CT whose ratio is far outside the range may be another animal's
(see "Swapped CT" in [reports.md](reports.md#swapped-ct-the-ct-of-another-animal-or-session)).

## 2. The CT skull interior is implausibly small

**Symptom.** The CT to T1w check fails on its volume ratio (below 0.8) although the bone
follows the skull (the CT to T1w panel, when the subject has a PET). The Anatomical QC
row "brain mask: CT to T1w registration, CT skull interior / mask volume" is FAIL, and
the row "brain mask: CT to T1w registration start" says "skull interior at 300 HU
(50.2 mL; 8.4 mL at 400 HU)", or "no bone threshold reached the plausible interior of
36 mL, the largest interior is used". Old or low-dose CTs, and animals with a thin skull vault, are the typical cases.

**What the pipeline did.** Bone is every voxel above `settings.ct.bone_threshold_hu` (400
HU), thresholded on the CT's own grid (thin bone would fall below bone values once
averaged into coarser voxels) and then carried onto the registration grid of
`settings.ct.downsample_to_mm` (1 mm). The skull interior is what that bone encloses. A
low-density vault falls partly below 400 HU and leaves holes, so the interior shrinks to
what the remaining bone still encloses (a few mL instead of 50 to 80), and both the start
of the registration (the interior's centroid) and the check go wrong. When the interior
is smaller than the smallest plausible one (the lower end of
`species.brain_volume_ml_range` times the lower end of
`species.ct_morphology.skull_to_brain_volume_ratio`, 36 mL for cynomolgus), the
registration's skull interior is rebuilt at each threshold of
`settings.ct.bone_threshold_fallback_hu` ([300, 200]) in turn; the first that reaches
the plausible size is kept, else the largest. Most CTs that need the fallback reach a
plausible interior at 300 or 200 HU and register correctly from it; a few stay too
small even at 200 HU.

The fallback applies to the registration and its check. The CT clip of the brain mask
builds its own closed interior (an 8 mm closing,
`species.brain_mask_refinement.ct_closing_mm`) at `settings.ct.bone_threshold_hu` only.

**What to try, in order.**

1. Nothing, when the check fails on a registration that is right by eye: the clip is
   refused and the tissue-refined mask is kept, which is a correct outcome. The warning
   stays as a record.
2. Add a lower fallback threshold, `settings.ct.bone_threshold_fallback_hu` `[300, 200,
   150]`, when the start text says no threshold reached the plausible interior. Stay well
   above soft tissue (about 40 HU) and below the densest muscle and partial-volumed
   cartilage; 150 HU was not measured.
3. Lower `settings.ct.bone_threshold_hu` (default 400, for example to 300) for that
   subject only (a config file for one `--participant-label` run) when you also want the
   clip and the PET-side CT check to use the lower threshold. Every CT of the run uses it.
4. `settings.ct.downsample_to_mm` (1.0) is the working grid of the registration and of the
   clip's cranial cavity. The bone threshold is applied before it, so it does not cause
   a short interior; leave it unless the CT voxels are coarser than 1 mm (the CT is then
   used as is).

**How to see it worked.** The start text names the threshold that was kept with a
plausible volume; the volume-ratio row is inside [0.8, 1.1] and reads "pass".

**What not to do.** Do not lower `species.ct_morphology.skull_to_brain_volume_ratio` to
accept a short interior: the same ratio flags a CT of another animal. Do not lower
`settings.ct.bone_threshold_hu` for a whole study to fix one CT.

## 3. An anatomy-only subject with a CT

**Symptom.** A subject with a T1w and a CT but no PET (a library of animals prepared as
anatomy donors, or `--anat-only`) shows the failures of sections 1, 2 or 4, or its brain-mask QC
says "the subject has no PET series; CT used on its own".

**What the pipeline did.** The CT is registered to the T1w and clips the brain mask as for
a PET subject, and the CT to T1w transform is kept with the anatomical derivatives (a
surrogate donor pool reads it). The registration's smoothing is given in PET voxels; with
no PET it uses `settings.ct.no_pet_voxel_mm` (1.2 mm by default) instead, so an anatomy-only CT is registered with the same parameters as one of
a PET subject.

**What to try, in order.**

1. `--ct-starts rotated` when the CTs come from another bed than the MR images
   (section 1). This is usually the change that matters for anatomy-only subjects.
2. Set `settings.ct.no_pet_voxel_mm` to the PET voxel size of your scanner when it is
   not 1.2 mm, so that these registrations match those of your PET studies.
3. `settings.ct.available` `false` to switch the CT off for the run (no clip, no CT to T1w
   transform, no CT to CT bridge for these animals as donors). Use it when the CTs are
   unusable, or when a crash under `brain_extraction_wf.ct_t1w_wf` (a CT whose data
   cannot be read) stops the subject's anatomy.

**How to see it worked.** As in sections 1 and 2; the anatomical folder has
`from-ct_to-T1w_mode-image_xfm.txt` with `RegistrationCheck.Passed: true` in its sidecar.

**What not to do.** Do not delete a CT from the raw dataset to silence a warning; use
`settings.ct.available` for the run instead, so the dataset stays complete for the next
run.

## 4. The CT clip removed too much, or was refused

**Symptom.** In the group table a `brain_mask_removed_frac` well above the other sessions' (a few
percent is normal); the advisory "The CT skull clip removed 0.1xx of the tissue-refined
brain mask"; or a `brainmask` warning "The CT skull clip of the brain mask was not used
(...): the unclipped mask was kept". The line under the Brain mask panel names the
refused step in red with the reason.

**What the pipeline did.** The template brain mask carried onto the T1w is refined twice:
by tissue, then clipped to the CT cranial cavity, widened by
`species.brain_mask_refinement.ct_tolerance_mm` (1 mm) for the registration error. The
cranial cavity is the closed skull interior separated from the neck canal by an opening
of `species.brain_mask_refinement.cavity_opening_mm` (8 mm) and regrown inside the
interior by a path length of `species.brain_mask_refinement.cavity_regrowth_mm` (16 mm,
which brings back a narrow frontal pole). A clip that removes more than
`settings.brain_mask_refinement.advisory_removed_frac` (0.05) is applied with an
advisory. A clip is refused, and the unclipped mask kept, for one of these reasons (the
reason is in the warning):

| Reason in the warning | What it means |
|---|---|
| "CT to T1w registration check failed (...)" | The check of section 1 failed: the clip would cut along a wrong skull. See sections 1 and 2. |
| "it removes 0.3xx of the mask, more than max_change_frac 0.25" | The clip would remove more than `species.brain_mask_refinement.max_change_frac`: a registration that is off, the CT of another animal, or an interior too small (section 2). |
| "it takes the mask from ... to ... mL, below the species minimum" | The clipped mask would fall below the lower end of `species.brain_volume_ml_range`. |
| "no CT skull interior overlaps the brain mask" | The CT and the T1w do not overlap at all: a registration that failed completely, or a wrong file. |
| "the result is empty" | As above. |

Two `brainmask` warnings do not refuse the clip: a cavity above
`species.brain_mask_refinement.max_interior_ratio` (1.5) times the species maximum brain
volume (the opening did not separate the cavity from the neck canal, so the clip trims
little), and an opening that found no cavity (the closed interior was used).

**What to try, in order.**

1. For an advisory (applied, more than 5 % removed): decide whether the mask before the
   clip was oversized or displaced (the clip fixed it) or the CT registration is off
   (the clip cut brain). The final red contour must follow the brain at the vertex
   (*Top of the brain* panel) and the template contour must sit on the brain in the
   *Spatial normalisation* panel. Typically a mask bulging into the scalp loses some
   0.06, a displaced template mask nearer 0.2, and a correct mask at most 0.03. If the
   mask before the clip was displaced, the fix is in the brain extraction (section 5).
2. For a refusal on the registration check: sections 1 and 2.
3. For a clip that cuts the frontal pole or the base of the brain while the registration
   is right: raise `species.brain_mask_refinement.ct_tolerance_mm` (1 mm) by 1 mm steps,
   or `species.brain_mask_refinement.cavity_regrowth_mm` (16 mm) for a frontal pole
   narrower than twice the opening. A cavity that leaks into the neck canal (the
   `max_interior_ratio` warning): raise `species.brain_mask_refinement.cavity_opening_mm`
   (8 mm) by 1 to 2 mm; radii of 10 to 12 mm can start to cut brain.
4. Run without the CT (`settings.ct.available` `false`) when the CT cannot be registered
   and you want no CT-based check at all; the tissue-refined mask is then final, as for an
   animal without a CT.

**Rescue.** When the template brain mask carried onto the T1w is above the widened upper
bound of `species.brain_volume_ml_range` (an over-scaled template) and the subject has a
CT, the brain extraction is declared failed (after the retry) and the clip is tried in
rescue mode. `species.brain_mask_refinement.max_change_frac`
is not consulted in rescue mode, and the volume-ratio test of the CT registration check is
skipped (the report row says "not checked (rescue)"). The skull Dice guard and the volume
floor stay, and the result is accepted only within the unwidened species range. The guard
limits the rescue to masks over-scaled by roughly 1.5 times at most; it cannot repair a
displaced mask. An accepted rescue turns the failure into a counted warning ("Brain
extraction rescued by the CT clip") with an amber alert of the same name above the
Anatomical QC table, and the anatomy is reusable with `--anat-derivatives` and a donor for
the surrogate. The warnings of the extraction the clip superseded (a scale factor outside
`scale_range`, a low head/brain Dice) then do not refuse reuse either; every
normalisation warning still does. A template mask below the range is never rescued, as
a clip only removes.

**How to see it worked.** The brain-mask line under the Brain mask panel gives the volumes
before and after each step, the cavity and closed-interior volumes and the mL removed;
`brainmask_qc.json` has the same. `desc-template_mask` and `desc-brain_mask` can be
compared directly.

**What not to do.** Do not raise `species.brain_mask_refinement.max_change_frac` to force
a refused clip through: a correct clip rarely removes more than about 0.06, and a wrong
clip that removes 0.2 already passes the 0.25 guard; the registration check is
the guard that catches it. Do not raise `species.brain_mask_refinement.cavity_opening_mm` to
fix a cut frontal pole: a larger opening cuts more of every narrow tip.

## 5. The brain mask is misplaced, or the brain extraction failed

**Symptom.** "Brain extraction failed: the warped template brain mask is 115.5 mL, outside
the plausible species range [40.5, 99] mL, after 5 starts of the head-pose search", with
a red alert above the Anatomical QC table; or a normalisation warning "The template brain
mask carried onto the T1w by the normalisation overlaps the T1w brain mask with Dice
0.86x (minimum 0.9): either the brain mask is misplaced ... or the normalisation failed";
or a scale warning (a quick-registration scale factor outside
`species.normalisation.brain_extraction.scale_range`). In the *Brain mask* panel the mask
lies on the face, the neck or the skull base, or takes in scalp; in the *Top of the brain*
panel scalp or muscle lies inside the contour.

**What the pipeline did.** The template brain mask is carried onto the T1w by a quick
registration that starts from a head-pose search. The search starts at the head cap
(`species.normalisation.brain_extraction.initialisation.start`, `head_cap`): the
centroid of the top `head_cap_depth_mm` (50 mm) of the head, around which the T1w is cut
to a sphere of `crop_radius_mm` (50 mm). When the result is implausible (the warped
template mask outside the species volume range widened by
`species.normalisation.brain_extraction.template_mask_margin_frac`, 0.1, or a scale
factor outside `species.normalisation.brain_extraction.scale_range`, [0.8, 1.05] for
cynomolgus), or when the template brain masks carried onto the T1w by the unmasked head
registration and by the masked brain registration overlap with a Dice coefficient below
`species.normalisation.brain_extraction.min_head_brain_dice` (0.75), the registration is
retried. When the head registration gave a mask (a Dice was measured), the first retry
starts from the head registration's own affine; the others start from the crop centre
moved by each of `retry_offsets_mm` (five offsets by default), and under
`--t1w-orientation auto`, when the check corrected the header, the plain header start
(without the check's pose) is tried too. Every start is ranked by the masked similarity
of its own affine (the Mattes mutual information of the T1w carried onto the template
grid, measured inside the template brain mask dilated by
`species.normalisation.brain_extraction.fixed_mask_dilation_mm`), and the best among
the starts in the scale range and whose mask volume is not below the widened range is
kept (failing that, those not below the range, then those in the scale range, then
all). The quick registration runs inside the same dilated mask (the default dilation
is 3 mm).

There are two common causes. A flexed head, whose snout is as high as
the vertex, puts the head cap on the face, and every retry that moves around that point
stays on the face. The other is an over-scaled template: the masked quick registration
stretches the template brain left to right onto the outer head outline and stops in that
local optimum, reached from a correct start. It is not caused by the image contrast. It is
detected by the head/brain mask Dice and by the scale range, and the retry tries the
head registration's affine first and ranks every start by its own masked similarity.
A mislabelled header (section 6) fails too.

**What to try, in order.**

1. Look at the *Brain extraction search start* panel. A start on the face or behind the
   head: if the anatomy also looks rotated by 90 degrees, rerun with
   `--t1w-orientation auto` (section 6). If the header is right and the head is flexed,
   a start on the face needs a posterior and superior offset: `[0, -50, 20]` (RAS mm) is
   a default entry of
   `species.normalisation.brain_extraction.initialisation.retry_offsets_mm`, and a
   further offset of the same kind can be added to that
   list. Or switch
   `species.normalisation.brain_extraction.initialisation.start` to `centre_of_mass` (the
   centre of mass of the whole T1w). A deeper head cap
   (`species.normalisation.brain_extraction.initialisation.head_cap_depth_mm`) or a
   larger `species.normalisation.brain_extraction.initialisation.crop_radius_mm` helps
   when the field of view is large and the cap catches the neck or the shoulders.
2. Over-scaling from every start (the retry row shows the same large scale for every
   start, and a low head/brain Dice): the start is not the lever. The default of
   `species.normalisation.brain_extraction.fixed_mask_dilation_mm` stays 3 mm. Setting it
   to 0 (the template brain itself) usually removes the over-scaling, but it also raises
   the first-start scale factors of other animals (by about 0.02), pushes large brains
   near the top of the species range into the retry, where a wrong pose can win, grows
   the template masks, and can lower the CT registration check's skull Dice enough to
   lose the CT clip. So 0 mm is a per-study option for a set of over-scaled images only, to be checked against the rows "brain extraction retry",
   "brain extraction: head / brain mask agreement (Dice)" and the CT registration check
   rows, not a default. The masked MI is measured inside the same dilated mask, and the
   floor of its advisory (`species.normalisation.brain_extraction.max_masked_mi`,
   -0.185) was measured at 3 mm: at another dilation, read the masked MI row as a
   ranking of the starts, not against that floor. A subject whose
   extraction still fails keeps its counted warning, and its anatomy is not reused by
   `--anat-derivatives` nor offered as a surrogate donor, unless the CT rescue (section 4)
   accepted it.
3. `--t1w-orientation auto` on a correct header does no harm: the check confirms the
   header and the search starts as without it (the check's pose is used as the start
   only when it corrected the header). It costs about 15 s.
4. A brain that is simply larger or smaller than the species range: section 8.

**How to see it worked.** No "Brain extraction failed" alert; the Anatomical QC table's
"brain extraction retry" row lists the starts with their mask volume, full-domain and
masked score and largest scale factor and which one was kept; the row "brain extraction:
head / brain mask agreement (Dice)" at or above
`species.normalisation.brain_extraction.min_head_brain_dice`, and the row "brain
extraction: masked MI of the kept start" at or below
`species.normalisation.brain_extraction.max_masked_mi` (-0.185); template-mask Dice above
0.9 (correct masks typically 0.93 to 0.97); the red contour on the brain in
the *Brain mask* and *Top of the brain* panels.

A Dice below `min_head_brain_dice` is a counted warning ("The head and brain registrations
of the brain extraction disagree on the brain mask"). A masked MI above `max_masked_mi`
("No start of the head-pose search fits the template brain") is an advisory only, as is a
head/brain determinant ratio above `max_head_brain_det_ratio`.

**What not to do.** Do not widen `species.brain_volume_ml_range`,
`species.normalisation.brain_extraction.template_mask_margin_frac` or
`species.normalisation.brain_extraction.scale_range` until the warning goes away: the
over-scaled masks take in scalp, orbit and neck, and these ranges are what flags them. Do not trust a CT clip to repair a wrong mask: it
pulls a displaced mask back inside the skull, so the volume looks right while the
atlases are still misplaced. A CT clip repairs a wrong mask only in rescue mode (section
4), only for a mask over-scaled by roughly 1.5 times at most, and only when the skull
Dice guard passes; it never repairs a displaced mask. Do not use
`--anat-derivatives-force` to reuse a failed brain extraction.

## 6. The header labels the anatomy wrongly

**Symptom.** A brain mask of a few mL, or far above the species range, the template-mask
Dice warning, and a T1w that in the report's panels shows the face where the vertex
should be. Typical for an animal scanned sphinx-like in a scanner told "head first
supine": the header's superior is anterior and its anterior is inferior.

**What the pipeline did.** By default the header is trusted, as PETPrep does
(`settings.t1w_orientation`, `header`). The head-pose search reaches about 18 degrees, so
a 90 degree error cannot be recovered.

**What to try, in order.**

1. `--t1w-orientation auto`. The T1w is compared with the template in each of the 24
   axis rotations; when another rotation fits best by at least
   `species.orientation_check.min_margin` (0.03), a working copy of the T1w with the
   corrected header is used everywhere (the raw file is untouched) and a counted
   `orientation` warning names the rotation. The search then starts from the check's
   pose; if that start is implausible, the retry also runs the plain start on the
   corrected header.
2. Read the result in the first row of the Anatomical QC table and the first line under
   the Brain mask panel: "header confirmed" (pass), "header corrected: ..." (CHECK, with
   the rotation and where each header axis really points) or "ambiguous, header kept"
   (CHECK; margin below 0.03). An ambiguous check is common on a near-symmetric head or
   a very dim brain and is harmless when the mask is right.
3. When the check is ambiguous and the mask is wrong, open the raw T1w in a viewer in
   world coordinates (is the vault up and the face anterior?) and fix the header by hand.

**How to see it worked.** The orientation row reads "header corrected: ..." with a
plausible rotation, the brain mask sits upright on the brain, and the template-mask Dice
is above 0.9.
`T1wOrientation` in every anatomical sidecar records the decision.

**What not to do.** Do not leave a corrected header as a pipeline setting: a confirmed
wrong header is a data problem. Fix the raw file (qform and sform set to R @ affine, with
R from the warning, noted in the dataset's CHANGES) or reconvert it with the right
subject position, so that other software reads it correctly too. Do not lower
`species.orientation_check.min_margin` to force a decision on an ambiguous image.

## 7. The grey-matter check refused the segmentation

**Symptom.** A yellow *Template-prior fallback* banner above the tissue panel and a
`segmentation` warning: the Atropos GM fraction was outside
`species.gm_fraction_range` ([0.45, 0.75]), or Atropos failed. In the group table
`segmentation_method` is `template-prior`.

**What the pipeline did.** It replaced the Atropos segmentation with the warped template
tissue priors. That is safe, but it changes `wholegm`, `semiovale` and the `tissue` atlas.

**What to try, in order.**

1. Check the brain mask first. A fraction outside the range most often means the brain
   mask itself is wrong; fix that (section 5) and the segmentation usually follows.
2. With a correct mask, look at the tissue panel. Old or low-contrast MR images, and
   images with 1 mm voxels along one axis (partial volume inflates GM, to above 0.7), can
   give a correct segmentation outside the range. Then rerun with
   `--force-atropos` (setting `species.force_atropos`): the Atropos result is kept whatever
   its fraction, the warning stays, and an Atropos crash stops the run.
3. For a whole study of such images, widen `species.gm_fraction_range` in the config
   file's `species` group instead.
4. `--no-atropos` uses the template priors on purpose (no warning about the fraction).

**How to see it worked.** `segmentation_method` is `atropos`; the tissue panel shows GM on
the cortex and no banner (a `segmentation` warning remains with `--force-atropos` as a
record).

**What not to do.** Do not force Atropos on a subject whose brain mask is wrong: the
segmentation then labels scalp as tissue.

## 8. A brain volume or scale warning on an animal that is fine

**Symptom.** "Brain mask volume 98.8 mL is outside the plausible species range [45, 90]
mL", "Brain extraction failed" or a scale-factor warning, while the *Brain mask* and *Top
of the brain* panels show a mask that follows the brain.

**What the pipeline did.** The plausibility ranges come from the species definition:
`species.brain_volume_ml_range` (cynomolgus [45, 90] mL, rhesus [70, 120] mL) and
`species.normalisation.brain_extraction.scale_range`. A mask outside them is flagged even
when it is right, and a counted `brain_extraction` warning keeps the anatomy out of
`--anat-derivatives` reuse and out of a surrogate donor pool.

**What to try, in order.**

1. Check the species. A rhesus-size brain in an animal labelled cynomolgus (often whole
   groups of animals at once) points at a wrong `species` in `participants.tsv`. Correct the
   label (`Macaca mulatta` selects the rhesus definition) and rerun, or force it for one run with
   `--species rhesus`.
2. A template mask a fraction of a mL outside the range: the brain extraction already
   allows `species.normalisation.brain_extraction.template_mask_margin_frac` (0.1 of
   each bound) before it declares a failure, so a mask 0.2 mL over the upper limit does
   not fail. The final brain mask is still judged against the unwidened range: a
   final mask outside it is a counted `brain_extraction` warning, which also keeps the
   anatomy out of reuse.
3. An animal that is genuinely at the edge of its species (a very small or very large
   adult): widen `species.brain_volume_ml_range` for that run in the config file's
   `species` group, or lower the minimum of
   `species.normalisation.brain_extraction.scale_range` (0.8) by a few hundredths for a
   very small brain (a correct mask of about 50 mL can have a smallest scale just below
   0.8).
4. Once you have checked the source anatomy, `--anat-derivatives-force` reuses an anatomy
   that was refused for such a warning.

**How to see it worked.** The group table shows the subject with its own `species`, no
counted `brain_extraction` warning, and the brain volume inside the range.

**What not to do.** Do not widen the ranges for the whole study to silence warnings you
have not looked at: they are what catches a mask full of scalp (section 5). Prefer the
right species label over a wider range.

## 9. Surrogate: no donor accepted, a wrong donor, or a failing bridge

This section applies to subjects that have a PET and a CT but no MR image, run with
`--surrogate-anat auto` or `--surrogate-subjects`. The procedure is in
[surrogate.md](surrogate.md) and the reference in
[usage.md](usage.md#subjects-without-an-mr-image-surrogate-t1w); here are only the
levers.

**Symptom.** "no surrogate T1w: none of the n candidate(s) was accepted", "no surrogate
T1w: no donor in the pool (...)", or a surrogate whose donor looks wrong in the *Surrogate
anatomy* section (the donor brain contour leaves the CT skull, the runner-up is nearly as
good, or the scale is near its limit).

**What the pipeline did.** Each donor is registered to the subject's CT through a bridge:
CT to CT when the donor has a CT and a CT to T1w transform that passed its check, else
CT to T1w (`settings.surrogate.bridge`, `auto`). Candidates are rejected by four guards
(skull Dice, `species.ct_morphology.min_skull_brain_dice`; skull to brain volume ratio,
`species.ct_morphology.skull_to_brain_volume_ratio`; scale, `settings.surrogate.scale_range`,
[0.8, 1.25]; and with an affine transform, anisotropy, `settings.surrogate.max_anisotropy`,
1.15), and the accepted ones are ranked by `settings.surrogate.rank_by`. The candidate
table lists every donor with its bridge, skull Dice, volume ratio, scale, score and the
reason for a rejection.

**What to try, in order.**

1. Every donor has a low skull Dice: the head pose differs between the subject's CT and
   the donors' MR. Rerun with `--ct-starts rotated` (the pose is searched once and used
   for every CT to T1w candidate).
2. Give the donors CTs. CT to CT bridges accept far more candidates than CT to T1w
   bridges on the same pool, and give surrogates closer to the animal's own MR. Process
   the donors with their CTs and `--ct-starts rotated` (sections 1 and 3).
3. The CT to CT candidates look wrong: `settings.surrogate.bridge` `t1w`; to keep only
   donors with a CT, `ct`.
4. Every donor is rejected for its scale: check that the CT belongs to this animal before
   touching `settings.surrogate.scale_range`; the range is a backstop for gross
   misregistrations (accepted scales are typically 0.9 to 1.07).
5. A slow pass 2 with a large pool: `settings.surrogate.max_candidates` keeps the k donors
   whose brain shape is closest to the subject's cavity.
6. `settings.surrogate.transform` `affine` is available but is usually no better than
   the default `similarity`; keep `similarity`.

Every change needs a new surrogate: a saved surrogate is reused whatever the settings
say, so delete `sourcedata/sub-<label>/` in the output folder before the rerun.

**How to see it worked.** The *Surrogate anatomy* section names a donor with a high skull
Dice, a scale well inside the range and a clearly worse runner-up; the CT panel shows the
donor brain inside the CT skull everywhere.

**What not to do.** Do not lower `species.ct_morphology.min_skull_brain_dice` to get a
donor accepted: the guards are what keep a misregistered donor out. Do not pool a
surrogate subject silently with subjects that have an MR image.

## 10. How to rerun one subject with a changed setting

1. Put the change in a config file (or use a flag) and run the same command with
   `--participant-label LABEL` and the same working directory (`-w`). Precedence is flag,
   then config file, then the schema default; `--dry-run` prints every override
   (`Overrides: settings.ct.registration_starts='rotated'`) and the plan before anything
   runs. A wrong key stops the run at once with its path.
2. Nipype reruns only the steps whose inputs changed: a CT setting reruns the CT
   registrations and everything downstream of the brain mask, a species value of the
   brain extraction reruns the whole anatomy, and the PET steps upstream of the anatomy
   stay cached. After a monkeybiz update use a new working directory.
3. Rerun the group level (`monkeybiz BIDS_DIR OUTPUT_DIR group`, under a second) so the
   group table shows the new row.
4. A subject whose anatomy is copied with `--anat-derivatives` keeps the copy: a changed
   anatomical setting has no effect on it. Rerun the anatomy in the source study, or run
   this subject without `--anat-derivatives`.
5. When the change decides which derivatives exist (switching the CT off, other atlases or
   reference regions), write to a new output folder: a rerun into the same folder does not
   remove the stale files of the earlier run.

Every rerun is recorded. The effective settings are in `logs/settings-<sha>.json` of the
output folder, the species definition with any `species` group in
`logs/species-<name>-<sha>.json`, and every sidecar's `ConfigFiles` names both with their
checksums; the group table's `settings_sha256` column tells apart rows made with
different settings. Keep the config file next to the dataset's record of commands, so
that the next run of the study uses it again.
