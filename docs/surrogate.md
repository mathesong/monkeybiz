# How to make a surrogate MR

This page is a step-by-step procedure: from your lab's MR images of other animals to a
processed subject that has a PET and a CT but no MR image of its own. The reference (every flag, setting, guard and
limit) is the section
[Subjects without an MR image](usage.md#subjects-without-an-mr-image-surrogate-t1w) of
[usage.md](usage.md); this page links to it instead of repeating it. The files are
described in [outputs.md](outputs.md) and the report in [reports.md](reports.md).

In the commands, `/data/DONORS` is a BIDS dataset of animals that have an MR image (the
donor library), `/data/STUDY` is the study with the subject that has none, and
`/data/work` is a scratch folder outside both datasets. Replace them with your own
folders.

## 1. When to use a surrogate

Use a surrogate when a subject has a PET and a CT but no T1w in any session, and the
alternative is to lose the subject. monkeybiz picks the T1w of another animal (the donor)
whose braincase best matches the subject's CT skull, scales it to the subject's size
through the CT, and runs the ordinary workflows on it.

The price is accuracy: the surrogate is another animal's brain, so small regions and
regional volumes are biased and the subject must be kept apart from subjects with an MR
image when you pool. Read [Limits](usage.md#limits) before you rely on the numbers, and
[Read the numbers](#7-read-the-numbers) below for what to expect.

## 2. Prepare the donor library

The donor library is one BIDS dataset with one T1w per animal: for example every MR image
your lab has of its animals, whether or not they have PET. If your PET studies already
have monkeybiz anatomy, they can serve as donors too (give them with
`--anat-derivatives`), and a separate library is optional.

1. Put each animal's T1w under `sub-<label>/anat/`, for example
   `sub-<label>/anat/sub-<label>_T1w.nii.gz`. A session level is fine
   (`sub-<label>/ses-<label>/anat/`).
1. Put the animal's CT, when it has one, under `sub-<label>/ct/`, for example
   `sub-<label>/ct/sub-<label>_ct.nii.gz`. A JSON sidecar is optional. List `ct/` in the
   dataset's `.bidsignore`, because the CT layout is not part of released BIDS.
1. Add a `participants.tsv` with a `species` column (for example `Macaca fascicularis` or
   `Macaca mulatta`). A participant whose species is missing or unknown is skipped.
1. Add the `dataset_description.json` that any raw BIDS dataset needs.

CTs are optional. A folder of animals with a T1w only works: those donors are matched
through the CT to T1w registration. A CT gives its animal a brain mask clipped by the CT
cranial cavity, and lets the surrogate use the CT to CT bridge, which is more accurate
because two CTs from the same scanner share their pose and contrast (see
[The bridges](usage.md#the-bridges)). The more of your animals have a CT, the better.

## 3. Process the donor anatomy once

Run the anatomy of the donor library once. The result is reusable by every later study.

1. Check the plan first. Nothing is written.

   ```
   monkeybiz /data/DONORS /data/DONORS/derivatives/monkeybiz participant \
       --anat-only --dry-run
   ```

1. Run it. Keep the work folder outside the dataset. When the donors have CTs, add
   `--ct-starts rotated`: the CT is usually taken on the PET/CT bed and the MR on
   another scanner, so the head pose differs by tens of degrees, and the CT to T1w
   registration from the centroid start alone often fails its check.

   ```
   monkeybiz /data/DONORS /data/DONORS/derivatives/monkeybiz participant \
       --anat-only --ct-starts rotated -w /data/work/donors --nprocs 8 --omp-nthreads 4
   ```

1. Write the group table.

   ```
   monkeybiz /data/DONORS /data/DONORS/derivatives/monkeybiz group
   ```

For every animal this writes the anatomical derivatives under
`/data/DONORS/derivatives/monkeybiz/sub-<label>/anat/`. For an animal with a CT it also
writes `desc-brain_mask` clipped to the CT cranial cavity and the transform
`sub-<label>/anat/sub-<label>_from-ct_to-T1w_mode-image_xfm.txt`, which the CT to CT bridge
reads (see [outputs.md](outputs.md)). Animals with a T1w only have no such
transform and no clip.

Check the folder before you trust it. Open `group.html` (or `group.tsv`) and each subject
report `sub-<label>.html`: look for a brain extraction or normalisation warning, a brain
mask that is off, and, for animals with a CT, a low CT skull Dice. The pool refuses a
donor automatically for a brain extraction or normalisation warning, a missing
`desc-template_mask` or another minor version of monkeybiz. It does not refuse a bad
mask or a low skull Dice, so leave such an animal out yourself (step 5). See
[reports.md](reports.md) for how to read the reports.

When you add an animal or a CT later, run the same command with
`--participant-label <label>` for that participant only, then rewrite the group table.

## 4. Run the PET study

1. Check who waits for a surrogate. The dry run lists the subjects that wait, the anchor
   CT of each and the donor pool line (the number of donors, how many come from
   `--anat-derivatives`, the bridge, the transform and the ranking). Nothing is written.

   ```
   monkeybiz /data/STUDY /data/STUDY/derivatives/monkeybiz participant \
       --surrogate-anat auto --anat-derivatives /data/DONORS --dry-run
   ```

   If the pool line shows no donors, the donor anatomy is missing or was refused; the
   run's log (pass 2) names every refusal.

1. Run the study.

   ```
   monkeybiz /data/STUDY /data/STUDY/derivatives/monkeybiz participant \
       --surrogate-anat auto --anat-derivatives /data/DONORS \
       -w /data/work/study --nprocs 8 --omp-nthreads 4
   ```

   Add `--ct-starts rotated` if the head of the animal lies very differently in the PET/CT
   than in the MR (step 5 says how to tell). To turn the surrogate on for named subjects
   only, give `--surrogate-subjects <label> [<label> ...]` instead of
   `--surrogate-anat auto` (the two cannot be combined).

1. Write the group table.

   ```
   monkeybiz /data/STUDY /data/STUDY/derivatives/monkeybiz group
   ```

The run has [three passes](usage.md#the-three-passes). Pass 1 processes the subjects that
have a T1w (or a surrogate saved by an earlier run), or reuses their anatomy from
`--anat-derivatives`. Pass
2 builds the donor pool once, then generates the surrogate of each waiting subject,
registering its candidates in parallel. Pass 3 runs the ordinary workflows of the subjects
that now have a surrogate. Run each subject that waits for a surrogate in a single job: do
not start two jobs for the same subject, for example one per session.

A subject whose pool is empty, or whose candidates were all rejected, is skipped with a
`surrogate_anatomy` warning and the other subjects go on.

## 5. Check the result

Open `/data/STUDY/derivatives/monkeybiz/sub-<label>.html` and read the *Surrogate
anatomy* section first (see [reports.md](reports.md#surrogate-anatomy)).

1. Read the banner and the chosen donor. Check its bridge (`ct-to-ct` or `ct-to-t1w`), its
   scale and the number of candidates accepted.
1. Read the *Candidates* table. A good table has a chosen donor with a high skull Dice,
   a scale well inside the range, and a runner-up that is clearly worse (a runner-up
   nearly as good means the choice is not robust). A bad table looks like one of these:
   - Every donor has a low skull Dice: the head pose differs. Rerun with
     `--ct-starts rotated` (delete the surrogate first, step 6).
   - Every donor is rejected for its scale: the CT may belong to another animal.
   - The CT to CT candidates look wrong: set `surrogate.bridge` to `t1w`. To keep only
     donors with a CT, set it to `ct` (settings file, below).
   - A donor offered through CT to T1w although it has a CT: its own CT to T1w
     registration failed its check (`RegistrationCheck` in its `from-ct_to-T1w`
     sidecar), so its CT is not used for the CT to CT bridge.
   - A donor you do not want (for example one with a poor MR): leave its anatomy out of
     the donor library's derivatives, or out of `--anat-derivatives`.
1. Look at the CT panel: the donor brain contour must sit inside the CT skull everywhere.
   Look at the PET reference panel on the surrogate T1w, one per series.
1. Read the warnings. Every output of the subject carries the `SurrogateAnatomy` sidecar
   record (donor, bridge, scale), and the group table has a `surrogate` column. Filter on
   it when you pool (see [petfit-contract.md](petfit-contract.md)).

To force the bridge, write a settings file and pass it with `--config`. A saved surrogate
is reused whatever the settings say, so delete
`/data/STUDY/derivatives/monkeybiz/sourcedata/sub-<label>/` first (step 6):

```
{"surrogate": {"bridge": "t1w"}}
```

```
monkeybiz /data/STUDY /data/STUDY/derivatives/monkeybiz participant \
    --surrogate-anat auto --anat-derivatives /data/DONORS --config settings.json \
    -w /data/work/study --participant-label <label>
```

The other keys of the `surrogate` group are `transform` (`similarity`, the default, or
`affine`), `rank_by` (`cavity_surface_distance`, the default, or `dice`), `max_candidates`,
`scale_range` and `max_anisotropy`; they are listed in
[Every setting](usage.md#every-setting).

## 6. Reruns

The surrogate is saved under
`/data/STUDY/derivatives/monkeybiz/sourcedata/sub-<label>/anat/` (the T1w and its sidecar)
and is reused by every later run, also without `--surrogate-anat`, so a rerun does not
pick a different donor.

To generate a new surrogate, for example after a change of setting, delete the folder
`sourcedata/sub-<label>/` (the pair of files and the saved bridges) and run again with the
flag on.

When the donor library gains CTs, process the new CTs as in step 3. The next surrogate
generated then bridges CT to CT for those donors. A surrogate that already exists is kept
until you delete it, so delete the ones you want regenerated.

If the subject gets a raw T1w later, the T1w wins and the saved surrogate is ignored with a
counted warning.

## 7. Read the numbers

A surrogate is judged by comparing it with the animal's own MR where one exists (leave
an animal with an MR image out of the donor pool, make its surrogate, and compare the
outputs). In such comparisons on macaques:

- With the CT to CT bridge (donors with CTs), the reference-region and whole-brain TACs
  typically agree with the own-MR run within a few percent, lobe-level TACs mostly within
  about 5 %, and the brain masks overlap with a Dice around 0.95.
- With the CT to T1w bridge alone (donors without CTs), whole grey matter and whole
  brain stay within about 5 %, the cerebellum is somewhat less reliable, and the guards
  reject every candidate more often, so a subject may get no surrogate at all.
- The white-matter reference region (semiovale) follows the donor's white matter and
  can be empty for a small animal.
- Single small parcels can be off by tens of percent.

Use the surrogate for large regions and the reference regions, give the donors their CTs
when you can, and read [Limits](usage.md#limits) for the rest. To check it on your own
data, run the leave-one-out comparison above on a few animals that have an MR image.
