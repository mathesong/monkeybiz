# Example settings files

monkeybiz needs no configuration file: every processing setting has a built-in default,
and the species of each animal is read from `participants.tsv`. A `--config FILE.json`
file changes settings for one study or measurement series, for example another tracer or
another injection protocol.

## `settings_example.json`

A worked example: the file spells out every built-in default as a starting point to copy
and edit, with two differences that go together: the PET reference and the
coregistration contrast minimum. The default reference is the time-weighted average of
the whole scan (`twa`), the better reference for most tracers. For a tracer whose late
frames lose the brain's structure, the example sets the early-window reference,

```
"petref": {"strategy": "twa-window", "window_min": [0, 5]}
```

the frame-duration-weighted mean of the frames within 0 to 5 min after the injection,
whose flow-like contrast shows the whole brain. An early reference raises the
brain-to-shell contrast of the coregistration check, so the file also sets a stricter
minimum, `"coreg_contrast_min": 1.5` (the default, 1.03, only detects a registration
that missed the brain, as it must with the whole-scan reference). Use the two together:
1.5 with the whole-scan reference would warn on correct registrations of a tracer with
little brain uptake. So

```
monkeybiz BIDS_DIR OUT_DIR participant --config examples/settings_example.json
```

processes exactly as the same command with `--petref twa-window` and a config file
holding only `{"coreg_contrast_min": 1.5}` (the dry run shows the same plan and the same
settings checksum).

The file leaves two options at their defaults, because they depend on the data rather
than on the tracer: `"t1w_orientation": "auto"` (`--t1w-orientation auto`) checks the
T1w header orientation against the template, for T1w images whose header may be
mislabelled (a brain mask of a few mL or far above the species range, a template-mask
Dice warning); `"ct": {"registration_starts": "rotated"}` (`--ct-starts rotated`) also
starts the CT to T1w registration from rotated poses, for animals whose head pose
differs by tens of degrees between the PET/CT and the MR (a low CT skull Dice warning).
A study that needs them adds them to its own copy; they cost extra run time (seconds
per subject for the orientation check, several minutes per CT for the rotated starts).

The `surrogate` group is spelled out at its defaults and only matters with
`--surrogate-anat`, which gives a subject with a CT but no MR a T1w from a donor animal.

## Writing your own

- The file is JSON (no comments), grouped exactly as
  [`monkeybiz/conf/schema/settings.schema.json`](../monkeybiz/conf/schema/settings.schema.json),
  which describes every key, its default and its unit:

  ```
  {
    "petref": {"strategy": "twa-window", "window_min": [0, 10]},
    "coreg_contrast_min": 1.2,
    "late_frames": {"after_s": 2400}
  }
  ```

- Every key is optional; a key you leave out keeps its default, also inside a group
  (`{"hmc": {"fwhm_mm": 4}}` keeps every other `hmc` setting).
- A misspelt or unknown key is an error that names it, with its path
  (`$.hmc.fwhm_mm`), before anything runs.
- A command-line flag wins over the file: `--hmc-fwhm 5` with the file above uses 5 mm.
  `monkeybiz --config FILE.json --help` shows the file's values as the flag defaults.
- The species is not a setting: choose it with `--species` or `--species-file` when
  `participants.tsv` has no `species` column. A value of the species definition can still
  be changed from this file, in a `species` group (next section).
- Settings that often need a look for a new tracer or scanner (all marked VERIFY in the
  schema): `coreg_contrast_min` (the default 1.03 goes with the whole-scan reference;
  an early-window reference allows a stricter value, as in the example),
  `petref.strategy` (`twa`, the whole scan, by default; `twa-window` with
  `petref.window_min`, a window where the tracer shows anatomy, when its late frames lose
  structure; a `window_min` without a strategy implies `twa-window`),
  `motion_check.max_displacement_mm` (about one PET voxel of your scanner; the counted
  warning is `motion_check.warn_displacement_mm`, at least as large),
  `reference_min_pet_voxels` (depends on the voxel size), `ct.hu_window` and
  `ct.bone_threshold_hu` (your CT), `late_frames` (your frame schedule).

## Species values: the `species` group

`settings_example.json` has no `species` group: it uses the bundled species
definitions unchanged. JSON has no comments, so here is what one would look like.
To erode the centrum semiovale by 1 mm instead of the bundled 1.2 mm and flag it only
below 30 mm3 (bundled: 50), add a top-level `species` group to the file:

```
{
  "petref": {"strategy": "twa-window", "window_min": [0, 5]},
  "species": {
    "reference_regions": {
      "semiovale": {"erode_mm": 1.0, "min_volume_mm3": 30}
    }
  }
}
```

- The group is grouped as the species definition
  ([`monkeybiz/conf/species/cynomolgus.yaml`](../monkeybiz/conf/species/cynomolgus.yaml),
  described by
  [`monkeybiz/conf/schema/species.schema.json`](../monkeybiz/conf/schema/species.schema.json);
  `docs/usage.md` lists every key with each species' value under "Every species key").
- It is merged onto the species of every participant: groups merge key by key, a list
  or a number replaces the value. A misspelt key is an error with its path
  (`$.species.reference_regions.semiovale.erode`).
- The merged definition gets its own checksum, recorded in every sidecar and written to
  `OUT_DIR/logs/species-<name>-<checksum>.json`; anatomy reused from a study processed
  without the same group has its reference masks rebuilt.

Every run writes the effective settings (defaults, then the file, then the flags) to
`OUT_DIR/logs/settings-<checksum>.json`, and records the config file and that checksum in
every sidecar and in the report.
