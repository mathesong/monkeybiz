# PETFit contract

What PETFit 0.1.3 (R package, `library(petfit)`) actually reads from a PETPrep-style
derivatives folder, verified by printing the installed package's R source with
`Rscript -e 'suppressMessages(library(petfit)); print(<fn>)'` (and, for two internal
helpers, `petfit:::<fn>`) and checked against a real PETPrep 0.0.10 output of a human
dataset (subject `sub-03` in the examples below). Every claim below names the function
that proves it. monkeybiz output naming and content satisfy this contract, not the BIDS
PET-derivatives specification directly, whenever the two disagree (see
[deviations-from-petprep.md](deviations-from-petprep.md)).

## Directory discovery

`find_tacs_folders(derivatives_folder)`:
- Looks at the immediate subdirectories of `derivatives_folder` only
  (`list.dirs(..., recursive = FALSE)`), i.e. one level down (subject-level
  directories in a BIDS derivatives tree).
- A subdirectory qualifies if it contains, anywhere below it (`recursive = TRUE`),
  at least one file matching `*_tacs\.tsv$` that does **not** match
  `desc-combinedregions_tacs\.tsv$`.
- Raises an error (`stop(...)`) if no subdirectory qualifies.
- Implication: a monkeybiz subject directory (e.g. `sub-03/`) must contain at least
  one non-`desc-combinedregions` `*_tacs.tsv` somewhere under it (`pet/` in practice).

`create_tacs_morph_mapping(pipeline_folder)` independently re-lists `*_tacs\.tsv$`
and `*_morph\.tsv$` recursively under the discovered folder, applying the same
`desc-combinedregions_tacs.tsv` exclusion to the tacs list (morph files are not
excluded by that pattern).

## Filename entities read

`extract_bids_attributes_from_filename(filename)` parses the basename with the
regex `([a-zA-Z]+)-([a-zA-Z0-9]+)` applied to the whole filename (entity order does
not matter; `desc-preproc_seg-gtm` and `seg-gtm_desc-preproc` parse identically).
It extracts, defaulting each to `NA` if absent: `sub`, `ses`, `trc`, `rec`, `task`,
`run`, `desc`, `seg`, `label`. Any other `key-value` pairs found (e.g. `pvc`,
`space`) are also added as extra columns, keyed by whatever string precedes the
hyphen. It additionally derives a `pet` identifier by stripping `_desc-...` (and
everything after it) and a trailing `_tacs.tsv`, i.e. `pet` is the filename prefix
up to (not including) the first `desc` entity or `_tacs.tsv`.

## Pairing tacs and morph files

`create_tacs_morph_mapping(pipeline_folder)`:
- Both tacs and morph files are parsed with `extract_bids_attributes_from_filename`.
- Rows with neither `seg` nor `label` set are dropped from both lists (a file must
  carry one of those two entities to participate in pairing).
- `match_key <- coalesce(seg, label)` (so a `seg-gtm` tacs file matches a `seg-gtm`
  morph file; a `label-cerebellum` tacs file matches a `label-cerebellum` morph
  file). A tacs file cannot pair on `label` with a morph file keyed by `seg`, or
  vice versa, because `coalesce` collapses to a single key column before the join
  (this only works because in practice no file carries both `seg` and `label`).
- The join is on `sub` and `match_key`, then filtered so that `ses` and `run` match
  **when both sides have them** (`is.na(ses.y) | is.na(ses.x) | ses.x == ses.y`, and
  the same for `run`) - a missing `ses`/`run` entity on either side does not block
  the match.
- If more than one morph file matches after that filter, `dplyr::slice(1)` keeps
  only the first (arbitrary tie-break; monkeybiz must not produce more than one
  candidate morph file per `(sub, match_key, ses, run)`).
- Confirmed on the PETPrep output: `sub-03_desc-preproc_seg-gtm_tacs.tsv`
  (pet/) pairs with `sub-03_desc-preproc_seg-gtm_morph.tsv` (anat/) via `seg=gtm`;
  `sub-03_label-cerebellum_desc-preproc_tacs.tsv` (pet/) pairs with
  `sub-03_label-cerebellum_desc-ref_morph.tsv` (anat/) via `label=cerebellum`, even
  though the tacs file says `desc-preproc` and the morph file says `desc-ref` -
  `desc` plays no role in the join at all.

## Required TSV columns

`tacs.tsv` (read by `calculate_segmentation_mean_tac`, `combine_regions_from_files`,
via `readr::read_tsv`, then indexed by column name): must have `frame_start` and
`frame_end` columns (used directly, and to derive `frame_dur`/`frame_mid`), plus one
column per region, named to match the `name` values used elsewhere (see below).
Column order beyond `frame_start`/`frame_end` is not assumed anywhere in the R code
that was read (regions are selected by name, not position).

`morph.tsv` (read by `get_region_volumes_from_morph`, `calculate_segmentation_mean_tac`,
`combine_regions_from_files`, again via `readr::read_tsv`): must have a `name`
column (matched against tacs region column names and against
`regions_for_files$ConstituentRegion`) and a `` `volume-mm3` `` column (note the
literal hyphen inside the backtick-quoted name; `calculate_segmentation_mean_tac`
sums it to get `total_volume` and computes `volume_fraction = volume-mm3 /
total_volume` per region, erroring via a `warning()` + empty return if
`total_volume == 0`). An `index` column is expected by convention (PETPrep's own
`morph.tsv` always has `index, name, volume-mm3`, for example
`1  cerebellum  35245.922711372375`) but no function read for this contract actually
requires or reads `index`; `get_region_volumes_from_morph` returns the whole
data frame unfiltered, and `create_petfit_combined_tacs`'s downstream code
(`combine_single_region_tac`, not printed here) selects by `name`.

**Region-name identity (tacs columns vs. morph `name`).** PETFit has no explicit
assertion that the two match; it silently intersects
(`available_in_tacs <- ... %in% colnames(tacs_data)`,
`available_in_morph <- ... %in% morph_data$name`,
`available_regions <- intersect(...)`), so a region present in one file but not
the other is dropped with only a `warning()` if the intersection ends up empty.
monkeybiz therefore makes every tacs region column name equal to a `name` value in its
paired morph file (see "monkeybiz additions").

The rule asserted by `tests/test_outputs_contract.py::assert_region_columns`:

- PETPrep output: the TAC region columns and the morph `name` column are the
  same set (strict equality, as PETPrep writes them);
- monkeybiz output: the TAC region columns are a **subset** of the morph names, and every
  morph name missing from the TAC columns either has `volume-mm3` 0 (a LUT label absent
  from the T1w-space atlas) or is named in the TAC sidecar `Warnings` (a label present in
  T1w space with no voxel on the PET grid, or any other flagged region). monkeybiz's
  `morph.tsv` lists every LUT label (0 for absent ones) while PETPrep's `ExtractTACs`
  writes a column only for labels present on the PET grid, so strict equality cannot
  hold; PETFit's intersection drops exactly those names, and the sidecar says why.

## Sidecar fields read from `_tacs.json`

`extract_pet_metadata_from_tacs_json(derivatives_folder, tacs_relative_path)`:
- Derives the JSON path by replacing the tacs file's `.tsv` extension with `.json`
  (same basename, so BIDS inheritance is not consulted - the sidecar must sit next
  to its `.tsv`, matching how PETPrep itself writes it).
- Reads (top level of the JSON object, not nested): `InjectedRadioactivity`
  (numeric), `InjectedRadioactivityUnits` (string), `body_weight` (numeric,
  read into the result as `bodyweight`).
- If `InjectedRadioactivity` and `InjectedRadioactivityUnits` are both present and
  `InjectedRadioactivityUnits != "kBq"`, it converts in place via
  `kinfitr::unit_convert(value, from_units, "kBq")` and overwrites
  `InjectedRadioactivityUnits` to `"kBq"`. `unit_convert`'s `from_units` must be one
  of an exact whitelist (`GBq, MBq, kBq, Bq, mBq, uBq, nBq, pBq` and the
  Ci-equivalents); anything else raises inside the `tryCatch` and only emits a
  `warning()`, leaving the original (unconverted) value and units in place. PETPrep
  passes the BIDS value through, for example `"MBq"`, which converts cleanly.
- Missing file, unreadable JSON, or missing fields all degrade to `NA`/`NA_character_`
  fields rather than raising - the caller sees `NA`, not an exception.

## Units expectations for TAC values

There is no unit conversion at all in the direct region-reading path
(`calculate_segmentation_mean_tac`, `combine_regions_from_files`): TAC values are
read from `tacs.tsv` and used as-is (weighted-averaged, summed, etc.) in whatever
unit they are stored in. **PETFit assumes the numeric values in `tacs.tsv` are
already usable as PET radioactivity concentration; it does not scale them itself
in that path.** The sidecar's `Units` field is not read by any of these functions
either.

The one place a `Units`-like value is consulted is the internal (unexported)
helper `petfit:::detect_original_tac_units(derivatives_folder,
tacs_relative_path)`, used only by `create_petfit_combined_tacs` when building
`desc-combinedregions_tacs.tsv`. It looks for a **nested**
`json_data$radioactivity$Units` field (e.g. as `{"radioactivity": {"Units":
"Bq/mL"}}`) and, if present, extracts the radioactivity component with
`kinfitr:::get_units_radioactivity()`; otherwise it returns the hardcoded default
`"Bq"`. **PETPrep's own `_tacs.json` has no `radioactivity` key at all - `Units`
is a flat top-level string (for example `"Units": "Bq/mL"`).** So
`detect_original_tac_units` always falls back to `"Bq"` for real PETPrep
sidecars, regardless of what the flat `Units` field actually says, and
`create_petfit_combined_tacs` then does
`TAC <- kinfitr::unit_convert(TAC, from_units = original_tac_units, to_units =
"kBq")` using that (possibly wrong) `"Bq"` assumption. For PETPrep output in
`Bq/mL` this default happens to be correct by coincidence. **For monkeybiz output
declared as `kBq/mL`, this is not a no-op**: `create_petfit_combined_tacs` would
treat already-kBq/mL values as if they were Bq and multiply them by 0.001 again,
a real 1000x error in that one convenience pathway if only the flat field were
written. This is a latent PETFit gap (it should check the flat `Units` field, not a
nested one that PETPrep never produces). monkeybiz works around it by also writing
the nested field (see "monkeybiz additions"), so `detect_original_tac_units` reads
`kBq/mL` and the combined output is correct. All other TAC-consuming functions
examined for this contract read `tacs.tsv` values at face value with no such
double-scaling.

## `participants.tsv`

`load_participant_data(bids_dir)`:
- Requires `participants.tsv` directly under `bids_dir` (the raw BIDS root, not the
  derivatives folder); returns `NULL` if `bids_dir` is `NULL`, does not exist, or
  the file is missing/empty.
- Requires a `participant_id` column, from which it derives `sub` by stripping a
  leading `sub-`; warns and returns `NULL` if `participant_id` is absent.
- Also reads `participants.json` next to it (if present) as free-form metadata,
  returned separately (not merged into the data frame).
- Downstream, `create_petfit_combined_tacs` looks for a body-weight column among
  `bodyweight, body_weight, BodyWeight, weight, Weight, Body_Weight` (first match
  wins) to fill in `bodyweight` wherever the per-scan `_tacs.json` didn't supply
  one via `coalesce()`. A bare `weight` column (kg) matches this list.

## `dataset_description.json`

No function read for this contract (the functions above, plus every function in
the `petfit` namespace - checked by grepping the deparsed source of every object in
`asNamespace("petfit")` for `"dataset_description"`) references
`dataset_description.json` in any way. PETFit does not read it.

## Not read at all

No function read for this contract (same whole-namespace grep, for `"dseg"`) reads a
`dseg.tsv`/LUT file. Region identity comes entirely from `tacs.tsv` column headers
and the paired `morph.tsv` `name` column; monkeybiz's `*_dseg.tsv` files are not
part of the PETFit contract (they matter to PETPrep's own TAC-writing step, but PETFit
never opens them).

## monkeybiz additions

- Every TAC sidecar (`*_tacs.json`) monkeybiz writes carries both the flat field
  `"Units": "kBq/mL"` (what PETPrep writes and what a
  human reader looks at) and the nested field `"radioactivity": {"Units": "kBq/mL"}`,
  because `petfit:::detect_original_tac_units` reads only the nested field and
  otherwise assumes Bq, which would make `create_petfit_combined_tacs` scale
  kBq/mL values by 0.001 again (see "Units expectations" above). The direct
  region-reading functions take TAC values at face value and read neither field.
  `tests/test_outputs_contract.py::assert_monkeybiz_additions` checks both; the nested
  field is required on every monkeybiz TAC sidecar.
- Anatomy-derived files (`*_morph.tsv`, `*_dseg.tsv` and the reference-region
  masks) are written at subject level (`sub-<label>/anat/`) with no `ses` entity,
  from one T1w per subject, as PETPrep does. PETFit's pairing requires `ses` to
  match whenever both the tacs and the morph filename carry it, and the T1w may
  come from a different session than the PET, so a `ses` entity on the anat files
  would leave every cross-session PET without a morph file (dropped with only a
  warning). `tests/test_outputs_contract.py::test_session_pet_pairs_with_subject_level_anat`
  checks that a `ses-B` tacs file pairs with a ses-less morph file.
- Region names (TAC columns and the morph `name` column) come from the `name`
  column of the bundled LUTs and may contain `+` or other punctuation (for
  example `24a'` or `V2?`); readr and dplyr handle them. Whitespace and `/` are
  replaced by `_` when the LUTs are normalised. Reference-region names appear in
  the `label-<name>` file-name entity and are therefore restricted to
  alphanumerics by the species schema.
- monkeybiz's own quality-control layer adds a `Warnings` list (array of strings)
  to relevant sidecars for low-coverage regions (e.g. a segmentation region with
  too few PET-grid voxels to trust its mean). This key is monkeybiz-specific: no
  petfit function reads or expects `Warnings`, so it must be purely additive and
  never replace a field PETFit does read. It is also what explains a morph name without
  a TAC column (the subset rule under "Required TSV columns").
- The whole-brain TAC, `label-wholebrain_desc-preproc_tacs.tsv` (the
  mean inside `desc-brain_mask`, the values of the report's whole-brain figure), is a
  `*_tacs.tsv` with a `label` entity, so PETFit does pick it up: `create_tacs_morph_mapping`
  keeps it (`label = wholebrain`) and its `left_join` gives it no morph file (there is no
  `label-wholebrain_desc-ref_morph.tsv`), and `create_tacs_list` and
  `create_petfit_regions_files` list it as its own TAC description
  (`label-wholebrain_desc-preproc`) next to the reference regions. It is not a problem:
  nothing uses it unless a `petfit_regions.tsv` names that description, and then
  `combine_regions_from_files` stops at the missing morph file with a `warning()` ("Morph
  file not found: .../NA - skipping") and combines nothing from it, without affecting the
  other files. Its column `wholebrain` matches no atlas region, so it never enters an
  atlas combination. Checked with PETFit 0.1.3 on the synthetic end-to-end output: a
  `petfit_regions.tsv` naming both `label-wholebrain_desc-preproc` and
  `label-wholegm_desc-preproc` gives that one warning and a combined table with the
  `wholegm` region only. Its sidecar carries the nested `radioactivity.Units` like every
  monkeybiz TAC sidecar, so `detect_original_tac_units` reads `kBq/mL` when it happens to
  be the first file.
  The contract tests skip unpaired TAC files (`_paired`), so the file does not change
  them.
- The `tissue` TAC table, `desc-preproc_seg-tissue_tacs.tsv`, has the
  columns `GM`, `WM`, `CSF`, `vessels` and `wholebrain` (the last one the numbers of
  `label-wholebrain_desc-preproc_tacs.tsv`), and its `desc-preproc_seg-tissue_morph.tsv`
  the rows `GM`, `WM`, `CSF`, `vessels` and `wholebrain` (the brain-mask volume), so the
  subset rule holds: `wholebrain` is a morph name like the others. Its `index` is `n/a`
  (it is no label of the segmentation): readr reads the column as character, and no
  PETFit function reads `index` (see "Required TSV columns"). A `vessels` label with no
  voxel on the PET grid has no TAC column and is named in the sidecar `Warnings`; one
  absent from the T1w-space segmentation (a template without a vessel label, as the
  synthetic phantom's) has morph volume 0. When reused anatomy has a tissue `morph.tsv`
  without a `wholebrain` row, the coverage table has no `wholebrain` row and the TAC
  table gets no `wholebrain` column, so the rule still holds.
- The contract tests run on a monkeybiz output of the synthetic dataset (and on a
  PETPrep output when one is available to the tests): `tests/test_end_to_end_synthetic.py` checks its fresh output with
  `assert_contract(..., monkeybiz=True)`, and `pytest tests/test_outputs_contract.py`
  covers a kept one when `MONKEYBIZ_SYNTHETIC_OUT` points at it.
- Subjects whose anatomy is a surrogate (`--surrogate-anat`) carry `SurrogateAnatomy` (with `"Surrogate": true` and the donor) in every TAC and morph sidecar; PETFit ignores the field, so filter on it before pooling such subjects with MR-based ones.
