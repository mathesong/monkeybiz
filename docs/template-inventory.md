# tpl-NMT31Sym template inventory

Pinned, checksummed inventory of the NIMH Macaque Template v2, symmetric variant
(`tpl-NMT31Sym`), fetched from TemplateFlow for use as monkeybiz's standard space.
Every file name below is copied verbatim from the fetched tree; the species definitions
copy their file stems from here.

- Source: TemplateFlow S3 (`https://templateflow.s3.amazonaws.com/tpl-NMT31Sym`),
  fetched with `templateflow` Python client 25.1.2 via `templateflow.api.get('NMT31Sym')`
  (no filters, so every file under the template was fetched).
- Total files: 905. Total size: 636,493,011 bytes (about 636 MB, of which 831 files
  are small `.label.gii` surface-ROI files for CHARM regions and 44 are the volumetric
  NIfTI files monkeybiz uses).
- Pinning mechanism: `monkeybiz/data/templateflow/MANIFEST.json` lists every file's
  relative path, byte size and sha256. TemplateFlow 25.x serves `tpl-NMT31Sym` directly
  from S3 rather than a versioned git-annex dataset, so there is no single "commit" to
  pin; the per-file sha256 manifest is the pin of record. `verify.py` checks a
  TemplateFlow home against this manifest with no network access.
- Upstream identity (from `template_description.json`): `Identifier: NMT31Sym`,
  `Name: The NIMH Macaque Template v2 (NMT v2)`, `Species: Macaca mulatta`,
  `License: Public Domain`. `template_description.json` does **not** contain a
  `Resolutions` field for this template, so the res-index to mm mapping below comes
  from the NIfTI headers, cross-checked against the bundled `README.md` prose
  ("The default NMT v2 is provided at 0.25 mm isotropic resolution ... a 'low-res'
  0.5 mm isotropic version").

## 1. Resolution index to voxel size mapping

| res index | voxel size (mm, isotropic) | shape (i, j, k) | orientation | axis-aligned affine |
|---|---|---|---|---|
| `res-1` | 0.25 | 400 x 400 x 300 | RAS | yes (each affine row/column has exactly one non-zero entry) |
| `res-2` | 0.5  | 128 x 156 x 100 | RAS | yes |

Confirmed by loading `tpl-NMT31Sym_res-1_T1w.nii.gz` and `tpl-NMT31Sym_res-2_T1w.nii.gz`
with nibabel and reading `header.get_zooms()` and `img.affine`; every other volumetric
file at a given `res-<n>` shares that shape and voxel size. The species definitions use
`registration_res_index: 2` and `atlas_res_index: 2` (0.5 mm) for the registrations and
for the atlases and tissue priors warped onto the T1w.

Affine example (`res-2` T1w):

```
[[ 0.5   0.    0.  -31.75  ]
 [ 0.    0.5   0.  -27.625 ]
 [ 0.    0.    0.5  -7.875 ]
 [ 0.    0.    0.    1.    ]]
```

Every volumetric file (44 of 44 `.nii.gz`) has an axis-aligned, diagonal
affine (no oblique rotation) at both resolutions.

## 2. T1w templates and brain mask

All files exist at both `res-1` (0.25 mm) and `res-2` (0.5 mm); only the `res-1` name
is shown for brevity except where noted, replace `res-1` with `res-2` for the
low-resolution copy.

| content | file stem (`res-1`) | dtype | notes |
|---|---|---|---|
| T1w template (full head) | `tpl-NMT31Sym_res-1_T1w.nii.gz` | int16 | the default, non-skull-stripped template |
| T1w template, skull-stripped | `tpl-NMT31Sym_res-1_desc-brain_T1w.nii.gz` | int16 | README's `_SS.nii.gz`; already masked by the brain mask below |
| Brain mask | `tpl-NMT31Sym_res-1_desc-brain_mask.nii.gz` | uint8 | binary, 1 = brain |
| Hemisphere mask | `tpl-NMT31Sym_res-1_desc-hemi_mask.nii.gz` | uint8 | 1 = right hemisphere, 2 = left hemisphere (determined empirically: at `res-2`, mean R-axis voxel index for value 1 is 86.4 vs 40.4 for value 2, and the affine's i-axis increases toward R) |

At `res-2` the corresponding stems are `tpl-NMT31Sym_res-2_T1w.nii.gz`,
`tpl-NMT31Sym_res-2_desc-brain_T1w.nii.gz`, `tpl-NMT31Sym_res-2_desc-brain_mask.nii.gz`,
`tpl-NMT31Sym_res-2_desc-hemi_mask.nii.gz`.

## 3. Tissue segmentation

**No probabilistic tissue maps (probseg) are shipped for NMT v2.** Only a single
categorical 5-class segmentation and one binary cortical-GM mask exist:

| content | file stem (`res-1`) | dtype |
|---|---|---|
| 5-class tissue segmentation | `tpl-NMT31Sym_res-1_desc-tissue_dseg.nii.gz` | uint8 |
| Cortical grey matter mask | `tpl-NMT31Sym_res-1_desc-GM_mask.nii.gz` | uint8 (binary) |

Probabilistic tissue maps (`label-GM_probseg` and so on) do not exist in `tpl-NMT31Sym`;
AFNI's NMT v2 documentation confirms that they were provided for NMT v1 but not for
NMT v2. monkeybiz therefore treats `desc-tissue_dseg` as the only prior available from the
template (used categorically, or one-hot/smoothed into pseudo-probseg if a continuous
prior is wanted for Atropos), and there is no separate WM or CSF mask file at all
(only the combined `desc-tissue_dseg` and the GM-only `desc-GM_mask`).

`desc-tissue_dseg.nii.gz` has no accompanying LUT/JSON sidecar in the fetched tree.
Its label values were **not** taken from AFNI's documentation (which does not state
them either) but derived empirically from the shipped masks themselves, at `res-2`:

| dseg value | voxel count (res-2, whole volume) | evidence | inferred class |
|---|---|---|---|
| 0 | 1,275,101 | background | background |
| 1 | 98,447 | 100% of `desc-ventricles_mask==1` voxels have this value | CSF |
| 2 | 310,091 | 99.1% of `desc-GM_mask==1` voxels have this value | cortical grey matter (GM) |
| 3 | 135,130 | 63.6% of `desc-cerebellum_mask==1` voxels have this value (cerebellum is mostly non-cortical/subcortical-style grey matter by this scheme) | subcortical / non-cortical grey matter (scGM) |
| 4 | 176,904 | 35.0% of `desc-cerebellum_mask==1` voxels have this value (cerebellar white matter) and it is the remaining large class inside `desc-brain_mask` | white matter (WM), cerebral and cerebellar combined |
| 5 | 1,127 | very small, sparse voxel count consistent with a vascular label | blood vessels (BV), residual/rare |

This value scheme (1 CSF, 2 cortical GM, 3 scGM, 4 WM, 5 BV) also matches a plausible
public description of NMT v2's "5-class tissue segmentation (CSF, GM, subcortical GM,
WM, blood vessels)" found via web search, but that description could not be verified
against a primary documentation source with certainty, so the table above (derived
directly from the shipped files, ground truth) is the basis to trust, not the web
description alone.

The Atropos priors are GM = dseg values {2, 3} (cortical and subcortical grey),
WM = {4} and CSF = {1}. Value 5 becomes the subject segmentation's own `vessels` label
(4), warped from the template and taken out of the Atropos classes
(`species.template.tissue_priors.vessels`; 131 mm3 inside the res-2 brain mask).

## 4. CHARM atlas (6-level cortical hierarchy)

Per-level 3D dseg files exist at both resolutions, plus one 4D/5D "all levels" file.

| level | file stem (`res-1`) | LUT file | LUT rows (excl. header) |
|---|---|---|---|
| 1 (lobes) | `tpl-NMT31Sym_res-1_atlas-CHARM_desc-level1_dseg.nii.gz` | `tpl-NMT31Sym_atlas-CHARM_desc-level1_dseg.tsv` | 4 |
| 2 | `tpl-NMT31Sym_res-1_atlas-CHARM_desc-level2_dseg.nii.gz` | `tpl-NMT31Sym_atlas-CHARM_desc-level2_dseg.tsv` | 17 |
| 3 | `tpl-NMT31Sym_res-1_atlas-CHARM_desc-level3_dseg.nii.gz` | `tpl-NMT31Sym_atlas-CHARM_desc-level3_dseg.tsv` | 37 |
| 4 | `tpl-NMT31Sym_res-1_atlas-CHARM_desc-level4_dseg.nii.gz` | `tpl-NMT31Sym_atlas-CHARM_desc-level4_dseg.tsv` | 56 |
| 5 | `tpl-NMT31Sym_res-1_atlas-CHARM_desc-level5_dseg.nii.gz` | `tpl-NMT31Sym_atlas-CHARM_desc-level5_dseg.tsv` | 92 |
| 6 (finest) | `tpl-NMT31Sym_res-1_atlas-CHARM_desc-level6_dseg.nii.gz` | `tpl-NMT31Sym_atlas-CHARM_desc-level6_dseg.tsv` | 139 |
| all levels (4D/5D stack, NOT a plain 3D volume) | `tpl-NMT31Sym_res-1_atlas-CHARM_dseg.nii.gz` (shape `400x400x300x1x6`) | `tpl-NMT31Sym_atlas-CHARM_dseg.tsv` (master LUT, all 246 labels across all levels) | 246 |

The per-level files (`desc-levelN_dseg`) are plain 3D volumes and are what
`antsApplyTransforms --interpolation GenericLabel` should be pointed at.
`tpl-NMT31Sym_res-1_atlas-CHARM_dseg.nii.gz` is a 5D file (dims 4 and 5 are `1` and
`6`, i.e. the 6 CHARM levels stacked along the 5th dimension, matching the README's
"4D volume of all 6 CHARM levels" description) and needs a sub-volume selected before
it can be used as an ordinary label image; prefer the per-level files.

LUT columns (all CHARM tsvs, tab-separated, header present):
`Index`, `Abbreviation`, `Full_Name`, `First_Level`, `Last_Level` (the level range in
which that label id is valid/appears).

Example rows (master `tpl-NMT31Sym_atlas-CHARM_dseg.tsv`):

```
Index  Abbreviation  Full_Name                First_Level  Last_Level
1      Frontal       Frontal_Lobe             1            1
2      ACgG          anterior_cingulate_gyrus 2            2
4      area_32       area_32                  4            6
251    CbCx          cerebellar_cortex        3            3   (in the SARM master LUT, see below; CHARM has no cerebellar labels)
```

CHARM has no cerebellum, brainstem or ventricle labels at any level (it is a purely
cerebral-cortex hierarchy); those structures come from SARM or the dedicated masks.

## 5. SARM atlas (6-level subcortical hierarchy)

Same per-level/master-file pattern as CHARM.

| level | file stem (`res-1`) | LUT file | LUT rows (excl. header) |
|---|---|---|---|
| 1 | `tpl-NMT31Sym_res-1_atlas-SARM_desc-level1_dseg.nii.gz` | `tpl-NMT31Sym_atlas-SARM_desc-level1_dseg.tsv` | 5 |
| 2 | `tpl-NMT31Sym_res-1_atlas-SARM_desc-level2_dseg.nii.gz` | `tpl-NMT31Sym_atlas-SARM_desc-level2_dseg.tsv` | 15 |
| 3 | `tpl-NMT31Sym_res-1_atlas-SARM_desc-level3_dseg.nii.gz` | `tpl-NMT31Sym_atlas-SARM_desc-level3_dseg.tsv` | 35 |
| 4 | `tpl-NMT31Sym_res-1_atlas-SARM_desc-level4_dseg.nii.gz` | `tpl-NMT31Sym_atlas-SARM_desc-level4_dseg.tsv` | 70 |
| 5 | `tpl-NMT31Sym_res-1_atlas-SARM_desc-level5_dseg.nii.gz` | `tpl-NMT31Sym_atlas-SARM_desc-level5_dseg.tsv` | 167 |
| 6 (finest) | `tpl-NMT31Sym_res-1_atlas-SARM_desc-level6_dseg.nii.gz` | `tpl-NMT31Sym_atlas-SARM_desc-level6_dseg.tsv` | 206 |
| all levels (4D/5D stack) | `tpl-NMT31Sym_res-1_atlas-SARM_dseg.nii.gz` (shape `400x400x300x1x6`) | `tpl-NMT31Sym_atlas-SARM_dseg.tsv` (master LUT, 318 labels) | 318 |

Same warning as CHARM: use the per-level files for `antsApplyTransforms`, not the
5D master file.

LUT columns: same as CHARM (`Index`, `Abbreviation`, `Full_Name`, `First_Level`,
`Last_Level`).

Example rows relevant to the brainstem/cerebellum region (master
`tpl-NMT31Sym_atlas-SARM_dseg.tsv`):

```
Index  Abbreviation  Full_Name                   First_Level  Last_Level
1      tel           telencephalon               1            1
74     di            diencephalon                1            1
163    Mid           midbrain                    2            2
205    Pons          pons                        2            2
241    Cb            cerebellum                  2            2
242    wmCB          cerebellar_white_matter      3            4
251    CbCx          cerebellar_cortex           3            3
280    Med           medulla                     2            2
```

## 6. Other masks

| content | file stem (`res-1`) | dtype | values |
|---|---|---|---|
| Cerebellum mask | `tpl-NMT31Sym_res-1_desc-cerebellum_mask.nii.gz` | uint8 | binary, 1 = cerebellum (whole structure, GM+WM) |
| Ventricles mask | `tpl-NMT31Sym_res-1_desc-ventricles_mask.nii.gz` | uint8 | binary, 1 = ventricular CSF (README: "mask of **some** of the ventricles", not necessarily every ventricular compartment) |

## 7. Candidate labels for the reference-region and semiovale recipes

Quoted verbatim from the LUTs.

**Cerebellar grey matter.**
- SARM master LUT (`tpl-NMT31Sym_atlas-SARM_dseg.tsv`), row `251	CbCx
  cerebellar_cortex	3	3` (SARM level 3): this **exists** and is the best candidate
  for cerebellar grey matter, i.e. `atlas: SARM3 (or SARM level >= 3), index: 251`.
- SARM also separately has `245	DCb	deep_cerebellar_nuclei	3	4` (also grey matter,
  but a distinct, much smaller structure: the deep cerebellar nuclei, not cortex).
- CHARM has no cerebellar labels at any level.
- Alternative (data-derived, not a LUT label): intersect `desc-tissue_dseg == 3`
  (scGM, section 3 above) with `desc-cerebellum_mask == 1`; this recovered 37,472 of
  58,919 cerebellum-mask voxels at `res-2` (63.6%), consistent with SARM's `CbCx`
  region reflecting mostly the same tissue.

**Whole cerebellum.**
- Dedicated mask file `desc-cerebellum_mask.nii.gz` (section 6): the simplest, most
  direct answer, already a binary whole-cerebellum mask at both resolutions.
- SARM master LUT row `241	Cb	cerebellum	2	2` (SARM level 2) is the equivalent
  atlas label.

**Lateral ventricles.**
- No CHARM or SARM label is named "ventricle" or "lateral ventricle" at any level
  (a grep for "ventric" across every CHARM/SARM LUT only matches unrelated
  hypothalamic/thalamic structures whose names happen to contain "paraventricular").
- The only ventricle-specific asset is the dedicated `desc-ventricles_mask.nii.gz`
  (section 6), and per the README this covers only "some of the ventricles", not
  necessarily split into left/right lateral ventricle compartments. There is **no**
  label distinguishing "lateral" ventricles from other ventricular CSF in the shipped
  atlases; `desc-ventricles_mask` is the only available candidate, with the caveat
  above.

**Brainstem.**
- No CHARM or SARM label is named "brainstem" at any level; there is **no single
  brainstem label**.
- SARM level 1 splits the brainstem across three separate developmental divisions:
  `162	mes	mesencephalon	1	1` (midbrain), `204	met	metencephalon	1	1` (pons +
  cerebellum), `279	myel	myelencephalon	1	1` (medulla). `met` includes the
  cerebellum, so it is not usable alone.
- SARM level 2 gives cleaner, cerebellum-free parts: `163	Mid	midbrain	2	2`,
  `205	Pons	pons	2	2`, `280	Med	medulla	2	2`. The best brainstem candidate is
  therefore the **union of SARM level-2 indices 163, 205 and 280** (midbrain + pons +
  medulla); this must be built downstream as a combined mask, since no single index
  covers it.

**Cerebral white matter.**
- No CHARM or SARM label is named "cerebral white matter"; SARM only has
  `242	wmCB	cerebellar_white_matter	3	4`, which is cerebellar (not cerebral) WM.
- The only source of a whole-brain WM label is the tissue segmentation,
  `desc-tissue_dseg == 4` (section 3), which is WM for the **whole brain, cerebral
  and cerebellar combined** (confirmed empirically: 35.0% of `desc-cerebellum_mask`
  voxels carry value 4). To restrict to cerebral (non-cerebellar) WM, downstream must
  intersect `desc-tissue_dseg == 4` with the logical complement of
  `desc-cerebellum_mask`; there is no ready-made "cerebral-only" WM file or label.

**Supratentorial cerebrum (for the semiovale recipe).**
- SARM level 1 gives the cleanest anatomical division: `1	tel	telencephalon	1	1`
  and `74	di	diencephalon	1	1` are the two supratentorial divisions (excluding
  `mes`/`met`/`myel`, the brainstem+cerebellum divisions). "Cerebrum" strictly is
  `tel` (telencephalon) alone; "supratentorial" in the clinical sense (cerebrum +
  diencephalon, i.e. everything above the tentorium cerebelli) is `tel` union `di`.
  Report both: `SARM1 index 1 (tel)` for cerebrum only, `SARM1 indices {1, 74}` for
  the broader supratentorial definition. The bundled semiovale recipe uses neither (see
  below).
- CHARM's level 1 (`Frontal`, `Parietal`, `Temporal`, `Occipital`) covers only the
  cerebral cortex lobes, not the full telencephalon (excludes basal ganglia, etc.), so
  it under-covers "supratentorial cerebrum" if used alone.
- Measured: SARM level 1 `tel` holds only about 4 % of the template WM (7302 of
  176904 `desc-tissue_dseg == 4` voxels at res-2); neither SARM nor CHARM labels the
  cerebral white matter, so `tel` cannot restrict a WM recipe. The bundled species
  layers give the semiovale recipe no `cerebrum`; the superior cut (above the template
  ventricle-mask top, z index 64 at res-2, where the cerebellum ends at 50) already keeps
  only supratentorial tissue.

## 8. Verification

`monkeybiz/data/templateflow/verify.py` provides `verify_manifest(tf_home,
manifest_path=MANIFEST.json)` which reads the manifest, checks every listed file
exists at the expected relative path under `tf_home`, and compares byte size and
sha256, with no network access. `docker/fetch-templateflow.sh` fetches
`tpl-NMT31Sym` via the Python API and then runs `verify.py`, exiting non-zero on the
first problem set. `tests/test_template_manifest.py` exercises the verification logic
on a temporary directory (default `pytest` run, no template files needed) and has one
`slow`-marked test that runs the real manifest against the real TemplateFlow home
when it is present.
