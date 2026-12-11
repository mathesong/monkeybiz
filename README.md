# monkeybiz

An *experimental* new BIDS app for preprocessing of PET, MR (and CT) data from 
macaques. 
The tool has not been extensively validated yet, and should be used with care.
This tool is fundamentally based on [PETPrep](https://github.com/nipreps/petprep), but adapted
for macaque brain.

## What it is

monkeybiz is a [BIDS app](https://bids-apps.neuroimaging.io/) that takes a BIDS dataset
of dynamic PET, T1w MRI and (preferably) CT of macaques and produces motion-corrected
PET, regional time-activity curves (TACs), regional volumes and a QC report per animal.
The outputs have the same names and layout as [PETPrep](https://github.com/nipreps/petprep)'s
as it is based on the [BIDS PET Preprocessing Derivatives BEP](https://bids.neuroimaging.io/extensions/beps/bep_023.html),
so [PETFit](https://github.com/mathesong/petfit) reads them unchanged for kinetic
modelling. 

## How it relates to PETPrep

Monkeybiz:

- **imports PETPrep's PET-side workflows** unchanged (head motion correction, native
  resampling, TAC extraction, confounds, reportlets, methods text);
- **reimplements the anatomical side with ANTs** against the NMT v2 symmetric macaque
  template (`tpl-NMT31Sym` from TemplateFlow), with the CHARM and SARM atlases and a
  subject tissue segmentation (Atropos);
- **registers the PET to the T1w with a same-session CT** when there is one: the CT
  starts the registration and checks the result independently;
- follows PETPrep's flag names, file names, report structure and working-directory
  layout, and deviates only where PETPrep's approach cannot apply to macaques. 
  Every deviation is listed with its reason in
  [docs/deviations-from-petprep.md](docs/deviations-from-petprep.md).

## Installation

monkeybiz runs in a container that holds everything it needs (ANTs, PETPrep, the NMT v2
template) and runs without network access. The easiest way to run it is the
`monkeybiz-docker` wrapper, which takes the same command line as `monkeybiz` and writes
the `docker run` command (mounts, user, no network) for you:

```
pip install monkeybiz-docker
docker pull mathesong/monkeybiz:latest
```

On a cluster without Docker, build an Apptainer image instead:

```
apptainer build monkeybiz.sif docker://mathesong/monkeybiz:latest
```

`monkeybiz-docker` tells you, at most once a day, when a newer wrapper or image is
available; `--no-update-check` or `MONKEYBIZ_NO_UPDATE_CHECK=1` turns this off. A
FreeSurfer licence is only needed with `--hmc --hmc-engine freesurfer`.
[docs/containers.md](docs/containers.md) describes Docker, Apptainer and the wrapper in
detail.

## Quick start

```
monkeybiz-docker /data/mystudy /data/mystudy/derivatives/monkeybiz participant \
    --participant-label 01 -w /scratch/monkeybiz_work --nprocs 8 --omp-nthreads 4 \
    --dry-run
```

The positional arguments are the BIDS dataset, the output folder and `participant`;
`-w` is a scratch folder for intermediate files, outside the BIDS dataset. Leave out
`--participant-label` to process every animal. `--dry-run` shows which sessions will be
processed and which skipped, and why; drop it to run. Then, for the whole study:

```
monkeybiz-docker /data/mystudy /data/mystudy/derivatives/monkeybiz group
```

writes the group QC table.

No configuration file is needed: the species of each animal is read from the `species`
column of the dataset's `participants.tsv` (`Macaca fascicularis` or `Macaca mulatta`),
and every processing setting has a built-in default. Every option is described in
[docs/usage.md](docs/usage.md) and by `monkeybiz-docker --help`.

## What you get

- `sub-<label>/anat/`: the preprocessed T1w, brain mask, tissue segmentation, the
  transforms to and from the template, every atlas and reference region in T1w space,
  and `morph.tsv` tables of regional volumes.
- `sub-<label>/ses-<label>/pet/`: the motion-corrected dynamic PET on its own grid, the
  PET reference, the atlases and reference regions on the PET grid, `tacs.tsv` tables
  (in kBq/mL; one per atlas, one per reference region and a whole-brain TAC),
  `coverage.tsv` tables, confounds, and every transform.
- `sub-<label>.html`: the subject report, with every warning, the QC numbers and the
  figures needed to check each step.
- `group.tsv` and `group.html`: one row per session, problem sessions first.

`morph.tsv` volumes are anatomical (T1w-space) volumes, while `tacs.tsv` values are
means over the same regions on the coarser PET grid; the `coverage.tsv` tables say how
different the two are. [docs/outputs.md](docs/outputs.md) describes every file,
and [docs/reports.md](docs/reports.md) how to read the reports, with a triage checklist.

## Head motion correction is off by default

Monkeybiz does not run head motion correction unless asked. 
It still writes identity motion transforms, a PET reference
and a confounds file with zero motion columns, so the outputs look the same either way.
Turn it on with `--hmc` (and tune it with PETPrep's `--hmc-fwhm`, `--hmc-start-time` and
related flags). By default it runs PETPrep's robust-template procedure with ANTs
(`--hmc-engine ants`), which needs neither FreeSurfer nor FSL; `--hmc-engine freesurfer`
runs PETPrep's own HMC, which needs FreeSurfer, FSL and a FreeSurfer licence
(`--fs-license-file` or `FS_LICENSE`).

With HMC off, monkeybiz still measures head drift: a few frames spread over the scan are
registered to the PET reference, and a brain displaced by more than about one PET voxel
(`motion_check.max_displacement_mm`) is reported in the Summary and the group table as
an advisory (a counted warning above `motion_check.warn_displacement_mm`). Rerun with
`--hmc` if small regions matter.

## Configuration

Two things configure a run, and neither needs a file for the default case:

- **The species** of each animal is read from the `species` column of
  `participants.tsv` (`--species auto`, the default): `Macaca fascicularis` is the
  bundled `cynomolgus` definition, `Macaca mulatta` `rhesus` (template, atlases,
  reference regions, plausibility ranges). An animal whose species is missing or unknown
  is skipped with a logged reason. `--species cynomolgus` forces one species for the run,
  `--species-file FILE` loads a custom definition.
- **The settings** (head motion correction, PET reference, CT handling,
  coregistration, QC thresholds) have built-in defaults. The flags that change per
  measurement (`--hmc`, `--hmc-fwhm`, `--petref`, `--twa-window`, `--coreg-dof`,
  `--t1w-orientation`, `--ct-starts`, ...) are on the command line; everything else can
  be set in one optional JSON file, `--config FILE.json`, grouped as in
  [monkeybiz/conf/schema/settings.schema.json](monkeybiz/conf/schema/settings.schema.json):

  ```
  {"petref": {"strategy": "twa-window", "window_min": [0, 10]}, "coreg_contrast_min": 1.2}
  ```

  A flag given on the command line wins over the file, which wins over the default.
  [examples/settings_example.json](examples/settings_example.json) is a worked example
  ([examples/README.md](examples/README.md) explains it).

The defaults were tuned on macaque data. Values marked VERIFY in the settings schema and
the species definitions should be checked for your tracer and scanner;
[docs/usage.md](docs/usage.md#a-new-tracer-injection-protocol-or-scanner) lists which
ones matter most.

The effective settings are written to `logs/settings-<checksum>.json`, and the species
definition, the config file and the settings are recorded with their checksums in every
sidecar and in the report. See [docs/usage.md](docs/usage.md#configuration).

## Atlases and reference regions

Regional TACs and volumes are produced for the CHARM atlas (cortex, levels 1 to 6 from
coarse to fine), the SARM atlas (subcortex, levels 1 to 6) and the subject's tissue
segmentation. The defaults are `CHARM2`, `SARM2` and `tissue`; `--seg` chooses others.
[docs/atlases.md](docs/atlases.md) explains how to choose a level and shows the region
hierarchy. The default reference regions are cerebellar grey matter, whole-brain grey
matter, a centrum semiovale approximation and low-spill white matter (white matter with
little estimated grey-matter spill-in, for a PET resolution set with `--lowspillwm-fwhm`);
`--ref-mask-name` chooses among them (see
[docs/usage.md](docs/usage.md#choosing-atlases-and-reference-regions)).

## Reusing anatomy across studies, and anatomy-only runs

The same animals are often scanned in many studies with the same MR image. With
`--anat-derivatives /data/OLDSTUDY`, monkeybiz recognises a T1w it has processed before
by its image content (not by subject label, which may differ between studies) and copies
that anatomy instead of recomputing it. A subject with a T1w and no PET gets its
anatomy processed; `--anat-only` does this for every subject, for example to prepare the
anatomy of animals ahead of their PET studies. Animals without any T1w are skipped with
a logged reason. See [docs/usage.md](docs/usage.md#reusing-anatomical-derivatives-across-studies).

## Before you rely on the results

- The coregistration contrast check catches gross failures only. Sessions without a CT
  carry a warning because nothing checks their coregistration independently: look at
  the PET-on-T1w panel of their report.
- The centrum semiovale reference region is small after erosion; check its size and the
  smoothness of its TAC in the report, and compare it with the larger low-spill white
  matter region (`lowspillwm`), whose PET resolution (`--lowspillwm-fwhm`, 3 mm by
  default) should be your scanner's (see
  [docs/reports.md](docs/reports.md#rough-reference-tac)).
- A late activity that rises over the scan is expected after a bolus infusion
  (`ModeOfAdministration: bolus-infusion`); monkeybiz does not check for it.
- Runs are not bitwise reproducible (multi-threaded ANTs steps); small differences
  between runs are expected.

## Documentation

- [docs/containers.md](docs/containers.md): Docker, Apptainer and the `monkeybiz-docker`
  wrapper.
- [docs/usage.md](docs/usage.md): inputs, the command, skip rules, the species and
  settings, working directory, anatomy reuse, every flag.
- [docs/atlases.md](docs/atlases.md): the CHARM and SARM atlases and how to choose a
  level.
- [docs/surrogate.md](docs/surrogate.md): how to make a surrogate MR for a subject with a
  PET and a CT but no MR, step by step.
- [docs/outputs.md](docs/outputs.md): every output file, units and sidecar fields.
- [docs/reports.md](docs/reports.md): the subject report, the group table and a triage
  checklist.
- [docs/troubleshooting.md](docs/troubleshooting.md): when an anatomical step did not
  work, which settings and flags to change on a rerun.
- [docs/deviations-from-petprep.md](docs/deviations-from-petprep.md): what monkeybiz does
  differently from PETPrep, and why.
- [docs/petfit-contract.md](docs/petfit-contract.md): what PETFit reads.
- [docs/environment.md](docs/environment.md): the software environment.
- [docs/third-party-licenses.md](docs/third-party-licenses.md): licences and citations.
- [docs/template-inventory.md](docs/template-inventory.md): the NMT v2 files used.

## Development

To install from source (Linux), create the conda environment and install the package in
editable mode:

```
git clone https://github.com/mathesong/monkeybiz.git
cd monkeybiz
conda env create -f environment.yml
conda activate monkeybiz
pip install -e .
bash docker/fetch-templateflow.sh
```

The last step downloads the NMT v2 template into TemplateFlow's cache
(`~/.cache/templateflow`, or `$TEMPLATEFLOW_HOME`) and checks every file against the
pinned manifest; monkeybiz itself never uses the network. `pytest` runs the fast tests;
`pytest -m slow` runs the ones that need ANTs and minutes of compute. The flag reference
in `docs/usage.md` is generated by `python scripts/gen_cli_docs.py`.
[docs/environment.md](docs/environment.md) lists the software versions.

## Licence and citation

monkeybiz is released under the Apache License 2.0. When you publish results, paste the
methods text from `logs/CITATION.md` of your output folder and cite the references in
`logs/CITATION.bib` (PETPrep, ANTs, NMT v2, CHARM, SARM and others); see
[docs/third-party-licenses.md](docs/third-party-licenses.md). To cite monkeybiz itself,
use [CITATION.cff](CITATION.cff).

## Committing changes and making a release

Before committing, run the checks:

```
pytest
ruff check .
python -m pytest wrapper/tests
```

If you changed a command-line flag, a setting or a species definition, regenerate the
flag reference with `python scripts/gen_cli_docs.py` and the wrapper's copy of the flags
(what `monkeybiz-docker --help` shows) with `python scripts/gen_wrapper_options.py`; if
you changed the atlas tables, regenerate the atlas page with
`python scripts/gen_atlas_docs.py`. The tests fail when any of these is out of date.

### Version numbers

The version is written by hand in three files, which must always agree:

| File | Line |
|---|---|
| `pyproject.toml` | `version = "0.0.1"` |
| `wrapper/monkeybiz_docker/_version.py` | `__version__ = "0.0.1"` |
| `CITATION.cff` | `version: 0.0.1` |

`tests/test_versions.py` fails if they differ, and both release scripts below refuse to
run if the first two differ. Everything else follows from `pyproject.toml`:
`monkeybiz --version` reads the installed package (reinstall with `pip install -e .` after
a change), and the image tags (`v<version>` and `latest`), the image's version label and
`GeneratedBy.Container` in the outputs are set by the build script. The `0.0.10` found in
many files is PETPrep's version, not monkeybiz's.

### Making a release

1. Change the version in the three files above and commit.
2. Build the image and push it to Docker Hub (needs `docker login`):

   ```
   docker/build_and_push.sh
   ```

   It refuses to run with uncommitted changes. `--no-push` builds and tags only.
3. Upload the `monkeybiz-docker` wrapper to PyPI (needs `pip install build twine` and a
   PyPI API token in `~/.pypirc`):

   ```
   wrapper/publish.sh --test   # TestPyPI first, optional
   wrapper/publish.sh
   ```

   It refuses to upload a version that is already on PyPI.
4. Tag the release and push the tag:

   ```
   git tag -a v0.0.2 -m "monkeybiz 0.0.2"
   git push origin v0.0.2
   gh release create v0.0.2
   ```

Release the wrapper with the image even when only one of them changed, so that both
carry the same version. `monkeybiz-docker` tells its users, at most once a day, when a
newer wrapper or image is out.
