# Containers

monkeybiz is published as a Docker image, `mathesong/monkeybiz` on Docker Hub (tags
`latest` and one per release, such as `v0.0.1`; platform `linux/amd64`), which also
converts to an Apptainer (Singularity) image for clusters. The image holds everything a
run needs: Python and the pinned PETPrep stack, ANTs, the NMT v2 template and the few
FreeSurfer and FSL programs that PETPrep's own head motion correction calls. A container
never needs network access. Head motion correction (`--hmc`) runs with ANTs by default
(`--hmc-engine ants`) and needs nothing else; only `--hmc-engine freesurfer` needs your
FreeSurfer licence key.

The simplest way to run the image is `monkeybiz-docker`, a small wrapper installed with
pip. Docker itself, Apptainer, and building the image yourself are described below.

## Get the image

```
docker pull mathesong/monkeybiz:latest
```

or a fixed release, so that a whole study runs on one version:

```
docker pull mathesong/monkeybiz:v0.0.1
```

`monkeybiz-docker` offers to pull the image the first time it runs, so this step is
optional with the wrapper.

## Run with `monkeybiz-docker`

### Install

```
pip install monkeybiz-docker
```

`monkeybiz-docker` needs Python 3.9 or later and Docker, nothing else; it does not
install monkeybiz itself. `monkeybiz-docker --version` prints its version and, when the
image is present, the version of monkeybiz in the image.

### Use

`monkeybiz-docker` takes monkeybiz's own command line, mounts the folders and files it
names and runs the image, in the style of `petprep-docker`:

```
monkeybiz-docker BIDS_DIR BIDS_DIR/derivatives/monkeybiz participant \
    --participant-label 01 -w WORK_DIR --nprocs 8 --omp-nthreads 4 --hmc
```

It runs:

```
docker run --rm --network none --platform linux/amd64 -u UID:GID \
    -v BIDS_DIR:/data:ro -v BIDS_DIR/derivatives/monkeybiz:/out -v WORK_DIR:/work \
    mathesong/monkeybiz:latest /data /out participant -w /work \
    --participant-label 01 --nprocs 8 --omp-nthreads 4 --hmc
```

- The BIDS dataset is mounted read-only at `/data`, the output folder at `/out`, the
  working folder (`-w`) at `/work`. The output and working folders are created first, so
  they belong to you.
- The container runs as you (`-u` with your user and group ids; `--user` to change it)
  and always with `--network none`.
- No configuration file is needed: the species of each animal comes from the dataset's
  `participants.tsv` and every setting has a built-in default. The settings file
  (`--config study.json`) and a custom species definition (`--species-file
  my_species.yaml`) are mounted read-only under `/configs` (as `config.json` and
  `species.yaml`); `--species cynomolgus` (a bundled name) passes through. So are
  `--bids-filter-file` and the `--anat-derivatives` study folders (read-only, under
  `/anat_derivatives`). A file named on the command line that does not exist is
  reported before Docker starts.
- The example settings file in the repository's `examples/` folder (the built-in
  defaults spelled out, [examples/README.md](../examples/README.md)) is not in the image.
  Copy it, edit it and name it on the command line; the wrapper mounts it:

  ```
  monkeybiz-docker BIDS_DIR OUT_DIR participant -w WORK_DIR --config study.json
  ```

  Every key is documented in [usage.md](usage.md#every-setting).
- `--fs-license-file FILE` (or `$FS_LICENSE`) mounts your FreeSurfer licence key, needed
  only with `--hmc --hmc-engine freesurfer`. Without one, nothing is mounted, and
  monkeybiz stops at once with a message if the run needs it.
- `-e VAR VALUE` sets an environment variable in the container, for example
  `-e ANTS_RANDOM_SEED 42`.
- `--templateflow-home DIR` uses your own TemplateFlow folder instead of the bundled
  one, for example a copy of `tpl-NMT31Sym` with an extra atlas your species definition
  names. File paths inside a custom species definition (a custom atlas LUT, for example)
  must be paths inside the container; putting the file in this folder and naming it as
  `/opt/templateflow-user/<file>` works.
- `-i IMAGE` picks another image (default `mathesong/monkeybiz:latest`), for example
  `-i mathesong/monkeybiz:v0.0.1` or a local build. `--shell` opens bash in the image
  instead of monkeybiz.
- `--print-command` prints the `docker run` command without running it (it needs
  neither Docker nor the image).
- Every other monkeybiz flag goes to monkeybiz unchanged. `monkeybiz-docker --help`
  lists them all, with monkeybiz's own help and defaults, after the wrapper's options:
  `--participant-label`, `--ct-starts`, `--surrogate-subjects`, `--seg` and the rest. A
  mistyped flag or a value outside a flag's choices is reported before Docker starts.
  Arguments after a bare `--` are passed on unchecked, for an image newer than the
  wrapper.
- `-d/--derivatives` folders are mounted read-only under `/derivatives`.

Before a run, the wrapper checks that Docker works and that the image is present. When
it is not, it asks whether to download it (`docker pull`); without a terminal to ask on,
as in a batch job, it downloads it. `--skip-image-check` skips this.

### Update check

Neither pip nor Docker tells you when a newer version is out, so `monkeybiz-docker`
checks for you. When a newer wrapper or monkeybiz image is available, it prints how to
update, for example:

```
A newer monkeybiz image is available (v0.0.2; you have v0.0.1). Update it with: docker pull mathesong/monkeybiz:latest
```

It never updates anything itself: a study part way through its analysis may need to
finish on the version it started with. The check asks PyPI and Docker Hub at most once
a day (the answers are saved in `~/.cache/monkeybiz-docker/update_check.json`, or under
`$XDG_CACHE_HOME`), waits at most a few seconds, and stays silent without a network, as
on most cluster compute nodes. The image is checked only when you run the default
`mathesong/monkeybiz:latest`.

To turn the check off, pass `--no-update-check`, or set `MONKEYBIZ_NO_UPDATE_CHECK=1` in
your environment.

## Run with Docker directly

```
docker run --rm --network none -u $(id -u):$(id -g) \
    -v BIDS_DIR:/data:ro -v OUT_DIR:/out -v WORK_DIR:/work \
    mathesong/monkeybiz:latest /data /out participant -w /work --nprocs 8
```

Mount every file you name yourself and give its path inside the container, for example
`-v $PWD/study.json:/configs/config.json:ro` and `--config /configs/config.json`. With
`--hmc-engine freesurfer`, also `-v ~/license.txt:/opt/freesurfer/license.txt:ro`.

## Run with Apptainer

Build the Apptainer image from Docker Hub (no Docker needed):

```
apptainer build monkeybiz.sif docker://mathesong/monkeybiz:latest
```

or with `apptainer build monkeybiz.sif apptainer/build.def`, the same with a run script
and labels spelled out (its comments show how to build from a local Docker image
instead). The build takes a few minutes and needs temporary space of about twice the
image size; set `APPTAINER_TMPDIR` and `APPTAINER_CACHEDIR` to a large disk if `/tmp` is
small. Then:

```
apptainer run --containall --net --network none \
    -B BIDS_DIR:/data:ro -B OUT_DIR:/out -B WORK_DIR:/work \
    monkeybiz.sif /data /out participant -w /work --nprocs 8 --omp-nthreads 4 --hmc
```

(with `--hmc-engine freesurfer`, also `-B ~/license.txt:/opt/freesurfer/license.txt:ro`;
with a settings file, also `-B study.json:/configs/config.json:ro` and `--config
/configs/config.json`)

`--containall` keeps the host's home folder and environment out of the container (the
image's `TEMPLATEFLOW_HOME`, `PATH` and so on then apply unchanged); `--net --network
none` needs no special privileges. Pass environment variables with `--env VAR=VALUE`.
The image's `MONKEYBIZ_DOCKER_TAG` carries over, so `dataset_description.json` records
the Docker tag the Apptainer image was built from.

## The FreeSurfer licence key

The image never contains a FreeSurfer licence key, and must not: the key is personal
(free, from <https://surfer.nmr.mgh.harvard.edu/registration.html>). Only head motion
correction with the FreeSurfer engine (`--hmc --hmc-engine freesurfer`) needs it; the
default ANTs engine does not. Mount yours read-only at `/opt/freesurfer/license.txt`,
where FreeSurfer and monkeybiz look for it; `monkeybiz-docker` does this for you from
`--fs-license-file` or `$FS_LICENSE`.

## Build the image yourself

From the root of the repository:

```
docker build -f docker/Dockerfile --platform linux/amd64 -t monkeybiz:dev .
```

and run it with `monkeybiz-docker -i monkeybiz:dev ...` (the update check then leaves the
image alone). The build downloads the conda packages, the Python packages and the
template (network is needed at build time only), and needs PETPrep's image
`ghcr.io/nipreps/petprep:0.0.10` (about 30 GB, pulled on first use) as the source of the
FreeSurfer and FSL programs. On a 32-core workstation a build from scratch (PETPrep's
image already pulled) takes about 15 minutes, almost all of it fetching the template file
by file. Rebuilding after a change to monkeybiz's own code takes seconds (the
environment and template layers come from the cache).

To record the image tag in the outputs' `dataset_description.json`
(`GeneratedBy.Container`), pass it at build time, for example `--build-arg
MONKEYBIZ_DOCKER_TAG=dev`.

### Two variants: with or without FreeSurfer and FSL

The build argument `WITH_FREESURFER` chooses what goes into the image. The published
image is the default variant.

| Variant | Build | Head motion correction | Licence | Size |
|---|---|---|---|---|
| `WITH_FREESURFER=1` (default) | `docker build -f docker/Dockerfile -t monkeybiz:dev .` | `--hmc-engine ants` (default) and `--hmc-engine freesurfer` | only for `--hmc-engine freesurfer` | 2.76 GB |
| `WITH_FREESURFER=0` | `docker build -f docker/Dockerfile --build-arg WITH_FREESURFER=0 --build-arg MONKEYBIZ_DOCKER_TAG=dev-ants -t monkeybiz:dev-ants .` | `--hmc-engine ants` only | never | 2.65 GB |

The FreeSurfer-free image leaves out `/opt/freesurfer` and `/opt/fsl` (and their licence
texts): 112 MB less, and it redistributes neither FreeSurfer nor FSL. Asked for `--hmc
--hmc-engine freesurfer`, monkeybiz in that image stops at once with a message naming
the missing programs. The label `org.monkeybiz.with-freesurfer` and the variable
`MONKEYBIZ_WITH_FREESURFER` in the image say which variant it is. The TemplateFlow layer
comes before the FreeSurfer layers, so the two variants share it: after one of them is
built, the other takes seconds.

## Publishing a release (maintainers)

1. Set the same version in `pyproject.toml`, `wrapper/monkeybiz_docker/_version.py` and
   `CITATION.cff` (`tests/test_versions.py` checks that they agree), and commit.
2. `docker login`, then `docker/build_and_push.sh`. It builds the image from the
   committed tree (it refuses uncommitted changes unless `--allow-dirty`), tags it
   `mathesong/monkeybiz:v<VERSION>` and `mathesong/monkeybiz:latest`, records the version
   and git revision in the image's OCI labels and in `MONKEYBIZ_DOCKER_TAG`, pushes both
   tags (`--no-push` to build only) and prints the digest. `IMAGE=...` overrides the
   repository name.
3. `wrapper/publish.sh` builds the `monkeybiz-docker` sdist and wheel, checks them with
   `twine check` and uploads them to PyPI (`--test` for TestPyPI). It needs `pip install
   build twine` and a PyPI API token (in `~/.pypirc`, or `TWINE_USERNAME=__token__` and
   `TWINE_PASSWORD=pypi-...`), and refuses a version that is already on the index.
4. Tag the release in git: `git tag -a v<VERSION> -m "monkeybiz <VERSION>"` and
   `git push origin v<VERSION>`.

## Size

| Part | Size (uncompressed) |
|---|---|
| Ubuntu 22.04 base, `libgomp1`, `libgfortran5`, `micromamba` | 100 MB |
| Conda environment (`environment.yml`: Python 3.12, PETPrep 0.0.10 and its stack) | 1.9 GB |
| of which ANTs 2.6.5 and ITK (conda-forge) | 330 MB |
| FreeSurfer 7.4.1 subset (`/opt/freesurfer`; `WITH_FREESURFER=1` only) | 30 MB |
| FSL subset (`/opt/fsl`; `WITH_FREESURFER=1` only) | 82 MB |
| TemplateFlow `tpl-NMT31Sym` (`/opt/templateflow`) | 640 MB |
| monkeybiz | 2 MB |
| **Docker image** (`WITH_FREESURFER=1`; `WITH_FREESURFER=0`: 2.65 GB) | **2.76 GB** |
| **Apptainer image** (`monkeybiz.sif`, compressed) | **0.93 GB** |

For comparison, PETPrep's own image is 30 GB, 24 GB of it the full FreeSurfer
installation.

## What is in the image

- **Python.** One conda environment, `/opt/conda/envs/monkeybiz`, created from
  `environment.yml` exactly as for a local installation (the same pinned versions,
  including `nitransforms==24.1.2` and `smriprep==0.19.3`; see
  [environment.md](environment.md)), then monkeybiz itself. `pip check` passes.
- **ANTs 2.6.5** from conda-forge, in the same environment.
- **FreeSurfer 7.4.1, two programs** (`WITH_FREESURFER=1`). monkeybiz calls FreeSurfer
  only through PETPrep's head motion correction (`--hmc --hmc-engine freesurfer`):
  `mri_convert` splits the frames and converts the reference, `mri_robust_template`
  estimates the motion; none of the other PETPrep workflows monkeybiz imports calls
  FreeSurfer. `docker/freesurfer-trim.sh` copies the two programs out of PETPrep
  0.0.10's image (so they are the builds PETPrep was released with) with the shared
  libraries they link against (all system libraries, listed in
  `/opt/freesurfer/SYSTEM_LIBS.txt` and installed from Ubuntu), plus `build-stamp.txt`
  (the version shown in the report), the setup scripts, the colour table and the licence
  texts. `/opt/freesurfer/SUBSET.txt` lists every file kept. There is no `recon-all`, and
  the subjects directory (`SUBJECTS_DIR`, which Nipype's FreeSurfer interfaces read) is
  empty.
- **FSL, one program** (`WITH_FREESURFER=1`). `fslmaths` smooths and thresholds the
  frames before motion estimation with the FreeSurfer engine. `docker/binary-subset.sh`
  copies it out of PETPrep's image with its shared libraries (FSL's own libraries,
  OpenBLAS, the GCC runtime), which it finds through its `$ORIGIN/../lib` search path, so
  nothing is added to the system library path. `FSLOUTPUTTYPE=NIFTI_GZ`.
- **TemplateFlow.** `tpl-NMT31Sym` in `/opt/templateflow`, fetched at build time with
  `docker/fetch-templateflow.sh`, reduced to the files listed in
  `monkeybiz/data/templateflow/MANIFEST.json` and checked file by file against it;
  `TEMPLATEFLOW_AUTOUPDATE=0`. It includes the CHARM and SARM atlases; the D99 atlas,
  which TemplateFlow distributes with the template, is not included.
- **Licence notices** in `/opt/licenses`: monkeybiz, PETPrep, the FreeSurfer Software
  License Agreement with the notices of the code compiled into it, FSL's licence, ANTs'
  licence (from the conda package), the template's `LICENSE` and `README.md`, and
  [third-party-licenses.md](third-party-licenses.md). The licences of the Python packages
  are in their `dist-info` folders.

The build fails if any of the FreeSurfer or FSL programs lacks a library, if they do not
run, or if a `license.txt` ends up in the image; with `WITH_FREESURFER=0` it fails if any
FreeSurfer or FSL program is in the image.

## Checking an image

- `docker run --rm --network none mathesong/monkeybiz:latest --version` prints the
  monkeybiz version; `--help` prints monkeybiz's help.
- `docker inspect --format '{{json .Config.Labels}}' mathesong/monkeybiz:latest` shows
  the version and git revision the image was built from.
- `docker run --rm --entrypoint ls mathesong/monkeybiz:latest /opt/freesurfer/license.txt`
  must fail (no licence in the image). The image's entry point is `monkeybiz`, so
  `--entrypoint ls` is needed.
- `pytest -m slow tests/test_container_image.py tests/test_container_synthetic.py` (with
  `MONKEYBIZ_IMAGE` naming the image, default `mathesong/monkeybiz:latest`, and
  `FS_LICENSE` set) checks the points above, then runs `monkeybiz-docker` on the
  synthetic dataset with `--hmc` and with HMC off, then `group` on a copy, all with
  `--network none`, and applies the checks of the host end-to-end test to the
  container's outputs.

## Licensing of the image

monkeybiz itself is Apache-2.0. The image also redistributes:

- the FreeSurfer programs `mri_convert` and `mri_robust_template` under the FreeSurfer
  Software License Agreement, and FSL's `fslmaths` under the FSL licence (free for
  non-commercial use; commercial use needs a licence from Oxford University Innovation).
  The `WITH_FREESURFER=0` variant redistributes neither;
- ANTs under Apache-2.0;
- the NMT v2 symmetric template (`tpl-NMT31Sym`) with its CHARM and SARM atlases, in the
  public domain (CC0 1.0); please cite them as the template's `README.md` asks.

The D99 atlas is not included. All licence texts are in `/opt/licenses` in the image;
[third-party-licenses.md](third-party-licenses.md) lists every component.
