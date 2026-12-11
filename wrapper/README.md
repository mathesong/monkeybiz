# monkeybiz-docker

`monkeybiz-docker` runs [monkeybiz](https://github.com/mathesong/monkeybiz), PETPrep-compatible
PET preprocessing for macaques, in its Docker image `mathesong/monkeybiz`. It takes monkeybiz's
own command line, mounts the folders and files it names into the container, and passes every
other argument through unchanged. `monkeybiz-docker --help` lists every monkeybiz flag with its
documentation, and a mistyped flag is reported before Docker starts. It has no dependencies
beyond Python 3.9 or later and Docker.

## Installation

```bash
pip install monkeybiz-docker
```

Docker must be installed and running (`docker info` checks this). The image is published for
`linux/amd64`. The first run offers to download it (`docker pull mathesong/monkeybiz:latest`).

## Usage

```bash
monkeybiz-docker BIDS_DIR OUTPUT_DIR participant [options]
```

For example:

```bash
monkeybiz-docker /data/study /data/study/derivatives/monkeybiz participant \
  --participant-label 01 -w /scratch/monkeybiz_work --nprocs 8
```

runs

```bash
docker run --rm --network none --platform linux/amd64 -u UID:GID \
  -v /data/study:/data:ro -v /data/study/derivatives/monkeybiz:/out \
  -v /scratch/monkeybiz_work:/work \
  mathesong/monkeybiz:latest /data /out participant -w /work --participant-label 01 --nprocs 8
```

The wrapper mounts the BIDS dataset (read-only), the output folder, the working folder (`-w`),
the settings file (`--config`), a custom species definition (`--species-file`),
`--bids-filter-file`, the study folders of `--anat-derivatives`, an extra TemplateFlow folder
(`--templateflow-home`) and the FreeSurfer licence (`--fs-license-file`, or `$FS_LICENSE`). The
licence is needed only for head motion correction with the FreeSurfer engine
(`--hmc --hmc-engine freesurfer`); the default ANTs engine needs none. The container runs as
you, so the outputs belong to you, and without network access.

More examples:

```bash
# Head motion correction (off by default), with a settings file
monkeybiz-docker BIDS_DIR OUT_DIR participant --hmc --config settings.json

# Group reports
monkeybiz-docker BIDS_DIR OUT_DIR group

# Show the docker command without running it (needs no Docker)
monkeybiz-docker BIDS_DIR OUT_DIR participant --print-command

# A specific release of the image, and the versions in use
monkeybiz-docker BIDS_DIR OUT_DIR participant -i mathesong/monkeybiz:v0.0.1
monkeybiz-docker --version
```

`monkeybiz-docker --help` lists the wrapper's own options and then every monkeybiz flag, by
monkeybiz's argument groups, with its help text and default: selecting subjects
(`--participant-label`, `--session-label`), anatomy reuse and surrogates
(`--anat-derivatives`, `--surrogate-subjects`), CT registration (`--ct-starts rotated`),
atlases (`--seg CHARM3`), head motion correction and the rest. A mistyped flag, or a value
outside a flag's choices, is reported before Docker starts. Arguments after a bare `--` are
passed to monkeybiz unchecked, for an image newer than the wrapper.

## Updates

Neither pip nor Docker tells you when a newer version is out, so `monkeybiz-docker` checks for
you. When a newer wrapper or monkeybiz image is available, it prints how to update:

```text
A newer monkeybiz image is available (v0.0.2; you have v0.0.1). Update it with: docker pull mathesong/monkeybiz:latest
```

It never updates anything itself: a study part way through its analysis may need to stay on
the version it started with.

The check asks PyPI and Docker Hub at most once a day (the answer is saved in
`~/.cache/monkeybiz-docker/`), waits at most a few seconds, and stays silent when there is no
network. The image is only checked when you use the default `mathesong/monkeybiz:latest`. To
turn the check off, use `--no-update-check` or set `MONKEYBIZ_NO_UPDATE_CHECK=1`.

## Documentation

Containers, Apptainer and the wrapper:
<https://github.com/mathesong/monkeybiz/blob/main/docs/containers.md>. Everything else about
monkeybiz: <https://github.com/mathesong/monkeybiz>.

## Licence

Apache-2.0. The image bundles third-party software and a template under their own licences
(listed in the image under `/opt/licenses` and in the monkeybiz repository).
