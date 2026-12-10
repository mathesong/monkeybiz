# Environment

monkeybiz runs in Python 3.12 with ANTs from conda-forge and PETPrep and its
Nipype-based workflow stack from PyPI. The container image
([containers.md](containers.md)) holds all of it, plus the few FreeSurfer and FSL
programs that `--hmc --hmc-engine freesurfer` calls. This page is for running monkeybiz
outside the container, from source.

## Versions

| Package | Version | Source |
| --- | --- | --- |
| Python | 3.12.14 | conda-forge |
| ANTs | 2.6.5 | conda-forge |
| petprep | 0.0.10 | PyPI |
| nipype | 1.12.0 | PyPI (petprep dependency) |
| niworkflows | 1.15.1 | PyPI (petprep dependency) |
| nireports | 26.0.0 | PyPI (petprep dependency) |
| templateflow | 25.1.2 | PyPI (petprep dependency) |
| pybids | 0.22.0 | PyPI (petprep dependency, imports as `bids`) |
| nibabel | 5.4.2 | PyPI (petprep dependency) |
| numpy | 2.5.3 | PyPI (petprep dependency) |
| pandas | 3.0.6 | PyPI (petprep dependency) |
| scipy | 1.18.1 | PyPI (petprep dependency) |
| scikit-image | 0.26.0 | PyPI (Otsu threshold of the head mask) |
| pyyaml | 6.0.3 | PyPI |
| jsonschema | 4.26.0 | PyPI (settings and species validation) |
| nitransforms | 24.1.2 | PyPI (pinned, see below) |
| smriprep | 0.19.3 | PyPI (pinned, see below) |
| pytest | 9.1.1 | PyPI (tests) |
| ruff | 0.16.9 | PyPI (linting) |

Optional, only for `--hmc --hmc-engine freesurfer`: FreeSurfer 7.4.1
(`mri_robust_template`, `mri_convert`, with a licence key) and FSL 6.0.7.7
(`fslmaths`). The default HMC engine (`--hmc-engine ants`) and everything else need
neither.

## Pinned nitransforms and smriprep

petprep 0.0.10, unpinned, resolves to nitransforms 25.1.0 and smriprep 0.20.0. With
that pair, petprep's own `ResampleSeries` interface (the node that applies the HMC or
identity transforms to the PET series) raises
`ValueError: shapes (4,4) and (1321,3) not aligned` on every call. nitransforms 24.1.2
does not have this bug, and petprep 0.0.10 only asks for `nitransforms>=24.1.1`.
smriprep 0.20.0 requires `nitransforms>=25`, so smriprep is pinned to 0.19.3, which
satisfies petprep's `smriprep>=0.19.2`. `environment.yml` and `pyproject.toml` both
carry these pins.

## Creating the environment

```bash
git clone https://github.com/mathesong/monkeybiz.git
cd monkeybiz
conda env create -f environment.yml
conda activate monkeybiz
pip install -e .
bash docker/fetch-templateflow.sh
```

`conda env create` makes the `monkeybiz` environment with the versions above.
`pip install -e .` installs monkeybiz itself (the `monkeybiz` command; the
`monkeybiz-docker` wrapper is a separate package, `pip install ./wrapper` or
`pip install monkeybiz-docker`). `docker/fetch-templateflow.sh` downloads the NMT v2 template (about 600 MB)
into TemplateFlow's cache (`~/.cache/templateflow`, or `$TEMPLATEFLOW_HOME`) and checks
every file against the pinned manifest; monkeybiz itself never uses the network.

If you upgrade petprep, its dependency resolution may pull other versions than the
ones pinned here; run the tests (`pytest`, and `pytest -m slow` for the ones that run
ANTs) after any upgrade.

## Environment variables

- `NIPYPE_NO_ET=1`: monkeybiz sets it itself before importing PETPrep or Nipype, which
  otherwise contact a telemetry server on import.
- `TEMPLATEFLOW_HOME`: where the template lives, if not in the default cache.
- `FS_LICENSE` (or `--fs-license-file`), `FREESURFER_HOME`, `FSLDIR` and
  `FSLOUTPUTTYPE=NIFTI_GZ`: only for `--hmc-engine freesurfer`. With an
  fslinstaller-managed FSL, put `$FSLDIR/share/fsl/bin` on `PATH`, not `$FSLDIR/bin`
  (the latter holds FSL's own Python, which would shadow the environment's).
