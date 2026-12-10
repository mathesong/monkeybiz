# Third-party licences

monkeybiz is released under the Apache License 2.0 (`LICENSE` at the root of the
repository). It imports, calls or reads the software and data below, which keep their
own licences. monkeybiz does not copy or modify their source; the TemplateFlow template
is downloaded once at installation and verified against a pinned manifest.

| Component | Used for | Licence | Where the licence and attribution text live |
|---|---|---|---|
| [PETPrep](https://github.com/nipreps/petprep) 0.0.10 | The PET-side workflows (HMC, native resampling, PET reference, TACs, confounds), reportlets and the resampling paragraph of the methods text | Apache-2.0 | `petprep-0.0.10.dist-info/licenses/LICENSE` in the environment's `site-packages`; cite as in `logs/CITATION.md` of every run |
| [ANTs](https://github.com/ANTsX/ANTs) 2.6.5 (conda-forge) | All anatomical processing, registrations and label resampling | Apache-2.0 | `pkgs/ants-2.6.5-*/info/licenses/COPYING.txt` in the conda installation |
| [FreeSurfer](https://surfer.nmr.mgh.harvard.edu/) 7.4.1 | Head motion correction with `--hmc-engine freesurfer` only (`mri_robust_template`, `mri_convert`, called by PETPrep) | FreeSurfer Software License Agreement (free, registration required) | <https://surfer.nmr.mgh.harvard.edu/fswiki/FreeSurferSoftwareLicense> |
| [FSL](https://fsl.fmrib.ox.ac.uk/) 6.0.7.7 | Head motion correction with `--hmc-engine freesurfer` only (`fslmaths`, called by PETPrep) | FSL Licence (free for non-commercial use; commercial use needs a licence from Oxford University Innovation) | `$FSLDIR/LICENCE.FSL` |
| [Nipype](https://github.com/nipy/nipype) 1.12.0 | Workflow engine | Apache-2.0 | `nipype-1.12.0.dist-info/licenses/LICENSE` |
| [NiWorkflows](https://github.com/nipreps/niworkflows) 1.15.1 | Derivative sinks, reportlet interfaces | Apache-2.0 | `niworkflows-1.15.1.dist-info/licenses/LICENSE` |
| [NiReports](https://github.com/nipreps/nireports) 26.0.0 | Report assembly | Apache-2.0 (a vendored part MIT) | `nireports-26.0.0.dist-info/licenses/` |
| [sMRIPrep](https://github.com/nipreps/smriprep) 0.19.3 | Installed as a PETPrep dependency | Apache-2.0 | `smriprep-0.19.3.dist-info/` |
| [TemplateFlow client](https://github.com/templateflow/python-client) 25.1.2 | Locating the template files | Apache-2.0 | `templateflow-25.1.2.dist-info/licenses/LICENSE` |
| PyBIDS, NiBabel, NiTransforms | BIDS queries, image and transform input and output | MIT | their `dist-info` folders |
| NMT v2 symmetric template (`tpl-NMT31Sym`) | Template for brain extraction, normalisation and tissue priors | Public domain (TemplateFlow's `template_description.json`: "Public Domain"; `LICENSE`: CC0 1.0 Universal) | `$TEMPLATEFLOW_HOME/tpl-NMT31Sym/LICENSE` and `README.md`; cite Jung et al. (2021) |
| CHARM (Cortical Hierarchy Atlas of the Rhesus Macaque) | Cortical atlas, levels 1 to 6 | Distributed with `tpl-NMT31Sym` under the same terms | The template's `README.md` asks for Jung et al. (2021) |
| SARM (Subcortical Atlas of the Rhesus Macaque) | Subcortical atlas, levels 1 to 6; the cerebellar grey matter reference region | Distributed with `tpl-NMT31Sym` under the same terms | The template's `README.md` asks for Hartig et al. (2021) |

In the container image ([containers.md](containers.md)) the licence and attribution texts above
are collected under `/opt/licenses`: monkeybiz, PETPrep, the FreeSurfer Software License
Agreement with the notices of the code compiled into FreeSurfer, FSL's `LICENCE.FSL`,
ANTs' `COPYING.txt`, the template's `LICENSE` and `README.md`, and this page. The image
carries only the FreeSurfer programs `mri_convert` and `mri_robust_template` and the FSL
program `fslmaths`.

The full references for NMT v2, CHARM, SARM and Atropos are in
`monkeybiz/data/boilerplate/monkeybiz.bib` and in the `logs/CITATION.bib` of every run,
next to PETPrep's own references (fMRIPrep, Nipype, ANTs, N4, TemplateFlow and
`mri_robust_template`, as cited by the text). Please cite them, and paste the methods text from
`logs/CITATION.md` (or the report's Methods section), when you publish results made
with monkeybiz. The TemplateFlow licence terms above are those of the NMT v2 bundle in
TemplateFlow; CHARM and SARM obtained from elsewhere (for example from AFNI) come
with that source's terms.

## The FreeSurfer licence key

FreeSurfer needs a licence key file, which is free but personal: register at
<https://surfer.nmr.mgh.harvard.edu/registration.html> and you receive a `license.txt`.
monkeybiz never ships a key, and none may be added to the repository or to a container
image. Give yours with `--fs-license-file /path/to/license.txt` or the `FS_LICENSE`
environment variable. The key is only read when head motion correction runs with
FreeSurfer (`--hmc --hmc-engine freesurfer`); with HMC off (the default) or with the
default ANTs engine, FreeSurfer is not called.
