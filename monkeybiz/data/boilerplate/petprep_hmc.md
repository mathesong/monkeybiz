<!--
Source: PETPrep 0.0.10 (https://github.com/nipreps/petprep), copied from the installed
package. PETPrep releases its generated boilerplate under CC0
(petprep/workflows/base.py lines 291-297).

The resampling __postdesc__ of PETPrep's PET workflow, petprep/workflows/pet/base.py
lines 182-188, word for word; only the line breaks inside the paragraph are removed, so
that it pastes as one paragraph. It is the only PETPrep paragraph monkeybiz keeps: the
PET preamble, the reference-region sentences and the HMC paragraph are monkeybiz's own
text (pet.md; docs/deviations-from-petprep.md, "Citation boilerplate").
-->

## Resampling (PET workflow `__postdesc__`)

All resamplings can be performed with *a single interpolation step* by composing all the pertinent transformations (i.e. head-motion transform matrices and co-registrations to anatomical and output spaces). Gridded (volumetric) resamplings were performed using `nitransforms`, configured with cubic B-spline interpolation.
