"""Native-space resampling of the dynamic PET (the one and only resampling of the series).

.. autofunction:: init_native_wf

PETPrep's ``init_pet_native_wf`` (``petprep.workflows.pet.fit``) is imported and returned
unchanged: ``validate_pet`` (niworkflows ``ValidateImage``) then ``petref_pet``
(PETPrep's ``ResampleSeries``: cubic B-spline, ``order=3``, ``mode='nearest'``, prefilter
on, float32 output), which applies the per-frame HMC transforms and writes the series on
the petref grid. That output is ``desc-preproc_pet`` in the derivatives.

With HMC off the transforms are identities and the petref grid is the raw PET grid, so the
output equals the input up to the spline interpolation at the knots (PETPrep tested it at
7e-4 on values up to 1000); the resampler accepts identity transforms, so
no copy fallback is needed and the series is resampled in both cases.

Inputs (``inputnode``): ``petref`` (the grid: ``petref`` of
:func:`~monkeybiz.workflows.pet.hmc.init_hmc_wf`), ``motion_xfm`` (its ``hmc_xforms``:
``Transform(PETORIG, PETREF)``, the only transform applied), ``pet_mask`` (unused by
PETPrep). Outputs (``outputnode``): ``pet_native`` (the resampled series, ``PETREF``
space), ``pet_minimal`` (the validated raw series), ``metadata`` (the sidecar
dictionary), ``motion_xfm`` (passed through).
"""

from __future__ import annotations

import os
from pathlib import Path

from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig

os.environ.setdefault("NIPYPE_NO_ET", "1")


def init_native_wf(
    cfg: MonkeybizConfig,
    *,
    pet_file: str | Path,
    omp_nthreads: int = 1,
    name: str = "pet_native_wf",
) -> pe.Workflow:
    """Build PETPrep's native resampling workflow for one PET series.

    ``init_pet_native_wf`` reads the sidecar through ``petprep.config.execution.layout``
    at build time, so ``monkeybiz.config.execution.layout`` must hold a ``BIDSLayout``
    that indexes ``pet_file`` (``monkeybiz.config.execution.init()`` builds it from
    ``bids_dir``); this function copies it over with
    :func:`monkeybiz.config.populate_petprep_config` before building.

    Args:
        cfg: Loaded configuration. Nothing in it changes this workflow: the
            interpolation is PETPrep's (kept for the same signature as the other PET
            workflows).
        pet_file: The raw PET file.
        omp_nthreads: Processes for ``ResampleSeries`` (``--omp-nthreads``).
        name: Workflow name.

    Returns:
        PETPrep's workflow (see the module docstring for its fields).
    """
    from monkeybiz import config

    if config.execution.layout is None:
        raise RuntimeError(
            "monkeybiz.config.execution.layout is not set; PETPrep's init_pet_native_wf "
            "reads the PET sidecar through it (run config.execution.init() first)"
        )
    config.populate_petprep_config()
    from petprep.workflows.pet.fit import init_pet_native_wf

    return init_pet_native_wf(pet_series=[str(pet_file)], omp_nthreads=omp_nthreads, name=name)
