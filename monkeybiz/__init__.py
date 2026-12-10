"""monkeybiz: PETPrep-compatible PET preprocessing for macaques."""

import os

# Must run before anything imports nipype or petprep (otherwise they phone home).
os.environ.setdefault("NIPYPE_NO_ET", "1")
# A released petprep.config replaces warnings.warn with a function that rejects Python
# 3.12's ``skip_file_prefixes`` keyword, which matplotlib 3.11 passes on every warning, so
# any matplotlib warning (seaborn in PETPrep's confounds plot, for one) raises TypeError
# in every process that imported petprep. PETPREP_DEV=1 is the only switch that skips
# the replacement (petprep/config.py:122-139); set before petprep is imported, and
# inherited by Nipype's worker processes.
os.environ.setdefault("PETPREP_DEV", "1")

from importlib.metadata import PackageNotFoundError, version  # noqa: E402

try:
    __version__ = version("monkeybiz")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
