"""niworkflows' and PETPrep's reportlet interfaces with the figure guard.

The report workflows use these subclasses instead of the originals, so that a failing
figure gives a placeholder panel and a ``warnings.json`` entry instead of a crashed run
(:class:`~monkeybiz.interfaces.reports.FigureGuard`). Each adds the
guard's two inputs (``figure``, ``warnings_file``) and changes nothing else:

* :class:`SafeShowMaskRPT`: niworkflows ``SimpleShowMaskRPT`` (brain mask over the T1w);
* :class:`SafeBeforeAfterRPT`: niworkflows ``SimpleBeforeAfterRPT`` (PETPrep's
  ``desc-coreg_pet`` flicker);
* :class:`SafeMotionPlot`: PETPrep's ``MotionPlot`` (``desc-hmc_pet``, output
  ``svg_file``).

A separate module because importing PETPrep takes seconds, and the group report, which
imports :mod:`monkeybiz.interfaces.reports`, needs none of this.
"""

from __future__ import annotations

from niworkflows.interfaces.reportlets.masks import SimpleShowMaskRPT
from niworkflows.interfaces.reportlets.registration import SimpleBeforeAfterRPT
from petprep.interfaces.motion import MotionPlot

from monkeybiz.interfaces.reports import FigureGuard, _GuardInputSpec


class _SafeShowMaskInputSpec(_GuardInputSpec, SimpleShowMaskRPT.input_spec):
    pass


class SafeShowMaskRPT(FigureGuard, SimpleShowMaskRPT):
    """niworkflows ``SimpleShowMaskRPT`` that never fails (:class:`FigureGuard`)."""

    input_spec = _SafeShowMaskInputSpec


class _SafeBeforeAfterInputSpec(_GuardInputSpec, SimpleBeforeAfterRPT.input_spec):
    pass


class SafeBeforeAfterRPT(FigureGuard, SimpleBeforeAfterRPT):
    """niworkflows ``SimpleBeforeAfterRPT`` that never fails (:class:`FigureGuard`)."""

    input_spec = _SafeBeforeAfterInputSpec


class _SafeMotionPlotInputSpec(_GuardInputSpec, MotionPlot.input_spec):
    pass


class SafeMotionPlot(FigureGuard, MotionPlot):
    """PETPrep's ``MotionPlot`` that never fails (:class:`FigureGuard`)."""

    input_spec = _SafeMotionPlotInputSpec
    _figure_field = "svg_file"

