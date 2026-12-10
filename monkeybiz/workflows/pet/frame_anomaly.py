"""Late-frame check on the whole-brain mean: a frame that jumps from the local trend.

.. autofunction:: frame_anomaly_node
.. autofunction:: analyse_late_frames

A truncated frame (the acquisition stopped early but ``FrameDuration`` says otherwise), a
corrupt reconstruction or a frame from another scan shows as a jump of the mean activity
of the whole brain against the local trend of the late frames, where the kinetics change
slowly.

The whole-brain mean per frame is the whole-brain TAC: PETPrep's reference-TAC workflow
run on the T1w brain mask carried onto the PET grid (``desc-brain_mask``), in
:func:`~monkeybiz.workflows.pet.tacs.init_wholebrain_tac_wf`, which also writes it (at
``--level full``) as ``label-wholebrain_desc-preproc_tacs.tsv``. :func:`frame_anomaly_check`
reads that table (PETPrep's, in the PET units), converts it to kBq/mL (``TAC_UNITS``) as
the TAC file is converted, so ``brain_mean`` holds the numbers of the TAC file, and
:func:`analyse_late_frames` checks the late frames (midpoint at least
``settings.late_frames.after_s`` after ``InjectionStart``, the origin of
``petref.window_min`` too; from ``TimeZero``, with a warning, when the sidecar lacks
``InjectionStart``, :func:`~monkeybiz.utils.metadata.injection_start_s`):

* **Step check** (schedule-aware, leave-one-out). Each late frame is compared with the
  value predicted at its midpoint by a straight line in log space (an exponential),
  least-squares fitted over the time of up to two unflagged late frames on each side of
  it (the frame itself left out; at the ends of the window the other side tops the
  neighbours up to four): an interpolation inside the late window, an extrapolation at
  its ends, so the first and last late frames are checked too. So that one bad
  neighbour cannot make a good frame look bad, the prediction is the one closest to the
  frame among the fit over all neighbours and the fits leaving one neighbour out. The
  relative residual ``m / pred - 1`` above ``settings.late_frames.max_step_frac``
  (absolute value) flags a frame. Flagging is iterative: the frame with the largest
  residual above the tolerance is flagged, the residuals are recomputed without it, and
  so on until none is above; a bad frame therefore does not drag its neighbours with it.
  A frame with fewer than two unflagged late neighbours is not checked, and with fewer
  than :data:`MIN_LATE_FRAMES_FOR_STEP_CHECK` (4) late frames the step check is not run
  at all (``step_check``: ``"not run: fewer than 4 late frames"``). The step from
  the last frame before the late window to the first late frame (``boundary_step_frac``)
  is recorded only: that pair may straddle a schedule gap or the end of the early
  kinetics.

There is no late-rise check: a late whole-brain mean that rises is expected after a
bolus infusion (``ModeOfAdministration: bolus-infusion``) and is not a data problem in
itself.

``qc_json`` (``frame_anomaly.json``, stage ``frame_anomaly`` of ``qc.json``): ``after_s``,
``injection_start_s`` (the origin of ``after_s``, s from ``TimeZero``),
``max_step_frac``, ``prediction`` (the rule above, in words), ``units`` (of
``brain_mean``: kBq/mL, or the PET ``Units`` when they cannot be
converted), ``step_check`` (``"run"``, or why not),
``frames`` (every frame: 1-based ``frame``, ``mid_time_s``, ``brain_mean``, ``late``,
``step_frac`` (relative change from the previous frame, null for the first),
``predicted`` and ``residual_frac`` (late frames with at least two unflagged late
neighbours, from the final pass, else null)), ``boundary_step_frac`` and
``flagged_frames`` (1-based, in the order flagged). ``warnings_json``: at most one
warning (stage ``frame_anomaly``), plus the build-time notes.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.conf import MonkeybizConfig
from monkeybiz.utils.metadata import TAC_UNITS, injection_start_s, units_scale

#: Fewer usable late frames than this and the step check is not run (recorded as
#: ``step_check`` in the QC): with three, the outer frames are predicted from the middle
#: one alone, so a corrupt middle frame gets an innocent outer frame flagged first. A
#: classification rule, not a scanner or tracer number.
MIN_LATE_FRAMES_FOR_STEP_CHECK = 4
#: The step-check rule as recorded in ``frame_anomaly.json`` (``prediction``).
PREDICTION_RULE = (
    "leave-one-out log-linear least-squares fit of the whole-brain mean over up to two "
    "unflagged late frames on each side (four in all at the window ends), the closest of "
    "that fit and the fits leaving one neighbour out, at the frame midpoint; the frame "
    "with the largest residual above the tolerance is flagged and the fits repeated"
)


def analyse_late_frames(
    mid_times_s: list,
    means: list,
    after_s: float,
    max_step_frac: float,
    injection_start_s: float = 0.0,
) -> dict:
    """The step check of the whole-brain means (module docstring).

    Args:
        mid_times_s: Frame midpoints (s from TimeZero), one per frame.
        means: The whole-brain mean of each frame (None when the mask is empty).
        after_s: Late frames have a midpoint at least this many seconds after
            ``injection_start_s``.
        max_step_frac: Tolerance of the relative residual from the prediction.
        injection_start_s: ``InjectionStart`` (s from TimeZero), the origin of ``after_s``.

    Returns:
        The QC fields of ``frame_anomaly.json`` except ``after_s``, the tolerance and the
        units: ``frames``, ``step_check``, ``boundary_step_frac`` and ``flagged_frames``,
        plus ``flagged_residuals`` (``{frame: residual}``).
    """
    import math

    mids = [float(t) for t in mid_times_s]
    vals = [None if m is None else float(m) for m in means]
    late = [t - float(injection_start_s) >= float(after_s) for t in mids]
    usable = [i for i, m in enumerate(vals) if late[i] and m is not None and m > 0]
    flagged: list[int] = []  # 0-based, in the order flagged

    def fit(pts: list[int], at: float) -> float:
        x = [mids[j] for j in pts]
        y = [math.log(vals[j]) for j in pts]
        xm, ym = sum(x) / len(x), sum(y) / len(y)
        sxx = sum((a - xm) ** 2 for a in x)
        slope = sum((a - xm) * (b - ym) for a, b in zip(x, y, strict=True)) / sxx if sxx else 0
        return math.exp(ym + slope * (at - xm))

    def predict(i: int) -> float | None:
        """Leave-one-out log-linear fit over up to two unflagged late neighbours per side
        (topped up to four from the other side at the ends of the window), made robust to
        one bad neighbour: the prediction closest to the frame among the fit over all of
        them and the fits leaving one of them out (at least two points each)."""
        pool = [j for j in usable if j != i and j not in flagged]
        before, after = [j for j in pool if j < i], [j for j in pool if j > i]
        nb, na = min(2, len(before)), min(2, len(after))
        nb, na = min(len(before), 4 - na), min(len(after), 4 - nb)
        pts = before[len(before) - nb:] + after[:na]
        if len(pts) < 2:
            return None
        subsets = [pts] + ([[j for j in pts if j != k] for k in pts] if len(pts) > 2 else [])
        preds = [fit(sub, mids[i]) for sub in subsets]
        return min(preds, key=lambda p: abs(vals[i] / p - 1.0))

    step_check = "run"
    if len(usable) < MIN_LATE_FRAMES_FOR_STEP_CHECK:
        step_check = f"not run: fewer than {MIN_LATE_FRAMES_FOR_STEP_CHECK} late frames"
    while step_check == "run":
        worst, worst_res = None, float(max_step_frac)
        for i in usable:
            if i in flagged:
                continue
            pred = predict(i)
            if pred is not None and abs(vals[i] / pred - 1.0) > worst_res:
                worst, worst_res = i, abs(vals[i] / pred - 1.0)
        if worst is None:
            break
        flagged.append(worst)

    frames, residuals = [], {}
    for i, (t, m) in enumerate(zip(mids, vals, strict=True)):
        prev = vals[i - 1] if i > 0 else None
        step = m / prev - 1.0 if m is not None and prev is not None and prev > 0 else None
        predicted = predict(i) if i in usable and step_check == "run" else None
        residual = None if predicted is None else m / predicted - 1.0
        if i in flagged:
            residuals[i + 1] = residual
        frames.append({"frame": i + 1, "mid_time_s": t, "brain_mean": m, "late": late[i],
                       "step_frac": step, "predicted": predicted,
                       "residual_frac": residual})  # fmt: skip
    first_late = next((i for i, x in enumerate(late) if x), None)
    boundary = frames[first_late]["step_frac"] if first_late else None

    return {
        "frames": frames,
        "step_check": step_check,
        "boundary_step_frac": boundary,
        "flagged_frames": [i + 1 for i in flagged],
        "flagged_residuals": residuals,
    }


# Re-executed by Nipype from its source: builtin annotations only, imports in the body.
def frame_anomaly_check(
    timeseries: str,
    after_s: float,
    max_step_frac: float,
    injection_start_s: float = 0.0,
    notes: list | None = None,
    scale: float = 1.0,
    units: str | None = None,
) -> tuple:
    """Write ``frame_anomaly.json`` and its warnings (module docstring; Function node).

    Args:
        timeseries: The whole-brain TAC as PETPrep's reference-TAC workflow writes it
            (``frame_start``, ``frame_end`` and one region column, in the PET units).
        after_s: Late frames have a midpoint at least this many seconds after
            ``injection_start_s``.
        max_step_frac: Tolerance of the step check.
        injection_start_s: ``InjectionStart`` (s from TimeZero).
        notes: Warnings decided at build time (``InjectionStart`` missing).
        scale: Factor from the PET units to ``units``, as the TAC file applies it.
        units: The units of ``brain_mean`` after ``scale``.
    """
    import json
    import os

    import pandas as pd

    from monkeybiz.workflows.pet.frame_anomaly import PREDICTION_RULE, analyse_late_frames

    df = pd.read_csv(timeseries, sep="\t", na_values=["n/a"])
    (region,) = [c for c in df.columns if c not in ("frame_start", "frame_end")]
    mids = ((df["frame_start"].astype(float) + df["frame_end"].astype(float)) / 2).tolist()
    values = df[region].astype(float) * float(scale)  # as rescale_tacs writes the TAC file
    means = [None if pd.isna(v) else float(v) for v in values]
    result = analyse_late_frames(mids, means, after_s, max_step_frac, injection_start_s)
    residuals = result.pop("flagged_residuals")
    warnings = list(notes or [])
    if residuals:
        listed = ", ".join(f"{f} ({100 * r:+.0f} percent)" for f, r in residuals.items())
        warnings.append(
            f"possible truncated or corrupt frame(s) {listed}: the whole-brain mean is off "
            "the value its neighbouring late frames predict (log-linear fit over up to two "
            "frames on each side) by more than settings.late_frames.max_step_frac "
            f"{max_step_frac:g}; check FrameDuration and the reconstruction"
        )
    qc = {"after_s": float(after_s), "injection_start_s": float(injection_start_s),
          "max_step_frac": float(max_step_frac), "prediction": PREDICTION_RULE,
          "units": units, **result}  # fmt: skip
    qc_json = os.path.abspath("frame_anomaly.json")
    with open(qc_json, "w") as f:
        json.dump(qc, f, indent=2)
    warnings_json = os.path.abspath("frame_anomaly_warnings.json")
    with open(warnings_json, "w") as f:
        json.dump([{"stage": "frame_anomaly", "message": m} for m in warnings], f, indent=2)
    return qc_json, warnings_json


def frame_anomaly_node(
    cfg: MonkeybizConfig,
    metadata: Mapping[str, Any],
    *,
    name: str = "frame_anomaly",
) -> pe.Node:
    """The check as one Function node (input ``timeseries``, the whole-brain TAC of
    :func:`~monkeybiz.workflows.pet.tacs.init_wholebrain_tac_wf`; outputs ``qc_json``,
    ``warnings_json``), settings from ``settings.late_frames``. ``brain_mean`` is in
    kBq/mL when the PET ``Units`` convert to them, else in the PET units
    (the TAC extraction then stops with the error, at ``--level full``)."""
    node = pe.Node(
        niu.Function(
            function=frame_anomaly_check,
            input_names=["timeseries", "after_s", "max_step_frac", "injection_start_s",
                         "notes", "scale", "units"],
            output_names=["qc_json", "warnings_json"],
        ),
        name=name,
    )  # fmt: skip
    late = cfg.settings.late_frames
    node.inputs.after_s = float(late.after_s)
    node.inputs.max_step_frac = float(late.max_step_frac)
    injection, note = injection_start_s(
        metadata, "the late window of the frame-anomaly checks (settings.late_frames.after_s)"
    )
    node.inputs.injection_start_s = injection
    node.inputs.notes = [note] if note else []
    try:
        node.inputs.scale = units_scale(metadata.get("Units"), TAC_UNITS)
        node.inputs.units = TAC_UNITS
    except ValueError:
        node.inputs.scale = 1.0
        node.inputs.units = metadata.get("Units")
    return node
