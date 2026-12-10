"""Reportlet interfaces of the subject report (``sub-<label>.html``).

Every figure of the report is made by one plotting function in this module, wrapped in
a Nipype interface so that the per-stage report workflows
(:mod:`monkeybiz.workflows.reports`) can run it on the stage outputs, and called
directly by :mod:`monkeybiz.reports.core` when ``--reports-only`` rebuilds the figures
from the derivatives. Where nireports or niworkflows already has the figure, it is used
as is:

* brain mask over the T1w: niworkflows ``SimpleShowMaskRPT``;
* PET reference over the T1w (flicker): niworkflows ``SimpleBeforeAfterRPT``, PETPrep's
  ``desc-coreg_pet`` settings (``before_label="T1w"``, ``after_label="PET"``,
  ``dismiss_affine=True``);
* before/after HMC animation: PETPrep's ``MotionPlot`` (``desc-hmc_pet``).

The others are built from nireports' primitives (``plot_segs``,
``plot_registration``, ``compose_view``) or matplotlib:

* :class:`LabelContoursRPT` (:func:`plot_label_contours`): one contour per label of a
  segmentation (tissue classes over the T1w, atlas regions or reference regions over
  the petref). niworkflows' ``ROIsPlot`` contours a label image at ``label - 0.5``
  levels, which draws every boundary between non-adjacent label values several times;
  here each label is its own binary mask. The PET-grid panels (atlas and reference
  regions) flicker on hover to the same contours over the T1w resampled onto the PET
  grid (``hover_file``; :func:`contour_mosaic` draws both states, ``compose_view``
  stacks them as the coregistration flicker does);
* :class:`NormalisationRPT` (:func:`plot_normalisation`): the T1w in template space with
  the template brain contour against the template T1w with the subject brain contour
  (``SimpleBeforeAfterRPT`` has a single contour for both views);
* :class:`SearchStartRPT` (:func:`plot_search_start`): where the brain extraction's
  head-pose search started (a sagittal slice of the T1w with the start point, the crop
  sphere and the warped template brain mask);
* :class:`CTOverlayRPT` (:func:`plot_ct_overlay`): the CT carried onto the T1w grid
  through ``Transform(CT -> T1W)``, flickering against the T1w;
* :class:`MotionTracesRPT` (:func:`plot_motion_traces`): translation, rotation and FD
  per frame, FD threshold line, frames above it shaded;
* :class:`TACsRPT` (:func:`plot_tacs`): every region of one atlas as a thin grey line,
  reference regions bold and coloured; an interactive SVG (:func:`add_tac_hover`: a
  ``<title>`` per curve and an inline hover script, no external assets).

A figure never fails the run. Every reportlet interface of the report
workflows carries :class:`FigureGuard`: when the plotting raises, the node writes a
placeholder SVG with the error text (:func:`placeholder_svg`) as its output, so the sink
and the report still get a panel, and, when its ``warnings_file`` input is set, a
``warnings.json`` entry (stage ``report``) into the run's per-stage warnings folder,
where the session log picks it up. niworkflows' and PETPrep's interfaces get the same
guard through the subclasses of :mod:`monkeybiz.interfaces.reportlets`.
"""

from __future__ import annotations

import html
import json
import logging
import os
import textwrap
from pathlib import Path

import numpy as np
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    File,
    InputMultiObject,
    SimpleInterface,
    TraitedSpec,
    isdefined,
    traits,
)

os.environ.setdefault("NIPYPE_NO_ET", "1")

LOGGER = logging.getLogger("monkeybiz.reports")

#: Categorical series colours (fixed order), for the few series a plot distinguishes.
SERIES_COLOURS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
                  "#4a3aa7", "#e34948")  # fmt: skip
#: Legend names of the Brain mask panel's two contours (the final mask, red, and the
#: warped template mask before the refinement, the first series colour).
BRAIN_MASK_NAME = "brain mask (final)"
TEMPLATE_MASK_NAME = "template mask (before refinement)"
#: Frames above the FD threshold: the reserved "warning" colour, never a series colour.
ALERT_COLOUR = "#d7263d"
MUTED = "#8c8c8c"
#: Voxels kept around the crop mask's bounding box (a display choice, not a threshold).
CROP_MARGIN_VOXELS = 3
#: Margin (mm) of the vertex panel's crop around the two masks (a display choice, not a
#: threshold): wide enough to show the skull band and the scalp a correct mask stops
#: below (:func:`plot_vertex`).
VERTEX_MARGIN_MM = 10.0
#: Corner labels of the two states of an ROI panel that flickers on hover: the
#: ROIs over the PET reference at rest, over the T1w on the PET grid on hover.
FLICKER_LABELS = ("PET", "T1w")


# ---------------------------------------------------------------------------------------
# Plotting functions (also called directly by --reports-only)
# ---------------------------------------------------------------------------------------


def read_lut(lut_file: str | Path | None) -> dict[int, str]:
    """``{index: name}`` of a BIDS ``dseg.tsv`` look-up table (empty when None)."""
    import csv

    if not lut_file or not Path(lut_file).is_file():
        return {}
    with open(lut_file, newline="") as f:
        return {int(r["index"]): r["name"] for r in csv.DictReader(f, delimiter="\t")}


def label_masks(dseg, lut: dict[int, str] | None = None) -> list[tuple[str, object]]:
    """One boolean image per non-zero label of ``dseg``: ``[(name, image), ...]``.

    Names come from ``lut`` (the label index when absent); labels in ``lut`` but not in
    the image are skipped.
    """
    import nibabel as nib

    img = nib.load(dseg) if not hasattr(dseg, "dataobj") else dseg
    data = np.rint(np.asanyarray(img.dataobj)).astype(np.int32)
    out = []
    for value in np.unique(data):
        if value == 0:
            continue
        name = (lut or {}).get(int(value), str(int(value)))
        out.append((name, nib.Nifti1Image((data == value).astype(np.uint8), img.affine)))
    return out


def _palette(n: int) -> list:
    if n <= len(SERIES_COLOURS):
        return list(SERIES_COLOURS[:n])
    from seaborn import color_palette

    return list(color_palette("husl", n))


def crop_to_mask(
    imgs: list, mask, margin: int = CROP_MARGIN_VOXELS, margin_mm: float | None = None
) -> list:
    """``imgs`` cut to the bounding box of ``mask`` plus ``margin`` voxels, or, with
    ``margin_mm``, plus that many mm along each axis (converted with ``mask``'s voxel
    sizes, rounded up to whole voxels).

    Every image must share ``mask``'s grid (the first three axes); an empty mask, or any
    image on another grid, returns ``imgs`` unchanged.
    """
    import nibabel as nib

    mask = nib.load(mask) if isinstance(mask, str | Path) else mask
    data = np.asanyarray(mask.dataobj)
    while data.ndim > 3:
        data = data[..., 0]
    if not data.any() or any(img.shape[:3] != data.shape for img in imgs):
        return imgs
    idx = np.nonzero(data)
    if margin_mm is None:
        margins = [int(margin)] * 3
    else:
        zooms = np.sqrt((np.asarray(mask.affine, dtype=float)[:3, :3] ** 2).sum(axis=0))
        margins = [int(np.ceil(float(margin_mm) / z)) for z in zooms]
    box = tuple(slice(max(int(i.min()) - m, 0), min(int(i.max()) + m + 1, n))
                for i, n, m in zip(idx, data.shape, margins, strict=True))  # fmt: skip
    return [img.slicer[box] for img in imgs]


def plot_label_contours(
    background: str,
    masks: list[tuple[str, object]],
    out_file: str,
    *,
    bbox: str | None = None,
    colours: list | None = None,
    title: str | None = None,
    crop: str | None = None,
    hover_background: str | None = None,
    labels: tuple[str, str] = FLICKER_LABELS,
) -> str:
    """Contours of several masks over ``background``: three rows of seven cuts.

    With ``hover_background`` the panel flickers on mouse hover (nireports'
    ``compose_view``, the mechanism and CSS of the coregistration panel): at rest the
    contours over ``background``, on hover alternately over ``hover_background``, with
    the same cuts and the same contours in both states (:func:`contour_mosaic`) and
    ``labels`` in the top-left corner of each.

    Args:
        background: The image drawn in grey (a 4D image uses its first volume).
        masks: ``[(name, image or path), ...]``, one contour each.
        out_file: The SVG to write.
        bbox: Mask choosing the cuts (default: ``crop``, else the union of ``masks``).
        colours: One colour per mask (default: the categorical series colours, then
            ``husl`` beyond eight).
        title: Written above the first row.
        crop: A mask on the background's grid (the brain mask on the PET grid): the
            background and the masks are cut to its bounding box (:func:`crop_to_mask`),
            so the panels show the brain, not the whole PET field of view.
        hover_background: A second image on the background's grid (the T1w resampled
            onto the PET grid), shown on hover; :func:`on_grid` raises when it is on
            another grid.
        labels: Corner labels of the rest and hover states (used with
            ``hover_background`` only).

    Returns:
        ``out_file``.
    """
    import nibabel as nib
    from nireports.reportlets.mosaic import plot_segs
    from nireports.reportlets.utils import compose_view

    imgs = [nib.load(m) if isinstance(m, str | Path) else m for _, m in masks]
    hover = None
    if hover_background is not None:
        background = nib.load(background) if isinstance(background, str | Path) else background
        hover = on_grid(hover_background, background)
        background = on_grid(background, background)  # 3D, the same affine object
    if crop is not None:
        crop_img = nib.load(crop) if isinstance(crop, str | Path) else crop
        back = nib.load(background) if isinstance(background, str | Path) else background
        n = len(imgs)
        cut = crop_to_mask([back, *imgs, crop_img, *([] if hover is None else [hover])],
                           crop_img)  # fmt: skip
        background, imgs, crop_img = cut[0], cut[1 : n + 1], cut[n + 1]
        hover = None if hover is None else cut[n + 2]
        bbox = crop_img if bbox is None else bbox
    if bbox is None and imgs:
        union = np.zeros(imgs[0].shape[:3], dtype=np.uint8)
        for img in imgs:
            if img.shape[:3] == union.shape:
                union |= np.asanyarray(img.dataobj).astype(bool)
        bbox = nib.Nifti1Image(union, imgs[0].affine) if union.any() else None
    colours = list(colours) if colours else _palette(len(imgs))
    legend = _legend_svg([name for name, _ in masks], colours, title)
    if hover is not None:  # the rest state is nireports' foreground (paused at opacity 1)
        rest = contour_mosaic(background, imgs, colours, bbox=bbox, label=labels[0])
        under = contour_mosaic(hover, imgs, colours, bbox=bbox, label=labels[1])
        compose_view([*under, legend], rest, out_file=out_file)
        return out_file
    svgs = plot_segs(
        image_nii=background,
        seg_niis=imgs,
        bbox_nii=bbox,
        colors=colours,
        levels=[[0.5]] * len(imgs),
    )
    svgs.append(legend)
    compose_view(svgs, fg_svgs=None, out_file=out_file)
    return out_file


def on_grid(img, reference):
    """``img`` as a 3D float image carrying ``reference``'s affine.

    Both panels of a flicker must share one grid, so that the cuts and the contours are
    the same in both states: the hover image (the T1w resampled onto the PET grid by
    ``antsApplyTransforms``, whose header may differ from the petref's in the last
    digits) takes the reference's affine. A 4D image gives its first volume.

    Raises:
        ValueError: ``img`` is on another grid (shape, or affine beyond 1e-3).
    """
    import nibabel as nib

    img = nib.load(img) if isinstance(img, str | Path) else img
    reference = nib.load(reference) if isinstance(reference, str | Path) else reference
    if img.shape[:3] != reference.shape[:3] or not np.allclose(img.affine, reference.affine,
                                                               atol=1e-3):  # fmt: skip
        raise ValueError(f"the hover image (shape {img.shape[:3]}) is not on the grid of the "
                         f"background (shape {reference.shape[:3]})")
    data = np.asanyarray(img.dataobj)
    while data.ndim > 3:
        data = data[..., 0]
    return nib.Nifti1Image(data.astype(np.float32), reference.affine)


def contour_mosaic(image, masks: list, colours: list, *, bbox=None, label: str | None = None):
    """nireports' ``plot_segs`` rows (axial, coronal, sagittal; seven cuts each) with
    ``label`` in the top-left corner of the first row, as ``plot_registration`` labels
    the coregistration flicker. ``plot_segs`` itself cannot take a title (it hands its
    plotting arguments to the contours as well).

    The cuts come from ``bbox`` (default: ``image``), the grey scale from ``image``'s
    robust limits; the contours are the masks' 0.5 level, linewidth 0.5, as ``plot_segs``
    draws them. Two images on one grid give the same cuts and the same contour paths.

    Returns:
        Three ``SVGFigure`` rows.
    """
    from uuid import uuid4

    from nilearn.plotting import plot_anat
    from nireports._vendored.svgutils.transform import fromstring
    from nireports.reportlets.utils import (
        _3d_in_file,
        cuts_from_bbox,
        extract_svg,
        robust_set_limits,
    )
    from nireports.tools.ndimage import rotate_affine, rotation2canonical

    image = _3d_in_file(image)
    rot = rotation2canonical(image)
    image = rotate_affine(image, rot=rot)
    segs = [rotate_affine(_3d_in_file(m), rot=rot) for m in masks]
    bbox = image if bbox is None else rotate_affine(_3d_in_file(bbox), rot=rot)
    limits = robust_set_limits(image.get_fdata(), {})
    cuts = cuts_from_bbox(bbox, cuts=7)
    rows = []
    for i, mode in enumerate(("z", "x", "y")):
        display = plot_anat(image, display_mode=mode, cut_coords=cuts[mode], colorbar=False,
                            title=label if i == 0 else None, **limits)  # fmt: skip
        for seg, colour in reversed(list(zip(segs, colours, strict=True))):
            display.add_contours(seg, levels=[0.5], colors=[colour], linewidths=0.5)
        svg = extract_svg(display, compress="auto")
        display.close()
        rows.append(fromstring(svg.replace("figure_1", f"segmentation-{mode}-{uuid4()}", 1)))
    return rows


def _legend_svg(names: list[str], colours: list, title: str | None):
    """A legend strip (colour swatch and name per contour) as an ``SVGFigure``."""
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from nireports._vendored.svgutils.transform import fromstring

    ncol = 3  # fixed width: compose_view scales every row to the mosaic's width
    rows = -(-len(names) // ncol) if names else 1
    fig = plt.figure(figsize=(12, 0.35 + 0.28 * rows + (0.3 if title else 0)),
                     facecolor="white")
    handles = [Patch(facecolor="none", edgecolor=c, linewidth=2, label=n)
               for n, c in zip(names, colours, strict=False)]  # fmt: skip
    if handles:
        fig.legend(handles=handles, loc="center", ncol=ncol, frameon=False, fontsize=9,
                   title=title, title_fontsize=10)  # fmt: skip
    buf = io.StringIO()
    fig.savefig(buf, format="svg", facecolor="white")
    plt.close(fig)
    return fromstring(buf.getvalue())


def _apply(in_file: str, reference: str, transforms: list[str], out_file: str,
           interpolation: str, invert: list[bool] | None = None) -> str:  # fmt: skip
    """``antsApplyTransforms`` (``FixHeaderApplyTransforms``, as the workflows use it)."""
    from niworkflows.interfaces.fixes import FixHeaderApplyTransforms

    node = FixHeaderApplyTransforms(
        input_image=in_file,
        reference_image=reference,
        transforms=transforms,
        interpolation=interpolation,
        output_image=os.path.abspath(out_file),
        dimension=3,
        float=True,
    )
    if invert is not None:
        node.inputs.invert_transform_flags = invert
    return node.run().outputs.output_image


def t1w_on_pet_grid(t1w: str, petref: str, petref2t1w_xfm: str, out_file: str,
                    kind: str = "rigid") -> str:  # fmt: skip
    """The T1w resampled onto the petref grid, the hover state of the PET-grid ROI panels.

    ``--reports-only`` has only the written ``from-petref_to-T1w`` transform
    (``Transform(PETREF -> T1W)``, ``kind`` ``rigid`` or ``affine`` as the coregistration
    dof); the registry composes ``[T1W, PETREF]`` as its inverse. Lanczos, as the report
    workflow's ``t1w_petgrid`` node.
    """
    from monkeybiz.transforms.registry import PETREF, T1W, TransformRegistry
    from monkeybiz.workflows.pet.coreg import rigid_transform

    registry = TransformRegistry()
    registry.add(rigid_transform(PETREF, T1W, Path(petref2t1w_xfm), kind))
    chain = registry.compose([T1W, PETREF])
    return _apply(t1w, petref, [str(path) for path, _ in chain], out_file,
                  "LanczosWindowedSinc", [inverse for _, inverse in chain])  # fmt: skip


def plot_normalisation(
    t1w: str,
    t1w_mask: str,
    anat2std_xfm: str,
    template_t1w: str,
    template_mask: str,
    out_file: str,
) -> str:
    """Normalisation flicker: subject T1w in template space and the template T1w.

    The T1w and its brain mask are carried onto the template grid through
    ``anat2std_xfm`` (``Transform(T1W -> NMT31Sym)``). The subject view carries the
    template brain contour, the template view the subject brain contour; hovering
    switches between them (``compose_view``), as sMRIPrep's normalisation reportlet.
    """
    import nibabel as nib
    from nireports.reportlets.mosaic import plot_registration
    from nireports.reportlets.utils import compose_view, cuts_from_bbox

    work = Path(out_file).parent
    t1w_std = _apply(t1w, template_t1w, [anat2std_xfm], str(work / "t1w_std.nii.gz"),
                     "LanczosWindowedSinc")  # fmt: skip
    mask_std = _apply(t1w_mask, template_t1w, [anat2std_xfm], str(work / "mask_std.nii.gz"),
                      "GenericLabel")  # fmt: skip
    tpl_mask = nib.load(template_mask)
    cuts = cuts_from_bbox(tpl_mask, cuts=7)
    subject = plot_registration(nib.load(t1w_std), "fixed-image", cuts=cuts,
                                estimate_brightness=True, label="Participant",
                                contour=tpl_mask)  # fmt: skip
    template = plot_registration(nib.load(template_t1w), "moving-image", cuts=cuts,
                                 estimate_brightness=True, label="Template",
                                 contour=nib.load(mask_std))  # fmt: skip
    compose_view(template, subject, out_file=out_file)
    return out_file


def search_start_title(start: dict) -> str:
    """The title of the search-start panel: the start mode and, when a retry won, its
    offset or the plain header start; for a kept head-registration start (no search), a
    note that the cross and circle are the first start's."""
    from monkeybiz.workflows.anat.brainmask import kept_plain_header_start

    mode = str(start.get("mode") or "centre_of_mass").replace("_", " ")
    title = f"head-pose search start: {mode}"
    if start.get("start") == "head registration":
        return (f"{title}; the head registration's affine kept (no search): the cross and "
                "circle show the first start")
    if start.get("start") == "orientation check pose":
        title += " after the orientation check pose"
    retry = start.get("retry") or {}
    if kept_plain_header_start(retry):
        title += "; retry from the plain header start (no orientation check pose) kept"
    elif retry.get("retry_won"):
        offset = ", ".join(f"{float(v):g}" for v in start.get("offset_mm") or [])
        title += f"; retry from the start moved by [{offset}] mm kept"
    return title


def plot_search_start(t1w: str, template_mask: str, start: dict, out_file: str) -> str:
    """The brain extraction's head-pose search start over the T1w (one sagittal slice).

    The slice passes through ``start_point_ras[0]`` (T1w world); the warped template
    brain mask (before the refinement) is contoured, the start point marked with a cross
    and, when the search image was cut (``crop_centre_ras``), the circle where the crop
    sphere of ``crop_radius_mm`` cuts the slice is drawn (radius ``sqrt(r^2 - dx^2)``,
    ``dx`` the x distance of the crop centre from the slice). ``start`` is
    ``initialisation_search.start`` of ``brain_volume_qc.json``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    from matplotlib.patches import Circle
    from nilearn import plotting

    point = [float(v) for v in start["start_point_ras"]]
    # The figure size and title of the vertex panel: the report draws every panel at its
    # full width, so a small figure (nilearn's default) would be magnified, its title
    # with it, and a long title would run off the right edge.
    fig, axes = plt.subplots(figsize=(10, 4.5))
    display = plotting.plot_anat(t1w, display_mode="x", cut_coords=[point[0]], axes=axes,
                                 dim=-0.3, annotate=True, draw_cross=False,
                                 colorbar=False)  # fmt: skip
    title = search_start_title(start)
    fig.suptitle(title.replace("; ", ";\n") if len(title) > 100 else title)
    mask = nib.load(template_mask)
    if np.asanyarray(mask.dataobj).any():
        display.add_contours(mask, levels=[0.5], colors=[SERIES_COLOURS[0]], linewidths=1.5)
    ax = next(iter(display.axes.values())).ax
    centre = start.get("crop_centre_ras")
    radius = start.get("crop_radius_mm")
    if centre is not None and radius is not None:
        dx = float(centre[0]) - point[0]
        if abs(dx) < float(radius):
            ax.add_patch(Circle((float(centre[1]), float(centre[2])),
                                float(np.sqrt(float(radius) ** 2 - dx**2)), fill=False,
                                edgecolor=SERIES_COLOURS[2], linewidth=1.5, linestyle="--"))
    ax.plot([point[1]], [point[2]], marker="+", markersize=18, markeredgewidth=2.5,
            color=SERIES_COLOURS[1])  # fmt: skip
    fig.savefig(out_file, format="svg")
    plt.close(fig)
    return out_file


def vertex_cuts(brain_mask: str) -> tuple[float, float]:
    """The cuts of the vertex panel (world mm): the x of the mask's centroid and the y of
    its highest voxel along the world superior axis (the mean y when several voxels share
    the top)."""
    import nibabel as nib

    img = nib.load(brain_mask)
    data = np.asanyarray(img.dataobj)
    while data.ndim > 3:
        data = data[..., 0]
    ijk = np.argwhere(data > 0)
    if not len(ijk):
        raise ValueError(f"{brain_mask}: empty mask")
    xyz = ijk @ img.affine[:3, :3].T + img.affine[:3, 3]
    top = np.isclose(xyz[:, 2], xyz[:, 2].max())
    return float(xyz[:, 0].mean()), float(xyz[top, 1].mean())


def plot_vertex(t1w: str, brain_mask: str, template_mask: str, out_file: str) -> str:
    """The top of the brain: a sagittal slice through the x of the brain mask's centroid
    and a coronal slice through the y of its highest voxel (:func:`vertex_cuts`), with the
    final brain mask (red) and the warped template mask (blue) contoured over the T1w, as
    on the Brain mask panel. Both are cut to the bounding box of the two masks plus
    :data:`VERTEX_MARGIN_MM` (:func:`crop_to_mask`), so scalp or temporal muscle inside
    either contour is visible, and so are the skull band and the scalp above a correct
    mask."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    from nilearn import plotting
    from nireports.reportlets.utils import robust_set_limits

    x, y = vertex_cuts(brain_mask)
    t1 = nib.load(t1w)
    masks = [nib.load(brain_mask), nib.load(template_mask)]
    images = [on_grid(t1, t1), *masks]
    if all(m.shape[:3] == t1.shape[:3] for m in masks):
        union = np.zeros(t1.shape[:3], dtype=np.uint8)
        for m in masks:
            union |= np.asanyarray(m.dataobj).reshape(t1.shape[:3] + (-1,))[..., 0] > 0
        images = crop_to_mask(images, nib.Nifti1Image(union, t1.affine),
                              margin_mm=VERTEX_MARGIN_MM)  # fmt: skip
    background, final, warped = images
    limits = robust_set_limits(np.asanyarray(background.dataobj), {})  # as contour_mosaic
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, mode, cut, title in ((axes[0], "x", x, "sagittal, through the centroid"),
                                 (axes[1], "y", y, "coronal, through the top")):  # fmt: skip
        # the title above the slice, not over its top (where the scalp is)
        display = plotting.plot_anat(background, display_mode=mode, cut_coords=[cut],
                                     axes=ax, annotate=True, draw_cross=False,
                                     colorbar=False, **limits)  # fmt: skip
        ax.set_title(title)
        display.add_contours(warped, levels=[0.5], colors=[SERIES_COLOURS[0]], linewidths=1.2)
        display.add_contours(final, levels=[0.5], colors=["r"], linewidths=1.2)
    fig.suptitle(f"top of the brain: {BRAIN_MASK_NAME} (red), {TEMPLATE_MASK_NAME} (blue)")
    fig.savefig(out_file, format="svg")
    plt.close(fig)
    return out_file


def squeeze_3d(in_file: str, out_file: str) -> str:
    """Write ``in_file`` as 3D (drops trailing singleton axes; first volume of a 4D)."""
    import nibabel as nib

    img = nib.load(in_file)
    data = np.asanyarray(img.dataobj)
    while data.ndim > 3 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim > 3:
        data = data[..., 0]
    nib.Nifti1Image(data.astype(np.float32), img.affine).to_filename(out_file)
    return out_file


def plot_ct_overlay(
    ct: str,
    ct2t1w_xfm: str,
    t1w: str,
    t1w_mask: str,
    out_file: str,
    hu_window: tuple[float, float] | None = None,
) -> str:
    """The CT on the T1w grid (``Transform(CT -> T1W)``) flickering against the T1w.

    Both views carry the T1w brain contour. The CT is clipped to ``hu_window``
    (``settings.ct.hu_window``) before resampling, so bone and soft tissue stay visible.
    """
    import nibabel as nib
    from nireports.reportlets.mosaic import plot_registration
    from nireports.reportlets.utils import compose_view, cuts_from_bbox

    work = Path(out_file).parent
    ct3d = squeeze_3d(ct, str(work / "ct_3d.nii.gz"))
    if hu_window is not None:
        img = nib.load(ct3d)
        data = np.clip(np.asanyarray(img.dataobj), *hu_window).astype(np.float32)
        nib.Nifti1Image(data, img.affine).to_filename(ct3d)
    ct_t1w = _apply(ct3d, t1w, [ct2t1w_xfm], str(work / "ct_t1w.nii.gz"), "Linear")
    mask = nib.load(t1w_mask)
    cuts = cuts_from_bbox(mask, cuts=7)
    t1w_views = plot_registration(nib.load(t1w), "fixed-image", cuts=cuts,
                                  estimate_brightness=True, label="T1w", contour=mask,
                                  dismiss_affine=True)  # fmt: skip
    ct_views = plot_registration(nib.load(ct_t1w), "moving-image", cuts=cuts,
                                 estimate_brightness=True, label="CT", contour=mask,
                                 dismiss_affine=True)  # fmt: skip
    compose_view(t1w_views, ct_views, out_file=out_file)
    return out_file


def read_confounds(confounds_file: str):
    """The confounds TSV as a DataFrame (``n/a`` read as missing)."""
    import pandas as pd

    return pd.read_csv(confounds_file, sep="\t", na_values="n/a")


def fd_summary(
    confounds_file: str, frame_durations: list[float], fd_threshold_mm: float
) -> dict:
    """FD statistics: ``n_frames``, ``n_above``, ``pct_above``, ``s_above``, ``fd_max``,
    ``fd_mean``, ``threshold_mm``.

    A frame is above when its FD exceeds the threshold (the confounds'
    ``fd_above_threshold`` rule). The first frame has no FD (``n/a``, or 0), so
    ``fd_mean`` and ``fd_max`` are both taken over frames 2 to N (0.0 with one frame).
    ``s_above`` (seconds above) is None when ``frame_durations`` does not give one
    duration per confounds row (no frame timing, or a mismatch), never a made-up 0.
    """
    df = read_confounds(confounds_file)
    fd = df["framewise_displacement"].to_numpy(dtype=float)
    fd = np.nan_to_num(fd, nan=0.0)
    above = fd > fd_threshold_mm
    durations = np.asarray(frame_durations, dtype=float)
    moved = fd[1:]
    return {
        "n_frames": int(fd.size),
        "n_above": int(above.sum()),
        "pct_above": 100.0 * float(above.mean()) if fd.size else 0.0,
        "s_above": float(durations[above].sum()) if durations.size == fd.size else None,
        "fd_max": float(moved.max()) if moved.size else 0.0,
        "fd_mean": float(moved.mean()) if moved.size else 0.0,
        "threshold_mm": float(fd_threshold_mm),
    }


def plot_motion_traces(
    confounds_file: str,
    frame_starts: list[float],
    frame_durations: list[float],
    fd_threshold_mm: float,
    out_file: str,
) -> str:
    """Translation (mm), rotation (degrees) and FD (mm) per frame, three stacked panels.

    One quantity per panel (never two scales on one axis); x is the frame mid time in
    minutes. The FD panel has the threshold as a dashed line and every frame above it
    shaded over its whole duration in the alert colour, in all three panels. Drawn only
    when HMC ran (with HMC off the motion columns are zeros and the report has no Head
    motion section).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = read_confounds(confounds_file)
    starts = np.asarray(frame_starts, dtype=float)
    durations = np.asarray(frame_durations, dtype=float)
    n = len(df)
    if starts.size != n or durations.size != n:  # no timing: frame numbers
        starts, durations = np.arange(n, dtype=float), np.ones(n)
        mid, xlabel = starts + 0.5, "frame"
        scale = 1.0
    else:
        scale = 60.0
        mid, xlabel = (starts + durations / 2) / scale, "time (min)"
    fd = np.nan_to_num(df["framewise_displacement"].to_numpy(dtype=float), nan=0.0)
    above = fd > fd_threshold_mm

    fig, axes = plt.subplots(3, 1, figsize=(9, 6.2), sharex=True, constrained_layout=True)
    panels = (
        ("translation (mm)", [("trans_x", "x"), ("trans_y", "y"), ("trans_z", "z")], 1.0),
        ("rotation (degrees)", [("rot_x", "x"), ("rot_y", "y"), ("rot_z", "z")],
         180.0 / np.pi),
    )  # fmt: skip
    for ax, (ylabel, cols, factor) in zip(axes[:2], panels, strict=True):
        peak = 0.0
        for i, (col, name) in enumerate(cols):
            if col in df:
                values = np.nan_to_num(df[col].to_numpy(dtype=float)) * factor
                values[np.abs(values) < 1e-6] = 0.0  # round-off of identity transforms
                peak = max(peak, float(np.abs(values).max(initial=0.0)))
                ax.plot(mid, values, color=SERIES_COLOURS[i], lw=1.5, label=name)
        if peak < 0.1:  # a flat trace stays visibly flat, not magnified round-off
            ax.set_ylim(-0.1, 0.1)
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=8)
    ax = axes[2]
    ax.plot(mid, fd, color=SERIES_COLOURS[0], lw=1.5, marker="o", ms=3, label="FD")
    ax.axhline(fd_threshold_mm, color=ALERT_COLOUR, lw=1, ls="--",
               label=f"threshold {fd_threshold_mm:g} mm")  # fmt: skip
    ax.set_ylim(bottom=0)
    ax.set_ylabel("FD (mm)")
    ax.set_xlabel(xlabel)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=8)
    for panel in axes:
        for i in np.flatnonzero(above):
            panel.axvspan(starts[i] / scale, (starts[i] + durations[i]) / scale,
                          color=ALERT_COLOUR, alpha=0.15, lw=0)  # fmt: skip
        panel.grid(True, color="#e6e6e6", lw=0.5)
        for side in ("top", "right"):
            panel.spines[side].set_visible(False)
    title = f"{int(above.sum())} of {n} frames above {fd_threshold_mm:g} mm"
    axes[0].set_title(title, fontsize=10, loc="left")
    fig.savefig(out_file, format="svg")
    plt.close(fig)
    return out_file


def ref_tac_failed(tacs_file: str) -> bool:
    """Whether a reference TAC failed its checks: its sidecar (same stem, ``.json``) has
    a ``Warnings`` entry other than the roughness advisory and the InjectionStart note
    (coverage below the reference thresholds, a region below its minimum volume, or
    empty), the rule ``ref_tacs_qc`` applies. A missing or unreadable sidecar counts as
    not failed."""
    import json

    from monkeybiz.utils.metadata import NO_INJECTION_START
    from monkeybiz.workflows.pet.tacs import ROUGHNESS_WARNING

    sidecar = os.path.splitext(tacs_file)[0] + ".json"
    try:
        with open(sidecar) as f:
            warnings = json.load(f).get("Warnings") or []
    except (OSError, ValueError, AttributeError):
        return False
    return any(not str(w).startswith((ROUGHNESS_WARNING, NO_INJECTION_START)) for w in warnings)


def plot_tacs(
    tacs_file: str,
    out_file: str,
    ref_tacs: list[tuple[str, str]] | None = None,
    title: str | None = None,
    units: str | None = None,
    failed: list[str] | None = None,
) -> str:
    """One atlas's TACs: every region thin and grey, reference regions bold in colour.

    A reference region in ``failed`` (its volume or coverage check failed) is drawn
    dashed and labelled "(failed check)", so the figure agrees with the reference-region
    table; None reads the failures from the reference TAC sidecars
    (:func:`ref_tac_failed`). The SVG is interactive (:func:`add_tac_hover`): hovering a
    curve highlights it and shows its name and value.

    Args:
        tacs_file: ``desc-preproc_seg-<atlas>_tacs.tsv`` (``frame_start``,
            ``frame_end``, one column per region).
        out_file: The SVG to write.
        ref_tacs: ``[(name, label-<ref>_desc-preproc_tacs.tsv), ...]``.
        title: Plot title (the atlas label).
        units: Activity units (``kBq/mL``).
        failed: Names of the reference regions that failed a check.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    def times(df):
        return (df["frame_start"].to_numpy(float) + df["frame_end"].to_numpy(float)) / 120.0

    df = pd.read_csv(tacs_file, sep="\t", na_values="n/a")
    regions = [c for c in df.columns if c not in ("frame_start", "frame_end")]
    fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    t = times(df)
    curves: list[dict] = []
    for i, region in enumerate(regions):
        values = df[region].to_numpy(float)
        (line,) = ax.plot(t, values, color=MUTED, lw=0.6, alpha=0.7,
                          label=f"{len(regions)} regions of {title}" if i == 0 else None,
                          gid=f"tac-{len(curves)}")  # fmt: skip
        curves.append(tac_curve(line.get_gid(), str(region), t, values))
    if failed is None:
        failed = [name for name, path in ref_tacs or [] if ref_tac_failed(path)]
    for i, (name, path) in enumerate(ref_tacs or []):
        ref = pd.read_csv(path, sep="\t", na_values="n/a")
        column = next((c for c in ref.columns if c not in ("frame_start", "frame_end")), None)
        if column is None:
            continue
        bad = name in failed
        label = f"reference: {name}" + (" (failed check)" if bad else "")
        values = ref[column].to_numpy(float)
        (line,) = ax.plot(times(ref), values, color=SERIES_COLOURS[i % 8],
                          lw=1.6 if bad else 2.2, ls="--" if bad else "-", label=label,
                          gid=f"tac-{len(curves)}")  # fmt: skip
        curves.append(tac_curve(line.get_gid(), label, times(ref), values))
    ax.set_xlabel("time (min)")
    ax.set_ylabel(f"activity ({units})" if units else "activity")
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    ax.grid(True, color="#e6e6e6", lw=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    fig.savefig(out_file, format="svg")
    # The axes box in SVG user units (points: matplotlib writes the SVG at 72 dpi, y
    # down) and the data limits, after the layout of the saved drawing.
    width, height = (float(v) * 72.0 for v in fig.get_size_inches())
    box = ax.get_position()
    axes = {"x0": box.x0 * width, "x1": box.x1 * width,
            "y0": (1.0 - box.y1) * height, "y1": (1.0 - box.y0) * height,
            "xlim": [float(v) for v in ax.get_xlim()],
            "ylim": [float(v) for v in ax.get_ylim()]}  # fmt: skip
    plt.close(fig)
    add_tac_hover(out_file, curves, axes, units)
    return out_file


def tac_curve(gid: str, name: str, t, y) -> dict:
    """One curve of :func:`plot_tacs` for :func:`add_tac_hover`: its SVG group id, name,
    times (min) and values (None where missing)."""
    return {"gid": gid, "name": name, "t": [round(float(v), 4) for v in t],
            "y": [round(float(v), 6) if np.isfinite(v) else None for v in y]}  # fmt: skip


#: The hover script of the TAC figures (no external assets; CDATA, so no escaping).
#: ``D`` is filled in by :func:`add_tac_hover`: the axes box in SVG units, the data
#: limits, the units and every curve (group id -> name, times, values).
TAC_HOVER_JS = """
(function () {
  var D = __DATA__;
  var s = document.currentScript;
  var svg = (s && s.ownerSVGElement) || document.documentElement;
  var label = svg.querySelector("#tac-label");
  var dot = svg.querySelector("#tac-dot");
  var hint = label.textContent;
  var groups = Array.prototype.slice.call(svg.querySelectorAll("g.tac"));
  var styles = {};
  function fmt(v) { return String(Number(v.toPrecision(4))); }
  function toSvg(evt) {
    var pt = svg.createSVGPoint();
    pt.x = evt.clientX;
    pt.y = evt.clientY;
    return pt.matrixTransform(svg.getScreenCTM().inverse());
  }
  function line(g) { return g.querySelector("path.tac-line"); }
  function enter(g) {
    groups.forEach(function (o) { o.style.opacity = (o === g) ? "1" : "0.15"; });
    var path = line(g);
    var lw = parseFloat(path.style.strokeWidth) || 1;
    path.style.strokeWidth = String(Math.max(2.5, 2 * lw));
    path.style.strokeOpacity = "1";
  }
  function move(g, evt) {
    var c = D.curves[g.id];
    var p = toSvg(evt);
    var t = D.xlim[0] + (p.x - D.x0) / (D.x1 - D.x0) * (D.xlim[1] - D.xlim[0]);
    var k = 0;
    for (var i = 1; i !== c.t.length; i++) {
      if (Math.abs(c.t[i] - t) < Math.abs(c.t[k] - t)) { k = i; }
    }
    var v = c.y[k];
    label.textContent = c.name + ": " + (v === null ? "n/a" : fmt(v) + " " + D.units)
      + " at " + c.t[k].toFixed(1) + " min";
    if (v === null) { dot.setAttribute("visibility", "hidden"); return; }
    var x = D.x0 + (c.t[k] - D.xlim[0]) / (D.xlim[1] - D.xlim[0]) * (D.x1 - D.x0);
    var y = D.y1 - (v - D.ylim[0]) / (D.ylim[1] - D.ylim[0]) * (D.y1 - D.y0);
    dot.setAttribute("cx", x);
    dot.setAttribute("cy", y);
    dot.style.fill = line(g).style.stroke;
    dot.setAttribute("visibility", "visible");
  }
  function leave() {
    groups.forEach(function (o) {
      o.style.opacity = "";
      line(o).setAttribute("style", styles[o.id]);
    });
    label.textContent = hint;
    dot.setAttribute("visibility", "hidden");
  }
  groups.forEach(function (g) {
    var path = line(g);
    styles[g.id] = path.getAttribute("style");
    var hit = path.cloneNode(false);  // a wider invisible stroke to catch the pointer
    hit.removeAttribute("class");
    hit.setAttribute("style", "fill: none; stroke: #000; stroke-opacity: 0; "
      + "stroke-width: 8; pointer-events: stroke");
    g.appendChild(hit);
    g.addEventListener("mouseenter", function () { enter(g); });
    g.addEventListener("mousemove", function (evt) { move(g, evt); });
    g.addEventListener("mouseleave", leave);
  });
})();
"""

#: The corner label's text before any curve is hovered.
TAC_HOVER_HINT = "Hover over a curve: region and value"


def add_tac_hover(
    svg_file: str | Path, curves: list[dict], axes: dict, units: str | None
) -> str:
    """Make a matplotlib TAC SVG interactive, in place.

    Each curve's group (``<g id="tac-<k>">``, the line's ``gid``) gets
    ``class="tac"``, a ``data-region`` attribute and a ``<title>`` with the region name
    (a native tooltip), and its path ``class="tac-line"`` and ``data-region``. A corner
    ``<text id="tac-label">``, a hidden ``<circle id="tac-dot">`` and one inline script
    (:data:`TAC_HOVER_JS`) are appended: hovering a curve raises its opacity and stroke
    width, dims the others, and writes the region name and the value of the frame
    nearest the pointer's time into the label, with a dot on that frame. The script
    runs in the SVG document (the report embeds this figure as an ``<object>``, the
    config's ``static: false``) and also when the SVG is inlined in an HTML page.

    Args:
        svg_file: The SVG :func:`plot_tacs` wrote.
        curves: Its curves (:func:`tac_curve`).
        axes: The axes box in SVG units (``x0``, ``x1``, ``y0`` top, ``y1`` bottom) and
            the data limits (``xlim``, ``ylim``).
        units: Activity units for the label.

    Returns:
        ``svg_file`` (unchanged, with a logged warning, if a curve's group is not found).
    """
    import re

    path = Path(svg_file)
    text = path.read_text()
    for c in curves:
        name = html.escape(c["name"], quote=True)
        pattern = re.compile(rf'<g id="{re.escape(c["gid"])}">(\s*)<path ')
        text, n = pattern.subn(
            lambda m, name=name, gid=c["gid"]: (
                f'<g id="{gid}" class="tac" data-region="{name}">{m.group(1)}'
                f"<title>{name}</title>{m.group(1)}"
                f'<path class="tac-line" data-region="{name}" '
            ),
            text,
            count=1,
        )
        if n != 1:  # a matplotlib that writes its groups differently: keep it static
            LOGGER.warning("TAC curve %s (%s) not found in %s; the figure stays static",
                           c["gid"], c["name"], svg_file)  # fmt: skip
            return str(path)
    by_gid = {c["gid"]: {k: c[k] for k in ("name", "t", "y")} for c in curves}
    data = dict(axes, units=units or "", curves=by_gid)
    script = TAC_HOVER_JS.replace("__DATA__", json.dumps(data).replace("]]>", "]]\\u003e"))
    overlay = (
        f'<text id="tac-label" x="{axes["x1"]:.2f}" y="{max(axes["y0"] - 6.0, 10.0):.2f}" '
        'text-anchor="end" font-family="DejaVu Sans, sans-serif" font-size="11" '
        f'fill="#1a1a1a" pointer-events="none">{html.escape(TAC_HOVER_HINT)}</text>\n'
        '<circle id="tac-dot" r="3.5" cx="0" cy="0" visibility="hidden" '
        'stroke="#ffffff" stroke-width="1" pointer-events="none"/>\n'
        f'<script type="text/javascript"><![CDATA[{script}]]></script>\n'
    )
    end = text.rindex("</svg>")
    path.write_text(text[:end] + overlay + text[end:])
    return str(path)


# ---------------------------------------------------------------------------------------
# A figure never fails the run
# ---------------------------------------------------------------------------------------

#: The marker of a placeholder figure (an attribute of its root ``svg`` element).
PLACEHOLDER_MARK = 'data-monkeybiz-placeholder="failed"'


def placeholder_svg(out_file: str | Path, figure: str, error: BaseException | str) -> str:
    """Write a placeholder SVG saying that ``figure`` failed, with the error text.

    Returns:
        ``out_file``.
    """
    text = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
    lines = [f"The figure {figure} could not be drawn; the run went on without it.",
             *textwrap.wrap(text, 110)[:12],
             "The error is also in the Summary warnings (stage report)."]  # fmt: skip
    height = 30 + 20 * len(lines)
    rows = "".join(
        f'<text x="12" y="{28 + 20 * i}" font-family="monospace" font-size="13" '
        f'fill="{"#c01c28" if i == 0 else "#1a1a1a"}">{html.escape(line)}</text>'
        for i, line in enumerate(lines)
    )
    Path(out_file).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" {PLACEHOLDER_MARK} width="900" '
        f'height="{height}" viewBox="0 0 900 {height}"><rect width="900" height="{height}" '
        f'fill="#fdf3d0" stroke="#e5a50a"/>{rows}</svg>\n'
    )
    return str(out_file)


def figure_warning(figure: str, error: BaseException | str) -> dict:
    """The ``warnings.json`` entry of a figure that failed (stage ``report``)."""
    text = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
    return {"stage": "report",
            "message": f"report figure {figure} failed ({text}); a placeholder is shown"}


class _GuardInputSpec(BaseInterfaceInputSpec):
    # nohash: neither input changes the figure, so neither reruns a cached node.
    figure = traits.Str("figure", usedefault=True, nohash=True,
                        desc="the reportlet name, for the placeholder and the warning")
    warnings_file = traits.Str(nohash=True, desc="where to write the warnings.json entry "
                               "when the figure fails (the run's per-stage warnings folder)")


class FigureGuard:
    """Mixin: a failing figure gives a placeholder SVG and a warning, never a crash.

    Guards the plotting (``_plot_interface`` when the class defines it, else the base
    class's ``_run_interface``) and a report-capable interface's ``_post_run_hook`` (where
    niworkflows draws). On failure the output field ``_figure_field`` is the placeholder
    (:func:`placeholder_svg`) and ``warnings_file``, when set, receives
    :func:`figure_warning`. The input spec must derive from ``_GuardInputSpec``.
    """

    _figure_field = "out_report"
    _placeholder: str | None = None

    def _figure_failed(self, runtime, exc: BaseException) -> None:
        figure = self.inputs.figure
        LOGGER.warning("Report figure %s failed: %s: %s", figure, type(exc).__name__, exc)
        self._placeholder = placeholder_svg(
            os.path.join(runtime.cwd, f"{figure.replace(' ', '_')}_failed.svg"), figure, exc
        )
        if isdefined(self.inputs.warnings_file) and self.inputs.warnings_file:
            out = Path(self.inputs.warnings_file)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps([figure_warning(figure, exc)], indent=2))

    def _run_interface(self, runtime):
        self._placeholder = None
        plot = getattr(self, "_plot_interface", None) or super()._run_interface
        try:
            return plot(runtime)
        except Exception as exc:  # noqa: BLE001 - a figure never fails the run
            self._figure_failed(runtime, exc)
            return runtime

    def _post_run_hook(self, runtime):
        if self._placeholder is not None:
            return runtime
        try:
            return super()._post_run_hook(runtime)
        except Exception as exc:  # noqa: BLE001 - niworkflows draws here
            self._figure_failed(runtime, exc)
            return runtime

    def _list_outputs(self):
        if self._placeholder is not None:
            return {self._figure_field: self._placeholder}
        return super()._list_outputs()


# ---------------------------------------------------------------------------------------
# Nipype interfaces (the report workflows' nodes)
# ---------------------------------------------------------------------------------------


class _ReportOutputSpec(TraitedSpec):
    out_report = File(exists=True, desc="The reportlet (SVG)")


class _LabelContoursInputSpec(_GuardInputSpec):
    in_file = File(exists=True, mandatory=True, desc="background image")
    in_dseg = File(exists=True, desc="a segmentation: one contour per label")
    in_masks = InputMultiObject(File(exists=True), desc="masks, one contour each")
    mask_names = traits.List(traits.Str, desc="names of in_masks")
    lut_file = File(desc="BIDS dseg.tsv naming the labels of in_dseg")
    brain_mask = File(exists=True, desc="drawn first, in red, and chooses the cuts")
    brain_name = traits.Str("brain", usedefault=True, desc="legend name of brain_mask")
    bbox_mask = File(exists=True, desc="chooses the cuts instead of brain_mask")
    crop_mask = File(exists=True, desc="crop every panel to this mask's bounding box "
                     "(on in_file's grid), and choose the cuts from it")
    title = traits.Str(desc="title above the first row")
    hover_file = File(exists=True, desc="a second background on in_file's grid (the T1w "
                      "on the PET grid), shown on mouse hover with the same contours")


class LabelContoursRPT(FigureGuard, SimpleInterface):
    """:func:`plot_label_contours` of a segmentation's labels and/or a list of masks."""

    input_spec = _LabelContoursInputSpec
    output_spec = _ReportOutputSpec

    def _plot_interface(self, runtime):
        masks, colours, bbox = [], [], None
        if isdefined(self.inputs.brain_mask):
            masks.append((self.inputs.brain_name, self.inputs.brain_mask))
            bbox = self.inputs.brain_mask
        if isdefined(self.inputs.bbox_mask):
            bbox = self.inputs.bbox_mask
        labels = []
        if isdefined(self.inputs.in_dseg):
            lut = read_lut(self.inputs.lut_file if isdefined(self.inputs.lut_file) else None)
            labels += label_masks(self.inputs.in_dseg, lut)
        if isdefined(self.inputs.in_masks):
            names = list(self.inputs.mask_names) if isdefined(self.inputs.mask_names) else []
            for i, path in enumerate(self.inputs.in_masks):
                labels.append((names[i] if i < len(names) else str(i + 1), path))
        colours = (["r"] if masks else []) + _palette(len(labels))
        out = os.path.join(runtime.cwd, "contours.svg")
        title = self.inputs.title if isdefined(self.inputs.title) else None
        crop = self.inputs.crop_mask if isdefined(self.inputs.crop_mask) else None
        hover = self.inputs.hover_file if isdefined(self.inputs.hover_file) else None
        plot_label_contours(self.inputs.in_file, masks + labels, out, bbox=bbox,
                            colours=colours, title=title, crop=crop,
                            hover_background=hover)  # fmt: skip
        self._results["out_report"] = out
        return runtime


class _GuardedResampleInputSpec(_GuardInputSpec):
    input_image = File(exists=True, mandatory=True)
    reference_image = File(exists=True, mandatory=True)
    transforms = InputMultiObject(File(exists=True), mandatory=True)
    invert_transform_flags = traits.List(traits.Bool, mandatory=True)
    interpolation = traits.Str("LanczosWindowedSinc", usedefault=True)


class _GuardedResampleOutputSpec(TraitedSpec):
    out_file = File(exists=True, desc="the resampled image; undefined when it failed")


#: The ``warnings.json`` message of a failed hover image (stage ``report``).
HOVER_FAILED = "T1w on the PET grid failed ({error}); ROI panels show the PET only"


class GuardedResampleRPT(SimpleInterface):
    """``antsApplyTransforms`` for a report figure's input (the T1w on the PET grid, the
    ROI panels' hover state) that never fails the run.

    On error it logs, writes a ``report`` warning (:data:`HOVER_FAILED`) to
    ``warnings_file`` when set, and leaves ``out_file`` undefined, so each
    :class:`LabelContoursRPT` fed by it draws its PET-only panel.
    """

    input_spec = _GuardedResampleInputSpec
    output_spec = _GuardedResampleOutputSpec

    def _run_interface(self, runtime):
        i = self.inputs
        try:
            self._results["out_file"] = _apply(
                i.input_image, i.reference_image, list(i.transforms),
                os.path.join(runtime.cwd, "resampled.nii.gz"), i.interpolation,
                list(i.invert_transform_flags),
            )  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - a figure input never fails the run
            text = f"{type(exc).__name__}: {exc}"
            LOGGER.warning("Report figure input %s failed: %s", i.figure, text)
            if isdefined(i.warnings_file) and i.warnings_file:
                out = Path(i.warnings_file)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps([{"stage": "report",
                                            "message": HOVER_FAILED.format(error=text)}],
                                          indent=2))  # fmt: skip
        return runtime


class _NormalisationInputSpec(_GuardInputSpec):
    t1w = File(exists=True, mandatory=True)
    t1w_mask = File(exists=True, mandatory=True)
    anat2std_xfm = File(exists=True, mandatory=True, desc="Transform(T1W -> template)")
    template_t1w = File(exists=True, mandatory=True)
    template_mask = File(exists=True, mandatory=True)


class NormalisationRPT(FigureGuard, SimpleInterface):
    """:func:`plot_normalisation`."""

    input_spec = _NormalisationInputSpec
    output_spec = _ReportOutputSpec

    def _plot_interface(self, runtime):
        out = os.path.join(runtime.cwd, "normalisation.svg")
        i = self.inputs
        plot_normalisation(i.t1w, i.t1w_mask, i.anat2std_xfm, i.template_t1w,
                           i.template_mask, out)  # fmt: skip
        self._results["out_report"] = out
        return runtime


class _SearchStartInputSpec(_GuardInputSpec):
    t1w = File(exists=True, mandatory=True, desc="the bias-corrected T1w")
    template_mask = File(exists=True, mandatory=True,
                         desc="the warped template brain mask, before the refinement")
    qc_files = InputMultiObject(File(exists=True), desc="the anatomical QC files: "
                                "brain_volume_qc.json, or the run's per-stage QC copy of "
                                "reused anatomy (key brain_volume)")


def search_start_record(qc_files: list[str]) -> dict | None:
    """``initialisation_search.start`` of ``brain_volume_qc.json`` among ``qc_files`` (or
    of the ``brain_volume`` entry of a per-stage QC copy, reused anatomy); None when no
    start point was recorded (anatomy made before the record)."""
    for path in qc_files:
        name = Path(path).name
        if name != "brain_volume_qc.json" and not name.endswith(".anat_preproc_wf.json"):
            continue
        data = json.loads(Path(path).read_text())
        if name != "brain_volume_qc.json":
            data = data.get("brain_volume") or {}
        start = (data.get("initialisation_search") or {}).get("start")
        if isinstance(start, dict) and start.get("start_point_ras"):
            return start
    return None


class SearchStartRPT(FigureGuard, SimpleInterface):
    """:func:`plot_search_start`, the start read from the anatomical QC files; without a
    recorded start (reused anatomy made before the record) a panel that says so."""

    input_spec = _SearchStartInputSpec
    output_spec = _ReportOutputSpec

    def _plot_interface(self, runtime):
        out = os.path.join(runtime.cwd, "search_start.svg")
        i = self.inputs
        start = search_start_record(list(i.qc_files) if isdefined(i.qc_files) else [])
        if start is None:
            Path(out).write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="60">'
                '<text x="10" y="35" font-family="sans-serif" font-size="14">'
                "No head-pose search start was recorded for this anatomy (made before the "
                "record).</text></svg>"
            )
        else:
            plot_search_start(i.t1w, i.template_mask, start, out)
        self._results["out_report"] = out
        return runtime


class _VertexInputSpec(_GuardInputSpec):
    t1w = File(exists=True, mandatory=True, desc="the bias-corrected T1w")
    brain_mask = File(exists=True, mandatory=True, desc="the final brain mask")
    template_mask = File(exists=True, mandatory=True,
                         desc="the warped template brain mask, before the refinement")


class VertexRPT(FigureGuard, SimpleInterface):
    """:func:`plot_vertex`."""

    input_spec = _VertexInputSpec
    output_spec = _ReportOutputSpec

    def _plot_interface(self, runtime):
        out = os.path.join(runtime.cwd, "vertex.svg")
        plot_vertex(self.inputs.t1w, self.inputs.brain_mask, self.inputs.template_mask, out)
        self._results["out_report"] = out
        return runtime


class _CTOverlayInputSpec(_GuardInputSpec):
    ct = File(exists=True, mandatory=True)
    ct2t1w_xfm = File(exists=True, mandatory=True, desc="Transform(CT -> T1W)")
    t1w = File(exists=True, mandatory=True)
    t1w_mask = File(exists=True, mandatory=True)
    hu_window = traits.Either(None, traits.List(traits.Float), default=None, usedefault=True)


class CTOverlayRPT(FigureGuard, SimpleInterface):
    """:func:`plot_ct_overlay`."""

    input_spec = _CTOverlayInputSpec
    output_spec = _ReportOutputSpec

    def _plot_interface(self, runtime):
        out = os.path.join(runtime.cwd, "ct_t1w.svg")
        i = self.inputs
        window = tuple(i.hu_window) if i.hu_window else None
        plot_ct_overlay(i.ct, i.ct2t1w_xfm, i.t1w, i.t1w_mask, out, window)
        self._results["out_report"] = out
        return runtime


class _MotionTracesInputSpec(_GuardInputSpec):
    confounds_file = File(exists=True, mandatory=True)
    frame_starts = traits.List(traits.Float, mandatory=True)
    frame_durations = traits.List(traits.Float, mandatory=True)
    fd_threshold_mm = traits.Float(mandatory=True)


class MotionTracesRPT(FigureGuard, SimpleInterface):
    """:func:`plot_motion_traces`."""

    input_spec = _MotionTracesInputSpec
    output_spec = _ReportOutputSpec

    def _plot_interface(self, runtime):
        out = os.path.join(runtime.cwd, "motion.svg")
        i = self.inputs
        plot_motion_traces(i.confounds_file, i.frame_starts, i.frame_durations,
                           i.fd_threshold_mm, out)  # fmt: skip
        self._results["out_report"] = out
        return runtime


class _TACsInputSpec(_GuardInputSpec):
    tacs_file = File(exists=True, mandatory=True)
    ref_tacs = InputMultiObject(File(exists=True), desc="reference-region TAC files")
    ref_names = traits.List(traits.Str, desc="names of ref_tacs")
    title = traits.Str()
    units = traits.Str()


class TACsRPT(FigureGuard, SimpleInterface):
    """:func:`plot_tacs`."""

    input_spec = _TACsInputSpec
    output_spec = _ReportOutputSpec

    def _plot_interface(self, runtime):
        out = os.path.join(runtime.cwd, "tacs.svg")
        i = self.inputs
        refs = []
        if isdefined(i.ref_tacs):
            names = list(i.ref_names) if isdefined(i.ref_names) else []
            refs = [(names[k] if k < len(names) else str(k + 1), p)
                    for k, p in enumerate(i.ref_tacs)]  # fmt: skip
        plot_tacs(i.tacs_file, out, refs,
                  title=i.title if isdefined(i.title) else None,
                  units=i.units if isdefined(i.units) else None)  # fmt: skip
        self._results["out_report"] = out
        return runtime
