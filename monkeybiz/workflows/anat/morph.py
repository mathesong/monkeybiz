"""Anatomical-space morphometry: per-label volumes of a label image (``morph.tsv``).

.. autofunction:: compute_morph

``morph.tsv`` has the columns ``index``, ``name``, ``volume-mm3`` (PETPrep's
morph tables). Volumes are voxel counts times the voxel volume of the image they are
counted on, which is always an anatomical (T1w-grid) image: PET-grid volumes are never
written as ``morph.tsv`` (the PET-grid realisation is the coverage table).

The ``tissue`` atlas table has one more row after the LUT labels, ``wholebrain``
(:data:`WHOLEBRAIN_LABEL`): the volume of the T1w brain mask, with index ``n/a`` (it is
not a label of the segmentation). It pairs the ``wholebrain`` column of the tissue TACs
(the brain-mask mean, the values of ``label-wholebrain_desc-preproc_tacs.tsv``), so the
PETFit rule "every TAC column is a morph name" holds.
"""

from __future__ import annotations

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

MORPH_COLUMNS = ("index", "name", "volume-mm3")
#: Region name of the whole-brain TAC (``label-wholebrain``) and of the brain-mask row
#: of the tissue tables; reserved, so no reference region may use it.
WHOLEBRAIN_LABEL = "wholebrain"
#: ``index`` of the whole-brain row: it is no label of the segmentation (BIDS n/a).
WHOLEBRAIN_INDEX = "n/a"


# Re-executed by Nipype from its source: builtin annotations only, imports in the body.
def compute_morph(
    dseg: str,
    lut: str,
    out_tsv: str,
    brain_mask: str | None = None,
    add_wholebrain: bool = False,
) -> str:
    """Write the volume of every LUT label found in ``dseg`` to ``out_tsv``.

    Each row of the LUT (columns ``index`` and ``name``; further columns are ignored)
    gives one row of the output, in LUT order: the number of voxels of ``dseg`` equal to
    ``index`` times the voxel volume in mm3. LUT labels absent from the image are kept
    with volume 0; image labels absent from the LUT (including the background 0 unless
    the LUT lists it) are not reported. Label values are rounded to the nearest integer,
    so a float-typed label image is read correctly.

    Args:
        dseg: Label image in anatomical space.
        lut: Tab-separated look-up table with at least ``index`` and ``name``.
        out_tsv: Output path; a relative path is taken from the working directory.
        brain_mask: The T1w brain mask (``add_wholebrain`` only).
        add_wholebrain: Append the row ``n/a``, ``wholebrain``, the volume of the
            non-zero voxels of ``brain_mask`` (the tissue atlas).

    Returns:
        The absolute path of the written table (columns ``index``, ``name``,
        ``volume-mm3``).
    """
    import csv
    import os

    import nibabel as nib
    import numpy as np

    img = nib.load(dseg)
    labels = np.rint(np.asanyarray(img.dataobj)).astype(np.int64)
    voxel_mm3 = float(np.prod(img.header.get_zooms()[:3]))
    values, counts = np.unique(labels, return_counts=True)
    count_of = dict(zip(values.tolist(), counts.tolist(), strict=True))

    with open(lut, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    missing = {"index", "name"} - set(rows[0] if rows else {})
    if missing:
        raise ValueError(f"LUT {lut} lacks the column(s) {sorted(missing)}")

    out = os.path.abspath(out_tsv)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["index", "name", "volume-mm3"])
        for row in rows:
            index = int(row["index"])
            writer.writerow([index, row["name"], count_of.get(index, 0) * voxel_mm3])
        if add_wholebrain:
            from monkeybiz.workflows.anat.morph import WHOLEBRAIN_INDEX, WHOLEBRAIN_LABEL

            if brain_mask is None:
                raise ValueError("add_wholebrain needs the brain mask")
            mask = nib.load(brain_mask)
            n = int(np.count_nonzero(np.asanyarray(mask.dataobj)))
            mask_mm3 = float(np.prod(mask.header.get_zooms()[:3]))
            writer.writerow([WHOLEBRAIN_INDEX, WHOLEBRAIN_LABEL, n * mask_mm3])
    return out


def init_morph_node(name: str = "morph", iterfield: list[str] | None = None) -> pe.Node:
    """Return a Nipype ``Function`` node (or ``MapNode``) running :func:`compute_morph`.

    Args:
        name: Node name.
        iterfield: Inputs to iterate over (for example ``["dseg", "lut", "out_tsv"]``);
            ``None`` builds a plain ``Node``.

    Returns:
        A node with inputs ``dseg``, ``lut``, ``out_tsv``, ``brain_mask``,
        ``add_wholebrain`` and output ``morph_tsv``.
    """
    interface = niu.Function(
        function=compute_morph,
        input_names=["dseg", "lut", "out_tsv", "brain_mask", "add_wholebrain"],
        output_names=["morph_tsv"],
    )
    if iterfield:
        return pe.MapNode(interface, iterfield=iterfield, name=name)
    return pe.Node(interface, name=name)
