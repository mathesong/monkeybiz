"""Tests for the image content checksum (``monkeybiz/utils/checksum.py``)."""

import gzip
import io
import shutil

import nibabel as nib
import numpy as np

from monkeybiz.utils.checksum import image_content_sha256


def _t1w(synthetic_bids):
    return next(synthetic_bids.glob("sub-01/ses-01/anat/*_T1w.nii.gz"))


def test_rewritten_header_keeps_the_checksum(synthetic_bids, tmp_path):
    t1w = _t1w(synthetic_bids)
    img = nib.load(t1w)
    hdr = img.header.copy()
    hdr["descrip"] = b"re-exported by another tool"
    hdr["cal_max"] = 1234.0
    hdr["xyzt_units"] = 0
    hdr["intent_name"] = b"whatever"
    out = tmp_path / "reexported.nii"  # uncompressed, other file name
    nib.Nifti1Image(np.asarray(img.dataobj), img.affine, hdr).to_filename(out)
    assert out.read_bytes() != gzip.decompress(t1w.read_bytes())
    assert image_content_sha256(out) == image_content_sha256(t1w)
    # A copy (another file, same bytes) matches too.
    copy = shutil.copy(t1w, tmp_path / "copy_T1w.nii.gz")
    assert image_content_sha256(copy) == image_content_sha256(t1w)


def test_one_changed_voxel_or_a_moved_image_changes_the_checksum(synthetic_bids, tmp_path):
    t1w = _t1w(synthetic_bids)
    img = nib.load(t1w)
    data = np.asarray(img.dataobj).copy()
    data[tuple(s // 2 for s in data.shape)] += 1
    changed = tmp_path / "changed.nii.gz"
    nib.Nifti1Image(data, img.affine, img.header).to_filename(changed)
    assert image_content_sha256(changed) != image_content_sha256(t1w)
    affine = img.affine.copy()
    affine[0, 3] += 0.01  # 10 micrometres
    moved = tmp_path / "moved.nii.gz"
    nib.Nifti1Image(np.asarray(img.dataobj), affine, img.header).to_filename(moved)
    assert image_content_sha256(moved) != image_content_sha256(t1w)


def test_scaling_changes_the_checksum_and_byte_order_does_not(synthetic_bids, tmp_path):
    """The scaling that turns stored values into intensities is part of the content;
    the byte order of the file is not."""
    t1w = _t1w(synthetic_bids)
    img = nib.load(t1w)
    data = np.asarray(img.dataobj.get_unscaled())
    base = tmp_path / "base.nii"
    nib.Nifti1Image(data, img.affine, img.header).to_filename(base)

    def with_scaling(name, slope, inter):
        # Patch the header in place: nibabel recomputes the scaling of in-memory data.
        raw = bytearray(base.read_bytes())
        hdr = nib.Nifti1Header.from_fileobj(io.BytesIO(bytes(raw)))
        hdr["scl_slope"], hdr["scl_inter"] = slope, inter
        raw[: len(hdr.binaryblock)] = hdr.binaryblock
        (tmp_path / name).write_bytes(bytes(raw))
        return tmp_path / name

    with_scaling("scaled.nii", 2.0, 10.0)
    assert image_content_sha256(tmp_path / "scaled.nii") != image_content_sha256(base)
    # slope 1, intercept 0 is the same content as no scaling
    assert image_content_sha256(with_scaling("unit.nii", 1.0, 0.0)) == image_content_sha256(base)
    assert image_content_sha256(with_scaling("nan.nii", np.nan, 0.0)) == image_content_sha256(base)

    # The same values stored big-endian: the file bytes differ, the checksum does not.
    swapped = data.astype(data.dtype.newbyteorder(">"))
    hdr = img.header.copy().as_byteswapped(">")
    nib.Nifti1Image(swapped, img.affine, hdr).to_filename(tmp_path / "big.nii")
    stored = np.asarray(nib.load(tmp_path / "big.nii").dataobj.get_unscaled())
    assert stored.dtype.byteorder == ">"
    assert (tmp_path / "big.nii").read_bytes() != base.read_bytes()
    assert image_content_sha256(tmp_path / "big.nii") == image_content_sha256(base)
