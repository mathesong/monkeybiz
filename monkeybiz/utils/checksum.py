"""Content checksum of an image: the stored voxel data and the affine, not the file bytes.

The same animal's T1w appears in several studies, sometimes re-exported with a different
header (description, intent, units, a reordered extension) or recompressed. A file hash
changes with any of those; :func:`image_content_sha256` does not. It hashes the voxel
values as stored (``dataobj.get_unscaled()``, no conversion to float, which is slow and
changes nothing for matching) in native byte order (a big-endian and a little-endian
export of the same data match), their shape and dtype, the scaling that turns them into
values (``scl_slope``, ``scl_inter``; unscaled data count as slope 1, intercept 0) and
the affine rounded to 1e-4 mm, so a header rewrite that keeps the data, the scaling and
the geometry keeps the checksum, and one changed voxel, a changed scaling or a moved
image changes it.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

#: Decimals kept in the affine before hashing (1e-4 mm).
AFFINE_DECIMALS = 4
#: Version of :func:`image_content_sha256` (the checksum cache is invalidated on change).
CHECKSUM_VERSION = 2


def _stored(path: str | Path):
    import nibabel as nib

    img = nib.load(str(path))
    proxy = img.dataobj
    data = proxy.get_unscaled() if hasattr(proxy, "get_unscaled") else np.asarray(proxy)
    affine = np.round(np.asarray(img.affine, dtype=np.float64), AFFINE_DECIMALS) + 0.0
    return img, np.ascontiguousarray(data), affine


def image_content_sha256(path: str | Path) -> str:
    """SHA-256 of an image's stored voxel data (native byte order), shape, dtype, scaling
    and rounded affine.

    Args:
        path: A NIfTI file (anything nibabel reads).

    Returns:
        The hex digest.
    """
    img, data, affine = _stored(path)
    data = data.astype(data.dtype.newbyteorder("="), copy=False)
    # nibabel moves scl_slope/scl_inter from the loaded header to the data proxy (NaN or
    # absent scaling reads as slope 1, intercept 0 there).
    slope = float(getattr(img.dataobj, "slope", 1.0))
    inter = float(getattr(img.dataobj, "inter", 0.0))
    scaling = np.array([slope, inter], dtype=np.float64)
    digest = hashlib.sha256()
    digest.update(f"{data.dtype.str}{data.shape}".encode())
    digest.update(scaling.tobytes())
    digest.update(affine.tobytes())
    digest.update(data.tobytes())
    return digest.hexdigest()

