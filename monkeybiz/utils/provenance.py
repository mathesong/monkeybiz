"""A short hash of the source of the helper modules a Nipype Function node imports.

Nipype hashes a Function node by its inputs and the source of the function itself, not
by the source of what the function imports at run time. A QC node whose helper changed
in an upgrade (for example :func:`monkeybiz.workflows.anat.brainmask.search_qc` called by
``check_brain_volume``) would otherwise be found cached in a reused working directory and
keep its old QC. Such nodes take a ``code_hash`` input set to :func:`helper_source_hash`
of the modules they import, so any change to those modules reruns them.
"""

from __future__ import annotations

import hashlib
import importlib.util
from functools import cache
from pathlib import Path

#: Hex digits kept (a node input, not a security digest).
HASH_LENGTH = 12


@cache
def helper_source_hash(*modules: str) -> str:
    """First :data:`HASH_LENGTH` hex digits of the sha256 of the modules' source files.

    Args:
        modules: Dotted module names, hashed in the order given.
    """
    digest = hashlib.sha256()
    for name in modules:
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None:
            raise ValueError(f"module {name!r} not found")
        digest.update(name.encode())
        digest.update(Path(spec.origin).read_bytes())
    return digest.hexdigest()[:HASH_LENGTH]
