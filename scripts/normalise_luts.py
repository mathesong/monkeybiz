#!/usr/bin/env python
"""Write the normalised atlas LUTs bundled under ``monkeybiz/data/luts/``.

Reads the tpl-NMT31Sym CHARM (levels 1 to 6) and SARM (levels 1 to 6) look-up tables
from ``$TEMPLATEFLOW_HOME`` (default ``~/.cache/templateflow``; file names as in
``docs/template-inventory.md``) and writes one ``<LABEL>.tsv`` per atlas, where LABEL is
the atlas label used in the species YAML (``CHARM1`` .. ``CHARM6``, ``SARM1`` ..
``SARM6``).

Every output is tab-separated with the header ``index``, ``name``, ``abbreviation``:

The sources are tab-separated with the header ``Index, Abbreviation, Full_Name,
First_Level, Last_Level``: ``name`` is ``Full_Name`` and ``abbreviation`` is
``Abbreviation``.

In ``name`` every run of whitespace and every ``/`` is replaced by ``_`` (a few CHARM
and SARM names contain ``/``, for example ``SNr/c``). The script fails if the result
is not unique within a LUT. PETPrep's ``ExtractTACs`` names TAC columns from the second
LUT column, so ``name`` is what appears in TACs and ``morph.tsv``.

Usage:
    python scripts/normalise_luts.py [TEMPLATEFLOW_HOME]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

TEMPLATE = "tpl-NMT31Sym"
OUT_DIR = Path(__file__).resolve().parent.parent / "monkeybiz" / "data" / "luts"


def sources() -> dict[str, str]:
    """Map each atlas label to its TemplateFlow LUT file name."""
    out = {}
    for atlas in ("CHARM", "SARM"):
        for level in range(1, 7):
            out[f"{atlas}{level}"] = f"{TEMPLATE}_atlas-{atlas}_desc-level{level}_dseg.tsv"
    return out


def read_lut(label: str, path: Path) -> pd.DataFrame:
    """Read one TemplateFlow LUT into ``index``, ``name``, ``abbreviation`` columns."""
    raw = pd.read_csv(path, sep="\t", dtype={"Abbreviation": str, "Full_Name": str})
    lut = pd.DataFrame({"index": raw["Index"], "name": raw["Full_Name"],
                        "abbreviation": raw["Abbreviation"]})
    lut["index"] = lut["index"].astype(int)
    lut["name"] = lut["name"].str.strip().str.replace(r"[\s/]+", "_", regex=True)
    if lut["name"].duplicated().any() or lut["index"].duplicated().any():
        raise SystemExit(f"{label}: duplicate index or name after normalisation")
    return lut


def main(argv: list[str]) -> int:
    """Write every normalised LUT; return the process exit code."""
    home = argv[1] if len(argv) > 1 else os.environ.get("TEMPLATEFLOW_HOME",
                                                        "~/.cache/templateflow")
    tpl_dir = Path(home).expanduser() / TEMPLATE
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for label, name in sources().items():
        lut = read_lut(label, tpl_dir / name)
        lut.to_csv(OUT_DIR / f"{label}.tsv", sep="\t", index=False)
        print(f"{label}: {len(lut)} rows from {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
