#!/usr/bin/env python
"""Generate ``docs/atlases.md``, the CHARM and SARM region hierarchy, and its data.

CHARM (cortex) and SARM (subcortex) are hierarchical: each has six levels, from a few
lobes or brain divisions at level 1 to the finest parcels at level 6. A region may span
several levels unchanged (same label index, same name), and every region that starts at
level F > 1 subdivides exactly one region of level F - 1.

Two modes:

``--build-hierarchy TEMPLATEFLOW_DIR`` (run once, when the pinned template changes)
    Reads the master tables ``tpl-NMT31Sym_atlas-{CHARM,SARM}_dseg.tsv`` (columns
    ``Index``, ``Abbreviation``, ``Full_Name``, ``First_Level``, ``Last_Level``, rows in
    depth-first order) from ``TEMPLATEFLOW_DIR/tpl-NMT31Sym`` (or from
    ``TEMPLATEFLOW_DIR`` itself when it is the template folder) and writes
    ``monkeybiz/data/luts/{CHARM,SARM}_hierarchy.tsv`` with the columns ``index``,
    ``abbreviation``, ``name``, ``first_level``, ``last_level`` and ``parent`` (the
    parent's index, empty for a level-1 region). The parent of a region starting at level
    F > 1 is the nearest preceding row whose level range contains F - 1. Names are
    normalised as in ``scripts/normalise_luts.py`` (whitespace and ``/`` to ``_``), so they
    are the TAC column names. The build fails unless the regions valid at each level are
    exactly the bundled per-level LUT (``CHARM<level>.tsv``, ``SARM<level>.tsv``).

default
    Writes ``docs/atlases.md`` from the bundled hierarchy files only.
    ``tests/test_atlas_docs.py`` fails when the committed page differs from what this
    script writes.

Usage (from the repository root, in the ``monkeybiz`` environment)::

    python scripts/gen_atlas_docs.py                    # rewrite docs/atlases.md
    python scripts/gen_atlas_docs.py --check            # exit 1 if it is out of date
    python scripts/gen_atlas_docs.py --build-hierarchy ~/.cache/templateflow
"""

from __future__ import annotations

import argparse
import csv
import html
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LUT_DIR = REPO / "monkeybiz" / "data" / "luts"
ATLASES_MD = REPO / "docs" / "atlases.md"
TEMPLATE = "tpl-NMT31Sym"
FAMILIES = ("CHARM", "SARM")
LEVELS = range(1, 7)
COLUMNS = ("index", "abbreviation", "name", "first_level", "last_level", "parent")
DESCRIPTION = {
    "CHARM": "the Cortical Hierarchical Atlas of the Rhesus Macaque: the cerebral cortex.",
    "SARM": "the Subcortical Atlas of the Rhesus Macaque: the structures below the cortex "
    "(basal ganglia, amygdala, hippocampus, thalamus, brainstem and cerebellum).",
}


def _normalise(name: str) -> str:
    """Normalise a region name as ``scripts/normalise_luts.py`` does (the TAC column)."""
    return re.sub(r"[\s/]+", "_", name.strip())


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def read_hierarchy(family: str) -> list[dict]:
    """Read a bundled hierarchy file; levels and indices as int, parent as int or None."""
    rows = []
    for r in _read_tsv(LUT_DIR / f"{family}_hierarchy.tsv"):
        rows.append(
            {
                "index": int(r["index"]),
                "abbreviation": r["abbreviation"],
                "name": r["name"],
                "first_level": int(r["first_level"]),
                "last_level": int(r["last_level"]),
                "parent": int(r["parent"]) if r["parent"] else None,
            }
        )
    return rows


def read_level_lut(family: str, level: int) -> list[tuple[int, str, str]]:
    """The bundled per-level LUT as (index, name, abbreviation) tuples, in file order."""
    return [
        (int(r["index"]), r["name"], r["abbreviation"])
        for r in _read_tsv(LUT_DIR / f"{family}{level}.tsv")
    ]


def valid_at(rows: list[dict], level: int) -> list[dict]:
    """The regions of ``rows`` that are labels of the atlas at ``level``."""
    return [r for r in rows if r["first_level"] <= level <= r["last_level"]]


# --------------------------------------------------------------------------- build mode


def build_hierarchy(master: Path) -> list[dict]:
    """Derive the region tree from a TemplateFlow master table (depth-first rows)."""
    rows = []
    for r in _read_tsv(master):
        first, last = int(r["First_Level"]), int(r["Last_Level"])
        parent = None
        if first > 1:
            parent = next(
                (
                    p["index"]
                    for p in reversed(rows)
                    if p["first_level"] <= first - 1 <= p["last_level"]
                ),
                None,
            )
            if parent is None:
                raise SystemExit(f"{master.name}: no parent for index {r['Index']}")
        rows.append(
            {
                "index": int(r["Index"]),
                "abbreviation": r["Abbreviation"].strip(),
                "name": _normalise(r["Full_Name"]),
                "first_level": first,
                "last_level": last,
                "parent": parent,
            }
        )
    return rows


def check_hierarchy(family: str, rows: list[dict]) -> list[str]:
    """Problems of a hierarchy against the per-level LUTs (an empty list when it holds)."""
    problems = []
    by_index = {r["index"]: r for r in rows}
    for level in LEVELS:
        got = [(r["index"], r["name"], r["abbreviation"]) for r in valid_at(rows, level)]
        if got != read_level_lut(family, level):
            problems.append(f"{family}{level}: regions differ from {family}{level}.tsv")
    for r in rows:
        if r["parent"] is None:
            if r["first_level"] != 1:
                problems.append(f"{family} {r['index']}: no parent below level 1")
            continue
        p = by_index[r["parent"]]
        if p["last_level"] != r["first_level"] - 1:
            problems.append(
                f"{family} {r['index']}: parent {p['index']} ends at level "
                f"{p['last_level']}, child starts at {r['first_level']}"
            )
    has_child = {r["parent"] for r in rows}
    for r in rows:
        if r["last_level"] < max(LEVELS) and r["index"] not in has_child:
            problems.append(
                f"{family} {r['index']}: ends at level {r['last_level']} without subregions"
            )
    return problems


def write_hierarchy(family: str, rows: list[dict]) -> Path:
    """Write ``<family>_hierarchy.tsv`` under the bundled LUT folder."""
    path = LUT_DIR / f"{family}_hierarchy.tsv"
    with path.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow(["" if r[c] is None else r[c] for c in COLUMNS])
    return path


# ---------------------------------------------------------------------------- doc mode


def _levels(r: dict) -> str:
    a, b = r["first_level"], r["last_level"]
    return f"level {a}" if a == b else f"levels {a}-{b}"


def _short_levels(r: dict) -> str:
    a, b = r["first_level"], r["last_level"]
    return f"L{a}" if a == b else f"L{a}-{b}"


def _label(r: dict) -> str:
    """One tree node: name, abbreviation, label index and levels."""
    abbr = (
        ""
        if r["abbreviation"] == r["name"]
        else f" ({html.escape(r['abbreviation'], quote=False)})"
    )
    return (
        f"<code>{html.escape(r['name'], quote=False)}</code>{abbr} · {r['index']} · "
        f"{_short_levels(r)}"
    )


def _tree(rows: list[dict]) -> str:
    """Nested ``<details>`` (regions with subregions) and ``<li>`` (finest regions)."""
    children: dict[int | None, list[dict]] = {}
    for r in rows:
        children.setdefault(r["parent"], []).append(r)
    out: list[str] = []

    def node(r: dict, depth: int) -> None:
        kids = children.get(r["index"], [])
        if not kids:
            out.append(f"<li>{_label(r)}</li>")
            return
        opening = "<details open>" if depth == 0 else "<details>"
        prefix = "" if depth == 0 else "<li>"
        out.append(f"{prefix}{opening}<summary>{_label(r)}</summary>")
        out.append("<ul>")
        for k in kids:
            node(k, depth + 1)
        out.append("</ul>")
        out.append("</details>" + ("" if depth == 0 else "</li>"))

    for root in children[None]:
        node(root, 0)
    return "\n".join(out)


def _chain(r: dict, by_index: dict[int, dict]) -> str:
    names = []
    p = r["parent"]
    while p is not None:
        names.append(by_index[p]["name"])
        p = by_index[p]["parent"]
    return " > ".join(f"`{n}`" for n in reversed(names))


def _table(rows: list[dict]) -> str:
    by_index = {r["index"]: r for r in rows}
    lines = ["| Region | Abbreviation | Index | Levels | Within |", "|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["name"].lower(), r["index"])):
        abbr = r["abbreviation"].replace("|", "\\|")
        lines.append(
            f"| `{r['name']}` | {abbr} | {r['index']} | "
            f"{r['first_level']}-{r['last_level']} | {_chain(r, by_index)} |"
        )
    return "\n".join(lines)


def render() -> str:
    """The whole of ``docs/atlases.md``."""
    data = {f: read_hierarchy(f) for f in FAMILIES}
    counts = "\n".join(
        f"| {level} | {len(valid_at(data['CHARM'], level))} | "
        f"{len(valid_at(data['SARM'], level))} |"
        for level in LEVELS
    )
    parts = [
        "# Atlases and their levels",
        "",
        "<!-- Generated by scripts/gen_atlas_docs.py from "
        "monkeybiz/data/luts/*_hierarchy.tsv, do not edit. -->",
        "",
        "monkeybiz extracts regional TACs, volumes and coverage for every atlas chosen "
        "with `--seg`. The template atlases come from NMT v2 (`tpl-NMT31Sym`) and are "
        "hierarchical:",
        "",
        f"- **CHARM**, {DESCRIPTION['CHARM']}",
        f"- **SARM**, {DESCRIPTION['SARM']}",
        "- **tissue**: the subject's own segmentation (`GM`, `WM`, `CSF`) plus the "
        "template's blood vessels; its TAC table also has a `wholebrain` column.",
        "",
        "CHARM and SARM each come at six levels, from 1 (a few large divisions) to 6 (the "
        "finest parcels). The level is part of the atlas name: `CHARM1` to `CHARM6` and "
        "`SARM1` to `SARM6`. Every level covers the same tissue; a finer level only cuts "
        "it into more regions. Use both a CHARM and a SARM level for the whole brain.",
        "",
        "| Level | CHARM regions | SARM regions |",
        "|---|---|---|",
        counts,
        "",
        "## Choosing levels",
        "",
        "The default atlases are `CHARM2`, `SARM2` and `tissue`. Give `--seg` once per "
        "atlas; the first `--seg` replaces the default list, so name every atlas you want:",
        "",
        "```",
        "monkeybiz BIDS_DIR BIDS_DIR/derivatives/monkeybiz participant \\",
        "    --seg CHARM4 --seg SARM3 --seg tissue",
        "```",
        "",
        "Each chosen atlas gives its own set of files, named with `seg-<atlas>`, for example "
        "`desc-preproc_seg-CHARM4_tacs.tsv`, `desc-preproc_seg-CHARM4_morph.tsv` and "
        "`desc-preproc_seg-CHARM4_coverage.tsv` (see [outputs](outputs.md)). The columns of "
        "a TAC table are the region names shown below. Choosing several levels of one atlas "
        "is fine: each is extracted separately from the same registration.",
        "",
        "There is no settings key for the atlas choice; `--seg` is the way to choose. "
        "Reference regions are chosen separately with `--ref-mask-name` and defined in the "
        "species definition (the `cerebellum` reference is SARM level 3 region 251, "
        "`cerebellar_cortex`), so they do not depend on `--seg`.",
        "",
        "Finer is not always better: a small region holds few PET voxels and gives a noisy "
        "TAC, and regions below the coverage rule are flagged in the TAC sidecar's "
        "`Warnings`. Pick the coarsest level that separates the regions of interest.",
        "",
        "## Reading the hierarchy",
        "",
        "Each region is shown as `name` (abbreviation) · label index · levels. A region "
        "marked `L4-6` is the same region, with the same index and name, at levels 4, 5 "
        "and 6: it is a column of the `CHARM4`, `CHARM5` and `CHARM6` TAC tables alike. "
        "A region marked `L3` exists at level 3 only and is divided into the regions "
        "nested under it at level 4. The abbreviation is shown only when it differs from "
        "the name. Expand a region to see its subregions; to find a region by name, use "
        "the alphabetical table at the end of each atlas (or your browser's search).",
        "",
        "Jump to: [CHARM tree](#charm-cortex), [SARM tree](#sarm-subcortex), "
        "[CHARM regions A-Z](#charm-regions-a-z), [SARM regions A-Z](#sarm-regions-a-z).",
        "",
    ]
    for family, title in (("CHARM", "cortex"), ("SARM", "subcortex")):
        parts += [
            f"## {family}: {title}",
            "",
            _tree(data[family]),
            "",
        ]
    for family in FAMILIES:
        parts += [
            f"## {family} regions A-Z",
            "",
            "Levels are the levels at which the region is a label; *Within* lists the "
            "larger regions that contain it, from level 1 down.",
            "",
            _table(data[family]),
            "",
        ]
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    """Run the generator; return the process exit code."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if docs/atlases.md is stale")
    ap.add_argument(
        "--build-hierarchy",
        metavar="TEMPLATEFLOW_DIR",
        type=Path,
        help="write monkeybiz/data/luts/{CHARM,SARM}_hierarchy.tsv",
    )
    args = ap.parse_args(argv)

    if args.build_hierarchy:
        home = args.build_hierarchy.expanduser()
        tpl = home if home.name == TEMPLATE else home / TEMPLATE
        for family in FAMILIES:
            rows = build_hierarchy(tpl / f"{TEMPLATE}_atlas-{family}_dseg.tsv")
            problems = check_hierarchy(family, rows)
            if problems:
                print("\n".join(problems), file=sys.stderr)
                return 1
            path = write_hierarchy(family, rows)
            print(f"{family}: {len(rows)} regions -> {path.relative_to(REPO)}")
        return 0

    text = render()
    if args.check:
        if ATLASES_MD.read_text() != text:
            print(
                "docs/atlases.md is out of date: run python scripts/gen_atlas_docs.py",
                file=sys.stderr,
            )
            return 1
        return 0
    ATLASES_MD.write_text(text)
    print(f"wrote {ATLASES_MD.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
