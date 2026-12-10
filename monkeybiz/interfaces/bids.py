"""Derivative sinks: PETPrep's ``DerivativesDataSink`` plus monkeybiz's sidecar provenance.

``DerivativesDataSink`` is niworkflows' sink subclassed exactly as PETPrep does
(``petprep.interfaces.DerivativesDataSink``: ``out_path_base = ""``, so files land directly
in the output directory, PETPrep's ``bids`` layout). The only addition is three path
patterns (``monkeybiz/data/derivative_patterns.json``) tried before niworkflows' own:
niworkflows 1.15 has no ``pet``-datatype pattern for ``dseg`` images, for masks carrying a
``label`` entity (niworkflows' pattern silently drops the label) or for the ``coverage``
suffix.

Entity order. The ``seg`` entity is not in niworkflows' (pybids-style) configuration; PETPrep
passes it as a custom entity (``allowed_entities=("seg",)``), which the sink inserts
immediately before the suffix. So ``desc="preproc", seg="gtm", suffix="tacs"`` gives
``desc-preproc_seg-gtm_tacs`` (PETPrep's name), a T1w-space atlas is
``desc-preproc_seg-<atlas>_dseg`` (as PETPrep's ``sub-03_desc-preproc_seg-gtm_dseg.nii.gz``,
with no ``space`` entity because anatomical derivatives are in T1w space by default), and
``space="T1w", seg=...`` would give ``space-T1w_seg-<atlas>_dseg`` (``space`` before
``desc`` before ``seg``).

Sidecars. :func:`add_sink` adds a ``sources_<name>`` ``BIDSURI`` node (niworkflows,
the interface PETPrep uses) turning input paths into BIDS URIs against
``DatasetLinks`` (``bids:raw:...`` for the raw dataset, ``bids:templateflow:...``,
``bids::...`` for files of this derivatives dataset), and writes ``ConfigFiles`` (the
species definition, the ``--config`` file and the effective settings, with their
checksums) plus any static metadata (``Atlas``,
``AtlasLevel``, ``TemplateRevision`` for atlas-derived files) into every sidecar.
Sidecars produced in the working directory (TAC, coverage, confounds) are read with
:func:`sidecar_metadata`, which drops their work-directory ``Sources``; the sink
replaces them with the BIDS URIs of the derivative files they came from.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe
from niworkflows.interfaces.bids import BIDS_DERIV_PATTERNS, BIDSURI
from niworkflows.interfaces.bids import DerivativesDataSink as _DDSink

from monkeybiz.conf.loader import DATA_DIR

MONKEYBIZ_PATTERNS: tuple[str, ...] = tuple(
    json.loads((DATA_DIR / "derivative_patterns.json").read_text())["patterns"]
)

#: Entities niworkflows does not know and PETPrep passes as custom entities.
CUSTOM_ENTITIES = ("seg",)


class DerivativesDataSink(_DDSink):
    """PETPrep's sink (``out_path_base = ""``) with monkeybiz's extra path patterns."""

    out_path_base = ""
    _file_patterns = (*MONKEYBIZ_PATTERNS, *BIDS_DERIV_PATTERNS)


@dataclass(frozen=True)
class SinkContext:
    """What every sink of one run needs.

    Attributes:
        output_dir: The derivatives root (``monkeybiz_dir``).
        dataset_links: ``DatasetLinks`` (``raw``, ``templateflow``, ...) for BIDS URIs.
        config_files: ``ConfigFiles`` sidecar value: ``[{layer, path, sha256}]``.
    """

    output_dir: Path
    dataset_links: Mapping[str, Path] = field(default_factory=dict)
    config_files: Sequence[Mapping[str, str]] = ()


# A connection source: (node or workflow, output field such as "outputnode.t1w_preproc").
Connection = tuple[Any, str]


def _connect_or_set(wf: pe.Workflow, value: Any, node: pe.Node, field_name: str) -> None:
    if isinstance(value, tuple) and len(value) == 2 and not isinstance(value[0], str):
        wf.connect(value[0], value[1], node, field_name)
    else:
        setattr(node.inputs, field_name, value)


def derivative_relpath(
    source_file: str | Path,
    ext: str,
    dismiss_entities: Sequence[str] = (),
    **entities: Any,
) -> str:
    """Path, relative to the output directory, that :class:`DerivativesDataSink` will write.

    The same computation as the sink's ``_run_interface`` (entities parsed from
    ``source_file``, ``dismiss_entities`` removed, the given entities set, custom entities
    inserted before the suffix, first matching pattern), done at graph-build time so that
    sidecar ``Sources`` can name derivative files of other sinks as ``bids::`` URIs.

    Args:
        source_file: The raw BIDS file the sink takes its entities from.
        ext: The written extension (``.nii.gz``, ``.tsv``, ``.txt``, ``.h5``).
        dismiss_entities: Entities not carried over from ``source_file``.
        **entities: The sink's entities (``desc``, ``seg``, ``suffix``, ...).
    """
    from bids.layout import Config, parse_file_entities
    from bids.layout.writing import build_path
    from niworkflows.utils.bids import relative_to_root

    sink = DerivativesDataSink
    custom = Config(
        name="custom",
        entities=sink._config_entities_dict,
        default_path_patterns=sink._file_patterns,
    )
    ents = parse_file_entities(
        str(relative_to_root(source_file)), config=["bids", "derivatives", custom]
    )
    for name in dismiss_entities:
        ents.pop(name, None)
    ents["extension"] = ext.lstrip(".")
    ents.update({k: v for k, v in entities.items() if v is not None})
    patterns = list(sink._file_patterns)
    extra = sorted(set(ents) - set(sink._config_entities))
    if extra:
        pat = "_".join(f"{key}-{{{key}}}" for key in extra)
        patterns = [p.replace("_{suffix", f"_{pat}_{{suffix") for p in patterns]
    path = build_path(ents, path_patterns=patterns)
    if not path:
        raise ValueError(f"Could not build a derivative path with entities {ents}")
    return path


def add_sink(
    wf: pe.Workflow,
    name: str,
    ctx: SinkContext,
    *,
    in_file: Connection | str,
    source_file: str | Path,
    ext: str,
    sources: Sequence[str | Path | Connection] = (),
    meta: Mapping[str, Any] | None = None,
    meta_dict: Connection | None = None,
    sidecar: bool = True,
    rename_to: str | None = None,
    dismiss_entities: Sequence[str] = (),
    **entities: Any,
) -> pe.Node:
    """Add a ``DerivativesDataSink`` named ``name`` (and its ``Sources`` node) to ``wf``.

    Args:
        wf: The workflow receiving the nodes.
        name: Sink node name (``ds_<something>``); the URI node is ``sources_<name>``.
        ctx: Output directory, dataset links and config files.
        in_file: ``(node, field)`` of the file to write (or a static path).
        source_file: Raw BIDS file the output entities are taken from.
        ext: Extension of the written file (used only for :attr:`derivative`; the sink
            takes the extension from the input file, as niworkflows does).
        sources: The sidecar's ``Sources``: paths, ``bids:`` URIs (see
            :func:`derivative_uri`) and ``(node, field)`` connections, in order; paths
            are converted to BIDS URIs by the ``BIDSURI`` node.
        meta: Static sidecar fields (``Atlas``, ``AtlasLevel``, ...).
        meta_dict: ``(node, field)`` of a metadata dictionary known only at run time
            (static ``meta`` and ``ConfigFiles`` take priority, as in niworkflows).
        sidecar: False for a file that shares its sidecar with another derivative (an
            atlas ``dseg.tsv`` next to its ``dseg.nii.gz``): no metadata, no JSON written.
        rename_to: Copy ``in_file`` to this basename first (a ``rename_<name>`` node),
            for inputs whose extension is not the derivative's: the sink takes the
            extension from its input (PETPrep's identity HMC file is ``.tfm``).
        dismiss_entities: Entities not carried over from ``source_file`` (``session``
            for anatomical derivatives).
        **entities: BIDS entities (``desc``, ``seg``, ``label``, ``space``, ``suffix``,
            ``from``, ``to``, ``mode``, ``datatype``).

    Returns:
        The sink node (output ``out_file``). Its ``derivative`` attribute holds the path
        it will write, relative to the output directory.
    """
    allowed = tuple(e for e in CUSTOM_ENTITIES if e in entities)
    metadata = {}
    if sidecar:
        metadata = {"ConfigFiles": [dict(f) for f in ctx.config_files], **dict(meta or {})}
    sink = pe.Node(
        DerivativesDataSink(
            base_directory=str(ctx.output_dir),
            allowed_entities=allowed,
            dismiss_entities=list(dismiss_entities),
            compress=ext.endswith(".gz") or None,
            **entities,
            **metadata,
        ),
        name=name,
        run_without_submitting=True,
    )
    wf.add_nodes([sink])  # a sink with only static inputs is not added by connect
    sink.inputs.source_file = str(source_file)
    sink.derivative = derivative_relpath(source_file, ext, dismiss_entities, **entities)
    if rename_to is not None:
        rename = pe.Node(
            niu.Function(
                function=copy_as, input_names=["in_file", "out_name"], output_names=["out"]
            ),
            name=f"rename_{name}",
            run_without_submitting=True,
        )
        rename.inputs.out_name = rename_to
        _connect_or_set(wf, in_file, rename, "in_file")
        in_file = (rename, "out")
    _connect_or_set(wf, in_file, sink, "in_file")
    if meta_dict is not None and sidecar:
        _connect_or_set(wf, meta_dict, sink, "meta_dict")
    if sources and sidecar:
        uris = pe.Node(
            BIDSURI(
                numinputs=len(sources),
                dataset_links={k: str(v) for k, v in ctx.dataset_links.items()},
                out_dir=str(ctx.output_dir),
            ),
            name=f"sources_{name}",
            run_without_submitting=True,
        )
        for i, source in enumerate(sources, start=1):
            value = source if isinstance(source, tuple) else str(source)
            _connect_or_set(wf, value, uris, f"in{i}")
        wf.connect(uris, "out", sink, "Sources")
    return sink


def derivative_uri(sink: pe.Node) -> str:
    """The ``bids::`` URI of the file ``sink`` (made by :func:`add_sink`) will write."""
    return f"bids::{sink.derivative}"


def sidecar_metadata_node(name: str) -> pe.Node:
    """A Function node running :func:`sidecar_metadata` (inputs ``json_file``, ``extra``)."""
    node = pe.Node(
        niu.Function(
            function=sidecar_metadata, input_names=["json_file", "extra"], output_names=["meta"]
        ),
        name=name,
        run_without_submitting=True,
    )
    node.inputs.extra = {}
    return node


# Re-executed by Nipype from its source: builtin annotations only, imports in the body.
def copy_as(in_file: str, out_name: str) -> str:
    """Copy ``in_file`` to ``out_name`` in the working directory; return the new path."""
    import os
    import shutil

    out = os.path.abspath(out_name)
    shutil.copyfile(in_file, out)
    return out


def sidecar_metadata(json_file: str | None = None, extra: dict | None = None) -> dict:
    """Read a work-directory sidecar for a sink's ``meta_dict``, without its ``Sources``.

    Work-directory ``Sources`` are paths inside the working directory; the sink replaces
    them with the BIDS URIs of the derivative files. ``extra`` (for example
    ``{"SegmentationMethod": "atropos"}``) is added on top.
    """
    import json

    meta = {}
    if json_file:
        with open(json_file) as f:
            meta = json.load(f)
    meta.pop("Sources", None)
    meta.update(extra or {})
    return meta


def segmentation_method(qc_json: list) -> dict:
    """``{"SegmentationMethod": ...}`` from the anatomical ``segmentation_qc.json``.

    Function node. ``qc_json`` is the anatomical workflow's QC file list; the value is
    ``segmentation_method`` of ``segmentation_qc.json`` (``"atropos"`` or
    ``"template-prior"``).
    """
    import json
    import os

    for path in qc_json:
        if os.path.basename(path) == "segmentation_qc.json":
            with open(path) as f:
                return {"SegmentationMethod": json.load(f)["segmentation_method"]}
    raise ValueError(f"No segmentation_qc.json among {qc_json}")
