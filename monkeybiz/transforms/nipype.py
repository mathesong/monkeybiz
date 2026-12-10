"""Turn a composed transform chain into Nipype connections (see ``registry`` docstring)."""

from __future__ import annotations

from pathlib import Path

from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.transforms.registry import Space, TransformRegistry, WorkflowOutput


def _connect_path(wf: pe.Workflow, path: Path | WorkflowOutput, dest, dest_field: str) -> None:
    """Connect a ``WorkflowOutput`` resolved in ``wf`` to ``dest``, or set a ``Path``.

    For a nested ``node`` such as ``"anat_preproc_wf.outputnode"`` the connection is made
    from the child workflow ``anat_preproc_wf`` with the source ``"outputnode.<field>"``,
    as Nipype requires.

    Raises:
        ValueError: The ``WorkflowOutput`` does not resolve in ``wf``.
    """
    if not isinstance(path, WorkflowOutput):
        setattr(dest.inputs, dest_field, str(path))
        return
    top, _, rest = path.node.partition(".")
    source_node = wf.get_node(top)
    if source_node is None:
        raise ValueError(f"{path} does not resolve in workflow {wf.name!r}")
    wf.connect(source_node, f"{rest}.{path.field}" if rest else path.field, dest, dest_field)


def connect_chain(
    wf: pe.Workflow,
    chain: list[tuple[Path | WorkflowOutput, bool]],
    dest_node: pe.Node,
    transforms_field: str = "transforms",
    flags_field: str = "invert_transform_flags",
) -> pe.Node:
    """Feed ``registry.compose(...)`` output to ``dest_node`` in list order.

    Builds a ``Merge(len(chain))`` node named ``<dest_node.name>_xfms`` in ``wf``. Entry
    ``i`` (0-based) goes to merge input ``in<i+1>``: a :class:`WorkflowOutput` is connected
    from ``wf.get_node(...)`` (for a nested ``node`` such as ``"anat_preproc_wf.outputnode"``
    the connection is made from the child workflow ``anat_preproc_wf`` with the source
    ``"outputnode.<field>"``, as Nipype requires), a ``Path`` is set as a static input.
    The merge output is connected to ``dest_node.<transforms_field>`` and the invert flags
    are set on ``dest_node.<flags_field>``.

    Args:
        wf: Workflow that contains (or will contain) ``dest_node`` and relative to which
            every ``WorkflowOutput.node`` resolves.
        chain: ``(path, inverse)`` pairs from ``compose`` or ``compose_for_labels``.
        dest_node: For example an ``ants.ApplyTransforms`` node.
        transforms_field: Input of ``dest_node`` receiving the transform list.
        flags_field: Input of ``dest_node`` receiving the invert flags.

    Returns:
        The ``Merge`` node.
    """
    if not chain:
        raise ValueError("Empty transform chain")
    merge = pe.Node(niu.Merge(len(chain)), name=f"{dest_node.name}_xfms")
    for i, (path, _) in enumerate(chain, start=1):
        _connect_path(wf, path, merge, f"in{i}")
    wf.connect(merge, "out", dest_node, transforms_field)
    setattr(dest_node.inputs, flags_field, [inverse for _, inverse in chain])
    return merge


def connect_transform(
    wf: pe.Workflow,
    registry: TransformRegistry,
    src: Space,
    dst: Space,
    dest_node: pe.Node | pe.Workflow,
    dest_field: str,
) -> None:
    """Connect the file registered for exactly ``Transform(src, dst)`` to ``dest_node``.

    For consumers that take one transform file through an ``inputnode`` field (the
    ownership rule of :mod:`monkeybiz.transforms.registry`): the parent looks the hop up
    in the registry it owns instead of naming the producing node by hand. A
    ``WorkflowOutput`` is resolved relative to ``wf`` as in :func:`connect_chain`; a
    ``Path`` is set as a static input.

    Raises:
        TransformNotFound: No transform is registered as ``src`` to ``dst``.
        ValueError: The ``WorkflowOutput`` does not resolve in ``wf``.
    """
    _connect_path(wf, registry.get(src, dst).path, dest_node, dest_field)
