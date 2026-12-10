"""Graph-time registry references and connect_chain (no execution)."""

from pathlib import Path

import pytest
from nipype.interfaces import ants
from nipype.interfaces import utility as niu
from nipype.pipeline import engine as pe

from monkeybiz.transforms.nipype import connect_chain
from monkeybiz.transforms.registry import (
    NMT,
    PETREF,
    T1W,
    Transform,
    TransformRegistry,
    WorkflowOutput,
)


def _xfm(src, dst, path, kind="affine", invertible=True):
    return Transform(src, dst, path, kind, "itk", invertible, True)


def _merge_sources(wf, merge):
    """Map merge input name to (source node name, source field) from the graph."""
    graph = wf._graph
    out = {}
    for u, _, data in graph.in_edges(merge, data=True):
        for src_field, dst_field in data["connect"]:
            out[dst_field] = (u.name, src_field)
    return out


def test_connect_chain_follows_compose_order_and_flags():
    """Two WorkflowOutput hops: NMT -> T1w (nonlinear) and T1w -> PETref (inverted)."""
    wf = pe.Workflow(name="parent")
    anat = pe.Node(niu.IdentityInterface(fields=["std2anat_xfm"]), name="anat_out")
    coreg = pe.Node(niu.IdentityInterface(fields=["petref2anat_xfm"]), name="coreg_out")
    apply = pe.Node(ants.ApplyTransforms(), name="to_pet")
    wf.add_nodes([anat, coreg, apply])

    reg = TransformRegistry()
    reg.add(_xfm(NMT, T1W, WorkflowOutput("anat_out", "std2anat_xfm"), "nonlinear", False))
    reg.add(_xfm(PETREF, T1W, WorkflowOutput("coreg_out", "petref2anat_xfm")))
    chain = reg.compose([NMT, T1W, PETREF])
    # compose lists the last hop first: T1w -> PETref (inverse of PETref -> T1w), then NMT -> T1w
    assert chain == [
        (WorkflowOutput("coreg_out", "petref2anat_xfm"), True),
        (WorkflowOutput("anat_out", "std2anat_xfm"), False),
    ]

    merge = connect_chain(wf, chain, apply)
    assert merge.name == "to_pet_xfms"
    assert _merge_sources(wf, merge) == {
        "in1": ("coreg_out", "petref2anat_xfm"),
        "in2": ("anat_out", "std2anat_xfm"),
    }
    assert apply.inputs.invert_transform_flags == [True, False]
    assert ("out", "transforms") in wf._graph.get_edge_data(merge, apply)["connect"]


def test_connect_chain_mixed_path_and_nested_workflow_output(tmp_path):
    """A rebased WorkflowOutput from a child workflow plus a static Path."""
    child = pe.Workflow(name="anat_preproc_wf")
    child.add_nodes([pe.Node(niu.IdentityInterface(fields=["std2anat_xfm"]), name="outputnode")])
    child_reg = TransformRegistry()
    child_reg.add(_xfm(NMT, T1W, WorkflowOutput("outputnode", "std2anat_xfm"), "nonlinear", False))

    static = tmp_path / "petref2anat.txt"
    static.write_text("")
    parent = pe.Workflow(name="parent")
    parent.add_nodes([child])
    reg = child_reg.rebased(child.name)
    assert reg.get(NMT, T1W).path == WorkflowOutput("anat_preproc_wf.outputnode", "std2anat_xfm")
    reg.add(_xfm(PETREF, T1W, static))
    apply = pe.Node(ants.ApplyTransforms(), name="to_pet")
    parent.add_nodes([apply])

    chain = reg.compose_for_labels([NMT, T1W, PETREF])
    merge = connect_chain(parent, chain, apply)
    assert merge.inputs.in1 == str(static)
    assert _merge_sources(parent, merge) == {"in2": ("anat_preproc_wf", "outputnode.std2anat_xfm")}
    assert apply.inputs.invert_transform_flags == [True, False]


def test_connect_chain_unresolved_node():
    wf = pe.Workflow(name="parent")
    apply = pe.Node(ants.ApplyTransforms(), name="apply")
    chain = [(WorkflowOutput("missing", "xfm"), False)]
    with pytest.raises(ValueError, match="does not resolve"):
        connect_chain(wf, chain, apply)


def test_rebased_keeps_paths_and_original():
    reg = TransformRegistry()
    reg.add(_xfm(T1W, NMT, WorkflowOutput("outputnode", "anat2std_xfm"), "nonlinear", False))
    reg.add(_xfm(PETREF, T1W, Path("/x/petref2anat.txt")))
    moved = reg.rebased("sub_wf.anat_preproc_wf")
    assert moved.get(T1W, NMT).path == WorkflowOutput(
        "sub_wf.anat_preproc_wf.outputnode", "anat2std_xfm"
    )
    assert moved.get(PETREF, T1W).path == Path("/x/petref2anat.txt")
    assert reg.get(T1W, NMT).path == WorkflowOutput("outputnode", "anat2std_xfm")
