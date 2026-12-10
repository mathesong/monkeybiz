"""Transform registry: every transform carries an explicit source and destination space.

Direction convention
--------------------
``Transform(src, dst)`` maps points from ``src`` to ``dst``: an anatomical location at
physical position ``x`` in ``src`` sits at ``T(x)`` in ``dst``. The file stores that
transform in its own format's convention:

* ``convention="itk"`` (ITK/ANTs ``.txt``, ``.mat``, ``.h5``, displacement field). ITK stores
  transforms in *resampling* form: the file's point map goes from ``dst`` physical points
  (LPS) back to ``src`` physical points. Therefore, with no inverse flag::

      antsApplyTransforms -i <image in src> -r <grid in dst> -t <file>

  resamples a ``src`` image onto the ``dst`` grid. This is what ``antsRegistration``
  writes as its forward ("moving to fixed") output, with ``src = moving`` and
  ``dst = fixed`` (the file maps fixed points to moving points and pulls moving
  intensities onto the fixed grid). It is also what a PETPrep/nipreps
  ``from-<a>_to-<b>_mode-image_xfm`` file holds: ``from-orig_to-petref`` is
  ``Transform(PETORIG, PETREF)`` and ``from-petref_to-T1w`` is ``Transform(PETREF, T1W)``.
* ``convention="lta"`` (FreeSurfer LTA, type 1). The file stores the forward RAS-to-RAS
  point map from its ``src volume`` to its ``dst volume``, i.e. ``src`` to ``dst``.
  ``lta_convert --inlta f.lta --outitk f.txt`` writes the ITK file of the *same*
  ``Transform(src, dst)`` (FreeSurfer calls ITK an "inverse LPS2LPS" format).

``monkeybiz.transforms.convert.point_map_ras`` returns the ``src`` to ``dst`` RAS matrix of
a linear ``Transform`` for either convention.

Composition
-----------
``compose([A, B, C])`` returns ``[(path, inverse), ...]`` to pass, in list order, as
``-t path`` (or ``-t [path,1]`` when ``inverse``) to resample an image in ``A`` onto a
grid in ``C``. The list runs *against* the path: the ``B``-to-``C`` hop first, the
``A``-to-``B`` hop last. ANTs documents ``-t X -t Y`` as applying ``Y`` (the last listed)
first, which is true of the image: the ``A`` image is carried to ``B`` by ``Y`` and then
to ``C`` by ``X``. For the output-grid points the order is the reverse: a ``C`` grid point
goes through ``X`` first (to ``B``) and then ``Y`` (to ``A``), where the intensity is
read (the familiar ``-t 1Warp.nii.gz -t 0GenericAffine.mat``: the affine is the first
hop from the moving image and is listed last). ``tests/test_transforms.py`` checks the
order with ``antsApplyTransforms`` on two non-commuting hops. A hop stored the other way
round, ``Transform(B, A)``, is used with ``inverse=True`` if it is ``invertible``;
nonlinear fields are not invertible by flag, so register their inverse field as its own
transform.

Graph-time references (``WorkflowOutput``)
------------------------------------------
Nipype workflows are built before any file exists, so a transform produced by a workflow
is registered with ``path=WorkflowOutput(node, field)`` instead of a ``Path``: the
Nipype node and output field that will carry the file at run time. A ``Path`` is used for
files that exist at build time (for example a template transform).

Relativity rule: ``WorkflowOutput.node`` is the dotted node name relative to the
workflow that carries the registry (``wf.registry``), and a workflow that merges a child
workflow's registry must first re-root it with ``child.registry.rebased(child.name)``, so
that every ``node`` resolves with ``wf.get_node(node)`` on the workflow that connects
it. For example ``init_anat_preproc_wf`` registers
``WorkflowOutput("outputnode", "anat2std_xfm")`` in its own ``wf.registry``; a parent
holding that workflow as ``anat_preproc_wf`` merges
``anat_wf.registry.rebased("anat_preproc_wf")``, where the node is
``"anat_preproc_wf.outputnode"``.

``compose()`` and ``compose_for_labels()`` only order the entries and attach invert
flags; they work the same for ``Path`` and ``WorkflowOutput`` entries.
``monkeybiz.transforms.nipype.connect_chain(wf, chain, dest_node)`` turns their output
into Nipype connections: a ``Merge`` node whose inputs follow the list order (each
``WorkflowOutput`` connected, each ``Path`` set as a static input) feeding
``dest_node.transforms``, and the invert flags set on ``dest_node``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class Space:
    """A named coordinate space, for example ``"PETref"`` or ``"NMT31Sym"``."""

    name: str


PETORIG = Space("PETorig")
PETREF = Space("PETref")
CT = Space("CT")
#: A donor animal's CT (the surrogate T1w stage's CT-to-CT bridge).
CTDONOR = Space("CTdonor")
T1W = Space("T1w")
NMT = Space("NMT31Sym")


@dataclass(frozen=True)
class WorkflowOutput:
    """A Nipype node output that will hold a transform file at run time.

    Attributes:
        node: Dotted node name relative to the workflow that carries the registry (see
            the module docstring's relativity rule), for example ``"outputnode"`` or
            ``"anat_preproc_wf.outputnode"``.
        field: Output field of that node, for example ``"anat2std_xfm"``.
    """

    node: str
    field: str

    def rebased(self, prefix: str) -> WorkflowOutput:
        """Return the same output seen from the workflow that contains ``prefix``."""
        return WorkflowOutput(f"{prefix}.{self.node}", self.field)


@dataclass(frozen=True)
class Transform:
    """A transform mapping points from ``src`` to ``dst`` (see the module docstring)."""

    src: Space
    dst: Space
    path: Path | WorkflowOutput
    kind: Literal["rigid", "affine", "nonlinear", "per-frame-rigid"]
    convention: Literal["itk", "lta"]
    invertible: bool
    label_safe: bool

    def __post_init__(self) -> None:
        if self.src == self.dst:
            raise ValueError(f"Transform from {self.src.name} to itself: {self.path}")
        if self.kind == "nonlinear" and self.invertible:
            raise ValueError(
                f"Nonlinear transform {self.path} cannot be inverted by antsApplyTransforms; "
                "register the inverse field as a separate Transform instead."
            )


class TransformNotFound(LookupError):
    """No transform is registered between two spaces, in either direction."""


class NotInvertible(ValueError):
    """A composition needs the inverse of a transform that is not invertible."""


class NotLabelSafe(ValueError):
    """A label image would be resampled through a transform not marked ``label_safe``."""


class TransformRegistry:
    """Transforms keyed by ``(src, dst)``; see the module docstring for conventions."""

    def __init__(self) -> None:
        """Create an empty registry."""
        self._transforms: dict[tuple[Space, Space], Transform] = {}

    def add(self, t: Transform) -> None:
        """Register ``t``; a second transform for the same ``(src, dst)`` is an error."""
        key = (t.src, t.dst)
        if key in self._transforms:
            raise ValueError(
                f"A transform from {t.src.name} to {t.dst.name} is already registered: "
                f"{self._transforms[key].path}"
            )
        self._transforms[key] = t

    def transforms(self) -> list[Transform]:
        """Return every registered transform, in registration order."""
        return list(self._transforms.values())

    def update(self, other: TransformRegistry) -> None:
        """Register every transform of ``other``; a duplicate ``(src, dst)`` raises ValueError."""
        for t in other.transforms():
            self.add(t)

    def rebased(self, prefix: str) -> TransformRegistry:
        """Return a copy whose ``WorkflowOutput`` nodes are prefixed with ``prefix``.

        Use it before merging a child workflow's registry into its parent's:
        ``parent.registry.update(child.registry.rebased(child.name))``. ``Path`` entries
        are unchanged.
        """
        out = TransformRegistry()
        for t in self.transforms():
            if isinstance(t.path, WorkflowOutput):
                t = replace(t, path=t.path.rebased(prefix))
            out.add(t)
        return out

    def get(self, src: Space, dst: Space) -> Transform:
        """Return the transform registered exactly as ``src`` to ``dst``."""
        try:
            return self._transforms[(src, dst)]
        except KeyError:
            raise TransformNotFound(
                f"No transform registered from {src.name} to {dst.name}"
            ) from None

    def _hops(self, path: list[Space]) -> list[tuple[Transform, bool]]:
        if len(path) < 2:
            raise ValueError(f"A path needs at least two spaces, got {path}")
        hops = []
        for a, b in zip(path[:-1], path[1:], strict=True):
            if (a, b) in self._transforms:
                t, inverse = self._transforms[(a, b)], False
            elif (b, a) in self._transforms:
                t, inverse = self._transforms[(b, a)], True
                if not t.invertible:
                    raise NotInvertible(
                        f"Going from {a.name} to {b.name} needs the inverse of {t.path}, "
                        "which is not invertible"
                    )
            else:
                raise TransformNotFound(
                    f"No transform registered between {a.name} and {b.name} (either direction)"
                )
            if t.convention != "itk" or t.kind == "per-frame-rigid":
                raise ValueError(
                    f"{t.path} ({t.convention}, {t.kind}) cannot be passed to "
                    "antsApplyTransforms; convert it to a single ITK transform first"
                )
            hops.append((t, inverse))
        return hops

    def compose(self, path: list[Space]) -> list[tuple[Path | WorkflowOutput, bool]]:
        """Return ``antsApplyTransforms -t`` arguments resampling ``path[0]`` onto ``path[-1]``.

        Args:
            path: Spaces from the input image's space to the reference grid's space.

        Returns:
            ``(file, inverse)`` pairs in command-line order (last hop first).

        Raises:
            TransformNotFound: A hop has no transform in either direction.
            NotInvertible: A hop needs the inverse of a non-invertible transform.
            ValueError: A hop is an LTA file or a per-frame-rigid (multi-transform)
                file, which antsApplyTransforms cannot apply; convert it to a single
                ITK transform first. Also raised for a path shorter than two spaces.
        """
        return [(t.path, inverse) for t, inverse in reversed(self._hops(path))]

    def compose_for_labels(self, path: list[Space]) -> list[tuple[Path | WorkflowOutput, bool]]:
        """Like :meth:`compose`, but raise :class:`NotLabelSafe` for unsafe transforms."""
        hops = self._hops(path)
        for t, _ in hops:
            if not t.label_safe:
                raise NotLabelSafe(
                    f"{t.path} ({t.src.name} to {t.dst.name}) is not marked label_safe"
                )
        return [(t.path, inverse) for t, inverse in reversed(hops)]
