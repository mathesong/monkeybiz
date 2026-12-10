"""Run-wide configuration of monkeybiz, a nipreps-style mirror of ``petprep.config``.

The module holds one class per section, used as a class-level singleton (never
instantiated), exactly as ``petprep.config`` does: ``environment`` (read-only platform
facts), ``nipype``, ``execution``, ``workflow``, ``loggers``, ``seeds``, plus a
``monkeybiz`` section holding the settings and species definition
(:class:`~monkeybiz.conf.MonkeybizConfig`) and their provenance (``ConfigFiles``).
Section and field names are PETPrep's wherever PETPrep has the same concept, so a
monkeybiz ``config.toml`` reads like a PETPrep one. The command line fills these
sections by matching argparse ``dest`` names to field names (:func:`from_dict`), and
the TOML snapshot written to ``<work_dir>/<run_uuid>/config.toml`` can be read back
with :func:`load`.

Fields of ``petprep.config`` 0.0.10 deliberately left out, because monkeybiz has no
matching feature:

- ``execution``: ``bids_database_dir`` (the layout is indexed in memory), ``debug``,
  ``fs_subjects_dir`` (no FreeSurfer recon-all),
  ``md_only_boilerplate``, ``output_layout`` (monkeybiz always writes the ``bids``
  layout), ``petprep_dir`` (renamed ``monkeybiz_dir``), ``sloppy``, ``track_carbon``,
  ``country_code``, ``aggr_ses_reports``, ``tracer_label``, ``rec_label``, ``run_label``,
  ``combine_runs``, ``task_id``.
- ``workflow``: ``pet2anat_dof``, ``pet2anat_init``, ``pet2anat_method``,
  ``pet2anat_method_specified``, ``pet2anat_crop``, ``pet2anat_crop_fallback``,
  ``pet2anat_crop_fallback_threshold``, ``anatref`` (monkeybiz's PET to T1w
  registration is its own CT-initialised ANTs rigid), ``cifti_output``, ``hires``,
  ``fs_no_resume``, ``run_reconall``, ``run_msmsulc``, ``medial_surface_nan``,
  ``project_goodvoxels`` (no FreeSurfer surfaces, no PETSurfer), ``ignore``, ``force``,
  ``longitudinal``, ``subject_anatomical_reference`` (one T1w per subject),
  ``regressors_all_comps``, ``regressors_dvars_th``, ``regressors_fd_th`` (the FD
  threshold is the setting ``fd_threshold_mm``), ``skull_strip_fixed_seed``,
  ``skull_strip_template``, ``skull_strip_t1w`` (template-prior brain extraction
  against NMT), ``spaces`` (no MNI output spaces; see ``execution.output_spaces``),
  ``pvc_tool``, ``pvc_method``, ``pvc_psf``, ``ref_mask_index``.
- ``init_spaces()``: PETPrep always adds ``MNI152NLin2009cAsym``; monkeybiz has no MNI
  outputs.

monkeybiz additions: ``execution.anat_derivatives`` (``--anat-derivatives``),
``execution.anat_derivatives_force`` (``--anat-derivatives-force``),
``execution.cmdline``, ``environment.hostname``, ``python_version``, ``ants_version``,
``freesurfer_version`` and ``fsl_version``, ``execution.dry_run``, ``execution.monkeybiz_dir``,
``workflow.ct_init``, ``workflow.use_atropos``, ``workflow.force_atropos``,
``workflow.twa_window``, ``workflow.coreg_dof``, ``workflow.t1w_orientation``,
``workflow.ct_starts``, ``workflow.surrogate_anat``,
``workflow.surrogate_subjects``, and the
``monkeybiz`` section. ``seg`` and ``ref_mask_name`` are lists (several atlases and
reference regions per run).
"""

from __future__ import annotations

import copy
import logging
import os
import platform
import random
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pathlib import Path
from time import strftime
from typing import Any
from uuid import uuid4

from monkeybiz import __version__
from monkeybiz.utils.environment import find_fs_license

# Must be set before anything imports nipype or petprep (monkeybiz/__init__ does it too).
os.environ.setdefault("NIPYPE_NO_ET", "1")


def _dist_version(name: str) -> str | None:
    try:
        return _pkg_version(name)
    except PackageNotFoundError:
        return None


def _free_mem_gb() -> float | None:
    try:
        from psutil import virtual_memory

        return round(virtual_memory().available / 1024**3, 1)
    except ImportError:
        return None


def _overcommit() -> tuple[str, str]:
    policy, limit = "n/a", "n/a"
    try:
        path = Path("/proc/sys/vm/overcommit_memory")
        if path.exists():
            policy = {"0": "heuristic", "1": "always", "2": "never"}.get(
                path.read_text().strip(), "unknown"
            )
            if policy != "never":
                kbytes = Path("/proc/sys/vm/overcommit_kbytes")
                if kbytes.exists():
                    limit = kbytes.read_text().strip()
                ratio = Path("/proc/sys/vm/overcommit_ratio")
                if limit in ("0", "n/a") and ratio.exists():
                    limit = f"{ratio.read_text().strip()}%"
    except OSError:
        pass
    return policy, limit


def _ants_version() -> str | None:
    """``antsRegistration --version`` ("ANTs Version: 2.5.4.dev..."), or None."""
    import subprocess

    try:
        out = subprocess.run(
            ["antsRegistration", "--version"], capture_output=True, text=True, timeout=30
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        if "Version:" in line:
            return line.split("Version:", 1)[1].strip() or None
    return None


def _first_line(path: Path) -> str | None:
    try:
        return path.read_text().strip().splitlines()[0].strip() or None
    except (OSError, IndexError):
        return None


def _freesurfer_version() -> str | None:
    """``$FREESURFER_HOME/build-stamp.txt``, or None."""
    home = os.getenv("FREESURFER_HOME")
    return _first_line(Path(home) / "build-stamp.txt") if home else None


def _fsl_version() -> str | None:
    """``$FSLDIR/etc/fslversion``, or None."""
    home = os.getenv("FSLDIR")
    return _first_line(Path(home) / "etc" / "fslversion") if home else None


def _default_fs_license() -> str | None:
    """The licence :func:`~monkeybiz.utils.environment.find_fs_license` finds, as a string."""
    license_file = find_fs_license()
    return str(license_file) if license_file else None


class _Config:
    """An abstract class forbidding instantiation (as in ``petprep.config``)."""

    _paths: tuple[str, ...] = ()
    _no_dump: tuple[str, ...] = ()

    def __init__(self):
        """Avert instantiation."""
        raise RuntimeError("Configuration type is not instantiable.")

    @classmethod
    def load(cls, settings: dict[str, Any], init: bool = True, ignore=None) -> None:
        """Store every setting whose name is a field of this section."""
        ignore = ignore or {}
        for k, v in settings.items():
            if k in ignore or v is None:
                continue
            if k in cls._paths:
                if isinstance(v, list | tuple):
                    v = [Path(val).absolute() for val in v]
                elif isinstance(v, dict):
                    v = {key: Path(val).absolute() for key, val in v.items()}
                else:
                    v = Path(v).absolute()
                setattr(cls, k, v)
            elif hasattr(cls, k):
                setattr(cls, k, v)
        if init:
            cls.init()

    @classmethod
    def init(cls) -> None:
        """Initialise derived state (no-op by default)."""

    @classmethod
    def get(cls) -> dict[str, Any]:
        """Return the defined settings as plain, TOML-serialisable values."""
        out = {}
        for k, v in cls.__dict__.items():
            if k.startswith("_") or k in cls._no_dump or v is None:
                continue
            if isinstance(v, classmethod | staticmethod) or callable(v):
                continue
            if k in cls._paths:
                if isinstance(v, list | tuple):
                    v = [str(val) for val in v]
                elif isinstance(v, dict):
                    v = {key: str(val) for key, val in v.items()}
                else:
                    v = str(v)
            out[k] = v
        return out


class environment(_Config):
    """Read-only facts about the platform, written out but never loaded back."""

    cpu_count = os.cpu_count()
    """Number of available CPUs."""
    hostname = platform.node()
    """The machine the run started on (monkeybiz addition, for the report's diagnostics)."""
    python_version = platform.python_version()
    """The Python interpreter's version (monkeybiz addition)."""
    exec_docker_version = os.getenv("DOCKER_VERSION_8395080871")
    """Version of Docker Engine."""
    exec_env = os.name
    """A string representing the execution platform."""
    free_mem = _free_mem_gb()
    """Free memory at start (GB)."""
    overcommit_policy, overcommit_limit = _overcommit()
    """Linux's kernel virtual memory overcommit policy and limit."""
    nipype_version = _dist_version("nipype")
    """Nipype's installed version (read from package metadata, nipype is not imported)."""
    templateflow_version = _dist_version("templateflow")
    """The TemplateFlow client version installed."""
    petprep_version = _dist_version("petprep")
    """PETPrep's installed version (monkeybiz imports its PET workflows)."""
    ants_version = _ants_version()
    """ANTs version (``antsRegistration --version``), None if ANTs is not on the PATH."""
    freesurfer_version = _freesurfer_version()
    """FreeSurfer build stamp (``$FREESURFER_HOME/build-stamp.txt``), or None."""
    fsl_version = _fsl_version()
    """FSL version (``$FSLDIR/etc/fslversion``), or None."""
    version = __version__
    """monkeybiz's version."""


class nipype(_Config):
    """Nipype settings."""

    crashfile_format = "txt"
    """The file format for crashfiles, either text (txt) or pickle (pklz)."""
    get_linked_libs = False
    """Run NiPype's tool to enlist linked libraries for every interface."""
    memory_gb = None
    """Estimation in GB of the RAM this workflow can allocate at any given time."""
    nprocs = os.cpu_count()
    """Number of processes (compute tasks) that can be run in parallel."""
    omp_nthreads = None
    """Number of CPUs a single process can access for multithreaded execution."""
    plugin = "MultiProc"
    """NiPype's execution plugin."""
    plugin_args = {"maxtasksperchild": 1, "raise_insufficient": False}
    """Settings for NiPype's execution plugin."""
    remove_unnecessary_outputs = True
    """Clean up unused outputs after running."""
    resource_monitor = False
    """Enable resource monitor."""
    stop_on_first_crash = True
    """Whether the workflow should stop or continue after the first error."""

    @classmethod
    def get_plugin(cls) -> dict[str, Any]:
        """Format a dictionary for Nipype consumption."""
        out = {"plugin": cls.plugin, "plugin_args": dict(cls.plugin_args)}
        if cls.plugin in ("MultiProc", "LegacyMultiProc"):
            out["plugin_args"]["n_procs"] = int(cls.nprocs)
            if cls.memory_gb:
                out["plugin_args"]["memory_gb"] = float(cls.memory_gb)
        return out

    @classmethod
    def init(cls) -> None:
        """Resolve ``omp_nthreads`` and push crash, log and monitor settings into Nipype.

        Imports nipype, so it is only called when workflows are about to be built.
        """
        if cls.omp_nthreads is None:
            cls.omp_nthreads = min(cls.nprocs - 1 if cls.nprocs > 1 else os.cpu_count(), 8)

        from nipype import config as ncfg

        if cls.resource_monitor:
            ncfg.update_config(
                {
                    "monitoring": {
                        "enabled": cls.resource_monitor,
                        "sample_frequency": "0.5",
                        "summary_append": True,
                    }
                }
            )
            ncfg.enable_resource_monitor()
        ncfg.update_config(
            {
                "execution": {
                    "crashdump_dir": str(execution.log_dir),
                    "crashfile_format": cls.crashfile_format,
                    "get_linked_libs": cls.get_linked_libs,
                    "remove_unnecessary_outputs": cls.remove_unnecessary_outputs,
                    "stop_on_first_crash": cls.stop_on_first_crash,
                    "check_version": False,  # disable telemetry
                },
                "logging": {"log_directory": str(execution.log_dir), "log_to_file": True},
            }
        )


class execution(_Config):
    """Run-level settings."""

    bids_dir = None
    """An existing path to the raw BIDS dataset."""
    derivatives = {}
    """Path(s) to search for pre-computed derivatives, keyed by name."""
    anat_derivatives = None
    """Study folders whose monkeybiz anatomical derivatives may be reused (monkeybiz)."""
    anat_derivatives_force = False
    """Reuse a source made by another version or whose anatomical QC warned (monkeybiz)."""
    bids_description_hash = None
    """Checksum (SHA256) of the ``dataset_description.json`` of the BIDS dataset."""
    bids_filters = None
    """A dictionary of BIDS selection filters keyed by query name (``pet``, ``t1w``)."""
    cmdline = None
    """The command line as typed (``shlex.join(sys.argv)``), set when it is parsed."""
    boilerplate_only = False
    """Only generate a boilerplate."""
    dry_run = False
    """Print the processing plan and exit (monkeybiz addition)."""
    monkeybiz_dir = None
    """Root of the monkeybiz derivatives dataset (``output_dir``; PETPrep's ``petprep_dir``)."""
    fs_license_file = _default_fs_license()
    """An existing file containing a FreeSurfer license (needed by HMC's FreeSurfer tools)."""
    layout = None
    """A ``bids.layout.BIDSLayout``, built by :meth:`init` (never written to TOML)."""
    log_dir = None
    """The path to a directory that contains execution logs."""
    log_level = 25
    """Output verbosity."""
    low_mem = None
    """Utilise uncompressed NIfTIs and other tricks to minimise memory allocation."""
    notrack = False
    """Accepted for PETPrep compatibility; monkeybiz sends no telemetry."""
    output_dir = None
    """Folder where derivatives will be stored."""
    output_spaces = None
    """Output spaces as given with ``--output-spaces`` (PETPrep grammar)."""
    reports_only = False
    """Only build the reports, based on the reportlets found in a cached working directory."""
    run_uuid = f"{strftime('%Y%m%d-%H%M%S')}_{uuid4()}"
    """Unique identifier of this particular run."""
    processing_groups = None
    """Subject/session groups to preprocess, serialised as ``sub-<s>[_ses-<s>]``."""
    participant_label = None
    """List of participant identifiers that are to be preprocessed."""
    session_label = None
    """List of session identifiers that are to be preprocessed."""
    templateflow_home = Path(
        os.getenv("TEMPLATEFLOW_HOME", Path.home() / ".cache" / "templateflow")
    )
    """The root folder of the TemplateFlow client."""
    work_dir = Path("work").absolute()
    """Path to a working directory where intermediate results will be available."""
    write_graph = False
    """Write out the computational graph corresponding to the planned preprocessing."""
    dataset_links = {}
    """Dataset links used to build ``Sources`` URIs in sidecars."""

    _layout = None

    _paths = (
        "anat_derivatives",
        "bids_dir",
        "derivatives",
        "monkeybiz_dir",
        "fs_license_file",
        "log_dir",
        "output_dir",
        "templateflow_home",
        "work_dir",
        "dataset_links",
    )
    _no_dump = ("layout",)

    @classmethod
    def init(cls) -> None:
        """Fill derived paths, build the BIDS layout and the dataset links."""
        if cls.fs_license_file and Path(cls.fs_license_file).is_file():
            os.environ["FS_LICENSE"] = str(cls.fs_license_file)
        if cls.output_dir is not None and cls.monkeybiz_dir is None:
            cls.monkeybiz_dir = cls.output_dir  # PETPrep's 'bids' output layout
        if cls.monkeybiz_dir is not None and cls.log_dir is None:
            cls.log_dir = cls.monkeybiz_dir / "logs"
        if cls.bids_dir is not None:
            desc = Path(cls.bids_dir) / "dataset_description.json"
            if cls.bids_description_hash is None and desc.is_file():
                import hashlib

                cls.bids_description_hash = hashlib.sha256(desc.read_bytes()).hexdigest()
            if cls._layout is None:
                from monkeybiz.utils.bids import make_layout

                cls._layout = make_layout(cls.bids_dir)
            cls.layout = cls._layout
        if cls.bids_filters:
            from bids.layout import Query

            def _process_value(value):
                if isinstance(value, list):
                    return [_process_value(val) for val in value]
                if isinstance(value, str) and value.startswith("Query."):
                    return getattr(Query, value[len("Query.") :])
                return value

            cls.bids_filters = {
                acq: {k: _process_value(v) for k, v in filters.items()}
                for acq, filters in cls.bids_filters.items()
            }
        if cls.bids_dir is not None:
            cls.dataset_links = {
                "raw": Path(cls.bids_dir),
                "templateflow": Path(cls.templateflow_home),
                **{name: Path(path) for name, path in cls.derivatives.items()},
            }

    @classmethod
    def get(cls) -> dict[str, Any]:
        """Return the settings; PyBIDS ``Query`` values become ``"Query.<NAME>"`` strings."""
        out = super().get()
        if out.get("bids_filters"):
            out["bids_filters"] = {
                acq: {k: _serialise_query(v) for k, v in filters.items()}
                for acq, filters in out["bids_filters"].items()
            }
        return out


def _serialise_query(value: Any) -> Any:
    if isinstance(value, list):
        return [_serialise_query(v) for v in value]
    if type(value).__name__ == "Query":
        return f"Query.{value.name}"
    return value


class workflow(_Config):
    """Settings that shape the processing graph."""

    level = "full"
    """Level of preprocessing to complete. One of ['minimal', 'resampling', 'full']."""
    anat_only = False
    """Run the anatomical workflows only (``--anat-only``)."""
    petref = "twa"
    """Strategy for building the PET reference (PETPrep's ``twa``, ``template``, ``sum``,
    ``first5min`` or ``auto``, or monkeybiz's ``twa-window``); mirrors
    ``settings.petref.strategy``."""
    twa_window = None
    """``[start, end]`` minutes after InjectionStart of the ``twa-window`` reference
    (``--twa-window``; mirrors ``settings.petref.window_min``, monkeybiz)."""
    petref_specified = False
    """Whether ``--petref`` was given on the command line."""
    hmc_off = True
    """Disable head-motion correction (monkeybiz default: off; ``not settings.hmc.enabled``)."""
    hmc_fwhm = None
    """FWHM (mm) for smoothing before head-motion estimation (``settings.hmc.fwhm_mm``)."""
    hmc_start_time = None
    """Time (s) at which head-motion estimation starts (``settings.hmc.start_time_s``)."""
    hmc_init_frame = "auto"
    """Initial frame for head-motion estimation (``settings.hmc.init_frame``)."""
    hmc_fix_frame = False
    """Keep the initial frame fixed (``settings.hmc.init_frame_fix``)."""
    hmc_memory_policy = "auto"
    """HMC memory safeguards, ``auto`` or ``off`` (``settings.hmc.memory_policy``)."""
    hmc_engine = "ants"
    """HMC engine, ``freesurfer`` or ``ants`` (``--hmc-engine``; ``settings.hmc.engine``,
    monkeybiz)."""
    seg = None
    """Atlas labels to process (``--seg``; None: the species definition's defaults).
    Each subject's snapshot records the labels its species resolved."""
    ref_mask_name = None
    """Reference regions to build (``--ref-mask-name``; None: the species definition's
    defaults, resolved in each subject's snapshot)."""
    ct_init = True
    """Initialise PET to T1w coregistration from the CT when one exists (monkeybiz)."""
    use_atropos = True
    """Segment the T1w with Atropos; False uses the warped template prior only (monkeybiz)."""
    force_atropos = False
    """Use Atropos whatever its GM fraction, never the template prior (``--force-atropos``;
    mirrors ``species.force_atropos``, monkeybiz)."""
    coreg_dof = "rigid"
    """Degrees of freedom of the PETref to T1w and CT to T1w registrations, ``rigid`` or
    ``affine`` (``--coreg-dof``; mirrors ``settings.coreg.dof``, monkeybiz)."""
    t1w_orientation = "header"
    """``header`` trusts the T1w orientation labels, ``auto`` checks them against the
    template (``--t1w-orientation``; mirrors ``settings.t1w_orientation``, monkeybiz)."""
    ct_starts = "translation"
    """Starts of the CT to T1w registration, ``translation`` or ``rotated``
    (``--ct-starts``; mirrors ``settings.ct.registration_starts``, monkeybiz)."""
    surrogate_anat = "off"
    """``auto`` gives a subject with PET and CT but no T1w a surrogate T1w from a donor
    animal, ``off`` skips it (``--surrogate-anat``, monkeybiz)."""
    surrogate_subjects = None
    """Labels (without ``sub-``) for which the surrogate T1w is on, instead of every
    eligible subject (``--surrogate-subjects``, monkeybiz); None when not given."""


class _StdoutHandler(logging.StreamHandler):
    """Stream handler bound to the *current* ``sys.stdout`` at every emit.

    PETPrep binds its handler to ``sys.stdout`` once; resolving it per record keeps
    logging working when stdout is swapped (pytest capture, repeated in-process runs).
    """

    def emit(self, record: logging.LogRecord) -> None:
        self.stream = sys.stdout
        super().emit(record)


class loggers:
    """Keep loggers easily accessible (see :meth:`init`)."""

    _fmt = "%(asctime)s,%(msecs)d %(name)-2s %(levelname)-2s:\n\t %(message)s"
    _datefmt = "%y%m%d-%H:%M:%S"

    default = logging.getLogger()
    """The root logger."""
    cli = logging.getLogger("monkeybiz")
    """monkeybiz's own logger (PETPrep's ``cli`` logger)."""
    workflow = logging.getLogger("nipype.workflow")
    """NiPype's workflow logger."""
    interface = logging.getLogger("nipype.interface")
    """NiPype's interface logger."""
    utils = logging.getLogger("nipype.utils")
    """NiPype's utils logger."""

    @classmethod
    def init(cls) -> None:
        """Set every logger's level from ``execution.log_level``; log to stdout."""
        logging.addLevelName(25, "IMPORTANT")
        logging.addLevelName(15, "VERBOSE")
        if not cls.cli.hasHandlers():
            handler = _StdoutHandler()
            handler.setFormatter(logging.Formatter(fmt=cls._fmt, datefmt=cls._datefmt))
            cls.cli.addHandler(handler)
        for logger in (cls.default, cls.cli, cls.interface, cls.workflow, cls.utils):
            logger.setLevel(execution.log_level)


class seeds(_Config):
    """Initialise the PRNG and track random seed assignments."""

    _random_seed = None
    master = None
    """Master random seed to initialise the Pseudorandom Number Generator (PRNG)."""
    ants = None
    """Seed used for antsRegistration, antsAI, Atropos."""
    numpy = None
    """Seed used by NumPy."""
    freesurfer = None
    """Seed used by FreeSurfer utilities."""

    @classmethod
    def init(cls) -> None:
        """Draw the seeds from the master seed and export them (as PETPrep)."""
        if cls._random_seed is not None:
            cls.master = cls._random_seed
        if cls.master is None:
            cls.master = random.randint(1, 65536)
        random.seed(cls.master)
        cls.ants = random.randint(1, 65536)
        os.environ["ANTS_RANDOM_SEED"] = str(cls.ants)
        import numpy as np

        cls.numpy = random.randint(1, 65536)
        np.random.seed(cls.numpy)
        cls.freesurfer = random.randint(1, 65536)
        os.environ["FREESURFER_RANDOM_SEED"] = str(cls.freesurfer)


class monkeybiz(_Config):
    """The settings and species in effect, and their provenance.

    ``species`` is the ``--species`` value (``auto``, a bundled name) or the
    ``--species-file`` path; ``config_file`` the ``--config`` file (None for the built-in
    settings); ``overrides`` the dotted-key values the command line changed (for example
    ``{"settings.hmc.fwhm_mm": 4.0}``). :meth:`init` loads them into ``layers`` (a
    :class:`~monkeybiz.conf.MonkeybizConfig`; under ``--species auto`` without a species,
    each subject's configuration adds its own). The TOML snapshot also records the
    resolved contents under ``layers`` (``species``, ``settings``) for the record; the
    per-subject snapshot (``sub-<label>/log/<run_uuid>/monkeybiz.toml``) names that
    subject's species. On :func:`load` the files plus ``overrides`` are authoritative, and
    a checksum that differs from the recorded ``config_files`` is logged as a warning.
    """

    species = "auto"
    """Species: ``auto`` (from participants.tsv), a bundled name or a species file path."""
    config_file = None
    """The ``--config`` JSON file (None: the built-in settings)."""
    overrides = {}
    """Dotted-key overrides applied on top of the files."""
    config_files = None
    """``[{layer, [name,] path, sha256}]`` of the species definition (when known), the
    config file (when given) and the effective settings."""
    layers = None
    """The loaded :class:`~monkeybiz.conf.MonkeybizConfig` (with overrides applied)."""

    _recorded_files = None

    @classmethod
    def load(cls, settings: dict[str, Any], init: bool = True, ignore=None) -> None:
        """Store settings; a ``layers`` dict from a TOML file is never loaded back."""
        recorded = settings.get("config_files")
        settings = {k: v for k, v in settings.items() if k not in ("layers", "config_files")}
        super().load(settings, init=False, ignore=ignore)
        if recorded is not None:
            cls._recorded_files = recorded
        if init:
            cls.init()

    @classmethod
    def init(cls) -> None:
        """Load the settings and species (if not loaded yet) and record their checksums."""
        from monkeybiz.conf import load_config

        if cls.layers is None and cls.species is not None:
            cls.layers = load_config(cls.species, cls.config_file).with_overrides(
                **cls.overrides
            )
        if cls.layers is None:
            return
        recorded = getattr(cls, "_recorded_files", None) or []
        written = next((r.get("path") for r in recorded if r.get("layer") == "settings"), "")
        if written and not cls.layers.settings_path:
            cls.layers = cls.layers.with_settings_path(written)
        cls.config_files = [f.to_dict() for f in cls.layers.config_files]
        now = {f["layer"]: f["sha256"] for f in cls.config_files}
        for rec in recorded:
            if rec["layer"] in now and now[rec["layer"]] != rec["sha256"]:
                loggers.cli.warning(
                    "%s %s changed since the snapshot was written (sha256 %s, now %s)",
                    rec["layer"],
                    rec["path"] or "(effective settings)",
                    rec["sha256"][:12],
                    now[rec["layer"]][:12],
                )

    @classmethod
    def get(cls) -> dict[str, Any]:
        """Return the species, config file, overrides, config files and resolved contents."""
        out = {
            "species": str(cls.species) if cls.species is not None else None,
            "config_file": str(cls.config_file) if cls.config_file is not None else None,
            "overrides": dict(cls.overrides),
            "config_files": cls.config_files,
        }
        if cls.layers is not None:
            full = cls.layers.to_dict()
            out["layers"] = {k: full[k] for k in ("species", "settings") if full[k] is not None}
        return {k: v for k, v in out.items() if v is not None}


_SECTIONS = ("nipype", "execution", "workflow", "seeds", "monkeybiz")


def _snapshot() -> dict[str, dict[str, Any]]:
    return {
        name: {
            k: copy.deepcopy(v)
            for k, v in vars(globals()[name]).items()
            if not k.startswith("__") and not isinstance(v, classmethod | staticmethod)
        }
        for name in _SECTIONS
    }


_DEFAULTS = _snapshot()


def reset() -> None:
    """Restore every section's defaults and draw a new ``run_uuid``.

    PETPrep runs once per process; monkeybiz's command line is also called several
    times in one process (tests), so :func:`monkeybiz.cli.parser.parse_args` starts
    from a clean configuration.
    """
    for name, fields in _DEFAULTS.items():
        for k, v in fields.items():
            setattr(globals()[name], k, copy.deepcopy(v))
    execution.run_uuid = f"{strftime('%Y%m%d-%H%M%S')}_{uuid4()}"


def from_dict(settings: dict[str, Any], init: bool | tuple[str, ...] = True, ignore=None):
    """Read settings from a flat dictionary (for example ``vars(opts)``).

    Args:
        settings: Settings; each key is stored in every section that has that field.
        init: Initialise all sections (True), none (False) or the named ones.
        ignore: Keys of ``settings`` to ignore.
    """

    def initialize(x: str) -> bool:
        return init if init in (True, False) else x in init

    for name in _SECTIONS:
        section = globals()[name]
        section.load(settings, init=initialize(name), ignore=ignore)
    loggers.init()


def load(filename: str | Path, skip: dict[str, Any] | None = None, init=True) -> None:
    """Load settings from a TOML snapshot written by :func:`to_filename`.

    Args:
        filename: TOML file.
        skip: Sets of keys to ignore, keyed by section name.
        init: Initialise all sections (True), none (False) or the named ones.
    """
    import toml

    skip = skip or {}

    def initialize(x: str) -> bool:
        return init if init in (True, False) else x in init

    settings = toml.loads(Path(filename).read_text())
    for name, values in settings.items():
        if name != "environment":
            globals()[name].load(values, ignore=skip.get(name), init=initialize(name))
    loggers.init()


def get(flat: bool = False) -> dict[str, Any]:
    """Get the configuration as a dict (nested by section, or flat with dotted keys)."""
    settings = {
        "environment": environment.get(),
        "execution": execution.get(),
        "workflow": workflow.get(),
        "nipype": nipype.get(),
        "seeds": seeds.get(),
        "monkeybiz": monkeybiz.get(),
    }
    if not flat:
        return settings
    return {
        f"{section}.{k}": v for section, configs in settings.items() for k, v in configs.items()
    }


def dumps() -> str:
    """Format the configuration as TOML (``None`` values are omitted, as in PETPrep)."""
    import toml

    return toml.dumps(get())


def to_filename(filename: str | Path) -> None:
    """Write the configuration to a TOML file."""
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    filename.write_text(dumps())


def populate_petprep_config() -> None:
    """Copy the values the imported PETPrep workflows read into ``petprep.config``.

    Call after this module is initialised and before building any PETPrep workflow.
    Only the fields those workflows read are set; every other factory input is passed as an
    argument.
    ``petprep.config`` is imported here, not at module level, because importing it is
    slow (about 1.5 s) and only needed when workflows are built.
    """
    from petprep import config as pcfg

    # Read by init_pet_native_wf at build time.
    pcfg.execution.layout = execution.layout
    # Read by every init_ds_*_wf to build BIDS-URI 'Sources' in sidecars; with the
    # default {} the Sources become plain paths.
    pcfg.execution.dataset_links = dict(execution.dataset_links)
    # Read by init_pet_refmask_wf (its ds_morphtsv sink); building fails with a
    # TraitError when None.
    pcfg.execution.petprep_dir = execution.monkeybiz_dir
    # Read only by PETPrep's HMC-off helpers (_extract_*_image, _write_identity_xforms
    # write there when given config.execution.work_dir); set so nothing lands in the
    # current directory's ./work if one of them is reused.
    pcfg.execution.work_dir = execution.work_dir
    # HMC and petref fields. init_pet_hmc_wf reads none of them (monkeybiz passes the
    # settings values as arguments); they are mirrored so that PETPrep code that does
    # consult them (init_pet_fit_wf, a dumped PETPrep config) sees monkeybiz's values.
    pcfg.workflow.hmc_off = workflow.hmc_off
    pcfg.workflow.hmc_fwhm = workflow.hmc_fwhm
    pcfg.workflow.hmc_start_time = workflow.hmc_start_time
    pcfg.workflow.hmc_init_frame = workflow.hmc_init_frame
    pcfg.workflow.hmc_fix_frame = workflow.hmc_fix_frame
    pcfg.workflow.hmc_memory_policy = workflow.hmc_memory_policy
    # PETPrep knows no 'twa-window'; nothing monkeybiz imports reads this field.
    pcfg.workflow.petref = workflow.petref
    pcfg.workflow.petref_specified = workflow.petref_specified
