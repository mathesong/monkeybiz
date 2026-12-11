"""monkeybiz's command-line parser, mirroring PETPrep's argument groups and flag names.

PETPrep's own parser is never reused: building it contacts PyPI and GitHub. Group
titles, flag names, ``dest`` names and help strings follow ``petprep.cli.parser`` 0.0.10
for every flag monkeybiz keeps; argparse ``dest`` names are the contract with
:mod:`monkeybiz.config`, exactly as in PETPrep.

Defaults shown by ``--help`` are the real values of the settings in effect:
``--config``, ``--species`` and ``--species-file`` are parsed first by a small
pre-parser, the settings (built-in defaults, then the ``--config`` file) and the species
are loaded, and only then is the full parser built with defaults taken from them. A flag
whose value differs from the file's (or the built-in) value becomes a dotted-key override
applied with :meth:`~monkeybiz.conf.MonkeybizConfig.with_overrides`
(:data:`CLI_OVERRIDES`), so the precedence is flag, then config file, then default.
Under ``--species auto`` (the default) the atlas and reference-region choices are those
of every bundled species, and their defaults are each subject's species' own.
"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

from monkeybiz import __version__
from monkeybiz.conf import (
    AUTO,
    ConfigError,
    ConfigNamespace,
    MonkeybizConfig,
    available,
    load_config,
)
from monkeybiz.conf.loader import accepted_species_names, species_table
from monkeybiz.utils.environment import freesurfer_engine_usable

#: argparse ``dest`` -> dotted configuration key it overrides.
CLI_OVERRIDES: dict[str, str] = {
    "hmc": "settings.hmc.enabled",
    "hmc_fwhm": "settings.hmc.fwhm_mm",
    "hmc_start_time": "settings.hmc.start_time_s",
    "hmc_init_frame": "settings.hmc.init_frame",
    "hmc_fix_frame": "settings.hmc.init_frame_fix",
    "hmc_memory_policy": "settings.hmc.memory_policy",
    "hmc_engine": "settings.hmc.engine",
    "petref": "settings.petref.strategy",
    "twa_window": "settings.petref.window_min",
    "force_atropos": "species.force_atropos",
    "coreg_dof": "settings.coreg.dof",
    "t1w_orientation": "settings.t1w_orientation",
    "ct_starts": "settings.ct.registration_starts",
    "lowspillwm_fwhm": "species.reference_regions.lowspillwm.psf_fwhm_mm",
    "lowspillwm_spill_threshold": "species.reference_regions.lowspillwm.max_spill_frac",
}


def help_species(cfg: MonkeybizConfig) -> list[MonkeybizConfig]:
    """The configurations whose species the help and the choices describe.

    The run's species when one is forced (``--species NAME``, ``--species-file``);
    under ``--species auto`` every bundled species of the autodetection table.
    """
    if cfg.species is not None:
        return [cfg]
    names = [n for n in dict.fromkeys(species_table().values()) if n in available()]
    out = []
    for name in names:
        try:
            out.append(cfg.with_species(name))
        except ConfigError:  # the config file's species group does not fit this species:
            # its subjects fail at planning (with the errors); the help shows the bundled one
            out.append(replace(cfg, species_patch=ConfigNamespace({})).with_species(name))
    return out


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """PETPrep's formatter, but without "(default: True)" on ``--no-*`` switches, and
    with an action's ``default_text`` (a default that is not one value) when it has one."""

    def _get_help_string(self, action: argparse.Action) -> str | None:
        if isinstance(action, argparse._StoreFalseAction):
            return action.help
        text = getattr(action, "default_text", None)
        if text:
            return f"{action.help} (default: {text})"
        return super()._get_help_string(action)


class _Labels(list):
    """A list shown as space-separated labels in ``--help`` defaults."""

    def __str__(self) -> str:
        return " ".join(str(x) for x in self)


class _ExtendOverDefault(argparse.Action):
    """Append each use of a repeatable flag, replacing (not extending) the default list."""

    def __call__(self, parser, namespace, values, option_string=None):
        current = getattr(namespace, self.dest, None)
        current = [] if current is None or current is self.default else list(current)
        current.append(values)
        setattr(namespace, self.dest, current)


class _ToDict(argparse.Action):
    """``PACKAGE=PATH`` pairs (or bare paths named by their folder) to a dict (PETPrep)."""

    def __call__(self, parser, namespace, values, option_string=None):
        d = {}
        for spec in values:
            try:
                name, loc = spec.split("=")
                loc = Path(loc)
            except ValueError:
                loc = Path(spec)
                name = loc.name
            if name in d:
                parser.error(f"Received duplicate derivative name: {name}")
            d[name] = loc
        setattr(namespace, self.dest, d)


def _path_exists(path, parser):
    if path is None or not Path(path).exists():
        parser.error(f"Path does not exist: <{path}>.")
    return Path(path).absolute()


def _is_file(path, parser):
    path = _path_exists(path, parser)
    if not path.is_file():
        parser.error(f"Path should point to a file (or symlink of file): <{path}>.")
    return path


def _min_one(value, parser):
    value = int(value)
    if value < 1:
        parser.error("Argument can't be less than one.")
    return value


def _int_or_auto(value: str) -> int | str:
    return "auto" if value == "auto" else int(value)


def _to_gb(value: str) -> float:
    scale = {"G": 1, "T": 10**3, "M": 1e-3, "K": 1e-6, "B": 1e-9}
    digits = "".join([c for c in value if c.isdigit()])
    units = value[len(digits) :] or "M"
    return int(digits) * scale[units[0]]


def _bids_filter(value, parser):
    """Read a PyBIDS filter JSON; ``null`` is ``Query.NONE`` and ``"*"`` ``Query.ANY``."""
    from json import JSONDecodeError, loads

    from bids.layout import Query

    def _process(v):
        if v is None:
            return Query.NONE
        return Query.ANY if v == "*" else v

    def _hook(dct):
        return {
            k: [_process(x) for x in v] if isinstance(v, list) else _process(v)
            for k, v in dct.items()
        }

    if not Path(value).exists():
        parser.error(f"Path does not exist: <{value}>.")
    try:
        return loads(Path(value).read_text(), object_hook=_hook)
    except JSONDecodeError:
        parser.error(f"JSON syntax error in: <{value}>.")


def _add_config_args(group) -> None:
    """``--config``, ``--species`` and ``--species-file`` (also the pre-parser's flags)."""
    group.add_argument(
        "--config",
        dest="config_file",
        type=Path,
        metavar="FILE.json",
        help="Settings file (JSON), grouped as monkeybiz/conf/schema/settings.schema.json, "
        'for example {"hmc": {"fwhm_mm": 3.5}, "petref": {"strategy": "twa-window", '
        '"window_min": [0, 5]}}. Every '
        "key is optional (an unknown key is an error); the others keep their built-in "
        "defaults, and a flag given on the command line wins over the file. "
        "examples/settings_example.json is a worked example. The effective settings are "
        "written to logs/settings-<checksum>.json and their checksum to every sidecar.",
    )
    table = species_table()
    pairs = "; ".join(f"{n}: {table[' '.join(n.split()).lower()]}"
                      for n in accepted_species_names())  # fmt: skip
    group.add_argument(
        "--species",
        default=AUTO,
        choices=[AUTO, *available()],
        help="Species definition. 'auto' reads each participant's species from the "
        f"species column of participants.tsv ({pairs}; case is ignored); a participant "
        "whose species is missing or not one of these is skipped with a logged reason. A "
        "bundled name forces that species for every participant.",
    )
    group.add_argument(
        "--species-file",
        type=Path,
        metavar="FILE",
        help="A custom species definition (YAML in the format of the bundled "
        "monkeybiz/conf/species/*.yaml, validated against "
        "monkeybiz/conf/schema/species.schema.json), used for every participant instead "
        "of --species.",
    )


def _config_preparser() -> argparse.ArgumentParser:
    pre = argparse.ArgumentParser(prog="monkeybiz", add_help=False, allow_abbrev=False)
    _add_config_args(pre)
    return pre


def _positive(value: str) -> float:
    number = float(value)
    if not number > 0:
        raise argparse.ArgumentTypeError(f"must be above 0, got {value}")
    return number


def _fraction(value: str) -> float:
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {value}")
    return number


def _region_value(cfg: MonkeybizConfig, region: str, key: str) -> tuple[Any, str | None]:
    """``(default, default_text)`` of a flag that sets ``key`` of reference region
    ``region``: the species' value, or under ``--species auto`` none (each
    participant's species' value, named in the help)."""
    values = [c.species.reference_regions[region][key] for c in help_species(cfg)
              if region in c.species.reference_regions]  # fmt: skip
    if cfg.species is not None:
        return (values[0] if values else None), None
    if not values:
        return None, None
    same = all(v == values[0] for v in values)
    detail = f"{values[0]:g} for every bundled species" if same else "per species"
    return None, f"each participant's species' value: {detail}"


def _species_default(values: list[list[str]]) -> tuple[Any, str | None]:
    """``(default, default_text)`` of ``--seg`` or ``--ref-mask-name``."""
    if len(values) == 1:
        return _Labels(values[0]), None
    same = all(v == values[0] for v in values)
    detail = f"{' '.join(values[0])} for every bundled species" if same else "per species"
    return None, f"each participant's species' defaults: {detail}"


def build_parser(cfg: MonkeybizConfig | None = None) -> argparse.ArgumentParser:
    """Build the full monkeybiz argument parser.

    Args:
        cfg: The loaded configuration whose values become the flag defaults (the
            built-in settings under ``--species auto`` when None).

    Returns:
        An ``argparse.ArgumentParser`` using PETPrep's group titles and
        ``ArgumentDefaultsHelpFormatter``.
    """
    if cfg is None:
        cfg = load_config()
    hmc = cfg.settings.hmc
    species = [c.species for c in help_species(cfg)]
    atlas_choices = list(dict.fromkeys(a.label for sp in species for a in sp.atlases))
    ref_choices = list(dict.fromkeys(r for sp in species for r in sp.reference_regions))
    templates = ", ".join(dict.fromkeys(sp.template.id for sp in species))

    parser = argparse.ArgumentParser(
        prog="monkeybiz",
        description=(
            f"monkeybiz: PETPrep-compatible PET preprocessing for macaques v{__version__}"
        ),
        formatter_class=_HelpFormatter,
        # No abbreviations: "--twa" would otherwise be taken as a prefix of a longer
        # flag, bypassing the --twa-window implication.
        allow_abbrev=False,
    )
    PathExists = partial(_path_exists, parser=parser)
    IsFile = partial(_is_file, parser=parser)
    PositiveInt = partial(_min_one, parser=parser)
    BIDSFilter = partial(_bids_filter, parser=parser)

    # Arguments as specified by BIDS-Apps: required, positional arguments.
    parser.add_argument(
        "bids_dir",
        action="store",
        type=PathExists,
        help="The root folder of a BIDS valid dataset (sub-XXXXX folders should "
        "be found at the top level in this folder).",
    )
    parser.add_argument(
        "output_dir",
        action="store",
        type=Path,
        help="The output path for the outcomes of preprocessing and visual reports",
    )
    parser.add_argument(
        "analysis_level",
        choices=["participant", "group"],
        help='Processing stage to be run: "participant" preprocesses each subject; '
        '"group" writes the group QC table (group.tsv, group.html) from the subject '
        "outputs already in output_dir (see BIDS-Apps specification).",
    )

    g_bids = parser.add_argument_group("Options for filtering BIDS queries")
    g_bids.add_argument(
        "--participant-label",
        "--participant_label",
        action="store",
        nargs="+",
        type=lambda label: label.removeprefix("sub-"),
        help="A space delimited list of participant identifiers or a single "
        "identifier (the sub- prefix can be removed)",
    )
    g_bids.add_argument(
        "--session-label",
        nargs="+",
        type=lambda label: label.removeprefix("ses-"),
        help="A space delimited list of session identifiers or a single "
        "identifier (the ses- prefix can be removed)",
    )
    g_bids.add_argument(
        "--bids-filter-file",
        dest="bids_filters",
        action="store",
        type=BIDSFilter,
        metavar="FILE",
        help="A JSON file describing custom BIDS input filters using PyBIDS, keyed by "
        'query name ("pet", "t1w"). For further details, please check out '
        "https://petprep.readthedocs.io/en/latest/faq.html#"
        "how-do-I-select-only-certain-files-to-be-input-to-PETPrep",
    )
    g_bids.add_argument(
        "-d",
        "--derivatives",
        action=_ToDict,
        metavar="PACKAGE=PATH",
        type=str,
        nargs="+",
        help="Accepted for compatibility with PETPrep command lines: each PATH is recorded "
        "in the output's DatasetLinks (as `--derivatives name=/path`), but nothing is "
        "reused from it. To reuse anatomy, use --anat-derivatives.",
    )
    g_bids.add_argument(
        "--anat-derivatives",
        action="store",
        nargs="+",
        type=PathExists,
        metavar="STUDY_DIR",
        help="Reuse the anatomical outputs of earlier monkeybiz runs: each STUDY_DIR is a "
        "study folder (raw BIDS data with monkeybiz derivatives under derivatives/) or a "
        "monkeybiz output folder. A subject whose T1w has the same image content as a raw "
        "T1w of a study (content checksum; subject labels are ignored) gets that study "
        "subject's anatomical derivatives copied under its own label, and its anatomical "
        "workflow does not run.",
    )
    g_bids.add_argument(
        "--anat-derivatives-force",
        action="store_true",
        default=False,
        help="Reuse --anat-derivatives outputs that would otherwise be refused: made by a "
        "monkeybiz version of another major or minor number (a patch difference is "
        "accepted without it), or from a subject whose brain extraction or "
        "normalisation raised a warning. The reuse is recorded as a warning.",
    )

    g_perfm = parser.add_argument_group("Options to handle performance")
    g_perfm.add_argument(
        "--nprocs",
        "--nthreads",
        "--n_cpus",
        "--n-cpus",
        dest="nprocs",
        action="store",
        type=PositiveInt,
        help="Maximum number of threads across all processes",
    )
    g_perfm.add_argument(
        "--omp-nthreads",
        action="store",
        type=PositiveInt,
        help="Maximum number of threads per-process",
    )
    g_perfm.add_argument(
        "--mem",
        "--mem_mb",
        "--mem-mb",
        dest="memory_gb",
        action="store",
        type=_to_gb,
        metavar="MEMORY_MB",
        help="Upper bound memory limit for monkeybiz processes",
    )
    g_perfm.add_argument(
        "--low-mem",
        action="store_true",
        help="Accepted for compatibility with PETPrep command lines; has no effect.",
    )

    g_subset = parser.add_argument_group("Options for performing only a subset of the workflow")
    g_subset.add_argument(
        "--level",
        action="store",
        default="full",
        choices=["minimal", "resampling", "full"],
        help="Processing level; may be 'minimal' (nothing that can be recomputed), "
        "'resampling' (recomputable targets that aid in resampling) "
        "or 'full' (all target outputs).",
    )
    g_subset.add_argument(
        "--anat-only",
        action="store_true",
        default=False,
        help="Run anatomical workflows only (every selected subject with a T1w; PET is "
        "ignored). Without it, a subject with a T1w and no PET gets anatomical outputs only.",
    )
    g_subset.add_argument(
        "--boilerplate-only",
        "--boilerplate_only",
        action="store_true",
        default=False,
        help="Generate boilerplate only",
    )
    g_subset.add_argument(
        "--reports-only",
        action="store_true",
        default=False,
        help="Only generate reports, don't run workflows: rebuild each selected subject's "
        "figures and sub-<label>.html from the existing output directory, for the "
        "subject's newest run, finished or crashed. -w is optional here (only used to "
        "find the run's configuration snapshot; the copy in the subject's log folder is "
        "used otherwise).",
    )

    g_conf = parser.add_argument_group("Workflow configuration")
    g_conf.add_argument(
        "--output-spaces",
        nargs="*",
        help="Standard and non-standard spaces to resample anatomical and PET images to, "
        "in PETPrep's grammar ``<SPACE>[:cohort-<label>][:res-<resolution>][...]``. "
        "Recorded in the run configuration; monkeybiz resamples the dynamic PET only once "
        "(native PET grid) and writes anatomical derivatives in T1w and "
        f"{templates} space regardless.",
    )
    _add_config_args(g_conf)
    g_conf.add_argument(
        "--no-ct-init",
        dest="ct_init",
        action="store_false",
        help="Do not use the CT to initialise the PET to T1w registration (an antsAI "
        "rotation and translation search of the PET against the T1w instead; nothing then "
        "checks the result independently). By default the CT initialises it whenever the "
        "session has a CT. The brain-mask clip of the anatomy still uses the CT; the "
        "setting ct.available false (--config) turns every use of the CT off.",
    )

    g_conf.add_argument(
        "--coreg-dof",
        choices=["rigid", "affine"],
        default=cfg.settings.coreg.dof,
        help="Degrees of freedom of the PET to T1w and CT to T1w registrations (setting "
        "coreg.dof). 'affine' adds an affine stage after the rigid one, for an animal "
        "whose T1w predates growth; the scale factors are reported and checked against "
        "coreg.affine_scale_range. Experimental, never the default: with a much older "
        "T1w its scale factors can be anisotropic.",
    )
    g_conf.add_argument(
        "--t1w-orientation",
        choices=["header", "auto"],
        default=cfg.settings.t1w_orientation,
        help="How the T1w orientation is established (setting t1w_orientation). 'header' "
        "trusts the header, as PETPrep does. 'auto' checks the header's anatomical labels "
        "against the template before brain extraction (the 24 axis rotations, species "
        "orientation_check); when a rotation other than the identity fits clearly better, "
        "the pipeline uses a working copy of the T1w with the corrected header (the raw "
        "file is never changed) and writes a warning naming the rotation. Use 'auto' when "
        "a header may be wrong: a brain mask of a few mL or far above the species range, a "
        "template-mask Dice warning, or a scanner whose console position was entered "
        "wrongly. It costs about 15 s per subject; on a nearly symmetric head the check can "
        "be ambiguous (the header is then kept, with a warning).",
    )
    g_conf.add_argument(
        "--ct-starts",
        choices=["translation", "rotated"],
        default=cfg.settings.ct.registration_starts,
        help="Starts of the CT to T1w registration (setting ct.registration_starts). "
        "'translation' registers once, from the translation that aligns the CT skull "
        "interior with the T1w brain. 'rotated' also registers from rotated copies of that "
        "start (setting ct.t1w_start_rotations_deg, [x, y, z] degrees: "
        f"{[list(r) for r in cfg.settings.ct.t1w_start_rotations_deg]}) and keeps the best "
        "result whose CT skull interior overlaps the T1w brain mask. Use 'rotated' when the "
        "head pose differs by tens of degrees between the PET/CT and the MR; the symptom is "
        "a low CT skull Dice warning. It costs one more rigid registration per rotated "
        "start, about 5 to 15 minutes per CT.",
    )
    g_conf.add_argument(
        "--surrogate-anat",
        choices=["off", "auto"],
        default="off",
        help="Give a subject with PET and CT but no T1w a surrogate T1w: the donor T1w "
        "whose braincase best matches the subject's CT skull, scaled to the subject "
        "through the CT (donors: this study's subjects with a T1w and the --anat-derivatives "
        "studies). 'off' (default) skips such subjects. The surrogate is written to "
        "<output_dir>/sourcedata/ and reused by later runs; every output of the subject is "
        "flagged. Settings: the surrogate group of --config.",
    )
    g_conf.add_argument(
        "--surrogate-subjects",
        nargs="+",
        metavar="LABEL",
        type=lambda label: label.removeprefix("sub-"),
        default=None,
        help="Turn the surrogate T1w on for these subjects only (instead of "
        "--surrogate-anat auto).",
    )
    g_conf.add_argument(
        "--random-seed",
        dest="_random_seed",
        action="store",
        type=int,
        metavar="SEED",
        help="Initialize the random seed for the workflow: the ANTs (antsRegistration, "
        "antsAI, Atropos), NumPy and FreeSurfer seeds are derived from it. With the same "
        "seed the single-threaded rigid registrations are reproducible; N4, SyN, Atropos "
        "and resampling are multi-threaded and still differ slightly between runs.",
    )

    g_hmc = parser.add_argument_group("Options for head motion correction")
    g_hmc.add_argument(
        "--hmc",
        dest="hmc",
        action="store_true",
        default=hmc.enabled,
        help="Run head-motion correction. Off by default for anaesthetised animals "
        "(setting hmc.enabled).",
    )
    g_hmc.add_argument(
        "--hmc-off",
        dest="hmc",
        action="store_false",
        default=hmc.enabled,
        help="Disable head-motion correction (PETPrep's flag): identity transforms and "
        "zero motion confounds are written.",
    )
    g_hmc.add_argument(
        "--hmc-fwhm",
        action="store",
        default=hmc.fwhm_mm,
        type=float,
        help="FWHM for Gaussian smoothing applied during head-motion estimation.",
    )
    g_hmc.add_argument(
        "--hmc-start-time",
        action="store",
        default=hmc.start_time_s,
        type=float,
        help="Time (in seconds) after which head-motion estimation is performed.",
    )
    g_hmc.add_argument(
        "--hmc-init-frame",
        dest="hmc_init_frame",
        nargs="?",
        const="auto",
        default=hmc.init_frame,
        type=_int_or_auto,
        help="Initial frame index for head-motion estimation; omit or use 'auto' "
        "to select the frame with highest uptake.",
    )
    g_hmc.add_argument(
        "--hmc-init-frame-fix",
        dest="hmc_fix_frame",
        action=argparse.BooleanOptionalAction,
        default=hmc.init_frame_fix,
        help="Keep the chosen initial reference frame fixed during head-motion estimation.",
    )
    g_hmc.add_argument(
        "--hmc-memory-policy",
        choices=["auto", "off"],
        default=hmc.memory_policy,
        help="Policy for automatic HMC memory safeguards. 'auto' estimates robust-template "
        "memory from the PET data and enables fixed-frame/subsample safeguards for "
        "high-risk scans; 'off' disables these automatic safeguards. They apply to "
        "--hmc-engine freesurfer only: the ants engine iterates whatever the frame count "
        "unless --hmc-init-frame-fix.",
    )
    g_hmc.add_argument(
        "--hmc-engine",
        choices=["freesurfer", "ants"],
        default=hmc.engine,
        help="Head-motion correction engine (monkeybiz; setting hmc.engine). "
        "'ants' runs PETPrep's robust-template procedure with ANTs antsRegistration and "
        "needs neither FreeSurfer nor FSL; 'freesurfer' is PETPrep's own HMC (FSL "
        "fslmaths and FreeSurfer mri_robust_template; needs both and a FreeSurfer "
        "licence). Both write the same files. 'ants' (with the MI metric) recovers the "
        "known motion of a kinetic phantom best, hence the default; 'freesurfer' "
        "restores PETPrep's HMC.",
    )
    g_hmc.add_argument(
        "--petref",
        default=cfg.settings.petref.strategy,
        choices=["twa", "twa-window", "template", "sum", "first5min", "auto"],
        help="Strategy for generating the PET reference. 'twa' computes the time-weighted "
        "average of the whole scan: the most counts and the head outline, the better "
        "reference for most tracers. 'twa-window' (monkeybiz) is the time-weighted "
        "average of the frames whose midpoints fall within --twa-window, for a tracer "
        "whose late frames lose structure (early frames carry flow-like contrast). 'auto' "
        "evaluates multiple strategies to select the best reference. 'template' uses the "
        "motion correction template, 'sum' produces a summed image of the "
        "motion-corrected series, and 'first5min' averages the early (0-5 minute) "
        "portion of the acquisition.",
    )
    g_hmc.add_argument(
        "--twa-window",
        nargs=2,
        type=float,
        default=_Labels(cfg.settings.petref.window_min),
        metavar=("START", "END"),
        help="Window of the 'twa-window' PET reference, in minutes after InjectionStart "
        "(setting petref.window_min); implies --petref twa-window.",
    )

    g_seg = parser.add_argument_group("Segmentation options")
    seg_default, seg_text = _species_default([c.default_atlases for c in help_species(cfg)])
    seg = g_seg.add_argument(
        "--seg",
        action=_ExtendOverDefault,
        default=seg_default,
        choices=atlas_choices,
        metavar="ATLAS",
        help="Atlas to extract TACs and volumes for; repeat the flag for several atlases "
        f"(choices: {', '.join(atlas_choices)}). The number is the level, 1 coarse to 6 "
        "fine; docs/atlases.md shows the regions of each level.",
    )
    seg.default_text = seg_text
    g_seg.add_argument(
        "--no-atropos",
        dest="use_atropos",
        action="store_false",
        help="Skip Atropos and use the warped template tissue prior as the subject "
        "segmentation. By default the T1w is segmented with Atropos.",
    )
    g_seg.add_argument(
        "--force-atropos",
        action="store_true",
        default=cfg.species.force_atropos if cfg.species is not None else False,
        help="Always use the Atropos segmentation: no fallback to the template tissue "
        "prior when its GM fraction is outside the species definition's gm_fraction_range (the "
        "warning is still recorded) or when Atropos fails (the run stops). For old or "
        "unusual T1w images.",
    )

    g_refmask = parser.add_argument_group("Options for reference mask generation")
    ref_default, ref_text = _species_default(
        [c.default_reference_regions for c in help_species(cfg)]
    )
    some_only = [r for r in ref_choices if not all(r in sp.reference_regions for sp in species)]
    ref = g_refmask.add_argument(
        "--ref-mask-name",
        action=_ExtendOverDefault,
        default=ref_default,
        choices=ref_choices,
        metavar="REGION",
        help="Predefined reference region (species definition); repeat the flag for "
        f"several regions (choices: {', '.join(ref_choices)})."
        + (f" Not defined for every bundled species: {', '.join(some_only)}; a participant "
           "whose species lacks a requested region stops the run before anything is "
           "written." if some_only else ""),
    )  # fmt: skip
    ref.default_text = ref_text
    fwhm_default, fwhm_text = _region_value(cfg, "lowspillwm", "psf_fwhm_mm")
    fwhm = g_refmask.add_argument(
        "--lowspillwm-fwhm",
        "--lowspillwm_fwhm",
        dest="lowspillwm_fwhm",
        type=_positive,
        default=fwhm_default,
        metavar="MM",
        help="FWHM in mm of the PET point-spread function used by the lowspillwm reference "
        "region (low-spill white matter): the grey-matter mask is smoothed by it to "
        "estimate the spill-in of each white-matter voxel (species setting "
        "reference_regions.lowspillwm.psf_fwhm_mm). Set it to your scanner's measured "
        "resolution.",
    )
    fwhm.default_text = fwhm_text
    spill_default, spill_text = _region_value(cfg, "lowspillwm", "max_spill_frac")
    spill = g_refmask.add_argument(
        "--lowspillwm-spill-threshold",
        "--lowspillwm_spillthreshold",
        dest="lowspillwm_spill_threshold",
        type=_fraction,
        default=spill_default,
        metavar="FRACTION",
        help="Largest estimated grey-matter spill-in fraction (0 to 1) of a white-matter "
        "voxel kept in the lowspillwm reference region (species setting "
        "reference_regions.lowspillwm.max_spill_frac). Lower is purer and smaller.",
    )
    spill.default_text = spill_text

    g_fs = parser.add_argument_group("Specific options for FreeSurfer preprocessing")
    g_fs.add_argument(
        "--fs-license-file",
        metavar="FILE",
        type=IsFile,
        help="Path to FreeSurfer license key file, needed by --hmc with --hmc-engine "
        "freesurfer (the default ants engine needs none); without this flag $FS_LICENSE, "
        "$FREESURFER_HOME/license.txt and $FREESURFER_HOME/.license are tried, and the run "
        "stops at once if none exists. Get it (for free) by registering at "
        "https://surfer.nmr.mgh.harvard.edu/registration.html",
    )

    g_other = parser.add_argument_group("Other options")
    g_other.add_argument("--version", action="version", version=f"monkeybiz v{__version__}")
    g_other.add_argument(
        "-v",
        "--verbose",
        dest="verbose_count",
        action="count",
        default=0,
        help="Increases log verbosity for each occurrence, debug level is -vvv",
    )
    g_other.add_argument(
        "-w",
        "--work-dir",
        action="store",
        type=Path,
        default=Path("work").absolute(),
        help="Path where intermediate results should be stored",
    )
    g_other.add_argument(
        "--clean-workdir",
        action="store_true",
        default=False,
        help="Clears working directory of contents. Use of this flag is not "
        "recommended when running concurrent processes of monkeybiz.",
    )
    g_other.add_argument(
        "--resource-monitor",
        action="store_true",
        default=False,
        help="Enable Nipype's resource monitoring to keep track of memory and CPU usage",
    )
    g_other.add_argument(
        "--write-graph",
        action="store_true",
        default=False,
        help="Write workflow graph.",
    )
    g_other.add_argument(
        "--stop-on-first-crash",
        action="store_true",
        default=False,
        help="Force stopping on first crash, even if a work directory was specified.",
    )
    g_other.add_argument(
        "--notrack",
        action="store_true",
        default=False,
        help="Accepted for compatibility with PETPrep command lines; monkeybiz never "
        "sends tracking information.",
    )
    g_other.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Print what would be processed (inputs and species per subject and session, "
        "settings and configuration files) and exit without writing anything.",
    )
    return parser


def _get_dotted(cfg: MonkeybizConfig, dotted: str) -> Any:
    node: Any = cfg
    for key in dotted.split("."):
        node = getattr(node, key)
    return node


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, int | float) and isinstance(b, int | float):
        return float(a) == float(b)
    return a == b


def cli_overrides(opts: argparse.Namespace, cfg: MonkeybizConfig) -> dict[str, Any]:
    """Return the dotted-key overrides for flags whose value differs from the settings.

    Args:
        opts: Parsed command line.
        cfg: The configuration the flag defaults were taken from.

    Returns:
        ``{"settings.hmc.fwhm_mm": 4.0, ...}`` for every :data:`CLI_OVERRIDES` flag
        whose value is not the configured value (``120`` and ``120.0`` count as equal).
        Without a species yet (``--species auto``) a ``species`` flag is an override
        when it is set (``--force-atropos``).
    """
    out = {}
    for dest, dotted in CLI_OVERRIDES.items():
        value = getattr(opts, dest)
        if value is None:  # not given, and no configured value to differ from
            continue
        if dotted.startswith("species.") and cfg.species is None:
            if value:
                out[dotted] = value
        elif not _same(value, _get_dotted(cfg, dotted)):
            out[dotted] = value
    return out


def surrogate_selection(anat: str, subjects: list[str] | None) -> bool | frozenset[str]:
    """Resolve the surrogate T1w flags into one run selection.

    Args:
        anat: ``--surrogate-anat``, ``off`` or ``auto``.
        subjects: ``--surrogate-subjects`` labels without ``sub-``, or None.

    Returns:
        The frozenset of labels when subjects are named, else True for ``auto`` and
        False for ``off``.
    """
    if subjects:
        return frozenset(subjects)
    return anat == "auto"


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line and fill :mod:`monkeybiz.config` (as PETPrep's parse_args).

    Args:
        args: Arguments without the program name; ``sys.argv[1:]`` when None.

    Returns:
        The parsed namespace. :mod:`monkeybiz.config` is reset and filled from it,
        with ``config.monkeybiz.layers`` holding the configuration after overrides
        (without a species under ``--species auto``). Sections are loaded but not
        initialised; the caller initialises them.
    """
    from monkeybiz import config

    argv = list(args) if args is not None else sys.argv[1:]
    pre = _config_preparser()
    known, _ = pre.parse_known_args(argv)
    species_given = any(a == "--species" or a.startswith("--species=") for a in argv)
    if known.species_file is not None and species_given:
        pre.error("--species and --species-file contradict each other: give one.")
    species = str(known.species_file.absolute()) if known.species_file else known.species
    config_file = known.config_file.absolute() if known.config_file else None
    try:
        cfg = load_config(species, config_file)
    except ConfigError as exc:
        pre.error(str(exc))
    parser = build_parser(cfg)
    opts = parser.parse_args(argv)

    petref_given = any(a == "--petref" or a.startswith("--petref=") for a in argv)
    if opts.surrogate_subjects is not None and opts.surrogate_anat == "auto":
        parser.error(
            "--surrogate-subjects and --surrogate-anat auto contradict each other: "
            "--surrogate-subjects already turns the surrogate on for the named subjects."
        )
    if opts.force_atropos and not opts.use_atropos:
        parser.error("--force-atropos and --no-atropos contradict each other.")
    if "--twa-window" in argv:
        if petref_given and opts.petref != "twa-window":
            parser.error(f"--twa-window needs --petref twa-window, not --petref {opts.petref}.")
        opts.petref = "twa-window"
    start, end = opts.twa_window
    if not 0 <= start < end:
        parser.error(f"--twa-window needs 0 <= START < END (minutes), got {start:g} {end:g}.")
    opts.twa_window = [start, end]
    overrides = cli_overrides(opts, cfg)
    try:
        effective = cfg.with_overrides(**overrides)
    except ConfigError as exc:
        parser.error(str(exc))

    if opts.hmc and effective.settings.hmc.engine == "freesurfer":
        usable, reason = freesurfer_engine_usable(opts.fs_license_file)
        if not usable:
            parser.error(
                f"--hmc with the FreeSurfer engine needs FreeSurfer, FSL and a FreeSurfer "
                f"licence: {reason}; provide them, or use --hmc-engine ants, which needs "
                "neither."
            )

    output_dir = opts.output_dir.absolute()
    work_dir = opts.work_dir.absolute()
    if output_dir == opts.bids_dir:
        parser.error(
            "The selected output folder is the same as the input BIDS folder. "
            "Please modify the output path (suggestion: "
            f"{opts.bids_dir / 'derivatives' / 'monkeybiz'})."
        )
    if opts.bids_dir in work_dir.parents:
        parser.error(
            "The selected working directory is a subdirectory of the input BIDS folder. "
            "Please modify the output path."
        )

    config.reset()
    config.execution.log_level = int(max(25 - 5 * opts.verbose_count, logging.DEBUG))
    settings = vars(opts).copy()
    settings["hmc_off"] = not settings.pop("hmc")
    settings["petref_specified"] = petref_given or "--twa-window" in argv
    settings["overrides"] = overrides
    settings["species"] = species
    settings["config_file"] = config_file
    config.from_dict(settings, init=False)
    # The command as typed; when called with explicit arguments (tests, Python), as
    # the monkeybiz command with those arguments.
    config.execution.cmdline = shlex.join(sys.argv if args is None else ["monkeybiz", *argv])
    config.monkeybiz.layers = effective
    return opts
