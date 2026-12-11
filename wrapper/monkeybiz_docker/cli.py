"""``monkeybiz-docker``: run monkeybiz in its Docker image, in the style of ``petprep-docker``.

The wrapper takes monkeybiz's own command line, mounts the host paths it names into the
container and passes every other argument through unchanged. Its ``--help`` lists every
monkeybiz flag with monkeybiz's own help (:mod:`monkeybiz_docker._monkeybiz_options`,
generated from monkeybiz's parser), and a flag monkeybiz does not know is an error before
Docker starts; arguments after a bare ``--`` are passed on unchecked (for an image newer
than the wrapper)::

    monkeybiz-docker BIDS_DIR OUTPUT_DIR participant --hmc --fs-license-file license.txt

becomes ``docker run --rm --network none --platform linux/amd64 -u UID:GID -v
BIDS_DIR:/data:ro -v OUTPUT_DIR:/out -v license.txt:/opt/freesurfer/license.txt:ro IMAGE
/data /out participant --hmc``. Mounted: the BIDS dataset (read-only), the output
folder, the working folder (``-w``), the FreeSurfer licence (``--fs-license-file`` or
``$FS_LICENSE``), the settings file (``--config``), a custom species definition
(``--species-file``), ``--bids-filter-file``, ``--anat-derivatives`` study folders,
``--derivatives`` folders and an
optional TemplateFlow folder with extra atlases (``--templateflow-home``). ``--species``
(a bundled name or ``auto``) passes through unchanged.

A FreeSurfer licence is needed only when head motion correction runs with the FreeSurfer
engine (``--hmc --hmc-engine freesurfer``); the default ANTs engine needs none. The
wrapper mounts a licence whenever one is given, and otherwise mounts nothing: monkeybiz
itself stops at once, naming what is missing, when a run needs a licence it does not
have. The container always runs with ``--network none``: monkeybiz needs no network
access at run time. ``--print-command`` prints the ``docker run`` command instead of
running it, and needs neither Docker nor the image.

Before a run the wrapper checks that Docker works, offers to pull the image when it is
missing, and looks for newer versions of itself and of the image
(:mod:`monkeybiz_docker.update_check`).
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from ._monkeybiz_options import GROUPS, MONKEYBIZ_VERSION, MOUNTED_HELP
from ._version import __version__
from .update_check import DISABLE_ENV, check_for_updates

DEFAULT_IMAGE = "mathesong/monkeybiz:latest"
DEFAULT_PLATFORM = "linux/amd64"
FS_LICENSE_TARGET = "/opt/freesurfer/license.txt"
TEMPLATEFLOW_TARGET = "/opt/templateflow-user"
CONFIG_TARGET = "/configs/config.json"
SPECIES_TARGET = "/configs/species.yaml"
BIDS_FILTER_TARGET = "/configs/bids_filter.json"
DERIVATIVES_TARGET = "/derivatives"
MISSING_IMAGE = "Image '{}' is not on this computer.\nWould you like to download it? [Y/n] "


def _path(value: str) -> Path:
    """A host path; an empty one (an unset shell variable) would mount the working folder."""
    if value == "":
        raise argparse.ArgumentTypeError("empty path: is a shell variable unset?")
    return Path(value).expanduser()


class _PassThrough(argparse.Action):
    """Record a monkeybiz flag and its values, in command-line order, for monkeybiz."""

    def __call__(self, parser, namespace, values, option_string=None):
        tokens = list(getattr(namespace, self.dest, None) or [])
        tokens.append(option_string)
        if values is not None:
            tokens += values if isinstance(values, list) else [values]
        setattr(namespace, self.dest, tokens)


def _help(dest: str, extra: str = "") -> str:
    return f"{MOUNTED_HELP.get(dest, '')} {extra}".strip().replace("%", "%%")


def _add_monkeybiz_options(parser: argparse.ArgumentParser) -> None:
    """Add monkeybiz's flags, by its argument groups, as pass-through options."""
    for group in GROUPS:
        g = parser.add_argument_group(f"monkeybiz: {group['title']}")
        for opt in group["options"]:
            kwargs = {
                "action": _PassThrough,
                "dest": "monkeybiz_args",
                "nargs": opt["nargs"],
                "help": opt["help"].replace("%", "%%"),
            }
            metavar = opt["metavar"]
            if opt["choices"] and not opt["open_choices"]:
                kwargs["choices"] = opt["choices"]  # shown as {a,b}
            elif metavar is None and opt["nargs"] != 0:
                metavar = opt["flags"][0].lstrip("-").upper().replace("-", "_")
            if metavar is not None:
                kwargs["metavar"] = tuple(metavar) if isinstance(metavar, list) else metavar
            g.add_argument(*opt["flags"], **kwargs)


def get_parser() -> argparse.ArgumentParser:
    """Return the wrapper's parser: its own options and every monkeybiz flag."""
    parser = argparse.ArgumentParser(
        prog="monkeybiz-docker",
        usage="%(prog)s BIDS_DIR OUTPUT_DIR {participant,group} [options]",
        allow_abbrev=False,  # never take an abbreviated monkeybiz flag for a wrapper one
        description="Run monkeybiz in its Docker image. Docker must be installed and "
        "running (check with `docker info`). Host paths are mounted into the container; "
        f"every monkeybiz flag below (those of monkeybiz {MONKEYBIZ_VERSION}) is passed to "
        "monkeybiz unchanged. Arguments after a bare -- are passed on unchecked. "
        "Documentation: https://github.com/mathesong/monkeybiz/blob/main/docs/usage.md",
        epilog="Example: monkeybiz-docker /data/STUDY /data/STUDY/derivatives/monkeybiz "
        "participant -w /scratch/work --participant-label 01 --ct-starts rotated",
    )
    parser.add_argument("bids_dir", nargs="?", type=_path, help=_help("bids_dir", "Mounted "
                        "read-only."))  # fmt: skip
    parser.add_argument("output_dir", nargs="?", type=_path, help=_help("output_dir"))
    parser.add_argument(
        "analysis_level", nargs="?", choices=["participant", "group"],
        help=_help("analysis_level"),
    )  # fmt: skip
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print the wrapper's version, and the image's when the image is present",
    )

    g_map = parser.add_argument_group("Paths mounted into the container")
    g_map.add_argument("-w", "--work-dir", type=_path, help=_help("work_dir"))
    g_map.add_argument(
        "--fs-license-file",
        type=_path,
        default=os.getenv("FS_LICENSE") or None,
        metavar="FILE",
        help="FreeSurfer licence key (default: $FS_LICENSE); needed only with --hmc and "
        "--hmc-engine freesurfer (not with the default ANTs engine)",
    )
    g_map.add_argument("--config", type=_path, metavar="FILE.json", help=_help("config_file"))
    g_map.add_argument(
        "--species-file", type=_path, metavar="FILE", help=_help("species_file")
    )
    g_map.add_argument(
        "--bids-filter-file", type=_path, metavar="FILE", help=_help("bids_filters")
    )
    g_map.add_argument(
        "--anat-derivatives", nargs="+", type=_path, metavar="STUDY_DIR",
        help=_help("anat_derivatives"),
    )  # fmt: skip
    g_map.add_argument(
        "-d", "--derivatives", nargs="+", metavar="PACKAGE=PATH", help=_help("derivatives")
    )
    g_map.add_argument(
        "--templateflow-home",
        type=_path,
        metavar="DIR",
        help="Use this TemplateFlow folder instead of the bundled one (for extra atlases)",
    )

    _add_monkeybiz_options(parser)

    g_run = parser.add_argument_group("Container options")
    g_run.add_argument(
        "-i", "--image", default=DEFAULT_IMAGE, help=f"Image to run (default: {DEFAULT_IMAGE})"
    )
    g_run.add_argument(
        "-e",
        "--env",
        nargs=2,
        action="append",
        default=[],
        metavar=("VAR", "VALUE"),
        help="Set an environment variable in the container (e.g. ANTS_RANDOM_SEED 42)",
    )
    g_run.add_argument(
        "-u",
        "--user",
        help="UID[:GID] to run as (default: yours, so outputs belong to you)",
    )
    g_run.add_argument(
        "--platform",
        default=DEFAULT_PLATFORM,
        help=f"Platform of the image (default: {DEFAULT_PLATFORM}, the only one published)",
    )
    g_run.add_argument("--shell", action="store_true", help="Open bash instead of monkeybiz")
    g_run.add_argument(
        "--print-command",
        action="store_true",
        help="Print the docker command and exit without running it (needs no Docker)",
    )
    g_run.add_argument(
        "--skip-image-check",
        action="store_true",
        help="Do not check that the image is present before running",
    )
    g_run.add_argument(
        "--no-update-check",
        dest="update_check",
        action="store_false",
        help="Do not check for newer versions of monkeybiz-docker and of the default image. "
        "The check asks PyPI and Docker Hub at most once a day and only prints a message; "
        f"setting {DISABLE_ENV}=1 does the same",
    )
    return parser


def _default_user() -> str | None:
    if hasattr(os, "getuid"):
        return f"{os.getuid()}:{os.getgid()}"
    return None


def build_command(argv: Sequence[str], make_dirs: bool = False) -> list[str]:
    """Compose the ``docker run`` command for a ``monkeybiz-docker`` command line.

    Args:
        argv: The wrapper's arguments (without the program name).
        make_dirs: Create the output and working folders first, so that they belong to
            the user rather than to Docker's root.

    Returns:
        The full ``docker run ...`` argument list.
    """
    argv = list(argv)
    unchecked: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, unchecked = argv[:cut], argv[cut + 1 :]
    parser = get_parser()
    opts = parser.parse_args(argv)
    passthrough = [*(opts.monkeybiz_args or []), *unchecked]
    mounts: list[tuple[Path, str, bool]] = []  # (host, container, read-only)
    args: list[str] = []

    def mount(host: Path, target: str, ro: bool = True) -> str:
        mounts.append((host.expanduser().resolve(), target, ro))
        return target

    if opts.version:
        args.append("--version")
    else:
        if opts.bids_dir:
            args.append(mount(opts.bids_dir, "/data"))
        if opts.output_dir:
            if make_dirs:
                opts.output_dir.mkdir(parents=True, exist_ok=True)
            args.append(mount(opts.output_dir, "/out", ro=False))
        if opts.analysis_level:
            args.append(opts.analysis_level)
    if opts.work_dir:
        if make_dirs:
            opts.work_dir.mkdir(parents=True, exist_ok=True)
        args += ["-w", mount(opts.work_dir, "/work", ro=False)]
    if opts.fs_license_file:
        if not opts.fs_license_file.is_file():
            parser.error(f"FreeSurfer licence not found: {opts.fs_license_file}")
        mount(opts.fs_license_file, FS_LICENSE_TARGET)
    # Docker creates a missing bind-mount source as an empty folder, so a typo would
    # otherwise surface later as a confusing error inside the container.
    for flag, path in (
        ("--config", opts.config),
        ("--species-file", opts.species_file),
        ("--bids-filter-file", opts.bids_filter_file),
    ):
        if path is not None and not path.is_file():
            parser.error(f"{flag}: file not found: {path}")
    if opts.config:
        args += ["--config", mount(opts.config, CONFIG_TARGET)]
    if opts.species_file:
        args += ["--species-file", mount(opts.species_file, SPECIES_TARGET)]
    if opts.bids_filter_file:
        args += ["--bids-filter-file", mount(opts.bids_filter_file, BIDS_FILTER_TARGET)]
    if opts.anat_derivatives:
        args.append("--anat-derivatives")
        args += [mount(p, f"/anat_derivatives/{i}") for i, p in enumerate(opts.anat_derivatives)]
    if opts.derivatives:
        args.append("--derivatives")
        for i, spec in enumerate(opts.derivatives):
            name, sep, loc = spec.partition("=")
            host = _path(loc if sep else spec)
            if not host.is_dir():
                parser.error(f"--derivatives: folder not found: {host}")
            target = mount(host, f"{DERIVATIVES_TARGET}/{i}")
            args.append(f"{name if sep else host.expanduser().resolve().name}={target}")
    env = list(opts.env)
    if opts.templateflow_home:
        mount(opts.templateflow_home, TEMPLATEFLOW_TARGET)
        env.append(["TEMPLATEFLOW_HOME", TEMPLATEFLOW_TARGET])

    command = ["docker", "run", "--rm", "--network", "none"]
    if opts.platform:
        command += ["--platform", opts.platform]
    if sys.stdin.isatty() and sys.stdout.isatty():
        command.append("-it")
    user = opts.user or _default_user()
    if user:
        command += ["-u", user]
    for var, value in env:
        command += ["-e", f"{var}={value}"]
    for host, target, ro in mounts:
        command += ["-v", f"{host}:{target}" + (":ro" if ro else "")]
    if opts.shell:
        return [*command, "--entrypoint", "bash", opts.image]
    return [*command, opts.image, *args, *passthrough]


def check_docker() -> None:
    """Stop early, with Docker's own message, when Docker is missing or not usable."""
    if shutil.which("docker") is None:
        raise SystemExit("monkeybiz-docker: the docker command was not found. Install Docker.")
    try:
        subprocess.run(["docker", "info"], capture_output=True, text=True, check=True)
    except OSError as error:
        raise SystemExit(f"monkeybiz-docker: could not run Docker: {error}") from error
    except subprocess.CalledProcessError as error:
        output = (error.stderr or error.stdout or "").strip()
        if output:
            print(output, file=sys.stderr)
        raise SystemExit(
            "monkeybiz-docker: Docker is not running, or you do not have permission to use it."
        ) from error


def image_exists(image: str) -> bool:
    """Whether the image is on this computer."""
    try:
        result = subprocess.run(["docker", "image", "inspect", image], capture_output=True)
    except OSError:
        return False
    return result.returncode == 0


def pull_image(image: str, platform: str | None = DEFAULT_PLATFORM) -> None:
    """Download the image with ``docker pull``; stop if that fails."""
    command = ["docker", "pull"]
    if platform:
        command += ["--platform", platform]
    print(f"Downloading {image}. This may take a while...", file=sys.stderr, flush=True)
    if subprocess.run([*command, image]).returncode:
        raise SystemExit(f"monkeybiz-docker: could not download {image}")


def ensure_image(image: str, platform: str | None = DEFAULT_PLATFORM) -> None:
    """Make sure the image is present, offering to pull it when it is not.

    Without a terminal to ask on (a batch job) the image is pulled, as ``docker run``
    would do.
    """
    if image_exists(image):
        return
    if sys.stdin.isatty():
        try:
            answer = input(MISSING_IMAGE.format(image))
        except EOFError:
            answer = "n"
        if answer.strip().lower() not in ("", "y", "yes"):
            raise SystemExit(f"monkeybiz-docker: image '{image}' is required")
    pull_image(image, platform=platform)


def print_version(opts: argparse.Namespace) -> int:
    """Print the wrapper's version, then the image's if Docker and the image are here."""
    print(f"monkeybiz-docker {__version__}")
    if shutil.which("docker") is None or not image_exists(opts.image):
        return 0
    command = ["docker", "run", "--rm", "--network", "none"]
    if opts.platform:
        command += ["--platform", opts.platform]
    try:
        result = subprocess.run(
            [*command, opts.image, "--version"], capture_output=True, text=True, timeout=120
        )
    except (OSError, subprocess.SubprocessError):
        return 0
    if result.returncode == 0 and result.stdout.strip():
        print(f"{result.stdout.strip()} (image {opts.image})")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``monkeybiz-docker``."""
    argv = list(sys.argv[1:] if argv is None else argv)
    opts, _ = get_parser().parse_known_args(argv[: argv.index("--")] if "--" in argv else argv)
    if opts.version and not opts.print_command:
        return print_version(opts)
    command = build_command(argv)  # every argument error before anything else
    if opts.print_command:
        print(shlex.join(command))
        return 0
    check_docker()
    if not opts.skip_image_check:
        ensure_image(opts.image, platform=opts.platform)
    if opts.update_check:
        # Another image is a deliberate choice that a newer default image says nothing about
        check_for_updates(check_image=opts.image == DEFAULT_IMAGE, image=opts.image)
    command = build_command(argv, make_dirs=True)
    print("RUNNING: " + shlex.join(command), file=sys.stderr)
    return subprocess.run(command).returncode


if __name__ == "__main__":
    sys.exit(main())
