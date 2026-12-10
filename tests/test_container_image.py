"""The published image itself: offline ``--version`` and no FreeSurfer licence inside (slow).

Skips unless Docker and the image (``$MONKEYBIZ_IMAGE`` or ``mathesong/monkeybiz:latest``)
are available.
"""

import os
import shutil
import subprocess

import pytest

pytestmark = pytest.mark.slow


def _docker_image() -> str:
    if shutil.which("docker") is None:
        pytest.skip("docker not installed")
    image = os.environ.get("MONKEYBIZ_IMAGE", "mathesong/monkeybiz:latest")
    probe = subprocess.run(["docker", "image", "inspect", image], capture_output=True)
    if probe.returncode:
        pytest.skip(f"image {image} not present")
    return image


def test_container_version_offline():
    image = _docker_image()
    proc = subprocess.run(
        ["docker", "run", "--rm", "--network", "none", image, "--version"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0 and proc.stdout.startswith("monkeybiz v"), proc.stderr


def test_container_has_no_licence_key():
    image = _docker_image()
    proc = subprocess.run(
        ["docker", "run", "--rm", "--entrypoint", "ls", image, "/opt/freesurfer/license.txt"],
        capture_output=True,
    )
    assert proc.returncode != 0
