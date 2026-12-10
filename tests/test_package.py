"""Smoke tests for the monkeybiz package scaffold."""

import os
import subprocess
import sys

import monkeybiz


def test_version_is_a_string() -> None:
    assert isinstance(monkeybiz.__version__, str)
    assert monkeybiz.__version__


def test_cli_help_exits_zero() -> None:
    result = subprocess.run(
        ["monkeybiz", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0


def test_import_sets_nipype_no_et() -> None:
    env = {k: v for k, v in os.environ.items() if k != "NIPYPE_NO_ET"}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, monkeybiz; print(os.environ.get('NIPYPE_NO_ET'))",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert result.stdout.strip() == "1"
