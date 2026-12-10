"""One version everywhere: the package, the ``monkeybiz-docker`` wrapper and CITATION.cff."""

import re
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _package_version() -> str:
    with open(REPO / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["project"]["version"]


def _wrapper_version() -> str:
    text = (REPO / "wrapper" / "monkeybiz_docker" / "_version.py").read_text()
    match = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE)
    assert match, "no __version__ in wrapper/monkeybiz_docker/_version.py"
    return match.group(1)


def _citation_version() -> str:
    text = (REPO / "CITATION.cff").read_text()
    match = re.search(r"^version:\s*[\"']?([^\"'\s]+)", text, re.MULTILINE)
    assert match, "no version in CITATION.cff"
    return match.group(1)


def test_versions_agree():
    package = _package_version()
    assert _wrapper_version() == package
    assert _citation_version() == package
