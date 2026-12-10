"""Every setting, species key and flag that docs/troubleshooting.md names exists.

The page's convention (stated at its top): a setting is written `settings.<group>.<key>`,
a species value `species.<path>`, a flag `--flag`, each in backticks. A backticked
dotted name that starts with a settings group or a species key without its prefix is an
error too, so the convention is kept.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PAGE = REPO / "docs" / "troubleshooting.md"

#: A backticked token; its first word is the name (`--ct-starts rotated`,
#: `settings.ct.registration_starts: rotated`).
TOKEN = re.compile(r"`([^`\n]+)`")
NAME = re.compile(r"^(--[a-z][a-z0-9-]*|[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)+)")


def _names() -> list[str]:
    names = []
    for token in TOKEN.findall(PAGE.read_text()):
        match = NAME.match(token.strip())
        if match:
            names.append(match.group(1))
    return names


def _has(data, dotted: str) -> bool:
    for key in dotted.split("."):
        if not isinstance(data, dict) or key not in data:
            return False
        data = data[key]
    return True


def _species() -> list[dict]:
    from monkeybiz.conf import load_species_data

    return [load_species_data(name)[0] for name in ("cynomolgus", "rhesus")]


def test_the_page_names_settings_species_keys_and_flags():
    names = _names()
    assert any(n.startswith("settings.") for n in names)
    assert any(n.startswith("species.") for n in names)
    assert any(n.startswith("--") for n in names)


@pytest.mark.parametrize("name", sorted({n for n in _names() if n.startswith("settings.")}))
def test_setting_exists(name):
    from monkeybiz.conf import default_settings

    assert _has(default_settings(), name.removeprefix("settings.")), name


@pytest.mark.parametrize("name", sorted({n for n in _names() if n.startswith("species.")}))
def test_species_key_exists(name):
    path = name.removeprefix("species.")
    assert any(_has(data, path) for data in _species()), name


@pytest.mark.parametrize("name", sorted({n for n in _names() if n.startswith("--")}))
def test_flag_exists(name):
    from monkeybiz.cli.parser import build_parser

    options = {o for a in build_parser()._actions for o in a.option_strings}
    assert name in options, name


def test_no_unprefixed_setting_or_species_key():
    from monkeybiz.conf import default_settings

    groups = set(default_settings()) | set(_species()[0])
    bare = [n for n in _names() if not n.startswith(("settings.", "species.", "--"))
            and n.split(".")[0] in groups]  # fmt: skip
    assert not bare, f"write these as settings.<path> or species.<path>: {bare}"
