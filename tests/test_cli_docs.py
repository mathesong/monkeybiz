"""The flag and settings references in docs/usage.md are what scripts/gen_cli_docs.py
generates."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


def _generator():
    path = REPO / "scripts" / "gen_cli_docs.py"
    spec = importlib.util.spec_from_file_location("gen_cli_docs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_usage_flag_reference_matches_the_parser():
    gen = _generator()
    committed = gen.USAGE_MD.read_text()
    assert gen.splice(committed, gen.render_section()) == committed, (
        "docs/usage.md is out of date: run python scripts/gen_cli_docs.py"
    )


def test_usage_settings_reference_matches_the_schema():
    gen = _generator()
    committed = gen.USAGE_MD.read_text()
    section = gen.render_settings_section()
    assert gen.splice(committed, section, gen.SETTINGS_BEGIN, gen.SETTINGS_END) == committed, (
        "docs/usage.md is out of date: run python scripts/gen_cli_docs.py"
    )
    assert gen.render_document(committed) == committed


def test_every_setting_is_in_the_settings_reference():
    from monkeybiz.conf import default_settings

    gen = _generator()
    section = gen.render_settings_section()

    def leaves(node, path):
        for key, value in node.items():
            if isinstance(value, dict) and value:
                yield from leaves(value, [*path, key])
            else:
                yield ".".join([*path, key]), value

    rows = {line.split("|")[1].strip(): line for line in section.splitlines()
            if line.startswith("| `")}  # fmt: skip
    for key, value in leaves(default_settings(), []):
        assert f"`{key}`" in rows, key
        assert f"| `{json.dumps(value)}` |" in rows[f"`{key}`"], key
    assert "`motion_check.warn_displacement_mm` | number | `2.0` |" in section
    assert "warn_factor" not in section
    # a type from oneOf and from an array, and the first sentence only
    assert "| `hmc.init_frame` | integer or `\"auto\"` | `\"auto\"` |" in section
    assert "| `petref.window_min` | array of 2 numbers | `[0, 5]` |" in section
    assert "| `hmc.enabled` | boolean | `false` | Run head motion correction. |" in section


def test_every_flag_is_documented():
    from monkeybiz.cli.parser import build_parser

    text = (REPO / "docs" / "usage.md").read_text()
    parser = build_parser()
    for action in parser._actions:
        if action.help == "==SUPPRESS==" or "-h" in action.option_strings:
            continue
        for option in action.option_strings:
            assert f"`{option}" in text, option


def test_generated_section_is_independent_of_the_current_directory(tmp_path, monkeypatch):
    gen = _generator()
    here = gen.render_section()
    monkeypatch.chdir(tmp_path)
    assert gen.render_section() == here


def test_usage_species_reference_matches_the_species_definitions():
    """The species keys a config file's species group can set, with each bundled
    species' value."""
    from monkeybiz.conf import load_species_data

    gen = _generator()
    committed = gen.USAGE_MD.read_text()
    section = gen.render_species_section()
    assert gen.splice(committed, section, gen.SPECIES_BEGIN, gen.SPECIES_END) == committed, (
        "docs/usage.md is out of date: run python scripts/gen_cli_docs.py"
    )
    data, _ = load_species_data("cynomolgus")
    semiovale = data["reference_regions"]["semiovale"]
    for key, value in semiovale.items():
        row = f"| `reference_regions.semiovale.{key}` |"
        assert row in section and f"`{json.dumps(value)}`" in section.split(row)[1].split("\n")[0]
    assert "| `template.tissue_priors.vessels` |" in section
    assert "| `atlases` |" in section and "`wholegmp50`" not in section.split("| `atlases` |")[1]


def test_examples_readme_species_group_loads(tmp_path):
    """The species group shown in examples/README.md is a valid config file."""
    import re

    from monkeybiz.conf import load_config

    text = (REPO / "examples" / "README.md").read_text()
    block = next(b for b in re.findall(r"```\n(.*?)```", text, re.S) if '"species"' in b)
    config = tmp_path / "c.json"
    config.write_text(block)
    cfg = load_config("cynomolgus", config)
    assert cfg.species.reference_regions.semiovale.erode_mm == 1.0
    assert cfg.species.reference_regions.semiovale.min_volume_mm3 == 30


@pytest.mark.parametrize(
    "key", ["start", "head_cap_depth_mm", "crop_radius_mm", "retry_offsets_mm"]
)
def test_brain_extraction_start_keys_are_documented(key):
    dotted = f"normalisation.brain_extraction.initialisation.{key}"
    assert f"`{dotted}`" in (REPO / "docs" / "usage.md").read_text()
