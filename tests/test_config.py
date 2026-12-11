"""Tests for the settings (schema defaults, --config file) and the species definitions."""

import hashlib
import json
import pickle
from pathlib import Path

import pytest
import yaml

from monkeybiz.conf import (
    ConfigError,
    available,
    default_settings,
    load_config,
    settings_json,
    species_for,
)
from monkeybiz.conf.loader import (
    AUTODETECT_FILE,
    CONF_DIR,
    DATA_DIR,
    SCHEMA_DIR,
    accepted_species_names,
    resolve_lut,
    settings_file_name,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "monkeybiz" / "data" / "templateflow" / "MANIFEST.json"
EXAMPLE = REPO_ROOT / "examples" / "settings_example.json"

#: The built-in settings, verbatim: a change to a default must be deliberate and show here.
DEFAULT_SETTINGS = {"hmc": {"enabled": False,
         "fwhm_mm": 3.5,
         "threshold_frac": 0.2,
         "start_time_s": 120,
         "init_frame": "auto",
         "init_frame_fix": False,
         "memory_policy": "auto",
         "engine": "ants",
         "ants": {"iterations": 5,
                  "init_template": "frame",
                  "iscale": True,
                  "metric": "MI",
                  "radius_or_number_of_bins": 32,
                  "sampling_percentage": 1.0,
                  "gradient_step": 0.1,
                  "shrink_factors": [4, 2, 1],
                  "smoothing_sigmas": [2, 1, 0],
                  "registration_iterations": [1000, 500, 250],
                  "convergence_threshold": 1e-06,
                  "convergence_window": 10,
                  "winsorize_quantiles": [0.005, 0.995],
                  "mask_dilation_mm": 6.0,
                  "update_warn_mm": 0.3}},
 "petref": {"strategy": "twa", "window_min": [0, 5]},
 "t1w_orientation": "header",
 "ct": {"available": True,
        "frame_of_reference": "assert",
        "header_tolerance_mm": 2.0,
        "header_tolerance_deg": 2.0,
        "hu_window": [-200, 1500],
        "downsample_to_mm": 1.0,
        "no_pet_voxel_mm": 1.2,
        "body_threshold_hu": -150,
        "bone_threshold_hu": 400,
        "bone_threshold_fallback_hu": [300, 200],
        "registration_starts": "translation",
        "t1w_start_rotations_deg": [[-60, 0, 0], [-30, 0, 0], [30, 0, 0], [60, 0, 0]],
        "t1w_start_min_improvement": 0.002},
 "coreg": {"dof": "rigid",
           "affine_scale_range": [0.9, 1.1],
           "affine_max_anisotropy": 1.03,
           "affine_mask_dilation_mm": 10.0,
           "shrink_factors": [4, 2, 1],
           "smoothing_sigmas": [2, 1, 0],
           "metric": "MI",
           "iterations": [1000, 500, 250],
           "radius_or_number_of_bins": 32,
           "sampling_percentage": 1.0,
           "gradient_step": 0.1,
           "convergence_threshold": 1e-06,
           "convergence_window": 10,
           "winsorize_quantiles": [0.005, 0.995],
           "t1w_mask_dilation_mm": 5.0,
           "search_mask_dilation_mm": 20.0,
           "multistart_shift_mm": 6.0,
           "multistart_rot_deg": 6.0,
           "multistart_max_disagreement_deg": 1.0,
           "max_initial_to_final_deg": 10.0},
 "coreg_contrast_min": 1.03,
 "surrogate": {"bridge": "auto",
               "transform": "similarity",
               "rank_by": "cavity_surface_distance",
               "max_candidates": None,
               "scale_range": [0.8, 1.25],
               "max_anisotropy": 1.15},
 "brain_mask_refinement": {"advisory_removed_frac": 0.05},
 "motion_check": {"n_frames": 4,
                  "max_displacement_mm": 1.2,
                  "max_rotation_deg": 2.0,
                  "warn_displacement_mm": 2.0,
                  "metric": "MI"},
 "late_frames": {"after_s": 1800,
                 "max_step_frac": 0.25,
                 "max_roughness": 0.1,
                 "roughness_single_frame_share": 0.8},
 "coverage_min_frac": 0.5,
 "min_pet_voxels": 10,
 "reference_coverage_min_frac": 0.7,
 "reference_min_pet_voxels": 20,
 "fd_threshold_mm": 0.5,
 "dvars_threshold": 1.5}  # fmt: skip


def _write_species(tmp_path: Path, edit, name: str = "cynomolgus") -> Path:
    data = yaml.safe_load((CONF_DIR / "species" / f"{name}.yaml").read_text())
    edit(data)
    out = tmp_path / f"{name}.yaml"
    out.write_text(yaml.safe_dump(data))
    return out


def _write_config(tmp_path: Path, data, name: str = "config.json") -> Path:
    path = tmp_path / name
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


# ---------------------------------------------------------------------------------------
# Built-in defaults
# ---------------------------------------------------------------------------------------


def test_default_settings_are_the_built_in_values():
    """The schema defaults, and the settings of a run without a config file, are
    ``DEFAULT_SETTINGS``: no default changes by accident."""
    assert default_settings() == DEFAULT_SETTINGS
    assert load_config().settings.to_dict() == DEFAULT_SETTINGS


def test_example_config_file_gives_the_default_settings():
    """The example spells out the defaults, but for the early-window PET reference
    (petref.strategy twa-window) and the stricter contrast minimum that goes with it (1.5)."""
    cfg = load_config(config=EXAMPLE)
    expected = default_settings()
    expected["petref"] = {"strategy": "twa-window", "window_min": [0, 5]}
    expected["coreg_contrast_min"] = 1.5
    assert cfg.settings.to_dict() == expected
    window = load_config().with_overrides(**{"settings.petref.strategy": "twa-window",
                                             "settings.coreg_contrast_min": 1.5})  # fmt: skip
    assert cfg.settings_sha256 == window.settings_sha256  # same effective settings
    assert cfg.config_file.path == str(EXAMPLE.resolve())


def test_every_setting_has_a_default_and_a_description():
    schema = json.loads((SCHEMA_DIR / "settings.schema.json").read_text())
    assert "required" not in json.dumps(schema)

    def walk(node, where):
        assert node.get("additionalProperties") is False, where
        for key, sub in node["properties"].items():
            assert "description" in sub, f"{where}.{key} lacks a description"
            assert "default" in sub, f"{where}.{key} lacks a default"
            if sub.get("type") == "object":
                walk(sub, f"{where}.{key}")

    walk(schema, "$")


def test_species_schema_describes_every_property():
    def walk(node, where):
        if isinstance(node, dict):
            for key, sub in node.get("properties", {}).items():
                assert "description" in sub, f"{where}.{key} lacks a description"
            for key, sub in node.items():
                if key != "if":  # conditions select a branch; they declare no fields
                    walk(sub, f"{where}.{key}")
        elif isinstance(node, list):
            for i, sub in enumerate(node):
                walk(sub, f"{where}[{i}]")

    schema = json.loads((SCHEMA_DIR / "species.schema.json").read_text())
    assert schema["additionalProperties"] is False
    walk(schema, "species")


# ---------------------------------------------------------------------------------------
# The --config file
# ---------------------------------------------------------------------------------------


def test_config_file_sets_grouped_keys_over_the_defaults(tmp_path):
    path = _write_config(tmp_path, {"hmc": {"fwhm_mm": 4.0}, "petref": {"window_min": [1, 6]},
                                    "coreg_contrast_min": 1.1})  # fmt: skip
    cfg = load_config(config=path)
    assert cfg.settings.hmc.fwhm_mm == 4.0
    assert cfg.settings.hmc.start_time_s == 120  # the rest of the group: defaults
    assert cfg.settings.petref.window_min == (1, 6)
    assert cfg.settings.petref.strategy == "twa-window"  # implied by the window
    assert cfg.settings.coreg_contrast_min == 1.1
    assert cfg.settings.ct.to_dict() == default_settings()["ct"]
    record = cfg.config_file
    assert (record.layer, record.path) == ("config", str(path.resolve()))
    assert record.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


def test_config_file_flag_override_precedence(tmp_path):
    """CLI (with_overrides) > config file > default."""
    path = _write_config(tmp_path, {"hmc": {"fwhm_mm": 4.0, "start_time_s": 60}})
    cfg = load_config(config=path).with_overrides(**{"settings.hmc.fwhm_mm": 5.0})
    assert cfg.settings.hmc.fwhm_mm == 5.0  # the flag
    assert cfg.settings.hmc.start_time_s == 60  # the file
    assert cfg.settings.hmc.threshold_frac == 0.2  # the default


@pytest.mark.parametrize("text", ["", "  \n", "{}"])
def test_empty_config_file_sets_nothing(tmp_path, text):
    cfg = load_config(config=_write_config(tmp_path, text))
    assert cfg.settings.to_dict() == default_settings()
    assert cfg.config_file is not None  # still recorded


def test_unknown_key_is_rejected_with_its_path(tmp_path):
    path = _write_config(tmp_path, {"ct": {"bogus_knob": 1}, "hmcc": {}})
    with pytest.raises(ConfigError) as exc:
        load_config(config=path)
    msg = str(exc.value)
    assert f"{path.resolve()}: $.ct: Additional properties are not allowed ('bogus_knob'" in msg
    assert "'hmcc' was unexpected" in msg


def test_wrong_type_names_the_key_path(tmp_path):
    path = _write_config(tmp_path, {"hmc": {"fwhm_mm": "wide"}, "late_frames": {"after_s": -1}})
    with pytest.raises(ConfigError) as exc:
        load_config(config=path)
    msg = str(exc.value)
    assert "$.hmc.fwhm_mm: 'wide' is not of type 'number'" in msg
    assert "$.late_frames.after_s" in msg  # every error, not only the first


def test_config_file_must_be_a_json_object(tmp_path):
    with pytest.raises(ConfigError, match=r"\$: \[1, 2\] is not of type 'object'"):
        load_config(config=_write_config(tmp_path, "[1, 2]"))
    with pytest.raises(ConfigError, match="JSON parse error"):
        load_config(config=_write_config(tmp_path, "{hmc: 1}"))
    with pytest.raises(ConfigError, match="config file not found"):
        load_config(config=tmp_path / "missing.json")


def test_no_pet_voxel_must_be_positive(tmp_path):
    with pytest.raises(ConfigError, match=r"\$\.ct\.no_pet_voxel_mm: 0 is less than or equal"):
        load_config(config=_write_config(tmp_path, {"ct": {"no_pet_voxel_mm": 0}}))


def test_drift_warning_threshold_is_not_below_the_advisory_one(tmp_path):
    cfg = load_config(config=_write_config(tmp_path, {}))
    assert cfg.settings.motion_check.warn_displacement_mm == 2.0
    assert cfg.settings.motion_check.max_displacement_mm == 1.2
    path = _write_config(tmp_path, {"motion_check": {"max_displacement_mm": 2.5}})
    with pytest.raises(ConfigError) as exc:
        load_config(config=path)
    assert ("$.motion_check.warn_displacement_mm: 2.0 is below max_displacement_mm 2.5"
            in str(exc.value))


def test_cross_field_checks_of_the_settings(tmp_path):
    path = _write_config(tmp_path, {"petref": {"window_min": [5, 2]},
                                    "coreg": {"affine_scale_range": [1.1, 0.9],
                                              "smoothing_sigmas": [2, 1]}})  # fmt: skip
    with pytest.raises(ConfigError) as exc:
        load_config(config=path)
    msg = str(exc.value)
    assert "window_min: start 5 is not before end 2" in msg
    assert "affine_scale_range: min 1.1 is not below max 0.9" in msg
    assert "$.coreg: shrink_factors and smoothing_sigmas differ in length" in msg


# ---------------------------------------------------------------------------------------
# Provenance: checksums
# ---------------------------------------------------------------------------------------


def test_config_files_and_checksums(tmp_path):
    cfg = load_config("cynomolgus", config=EXAMPLE)
    assert [f.layer for f in cfg.config_files] == ["species", "config", "settings"]
    species, config, settings = cfg.config_files
    assert species.name == "cynomolgus"
    for record in (species, config):
        assert record.sha256 == hashlib.sha256(Path(record.path).read_bytes()).hexdigest()
    assert settings.path == ""  # not written yet
    assert settings.sha256 == hashlib.sha256(settings_json(cfg.settings).encode()).hexdigest()
    written, path = cfg.write_settings(tmp_path / "logs")
    assert path.name == settings_file_name(cfg.settings_sha256)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == cfg.settings_sha256
    assert json.loads(path.read_text()) == cfg.settings.to_dict()
    assert written.settings_record.path == str(path)
    assert written.to_dict()["config_files"][2] == {"layer": "settings", "path": str(path),
                                                    "sha256": cfg.settings_sha256}  # fmt: skip
    assert species.to_dict()["name"] == "cynomolgus"


def test_settings_checksum_follows_the_effective_values():
    base = load_config()
    changed = base.with_overrides(**{"settings.hmc.fwhm_mm": 4.0})
    assert changed.settings_sha256 != base.settings_sha256
    back = changed.with_overrides(**{"settings.hmc.fwhm_mm": 3.5})
    assert back.settings_sha256 == base.settings_sha256


# ---------------------------------------------------------------------------------------
# Overrides
# ---------------------------------------------------------------------------------------


def test_with_overrides_changes_exactly_one_value():
    cfg = load_config("cynomolgus")
    new = cfg.with_overrides(**{"settings.hmc.fwhm_mm": 4.0})
    before, after = cfg.to_dict(), new.to_dict()
    assert after["settings"]["hmc"]["fwhm_mm"] == 4.0
    assert before["settings"]["hmc"]["fwhm_mm"] == 3.5
    assert after.pop("overrides") == {"settings.hmc.fwhm_mm": 4.0}
    assert before.pop("overrides") == {}
    after["settings"]["hmc"]["fwhm_mm"] = 3.5
    after.pop("config_files"), before.pop("config_files")  # the settings checksum differs
    assert after == before


def test_with_overrides_revalidates_and_rejects_bad_keys():
    cfg = load_config("cynomolgus")
    with pytest.raises(ConfigError, match="fwhm_mm"):
        cfg.with_overrides(**{"settings.hmc.fwhm_mm": "wide"})
    with pytest.raises(ConfigError, match="not a mapping"):
        cfg.with_overrides(**{"settings.nothing.here": 1})
    with pytest.raises(ConfigError, match="must start with"):
        cfg.with_overrides(**{"hmc.fwhm_mm": 1})
    with pytest.raises(ConfigError, match="must start with"):
        cfg.with_overrides(**{"protocol.hmc.fwhm_mm": 1})  # the old layers are gone
    with pytest.raises(ConfigError, match="window_min: start 5 is not before end 2"):
        cfg.with_overrides(**{"settings.petref.window_min": [5, 2]})


def test_species_override_waits_for_the_species():
    auto = load_config().with_overrides(**{"species.force_atropos": True})
    assert auto.species is None
    for name in ("cynomolgus", "rhesus"):
        sub = auto.with_species(name)
        assert sub.species.force_atropos is True
        assert sub.species_name == name
        assert sub.settings == auto.settings
    assert load_config("rhesus").species.force_atropos is False


def test_config_is_frozen_and_picklable():
    cfg = load_config("cynomolgus", config=EXAMPLE)
    with pytest.raises(AttributeError):
        cfg.settings.hmc.fwhm_mm = 1.0
    with pytest.raises(AttributeError):
        cfg.species = None
    assert pickle.loads(pickle.dumps(cfg)) == cfg


def test_window_in_a_config_file_implies_twa_window(tmp_path):
    """petref.window_min is a twa-window setting: without a strategy it implies it (as
    --twa-window does); with another strategy given both are kept (the window unused)."""
    cfg = load_config(config=_write_config(tmp_path, {"petref": {"window_min": [0, 5]}}))
    assert cfg.settings.petref.strategy == "twa-window"
    path = _write_config(tmp_path, {"petref": {"strategy": "twa", "window_min": [1, 6]}})
    cfg = load_config(config=path)
    assert cfg.settings.petref.strategy == "twa" and cfg.settings.petref.window_min == (1, 6)
    cfg = load_config(config=_write_config(tmp_path, {"petref": {"strategy": "sum"}}))
    assert cfg.settings.petref.strategy == "sum"


def test_effective_settings_file_loads_back_unchanged(tmp_path):
    """A run's logs/settings-<sha>.json (every key, petref.strategy twa and window_min
    both written) is a valid --config file and gives the same settings and checksum."""
    cfg = load_config()
    _, path = cfg.write_settings(tmp_path / "logs")
    again = load_config(config=path)
    assert again.settings.to_dict() == default_settings()
    assert again.settings_sha256 == cfg.settings_sha256
    window = cfg.with_overrides(**{"settings.petref.strategy": "twa-window"})
    _, path = window.write_settings(tmp_path / "logs_window")
    assert load_config(config=path).settings_sha256 == window.settings_sha256


def test_attribute_access_and_lab_decisions():
    cfg = load_config("cynomolgus")
    assert cfg.species.template.registration_res_mm == 0.5
    assert cfg.species.template.registration_res_index == 2
    assert cfg.settings.hmc.enabled is False
    assert cfg.settings.hmc.engine == "ants"
    assert cfg.settings.petref.strategy == "twa"  # the whole-scan reference
    assert cfg.settings.petref.window_min == (0, 5)  # the window of the twa-window option
    assert cfg.settings.t1w_orientation == "header"  # the orientation check is an option
    assert cfg.settings.ct.registration_starts == "translation"  # so are the rotated starts
    assert cfg.species.force_atropos is False
    assert cfg.settings.ct.downsample_to_mm == 1.0
    assert cfg.settings.ct.no_pet_voxel_mm == 1.2  # a typical small-animal PET voxel
    assert cfg.settings.coreg.dof == "rigid"  # affine is an option, never the default


def test_auto_species_has_no_species_yet():
    cfg = load_config("auto")
    assert cfg.species is None and cfg.species_file is None
    assert [f.layer for f in cfg.config_files] == ["settings"]
    with pytest.raises(ConfigError, match="no species chosen yet"):
        _ = cfg.default_atlases
    assert cfg.to_dict()["species"] is None


# ---------------------------------------------------------------------------------------
# Species definitions and autodetection
# ---------------------------------------------------------------------------------------


def test_bundled_species():
    assert available("species") == ["cynomolgus", "rhesus"]
    for name in available("species"):
        cfg = load_config(name)
        assert cfg.species.name == name
        assert cfg.species_file.name == name


def test_unknown_bundled_name_lists_choices():
    with pytest.raises(ConfigError, match="cynomolgus, rhesus"):
        load_config("marmoset")


def test_species_file_is_accepted(tmp_path):
    path = _write_species(tmp_path, lambda d: d.update(name="mycyno"))
    cfg = load_config(path)
    assert cfg.species_name == "mycyno"
    assert cfg.species_file.path == str(path.resolve())
    assert cfg.species_file.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


def test_head_cap_start_keys_default_when_a_species_file_lacks_them(tmp_path):
    """A species file without the T1w search-start keys gets the schema defaults, the
    values the bundled files spell out."""
    def drop(d):
        del d["normalisation"]["brain_extraction"]["initialisation"]

    init = load_config(_write_species(tmp_path, drop)).species.normalisation.brain_extraction
    bundled = load_config("cynomolgus").species.normalisation.brain_extraction
    assert init.initialisation.to_dict() == bundled.initialisation.to_dict()
    assert init.initialisation.start == "head_cap"
    assert [list(v) for v in init.initialisation.retry_offsets_mm] == [
        [0, 25, 0], [0, -25, 0], [0, 0, 25], [0, 0, -25], [0, -50, 20]]  # fmt: skip


def test_autodetect_table_names_bundled_definitions_with_their_latin_name():
    table = json.loads(AUTODETECT_FILE.read_text())["names"]
    assert table == {"Macaca fascicularis": "cynomolgus", "Macaca mulatta": "rhesus"}
    for latin, name in table.items():
        assert name in available("species")
        if " " in latin:  # a binomial: the definition is of that species
            assert load_config(name).species.species_latin == latin
    assert accepted_species_names() == list(table)


@pytest.mark.parametrize("value, expected", [
    ("Macaca fascicularis", "cynomolgus"),
    ("macaca FASCICULARIS", "cynomolgus"),
    ("  Macaca   mulatta ", "rhesus"),
    ("Macaca nemestrina", None),
    ("Macaca", None),
    ("Papio anubis", None),  # no baboon definition yet
    ("n/a", None),
    ("", None),
    (None, None),
])  # fmt: skip
def test_species_for(value, expected):
    assert species_for(value) == expected


def test_a_genus_row_matches_every_species_of_the_genus(monkeypatch):
    from monkeybiz.conf import loader

    monkeypatch.setattr(loader, "species_table",
                        lambda: {"macaca fascicularis": "cynomolgus", "papio": "baboon"})
    assert species_for("Papio anubis") == "baboon"
    assert species_for("papio hamadryas") == "baboon"
    assert species_for("Papio") == "baboon"


def test_species_schema_errors_are_named(tmp_path):
    path = _write_species(tmp_path, lambda d: d["reference_regions"]["cerebellum"].update(x=1))
    with pytest.raises(ConfigError, match=r"reference_regions\.cerebellum"):
        load_config(path)


def test_unknown_key_in_reference_region_fails(tmp_path):
    def edit(d):
        d["reference_regions"]["cerebellum"]["erode_mm"] = 1.0

    path = _write_species(tmp_path, edit)
    with pytest.raises(ConfigError, match="erode_mm"):
        load_config(path)


def test_reference_region_must_name_a_known_atlas(tmp_path):
    def edit(d):
        d["reference_regions"]["cerebellum"]["atlas"] = "NOPE"

    path = _write_species(tmp_path, edit)
    with pytest.raises(ConfigError, match="reference_regions.cerebellum.atlas: 'NOPE'"):
        load_config(path)


def test_semiovale_cerebrum_must_name_a_known_atlas(tmp_path):
    def edit(d):
        # The bundled layers give no cerebrum; a user layer may.
        d["reference_regions"]["semiovale"]["cerebrum"] = {
            "atlas": "atlas-SARM_desc-level1_dseg",
            "indices": [1],
        }

    path = _write_species(tmp_path, edit)
    with pytest.raises(ConfigError, match=r"semiovale\.cerebrum\.atlas: 'atlas-SARM"):
        load_config(path)


def test_lowspillwm_atlases_must_be_known(tmp_path):
    def edit(d):
        d["reference_regions"]["lowspillwm"]["structures"][1]["atlas"] = "NOPE"
        d["reference_regions"]["lowspillwm"]["infratentorial"]["atlas"] = "ALSO"

    path = _write_species(tmp_path, edit)
    with pytest.raises(ConfigError) as err:
        load_config(path)
    assert "lowspillwm.structures[1].atlas: 'NOPE'" in str(err.value)
    assert "lowspillwm.infratentorial.atlas: 'ALSO'" in str(err.value)


def test_lowspillwm_definition(tmp_path):
    region = load_config("cynomolgus").species.reference_regions.lowspillwm
    assert (region.recipe, region.psf_fwhm_mm, region.max_spill_frac) == ("lowspill_wm", 3.0, 0.15)
    assert list(region.infratentorial.indices) == [162, 204, 279]  # SARM1 mes, met, myel

    def edit(d):  # a semiovale key is not a lowspill_wm key
        d["reference_regions"]["lowspillwm"]["erode_mm"] = 1.0

    with pytest.raises(ConfigError, match="erode_mm"):
        load_config(_write_species(tmp_path, edit))


def test_schema_and_cross_field_errors_are_reported_together(tmp_path):
    def edit(d):
        d["head_radius_mm"] = "big"
        d["atlases"][1]["label"] = d["atlases"][0]["label"]

    path = _write_species(tmp_path, edit)
    with pytest.raises(ConfigError) as exc:
        load_config(path)
    msg = str(exc.value)
    assert "$.head_radius_mm: 'big' is not of type 'number'" in msg
    assert "duplicate atlas labels ['CHARM1']" in msg



def test_cavity_regrowth_below_the_opening_fails(tmp_path):
    def edit(d):
        d.setdefault("brain_mask_refinement", {}).update(cavity_opening_mm=8.0,
                                                         cavity_regrowth_mm=6.0)

    path = _write_species(tmp_path, edit)
    with pytest.raises(ConfigError, match=r"cavity_regrowth_mm: 6\.0 is below"):
        load_config(path)
    # without an opening the regrowth is not used
    ok = _write_species(tmp_path, lambda d: d.setdefault("brain_mask_refinement", {}).update(
        cavity_opening_mm=0.0, cavity_regrowth_mm=6.0))
    assert load_config(ok).species.brain_mask_refinement.cavity_regrowth_mm == 6.0

def test_missing_lut_file_fails(tmp_path):
    path = _write_species(
        tmp_path, lambda d: d["atlases"][0].update(lut="luts/NOPE.tsv")
    )
    with pytest.raises(ConfigError, match=r"\$\.atlases\[0\]\.lut: 'luts/NOPE.tsv' not found"):
        load_config(path)


@pytest.mark.parametrize("species", available("species"))
def test_template_names_exist_in_manifest(species):
    """Every template stem in the species YAML names a real, pinned file."""
    manifest = json.loads(MANIFEST.read_text())
    files = {Path(f["path"]).name for f in manifest["files"]}
    sp = load_config(species).species
    tpl = sp.template
    prefix = f"tpl-{tpl.id}"
    assert tpl.revision == "manifest-sha256:" + hashlib.sha256(MANIFEST.read_bytes()).hexdigest()

    def image(stem, res):
        return f"{prefix}_res-{res}_{stem}.nii.gz"

    for stem in (tpl.t1w, tpl.t1w_brain, tpl.brain_mask):
        assert image(stem, tpl.registration_res_index) in files
    for stem in (tpl.brain_mask, tpl.ventricle_mask, tpl.cerebellum_mask, tpl.tissue_priors.dseg):
        assert image(stem, tpl.atlas_res_index) in files
    for atlas in sp.atlases:
        assert resolve_lut(atlas.lut).is_file()
        assert resolve_lut(atlas.lut).parent == DATA_DIR / "luts"
        if atlas.file != "subject_dseg":
            assert image(atlas.file, tpl.atlas_res_index) in files


def test_tissue_lut_matches_atropos_classes():
    lut = (DATA_DIR / "luts" / "tissue.tsv").read_text().splitlines()
    assert lut == ["index\tname\tabbreviation", "1\tGM\tgm", "2\tWM\twm", "3\tCSF\tcsf",
                   "4\tvessels\tvessels"]  # fmt: skip


@pytest.mark.parametrize("species", ["cynomolgus", "rhesus"])
def test_vessels_are_their_own_template_label(species):
    """The NMT v2 vessel class (5) is the vessels label, not part of CSF."""
    priors = load_config(species).species.template.tissue_priors
    assert priors.classes.CSF == (1,) and priors.vessels == (5,)
    assert not set(priors.vessels) & {v for c in priors.classes.values() for v in c}


def test_tissue_priors_vessels_is_required(tmp_path):
    path = _write_species(tmp_path, lambda d: d["template"]["tissue_priors"].pop("vessels"))
    with pytest.raises(ConfigError, match="'vessels' is a required property"):
        load_config(path)


def test_iteration_lists_must_fit_the_pyramid(tmp_path):
    def edit(d):
        d["normalisation"].setdefault("registration", {})["syn_iterations"] = [10, 10]
        d["normalisation"]["brain_extraction"]["affine_iterations"] = [10, 10, 10, 10, 10]

    path = _write_species(tmp_path, edit)
    with pytest.raises(ConfigError) as exc:
        load_config(path)
    msg = str(exc.value)
    assert "registration.syn_iterations: 2 levels" in msg
    assert "brain_extraction: affine_iterations and syn_iterations differ" in msg
    assert "brain_extraction: more levels than shrink_factors" in msg




def test_default_atlases_and_reference_regions_match_yaml():
    cfg = load_config("cynomolgus")
    raw = yaml.safe_load((CONF_DIR / "species" / "cynomolgus.yaml").read_text())
    assert cfg.default_atlases == [a["label"] for a in raw["atlases"] if a["default"]]
    assert cfg.default_atlases == ["CHARM2", "SARM2", "tissue"]
    assert cfg.default_reference_regions == ["cerebellum", "wholegm", "semiovale", "lowspillwm"]
    refs = cfg.species.reference_regions
    assert (refs.cerebellum.atlas, refs.cerebellum.indices) == ("SARM3", (251,))
    assert (refs.wholegm.atlas, refs.wholegm.indices) == ("tissue", (1,))
    assert refs.semiovale.recipe == "semiovale"
    # No NMT v2 atlas labels the cerebral WM: no cerebrum, the superior cut suffices.
    assert "cerebrum" not in refs.semiovale


def test_species_resolve_the_values_they_used_to_spell_out():
    for species in ("cynomolgus", "rhesus"):
        sp = load_config(species).species
        assert sp.normalisation.registration.to_dict() == {
            "rigid_iterations": [1000, 500, 250, 100],
            "affine_iterations": [1000, 500, 250, 100],
            "syn_iterations": [100, 70, 50, 20],
            "linear_gradient_step": 0.1,
            "syn_gradient_step": 0.1,
            "syn_update_variance": 3.0,
            "syn_total_variance": 0.0,
            "mi_bins": 32,
            "mi_sampling_percentage": 1.0,  # dense
            "cc_radius": 4,
            "convergence_threshold": 1.0e-6,
            "convergence_window": 10,
            "winsorize_quantiles": [0.005, 0.995],
        }
        assert sp.ct_morphology.to_dict() == {
            "skull_closing_mm": 2.0,
            "skull_opening_mm": 3.0,  # 2 mm let the orbits in on real CT
            "t1w_mask_dilation_mm": 10.0,  # brain plus skull
            "ct_head_dilation_mm": 10.0,  # head outline inside the mask
            "min_skull_brain_dice": 0.8,  # coregistration QC
            "skull_to_brain_volume_ratio": [0.8, 1.1],  # a swapped CT gave 0.77
        }
        assert sp.template.atlas_res_index == 2  # 0.5 mm labels


def test_fill_defaults_leaves_given_values_and_non_mappings():
    from monkeybiz.conf.loader import fill_defaults

    schema = {"properties": {"a": {"default": 1}, "b": {"default": {}, "properties": {
        "c": {"default": [1, 2]}}}}}  # fmt: skip
    assert fill_defaults(schema, {"a": 5}) == {"a": 5, "b": {"c": [1, 2]}}
    assert fill_defaults(schema, {"b": {"c": [3]}}) == {"a": 1, "b": {"c": [3]}}
    assert fill_defaults(schema, [1]) == [1]
    filled = fill_defaults(schema, {})
    filled["b"]["c"].append(9)  # defaults are copies
    assert schema["properties"]["b"]["properties"]["c"]["default"] == [1, 2]


def test_uses_subject_segmentation_cynomolgus():
    from monkeybiz.workflows.anat.refmasks import uses_subject_segmentation

    cfg = load_config("cynomolgus")
    assert uses_subject_segmentation(cfg, "cerebellum") is False  # SARM3 labels
    assert uses_subject_segmentation(cfg, "wholegm") is True  # tissue atlas
    assert uses_subject_segmentation(cfg, "semiovale") is True  # recipe on WM probability




# ---- the config file's species group ---------------------------------------------


def _species_group(tmp_path, group, **settings):
    return _write_config(tmp_path, {**settings, "species": group}, "species_group.json")


def test_species_group_mappings_merge_and_lists_replace(tmp_path):
    base = load_config("cynomolgus").species
    path = _species_group(tmp_path, {
        "reference_regions": {"semiovale": {"erode_mm": 1.0, "min_volume_mm3": 50},
                              "cerebellum": {"indices": [251, 252]}},
        "brain_volume_ml_range": [40, 90],
    }, hmc={"fwhm_mm": 4.0})  # fmt: skip
    cfg = load_config("cynomolgus", path)
    semiovale = cfg.species.reference_regions.semiovale
    assert (semiovale.erode_mm, semiovale.min_volume_mm3) == (1.0, 50)
    # mapping merge: every other key of the region (and every other region) is kept
    assert semiovale.wm_probability_min == base.reference_regions.semiovale.wm_probability_min
    assert semiovale.recipe == "semiovale" and "wholegm" in cfg.species.reference_regions
    # lists replace, never append
    assert cfg.species.reference_regions.cerebellum.indices == (251, 252)
    assert cfg.species.brain_volume_ml_range == (40, 90)
    assert cfg.settings.hmc.fwhm_mm == 4.0  # the settings of the same file
    assert "species" not in cfg.settings  # the group is not a setting
    assert cfg.settings_sha256 == load_config("cynomolgus", _write_config(
        tmp_path, {"hmc": {"fwhm_mm": 4.0}})).settings_sha256  # fmt: skip


def test_merge_species_adds_keys_and_replaces_non_mappings():
    from monkeybiz.conf import merge_species

    data = {"a": {"b": 1, "c": [1, 2]}, "d": 3}
    touched = merge_species(data, {"a": {"c": [9], "e": {"f": 1}}, "d": {"x": 1}})
    assert data == {"a": {"b": 1, "c": [9], "e": {"f": 1}}, "d": {"x": 1}}
    assert {("a",), ("a", "c"), ("a", "e"), ("d",)} == set(touched)  # an added key: whole


def test_species_group_can_add_a_reference_region(tmp_path):
    region = {"type": "labels", "atlas": "SARM3", "indices": [251], "default": False}
    cfg = load_config("rhesus", _species_group(tmp_path, {"reference_regions": {"cbx": region}}))
    assert cfg.species.reference_regions.cbx.atlas == "SARM3"
    assert "cbx" not in cfg.default_reference_regions


def test_species_group_unknown_key_and_validation_errors_name_the_path(tmp_path):
    path = _species_group(tmp_path, {
        "reference_regions": {"semiovale": {"erode": 1.0, "erode_mm": "wide"}},
        "bogus": 1,
    })  # fmt: skip
    with pytest.raises(ConfigError) as exc:
        load_config("cynomolgus", path)
    msg = str(exc.value)
    assert f"{path}: $.species.bogus: unknown key" in msg
    assert f"{path}: $.species.reference_regions.semiovale.erode: unknown key" in msg
    assert (f"{path}: $.species.reference_regions.semiovale.erode_mm: 'wide' is not of type "
            "'number'") in msg  # fmt: skip
    # a cross-field error the group causes names the species file and the group
    path = _species_group(tmp_path, {"reference_regions": {"cerebellum": {"atlas": "NOPE"}}})
    with pytest.raises(ConfigError, match=r"cynomolgus.yaml \+ .*\(species group\).*'NOPE' is "
                       "not an atlas label"):  # fmt: skip
        load_config("cynomolgus", path)
    with pytest.raises(ConfigError, match=r"\$\.species: \[1\] is not of type 'object'"):
        load_config("cynomolgus", _write_config(tmp_path, {"species": [1]}))


def test_species_group_waits_for_the_species_under_auto(tmp_path):
    path = _species_group(tmp_path, {"reference_regions": {"semiovale": {"erode_mm": 1.0}}})
    cfg = load_config(None, path)
    assert cfg.species is None and cfg.species_file is None
    for name in ("cynomolgus", "rhesus"):
        assert cfg.with_species(name).species.reference_regions.semiovale.erode_mm == 1.0
    # a key one species lacks fails for that species only
    group = {"reference_regions": {"wholegmp50": {"min_probability": 0.6}}}
    cfg = load_config(None, _species_group(tmp_path, group))
    regions = cfg.with_species("cynomolgus").species.reference_regions
    assert regions.wholegmp50.min_probability == 0.6
    with pytest.raises(ConfigError, match="wholegmp50"):
        cfg.with_species("rhesus")


def test_species_group_changes_the_checksum_and_is_written(tmp_path):
    import hashlib

    base = load_config("cynomolgus")
    path = _species_group(tmp_path, {"reference_regions": {"semiovale": {"erode_mm": 1.0}}})
    cfg = load_config("cynomolgus", path)
    assert cfg.species_file.sha256 != base.species_file.sha256  # reuse compares this
    assert cfg.species_file.name == "cynomolgus" and cfg.species_file.path == ""
    assert load_config("cynomolgus", path).species_file.sha256 == cfg.species_file.sha256
    # the same merged definition from a different file has the same checksum
    other = _write_config(tmp_path, {"species": {"reference_regions": {"semiovale": {
        "erode_mm": 1.0}}}, "hmc": {"fwhm_mm": 4.0}}, "other.json")  # fmt: skip
    assert load_config("cynomolgus", other).species_file.sha256 == cfg.species_file.sha256
    written, _ = cfg.write_settings(tmp_path / "logs")
    record = written.species_file
    assert Path(record.path).parent == tmp_path / "logs"
    assert Path(record.path).name == f"species-cynomolgus-{record.sha256[:12]}.json"
    raw = Path(record.path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == record.sha256  # the report's "unchanged" check
    assert json.loads(raw)["reference_regions"]["semiovale"]["erode_mm"] == 1.0
    assert [f.layer for f in written.config_files] == ["species", "config", "settings"]
    # a subject's species chosen after the settings path is known is written at once
    auto, _ = load_config(None, path).write_settings(tmp_path / "logs2")
    sub = auto.with_species("rhesus").species_file
    assert Path(sub.path).name == f"species-rhesus-{sub.sha256[:12]}.json"
    assert hashlib.sha256(Path(sub.path).read_bytes()).hexdigest() == sub.sha256
    # without a group the record stays the bundled file
    plain, _ = base.write_settings(tmp_path / "logs3")
    assert plain.species_file == base.species_file


def test_species_group_and_cli_species_overrides(tmp_path):
    """A --force-atropos override applies on top of the group and is not in the checksum."""
    path = _species_group(tmp_path, {"reference_regions": {"semiovale": {"erode_mm": 1.0}}})
    cfg = load_config("cynomolgus", path)
    forced = cfg.with_overrides(**{"species.force_atropos": True})
    assert forced.species.force_atropos is True
    assert forced.species.reference_regions.semiovale.erode_mm == 1.0
    assert forced.species_file.sha256 == cfg.species_file.sha256
    auto = load_config(None, path).with_overrides(**{"species.force_atropos": True})
    sub = auto.with_species("cynomolgus")
    assert sub.species.force_atropos is True and sub.species_file == cfg.species_file


def test_surrogate_settings_defaults():
    s = load_config().settings.surrogate
    assert (s.bridge, s.transform, s.rank_by) == ("auto", "similarity", "cavity_surface_distance")
    assert s.max_candidates is None
    assert list(s.scale_range) == [0.8, 1.25] and s.max_anisotropy == 1.15


def test_surrogate_settings_validation(tmp_path):
    bad = tmp_path / "c.json"
    bad.write_text('{"surrogate": {"bridge": "mri"}}')
    with pytest.raises(ConfigError, match="surrogate"):
        load_config(config=bad)
    bad.write_text('{"surrogate": {"max_candidates": 0}}')
    with pytest.raises(ConfigError):
        load_config(config=bad)


def test_species_carry_the_head_brain_dice_and_masked_mi_keys():
    for name in ("cynomolgus", "rhesus"):
        bex = load_config(name).species.normalisation.brain_extraction
        assert bex.min_head_brain_dice == 0.75
        assert bex.max_masked_mi == -0.185
        assert list(bex.initialisation.retry_offsets_mm[-1]) == [0, -50, 20]
        assert len(bex.initialisation.retry_offsets_mm) == 5


def test_schema_defaults_and_bounds_for_the_new_keys(tmp_path):
    schema = json.loads((SCHEMA_DIR / "species.schema.json").read_text())
    props = schema["properties"]["normalisation"]["properties"]["brain_extraction"]["properties"]
    assert props["min_head_brain_dice"]["default"] == 0.75
    assert props["min_head_brain_dice"]["exclusiveMinimum"] == 0
    assert props["min_head_brain_dice"]["maximum"] == 1
    assert props["max_masked_mi"]["default"] == -0.185
    path = _write_species(tmp_path, lambda d: d["normalisation"]["brain_extraction"].update(
        min_head_brain_dice=1.5))
    with pytest.raises(ConfigError, match="min_head_brain_dice"):
        load_config(path)
