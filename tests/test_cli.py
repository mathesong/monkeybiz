"""Tests for the command line (``monkeybiz/cli``) and the run config (``monkeybiz/config.py``)."""

import hashlib
import json
import multiprocessing
import os
import shlex
import shutil
from pathlib import Path

import pytest
import toml

from monkeybiz import config
from monkeybiz.cli.parser import parse_args, surrogate_selection
from monkeybiz.cli.run import main

REPO = Path(__file__).resolve().parent.parent
EXAMPLE = REPO / "examples" / "settings_example.json"


def _needs_template():
    """Skip when the pinned NMT31Sym template is not in the TemplateFlow home."""
    from monkeybiz.conf import load_config
    from monkeybiz.utils.templates import template_path

    cfg = load_config("cynomolgus")
    tpl = cfg.species.template
    try:
        template_path(cfg, tpl.t1w, tpl.registration_res_index)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


def _help(capsys, monkeypatch, *extra) -> str:
    monkeypatch.setenv("COLUMNS", "200")
    with pytest.raises(SystemExit) as exc:
        main([*extra, "--help"])
    assert exc.value.code == 0
    return capsys.readouterr().out


def _option_block(help_text: str, option: str) -> str:
    """The help paragraph of ``option`` (up to the next option line)."""
    lines = help_text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.lstrip().startswith(option))
    block = [lines[start]]
    for ln in lines[start + 1 :]:
        if ln.lstrip().startswith("-") or not ln.strip():
            break
        block.append(ln)
    return " ".join(" ".join(block).split())


def test_dry_run_on_synthetic(synthetic_bids, tmp_path, capsys):
    out_dir, work_dir = tmp_path / "out", tmp_path / "work"
    code = main(
        [str(synthetic_bids), str(out_dir), "participant", "-w", str(work_dir), "--dry-run"]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "sub-01" in out
    assert "sub-01_ses-01_trc-18FSYNTH_pet.nii.gz" in out
    assert "sub-01_ses-01_T1w.nii.gz" in out
    assert "sub-01_ses-01_ct.nii.gz" in out
    assert "sha256:" in out
    assert "1 session(s) to process, 0 skipped" in out
    assert not out_dir.exists() and not work_dir.exists()


def test_help_lists_hmc_default_off(capsys, monkeypatch):
    text = _help(capsys, monkeypatch)
    block = _option_block(text, "--hmc ")
    assert "(default: False)" in block
    assert "PETPrep's flag" in _option_block(text, "--hmc-off")  # visible, PETPrep's name
    assert "--no-hmc " not in text and "--no-hmc," not in text
    assert "(default: twa)" in _option_block(text, "--petref")
    assert "(default: 0 5)" in _option_block(text, "--twa-window START END")
    assert "(default: False)" in _option_block(text, "--force-atropos")
    assert "(default: 3.5)" in _option_block(text, "--hmc-fwhm HMC_FWHM")
    # --species auto (the default): each participant's species decides
    assert "(default: auto)" in _option_block(text, "--species {")
    assert ("(default: each participant's species' defaults: CHARM2 SARM2 tissue for every "
            "bundled species)") in _option_block(text, "--seg ATLAS")  # fmt: skip
    assert "wholegmp50" in _option_block(text, "--ref-mask-name")  # any bundled species'
    forced = _help(capsys, monkeypatch, "--species", "cynomolgus")
    assert "(default: CHARM2 SARM2 tissue)" in _option_block(forced, "--seg ATLAS")
    rhesus = _help(capsys, monkeypatch, "--species", "rhesus")
    assert "wholegmp50" not in _option_block(rhesus, "--ref-mask-name")
    for title in (
        "Options for filtering BIDS queries",
        "Options to handle performance",
        "Options for performing only a subset of the workflow",
        "Workflow configuration",
        "Options for head motion correction",
        "Segmentation options",
        "Options for reference mask generation",
        "Other options",
    ):
        assert f"{title}:" in text


def test_help_defaults_follow_the_config_file(capsys, monkeypatch, tmp_path):
    path = tmp_path / "custom.json"
    path.write_text(json.dumps({"hmc": {"fwhm_mm": 5.25, "enabled": True}}))
    text = _help(capsys, monkeypatch, "--config", str(path))
    assert "(default: 5.25)" in _option_block(text, "--hmc-fwhm HMC_FWHM")
    assert "(default: True)" in _option_block(text, "--hmc ")


def test_config_file_and_flag_precedence(synthetic_bids, tmp_path):
    """CLI flag > --config file > built-in default; a flag equal to the file's value is
    no override."""
    path = tmp_path / "study.json"
    path.write_text(json.dumps({"hmc": {"fwhm_mm": 4.5, "start_time_s": 60},
                                "late_frames": {"max_roughness": 0.2}}))  # fmt: skip
    base = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path),
            "--config", str(path)]  # fmt: skip
    parse_args(base)
    cfg = config.monkeybiz.layers
    assert (cfg.settings.hmc.fwhm_mm, cfg.settings.hmc.start_time_s) == (4.5, 60)
    assert cfg.settings.late_frames.max_roughness == 0.2  # no flag: reached through the file
    assert cfg.settings.hmc.threshold_frac == 0.2  # the default
    assert config.monkeybiz.overrides == {}
    assert config.monkeybiz.config_file == path.absolute()
    assert cfg.config_file.path == str(path.resolve())
    assert config.workflow.hmc_fwhm == 4.5  # the flag default shown is the file's
    parse_args([*base, "--hmc-fwhm", "5", "--hmc-start-time", "60"])
    cfg = config.monkeybiz.layers
    assert (cfg.settings.hmc.fwhm_mm, cfg.settings.hmc.start_time_s) == (5.0, 60)
    assert config.monkeybiz.overrides == {"settings.hmc.fwhm_mm": 5.0}


def test_invalid_config_file_is_a_usage_error(synthetic_bids, tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"hmc": {"fwhm_mm": "wide"}, "scanner": {}}))
    base = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path)]
    with pytest.raises(SystemExit) as exc:
        parse_args([*base, "--config", str(path)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "$.hmc.fwhm_mm: 'wide' is not of type 'number'" in err
    assert "'scanner' was unexpected" in err
    with pytest.raises(SystemExit):
        parse_args([*base, "--config", str(tmp_path / "missing.json")])
    assert "config file not found" in capsys.readouterr().err


def test_species_flags(synthetic_bids, tmp_path, capsys):
    from monkeybiz.conf.loader import CONF_DIR

    base = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path)]
    parse_args(base)
    assert config.monkeybiz.species == "auto" and config.monkeybiz.layers.species is None
    assert config.workflow.seg is None and config.workflow.ref_mask_name is None
    parse_args([*base, "--species", "rhesus"])
    assert config.monkeybiz.layers.species_name == "rhesus"
    custom = tmp_path / "mine.yaml"
    custom.write_text((CONF_DIR / "species" / "cynomolgus.yaml").read_text()
                      .replace("name: cynomolgus", "name: mycyno"))  # fmt: skip
    parse_args([*base, "--species-file", str(custom)])
    assert config.monkeybiz.layers.species_name == "mycyno"
    assert config.monkeybiz.species == str(custom.absolute())
    with pytest.raises(SystemExit):
        parse_args([*base, "--species", "rhesus", "--species-file", str(custom)])
    assert "contradict" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        parse_args([*base, "--species", "marmoset"])


def test_seg_value_missing_from_a_subjects_species_is_an_error(synthetic_bids, tmp_path):
    """--ref-mask-name wholegmp50 exists for cynomolgus only: under --species auto a
    rhesus subject makes it an error before anything is written."""
    from monkeybiz.cli.run import check_selection
    from monkeybiz.conf import load_config

    base = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path)]
    parse_args([*base, "--ref-mask-name", "wholegmp50"])
    run = load_config()
    check_selection({"01": run.with_species("cynomolgus")})
    with pytest.raises(ValueError, match=r"sub-02 \(rhesus\): --ref-mask-name wholegmp50 is "
                                         "not defined for this species"):  # fmt: skip
        check_selection({"01": run.with_species("cynomolgus"), "02": run.with_species("rhesus")})


def test_hmc_flags(synthetic_bids, tmp_path):
    base = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path)]
    parse_args(base)
    assert config.workflow.hmc_off is True
    assert config.monkeybiz.overrides == {}
    parse_args([*base, "--hmc"])
    assert config.workflow.hmc_off is False
    assert config.monkeybiz.layers.settings.hmc.enabled is True
    assert config.monkeybiz.overrides == {"settings.hmc.enabled": True}
    parse_args([*base, "--hmc", "--hmc-off"])
    assert config.workflow.hmc_off is True
    assert config.monkeybiz.overrides == {}
    parse_args([*base, "--hmc-off"])
    assert config.workflow.hmc_off is True
    with pytest.raises(SystemExit):
        parse_args([*base, "--no-hmc"])
    default_engine = config.monkeybiz.layers.settings.hmc.engine
    other = {"freesurfer": "ants", "ants": "freesurfer"}[default_engine]
    parse_args([*base, "--hmc", "--hmc-engine", other])
    assert config.workflow.hmc_engine == other
    assert config.monkeybiz.layers.settings.hmc.engine == other
    assert config.monkeybiz.overrides == {
        "settings.hmc.enabled": True,
        "settings.hmc.engine": other,
    }
    with pytest.raises(SystemExit):
        parse_args([*base, "--hmc-engine", "fsl"])


def test_freesurfer_engine_needs_its_tools(synthetic_bids, tmp_path, monkeypatch, capsys):
    """--hmc with the FreeSurfer engine stops at once when FreeSurfer or FSL is missing."""
    base = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path)]
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(SystemExit, match="2"):
        parse_args([*base, "--hmc", "--hmc-engine", "freesurfer"])
    assert "mri_convert, mri_robust_template, fslmaths not on PATH" in capsys.readouterr().err
    parse_args([*base, "--hmc", "--hmc-engine", "ants"])
    parse_args([*base, "--hmc-engine", "freesurfer"])  # HMC off: nothing is called


def test_freesurfer_engine_needs_a_licence(synthetic_bids, tmp_path, monkeypatch, capsys):
    """The tools alone are not enough: without a licence the run stops at once, naming the
    places searched; a licence from --fs-license-file or $FREESURFER_HOME lets it run."""
    base = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path)]
    bin_dir, home = tmp_path / "bin", tmp_path / "fs"
    bin_dir.mkdir()
    home.mkdir()
    for tool in ("mri_convert", "mri_robust_template", "fslmaths"):
        (bin_dir / tool).write_text("#!/bin/sh\n")
        (bin_dir / tool).chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.delenv("FS_LICENSE", raising=False)
    monkeypatch.setenv("FREESURFER_HOME", str(home))
    with pytest.raises(SystemExit, match="2"):
        parse_args([*base, "--hmc", "--hmc-engine", "freesurfer"])
    err = " ".join(capsys.readouterr().err.split())
    assert (f"no FreeSurfer licence found (tried: --fs-license-file not given; "
            f"$FS_LICENSE not set; {home / 'license.txt'} (not a file); "
            f"{home / '.license'} (not a file))") in err
    assert "PATH" not in err.split("licence:", 1)[1]  # the tools are there
    assert err.rstrip().endswith("or use --hmc-engine ants, which needs neither.")
    lic = tmp_path / "license.txt"
    lic.write_text("key\n")
    parse_args([*base, "--hmc", "--hmc-engine", "freesurfer", "--fs-license-file", str(lic)])
    assert config.monkeybiz.layers.settings.hmc.engine == "freesurfer"
    (home / ".license").write_text("key\n")
    parse_args([*base, "--hmc", "--hmc-engine", "freesurfer"])


def _drop_none(d):
    """The settings JSON without its null values, as the TOML snapshot holds it."""
    return {k: _drop_none(v) if isinstance(v, dict) else v for k, v in d.items() if v is not None}


def test_twa_window_flag(synthetic_bids, tmp_path):
    base = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path)]
    parse_args(base)
    assert config.workflow.petref == "twa"  # the default: the whole-scan average
    assert config.monkeybiz.layers.settings.petref.strategy == "twa"
    assert config.monkeybiz.layers.settings.petref.window_min == (0, 5)
    assert config.workflow.petref_specified is False
    parse_args([*base, "--petref", "twa-window", "--petref", "twa"])
    assert config.monkeybiz.overrides == {}
    parse_args([*base, "--petref", "twa-window"])
    assert config.monkeybiz.overrides == {"settings.petref.strategy": "twa-window"}
    # --twa-window overrides the window and implies --petref twa-window.
    parse_args([*base, "--twa-window", "0", "10"])
    assert config.monkeybiz.overrides == {"settings.petref.strategy": "twa-window",
                                          "settings.petref.window_min": [0.0, 10.0]}
    assert config.monkeybiz.layers.settings.petref.window_min == (0.0, 10.0)
    assert config.monkeybiz.layers.settings.petref.strategy == "twa-window"
    assert config.workflow.twa_window == [0.0, 10.0]
    assert config.workflow.petref_specified is True
    parse_args([*base, "--twa-window", "0", "5"])  # the default window, still implied
    assert config.monkeybiz.overrides == {"settings.petref.strategy": "twa-window"}
    for bad in (["--twa-window", "5", "2"], ["--petref", "twa", "--twa-window", "0", "5"]):
        with pytest.raises(SystemExit):
            parse_args([*base, *bad])


def test_abbreviated_flags_are_rejected(synthetic_bids, tmp_path, capsys):
    """``allow_abbrev=False``: a prefix such as --no-hm or --twa is not taken for a
    longer flag (--no-ct-init, --twa-window), which would bypass the --twa-window
    implication of --petref twa-window."""
    base = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path)]
    for bad in (["--no-hm"], ["--twa", "0", "10"], ["--hmc-eng", "ants"], ["--coreg", "affine"]):
        with pytest.raises(SystemExit):
            parse_args([*base, *bad])
        assert "unrecognized arguments" in capsys.readouterr().err
    parse_args([*base, "--twa-window", "0", "10"])  # the full flag still works
    assert config.workflow.petref == "twa-window"


def test_coreg_dof_flag(synthetic_bids, tmp_path):
    base = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path)]
    parse_args(base)
    assert config.workflow.coreg_dof == "rigid"
    assert config.monkeybiz.layers.settings.coreg.dof == "rigid"
    parse_args([*base, "--coreg-dof", "affine"])
    assert config.workflow.coreg_dof == "affine"
    assert config.monkeybiz.layers.settings.coreg.dof == "affine"
    assert config.monkeybiz.overrides == {"settings.coreg.dof": "affine"}
    with pytest.raises(SystemExit):
        parse_args([*base, "--coreg-dof", "syn"])


def test_force_atropos_flag(synthetic_bids, tmp_path):
    base = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path),
            "--species", "cynomolgus"]  # fmt: skip
    parse_args(base)
    assert config.workflow.force_atropos is False
    assert config.monkeybiz.layers.species.force_atropos is False
    parse_args([*base, "--force-atropos"])
    assert config.workflow.force_atropos is True
    assert config.monkeybiz.layers.species.force_atropos is True
    assert config.monkeybiz.overrides == {"species.force_atropos": True}
    # --species auto: recorded, applied to each subject's species
    parse_args([*base[:-2], "--force-atropos"])
    assert config.monkeybiz.overrides == {"species.force_atropos": True}
    assert config.monkeybiz.layers.with_species("rhesus").species.force_atropos is True
    with pytest.raises(SystemExit):
        parse_args([*base, "--force-atropos", "--no-atropos"])
    with pytest.raises(SystemExit):
        parse_args([*base, "--gm-fraction-range", "0.3", "0.8"])  # not a flag


def test_repeatable_seg_and_ref_mask_replace_defaults(synthetic_bids, tmp_path):
    base = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path),
            "--species", "cynomolgus"]  # fmt: skip
    parse_args(base)
    assert config.workflow.seg == ["CHARM2", "SARM2", "tissue"]
    parse_args([*base, "--seg", "CHARM3", "--seg", "SARM3", "--ref-mask-name", "cerebellum"])
    assert config.workflow.seg == ["CHARM3", "SARM3"]
    assert config.workflow.ref_mask_name == ["cerebellum"]
    with pytest.raises(SystemExit):
        parse_args([*base, "--seg", "NotAnAtlas"])


def test_anat_derivatives_force_flag(synthetic_bids, tmp_path):
    base = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path)]
    parse_args(base)
    assert config.execution.anat_derivatives_force is False
    parse_args([*base, "--anat-derivatives-force"])
    assert config.execution.anat_derivatives_force is True


def test_output_dir_equal_to_bids_dir_is_rejected(synthetic_bids, tmp_path):
    with pytest.raises(SystemExit) as exc:
        parse_args([str(synthetic_bids), str(synthetic_bids), "participant"])
    assert exc.value.code == 2


def test_hmc_fwhm_override_reaches_dumped_config(synthetic_bids, tmp_path):
    out_dir, work_dir = tmp_path / "out", tmp_path / "work"
    _needs_template()
    argv = [str(synthetic_bids), str(out_dir), "participant", "-w", str(work_dir)]
    code = main([*argv, "--hmc-fwhm", "4", "--boilerplate-only"])
    assert code == 0
    (config_file,) = work_dir.glob("*/config.toml")
    assert config_file.parent.name == config.execution.run_uuid
    dumped = toml.loads(config_file.read_text())
    assert dumped["monkeybiz"]["overrides"] == {"settings.hmc.fwhm_mm": 4.0}
    assert dumped["monkeybiz"]["layers"]["settings"]["hmc"]["fwhm_mm"] == 4.0
    assert "species" not in dumped["monkeybiz"]["layers"]  # --species auto: per subject
    assert dumped["workflow"]["hmc_fwhm"] == 4.0
    assert dumped["workflow"]["hmc_off"] is True
    assert dumped["execution"]["processing_groups"] == ["sub-01_ses-01"]
    # The exact command line and the external tool versions are recorded.
    assert dumped["execution"]["cmdline"] == shlex.join(
        ["monkeybiz", *argv, "--hmc-fwhm", "4", "--boilerplate-only"]
    )
    if shutil.which("antsRegistration"):
        assert dumped["environment"]["ants_version"]
    # Settings filled from schema defaults are in the snapshot, resolved.
    settings = dumped["monkeybiz"]["layers"]["settings"]
    assert settings["coreg"]["iterations"] == [1000, 500, 250]
    assert settings["ct"]["header_tolerance_deg"] == 2.0
    (record,) = dumped["monkeybiz"]["config_files"]
    assert record["layer"] == "settings"
    # The effective settings are written to logs/ under their checksum.
    written = Path(record["path"])
    assert written.parent == out_dir / "logs"
    assert written.name == f"settings-{record['sha256'][:12]}.json"
    assert hashlib.sha256(written.read_bytes()).hexdigest() == record["sha256"]
    # The TOML snapshot omits null values (a null setting means "unset"), the file keeps them.
    assert _drop_none(json.loads(written.read_text())) == settings
    # The subject snapshot names the subject's species and what it resolved.
    (sub_toml,) = (out_dir / "sub-01" / "log").glob("*/monkeybiz.toml")
    sub = toml.loads(sub_toml.read_text())
    assert sub["monkeybiz"]["species"] == "cynomolgus"
    assert sub["monkeybiz"]["layers"]["species"]["species_latin"] == "Macaca fascicularis"
    assert [f["layer"] for f in sub["monkeybiz"]["config_files"]] == ["species", "settings"]
    assert sub["monkeybiz"]["config_files"][0]["name"] == "cynomolgus"
    assert sub["workflow"]["seg"] == ["CHARM2", "SARM2", "tissue"]
    assert "seg" not in dumped["workflow"]  # the run's: each subject's species decides
    desc = json.loads((out_dir / "dataset_description.json").read_text())
    assert desc["GeneratedBy"][0]["Name"] == "monkeybiz"
    assert desc["Species"] == "Macaca fascicularis"
    assert desc["AnatomicalSources"]["sub-01"]["Species"] == "Macaca fascicularis"
    assert [f["layer"] for f in desc["ConfigFiles"]] == ["species", "settings"]
    tools = {g["Name"]: g["Version"] for g in desc["GeneratedBy"][1:]}
    assert tools["PETPrep"] == config.environment.petprep_version
    if config.environment.ants_version:
        assert tools["ANTs"] == config.environment.ants_version
    assert desc["ConfigOverrides"] == {"settings.hmc.fwhm_mm": 4.0}
    assert (out_dir / "logs").is_dir()
    citation = (out_dir / "logs" / "CITATION.md").read_text()
    assert "monkeybiz" in citation
    assert "@article{nmt2," in (out_dir / "logs" / "CITATION.bib").read_text()
    # No confounds paragraph in the methods (PETPrep's describes CompCor)
    assert "CompCor" not in citation and "confounding time-series" not in citation
    assert "time-activity curve" in citation.lower() or "TAC" in citation

    # The snapshot loads back into the config module.
    config.reset()
    config.load(config_file, init=("monkeybiz",))
    assert config.workflow.hmc_fwhm == 4.0
    assert config.monkeybiz.layers.settings.hmc.fwhm_mm == 4.0
    assert config.execution.work_dir == work_dir


# Every petprep.config field populate_petprep_config() sets.
_PETPREP_FIELDS = {
    "execution": ("layout", "dataset_links", "petprep_dir", "work_dir"),
    "workflow": (
        "hmc_off",
        "hmc_fwhm",
        "hmc_start_time",
        "hmc_init_frame",
        "hmc_fix_frame",
        "hmc_memory_policy",
        "petref",
        "petref_specified",
    ),
}


@pytest.fixture
def petprep_config(monkeypatch):
    """``petprep.config``, with the fields we set and the start method restored after."""
    start_method = multiprocessing.get_start_method(allow_none=True)
    try:
        from petprep import config as pcfg  # sets the start method to 'forkserver'

        for section, names in _PETPREP_FIELDS.items():
            for name in names:
                obj = getattr(pcfg, section)
                monkeypatch.setattr(obj, name, getattr(obj, name))
        yield pcfg
    finally:
        multiprocessing.set_start_method(start_method, force=True)


def test_populate_petprep_config(synthetic_bids, tmp_path, petprep_config):
    parse_args(
        [
            str(synthetic_bids),
            str(tmp_path / "out"),
            "participant",
            "-w",
            str(tmp_path / "work"),
            "--hmc",
            "--hmc-fwhm",
            "4",
            "--petref",
            "twa",
        ]
    )
    config.from_dict({}, init=("execution", "monkeybiz"))
    config.populate_petprep_config()
    pcfg = petprep_config

    assert pcfg.execution.layout is config.execution.layout
    assert pcfg.execution.petprep_dir == tmp_path / "out"
    assert pcfg.execution.work_dir == tmp_path / "work"
    assert pcfg.execution.dataset_links["raw"] == synthetic_bids
    assert pcfg.workflow.hmc_off is False
    assert pcfg.workflow.hmc_fwhm == 4.0
    assert pcfg.workflow.petref == "twa"
    assert pcfg.workflow.petref_specified is True


def test_all_sessions_skipped_exits_zero(synthetic_bids, tmp_path, caplog):
    bids = shutil.copytree(synthetic_bids, tmp_path / "bids")
    shutil.rmtree(bids / "sub-01/ses-01/anat")
    out_dir, work_dir = tmp_path / "out", tmp_path / "work"
    code = main([str(bids), str(out_dir), "participant", "-w", str(work_dir)])
    assert code == 0
    out = caplog.text  # logs reach pytest via the root logger
    assert "Nothing to process" in out
    assert "sub-01_ses-01: no T1w for subject" in out
    assert not out_dir.exists() and not work_dir.exists()  # nothing runs, nothing written


def test_unmatched_session_label_warns_and_exits_zero(synthetic_bids, tmp_path, caplog):
    argv = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path)]
    code = main([*argv, "--session-label", "ses-99"])
    assert code == 0
    out = caplog.text  # logs reach pytest via the root logger
    assert "no sessions match --session-label 99" in out
    assert "Nothing to process: no session matches the selection." in out


def test_random_seed_lands_in_dumped_config(synthetic_bids, tmp_path, caplog):
    _needs_template()
    work_dir = tmp_path / "work"
    argv = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w", str(work_dir)]
    assert main([*argv, "--random-seed", "1234", "--boilerplate-only"]) == 0
    (config_file,) = work_dir.glob("*/config.toml")
    seeds = toml.loads(config_file.read_text())["seeds"]
    assert seeds["master"] == 1234
    # ANTs reads its seed from the environment, which Nipype's workers inherit.
    assert os.environ["ANTS_RANDOM_SEED"] == str(seeds["ants"])
    out = caplog.text  # logs reach pytest via the root logger
    assert "Configuration: species cynomolgus" in out and "cynomolgus.yaml" in out
    assert "Effective settings written to" in out


def test_no_switch_help_has_no_true_default(capsys, monkeypatch):
    text = _help(capsys, monkeypatch)
    for option in ("--no-ct-init", "--no-atropos"):
        block = _option_block(text, option)
        assert "(default: True)" not in block
        assert "By default" in block


def _plan_text(out: str) -> str:
    """A dry run's text without its --config line (the only line a config file adds)."""
    return "\n".join(ln for ln in out.splitlines() if not ln.startswith("  config "))


def _settings_line(out: str) -> str:
    (line,) = [ln for ln in out.splitlines() if ln.startswith("  settings ")]
    return line


def test_dry_run_with_the_example_config_is_the_default_plan(synthetic_bids, tmp_path, capsys):
    """The example spells out the defaults but for the early-window PET reference and the
    contrast minimum that goes with it: the same plan, and the settings of --petref
    twa-window with that minimum."""
    argv = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w",
            str(tmp_path / "work"), "--dry-run"]  # fmt: skip
    assert main(argv) == 0
    default = capsys.readouterr().out
    assert main([*argv, "--config", str(EXAMPLE)]) == 0
    example = capsys.readouterr().out
    minimum = tmp_path / "minimum.json"
    minimum.write_text(json.dumps({"coreg_contrast_min": 1.5}))
    assert main([*argv, "--petref", "twa-window", "--config", str(minimum)]) == 0
    window = capsys.readouterr().out
    assert f"  config    {EXAMPLE.resolve()}" in example
    assert "  config " not in default
    plan = [ln for ln in _plan_text(example).splitlines() if not ln.startswith("  settings ")]
    assert plan == [ln for ln in _plan_text(default).splitlines()
                    if not ln.startswith("  settings ")]  # fmt: skip
    assert _settings_line(example) != _settings_line(default)
    assert _settings_line(example) == _settings_line(window)  # the same settings checksum
    assert "species   auto" in default and "species   cynomolgus:" in default
    assert "Atlases: cynomolgus: CHARM2, SARM2, tissue" in default


def test_unknown_species_is_skipped_and_the_run_exits_zero(synthetic_bids, tmp_path, capsys):
    """--species auto with a participant of unknown species: the dry run shows the
    skip with its reason, and a real run writes nothing and exits 0; --species forces."""
    bids = Path(shutil.copytree(synthetic_bids, tmp_path / "bids"))
    tsv = bids / "participants.tsv"
    tsv.write_text(tsv.read_text().replace("macaca fascicularis", "Callithrix jacchus"))
    out_dir = tmp_path / "out"
    argv = [str(bids), str(out_dir), "participant", "-w", str(tmp_path / "work")]
    assert main([*argv, "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert "skip: species 'Callithrix jacchus' in participants.tsv is not a known species" in text
    assert "0 session(s) to process, 1 skipped" in text
    assert main(argv) == 0
    assert not out_dir.exists()
    assert main([*argv, "--dry-run", "--species", "cynomolgus"]) == 0
    forced = capsys.readouterr().out
    assert "1 session(s) to process, 0 skipped" in forced
    assert "species cynomolgus (--species cynomolgus)" in forced


def _boom():
    raise RuntimeError("synthetic failure")


def test_crash_exits_nonzero_and_prints_crash_files(synthetic_bids, tmp_path, capsys, monkeypatch):
    """PETPrep-style crash handling: text crash file per subject, non-zero exit, paths shown."""
    from pathlib import Path

    from nipype.interfaces import utility as niu
    from nipype.pipeline import engine as pe

    def failing_wf(cfg, plan):
        wf = pe.Workflow(name="fake_wf", base_dir=str(config.execution.work_dir))
        crash_dir = Path(config.execution.monkeybiz_dir) / "sub-01" / "log"
        wf.config["execution"]["crashdump_dir"] = str(crash_dir / config.execution.run_uuid)
        node = pe.Node(niu.Function(function=_boom, output_names=["out"]), name="boom")
        node.config = dict(wf.config)
        wf.add_nodes([node])
        return wf

    monkeypatch.setattr("monkeybiz.workflows.base.init_monkeybiz_wf", failing_wf)
    out_dir = tmp_path / "out"
    argv = [str(synthetic_bids), str(out_dir), "participant", "-w", str(tmp_path / "work")]
    assert main([*argv, "--nprocs", "1"]) == 1
    err = capsys.readouterr().err
    (crash,) = out_dir.glob("sub-01/log/*/crash-*.txt")
    assert f"Crash file: {crash}" in err
    assert "synthetic failure" in crash.read_text()


# ---------------------------------------------------------------------------------------
# Session logs: qc.json, crash files per session, partial only when unfinished
# ---------------------------------------------------------------------------------------


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return str(path)


def test_session_log_merges_stage_qc(tmp_path):
    from monkeybiz.workflows.base import copy_stage_qc, write_session_log

    run_dir = tmp_path / "sub-01" / "log" / "uuid"
    qc_dir = run_dir / "qc"
    anat = [
        _write_json(tmp_path / "w" / "brain_volume_qc.json", {"brain_volume_ml": 61.0}),
        _write_json(tmp_path / "w" / "jacobian_qc.json", {"jacobian_min": 0.4}),
        _write_json(tmp_path / "w" / "segmentation_qc.json", {"segmentation_method": "atropos"}),
    ]
    copy_stage_qc(anat, str(qc_dir / "anat_wf.anat_preproc_wf.json"))
    ct = _write_json(tmp_path / "w" / "ct_qc.json", {"mode_used": "identity"})
    copy_stage_qc(ct, str(qc_dir / "pet_ses_A_wf.ct_coreg_wf.json"))
    copy_stage_qc(ct, str(qc_dir / "pet_ses_B_wf.ct_coreg_wf.json"))  # another session

    out = write_session_log(
        [], str(tmp_path / "sub-01/ses-A/log/warnings.json"), str(run_dir / "warnings"),
        ["anat_wf", "pet_ses_A_wf"],
    )  # fmt: skip
    qc = json.loads((tmp_path / "sub-01/ses-A/log/qc.json").read_text())
    assert list(qc) == ["anat_wf.anat_preproc_wf", "pet_ses_A_wf.ct_coreg_wf"]
    assert qc["anat_wf.anat_preproc_wf"] == {
        "brain_volume": {"brain_volume_ml": 61.0},
        "jacobian": {"jacobian_min": 0.4},
        "segmentation": {"segmentation_method": "atropos"},
    }
    assert qc["pet_ses_A_wf.ct_coreg_wf"] == {"mode_used": "identity"}
    assert json.loads(open(out).read())["partial"] is False


def test_session_log_inputs_stage_holds_the_t1w_age(tmp_path):
    """The T1w age at PET is the ``inputs`` stage of qc.json, first."""
    from datetime import datetime

    from monkeybiz.conf import load_config
    from monkeybiz.utils.bids import PetRun, SubjectData
    from monkeybiz.workflows.base import t1w_age_check, t1w_age_metadata, write_session_log

    cfg = load_config("cynomolgus")
    t1w, pet = tmp_path / "sub-01_T1w.nii.gz", tmp_path / "sub-01_trc-X_pet.nii.gz"
    data = SubjectData("01", pet=[PetRun(pet, {}, None, {})], t1w=t1w,
                       acq_times={t1w: datetime(2016, 5, 21, 9, 18, 38),
                                  pet: datetime(2025, 6, 16, 11, 57, 52)})  # fmt: skip
    qc, messages = t1w_age_check(cfg, data, t1w)
    assert qc["T1wAgeAtPetYears"] == pytest.approx(9.071, abs=1e-3)
    assert qc["pet"][pet.name] == {"acq_time": "2025-06-16T11:57:52",
                                   "T1wAgeAtPetYears": pytest.approx(9.071, abs=1e-3)}
    assert qc["t1w_acq_time"] == "2016-05-21T09:18:38" and qc["t1w_max_age_years"] == 5.0
    (warning,) = messages
    assert warning["stage"] == "t1w_age"
    assert "9.1 years older" in warning["message"]
    # The affine option is experimental, so the warning does not suggest it
    assert "--coreg-dof affine" not in warning["message"]
    entry = type("Entry", (), {"data": data})()
    assert t1w_age_metadata([entry], t1w) == {
        "T1wAcquisitionTime": "2016-05-21T09:18:38",
        "T1wAgeAtPetYears": {pet.name: pytest.approx(9.071, abs=1e-3)},
    }
    # within the limit: no warning; unknown: a note, not a warning
    data.acq_times[t1w] = datetime(2023, 1, 1)
    assert t1w_age_check(cfg, data, t1w)[1] == []
    data.acq_times[t1w] = None
    qc, messages = t1w_age_check(cfg, data, t1w)
    assert qc["T1wAgeAtPetYears"] is None
    assert [m["stage"] for m in messages] == ["inputs"]

    out = write_session_log([], str(tmp_path / "ses-A/log/warnings.json"),
                            str(tmp_path / "run/warnings"), ["anat_wf"],
                            inputs_qc={"T1wAgeAtPetYears": 9.07})  # fmt: skip
    qc_json = json.loads((Path(out).parent / "qc.json").read_text())
    assert list(qc_json) == ["inputs"] and qc_json["inputs"]["T1wAgeAtPetYears"] == 9.07


def test_partial_logs_per_session(tmp_path):
    """A crash marks only its own session partial and is listed only there."""
    from datetime import datetime

    from nipype.interfaces import utility as niu
    from nipype.pipeline import engine as pe

    from monkeybiz.cli.run import session_crashes, write_partial_logs
    from monkeybiz.workflows.base import write_session_log

    top = pe.Workflow(name="monkeybiz_0_1_wf", base_dir=str(tmp_path / "work"))
    subject = pe.Workflow(name="sub_01_wf")
    out_dir = tmp_path / "out"
    for ses in ("A", "B"):
        log = pe.Node(
            niu.Function(function=write_session_log, input_names=[
                "notes", "out_file", "warnings_dir", "stage_roots", "ready"],
                output_names=["out"]),
            name=f"log_{ses}",
        )  # fmt: skip
        log.inputs.notes = []
        log.inputs.out_file = str(out_dir / f"sub-01/ses-{ses}/log/warnings.json")
        log.inputs.warnings_dir = str(out_dir / "sub-01/log/uuid/warnings")
        log.inputs.stage_roots = ["anat_wf", f"pet_ses_{ses}_wf"]
        subject.add_nodes([log])
    top.add_nodes([subject])

    start = datetime.now().astimezone()
    crash_dir = out_dir / "sub-01/log/uuid"
    crash_dir.mkdir(parents=True)
    crash_b = crash_dir / "crash-1-u-squeeze_ct-x.txt"
    crash_b.write_text("Node: monkeybiz_0_1_wf.sub_01_wf.pet_ses_B_wf.ct_coreg_wf.squeeze_ct\n")
    other = tmp_path / "crash-2-u-n-y.txt"
    other.write_text("Node: monkeybiz_0_1_wf.sub_02_wf.anat_wf.x.y\n")
    assert session_crashes([crash_b, other], "sub_01_wf", ["anat_wf", "pet_ses_B_wf"]) == [
        crash_b
    ]
    assert session_crashes([crash_b], "sub_01_wf", ["anat_wf", "pet_ses_A_wf"]) == []
    # Session A's log node ran in this run; B's did not.
    result = tmp_path / "work/monkeybiz_0_1_wf/sub_01_wf/log_A/result_log_A.pklz"
    result.parent.mkdir(parents=True)
    result.write_bytes(b"")

    written = write_partial_logs(top, start, [crash_b, other])
    assert len(written) == 6  # warnings, qc, timings per session
    for ses, partial, crashes in (("A", False, []), ("B", True, [str(crash_b)])):
        log = json.loads((out_dir / f"sub-01/ses-{ses}/log/warnings.json").read_text())
        timings = json.loads((out_dir / f"sub-01/ses-{ses}/log/timings.json").read_text())
        assert (log["partial"], log["crash_files"]) == (partial, crashes), ses
        assert (timings["partial"], timings["crash_files"]) == (partial, crashes), ses
        assert set(timings) == {"partial", "crash_files", "run_start", "run_wall_s", "stages"}
        assert (out_dir / f"sub-01/ses-{ses}/log/qc.json").is_file()


def test_crash_paths_printed_even_if_partial_logs_fail(
    synthetic_bids, tmp_path, capsys, monkeypatch
):
    from pathlib import Path

    from nipype.interfaces import utility as niu
    from nipype.pipeline import engine as pe

    def failing_wf(cfg, plan):
        wf = pe.Workflow(name="fake_wf", base_dir=str(config.execution.work_dir))
        crash_dir = Path(config.execution.monkeybiz_dir) / "sub-01" / "log"
        wf.config["execution"]["crashdump_dir"] = str(crash_dir / config.execution.run_uuid)
        node = pe.Node(niu.Function(function=_boom, output_names=["out"]), name="boom")
        node.config = dict(wf.config)
        wf.add_nodes([node])
        return wf

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("monkeybiz.workflows.base.init_monkeybiz_wf", failing_wf)
    monkeypatch.setattr("monkeybiz.cli.run.write_partial_logs", broken)
    out_dir = tmp_path / "out"
    argv = [str(synthetic_bids), str(out_dir), "participant", "-w", str(tmp_path / "work")]
    assert main([*argv, "--nprocs", "1"]) == 1
    (crash,) = out_dir.glob("sub-01/log/*/crash-*.txt")
    assert f"Crash file: {crash}" in capsys.readouterr().err


def test_stage_timings_peak_memory():
    """``timings.json`` carries the per-stage peak memory of the resource monitor."""
    from datetime import datetime, timedelta
    from types import SimpleNamespace

    from monkeybiz.cli.run import stage_timings

    start = datetime.now().astimezone()

    def result(offset_s, mem=None):
        rt = SimpleNamespace(
            startTime=(start + timedelta(seconds=offset_s)).isoformat(),
            endTime=(start + timedelta(seconds=offset_s + 10)).isoformat(),
            duration=10.0,
        )
        if mem is not None:
            rt.mem_peak_gb = mem
        return SimpleNamespace(runtime=rt)

    stages = stage_timings(
        [("a.x", result(1, 1.5)), ("a.x", result(5, 3.25)), ("a.y", result(2))], start
    )
    assert stages["a.x"]["peak_mem_gb"] == 3.25
    assert stages["a.x"]["wall_s"] == 14.0 and stages["a.x"]["node_s"] == 20.0
    assert stages["a.y"]["peak_mem_gb"] is None  # no resource monitor


def test_dry_run_with_a_species_group(synthetic_bids, tmp_path, capsys):
    """A config file's species group changes the subject's species definition (and its
    checksum) in the dry run, which writes nothing; a wrong key stops the run."""
    argv = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w",
            str(tmp_path / "work"), "--dry-run"]  # fmt: skip
    assert main(argv) == 0
    default = capsys.readouterr().out
    group = tmp_path / "group.json"
    group.write_text(json.dumps({"species": {"reference_regions": {"semiovale": {
        "erode_mm": 1.0, "min_volume_mm3": 50}}}}))  # fmt: skip
    assert main([*argv, "--config", str(group)]) == 0
    text = capsys.readouterr().out
    from monkeybiz.conf import load_config

    sha = load_config("cynomolgus", group).species_file.sha256
    assert f"logs/species-cynomolgus-{sha[:12]}.json (merged with the config file's " in text
    assert f"sha256:{sha}" in text and f"sha256:{sha}" not in default
    assert not (tmp_path / "out").exists()
    group.write_text(json.dumps({"species": {"reference_regions": {"semiovale": {
        "erode": 1.0}}}}))  # fmt: skip
    assert main([*argv, "--config", str(group)]) == 2
    err = capsys.readouterr().err
    assert "$.species.reference_regions.semiovale.erode: unknown key" in err
    with pytest.raises(SystemExit):  # a forced species fails while parsing
        main([*argv, "--config", str(group), "--species", "cynomolgus"])
    assert "$.species.reference_regions.semiovale.erode: unknown key" in capsys.readouterr().err


def test_t1w_orientation_flag(synthetic_bids, tmp_path):
    base = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path)]
    parse_args(base)
    assert config.workflow.t1w_orientation == "header"  # the default: trust the header
    assert config.monkeybiz.layers.settings.t1w_orientation == "header"
    parse_args([*base, "--t1w-orientation", "auto"])
    assert config.workflow.t1w_orientation == "auto"
    assert config.monkeybiz.layers.settings.t1w_orientation == "auto"
    assert config.monkeybiz.overrides == {"settings.t1w_orientation": "auto"}
    with pytest.raises(SystemExit):
        parse_args([*base, "--t1w-orientation", "flip"])


def test_ct_starts_flag(synthetic_bids, tmp_path):
    base = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path)]
    parse_args(base)
    assert config.workflow.ct_starts == "translation"  # the default: one start
    assert config.monkeybiz.layers.settings.ct.registration_starts == "translation"
    parse_args([*base, "--ct-starts", "rotated"])
    assert config.workflow.ct_starts == "rotated"
    assert config.monkeybiz.layers.settings.ct.registration_starts == "rotated"
    assert config.monkeybiz.overrides == {"settings.ct.registration_starts": "rotated"}
    with pytest.raises(SystemExit):
        parse_args([*base, "--ct-starts", "all"])


def test_lowspillwm_flags(synthetic_bids, tmp_path):
    base = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path)]
    parse_args(base)
    assert config.monkeybiz.overrides == {}  # the species' own values (3 mm, 0.15)
    parse_args([*base, "--lowspillwm-fwhm", "2.5", "--lowspillwm_spillthreshold", "0.1"])
    assert config.monkeybiz.overrides == {
        "species.reference_regions.lowspillwm.psf_fwhm_mm": 2.5,
        "species.reference_regions.lowspillwm.max_spill_frac": 0.1,
    }
    for bad in (["--lowspillwm-fwhm", "0"], ["--lowspillwm-spill-threshold", "1.5"]):
        with pytest.raises(SystemExit):
            parse_args([*base, *bad])


def test_surrogate_flags_default_off(synthetic_bids, tmp_path):
    parse_args([str(synthetic_bids), str(tmp_path / "o"), "participant"])
    assert config.workflow.surrogate_anat == "off" and config.workflow.surrogate_subjects is None
    assert surrogate_selection("off", None) is False


def test_surrogate_subjects_strip_prefix(synthetic_bids, tmp_path):
    parse_args([str(synthetic_bids), str(tmp_path / "o"), "participant",
                "--surrogate-subjects", "sub-01", "02"])
    assert config.workflow.surrogate_subjects == ["01", "02"]
    assert surrogate_selection("off", ["01", "02"]) == frozenset({"01", "02"})
    assert surrogate_selection("auto", None) is True


def test_surrogate_auto_and_subjects_contradict(synthetic_bids, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        parse_args([str(synthetic_bids), str(tmp_path / "o"), "participant",
                    "--surrogate-anat", "auto", "--surrogate-subjects", "01"])
    assert exc.value.code == 2
    assert "--surrogate-subjects and --surrogate-anat auto contradict" in capsys.readouterr().err


def test_surrogate_subjects_alone_or_with_off_parse(synthetic_bids, tmp_path):
    base = [str(synthetic_bids), str(tmp_path / "o"), "participant"]
    for extra in (["--surrogate-anat", "off"], []):
        parse_args([*base, *extra, "--surrogate-subjects", "01"])
        assert surrogate_selection(config.workflow.surrogate_anat,
                                   config.workflow.surrogate_subjects) == frozenset({"01"})


def test_dry_run_shows_surrogate_passes(synthetic_bids, tmp_path, capsys):
    bids = shutil.copytree(synthetic_bids, tmp_path / "bids")
    shutil.rmtree(bids / "sub-01/ses-01/anat")
    out_dir = tmp_path / "out"
    argv = [str(bids), str(out_dir), "participant", "-w", str(tmp_path / "work"), "--dry-run"]
    assert main([*argv, "--surrogate-anat", "auto"]) == 0
    out = capsys.readouterr().out
    assert "surrogate: pass 2, then pass 3" in out
    assert "pass 2: surrogate T1w for sub-01 (anchor CT sub-01_ses-01_ct.nii.gz" in out
    assert "Surrogate anatomy: auto" in out
    assert "pass 1: ordinary run of 0 subject(s) with a T1w" in out
    assert "1 session(s) wait for a surrogate T1w (pass 2)." in out
    assert not out_dir.exists()
    # off (the default): skipped as before, no surrogate block
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "skip: no T1w for subject" in out and "Surrogate anatomy" not in out


def test_dry_run_names_a_saved_surrogate(synthetic_bids, tmp_path, capsys):
    from tests.surrogate_helpers import example_record, save_surrogate

    bids = shutil.copytree(synthetic_bids, tmp_path / "bids")
    t1w = bids / "sub-01/ses-01/anat/sub-01_ses-01_T1w.nii.gz"
    out_dir = tmp_path / "out"
    save_surrogate(out_dir, "01", example_record(), t1w)
    shutil.rmtree(t1w.parent)
    argv = [str(bids), str(out_dir), "participant", "-w", str(tmp_path / "work"), "--dry-run"]
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "sub-01_T1w.nii.gz (surrogate)" in out
    assert "1 session(s) to process, 0 skipped" in out


def test_surrogate_subjects_outside_selection_is_an_error(synthetic_bids, tmp_path, capsys):
    argv = [str(synthetic_bids), str(tmp_path / "out"), "participant", "-w",
            str(tmp_path / "work"), "--dry-run"]  # fmt: skip
    assert main([*argv, "--surrogate-subjects", "99"]) == 2
    assert "not among the selected participants" in capsys.readouterr().err
    assert main([*argv, "--participant-label", "01", "--surrogate-subjects", "01"]) == 0


def test_pass_3_plan_ignores_named_subjects_outside_the_override(synthetic_bids, tmp_path):
    """plan_run with a participant override (pass 3) does not recheck --surrogate-subjects."""
    from monkeybiz.cli.run import plan_run

    bids = Path(shutil.copytree(synthetic_bids, tmp_path / "bids"))
    for src in sorted((bids / "sub-01").rglob("*")):  # sub-02: a copy with a raw T1w
        dst = bids / "sub-02" / Path(str(src.relative_to(bids / "sub-01")).replace("sub-01",
                                                                                  "sub-02"))
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
    shutil.rmtree(bids / "sub-01/ses-01/anat")
    parse_args([str(bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path / "work"),
                "--surrogate-subjects", "01", "02"])
    config.from_dict({}, init=("execution", "monkeybiz"))
    plan, _ = plan_run(config.monkeybiz.layers, ["01"])
    assert [s.subject for s in plan.surrogate_pending] == ["01"]
    assert "02" not in plan.subjects


def _planned(bids, out, tmp_path):
    from monkeybiz.cli.run import plan_run

    parse_args([str(bids), str(out), "participant", "-w", str(tmp_path / "work")])
    config.from_dict({}, init=("execution", "monkeybiz"))
    return plan_run(config.monkeybiz.layers)


def test_anatomical_sources_of_a_surrogate(synthetic_bids, tmp_path):
    from monkeybiz.cli.run import anatomical_sources
    from tests.surrogate_helpers import example_record, save_surrogate

    out = tmp_path / "out"
    plan, cfgs = _planned(synthetic_bids, out, tmp_path)
    ordinary = anatomical_sources(plan, synthetic_bids, cfgs, out)["sub-01"]
    assert ordinary["T1w"].startswith("bids:raw:sub-01/") and "SurrogateAnatomy" not in ordinary

    bids = Path(shutil.copytree(synthetic_bids, tmp_path / "bids"))
    (t1w_source,) = sorted((bids / "sub-01/ses-01/anat").glob("*_T1w.nii.gz"))
    kept = Path(shutil.copy(t1w_source, tmp_path / "source_T1w.nii.gz"))
    shutil.rmtree(bids / "sub-01/ses-01/anat")
    save_surrogate(out, "01", example_record(), kept)
    plan, cfgs = _planned(bids, out, tmp_path)
    entry = anatomical_sources(plan, bids, cfgs, out)["sub-01"]
    assert entry["T1w"] == "bids::sourcedata/sub-01/anat/sub-01_T1w.nii.gz"
    assert entry["SurrogateAnatomy"]["Surrogate"] is True


# ---------------------------------------------------------------------------------------
# Surrogate T1w: the three passes (pass 1 ordinary, pass 2 generation, pass 3 surrogates)
# ---------------------------------------------------------------------------------------


def _surrogate_bids(synthetic_bids, root: Path, *, extra=(), without_t1w=()) -> Path:
    """The synthetic dataset plus copies of ``sub-01`` as ``extra`` labels; the subjects
    of ``without_t1w`` lose their anatomy (PET and CT only)."""
    bids = Path(shutil.copytree(synthetic_bids, root))
    participants = bids / "participants.tsv"
    row = participants.read_text().splitlines()[1]
    for label in extra:
        for src in sorted((bids / "sub-01").rglob("*")):
            dst = bids / str(src.relative_to(bids)).replace("sub-01", f"sub-{label}")
            if src.is_dir():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.suffix in (".json", ".tsv"):
                dst.write_text(src.read_text().replace("sub-01", f"sub-{label}"))
            else:
                shutil.copy(src, dst)
        with participants.open("a") as f:
            f.write(row.replace("sub-01", f"sub-{label}") + "\n")
    for label in without_t1w:
        shutil.rmtree(bids / f"sub-{label}/ses-01/anat")
    return bids


@pytest.fixture
def two_subject_bids(synthetic_bids, tmp_path):
    """sub-01 with a T1w, sub-02 with PET and CT only."""
    return _surrogate_bids(synthetic_bids, tmp_path / "bids", extra=["02"], without_t1w=["02"])


@pytest.fixture
def no_t1w_bids(synthetic_bids, tmp_path):
    """sub-01 with PET and CT only."""
    return _surrogate_bids(synthetic_bids, tmp_path / "bids", without_t1w=["01"])


@pytest.fixture
def three_subject_bids(synthetic_bids, tmp_path):
    """sub-01 with a T1w, sub-02 and sub-03 with PET and CT only."""
    return _surrogate_bids(synthetic_bids, tmp_path / "bids", extra=["02", "03"],
                           without_t1w=["02", "03"])  # fmt: skip


def _argv(bids, tmp_path) -> list[str]:
    return [str(bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path / "work")]


def _record_builds(monkeypatch) -> list[list[str]]:
    """Replace the workflow build and run; record each pass's subjects."""
    calls = []

    def fake(cfg, plan, log):
        calls.append([s.subject for s in plan.with_anatomy])
        return 0

    monkeypatch.setattr("monkeybiz.cli.run._build_and_run", fake)
    return calls


def _fake_donors(monkeypatch, links=None, notes=()):
    monkeypatch.setattr(
        "monkeybiz.cli.run.surrogate_donors",
        lambda plan, cfg, *, write_cache: (
            {s.subject: [object()] for s in plan.surrogate_pending}, list(notes),
            dict(links or {})),
    )


def _record_generations(monkeypatch, synthetic_bids, *, result="surrogate", fail=(),
                        bad_sidecar=()):  # fmt: skip
    """Replace the surrogate generation by a copy of the synthetic T1w with its sidecar.

    ``result="none"`` writes a candidate table of one failed and one rejected candidate
    and returns no surrogate; a subject in ``fail`` writes a crash file and raises; a
    subject in ``bad_sidecar`` gets a sidecar without a ``SurrogateAnatomy`` record.
    """
    from monkeybiz.utils.bids import surrogate_sidecar_path, surrogate_t1w_path
    from monkeybiz.workflows.anat.surrogate_write import candidates_log_path
    from tests.surrogate_helpers import example_record

    t1w_source = synthetic_bids / "sub-01/ses-01/anat/sub-01_ses-01_T1w.nii.gz"
    calls = []

    def fake(cfg, *, subject, anchor_ct, donors, ctx, work_dir, run_uuid, n_procs):
        calls.append(subject)
        out = Path(ctx.output_dir)
        log = candidates_log_path(out, subject, run_uuid)
        if subject in fail:
            log.parent.mkdir(parents=True, exist_ok=True)
            (log.parent / "crash-target_wf.txt").write_text("Node: target_wf.squeeze_ct\n")
            raise RuntimeError("target preparation failed")
        if result == "none":
            rows = [{"index": 1, "status": "registration failed", "accepted": False},
                    {"index": 2, "status": "registered", "accepted": False}]
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text(json.dumps({"subject": subject, "rows": rows}))
            return None, log
        record = example_record()
        record["SurrogateT1w"] = f"bids::sourcedata/sub-{subject}/anat/sub-{subject}_T1w.nii.gz"
        record["AnchorCT"] = "bids:raw:" + anchor_ct.ct.relative_to(
            config.execution.bids_dir).as_posix()
        t1w = surrogate_t1w_path(out, subject)
        t1w.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(t1w_source, t1w)
        content = {} if subject in bad_sidecar else {"SurrogateAnatomy": record}
        surrogate_sidecar_path(out, subject).write_text(json.dumps(content))
        return t1w, log

    monkeypatch.setattr("monkeybiz.cli.run.generate_surrogate", fake)
    return calls


def test_three_passes_in_order(two_subject_bids, synthetic_bids, tmp_path, monkeypatch):
    calls = _record_builds(monkeypatch)
    donor_study = tmp_path / "donors" / "derivatives" / "monkeybiz"
    _fake_donors(monkeypatch, links={"anatdonors": donor_study})
    generated = _record_generations(monkeypatch, synthetic_bids)
    assert main([*_argv(two_subject_bids, tmp_path), "--surrogate-anat", "auto"]) == 0
    assert calls == [["01"], ["02"]]  # pass 1 then pass 3, each its own graph
    assert generated == ["02"]
    desc = json.loads((tmp_path / "out" / "dataset_description.json").read_text())
    assert "SurrogateAnatomy" in desc["AnatomicalSources"]["sub-02"]
    assert "SurrogateAnatomy" not in desc["AnatomicalSources"]["sub-01"]
    assert desc["DatasetLinks"]["anatdonors"] == str(donor_study)


def test_surrogate_target_selection_fails_before_pass_2(
    two_subject_bids, synthetic_bids, tmp_path, monkeypatch, capsys
):
    """--ref-mask-name wholegmp50 (cynomolgus only) with a rhesus surrogate target: the
    usual selection error, before pass 1 and pass 2 run."""
    participants = two_subject_bids / "participants.tsv"
    lines = participants.read_text().splitlines()
    lines = [line.replace("macaca fascicularis", "Macaca mulatta") if line.startswith("sub-02")
             else line for line in lines]  # fmt: skip
    participants.write_text("\n".join(lines) + "\n")
    builds = _record_builds(monkeypatch)
    _fake_donors(monkeypatch)
    generated = _record_generations(monkeypatch, synthetic_bids)
    argv = [*_argv(two_subject_bids, tmp_path), "--surrogate-anat", "auto",
            "--ref-mask-name", "wholegmp50"]  # fmt: skip
    assert main(argv) == 2
    assert builds == [] and generated == []
    assert ("sub-02 (rhesus): --ref-mask-name wholegmp50 is not defined for this species"
            in capsys.readouterr().err)


def test_donor_links_written_before_pass_3_is_planned(two_subject_bids, synthetic_bids,
                                                      tmp_path, monkeypatch):  # fmt: skip
    """The donor studies' DatasetLinks the new surrogate sidecar cites are written right
    after pass 2, even when pass 3 then cannot be planned."""
    from monkeybiz.cli import run

    _record_builds(monkeypatch)
    donor_study = tmp_path / "donors" / "derivatives" / "monkeybiz"
    _fake_donors(monkeypatch, links={"anatdonors": donor_study})
    _record_generations(monkeypatch, synthetic_bids)
    plan_run = run.plan_run

    def fail_pass_3(cfg, participant_labels=None):
        if participant_labels is not None:
            raise ValueError("pass 3 planning failed")
        return plan_run(cfg)

    monkeypatch.setattr(run, "plan_run", fail_pass_3)
    assert main([*_argv(two_subject_bids, tmp_path), "--surrogate-anat", "auto"]) == 1
    desc = json.loads((tmp_path / "out" / "dataset_description.json").read_text())
    assert desc["DatasetLinks"]["anatdonors"] == str(donor_study)


def test_pool_refusals_are_logged_at_the_default_level(no_t1w_bids, synthetic_bids, tmp_path,
                                                       monkeypatch, caplog):  # fmt: skip
    _record_builds(monkeypatch)
    _fake_donors(monkeypatch, notes=["/study: sub-09 (anat/x.nii.gz): no desc-preproc_T1w"])
    _record_generations(monkeypatch, synthetic_bids)
    assert main([*_argv(no_t1w_bids, tmp_path), "--surrogate-anat", "auto"]) == 0
    (rec,) = [r for r in caplog.records if "Surrogate donor pool" in r.getMessage()]
    assert rec.levelno == 25 and "no desc-preproc_T1w" in rec.getMessage()


def test_only_surrogate_subjects_still_run(no_t1w_bids, synthetic_bids, tmp_path, monkeypatch):
    calls = _record_builds(monkeypatch)
    _fake_donors(monkeypatch)
    _record_generations(monkeypatch, synthetic_bids)
    assert main([*_argv(no_t1w_bids, tmp_path), "--surrogate-anat", "auto"]) == 0
    assert calls == [["01"]]  # no pass 1; pass 3 only
    out = tmp_path / "out"
    assert list((out / "logs").glob("settings-*.json"))
    desc = json.loads((out / "dataset_description.json").read_text())
    assert "SurrogateAnatomy" in desc["AnatomicalSources"]["sub-01"]


def test_rerun_uses_the_saved_surrogate(no_t1w_bids, synthetic_bids, tmp_path, monkeypatch):
    calls = _record_builds(monkeypatch)
    _fake_donors(monkeypatch)
    generated = _record_generations(monkeypatch, synthetic_bids)
    argv = _argv(no_t1w_bids, tmp_path)
    assert main([*argv, "--surrogate-anat", "auto"]) == 0
    calls.clear()
    generated.clear()
    assert main(argv) == 0
    assert generated == [] and calls == [["01"]]


def test_empty_pool_skips_target_without_a_graph(no_t1w_bids, synthetic_bids, tmp_path,
                                                 monkeypatch, caplog):  # fmt: skip
    builds = _record_builds(monkeypatch)
    monkeypatch.setattr("monkeybiz.cli.run.surrogate_donors",
                        lambda *a, **k: ({"01": []}, ["n"], {}))  # fmt: skip
    calls = _record_generations(monkeypatch, synthetic_bids)
    assert main([*_argv(no_t1w_bids, tmp_path), "--surrogate-anat", "auto"]) == 0
    assert calls == [] and builds == []
    assert "no surrogate T1w: no donor in the pool (n)" in caplog.text
    out = tmp_path / "out"
    warnings = json.loads((out / "sub-01/ses-01/log/warnings.json").read_text())["warnings"]
    assert warnings[0]["stage"] == "surrogate_anatomy"


def test_all_candidates_failed_is_a_counted_skip(no_t1w_bids, synthetic_bids, tmp_path,
                                                 monkeypatch):  # fmt: skip
    from monkeybiz.reports.core import warning_tier

    builds = _record_builds(monkeypatch)
    _fake_donors(monkeypatch)
    _record_generations(monkeypatch, synthetic_bids, result="none")
    assert main([*_argv(no_t1w_bids, tmp_path), "--surrogate-anat", "auto"]) == 0
    assert builds == []  # no pass 3
    out = tmp_path / "out"
    log = json.loads((out / "sub-01/ses-01/log/warnings.json").read_text())
    (w,) = log["warnings"]
    assert log["partial"] is False and log["crash_files"] == []
    assert w["message"].startswith("no surrogate T1w: none of the 2 candidate(s) was accepted "
                                   "(1 registration failed, 1 rejected by the guards)")
    assert "surrogate_candidates.json" in w["message"]
    assert warning_tier(w["stage"], w["message"]) == "warning"


def test_failed_target_does_not_stop_the_others(three_subject_bids, synthetic_bids, tmp_path,
                                                monkeypatch, capsys):  # fmt: skip
    builds = _record_builds(monkeypatch)
    _fake_donors(monkeypatch)
    generated = _record_generations(monkeypatch, synthetic_bids, fail=("02",))
    assert main([*_argv(three_subject_bids, tmp_path), "--surrogate-anat", "auto"]) == 1
    assert generated == ["02", "03"]
    assert builds == [["01"], ["03"]]
    (crash,) = (tmp_path / "out").glob("sub-02/log/*/crash-*")
    assert f"Crash file: {crash}" in capsys.readouterr().err
    log = json.loads((tmp_path / "out/sub-02/ses-01/log/warnings.json").read_text())
    assert log == {"partial": True, "crash_files": [str(crash)], "warnings": [
        {"stage": "surrogate_anatomy", "message": "the surrogate T1w failed (RuntimeError: "
                                                  "target preparation failed)"}]}  # fmt: skip
    assert not (tmp_path / "out/sub-03/ses-01/log/warnings.json").exists()


def test_invalid_surrogate_sidecar_is_a_counted_skip(no_t1w_bids, synthetic_bids, tmp_path,
                                                     monkeypatch, caplog):  # fmt: skip
    builds = _record_builds(monkeypatch)
    _fake_donors(monkeypatch)
    _record_generations(monkeypatch, synthetic_bids, bad_sidecar=("01",))
    assert main([*_argv(no_t1w_bids, tmp_path), "--surrogate-anat", "auto"]) == 0
    assert builds == []  # never reaches pass 3
    out = tmp_path / "out"
    (w,) = json.loads((out / "sub-01/ses-01/log/warnings.json").read_text())["warnings"]
    assert w["stage"] == "surrogate_anatomy"
    assert "sourcedata/sub-01/anat/sub-01_T1w.nii.gz was written" in w["message"]
    assert "failed validation" in w["message"] and "failed validation" in caplog.text


def test_dry_run_shows_pool_size(no_t1w_bids, synthetic_bids, tmp_path, capsys):
    from tests.test_anat_reuse import make_source_study
    from tests.test_surrogate_pool import _readable

    study = _readable(make_source_study(synthetic_bids, tmp_path / "study"))
    argv = [*_argv(no_t1w_bids, tmp_path), "--dry-run", "--surrogate-anat", "auto",
            "--anat-derivatives", str(study)]  # fmt: skip
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert ("  donor pool: 1 donor(s) by distinct T1w (0 of this study, 1 more from "
            "--anat-derivatives; 0 after pass 1); bridge auto, transform similarity, "
            "rank by cavity_surface_distance") in out
    assert not (tmp_path / "out").exists() and not (tmp_path / "work").exists()


def test_shape_prefilter_keeps_max_candidates(no_t1w_bids, synthetic_bids, tmp_path,
                                              monkeypatch):  # fmt: skip
    """settings.surrogate.max_candidates keeps the k donors the shape prefilter picks."""
    from types import SimpleNamespace

    from monkeybiz.cli import run
    from monkeybiz.utils.bids import surrogate_t1w_path

    pool = [SimpleNamespace(name=n, study=SimpleNamespace(link=link, derivatives=Path(n)))
            for n, link in (("a", ""), ("b", "anatother"), ("c", "anatthird"))]  # fmt: skip
    monkeypatch.setattr(run, "_donor_pool", lambda plan, write_cache: (pool, ["pool note"]))
    monkeypatch.setattr(run, "donors_for", lambda donors, cfg: (list(donors), []))
    seen = []

    def prefilter(cfg, anchor_ct, donors, k):
        seen.append((anchor_ct.ct.name, list(donors), k))
        return donors[:k]

    monkeypatch.setattr(run, "shape_prefilter", prefilter)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"surrogate": {"max_candidates": 2}}))
    parse_args([*_argv(no_t1w_bids, tmp_path), "--surrogate-anat", "auto",
                "--config", str(settings)])  # fmt: skip
    config.from_dict({}, init=("execution", "monkeybiz"))
    plan, _ = run.plan_run(config.monkeybiz.layers)
    donors, notes, links = run.surrogate_donors(plan, config.monkeybiz.layers, write_cache=False)
    assert donors == {"01": pool[:2]} and links == {"anatother": Path("b")}
    assert seen == [("sub-01_ses-01_ct.nii.gz", pool, 2)]
    assert notes[0] == "pool note"
    assert not surrogate_t1w_path(tmp_path / "out", "01").exists()


def test_shape_prefilter_on_the_synthetic_ct(synthetic_bids, tmp_path):
    """The target cavity of a real CT has a shape; an unreadable donor mask sorts last."""
    from types import SimpleNamespace

    from monkeybiz.cli.run import shape_prefilter
    from monkeybiz.conf import load_config

    cfg = load_config("cynomolgus")
    broken = tmp_path / "broken_mask.nii.gz"
    broken.write_bytes(b"not an image")
    mask = synthetic_bids / "sub-01/ses-01/anat/sub-01_ses-01_T1w.nii.gz"
    donors = [SimpleNamespace(brain_mask=broken), SimpleNamespace(brain_mask=mask)]
    anchor = SimpleNamespace(ct=synthetic_bids / "sub-01/ses-01/ct/sub-01_ses-01_ct.nii.gz")
    assert shape_prefilter(cfg, anchor, donors, 1) == [donors[1]]
    assert not list(tmp_path.glob("*grid*"))


def test_dry_run_anat_only_subject_has_one_row_and_no_skip(synthetic_bids, tmp_path, capsys):
    bids = shutil.copytree(synthetic_bids, tmp_path / "bids")
    shutil.rmtree(bids / "sub-01/ses-01/pet")
    code = main([str(bids), str(tmp_path / "out"), "participant", "-w", str(tmp_path / "w"),
                 "--anat-only", "--dry-run"])
    assert code == 0
    out = capsys.readouterr().out
    assert "anat only:" in out
    assert "skip: no PET" not in out
    assert "0 session(s) to process, 0 skipped" in out
