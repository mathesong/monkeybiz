"""The FreeSurfer HMC engine check (``monkeybiz/utils/environment.py``)."""

from pathlib import Path

import pytest

from monkeybiz.utils.environment import (
    FREESURFER_HMC_TOOLS,
    find_fs_license,
    freesurfer_engine_usable,
)


def _fake_tools(bin_dir: Path, tools=FREESURFER_HMC_TOOLS) -> None:
    bin_dir.mkdir(exist_ok=True)
    for tool in tools:
        exe = bin_dir / tool
        exe.write_text("#!/bin/sh\n")
        exe.chmod(0o755)


@pytest.fixture
def bare_env(tmp_path, monkeypatch):
    """No FreeSurfer licence variable, no FreeSurfer home, only ``tmp_path/bin`` on PATH."""
    monkeypatch.delenv("FS_LICENSE", raising=False)
    monkeypatch.delenv("FREESURFER_HOME", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    return tmp_path


def test_tools_present_no_licence(bare_env):
    _fake_tools(bare_env / "bin")
    usable, reason = freesurfer_engine_usable()
    assert not usable
    assert reason == (
        "no FreeSurfer licence found (tried: --fs-license-file not given; "
        "$FS_LICENSE not set; $FREESURFER_HOME not set)"
    )


def test_licence_error_names_the_actual_paths(bare_env, monkeypatch):
    """The error lists the expanded paths tried, not the symbolic names."""
    _fake_tools(bare_env / "bin")
    home = bare_env / "fs"
    monkeypatch.setenv("FREESURFER_HOME", str(home))
    monkeypatch.setenv("FS_LICENSE", str(bare_env / "env.txt"))
    usable, reason = freesurfer_engine_usable(bare_env / "flag.txt")
    assert not usable
    assert reason == (
        f"no FreeSurfer licence found (tried: --fs-license-file={bare_env / 'flag.txt'} "
        f"(not a file); $FS_LICENSE={bare_env / 'env.txt'} (not a file); "
        f"{home / 'license.txt'} (not a file); {home / '.license'} (not a file))"
    )


def test_config_default_uses_the_shared_lookup(bare_env, monkeypatch):
    """``config._default_fs_license`` follows :func:`find_fs_license`, one rule for both."""
    from monkeybiz.config import _default_fs_license

    home = bare_env / "fs"
    home.mkdir()
    monkeypatch.setenv("FREESURFER_HOME", str(home))
    monkeypatch.setenv("FS_LICENSE", str(bare_env / "missing.txt"))
    assert _default_fs_license() is None  # an unset or missing $FS_LICENSE is not used
    (home / ".license").write_text("key\n")
    assert _default_fs_license() == str(home / ".license")


def test_licence_present_tool_missing(bare_env):
    _fake_tools(bare_env / "bin", ("mri_convert", "fslmaths"))
    lic = bare_env / "license.txt"
    lic.write_text("key\n")
    usable, reason = freesurfer_engine_usable(lic)
    assert not usable
    assert reason == "mri_robust_template not on PATH (FreeSurfer and FSL)"


def test_both_present(bare_env):
    _fake_tools(bare_env / "bin")
    lic = bare_env / "license.txt"
    lic.write_text("key\n")
    assert freesurfer_engine_usable(lic) == (True, None)


def test_nothing_present_names_both(bare_env):
    usable, reason = freesurfer_engine_usable()
    assert not usable
    assert reason.startswith("mri_convert, mri_robust_template, fslmaths not on PATH")
    assert "; no FreeSurfer licence found" in reason


def test_licence_search_order(bare_env, monkeypatch):
    home = bare_env / "fs"
    home.mkdir()
    monkeypatch.setenv("FREESURFER_HOME", str(home))
    assert find_fs_license() is None
    (home / ".license").write_text("key\n")
    assert find_fs_license() == home / ".license"
    (home / "license.txt").write_text("key\n")
    assert find_fs_license() == home / "license.txt"
    env_lic = bare_env / "env_license.txt"
    env_lic.write_text("key\n")
    monkeypatch.setenv("FS_LICENSE", str(env_lic))
    assert find_fs_license() == env_lic
    flag_lic = bare_env / "flag_license.txt"
    flag_lic.write_text("key\n")
    assert find_fs_license(flag_lic) == flag_lic
    monkeypatch.setenv("FS_LICENSE", str(bare_env / "missing.txt"))  # not a file: skipped
    assert find_fs_license() == home / "license.txt"
