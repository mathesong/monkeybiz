"""``monkeybiz-docker``: the wrapper's help and the ``docker run`` command it composes.

Nothing here calls Docker or the network: every Docker call is mocked.
"""

import importlib.metadata
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from monkeybiz_docker import __version__, cli  # noqa: E402
from monkeybiz_docker.cli import DEFAULT_IMAGE, build_command, main  # noqa: E402

FS_TARGET = "/opt/freesurfer/license.txt"


@pytest.fixture(autouse=True)
def _no_fs_license(monkeypatch):
    monkeypatch.delenv("FS_LICENSE", raising=False)


def test_help_needs_no_docker(capsys):
    with patch("subprocess.run") as run, pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    run.assert_not_called()
    out = capsys.readouterr().out
    assert "monkeybiz-docker" in out and "--fs-license-file" in out and "--print-command" in out
    assert "--no-update-check" in out


def test_console_script_help():
    try:
        importlib.metadata.distribution("monkeybiz-docker")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("monkeybiz-docker not installed in this environment (pip install ./wrapper)")
    script = shutil.which("monkeybiz-docker", path=str(Path(sys.executable).parent))
    if script is None:
        pytest.skip("monkeybiz-docker console script not on the interpreter's bin folder")
    proc = subprocess.run([script, "--help"], capture_output=True, text=True)
    assert proc.returncode == 0 and "--print-command" in proc.stdout


def _mounts(cmd: list) -> dict:
    """Container path -> 'host[:ro]' for every -v of a docker command."""
    out = {}
    for flag, value in zip(cmd, cmd[1:]):
        if flag == "-v":
            host, target, *mode = value.split(":")
            out[target] = host + (":ro" if mode == ["ro"] else "")
    return out


def test_participant_command(tmp_path):
    bids, out, work = tmp_path / "bids", tmp_path / "out", tmp_path / "work"
    bids.mkdir()
    lic = tmp_path / "license.txt"
    lic.write_text("key\n")
    species = tmp_path / "species.yaml"
    species.write_text("name: x\n")
    settings = tmp_path / "settings.json"
    settings.write_text('{"hmc": {"fwhm_mm": 4}}')
    cmd = build_command([
        str(bids), str(out), "participant", "--hmc", "--nprocs", "4", "-w", str(work),
        "--fs-license-file", str(lic), "--species-file", str(species), "--config",
        str(settings), "-e", "ANTS_RANDOM_SEED", "42", "--participant-label", "01",
        "-u", "1000:1000",
    ])  # fmt: skip
    assert cmd[:5] == ["docker", "run", "--rm", "--network", "none"]
    assert cmd[cmd.index("--platform") + 1] == "linux/amd64"
    assert cmd[cmd.index("-u") + 1] == "1000:1000"
    assert "ANTS_RANDOM_SEED=42" in cmd
    assert _mounts(cmd) == {
        "/data": f"{bids}:ro",
        "/out": str(out),
        "/work": str(work),
        FS_TARGET: f"{lic}:ro",
        "/configs/species.yaml": f"{species}:ro",
        "/configs/config.json": f"{settings}:ro",
    }
    tail = cmd[cmd.index(DEFAULT_IMAGE) + 1 :]
    assert tail == [
        "/data", "/out", "participant", "-w", "/work", "--config", "/configs/config.json",
        "--species-file", "/configs/species.yaml", "--hmc", "--nprocs", "4",
        "--participant-label", "01",
    ]  # fmt: skip
    # --species is a bundled name or auto: passed through, nothing mounted
    cmd = build_command([str(bids), str(out), "participant", "--species", "rhesus"])
    assert cmd[-2:] == ["--species", "rhesus"] and "/configs/species.yaml" not in _mounts(cmd)
    assert not out.exists() and not work.exists()  # build_command alone creates nothing


def test_default_image():
    assert DEFAULT_IMAGE == "mathesong/monkeybiz:latest"


def test_no_licence_mounts_nothing_and_passes_hmc_through(tmp_path):
    """Without a licence nothing is mounted; monkeybiz itself reports a missing licence."""
    base = [str(tmp_path), str(tmp_path / "out"), "participant"]
    for extra, passed in (
        (["--hmc"], ["--hmc"]),
        (["--hmc", "--hmc-engine", "freesurfer"], ["--hmc", "--hmc-engine", "freesurfer"]),
        (["--hmc-engine=ants"], ["--hmc-engine", "ants"]),
    ):
        cmd = build_command([*base, *extra])
        assert FS_TARGET not in _mounts(cmd)
        assert cmd[-len(passed) :] == passed


def test_missing_licence_file_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        build_command([str(tmp_path), str(tmp_path / "out"), "participant",
                       "--fs-license-file", str(tmp_path / "nope.txt")])  # fmt: skip


def test_missing_mounted_file_is_an_error(tmp_path):
    base = [str(tmp_path), str(tmp_path / "out"), "participant"]
    for flag in ("--config", "--species-file", "--bids-filter-file"):
        with pytest.raises(SystemExit):
            build_command([*base, flag, str(tmp_path / "missing")])


def test_empty_path_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        build_command([str(tmp_path), "", "participant"])


def test_fs_license_from_environment(tmp_path, monkeypatch):
    lic = tmp_path / "license.txt"
    lic.write_text("key\n")
    monkeypatch.setenv("FS_LICENSE", str(lic))
    cmd = build_command([str(tmp_path), str(tmp_path / "out"), "group", "-i", "img:1"])
    assert _mounts(cmd)[FS_TARGET] == f"{lic}:ro"
    assert cmd[-4:] == ["img:1", "/data", "/out", "group"]


def test_templateflow_and_anat_derivatives(tmp_path):
    tf, study = tmp_path / "tf", tmp_path / "study"
    cmd = build_command([
        str(tmp_path), str(tmp_path / "out"), "participant",
        "--templateflow-home", str(tf), "--anat-derivatives", str(study),
    ])  # fmt: skip
    assert "TEMPLATEFLOW_HOME=/opt/templateflow-user" in cmd
    assert _mounts(cmd)["/opt/templateflow-user"] == f"{tf}:ro"
    assert cmd[-2:] == ["--anat-derivatives", "/anat_derivatives/0"]


def test_shell(tmp_path):
    cmd = build_command(["--shell", "-i", "img:1"])
    assert cmd[-3:] == ["--entrypoint", "bash", "img:1"]


def test_print_command_needs_no_docker(tmp_path, capsys):
    out = tmp_path / "out"
    with patch("subprocess.run") as run, patch.object(cli, "check_for_updates") as update:
        assert main([str(tmp_path), str(out), "participant", "--print-command"]) == 0
    run.assert_not_called()
    update.assert_not_called()
    printed = shlex.split(capsys.readouterr().out)
    assert printed[:5] == ["docker", "run", "--rm", "--network", "none"]
    assert "--print-command" not in printed and not out.exists()


def test_version_without_docker(capsys):
    with patch("shutil.which", return_value=None), patch("subprocess.run") as run:
        assert main(["--version"]) == 0
    run.assert_not_called()
    assert capsys.readouterr().out.strip() == f"monkeybiz-docker {__version__}"


def test_version_reports_the_image(capsys):
    def fake_run(cmd, **kwargs):
        if cmd[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0)
        return subprocess.CompletedProcess(cmd, 0, stdout="monkeybiz v0.0.1\n")

    with (
        patch("shutil.which", return_value="/usr/bin/docker"),
        patch("subprocess.run", side_effect=fake_run),
    ):
        assert main(["--version"]) == 0
    out = capsys.readouterr().out
    assert f"monkeybiz-docker {__version__}" in out and "monkeybiz v0.0.1" in out


# ---- running: Docker check, image check, update check, then docker run ----------------


@pytest.fixture
def mocked(monkeypatch):
    """Every Docker-facing step mocked; records the order in which they ran."""
    calls = []
    monkeypatch.setattr(cli, "check_docker", lambda: calls.append("docker"))
    monkeypatch.setattr(
        cli, "ensure_image", lambda image, platform=None: calls.append(("image", image))
    )
    monkeypatch.setattr(
        cli, "check_for_updates", lambda **kw: calls.append(("update", kw["check_image"]))
    )

    def fake_run(cmd, **kwargs):
        calls.append(("run", cmd))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def test_run_order_and_folders_created(tmp_path, mocked):
    out, work = tmp_path / "out", tmp_path / "work"
    assert main([str(tmp_path), str(out), "participant", "-w", str(work)]) == 0
    assert mocked[:3] == ["docker", ("image", DEFAULT_IMAGE), ("update", True)]
    assert mocked[3][0] == "run" and mocked[3][1][:2] == ["docker", "run"]
    assert out.is_dir() and work.is_dir()


def test_update_check_skips_the_image_for_other_images(tmp_path, mocked):
    main([str(tmp_path), str(tmp_path / "out"), "participant", "-i", "mine:1"])
    assert ("update", False) in mocked


def test_no_update_check_and_skip_image_check(tmp_path, mocked):
    main([str(tmp_path), str(tmp_path / "out"), "participant",
          "--no-update-check", "--skip-image-check"])  # fmt: skip
    assert not any(isinstance(c, tuple) and c[0] in ("update", "image") for c in mocked)


def test_argument_errors_come_before_docker(tmp_path, mocked):
    with pytest.raises(SystemExit):
        main([str(tmp_path), str(tmp_path / "out"), "participant",
              "--config", str(tmp_path / "missing.json")])  # fmt: skip
    assert mocked == []


def test_check_docker_without_docker():
    with patch("shutil.which", return_value=None), pytest.raises(SystemExit):
        cli.check_docker()


def test_check_docker_reports_daemon_failure(capsys):
    error = subprocess.CalledProcessError(1, ["docker", "info"], stderr="cannot connect")
    with (
        patch("shutil.which", return_value="/usr/bin/docker"),
        patch("subprocess.run", side_effect=error),
        pytest.raises(SystemExit),
    ):
        cli.check_docker()
    assert "cannot connect" in capsys.readouterr().err


def test_present_image_is_not_pulled():
    with (
        patch.object(cli, "image_exists", return_value=True),
        patch.object(cli, "pull_image") as pull,
    ):
        cli.ensure_image(DEFAULT_IMAGE)
    pull.assert_not_called()


@pytest.mark.parametrize("answer", ["", "y", "YES"])
def test_missing_image_is_pulled_when_accepted(answer):
    with (
        patch.object(cli, "image_exists", return_value=False),
        patch("sys.stdin.isatty", return_value=True),
        patch("builtins.input", return_value=answer),
        patch("subprocess.run") as run,
    ):
        run.return_value = subprocess.CompletedProcess([], 0)
        cli.ensure_image(DEFAULT_IMAGE)
    assert run.call_args.args[0] == [
        "docker", "pull", "--platform", "linux/amd64", DEFAULT_IMAGE,
    ]  # fmt: skip


def test_missing_image_declined_stops():
    with (
        patch.object(cli, "image_exists", return_value=False),
        patch("sys.stdin.isatty", return_value=True),
        patch("builtins.input", return_value="n"),
        patch("subprocess.run") as run,
    ):
        with pytest.raises(SystemExit):
            cli.ensure_image(DEFAULT_IMAGE)
    run.assert_not_called()


def test_missing_image_without_a_terminal_is_pulled():
    with (
        patch.object(cli, "image_exists", return_value=False),
        patch("sys.stdin.isatty", return_value=False),
        patch("builtins.input") as ask,
        patch("subprocess.run") as run,
    ):
        run.return_value = subprocess.CompletedProcess([], 0)
        cli.ensure_image(DEFAULT_IMAGE)
    ask.assert_not_called()
    assert run.call_args.args[0][:2] == ["docker", "pull"]


def test_failed_pull_stops():
    with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 1)):
        with pytest.raises(SystemExit):
            cli.pull_image(DEFAULT_IMAGE)


def test_help_lists_every_monkeybiz_flag(capsys):
    from monkeybiz_docker._monkeybiz_options import GROUPS

    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    for group in GROUPS:
        assert f"monkeybiz: {group['title']}" in out
        for opt in group["options"]:
            assert opt["flags"][0] in out
    for flag in ("--participant-label", "--ct-starts", "--surrogate-subjects", "--seg"):
        assert flag in out
    assert "MONKEYBIZ_ARGS" not in out


def test_monkeybiz_flags_pass_through_in_order(tmp_path):
    base = [str(tmp_path), str(tmp_path / "out"), "participant"]
    extra = ["--participant-label", "01", "02", "--ct-starts", "rotated", "-vv",
             "--hmc-init-frame", "--twa-window", "0", "5", "--seg", "CHARM3",
             "--seg", "SARM2", "--no-hmc-init-frame-fix", "--nprocs=4"]  # fmt: skip
    cmd = build_command([*base, *extra])
    assert cmd[cmd.index("participant") + 1 :] == [
        "--participant-label", "01", "02", "--ct-starts", "rotated", "-v", "-v",
        "--hmc-init-frame", "--twa-window", "0", "5", "--seg", "CHARM3", "--seg", "SARM2",
        "--no-hmc-init-frame-fix", "--nprocs", "4",
    ]  # fmt: skip


@pytest.mark.parametrize(
    "extra", [["--ct-start", "rotated"], ["--ct-starts", "sideways"], ["--no-such-flag"]]
)
def test_unknown_flag_or_value_is_an_error(tmp_path, extra):
    with pytest.raises(SystemExit):
        build_command([str(tmp_path), str(tmp_path / "out"), "participant", *extra])


def test_open_choices_and_unchecked_arguments(tmp_path):
    """Atlas and region names can come from a species file: not checked by the wrapper."""
    base = [str(tmp_path), str(tmp_path / "out"), "participant"]
    cmd = build_command([*base, "--seg", "MYATLAS1", "--", "--newer-flag", "3"])
    assert cmd[-5:] == ["participant", "--seg", "MYATLAS1", "--newer-flag", "3"]


def test_derivatives_are_mounted(tmp_path):
    pp = tmp_path / "petprep"
    pp.mkdir()
    base = [str(tmp_path), str(tmp_path / "out"), "participant"]
    cmd = build_command([*base, "--derivatives", f"pet={pp}", str(pp)])
    assert _mounts(cmd)["/derivatives/0"] == f"{pp}:ro"
    assert _mounts(cmd)["/derivatives/1"] == f"{pp}:ro"
    assert cmd[-3:] == ["--derivatives", "pet=/derivatives/0", "petprep=/derivatives/1"]
    with pytest.raises(SystemExit):
        build_command([*base, "--derivatives", str(tmp_path / "missing")])
