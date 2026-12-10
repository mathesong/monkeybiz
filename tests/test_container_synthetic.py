"""The synthetic end-to-end run inside the Docker image, with no network (slow; Docker).

Runs ``monkeybiz-docker`` (so the wrapper's mounts are exercised too; the container
always has ``--network none``) on the synthetic dataset exactly as
``tests/test_end_to_end_synthetic.py`` runs ``monkeybiz`` on the host: ``--hmc`` and HMC
off sharing one working directory, the phantom TemplateFlow folder (mounted with
``--templateflow-home``) and the test species layer, then ``group`` on a copy. The checks are the
host test's own functions, imported below and run against the container's outputs
(all except the crash test, which needs a second, broken dataset).

Skips unless Docker, the image (``$MONKEYBIZ_IMAGE`` or ``mathesong/monkeybiz:latest``) and a
FreeSurfer licence (``$FS_LICENSE``) are available.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "wrapper"))
from monkeybiz_docker.cli import DEFAULT_IMAGE, TEMPLATEFLOW_TARGET  # noqa: E402
from monkeybiz_docker.cli import main as docker_main  # noqa: E402

from tests.test_end_to_end_synthetic import (  # noqa: F401 (collected here against `runs`)
    ANTS_SEED,
    N_PROCS,
    OMP,
    OPTIONS,
    SPECIES,
    _phantom_home,
    test_every_derivative_exists,
    test_every_sidecar_has_sources,
    test_logs_warnings_timings_and_citation,
    test_morph_volumes_are_anatomical_and_match_truth,
    test_motion_columns,
    test_pet_brain_mask_is_the_warped_t1w_mask,
    test_petfit_contract,
    test_qc_json_reaches_the_output,
    test_same_files_with_and_without_hmc,
    test_subject_report,
    test_tiny_compartment_is_flagged,
)

pytestmark = pytest.mark.slow

REPO = Path(__file__).resolve().parent.parent
IMAGE = os.environ.get("MONKEYBIZ_IMAGE", DEFAULT_IMAGE)


def _require_docker() -> Path:
    if shutil.which("docker") is None:
        pytest.skip("docker not installed")
    if subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode:
        pytest.skip(f"image {IMAGE} not built (docs/containers.md)")
    licence = os.environ.get("FS_LICENSE")
    if not licence or not Path(licence).is_file():
        pytest.skip("FS_LICENSE not set to a FreeSurfer licence file")
    return Path(licence)


def _container_species(home: Path, out: Path) -> Path:
    """The test species layer with its phantom LUT inside the mounted TemplateFlow folder.

    The host layer names the LUT relative to the source tree, which the installed
    package in the image does not have.
    """
    shutil.copy(REPO / "tests" / "data" / "phantom_lut.tsv", home / "phantom_lut.tsv")
    text = SPECIES.read_text()
    new = text.replace(
        "lut: ../../tests/data/phantom_lut.tsv", f"lut: {TEMPLATEFLOW_TARGET}/phantom_lut.tsv"
    )
    assert new != text
    out.write_text(new)
    return out


@pytest.fixture(scope="module")
def runs(synthetic_bids, tmp_path_factory) -> dict[str, Path]:
    licence = _require_docker()
    base = tmp_path_factory.mktemp("container")
    home = _phantom_home(synthetic_bids, base / "templateflow")
    species = _container_species(home, base / "species_synthetic.yaml")
    outs = {"hmc": base / "out_hmc", "nohmc": base / "out_nohmc"}
    common = [
        "-i", IMAGE, "--nprocs", N_PROCS, "--omp-nthreads", OMP, "-w", str(base / "work"),
        "--species-file", str(species), "--templateflow-home", str(home),
        "--random-seed", "20260926", "-e", "ANTS_RANDOM_SEED", ANTS_SEED,
        "--fs-license-file", str(licence), "--no-update-check",
    ]  # fmt: skip
    bids = str(synthetic_bids)
    assert docker_main([bids, str(outs["hmc"]), "participant", *common, "--hmc", *OPTIONS]) == 0
    assert docker_main([bids, str(outs["nohmc"]), "participant", *common]) == 0
    return outs


def test_group_outputs(runs, synthetic_bids, tmp_path):
    out = tmp_path / "out_group"  # a copy: the file-set comparison above must not see it
    shutil.copytree(runs["hmc"], out)
    assert (
        docker_main([str(synthetic_bids), str(out), "group", "-i", IMAGE, "--no-update-check"])
        == 0
    )
    assert (out / "group.tsv").is_file() and (out / "group.html").is_file()


def test_dataset_description_names_the_image(runs):
    desc = json.loads((runs["hmc"] / "dataset_description.json").read_text())
    container = desc["GeneratedBy"][0]["Container"]
    assert container["Type"] == "docker" and container["Tag"].startswith("mathesong/monkeybiz:")
