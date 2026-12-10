"""The output description of a run whose only subject waits for a surrogate T1w."""

from __future__ import annotations

import json
import multiprocessing
import shutil
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _clean_config():
    """Each test parses its own command line; restore the start method PETPrep changes."""
    from monkeybiz import config

    start_method = multiprocessing.get_start_method(allow_none=True)
    yield
    config.reset()
    multiprocessing.set_start_method(start_method, force=True)


def test_pass_one_description_names_the_waiting_subjects_species(synthetic_bids, tmp_path):
    """Pass 1 of a run whose only subject waits for a surrogate has no subject with
    anatomy; its description still records the waiting subject's species and template, so
    the donor pool of pass 2 reads this study's template (no existing description)."""
    from monkeybiz import config
    from monkeybiz.cli.parser import parse_args
    from monkeybiz.cli.run import _write_outputs_description, plan_run

    bids = Path(shutil.copytree(synthetic_bids, tmp_path / "target"))
    shutil.rmtree(bids / "sub-01/ses-01/anat")
    out = tmp_path / "out"
    parse_args([str(bids), str(out), "participant", "-w", str(tmp_path / "work"),
                "--surrogate-anat", "auto"])  # fmt: skip
    config.from_dict({}, init=("execution", "monkeybiz"))
    cfg = config.monkeybiz.layers
    plan, subject_cfgs = plan_run(cfg)
    assert [s.subject for s in plan.surrogate_pending] == ["01"]
    assert not subject_cfgs
    assert not (out / "dataset_description.json").exists()
    _write_outputs_description(cfg, plan, subject_cfgs)
    desc = json.loads((out / "dataset_description.json").read_text())
    assert desc["Species"] == "Macaca fascicularis"
    assert desc["Template"]["id"] == "NMT31Sym" and desc["Template"]["revision"]
