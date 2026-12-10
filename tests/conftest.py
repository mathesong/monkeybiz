"""Shared pytest fixtures for the monkeybiz test suite."""

import os
from pathlib import Path

import pytest

#: A PETPrep derivatives directory to check the output contract against: the contract
#: tests that use it skip when ``MONKEYBIZ_PETPREP_REFERENCE`` is unset or absent.
PETPREP_REFERENCE_VAR = "MONKEYBIZ_PETPREP_REFERENCE"


@pytest.fixture
def petprep_reference_dir() -> Path:
    """A PETPrep output directory (``$MONKEYBIZ_PETPREP_REFERENCE``), else skip."""
    path = os.environ.get(PETPREP_REFERENCE_VAR)
    if not path or not Path(path).is_dir():
        pytest.skip(f"{PETPREP_REFERENCE_VAR} not set to a PETPrep output directory")
    return Path(path)


@pytest.fixture
def monkeybiz_synthetic_dir() -> Path:
    """A monkeybiz output of the synthetic dataset, from ``$MONKEYBIZ_SYNTHETIC_OUT``.

    Skips when the variable is unset or the directory is absent (the end-to-end test
    checks its own fresh output directly; this fixture lets the contract tests run on a
    kept one).
    """
    path = os.environ.get("MONKEYBIZ_SYNTHETIC_OUT")
    if not path or not Path(path).is_dir():
        pytest.skip("MONKEYBIZ_SYNTHETIC_OUT not set to a monkeybiz output directory")
    return Path(path)


@pytest.fixture(scope="session")
def synthetic_bids(tmp_path_factory) -> Path:
    """Build the synthetic PET-BIDS dataset once per session; treat it as read-only."""
    from tests.make_synthetic import make_synthetic

    root = tmp_path_factory.mktemp("synthetic") / "bids"
    make_synthetic(root, seed=0)
    return root
