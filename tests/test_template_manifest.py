"""Tests for the tpl-NMT31Sym manifest verification logic.

The default (fast) tests exercise ``verify_manifest`` against a temporary
directory with a hand-built manifest, one good file and one corrupted file, so
they need neither network access nor the actual TemplateFlow cache. The
``slow`` test checks the real MANIFEST.json against the real TemplateFlow
home and is skipped by default (see pyproject.toml's ``addopts``).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATEFLOW_DATA_DIR = REPO_ROOT / "monkeybiz" / "data" / "templateflow"
VERIFY_PY = TEMPLATEFLOW_DATA_DIR / "verify.py"
MANIFEST_PATH = TEMPLATEFLOW_DATA_DIR / "MANIFEST.json"


def _load_verify_module():
    """Import verify.py by path (it lives in a data dir, not a Python package)."""
    spec = importlib.util.spec_from_file_location("template_verify", VERIFY_PY)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


verify = _load_verify_module()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def fake_tf_home(tmp_path: Path) -> tuple[Path, Path]:
    """Build a tiny fake TemplateFlow home plus a matching manifest.

    Returns (tf_home, manifest_path). The manifest describes two files:
    a "good" one whose bytes match what is on disk, and a "corrupted" one
    whose recorded checksum and size no longer match the file on disk.
    """
    tf_home = tmp_path / "templateflow"
    template_dir = tf_home / "tpl-NMT31Sym"
    template_dir.mkdir(parents=True)

    good_bytes = b"good file contents"
    good_path = template_dir / "tpl-NMT31Sym_good.txt"
    good_path.write_bytes(good_bytes)

    corrupted_path = template_dir / "tpl-NMT31Sym_corrupted.txt"
    original_bytes = b"original contents recorded in the manifest"
    corrupted_path.write_bytes(b"different contents on disk")

    manifest = {
        "template": "NMT31Sym",
        "templateflow_version": "25.1.2",
        "fetched": "2026-09-26",
        "files": [
            {
                "path": "tpl-NMT31Sym/tpl-NMT31Sym_good.txt",
                "sha256": _sha256_bytes(good_bytes),
                "bytes": len(good_bytes),
            },
            {
                "path": "tpl-NMT31Sym/tpl-NMT31Sym_corrupted.txt",
                "sha256": _sha256_bytes(original_bytes),
                "bytes": len(original_bytes),
            },
            {
                "path": "tpl-NMT31Sym/tpl-NMT31Sym_missing.txt",
                "sha256": _sha256_bytes(b"never written"),
                "bytes": 13,
            },
        ],
    }
    manifest_path = tmp_path / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    return tf_home, manifest_path


def test_verify_manifest_reports_no_problems_when_everything_matches(tmp_path: Path) -> None:
    tf_home = tmp_path / "templateflow"
    template_dir = tf_home / "tpl-NMT31Sym"
    template_dir.mkdir(parents=True)

    good_bytes = b"good file contents"
    (template_dir / "tpl-NMT31Sym_good.txt").write_bytes(good_bytes)

    manifest = {
        "template": "NMT31Sym",
        "files": [
            {
                "path": "tpl-NMT31Sym/tpl-NMT31Sym_good.txt",
                "sha256": _sha256_bytes(good_bytes),
                "bytes": len(good_bytes),
            }
        ],
    }
    manifest_path = tmp_path / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest))

    problems = verify.verify_manifest(tf_home, manifest_path)
    assert problems == []


def test_verify_manifest_flags_missing_and_corrupted_files(
    fake_tf_home: tuple[Path, Path],
) -> None:
    tf_home, manifest_path = fake_tf_home
    problems = verify.verify_manifest(tf_home, manifest_path)

    assert len(problems) == 2
    joined = "\n".join(problems)
    assert "tpl-NMT31Sym_missing.txt" in joined
    assert "missing file" in joined
    assert "tpl-NMT31Sym_corrupted.txt" in joined
    assert "size mismatch" in joined or "checksum mismatch" in joined


def test_verify_manifest_missing_manifest_file(tmp_path: Path) -> None:
    tf_home = tmp_path / "templateflow"
    tf_home.mkdir()
    problems = verify.verify_manifest(tf_home, tmp_path / "does_not_exist.json")
    assert len(problems) == 1
    assert "manifest not found" in problems[0]


def test_verify_manifest_malformed_json(tmp_path: Path) -> None:
    tf_home = tmp_path / "templateflow"
    tf_home.mkdir()
    bad_manifest = tmp_path / "MANIFEST.json"
    bad_manifest.write_text("{not valid json")
    problems = verify.verify_manifest(tf_home, bad_manifest)
    assert len(problems) == 1
    assert "not valid JSON" in problems[0]


@pytest.mark.slow
def test_real_manifest_verifies_against_default_templateflow_home() -> None:
    """Requires tpl-NMT31Sym to actually be fetched into TEMPLATEFLOW_HOME."""
    tf_home = Path(os.environ.get("TEMPLATEFLOW_HOME", "~/.cache/templateflow")).expanduser()
    if not (tf_home / "tpl-NMT31Sym").is_dir():
        pytest.skip(f"tpl-NMT31Sym not fetched into {tf_home}")

    problems = verify.verify_manifest(tf_home, MANIFEST_PATH)
    assert problems == [], "\n".join(problems)
