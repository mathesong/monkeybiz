"""Verify a local TemplateFlow cache against the pinned template manifest.

This module has no import-time dependency on templateflow, nibabel or any other
monkeybiz code: it only reads local files and computes checksums, so it works
without network access and is safe to run inside the Docker build.

Usage:
    python verify.py [TEMPLATEFLOW_HOME]

If TEMPLATEFLOW_HOME is omitted, ``$TEMPLATEFLOW_HOME`` is used, falling back
to ``~/.cache/templateflow`` (templateflow's own default).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

MANIFEST_PATH = Path(__file__).resolve().parent / "MANIFEST.json"


def _sha256(path: Path) -> str:
    """Compute the sha256 hex digest of a file, reading it in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(tf_home: str | Path, manifest_path: str | Path = MANIFEST_PATH) -> list[str]:
    """Check every file listed in a template manifest against a TemplateFlow home.

    Args:
        tf_home: Path to the TemplateFlow home directory (for example
            ``~/.cache/templateflow``). Manifest paths are relative to this
            directory.
        manifest_path: Path to the MANIFEST.json describing the pinned
            template. Defaults to the manifest shipped next to this module.

    Returns:
        A list of human-readable problem strings, one per issue found
        (missing file, size mismatch, checksum mismatch, malformed manifest).
        Empty if every listed file is present and matches.
    """
    tf_home = Path(tf_home)
    manifest_path = Path(manifest_path)
    problems: list[str] = []

    try:
        manifest = json.loads(manifest_path.read_text())
    except FileNotFoundError:
        return [f"manifest not found: {manifest_path}"]
    except json.JSONDecodeError as exc:
        return [f"manifest is not valid JSON: {manifest_path} ({exc})"]

    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        problems.append(f"manifest has no 'files' entries: {manifest_path}")
        return problems

    for entry in files:
        rel_path = entry.get("path")
        expected_sha = entry.get("sha256")
        expected_bytes = entry.get("bytes")

        if not rel_path:
            problems.append(f"manifest entry missing 'path': {entry}")
            continue

        full_path = tf_home / rel_path
        if not full_path.is_file():
            problems.append(f"missing file: {rel_path}")
            continue

        actual_bytes = full_path.stat().st_size
        if expected_bytes is not None and actual_bytes != expected_bytes:
            problems.append(
                f"size mismatch: {rel_path} (expected {expected_bytes} bytes, "
                f"got {actual_bytes})"
            )
            # A size mismatch means the checksum will not match either; skip
            # the (potentially large) hash computation.
            continue

        if expected_sha is not None:
            actual_sha = _sha256(full_path)
            if actual_sha != expected_sha:
                problems.append(
                    f"checksum mismatch: {rel_path} (expected {expected_sha}, "
                    f"got {actual_sha})"
                )

    return problems


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point: print problems and return a process exit code."""
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        tf_home = Path(argv[0])
    else:
        tf_home = Path(os.environ.get("TEMPLATEFLOW_HOME", "~/.cache/templateflow"))
    tf_home = tf_home.expanduser()

    problems = verify_manifest(tf_home)
    if problems:
        print(f"{len(problems)} problem(s) found against {tf_home}:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    print(f"OK: manifest verified against {tf_home}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
