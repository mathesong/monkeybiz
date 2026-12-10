#!/usr/bin/env bash
# Build the monkeybiz-docker wrapper and upload it to PyPI (or TestPyPI with --test).
#
# Usage: wrapper/publish.sh [--test]
#
# Needs: pip install build twine
# and a PyPI API token, either in ~/.pypirc or in the environment:
#   TWINE_USERNAME=__token__ TWINE_PASSWORD=pypi-... wrapper/publish.sh
# (a TestPyPI token for --test).
#
# Refuses when the wrapper version (wrapper/monkeybiz_docker/_version.py) differs from
# the monkeybiz version (pyproject.toml), or when that version is already on the index.
# The distributions are built in a fresh temporary folder, never in the source tree.

set -euo pipefail

INDEX=pypi
for arg in "$@"; do
  case "$arg" in
    --test) INDEX=testpypi ;;
    -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

WRAPPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$WRAPPER_DIR")"
PYTHON="${PYTHON:-python3}"

VERSION="$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' "$WRAPPER_DIR/monkeybiz_docker/_version.py")"
ROOT_VERSION="$(sed -n 's/^version = "\(.*\)"$/\1/p' "$REPO_ROOT/pyproject.toml" | head -n 1)"
if [ -z "$VERSION" ] || [ "$VERSION" != "$ROOT_VERSION" ]; then
  echo "version mismatch: wrapper has '$VERSION', pyproject.toml has '$ROOT_VERSION'" >&2
  exit 1
fi

if [ "$INDEX" = testpypi ]; then
  JSON_URL="https://test.pypi.org/pypi/monkeybiz-docker/${VERSION}/json"
else
  JSON_URL="https://pypi.org/pypi/monkeybiz-docker/${VERSION}/json"
fi
STATUS="$(curl -s -o /dev/null -w '%{http_code}' "$JSON_URL" || true)"
if [ "$STATUS" = 200 ]; then
  echo "monkeybiz-docker ${VERSION} is already on ${INDEX}; bump the version first" >&2
  exit 1
elif [ "$STATUS" != 404 ]; then
  echo "could not ask ${INDEX} whether ${VERSION} exists (HTTP ${STATUS:-none})" >&2
  exit 1
fi

DIST="$(mktemp -d)"
trap 'rm -rf "$DIST"' EXIT
"$PYTHON" -m build --sdist --wheel --outdir "$DIST" "$WRAPPER_DIR"
"$PYTHON" -m twine check --strict "$DIST"/*
"$PYTHON" -m twine upload --repository "$INDEX" "$DIST"/*

echo
echo "Uploaded monkeybiz-docker ${VERSION} to ${INDEX}."
if [ "$INDEX" = testpypi ]; then
  echo "Try it: pip install -i https://test.pypi.org/simple/ monkeybiz-docker==${VERSION}"
fi
