#!/usr/bin/env bash
# Fetch tpl-NMT31Sym into $TEMPLATEFLOW_HOME and verify it against the pinned
# manifest. Run once at container build time, so that the running container never
# needs network access to TemplateFlow.
#
# Usage: docker/fetch-templateflow.sh [--prune]
#   --prune  delete every file of the template that the manifest does not list, so that
#            only the bundled files remain (the image build uses this; do not use it on
#            a TemplateFlow folder you share with other tools)
# Requires: the monkeybiz Python environment (templateflow installed) active.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TEMPLATEFLOW_HOME="${TEMPLATEFLOW_HOME:-$HOME/.cache/templateflow}"
PRUNE=0
case "${1:-}" in
  --prune) PRUNE=1 ;;
  "") ;;
  *) echo "unknown argument: $1" >&2; exit 2 ;;
esac

echo "Fetching tpl-NMT31Sym into ${TEMPLATEFLOW_HOME} ..."
python3 -c "
import templateflow.api as tfapi
tfapi.get('NMT31Sym')
"

# TemplateFlow fetches the whole template. Only the files in the manifest are bundled:
# with --prune, remove the rest.
if [ "$PRUNE" = 1 ]; then
echo "Removing files that are not in the manifest ..."
python3 - "${TEMPLATEFLOW_HOME}" "${REPO_ROOT}/monkeybiz/data/templateflow/MANIFEST.json" <<'PY'
import json
import sys
from pathlib import Path

home, manifest = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
keep = {entry["path"] for entry in manifest["files"]}
for path in sorted((home / ("tpl-" + manifest["template"])).rglob("*")):
    if (path.is_file() or path.is_symlink()) and str(path.relative_to(home)) not in keep:
        print(f"  removed {path.relative_to(home)}")
        path.unlink()
PY
fi

echo "Verifying against ${REPO_ROOT}/monkeybiz/data/templateflow/MANIFEST.json ..."
python3 "${REPO_ROOT}/monkeybiz/data/templateflow/verify.py" "${TEMPLATEFLOW_HOME}"
