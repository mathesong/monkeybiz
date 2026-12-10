#!/usr/bin/env bash
# Copy the licence and attribution texts of the software and data bundled in the
# monkeybiz image to /opt/licenses (docs/third-party-licenses.md lists them). The ANTs
# licence is copied from the conda package when the environment is created (the package
# cache is cleaned in the same step). Never copies a FreeSurfer licence key: users mount
# their own license.txt.
#
# Usage: docker/collect-licenses.sh SRC_DIR
#   SRC_DIR: the monkeybiz source tree (for LICENSE and the third-party table).

set -euo pipefail

SRC="$1"
OUT=/opt/licenses
SITE="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"

mkdir -p "${OUT}"/{monkeybiz,petprep,freesurfer,fsl,tpl-NMT31Sym}
cp "${SRC}/LICENSE" "${OUT}/monkeybiz/LICENSE"
cp "${SRC}/docs/third-party-licenses.md" "${OUT}/THIRD-PARTY.md"
cp "${SITE}"/petprep-*.dist-info/licenses/LICENSE "${OUT}/petprep/LICENSE"
# The FreeSurfer Software License Agreement and the notices of the code compiled into it,
# and FSL's licence (only when the image bundles them: WITH_FREESURFER=1).
if [[ -d "${FREESURFER_HOME:-/nonexistent}" ]]; then
  cp "${FREESURFER_HOME}"/docs/license.*.txt "${OUT}/freesurfer/"
  cp "${FSLDIR}/LICENCE.FSL" "${OUT}/fsl/LICENCE.FSL"
else
  rmdir "${OUT}/freesurfer" "${OUT}/fsl"
fi
cp "${TEMPLATEFLOW_HOME}/tpl-NMT31Sym/LICENSE" "${TEMPLATEFLOW_HOME}/tpl-NMT31Sym/README.md" \
  "${OUT}/tpl-NMT31Sym/"
test -s "${OUT}/ants/COPYING.txt"
echo "Python package licences: ${SITE}/*.dist-info/" > "${OUT}/python-packages.txt"

if find "${OUT}" -name 'license.txt' | grep -q .; then
  echo "collect-licenses: a license.txt ended up in ${OUT}" >&2
  exit 1
fi
find "${OUT}" -type f | sort
