#!/usr/bin/env bash
# Copy the subset of FreeSurfer 7.4.1 that monkeybiz calls into a new folder.
#
# monkeybiz calls FreeSurfer only through PETPrep's head motion correction
# (init_pet_hmc_wf, run with --hmc): mri_convert (split_frames, convert_ref) and
# mri_robust_template (est_robust_hmc). Those are the only FreeSurfer commands; the
# other PETPrep PET workflows monkeybiz imports call no FreeSurfer tool. The subset is
# those two binaries plus their shared libraries (binary-subset.sh: only system
# libraries, recorded in SYSTEM_LIBS.txt), build-stamp.txt (Nipype and the monkeybiz
# report read the version from it), the setup scripts, the colour table and the
# licence texts. The licence key is never copied: users mount their own
# license.txt at run time (FS_LICENSE or $FREESURFER_HOME/license.txt).
#
# Usage: docker/freesurfer-trim.sh FREESURFER_HOME DEST
# Writes DEST/SUBSET.txt with every file kept and its size.

set -euo pipefail

FS_HOME="$(realpath "$1")"
DEST="$2"
BINARIES=(mri_convert mri_robust_template)
FILES=(build-stamp.txt FreeSurferEnv.sh SetUpFreeSurfer.sh FreeSurferColorLUT.txt)

bash "$(dirname "${BASH_SOURCE[0]}")/binary-subset.sh" "${FS_HOME}" "${DEST}" "${BINARIES[@]}"
for f in "${FILES[@]}"; do
  cp "${FS_HOME}/${f}" "${DEST}/${f}"
done
mkdir -p "${DEST}/docs"
cp "${FS_HOME}"/docs/license.*.txt "${DEST}/docs/"
if [[ -e "${DEST}/license.txt" ]]; then
  echo "freesurfer-trim: a licence key ended up in ${DEST}" >&2
  exit 1
fi
(cd "${DEST}" && find . -type f ! -name SUBSET.txt -printf '%s\t%p\n' | sort -k2) > "${DEST}/SUBSET.txt"
echo "freesurfer-trim: kept $(du -sh "${DEST}" | cut -f1) of $(du -sh "${FS_HOME}" | cut -f1)"
