#!/usr/bin/env bash
# Copy binaries and the shared libraries they need out of a software tree.
#
# Usage: docker/binary-subset.sh SRC_ROOT DEST_ROOT BINARY...
#   Copies SRC_ROOT/bin/BINARY to DEST_ROOT/bin/. For each library `ldd` reports
#   (ldd lists the full transitive closure): a library inside SRC_ROOT is copied to the
#   same place under DEST_ROOT with its symlinks (so an RPATH of $ORIGIN/../lib still
#   finds it); a library outside SRC_ROOT is a system library, recorded in
#   DEST_ROOT/SYSTEM_LIBS.txt for the final image to provide (its Dockerfile installs
#   them with apt and checks with ldd that nothing is missing). Fails if ldd reports a
#   library as not found.

set -euo pipefail

SRC="$(realpath "$1")"
DEST="$2"
shift 2
mkdir -p "${DEST}/bin"
touch "${DEST}/SYSTEM_LIBS.txt"

for name in "$@"; do
  bin="${SRC}/bin/${name}"
  [[ -x "${bin}" ]] || { echo "binary-subset: ${bin} not found" >&2; exit 1; }
  cp -L "${bin}" "${DEST}/bin/${name}"
  if ldd "${bin}" | grep -q "not found"; then
    ldd "${bin}" >&2
    exit 1
  fi
  ldd "${bin}" | awk '$2 == "=>" && $3 ~ /^\// {print $1, $3}' | while read -r soname path; do
    norm="$(realpath -s "${path}")"
    case "${norm}" in
      "${SRC}"/*)
        # Copy the real file and every symlink next to it that points at it: one file
        # can serve several sonames (conda's libblas.so.3 and liblapack.so.3 are both
        # OpenBLAS), and ldd lists such a file only once.
        rel="$(dirname "${norm#"${SRC}"/}")"
        real="$(realpath "${path}")"
        mkdir -p "${DEST}/${rel}"
        cp -n "${real}" "${DEST}/${rel}/"
        find "$(dirname "${real}")" -maxdepth 1 -type l | while read -r link; do
          if [[ "$(realpath "${link}")" == "${real}" ]]; then
            ln -sf "$(basename "${real}")" "${DEST}/${rel}/$(basename "${link}")"
          fi
        done
        ;;
      *)
        echo "${soname} ${norm}" >> "${DEST}/SYSTEM_LIBS.txt"
        ;;
    esac
  done
done
sort -u -o "${DEST}/SYSTEM_LIBS.txt" "${DEST}/SYSTEM_LIBS.txt"
echo "binary-subset: $* from ${SRC}"
(cd "${DEST}" && find . \( -type f -o -type l \) -printf '%s\t%p\t%l\n' | sort -k2)
