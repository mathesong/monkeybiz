#!/usr/bin/env bash
# Build the monkeybiz image for a release and push it to Docker Hub.
#
# Usage: docker/build_and_push.sh [--no-push] [--allow-dirty]
#
#   --no-push      build and tag only
#   --allow-dirty  build even with uncommitted changes (the image would not match
#                  the commit recorded in its labels)
#
# The version is read from pyproject.toml. The image is tagged v<VERSION> and latest
# (IMAGE, default mathesong/monkeybiz) and both tags are pushed. Pushing needs
# `docker login` first. Run from anywhere; the build context is the repository root.

set -euo pipefail

IMAGE="${IMAGE:-mathesong/monkeybiz}"
PUSH=1
ALLOW_DIRTY=0
for arg in "$@"; do
  case "$arg" in
    --no-push) PUSH=0 ;;
    --allow-dirty) ALLOW_DIRTY=1 ;;
    -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

cd "$(dirname "${BASH_SOURCE[0]}")/.."

VERSION="$(sed -n 's/^version = "\(.*\)"$/\1/p' pyproject.toml | head -n 1)"
if [ -z "$VERSION" ]; then
  echo "could not read the version from pyproject.toml" >&2
  exit 1
fi
WRAPPER_VERSION="$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' wrapper/monkeybiz_docker/_version.py)"
if [ "$WRAPPER_VERSION" != "$VERSION" ]; then
  echo "version mismatch: pyproject.toml has $VERSION, wrapper/monkeybiz_docker/_version.py has $WRAPPER_VERSION" >&2
  exit 1
fi
if [ "$ALLOW_DIRTY" = 0 ] && [ -n "$(git status --porcelain)" ]; then
  echo "the working tree has uncommitted changes; commit them or pass --allow-dirty" >&2
  git status --short >&2
  exit 1
fi

TAG="v${VERSION}"
REVISION="$(git rev-parse HEAD)"
echo "Building ${IMAGE}:${TAG} (revision ${REVISION}) ..."
docker build -f docker/Dockerfile --platform linux/amd64 \
  --build-arg "MONKEYBIZ_DOCKER_TAG=${TAG}" \
  --build-arg "MONKEYBIZ_VERSION=${VERSION}" \
  --build-arg "GIT_REVISION=${REVISION}" \
  -t "${IMAGE}:${TAG}" .
docker tag "${IMAGE}:${TAG}" "${IMAGE}:latest"

if [ "$PUSH" = 0 ]; then
  echo "Built ${IMAGE}:${TAG} and ${IMAGE}:latest (not pushed)."
  exit 0
fi

docker push "${IMAGE}:${TAG}"
docker push "${IMAGE}:latest"

DIGEST="$(docker image inspect --format '{{join .RepoDigests "\n"}}' "${IMAGE}:${TAG}" \
  | grep "^${IMAGE}@" | head -n 1 || true)"
echo
echo "Pushed ${IMAGE}:${TAG} and ${IMAGE}:latest"
echo "Digest: ${DIGEST:-unknown}"
echo
echo "Now tag the release in git, if not done yet:"
echo "  git tag -a ${TAG} -m \"monkeybiz ${VERSION}\" ${REVISION} && git push origin ${TAG}"
