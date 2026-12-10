# syntax=docker/dockerfile:1
#
# monkeybiz container image.
#
# A purpose-built image: Ubuntu 22.04, one conda environment made from environment.yml
# (Python 3.12, ANTs 2.6.5 from conda-forge, PETPrep 0.0.10 and the pinned Python stack),
# and, with WITH_FREESURFER=1 (the default), only the FreeSurfer and FSL binaries that
# PETPrep's head motion correction calls (--hmc-engine freesurfer: mri_convert,
# mri_robust_template and fslmaths), copied with their shared libraries out of PETPrep
# 0.0.10's own image so that they are the builds PETPrep was released with. With
# WITH_FREESURFER=0 neither FreeSurfer nor FSL is in the image: head motion correction
# runs with the default ANTs engine (--hmc-engine ants) and no licence is ever needed.
# The pinned tpl-NMT31Sym is fetched and verified at build time; the container never
# needs network access. The FreeSurfer licence key is never in the image: mount yours at
# run time for the FreeSurfer engine (monkeybiz-docker --fs-license-file, or
# -v license.txt:/opt/freesurfer/license.txt:ro).
#
# Released images are published as mathesong/monkeybiz (tags v<VERSION> and latest),
# built and pushed by docker/build_and_push.sh. To build locally, from the repository
# root (see docs/containers.md):
#   docker build -f docker/Dockerfile --platform linux/amd64 -t monkeybiz:dev .
#   docker build -f docker/Dockerfile --platform linux/amd64 \
#     --build-arg WITH_FREESURFER=0 -t monkeybiz:dev-ants .

ARG PETPREP_IMAGE=ghcr.io/nipreps/petprep:0.0.10
ARG BASE_IMAGE=ubuntu:22.04
# 1: bundle the FreeSurfer and FSL subsets (both HMC engines work). 0: leave them out
# (the ANTs HMC engine only; 112 MB smaller, no FreeSurfer licence needed).
ARG WITH_FREESURFER=1

# ---- FreeSurfer and FSL subsets, cut out of PETPrep's image --------------------------
# (micromamba comes from this image too, whatever WITH_FREESURFER.)
FROM ${PETPREP_IMAGE} AS tools
ARG WITH_FREESURFER
COPY docker/binary-subset.sh docker/freesurfer-trim.sh /tmp/subset/
RUN mkdir -p /staging/opt \
 && if [ "${WITH_FREESURFER}" = 1 ]; then \
      bash /tmp/subset/freesurfer-trim.sh /opt/freesurfer /staging/opt/freesurfer \
      && bash /tmp/subset/binary-subset.sh /opt/conda/envs/petprep /staging/opt/fsl fslmaths \
      && cp /opt/conda/envs/petprep/LICENCE.FSL /staging/opt/fsl/ \
      && cat /staging/opt/freesurfer/SYSTEM_LIBS.txt /staging/opt/fsl/SYSTEM_LIBS.txt; \
    elif [ "${WITH_FREESURFER}" != 0 ]; then \
      echo "WITH_FREESURFER must be 0 or 1, not ${WITH_FREESURFER}" >&2; exit 1; \
    fi

# ---- monkeybiz ------------------------------------------------------------------------
FROM ${BASE_IMAGE}

# System libraries the FreeSurfer binaries link against (SYSTEM_LIBS.txt above; glibc,
# libstdc++, libgcc, zlib and libcrypt are already in the base image).
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates libgomp1 libgfortran5 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=tools /usr/bin/micromamba /usr/bin/micromamba
ENV MAMBA_ROOT_PREFIX=/opt/conda \
    MONKEYBIZ_ENV=/opt/conda/envs/monkeybiz

# The conda environment, exactly environment.yml. The ANTs licence is copied from the
# package cache before the cache is cleaned; static libraries are not needed at run time.
COPY environment.yml /tmp/monkeybiz-env/environment.yml
RUN micromamba create -y -p "${MONKEYBIZ_ENV}" -f /tmp/monkeybiz-env/environment.yml \
 && mkdir -p /opt/licenses/ants \
 && cp /opt/conda/pkgs/ants-2.6.5-*/info/licenses/COPYING.txt /opt/licenses/ants/ \
 && micromamba clean -y --all \
 && find "${MONKEYBIZ_ENV}" -name '*.a' -delete \
 && rm -rf /tmp/monkeybiz-env /root/.cache

ENV PATH="/opt/conda/envs/monkeybiz/bin:/opt/freesurfer/bin:/opt/fsl/bin:${PATH}" \
    HOME=/home/monkeybiz \
    NIPYPE_NO_ET=1 \
    TEMPLATEFLOW_HOME=/opt/templateflow \
    TEMPLATEFLOW_AUTOUPDATE=0

# TemplateFlow: tpl-NMT31Sym at the pinned manifest, only the files it lists (network
# at build time only). Before
# the FreeSurfer layers, so that both image variants share this (slow) layer.
COPY docker/fetch-templateflow.sh /tmp/tf/docker/fetch-templateflow.sh
COPY monkeybiz/data/templateflow/MANIFEST.json monkeybiz/data/templateflow/verify.py \
     /tmp/tf/monkeybiz/data/templateflow/
RUN bash /tmp/tf/docker/fetch-templateflow.sh --prune \
 && chmod -R a+rX "${TEMPLATEFLOW_HOME}" \
 && rm -rf /tmp/tf /root/.cache

# The FreeSurfer and FSL subsets (nothing with WITH_FREESURFER=0).
ARG WITH_FREESURFER
COPY --from=tools /staging/opt/ /opt/
# SUBJECTS_DIR: Nipype's FreeSurfer interfaces read it on construction (empty folder, as
# in PETPrep's image; monkeybiz runs no recon-all). The variables are harmless when the
# folders are absent (monkeybiz then reports no FreeSurfer or FSL version, and stops at
# once if --hmc-engine freesurfer is asked for).
ENV FREESURFER_HOME=/opt/freesurfer \
    SUBJECTS_DIR=/opt/freesurfer/subjects \
    FSLDIR=/opt/fsl \
    FSLOUTPUTTYPE=NIFTI_GZ \
    MONKEYBIZ_WITH_FREESURFER=${WITH_FREESURFER}
# Every external binary resolves all of its libraries and runs; without FreeSurfer,
# neither FreeSurfer nor FSL is anywhere in the image.
RUN if [ "${WITH_FREESURFER}" = 1 ]; then \
      mkdir -p "${SUBJECTS_DIR}" \
      && for b in /opt/freesurfer/bin/* /opt/fsl/bin/*; do \
           if ldd "$b" | grep "not found"; then echo "missing libraries: $b" >&2; exit 1; fi; \
         done \
      && mri_convert --version && mri_robust_template --version \
      && (fslmaths 2>&1 | grep -q "Usage: fslmaths") \
      && python -c "from nipype.interfaces import freesurfer as fs, fsl; \
fs.MRIConvert(); fs.RobustTemplate(); fsl.Smooth(); fsl.maths.Threshold()"; \
    else \
      test ! -e /opt/freesurfer && test ! -e /opt/fsl \
      && ! command -v mri_robust_template && ! command -v fslmaths; \
    fi \
 && antsRegistration --version

# monkeybiz itself (its dependencies are already pinned in the environment), then the
# licence notices.
COPY . /tmp/monkeybiz-src
RUN pip install --no-cache-dir --no-deps /tmp/monkeybiz-src \
 && pip check \
 && bash /tmp/monkeybiz-src/docker/collect-licenses.sh /tmp/monkeybiz-src \
 && monkeybiz --version \
 && test ! -e /opt/freesurfer/license.txt \
 && rm -rf /tmp/monkeybiz-src /root/.cache "${HOME}" \
 && mkdir -m 1777 "${HOME}"

# Recorded as GeneratedBy.Container in the derivatives' dataset_description.json; pass the
# tag you build with (docker/build_and_push.sh passes v<VERSION>).
ARG MONKEYBIZ_DOCKER_TAG=dev
ENV MONKEYBIZ_DOCKER_TAG=${MONKEYBIZ_DOCKER_TAG}
# For the OCI labels below (docker/build_and_push.sh passes both).
ARG MONKEYBIZ_VERSION=dev
ARG GIT_REVISION=unknown

WORKDIR /tmp
ENTRYPOINT ["/opt/conda/envs/monkeybiz/bin/monkeybiz"]

LABEL org.opencontainers.image.title="monkeybiz" \
      org.monkeybiz.with-freesurfer="${WITH_FREESURFER}" \
      org.opencontainers.image.description="PETPrep-compatible PET preprocessing for macaques" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${MONKEYBIZ_VERSION}" \
      org.opencontainers.image.revision="${GIT_REVISION}" \
      org.opencontainers.image.source="https://github.com/mathesong/monkeybiz" \
      org.opencontainers.image.url="https://github.com/mathesong/monkeybiz"
