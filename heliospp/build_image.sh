#!/usr/bin/env bash
# Rebuild the HELIOS++ tree and the Docker image the synthetic stands were scanned with.
#
#   heliospp/build_image.sh <dir> [image]      (default image name: helios-bench)
#
# 1. fetches upstream HELIOS++ at commit 6fca32ff (by its hash: the commit is on no upstream branch or tag),
#    with the upstream tags, so that setuptools_scm can derive a version;
# 2. applies helios_patch.diff (5 files: .dockerignore, CMakeLists.txt, pyproject.toml, the platform file with the
#    -90 deg scanner mount, and the Python binding; README.md of this folder lists what each change does);
# 3. adds the scanner definition and the scan scripts of this folder where the scanned tree had them
#    (scanner_custom.xml at the top, batch_scan.py and run_batch_scan.sh in scripts/);
# 4. builds the image with the upstream Dockerfile and environment-dev.yml (unchanged at 6fca32ff).
#
# The tree then equals the scanned one in every HELIOS++ source, build and data file the scans used, and
# scanner_custom.xml is the definition of the 73 scans (10 ns pulse). The image is not byte-identical to the one of the
# scans: the base image quay.io/jupyter/base-notebook:latest and the conda packages resolve to their current
# versions, and the version string differs (README.md of this folder).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIR="${1:?usage: build_image.sh <dir for the HELIOS++ tree> [image name]}"
IMAGE="${2:-helios-bench}"
URL="https://github.com/3dgeo-heidelberg/helios.git"
BASE="6fca32ff261ac961ae02761727bca4f6fb75cc98"

[[ -e "$DIR" ]] && { echo "$DIR exists: give a new folder" >&2; exit 2; }
git init -q "$DIR"
git -C "$DIR" remote add origin "$URL"
git -C "$DIR" fetch --tags origin "$BASE"
git -C "$DIR" checkout -q --detach "$BASE"
git -C "$DIR" apply "$HERE/helios_patch.diff"
cp "$HERE/scanner_custom.xml" "$DIR/scanner_custom.xml"
mkdir -p "$DIR/scripts"
cp "$HERE/scripts/batch_scan.py" "$HERE/scripts/run_batch_scan.sh" "$DIR/scripts/"
echo "HELIOS++ tree ready in $DIR ($(git -C "$DIR" describe --tags --always 2>/dev/null || echo "$BASE") + patch)"
docker build -t "$IMAGE" "$DIR"
echo "built image $IMAGE"
