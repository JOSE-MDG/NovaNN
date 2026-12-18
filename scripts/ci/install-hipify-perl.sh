#!/usr/bin/env bash
# Install hipify-perl for the HIP GPU simulator jobs.
#
# NovaNN generates its HIP kernels from the CUDA sources at build time
# (tools/hipify/hipify_kernel.py), and every HIP configure requires the
# hipify-perl translator (cmake/Modules/NovaNNHIP.cmake). The
# setup-pantheonsim action extracts only the compiler side of ROCm
# (hipcc, hip-dev, rocm-llvm, rocm-device-libs, rocm-core, hsa-rocr-dev),
# and none of those packages carries the translator: AMD ships hipify-perl
# inside hipify-clang, whose only dependency is rocm-core.
#
# Source: https://repo.radeon.com/rocm/apt/ (hipify-clang package)
#
# Usage: scripts/ci/install-hipify-perl.sh

set -Eeuo pipefail

target="/opt/rocm/bin/hipify-perl"

if [[ -e "$target" ]]; then
    echo "hipify-perl is already in place: $target"
    "$target" --help > /dev/null
    exit 0
fi

dir="$(mktemp -d)"
trap 'rm -rf "$dir"' EXIT

(cd "$dir" && apt-get download hipify-clang)
for deb in "$dir"/*.deb; do
    sudo dpkg-deb -x "$deb" /
done

if [[ ! -e "$target" ]]; then
    echo "hipify-perl was not found at $target after extracting hipify-clang" >&2
    exit 1
fi

"$target" --help > /dev/null
echo "Installed hipify-perl: $target"
