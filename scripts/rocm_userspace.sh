#!/usr/bin/env bash
# Install the release policy's pinned ROCm userspace into a disposable Ubuntu
# 24.04 container: AMD's apt repository behind a checksum-pinned key, the exact
# HIP, hipRTC, hipBLAS and rocWMMA development packages, and the /opt/rocm links
# that AMD's per-GPU core packages (amdrocm-core-dev<version>-gfx*) create.
# Release builds and clean-install checks use it; it is not a user installer.
#
# Usage: rocm_userspace.sh <config/release/targets.json>
set -euo pipefail

policy=${1:?usage: rocm_userspace.sh <release policy JSON>}
pin() {
  python3 -c 'import json, sys
try:
    value = json.load(open(sys.argv[1]))["toolchain"]["rocm"][sys.argv[2]]
except (OSError, ValueError, KeyError) as error:
    sys.exit(f"{sys.argv[1]}: no toolchain.rocm.{sys.argv[2]} pin ({error!r})")
print(" ".join(value) if isinstance(value, list) else value)' "$policy" "$1"
}
version=$(pin version)
repository=$(pin apt_repository)
suite=$(pin apt_suite)
key_url=$(pin key_url)
key_sha=$(pin key_sha256)
read -r -a packages <<< "$(pin packages)"

export DEBIAN_FRONTEND=noninteractive
mkdir -p /etc/apt/keyrings
# The published key is ASCII-armored; apt reads armored keyrings by the .asc suffix.
curl -fsSL --connect-timeout 15 --max-time 120 --retry 3 "$key_url" -o /etc/apt/keyrings/amdrocm.asc
printf '%s  %s\n' "$key_sha" /etc/apt/keyrings/amdrocm.asc | sha256sum -c -
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/amdrocm.asc] $repository $suite main" > /etc/apt/sources.list.d/amdrocm.list
# Ubuntu's mirrors are sometimes caught mid-sync (an index of the wrong size, or
# one naming packages the pool does not serve yet): refresh and try again.
for attempt in 1 2 3 4; do
  if apt-get -o Acquire::Retries=3 -o Acquire::https::Timeout=30 update &&
    apt-get -o Acquire::Retries=3 -o Acquire::https::Timeout=30 install -y --no-install-recommends "${packages[@]}"; then
    break
  fi
  [ "$attempt" -lt 4 ] || exit 1
  echo "apt attempt $attempt failed; retrying in $((attempt * 45)) s" >&2
  sleep $((attempt * 45))
done

# The development packages install under /opt/rocm/core-<major.minor>. The
# archive's RPATH and the default ROCM_PATH use /opt/rocm/{lib,include}, as on
# a full AMD installation; .info/version is where release checks read the
# installed version.
core=/opt/rocm/core-${version%.*}
installed=$(cat "$core/.info/version" 2>/dev/null || true)
if [ "${installed%%-*}" != "$version" ]; then
  echo "expected ROCm $version under $core, found '${installed:-nothing}'" >&2
  exit 1
fi
for dir in .info bin include lib libexec share; do
  ln -sfn "$core/$dir" "/opt/rocm/$dir"
done
for header in hip/hip_runtime_api.h hip/hiprtc.h hipblas/hipblas.h rocwmma/rocwmma.hpp; do
  test -f "/opt/rocm/include/$header" || { echo "ROCm $version lacks $header" >&2; exit 1; }
done
