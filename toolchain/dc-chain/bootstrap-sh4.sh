#!/usr/bin/env bash
# Build the SH-4 toolchain from the KOS-pinned dc-chain stable profile.
set -euo pipefail

KOS_BASE="${KOS_BASE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../kos" && pwd)}"
KOS_COMMIT="b98aac9e9c4feccf896642d0986ff2d0e9e3d13a"
KOS_CC_BASE="${KOS_CC_BASE:-/opt/toolchains/dc/sh-elf}"
JOBS="${JOBS:-2}"

command -v git >/dev/null
command -v make >/dev/null
command -v sha256sum >/dev/null
test -f "$KOS_BASE/utils/dc-chain/Makefile"
actual_commit="$(git -C "$KOS_BASE" rev-parse HEAD)"
if [[ "$actual_commit" != "$KOS_COMMIT" ]]; then
    echo "error: KOS commit $actual_commit does not match pinned $KOS_COMMIT" >&2
    exit 2
fi

echo "Building KallistiOS dc-chain stable SH-4 toolchain"
echo "KOS_BASE=$KOS_BASE"
echo "KOS_COMMIT=$actual_commit"
echo "KOS_CC_BASE=$KOS_CC_BASE"
echo "JOBS=$JOBS"
make -C "$KOS_BASE/utils/dc-chain" build toolchain_profile=stable makejobs="$JOBS"

export PATH="$KOS_CC_BASE/bin:$PATH"
command -v sh-elf-gcc >/dev/null
version="$(sh-elf-gcc -dumpfullversion -dumpversion)"
if [[ "$version" != "13.2.0" ]]; then
    echo "error: expected SH GCC 13.2.0, got $version" >&2
    exit 3
fi
sh-elf-gcc --version
sh-elf-gcc -dumpmachine
for tool in sh-elf-gcc sh-elf-g++ sh-elf-ar sh-elf-objcopy sh-elf-size sh-elf-objdump; do
    path="$(command -v "$tool")"
    printf '%s ' "$tool"
    sha256sum "$path"
done
