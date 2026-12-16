#!/usr/bin/env bash
# dc-sdk setup and verification. Does not use sudo or change ownership.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KOS_BASE="${KOS_BASE:-$ROOT/kos}"
log() { printf '[setup] %s\n' "$*"; }
die() { printf '[setup] ERROR: %s\n' "$*" >&2; exit 1; }

for tool in git make; do
  command -v "$tool" >/dev/null 2>&1 || die "missing prerequisite: $tool"
done

log "checking declared submodules"
git -C "$ROOT" submodule update --init --recursive ||
  die "submodule initialization failed; check .gitmodules and committed gitlinks"

log "recording submodule pins"
bash "$ROOT/scripts/gen-submodule-lock.sh" ||
  die "submodule manifest reports missing or inconsistent gitlinks"

[[ -f "$KOS_BASE/environ.sh" ]] ||
  die "KOS environment not found at $KOS_BASE/environ.sh; initialize the KOS submodule or set KOS_BASE to an existing KOS checkout"

# Source KOS settings in a subshell; never mutate the caller's environment.
log "checking KOS build environment"
(
  source "$KOS_BASE/environ.sh"
  command -v sh-elf-gcc >/dev/null 2>&1 || {
    echo "ERROR: sh-elf-gcc is not on PATH after sourcing environ.sh" >&2
    exit 1
  }
  sh-elf-gcc --version | head -n 1
)

log "building KOS"
(
  source "$KOS_BASE/environ.sh"
  make -C "$KOS_BASE"
) || die "KOS build failed"

log "checking native KOS hello example"
HELLO="$KOS_BASE/examples/dreamcast/hello"
[[ -d "$HELLO" ]] || die "KOS hello example directory not found: $HELLO"
(
  source "$KOS_BASE/environ.sh"
  make -C "$HELLO"
) || die "KOS hello example failed to build"

log "setup checks completed"
log "No Dreamcast hardware deployment or console test was performed."
