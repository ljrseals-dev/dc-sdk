#!/usr/bin/env bash
# Read-only prerequisite and pin check for the independent Zero host build.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ZERO="$ROOT/zero"
MODE="${1:-build}"

die() { printf '[zero-host] ERROR: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "missing required tool: $1"; }

case "$MODE" in
  build) ;;
  --test) MODE=test ;;
  --iso) MODE=iso ;;
  *) die "usage: $0 [--test|--iso]" ;;
esac

[[ -d "$ZERO/.git" || -f "$ZERO/.git" ]] || die "Zero submodule is not initialized; run: git submodule update --init --recursive"
status="$(git -C "$ROOT" submodule status -- zero)" || die "unable to read Zero submodule status"
[[ "${status:0:1}" == " " ]] || die "Zero submodule is uninitialized or differs from its recorded pin: $status"

need git
need make
need nasm
need ld
need objcopy
need python3

printf '[zero-host] Zero pin: %s\n' "${status:1:40}"
nasm -v
ld --version | head -n 1
objcopy --version | head -n 1
python3 --version

if [[ "$MODE" == test ]]; then
  need qemu-system-x86_64
  python3 -c 'from PIL import Image' || die "Python Pillow is required for Zero QEMU verification"
  [[ -c /dev/kvm && -r /dev/kvm && -w /dev/kvm ]] || die "/dev/kvm is not readable and writable; QEMU test target requires KVM"
  grep -m1 -Eo 'avx2|fma|f16c' /proc/cpuinfo 2>/dev/null | sort -u || true
elif [[ "$MODE" == iso ]]; then
  need grub-mkrescue
  need xorriso
  need mformat
fi

printf '[zero-host] prerequisite check passed (%s mode). No build or VM was started.\n' "$MODE"
