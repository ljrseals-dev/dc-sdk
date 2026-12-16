#!/usr/bin/env bash
# Build official Dreamcast-side dcload loader binaries and CDI packages.
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
SOURCE_ROOT="${DCLOAD_SOURCE_DIR:-$ROOT/build/dcload-src}"
OUT_DIR="${DCLOAD_LOADER_DIR:-$ROOT/build/dcload-loaders}"
GIT="${GIT:-git}"; MAKE="${MAKE:-make}"; MKDCDISC="${MKDCDISC:-mkdcdisc}"
KOS_BASE="${KOS_BASE:-}"
IP_REPO="https://github.com/KallistiOS/dcload-ip.git"
IP_COMMIT="91724ed0ace4e0e57646f4c6f156f6a52f1ca495"
SERIAL_REPO="https://github.com/KallistiOS/dcload-serial.git"
SERIAL_COMMIT="8e3fb2044b237cb7e8e592a55485ec4d047344e1"
die(){ printf 'dcload loader build: ERROR: %s\n' "$*" >&2; exit 1; }
need(){ command -v "$1" >/dev/null 2>&1 || die "missing required command: $1"; }
need "$GIT"; need "$MAKE"; need "$MKDCDISC"; need sh-elf-gcc; need sh-elf-objcopy
[[ -n "$KOS_BASE" && -f "$KOS_BASE/Makefile.rules" ]] || die "set KOS_BASE to a configured KallistiOS checkout"
[[ -n "${KOS_CC_BASE:-}" ]] || die "load KOS environ.sh so KOS_CC_BASE identifies the SH-4 toolchain"
[[ -x "$KOS_BASE/utils/scramble/scramble" ]] || die "KOS scramble utility missing at $KOS_BASE/utils/scramble/scramble"
checkout_pinned(){
 local name="$1" url="$2" commit="$3" dest="$SOURCE_ROOT/$name" fresh=0 head dirty
 mkdir -p "$SOURCE_ROOT"
 if [[ ! -d "$dest/.git" ]]; then [[ ! -e "$dest" ]] || die "$dest exists but is not a Git checkout"; "$GIT" clone --no-checkout "$url" "$dest"; fresh=1; fi
 [[ "$("$GIT" -C "$dest" remote get-url origin)" == "$url" ]] || die "$dest origin mismatch"
 if [[ "$fresh" -eq 0 ]]; then dirty="$("$GIT" -C "$dest" status --porcelain --untracked-files=no)"; [[ -z "$dirty" ]] || die "$dest has tracked local modifications"; fi
 head="$("$GIT" -C "$dest" rev-parse HEAD 2>/dev/null || true)"
 if [[ "$fresh" -eq 1 || "$head" != "$commit" ]]; then "$GIT" -C "$dest" fetch --depth 1 origin "$commit"; "$GIT" -C "$dest" checkout --detach "$commit" >&2; fi
 [[ "$("$GIT" -C "$dest" rev-parse HEAD)" == "$commit" ]] || die "$name checkout mismatch"
 printf '%s\n' "$dest"
}
mkdir -p "$OUT_DIR"
IP_SRC="$(checkout_pinned dcload-ip "$IP_REPO" "$IP_COMMIT")"
SERIAL_SRC="$(checkout_pinned dcload-serial "$SERIAL_REPO" "$SERIAL_COMMIT")"
printf '==> Building dcload-ip Dreamcast target at %s\n' "$IP_COMMIT"
"$MAKE" -C "$IP_SRC/target-src" KOS_BASE="$KOS_BASE"
[[ -s "$IP_SRC/target-src/1st_read/1st_read.bin" && -s "$IP_SRC/target-src/1st_read/loader.elf" ]] || die "dcload-ip target artifacts missing"
printf '==> Building serial host-side LZO helper required by the target build\n'
"$MAKE" -C "$SERIAL_SRC/host-src/misc"
printf '==> Building dcload-serial Dreamcast target at %s\n' "$SERIAL_COMMIT"
"$MAKE" -C "$SERIAL_SRC/target-src" KOS_BASE="$KOS_BASE"
[[ -s "$SERIAL_SRC/target-src/1st_read/1st_read.bin" && -s "$SERIAL_SRC/target-src/1st_read/loader.elf" ]] || die "dcload-serial target artifacts missing"
mkdir -p "$OUT_DIR/ip" "$OUT_DIR/serial" "$OUT_DIR/ip/romdisk"
cp "$IP_SRC/target-src/1st_read/1st_read.bin" "$OUT_DIR/ip/1st_read.bin"
cp "$IP_SRC/target-src/1st_read/loader.elf" "$OUT_DIR/ip/loader.elf"
cp "$SERIAL_SRC/target-src/1st_read/1st_read.bin" "$OUT_DIR/serial/1st_read.bin"
cp "$SERIAL_SRC/target-src/1st_read/loader.elf" "$OUT_DIR/serial/loader.elf"
# These mkdcdisc invocations mirror the pinned upstream make-cdi Makefiles.
(cd "$IP_SRC/make-cdi" && "$MKDCDISC" -n dctoolip -e "$IP_SRC/target-src/1st_read/1st_read.bin" -N -o "$OUT_DIR/dcload-ip.cdi" -v 3 -m -d "$OUT_DIR/ip/romdisk")
(cd "$SERIAL_SRC/make-cdi" && "$MKDCDISC" -n dctoolserial -e "$SERIAL_SRC/target-src/1st_read/loader.elf" -N -o "$OUT_DIR/dcload-serial.cdi" -v 3 -m)
[[ -s "$OUT_DIR/dcload-ip.cdi" && -s "$OUT_DIR/dcload-serial.cdi" ]] || die "one or more CDI packages were not produced"
printf 'Built loader artifacts in %s\n' "$OUT_DIR"
printf 'dcload-ip=%s dcload-serial=%s\n' "$IP_COMMIT" "$SERIAL_COMMIT"
printf 'CDI packaging is not proof of boot or hardware acceptance.\n'
