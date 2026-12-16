#!/usr/bin/env bash
# Build official KallistiOS dc-tool clients at immutable source commits.
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
SOURCE_ROOT="${DCLOAD_SOURCE_DIR:-$ROOT/build/dcload-src}"
BIN_DIR="${DC_TOOL_DIR:-$ROOT/build/dcload/bin}"
JOBS="${JOBS:-2}"
PKG_CONFIG="${PKG_CONFIG:-pkg-config}"
MAKE="${MAKE:-make}"
GIT="${GIT:-git}"

IP_REPO="https://github.com/KallistiOS/dcload-ip.git"
IP_COMMIT="91724ed0ace4e0e57646f4c6f156f6a52f1ca495"
SERIAL_REPO="https://github.com/KallistiOS/dcload-serial.git"
SERIAL_COMMIT="8e3fb2044b237cb7e8e592a55485ec4d047344e1"

die() { printf 'dc-tool build: ERROR: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "missing required host command: $1"; }

need "$GIT"
need "$MAKE"
need "${CC:-cc}"
need "$PKG_CONFIG"
"$PKG_CONFIG" --exists libelf || die "libelf development files not found; install libelf-dev or elfutils-libelf-devel"
ELF_LIBDIR="$("$PKG_CONFIG" --variable=libdir libelf)"
ELF_INCLUDEDIR="$("$PKG_CONFIG" --variable=includedir libelf)"
[[ -n "$ELF_LIBDIR" && -n "$ELF_INCLUDEDIR" ]] || die "pkg-config did not provide libelf include/library directories"

checkout_pinned() {
    local name="$1" url="$2" commit="$3" destination="$SOURCE_ROOT/$name"
    local fresh=0
    mkdir -p "$SOURCE_ROOT"
    if [[ ! -d "$destination/.git" ]]; then
        [[ ! -e "$destination" ]] || die "$destination exists but is not a Git checkout; move it aside"
        "$GIT" clone --no-checkout "$url" "$destination"
        fresh=1
    fi
    local origin head dirty
    origin="$("$GIT" -C "$destination" remote get-url origin)"
    [[ "$origin" == "$url" ]] || die "$destination origin mismatch: $origin"
    if [[ "$fresh" -eq 0 ]]; then
        dirty="$("$GIT" -C "$destination" status --porcelain --untracked-files=no)"
        [[ -z "$dirty" ]] || die "$destination has tracked local modifications; refusing to overwrite them"
    fi
    head="$("$GIT" -C "$destination" rev-parse HEAD 2>/dev/null || true)"
    if [[ "$fresh" -eq 1 || "$head" != "$commit" ]]; then
        "$GIT" -C "$destination" fetch --depth 1 origin "$commit"
        "$GIT" -C "$destination" checkout --detach "$commit"
    fi
    head="$("$GIT" -C "$destination" rev-parse HEAD)"
    [[ "$head" == "$commit" ]] || die "$name checkout mismatch: expected $commit, got $head"
    [[ -d "$destination/host-src/tool" ]] || die "$name checkout is missing host-src/tool; source tree was not populated"
}

build_client() {
    local name="$1" url="$2" commit="$3" binary="$4"
    checkout_pinned "$name" "$url" "$commit"
    printf '\n==> Building %s at %s\n' "$binary" "$commit"
    "$MAKE" -C "$SOURCE_ROOT/$name/host-src/tool" -j"$JOBS" install \
        HOSTCC="${CC:-cc}" \
        HOSTCFLAGS="${CFLAGS:--O2 -pipe}" \
        HOSTLDFLAGS="${LDFLAGS:-}" \
        ELFLIB="$ELF_LIBDIR" \
        ELFINCLUDE="$ELF_INCLUDEDIR" \
        TARGETCCVER=4 \
        TOOLINSTALLDIR="$BIN_DIR"
    [[ -x "$BIN_DIR/$binary" ]] || die "expected executable was not installed: $BIN_DIR/$binary"
    printf 'built: %s\n' "$BIN_DIR/$binary"
}

mkdir -p "$BIN_DIR" "$ROOT/build/dcload"
build_client dcload-ip "$IP_REPO" "$IP_COMMIT" dc-tool-ip
build_client dcload-serial "$SERIAL_REPO" "$SERIAL_COMMIT" dc-tool-ser

printf '\nBoth official host clients are available in: %s\n' "$BIN_DIR"
printf 'Add this directory to PATH or use make deploy-ip / make deploy-ser.\n'
# Persist exact upstream source revisions for deployment manifests.
metadata="$ROOT/build/dcload/tool-revisions.json"
metadata_tmp="$metadata.tmp"
printf '{\n  "dcload-ip": "%s",\n  "dcload-serial": "%s"\n}\n' "$IP_COMMIT" "$SERIAL_COMMIT" > "$metadata_tmp"
mv "$metadata_tmp" "$metadata"

printf 'Pinned commits: dcload-ip=%s dcload-serial=%s\\n' "$IP_COMMIT" "$SERIAL_COMMIT"
printf 'Revision metadata: %s\\n' "$metadata"
