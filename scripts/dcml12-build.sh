#!/usr/bin/env bash
set -Eeuo pipefail
IFS=$'\n\t'
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
KOS_COMMIT=b98aac9e9c4feccf896642d0986ff2d0e9e3d13a
MODEL_SHA=13f4516ea350fb8bdba290fd867f286d61ca0a62441f33753b8a07f7295a0b8d
FLYCAST_SHA=5b9f8a636a6acb8446bc78fe96650d8cb8233ac9f8ce69665dab3f39a1cbaae1
BRANCH=feat/dc-ml-12-r6-5-kos-build-acceptance
ART=artifacts; LOG=$ART/logs; REPORT=$ART/build-report.json
JOBS=2; OFFLINE=0; SKIP_EMULATOR=0; KEEP_GOING=0; YES=0; ACTION=; FAIL=0; BLOCKED=0
CURRENT_STAGE=setup
mkdir -p "$LOG" "$ART/toolchain" "$ART/kallistiOS" "$ART/original-demo" "$ART/dcml12-neural-demo" "$ART/training" "$ART/deployment"
: > "$ART/stages.tsv"
usage() {
cat <<'EOF'
Usage: ./scripts/dcml12-build.sh ACTION [options]
Actions: --help --check-dependencies --install-dependencies --bootstrap-toolchain
         --build-kos --build-original --build-neural --test --sanitize
         --evaluate --emulate --package --full
Options: --jobs N --offline --skip-emulator --keep-going --yes
EOF
}
log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
write_report() {
 python3 - "$REPORT.tmp" "$ART/stages.tsv" "$FAIL" "$BLOCKED" <<'PY'
import json,pathlib,sys
out,source,failed,blocked=sys.argv[1:]
rows=[]
for line in pathlib.Path(source).read_text().splitlines():
 f=line.split("\t")
 if len(f)==5: rows.append({"id":f[0],"name":f[1],"status":f[2],"exit_code":int(f[3]),"duration_seconds":int(f[4])})
status="FAIL" if int(failed) else ("BLOCKED" if int(blocked) else "PASS")
pathlib.Path(out).write_text(json.dumps({"milestone":"DC-ML-12-R6.5","repository":"ljrseals-dev/dc-sdk","branch":"feat/dc-ml-12-r6-5-kos-build-acceptance","overall_status":status,"stages":rows},indent=2)+"\n")
PY
 mv -f "$REPORT.tmp" "$REPORT"
}
trap 'rc=$?; log "ERROR stage=$CURRENT_STAGE line=$LINENO exit=$rc"; exit "$rc"' ERR
trap 'rc=$?; if (( rc != 0 )); then write_report; fi' EXIT
record() { printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" >> "$ART/stages.tsv"; }
stage() {
 id=$1; name=$2; shift 2; CURRENT_STAGE=$id-$name; start=$(date +%s); log "START $CURRENT_STAGE"
 if bash -c 'set -Eeuo pipefail; "$@"' dcml12-stage "$@" > "$LOG/$id.log" 2>&1; then rc=0; status=PASS; else rc=$?; if test "$rc" = 125; then status=BLOCKED; BLOCKED=1; else status=FAIL; FAIL=1; fi; fi
 cat "$LOG/$id.log"; elapsed=$(( $(date +%s)-start )); record "$id" "$name" "$status" "$rc" "$elapsed"; log "$status $CURRENT_STAGE"
 return "$rc"
}
blocked() { record "$1" "$2" BLOCKED 125 0; BLOCKED=1; }
notrun() { record "$1" "$2" "NOT RUN" 0 0; }
has() { command -v "$1" >/dev/null 2>&1; }
deps() {
 missing=0
 for x in bash git make gcc cc python3 perl autoconf automake libtoolize bison flex makeinfo sha256sum; do
  if has "$x"; then echo "FOUND $x: $(command -v "$x")"; else echo "MISSING $x"; missing=1; fi
 done
 for x in gmp mpfr zlib libpng; do
  if has pkg-config && pkg-config --exists "$x"; then echo "FOUND $x $(pkg-config --modversion "$x")"; else echo "MISSING/UNVERIFIED $x"; missing=1; fi
 done
 python3 -c "import numpy" || { echo "MISSING Python NumPy"; missing=1; }
 for x in png.h zlib.h gmp.h mpfr.h mpc.h; do
  if printf '#include <%s>\n' "$x" | cc -x c -fsyntax-only - >/dev/null 2>&1; then echo "FOUND $x"; else echo "MISSING $x"; missing=1; fi
 done
 if test "$SKIP_EMULATOR" = 1; then echo "Xvfb check NOT RUN (--skip-emulator)"; elif has Xvfb || test -n "$(printenv DISPLAY || echo '')"; then echo "FOUND Xvfb/display"; else echo "MISSING Xvfb/display"; missing=1; fi
 printf '{"missing_or_unverified":%s,"checked_at":"%s"}\n' "$missing" "$(date -u +%FT%TZ)" > "$ART/toolchain/dependency-report.json"
 if test "$missing" = 1; then return 125; fi
 return 0
}
install_deps() {
 test "$OFFLINE" = 0 || { echo "offline prohibits installation"; return 2; }
 if test "$YES" != 1; then read -r -p "Install system dependencies with sudo? [y/N] " answer; case "$answer" in y|Y|yes|YES) ;; *) echo "declined"; return 2;; esac; fi
 if has dnf; then sudo dnf install -y git make gcc gcc-c++ python3 perl autoconf automake libtool bison flex texinfo gmp-devel mpfr-devel libmpc-devel zlib-devel libpng-devel xorg-x11-server-Xvfb xauth
 elif has apt-get; then sudo apt-get update && sudo apt-get install -y git build-essential cmake python3 perl autoconf automake libtool-bin bison flex texinfo libgmp-dev libmpfr-dev libmpc-dev zlib1g-dev libpng-dev xvfb xauth pkg-config
 else echo "Unsupported package manager"; return 2; fi
}
repo_verify() {
 test -f .gitmodules && test -f SUBMODULES.lock
 test "$(git branch --show-current)" = "$BRANCH"
 echo "HEAD=$(git rev-parse HEAD)"; git status --short
}
branch_verify() { git merge-base --is-ancestor 8e850346bb3b66bc6e8c9086c41a7df741e30897 HEAD; }
submodule_verify() {
 test "$(git ls-tree HEAD kos | awk '{print $3}')" = "$KOS_COMMIT"
 test -e kos/.git
 test "$(git -C kos rev-parse HEAD)" = "$KOS_COMMIT"
}
configure_kos_env() {
 KOS_BASE="$ROOT/kos"; KOS_CC_BASE=/opt/toolchains/dc/sh-elf
 DC_ARM_BASE=/opt/toolchains/dc/arm-eabi; DC_TOOLS_BASE=/opt/toolchains/dc/bin
 KOS_SUBARCH="${KOS_SUBARCH:-pristine}"
 export KOS_BASE KOS_CC_BASE DC_ARM_BASE DC_TOOLS_BASE KOS_SUBARCH
 sample="$KOS_BASE/doc/environ.sh.sample"
 test -s "$sample" || { echo "missing pinned KallistiOS environment template: $sample"; return 1; }
 cp "$sample" "$KOS_BASE/environ.sh"
 sed -i \
  -e "s|^export KOS_BASE=.*|export KOS_BASE=\"$KOS_BASE\"|" \
  -e "s|^export KOS_CC_BASE=.*|export KOS_CC_BASE=\"$KOS_CC_BASE\"|" \
  -e "s|^export DC_ARM_BASE=.*|export DC_ARM_BASE=\"$DC_ARM_BASE\"|" \
  -e "s|^export DC_TOOLS_BASE=.*|export DC_TOOLS_BASE=\"$DC_TOOLS_BASE\"|" \
  "$KOS_BASE/environ.sh"
 source "$KOS_BASE/environ.sh"
 export PATH="$KOS_CC_BASE/bin:$PATH"
 test "$KOS_ARCH" = dreamcast
 test "$KOS_CC_PREFIX" = sh-elf
 test "$KOS_SH4_PRECISION" = -m4-single
 test "$KOS_SUBARCH" = pristine -o "$KOS_SUBARCH" = naomi
 if test -x "$DC_ARM_CC"; then
  ARM7_BUILD_MODE=compiler
  ARM7_COMPILER_VERSION="$("$DC_ARM_CC" -dumpfullversion -dumpversion)"
  ARM7_BINUTILS_VERSION="$("$DC_ARM_BASE/bin/$DC_ARM_PREFIX-ld" --version | sed -n '1p')"
  test "$ARM7_COMPILER_VERSION" = 8.5.0 || { echo "expected ARM7 GCC 8.5.0, got $ARM7_COMPILER_VERSION"; return 1; }
  printf '%s\n' "$ARM7_BINUTILS_VERSION" | grep -Eq 'GNU ld .* 2\.43
}
bootstrap() {
 KOS_BASE="$ROOT/kos"; KOS_CC_BASE=/opt/toolchains/dc/sh-elf
 export KOS_BASE KOS_CC_BASE JOBS
 profile="$KOS_BASE/utils/dc-chain/profiles/profile.stable.mk"
 test -s "$profile" || { echo "pinned dc-chain stable profile missing: $profile"; return 1; }
 grep -Fxq 'sh_binutils_ver=2.43' "$profile" || { echo "stable profile Binutils pin mismatch"; return 1; }
 grep -Fxq 'sh_gcc_ver=13.2.0' "$profile" || { echo "stable profile GCC pin mismatch"; return 1; }
 grep -Fxq 'newlib_ver=4.3.0.20230120' "$profile" || { echo "stable profile Newlib pin mismatch"; return 1; }
 grep -Fxq 'arm_binutils_ver=2.43' "$profile" || { echo "stable profile ARM Binutils pin mismatch"; return 1; }
 grep -Fxq 'arm_gcc_ver=8.5.0' "$profile" || { echo "stable profile ARM GCC pin mismatch"; return 1; }
 toolchain_ready=1
 for tool in sh-elf-gcc sh-elf-g++ sh-elf-ld sh-elf-ar sh-elf-nm sh-elf-readelf sh-elf-objdump sh-elf-size; do
  test -x "$KOS_CC_BASE/bin/$tool" || toolchain_ready=0
 done
 if test "$toolchain_ready" = 1; then
  test "$("$KOS_CC_BASE/bin/sh-elf-gcc" -dumpfullversion -dumpversion)" = 13.2.0 || toolchain_ready=0
  test "$("$KOS_CC_BASE/bin/sh-elf-gcc" -dumpmachine)" = sh-elf || toolchain_ready=0
  printf '%s\n' "$("$KOS_CC_BASE/bin/sh-elf-ld" --version | sed -n '1p')" | grep -Eq 'GNU ld .* 2\.43
 configure_kos_env
 gcc_version="$(sh-elf-gcc -dumpfullversion -dumpversion)"
 target="$(sh-elf-gcc -dumpmachine)"
 ld_version="$(sh-elf-ld --version | sed -n '1p')"
 test "$gcc_version" = 13.2.0 || { echo "expected GCC 13.2.0, got $gcc_version"; return 1; }
 test "$target" = sh-elf || { echo "expected sh-elf target, got $target"; return 1; }
 printf '%s\n' "$ld_version" | grep -Eq 'GNU ld .* 2\.43$' || { echo "expected Binutils 2.43, got: $ld_version"; return 1; }
 for t in sh-elf-gcc sh-elf-g++ sh-elf-ld sh-elf-ar sh-elf-nm sh-elf-readelf sh-elf-objdump sh-elf-size; do
  tool_path="$(command -v "$t")"; test -x "$tool_path"; printf '%s ' "$t"; sha256sum "$tool_path"
 done > "$ART/toolchain/toolchain-manifest.txt"
 sh-elf-gcc --version > "$ART/toolchain/gcc-version.txt"
 sh-elf-ld --version > "$ART/toolchain/binutils-version.txt"
 sh-elf-gcc -dumpmachine > "$ART/toolchain/target-triplet.txt"
 sh-elf-gcc -print-multi-lib > "$ART/toolchain/multilibs.txt"
 sh-elf-gcc -print-multi-directory > "$ART/toolchain/selected-multilib.txt"
 sh-elf-gcc -m4-single -print-multi-directory > "$ART/toolchain/selected-m4-single-multilib.txt"
 test "$(cat "$ART/toolchain/selected-m4-single-multilib.txt")" = "." || { echo "KOS m4-single ABI did not select the default multilib"; return 1; }
 grep -q 'm4-single-only' "$ART/toolchain/multilibs.txt" || { echo "m4-single-only alternate multilib unavailable"; return 1; }
 mkdir -p "$ART/toolchain/sh4-smoke-test"
 smoke="$ART/toolchain/sh4-smoke-test"
 printf '#include <stdint.h>\nvolatile uint32_t dcml12_sh4_smoke_value=0x12345678u;\nuint32_t dcml12_sh4_smoke_test(uint32_t x){return x^dcml12_sh4_smoke_value;}\n' > "$smoke/smoke-test.c"
 IFS=' ' read -r -a sh4_flags <<< "$KOS_CFLAGS"
 printf '%q ' "$KOS_CC" "\${sh4_flags[@]}" -std=c11 -Wall -Wextra -Werror -c "$smoke/smoke-test.c" -o "$smoke/smoke-test.o" > "$smoke/compiler-command.txt"
 printf '\n' >> "$smoke/compiler-command.txt"
 "$KOS_CC" "\${sh4_flags[@]}" -std=c11 -Wall -Wextra -Werror -c "$smoke/smoke-test.c" -o "$smoke/smoke-test.o"
 sh-elf-readelf -h "$smoke/smoke-test.o" > "$smoke/elf-header.txt"
 grep -Eq 'Machine:.*SuperH' "$smoke/elf-header.txt"
 grep -Eiq 'Flags:.*sh4' "$smoke/elf-header.txt"
 sh-elf-readelf -S "$smoke/smoke-test.o" > "$smoke/elf-sections.txt"
 sh-elf-readelf -s "$smoke/smoke-test.o" > "$smoke/elf-symbols.txt"
 sh-elf-readelf -A "$smoke/smoke-test.o" > "$smoke/abi-attributes.txt"
 sh-elf-objdump -d "$smoke/smoke-test.o" > "$smoke/disassembly.txt"
 sh-elf-size "$smoke/smoke-test.o" > "$smoke/object-size.txt"
 test -s "$smoke/disassembly.txt"
 grep -q '<dcml12_sh4_smoke_test>' "$smoke/disassembly.txt"
 grep -q 'dcml12_sh4_smoke_test' "$smoke/elf-symbols.txt"
 grep -q 'dcml12_sh4_smoke_value' "$smoke/elf-symbols.txt"
 sha256sum "$smoke/smoke-test.o" > "$smoke/object.sha256"
 libc="$("$KOS_CC" "${sh4_flags[@]}" -print-file-name=libc.a)"
 test -s "$libc" || { echo "Newlib libc archive missing: $libc"; return 1; }
 sh-elf-objdump -f "$libc" > "$ART/toolchain/newlib-libc-object-formats.txt"
 grep -q 'architecture: sh' "$ART/toolchain/newlib-libc-object-formats.txt" || { echo "Newlib archive has no SH objects"; return 1; }
 printf '%s\n' "$libc" > "$ART/toolchain/newlib-libc-path.txt"
 sha256sum "$libc" > "$ART/toolchain/newlib-libc.sha256"
 printf '4.3.0.20230120\n' > "$ART/toolchain/newlib-version.txt"
 python3 - "$ART/toolchain/sh4-smoke-test/verification-report.json" "$gcc_version" "$ld_version" "$target" "$libc" "$smoke/smoke-test.o" "$profile" "$ART/toolchain/toolchain-manifest.txt" <<'PY'
import hashlib,json,pathlib,subprocess,sys
out,gcc,binutils,target,libc,obj,profile,manifest=sys.argv[1:]
def sha(path): return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
tools={}
for line in pathlib.Path(manifest).read_text().splitlines():
    fields=line.split()
    if len(fields)==3:
        tools[fields[0]]={"sha256":fields[1],"path":fields[2]}
p=pathlib.Path(out)
data={"status":"PASS","gcc":gcc,"binutils":binutils,"target":target,
 "newlib_version":"4.3.0.20230120","stable_profile":str(pathlib.Path(profile).resolve()),
 "newlib_libc":str(pathlib.Path(libc).resolve()),"newlib_libc_sha256":sha(libc),
 "tool_binaries":tools,
 "smoke_object":str(pathlib.Path(obj).resolve()),"smoke_object_sha256":sha(obj),
 "smoke_object_bytes":pathlib.Path(obj).stat().st_size,
 "elf_header":subprocess.check_output(["sh-elf-readelf","-h",obj],text=True),
 "multilibs":subprocess.check_output(["sh-elf-gcc","-print-multi-lib"],text=True),
 "m4_single_multilib":subprocess.check_output(["sh-elf-gcc","-m4-single","-print-multi-directory"],text=True).strip()}
p.write_text(json.dumps(data,indent=2)+"\n")
PY
 cp "$ART/toolchain/sh4-smoke-test/verification-report.json" "$ART/toolchain/toolchain-report.json"
}
kos_build() {
 configure_kos_env
 test "$(git -C "$KOS_BASE" rev-parse HEAD)" = "$KOS_COMMIT"
 make -C "$KOS_BASE" -j"$JOBS" 2>&1 | tee "$ART/kallistiOS/kos-build.log"
 arm_dir="$KOS_BASE/kernel/arch/dreamcast/sound/arm"
 test -s "$arm_dir/stream.drv" || { echo "KallistiOS AICA/ARM7 firmware output missing"; return 1; }
 if test -x "$DC_ARM_CC"; then
  arm_mode=compiler
  arm_version="$("$DC_ARM_CC" -dumpfullversion -dumpversion)"
  arm_source_sha256=NOT_APPLICABLE
 else
  arm_mode=prebuilt-firmware
  arm_version=NOT_AVAILABLE
  cmp "$arm_dir/stream.drv.prebuilt" "$arm_dir/stream.drv"
  arm_source_sha256="$(sha256sum "$arm_dir/stream.drv.prebuilt" | awk '{print $1}')"
 fi
 python3 - "$ART/kallistiOS/arm7-firmware-report.json" "$arm_mode" "$arm_version" "$arm_dir/stream.drv" "$arm_source_sha256" "$ARM7_BINUTILS_VERSION" <<'PY'
import hashlib,json,pathlib,sys
out,mode,version,firmware,source_sha,binutils_version=sys.argv[1:]
p=pathlib.Path(firmware)
doc={"status":"PASS","mode":mode,"compiler_version":version,"binutils_version":binutils_version,
 "firmware_path":str(p.resolve()),"firmware_bytes":p.stat().st_size,
 "firmware_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
 "prebuilt_source_sha256":source_sha}
pathlib.Path(out).write_text(json.dumps(doc,indent=2)+"\n")
PY
 archive="$KOS_BASE/lib/dreamcast/libkallisti.a"
 test -s "$archive" || { echo "missing or empty KallistiOS primary archive: $archive"; return 1; }
 sh-elf-ar t "$archive" > "$ART/kallistiOS/kos-archive-members.txt"
 test -s "$ART/kallistiOS/kos-archive-members.txt"
 sh-elf-nm -g --defined-only "$archive" > "$ART/kallistiOS/kos-symbols.txt"
 grep -q "timer_ns_gettime64" "$ART/kallistiOS/kos-symbols.txt" || { echo "pinned KOS timer_ns_gettime64 symbol missing from libkallisti.a"; return 1; }
 sh-elf-nm -u "$archive" > "$ART/kallistiOS/kos-undefined-symbols.txt"
 sha256sum "$archive" > "$ART/kallistiOS/libkallisti.sha256"
 find "$KOS_BASE" -type f -path '*/lib/dreamcast/*.a' -print | sort > "$ART/kallistiOS/kos-libraries.txt"
 test -s "$ART/kallistiOS/kos-libraries.txt"
 : > "$ART/kallistiOS/kos-library-architectures.txt"
 while IFS= read -r lib; do
  test -s "$lib" || { echo "empty supporting archive: $lib"; return 1; }
  members="$(sh-elf-ar t "$lib")"
  test -n "$members" || { echo "archive has no members: $lib"; return 1; }
  formats="$(sh-elf-objdump -f "$lib")"
  member_count="$(printf '%s\n' "$members" | wc -l)"
  sh_member_count="$(printf '%s\n' "$formats" | awk '/architecture: sh/ {count++} END {print count+0}')"
  test "$sh_member_count" -eq "$member_count" || { echo "archive contains non-SH or unreadable members: $lib (members=$member_count SH=$sh_member_count)"; return 1; }
  printf '%s\t%s\t%s\n' "$lib" "$member_count" "$(sha256sum "$lib" | awk '{print $1}')" >> "$ART/kallistiOS/kos-library-architectures.txt"
 done < "$ART/kallistiOS/kos-libraries.txt"
 sh-elf-objdump -f "$archive" > "$ART/kallistiOS/kos-archive-object-formats.txt"
 find "$KOS_BASE/include" -type f -name '*.h' -print | sort > "$ART/kallistiOS/kos-headers.txt"
 python3 - "$ART/kallistiOS" "$archive" "$KOS_BASE" "$JOBS" <<'PY'
import hashlib,json,pathlib,subprocess,sys
out,archive,kos,jobs=sys.argv[1:]; out=pathlib.Path(out); archive=pathlib.Path(archive); kos=pathlib.Path(kos)
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
libs=[pathlib.Path(x) for x in (out/"kos-libraries.txt").read_text().splitlines()]
headers=(out/"kos-headers.txt").read_text().splitlines()
members=(out/"kos-archive-members.txt").read_text().splitlines()
report={"status":"PASS","kallistiOS_commit":subprocess.check_output(["git","-C",str(kos),"rev-parse","HEAD"],text=True).strip(),
 "primary_archive":str(archive),"primary_archive_sha256":digest(archive),"primary_member_count":len(members),
 "libraries":[{"path":str(p),"bytes":p.stat().st_size,"sha256":digest(p)} for p in libs],
 "library_count":len(libs),"header_count":len(headers),"parallel_jobs":int(jobs)}
(out/"kos-archive-report.json").write_text(json.dumps(report,indent=2)+"\n")
(out/"kos-library-report.json").write_text(json.dumps({"status":"PASS","libraries":report["libraries"]},indent=2)+"\n")
(out/"kos-header-report.json").write_text(json.dumps({"status":"PASS","header_count":len(headers),"include_root":str(kos/"include")},indent=2)+"\n")
PY
 cp "$ART/toolchain/toolchain-report.json" "$ART/kallistiOS/kos-toolchain-report.json"
}
original_build() {
 configure_kos_env
 make -C examples/dreamcast/logic-demo clean KOS_BASE="$KOS_BASE"
 make -C examples/dreamcast/logic-demo KOS_BASE="$KOS_BASE" V=1
 elf="$ROOT/examples/dreamcast/logic-demo/logic-demo.elf"
 map="$ROOT/examples/dreamcast/logic-demo/logic-demo.map"
 test -s "$elf" && test -s "$map"
 cp "$elf" "$ART/original-demo/original-demo.elf"
 cp "$map" "$ART/original-demo/original-demo.map"
 sh-elf-readelf -h "$elf" > "$ART/original-demo/elf-header.txt"
 sh-elf-readelf -l "$elf" > "$ART/original-demo/program-headers.txt"
 sh-elf-readelf -S "$elf" > "$ART/original-demo/elf-sections.txt"
 sh-elf-readelf -s "$elf" > "$ART/original-demo/elf-symbols.txt"
 sh-elf-nm -u "$elf" > "$ART/original-demo/undefined-symbols.txt"
 grep -Eq 'Machine:.*SuperH' "$ART/original-demo/elf-header.txt"
 entry="$(awk '/Entry point address:/ {print $4}' "$ART/original-demo/elf-header.txt")"
 test -n "$entry" && test "$entry" != 0x0
 grep -q 'libkallisti.a' "$map" || { echo "original ELF map does not prove KallistiOS archive linkage"; return 1; }
 test ! -s "$ART/original-demo/undefined-symbols.txt" || { echo "original ELF has unresolved symbols"; return 1; }
 sha256sum "$elf" > "$ART/original-demo/elf.sha256"
 python3 - "$ART/original-demo/build-report.json" "$elf" "$map" "$entry" <<'PY'
import hashlib,json,pathlib,sys
out,elf,mapfile,entry=sys.argv[1:]; p=pathlib.Path
d={"status":"PASS","elf":str(p(elf)),"elf_bytes":p(elf).stat().st_size,
 "elf_sha256":hashlib.sha256(p(elf).read_bytes()).hexdigest(),
 "map":str(p(mapfile)),"map_sha256":hashlib.sha256(p(mapfile).read_bytes()).hexdigest(),
 "entry_point":entry,"kallistiOS_linkage":"libkallisti.a"}
p(out).write_text(json.dumps(d,indent=2)+"\n")
PY
}
model_export() {
 source_model="$ROOT/examples/dreamcast/dcml12-neural-demo/model/navigation.dnm1"
 test -s "$source_model"
 cp "$source_model" "$ART/dcml12-neural-demo/model.dnm1"
 cp examples/dreamcast/dcml12-neural-demo/model/training-report.json "$ART/training/training-report.json"
 cp examples/dreamcast/dcml12-neural-demo/model/dnm1-export.json "$ART/training/dnm1-export.json"
 cp examples/dreamcast/dcml12-neural-demo/model/host-navigation.log "$ART/training/host-navigation-baseline.log"
 cp examples/dreamcast/dcml12-neural-demo/model/model-sha256.txt "$ART/training/model-sha256-source.txt"
 python3 - "$ART/dcml12-neural-demo/model.dnm1" "$MODEL_SHA" <<'PY'
import hashlib,pathlib,struct,sys,zlib
b=pathlib.Path(sys.argv[1]).read_bytes(); assert len(b)==1588; assert hashlib.sha256(b).hexdigest()==sys.argv[2]
m,v,a,i,h,o,q,n,c,f,r=struct.unpack_from("<4sHHHHHHIIII",b)
assert (m,v,a,i,h,o,q)==(b"DNM1",1,1,6,32,5,0) and n==1556 and len(b)==32+n and zlib.crc32(b[32:])&0xffffffff==c and f==0 and r==0
print("DNM1 structure, CRC32 and SHA-256 verified")
PY
 sha256sum "$ART/dcml12-neural-demo/model.dnm1" > "$ART/dcml12-neural-demo/model.sha256"
 python3 -m tools.dcml12.export.embed "$ART/dcml12-neural-demo/model.dnm1" --output "$ART/dcml12-neural-demo/navigation_dnm1.h" > "$ART/training/embed-report.json"
}
neural_build() {
 configure_kos_env
 timer_header="$KOS_BASE/kernel/arch/dreamcast/include/arch/timer.h"
 timer_source="$KOS_BASE/kernel/arch/dreamcast/kernel/timer.c"
 grep -q "uint64_t timer_ns_gettime64(void)" "$timer_header"
 grep -q "uint64_t timer_ns_gettime64(void)" "$timer_source"
 grep -q "80, 320, 1280, 5120, 20480" "$timer_source"
 printf "API=timer_ns_gettime64\\nDECLARATION=%s\\nIMPLEMENTATION=%s\\nTICK_RESOLUTION_NS=80\\nADAPTER=NOT_REQUIRED\\n" "$timer_header" "$timer_source" > "$ART/dcml12-neural-demo/timer-api-verification.txt"
 source_model="$ROOT/examples/dreamcast/dcml12-neural-demo/model/navigation.dnm1"
 test -s "$source_model" && test -s "$ART/dcml12-neural-demo/model.dnm1"
 cmp "$source_model" "$ART/dcml12-neural-demo/model.dnm1"
 echo "$MODEL_SHA  $source_model" | sha256sum -c -
 mkdir -p examples/dreamcast/dcml12-neural-demo/model
 cp "$ART/dcml12-neural-demo/model.dnm1" examples/dreamcast/dcml12-neural-demo/model/navigation.dnm1
 make -C examples/dreamcast/dcml12-neural-demo clean KOS_BASE="$KOS_BASE"
 make -C examples/dreamcast/dcml12-neural-demo KOS_BASE="$KOS_BASE" V=1
 elf="$ROOT/examples/dreamcast/dcml12-neural-demo/dcml12-neural-demo.elf"
 map="$ROOT/examples/dreamcast/dcml12-neural-demo/dcml12-neural-demo.map"
 test -s "$elf" && test -s "$map"
 cp "$elf" "$ART/dcml12-neural-demo/neural-demo.elf"
 cp "$map" "$ART/dcml12-neural-demo/neural-demo.map"
 cp "$source_model" "$ART/dcml12-neural-demo/model.dnm1"
 echo "$MODEL_SHA  $ART/dcml12-neural-demo/model.dnm1" | sha256sum -c -
 sh-elf-readelf -h "$elf" > "$ART/dcml12-neural-demo/elf-header.txt"
 sh-elf-readelf -l "$elf" > "$ART/dcml12-neural-demo/program-headers.txt"
 sh-elf-readelf -S "$elf" > "$ART/dcml12-neural-demo/elf-sections.txt"
 sh-elf-readelf -s "$elf" > "$ART/dcml12-neural-demo/elf-symbols.txt"
 sh-elf-nm -u "$elf" > "$ART/dcml12-neural-demo/undefined-symbols.txt"
 sh-elf-objdump -d "$elf" > "$ART/dcml12-neural-demo/neural-demo.dis"
 grep -Eq 'Machine:.*SuperH' "$ART/dcml12-neural-demo/elf-header.txt"
 grep -q 'libkallisti.a' "$map" || { echo "neural ELF map does not prove KallistiOS archive linkage"; return 1; }
 for symbol in dcml12_model_init dcml12_model_predict dcml12_nav_step dcml12_sha256; do
  grep -q "$symbol" "$ART/dcml12-neural-demo/elf-symbols.txt" || { echo "missing neural implementation symbol: $symbol"; return 1; }
 done
 test ! -s "$ART/dcml12-neural-demo/undefined-symbols.txt" || { echo "neural ELF has unresolved symbols"; return 1; }
 sha256sum "$elf" > "$ART/dcml12-neural-demo/neural-demo.elf.sha256"
 python3 - "$ART/dcml12-neural-demo/build-report.json" "$elf" "$map" "$ART/dcml12-neural-demo/model.dnm1" <<'PY'
import hashlib,json,pathlib,sys
out,elf,mapfile,model=sys.argv[1:]; p=pathlib.Path
sha=lambda x: hashlib.sha256(p(x).read_bytes()).hexdigest()
d={"status":"PASS","elf":str(p(elf)),"elf_bytes":p(elf).stat().st_size,"elf_sha256":sha(elf),
 "map":str(p(mapfile)),"map_sha256":sha(mapfile),"model_bytes":p(model).stat().st_size,
 "model_sha256":sha(model),"model_architecture":"DNM1 v1 MLP_RELU_F32 6/32/5",
 "inference_symbols":["dcml12_model_init","dcml12_model_predict","dcml12_nav_step","dcml12_sha256"]}
p(out).write_text(json.dumps(d,indent=2)+"\n")
PY
}
tests() {
 python3 -m compileall -q tools/dcml12 tests/dcml12; python3 -m unittest discover -s tests/dcml12 -v
 cc -std=c11 -O2 -Wall -Wextra -Werror -pedantic -I include tests/dcml12/test_sha256.c src/ml/dcml12_sha256.c -o "$ART/training/sha256-test"; "$ART/training/sha256-test"
 cc -std=c11 -O2 -Wall -Wextra -Werror -pedantic -I include tests/dcml12/dnm1_nav_runner.c src/ml/dcml12_nav.c src/ml/dcml12_model.c -lm -o "$ART/training/dnm1-nav-runner"
}
sanitize() {
 cc -std=c11 -O1 -g -Wall -Wextra -Werror -pedantic -fsanitize=address -fno-omit-frame-pointer -I include tests/dcml12/dnm1_nav_runner.c src/ml/dcml12_nav.c src/ml/dcml12_model.c -lm -o "$ART/training/dnm1-nav-asan"
 cc -std=c11 -O1 -g -Wall -Wextra -Werror -pedantic -fsanitize=undefined -fno-omit-frame-pointer -I include tests/dcml12/dnm1_nav_runner.c src/ml/dcml12_nav.c src/ml/dcml12_model.c -lm -o "$ART/training/dnm1-nav-ubsan"
 test -s "$ART/dcml12-neural-demo/model.dnm1"
 ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 "$ART/training/dnm1-nav-asan" "$ART/dcml12-neural-demo/model.dnm1" > "$ART/training/asan.log"
 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$ART/training/dnm1-nav-ubsan" "$ART/dcml12-neural-demo/model.dnm1" > "$ART/training/ubsan.log"
 echo "Host ASan and UBSan executions passed; these are not SH-4 sanitizer results."
}
evaluate() {
 test -s "$ART/training/dnm1-nav-runner" || tests
 "$ART/training/dnm1-nav-runner" "$ART/dcml12-neural-demo/model.dnm1" | tee "$ART/training/host-navigation.log"
 python3 - "$ART/training/host-navigation.log" "$ART/training/training-report.json" <<PY
import json,pathlib,re,sys
c=pathlib.Path(sys.argv[1]).read_text(); report=json.loads(pathlib.Path(sys.argv[2]).read_text());
match=re.search(r"C DNM1 navigation success: (\d+)/32",c)
assert match and int(match.group(1)) >= 30, c
assert report["seed"] == 42 and report["updates"] == 16 and report["requested_transitions"] == 32768
assert report["evaluation"]["episodes"] == 32 and report["evaluation"]["successes"] >= 30, report["evaluation"]
assert int(match.group(1)) == report["evaluation"]["successes"], (match.group(1),report["evaluation"])
print("Python/C11 deterministic navigation success parity verified:",match.group(1)+"/32")
PY
}
emulate() {
 test "$OFFLINE" = 0 || { echo "offline mode blocks Flycast download"; return 125; }
 bin="$ART/dcml12-neural-demo/Flycast.AppImage"
 curl -fL --retry 3 https://github.com/flyinghead/flycast/releases/download/v2.7/flycast-x86_64-2.7.AppImage -o "$bin"
 echo "$FLYCAST_SHA  $bin" | sha256sum -c -; chmod +x "$bin"; printf 'Flycast v2.7\n' > "$ART/dcml12-neural-demo/flycast-version.txt"; sha256sum "$bin" > "$ART/dcml12-neural-demo/flycast.sha256"
 test -s "$ART/dcml12-neural-demo/neural-demo.elf"; has xvfb-run || { echo "Xvfb unavailable"; return 125; }
 set +e; APPIMAGE_EXTRACT_AND_RUN=1 xvfb-run -a timeout --signal=INT --kill-after=10 120 "$bin" -config Debug:SerialConsoleEnabled=yes "$ART/dcml12-neural-demo/neural-demo.elf" > "$ART/dcml12-neural-demo/emulator.log" 2>&1; rc=$?; set -e
 printf '%s\n' "$rc" > "$ART/dcml12-neural-demo/emulator.exit"; has import || { echo "ImageMagick import unavailable"; return 125; }; import -window root "$ART/dcml12-neural-demo/screenshot.png"
 grep -E '^(DC-ML-12-R6.5|KallistiOS initialized:|SH-4 application initialized:|SCIF serial output:|DNM1 validation:|DNM1 SHA-256:|Neural inference:|Evaluation environments:|Completed episodes:|Successful episodes:|Failed episodes:|Success percentage:|Total reward centi:|Mean reward centi:|Mean episode length:|Inference calls:|Environment transitions:|Evaluation duration:|Inference latency|Environment step latency|DC-ML-12 ACCEPTANCE:)' "$ART/dcml12-neural-demo/emulator.log" > "$ART/dcml12-neural-demo/serial.log"
 python3 tools/dcml12/acceptance_parser.py --serial "$ART/dcml12-neural-demo/serial.log" --emulator-log "$ART/dcml12-neural-demo/emulator.log" --exit-code "$rc" --screenshot "$ART/dcml12-neural-demo/screenshot.png" --elf "$ART/dcml12-neural-demo/neural-demo.elf" --flycast-version-file "$ART/dcml12-neural-demo/flycast-version.txt" --flycast-sha256-file "$ART/dcml12-neural-demo/flycast.sha256" --model-sha256-file "$ART/dcml12-neural-demo/model.sha256" --output "$ART/dcml12-neural-demo/acceptance-report.json"
}
package() {
 test -s "$ART/original-demo/original-demo.elf"
 test -s "$ART/dcml12-neural-demo/neural-demo.elf"
 test -s "$ART/dcml12-neural-demo/model.dnm1"
 cp "$ART/kallistiOS/kos-archive-report.json" "$ART/deployment/kallistiOS-build-manifest.json"
 cp "$ART/kallistiOS/arm7-firmware-report.json" "$ART/deployment/arm7-firmware-manifest.json"
 cp "$ART/dcml12-neural-demo/timer-api-verification.txt" "$ART/deployment/timer-api-verification.txt"
 cp "$ART/toolchain/toolchain-report.json" "$ART/deployment/toolchain-manifest.json"
 cp "$ART/original-demo/build-report.json" "$ART/deployment/original-demo-build.json"
 cp "$ART/dcml12-neural-demo/build-report.json" "$ART/deployment/neural-demo-build.json"
 cp docs/DREAMCAST-HARDWARE-TEST.md "$ART/deployment/hardware-build-instructions.md"
 cp docs/DREAMCAST-HARDWARE-TEST.md "$ART/deployment/hardware-checklist.md"
 python3 - "$ART/deployment/deployment-manifest.json" "$ROOT" "$KOS_COMMIT" "$JOBS" <<'PY'
import hashlib,json,pathlib,platform,subprocess,sys
out,root,kos,jobs=sys.argv[1:]; root=pathlib.Path(root)
def sha(path):
 p=pathlib.Path(path)
 return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
def size(path):
 p=pathlib.Path(path)
 return p.stat().st_size if p.is_file() else None
def stage_seconds(stage):
 p=root/"artifacts/stages.tsv"
 for line in p.read_text().splitlines():
  fields=line.split("\t")
  if len(fields)==5 and fields[1]==stage: return int(fields[4])
 return None
def count_objects(path):
 return sum(1 for p in pathlib.Path(path).rglob("*.o") if p.is_file())
koslib=root/"artifacts/kallistiOS/kos-libraries.txt"
libraries=koslib.read_text().splitlines() if koslib.is_file() else []
compile_log=root/"artifacts/kallistiOS/kos-build.log"
compile_units=sum(1 for line in compile_log.read_text(errors="replace").splitlines() if " -c " in line) if compile_log.is_file() else None
archive_rows=(root/"artifacts/kallistiOS/kos-library-architectures.txt").read_text().splitlines()
sh4_archive_members=sum(int(row.split("\t")[1]) for row in archive_rows)
tool=json.loads((root/"artifacts/toolchain/toolchain-report.json").read_text())
arm7=json.loads((root/"artifacts/kallistiOS/arm7-firmware-report.json").read_text())
doc={"milestone":"DC-ML-12-R6.5","repository":"ljrseals-dev/dc-sdk",
 "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip(),
 "branch":subprocess.check_output(["git","branch","--show-current"],cwd=root,text=True).strip(),
 "host_architecture":platform.machine(),"target_architecture":tool.get("target"),
 "gcc_version":tool.get("gcc"),"binutils_version":tool.get("binutils"),
 "newlib_libc_sha256":tool.get("newlib_libc_sha256"),"arm7_firmware_mode":arm7.get("mode"),"arm7_firmware_sha256":arm7.get("firmware_sha256"),"kallistiOS_commit":kos,
 "parallel_jobs":int(jobs),"toolchain_stage_seconds":stage_seconds("sh4-toolchain-smoke"),
 "kallistiOS_stage_seconds":stage_seconds("kallistiOS-build"),
 "kallistiOS_object_count":count_objects(root/"kos"),
 "sh4_archive_member_count":sh4_archive_members,
 "kallistiOS_library_count":len(libraries),"compile_units_observed_in_log":compile_units,
 "original_elf_bytes":size(root/"artifacts/original-demo/original-demo.elf"),
 "original_elf_sha256":sha(root/"artifacts/original-demo/original-demo.elf"),
 "neural_elf_bytes":size(root/"artifacts/dcml12-neural-demo/neural-demo.elf"),
 "neural_elf_sha256":sha(root/"artifacts/dcml12-neural-demo/neural-demo.elf"),
 "model_bytes":size(root/"artifacts/dcml12-neural-demo/model.dnm1"),
 "model_sha256":sha(root/"artifacts/dcml12-neural-demo/model.dnm1"),
 "component_build_durations":{"gcc_seconds":None,"binutils_seconds":None,"newlib_seconds":None,
  "note":"The pinned dc-chain bootstrap is currently timed as one stage; per-component timing is not emitted by the upstream build scripts."},
 "physical_hardware_acceptance":"BLOCKED"}
pathlib.Path(out).write_text(json.dumps(doc,indent=2)+"\n")
PY
 (cd "$ART" && find . -type f ! -path './deployment/SHA256SUMS' -print0 | sort -z | xargs -0 sha256sum) > "$ART/deployment/SHA256SUMS"
}
full() {
 ok=1
 stage 01 repository-verification repo_verify || ok=0
 stage 02 branch-verification branch_verify || ok=0
 stage 03 dependency-preflight deps || ok=0
 stage 04 submodule-verification submodule_verify || ok=0
 if test "$ok" = 1 || test "$KEEP_GOING" = 1; then stage 05 host-tests tests || ok=0; else blocked 05 host-tests; fi
 if test "$ok" = 1; then stage 06 dnm1-export-integrity model_export || ok=0; else blocked 06 dnm1-export-integrity; fi
 if test "$ok" = 1; then stage 07 host-sanitizers sanitize || ok=0; else blocked 07 host-sanitizers; fi
 if test "$ok" = 1; then stage 08 sh4-toolchain-smoke bootstrap || ok=0; else blocked 08 sh4-toolchain-smoke; fi
 if test "$ok" = 1; then stage 09 kallistiOS-build kos_build || ok=0; else blocked 09 kallistiOS-build; fi
 if test "$ok" = 1; then stage 10 original-elf-build original_build || ok=0; else blocked 10 original-elf-build; fi
 if test "$ok" = 1; then stage 11 neural-elf-build neural_build || ok=0; else blocked 11 neural-elf-build; fi
 if test "$ok" = 1; then stage 12 navigation-evaluation evaluate || ok=0; else blocked 12 navigation-evaluation; fi
 if test "$ok" = 1; then stage 13 deployment-package package || ok=0; else blocked 13 deployment-package; fi
 if test "$ok" = 1 && test "$SKIP_EMULATOR" = 0; then
  stage 14 flycast-scif-acceptance emulate || ok=0
  if test "$ok" = 1; then stage 15 deployment-package-refresh package || ok=0; fi
 elif test "$SKIP_EMULATOR" = 1; then
  notrun 14 flycast-scif-acceptance
 else
  blocked 14 flycast-scif-acceptance
 fi
 test "$ok" = 1
}

export ROOT KOS_COMMIT MODEL_SHA FLYCAST_SHA BRANCH ART LOG REPORT JOBS OFFLINE SKIP_EMULATOR KEEP_GOING YES
export -f log write_report record stage blocked notrun has deps install_deps repo_verify branch_verify submodule_verify
export -f configure_kos_env bootstrap kos_build original_build model_export neural_build tests sanitize evaluate emulate package full

while (($#)); do
 case "$1" in
 --help) usage; exit 0;;
 --check-dependencies|--install-dependencies|--bootstrap-toolchain|--build-kos|--build-original|--build-neural|--test|--sanitize|--evaluate|--emulate|--package|--full) test -z "$ACTION" || { echo "choose one action"; exit 2; }; ACTION=$1;;
 --jobs) shift; test "$#" -gt 0 || { echo "--jobs requires value"; exit 2; }; JOBS=$1; [[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "invalid jobs"; exit 2; };;
 --offline) OFFLINE=1;; --skip-emulator) SKIP_EMULATOR=1;; --keep-going) KEEP_GOING=1;; --yes) YES=1;;
 *) echo "unknown argument: $1"; exit 2;;
 esac
 shift
done
test -n "$ACTION" || { usage; exit 2; }
case "$ACTION" in
 --check-dependencies) stage 03 dependency-preflight deps;;
 --install-dependencies) stage 03 install-dependencies install_deps;;
 --bootstrap-toolchain) stage 08 sh4-toolchain-smoke bootstrap;;
 --build-kos) stage 09 kallistiOS-build kos_build;;
 --build-original) stage 10 original-elf-build original_build;;
 --build-neural) stage 11 neural-elf-build neural_build;;
 --test) stage 05 host-tests tests;;
 --sanitize) stage 06 host-sanitizers sanitize;;
 --evaluate) stage 12 navigation-evaluation evaluate;;
 --emulate) stage 13 flycast-scif-acceptance emulate;;
 --package) stage 14 deployment-package package;;
 --full) full;;
esac
write_report
 || { echo "expected ARM7 Binutils 2.43, got $ARM7_BINUTILS_VERSION"; return 1; }
 else
  ARM7_BUILD_MODE=prebuilt-firmware
  ARM7_COMPILER_VERSION=NOT_AVAILABLE
  ARM7_BINUTILS_VERSION=NOT_AVAILABLE
  test -s "$KOS_BASE/kernel/arch/dreamcast/sound/arm/stream.drv.prebuilt" || { echo "ARM7 compiler unavailable and pinned AICA firmware fallback missing"; return 1; }
 fi
 printf 'KOS_BASE=%s\nKOS_CC_BASE=%s\nKOS_ARCH=%s\nKOS_SUBARCH=%s\nKOS_CC_PREFIX=%s\nKOS_SH4_PRECISION=%s\nDC_ARM_CC=%s\nARM7_BUILD_MODE=%s\nARM7_COMPILER_VERSION=%s\nARM7_BINUTILS_VERSION=%s\n' "$KOS_BASE" "$KOS_CC_BASE" "$KOS_ARCH" "$KOS_SUBARCH" "$KOS_CC_PREFIX" "$KOS_SH4_PRECISION" "$DC_ARM_CC" "$ARM7_BUILD_MODE" "$ARM7_COMPILER_VERSION" "$ARM7_BINUTILS_VERSION" > "$ART/kallistiOS/kos-environment.txt"
}
bootstrap() {
 KOS_BASE="$ROOT/kos"; KOS_CC_BASE=/opt/toolchains/dc/sh-elf
 export KOS_BASE KOS_CC_BASE JOBS
 profile="$KOS_BASE/utils/dc-chain/profiles/profile.stable.mk"
 test -s "$profile" || { echo "pinned dc-chain stable profile missing: $profile"; return 1; }
 grep -Fxq 'sh_binutils_ver=2.43' "$profile" || { echo "stable profile Binutils pin mismatch"; return 1; }
 grep -Fxq 'sh_gcc_ver=13.2.0' "$profile" || { echo "stable profile GCC pin mismatch"; return 1; }
 grep -Fxq 'newlib_ver=4.3.0.20230120' "$profile" || { echo "stable profile Newlib pin mismatch"; return 1; }
 grep -Fxq 'arm_binutils_ver=2.43' "$profile" || { echo "stable profile ARM Binutils pin mismatch"; return 1; }
 grep -Fxq 'arm_gcc_ver=8.5.0' "$profile" || { echo "stable profile ARM GCC pin mismatch"; return 1; }
 if test "$OFFLINE" = 1; then
  test -x "$KOS_CC_BASE/bin/sh-elf-gcc" || { echo "offline: SH-4 compiler unavailable; no downloads attempted"; return 125; }
 else
  bash toolchain/dc-chain/bootstrap-sh4.sh
 fi
 export PATH="$KOS_CC_BASE/bin:$PATH"
 gcc_version="$(sh-elf-gcc -dumpfullversion -dumpversion)"
 target="$(sh-elf-gcc -dumpmachine)"
 ld_version="$(sh-elf-ld --version | sed -n '1p')"
 test "$gcc_version" = 13.2.0 || { echo "expected GCC 13.2.0, got $gcc_version"; return 1; }
 test "$target" = sh-elf || { echo "expected sh-elf target, got $target"; return 1; }
 printf '%s\n' "$ld_version" | grep -Eq 'GNU ld .* 2\.43$' || { echo "expected Binutils 2.43, got: $ld_version"; return 1; }
 for t in sh-elf-gcc sh-elf-g++ sh-elf-ld sh-elf-ar sh-elf-nm sh-elf-readelf sh-elf-objdump sh-elf-size; do
  tool_path="$(command -v "$t")"; test -x "$tool_path"; printf '%s ' "$t"; sha256sum "$tool_path"
 done > "$ART/toolchain/toolchain-manifest.txt"
 sh-elf-gcc --version > "$ART/toolchain/gcc-version.txt"
 sh-elf-ld --version > "$ART/toolchain/binutils-version.txt"
 sh-elf-gcc -dumpmachine > "$ART/toolchain/target-triplet.txt"
 sh-elf-gcc -print-multi-lib > "$ART/toolchain/multilibs.txt"
 sh-elf-gcc -print-multi-directory > "$ART/toolchain/selected-multilib.txt"
 sh-elf-gcc -m4-single -print-multi-directory > "$ART/toolchain/selected-m4-single-multilib.txt"
 test "$(cat "$ART/toolchain/selected-m4-single-multilib.txt")" = "." || { echo "KOS m4-single ABI did not select the default multilib"; return 1; }
 grep -q 'm4-single-only' "$ART/toolchain/multilibs.txt" || { echo "m4-single-only alternate multilib unavailable"; return 1; }
 mkdir -p "$ART/toolchain/sh4-smoke-test"
 smoke="$ART/toolchain/sh4-smoke-test"
 printf '#include <stdint.h>\nvolatile uint32_t dcml12_sh4_smoke_value=0x12345678u;\nuint32_t dcml12_sh4_smoke_test(uint32_t x){return x^dcml12_sh4_smoke_value;}\n' > "$smoke/smoke-test.c"
 printf '%q ' sh-elf-gcc -m4-single -std=c11 -Wall -Wextra -Werror -c "$smoke/smoke-test.c" -o "$smoke/smoke-test.o" > "$smoke/compiler-command.txt"
 printf '\n' >> "$smoke/compiler-command.txt"
 sh-elf-gcc -m4-single -std=c11 -Wall -Wextra -Werror -c "$smoke/smoke-test.c" -o "$smoke/smoke-test.o"
 sh-elf-readelf -h "$smoke/smoke-test.o" > "$smoke/elf-header.txt"
 grep -Eq 'Machine:.*SuperH' "$smoke/elf-header.txt"
 grep -Eiq 'Flags:.*sh4' "$smoke/elf-header.txt"
 sh-elf-readelf -S "$smoke/smoke-test.o" > "$smoke/elf-sections.txt"
 sh-elf-readelf -s "$smoke/smoke-test.o" > "$smoke/elf-symbols.txt"
 sh-elf-readelf -A "$smoke/smoke-test.o" > "$smoke/abi-attributes.txt"
 sh-elf-objdump -d "$smoke/smoke-test.o" > "$smoke/disassembly.txt"
 grep -q 'dcml12_sh4_smoke_test' "$smoke/elf-symbols.txt"
 grep -q 'dcml12_sh4_smoke_value' "$smoke/elf-symbols.txt"
 sha256sum "$smoke/smoke-test.o" > "$smoke/object.sha256"
 libc="$(sh-elf-gcc -print-file-name=libc.a)"
 test -s "$libc" || { echo "Newlib libc archive missing: $libc"; return 1; }
 sh-elf-objdump -f "$libc" > "$ART/toolchain/newlib-libc-object-formats.txt"
 grep -q 'architecture: sh' "$ART/toolchain/newlib-libc-object-formats.txt" || { echo "Newlib archive has no SH objects"; return 1; }
 printf '%s\n' "$libc" > "$ART/toolchain/newlib-libc-path.txt"
 sha256sum "$libc" > "$ART/toolchain/newlib-libc.sha256"
 printf '4.3.0.20230120\n' > "$ART/toolchain/newlib-version.txt"
 python3 - "$ART/toolchain/sh4-smoke-test/verification-report.json" "$gcc_version" "$ld_version" "$target" "$libc" "$smoke/smoke-test.o" "$profile" "$ART/toolchain/toolchain-manifest.txt" <<'PY'
import hashlib,json,pathlib,subprocess,sys
out,gcc,binutils,target,libc,obj,profile,manifest=sys.argv[1:]
def sha(path): return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
tools={}
for line in pathlib.Path(manifest).read_text().splitlines():
    fields=line.split()
    if len(fields)==3:
        tools[fields[0]]={"sha256":fields[1],"path":fields[2]}
p=pathlib.Path(out)
data={"status":"PASS","gcc":gcc,"binutils":binutils,"target":target,
 "newlib_version":"4.3.0.20230120","stable_profile":str(pathlib.Path(profile).resolve()),
 "newlib_libc":str(pathlib.Path(libc).resolve()),"newlib_libc_sha256":sha(libc),
 "tool_binaries":tools,
 "smoke_object":str(pathlib.Path(obj).resolve()),"smoke_object_sha256":sha(obj),
 "smoke_object_bytes":pathlib.Path(obj).stat().st_size,
 "elf_header":subprocess.check_output(["sh-elf-readelf","-h",obj],text=True),
 "multilibs":subprocess.check_output(["sh-elf-gcc","-print-multi-lib"],text=True),
 "m4_single_multilib":subprocess.check_output(["sh-elf-gcc","-m4-single","-print-multi-directory"],text=True).strip()}
p.write_text(json.dumps(data,indent=2)+"\n")
PY
 cp "$ART/toolchain/sh4-smoke-test/verification-report.json" "$ART/toolchain/toolchain-report.json"
}
kos_build() {
 configure_kos_env
 test "$(git -C "$KOS_BASE" rev-parse HEAD)" = "$KOS_COMMIT"
 make -C "$KOS_BASE" -j"$JOBS" 2>&1 | tee "$ART/kallistiOS/kos-build.log"
 arm_dir="$KOS_BASE/kernel/arch/dreamcast/sound/arm"
 test -s "$arm_dir/stream.drv" || { echo "KallistiOS AICA/ARM7 firmware output missing"; return 1; }
 if test -x "$DC_ARM_CC"; then
  arm_mode=compiler
  arm_version="$("$DC_ARM_CC" -dumpfullversion -dumpversion)"
  arm_source_sha256=NOT_APPLICABLE
 else
  arm_mode=prebuilt-firmware
  arm_version=NOT_AVAILABLE
  cmp "$arm_dir/stream.drv.prebuilt" "$arm_dir/stream.drv"
  arm_source_sha256="$(sha256sum "$arm_dir/stream.drv.prebuilt" | awk '{print $1}')"
 fi
 python3 - "$ART/kallistiOS/arm7-firmware-report.json" "$arm_mode" "$arm_version" "$arm_dir/stream.drv" "$arm_source_sha256" <<'PY'
import hashlib,json,pathlib,sys
out,mode,version,firmware,source_sha=sys.argv[1:]
p=pathlib.Path(firmware)
doc={"status":"PASS","mode":mode,"compiler_version":version,
 "firmware_path":str(p.resolve()),"firmware_bytes":p.stat().st_size,
 "firmware_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
 "prebuilt_source_sha256":source_sha}
pathlib.Path(out).write_text(json.dumps(doc,indent=2)+"\n")
PY
 archive="$KOS_BASE/lib/dreamcast/libkallisti.a"
 test -s "$archive" || { echo "missing or empty KallistiOS primary archive: $archive"; return 1; }
 sh-elf-ar t "$archive" > "$ART/kallistiOS/kos-archive-members.txt"
 test -s "$ART/kallistiOS/kos-archive-members.txt"
 sh-elf-nm -g --defined-only "$archive" > "$ART/kallistiOS/kos-symbols.txt"
 grep -q "timer_ns_gettime64" "$ART/kallistiOS/kos-symbols.txt" || { echo "pinned KOS timer_ns_gettime64 symbol missing from libkallisti.a"; return 1; }
 sh-elf-nm -u "$archive" > "$ART/kallistiOS/kos-undefined-symbols.txt"
 sha256sum "$archive" > "$ART/kallistiOS/libkallisti.sha256"
 find "$KOS_BASE" -type f -path '*/lib/dreamcast/*.a' -print | sort > "$ART/kallistiOS/kos-libraries.txt"
 test -s "$ART/kallistiOS/kos-libraries.txt"
 : > "$ART/kallistiOS/kos-library-architectures.txt"
 while IFS= read -r lib; do
  test -s "$lib" || { echo "empty supporting archive: $lib"; return 1; }
  members="$(sh-elf-ar t "$lib")"
  test -n "$members" || { echo "archive has no members: $lib"; return 1; }
  formats="$(sh-elf-objdump -f "$lib")"
  member_count="$(printf '%s\n' "$members" | wc -l)"
  sh_member_count="$(printf '%s\n' "$formats" | awk '/architecture: sh/ {count++} END {print count+0}')"
  test "$sh_member_count" -eq "$member_count" || { echo "archive contains non-SH or unreadable members: $lib (members=$member_count SH=$sh_member_count)"; return 1; }
  printf '%s\t%s\t%s\n' "$lib" "$member_count" "$(sha256sum "$lib" | awk '{print $1}')" >> "$ART/kallistiOS/kos-library-architectures.txt"
 done < "$ART/kallistiOS/kos-libraries.txt"
 sh-elf-objdump -f "$archive" > "$ART/kallistiOS/kos-archive-object-formats.txt"
 find "$KOS_BASE/include" -type f -name '*.h' -print | sort > "$ART/kallistiOS/kos-headers.txt"
 python3 - "$ART/kallistiOS" "$archive" "$KOS_BASE" "$JOBS" <<'PY'
import hashlib,json,pathlib,subprocess,sys
out,archive,kos,jobs=sys.argv[1:]; out=pathlib.Path(out); archive=pathlib.Path(archive); kos=pathlib.Path(kos)
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
libs=[pathlib.Path(x) for x in (out/"kos-libraries.txt").read_text().splitlines()]
headers=(out/"kos-headers.txt").read_text().splitlines()
members=(out/"kos-archive-members.txt").read_text().splitlines()
report={"status":"PASS","kallistiOS_commit":subprocess.check_output(["git","-C",str(kos),"rev-parse","HEAD"],text=True).strip(),
 "primary_archive":str(archive),"primary_archive_sha256":digest(archive),"primary_member_count":len(members),
 "libraries":[{"path":str(p),"bytes":p.stat().st_size,"sha256":digest(p)} for p in libs],
 "library_count":len(libs),"header_count":len(headers),"parallel_jobs":int(jobs)}
(out/"kos-archive-report.json").write_text(json.dumps(report,indent=2)+"\n")
(out/"kos-library-report.json").write_text(json.dumps({"status":"PASS","libraries":report["libraries"]},indent=2)+"\n")
(out/"kos-header-report.json").write_text(json.dumps({"status":"PASS","header_count":len(headers),"include_root":str(kos/"include")},indent=2)+"\n")
PY
 cp "$ART/toolchain/toolchain-report.json" "$ART/kallistiOS/kos-toolchain-report.json"
}
original_build() {
 configure_kos_env
 make -C examples/dreamcast/logic-demo clean KOS_BASE="$KOS_BASE"
 make -C examples/dreamcast/logic-demo KOS_BASE="$KOS_BASE" V=1
 elf="$ROOT/examples/dreamcast/logic-demo/logic-demo.elf"
 map="$ROOT/examples/dreamcast/logic-demo/logic-demo.map"
 test -s "$elf" && test -s "$map"
 cp "$elf" "$ART/original-demo/original-demo.elf"
 cp "$map" "$ART/original-demo/original-demo.map"
 sh-elf-readelf -h "$elf" > "$ART/original-demo/elf-header.txt"
 sh-elf-readelf -l "$elf" > "$ART/original-demo/program-headers.txt"
 sh-elf-readelf -S "$elf" > "$ART/original-demo/elf-sections.txt"
 sh-elf-readelf -s "$elf" > "$ART/original-demo/elf-symbols.txt"
 sh-elf-nm -u "$elf" > "$ART/original-demo/undefined-symbols.txt"
 grep -Eq 'Machine:.*SuperH' "$ART/original-demo/elf-header.txt"
 entry="$(awk '/Entry point address:/ {print $4}' "$ART/original-demo/elf-header.txt")"
 test -n "$entry" && test "$entry" != 0x0
 grep -q 'libkallisti.a' "$map" || { echo "original ELF map does not prove KallistiOS archive linkage"; return 1; }
 test ! -s "$ART/original-demo/undefined-symbols.txt" || { echo "original ELF has unresolved symbols"; return 1; }
 sha256sum "$elf" > "$ART/original-demo/elf.sha256"
 python3 - "$ART/original-demo/build-report.json" "$elf" "$map" "$entry" <<'PY'
import hashlib,json,pathlib,sys
out,elf,mapfile,entry=sys.argv[1:]; p=pathlib.Path
d={"status":"PASS","elf":str(p(elf)),"elf_bytes":p(elf).stat().st_size,
 "elf_sha256":hashlib.sha256(p(elf).read_bytes()).hexdigest(),
 "map":str(p(mapfile)),"map_sha256":hashlib.sha256(p(mapfile).read_bytes()).hexdigest(),
 "entry_point":entry,"kallistiOS_linkage":"libkallisti.a"}
p(out).write_text(json.dumps(d,indent=2)+"\n")
PY
}
model_export() {
 source_model="$ROOT/examples/dreamcast/dcml12-neural-demo/model/navigation.dnm1"
 test -s "$source_model"
 cp "$source_model" "$ART/dcml12-neural-demo/model.dnm1"
 cp examples/dreamcast/dcml12-neural-demo/model/training-report.json "$ART/training/training-report.json"
 cp examples/dreamcast/dcml12-neural-demo/model/dnm1-export.json "$ART/training/dnm1-export.json"
 cp examples/dreamcast/dcml12-neural-demo/model/host-navigation.log "$ART/training/host-navigation-baseline.log"
 cp examples/dreamcast/dcml12-neural-demo/model/model-sha256.txt "$ART/training/model-sha256-source.txt"
 python3 - "$ART/dcml12-neural-demo/model.dnm1" "$MODEL_SHA" <<'PY'
import hashlib,pathlib,struct,sys,zlib
b=pathlib.Path(sys.argv[1]).read_bytes(); assert len(b)==1588; assert hashlib.sha256(b).hexdigest()==sys.argv[2]
m,v,a,i,h,o,q,n,c,f,r=struct.unpack_from("<4sHHHHHHIIII",b)
assert (m,v,a,i,h,o,q)==(b"DNM1",1,1,6,32,5,0) and n==1556 and len(b)==32+n and zlib.crc32(b[32:])&0xffffffff==c and f==0 and r==0
print("DNM1 structure, CRC32 and SHA-256 verified")
PY
 sha256sum "$ART/dcml12-neural-demo/model.dnm1" > "$ART/dcml12-neural-demo/model.sha256"
 python3 -m tools.dcml12.export.embed "$ART/dcml12-neural-demo/model.dnm1" --output "$ART/dcml12-neural-demo/navigation_dnm1.h" > "$ART/training/embed-report.json"
}
neural_build() {
 configure_kos_env
 timer_header="$KOS_BASE/kernel/arch/dreamcast/include/arch/timer.h"
 timer_source="$KOS_BASE/kernel/arch/dreamcast/kernel/timer.c"
 grep -q "uint64_t timer_ns_gettime64(void)" "$timer_header"
 grep -q "uint64_t timer_ns_gettime64(void)" "$timer_source"
 grep -q "80, 320, 1280, 5120, 20480" "$timer_source"
 printf "API=timer_ns_gettime64\\nDECLARATION=%s\\nIMPLEMENTATION=%s\\nTICK_RESOLUTION_NS=80\\nADAPTER=NOT_REQUIRED\\n" "$timer_header" "$timer_source" > "$ART/dcml12-neural-demo/timer-api-verification.txt"
 source_model="$ROOT/examples/dreamcast/dcml12-neural-demo/model/navigation.dnm1"
 test -s "$source_model" && test -s "$ART/dcml12-neural-demo/model.dnm1"
 cmp "$source_model" "$ART/dcml12-neural-demo/model.dnm1"
 echo "$MODEL_SHA  $source_model" | sha256sum -c -
 mkdir -p examples/dreamcast/dcml12-neural-demo/model
 cp "$ART/dcml12-neural-demo/model.dnm1" examples/dreamcast/dcml12-neural-demo/model/navigation.dnm1
 make -C examples/dreamcast/dcml12-neural-demo clean KOS_BASE="$KOS_BASE"
 make -C examples/dreamcast/dcml12-neural-demo KOS_BASE="$KOS_BASE" V=1
 elf="$ROOT/examples/dreamcast/dcml12-neural-demo/dcml12-neural-demo.elf"
 map="$ROOT/examples/dreamcast/dcml12-neural-demo/dcml12-neural-demo.map"
 test -s "$elf" && test -s "$map"
 cp "$elf" "$ART/dcml12-neural-demo/neural-demo.elf"
 cp "$map" "$ART/dcml12-neural-demo/neural-demo.map"
 cp "$source_model" "$ART/dcml12-neural-demo/model.dnm1"
 echo "$MODEL_SHA  $ART/dcml12-neural-demo/model.dnm1" | sha256sum -c -
 sh-elf-readelf -h "$elf" > "$ART/dcml12-neural-demo/elf-header.txt"
 sh-elf-readelf -l "$elf" > "$ART/dcml12-neural-demo/program-headers.txt"
 sh-elf-readelf -S "$elf" > "$ART/dcml12-neural-demo/elf-sections.txt"
 sh-elf-readelf -s "$elf" > "$ART/dcml12-neural-demo/elf-symbols.txt"
 sh-elf-nm -u "$elf" > "$ART/dcml12-neural-demo/undefined-symbols.txt"
 sh-elf-objdump -d "$elf" > "$ART/dcml12-neural-demo/neural-demo.dis"
 grep -Eq 'Machine:.*SuperH' "$ART/dcml12-neural-demo/elf-header.txt"
 grep -q 'libkallisti.a' "$map" || { echo "neural ELF map does not prove KallistiOS archive linkage"; return 1; }
 for symbol in dcml12_model_init dcml12_model_predict dcml12_nav_step dcml12_sha256; do
  grep -q "$symbol" "$ART/dcml12-neural-demo/elf-symbols.txt" || { echo "missing neural implementation symbol: $symbol"; return 1; }
 done
 test ! -s "$ART/dcml12-neural-demo/undefined-symbols.txt" || { echo "neural ELF has unresolved symbols"; return 1; }
 sha256sum "$elf" > "$ART/dcml12-neural-demo/neural-demo.elf.sha256"
 python3 - "$ART/dcml12-neural-demo/build-report.json" "$elf" "$map" "$ART/dcml12-neural-demo/model.dnm1" <<'PY'
import hashlib,json,pathlib,sys
out,elf,mapfile,model=sys.argv[1:]; p=pathlib.Path
sha=lambda x: hashlib.sha256(p(x).read_bytes()).hexdigest()
d={"status":"PASS","elf":str(p(elf)),"elf_bytes":p(elf).stat().st_size,"elf_sha256":sha(elf),
 "map":str(p(mapfile)),"map_sha256":sha(mapfile),"model_bytes":p(model).stat().st_size,
 "model_sha256":sha(model),"model_architecture":"DNM1 v1 MLP_RELU_F32 6/32/5",
 "inference_symbols":["dcml12_model_init","dcml12_model_predict","dcml12_nav_step","dcml12_sha256"]}
p(out).write_text(json.dumps(d,indent=2)+"\n")
PY
}
tests() {
 python3 -m compileall -q tools/dcml12 tests/dcml12; python3 -m unittest discover -s tests/dcml12 -v
 cc -std=c11 -O2 -Wall -Wextra -Werror -pedantic -I include tests/dcml12/test_sha256.c src/ml/dcml12_sha256.c -o "$ART/training/sha256-test"; "$ART/training/sha256-test"
 cc -std=c11 -O2 -Wall -Wextra -Werror -pedantic -I include tests/dcml12/dnm1_nav_runner.c src/ml/dcml12_nav.c src/ml/dcml12_model.c -lm -o "$ART/training/dnm1-nav-runner"
}
sanitize() {
 cc -std=c11 -O1 -g -Wall -Wextra -Werror -pedantic -fsanitize=address -fno-omit-frame-pointer -I include tests/dcml12/dnm1_nav_runner.c src/ml/dcml12_nav.c src/ml/dcml12_model.c -lm -o "$ART/training/dnm1-nav-asan"
 cc -std=c11 -O1 -g -Wall -Wextra -Werror -pedantic -fsanitize=undefined -fno-omit-frame-pointer -I include tests/dcml12/dnm1_nav_runner.c src/ml/dcml12_nav.c src/ml/dcml12_model.c -lm -o "$ART/training/dnm1-nav-ubsan"
 test -s "$ART/dcml12-neural-demo/model.dnm1"
 ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 "$ART/training/dnm1-nav-asan" "$ART/dcml12-neural-demo/model.dnm1" > "$ART/training/asan.log"
 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$ART/training/dnm1-nav-ubsan" "$ART/dcml12-neural-demo/model.dnm1" > "$ART/training/ubsan.log"
 echo "Host ASan and UBSan executions passed; these are not SH-4 sanitizer results."
}
evaluate() {
 test -s "$ART/training/dnm1-nav-runner" || tests
 "$ART/training/dnm1-nav-runner" "$ART/dcml12-neural-demo/model.dnm1" | tee "$ART/training/host-navigation.log"
 python3 - "$ART/training/host-navigation.log" "$ART/training/training-report.json" <<PY
import json,pathlib,re,sys
c=pathlib.Path(sys.argv[1]).read_text(); report=json.loads(pathlib.Path(sys.argv[2]).read_text());
match=re.search(r"C DNM1 navigation success: (\d+)/32",c)
assert match and int(match.group(1)) >= 30, c
assert report["seed"] == 42 and report["updates"] == 16 and report["requested_transitions"] == 32768
assert report["evaluation"]["episodes"] == 32 and report["evaluation"]["successes"] >= 30, report["evaluation"]
assert int(match.group(1)) == report["evaluation"]["successes"], (match.group(1),report["evaluation"])
print("Python/C11 deterministic navigation success parity verified:",match.group(1)+"/32")
PY
}
emulate() {
 test "$OFFLINE" = 0 || { echo "offline mode blocks Flycast download"; return 125; }
 bin="$ART/dcml12-neural-demo/Flycast.AppImage"
 curl -fL --retry 3 https://github.com/flyinghead/flycast/releases/download/v2.7/flycast-x86_64-2.7.AppImage -o "$bin"
 echo "$FLYCAST_SHA  $bin" | sha256sum -c -; chmod +x "$bin"; printf 'Flycast v2.7\n' > "$ART/dcml12-neural-demo/flycast-version.txt"; sha256sum "$bin" > "$ART/dcml12-neural-demo/flycast.sha256"
 test -s "$ART/dcml12-neural-demo/neural-demo.elf"; has xvfb-run || { echo "Xvfb unavailable"; return 125; }
 set +e; APPIMAGE_EXTRACT_AND_RUN=1 xvfb-run -a timeout --signal=INT --kill-after=10 120 "$bin" -config Debug:SerialConsoleEnabled=yes "$ART/dcml12-neural-demo/neural-demo.elf" > "$ART/dcml12-neural-demo/emulator.log" 2>&1; rc=$?; set -e
 printf '%s\n' "$rc" > "$ART/dcml12-neural-demo/emulator.exit"; has import || { echo "ImageMagick import unavailable"; return 125; }; import -window root "$ART/dcml12-neural-demo/screenshot.png"
 grep -E '^(DC-ML-12-R6.5|KallistiOS initialized:|SH-4 application initialized:|SCIF serial output:|DNM1 validation:|DNM1 SHA-256:|Neural inference:|Evaluation environments:|Completed episodes:|Successful episodes:|Failed episodes:|Success percentage:|Total reward centi:|Mean reward centi:|Mean episode length:|Inference calls:|Environment transitions:|Evaluation duration:|Inference latency|Environment step latency|DC-ML-12 ACCEPTANCE:)' "$ART/dcml12-neural-demo/emulator.log" > "$ART/dcml12-neural-demo/serial.log"
 python3 tools/dcml12/acceptance_parser.py --serial "$ART/dcml12-neural-demo/serial.log" --emulator-log "$ART/dcml12-neural-demo/emulator.log" --exit-code "$rc" --screenshot "$ART/dcml12-neural-demo/screenshot.png" --elf "$ART/dcml12-neural-demo/neural-demo.elf" --flycast-version-file "$ART/dcml12-neural-demo/flycast-version.txt" --flycast-sha256-file "$ART/dcml12-neural-demo/flycast.sha256" --model-sha256-file "$ART/dcml12-neural-demo/model.sha256" --output "$ART/dcml12-neural-demo/acceptance-report.json"
}
package() {
 test -s "$ART/original-demo/original-demo.elf"
 test -s "$ART/dcml12-neural-demo/neural-demo.elf"
 test -s "$ART/dcml12-neural-demo/model.dnm1"
 cp "$ART/kallistiOS/kos-archive-report.json" "$ART/deployment/kallistiOS-build-manifest.json"
 cp "$ART/kallistiOS/arm7-firmware-report.json" "$ART/deployment/arm7-firmware-manifest.json"
 cp "$ART/dcml12-neural-demo/timer-api-verification.txt" "$ART/deployment/timer-api-verification.txt"
 cp "$ART/toolchain/toolchain-report.json" "$ART/deployment/toolchain-manifest.json"
 cp "$ART/original-demo/build-report.json" "$ART/deployment/original-demo-build.json"
 cp "$ART/dcml12-neural-demo/build-report.json" "$ART/deployment/neural-demo-build.json"
 cp docs/DREAMCAST-HARDWARE-TEST.md "$ART/deployment/hardware-build-instructions.md"
 cp docs/DREAMCAST-HARDWARE-TEST.md "$ART/deployment/hardware-checklist.md"
 python3 - "$ART/deployment/deployment-manifest.json" "$ROOT" "$KOS_COMMIT" "$JOBS" <<'PY'
import hashlib,json,pathlib,platform,subprocess,sys
out,root,kos,jobs=sys.argv[1:]; root=pathlib.Path(root)
def sha(path):
 p=pathlib.Path(path)
 return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
def size(path):
 p=pathlib.Path(path)
 return p.stat().st_size if p.is_file() else None
def stage_seconds(stage):
 p=root/"artifacts/stages.tsv"
 for line in p.read_text().splitlines():
  fields=line.split("\t")
  if len(fields)==5 and fields[1]==stage: return int(fields[4])
 return None
def count_objects(path):
 return sum(1 for p in pathlib.Path(path).rglob("*.o") if p.is_file())
koslib=root/"artifacts/kallistiOS/kos-libraries.txt"
libraries=koslib.read_text().splitlines() if koslib.is_file() else []
compile_log=root/"artifacts/kallistiOS/kos-build.log"
compile_units=sum(1 for line in compile_log.read_text(errors="replace").splitlines() if " -c " in line) if compile_log.is_file() else None
archive_rows=(root/"artifacts/kallistiOS/kos-library-architectures.txt").read_text().splitlines()
sh4_archive_members=sum(int(row.split("\t")[1]) for row in archive_rows)
tool=json.loads((root/"artifacts/toolchain/toolchain-report.json").read_text())
arm7=json.loads((root/"artifacts/kallistiOS/arm7-firmware-report.json").read_text())
doc={"milestone":"DC-ML-12-R6.5","repository":"ljrseals-dev/dc-sdk",
 "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip(),
 "branch":subprocess.check_output(["git","branch","--show-current"],cwd=root,text=True).strip(),
 "host_architecture":platform.machine(),"target_architecture":tool.get("target"),
 "gcc_version":tool.get("gcc"),"binutils_version":tool.get("binutils"),
 "newlib_libc_sha256":tool.get("newlib_libc_sha256"),"arm7_firmware_mode":arm7.get("mode"),"arm7_firmware_sha256":arm7.get("firmware_sha256"),"kallistiOS_commit":kos,
 "parallel_jobs":int(jobs),"toolchain_stage_seconds":stage_seconds("sh4-toolchain-smoke"),
 "kallistiOS_stage_seconds":stage_seconds("kallistiOS-build"),
 "kallistiOS_object_count":count_objects(root/"kos"),
 "sh4_archive_member_count":sh4_archive_members,
 "kallistiOS_library_count":len(libraries),"compile_units_observed_in_log":compile_units,
 "original_elf_bytes":size(root/"artifacts/original-demo/original-demo.elf"),
 "original_elf_sha256":sha(root/"artifacts/original-demo/original-demo.elf"),
 "neural_elf_bytes":size(root/"artifacts/dcml12-neural-demo/neural-demo.elf"),
 "neural_elf_sha256":sha(root/"artifacts/dcml12-neural-demo/neural-demo.elf"),
 "model_bytes":size(root/"artifacts/dcml12-neural-demo/model.dnm1"),
 "model_sha256":sha(root/"artifacts/dcml12-neural-demo/model.dnm1"),
 "component_build_durations":{"gcc_seconds":None,"binutils_seconds":None,"newlib_seconds":None,
  "note":"The pinned dc-chain bootstrap is currently timed as one stage; per-component timing is not emitted by the upstream build scripts."},
 "physical_hardware_acceptance":"BLOCKED"}
pathlib.Path(out).write_text(json.dumps(doc,indent=2)+"\n")
PY
 (cd "$ART" && find . -type f ! -path './deployment/SHA256SUMS' -print0 | sort -z | xargs -0 sha256sum) > "$ART/deployment/SHA256SUMS"
}
full() {
 ok=1
 stage 01 repository-verification repo_verify || ok=0
 stage 02 branch-verification branch_verify || ok=0
 stage 03 dependency-preflight deps || ok=0
 stage 04 submodule-verification submodule_verify || ok=0
 if test "$ok" = 1 || test "$KEEP_GOING" = 1; then stage 05 host-tests tests || ok=0; else blocked 05 host-tests; fi
 if test "$ok" = 1; then stage 06 dnm1-export-integrity model_export || ok=0; else blocked 06 dnm1-export-integrity; fi
 if test "$ok" = 1; then stage 07 host-sanitizers sanitize || ok=0; else blocked 07 host-sanitizers; fi
 if test "$ok" = 1; then stage 08 sh4-toolchain-smoke bootstrap || ok=0; else blocked 08 sh4-toolchain-smoke; fi
 if test "$ok" = 1; then stage 09 kallistiOS-build kos_build || ok=0; else blocked 09 kallistiOS-build; fi
 if test "$ok" = 1; then stage 10 original-elf-build original_build || ok=0; else blocked 10 original-elf-build; fi
 if test "$ok" = 1; then stage 11 neural-elf-build neural_build || ok=0; else blocked 11 neural-elf-build; fi
 if test "$ok" = 1; then stage 12 navigation-evaluation evaluate || ok=0; else blocked 12 navigation-evaluation; fi
 if test "$ok" = 1; then stage 13 deployment-package package || ok=0; else blocked 13 deployment-package; fi
 if test "$ok" = 1 && test "$SKIP_EMULATOR" = 0; then
  stage 14 flycast-scif-acceptance emulate || ok=0
  if test "$ok" = 1; then stage 15 deployment-package-refresh package || ok=0; fi
 elif test "$SKIP_EMULATOR" = 1; then
  notrun 14 flycast-scif-acceptance
 else
  blocked 14 flycast-scif-acceptance
 fi
 test "$ok" = 1
}

export ROOT KOS_COMMIT MODEL_SHA FLYCAST_SHA BRANCH ART LOG REPORT JOBS OFFLINE SKIP_EMULATOR KEEP_GOING YES
export -f log write_report record stage blocked notrun has deps install_deps repo_verify branch_verify submodule_verify
export -f configure_kos_env bootstrap kos_build original_build model_export neural_build tests sanitize evaluate emulate package full

while (($#)); do
 case "$1" in
 --help) usage; exit 0;;
 --check-dependencies|--install-dependencies|--bootstrap-toolchain|--build-kos|--build-original|--build-neural|--test|--sanitize|--evaluate|--emulate|--package|--full) test -z "$ACTION" || { echo "choose one action"; exit 2; }; ACTION=$1;;
 --jobs) shift; test "$#" -gt 0 || { echo "--jobs requires value"; exit 2; }; JOBS=$1; [[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "invalid jobs"; exit 2; };;
 --offline) OFFLINE=1;; --skip-emulator) SKIP_EMULATOR=1;; --keep-going) KEEP_GOING=1;; --yes) YES=1;;
 *) echo "unknown argument: $1"; exit 2;;
 esac
 shift
done
test -n "$ACTION" || { usage; exit 2; }
case "$ACTION" in
 --check-dependencies) stage 03 dependency-preflight deps;;
 --install-dependencies) stage 03 install-dependencies install_deps;;
 --bootstrap-toolchain) stage 08 sh4-toolchain-smoke bootstrap;;
 --build-kos) stage 09 kallistiOS-build kos_build;;
 --build-original) stage 10 original-elf-build original_build;;
 --build-neural) stage 11 neural-elf-build neural_build;;
 --test) stage 05 host-tests tests;;
 --sanitize) stage 06 host-sanitizers sanitize;;
 --evaluate) stage 12 navigation-evaluation evaluate;;
 --emulate) stage 13 flycast-scif-acceptance emulate;;
 --package) stage 14 deployment-package package;;
 --full) full;;
esac
write_report
 || toolchain_ready=0
  cached_libc="$("$KOS_CC_BASE/bin/sh-elf-gcc" -print-file-name=libc.a)"
  test -s "$cached_libc" || toolchain_ready=0
 fi
 if test "$OFFLINE" = 1; then
  test "$toolchain_ready" = 1 || { echo "offline: exact GCC/Binutils/Newlib toolchain unavailable; no downloads attempted"; return 125; }
 elif test "$toolchain_ready" = 0; then
  bash toolchain/dc-chain/bootstrap-sh4.sh
 else
  echo "Reusing verified cached SH-4 toolchain; bootstrap skipped."
 fi
 export PATH="$KOS_CC_BASE/bin:$PATH"
 configure_kos_env
 gcc_version="$(sh-elf-gcc -dumpfullversion -dumpversion)"
 target="$(sh-elf-gcc -dumpmachine)"
 ld_version="$(sh-elf-ld --version | sed -n '1p')"
 test "$gcc_version" = 13.2.0 || { echo "expected GCC 13.2.0, got $gcc_version"; return 1; }
 test "$target" = sh-elf || { echo "expected sh-elf target, got $target"; return 1; }
 printf '%s\n' "$ld_version" | grep -Eq 'GNU ld .* 2\.43$' || { echo "expected Binutils 2.43, got: $ld_version"; return 1; }
 for t in sh-elf-gcc sh-elf-g++ sh-elf-ld sh-elf-ar sh-elf-nm sh-elf-readelf sh-elf-objdump sh-elf-size; do
  tool_path="$(command -v "$t")"; test -x "$tool_path"; printf '%s ' "$t"; sha256sum "$tool_path"
 done > "$ART/toolchain/toolchain-manifest.txt"
 sh-elf-gcc --version > "$ART/toolchain/gcc-version.txt"
 sh-elf-ld --version > "$ART/toolchain/binutils-version.txt"
 sh-elf-gcc -dumpmachine > "$ART/toolchain/target-triplet.txt"
 sh-elf-gcc -print-multi-lib > "$ART/toolchain/multilibs.txt"
 sh-elf-gcc -print-multi-directory > "$ART/toolchain/selected-multilib.txt"
 sh-elf-gcc -m4-single -print-multi-directory > "$ART/toolchain/selected-m4-single-multilib.txt"
 test "$(cat "$ART/toolchain/selected-m4-single-multilib.txt")" = "." || { echo "KOS m4-single ABI did not select the default multilib"; return 1; }
 grep -q 'm4-single-only' "$ART/toolchain/multilibs.txt" || { echo "m4-single-only alternate multilib unavailable"; return 1; }
 mkdir -p "$ART/toolchain/sh4-smoke-test"
 smoke="$ART/toolchain/sh4-smoke-test"
 printf '#include <stdint.h>\nvolatile uint32_t dcml12_sh4_smoke_value=0x12345678u;\nuint32_t dcml12_sh4_smoke_test(uint32_t x){return x^dcml12_sh4_smoke_value;}\n' > "$smoke/smoke-test.c"
 IFS=' ' read -r -a sh4_flags <<< "$KOS_CFLAGS"
 printf '%q ' "$KOS_CC" "\${sh4_flags[@]}" -std=c11 -Wall -Wextra -Werror -c "$smoke/smoke-test.c" -o "$smoke/smoke-test.o" > "$smoke/compiler-command.txt"
 printf '\n' >> "$smoke/compiler-command.txt"
 "$KOS_CC" "\${sh4_flags[@]}" -std=c11 -Wall -Wextra -Werror -c "$smoke/smoke-test.c" -o "$smoke/smoke-test.o"
 sh-elf-readelf -h "$smoke/smoke-test.o" > "$smoke/elf-header.txt"
 grep -Eq 'Machine:.*SuperH' "$smoke/elf-header.txt"
 grep -Eiq 'Flags:.*sh4' "$smoke/elf-header.txt"
 sh-elf-readelf -S "$smoke/smoke-test.o" > "$smoke/elf-sections.txt"
 sh-elf-readelf -s "$smoke/smoke-test.o" > "$smoke/elf-symbols.txt"
 sh-elf-readelf -A "$smoke/smoke-test.o" > "$smoke/abi-attributes.txt"
 sh-elf-objdump -d "$smoke/smoke-test.o" > "$smoke/disassembly.txt"
 sh-elf-size "$smoke/smoke-test.o" > "$smoke/object-size.txt"
 test -s "$smoke/disassembly.txt"
 grep -q '<dcml12_sh4_smoke_test>' "$smoke/disassembly.txt"
 grep -q 'dcml12_sh4_smoke_test' "$smoke/elf-symbols.txt"
 grep -q 'dcml12_sh4_smoke_value' "$smoke/elf-symbols.txt"
 sha256sum "$smoke/smoke-test.o" > "$smoke/object.sha256"
 libc="$("$KOS_CC" "${sh4_flags[@]}" -print-file-name=libc.a)"
 test -s "$libc" || { echo "Newlib libc archive missing: $libc"; return 1; }
 sh-elf-objdump -f "$libc" > "$ART/toolchain/newlib-libc-object-formats.txt"
 grep -q 'architecture: sh' "$ART/toolchain/newlib-libc-object-formats.txt" || { echo "Newlib archive has no SH objects"; return 1; }
 printf '%s\n' "$libc" > "$ART/toolchain/newlib-libc-path.txt"
 sha256sum "$libc" > "$ART/toolchain/newlib-libc.sha256"
 printf '4.3.0.20230120\n' > "$ART/toolchain/newlib-version.txt"
 python3 - "$ART/toolchain/sh4-smoke-test/verification-report.json" "$gcc_version" "$ld_version" "$target" "$libc" "$smoke/smoke-test.o" "$profile" "$ART/toolchain/toolchain-manifest.txt" <<'PY'
import hashlib,json,pathlib,subprocess,sys
out,gcc,binutils,target,libc,obj,profile,manifest=sys.argv[1:]
def sha(path): return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
tools={}
for line in pathlib.Path(manifest).read_text().splitlines():
    fields=line.split()
    if len(fields)==3:
        tools[fields[0]]={"sha256":fields[1],"path":fields[2]}
p=pathlib.Path(out)
data={"status":"PASS","gcc":gcc,"binutils":binutils,"target":target,
 "newlib_version":"4.3.0.20230120","stable_profile":str(pathlib.Path(profile).resolve()),
 "newlib_libc":str(pathlib.Path(libc).resolve()),"newlib_libc_sha256":sha(libc),
 "tool_binaries":tools,
 "smoke_object":str(pathlib.Path(obj).resolve()),"smoke_object_sha256":sha(obj),
 "smoke_object_bytes":pathlib.Path(obj).stat().st_size,
 "elf_header":subprocess.check_output(["sh-elf-readelf","-h",obj],text=True),
 "multilibs":subprocess.check_output(["sh-elf-gcc","-print-multi-lib"],text=True),
 "m4_single_multilib":subprocess.check_output(["sh-elf-gcc","-m4-single","-print-multi-directory"],text=True).strip()}
p.write_text(json.dumps(data,indent=2)+"\n")
PY
 cp "$ART/toolchain/sh4-smoke-test/verification-report.json" "$ART/toolchain/toolchain-report.json"
}
kos_build() {
 configure_kos_env
 test "$(git -C "$KOS_BASE" rev-parse HEAD)" = "$KOS_COMMIT"
 make -C "$KOS_BASE" -j"$JOBS" 2>&1 | tee "$ART/kallistiOS/kos-build.log"
 arm_dir="$KOS_BASE/kernel/arch/dreamcast/sound/arm"
 test -s "$arm_dir/stream.drv" || { echo "KallistiOS AICA/ARM7 firmware output missing"; return 1; }
 if test -x "$DC_ARM_CC"; then
  arm_mode=compiler
  arm_version="$("$DC_ARM_CC" -dumpfullversion -dumpversion)"
  arm_source_sha256=NOT_APPLICABLE
 else
  arm_mode=prebuilt-firmware
  arm_version=NOT_AVAILABLE
  cmp "$arm_dir/stream.drv.prebuilt" "$arm_dir/stream.drv"
  arm_source_sha256="$(sha256sum "$arm_dir/stream.drv.prebuilt" | awk '{print $1}')"
 fi
 python3 - "$ART/kallistiOS/arm7-firmware-report.json" "$arm_mode" "$arm_version" "$arm_dir/stream.drv" "$arm_source_sha256" "$ARM7_BINUTILS_VERSION" <<'PY'
import hashlib,json,pathlib,sys
out,mode,version,firmware,source_sha,binutils_version=sys.argv[1:]
p=pathlib.Path(firmware)
doc={"status":"PASS","mode":mode,"compiler_version":version,"binutils_version":binutils_version,
 "firmware_path":str(p.resolve()),"firmware_bytes":p.stat().st_size,
 "firmware_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
 "prebuilt_source_sha256":source_sha}
pathlib.Path(out).write_text(json.dumps(doc,indent=2)+"\n")
PY
 archive="$KOS_BASE/lib/dreamcast/libkallisti.a"
 test -s "$archive" || { echo "missing or empty KallistiOS primary archive: $archive"; return 1; }
 sh-elf-ar t "$archive" > "$ART/kallistiOS/kos-archive-members.txt"
 test -s "$ART/kallistiOS/kos-archive-members.txt"
 sh-elf-nm -g --defined-only "$archive" > "$ART/kallistiOS/kos-symbols.txt"
 grep -q "timer_ns_gettime64" "$ART/kallistiOS/kos-symbols.txt" || { echo "pinned KOS timer_ns_gettime64 symbol missing from libkallisti.a"; return 1; }
 sh-elf-nm -u "$archive" > "$ART/kallistiOS/kos-undefined-symbols.txt"
 sha256sum "$archive" > "$ART/kallistiOS/libkallisti.sha256"
 find "$KOS_BASE" -type f -path '*/lib/dreamcast/*.a' -print | sort > "$ART/kallistiOS/kos-libraries.txt"
 test -s "$ART/kallistiOS/kos-libraries.txt"
 : > "$ART/kallistiOS/kos-library-architectures.txt"
 while IFS= read -r lib; do
  test -s "$lib" || { echo "empty supporting archive: $lib"; return 1; }
  members="$(sh-elf-ar t "$lib")"
  test -n "$members" || { echo "archive has no members: $lib"; return 1; }
  formats="$(sh-elf-objdump -f "$lib")"
  member_count="$(printf '%s\n' "$members" | wc -l)"
  sh_member_count="$(printf '%s\n' "$formats" | awk '/architecture: sh/ {count++} END {print count+0}')"
  test "$sh_member_count" -eq "$member_count" || { echo "archive contains non-SH or unreadable members: $lib (members=$member_count SH=$sh_member_count)"; return 1; }
  printf '%s\t%s\t%s\n' "$lib" "$member_count" "$(sha256sum "$lib" | awk '{print $1}')" >> "$ART/kallistiOS/kos-library-architectures.txt"
 done < "$ART/kallistiOS/kos-libraries.txt"
 sh-elf-objdump -f "$archive" > "$ART/kallistiOS/kos-archive-object-formats.txt"
 find "$KOS_BASE/include" -type f -name '*.h' -print | sort > "$ART/kallistiOS/kos-headers.txt"
 python3 - "$ART/kallistiOS" "$archive" "$KOS_BASE" "$JOBS" <<'PY'
import hashlib,json,pathlib,subprocess,sys
out,archive,kos,jobs=sys.argv[1:]; out=pathlib.Path(out); archive=pathlib.Path(archive); kos=pathlib.Path(kos)
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
libs=[pathlib.Path(x) for x in (out/"kos-libraries.txt").read_text().splitlines()]
headers=(out/"kos-headers.txt").read_text().splitlines()
members=(out/"kos-archive-members.txt").read_text().splitlines()
report={"status":"PASS","kallistiOS_commit":subprocess.check_output(["git","-C",str(kos),"rev-parse","HEAD"],text=True).strip(),
 "primary_archive":str(archive),"primary_archive_sha256":digest(archive),"primary_member_count":len(members),
 "libraries":[{"path":str(p),"bytes":p.stat().st_size,"sha256":digest(p)} for p in libs],
 "library_count":len(libs),"header_count":len(headers),"parallel_jobs":int(jobs)}
(out/"kos-archive-report.json").write_text(json.dumps(report,indent=2)+"\n")
(out/"kos-library-report.json").write_text(json.dumps({"status":"PASS","libraries":report["libraries"]},indent=2)+"\n")
(out/"kos-header-report.json").write_text(json.dumps({"status":"PASS","header_count":len(headers),"include_root":str(kos/"include")},indent=2)+"\n")
PY
 cp "$ART/toolchain/toolchain-report.json" "$ART/kallistiOS/kos-toolchain-report.json"
}
original_build() {
 configure_kos_env
 make -C examples/dreamcast/logic-demo clean KOS_BASE="$KOS_BASE"
 make -C examples/dreamcast/logic-demo KOS_BASE="$KOS_BASE" V=1
 elf="$ROOT/examples/dreamcast/logic-demo/logic-demo.elf"
 map="$ROOT/examples/dreamcast/logic-demo/logic-demo.map"
 test -s "$elf" && test -s "$map"
 cp "$elf" "$ART/original-demo/original-demo.elf"
 cp "$map" "$ART/original-demo/original-demo.map"
 sh-elf-readelf -h "$elf" > "$ART/original-demo/elf-header.txt"
 sh-elf-readelf -l "$elf" > "$ART/original-demo/program-headers.txt"
 sh-elf-readelf -S "$elf" > "$ART/original-demo/elf-sections.txt"
 sh-elf-readelf -s "$elf" > "$ART/original-demo/elf-symbols.txt"
 sh-elf-nm -u "$elf" > "$ART/original-demo/undefined-symbols.txt"
 grep -Eq 'Machine:.*SuperH' "$ART/original-demo/elf-header.txt"
 entry="$(awk '/Entry point address:/ {print $4}' "$ART/original-demo/elf-header.txt")"
 test -n "$entry" && test "$entry" != 0x0
 grep -q 'libkallisti.a' "$map" || { echo "original ELF map does not prove KallistiOS archive linkage"; return 1; }
 test ! -s "$ART/original-demo/undefined-symbols.txt" || { echo "original ELF has unresolved symbols"; return 1; }
 sha256sum "$elf" > "$ART/original-demo/elf.sha256"
 python3 - "$ART/original-demo/build-report.json" "$elf" "$map" "$entry" <<'PY'
import hashlib,json,pathlib,sys
out,elf,mapfile,entry=sys.argv[1:]; p=pathlib.Path
d={"status":"PASS","elf":str(p(elf)),"elf_bytes":p(elf).stat().st_size,
 "elf_sha256":hashlib.sha256(p(elf).read_bytes()).hexdigest(),
 "map":str(p(mapfile)),"map_sha256":hashlib.sha256(p(mapfile).read_bytes()).hexdigest(),
 "entry_point":entry,"kallistiOS_linkage":"libkallisti.a"}
p(out).write_text(json.dumps(d,indent=2)+"\n")
PY
}
model_export() {
 source_model="$ROOT/examples/dreamcast/dcml12-neural-demo/model/navigation.dnm1"
 test -s "$source_model"
 cp "$source_model" "$ART/dcml12-neural-demo/model.dnm1"
 cp examples/dreamcast/dcml12-neural-demo/model/training-report.json "$ART/training/training-report.json"
 cp examples/dreamcast/dcml12-neural-demo/model/dnm1-export.json "$ART/training/dnm1-export.json"
 cp examples/dreamcast/dcml12-neural-demo/model/host-navigation.log "$ART/training/host-navigation-baseline.log"
 cp examples/dreamcast/dcml12-neural-demo/model/model-sha256.txt "$ART/training/model-sha256-source.txt"
 python3 - "$ART/dcml12-neural-demo/model.dnm1" "$MODEL_SHA" <<'PY'
import hashlib,pathlib,struct,sys,zlib
b=pathlib.Path(sys.argv[1]).read_bytes(); assert len(b)==1588; assert hashlib.sha256(b).hexdigest()==sys.argv[2]
m,v,a,i,h,o,q,n,c,f,r=struct.unpack_from("<4sHHHHHHIIII",b)
assert (m,v,a,i,h,o,q)==(b"DNM1",1,1,6,32,5,0) and n==1556 and len(b)==32+n and zlib.crc32(b[32:])&0xffffffff==c and f==0 and r==0
print("DNM1 structure, CRC32 and SHA-256 verified")
PY
 sha256sum "$ART/dcml12-neural-demo/model.dnm1" > "$ART/dcml12-neural-demo/model.sha256"
 python3 -m tools.dcml12.export.embed "$ART/dcml12-neural-demo/model.dnm1" --output "$ART/dcml12-neural-demo/navigation_dnm1.h" > "$ART/training/embed-report.json"
}
neural_build() {
 configure_kos_env
 timer_header="$KOS_BASE/kernel/arch/dreamcast/include/arch/timer.h"
 timer_source="$KOS_BASE/kernel/arch/dreamcast/kernel/timer.c"
 grep -q "uint64_t timer_ns_gettime64(void)" "$timer_header"
 grep -q "uint64_t timer_ns_gettime64(void)" "$timer_source"
 grep -q "80, 320, 1280, 5120, 20480" "$timer_source"
 printf "API=timer_ns_gettime64\\nDECLARATION=%s\\nIMPLEMENTATION=%s\\nTICK_RESOLUTION_NS=80\\nADAPTER=NOT_REQUIRED\\n" "$timer_header" "$timer_source" > "$ART/dcml12-neural-demo/timer-api-verification.txt"
 source_model="$ROOT/examples/dreamcast/dcml12-neural-demo/model/navigation.dnm1"
 test -s "$source_model" && test -s "$ART/dcml12-neural-demo/model.dnm1"
 cmp "$source_model" "$ART/dcml12-neural-demo/model.dnm1"
 echo "$MODEL_SHA  $source_model" | sha256sum -c -
 mkdir -p examples/dreamcast/dcml12-neural-demo/model
 cp "$ART/dcml12-neural-demo/model.dnm1" examples/dreamcast/dcml12-neural-demo/model/navigation.dnm1
 make -C examples/dreamcast/dcml12-neural-demo clean KOS_BASE="$KOS_BASE"
 make -C examples/dreamcast/dcml12-neural-demo KOS_BASE="$KOS_BASE" V=1
 elf="$ROOT/examples/dreamcast/dcml12-neural-demo/dcml12-neural-demo.elf"
 map="$ROOT/examples/dreamcast/dcml12-neural-demo/dcml12-neural-demo.map"
 test -s "$elf" && test -s "$map"
 cp "$elf" "$ART/dcml12-neural-demo/neural-demo.elf"
 cp "$map" "$ART/dcml12-neural-demo/neural-demo.map"
 cp "$source_model" "$ART/dcml12-neural-demo/model.dnm1"
 echo "$MODEL_SHA  $ART/dcml12-neural-demo/model.dnm1" | sha256sum -c -
 sh-elf-readelf -h "$elf" > "$ART/dcml12-neural-demo/elf-header.txt"
 sh-elf-readelf -l "$elf" > "$ART/dcml12-neural-demo/program-headers.txt"
 sh-elf-readelf -S "$elf" > "$ART/dcml12-neural-demo/elf-sections.txt"
 sh-elf-readelf -s "$elf" > "$ART/dcml12-neural-demo/elf-symbols.txt"
 sh-elf-nm -u "$elf" > "$ART/dcml12-neural-demo/undefined-symbols.txt"
 sh-elf-objdump -d "$elf" > "$ART/dcml12-neural-demo/neural-demo.dis"
 grep -Eq 'Machine:.*SuperH' "$ART/dcml12-neural-demo/elf-header.txt"
 grep -q 'libkallisti.a' "$map" || { echo "neural ELF map does not prove KallistiOS archive linkage"; return 1; }
 for symbol in dcml12_model_init dcml12_model_predict dcml12_nav_step dcml12_sha256; do
  grep -q "$symbol" "$ART/dcml12-neural-demo/elf-symbols.txt" || { echo "missing neural implementation symbol: $symbol"; return 1; }
 done
 test ! -s "$ART/dcml12-neural-demo/undefined-symbols.txt" || { echo "neural ELF has unresolved symbols"; return 1; }
 sha256sum "$elf" > "$ART/dcml12-neural-demo/neural-demo.elf.sha256"
 python3 - "$ART/dcml12-neural-demo/build-report.json" "$elf" "$map" "$ART/dcml12-neural-demo/model.dnm1" <<'PY'
import hashlib,json,pathlib,sys
out,elf,mapfile,model=sys.argv[1:]; p=pathlib.Path
sha=lambda x: hashlib.sha256(p(x).read_bytes()).hexdigest()
d={"status":"PASS","elf":str(p(elf)),"elf_bytes":p(elf).stat().st_size,"elf_sha256":sha(elf),
 "map":str(p(mapfile)),"map_sha256":sha(mapfile),"model_bytes":p(model).stat().st_size,
 "model_sha256":sha(model),"model_architecture":"DNM1 v1 MLP_RELU_F32 6/32/5",
 "inference_symbols":["dcml12_model_init","dcml12_model_predict","dcml12_nav_step","dcml12_sha256"]}
p(out).write_text(json.dumps(d,indent=2)+"\n")
PY
}
tests() {
 python3 -m compileall -q tools/dcml12 tests/dcml12; python3 -m unittest discover -s tests/dcml12 -v
 cc -std=c11 -O2 -Wall -Wextra -Werror -pedantic -I include tests/dcml12/test_sha256.c src/ml/dcml12_sha256.c -o "$ART/training/sha256-test"; "$ART/training/sha256-test"
 cc -std=c11 -O2 -Wall -Wextra -Werror -pedantic -I include tests/dcml12/dnm1_nav_runner.c src/ml/dcml12_nav.c src/ml/dcml12_model.c -lm -o "$ART/training/dnm1-nav-runner"
}
sanitize() {
 cc -std=c11 -O1 -g -Wall -Wextra -Werror -pedantic -fsanitize=address -fno-omit-frame-pointer -I include tests/dcml12/dnm1_nav_runner.c src/ml/dcml12_nav.c src/ml/dcml12_model.c -lm -o "$ART/training/dnm1-nav-asan"
 cc -std=c11 -O1 -g -Wall -Wextra -Werror -pedantic -fsanitize=undefined -fno-omit-frame-pointer -I include tests/dcml12/dnm1_nav_runner.c src/ml/dcml12_nav.c src/ml/dcml12_model.c -lm -o "$ART/training/dnm1-nav-ubsan"
 test -s "$ART/dcml12-neural-demo/model.dnm1"
 ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 "$ART/training/dnm1-nav-asan" "$ART/dcml12-neural-demo/model.dnm1" > "$ART/training/asan.log"
 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$ART/training/dnm1-nav-ubsan" "$ART/dcml12-neural-demo/model.dnm1" > "$ART/training/ubsan.log"
 echo "Host ASan and UBSan executions passed; these are not SH-4 sanitizer results."
}
evaluate() {
 test -s "$ART/training/dnm1-nav-runner" || tests
 "$ART/training/dnm1-nav-runner" "$ART/dcml12-neural-demo/model.dnm1" | tee "$ART/training/host-navigation.log"
 python3 - "$ART/training/host-navigation.log" "$ART/training/training-report.json" <<PY
import json,pathlib,re,sys
c=pathlib.Path(sys.argv[1]).read_text(); report=json.loads(pathlib.Path(sys.argv[2]).read_text());
match=re.search(r"C DNM1 navigation success: (\d+)/32",c)
assert match and int(match.group(1)) >= 30, c
assert report["seed"] == 42 and report["updates"] == 16 and report["requested_transitions"] == 32768
assert report["evaluation"]["episodes"] == 32 and report["evaluation"]["successes"] >= 30, report["evaluation"]
assert int(match.group(1)) == report["evaluation"]["successes"], (match.group(1),report["evaluation"])
print("Python/C11 deterministic navigation success parity verified:",match.group(1)+"/32")
PY
}
emulate() {
 test "$OFFLINE" = 0 || { echo "offline mode blocks Flycast download"; return 125; }
 bin="$ART/dcml12-neural-demo/Flycast.AppImage"
 curl -fL --retry 3 https://github.com/flyinghead/flycast/releases/download/v2.7/flycast-x86_64-2.7.AppImage -o "$bin"
 echo "$FLYCAST_SHA  $bin" | sha256sum -c -; chmod +x "$bin"; printf 'Flycast v2.7\n' > "$ART/dcml12-neural-demo/flycast-version.txt"; sha256sum "$bin" > "$ART/dcml12-neural-demo/flycast.sha256"
 test -s "$ART/dcml12-neural-demo/neural-demo.elf"; has xvfb-run || { echo "Xvfb unavailable"; return 125; }
 set +e; APPIMAGE_EXTRACT_AND_RUN=1 xvfb-run -a timeout --signal=INT --kill-after=10 120 "$bin" -config Debug:SerialConsoleEnabled=yes "$ART/dcml12-neural-demo/neural-demo.elf" > "$ART/dcml12-neural-demo/emulator.log" 2>&1; rc=$?; set -e
 printf '%s\n' "$rc" > "$ART/dcml12-neural-demo/emulator.exit"; has import || { echo "ImageMagick import unavailable"; return 125; }; import -window root "$ART/dcml12-neural-demo/screenshot.png"
 grep -E '^(DC-ML-12-R6.5|KallistiOS initialized:|SH-4 application initialized:|SCIF serial output:|DNM1 validation:|DNM1 SHA-256:|Neural inference:|Evaluation environments:|Completed episodes:|Successful episodes:|Failed episodes:|Success percentage:|Total reward centi:|Mean reward centi:|Mean episode length:|Inference calls:|Environment transitions:|Evaluation duration:|Inference latency|Environment step latency|DC-ML-12 ACCEPTANCE:)' "$ART/dcml12-neural-demo/emulator.log" > "$ART/dcml12-neural-demo/serial.log"
 python3 tools/dcml12/acceptance_parser.py --serial "$ART/dcml12-neural-demo/serial.log" --emulator-log "$ART/dcml12-neural-demo/emulator.log" --exit-code "$rc" --screenshot "$ART/dcml12-neural-demo/screenshot.png" --elf "$ART/dcml12-neural-demo/neural-demo.elf" --flycast-version-file "$ART/dcml12-neural-demo/flycast-version.txt" --flycast-sha256-file "$ART/dcml12-neural-demo/flycast.sha256" --model-sha256-file "$ART/dcml12-neural-demo/model.sha256" --output "$ART/dcml12-neural-demo/acceptance-report.json"
}
package() {
 test -s "$ART/original-demo/original-demo.elf"
 test -s "$ART/dcml12-neural-demo/neural-demo.elf"
 test -s "$ART/dcml12-neural-demo/model.dnm1"
 cp "$ART/kallistiOS/kos-archive-report.json" "$ART/deployment/kallistiOS-build-manifest.json"
 cp "$ART/kallistiOS/arm7-firmware-report.json" "$ART/deployment/arm7-firmware-manifest.json"
 cp "$ART/dcml12-neural-demo/timer-api-verification.txt" "$ART/deployment/timer-api-verification.txt"
 cp "$ART/toolchain/toolchain-report.json" "$ART/deployment/toolchain-manifest.json"
 cp "$ART/original-demo/build-report.json" "$ART/deployment/original-demo-build.json"
 cp "$ART/dcml12-neural-demo/build-report.json" "$ART/deployment/neural-demo-build.json"
 cp docs/DREAMCAST-HARDWARE-TEST.md "$ART/deployment/hardware-build-instructions.md"
 cp docs/DREAMCAST-HARDWARE-TEST.md "$ART/deployment/hardware-checklist.md"
 python3 - "$ART/deployment/deployment-manifest.json" "$ROOT" "$KOS_COMMIT" "$JOBS" <<'PY'
import hashlib,json,pathlib,platform,subprocess,sys
out,root,kos,jobs=sys.argv[1:]; root=pathlib.Path(root)
def sha(path):
 p=pathlib.Path(path)
 return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
def size(path):
 p=pathlib.Path(path)
 return p.stat().st_size if p.is_file() else None
def stage_seconds(stage):
 p=root/"artifacts/stages.tsv"
 for line in p.read_text().splitlines():
  fields=line.split("\t")
  if len(fields)==5 and fields[1]==stage: return int(fields[4])
 return None
def count_objects(path):
 return sum(1 for p in pathlib.Path(path).rglob("*.o") if p.is_file())
koslib=root/"artifacts/kallistiOS/kos-libraries.txt"
libraries=koslib.read_text().splitlines() if koslib.is_file() else []
compile_log=root/"artifacts/kallistiOS/kos-build.log"
compile_units=sum(1 for line in compile_log.read_text(errors="replace").splitlines() if " -c " in line) if compile_log.is_file() else None
archive_rows=(root/"artifacts/kallistiOS/kos-library-architectures.txt").read_text().splitlines()
sh4_archive_members=sum(int(row.split("\t")[1]) for row in archive_rows)
tool=json.loads((root/"artifacts/toolchain/toolchain-report.json").read_text())
arm7=json.loads((root/"artifacts/kallistiOS/arm7-firmware-report.json").read_text())
doc={"milestone":"DC-ML-12-R6.5","repository":"ljrseals-dev/dc-sdk",
 "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip(),
 "branch":subprocess.check_output(["git","branch","--show-current"],cwd=root,text=True).strip(),
 "host_architecture":platform.machine(),"target_architecture":tool.get("target"),
 "gcc_version":tool.get("gcc"),"binutils_version":tool.get("binutils"),
 "newlib_libc_sha256":tool.get("newlib_libc_sha256"),"arm7_firmware_mode":arm7.get("mode"),"arm7_firmware_sha256":arm7.get("firmware_sha256"),"kallistiOS_commit":kos,
 "parallel_jobs":int(jobs),"toolchain_stage_seconds":stage_seconds("sh4-toolchain-smoke"),
 "kallistiOS_stage_seconds":stage_seconds("kallistiOS-build"),
 "kallistiOS_object_count":count_objects(root/"kos"),
 "sh4_archive_member_count":sh4_archive_members,
 "kallistiOS_library_count":len(libraries),"compile_units_observed_in_log":compile_units,
 "original_elf_bytes":size(root/"artifacts/original-demo/original-demo.elf"),
 "original_elf_sha256":sha(root/"artifacts/original-demo/original-demo.elf"),
 "neural_elf_bytes":size(root/"artifacts/dcml12-neural-demo/neural-demo.elf"),
 "neural_elf_sha256":sha(root/"artifacts/dcml12-neural-demo/neural-demo.elf"),
 "model_bytes":size(root/"artifacts/dcml12-neural-demo/model.dnm1"),
 "model_sha256":sha(root/"artifacts/dcml12-neural-demo/model.dnm1"),
 "component_build_durations":{"gcc_seconds":None,"binutils_seconds":None,"newlib_seconds":None,
  "note":"The pinned dc-chain bootstrap is currently timed as one stage; per-component timing is not emitted by the upstream build scripts."},
 "physical_hardware_acceptance":"BLOCKED"}
pathlib.Path(out).write_text(json.dumps(doc,indent=2)+"\n")
PY
 (cd "$ART" && find . -type f ! -path './deployment/SHA256SUMS' -print0 | sort -z | xargs -0 sha256sum) > "$ART/deployment/SHA256SUMS"
}
full() {
 ok=1
 stage 01 repository-verification repo_verify || ok=0
 stage 02 branch-verification branch_verify || ok=0
 stage 03 dependency-preflight deps || ok=0
 stage 04 submodule-verification submodule_verify || ok=0
 if test "$ok" = 1 || test "$KEEP_GOING" = 1; then stage 05 host-tests tests || ok=0; else blocked 05 host-tests; fi
 if test "$ok" = 1; then stage 06 dnm1-export-integrity model_export || ok=0; else blocked 06 dnm1-export-integrity; fi
 if test "$ok" = 1; then stage 07 host-sanitizers sanitize || ok=0; else blocked 07 host-sanitizers; fi
 if test "$ok" = 1; then stage 08 sh4-toolchain-smoke bootstrap || ok=0; else blocked 08 sh4-toolchain-smoke; fi
 if test "$ok" = 1; then stage 09 kallistiOS-build kos_build || ok=0; else blocked 09 kallistiOS-build; fi
 if test "$ok" = 1; then stage 10 original-elf-build original_build || ok=0; else blocked 10 original-elf-build; fi
 if test "$ok" = 1; then stage 11 neural-elf-build neural_build || ok=0; else blocked 11 neural-elf-build; fi
 if test "$ok" = 1; then stage 12 navigation-evaluation evaluate || ok=0; else blocked 12 navigation-evaluation; fi
 if test "$ok" = 1; then stage 13 deployment-package package || ok=0; else blocked 13 deployment-package; fi
 if test "$ok" = 1 && test "$SKIP_EMULATOR" = 0; then
  stage 14 flycast-scif-acceptance emulate || ok=0
  if test "$ok" = 1; then stage 15 deployment-package-refresh package || ok=0; fi
 elif test "$SKIP_EMULATOR" = 1; then
  notrun 14 flycast-scif-acceptance
 else
  blocked 14 flycast-scif-acceptance
 fi
 test "$ok" = 1
}

export ROOT KOS_COMMIT MODEL_SHA FLYCAST_SHA BRANCH ART LOG REPORT JOBS OFFLINE SKIP_EMULATOR KEEP_GOING YES
export -f log write_report record stage blocked notrun has deps install_deps repo_verify branch_verify submodule_verify
export -f configure_kos_env bootstrap kos_build original_build model_export neural_build tests sanitize evaluate emulate package full

while (($#)); do
 case "$1" in
 --help) usage; exit 0;;
 --check-dependencies|--install-dependencies|--bootstrap-toolchain|--build-kos|--build-original|--build-neural|--test|--sanitize|--evaluate|--emulate|--package|--full) test -z "$ACTION" || { echo "choose one action"; exit 2; }; ACTION=$1;;
 --jobs) shift; test "$#" -gt 0 || { echo "--jobs requires value"; exit 2; }; JOBS=$1; [[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "invalid jobs"; exit 2; };;
 --offline) OFFLINE=1;; --skip-emulator) SKIP_EMULATOR=1;; --keep-going) KEEP_GOING=1;; --yes) YES=1;;
 *) echo "unknown argument: $1"; exit 2;;
 esac
 shift
done
test -n "$ACTION" || { usage; exit 2; }
case "$ACTION" in
 --check-dependencies) stage 03 dependency-preflight deps;;
 --install-dependencies) stage 03 install-dependencies install_deps;;
 --bootstrap-toolchain) stage 08 sh4-toolchain-smoke bootstrap;;
 --build-kos) stage 09 kallistiOS-build kos_build;;
 --build-original) stage 10 original-elf-build original_build;;
 --build-neural) stage 11 neural-elf-build neural_build;;
 --test) stage 05 host-tests tests;;
 --sanitize) stage 06 host-sanitizers sanitize;;
 --evaluate) stage 12 navigation-evaluation evaluate;;
 --emulate) stage 13 flycast-scif-acceptance emulate;;
 --package) stage 14 deployment-package package;;
 --full) full;;
esac
write_report
 || { echo "expected ARM7 Binutils 2.43, got $ARM7_BINUTILS_VERSION"; return 1; }
 else
  ARM7_BUILD_MODE=prebuilt-firmware
  ARM7_COMPILER_VERSION=NOT_AVAILABLE
  ARM7_BINUTILS_VERSION=NOT_AVAILABLE
  test -s "$KOS_BASE/kernel/arch/dreamcast/sound/arm/stream.drv.prebuilt" || { echo "ARM7 compiler unavailable and pinned AICA firmware fallback missing"; return 1; }
 fi
 printf 'KOS_BASE=%s\nKOS_CC_BASE=%s\nKOS_ARCH=%s\nKOS_SUBARCH=%s\nKOS_CC_PREFIX=%s\nKOS_SH4_PRECISION=%s\nDC_ARM_CC=%s\nARM7_BUILD_MODE=%s\nARM7_COMPILER_VERSION=%s\nARM7_BINUTILS_VERSION=%s\n' "$KOS_BASE" "$KOS_CC_BASE" "$KOS_ARCH" "$KOS_SUBARCH" "$KOS_CC_PREFIX" "$KOS_SH4_PRECISION" "$DC_ARM_CC" "$ARM7_BUILD_MODE" "$ARM7_COMPILER_VERSION" "$ARM7_BINUTILS_VERSION" > "$ART/kallistiOS/kos-environment.txt"
}
bootstrap() {
 KOS_BASE="$ROOT/kos"; KOS_CC_BASE=/opt/toolchains/dc/sh-elf
 export KOS_BASE KOS_CC_BASE JOBS
 profile="$KOS_BASE/utils/dc-chain/profiles/profile.stable.mk"
 test -s "$profile" || { echo "pinned dc-chain stable profile missing: $profile"; return 1; }
 grep -Fxq 'sh_binutils_ver=2.43' "$profile" || { echo "stable profile Binutils pin mismatch"; return 1; }
 grep -Fxq 'sh_gcc_ver=13.2.0' "$profile" || { echo "stable profile GCC pin mismatch"; return 1; }
 grep -Fxq 'newlib_ver=4.3.0.20230120' "$profile" || { echo "stable profile Newlib pin mismatch"; return 1; }
 grep -Fxq 'arm_binutils_ver=2.43' "$profile" || { echo "stable profile ARM Binutils pin mismatch"; return 1; }
 grep -Fxq 'arm_gcc_ver=8.5.0' "$profile" || { echo "stable profile ARM GCC pin mismatch"; return 1; }
 if test "$OFFLINE" = 1; then
  test -x "$KOS_CC_BASE/bin/sh-elf-gcc" || { echo "offline: SH-4 compiler unavailable; no downloads attempted"; return 125; }
 else
  bash toolchain/dc-chain/bootstrap-sh4.sh
 fi
 export PATH="$KOS_CC_BASE/bin:$PATH"
 gcc_version="$(sh-elf-gcc -dumpfullversion -dumpversion)"
 target="$(sh-elf-gcc -dumpmachine)"
 ld_version="$(sh-elf-ld --version | sed -n '1p')"
 test "$gcc_version" = 13.2.0 || { echo "expected GCC 13.2.0, got $gcc_version"; return 1; }
 test "$target" = sh-elf || { echo "expected sh-elf target, got $target"; return 1; }
 printf '%s\n' "$ld_version" | grep -Eq 'GNU ld .* 2\.43$' || { echo "expected Binutils 2.43, got: $ld_version"; return 1; }
 for t in sh-elf-gcc sh-elf-g++ sh-elf-ld sh-elf-ar sh-elf-nm sh-elf-readelf sh-elf-objdump sh-elf-size; do
  tool_path="$(command -v "$t")"; test -x "$tool_path"; printf '%s ' "$t"; sha256sum "$tool_path"
 done > "$ART/toolchain/toolchain-manifest.txt"
 sh-elf-gcc --version > "$ART/toolchain/gcc-version.txt"
 sh-elf-ld --version > "$ART/toolchain/binutils-version.txt"
 sh-elf-gcc -dumpmachine > "$ART/toolchain/target-triplet.txt"
 sh-elf-gcc -print-multi-lib > "$ART/toolchain/multilibs.txt"
 sh-elf-gcc -print-multi-directory > "$ART/toolchain/selected-multilib.txt"
 sh-elf-gcc -m4-single -print-multi-directory > "$ART/toolchain/selected-m4-single-multilib.txt"
 test "$(cat "$ART/toolchain/selected-m4-single-multilib.txt")" = "." || { echo "KOS m4-single ABI did not select the default multilib"; return 1; }
 grep -q 'm4-single-only' "$ART/toolchain/multilibs.txt" || { echo "m4-single-only alternate multilib unavailable"; return 1; }
 mkdir -p "$ART/toolchain/sh4-smoke-test"
 smoke="$ART/toolchain/sh4-smoke-test"
 printf '#include <stdint.h>\nvolatile uint32_t dcml12_sh4_smoke_value=0x12345678u;\nuint32_t dcml12_sh4_smoke_test(uint32_t x){return x^dcml12_sh4_smoke_value;}\n' > "$smoke/smoke-test.c"
 printf '%q ' sh-elf-gcc -m4-single -std=c11 -Wall -Wextra -Werror -c "$smoke/smoke-test.c" -o "$smoke/smoke-test.o" > "$smoke/compiler-command.txt"
 printf '\n' >> "$smoke/compiler-command.txt"
 sh-elf-gcc -m4-single -std=c11 -Wall -Wextra -Werror -c "$smoke/smoke-test.c" -o "$smoke/smoke-test.o"
 sh-elf-readelf -h "$smoke/smoke-test.o" > "$smoke/elf-header.txt"
 grep -Eq 'Machine:.*SuperH' "$smoke/elf-header.txt"
 grep -Eiq 'Flags:.*sh4' "$smoke/elf-header.txt"
 sh-elf-readelf -S "$smoke/smoke-test.o" > "$smoke/elf-sections.txt"
 sh-elf-readelf -s "$smoke/smoke-test.o" > "$smoke/elf-symbols.txt"
 sh-elf-readelf -A "$smoke/smoke-test.o" > "$smoke/abi-attributes.txt"
 sh-elf-objdump -d "$smoke/smoke-test.o" > "$smoke/disassembly.txt"
 grep -q 'dcml12_sh4_smoke_test' "$smoke/elf-symbols.txt"
 grep -q 'dcml12_sh4_smoke_value' "$smoke/elf-symbols.txt"
 sha256sum "$smoke/smoke-test.o" > "$smoke/object.sha256"
 libc="$(sh-elf-gcc -print-file-name=libc.a)"
 test -s "$libc" || { echo "Newlib libc archive missing: $libc"; return 1; }
 sh-elf-objdump -f "$libc" > "$ART/toolchain/newlib-libc-object-formats.txt"
 grep -q 'architecture: sh' "$ART/toolchain/newlib-libc-object-formats.txt" || { echo "Newlib archive has no SH objects"; return 1; }
 printf '%s\n' "$libc" > "$ART/toolchain/newlib-libc-path.txt"
 sha256sum "$libc" > "$ART/toolchain/newlib-libc.sha256"
 printf '4.3.0.20230120\n' > "$ART/toolchain/newlib-version.txt"
 python3 - "$ART/toolchain/sh4-smoke-test/verification-report.json" "$gcc_version" "$ld_version" "$target" "$libc" "$smoke/smoke-test.o" "$profile" "$ART/toolchain/toolchain-manifest.txt" <<'PY'
import hashlib,json,pathlib,subprocess,sys
out,gcc,binutils,target,libc,obj,profile,manifest=sys.argv[1:]
def sha(path): return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
tools={}
for line in pathlib.Path(manifest).read_text().splitlines():
    fields=line.split()
    if len(fields)==3:
        tools[fields[0]]={"sha256":fields[1],"path":fields[2]}
p=pathlib.Path(out)
data={"status":"PASS","gcc":gcc,"binutils":binutils,"target":target,
 "newlib_version":"4.3.0.20230120","stable_profile":str(pathlib.Path(profile).resolve()),
 "newlib_libc":str(pathlib.Path(libc).resolve()),"newlib_libc_sha256":sha(libc),
 "tool_binaries":tools,
 "smoke_object":str(pathlib.Path(obj).resolve()),"smoke_object_sha256":sha(obj),
 "smoke_object_bytes":pathlib.Path(obj).stat().st_size,
 "elf_header":subprocess.check_output(["sh-elf-readelf","-h",obj],text=True),
 "multilibs":subprocess.check_output(["sh-elf-gcc","-print-multi-lib"],text=True),
 "m4_single_multilib":subprocess.check_output(["sh-elf-gcc","-m4-single","-print-multi-directory"],text=True).strip()}
p.write_text(json.dumps(data,indent=2)+"\n")
PY
 cp "$ART/toolchain/sh4-smoke-test/verification-report.json" "$ART/toolchain/toolchain-report.json"
}
kos_build() {
 configure_kos_env
 test "$(git -C "$KOS_BASE" rev-parse HEAD)" = "$KOS_COMMIT"
 make -C "$KOS_BASE" -j"$JOBS" 2>&1 | tee "$ART/kallistiOS/kos-build.log"
 arm_dir="$KOS_BASE/kernel/arch/dreamcast/sound/arm"
 test -s "$arm_dir/stream.drv" || { echo "KallistiOS AICA/ARM7 firmware output missing"; return 1; }
 if test -x "$DC_ARM_CC"; then
  arm_mode=compiler
  arm_version="$("$DC_ARM_CC" -dumpfullversion -dumpversion)"
  arm_source_sha256=NOT_APPLICABLE
 else
  arm_mode=prebuilt-firmware
  arm_version=NOT_AVAILABLE
  cmp "$arm_dir/stream.drv.prebuilt" "$arm_dir/stream.drv"
  arm_source_sha256="$(sha256sum "$arm_dir/stream.drv.prebuilt" | awk '{print $1}')"
 fi
 python3 - "$ART/kallistiOS/arm7-firmware-report.json" "$arm_mode" "$arm_version" "$arm_dir/stream.drv" "$arm_source_sha256" <<'PY'
import hashlib,json,pathlib,sys
out,mode,version,firmware,source_sha=sys.argv[1:]
p=pathlib.Path(firmware)
doc={"status":"PASS","mode":mode,"compiler_version":version,
 "firmware_path":str(p.resolve()),"firmware_bytes":p.stat().st_size,
 "firmware_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
 "prebuilt_source_sha256":source_sha}
pathlib.Path(out).write_text(json.dumps(doc,indent=2)+"\n")
PY
 archive="$KOS_BASE/lib/dreamcast/libkallisti.a"
 test -s "$archive" || { echo "missing or empty KallistiOS primary archive: $archive"; return 1; }
 sh-elf-ar t "$archive" > "$ART/kallistiOS/kos-archive-members.txt"
 test -s "$ART/kallistiOS/kos-archive-members.txt"
 sh-elf-nm -g --defined-only "$archive" > "$ART/kallistiOS/kos-symbols.txt"
 grep -q "timer_ns_gettime64" "$ART/kallistiOS/kos-symbols.txt" || { echo "pinned KOS timer_ns_gettime64 symbol missing from libkallisti.a"; return 1; }
 sh-elf-nm -u "$archive" > "$ART/kallistiOS/kos-undefined-symbols.txt"
 sha256sum "$archive" > "$ART/kallistiOS/libkallisti.sha256"
 find "$KOS_BASE" -type f -path '*/lib/dreamcast/*.a' -print | sort > "$ART/kallistiOS/kos-libraries.txt"
 test -s "$ART/kallistiOS/kos-libraries.txt"
 : > "$ART/kallistiOS/kos-library-architectures.txt"
 while IFS= read -r lib; do
  test -s "$lib" || { echo "empty supporting archive: $lib"; return 1; }
  members="$(sh-elf-ar t "$lib")"
  test -n "$members" || { echo "archive has no members: $lib"; return 1; }
  formats="$(sh-elf-objdump -f "$lib")"
  member_count="$(printf '%s\n' "$members" | wc -l)"
  sh_member_count="$(printf '%s\n' "$formats" | awk '/architecture: sh/ {count++} END {print count+0}')"
  test "$sh_member_count" -eq "$member_count" || { echo "archive contains non-SH or unreadable members: $lib (members=$member_count SH=$sh_member_count)"; return 1; }
  printf '%s\t%s\t%s\n' "$lib" "$member_count" "$(sha256sum "$lib" | awk '{print $1}')" >> "$ART/kallistiOS/kos-library-architectures.txt"
 done < "$ART/kallistiOS/kos-libraries.txt"
 sh-elf-objdump -f "$archive" > "$ART/kallistiOS/kos-archive-object-formats.txt"
 find "$KOS_BASE/include" -type f -name '*.h' -print | sort > "$ART/kallistiOS/kos-headers.txt"
 python3 - "$ART/kallistiOS" "$archive" "$KOS_BASE" "$JOBS" <<'PY'
import hashlib,json,pathlib,subprocess,sys
out,archive,kos,jobs=sys.argv[1:]; out=pathlib.Path(out); archive=pathlib.Path(archive); kos=pathlib.Path(kos)
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
libs=[pathlib.Path(x) for x in (out/"kos-libraries.txt").read_text().splitlines()]
headers=(out/"kos-headers.txt").read_text().splitlines()
members=(out/"kos-archive-members.txt").read_text().splitlines()
report={"status":"PASS","kallistiOS_commit":subprocess.check_output(["git","-C",str(kos),"rev-parse","HEAD"],text=True).strip(),
 "primary_archive":str(archive),"primary_archive_sha256":digest(archive),"primary_member_count":len(members),
 "libraries":[{"path":str(p),"bytes":p.stat().st_size,"sha256":digest(p)} for p in libs],
 "library_count":len(libs),"header_count":len(headers),"parallel_jobs":int(jobs)}
(out/"kos-archive-report.json").write_text(json.dumps(report,indent=2)+"\n")
(out/"kos-library-report.json").write_text(json.dumps({"status":"PASS","libraries":report["libraries"]},indent=2)+"\n")
(out/"kos-header-report.json").write_text(json.dumps({"status":"PASS","header_count":len(headers),"include_root":str(kos/"include")},indent=2)+"\n")
PY
 cp "$ART/toolchain/toolchain-report.json" "$ART/kallistiOS/kos-toolchain-report.json"
}
original_build() {
 configure_kos_env
 make -C examples/dreamcast/logic-demo clean KOS_BASE="$KOS_BASE"
 make -C examples/dreamcast/logic-demo KOS_BASE="$KOS_BASE" V=1
 elf="$ROOT/examples/dreamcast/logic-demo/logic-demo.elf"
 map="$ROOT/examples/dreamcast/logic-demo/logic-demo.map"
 test -s "$elf" && test -s "$map"
 cp "$elf" "$ART/original-demo/original-demo.elf"
 cp "$map" "$ART/original-demo/original-demo.map"
 sh-elf-readelf -h "$elf" > "$ART/original-demo/elf-header.txt"
 sh-elf-readelf -l "$elf" > "$ART/original-demo/program-headers.txt"
 sh-elf-readelf -S "$elf" > "$ART/original-demo/elf-sections.txt"
 sh-elf-readelf -s "$elf" > "$ART/original-demo/elf-symbols.txt"
 sh-elf-nm -u "$elf" > "$ART/original-demo/undefined-symbols.txt"
 grep -Eq 'Machine:.*SuperH' "$ART/original-demo/elf-header.txt"
 entry="$(awk '/Entry point address:/ {print $4}' "$ART/original-demo/elf-header.txt")"
 test -n "$entry" && test "$entry" != 0x0
 grep -q 'libkallisti.a' "$map" || { echo "original ELF map does not prove KallistiOS archive linkage"; return 1; }
 test ! -s "$ART/original-demo/undefined-symbols.txt" || { echo "original ELF has unresolved symbols"; return 1; }
 sha256sum "$elf" > "$ART/original-demo/elf.sha256"
 python3 - "$ART/original-demo/build-report.json" "$elf" "$map" "$entry" <<'PY'
import hashlib,json,pathlib,sys
out,elf,mapfile,entry=sys.argv[1:]; p=pathlib.Path
d={"status":"PASS","elf":str(p(elf)),"elf_bytes":p(elf).stat().st_size,
 "elf_sha256":hashlib.sha256(p(elf).read_bytes()).hexdigest(),
 "map":str(p(mapfile)),"map_sha256":hashlib.sha256(p(mapfile).read_bytes()).hexdigest(),
 "entry_point":entry,"kallistiOS_linkage":"libkallisti.a"}
p(out).write_text(json.dumps(d,indent=2)+"\n")
PY
}
model_export() {
 source_model="$ROOT/examples/dreamcast/dcml12-neural-demo/model/navigation.dnm1"
 test -s "$source_model"
 cp "$source_model" "$ART/dcml12-neural-demo/model.dnm1"
 cp examples/dreamcast/dcml12-neural-demo/model/training-report.json "$ART/training/training-report.json"
 cp examples/dreamcast/dcml12-neural-demo/model/dnm1-export.json "$ART/training/dnm1-export.json"
 cp examples/dreamcast/dcml12-neural-demo/model/host-navigation.log "$ART/training/host-navigation-baseline.log"
 cp examples/dreamcast/dcml12-neural-demo/model/model-sha256.txt "$ART/training/model-sha256-source.txt"
 python3 - "$ART/dcml12-neural-demo/model.dnm1" "$MODEL_SHA" <<'PY'
import hashlib,pathlib,struct,sys,zlib
b=pathlib.Path(sys.argv[1]).read_bytes(); assert len(b)==1588; assert hashlib.sha256(b).hexdigest()==sys.argv[2]
m,v,a,i,h,o,q,n,c,f,r=struct.unpack_from("<4sHHHHHHIIII",b)
assert (m,v,a,i,h,o,q)==(b"DNM1",1,1,6,32,5,0) and n==1556 and len(b)==32+n and zlib.crc32(b[32:])&0xffffffff==c and f==0 and r==0
print("DNM1 structure, CRC32 and SHA-256 verified")
PY
 sha256sum "$ART/dcml12-neural-demo/model.dnm1" > "$ART/dcml12-neural-demo/model.sha256"
 python3 -m tools.dcml12.export.embed "$ART/dcml12-neural-demo/model.dnm1" --output "$ART/dcml12-neural-demo/navigation_dnm1.h" > "$ART/training/embed-report.json"
}
neural_build() {
 configure_kos_env
 timer_header="$KOS_BASE/kernel/arch/dreamcast/include/arch/timer.h"
 timer_source="$KOS_BASE/kernel/arch/dreamcast/kernel/timer.c"
 grep -q "uint64_t timer_ns_gettime64(void)" "$timer_header"
 grep -q "uint64_t timer_ns_gettime64(void)" "$timer_source"
 grep -q "80, 320, 1280, 5120, 20480" "$timer_source"
 printf "API=timer_ns_gettime64\\nDECLARATION=%s\\nIMPLEMENTATION=%s\\nTICK_RESOLUTION_NS=80\\nADAPTER=NOT_REQUIRED\\n" "$timer_header" "$timer_source" > "$ART/dcml12-neural-demo/timer-api-verification.txt"
 source_model="$ROOT/examples/dreamcast/dcml12-neural-demo/model/navigation.dnm1"
 test -s "$source_model" && test -s "$ART/dcml12-neural-demo/model.dnm1"
 cmp "$source_model" "$ART/dcml12-neural-demo/model.dnm1"
 echo "$MODEL_SHA  $source_model" | sha256sum -c -
 mkdir -p examples/dreamcast/dcml12-neural-demo/model
 cp "$ART/dcml12-neural-demo/model.dnm1" examples/dreamcast/dcml12-neural-demo/model/navigation.dnm1
 make -C examples/dreamcast/dcml12-neural-demo clean KOS_BASE="$KOS_BASE"
 make -C examples/dreamcast/dcml12-neural-demo KOS_BASE="$KOS_BASE" V=1
 elf="$ROOT/examples/dreamcast/dcml12-neural-demo/dcml12-neural-demo.elf"
 map="$ROOT/examples/dreamcast/dcml12-neural-demo/dcml12-neural-demo.map"
 test -s "$elf" && test -s "$map"
 cp "$elf" "$ART/dcml12-neural-demo/neural-demo.elf"
 cp "$map" "$ART/dcml12-neural-demo/neural-demo.map"
 cp "$source_model" "$ART/dcml12-neural-demo/model.dnm1"
 echo "$MODEL_SHA  $ART/dcml12-neural-demo/model.dnm1" | sha256sum -c -
 sh-elf-readelf -h "$elf" > "$ART/dcml12-neural-demo/elf-header.txt"
 sh-elf-readelf -l "$elf" > "$ART/dcml12-neural-demo/program-headers.txt"
 sh-elf-readelf -S "$elf" > "$ART/dcml12-neural-demo/elf-sections.txt"
 sh-elf-readelf -s "$elf" > "$ART/dcml12-neural-demo/elf-symbols.txt"
 sh-elf-nm -u "$elf" > "$ART/dcml12-neural-demo/undefined-symbols.txt"
 sh-elf-objdump -d "$elf" > "$ART/dcml12-neural-demo/neural-demo.dis"
 grep -Eq 'Machine:.*SuperH' "$ART/dcml12-neural-demo/elf-header.txt"
 grep -q 'libkallisti.a' "$map" || { echo "neural ELF map does not prove KallistiOS archive linkage"; return 1; }
 for symbol in dcml12_model_init dcml12_model_predict dcml12_nav_step dcml12_sha256; do
  grep -q "$symbol" "$ART/dcml12-neural-demo/elf-symbols.txt" || { echo "missing neural implementation symbol: $symbol"; return 1; }
 done
 test ! -s "$ART/dcml12-neural-demo/undefined-symbols.txt" || { echo "neural ELF has unresolved symbols"; return 1; }
 sha256sum "$elf" > "$ART/dcml12-neural-demo/neural-demo.elf.sha256"
 python3 - "$ART/dcml12-neural-demo/build-report.json" "$elf" "$map" "$ART/dcml12-neural-demo/model.dnm1" <<'PY'
import hashlib,json,pathlib,sys
out,elf,mapfile,model=sys.argv[1:]; p=pathlib.Path
sha=lambda x: hashlib.sha256(p(x).read_bytes()).hexdigest()
d={"status":"PASS","elf":str(p(elf)),"elf_bytes":p(elf).stat().st_size,"elf_sha256":sha(elf),
 "map":str(p(mapfile)),"map_sha256":sha(mapfile),"model_bytes":p(model).stat().st_size,
 "model_sha256":sha(model),"model_architecture":"DNM1 v1 MLP_RELU_F32 6/32/5",
 "inference_symbols":["dcml12_model_init","dcml12_model_predict","dcml12_nav_step","dcml12_sha256"]}
p(out).write_text(json.dumps(d,indent=2)+"\n")
PY
}
tests() {
 python3 -m compileall -q tools/dcml12 tests/dcml12; python3 -m unittest discover -s tests/dcml12 -v
 cc -std=c11 -O2 -Wall -Wextra -Werror -pedantic -I include tests/dcml12/test_sha256.c src/ml/dcml12_sha256.c -o "$ART/training/sha256-test"; "$ART/training/sha256-test"
 cc -std=c11 -O2 -Wall -Wextra -Werror -pedantic -I include tests/dcml12/dnm1_nav_runner.c src/ml/dcml12_nav.c src/ml/dcml12_model.c -lm -o "$ART/training/dnm1-nav-runner"
}
sanitize() {
 cc -std=c11 -O1 -g -Wall -Wextra -Werror -pedantic -fsanitize=address -fno-omit-frame-pointer -I include tests/dcml12/dnm1_nav_runner.c src/ml/dcml12_nav.c src/ml/dcml12_model.c -lm -o "$ART/training/dnm1-nav-asan"
 cc -std=c11 -O1 -g -Wall -Wextra -Werror -pedantic -fsanitize=undefined -fno-omit-frame-pointer -I include tests/dcml12/dnm1_nav_runner.c src/ml/dcml12_nav.c src/ml/dcml12_model.c -lm -o "$ART/training/dnm1-nav-ubsan"
 test -s "$ART/dcml12-neural-demo/model.dnm1"
 ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 "$ART/training/dnm1-nav-asan" "$ART/dcml12-neural-demo/model.dnm1" > "$ART/training/asan.log"
 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$ART/training/dnm1-nav-ubsan" "$ART/dcml12-neural-demo/model.dnm1" > "$ART/training/ubsan.log"
 echo "Host ASan and UBSan executions passed; these are not SH-4 sanitizer results."
}
evaluate() {
 test -s "$ART/training/dnm1-nav-runner" || tests
 "$ART/training/dnm1-nav-runner" "$ART/dcml12-neural-demo/model.dnm1" | tee "$ART/training/host-navigation.log"
 python3 - "$ART/training/host-navigation.log" "$ART/training/training-report.json" <<PY
import json,pathlib,re,sys
c=pathlib.Path(sys.argv[1]).read_text(); report=json.loads(pathlib.Path(sys.argv[2]).read_text());
match=re.search(r"C DNM1 navigation success: (\d+)/32",c)
assert match and int(match.group(1)) >= 30, c
assert report["seed"] == 42 and report["updates"] == 16 and report["requested_transitions"] == 32768
assert report["evaluation"]["episodes"] == 32 and report["evaluation"]["successes"] >= 30, report["evaluation"]
assert int(match.group(1)) == report["evaluation"]["successes"], (match.group(1),report["evaluation"])
print("Python/C11 deterministic navigation success parity verified:",match.group(1)+"/32")
PY
}
emulate() {
 test "$OFFLINE" = 0 || { echo "offline mode blocks Flycast download"; return 125; }
 bin="$ART/dcml12-neural-demo/Flycast.AppImage"
 curl -fL --retry 3 https://github.com/flyinghead/flycast/releases/download/v2.7/flycast-x86_64-2.7.AppImage -o "$bin"
 echo "$FLYCAST_SHA  $bin" | sha256sum -c -; chmod +x "$bin"; printf 'Flycast v2.7\n' > "$ART/dcml12-neural-demo/flycast-version.txt"; sha256sum "$bin" > "$ART/dcml12-neural-demo/flycast.sha256"
 test -s "$ART/dcml12-neural-demo/neural-demo.elf"; has xvfb-run || { echo "Xvfb unavailable"; return 125; }
 set +e; APPIMAGE_EXTRACT_AND_RUN=1 xvfb-run -a timeout --signal=INT --kill-after=10 120 "$bin" -config Debug:SerialConsoleEnabled=yes "$ART/dcml12-neural-demo/neural-demo.elf" > "$ART/dcml12-neural-demo/emulator.log" 2>&1; rc=$?; set -e
 printf '%s\n' "$rc" > "$ART/dcml12-neural-demo/emulator.exit"; has import || { echo "ImageMagick import unavailable"; return 125; }; import -window root "$ART/dcml12-neural-demo/screenshot.png"
 grep -E '^(DC-ML-12-R6.5|KallistiOS initialized:|SH-4 application initialized:|SCIF serial output:|DNM1 validation:|DNM1 SHA-256:|Neural inference:|Evaluation environments:|Completed episodes:|Successful episodes:|Failed episodes:|Success percentage:|Total reward centi:|Mean reward centi:|Mean episode length:|Inference calls:|Environment transitions:|Evaluation duration:|Inference latency|Environment step latency|DC-ML-12 ACCEPTANCE:)' "$ART/dcml12-neural-demo/emulator.log" > "$ART/dcml12-neural-demo/serial.log"
 python3 tools/dcml12/acceptance_parser.py --serial "$ART/dcml12-neural-demo/serial.log" --emulator-log "$ART/dcml12-neural-demo/emulator.log" --exit-code "$rc" --screenshot "$ART/dcml12-neural-demo/screenshot.png" --elf "$ART/dcml12-neural-demo/neural-demo.elf" --flycast-version-file "$ART/dcml12-neural-demo/flycast-version.txt" --flycast-sha256-file "$ART/dcml12-neural-demo/flycast.sha256" --model-sha256-file "$ART/dcml12-neural-demo/model.sha256" --output "$ART/dcml12-neural-demo/acceptance-report.json"
}
package() {
 test -s "$ART/original-demo/original-demo.elf"
 test -s "$ART/dcml12-neural-demo/neural-demo.elf"
 test -s "$ART/dcml12-neural-demo/model.dnm1"
 cp "$ART/kallistiOS/kos-archive-report.json" "$ART/deployment/kallistiOS-build-manifest.json"
 cp "$ART/kallistiOS/arm7-firmware-report.json" "$ART/deployment/arm7-firmware-manifest.json"
 cp "$ART/dcml12-neural-demo/timer-api-verification.txt" "$ART/deployment/timer-api-verification.txt"
 cp "$ART/toolchain/toolchain-report.json" "$ART/deployment/toolchain-manifest.json"
 cp "$ART/original-demo/build-report.json" "$ART/deployment/original-demo-build.json"
 cp "$ART/dcml12-neural-demo/build-report.json" "$ART/deployment/neural-demo-build.json"
 cp docs/DREAMCAST-HARDWARE-TEST.md "$ART/deployment/hardware-build-instructions.md"
 cp docs/DREAMCAST-HARDWARE-TEST.md "$ART/deployment/hardware-checklist.md"
 python3 - "$ART/deployment/deployment-manifest.json" "$ROOT" "$KOS_COMMIT" "$JOBS" <<'PY'
import hashlib,json,pathlib,platform,subprocess,sys
out,root,kos,jobs=sys.argv[1:]; root=pathlib.Path(root)
def sha(path):
 p=pathlib.Path(path)
 return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
def size(path):
 p=pathlib.Path(path)
 return p.stat().st_size if p.is_file() else None
def stage_seconds(stage):
 p=root/"artifacts/stages.tsv"
 for line in p.read_text().splitlines():
  fields=line.split("\t")
  if len(fields)==5 and fields[1]==stage: return int(fields[4])
 return None
def count_objects(path):
 return sum(1 for p in pathlib.Path(path).rglob("*.o") if p.is_file())
koslib=root/"artifacts/kallistiOS/kos-libraries.txt"
libraries=koslib.read_text().splitlines() if koslib.is_file() else []
compile_log=root/"artifacts/kallistiOS/kos-build.log"
compile_units=sum(1 for line in compile_log.read_text(errors="replace").splitlines() if " -c " in line) if compile_log.is_file() else None
archive_rows=(root/"artifacts/kallistiOS/kos-library-architectures.txt").read_text().splitlines()
sh4_archive_members=sum(int(row.split("\t")[1]) for row in archive_rows)
tool=json.loads((root/"artifacts/toolchain/toolchain-report.json").read_text())
arm7=json.loads((root/"artifacts/kallistiOS/arm7-firmware-report.json").read_text())
doc={"milestone":"DC-ML-12-R6.5","repository":"ljrseals-dev/dc-sdk",
 "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip(),
 "branch":subprocess.check_output(["git","branch","--show-current"],cwd=root,text=True).strip(),
 "host_architecture":platform.machine(),"target_architecture":tool.get("target"),
 "gcc_version":tool.get("gcc"),"binutils_version":tool.get("binutils"),
 "newlib_libc_sha256":tool.get("newlib_libc_sha256"),"arm7_firmware_mode":arm7.get("mode"),"arm7_firmware_sha256":arm7.get("firmware_sha256"),"kallistiOS_commit":kos,
 "parallel_jobs":int(jobs),"toolchain_stage_seconds":stage_seconds("sh4-toolchain-smoke"),
 "kallistiOS_stage_seconds":stage_seconds("kallistiOS-build"),
 "kallistiOS_object_count":count_objects(root/"kos"),
 "sh4_archive_member_count":sh4_archive_members,
 "kallistiOS_library_count":len(libraries),"compile_units_observed_in_log":compile_units,
 "original_elf_bytes":size(root/"artifacts/original-demo/original-demo.elf"),
 "original_elf_sha256":sha(root/"artifacts/original-demo/original-demo.elf"),
 "neural_elf_bytes":size(root/"artifacts/dcml12-neural-demo/neural-demo.elf"),
 "neural_elf_sha256":sha(root/"artifacts/dcml12-neural-demo/neural-demo.elf"),
 "model_bytes":size(root/"artifacts/dcml12-neural-demo/model.dnm1"),
 "model_sha256":sha(root/"artifacts/dcml12-neural-demo/model.dnm1"),
 "component_build_durations":{"gcc_seconds":None,"binutils_seconds":None,"newlib_seconds":None,
  "note":"The pinned dc-chain bootstrap is currently timed as one stage; per-component timing is not emitted by the upstream build scripts."},
 "physical_hardware_acceptance":"BLOCKED"}
pathlib.Path(out).write_text(json.dumps(doc,indent=2)+"\n")
PY
 (cd "$ART" && find . -type f ! -path './deployment/SHA256SUMS' -print0 | sort -z | xargs -0 sha256sum) > "$ART/deployment/SHA256SUMS"
}
full() {
 ok=1
 stage 01 repository-verification repo_verify || ok=0
 stage 02 branch-verification branch_verify || ok=0
 stage 03 dependency-preflight deps || ok=0
 stage 04 submodule-verification submodule_verify || ok=0
 if test "$ok" = 1 || test "$KEEP_GOING" = 1; then stage 05 host-tests tests || ok=0; else blocked 05 host-tests; fi
 if test "$ok" = 1; then stage 06 dnm1-export-integrity model_export || ok=0; else blocked 06 dnm1-export-integrity; fi
 if test "$ok" = 1; then stage 07 host-sanitizers sanitize || ok=0; else blocked 07 host-sanitizers; fi
 if test "$ok" = 1; then stage 08 sh4-toolchain-smoke bootstrap || ok=0; else blocked 08 sh4-toolchain-smoke; fi
 if test "$ok" = 1; then stage 09 kallistiOS-build kos_build || ok=0; else blocked 09 kallistiOS-build; fi
 if test "$ok" = 1; then stage 10 original-elf-build original_build || ok=0; else blocked 10 original-elf-build; fi
 if test "$ok" = 1; then stage 11 neural-elf-build neural_build || ok=0; else blocked 11 neural-elf-build; fi
 if test "$ok" = 1; then stage 12 navigation-evaluation evaluate || ok=0; else blocked 12 navigation-evaluation; fi
 if test "$ok" = 1; then stage 13 deployment-package package || ok=0; else blocked 13 deployment-package; fi
 if test "$ok" = 1 && test "$SKIP_EMULATOR" = 0; then
  stage 14 flycast-scif-acceptance emulate || ok=0
  if test "$ok" = 1; then stage 15 deployment-package-refresh package || ok=0; fi
 elif test "$SKIP_EMULATOR" = 1; then
  notrun 14 flycast-scif-acceptance
 else
  blocked 14 flycast-scif-acceptance
 fi
 test "$ok" = 1
}

export ROOT KOS_COMMIT MODEL_SHA FLYCAST_SHA BRANCH ART LOG REPORT JOBS OFFLINE SKIP_EMULATOR KEEP_GOING YES
export -f log write_report record stage blocked notrun has deps install_deps repo_verify branch_verify submodule_verify
export -f configure_kos_env bootstrap kos_build original_build model_export neural_build tests sanitize evaluate emulate package full

while (($#)); do
 case "$1" in
 --help) usage; exit 0;;
 --check-dependencies|--install-dependencies|--bootstrap-toolchain|--build-kos|--build-original|--build-neural|--test|--sanitize|--evaluate|--emulate|--package|--full) test -z "$ACTION" || { echo "choose one action"; exit 2; }; ACTION=$1;;
 --jobs) shift; test "$#" -gt 0 || { echo "--jobs requires value"; exit 2; }; JOBS=$1; [[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "invalid jobs"; exit 2; };;
 --offline) OFFLINE=1;; --skip-emulator) SKIP_EMULATOR=1;; --keep-going) KEEP_GOING=1;; --yes) YES=1;;
 *) echo "unknown argument: $1"; exit 2;;
 esac
 shift
done
test -n "$ACTION" || { usage; exit 2; }
case "$ACTION" in
 --check-dependencies) stage 03 dependency-preflight deps;;
 --install-dependencies) stage 03 install-dependencies install_deps;;
 --bootstrap-toolchain) stage 08 sh4-toolchain-smoke bootstrap;;
 --build-kos) stage 09 kallistiOS-build kos_build;;
 --build-original) stage 10 original-elf-build original_build;;
 --build-neural) stage 11 neural-elf-build neural_build;;
 --test) stage 05 host-tests tests;;
 --sanitize) stage 06 host-sanitizers sanitize;;
 --evaluate) stage 12 navigation-evaluation evaluate;;
 --emulate) stage 13 flycast-scif-acceptance emulate;;
 --package) stage 14 deployment-package package;;
 --full) full;;
esac
write_report
