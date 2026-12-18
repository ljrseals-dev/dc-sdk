# Dreamcast hardware smoke test and acceptance

This document separates three evidence levels:

1. **Host CI** checks source contracts, command construction, parsing, manifests, and other offline behavior. It does not emulate a Dreamcast.
2. **KOS compile** produces a SH-4 ELF using the configured KallistiOS toolchain. It does not prove the ELF runs.
3. **Physical-console acceptance** requires a real Dreamcast, a booted matching dcload server, the selected adapter/cable, a successful transfer, and exactly one valid console result captured by dc-tool.

A mock, unit test, successful file transfer, CDI creation, or emulator run is never physical-console acceptance.

## Prerequisites

- A working KallistiOS checkout and configured SH-4 toolchain.
- KOS environment loaded in the shell (normally `source "$KOS_BASE/environ.sh"`).
- `sh-elf-gcc`, `sh-elf-objcopy`, KOS utilities including `scramble` and `mkdcdisc`.
- Git, GNU Make, a host C compiler, pkg-config, and libelf development files.
- For Ethernet: a compatible Dreamcast Broadband Adapter (HIT-0400) or LAN Adapter (HIT-0300), Ethernet cabling, and a host interface on the same LAN.
- For serial: a Dreamcast Coders Cable designed for the console and a compatible host serial/USB adapter. Use the correct electrical interface; do not connect an arbitrary RS-232 lead directly to console logic.

KOS is now pinned as a real gitlink at upstream `KallistiOS/KallistiOS` commit `b98aac9e9c4feccf896642d0986ff2d0e9e3d13a` on the declared `v2.2.x` line. Initialize this dependency without touching unrelated submodules:

```sh
git submodule update --init --recursive -- kos
test "$(git -C kos rev-parse HEAD)" = "b98aac9e9c4feccf896642d0986ff2d0e9e3d13a"
```

The root repository still has missing gitlinks for `engine`, `docs/game-engine-docs`, and `docs/dreamcast-docs`. Those unrelated entries are intentionally unchanged. Consequently the all-submodule `./setup.sh` workflow and full `SUBMODULES.lock` validation remain blocked until those separate gitlinks are repaired. For this milestone, use the KOS-only initialization above or provide a separately configured KOS checkout through `KOS_BASE`.

To configure a local KOS checkout when no `environ.sh` exists, copy `kos/doc/environ.sh.sample` to `kos/environ.sh` and edit at least `KOS_BASE`, `KOS_CC_BASE`, and `DC_ARM_BASE` to match the installed KOS tree and toolchains. The SH-4 toolchain must be installed separately; see the [pinned KallistiOS dc-chain builder instructions](https://github.com/KallistiOS/KallistiOS/blob/b98aac9e9c4feccf896642d0986ff2d0e9e3d13a/utils/dc-chain/README.md). The default stable profile pins SH GCC 13.2.0, binutils 2.43 and Newlib 4.3.0.

## Build the host clients and console loaders

The repository pins the official upstream sources:

- dcload-ip: `KallistiOS/dcload-ip` at `91724ed0ace4e0e57646f4c6f156f6a52f1ca495` (GPL-2.0; upstream `COPYING`).
- dcload-serial: `KallistiOS/dcload-serial` at `8e3fb2044b237cb7e8e592a55485ec4d047344e1` (GPL-2.0; upstream `COPYING`).

The PC clients are built separately:

```sh
make dc-tools
```

This produces `build/dcload/bin/dc-tool-ip` and `build/dcload/bin/dc-tool-ser`. These are host executables, not Dreamcast loader binaries.

Build the console-side loader targets and their CDI packages:

```sh
source "$KOS_BASE/environ.sh"
make dc-loaders KOS_BASE="$KOS_BASE"
```

The script checks out the exact immutable commits, builds each upstream `target-src`, and writes artifacts below `build/dcload-loaders/`. It does not install binaries system-wide and refuses to overwrite tracked local changes in an existing source checkout.

The upstream recipes establish the package entry points:

- IP: `target-src/1st_read/1st_read.bin`, packaged by the upstream `make-cdi` recipe.
- Serial: `target-src/1st_read/loader.elf`, packaged by the upstream `make-cdi` recipe.

Use the generated `dcload-ip.cdi` or `dcload-serial.cdi` with a compatible Dreamcast disc-image burning/boot workflow. A CDI file is not itself proof that the disc boots. Preserve the upstream `IP.BIN`/boot metadata; do not substitute a generic data disc.

## Ethernet loader

1. Build the IP loader and its CDI as above.
2. Configure the Dreamcast IP in the pinned source `Makefile.cfg`. The upstream configuration uses `0.0.0.0` for DHCP; a static address may be configured there.
3. Boot the dcload-ip disc on the Dreamcast with the BBA or LAN adapter connected.
4. Confirm the loader display reaches its idle state and shows the expected adapter and console IP. A persistent link-change state indicates a link/cabling/configuration issue.
5. Put the host and console on the same reachable network. Set `DC_IP` to the address displayed by the console.

## Serial loader

1. Build the serial loader and its CDI as above.
2. Connect a correctly wired Dreamcast Coders Cable and supported serial adapter.
3. Boot the dcload-serial disc. Confirm the loader is waiting for the host.
4. Use the actual host device path (for example `/dev/ttyUSB0`) and a baud rate supported by both the loader and adapter. The interoperable default is 57600. Higher rates are adapter- and SH-4-rate-dependent; do not assume every nominal baud is supported.

## Build and run the KOS smoke test

```sh
source "$KOS_BASE/environ.sh"
make hardware-smoke KOS_BASE="$KOS_BASE"
```

The expected artifact is `examples/hardware-smoke/hardware-smoke.elf`.

Ethernet:

```sh
make deploy-ip DC_IP=192.168.1.42 ELF=examples/hardware-smoke/hardware-smoke.elf
```

Serial:

```sh
make deploy-ser DC_PORT=/dev/ttyUSB0 DC_BAUD=57600 ELF=examples/hardware-smoke/hardware-smoke.elf
```

The address and device above are examples; use values from the actual setup. dc-tool uses the upstream client options verified from the pinned source: `-t` selects target/device, `-x` transfers and executes the ELF, and serial `-b` selects baud. The console remains attached; do not use `-n`.

Expected console output includes:

```text
DC-SDK-HARDWARE-SMOKE: startup
TEST_PASS: KOS startup, dcload debug I/O, scheduler sleep, and memory probe
```

A failing memory probe prints exactly one `TEST_FAIL: ...` line. The application selects KOS debug I/O device `fs_dcload` with `dbgio_dev_select()`, emits the result with `dbgio_printf()`, flushes it with `dbgio_flush()`, and returns from `main` so normal KOS shutdown can return execution to dcload. The host runner accepts only one complete result marker and treats transfer success without that marker as failure.

## Evidence artifacts

The runner writes:

- `build/artifacts/deployment-ip.json` or `deployment-serial.json`
- `build/artifacts/deploy-ip.log` or `deploy-serial.log`

The manifest records the ELF name/path, byte size, SHA-256, repository source revision when Git metadata is available, pinned dc-tool source revision when the local build metadata exists, transport configuration, console output, UTC timestamp, final verdict, and only hardware details explicitly supplied by the operator. Empty hardware fields are not inferred.

## Troubleshooting and recovery

- **Client missing:** run `make dc-tools`; verify the executable is in `build/dcload/bin`.
- **ELF rejected:** rebuild with the KOS SH-4 toolchain and verify it is a 32-bit SH ELF executable, not an x86-64 artifact.
- **IP loader not idle:** check adapter seating, cable/link, host interface, subnet, and the IP configured in the upstream loader `Makefile.cfg`.
- **Serial timeout:** check the Coders Cable wiring/interface, device path, permissions, and conservative 57600 baud setting. Avoid guessing higher baud rates.
- **Transfer succeeds but no result:** the application may not have started, console output may not be attached, or it may not have returned to dcload. This is a failed acceptance run, not a pass.
- **Exception/reset:** preserve the host log and loader screen state; power-cycle only after recording evidence, then recheck cabling and the ELF build.

## Hardware acceptance checklist

- [ ] Record Dreamcast model/revision and adapter/cable details supplied by the operator.
- [ ] Record dcload type and exact upstream commit.
- [ ] Confirm the console loader boots and reaches its ready/idle state.
- [ ] Record host OS/interface, IP or serial device, and baud when applicable.
- [ ] Build the smoke ELF with the configured KOS toolchain.
- [ ] Record ELF SHA-256 and size from the generated manifest.
- [ ] Deploy using the matching client and booted console loader.
- [ ] Capture the startup line and exactly one complete `TEST_PASS: ...` line.
- [ ] Confirm the runner exits zero and manifest hash matches the ELF.
- [ ] Repeat independently or on the alternate transport if that gate is required.

A checklist item is complete only when its corresponding evidence is attached to the acceptance record. CI cannot check any physical-console item.

## DC-ML-11 logic runtime acceptance

The DC-ML-11 demo is an SH-4/KallistiOS application; it does not use AICA audio or require controller input. It automatically evaluates all eight 3-bit Boolean input combinations. The Python-trained DCM1 package used for the SH-4 CI build is downloaded from the preceding training/package job, SHA-256 checked against its manifest, and embedded without retraining or changing the model bytes.

Build the demo:

```sh
source "$KOS_BASE/environ.sh"
make -C examples/dreamcast/logic-demo KOS_BASE="$KOS_BASE"
```

Deploy with the same pinned dcload clients and booted console loaders documented above:

```sh
make deploy-ip DC_IP=192.168.1.42 ELF=examples/dreamcast/logic-demo/logic-demo.elf
# Or, for a correctly wired Coders Cable:
make deploy-ser DC_PORT=/dev/ttyUSB0 DC_BAUD=57600 ELF=examples/dreamcast/logic-demo/logic-demo.elf
```

Use actual operator-supplied IP/device settings; the values above are examples. Preserve the full console log. A successful run must include exactly one `TEST_PASS: DCM1, 2 gates, 2 outputs` line after the malformed-CRC rejection and all eight truth-table results. The two outputs are `A AND B` and `A XOR B`; the third input is intentionally irrelevant to these functions. Any `TEST_FAIL`, missing result marker, transfer without execution, or reset before the marker is a failed acceptance run.

Record the console model/revision, video mode/display, boot media, dcload IP or serial transport, cable/adapter model, host OS, deployed ELF SHA-256, embedded DCM1 SHA-256 from `build/dc-ml-11/model-manifest.json`, and the complete log. The app has no controller dependency; the input vectors are exhaustive and generated internally. Record at least 10 independent runs for repeatability. Keep this physical-console record separate from any emulator record.
