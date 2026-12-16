# Building the official dc-tool host clients

The deployment targets use the host-side clients maintained by KallistiOS:

| Transport | Host executable | Upstream project |
|---|---|---|
| Ethernet/BBA or LAN adapter | `dc-tool-ip` | `KallistiOS/dcload-ip` |
| Coders Cable serial | `dc-tool-ser` | `KallistiOS/dcload-serial` |

The build script pins immutable upstream commits and compiles only
`host-src/tool`; it does not rebuild or install the Dreamcast-side dcload
loader. The resulting executables are installed locally under
`build/dcload/bin`, never into `/usr/bin` or `/opt`, and no sudo is used.

## Host prerequisites

Install a C compiler, Git, GNU Make, pkg-config, and libelf development files.

- Debian/Ubuntu: `sudo apt install build-essential git make pkg-config libelf-dev`
- Fedora/RHEL: `sudo dnf install gcc git make pkgconf-pkg-config elfutils-libelf-devel`

Then run:

```sh
make dc-tools
```

The build checks out these exact source revisions:

- dcload-ip: `91724ed0ace4e0e57646f4c6f156f6a52f1ca495`
- dcload-serial: `8e3fb2044b237cb7e8e592a55485ec4d047344e1`

The build requires network access for the first source checkout. Subsequent
builds reuse the pinned source directories under `build/dcload-src`. Local
source modifications are refused. Set `DCLOAD_SOURCE_DIR` or `DC_TOOL_DIR`
to use alternate local directories.

## Deploy

```sh
make deploy-ip DC_IP=192.168.1.42 ELF=path/to/program.elf
make deploy-ser DC_PORT=/dev/ttyUSB0 ELF=path/to/program.elf
```

The deployment targets build the host clients first and prepend their local
directory to PATH. Serial defaults to 57600 baud, the standard rate documented
by dcload-serial. Higher rates must be selected explicitly after checking the
USB-serial adapter and Dreamcast loader support. In particular, 1.5 Mbaud is
not a safe universal default: the dcload-serial documentation describes
adapter-dependent behavior at the highest rates.

## Important distinction: host client versus Dreamcast loader

Building `dc-tool-ip` or `dc-tool-ser` only builds the PC-side client. The
Dreamcast itself must already be booted into the matching dcload server:

- Ethernet uses a Dreamcast boot disc/image containing dcload-ip.
- Coders Cable uses a Dreamcast boot disc/image containing dcload-serial.

The client cannot create that console-side loader state by itself. CDI creation,
loader booting, and physical-console operation remain separate acceptance
gates.

## Console test result

The KallistiOS clients attach their console by default when invoked with
`-x`; do not add `-n`, because that explicitly disables console/fileserver
attachment. The target test must print exactly one complete line:

```text
TEST_PASS: optional detail
```

or:

```text
TEST_FAIL: reason
```

Then it must terminate or otherwise return control to dcload so the host
client can finish and the runner can inspect its captured output. A transfer
that merely succeeds is not a test pass. Validate this console round-trip with
the actual loader version and hardware before claiming end-to-end acceptance.
