# KallistiOS dcload clients and console loaders

The two official upstream projects each contain two distinct programs:

| Transport | Host client | Dreamcast-side loader |
|---|---|---|
| Ethernet / BBA / LAN | `dc-tool-ip` | `dcload-ip` |
| Coders Cable serial | `dc-tool-ser` | `dcload-serial` |

## Immutable source pins

- `KallistiOS/dcload-ip`: `91724ed0ace4e0e57646f4c6f156f6a52f1ca495`
- `KallistiOS/dcload-serial`: `8e3fb2044b237cb7e8e592a55485ec4d047344e1`

Both upstream repositories include `COPYING`; these pinned source trees are GPL-2.0 licensed. Retain their license and copyright notices when redistributing derived binaries.

## Host clients

Install host build prerequisites (C compiler, Git, Make, pkg-config, and libelf development files), then run:

```sh
make dc-tools
```

Only `host-src/tool` is built for the host. Binaries are placed in `build/dcload/bin`; no system-wide installation or sudo is used. The exact client source pins are recorded in `build/dcload/tool-revisions.json`.

## Dreamcast-side loaders

Load the configured KOS environment and build the target loader projects:

```sh
source "$KOS_BASE/environ.sh"
make dc-loaders KOS_BASE="$KOS_BASE"
```

The script builds each upstream `target-src` and creates CDI packages under `build/dcload-loaders/`. It keeps loader binaries separate from the PC clients.

The upstream package inputs differ and are intentionally preserved:

- dcload-ip: `target-src/1st_read/1st_read.bin`, with the upstream make-cdi flags including `-d romdisk`.
- dcload-serial: `target-src/1st_read/loader.elf`, with the upstream make-cdi flags and no IP romdisk argument.

For detailed boot, wiring, network, serial, execution, and acceptance instructions see [DREAMCAST-HARDWARE-TEST.md](../../docs/DREAMCAST-HARDWARE-TEST.md).
