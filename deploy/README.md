# Dreamcast deployment

The deploy layer supports only the two explicitly selected KallistiOS dcload
transports:

- Ethernet/BBA: `dc-tool-ip -t IP -x ELF`
- Coders Cable serial: `dc-tool-ser -t DEVICE -b BAUD -x ELF`

There is no FTP transport and no PC-parallel-cable implementation.

## Configuration and invocation

Edit the local values in `deploy/dc_config.json` or pass CLI overrides. CLI
arguments take precedence over JSON, including `--port` and `--baud`.

```sh
make deploy-ip DC_IP=192.168.1.42 ELF=path/to/program.elf
make deploy-ser DC_PORT=/dev/ttyUSB0 ELF=path/to/program.elf
```

Run `make dc-tools` to build both pinned upstream host clients locally; the deploy targets invoke that build automatically. Serial defaults to 57600 baud (the standard interoperable rate); increase it only after checking the adapter. The defaults are 120 seconds for IP and 300 seconds for serial. A timeout,
missing tool, missing ELF, or nonzero dc-tool exit is a deployment failure.

## Test-result contract

A zero exit from dc-tool means only that its command completed; it is not a
test verdict. The target program must emit exactly one complete line:

```text
TEST_PASS: optional human-readable detail
```

or:

```text
TEST_FAIL: reason
```

The runner accepts exactly one well-formed result line in captured dc-tool
output. Missing, malformed, or duplicate result lines fail closed. A
`TEST_FAIL` also returns nonzero. The KallistiOS clients attach their console by default; do not pass `-n`. The target must emit its result line and return control to dcload. Confirm that round-trip on the selected loader and hardware before relying on this runner.

## Evidence

Manifests and raw console output are written under ignored
`build/artifacts/`. The JSON manifest records the ELF filename/path, byte
size, SHA-256, transport, UTC timestamp, result, and supplied hardware
metadata. Supply `--console-revision`, `--adapter`, and `--host-interface`
to preserve the hardware setup alongside the address/device.

Offline protocol tests:

```sh
make test-deploy
```

No emulator, console, loader, or hardware is started by the offline tests.
