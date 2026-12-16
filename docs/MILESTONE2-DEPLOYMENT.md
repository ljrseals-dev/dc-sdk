# Milestone 2 — Dreamcast Deployment & Test Runner

## Implemented source

- `deploy/dc_transport.py`: dcload-ip and dcload-serial process adapters.
- `deploy/dc_config.json`: local transport and hardware metadata defaults.
- `deploy/manifest.py`: atomic JSON manifest with ELF SHA-256 and result.
- `test-runner/run_on_dc.py`: deployment, timeout/error handling, console
  result validation, log and manifest output.
- `test-runner/test_run_on_dc.py`: offline command-shape and result-protocol
  tests.
- Top-level Make targets: `deploy-ip`, `deploy-ser`, and `test-deploy`.

## Console protocol

The application under test must print exactly one complete
`TEST_PASS[: detail]` or `TEST_FAIL[: detail]` line. The runner rejects
missing, malformed, or duplicate result lines. A successful dc-tool process
is only a transfer/launch result and is never treated as a test pass by itself.

The selected dcload tool/loader must forward that console output to the host.
That behavior still requires validation with the actual tool versions and
Dreamcast setup; the source implementation does not claim hardware proof.

## Acceptance gates

| Gate | Evidence | Status |
|---|---|---|
| Python syntax and offline unit tests | `make test-deploy` output | NOT RUN in this change |
| dcload-ip invocation | tool version + real console log | NOT RUN |
| dcload-serial invocation | tool version + real console log | NOT RUN |
| Timeout/nonzero handling | mocked unit tests or controlled hardware run | NOT RUN |
| Console TEST_PASS/TEST_FAIL forwarding | captured host log and console output | NOT RUN |
| Manifest integrity | SHA-256 independently recomputed from ELF | NOT RUN |
| Physical Dreamcast test | hardware metadata + result log | NOT RUN |

## Safety and scope

No FTP, unverified parallel cable, disc burning, or automatic hardware
discovery is implemented. CDI creation remains separate from deployment and
from burning media. The transport layer never elevates privileges. Generated
logs and manifests live under ignored `build/artifacts/`.

Before declaring the milestone complete, run offline tests, then verify both
transports against the exact installed dc-tool/dcload versions and a real
console. Record the Dreamcast revision, adapter, host interface, address/device,
ELF SHA-256, and raw output.
