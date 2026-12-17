# DCM1 logic LUT3 v1

DCM1 v1 is the existing explicit LUT3 logic model format. It does not reinterpret transformer records.

## Wire format

The header is 32 bytes: magic `DCM1`, u16 version=1, u16 architecture=1 (LUT3 logic), then u32 input_count, gate_count, output_count, payload_size, CRC-32/ISO-HDLC(payload), and flags=0. All fields are little-endian.

The payload contains `gate_count` records (u8 truth table, u32 input A/B/C), followed by `output_count` u32 references. References in `[0,input_count)` name primary inputs; `input_count+i` names gate i. Every gate may reference only primary inputs or earlier gates, so forward references and cycles are rejected. Multiple outputs may reference separate gates or share an earlier gate.

## Bounds and runtime

Limits: primary inputs 1..3, outputs 1..32, gates <=100000. The C11 reader validates header/version/flags, exact payload length, CRC, counts, reference boundaries, and topological ordering. It uses caller-owned gate/output arrays and performs no allocation. Scalar and packed inference use caller-owned workspaces.

Python export/decode and the C11 reader preserve this wire layout. The native parity test passes the exact exported bytes to `dc_logic_dcm1_read` and compares output bits for each checked-in dataset. Provenance and training metrics remain in the JSON sidecar; they are not embedded in DCM1 v1.

## SH-4 embedding

The Dreamcast application consumes DCM1 v1 without changing the wire format. `tools.logic.embed` validates the DCM1 bytes with the Python decoder and generates a C header containing those exact bytes. The KOS build embeds the header in the ELF; the CI target job verifies the source artifact SHA-256 against the deployment manifest before generating it. Training provenance remains in the JSON manifest, not the DCM1 file.
