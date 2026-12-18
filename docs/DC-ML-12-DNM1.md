# DNM1 v1 neural inference format

DNM1 is a separately versioned neural inference container. It does not change, replace, or reinterpret the existing Boolean LUT3 DCM1 format.

## Supported architecture

- Architecture ID 1: dense 6-input → 32-unit ReLU hidden layer → 5 action logits.
- Tensor representation: little-endian IEEE-754 float32.
- Quantization metadata: 0 = float32 / no quantization.
- Actor weights and biases only; the PPO critic and optimizer state are not exported.
- Action selection: deterministic argmax, first index wins ties.

## Wire format

The header is exactly 32 bytes:

| Offset | Type | Meaning |
|---:|---|---|
| 0 | 4 bytes | `DNM1` magic |
| 4 | u16 | version = 1 |
| 6 | u16 | architecture = 1 |
| 8 | u16 | input count = 6 |
| 10 | u16 | hidden count = 32 |
| 12 | u16 | action count = 5 |
| 14 | u16 | quantization = 0 (float32) |
| 16 | u32 | payload bytes = 1556 |
| 20 | u32 | CRC32 of payload |
| 24 | u32 | flags = 0 |
| 28 | u32 | reserved = 0 |

The payload is exactly 389 float32 values in this order: W1 (6x32 row-major), b1 (32), Wa (32x5 row-major), ba (5). Total file size is 1588 bytes.

## Export and validation

```sh
python -m tools.dcml12.export.dnm1 checkpoints/latest.json models/navigation.dnm1
```

The exporter accepts only the documented 6-32-5 actor shape and finite numeric tensors. It reads the safe JSON checkpoint format, never pickle. The C11 loader validates magic, version, architecture, dimensions, quantization, flags, exact size, CRC, and finite tensor values.

The C11 loader is zero-copy: the caller retains the input byte buffer for the model lifetime. Inference uses bounded stack workspace (32 hidden values and 5 logits) and performs no heap allocation.

For a Dreamcast application, embed the generated binary as a C array:

```sh
python -m tools.dcml12.export.embed models/navigation.dnm1 --output examples/dreamcast/dcml12-neural-demo/model/navigation_dnm1.h
```

The separate KOS demo source uses that generated header together with the C11 navigation and inference runtimes.

Host tests export a checkpoint, load the resulting bytes through the actual C11 loader, compare the selected action, and reject a corrupted payload. ASan/UBSan host execution is included in CI. A closed-loop host runner also evaluates the trained DNM1 actor through the C11 navigation simulator and currently reproduces the Python evaluation result of 31/32 successful episodes.

## Limitations

DNM1 v1 is not DCM1. It currently supports only the fixed 6-32-5 actor architecture and float32 weights. Quantized formats, arbitrary network shapes, critic export, Dreamcast application integration, SH-4 compilation, emulator execution, and physical hardware acceptance remain outstanding.
