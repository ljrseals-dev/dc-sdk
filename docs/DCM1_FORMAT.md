# DCM1 model container format (version 1)

DCM1 is a passive, little-endian tensor container. It contains no executable
payload, pickle, object graph, network locator, or loader hook. Parsing is
bounded and rejects unknown versions. The runtime does not perform network I/O.

## Fixed 136-byte header

| Offset | Width | Field |
|---:|---:|---|
| 0 | 4 | ASCII magic `DCM1` |
| 4 | 2 | version, currently 1 |
| 6 | 2 | header size, exactly 136 |
| 8 | 4 | architecture identifier |
| 12 | 4 | tensor count |
| 16 | 8 | manifest offset |
| 24 | 8 | manifest length |
| 32 | 8 | payload offset |
| 40 | 8 | payload length |
| 48 | 32 | SHA-256 of the complete payload region |
| 80 | 4 | decoder layer count |
| 84 | 4 | hidden size |
| 88 | 4 | vocabulary size |
| 92 | 4 | context length |
| 96 | 4 | query-head count |
| 100 | 4 | key/value-head count |
| 104 | 4 | feed-forward size |
| 108 | 4 | normalization identifier (1=RMSNorm) |
| 112 | 4 | position encoding identifier (1=RoPE) |
| 116 | 4 | activation identifier (1=SwiGLU) |
| 120 | 4 | IEEE-754 FP32 RMSNorm epsilon bits |
| 124 | 4 | IEEE-754 FP32 RoPE theta bits |
| 128 | 8 | reserved, must be zero |

All integers are unsigned little-endian. The payload offset and every tensor
relative offset are 16-byte aligned. The model configuration is mandatory and must contain nonzero dimensions, divisible query/KV head counts, a valid positive epsilon/theta, and supported normalization/position/activation identifiers. Reserved bytes must be zero. Manifest and payload ranges must lie
inside the file, and the manifest must end no later than the payload start.

## Tensor manifest record

Records are concatenated with no padding. Each record contains: name length
(u16), data type (u8: 1=FP32, 2=FP16, 3=INT8, 4=INT4), rank (u8, 1..8),
rank dimensions (u32 each), payload-relative offset (u64), byte length (u64),
then exactly name-length UTF-8/name bytes. Names must be nonempty and unique.
Dimensions must be nonzero and their product must not overflow. Tensor byte
length must exactly match the dimension product and data type width. Tensor
ranges may not overlap.

The generic parser validates container structure and payload integrity without interpreting model-specific names. The separate `load_llama32_dcm1` adapter maps the documented Llama state-dict names into `ModelWeights`, requires the exact tensor set and dimensions, accepts FP32 only, rejects unexpected or missing entries, and checks that `lm_head.weight` exactly equals `embed_tokens.weight` before materializing the output projection. This adapter has synthetic reduced-model tests only; no real Llama 3.2 checkpoint has been converted or validated, so real-checkpoint compatibility is not claimed.

## Integrity and trust boundary

The parser computes SHA-256 over the payload region before exposing metadata.
This detects accidental or malicious payload modification relative to the
header digest; it is not an authenticity signature. A trusted distribution
channel or future signed manifest is required to establish publisher identity.
The parser accepts an in-memory byte vector; file I/O and allocation policy
remain the caller's responsibility. Callers must impose a file-size cap before
reading untrusted model files.
