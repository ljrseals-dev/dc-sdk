# DC-ML-06 checkpoint conversion boundary

## Supported input

`tools/dcml/convert_hf_llama_safetensors.py` converts an unquantized Hugging Face Llama checkpoint supplied as either:

- a directory containing `config.json` and `model.safetensors`; or
- a directory containing `config.json`, `model.safetensors.index.json`, and the referenced shard files; or
- a single `.safetensors` file beside its `config.json`.

The converter reads the passive safetensors binary layout directly with Python's standard library. It does not import PyTorch, deserialize pickle, execute model code, download files, or use model-provided hooks.

Supported source dtypes are F32, F16, and BF16. Values are converted to FP32; there is no quantization. The architecture must declare `model_type=llama`, SiLU/SwiGLU, tied embeddings, RMSNorm, ordinary RoPE without scaling, no attention/MLP biases, at least five layers, valid GQA/MHA dimensions, and the tensor names/shapes required by the strict C++ adapter. Unsupported tensor variants and unexpected tensor names are rejected.

If a safetensors writer omits the duplicate output projection for tied weights, the converter materializes `lm_head.weight` from `model.embed_tokens.weight`. If both exist, their converted FP32 bytes must match exactly.

## Reproducible conversion

```bash
python3 tools/dcml/convert_hf_llama_safetensors.py --source ./model-directory --output ./build/model.dcm1 --source-id 'publisher/model@revision'
```

The source ID must identify the exact model and revision. The converter writes `model.dcm1` and `model.dcm1.report.json`. The report records source-file SHA-256 values, artifact and payload SHA-256 values, architecture metadata, source dtypes, tensor count, precision conversion, and tied-weight handling.

The converter enforces `--max-output-bytes` (default 512 MiB) with a preflight estimate before materializing FP32 tensor buffers. It rejects malformed headers, unsupported dtypes, invalid or overlapping ranges, invalid shapes, non-finite values, missing/extra tensors, shape mismatches, untied weights, unsafe shard paths, and unsupported architecture settings.

## Runtime boundary

The C++ runtime consumes DCM1 only. `parse_dcm1` verifies the payload SHA-256 before the strict `load_llama32_dcm1` adapter maps tensors into the executable FP32 decoder. The SHA-256 digest detects artifact corruption; it is not a publisher signature or proof of model provenance. A trusted distribution signature remains a separate requirement.

The converter does not implement a tokenizer. The existing `ITokenizer` interface must be supplied by the application and its vocabulary must match the model. No trained checkpoint is bundled in this repository. A successful synthetic converter test does not establish compatibility with a particular public model release; that requires conversion of an identified checkpoint and comparison against the matching reference implementation.
