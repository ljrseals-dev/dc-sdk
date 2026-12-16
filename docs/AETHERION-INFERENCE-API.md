# Aetherion Studio inference facade

`dc/ml/aetherion.hpp` exposes `AetherionRuntime` as an application-facing C++17 facade. It accepts a DCM1 artifact byte vector and an application-owned `ITokenizer`; model parsing, payload SHA-256 verification, strict checkpoint mapping, transformer construction, and workspace initialization are performed behind `load_dcm1`.

The facade exposes model configuration, text prompt prefill, bounded generation setup, one-token-at-a-time greedy generation, stop/reset, generated-text decoding, and workspace memory inspection. `AetherionError` carries a stable `AetherionErrorCode`. The generated-token vector reserves its requested bounded capacity before incremental generation; tokenizer callbacks, tokenization, decoding, artifact loading, and application code are outside the zero-allocation token-step guarantee.

The application supplies the tokenizer implementation. The facade validates its vocabulary size, special-token IDs, and encoded prompt IDs. It does not bundle SentencePiece, BPE, or a Llama tokenizer implementation. The model-weight memory field is an analytical estimate; workspace allocation/active fields are runtime measurements. Tokenizer memory is explicitly marked unknown.

The facade currently exposes greedy selection only. It does not expose internal transformer weights or scratch structures, and it does not coordinate image/video generation.
