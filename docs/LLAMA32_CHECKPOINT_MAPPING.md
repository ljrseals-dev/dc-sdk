# Llama 3.2 1B tensor mapping boundary

The inspected `llama32-1b-arch` PyTorch implementation exposes a decoder-only
Llama 3.2 1B-style architecture. Its public configuration is:

| Field | Value |
|---|---:|
| Vocabulary | 128256 |
| Hidden size | 2048 |
| Layers | 16 |
| Query heads | 32 |
| KV heads | 8 |
| Intermediate size | 8192 |
| Context positions | 131072 |
| RoPE theta | 500000 |
| RMSNorm epsilon | 0.00001 |
| Embedding tie | true |
| Attention / MLP bias | false |

The existing DC-ML `ModelWeights` storage contract can represent the linear
projection matrices in row-major output-by-input order. The reference
`torch.nn.Linear.weight` tensors use that same logical [out, in] shape;
embeddings use [vocab, hidden]. The explicit name mapping for the inspected
reference is:

| Reference state-dict name | DC-ML destination | Expected shape |
|---|---|---|
| `embed_tokens.weight` | `token_embedding` | [128256, 2048] |
| `layers.{i}.input_layernorm.weight` | `layers[i].attention_norm` | [2048] |
| `layers.{i}.attn.q_proj.weight` | `layers[i].query` | [2048, 2048] |
| `layers.{i}.attn.k_proj.weight` | `layers[i].key` | [512, 2048] |
| `layers.{i}.attn.v_proj.weight` | `layers[i].value` | [512, 2048] |
| `layers.{i}.attn.o_proj.weight` | `layers[i].attention_output` | [2048, 2048] |
| `layers.{i}.post_attention_layernorm.weight` | `layers[i].feed_forward_norm` | [2048] |
| `layers.{i}.mlp.gate_proj.weight` | `layers[i].gate` | [8192, 2048] |
| `layers.{i}.mlp.up_proj.weight` | `layers[i].up` | [8192, 2048] |
| `layers.{i}.mlp.down_proj.weight` | `layers[i].down` | [2048, 8192] |
| `norm.weight` | `final_norm` | [2048] |
| `lm_head.weight` | `vocabulary_projection` | [128256, 2048] |

The reference config ties `lm_head.weight` to `embed_tokens.weight`.
The current DC-ML structure stores both as independent vectors, so a converter
must explicitly verify equality and materialize the output projection (or a
future API must support a tied-weight view). It must not silently alias storage.

The inspected reference has no attention or MLP bias tensors. Any checkpoint
containing extra bias tensors, quantization scales, rotary caches, optimizer
state, or unexpected tensors must be rejected by a strict mapping adapter
unless a separately versioned adapter explicitly supports them. The current
DCM1 parser validates generic records only; it does not yet perform this
mapping, load a real checkpoint, or assert full Llama 3.2 compatibility.

The full 1B dimensions are architecture-reference values, not a Dreamcast
hardware target. The Dreamcast has 16 MiB RAM according to the reference port;
this 1B FP32 tensor set is far beyond that budget. A reduced, independently
trained or converted checkpoint and a measured memory plan are prerequisites
for hardware experimentation.
