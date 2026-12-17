# DC-ML Boolean logic runtime — initial implementation
## Scope
The initial integrated slice provides a portable C11 three-input Boolean LUT primitive and a 32-lane bit-sliced evaluator. The public header has C linkage guards for C++17 consumers. The implementation has no heap allocation, global mutable state, or external dependency.
## Truth-table convention
For Boolean inputs a, b, c, the truth-table index is `a | (b << 1) | (c << 2)`. The output is bit `index` of the 8-bit immediate, representing all 256 three-input Boolean functions.
## Packed execution
Each bit of each 32-bit input word represents one independent sample. The packed evaluator combines the eight minterms selected by the truth-table byte. Callers mask unused lanes in a final partial word with `dc_logic_tail_mask`.
## API
- `dc_logic_eval3`: scalar reference evaluation.
- `dc_logic_eval3x32`: 32-sample bit-sliced evaluation.
- `dc_logic_tail_mask`: low-lane mask helper.
## Build and test
Run `make -C tests/ml -f Makefile.logic clean test`.
## Limitations
This is not yet the multi-layer model runtime, DCM1 extension, trainer/compiler, hybrid transformer integration, or SH-4-specific backend. Host CI is not Dreamcast hardware evidence.
