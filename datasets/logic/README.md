# Logic datasets

Format `DC-ML-LOGIC-DATASET-1`: input_width 1..3, output_width 1..32, Boolean input/output vectors, optional flat scalar metadata and labels. JSON is limited to 16 MiB and one million samples.

The checked-in examples are deterministic synthetic Boolean-function data; they are not represented as externally sourced datasets. Dataset SHA-256 is recorded by the trainer. The loader validates the format identifier, widths, sample bounds, vector dimensions, and Boolean values. The current schema does not yet require structured provenance or a separate validation-information object; those remain format/documentation limitations rather than silently inferred fields.

The trainer requires enough samples to create non-empty, disjoint training, validation, and final holdout partitions. Invalid partition fractions or insufficient sample counts are rejected.
