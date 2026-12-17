# Logic datasets

Format `DC-ML-LOGIC-DATASET-1`: input_width 1..3, output_width 1..32, Boolean input/output vectors, scalar metadata, explicit provenance, and validation information. JSON is limited to 16 MiB and one million samples.

The checked-in examples are deterministic synthetic Boolean truth tables; they are not represented as externally sourced datasets. Each example records its generator, exhaustive-enumeration method, sample count, and unique-input coverage. The loader verifies the declared provenance, vector dimensions, Boolean values, sample count, uniqueness, and complete truth-table coverage when marked exhaustive. Dataset SHA-256 is recorded by the trainer.

Included functions: AND, OR, XOR, NAND, NOR, XNOR, three-input majority, three-input parity, 2:1 multiplexer, half adder, full adder, one-bit comparator, and a multi-output AND/OR/XOR function.

The trainer requires enough samples to create non-empty, disjoint training, validation, and final holdout partitions. Invalid partition fractions or insufficient sample counts are rejected. DCM1 v1 remains limited to 1..3 primary inputs.
