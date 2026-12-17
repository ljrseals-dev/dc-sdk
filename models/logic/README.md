# Logic models

Generated DCM1 logic LUT3 v1 artifacts are binary model files accompanied by a JSON manifest sidecar. The sidecar records dataset and model SHA-256 hashes, seed, requested and executed epochs, batch size, optimizer, topology, disjoint training/validation/holdout metrics, duration, Python version, and best-validation checkpoint information.

Generated binaries are not committed by default. The manifest is measurement output, not a claim that a model is accurate on unobserved data. Review holdout metrics separately from training and validation metrics.
