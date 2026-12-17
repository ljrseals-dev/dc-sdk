import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.logic.dataset import load_dataset
from tools.logic.optimizer import fit
from tools.logic.export import encode, decode


class LogicTests(unittest.TestCase):
    def test_examples_and_disjoint_partitions(self):
        for name in ("xor", "and", "or", "nand", "nor", "xnor", "majority", "parity", "multiplexer", "half_adder", "full_adder", "comparator", "multi_output"):
            dataset = load_dataset(ROOT / "datasets/logic/examples" / (name + ".json"))
            model, history = fit(
                dataset, 42, validation_fraction=0.2, holdout_fraction=0.2,
                epochs=8, batch_size=2,
            )
            self.assertTrue(history)
            final = history[-1]["final"]
            sizes = final["partition_sizes"]
            self.assertEqual(
                sizes["train"] + sizes["validation"] + sizes["holdout"],
                len(dataset["samples"]),
            )
            self.assertTrue(final["checkpoint_restored"])
            self.assertGreater(final["best_epoch"], 0)
            blob = encode(model)
            self.assertEqual(encode(decode(blob)), blob)

    def test_dataset_provenance_and_exhaustive_validation(self):
        for path in sorted((ROOT / "datasets/logic/examples").glob("*.json")):
            dataset = load_dataset(path)
            self.assertEqual(dataset["provenance"]["kind"], "synthetic")
            self.assertTrue(dataset["validation"]["exhaustive"])
            self.assertTrue(dataset["validation"]["unique_input_vectors"])
            self.assertEqual(
                dataset["validation"]["sample_count"], len(dataset["samples"])
            )

    def test_checksum(self):
        dataset = load_dataset(ROOT / "datasets/logic/examples/xor.json")
        model, _ = fit(dataset, validation_fraction=0.2, holdout_fraction=0.2)
        blob = bytearray(encode(model))
        blob[-1] ^= 1
        with self.assertRaises(ValueError):
            decode(blob)

    def test_seed(self):
        dataset = load_dataset(ROOT / "datasets/logic/examples/parity.json")
        self.assertEqual(
            encode(fit(dataset, 7)[0]),
            encode(fit(dataset, 7)[0]),
        )


    def test_xor_trains_and_generalizes_to_disjoint_holdout(self):
        dataset = load_dataset(ROOT / "datasets/logic/examples/xor.json")
        model, history = fit(
            dataset, seed=42, validation_fraction=0.125,
            holdout_fraction=0.125, epochs=100, batch_size=32,
        )
        final = history[-1]["final"]
        self.assertEqual(final["train"]["loss"], 0.0)
        self.assertEqual(final["validation"]["loss"], 0.0)
        self.assertEqual(final["holdout"]["loss"], 0.0)
        for inputs, expected in dataset["samples"]:
            self.assertEqual(model.evaluate(inputs), list(expected))

    def test_invalid_partition_rejected(self):
        dataset = load_dataset(ROOT / "datasets/logic/examples/xor.json")
        with self.assertRaises(ValueError):
            fit(dataset, validation_fraction=0.0, holdout_fraction=0.2)
        with self.assertRaises(ValueError):
            fit(dataset, validation_fraction=0.6, holdout_fraction=0.4)

    def test_epochs_and_batches_are_real(self):
        dataset = load_dataset(ROOT / "datasets/logic/examples/xor.json")
        _, history = fit(
            dataset, seed=42, validation_fraction=0.2, holdout_fraction=0.2,
            epochs=3, batch_size=2, patience=10,
        )
        self.assertEqual(len(history), 3)
        expected_batches = (history[0]["samples_processed"] + 1) // 2
        self.assertEqual(history[0]["batches"], expected_batches)
        self.assertEqual(history[0]["samples_processed"], history[-1]["final"]["partition_sizes"]["train"])


if __name__ == "__main__":
    unittest.main()
