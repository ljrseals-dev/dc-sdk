import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.logic.dataset import load_dataset
from tools.logic.optimizer import fit, _partition
from tools.logic.export import encode, decode
from tools.logic.model import Gate, LogicModel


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

    def test_holdout_labels_do_not_change_training_or_checkpoint(self):
        dataset = load_dataset(ROOT / "datasets/logic/examples/xor.json")
        _, _, holdout = _partition(
            dataset["samples"], 42, 0.125, 0.125
        )
        holdout_rows = set(holdout)
        changed = dict(dataset)
        changed["samples"] = [
            (inputs, tuple(1 - bit for bit in outputs))
            if (inputs, outputs) in holdout_rows else (inputs, outputs)
            for inputs, outputs in dataset["samples"]
        ]
        original_model, _ = fit(
            dataset, 42, validation_fraction=0.125, holdout_fraction=0.125
        )
        changed_model, _ = fit(
            changed, 42, validation_fraction=0.125, holdout_fraction=0.125
        )
        self.assertEqual(encode(original_model), encode(changed_model))

    def test_multigate_shared_reference_and_multiple_outputs(self):
        shared_and = Gate(0x88, (0, 1, 0))
        or_with_shared = sum(
            (((index & 1) | ((index >> 2) & 1)) << index)
            for index in range(8)
        )
        model = LogicModel(
            2, [shared_and, Gate(or_with_shared, (0, 1, 2))], [2, 3]
        )
        self.assertEqual(model.evaluate((0, 0)), [0, 0])
        self.assertEqual(model.evaluate((1, 0)), [0, 1])
        self.assertEqual(model.evaluate((1, 1)), [1, 1])
        with self.assertRaises(ValueError):
            LogicModel(2, [Gate(0, (0, 1, 3))], [2]).validate()
        self.assertEqual(LogicModel(2, [], [0, 1]).evaluate((1, 0)), [1, 0])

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
