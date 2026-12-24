import tempfile
import unittest
from pathlib import Path
from tools.dcml12.acceptance_parser import EXPECTED, parse

class AcceptanceParserTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.serial = root / "serial.log"
        self.emulator = root / "emulator.log"
        self.serial.write_text("\n".join([
            "DC-ML-12-R6.1", "KallistiOS initialized: PASS",
            "SH-4 application initialized: PASS", "SCIF serial output: PASS",
            "DNM1 validation: PASS", f"DNM1 SHA-256: {EXPECTED}",
            "Neural inference: ACTIVE", "Evaluation environments: 32",
            "Completed episodes: 32", "Successful episodes: 31",
            "Failed episodes: 1", "Evaluation duration: 1000 us",
            "Inference latency mean: 10 us", "Environment step latency mean: 20 us",
            "DC-ML-12 ACCEPTANCE: PASS", ""
        ]))
        self.emulator.write_text("Flycast v2.7 completed run\n")

    def tearDown(self):
        self.temp.cleanup()

    def test_complete_evidence(self):
        self.assertEqual(parse(self.serial, self.emulator, 0)[0]["acceptance"], "PASSED")

    def test_timeout_after_acceptance(self):
        self.assertEqual(parse(self.serial, self.emulator, 124)[0]["acceptance"], "PASSED")

    def test_missing_serial(self):
        self.serial.unlink()
        result, errors = parse(self.serial, self.emulator, 0)
        self.assertEqual(result["acceptance"], "NOT RUN")
        self.assertTrue(errors)

    def test_low_success(self):
        content = self.serial.read_text().replace("Successful episodes: 31", "Successful episodes: 29").replace("Failed episodes: 1", "Failed episodes: 3")
        self.serial.write_text(content)
        self.assertEqual(parse(self.serial, self.emulator, 0)[0]["acceptance"], "FAILED")

    def test_contradictory_duplicate(self):
        with self.serial.open("a") as stream:
            stream.write("Neural inference: FAILED\n")
        self.assertEqual(parse(self.serial, self.emulator, 0)[0]["acceptance"], "FAILED")

    def test_timeout_before_acceptance(self):
        self.serial.write_text(self.serial.read_text().replace("DC-ML-12 ACCEPTANCE: PASS", ""))
        self.assertEqual(parse(self.serial, self.emulator, 124)[0]["acceptance"], "FAILED")

    def test_nonzero_exit(self):
        self.assertEqual(parse(self.serial, self.emulator, 139)[0]["acceptance"], "FAILED")

if __name__ == "__main__":
    unittest.main()
