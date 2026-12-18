import tempfile
import unittest
from pathlib import Path

from tools.dcml12.acceptance_parser import (
    EXPECTED_FLYCAST_SHA256, EXPECTED_MODEL_SHA256, parse,
)


class AcceptanceParserTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.serial = root / "serial.log"
        self.emulator = root / "emulator.log"
        self.screenshot = root / "screenshot.png"
        self.elf = root / "neural-demo.elf"
        self.version = root / "flycast-version.txt"
        self.flycast_hash = root / "flycast.sha256"
        self.model_hash = root / "model.sha256"
        self.serial.write_text("\n".join([
            "DC-ML-12-R6.3", "KallistiOS initialized: PASS",
            "SH-4 application initialized: PASS", "SCIF serial output: PASS",
            "DNM1 validation: PASS", f"DNM1 SHA-256: {EXPECTED_MODEL_SHA256}",
            "Neural inference: ACTIVE", "Evaluation environments: 32",
            "Completed episodes: 32", "Successful episodes: 31",
            "Failed episodes: 1", "Success percentage: 96.875%",
            "Total reward centi: 31000", "Mean reward centi: 968",
            "Mean episode length: 12 steps", "Inference calls: 384",
            "Environment transitions: 384", "Evaluation duration: 1000 us",
            "Inference latency mean: 10 us", "Inference latency median: 9 us",
            "Inference latency min/max: 4/30 us", "Inference latency stddev: 3 us",
            "Environment step latency mean: 20 us",
            "Environment step latency median: 19 us",
            "Environment step latency min/max: 10/50 us",
            "Environment step latency stddev: 5 us",
            "DC-ML-12 ACCEPTANCE: PASS", "",
        ]), encoding="utf-8")
        self.emulator.write_text("Flycast v2.7 runtime completed without crash\n", encoding="utf-8")
        self.screenshot.write_bytes(b"\x89PNG\r\n\x1a\n" + b"test")
        self.elf.write_bytes(b"\x7fELF" + b"\x00" * 32)
        self.version.write_text("Flycast v2.7\n", encoding="utf-8")
        self.flycast_hash.write_text(
            f"{EXPECTED_FLYCAST_SHA256}  Flycast.AppImage\n", encoding="utf-8"
        )
        self.model_hash.write_text(
            f"{EXPECTED_MODEL_SHA256}  model.dnm1\n", encoding="utf-8"
        )

    def tearDown(self):
        self.temp.cleanup()

    def run_parse(self, exit_code=0):
        return parse(
            self.serial, self.emulator, exit_code, self.screenshot, self.elf,
            self.version, self.flycast_hash, self.model_hash,
        )

    def test_complete_evidence(self):
        result, errors = self.run_parse()
        self.assertEqual(result["acceptance"], "PASSED", errors)
        self.assertTrue(result["flycast_sha256_verified"])
        self.assertTrue(result["screenshot_verified"])
        self.assertTrue(result["elf_verified"])

    def test_timeout_after_complete_acceptance(self):
        self.assertEqual(self.run_parse(124)[0]["acceptance"], "PASSED")

    def test_missing_serial(self):
        self.serial.unlink()
        self.assertEqual(self.run_parse()[0]["acceptance"], "NOT RUN")

    def test_empty_serial(self):
        self.serial.write_text("")
        self.assertEqual(self.run_parse()[0]["acceptance"], "NOT RUN")

    def test_low_success(self):
        self.serial.write_text(self.serial.read_text().replace(
            "Successful episodes: 31", "Successful episodes: 29"
        ).replace("Failed episodes: 1", "Failed episodes: 3"))
        self.assertEqual(self.run_parse()[0]["acceptance"], "FAILED")

    def test_contradictory_duplicate_marker(self):
        with self.serial.open("a") as stream:
            stream.write("Neural inference: FAILED\n")
        self.assertEqual(self.run_parse()[0]["acceptance"], "FAILED")

    def test_wrong_model_digest(self):
        self.model_hash.write_text("0" * 64 + "  model.dnm1\n")
        self.assertEqual(self.run_parse()[0]["acceptance"], "FAILED")

    def test_wrong_flycast_digest(self):
        self.flycast_hash.write_text("0" * 64 + "  Flycast.AppImage\n")
        self.assertEqual(self.run_parse()[0]["acceptance"], "FAILED")

    def test_wrong_flycast_version(self):
        self.version.write_text("Flycast v2.6\n")
        self.assertEqual(self.run_parse()[0]["acceptance"], "FAILED")

    def test_missing_screenshot(self):
        self.screenshot.unlink()
        self.assertEqual(self.run_parse()[0]["acceptance"], "FAILED")

    def test_invalid_elf(self):
        self.elf.write_bytes(b"not an elf")
        self.assertEqual(self.run_parse()[0]["acceptance"], "FAILED")

    def test_emulator_crash(self):
        self.emulator.write_text("segmentation fault\n")
        self.assertEqual(self.run_parse()[0]["acceptance"], "FAILED")

    def test_incomplete_timeout(self):
        self.serial.write_text(self.serial.read_text().replace(
            "DC-ML-12 ACCEPTANCE: PASS", ""
        ))
        self.assertEqual(self.run_parse(124)[0]["acceptance"], "FAILED")

    def test_nonzero_exit(self):
        self.assertEqual(self.run_parse(139)[0]["acceptance"], "FAILED")

    def test_invalid_metric(self):
        self.serial.write_text(self.serial.read_text().replace(
            "Inference latency mean: 10 us", "Inference latency mean: NaN us"
        ))
        self.assertEqual(self.run_parse()[0]["acceptance"], "FAILED")


if __name__ == "__main__":
    unittest.main()
