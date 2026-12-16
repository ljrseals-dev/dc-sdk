import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location("run_on_dc", ROOT / "test-runner" / "run_on_dc.py")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)

from deploy.dc_transport import DcLoadIP, DcLoadSerial, make_transport


class TransportCommandTests(unittest.TestCase):
    def test_ip_command(self):
        transport = DcLoadIP("192.168.1.42")
        self.assertEqual(
            transport.command(Path("/tmp/game.elf")),
            ("dc-tool-ip", "-t", "192.168.1.42", "-x", "/tmp/game.elf"),
        )

    def test_serial_command(self):
        transport = DcLoadSerial("/dev/ttyUSB1", 921600)
        self.assertEqual(
            transport.command(Path("/tmp/game.elf")),
            ("dc-tool-ser", "-t", "/dev/ttyUSB1", "-b", "921600", "-x", "/tmp/game.elf"),
        )

    def test_unknown_transport_rejected(self):
        with self.assertRaises(ValueError):
            make_transport("ftp")

    def test_nonpositive_timeout_rejected(self):
        with self.assertRaises(ValueError):
            DcLoadIP("192.168.1.42", timeout_seconds=0)


class ConsoleProtocolTests(unittest.TestCase):
    def test_pass_line(self):
        self.assertEqual(
            RUNNER.parse_console_result("booting\nTEST_PASS: framebuffer test\n"),
            ("PASS", "TEST_PASS: framebuffer test"),
        )

    def test_fail_line(self):
        self.assertEqual(
            RUNNER.parse_console_result("TEST_FAIL: controller missing\n"),
            ("FAIL", "TEST_FAIL: controller missing"),
        )

    def test_missing_result_rejected(self):
        with self.assertRaises(ValueError):
            RUNNER.parse_console_result("boot complete\n")

    def test_malformed_result_rejected(self):
        with self.assertRaises(ValueError):
            RUNNER.parse_console_result("TEST_PASS extra text\n")

    def test_duplicate_results_rejected(self):
        with self.assertRaises(ValueError):
            RUNNER.parse_console_result("TEST_PASS\nTEST_FAIL\n")

    def test_valid_plus_malformed_marker_rejected(self):
        with self.assertRaises(ValueError):
            RUNNER.parse_console_result("TEST_PASS\\nTEST_FAIL extra\\n")


if __name__ == "__main__":
    unittest.main()
