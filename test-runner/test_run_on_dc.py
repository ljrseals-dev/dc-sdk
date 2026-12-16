import hashlib, importlib.util, json, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location("run_on_dc", ROOT / "test-runner" / "run_on_dc.py")
RUNNER = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(RUNNER)
from deploy.dc_transport import DcLoadIP, DcLoadSerial, TransportError, make_transport
from deploy.manifest import write_manifest

def fake_sh_elf():
    h = bytearray(52); h[:4] = b"\x7fELF"; h[4:7] = bytes((1,1,1))
    h[16:18] = (2).to_bytes(2,"little"); h[18:20] = (42).to_bytes(2,"little")
    return bytes(h)

class TransportCommandTests(unittest.TestCase):
    def test_ip_command(self):
        self.assertEqual(DcLoadIP("192.168.1.42").command(Path("/tmp/game.elf")), ("dc-tool-ip","-t","192.168.1.42","-x","/tmp/game.elf"))
    def test_serial_command(self):
        self.assertEqual(DcLoadSerial("/dev/ttyUSB1",921600).command(Path("/tmp/game.elf")), ("dc-tool-ser","-t","/dev/ttyUSB1","-b","921600","-x","/tmp/game.elf"))
    def test_unknown_transport(self):
        with self.assertRaises(ValueError): make_transport("ftp")
    def test_missing_client(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a.elf"; p.write_bytes(fake_sh_elf())
            with mock.patch("deploy.dc_transport.shutil.which",return_value=None), self.assertRaisesRegex(TransportError,"tool not found"):
                DcLoadIP("192.0.2.1").deploy(p)
    def test_timeout(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a.elf"; p.write_bytes(fake_sh_elf())
            exc=subprocess.TimeoutExpired(["dc-tool-ip"],1,output=b"partial")
            with mock.patch("deploy.dc_transport.shutil.which",return_value="/bin/dc-tool-ip"), mock.patch("deploy.dc_transport.subprocess.run",side_effect=exc), self.assertRaisesRegex(TransportError,"timed out"):
                DcLoadIP("192.0.2.1",1).deploy(p)
    def test_transfer_failure(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a.elf"; p.write_bytes(fake_sh_elf())
            done=subprocess.CompletedProcess(["dc-tool-ip"],7,"transfer error")
            with mock.patch("deploy.dc_transport.shutil.which",return_value="/bin/dc-tool-ip"), mock.patch("deploy.dc_transport.subprocess.run",return_value=done), self.assertRaisesRegex(TransportError,"status 7"):
                DcLoadIP("192.0.2.1").deploy(p)

class ElfTests(unittest.TestCase):
    def test_valid_sh4(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a.elf"; p.write_bytes(fake_sh_elf()); RUNNER.validate_sh4_elf(p)
    def test_invalid_elf(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad"; p.write_bytes(b"nope")
            with self.assertRaisesRegex(ValueError,"invalid ELF"): RUNNER.validate_sh4_elf(p)
    def test_non_sh_elf(self):
        with tempfile.TemporaryDirectory() as d:
            h=bytearray(fake_sh_elf()); h[18:20]=(62).to_bytes(2,"little")
            p=Path(d)/"x86.elf"; p.write_bytes(h)
            with self.assertRaisesRegex(ValueError,"not SH"): RUNNER.validate_sh4_elf(p)

class ConsoleProtocolTests(unittest.TestCase):
    def test_pass(self):
        self.assertEqual(RUNNER.parse_console_result("startup\nTEST_PASS: smoke ok\n"),("PASS","TEST_PASS: smoke ok"))
    def test_fail(self):
        self.assertEqual(RUNNER.parse_console_result("TEST_FAIL: no controller\n"),("FAIL","TEST_FAIL: no controller"))
    def test_missing(self):
        with self.assertRaises(ValueError): RUNNER.parse_console_result("boot complete\n")
    def test_malformed(self):
        with self.assertRaises(ValueError): RUNNER.parse_console_result("TEST_PASS extra\n")
    def test_empty_description(self):
        with self.assertRaises(ValueError): RUNNER.parse_console_result("TEST_PASS: \n")
    def test_duplicate(self):
        with self.assertRaises(ValueError): RUNNER.parse_console_result("TEST_PASS: ok\nTEST_FAIL: bad\n")
    def test_valid_and_malformed_marker(self):
        with self.assertRaises(ValueError): RUNNER.parse_console_result("TEST_PASS: ok\nTEST_FAIL extra\n")

class ManifestTests(unittest.TestCase):
    def test_hash_and_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); elf=root/"smoke.elf"; elf.write_bytes(fake_sh_elf()); out=root/"manifest.json"
            rec=write_manifest(elf,out,transport="ip",result="TEST_PASS",metadata={"adapter":"provided"},
                configuration={"address_or_device":"192.0.2.2"},console_output="TEST_PASS: ok\n",
                source_revision="source-sha",tool_revision="tool-sha")
            data=json.loads(out.read_text()); digest=hashlib.sha256(elf.read_bytes()).hexdigest()
            self.assertEqual(rec["sha256"],digest); self.assertEqual(data["sha256"],digest)
            self.assertEqual(data["size"],len(fake_sh_elf())); self.assertEqual(data["source_revision"],"source-sha")
            self.assertEqual(data["tool_revision"],"tool-sha"); self.assertEqual(data["console_output"],"TEST_PASS: ok\n")
            self.assertEqual(data["hardware"],{"adapter":"provided"})

class SmokeSourceTests(unittest.TestCase):
    def test_source_and_build(self):
        src=(ROOT/"examples/hardware-smoke/main.c").read_text()
        mk=(ROOT/"examples/hardware-smoke/Makefile").read_text()
        self.assertIn("#include <kos.h>",src); self.assertIn("dbgio_dev_select(\"fs_dcload\")",src); self.assertIn("dbgio_flush()",src); self.assertIn("thd_sleep(1)",src)
        self.assertIn("TEST_PASS: ",src); self.assertIn("TEST_FAIL: ",src)
        docs=(ROOT/"docs/DREAMCAST-HARDWARE-TEST.md").read_text()
        self.assertIn("TEST_PASS: KOS startup, dcload debug I/O, scheduler sleep, and memory probe",src)
        self.assertIn("TEST_PASS: KOS startup, dcload debug I/O, scheduler sleep, and memory probe",docs)
        self.assertIn("include $(KOS_BASE)/Makefile.rules",mk); self.assertIn("hardware-smoke.elf",mk)


class RunnerVerdictTests(unittest.TestCase):
    class FakeTransport:
        def __init__(self, output): self.output = output
        def deploy(self, elf):
            from deploy.dc_transport import TransportResult
            return TransportResult(("fake-dc-tool",), 0, self.output)

    def run_with_output(self, output):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); elf=root/"smoke.elf"; elf.write_bytes(fake_sh_elf())
            cfg=root/"config.json"; cfg.write_text(json.dumps({"transport":"ip","console_ip":"192.0.2.4"}))
            manifest=root/"manifest.json"; log=root/"console.log"
            with mock.patch.object(RUNNER,"make_transport",return_value=self.FakeTransport(output)):
                rc=RUNNER.main(["--config",str(cfg),"--elf",str(elf),"--manifest",str(manifest),"--log",str(log)])
            return rc, json.loads(manifest.read_text()), log.read_text()

    def test_test_fail_is_recorded_and_returns_failure(self):
        rc, record, log = self.run_with_output("TEST_FAIL: probe failed\n")
        self.assertEqual(rc,1); self.assertEqual(record["result"],"TEST_FAIL")
        self.assertIn("TEST_FAIL: probe failed",log)

    def test_test_pass_is_recorded_and_returns_success(self):
        rc, record, log = self.run_with_output("TEST_PASS: probe passed\n")
        self.assertEqual(rc,0); self.assertEqual(record["result"],"TEST_PASS")
        self.assertIn("TEST_PASS: probe passed",record["console_output"])

    def test_missing_result_is_not_a_pass(self):
        rc, record, log = self.run_with_output("transfer complete\n")
        self.assertEqual(rc,1); self.assertEqual(record["result"],"NO_VALID_CONSOLE_RESULT")
        self.assertNotEqual(record["result"],"TEST_PASS")

if __name__ == "__main__": unittest.main()
