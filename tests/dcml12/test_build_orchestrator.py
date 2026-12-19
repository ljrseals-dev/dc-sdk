"""Contract tests for the DC-ML-12 build entry point."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "dcml12-build.sh"


class BuildOrchestratorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp.name)
        scripts = self.workspace / "scripts"
        scripts.mkdir()
        self.script = scripts / "dcml12-build.sh"
        shutil.copy2(SCRIPT, self.script)
        self.script.chmod(0o755)

    def tearDown(self):
        self.temp.cleanup()

    def run_script(self, *args):
        return subprocess.run(
            [str(self.script), *args], cwd=self.workspace, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )

    def test_bash_syntax(self):
        result = subprocess.run(["bash", "-n", str(SCRIPT)], cwd=ROOT, check=False)
        self.assertEqual(result.returncode, 0)

    def test_help(self):
        result = self.run_script("--help")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("--full", result.stdout)
        self.assertIn("--offline", result.stdout)

    def test_unknown_option_rejected(self):
        result = self.run_script("--not-a-real-option")
        self.assertEqual(result.returncode, 2)

    def test_offline_dependency_install_is_refused(self):
        result = self.run_script("--offline", "--install-dependencies")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("offline", result.stdout.lower())

    def test_build_actions_are_documented(self):
        result = self.run_script("--help")
        for option in (
            "--check-dependencies", "--bootstrap-toolchain", "--build-kos",
            "--build-original", "--build-neural", "--test", "--sanitize",
            "--evaluate", "--emulate", "--package",
        ):
            self.assertIn(option, result.stdout)



class BuildOrchestratorR65AcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script_text = SCRIPT.read_text(encoding="utf-8")
        cls.workflow_text = (ROOT / ".github" / "workflows" / "dreamcast-deploy.yml").read_text(encoding="utf-8")

    def test_r65_branch_and_pinned_revisions(self):
        self.assertIn("BRANCH=feat/dc-ml-12-r6-5-kos-build-acceptance", self.script_text)
        self.assertIn("8e850346bb3b66bc6e8c9086c41a7df741e30897", self.script_text)
        self.assertIn("b98aac9e9c4feccf896642d0986ff2d0e9e3d13a", self.script_text)

    def test_kos_subarchitecture_has_a_safe_default(self):
        self.assertIn("KOS_SUBARCH=pristine", self.script_text)
        self.assertIn('test "$KOS_ARCH" = dreamcast', self.script_text)
        self.assertIn('test "$KOS_CC_PREFIX" = sh-elf', self.script_text)
        self.assertIn('test "$KOS_SH4_PRECISION" = -m4-single', self.script_text)

    def test_real_toolchain_and_smoke_acceptance_are_required(self):
        self.assertIn('test "$gcc_version" = 13.2.0', self.script_text)
        self.assertIn(r"GNU ld .* 2\.43$", self.script_text)
        self.assertIn('test "$target" = sh-elf', self.script_text)
        self.assertIn("sh-elf-gcc -m4-single", self.script_text)
        self.assertIn("verification-report.json", self.script_text)

    def test_both_elf_links_require_kos_and_neural_symbols(self):
        self.assertIn("libkallisti.a", self.script_text)
        for symbol in ("dcml12_model_init", "dcml12_model_predict", "dcml12_nav_step", "dcml12_sha256"):
            self.assertIn(symbol, self.script_text)
        self.assertIn("build-report.json", self.script_text)

    def test_stage_reports_use_gate_vocabulary(self):
        self.assertIn("status=PASS", self.script_text)
        self.assertIn("status=FAIL", self.script_text)
        self.assertIn("status=BLOCKED", self.script_text)
        self.assertIn('"NOT RUN"', self.script_text)
        self.assertNotIn("PASSED", self.script_text)
        self.assertNotIn("FAILED", self.script_text)

    def test_ci_uses_the_authoritative_four_job_full_build(self):
        self.assertIn("cancel-in-progress: false", self.workflow_text)
        self.assertIn("./scripts/dcml12-build.sh --full --jobs 4", self.workflow_text)
        self.assertIn("dc-ml-12-r6-5-build-evidence", self.workflow_text)

    def test_pinned_kos_nanosecond_timer_is_verified_not_guessed(self):
        self.assertIn("timer_ns_gettime64", self.script_text)
        self.assertIn("TICK_RESOLUTION_NS=80", self.script_text)
        self.assertIn("ADAPTER=NOT_REQUIRED", self.script_text)


    def test_stable_profile_pins_all_three_toolchain_components(self):
        self.assertIn("sh_binutils_ver=2.43", self.script_text)
        self.assertIn("sh_gcc_ver=13.2.0", self.script_text)
        self.assertIn("newlib_ver=4.3.0.20230120", self.script_text)
        self.assertIn("newlib-version.txt", self.script_text)

    def test_archive_verification_does_not_ignore_failures(self):
        self.assertIn("member_count", self.script_text)
        self.assertIn("sh_member_count", self.script_text)
        self.assertNotIn("|| true", self.script_text)
    def test_stage_actions_run_in_fail_fast_child_shells(self):
        self.assertIn("bash -c 'set -Eeuo pipefail; \"$@\"", self.script_text)
        self.assertIn("export -f configure_kos_env bootstrap kos_build", self.script_text)
    def test_arm7_compiler_or_pinned_firmware_fallback_is_reported(self):
        self.assertIn("arm_gcc_ver=8.5.0", self.script_text)
        self.assertIn("arm_binutils_ver=2.43", self.script_text)
        self.assertIn("stream.drv.prebuilt", self.script_text)
        self.assertIn("arm7-firmware-report.json", self.script_text)
    def test_sh4_smoke_uses_the_pinned_kos_compiler_flags(self):
        self.assertIn('read -r -a sh4_flags <<< "$KOS_CFLAGS"', self.script_text)
        self.assertIn('"$KOS_CC" "${sh4_flags[@]}"', self.script_text)
        self.assertIn("configure_kos_env", self.script_text)
    def test_ci_caches_only_the_pinned_sh4_toolchain(self):
        workflow = self.workflow_text
        self.assertIn("actions/cache/restore@", workflow)
        self.assertIn("actions/cache/save@", workflow)
        self.assertIn("github.event.pull_request.head.sha || github.sha", workflow)
        self.assertIn("DC-ML-12-R6.5 - ${{ github.head_ref || github.ref_name }} @ ${{ github.event.pull_request.head.sha || github.sha }}", workflow)
        self.assertIn('git switch -C "$EXPECTED_BRANCH" "$EXPECTED_SHA"', workflow)
        self.assertIn("toolchain-cacheable", workflow)
        self.assertIn("steps.toolchain-cacheable.outcome == 'success'", workflow)
        self.assertIn("b98aac9e9c4feccf896642d0986ff2d0e9e3d13a", workflow)
        self.assertIn("/opt/toolchains/dc/sh-elf", workflow)
    def test_exact_dnm1_bytes_must_be_embedded_in_neural_elf(self):
        self.assertIn("model.read_bytes() in elf.read_bytes()", self.script_text)
        self.assertIn('"model_embedded_in_elf":True', self.script_text)
    def test_newlib_and_gcc_supporting_archives_are_inspected(self):
        for name in ("libc.a", "libm.a", "libgcc.a"):
            self.assertIn(name, self.script_text)
        self.assertIn("supporting-library-report.json", self.script_text)
        self.assertIn("supporting-library-undefined-symbols.txt", self.script_text)
    def test_application_link_maps_prove_runtime_archives(self):
        self.assertIn("original ELF map does not prove Newlib linkage", self.script_text)
        self.assertIn("neural ELF map does not prove Newlib linkage", self.script_text)
        self.assertIn("libgcc.a", self.script_text)
    def test_kos_optional_cpp_include_variables_are_initialized(self):
        self.assertIn('KOS_CPPFLAGS="${KOS_CPPFLAGS:-}"', self.script_text)
        self.assertIn('KOS_INC_PATHS_CPP="${KOS_INC_PATHS_CPP:-}"', self.script_text)
    def test_missing_or_wrong_toolchain_cannot_be_accepted(self):
        self.assertIn('test -x "$KOS_CC_BASE/bin/$tool" || toolchain_ready=0', self.script_text)
        self.assertIn('test "$gcc_cached" = 13.2.0 || toolchain_ready=0', self.script_text)
        self.assertIn('test "$target_cached" = sh-elf || toolchain_ready=0', self.script_text)
        self.assertIn('test -s "$cached_libc" || toolchain_ready=0', self.script_text)

    def test_newlib_version_and_archive_are_verified(self):
        self.assertIn("newlib_ver=4.3.0.20230120", self.script_text)
        self.assertIn('libc="$("$KOS_CC" "${sh4_flags[@]}" -print-file-name=libc.a)"', self.script_text)
        self.assertIn('test -s "$libc"', self.script_text)

    def test_static_archive_architecture_is_checked_member_by_member(self):
        self.assertIn("architecture: sh", self.script_text)
        self.assertIn('test "$sh_member_count" -eq "$member_count"', self.script_text)
        self.assertIn('test "$support_sh_count" -eq "$support_member_count"', self.script_text)

    def test_pinned_submodule_and_link_failures_are_fatal(self):
        self.assertIn('ls-tree HEAD kos', self.script_text)
        self.assertIn("b98aac9e9c4feccf896642d0986ff2d0e9e3d13a", self.script_text)
        self.assertIn('test ! -s "$ART/original-demo/undefined-symbols.txt"', self.script_text)
        self.assertIn('test ! -s "$ART/dcml12-neural-demo/undefined-symbols.txt"', self.script_text)

    def test_logs_reports_and_exit_codes_are_preserved(self):
        self.assertIn('"$LOG/$id.log" 2>&1', self.script_text)
        self.assertIn('rc=$?', self.script_text)
        self.assertIn('write_report', self.script_text)
        self.assertIn('json.dumps', self.script_text)
        self.assertIn('mkdir -p "$ART" "$LOG"', self.script_text)
    def test_every_gate_records_command_evidence_artifact_and_digest(self):
        for field in ('"command"', '"evidence"', '"artifact"', '"sha256"'):
            self.assertIn(field, self.script_text)
        self.assertIn("len(f)==9", self.script_text)
        self.assertIn("artifact_sha256", self.script_text)
    def test_unrun_required_emulator_gate_blocks_overall_acceptance(self):
        self.assertIn('notrun 14 flycast-scif-acceptance || ok=0', self.script_text)
        self.assertIn('BLOCKED=1; return 125', self.script_text)
    def test_manifest_metrics_use_nine_field_stage_records(self):
        self.assertIn("if len(fields)==9 and fields[1]==stage", self.script_text)
        self.assertIn("! -path './logs/*'", self.script_text)
        self.assertIn("! -name 'stages.tsv'", self.script_text)
        self.assertIn("! -name 'build-report.json'", self.script_text)
    def test_generated_kos_environment_is_preserved_and_hashed(self):
        self.assertIn('cp "$KOS_BASE/environ.sh" "$ART/kallistiOS/environ.sh"', self.script_text)
        self.assertIn("KOS_ENVIRON_SHA256", self.script_text)
        self.assertIn("KOS_INC_PATHS_CPP=%s", self.script_text)

if __name__ == "__main__":
    unittest.main()
