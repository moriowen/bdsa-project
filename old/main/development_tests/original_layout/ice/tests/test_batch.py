"""Standard-library batch tests. GPU work, weight access and Slurm are mocked."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ICE = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", list(sys.path)):
    spec = importlib.util.spec_from_file_location("ice_batch_test_subject", ICE / "run_batch.py")
    batch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch)

METHODS = ["FullKV", "snapkv", "pyramidkv", "adakv", "headkv"]


def smoke_row(method="FullKV", decode_count=1):
    return {"method": method, "pilot_order": 1, "run_kind": "gpu_smoke",
            "status": "ok", "actual_decode_forward_count": decode_count}


class SmokeGateTests(unittest.TestCase):
    def check(self, rows):
        with tempfile.TemporaryDirectory(prefix="synthetic-smoke-gate-") as directory:
            path = Path(directory)
            (path / "FullKV.smoke.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            batch.check_smoke(path, "FullKV")

    def test_success_requires_observed_decode(self):
        self.check([smoke_row()])

    def test_zero_decode_does_not_pass_even_with_ok_status(self):
        with self.assertRaisesRegex(ValueError, "no decode step"):
            self.check([smoke_row(decode_count=0)])

    def test_missing_error_wrong_kind_and_duplicate_are_rejected(self):
        for rows in ([], [dict(smoke_row(), status="error")],
                     [dict(smoke_row(), run_kind="initial")], [smoke_row(), smoke_row()],
                     [dict(smoke_row(), method="headkv")], [dict(smoke_row(), pilot_order=2)]):
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):
                    self.check(rows)


class BatchGateTests(unittest.TestCase):
    def run_fixture(self, failed_smoke=None, zero_decode=None, launcher_code=0,
                    preflight_failure=False, kernel_failure=False):
        config = {"protocol_version": "pilot-3-ice-1", "execution": {"method_order": METHODS}}
        calls = []
        with tempfile.TemporaryDirectory(prefix="synthetic-batch-gate-") as directory:
            root = Path(directory)
            for name in ("ice/run_batch.py", "ice/verify_cuda.py", "ice/pilot.sbatch", "ice/pilot_config.json",
                         "ice/common.sh", "ice/requirements-gpu.txt", "ice/setup_env.sbatch",
                         "ice/prepare_model.sbatch", "ice/submit_pilot.sh", "prepare_weights.py",
                         "run_pilot.py", "launch_pilot.py", "score_pilot.py"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture only\n")
            output = root / "results"

            def fake_verify_cuda():
                if kernel_failure:
                    raise ValueError("fixture CUDA kernel mismatch")
                return {"status": "fixture_passed"}

            def fake_run(command, **kwargs):
                script = Path(command[1]).name
                if script == "launch_pilot.py":
                    calls.append(("pilot", None))
                    return SimpleNamespace(returncode=launcher_code)
                self.assertEqual(script, "run_pilot.py")
                self.assertIn("--smoke", command)
                method = command[command.index("--method") + 1]
                calls.append(("smoke", method))
                target = Path(command[command.index("--output-dir") + 1])
                row = smoke_row(method, 0 if method == zero_decode else 1)
                (target / f"{method}.smoke.jsonl").write_text(json.dumps(row) + "\n")
                return SimpleNamespace(returncode=7 if method == failed_smoke else 0)

            with patch.object(batch, "ROOT", root), \
                 patch.dict(sys.modules, {"verify_cuda": SimpleNamespace(verify_cuda_kernels=fake_verify_cuda)}), \
                 patch.dict(os.environ, {"SLURM_JOB_ID": "synthetic-not-a-real-job"}), \
                 patch.object(batch, "validate_artifacts", return_value=(config, {}, [])), \
                 patch.object(batch, "runtime_preflight", return_value=(None, {"gpu_name": "fixture"}),
                              side_effect=ValueError("fixture preflight failure") if preflight_failure else None), \
                 patch.object(batch, "validate_weights"), \
                 patch.object(batch.subprocess, "run", side_effect=fake_run), \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = batch.main(["--model-path", str(root / "not-a-model"), "--output-dir", str(output)])
            state = json.loads((output / "batch_status.json").read_text())
        return code, calls, state

    def test_all_five_smokes_are_required_before_launching_pilot(self):
        code, calls, state = self.run_fixture()
        self.assertEqual(code, 0)
        self.assertEqual(calls, [("smoke", method) for method in METHODS] + [("pilot", None)])
        self.assertEqual(state["status"], "completed")
        self.assertFalse(state["main_evaluation_authorized"])
        self.assertIn("finished_at", state)

    def test_nonzero_smoke_stops_before_other_methods_or_pilot(self):
        code, calls, state = self.run_fixture(failed_smoke="snapkv")
        self.assertEqual(code, 2)
        self.assertEqual(calls, [("smoke", "FullKV"), ("smoke", "snapkv")])
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["stage"], "shortest_question_smoke")

    def test_zero_decode_stops_pilot_even_after_success_exit(self):
        code, calls, state = self.run_fixture(zero_decode="headkv")
        self.assertEqual(code, 2)
        self.assertNotIn(("pilot", None), calls)
        self.assertEqual(state["status"], "failed")
        self.assertIn("no decode step", state["error"]["message"])

    def test_scorer_repeat_mismatch_exit_is_propagated(self):
        code, calls, state = self.run_fixture(launcher_code=3)
        self.assertEqual(code, 3)
        self.assertEqual(calls[-1], ("pilot", None))
        self.assertEqual(state["status"], "failed")

    def test_preflight_failure_never_starts_child_and_preserves_status(self):
        code, calls, state = self.run_fixture(preflight_failure=True)
        self.assertEqual(code, 2)
        self.assertEqual(calls, [])
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["stage"], "runtime_preflight")

    def test_cuda_kernel_mismatch_stops_before_model_or_pilot(self):
        code, calls, state = self.run_fixture(kernel_failure=True)
        self.assertEqual(code, 2)
        self.assertEqual(calls, [])
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["stage"], "cuda_kernel_verification")

    def test_without_slurm_context_no_preflight_or_output(self):
        with tempfile.TemporaryDirectory(prefix="synthetic-login-node-") as directory:
            output = Path(directory) / "must-not-exist"
            with patch.dict(os.environ, {}, clear=True), patch.object(batch, "runtime_preflight") as preflight:
                with self.assertRaisesRegex(ValueError, "login-node inference"):
                    batch.main(["--model-path", directory, "--output-dir", str(output)])
            preflight.assert_not_called()
            self.assertFalse(output.exists())


class CheckOnlyWrapperTests(unittest.TestCase):
    def run_wrapper(self, action, validator_code=0):
        # Run only a copied wrapper. Its Python and sbatch are inert fake scripts.
        with tempfile.TemporaryDirectory(prefix="synthetic-wrapper-check-") as directory:
            root = Path(directory)
            (root / "ice").mkdir()
            wrapper = root / "ice/submit_pilot.sh"
            wrapper.write_bytes((ICE / "submit_pilot.sh").read_bytes())
            binary = root / "bin"
            binary.mkdir()
            validator = binary / "fixture-python"
            validator.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$BDSA_TEST_TRACE"\nexit "$BDSA_TEST_CODE"\n')
            validator.chmod(0o755)
            sbatch = binary / "sbatch"
            sbatch.write_text('#!/bin/sh\nprintf "unexpected submit\\n" > "$BDSA_TEST_SUBMIT"\nexit 99\n')
            sbatch.chmod(0o755)
            trace = root / "trace"
            marker = root / "submitted"
            env = {**os.environ, "BDSA_CHECK_PYTHON": str(validator), "BDSA_TEST_TRACE": str(trace),
                   "BDSA_TEST_CODE": str(validator_code), "BDSA_TEST_SUBMIT": str(marker),
                   "PATH": str(binary) + os.pathsep + os.environ.get("PATH", "")}
            result = subprocess.run(["/bin/bash", str(wrapper), *action], env=env, text=True,
                                    capture_output=True, check=False)
            self.assertFalse(marker.exists(), "Check-only path attempted to submit a job")
            self.assertFalse((root / "ice/logs").exists())
            arguments = trace.read_text().splitlines()
            self.assertIn("--validate-only", arguments)
            self.assertNotIn("--smoke", arguments)
        return result

    def test_explicit_check_and_default_never_submit(self):
        for action in ([], ["--check"]):
            with self.subTest(action=action):
                result = self.run_wrapper(action)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("No installation", result.stdout)

    def test_failed_static_check_returns_failure_without_submission(self):
        result = self.run_wrapper(["--check"], validator_code=2)
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
