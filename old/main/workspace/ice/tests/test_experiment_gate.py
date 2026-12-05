"""Offline checks of the gate which prevents unvalidated main inference."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1] / "run_experiment.py"
SPEC = importlib.util.spec_from_file_location("experiment_batch", MODULE)
batch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(batch)


class ExperimentGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.methods = ["FullKV", "snapkv", "pyramidkv", "adakv", "headkv"]
        self.config = {"execution": {"method_order": self.methods}, "compression_common": {
            "prefill_kv_target_bytes": 16777216, "prefill_kv_relative_tolerance": 0.005}}
        self.rows = [{"id": str(i), "input_token_ids_sha256": f"hash{i}"} for i in range(10)]
        (self.folder / "scoring").mkdir()
        self.report = {"expected_questions_per_method": 10, "repeatability_passed": True,
                       "execution_checks_passed": True}
        self.write_report()
        for method in self.methods:
            size = 1000000000 if method == "FullKV" else 16777216
            data = [{**row, "status": "ok", "cache_shape_check": "passed", "kv": {"prefill": {
                "layers": [{}] * 32, "logical_bytes": size, "unique_tensor_storage_bytes": size}}} for row in self.rows]
            self.write_rows(method, data)

    def tearDown(self):
        self.temp.cleanup()

    def write_rows(self, method, rows):
        (self.folder / f"{method}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    def write_report(self):
        (self.folder / "scoring/comparison.json").write_text(json.dumps(self.report))

    def test_fullkv_unlimited_and_compressed_budget_pass(self):
        result = batch.verify_calibration(self.folder, self.config, self.rows)
        self.assertEqual(result["status"], "passed")

    def test_storage_mismatch_blocks_progress_even_if_logical_size_matches(self):
        rows = [json.loads(line) for line in (self.folder / "headkv.jsonl").read_text().splitlines()]
        rows[3]["kv"]["prefill"]["unique_tensor_storage_bytes"] = 17825792
        self.write_rows("headkv", rows)
        with self.assertRaisesRegex(ValueError, "outside adopted tolerance"):
            batch.verify_calibration(self.folder, self.config, self.rows)

    def test_failed_repeat_blocks_progress(self):
        self.report["repeatability_passed"] = False
        self.write_report()
        with self.assertRaisesRegex(ValueError, "repeats"):
            batch.verify_calibration(self.folder, self.config, self.rows)

    def test_different_input_blocks_progress(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["input_token_ids_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            batch.verify_calibration(self.folder, self.config, rows)

    def test_different_runtime_blocks_progress(self):
        runtime = {"python": "3.11.9", "packages": {"torch": "2.4.1+cu121"}, "cuda_build": "12.1",
                   "driver": "615.71.09", "gpu_name": "NVIDIA A100 80GB PCIe",
                   "gpu_compute_capability": [8, 0], "all_installed_packages": ["torch==2.4.1+cu121"]}
        batch.verify_runtime(runtime, runtime)
        changed = {**runtime, "packages": {"torch": "2.5.0"}}
        with self.assertRaisesRegex(ValueError, "packages"):
            batch.verify_runtime(changed, runtime)


if __name__ == "__main__":
    unittest.main()
