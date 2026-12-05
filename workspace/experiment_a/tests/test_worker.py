"""CPU-only protocol tests; no torch import, model loading, or inference."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("experiment_a_worker", ROOT / "experiment_a/run_worker.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class WorkerProtocolTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "experiment_a/config.json").read_text())
        self.row = {"id": "qasper__example", "source_id": "example", "task": "qasper", "input_ids": [1, 2, 3],
                    "input_token_count": 3, "input_token_ids_sha256": worker.pilot.token_hash([1, 2, 3]),
                    "max_new_tokens": 128, "answers": ["yes"]}

    def snapshot(self, logical=16777216, storage=16777216):
        return {"logical_bytes": logical, "unique_tensor_storage_bytes": storage,
                "layers": [{"stored_head_count": 8, "head_lengths": [128] * 8,
                            "key": {"dtype": "torch.bfloat16"}, "value": {"dtype": "torch.bfloat16"}}
                           for _ in range(32)]}

    def test_task_limit_uses_row_task_and_does_not_mutate_config(self):
        cfg = worker.row_config(self.config, self.row, trace=True)
        self.assertEqual(cfg["generation"]["max_new_tokens"], 128)
        self.assertEqual(self.config["generation"]["max_new_tokens"], 64)
        self.assertTrue(cfg["diagnostics"]["retained_positions"])
        self.assertFalse(self.config["diagnostics"]["retained_positions"])

    def test_mutated_input_hash_rejected(self):
        worker.validate_rows([self.row], self.config)
        self.row["input_ids"][0] = 99
        with self.assertRaisesRegex(ValueError, "identity"):
            worker.validate_rows([self.row], self.config)

    def test_context_limit_uses_task_specific_output(self):
        self.row["input_ids"] = [1] * 8070
        self.row["input_token_count"] = 8070
        self.row["input_token_ids_sha256"] = worker.pilot.token_hash(self.row["input_ids"])
        with self.assertRaisesRegex(ValueError, "context limit"):
            worker.validate_rows([self.row], self.config)

    def test_logical_and_actual_storage_both_required(self):
        self.assertEqual(worker.check_budget(self.snapshot(), self.config, "snapkv")["status"], "passed")
        for snapshot in [self.snapshot(logical=16000000), self.snapshot(storage=18000000)]:
            with self.assertRaises(worker.BudgetError):
                worker.check_budget(snapshot, self.config, "snapkv")

    def test_fullkv_not_forced_into_compressed_budget(self):
        self.assertIsNone(worker.check_budget(self.snapshot(500000000, 500000000), self.config, "FullKV")["target_bytes"])

    def test_wrong_head_layout_rejected(self):
        snapshot = self.snapshot()
        snapshot["layers"][0]["stored_head_count"] = 32
        with self.assertRaisesRegex(ValueError, "native KV"):
            worker.check_budget(snapshot, self.config, "headkv")

    def test_immutable_output_never_overwrites_existing(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "record.json"
            worker.immutable_json(p, {"a": 1})
            with self.assertRaises(FileExistsError):
                worker.immutable_json(p, {"a": 2})
            self.assertEqual(json.loads(p.read_text()), {"a": 1})

    def test_current_reference_matching_not_archived_results(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            result = {"generated_token_ids": [2, 5]}
            self.assertEqual(worker.output_match(run, "snapkv", self.row, result, "timing")["status"], "missing_reference")
            worker.immutable_json(worker.record_path(run, "reference", "snapkv", 0, self.row["id"]), {"status": "ok", "result": result})
            self.assertEqual(worker.output_match(run, "snapkv", self.row, result, "timing")["status"], "matched")
            self.assertEqual(worker.output_match(run, "snapkv", self.row, {"generated_token_ids": [3]}, "trace")["status"], "mismatched")

    def test_resume_checks_complete_input_row_and_config_identity(self):
        args = SimpleNamespace(run_id="test", kind="reference", method="FullKV", repetition=0)
        identity = worker.record_identity(args, self.row, "config", "source")
        saved = {**identity, "status": "ok", "result": {"generated_token_ids": [10], "generated_token_ids_sha256": worker.pilot.token_hash([10])}}
        worker.verify_saved(saved, identity, Path("/tmp"))
        saved["config_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "config_sha256"):
            worker.verify_saved(saved, identity, Path("/tmp"))

    def test_eos_and_length_limit_are_separate_flags(self):
        tokenizer = SimpleNamespace(all_special_ids=[128009])
        cfg = copy.deepcopy(self.config)
        cfg["generation"]["max_new_tokens"] = 2
        result = worker.output_fields({"generated_token_ids": [3, 128009], "prediction": "x"}, tokenizer, cfg)
        self.assertEqual(result["stop_token_id"], 128009)
        self.assertTrue(result["output_limit_reached"])
        self.assertEqual(result["generated_non_special_token_count"], 1)

    def test_path_traversal_rejected(self):
        with self.assertRaises(ValueError):
            worker.record_path(Path("/tmp"), "reference", "snapkv", 0, "../bad")

    def test_worker_order_is_repeatable_and_input_scope_preserved(self):
        rows = [{**self.row, "id": str(i)} for i in range(20)]
        actual = worker.select_rows(rows, None, 1, "timing")
        self.assertEqual(actual, worker.select_rows(rows, None, 1, "timing"))
        self.assertEqual({r["id"] for r in actual}, {r["id"] for r in rows})
        self.assertNotEqual(actual, worker.select_rows(rows, None, 2, "timing"))

    def test_worker_order_uses_frozen_run_kind_and_round(self):
        rows = [{**self.row, "id": str(i)} for i in range(20)]
        expected = sorted(rows, key=lambda row: worker.hashlib.sha256(f"run/timing/2/{row['id']}".encode()).hexdigest())
        self.assertEqual(expected, worker.select_rows(rows, None, 2, "timing", "run"))

    def test_uuid_fallback_allocates_context_and_matches_only_own_pid(self):
        fake = SimpleNamespace(cuda=SimpleNamespace(get_device_properties=mock.Mock(return_value=SimpleNamespace()), synchronize=mock.Mock()), empty=mock.Mock())
        with mock.patch.object(worker.subprocess, "check_output", return_value="99, GPU-other\n42, GPU-mine\n") as query, mock.patch.object(worker.os, "getpid", return_value=42):
            self.assertEqual(worker.gpu_uuid_for_process(fake), "GPU-mine")
        fake.empty.assert_called_once_with(1, device="cuda:0")
        fake.cuda.synchronize.assert_called_once()
        query.assert_called_once()

    def test_uuid_fallback_does_not_guess_from_other_process(self):
        fake = SimpleNamespace(cuda=SimpleNamespace(get_device_properties=mock.Mock(return_value=SimpleNamespace(uuid=None)), synchronize=mock.Mock()), empty=mock.Mock())
        with mock.patch.object(worker.subprocess, "check_output", return_value="99, GPU-other\n"), mock.patch.object(worker.os, "getpid", return_value=42):
            with self.assertRaisesRegex(ValueError, "GPU UUID"):
                worker.gpu_uuid_for_process(fake)

    def test_preparation_hash_binds_payload_and_config(self):
        with tempfile.TemporaryDirectory() as td:
            inputs = Path(td) / "inputs.jsonl"
            cfg = Path(td) / "config.json"
            inputs.write_text(json.dumps(self.row) + "\n")
            cfg.write_text(json.dumps(self.config))
            prep = {"inputs_sha256": worker.pilot.file_sha256(inputs), "config_sha256": worker.pilot.file_sha256(cfg)}
            worker.verify_preparation(prep, inputs, cfg)
            inputs.write_text(json.dumps({**self.row, "answers": ["changed"]}) + "\n")
            with self.assertRaisesRegex(worker.IntegrityError, "payload"):
                worker.verify_preparation(prep, inputs, cfg)
            prep["inputs_sha256"] = worker.pilot.file_sha256(inputs)
            cfg.write_text("{}")
            with self.assertRaisesRegex(worker.IntegrityError, "configuration"):
                worker.verify_preparation(prep, inputs, cfg)

    def test_protocol_validation_is_integrity_failure_not_runtime_error(self):
        try:
            worker.pilot.require(False, "Generated input prefix differs")
        except ValueError as error:
            self.assertEqual(worker.failure_status(error), "integrity_failed")
        import kv_trace
        try:
            kv_trace.require(False, "measured cache lengths differ")
        except ValueError as error:
            self.assertEqual(worker.failure_status(error), "integrity_failed")
        self.assertEqual(worker.failure_status(ValueError("Model rejected unsupported argument")), "error")
        self.assertEqual(worker.failure_status(RuntimeError("kernel failure")), "error")
        self.assertEqual(worker.failure_status(worker.BudgetError("capacity")), "budget_failed")
        self.assertEqual(worker.failure_status(worker.IntegrityError("hash")), "integrity_failed")

    def test_oom_classification_remains_distinct(self):
        class FakeOOM(RuntimeError):
            pass
        self.assertEqual(worker.failure_status(FakeOOM("memory"), FakeOOM), "oom")


if __name__ == "__main__":
    unittest.main()
