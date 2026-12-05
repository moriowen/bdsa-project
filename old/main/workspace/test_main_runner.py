"""Calibrated/main scope and resumability safeguards, without ML execution."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_pilot as runner


class MainRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = runner.load_json(runner.ROOT / "ice/pilot_config.json")
        cls.config["protocol_version"] = "calibration-3-ice-1"
        cls.config["compression_common"].pop("max_capacity_prompt")
        cls.config["compression_common"].update(prefill_kv_target_bytes=16777216, prefill_kv_relative_tolerance=0.005)
        for method, value in {"snapkv": 128, "pyramidkv": 117, "adakv": 128, "headkv": 120}.items():
            cls.config["methods"][method]["max_capacity_prompt"] = value

    def test_all_capacity_consumers_accept_no_common_nominal_setting(self):
        self.assertEqual(runner.configured_methods(self.config), ["FullKV", "snapkv", "pyramidkv", "adakv", "headkv"])
        self.assertIsNone(runner.method_capacity(self.config, "FullKV"))
        self.assertEqual(runner.expected_lengths(self.config, "snapkv", 1345, 32), [128] * 32)
        pyramid = runner.expected_lengths(self.config, "pyramidkv", 1345, 32)
        self.assertEqual((pyramid[0], pyramid[-1], sum(pyramid)), (221, 35, 4096))
        self.assertEqual(runner.method_capacity(self.config, "headkv"), 120)
        bad = copy.deepcopy(self.config)
        bad["methods"]["headkv"]["max_capacity_prompt"] = 128
        with self.assertRaisesRegex(ValueError, "capacities differ"):
            runner.configured_methods(bad)

    def test_budget_checks_logical_and_actual_storage_and_exempts_fullkv(self):
        runner.check_prefill_budget({"logical_bytes": 16777216, "unique_tensor_storage_bytes": 16777216}, self.config, "snapkv")
        runner.check_prefill_budget({"logical_bytes": 16777216 + 65536, "unique_tensor_storage_bytes": 16777216 + 65536}, self.config, "adakv")
        with self.assertRaisesRegex(ValueError, "unique_tensor_storage_bytes"):
            runner.check_prefill_budget({"logical_bytes": 16777216, "unique_tensor_storage_bytes": 2 * 16777216}, self.config, "snapkv")
        with self.assertRaisesRegex(ValueError, "outside"):
            runner.check_prefill_budget({"logical_bytes": 17 * 1024**2, "unique_tensor_storage_bytes": 17 * 1024**2}, self.config, "headkv")
        runner.check_prefill_budget({"logical_bytes": 10**9, "unique_tensor_storage_bytes": 10**9}, self.config, "FullKV")

    def main_payload(self, folder):
        prep = folder / "prep.json"
        prep.write_text("{}")
        ids = [str(i) for i in range(92)]
        (folder / "ids.json").write_text(json.dumps({"ids": ids}))
        originals = [{"id": str(i), "input_token_count": 20, "input_token_ids_sha256": "hash" + str(i),
                      "status": "eligible" if i < 92 else "excluded"} for i in range(150)]
        (folder / "input_manifest.jsonl").write_text("\n".join(map(json.dumps, originals)) + "\n")
        rows = [{**originals[i], "pilot_order": i + 1, "evaluation_order": i + 1, "input_ids": [i] * 20} for i in range(92)]
        payload = folder / "main_inputs.jsonl"
        payload.write_text("\n".join(map(json.dumps, rows)) + "\n")
        manifest = {"question_count": 92, "count": 92, "ordered_ids": ids,
                    "source_preparation_manifest_sha256": runner.file_sha256(prep),
                    "source_eligible_ids_sha256": runner.file_sha256(folder / "ids.json"),
                    "source_input_manifest_sha256": runner.file_sha256(folder / "input_manifest.jsonl"),
                    "payload_sha256": {payload.name: runner.file_sha256(payload)},
                    "model_revision": self.config["model"]["revision"], "dataset_sha256": self.config["sources"]["dataset_sha256"]}
        (folder / "main_manifest.json").write_text(json.dumps(manifest))
        config = copy.deepcopy(self.config)
        config["inputs"].update(main_preparation_manifest_file="main_manifest.json", main_input_tokens_file="main_inputs.jsonl", main_ids_file="ids.json")
        return config, prep, rows, manifest

    def test_main_inputs_match_original_hashes_even_when_new_manifest_rehashed(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "ROOT", Path(tmp)):
            config, prep, rows, manifest = self.main_payload(Path(tmp))
            self.assertEqual(len(runner.load_main_rows(config, prep)), 92)
            rows[5]["input_token_ids_sha256"] = "changed"
            payload = Path(tmp) / "main_inputs.jsonl"
            payload.write_text("\n".join(map(json.dumps, rows)) + "\n")
            manifest["payload_sha256"][payload.name] = runner.file_sha256(payload)
            (Path(tmp) / "main_manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "original frozen hash"):
                runner.load_main_rows(config, prep)

    def resume_files(self, folder, complete=False):
        protocol = folder / "snapkv.protocol.json"
        protocol.write_text(json.dumps(self.config))
        rows = [{"id": str(i), "pilot_order": i + 1, "input_token_count": 1345,
                 "input_token_ids_sha256": "inputhash" + str(i)} for i in range(2)]
        identity = {"method": "snapkv", "run_kind": "initial", "protocol": {"config": self.config, "sha256": runner.file_sha256(protocol)},
                    "runner_sha256": "runner", "preparation_manifest_sha256": "preparation", "main_preparation_manifest_sha256": None,
                    "model_revision": self.config["model"]["revision"], "factory_commit": self.config["sources"]["factory_commit"],
                    "requested_ids": [r["id"] for r in rows]}
        shape = [1, 8, 128, 128]
        snapshot = {"logical_bytes": 16777216, "unique_tensor_storage_bytes": 16777216,
                    "layers": [{"layer_index": i, **{key: {"shape": shape, "dtype": "torch.bfloat16"} for key in ("key", "value")}} for i in range(32)]}
        def result(row):
            return {**row, **{k: identity[k] for k in ("method", "run_kind", "model_revision", "factory_commit")},
                    "protocol_sha256": identity["protocol"]["sha256"], "status": "ok", "error": None, "prediction": "",
                    "generated_token_ids": [128009], "generated_token_count": 1, "forward_count": 1, "actual_decode_forward_count": 0,
                    "termination_token_id": 128009, "termination_reason": "eos", "cache_shape_check": "passed",
                    "kv": {"prefill": snapshot, "final_executed_forward": snapshot}}
        result_path = folder / "snapkv.jsonl"
        result_path.write_text(json.dumps(result(rows[0])) + "\n" + (json.dumps(result(rows[1])) + "\n" if complete else '{"partial'))
        meta = {**identity, "status": "ok" if complete else "running", "runtime": {"python": "3.11.9"}, "weights": {},
                "actual_model_config": {"num_hidden_layers": 32, "num_key_value_heads": 8, "num_attention_heads": 32, "hidden_size": 4096}}
        if complete:
            meta["result_sha256"] = runner.file_sha256(result_path)
        meta_path = folder / "snapkv.meta.json"
        meta_path.write_text(json.dumps(meta))
        return result_path, meta_path, protocol, identity, rows

    def test_resume_keeps_good_rows_and_tolerates_only_a_partial_last_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.resume_files(Path(tmp))
            before = paths[0].read_bytes()
            _, reusable = runner.load_resume_records(*paths, self.config)
            self.assertEqual(list(reusable), ["0"])
            self.assertEqual(paths[0].read_bytes(), before)
            paths[0].write_bytes(before + b"\n")
            with self.assertRaisesRegex(ValueError, "Malformed resume"):
                runner.load_resume_records(*paths, self.config)

    def test_completed_results_require_checksum_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.resume_files(Path(tmp), complete=True)
            _, reusable = runner.load_resume_records(*paths, self.config)
            self.assertEqual(len(reusable), 2)
            changed_identity = copy.deepcopy(paths[3]); changed_identity["runner_sha256"] = "new code"
            with self.assertRaisesRegex(ValueError, "runner_sha256"):
                runner.load_resume_records(*paths[:3], changed_identity, paths[4], self.config)
            paths[0].write_text(paths[0].read_text().replace('"prediction": ""', '"prediction": "changed"'))
            with self.assertRaisesRegex(ValueError, "checksum"):
                runner.load_resume_records(*paths, self.config)

    def test_runtime_identity_accepts_device_ordinal_change_not_gpu_type(self):
        a = {"gpu_name": "NVIDIA A100 80GB PCIe", "cuda_visible_devices": "2", "python": "3.11.9"}
        b = {**a, "cuda_visible_devices": "0"}
        self.assertEqual(runner.runtime_identity(a), runner.runtime_identity(b))
        b["gpu_name"] = "NVIDIA H100"
        self.assertNotEqual(runner.runtime_identity(a), runner.runtime_identity(b))

    def test_atomic_results_keep_one_row_per_id_in_frozen_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.jsonl"
            runner.write_result_rows(path, [{"id": "a"}, {"id": "b"}], {"b": {"id": "b", "value": 2}, "a": {"id": "a", "value": 1}})
            self.assertEqual([json.loads(x)["id"] for x in path.read_text().splitlines()], ["a", "b"])
            self.assertFalse(path.with_suffix('.jsonl.tmp').exists())

    def test_interrupted_method_resumes_only_failed_question_and_completed_run_is_immutable(self):
        class ModelConfig:
            num_hidden_layers, num_key_value_heads, num_attention_heads, hidden_size = 32, 8, 32, 4096

            def to_dict(self):
                return {key: getattr(self, key) for key in ("num_hidden_layers", "num_key_value_heads", "num_attention_heads", "hidden_size")}

        class Attention:
            def forward(self):
                pass

        model = SimpleNamespace(config=ModelConfig(), model=SimpleNamespace(layers=[SimpleNamespace(self_attn=Attention())]))
        generation = SimpleNamespace(to_dict=lambda: self.config["generation"])
        runtime = {"python": "3.11.9", "gpu_name": "NVIDIA A100 80GB PCIe"}
        weights = {"revision": self.config["model"]["revision"]}
        torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None))
        snapshot = {"logical_bytes": 16777216, "unique_tensor_storage_bytes": 16777216,
                    "layers": [{"layer_index": i, **{key: {"shape": [1, 8, 128, 128], "dtype": "torch.bfloat16"} for key in ("key", "value")}} for i in range(32)]}
        answer = {"prediction": "", "generated_token_ids": [128009], "generated_token_count": 1,
                  "termination_reason": "eos", "termination_token_id": 128009, "forward_count": 1, "actual_decode_forward_count": 0,
                  "cache_shape_check": "passed", "kv": {"prefill": snapshot, "final_executed_forward": snapshot}}
        rows = [{"id": str(i), "pilot_order": i + 1, "input_token_count": 1345,
                 "input_token_ids_sha256": "inputhash" + str(i)} for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(runner.os.environ, {"SLURM_JOB_ID": "test-job"}):
            folder = Path(tmp)
            config_path = folder / "config.json"; config_path.write_text(json.dumps(self.config))
            args = SimpleNamespace(method="snapkv", output_dir=folder, config=config_path, model_path=folder,
                                   model_manifest=folder / "manifest.json", repeat=None, smoke=False, resume=True)
            with patch.object(runner, "runtime_preflight", return_value=(torch, runtime)), \
                 patch.object(runner, "validate_weights", return_value=weights), \
                 patch.object(runner, "load_model", return_value=(model, None, generation)) as loader:
                with patch.object(runner, "execute_question", side_effect=[answer, RuntimeError("interrupted")]) as execution:
                    self.assertEqual(runner._execute_resumable_locked(args, self.config, {}, rows, "snapkv"), 2)
                    self.assertEqual(execution.call_count, 2)
                with patch.object(runner, "execute_question", return_value=answer) as execution:
                    self.assertEqual(runner._execute_resumable_locked(args, self.config, {}, rows, "snapkv"), 0)
                    self.assertEqual(execution.call_count, 1)
                    self.assertEqual(execution.call_args.args[3]["id"], "1")
                archived = folder / "attempts/snapkv/before_attempt_002/snapkv.jsonl"
                self.assertEqual([json.loads(line)["status"] for line in archived.read_text().splitlines()], ["ok", "error"])
                artifacts = [folder / f"snapkv.{suffix}" for suffix in ("jsonl", "meta.json", "protocol.json")]
                before = {path: path.read_bytes() for path in artifacts}
                loader.reset_mock()
                with patch.object(runner, "execute_question") as execution:
                    self.assertEqual(runner._execute_resumable_locked(args, self.config, {}, rows, "snapkv"), 0)
                    execution.assert_not_called()
                    loader.assert_not_called()
                self.assertEqual({path: path.read_bytes() for path in artifacts}, before)


if __name__ == "__main__":
    unittest.main()
