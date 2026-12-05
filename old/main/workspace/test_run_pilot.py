"""Runner safeguards tested without torch, models, or benchmark answers."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_pilot as runner


class FakeStorage:
    def __init__(self, pointer, size):
        self.pointer, self.size = pointer, size

    def data_ptr(self):
        return self.pointer

    def nbytes(self):
        return self.size


class FakeTensor:
    def __init__(self, shape, storage, offset=0):
        self.shape, self.storage, self.offset = shape, storage, offset
        self.device, self.dtype = "cuda:0", "torch.bfloat16"

    def untyped_storage(self):
        return self.storage

    def numel(self):
        total = 1
        for size in self.shape:
            total *= size
        return total

    def element_size(self):
        return 2

    def storage_offset(self):
        return self.offset


class FakeVector:
    def __init__(self, values):
        self.values = values

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self.values)


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = runner.load_json(runner.ROOT / "pilot_config.json")

    def test_only_frozen_repeat_subset_is_allowed(self):
        rows = [{"pilot_order": n} for n in range(1, 11)]
        self.assertEqual([r["pilot_order"] for r in runner.select_rows(rows, "1,5,10")], [1, 5, 10])
        for invalid in ("1", "1,5,10,10", "2,5,10", "10,5,1"):
            with self.assertRaises(ValueError):
                runner.select_rows(rows, invalid)

    def test_cpu_profile_is_explicit_and_restricted_to_shortest_one(self):
        config, _, rows = runner.validate_artifacts(runner.ROOT / "pilot_cpu_smoke_config.json")
        self.assertTrue(runner.cpu_smoke(config))
        self.assertFalse(runner.cpu_smoke(self.config))
        self.assertEqual([row["pilot_order"] for row in rows], [1])
        with self.assertRaisesRegex(ValueError, "does not authorize repeat"):
            runner.validate_artifacts(runner.ROOT / "pilot_cpu_smoke_config.json", "1,5,10")
        changed = copy.deepcopy(config)
        changed["execution"]["pilot_orders"] = [1, 2]
        with self.assertRaisesRegex(ValueError, "shortest frozen question"):
            runner.cpu_smoke(changed)
        changed = copy.deepcopy(config)
        changed["protocol_version"] = "pilot-1"
        with self.assertRaisesRegex(ValueError, "explicitly authorized"):
            runner.cpu_smoke(changed)

    def test_os_rss_units_are_not_confused(self):
        with patch.object(runner.resource, "getrusage", return_value=SimpleNamespace(ru_maxrss=123)):
            with patch.object(runner.platform, "system", return_value="Darwin"):
                self.assertEqual(runner.process_high_water_rss_bytes(), 123)
            with patch.object(runner.platform, "system", return_value="Linux"):
                self.assertEqual(runner.process_high_water_rss_bytes(), 123 * 1024)

    def test_exact_frozen_payloads_validate_without_ml_imports(self):
        _, _, rows = runner.validate_artifacts(runner.ROOT / "pilot_config.json")
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[-1]["input_token_count"], 8079)

    def test_cache_byte_measurement_deduplicates_underlying_storage(self):
        shared = FakeStorage(100, 256)
        key = FakeTensor([1, 2, 4, 8], shared)
        value = FakeTensor([1, 2, 4, 8], shared, offset=64)
        cache = SimpleNamespace(key_cache=[key], value_cache=[value])
        measured = runner.measure_cache(cache)
        self.assertEqual(measured["logical_bytes"], 256)
        self.assertEqual(measured["unique_tensor_storage_bytes"], 256)
        self.assertEqual(measured["unique_storage_count"], 1)
        self.assertEqual(measured["layers"][0]["value"]["storage_offset"], 64)
        # Measurements are JSON data, not retained tensor references.
        json.dumps(measured)

    def test_observer_separates_prefill_from_executed_decode(self):
        observer = runner.CacheObserver(1345)
        def output_for(length):
            shape = [1, 8, length, 128]
            cache = SimpleNamespace(key_cache=[FakeTensor(shape, FakeStorage(1, 4096 * length))],
                                    value_cache=[FakeTensor(shape, FakeStorage(2, 4096 * length))])
            return SimpleNamespace(past_key_values=cache)
        observer(None, (), {"input_ids": SimpleNamespace(shape=[1, 1345])}, output_for(128))
        observer(None, (), {"input_ids": SimpleNamespace(shape=[1, 1])}, output_for(129))
        self.assertEqual(observer.forward_count, 2)
        self.assertEqual(observer.decode_forward_count, 1)
        self.assertEqual(observer.prefill["layers"][0]["key"]["shape"][2], 128)
        self.assertEqual(observer.final["layers"][0]["key"]["shape"][2], 129)

    def test_pyramid_budget_rounding_and_fullkv_are_distinct(self):
        for method in ("snapkv", "streamingllm", "h2o"):
            self.assertEqual(runner.expected_lengths(self.config, method, 8079, 32), [128] * 32)
        pyramid = runner.expected_lengths(self.config, "pyramidkv", 8079, 32)
        self.assertEqual((pyramid[0], pyramid[-1], sum(pyramid)), (242, 25, 4272))
        self.assertEqual(runner.expected_lengths(self.config, "FullKV", 8079, 32), [8079] * 32)

    def test_shape_validation_detects_silent_uncompressed_path(self):
        layers = []
        for index in range(32):
            tensors = {key: {"shape": [1, 8, 1345, 128], "dtype": "torch.bfloat16"} for key in ("key", "value")}
            layers.append({"layer_index": index, **tensors})
        observer = SimpleNamespace(forward_count=1, decode_forward_count=0,
                                   prefill={"layers": layers}, final={"layers": layers})
        model = SimpleNamespace(num_hidden_layers=32, num_key_value_heads=8, num_attention_heads=32, hidden_size=4096)
        runner.check_observations(observer, self.config, "FullKV", 1345, model, 1)
        with self.assertRaisesRegex(ValueError, "Unexpected snapkv"):
            runner.check_observations(observer, self.config, "snapkv", 1345, model, 1)

    def test_weight_manifest_rejects_same_size_tampering(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            shard = "model-00001-of-00001.safetensors"
            payloads = {"config.json": b"{}", shard: b"mockweight", "model.safetensors.index.json": json.dumps({"weight_map": {"weight": shard}}).encode()}
            for name, blob in payloads.items():
                (path / name).write_bytes(blob)
            files = {name: {"sha256": hashlib.sha256(blob).hexdigest(), "size": len(blob)} for name, blob in payloads.items()}
            manifest = {"model_id": self.config["model"]["id"], "revision": self.config["model"]["revision"], "files": files}
            manifest_path = path / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            prep = {"model_metadata_file_sha256": {"config.json": files["config.json"]["sha256"]}}
            runner.validate_weights(path, manifest_path, self.config, prep)
            (path / shard).write_bytes(b"MOCKWEIGHT")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                runner.validate_weights(path, manifest_path, self.config, prep)

    def adaptive_config(self):
        config = copy.deepcopy(self.config)
        config["protocol_version"] = "pilot-3-ice-1"
        config["model"]["attn_implementation"] = "flash_attention_2"
        config["execution"]["method_order"] = ["FullKV", "snapkv", "pyramidkv", "adakv", "headkv"]
        config["methods"] = {method: settings for method, settings in config["methods"].items() if method not in ("streamingllm", "h2o")}
        config["methods"]["adakv"] = {"window_size": 2, "kernel_size": 7, "pooling": "maxpool", "floor_ratio": 0.2, "normalize": True}
        config["methods"]["headkv"] = {"window_size": 2, "kernel_size": 7, "pooling": "maxpool", "head_beta": 1.01}
        config["compression_common"]["max_capacity_prompt"] = 8
        return config

    def test_adaptive_profile_rejects_mixed_methods_and_sdpa(self):
        config = self.adaptive_config()
        self.assertEqual(runner.configured_methods(config)[-1], "headkv")
        config["model"]["attn_implementation"] = "sdpa"
        with self.assertRaisesRegex(ValueError, "FlashAttention 2"):
            runner.configured_methods(config)
        config = self.adaptive_config()
        config["execution"]["method_order"][-1] = "h2o"
        with self.assertRaisesRegex(ValueError, "supported five-method"):
            runner.configured_methods(config)

    def test_gpu_smoke_cannot_be_confused_with_pilot_or_repeat(self):
        config = self.adaptive_config()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps(config))
            with patch.object(runner, "load_head_scores", return_value=[[1]]):
                _, _, rows = runner.validate_artifacts(path, smoke=True)
                self.assertEqual([row["pilot_order"] for row in rows], [1])
                with self.assertRaisesRegex(ValueError, "cannot be combined"):
                    runner.validate_artifacts(path, repeat="1,5,10", smoke=True)
        with self.assertRaisesRegex(ValueError, "GPU smoke requires"):
            runner.validate_artifacts(runner.ROOT / "pilot_config.json", smoke=True)

    def test_head_scores_require_hash_and_layer_major_key_order(self):
        config = self.adaptive_config()
        with tempfile.TemporaryDirectory() as folder, patch.object(runner, "ROOT", Path(folder)):
            path = Path(folder) / "scores.json"
            path.write_text(json.dumps({"0-0": [1, 2], "0-1": [0, 3]}))
            config["methods"]["headkv"].update(head_score_file="scores.json", head_score_sha256=runner.file_sha256(path))
            self.assertEqual(runner.load_head_scores(config, 1, 2), [[1, 2], [0, 3]])
            path.write_text(json.dumps({"0-1": [0, 3], "0-0": [1, 2]}))
            with self.assertRaisesRegex(ValueError, "checksum"):
                runner.load_head_scores(config, 1, 2)
            config["methods"]["headkv"]["head_score_sha256"] = runner.file_sha256(path)
            with self.assertRaisesRegex(ValueError, "keys/order"):
                runner.load_head_scores(config, 1, 2)

    def test_headkv_group_mean_rounding_window_and_clipping(self):
        config = self.adaptive_config()
        model = SimpleNamespace(num_hidden_layers=1, num_key_value_heads=2, num_attention_heads=4, hidden_size=32)
        # (1+2)/2 rounds to 2; (5+100)/2 clips to the 18-token past;
        # the recent window adds 2 to both.
        self.assertEqual(runner.headkv_expected_lengths(config, model, 20, [[1, 2, 5, 100]]), [[4, 20]])
        config["compression_common"]["kv_cache_granularity"] = "query_head"
        self.assertEqual(runner.headkv_expected_lengths(config, model, 20, [[1, 2, 5, 100]]), [[3, 4, 7, 20]])
        self.assertEqual(runner.stored_head_count(config, "FullKV", model), 2)
        self.assertEqual(runner.stored_head_count(config, "headkv", model), 4)

    def test_flattened_cache_records_actual_head_lengths_and_bytes(self):
        key = FakeTensor([16, 8], FakeStorage(1, 256))
        value = FakeTensor([16, 8], FakeStorage(2, 256))
        cache = SimpleNamespace(key_cache=[key], value_cache=[value])
        cluster = SimpleNamespace(head_lens=FakeVector([4, 12]), cu_klen=FakeVector([0, 4, 16]), klen_sum=16, max_seqlen_k=12)
        layers = [SimpleNamespace(self_attn=SimpleNamespace(kv_cluster=cluster))]
        measured = runner.measure_cache(cache, layers)
        self.assertEqual(measured["logical_bytes"], 512)
        self.assertEqual(measured["unique_tensor_storage_bytes"], 512)
        self.assertEqual(measured["layers"][0]["head_lengths"], [4, 12])
        self.assertEqual(measured["layers"][0]["stored_head_count"], 2)

    def adaptive_snapshot(self, lengths):
        cumulative = [0]
        for length in lengths:
            cumulative.append(cumulative[-1] + length)
        return {"layers": [{"layer_index": 0, "head_lengths": lengths, "stored_head_count": len(lengths),
                            "cu_klen": cumulative, "klen_sum": sum(lengths), "max_seqlen_k": max(lengths),
                            **{key: {"shape": [sum(lengths), 8], "dtype": "torch.bfloat16"} for key in ("key", "value")}}]}

    def test_adaptive_validation_detects_metadata_or_decode_corruption(self):
        config = self.adaptive_config()
        model = SimpleNamespace(num_hidden_layers=1, num_key_value_heads=2, num_attention_heads=4, hidden_size=32)
        observer = SimpleNamespace(forward_count=2, decode_forward_count=1,
                                   prefill=self.adaptive_snapshot([4, 12]), final=self.adaptive_snapshot([5, 13]))
        runner.check_observations(observer, config, "adakv", 20, model, 2)
        observer.final["layers"][0]["cu_klen"][-1] += 1
        with self.assertRaisesRegex(ValueError, "metadata"):
            runner.check_observations(observer, config, "adakv", 20, model, 2)
        observer.final = self.adaptive_snapshot([6, 12])
        with self.assertRaisesRegex(ValueError, "append exactly"):
            runner.check_observations(observer, config, "adakv", 20, model, 2)

    def test_headkv_validation_rejects_wrong_budget_even_at_same_total(self):
        config = self.adaptive_config()
        model = SimpleNamespace(num_hidden_layers=1, num_key_value_heads=2, num_attention_heads=4, hidden_size=32)
        snapshot = self.adaptive_snapshot([4, 12])
        observer = SimpleNamespace(forward_count=1, decode_forward_count=0, prefill=snapshot, final=snapshot)
        runner.check_observations(observer, config, "headkv", 20, model, 1, [[2, 2, 10, 10]])
        with self.assertRaisesRegex(ValueError, "frozen head budgets"):
            runner.check_observations(observer, config, "headkv", 20, model, 1, [[3, 3, 9, 9]])


if __name__ == "__main__":
    unittest.main()
