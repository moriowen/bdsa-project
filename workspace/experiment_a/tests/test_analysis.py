import copy
import importlib.util
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1] / "analyze.py"
spec = importlib.util.spec_from_file_location("expa_analysis", PATH)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def result(tokens=None, ms=12.0):
    tokens = tokens or [1, 2, 128009]
    return {"prediction": "answer", "generated_token_ids": tokens,
            "generated_token_count": len(tokens), "forward_count": len(tokens),
            "actual_decode_forward_count": len(tokens)-1,
            "termination_reason": "eos" if tokens[-1] == 128009 else "length_limit",
            "termination_token_id": tokens[-1],
            "timing": {"host_generation_ms": ms, "gpu_generation_ms": 10,
                       "gpu_prefill_logits_ms": 3, "gpu_generate_to_prefill_ms": 4,
                       "gpu_post_prefill_ms": 6, "gpu_ms_per_decode_forward": 3}}


def record(rep, tokens=None, ms=12.0):
    return {"repetition": rep, "status": "ok", "result": result(tokens, ms), "audit_errors": []}


def snapshot(length):
    layers = []
    for i in range(32):
        tensor = {"shape": [1, 8, length, 128], "dtype": "torch.bfloat16"}
        layers.append({"layer_index": i, "head_lengths": [length] * 8,
                       "key": dict(tensor), "value": dict(tensor)})
    size = 32 * 8 * length * 128 * 4
    return {"layers": layers, "logical_bytes": size, "unique_tensor_storage_bytes": size}


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.config = {"generation": {"eos_token_id": [128001, 128009]},
                       "compression_common": {"prefill_kv_target_bytes": 16 * 1024**2,
                                              "prefill_kv_relative_tolerance": .005}}
        self.row = {"input_token_count": 1500, "max_new_tokens": 64}

    def test_mismatch_excludes_whole_condition_without_discarding_time(self):
        ref = record(0)
        repeated = [record(0, ms=10), record(1, [2, 1, 128009], 20), record(2, ms=30)]
        verdict = a.timing_condition(ref, repeated, 3)
        self.assertFalse(verdict["primary_eligible"])
        self.assertIsNone(verdict["primary_time_summary"])
        self.assertEqual(verdict["reference_only_time_summary"]["median"], 20)
        self.assertEqual(verdict["mismatched_repetitions"], [1])

    def test_missing_or_failed_repetition_is_not_a_zero_time(self):
        failed = {"repetition": 1, "status": "oom", "result": {}}
        verdict = a.timing_condition(record(0), [record(0, ms=10), failed, None], 3)
        self.assertFalse(verdict["primary_eligible"])
        self.assertEqual(verdict["valid_repetitions"], 1)
        self.assertEqual(verdict["reference_only_time_summary"]["mean"], 10)

    def test_identical_repetitions_are_eligible_but_remain_one_condition(self):
        verdict = a.timing_condition(record(0), [record(0, ms=10), record(1, ms=20)], 2)
        self.assertTrue(verdict["primary_eligible"])
        self.assertEqual(verdict["primary_time_summary"]["median"], 15)

    def test_duplicate_or_zero_repetition_scope_cannot_pass(self):
        self.assertFalse(a.timing_condition(record(0), [record(0), record(0)], 2)["primary_eligible"])
        self.assertFalse(a.timing_condition(record(0), [], 0)["primary_eligible"])

    def test_task_limit_and_eos_are_independent_checks(self):
        limited = result([1] * 32)
        limited["timing"] = {}
        self.assertEqual(a.output_validation(limited, {"max_new_tokens": 32}, self.config), [])
        self.assertIn("generation_exceeds_task_limit", a.output_validation(limited, {"max_new_tokens": 31}, self.config))
        limited["termination_reason"] = "eos"
        self.assertIn("termination_reason_mismatch", a.output_validation(limited, {"max_new_tokens": 32}, self.config))

    def test_code_line_extraction_preserves_official_behavior(self):
        self.assertEqual(a.official_evaluation_text("lcc", "\n```python\n# comment\n//comment\nreturn value\nnext"), "return value")
        self.assertEqual(a.official_evaluation_text("lcc", "# only comment"), "")
        self.assertEqual(a.official_evaluation_text("qasper", "First\nSecond"), "First\nSecond")

    def cache_result(self, initial=128):
        r = result()
        r["kv"] = {"prefill": snapshot(initial), "final_executed_forward": snapshot(initial + 2)}
        r["gpu_memory"] = {"allocated_before_generation_bytes": 1000,
                           "reserved_before_generation_bytes": 1500,
                           "peak_allocated_bytes": 2000, "peak_reserved_bytes": 3000}
        return r

    def test_storage_overallocation_fails_even_if_logical_budget_matches(self):
        r = self.cache_result()
        self.assertEqual(a.cache_validation(r, self.row, "snapkv", self.config), [])
        r["kv"]["prefill"]["unique_tensor_storage_bytes"] *= 2
        self.assertIn("prefill_budget_unique_tensor_storage_bytes", a.cache_validation(r, self.row, "snapkv", self.config))

    def test_fullkv_is_not_forced_into_compressed_budget(self):
        r = self.cache_result(1500)
        self.assertEqual(a.cache_validation(r, self.row, "FullKV", self.config), [])
        self.assertIn("fullkv_not_full_length", a.cache_validation(self.cache_result(128), self.row, "FullKV", self.config))

    def test_decode_growth_and_cuda_boundaries_are_audited(self):
        r = self.cache_result()
        r["kv"]["final_executed_forward"] = snapshot(131)
        self.assertIn("decode_cache_growth_mismatch", a.cache_validation(r, self.row, "snapkv", self.config))
        r = result()
        self.assertEqual(a.timing_validation(r), [])
        r["timing"]["gpu_generation_ms"] = 12
        self.assertIn("cuda_intervals_do_not_sum", a.timing_validation(r))

    def test_undefined_single_sample_stddev_and_empty_values_remain_null(self):
        self.assertIsNone(a.numeric_summary([4])["stddev"])
        self.assertIsNone(a.numeric_summary([])["mean"])
        self.assertEqual(a.numeric_summary([1, 2, 3, 4])["iqr"], 1.5)


if __name__ == "__main__":
    unittest.main()
