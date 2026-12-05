"""Offline audit rejects real integrity defects without executing models."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audit_experiment import METHODS, compare_overlapping_questions, kv_check, token_hash


class AuditChecks(unittest.TestCase):
    def row(self, method):
        path = ROOT / "runs/ice_6747418/pilot" / (method + ".jsonl")
        return json.loads(path.read_text().splitlines()[0])

    def test_known_retained_storage_is_valid(self):
        for method in ("FullKV", "snapkv", "adakv"):
            kv_check(self.row(method), method)

    def test_nominal128_does_not_prove_equal_capacity(self):
        for method in ("pyramidkv", "headkv"):
            with self.assertRaisesRegex(ValueError, "prefill budget"):
                kv_check(self.row(method), method)

    def test_extra_backing_storage_is_rejected(self):
        row = self.row("snapkv")
        row["kv"]["prefill"]["unique_tensor_storage_bytes"] += 1024
        with self.assertRaisesRegex(ValueError, "logical/storage"):
            kv_check(row, "snapkv")

    def test_wrong_per_head_lengths_are_rejected(self):
        row = self.row("adakv")
        lengths = row["kv"]["final_executed_forward"]["layers"][0]["head_lengths"]
        lengths[0] += 1
        lengths[1] -= 1
        with self.assertRaisesRegex(ValueError, "per-head decode growth"):
            kv_check(row, "adakv")

    def test_precision_mismatch_is_rejected(self):
        row = self.row("snapkv")
        row["kv"]["prefill"]["layers"][0]["key"]["dtype"] = "torch.float16"
        with self.assertRaisesRegex(ValueError, "KV dtype"):
            kv_check(row, "snapkv")

    def test_input_hash_matches_frozen_representation(self):
        row = json.loads((ROOT / "preparation/pilot_inputs.jsonl").read_text().splitlines()[0])
        self.assertEqual(token_hash(row["input_ids"]), row["input_token_ids_sha256"])
        other = copy.deepcopy(row["input_ids"])
        other[-1] += 1
        self.assertNotEqual(token_hash(other), row["input_token_ids_sha256"])

    def cross_phase_fixture(self, folder, mismatch=False):
        for phase in ("calibration", "main"):
            (folder / phase).mkdir()
            for method in METHODS:
                rows = [{"id": str(i), "pilot_order": i + 1 if phase == "calibration" else 92 - i,
                         "generated_token_ids": [i, 128009],
                         "kv": {"prefill": {"logical_bytes": 1000, "unique_tensor_storage_bytes": 1000,
                                            "layers": [{"head_lengths": [2, 3]}]}}}
                        for i in range(10)]
                if phase == "main":
                    rows.reverse()
                    if mismatch and method == "headkv":
                        rows[0]["generated_token_ids"][0] = 99
                (folder / phase / f"{method}.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")

    def test_cross_phase_uses_id_not_pilot_order_or_row_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.cross_phase_fixture(folder)
            result = compare_overlapping_questions(folder)
            self.assertTrue(result["passed"])
            self.assertEqual(result["matching_comparisons"], 50)

    def test_cross_phase_mismatch_is_review_flag(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.cross_phase_fixture(folder, mismatch=True)
            result = compare_overlapping_questions(folder)
            self.assertFalse(result["passed"])
            self.assertEqual(result["matching_comparisons"], 49)
            self.assertEqual(result["review_flags"][0]["method"], "headkv")
            self.assertFalse(result["review_flags"][0]["token_ids_equal"])


if __name__ == "__main__":
    unittest.main()
