"""Synthetic fixtures only: no tokenizer/model/GPU execution and no experiment outputs."""
import copy
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import prepare_main_inputs as prep
import score_experiment as scorer
import score_pilot as legacy


def configuration(main=False):
    config = json.loads((ROOT / "ice/pilot_config.json").read_text())
    config["protocol_version"] = "main-3-ice-1" if main else "calibration-3-ice-1"
    for method, capacity in scorer.CAPACITIES.items():
        config["methods"][method]["max_capacity_prompt"] = capacity
    config["compression_common"].update(prefill_kv_target_bytes=16777216, prefill_kv_relative_tolerance=0.005)
    return config


class MainInputValidationTests(unittest.TestCase):
    def rows(self):
        rows, metadata = [], {}
        for i in range(92):
            tokens = [128000, i + 1]
            row = {"id": str(i), "status": "eligible", "pilot_order": i+1, "evaluation_order": i+1,
                   "eligible_zero_based_rank": i, "input_ids": tokens, "attention_mask": [1, 1],
                   "input_token_count": 2, "input_token_ids_sha256": prep.digest(json.dumps(tokens, separators=(",", ":")).encode())}
            rows.append(row)
            metadata[str(i)] = copy.deepcopy(row)
        return rows, [str(i) for i in range(92)], metadata

    def test_92_exact_frozen_hashes_pass(self):
        prep.validate_rows(*self.rows())

    def test_changed_token_not_silently_refrozen(self):
        rows, ids, metadata = self.rows()
        rows[0]["input_ids"][1] = 999
        with self.assertRaisesRegex(ValueError, "hash"):
            prep.validate_rows(rows, ids, metadata)

    def test_selected_id_replacement_or_reordering_fails(self):
        rows, ids, metadata = self.rows()
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaisesRegex(ValueError, "IDs/order"):
            prep.validate_rows(rows, ids, metadata)

    def test_dropped_question_fails(self):
        rows, ids, metadata = self.rows()
        with self.assertRaisesRegex(ValueError, "IDs/order"):
            prep.validate_rows(rows[:-1], ids, metadata)


class MeasurementGateTests(unittest.TestCase):
    def setUp(self):
        self.config = configuration()
        self.row = json.loads((ROOT / "runs/ice_6747418/pilot/snapkv.jsonl").read_text().splitlines()[0])

    def test_real_snap_measurements_match_target(self):
        self.assertEqual(scorer.measurement_issues(self.row, "snapkv", self.config), [])

    def test_same_nominal_old_pyramid_exceeds_budget(self):
        row = json.loads((ROOT / "runs/ice_6747418/pilot/pyramidkv.jsonl").read_text().splitlines()[0])
        self.assertIn("prefill_capacity_outside_tolerance", scorer.measurement_issues(row, "pyramidkv", self.config))

    def test_bad_termination_and_wrong_decode_growth_rejected(self):
        self.row["termination_reason"] = "length_limit"
        self.row["actual_decode_forward_count"] += 1
        issues = scorer.measurement_issues(self.row, "snapkv", self.config)
        self.assertIn("termination_mismatch", issues)
        self.assertIn("decode_growth_mismatch", issues)

    def test_omitted_measurements_rejected(self):
        del self.row["kv"]
        self.assertIn("missing_or_malformed_measurements", scorer.measurement_issues(self.row, "snapkv", self.config))

    def test_fullkv_is_exempt_from_compressed_budget(self):
        row = json.loads((ROOT / "runs/ice_6747418/pilot/FullKV.jsonl").read_text().splitlines()[0])
        self.assertEqual(scorer.measurement_issues(row, "FullKV", self.config), [])


class ExperimentScopeTests(unittest.TestCase):
    def test_scopes_do_not_silently_change_question_count(self):
        self.assertEqual(scorer.profile(configuration())["count"], 10)
        self.assertEqual(scorer.profile(configuration(True))["count"], 92)
        bad = configuration()
        bad["protocol_version"] = "pilot-3-ice-1"
        with self.assertRaisesRegex(ValueError, "scope"):
            scorer.profile(bad)

    def test_old_common_128_not_accepted_as_matched_budget(self):
        bad = configuration()
        bad["methods"]["pyramidkv"]["max_capacity_prompt"] = 128
        with self.assertRaisesRegex(ValueError, "capacity"):
            scorer.profile(bad)

    def test_main_missing_or_error_never_becomes_zero_f1(self):
        expected = [{"id": "fixture", "pilot_order": 1, "input_token_count": 100, "input_token_ids_sha256": "fixed"}]
        provenance = {"protocol_sha256": "protocol", "model_revision": "model", "factory_commit": "factory"}
        good = {**expected[0], **provenance, "method": "FullKV", "run_kind": "main", "status": "ok", "prediction": "cat", "generated_token_ids": [1, 128009]}
        metric = legacy.load_official_metric(ROOT / "vendor/LongBench/LongBench/metrics.py")
        score = lambda rows: legacy.score_method("FullKV", expected, {"fixture": ["cat"]}, rows, metric, provenance, run_kind="main")
        self.assertEqual(score([good])["official_mean_f1_percent"], 100)
        self.assertIsNone(score([])["official_mean_f1_percent"])
        self.assertIsNone(score([dict(good, status="error", error={"type":"fixture"})])["official_mean_f1_percent"])
        self.assertIsNone(score([dict(good, input_token_ids_sha256="wrong")])["official_mean_f1_percent"])

    def test_repeat_mismatch_fails(self):
        expected = [{"id":str(i), "pilot_order":i,"input_token_count":1,"input_token_ids_sha256":"h"} for i in (1,5,10)]
        provenance = {"protocol_sha256":"p","model_revision":"m","factory_commit":"f"}
        records = [{**r,**provenance,"method":"snapkv","run_kind":"repeat","status":"ok","prediction":"cat","generated_token_ids":[1,128009]} for r in expected]
        initial = {"questions":[{"id":r["id"],"state":"scored","generated_token_ids":[1,128009]} for r in expected]}
        records[0]["generated_token_ids"]=[2,128009]
        result=legacy.compare_repeats("snapkv",expected,initial,records,provenance)
        self.assertTrue(result["complete"])
        self.assertFalse(result["passed"])

    def test_scoring_reuse_checks_inputs_and_output_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)
            (p/"summary.txt").write_text("fixture")
            (p/"scoring_receipt.json").write_text(json.dumps({"input_fingerprint":"fixed","returncode":0,"output_sha256":{"summary.txt":scorer.digest(b"fixture")}}))
            self.assertEqual(scorer.reuse_scoring(p,"fixed"),0)
            with self.assertRaisesRegex(ValueError,"different"):
                scorer.reuse_scoring(p,"changed")
            (p/"summary.txt").write_text("edited")
            with self.assertRaisesRegex(ValueError,"changed"):
                scorer.reuse_scoring(p,"fixed")


class CompleteReportTests(unittest.TestCase):
    def fixture(self, folder):
        """Build a clearly temporary synthetic calibrated comparison from saved row shapes."""
        config=configuration()
        config_path=folder/"synthetic_config.json"
        config_path.write_text(json.dumps(config))
        checksum=scorer.digest(config_path.read_bytes())
        results=folder/"synthetic_results"
        results.mkdir()
        source=ROOT/"runs/ice_6747418/pilot"
        base_meta=json.loads((source/"FullKV.meta.json").read_text())
        for method in scorer.METHODS:
            source_method="FullKV" if method=="FullKV" else "snapkv"
            rows=list(map(json.loads,(source/f"{source_method}.jsonl").read_text().splitlines()))
            for kind,suffix in [("initial",""),("repeat",".repeat")]:
                chosen=copy.deepcopy(rows if kind=="initial" else [r for r in rows if r["pilot_order"] in (1,5,10)])
                for row in chosen:
                    row.update(method=method,run_kind=kind,protocol_sha256=checksum)
                stem=results/f"{method}{suffix}"
                Path(str(stem)+".jsonl").write_text("".join(json.dumps(r)+"\n" for r in chosen))
                Path(str(stem)+".protocol.json").write_bytes(config_path.read_bytes())
                meta=copy.deepcopy(base_meta)
                meta.update(method=method,run_kind=kind,status="ok",completed_count=len(chosen),requested_ids=[r["id"] for r in chosen],
                            runner_sha256=scorer.digest((ROOT/"run_pilot.py").read_bytes()),protocol={"sha256":checksum,"config":config},
                            effective_method_parameters=config["methods"][method])
                Path(str(stem)+".meta.json").write_text(json.dumps(meta))
        return config_path,results

    def test_complete_calibration_report_and_exact_reuse(self):
        with tempfile.TemporaryDirectory() as temp:
            config,results=self.fixture(Path(temp))
            with redirect_stdout(io.StringIO()):
                code=scorer.score(ROOT,config,results,results/"scoring")
                again=scorer.score(ROOT,config,results,results/"scoring")
            self.assertEqual((code,again),(0,0))
            report=json.loads((results/"scoring/comparison.json").read_text())
            self.assertTrue(report["execution_checks_passed"])
            self.assertTrue(report["repeatability_passed"])
            self.assertEqual(report["expected_questions_per_method"],10)
            self.assertEqual(len(json.loads((results/"scoring/review_cases.json").read_text())["cases"]),10)

    def test_missing_metadata_blocks_even_with_complete_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            config,results=self.fixture(Path(temp))
            (results/"FullKV.meta.json").unlink()
            with redirect_stdout(io.StringIO()):
                code=scorer.score(ROOT,config,results,results/"scoring")
            self.assertEqual(code,2)
            report=json.loads((results/"scoring/comparison.json").read_text())
            self.assertFalse(report["execution_checks_passed"])
            self.assertTrue(any(e["issue"]=="missing_metadata" for e in report["validation_errors"]))

    def test_resume_physical_gpu_ordinal_change_is_allowed(self):
        with tempfile.TemporaryDirectory() as temp:
            config,results=self.fixture(Path(temp))
            for name in ["snapkv.meta.json","headkv.repeat.meta.json"]:
                path=results/name
                meta=json.loads(path.read_text())
                meta["runtime"]["cuda_visible_devices"]="3"
                path.write_text(json.dumps(meta))
            with redirect_stdout(io.StringIO()):
                code=scorer.score(ROOT,config,results,results/"scoring")
            self.assertEqual(code,0)

    def test_resume_real_runtime_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            config,results=self.fixture(Path(temp))
            path=results/"headkv.repeat.meta.json"
            meta=json.loads(path.read_text())
            meta["runtime"]["driver"]="different-driver"
            path.write_text(json.dumps(meta))
            with redirect_stdout(io.StringIO()):
                code=scorer.score(ROOT,config,results,results/"scoring")
            self.assertEqual(code,2)
            report=json.loads((results/"scoring/comparison.json").read_text())
            self.assertTrue(any(e["issue"]=="common_runtime_model_generation_or_weights_mismatch" for e in report["validation_errors"]))


if __name__ == "__main__":
    unittest.main()
