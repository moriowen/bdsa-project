"""Synthetic fixtures only; these tests never create or represent pilot predictions."""

import copy
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("score_pilot", ROOT / "score_pilot.py")
scorer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scorer)


class OfficialMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metric = staticmethod(scorer.load_official_metric(
            ROOT / "vendor/LongBench/LongBench/metrics.py"))

    def test_official_normalization_case_articles_punctuation_space(self):
        self.assertEqual(self.metric("  The CAT, and an Apple!\n", "cat and apple"), 1.0)

    def test_official_punctuation_deletes_instead_of_splitting(self):
        self.assertEqual(self.metric("New-York", "New York"), 0.0)

    def test_repeated_word_counts_are_not_sets(self):
        self.assertAlmostEqual(self.metric("alpha alpha beta", "alpha beta beta"), 2 / 3)

    def test_multifieldqa_keeps_all_output_lines(self):
        self.assertAlmostEqual(self.metric("Paris\nExtra", "Paris"), 2 / 3)

    def test_empty_after_normalization_is_zero_even_when_both_empty(self):
        self.assertEqual(self.metric("the", "an"), 0.0)
        self.assertEqual(self.metric("", "Paris"), 0.0)

    def test_best_reference_not_first_or_mean(self):
        self.assertEqual(scorer.reference_max_f1("dog", ["cat", "dog"], self.metric), 1.0)
        with self.assertRaises(ValueError):
            scorer.reference_max_f1("dog", [], self.metric)

    def test_modified_metric_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "metrics.py"
            file.write_bytes((ROOT / "vendor/LongBench/LongBench/metrics.py").read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                scorer.load_official_metric(file)


class CompletenessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metric = staticmethod(scorer.load_official_metric(
            ROOT / "vendor/LongBench/LongBench/metrics.py"))

    def setUp(self):
        self.provenance = {"protocol_sha256": "fixture-protocol", "model_revision": "fixture-model",
                           "factory_commit": "fixture-factory"}
        self.inputs = [{"id": f"fixture-{index}", "pilot_order": index,
                        "input_token_count": 100 + index, "input_token_ids_sha256": f"fixture-hash-{index}"}
                       for index in range(1, 11)]
        self.references = {item["id"]: ["Paris"] for item in self.inputs}
        self.records = [{**item, **self.provenance, "method": "FullKV", "run_kind": "initial",
                         "status": "ok", "prediction": "Paris", "generated_token_ids": [10, 128009], "error": None}
                        for item in self.inputs]

    def score(self, records=None, meta=None):
        return scorer.score_method("FullKV", self.inputs, self.references,
                                   self.records if records is None else records,
                                   self.metric, self.provenance, meta)

    def test_complete_mean_official_scale_and_rounding(self):
        for row in self.records:
            row["prediction"] = "Paris Extra"
        report = self.score()
        self.assertTrue(report["complete"])
        self.assertEqual(report["official_mean_f1_percent"], 66.67)
        self.assertEqual({row["human_label"] for row in report["questions"]}, {"pending"})

    def test_missing_is_not_scored_zero_or_excluded_from_mean(self):
        report = self.score(self.records[:-1])
        self.assertFalse(report["complete"])
        self.assertIsNone(report["official_mean_f1_percent"])
        self.assertEqual(report["state_counts"], {"scored": 9, "missing": 1})
        self.assertIsNone(report["questions"][-1]["qa_f1"])

    def test_execution_error_is_distinct_from_wrong_answer(self):
        self.records[-1].update(status="error", prediction=None, generated_token_ids=None,
                                error={"type": "OutOfMemoryError", "stage": "prefill", "message": "synthetic fixture"})
        report = self.score()
        self.assertEqual(report["questions"][-1]["state"], "execution_error")
        self.assertIsNone(report["questions"][-1]["qa_f1"])
        self.assertIsNone(report["official_mean_f1_percent"])

    def test_startup_failure_is_reported_for_all_unexecuted_questions(self):
        report = self.score([], {"status": "error", "error": {"stage": "load_model", "type": "fixture"}})
        self.assertEqual(report["state_counts"], {"startup_error": 10})
        self.assertIsNone(report["official_mean_f1_percent"])

    def test_empty_successful_generation_decodes_to_valid_zero(self):
        self.records[-1].update(prediction="", generated_token_ids=[128009])
        report = self.score()
        self.assertTrue(report["complete"])
        self.assertEqual(report["questions"][-1]["qa_f1"], 0)
        self.assertEqual(report["official_mean_f1_percent"], 90.0)

    def test_duplicate_question_is_rejected_not_last_write_wins(self):
        report = self.score(self.records + [copy.deepcopy(self.records[-1])])
        self.assertEqual(report["questions"][-1]["state"], "duplicate_result")
        self.assertFalse(report["complete"])

    def test_unexpected_question_prevents_complete_comparison(self):
        report = self.score(self.records + [{"id": "unselected-fixture"}])
        self.assertEqual(report["state_counts"], {"scored": 10})
        self.assertFalse(report["complete"])
        self.assertIsNone(report["official_mean_f1_percent"])

    def test_wrong_input_hash_or_protocol_never_gets_score(self):
        self.records[0]["input_token_ids_sha256"] = "different-input"
        self.records[1]["protocol_sha256"] = "different-protocol"
        report = self.score()
        self.assertEqual(report["state_counts"], {"invalid_result": 2, "scored": 8})
        self.assertIsNone(report["questions"][0]["qa_f1"])

    def test_truncated_json_line_prevents_silent_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in self.records) + '\n{"id":', encoding="utf-8")
            parsed = scorer.read_jsonl(path)
        report = self.score(parsed)
        self.assertFalse(report["complete"])
        self.assertEqual(report["file_validation_errors"][0]["issue"], "invalid_record_or_id")

    def test_repeats_compare_token_ids_not_only_decoded_text(self):
        initial = self.score()
        repeats = [dict(row, run_kind="repeat") for row in self.records
                   if row["pilot_order"] in scorer.REPEAT_ORDERS]
        repeats[-1]["generated_token_ids"] = [11, 128009]
        report = scorer.compare_repeats("FullKV", self.inputs, initial, repeats, self.provenance)
        self.assertTrue(report["complete"])
        self.assertFalse(report["passed"])
        self.assertEqual(report["state_counts"], {"matched": 2, "mismatched": 1})

    def test_absent_repeats_pending_not_success(self):
        report = scorer.compare_repeats("FullKV", self.inputs, self.score(), [], self.provenance)
        self.assertFalse(report["complete"])
        self.assertIsNone(report["passed"])
        self.assertEqual(report["state_counts"], {"pending": 3})

    def test_repeat_config_change_invalidates_comparison(self):
        repeats = [dict(row, run_kind="repeat") for row in self.records
                   if row["pilot_order"] in scorer.REPEAT_ORDERS]
        repeats[0]["protocol_sha256"] = "changed-fixture-protocol"
        report = scorer.compare_repeats("FullKV", self.inputs, self.score(), repeats, self.provenance)
        self.assertFalse(report["complete"])
        self.assertEqual(report["state_counts"], {"invalid_result": 1, "matched": 2})


class PreparationIntegrityTests(unittest.TestCase):
    def test_fixed_input_manifest_tamper_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            preparation = root / "preparation"
            preparation.mkdir()
            blob = b"fixture"
            (preparation / "fixture.json").write_bytes(blob + b"tamper")
            (preparation / "preparation_manifest.json").write_text(json.dumps({
                "payload_sha256": {"fixture.json": scorer.digest(blob)}
            }))
            with self.assertRaisesRegex(ValueError, "checksum"):
                scorer.load_fixed_inputs(root)


class NewMethodScopeTests(unittest.TestCase):
    """Exercise complete new-protocol output joins, not only method-name parsing."""

    def setUp(self):
        self.inputs = [{"id": f"ice-fixture-{index}", "pilot_order": index,
                        "input_token_count": 100 + index, "input_token_ids_sha256": f"ice-hash-{index}"}
                       for index in range(1, 11)]
        self.config = {"protocol_version": "pilot-3-ice-1",
                       "execution": {"method_order": list(scorer.ICE_METHODS), "device": "cuda"},
                       "model": {"revision": "fixture-model"},
                       "sources": {"factory_commit": "fixture-factory"}}

    def run_fixture(self, omit_method=None, extra_legacy_file=False, bad_snapshot=False,
                    failed_meta=False, omit_repeats=False):
        config_blob = json.dumps(self.config).encode("utf-8")
        references = {item["id"]: ["Paris"] for item in self.inputs}
        with tempfile.TemporaryDirectory(prefix="synthetic-new-method-scorer-") as directory:
            results = Path(directory)
            for method in self.config["execution"]["method_order"]:
                if method == omit_method:
                    continue
                (results / f"{method}.protocol.json").write_bytes(config_blob)
                rows = [{**item, "protocol_sha256": scorer.digest(config_blob),
                         "model_revision": "fixture-model", "factory_commit": "fixture-factory",
                         "method": method, "run_kind": "initial", "status": "ok",
                         "prediction": "Paris", "generated_token_ids": [10, 128009]}
                        for item in self.inputs]
                (results / f"{method}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
                if not omit_repeats:
                    repeats = [dict(row, run_kind="repeat") for row in rows
                               if row["pilot_order"] in scorer.REPEAT_ORDERS]
                    (results / f"{method}.repeat.protocol.json").write_bytes(config_blob)
                    (results / f"{method}.repeat.jsonl").write_text("".join(json.dumps(row) + "\n" for row in repeats))
            if extra_legacy_file:
                (results / "h2o.jsonl").write_text("")
            if bad_snapshot:
                (results / "headkv.repeat.protocol.json").write_bytes(config_blob + b"\n")
            if failed_meta:
                (results / "headkv.meta.json").write_text(json.dumps({"status": "error", "error": {"stage": "finalize"}}))
            with patch.object(scorer, "load_fixed_inputs", return_value=(self.inputs, references, {})):
                with redirect_stdout(io.StringIO()):
                    code = scorer.main(["--results-dir", str(results), "--root", str(ROOT)])
            report = json.loads((results / "scoring/comparison.json").read_text())
        return code, report

    def test_all_new_methods_and_repeats_are_scored_from_snapshot(self):
        # Config order is retained in comparisons and does not select a different baseline.
        self.config["execution"]["method_order"] = ["headkv", "FullKV", "adakv", "pyramidkv", "snapkv"]
        code, report = self.run_fixture()
        self.assertEqual(code, 0)
        self.assertEqual(report["method_order"], self.config["execution"]["method_order"])
        self.assertTrue(report["full_pilot_complete"])
        self.assertTrue(report["pilot_execution_checks_passed"])
        self.assertFalse(report["main_evaluation_gate"]["ready"])
        self.assertEqual(len(report["questions"]), 10)
        for question in report["questions"]:
            self.assertEqual(set(question["methods"]), set(scorer.ICE_METHODS))
            self.assertEqual(set(question["qa_f1_difference_from_fullkv"]), set(scorer.ICE_METHODS) - {"FullKV"})
            self.assertTrue(all(row["human_label"] == "pending" for row in question["methods"].values()))
        for method in scorer.ICE_METHODS:
            self.assertEqual(report["method_summaries"][method]["official_mean_f1_percent"], 100.0)
            self.assertEqual(report["repeatability"][method]["state_counts"], {"matched": 3})

    def test_missing_new_method_cannot_be_omitted_to_claim_completion(self):
        code, report = self.run_fixture(omit_method="headkv")
        self.assertEqual(code, 2)
        self.assertFalse(report["full_pilot_complete"])
        self.assertIn("all_five_initial_methods_not_complete", report["main_evaluation_gate"]["blocking_reasons"])
        self.assertEqual(report["method_summaries"]["headkv"]["state_counts"], {"missing": 10})
        self.assertIsNone(report["method_summaries"]["headkv"]["official_mean_f1_percent"])

    def test_legacy_outputs_cannot_mix_into_new_protocol_directory(self):
        code, report = self.run_fixture(extra_legacy_file=True)
        self.assertEqual(code, 2)
        self.assertFalse(report["full_pilot_complete"])
        self.assertIn({"file": "h2o.jsonl", "issue": "method_outside_protocol_scope"}, report["provenance_errors"])

    def test_new_method_repeat_snapshot_mismatch_invalidates_completion(self):
        code, report = self.run_fixture(bad_snapshot=True)
        self.assertEqual(code, 2)
        self.assertFalse(report["full_pilot_complete"])
        self.assertIn({"file": "headkv.repeat.protocol.json", "issue": "protocol_snapshot_mismatch"}, report["provenance_errors"])

    def test_failed_metadata_is_not_hidden_by_complete_prediction_rows(self):
        code, report = self.run_fixture(failed_meta=True)
        self.assertEqual(code, 2)
        self.assertFalse(report["initial_scoring_complete"])
        self.assertIsNone(report["method_summaries"]["headkv"]["official_mean_f1_percent"])

    def test_initial_only_does_not_pass_required_repeat_checks(self):
        code, report = self.run_fixture(omit_repeats=True)
        self.assertEqual(code, 2)
        self.assertTrue(report["initial_scoring_complete"])
        self.assertFalse(report["pilot_execution_checks_passed"])
        self.assertFalse(report["full_pilot_complete"])

    def test_method_scope_rejects_duplicates_unsafe_mixed_or_wrong_version(self):
        invalid_orders = [list(scorer.ICE_METHODS[:-1]),
                          ["FullKV", "snapkv", "pyramidkv", "adakv", "adakv"],
                          ["FullKV", "snapkv", "pyramidkv", "adakv", "../headkv"],
                          ["FullKV", "snapkv", "pyramidkv", "adakv", "h2o"],
                          list(scorer.LEGACY_METHODS),
                          "FullKV,snapkv,pyramidkv,adakv,headkv"]
        for order in invalid_orders:
            with self.subTest(order=order):
                config = copy.deepcopy(self.config)
                config["execution"]["method_order"] = order
                with self.assertRaises(ValueError):
                    scorer.scoring_profile(config, self.inputs)
        for version in ("pilot-1", "pilot-unknown"):
            config = copy.deepcopy(self.config)
            config["protocol_version"] = version
            with self.assertRaises(ValueError):
                scorer.scoring_profile(config, self.inputs)


class LauncherTests(unittest.TestCase):
    """Mock every process/preflight; these tests never import ML libraries or infer."""

    @classmethod
    def setUpClass(cls):
        with patch.object(sys, "path", [str(ROOT), *sys.path]):
            spec = importlib.util.spec_from_file_location("launch_pilot_test_subject", ROOT / "launch_pilot.py")
            cls.launcher = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.launcher)

    def launch_fixture(self, failure=None, startup=False, score_code=0, cpu=False):
        methods = scorer.LEGACY_METHODS if cpu else scorer.ICE_METHODS
        config = {"protocol_version": "pilot-1-cpu-smoke-1" if cpu else "pilot-3-ice-1",
                  "execution": {"method_order": list(methods), "device": "cpu" if cpu else "cuda"}}
        calls = []
        with tempfile.TemporaryDirectory(prefix="synthetic-launcher-") as directory:
            root = Path(directory)
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            output = root / "results"

            def fake_run(command, **kwargs):
                if Path(command[1]).name == "score_pilot.py":
                    self.assertIn("--config", command)
                    self.assertEqual(command[command.index("--config") + 1], str(config_path.resolve()))
                    return SimpleNamespace(returncode=score_code)
                self.assertEqual(Path(command[1]).name, "run_pilot.py")
                method = command[command.index("--method") + 1]
                repeat = "--repeat" in command
                if repeat:
                    self.assertEqual(command[command.index("--repeat") + 1], "1,5,10")
                calls.append((method, repeat))
                code = 7 if failure == (method, repeat) else 0
                if code and not repeat:
                    (output / f"{method}.meta.json").write_text(json.dumps({"inference_started": not startup}))
                return SimpleNamespace(returncode=code)

            with patch.object(self.launcher, "validate_artifacts", return_value=(config, {}, [])), \
                 patch.object(self.launcher, "runtime_preflight"), \
                 patch.object(self.launcher, "validate_weights"), \
                 patch.object(self.launcher.subprocess, "run", side_effect=fake_run), \
                 redirect_stdout(io.StringIO()):
                code = self.launcher.main(["--model-path", str(root / "not-a-model"),
                                           "--config", str(config_path), "--output-dir", str(output)])
            summary = json.loads((output / "launcher_summary.json").read_text())
        return code, calls, summary

    def test_launches_new_five_methods_then_representative_repeats(self):
        code, calls, summary = self.launch_fixture()
        self.assertEqual(code, 0)
        self.assertEqual(calls, [(method, repeat) for repeat in (False, True) for method in scorer.ICE_METHODS])
        self.assertTrue(summary["all_initial_methods_succeeded"])
        self.assertFalse(summary["main_evaluation_authorized"])

    def test_initial_failure_is_not_hidden_by_scorer_success(self):
        code, calls, summary = self.launch_fixture(failure=("adakv", False))
        self.assertEqual(code, 2)
        self.assertIn(("headkv", False), calls)
        self.assertNotIn(("adakv", True), calls)
        self.assertFalse(summary["all_initial_methods_succeeded"])

    def test_startup_failure_stops_remaining_methods_and_returns_failure(self):
        code, calls, summary = self.launch_fixture(failure=("FullKV", False), startup=True)
        self.assertEqual(code, 2)
        self.assertEqual(calls, [("FullKV", False)])
        self.assertFalse(summary["child_processes_succeeded"])

    def test_repeat_process_failure_is_not_hidden_by_scorer_success(self):
        code, calls, summary = self.launch_fixture(failure=("headkv", True))
        self.assertEqual(code, 2)
        self.assertTrue(summary["all_initial_methods_succeeded"])
        self.assertFalse(summary["child_processes_succeeded"])

    def test_repeat_mismatch_scorer_status_is_propagated(self):
        code, _, _ = self.launch_fixture(score_code=3)
        self.assertEqual(code, 3)

    def test_legacy_cpu_profile_never_launches_repeats(self):
        code, calls, summary = self.launch_fixture(cpu=True)
        self.assertEqual(code, 0)
        self.assertEqual(calls, [(method, False) for method in scorer.LEGACY_METHODS])
        self.assertFalse(summary["repeatability_requested"])


class CpuSmokeScopeTests(unittest.TestCase):
    """One-question synthetic fixtures must never imply ten-question completion."""

    def setUp(self):
        self.inputs = [{"id": f"cpu-fixture-{index}", "pilot_order": index,
                        "input_token_count": 100 + index, "input_token_ids_sha256": f"cpu-hash-{index}"}
                       for index in range(1, 11)]
        self.config = {"protocol_version": "pilot-1-cpu-smoke-1",
                       "execution": {"method_order": list(scorer.METHODS), "device": "cpu",
                                     "pilot_orders": [1], "run_kind": "cpu_smoke"},
                       "model": {"revision": "fixture-model"},
                       "sources": {"factory_commit": "fixture-factory"}}

    def test_profile_only_selects_frozen_shortest_and_skips_repeats(self):
        profile = scorer.scoring_profile(self.config, self.inputs)
        self.assertEqual([item["pilot_order"] for item in profile["inputs"]], [1])
        self.assertFalse(profile["is_full_pilot"])
        self.assertFalse(profile["repeats_requested"])
        self.assertEqual(profile["run_kind"], "cpu_smoke")

    def test_partial_or_ambiguous_protocol_cannot_change_scope(self):
        for field, replacement in (("device", "cuda"), ("pilot_orders", [1, 2]), ("run_kind", "initial")):
            with self.subTest(field=field):
                config = copy.deepcopy(self.config)
                config["execution"][field] = replacement
                with self.assertRaises(ValueError):
                    scorer.scoring_profile(config, self.inputs)
        full = copy.deepcopy(self.config)
        full["protocol_version"] = "pilot-1"
        with self.assertRaises(ValueError):
            scorer.scoring_profile(full, self.inputs)
        with self.assertRaises(ValueError):
            scorer.scoring_profile(self.config, self.inputs[:1])

    def test_smoke_records_do_not_qualify_as_full_pilot_initial_records(self):
        metric = scorer.load_official_metric(ROOT / "vendor/LongBench/LongBench/metrics.py")
        provenance = {"protocol_sha256": "fixture", "model_revision": "fixture-model",
                      "factory_commit": "fixture-factory"}
        row = {**self.inputs[0], **provenance, "method": "FullKV", "run_kind": "cpu_smoke",
               "status": "ok", "prediction": "Paris", "generated_token_ids": [10, 128009]}
        references = {item["id"]: ["Paris"] for item in self.inputs}
        report = scorer.score_method("FullKV", self.inputs, references, [row], metric, provenance)
        self.assertFalse(report["complete"])
        self.assertEqual(report["state_counts"], {"invalid_result": 1, "missing": 9})
        self.assertIsNone(report["official_mean_f1_percent"])

    def test_complete_smoke_cli_reports_one_question_without_full_pilot_or_repeat_claim(self):
        config_blob = json.dumps(self.config).encode("utf-8")
        references = {item["id"]: ["Paris"] for item in self.inputs}
        with tempfile.TemporaryDirectory(prefix="synthetic-scorer-test-") as directory:
            results = Path(directory)
            for method in scorer.METHODS:
                (results / f"{method}.protocol.json").write_bytes(config_blob)
                row = {**self.inputs[0], "protocol_sha256": scorer.digest(config_blob),
                       "model_revision": "fixture-model", "factory_commit": "fixture-factory",
                       "method": method, "run_kind": "cpu_smoke", "status": "ok",
                       "prediction": "Paris", "generated_token_ids": [10, 128009]}
                (results / f"{method}.jsonl").write_text(json.dumps(row) + "\n")
            with patch.object(scorer, "load_fixed_inputs", return_value=(self.inputs, references, {})):
                with redirect_stdout(io.StringIO()):
                    exit_code = scorer.main(["--results-dir", str(results), "--root", str(ROOT)])
            report = json.loads((results / "scoring/comparison.json").read_text())
        self.assertEqual(exit_code, 0)
        self.assertEqual(report["comparison_scope"], "cpu_smoke_one_question_not_full_pilot")
        self.assertTrue(report["requested_scope_scoring_complete"])
        self.assertFalse(report["initial_scoring_complete"])
        self.assertFalse(report["full_pilot_complete"])
        self.assertEqual(report["expected_questions_per_method"], 1)
        self.assertEqual(report["frozen_full_pilot_question_count"], 10)
        self.assertEqual(report["repeatability_status"], "not_requested")
        self.assertIsNone(report["repeatability_passed"])
        self.assertEqual(len(report["questions"]), 1)
        for method in scorer.METHODS:
            self.assertEqual(report["method_summaries"][method]["official_mean_f1_percent"], 100.0)
            self.assertEqual(report["repeatability"][method]["status"], "not_requested")
            self.assertEqual(report["questions"][0]["methods"][method]["human_label"], "pending")


if __name__ == "__main__":
    unittest.main()
