"""Offline tests of the complete phase gate, using tiny synthetic tensor layouts."""
import gzip
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audit_trace_experiment import METHODS, REQUIRED_SOURCES, audit_traces
from prepare_main_inputs import frozen_sources, load_main_inputs
from run_pilot import file_sha256, token_hash, trace_identity, trace_relative_path


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def read_json(path):
    return json.loads(path.read_text())


class TraceAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "project"
        self.run = self.root / "runs/new"
        self.root.mkdir()
        self.run.mkdir(parents=True)
        self.ids = ["q%03d" % i for i in range(92)]
        self.tokens = [1, 2, 3, 4, 5, 6]
        metadata = [{"id": "q%03d" % i, "status": "eligible" if i < 92 else "excluded",
                     "input_token_count": 6 if i < 92 else 9000,
                     "input_token_ids_sha256": token_hash(self.tokens)} for i in range(150)]
        data = [{"_id": row["id"], "context": "ABC", "input": "DEF", "answers": ["reference"]} for row in metadata]
        write_rows(self.root / "data/multifieldqa_en.jsonl", data)
        write_rows(self.root / "preparation/input_manifest.jsonl", metadata)
        write_json(self.root / "preparation/eligible_ids.json", {"ids": self.ids})
        self.pilot = [{**row, "pilot_order": i + 1, "input_ids": self.tokens, "attention_mask": [1] * 6}
                      for i, row in enumerate(metadata[:10])]
        write_rows(self.root / "preparation/pilot_inputs.jsonl", self.pilot)
        write_json(self.root / "preparation/pilot_ids.json", {"ids": self.ids[:10]})
        write_json(self.root / "model_metadata/tokenizer_config.json", {"pinned": True})
        write_json(self.root / "vendor/LongBench/LongBench/config/dataset2prompt.json", {"multifieldqa_en": "{context}{input}"})
        import hashlib
        prep = {"payload_sha256": {name: file_sha256(self.root / "preparation" / name) for name in
                                   ("input_manifest.jsonl", "eligible_ids.json", "pilot_inputs.jsonl", "pilot_ids.json")},
                "dataset_sha256": file_sha256(self.root / "data/multifieldqa_en.jsonl"),
                "model_metadata_file_sha256": {"tokenizer_config.json": file_sha256(self.root / "model_metadata/tokenizer_config.json")},
                "prompt_file_sha256": file_sha256(self.root / "vendor/LongBench/LongBench/config/dataset2prompt.json"),
                "prompt_template_sha256": hashlib.sha256(b"{context}{input}").hexdigest(), "model_revision": "model"}
        write_json(self.root / "preparation/preparation_manifest.json", prep)
        _, _, _, _, _, provenance = frozen_sources(self.root)
        self.main = [{**row, "pilot_order": i + 1, "evaluation_order": i + 1, "eligible_zero_based_rank": i,
                      "input_ids": self.tokens, "attention_mask": [1] * 6} for i, row in enumerate(metadata[:92])]
        write_rows(self.root / "preparation_main/main_inputs.jsonl", self.main)
        write_json(self.root / "preparation_main/main_preparation_manifest.json",
                   {"stage": "main_inputs_frozen_no_inference", "count": 92, **provenance,
                    "model_revision": "model", "dataset_sha256": prep["dataset_sha256"], "ordered_ids": self.ids,
                    "payload_sha256": {"main_inputs.jsonl": file_sha256(self.root / "preparation_main/main_inputs.jsonl")}})
        for name in ("run_pilot.py", "kv_trace.py", "prepare_trace_inputs.py", "audit_trace_experiment.py"):
            (self.root / name).write_text("# frozen synthetic fixture\n")
        self.configs = {}
        for phase in ("calibration", "main"):
            config = {"protocol_version": phase + "-3-ice-1", "diagnostics": {"retained_positions": True},
                      "execution": {"method_order": list(METHODS)}, "generation": {"max_new_tokens": 2, "eos_token_id": [9]},
                      "model": {"revision": "model"}, "sources": {"factory_commit": "factory"}}
            write_json(self.root / "ice" / (phase + "_config.json"), config)
            self.configs[phase] = config
        hashes = {name: file_sha256(self.root / name) for name in REQUIRED_SOURCES}
        write_json(self.run / "source_hashes.json", hashes)
        for name in hashes:
            target = self.run / "sources" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.root / name, target)
        self.make_maps()
        self.make_phase("calibration")

    def tearDown(self):
        self.temp.cleanup()

    def make_maps(self):
        _, _, provenance = load_main_inputs(self.root)
        files = {}
        for row in self.main:
            mapping = {"schema_version": 1, "question_id": row["id"], "evaluation_order": row["evaluation_order"],
                       "input_token_ids_sha256": row["input_token_ids_sha256"], "input_token_count": 6,
                       "context": "ABC", "question": "DEF", "formatted_prompt": "[ABCDEF]",
                       "formatted_source_spans": [{"field": "context", "start": 1, "end": 4},
                                                  {"field": "input", "start": 4, "end": 7}],
                       "tokens": [{"position": i, "token_id": token, "token_piece": chr(65 + i),
                                   "formatted_char_span": [i + 1, i + 2], "text": chr(65 + i),
                                   "source_spans": [{"field": "context" if i < 3 else "input",
                                                     "char_span": [i % 3, i % 3 + 1]}]}
                                  for i, token in enumerate(self.tokens)]}
            path = self.run / "input_maps" / (row["id"] + ".json.gz")
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(gzip.compress(json.dumps(mapping).encode(), mtime=0))
            files[path.name] = {"question_id": row["id"], "input_token_ids_sha256": row["input_token_ids_sha256"],
                                "sha256": file_sha256(path), "bytes": path.stat().st_size}
        write_json(self.run / "input_maps/manifest.json", {"schema_version": 1, "status": "passed", "question_count": 92,
                   "ordered_ids": self.ids, "sources": provenance, "tokenizer_versions": {"transformers": "4.44.2", "tokenizers": "0.19.1"},
                   "script_sha256": file_sha256(self.root / "prepare_trace_inputs.py"), "files": files})

    def make_trace(self, exp, method, phase, stem):
        identity = trace_identity(exp, method, self.configs[phase], stem)
        heads = [{"kv_head": h, "prefill_capacity": 6, "retained_prompt_range": [0, 6]} if method == "FullKV" else
                 {"kv_head": h, "prefill_capacity": 4, "historical_positions": [0, 2], "recent_positions": [4, 5],
                  "retained_prompt_positions": [0, 2, 4, 5], "candidate_scores": [1, 2, 3, 4], "selected_historical_scores": [1, 3]}
                 for h in range(2)]
        layer = {"layer_index": 0, "heads": heads}
        if method != "FullKV":
            allocation = {"historical_capacity": 2}
            if method == "adakv":
                allocation = {"winning_head_ids_before_floor": [0, 0, 1, 1], "base_historical_capacity": 2,
                              "counts_before_floor": [2, 2], "floor_ratio": 0.0, "floor_capacity": 0,
                              "counts_after_floor_and_round": [2, 2], "normalize": False, "normalization_ratio_per_head": None}
            elif method == "headkv":
                allocation = {"query_head_capacity_row": [2] * 4, "head_capacity_row_after_gqa_mean_and_round": [2, 2]}
            layer.update(actual_kv_gather_verified=True, candidate_position_range=[0, 4], allocation=allocation)
        payload = {"schema_version": 1, "status": "passed", "method": method, "identity": identity, "input_length": 6,
                   "input_token_count": 6, "generated_token_ids": [8, 9], "decode_appended_positions": [
                       {"position": 6, "generated_token_index": 0, "token_id": 8}],
                   "decode_eviction": False, "prefill_selection_reused_during_decode": True,
                   "last_generated_token_has_no_cached_kv": True, "cache_length_validation": "passed",
                   "layer_count": 1, "stored_head_count": 2, "query_head_count": 4,
                   "window_size": 0 if method == "FullKV" else 2, "layers": [layer],
                   "retained_prompt_positions": sum(head["prefill_capacity"] for head in heads)}
        relative = trace_relative_path(method, stem, exp["id"])
        path = self.run / phase / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))
        metadata = {key: payload[key] for key in ("schema_version", "status", "layer_count", "stored_head_count", "retained_prompt_positions")}
        metadata.update(path=relative.as_posix(), sha256=file_sha256(path), bytes=path.stat().st_size, identity=identity,
                        trace_code_sha256=file_sha256(self.root / "kv_trace.py"), decode_appended_positions_per_head=1)
        cache = {"layers": [{"layer_index": 0, "head_lengths": [head["prefill_capacity"] for head in heads]}],
                 "logical_bytes": 48 if method == "FullKV" else 32, "unique_tensor_storage_bytes": 48 if method == "FullKV" else 32}
        return metadata, cache

    def make_phase(self, phase):
        for method in METHODS:
            for repeat in ((False, True) if phase == "calibration" else (False,)):
                stem = method + (".repeat" if repeat else "")
                inputs = self.main if phase == "main" else self.pilot
                if repeat:
                    inputs = [inputs[i] for i in (0, 4, 9)]
                protocol = self.root / "ice" / (phase + "_config.json")
                kind = "repeat" if repeat else ("main" if phase == "main" else "initial")
                rows = []
                for exp in inputs:
                    trace, cache = self.make_trace(exp, method, phase, stem)
                    rows.append({**{key: exp[key] for key in ("id", "pilot_order", "input_token_count", "input_token_ids_sha256")},
                                 **({"evaluation_order": exp["evaluation_order"]} if phase == "main" else {}),
                                 "method": method, "run_kind": kind, "status": "ok", "error": None, "cache_shape_check": "passed",
                                 "prediction": "PRIVATE_OLD_ANSWER", "generated_token_ids": [8, 9], "generated_token_count": 2,
                                 "termination_token_id": 9, "termination_reason": "eos",
                                 "forward_count": 2, "actual_decode_forward_count": 1, "protocol_sha256": file_sha256(protocol),
                                 "model_revision": "model", "factory_commit": "factory", "kv": {"prefill": cache},
                                 "retained_position_trace": trace})
                folder = self.run / phase
                write_rows(folder / (stem + ".jsonl"), rows)
                shutil.copyfile(protocol, folder / (stem + ".protocol.json"))
                write_json(folder / (stem + ".meta.json"), {"status": "ok", "completed_count": len(rows), "error_count": 0,
                           "error": None, "runner_sha256": file_sha256(self.root / "run_pilot.py"), "trace_code_sha256": file_sha256(self.root / "kv_trace.py"),
                           "result_sha256": file_sha256(folder / (stem + ".jsonl")), "requested_ids": [row["id"] for row in inputs],
                           "protocol": {"config": self.configs[phase], "sha256": file_sha256(protocol)}, "method": method, "run_kind": kind,
                           "actual_model_config": {"num_hidden_layers": 1, "num_key_value_heads": 2, "num_attention_heads": 4}})

    def rewrite_records(self, stem, mutate):
        path = self.run / "calibration" / (stem + ".jsonl")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        mutate(rows)
        write_rows(path, rows)
        meta_path = self.run / "calibration" / (stem + ".meta.json")
        meta = read_json(meta_path)
        meta["result_sha256"] = file_sha256(path)
        write_json(meta_path, meta)

    def rewrite_map(self, mutate):
        path = self.run / "input_maps/q000.json.gz"
        payload = json.loads(gzip.decompress(path.read_bytes()))
        mutate(payload)
        path.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))
        manifest_path = self.run / "input_maps/manifest.json"
        manifest = read_json(manifest_path)
        manifest["files"][path.name].update(sha256=file_sha256(path), bytes=path.stat().st_size)
        write_json(manifest_path, manifest)

    def test_calibration_gate_checks_65_traces_and_all_92_maps(self):
        report = audit_traces(self.root, self.run, phases=("calibration",))
        self.assertEqual(report["trace_count"], 65)
        self.assertEqual(report["input_maps"]["question_count"], 92)
        self.assertEqual(report["phases"]["calibration"]["repeat_answers"], 15)
        self.assertNotIn("PRIVATE_OLD_ANSWER", json.dumps(report))

    def test_full_gate_and_baseline_cover_all_525_without_answers(self):
        self.make_phase("main")
        baseline = self.root / "retired"
        for phase in ("calibration", "main"):
            for path in (self.run / phase).glob("*.jsonl"):
                destination = baseline / phase / path.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
        report = audit_traces(self.root, self.run, baseline_run_dir=baseline)
        self.assertEqual(report["trace_count"], 525)
        self.assertEqual(report["phases"]["main"]["initial_answers"], 460)
        self.assertEqual(report["baseline_comparison"]["comparison_count"], 525)
        self.assertNotIn("PRIVATE_OLD_ANSWER", json.dumps(report))

    def test_missing_trace_and_missing_repeat_fail_closed(self):
        path = self.run / "calibration/traces/snapkv/snapkv/q000.json.gz"
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing or unexpected canonical trace files"):
            audit_traces(self.root, self.run, phases=("calibration",))
        self.make_phase("calibration")
        self.rewrite_records("headkv.repeat", lambda rows: rows.pop())
        with self.assertRaisesRegex(ValueError, "row IDs/count/order"):
            audit_traces(self.root, self.run, phases=("calibration",))

    def test_rehashed_position_corruption_is_detected(self):
        def corrupt(rows):
            metadata = rows[0]["retained_position_trace"]
            path = self.run / "calibration" / metadata["path"]
            payload = json.loads(gzip.decompress(path.read_bytes()))
            payload["layers"][0]["heads"][0]["historical_positions"] = [0, 0]
            path.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))
            metadata.update(sha256=file_sha256(path), bytes=path.stat().st_size)
        self.rewrite_records("snapkv", corrupt)
        with self.assertRaisesRegex(ValueError, "storage order"):
            audit_traces(self.root, self.run, phases=("calibration",))

    def test_rehashed_wrong_character_span_and_original_source_fail(self):
        self.rewrite_map(lambda value: value["tokens"][0].update(formatted_char_span=[0, 1]))
        with self.assertRaisesRegex(ValueError, "token text differs"):
            audit_traces(self.root, self.run, phases=("calibration",))
        self.make_maps()
        self.rewrite_map(lambda value: value.update(context="XYZ"))
        with self.assertRaisesRegex(ValueError, "original text differs"):
            audit_traces(self.root, self.run, phases=("calibration",))

    def test_wrong_measurement_and_trace_identity_fail(self):
        self.rewrite_records("adakv", lambda rows: rows[0]["kv"]["prefill"]["layers"][0].update(head_lengths=[3, 5]))
        with self.assertRaisesRegex(ValueError, "cache lengths mismatch"):
            audit_traces(self.root, self.run, phases=("calibration",))
        self.make_phase("calibration")
        self.rewrite_records("headkv", lambda rows: rows[0]["retained_position_trace"]["identity"].update(question_id="q001"))
        with self.assertRaisesRegex(ValueError, "metadata identity differs"):
            audit_traces(self.root, self.run, phases=("calibration",))

    def test_frozen_inputs_and_saved_sources_cannot_drift(self):
        (self.root / "preparation_main/main_inputs.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "current source/input changed"):
            audit_traces(self.root, self.run, phases=("calibration",))

    def test_baseline_token_change_is_not_silently_accepted(self):
        baseline = self.root / "retired"
        for path in (self.run / "calibration").glob("*.jsonl"):
            destination = baseline / "calibration" / path.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
        path = baseline / "calibration/FullKV.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["generated_token_ids"] = [3, 9]
        write_rows(path, rows)
        with self.assertRaisesRegex(ValueError, "baseline equivalence failed: generated_token_ids_equal"):
            audit_traces(self.root, self.run, phases=("calibration",), baseline_run_dir=baseline)


if __name__ == "__main__":
    unittest.main()
