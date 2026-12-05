#!/usr/bin/env python3
"""Offline scoring and execution gates for calibrated ten-question / 92-question runs."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from prepare_main_inputs import load_main_inputs
from run_pilot import runtime_identity
import score_pilot as legacy

ROOT = Path(__file__).resolve().parent
METHODS = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")
CAPACITIES = {"snapkv": 128, "pyramidkv": 117, "adakv": 128, "headkv": 120}


def shared_metadata(meta):
    result = {key: meta.get(key) for key in ("actual_generation_config", "actual_model_config", "weights", "runner_sha256")}
    result["runtime"] = runtime_identity(meta.get("runtime") or {})
    return result


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def profile(config):
    version = config.get("protocol_version")
    require(version in ("calibration-3-ice-1", "main-3-ice-1"), "Unsupported experiment scope.")
    order = config["execution"]["method_order"]
    require(len(order) == 5 and set(order) == set(METHODS) and set(config["methods"]) == set(METHODS),
            "Exactly the adopted five methods are required.")
    require(config["execution"].get("device") == "cuda", "Only the adopted CUDA experiment is supported.")
    require(config["generation"]["max_new_tokens"] == 64 and config["generation"]["do_sample"] is False,
            "Generation settings differ from the adopted experiment.")
    for method, capacity in CAPACITIES.items():
        require(config["methods"][method].get("max_capacity_prompt") == capacity, "Method capacity differs from adopted setting.")
    common = config["compression_common"]
    require(common.get("prefill_kv_target_bytes") == 16777216 and common.get("prefill_kv_relative_tolerance") == 0.005,
            "Capacity target/tolerance differs from adopted setting.")
    is_main = version == "main-3-ice-1"
    return {"scope": "main_ninety_two_questions" if is_main else "calibration_ten_questions",
            "run_kind": "main" if is_main else "initial", "count": 92 if is_main else 10,
            "repeats": not is_main, "method_order": order}


def load_inputs(root, config, selected_profile):
    pilot, pilot_references, original_hashes = legacy.load_fixed_inputs(root)
    if selected_profile["run_kind"] == "main":
        main_path = root / config["inputs"]["main_input_tokens_file"]
        require(main_path.resolve().is_relative_to(root.resolve()), "Main input path escapes project.")
        manifest_path = root / config["inputs"]["main_preparation_manifest_file"]
        require(manifest_path.parent == main_path.parent and manifest_path.name == "main_preparation_manifest.json"
                and main_path.name == "main_inputs.jsonl", "Unexpected main preparation paths.")
        inputs, data, hashes = load_main_inputs(root, main_path.parent)
        references = {row["id"]: data[row["id"]]["answers"] for row in inputs}
        return inputs, references, {**original_hashes, **hashes}, data
    data = {row["_id"]: row for row in legacy.read_jsonl(root / "data/multifieldqa_en.jsonl")}
    return pilot, pilot_references, original_hashes, data


def measurement_issues(row, method, config):
    """Check saved measurements independently; do not infer answer correctness."""
    if not isinstance(row, dict):
        return ["malformed_result_record"]
    if row.get("status") != "ok":
        return []
    issues = []
    try:
        tokens = row["generated_token_ids"]
        if not tokens or row["generated_token_count"] != len(tokens) or len(tokens) > 64:
            issues.append("generated_count_mismatch")
        eos = tokens[-1] in config["generation"]["eos_token_id"]
        expected_stop = "eos" if eos else "length_limit"
        if row["termination_reason"] != expected_stop or (not eos and len(tokens) != 64):
            issues.append("termination_mismatch")
        if row["forward_count"] != len(tokens) or row["actual_decode_forward_count"] != len(tokens) - 1:
            issues.append("forward_count_mismatch")
        if row.get("cache_shape_check") != "passed":
            issues.append("cache_shape_check_not_passed")
        snapshots = [row["kv"]["prefill"], row["kv"]["final_executed_forward"]]
        for snap in snapshots:
            if len(snap["layers"]) != 32 or snap["logical_bytes"] != snap["unique_tensor_storage_bytes"]:
                issues.append("cache_layer_or_storage_mismatch")
            logical = 0
            for layer in snap["layers"]:
                if layer["stored_head_count"] != 8 or len(layer["head_lengths"]) != 8:
                    issues.append("stored_head_mismatch")
                logical += sum(layer[name]["logical_bytes"] for name in ("key", "value"))
                if any(layer[name]["dtype"] != "torch.bfloat16" for name in ("key", "value")):
                    issues.append("kv_dtype_mismatch")
                if sum(layer["head_lengths"]) * 128 * 2 * 2 != sum(layer[name]["logical_bytes"] for name in ("key", "value")):
                    issues.append("head_length_bytes_mismatch")
            if logical != snap["logical_bytes"]:
                issues.append("aggregate_kv_bytes_mismatch")
        pre, final = snapshots
        if final["logical_bytes"] - pre["logical_bytes"] != 131072 * row["actual_decode_forward_count"]:
            issues.append("decode_growth_mismatch")
        if method != "FullKV":
            target = config["compression_common"]["prefill_kv_target_bytes"]
            allowance = target * config["compression_common"]["prefill_kv_relative_tolerance"]
            if any(abs(pre[key] - target) > allowance for key in ("logical_bytes", "unique_tensor_storage_bytes")):
                issues.append("prefill_capacity_outside_tolerance")
        elif pre["logical_bytes"] != row["input_token_count"] * 131072:
            issues.append("fullkv_prefill_not_full_input")
        if any(final_layer["head_lengths"] != [length + row["actual_decode_forward_count"] for length in first["head_lengths"]]
               for first, final_layer in zip(pre["layers"], final["layers"])):
            issues.append("per_head_decode_growth_mismatch")
    except (KeyError, TypeError, IndexError, ValueError):
        issues.append("missing_or_malformed_measurements")
    return sorted(set(issues))


def measurement_summary(records):
    valid = [row for row in records if isinstance(row, dict) and row.get("status") == "ok" and isinstance(row.get("kv"), dict)]
    if not valid:
        return {"successful_record_count": 0}
    try:
        sizes = [row["kv"]["prefill"]["logical_bytes"] for row in valid]
        return {"successful_record_count": len(valid),
                "termination_reasons": dict(Counter(row["termination_reason"] for row in valid)),
                "empty_prediction_count": sum(not row["prediction"].strip() for row in valid),
                "generated_token_count_min_max": [min(row["generated_token_count"] for row in valid), max(row["generated_token_count"] for row in valid)],
                "prefill_kv_bytes_min_max": [min(sizes), max(sizes)],
                "peak_gpu_allocated_bytes": max(row["gpu_memory"]["peak_allocated_bytes"] for row in valid),
                "peak_gpu_reserved_bytes": max(row["gpu_memory"]["peak_reserved_bytes"] for row in valid)}
    except (KeyError, TypeError):
        return {"successful_record_count": len(valid), "measurement_summary_incomplete": True}


def check_meta(meta, method, kind, expected_ids, config_sha, root, hashes):
    issues = []
    if meta is None:
        return ["missing_metadata"]
    expected = {"method": method, "run_kind": kind, "status": "ok", "requested_ids": expected_ids,
                "completed_count": len(expected_ids), "runner_sha256": digest((root / "run_pilot.py").read_bytes()),
                "preparation_manifest_sha256": hashes["preparation_manifest_sha256"]}
    for key, value in expected.items():
        if meta.get(key) != value:
            issues.append("metadata_mismatch:" + key)
    if meta.get("protocol", {}).get("sha256") != config_sha:
        issues.append("metadata_protocol_mismatch")
    for key in ("actual_generation_config", "actual_model_config", "weights", "runtime", "effective_method_parameters"):
        if not isinstance(meta.get(key), dict):
            issues.append("metadata_missing:" + key)
    if method != "FullKV" and meta.get("effective_method_parameters", {}).get("max_capacity_prompt") != CAPACITIES[method]:
        issues.append("metadata_effective_capacity_mismatch")
    return issues


def reuse_scoring(output, fingerprint):
    receipt = json.loads((output / "scoring_receipt.json").read_bytes())
    require(receipt["input_fingerprint"] == fingerprint, "Existing scoring belongs to different inputs/results/code; use a new output directory.")
    for name, checksum in receipt["output_sha256"].items():
        require(Path(name).name == name and digest((output / name).read_bytes()) == checksum, "Existing scoring output changed.")
    return receipt["returncode"]


def score(root, config_path, results, output):
    config_blob = config_path.read_bytes()
    config = json.loads(config_blob)
    selected_profile = profile(config)
    inputs, references, hashes, data = load_inputs(root, config, selected_profile)
    require(len(inputs) == selected_profile["count"], "Scoring question count differs from protocol.")
    files = {path.name: digest(path.read_bytes()) for path in sorted(results.iterdir())
             if path.is_file() and path.name.endswith((".jsonl", ".meta.json", ".protocol.json"))}
    scripts = {name: digest((root / name).read_bytes()) for name in ("score_experiment.py", "score_pilot.py", "prepare_main_inputs.py", "run_pilot.py")}
    fingerprint = digest(json.dumps({"config_sha256": digest(config_blob), "files": files, "inputs": hashes,
                                      "scripts": scripts}, sort_keys=True).encode())
    if output.exists():
        code = reuse_scoring(output, fingerprint)
        print(json.dumps({"status": "existing_scoring_verified", "returncode": code, "output": str(output)}))
        return code
    metric = legacy.load_official_metric(root / "vendor/LongBench/LongBench/metrics.py")
    provenance = {"protocol_sha256": digest(config_blob), "model_revision": config["model"]["revision"],
                  "factory_commit": config["sources"]["factory_commit"]}
    methods, repeats, measurements, errors = {}, {}, {}, []
    common_metadata = None
    allowed = {m + suffix for m in METHODS for suffix in (".jsonl", ".meta.json", ".protocol.json")}
    if selected_profile["repeats"]:
        allowed |= {m + ".repeat" + suffix for m in METHODS for suffix in (".jsonl", ".meta.json", ".protocol.json")}
    for name in files:
        if name not in allowed:
            errors.append({"file": name, "issue": "artifact_outside_protocol_scope"})
    for method in selected_profile["method_order"]:
        records = legacy.read_jsonl(results / f"{method}.jsonl")
        meta = legacy.load_optional_meta(results / f"{method}.meta.json")
        for issue in check_meta(meta, method, selected_profile["run_kind"], [row["id"] for row in inputs], provenance["protocol_sha256"], root, hashes):
            errors.append({"method": method, "issue": issue})
        if files.get(f"{method}.protocol.json") != provenance["protocol_sha256"]:
            errors.append({"method": method, "issue": "protocol_snapshot_mismatch"})
        if meta:
            shared = shared_metadata(meta)
            if common_metadata is None:
                common_metadata = shared
            elif shared != common_metadata:
                errors.append({"method": method, "issue": "common_runtime_model_generation_or_weights_mismatch"})
        methods[method] = legacy.score_method(method, inputs, references, records, metric, provenance, meta, selected_profile["run_kind"])
        for row in records:
            for issue in measurement_issues(row, method, config):
                errors.append({"method": method, "id": row.get("id") if isinstance(row, dict) else None, "issue": issue})
        measurements[method] = measurement_summary(records)
        if selected_profile["repeats"]:
            expected_repeat = [row for row in inputs if row["pilot_order"] in (1, 5, 10)]
            repeated = legacy.read_jsonl(results / f"{method}.repeat.jsonl")
            repeat_meta = legacy.load_optional_meta(results / f"{method}.repeat.meta.json")
            for issue in check_meta(repeat_meta, method, "repeat", [row["id"] for row in expected_repeat], provenance["protocol_sha256"], root, hashes):
                errors.append({"method": method, "run_kind": "repeat", "issue": issue})
            if files.get(f"{method}.repeat.protocol.json") != provenance["protocol_sha256"]:
                errors.append({"method": method, "run_kind": "repeat", "issue": "protocol_snapshot_mismatch"})
            if repeat_meta and common_metadata is not None and shared_metadata(repeat_meta) != common_metadata:
                errors.append({"method": method, "run_kind": "repeat", "issue": "common_runtime_model_generation_or_weights_mismatch"})
            repeats[method] = legacy.compare_repeats(method, inputs, methods[method], repeated, provenance, repeat_meta)
            for row in repeated:
                for issue in measurement_issues(row, method, config):
                    errors.append({"method": method, "id": row.get("id") if isinstance(row, dict) else None, "run_kind": "repeat", "issue": issue})
        else:
            repeats[method] = {"status": "not_requested", "complete": None, "passed": None, "comparisons": []}
    initial_complete = all(item["complete"] for item in methods.values())
    repeat_complete = all(item["complete"] for item in repeats.values()) if selected_profile["repeats"] else None
    repeat_passed = all(item["passed"] is True for item in repeats.values()) if selected_profile["repeats"] else None
    success = initial_complete and not errors and (not selected_profile["repeats"] or (repeat_complete and repeat_passed))
    capacity_ok = not any(error["issue"] in ("prefill_capacity_outside_tolerance", "missing_or_malformed_measurements") for error in errors) and initial_complete
    questions, review_cases = [], []
    by_id = {method: {row["id"]: row for row in result["questions"]} for method, result in methods.items()}
    for row in inputs:
        outcomes = {method: by_id[method][row["id"]] for method in selected_profile["method_order"]}
        baseline = outcomes["FullKV"]["qa_f1"]
        differences = {method: outcomes[method]["qa_f1"] - baseline
                       if outcomes[method]["qa_f1"] is not None and baseline is not None else None
                       for method in METHODS if method != "FullKV"}
        questions.append({"id": row["id"], "pilot_order": row["pilot_order"], "evaluation_order": row["pilot_order"],
                          "input_token_count": row["input_token_count"], "methods": outcomes,
                          "qa_f1_difference_from_fullkv": differences, "human_review": "pending"})
        review_cases.append({"id": row["id"], "evaluation_order": row["pilot_order"],
                             "question": data[row["id"]]["input"], "reference_answers": references[row["id"]],
                             "context_source": {"file": "data/multifieldqa_en.jsonl", "id_field": "_id", "id": row["id"]},
                             "methods": {method: {"prediction": outcomes[method].get("prediction"), "qa_f1": outcomes[method]["qa_f1"],
                                                   "human_label": "pending", "reviewer": None, "evidence": None, "notes": None} for method in METHODS},
                             "causal_label": "unverified"})
    code = 0 if success else (3 if initial_complete and not errors and repeat_complete and not repeat_passed else 2)
    report = {"schema_version": 1, "comparison_scope": selected_profile["scope"], "method_order": selected_profile["method_order"],
              "expected_questions_per_method": len(inputs), "requested_scope_scoring_complete": initial_complete and not errors,
              "initial_scoring_complete": initial_complete and not errors,
              "execution_checks_passed": success, "capacity_checks_passed": capacity_ok,
              "repeatability_requested": selected_profile["repeats"], "repeatability_complete": repeat_complete,
              "repeatability_passed": repeat_passed, "human_labels_status": "pending; no F1 threshold defines correctness",
              "metric": "official LongBench qa_f1_score; max over accepted references",
              "metrics_source_sha256": legacy.METRICS_SHA256,
              "method_summaries": {method: {key: value for key, value in result.items() if key != "questions"} for method, result in methods.items()},
              "measurements": measurements, "questions": questions, "repeatability": repeats, "validation_errors": errors,
              "provenance": {**provenance, **hashes, "results_file_sha256": files, "script_sha256": scripts},
              "note": "Execution/measurement checks do not establish semantic correctness or causes; human review remains separate."}
    lines = [f"Scope: {selected_profile['scope']}; {len(inputs)} questions x 5 methods",
             f"Execution checks passed: {success}; capacity checks passed: {capacity_ok}",
             f"Repeatability requested: {selected_profile['repeats']}; complete: {repeat_complete}; passed: {repeat_passed}",
             "Human labels: pending. F1 differences are not binary correctness or causal labels."]
    for method in selected_profile["method_order"]:
        result = methods[method]
        lines.append(f"{method}: F1%={result['official_mean_f1_percent']}; states={result['state_counts']}")
    if errors:
        lines.append(f"Validation errors: {len(errors)}; see comparison.json. Do not proceed on this report.")
    payloads = {"comparison.json": (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode(),
                "review_cases.json": (json.dumps({"scope": selected_profile["scope"], "human_labels_status": "pending", "cases": review_cases}, ensure_ascii=False, indent=2) + "\n").encode(),
                "summary.txt": ("\n".join(lines) + "\n").encode()}
    receipt = {"input_fingerprint": fingerprint, "returncode": code,
               "output_sha256": {name: digest(blob) for name, blob in payloads.items()}}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".scoring-", dir=output.parent))
    try:
        for name, blob in payloads.items():
            (temporary / name).write_bytes(blob)
        (temporary / "scoring_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        require(not output.exists(), "Scoring output appeared during processing; refusing replacement.")
        temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print("\n".join(lines))
    print(f"Report: {output / 'comparison.json'}")
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    require(args.results_dir.is_dir(), "Results directory is absent.")
    return score(args.root.resolve(), args.config.resolve(), args.results_dir.resolve(),
                 args.output_dir.resolve() if args.output_dir else args.results_dir.resolve() / "scoring")


if __name__ == "__main__":
    raise SystemExit(main())
