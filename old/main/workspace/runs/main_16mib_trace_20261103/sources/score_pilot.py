"""Score real pilot outputs with pinned official LongBench QA F1.

Standard library only; no model execution. Missing/error predictions never become
ordinary zero-F1 answers. Human correctness labels always remain pending.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import string
import sys

ROOT = Path(__file__).resolve().parent
LEGACY_METHODS = ("FullKV", "streamingllm", "h2o", "snapkv", "pyramidkv")
ICE_METHODS = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")
# Compatibility for callers using the original protocol; execution uses the config.
METHODS = LEGACY_METHODS
KNOWN_METHODS = tuple(dict.fromkeys(LEGACY_METHODS + ICE_METHODS))
PROTOCOL_METHODS = {
    "pilot-1": LEGACY_METHODS,
    "pilot-1-cpu-smoke-1": LEGACY_METHODS,
    "pilot-3-ice-1": ICE_METHODS,
}
REPEAT_ORDERS = (1, 5, 10)
METRICS_SHA256 = "e22e2a2662e0f7e683137fa3541f64edb6a801e9138d16d2f3459a6ab9941323"
DATASET_SHA256 = "0aac182fd317dcf6d74f8e1e0f3e61029407435346c2e0b3ff9fb45ae49c5c3f"


def digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def load_official_metric(path: Path):
    """Compile exactly the three needed upstream functions after a full-file hash check.

    This avoids importing unrelated jieba/rouge/fuzzywuzzy dependencies without
    rewriting or approximating the official normalization or F1 implementation.
    """
    blob = path.read_bytes()
    if digest(blob) != METRICS_SHA256:
        raise ValueError("Pinned official metrics.py checksum mismatch.")
    names = {"normalize_answer", "f1_score", "qa_f1_score"}
    nodes = [node for node in ast.parse(blob, filename=str(path)).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in nodes} != names or len(nodes) != 3:
        raise ValueError("Required official metric functions missing or duplicated.")
    namespace = {"re": re, "string": string, "Counter": Counter}
    code = compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec")
    exec(code, namespace)
    return namespace["qa_f1_score"]


def reference_max_f1(prediction: str, references: list[str], metric) -> float:
    if not references or not all(isinstance(answer, str) for answer in references):
        raise ValueError("A question has missing or invalid reference answers.")
    # Same maximum-over-references rule as official LongBench eval.py scorer().
    score = 0.0
    for answer in references:
        score = max(score, metric(prediction, answer))
    return float(score)


def validated_method_order(config: dict) -> tuple[str, ...]:
    """Accept exactly the reviewed five-method set for this protocol, in its order."""
    expected = PROTOCOL_METHODS.get(config.get("protocol_version"))
    if expected is None:
        raise ValueError("Unsupported protocol version; scoring scope must be explicitly reviewed.")
    order = config["execution"].get("method_order")
    if (not isinstance(order, list) or len(order) != len(expected)
            or not all(isinstance(method, str) for method in order)
            or len(set(order)) != len(order) or set(order) != set(expected)):
        raise ValueError("Protocol method_order must contain each reviewed method exactly once.")
    return tuple(order)


def scoring_profile(config: dict, frozen_inputs: list[dict]) -> dict:
    """Only explicit authorized scopes can change the expected question count."""
    if len(frozen_inputs) != 10 or [item["pilot_order"] for item in frozen_inputs] != list(range(1, 11)):
        raise ValueError("Scoring profiles require the complete ten-question frozen input manifest.")
    execution = config["execution"]
    method_order = validated_method_order(config)
    version = config.get("protocol_version")
    if version == "pilot-1-cpu-smoke-1":
        if (execution.get("device") != "cpu" or execution.get("pilot_orders") != [1]
                or execution.get("run_kind") != "cpu_smoke"):
            raise ValueError("CPU smoke requires explicit CPU device, order [1], and cpu_smoke run kind.")
        chosen = [item for item in frozen_inputs if item["pilot_order"] == 1]
        if len(chosen) != 1:
            raise ValueError("The frozen shortest pilot input is unavailable.")
        return {"comparison_scope": "cpu_smoke_one_question_not_full_pilot",
                "run_kind": "cpu_smoke", "inputs": chosen, "repeats_requested": False,
                "is_full_pilot": False, "method_order": method_order}
    if (execution.get("device", "cuda") != "cuda"
            or execution.get("pilot_orders", list(range(1, 11))) != list(range(1, 11))
            or execution.get("run_kind", "initial") != "initial"):
        raise ValueError("The full pilot cannot silently change device, question subset, or run kind.")
    return {"comparison_scope": "full_pilot_ten_questions",
            "run_kind": "initial", "inputs": frozen_inputs, "repeats_requested": True,
            "is_full_pilot": True, "method_order": method_order}


def validate_record(row: dict, method: str, expected: dict, provenance: dict,
                    run_kind: str) -> list[str]:
    problems = []
    required_equal = {
        "method": method, "id": expected["id"], "pilot_order": expected["pilot_order"],
        "run_kind": run_kind, "input_token_ids_sha256": expected["input_token_ids_sha256"],
        "input_token_count": expected["input_token_count"], **provenance,
    }
    for key, value in required_equal.items():
        if row.get(key) != value:
            problems.append(f"mismatch_or_missing:{key}")
    if row.get("status") not in ("ok", "error"):
        problems.append("invalid_status")
    if row.get("status") == "ok":
        if not isinstance(row.get("prediction"), str):
            problems.append("missing_prediction_string")
        tokens = row.get("generated_token_ids")
        if not isinstance(tokens, list) or not tokens or not all(type(x) is int and x >= 0 for x in tokens):
            problems.append("missing_or_invalid_generated_token_ids")
    return problems


def index_records(records: list, expected_ids: set[str]) -> tuple[dict, list]:
    indexed = defaultdict(list)
    issues = []
    for row_number, row in enumerate(records, start=1):
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            issues.append({"row": row_number, "issue": "invalid_record_or_id"})
            continue
        if row["id"] not in expected_ids:
            issues.append({"row": row_number, "issue": "unexpected_question_id", "id": row["id"]})
            continue
        indexed[row["id"]].append(row)
    return indexed, issues


def resolve_record(rows: list, method: str, expected: dict, provenance: dict,
                   run_kind: str, meta: dict | None, no_records: bool) -> dict:
    if not rows:
        if no_records and meta and meta.get("status") == "error":
            return {"state": "startup_error", "error": meta.get("error")}
        return {"state": "missing", "error": None}
    if len(rows) != 1:
        return {"state": "duplicate_result", "duplicate_count": len(rows)}
    row = rows[0]
    problems = validate_record(row, method, expected, provenance, run_kind)
    if problems:
        return {"state": "invalid_result", "validation_errors": problems}
    if row["status"] == "error":
        return {"state": "execution_error", "error": row.get("error")}
    return {
        "state": "scored" if run_kind in ("initial", "cpu_smoke", "main") else "available",
        "prediction": row["prediction"], "generated_token_ids": row["generated_token_ids"],
    }


def score_method(method: str, expected_inputs: list[dict], references: dict,
                 records: list, metric, provenance: dict, meta: dict | None = None,
                 run_kind: str = "initial") -> dict:
    indexed, issues = index_records(records, {item["id"] for item in expected_inputs})
    if meta is not None and meta.get("status") != "ok":
        issues.append({"issue": "run_metadata_not_successful", "status": meta.get("status"),
                       "error": meta.get("error")})
    questions = []
    for item in expected_inputs:
        result = resolve_record(indexed[item["id"]], method, item, provenance,
                                run_kind, meta, not records)
        result.update({"id": item["id"], "pilot_order": item["pilot_order"],
                       "qa_f1": None, "human_label": "pending"})
        if result["state"] == "scored":
            result["qa_f1"] = reference_max_f1(result["prediction"], references[item["id"]], metric)
        questions.append(result)
    counts = dict(Counter(item["state"] for item in questions))
    complete = counts.get("scored", 0) == len(expected_inputs) and not issues
    aggregate = None
    if complete:
        # Keep the official running sum, denominator, percentage and rounding rule.
        total_score = 0.0
        for item in questions:
            total_score += item["qa_f1"]
        aggregate = round(100 * total_score / len(questions), 2)
    return {
        "method": method, "complete": complete, "expected_count": len(expected_inputs),
        "state_counts": counts, "official_mean_f1_percent": aggregate,
        "aggregate_policy": "null unless every expected question is valid; no missing-as-zero or silent exclusion",
        "file_validation_errors": issues, "questions": questions,
    }


def compare_repeats(method: str, expected_inputs: list[dict], initial: dict,
                    repeat_records: list, provenance: dict, meta: dict | None = None) -> dict:
    expected = [item for item in expected_inputs if item["pilot_order"] in REPEAT_ORDERS]
    indexed, issues = index_records(repeat_records, {item["id"] for item in expected})
    if meta is not None and meta.get("status") != "ok":
        issues.append({"issue": "run_metadata_not_successful", "status": meta.get("status"),
                       "error": meta.get("error")})
    initials = {item["id"]: item for item in initial["questions"]}
    comparisons = []
    for item in expected:
        repeated = resolve_record(indexed[item["id"]], method, item, provenance,
                                  "repeat", meta, not repeat_records)
        first = initials[item["id"]]
        result = {"id": item["id"], "pilot_order": item["pilot_order"],
                  "token_ids_equal": None, "initial_state": first["state"],
                  "repeat_state": repeated["state"]}
        if repeated["state"] == "missing":
            result["state"] = "pending"
        elif repeated["state"] != "available":
            result["state"] = repeated["state"]
            for key in ("error", "validation_errors", "duplicate_count"):
                if key in repeated:
                    result[key] = repeated[key]
        elif first["state"] != "scored":
            result["state"] = "initial_unavailable"
        else:
            equal = first["generated_token_ids"] == repeated["generated_token_ids"]
            result["state"] = "matched" if equal else "mismatched"
            result["token_ids_equal"] = equal
        comparisons.append(result)
    counts = dict(Counter(item["state"] for item in comparisons))
    complete = sum(counts.get(state, 0) for state in ("matched", "mismatched")) == len(expected) and not issues
    return {"method": method, "complete": complete,
            "passed": counts.get("matched", 0) == len(expected) if complete else None,
            "expected_count": len(expected), "state_counts": counts,
            "file_validation_errors": issues, "comparisons": comparisons}


def read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    values = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                values.append(json.loads(line))
            except json.JSONDecodeError:
                # A truncated write is an explicit malformed row, never silently dropped.
                values.append({"_malformed_json_line": number})
    return values


def load_optional_meta(path: Path) -> dict | None:
    if not path.exists():
        return None
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"Expected metadata object: {path.name}")
    return value


def load_fixed_inputs(root: Path) -> tuple[list[dict], dict, dict]:
    preparation = root / "preparation"
    manifest_blob = (preparation / "preparation_manifest.json").read_bytes()
    manifest = json.loads(manifest_blob)
    hashes = manifest["payload_sha256"]
    for name, expected_hash in hashes.items():
        if Path(name).name != name or digest((preparation / name).read_bytes()) != expected_hash:
            raise ValueError("Preparation artifact checksum mismatch.")
    if not {"pilot_inputs.jsonl", "pilot_ids.json"}.issubset(hashes):
        raise ValueError("Preparation manifest does not cover the fixed inputs and IDs.")
    inputs = read_jsonl(preparation / "pilot_inputs.jsonl")
    frozen_ids = json.loads((preparation / "pilot_ids.json").read_bytes())["ids"]
    if len(inputs) != 10 or len(set(frozen_ids)) != 10 or [item["id"] for item in inputs] != frozen_ids:
        raise ValueError("Expected exactly the ten frozen pilot IDs.")
    if [item["pilot_order"] for item in inputs] != list(range(1, 11)):
        raise ValueError("Fixed pilot order mismatch.")
    for item in inputs:
        tokens = item["input_ids"]
        encoded = json.dumps(tokens, separators=(",", ":")).encode("utf-8")
        if (digest(encoded) != item["input_token_ids_sha256"] or
            len(tokens) != item["input_token_count"] or not 0 < len(tokens) <= 8128 or
            item["attention_mask"] != [1] * len(tokens)):
            raise ValueError("Frozen input token, length, or attention-mask mismatch.")
    dataset_blob = (root / "data" / "multifieldqa_en.jsonl").read_bytes()
    if digest(dataset_blob) != DATASET_SHA256 or manifest.get("dataset_sha256") != DATASET_SHA256:
        raise ValueError("Official dataset checksum mismatch.")
    selected = set(frozen_ids)
    references = {}
    for line in dataset_blob.splitlines():
        if line.strip():
            row = json.loads(line)
            if row["_id"] in selected:
                if row["_id"] in references:
                    raise ValueError("Duplicate source question ID.")
                references[row["_id"]] = row["answers"]
    if set(references) != selected:
        raise ValueError("References missing for a selected question.")
    return inputs, references, {"preparation_manifest_sha256": digest(manifest_blob),
                               "dataset_sha256": DATASET_SHA256}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="Default: RESULTS_DIR/scoring; refuses overwrite")
    parser.add_argument("--config", type=Path, help="Otherwise prefer a run-local protocol snapshot")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    results = args.results_dir.resolve()
    if not results.is_dir():
        raise ValueError("Results directory does not exist; inference has not produced results here.")
    output = args.output_dir.resolve() if args.output_dir else results / "scoring"
    if output.exists():
        raise ValueError("Scoring output already exists; refusing to overwrite reviewed results.")
    inputs, references, source_hashes = load_fixed_inputs(root)
    snapshots = [results / f"{method}.protocol.json" for method in KNOWN_METHODS]
    available_snapshots = [path for path in snapshots if path.is_file()]
    config_path = args.config or (available_snapshots[0] if available_snapshots else root / "pilot_config.json")
    config_blob = config_path.read_bytes()
    config = json.loads(config_blob)
    profile = scoring_profile(config, inputs)
    method_order = profile["method_order"]
    frozen_pilot_count = len(inputs)
    inputs = profile["inputs"]
    provenance = {"protocol_sha256": digest(config_blob), "model_revision": config["model"]["revision"],
                  "factory_commit": config["sources"]["factory_commit"]}
    metric_path = root / "vendor" / "LongBench" / "LongBench" / "metrics.py"
    metric = load_official_metric(metric_path)
    methods = {}
    repeats = {}
    file_hashes = {}
    provenance_issues = []
    suffixes = (".jsonl", ".repeat.jsonl", ".meta.json", ".repeat.meta.json",
                ".protocol.json", ".repeat.protocol.json")
    for method in sorted(set(KNOWN_METHODS) - set(method_order)):
        for suffix in suffixes:
            if (results / f"{method}{suffix}").exists():
                provenance_issues.append({"file": f"{method}{suffix}", "issue": "method_outside_protocol_scope"})
    for method in method_order:
        for suffix in suffixes:
            path = results / f"{method}{suffix}"
            if path.is_file():
                file_hashes[path.name] = digest(path.read_bytes())
                if suffix.endswith("protocol.json") and file_hashes[path.name] != provenance["protocol_sha256"]:
                    provenance_issues.append({"file": path.name, "issue": "protocol_snapshot_mismatch"})
        methods[method] = score_method(
            method, inputs, references, read_jsonl(results / f"{method}.jsonl"), metric, provenance,
            load_optional_meta(results / f"{method}.meta.json"), run_kind=profile["run_kind"],
        )
        if profile["repeats_requested"]:
            repeats[method] = compare_repeats(
                method, inputs, methods[method], read_jsonl(results / f"{method}.repeat.jsonl"), provenance,
                load_optional_meta(results / f"{method}.repeat.meta.json"),
            )
        else:
            repeats[method] = {"method": method, "status": "not_requested", "complete": None,
                               "passed": None, "expected_count": 0, "state_counts": {}, "comparisons": []}
            if (results / f"{method}.repeat.jsonl").is_file():
                provenance_issues.append({"file": f"{method}.repeat.jsonl",
                                          "issue": "repeat_file_outside_cpu_smoke_scope"})
    comparison = []
    by_method_id = {method: {item["id"]: item for item in summary["questions"]}
                    for method, summary in methods.items()}
    for expected in inputs:
        item_id = expected["id"]
        outcomes = {method: by_method_id[method][item_id] for method in method_order}
        baseline = outcomes["FullKV"]["qa_f1"]
        differences = {method: (outcomes[method]["qa_f1"] - baseline
                               if baseline is not None and outcomes[method]["qa_f1"] is not None else None)
                       for method in method_order if method != "FullKV"}
        comparison.append({"id": item_id, "pilot_order": expected["pilot_order"],
                           "input_token_count": expected["input_token_count"],
                           "methods": outcomes, "qa_f1_difference_from_fullkv": differences,
                           "human_review": "pending; F1 differences are not correctness or causal labels"})
    initial_complete = all(item["complete"] for item in methods.values()) and not provenance_issues
    repeat_complete = (all(item["complete"] for item in repeats.values()) and not provenance_issues
                       if profile["repeats_requested"] else None)
    repeat_passed = all(item["passed"] for item in repeats.values()) if repeat_complete else None
    full_initial_complete = profile["is_full_pilot"] and initial_complete
    full_pilot_complete = bool(full_initial_complete and repeat_complete)
    blockers = ["human_review_pending", "main_capacity_and_environment_not_approved_by_scorer"]
    if not full_initial_complete:
        blockers.insert(0, "all_five_initial_methods_not_complete")
    if not repeat_complete:
        blockers.append("repeatability_checks_not_complete")
    elif not repeat_passed:
        blockers.append("repeatability_token_mismatch")
    report = {
        "schema_version": 3, "comparison_scope": profile["comparison_scope"],
        "method_order": list(method_order),
        "requested_pilot_orders": [item["pilot_order"] for item in inputs],
        "expected_questions_per_method": len(inputs), "frozen_full_pilot_question_count": frozen_pilot_count,
        "requested_scope_scoring_complete": initial_complete,
        "initial_scoring_complete": full_initial_complete,
        "full_pilot_complete": full_pilot_complete,
        "pilot_execution_checks_passed": bool(full_pilot_complete and repeat_passed),
        "main_evaluation_gate": {"ready": False, "blocking_reasons": blockers,
                                 "note": "Scoring never authorizes main evaluation; all five initial methods must first complete."},
        "repeatability_status": "requested" if profile["repeats_requested"] else "not_requested",
        "repeatability_complete": repeat_complete, "repeatability_passed": repeat_passed,
        "metric": "official LongBench qa_f1_score, maximum over accepted references",
        "metrics_source_sha256": METRICS_SHA256, "metric_loading": "unchanged hash-verified upstream AST functions",
        "human_labels_status": "pending; no F1 threshold is used",
        "model_inference_performed_by_scorer": False,
        "provenance": {**provenance, **source_hashes, "results_file_sha256": file_hashes,
                       "scoring_script_sha256": digest(Path(__file__).read_bytes())},
        "provenance_errors": provenance_issues,
        "method_summaries": {method: {key: value for key, value in item.items() if key != "questions"}
                             for method, item in methods.items()},
        "questions": comparison, "repeatability": repeats,
    }
    lines = ["KV pilot scoring (official QA F1)",
             f"Comparison scope: {profile['comparison_scope']}; questions per method: {len(inputs)}",
             f"Requested scope complete: {initial_complete}; full ten-question pilot complete: {full_pilot_complete}",
             f"Repeat checks: {report['repeatability_status']}; complete: {repeat_complete}; passed: {repeat_passed}",
             "Human labels: pending. No numerical F1 threshold defines correctness.",
             "Main evaluation: not authorized by scoring. All five initial methods must complete before proceeding.",
             "Incomplete methods have no aggregate; missing/errors are not zero-F1 answers."]
    for method, item in methods.items():
        lines.append(f"{method}: F1%={item['official_mean_f1_percent']}; states={item['state_counts']}; repeat={repeats[method]['state_counts']}")
    if provenance_issues:
        lines.append("Protocol provenance mismatch: inspect comparison.json; comparison is incomplete.")
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Report: {output / 'comparison.json'}")
    if not profile["repeats_requested"]:
        return 0 if initial_complete else 2
    return 2 if not (initial_complete and repeat_complete) else (0 if repeat_passed else 3)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError) as error:
        print(f"Scoring stopped ({type(error).__name__}): {error}", file=sys.stderr)
        sys.exit(1)
