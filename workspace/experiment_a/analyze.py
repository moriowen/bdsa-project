#!/usr/bin/env python3
"""Audit Experiment A artifacts and produce task-specific tables without inference.

Only new run records are read. Missing/error/mismatched records remain visible.
Official metrics are required for a passed audit; --allow-unscored permits an
explicitly incomplete retrieval audit if scoring dependencies are unavailable.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
METHODS = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")
TASK_METRICS = {"multifieldqa_en": "qa_f1_score", "hotpotqa": "qa_f1_score",
                "qasper": "qa_f1_score", "multi_news": "rouge_score", "lcc": "code_sim_score"}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def token_hash(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def numeric_summary(values):
    values = [float(x) for x in values if finite_number(x)]
    if not values:
        return {"n": 0, "median": None, "mean": None, "stddev": None, "q1": None,
                "q3": None, "iqr": None, "min": None, "max": None}
    values.sort()
    def quantile(p):
        at = (len(values) - 1) * p
        lo, hi = math.floor(at), math.ceil(at)
        return values[lo] + (values[hi] - values[lo]) * (at - lo)
    q1, q3 = quantile(.25), quantile(.75)
    return {"n": len(values), "median": statistics.median(values), "mean": statistics.mean(values),
            "stddev": statistics.stdev(values) if len(values) > 1 else None,
            "q1": q1, "q3": q3, "iqr": q3 - q1, "min": min(values), "max": max(values)}


def official_evaluation_text(task, prediction):
    # The three QA tasks and MultiNews have no outer eval.py preprocessing.
    # code_sim_score internally extracts this first acceptable line.
    if task == "lcc":
        return next((line for line in prediction.lstrip("\n").split("\n")
                     if "`" not in line and "#" not in line and "//" not in line), "")
    return prediction


class OfficialScorer:
    def __init__(self, root=ROOT):
        self.path = Path(root) / "vendor/LongBench/LongBench/metrics.py"
        spec = importlib.util.spec_from_file_location("expa_pinned_metrics", self.path)
        self.module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(self.module)
        except ImportError as exc:
            raise RuntimeError("Pinned LongBench scorer unavailable; install recorded versions of "
                               "jieba, fuzzywuzzy and rouge in the scoring environment. "
                               "No substitute metric is used. Original error: " + str(exc)) from exc
        self.provenance = {"metrics_path": self.path.relative_to(root).as_posix(),
                           "metrics_sha256": sha256(self.path), "display_scale": "0-100",
                           "reference_reduction": "maximum per-question score over all references",
                           "dependencies": {}}
        for name in ("jieba", "fuzzywuzzy", "rouge", "python-Levenshtein"):
            try:
                self.provenance["dependencies"][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                self.provenance["dependencies"][name] = None
        # fuzzywuzzy can silently select different implementations; record which.
        self.provenance["fuzzywuzzy_sequence_matcher"] = self.module.fuzz.SequenceMatcher.__module__

    def score(self, task, prediction, answers):
        if task not in TASK_METRICS or not isinstance(answers, list) or not answers:
            raise ValueError("Unsupported task or empty references")
        metric_name = TASK_METRICS[task]
        metric = getattr(self.module, metric_name)
        score = max(float(metric(prediction, answer, all_classes=None)) for answer in answers)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Official metric returned an invalid score")
        evaluation_text = (self.module.normalize_answer(prediction) if metric_name == "qa_f1_score"
                           else official_evaluation_text(task, prediction))
        return {"metric": metric_name, "score_0_1": score, "score_0_100": 100 * score,
                "evaluation_text": evaluation_text}


def output_validation(result, row, config):
    errors = []
    tokens = result.get("generated_token_ids")
    if not isinstance(tokens, list) or not tokens or any(type(x) is not int or x < 0 for x in tokens):
        return ["invalid_generated_token_ids"]
    if result.get("generated_token_count") != len(tokens):
        errors.append("generated_count_mismatch")
    if result.get("generated_token_ids_sha256", token_hash(tokens)) != token_hash(tokens):
        errors.append("generated_hash_mismatch")
    if len(tokens) > row["max_new_tokens"]:
        errors.append("generation_exceeds_task_limit")
    stop = tokens[-1] in config["generation"]["eos_token_id"]
    if not stop and len(tokens) != row["max_new_tokens"]:
        errors.append("unexplained_termination")
    if result.get("termination_reason") != ("eos" if stop else "length_limit"):
        errors.append("termination_reason_mismatch")
    if result.get("termination_token_id") != tokens[-1]:
        errors.append("termination_token_mismatch")
    if result.get("forward_count") != len(tokens) or result.get("actual_decode_forward_count") != len(tokens) - 1:
        errors.append("forward_count_mismatch")
    if not isinstance(result.get("prediction"), str):
        errors.append("missing_prediction")
    return errors


def cache_validation(result, row, method, config):
    errors = []
    kv = result.get("kv", {})
    pre, final = kv.get("prefill", {}), kv.get("final_executed_forward", {})
    target = config["compression_common"]["prefill_kv_target_bytes"]
    tolerance = config["compression_common"]["prefill_kv_relative_tolerance"]
    increment = result.get("actual_decode_forward_count")
    for label, snapshot in (("prefill", pre), ("final", final)):
        layers = snapshot.get("layers", [])
        if len(layers) != 32 or [x.get("layer_index") for x in layers] != list(range(32)):
            errors.append(label + "_incomplete_layers")
            continue
        computed = 0
        for layer in layers:
            heads = layer.get("head_lengths", [])
            if len(heads) != 8 or any(type(n) is not int or n <= 0 for n in heads):
                errors.append(label + "_invalid_head_lengths")
                continue
            computed += sum(heads) * 128 * 2 * 2
            for key in ("key", "value"):
                tensor = layer.get(key, {})
                expected_shapes = ([1, 8, heads[0], 128], [sum(heads), 128])
                if tensor.get("shape") not in expected_shapes or tensor.get("dtype") != "torch.bfloat16":
                    errors.append(label + "_invalid_cache_shape_or_dtype")
                if tensor.get("shape") == expected_shapes[0] and len(set(heads)) != 1:
                    errors.append(label + "_ragged_lengths_in_uniform_shape")
        if snapshot.get("logical_bytes") != computed:
            errors.append(label + "_logical_bytes_mismatch")
        storage = snapshot.get("unique_tensor_storage_bytes")
        if type(storage) is not int or storage < computed:
            errors.append(label + "_invalid_unique_storage")
    if method != "FullKV":
        for key in ("logical_bytes", "unique_tensor_storage_bytes"):
            value = pre.get(key)
            if type(value) is not int or abs(value - target) > target * tolerance:
                errors.append("prefill_budget_" + key)
    elif pre.get("logical_bytes") != row["input_token_count"] * 32 * 8 * 128 * 4:
        errors.append("fullkv_not_full_length")
    if len(pre.get("layers", [])) == len(final.get("layers", [])) == 32 and type(increment) is int:
        for a, b in zip(pre["layers"], final["layers"]):
            if b.get("head_lengths") != [n + increment for n in a.get("head_lengths", [])]:
                errors.append("decode_cache_growth_mismatch")
                break
    memory = result.get("gpu_memory", {}) or {}
    for key in ("allocated_before_generation_bytes", "reserved_before_generation_bytes",
                "peak_allocated_bytes", "peak_reserved_bytes"):
        if type(memory.get(key)) is not int or memory[key] <= 0:
            errors.append("missing_memory_" + key)
    if not any(x.startswith("missing_memory_") for x in errors):
        if memory["peak_allocated_bytes"] < memory["allocated_before_generation_bytes"] or memory["peak_reserved_bytes"] < memory["reserved_before_generation_bytes"]:
            errors.append("memory_peak_below_baseline")
        if memory["peak_reserved_bytes"] < memory["peak_allocated_bytes"]:
            errors.append("memory_reserved_below_allocated")
    return sorted(set(errors))


def timing_validation(result):
    errors = []
    timing = result.get("timing", {})
    for key in ("host_generation_ms", "gpu_generation_ms", "gpu_prefill_logits_ms",
                "gpu_generate_to_prefill_ms", "gpu_post_prefill_ms"):
        value = timing.get(key)
        if not finite_number(value) or value < 0 or (key != "gpu_post_prefill_ms" and value == 0):
            errors.append("invalid_timing_" + key)
    if errors:
        return errors
    if not math.isclose(timing["gpu_generate_to_prefill_ms"] + timing["gpu_post_prefill_ms"],
                        timing["gpu_generation_ms"], abs_tol=.05):
        errors.append("cuda_intervals_do_not_sum")
    if timing["gpu_prefill_logits_ms"] > timing["gpu_generate_to_prefill_ms"] + .05:
        errors.append("prefill_exceeds_prefix_interval")
    steps = result.get("actual_decode_forward_count")
    value = timing.get("gpu_ms_per_decode_forward")
    if steps == 0:
        if value is not None:
            errors.append("zero_decode_requires_null_ratio")
    elif type(steps) is not int or steps < 0 or not finite_number(value) or not math.isclose(
            value, timing["gpu_post_prefill_ms"] / steps, rel_tol=1e-8, abs_tol=1e-8):
        errors.append("decode_ratio_mismatch")
    return errors


def timing_condition(reference, records, repetitions):
    """Missing, failed or nonidentical repeats cannot enter primary latency."""
    reasons = []
    if reference is None or reference.get("status") != "ok":
        reasons.append("reference_not_valid")
    if type(repetitions) is not int or repetitions <= 0:
        reasons.append("repetition_count_not_fixed")
        repetitions = 0
    expected = set(range(repetitions))
    actual = [r.get("repetition") for r in records if r is not None]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        reasons.append("repetition_scope_incomplete_or_duplicate")
    valid = [r for r in records if r and r.get("status") == "ok" and not r.get("audit_errors")]
    if len(valid) != repetitions:
        reasons.append("failed_missing_or_invalid_repetition")
    tokens = (reference or {}).get("result", {}).get("generated_token_ids")
    mismatches = [r.get("repetition") for r in valid if r.get("result", {}).get("generated_token_ids") != tokens]
    if mismatches:
        reasons.append("generated_tokens_differ")
    summary = numeric_summary([r.get("result", {}).get("timing", {}).get("host_generation_ms") for r in valid])
    if summary["n"] != repetitions:
        reasons.append("invalid_or_missing_time")
    eligible = not reasons
    return {"primary_eligible": eligible, "exclusion_reasons": sorted(set(reasons)),
            "mismatched_repetitions": mismatches, "valid_repetitions": len(valid),
            "expected_repetitions": repetitions, "reference_only_time_summary": summary,
            "primary_time_summary": summary if eligible else None}


def safe_child(root, name):
    path = (Path(root) / name).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Artifact path escapes root")
    return path


def audit_run(config_path, run_dir, allow_unscored=False, scorer=None):
    config_path, run_dir = Path(config_path).resolve(), Path(run_dir).resolve()
    config = read_json(config_path)
    config_hash = sha256(config_path)
    issues = []
    def problem(code, **details):
        issues.append({"code": code, **details})
    rows = [json.loads(line) for line in (run_dir / "inputs.jsonl").read_text().splitlines() if line.strip()]
    tasks = config["experiment_a"]["tasks"]
    per_half = config["experiment_a"]["samples_per_half"]
    expected_inputs = len(tasks) * per_half * 2
    if len(rows) != expected_inputs or len({x["id"] for x in rows}) != len(rows):
        problem("input_scope_mismatch", actual=len(rows), expected=expected_inputs)
    for task in tasks:
        for group in ("short", "long"):
            count = sum(x["task"] == task and x["length_group"] == group for x in rows)
            if count != per_half:
                problem("input_group_count_mismatch", task=task, group=group, count=count)
    for row in rows:
        if row["input_token_count"] != len(row["input_ids"]) or token_hash(row["input_ids"]) != row["input_token_ids_sha256"]:
            problem("input_token_hash_mismatch", id=row["id"])
        if row["input_token_count"] + row["max_new_tokens"] > config["experiment_a"]["max_input_plus_output_tokens"]:
            problem("context_limit_exceeded", id=row["id"])
        if row["task"] not in tasks or row["max_new_tokens"] != tasks[row["task"]]["max_new_tokens"]:
            problem("input_task_limit_mismatch", id=row["id"])
    source_path = ROOT / "experiment_a/source_manifest.json"
    source_hash = sha256(source_path) if source_path.exists() else None
    if not source_path.exists():
        problem("source_manifest_missing")
    else:
        files = read_json(source_path).get("files", {})
        if not files:
            problem("source_manifest_empty")
        for name, digest in files.items():
            path = safe_child(ROOT, name)
            if not path.is_file() or sha256(path) != digest:
                problem("source_hash_mismatch", path=name)
    decision_path = run_dir / "repetition_decision.json"
    decision = read_json(decision_path) if decision_path.exists() else {}
    repetitions = decision.get("repetitions")
    if type(repetitions) is not int or repetitions <= 0:
        problem("repetition_decision_missing_or_invalid")
        repetitions = 0

    if scorer is None:
        try:
            scorer = OfficialScorer()
        except RuntimeError as exc:
            if not allow_unscored:
                raise
            problem("official_scoring_unavailable", detail=str(exc))

    try:
        from experiment_a.prepare_inputs import validate_map, select_half_samples
        map_manifest = read_json(run_dir / "input_maps/manifest.json")
        prep = read_json(run_dir / "preparation.json")
        manifest = read_json(run_dir / "input_manifest.json")
        selected_ids = [x["id"] for x in rows]
        for label, artifact in (("preparation", prep), ("input_manifest", manifest)):
            if artifact.get("config_sha256") != config_hash or artifact.get("inputs_sha256") != sha256(run_dir / "inputs.jsonl") or artifact.get("selected_ids") != selected_ids:
                problem("input_preparation_identity_mismatch", artifact=label)
        if prep.get("input_maps_manifest_sha256") != sha256(run_dir / "input_maps/manifest.json"):
            problem("input_map_manifest_hash_mismatch")
        if map_manifest.get("status") != "passed" or map_manifest.get("ordered_ids") != selected_ids:
            problem("input_map_manifest_scope_mismatch")
        reproduced_ids = []
        for task in tasks:
            selected = select_half_samples([c for c in manifest["candidates"] if c["task"] == task],
                                           per_half, config["experiment_a"]["selection_salt"], task)
            reproduced_ids += [task + "__" + c["source_id"] for c in selected]
        if reproduced_ids != selected_ids:
            problem("frozen_selection_not_reproducible")
        for row in rows:
            if canonical_hash(row["raw_source"]) != row["source_record_sha256"]:
                problem("source_record_hash_mismatch", id=row["id"])
            path = safe_child(run_dir, row.get("input_map_path", "input_maps/" + row["id"] + ".json.gz"))
            entry = map_manifest["files"][path.name]
            if sha256(path) != entry["sha256"] or path.stat().st_size != entry["bytes"]:
                problem("input_map_hash_mismatch", id=row["id"])
            with gzip.open(path, "rt", encoding="utf-8") as f:
                validate_map(json.load(f), row)
    except Exception as exc:
        problem("input_mapping_audit_failed", detail=str(exc))

    from kv_trace import validate_trace_file
    record_paths = {}
    results, timings, scores, condition_details = [], [], [], []
    expected_paths = set()
    source_identities, runtime_hashes = set(), set()

    def load_record(row, method, kind, repetition):
        rel = f"records/{kind}/{method}/rep_{repetition:02d}/{row['id']}.json"
        expected_paths.add(rel)
        path = run_dir / rel
        if not path.exists():
            problem("record_missing", path=rel)
            return None
        try:
            record = read_json(path)
        except (ValueError, OSError) as exc:
            problem("record_unreadable", path=rel, detail=str(exc))
            return None
        errors = []
        expected = {"run_id": config["experiment_a"]["run_id"], "id": row["id"], "task": row["task"],
                    "source_id": row["source_id"], "method": method, "kind": kind, "repetition": repetition,
                    "input_token_count": row["input_token_count"], "input_token_ids_sha256": row["input_token_ids_sha256"],
                    "config_sha256": config_hash, "source_manifest_sha256": source_hash,
                    "input_row_sha256": canonical_hash(row)}
        for key, value in expected.items():
            if record.get(key) != value:
                errors.append("identity_" + key)
        try:
            order_path = safe_child(run_dir, record["order_manifest_path"])
            order = read_json(order_path)
            if sha256(order_path) != record["order_manifest_sha256"]:
                errors.append("order_manifest_hash_mismatch")
            for key in ("run_id", "kind", "method", "repetition", "config_sha256", "source_manifest_sha256"):
                if order.get(key) != expected[key]:
                    errors.append("order_identity_" + key)
            ids = order["input_ids"]
            index = record["execution_order"]
            if len(ids) != len(set(ids)) or type(index) is not int or index < 0 or index >= len(ids) or ids[index] != row["id"]:
                errors.append("record_execution_order_mismatch")
        except (KeyError, ValueError, OSError, TypeError) as exc:
            errors.append("order_manifest_invalid:" + str(exc))
        source_identities.add(record.get("source_manifest_sha256"))
        runtime_hashes.add(record.get("runtime_sha256"))
        if not record.get("runtime_sha256"):
            errors.append("runtime_identity_missing")
        if record.get("status") == "ok":
            result = record.get("result", {})
            errors.extend(output_validation(result, row, config))
            if kind in ("reference", "trace"):
                errors.extend(cache_validation(result, row, method, config))
            if kind == "timing":
                errors.extend(timing_validation(result))
        else:
            problem("execution_failed", path=rel, status=record.get("status"), error=record.get("error"))
        if errors:
            problem("record_validation_failed", path=rel, errors=errors)
        record["audit_errors"] = sorted(set(errors))
        record["artifact_path"] = rel
        record_paths[rel] = sha256(path)
        return record

    for row in rows:
        for method in METHODS:
            reference = load_record(row, method, "reference", 0)
            trace = load_record(row, method, "trace", 0)
            repeated = [load_record(row, method, "timing", repetition) for repetition in range(repetitions)]
            ref_ok = bool(reference and reference.get("status") == "ok" and not reference["audit_errors"])
            ref_result = reference.get("result", {}) if reference else {}
            trace_ok = bool(trace and trace.get("status") == "ok" and not trace["audit_errors"])
            trace_matches = False
            if trace_ok:
                try:
                    result = trace["result"]
                    meta = result["retained_position_trace"]
                    path = safe_child(run_dir, meta["path"])
                    if sha256(path) != meta["sha256"] or path.stat().st_size != meta["bytes"]:
                        raise ValueError("Trace file hash/size mismatch")
                    if meta.get("trace_code_sha256") != sha256(ROOT / "kv_trace.py"):
                        raise ValueError("Trace instrumentation code hash mismatch")
                    payload = validate_trace_file(path, expected_input_length=row["input_token_count"],
                        expected_method=method, expected_identity=meta["identity"],
                        expected_generated_token_ids=result["generated_token_ids"], expected_cache=result["kv"]["prefill"])
                    if payload["layer_count"] != 32 or payload["stored_head_count"] != 8:
                        raise ValueError("Trace model layout differs")
                    identity = meta["identity"]
                    if identity.get("question_id") != row["id"] or identity.get("input_token_ids_sha256") != row["input_token_ids_sha256"] or identity.get("method") != method:
                        raise ValueError("Trace identity differs from row")
                    trace_matches = ref_ok and result["generated_token_ids"] == ref_result.get("generated_token_ids")
                    if not trace_matches:
                        problem("trace_output_differs_from_reference", id=row["id"], method=method)
                except Exception as exc:
                    trace_ok = False
                    problem("trace_audit_failed", id=row["id"], method=method, detail=str(exc))
            quality = None
            if ref_ok and scorer:
                try:
                    quality = scorer.score(row["task"], ref_result["prediction"], row["answers"])
                except Exception as exc:
                    problem("scoring_failed", id=row["id"], method=method, detail=str(exc))
            scored_outputs = {}
            for record in [reference, trace, *repeated]:
                if record and record.get("status") == "ok" and not record.get("audit_errors") and scorer:
                    result = record["result"]
                    digest = token_hash(result["generated_token_ids"])
                    if digest not in scored_outputs:
                        try:
                            item = scorer.score(row["task"], result["prediction"], row["answers"])
                            scored_outputs[digest] = item
                            scores.append({"id": row["id"], "task": row["task"], "method": method,
                                           "output_sha256": digest, "prediction": result["prediction"], **item})
                        except Exception as exc:
                            problem("variant_scoring_failed", id=row["id"], method=method, detail=str(exc))
            valid_reference = reference if ref_ok else None
            tc = timing_condition(valid_reference, repeated, repetitions)
            if repetitions == 0:
                tc["primary_eligible"] = False
                tc["primary_time_summary"] = None
            if not tc["primary_eligible"]:
                problem("latency_primary_excluded", id=row["id"], method=method, reasons=tc["exclusion_reasons"])
            for rep, record in enumerate(repeated):
                result = record.get("result", {}) if record else {}
                timings.append({"task": row["task"], "id": row["id"], "method": method,
                    "repetition": rep, "status": record.get("status") if record else "missing",
                    "validation_errors": record.get("audit_errors") if record else [],
                    "output_matches_reference": bool(ref_ok and result.get("generated_token_ids") == ref_result.get("generated_token_ids")),
                    "condition_primary_eligible": tc["primary_eligible"],
                    "generated_token_count": result.get("generated_token_count"),
                    "termination_reason": result.get("termination_reason"), **result.get("timing", {})})
            kv = ref_result.get("kv", {})
            mem = ref_result.get("gpu_memory", {}) or {}
            pre, final = kv.get("prefill", {}), kv.get("final_executed_forward", {})
            primary = tc["primary_time_summary"] or {}
            condition = {"task": row["task"], "source_id": row["source_id"], "id": row["id"], "method": method,
                "length_group": row["length_group"], "input_tokens": row["input_token_count"],
                "question_or_instruction": row.get("input", row.get("question", "")),
                "input_sha256": row["input_token_ids_sha256"], "reference_status": reference.get("status") if reference else "missing",
                "reference_valid": ref_ok, "reference_validation_errors": reference.get("audit_errors") if reference else [],
                "prediction": ref_result.get("prediction"), "reference_answers": row["answers"],
                "metric": TASK_METRICS[row["task"]], "score_0_100": quality["score_0_100"] if quality else None,
                "evaluation_text": quality["evaluation_text"] if quality else None,
                "generated_tokens": ref_result.get("generated_token_count"), "max_new_tokens": row["max_new_tokens"],
                "generated_non_special_tokens": ref_result.get("generated_non_special_token_count"),
                "prediction_characters": ref_result.get("prediction_character_count"),
                "termination_reason": ref_result.get("termination_reason"),
                "reached_output_limit": ref_result.get("generated_token_count") == row["max_new_tokens"],
                "decode_forwards": ref_result.get("actual_decode_forward_count"),
                "prefill_logical_bytes": pre.get("logical_bytes"), "prefill_storage_bytes": pre.get("unique_tensor_storage_bytes"),
                "final_logical_bytes": final.get("logical_bytes"), "final_storage_bytes": final.get("unique_tensor_storage_bytes"),
                "baseline_allocated_bytes": mem.get("allocated_before_generation_bytes"),
                "baseline_reserved_bytes": mem.get("reserved_before_generation_bytes"),
                "peak_allocated_bytes": mem.get("peak_allocated_bytes"), "peak_reserved_bytes": mem.get("peak_reserved_bytes"),
                "peak_allocated_increment_bytes": mem.get("peak_allocated_increment_bytes"),
                "primary_latency_eligible": tc["primary_eligible"], "latency_exclusion_reasons": tc["exclusion_reasons"],
                "timing_valid_repetitions": tc["valid_repetitions"], "timing_expected_repetitions": repetitions,
                "latency_median_ms": primary.get("median"), "latency_iqr_ms": primary.get("iqr"),
                "latency_mean_ms": primary.get("mean"), "latency_stddev_ms": primary.get("stddev"),
                "reference_only_latency_median_ms": tc["reference_only_time_summary"]["median"],
                "trace_valid": trace_ok, "trace_matches_reference": trace_matches,
                "trace_path": (trace or {}).get("result", {}).get("retained_position_trace", {}).get("path"),
                "input_map_path": row.get("input_map_path"), "human_status": "pending",
                "causal_explanation_status": "not_established"}
            results.append(condition)
            condition_details.append({"id": row["id"], "method": method, **tc})

    by_key = {(x["id"], x["method"]): x for x in results}
    for item in results:
        full = by_key.get((item["id"], "FullKV"), {})
        for output, a, b, mode in (
            ("score_difference_vs_fullkv", "score_0_100", "score_0_100", "subtract"),
            ("speedup_vs_fullkv", "latency_median_ms", "latency_median_ms", "reverse_ratio"),
            ("prefill_kv_ratio_vs_fullkv", "prefill_logical_bytes", "prefill_logical_bytes", "ratio"),
            ("peak_allocated_difference_vs_fullkv", "peak_allocated_bytes", "peak_allocated_bytes", "subtract")):
            left, right = item.get(a), full.get(b)
            valid = item["reference_valid"] and full.get("reference_valid") and finite_number(left) and finite_number(right)
            if not valid:
                item[output] = None
            elif mode == "subtract":
                item[output] = left - right
            elif mode == "ratio":
                item[output] = left / right if right else None
            else:
                item[output] = right / left if left else None
    summaries = []
    for task in tasks:
        for method in METHODS:
            for group in ("all", "short", "long"):
                selected = [x for x in results if x["task"] == task and x["method"] == method
                            and (group == "all" or x["length_group"] == group)]
                summary = {"task": task, "metric": TASK_METRICS[task], "method": method, "length_group": group,
                           "expected_n": 2 * per_half if group == "all" else per_half,
                           "reference_valid_n": sum(x["reference_valid"] for x in selected),
                           "primary_latency_n": sum(x["primary_latency_eligible"] for x in selected),
                           "input_ids": [x["id"] for x in selected], "human_review_status": "pending",
                           "execution_status_counts": {s: sum(x["reference_status"] == s for x in selected)
                                                       for s in sorted({x["reference_status"] for x in selected})}}
                for field in ("score_0_100", "latency_median_ms", "prefill_logical_bytes", "peak_allocated_bytes",
                              "generated_tokens", "score_difference_vs_fullkv", "speedup_vs_fullkv"):
                    summary[field] = numeric_summary([x[field] for x in selected if x["reference_valid"]])
                summary["paired_score_ids"] = [x["id"] for x in selected if x["score_difference_vs_fullkv"] is not None]
                summary["paired_latency_ids"] = [x["id"] for x in selected if x["speedup_vs_fullkv"] is not None]
                summaries.append(summary)

    unexpected = sorted(path.relative_to(run_dir).as_posix() for kind in ("reference", "trace", "timing")
                        for path in (run_dir / "records" / kind).glob("*/*/*.json")
                        if path.relative_to(run_dir).as_posix() not in expected_paths)
    if unexpected:
        problem("unexpected_records", paths=unexpected)
    if source_identities != {source_hash}:
        problem("mixed_source_identities", values=sorted(str(x) for x in source_identities))
    persisted_runtime_hashes = {sha256(path) for path in run_dir.rglob("*.json") if "runtime" in path.name.lower()}
    if runtime_hashes - persisted_runtime_hashes:
        problem("runtime_artifact_missing", hashes=sorted(str(x) for x in runtime_hashes - persisted_runtime_hashes))

    tables = run_dir / "tables"
    save_csv(tables / "all_conditions.csv", results)
    save_csv(tables / "raw_timing.csv", timings)
    save_csv(tables / "scored_outputs.csv", scores)
    review_path = tables / "review_template.csv"
    if not review_path.exists():
        save_csv(review_path, [{"task": x["task"], "id": x["id"], "method": x["method"],
            "prediction": x["prediction"], "reference_answers": x["reference_answers"],
            "human_status": "pending", "reviewer": "", "required_facts": "", "source_evidence": "",
            "reason": "", "unsupported_additions": "", "important_omissions": "", "code_tests_performed": "",
            "second_reviewer": "", "second_review_status": "", "hypothesis": "", "limitations": ""} for x in results])
    save_json(tables / "task_summary.json", [x for x in summaries if x["length_group"] == "all"])
    save_json(tables / "length_summary.json", [x for x in summaries if x["length_group"] != "all"])
    save_json(tables / "condition_timing_audit.json", condition_details)
    audit = {"schema_version": 1, "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(),
             "run_id": config["experiment_a"]["run_id"], "config_sha256": config_hash,
             "source_manifest_sha256": source_hash, "input_count": len(rows), "condition_count": len(results),
             "expected_reference": expected_inputs * 5, "valid_reference": sum(x["reference_valid"] for x in results),
             "expected_trace": expected_inputs * 5, "valid_matching_trace": sum(x["trace_valid"] and x["trace_matches_reference"] for x in results),
             "repetitions": repetitions, "expected_timing": expected_inputs * 5 * repetitions,
             "primary_latency_conditions": sum(x["primary_latency_eligible"] for x in results),
             "official_scores": sum(x["score_0_100"] is not None for x in results),
             "scoring": scorer.provenance if scorer else None, "issues": issues,
             "collection_audit_passed": not issues, "human_review_status": "pending",
             "causal_explanation_status": "not_established", "study_complete": False,
             "record_hashes": record_paths, "runtime_hashes": sorted(str(x) for x in runtime_hashes)}
    save_json(run_dir / "audits/audit.json", audit)
    # This analysis-time inventory excludes operational files that the parent
    # batch will update after analysis returns. The final batch inventory is
    # created separately, after its completion status and receipts are written.
    manifest_path = run_dir / "audits/file_hashes.json"
    text = ["# Experiment A results", "", f"Run: `{audit['run_id']}`.", "",
            f"Collection audit: {'PASSED' if audit['collection_audit_passed'] else 'INCOMPLETE / FAILED'}. "
            "Human correctness review is pending; causal mechanisms have not been established.", "",
            "| Task | Method | Quality n | Mean score (0–100) | Timing n | Mean of per-input median time (ms) |",
            "|---|---|---:|---:|---:|---:|"]
    def fmt(v):
        return "N/A" if v is None else f"{v:.3f}"
    for item in summaries:
        if item["length_group"] == "all":
            text.append(f"| {item['task']} | {item['method']} | {item['score_0_100']['n']}/{item['expected_n']} | "
                        f"{fmt(item['score_0_100']['mean'])} | {item['primary_latency_n']}/{item['expected_n']} | "
                        f"{fmt(item['latency_median_ms']['mean'])} |")
    text += ["", "QA F1, ROUGE-L and code edit similarity are separate metrics and are not averaged across tasks.",
             "The short/long groups contain different inputs; this is not an isolated causal length experiment.",
             "Timing excludes model/tokenizer setup, input transfer, scoring and trace I/O. Output lengths and termination reasons are in the tables.",
             "Peak allocated/reserved memory describes PyTorch tensors/allocator, not total device memory. Prefill KV is the matched budget; decode KV grows.",
             "", "Files: `tables/all_conditions.csv`, `tables/raw_timing.csv`, `tables/task_summary.json`, "
             "`tables/length_summary.json`, `tables/scored_outputs.csv`, `tables/review_template.csv`, `audits/audit.json`.",
             "", "No old experiment answers, scores or human labels are used. Error and missing records remain explicit."]
    (run_dir / "RESULTS.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    (run_dir / "README.md").write_text(
        "# Experiment A artifact index\n\n"
        "Start with [results](RESULTS.md) and [collection audit](audits/audit.json). "
        "Human correctness and causal interpretation remain pending.\n\n"
        "- [Frozen inputs](inputs.jsonl) and [selection manifest](input_manifest.json).\n"
        "- [All conditions](tables/all_conditions.csv), [raw timing](tables/raw_timing.csv), "
        "and [scored output variants](tables/scored_outputs.csv).\n"
        "- [Task summaries](tables/task_summary.json) and [short/long summaries](tables/length_summary.json).\n"
        "- [Human review worksheet](tables/review_template.csv). Existing annotations are never overwritten.\n"
        "- Input/source mappings are in `input_maps/`; actual per-head retained positions are in `traces/`.\n"
        "- [Analysis-time file hashes](audits/file_hashes.json) cover the files present at analysis, excluding mutable batch status/logs and the final inventory. "
        "The batch writes the authoritative `artifact_hashes.json` after completion.\n",
        encoding="utf-8")
    excluded_paths = {"audits/file_hashes.json", "batch_status.json", ".batch.lock", "artifact_hashes.json"}
    files, excluded_present = {}, []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(run_dir).as_posix()
        if relative in excluded_paths or relative.startswith("batch_logs/") or path.name.endswith(".tmp"):
            excluded_present.append(relative)
        else:
            files[relative] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    save_json(manifest_path, {"algorithm": "sha256", "scope": "analysis-time artifact inventory",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope_note": "Includes current analysis and experiment artifacts; excludes mutable batch operational files. "
                      "The parent batch produces authoritative artifact_hashes.json after completion status and receipts are final.",
        "excluded_self": "audits/file_hashes.json", "excluded_paths": sorted(excluded_paths),
        "excluded_prefixes": ["batch_logs/"], "excluded_filename_suffixes": [".tmp"],
        "excluded_present": excluded_present, "files": files})
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--allow-unscored", action="store_true")
    args = parser.parse_args(argv)
    audit = audit_run(args.config, args.run_dir, args.allow_unscored)
    print(json.dumps({k: audit[k] for k in ("run_id", "collection_audit_passed", "valid_reference",
          "valid_matching_trace", "primary_latency_conditions", "human_review_status")}, indent=2))
    return 0 if audit["collection_audit_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
