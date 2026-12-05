#!/usr/bin/env python3
"""Audit saved calibrated/main results offline; never import ML or run inference."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from score_pilot import load_official_metric, reference_max_f1

ROOT = Path(__file__).resolve().parent
METHODS = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")
CAPACITIES = {"snapkv": 128, "pyramidkv": 117, "adakv": 128, "headkv": 120}
RUNTIME_FIELDS = ("python", "packages", "all_installed_packages", "cuda_build", "driver",
                  "gpu_name", "gpu_compute_capability")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def token_hash(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def kv_check(row, method):
    pre = row["kv"]["prefill"]
    final = row["kv"]["final_executed_forward"]
    for label, snapshot in (("prefill", pre), ("final", final)):
        layers = snapshot["layers"]
        require(len(layers) == 32, f"{method}: {label} layer count")
        total = 0
        for i, layer in enumerate(layers):
            require(layer["layer_index"] == i and layer["stored_head_count"] == 8,
                    f"{method}: {label} layer/head layout")
            lengths = layer["head_lengths"]
            require(len(lengths) == 8 and all(type(n) is int and n > 0 for n in lengths),
                    f"{method}: {label} head lengths")
            for name in ("key", "value"):
                tensor = layer[name]
                require(tensor["dtype"] == "torch.bfloat16", f"{method}: {label} KV dtype")
                elements = 1
                for size in tensor["shape"]:
                    elements *= size
                require(elements == sum(lengths) * 128, f"{method}: {label} KV shape")
                require(tensor["logical_bytes"] == elements * 2, f"{method}: {label} KV bytes")
                total += tensor["logical_bytes"]
        require(total == snapshot["logical_bytes"] == snapshot["unique_tensor_storage_bytes"],
                f"{method}: {label} logical/storage discrepancy")
    decode = row["actual_decode_forward_count"]
    require(decode == row["generated_token_count"] - 1, f"{method}: decode count")
    require(final["logical_bytes"] - pre["logical_bytes"] == decode * 131072,
            f"{method}: decode storage growth")
    for before, after in zip(pre["layers"], final["layers"]):
        require(after["head_lengths"] == [n + decode for n in before["head_lengths"]],
                f"{method}: per-head decode growth")
    if method == "FullKV":
        require(pre["logical_bytes"] == row["input_token_count"] * 131072,
                "FullKV does not retain the full input")
    else:
        require(abs(pre["logical_bytes"] / 16777216 - 1) <= 0.005,
                f"{method}: prefill budget outside 16 MiB +/-0.5%")


def audit_phase(root, folder, phase):
    main = phase == "main"
    config_path = folder / "FullKV.protocol.json"
    config = read_json(config_path)
    version = "main-3-ice-1" if main else "calibration-3-ice-1"
    require(config["protocol_version"] == version, f"{phase}: unexpected protocol")
    require(config["execution"]["method_order"] == list(METHODS), f"{phase}: method order")
    require({m: config["methods"][m]["max_capacity_prompt"] for m in CAPACITIES} == CAPACITIES,
            f"{phase}: adopted capacity parameters changed")
    inputs_path = root / config["inputs"]["main_input_tokens_file" if main else "pilot_input_tokens_file"]
    inputs = read_rows(inputs_path)
    count = 92 if main else 10
    require(len(inputs) == count, f"{phase}: wrong input count")
    expected = {row["id"]: row for row in inputs}
    require(len(expected) == count, f"{phase}: duplicate input IDs")
    frozen = {r["id"]: r for r in read_rows(root / "preparation/input_manifest.jsonl")}
    ids_file = "eligible_ids.json" if main else "pilot_ids.json"
    require(list(expected) == read_json(root / "preparation" / ids_file)["ids"],
            f"{phase}: frozen IDs/order changed")
    for row in inputs:
        require(token_hash(row["input_ids"]) == row["input_token_ids_sha256"]
                == frozen[row["id"]]["input_token_ids_sha256"], f"{phase}: input token hash")
        require(len(row["input_ids"]) == row["input_token_count"]
                == frozen[row["id"]]["input_token_count"], f"{phase}: input token length")
        require(row["input_token_count"] + 64 <= 8192, f"{phase}: context limit")
    data_path = root / "data/multifieldqa_en.jsonl"
    require(sha(data_path) == config["sources"]["dataset_sha256"], f"{phase}: dataset hash")
    refs = {row["_id"]: row["answers"] for row in read_rows(data_path)}
    metric = load_official_metric(root / "vendor/LongBench/LongBench/metrics.py")
    scoring = read_json(folder / "scoring/comparison.json")
    require(scoring["requested_scope_scoring_complete"], f"{phase}: scoring incomplete")
    require(scoring["capacity_checks_passed"], f"{phase}: scoring capacity check failed")
    require(scoring["execution_checks_passed"], f"{phase}: execution/scoring check failed")
    scored_questions = {q["id"]: q for q in scoring["questions"]}
    require(set(scored_questions) == set(expected), f"{phase}: scoring IDs differ")
    evidence = {str(inputs_path.relative_to(root)): sha(inputs_path)}
    summaries, runtime_values = {}, []
    runtime_lock = read_json(root / "ice/runtime_lock.json")
    for method in METHODS:
        protocol = folder / f"{method}.protocol.json"
        require(sha(protocol) == sha(config_path), f"{phase}/{method}: mixed protocol snapshots")
        rows = read_rows(folder / f"{method}.jsonl")
        require(len(rows) == count and [r["id"] for r in rows] == list(expected),
                f"{phase}/{method}: missing/duplicate/reordered result")
        meta = read_json(folder / f"{method}.meta.json")
        require(meta["status"] == "ok" and meta["completed_count"] == count,
                f"{phase}/{method}: incomplete metadata")
        require(meta["runner_sha256"] == sha(root / "run_pilot.py"), f"{phase}/{method}: runner source drift")
        runtime = {k: meta["runtime"][k] for k in RUNTIME_FIELDS}
        require(runtime == {k: runtime_lock[k] for k in RUNTIME_FIELDS},
                f"{phase}/{method}: runtime differs from frozen environment")
        runtime_values.append({"runtime": runtime,
                               "model_config": meta["actual_model_config"],
                               "generation_config": meta["actual_generation_config"],
                               "weights": meta["weights"]})
        for row in rows:
            exp = expected[row["id"]]
            require(row["status"] == "ok" and row.get("error") is None, f"{phase}/{method}: result error")
            require(row["method"] == method and row["run_kind"] == ("main" if main else "initial"),
                    f"{phase}/{method}: wrong scope")
            require(row["protocol_sha256"] == sha(config_path), f"{phase}/{method}: result protocol hash")
            require(row["model_revision"] == config["model"]["revision"]
                    and row["factory_commit"] == config["sources"]["factory_commit"],
                    f"{phase}/{method}: source revisions")
            require(row["input_token_ids_sha256"] == exp["input_token_ids_sha256"]
                    and row["input_token_count"] == exp["input_token_count"], f"{phase}/{method}: result inputs")
            tokens = row["generated_token_ids"]
            require(len(tokens) == row["generated_token_count"] and 1 <= len(tokens) <= 64,
                    f"{phase}/{method}: output count")
            eos = tokens[-1] in (128001, 128009)
            require((eos and row["termination_reason"] == "eos") or
                    (not eos and len(tokens) == 64 and row["termination_reason"] == "length_limit"),
                    f"{phase}/{method}: stop reason")
            kv_check(row, method)
            require(reference_max_f1(row["prediction"], refs[row["id"]], metric)
                    == scored_questions[row["id"]]["methods"][method]["qa_f1"],
                    f"{phase}/{method}: per-question F1 mismatch")
        average = round(100 * sum(reference_max_f1(r["prediction"], refs[r["id"]], metric) for r in rows) / count, 2)
        require(average == scoring["method_summaries"][method]["official_mean_f1_percent"],
                f"{phase}/{method}: saved F1 mismatch")
        if not main:
            repeat = read_rows(folder / f"{method}.repeat.jsonl")
            by_id = {r["id"]: r for r in rows}
            require([r["pilot_order"] for r in repeat] == [1, 5, 10], f"{method}: repeat subset")
            require(sha(folder / f"{method}.repeat.protocol.json") == sha(config_path), f"{method}: repeat protocol")
            repeat_meta = read_json(folder / f"{method}.repeat.meta.json")
            require(repeat_meta["status"] == "ok" and repeat_meta["completed_count"] == 3,
                    f"{method}: repeat metadata")
            require({k: repeat_meta["runtime"][k] for k in RUNTIME_FIELDS} == runtime,
                    f"{method}: repeat runtime")
            for row in repeat:
                require(row["status"] == "ok" and row["run_kind"] == "repeat"
                        and row["generated_token_ids"] == by_id[row["id"]]["generated_token_ids"],
                        f"{method}: repeat token mismatch")
                kv_check(row, method)
        summaries[method] = {"count": count, "official_mean_f1_percent": average,
                             "stops": dict(Counter(r["termination_reason"] for r in rows)),
                             "empty_predictions": sum(not r["prediction"].strip() for r in rows),
                             "prefill_kv_mib_range": [min(r["kv"]["prefill"]["logical_bytes"] for r in rows) / 2**20,
                                                      max(r["kv"]["prefill"]["logical_bytes"] for r in rows) / 2**20]}
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            evidence[str(path.relative_to(folder.parent))] = sha(path)
    return {"status": "passed", "methods": summaries, "human_labels_status": "pending"}, evidence, runtime_values


def audit(root, run_dir):
    state = read_json(run_dir / "batch_status.json")
    require(state.get("status") == "completed", "Experiment batch is not completed")
    manifest = read_json(run_dir / "result_manifest.json")
    excluded = {"batch_status.json", "batch_status.json.tmp", ".lock", "result_manifest.json"}
    actual = {str(path.relative_to(run_dir)): sha(path) for path in sorted(run_dir.rglob("*"))
              if path.is_file() and path.name not in excluded}
    require(actual == manifest, "Completed result manifest differs from saved files")
    prep = read_json(root / "preparation/preparation_manifest.json")
    for name, expected in prep["payload_sha256"].items():
        require(sha(root / "preparation" / name) == expected, "Frozen preparation hash mismatch: " + name)
    phases, evidence, runtimes = {}, {}, []
    for phase in ("calibration", "main"):
        report, hashes, runtime = audit_phase(root, run_dir / phase, phase)
        phases[phase] = report
        evidence.update(hashes)
        runtimes += runtime
    require(all(r == runtimes[0] for r in runtimes), "Runtime changed across phases")
    cross_phase = compare_overlapping_questions(run_dir)
    return {"status": "passed" if cross_phase["passed"] else "passed_with_review_flags",
            "scope": "offline integrity, scoring and measured KV audit; no inference",
            "calibration_initial_answers": 50, "calibration_repeat_answers": 15, "main_answers": 460,
            "completed_result_manifest_verified": True,
            "phases": phases, "evidence_sha256": evidence,
            "cross_phase_consistency": cross_phase,
            "limitations": ["Human correctness labels and failure causes are not established by this audit.",
                            "KV byte budgets exclude model weights, temporary tensors and auxiliary metadata.",
                            "Runtime/source matching does not guarantee every other machine produces identical outputs."]}


def compare_overlapping_questions(run_dir):
    """Join by question ID: main order is not calibration/pilot order."""
    matches, issues = 0, []
    for method in METHODS:
        calibration = read_rows(run_dir / "calibration" / f"{method}.jsonl")
        main = {r["id"]: r for r in read_rows(run_dir / "main" / f"{method}.jsonl")}
        for row in calibration:
            other = main[row["id"]]
            tokens_equal = row["generated_token_ids"] == other["generated_token_ids"]
            before, after = row["kv"]["prefill"], other["kv"]["prefill"]
            bytes_equal = all(before[k] == after[k] for k in ("logical_bytes", "unique_tensor_storage_bytes"))
            heads_equal = [l["head_lengths"] for l in before["layers"]] == [l["head_lengths"] for l in after["layers"]]
            if tokens_equal and bytes_equal and heads_equal:
                matches += 1
            else:
                issues.append({"method": method, "id": row["id"], "token_ids_equal": tokens_equal,
                               "prefill_bytes_equal": bytes_equal, "prefill_head_lengths_equal": heads_equal})
    return {"expected_comparisons": 50, "matching_comparisons": matches,
            "passed": matches == 50 and not issues, "review_flags": issues,
            "note": "New-capacity calibration versus main, joined by ID; old nominal128 Pilot is not compared. A mismatch requires investigation, not an automatic causal or correctness label."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = audit(args.root.resolve(), args.run_dir.resolve())
    if args.output:
        text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.output.exists():
            require(json.loads(args.output.read_text()) == result, "Existing audit differs; choose a new output filename")
        else:
            args.output.write_text(text)
    print(json.dumps({"status": result["status"], "main_answers": result["main_answers"],
                      "human_labels_status": "pending", "output": str(args.output) if args.output else None}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        print(f"Offline audit failed: {type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(2)
