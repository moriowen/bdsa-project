#!/usr/bin/env python3
"""Audit frozen token maps and retained-position traces offline, without ML imports.

This gate can run after calibration, before main starts. The complete experiment
audit separately checks official F1, measured budgets and the final file manifest.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from kv_trace import validate_trace_file
from prepare_main_inputs import frozen_sources, load_main_inputs
from prepare_trace_inputs import render_with_spans
from run_pilot import file_sha256, token_hash, trace_identity, validate_saved_trace

ROOT = Path(__file__).resolve().parent
METHODS = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")
MAP_VERSIONS = {"transformers": "4.44.2", "tokenizers": "0.19.1"}
REQUIRED_SOURCES = ("run_pilot.py", "kv_trace.py", "prepare_trace_inputs.py", "audit_trace_experiment.py",
                    "ice/calibration_config.json", "ice/main_config.json", "preparation/preparation_manifest.json",
                    "preparation/pilot_ids.json", "preparation/pilot_inputs.jsonl",
                    "preparation_main/main_preparation_manifest.json", "preparation_main/main_inputs.jsonl")


def require(condition, message):
    if not condition:
        raise ValueError("Trace audit: " + message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def safe_path(base, name):
    relative = Path(name)
    require(not relative.is_absolute() and ".." not in relative.parts, "unsafe evidence filename")
    path = base / relative
    require(path.resolve().is_relative_to(base.resolve()), "evidence resolves outside its directory")
    return path


def source_check(root, run_dir):
    hashes = read_json(run_dir / "source_hashes.json")
    require(isinstance(hashes, dict) and set(REQUIRED_SOURCES) <= set(hashes), "source manifest is incomplete")
    for name, checksum in hashes.items():
        require(file_sha256(safe_path(root, name)) == checksum, "current source/input changed: " + name)
        require(file_sha256(safe_path(run_dir / "sources", name)) == checksum,
                "saved source/input changed: " + name)
    return hashes


def audit_input_maps(root, run_dir, main_rows, data, template, provenance):
    folder = run_dir / "input_maps"
    manifest = read_json(folder / "manifest.json")
    ids = [row["id"] for row in main_rows]
    require(len(ids) == len(set(ids)) == 92, "expected exactly 92 frozen input maps")
    require(manifest.get("schema_version") == 1 and manifest.get("status") == "passed", "map manifest status/schema")
    require(manifest.get("question_count") == 92 and manifest.get("ordered_ids") == ids, "map manifest IDs/count/order")
    require(manifest.get("sources") == provenance, "map source provenance changed")
    require(manifest.get("tokenizer_versions") == MAP_VERSIONS, "map tokenizer versions changed")
    require(manifest.get("script_sha256") == file_sha256(root / "prepare_trace_inputs.py"), "map script source changed")
    files = manifest["files"]
    require(set(files) == {item_id + ".json.gz" for item_id in ids}, "map manifest filenames differ")
    require({path.name for path in folder.glob("*.json.gz")} == set(files), "missing or unexpected input maps")
    evidence = {"input_maps/manifest.json": file_sha256(folder / "manifest.json")}
    for row in main_rows:
        name, item_id = row["id"] + ".json.gz", row["id"]
        entry = files[name]
        path = safe_path(folder, name)
        require(entry.get("question_id") == item_id and entry.get("input_token_ids_sha256") == row["input_token_ids_sha256"],
                item_id + ": map manifest input identity")
        require(type(entry.get("bytes")) is int and entry["bytes"] == path.stat().st_size
                and entry.get("sha256") == file_sha256(path), item_id + ": map file hash/size")
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            mapping = json.load(stream)
        require(mapping.get("schema_version") == 1 and mapping.get("question_id") == item_id, item_id + ": map identity/schema")
        require(mapping.get("input_token_ids_sha256") == row["input_token_ids_sha256"]
                and mapping.get("input_token_count") == row["input_token_count"]
                and mapping.get("evaluation_order") == row["evaluation_order"], item_id + ": map frozen input mismatch")
        source = data[item_id]
        require(mapping.get("context") == source["context"] and mapping.get("question") == source["input"],
                item_id + ": map original text differs")
        text = mapping["formatted_prompt"]
        content, content_spans = render_with_spans(template, source)
        start = text.find(content)
        require(start >= 0 and text.find(content, start + 1) == -1, item_id + ": prompt text ambiguous or changed")
        spans = [{**span, "start": span["start"] + start, "end": span["end"] + start} for span in content_spans]
        require(mapping["formatted_source_spans"] == spans, item_id + ": original-source positions differ")
        tokens = mapping["tokens"]
        require(len(tokens) == row["input_token_count"] and [token["token_id"] for token in tokens] == row["input_ids"],
                item_id + ": map token sequence differs")
        require(token_hash([token["token_id"] for token in tokens]) == row["input_token_ids_sha256"],
                item_id + ": map token hash differs")
        previous_start = 0
        for position, token in enumerate(tokens):
            require(type(token.get("position")) is int and token["position"] == position
                    and isinstance(token.get("token_piece"), str), item_id + ": invalid token position/piece")
            offset = token["formatted_char_span"]
            require(isinstance(offset, list) and len(offset) == 2 and all(type(n) is int for n in offset),
                    item_id + ": invalid character span")
            lo, hi = offset
            require(0 <= lo <= hi <= len(text) and lo >= previous_start, item_id + ": character span outside prompt/order")
            previous_start = lo
            require(token["text"] == text[lo:hi], item_id + ": token text differs from character span")
            overlaps = []
            for span in spans:
                left, right = max(lo, span["start"]), min(hi, span["end"])
                if left < right:
                    relative = [left - span["start"], right - span["start"]]
                    require(source[span["field"]][relative[0]:relative[1]] == text[left:right],
                            item_id + ": original substring mismatch")
                    overlaps.append({"field": span["field"], "char_span": relative})
            require(token["source_spans"] == overlaps, item_id + ": token/source intersections differ")
        evidence["input_maps/" + name] = entry["sha256"]
    return {"status": "passed", "question_count": 92, "manifest_sha256": evidence["input_maps/manifest.json"],
            "frozen_token_ids_verified": True, "original_text_and_character_spans_verified": True,
            "source_provenance": provenance}, evidence


def compare_baseline(current, baseline, phase, stem):
    require(baseline.get("status") == "ok" and baseline.get("error") is None,
            phase + "/" + stem + ": baseline contains unsuccessful answer")
    require((baseline.get("id"), baseline.get("method"), baseline.get("run_kind")) ==
            (current["id"], current["method"], current["run_kind"]), "baseline answer identity mismatch")
    before, after = baseline["kv"]["prefill"], current["kv"]["prefill"]
    checks = {"generated_token_ids_equal": current["generated_token_ids"] == baseline["generated_token_ids"],
              "input_identity_equal": all(current[key] == baseline[key] for key in ("input_token_count", "input_token_ids_sha256")),
              "prefill_bytes_equal": all(before[key] == after[key] for key in ("logical_bytes", "unique_tensor_storage_bytes")),
              "prefill_head_lengths_equal": [layer["head_lengths"] for layer in before["layers"]] ==
                                            [layer["head_lengths"] for layer in after["layers"]]}
    require(all(checks.values()), phase + "/" + stem + "/" + current["id"] + ": baseline equivalence failed: " +
            ", ".join(name for name, passed in checks.items() if not passed))
    return {"phase": phase, "artifact_stem": stem, "method": current["method"], "question_id": current["id"],
            "input_token_ids_sha256": current["input_token_ids_sha256"],
            "generated_token_ids_sha256": token_hash(current["generated_token_ids"]), **checks}


def audit_traces(root, run_dir, phases=("calibration", "main"), baseline_run_dir=None):
    """Return a checked report; raise ValueError on missing, mixed or corrupt data."""
    root, run_dir = Path(root).resolve(), Path(run_dir).resolve()
    phases = tuple(phases)
    require(phases in (("calibration",), ("calibration", "main")), "invalid phase scope")
    baseline_run_dir = Path(baseline_run_dir).resolve() if baseline_run_dir is not None else None
    if baseline_run_dir is not None:
        require(baseline_run_dir != run_dir, "baseline must be an independent retired run")
    hashes = source_check(root, run_dir)
    main_rows, data, provenance = load_main_inputs(root)
    _, _, _, _, template, _ = frozen_sources(root)
    maps, evidence = audit_input_maps(root, run_dir, main_rows, data, template, provenance)
    evidence["source_hashes.json"] = file_sha256(run_dir / "source_hashes.json")
    main_by_id = {row["id"]: row for row in main_rows}
    pilot_rows = read_rows(root / "preparation/pilot_inputs.jsonl")
    require(len(pilot_rows) == 10 and [row["id"] for row in pilot_rows] ==
            read_json(root / "preparation/pilot_ids.json")["ids"], "calibration input IDs/order")
    for order, row in enumerate(pilot_rows, 1):
        require(row["pilot_order"] == order and row["id"] in main_by_id, "calibration input order/subset")
        require(all(row[key] == main_by_id[row["id"]][key] for key in
                    ("input_ids", "attention_mask", "input_token_count", "input_token_ids_sha256")),
                "calibration inputs differ from frozen main inputs")
    reports, baseline_checks, baseline_hashes, total_traces = {}, [], {}, 0
    for phase in phases:
        folder = run_dir / phase
        config_path = root / "ice" / (phase + "_config.json")
        config, protocol_hash = read_json(config_path), file_sha256(config_path)
        require(config.get("diagnostics", {}).get("retained_positions") is True, phase + ": tracing is not enabled")
        require(config["execution"]["method_order"] == list(METHODS), phase + ": method set/order differs")
        inputs = main_rows if phase == "main" else pilot_rows
        reports[phase] = {"status": "passed", "initial_answers": 0, "repeat_answers": 0, "methods": {}}
        for method in METHODS:
            initial = None
            for repeat in ((False, True) if phase == "calibration" else (False,)):
                stem = method + (".repeat" if repeat else "")
                expected = [row for row in inputs if row["pilot_order"] in (1, 5, 10)] if repeat else inputs
                result_path, meta_path = folder / (stem + ".jsonl"), folder / (stem + ".meta.json")
                rows, meta = read_rows(result_path), read_json(meta_path)
                require([row["id"] for row in rows] == [row["id"] for row in expected], phase + "/" + stem + ": row IDs/count/order")
                trace_folder = folder / "traces" / method / stem
                require({path.name for path in trace_folder.glob("*.json.gz")} ==
                        {row["id"] + ".json.gz" for row in expected}, phase + "/" + stem + ": missing or unexpected canonical trace files")
                require(meta.get("status") == "ok" and meta.get("completed_count") == len(expected)
                        and meta.get("error_count") == 0 and meta.get("error") is None, phase + "/" + stem + ": incomplete metadata")
                require(meta.get("result_sha256") == file_sha256(result_path), phase + "/" + stem + ": result checksum")
                require(meta.get("runner_sha256") == hashes["run_pilot.py"]
                        and meta.get("trace_code_sha256") == hashes["kv_trace.py"], phase + "/" + stem + ": runner/trace source drift")
                require(meta.get("requested_ids") == [row["id"] for row in expected], phase + "/" + stem + ": requested scope differs")
                saved_protocol = folder / (stem + ".protocol.json")
                require(file_sha256(saved_protocol) == protocol_hash
                        and meta.get("protocol") == {"config": config, "sha256": protocol_hash}, phase + "/" + stem + ": mixed protocol")
                run_kind = "repeat" if repeat else ("main" if phase == "main" else "initial")
                require(meta.get("method") == method and meta.get("run_kind") == run_kind, phase + "/" + stem + ": metadata identity")
                old = None
                if baseline_run_dir is not None:
                    baseline_path = baseline_run_dir / phase / (stem + ".jsonl")
                    old = read_rows(baseline_path)
                    require([row["id"] for row in old] == [row["id"] for row in expected], phase + "/" + stem + ": baseline IDs/count/order")
                    baseline_hashes[phase + "/" + stem + ".jsonl"] = file_sha256(baseline_path)
                for index, (row, exp) in enumerate(zip(rows, expected)):
                    label = phase + "/" + stem + "/" + exp["id"]
                    require(row.get("status") == "ok" and row.get("error") is None and row.get("method") == method
                            and row.get("run_kind") == run_kind and row.get("cache_shape_check") == "passed", label + ": unsuccessful/mixed record")
                    require(all(row.get(key) == exp[key] for key in ("id", "pilot_order", "input_token_count", "input_token_ids_sha256")),
                            label + ": frozen input identity differs")
                    if phase == "main":
                        require(row.get("evaluation_order") == exp["evaluation_order"], label + ": main evaluation order differs")
                    require(row.get("protocol_sha256") == protocol_hash and row.get("model_revision") == config["model"]["revision"]
                            and row.get("factory_commit") == config["sources"]["factory_commit"], label + ": protocol/model/code differs")
                    tokens = row["generated_token_ids"]
                    require(isinstance(tokens, list) and 1 <= len(tokens) <= config["generation"]["max_new_tokens"]
                            and all(type(token) is int and token >= 0 for token in tokens), label + ": generated tokens invalid")
                    require(row.get("generated_token_count") == row.get("forward_count") == len(tokens)
                            and row.get("actual_decode_forward_count") == len(tokens) - 1, label + ": generation counts differ")
                    eos = tokens[-1] in config["generation"]["eos_token_id"]
                    require(row.get("termination_token_id") == tokens[-1]
                            and row.get("termination_reason") == ("eos" if eos else "length_limit")
                            and (eos or len(tokens) == config["generation"]["max_new_tokens"]), label + ": invalid generation termination")
                    validate_saved_trace(row, exp, config, folder, stem, expected_code_sha256=hashes["kv_trace.py"])
                    trace = row["retained_position_trace"]
                    path = folder / trace["path"]
                    payload = validate_trace_file(path, expected_input_length=exp["input_token_count"], expected_method=method,
                                                  expected_identity=trace_identity(exp, method, config, stem),
                                                  expected_generated_token_ids=tokens, expected_cache=row["kv"]["prefill"])
                    model = meta["actual_model_config"]
                    require(payload["layer_count"] == model["num_hidden_layers"]
                            and payload["stored_head_count"] == model["num_key_value_heads"]
                            and payload["query_head_count"] == model["num_attention_heads"], label + ": model layout differs")
                    require(all(trace.get(key) == payload[key] for key in ("layer_count", "stored_head_count", "retained_prompt_positions")),
                            label + ": trace summary differs")
                    require(trace.get("decode_appended_positions_per_head") == len(tokens) - 1, label + ": appended-token summary differs")
                    if repeat:
                        before = initial[row["id"]]
                        require(tokens == before["generated_token_ids"] and row["kv"]["prefill"] == before["kv"]["prefill"],
                                label + ": repeated answer/cache differs")
                    if old is not None:
                        baseline_checks.append(compare_baseline(row, old[index], phase, stem))
                    evidence[str(path.relative_to(run_dir))] = trace["sha256"]
                    total_traces += 1
                if not repeat:
                    initial = {row["id"]: row for row in rows}
                reports[phase]["repeat_answers" if repeat else "initial_answers"] += len(rows)
                reports[phase]["methods"][stem] = {"answers": len(rows), "all_traces_verified": True}
                for path in (result_path, meta_path, saved_protocol):
                    evidence[str(path.relative_to(run_dir))] = file_sha256(path)
    require(total_traces == (65 if phases == ("calibration",) else 525), "wrong total trace count")
    return {"schema_version": 1, "status": "passed", "scope": "offline frozen-input, token-map and retained-position audit; no inference",
            "trace_count": total_traces, "input_maps": maps, "phases": reports, "evidence_sha256": evidence,
            "baseline_comparison": {"status": "passed" if baseline_run_dir is not None else "not_requested",
                                    "comparison_count": len(baseline_checks), "source_file_sha256": baseline_hashes,
                                    "checks": baseline_checks},
            "limitations": ["Token offsets were produced by the pinned tokenizer and checked against frozen IDs and source substrings; this audit does not retokenize.",
                            "Retaining or discarding an evidence token does not establish the cause of an answer error.",
                            "Human correctness labels and causal interventions remain unverified.",
                            "Timing and GPU peaks include diagnostic overhead; retained KV bytes exclude that overhead."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("calibration", "all"), default="all")
    parser.add_argument("--baseline-run-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = audit_traces(ROOT, args.run_dir, ("calibration",) if args.phase == "calibration" else ("calibration", "main"),
                              baseline_run_dir=args.baseline_run_dir)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        report = {"schema_version": 1, "status": "failed", "error_type": type(error).__name__, "error": str(error)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"status": report["status"], "output": str(args.output), "trace_count": report.get("trace_count")}))
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
