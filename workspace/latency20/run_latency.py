#!/usr/bin/env python3
"""Independent, resumable timing of the frozen 92-question Factory comparison.

No model is imported by --validate-only. GPU execution requires Slurm, the
original pilot runtime checks, and an exact match to the recorded main runtime.
This runner imports the audited loader and keeps the original generate() call,
generation configuration, and cache reset path.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_pilot as pilot
from ice.run_experiment import verify_runtime as verify_original_pilot_runtime

METHODS = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")
SCHEMA_VERSION = 1
TIMING_DEFINITIONS = {
    "gpu_prefill_logits_ms": "CUDA event immediately before first model forward to event immediately after first forward returns; includes prefill, compression, and logits; excludes first-token argmax; TTFT proxy only",
    "gpu_generate_to_prefill_ms": "CUDA event immediately before generate to event immediately after first model forward returns; includes generate preparation and prefill/logits; TTFT proxy only",
    "gpu_generation_ms": "CUDA event immediately before generate to event immediately after generate returns; stream elapsed timeline including GPU idle gaps, not summed kernel-active time",
    "gpu_post_prefill_ms": "First-forward-return event to generate-return event; includes first-token selection and all subsequent decoding, selection, and stop handling",
    "gpu_ms_per_generated_token": "gpu_generation_ms / generated_token_count; includes prefill; not pure decode time per token",
    "gpu_ms_per_decode_forward": "gpu_post_prefill_ms / actual_decode_forward_count, null when zero; includes first-token selection and tail handling; not a pure per-forward kernel measure",
    "host_generation_ms": "Host perf_counter before generation start event record through device synchronization after generation end event; excludes model/input setup and result extraction",
    "host_prefill_dispatch_ms": "Unsynchronized host perf_counter from timing start to first forward-return hook; enqueue/dispatch proxy, not completed prefill wall time or end-to-end TTFT",
    "host_ms_per_generated_token": "host_generation_ms / generated_token_count; includes prefill",
}


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def immutable_json(path, value):
    """Commit a complete file atomically and refuse to replace any prior file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # O_EXCL semantics without a partially visible final file.
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        Path(temporary).unlink(missing_ok=True)


def unique_json_object(pairs):
    """Reject keys that collide after JSON converts them to strings."""
    result = {}
    for key, value in pairs:
        pilot.require(key not in result, f"Ambiguous duplicate JSON identity key: {key!r}")
        result[key] = value
    return result


def same_or_create(path, value):
    # Model config dictionaries use integer id2label keys; JSON stores object
    # keys as strings and tuples as arrays. Compare both identities in that
    # persisted representation, including across separate worker processes.
    expected = json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False),
                          object_pairs_hook=unique_json_object)
    if Path(path).exists():
        saved = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_json_object)
        # Canonical JSON also distinguishes booleans from numeric values,
        # unlike Python dictionary equality (where True == 1).
        canonical = {"sort_keys": True, "ensure_ascii": False, "allow_nan": False, "separators": (",", ":")}
        pilot.require(json.dumps(saved, **canonical) == json.dumps(expected, **canonical),
                      f"Immutable identity differs: {path}")
    else:
        immutable_json(path, expected)


def untraced(config):
    result = copy.deepcopy(config)
    result.setdefault("diagnostics", {})["retained_positions"] = False
    return result


def verify_manifest(path, config_path, baseline_dir):
    manifest = pilot.load_json(path)
    files = manifest.get("files")
    pilot.require(isinstance(files, dict) and files, "Source manifest requires a nonempty files mapping.")
    protocol = manifest.get("protocol", {})
    pilot.require(protocol.get("repetitions") == 20 and protocol.get("warmups") == 3,
                  "The frozen latency protocol requires 20 repetitions and three excluded warmups.")
    required = {"latency20/run_latency.py", "run_pilot.py", "kv_trace.py", "ice/runtime_lock.json", "ice/run_experiment.py",
                "preparation_main/main_inputs.jsonl", "preparation_main/main_preparation_manifest.json",
                "factory_audit.json"}
    for resolved in (Path(config_path).resolve(), Path(baseline_dir).resolve() / "runtime.json",
                     *(Path(baseline_dir).resolve() / "main" / f"{m}.jsonl" for m in METHODS)):
        pilot.require(resolved.is_relative_to(ROOT), "Config and baseline must be inside the project root.")
        required.add(resolved.relative_to(ROOT).as_posix())
    pilot.require(required <= files.keys(), "Manifest omits essential files: " + ", ".join(sorted(required - files.keys())))
    for name, digest in files.items():
        source = ROOT / pilot.safe_relative(name)
        pilot.require(source.is_file() and pilot.file_sha256(source) == digest, f"Frozen source/input differs: {name}")
    return manifest, pilot.file_sha256(path)


def question_order(rows, repetition, orders=None):
    """Same deterministic length-spread permutation for all methods in a round."""
    pilot.require(len(rows) == 92, "Question order requires the frozen 92 rows.")
    if orders is not None:
        ids = orders[str(repetition)]
        by_id = {row["id"]: row for row in rows}
        pilot.require(len(ids) == len(set(ids)) == 92 and set(ids) == set(by_id), "Frozen question schedule differs from the 92 inputs.")
        return [by_id[identity] for identity in ids]
    # Deterministic helper used only in schedule unit tests. Production reads
    # the complete order explicitly frozen in the parent manifest.
    return [rows[(37 * index + 17 * repetition) % 92] for index in range(92)]


def warmup_rows(rows):
    return [rows[0], rows[len(rows) // 2], rows[-1]]


def read_baseline(baseline_dir, method, rows):
    path = Path(baseline_dir) / "main" / f"{method}.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    by_id = {record["id"]: record for record in records}
    pilot.require(len(records) == len(by_id) == 92 and set(by_id) == {row["id"] for row in rows}, "Archived baseline scope changed.")
    for row in rows:
        prior = by_id[row["id"]]
        pilot.require(prior["status"] == "ok" and prior["method"] == method, "Archived baseline did not succeed.")
        pilot.require(prior["input_token_ids_sha256"] == row["input_token_ids_sha256"], "Archived baseline input changed.")
    return by_id


def validate_output(result, baseline, config):
    tokens = result["generated_token_ids"]
    pilot.require(tokens and all(type(token) is int and token >= 0 for token in tokens), "Invalid generated token IDs.")
    pilot.require(result["generated_token_count"] == len(tokens), "Output token count differs.")
    pilot.require(len(tokens) <= config["generation"]["max_new_tokens"], "Output exceeds maximum generation length.")
    pilot.require(result["termination_token_id"] == tokens[-1], "Termination token differs.")
    pilot.require(result["forward_count"] == len(tokens) and result["actual_decode_forward_count"] == len(tokens) - 1,
                  "Forward counts differ from greedy generation.")
    eos = tokens[-1] in config["generation"]["eos_token_id"]
    pilot.require(eos or len(tokens) == config["generation"]["max_new_tokens"], "Unexpected stop condition.")
    pilot.require(result["termination_reason"] == ("eos" if eos else "length_limit"), "Wrong stop reason.")
    pilot.require(tokens == baseline["generated_token_ids"], "Output differs from the archived original trace run.")
    if "generated_token_ids_sha256" in result:
        pilot.require(result["generated_token_ids_sha256"] == pilot.token_hash(tokens), "Output token hash differs.")


def validate_timing(record):
    timing = record["timing"]
    pilot.require(set(timing) == set(TIMING_DEFINITIONS), "Incomplete or unexpected timing fields.")
    generated, decode = record["generated_token_count"], record["actual_decode_forward_count"]
    for key, value in timing.items():
        if key == "gpu_ms_per_decode_forward" and decode == 0:
            pilot.require(value is None, "Zero-decode ratio must be null.")
        else:
            pilot.require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                          "Invalid saved timing value: " + key)
    for key in ("gpu_prefill_logits_ms", "gpu_generate_to_prefill_ms", "gpu_generation_ms", "host_generation_ms"):
        pilot.require(timing[key] > 0, "Primary timing must be positive: " + key)
    for key, numerator, denominator in (("gpu_ms_per_generated_token", "gpu_generation_ms", generated),
                                        ("host_ms_per_generated_token", "host_generation_ms", generated)):
        pilot.require(math.isclose(timing[key], timing[numerator] / denominator, rel_tol=1e-10), "Saved per-token metric differs.")
    if decode:
        pilot.require(math.isclose(timing["gpu_ms_per_decode_forward"], timing["gpu_post_prefill_ms"] / decode, rel_tol=1e-10),
                      "Saved per-decode metric differs.")
    else:
        pilot.require(timing["gpu_ms_per_decode_forward"] is None, "Zero-decode ratio must be null.")
    pilot.require(timing["gpu_prefill_logits_ms"] <= timing["gpu_generate_to_prefill_ms"] + 0.01
                  and timing["gpu_generate_to_prefill_ms"] <= timing["gpu_generation_ms"] + 0.01,
                  "Timing boundaries are inconsistent.")
    pilot.require(math.isclose(timing["gpu_generate_to_prefill_ms"] + timing["gpu_post_prefill_ms"],
                               timing["gpu_generation_ms"], abs_tol=0.05), "CUDA event intervals do not sum.")


class TimingObserver:
    """Only host counters/shape reads and two first-forward events in the loop."""
    def __init__(self, torch, input_length, forward_start, prefill_end):
        self.torch = torch
        self.input_length = input_length
        self.forward_start = forward_start
        self.prefill_end = prefill_end
        self.forward_count = 0
        self.decode_forward_count = 0
        self.host_start = None
        self.host_prefill_dispatch_ms = None

    def before(self, module, args, kwargs):
        if self.forward_count == 0:
            self.forward_start.record()

    def after(self, module, args, kwargs, output):
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        pilot.require(ids is not None, "Timing hook cannot identify forward input.")
        length = ids.shape[-1]
        if self.forward_count == 0:
            self.prefill_end.record()
            self.host_prefill_dispatch_ms = (time.perf_counter() - self.host_start) * 1000
            pilot.require(length == self.input_length, "Prefill did not consume the complete frozen input.")
        else:
            pilot.require(length == 1, "Expected one-token decode forward.")
            self.decode_forward_count += 1
        self.forward_count += 1


def execute_timed(model, tokenizer, generation, row, config, method, torch):
    from transformers.cache_utils import DynamicCache
    pilot.require(not pilot.tracing_enabled(config), "Tracing is forbidden in the timed path.")
    for layer in model.model.layers:
        layer.self_attn.kv_seq_len = 0
        if hasattr(layer.self_attn, "kv_cluster"):
            del layer.self_attn.kv_cluster
    if method in pilot.ADAPTIVE_METHODS:
        from pyramidkv.pyramidkv_utils import DynamicCacheSplitHeadFlatten
        cache = DynamicCacheSplitHeadFlatten()
    else:
        cache = DynamicCache()
    inputs = torch.tensor([row["input_ids"]], dtype=torch.long, device="cuda:0")
    mask = torch.ones_like(inputs)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    start, forward_start, prefill_end, end = events
    # CUDA events are lazy. Materialize all four before either timing boundary.
    for event in events:
        event.record()
    torch.cuda.synchronize()
    observer = TimingObserver(torch, row["input_token_count"], forward_start, prefill_end)
    pre_hook = model.register_forward_pre_hook(observer.before, with_kwargs=True)
    post_hook = model.register_forward_hook(observer.after, with_kwargs=True)
    try:
        with torch.inference_mode():
            observer.host_start = time.perf_counter()
            start.record()
            output = model.generate(input_ids=inputs, attention_mask=mask, past_key_values=cache, generation_config=generation)
            end.record()
            torch.cuda.synchronize()
            host_ms = (time.perf_counter() - observer.host_start) * 1000
        # All validation, D2H copies, decoding, hashes, and file I/O follow timing.
        pilot.require(output.past_key_values is cache, "Generate replaced the fresh supplied cache.")
        sequence = output.sequences[0].tolist()
        pilot.require(sequence[:inputs.shape[1]] == row["input_ids"], "Generated input prefix changed.")
        tokens = sequence[inputs.shape[1]:]
        pilot.require(tokens and observer.forward_count == len(tokens), "Unexpected generated count.")
        eos = tokens[-1] in config["generation"]["eos_token_id"]
        pilot.require(eos or len(tokens) == config["generation"]["max_new_tokens"], "Unexpected generation termination.")
        total_ms = start.elapsed_time(end)
        post_ms = prefill_end.elapsed_time(end)
        timing = {"gpu_prefill_logits_ms": forward_start.elapsed_time(prefill_end),
                  "gpu_generate_to_prefill_ms": start.elapsed_time(prefill_end),
                  "gpu_generation_ms": total_ms, "gpu_post_prefill_ms": post_ms,
                  "gpu_ms_per_generated_token": total_ms / len(tokens),
                  "gpu_ms_per_decode_forward": post_ms / observer.decode_forward_count if observer.decode_forward_count else None,
                  "host_generation_ms": host_ms,
                  "host_prefill_dispatch_ms": observer.host_prefill_dispatch_ms,
                  "host_ms_per_generated_token": host_ms / len(tokens)}
        pilot.require(all(value is None or (math.isfinite(value) and value >= 0) for value in timing.values()), "Nonfinite/negative timing.")
        return {"prediction": tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                "generated_token_ids": tokens, "generated_token_ids_sha256": pilot.token_hash(tokens),
                "generated_token_count": len(tokens), "termination_reason": "eos" if eos else "length_limit",
                "termination_token_id": tokens[-1], "forward_count": observer.forward_count,
                "actual_decode_forward_count": observer.decode_forward_count, "cache_class": type(cache).__name__,
                "timing": timing}
    finally:
        pre_hook.remove()
        post_hook.remove()


def strict_runtime(config, baseline_run_dir=None):
    torch, runtime = pilot.runtime_preflight(config)
    lock = pilot.load_json(ROOT / "ice/runtime_lock.json")
    # Reuse the original main orchestrator's exact pilot-lock checks unchanged:
    # python, packages, CUDA build, driver, GPU name/architecture, and full pip list.
    verify_original_pilot_runtime(runtime, lock)
    # The pilot lock records the Nov 1 kernel (.49); the Nov 3 answer-quality
    # main run records kernel .64. Match the latter's full identity, including
    # platform and GPU memory, because those are the results being compared.
    baseline_run_dir = Path(baseline_run_dir) if baseline_run_dir is not None else ROOT / "runs/main_16mib_trace_20261103"
    main_runtime = pilot.load_json(baseline_run_dir / "runtime.json")
    actual, expected = pilot.runtime_identity(runtime), pilot.runtime_identity(main_runtime)
    differences = [key for key in expected if actual.get(key) != expected[key]]
    pilot.require(not differences, "Strict original main runtime identity differs: " + ", ".join(differences))
    pilot.require(runtime["visible_cuda_device_count"] == 1, "Exactly one visible CUDA device is required.")
    return torch, runtime


def verify_weight_receipt(args, config, prep, manifest_hash):
    receipt_path = args.run_dir / "weights_verified.json"
    receipt = pilot.load_json(receipt_path)
    pilot.require(receipt.get("source_manifest_sha256") == manifest_hash, "Weights receipt belongs to a different source manifest.")
    weights = receipt["weights"]
    pilot.require(weights["model_id"] == config["model"]["id"] and weights["revision"] == config["model"]["revision"], "Weights receipt model differs.")
    pilot.require(weights["manifest_sha256"] == pilot.file_sha256(args.model_manifest), "Trusted weight manifest changed.")
    trusted = pilot.load_json(args.model_manifest)
    index_name = "model.safetensors.index.json"
    index = pilot.load_json(args.model_path / index_name)
    pilot.require(set(weights["files"]) == {index_name, *index["weight_map"].values()}, "Weights receipt omits or adds model shards.")
    for name, entry in weights["files"].items():
        pilot.require(entry == trusted["files"][name], f"Weight receipt entry differs: {name}")
        path = args.model_path / pilot.safe_relative(name)
        pilot.require(path.stat().st_size == entry["size"], f"Weight file size changed since batch hash check: {name}")
    for name, digest in prep["model_metadata_file_sha256"].items():
        if name != "access_status.json":
            pilot.require(pilot.file_sha256(args.model_path / pilot.safe_relative(name)) == digest, f"Model metadata changed: {name}")
    return weights


def record_base(row, args, manifest_hash, runtime_hash, attempt_id):
    return {"schema_version": SCHEMA_VERSION, "method": args.method, "id": row["id"],
            "repetition": args.repetition if args.phase == "measure" else None,
            "input_token_count": row["input_token_count"], "input_token_ids_sha256": row["input_token_ids_sha256"],
            "evaluation_order": row["evaluation_order"], "source_manifest_sha256": manifest_hash,
            "provenance_sha256": manifest_hash, "runtime_identity_sha256": runtime_hash,
            "attempt_id": attempt_id, "slurm_job_id": os.environ["SLURM_JOB_ID"], "hostname": socket.gethostname()}


def validate_saved(record, row, args, manifest_hash, runtime_hash, baseline, config):
    pilot.require(record["id"] == row["id"] and record["method"] == args.method, "Saved identity differs.")
    pilot.require(record["source_manifest_sha256"] == manifest_hash and record["runtime_identity_sha256"] == runtime_hash,
                  "Saved provenance/runtime differs; start a new run.")
    pilot.require(record["provenance_sha256"] == manifest_hash, "Saved provenance digest differs.")
    pilot.require(record["input_token_ids_sha256"] == row["input_token_ids_sha256"]
                  and record["input_token_count"] == row["input_token_count"]
                  and record["evaluation_order"] == row["evaluation_order"], "Saved input differs.")
    expected_status = "ok" if args.phase == "measure" else "passed"
    pilot.require(record["status"] == expected_status, "Non-success file cannot be reused.")
    if args.phase == "measure":
        pilot.require(record["repetition"] == args.repetition, "Saved repetition differs.")
    validate_output(record, baseline, config)
    pilot.require(record.get("archived_output_match") is True, "Saved archived output check is absent.")
    if args.phase == "measure":
        validate_timing(record)
        expected_ref = (Path("validation") / args.method / (row["id"] + ".json")).as_posix()
        pilot.require(record["validation_ref"] == expected_ref, "Saved validation reference differs.")
        path = args.run_dir / expected_ref
        pilot.require(record["validation_sha256"] == pilot.file_sha256(path), "Saved validation file changed.")
        validation = pilot.load_json(path)
        pilot.require(validation["status"] == "passed" and validation["id"] == row["id"]
                      and validation["method"] == args.method and validation["source_manifest_sha256"] == manifest_hash
                      and validation["runtime_identity_sha256"] == runtime_hash, "Saved validation provenance differs.")
    else:
        pilot.require(record["cache_shape_check"] == "passed" and record.get("timed_output_match") is True, "Saved audit gate incomplete.")
        pilot.check_prefill_budget(record["kv"]["prefill"], config, args.method)
        validate_output(record["timed_validation"], baseline, config)
        validate_timing(record["timed_validation"])
        expected_trace = True if row["id"] in args.trace_ids else None
        pilot.require(record.get("traced_output_match") is expected_trace, "Saved representative trace gate differs.")
        if record.get("traced_output_match") is True:
            path = args.run_dir / pilot.safe_relative(record["trace_path"])
            pilot.require(record["trace_sha256"] == pilot.file_sha256(path), "Saved validation trace changed.")


def execute_scope(args, config, prep, rows, manifest_hash):
    pilot.require(os.environ.get("SLURM_JOB_ID"), "GPU inference requires a Slurm allocation.")
    torch, runtime = strict_runtime(config, args.baseline_run_dir)
    runtime_hash = canonical_hash(pilot.runtime_identity(runtime))
    weights = verify_weight_receipt(args, config, prep, manifest_hash)
    same_or_create(args.run_dir / "runtime_identity.json", pilot.runtime_identity(runtime))
    baseline = read_baseline(args.baseline_run_dir, args.method, rows)
    clean_config = untraced(config)
    prefix = Path("validation") / args.method if args.phase == "validate" else Path("records") / f"rep_{args.repetition:02d}" / args.method
    scope = f"{args.phase}-{args.method}" + (f"-rep_{args.repetition:02d}" if args.phase == "measure" else "")
    attempt_id = uuid.uuid4().hex
    attempt_dir = args.run_dir / "attempts" / scope / attempt_id
    attempt_dir.mkdir(parents=True, exist_ok=False)
    immutable_json(attempt_dir / "started.json", {"started_at": pilot.utc_now(), "scope": scope, "source_manifest_sha256": manifest_hash,
                   "runtime": runtime, "weights": weights, "slurm_job_id": os.environ["SLURM_JOB_ID"]})
    completed = {}
    ordered = rows if args.phase == "validate" else question_order(rows, args.repetition, args.question_orders)
    for row in ordered:
        path = args.run_dir / prefix / (row["id"] + ".json")
        if path.exists():
            record = pilot.load_json(path)
            validate_saved(record, row, args, manifest_hash, runtime_hash, baseline[row["id"]], config)
            completed[row["id"]] = record
    if len(completed) == len(rows):
        immutable_json(attempt_dir / "finished.json", {"status": "already_complete_verified", "count": len(rows), "finished_at": pilot.utc_now()})
        return 0
    model, tokenizer, generation = pilot.load_model(config, prep, args.method, args.model_path, torch)
    loaded = {"actual_model_config": model.config.to_dict(), "actual_generation_config": generation.to_dict(),
              "effective_method_parameters": config["methods"][args.method],
              "attention_forward_functions": sorted({layer.self_attn.forward.__func__.__module__ + "." + layer.self_attn.forward.__func__.__name__ for layer in model.model.layers})}
    if args.method == "headkv":
        loaded["head_capacity_table"] = model.model.layers[0].self_attn.config.head_capacity.tolist()
    same_or_create(args.run_dir / "loaded_models" / (args.method + ".json"), loaded)
    immutable_json(attempt_dir / "loaded.json", loaded)
    try:
        warmup_records = []
        for index, row in enumerate(warmup_rows(rows)):
            result = execute_timed(model, tokenizer, generation, row, clean_config, args.method, torch)
            validate_output(result, baseline[row["id"]], config)
            warmup_records.append({"warmup_index": index, "id": row["id"], "generated_token_ids_sha256": result["generated_token_ids_sha256"],
                                   "generated_token_count": result["generated_token_count"], "timing": result["timing"],
                                   "excluded_from_measurements": True})
        immutable_json(attempt_dir / "warmups.json", warmup_records)
        trace_ids = {row["id"] for row in warmup_rows(rows)}
        for position, row in enumerate(ordered):
            if row["id"] in completed:
                continue
            started_at = pilot.utc_now()
            base = record_base(row, args, manifest_hash, runtime_hash, attempt_id)
            try:
                if args.phase == "validate":
                    audited = pilot.execute_question(model, tokenizer, generation, row, clean_config, args.method, torch)
                    validate_output(audited, baseline[row["id"]], config)
                    timed = execute_timed(model, tokenizer, generation, row, clean_config, args.method, torch)
                    validate_output(timed, baseline[row["id"]], config)
                    validate_timing(timed)
                    traced_match, trace_path, trace_digest = None, None, None
                    if row["id"] in trace_ids:
                        trace_path = (Path("validation_traces") / args.method / f"{row['id']}-{attempt_id}.json.gz").as_posix()
                        (args.run_dir / trace_path).parent.mkdir(parents=True, exist_ok=True)
                        traced = pilot.execute_question(model, tokenizer, generation, row, config, args.method, torch,
                            trace_path=args.run_dir / trace_path, trace_record_identity=pilot.trace_identity(row, args.method, config, "latency_validation"))
                        validate_output(traced, baseline[row["id"]], config)
                        traced_match = True
                        trace_digest = pilot.file_sha256(args.run_dir / trace_path)
                    result = {**base, **audited, "generated_token_ids_sha256": pilot.token_hash(audited["generated_token_ids"]),
                              "status": "passed", "archived_output_match": True, "timed_output_match": True,
                              "traced_output_match": traced_match, "trace_path": trace_path, "trace_sha256": trace_digest,
                              "timed_validation": timed, "timing_excluded_from_main": True}
                else:
                    validation_ref = (Path("validation") / args.method / (row["id"] + ".json")).as_posix()
                    validation = pilot.load_json(args.run_dir / validation_ref)
                    pilot.require(validation["status"] == "passed" and validation["source_manifest_sha256"] == manifest_hash
                                  and validation["runtime_identity_sha256"] == runtime_hash, "Corresponding validation gate missing/different.")
                    timed = execute_timed(model, tokenizer, generation, row, clean_config, args.method, torch)
                    validate_output(timed, baseline[row["id"]], config)
                    validate_timing(timed)
                    result = {**base, **timed, "status": "ok", "archived_output_match": True,
                              "validation_ref": validation_ref, "validation_sha256": pilot.file_sha256(args.run_dir / validation_ref),
                              "execution_position": position}
                result.update(started_at=started_at, finished_at=pilot.utc_now())
                immutable_json(args.run_dir / prefix / (row["id"] + ".json"), result)
                completed[row["id"]] = result
                print(json.dumps({"phase": args.phase, "method": args.method, "repetition": args.repetition,
                                  "completed": len(completed), "id": row["id"], "status": result["status"]}), flush=True)
            except Exception as error:
                immutable_json(attempt_dir / f"error-{row['id']}.json", {**base, "status": "error", "started_at": started_at,
                    "finished_at": pilot.utc_now(), "error": {"type": type(error).__name__, "message": str(error)},
                    "diagnostics": getattr(error, "pilot_diagnostics", None)})
                raise
        verify_manifest(args.manifest, args.config, args.baseline_run_dir)
        immutable_json(attempt_dir / "finished.json", {"status": "ok", "count": len(completed), "finished_at": pilot.utc_now()})
        return 0
    except Exception as error:
        immutable_json(attempt_dir / "failed.json", {"status": "error", "count": len(completed), "finished_at": pilot.utc_now(),
                       "error": {"type": type(error).__name__, "message": str(error)}})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "ice/main_config.json")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline-run-dir", type=Path, default=ROOT / "runs/main_16mib_trace_20261103")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--phase", choices=("validate", "measure"), required=True)
    parser.add_argument("--repetition", type=int)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--model-manifest", type=Path, default=ROOT / "model_weights_manifest.json")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    args.run_dir = args.run_dir.resolve()
    pilot.require(args.run_dir.parent == (ROOT / "runs").resolve(), "Run must be directly inside project runs/.")
    pilot.require(args.run_dir != args.baseline_run_dir.resolve(), "Cannot write the archived original run.")
    pilot.require(args.warmups == 3, "Warmup count is frozen at three per process.")
    pilot.require((args.phase == "validate" and args.repetition is None) or
                  (args.phase == "measure" and args.repetition is not None and 0 <= args.repetition < 20), "Invalid phase/repetition.")
    config, prep, rows = pilot.validate_artifacts(args.config)
    args.trace_ids = {row["id"] for row in warmup_rows(rows)}
    pilot.require(config["protocol_version"] == "main-3-ice-1" and tuple(config["execution"]["method_order"]) == METHODS,
                  "Expected the unchanged main comparison protocol.")
    pilot.require(pilot.tracing_enabled(config), "Source config must remain the original traced config.")
    manifest, manifest_hash = verify_manifest(args.manifest, args.config, args.baseline_run_dir)
    args.question_orders = manifest["protocol"].get("question_orders")
    pilot.require(isinstance(args.question_orders, dict) and set(args.question_orders) == {str(i) for i in range(20)},
                  "Manifest must freeze all 20 complete question orders.")
    for repetition in range(20):
        question_order(rows, repetition, args.question_orders)
    read_baseline(args.baseline_run_dir, args.method, rows)
    if args.validate_only:
        print(json.dumps({"status": "static_validation_passed", "source_manifest_sha256": manifest_hash,
                          "question_count": len(rows), "method": args.method, "phase": args.phase,
                          "repetition": args.repetition, "timing_definitions": TIMING_DEFINITIONS}))
        return 0
    pilot.require(args.model_path is not None, "--model-path is required for GPU execution.")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    same_or_create(args.run_dir / "latency_source_manifest.json", manifest)
    same_or_create(args.run_dir / "timing_definitions.json", TIMING_DEFINITIONS)
    scope = f"{args.phase}-{args.method}-{args.repetition}"
    with (args.run_dir / f".{scope}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return execute_scope(args, config, prep, rows, manifest_hash)


if __name__ == "__main__":
    raise SystemExit(main())
