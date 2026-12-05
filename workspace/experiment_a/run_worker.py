#!/usr/bin/env python3
"""One isolated-method worker for new Experiment A records.

This module is importable without torch. It never reads previous experiment
answers. Model execution requires an allocated Linux CUDA Slurm worker.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_pilot as pilot
from latency20.run_latency import execute_timed, validate_timing

METHODS = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")
KINDS = ("reference", "trace", "probe", "timing", "prefill")
SCHEMA_VERSION = 1


class BudgetError(ValueError):
    pass


class IntegrityError(ValueError):
    pass


def failure_status(error, oom_type=()):
    """Distinguish protocol assertions from errors raised by model execution."""
    if isinstance(error, BudgetError):
        return "budget_failed"
    if isinstance(error, oom_type):
        return "oom"
    if isinstance(error, IntegrityError):
        return "integrity_failed"
    if isinstance(error, ValueError):
        tb = error.__traceback__
        while tb and tb.tb_next:
            tb = tb.tb_next
        if tb:
            code = tb.tb_frame.f_code
            if code.co_name == "require" and Path(code.co_filename).resolve() in (ROOT / "run_pilot.py", ROOT / "kv_trace.py"):
                return "integrity_failed"
    return "error"


def verify_preparation(prep, inputs_path, config_path):
    if prep.get("inputs_sha256") != pilot.file_sha256(inputs_path):
        raise IntegrityError("Prepared input payload hash differs from preparation manifest")
    if prep.get("config_sha256") != pilot.file_sha256(config_path):
        raise IntegrityError("Prepared configuration hash differs from worker configuration")


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def immutable_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def same_or_create(path, value):
    if Path(path).exists():
        pilot.require(canonical_hash(pilot.load_json(path)) == canonical_hash(value),
                      f"Frozen identity differs: {path}")
    else:
        immutable_json(path, value)


def safe_identity(value):
    pilot.require(isinstance(value, str) and value and Path(value).name == value
                  and value not in (".", ".."), f"Unsafe record identity: {value!r}")
    return value


def record_path(run_dir, kind, method, repetition, identity):
    return Path(run_dir) / "records" / safe_identity(kind) / safe_identity(method) / f"rep_{repetition:02d}" / (safe_identity(identity) + ".json")


def row_config(config, row, trace=False):
    result = copy.deepcopy(config)
    task = result["experiment_a"]["tasks"][row["task"]]
    pilot.require(row["max_new_tokens"] == task["max_new_tokens"], "Row output limit differs from frozen task setting")
    result["generation"]["max_new_tokens"] = task["max_new_tokens"]
    result.setdefault("diagnostics", {})["retained_positions"] = bool(trace)
    return result


def validate_rows(rows, config):
    pilot.require(rows and len({row["id"] for row in rows}) == len(rows), "Input IDs are empty or duplicated")
    for row in rows:
        safe_identity(row["id"])
        pilot.require(row["task"] in config["experiment_a"]["tasks"], "Unknown task")
        ids = row["input_ids"]
        pilot.require(isinstance(ids, list) and ids and all(type(i) is int and i >= 0 for i in ids), "Invalid input IDs")
        pilot.require(len(ids) == row["input_token_count"] and pilot.token_hash(ids) == row["input_token_ids_sha256"], "Input token identity differs")
        cfg = row_config(config, row)
        pilot.require(len(ids) + cfg["generation"]["max_new_tokens"] <= config["experiment_a"]["max_input_plus_output_tokens"], "Input plus output exceeds fixed context limit")


def verify_sources(path):
    manifest = pilot.load_json(path)
    pilot.require(isinstance(manifest.get("files"), dict) and manifest["files"], "Source manifest requires files mapping")
    required = {"run_pilot.py", "kv_trace.py", "latency20/run_latency.py", "experiment_a/run_worker.py",
                "vendor/KVCache-Factory/pyramidkv/pyramidkv_utils.py", "vendor/KVCache-Factory/pyramidkv/llama_model.py"}
    pilot.require(required <= set(manifest["files"]), "Source manifest omits worker dependencies")
    for relative, digest in manifest["files"].items():
        if isinstance(digest, dict):
            digest = digest["sha256"]
        source = ROOT / pilot.safe_relative(relative)
        pilot.require(source.is_file() and pilot.file_sha256(source) == digest, f"Frozen source differs: {relative}")
    return pilot.file_sha256(path)


def check_budget(snapshot, config, method):
    pilot.require(isinstance(snapshot, dict) and len(snapshot.get("layers", [])) == 32, "Expected all 32 KV layers")
    for layer in snapshot["layers"]:
        pilot.require(layer.get("stored_head_count") == 8 and len(layer.get("head_lengths", [])) == 8, "Expected eight native KV heads")
        pilot.require(all(layer[name]["dtype"] == "torch.bfloat16" for name in ("key", "value")), "KV dtype must be BF16")
    if method == "FullKV":
        return {"status": "passed", "policy": "uncompressed", "target_bytes": None}
    target = config["compression_common"]["prefill_kv_target_bytes"]
    tolerance = config["compression_common"]["prefill_kv_relative_tolerance"]
    for name in ("logical_bytes", "unique_tensor_storage_bytes"):
        value = snapshot.get(name)
        if type(value) is not int or abs(value - target) > target * tolerance:
            raise BudgetError(f"{method}: prefill {name}={value}, target={target}, tolerance={tolerance}")
    return {"status": "passed", "target_bytes": target, "relative_tolerance": tolerance,
            "logical_bytes": snapshot["logical_bytes"], "unique_tensor_storage_bytes": snapshot["unique_tensor_storage_bytes"]}


def gpu_uuid_for_process(torch):
    props = torch.cuda.get_device_properties(0)
    native_uuid = getattr(props, "uuid", None)
    if native_uuid:
        return str(native_uuid)
    # A properties query alone need not register a context in nvidia-smi.
    # Allocate on the selected device, then identify exactly this process.
    context_probe = torch.empty(1, device="cuda:0")
    torch.cuda.synchronize()
    text = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits"], text=True)
    matched = {line.split(",", 1)[1].strip() for line in text.splitlines()
               if "," in line and line.split(",", 1)[0].strip() == str(os.getpid())}
    del context_probe
    pilot.require(len(matched) == 1 and bool(next(iter(matched), "")), "Cannot identify the current process GPU UUID")
    return next(iter(matched))


def frozen_runtime(config, run_dir):
    pilot.require(os.environ.get("SLURM_JOB_ID"), "Experiment A inference requires a Slurm allocation")
    torch, runtime = pilot.runtime_preflight(config)
    pilot.require(runtime["visible_cuda_device_count"] == 1, "Exactly one visible GPU is required")
    pilot.require(runtime["gpu_name"] == config["initial_environment_target"]["allocated_gpu_model"], "GPU model differs")
    pilot.require(runtime["gpu_total_memory_bytes"] == config["initial_environment_target"]["gpu_vram"], "GPU capacity differs")
    # Freeze this new run's environment, not the runtime/answers of an old run.
    runtime["driver"] = sorted(set(runtime["driver"].splitlines()))
    runtime.update(gpu_uuid=gpu_uuid_for_process(torch), hostname=socket.gethostname())
    runtime["execution_environment"] = {key: os.environ.get(key) for key in
        ("PYTORCH_CUDA_ALLOC_CONF", "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "TOKENIZERS_PARALLELISM")}
    # Scheduler GPU ordinal strings can differ between processes; UUID identifies the device.
    runtime.pop("cuda_visible_devices", None)
    path = Path(run_dir) / "worker_runtime.json"
    same_or_create(path, runtime)
    return torch, runtime, pilot.file_sha256(path)


def verify_weights(model_path, config, prep, run_dir, source_hash):
    receipt_path = Path(run_dir) / "worker_weights_verified.json"
    trusted_path = ROOT / "model_weights_manifest.json"
    if not receipt_path.exists():
        weights = pilot.validate_weights(model_path, trusted_path, config, prep)
        immutable_json(receipt_path, {"source_manifest_sha256": source_hash, "weights": weights})
    saved = pilot.load_json(receipt_path)
    pilot.require(saved["source_manifest_sha256"] == source_hash, "Weight receipt source identity differs")
    weights = saved["weights"]
    pilot.require(weights["manifest_sha256"] == pilot.file_sha256(trusted_path), "Trusted weight manifest changed")
    for name, entry in weights["files"].items():
        path = Path(model_path) / pilot.safe_relative(name)
        pilot.require(path.stat().st_size == entry["size"], f"Verified weight size changed: {name}")
    for name, digest in prep["model_metadata_file_sha256"].items():
        if name != "access_status.json":
            pilot.require(pilot.file_sha256(Path(model_path) / pilot.safe_relative(name)) == digest, f"Model metadata differs: {name}")


def reset_state(model, torch):
    for layer in model.model.layers:
        layer.self_attn.kv_seq_len = 0
        if hasattr(layer.self_attn, "kv_cluster"):
            del layer.self_attn.kv_cluster
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def output_fields(result, tokenizer, config):
    tokens = result["generated_token_ids"]
    special = set(tokenizer.all_special_ids)
    result["generated_token_ids_sha256"] = pilot.token_hash(tokens)
    result["generated_non_special_token_count"] = sum(token not in special for token in tokens)
    result["prediction_character_count"] = len(result["prediction"])
    result["output_limit_reached"] = len(tokens) == config["generation"]["max_new_tokens"]
    result["stop_token_id"] = tokens[-1] if tokens and tokens[-1] in config["generation"]["eos_token_id"] else None
    result["max_new_tokens"] = config["generation"]["max_new_tokens"]
    return result


def execute_observed(model, tokenizer, generation, row, config, method, torch, run_dir, kind):
    """Generate with shape/storage observation, or perform an answer-free prefill."""
    from transformers.cache_utils import DynamicCache
    from kv_trace import TraceRecorder
    observer = pilot.CacheObserver(row["input_token_count"])
    hook = model.register_forward_hook(observer, with_kwargs=True)
    if method in pilot.ADAPTIVE_METHODS:
        from pyramidkv.pyramidkv_utils import DynamicCacheSplitHeadFlatten
        cache = DynamicCacheSplitHeadFlatten()
    else:
        cache = DynamicCache()
    inputs = torch.tensor([row["input_ids"]], dtype=torch.long, device="cuda:0")
    mask = torch.ones_like(inputs)
    trace = TraceRecorder(model, method, config, row["input_token_count"]) if kind == "trace" else None
    trace_identity = pilot.trace_identity(row, method, config, "experiment_a") if trace else None
    trace_relative = Path("traces") / method / (row["id"] + ".json.gz")
    trace_path = Path(run_dir) / trace_relative
    if trace and trace_path.exists():
        archive = trace_path.parent / "attempts"
        archive.mkdir(parents=True, exist_ok=True)
        trace_path.rename(archive / f"{row['id']}.{time.time_ns()}.{pilot.file_sha256(trace_path)}.json.gz")
    torch.cuda.synchronize()
    before_allocated = torch.cuda.memory_allocated()
    before_reserved = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    try:
        with torch.inference_mode(), (trace if trace is not None else nullcontext()):
            if kind == "prefill":
                output = model(input_ids=inputs, attention_mask=mask, past_key_values=cache, use_cache=True, return_dict=True)
            else:
                output = model.generate(input_ids=inputs, attention_mask=mask, past_key_values=cache, generation_config=generation)
        pilot.require(output.past_key_values is cache, "Execution replaced supplied fresh cache")
        torch.cuda.synchronize()
        memory = {"allocated_before_generation_bytes": before_allocated, "reserved_before_generation_bytes": before_reserved,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                  "peak_allocated_increment_bytes": torch.cuda.max_memory_allocated() - before_allocated,
                  "measurement_scope": "PyTorch tensor allocator; includes model and inputs; not device-total VRAM",
                  "diagnostic_overhead_included": kind == "trace"}
        observer.final = pilot.measure_cache(cache, model.model.layers)
        result = {"kv": {"prefill": observer.prefill, "final_executed_forward": observer.final},
                  "gpu_memory": memory, "forward_count": observer.forward_count,
                  "actual_decode_forward_count": observer.decode_forward_count, "cache_class": type(cache).__name__,
                  "stored_head_count": pilot.stored_head_count(config, method, model.config)}
        if kind == "prefill":
            pilot.require(observer.forward_count == 1, "Answer-free prefill ran multiple forwards")
            generated = []
        else:
            sequence = output.sequences[0].tolist()
            pilot.require(sequence[:len(row["input_ids"])] == row["input_ids"], "Generated input prefix differs")
            generated = sequence[len(row["input_ids"]):]
            pilot.require(generated, "Generation returned no tokens")
            eos = generated[-1] in config["generation"]["eos_token_id"]
            pilot.require(eos or len(generated) == config["generation"]["max_new_tokens"], "Unexpected stopping condition")
            result.update(prediction=tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                          generated_token_ids=generated, generated_token_count=len(generated),
                          termination_reason="eos" if eos else "length_limit", termination_token_id=generated[-1])
            output_fields(result, tokenizer, config)
        capacity_rows = model.model.layers[0].self_attn.config.head_capacity.tolist() if method == "headkv" else None
        pilot.check_observations(observer, config, method, len(row["input_ids"]), model.config,
                                 1 if kind == "prefill" else len(generated), capacity_rows)
        if method == "pyramidkv":
            pilot.require(all(layer.self_attn.kv_cluster.beta == config["methods"][method]["beta"] for layer in model.model.layers), "Pyramid beta differs")
        if method == "adakv":
            settings = config["methods"][method]
            pilot.require(all(layer.self_attn.kv_cluster.floor_ratio == settings["floor_ratio"] and layer.self_attn.kv_cluster.normalize == settings["normalize"] for layer in model.model.layers), "Ada allocation settings differ")
        result["budget_check"] = check_budget(observer.prefill, config, method)
        result["cache_shape_check"] = "passed"
        if trace:
            trace.validate_cache(observer.prefill)
            metadata = trace.export(trace_path, generated, identity=trace_identity)
            metadata.update(path=trace_relative.as_posix(), identity=trace_identity, trace_code_sha256=pilot.file_sha256(ROOT / "kv_trace.py"))
            result["retained_position_trace"] = metadata
        return result
    except Exception as error:
        error.experiment_a_diagnostics = {"forward_count": observer.forward_count, "actual_decode_forward_count": observer.decode_forward_count,
                                          "kv": {"prefill": observer.prefill, "final_executed_forward": observer.final}}
        if "result" in locals():
            error.experiment_a_diagnostics.update(result)
        raise
    finally:
        hook.remove()


def output_match(run_dir, method, row, result, kind):
    if kind in ("reference", "prefill"):
        return {"status": "not_applicable"}
    path = record_path(run_dir, "reference", method, 0, row["id"])
    if not path.exists():
        return {"status": "missing_reference"}
    reference = pilot.load_json(path)
    matched = reference.get("status") == "ok" and reference.get("result", {}).get("generated_token_ids") == result.get("generated_token_ids")
    return {"status": "matched" if matched else "mismatched", "reference_path": path.relative_to(run_dir).as_posix(),
            "reference_record_sha256": pilot.file_sha256(path)}


def record_identity(args, row, config_hash, source_hash):
    return {"schema_version": SCHEMA_VERSION, "run_id": args.run_id, "kind": args.kind, "execution_kind": args.kind,
            "method": args.method, "repetition": args.repetition, "id": row["id"], "task": row["task"],
            "source_id": row["source_id"], "input_token_count": row["input_token_count"],
            "input_token_ids_sha256": row["input_token_ids_sha256"], "input_row_sha256": canonical_hash(row),
            "config_sha256": config_hash, "source_manifest_sha256": source_hash}


def verify_saved(saved, identity, run_dir):
    for key, value in identity.items():
        pilot.require(saved.get(key) == value, f"Saved record identity changed: {key}")
    result = saved.get("result", {})
    if saved.get("status") == "ok" and identity["kind"] != "prefill":
        pilot.require(result.get("generated_token_ids_sha256") == pilot.token_hash(result.get("generated_token_ids", [])), "Saved output hash differs")
    if saved.get("status") == "ok" and identity["kind"] == "trace":
        meta = result.get("retained_position_trace", {})
        path = Path(run_dir) / pilot.safe_relative(meta["path"])
        pilot.require(path.is_file() and pilot.file_sha256(path) == meta["sha256"], "Saved trace differs")


def select_rows(rows, ids, repetition, kind, run_id="experimentA"):
    if ids:
        wanted = ids.split(",")
        pilot.require(len(wanted) == len(set(wanted)), "Duplicate requested input ID")
        by_id = {row["id"]: row for row in rows}
        pilot.require(set(wanted) <= set(by_id), "Requested unknown input ID")
        return [by_id[key] for key in wanted]
    if kind in ("probe", "timing"):
        return sorted(rows, key=lambda row: hashlib.sha256(f"{run_id}/{kind}/{repetition}/{row['id']}".encode()).hexdigest())
    return rows


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "experiment_a/config.json")
    parser.add_argument("--source-manifest", type=Path, default=ROOT / "experiment_a/source_manifest.json")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--repetition", type=int, default=0)
    parser.add_argument("--ids")
    parser.add_argument("--validate-only", action="store_true")
    return parser


def execute(args):
    pilot.require(args.repetition >= 0, "Repetition must be nonnegative")
    if args.kind in ("reference", "trace", "prefill"):
        pilot.require(args.repetition == 0, "Reference/trace/prefill use repetition zero")
    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    config = pilot.load_json(args.config)
    args.run_id = config["experiment_a"]["run_id"]
    pilot.require(args.run_dir.name == args.run_id, "Run directory does not match configured new run ID")
    pilot.require(config["protocol_version"] == "experiment-a-128-v1" and config["execution"]["new_results_only"] is True, "Wrong Experiment A protocol")
    config_hash, source_hash = pilot.file_sha256(args.config), verify_sources(args.source_manifest)
    prep = pilot.load_json(args.run_dir / "preparation.json")
    inputs_path = args.run_dir / "inputs.jsonl"
    verify_preparation(prep, inputs_path, args.config)
    rows = [json.loads(line) for line in inputs_path.read_text().splitlines() if line.strip()]
    validate_rows(rows, config)
    rows = select_rows(rows, args.ids, args.repetition, args.kind, args.run_id)
    planned_order = {"run_id": args.run_id, "kind": args.kind, "method": args.method, "repetition": args.repetition,
                     "config_sha256": config_hash, "source_manifest_sha256": source_hash,
                     "rule": "explicit --ids order" if args.ids else ("SHA256(run_id/kind/repetition/id) ascending" if args.kind in ("probe", "timing") else "frozen inputs.jsonl order"),
                     "input_ids": [row["id"] for row in rows]}
    order_path = args.run_dir / "orders" / args.kind / args.method / f"rep_{args.repetition:02d}.json"
    same_or_create(order_path, planned_order)
    planned_indices = {row["id"]: index for index, row in enumerate(rows)}
    identities = {row["id"]: record_identity(args, row, config_hash, source_hash) for row in rows}
    pending = []
    for row in rows:
        path = record_path(args.run_dir, args.kind, args.method, args.repetition, row["id"])
        if path.exists():
            verify_saved(pilot.load_json(path), identities[row["id"]], args.run_dir)
        else:
            pending.append(row)
    if args.validate_only or not pending:
        print(json.dumps({"stage": "validated", "kind": args.kind, "method": args.method, "records": len(rows), "pending": len(pending), "inference_executed": False}), flush=True)
        return 0
    torch, runtime, runtime_hash = frozen_runtime(config, args.run_dir)
    verify_weights(args.model_path, config, prep, args.run_dir, source_hash)
    model, tokenizer, base_generation = pilot.load_model(config, prep, args.method, args.model_path, torch)
    pilot.require(model.config.num_hidden_layers == 32 and model.config.num_key_value_heads == 8 and model.config.hidden_size // model.config.num_attention_heads == 128, "Unexpected model KV layout")
    attempt_id = f"{os.environ['SLURM_JOB_ID']}_{time.time_ns()}"
    # Equal excluded warmup policy for all measured/diagnostic workers.
    sorted_rows = sorted(rows, key=lambda row: (row["input_token_count"], row["id"]))
    warmups = [sorted_rows[0], sorted_rows[len(sorted_rows) // 2], sorted_rows[-1]]
    if args.kind != "prefill":
        for index, row in enumerate(warmups):
            cfg = row_config(config, row)
            gen = copy.deepcopy(base_generation)
            gen.max_new_tokens = row["max_new_tokens"]
            reset_state(model, torch)
            warmup = {"id": row["id"], "method": args.method, "kind": args.kind, "repetition": args.repetition,
                      "excluded_from_measurement": True, "runtime_sha256": runtime_hash}
            try:
                result = execute_timed(model, tokenizer, gen, row, cfg, args.method, torch)
                warmup.update(status="ok", result=output_fields(result, tokenizer, cfg))
            except Exception as error:
                warmup.update(status=failure_status(error, torch.cuda.OutOfMemoryError), error=str(error))
            warmup_path = args.run_dir / "warmups" / attempt_id / args.kind / args.method / f"{index:02d}.json"
            immutable_json(warmup_path, warmup)
            if warmup["status"] != "ok":
                # Do not silently measure after an OOM or a possibly sticky
                # device error. The failed warmup remains preserved evidence.
                raise RuntimeError(f"Warmup failed; worker stopped before measurement: {warmup_path}")
    for order, row in enumerate(pending):
        cfg = row_config(config, row, trace=args.kind == "trace")
        generation = copy.deepcopy(base_generation)
        generation.max_new_tokens = row["max_new_tokens"]
        reset_state(model, torch)
        record = {**identities[row["id"]], "runtime_sha256": runtime_hash, "attempt_id": attempt_id,
                  "slurm_job_id": os.environ["SLURM_JOB_ID"], "execution_order": planned_indices[row["id"]], "attempt_execution_order": order,
                  "order_manifest_path": order_path.relative_to(args.run_dir).as_posix(), "order_manifest_sha256": pilot.file_sha256(order_path),
                  "started_at": pilot.utc_now(), "effective_generation": cfg["generation"],
                  "method_settings": cfg["methods"][args.method], "length_group": row.get("length_group")}
        try:
            if args.kind in ("timing", "probe"):
                result = execute_timed(model, tokenizer, generation, row, cfg, args.method, torch)
                result = output_fields(result, tokenizer, cfg)
                validate_timing(result)
            else:
                result = execute_observed(model, tokenizer, generation, row, cfg, args.method, torch, args.run_dir, args.kind)
            record.update(status="ok", result=result, output_match=output_match(args.run_dir, args.method, row, result, args.kind))
        except Exception as error:
            status = failure_status(error, torch.cuda.OutOfMemoryError)
            record.update(status=status, error={"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()},
                          result=getattr(error, "experiment_a_diagnostics", {}), output_match={"status": "not_evaluated"})
        record["finished_at"] = pilot.utc_now()
        immutable_json(record_path(args.run_dir, args.kind, args.method, args.repetition, row["id"]), record)
        print(json.dumps({"stage": "recorded", "kind": args.kind, "method": args.method, "id": row["id"],
                          "repetition": args.repetition, "status": record["status"], "output_match": record["output_match"]["status"]}), flush=True)
    return 0


def main(argv=None):
    args = make_parser().parse_args(argv)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
