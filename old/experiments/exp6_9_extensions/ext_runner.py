#!/usr/bin/env python3
"""Experiments 6 to 9: run one planned task (a cell, an ID range, some variants, some levels) on one GPU.

Deployed as <workspace>/ext/ext_runner.py. Uses the frozen runner (run_pilot.py) without editing it, as in
Experiments 2 and 3. Tracing is off. Each variant runs in its own subprocess, because Factory patches the
Llama attention class globally. Every compressed answer passes the frozen byte check against the
predicted bytes of its own capacity.

Variants:
  FullKV, snapkv, pyramidkv, adakv, headkv   as in Experiments 2 and 3.
  streamingllm     Factory StreamingLLM with 4 sink tokens: window = capacity - 4, so the cache holds
                   the first 4 tokens and the most recent (capacity - 4). SnapKV's capacity (equal bytes).
  h2o              Factory H2O (accumulated attention of all prompt queries, 8-token recent window).
                   SnapKV's capacity.
  adakv_uniform    Ada-SnapKV code path with floor_ratio = 1.0: every head gets the same budget, so only
                   the code path differs from SnapKV. Ada's capacity (= SnapKV's).
  headkv_shuffled  HeadKV-R2 code path and capacity, with its per-head budgets moved to other heads by a
                   fixed random permutation of the 256 KV heads (groups of 4 query heads move together, so
                   the bytes are unchanged). Tests whether HeadKV's choice of heads matters.

    ext_runner.py task --plan ext/inputs/plan_exp7.json --index 3 --model-path M --output-dir D
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sweep"))
import run_pilot as rp  # noqa: E402
from sweep_runner import check_kernel_build, predicted_rows, set_capacity, BYTES_PER_ROW  # noqa: E402

INPUTS = HERE / os.environ.get("EXT_INPUTS", "inputs")
BASE = {"FullKV": "FullKV", "snapkv": "snapkv", "pyramidkv": "pyramidkv", "adakv": "adakv", "headkv": "headkv",
        "streamingllm": "streamingllm", "h2o": "h2o", "adakv_uniform": "adakv", "headkv_shuffled": "headkv"}
CAPACITY_FROM = {"streamingllm": "snapkv", "h2o": "snapkv", "adakv_uniform": "adakv", "headkv_shuffled": "headkv"}
SINKS = 4
SHUFFLE_SEED = 20261112


def load_rows(cell):
    manifest = rp.load_json(INPUTS / "manifest.json")
    entry = next(c for c in manifest["cells"] if c["cell"] == cell)
    rp.require(rp.file_sha256(INPUTS / entry["file"]) == entry["sha256"], "Input file changed.")
    rows = [json.loads(line) for line in (INPUTS / entry["file"]).read_text().splitlines() if line.strip()]
    for row in rows:
        rp.require(rp.token_hash(row["input_ids"]) == row["input_token_ids_sha256"], "Input hash mismatch.")
    return rows


def done_keys(path):
    keys = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "ok":
                    keys.add((r["id"], r["level"]))
    return keys


def head_permutation(layers, kv_heads):
    perm = list(range(layers * kv_heads))
    random.Random(SHUFFLE_SEED).shuffle(perm)
    return perm


def shuffle_heads(model, caps_rows, torch):
    """Move each KV head's group of query-head budgets to another KV head (fixed permutation)."""
    layers, q_heads, kv_heads = model.config.num_hidden_layers, model.config.num_attention_heads, model.config.num_key_value_heads
    group = q_heads // kv_heads
    flat = [caps_rows[l][h * group:(h + 1) * group] for l in range(layers) for h in range(kv_heads)]
    perm = head_permutation(layers, kv_heads)
    moved = [flat[perm[i]] for i in range(len(flat))]
    table = [[v for h in range(kv_heads) for v in moved[l * kv_heads + h]] for l in range(layers)]
    caps = torch.tensor(table, dtype=torch.int32)
    for layer in model.model.layers:
        layer.self_attn.config.head_capacity = caps
    rp.require(sorted(map(sum, flat)) == sorted(map(sum, moved)), "Shuffle changed the head budgets.")
    return caps.tolist()


def worker(args):
    variant, base = args.variant, BASE[args.variant]
    config, prep, _ = rp.validate_artifacts(ROOT / "ice/main_config.json")
    config = copy.deepcopy(config)
    config["initial_environment_target"].pop("cuda_compute_capability", None)
    config["diagnostics"]["retained_positions"] = False
    snap = config["methods"]["snapkv"]
    if base in ("streamingllm", "h2o"):
        config["methods"][base] = {k: snap[k] for k in ("window_size", "kernel_size", "pooling", "max_capacity_prompt")}
    if variant == "adakv_uniform":
        config["methods"]["adakv"]["floor_ratio"] = 1.0
    rows = load_rows(args.cell)[args.start:args.end]
    levels = ("full",) if variant == "FullKV" else tuple(args.levels.split(","))
    out_dir = args.output_dir / args.cell
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{variant}.{args.start:04d}-{args.end:04d}.jsonl"
    done = done_keys(path)
    todo = [(row, level) for level in levels for row in rows if (row["id"], level) not in done]
    if not todo:
        return 0
    torch, runtime = rp.runtime_preflight(config)
    runtime["tiny_api_cuda"] = check_kernel_build(runtime)
    weights = rp.validate_weights(args.model_path, ROOT / "model_weights_manifest.json", config, prep)
    rp.write_json(out_dir / f"{variant}.{args.start:04d}-{args.end:04d}.meta.{os.environ.get('SLURM_JOB_ID', 'local')}.json",
                  {"variant": variant, "base_method": base, "cell": args.cell, "host": socket.gethostname(),
                   "runtime": runtime, "weights": weights, "ext_runner_sha256": rp.file_sha256(Path(__file__)),
                   "inputs_manifest_sha256": rp.file_sha256(INPUTS / "manifest.json"),
                   "method_settings": config["methods"].get(base), "started_at": rp.utc_now()})
    model, tokenizer, generation = rp.load_model(config, prep, base, args.model_path, torch)
    common = config["compression_common"]
    failures = 0
    with path.open("a", encoding="utf-8") as stream:
        for row, level in todo:
            generation.max_new_tokens = row["max_new_tokens"]
            config["generation"]["max_new_tokens"] = row["max_new_tokens"]
            record = {"schema_version": 1, "experiment": args.experiment, "variant": variant, "method": base,
                      "id": row["id"], "cell": row["cell"], "level": level, "input_token_count": row["input_token_count"],
                      "input_token_ids_sha256": row["input_token_ids_sha256"], "max_new_tokens": row["max_new_tokens"],
                      "status": "error", "error": None, "gpu_name": runtime["gpu_name"],
                      "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
            if base != "FullKV":
                cell = row["levels"][level]["methods"][CAPACITY_FROM.get(variant, variant)]
                capacity = cell["capacity"]
                head_rows = set_capacity(model, config, base, capacity, torch)
                if variant == "streamingllm":
                    config["methods"]["streamingllm"]["window_size"] = capacity - SINKS
                    for layer in model.model.layers:
                        layer.self_attn.config.window_size = capacity - SINKS
                if variant == "headkv_shuffled":
                    head_rows = shuffle_heads(model, head_rows, torch)
                rows_expected = predicted_rows(config, base, row["input_token_count"], model.config, head_rows)
                tolerance = 0.005
                if base == "adakv":
                    s = config["methods"]["adakv"]
                    heads, layers = model.config.num_key_value_heads, model.config.num_hidden_layers
                    b = capacity - s["window_size"]
                    rows_expected = round(layers * heads * (b * (1 - s["floor_ratio"]) + int(b * s["floor_ratio"]) + s["window_size"]))
                    tolerance = (layers * heads / 2) / rows_expected + 1e-9
                common["prefill_kv_target_bytes"] = rows_expected * BYTES_PER_ROW
                common["prefill_kv_relative_tolerance"] = tolerance
                record.update(capacity=capacity, predicted_bytes=rows_expected * BYTES_PER_ROW,
                              target_bytes=row["levels"][level]["target_bytes"])
            try:
                result = rp.execute_question(model, tokenizer, generation, row, config, base, torch)
                record.update({k: result[k] for k in ("prediction", "generated_token_ids", "generated_token_count",
                                                      "termination_reason", "elapsed_seconds_including_measurement_hooks")})
                record["measured_prefill_bytes"] = result["kv"]["prefill"]["logical_bytes"]
                record["status"] = "ok"
                failures = 0
            except Exception as error:
                failures += 1
                record["error"] = {"type": type(error).__name__, "message": str(error)[:2000]}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            print(json.dumps({"v": variant, "id": row["id"], "level": level, "status": record["status"],
                              "error": record["error"], "pred": record.get("prediction", "")[:60]}), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            if failures >= 3:
                return 2
    final = done_keys(path)
    return 0 if all((row["id"], level) in final for row in rows for level in levels) else 2


def task(args):
    plan = rp.load_json(args.plan)
    t = plan["tasks"][args.index]
    out_dir = args.output_dir / t["cell"]
    out_dir.mkdir(parents=True, exist_ok=True)
    status = {"plan": args.plan.name, "task": t, "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "started_at": rp.utc_now(), "variants": {}}
    status_path = out_dir / f"task_status.{t['index']:03d}.{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    sys.path.insert(0, str(ROOT / "ice"))
    from verify_cuda import verify_cuda_kernels
    status["cuda_kernel_checks"] = verify_cuda_kernels()
    rp.write_json(status_path, status)
    code = 0
    for variant in t["variants"]:
        start = time.time()
        result = subprocess.run([sys.executable, str(Path(__file__)), "worker", "--experiment", plan["experiment"],
                                 "--cell", t["cell"], "--start", str(t["start"]), "--end", str(t["end"]),
                                 "--levels", ",".join(t["levels"]), "--variant", variant,
                                 "--model-path", str(args.model_path), "--output-dir", str(args.output_dir)])
        status["variants"][variant] = {"returncode": result.returncode, "seconds": round(time.time() - start, 1)}
        rp.write_json(status_path, status)
        code = code or result.returncode
    status.update(status="ok" if code == 0 else "error", finished_at=rp.utc_now())
    rp.write_json(status_path, status)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("task")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--index", type=int, required=True)
    w = sub.add_parser("worker")
    w.add_argument("--experiment", required=True)
    w.add_argument("--cell", required=True)
    w.add_argument("--start", type=int, required=True)
    w.add_argument("--end", type=int, required=True)
    w.add_argument("--levels", required=True)
    w.add_argument("--variant", required=True, choices=sorted(BASE))
    for q in (p, w):
        q.add_argument("--model-path", type=Path, required=True)
        q.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    return task(args) if args.command == "task" else worker(args)


if __name__ == "__main__":
    raise SystemExit(main())
