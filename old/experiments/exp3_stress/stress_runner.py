#!/usr/bin/env python3
"""Experiment 3 stress tests: one Slurm task runs one cell (50 inputs) for FullKV and for the
four compressed methods at three budget levels, on one GPU.

Deployed as <workspace>/stress/stress_runner.py. Uses the frozen runner (run_pilot.py) without
editing it. Tracing is off. Each method runs in its own subprocess, because Factory patches the
Llama attention class globally. The byte check uses each input's predicted bytes, as in Exp 2.

    stress_runner.py task --cell needles_4_last --model-path M --output-dir D
    stress_runner.py worker --cell needles_4_last --method snapkv --model-path M --output-dir D
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sweep"))
import run_pilot as rp  # noqa: E402
from sweep_runner import check_kernel_build, predicted_rows, set_capacity, BYTES_PER_ROW  # noqa: E402

METHOD_ORDER = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")
LEVELS = ("1", "2.5", "10")
INPUTS = HERE / os.environ.get("STRESS_INPUTS", "inputs")


def load_rows(cell):
    manifest = rp.load_json(INPUTS / "manifest.json")
    entry = next(c for c in manifest["cells"] if c["cell"] == cell)
    rp.require(rp.file_sha256(INPUTS / entry["file"]) == entry["sha256"], "Stress input file changed.")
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


def worker(args):
    config, prep, _ = rp.validate_artifacts(ROOT / "ice/main_config.json")
    config = copy.deepcopy(config)
    config["initial_environment_target"].pop("cuda_compute_capability", None)
    config["diagnostics"]["retained_positions"] = False
    rows = load_rows(args.cell)
    levels = ("full",) if args.method == "FullKV" else LEVELS
    out_dir = args.output_dir / args.cell
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.method}.jsonl"
    done = done_keys(path)
    todo = [(row, level) for level in levels for row in rows if (row["id"], level) not in done]
    if not todo:
        return 0
    torch, runtime = rp.runtime_preflight(config)
    runtime["tiny_api_cuda"] = check_kernel_build(runtime)
    weights = rp.validate_weights(args.model_path, ROOT / "model_weights_manifest.json", config, prep)
    rp.write_json(out_dir / f"{args.method}.meta.{os.environ.get('SLURM_JOB_ID', 'local')}.json",
                  {"method": args.method, "cell": args.cell, "host": socket.gethostname(), "runtime": runtime,
                   "weights": weights, "stress_runner_sha256": rp.file_sha256(Path(__file__)),
                   "inputs_manifest_sha256": rp.file_sha256(INPUTS / "manifest.json"), "started_at": rp.utc_now()})
    model, tokenizer, generation = rp.load_model(config, prep, args.method, args.model_path, torch)
    common = config["compression_common"]
    failures = 0
    with path.open("a", encoding="utf-8") as stream:
        for row, level in todo:
            generation.max_new_tokens = row["max_new_tokens"]
            config["generation"]["max_new_tokens"] = row["max_new_tokens"]
            record = {"schema_version": 1, "experiment": "exp3_stress", "method": args.method, "id": row["id"],
                      "cell": row["cell"], "level": level, "input_token_count": row["input_token_count"],
                      "input_token_ids_sha256": row["input_token_ids_sha256"], "max_new_tokens": row["max_new_tokens"],
                      "status": "error", "error": None, "gpu_name": runtime["gpu_name"],
                      "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
            if args.method != "FullKV":
                cell = row["levels"][level]["methods"][args.method]
                head_rows = set_capacity(model, config, args.method, cell["capacity"], torch)
                rows_expected = predicted_rows(config, args.method, row["input_token_count"], model.config, head_rows)
                tolerance = 0.005
                if args.method == "adakv":
                    s = config["methods"]["adakv"]
                    heads, layers = model.config.num_key_value_heads, model.config.num_hidden_layers
                    base = cell["capacity"] - s["window_size"]
                    rows_expected = round(layers * heads * (base * (1 - s["floor_ratio"]) + int(base * s["floor_ratio"]) + s["window_size"]))
                    tolerance = (layers * heads / 2) / rows_expected + 1e-9
                common["prefill_kv_target_bytes"] = rows_expected * BYTES_PER_ROW
                common["prefill_kv_relative_tolerance"] = tolerance
                record.update(capacity=cell["capacity"], predicted_bytes=rows_expected * BYTES_PER_ROW,
                              target_bytes=row["levels"][level]["target_bytes"])
            try:
                result = rp.execute_question(model, tokenizer, generation, row, config, args.method, torch)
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
            print(json.dumps({"m": args.method, "id": row["id"], "level": level, "status": record["status"],
                              "error": record["error"], "pred": record.get("prediction", "")[:60]}), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            if failures >= 3:
                return 2
    final = done_keys(path)
    return 0 if all((row["id"], level) in final for row in rows for level in levels) else 2


def task(args):
    out_dir = args.output_dir / args.cell
    out_dir.mkdir(parents=True, exist_ok=True)
    status = {"cell": args.cell, "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "started_at": rp.utc_now(), "methods": {}}
    status_path = out_dir / f"task_status.{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    sys.path.insert(0, str(ROOT / "ice"))
    from verify_cuda import verify_cuda_kernels
    status["cuda_kernel_checks"] = verify_cuda_kernels()
    rp.write_json(status_path, status)
    code = 0
    for method in args.methods.split(","):
        start = time.time()
        result = subprocess.run([sys.executable, str(Path(__file__)), "worker", "--cell", args.cell, "--method", method,
                                 "--model-path", str(args.model_path), "--output-dir", str(args.output_dir)])
        status["methods"][method] = {"returncode": result.returncode, "seconds": round(time.time() - start, 1)}
        rp.write_json(status_path, status)
        code = code or result.returncode
    status.update(status="ok" if code == 0 else "error", finished_at=rp.utc_now())
    rp.write_json(status_path, status)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("task", "worker"):
        p = sub.add_parser(name)
        p.add_argument("--cell", required=True)
        p.add_argument("--model-path", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, required=True)
    sub.choices["task"].add_argument("--methods", default=",".join(METHOD_ORDER))
    sub.choices["worker"].add_argument("--method", required=True, choices=METHOD_ORDER)
    args = parser.parse_args(argv)
    return task(args) if args.command == "task" else worker(args)


if __name__ == "__main__":
    raise SystemExit(main())
