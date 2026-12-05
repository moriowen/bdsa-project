#!/usr/bin/env python3
"""Experiment 2 budget sweep: one Slurm task runs one budget level for all five methods.

Deployed as <workspace>/sweep/sweep_runner.py, where <workspace> is a copy of
main/workspace. It reuses the frozen runner (run_pilot.py) without editing it:
the capacity is set per question, and the runner's own shape, byte, trace and
stop checks run on every answer. Each method runs in its own subprocess,
because Factory patches the Llama attention class globally.

    sweep_runner.py task --level 10 --model-path M --output-dir D          # one level, all methods
    sweep_runner.py worker --level 10 --method snapkv --model-path M --output-dir D [--ids a,b]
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
import run_pilot as rp  # noqa: E402

METHOD_ORDER = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")
REPEAT_ORDERS = (1, 46, 92)  # shortest, middle and longest main question
BYTES_PER_ROW = 512
TABLE = HERE / "capacity_table.json"
CONFIG = ROOT / "ice/main_config.json"


SM90_BUILD_SHA256 = "9c102b9ca6b33c457ad463292b12a417e97deab2f12e928d336906c141d1e8dd"


def check_kernel_build(runtime):
    """sm_8x uses the pinned tiny_pkg binary. sm_90 uses a rebuild of the same pinned source with an added
    sm_90 target, which the job script puts first on PYTHONPATH. Its hash is checked here."""
    import tiny_api_cuda
    path = Path(tiny_api_cuda.__file__)
    digest = rp.file_sha256(path)
    if runtime["gpu_compute_capability"][0] == 8:
        rp.require("site-packages" in str(path), "sm_8x must use the pinned tiny_pkg binary.")
    else:
        rp.require(runtime["gpu_compute_capability"] == [9, 0] and digest == SM90_BUILD_SHA256,
                   "Only sm_8x (pinned binary) or sm_90 (checked rebuild) are supported.")
    return {"path": str(path), "sha256": digest}


def utc():
    return rp.utc_now()


def load_table():
    table = rp.load_json(TABLE)
    rp.require(table["sources"]["main_config.json"] == rp.file_sha256(CONFIG), "Capacity table was built from another config.")
    rp.require(table["sources"]["run_pilot.py"] == rp.file_sha256(ROOT / "run_pilot.py"), "Capacity table was built from another runner.")
    return table


def sweep_config():
    """Frozen config, with the GPU pin relaxed to compute capability 8.x (see sweep README)."""
    config, prep, rows = rp.validate_artifacts(CONFIG)
    config = copy.deepcopy(config)
    config["initial_environment_target"].pop("cuda_compute_capability", None)
    return config, prep, rows


def predicted_rows(config, method, length, model_config, head_rows=None):
    if method == "headkv":
        return sum(map(sum, rp.headkv_expected_lengths(config, model_config, length, head_rows)))
    return sum(rp.expected_lengths(config, method, length, model_config.num_hidden_layers)) * model_config.num_key_value_heads


def set_capacity(model, config, method, capacity, torch):
    """Apply one question's capacity to the config and every attention layer."""
    config["methods"][method]["max_capacity_prompt"] = capacity
    head_rows = None
    caps = rp.head_capacity_table(config, model.config, torch) if method == "headkv" else None
    for layer in model.model.layers:
        layer.self_attn.config.max_capacity_prompt = capacity
        if caps is not None:
            layer.self_attn.config.head_capacity = caps
    if caps is not None:
        head_rows = caps.tolist()
    return head_rows


def read_rows(path):
    if not path.exists():
        return {}
    done = {}
    for line in path.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            if record.get("status") == "ok":
                done[record["id"]] = record
    return done


def worker(args):
    config, prep, rows = sweep_config()
    table = load_table()
    rp.require(args.level in table["levels"], "Unknown level.")
    if args.ids:
        wanted = set(args.ids.split(","))
        rows = [row for row in rows if row["id"] in wanted or str(row["evaluation_order"]) in wanted]
    stem = f"{args.method}.repeat" if args.repeat else args.method
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / f"{stem}.jsonl"
    done = read_rows(result_path)
    todo = [row for row in rows if row["id"] not in done]
    if not todo:
        print(json.dumps({"method": args.method, "level": args.level, "status": "already_complete", "count": len(done)}), flush=True)
        return 0
    torch, runtime = rp.runtime_preflight(config)
    runtime["tiny_api_cuda"] = check_kernel_build(runtime)
    weights = rp.validate_weights(args.model_path, ROOT / "model_weights_manifest.json", config, prep)
    meta = {"method": args.method, "level": args.level, "stem": stem, "started_at": utc(), "host": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"), "runtime": runtime, "weights": weights,
            "capacity_table_sha256": rp.file_sha256(TABLE), "sweep_runner_sha256": rp.file_sha256(Path(__file__)),
            "config_sha256": rp.file_sha256(CONFIG)}
    rp.write_json(out_dir / f"{stem}.meta.{os.environ.get('SLURM_JOB_ID', 'local')}.json", meta)
    model, tokenizer, generation = rp.load_model(config, prep, args.method, args.model_path, torch)
    common = config["compression_common"]
    failures = 0
    with result_path.open("a", encoding="utf-8") as stream:
        for row in todo:
            length = row["input_token_count"]
            cell_level = table["questions"][row["id"]]["levels"][args.level]
            extra = {"level": args.level, "fraction": cell_level["fraction"], "snap_rows_per_head": cell_level["snap_rows_per_head"],
                     "target_bytes": cell_level["target_bytes"]}
            if args.method != "FullKV":
                cell = cell_level["methods"][args.method]
                head_rows = set_capacity(model, config, args.method, cell["capacity"], torch)
                rows_expected = predicted_rows(config, args.method, length, model.config, head_rows)
                tolerance = 0.005
                if args.method == "adakv":
                    # Ada's own design total, as in run_pilot.check_observations: the floor is
                    # int(base * floor_ratio), so the total is below SnapKV's when base * ratio is not
                    # an integer. Allowance: heads/2 rows per layer for per-head rounding.
                    settings = config["methods"]["adakv"]
                    heads, layers = model.config.num_key_value_heads, model.config.num_hidden_layers
                    base = cell["capacity"] - settings["window_size"]
                    per_layer = heads * (base * (1 - settings["floor_ratio"]) + int(base * settings["floor_ratio"])
                                         + settings["window_size"])
                    rows_expected = round(layers * per_layer)
                    tolerance = (layers * heads / 2) / rows_expected + 1e-9
                extra["table_prediction_agrees"] = args.method == "adakv" or rows_expected == cell["predicted_rows"]
                # The frozen byte check now guards the implementation: measured bytes must equal the
                # prediction for this capacity, within the method's rounding allowance.
                common["prefill_kv_target_bytes"] = rows_expected * BYTES_PER_ROW
                common["prefill_kv_relative_tolerance"] = tolerance
                extra.update(capacity=cell["capacity"], predicted_bytes=rows_expected * BYTES_PER_ROW,
                             table_deviation=cell["deviation"], matched_in_table=cell["matched"])
            record = {"schema_version": 1, "experiment": "exp2_budget_sweep", "method": args.method, "id": row["id"],
                      "evaluation_order": row["evaluation_order"], "input_token_count": length,
                      "input_token_ids_sha256": row["input_token_ids_sha256"], "status": "error", "error": None,
                      "run_kind": "repeat" if args.repeat else "main", **extra, "started_at": utc(),
                      "host": meta["host"], "gpu_name": runtime["gpu_name"], "slurm_job_id": meta["slurm_job_id"]}
            try:
                ns = SimpleNamespace(method=args.method, output_dir=out_dir)
                result = rp.execute_record_question(model, tokenizer, generation, row, config, ns, torch,
                                                    f"{args.method}.L{args.level}" + (".repeat" if args.repeat else ""))
                record.update(result)
                measured = result["kv"]["prefill"]["logical_bytes"] if args.method != "FullKV" else None
                if measured is not None:
                    record["measured_prefill_bytes"] = measured
                    record["deviation_from_target"] = measured / cell_level["target_bytes"] - 1
                    record["matched"] = abs(record["deviation_from_target"]) <= 0.005
                record["status"] = "ok"
                failures = 0
            except Exception as error:  # record, then continue unless errors repeat
                failures += 1
                record.update(getattr(error, "pilot_diagnostics", {}))
                record["error"] = {"type": type(error).__name__, "message": str(error)}
            record["finished_at"] = utc()
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            print(json.dumps({"method": args.method, "level": args.level, "order": row["evaluation_order"],
                              "status": record["status"], "error": record["error"],
                              "seconds": record.get("elapsed_seconds_including_measurement_hooks")}), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            if failures >= 3:
                print(json.dumps({"status": "stopped_after_3_consecutive_errors"}), flush=True)
                return 2
    final = read_rows(result_path)
    return 0 if all(row["id"] in final for row in rows) else 2


def compare_repeats(out_dir, method):
    main, repeat = read_rows(out_dir / f"{method}.jsonl"), read_rows(out_dir / f"{method}.repeat.jsonl")
    pairs = [(qid, main[qid]["generated_token_ids"], rec["generated_token_ids"]) for qid, rec in repeat.items() if qid in main]
    return {"method": method, "compared": len(pairs), "identical": sum(a == b for _, a, b in pairs),
            "differing_ids": [qid for qid, a, b in pairs if a != b]}


def task(args):
    level = args.level
    out_dir = args.output_dir / f"level_{level}"
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / f"task_status.{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    status = {"level": level, "started_at": utc(), "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "methods": {}, "status": "running"}
    rp.write_json(status_path, status)
    sys.path.insert(0, str(ROOT / "ice"))
    from verify_cuda import verify_cuda_kernels
    status["cuda_kernel_checks"] = verify_cuda_kernels()
    rp.write_json(status_path, status)
    base = [sys.executable, str(Path(__file__)), "worker", "--level", level, "--model-path", str(args.model_path),
            "--output-dir", str(out_dir)]
    if args.ids:
        base += ["--ids", args.ids]
    code = 0
    for method in args.methods.split(","):
        start = time.time()
        result = subprocess.run(base + ["--method", method])
        status["methods"][method] = {"returncode": result.returncode, "seconds": round(time.time() - start, 1)}
        rp.write_json(status_path, status)
        code = code or result.returncode
    if not args.ids and not args.skip_repeats:
        orders = ",".join(map(str, REPEAT_ORDERS))
        status["repeats"] = []
        for method in args.methods.split(","):
            result = subprocess.run(base + ["--method", method, "--ids", orders, "--repeat"])
            summary = compare_repeats(out_dir, method)
            summary["returncode"] = result.returncode
            status["repeats"].append(summary)
            rp.write_json(status_path, status)
            code = code or result.returncode
    status.update(status="ok" if code == 0 else "error", finished_at=utc())
    rp.write_json(status_path, status)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("task", "worker"):
        p = sub.add_parser(name)
        p.add_argument("--level", required=True)
        p.add_argument("--model-path", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, required=True)
        p.add_argument("--ids", help="Comma-separated IDs or evaluation orders (smoke tests)")
    sub.choices["task"].add_argument("--methods", default=",".join(METHOD_ORDER))
    sub.choices["task"].add_argument("--skip-repeats", action="store_true")
    sub.choices["worker"].add_argument("--method", required=True, choices=METHOD_ORDER)
    sub.choices["worker"].add_argument("--repeat", action="store_true")
    args = parser.parse_args(argv)
    return task(args) if args.command == "task" else worker(args)


if __name__ == "__main__":
    raise SystemExit(main())
