#!/usr/bin/env python3
"""Supervise only the authorized shortest-question CPU feasibility run."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

from run_pilot import ROOT, cpu_smoke, file_sha256, validate_artifacts


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def terminate_child(child):
    # Only this newly launched process is controlled; unrelated apps are untouched.
    child.terminate()
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "pilot_cpu_smoke_config.json")
    parser.add_argument("--model-path", type=Path, default=ROOT / "models/llama3-8b-instruct")
    parser.add_argument("--model-manifest", type=Path, default=ROOT / "model_weights_manifest.json")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config, _, rows = validate_artifacts(args.config)
    assert cpu_smoke(config) and len(rows) == 1
    guard = config["execution"]["cpu_supervisor"]
    output = args.output_dir or ROOT / "runs" / dt.datetime.now(dt.timezone.utc).strftime("cpu_smoke_%Y%m%dT%H%M%SZ")
    output.mkdir(parents=True, exist_ok=False)
    protocol = output / "cpu_smoke_config.json"
    protocol.write_bytes(args.config.read_bytes())
    status = {"run_kind": "cpu_smoke", "started_at": now(), "status": "running",
              "scope": "one frozen shortest question; not the ten-question pilot",
              "protocol_sha256": file_sha256(protocol), "supervisor_sha256": file_sha256(__file__),
              "output_dir": str(output), "resource_policy": guard, "methods": []}
    status_path = output / "supervisor_status.json"
    save(status_path, status)
    print(json.dumps({"output_dir": str(output), "status": "starting"}), flush=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_CACHE=str(ROOT / ".cache/huggingface/hub"),
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               PYTHONUNBUFFERED="1")
    aborted = None
    try:
        for method in config["execution"]["method_order"]:
            if aborted:
                status["methods"].append({"method": method, "status": "not_attempted", "reason": aborted})
                continue
            command = [sys.executable, str(ROOT / "run_pilot.py"), "--method", method,
                       "--config", str(protocol), "--model-path", str(args.model_path.resolve()),
                       "--model-manifest", str(args.model_manifest.resolve()), "--output-dir", str(output)]
            entry = {"method": method, "status": "running", "started_at": now(),
                     "peak_child_rss_bytes": 0, "minimum_system_available_bytes": psutil.virtual_memory().available}
            status["methods"].append(entry)
            save(status_path, status)
            started = time.monotonic()
            below_since = None
            next_progress = started + 30
            stop_reason = None
            print(json.dumps({"method": method, "status": "starting"}), flush=True)
            with (output / f"{method}.log").open("x") as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
                process = psutil.Process(child.pid)
                try:
                    while child.poll() is None:
                        tick = time.monotonic()
                        available = psutil.virtual_memory().available
                        try:
                            rss = process.memory_info().rss
                        except psutil.NoSuchProcess:
                            break
                        entry["peak_child_rss_bytes"] = max(entry["peak_child_rss_bytes"], rss)
                        entry["minimum_system_available_bytes"] = min(entry["minimum_system_available_bytes"], available)
                        low = available < guard["minimum_system_available_bytes"] or rss > guard["maximum_child_rss_bytes"]
                        below_since = tick if low and below_since is None else (below_since if low else None)
                        if tick - started >= config["execution"]["cpu_time_limit_seconds_per_method"]:
                            stop_reason = "parent_wall_clock_timeout"
                        elif below_since is not None and tick - below_since >= guard["low_memory_sustained_seconds"]:
                            stop_reason = "parent_memory_guard"
                        if stop_reason:
                            entry["stop_measurement"] = {"rss_bytes": rss, "available_bytes": available}
                            terminate_child(child)
                            break
                        if tick >= next_progress:
                            entry["elapsed_seconds"] = round(tick - started, 2)
                            save(status_path, status)
                            print(json.dumps({"method": method, "status": "running", "elapsed_seconds": entry["elapsed_seconds"],
                                              "rss_GiB": round(rss / 2**30, 2), "available_GiB": round(available / 2**30, 2)}), flush=True)
                            next_progress = tick + 30
                        time.sleep(0.5)
                except BaseException:
                    if child.poll() is None:
                        terminate_child(child)
                    raise
                returncode = child.wait()
            entry.update(returncode=returncode, elapsed_seconds=round(time.monotonic() - started, 2), finished_at=now(),
                         status="stopped" if stop_reason else ("ok" if returncode == 0 else "error"), stop_reason=stop_reason)
            meta_path = output / f"{method}.meta.json"
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            abnormal_reason = stop_reason or ("unexpected_child_exit" if returncode != 0 and meta.get("status") not in ("error", "partial_error") else None)
            if abnormal_reason:
                if not meta:
                    meta = {"method": method, "run_kind": "cpu_smoke", "inference_started": False,
                            "started_at": entry["started_at"], "completed_count": 0,
                            "note": "No child metadata was written; parent cannot confirm inference started."}
                meta.update(status="error", finished_at=now(),
                            error={"type": "SupervisorStop" if stop_reason else "ChildProcessError",
                                   "message": abnormal_reason, "stage": "supervisor", "returncode": returncode},
                            supervisor_peak_child_rss_bytes=entry["peak_child_rss_bytes"])
                save(meta_path, meta)
                result_path = output / f"{method}.jsonl"
                result_text = result_path.read_text() if result_path.exists() else ""
                try:
                    for line in result_text.splitlines():
                        if line.strip():
                            json.loads(line)
                except json.JSONDecodeError:
                    result_path.rename(result_path.with_suffix(".jsonl.partial"))
                    result_text = ""
                if meta.get("inference_started") and not result_text.strip():
                    row = rows[0]
                    error_record = {"schema_version": 1, "method": method, "id": row["id"],
                                    "pilot_order": row["pilot_order"], "run_kind": "cpu_smoke", "status": "error",
                                    "prediction": None, "generated_token_ids": None, "error": meta["error"],
                                    "input_token_count": row["input_token_count"],
                                    "input_token_ids_sha256": row["input_token_ids_sha256"],
                                    "protocol_sha256": status["protocol_sha256"],
                                    "model_revision": config["model"]["revision"],
                                    "factory_commit": config["sources"]["factory_commit"],
                                    "finished_at": now(), "recorded_by": "parent supervisor after child termination"}
                    result_path.write_text(json.dumps(error_record, ensure_ascii=False) + "\n")
            if stop_reason == "parent_memory_guard":
                aborted = "Earlier method reached the recorded memory guard; do not repeat resource pressure."
            elif method == "FullKV" and returncode != 0:
                aborted = "FullKV feasibility failed; inspect before attempting the remaining methods."
            elif returncode != 0 and not meta.get("inference_started", False):
                aborted = "Method startup failed; inspect shared environment before further attempts."
            save(status_path, status)
            print(json.dumps(entry), flush=True)
    except BaseException as error:
        status.update(status="interrupted", finished_at=now(), error=f"{type(error).__name__}: {error}")
        save(status_path, status)
        raise
    status.update(status="complete" if all(x["status"] == "ok" for x in status["methods"]) else "incomplete", finished_at=now())
    save(status_path, status)
    result = subprocess.run([sys.executable, str(ROOT / "score_pilot.py"), "--results-dir", str(output),
                             "--config", str(protocol)], check=False, env=env)
    status["scorer_returncode"] = result.returncode
    save(status_path, status)
    return 0 if status["status"] == "complete" and result.returncode == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
