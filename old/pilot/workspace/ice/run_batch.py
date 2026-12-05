#!/usr/bin/env python3
"""ICE-only GPU smoke gate followed by the frozen ten-question pilot.

Imports at module level use only the standard library. This script does not
install dependencies or fetch weights. Main evaluation is never launched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_pilot import runtime_preflight, utc_now, validate_artifacts, validate_weights, write_json


def check_smoke(path: Path, method: str) -> None:
    records = [json.loads(line) for line in (path / f"{method}.smoke.jsonl").read_text().splitlines()]
    if len(records) != 1 or records[0].get("run_kind") != "gpu_smoke" or records[0].get("status") != "ok":
        raise ValueError(f"{method}: shortest-question smoke did not complete successfully.")
    if records[0].get("method") != method or records[0].get("pilot_order") != 1:
        raise ValueError(f"{method}: smoke result has the wrong method or question.")
    if records[0].get("actual_decode_forward_count", 0) < 1:
        raise ValueError(f"{method}: no decode step was tested. Stop and investigate; do not silently change generation settings.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Use the Slurm batch script; login-node inference is prohibited.")
    config_path = ROOT / "ice/pilot_config.json"
    manifest_path = ROOT / "model_weights_manifest.json"
    config, prep, _ = validate_artifacts(config_path)
    if config["protocol_version"] != "pilot-3-ice-1":
        raise ValueError("Unexpected protocol for this batch job.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    state = {"started_at": utc_now(), "status": "running", "stage": "runtime_preflight",
             "job_id": os.environ["SLURM_JOB_ID"], "node_list": os.environ.get("SLURM_JOB_NODELIST"),
             "hostname": socket.gethostname(), "method_order": config["execution"]["method_order"],
             "main_evaluation_authorized": False, "processes": []}
    status_path = args.output_dir / "batch_status.json"
    write_json(status_path, state)
    try:
        _, runtime = runtime_preflight(config)
        write_json(args.output_dir / "runtime.json", runtime)
        state["stage"] = "cuda_kernel_verification"
        write_json(status_path, state)
        from verify_cuda import verify_cuda_kernels
        write_json(args.output_dir / "cuda_kernel_checks.json", verify_cuda_kernels())
        state["stage"] = "weight_validation"
        write_json(status_path, state)
        validate_weights(args.model_path, manifest_path, config, prep)
        scripts = ["ice/run_batch.py", "ice/verify_cuda.py", "ice/pilot.sbatch", "ice/common.sh",
                   "ice/setup_env.sbatch", "ice/requirements-gpu.txt", "ice/pilot_config.json",
                   "run_pilot.py", "launch_pilot.py", "score_pilot.py"]
        write_json(args.output_dir / "batch_source_hashes.json", {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in scripts})
        smoke_dir = args.output_dir / "smoke"
        smoke_dir.mkdir()
        state["stage"] = "shortest_question_smoke"
        write_json(status_path, state)
        for method in config["execution"]["method_order"]:
            command = [sys.executable, str(ROOT / "run_pilot.py"), "--config", str(config_path),
                       "--method", method, "--smoke", "--model-path", str(args.model_path),
                       "--model-manifest", str(manifest_path), "--output-dir", str(smoke_dir)]
            print(json.dumps({"stage": "smoke", "method": method, "status": "starting"}), flush=True)
            with (smoke_dir / f"{method}.smoke.log").open("x") as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
            state["processes"].append({"stage": "smoke", "method": method, "returncode": result.returncode})
            write_json(status_path, state)
            if result.returncode:
                raise RuntimeError(f"{method} smoke failed; ten-question pilot was not started. See {smoke_dir}.")
            check_smoke(smoke_dir, method)
        state["stage"] = "ten_question_pilot"
        write_json(status_path, state)
        command = [sys.executable, str(ROOT / "launch_pilot.py"), "--config", str(config_path),
                   "--model-path", str(args.model_path), "--model-manifest", str(manifest_path),
                   "--output-dir", str(args.output_dir / "pilot")]
        result = subprocess.run(command, check=False)
        state["processes"].append({"stage": "pilot_and_repeats_and_scoring", "returncode": result.returncode})
        state["status"] = "completed" if result.returncode == 0 else "failed"
        state["note"] = "Human verification, actual-budget matching and main-evaluation decision remain separate."
        return result.returncode
    except Exception as error:
        state["status"] = "failed"
        state["error"] = {"type": type(error).__name__, "message": str(error)}
        print(f"Batch stopped: {error}", file=sys.stderr)
        return 2
    finally:
        state["finished_at"] = utc_now()
        write_json(status_path, state)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"Batch not started: {error}", file=sys.stderr)
        raise SystemExit(2)
