#!/usr/bin/env python3
"""Run the authorized capacity calibration, then the frozen 92-question study.

All inference takes place in separate Slurm GPU subprocesses. Successful work is
reused only under the same frozen provenance. Earlier pilot results are never
used as main answers. The human correctness review remains a separate task.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_pilot import file_sha256, runtime_preflight, utc_now, validate_artifacts, validate_weights, write_json

SOURCE_FILES = (
    "run_pilot.py", "kv_trace.py", "prepare_trace_inputs.py", "audit_trace_experiment.py",
    "score_pilot.py", "score_experiment.py", "prepare_inputs.py", "prepare_main_inputs.py", "audit_experiment.py",
    "prepare_weights.py", "factory_audit.json", "model_weights_manifest.json",
    "ice/run_experiment.py", "ice/experiment.sbatch", "ice/verify_cuda.py", "ice/common.sh",
    "ice/calibration_config.json", "ice/main_config.json", "ice/runtime_lock.json",
    "ice/requirements-runtime.lock.txt", "ice/REPRODUCE.txt", "ice/provenance/wheels_manifest.json",
    "ice/execution_authorization.json", "ice/assets/llama3_retrieval_reasoning_heads.json",
    "preparation/preparation_manifest.json", "preparation/eligible_ids.json",
    "preparation/input_manifest.jsonl", "preparation/pilot_ids.json", "preparation/pilot_inputs.jsonl",
    "preparation_main/main_preparation_manifest.json", "preparation_main/main_inputs.jsonl",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_runtime(runtime, lock):
    keys = ("python", "packages", "cuda_build", "driver", "gpu_name", "gpu_compute_capability", "all_installed_packages")
    differences = [key for key in keys if runtime.get(key) != lock.get(key)]
    require(not differences, "Runtime differs from successful Pilot: " + ", ".join(differences))


def verify_calibration(folder, config, rows):
    report = json.loads((folder / "scoring/comparison.json").read_text())
    require(report["expected_questions_per_method"] == 10, "Calibration scope differs from 10 questions.")
    require(report["execution_checks_passed"] is True, "Calibration execution/scoring checks did not pass.")
    require(report["repeatability_passed"] is True, "Calibration repeats did not match.")
    expected = {row["id"]: row for row in rows}
    observed = {}
    for method in config["execution"]["method_order"]:
        data = [json.loads(line) for line in (folder / f"{method}.jsonl").read_text().splitlines()]
        require(len(data) == 10 and {row["id"] for row in data} == set(expected), "Calibration IDs incomplete.")
        sizes = []
        for row in data:
            require(row["status"] == "ok" and row["input_token_ids_sha256"] == expected[row["id"]]["input_token_ids_sha256"], "Calibration failed or inputs changed.")
            require(row["cache_shape_check"] == "passed", "Calibration shape check missing.")
            snapshot = row["kv"]["prefill"]
            require(len(snapshot["layers"]) == 32, "Calibration layer count changed.")
            if method != "FullKV":
                target = config["compression_common"]["prefill_kv_target_bytes"]
                tolerance = config["compression_common"]["prefill_kv_relative_tolerance"]
                for key in ("logical_bytes", "unique_tensor_storage_bytes"):
                    require(abs(snapshot[key] / target - 1) <= tolerance, f"{method}: prefill KV outside adopted tolerance.")
            sizes.append(snapshot["unique_tensor_storage_bytes"])
        observed[method] = {"count": 10, "prefill_bytes_min": min(sizes), "prefill_bytes_max": max(sizes)}
    return {"status": "passed", "checked_at": utc_now(), "methods": observed,
            "report_sha256": file_sha256(folder / "scoring/comparison.json"),
            "human_review": "pending separately; technical gate only"}


def result_manifest(folder):
    return {str(path.relative_to(folder)): file_sha256(path)
            for path in sorted(folder.rglob("*")) if path.is_file()
            and path.name not in ("batch_status.json", "batch_status.json.tmp", ".lock", "result_manifest.json")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-run-dir", type=Path, help="Optional local-only retired run for instrumentation equivalence checks")
    args = parser.parse_args(argv)
    require(bool(os.environ.get("SLURM_JOB_ID")), "Submit the GPU batch; login-node inference is prohibited.")
    authorization = json.loads((ROOT / "ice/execution_authorization.json").read_text())
    require(authorization.get("calibration_authorized") and authorization.get("main_evaluation_authorized"), "Explicit execution authorization missing.")
    folder = args.output_dir.resolve()
    require(folder.parent == (ROOT / "runs").resolve(), "Experiment output must be directly under project runs/.")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock_stream:
        fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_paths = {name: ROOT / f"ice/{name}_config.json" for name in ("calibration", "main")}
        profiles = {name: validate_artifacts(path) for name, path in config_paths.items()}
        for key in ("model", "sources", "generation", "methods", "compression_common", "initial_environment_target", "diagnostics"):
            require(profiles["calibration"][0][key] == profiles["main"][0][key],
                    f"Main conditions differ from calibration: {key}")
        require(profiles["main"][0]["diagnostics"].get("retained_positions") is True,
                "This experiment requires retained-position diagnostics.")
        hashes = {name: file_sha256(ROOT / name) for name in SOURCE_FILES}
        provenance_path = folder / "source_hashes.json"
        if provenance_path.exists():
            require(json.loads(provenance_path.read_text()) == hashes, "Source/input/config changed; existing experiment cannot be resumed.")
        else:
            write_json(provenance_path, hashes)
        for name in SOURCE_FILES:
            destination = folder / "sources" / name
            if destination.exists():
                require(file_sha256(destination) == hashes[name], f"Saved source snapshot changed: {name}")
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(destination.suffix + ".snapshot-tmp")
                shutil.copyfile(ROOT / name, temporary)
                require(file_sha256(temporary) == hashes[name], f"Incomplete source copy: {name}")
                temporary.replace(destination)
        state_path = folder / "batch_status.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {
            "started_at": utc_now(), "status": "preparing", "processes": [], "job_ids": [],
            "expected_calibration_answers": 50, "expected_calibration_repeat_answers": 15,
            "expected_main_answers": 460, "expected_position_traces": 525,
            "human_review_status": "pending", "causal_verification_status": "not_performed", "github_published": False}
        if state.get("status") == "completed":
            expected = json.loads((folder / "result_manifest.json").read_text())
            require(result_manifest(folder) == expected, "Completed result files changed; do not reuse silently.")
            print("Experiment already completed and hashes verified; no inference repeated.", flush=True)
            return 0
        state["job_ids"].append(os.environ["SLURM_JOB_ID"])
        state.update(status="running", hostname=socket.gethostname(), stage="runtime_preflight", last_started_at=utc_now())
        state.pop("error", None)
        write_json(state_path, state)
        try:
            config, prep, calibration_rows = profiles["calibration"]
            _, runtime = runtime_preflight(config)
            verify_runtime(runtime, json.loads((ROOT / "ice/runtime_lock.json").read_text()))
            if (folder / "runtime.json").exists():
                verify_runtime(runtime, json.loads((folder / "runtime.json").read_text()))
            else:
                write_json(folder / "runtime.json", runtime)
            state["stage"] = "cuda_and_weight_verification"
            write_json(state_path, state)
            from verify_cuda import verify_cuda_kernels
            kernel_checks = verify_cuda_kernels()
            require(kernel_checks["status"] == "passed", "CUDA kernel verification failed.")
            write_json(folder / "cuda_kernel_checks.json", kernel_checks)
            validate_weights(args.model_path, ROOT / "model_weights_manifest.json", config, prep)
            state["stage"] = "input_token_mapping"
            write_json(state_path, state)
            from prepare_trace_inputs import materialize
            materialize(folder / "input_maps", ROOT)
            from audit_trace_experiment import audit_traces

            def invoke(command, log_path):
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a") as log:
                    log.write(f"\nAttempt on Slurm job {os.environ['SLURM_JOB_ID']} at {utc_now()}\n")
                    log.flush()
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
                require(result.returncode == 0, f"Process failed with {result.returncode}; see {log_path}.")

            for scope in ("calibration", "main"):
                state["stage"] = scope
                write_json(state_path, state)
                output = folder / scope
                output.mkdir(exist_ok=True)
                config = profiles[scope][0]
                for repeat in ([False, True] if scope == "calibration" else [False]):
                    for method in config["execution"]["method_order"]:
                        stem = method + (".repeat" if repeat else "")
                        state.update(current_method=method, current_kind="repeat" if repeat else scope)
                        write_json(state_path, state)
                        print(json.dumps({"stage": scope, "method": method, "repeat": repeat, "status": "starting_or_validating_checkpoint"}), flush=True)
                        command = [sys.executable, str(ROOT / "run_pilot.py"), "--config", str(config_paths[scope]),
                                   "--method", method, "--model-path", str(args.model_path),
                                   "--model-manifest", str(ROOT / "model_weights_manifest.json"),
                                   "--output-dir", str(output), "--resume"]
                        if repeat:
                            command += ["--repeat", "1,5,10"]
                        invoke(command, output / f"{stem}.log")
                        state["processes"].append({"scope": scope, "method": method, "repeat": repeat, "returncode": 0, "at": utc_now()})
                        write_json(state_path, state)
                invoke([sys.executable, str(ROOT / "score_experiment.py"), "--config", str(config_paths[scope]),
                        "--results-dir", str(output)], output / "scoring.log")
                state["stage"] = scope + "_trace_audit"
                write_json(state_path, state)
                phases = ("calibration",) if scope == "calibration" else ("calibration", "main")
                trace_audit = audit_traces(ROOT, folder, phases=phases, baseline_run_dir=args.baseline_run_dir)
                write_json(folder / ("calibration_trace_audit.json" if scope == "calibration" else "trace_audit.json"), trace_audit)
                if scope == "calibration":
                    write_json(folder / "calibration_gate.json", verify_calibration(output, config, calibration_rows))
                else:
                    report = json.loads((output / "scoring/comparison.json").read_text())
                    require(report["expected_questions_per_method"] == 92 and report["execution_checks_passed"], "Main results incomplete or invalid.")
            state.update(status="completed", stage="completed", finished_at=utc_now())
            state.pop("current_method", None)
            state.pop("current_kind", None)
            write_json(folder / "result_manifest.json", result_manifest(folder))
            write_json(state_path, state)
            print(json.dumps({"status": "completed", "main_answers": 460, "output": str(folder)}), flush=True)
            return 0
        except Exception as error:
            state.update(status="failed", failed_at=utc_now(), error={"type": type(error).__name__, "message": str(error)})
            write_json(state_path, state)
            print(f"Experiment stopped: {error}", file=sys.stderr)
            return 2


if __name__ == "__main__":
    raise SystemExit(main())
