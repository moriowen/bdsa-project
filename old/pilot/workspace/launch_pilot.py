#!/usr/bin/env python3
"""Launch the fixed pilot as separate method processes; never start the main set."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

from run_pilot import ROOT, runtime_preflight, validate_artifacts, validate_weights
from score_pilot import validated_method_order


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, default=ROOT / "model_weights_manifest.json")
    parser.add_argument("--config", type=Path, default=ROOT / "pilot_config.json")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    config, prep, _ = validate_artifacts(args.config)
    method_order = validated_method_order(config)
    is_cpu = config["execution"].get("device", "cuda") == "cpu"
    runtime_preflight(config)
    validate_weights(args.model_path, args.model_manifest, config, prep)
    output = args.output_dir or ROOT / "runs" / dt.datetime.now(dt.timezone.utc).strftime("pilot_%Y%m%dT%H%M%SZ")
    output.mkdir(parents=True, exist_ok=False)
    records = []

    def execute(method: str, repeat: bool = False) -> int:
        command = [sys.executable, str(ROOT / "run_pilot.py"), "--method", method,
                   "--model-path", str(args.model_path.resolve()), "--model-manifest", str(args.model_manifest.resolve()),
                   "--config", str(args.config.resolve()), "--output-dir", str(output.resolve())]
        if repeat:
            command += ["--repeat", "1,5,10"]
        stem = method + (".repeat" if repeat else "")
        print(json.dumps({"method": method, "kind": "repeat" if repeat else "initial", "status": "starting"}), flush=True)
        with (output / f"{stem}.log").open("x") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        records.append({"method": method, "kind": "repeat" if repeat else "initial", "returncode": result.returncode})
        (output / "launcher_status.json").write_text(json.dumps(records, indent=2) + "\n")
        print(json.dumps(records[-1]), flush=True)
        return result.returncode

    successful = []
    for method in method_order:
        code = execute(method)
        if code == 0:
            successful.append(method)
        else:
            meta_path = output / f"{method}.meta.json"
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            if not meta.get("inference_started", False):
                print("Startup failed; later methods are not attempted. See the run metadata.", file=sys.stderr)
                break
    if not is_cpu:
        for method in successful:
            execute(method, repeat=True)
    score_code = subprocess.run(
        [sys.executable, str(ROOT / "score_pilot.py"), "--results-dir", str(output),
         "--config", str(args.config.resolve())], check=False,
    ).returncode
    execution_ok = (len(successful) == len(method_order)
                    and all(record["returncode"] == 0 for record in records))
    # Even if a child wrote apparently complete rows before failing, its failure
    # must not be hidden by a successful scorer exit status.
    exit_code = score_code if score_code > 0 else (0 if score_code == 0 and execution_ok else 2)
    (output / "launcher_summary.json").write_text(json.dumps({
        "method_order": list(method_order), "initial_methods_succeeded": successful,
        "all_initial_methods_succeeded": len(successful) == len(method_order),
        "repeatability_requested": not is_cpu, "child_processes_succeeded": execution_ok,
        "scorer_returncode": score_code, "returncode": exit_code,
        "main_evaluation_authorized": False,
        "note": "Any initial method failure blocks progression. Pilot scoring does not authorize main evaluation.",
    }, indent=2) + "\n")
    return exit_code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"Pilot not started: {error}", file=sys.stderr)
        raise SystemExit(2)
