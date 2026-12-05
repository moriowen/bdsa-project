#!/usr/bin/env python3
"""Write the committed record of a sweep run from its raw rows (kept outside the checkout).

    python3 export_compact.py --raw ../../../bdsa-runs-local/<EXP_ID> --output results/<EXP_ID>

answers.jsonl.gz keeps every answer field needed to rescore and audit (text, token IDs,
capacity, bytes, GPU, job). It drops the per-layer cache snapshots, which stay in the raw
rows and the traces on ICE. run_record.json keeps task status, provenance hashes and the
rows that the first Ada-SnapKV byte check rejected.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

KEEP = ("experiment", "level", "fraction", "method", "id", "evaluation_order", "input_token_count", "input_token_ids_sha256",
        "run_kind", "status", "prediction", "generated_token_ids", "generated_token_count", "termination_reason",
        "capacity", "snap_rows_per_head", "target_bytes", "predicted_bytes", "measured_prefill_bytes", "deviation_from_target",
        "matched", "table_deviation", "matched_in_table", "table_prediction_agrees", "gpu_name", "host", "slurm_job_id",
        "elapsed_seconds_including_measurement_hooks", "started_at", "finished_at")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    answers, rejected, record = [], [], {"exp_id": args.raw.name, "levels": {}}
    for level_dir in sorted(args.raw.glob("level_*")):
        level = level_dir.name.removeprefix("level_")
        info = {"task_status": [], "workers": []}
        for path in sorted(level_dir.glob("task_status*.json")):
            info["task_status"].append(json.loads(path.read_text()))
        for path in sorted(level_dir.glob("*.meta.*.json")):
            meta = json.loads(path.read_text())
            info["workers"].append({k: meta.get(k) for k in ("method", "stem", "host", "slurm_job_id", "started_at",
                                                               "capacity_table_sha256", "sweep_runner_sha256", "config_sha256")}
                                   | {"gpu": meta["runtime"]["gpu_name"], "driver": meta["runtime"].get("driver"),
                                      "tiny_api_cuda": meta["runtime"].get("tiny_api_cuda")})
        for path in sorted(level_dir.glob("*.jsonl")):
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                compact = {k: row.get(k) for k in KEEP}
                if row["status"] == "ok":
                    answers.append(compact)
                else:
                    rejected.append(compact | {"error": row.get("error")})
        record["levels"][level] = info
    record["rejected_rows"] = rejected
    record["answer_rows"] = len(answers)
    with gzip.open(args.output / "answers.jsonl.gz", "wt", encoding="utf-8") as stream:
        for row in answers:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    (args.output / "run_record.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"answers": len(answers), "rejected": len(rejected)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
