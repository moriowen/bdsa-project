#!/usr/bin/env python3
"""Score an Experiment B run with Experiment A's pinned LongBench scorer.

Usage: python3 score_expB.py <workspace> <run_dir> <out_dir>
Needs jieba, fuzzywuzzy and rouge (same versions as Experiment A's scorer).
Writes scored.csv (one row per input x method) and summary.json (task x method means,
prefill K/V bytes, record status counts).
"""
import csv, json, statistics, sys
from collections import defaultdict
from pathlib import Path

METHODS = ("snapkv", "pyramidkv", "adakv", "headkv")


def main(workspace, run_dir, out_dir):
    workspace, run_dir, out_dir = Path(workspace), Path(run_dir), Path(out_dir)
    sys.path.insert(0, str(workspace / "experiment_a"))
    import analyze  # Experiment A's scorer
    scorer = analyze.OfficialScorer(workspace)
    rows = {json.loads(l)["id"]: json.loads(l) for l in (run_dir / "inputs.jsonl").read_text().splitlines() if l.strip()}
    out, status = [], defaultdict(int)
    for method in METHODS:
        for iid, row in rows.items():
            path = run_dir / "records/reference" / method / "rep_00" / f"{iid}.json"
            if not path.exists():
                status[f"{method}:missing"] += 1
                continue
            rec = json.loads(path.read_text())
            status[f"{method}:{rec['status']}"] += 1
            if rec["status"] != "ok":
                continue
            res = rec["result"]
            s = scorer.score(row["task"], res["prediction"], row["answers"])
            kv = res.get("kv", {}).get("prefill", {}) if isinstance(res.get("kv"), dict) else {}
            out.append({"id": iid, "task": row["task"], "length_group": row["length_group"], "method": method,
                        "score_0_100": round(s["score_0_100"], 4), "prefill_logical_bytes": kv.get("logical_bytes"),
                        "generated_tokens": res.get("generated_token_count"), "prediction": res["prediction"]})
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "scored.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]) if out else ["id"])
        w.writeheader(); w.writerows(out)
    by = defaultdict(list)
    for r in out:
        by[(r["task"], r["method"])].append(r)
    summary = {"run": run_dir.name, "scorer": scorer.provenance, "status": dict(status), "cells": {}}
    for (task, method), rs in sorted(by.items()):
        b = [r["prefill_logical_bytes"] for r in rs if r["prefill_logical_bytes"]]
        summary["cells"][f"{task}|{method}"] = {
            "n": len(rs), "mean_score": round(statistics.mean(r["score_0_100"] for r in rs), 2),
            "mean_short": round(statistics.mean(r["score_0_100"] for r in rs if r["length_group"] == "short"), 2),
            "mean_long": round(statistics.mean(r["score_0_100"] for r in rs if r["length_group"] == "long"), 2),
            "prefill_mib_min": round(min(b) / 2**20, 3) if b else None,
            "prefill_mib_max": round(max(b) / 2**20, 3) if b else None}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"rows": len(out), "status": dict(status)}))


if __name__ == "__main__":
    main(*sys.argv[1:])
