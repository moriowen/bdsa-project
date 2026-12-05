#!/usr/bin/env python3
"""Score E1 (question after prefill) against Experiment A (question inside the prefill), 16 MiB.

Usage: python3 score_qlater.py <results dir with <method>.jsonl> <out.json>
Per task x method: mean score normal (Exp A) vs qlater, and the drop. FullKV qlater is the control
for token-by-token feeding (should match Exp A FullKV closely).
"""
import csv, json, statistics, sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TASKS = ("multifieldqa_en", "hotpotqa", "qasper")
METHODS = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")


def main(res_dir, out):
    sys.path.insert(0, str(REPO / "workspace/experiment_a"))
    import analyze
    scorer = analyze.OfficialScorer(REPO / "workspace")
    answers = {json.loads(l)["id"]: json.loads(l)["answers"] for l in (REPO / "atharva/expB_results/4mib/inputs.jsonl").read_text().splitlines() if l.strip()}
    normal = {(r["id"], r["method"]): float(r["score_0_100"]) for r in csv.DictReader(open(REPO / "experiment_a/data/scored_outputs.csv"))}
    q, status, mib = {}, defaultdict(int), []
    for f in Path(res_dir).glob("*.jsonl"):
        for l in f.read_text().splitlines():
            if l.strip():
                r = json.loads(l); status[f"{r['method']}:{r['status']}"] += 1
                if r["status"] == "ok":
                    q[(r["id"], r["method"])] = scorer.score(r["task"], r["prediction"], answers[r["id"]])["score_0_100"]
                    if r["method"] != "FullKV":
                        mib.append(r["prefill_logical_bytes"] / 2**20)
    task_of = {i: i.split("__")[0] for i, _ in q}
    res = {"status": dict(status), "prefill_mib_range": [round(min(mib), 3), round(max(mib), 3)] if mib else None, "cells": {}}
    for t in TASKS:
        for m in METHODS:
            ids = [i for (i, mm) in q if mm == m and task_of[i] == t and (i, m) in normal]
            if ids:
                n_ = statistics.mean(normal[(i, m)] for i in ids); l_ = statistics.mean(q[(i, m)] for i in ids)
                res["cells"][f"{t}|{m}"] = {"n": len(ids), "normal": round(n_, 1), "qlater": round(l_, 1), "drop": round(l_ - n_, 1)}
    for m in METHODS:
        ids = [i for (i, mm) in q if mm == m and (i, m) in normal]
        if ids:
            res[f"all3|{m}"] = {"n": len(ids), "normal": round(statistics.mean(normal[(i, m)] for i in ids), 1),
                                "qlater": round(statistics.mean(q[(i, m)] for i in ids), 1)}
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
