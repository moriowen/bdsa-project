#!/usr/bin/env python3
"""Join the 16 MiB MultiFieldQA run (92 questions x 5 methods) with questions and references.

Usage: python3 build_candidates.py <out candidates.json>
Reads only existing artifacts of run main_16mib_trace_20261103; no inference.
To extend to another dataset, point RUN/DATA at that dataset's run and dataset file.
"""
import json, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
WS = REPO / "old/main/workspace"
RUN = WS / "runs/main_16mib_trace_20261103"
DATA = WS / "data/multifieldqa_en.jsonl"
METHODS = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")


def main(out):
    data = {r["_id"]: r for r in map(json.loads, DATA.read_text().splitlines()) if r}
    comp = json.loads((RUN / "main/scoring/comparison.json").read_text())
    rows = []
    for q in comp["questions"]:
        d = data[q["id"]]
        rows.append({"id": q["id"], "evaluation_order": q["evaluation_order"], "input_token_count": q["input_token_count"],
                     "question": d["input"], "answers": d["answers"],
                     "methods": {m: {"prediction": q["methods"][m]["prediction"], "qa_f1": round(q["methods"][m]["qa_f1"], 4),
                                     "state": q["methods"][m]["state"]} for m in METHODS}})
    Path(out).write_text(json.dumps({"run": RUN.name, "count": len(rows), "questions": rows}, indent=1, ensure_ascii=False) + "\n")
    print(len(rows), "questions")


if __name__ == "__main__":
    main(*sys.argv[1:])
