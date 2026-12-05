#!/usr/bin/env python3
"""Experiment 4 input: exact input positions of each candidate case's target evidence.

Standard library only. Uses the verified derived alignment (review/trace_retention_metrics.py)
on the frozen input maps. Writes cases.json with, per case, the union of input positions
covered by every quote whose role is "target".

    python3 prepare_cases.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "review"))
import trace_retention_metrics as trm  # noqa: E402

RUN = REPO / "main/workspace/runs/main_16mib_trace_20261103"
CASES = REPO / "review/trace_failure_candidates/case_metrics.json"


def main():
    metrics = json.loads(CASES.read_text())
    stored = {}
    for method in ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv"):
        for line in (RUN / "main" / f"{method}.jsonl").read_text().splitlines():
            row = json.loads(line)
            stored[(method, row["id"])] = row["generated_token_ids"]
    out = []
    for case in metrics["cases"]:
        mapping = trm.derive_mapping(trm.read_json(RUN / case["input_map_path"]))
        positions, quotes, skipped = set(), [], []
        for item in case["evidence"]:
            if item["role"] != "target":
                continue
            try:
                spans = trm.occurrences(mapping["context"], item["quote"])
                found = trm.source_positions(mapping, spans)
            except ValueError as error:
                skipped.append({"label": item["label"], "reason": str(error)[:120]})
                continue
            positions.update(found)
            quotes.append({"label": item["label"], "occurrences": len(spans), "tokens": len(found)})
        out.append({"case_id": case["case_id"], "method": case["method"], "question_id": case["question_id"],
                    "evaluation_order": case["evaluation_order"], "input_token_count": len(mapping["tokens"]),
                    "target_positions": sorted(positions), "target_quotes": quotes, "skipped_quotes": skipped,
                    "stored_tokens": stored[(case["method"], case["question_id"])],
                    "fullkv_tokens": stored[("FullKV", case["question_id"])]})
    payload = {"source": {"case_metrics.json": hashlib.sha256(CASES.read_bytes()).hexdigest(),
                          "trace_retention_metrics.py": trm.sha256(REPO / "review/trace_retention_metrics.py")},
               "cases": out}
    (HERE / "cases.json").write_text(json.dumps(payload, indent=1) + "\n")
    for c in out:
        print(c["case_id"], "positions", len(c["target_positions"]), "quotes", len(c["target_quotes"]), "skipped", len(c["skipped_quotes"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
