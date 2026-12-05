#!/usr/bin/env python3
"""Score Experiment F with Experiment A's pinned LongBench scorer, and build the candidate table.

Usage: python3 score_expF.py <workspace> <run_dir> <out_dir>
FullKV answers come from records/reference/FullKV; the four compressed methods from
records/trace/<method> (the trace run is the answer run for them).
Writes candidates.json: one entry per input with question, references, all five answers,
scores, token counts and termination reasons.
"""
import json, sys
from collections import Counter
from pathlib import Path

METHODS = (("FullKV", "reference"), ("snapkv", "trace"), ("pyramidkv", "trace"), ("adakv", "trace"), ("headkv", "trace"))


def main(workspace, run_dir, out_dir):
    workspace, run_dir, out_dir = Path(workspace), Path(run_dir), Path(out_dir)
    sys.path.insert(0, str(workspace / "experiment_a"))
    import analyze
    scorer = analyze.OfficialScorer(workspace)
    rows = [json.loads(l) for l in (run_dir / "inputs.jsonl").read_text().splitlines() if l.strip()]
    status, out = Counter(), []
    for row in rows:
        entry = {"id": row["id"], "task": row["task"], "evaluation_order": row["evaluation_order"],
                 "input_tokens": row["input_token_count"], "question": row["input"], "answers": row["answers"],
                 "methods": {}}
        for method, kind in METHODS:
            path = run_dir / "records" / kind / method / "rep_00" / f"{row['id']}.json"
            if not path.exists():
                status[f"{method}:missing"] += 1
                continue
            rec = json.loads(path.read_text())
            status[f"{method}:{rec['status']}"] += 1
            if rec["status"] != "ok":
                continue
            res = rec["result"]
            s = scorer.score(row["task"], res["prediction"], row["answers"])
            kv = res.get("kv", {}).get("prefill", {})
            entry["methods"][method] = {
                "prediction": res["prediction"], "score": round(s["score_0_100"], 2),
                "scored_text": s.get("evaluation_text", res["prediction"]),
                "generated_token_ids": res["generated_token_ids"], "generated_token_count": res["generated_token_count"],
                "termination_reason": res.get("termination_reason"), "prefill_logical_bytes": kv.get("logical_bytes"),
                "trace_path": (res.get("retained_position_trace") or {}).get("path"), "slurm_job_id": rec.get("slurm_job_id")}
        out.append(entry)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "candidates.json").write_text(json.dumps({"run": run_dir.name, "scorer": scorer.provenance,
                                                         "status": dict(status), "inputs": out}, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"inputs": len(out), "status": dict(status)}))


if __name__ == "__main__":
    main(*sys.argv[1:])
