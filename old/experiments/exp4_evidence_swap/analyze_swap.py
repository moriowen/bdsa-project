#!/usr/bin/env python3
"""Summarize Experiment 4. Standard library only.

    python3 analyze_swap.py --results results/<EXP_ID> --output results/<EXP_ID>/analysis

Per case: official F1 for each condition, identity reproduction, and two rescue criteria.
  restored  the answer is token-identical to FullKV's stored answer
  f1_ok     F1 is at least FullKV's F1 for that question
An evidence effect counts only when the evidence swap meets a criterion and no random swap does.
"""
from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORKSPACE = REPO / "main/workspace"


def load_rows(results: Path):
    rows = []
    for path in sorted(results.glob("*.jsonl")) or sorted(results.glob("*.jsonl.gz")):
        text = gzip.open(path, "rt").read() if path.suffix == ".gz" else path.read_text()
        rows += [json.loads(line) for line in text.splitlines() if line.strip()]
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(WORKSPACE))
    import score_pilot as sp
    metric = sp.load_official_metric(WORKSPACE / "vendor/LongBench/LongBench/metrics.py")
    data = {}
    for line in (WORKSPACE / "data/multifieldqa_en.jsonl").read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            data[row["_id"]] = row["answers"]
    cases = {c["case_id"]: c for c in json.loads((HERE / "cases.json").read_text())["cases"]}
    fullkv = {}
    for line in (WORKSPACE / "runs/main_16mib_trace_20261103/main/FullKV.jsonl").read_text().splitlines():
        row = json.loads(line)
        fullkv[row["id"]] = row["prediction"]
    f1 = lambda qid, text: 100 * sp.reference_max_f1(text, data[qid], metric)
    by_case = {}
    for row in load_rows(args.results):
        by_case.setdefault(row["case_id"], {})[row["condition"]] = row
    table = []
    for case_id in sorted(by_case, key=lambda c: (c.split("-")[0], cases[c]["evaluation_order"])):
        cond = by_case[case_id]
        qid = cases[case_id]["question_id"]
        full_f1 = f1(qid, fullkv[qid])
        randoms = [cond[k] for k in sorted(cond) if k.startswith("random_")]
        entry = {"case_id": case_id, "method": cases[case_id]["method"], "order": cases[case_id]["evaluation_order"],
                 "fullkv_f1": round(full_f1, 1),
                 "identity_reproduces_16mib": cond["identity"]["same_as_stored_16mib"] if "identity" in cond else None,
                 "identity_f1": round(f1(qid, cond["identity"]["prediction"]), 1) if "identity" in cond else None}
        if "evidence" in cond:
            ev = cond["evidence"]
            entry.update(evidence_f1=round(f1(qid, ev["prediction"]), 1), evidence_restored=ev["same_as_fullkv"],
                         evidence_inserted_rows=ev["inserted_rows"], evidence_missing_slots=ev["missing_evidence_slots"],
                         evidence_kept_slots=ev["evidence_slots_already_kept"], evidence_slot_total=ev["evidence_slot_total"],
                         evidence_prediction=ev["prediction"])
        if randoms:
            rf = [f1(qid, r["prediction"]) for r in randoms]
            entry.update(random_f1=[round(x, 1) for x in rf], random_f1_mean=round(statistics.mean(rf), 1),
                         random_restored=sum(r["same_as_fullkv"] for r in randoms),
                         random_f1_ok=sum(x >= full_f1 for x in rf), random_runs=len(randoms))
        if "evidence" in cond and randoms:
            ev_ok = entry["evidence_f1"] >= full_f1
            entry["evidence_effect_restored"] = entry["evidence_restored"] and entry["random_restored"] == 0
            entry["evidence_effect_f1"] = ev_ok and entry["random_f1_ok"] == 0
            entry["evidence_minus_random_f1"] = round(entry["evidence_f1"] - entry["random_f1_mean"], 1)
        entry["identity_prediction"] = cond.get("identity", {}).get("prediction")
        table.append(entry)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(table, indent=1) + "\n")
    lines = ["# Experiment 4: evidence swap per case", "",
             "F1 is LongBench word overlap (0 to 100). 'Restored' = token-identical to FullKV's answer. "
             "Random = 5 swaps that evict the same rows but insert random positions the method did not keep.", "",
             "| Case | Reproduces | FullKV F1 | Method F1 | Evidence F1 | Random F1 (mean; range) | Evidence restored | Random restored | Effect (F1 >= FullKV, no random does) | Evidence slots kept / inserted / total |",
             "|---|---|---:|---:|---:|---|---|---:|---|---|"]
    for e in table:
        if "evidence_f1" not in e or "random_f1" not in e:
            continue
        lines.append(f"| {e['case_id']} (#{e['order']}) | {'yes' if e['identity_reproduces_16mib'] else 'NO'} | {e['fullkv_f1']} | "
                     f"{e['identity_f1']} | {e['evidence_f1']} | {e['random_f1_mean']} ({min(e['random_f1'])} to {max(e['random_f1'])}) | "
                     f"{'yes' if e['evidence_restored'] else 'no'} | {e['random_restored']}/{e['random_runs']} | "
                     f"{'yes' if e['evidence_effect_f1'] else 'no'} | {e['evidence_kept_slots']} / {e['evidence_inserted_rows']} / {e['evidence_slot_total']} |")
    done = [e for e in table if "evidence_effect_f1" in e]
    lines += ["", f"Cases complete: {len(done)} of {len(cases)}. Evidence effect by F1: {sum(e['evidence_effect_f1'] for e in done)}. "
              f"By exact restoration: {sum(e['evidence_effect_restored'] for e in done)}. "
              f"Identity reproduced the stored answer in {sum(bool(e['identity_reproduces_16mib']) for e in done)} cases.", ""]
    (args.output / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
