#!/usr/bin/env python3
"""Experiment 1: join AI pre-labels with the evidence check and write the review sheet.

    python3 summarize.py      # writes review_sheet.json and summary.md next to this file
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RANK = {"correct": 3, "incomplete": 2, "unclear": None, "incorrect": 1}
METHODS = ("snapkv", "pyramidkv", "adakv", "headkv")
NAMES = {"snapkv": "SnapKV", "pyramidkv": "PyramidKV", "adakv": "Ada-SnapKV", "headkv": "HeadKV-R2"}


def comparison(full, method):
    if RANK[full] is None or RANK[method] is None:
        return "unclear"
    return "worse" if RANK[method] < RANK[full] else ("better" if RANK[method] > RANK[full] else "same")


def main():
    cases = json.loads((HERE / "evidence_check.json").read_text())["cases"]
    labels = json.loads((HERE / "ai_prelabels.json").read_text())["questions"]
    candidates = {c["case_id"] for c in json.loads((REPO / "review/trace_failure_candidates/review_queue.json").read_text())["cases"]}
    sheet = []
    for case in cases:
        q = labels[str(case["evaluation_order"])]
        full, own = q["FullKV"], q[case["method"]]
        sheet.append({**case, "ai_fullkv_label": full, "ai_method_label": own, "ai_comparison": comparison(full, own),
                      "ai_note": q["note"], "in_phase_candidates": case["case_id"] in candidates,
                      "human_review": {"reviewer": None, "fullkv_label": None, "method_label": None,
                                       "evidence_and_reason": None, "case_accepted": None, "causal_status": "unverified"}})
    (HERE / "review_sheet.json").write_text(json.dumps({"schema_version": 1, "experiment": "exp1_failure_labels",
        "status": "AI pre-labels and automatic evidence check; human review pending", "cases": sheet}, indent=1, ensure_ascii=False) + "\n")

    lines = ["| Method | Differing answers | Worse than FullKV | Same | Better | Unclear |", "|---|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        rows = [c for c in sheet if c["method"] == m]
        n = collections.Counter(c["ai_comparison"] for c in rows)
        lines.append(f"| {NAMES[m]} | {len(rows)} | {n['worse']} | {n['same']} | {n['better']} | {n['unclear']} |")
    worse = [c for c in sheet if c["ai_comparison"] == "worse"]
    lines += ["", "Worse-than-FullKV cases (AI pre-label) with the evidence check:", "",
              "| Case | FullKV → method | Evidence kind | Evidence tokens | Union coverage | Head-level retention | In the 20 candidates |",
              "|---|---|---|---:|---:|---:|---|"]
    for c in sorted(worse, key=lambda c: (c["evaluation_order"], METHODS.index(c["method"]))):
        lines.append(f"| {c['case_id']} | {c['ai_fullkv_label']} → {c['ai_method_label']} | {c['evidence_kind']} | "
                     f"{c['evidence_token_count']} | {c['evidence_union_coverage']:.2f} | {c['evidence_token_retention_fraction']:.2f} | "
                     f"{'yes' if c['in_phase_candidates'] else ''} |")
    low = [c for c in worse if c["evidence_token_retention_fraction"] < 0.5]
    lines += ["", f"Worse cases: {len(worse)}. Head-level evidence retention below 0.5: {len(low)}. "
              f"Of the 20 Phase candidates, {sum(c['in_phase_candidates'] for c in worse)} are pre-labeled worse.",
              "", "Retention by comparison group (mean head-level retention of the evidence tokens):", ""]
    for group in ("worse", "same", "better", "unclear"):
        rows = [c["evidence_token_retention_fraction"] for c in sheet if c["ai_comparison"] == group]
        if rows:
            lines.append(f"- {group}: {sum(rows)/len(rows):.3f} (n={len(rows)})")
    # Within one question, prompt and evidence are fixed: compare methods pre-labeled worse with methods pre-labeled same.
    by_q = collections.defaultdict(list)
    for c in sheet:
        by_q[c["evaluation_order"]].append(c)
    pairs = []
    for order, rows in sorted(by_q.items()):
        w = [c["evidence_token_retention_fraction"] for c in rows if c["ai_comparison"] == "worse"]
        s = [c["evidence_token_retention_fraction"] for c in rows if c["ai_comparison"] == "same"]
        if w and s:
            pairs.append((order, sum(w) / len(w), sum(s) / len(s)))
    lines += ["", "Within-question comparison (questions with both worse and same methods):", "",
              "| Question | Mean retention, worse | Mean retention, same |", "|---|---:|---:|"]
    lines += [f"| #{o} | {w:.3f} | {s:.3f} |" for o, w, s in pairs]
    lower = sum(w < s for _, w, s in pairs)
    lines += ["", f"Worse methods kept less evidence than same methods in {lower} of {len(pairs)} questions."]
    (HERE / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
