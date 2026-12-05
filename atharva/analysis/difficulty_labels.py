#!/usr/bin/env python3
"""Difficulty labels for the 50 common inputs, fixed BEFORE any Experiment B score is seen.

Rules (decided 2026-11-29, while job 7410457 was still pending):
  hotpotqa      original HotpotQA `type`: comparison = easy, bridge = hard
  qasper        original Qasper answer type of the first annotation:
                extractive = easy; abstractive, yes/no, unanswerable = hard
  multi_news    number of source articles ("Passage N:" headers): 2 = easy, 3+ = hard
  multifieldqa  shortest reference answer: <= 5 words = easy, longer = hard
  lcc           not labelled (no defensible input-only difficulty)

Also saves human evidence for the Qasper and HotpotQA inputs (for the evidence swap, item C0).
Usage: python3 -I difficulty_labels.py <expA inputs.jsonl> <hotpot_val.parquet> <qasper_dir> <out.json>
"""
import json, re, sys
from pathlib import Path


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def main(inputs, hotpot_parquet, qasper_dir, out):
    import pyarrow.parquet as pq
    rows = [json.loads(l) for l in Path(inputs).read_text().splitlines() if l.strip()]
    hp = pq.read_table(hotpot_parquet, columns=["question", "type", "level", "supporting_facts"]).to_pylist()
    hp_by_q = {norm(r["question"]): r for r in hp}
    qa_by_q = {}
    for f in sorted(Path(qasper_dir).glob("qasper-*-v0.3.json")):
        for pid, paper in json.loads(f.read_text()).items():
            for qa in paper["qas"]:
                qa_by_q.setdefault(norm(qa["question"]), []).append((pid, qa))
    labels = {}
    for r in rows:
        t, q = r["task"], r.get("input") or r.get("question") or ""
        lab = {"task": t, "length_group": r["length_group"], "difficulty": None, "rule": None}
        if t == "hotpotqa":
            h = hp_by_q.get(norm(q))
            if h:
                lab.update(difficulty="easy" if h["type"] == "comparison" else "hard", rule=f"hotpot type={h['type']}",
                           hotpot_level=h["level"], evidence={"supporting_facts": h["supporting_facts"]})
        elif t == "qasper":
            hits = qa_by_q.get(norm(q), [])
            # Same question text can occur in several papers; keep the one whose answer matches.
            ref = [norm(a) for a in r["answers"]]
            best = None
            for pid, qa in hits:
                for ans in qa["answers"]:
                    a = ans["answer"]
                    txt = norm(" , ".join(a["extractive_spans"]) or a["free_form_answer"] or ("yes" if a["yes_no"] else "no" if a["yes_no"] is False else "unanswerable"))
                    if best is None or any(x and (x in txt or txt in x) for x in ref):
                        best = (pid, qa, a)
                        if any(x and (x in txt or txt in x) for x in ref):
                            break
            if best:
                pid, qa, a = best
                kind = ("unanswerable" if a["unanswerable"] else "extractive" if a["extractive_spans"]
                        else "yes_no" if a["yes_no"] is not None else "abstractive")
                lab.update(difficulty="easy" if kind == "extractive" else "hard", rule=f"qasper answer type={kind}",
                           qasper_paper=pid, evidence={"evidence": a.get("evidence", []), "highlighted": a.get("highlighted_evidence", [])})
        elif t == "multi_news":
            n = len(re.findall(r"(?m)^Passage \d+:", r["context"]))
            lab.update(difficulty="easy" if n <= 2 else "hard", rule=f"source articles={n}")
        elif t == "multifieldqa_en":
            n = min(len(a.split()) for a in r["answers"])
            lab.update(difficulty="easy" if n <= 5 else "hard", rule=f"shortest reference words={n}")
        labels[r["id"]] = lab
    Path(out).write_text(json.dumps({"fixed_at": "2026-11-29", "before_results_of": "expB_budget_20261129 (job 7410457)",
                                     "labels": labels}, indent=1, ensure_ascii=False) + "\n")
    summary = {}
    for lab in labels.values():
        k = (lab["task"], lab["difficulty"])
        summary[str(k)] = summary.get(str(k), 0) + 1
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
