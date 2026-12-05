#!/usr/bin/env python3
"""Score C1 swap results -> slide 3 X1-X4.

Usage: python3 score_swap.py <results dir with <method>.jsonl> <cases.json> <out.json>
Per case: identity must reproduce the stored 4 MiB answer. "Beats random" = evidence score is
strictly above all 5 random scores. "Reaches FullKV" = evidence score >= FullKV score.
X1/X3 = cases (Qasper / HotpotQA), X2/X4 = beats random, with reaches-FullKV and random-reaches counts.
"""
import json, statistics, sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main(res_dir, cases_path, out):
    sys.path.insert(0, str(REPO / "workspace/experiment_a"))
    import analyze
    scorer = analyze.OfficialScorer(REPO / "workspace")
    cases = {c["case_id"]: c for c in json.loads(Path(cases_path).read_text())["cases"]}
    answers = {json.loads(l)["id"]: json.loads(l)["answers"] for l in (REPO / "atharva/expB_results/4mib/inputs.jsonl").read_text().splitlines() if l.strip()}
    by = defaultdict(dict); status = defaultdict(int)
    for f in Path(res_dir).glob("*.jsonl"):
        for l in f.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l); status[r["status"]] += 1
            if r["status"] == "ok":
                r["score"] = scorer.score(r["task"], r["prediction"], answers[r["question_id"]])["score_0_100"]
                by[r["case_id"]][r["condition"]] = r
    per, res = [], {"status": dict(status)}
    for cid, conds in sorted(by.items()):
        c = cases[cid]
        if "identity" not in conds or "evidence" not in conds:
            continue
        rnd = [conds[f"random_{k}"]["score"] for k in range(1, 6) if f"random_{k}" in conds]
        e = conds["evidence"]
        per.append({"case_id": cid, "task": c["task"], "method": c["method"], "fullkv": c["score_fullkv"], "stored_4mib": c["score_4mib"],
                    "identity_reproduces": conds["identity"]["same_as_stored_4mib"], "evidence": e["score"], "random": rnd,
                    "beats_all_random": bool(rnd) and e["score"] > max(rnd), "evidence_reaches_fullkv": e["score"] >= c["fullkv"],
                    "random_reaches_fullkv": sum(x >= c["fullkv"] for x in rnd), "inserted_rows": e["inserted_rows"],
                    "missing_evidence_slots": e["missing_evidence_slots"], "evidence_tokens": e["evidence_tokens"],
                    "heads_fully_replaced": e["heads_all_evictable_rows_replaced"]})
    for task, a, b in (("qasper", "X1", "X2"), ("hotpotqa", "X3", "X4")):
        p = [x for x in per if x["task"] == task]
        res[a] = len(p)
        res[b] = f"{sum(x['beats_all_random'] for x in p)} / {len(p)}"
        res[f"{task}_evidence_reaches_fullkv"] = f"{sum(x['evidence_reaches_fullkv'] for x in p)} / {len(p)}"
        res[f"{task}_any_random_reaches_fullkv"] = f"{sum(x['random_reaches_fullkv'] > 0 for x in p)} / {len(p)}"
        if p:
            res[f"{task}_mean"] = {"stored_4mib": round(statistics.mean(x["stored_4mib"] for x in p), 1),
                                   "evidence": round(statistics.mean(x["evidence"] for x in p), 1),
                                   "random": round(statistics.mean(statistics.mean(x["random"]) for x in p if x["random"]), 1),
                                   "fullkv": round(statistics.mean(x["fullkv"] for x in p), 1)}
    res["identity_reproduces"] = f"{sum(x['identity_reproduces'] for x in per)} / {len(per)}"
    res["cases"] = per
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "cases"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
