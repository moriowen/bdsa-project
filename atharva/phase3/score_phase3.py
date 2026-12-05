#!/usr/bin/env python3
"""Score the Phase III runner output and produce the slide 4 codes.

Usage: python3 score_phase3.py <results.jsonl> <expA reference records dir> <out.json>
  <expA reference records dir> = runs/expA_128_20261125_v1/records/reference (for the
  validity check: 'delete' must reproduce Experiment A's SnapKV tokens).
Outputs P01-P05 (gated mean), D01-D05 (gated minus best of four at 16 MiB), A1-A3 per task
(mean gap to FullKV for delete / demote / gated), T1 (median extra seconds, gated minus delete,
same job), token-match rate of delete vs Experiment A SnapKV, layers demoted.
"""
import csv, json, statistics, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TASKS = ["multifieldqa_en", "hotpotqa", "qasper", "multi_news", "lcc"]


def main(results, ref_dir, out):
    sys.path.insert(0, str(REPO / "workspace/experiment_a"))
    import analyze
    scorer = analyze.OfficialScorer(REPO / "workspace")
    inputs = {}
    for r in csv.DictReader(open(REPO / "experiment_a/data/scored_outputs.csv")):
        inputs.setdefault(r["id"], {})[r["method"]] = float(r["score_0_100"])
    answers = {}
    exp_a_inputs = Path(ref_dir).parents[1] / "inputs.jsonl"
    for line in exp_a_inputs.read_text().splitlines():
        if line.strip():
            row = json.loads(line); answers[row["id"]] = (row["task"], row["answers"])
    recs = [json.loads(l) for l in Path(results).read_text().splitlines() if l.strip()]
    ok = [r for r in recs if r["status"] == "ok"]
    by = defaultdict(dict)
    for r in ok:
        t, ans = answers[r["id"]]
        r["score"] = scorer.score(t, r["prediction"], ans)["score_0_100"]
        by[r["mode"]][r["id"]] = r
    res = {"status": {s: sum(r["status"] == s for r in recs) for s in {r["status"] for r in recs}}}
    match = []
    for i, r in by.get("delete", {}).items():
        ref = json.loads((Path(ref_dir) / "snapkv/rep_00" / f"{i}.json").read_text())["result"]["generated_token_ids"]
        match.append(r["generated_token_ids"] == ref)
    res["delete_matches_expA_snapkv"] = f"{sum(match)}/{len(match)}"
    best = {}
    for k, t in enumerate(TASKS, 1):
        ids = [i for i in inputs if answers[i][0] == t]
        four = {m: statistics.mean(inputs[i][m] for i in ids) for m in ("snapkv", "pyramidkv", "adakv", "headkv")}
        bm = max(four, key=four.get); best[t] = (bm, round(four[bm], 2))
        g = [by["gated"][i]["score"] for i in ids if i in by.get("gated", {})]
        res[f"P{k:02d}"] = round(statistics.mean(g), 1) if g else None
        res[f"D{k:02d}"] = round(statistics.mean(g) - four[bm], 1) if g else None
        for a, mode in (("A1", "delete"), ("A2", "demote"), ("A3", "gated")):
            v = [by[mode][i]["score"] - inputs[i]["FullKV"] for i in ids if i in by.get(mode, {})]
            res[f"{a}_{t}"] = round(statistics.mean(v), 1) if v else None
        dem = [by["gated"][i]["layers_demoted"] for i in ids if i in by.get("gated", {})]
        res[f"layers_demoted_mean_{t}"] = round(statistics.mean(dem), 1) if dem else None
    extra = [by["gated"][i]["seconds"] - by["delete"][i]["seconds"] for i in by.get("gated", {}) if i in by.get("delete", {})]
    res["T1_median_extra_seconds"] = round(statistics.median(extra), 3) if extra else None
    eq = [r["equivalent_prefill_bytes"] / 2**20 for r in ok if r["mode"] != "delete"]
    res["equivalent_prefill_mib_range"] = [round(min(eq), 3), round(max(eq), 3)] if eq else None
    res["best_of_four_16mib"] = best
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
