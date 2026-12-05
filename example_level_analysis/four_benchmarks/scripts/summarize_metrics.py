#!/usr/bin/env python3
"""Print the compact per-example retention table used in Supplement 2 (reads traces/retention_metrics.json).
Usage: python3 summarize_metrics.py <benchmark dir> [--json out.json]"""
import json, sys
from pathlib import Path
M = ("snapkv", "pyramidkv", "adakv", "headkv")
def heads(lst, lo, hi): return sum(lst[lo:hi + 1])
def main(d, *rest):
    d = Path(d); cfg = json.loads((d / "examples_config.json").read_text())
    met = json.loads((d / "traces/retention_metrics.json").read_text())["examples"]
    out = {}
    for ex in cfg["examples"]:
        e = met[ex["label"]]; row = {"pos": e["evidence_relative_position"], "n": e["input_tokens"]}
        for m in M:
            x = e["methods"][m]; ev = x["evidence"][0]
            kts = [k for k in x["key_terms"] if k["in"] == "evidence"]; dk = [k for k in x["key_terms"] if k["in"] == "distractor"]
            kt = kts[0] if kts else ev
            pl = kt["per_layer_heads_holding_any"]
            r = {"ev_any": round(100 * ev["heads_holding_any"]), "kt_all": round(100 * kt["heads_holding_any"]),
                 "kt_early": heads(pl, 0, 9), "kt_mid": heads(pl, 10, 21), "kt_late": heads(pl, 22, 31),
                 "dist": round(100 * dk[0]["heads_holding_any"]) if dk else None,
                 "q_any": round(100 * x["question"]["mean_token_share"]) if x.get("question") else None,
                 "tail": round(100 * x["slot_share_by_region"]["prompt_tail_5pct"]), "near": round(100 * x["slot_share_by_region"]["evidence_neighbourhood"]),
                 "cap": x["per_head_capacity_min_median_max"], "rank": ev.get("median_best_score_rank"),
                 "label": ex["labels"][m]}
            row[m] = r
        out[ex["label"]] = row
        print(ex["label"], ex["difficulty"], "n=", e["input_tokens"], "pos=", e["evidence_relative_position"])
        for m in M:
            r = row[m]; print(f"   {m:9s} {r['label'][:3]:3s} ev={r['ev_any']:3d}% kt={r['kt_all']:3d}% early/mid/late={r['kt_early']:2d}/{r['kt_mid']:2d}/{r['kt_late']:2d} dist={r['dist']} tail={r['tail']}% near={r['near']}% cap={r['cap']} rank={r['rank']} q={r['q_any']}")
    if rest and rest[0] == "--json":
        Path(rest[1]).write_text(json.dumps(out, indent=1))
if __name__ == "__main__":
    main(*sys.argv[1:])
