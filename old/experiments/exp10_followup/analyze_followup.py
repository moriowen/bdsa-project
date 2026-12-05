#!/usr/bin/env python3
"""Experiment 10 scoring (standard library only).

    python3 analyze_followup.py --results <run dir> --targets <run dir>/targets.jsonl --output <dir>

A turn is correct when its answer contains the asked code. "Other code" means the answer contains a
different code from the same haystack (for example the turn-1 code when turn 2 asks for another key).
Intervals are 95% bootstrap intervals over instances (10,000 resamples, seed 0), so the turns of one
conversation stay together.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

METHODS = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")
LABEL = {"FullKV": "FullKV", "snapkv": "SnapKV", "pyramidkv": "PyramidKV", "adakv": "Ada-SnapKV", "headkv": "HeadKV-R2"}


def load(path):
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("status") == "ok":
                rows[r["id"]] = r
    return rows


def score(prediction, code, all_codes):
    hit = code in prediction
    other = any(c in prediction for c in all_codes if c != code)
    return int(hit), int(other and not hit)


def boot(per_instance, reps=10000, seed=0):
    rng = random.Random(seed)
    n = len(per_instance)
    mean = sum(per_instance) / n
    stats = sorted(sum(per_instance[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return mean, stats[int(0.025 * reps)], stats[int(0.975 * reps) - 1]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--targets", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    targets = {}
    for line in args.targets.read_text().splitlines():
        if line.strip():
            t = json.loads(line)
            targets[t["id"]] = t
    data = {m: load(args.results / f"{m}.jsonl") for m in METHODS if (args.results / f"{m}.jsonl").exists()}
    ids = sorted(set.intersection(*(set(d) for d in data.values())))
    table, cells, kv = [], {}, {}
    for m, rows in data.items():
        for cond in ("new", "same", "fresh"):
            for turn in (1, 2, 3, 4):
                hits, others = [], []
                for i in ids:
                    t = targets[i]
                    chain = "same" if cond == "same" else "new"
                    turns = {x["turn"]: x for x in rows[i]["chains"][cond]["turns"]}
                    if turn not in turns:
                        continue
                    h, o = score(turns[turn]["prediction"], t["chains"][chain][turn - 1]["code"], t["all_codes"])
                    hits.append(h)
                    others.append(o)
                if hits:
                    cells[(m, cond, turn)] = hits
                    table.append({"method": LABEL[m], "condition": cond, "turn": turn, "n": len(hits),
                                  "correct_pct": round(100 * sum(hits) / len(hits), 1),
                                  "other_code_pct": round(100 * sum(others) / len(others), 1)})
        new = [rows[i]["chains"]["new"]["kv"] for i in ids]
        kv[LABEL[m]] = {"prefill_MiB_mean": round(sum(k["prefill_bytes"] for k in new) / len(new) / 2**20, 2),
                        "final_cache_MiB_mean": round(sum(k["final_cache_bytes"] for k in new) / len(new) / 2**20, 2)}
    # Per-instance means over turns 2-4, then paired differences.
    def later(m, cond):
        return [sum(cells[(m, cond, t)][k] for t in (2, 3, 4)) / 3 for k in range(len(ids))]
    contrasts = []
    for m in data:
        for name, a, b in (("fresh - new (cost of compressing before the question)", (m, "fresh"), (m, "new")),
                           ("same - new", (m, "same"), (m, "new")),
                           ("FullKV new - new", ("FullKV", "new"), (m, "new"))):
            if a[0] not in data or (a == b):
                continue
            diff = [100 * (x - y) for x, y in zip(later(*a), later(*b))]
            mean, lo, hi = boot(diff)
            contrasts.append({"method": LABEL[m], "contrast": name, "turns": "2-4", "n_instances": len(ids),
                              "diff_points": round(mean, 1), "ci95": [round(lo, 1), round(hi, 1)]})
    args.output.mkdir(parents=True, exist_ok=True)
    out = {"instances": len(ids), "accuracy": table, "contrasts": contrasts, "cache_MiB": kv,
           "gpus": {LABEL[m]: sorted({r["gpu_name"] for r in rows.values()}) for m, rows in data.items()}}
    (args.output / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"instances {len(ids)}")
    print("method      cond   t1    t2    t3    t4   (correct %; other-code % at t2-4)")
    for m in data:
        for cond in ("new", "same", "fresh"):
            vals = {r["turn"]: r for r in table if r["method"] == LABEL[m] and r["condition"] == cond}
            line = " ".join(f"{vals[t]['correct_pct']:5.1f}" if t in vals else "    -" for t in (1, 2, 3, 4))
            oth = " ".join(f"{vals[t]['other_code_pct']:4.1f}" for t in (2, 3, 4) if t in vals)
            print(f"{LABEL[m]:<11} {cond:<5} {line}   [{oth}]")
    for c in contrasts:
        print(f"{c['method']:<11} {c['contrast']:<55} {c['diff_points']:6.1f}  {c['ci95']}")
    print(json.dumps(kv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
