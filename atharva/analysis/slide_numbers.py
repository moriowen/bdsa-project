#!/usr/bin/env python3
"""Turn Experiment B scores into the slide 2 codes (B01-B40, S1-S10, E1-E10, K1-K5).

Usage: python3 slide_numbers.py <expB_4mib scored.csv> <expB_64mib scored.csv> <out.json>
Reads Experiment A scores (16 MiB, FullKV) from experiment_a/data/scored_outputs.csv and the
difficulty labels from analysis/difficulty_labels.json. Gaps are method minus FullKV on the same
input. Every number is a plain mean over the inputs in the cell; n is reported with it.
"""
import csv, json, statistics, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TASKS = ["multifieldqa_en", "hotpotqa", "qasper", "multi_news", "lcc"]
METHODS = ["snapkv", "pyramidkv", "adakv", "headkv"]


def load(path, budget):
    out = {}
    for r in csv.DictReader(open(path)):
        out[(r["id"], r["method"], budget)] = float(r["score_0_100"])
    return out


def main(b4, b64, out):
    scores, full, task_of, group_of = {}, {}, {}, {}
    for r in csv.DictReader(open(REPO / "experiment_a/data/scored_outputs.csv")):
        s = float(r["score_0_100"])
        task_of[r["id"]] = r["task"]
        if r["method"] == "FullKV":
            full[r["id"]] = s
        else:
            scores[(r["id"], r["method"], 16)] = s
    scores.update(load(b4, 4)); scores.update(load(b64, 64))
    labels = json.loads((HERE / "difficulty_labels.json").read_text())["labels"]
    for i, lab in labels.items():
        group_of[i] = (lab["length_group"], lab["difficulty"])
    res, n = {}, {}
    code = 1
    for t in TASKS:
        for m in METHODS:
            for b in (4, 64):
                v = [scores[(i, m, b)] for i in full if task_of[i] == t and (i, m, b) in scores]
                res[f"B{code:02d}"] = round(statistics.mean(v), 1) if v else None
                n[f"B{code:02d}"] = len(v); code += 1
    def gap_mean(t, pred, b=4):
        g = [scores[(i, m, b)] - full[i] for i in full for m in METHODS
             if task_of[i] == t and pred(i) and (i, m, b) in scores]
        return (round(statistics.mean(g), 1) if g else None), len(g) // len(METHODS)
    for k, t in enumerate(TASKS):
        for prefix, a, b in (("S", "short", "long"), ("E", "easy", "hard")):
            idx = 0 if prefix == "S" else 1
            res[f"{prefix}{k + 1}"], n[f"{prefix}{k + 1}"] = gap_mean(t, lambda i: group_of[i][idx] == a)
            res[f"{prefix}{k + 6}"], n[f"{prefix}{k + 6}"] = gap_mean(t, lambda i: group_of[i][idx] == b)
        # K: smallest budget where every method's mean is within 2 points of FullKV's mean
        fk = statistics.mean(full[i] for i in full if task_of[i] == t)
        ok = []
        for b in (4, 16, 64):
            means = [statistics.mean([scores[(i, m, b)] for i in full if task_of[i] == t and (i, m, b) in scores] or [float("nan")]) for m in METHODS]
            if all(abs(x - fk) <= 2 for x in means):
                ok.append(b)
        res[f"K{k + 1}"] = f"{ok[0]} MiB" if ok else "none"
    Path(out).write_text(json.dumps({"values": res, "n": n}, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
