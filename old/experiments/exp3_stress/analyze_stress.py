#!/usr/bin/env python3
"""Experiment 3: exact-match scoring of the stress tests. Standard library only.

    python3 analyze_stress.py --results <run dir with <cell>/<method>.jsonl> --targets targets.jsonl --output <dir>

Scores per answer:
  needles  recall = share of the k codes that appear in the answer; exact = all k appear and no other 6-digit number.
  multihop exact = the true city appears and no distractor city appears.
  neardup  exact = the asked count appears and the other split's count does not.
Intervals: paired bootstrap over the 50 instances of a cell, 10,000 resamples, seed 20261112, 95% percentile.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import re
from pathlib import Path

METHODS = ("snapkv", "pyramidkv", "adakv", "headkv")
NAMES = {"FullKV": "FullKV", "snapkv": "SnapKV", "pyramidkv": "PyramidKV", "adakv": "Ada-SnapKV", "headkv": "HeadKV-R2"}
LEVELS = ("1", "2.5", "10")


def score(target, prediction):
    kind = target["kind"]
    if kind == "needles":
        found = set(re.findall(r"(?<!\d)\d{6}(?!\d)", prediction))
        codes = set(target["codes"])
        recall = len(found & codes) / len(codes)
        return {"exact": float(found == codes), "recall": recall}
    text = prediction.lower()
    if kind == "multihop":
        ok = target["answer"].lower() in text and not any(d.lower() in text for d in target["distractors"])
        return {"exact": float(ok), "recall": float(target["answer"].lower() in text)}
    numbers = set(re.findall(r"\d+", prediction.replace(",", "")))
    ok = target["answer"] in numbers and target["distractor"] not in numbers
    return {"exact": float(ok), "recall": float(target["answer"] in numbers)}


def bootstrap(diffs, seed=20261112, n=10000):
    rng = random.Random(seed)
    k = len(diffs)
    means = sorted(sum(diffs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    targets = {}
    text = gzip.open(args.targets, "rt").read() if args.targets.suffix == ".gz" else args.targets.read_text()
    for line in text.splitlines():
        if line.strip():
            row = json.loads(line)
            targets[row["id"]] = row
    cells = sorted({t["cell"] for t in targets.values()}, key=lambda c: list(dict.fromkeys(t["cell"] for t in targets.values())).index(c))
    scores, gpus, errors, missing = {}, set(), [], 0
    for cell in cells:
        for method in ("FullKV",) + METHODS:
            path = args.results / cell / f"{method}.jsonl"
            packed = args.results / "rows" / f"{cell}.jsonl.gz"
            if path.exists():
                rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
            elif packed.exists():
                rows = [r for r in map(json.loads, gzip.open(packed, "rt").read().splitlines()) if r["method"] == method]
            else:
                rows = []
            for r in rows:
                if r["status"] != "ok":
                    errors.append({k: r.get(k) for k in ("id", "method", "level", "error")})
                    continue
                gpus.add(r["gpu_name"])
                s = score(targets[r["id"]]["target"], r["prediction"])
                s["length_limit"] = r["termination_reason"] == "length_limit"
                scores[(r["id"], method, r["level"])] = s
    table, out = [], {"cells": {}, "gpus": sorted(gpus), "errors": errors}
    for cell in cells:
        ids = [i for i, t in targets.items() if t["cell"] == cell]
        full = [scores.get((i, "FullKV", "full")) for i in ids]
        entry = {"n": len(ids), "FullKV": None, "methods": {}}
        if all(full):
            entry["FullKV"] = {"exact": sum(s["exact"] for s in full) / len(ids), "recall": sum(s["recall"] for s in full) / len(ids)}
        else:
            missing += sum(s is None for s in full)
        for method in METHODS:
            for level in LEVELS:
                got = [scores.get((i, method, level)) for i in ids]
                if not all(got):
                    missing += sum(s is None for s in got)
                    continue
                ex = sum(s["exact"] for s in got) / len(ids)
                rec = sum(s["recall"] for s in got) / len(ids)
                cell_out = {"exact": ex, "recall": rec, "length_limit": sum(s["length_limit"] for s in got)}
                if all(full):
                    d = [g["exact"] - f["exact"] for g, f in zip(got, full)]
                    cell_out["exact_minus_fullkv"] = sum(d) / len(d)
                    cell_out["ci95"] = bootstrap(d)
                    dr = [g["recall"] - f["recall"] for g, f in zip(got, full)]
                    cell_out["recall_minus_fullkv"] = sum(dr) / len(dr)
                    cell_out["recall_ci95"] = bootstrap(dr)
                entry["methods"][f"{method}@{level}"] = cell_out
        out["cells"][cell] = entry
    out["missing_answers"] = missing
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(out, indent=1) + "\n")

    lines = [f"GPUs: {', '.join(sorted(gpus))}. Missing answers: {missing}. Errors: {len(errors)}.", "",
             "Exact match (%) per cell. Columns: budget level as % of the prompt. FullKV is uncompressed.", "",
             "| Cell | FullKV | " + " | ".join(f"{NAMES[m]} {l}%" for m in METHODS for l in LEVELS) + " |",
             "|---|---:|" + "---:|" * (len(METHODS) * len(LEVELS))]
    for cell, e in out["cells"].items():
        f = f"{100 * e['FullKV']['exact']:.0f}" if e["FullKV"] else "–"
        vals = []
        for m in METHODS:
            for l in LEVELS:
                c = e["methods"].get(f"{m}@{l}")
                if c is None:
                    vals.append("–")
                else:
                    lo, hi = c.get("ci95", (None, None))
                    mark = "*" if lo is not None and (hi < 0 or lo > 0) else ""
                    vals.append(f"{100 * c['exact']:.0f}{mark}")
        lines.append(f"| {cell} | {f} | " + " | ".join(vals) + " |")
    lines += ["", "\\* the 95% paired-bootstrap interval of (method − FullKV) excludes zero.", "",
              "Needle recall (%): share of codes in the answer. * marks a recall interval that excludes zero.", "",
              "| Cell | FullKV | " + " | ".join(f"{NAMES[m]} {l}%" for m in METHODS for l in LEVELS) + " |",
              "|---|---:|" + "---:|" * (len(METHODS) * len(LEVELS))]
    for cell, e in out["cells"].items():
        if not cell.startswith("needles"):
            continue
        f = f"{100 * e['FullKV']['recall']:.0f}" if e["FullKV"] else "–"
        vals = []
        for m in METHODS:
            for l in LEVELS:
                c = e["methods"].get(f"{m}@{l}")
                if c is None:
                    vals.append("–")
                    continue
                lo, hi = c.get("recall_ci95", (None, None))
                vals.append(f"{100 * c['recall']:.0f}" + ("*" if lo is not None and (hi < 0 or lo > 0) else ""))
        lines.append(f"| {cell} | {f} | " + " | ".join(vals) + " |")
    (args.output / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
