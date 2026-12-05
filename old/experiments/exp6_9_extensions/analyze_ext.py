#!/usr/bin/env python3
"""Experiments 6 to 9: score the answers and compare variants with paired bootstraps.

    python analyze_ext.py --results <run dir> --targets <targets.jsonl[.gz]> --workspace ../../main/workspace \
        --output <dir> [--first-results <exp3 v1 run> <exp3 v2 run>]

Scores:
  LongBench cells and multifieldqa_en: the official metric of the pinned LongBench metrics.py
  (qa_f1_score, rouge_score, retrieval_score, code_sim_score), maximum over the reference answers,
  times 100. Needs the packages rouge, fuzzywuzzy and jieba (metrics.py imports them).
  Stress cells (*_both): exact match and recall, as in exp3_stress/analyze_stress.py.

Comparisons (paired over the instances of a cell, same task and so the same GPU, except "both vs first"):
  every variant against FullKV; streamingllm, h2o and adakv_uniform against snapkv; headkv_shuffled
  against headkv; adakv against adakv_uniform. With --first-results, each *_both answer is paired with
  the same method, level and instance in the question-first cell of Experiment 3 (other run, maybe other GPU).
Intervals: 10,000 resamples, seed 20261112, 95% percentile.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp3_stress"))
from analyze_stress import score as stress_score  # noqa: E402

REFS = {"streamingllm": "snapkv", "h2o": "snapkv", "adakv_uniform": "snapkv", "headkv_shuffled": "headkv",
        "adakv": "adakv_uniform"}
ORDER = ["FullKV", "snapkv", "pyramidkv", "adakv", "headkv", "streamingllm", "h2o", "adakv_uniform", "headkv_shuffled"]
METRIC = {"multifieldqa_en": "qa_f1_score", "hotpotqa": "qa_f1_score", "gov_report": "rouge_score",
          "passage_retrieval_en": "retrieval_score", "lcc": "code_sim_score"}


def read_jsonl(path):
    text = gzip.open(path, "rt", encoding="utf-8").read() if str(path).endswith(".gz") else Path(path).read_text()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def bootstrap(diffs, seed=20261112, n=10000):
    rng = random.Random(seed)
    k = len(diffs)
    means = sorted(sum(diffs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def load_rows(results):
    rows = []
    packed = results / "rows"
    if packed.exists():
        for p in sorted(packed.glob("*.jsonl.gz")):
            rows += read_jsonl(p)
    else:
        for p in sorted(results.glob("*/*.jsonl")):
            rows += read_jsonl(p)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--targets", type=Path, required=True)
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--first-results", type=Path, nargs="*", default=[])
    args = ap.parse_args(argv)
    sys.path.insert(0, str(args.workspace / "vendor/LongBench/LongBench"))
    import metrics  # pinned LongBench metrics
    targets = {t["id"]: t for t in read_jsonl(args.targets)}
    for item in read_jsonl(args.workspace / "data/multifieldqa_en.jsonl"):
        targets.setdefault(item["_id"], {"id": item["_id"], "cell": "multifieldqa_en",
                                         "target": {"kind": "longbench", "dataset": "multifieldqa_en",
                                                    "answers": item["answers"], "all_classes": item.get("all_classes")}})

    def score(row):
        t = targets[row["id"]]["target"]
        if t["kind"] == "longbench":
            fn = getattr(metrics, METRIC[t["dataset"]])
            value = max(fn(row["prediction"], gt, all_classes=t.get("all_classes")) for gt in t["answers"])
            return {"score": 100 * value}
        s = stress_score(t, row["prediction"])
        return {"score": 100 * s["exact"], "recall": 100 * s["recall"]}

    scores, errors, gpus, lengthcap = {}, [], {}, {}
    for r in load_rows(args.results):
        if r["status"] != "ok":
            errors.append({k: r.get(k) for k in ("id", "variant", "level", "error")})
            continue
        key = (r["cell"], r["variant"], r["level"], r["id"])
        scores[key] = score(r)
        gpus.setdefault(r["cell"], set()).add(r["gpu_name"])
        lengthcap[key] = r["termination_reason"] == "length_limit"
    first = {}
    for run in args.first_results:
        for r in load_rows(run):
            if r["status"] == "ok" and r["cell"].endswith("_first"):
                first[(r["cell"], r["method"], r["level"], r["id"])] = stress_score(
                    read_first_target(run, r["id"]), r["prediction"])

    out = {"cells": {}, "errors": errors, "gpus": {c: sorted(g) for c, g in gpus.items()}}
    lines = [f"Errors: {len(errors)}.", ""]
    cells = sorted({k[0] for k in scores}, key=lambda c: list(METRIC).index(c) if c in METRIC else 99)
    for cell in cells:
        ids = sorted({k[3] for k in scores if k[0] == cell})
        variants = [v for v in ORDER if any(k[0] == cell and k[1] == v for k in scores)]
        levels = sorted({k[2] for k in scores if k[0] == cell and k[2] != "full"}, key=lambda x: -float(x))
        entry = {"n": len(ids), "metric": METRIC.get(cell, "exact match"), "gpus": out["gpus"][cell], "values": {}}
        full = [scores.get((cell, "FullKV", "full", i)) for i in ids]
        complete_full = all(full)
        if complete_full:
            entry["values"]["FullKV"] = {"mean": sum(s["score"] for s in full) / len(ids)}
            if "recall" in full[0]:
                entry["values"]["FullKV"]["recall"] = sum(s["recall"] for s in full) / len(ids)
        for v in variants:
            if v == "FullKV":
                continue
            for level in levels:
                got = [scores.get((cell, v, level, i)) for i in ids]
                if not all(got):
                    entry["values"][f"{v}@{level}"] = {"missing": sum(g is None for g in got)}
                    continue
                e = {"mean": sum(g["score"] for g in got) / len(ids),
                     "length_limit": sum(lengthcap[(cell, v, level, i)] for i in ids)}
                if "recall" in got[0]:
                    e["recall"] = sum(g["recall"] for g in got) / len(ids)
                comparisons = {"FullKV": full if complete_full else None}
                if v in REFS:
                    ref = [scores.get((cell, REFS[v], level, i)) for i in ids]
                    comparisons[REFS[v]] = ref if all(ref) else None
                for name, ref in comparisons.items():
                    if ref is None:
                        continue
                    for field in ("score", "recall"):
                        if field not in got[0]:
                            continue
                        d = [g[field] - f[field] for g, f in zip(got, ref)]
                        e[f"{field}_minus_{name}"] = sum(d) / len(d)
                        e[f"{field}_minus_{name}_ci95"] = bootstrap(d)
                if first and cell.endswith("_both"):
                    src = cell.replace("_both", "_first")
                    pairs = []
                    for i in ids:
                        sid = targets_source(args, i)
                        f = first.get((src, v, level, sid))
                        if f is not None:
                            pairs.append((scores[(cell, v, level, i)], f))
                    if len(pairs) == len(ids):
                        for field, k in (("score", "exact"), ("recall", "recall")):
                            d = [g[field] - 100 * f[k] for g, f in pairs]
                            e[f"{field}_minus_first"] = sum(d) / len(d)
                            e[f"{field}_minus_first_ci95"] = bootstrap(d)
                entry["values"][f"{v}@{level}"] = e
        if first and cell.endswith("_both") and complete_full:
            src = cell.replace("_both", "_first")
            pairs = [(scores[(cell, "FullKV", "full", i)], first.get((src, "FullKV", "full", targets_source(args, i)))) for i in ids]
            if all(p[1] for p in pairs):
                for field, k in (("score", "exact"), ("recall", "recall")):
                    d = [g[field] - 100 * f[k] for g, f in pairs]
                    entry["values"]["FullKV"][f"{field}_minus_first"] = sum(d) / len(d)
                    entry["values"]["FullKV"][f"{field}_minus_first_ci95"] = bootstrap(d)
        out["cells"][cell] = entry
        lines += table(cell, entry, variants, levels)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    (args.output / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


_SOURCE = {}


def targets_source(args, qid):
    """Question-first source ID of a *_both instance: same cell stem and instance number."""
    cell, num = qid.rsplit("-", 1)
    return f"{cell.replace('_both', '_first')}-{num}"


_FIRST_TARGETS = {}


def read_first_target(run, qid):
    if run not in _FIRST_TARGETS:
        path = run / "targets.jsonl.gz"
        if not path.exists():
            path = run / "targets.jsonl"
        _FIRST_TARGETS[run] = {t["id"]: t["target"] for t in read_jsonl(path)}
    return _FIRST_TARGETS[run][qid]


def mark(e, key):
    lo, hi = e.get(f"{key}_ci95", (None, None))
    return "*" if lo is not None and (hi < 0 or lo > 0) else ""


def table(cell, entry, variants, levels):
    rows = [f"## {cell} ({entry['metric']}, n = {entry['n']}, GPUs: {', '.join(entry['gpus'])})", "",
            "Mean score. Brackets: difference against FullKV, then against the reference variant where one exists. "
            "* = 95% paired-bootstrap interval excludes zero.", "",
            "| Variant | " + " | ".join(f"{l}%" for l in levels) + " |", "|---|" + "---:|" * len(levels)]
    full = entry["values"].get("FullKV")
    if full:
        rows.append(f"| FullKV | {full['mean']:.1f}" + " |" * len(levels))
    for v in variants:
        if v == "FullKV":
            continue
        cells = []
        for l in levels:
            e = entry["values"].get(f"{v}@{l}", {})
            if "mean" not in e:
                cells.append("–")
                continue
            text = f"{e['mean']:.1f}"
            parts = []
            if "score_minus_FullKV" in e:
                parts.append(f"{e['score_minus_FullKV']:+.1f}{mark(e, 'score_minus_FullKV')}")
            ref = REFS.get(v)
            if ref and f"score_minus_{ref}" in e:
                parts.append(f"vs {ref} {e[f'score_minus_{ref}']:+.1f}{mark(e, f'score_minus_{ref}')}")
            if "score_minus_first" in e:
                parts.append(f"vs first {e['score_minus_first']:+.1f}{mark(e, 'score_minus_first')}")
            if "recall" in e:
                parts.append(f"recall {e['recall']:.0f}")
            cells.append(text + (f" ({'; '.join(parts)})" if parts else ""))
        rows.append(f"| {v} | " + " | ".join(cells) + " |")
    return rows + [""]


if __name__ == "__main__":
    raise SystemExit(main())
