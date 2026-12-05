#!/usr/bin/env python3
"""Summarize Experiment 5 rows into tables. Standard library only.

    python3 analyze_serving.py --results results/<EXP_ID> --output results/<EXP_ID>/analysis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

METHODS = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")


def load(results: Path):
    import gzip
    rows = []
    paths = sorted(results.glob("*_L*.jsonl")) or sorted((results / "rows").glob("*_L*.jsonl.gz"))
    for path in paths:
        text = gzip.open(path, "rt").read() if path.suffix == ".gz" else path.read_text()
        rows += [json.loads(line) for line in text.splitlines() if line.strip()]
    return rows


def pick(rows, **match):
    return [r for r in rows if all(r.get(k) == v for k, v in match.items())]


def summarize(rows):
    table = []
    lengths = sorted({r["length"] for r in rows})
    outputs = sorted({r["new_tokens"] for r in rows if r["kind"] == "max_users"})
    for length in lengths:
        for n in outputs:
            full = pick(rows, method="FullKV", length=length, kind="max_users", new_tokens=n)
            full_users = full[-1]["max_users"] if full else None
            for method in METHODS:
                for cap in pick(rows, method=method, length=length, kind="max_users", new_tokens=n):
                    budget = cap["budget"]
                    decode = {r["batch"]: r for r in pick(rows, method=method, length=length, kind="decode", new_tokens=n, budget=budget)}
                    prefill = pick(rows, method=method, length=length, kind="prefill", budget=budget)
                    top = decode.get(cap["max_users"]) or (decode[max(decode)] if decode else None)
                    table.append({
                        "length": length, "new_tokens": n, "method": method, "budget": budget,
                        "gpu": cap["gpu"], "max_users": cap["max_users"], "predicted_users": cap["predicted_users"],
                        "users_vs_fullkv": round(cap["max_users"] / full_users, 2) if full_users and cap["max_users"] else None,
                        "kv_mib_per_user_prefill": round(cap["kv_bytes_per_request_prefill"] / 2**20, 1),
                        "ttft_ms": round(1000 * prefill[-1]["ttft_median_seconds"], 1) if prefill else None,
                        "step_ms_b1": decode[1]["step_ms_median"] if 1 in decode else None,
                        "step_ms_b64": decode[64]["step_ms_median"] if 64 in decode else None,
                        "tokens_per_s_b64": decode[64]["tokens_per_second_median"] if 64 in decode else None,
                        "tokens_per_s_max": top["tokens_per_second_median"] if top else None,
                        "batch_at_max": top["batch"] if top else None})
    return table


def markdown(table):
    lines = ["# Experiment 5 results: users per GPU and decode speed", "",
             "Static batches: all users start and stop together. Prefill caches are copied per user. "
             "Step time is one decode step for the whole batch (CUDA events, median of 3 runs).", "",
             "| Prompt | Output | Method | Budget | GPU | Most users | Predicted | vs FullKV | Prefill KV MiB/user | TTFT ms | Step ms B=1 | Step ms B=64 | Tok/s B=64 | Tok/s at max (B) |",
             "|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    f = lambda x, d=1: "" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))
    for r in table:
        lines.append(f"| {r['length']} | {r['new_tokens']} | {r['method']} | {r['budget']}{'%' if r['budget'] != 'full' else ''} | {r['gpu']} | "
                     f"{f(r['max_users'])} | {f(r['predicted_users'])} | {f(r['users_vs_fullkv'], 2)} | {f(r['kv_mib_per_user_prefill'])} | "
                     f"{f(r['ttft_ms'])} | {f(r['step_ms_b1'])} | {f(r['step_ms_b64'])} | {f(r['tokens_per_s_b64'], 0)} | "
                     f"{f(r['tokens_per_s_max'], 0)} ({f(r['batch_at_max'])}) |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    table = summarize(load(args.results))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(table, indent=1) + "\n")
    (args.output / "summary.md").write_text(markdown(table))
    print(markdown(table))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
