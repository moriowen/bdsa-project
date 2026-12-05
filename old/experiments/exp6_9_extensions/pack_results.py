#!/usr/bin/env python3
"""Pack pulled Experiments 6 to 9 runs into compact, committed result folders.

    python pack_results.py --runs ../../../bdsa-runs-local --output results

Each run becomes <output>/<run>/rows/<cell>__<variant>.jsonl.gz plus targets.jsonl.gz (only the run's cells),
inputs_manifest.json and the plan files. The six Exp 6/9 level jobs stay separate (L50 ... L1), because each
job ran its own FullKV on its own GPU and comparisons pair only within one job.
"""
import argparse, gzip, json
from collections import defaultdict
from pathlib import Path

RUNS = ["exp7_tasks_20261113T0430Z", "exp8_qboth_20261113T0430Z"] + [
    f"exp6_9_mfqa_20261113T0520Z_L{l}" for l in ("50", "25", "10", "5", "2.5", "1")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    for run in RUNS:
        src = a.runs / run
        dst = a.output / (run.replace("_L", "/L") if run.startswith("exp6_9") else run)
        groups = defaultdict(list)
        for f in sorted(src.glob("*/*.jsonl")):
            for line in f.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    groups[(r["cell"], r["variant"])].append(r)
        (dst / "rows").mkdir(parents=True, exist_ok=True)
        for (cell, variant), rows in sorted(groups.items()):
            rows.sort(key=lambda r: (r["level"], r["id"]))
            with gzip.open(dst / "rows" / f"{cell}__{variant}.jsonl.gz", "wt", encoding="utf-8", compresslevel=9) as fh:
                fh.writelines(json.dumps(r, sort_keys=True) + "\n" for r in rows)
        cells = {c for c, _ in groups}
        targets = [l for l in (src / "targets.jsonl").read_text().splitlines() if l.strip() and json.loads(l)["cell"] in cells]
        with gzip.open(dst / "targets.jsonl.gz", "wt", encoding="utf-8", compresslevel=9) as fh:
            fh.writelines(t + "\n" for t in targets)
        (dst / "inputs_manifest.json").write_text((src / "manifest.json").read_text())
        print(run, "->", dst, sum(len(v) for v in groups.values()), "rows", len(targets), "targets")


if __name__ == "__main__":
    main()
