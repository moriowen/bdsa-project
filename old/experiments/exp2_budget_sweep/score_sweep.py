#!/usr/bin/env python3
"""Score the Experiment 2 budget sweep. Standard library only.

    python3 score_sweep.py --workspace ../../main/workspace --results results/<EXP_ID> --output results/<EXP_ID>/analysis
    python3 score_sweep.py --workspace ../../main/workspace --check-16mib     # bootstrap check on the completed run

F1 is the official LongBench qa_f1_score (max over references), a word-overlap
score, not correctness. Intervals: paired bootstrap over questions, 10,000
resamples, fixed seed, percentile 95%.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
from pathlib import Path

METHODS = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")
COMPRESSED = METHODS[1:]
LEVELS = ("50", "25", "10", "5", "2.5", "1")  # largest budget first
RESAMPLES, SEED = 10_000, 20261112


def read_jsonl(path):
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("status") == "ok":
                    rows[row["id"]] = row  # last ok record wins (resumes append)
    return rows


def load_rows(results: Path):
    """Main-run answers by level and method, from raw rows or the committed answers.jsonl.gz."""
    compact = results / "answers.jsonl.gz"
    if compact.exists():
        import gzip
        rows = {level: {m: {} for m in METHODS} for level in LEVELS}
        with gzip.open(compact, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["status"] == "ok" and row["run_kind"] == "main":
                    rows[row["level"]][row["method"]][row["id"]] = row
        return rows
    return {level: {m: read_jsonl(results / f"level_{level}" / f"{m}.jsonl") for m in METHODS} for level in LEVELS}


def bootstrap(diffs, resamples=RESAMPLES, seed=SEED):
    """Percentile CI of the mean of paired per-question differences (F1 points)."""
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return {"mean": sum(diffs) / n, "low": means[int(0.025 * resamples)], "high": means[int(0.975 * resamples) - 1], "n": n}


class Scorer:
    def __init__(self, workspace: Path):
        sys.path.insert(0, str(workspace.resolve()))
        import score_pilot as sp
        self.metric = sp.load_official_metric(workspace / "vendor/LongBench/LongBench/metrics.py")
        self.reference_max_f1 = sp.reference_max_f1
        self.data = {}
        for line in (workspace / "data/multifieldqa_en.jsonl").read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                self.data[row["_id"]] = row
        config = json.loads((workspace / "ice/main_config.json").read_text())
        self.inputs = [json.loads(line) for line in (workspace / config["inputs"]["main_input_tokens_file"]).read_text().splitlines()]
        self.ids = [row["id"] for row in self.inputs]

    def f1(self, row):
        return 100 * self.reference_max_f1(row["prediction"], self.data[row["id"]]["answers"], self.metric)


def evidence_features(text, answers):
    """Where a reference answer string first appears in the context (character based)."""
    norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
    context = norm(text)
    best = None
    for answer in answers:
        a = norm(answer)
        if len(a) < 3:
            continue
        count = context.count(a)
        if count:
            position = context.find(a) / max(1, len(context))
            if best is None or count > best[1]:
                best = (position, count)
    return {"answer_found": best is not None, "relative_position": None if best is None else round(best[0], 4),
            "occurrences": 0 if best is None else best[1]}


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    try:
        return round(statistics.correlation(rx, ry), 3)
    except statistics.StatisticsError:
        return None


def check_16mib(scorer, workspace):
    run = workspace / "runs/main_16mib_trace_20261103/main"
    rows = {m: read_jsonl(run / f"{m}.jsonl") for m in METHODS}
    f1 = {m: {q: scorer.f1(rows[m][q]) for q in scorer.ids} for m in METHODS}
    out = {}
    for m in COMPRESSED:
        ci = bootstrap([f1[m][q] - f1["FullKV"][q] for q in scorer.ids])
        out[m] = {"f1": round(statistics.mean(f1[m].values()), 2), "delta": round(ci["mean"], 2),
                  "ci": [round(ci["low"], 1), round(ci["high"], 1)]}
    out["FullKV"] = {"f1": round(statistics.mean(f1["FullKV"].values()), 2)}
    print(json.dumps(out, indent=1))
    return out


def analyze(scorer, results: Path, workspace: Path):
    rows = load_rows(results)
    reference_fullkv = read_jsonl(workspace / "runs/main_16mib_trace_20261103/main/FullKV.jsonl")
    report = {"levels": {}, "fullkv_identity": {}, "pairs": {}, "critical_budget": {}, "notes": []}
    f1 = {}
    for level in LEVELS:
        full = rows[level]["FullKV"]
        complete = [q for q in scorer.ids if q in full]
        same = sum(full[q]["generated_token_ids"] == reference_fullkv[q]["generated_token_ids"] for q in complete if q in reference_fullkv)
        gpus = sorted({r["gpu_name"] for m in METHODS for r in rows[level][m].values()})
        report["fullkv_identity"][level] = {"compared": len(complete), "identical_to_16mib_run": same, "gpus": gpus}
        level_out = {}
        for m in METHODS:
            got = rows[level][m]
            f1[(level, m)] = {q: scorer.f1(got[q]) for q in got}
            entry = {"answers": len(got), "f1": round(statistics.mean(f1[(level, m)].values()), 2) if len(got) == 92 else None}
            if m != "FullKV":
                both = [q for q in scorer.ids if q in got and q in full]
                if both:
                    ci = bootstrap([f1[(level, m)][q] - f1[(level, "FullKV")][q] for q in both])
                    entry.update(delta_vs_fullkv=round(ci["mean"], 2), ci95=[round(ci["low"], 2), round(ci["high"], 2)], paired_n=len(both),
                                 identical_to_fullkv=sum(got[q]["generated_token_ids"] == full[q]["generated_token_ids"] for q in both),
                                 matched_cells=sum(bool(got[q].get("matched")) for q in both),
                                 mean_measured_mib=round(statistics.mean(got[q]["measured_prefill_bytes"] for q in both) / 2**20, 2),
                                 breaking=ci["mean"] < -2)
            level_out[m] = entry
        report["levels"][level] = level_out
        pairs = {}
        for i, a in enumerate(COMPRESSED):
            for b in COMPRESSED[i + 1:]:
                ra, rb = rows[level][a], rows[level][b]
                common = [q for q in scorer.ids if q in ra and q in rb]
                matched = [q for q in common if ra[q].get("matched") and rb[q].get("matched")]
                if not common:
                    continue
                item = {"all": bootstrap([f1[(level, a)][q] - f1[(level, b)][q] for q in common])}
                if len(matched) >= 10:
                    item["matched_only"] = bootstrap([f1[(level, a)][q] - f1[(level, b)][q] for q in matched])
                for key in list(item):
                    ci = item[key]
                    item[key] = {"mean": round(ci["mean"], 2), "ci95": [round(ci["low"], 2), round(ci["high"], 2)], "n": ci["n"],
                                 "excludes_zero": ci["low"] > 0 or ci["high"] < 0}
                both = [k for k in ("all", "matched_only") if k in item]
                item["settled"] = len({item[k]["excludes_zero"] and (item[k]["mean"] > 0) for k in both}) == 1 and \
                    len({item[k]["excludes_zero"] for k in both}) == 1
                pairs[f"{a} - {b}"] = item
        report["pairs"][level] = pairs
    # Critical budget: smallest level whose answer equals FullKV (same task) and stays equal at every larger level.
    features = {q: evidence_features(scorer.data[q]["context"], scorer.data[q]["answers"]) for q in scorer.ids}
    length = {row["id"]: row["input_token_count"] for row in scorer.inputs}
    for m in COMPRESSED:
        per_q, nonmono = {}, 0
        for q in scorer.ids:
            ok_tok, ok_f1 = [], []
            for level in LEVELS:
                r, full = rows[level][m].get(q), rows[level]["FullKV"].get(q)
                if r is None or full is None:
                    ok_tok.append(None)
                    ok_f1.append(None)
                    continue
                ok_tok.append(r["generated_token_ids"] == full["generated_token_ids"])
                ok_f1.append(f1[(level, m)][q] >= f1[(level, "FullKV")][q])
            def critical(flags):
                if None in flags:
                    return None
                best = "above 50"
                for level, flag in zip(LEVELS, flags):
                    if not flag:
                        break
                    best = level
                return best
            if None not in ok_tok and any(ok_tok[i + 1] and not ok_tok[i] for i in range(len(ok_tok) - 1)):
                nonmono += 1
            per_q[q] = {"token_identical": critical(ok_tok), "f1_at_least_fullkv": critical(ok_f1)}
        order = {"above 50": 0, **{lvl: i + 1 for i, lvl in enumerate(LEVELS)}}  # larger index = smaller budget OK
        usable = [q for q in scorer.ids if per_q[q]["token_identical"] is not None]
        score = [order[per_q[q]["token_identical"]] for q in usable]
        found = [q for q in usable if features[q]["answer_found"]]
        report["critical_budget"][m] = {
            "counts_token_identical": {k: sum(per_q[q]["token_identical"] == k for q in usable) for k in ["above 50", *LEVELS]},
            "counts_f1": {k: sum(per_q[q]["f1_at_least_fullkv"] == k for q in usable) for k in ["above 50", *LEVELS]},
            "non_monotone_questions": nonmono,
            "spearman_tolerance_vs_prompt_length": spearman(score, [length[q] for q in usable]),
            "spearman_tolerance_vs_answer_position": spearman([order[per_q[q]["token_identical"]] for q in found],
                                                              [features[q]["relative_position"] for q in found]),
            "spearman_tolerance_vs_answer_occurrences": spearman([order[per_q[q]["token_identical"]] for q in found],
                                                                 [features[q]["occurrences"] for q in found]),
            "per_question": per_q}
    report["features"] = features
    report["notes"].append("Tolerance index: 0 = needs more than 50%, 6 = still identical at 1%. Positive Spearman = "
                           "higher feature value tolerates smaller budgets. Correlations only.")
    report["notes"].append(f"{6 * 10} pairwise intervals per table; about 3 can exclude zero by chance.")
    return report


def markdown(report):
    lines = ["# Experiment 2 results: F1 against budget", "",
             "F1 is LongBench word overlap (0 to 100), not correctness. Delta = method minus FullKV from the same Slurm task "
             "(same GPU), paired bootstrap 95% interval.", "",
             "| Level | Method | Answers | F1 | Delta vs FullKV | 95% interval | Same tokens as FullKV | Bytes matched | Mean prefill MiB |",
             "|---|---|---:|---:|---:|---|---:|---:|---:|"]
    for level, methods in report["levels"].items():
        for m, e in methods.items():
            if m == "FullKV":
                lines.append(f"| {level}% | FullKV | {e['answers']} | {e['f1']} | | | | | |")
            elif "delta_vs_fullkv" in e:
                lines.append(f"| {level}% | {m} | {e['answers']} | {e['f1']} | {e['delta_vs_fullkv']:+.2f} | "
                             f"{e['ci95'][0]:+.1f} to {e['ci95'][1]:+.1f} | {e['identical_to_fullkv']} | {e['matched_cells']} | {e['mean_measured_mib']} |")
    lines += ["", "## FullKV in each task against the completed 16 MiB run", "", "| Level | GPU | Identical answers |", "|---|---|---:|"]
    for level, e in report["fullkv_identity"].items():
        lines.append(f"| {level}% | {', '.join(e['gpus'])} | {e['identical_to_16mib_run']} / {e['compared']} |")
    lines += ["", "## Method pairs (A minus B)", "", "| Level | Pair | All questions | Matched bytes only | Settled |", "|---|---|---|---|---|"]
    for level, pairs in report["pairs"].items():
        for name, item in pairs.items():
            fmt = lambda c: f"{c['mean']:+.2f} ({c['ci95'][0]:+.1f} to {c['ci95'][1]:+.1f}, n={c['n']})"
            lines.append(f"| {level}% | {name} | {fmt(item['all'])} | {fmt(item['matched_only']) if 'matched_only' in item else 'n < 10'} | "
                         f"{'yes' if item['settled'] else 'no'} |")
    lines += ["", "## Critical budget (smallest level still token-identical to FullKV at that level and above)", "",
              "| Method | above 50% | 50 | 25 | 10 | 5 | 2.5 | 1 | Non-monotone | rho length | rho answer position | rho occurrences |",
              "|---|" + "---:|" * 11]
    for m, e in report["critical_budget"].items():
        c = e["counts_token_identical"]
        lines.append(f"| {m} | " + " | ".join(str(c[k]) for k in ["above 50", *LEVELS]) +
                     f" | {e['non_monotone_questions']} | {e['spearman_tolerance_vs_prompt_length']} | "
                     f"{e['spearman_tolerance_vs_answer_position']} | {e['spearman_tolerance_vs_answer_occurrences']} |")
    lines += ["", *[f"- {n}" for n in report["notes"]], ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-16mib", action="store_true")
    args = parser.parse_args(argv)
    scorer = Scorer(args.workspace)
    if args.check_16mib:
        check_16mib(scorer, args.workspace)
        return 0
    report = analyze(scorer, args.results, args.workspace)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(report, indent=1) + "\n")
    (args.output / "summary.md").write_text(markdown(report))
    print(markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
