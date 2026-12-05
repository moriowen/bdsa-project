#!/usr/bin/env python3
"""Experiment 1, automatic part: evidence check for every compressed answer that differs from FullKV.

Standard library only. Needs the main-run traces restored outside the checkout
(main/results/main_16mib_trace_20261103/README.md).

    python3 build_evidence_check.py --run-dir ../bdsa-restore/runs/main_16mib_trace_20261103 \
        --output evidence_check.json

Evidence for a question:
  literal   every reference answer that is an exact substring of the context (all occurrences);
  sentence  otherwise, the context sentence with the highest token F1 against the reference.
            This is a proxy. A reviewer must confirm it is the supporting passage.
Positions use the verified derived alignment (review/trace_retention_metrics.py).
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import string
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "review"))
import trace_retention_metrics as trm  # noqa: E402

METHODS = ("snapkv", "pyramidkv", "adakv", "headkv")


def normalize(text):
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def f1(prediction, reference):
    p, r = normalize(prediction).split(), normalize(reference).split()
    common = collections.Counter(p) & collections.Counter(r)
    same = sum(common.values())
    if not same:
        return 0.0
    precision, recall = same / len(p), same / len(r)
    return 2 * precision * recall / (precision + recall)


def sentences(context):
    for match in re.finditer(r"[^\n.!?]+[.!?]?", context):
        text = match.group().strip()
        if len(text) >= 20:
            yield text


def evidence_quotes(context, references):
    literal = sorted({r.strip() for r in references if r.strip() and r.strip() in context})
    if literal:
        return "literal", literal
    best = max(sentences(context), key=lambda s: max(f1(s, r) for r in references))
    return "sentence", [best]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    cases = trm.read_json(args.run_dir / "main/scoring/review_cases.json")["cases"]
    data = {json.loads(line)["_id"]: json.loads(line)
            for line in (REPO / "main/workspace/data/multifieldqa_en.jsonl").read_text().splitlines() if line.strip()}
    out = []
    for case in cases:
        qid = case["id"]
        full = case["methods"]["FullKV"]
        differing = [m for m in METHODS if case["methods"][m]["generated_token_ids"] != full["generated_token_ids"]] \
            if "generated_token_ids" in full else None
        if differing is None:
            differing = [m for m in METHODS if case["methods"][m]["prediction"] != full["prediction"]]
        if not differing:
            continue
        mapping, traces = trm.load_question(args.run_dir, qid)
        context = data[qid]["context"]
        kind, quotes = evidence_quotes(context, case["reference_answers"])
        spans = [span for quote in quotes for span in trm.occurrences(mapping["context"], quote)]
        positions = trm.source_positions(mapping, spans)
        for method in differing:
            heads = trm.prepare_trace(traces[method])
            metrics = trm.measure_positions(positions, heads)
            answer = case["methods"][method]
            out.append({
                "case_id": f"{method}-{case['evaluation_order']:03d}", "method": method, "question_id": qid,
                "evaluation_order": case["evaluation_order"], "question": case["question"],
                "reference_answers": case["reference_answers"],
                "fullkv_answer": full["prediction"], "fullkv_qa_f1": full["qa_f1"],
                "method_answer": answer["prediction"], "method_qa_f1": answer["qa_f1"],
                "f1_change": answer["qa_f1"] - full["qa_f1"],
                "evidence_kind": kind, "evidence_quotes": quotes, "evidence_token_count": len(positions),
                "evidence_union_coverage": metrics["union_token_coverage"],
                "evidence_token_retention_fraction": metrics["token_retention_fraction"],
                "evidence_all_tokens_head_pairs": metrics["all_tokens_pairs"],
                "evidence_retention_by_layer_band": [b["token_retention_fraction"] for b in metrics["layer_bands"]]})
    args.output.write_text(json.dumps({"schema_version": 1, "experiment": "exp1_failure_labels",
                                       "source_run": "main_16mib_trace_20261103", "cases": out}, indent=1) + "\n")
    print(json.dumps({"cases": len(out), "by_method": collections.Counter(c["method"] for c in out),
                      "literal": sum(c["evidence_kind"] == "literal" for c in out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
