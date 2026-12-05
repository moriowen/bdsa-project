#!/usr/bin/env python3
"""Experiments 6 to 9: build the frozen input cells and the Slurm task plans.

Run on ICE with the pinned venv (transformers 4.44.2 for the frozen tokenizer), from the workspace:

    python ext/prepare_ext.py --workspace . --longbench ~/bdsa-longbench --output-dir ext/inputs

Cells (one JSONL file each, rows in the stress-runner format: input_ids, max_new_tokens, and per-level
capacities for snapkv, pyramidkv, adakv and headkv at equal predicted K/V bytes):

  multifieldqa_en          Exp 6 and 9. The 92 frozen main inputs, the 6 Experiment 2 levels, and the
                           capacities from the Experiment 2 capacity table (unchanged).
  hotpotqa, gov_report,    Exp 7. Pinned LongBench data (archive SHA-256 checked). Official prompt and
  passage_retrieval_en,    output limit. Inputs longer than the context are cut in the middle, as in the
  lcc                      official LongBench pred.py. lcc has no chat template, as in pred.py.
                           Levels 1, 2.5 and 10 percent.
  <stress cell>_both       Exp 8. The question-first stress instances (same seed, facts and haystack),
                           with the question repeated after the text. Levels 1, 2.5 and 10 percent.

Plans (plan_<experiment>.json): one entry per Slurm array task, with the cell, the ID range and the
variants. Every variant of an instance runs in the same task, so paired answers share one GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

CONTEXT_LIMIT = 8192
CHAT_RESERVE = 32  # chat-template tokens added after truncation; checked below
LAYERS, KV_HEADS, BYTES_PER_ROW = 32, 8, 512
SHORT_LEVELS = (("1", 0.01), ("2.5", 0.025), ("10", 0.10))
METHODS = ("snapkv", "pyramidkv", "adakv", "headkv")
ARCHIVE_SHA256 = "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
LONGBENCH = {  # file SHA-256 inside the pinned archive; count kept; seed for the subset
    "hotpotqa": ("a0005ab2a1bc2ac3a70352dccbf96cccc4e0aac6bb677f6a55180fa51b92ef6f", 200),
    "passage_retrieval_en": ("0f34d2955bfc9bd21ccaa3f4c5aa4e41263aaf83d3fb6002ff7118c134f1eabd", 200),
    "lcc": ("a35809a88d899f61c116690b12f9e96d443238852cedc1a9fe48d85bff6f7aa1", 200),
    "gov_report": ("d28112beb3a9b41d80aa390837fa1a31c9e3da84a5262009c97585cc49f597c4", 100),
}
NO_CHAT = ("lcc",)
MIN_TOKENS = 1600  # 1% of the prompt must leave at least 16 rows per head (window is 8)
SUBSET_SEED = "exp7/subset/20261112"
STRESS_BOTH = ("Read the question first. Then read the text and answer the question.\n\n"
               "Question: {input}\n\n{context}\n\n"
               "Now, answer this question: {input}\nOnly give me the answer and do not output any other words.\n\n"
               "Answer:")
STRESS_CELLS = (  # (new cell, question-first source cell, v2 settings, input dir with the source rows)
    ("needles_1_both", "needles_1_first", False, "inputs"),
    ("multihop_both", "multihop_first", False, "inputs"),
    ("neardup_both", "neardup_first", False, "inputs"),
    ("needles_4_both", "needles_4_first", True, "inputs_v2"),
    ("needles_16_both", "needles_16_first", True, "inputs_v2"),
    ("needles_32_both", "needles_32_first", True, "inputs_v2"),
)
EXP6_9_VARIANTS = ["FullKV", "snapkv", "adakv", "headkv", "streamingllm", "h2o", "adakv_uniform", "headkv_shuffled"]
EXP7_VARIANTS = ["FullKV", "snapkv", "pyramidkv", "adakv", "headkv", "streamingllm", "h2o"]
EXP8_VARIANTS = ["FullKV", "snapkv", "pyramidkv", "adakv", "headkv"]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snap_rows(fraction, length):
    return int(math.floor(fraction * length + 0.5))


def level_table(predictor, length, levels):
    out = {}
    for label, fraction in levels:
        c = snap_rows(fraction, length)
        target_rows = LAYERS * KV_HEADS * c
        methods = {}
        for method in METHODS:
            if method in ("snapkv", "adakv"):
                capacity, deviation = c, 0.0
            else:
                capacity, deviation = predictor.best(method, length, target_rows)
            methods[method] = {"capacity": capacity, "predicted_rows": round(target_rows * (1 + deviation)),
                               "deviation": deviation}
        out[label] = {"fraction": fraction, "snap_rows_per_head": c, "target_bytes": target_rows * BYTES_PER_ROW,
                      "methods": methods}
    return out


def write_cell(out_dir, cell, rows, manifest, experiment):
    payload = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows).encode()
    path = out_dir / f"{cell}.jsonl"
    path.write_bytes(payload)
    lengths = [r["input_token_count"] for r in rows]
    entry = {"cell": cell, "experiment": experiment, "file": path.name, "sha256": sha(payload), "count": len(rows),
             "input_tokens_min": min(lengths), "input_tokens_max": max(lengths)}
    manifest["cells"].append(entry)
    print(json.dumps(entry), flush=True)


def build_multifieldqa(ws, rp, out_dir, manifest, targets):
    table = rp.load_json(ws / "sweep/capacity_table.json")
    config, prep, rows = rp.validate_artifacts(ws / "ice/main_config.json")
    out = []
    for row in rows:
        q = table["questions"][row["id"]]
        rp.require(q["input_token_count"] == row["input_token_count"], "Capacity table length differs.")
        out.append({"id": row["id"], "cell": "multifieldqa_en", "evaluation_order": row["evaluation_order"],
                    "input_ids": row["input_ids"], "input_token_count": row["input_token_count"],
                    "input_token_ids_sha256": row["input_token_ids_sha256"],
                    "max_new_tokens": config["generation"]["max_new_tokens"], "levels": q["levels"]})
    manifest["sources"]["capacity_table.json"] = rp.file_sha256(ws / "sweep/capacity_table.json")
    write_cell(out_dir, "multifieldqa_en", out, manifest, "exp6_9")


def truncate_middle(tokenizer, prompt, limit):
    ids = tokenizer(prompt, truncation=False, add_special_tokens=False).input_ids
    if len(ids) <= limit:
        return prompt, False
    half = limit // 2
    return (tokenizer.decode(ids[:half], skip_special_tokens=True)
            + tokenizer.decode(ids[-half:], skip_special_tokens=True)), True


def build_longbench(ws, rp, tokenizer, predictor, lb_dir, out_dir, manifest, targets):
    lb = ws / "vendor/LongBench/LongBench/config"
    prompts = json.loads((lb / "dataset2prompt.json").read_text())
    maxlen = json.loads((lb / "dataset2maxlen.json").read_text())
    manifest["sources"]["longbench_archive_sha256"] = ARCHIVE_SHA256
    for dataset, (file_sha, keep) in LONGBENCH.items():
        path = lb_dir / f"{dataset}.jsonl"
        rp.require(rp.file_sha256(path) == file_sha, f"{dataset}: data file differs from the pinned archive.")
        manifest["sources"][f"{dataset}.jsonl"] = file_sha
        data = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        max_new = maxlen[dataset]
        built, skipped = [], {"short": 0}
        truncated = 0
        for item in data:
            prompt = prompts[dataset].format(**item)
            limit = CONTEXT_LIMIT - max_new - CHAT_RESERVE
            while True:
                text, cut = truncate_middle(tokenizer, prompt, limit)
                if dataset in NO_CHAT:
                    ids = tokenizer(text, truncation=False).input_ids  # BOS added, as in pred.py
                else:
                    ids = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=True,
                                                        add_generation_prompt=True)
                if len(ids) + max_new <= CONTEXT_LIMIT:
                    break
                limit -= 16  # decode/re-encode can add tokens; tighten and retry
            if len(ids) < MIN_TOKENS:
                skipped["short"] += 1
                continue
            truncated += cut
            built.append((item, ids, cut))
        rng = random.Random(f"{SUBSET_SEED}/{dataset}")
        order = list(range(len(built)))
        rng.shuffle(order)
        chosen = sorted(order[:keep])
        rows = []
        for index in chosen:
            item, ids, cut = built[index]
            qid = item.get("_id") or sha(json.dumps(item, sort_keys=True).encode())[:24]
            length = len(ids)
            rows.append({"id": qid, "cell": dataset, "input_ids": ids, "input_token_count": length,
                         "input_token_ids_sha256": rp.token_hash(ids), "max_new_tokens": max_new,
                         "truncated": cut, "levels": level_table(predictor, length, SHORT_LEVELS)})
            targets.append({"id": qid, "cell": dataset, "target": {"kind": "longbench", "dataset": dataset,
                            "answers": item["answers"], "all_classes": item.get("all_classes"),
                            "length": item.get("length"), "truncated": cut}})
        manifest.setdefault("selection", {})[dataset] = {"source_count": len(data), "eligible": len(built),
                                                         "kept": len(rows), "skipped": skipped,
                                                         "truncated_in_eligible": truncated}
        write_cell(out_dir, dataset, rows, manifest, "exp7")


def build_both(ws, rp, tokenizer, predictor, out_dir, manifest, targets):
    sys.path.insert(0, str(ws / "stress"))
    import prepare_stress as ps
    data_path = ws / "data/multifieldqa_en.jsonl"
    pool = ps.paragraphs([json.loads(line) for line in data_path.read_text().splitlines() if line.strip()])
    manifest["sources"]["prepare_stress.py"] = rp.file_sha256(ws / "stress/prepare_stress.py")
    for cell, source, v2, in_dir in STRESS_CELLS:
        ps.CODES_ONLY_SUFFIX, ps.PER_NEEDLE_TOKENS = (" Give only the codes, separated by commas.", 6) if v2 else ("", 4)
        src_rows = [json.loads(line) for line in (ws / "stress" / in_dir / f"{source}.jsonl").read_text().splitlines() if line.strip()]
        rows = []
        for src in src_rows:
            i = src["instance"]
            rng = random.Random(f"exp3/{source}/{i}")  # the question-first seed: same facts and haystack
            kind = src["kind"]
            if kind == "needles":
                facts, question, target = ps.facts_needles(rng, src["needle_count"])
            elif kind == "multihop":
                facts, question, target = ps.facts_multihop(rng)
            else:
                facts, question, target = ps.facts_neardup(rng)
            context, placed = ps.build_context(rng, pool, tokenizer, facts)
            rp.require(target == src["target"] and question == src["question"] and placed == src["facts"],
                       f"{cell}-{i}: instance differs from its question-first source.")
            prompt = STRESS_BOTH.format(context=context, input=question)
            ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)
            rp.require(len(ids) + src["max_new_tokens"] <= CONTEXT_LIMIT, "Input too long.")
            qid = f"{cell}-{i:02d}"
            rows.append({"id": qid, "cell": cell, "kind": kind, "needle_count": src["needle_count"],
                         "question_position": "both", "instance": i, "source_id": src["id"], "question": question,
                         "target": target, "facts": placed, "max_new_tokens": src["max_new_tokens"],
                         "input_token_count": len(ids), "input_token_ids_sha256": rp.token_hash(ids), "input_ids": ids,
                         "levels": level_table(predictor, len(ids), SHORT_LEVELS)})
            targets.append({"id": qid, "cell": cell, "target": target})
        write_cell(out_dir, cell, rows, manifest, "exp8")


def plans(manifest, out_dir):
    def shards(cell, count, size, variants):
        return [{"cell": cell, "start": s, "end": min(count, s + size), "variants": variants}
                for s in range(0, count, size)]
    counts = {c["cell"]: c["count"] for c in manifest["cells"]}
    plan = {
        # One task per level. Every task also runs FullKV, SnapKV, Ada and HeadKV, for same-GPU pairs.
        "exp6_9": [{"cell": "multifieldqa_en", "start": 0, "end": counts["multifieldqa_en"], "variants": EXP6_9_VARIANTS,
                    "levels": [label]} for label in ("50", "25", "10", "5", "2.5", "1")],
        "exp7": (shards("hotpotqa", counts["hotpotqa"], 100, EXP7_VARIANTS)
                 + shards("passage_retrieval_en", counts["passage_retrieval_en"], 100, EXP7_VARIANTS)
                 + shards("lcc", counts["lcc"], 100, EXP7_VARIANTS)
                 + shards("gov_report", counts["gov_report"], 10, EXP7_VARIANTS)),
        "exp8": [t for cell, *_ in STRESS_CELLS for t in shards(cell, counts[cell], 25, EXP8_VARIANTS)],
    }
    for name, tasks in plan.items():
        for index, t in enumerate(tasks):
            t["index"] = index
            t.setdefault("levels", [l for l, _ in SHORT_LEVELS])
        (out_dir / f"plan_{name}.json").write_text(json.dumps({"experiment": name, "tasks": tasks}, indent=1) + "\n")
        print(f"plan_{name}.json: {len(tasks)} tasks", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--longbench", type=Path, required=True, help="folder with the pinned LongBench JSONL files")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    ws = args.workspace.resolve()
    sys.path.insert(0, str(ws))
    sys.path.insert(0, str(ws / "sweep"))
    import run_pilot as rp
    from sweep_capacity import Predictor
    import transformers
    from transformers import AutoTokenizer
    rp.require(transformers.__version__ == "4.44.2", "Use the pinned transformers 4.44.2.")
    tokenizer = AutoTokenizer.from_pretrained(str(ws / "model_metadata"), use_fast=True, local_files_only=True)
    predictor = Predictor(rp, rp.load_json(ws / "ice/main_config.json"))
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": 1, "experiments": ["exp6_9", "exp7", "exp8"], "cells": [],
                "sources": {"main_config.json": rp.file_sha256(ws / "ice/main_config.json"),
                            "run_pilot.py": rp.file_sha256(ws / "run_pilot.py"),
                            "dataset2prompt.json": rp.file_sha256(ws / "vendor/LongBench/LongBench/config/dataset2prompt.json"),
                            "dataset2maxlen.json": rp.file_sha256(ws / "vendor/LongBench/LongBench/config/dataset2maxlen.json"),
                            "prepare_ext.py": rp.file_sha256(Path(__file__))}}
    targets = []
    build_multifieldqa(ws, rp, out_dir, manifest, targets)
    build_longbench(ws, rp, tokenizer, predictor, args.longbench, out_dir, manifest, targets)
    build_both(ws, rp, tokenizer, predictor, out_dir, manifest, targets)
    (out_dir / "targets.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in targets))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    plans(manifest, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
