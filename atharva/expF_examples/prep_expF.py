#!/usr/bin/env python3
"""Freeze Experiment F inputs: example-level analysis on HotpotQA, Qasper, MultiNews, LCC.

Same prompt, tokenizer, chat template, eligibility rule and 16 MiB capacities as
Experiment A. Only the sample changes: up to N eligible inputs per task, chosen by
SHA-256(salt + task + "/" + source_id) order (no look at any answer).

Usage (on ICE, inside the staged workspace):
  python prep_expF.py --ws <workspace> --data <data dir> --config <config_16mib.json>
                      --expa-prep <expA_ref/preparation.json> --run-dir <runs/RUN_ID> --per-task N [--count-only]
"""
import argparse, gzip, hashlib, json, sys
from pathlib import Path

TASKS4 = ("hotpotqa", "qasper", "multi_news", "lcc")
SALT = "expF_examples_20261202/"


def main():
    ap = argparse.ArgumentParser()
    for a in ("--ws", "--data", "--config", "--expa-prep", "--run-dir"):
        ap.add_argument(a, type=Path, required=a != "--run-dir")
    ap.add_argument("--per-task", type=int, default=0)
    ap.add_argument("--count-only", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(args.ws / "experiment_a"))
    import prepare_inputs as P
    from transformers import AutoTokenizer

    meta = args.ws / "model_metadata"
    tok = AutoTokenizer.from_pretrained(str(meta), local_files_only=True, use_fast=True)
    config = json.loads(args.config.read_text())
    model = json.loads((meta / "config.json").read_text())
    official = args.ws / "vendor/LongBench"
    prompts = json.loads((official / "LongBench/config/dataset2prompt.json").read_text())
    rows_all = P.head_capacity_rows(config, model, args.ws)
    counts, chosen = {}, []
    for task in TASKS4:
        limit = P.TASKS[task][0]
        cands = []
        for n, line in enumerate((args.data / f"{task}.jsonl").read_text().splitlines(), 1):
            if not line.strip():
                continue
            src = json.loads(line)
            sid = str(src.get("_id", src.get("id", "")))
            toks, formatted, content = P.encode_source(task, src, prompts[task], tok)
            cap = P.structural_capacity(config, model, len(toks), rows_all)
            ok = len(toks) + limit <= 8192 and all(r["structurally_eligible"] for r in cap.values())
            cands.append({"task": task, "source_id": sid, "source_line": n, "n_tokens": len(toks), "eligible": ok,
                          "src": src, "toks": toks, "formatted": formatted, "content": content})
        el = [c for c in cands if c["eligible"]]
        el.sort(key=lambda c: hashlib.sha256((SALT + task + "/" + c["source_id"]).encode()).hexdigest())
        counts[task] = {"raw": len(cands), "eligible": len(el),
                        "eligible_tokens_min_median_max": [min(c["n_tokens"] for c in el), sorted(c["n_tokens"] for c in el)[len(el) // 2], max(c["n_tokens"] for c in el)] if el else None}
        chosen += el[:args.per_task] if args.per_task else []
    print(json.dumps(counts, indent=1))
    if args.count_only:
        return
    rows, maps = [], {}
    for c in chosen:
        src, task = c["src"], c["task"]
        ident = task + "__" + c["source_id"]
        row = {"task": task, "source_id": c["source_id"], "source_line": c["source_line"],
               "source_record_sha256": hashlib.sha256(P.json_bytes(src)).hexdigest(),
               "input_token_count": len(c["toks"]), "input_token_ids_sha256": P.token_hash(c["toks"]),
               "max_new_tokens": P.TASKS[task][0], "eligible": True, "exclusion_reasons": [],
               "id": ident, "evaluation_order": len(rows) + 1, "input_ids": c["toks"], "context": src["context"],
               "input": src.get("input", ""), "question": src.get("input", ""), "answers": src["answers"],
               "all_classes": src.get("all_classes", []), "raw_source": src, "formatted_prompt": c["formatted"],
               "task_prompt": c["content"], "context_char_count": len(src["context"]),
               "context_token_count": len(tok(src["context"], add_special_tokens=False)["input_ids"]),
               "metric": P.TASKS[task][1], "input_map_path": f"input_maps/{ident}.json.gz",
               "selection_sha256": hashlib.sha256((SALT + task + "/" + c["source_id"]).encode()).hexdigest()}
        maps[ident] = P.make_map(row, src, prompts[task], tok)
        rows.append(row)
    run = args.run_dir
    run.mkdir(parents=True, exist_ok=False)
    (run / "inputs.jsonl").write_bytes(b"".join(P.json_bytes(r) + b"\n" for r in rows))
    files = {}
    for r in rows:
        blob = gzip.compress(P.json_bytes(maps[r["id"]]), mtime=0)
        p = run / r["input_map_path"]; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(blob)
        files[p.name] = {"sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob), "question_id": r["id"],
                         "input_token_ids_sha256": r["input_token_ids_sha256"]}
    (run / "input_maps/manifest.json").write_text(json.dumps({"schema_version": 1, "status": "passed", "question_count": len(rows),
        "ordered_ids": [r["id"] for r in rows], "files": files}, indent=1) + "\n")
    prep = json.loads(args.expa_prep.read_text())
    prep.update(run_id=run.name, input_count=len(rows), config_sha256=P.digest(args.config),
                inputs_sha256=P.digest(run / "inputs.jsonl"), input_maps_manifest_sha256=P.digest(run / "input_maps/manifest.json"),
                selected_ids=[r["id"] for r in rows], selection_salt=SALT, tasks=counts,
                derived_from_run="expA_128_20261125_v1",
                derived_note=f"Same prompt, tokenizer, eligibility rule and 16 MiB capacities as Experiment A; first {args.per_task} eligible inputs per task by SHA-256(salt+task/id) order")
    (run / "preparation.json").write_text(json.dumps(prep, indent=1) + "\n")
    print("wrote", len(rows), "inputs to", run)


if __name__ == "__main__":
    main()
