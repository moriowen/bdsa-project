#!/usr/bin/env python3
"""Experiment 10 (follow-up questions): build the multi-turn inputs and their capacity table.

Run on ICE from the workspace with the pinned venv (transformers 4.44.2 for the frozen tokenizer):

    python followup/prepare_followup.py --workspace . --output-dir followup/inputs

Each instance is an Experiment 3 haystack (multifieldqa_en paragraphs, about 6,000 tokens) with
8 inserted facts "The secret code for the <key> is <code>." at depths 5% to 95%.
Turn 1 is the official multifieldqa_en prompt asking for the code of key A (question last).
Each later turn is one user message that asks for one more code:
  new chain:  A, then B, C, D (evidence the turn-1 question did not point to)
  same chain: A, then A, A, A (control for the multi-turn mechanics)
The budget is one level, 2.5% of the turn-1 prompt length, set as in Experiment 3.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

INSTANCES = 50
FACTS = 8
TURNS = 4
LEVEL, FRACTION = "2.5", 0.025
METHODS = ("snapkv", "pyramidkv", "adakv", "headkv")
MAX_NEW_TOKENS = 16
CONTEXT_LIMIT = 8192
BYTES_PER_ROW = 512
LAYERS, KV_HEADS = 32, 8
BOS, START_HEADER = 128000, 128006
FOLLOW_UP = ("Answer the next question based on the text above, only give me the answer and do not output "
             "any other words.\n\nQuestion: {question}\nAnswer:")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def follow_up_ids(tokenizer, question):
    """Token IDs of one later user turn plus the assistant header, without the leading BOS.
    The pinned Llama 3 template renders each message on its own, so this suffix is exactly what
    the template adds when the message is appended to the conversation."""
    ids = tokenizer.apply_chat_template([{"role": "user", "content": FOLLOW_UP.format(question=question)}],
                                        tokenize=True, add_generation_prompt=True)
    assert ids[0] == BOS and ids[1] == START_HEADER, "Unexpected chat template prefix."
    return ids[1:]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    ws = args.workspace.resolve()
    for sub in ("", "sweep", "stress"):
        sys.path.insert(0, str(ws / sub))
    import run_pilot as rp
    import prepare_stress as ps
    from sweep_capacity import Predictor
    from transformers import AutoTokenizer
    import transformers
    rp.require(transformers.__version__ == "4.44.2", "Use the pinned transformers 4.44.2.")
    tokenizer = AutoTokenizer.from_pretrained(str(ws / "model_metadata"), use_fast=True, local_files_only=True)
    prompt_path = ws / "vendor/LongBench/LongBench/config/dataset2prompt.json"
    template = json.loads(prompt_path.read_text())["multifieldqa_en"]
    data_path = ws / "data/multifieldqa_en.jsonl"
    pool = ps.paragraphs([json.loads(line) for line in data_path.read_text().splitlines() if line.strip()])
    config = rp.load_json(ws / "ice/main_config.json")
    predictor = Predictor(rp, config)

    # Check once that appending a rendered user turn equals rendering the whole conversation.
    probe = tokenizer.apply_chat_template([{"role": "user", "content": "x"}, {"role": "assistant", "content": "1"},
                                           {"role": "user", "content": FOLLOW_UP.format(question="q")}],
                                          tokenize=True, add_generation_prompt=True)
    head = tokenizer.apply_chat_template([{"role": "user", "content": "x"}, {"role": "assistant", "content": "1"}], tokenize=True)
    rp.require(probe == head + follow_up_ids(tokenizer, "q"), "Follow-up suffix does not match the chat template.")

    rows = []
    for i in range(INSTANCES):
        rng = random.Random(f"exp10/{i}")
        keys = ps.distinct(rng, lambda: f"{rng.choice(ps.ADJ)} {rng.choice(ps.NOUN)}", FACTS)
        codes = ps.distinct(rng, lambda: str(rng.randint(100000, 999999)), FACTS)
        facts = [f"The secret code for the {key} is {code}." for key, code in zip(keys, codes)]
        context, placed = ps.build_context(rng, pool, tokenizer, facts)
        order = rng.sample(range(FACTS), TURNS)
        question = lambda k: f"What is the secret code for the {keys[k]}?"
        prompt = template.format(context=context, input=question(order[0]))
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)
        chains = {"new": order, "same": [order[0]] * TURNS}
        suffixes = {name: [follow_up_ids(tokenizer, question(k)) for k in keys_[1:]] for name, keys_ in chains.items()}
        length = len(ids)
        longest = length + TURNS * MAX_NEW_TOKENS + sum(map(len, suffixes["new"])) + TURNS
        rp.require(longest <= CONTEXT_LIMIT, "Conversation too long.")
        c = ps.snap_rows(FRACTION, length)
        target_rows = LAYERS * KV_HEADS * c
        methods = {}
        for method in METHODS:
            capacity, deviation = (c, 0.0) if method in ("snapkv", "adakv") else predictor.best(method, length, target_rows)
            methods[method] = {"capacity": capacity, "predicted_rows": round(target_rows * (1 + deviation)), "deviation": deviation}
        fact_of = {f["fact"]: f for f in placed}
        rows.append({"id": f"followup-{i:02d}", "instance": i, "input_ids": ids, "input_token_count": length,
                     "input_token_ids_sha256": rp.token_hash(ids), "max_new_tokens": MAX_NEW_TOKENS,
                     "chains": {name: [{"key": keys[k], "code": codes[k], "depth": fact_of[facts[k]]["depth"]} for k in ks]
                                for name, ks in chains.items()},
                     "suffix_ids": suffixes, "all_codes": codes,
                     "levels": {LEVEL: {"fraction": FRACTION, "snap_rows_per_head": c,
                                        "target_bytes": target_rows * BYTES_PER_ROW, "methods": methods}}})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows).encode()
    (args.output_dir / "followup.jsonl").write_bytes(payload)
    targets = "".join(json.dumps({k: r[k] for k in ("id", "chains", "all_codes", "input_token_count", "levels")}) + "\n" for r in rows)
    (args.output_dir / "targets.jsonl").write_text(targets)
    lengths = [r["input_token_count"] for r in rows]
    manifest = {"schema_version": 1, "experiment": "exp10_followup", "instances": INSTANCES, "facts": FACTS, "turns": TURNS,
                "level": LEVEL, "file": "followup.jsonl", "sha256": digest(payload),
                "input_tokens_min": min(lengths), "input_tokens_max": max(lengths), "follow_up_template": FOLLOW_UP,
                "sources": {"multifieldqa_en.jsonl": rp.file_sha256(data_path), "dataset2prompt.json": rp.file_sha256(prompt_path),
                            "main_config.json": rp.file_sha256(ws / "ice/main_config.json"),
                            "run_pilot.py": rp.file_sha256(ws / "run_pilot.py"),
                            "prepare_stress.py": rp.file_sha256(ws / "stress/prepare_stress.py"),
                            "prepare_followup.py": rp.file_sha256(Path(__file__))}}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({k: manifest[k] for k in ("sha256", "input_tokens_min", "input_tokens_max")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
