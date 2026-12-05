#!/usr/bin/env python3
"""Experiment 3: build the stress-test inputs and their per-input capacity table.

Run on ICE with the pinned venv (transformers 4.44.2 for the frozen tokenizer):

    python prepare_stress.py --workspace <ws> --output-dir <ws>/stress/inputs

Haystack: paragraphs of the 150 LongBench multifieldqa_en contexts in the frozen data file,
in a seeded random order, until the haystack has HAYSTACK_TOKENS tokens. Facts with invented
names are inserted between paragraphs. The prompt is the official multifieldqa_en template,
or its question-first variant, under the pinned chat template.

Cells (50 instances each):
  needles_{1,4,16,32}_{last,first}  k codes; the question asks for every code.
  multihop_{last,first}             one person -> company -> city chain plus 3 distractor chains.
  neardup_{last,first}              two splits of one dataset (_ZJ, _DL) with different counts;
                                    the question asks for one of them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HAYSTACK_TOKENS = 6000
INSTANCES = 50
NEEDLE_COUNTS = (1, 4, 16, 32)
POSITIONS = ("last", "first")
LEVELS = (("1", 0.01), ("2.5", 0.025), ("10", 0.10))
METHODS = ("snapkv", "pyramidkv", "adakv", "headkv")
CONTEXT_LIMIT = 8192
# v2 (exp3_stress_v2): codes only, larger output limit. v1 answers listed key names too and hit the
# 16 + 4k token limit (30 of 50 FullKV answers at k=16), so "all codes" measured the output limit.
CODES_ONLY_SUFFIX = ""
PER_NEEDLE_TOKENS = 4
BYTES_PER_ROW = 512
LAYERS, KV_HEADS = 32, 8

QUESTION_FIRST = ("Read the question first. Then read the text and answer the question.\n\n"
                  "Question: {input}\n\n{context}\n\n"
                  "Now, answer the question given before the text, only give me the answer and do not output any other words.\n\n"
                  "Answer:")

SYL = ("ka", "lo", "mir", "ten", "vas", "dor", "eli", "qua", "ris", "bel", "nor", "tam", "zin", "fe", "gul",
       "hap", "jor", "kel", "mun", "pra", "sol", "tev", "ul", "wen", "xa", "yor", "zep", "cal", "dri", "ost")
ADJ = ("amber", "silent", "copper", "hollow", "violet", "northern", "frozen", "golden", "crimson", "quiet",
       "ivory", "rusty", "hidden", "lunar", "scarlet", "velvet", "misty", "iron", "jade", "pale", "brass",
       "cobalt", "ashen", "coral", "dusky", "emerald", "glass", "granite", "hazel", "indigo", "marble", "onyx",
       "pearl", "sable", "slate", "teal", "umber", "willow")
NOUN = ("lantern", "harbor", "orchard", "falcon", "compass", "meadow", "anvil", "beacon", "citadel", "glacier",
        "kettle", "lighthouse", "mill", "obelisk", "quarry", "river", "saddle", "tower", "vault", "workshop",
        "bridge", "canyon", "drum", "engine", "fountain", "garden", "hammer", "island", "jar", "kiln", "ledger",
        "mirror", "needle", "observatory", "pavilion", "ribbon", "sundial", "tunnel")


def word(rng, parts=2):
    return "".join(rng.choice(SYL) for _ in range(parts)).capitalize()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def distinct(rng, make, count):
    out = []
    while len(out) < count:
        value = make()
        if value not in out:
            out.append(value)
    return out


def facts_needles(rng, k):
    keys = distinct(rng, lambda: f"{rng.choice(ADJ)} {rng.choice(NOUN)}", k)
    codes = distinct(rng, lambda: str(rng.randint(100000, 999999)), k)
    facts = [f"The secret code for the {key} is {code}." for key, code in zip(keys, codes)]
    if k == 1:
        question = f"What is the secret code for the {keys[0]}?"
    else:
        question = "List every secret code mentioned in the text." + CODES_ONLY_SUFFIX
    return facts, question, {"kind": "needles", "codes": codes, "keys": keys}


def facts_multihop(rng):
    people = distinct(rng, lambda: f"{word(rng)} {word(rng, 3)}", 4)
    companies = distinct(rng, lambda: f"{word(rng, 3)} {rng.choice(('Systems', 'Holdings', 'Labs', 'Works', 'Group'))}", 4)
    cities = distinct(rng, lambda: word(rng, 3), 4)
    facts = [f"{p} works for {c}." for p, c in zip(people, companies)]
    facts += [f"The headquarters of {c} is in the city of {t}." for c, t in zip(companies, cities)]
    question = f"In which city is the headquarters of the company that {people[0]} works for?"
    return facts, question, {"kind": "multihop", "answer": cities[0], "distractors": cities[1:],
                             "person": people[0], "company": companies[0]}


def facts_neardup(rng):
    name = "".join(rng.choice("ABCDEFGHKLMNPRSTUVW") for _ in range(4)) + str(rng.randint(2015, 2023))
    counts = distinct(rng, lambda: str(rng.randint(1000, 9999)), 2)
    splits = ("ZJ", "DL")
    facts = [f"The {name}_{s} split of the {name} dataset contains {n} images." for s, n in zip(splits, counts)]
    ask = rng.randrange(2)
    question = f"How many images does the {name}_{splits[ask]} split contain?"
    return facts, question, {"kind": "neardup", "answer": counts[ask], "distractor": counts[1 - ask],
                             "asked_split": f"{name}_{splits[ask]}"}


def paragraphs(data):
    out = []
    for row in data:
        for part in row["context"].split("\n"):
            part = part.strip()
            if len(part) >= 40:
                out.append(part)
    return out


def build_context(rng, pool, tokenizer, facts):
    order = list(range(len(pool)))
    rng.shuffle(order)
    chosen, total = [], 0
    for index in order:
        n = len(tokenizer.encode(pool[index], add_special_tokens=False)) + 1
        if total + n > HAYSTACK_TOKENS:
            continue
        chosen.append(pool[index])
        total += n
        if total >= HAYSTACK_TOKENS - 40:
            break
    slots = len(chosen) + 1
    # Spread the facts over depths 5% to 95%, one jittered stratum each, in a random order.
    facts = facts[:]
    rng.shuffle(facts)
    depths = sorted(0.05 + 0.9 * (i + rng.random()) / len(facts) for i in range(len(facts)))
    inserts = {}
    for fact, depth in zip(facts, depths):
        inserts.setdefault(min(slots - 1, int(depth * slots)), []).append(fact)
    lines, placed = [], []
    for slot in range(slots):
        for fact in inserts.get(slot, []):
            placed.append({"fact": fact, "paragraph_slot": slot, "depth": round(slot / (slots - 1), 4)})
            lines.append(fact)
        if slot < len(chosen):
            lines.append(chosen[slot])
    return "\n".join(lines), placed


def snap_rows(fraction, length):
    import math
    return int(math.floor(fraction * length + 0.5))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--v2", action="store_true", help="needle cells with k>1 only, codes-only question, 16+6k tokens")
    args = parser.parse_args(argv)
    global CODES_ONLY_SUFFIX, PER_NEEDLE_TOKENS
    if args.v2:
        CODES_ONLY_SUFFIX, PER_NEEDLE_TOKENS = " Give only the codes, separated by commas.", 6
    ws = args.workspace.resolve()
    sys.path.insert(0, str(ws))
    sys.path.insert(0, str(ws / "sweep"))
    import run_pilot as rp
    from sweep_capacity import Predictor
    from transformers import AutoTokenizer
    import transformers
    rp.require(transformers.__version__ == "4.44.2", "Use the pinned transformers 4.44.2.")
    tokenizer = AutoTokenizer.from_pretrained(str(ws / "model_metadata"), use_fast=True, local_files_only=True)
    template = json.loads((ws / "vendor/LongBench/LongBench/config/dataset2prompt.json").read_text())["multifieldqa_en"]
    data_path = ws / "data/multifieldqa_en.jsonl"
    data = [json.loads(line) for line in data_path.read_text().splitlines() if line.strip()]
    pool = paragraphs(data)
    config = rp.load_json(ws / "ice/main_config.json")
    predictor = Predictor(rp, config)

    cells = [(f"needles_{k}_{p}", "needles", k, p) for k in NEEDLE_COUNTS for p in POSITIONS]
    cells += [(f"multihop_{p}", "multihop", 0, p) for p in POSITIONS]
    cells += [(f"neardup_{p}", "neardup", 0, p) for p in POSITIONS]
    if args.v2:
        cells = [c for c in cells if c[1] == "needles" and c[2] > 1]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": 1, "experiment": "exp3_stress", "haystack_tokens": HAYSTACK_TOKENS,
                "instances_per_cell": INSTANCES, "cells": [], "levels": [l for l, _ in LEVELS],
                "sources": {"multifieldqa_en.jsonl": rp.file_sha256(data_path),
                            "dataset2prompt.json": rp.file_sha256(ws / "vendor/LongBench/LongBench/config/dataset2prompt.json"),
                            "main_config.json": rp.file_sha256(ws / "ice/main_config.json"),
                            "run_pilot.py": rp.file_sha256(ws / "run_pilot.py"),
                            "prepare_stress.py": rp.file_sha256(Path(__file__))}}
    for cell_index, (cell, kind, k, position) in enumerate(cells):
        rows = []
        for i in range(INSTANCES):
            rng = random.Random(f"exp3/{cell}/{i}")
            if kind == "needles":
                facts, question, target = facts_needles(rng, k)
                max_new = 16 if k == 1 else 16 + PER_NEEDLE_TOKENS * k
            elif kind == "multihop":
                facts, question, target = facts_multihop(rng)
                max_new = 16
            else:
                facts, question, target = facts_neardup(rng)
                max_new = 16
            context, placed = build_context(rng, pool, tokenizer, facts)
            prompt = (template if position == "last" else QUESTION_FIRST).format(context=context, input=question)
            ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)
            rp.require(len(ids) + max_new <= CONTEXT_LIMIT, "Input too long.")
            length = len(ids)
            levels = {}
            for label, fraction in LEVELS:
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
                levels[label] = {"fraction": fraction, "snap_rows_per_head": c, "target_bytes": target_rows * BYTES_PER_ROW,
                                 "methods": methods}
            rows.append({"id": f"{cell}-{i:02d}", "cell": cell, "kind": kind, "needle_count": k, "question_position": position,
                         "instance": i, "question": question, "target": target, "facts": placed,
                         "max_new_tokens": max_new, "input_token_count": length,
                         "input_token_ids_sha256": rp.token_hash(ids), "input_ids": ids, "levels": levels})
        path = args.output_dir / f"{cell}.jsonl"
        payload = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows).encode()
        path.write_bytes(payload)
        lengths = [r["input_token_count"] for r in rows]
        manifest["cells"].append({"index": cell_index, "cell": cell, "file": path.name, "sha256": digest(payload),
                                  "input_tokens_min": min(lengths), "input_tokens_max": max(lengths)})
        print(json.dumps(manifest["cells"][-1]), flush=True)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
