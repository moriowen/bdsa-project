#!/usr/bin/env python3
"""Freeze Experiment A inputs and exact token/source offsets; no model inference.

The CLI reads an existing, pinned ICE tokenizer and local data archive. It never
downloads files. Importing this module requires only the Python standard library.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import string
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
METADATA_FILES = ("config.json", "generation_config.json", "tokenizer.json",
                  "tokenizer_config.json", "special_tokens_map.json")
TASKS = {"multifieldqa_en": (64, "qa_f1_score"), "hotpotqa": (32, "qa_f1_score"),
         "qasper": (128, "qa_f1_score"), "multi_news": (512, "rouge_score"),
         "lcc": (64, "code_sim_score")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def token_hash(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def immutable_bytes(path, blob):
    """Never replace committed inputs, including on a resumed preparation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == blob, f"Frozen input artifact differs: {path}")
        return
    fd, temporary = tempfile.mkstemp(prefix=".preparing-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def immutable_json(path, value):
    immutable_bytes(path, json_bytes(value) + b"\n")


def render_with_spans(template, source):
    pieces, spans, cursor = [], [], 0
    for literal, field, spec, conversion in string.Formatter().parse(template):
        pieces.append(literal)
        cursor += len(literal)
        if field is not None:
            require(field in ("context", "input") and not spec and not conversion,
                    "Unsupported official prompt substitution")
            text = source.get(field, "")
            require(isinstance(text, str), "Source prompt field must be text")
            spans.append({"field": field, "start": cursor, "end": cursor + len(text)})
            pieces.append(text)
            cursor += len(text)
    return "".join(pieces), spans


def encode_source(task, source, template, tokenizer, with_map=False):
    content, source_spans = render_with_spans(template, source)
    require(content, "Empty formatted prompt")
    if task == "lcc":
        formatted = content
        content_start = 0
        expected = list(tokenizer(formatted, add_special_tokens=True)["input_ids"])
        add_special = True
    else:
        messages = [{"role": "user", "content": content}]
        formatted = tokenizer.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=True)
        expected = list(tokenizer.apply_chat_template(messages, tokenize=True,
                                                      add_generation_prompt=True))
        content_start = formatted.find(content)
        require(content_start >= 0 and formatted.find(content, content_start + 1) == -1,
                "Prompt content must occur once in rendered chat")
        add_special = False
    expected = [int(x) for x in expected]
    if not with_map:
        return expected, formatted, content
    encoded = tokenizer(formatted, add_special_tokens=add_special, return_offsets_mapping=True)
    tokens = [int(x) for x in encoded["input_ids"]]
    require(tokens == expected, "Offset tokenization differs from actual input tokenization")
    offsets = encoded["offset_mapping"]
    require(len(offsets) == len(tokens), "Tokenizer offsets do not match token count")
    pieces = tokenizer.convert_ids_to_tokens(tokens)
    specials = set(tokenizer.all_special_ids)
    spans = [{**span, "start": span["start"] + content_start,
              "end": span["end"] + content_start} for span in source_spans]
    source_id = str(source.get("_id", source.get("id", "")))
    records, previous_start = [], 0
    for position, (token, offset, piece) in enumerate(zip(tokens, offsets, pieces)):
        start, end = map(int, offset)
        require(0 <= start <= end <= len(formatted), "Offset lies outside formatted input")
        is_special = token in specials
        if not is_special and start != end:
            require(start >= previous_start, "Non-monotonic text token offsets")
            previous_start = start
        overlaps = []
        for span in spans:
            lo, hi = max(start, span["start"]), min(end, span["end"])
            if lo < hi:
                rel = [lo - span["start"], hi - span["start"]]
                require(source.get(span["field"], "")[rel[0]:rel[1]] == formatted[lo:hi],
                        "Token/source substring alignment differs")
                overlaps.append({"field": span["field"], "char_span": rel,
                                 "document_id": f"{source_id}:{span['field']}"})
        labels = {"body" if item["field"] == "context" else "question" for item in overlaps}
        if is_special:
            kind = "special"
        elif len(labels) > 1:
            kind = "mixed"
        elif labels:
            kind = next(iter(labels))
            covered = sum(item["char_span"][1] - item["char_span"][0] for item in overlaps)
            if covered < end - start:
                kind = "mixed"
        else:
            kind = "instruction"
        records.append({"position": position, "token_id": token, "token_piece": piece,
                        "formatted_char_span": [start, end], "text": formatted[start:end],
                        "kind": kind, "source_spans": overlaps})
    return tokens, formatted, content, spans, records


def make_map(row, source, template, tokenizer):
    tokens, formatted, _, spans, records = encode_source(row["task"], source, template, tokenizer, True)
    payload = {"schema_version": 1, "question_id": row["id"], "source_id": row["source_id"],
               "task": row["task"], "evaluation_order": row["evaluation_order"],
               "input_token_ids_sha256": token_hash(tokens), "input_token_count": len(tokens),
               "offset_unit": "zero-based Unicode code points, half-open intervals",
               "offset_note": "Byte-level token pieces may share a character span; special tokens may have zero-length spans.",
               "document_id_note": "Logical source record/field identifiers; no unverified original article boundaries are inferred.",
               "formatted_prompt": formatted, "context": source["context"],
               "question": source.get("input", ""), "formatted_source_spans": spans,
               "tokens": records}
    validate_map(payload, row)
    return payload


def validate_map(payload, row):
    require(payload["question_id"] == row["id"] and payload["task"] == row["task"], "Map identity differs")
    require(payload["input_token_count"] == row["input_token_count"], "Map length differs")
    records, text = payload["tokens"], payload["formatted_prompt"]
    require([r["position"] for r in records] == list(range(len(records))), "Map positions are not contiguous")
    ids = [r["token_id"] for r in records]
    require(ids == row["input_ids"] and token_hash(ids) == row["input_token_ids_sha256"] == payload["input_token_ids_sha256"],
            "Map input token identity differs")
    require(payload["context"] == row["context"] and payload["question"] == row.get("input", ""), "Map source differs")
    sources = {"context": payload["context"], "input": payload["question"]}
    for span in payload["formatted_source_spans"]:
        start, end = span["start"], span["end"]
        require(text[start:end] == sources[span["field"]], "Formatted source span differs")
    for record in records:
        start, end = record["formatted_char_span"]
        require(0 <= start <= end <= len(text), "Invalid formatted span")
        require(record["text"] == text[start:end], "Mapped token text differs")
        expected = []
        for span in payload["formatted_source_spans"]:
            lo, hi = max(start, span["start"]), min(end, span["end"])
            if lo < hi:
                rel = [lo - span["start"], hi - span["start"]]
                require(sources[span["field"]][rel[0]:rel[1]] == text[lo:hi], "Mapped original substring differs")
                expected.append((span["field"], rel))
        require([(x["field"], x["char_span"]) for x in record["source_spans"]] == expected,
                "Missing or incorrect source overlap")
    return True


def head_capacity_rows(config, model, root=ROOT):
    """CPU-only exact NumPy scalar path used by the frozen Factory wrapper."""
    import numpy as np
    settings = config["methods"]["headkv"]
    path = Path(root) / settings["head_score_file"]
    require(digest(path) == settings["head_score_sha256"], "Head score hash differs")
    values = json.loads(path.read_text())
    layers, heads = model["num_hidden_layers"], model["num_attention_heads"]
    require(list(values) == [f"{layer}-{head}" for layer in range(layers) for head in range(heads)],
            "Head score ordering differs")
    means = [np.mean(scores) for scores in values.values()]
    require(all(math.isfinite(float(x)) and x >= 0 for x in means) and sum(means) > 0, "Invalid head scores")
    normalized = means / sum(means)
    capacity, beta = settings["max_capacity_prompt"], settings["head_beta"]
    pool = (capacity // beta) * layers * heads
    minimum = capacity - capacity // beta
    # torch.round on the original float64 table is also ties-to-even.
    rounded = [int(round(float(value * pool + minimum))) for value in normalized]
    return [rounded[i * heads:(i + 1) * heads] for i in range(layers)]


def structural_capacity(config, model, length, head_rows):
    """Predict logical retained slots without scores, answers, or GPU inference.

    The returned bounds are not a replacement for actual logical/storage-byte
    verification. Ada counts can vary by rounding, but cannot clip for L>=128.
    """
    layers, heads = model["num_hidden_layers"], model["num_key_value_heads"]
    dim = model["hidden_size"] // model["num_attention_heads"]
    target = config["compression_common"]["prefill_kv_target_bytes"]
    tolerance = config["compression_common"]["prefill_kv_relative_tolerance"]
    bytes_per_slot = 2 * dim * 2
    groups = model["num_attention_heads"] // heads
    output = {}
    for method in ("snapkv", "pyramidkv", "adakv", "headkv"):
        setting = config["methods"][method]
        cap, window = setting["max_capacity_prompt"], setting["window_size"]
        if method == "adakv" and length >= cap:
            base, floor_ratio = cap - window, setting["floor_ratio"]
            floor = int(base * floor_ratio)
            count = layers * heads * (base * (1 - floor_ratio) + floor + window)
            # One half-position per head is the conservative ties-to-even bound.
            low, high = count - layers * heads / 2, count + layers * heads / 2
        else:
            if length < cap:
                counts = [[length] * heads for _ in range(layers)]
            elif method == "headkv":
                counts = [[min(round(sum(row[j:j + groups]) / groups), length - window) + window
                           for j in range(0, len(row), groups)] for row in head_rows]
            elif method == "pyramidkv" and length >= (cap - window) * 2:
                minimum = (cap - window) // setting["beta"]
                maximum = 2 * (cap - window) - minimum
                if maximum >= length - window:
                    maximum = length - window
                    minimum = 2 * (cap - window) - maximum
                step = (maximum - minimum) // (layers - 1)
                counts = [[maximum - i * step + window] * heads for i in range(layers)]
            else:
                counts = [[cap] * heads for _ in range(layers)]
            low = high = sum(sum(row) for row in counts)
        low_bytes, high_bytes = int(low * bytes_per_slot), int(high * bytes_per_slot)
        output[method] = {"predicted_logical_bytes_min": low_bytes, "predicted_logical_bytes_max": high_bytes,
                          "structurally_eligible": low_bytes >= target * (1 - tolerance)
                          and high_bytes <= target * (1 + tolerance)}
    return output


def select_half_samples(candidates, count, salt, task):
    eligible = sorted((r for r in candidates if r["eligible"]), key=lambda r: (r["input_token_count"], r["source_id"]))
    half = len(eligible) // 2
    require(half >= count and len(eligible) - half >= count,
            f"{task}: insufficient eligible inputs for {count} short and {count} long samples ({len(eligible)} eligible)")
    result = []
    for group, subset in (("short", eligible[:half]), ("long", eligible[half:])):
        ordered = sorted(subset, key=lambda r: hashlib.sha256((salt + task + "/" + r["source_id"]).encode()).hexdigest())
        for rank, source in enumerate(ordered[:count], 1):
            result.append({**source, "length_group": group, "selection_rank": rank,
                           "selection_sha256": hashlib.sha256((salt + task + "/" + source["source_id"]).encode()).hexdigest()})
    return result


def archive_provenance(archive_path, data_dir, config):
    archive_path = Path(archive_path)
    require(archive_path.is_file(), "Pinned source data.zip is required")
    require(digest(archive_path) == config["experiment_a"]["source_archive_sha256"], "Source dataset archive hash differs")
    task_files = {}
    with zipfile.ZipFile(archive_path) as archive:
        for task in config["experiment_a"]["tasks"]:
            name = task + ".jsonl"
            matches = [x for x in archive.namelist() if Path(x).name == name]
            require(len(matches) == 1, f"Archive task member is ambiguous/missing: {name}")
            member_hash = hashlib.sha256(archive.read(matches[0])).hexdigest()
            path = Path(data_dir) / name
            require(path.is_file() and digest(path) == member_hash, f"Extracted task differs from pinned archive: {task}")
            task_files[task] = {"filename": name, "archive_member": matches[0], "sha256": member_hash}
    return {"dataset_repository": config["sources"]["dataset_repository"],
            "dataset_revision": config["sources"]["dataset_revision"],
            "archive_sha256": digest(archive_path), "task_files": task_files}


def prepare(config_path, data_dir, model_path, run_dir, archive_path=None, tokenizer=None, root=ROOT):
    config_path, data_dir, model_path, run_dir, root = map(Path, (config_path, data_dir, model_path, run_dir, root))
    config = json.loads(config_path.read_text())
    spec = config["experiment_a"]
    require(set(spec["tasks"]) == set(TASKS), "Experiment A requires exactly the five fixed tasks")
    require(spec["samples_per_half"] == 5, "Experiment A requires five examples per length half")
    for task, (limit, metric) in TASKS.items():
        require(spec["tasks"][task] == {"max_new_tokens": limit, "metric": metric}, f"Task setting differs: {task}")
    if archive_path is None:
        found = [p for p in (data_dir / "data.zip", data_dir.parent / "data.zip") if p.is_file()]
        require(found, "Specify --archive-path for the pinned source data.zip")
        archive_path = found[0]
    provenance = archive_provenance(archive_path, data_dir, config)
    official = root / "vendor/LongBench"
    official_source = json.loads((official / "SOURCE.json").read_text())
    require(official_source["revision"] == config["sources"]["longbench_commit"], "LongBench code revision differs")
    for relative, expected in official_source["files"].items():
        require(digest(official / relative) == expected, f"Official evaluator/prompt changed: {relative}")
    prompts_path = official / "LongBench/config/dataset2prompt.json"
    prompts = json.loads(prompts_path.read_text())
    maxlens = json.loads((official / "LongBench/config/dataset2maxlen.json").read_text())
    require(all(maxlens[t] == TASKS[t][0] for t in TASKS), "Official output limits differ")
    model_metadata = {}
    for name in METADATA_FILES:
        expected = digest(root / "model_metadata" / name)
        require(digest(model_path / name) == expected, f"Model metadata differs: {name}")
        model_metadata[name] = expected
    model = json.loads((model_path / "config.json").read_text())
    require((model["num_hidden_layers"], model["num_key_value_heads"], model["num_attention_heads"], model["hidden_size"])
            == (32, 8, 32, 4096), "Expected pinned Llama-3-8B native KV layout")
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True,
                                                 trust_remote_code=False, use_fast=True)
    require(tokenizer.is_fast, "Fast tokenizer with offset mapping is required")
    template_hash = hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
    frozen_template = json.loads((root / "model_metadata/tokenizer_config.json").read_text())["chat_template"]
    require(template_hash == hashlib.sha256(frozen_template.encode()).hexdigest(), "Chat template differs from pinned metadata")
    head_rows = head_capacity_rows(config, model, root)
    all_candidates, rows, maps, task_summaries = [], [], {}, {}
    for task in spec["tasks"]:
        source_rows, by_id, candidates = [], {}, []
        with (data_dir / (task + ".jsonl")).open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                source = json.loads(line)
                source_id = str(source.get("_id", source.get("id", "")))
                require(re.fullmatch(r"[A-Za-z0-9_-]+", source_id) is not None, f"Missing or unsafe source ID: {task}:{line_number}")
                require(source_id not in by_id, f"Duplicate source ID: {task}:{source_id}")
                require(isinstance(source.get("context"), str) and isinstance(source.get("input", ""), str), "Invalid source text")
                require(isinstance(source.get("answers"), list) and source["answers"] and all(isinstance(a, str) for a in source["answers"]), "Missing reference answers")
                by_id[source_id] = source
                source_rows.append(source)
                tokens, formatted, content = encode_source(task, source, prompts[task], tokenizer)
                capacity = structural_capacity(config, model, len(tokens), head_rows)
                reasons = []
                if len(tokens) + TASKS[task][0] > spec["max_input_plus_output_tokens"]:
                    reasons.append("input_plus_max_output_exceeds_8192")
                reasons += [f"insufficient_common_budget:{method}" for method, result in capacity.items()
                            if not result["structurally_eligible"]]
                candidate = {"task": task, "source_id": source_id, "source_line": line_number,
                             "source_record_sha256": hashlib.sha256(json_bytes(source)).hexdigest(),
                             "input_token_count": len(tokens), "input_token_ids_sha256": token_hash(tokens),
                             "max_new_tokens": TASKS[task][0], "eligible": not reasons,
                             "exclusion_reasons": reasons, "capacity_precheck": capacity}
                candidates.append(candidate)
        selected = select_half_samples(candidates, spec["samples_per_half"], spec["selection_salt"], task)
        selected_by_id = {item["source_id"]: item for item in selected}
        for candidate in candidates:
            candidate["selected"] = candidate["source_id"] in selected_by_id
            if candidate["selected"]:
                candidate.update({k: selected_by_id[candidate["source_id"]][k]
                                  for k in ("length_group", "selection_rank", "selection_sha256")})
        all_candidates.extend(candidates)
        for selected_row in selected:
            source = by_id[selected_row["source_id"]]
            tokens, formatted, content = encode_source(task, source, prompts[task], tokenizer)
            require(token_hash(tokens) == selected_row["input_token_ids_sha256"], "Tokenizer output changed within preparation")
            identity = task + "__" + selected_row["source_id"]
            row = {**selected_row, "id": identity, "evaluation_order": len(rows) + 1,
                   "input_ids": tokens, "context": source["context"], "input": source.get("input", ""),
                   "question": source.get("input", ""), "answers": source["answers"],
                   "all_classes": source.get("all_classes", []), "raw_source": source,
                   "formatted_prompt": formatted, "task_prompt": content,
                   "context_char_count": len(source["context"]),
                   "context_token_count": len(tokenizer(source["context"], add_special_tokens=False)["input_ids"]),
                   "metric": TASKS[task][1], "input_map_path": f"input_maps/{identity}.json.gz"}
            maps[identity] = make_map(row, source, prompts[task], tokenizer)
            rows.append(row)
        reason_counts = {}
        for candidate in candidates:
            for reason in candidate["exclusion_reasons"]:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
        task_summaries[task] = {"raw_count": len(candidates), "eligible_count": sum(c["eligible"] for c in candidates),
                                "selected_count": len(selected), "exclusion_reason_counts": reason_counts,
                                "selected_input_lengths": [r["input_token_count"] for r in selected]}
    require(len(rows) == len({r["id"] for r in rows}) == 50, "Experiment A must select exactly 50 distinct inputs")
    prep = {"schema_version": 1, "run_id": spec["run_id"], "status": "passed", "input_count": len(rows),
            "config_sha256": digest(config_path), "script_sha256": digest(__file__),
            "chat_template_sha256": template_hash, "model_metadata_file_sha256": model_metadata,
            "model_revision": config["model"]["revision"], "tokenizer_revision": config["model"]["tokenizer_revision"],
            "sources": provenance, "official_sources": official_source,
            "task_prompt_sha256": digest(prompts_path), "selection_salt": spec["selection_salt"],
            "selected_ids": [r["id"] for r in rows], "tasks": task_summaries,
            "capacity_precheck_note": "Static logical-size feasibility only; every actual prefill must pass logical AND unique-storage byte checks."}
    # All inputs are computed and validated before committing any selected file.
    blob = b"".join(json_bytes(r) + b"\n" for r in rows)
    immutable_bytes(run_dir / "inputs.jsonl", blob)
    map_files = {}
    for row in rows:
        payload = maps[row["id"]]
        blob = gzip.compress(json_bytes(payload), mtime=0)
        relative = row["input_map_path"]
        immutable_bytes(run_dir / relative, blob)
        map_files[Path(relative).name] = {"sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob),
                                        "question_id": row["id"], "input_token_ids_sha256": row["input_token_ids_sha256"]}
    map_manifest = {"schema_version": 1, "status": "passed", "question_count": len(rows),
                    "ordered_ids": [r["id"] for r in rows], "files": map_files,
                    "script_sha256": digest(__file__), "chat_template_sha256": template_hash}
    immutable_json(run_dir / "input_maps/manifest.json", map_manifest)
    prep["inputs_sha256"] = digest(run_dir / "inputs.jsonl")
    prep["input_maps_manifest_sha256"] = digest(run_dir / "input_maps/manifest.json")
    immutable_json(run_dir / "preparation.json", prep)
    immutable_json(run_dir / "input_manifest.json", {"schema_version": 1, "run_id": spec["run_id"],
                   "config_sha256": digest(config_path), "sources": provenance, "tasks": task_summaries,
                   "candidates": all_candidates, "selected_ids": prep["selected_ids"],
                   "inputs_sha256": prep["inputs_sha256"], "selection_salt": spec["selection_salt"]})
    return prep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--archive-path", type=Path)
    args = parser.parse_args()
    result = prepare(args.config, args.data_dir, args.model_path, args.run_dir, args.archive_path)
    print(json.dumps({"status": result["status"], "input_count": result["input_count"], "tasks": result["tasks"]}))


if __name__ == "__main__":
    main()
