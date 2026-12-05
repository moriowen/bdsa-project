#!/usr/bin/env python3
"""Materialize the already frozen 92 inputs; tokenizer only, offline, no inference."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile

ROOT = Path(__file__).resolve().parent


def digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def jsonl(blob):
    return [json.loads(line) for line in blob.splitlines() if line.strip()]


def frozen_sources(root: Path):
    prep = root / "preparation"
    manifest_blob = (prep / "preparation_manifest.json").read_bytes()
    manifest = json.loads(manifest_blob)
    for name, checksum in manifest["payload_sha256"].items():
        require(Path(name).name == name, "Unsafe original preparation filename.")
        require(digest((prep / name).read_bytes()) == checksum, f"Original preparation changed: {name}")
    ids_blob = (prep / "eligible_ids.json").read_bytes()
    ids = json.loads(ids_blob)["ids"]
    metadata_blob = (prep / "input_manifest.jsonl").read_bytes()
    metadata_rows = jsonl(metadata_blob)
    metadata = {row["id"]: row for row in metadata_rows}
    require(len(metadata_rows) == len(metadata) == 150, "Expected 150 unique source input metadata rows.")
    require(len(ids) == len(set(ids)) == 92, "Exactly the frozen 92 eligible IDs are required.")
    require(set(ids) == {key for key, row in metadata.items() if row["status"] == "eligible"}, "Eligible IDs changed.")
    require(ids == sorted(ids, key=lambda key: (metadata[key]["input_token_count"], key)), "Frozen ID order changed.")
    dataset_blob = (root / "data/multifieldqa_en.jsonl").read_bytes()
    require(digest(dataset_blob) == manifest["dataset_sha256"], "Dataset checksum mismatch.")
    data_rows = jsonl(dataset_blob)
    data = {row["_id"]: row for row in data_rows}
    require(len(data_rows) == len(data) == 150 and set(metadata) == set(data), "Dataset IDs mismatch.")
    for name, checksum in manifest["model_metadata_file_sha256"].items():
        require(Path(name).name == name, "Unsafe tokenizer metadata filename.")
        require(digest((root / "model_metadata" / name).read_bytes()) == checksum, "Tokenizer metadata changed.")
    prompt_blob = (root / "vendor/LongBench/LongBench/config/dataset2prompt.json").read_bytes()
    require(digest(prompt_blob) == manifest["prompt_file_sha256"], "Official prompt changed.")
    prompt = json.loads(prompt_blob)["multifieldqa_en"]
    require(digest(prompt.encode()) == manifest["prompt_template_sha256"], "Prompt template changed.")
    provenance = {"source_preparation_manifest_sha256": digest(manifest_blob),
                  "source_eligible_ids_sha256": digest(ids_blob),
                  "source_input_manifest_sha256": digest(metadata_blob)}
    return manifest, ids, metadata, data, prompt, provenance


def validate_rows(rows, ids, metadata):
    require(len(rows) == 92 and [row["id"] for row in rows] == ids, "Main input IDs/order mismatch.")
    for order, row in enumerate(rows, 1):
        expected = metadata[row["id"]]
        tokens = row["input_ids"]
        require(isinstance(tokens, list) and all(type(x) is int and x >= 0 for x in tokens), "Invalid token list.")
        require(row["pilot_order"] == row["evaluation_order"] == order, "Main order mismatch.")
        require(row["eligible_zero_based_rank"] == order - 1 and row["status"] == "eligible", "Main rank/status mismatch.")
        require(row["input_token_count"] == expected["input_token_count"] == len(tokens), "Frozen token length changed.")
        checksum = digest(json.dumps(tokens, separators=(",", ":")).encode())
        require(row["input_token_ids_sha256"] == expected["input_token_ids_sha256"] == checksum, "Frozen token hash changed.")
        require(row["attention_mask"] == [1] * len(tokens), "Input mask mismatch.")
        require(0 < len(tokens) + 64 <= 8192, "Main input exceeds context limit.")


def load_main_inputs(root: Path, output: Path | None = None):
    output = output or root / "preparation_main"
    original, ids, metadata, data, _, provenance = frozen_sources(root)
    manifest_blob = (output / "main_preparation_manifest.json").read_bytes()
    manifest = json.loads(manifest_blob)
    require(manifest.get("stage") == "main_inputs_frozen_no_inference" and manifest.get("count") == 92,
            "Unexpected main preparation scope.")
    require(all(manifest.get(key) == value for key, value in provenance.items()), "Main preparation provenance changed.")
    require(manifest.get("model_revision") == original["model_revision"] and
            manifest.get("dataset_sha256") == original["dataset_sha256"], "Main preparation model/dataset mismatch.")
    require(manifest.get("ordered_ids") == ids, "Main manifest ID order mismatch.")
    payload = (output / "main_inputs.jsonl").read_bytes()
    require(manifest.get("payload_sha256") == {"main_inputs.jsonl": digest(payload)}, "Main payload checksum mismatch.")
    rows = jsonl(payload)
    validate_rows(rows, ids, metadata)
    return rows, data, {**provenance, "main_preparation_manifest_sha256": digest(manifest_blob),
                        "main_inputs_sha256": digest(payload), "dataset_sha256": original["dataset_sha256"]}


def materialize(root: Path, output: Path):
    if output.exists():
        rows, _, _ = load_main_inputs(root, output)
        return {"status": "existing_inputs_verified", "question_count": len(rows), "output": str(output)}
    original, ids, metadata, data, prompt, provenance = frozen_sources(root)
    expected = {"transformers": "4.44.2", "tokenizers": "0.19.1"}
    versions = {name: importlib.metadata.version(name) for name in expected}
    require(versions == expected, "Tokenizer libraries differ from the frozen preparation.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(root / "model_metadata"), use_fast=True,
                                              local_files_only=True, trust_remote_code=False)
    require(tokenizer.is_fast and digest(tokenizer.chat_template.encode()) == original["chat_template_sha256"],
            "Tokenizer/chat template mismatch.")
    rows = []
    for order, item_id in enumerate(ids, 1):
        source = data[item_id]
        content = prompt.format(context=source["context"], input=source["input"])
        tokens = tokenizer.apply_chat_template([{"role": "user", "content": content}],
                                              tokenize=True, add_generation_prompt=True)
        rows.append({**metadata[item_id], "pilot_order": order, "evaluation_order": order,
                     "eligible_zero_based_rank": order - 1, "input_ids": tokens, "attention_mask": [1] * len(tokens)})
    validate_rows(rows, ids, metadata)
    payload = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows).encode()
    manifest = {"schema_version": 1, "stage": "main_inputs_frozen_no_inference", "count": 92, "question_count": 92,
                "model_revision": original["model_revision"], "dataset_sha256": original["dataset_sha256"],
                **provenance, "ordered_ids": ids, "payload_sha256": {"main_inputs.jsonl": digest(payload)},
                "preparation_script_sha256": digest(Path(__file__).read_bytes()),
                "versions": {"python": platform.python_version(), **versions},
                "selection": "Use all 92 IDs fixed before Pilot; verify every previously frozen input hash.",
                "order_field_note": "evaluation_order is main order; pilot_order duplicates it for shared record-schema compatibility.",
                "inference_performed": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".main-inputs-", dir=output.parent))
    try:
        (temporary / "main_inputs.jsonl").write_bytes(payload)
        (temporary / "main_preparation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        require(not output.exists(), "Main output appeared during preparation; refusing replacement.")
        temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return {"status": "main_inputs_frozen_no_inference", "question_count": 92, "output": str(output)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    print(json.dumps(materialize(root, args.output_dir.resolve() if args.output_dir else root / "preparation_main")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
