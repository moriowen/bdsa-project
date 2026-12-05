"""Freeze answer-blind pilot inputs. No weights, model execution, or network.

Run only after the pinned local tokenizer/configuration files are available.
Outputs contain IDs, lengths, hashes, and the ten selected input token lists;
reference answers and source question/context text are never written or printed.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
MODEL_REVISION = "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"
DATASET_REVISION = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
DATASET_SHA256 = "0aac182fd317dcf6d74f8e1e0f3e61029407435346c2e0b3ff9fb45ae49c5c3f"
LONGBENCH_REVISION = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
PROMPT_FILE_SHA256 = "56d22ad4f382169c2b8a11ff4c982a4a1bea096c8152b0f0b85b64686b157c30"
EXPECTED_VERSIONS = {"transformers": "4.44.2", "tokenizers": "0.19.1"}
REQUIRED_METADATA = (
    "config.json", "tokenizer_config.json", "tokenizer.json",
    "special_tokens_map.json", "generation_config.json",
)
MAX_CONTEXT_TOKENS = 8192
MAX_NEW_TOKENS = 64
PILOT_COUNT = 10


class PreparationError(Exception):
    """Safe, input-content-free validation error for display."""


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def compact_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def token_hash(token_ids: list[int]) -> str:
    """SHA256 of UTF-8 compact JSON integer list, with no trailing newline."""
    return sha256_bytes(compact_json(token_ids).encode("utf-8"))


def pilot_rank_indices(count: int) -> list[int]:
    """Ten evenly spread zero-based ranks, round-half-up; includes endpoints."""
    if count < PILOT_COUNT:
        raise ValueError("Fewer than ten eligible questions; do not alter selection silently.")
    ranks = [(2 * j * (count - 1) + 9) // 18 for j in range(PILOT_COUNT)]
    if len(set(ranks)) != PILOT_COUNT:
        raise ValueError("Pilot ranks are not unique.")
    return ranks


def require(condition: bool, message: str) -> None:
    if not condition:
        raise PreparationError(message)


def read_json_object(path: Path) -> tuple[dict, bytes]:
    blob = path.read_bytes()
    parsed = json.loads(blob)
    require(isinstance(parsed, dict), f"Expected a JSON object: {path.name}")
    return parsed, blob


def validate_metadata(folder: Path) -> tuple[dict, dict, dict, dict[str, str]]:
    missing = [name for name in (*REQUIRED_METADATA, "access_status.json")
               if not (folder / name).is_file()]
    require(not missing, "Required local model metadata unavailable: " + ", ".join(missing))
    status, status_blob = read_json_object(folder / "access_status.json")
    require(status.get("model") == MODEL_ID, "Model metadata source model mismatch.")
    require(status.get("revision") == MODEL_REVISION, "Model metadata revision mismatch.")
    parsed = {}
    hashes = {"access_status.json": sha256_bytes(status_blob)}
    for name in REQUIRED_METADATA:
        file_status = status.get("files", {}).get(name, {})
        require(file_status.get("status") == "downloaded", f"Download not confirmed: {name}")
        parsed[name], blob = read_json_object(folder / name)
        hashes[name] = sha256_bytes(blob)
        require(file_status.get("bytes") == len(blob), f"Metadata byte count mismatch: {name}")
        if "sha256" in file_status:
            require(file_status["sha256"] == hashes[name], f"Metadata checksum mismatch: {name}")
    require(parsed["config.json"].get("model_type") == "llama", "Expected a Llama configuration.")
    require(parsed["config.json"].get("max_position_embeddings") == MAX_CONTEXT_TOKENS,
            "Model context limit differs from the fixed 8192-token protocol.")
    require(isinstance(parsed["tokenizer_config.json"].get("chat_template"), str),
            "A single explicit official chat template is required.")
    return (parsed["tokenizer_config.json"], parsed["tokenizer.json"],
            parsed["generation_config.json"], hashes)


def validate_token_ids(values: object) -> list[int]:
    require(isinstance(values, list) and bool(values), "Tokenizer returned no flat input token list.")
    require(all(type(value) is int and value >= 0 for value in values),
            "Tokenizer returned invalid token IDs.")
    return values


def special_token_id(tokenizer, spelling: str, config: dict, backend: dict) -> int:
    value = tokenizer.convert_tokens_to_ids(spelling)
    require(type(value) is int and value >= 0, f"Required special token missing: {spelling}")
    require(tokenizer.convert_ids_to_tokens(value) == spelling,
            f"Required special token does not round-trip: {spelling}")
    # all_special_ids only covers named special-token roles in this version;
    # Llama 3's end_of_text remains a special added token without a named role.
    config_record = config.get("added_tokens_decoder", {}).get(str(value), {})
    require(config_record.get("content") == spelling and config_record.get("special") is True,
            f"Official tokenizer configuration does not mark token special: {spelling}")
    backend_records = [record for record in backend.get("added_tokens", [])
                       if record.get("id") == value]
    require(len(backend_records) == 1 and backend_records[0].get("content") == spelling
            and backend_records[0].get("special") is True,
            f"Official tokenizer backend does not mark token special: {spelling}")
    loaded_record = tokenizer.added_tokens_decoder.get(value)
    require(loaded_record is not None and loaded_record.content == spelling
            and loaded_record.special is True,
            f"Loaded tokenizer does not retain the official special-token flag: {spelling}")
    return value


def run() -> None:
    output = ROOT / "preparation"
    require(not output.exists(),
            "preparation already exists; frozen artifacts are never overwritten. Review separately.")
    metadata_folder = ROOT / "model_metadata"
    tokenizer_config, tokenizer_backend, generation_config, metadata_hashes = validate_metadata(metadata_folder)

    data_path = ROOT / "data" / "multifieldqa_en.jsonl"
    data_blob = data_path.read_bytes()
    require(sha256_bytes(data_blob) == DATASET_SHA256, "Official dataset SHA256 mismatch.")
    prompt_path = ROOT / "vendor" / "LongBench" / "LongBench" / "config" / "dataset2prompt.json"
    prompt_blob = prompt_path.read_bytes()
    require(sha256_bytes(prompt_blob) == PROMPT_FILE_SHA256, "Official prompt file SHA256 mismatch.")
    prompt_format = json.loads(prompt_blob)["multifieldqa_en"]
    require(isinstance(prompt_format, str), "Official prompt is not a string.")

    versions = {name: importlib.metadata.version(name) for name in EXPECTED_VERSIONS}
    require(versions == EXPECTED_VERSIONS,
            f"Library version mismatch: expected {EXPECTED_VERSIONS}, found {versions}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    # Keep cache bookkeeping inside this project; leave HF_HOME/auth storage alone.
    os.environ["HF_HUB_CACHE"] = str(ROOT / ".cache" / "huggingface" / "hub")
    # Tokenizer only: no AutoModel, torch model, weights, or generate call.
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(metadata_folder), use_fast=True, local_files_only=True, trust_remote_code=False,
    )
    require(tokenizer.is_fast, "The fixed protocol requires the fast tokenizer.")
    require(tokenizer.chat_template == tokenizer_config["chat_template"],
            "Loaded chat template differs from the pinned tokenizer configuration.")
    bos_id = special_token_id(tokenizer, "<|begin_of_text|>", tokenizer_config, tokenizer_backend)
    end_of_text_id = special_token_id(tokenizer, "<|end_of_text|>", tokenizer_config, tokenizer_backend)
    end_of_turn_id = special_token_id(tokenizer, "<|eot_id|>", tokenizer_config, tokenizer_backend)
    eos_id = tokenizer.eos_token_id
    require(type(eos_id) is int and eos_id == special_token_id(
        tokenizer, str(tokenizer.eos_token), tokenizer_config, tokenizer_backend),
            "Tokenizer EOS ID is missing or is not special.")
    model_eos = generation_config.get("eos_token_id")
    require(type(model_eos) is int or
            (isinstance(model_eos, list) and bool(model_eos) and
             all(type(value) is int for value in model_eos)),
            "Official generation EOS token IDs are unavailable.")
    model_eos_ids = [model_eos] if type(model_eos) is int else model_eos
    stop_ids = sorted({eos_id, end_of_turn_id, end_of_text_id})
    require(set(model_eos_ids).issubset(stop_ids),
            "Official generation EOS contains unexpected IDs; review the stop policy.")

    records = []
    inputs_by_id = {}
    seen_ids = set()
    # The source JSON contains answers, but only these three input-side fields are accessed.
    # In particular, the supplied 'length' field is not used for selection.
    for raw_line in data_blob.splitlines():
        if not raw_line.strip():
            continue
        source = json.loads(raw_line)
        item_id = source["_id"]
        require(isinstance(item_id, str) and bool(item_id), "Invalid question ID.")
        require(item_id not in seen_ids, "Duplicate question ID.")
        seen_ids.add(item_id)
        require(isinstance(source["context"], str) and isinstance(source["input"], str),
                "Invalid input-side dataset fields.")
        prompt = prompt_format.format(context=source["context"], input=source["input"])
        tokens = validate_token_ids(tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
        ))
        require(tokens[0] == bos_id, "Final input does not begin with the official BOS token.")
        require(len(tokens) == 1 or tokens[1] != bos_id, "Duplicated leading BOS token.")
        count = len(tokens)
        eligible = count + MAX_NEW_TOKENS <= MAX_CONTEXT_TOKENS
        records.append({
            "id": item_id, "input_token_count": count,
            "input_token_ids_sha256": token_hash(tokens),
            "status": "eligible" if eligible else "excluded_over_context_limit",
        })
        if eligible:
            inputs_by_id[item_id] = tokens
    require(len(records) == 150 and len(seen_ids) == 150, "Expected 150 distinct source questions.")
    eligible = sorted((item for item in records if item["status"] == "eligible"),
                      key=lambda item: (item["input_token_count"], item["id"]))
    ranks = pilot_rank_indices(len(eligible))
    selected = [eligible[index] for index in ranks]
    excluded = [item for item in records if item["status"] != "eligible"]

    payloads = {}

    def save_json(name: str, value: object) -> None:
        payloads[name] = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    payloads["input_manifest.jsonl"] = (
        "".join(compact_json(item) + "\n" for item in records).encode("utf-8")
    )
    save_json("eligible_ids.json", {
        "count": len(eligible), "order": "input_token_count ascending, then ID ascending",
        "ids": [item["id"] for item in eligible],
    })
    save_json("excluded_ids.json", {
        "count": len(excluded), "reason": "final_input_tokens + 64 > 8192; no truncation",
        "ids": [item["id"] for item in excluded],
    })
    save_json("pilot_ids.json", {
        "count": PILOT_COUNT, "eligible_count": len(eligible),
        "selection": "round-half-up(j*(N-1)/9), j=0..9, on eligible length/ID ranks",
        "zero_based_ranks": ranks, "ids": [item["id"] for item in selected],
    })
    payloads["pilot_inputs.jsonl"] = "".join(
        compact_json({
            **item, "pilot_order": order, "eligible_zero_based_rank": rank,
            "input_ids": inputs_by_id[item["id"]],
            "attention_mask": [1] * item["input_token_count"],
        }) + "\n"
        for order, (rank, item) in enumerate(zip(ranks, selected), start=1)
    ).encode("utf-8")
    save_json("preparation_manifest.json", {
        "schema_version": 1, "stage": "preparation_only_no_inference",
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "dataset_id": "zai-org/LongBench", "dataset_subset": "multifieldqa_en",
        "dataset_revision": DATASET_REVISION, "dataset_sha256": DATASET_SHA256,
        "longbench_code_revision": LONGBENCH_REVISION,
        "prompt_file_sha256": PROMPT_FILE_SHA256,
        "prompt_template_sha256": sha256_bytes(prompt_format.encode("utf-8")),
        "chat_template_sha256": sha256_bytes(tokenizer.chat_template.encode("utf-8")),
        "model_metadata_file_sha256": metadata_hashes,
        "preparation_script_sha256": sha256_bytes(Path(__file__).read_bytes()),
        "versions": {"python": platform.python_version(), **versions},
        "tokenizer_class": type(tokenizer).__name__, "use_fast": True,
        "chat_messages": "one user message; no system message",
        "apply_chat_template": {"tokenize": True, "add_generation_prompt": True},
        "max_input_plus_output_tokens": MAX_CONTEXT_TOKENS, "max_new_tokens": MAX_NEW_TOKENS,
        "bos_token_id": bos_id, "tokenizer_eos_token_id": eos_id,
        "eot_token_id": end_of_turn_id, "end_of_text_token_id": end_of_text_id,
        "model_generation_eos_token_id": model_eos,
        "fixed_generation_stop_token_ids": stop_ids,
        "token_hash_encoding": "UTF-8 compact JSON integer list; no trailing newline",
        "source_count": len(records), "eligible_count": len(eligible),
        "excluded_count": len(excluded), "pilot_count": PILOT_COUNT,
        "selection_uses": ["final_input_token_count", "_id"],
        "payload_sha256": {name: sha256_bytes(blob) for name, blob in payloads.items()},
    })

    # All validation and tokenization finish before any output is published.
    temporary = Path(tempfile.mkdtemp(prefix=".preparation-", dir=ROOT))
    try:
        for name, blob in payloads.items():
            (temporary / name).write_bytes(blob)
        # Exclusive destination creation prevents replacement of an existing frozen set.
        output.mkdir(exist_ok=False)
        for name in payloads:
            (temporary / name).rename(output / name)
    finally:
        shutil.rmtree(temporary)
    print(json.dumps({
        "stage": "preparation_only_no_inference", "source_count": len(records),
        "eligible_count": len(eligible), "excluded_count": len(excluded),
        "pilot_count": PILOT_COUNT, "output": str(output),
    }))


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        # Avoid echoing source strings or credential-bearing diagnostic messages.
        if isinstance(error, (PreparationError, FileNotFoundError, importlib.metadata.PackageNotFoundError)):
            print(f"Preparation stopped: {error}", file=sys.stderr)
        else:
            print(f"Preparation stopped ({type(error).__name__}); no inference was run.", file=sys.stderr)
        sys.exit(1)
