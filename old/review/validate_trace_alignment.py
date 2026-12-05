"""Independently validate derived source alignment without ML dependencies.

Run from any directory with --workspace pointing to an extracted experiment
workspace containing model_metadata/, data/, preparation_main/, and runs/.
The input artifacts are read only; only the requested report is written.
"""
import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path

import trace_retention_metrics


DEFAULT_RUN = "main_16mib_trace_20261103"
UPSTREAM_OFFSET_SOURCE = (
    "https://github.com/huggingface/tokenizers/blob/v0.19.1/"
    "tokenizers/src/models/bpe/model.rs#L432-L435"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    with (gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz"
          else path.open(encoding="utf-8")) as stream:
        return json.load(stream)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_records(path, key):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    result = {row[key]: row for row in rows}
    require(len(rows) == len(result), f"Duplicate {key} in {path}")
    return result


def validate_alignment(workspace, run_dir):
    tokenizer_path = workspace / "model_metadata/tokenizer.json"
    tokenizer = read_json(tokenizer_path)
    require(tokenizer["normalizer"] is None, "Unsupported tokenizer normalizer")
    require(tokenizer["decoder"]["type"] == "ByteLevel", "Expected ByteLevel decoder")
    require(tokenizer["model"]["type"] == "BPE", "Expected BPE model")
    require(tokenizer["model"]["ignore_merges"] is True, "Expected pinned ignore_merges setting")
    vocab = {value: key for key, value in tokenizer["model"]["vocab"].items()}
    added = {entry["id"]: entry for entry in tokenizer["added_tokens"]}
    require(len(vocab) == len(tokenizer["model"]["vocab"]), "Duplicate vocabulary IDs")
    require(len(added) == len(tokenizer["added_tokens"]), "Duplicate added-token IDs")
    require(set(vocab).isdisjoint(added), "Overlapping vocabulary and added-token IDs")

    # Independent construction of the reversible ByteLevel alphabet. The helper
    # uses alphabet lists; this validator enumerates the 256 original byte values.
    inverse, extra = {}, 0
    for value in range(256):
        visible = (0x21 <= value <= 0x7E or 0xA1 <= value <= 0xAC or 0xAE <= value <= 0xFF)
        code = value if visible else 256 + extra
        extra += not visible
        inverse[chr(code)] = value
    require(len(inverse) == 256, "Incomplete ByteLevel inverse")

    main = read_records(workspace / "preparation_main/main_inputs.jsonl", "id")
    data = read_records(workspace / "data/multifieldqa_en.jsonl", "_id")
    require(len(main) == 92, "This experiment requires exactly 92 frozen main inputs")
    records, total, boundary_examples, seen = [], collections.Counter(), [], set()
    for filename in sorted((run_dir / "input_maps").glob("*.json.gz")):
        original = read_json(filename)
        derived = trace_retention_metrics.derive_mapping(original)
        text, item_id = original["formatted_prompt"], original["question_id"]
        require(item_id in main and item_id not in seen, f"Unexpected/duplicate map: {item_id}")
        require(filename.name == f"{item_id}.json.gz", f"Map filename mismatch: {filename}")
        seen.add(item_id)
        tokens, source, payload = original["tokens"], data[item_id], text.encode("utf-8")
        ids = [token["token_id"] for token in tokens]
        require(ids == main[item_id]["input_ids"], f"Frozen input ID mismatch: {item_id}")
        token_hash = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        require(token_hash == main[item_id]["input_token_ids_sha256"] ==
                original["input_token_ids_sha256"], f"Input token hash mismatch: {item_id}")
        require(original["context"] == source["context"] and original["question"] == source["input"],
                f"Original dataset text mismatch: {item_id}")
        require(len(tokens) == len(derived["tokens"]), "Derived token count changed")

        # Independently assign every UTF-8 byte to its owning Unicode character.
        # No bisect or helper byte-boundary calculation is used here. Tokens that
        # split a multibyte character intentionally overlap its character span.
        byte_owner, boundaries, byte_offset = [], {0}, 0
        for character_index, character in enumerate(text):
            size = len(character.encode("utf-8"))
            byte_owner.extend([character_index] * size)
            byte_offset += size
            boundaries.add(byte_offset)
        require(len(byte_owner) == len(payload), "UTF-8 owner length mismatch")
        parts, per, offset = [], collections.Counter(), 0
        span_digest, char_coverage = hashlib.sha256(), bytearray(len(text))
        field_coverage = {field: bytearray(len(source[field])) for field in ("context", "input")}
        for index, (token, fixed) in enumerate(zip(tokens, derived["tokens"])):
            tid, piece = token["token_id"], token["token_piece"]
            require(token["position"] == fixed["position"] == index, "Token position mismatch")
            if tid in added:
                entry = added[tid]
                require(piece == entry["content"] and entry["special"] and
                        not entry["lstrip"] and not entry["rstrip"], "Unsupported special token")
                part = piece.encode("utf-8")
                per["special_tokens"] += 1
            else:
                require(vocab.get(tid) == piece, f"Pinned vocabulary mismatch: {item_id}:{index}")
                part = bytes(inverse[character] for character in piece)
                per["ordinary_tokens"] += 1
            require(part and fixed["token_id"] == tid and fixed["token_piece"] == piece,
                    "Empty or changed derived token")
            end = offset + len(part)
            require(payload[offset:end] == part, f"Prompt byte mismatch: {item_id}:{index}")
            lo, hi = byte_owner[offset], byte_owner[end - 1] + 1
            require(fixed["formatted_byte_span"] == [offset, end], "Derived byte span mismatch")
            require(fixed["formatted_char_span"] == [lo, hi] and fixed["text"] == text[lo:hi],
                    "Derived Unicode span mismatch")
            expected_sources = []
            for source_span in original["formatted_source_spans"]:
                field = source_span["field"]
                require(field in field_coverage, f"Unknown source field: {field}")
                source_text = source[field]
                require(text[source_span["start"]:source_span["end"]] == source_text,
                        "Formatted source field mismatch")
                left, right = max(lo, source_span["start"]), min(hi, source_span["end"])
                if left < right:
                    relative = [left - source_span["start"], right - source_span["start"]]
                    require(source_text[relative[0]:relative[1]] == text[left:right],
                            "Source character intersection mismatch")
                    expected_sources.append({"field": field, "char_span": relative})
                    field_coverage[field][relative[0]:relative[1]] = b"\1" * (relative[1] - relative[0])
            require(fixed["source_spans"] == expected_sources, "Derived source spans mismatch")
            char_coverage[lo:hi] = b"\1" * (hi - lo)
            old_lo, old_hi = token["formatted_char_span"]
            per["original_zero_width_tokens"] += old_lo == old_hi
            per["changed_character_spans"] += [lo, hi] != [old_lo, old_hi]
            per["changed_nonzero_original_spans"] += old_lo != old_hi and [lo, hi] != [old_lo, old_hi]
            split = offset not in boundaries or end not in boundaries
            per["tokens_splitting_utf8_characters"] += split
            if split and len(boundary_examples) < 10:
                boundary_examples.append(dict(question_id=item_id, position=index, token_id=tid,
                    token_piece=piece, byte_span=[offset, end], char_span=[lo, hi], character_text=text[lo:hi]))
            span_digest.update(json.dumps([index, tid, offset, end, lo, hi, expected_sources],
                ensure_ascii=False, separators=(",", ":")).encode())
            span_digest.update(b"\n")
            parts.append(part)
            offset = end
        require(b"".join(parts) == payload and offset == len(payload), "Incomplete prompt reconstruction")
        require(all(char_coverage) and all(all(coverage) for coverage in field_coverage.values()),
                f"Uncovered prompt/source characters: {item_id}")
        per.update(tokens=len(tokens), prompt_unicode_characters=len(text), prompt_utf8_bytes=len(payload))
        records.append(dict(question_id=item_id, evaluation_order=original["evaluation_order"],
            input_token_ids_sha256=token_hash, original_map_sha256=sha256(filename),
            decoded_prompt_sha256=hashlib.sha256(payload).hexdigest(),
            independent_alignment_sha256=span_digest.hexdigest(),
            all_token_pieces_match_pinned_vocabulary=True, all_prompt_bytes_reconstructed_exactly=True,
            derived_helper_matches_independent_byte_owner_spans=True,
            all_formatted_prompt_characters_covered=True,
            all_context_and_question_characters_covered=True, counts=dict(per)))
        total.update(per)
    require(seen == set(main), "Input map question set differs from the 92 frozen inputs")
    return dict(status="passed", question_count=len(records), run_id=run_dir.name,
        scope="Independent standard-library validation of all saved input maps; no tokenizer execution or inference",
        validator_sha256=sha256(Path(__file__).resolve()),
        tokenizer_json_sha256=sha256(tokenizer_path),
        helper_sha256=sha256(Path(trace_retention_metrics.__file__).resolve()),
        pinned_runtime_tokenizers_version=read_json(run_dir / "runtime.json")["packages"].get("tokenizers"),
        tokenizer_model_ignore_merges=True, tokenizer_decoder="ByteLevel", normalizer=None,
        totals=dict(total), utf8_split_examples=boundary_examples, records=records,
        original_offset_failure=dict(source=UPSTREAM_OFFSET_SOURCE,
            finding="The pinned tokenizers 0.19.1 ignore_merges vocabulary-hit fast path creates local offsets (0,0). The pinned tokenizer enables this path, explaining zero-width offsets for nonempty whole-piece vocabulary hits.",
            audit_miss="prepare_trace_inputs.py lines 64-73 and audit_trace_experiment.py lines 105-120 allow start==end, compare empty text slices, and skip empty source intersections. They check consistency and bounds, but not complete character coverage or token-piece decoding back to the prompt.",
            impact="Original formatted_char_span, text, and source_spans are incomplete for many nonempty tokens. Original input token IDs and retained cache position indices are unchanged. The previous original_text_and_character_spans_verified flag did not establish complete alignment coverage.",
            repair_scope="Derived interpretation artifact only. Exact byte reconstruction and pinned vocabulary identity establish alignment without regenerating answers or changing frozen files."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--run-dir", default=DEFAULT_RUN,
                        help="Absolute run path, workspace-relative path, or ID under workspace/runs")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent /
                        "trace_failure_candidates/alignment_independent_validation.json")
    args = parser.parse_args()
    workspace = args.workspace.expanduser().resolve()
    run_dir = Path(args.run_dir).expanduser()
    if not run_dir.is_absolute():
        run_dir = workspace / (run_dir if len(run_dir.parts) > 1 else Path("runs") / run_dir)
    report = validate_alignment(workspace, run_dir.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(status=report["status"], question_count=report["question_count"],
                         totals=report["totals"], output=str(args.output)), indent=2))


if __name__ == "__main__":
    main()
