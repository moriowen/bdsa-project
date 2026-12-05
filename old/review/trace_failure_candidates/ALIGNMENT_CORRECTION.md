# Source-alignment correction for failure analysis

The retained-position review found a defect in the original source-offset metadata: **355,150 of 436,774 tokens across the 92 saved inputs have zero-width character spans despite nonempty token content**. Consequently, their saved `text` and `source_spans` are empty. Directly measuring retention from those original spans silently omits relevant tokens, including some mathematical symbols.

The original **token IDs, token pieces, formatted prompt, and selected K/V position indices are intact**. The new analysis recovers complete source correspondence from those saved records; no inference, model loading, retokenization, answer regeneration, or modification of the completed run is involved.

## Why the earlier audits passed

The frozen [input-map writer](../../main/workspace/prepare_trace_inputs.py) accepted `start == end` tokenizer offsets. The frozen [trace auditor](../../main/workspace/audit_trace_experiment.py) checked bounds and consistency of existing slices, including empty slices, but did not require complete character coverage or reconstruct token bytes. Therefore its historical `original_text_and_character_spans_verified` flag does **not** establish complete token-to-source alignment. The audit files remain unchanged as historical records; this finding qualifies that aspect of their acceptance.

The pinned Tokenizers runtime is 0.19.1, with a ByteLevel decoder, no normalizer, and `ignore_merges=true`. In that version the BPE vocabulary-hit fast path constructs a token with local offsets `(0, 0)` ([upstream source](https://github.com/huggingface/tokenizers/blob/v0.19.1/tokenizers/src/models/bpe/model.rs#L432-L435)). This explains the observed zero-width offsets for nonempty vocabulary hits. The collection/audit design should have rejected or repaired these incomplete offsets before claiming complete alignment.

## Recovery and independent checks

1. Decode each saved ordinary token piece with the pinned ByteLevel alphabet; use literal UTF-8 for registered special tokens.
2. Require concatenated token bytes to equal the **entire saved formatted prompt byte for byte**.
3. Assign cumulative byte intervals and convert them to Unicode character intervals. A token splitting a multi-byte character overlaps that character rather than disappearing.
4. Intersect these intervals with the verified context/question boundaries.
5. Independently validate every token ID/piece against the pinned tokenizer vocabulary, and compare every derived interval against a separate byte-to-character-owner algorithm.

Results: all **92 inputs / 436,774 tokens** passed. Exactly **355,150** spans were repaired; **zero originally nonempty spans changed**. The independent check covers **2,294 tokens that split UTF-8 characters**, all formatted-prompt characters, and all context/question characters. The tokenizer JSON SHA-256 is `e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7`.

See [primary reconstruction validation](alignment_validation.json), [independent validation](alignment_independent_validation.json), [measurement helper](../trace_retention_metrics.py), and [independent validator](../validate_trace_alignment.py). All retention measurements in this review use the recovered alignment. Literal source quotations and every matching occurrence are retained so a reviewer can verify the boundaries.

## Effect on the experiment

The correction affects the interpretation of source locations. It does not change answers, generated tokens, official F1, cache capacities, or raw retained-position sets. The full raw logs remain usable for this analysis after the verified recovery. It does not resolve human answer correctness or causal attribution.

Original run files, source snapshots, release archives, and their hashes remain immutable. Anyone downloading those original maps must apply the derived alignment before source-based retention analysis. Anyone reusing the frozen capture code for a future experiment must include this validation/recovery step or fix the offset handling under a new source identity. Re-running the same frozen code alone would not address the defect.
