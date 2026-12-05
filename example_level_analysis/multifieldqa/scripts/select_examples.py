#!/usr/bin/env python3
"""Build summary.csv, selected_examples.json and selection_manifest.json (no inference).

Usage: python3 -I select_examples.py <out dir>

Inputs (all existing artifacts):
  run main_16mib_trace_20261103 (92 MultiFieldQA questions x 5 methods, 16 MiB, official QA F1)
  scripts/examples_config.json (correctness rule, manual labels, evidence strings)
  old/experiments/exp4_evidence_swap results (existing evidence-swap intervention, same run settings)
  traces/retention_metrics.json (from analyze_retention.py)
"""
import csv, gzip, json, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
WS = REPO / "old/main/workspace"
RUN = WS / "runs/main_16mib_trace_20261103"
DATA = WS / "data/multifieldqa_en.jsonl"
EXP4 = REPO / "old/experiments/exp4_evidence_swap/results/exp4_evidence_swap_20261112T2151Z"
METHODS = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")
COMPRESSED = METHODS[1:]
DIFF = {"easy": (4, 4), "medium": (2, 3), "hard": (0, 1)}


def main(out):
    out = Path(out)
    cfg = json.loads((HERE / "examples_config.json").read_text())
    data = {r["_id"]: r for r in map(json.loads, DATA.read_text().splitlines()) if r}
    comp = {q["id"]: q for q in json.loads((RUN / "main/scoring/comparison.json").read_text())["questions"]}
    proto = json.loads((RUN / "main/snapkv.protocol.json").read_text())
    exp4 = {}
    for m in COMPRESSED:
        for line in gzip.open(EXP4 / f"{m}.jsonl.gz", "rt"):
            r = json.loads(line)
            exp4.setdefault((r["question_id"], m), []).append({"condition": r["condition"], "prediction": r["prediction"],
                                                               "same_as_fullkv": r["same_as_fullkv"]})
    metrics = json.loads((out / "traces/retention_metrics.json").read_text())["examples"]

    rows, selected = [], []
    for ex in cfg["examples"]:
        q, d = comp[ex["id"]], data[ex["id"]]
        lab = ex["labels"]
        n_ok = sum(lab[m] == "correct" for m in COMPRESSED)
        lo, hi = DIFF[ex["difficulty"]]
        assert lo <= n_ok <= hi, (ex["label"], n_ok)
        assert lab["FullKV"] == "correct", ex["label"]
        rows.append({"label": ex["label"], "evaluation_order": ex["evaluation_order"], "id": ex["id"], "difficulty": ex["difficulty"],
                     "compressed_correct": f"{n_ok}/4", "input_tokens": q["input_token_count"],
                     **{f"{m}_f1": round(100 * q["methods"][m]["qa_f1"], 1) for m in METHODS},
                     **{f"{m}_correct": lab[m] for m in METHODS}})
        inter = {m: exp4[(ex["id"], m)] for m in COMPRESSED if (ex["id"], m) in exp4}
        selected.append({
            "label": ex["label"], "evaluation_order": ex["evaluation_order"], "dataset_sample_id": ex["id"], "difficulty": ex["difficulty"],
            "compressed_correct": n_ok, "input_tokens": q["input_token_count"], "cache_budget": "16 MiB (16,777,216 B +-0.5%) of K/V after prefill for each compressed method; FullKV uncompressed",
            "question": d["input"], "ground_truth_answers": d["answers"], "context": d["context"],
            "context_note": "Complete original LongBench context. The model input is this context inside the official LongBench prompt and the Llama-3 chat template; exact token IDs are in the run's main_inputs.jsonl.",
            "evidence_quotes": ex["evidence"], "distractor_quotes": ex["distractors"],
            "evidence_token_ranges": metrics[ex["label"]]["evidence_token_ranges"],
            "evidence_relative_position": metrics[ex["label"]]["evidence_relative_position"],
            "answers": {m: {"prediction": q["methods"][m]["prediction"], "official_qa_f1": round(100 * q["methods"][m]["qa_f1"], 1),
                            "correctness": lab[m], "generated_token_ids": q["methods"][m]["generated_token_ids"]} for m in METHODS},
            "correctness_notes": ex["notes"],
            "existing_intervention_evidence": {"source": "Experiment 4 (evidence swap), run exp4_evidence_swap_20261112T2151Z, same 16 MiB settings; 'identity' reproduces the stored answer, 'evidence' restores dropped evidence positions in place of the lowest-scored kept rows, 'random_k' restores the same number of random non-evidence positions.",
                                               "cases": inter} if inter else None,
        })
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / "selected_examples.json").write_text(json.dumps({
        "dataset": "LongBench v1 multifieldqa_en", "run": RUN.name, "model": proto["model"]["id"] + "@" + proto["model"]["revision"],
        "generation": proto["generation"], "methods": proto["methods"], "compression_common": proto["compression_common"],
        "correctness_rule": cfg["correctness_rule"], "examples": selected}, indent=1, ensure_ascii=False) + "\n")

    # screening of all 92 questions (automatic facts only; correctness is manual, see manual_adjudications)
    screen = []
    for qid, q in comp.items():
        preds = [q["methods"][m]["prediction"].strip() for m in METHODS]
        screen.append({"evaluation_order": q["evaluation_order"], "id": qid, "input_tokens": q["input_token_count"],
                       "all_five_identical": len(set(preds)) == 1,
                       "compressed_identical_to_fullkv": sum(p == preds[0] for p in preds[1:]),
                       "f1": {m: round(100 * q["methods"][m]["qa_f1"], 1) for m in METHODS}})
    cnt = Counter(s["all_five_identical"] for s in screen)
    manifest = {
        "source_run": RUN.name, "candidate_pool": f"all {len(screen)} eligible MultiFieldQA questions of the run (every question has answers from all five methods)",
        "why_this_run": "Only completed run with all 92 eligible MultiFieldQA questions, all five methods, the 16 MiB budget and retained-position traces. Experiment A (same settings) has only 10 MultiFieldQA inputs, too few for the required patterns.",
        "procedure": [
            "1. Fix the correctness rule before selection (examples_config.json: correctness_rule).",
            "2. Screen all 92 questions: read every question, reference and the five answers (candidates table from build_candidates.py).",
            "3. Exclude questions where all five answers are identical from the medium and hard pools; they cannot show a method difference.",
            "4. Prefer questions where FullKV is correct; exclude questions whose FullKV answer is wrong or only partial.",
            "5. Manually label the four compressed answers of each remaining candidate; count successes; place in easy (4/4), medium (2-3/4) or hard (0-1/4).",
            "6. Choose three per level for diversity: easy by evidence position (start, middle, end) and length; medium covering 3/4 with different failing methods and one 2/2 split; hard with one 0/4 example (FullKV correct) and two 1/4 examples won by different methods.",
            "7. Locate evidence and distractor passages by exact string search in the context; record token ranges."],
        "screen_counts": {"questions": len(screen), "all_five_answers_identical": cnt[True], "answers_differ": cnt[False]},
        "selected": [{k: r[k] for k in ("label", "evaluation_order", "id", "difficulty", "compressed_correct")} for r in rows],
        "reasons": {
            "E1": "4/4; evidence at the very start of a 3,071-token context (1%); single numeric fact.",
            "E2": "4/4; evidence in the middle-late part (62%) of a 5,289-token manual; a similar warning sentence nearby is a mild distractor.",
            "E3": "4/4; evidence near the end (91%) of a 7,489-token text, the longest easy candidate; single opinion sentence.",
            "M1": "3/4; only PyramidKV fails (linear instead of square-root relation).",
            "M2": "3/4; only SnapKV fails (one of three subset names lost).",
            "M3": "2/4; SnapKV and Ada-SnapKV fail, PyramidKV and HeadKV succeed (5-item list).",
            "H1": "0/4 with FullKV correct (mandatory example); all four compressed answers are titles that do not occur in the context.",
            "H2": "1/4; only HeadKV succeeds ('latent space' vs 'complex plane').",
            "H3": "1/4; only SnapKV succeeds (name in a dense list of similar register entries). See the documented ambiguity."},
        "patterns_not_found": "In our screening of the 92 questions we did not find a clean 1/4 example in which only PyramidKV or only Ada-SnapKV succeeds while FullKV is correct; the two 1/4 examples are won by HeadKV (H2) and SnapKV (H3). Questions with all five answers identical were not labelled individually.",
        "manual_adjudications_of_unselected_candidates": [
            {"evaluation_order": 86, "pattern": "0/4, FullKV correct", "decision": "alternate to H1", "reason": cfg["alternates_documented_not_selected"][0]["reason"]},
            {"evaluation_order": 1, "pattern": "0/4, FullKV correct", "decision": "not selected", "reason": "Long LaTeX formula; correctness depends on symbol-level equivalence. H1 is easier to read and has the same causal test."},
            {"evaluation_order": 78, "pattern": "0/4, FullKV correct", "decision": "not selected", "reason": "Valid (compressed answers invent dataset years); FullKV adds 'UDD', which is outside the reference list, so FullKV is not clean."},
            {"evaluation_order": 65, "pattern": "0/4, FullKV correct", "decision": "not selected", "reason": "Compressed answers are half right ('increases' without 'then declines'); partial vs incorrect would be the deciding judgement."},
            {"evaluation_order": 87, "pattern": "1/4 (HeadKV)", "decision": "not selected", "reason": "FullKV names only the first of the two reference items, so FullKV is partial; compressed answers add invented subtitles."},
            {"evaluation_order": 73, "pattern": "3/4 or 4/4", "decision": "not selected", "reason": "PyramidKV's paraphrase ('computation time ... complexity of the problem') is borderline; label would be a judgement call."},
            {"evaluation_order": 76, "pattern": "3/4 or 4/4", "decision": "not selected", "reason": "Ada-SnapKV's answer is a degenerate repetition that still contains the reference words; borderline."},
            {"evaluation_order": 83, "pattern": "unclear", "decision": "not selected", "reason": "'The bowing of the fuselage sides' (SnapKV, Ada, HeadKV) is partially correct; borderline."},
            {"evaluation_order": 64, "pattern": "unclear", "decision": "not selected", "reason": "Compressed answers add a third factor not in the reference ('variability' / 'distance between environments'); borderline."},
            {"evaluation_order": 11, "pattern": "FullKV partial", "decision": "excluded", "reason": "FullKV omits the family's move, so FullKV is not a correct control."},
            {"evaluation_order": 27, "pattern": "FullKV wrong", "decision": "excluded", "reason": "FullKV answers 1860; all compressed methods answer the correct 1867."}],
        "all_questions_screen": sorted(screen, key=lambda s: s["evaluation_order"]),
    }
    (out / "selection_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print("wrote summary.csv, selected_examples.json, selection_manifest.json;", cnt)


if __name__ == "__main__":
    main(*sys.argv[1:])
