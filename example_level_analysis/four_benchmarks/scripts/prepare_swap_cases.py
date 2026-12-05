#!/usr/bin/env python3
"""Evidence-swap cases for the selected Experiment F examples (no inference).

Usage: python3 -I prepare_swap_cases.py <examples_config.json> <run dir> <out cases.json>
A case = (method, example) where the method's answer is labelled incorrect and FullKV is correct.
Target positions = every prompt token that overlaps an evidence string of the example (located with
the same byte-level BPE alignment as analyze_retention.py), excluding the last 8 (observation window).
stored_tokens = the method's generated tokens from records/trace (the answer analysed in the report);
the swap runner's identity condition must reproduce them.
"""
import gzip, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_retention import spans_for, locate

WINDOW = 8


def main(cfg_path, run_dir, out):
    cfg, run = json.loads(Path(cfg_path).read_text()), Path(run_dir)
    rows = {json.loads(l)["id"]: json.loads(l) for l in (run / "inputs.jsonl").read_text().splitlines() if l.strip()}
    cases = []
    for ex in cfg["examples"]:
        if ex["labels"]["FullKV"] != "correct":
            continue
        m = json.load(gzip.open(run / "input_maps" / f"{ex['id']}.json.gz"))
        prompt, spans = spans_for(m)
        hist = len(m["tokens"]) - WINDOW
        pos = sorted({p for s in ex["evidence"] for p in locate(prompt, spans, s) if p < hist})
        for meth, lab in ex["labels"].items():
            if meth == "FullKV" or lab == "correct":
                continue
            rec = json.loads((run / "records/trace" / meth / "rep_00" / f"{ex['id']}.json").read_text())["result"]
            cases.append({"case_id": f"{cfg['dataset']}_{ex['label']}__{meth}", "label": ex["label"], "method": meth,
                          "question_id": ex["id"], "task": rows[ex["id"]]["task"], "stored_tokens": rec["generated_token_ids"],
                          "target_positions": pos})
    Path(out).write_text(json.dumps({"rule": "selected example, method labelled incorrect, FullKV correct; evidence strings of examples_config.json; positions < input_len - 8",
                                     "dataset": cfg["dataset"], "run": cfg["run"], "cases": cases}, indent=1) + "\n")
    print(cfg["dataset"], len(cases), [c["case_id"] for c in cases])


if __name__ == "__main__":
    main(*sys.argv[1:])
