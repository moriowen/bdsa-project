#!/usr/bin/env python3
"""Follow-up swap cases that restore one evidence span, or all evidence in one layer group (no inference).

Usage: python3 -I make_variant_cases.py <cases.json> <examples_config.json> <run dir> <out cases.json> <case id> [<case id> ...]

For each named case of <cases.json> (made by prepare_swap_cases.py) this writes:
  <case id>@span<i>     target positions of evidence string i of the example only (all layers)
  <case id>@L<lo>-<hi>  all target positions, swapped only in layers lo..hi (0-9, 10-21, 22-31)
stored_tokens are copied, so the runner's identity condition still checks the original answer.
Positions are located with the same byte-level BPE alignment as prepare_swap_cases.py.
"""
import gzip, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "example_level_analysis" / "four_benchmarks" / "scripts"))
from analyze_retention import spans_for, locate

WINDOW = 8
GROUPS = ((0, 9), (10, 21), (22, 31))


def main(cases_path, cfg_path, run_dir, out, *ids):
    base = json.loads(Path(cases_path).read_text())
    cfg = json.loads(Path(cfg_path).read_text())
    by_id = {c["case_id"]: c for c in base["cases"]}
    exs = {e["label"]: e for e in cfg["examples"]}
    cases = []
    for cid in ids:
        c = by_id[cid]
        ex = exs[c["label"]]
        m = json.load(gzip.open(Path(run_dir) / "input_maps" / f"{c['question_id']}.json.gz"))
        prompt, spans = spans_for(m)
        hist = len(m["tokens"]) - WINDOW
        union = set()
        for i, s in enumerate(ex["evidence"]):
            pos = sorted({p for p in locate(prompt, spans, s) if p < hist})
            union |= set(pos)
            cases.append(dict(c, case_id=f"{cid}@span{i}", variant=f"evidence string {i} only: {s[:80]}", target_positions=pos))
        if union != set(c["target_positions"]):
            raise SystemExit(f"{cid}: spans do not add up to the original target positions")
        for lo, hi in GROUPS:
            cases.append(dict(c, case_id=f"{cid}@L{lo}-{hi}", variant=f"all evidence, layers {lo}-{hi} only", layers=[lo, hi]))
    Path(out).write_text(json.dumps({"rule": "variants of " + Path(cases_path).name + ": one evidence string, or one layer group",
                                     "dataset": base["dataset"], "run": base["run"], "cases": cases}, indent=1) + "\n")
    print(len(cases), [c["case_id"] for c in cases])


if __name__ == "__main__":
    main(*sys.argv[1:])
