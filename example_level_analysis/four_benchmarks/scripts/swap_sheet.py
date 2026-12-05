#!/usr/bin/env python3
"""Labelling sheet for evidence-swap outputs (no inference, no labels assigned).

Usage: python3 swap_sheet.py <bench dir> <swap jsonl> [<swap jsonl> ...] > sheet.md

For every case it checks that the identity condition reproduced the stored answer token for token
(the run is invalid otherwise), reports the inserted and missing evidence rows, and prints the answer
of each condition (evidence, random_1..5) for hand labelling. Cases that already have labels in
<bench dir>/swap/swap_labels.json are marked. LCC answers are shown as the scored line.
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "workspace" / "experiment_a"))
CONDS = ["identity", "evidence"] + [f"random_{i}" for i in range(1, 6)]


def main(bench, files):
    lab_path = Path(bench) / "swap" / "swap_labels.json"
    labelled = json.loads(lab_path.read_text())["labels"] if lab_path.exists() else {}
    cases, bad = {}, []
    for f in files:
        for r in map(json.loads, Path(f).read_text().splitlines()):
            cases.setdefault(r["case_id"], {})[r["condition"]] = r
    out = []
    for cid, c in sorted(cases.items()):
        missing = [k for k in CONDS if k not in c or c[k].get("status") != "ok"]
        ident = c.get("identity", {}).get("same_as_stored")
        if missing or not ident:
            bad.append(cid)
        ev = c.get("evidence", {})
        out += ["", f"## {cid}" + (" (already labelled)" if cid in labelled else ""),
                f"identity reproduces stored answer: {ident}; missing conditions: {missing or 'none'}",
                f"evidence rows inserted / missing: {ev.get('inserted_rows')} / {ev.get('missing_evidence_slots')}; "
                f"heads with every evictable row replaced: {ev.get('heads_all_evictable_rows_replaced')}"]
        for k in CONDS[1:]:
            if k in c:
                p = c[k]["prediction"]
                if c[k].get("task") == "lcc":
                    from analyze import official_evaluation_text
                    p = official_evaluation_text("lcc", p).split("\n")[0]
                out.append(f"\n**{k}** ({c[k].get('generated_token_count', len(c[k].get('generated_token_ids', [])))} tokens): {p.strip()}")
    print(f"# Swap sheet: {len(cases)} cases; invalid (identity failed or condition missing): {bad or 'none'}")
    print("\n".join(out))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
