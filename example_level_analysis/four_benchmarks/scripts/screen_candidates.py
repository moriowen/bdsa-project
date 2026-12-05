#!/usr/bin/env python3
"""Screening sheet for hand labelling (no inference, no labels assigned).

Usage: python3 screen_candidates.py <candidates.json> <out.md> [--baseline <scored_candidates.json>]

<candidates.json> is the output of atharva/expF_examples/score_expF.py. For every input the sheet shows the
question, the references and all five answers with their official scores, and marks each compressed answer
that is token-identical to FullKV ("= FullKV"). Inputs where every answer is identical are listed only by
number, because they cannot separate the methods. With --baseline (an earlier run on the same inputs, for
example the 16 MiB run), the sheet also checks that FullKV generated the same tokens in both runs; FullKV
does not depend on the budget, so a difference points to a different GPU or software stack.
"""
import json, sys
from pathlib import Path

M = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")
NAMES = {"FullKV": "FullKV", "snapkv": "SnapKV", "pyramidkv": "PyramidKV", "adakv": "Ada-SnapKV", "headkv": "HeadKV-R2"}


def load(p):
    d = json.loads(Path(p).read_text())
    return {x["id"]: x for x in (d["inputs"] if isinstance(d, dict) else d)}


def main(cand_path, out, baseline=None):
    cands = load(cand_path)
    base = load(baseline) if baseline else {}
    same_all, rows, fk_diff = [], [], []
    for i, x in sorted(cands.items(), key=lambda kv: kv[1]["evaluation_order"]):
        fk = x["methods"]["FullKV"]["generated_token_ids"]
        if i in base and base[i]["methods"]["FullKV"]["generated_token_ids"] != fk:
            fk_diff.append(x["evaluation_order"])
        diff = [m for m in M[1:] if x["methods"][m]["generated_token_ids"] != fk]
        (rows if diff else same_all).append((len(diff), x))
    rows.sort(key=lambda r: (-r[0], r[1]["evaluation_order"]))
    s = [f"# Screening sheet: {Path(cand_path).name}", "",
         f"{len(cands)} inputs. {len(same_all)} have five identical answers: " + ", ".join(f"#{x['evaluation_order']}" for _, x in same_all) + ".",
         f"{len(rows)} have at least one compressed answer that differs from FullKV (listed below, most differences first)."]
    if base:
        s.append(f"FullKV tokens differ from the baseline run on {len(fk_diff)} inputs" + (": " + ", ".join(f"#{o}" for o in fk_diff) if fk_diff else "") + ".")
    for n, x in rows:
        s += ["", f"## #{x['evaluation_order']} ({n} of 4 differ) · {x['input_tokens']:,} tokens · {x['id']}",
              f"**Question:** {x['question'][-400:]}", f"**References:** {x['answers']}", "",
              "| Method | Answer | Score | |", "|---|---|---:|---|"]
        fk = x["methods"]["FullKV"]["generated_token_ids"]
        for m in M:
            r = x["methods"][m]
            mark = "" if m == "FullKV" else ("= FullKV" if r["generated_token_ids"] == fk else "differs")
            ans = r["prediction"].strip().replace("|", "\\|").replace("\n", " ")
            s.append(f"| {NAMES[m]} | {ans[:300]} | {r['score']:.1f} | {mark} |")
    Path(out).write_text("\n".join(s) + "\n")
    print(f"wrote {out}: {len(rows)} inputs to label, {len(same_all)} identical" + (f", FullKV differs from baseline on {len(fk_diff)}" if base else ""))


if __name__ == "__main__":
    a = sys.argv[1:]
    b = a[a.index("--baseline") + 1] if "--baseline" in a else None
    main(a[0], a[1], b)
