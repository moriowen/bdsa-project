#!/usr/bin/env python3
"""Per-token evidence retention for one Experiment A case (slide 'why it fails', strip chart).

Usage: python3 evidence_strip.py <expA run dir> <input id> "<evidence substring>" <out.json>
For every token of the evidence substring: share of the 256 (layer, KV head) pairs that kept it,
per method, from the Experiment A 16 MiB traces. Byte spans rebuilt as in case_retention.py.
"""
import gzip, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expC_swap"))
from prepare_cases import spans_for  # noqa: E402

METHODS = ("snapkv", "pyramidkv", "adakv", "headkv")


def main(run, iid, evidence, out):
    m = json.load(gzip.open(f"{run}/input_maps/{iid}.json.gz"))
    prompt, spans = spans_for(m)
    s = prompt.find(evidence.encode("utf-8")); assert s >= 0, "evidence not found"
    e = s + len(evidence.encode("utf-8"))
    toks = [i for i, (a, b) in enumerate(spans) if a < e and b > s]
    text = [prompt[max(spans[i][0], s):min(spans[i][1], e)].decode("utf-8", "replace") for i in toks]
    res = {"input_id": iid, "evidence": evidence, "positions": toks, "tokens": text, "kept_share": {}}
    for meth in METHODS:
        tr = json.load(gzip.open(f"{run}/traces/{meth}/{iid}.json.gz"))
        heads = [set(h["historical_positions"]) for L in tr["layers"] for h in L["heads"]]
        res["kept_share"][meth] = [round(sum(p in h for h in heads) / len(heads), 4) for p in toks]
        res[f"mean_{meth}"] = round(sum(res["kept_share"][meth]) / len(toks), 4)
    Path(out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(len(toks), "tokens;", {k: res[f"mean_{k}"] for k in METHODS})
    for t, *v in zip(text, *(res["kept_share"][k] for k in METHODS)):
        print(repr(t), *(f"{x:.2f}" for x in v))


if __name__ == "__main__":
    main(*sys.argv[1:])
