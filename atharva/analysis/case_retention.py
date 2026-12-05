#!/usr/bin/env python3
"""Evidence retention for one Experiment A case (slide 3: V1, R1-R4).

Usage: python3 case_retention.py <run_dir> <input_id> "<evidence substring>" [word ...]
Token byte offsets are rebuilt from byte-level BPE pieces, because saved
formatted_char_span values can be zero-width (see ALIGNMENT_CORRECTION.md).
"""
import gzip, json, sys

def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

def main():
    run, iid, evidence, *words = sys.argv[1:]
    m = json.load(gzip.open(f"{run}/input_maps/{iid}.json.gz"))
    prompt = m["formatted_prompt"].encode("utf-8")
    dec = byte_decoder()
    spans, pos = [], 0
    for t in m["tokens"]:
        piece = t["token_piece"]
        if t["kind"] == "special" or piece.startswith("<|"):
            b = piece.encode("utf-8")
        else:
            b = bytes(dec[ch] for ch in piece)
        start = prompt.find(b, pos) if prompt[pos:pos + len(b)] != b else pos
        if start < 0:
            raise SystemExit(f"cannot align token {t['position']} {piece!r}")
        spans.append((start, start + len(b))); pos = start + len(b)
    def tokens_for(sub):
        s = prompt.find(sub.encode("utf-8"))
        if s < 0: raise SystemExit(f"not found: {sub!r}")
        e = s + len(sub.encode("utf-8"))
        return [i for i, (a, b) in enumerate(spans) if a < e and b > s]
    ev = tokens_for(evidence)
    groups = {"evidence sentence": ev}
    for w in words:
        groups[w] = tokens_for(w)
    print("V1 last 8 tokens:", [t["token_piece"] for t in m["tokens"][-8:]])
    print("evidence tokens:", len(ev), f"positions {ev[0]}-{ev[-1]}")
    for meth in ("snapkv", "pyramidkv", "adakv", "headkv"):
        tr = json.load(gzip.open(f"{run}/traces/{meth}/{iid}.json.gz"))
        heads = [h for L in tr["layers"] for h in L["heads"]]
        out = []
        for name, toks in groups.items():
            ts = set(toks)
            frac = [len(ts & set(h["historical_positions"])) / len(ts) for h in heads]
            anyk = sum(1 for h in heads if ts & set(h["historical_positions"]))
            out.append(f"{name}: mean kept {100*sum(frac)/len(frac):.1f}%, heads with any {anyk}/{len(heads)}")
        print(meth, "|", " | ".join(out))

if __name__ == "__main__":
    main()
