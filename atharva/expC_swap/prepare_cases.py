#!/usr/bin/env python3
"""C1: build evidence-swap cases at 4 MiB from HUMAN evidence (Qasper, HotpotQA).

Usage: python3 -I prepare_cases.py <expB 4mib run dir> <4mib scored.csv> <hotpot_val.parquet> <out cases.json>

A case = (method, input) where the 4 MiB answer scores below FullKV (Experiment A, same input).
Evidence: Qasper = the annotator's `evidence` paragraphs (from difficulty_labels.json);
HotpotQA = the supporting-fact sentences, looked up in the original dataset context. LongBench's
HotpotQA passages are longer Wikipedia text, not the original paragraphs, so a sentence is mapped
to the LongBench passage with the same title ("Passage N:\n<title>\n"), sentence with the highest
word Jaccard to the human sentence; kept only if Jaccard >= 0.3 (recorded per case).
Evidence text is located in the formatted prompt; target positions = every token that overlaps
it. Token byte spans are rebuilt from byte-level BPE pieces (same method as case_retention.py).
Evidence that cannot be found verbatim is reported, not guessed. Rules fixed before any swap run.
"""
import csv, gzip, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WINDOW = 8


def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def spans_for(m):
    prompt = m["formatted_prompt"].encode("utf-8")
    dec, spans, pos = byte_decoder(), [], 0
    for t in m["tokens"]:
        p = t["token_piece"]
        b = p.encode("utf-8") if (t["kind"] == "special" or p.startswith("<|")) else bytes(dec[ch] for ch in p)
        s = pos if prompt[pos:pos + len(b)] == b else prompt.find(b, pos)
        if s < 0:
            raise SystemExit(f"cannot align token {t['position']} {p!r}")
        spans.append((s, s + len(b))); pos = s + len(b)
    return prompt, spans


def locate(prompt, spans, text):
    """Token positions overlapping `text`; tries exact, then whitespace-collapsed first 120 chars."""
    for cand in (text.strip(), re.sub(r"\s+", " ", text.strip())[:120]):
        if len(cand) < 12:
            continue
        s = prompt.find(cand.encode("utf-8"))
        if s >= 0:
            e = s + len(cand.encode("utf-8")) if cand == text.strip() else s + len(text.strip().encode("utf-8"))
            return [i for i, (a, b) in enumerate(spans) if a < e and b > s]
    return None


def words(t):
    return set(re.findall(r"\w+", t.lower()))


def hotpot_map(context, title, sentence):
    m = re.search(r"Passage \d+:\n" + re.escape(title) + r"\n(.*?)(?=\nPassage \d+:\n|\Z)", context, re.S)
    if not m:
        return None, 0.0
    sents = [x for x in re.split(r"(?<=[.!?])\s+|\n+", m.group(1)) if len(x) >= 12]
    w = words(sentence)
    best = max(sents, key=lambda x: len(w & words(x)) / max(1, len(w | words(x))), default=None)
    j = len(w & words(best)) / max(1, len(w | words(best))) if best else 0.0
    return (best, round(j, 3)) if j >= 0.3 else (None, round(j, 3))


def main(run_dir, scored, hotpot_parquet, out):
    import pyarrow.parquet as pq
    run_dir = Path(run_dir)
    labels = json.loads((REPO / "atharva/analysis/difficulty_labels.json").read_text())["labels"]
    full = {r["id"]: float(r["score_0_100"]) for r in csv.DictReader(open(REPO / "experiment_a/data/scored_outputs.csv")) if r["method"] == "FullKV"}
    rows = {json.loads(l)["id"]: json.loads(l) for l in (run_dir / "inputs.jsonl").read_text().splitlines() if l.strip()}
    hp = pq.read_table(hotpot_parquet, columns=["question", "context"]).to_pylist()
    hp_by_q = {re.sub(r"\s+", " ", r["question"]).strip().lower(): r for r in hp}
    evidence, report = {}, {}
    for i, lab in labels.items():
        if lab["task"] not in ("qasper", "hotpotqa"):
            continue
        m = json.load(gzip.open(run_dir / "input_maps" / f"{i}.json.gz"))
        prompt, spans = spans_for(m)
        texts = []
        if lab["task"] == "qasper":
            texts = [t for t in (lab.get("evidence") or {}).get("evidence", []) if not t.startswith("FLOAT SELECTED")]
        else:
            q = re.sub(r"\s+", " ", rows[i].get("input", "")).strip().lower()
            h = hp_by_q[q]
            ctx = dict(zip(h["context"]["title"], h["context"]["sentences"]))
            sf = lab["evidence"]["supporting_facts"]
            texts, jac = [], []
            for t, k in zip(sf["title"], sf["sent_id"]):
                if t in ctx and k < len(ctx[t]):
                    got, j = hotpot_map(rows[i]["context"], t, ctx[t][k]); jac.append(j)
                    texts.append(got if got else ctx[t][k])
        pos, missing = set(), []
        history = len(m["tokens"]) - WINDOW
        for t in texts:
            got = locate(prompt, spans, t)
            if got is None:
                missing.append(t[:80])
            else:
                pos.update(p for p in got if p < history)
        evidence[i] = sorted(pos)
        report[i] = {"jaccard": jac if lab["task"] == "hotpotqa" else None, "task": lab["task"], "evidence_texts": len(texts), "not_found": missing, "target_tokens": len(pos)}
    cases = []
    for r in csv.DictReader(open(scored)):
        i = r["id"]
        if i in evidence and evidence[i] and float(r["score_0_100"]) < full[i]:
            rec = json.loads((run_dir / "records/reference" / r["method"] / "rep_00" / f"{i}.json").read_text())["result"]
            cases.append({"case_id": f"{r['method']}__{i}", "method": r["method"], "question_id": i, "task": r["task"],
                          "score_4mib": float(r["score_0_100"]), "score_fullkv": full[i],
                          "stored_tokens": rec["generated_token_ids"], "target_positions": evidence[i]})
    Path(out).write_text(json.dumps({"rule": "4 MiB score < FullKV score; human evidence; positions < input_len - 8",
                                     "evidence_report": report, "cases": cases}, indent=1) + "\n")
    by = {}
    for c in cases:
        by[(c["task"], c["method"])] = by.get((c["task"], c["method"]), 0) + 1
    print(json.dumps({"cases": len(cases), "by": {f"{a}|{b}": n for (a, b), n in sorted(by.items())},
                      "no_evidence": [k for k, v in report.items() if not v["target_tokens"]],
                      "not_found": {k: len(v["not_found"]) for k, v in report.items() if v["not_found"]}}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
