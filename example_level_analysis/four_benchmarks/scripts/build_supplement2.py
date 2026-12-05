#!/usr/bin/env python3
"""Build G7.Supplement2.Benchmarks.html from the Experiment F artifacts (no inference).

Usage: python3 build_supplement2.py [--debug]
Reads, per benchmark directory (hotpotqa, qasper, multinews, lcc):
  examples_config.json          selection, labels, evidence, key terms
  scored_candidates.json        every answer of the run with its official score (score_expF.py)
  traces/retention_metrics.json retention per evidence / key term / layer / head (analyze_retention.py)
  swap/<run>_<method>.jsonl     evidence-swap outputs; swap/swap_labels.json the manual labels of each condition
Prose (question summaries, bullets, conclusions) comes from supplement2_text.py.
Every answer, score and retention number in the tables is read from the files above.
"""
import html, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT.parents[0] / "final_report" / "G7.Supplement2.Benchmarks.html"
sys.path.insert(0, str(HERE))
import supplement2_text as T
sys.path.insert(0, str(ROOT.parents[1] / "workspace" / "experiment_a"))
from analyze import official_evaluation_text  # the scorer's own first-line extraction for LCC

M = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")
NAMES = {"FullKV": "FullKV", "snapkv": "SnapKV", "pyramidkv": "PyramidKV", "adakv": "Ada-SnapKV", "headkv": "HeadKV-R2"}
SCORE = {"hotpotqa": "F1", "qasper": "F1", "multi_news": "ROUGE-L", "lcc": "Edit sim."}
DIFF = {"easy": "Easy", "medium": "Medium", "hard": "Hard"}
e = html.escape


def union_heads(ms, focus):
    """Heads (of 256) that keep >= 1 token of any key term whose text is in focus; with early/mid/late counts."""
    sel = [k for k in ms["key_terms"] if k["in"] == "evidence" and (not focus or k["text"] in focus)]
    if not sel:
        sel = [ms["evidence"][0]]
    held = [[any(k["per_layer_per_head_tokens_held"][l][h] > 0 for k in sel) for h in range(8)] for l in range(32)]
    per_layer = [sum(r) for r in held]
    return sum(per_layer), sum(per_layer[0:10]), sum(per_layer[10:22]), sum(per_layer[22:32])


def swap_rows(bdir, label, ds):
    out = {}
    for f in (bdir / "swap").glob("*.jsonl"):
        for r in map(json.loads, f.read_text().splitlines()):
            if r["case_id"].startswith(f"{ds}_{label}__") and r.get("status") == "ok":
                out.setdefault(r["method"], {})[r["condition"]] = r
    return out


def swap_answer(ds, pred):
    if ds == "lcc":
        line = official_evaluation_text("lcc", pred)
        return f"<code>{e(line.split(chr(10))[0] if line else '')}</code>"
    if ds == "multi_news":
        return ""
    return e(pred.strip())


def rows_cell(r):
    """Inserted vs missing (head, evidence token) rows of the evidence swap, and heads where it ran out of rows."""
    ins, miss, ex = r["inserted_rows"], r["missing_evidence_slots"], r["heads_all_evictable_rows_replaced"]
    return f"{ins:,} / {miss:,} ({ex})"


def swap_table(bdir, ds, label, sw):
    """One row per failing method: the evidence-swap answer and label, and how many of the 5 random swaps are correct."""
    labels = json.loads((bdir / "swap" / "swap_labels.json").read_text())["labels"]
    show = ds != "multi_news"
    s = ['<table class="ans"><tr><th style="width:10%">Method</th>' + (f'<th>Answer after the evidence swap</th>' if show else '') +
         '<th style="width:13%">Evidence swap</th><th style="width:16%">Random swaps correct</th>'
         '<th style="width:19%">Evidence rows inserted / missing (heads with every evictable row replaced)</th></tr>']
    for m in M[1:]:
        if m not in sw:
            continue
        lab = labels[f"{ds}_{label}__{m}"]
        assert sw[m]["identity"]["same_as_stored"], (ds, label, m)
        ev = lab["evidence"]
        k = sum(lab[f"random_{i}"] == "correct" for i in range(1, 6))
        s.append(f'<tr><td>{NAMES[m]}</td>' + (f'<td>{swap_answer(ds, sw[m]["evidence"]["prediction"])}</td>' if show else '') +
                 f'<td class="{"ok" if ev == "correct" else "bad"}">{ev.capitalize()}</td><td>{k} of 5</td>'
                 f'<td>{rows_cell(sw[m]["evidence"])}</td></tr>')
    s.append("</table>")
    return "\n".join(s)


def answer_cell(ds, ent, m):
    r = ent["methods"][m]
    if ds == "lcc":
        line = r["scored_text"].strip("\n").split("\n")[0]
        return f"<code>{e(line)}</code>"
    p = r["prediction"].strip()
    if ds == "multi_news":
        cut = T.MN_CUT
        p = p.replace("**", "")
        return e(p[:cut].rsplit(" ", 1)[0] + " …") if len(p) > cut else e(p)
    return e(p)


def example_html(bench, ds, cfg, ex, cands, met, bdir, debug):
    t = T.EXAMPLES[ds][ex["label"]]
    ent = cands[ex["id"]]
    mt = met[ex["label"]]
    n_ok = sum(ex["labels"][m] == "correct" for m in M[1:])
    fails = [NAMES[m] for m in M[1:] if ex["labels"][m] != "correct"]
    head = f'{ex["label"]} · {DIFF[ex["difficulty"]]} ({n_ok} of 4 correct' + (f'; {", ".join(fails)} fail' if fails and n_ok else "") + \
           f') · #{ex["evaluation_order"]} · {mt["input_tokens"]:,} tokens · ID {ex["id"].split("__")[1][:8]}…'
    s = [f'<div class="ex1"><div class="exhead">{e(head)}</div>', f'<p>{t["intro"]}</p>']
    col = t.get("col", "Key words kept")
    s.append(f'<table class="ans"><tr><th style="width:10%">Method</th><th>{T.ANSWER_HEAD[ds]}</th><th class="n" style="width:7%">{SCORE[ds]}</th><th style="width:8%">Label</th><th style="width:15%">{e(col)}</th></tr>')
    for m in M:
        lab = ex["labels"][m]
        cls = "ok" if lab == "correct" else "bad"
        if m == "FullKV":
            kept = "full cache"
        else:
            tot, a, b, c = union_heads(mt["methods"][m], t.get("focus"))
            kept = f"{round(100 * tot / 256)}% ({a} / {b} / {c})"
            if debug:
                print(f"   {ex['label']} {m:9s} kept={kept} label={lab}")
        s.append(f'<tr><td>{NAMES[m]}</td><td>{answer_cell(ds, ent, m)}</td><td class="n">{ent["methods"][m]["score"]:.0f}</td>'
                 f'<td class="{cls}">{lab.capitalize()}</td><td>{kept}</td></tr>')
    s.append("</table></div>")
    s.append(f'<p class="why"><b>{t.get("why_title", "Why" if n_ok == 4 else "Why the failing methods fail")}</b></p><ul class="why">')
    s += [f"<li>{b}</li>" for b in t["bullets"]]
    s.append("</ul>")
    sw = swap_rows(bdir, ex["label"], ds)
    if sw and t.get("swap"):
        s.append(swap_table(bdir, ds, ex["label"], sw))
        s.append(f'<p class="small"><b>Evidence-swap test.</b> {t["swap"]}</p>')
    if t.get("figure"):
        s.append(f'<figure><img src="../four_benchmarks/{bench}/figures/{ex["label"]}_{t["figure"]}.png" style="width:{t.get("fig_w", "70%")}"></figure>')
    return "\n".join(s)


def benchmark_html(bench, debug):
    bdir = ROOT / bench
    cfg = json.loads((bdir / "examples_config.json").read_text())
    ds = cfg["dataset"]
    cands = {x["id"]: x for x in json.loads((bdir / "scored_candidates.json").read_text())["inputs"]}
    met = json.loads((bdir / "traces/retention_metrics.json").read_text())["examples"]
    B = dict(T.BENCH[ds], num=3 + T.ORDER.index(bench))  # numbering follows ORDER
    s = [f'<h2>{B["num"]}. {B["title"]}</h2>', B["intro"]]
    for ex in cfg["examples"]:
        if debug:
            print(ds, ex["label"])
        s.append(example_html(bench, ds, cfg, ex, cands, met, bdir, debug))
    s.append(f'<h3>{B["num"]}.{B["concl_num"]} Conclusion for {B["short"]}</h3>')
    s.append(B["conclusion"])
    return "\n".join(s)


SHORT = {"hotpotqa": "HotpotQA", "hotpotqa4": "HotpotQA (4 MiB)", "qasper": "Qasper", "multinews": "MultiNews", "lcc": "LCC"}


def label_sets():
    """(name, key, [(difficulty, {method: label})]) for MultiFieldQA and each benchmark, from the label files."""
    mf = json.loads((ROOT.parent / "multifieldqa" / "selected_examples.json").read_text())["examples"]
    out = [("MultiFieldQA (main report)", "MultiFieldQA", [(x["difficulty"], {m: v["correctness"] for m, v in x["answers"].items()}) for x in mf])]
    for b in T.ORDER:
        ex = json.loads((ROOT / b / "examples_config.json").read_text())["examples"]
        out.append((SHORT[b], b, [(x["difficulty"], x["labels"]) for x in ex]))
    return out


def table71():
    s = ['<table>', '<tr><th>Benchmark (correct of the examples shown)</th>' + "".join(f'<th class="n">{NAMES[m]}</th>' for m in M[1:]) + '<th>Typical failure</th></tr>']
    tot = {m: 0 for m in M[1:]}; n_mh = 0
    for name, key, rows in label_sets():
        n = len(rows)
        cells = "".join(f'<td class="n">{sum(r[m] == "correct" for _, r in rows)} of {n}</td>' for m in M[1:])
        s.append(f'<tr><td>{name}</td>{cells}<td>{T.TYPICAL[key]}</td></tr>')
        for d, r in rows:
            if d != "easy":
                n_mh += 1
                for m in M[1:]:
                    tot[m] += r[m] == "correct"
    s.append(f'<tr><td><b>Medium and hard only ({n_mh} examples)</b></td>' + "".join(f'<td class="n"><b>{tot[m]}</b></td>' for m in M[1:]) + '<td></td></tr>')
    s.append('</table>')
    return "\n".join(s)


def table74():
    s = ['<table>', '<tr><th>Benchmark</th><th class="n">Failing pairs tested</th><th class="n">Repaired by the evidence swap</th>'
         '<th class="n">Evidence rescues (repaired, at most 1 of 5 random swaps)</th><th class="n">Random runs that repair the answer</th></tr>']
    T4 = [0, 0, 0, 0, 0]
    for b in T.ORDER:
        f = ROOT / b / "swap" / "swap_labels.json"
        if not f.exists():
            continue
        L = json.loads(f.read_text())["labels"].values()
        n = len(L); ev = sum(v["evidence"] == "correct" for v in L)
        rk = [sum(v[f"random_{i}"] == "correct" for i in range(1, 6)) for v in L]
        resc = sum(v["evidence"] == "correct" and k <= 1 for v, k in zip(L, rk))
        row = [n, ev, resc, sum(rk), 5 * n]
        T4 = [a + c for a, c in zip(T4, row)]
        s.append(f'<tr><td>{SHORT[b]}</td><td class="n">{n}</td><td class="n">{ev}</td><td class="n">{resc}</td><td class="n">{row[3]} of {row[4]}</td></tr>')
    s.append(f'<tr><td><b>All</b></td><td class="n"><b>{T4[0]}</b></td><td class="n"><b>{T4[1]}</b></td><td class="n"><b>{T4[2]}</b></td><td class="n"><b>{T4[3]} of {T4[4]}</b></td></tr>')
    s.append('</table>')
    return "\n".join(s)


def main(debug=False):
    css = (ROOT.parents[0] / "final_report" / "G7.Supplement1.CoverKV.html").read_text()
    css = css[css.index("<style>"):css.index("</style>") + 8]
    parts = [f"<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<title>G7.Supplement2.Benchmarks</title>\n{css}\n</head>\n<body>",
             "<style>.ex1{break-inside:avoid}</style>", T.COVER, T.LITERATURE, T.SETUP]
    for bench in T.ORDER:
        if (ROOT / bench / "traces/retention_metrics.json").exists():
            parts.append(benchmark_html(bench, debug))
    parts += [T.FINAL.replace("{TABLE71}", table71()).replace("{TABLE74}", table74()), T.LIMITS, "</body>\n</html>\n"]
    OUT.write_text("\n".join(parts))
    print("wrote", OUT)


if __name__ == "__main__":
    main("--debug" in sys.argv)
