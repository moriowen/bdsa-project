#!/usr/bin/env python3
"""Retention analysis for the selected examples (reads existing traces; no inference).

Usage (Experiment F, one benchmark at a time):
  python3 -I analyze_retention.py <examples_config.json> <input_maps dir> <trace root> <out dir>

<trace root> holds <method>/<question id>.json.gz (Experiment A worker layout, run expF_examples_20261202).
Same metrics as the MultiFieldQA analysis. For tasks without a question (MultiNews, LCC) the
question metrics are omitted.

Writes into <out dir>:
  traces/<label>_<method>.json.gz   compact trace: retained prompt positions per layer/KV head + capacity
  traces/retention_metrics.json     evidence/distractor retention, per layer and per head, score ranks
  figures/<label>_overview.png      retained positions (layer x context position) + evidence retention per layer
  figures/<label>_evidence_tokens.png  share of the 256 layer-heads keeping each evidence token
  figures/summary_evidence_retention.png

Evidence and distractor strings come from examples_config.json. A string must occur in the
context exactly once (assertion). Token spans are rebuilt from the saved byte-level BPE pieces.
To extend to another dataset: write a config for it and point the trace root at that run.
"""
import gzip, json, statistics, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
METHODS = ("snapkv", "pyramidkv", "adakv", "headkv")
NAMES = {"FullKV": "FullKV", "snapkv": "SnapKV", "pyramidkv": "PyramidKV", "adakv": "Ada-SnapKV", "headkv": "HeadKV-R2"}
COLORS = {"snapkv": "#2a6fdb", "pyramidkv": "#e07a1f", "adakv": "#1a9e77", "headkv": "#8e5bd6"}


def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def spans_for(m):
    """Byte span of every prompt token in the UTF-8 formatted prompt (same method as atharva/expC_swap)."""
    prompt = m["formatted_prompt"].encode("utf-8")
    dec, spans, pos = byte_decoder(), [], 0
    for t in m["tokens"]:
        p = t["token_piece"]
        b = p.encode("utf-8") if (t.get("kind") == "special" or t["token_id"] >= 128000) else bytes(dec[ch] for ch in p)
        s = pos if prompt[pos:pos + len(b)] == b else prompt.find(b, pos)
        if s < 0 and t.get("kind") == "special" and t["position"] == 0:
            spans.append((0, 0)); continue  # BOS added by the tokenizer, not in the text (LCC has no chat template)
        if s < 0:
            raise SystemExit(f"cannot align token {t['position']} {p!r}")
        spans.append((s, s + len(b))); pos = s + len(b)
    return prompt, spans


def locate(prompt, spans, text):
    b = text.encode("utf-8")
    s = prompt.find(b)
    assert s >= 0, f"string not found: {text[:60]!r}"
    assert prompt.find(b, s + 1) < 0, f"string occurs more than once: {text[:60]!r}"
    e = s + len(b)
    return [i for i, (a, z) in enumerate(spans) if a < e and z > s]


def load_trace(root, method, qid):
    t = json.load(gzip.open(Path(root) / method / f"{qid}.json.gz"))
    heads, caps, ranks = [], [], []
    for L in t["layers"]:
        hl, cl, rl = [], [], []
        for h in L["heads"]:
            hl.append(set(h["historical_positions"]) | set(h["recent_positions"]))
            cl.append(len(h["historical_positions"]))
            rl.append(np.asarray(h["candidate_scores"], dtype=np.float64))
        heads.append(hl); caps.append(cl); ranks.append(rl)
    return t, heads, caps, ranks


def span_metrics(pos, heads, scores):
    if not pos:
        return None
    flat = [h for L in heads for h in L]
    n = len(flat)
    hold = [sum(p in h for p in pos) for h in flat]
    per_tok = [sum(p in h for h in flat) / n for p in pos]
    best_rank = []
    for L in scores:
        for sc in L:
            cand = [p for p in pos if p < len(sc)]
            if cand:
                best = max(sc[p] for p in cand)
                best_rank.append(int((sc > best).sum()) + 1)
    return {
        "tokens": len(pos),
        "heads_holding_any": round(sum(x > 0 for x in hold) / n, 4),
        "heads_holding_half_or_more": round(sum(x >= len(pos) / 2 for x in hold) / n, 4),
        "heads_holding_all": round(sum(x == len(pos) for x in hold) / n, 4),
        "mean_token_share": round(statistics.mean(per_tok), 4),
        "per_token_share": [round(x, 4) for x in per_tok],
        "per_layer_heads_holding_any": [sum(any(p in h for p in pos) for h in L) for L in heads],
        "per_layer_per_head_tokens_held": [[sum(p in h for p in pos) for h in L] for L in heads],
        "median_best_score_rank": statistics.median(best_rank) if best_rank else None,
    }


def region_shares(heads, nb, tail0, n_tok):
    """Share of all retained non-window prompt slots (summed over 256 heads) that fall in each region."""
    tot = nbh = tail = sink = 0
    for L in heads:
        for h in L:
            for p in h:
                if p >= n_tok - 8:
                    continue
                tot += 1; nbh += p in nb; tail += p >= tail0; sink += p < 16
    return {"evidence_neighbourhood": round(nbh / tot, 4), "prompt_tail_5pct": round(tail / tot, 4), "sink_first_16": round(sink / tot, 4)}


def main(cfg_path, maps, trace_root, out):
    MAPS = Path(maps)
    out = Path(out); (out / "traces").mkdir(parents=True, exist_ok=True); (out / "figures").mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(cfg_path).read_text())
    allm = {"run": cfg["run"], "units": {
        "heads_holding_any": "share of the 256 (layer, KV head) pairs that keep at least one token of the span",
        "mean_token_share": "mean over span tokens of the share of the 256 pairs that keep the token",
        "median_best_score_rank": "per head: rank (1 = highest) of the best-scored span token among all candidate positions by that head's selection score; median over 256 heads. Compare with the head's historical capacity.",
        "per_layer_heads_holding_any": "for each of 32 layers: number of its 8 KV heads keeping at least one span token"}, "examples": {}}
    summary_rows = []
    for ex in cfg["examples"]:
        m = json.load(gzip.open(MAPS / f"{ex['id']}.json.gz"))
        prompt, spans = spans_for(m)
        n_tok = len(spans)
        ctx_s = m["formatted_source_spans"][0]
        ev = [locate(prompt, spans, s) for s in ex["evidence"]]
        ds = [locate(prompt, spans, s) for s in ex["distractors"]]
        window = prompt[spans[n_tok - 8][0]:].decode("utf-8", "replace")
        # question = the copy in the instruction tail (last occurrence), excluding the final '?' that is in the window
        qpos = []
        if m["question"].strip():
            qb = m["question"].strip().rstrip("?").encode("utf-8"); qs = prompt.rfind(qb); assert qs > 0
            qpos = [i for i, (a, z) in enumerate(spans) if a < qs + len(qb) and z > qs and i < n_tok - 8]
        keys = []
        for kind, idx, text in ex.get("key_terms", []):
            base = (ev if kind == "evidence" else ds)[idx]
            s0, e0 = spans[base[0]][0], spans[base[-1]][1]
            ks = prompt.find(text.encode("utf-8"), s0); assert s0 <= ks < e0, text
            ke = ks + len(text.encode("utf-8"))
            keys.append((kind, text, [i for i, (a, z) in enumerate(spans) if a < ke and z > ks]))
        tail0 = int(n_tok * 0.95)
        nb = sorted({p for P in ev for p in range(max(0, P[0] - 128), min(n_tok, P[-1] + 129))})
        info_regions = {"evidence_neighbourhood_tokens": "evidence span +-128 tokens", "prompt_tail": f"positions {tail0}..{n_tok - 9} (last 5% before the window)", "sink": "positions 0..15"}
        info = {"label": ex["label"], "id": ex["id"], "input_tokens": n_tok, "observation_window_text": window,
                "question_token_range": [qpos[0], qpos[-1]] if qpos else None, "regions": info_regions,
                "evidence_token_ranges": [[p[0], p[-1]] for p in ev],
                "evidence_relative_position": [round(p[0] / n_tok, 3) for p in ev],
                "distractor_token_ranges": [[p[0], p[-1]] for p in ds],
                "distractor_relative_position": [round(p[0] / n_tok, 3) for p in ds], "methods": {}}
        retained = {}
        for meth in METHODS:
            t, heads, caps, scores = load_trace(trace_root, meth, ex["id"])
            assert t["input_token_count"] == n_tok
            retained[meth] = heads
            info["methods"][meth] = {
                "historical_slots_total": int(sum(map(sum, caps))),
                "per_layer_historical_slots": [int(sum(c)) for c in caps],
                "per_head_capacity_min_median_max": [int(min(min(c) for c in caps)), statistics.median([x for c in caps for x in c]), int(max(max(c) for c in caps))],
                "evidence": [span_metrics(p, heads, scores) for p in ev],
                "distractors": [span_metrics(p, heads, scores) for p in ds],
                "question": span_metrics(qpos, heads, scores),
                "key_terms": [{"in": k, "text": tx, **span_metrics(p, heads, scores)} for k, tx, p in keys],
                "slot_share_by_region": region_shares(heads, set(nb), tail0, n_tok),
            }
            compact = {"id": ex["id"], "method": meth, "input_tokens": n_tok, "note": "retained prompt positions (historical + recent window) per layer and KV head, from the original trace",
                       "layers": [[sorted(h) for h in L] for L in heads], "historical_capacity": caps}
            with gzip.open(out / "traces" / f"{ex['label']}_{meth}.json.gz", "wt") as f:
                json.dump(compact, f)
            summary_rows.append((ex["label"], meth, info["methods"][meth]["evidence"][0]["heads_holding_any"], ex["labels"][meth]))
        allm["examples"][ex["label"]] = info
        plot_overview(ex, info, retained, n_tok, ctx_s, out, cfg["dataset"])
        plot_tokens(ex, info, retained, prompt, spans, ev, out)
    (out / "traces" / "retention_metrics.json").write_text(json.dumps(allm, indent=1, ensure_ascii=False) + "\n")
    plot_summary(cfg, allm, out)
    for lab, e in allm["examples"].items():
        print(lab, e["input_tokens"], e["evidence_relative_position"], {k: (v["evidence"][0]["heads_holding_any"], v["evidence"][0]["mean_token_share"], v["evidence"][0]["median_best_score_rank"]) for k, v in e["methods"].items()})


def plot_overview(ex, info, retained, n_tok, ctx_s, out, dataset):
    bins = 120
    edges = np.linspace(0, n_tok, bins + 1)
    fig, axes = plt.subplots(5, 1, figsize=(12, 12), gridspec_kw={"height_ratios": [1, 1, 1, 1, 1.1]})
    for ax, meth in zip(axes, METHODS):
        grid = np.zeros((32, bins))
        for li, L in enumerate(retained[meth]):
            for h in L:
                idx = np.unique(np.searchsorted(edges, sorted(h), side="right") - 1)
                idx = idx[(idx >= 0) & (idx < bins)]
                grid[li, idx] += 1
        ax.imshow(grid, aspect="auto", cmap="Greys", vmin=0, vmax=8, extent=[0, n_tok, 31.5, -0.5], interpolation="nearest")
        for a, b in info["evidence_token_ranges"]:
            ax.axvspan(a, b + 1, color="#1a9e77", alpha=0.35, lw=0)
            ax.axvline((a + b) / 2, color="#1a9e77", lw=1.2)
        for a, b in info["distractor_token_ranges"]:
            ax.axvline((a + b) / 2, color="#d1495b", lw=1.0, ls="--")
        ok = ex["labels"][meth]
        ax.set_title(f"{NAMES[meth]} — answer {ok}", loc="left", fontsize=10)
        ax.set_ylabel("layer"); ax.set_yticks([0, 8, 16, 24, 31])
    axes[3].set_xlabel("prompt token position (grey = number of the layer's 8 KV heads keeping a token in the bin; green = evidence, red dashed = distractor)", fontsize=8)
    ax = axes[4]
    for meth in METHODS:
        ax.plot(range(32), info["methods"][meth]["evidence"][0]["per_layer_heads_holding_any"], marker="o", ms=3, color=COLORS[meth],
                label=f"{NAMES[meth]} ({ex['labels'][meth]})")
    ax.set_xlabel("layer"); ax.set_ylabel("heads keeping\nany evidence token"); ax.set_ylim(-0.3, 8.3); ax.set_xlim(-0.5, 31.5)
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32), frameon=False)
    fig.suptitle(f"{ex['label']} ({ex['difficulty']}, {dataset}): retained prompt positions at 16 MiB, {n_tok} input tokens", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "figures" / f"{ex['label']}_overview.png", dpi=130); plt.close(fig)


def plot_tokens(ex, info, retained, prompt, spans, ev, out):
    pos = ev[0]
    lo, hi = max(0, pos[0] - 6), min(len(spans), pos[-1] + 7)
    rng = list(range(lo, hi))
    labels = [prompt[spans[i][0]:spans[i][1]].decode("utf-8", "replace").replace("\n", "\\n") for i in rng]
    fig, axes = plt.subplots(4, 1, figsize=(max(8, 0.32 * len(rng) + 2), 8), sharex=True)
    for ax, meth in zip(axes, METHODS):
        flat = [h for L in retained[meth] for h in L]
        share = [sum(p in h for h in flat) / len(flat) for p in rng]
        cols = ["#1a9e77" if p in pos else "#b0b0b0" for p in rng]
        ax.bar(range(len(rng)), share, color=cols)
        ax.set_ylim(0, 1); ax.set_ylabel("share of\n256 heads", fontsize=8)
        ax.set_title(f"{NAMES[meth]} — answer {ex['labels'][meth]}", loc="left", fontsize=9)
    axes[-1].set_xticks(range(len(rng))); axes[-1].set_xticklabels(labels, rotation=90, fontsize=7)
    fig.suptitle(f"{ex['label']}: per-token retention around the main evidence (green = evidence tokens)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "figures" / f"{ex['label']}_evidence_tokens.png", dpi=130); plt.close(fig)


def plot_summary(cfg, allm, out):
    labs = [e["label"] for e in cfg["examples"]]
    mat = np.array([[allm["examples"][l]["methods"][m]["evidence"][0]["heads_holding_any"] for m in METHODS] for l in labs])
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(mat, cmap="Greens", vmin=0, vmax=1, aspect="auto")
    for i, l in enumerate(labs):
        ex = next(e for e in cfg["examples"] if e["label"] == l)
        for j, m in enumerate(METHODS):
            mark = "✓" if ex["labels"][m] == "correct" else "✗"
            ax.text(j, i, f"{mat[i, j]:.2f} {mark}", ha="center", va="center", fontsize=9, color="black" if mat[i, j] < 0.6 else "white")
    ax.set_xticks(range(4)); ax.set_xticklabels([NAMES[m] for m in METHODS])
    ax.set_yticks(range(len(labs))); ax.set_yticklabels([f"{l} ({next(e for e in cfg['examples'] if e['label']==l)['difficulty']})" for l in labs])
    ax.set_title("Share of 256 layer-heads keeping ≥1 token of the main evidence\n(✓ correct answer, ✗ not correct)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "figures" / "summary_evidence_retention.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:])
