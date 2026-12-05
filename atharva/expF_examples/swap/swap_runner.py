#!/usr/bin/env python3
"""Experiment F evidence swap at 16 MiB on the selected examples (port of atharva/expC_swap/swap_runner.py).

Per case (method, example the method answered incorrectly), 7 conditions:
  identity   unchanged prefill; must reproduce the stored Experiment F trace-run answer
  evidence   per layer and KV head, each evidence position the method did not keep replaces one
             of the lowest-scoring kept non-evidence rows (never positions 0-3, never the window)
  random_k   k = 1..5: the same number of rows, filled with random non-kept, non-evidence positions
Cache size, layout and compute path are unchanged. Only the docstring and the field name
same_as_stored (was same_as_stored) differ from the Experiment C runner.

  swap_runner.py --method snapkv --model-path M --config CFG --run-dir RUN --cases cases.json --out OUT.jsonl
                 [--random-seeds 5] [--first-seed 1]

Follow-up options (defaults reproduce the runs in the report):
  --random-seeds N --first-seed S   random conditions random_S .. random_{S+N-1}; identity and evidence are
                                    always included, and conditions already in OUT are skipped, so more
                                    controls can be appended to an existing output file.
  case "layers": [lo, hi]           optional field of a case: swap only in layers lo..hi (inclusive), for
                                    single-layer-group cases made by make_variant_cases.py.
"""
from __future__ import annotations

import argparse, copy, json, os, random, sys
from pathlib import Path

WS = Path(os.environ.get("BDSA_WS", Path.cwd())).resolve()
for p in (WS, WS / "experiment_a", WS / "vendor/KVCache-Factory"):
    sys.path.insert(0, str(p))

RANDOM_SEEDS = 5
PROTECTED = 4
STATE = {"mode": "identity", "evidence": set(), "seed": 0, "layer": 0, "log": [], "layers": None}


def kept_positions(rows, full, history):
    import torch
    positions = torch.empty(rows.shape[0], dtype=torch.long, device=rows.device)
    for start in range(0, rows.shape[0], 64):
        chunk = rows[start:start + 64]
        equal = (chunk[:, None, :] == full[None, :history, :]).all(-1)
        if not bool(equal.any(-1).all()):
            raise RuntimeError("A kept row matches no prompt position.")
        positions[start:start + 64] = equal.float().argmax(-1)
    return positions.tolist()


def swap_head(seg_k, seg_v, full_k, full_v, window, layer, head):
    history = full_k.shape[0] - window
    kept_rows = seg_k.shape[0] - window
    if kept_rows <= 0 or history <= kept_rows:
        STATE["log"].append([layer, head, 0, 0, 0, 0]); return
    positions = kept_positions(seg_k[:kept_rows], full_k, history)
    kept, evidence = set(positions), STATE["evidence"]
    missing = sorted(p for p in evidence if p < history and p not in kept)
    evict = [i for i in range(kept_rows - 1, -1, -1) if positions[i] not in evidence and positions[i] >= PROTECTED][:len(missing)]
    if STATE["mode"] == "evidence":
        insert = missing[:len(evict)]
    else:
        pool = [p for p in range(PROTECTED, history) if p not in kept and p not in evidence]
        rng = random.Random(STATE["seed"] * 100003 + layer * 101 + head)
        insert = rng.sample(pool, min(len(evict), len(pool)))
        evict = evict[:len(insert)]
    if insert:
        import torch
        rows = torch.tensor(evict, device=seg_k.device); src = torch.tensor(insert, device=seg_k.device)
        seg_k[rows] = full_k[src]; seg_v[rows] = full_v[src]
    evictable = sum(1 for q in positions if q not in evidence and q >= PROTECTED)
    STATE["log"].append([layer, head, len(missing), len(insert), sum(p in kept for p in evidence if p < history),
                         int(bool(insert) and len(insert) >= evictable)])


def install(method):
    from pyramidkv import pyramidkv_utils as pu
    cls = {"snapkv": pu.SnapKVCluster, "pyramidkv": pu.PyramidKVCluster, "adakv": pu.AdaKVCluster, "headkv": pu.HeadKVCluster}[method]
    adaptive = method in ("adakv", "headkv")
    original = cls.update_kv

    def update_kv(self, key_states, query_states, value_states, *args, **kwargs):
        k_c, v_c = original(self, key_states, query_states, value_states, *args, **kwargs)
        layer = STATE["layer"]; STATE["layer"] += 1
        if STATE["mode"] == "identity" or (STATE["layers"] and not STATE["layers"][0] <= layer <= STATE["layers"][1]):
            return k_c, v_c
        window, heads = self.window_size, key_states.shape[1]
        if adaptive:
            start = 0
            for head, n in enumerate(self.head_lens.tolist()):
                swap_head(k_c[start:start + n], v_c[start:start + n], key_states[0, head], value_states[0, head], window, layer, head)
                start += n
        else:
            for head in range(heads):
                swap_head(k_c[0, head], v_c[0, head], key_states[0, head], value_states[0, head], window, layer, head)
        return k_c, v_c

    cls.update_kv = update_kv


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--method", "--model-path", "--config", "--run-dir", "--cases", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--random-seeds", type=int, default=RANDOM_SEEDS)
    ap.add_argument("--first-seed", type=int, default=1)
    a = ap.parse_args(argv)
    import torch, run_pilot as pilot, run_worker as W
    config = json.loads(Path(a.config).read_text())
    prep = json.loads((Path(a.run_dir) / "preparation.json").read_text())
    rows = {json.loads(l)["id"]: json.loads(l) for l in (Path(a.run_dir) / "inputs.jsonl").read_text().splitlines() if l.strip()}
    cases = [c for c in json.loads(Path(a.cases).read_text())["cases"] if c["method"] == a.method]
    model, tok, base_gen = pilot.load_model(config, prep, a.method, a.model_path, torch)
    install(a.method)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    scratch = out.parent / "scratch_run"; scratch.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["case_id"], r["condition"]) for r in map(json.loads, out.read_text().splitlines()) if r.get("status") == "ok"}
    conditions = [("identity", 0), ("evidence", 0)] + [(f"random_{k}", k) for k in range(a.first_seed, a.first_seed + a.random_seeds)]
    gpu = torch.cuda.get_device_name(0)
    with out.open("a") as f:
        for case in cases:
            row = rows[case["question_id"]]
            for name, seed in conditions:
                if (case["case_id"], name) in done:
                    continue
                mode = "identity" if name == "identity" else ("evidence" if name == "evidence" else "random")
                STATE.update(mode=mode, evidence=set(case["target_positions"]), seed=seed, layer=0, log=[], layers=case.get("layers"))
                cfg = W.row_config(config, row)
                gen = copy.deepcopy(base_gen); gen.max_new_tokens = row["max_new_tokens"]
                W.reset_state(model, torch)
                rec = {"case_id": case["case_id"], "method": a.method, "question_id": case["question_id"], "task": case["task"],
                       "condition": name, "seed": seed, "gpu": gpu, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
                try:
                    res = W.execute_observed(model, tok, gen, row, cfg, a.method, torch, scratch, "reference")
                    toks, log = res["generated_token_ids"], STATE["log"]
                    rec.update(status="ok", prediction=res["prediction"], generated_token_ids=toks,
                               same_as_stored=toks == case["stored_tokens"],
                               prefill_logical_bytes=res["kv"]["prefill"]["logical_bytes"], budget_check=res["budget_check"],
                               layers_seen=STATE["layer"], missing_evidence_slots=sum(x[2] for x in log),
                               inserted_rows=sum(x[3] for x in log), evidence_slots_already_kept=sum(x[4] for x in log),
                               heads_all_evictable_rows_replaced=sum(x[5] for x in log), evidence_tokens=len(case["target_positions"]))
                except Exception as e:
                    rec.update(status="error", error=f"{type(e).__name__}: {e}")
                f.write(json.dumps(rec) + "\n"); f.flush()
                print(json.dumps({k: rec.get(k) for k in ("case_id", "condition", "status", "same_as_stored", "inserted_rows")}
                                 | {"pred": (rec.get("prediction") or rec.get("error", ""))[:80]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
