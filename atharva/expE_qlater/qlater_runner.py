#!/usr/bin/env python3
"""E1 (N3): the question arrives after prefill. 30 QA inputs (MultiFieldQA, HotpotQA, Qasper), 16 MiB.

Each Experiment A prompt is split at its last "Question:" (split file from make_splits.py).
  qlater  prefill = prompt up to the split (compressed once, the window holds no question);
          then the question + chat suffix are fed one token at a time into the compressed cache;
          then greedy decoding. This is the reuse case: compress a document once, ask later.
The normal condition (question inside the prefill window) is Experiment A itself; it is not re-run.
FullKV is run too, as the control for the chunked feeding. Same stepping code as Exp 10.

  qlater_runner.py --method snapkv --model-path M --run-dir runs/expA_ref --splits splits.json --out OUT.jsonl
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

WS = Path(os.environ.get("BDSA_WS", Path.cwd())).resolve()
for p in (WS, WS / "experiment_a", WS / "vendor/KVCache-Factory"):
    sys.path.insert(0, str(p))


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--method", "--model-path", "--run-dir", "--splits", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--config", default=str(WS / "experiment_a/config.json"))
    a = ap.parse_args(argv)
    import torch, run_pilot as pilot, run_worker as W
    config = json.loads(Path(a.config).read_text())
    prep = json.loads((Path(a.run_dir) / "preparation.json").read_text())
    rows = {json.loads(l)["id"]: json.loads(l) for l in (Path(a.run_dir) / "inputs.jsonl").read_text().splitlines() if l.strip()}
    splits = json.loads(Path(a.splits).read_text())["splits"]
    model, tok, gen = pilot.load_model(config, prep, a.method, a.model_path, torch)
    eos = set(config["generation"]["eos_token_id"])
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {r["id"] for r in map(json.loads, out.read_text().splitlines()) if r.get("status") == "ok"}
    device, gpu = "cuda:0", torch.cuda.get_device_name(0)
    from transformers.cache_utils import DynamicCache
    with out.open("a") as f:
        for i, s in splits.items():
            if i in done:
                continue
            row = rows[i]; ids = row["input_ids"]; cut = s["split_token"]
            rec = {"id": i, "task": row["task"], "method": a.method, "condition": "qlater", "split_token": cut,
                   "input_tokens": len(ids), "gpu": gpu, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
            W.reset_state(model, torch)
            if a.method in pilot.ADAPTIVE_METHODS:
                from pyramidkv.pyramidkv_utils import DynamicCacheSplitHeadFlatten
                cache = DynamicCacheSplitHeadFlatten()
            else:
                cache = DynamicCache()
            try:
                t0 = time.perf_counter()
                with torch.inference_mode():
                    pre = torch.tensor([ids[:cut]], device=device)
                    o = model(input_ids=pre, attention_mask=torch.ones_like(pre), past_key_values=cache, use_cache=True, return_dict=True)
                    prefill_bytes = pilot.measure_cache(cache, model.model.layers)["logical_bytes"]

                    def step(token, position):
                        r = model(input_ids=torch.tensor([[token]], device=device),
                                  attention_mask=torch.ones((1, position + 1), dtype=torch.long, device=device),
                                  position_ids=torch.tensor([[position]], device=device),
                                  cache_position=torch.tensor([position], device=device),
                                  past_key_values=cache, use_cache=True, return_dict=True)
                        return r.logits[0, -1].float()
                    logits = o.logits[0, -1].float()
                    for pos in range(cut, len(ids)):
                        logits = step(ids[pos], pos)
                    g, pos = [], len(ids)
                    while True:
                        if not g:
                            logits[list(eos)] = float("-inf")
                        t = int(logits.argmax()); g.append(t)
                        if t in eos or len(g) >= row["max_new_tokens"]:
                            break
                        logits = step(t, pos); pos += 1
                torch.cuda.synchronize()
                rec.update(status="ok", seconds=round(time.perf_counter() - t0, 3), generated_token_ids=g,
                           prediction=tok.decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                           prefill_logical_bytes=prefill_bytes)
            except Exception as e:
                rec.update(status="error", error=f"{type(e).__name__}: {e}")
            del cache
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(json.dumps({k: rec.get(k) for k in ("id", "method", "status", "prefill_logical_bytes")} | {"pred": (rec.get("prediction") or rec.get("error", ""))[:80]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
