#!/usr/bin/env python3
"""How close is a failing answer to FullKV's answer? Log-probability margin at the first differing token.

For each case (a method that answers differently from FullKV), the method generates greedily from its own
unchanged compressed cache, exactly as in the analysed run, with output_scores on. Up to the first token where
its answer leaves FullKV's answer, both share the same prefix, so the scores at that step compare the two
continuations directly:
  margin = log p(method's token) - log p(FullKV's token)   (> 0; small = near-tie)
  rank of FullKV's token among all tokens at that step (1 = top)
The run must reproduce the stored answer token for token (same check as the swap identity condition).

  margin_runner.py --method pyramidkv --model-path M --config CFG --run-dir RUN --cases cases.json --out OUT.jsonl
Cases use the prepare_swap_cases.py format; target positions are ignored. FullKV's tokens come from
RUN/records/reference/FullKV/rep_00/<id>.json.
"""
from __future__ import annotations

import argparse, copy, json, os, sys
from pathlib import Path

WS = Path(os.environ.get("BDSA_WS", Path.cwd())).resolve()
for p in (WS, WS / "experiment_a", WS / "vendor/KVCache-Factory"):
    sys.path.insert(0, str(p))


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--method", "--model-path", "--config", "--run-dir", "--cases", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    import torch, run_pilot as pilot, run_worker as W
    config = json.loads(Path(a.config).read_text())
    run = Path(a.run_dir)
    prep = json.loads((run / "preparation.json").read_text())
    rows = {json.loads(l)["id"]: json.loads(l) for l in (run / "inputs.jsonl").read_text().splitlines() if l.strip()}
    cases = [c for c in json.loads(Path(a.cases).read_text())["cases"] if c["method"] == a.method]
    model, tok, base_gen = pilot.load_model(config, prep, a.method, a.model_path, torch)
    gpu = torch.cuda.get_device_name(0)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        for case in cases:
            row = rows[case["question_id"]]
            ref = json.loads((run / "records/reference/FullKV/rep_00" / f"{row['id']}.json").read_text())["result"]["generated_token_ids"]
            gen = copy.deepcopy(base_gen); gen.max_new_tokens = row["max_new_tokens"]
            gen.output_scores = True; gen.return_dict_in_generate = True
            W.reset_state(model, torch)
            if a.method in pilot.ADAPTIVE_METHODS:
                from pyramidkv.pyramidkv_utils import DynamicCacheSplitHeadFlatten
                cache = DynamicCacheSplitHeadFlatten()
            else:
                from transformers.cache_utils import DynamicCache
                cache = DynamicCache()
            ids = torch.tensor([row["input_ids"]], dtype=torch.long, device="cuda:0")
            rec = {"case_id": case["case_id"], "method": a.method, "question_id": row["id"], "gpu": gpu,
                   "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
            try:
                with torch.inference_mode():
                    o = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=cache, generation_config=gen)
                toks = o.sequences[0, ids.shape[1]:].tolist()
                d = next((i for i, (x, y) in enumerate(zip(toks, ref)) if x != y), min(len(toks), len(ref)))
                rec.update(status="ok", same_as_stored=toks == case["stored_tokens"], first_difference=d,
                           shared_prefix=tok.decode(toks[:d]))
                if d < len(o.scores) and d < len(ref):
                    lp = torch.log_softmax(o.scores[d][0].float(), -1)
                    mt, ft = toks[d], ref[d]
                    rec.update(method_token=tok.decode([mt]), fullkv_token=tok.decode([ft]),
                               margin=float(lp[mt] - lp[ft]), fullkv_token_rank=int((lp > lp[ft]).sum()) + 1,
                               p_method=float(lp[mt].exp()), p_fullkv=float(lp[ft].exp()))
            except Exception as e:
                rec.update(status="error", error=f"{type(e).__name__}: {e}")
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
