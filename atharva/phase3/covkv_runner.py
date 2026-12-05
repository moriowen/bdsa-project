#!/usr/bin/env python3
"""Phase III: coverage-gated delete-or-demote on top of Factory SnapKV (simulated 2-bit).

Settings fixed before any run (D0, 2026-11-29):
  budget      Experiment A SnapKV, 16 MiB: 128 slots per KV head incl. 8-token window
  tau         0.90  layer coverage threshold
  F           0.50  share of the selectable slots kept at 16 bits in demote mode
  2-bit       KIVI-style: keys per channel (over the demoted tokens of one head),
              values per token; asymmetric min/max; scale and zero stored as FP16
  bytes/head  demote: (8 + k16) * 512 + n2 * 68 + 512  <=  128 * 512
Coverage of a KV head = share of the window's attention to the prefix (group-mean,
before pooling) that falls on the k_full tokens SnapKV would keep. Layer coverage =
mean over its 8 KV heads. One decision per layer keeps the cache rectangular.

Modes: delete (= SnapKV; must reproduce Experiment A's SnapKV tokens), demote (always),
gated (ours). Demoted values are quantized then dequantized to BF16: quality is measured
at matched equivalent bytes; real 2-bit kernel speed is NOT measured.

Usage (inside a Slurm GPU job, from the staged workspace/):
  python covkv_runner.py --model-path M --run-dir runs/expA_ref --out out.jsonl --modes delete,demote,gated
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

WS = Path(os.environ.get("BDSA_WS", Path.cwd())).resolve()
sys.path.insert(0, str(WS)); sys.path.insert(0, str(WS / "experiment_a")); sys.path.insert(0, str(WS / "vendor/KVCache-Factory"))

TAU, F_FULL, SLOT_BYTES = 0.90, 0.50, 2 * 128 * 2
STATE = {"mode": "delete", "log": []}


def fake_quant(x, dim):
    """2-bit asymmetric quantize/dequantize along `dim`; scale/zero rounded to FP16."""
    import torch
    mn = x.amin(dim=dim, keepdim=True).to(torch.float16).to(torch.float32)
    mx = x.amax(dim=dim, keepdim=True).to(torch.float16).to(torch.float32)
    scale = ((mx - mn) / 3).clamp_min(1e-8).to(torch.float16).to(torch.float32)
    q = torch.round((x.float() - mn) / scale).clamp(0, 3)
    return (q * scale + mn).to(x.dtype)


def covkv_update(self, key_states, query_states, value_states, groups):
    import torch, torch.nn.functional as Fn
    from pyramidkv import pyramidkv_utils as U
    q_len = query_states.shape[-2]
    cap, win = self.max_capacity_prompt, self.window_size
    if q_len < cap:
        return key_states, value_states
    head_dim = query_states.shape[-1]
    key_rep = U.repeat_kv(key_states, groups)
    w = torch.matmul(query_states[..., -win:, :], key_rep.transpose(2, 3)) / math.sqrt(head_dim)
    mask = torch.full((win, win), torch.finfo(w.dtype).min, device=w.device)
    c = torch.arange(win, device=w.device)
    mask.masked_fill_(c < (c + 1).view(win, 1), 0)
    w[:, :, -win:, -win:] += mask[None, None]
    w = Fn.softmax(w, dim=-1, dtype=torch.float32).to(query_states.dtype)
    s = U._reduce_group_scores(w[:, :, -win:, :-win].sum(dim=-2), groups, self.gqa_score_agg)
    pooled = (Fn.max_pool1d if self.pooling == "maxpool" else Fn.avg_pool1d)(s, kernel_size=self.kernel_size, padding=self.kernel_size // 2, stride=1)
    k_full = cap - win
    order = pooled.topk(min(pooled.shape[-1], k_full + 4096), dim=-1).indices
    top = order[..., :k_full]
    mass = s.float()
    coverage = (mass.gather(-1, top).sum(-1) / mass.sum(-1).clamp_min(1e-12)).mean().item()
    mode = STATE["mode"]
    demote = mode == "demote" or (mode == "gated" and coverage < TAU)
    k16 = round(F_FULL * k_full) if demote else k_full
    n2 = max(0, ((k_full - k16) * SLOT_BYTES - SLOT_BYTES) // 68) if demote else 0
    n2 = min(n2, order.shape[-1] - k16)
    STATE["log"].append({"coverage": round(coverage, 4), "demote": demote, "k16": k16, "n2": int(n2)})
    def take(idx):
        i = idx.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        return key_states[:, :, :-win, :].gather(2, i), value_states[:, :, :-win, :].gather(2, i)
    k_hi, v_hi = take(order[..., :k16])
    parts_k, parts_v = [k_hi], [v_hi]
    if n2 > 0:
        k_lo, v_lo = take(order[..., k16:k16 + n2])
        parts_k.append(fake_quant(k_lo, dim=-2))  # keys: per channel over tokens
        parts_v.append(fake_quant(v_lo, dim=-1))  # values: per token
    parts_k.append(key_states[:, :, -win:, :]); parts_v.append(value_states[:, :, -win:, :])
    return torch.cat(parts_k, dim=2), torch.cat(parts_v, dim=2)


def equivalent_bytes(log, heads=8):
    total = 0
    for e in log:
        win = 8
        total += heads * ((win + e["k16"]) * SLOT_BYTES + (e["n2"] * 68 + 512 if e["n2"] else 0))
    return total


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True); p.add_argument("--run-dir", required=True)
    p.add_argument("--config", default=str(WS / "experiment_a/config.json"))
    p.add_argument("--out", required=True); p.add_argument("--modes", default="delete,demote,gated")
    p.add_argument("--ids")
    a = p.parse_args(argv)
    import torch, run_pilot as pilot, run_worker as W
    from transformers.cache_utils import DynamicCache
    from pyramidkv import pyramidkv_utils as U
    config = json.loads(Path(a.config).read_text())
    prep = json.loads((Path(a.run_dir) / "preparation.json").read_text())
    rows = [json.loads(l) for l in (Path(a.run_dir) / "inputs.jsonl").read_text().splitlines() if l.strip()]
    if a.ids:
        keep = set(a.ids.split(",")); rows = [r for r in rows if r["id"] in keep]
    model, tok, base_gen = pilot.load_model(config, prep, "snapkv", a.model_path, torch)
    U.SnapKVCluster._update_kv_kv_head = covkv_update
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["mode"], r["id"]) for r in map(json.loads, out.read_text().splitlines()) if r.get("status") == "ok"}
    gpu = torch.cuda.get_device_name(0)
    with out.open("a") as f:
        for mode in a.modes.split(","):
            for row in rows:
                if (mode, row["id"]) in done:
                    continue
                STATE.update(mode=mode, log=[])
                W.reset_state(model, torch)
                gen = __import__("copy").deepcopy(base_gen); gen.max_new_tokens = row["max_new_tokens"]
                ids = torch.tensor([row["input_ids"]], dtype=torch.long, device="cuda:0")
                rec = {"mode": mode, "id": row["id"], "task": row["task"], "length_group": row["length_group"], "gpu": gpu,
                       "tau": TAU, "f_full": F_FULL, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
                try:
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    with torch.inference_mode():
                        o = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), past_key_values=DynamicCache(), generation_config=gen)
                    torch.cuda.synchronize(); dt = time.perf_counter() - t0
                    g = o.sequences[0].tolist()[len(row["input_ids"]):]
                    log = STATE["log"][:32]
                    rec.update(status="ok", seconds=round(dt, 4), generated_token_ids=g, generated_token_count=len(g),
                               prediction=tok.decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                               layers_demoted=sum(e["demote"] for e in log), coverage_mean=round(sum(e["coverage"] for e in log) / max(1, len(log)), 4),
                               coverage_min=min((e["coverage"] for e in log), default=None),
                               equivalent_prefill_bytes=equivalent_bytes(log), prefill_layers_logged=len(log))
                except Exception as e:  # recorded, not hidden
                    rec.update(status="error", error=f"{type(e).__name__}: {e}")
                f.write(json.dumps(rec) + "\n"); f.flush()
                print(json.dumps({k: rec.get(k) for k in ("mode", "id", "status", "layers_demoted", "coverage_mean", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
