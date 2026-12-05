#!/usr/bin/env python3
"""Experiment 5: users per GPU and decode speed for all five KV methods.

Deployed as <workspace>/serve/serve_bench.py beside the Experiment 2 code
(<workspace>/sweep/). The frozen Factory code is unchanged. One overlay replaces
only the one-token decode step of Ada-SnapKV and HeadKV, because the pinned code
asserts batch size 1 there and its output reshape mixes requests when batch > 1.

Method:
  1. Fixed-length prompts: frozen main inputs cut inside the document to exactly
     L tokens (template, question and "Answer:" tail kept). Speed workload only.
  2. Prefill each distinct prompt alone with the method's own Factory prefill.
  3. Build a batch of B requests by copying those caches (requests repeat in a
     fixed order). Join them layer by layer and free the parts at once.
  4. Greedy decode exactly N tokens for the whole batch (EOS ignored).
  5. CUDA-event timing per decode step; tracing off.

    serve_bench.py check --method adakv --model-path M --output-dir D
    serve_bench.py bench --method adakv --length 4096 --model-path M --output-dir D
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
from pathlib import Path
import socket
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sweep"))
import run_pilot as rp  # noqa: E402
import sweep_capacity  # noqa: E402

ADAPTIVE = ("adakv", "headkv")
FRACTIONS = (("2.5", 0.025), ("10", 0.10), ("25", 0.25))
BATCHES = (1, 8, 32, 64, 128, 256, 512, 1024, 2048)
OUTPUTS = (64, 512)
REPEATS, WARMUP_STEPS = 3, 8
MIB = 2 ** 20


# ----------------------------------------------------------------------------- setup

def load(method, model_path):
    config, prep, rows = rp.validate_artifacts(ROOT / "ice/main_config.json")
    config = copy.deepcopy(config)
    config["initial_environment_target"].pop("cuda_compute_capability", None)
    config["diagnostics"]["retained_positions"] = False  # tracing off for timing
    torch, runtime = rp.runtime_preflight(config)
    from sweep_runner import check_kernel_build
    runtime["tiny_api_cuda"] = check_kernel_build(runtime)
    weights = rp.validate_weights(model_path, ROOT / "model_weights_manifest.json", config, prep)
    model, tokenizer, generation = rp.load_model(config, prep, method, model_path, torch)
    if method in ADAPTIVE:
        install_batched_adaptive_decode(torch)
    return config, rows, torch, runtime, weights, model, tokenizer, generation


def capacity_for(config, method, length, fraction, model, torch):
    """Byte-matched capacity, as in Experiment 2 (sweep_capacity.Predictor)."""
    if method == "FullKV":
        return None, length * 256
    rows = sweep_capacity.snap_rows(fraction, length)
    target = 32 * 8 * rows
    if method in ("snapkv", "adakv"):
        capacity = rows
    else:
        predictor = sweep_capacity.Predictor(rp, config)
        capacity, _ = predictor.best(method, length, target)
    config["methods"][method]["max_capacity_prompt"] = capacity
    caps = rp.head_capacity_table(config, model.config, torch) if method == "headkv" else None
    for layer in model.model.layers:
        layer.self_attn.config.max_capacity_prompt = capacity
        if caps is not None:
            layer.self_attn.config.head_capacity = caps
    return capacity, target


def fixed_length_prompts(rows, tokenizer, length):
    """Cut the document part of each frozen input to reach exactly `length` tokens."""
    prompts = []
    for row in rows:
        ids = row["input_ids"]
        if len(ids) < length:
            continue
        prompts.append(splice(ids, tokenizer, length))
    rp.require(prompts, f"No frozen input has {length} tokens or more.")
    return prompts


def splice(ids, tokenizer, length):
    # The prefix ends inside "Read the following text and answer briefly.\n\n"; the suffix starts at the
    # "Now, answer the following question" instruction. Locate them by decoding growing windows.
    text_prefix = "Read the following text and answer briefly."
    text_suffix = "Now, answer the following question"
    start = next(i for i in range(len(ids)) if text_prefix in tokenizer.decode(ids[:i + 1])) + 1
    end = next(j for j in range(len(ids) - 1, 0, -1) if text_suffix in tokenizer.decode(ids[j:]))
    keep = length - start - (len(ids) - end)
    rp.require(0 < keep <= end - start, "Cannot cut this input to the requested length.")
    out = ids[:start] + ids[start:start + keep] + ids[end:]
    rp.require(len(out) == length, "Spliced prompt length differs.")
    return out


# ----------------------------------------------------------------------------- overlay for adaptive decode

def install_batched_adaptive_decode(torch):
    """Replace the one-token decode step of Ada-SnapKV/HeadKV; prefill stays the Factory code."""
    import transformers.models.llama.modeling_llama as ml
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    from flash_attn import flash_attn_varlen_func
    from tiny_api_cuda import update_flatten_view
    original = ml.LlamaFlashAttention2.forward

    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                output_attentions=False, use_cache=False, **kwargs):
        bsz, q_len, _ = hidden_states.size()
        state = getattr(self, "batch_state", None)
        if q_len != 1 or state is None:
            return original(self, hidden_states, attention_mask, position_ids, past_key_value, output_attentions, use_cache, **kwargs)
        d = self.head_dim
        q = self.q_proj(hidden_states).view(bsz, 1, self.num_heads, d).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, 1, self.num_key_value_heads, d).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, 1, self.num_key_value_heads, d).transpose(1, 2)
        cos, sin = self.rotary_emb(v, position_ids)
        q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)
        # Same order as Factory: append with the old head lengths/offsets, then advance the metadata.
        state["k"] = update_flatten_view(state["k"], k.reshape(-1, d), state["head_lens"], state["cu_klen"])
        state["v"] = update_flatten_view(state["v"], v.reshape(-1, d), state["head_lens"], state["cu_klen"])
        state["head_lens"] += 1
        state["cu_klen"] += state["cu_offset"]
        state["max_seqlen_k"] += 1
        heads = bsz * self.num_key_value_heads
        out = flash_attn_varlen_func(q.reshape(heads, self.num_key_value_groups, d), state["k"].view(-1, 1, d),
                                     state["v"].view(-1, 1, d), state["cu_qlen"], state["cu_klen"], 1,
                                     state["max_seqlen_k"], causal=True)
        out = out.reshape(bsz, 1, self.num_heads * d)  # (request, kv head, group) = request-major query heads
        return self.o_proj(out), None, past_key_value

    ml.LlamaFlashAttention2.forward = forward
    ml.LlamaAttention.forward = forward
    ml.LlamaSdpaAttention.forward = forward


# ----------------------------------------------------------------------------- prefill and batch building

def reset(model):
    for layer in model.model.layers:
        layer.self_attn.kv_seq_len = 0
        if hasattr(layer.self_attn, "kv_cluster"):
            del layer.self_attn.kv_cluster
        if hasattr(layer.self_attn, "batch_state"):
            del layer.self_attn.batch_state


def prefill(model, method, ids, torch):
    """One request through the method's own prefill. Returns (per-layer K, V, head_lens), first token, seconds."""
    from transformers.cache_utils import DynamicCache
    reset(model)
    if method in ADAPTIVE:
        from pyramidkv.pyramidkv_utils import DynamicCacheSplitHeadFlatten
        cache = DynamicCacheSplitHeadFlatten()
    else:
        cache = DynamicCache()
    x = torch.tensor([ids], device="cuda:0")
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    with torch.inference_mode():
        hidden = model.model(input_ids=x, past_key_values=cache, use_cache=True)[0][:, -1:]
        logits = model.lm_head(hidden)[0, -1].float()  # last position only
    stop.record()
    torch.cuda.synchronize()
    layers = []
    for index, layer in enumerate(model.model.layers):
        k, v = cache.key_cache[index].to("cpu"), cache.value_cache[index].to("cpu")
        lens = layer.self_attn.kv_cluster.head_lens.to("cpu") if method in ADAPTIVE else None
        layers.append((k, v, lens))
    token = int(logits.argmax())
    del hidden, cache
    return layers, token, logits.cpu(), start.elapsed_time(stop) / 1000


def build_batch(model, method, prefilled, batch, length, torch):
    """Join `batch` requests (cycling over prefilled prompts) layer by layer. Returns a cache object."""
    from transformers.cache_utils import DynamicCache
    order = [i % len(prefilled) for i in range(batch)]
    if method in ADAPTIVE:
        from pyramidkv.pyramidkv_utils import DynamicCacheSplitHeadFlatten
        cache = DynamicCacheSplitHeadFlatten()
    else:
        cache = DynamicCache()
    used = sorted(set(order))
    for index, layer in enumerate(model.model.layers):
        # Copy each distinct prompt's layer to the GPU once, then repeat it on the GPU. Transient: one layer.
        base_k = {i: prefilled[i]["layers"][index][0].to("cuda:0", non_blocking=True) for i in used}
        base_v = {i: prefilled[i]["layers"][index][1].to("cuda:0", non_blocking=True) for i in used}
        k = torch.cat([base_k[i] for i in order], dim=0)
        v = torch.cat([base_v[i] for i in order], dim=0)
        del base_k, base_v
        if method in ADAPTIVE:
            lens = torch.cat([prefilled[i]["layers"][index][2] for i in order]).to("cuda:0", torch.int32)
            heads = lens.numel()
            cu = torch.zeros(heads + 1, dtype=torch.int32, device=lens.device)
            cu[1:] = torch.cumsum(lens, 0)
            layer.self_attn.batch_state = {"k": k, "v": v, "head_lens": lens, "cu_klen": cu,
                                           "cu_offset": torch.arange(heads + 1, dtype=torch.int32, device=lens.device),
                                           "cu_qlen": torch.arange(heads + 1, dtype=torch.int32, device=lens.device),
                                           "max_seqlen_k": int(lens.max())}
            # The cache object only signals "has content" to Factory's model forward. It must not hold k/v:
            # the decode overlay replaces the flat buffers every step, and a reference here would keep the
            # prefill buffers alive (this doubled Ada/HeadKV memory in the first run).
            placeholder = torch.empty(0, device="cuda:0", dtype=k.dtype)
            cache.key_cache.append(placeholder)
            cache.value_cache.append(placeholder)
        else:
            cache.key_cache.append(k)
            cache.value_cache.append(v)
        layer.self_attn.kv_seq_len = length
    cache._seen_tokens = length
    return cache, order


def cache_bytes(model, method, cache):
    total = 0
    for index, layer in enumerate(model.model.layers):
        if method in ADAPTIVE:
            s = layer.self_attn.batch_state
            total += s["k"].numel() * s["k"].element_size() * 2
        else:
            total += cache.key_cache[index].numel() * cache.key_cache[index].element_size() * 2
    return total


def decode(model, method, cache, first_tokens, length, steps, torch, timed=True):
    """Greedy decode `steps` tokens for the whole batch. Returns tokens and per-step milliseconds."""
    batch = len(first_tokens)
    token = torch.tensor(first_tokens, device="cuda:0").view(batch, 1)
    out_tokens, times = [token.view(-1).tolist()], []
    with torch.inference_mode():
        for t in range(steps - 1):
            position = torch.full((batch, 1), length + t, device="cuda:0", dtype=torch.long)
            if timed:
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
            logits = model(input_ids=token, position_ids=position, past_key_values=cache, use_cache=True).logits
            token = logits[:, -1].argmax(-1, keepdim=True)
            if timed:
                b.record()
                torch.cuda.synchronize()
                times.append(a.elapsed_time(b))
            out_tokens.append(token.view(-1).tolist())
    return [list(col) for col in zip(*out_tokens)], times


def first_logits(model, cache, first_tokens, length, torch):
    batch = len(first_tokens)
    token = torch.tensor(first_tokens, device="cuda:0").view(batch, 1)
    position = torch.full((batch, 1), length, device="cuda:0", dtype=torch.long)
    with torch.inference_mode():
        return model(input_ids=token, position_ids=position, past_key_values=cache, use_cache=True).logits[:, -1].float()


def free(model, cache):
    for layer in model.model.layers:
        if hasattr(layer.self_attn, "batch_state"):
            del layer.self_attn.batch_state
    del cache
    gc.collect()


# ----------------------------------------------------------------------------- correctness checks

def check(args):
    """Gate before timing: batched decode keeps each method's output."""
    config, rows, torch, runtime, weights, model, tokenizer, generation = load(args.method, args.model_path)
    report = {"method": args.method, "runtime": runtime, "checks": []}
    # 1. B=1 decode loop equals the Factory generate() path on 10 real main inputs at the 16 MiB setting.
    sample = rows[::10][:10]
    if args.method != "FullKV":
        config["methods"][args.method]["max_capacity_prompt"] = rp.method_capacity(
            rp.validate_artifacts(ROOT / "ice/main_config.json")[0], args.method)
        capacity_for_fixed(config, args.method, model, torch)
    same = []
    for row in sample:
        reset(model)
        result = rp.execute_question(model, tokenizer, generation, row, config, args.method, torch)
        reference = result["generated_token_ids"]
        prefilled = [{"layers": None}]
        layers, token, _, _ = prefill(model, args.method, row["input_ids"], torch)
        prefilled[0]["layers"] = layers
        cache, _ = build_batch(model, args.method, prefilled, 1, len(row["input_ids"]), torch)
        tokens, _ = decode(model, args.method, cache, [token], len(row["input_ids"]), len(reference), torch, timed=False)
        free(model, cache)
        same.append(tokens[0] == reference)
    report["checks"].append({"name": "batch1_loop_equals_factory_generate", "passed": all(same), "identical": sum(same), "of": len(same)})
    # 2/3. Batch of 8 distinct equal-length prompts: cache slices equal; first-step logits and tokens agree with B=1.
    prompts = fixed_length_prompts(rows, tokenizer, 4096)[:8]
    if args.method != "FullKV":
        capacity_for(config, args.method, 4096, 0.10, model, torch)
    prefilled = []
    for ids in prompts:
        layers, token, logits, _ = prefill(model, args.method, ids, torch)
        prefilled.append({"layers": layers, "token": token})
    singles = []
    for i in range(len(prompts)):
        cache, _ = build_batch(model, args.method, [prefilled[i]], 1, 4096, torch)
        singles.append(first_logits(model, cache, [prefilled[i]["token"]], 4096, torch)[0])
        free(model, cache)
    cache, order = build_batch(model, args.method, prefilled, len(prompts), 4096, torch)
    slices_equal = True
    for index, layer in enumerate(model.model.layers):
        if args.method in ADAPTIVE:
            s = layer.self_attn.batch_state
            pieces = torch.split(s["k"], [int(prefilled[i]["layers"][index][0].shape[0]) for i in order])
        else:
            pieces = cache.key_cache[index].split(1, dim=0)
        slices_equal &= all(torch.equal(p.cpu(), prefilled[i]["layers"][index][0]) for p, i in zip(pieces, order))
    batched = first_logits(model, cache, [p["token"] for p in prefilled], 4096, torch)
    free(model, cache)
    diffs = [float((batched[i] - singles[i]).abs().max()) for i in range(len(prompts))]
    tokens_match = [int(batched[i].argmax()) == int(singles[i].argmax()) for i in range(len(prompts))]
    report["checks"].append({"name": "batch8_cache_slices_identical", "passed": bool(slices_equal)})
    report["checks"].append({"name": "batch8_first_step_logits_and_token", "passed": all(tokens_match) and max(diffs) < 0.5,
                             "max_abs_logit_diff": max(diffs), "first_tokens_identical": sum(tokens_match), "of": len(prompts)})
    # Later-token divergence at B=8 (reported, not gated).
    cache, _ = build_batch(model, args.method, prefilled, len(prompts), 4096, torch)
    batched_tokens, _ = decode(model, args.method, cache, [p["token"] for p in prefilled], 4096, 64, torch, timed=False)
    free(model, cache)
    single_tokens = []
    for i in range(len(prompts)):
        cache, _ = build_batch(model, args.method, [prefilled[i]], 1, 4096, torch)
        single_tokens.append(decode(model, args.method, cache, [prefilled[i]["token"]], 4096, 64, torch, timed=False)[0][0])
        free(model, cache)
    report["divergence_64_tokens"] = {"identical_sequences": sum(a == b for a, b in zip(batched_tokens, single_tokens)), "of": len(prompts)}
    report["passed"] = all(c["passed"] for c in report["checks"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rp.write_json(args.output_dir / f"check_{args.method}.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "runtime"}, indent=1), flush=True)
    return 0 if report["passed"] else 2


def capacity_for_fixed(config, method, model, torch):
    capacity = config["methods"][method]["max_capacity_prompt"]
    caps = rp.head_capacity_table(config, model.config, torch) if method == "headkv" else None
    for layer in model.model.layers:
        layer.self_attn.config.max_capacity_prompt = capacity
        if caps is not None:
            layer.self_attn.config.head_capacity = caps


# ----------------------------------------------------------------------------- benchmark

def bench(args):
    config, rows, torch, runtime, weights, model, tokenizer, generation = load(args.method, args.model_path)
    prompts = fixed_length_prompts(rows, tokenizer, args.length)[:args.max_prompts]
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.method}_L{args.length}.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["budget"], r["kind"], r.get("batch"), r.get("new_tokens")))
    total_memory = torch.cuda.get_device_properties(0).total_memory
    budgets = [("full", None)] if args.method == "FullKV" else list(FRACTIONS)
    outputs = [int(x) for x in args.outputs.split(",")]
    with path.open("a") as stream:
        def emit(record):
            record.update(method=args.method, length=args.length, gpu=runtime["gpu_name"], host=socket.gethostname(),
                          slurm_job_id=os.environ.get("SLURM_JOB_ID"), time=rp.utc_now())
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            print(json.dumps(record), flush=True)
        for label, fraction in budgets:
            capacity, target_rows = capacity_for(config, args.method, args.length, fraction, model, torch) if fraction else (None, args.length * 256)
            gc.collect()
            torch.cuda.empty_cache()
            prefilled, ttft = [], []
            for ids in prompts:
                layers, token, _, seconds = prefill(model, args.method, ids, torch)
                prefilled.append({"layers": layers, "token": token})
                ttft.append(seconds)
            reset(model)
            gc.collect()
            torch.cuda.empty_cache()
            per_request = sum(l[0].numel() * l[0].element_size() * 2 for l in prefilled[0]["layers"])
            if (label, "prefill", None, None) not in done:
                emit({"budget": label, "kind": "prefill", "capacity": capacity, "prompts": len(prompts),
                      "ttft_seconds": ttft, "ttft_median_seconds": statistics.median(ttft[1:] or ttft),
                      "prefill_kv_bytes_per_request": per_request, "target_bytes": target_rows * 512})
            weights_bytes = torch.cuda.memory_allocated()  # prefilled caches are in CPU memory
            for new_tokens in outputs:
                grow = new_tokens * 32 * 8 * 512  # bytes per request added during decode
                predicted = int((total_memory - weights_bytes) / (per_request + grow))
                # Largest batch: try the predicted value, then step down by 10% until N steps finish without OOM.
                if (label, "max_users", None, new_tokens) not in done:
                    batch, found = min(predicted, args.max_batch), None
                    while batch >= 1 and found is None:
                        try:
                            cache, _ = build_batch(model, args.method, prefilled, batch, args.length, torch)
                            decode(model, args.method, cache, [prefilled[i % len(prefilled)]["token"] for i in range(batch)],
                                   args.length, new_tokens, torch, timed=False)
                            found = batch
                        except torch.cuda.OutOfMemoryError:
                            pass
                        finally:
                            cache = None
                            free(model, cache)
                            torch.cuda.empty_cache()
                        if found is None:
                            batch = int(batch * 0.9)
                    emit({"budget": label, "kind": "max_users", "new_tokens": new_tokens, "capacity": capacity,
                          "max_users": found, "predicted_users": predicted, "capped_at": args.max_batch,
                          "kv_bytes_per_request_prefill": per_request, "decode_growth_bytes_per_request": grow})
                    done.add((label, "max_users", None, new_tokens))
                    limit = found or 1
                else:
                    limit = next(json.loads(l)["max_users"] for l in path.read_text().splitlines()
                                 if json.loads(l)["kind"] == "max_users" and json.loads(l)["budget"] == label
                                 and json.loads(l)["new_tokens"] == new_tokens)
                sizes = sorted({b for b in BATCHES if b <= limit} | {limit})
                for batch in sizes:
                    if (label, "decode", batch, new_tokens) in done:
                        continue
                    firsts = [prefilled[i % len(prefilled)]["token"] for i in range(batch)]
                    runs, kv = [], None
                    try:
                        for repeat in range(REPEATS + 1):
                            cache, _ = build_batch(model, args.method, prefilled, batch, args.length, torch)
                            torch.cuda.synchronize()
                            torch.cuda.reset_peak_memory_stats()
                            kv = cache_bytes(model, args.method, cache)
                            steps = WARMUP_STEPS if repeat == 0 else new_tokens
                            a = time.perf_counter()
                            _, times = decode(model, args.method, cache, firsts, args.length, steps, torch)
                            wall = time.perf_counter() - a
                            peak = torch.cuda.max_memory_allocated()
                            free(model, cache)
                            cache = None
                            if repeat:
                                runs.append({"wall_seconds": wall, "step_ms_median": statistics.median(times),
                                             "step_ms_p90": sorted(times)[int(0.9 * len(times)) - 1],
                                             "tokens_per_second": batch * (steps - 1) / (sum(times) / 1000),
                                             "peak_allocated_bytes": peak})
                    except torch.cuda.OutOfMemoryError:
                        runs.append({"oom": True})
                        free(model, None)
                        torch.cuda.empty_cache()
                    emit({"budget": label, "kind": "decode", "batch": batch, "new_tokens": new_tokens, "capacity": capacity,
                          "kv_bytes_at_start": kv if runs and "oom" not in runs[-1] else None, "repeats": runs,
                          "step_ms_median": statistics.median(r["step_ms_median"] for r in runs if "oom" not in r) if all("oom" not in r for r in runs) else None,
                          "tokens_per_second_median": statistics.median(r["tokens_per_second"] for r in runs if "oom" not in r) if all("oom" not in r for r in runs) else None})
            del prefilled
            gc.collect()
            torch.cuda.empty_cache()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "bench"):
        p = sub.add_parser(name)
        p.add_argument("--method", required=True, choices=("FullKV", "snapkv", "pyramidkv", "adakv", "headkv"))
        p.add_argument("--model-path", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, required=True)
    b = sub.choices["bench"]
    b.add_argument("--length", type=int, required=True)
    b.add_argument("--outputs", default=",".join(map(str, OUTPUTS)))
    b.add_argument("--max-batch", type=int, default=2048)
    b.add_argument("--max-prompts", type=int, default=16)
    args = parser.parse_args(argv)
    return check(args) if args.command == "check" else bench(args)


if __name__ == "__main__":
    raise SystemExit(main())
