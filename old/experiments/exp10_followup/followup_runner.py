#!/usr/bin/env python3
"""Experiment 10 (follow-up questions): one method per subprocess, all instances, budget 2.5%.

Deployed as <workspace>/followup/followup_runner.py. Uses the frozen runner (run_pilot.py) and the
pinned Factory code without editing them. Tracing is off.

For each instance and method:
  new / same chain  Turn 1 runs through generate() as in Experiment 3: one prefill, compressed once.
                    Each later turn is fed into the same cache one token at a time (as decode), at its
                    absolute position, then answered with greedy decoding. The Factory code compresses only
                    the first forward, so later turns reuse the rows chosen for the turn-1 question.
                    One token at a time avoids a multi-token chunk, whose causal mask the pinned code
                    slices from the start of a mask built for the uncompressed length.
  fresh             For new-chain turns 2-4: the exact same token history (including the method's own
                    earlier answers), prefilled at once and compressed with the same capacity. The only
                    difference from "new" is when compression ran. For FullKV it is a numerical check.

    followup_runner.py task --model-path M --output-dir D [--methods FullKV,snapkv] [--limit N]
    followup_runner.py worker --method snapkv --model-path M --output-dir D [--limit N]
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sweep"))
import run_pilot as rp  # noqa: E402
from sweep_runner import check_kernel_build, predicted_rows, set_capacity, BYTES_PER_ROW  # noqa: E402

METHOD_ORDER = ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv")
LEVEL = "2.5"
EOT = 128009
INPUTS = HERE / os.environ.get("FOLLOWUP_INPUTS", "inputs")


def load_rows(limit=None):
    manifest = rp.load_json(INPUTS / "manifest.json")
    path = INPUTS / manifest["file"]
    rp.require(rp.file_sha256(path) == manifest["sha256"], "Follow-up input file changed.")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        rp.require(rp.token_hash(row["input_ids"]) == row["input_token_ids_sha256"], "Input hash mismatch.")
    return rows[:limit] if limit else rows


def done_ids(path):
    ids = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "ok":
                    ids.add(r["id"])
    return ids


def reset_layers(model):
    for layer in model.model.layers:
        layer.self_attn.kv_seq_len = 0
        if hasattr(layer.self_attn, "kv_cluster"):
            del layer.self_attn.kv_cluster


def run_chain(model, tokenizer, generation, row, suffixes, config, method, torch, capacity_rows):
    """Turn 1 through generate(), later turns appended to the same cache. Returns the turns and,
    for each later turn, the exact token history at the moment its answer started."""
    from transformers.cache_utils import DynamicCache
    reset_layers(model)
    eos = set(config["generation"]["eos_token_id"])
    observer = rp.CacheObserver(row["input_token_count"])
    hook = model.register_forward_hook(observer, with_kwargs=True)
    if method in rp.ADAPTIVE_METHODS:
        from pyramidkv.pyramidkv_utils import DynamicCacheSplitHeadFlatten
        cache = DynamicCacheSplitHeadFlatten()
    else:
        cache = DynamicCache()
    device = "cuda:0"
    try:
        inputs = torch.tensor([row["input_ids"]], dtype=torch.long, device=device)
        with torch.inference_mode():
            output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), past_key_values=cache,
                                    generation_config=generation)
        rp.require(output.past_key_values is cache, "Generation replaced the cache.")
        observer.final = rp.measure_cache(cache, model.model.layers)  # as execute_question does
        history = output.sequences[0].tolist()
        rp.require(history[:len(row["input_ids"])] == row["input_ids"], "Turn-1 prefix differs.")
        first = history[len(row["input_ids"]):]
        rp.check_observations(observer, config, method, len(row["input_ids"]), model.config, len(first), capacity_rows)
        prefill_bytes = observer.prefill["logical_bytes"]
    finally:
        hook.remove()
    turns = [{"turn": 1, "generated_token_ids": first}]
    snapshots = []
    fed = len(history) - 1  # generate() does not run a forward on its last sampled token
    with torch.inference_mode():
        def step(token, position):
            out = model(input_ids=torch.tensor([[token]], device=device),
                        attention_mask=torch.ones((1, position + 1), dtype=torch.long, device=device),
                        position_ids=torch.tensor([[position]], device=device),
                        cache_position=torch.tensor([position], device=device),
                        past_key_values=cache, use_cache=True, return_dict=True)
            return out.logits[0, -1].float()
        for index, suffix in enumerate(suffixes, start=2):
            if history[-1] != EOT:
                history.append(EOT)
            history.extend(suffix)
            snapshots.append(list(history))
            logits = None
            while fed < len(history):
                logits = step(history[fed], fed)
                fed += 1
            generated = []
            while True:
                if not generated:  # min_new_tokens=1, as in generate()
                    logits[list(eos)] = float("-inf")
                token = int(logits.argmax())
                generated.append(token)
                history.append(token)
                if token in eos or len(generated) >= generation.max_new_tokens:
                    break
                logits = step(token, fed)
                fed += 1
            turns.append({"turn": index, "generated_token_ids": generated})
    final_bytes = rp.measure_cache(cache, model.model.layers)["logical_bytes"]
    for t in turns:
        ids = t["generated_token_ids"]
        t.update(prediction=tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                 termination_reason="eos" if ids and ids[-1] in eos else "length_limit")
    del cache
    return turns, snapshots, {"prefill_bytes": prefill_bytes, "final_cache_bytes": final_bytes,
                              "final_position": fed, "history_length": len(history)}


def worker(args):
    config, prep, _ = rp.validate_artifacts(ROOT / "ice/main_config.json")
    config = copy.deepcopy(config)
    config["initial_environment_target"].pop("cuda_compute_capability", None)
    config["diagnostics"]["retained_positions"] = False
    rows = load_rows(args.limit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"{args.method}.jsonl"
    done = done_ids(path)
    todo = [row for row in rows if row["id"] not in done]
    if not todo:
        return 0
    torch, runtime = rp.runtime_preflight(config)
    runtime["tiny_api_cuda"] = check_kernel_build(runtime)
    weights = rp.validate_weights(args.model_path, ROOT / "model_weights_manifest.json", config, prep)
    rp.write_json(args.output_dir / f"{args.method}.meta.{os.environ.get('SLURM_JOB_ID', 'local')}.json",
                  {"method": args.method, "host": socket.gethostname(), "runtime": runtime, "weights": weights,
                   "followup_runner_sha256": rp.file_sha256(Path(__file__)),
                   "inputs_manifest_sha256": rp.file_sha256(INPUTS / "manifest.json"), "started_at": rp.utc_now()})
    model, tokenizer, generation = rp.load_model(config, prep, args.method, args.model_path, torch)
    common = config["compression_common"]
    failures = 0

    def set_budget(length, capacity, head_rows):
        if args.method == "FullKV":
            return
        expected = predicted_rows(config, args.method, length, model.config, head_rows)
        tolerance = 0.005
        if args.method == "adakv":
            s = config["methods"]["adakv"]
            heads, layers = model.config.num_key_value_heads, model.config.num_hidden_layers
            base = capacity - s["window_size"]
            expected = round(layers * heads * (base * (1 - s["floor_ratio"]) + int(base * s["floor_ratio"]) + s["window_size"]))
            tolerance = (layers * heads / 2) / expected + 1e-9
        common["prefill_kv_target_bytes"] = expected * BYTES_PER_ROW
        common["prefill_kv_relative_tolerance"] = tolerance
        return expected * BYTES_PER_ROW

    with path.open("a", encoding="utf-8") as stream:
        for row in todo:
            generation.max_new_tokens = row["max_new_tokens"]
            config["generation"]["max_new_tokens"] = row["max_new_tokens"]
            record = {"schema_version": 1, "experiment": "exp10_followup", "method": args.method, "id": row["id"],
                      "level": LEVEL, "input_token_count": row["input_token_count"],
                      "input_token_ids_sha256": row["input_token_ids_sha256"], "status": "error", "error": None,
                      "gpu_name": runtime["gpu_name"], "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
            capacity, head_rows = None, None
            if args.method != "FullKV":
                capacity = row["levels"][LEVEL]["methods"][args.method]["capacity"]
                head_rows = set_capacity(model, config, args.method, capacity, torch)
                record.update(capacity=capacity, target_bytes=row["levels"][LEVEL]["target_bytes"])
            start = time.perf_counter()
            try:
                chains = {}
                for name in ("new", "same"):
                    record.setdefault("predicted_prefill_bytes", set_budget(row["input_token_count"], capacity, head_rows))
                    turns, snapshots, kv = run_chain(model, tokenizer, generation, row, row["suffix_ids"][name],
                                                     config, args.method, torch, head_rows)
                    chains[name] = {"turns": turns, "kv": kv}
                    if name == "new":
                        new_snapshots = snapshots
                fresh = []
                for turn, ids in enumerate(new_snapshots, start=2):
                    set_budget(len(ids), capacity, head_rows)
                    result = rp.execute_question(model, tokenizer, generation,
                                                 {"input_ids": ids, "input_token_count": len(ids)}, config, args.method, torch)
                    fresh.append({"turn": turn, "input_token_count": len(ids), "input_token_ids_sha256": rp.token_hash(ids),
                                  "measured_prefill_bytes": result["kv"]["prefill"]["logical_bytes"],
                                  **{k: result[k] for k in ("prediction", "generated_token_ids", "termination_reason")}})
                chains["fresh"] = {"turns": fresh}
                record.update(chains=chains, status="ok", elapsed_seconds=round(time.perf_counter() - start, 2))
                failures = 0
            except Exception as error:
                failures += 1
                record["error"] = {"type": type(error).__name__, "message": str(error)[:2000]}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            brief = {n: [t["prediction"][:12] for t in c["turns"]] for n, c in record.get("chains", {}).items()}
            print(json.dumps({"m": args.method, "id": row["id"], "status": record["status"], "error": record["error"],
                              "pred": brief}), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            if failures >= 3:
                return 2
    final = done_ids(path)
    return 0 if all(row["id"] in final for row in rows) else 2


def task(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    status = {"host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "started_at": rp.utc_now(), "methods": {}}
    status_path = args.output_dir / f"task_status.{os.environ.get('SLURM_JOB_ID', 'local')}.json"
    sys.path.insert(0, str(ROOT / "ice"))
    from verify_cuda import verify_cuda_kernels
    status["cuda_kernel_checks"] = verify_cuda_kernels()
    rp.write_json(status_path, status)
    code = 0
    for method in args.methods.split(","):
        start = time.time()
        cmd = [sys.executable, str(Path(__file__)), "worker", "--method", method,
               "--model-path", str(args.model_path), "--output-dir", str(args.output_dir)]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        result = subprocess.run(cmd)
        status["methods"][method] = {"returncode": result.returncode, "seconds": round(time.time() - start, 1)}
        rp.write_json(status_path, status)
        code = code or result.returncode
    status.update(status="ok" if code == 0 else "error", finished_at=rp.utc_now())
    rp.write_json(status_path, status)
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("task", "worker"):
        p = sub.add_parser(name)
        p.add_argument("--model-path", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, required=True)
        p.add_argument("--limit", type=int, default=None)
    sub.choices["task"].add_argument("--methods", default=",".join(METHOD_ORDER))
    sub.choices["worker"].add_argument("--method", required=True, choices=METHOD_ORDER)
    args = parser.parse_args(argv)
    return task(args) if args.command == "task" else worker(args)


if __name__ == "__main__":
    raise SystemExit(main())
