#!/usr/bin/env python3
"""Experiment 4: evidence swap at the completed 16 MiB settings (oracle-guided diagnostic).

Deployed as <workspace>/swap/swap_runner.py. For each candidate case of one method:

  identity   Factory prefill unchanged; must reproduce the stored 16 MiB answer.
  evidence   in every layer and KV head, each target-evidence position the method did not keep
             replaces one of the lowest-scoring kept rows that is not evidence.
  random_k   same evicted rows, filled with random positions that were not kept and are not evidence.

The cache keeps its capacity, layout and computation path. The swap happens inside the
method's own update_kv, right after Factory selects rows. Factory sorts each head's kept rows
by descending score and appends the 8-row recent window, so the lowest-scoring rows are the
last ones before the window. Keys are post-RoPE prefill keys of the same forward pass.

    swap_runner.py --method snapkv --model-path M --output-dir D
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import random
import socket
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sweep"))
import run_pilot as rp  # noqa: E402

RANDOM_SEEDS = 5
PROTECTED = 4  # input positions 0-3 are never evicted
STATE = {"mode": "identity", "evidence": set(), "seed": 0, "layer": 0, "log": []}


def kept_positions(rows, full, history):
    """Input position of each kept row, by exact row equality with the pre-selection keys."""
    import torch
    positions = torch.empty(rows.shape[0], dtype=torch.long, device=rows.device)
    for start in range(0, rows.shape[0], 64):
        chunk = rows[start:start + 64]
        equal = (chunk[:, None, :] == full[None, :history, :]).all(-1)
        rp.require(bool(equal.any(-1).all()), "A kept row matches no prompt position.")
        positions[start:start + 64] = equal.float().argmax(-1)
    return positions.tolist()


def swap_head(seg_k, seg_v, full_k, full_v, window, layer, head):
    length = full_k.shape[0]
    history = length - window
    kept_rows = seg_k.shape[0] - window
    if kept_rows <= 0 or history <= kept_rows:
        STATE["log"].append([layer, head, 0, 0, 0, 0])
        return
    positions = kept_positions(seg_k[:kept_rows], full_k, history)
    kept = set(positions)
    evidence = STATE["evidence"]
    missing = sorted(p for p in evidence if p < history and p not in kept)
    # Evict the lowest-scoring kept rows that are not evidence (rows are in descending score order).
    # Never evict the first PROTECTED input positions (<|begin_of_text|> and the chat header): models
    # use them as attention sinks, and removing them broke generation in small heads (first run).
    evict = [i for i in range(kept_rows - 1, -1, -1)
             if positions[i] not in evidence and positions[i] >= PROTECTED][:len(missing)]
    if STATE["mode"] == "evidence":
        insert = missing[:len(evict)]
    else:
        pool = [p for p in range(PROTECTED, history) if p not in kept and p not in evidence]
        rng = random.Random(STATE["seed"] * 100003 + layer * 101 + head)
        insert = rng.sample(pool, min(len(evict), len(pool)))
        evict = evict[:len(insert)]
    if insert:
        import torch
        rows = torch.tensor(evict, device=seg_k.device)
        source = torch.tensor(insert, device=seg_k.device)
        seg_k[rows] = full_k[source]
        seg_v[rows] = full_v[source]
    evictable = sum(1 for q in positions if q not in evidence and q >= PROTECTED)
    STATE["log"].append([layer, head, len(missing), len(insert), sum(p in kept for p in evidence if p < history),
                         int(bool(insert) and len(insert) >= evictable)])


def install(method):
    from pyramidkv import pyramidkv_utils as pu
    cls = {"snapkv": pu.SnapKVCluster, "pyramidkv": pu.PyramidKVCluster,
           "adakv": pu.AdaKVCluster, "headkv": pu.HeadKVCluster}[method]
    adaptive = method in ("adakv", "headkv")
    original = cls.update_kv

    def update_kv(self, key_states, query_states, value_states, *args, **kwargs):
        k_c, v_c = original(self, key_states, query_states, value_states, *args, **kwargs)
        layer = STATE["layer"]
        STATE["layer"] += 1
        if STATE["mode"] == "identity":
            return k_c, v_c
        window = self.window_size
        heads = key_states.shape[1]
        if adaptive:
            lengths = self.head_lens.tolist()
            start = 0
            for head, n in enumerate(lengths):
                swap_head(k_c[start:start + n], v_c[start:start + n], key_states[0, head], value_states[0, head], window, layer, head)
                start += n
        else:
            for head in range(heads):
                swap_head(k_c[0, head], v_c[0, head], key_states[0, head], value_states[0, head], window, layer, head)
        return k_c, v_c

    cls.update_kv = update_kv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=("snapkv", "pyramidkv", "adakv", "headkv"))
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    from sweep_runner import check_kernel_build
    config, prep, rows = rp.validate_artifacts(ROOT / "ice/main_config.json")
    config = copy.deepcopy(config)
    config["initial_environment_target"].pop("cuda_compute_capability", None)
    config["diagnostics"]["retained_positions"] = False
    torch, runtime = rp.runtime_preflight(config)
    runtime["tiny_api_cuda"] = check_kernel_build(runtime)
    weights = rp.validate_weights(args.model_path, ROOT / "model_weights_manifest.json", config, prep)
    by_id = {row["id"]: row for row in rows}
    cases = [c for c in json.loads((HERE / "cases.json").read_text())["cases"] if c["method"] == args.method]
    model, tokenizer, generation = rp.load_model(config, prep, args.method, args.model_path, torch)
    install(args.method)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / f"{args.method}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["case_id"], r["condition"]))
    rp.write_json(args.output_dir / f"{args.method}.meta.{os.environ.get('SLURM_JOB_ID', 'local')}.json",
                  {"method": args.method, "runtime": runtime, "weights": weights, "host": socket.gethostname(),
                   "swap_runner_sha256": rp.file_sha256(Path(__file__)), "cases_sha256": rp.file_sha256(HERE / "cases.json")})
    conditions = [("identity", 0), ("evidence", 0)] + [(f"random_{k}", k) for k in range(1, RANDOM_SEEDS + 1)]
    with out_path.open("a") as stream:
        for case in cases:
            row = by_id[case["question_id"]]
            for name, seed in conditions:
                if (case["case_id"], name) in done:
                    continue
                STATE.update(mode="identity" if name == "identity" else ("evidence" if name == "evidence" else "random"),
                             evidence=set(case["target_positions"]), seed=seed, layer=0, log=[])
                result = rp.execute_question(model, tokenizer, generation, row, config, args.method, torch)
                tokens = result["generated_token_ids"]
                log = STATE["log"]
                record = {"case_id": case["case_id"], "method": args.method, "question_id": case["question_id"],
                          "evaluation_order": case["evaluation_order"], "condition": name, "seed": seed,
                          "prediction": result["prediction"], "generated_token_ids": tokens,
                          "termination_reason": result["termination_reason"],
                          "same_as_stored_16mib": tokens == case["stored_tokens"],
                          "same_as_fullkv": tokens == case["fullkv_tokens"],
                          "prefill_logical_bytes": result["kv"]["prefill"]["logical_bytes"],
                          "layers_seen": STATE["layer"],
                          "missing_evidence_slots": sum(x[2] for x in log), "inserted_rows": sum(x[3] for x in log),
                          "evidence_slots_already_kept": sum(x[4] for x in log),
                          "heads_all_evictable_rows_replaced": sum(x[5] for x in log), "protected_positions": PROTECTED,
                          "evidence_slot_total": 256 * len([p for p in case["target_positions"] if p < row["input_token_count"] - 8]),
                          "gpu": runtime["gpu_name"], "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
                stream.write(json.dumps(record) + "\n")
                stream.flush()
                print(json.dumps({k: record[k] for k in ("case_id", "condition", "same_as_stored_16mib", "same_as_fullkv",
                                                         "missing_evidence_slots", "inserted_rows")} | {"pred": record["prediction"][:80]}), flush=True)
                torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
