#!/usr/bin/env python3
"""ICE-only CPU tensor probe of real Factory selectors and trace hooks.

This does not load a language model, model weights, or tokenizer, and performs
no model inference. Every tensor is tiny, synthetic, and explicitly on CPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor/KVCache-Factory"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if platform.system() != "Linux" or not str(ROOT).startswith("/storage/ice1/"):
        raise RuntimeError("Run this probe only in the authorized ICE workspace")
    import torch
    from pyramidkv import pyramidkv_utils as factory
    from kv_trace import TraceRecorder, validate_trace_file

    if platform.python_version() != "3.11.9" or torch.__version__ != "2.4.1+cu121":
        raise RuntimeError("Probe must use the pinned ICE Python/Torch environment")
    torch.set_num_threads(1)
    torch.manual_seed(7)
    length, kv_heads, query_heads, head_dim, window, capacity = 64, 2, 8, 4, 8, 16
    keys = torch.randn(1, kv_heads, length, head_dim, device="cpu")
    values = torch.randn_like(keys)
    queries = torch.randn(1, query_heads, length, head_dim, device="cpu")
    originals = tuple(tensor.clone() for tensor in (keys, values, queries))

    class Attention(torch.nn.Module):
        def __init__(self, method):
            super().__init__()
            self.method = method
            if method == "adakv":
                self.kv_cluster = factory.AdaKVCluster(
                    window_size=window, kernel_size=7, pooling="maxpool",
                    max_capacity_prompt=capacity, floor=0.2, normalize=True,
                    layer_idx=0, num_hidden_layers=1, gqa_score_agg="mean")
            elif method == "headkv":
                # Query groups reduce to 7 and 9 history entries: ragged lengths 15/17.
                table = torch.tensor([[4, 6, 8, 10, 6, 8, 10, 12]], dtype=torch.int32, device="cpu")
                self.kv_cluster = factory.HeadKVCluster(
                    window_size=window, kernel_size=7, pooling="maxpool",
                    max_capacity_prompt=capacity, layer_idx=0, num_hidden_layers=1,
                    head_capacity=table, gqa_score_agg="mean")

        def forward(self, key_states, query_states, value_states):
            if self.method == "FullKV":
                return key_states, value_states
            if self.method in ("snapkv", "pyramidkv"):
                scores = factory._grouped_window_attn_cache(
                    query_states, key_states, query_heads // kv_heads,
                    window, 7, "maxpool", "mean")
                return factory._select_topk_kv(
                    key_states, value_states, scores, capacity - window, window, None)
            return self.kv_cluster.update_kv(key_states, query_states, value_states)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for method in ("FullKV", "snapkv", "pyramidkv", "adakv", "headkv"):
        attention = Attention(method)
        wrapper = SimpleNamespace(
            config=SimpleNamespace(num_key_value_heads=kv_heads, num_attention_heads=query_heads),
            model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attention)]))
        config = {"methods": {method: {"window_size": window}}}
        original_profile = sys.getprofile()
        with torch.inference_mode(), TraceRecorder(wrapper, method, config, length) as recorder:
            returned = attention(keys, queries, values)
            if sys.getprofile() is not original_profile:
                raise AssertionError("Profiler did not deactivate after the last prefill layer")
        if attention._forward_pre_hooks or attention._forward_hooks:
            raise AssertionError("Attention hooks were not removed")
        if method in ("adakv", "headkv"):
            lengths = attention.kv_cluster.head_lens.tolist()
            if returned[0].shape != (sum(lengths), head_dim):
                raise AssertionError("Unexpected real ragged K/V shape")
        else:
            lengths = [int(returned[0].shape[2])] * kv_heads
        cache = {"layers": [{"layer_index": 0, "head_lengths": lengths}]}
        recorder.validate_cache(cache)
        identity = {"question_id": "synthetic-no-model", "method": method}
        path = args.output_dir / (method + ".json.gz")
        metadata = recorder.export(path, [11, 12, 13], identity=identity)
        decoded = validate_trace_file(path, length, method, identity, [11, 12, 13], cache)
        if method != "FullKV" and not decoded["layers"][0]["actual_kv_gather_verified"]:
            raise AssertionError("Missing real K/V reconstruction verification")
        if method == "headkv" and lengths != [15, 17]:
            raise AssertionError("HeadKV GQA reduction/ragged layout changed")
        if not all(torch.equal(before, after) for before, after in zip(originals, (keys, values, queries))):
            raise AssertionError("Selector/tracing changed synthetic input tensors")
        summaries.append({"method": method, "status": "passed", "head_lengths": lengths,
                          "trace_sha256": metadata["sha256"], "trace_bytes": metadata["bytes"]})
    print(json.dumps({"status": "passed", "scope": "synthetic CPU selection tensors; no model inference",
                      "python": platform.python_version(), "torch": torch.__version__,
                      "factory_module": str(Path(factory.__file__).resolve()),
                      "methods": summaries}, indent=2))


if __name__ == "__main__":
    main()
