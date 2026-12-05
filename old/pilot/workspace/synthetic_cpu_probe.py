#!/usr/bin/env python3
"""Tiny RANDOM-model CPU integration check, never a real pilot/model evaluation.

Each method gets a fresh subprocess and a temporary ~1M-parameter random Llama.
The actual shared runner loads that synthetic checkpoint, applies its Factory
patch/settings, generates four synthetic tokens twice, and measures the cache.
No official model weights, benchmark text, or reference answers are read.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

ROOT = Path(__file__).resolve().parent
METHODS = ("FullKV", "streamingllm", "h2o", "snapkv", "pyramidkv")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def checkpoint_fixture(folder, torch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    torch.manual_seed(42)
    model_config = LlamaConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=32,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
        bos_token_id=1, eos_token_id=2, pad_token_id=2, attention_dropout=0.0,
    )
    model_config._attn_implementation = "sdpa"
    model = LlamaForCausalLM(model_config).to(device="cpu", dtype=torch.bfloat16).eval()
    parameters = sum(parameter.numel() for parameter in model.parameters())
    model.save_pretrained(folder, safe_serialization=True)
    del model
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    vocab.update({f"t{index}": index for index in range(3, 256)})
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", bos_token="<s>", eos_token="</s>",
        pad_token="</s>", chat_template="{{ bos_token }}{% for message in messages %}{{ message['content'] }}{% endfor %}",
    )
    tokenizer.save_pretrained(folder)
    return parameters, digest(tokenizer.chat_template.encode("utf-8"))


def compact_measurement(result):
    snapshots = {}
    for label, measurement in result["kv"].items():
        snapshots[label] = {
            "layer_count": len(measurement["layers"]),
            "key_heads_by_layer": [layer["key"]["shape"][1] for layer in measurement["layers"]],
            "key_slots_by_layer": [layer["key"]["shape"][2] for layer in measurement["layers"]],
            "logical_bytes": measurement["logical_bytes"],
            "unique_tensor_storage_bytes": measurement["unique_tensor_storage_bytes"],
            "dtypes": sorted({layer[kind]["dtype"] for layer in measurement["layers"] for kind in ("key", "value")}),
        }
    return {"generated_token_ids": result["generated_token_ids"],
            "generated_token_count": result["generated_token_count"],
            "termination_reason": result["termination_reason"],
            "forward_count": result["forward_count"],
            "actual_decode_forward_count": result["actual_decode_forward_count"],
            "cache_shape_check": result["cache_shape_check"], "gpu_memory": result["gpu_memory"],
            "process_memory": result["process_memory"],
            "elapsed_seconds_including_measurement_hooks": result["elapsed_seconds_including_measurement_hooks"],
            "kv": snapshots}


def worker(method, config_path, output_path):
    # Deliberately use runner functions, not a parallel implementation of generation.
    import run_pilot as runner
    config = json.loads(Path(config_path).read_bytes())
    output = {"method": method, "scope": "synthetic_random_model_integration_only",
              "real_model_inference": False, "benchmark_used": False}
    try:
        torch, runtime = runner.runtime_preflight(config)
        with tempfile.TemporaryDirectory(prefix="synthetic-random-llama-", dir=ROOT / "validation") as directory:
            parameter_count, template_hash = checkpoint_fixture(directory, torch)
            model, tokenizer, generation = runner.load_model(
                config, {"chat_template_sha256": template_hash}, method, Path(directory), torch,
            )
            # Deterministic artificial token sequence, unrelated to benchmark inputs.
            tokens = [1] + [3 + (index * 17) % 253 for index in range(255)]
            row = {"id": "synthetic-not-a-benchmark-question", "pilot_order": 1,
                   "input_ids": tokens, "attention_mask": [1] * len(tokens),
                   "input_token_count": len(tokens), "input_token_ids_sha256": runner.token_hash(tokens)}
            first = runner.execute_question(model, tokenizer, generation, row, config, method, torch)
            second = runner.execute_question(model, tokenizer, generation, row, config, method, torch)
            runner.require(first["generated_token_count"] == second["generated_token_count"] == 4,
                           "Synthetic probe must exercise prefill plus three decode forwards.")
            runner.require(first["generated_token_ids"] == second["generated_token_ids"],
                           "A fresh cache on the second synthetic question changed the token sequence.")
            for result in (first, second):
                runner.require(result["gpu_memory"] is None, "CPU probe reported GPU memory.")
                runner.require(result["process_memory"]["sampled_peak_rss_during_generation_bytes"] > 0,
                               "CPU RSS instrumentation produced no measurement.")
                for measurement in result["kv"].values():
                    runner.require(len(measurement["layers"]) == 32, "Not every layer was measured.")
                    runner.require(all(layer[kind]["shape"][1] == 2 for layer in measurement["layers"]
                                       for kind in ("key", "value")), "Native KV-head storage was not retained.")
            output.update({"status": "passed", "parameter_count": parameter_count,
                           "random_seed": 42, "synthetic_input_tokens": 256, "same_input_repeated_with_fresh_cache": True,
                           "repeat_generated_tokens_equal": True, "expected_prefill_slots_by_layer":
                           runner.expected_lengths(config, method, len(tokens), 32),
                           "runtime": {key: value for key, value in runtime.items() if key != "all_installed_packages"},
                           "first": compact_measurement(first), "second": compact_measurement(second)})
    except Exception as error:
        output.update({"status": "failed", "error_type": type(error).__name__, "error": str(error),
                       "traceback": traceback.format_exc(), "diagnostics": getattr(error, "pilot_diagnostics", None)})
    Path(output_path).write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return 0 if output["status"] == "passed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=METHODS)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--worker-output", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "validation/synthetic_cpu_probe.json")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_CACHE"] = str(ROOT / ".cache/huggingface/hub")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if args.worker:
        if args.config is None or args.worker_output is None:
            parser.error("Worker requires --config and --worker-output.")
        return worker(args.worker, args.config, args.worker_output)
    if args.output.exists():
        raise ValueError("Synthetic probe output already exists; use a new --output path to retain evidence.")
    validation = ROOT / "validation"
    validation.mkdir(exist_ok=True)
    source_blob = (ROOT / "pilot_cpu_smoke_config.json").read_bytes()
    config = copy.deepcopy(json.loads(source_blob))
    config["model"]["id"] = "synthetic/random-llama-32-layers-hidden64"
    config["model"]["revision"] = "random-seed-42-not-official-weights"
    config["generation"].update(max_new_tokens=4, min_new_tokens=1, eos_token_id=[2], pad_token_id=2)
    results = []
    with tempfile.TemporaryDirectory(prefix="synthetic-probe-work-", dir=validation) as directory:
        temporary = Path(directory)
        config_path = temporary / "synthetic-config.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        for method in METHODS:
            result_path = temporary / f"{method}.json"
            completed = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker", method, "--config", str(config_path),
                 "--worker-output", str(result_path)],
                text=True, capture_output=True, timeout=180,
            )
            result = json.loads(result_path.read_bytes()) if result_path.exists() else {
                "method": method, "status": "failed", "error": "Worker produced no result artifact"}
            result["worker_exit_code"] = completed.returncode
            result["worker_stdout"] = completed.stdout
            result["worker_stderr"] = completed.stderr
            results.append(result)
            print(json.dumps({"synthetic_only": True, "method": method, "status": result["status"],
                              "error": result.get("error")}), flush=True)
    report = {"scope": "synthetic_random_model_integration_only_not_real_pilot",
              "real_model_weights_loaded": False, "benchmark_text_or_answers_used": False,
              "all_passed": all(item["status"] == "passed" for item in results),
              "method_process_isolation": True, "source_cpu_profile_sha256": digest(source_blob),
              "runner_sha256": digest((ROOT / "run_pilot.py").read_bytes()),
              "probe_script_sha256": digest(Path(__file__).read_bytes()),
              "synthetic_model": {"layers": 32, "hidden_size": 64, "intermediate_size": 128,
                                  "query_heads": 4, "kv_heads": 2, "vocab_size": 256,
                                  "dtype": "bfloat16", "attention": "sdpa", "device": "cpu",
                                  "input_length": 256, "max_new_tokens": 4, "eos_token_id": 2},
              "methods": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Synthetic integration evidence: {args.output}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
