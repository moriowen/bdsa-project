#!/usr/bin/env python3
"""Run a frozen pilot, calibrated comparison, or explicitly scoped main evaluation.

--validate-only uses only the standard library; it does not import torch,
load a model, download files, or generate answers. Main evaluation requires its
own protocol and frozen 92-question payload. New protocols support checked resume.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import nullcontext
import datetime as dt
import gc
import gzip
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import signal
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent
METHODS = ("FullKV", "streamingllm", "h2o", "snapkv", "pyramidkv", "adakv", "headkv")
ADAPTIVE_METHODS = ("adakv", "headkv")
EXPERIMENT_PROTOCOLS = ("calibration-3-ice-1", "main-3-ice-1")
PACKAGES = ("torch", "transformers", "tokenizers", "huggingface_hub", "numpy", "jinja2", "accelerate")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def token_hash(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode("utf-8")).hexdigest()


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def safe_relative(name):
    candidate = Path(name)
    require(not candidate.is_absolute() and ".." not in candidate.parts, f"Unsafe artifact filename: {name}")
    return candidate


def tracing_enabled(config):
    """Tracing is an explicit diagnostic protocol addition, never an implicit rerun."""
    enabled = config.get("diagnostics", {}).get("retained_positions", False)
    require(type(enabled) is bool, "diagnostics.retained_positions must be a boolean.")
    return enabled


def trace_code_sha256(config):
    return file_sha256(ROOT / "kv_trace.py") if tracing_enabled(config) else None


def trace_identity(row, method, config, stem):
    return {"question_id": row["id"], "input_token_ids_sha256": row["input_token_ids_sha256"],
            "method": method, "artifact_stem": stem, "protocol_version": config["protocol_version"],
            "config_canonical_sha256": hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}


def trace_relative_path(method, stem, question_id):
    for value in (method, stem, question_id):
        require(isinstance(value, str) and value and Path(value).name == value
                and value not in (".", ".."), "Unsafe trace artifact identity.")
    return Path("traces") / method / stem / (question_id + ".json.gz")


def validate_saved_trace(record, expected, config, output_dir, stem, expected_code_sha256=None):
    """Require a complete, unmodified trace belonging to this exact saved answer."""
    if not tracing_enabled(config):
        require(not record.get("retained_position_trace"), "Unexpected trace in a non-tracing protocol.")
        return
    metadata = record.get("retained_position_trace")
    require(isinstance(metadata, dict) and metadata.get("status") == "passed", "Successful answer lacks a passed retained-position trace.")
    relative = trace_relative_path(record["method"], stem, expected["id"])
    require(metadata.get("path") == relative.as_posix(), "Retained-position trace path does not match its answer.")
    output_dir = Path(output_dir).resolve()
    path = output_dir / relative
    require(path.resolve().is_relative_to(output_dir), "Trace resolves outside the result directory.")
    require(path.is_file(), "Retained-position trace file is missing.")
    require(type(metadata.get("bytes")) is int and metadata["bytes"] == path.stat().st_size,
            "Retained-position trace size differs.")
    require(metadata.get("sha256") == file_sha256(path), "Retained-position trace checksum differs.")
    code_hash = expected_code_sha256 or trace_code_sha256(config)
    require(metadata.get("trace_code_sha256") == code_hash, "Retained-position tracing source differs.")
    identity = trace_identity(expected, record["method"], config, stem)
    require(metadata.get("identity") == identity, "Retained-position trace metadata identity differs.")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    require(payload.get("status") == "passed" and payload.get("schema_version") == 1,
            "Retained-position trace payload did not pass validation.")
    require(payload.get("identity") == identity, "Retained-position trace payload identity differs.")
    require(payload.get("method") == record["method"] and payload.get("input_length") == expected["input_token_count"],
            "Retained-position trace input/method differs.")
    require(payload.get("generated_token_ids") == record["generated_token_ids"], "Retained-position trace output differs.")


def execute_record_question(model, tokenizer, generation, row, config, args, torch, stem):
    """Supply artifact destinations without adding mutable paths to the protocol."""
    if not tracing_enabled(config):
        return execute_question(model, tokenizer, generation, row, config, args.method, torch)
    relative = trace_relative_path(args.method, stem, row["id"])
    path = args.output_dir / relative
    if path.exists():
        # An interrupted attempt can leave a trace before its result row is committed.
        # Keep it as attempt evidence rather than silently replacing it.
        archive = path.parent / "attempts" / row["id"]
        archive.mkdir(parents=True, exist_ok=True)
        prior = archive / (str(time.time_ns()) + "_" + file_sha256(path) + ".json.gz")
        path.rename(prior)
    identity = trace_identity(row, args.method, config, stem)
    result = execute_question(model, tokenizer, generation, row, config, args.method, torch,
                              trace_path=path, trace_record_identity=identity)
    metadata = result.get("retained_position_trace")
    require(isinstance(metadata, dict), "Trace-enabled generation returned no trace metadata.")
    metadata.update(path=relative.as_posix(), identity=identity, trace_code_sha256=trace_code_sha256(config))
    validate_saved_trace({**result, "method": args.method}, row, config, args.output_dir, stem)
    return result


def attention_backend(config):
    backend = config["model"].get("attn_implementation", "sdpa")
    require(backend in ("sdpa", "flash_attention_2"), "Unsupported attention backend.")
    return backend


def method_capacity(config, method):
    """Return the method's nominal setting; it is not a measured byte budget."""
    if method == "FullKV":
        return None
    settings = config["methods"][method]
    if config["protocol_version"] in EXPERIMENT_PROTOCOLS:
        require("max_capacity_prompt" in settings, f"Explicit capacity required for {method}.")
        value = settings["max_capacity_prompt"]
    else:
        value = settings.get("max_capacity_prompt", config["compression_common"].get("max_capacity_prompt"))
    require(type(value) is int and value > settings["window_size"], f"Invalid capacity for {method}.")
    return value


def configured_methods(config):
    order = config["execution"]["method_order"]
    old = {"FullKV", "streamingllm", "h2o", "snapkv", "pyramidkv"}
    new = {"FullKV", "snapkv", "pyramidkv", "adakv", "headkv"}
    require(len(order) == 5 and set(order) in (old, new), "Protocol must contain one supported five-method comparison without duplicates.")
    require(set(config["methods"]) == set(order), "Method settings do not match the configured comparison.")
    if set(order) == new:
        require(config["protocol_version"] in ("pilot-3-ice-1", *EXPERIMENT_PROTOCOLS), "Adaptive methods require a reviewed ICE protocol.")
        require(attention_backend(config) == "flash_attention_2", "AdaKV/HeadKV require FlashAttention 2 for all five comparison methods.")
        require(config["execution"].get("device", "cuda") == "cuda", "Adaptive methods require CUDA.")
        ada = config["methods"]["adakv"]
        require(0 <= ada["floor_ratio"] <= 1 and type(ada["normalize"]) is bool, "Invalid AdaKV floor_ratio/normalize.")
        require(math.isfinite(config["methods"]["headkv"]["head_beta"]) and config["methods"]["headkv"]["head_beta"] >= 1,
                "HeadKV head_beta must be finite and >= 1.")
    if config["protocol_version"] in EXPERIMENT_PROTOCOLS:
        require(set(order) == new, "The calibrated experiment requires the selected five methods.")
        expected = {"snapkv": 128, "pyramidkv": 117, "adakv": 128, "headkv": 120}
        require(all(method_capacity(config, name) == value for name, value in expected.items()),
                "Method capacities differ from the adopted calibrated protocol.")
        require(config["compression_common"].get("kv_cache_granularity") == "kv_head", "The calibrated experiment requires native KV heads.")
        require(config["compression_common"].get("prefill_kv_target_bytes") == 16 * 1024 * 1024
                and config["compression_common"].get("prefill_kv_relative_tolerance") == 0.005,
                "Calibrated prefill budget must be 16 MiB +/-0.5%.")
    return order


def load_head_scores(config, layer_count, query_heads):
    """Validate the fixed R2 score artifact and its explicit layer/head ordering."""
    settings = config["methods"]["headkv"]
    path = ROOT / safe_relative(settings["head_score_file"])
    require(file_sha256(path) == settings["head_score_sha256"], "HeadKV score checksum mismatch.")
    scores = load_json(path)
    expected_keys = [f"{layer}-{head}" for layer in range(layer_count) for head in range(query_heads)]
    require(list(scores) == expected_keys, "HeadKV score keys/order do not match layer-major query-head layout.")
    for values in scores.values():
        require(isinstance(values, list) and values and all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in values),
                "HeadKV score values must be finite, nonnegative numeric lists.")
    require(sum(sum(values) for values in scores.values()) > 0, "HeadKV scores must contain positive importance.")
    return list(scores.values())


def head_capacity_table(config, model_config, torch):
    """Mirror pinned Factory run_longbench.py; its recent window is additional."""
    import numpy as np
    values = load_head_scores(config, model_config.num_hidden_layers, model_config.num_attention_heads)
    means = [np.mean(scores) for scores in values]
    normalized = torch.tensor(means / sum(means))  # Factory uses NumPy float64 here.
    total_attention = normalized.reshape(model_config.num_hidden_layers, model_config.num_attention_heads)
    capacity = method_capacity(config, "headkv")
    beta = config["methods"]["headkv"]["head_beta"]
    pool = (capacity // beta) * model_config.num_hidden_layers * model_config.num_attention_heads
    minimum = capacity - capacity // beta
    return torch.round(total_attention * pool + minimum).int()


def select_rows(rows, repeat):
    if repeat is None:
        return rows
    orders = [int(item) for item in repeat.split(",")]
    require(orders == [1, 5, 10], "The frozen repeat check permits only --repeat 1,5,10.")
    return [row for row in rows if row["pilot_order"] in orders]


def cpu_smoke(config):
    if config["execution"].get("device", "cuda") != "cpu":
        require(config["execution"].get("device", "cuda") == "cuda", "Only explicit CUDA or CPU profiles are supported.")
        return False
    require(config["protocol_version"] == "pilot-1-cpu-smoke-1", "CPU execution requires the explicitly authorized smoke protocol.")
    require(config["execution"].get("pilot_orders") == [1], "CPU smoke is restricted to the shortest frozen question.")
    require(config["execution"].get("run_kind") == "cpu_smoke", "CPU smoke run_kind must be explicit.")
    require(config["execution"].get("cpu_num_threads") == 4 and config["execution"].get("cpu_num_interop_threads") == 1,
            "CPU smoke thread settings must remain 4 intra-op / 1 inter-op.")
    require(config["execution"].get("cpu_time_limit_seconds_per_method") == 1800, "CPU smoke method timeout must be 1800 seconds.")
    return True


def load_main_rows(config, prep_path):
    """Validate the new payload against the original answer-blind 150-row manifest."""
    inputs = config["inputs"]
    manifest_path = ROOT / safe_relative(inputs["main_preparation_manifest_file"])
    payload_path = ROOT / safe_relative(inputs["main_input_tokens_file"])
    ids_path = ROOT / safe_relative(inputs["main_ids_file"])
    original_path = prep_path.parent / "input_manifest.jsonl"
    manifest = load_json(manifest_path)
    require(manifest.get("question_count") == 92 and manifest.get("count") == 92, "Main preparation must contain 92 questions.")
    for key, path in (("source_preparation_manifest_sha256", prep_path),
                      ("source_eligible_ids_sha256", ids_path), ("source_input_manifest_sha256", original_path)):
        require(manifest.get(key) == file_sha256(path), f"Main preparation source changed: {key}")
    require(manifest.get("model_revision") == config["model"]["revision"], "Main input model revision differs.")
    require(manifest.get("dataset_sha256") == config["sources"]["dataset_sha256"], "Main input dataset differs.")
    require(payload_path.parent == manifest_path.parent, "Main payload must be beside its preparation manifest.")
    require(manifest.get("payload_sha256", {}).get(payload_path.name) == file_sha256(payload_path), "Main token payload checksum mismatch.")
    rows = [json.loads(line) for line in payload_path.read_text().splitlines()]
    ids = load_json(ids_path)["ids"]
    originals = [json.loads(line) for line in original_path.read_text().splitlines()]
    by_id = {row["id"]: row for row in originals}
    require(len(by_id) == len(originals) == 150, "Original input manifest is incomplete or duplicated.")
    require(len(ids) == len(set(ids)) == len(rows) == 92, "Exactly 92 unique main IDs required.")
    require(ids == manifest.get("ordered_ids") == [row["id"] for row in rows], "Main IDs/order differ from the frozen eligible set.")
    require(set(ids) == {row["id"] for row in originals if row["status"] == "eligible"}, "Main scope differs from the frozen eligible set.")
    for order, row in enumerate(rows, 1):
        original = by_id[row["id"]]
        require(row.get("pilot_order") == row.get("evaluation_order") == order, "Incorrect main evaluation order.")
        require(row["input_token_count"] == original["input_token_count"]
                and row["input_token_ids_sha256"] == original["input_token_ids_sha256"], "Main input differs from its original frozen hash/length.")
    return rows


def validate_artifacts(config_path, repeat=None, smoke=False):
    """Verify frozen sources, metadata and token payloads without ML imports."""
    config = load_json(config_path)
    configured_methods(config)
    if tracing_enabled(config):
        require(set(config["execution"]["method_order"]) == {"FullKV", "snapkv", "pyramidkv", "adakv", "headkv"},
                "Retained-position tracing requires the reviewed five-method CUDA comparison.")
        trace_code_sha256(config)
    prep_path = ROOT / config["inputs"]["preparation_manifest_file"]
    prep = load_json(prep_path)
    require(config["inputs"]["ids_status"].startswith("frozen_"), "Pilot IDs have not been frozen.")
    require(config["model"]["revision"] == prep["model_revision"], "Model revision differs from token preparation.")
    require(config["sources"]["dataset_sha256"] == prep["dataset_sha256"], "Dataset revisions differ.")
    require(file_sha256(ROOT / "data/multifieldqa_en.jsonl") == prep["dataset_sha256"], "Dataset checksum mismatch.")
    for name, expected in prep["payload_sha256"].items():
        require(file_sha256(prep_path.parent / safe_relative(name)) == expected, f"Preparation payload changed: {name}")
    for name, expected in prep["model_metadata_file_sha256"].items():
        require(file_sha256(ROOT / "model_metadata" / safe_relative(name)) == expected, f"Prepared metadata changed: {name}")
    prompt_path = ROOT / "vendor/LongBench/LongBench/config/dataset2prompt.json"
    require(file_sha256(prompt_path) == prep["prompt_file_sha256"], "Official prompt file changed.")
    factory = ROOT / "vendor/KVCache-Factory"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=factory, text=True).strip()
    require(commit == config["sources"]["factory_commit"], "Factory commit mismatch.")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--"], cwd=factory, check=True, stdout=subprocess.DEVNULL)
    audit = load_json(ROOT / "factory_audit.json")
    require(audit["verified_full_commit"] == commit, "Factory audit revision mismatch.")
    for entry in audit["source_files"]:
        require(file_sha256(factory / safe_relative(entry["path"])) == entry["sha256"], f"Factory source changed: {entry['path']}")
    for entry in config["sources"].get("additional_factory_files", []):
        require(file_sha256(factory / safe_relative(entry["path"])) == entry["sha256"], f"Additional Factory source changed: {entry['path']}")
    if "headkv" in config["methods"]:
        metadata = load_json(ROOT / "model_metadata/config.json")
        load_head_scores(config, metadata["num_hidden_layers"], metadata["num_attention_heads"])
    main_scope = config["protocol_version"] == "main-3-ice-1"
    if main_scope:
        require(repeat is None and not smoke, "Main scope cannot be narrowed by --repeat or --smoke.")
        rows = load_main_rows(config, prep_path)
    else:
        rows = [json.loads(line) for line in (ROOT / config["inputs"]["pilot_input_tokens_file"]).read_text().splitlines()]
        ids = load_json(ROOT / config["inputs"]["pilot_ids_file"])["ids"]
        require(len(rows) == len(ids) == config["inputs"]["selection_count"] == 10, "Exactly ten frozen pilot inputs required.")
        require([row["id"] for row in rows] == ids and len(set(ids)) == 10, "Pilot IDs/order differ.")
    for order, row in enumerate(rows, 1):
        tokens = row["input_ids"]
        require(row["pilot_order"] == order, "Incorrect pilot order.")
        require(all(type(token) is int and token >= 0 for token in tokens), "Invalid token IDs.")
        require(row["input_token_count"] == len(tokens), "Token count mismatch.")
        require(row["input_token_ids_sha256"] == token_hash(tokens), "Input token checksum mismatch.")
        require(row["attention_mask"] == [1] * len(tokens), "Pilot inputs must be unpadded.")
        require(len(tokens) + config["generation"]["max_new_tokens"] <= 8192, "Pilot input exceeds context limit.")
    require(config["generation"]["eos_token_id"] == prep["fixed_generation_stop_token_ids"], "Stop IDs differ from preparation.")
    require(config["compression_common"]["kv_cache_granularity"] in ("kv_head", "query_head"), "Invalid stored-head granularity.")
    require(config["compression_common"]["gqa_score_agg"] == "mean", "This frozen runner expects mean GQA reduction.")
    if cpu_smoke(config):
        require(not smoke, "--smoke is reserved for the ICE GPU pilot.")
        require(repeat is None, "CPU smoke does not authorize repeat runs.")
        return config, prep, rows[:1]
    if smoke:
        require(config["protocol_version"] in ("pilot-3-ice-1", "calibration-3-ice-1") and repeat is None, "GPU smoke requires a pilot/calibration protocol and cannot be combined with --repeat.")
        return config, prep, rows[:1]
    return config, prep, select_rows(rows, repeat)


def validate_weights(model_path, manifest_path, config, prep):
    manifest = load_json(manifest_path)
    require(manifest["model_id"] == config["model"]["id"], "Weight manifest model mismatch.")
    require(manifest["revision"] == config["model"]["revision"], "Weight manifest revision mismatch.")
    model_path = Path(model_path).resolve()
    require(model_path.is_dir(), "Local model snapshot directory does not exist.")
    for name, expected in prep["model_metadata_file_sha256"].items():
        if name == "access_status.json":
            continue
        require(file_sha256(model_path / safe_relative(name)) == expected, f"Snapshot metadata mismatch: {name}")
    index_name = "model.safetensors.index.json"
    index = load_json(model_path / index_name)
    shards = sorted(set(index["weight_map"].values()))
    require(shards and all(name.endswith(".safetensors") for name in shards), "Only safetensors weights are allowed.")
    for name in [index_name, *shards]:
        require(name in manifest["files"], f"Missing trusted weight checksum: {name}")
        entry = manifest["files"][name]
        path = model_path / safe_relative(name)
        require(path.stat().st_size == entry["size"], f"Weight file size mismatch: {name}")
        require(file_sha256(path) == entry["sha256"], f"Weight file checksum mismatch: {name}")
    return {"model_id": manifest["model_id"], "revision": manifest["revision"],
            "manifest_sha256": file_sha256(manifest_path), "files": {name: manifest["files"][name] for name in [index_name, *shards]}}


def runtime_preflight(config):
    target = config["initial_environment_target"]
    is_cpu = cpu_smoke(config)
    if is_cpu:
        require(platform.system() == "Darwin" and platform.machine() == "arm64", "The CPU smoke profile requires macOS arm64.")
    else:
        require(platform.system() == "Linux" and platform.machine() == "x86_64", "The frozen experiment requires Linux x86_64 with NVIDIA CUDA; no CPU/MPS fallback.")
    require(platform.python_version() == target["python"], f"Python must be {target['python']}; found {platform.python_version()}.")
    versions = {name: importlib.metadata.version(name) for name in PACKAGES}
    for name, actual in versions.items():
        require(actual.split("+")[0] == target[name], f"{name} version differs: expected {target[name]}, found {actual}")
    if attention_backend(config) == "flash_attention_2":
        for package, field in (("flash-attn", "flash_attn"), ("nvtx", "nvtx"), ("tiny_pkg", "tiny_pkg")):
            actual = importlib.metadata.version(package)
            require(field in target and actual == target[field], f"{package} must match an exact protocol version; found {actual}.")
            versions[package] = actual
        import flash_attn
        import tiny_api_cuda
        import nvtx
        require(callable(flash_attn.flash_attn_varlen_func) and callable(tiny_api_cuda.update_flatten_view), "Required adaptive attention/cache kernels are unavailable.")
    import torch
    if is_cpu:
        require(importlib.metadata.version("psutil") == "6.1.1", "CPU RSS sampling requires psutil==6.1.1.")
        torch.set_num_threads(config["execution"]["cpu_num_threads"])
        torch.set_num_interop_threads(config["execution"]["cpu_num_interop_threads"])
        versions["psutil"] = importlib.metadata.version("psutil")
        return torch, {"python": platform.python_version(), "platform": platform.platform(), "packages": versions,
                       "execution_device": "cpu", "cpu_num_threads": torch.get_num_threads(),
                       "cpu_num_interop_threads": torch.get_num_interop_threads(), "gpu_memory": None,
                       "all_installed_packages": sorted(f"{dist.metadata['Name']}=={dist.version}" for dist in importlib.metadata.distributions())}
    require(torch.cuda.is_available(), "CUDA is unavailable; no fallback is permitted.")
    cuda_wheel = target.get("torch_cuda_wheel", "cu121")
    require(cuda_wheel.startswith("cu") and cuda_wheel[2:].isdigit(), "Invalid pinned CUDA wheel identifier.")
    cuda_version = cuda_wheel[2:-1] + "." + cuda_wheel[-1]
    require(torch.version.cuda == cuda_version, f"Expected CUDA {cuda_version} build, found {torch.version.cuda}.")
    torch.cuda.set_device(0)
    require(torch.cuda.is_bf16_supported(), "Selected GPU does not support BF16.")
    props = torch.cuda.get_device_properties(0)
    if "cuda_compute_capability" in target:
        require([props.major, props.minor] == target["cuda_compute_capability"], "GPU architecture differs from the pinned CUDA extension target.")
    try:
        driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        driver = "unavailable"
    return torch, {"python": platform.python_version(), "platform": platform.platform(), "packages": versions,
                   "cuda_build": torch.version.cuda, "driver": driver, "gpu_name": props.name,
                   "gpu_total_memory_bytes": props.total_memory, "gpu_compute_capability": [props.major, props.minor],
                   "selected_cuda_device": 0, "visible_cuda_device_count": torch.cuda.device_count(),
                   "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                   "all_installed_packages": sorted(f"{dist.metadata['Name']}=={dist.version}" for dist in importlib.metadata.distributions())}


def process_high_water_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Darwin reports bytes; Linux reports KiB.
    return int(value if platform.system() == "Darwin" else value * 1024)


class RssSampler:
    """Sample process RSS while generating; the OS high-water mark covers all phases."""
    def __init__(self):
        import psutil
        self.process = psutil.Process()
        self.stop_event = threading.Event()
        self.before = self.process.memory_info().rss
        self.peak = self.before
        self.samples = 1
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def _sample(self):
        while not self.stop_event.wait(0.1):
            self.peak = max(self.peak, self.process.memory_info().rss)
            self.samples += 1

    def finish(self):
        self.stop_event.set()
        self.thread.join(timeout=1)
        after = self.process.memory_info().rss
        self.peak = max(self.peak, after)
        return {"rss_before_generation_bytes": self.before, "rss_after_generation_bytes": after,
                "sampled_peak_rss_during_generation_bytes": self.peak, "sampling_interval_seconds": 0.1,
                "sample_count": self.samples + 1, "process_lifetime_peak_rss_bytes": process_high_water_rss_bytes(),
                "note": "Whole-process RSS includes model weights and temporaries; sampled peaks can miss short-lived allocations."}


def measure_cache(cache, attention_layers=None):
    """Read shapes/storage metadata only; retain no tensor references."""
    if hasattr(cache, "key_cache"):
        pairs = list(zip(cache.key_cache, cache.value_cache))
    else:
        pairs = list(cache)
    layers, storages, logical_bytes = [], {}, 0
    for layer_index, pair in enumerate(pairs):
        tensors = {}
        for label, tensor in zip(("key", "value"), pair[:2]):
            storage = tensor.untyped_storage()
            identity = (str(tensor.device), storage.data_ptr(), storage.nbytes())
            storages[identity] = storage.nbytes()
            size = tensor.numel() * tensor.element_size()
            logical_bytes += size
            tensors[label] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "device": str(tensor.device),
                              "logical_bytes": size, "storage_bytes": storage.nbytes(), "storage_offset": tensor.storage_offset()}
        layer = {"layer_index": layer_index, **tensors}
        shape = tensors["key"]["shape"]
        if len(shape) == 4:
            layer.update(layout="batch_head_sequence_dim", stored_head_count=shape[1], head_lengths=[shape[2]] * shape[1])
        elif len(shape) == 2:
            layer["layout"] = "flattened_variable_head_lengths"
            if attention_layers is not None:
                cluster = attention_layers[layer_index].self_attn.kv_cluster
                lengths = cluster.head_lens.detach().cpu().tolist()
                cumulative = cluster.cu_klen.detach().cpu().tolist()
                layer.update(stored_head_count=len(lengths), head_lengths=lengths, cu_klen=cumulative,
                             klen_sum=int(cluster.klen_sum), max_seqlen_k=int(cluster.max_seqlen_k))
        layers.append(layer)
    return {"layers": layers, "logical_bytes": logical_bytes, "unique_tensor_storage_bytes": sum(storages.values()),
            "unique_storage_count": len(storages), "note": "K/V tensor bytes exclude allocator rounding, temporary attention tensors, model weights, head-score tables and adaptive metadata."}


class CacheObserver:
    def __init__(self, input_length, progress_method=None):
        self.input_length = input_length
        self.forward_count = 0
        self.decode_forward_count = 0
        self.prefill = None
        self.final = None
        self.progress_method = progress_method

    def __call__(self, module, args, kwargs, output):
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        require(ids is not None, "Observer cannot identify input sequence length.")
        length = ids.shape[-1]
        cache = output.past_key_values
        require(cache is not None, "Model returned no KV cache.")
        # Read GPU head-length metadata at prefill and, after generate(), at the
        # final executed forward only. Avoid 32 device synchronizations/token.
        attention_layers = module.model.layers if module is not None and self.forward_count == 0 else None
        measurement = measure_cache(cache, attention_layers)
        self.forward_count += 1
        if self.forward_count == 1:
            require(length == self.input_length, "Prefill did not consume the complete frozen input.")
            self.prefill = measurement
        else:
            require(length == 1, "Expected one-token greedy decode forward.")
            self.decode_forward_count += 1
        self.final = measurement
        if self.progress_method and (self.forward_count == 1 or self.decode_forward_count % 16 == 0):
            print(json.dumps({"method": self.progress_method, "stage": "prefill_complete" if self.forward_count == 1 else "decode_progress",
                              "decode_forward_count": self.decode_forward_count}), flush=True)


def expected_lengths(config, method, input_length, layer_count):
    if method == "FullKV":
        return [input_length] * layer_count
    capacity = method_capacity(config, method)
    if input_length < capacity:
        return [input_length] * layer_count
    if method != "pyramidkv":
        return [capacity] * layer_count
    settings = config["methods"][method]
    window = settings["window_size"]
    if input_length < (capacity - window) * 2:
        return [capacity] * layer_count
    minimum = (capacity - window) // settings["beta"]
    maximum = 2 * (capacity - window) - minimum
    if maximum >= input_length - window:
        maximum = input_length - window
        minimum = 2 * (capacity - window) - maximum
    step = (maximum - minimum) // (layer_count - 1)
    return [maximum - layer * step + window for layer in range(layer_count)]


def stored_head_count(config, method, model_config):
    return model_config.num_key_value_heads if method == "FullKV" or config["compression_common"]["kv_cache_granularity"] == "kv_head" else model_config.num_attention_heads


def headkv_expected_lengths(config, model_config, input_length, capacity_rows):
    """Apply the pinned Factory group-mean rounding and per-input clipping."""
    heads = stored_head_count(config, "headkv", model_config)
    window = config["methods"]["headkv"]["window_size"]
    if input_length < method_capacity(config, "headkv"):
        return [[input_length] * heads for _ in range(model_config.num_hidden_layers)]
    groups = model_config.num_attention_heads // heads
    require(len(capacity_rows) == model_config.num_hidden_layers, "HeadKV capacity layer count differs.")
    result = []
    for row in capacity_rows:
        require(len(row) == model_config.num_attention_heads, "HeadKV capacity head count differs.")
        # Integer table averages are exactly representable for Llama3 GQA=4;
        # Python round and torch.round both use ties-to-even.
        reduced = [round(sum(row[start:start + groups]) / groups) for start in range(0, len(row), groups)]
        result.append([min(budget, input_length - window) + window for budget in reduced])
    return result


def check_prefill_budget(snapshot, config, method):
    """Gate measured tensor bytes, not the nominal parameter or end-of-answer size."""
    if method == "FullKV" or config["protocol_version"] not in EXPERIMENT_PROTOCOLS:
        return
    settings = config["compression_common"]
    target = settings["prefill_kv_target_bytes"]
    tolerance = settings["prefill_kv_relative_tolerance"]
    for key in ("logical_bytes", "unique_tensor_storage_bytes"):
        measured = snapshot.get(key)
        require(type(measured) is int and abs(measured - target) <= target * tolerance,
                f"{method} prefill KV {key}={measured} is outside {target} bytes +/-{100 * tolerance}%.")


def check_observations(observer, config, method, input_length, model_config, generated_count, capacity_rows=None):
    require(observer.forward_count == generated_count, "Forward count does not match generated token count.")
    lengths = expected_lengths(config, method, input_length, model_config.num_hidden_layers)
    head_dim = model_config.hidden_size // model_config.num_attention_heads
    heads = stored_head_count(config, method, model_config)
    adaptive = method in ADAPTIVE_METHODS
    headkv_lengths = headkv_expected_lengths(config, model_config, input_length, capacity_rows) if method == "headkv" else None
    if config["protocol_version"] in EXPERIMENT_PROTOCOLS:
        require(model_config.num_hidden_layers == 32 and heads == 8 and head_dim == 128, "Calibrated comparison requires the pinned 32-layer, 8-KV-head Llama layout.")
        check_prefill_budget(observer.prefill, config, method)
    for label, snapshot, extra in (("prefill", observer.prefill, 0), ("final", observer.final, observer.decode_forward_count)):
        require(snapshot is not None and len(snapshot["layers"]) == len(lengths), f"Incomplete {label} cache measurement.")
        for layer, length in zip(snapshot["layers"], lengths):
            if adaptive:
                layer_idx = layer["layer_index"]
                actual = layer["head_lengths"]
                require(layer["stored_head_count"] == len(actual) == heads, "Adaptive cache stored head count differs from GQA setting.")
                require(all(type(n) is int and 0 < n <= input_length + extra for n in actual), "Invalid adaptive head lengths.")
                cumulative = [0]
                for n in actual:
                    cumulative.append(cumulative[-1] + n)
                require(layer["cu_klen"] == cumulative and layer["klen_sum"] == sum(actual) and layer["max_seqlen_k"] == max(actual),
                        "Adaptive attention metadata does not describe the actual cache.")
                initial = observer.prefill["layers"][layer_idx]["head_lengths"]
                require(actual == [n + extra for n in initial], "Adaptive decode must append exactly one KV position per stored head.")
                if method == "headkv":
                    require(initial == headkv_lengths[layer_idx], "HeadKV cache does not match frozen head budgets/clipping.")
                else:
                    settings = config["methods"][method]
                    capacity = method_capacity(config, method)
                    window = settings["window_size"]
                    if input_length < capacity:
                        require(initial == [input_length] * heads, "AdaKV short-input passthrough changed.")
                    else:
                        base = capacity - window
                        floor = int(base * settings["floor_ratio"])
                        target = heads * (base * (1 - settings["floor_ratio"]) + floor + window)
                        require(abs(sum(initial) - target) <= heads / 2 + 1e-6, "AdaKV total budget exceeds its rounding allowance.")
                        require(all(n >= floor + window for n in initial), "AdaKV head floor is violated.")
                expected_shape = [sum(actual), head_dim]
            else:
                expected_shape = [1, heads, length + extra, head_dim]
            for name in ("key", "value"):
                require(layer[name]["shape"] == expected_shape, f"Unexpected {method} {label} layer {layer['layer_index']} {name} shape: {layer[name]['shape']} vs {expected_shape}")
                require(layer[name]["dtype"] == "torch.bfloat16", "KV precision differs from BF16.")


def load_model(config, prep, method, model_path, torch):
    import numpy as np
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    random.seed(config["generation"]["random_seed"])
    np.random.seed(config["generation"]["random_seed"])
    torch.manual_seed(config["generation"]["random_seed"])
    is_cpu = cpu_smoke(config)
    backend = attention_backend(config)
    require(method not in ADAPTIVE_METHODS or backend == "flash_attention_2", "Adaptive methods do not have an SDPA implementation.")
    if not is_cpu:
        torch.cuda.manual_seed_all(config["generation"]["random_seed"])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    sys.path.insert(0, str(ROOT / "vendor/KVCache-Factory"))
    if method != "FullKV":
        from pyramidkv.monkeypatch import replace_llama
        replace_llama(method)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, use_fast=True, trust_remote_code=False)
    require(tokenizer.eos_token_id == config["generation"]["pad_token_id"], "Tokenizer EOS/pad differs.")
    tokenizer.pad_token = tokenizer.eos_token
    require(hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() == prep["chat_template_sha256"], "Loaded chat template changed.")
    model = AutoModelForCausalLM.from_pretrained(str(model_path), local_files_only=True, trust_remote_code=False,
                                               use_safetensors=True, torch_dtype=torch.bfloat16, attn_implementation=backend,
                                               use_cache=True, low_cpu_mem_usage=True, device_map={"": "cpu" if is_cpu else 0})
    model.eval()
    require(all(p.device.type == ("cpu" if is_cpu else "cuda") and (is_cpu or p.device.index == 0) for p in model.parameters()), "Model device differs from the explicit profile.")
    require(all(p.dtype == torch.bfloat16 for p in model.parameters()), "Model parameter precision differs.")
    require(model.config._attn_implementation == backend, "The loaded model uses a different attention backend.")
    capacities = head_capacity_table(config, model.config, torch) if method == "headkv" else None
    for layer in model.model.layers:
        attention = layer.self_attn
        attention.config = copy.deepcopy(attention.config)
        if method != "FullKV":
            for key in ("window_size", "kernel_size", "pooling"):
                setattr(attention.config, key, config["methods"][method][key])
            attention.config.max_capacity_prompt = method_capacity(config, method)
            for key in ("kv_cache_granularity", "gqa_score_agg", "merge"):
                setattr(attention.config, key, config["compression_common"][key])
            if method == "adakv":
                attention.config.floor_ratio = config["methods"][method]["floor_ratio"]
                attention.config.normalize = config["methods"][method]["normalize"]
            if capacities is not None:
                attention.config.head_capacity = capacities
        expected_class = "LlamaSdpaAttention" if backend == "sdpa" else "LlamaFlashAttention2"
        require(attention.__class__.__name__ == expected_class, "Unexpected attention class.")
    from pyramidkv.eval_utils import build_stop_token_ids
    require(build_stop_token_ids(model, tokenizer) == config["generation"]["eos_token_id"], "Loaded stopping tokens differ from frozen configuration.")
    gen = config["generation"]
    generation = GenerationConfig(**{key: gen[key] for key in (
        "do_sample", "num_beams", "num_return_sequences", "max_new_tokens", "min_new_tokens", "temperature", "top_p",
        "repetition_penalty", "no_repeat_ngram_size", "eos_token_id", "pad_token_id")},
        bos_token_id=model.config.bos_token_id, use_cache=True, return_dict_in_generate=True,
        output_attentions=False, output_scores=False, output_hidden_states=False)
    return model, tokenizer, generation


def execute_question(model, tokenizer, generation, row, config, method, torch,
                     trace_path=None, trace_record_identity=None):
    from transformers.cache_utils import DynamicCache
    is_cpu = cpu_smoke(config)
    recorder = None
    if tracing_enabled(config):
        require(trace_path is not None and trace_record_identity is not None,
                "Trace-enabled execution requires an explicit artifact destination and identity.")
        require(not is_cpu, "Retained-position tracing is scoped to the CUDA experiment.")
    for layer in model.model.layers:
        layer.self_attn.kv_seq_len = 0
        if hasattr(layer.self_attn, "kv_cluster"):
            del layer.self_attn.kv_cluster
    observer = CacheObserver(row["input_token_count"], progress_method=method)
    hook = model.register_forward_hook(observer, with_kwargs=True)
    if method in ADAPTIVE_METHODS:
        from pyramidkv.pyramidkv_utils import DynamicCacheSplitHeadFlatten
        cache = DynamicCacheSplitHeadFlatten()
    else:
        cache = DynamicCache()
    sampler = None
    process_memory = None
    try:
        inputs = torch.tensor([row["input_ids"]], dtype=torch.long, device="cpu" if is_cpu else "cuda:0")
        mask = torch.ones_like(inputs)
        if is_cpu:
            sampler = RssSampler()
        else:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before_allocated = torch.cuda.memory_allocated()
        start = time.perf_counter()
        if tracing_enabled(config):
            from kv_trace import TraceRecorder
            recorder = TraceRecorder(model, method, config, row["input_token_count"])
        with torch.inference_mode(), (recorder if recorder is not None else nullcontext()):
            output = model.generate(input_ids=inputs, attention_mask=mask, past_key_values=cache, generation_config=generation)
        require(output.past_key_values is cache, "Generation unexpectedly replaced the supplied fresh cache.")
        observer.final = measure_cache(cache, model.model.layers)
        if not is_cpu:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if sampler:
            process_memory = sampler.finish()
        generated = output.sequences[0, inputs.shape[1]:].tolist()
        require(output.sequences[0, :inputs.shape[1]].tolist() == row["input_ids"], "Generated sequence has a different input prefix.")
        capacity_rows = model.model.layers[0].self_attn.config.head_capacity.tolist() if method == "headkv" else None
        check_observations(observer, config, method, len(row["input_ids"]), model.config, len(generated), capacity_rows)
        if method == "pyramidkv":
            require(all(layer.self_attn.kv_cluster.beta == config["methods"][method]["beta"] for layer in model.model.layers), "Pyramid beta changed.")
        if method == "adakv":
            require(all(layer.self_attn.kv_cluster.floor_ratio == config["methods"][method]["floor_ratio"] and
                        layer.self_attn.kv_cluster.normalize == config["methods"][method]["normalize"] for layer in model.model.layers),
                    "AdaKV effective settings differ from protocol.")
        terminated_eos = bool(generated and generated[-1] in config["generation"]["eos_token_id"])
        require(terminated_eos or len(generated) == config["generation"]["max_new_tokens"], "Unexpected generation termination.")
        result = {"prediction": tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                "generated_token_ids": generated, "generated_token_count": len(generated),
                "termination_reason": "eos" if terminated_eos else "length_limit", "termination_token_id": generated[-1],
                "forward_count": observer.forward_count, "actual_decode_forward_count": observer.decode_forward_count,
                "kv": {"prefill": observer.prefill, "final_executed_forward": observer.final},
                "cache_class": type(cache).__name__, "stored_head_count": stored_head_count(config, method, model.config),
                "gpu_memory": None if is_cpu else {"allocated_before_generation_bytes": before_allocated, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                                    "peak_reserved_bytes": torch.cuda.max_memory_reserved()},
                "process_memory": process_memory,
                "elapsed_seconds_including_measurement_hooks": elapsed, "cache_shape_check": "passed"}
        if recorder is not None:
            recorder.validate_cache(observer.prefill)
            result["retained_position_trace"] = recorder.export(trace_path, generated, identity=trace_record_identity)
        return result
    except Exception as error:
        # Keep incomplete measurements visibly separate from successful snapshots.
        # This is useful when H2O fails partway through a long prefill.
        diagnostics = {"forward_count": observer.forward_count, "actual_decode_forward_count": observer.decode_forward_count,
                       "kv": {"prefill": observer.prefill, "final_completed_forward": observer.final}}
        try:
            diagnostics["kv"]["partial_cache_at_error"] = measure_cache(cache, model.model.layers)
        except Exception as measurement_error:
            diagnostics["kv"]["partial_measurement_error"] = str(measurement_error)
        if is_cpu:
            diagnostics["gpu_memory"] = None
            diagnostics["process_memory"] = process_memory or (sampler.finish() if sampler else {"process_lifetime_peak_rss_bytes": process_high_water_rss_bytes()})
        else:
            try:
                diagnostics["gpu_memory"] = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                             "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
            except Exception:
                pass
        error.pilot_diagnostics = diagnostics
        raise
    finally:
        hook.remove()
        if sampler and not sampler.stop_event.is_set():
            sampler.finish()


def runtime_identity(runtime):
    """Ignore physical GPU ordinal/host placement; require the actual runtime to match."""
    keys = ("python", "platform", "packages", "cuda_build", "driver", "gpu_name",
            "gpu_total_memory_bytes", "gpu_compute_capability", "all_installed_packages")
    return {key: runtime.get(key) for key in keys}


def validate_saved_success(record, expected, identity, config, old_meta):
    for key in ("method", "run_kind", "model_revision", "factory_commit"):
        require(record.get(key) == identity[key], f"Resume record provenance differs: {key}")
    require(record.get("protocol_sha256") == identity["protocol"]["sha256"], "Resume record protocol differs.")
    for key in ("id", "pilot_order", "input_token_count", "input_token_ids_sha256"):
        require(record.get(key) == expected[key], f"Resume record input differs: {key}")
    if "evaluation_order" in expected:
        require(record.get("evaluation_order") == expected["evaluation_order"], "Resume evaluation order differs.")
    require(record.get("status") == "ok" and record.get("error") is None and isinstance(record.get("prediction"), str), "Resume result is not successful.")
    tokens = record.get("generated_token_ids")
    require(isinstance(tokens, list) and tokens and all(type(value) is int and value >= 0 for value in tokens), "Invalid saved output tokens.")
    count = len(tokens)
    require(record.get("generated_token_count") == record.get("forward_count") == count
            and record.get("actual_decode_forward_count") == count - 1, "Saved generation counts differ.")
    require(record.get("termination_token_id") == tokens[-1] and count <= config["generation"]["max_new_tokens"], "Saved generation exceeds its fixed limit.")
    eos = tokens[-1] in config["generation"]["eos_token_id"]
    require(record.get("termination_reason") == ("eos" if eos else "length_limit")
            and (eos or count == config["generation"]["max_new_tokens"]), "Invalid saved termination.")
    require(record.get("cache_shape_check") == "passed", "Saved cache validation is missing.")
    model_data = old_meta.get("actual_model_config", {})
    model = SimpleNamespace(**{key: model_data[key] for key in ("num_hidden_layers", "num_key_value_heads", "num_attention_heads", "hidden_size")})
    observer = SimpleNamespace(forward_count=count, decode_forward_count=count - 1,
                               prefill=record["kv"]["prefill"], final=record["kv"]["final_executed_forward"])
    capacities = old_meta.get("effective_method_parameters", {}).get("query_head_capacity_table")
    check_observations(observer, config, identity["method"], expected["input_token_count"], model, count, capacities)


def load_resume_records(result_path, meta_path, protocol_path, identity, rows, config):
    """Read only; preserve damaged tails/errors before any subsequent canonical rewrite."""
    require(meta_path.is_file() and protocol_path.is_file(), "Resume requires existing metadata and protocol snapshot.")
    require(file_sha256(protocol_path) == identity["protocol"]["sha256"], "Resume protocol snapshot changed.")
    old_meta = load_json(meta_path)
    for key in ("method", "run_kind", "protocol", "runner_sha256", "preparation_manifest_sha256",
                "main_preparation_manifest_sha256", "model_revision", "factory_commit", "requested_ids", "trace_code_sha256"):
        require(old_meta.get(key) == identity.get(key), f"Resume metadata differs: {key}")
    if old_meta.get("status") == "ok":
        require(result_path.is_file() and old_meta.get("result_sha256") == file_sha256(result_path), "Completed results checksum differs.")
    expected = {row["id"]: row for row in rows}
    seen, reusable = set(), {}
    lines = result_path.read_bytes().splitlines(keepends=True) if result_path.exists() else []
    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            require(index == len(lines) - 1 and not line.endswith(b"\n") and old_meta.get("status") != "ok",
                    "Malformed resume result outside a partial final line.")
            break
        require(isinstance(record, dict) and record.get("id") in expected, "Unexpected question in resume results.")
        item_id = record["id"]
        require(item_id not in seen, "Duplicate question in resume results.")
        seen.add(item_id)
        require(record.get("status") in ("ok", "error"), "Invalid saved result status.")
        if record["status"] == "ok":
            validate_saved_success(record, expected[item_id], identity, config, old_meta)
            validate_saved_trace(record, expected[item_id], config, result_path.parent, result_path.stem,
                                 expected_code_sha256=identity.get("trace_code_sha256"))
            reusable[item_id] = record
    if reusable:
        require("runtime" in old_meta and "weights" in old_meta, "Successful resume rows lack runtime/weight provenance.")
    if old_meta.get("status") == "ok":
        require(len(reusable) == len(rows), "Completed metadata has missing or unsuccessful rows.")
    return old_meta, reusable


def write_result_rows(path, rows, by_id):
    """Atomic canonical snapshot: at most one result per frozen ID, in frozen order."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            if row["id"] in by_id:
                stream.write(json.dumps(by_id[row["id"]], ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def execute_resumable(args, config, prep, rows):
    """New protocol path; completed answers are never regenerated on checked resume."""
    import fcntl
    require(os.environ.get("SLURM_JOB_ID"), "Calibrated/main inference must run inside its Slurm GPU job.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.method + (".smoke" if args.smoke else (".repeat" if args.repeat is not None else ""))
    with (args.output_dir / f".{stem}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another process is writing {stem}.") from error
        return _execute_resumable_locked(args, config, prep, rows, stem)


def _execute_resumable_locked(args, config, prep, rows, stem):
    result_path = args.output_dir / f"{stem}.jsonl"
    meta_path = args.output_dir / f"{stem}.meta.json"
    protocol_path = args.output_dir / f"{stem}.protocol.json"
    protocol_blob = args.config.read_bytes()
    run_kind = "main" if config["protocol_version"] == "main-3-ice-1" else ("gpu_smoke" if args.smoke else ("repeat" if args.repeat is not None else "initial"))
    identity = {"schema_version": 2, "method": args.method, "run_kind": run_kind,
                "protocol": {"config": config, "sha256": hashlib.sha256(protocol_blob).hexdigest()},
                "runner_sha256": file_sha256(__file__), "model_revision": config["model"]["revision"],
                "trace_code_sha256": trace_code_sha256(config),
                "factory_commit": config["sources"]["factory_commit"],
                "requested_ids": [row["id"] for row in rows],
                "preparation_manifest_sha256": file_sha256(ROOT / config["inputs"]["preparation_manifest_file"]),
                "main_preparation_manifest_sha256": (file_sha256(ROOT / config["inputs"]["main_preparation_manifest_file"]) if run_kind == "main" else None)}
    old_meta, reusable = None, {}
    if any(path.exists() for path in (result_path, meta_path, protocol_path)):
        require(args.resume, "Run artifacts exist; use --resume with the identical protocol, or a new output directory.")
        old_meta, reusable = load_resume_records(result_path, meta_path, protocol_path, identity, rows, config)
    torch, runtime = runtime_preflight(config)
    weights = validate_weights(args.model_path, args.model_manifest, config, prep)
    if old_meta and old_meta.get("runtime"):
        require(runtime_identity(old_meta["runtime"]) == runtime_identity(runtime), "Resume runtime differs from the earlier attempt.")
    if old_meta and old_meta.get("weights"):
        require(old_meta["weights"] == weights, "Resume weight provenance differs from the earlier attempt.")
    if old_meta and old_meta.get("status") == "ok":
        print(json.dumps({"method": args.method, "run_kind": run_kind, "status": "already_completed_verified", "count": len(reusable)}), flush=True)
        return 0
    attempt = 1 if old_meta is None else old_meta.get("attempt_number", 1) + 1
    if old_meta:
        archive = args.output_dir / "attempts" / stem / f"before_attempt_{attempt:03d}"
        archive.mkdir(parents=True, exist_ok=False)
        for path in (result_path, meta_path, protocol_path):
            if path.exists():
                shutil.copy2(path, archive / path.name)
    meta = {**identity, "status": "running", "started_at": utc_now(), "finished_at": None,
            "attempt_number": attempt, "slurm_job_id": os.environ["SLURM_JOB_ID"],
            "inference_started": bool(reusable), "completed_count": len(reusable), "error_count": 0, "error": None,
            "resumed_success_count": len(reusable), "runtime": runtime, "weights": weights}
    if not protocol_path.exists():
        protocol_path.write_bytes(protocol_blob)
    write_result_rows(result_path, rows, reusable)
    write_json(meta_path, meta)
    stage = "model_loading"
    try:
        if len(reusable) == len(rows):
            # A prior process can finish its last row before its final metadata write.
            for key in ("actual_model_config", "actual_generation_config", "effective_method_parameters", "attention_forward_functions"):
                meta[key] = old_meta[key]
        else:
            model, tokenizer, generation = load_model(config, prep, args.method, args.model_path, torch)
            meta["actual_model_config"] = model.config.to_dict()
            meta["actual_generation_config"] = generation.to_dict()
            meta["effective_method_parameters"] = {**config["methods"][args.method],
                                                    "max_capacity_prompt": method_capacity(config, args.method),
                                                    "attn_implementation": attention_backend(config),
                                                    "stored_head_count": stored_head_count(config, args.method, model.config)}
            if args.method == "headkv":
                meta["effective_method_parameters"]["query_head_capacity_table"] = model.model.layers[0].self_attn.config.head_capacity.tolist()
                meta["effective_method_parameters"]["capacity_semantics"] = "Scored history plus the recent window; native KV-head group mean uses ties-to-even rounding."
            meta["attention_forward_functions"] = sorted(set(layer.self_attn.forward.__func__.__module__ + "." + layer.self_attn.forward.__func__.__name__ for layer in model.model.layers))
            if old_meta and reusable:
                for key in ("actual_model_config", "actual_generation_config", "effective_method_parameters", "attention_forward_functions"):
                    require(meta[key] == old_meta.get(key), f"Resume loaded-model settings differ: {key}")
            write_json(meta_path, meta)
            stage = "generation"
            for row in rows:
                if row["id"] in reusable:
                    continue
                record = {"schema_version": 2, "method": args.method, "id": row["id"], "pilot_order": row["pilot_order"],
                          "run_kind": run_kind, "status": "error", "prediction": None, "generated_token_ids": None, "error": None,
                          "input_token_count": row["input_token_count"], "input_token_ids_sha256": row["input_token_ids_sha256"],
                          "protocol_sha256": identity["protocol"]["sha256"], "model_revision": identity["model_revision"],
                          "factory_commit": identity["factory_commit"], "started_at": utc_now(),
                          "attempt_number": attempt, "slurm_job_id": os.environ["SLURM_JOB_ID"]}
                if "evaluation_order" in row:
                    record["evaluation_order"] = row["evaluation_order"]
                meta["inference_started"] = True
                write_json(meta_path, meta)
                try:
                    record.update(execute_record_question(model, tokenizer, generation, row, config, args, torch, stem))
                    record["status"] = "ok"
                except Exception as error:
                    record.update(getattr(error, "pilot_diagnostics", {}))
                    record["error"] = {"type": type(error).__name__, "message": str(error), "stage": "generation_or_measurement"}
                record["finished_at"] = utc_now()
                reusable[row["id"]] = record
                write_result_rows(result_path, rows, reusable)
                meta["completed_count"] = len(reusable)
                meta["error_count"] = sum(item["status"] != "ok" for item in reusable.values())
                write_json(meta_path, meta)
                print(json.dumps({"method": args.method, "run_kind": run_kind, "order": row["pilot_order"], "status": record["status"]}), flush=True)
                gc.collect()
                torch.cuda.empty_cache()
                if record["status"] != "ok":
                    # A failed measurement must not be silently followed by more main answers.
                    raise RuntimeError(f"Stopped at question {row['id']}: {record['error']['message']}")
        meta.update(status="ok", finished_at=utc_now(), result_sha256=file_sha256(result_path), completed_count=len(rows), error_count=0)
        write_json(meta_path, meta)
        return 0
    except Exception as error:
        meta.update(status="error", error={"type": type(error).__name__, "message": str(error), "stage": stage}, finished_at=utc_now())
        write_json(meta_path, meta)
        print(json.dumps({"method": args.method, "status": "error", "error": meta["error"]}), file=sys.stderr)
        return 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "pilot_config.json")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--model-manifest", type=Path, default=ROOT / "model_weights_manifest.json")
    parser.add_argument("--repeat", nargs="?", const="1,5,10", help="Only the frozen repeat subset 1,5,10 is permitted.")
    parser.add_argument("--smoke", action="store_true", help="ICE GPU prerequisite check: shortest frozen question only, separate .smoke artifacts.")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="New calibrated/main protocols only: verify and reuse completed answers.")
    args = parser.parse_args(argv)
    config, prep, rows = validate_artifacts(args.config, args.repeat, args.smoke)
    require(args.method in configured_methods(config), "Requested method is absent from this protocol.")
    is_cpu = cpu_smoke(config)
    if args.validate_only:
        if args.model_path:
            validate_weights(args.model_path, args.model_manifest, config, prep)
        print(json.dumps({"status": "validated_without_inference", "method": args.method, "question_count": len(rows),
                          "input_token_counts": [row["input_token_count"] for row in rows], "config_sha256": file_sha256(args.config)}))
        return 0
    require(args.output_dir is not None and args.model_path is not None, "Execution requires --output-dir and --model-path.")
    if config["protocol_version"] in EXPERIMENT_PROTOCOLS:
        return execute_resumable(args, config, prep, rows)
    require(not args.resume, "Resume is only supported by the calibrated/main protocols.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".smoke" if args.smoke else (".repeat" if args.repeat is not None else "")
    stem = args.method + suffix
    result_path = args.output_dir / (stem + ".jsonl")
    meta_path = args.output_dir / (stem + ".meta.json")
    protocol_path = args.output_dir / (stem + ".protocol.json")
    require(not any(path.exists() for path in (result_path, meta_path, protocol_path)), "Run artifacts already exist; use a new output directory.")
    protocol_bytes = args.config.read_bytes()
    protocol_path.write_bytes(protocol_bytes)
    run_kind = "cpu_smoke" if is_cpu else ("gpu_smoke" if args.smoke else ("repeat" if args.repeat is not None else "initial"))
    meta = {"schema_version": 1, "method": args.method, "run_kind": run_kind, "status": "running",
            "started_at": utc_now(), "inference_started": False, "completed_count": 0, "error": None,
            "requested_ids": [row["id"] for row in rows], "protocol": {"config": config, "sha256": hashlib.sha256(protocol_bytes).hexdigest()},
            "preparation_manifest_sha256": file_sha256(ROOT / config["inputs"]["preparation_manifest_file"]),
            "runner_sha256": file_sha256(__file__), "model_revision": config["model"]["revision"],
            "trace_code_sha256": trace_code_sha256(config),
            "factory_commit": config["sources"]["factory_commit"]}
    write_json(meta_path, meta)
    stage = "runtime_preflight"
    previous_alarm_handler = None
    if is_cpu:
        def method_timeout(signum, frame):
            raise TimeoutError("CPU smoke exceeded the 1800-second per-method limit.")
        previous_alarm_handler = signal.signal(signal.SIGALRM, method_timeout)
        signal.alarm(config["execution"]["cpu_time_limit_seconds_per_method"])
    try:
        torch, runtime = runtime_preflight(config)
        meta["runtime"] = runtime
        stage = "weight_validation"
        meta["weights"] = validate_weights(args.model_path, args.model_manifest, config, prep)
        stage = "model_loading"
        model, tokenizer, generation = load_model(config, prep, args.method, args.model_path, torch)
        meta["actual_model_config"] = model.config.to_dict()
        meta["actual_generation_config"] = generation.to_dict()
        meta["effective_method_parameters"] = {**config["methods"][args.method],
                                                "attn_implementation": attention_backend(config),
                                                "stored_head_count": stored_head_count(config, args.method, model.config)}
        if args.method == "headkv":
            meta["effective_method_parameters"]["query_head_capacity_table"] = model.model.layers[0].self_attn.config.head_capacity.tolist()
            meta["effective_method_parameters"]["capacity_semantics"] = "Factory query-head table uses the nominal budget for past tokens; the recent window is then added. kv_head groups use mean and ties-to-even rounding; input-length clipping applies."
        meta["attention_forward_functions"] = sorted(set(layer.self_attn.forward.__func__.__module__ + "." + layer.self_attn.forward.__func__.__name__ for layer in model.model.layers))
        if attention_backend(config) != "sdpa":
            meta["runtime"]["sdpa_backends_enabled"] = {"note": "Not used: explicit FlashAttention 2 backend."}
        elif is_cpu:
            meta["runtime"]["sdpa_backends_enabled"] = {"note": "CPU SDPA dispatch; CUDA backends do not apply."}
        else:
            meta["runtime"]["sdpa_backends_enabled"] = {"flash": torch.backends.cuda.flash_sdp_enabled(), "memory_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(), "math": torch.backends.cuda.math_sdp_enabled()}
        write_json(meta_path, meta)
        errors = 0
        stage = "generation"
        with result_path.open("x", encoding="utf-8") as stream:
            for row in rows:
                record = {"schema_version": 1, "method": args.method, "id": row["id"], "pilot_order": row["pilot_order"],
                          "run_kind": meta["run_kind"], "status": "error", "prediction": None, "generated_token_ids": None, "error": None,
                          "input_token_count": row["input_token_count"], "input_token_ids_sha256": row["input_token_ids_sha256"],
                          "protocol_sha256": meta["protocol"]["sha256"], "model_revision": config["model"]["revision"],
                          "factory_commit": config["sources"]["factory_commit"], "started_at": utc_now()}
                meta["inference_started"] = True
                write_json(meta_path, meta)
                try:
                    record.update(execute_record_question(model, tokenizer, generation, row, config, args, torch, stem))
                    record["status"] = "ok"
                except Exception as error:
                    errors += 1
                    record.update(getattr(error, "pilot_diagnostics", {}))
                    record["error"] = {"type": type(error).__name__, "message": str(error), "stage": "generation_or_measurement"}
                record["finished_at"] = utc_now()
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                meta["completed_count"] += 1
                meta["error_count"] = errors
                write_json(meta_path, meta)
                print(json.dumps({"method": args.method, "pilot_order": row["pilot_order"], "status": record["status"]}), flush=True)
                gc.collect()
                if not is_cpu:
                    torch.cuda.empty_cache()
        meta["status"] = "partial_error" if errors else "ok"
        meta["finished_at"] = utc_now()
        if is_cpu:
            meta["process_lifetime_peak_rss_bytes"] = process_high_water_rss_bytes()
        write_json(meta_path, meta)
        return 2 if errors else 0
    except Exception as error:
        meta["status"] = "error"
        meta["error"] = {"type": type(error).__name__, "message": str(error), "stage": stage}
        meta["finished_at"] = utc_now()
        if is_cpu:
            meta["process_lifetime_peak_rss_bytes"] = process_high_water_rss_bytes()
        write_json(meta_path, meta)
        print(json.dumps({"status": "error", "method": args.method, "error": meta["error"]}), file=sys.stderr)
        return 2
    finally:
        if is_cpu:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous_alarm_handler)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f"Pilot preparation validation failed: {error}", file=sys.stderr)
        raise SystemExit(2)
