"""Observe pinned Factory KV selection without changing its source or math.

No ML packages are imported until a compressed-method recorder is entered.
Tracing observes *actual* call/return locals. It never reruns a ranking operation.
Trace validation performs read-only gathers/equality checks; their overhead is
included in the instrumented run's elapsed time and GPU peak memory.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys

SCHEMA_VERSION = 1
COMPRESSED_METHODS = {"snapkv", "pyramidkv", "adakv", "headkv"}


def require(condition, message):
    if not condition:
        raise ValueError("KV trace: " + message)


def _plain(value):
    """Detach observations immediately so no prompt K/V is retained by logging."""
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


def validate_head(head, input_length, window_size, compressed=True):
    capacity = head["prefill_capacity"]
    if not compressed:
        require(head["retained_prompt_range"] == [0, input_length], "FullKV range is incomplete")
        require(capacity == input_length, "FullKV capacity is incomplete")
        return
    positions = head["retained_prompt_positions"]
    history = head["historical_positions"]
    recent = head["recent_positions"]
    require(recent == list(range(input_length - window_size, input_length)), "recent-window mapping changed")
    require(positions == history + recent, "cache storage order is inconsistent")
    require(capacity == len(positions), "capacity does not match captured positions")
    require(all(type(index) is int and 0 <= index < input_length - window_size for index in history),
            "historical position is not an original historical token index")
    require(len(set(positions)) == len(positions), "duplicate retained positions within one head")
    scores = head["candidate_scores"]
    selected = head["selected_historical_scores"]
    require(len(scores) == input_length - window_size, "candidate-score axis does not cover prompt history")
    require(all(isinstance(score, (int, float)) and math.isfinite(score) for score in scores), "nonfinite candidate score")
    require(selected == [scores[index] for index in history], "selected scores do not map to captured positions")


class TraceRecorder:
    """Context manager for one model.generate call, followed by export()."""

    def __init__(self, model, method, config, input_length):
        require(method == "FullKV" or method in COMPRESSED_METHODS, "unsupported method")
        require(type(input_length) is int and input_length > 0, "invalid input length")
        self.model = model
        self.method = method
        self.config = config
        self.input_length = input_length
        self.attention_layers = [layer.self_attn for layer in model.model.layers]
        self.layer_count = len(self.attention_layers)
        self.head_count = int(model.config.num_key_value_heads)
        self.query_head_count = int(model.config.num_attention_heads)
        self.window = 0 if method == "FullKV" else int(config["methods"][method]["window_size"])
        require(self.layer_count > 0 and self.head_count > 0, "empty model layout")
        require(self.query_head_count >= self.head_count and self.query_head_count % self.head_count == 0,
                "query heads must form complete native KV-head groups")
        self.layers = {}
        self.handles = []
        self.active_layer = None
        self.calls = {}
        self.previous_profile = None
        self.profile_installed = False
        self.entered = False
        self.finished = False
        self.cuda_verification = []
        self.capture_source = {}
        self.target_codes = {}

    def __enter__(self):
        require(not self.entered, "recorder cannot be entered twice")
        self.entered = True
        if self.method == "FullKV":
            self.layers = {index: {"layer_index": index, "layout": "batch_head_sequence_dim",
                                   "capture": "uncompressed identity range; checked against measured cache",
                                   "heads": [{"kv_head": head, "prefill_capacity": self.input_length,
                                              "retained_prompt_range": [0, self.input_length],
                                              "selection_scores": None}
                                             for head in range(self.head_count)]}
                           for index in range(self.layer_count)}
            return self
        self.torch = importlib.import_module("torch")
        factory = importlib.import_module("pyramidkv.pyramidkv_utils")
        if self.method in ("snapkv", "pyramidkv"):
            self.target_codes[factory._select_topk_kv.__code__] = "uniform_or_layer_budget"
        elif self.method == "adakv":
            self.target_codes[factory.AdaKVCluster.update_kv.__code__] = "adaptive_head_budget"
        else:
            self.target_codes[factory.HeadKVCluster.update_kv.__code__] = "fixed_head_budget"
        source = Path(factory.__file__)
        self.capture_source = {"module": "pyramidkv.pyramidkv_utils", "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                               "functions": [code.co_qualname for code in self.target_codes]}
        self.previous_profile = sys.getprofile()
        require(self.previous_profile is None, "an existing Python profiler would interfere with exact tracing")
        try:
            for index, attention in enumerate(self.attention_layers):
                self.handles.append(attention.register_forward_pre_hook(self._pre_hook(index)))
                self.handles.append(attention.register_forward_hook(self._post_hook(index)))
            sys.setprofile(self._profile)
            self.profile_installed = True
        except BaseException:
            self._cleanup()
            raise
        return self

    def _pre_hook(self, index):
        def hook(module, args):
            if index not in self.layers:
                require(self.active_layer is None, "nested attention-layer capture is unsupported")
                self.active_layer = index
        return hook

    def _post_hook(self, index):
        def hook(module, args, output):
            if self.active_layer == index:
                require(index in self.layers, "no actual selection captured for attention layer " + str(index))
                cluster = getattr(module, "kv_cluster", None)
                if cluster is not None and hasattr(cluster, "head_lens") and cluster.head_lens is not None:
                    lengths = _plain(cluster.head_lens)
                    require(lengths == [head["prefill_capacity"] for head in self.layers[index]["heads"]],
                            "captured head capacities differ from Factory metadata")
                    self.layers[index]["factory_head_lengths"] = lengths
                    self.layers[index]["factory_cu_klen"] = _plain(cluster.cu_klen)
                self.active_layer = None
                if len(self.layers) == self.layer_count:
                    # No selection is performed during this implementation's append-only decode.
                    sys.setprofile(self.previous_profile)
                    self.profile_installed = False
        return hook

    def _profile(self, frame, event, arg):
        kind = self.target_codes.get(frame.f_code)
        if kind is None:
            return
        if event == "call":
            require(self.active_layer is not None, "selection executed outside an observed attention layer")
            local = frame.f_locals
            self.calls[id(frame)] = {"layer": self.active_layer, "kind": kind,
                                     "keys": local["key_states"], "values": local["value_states"]}
        elif event == "return":
            entry = self.calls.pop(id(frame), None)
            require(entry is not None, "selection return lacks corresponding call")
            # A Python 'return' profile event also occurs during exception unwinding.
            if arg is None:
                return
            self._capture(entry, frame.f_locals, arg)

    def _capture(self, entry, local, returned):
        torch = self.torch
        keys, values = entry["keys"], entry["values"]
        layer = entry["layer"]
        require(layer not in self.layers, "multiple prefill selections for one layer")
        require(len(keys.shape) == 4 and tuple(keys.shape[:3]) == (1, self.head_count, self.input_length),
                "unexpected original native-KV shape")
        require(tuple(values.shape) == tuple(keys.shape), "original K/V shapes differ")
        require(isinstance(returned, tuple) and len(returned) == 2, "selection output is not a K/V pair")
        require(self.input_length > self.window, "input is too short for configured window")
        if entry["kind"] == "uniform_or_layer_budget":
            require(local.get("merge") is None, "merged K/V has no simple position mapping")
            require(int(local["window_size"]) == self.window, "actual selection window differs from protocol")
            expanded = local["indices"]
            require(len(expanded.shape) == 4, "unexpected selected index shape")
            index_tensors = [expanded[0, head, :, 0] for head in range(self.head_count)]
            scores = local["attn_cache"]
            allocation = {"mode": "uniform" if self.method == "snapkv" else "layer_schedule",
                          "historical_capacity": int(local["capacity"])}
        else:
            cluster = local["self"]
            require(int(cluster.window_size) == self.window, "window differs from protocol")
            scores = local["attn_score"]
            ranks = local.get("sorted_attn_score_indices")
            require(ranks is not None and len(ranks) == self.head_count, "adaptive/fixed ranking not captured")
            if entry["kind"] == "adaptive_head_budget":
                capacities = local["head_adaptive_capacity"][0]
                winners = _plain(local["sorted_indices"])[0]
                raw_counts = [winners.count(head) for head in range(self.head_count)]
                allocation = {"mode": "input_adaptive_within_layer", "base_historical_capacity": int(cluster.base_capacity),
                              "floor_ratio": float(cluster.floor_ratio), "floor_capacity": int(cluster.floor_capacity),
                              "normalize": bool(cluster.normalize),
                              "normalization_ratio_per_head": [row[0] for row in _plain(local["ratio_weight"])[0]] if cluster.normalize else None,
                              "winning_head_ids_before_floor": winners, "counts_before_floor": raw_counts,
                              "counts_after_floor_and_round": _plain(capacities),
                              "rule": "round(raw_count * (1-floor_ratio) + floor_capacity); ties-to-even rounding",
                              "global_competition_scores": "per-head candidate_scores multiplied by normalization ratio; ranked within head before head competition"}
            else:
                capacities = local["head_capacity_row"]
                allocation = {"mode": "fixed_importance_table", "head_capacity_row_after_gqa_mean_and_round": _plain(capacities),
                              "query_head_capacity_row": _plain(cluster.head_adaptive_capacity[cluster.layer_idx]),
                              "gqa_score_agg": str(cluster.gqa_score_agg),
                              "rule": "query-head capacity grouped by native KV head, mean then ties-to-even round; historical length clipped by available positions"}
            index_tensors = [ranks[head][0, 0, :int(capacities[head])] for head in range(self.head_count)]
        require(tuple(scores.shape) == (1, self.head_count, self.input_length - self.window), "unexpected score tensor shape")
        score_rows = _plain(scores)[0]
        position_rows = [_plain(indices) for indices in index_tensors]
        expected_keys, expected_values = [], []
        for head, positions in enumerate(index_tensors):
            index = positions.reshape(1, 1, -1, 1).expand(1, 1, -1, keys.shape[-1])
            k = torch.cat([keys[:, head:head + 1, :, :].gather(2, index), keys[:, head:head + 1, -self.window:, :]], dim=2)
            v = torch.cat([values[:, head:head + 1, :, :].gather(2, index), values[:, head:head + 1, -self.window:, :]], dim=2)
            expected_keys.append(k if entry["kind"] == "uniform_or_layer_budget" else k.reshape(-1, keys.shape[-1]))
            expected_values.append(v if entry["kind"] == "uniform_or_layer_budget" else v.reshape(-1, keys.shape[-1]))
        concat_dim = 1 if entry["kind"] == "uniform_or_layer_budget" else 0
        require(torch.equal(torch.cat(expected_keys, dim=concat_dim), returned[0]), "captured positions do not reconstruct actual returned K")
        require(torch.equal(torch.cat(expected_values, dim=concat_dim), returned[1]), "captured positions do not reconstruct actual returned V")
        recent = list(range(self.input_length - self.window, self.input_length))
        heads = []
        for head, positions in enumerate(position_rows):
            item = {"kv_head": head, "prefill_capacity": len(positions) + self.window,
                    "historical_positions": positions, "recent_positions": recent,
                    "retained_prompt_positions": positions + recent,
                    "candidate_scores": score_rows[head],
                    "selected_historical_scores": [score_rows[head][position] for position in positions]}
            validate_head(item, self.input_length, self.window)
            heads.append(item)
        self.layers[layer] = {"layer_index": layer,
                              "layout": "batch_head_sequence_dim" if entry["kind"] == "uniform_or_layer_budget" else "flattened_variable_head_lengths",
                              "capture": entry["kind"], "actual_kv_gather_verified": True,
                              "score_stage": "GQA mean aggregation, then configured pooling, before top-k selection",
                              "score_reduction": "sum over observation window" if self.method in ("snapkv", "pyramidkv") else "mean over observation window",
                              "candidate_position_range": [0, self.input_length - self.window],
                              "allocation": allocation, "heads": heads}

    def _cleanup(self):
        if self.profile_installed:
            sys.setprofile(self.previous_profile)
            self.profile_installed = False
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.calls.clear()
        self.active_layer = None

    def __exit__(self, exc_type, exc, traceback):
        self._cleanup()
        if exc_type is None:
            require(set(self.layers) == set(range(self.layer_count)), "not all layers were captured")
            self.finished = True
        return False

    def validate_cache(self, snapshot):
        """Match trace lengths with the runner's real prefill snapshot."""
        require(self.finished, "cache validation requires successful generate completion")
        layers = snapshot["layers"]
        require(len(layers) == self.layer_count, "measured cache layer count differs")
        for index, measured in enumerate(layers):
            require(measured["layer_index"] == index, "measured layers are not ordered")
            expected = [head["prefill_capacity"] for head in self.layers[index]["heads"]]
            require(measured["head_lengths"] == expected, "measured cache lengths differ from captured positions")
        self.cache_validated = True
        return {"status": "passed", "layer_count": self.layer_count}

    def export(self, path, generated_token_ids, identity=None):
        require(self.finished, "export requires a successfully completed recorder context")
        require(getattr(self, "cache_validated", False), "prefill cache lengths must be checked before export")
        require(isinstance(generated_token_ids, list) and generated_token_ids
                and all(type(token) is int and token >= 0 for token in generated_token_ids), "invalid generated token IDs")
        for layer in self.layers.values():
            for head in layer["heads"]:
                validate_head(head, self.input_length, self.window, self.method != "FullKV")
        appended = [{"position": self.input_length + index, "generated_token_index": index, "token_id": token}
                    for index, token in enumerate(generated_token_ids[:-1])]
        count = sum(head["prefill_capacity"] for layer in self.layers.values() for head in layer["heads"])
        payload = {"schema_version": SCHEMA_VERSION, "status": "passed", "method": self.method, "identity": identity,
                   "input_length": self.input_length, "input_token_count": self.input_length,
                   "layer_count": self.layer_count, "stored_head_count": self.head_count,
                   "query_head_count": self.query_head_count, "window_size": self.window, "capture_source": self.capture_source,
                   "position_semantics": "Zero-based index in the exact final model input, including chat-template tokens. Stored order is historical selection order, recent window, then decode additions.",
                   "prefill_selection_reused_during_decode": True, "decode_eviction": False,
                   "generated_token_ids": generated_token_ids, "decode_appended_positions": appended,
                   "last_generated_token_has_no_cached_kv": True,
                   "retained_prompt_positions": count, "cache_length_validation": "passed",
                   "measurement_limitations": "Read-only trace gathering and validation add time and temporary allocations; elapsed time and GPU peaks are not directly comparable with uninstrumented measurements. No full attention matrix or K/V values are persisted. Retention alone is not causal proof.",
                   "layers": [self.layers[index] for index in range(self.layer_count)]}
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        compressed = gzip.compress(raw, compresslevel=6, mtime=0)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_bytes(compressed)
        temporary.replace(path)
        return {"status": "passed", "schema_version": SCHEMA_VERSION, "path": str(path),
                "sha256": hashlib.sha256(compressed).hexdigest(), "bytes": len(compressed),
                "layer_count": self.layer_count, "stored_head_count": self.head_count,
                "retained_prompt_positions": count, "decode_appended_positions_per_head": len(appended),
                "actual_kv_gather_verified": self.method != "FullKV", "cache_length_validation": "passed"}


def validate_trace_file(path, expected_input_length=None, expected_method=None, expected_identity=None,
                        expected_generated_token_ids=None, expected_cache=None):
    """Read/validate a saved trace with the standard library; return its payload.

    File digest must also be checked against the corresponding immutable result
    metadata by the caller. This validates structure and mathematical identities,
    not evidence-span semantics or causal interpretations.
    """
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        payload = json.load(stream)
    require(payload.get('schema_version') == SCHEMA_VERSION and payload.get('status') == 'passed', 'unsupported/incomplete saved trace')
    method = payload['method']
    require(method == 'FullKV' or method in COMPRESSED_METHODS, 'unsupported saved method')
    length = payload['input_length']
    require(type(length) is int and length > 0 and payload['input_token_count'] == length, 'saved input length mismatch')
    if expected_input_length is not None:
        require(length == expected_input_length, 'saved trace has another input length')
    if expected_method is not None:
        require(method == expected_method, 'saved trace has another method')
    if expected_identity is not None:
        require(payload['identity'] == expected_identity, 'saved trace has another question/input identity')
    tokens = payload['generated_token_ids']
    require(isinstance(tokens, list) and tokens and all(type(token) is int and token >= 0 for token in tokens), 'saved generated IDs invalid')
    if expected_generated_token_ids is not None:
        require(tokens == expected_generated_token_ids, 'saved trace has another generated token sequence')
    expected_appended = [{'position': length + index, 'generated_token_index': index, 'token_id': token}
                         for index, token in enumerate(tokens[:-1])]
    require(payload['decode_appended_positions'] == expected_appended, 'decode position mapping mismatch')
    require(payload['decode_eviction'] is False and payload['prefill_selection_reused_during_decode'] is True
            and payload['last_generated_token_has_no_cached_kv'] is True, 'unsupported decode mapping semantics')
    require(payload['cache_length_validation'] == 'passed', 'missing measured-cache validation')
    layers = payload['layers']
    layer_count, heads = payload['layer_count'], payload['stored_head_count']
    require(type(layer_count) is int and layer_count > 0 and type(heads) is int and heads > 0, 'invalid saved model layout')
    query_heads = payload['query_head_count']
    require(type(query_heads) is int and query_heads >= heads and query_heads % heads == 0,
            'invalid saved query/native-KV grouping')
    require([layer['layer_index'] for layer in layers] == list(range(layer_count)), 'saved layers are incomplete/unordered')
    window = payload['window_size']
    require(type(window) is int and (window == 0 if method == 'FullKV' else 0 < window < length), 'invalid saved window')
    total = 0
    for layer in layers:
        require([head['kv_head'] for head in layer['heads']] == list(range(heads)), 'saved heads are incomplete/unordered')
        for head in layer['heads']:
            validate_head(head, length, window, method != 'FullKV')
            total += head['prefill_capacity']
        if method != 'FullKV':
            require(layer['actual_kv_gather_verified'] is True, 'missing actual K/V gather verification')
            require(layer['candidate_position_range'] == [0, length - window], 'candidate range mismatch')
            allocation = layer['allocation']
            allocated = [len(head['historical_positions']) for head in layer['heads']]
            if method in ('snapkv', 'pyramidkv'):
                require(all(count == allocation['historical_capacity'] for count in allocated), 'uniform/layer capacity mismatch')
            elif method == 'adakv':
                winners = allocation['winning_head_ids_before_floor']
                require(all(type(head) is int and 0 <= head < heads for head in winners), 'invalid Ada winning head IDs')
                require(len(winners) == heads * allocation['base_historical_capacity'], 'Ada competition budget mismatch')
                counts = [winners.count(head) for head in range(heads)]
                require(counts == allocation['counts_before_floor'], 'Ada pre-floor counts mismatch')
                ratio = allocation['floor_ratio']
                floor = allocation['floor_capacity']
                require(math.isfinite(ratio) and 0 <= ratio <= 1, 'invalid Ada floor ratio')
                require(floor == int(allocation['base_historical_capacity'] * ratio), 'Ada floor-capacity mismatch')
                capacities = [round(count * (1 - ratio) + floor) for count in counts]
                require(capacities == allocation['counts_after_floor_and_round'], 'Ada floor/round formula mismatch')
                require(allocated == [min(cap, length - window) for cap in capacities], 'Ada retained count mismatch')
                norm = allocation['normalization_ratio_per_head']
                require((not allocation['normalize'] and norm is None) or
                        (allocation['normalize'] and len(norm) == heads and all(math.isfinite(value) and value >= 0 for value in norm)),
                        'Ada normalization metadata invalid')
            else:
                capacities = allocation['head_capacity_row_after_gqa_mean_and_round']
                query_capacities = allocation['query_head_capacity_row']
                require(len(query_capacities) == query_heads and
                        all(type(cap) is int and cap >= 0 for cap in query_capacities),
                        'HeadKV query-head capacity table invalid')
                groups = query_heads // heads
                reduced = [round(sum(query_capacities[index:index + groups]) / groups)
                           for index in range(0, query_heads, groups)]
                require(capacities == reduced, 'HeadKV query-to-KV capacity reduction mismatch')
                require(len(capacities) == heads and allocated == [min(cap, length - window) for cap in capacities],
                        'HeadKV retained count differs from fixed allocation')
            if 'factory_head_lengths' in layer:
                lengths = [head['prefill_capacity'] for head in layer['heads']]
                cumulative = [0]
                for count in lengths:
                    cumulative.append(cumulative[-1] + count)
                require(layer['factory_head_lengths'] == lengths and layer['factory_cu_klen'] == cumulative,
                        'saved Factory ragged-cache metadata differs from retained positions')
        if expected_cache is not None:
            measured = expected_cache['layers'][layer['layer_index']]
            require(measured['layer_index'] == layer['layer_index'], 'measured layer identity mismatch')
            require(measured['head_lengths'] == [head['prefill_capacity'] for head in layer['heads']], 'saved trace/measured cache lengths mismatch')
    if expected_cache is not None:
        require(len(expected_cache['layers']) == layer_count, 'measured cache layer count mismatch')
    require(payload['retained_prompt_positions'] == total, 'saved retained position total mismatch')
    return payload
