#!/usr/bin/env python3
"""Compute per-question capacity settings for the Experiment 2 budget sweep.

Standard library only. For each question, level and compressed method, write the
capacity setting whose predicted prefill K/V bytes come closest to SnapKV's at
that level. Predictions use the frozen runner's own length formulas.

    python3 sweep_capacity.py --workspace ../../main/workspace --output capacity_table.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import types
from pathlib import Path

LEVELS = (("50", 0.50), ("25", 0.25), ("10", 0.10), ("5", 0.05), ("2.5", 0.025), ("1", 0.01))
METHODS = ("snapkv", "pyramidkv", "adakv", "headkv")
LAYERS, QUERY_HEADS, KV_HEADS, HEAD_DIM = 32, 32, 8, 128
BYTES_PER_ROW = 2 * HEAD_DIM * 2  # K and V, BF16, one head and one position
TOLERANCE = 0.005


def load_runner(workspace: Path):
    sys.path.insert(0, str(workspace.resolve()))
    import run_pilot  # noqa: E402  (stdlib-only at import time)
    return run_pilot


def snap_rows(fraction: float, length: int) -> int:
    """Rows per head, the recent window included; round half up."""
    return int(math.floor(fraction * length + 0.5))


class Predictor:
    def __init__(self, rp, config):
        self.rp = rp
        self.config = json.loads(json.dumps(config))
        self.model = types.SimpleNamespace(num_hidden_layers=LAYERS, num_attention_heads=QUERY_HEADS,
                                           num_key_value_heads=KV_HEADS)
        scores = rp.load_head_scores(self.config, LAYERS, QUERY_HEADS)
        means = [sum(values) / len(values) for values in scores]
        total = sum(means)
        self.normalized = [value / total for value in means]
        self.window = self.config["methods"]["snapkv"]["window_size"]

    def head_table(self, capacity: int):
        """Pure-Python mirror of run_pilot.head_capacity_table (float64, ties-to-even)."""
        beta = self.config["methods"]["headkv"]["head_beta"]
        pool = (capacity // beta) * LAYERS * QUERY_HEADS
        minimum = capacity - capacity // beta
        return [[round(self.normalized[layer * QUERY_HEADS + head] * pool + minimum) for head in range(QUERY_HEADS)]
                for layer in range(LAYERS)]

    def rows(self, method: str, length: int, capacity: int) -> int:
        """Total stored rows over all layers and KV heads after prefill."""
        self.config["methods"][method]["max_capacity_prompt"] = capacity
        if method == "headkv":
            lengths = self.rp.headkv_expected_lengths(self.config, self.model, length, self.head_table(capacity))
            return sum(map(sum, lengths))
        return sum(self.rp.expected_lengths(self.config, method, length, LAYERS)) * KV_HEADS

    def best(self, method: str, length: int, target_rows: int):
        """Smallest absolute deviation; ties go to the smaller capacity."""
        low, high = self.window + 1, length - 1
        lo, hi = low, high
        while lo < hi:  # first capacity whose rows reach the target (rows are nondecreasing in practice)
            mid = (lo + hi) // 2
            if self.rows(method, length, mid) >= target_rows:
                hi = mid
            else:
                lo = mid + 1
        best = None
        for capacity in range(max(low, lo - 64), min(high, lo + 64) + 1):
            deviation = self.rows(method, length, capacity) / target_rows - 1
            key = (abs(deviation), capacity)
            if best is None or key < best[0]:
                best = (key, capacity, deviation)
        return best[1], best[2]


def build(workspace: Path):
    rp = load_runner(workspace)
    config_path = workspace / "ice/main_config.json"
    config = rp.load_json(config_path)
    inputs = [json.loads(line) for line in (workspace / config["inputs"]["main_input_tokens_file"]).read_text().splitlines()]
    predictor = Predictor(rp, config)
    for method, fixed in (("pyramidkv", 117), ("headkv", 120)):
        # The completed 16 MiB run: 128 SnapKV rows. The formulas must give back its settings.
        capacity, deviation = predictor.best(method, 5000, LAYERS * KV_HEADS * 128)
        rp.require(capacity == fixed, f"{method}: solver gives {capacity} at 16 MiB, completed run used {fixed}.")
    questions = {}
    for row in inputs:
        length = row["input_token_count"]
        levels = {}
        for label, fraction in LEVELS:
            c = snap_rows(fraction, length)
            rp.require(predictor.window < c < length, "Level gives an invalid SnapKV capacity.")
            target_rows = LAYERS * KV_HEADS * c
            cells = {}
            for method in METHODS:
                if method in ("snapkv", "adakv"):
                    capacity, deviation = c, 0.0  # Ada keeps SnapKV's per-layer total, up to head rounding
                else:
                    capacity, deviation = predictor.best(method, length, target_rows)
                cells[method] = {"capacity": capacity, "predicted_rows": round(target_rows * (1 + deviation)),
                                 "predicted_bytes": round(target_rows * (1 + deviation)) * BYTES_PER_ROW,
                                 "deviation": deviation, "matched": abs(deviation) <= TOLERANCE}
            levels[label] = {"fraction": fraction, "snap_rows_per_head": c,
                             "target_bytes": target_rows * BYTES_PER_ROW, "methods": cells}
        questions[row["id"]] = {"evaluation_order": row["evaluation_order"], "input_token_count": length, "levels": levels}
    return {"schema_version": 1, "experiment": "exp2_budget_sweep",
            "levels": [label for label, _ in LEVELS], "methods": list(METHODS),
            "rule": "SnapKV rows per head = floor(fraction * input_tokens + 0.5), window included. "
                    "Target bytes = 32 layers * 8 KV heads * rows * 512 bytes. AdaKV uses the SnapKV setting. "
                    "PyramidKV and HeadKV use the capacity with the smallest absolute byte deviation (ties: smaller).",
            "tolerance": TOLERANCE,
            "sources": {"main_config.json": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                        "run_pilot.py": rp.file_sha256(workspace / "run_pilot.py"),
                        "main_inputs.jsonl": rp.file_sha256(workspace / config["inputs"]["main_input_tokens_file"])},
            "questions": questions}


def summary(table):
    out = {}
    for label in table["levels"]:
        for method in table["methods"]:
            cells = [q["levels"][label]["methods"][method] for q in table["questions"].values()]
            out[f"{method}@{label}"] = {"unmatched": sum(not c["matched"] for c in cells),
                                        "worst_abs_deviation": max(abs(c["deviation"]) for c in cells)}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    table = build(args.workspace)
    args.output.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    print(json.dumps(summary(table), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
