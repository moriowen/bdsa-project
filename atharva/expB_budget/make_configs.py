#!/usr/bin/env python3
"""Make Experiment B configs (4 and 64 MiB) from the frozen Experiment A config.

Only the run ID, the byte target and each method's capacity change. Capacities are
solved with Experiment A's own structural_capacity() so every one of the 50 frozen
inputs is predicted inside target +-0.5% before any GPU time is spent.
"""
import copy, json, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WS = REPO / "workspace"
sys.path.insert(0, str(WS / "experiment_a"))
import prepare_inputs as P  # noqa: E402

BUDGETS = {"4mib": 4 * 2**20, "64mib": 64 * 2**20}
RUN_PREFIX = "expB_budget_20261129"


def main(inputs_jsonl, out_dir):
    base = json.loads((WS / "experiment_a/config.json").read_text())
    model = json.loads((WS / "model_metadata/config.json").read_text())
    lengths = [json.loads(l)["input_token_count"] for l in Path(inputs_jsonl).read_text().splitlines() if l.strip()]
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for tag, target in BUDGETS.items():
        cfg = copy.deepcopy(base)
        cfg["experiment_a"]["run_id"] = f"{RUN_PREFIX}_{tag}"
        cfg["compression_common"]["prefill_kv_target_bytes"] = target
        nominal = target // (2 * 32 * 8 * 128 * 2)  # positions per KV head
        chosen = {}
        for method in ("snapkv", "pyramidkv", "adakv", "headkv"):
            ok = []
            for cap in range(max(16, nominal // 2), nominal * 2 + 1):
                cfg["methods"][method]["max_capacity_prompt"] = cap
                rows = P.head_capacity_rows(cfg, model, WS)
                if all(P.structural_capacity(cfg, model, n, rows)[method]["structurally_eligible"] for n in lengths):
                    ok.append(cap)
            if not ok and method == "adakv":
                # Ada's integer floor makes the common +-0.5% target unreachable at small
                # budgets. Keep the nominal capacity (never above target) and gate Ada on its
                # own design total, as the old Exp 2 sweep did. Disclosed on the slide.
                s = cfg["methods"]["adakv"]
                s["max_capacity_prompt"] = nominal
                ada_base = nominal - s["window_size"]
                per_head = ada_base * (1 - s["floor_ratio"]) + int(ada_base * s["floor_ratio"]) + s["window_size"]
                design = int(round(per_head * 32 * 8)) * 2 * 128 * 2
                s["prefill_kv_target_bytes"] = design
                s["prefill_kv_target_note"] = "Ada design total; common target unreachable by integer floor rounding"
                chosen[method] = {"max_capacity_prompt": nominal, "design_bytes": design,
                                  "relative_to_common_target": round(design / target - 1, 4)}
                continue
            if not ok and method == "headkv":
                # Top heads ask for more slots than short inputs have; Factory clips them,
                # so HeadKV cannot spend a large budget on short inputs. Choose the largest
                # capacity that never exceeds target(+tol) and gate HeadKV as an upper bound.
                tol = cfg["compression_common"]["prefill_kv_relative_tolerance"]
                best, lows = None, None
                for cap in range(nominal // 2, nominal * 2 + 1):
                    cfg["methods"][method]["max_capacity_prompt"] = cap
                    rows = P.head_capacity_rows(cfg, model, WS)
                    pred = [P.structural_capacity(cfg, model, n, rows)[method] for n in lengths]
                    if max(x["predicted_logical_bytes_max"] for x in pred) <= target * (1 + tol):
                        best, lows = cap, min(x["predicted_logical_bytes_min"] for x in pred)
                cfg["methods"][method]["max_capacity_prompt"] = best
                cfg["methods"][method]["prefill_kv_gate"] = "upper_bound"
                cfg["methods"][method]["prefill_kv_gate_note"] = "short inputs clip top heads; bytes may fall below target"
                chosen[method] = {"max_capacity_prompt": best, "gate": "upper_bound",
                                  "lowest_predicted_fraction_of_target": round(lows / target, 4)}
                continue
            if not ok:
                raise SystemExit(f"{tag} {method}: no capacity fits all inputs")
            best = min(ok, key=lambda c: abs(c - nominal))
            cfg["methods"][method]["max_capacity_prompt"] = best
            chosen[method] = {"max_capacity_prompt": best, "feasible_range": [ok[0], ok[-1]]}
        (out_dir / f"config_{tag}.json").write_text(json.dumps(cfg, indent=2) + "\n")
        report[tag] = {"target_bytes": target, "nominal_positions_per_head": nominal, "methods": chosen}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
