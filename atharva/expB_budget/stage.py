#!/usr/bin/env python3
"""Build the Experiment B staging folder (copy to ICE with rsync).

Layout produced under <dest>:
  workspace/                Experiment A source copy; run_worker.py patched (see PATCHES)
  workspace/source_manifest_expB.json
  expB/                     configs, job script, weight fetcher, scorer
  workspace/runs/<run_id>/  inputs.jsonl, input_maps/, preparation.json (config hash updated)

Experiment A's frozen workspace in the repo is not modified.
Usage: python3 stage.py <expA_run_dir> <dest>
"""
import hashlib, json, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TAGS = ("4mib", "64mib")

PATCHES = [
    # 1. Accept a list of A100 models (record the actual one), not only Exp A's single card.
    ('    pilot.require(runtime["gpu_name"] == config["initial_environment_target"]["allocated_gpu_model"], "GPU model differs")\n'
     '    pilot.require(runtime["gpu_total_memory_bytes"] == config["initial_environment_target"]["gpu_vram"], "GPU capacity differs")\n',
     '    allowed = config["initial_environment_target"].get("allowed_gpu_models") or [config["initial_environment_target"]["allocated_gpu_model"]]\n'
     '    pilot.require(runtime["gpu_name"] in allowed, "GPU model differs")\n'),
    # 2. Per-method byte target, tolerance and upper-bound gate (Ada 4 MiB, HeadKV 64 MiB).
    ('    target = config["compression_common"]["prefill_kv_target_bytes"]\n'
     '    tolerance = config["compression_common"]["prefill_kv_relative_tolerance"]\n'
     '    for name in ("logical_bytes", "unique_tensor_storage_bytes"):\n'
     '        value = snapshot.get(name)\n'
     '        if type(value) is not int or abs(value - target) > target * tolerance:\n',
     '    setting = config["methods"].get(method, {})\n'
     '    target = setting.get("prefill_kv_target_bytes", config["compression_common"]["prefill_kv_target_bytes"])\n'
     '    tolerance = setting.get("prefill_kv_relative_tolerance", config["compression_common"]["prefill_kv_relative_tolerance"])\n'
     '    upper_only = setting.get("prefill_kv_gate") == "upper_bound"\n'
     '    for name in ("logical_bytes", "unique_tensor_storage_bytes"):\n'
     '        value = snapshot.get(name)\n'
     '        if type(value) is not int or (value > target * (1 + tolerance) if upper_only else abs(value - target) > target * tolerance):\n'),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(expa_run, dest):
    expa_run, dest = Path(expa_run), Path(dest)
    if dest.exists():
        raise SystemExit(f"{dest} exists; remove it first")
    ws = dest / "workspace"
    shutil.copytree(REPO / "workspace", ws, ignore=shutil.ignore_patterns("__pycache__", ".venv*", "runs"))
    worker = ws / "experiment_a/run_worker.py"
    text = worker.read_text()
    for old, new in PATCHES:
        if text.count(old) != 1:
            raise SystemExit("patch anchor not found exactly once")
        text = text.replace(old, new)
    worker.write_text(text)
    manifest = json.loads((ws / "experiment_a/source_manifest.json").read_text())
    dropped = []
    for rel in list(manifest["files"]):
        if (ws / rel).is_file():
            manifest["files"][rel] = sha(ws / rel)
        else:  # e.g. macOS .DS_Store listed by Exp A but not tracked in Git
            dropped.append(rel); del manifest["files"][rel]
    manifest["dropped_untracked_files"] = dropped
    manifest["run_id"] = "expB_budget_20261129"
    manifest["note"] = "Experiment A sources; experiment_a/run_worker.py patched for per-method gates and A100 list"
    (ws / "source_manifest_expB.json").write_text(json.dumps(manifest, indent=2) + "\n")
    exp = dest / "expB"
    exp.mkdir()
    for name in ("fetch_weights.py", "expB.sbatch", "score_expB.py", "capacity_report.json", *[f"config_{t}.json" for t in TAGS]):
        shutil.copy(HERE / name, exp / name)
    prep_a = json.loads((expa_run / "preparation.json").read_text())
    for tag in TAGS:
        cfg = exp / f"config_{tag}.json"
        run_id = json.loads(cfg.read_text())["experiment_a"]["run_id"]
        run = ws / "runs" / run_id
        run.mkdir(parents=True)
        shutil.copy(expa_run / "inputs.jsonl", run / "inputs.jsonl")
        shutil.copytree(expa_run / "input_maps", run / "input_maps")
        prep = dict(prep_a, config_sha256=sha(cfg), derived_from_run="expA_128_20261125_v1",
                    derived_note="Same frozen inputs and token IDs as Experiment A; only budget and capacities differ")
        if prep["inputs_sha256"] != sha(run / "inputs.jsonl"):
            raise SystemExit("inputs hash differs from Experiment A preparation")
        (run / "preparation.json").write_text(json.dumps(prep, indent=2) + "\n")
    print(json.dumps({"dest": str(dest), "runs": [p.name for p in (ws / "runs").iterdir()]}))


if __name__ == "__main__":
    main(*sys.argv[1:])
