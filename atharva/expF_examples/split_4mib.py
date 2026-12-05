#!/usr/bin/env python3
"""Experiment F, HotpotQA at 4 MiB: the same 29 frozen inputs as expF_hotpotqa_20261202, Experiment B's 4 MiB budget.

At 16 MiB no HotpotQA input separates the methods (all four correct on all 19 FullKV-correct inputs),
so the medium and hard groups were empty. This run changes only the budget and the per-head capacities,
copied from Experiment B's config_4mib.json (SnapKV/Ada 32, PyramidKV 20, HeadKV-R2 24; Ada byte target
4,089,344 with 2% tolerance). Inputs, token IDs, input maps, prompt and generation settings are unchanged.

Usage (on ICE, from ~/bdsa-expF): python expF/split_4mib.py ~/bdsa-expB/expB/config_4mib.json
Writes expF/config_hotpotqa4.json (run_id expF_hotpotqa4_20261205) and workspace/runs/expF_hotpotqa4_20261205/.
Then: sbatch --export=ALL,TASK=hotpotqa4 -t 1:30:00 expF/expF_task.sbatch
"""
import copy, hashlib, json, shutil, sys
from pathlib import Path

SRC = Path("workspace/runs/expF_hotpotqa_20261202")
RID = "expF_hotpotqa4_20261205"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

base = json.loads(Path("expF/config_hotpotqa.json").read_text())
b4 = json.loads(Path(sys.argv[1]).read_text())
cfg = copy.deepcopy(base)
cfg["compression_common"]["prefill_kv_target_bytes"] = b4["compression_common"]["prefill_kv_target_bytes"]
for m in ("snapkv", "pyramidkv", "adakv", "headkv"):
    cfg["methods"][m] = copy.deepcopy(b4["methods"][m])
cfg["experiment_a"] = dict(base["experiment_a"], run_id=RID)
cfg["experiment_f_note"] = "HotpotQA inputs of expF_hotpotqa_20261202 at Experiment B's 4 MiB budget and capacities"
# Only the budget, method capacities and run id may differ from the 16 MiB config.
for k in cfg:
    if k not in ("compression_common", "methods", "experiment_a", "experiment_f_note") and cfg[k] != base[k]:
        raise SystemExit(f"unexpected difference in {k}")
cpath = Path("expF/config_hotpotqa4.json")
cpath.write_text(json.dumps(cfg, indent=2) + "\n")

run = Path("workspace/runs") / RID
run.mkdir(parents=True)
shutil.copy(SRC / "inputs.jsonl", run / "inputs.jsonl")
shutil.copytree(SRC / "input_maps", run / "input_maps")
prep = json.loads((SRC / "preparation.json").read_text())
prep.update(run_id=RID, config_sha256=sha(cpath), derived_from_run=SRC.name,
            derived_note="Same frozen inputs and token IDs as expF_hotpotqa_20261202; only budget and capacities differ (4 MiB)")
if prep["inputs_sha256"] != sha(run / "inputs.jsonl"):
    raise SystemExit("inputs hash differs")
(run / "preparation.json").write_text(json.dumps(prep, indent=1) + "\n")
print(RID, prep["input_count"], {m: cfg["methods"][m]["max_capacity_prompt"] for m in ("snapkv", "pyramidkv", "adakv", "headkv")})
