#!/usr/bin/env python3
"""Split the frozen Experiment F inputs into one run per task (shorter Slurm jobs, same inputs and settings).

Usage (on ICE, from ~/bdsa-expF): python split_runs.py
Writes expF/config_<task>.json (run_id expF_<task>_20261202) and workspace/runs/expF_<task>_20261202/
with the task's rows of inputs.jsonl (unchanged bytes), its input maps, and an updated preparation.json.
"""
import hashlib, json, shutil
from pathlib import Path

SRC = Path("workspace/runs/expF_examples_20261202")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
lines = [l for l in (SRC / "inputs.jsonl").read_bytes().split(b"\n") if l.strip()]
prep0 = json.loads((SRC / "preparation.json").read_text())
base = json.loads(Path("expF/config_16mib.json").read_text())
for task in ("hotpotqa", "qasper", "multi_news", "lcc"):
    rid = f"expF_{task.replace('_', '')}_20261202"
    cfg = dict(base); cfg["experiment_a"] = dict(base["experiment_a"], run_id=rid)
    cpath = Path(f"expF/config_{task}.json"); cpath.write_text(json.dumps(cfg, indent=2) + "\n")
    run = Path("workspace/runs") / rid; run.mkdir(parents=True)
    mine = [l for l in lines if json.loads(l)["task"] == task]
    (run / "inputs.jsonl").write_bytes(b"\n".join(mine) + b"\n")
    (run / "input_maps").mkdir()
    ids = [json.loads(l)["id"] for l in mine]
    for i in ids:
        shutil.copy(SRC / "input_maps" / f"{i}.json.gz", run / "input_maps" / f"{i}.json.gz")
    man = json.loads((SRC / "input_maps/manifest.json").read_text())
    man.update(question_count=len(ids), ordered_ids=ids, files={k: v for k, v in man["files"].items() if v["question_id"] in ids})
    (run / "input_maps/manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    prep = dict(prep0, run_id=rid, input_count=len(ids), selected_ids=ids, config_sha256=sha(cpath),
                inputs_sha256=sha(run / "inputs.jsonl"), input_maps_manifest_sha256=sha(run / "input_maps/manifest.json"),
                split_from="expF_examples_20261202")
    (run / "preparation.json").write_text(json.dumps(prep, indent=1) + "\n")
    print(task, rid, len(ids))
