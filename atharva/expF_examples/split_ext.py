#!/usr/bin/env python3
"""Experiment F extension: the next eligible inputs (same SHA-256 order) for tasks that lacked examples.

Usage (on ICE, from ~/bdsa-expF), after prep_expF.py --per-task 100 --run-dir workspace/runs/expF_ext100_20261203:
  python expF/split_ext.py qasper lcc
Writes expF/config_<task>2.json (run_id expF_<task>2_20261203) and workspace/runs/expF_<task>2_20261203/
with that task's inputs ranked 51-100 (those not already in expF_<task>_20261202). Same settings as split_runs.py.
"""
import hashlib, json, shutil, sys
from pathlib import Path

SRC = Path("workspace/runs/expF_ext100_20261203")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
lines = [l for l in (SRC / "inputs.jsonl").read_bytes().split(b"\n") if l.strip()]
prep0 = json.loads((SRC / "preparation.json").read_text())
base = json.loads(Path("expF/config_16mib.json").read_text())
for task in sys.argv[1:]:
    t = task.replace("_", "")
    done = {json.loads(l)["id"] for l in (Path("workspace/runs") / f"expF_{t}_20261202" / "inputs.jsonl").read_text().splitlines() if l.strip()}
    rid = f"expF_{t}2_20261203"
    cfg = dict(base); cfg["experiment_a"] = dict(base["experiment_a"], run_id=rid)
    cpath = Path(f"expF/config_{t}2.json"); cpath.write_text(json.dumps(cfg, indent=2) + "\n")
    run = Path("workspace/runs") / rid; run.mkdir(parents=True)
    mine = [l for l in lines if json.loads(l)["task"] == task and json.loads(l)["id"] not in done]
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
                split_from="expF_ext100_20261203", extension_of=f"expF_{t}_20261202")
    (run / "preparation.json").write_text(json.dumps(prep, indent=1) + "\n")
    print(task, rid, len(ids))
