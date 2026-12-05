# Pilot sources and procedural history

This folder is the self-contained historical pilot source/input package. Earlier pilot inference outputs, scores, logs, and answer reviews were withdrawn from GitHub at the owner's request and preserved locally. They are not part of the current replacement result set.

The folder retains what is needed to understand and reconstruct the pilot procedure: its own code, fixed data/inputs, tokenizer metadata, method configurations, vendor source snapshots, dependencies, licenses, and English instructions. It does not require the main folder for source verification.

| Document | Purpose |
|---|---|
| [History](HISTORY.md) | What was prepared, attempted, and changed |
| [Pilot protocol](RESULTS.md) | Historical conditions and result-withdrawal notice |
| [Reproduction](REPRODUCE.md) | Source verification and historical GPU-run procedure |
| [Inventory](ARTIFACTS.json) | Retained source/input files and hashes |
| [Workspace](workspace/) | Historical source layout |

```bash
python3 pilot/verify_pilot.py
```

This command checks source/input hashes only. It does not rescore withdrawn answers, load model weights, or run inference.

The old pilot used nominal capacity 128 for each compressed method. The active main experiment uses distinct calibrated parameters targeting a common measured prefill K/V budget and adds position tracing. Do not use the old pilot runner for the replacement main experiment.

Model weights and credentials are excluded. The pinned revision and weight manifest are retained; authorized model access is required for a new run. The [Meta Llama 3 license](third_party/META_LLAMA3_LICENSE.txt) and [acceptable-use policy](third_party/META_LLAMA3_USE_POLICY.md) accompany the metadata. Runtime wheels can be downloaded directly into this folder following its reproduction guide.
