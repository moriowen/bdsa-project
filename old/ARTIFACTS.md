# Artifact guide

## Current sharing scope

The current study is `main_16mib_trace_20261103`. All 525 answer records completed successfully and calibration passed. Slurm completed successfully with exit code `0:0`. Both local experiment audits passed; the full local trace report matches the ICE report and covers 525 traces and 92 input maps.

The Git repository contains reusable source, frozen inputs, runtime requirements, the byte-identical new core run, and English procedures. The core excludes every `traces/` directory. Seven private release archives provide the exact complete run; see the [result index](main/results/main_16mib_trace_20261103/README.md).

Earlier main and pilot predictions, generated tokens, result metrics, case lists, derived reviews, logs, and result audits remain withdrawn from GitHub and preserved locally. The new run's equivalence attestations contain checks and hashes; they do not reproduce those earlier answers or scores. The earlier extracted source/input packages remain available for reproducibility.

## Included artifacts

| Path | Contents |
|---|---|
| `main/workspace/` | Main execution, trace, scoring and audit code, setup helpers, and tests |
| `main/workspace/runs/main_16mib_trace_20261103/` | New answer records, metadata, scoring, input maps, source snapshots, runtime, gates, and manifests; large `traces/` directories supplied separately |
| `main/workspace/ice/deployments/` | New offline audit reports, retrieval records, submission and Slurm evidence |
| `main/workspace/ice/logs/` | New Slurm output/error logs |
| `main/results/main_16mib_trace_20261103/` | Result index and `RELEASE_ASSETS.json` for seven complete-run archives |
| `main/workspace/ice/` | Fixed method configurations, runtime lock, scheduler scripts, and head-importance input |
| `main/workspace/preparation/` and `preparation_main/` | Frozen IDs, exclusion reasons, tokenized inputs, and hashes |
| `main/workspace/data/` | Exact benchmark subset and provenance; reference answers are experimental inputs |
| `main/workspace/model_metadata/` | Tokenizer/configuration metadata; no model weights |
| `main/workspace/vendor/` | Pinned upstream source snapshots and licenses |
| `pilot/` | Independent historical source/input package and procedure; earlier inference results remain withdrawn |
| `review/` | Human-review procedure and empty template for new evidence |
| `third_party/` | License notices and exact runtime-wheel instructions |

## Integrity and reconstruction

- `ARTIFACT_MANIFEST.json` inventories the Git payload. `python3 tools/verify_package.py` rejects missing, changed, and unlisted payload files. Its exclusions cover Git internals, specified environments/test caches, bytecode, `.DS_Store`, and external `.whl` files in the documented wheel directories.
- `main/ARTIFACTS.json` inventories the main workspace files included in Git; `pilot/ARTIFACTS.json` inventories the independent historical source/input package.
- `main/results/main_16mib_trace_20261103/RELEASE_ASSETS.json` records each archive's filename, bytes, SHA-256, file count, and members. Verify all seven assets before extraction.
- The run's original `result_manifest.json` describes the complete run, including omitted trace files. It is preserved unchanged. Full result and position audits therefore require restoring the complete release into an independent workspace copy.
- Keep downloads and restored traces outside the clean sharing checkout. Adding them there would correctly trigger the Git payload verifier's unlisted-file check.
- Runtime wheels remain separate private `runtime-wheels-v1` assets; use `tools/verify_wheels.py` after download.

The frozen execution note and run source snapshots are immutable, including their pre-execution status wording. Current completion and validation status belongs in [Results](docs/RESULTS.md) and the audit receipts. Hash checks establish artifact identity; human correctness and causal interpretation require separate evidence.

## Exclusions

Model weight shards, credentials, SSH configuration/sockets, token stores, virtual environments, personal caches, nested Git databases, bytecode, and temporary builds are excluded. Dataset references and the fixed HeadKV importance table remain necessary inputs. Upstream documentation may contain upstream benchmark examples; those are not project-generated results. All seven result archives contain only the new experiment's files.
