# New experiment evidence and trace downloads

**Source-location analysis update:** the original saved character offsets are incomplete. Apply the [verified derived alignment](../../../review/trace_failure_candidates/ALIGNMENT_CORRECTION.md) before measuring source retention. The correction is reproducible offline from saved token pieces; answers, scores, raw retained positions, and original archives are unchanged. The historical audits did not test complete character coverage.

**Experiment:** `main_16mib_trace_20261103`. **ICE job:** `6788672`.

**Audited run accepted:** all 525 answer records completed successfully and calibration passed. Slurm completed successfully with exit code `0:0`. Both local experiment audits passed; the full local trace report matches the ICE report and covers 525 traces and 92 input maps. Restore all seven verified archives using the instructions below to inspect or audit the complete trace set.

See [Results](../../../docs/RESULTS.md) for the new F1 table and current verification status. Human correctness and causal explanations remain unverified.

## Browse the core evidence

The repository contains approximately 32 MB of byte-identical core run files. Every `traces/` directory is omitted from Git; the complete run is approximately 1.18 GB. This split makes answers and provenance readable in the repository while preserving the complete evidence in private release assets.

| Evidence | Location |
|---|---|
| Main answers for all five methods, metadata, and per-method protocols | [main/](../../workspace/runs/main_16mib_trace_20261103/main/) |
| Main official F1 report | [main/scoring/comparison.json](../../workspace/runs/main_16mib_trace_20261103/main/scoring/comparison.json) |
| Calibration and representative repeat answers | [calibration/](../../workspace/runs/main_16mib_trace_20261103/calibration/) |
| Passed calibration gate | [calibration_gate.json](../../workspace/runs/main_16mib_trace_20261103/calibration_gate.json) |
| Source-text maps for the 92 frozen inputs | [input_maps/](../../workspace/runs/main_16mib_trace_20261103/input_maps/) |
| Executed source/config snapshots | [sources/](../../workspace/runs/main_16mib_trace_20261103/sources/) |
| Runtime identity | [runtime.json](../../workspace/runs/main_16mib_trace_20261103/runtime.json) |
| Batch status and job IDs | [batch_status.json](../../workspace/runs/main_16mib_trace_20261103/batch_status.json) |
| Original complete-run hash inventory | [result_manifest.json](../../workspace/runs/main_16mib_trace_20261103/result_manifest.json) |
| Local result audit | [main_16mib_trace_20261103_audit.json](../../workspace/ice/deployments/main_16mib_trace_20261103_audit.json) |
| Local full trace audit, matching the ICE report | [main_16mib_trace_20261103_trace_audit.json](../../workspace/ice/deployments/main_16mib_trace_20261103_trace_audit.json) |
| Retrieval verification | [main_16mib_trace_20261103_retrieval.json](../../workspace/ice/deployments/main_16mib_trace_20261103_retrieval.json) |
| Slurm completion evidence | [main_16mib_trace_20261103_sacct.txt](../../workspace/ice/deployments/main_16mib_trace_20261103_sacct.txt) |
| Submission and other deployment evidence | [ice/deployments/](../../workspace/ice/deployments/) |
| New Slurm output/error logs | [ice/logs/](../../workspace/ice/logs/) |
| Archive sizes, hashes and contents | [RELEASE_ASSETS.json](RELEASE_ASSETS.json) |

The complete-run manifest intentionally includes trace files absent from the core Git checkout. Restore them before running the full audits. Keep the original files unchanged; human annotations belong under the separate review workflow.

## Seven private release archives

Private release: [experiment-main_16mib_trace_20261103](https://github.com/Kawaislands/bdsa-project/releases/tag/experiment-main_16mib_trace_20261103) in `Kawaislands/bdsa-project`. Repository access is required. This result release is separate from the `runtime-wheels-v1` release.

| Archive | Contents |
|---|---|
| `main_16mib_trace_20261103-core.tar.gz` | All new run files except any `traces/` directory |
| `main_16mib_trace_20261103-calibration-traces.tar.gz` | Traces for 50 calibration answers and 15 representative repeats |
| `main_16mib_trace_20261103-main-FullKV-traces.tar.gz` | 92 FullKV main traces |
| `main_16mib_trace_20261103-main-snapkv-traces.tar.gz` | 92 SnapKV main traces |
| `main_16mib_trace_20261103-main-pyramidkv-traces.tar.gz` | 92 PyramidKV main traces |
| `main_16mib_trace_20261103-main-adakv-traces.tar.gz` | 92 Ada-SnapKV main traces |
| `main_16mib_trace_20261103-main-headkv-traces.tar.gz` | 92 HeadKV-R2 main traces |

The seven generated archives have verified, disjoint coverage of all 743 run files and total 1,158,756,975 bytes. Every archive preserves its original `runs/main_16mib_trace_20261103/` relative paths. All seven are required for complete result/trace audits. For preliminary inspection of one method, its trace archive and the core provide that method's records; this is not a complete experiment audit.

## Download, verify and restore

First verify the clean repository using `python3 tools/verify_package.py`. Use an independent copy of `main/workspace` outside the Git checkout for the complete evidence. The package verifier deliberately rejects extra unlisted files in the shared checkout.

Replace the three absolute paths below. Choose a new, unused evidence directory and keep the asset directory outside the repository:

```bash
set -e
export BDSA_REPO=/absolute/path/to/bdsa-project
export BDSA_EVIDENCE_COPY=/absolute/path/to/bdsa-trace-evidence
export BDSA_RESULT_ASSETS=/absolute/path/to/bdsa-trace-downloads
test ! -e "$BDSA_EVIDENCE_COPY"
cp -R "$BDSA_REPO/main/workspace" "$BDSA_EVIDENCE_COPY"
mkdir -p "$BDSA_RESULT_ASSETS"
gh release download experiment-main_16mib_trace_20261103 \
  --repo Kawaislands/bdsa-project \
  --pattern 'main_16mib_trace_20261103-*.tar.gz' \
  --dir "$BDSA_RESULT_ASSETS"
```

Verify every archive against the versioned asset manifest before extraction:

```bash
python3 - <<'PYVERIFY'
import hashlib
import json
import os
from pathlib import Path
repo = Path(os.environ['BDSA_REPO'])
assets = Path(os.environ['BDSA_RESULT_ASSETS'])
manifest = json.loads((repo / 'main/results/main_16mib_trace_20261103/RELEASE_ASSETS.json').read_text())
expected = {'core', 'calibration-traces', 'main-FullKV-traces', 'main-snapkv-traces',
            'main-pyramidkv-traces', 'main-adakv-traces', 'main-headkv-traces'}
expected = {'main_16mib_trace_20261103-' + part + '.tar.gz' for part in expected}
assert len(manifest['assets']) == 7
assert {entry['name'] for entry in manifest['assets']} == expected
for entry in manifest['assets']:
    path = assets / entry['name']
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    assert path.stat().st_size == entry['bytes'], path.name
    assert digest.hexdigest() == entry['sha256'], path.name
    print('Verified:', path.name)
PYVERIFY
for part in core calibration-traces main-FullKV-traces main-snapkv-traces main-pyramidkv-traces main-adakv-traces main-headkv-traces; do
  tar -xzf "$BDSA_RESULT_ASSETS/main_16mib_trace_20261103-$part.tar.gz" -C "$BDSA_EVIDENCE_COPY"
done
```

The core archive restores the same core bytes already copied from the repository. The other archives add the omitted trace files. No old run, model weights, or credentials are needed to inspect or audit these new results.

## Audit the complete restored evidence

From the independent restored workspace, run both standard-library audits. Neither command performs inference or downloads a model:

```bash
cd "$BDSA_EVIDENCE_COPY"
python3 audit_experiment.py \
  --run-dir runs/main_16mib_trace_20261103 \
  --output /tmp/bdsa-trace-result-audit.json
python3 audit_trace_experiment.py \
  --run-dir runs/main_16mib_trace_20261103 --phase all \
  --output /tmp/bdsa-trace-position-audit.json
```

Both must report `passed`. The position audit must cover 525 traces and 92 input maps. The base audit checks the completed scope, frozen inputs, official F1, K/V capacity, runtime/source evidence and original file manifest; the position audit checks the retained-position and mapping evidence.

`--baseline-run-dir` is optional and is intentionally omitted here because the retired run is not distributed. Stored equivalence attestations report that all 525 new records matched the locally retained earlier records in output tokens, input identity, head lengths, K/V bytes and termination. The full new-run audit works without access to earlier outputs. Old retained-position sets were never recorded, so their equality cannot be assessed.

For new GPU runs or individual-method reproduction, follow [main/REPRODUCE.md](../../REPRODUCE.md). For source-based interpretation, follow the [team review workflow](../../../review/README.md). Position loss alone is not proof of a failure cause; measured latency and GPU peaks include diagnostic overhead.
