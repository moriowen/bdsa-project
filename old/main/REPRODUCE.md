# Verify or reproduce the main experiment

**Source-location analysis update:** the original saved character offsets are incomplete. Apply the [verified derived alignment](../review/trace_failure_candidates/ALIGNMENT_CORRECTION.md) before measuring source retention. The correction is reproducible offline from saved token pieces; answers, scores, raw retained positions, and original archives are unchanged. The historical audits did not test complete character coverage.

## 1. Verify the shared core package

The current experiment is `main_16mib_trace_20261103`. All 525 answer records completed successfully and calibration passed. Slurm completed successfully with exit code `0:0`. Both local experiment audits passed, and the full local trace report matches the ICE report for all 525 traces and 92 input maps. See [Results](../docs/RESULTS.md) for current validation status. Earlier outputs remain withdrawn.

From the repository root:

```bash
python3 tools/verify_package.py
```

This checks packaged hashes and rejects unlisted payload files with the Python standard library. Run it on the clean shared package before generating outputs in a separate reproduction copy. Downloaded runtime wheels in the documented wheel directories are checked separately. It does not load weights or run inference. The Git checkout contains the new core run with all `traces/` directories omitted. Follow the [result package instructions](results/main_16mib_trace_20261103/README.md) to download and verify the seven private release archives, restore the complete run into an independent copy of `main/workspace`, and run both audit commands in section 6. No model/runtime installation is needed for those standard-library audits. A core-only checkout cannot pass the complete experiment audits.

## 2. Fixed experimental inputs

| Component | Pinned identity |
|---|---|
| Model/tokenizer | `meta-llama/Meta-Llama-3-8B-Instruct`, revision `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2` |
| KVCache-Factory | commit `94255b6fe5127117f2e7f3b6d7ca7bd155ba9ab0` |
| LongBench code | commit `2e00731f8d0bff23dc4325161044d0ed8af94c1e` |
| Dataset | `zai-org/LongBench`, revision `5e628be450b7e67fb7ae6e201bd6d8f7056f7672`, v1 `multifieldqa_en` |
| Dataset SHA-256 | `0aac182fd317dcf6d74f8e1e0f3e61029407435346c2e0b3ff9fb45ae49c5c3f` |
| HeadKV importance SHA-256 | `4d23c9fb9026d9f08bf9d3399cb25bcf55dac42510b2a472dbe2fa92168bc924` |

The frozen inputs already exist in `preparation/` and `preparation_main/`. Do not reselect questions or change tokenization to reproduce the original comparison. The included `model_metadata/` contains the tokenizer and model configuration, not model weights.

## 3. Prepare a separate GPU reproduction workspace

Use a new checkout/workspace and a new experiment ID for new research. Preserve each completed run in its own directory. The source snapshots and configs are immutable records; do not edit them to accommodate a different GPU or software version and still call that the same experiment.

The copied vendor tree intentionally has no nested Git metadata. Before executing the GPU runner, restore the Factory Git identity, which its validation requires. Run these commands from `main/workspace` in the separate reproduction checkout:

```bash
git -C vendor/KVCache-Factory init
git -C vendor/KVCache-Factory remote add origin https://github.com/Zefan-Cai/KVCache-Factory.git
git -C vendor/KVCache-Factory fetch --depth=1 origin 94255b6fe5127117f2e7f3b6d7ca7bd155ba9ab0
git -C vendor/KVCache-Factory reset --mixed FETCH_HEAD
git -C vendor/KVCache-Factory diff --exit-code HEAD --
```

These commands initialize Git around the supplied snapshot and do not intentionally overwrite source files. If a remote is already configured, inspect it and skip the `remote add` step. If the diff check fails, stop and investigate. The runner additionally checks required source-file hashes. LongBench is used as a pinned source snapshot; its scorer and prompt files are hash checked.

## 4. Environment and runtime wheels

The pinned runtime is recorded in [`workspace/ice/runtime_lock.json`](workspace/ice/runtime_lock.json):

- Linux x86_64; Python 3.11.9.
- ICE modules: `gcc/12.3.0`, `cuda/12.1.1`, `python/3.11.9`.
- PyTorch 2.4.1+cu121, Transformers 4.44.2, Tokenizers 0.19.1, FlashAttention 2.6.3.
- NVIDIA A100 80GB PCIe, compute capability 8.0, recorded driver 615.71.09.
- `tiny_pkg` 0.0.0 built from the pinned Factory CUDA extension; `nvtx` 0.2.10.

Fetch the exact wheel files using the [runtime asset instructions](../third_party/RUNTIME_WHEELS.md). The larger wheel is stored as a private Release asset, not a Git blob. Verify its SHA-256 before installation. The wheels target this Linux/Python/CUDA environment, not macOS.

In an appropriate CPU allocation on ICE, from the reproduction workspace:

```bash
module load gcc/12.3.0 cuda/12.1.1 python/3.11.9
python3 -m venv .venv-ice
.venv-ice/bin/python -m pip install pip==24.3.1
.venv-ice/bin/python -m pip install --no-deps torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
.venv-ice/bin/python -m pip install --no-deps -r ice/requirements-runtime.lock.txt
.venv-ice/bin/python -m pip install --no-deps ice/provenance/wheels/flash_attn-2.6.3-cp311-cp311-linux_x86_64.whl ice/provenance/wheels/tiny_pkg-0.0.0-cp311-cp311-linux_x86_64.whl
.venv-ice/bin/python -m pip check
```

Do not copy the original `file://` wheel paths from `installed-packages.txt` into another machine. They are provenance records. Rebuilt binaries need their own hashes and validation, even if their version strings match.

Obtain the pinned model revision using your own authorized Hugging Face account. `.venv-ice/bin/python prepare_weights.py --download --model-dir <path>` retrieves and verifies the four weight shards and metadata; use it only in a new reproduction workspace because it writes a local weight manifest. Model weights and credentials are deliberately absent from this repository.

## 5. Submit a new calibrated experiment

Set paths to your own ICE workspace and model location. Use a fresh ID; the following is an example:

```bash
export BDSA_PROJECT_ROOT=/absolute/path/to/main/workspace
export BDSA_MODEL_PATH=/absolute/path/to/llama3-8b-instruct
export BDSA_VENV="$BDSA_PROJECT_ROOT/.venv-ice"
export BDSA_EXPERIMENT_ID=main_16mib_trace_YYYYMMDDTHHMMSSZ
mkdir -p "$BDSA_PROJECT_ROOT/ice/logs"
sbatch --constraint='A100-80GB&cuda13' --export=ALL \
  --chdir="$BDSA_PROJECT_ROOT" \
  --output="$BDSA_PROJECT_ROOT/ice/logs/%x-%j.out" \
  --error="$BDSA_PROJECT_ROOT/ice/logs/%x-%j.err" \
  "$BDSA_PROJECT_ROOT/ice/experiment.sbatch"
```

The historical cluster required both feature constraints above; `gpu:a100:1` alone could select a 40GB A100. Verify feature availability on the cluster used for reproduction. The constraint named `cuda13` is a scheduler node feature; the recorded PyTorch build and loaded toolkit remain CUDA 12.1. The runner still enforces the recorded GPU/driver/runtime lock. A different environment is a separately documented experiment, not an exact replay.

The batch requests one GPU, four CPUs, 64GB host memory, and a four-hour limit. That limit is not an estimated run time. It validates kernels and provenance, runs 10 questions × 5 methods plus 3 representative repeats × 5, and proceeds to 92 × 5 only after the calibration gate passes.

The replacement pipeline must enable retained-position tracing for every answer. Confirm the active source/configuration includes this instrumentation before submission. Check `job_ids` together with Slurm accounting and retain all logs for the new ID. The recorded run ID is `main_16mib_trace_20261103`; use a different fresh ID for an independent reproduction.

## 6. Resume and collect

Use `squeue -j <id>` and `sacct -j <id> --format=JobID,State,ExitCode,Elapsed` together with `runs/<experiment_id>/batch_status.json`. Never submit another copy while the same experiment is pending or running.

For an interrupted run under identical settings, the same experiment ID allows verified successful records to be reused and earlier attempts to be preserved. Changed source/config/runtime requires a new ID. Do not merge answers from the nominal-128 pilot into the main run.

After completion, copy the entire run directory plus Slurm logs, submission/recovery receipts, and source/wheel provenance with `rsync`, then run the offline audit. Preserve original bytes. Human review and diagnostic results belong outside the completed run.

For the published run, first restore all seven archives using the [result package guide](results/main_16mib_trace_20261103/README.md). Run the base result audit from that independent complete workspace:

```bash
python3 audit_experiment.py \
  --run-dir runs/main_16mib_trace_20261103 \
  --output /tmp/bdsa-trace-result-audit.json
```

Also validate all calibration, repeat, and main trace artifacts:

```bash
python3 audit_trace_experiment.py \
  --run-dir runs/main_16mib_trace_20261103 --phase all \
  --output /tmp/bdsa-trace-position-audit.json
```

Both audits must pass. Check source-text mappings, recorded positions, selection/capacity consistency, and trace manifest integrity. The trace audit must cover 525 traces and 92 input maps. `--baseline-run-dir` is optional and omitted because earlier outputs are not shared. The complete new run can be audited without them. Stored equivalence attestations contain checks and hashes, not earlier answers; they do not compare old/new retained-position sets because those positions were not recorded previously. Human correctness and causal explanations remain separate review tasks.

The frozen `ice/REPRODUCE.txt` and its saved source copy retain their pre-execution wording to preserve source hashes. Use this guide, [Results](../docs/RESULTS.md), and the audit receipts for current status. Do not edit immutable run files while annotating results.

## 7. Reproduce one cache method

A separate single-method run is useful for inspecting one implementation. It is not the complete calibrated five-method experiment. Use the same frozen inputs and pinned runtime, a GPU allocation, and a fresh run ID. From `main/workspace`:

```bash
module load gcc/12.3.0 cuda/12.1.1 python/3.11.9
source .venv-ice/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export BDSA_SINGLE_RUN=trace_single_YYYYMMDDTHHMMSSZ
python3 prepare_trace_inputs.py --output-dir "runs/$BDSA_SINGLE_RUN/input_maps"
python3 run_pilot.py \
  --config ice/main_config.json \
  --method snapkv \
  --model-path /absolute/path/to/llama3-8b-instruct \
  --model-manifest model_weights_manifest.json \
  --output-dir "runs/$BDSA_SINGLE_RUN/main" --resume
```

Replace `snapkv` with exactly one of `FullKV`, `snapkv`, `pyramidkv`, `adakv`, or `headkv`. Prepare or verify `model_weights_manifest.json` for your actual model path before running. The `--resume` option reuses only validated successful records for that run; it does not authorize mixing runs or changing settings. Record the Slurm job, sources, configuration, and runtime with the output.

The full trace audit expects all five methods and all required phases. For a single-method result record, use `run_pilot.validate_saved_trace` to verify its saved trace identity, size, checksum, and association with the frozen input and generated answer, then `kv_trace.validate_trace_file` to validate positions, allocation, and cache structure against that record. Both helpers are standard-library checks; pass the expected input length, method, identity, generated token IDs, and measured prefill cache to the structural validator. This partial inspection does not replace the complete run/input-map audit. Do not label an intentionally partial run as passing the full experiment audit. Single-method outputs and any separate controlled interventions need their own run IDs and interpretation.
