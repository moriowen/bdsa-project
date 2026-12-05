# Verify and reproduce Experiment A

Run `expA_128_20261125_v1` is a completed, immutable acquisition. Source reuse includes the existing implementation and model/runtime; **no old answers, scores or measurements were imported**. Inspect the [design](DESIGN.md) and [recorded runtime](provenance/worker_runtime.json) before interpreting or reproducing it.

## 1. Verify this checkout and obtain all records

From the repository root:

```bash
python3 tools/verify_package.py
mkdir -p downloads
gh release download experiment-a-128-20261125 --repo Kawaislands/bdsa-project \
  --pattern 'expA_128_20261125_v1_artifacts.tar.gz' --dir downloads
python3 tools/verify_package.py --bundle downloads/expA_128_20261125_v1_artifacts.tar.gz
tar -xzf downloads/expA_128_20261125_v1_artifacts.tar.gz -C workspace
python3 tools/verify_package.py --run-dir workspace/runs/expA_128_20261125_v1
```

Repository access is required because the release is private. [ARTIFACT_BUNDLE.json](ARTIFACT_BUNDLE.json) specifies the archive size/hash. The archive contains the complete original run, input maps, retained positions and scores, all individual timing records, excluded probes/warmups, source snapshots, Slurm logs, submission/deployment receipts and independent verification reports. The original run's `artifact_hashes.json` covers 2,664 files. Preserve these originals; analyze a copy.

## 2. Recalculate scores and repeat the audit (CPU only)

This does not run inference or obtain model weights. From the repository root:

```bash
python3 -m venv .venv-audit
.venv-audit/bin/python -m pip install rouge==1.0.1 jieba==0.42.1 \
  fuzzywuzzy==0.18.0 six==1.17.0 'setuptools<81'
mkdir -p workspace/audit_replay
cp -R workspace/runs/expA_128_20261125_v1 workspace/audit_replay/
.venv-audit/bin/python workspace/experiment_a/analyze.py \
  --config workspace/experiment_a/config.json --run-dir workspace/audit_replay/expA_128_20261125_v1
```

The analyzer writes reports into the copy. Do not install `python-Levenshtein`: this run used fuzzywuzzy's `difflib` backend, recorded in its audit. The original scoring runtime was Python 3.11.9; a local Python 3.14 re-audit with the same scorer versions produced identical comparison tables. The local environment is recorded in [verification](verification/local_analysis_requirements.txt).

The code verifies identities, source/input hashes, selection, character maps, cache/storage capacity, trace payloads and exact output matches across executions. A passed collection audit does **not** complete the human review or establish error causes.

For figures, install Matplotlib in an analysis environment and run `python3 experiment_a/build_results.py --help`; its source tables and exact plotting dependencies are recorded beside the figures.

## 3. Run new GPU measurements in a separate clean workspace

Use a fresh checkout with an empty `workspace/runs/`; do not run into the downloaded published run. The recorded config fixes the run ID, selection salt and execution order. An exact independent replay can retain those identities in a separate directory. A modified study requires a new run ID/configuration and newly frozen source manifest; do not mix outputs from changed settings.

The original GPU was one NVIDIA A100 80GB PCIe (BF16), driver 615.71.09, with Python 3.11.9, PyTorch 2.4.1+cu121, Transformers 4.44.2 and FlashAttention 2.6.3. [The runtime receipt](provenance/worker_runtime.json) records the UUID and actual versions. The batch requests one GPU, four CPUs, 64 GB host memory and a 12-hour limit; the limit is not a predicted runtime.

On ICE, from `workspace/`, prepare the pinned inference environment if an identical verified environment is not already available:

```bash
module load gcc/12.3.0 cuda/12.1.1 python/3.11.9
python3 -m venv .venv-ice
.venv-ice/bin/python -m pip install pip==24.3.1
.venv-ice/bin/python -m pip install --no-deps torch==2.4.1 \
  --index-url https://download.pytorch.org/whl/cu121
.venv-ice/bin/python -m pip install --no-deps -r ice/requirements-runtime.lock.txt
mkdir -p wheels
gh release download runtime-wheels-v1 --repo Kawaislands/bdsa-project \
  --pattern '*.whl' --dir wheels
```

Before installing, verify SHA-256: FlashAttention wheel `25405479af3f6865c873ee3bbdfadcfccea9055355de78e7cd6b93170e9d4377`; tiny_pkg wheel `2516189b5df636f3f14cf5be195cf9e16f8a9db718e72b9d8a3e113b78ab54c1`. These binaries target Linux x86_64/CPython 3.11, not macOS.

```bash
.venv-ice/bin/python -m pip install --no-deps \
  wheels/flash_attn-2.6.3-cp311-cp311-linux_x86_64.whl \
  wheels/tiny_pkg-0.0.0-cp311-cp311-linux_x86_64.whl
.venv-ice/bin/python -m pip check
export BDSA_PROJECT_ROOT="$PWD"
export BDSA_VENV="$PWD/.venv-ice"
export BDSA_MODEL_PATH=/absolute/path/to/authorized/llama3-8b-instruct-snapshot
mkdir -p ice/logs ice/deployments
bash ice/setup_scoring.sh
.venv-ice/bin/python ice/prepare_public_data.py
```

Obtain `meta-llama/Meta-Llama-3-8B-Instruct` revision `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2` through your own authorized model access. Weights are not in this repository. The runner checks the supplied snapshot against the recorded weight and metadata hashes. The public LongBench archive revision/hash and extraction are fixed in `ice/prepare_public_data.py`; no original source is truncated.

Submit the full experiment once, with your own workspace/model/environment paths:

```bash
export BDSA_EXPERIMENT_ID=expA_128_20261125_v1
sbatch --job-name="$BDSA_EXPERIMENT_ID" --export=ALL \
  --chdir="$BDSA_PROJECT_ROOT" \
  --output="$BDSA_PROJECT_ROOT/ice/logs/%x-%j.out" \
  --error="$BDSA_PROJECT_ROOT/ice/logs/%x-%j.err" \
  "$BDSA_PROJECT_ROOT/experiment_a/experiment_a.sbatch"
```

The batch script fixes `A100-80GB&cuda13`; this is a scheduler feature expression, while the loaded toolkit and PyTorch build are CUDA 12.1. It prepares 50 inputs, checks source/weight identities, runs reference answers, probes, traces, timing repetitions and the final audit automatically. `ice/submit_experiment_a.py` records the original owner's model/venv paths and includes duplicate-submission guards; use the explicit environment-based command above for another account.

For a single method, prepare inputs first with `"$BDSA_VENV/bin/python" experiment_a/prepare_inputs.py --config experiment_a/config.json --data-dir data --model-path "$BDSA_MODEL_PATH" --run-dir runs/expA_128_20261125_v1 --archive-path data/data.zip`, then inside a properly allocated Slurm GPU job run:

```bash
"$BDSA_VENV/bin/python" experiment_a/run_worker.py \
  --config experiment_a/config.json --model-path "$BDSA_MODEL_PATH" \
  --run-dir runs/expA_128_20261125_v1 --method snapkv --kind reference
```

Supported method keys are `FullKV`, `snapkv`, `pyramidkv`, `adakv`, `headkv`. This isolated run is partial and cannot pass the complete five-method audit. Do not execute inference on a login node or local laptop.

## 4. Recovery and interpretation

Check `sacct` and `batch_status.json` for the same job. A matching immutable checkpoint skips saved records; failed records are preserved too. Inspect any failure before recovery, and never start a duplicate active job or overwrite a successful answer. Changed source/config/runtime must not be combined in one result set.

Primary latency excludes model loading, tokenization, input transfer, scoring and log I/O. Prefill includes compression; decode KV grows. Peak GPU memory means PyTorch allocated tensors including model and input, not device-wide VRAM. Five timing repeats remain one quality example. See [the design](DESIGN.md) for every boundary and [the review guide](REVIEW_GUIDE.md) for what still needs human work.
