# Historical pilot source verification and reproduction

The pilot output set has been withdrawn from GitHub. This folder contains its historical sources and inputs, not predictions or scores. It is separate from the active retained-position main experiment.

## Verify the source package

```bash
python3 pilot/verify_pilot.py
```

This standard-library command checks the source/input inventory only. It does not rescore old answers or perform inference.

## Restore the pinned source identity

Use a separate reproduction copy. From `pilot/workspace`, initialize Git around the supplied Factory source snapshot, which the runner validates:

```bash
git -C vendor/KVCache-Factory init
git -C vendor/KVCache-Factory remote add origin https://github.com/Zefan-Cai/KVCache-Factory.git
git -C vendor/KVCache-Factory fetch --depth=1 origin 94255b6fe5127117f2e7f3b6d7ca7bd155ba9ab0
git -C vendor/KVCache-Factory reset --mixed FETCH_HEAD
git -C vendor/KVCache-Factory diff --exit-code HEAD --
python3 run_pilot.py --config ice/pilot_config.json --method headkv --validate-only
```

Inspect an existing remote rather than adding it again. Stop on source/hash mismatches. The LongBench snapshot contains the pinned scoring/prompt files and does not require a nested Git checkout.

## Prepare the runtime and model

Required environment: Linux x86_64, Python 3.11.9, GCC 12.3.0, CUDA 12.1.1, PyTorch 2.4.1+cu121, Transformers 4.44.2, FlashAttention 2.6.3, A100 80GB PCIe. Exact package versions and hardware identity are provided in [runtime_lock.json](workspace/ice/runtime_lock.json) and [requirements-runtime.lock.txt](workspace/ice/requirements-runtime.lock.txt).

The original wheels are private assets of [runtime-wheels-v1](https://github.com/Kawaislands/bdsa-project/releases/tag/runtime-wheels-v1). From `pilot/workspace`:

```bash
mkdir -p ice/provenance/wheels
gh release download runtime-wheels-v1 --repo Kawaislands/bdsa-project \
  --pattern '*.whl' --dir ice/provenance/wheels
python3 - <<'PYVERIFY'
import hashlib,json
from pathlib import Path
base=Path('ice/provenance')
for item in json.loads((base/'wheels_manifest.json').read_text()):
    path=base/'wheels'/item['file']
    data=path.read_bytes()
    assert len(data)==item['size'] and hashlib.sha256(data).hexdigest()==item['sha256'], path.name
    print('Verified:',path.name)
PYVERIFY
```

Create the environment inside an appropriate ICE CPU allocation:

```bash
module load gcc/12.3.0 cuda/12.1.1 python/3.11.9
python3 -m venv .venv-ice
.venv-ice/bin/python -m pip install pip==24.3.1
.venv-ice/bin/python -m pip install --no-deps torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
.venv-ice/bin/python -m pip install --no-deps -r ice/requirements-runtime.lock.txt
.venv-ice/bin/python -m pip install --no-deps ice/provenance/wheels/flash_attn-2.6.3-cp311-cp311-linux_x86_64.whl ice/provenance/wheels/tiny_pkg-0.0.0-cp311-cp311-linux_x86_64.whl
.venv-ice/bin/python -m pip check
```

Obtain the pinned Llama3 revision with your own authorized model-provider account, then verify its shards against [model_weights_manifest.json](workspace/model_weights_manifest.json). The helper `prepare_weights.py --download --model-dir <path>` downloads and verifies weights but writes a new local manifest; run it only in a separate reproduction workspace. Credentials and weight files must not enter this repository. The model license and use policy are included under `third_party/`.

## Submit a historical pilot reproduction

From `pilot/workspace`, after environment/model preparation:

```bash
export BDSA_PROJECT_ROOT="$PWD"
export BDSA_VENV="$PWD/.venv-ice"
export BDSA_MODEL_PATH=/absolute/path/to/llama3-8b-instruct
mkdir -p ice/logs
sbatch --export=ALL --chdir="$PWD" --constraint='A100-80GB&cuda13' \
  --output="$PWD/ice/logs/%x-%j.out" --error="$PWD/ice/logs/%x-%j.err" \
  ice/pilot.sbatch
```

This runs the historical nominal128 pilot protocol, not the new traced main protocol. It writes a fresh `runs/ice_NEW_JOB_ID`, validates CUDA/model conditions, performs smoke/ten-question/repeat stages, and scores the new pilot outputs. The original source archive is kept locally; this folder contains its extracted code. The selected source-token positions are not recorded by this historical runner.

Check Slurm accounting and the new `batch_status.json`. Collect the complete new folder and logs. Do not insert these historical-protocol answers into the replacement main result set.
