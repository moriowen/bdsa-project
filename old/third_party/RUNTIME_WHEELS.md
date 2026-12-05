# Exact runtime wheels

The two wheels used by the recorded ICE environment are private assets of the [`runtime-wheels-v1` release](https://github.com/Kawaislands/bdsa-project/releases/tag/runtime-wheels-v1). A teammate must have access to this private repository to download them. The payloads are unchanged from the original environment archive.

| File | Bytes | SHA-256 |
|---|---:|---|
| `flash_attn-2.6.3-cp311-cp311-linux_x86_64.whl` | 187328293 | `25405479af3f6865c873ee3bbdfadcfccea9055355de78e7cd6b93170e9d4377` |
| `tiny_pkg-0.0.0-cp311-cp311-linux_x86_64.whl` | 80461 | `2516189b5df636f3f14cf5be195cf9e16f8a9db718e72b9d8a3e113b78ab54c1` |

From the repository root, using GitHub CLI authenticated as a repository reader:

```bash
mkdir -p main/workspace/ice/provenance/wheels
gh release download runtime-wheels-v1 --repo Kawaislands/bdsa-project \
  --pattern '*.whl' --dir main/workspace/ice/provenance/wheels
python3 tools/verify_wheels.py main/workspace/ice/provenance/wheels
```

For a historical pilot reproduction, download into `pilot/workspace/ice/provenance/wheels` and pass that directory to the same verifier. The pilot folder includes its own wheel manifest and instructions.

These are Linux x86_64 / CPython 3.11 CUDA binaries. Consult the full runtime lock and [reproduction guide](../main/REPRODUCE.md) for PyTorch, CUDA, compiler, GPU and driver requirements. `tiny_pkg` is the locally built extension from the pinned Factory source; FlashAttention includes its upstream license in the wheel. No model weights are included.
