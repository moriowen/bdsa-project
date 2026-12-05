# Development checks and archived tests

The current retained-position tests are maintained with the replacement implementation in [workspace/tests](../workspace/tests/), [test_main_runner.py](../workspace/test_main_runner.py), and [ice/tests](../workspace/ice/tests/).

From `main/workspace`, run these focused standard-library checks:

```bash
python3 -m unittest discover -s tests -p 'test_trace*.py'
python3 -m unittest discover -s tests -p 'test_kv_trace.py'
python3 -m unittest test_main_runner
python3 -m unittest discover -s ice/tests -p 'test_experiment_gate.py'
```

These checks exercise retained-position capture and validation, source-text mapping, saved-answer trace provenance, resumability, capacity rules, and the gate into main evaluation. Their tensor fixtures are synthetic. They do not load the model, execute local inference, establish CUDA compatibility, or prove that a discarded position caused an answer error. The ICE batch separately validates its actual CUDA kernels, runtime, and recorded K/V before accepting results.

The files under `original_layout/` preserve earlier development source. Some depend on withdrawn historical output fixtures; they are not the current runnable suite. Do not use blanket discovery across both archived and current test trees, and do not restore old answers to the shared package to satisfy those dependencies.

For shared-file integrity, run `python3 tools/verify_package.py` from the repository root before generating reproduction outputs. Its complete-inventory check rejects files absent from the package manifest. Runtime wheel files downloaded into the documented main/pilot wheel directories are checked separately with `tools/verify_wheels.py`.
