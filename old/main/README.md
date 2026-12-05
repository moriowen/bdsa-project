# Main experiment with retained-position traces

**Experiment:** `main_16mib_trace_20261103`. **ICE job:** `6788672`.

The new run produced all 525 answer records and passed calibration. Slurm completed successfully with exit code `0:0`. Both local experiment audits passed; the full local trace report matches the ICE report and covers 525 traces and 92 input maps. Main-run scores and the exact acceptance boundary are documented in [Results](../docs/RESULTS.md).

- [New result files, trace archives, and retrieval instructions](results/main_16mib_trace_20261103/README.md)
- [Protocol and method rationale](../docs/PROTOCOL.md)
- [Evidence verification and reproduction](REPRODUCE.md)
- [Failure-review procedure](../docs/FAILURE_REVIEW.md)
- [Main workspace inventory](ARTIFACTS.json)

`workspace/runs/main_16mib_trace_20261103/` contains byte-identical core files from the new run. Its large `traces/` directories are provided in the private result release. Restore the complete run into an independent copy of `workspace/` before auditing it. Shared code named `run_pilot.py` and `score_pilot.py` is also used by the main batch.

Historical pilot sources remain independently under `pilot/`. Earlier outputs and reviews remain withdrawn. Human correctness and causal explanations are unverified; no old case list should be carried into the new review.
