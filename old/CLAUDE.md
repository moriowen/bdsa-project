# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Compares KV-cache compression methods (FullKV baseline; SnapKV, PyramidKV, Factory Ada-SnapKV, Factory HeadKV-R2) on Llama-3-8B-Instruct and LongBench `multifieldqa_en`, at a matched ~16 MiB prefill K/V budget. Current experiment: `main_16mib_trace_20261103`, complete and audited. Open work: human review of 20 AI-selected failure candidates, then controlled causal tests.

`README.md` routes to every doc. Status claims belong in `docs/RESULTS.md`; settings and method rationale in `docs/PROTOCOL.md`.

## Commands

Verification and tests use only the standard library. Inference needs the ICE cluster (Linux, Python 3.11.9, A100 80GB, private wheels and model weights), so it cannot run locally: see `main/REPRODUCE.md`.

```bash
# From repo root: payload hashes against inventories
python3 tools/verify_package.py
python3 pilot/verify_pilot.py
python3 tools/rebuild_manifests.py   # after any file add/change/delete, then re-verify

# From main/workspace: the current test suite
python3 -m unittest discover -s tests -p 'test_trace*.py'
python3 -m unittest discover -s tests -p 'test_kv_trace.py'
python3 -m unittest test_main_runner
python3 -m unittest discover -s ice/tests -p 'test_experiment_gate.py'
python3 -m unittest test_main_runner.<Class>.<test>   # single test

# From repo root: alignment check on the core checkout
python3 review/validate_trace_alignment.py --workspace main/workspace --output /tmp/bdsa-alignment-validation.json
```

Pass `--output` to the validator; its default overwrites the tracked `alignment_independent_validation.json`.

Known non-suite failures:
- `main/workspace/test_run_pilot.py` errors in setup: it expects a `pilot_config.json` absent from that workspace.
- `main/development_tests/original_layout/` is archived and depends on withdrawn fixtures. Name test patterns as above, since blanket discovery picks up the wrong trees.
- `run_pilot.py --validate-only` reports "Factory commit mismatch" until the nested vendor Git identity is restored (`main/REPRODUCE.md` §3), which belongs in a separate reproduction copy.

## Architecture

**Flow.** `prepare_*_inputs.py` freeze tokenized inputs into `preparation/` and `preparation_main/`. `ice/experiment.sbatch` calls `ice/run_experiment.py`, which spawns one `run_pilot.py` subprocess per method and phase: calibration (10 questions) plus 3 repeats, then a gate (`calibration_gate.json`), then main (92 questions). `kv_trace.py` records retained positions inside the pinned KVCache-Factory implementation. `score_*.py` compute official F1. `audit_experiment.py` and `audit_trace_experiment.py` then validate the complete run offline.

**Naming.** `run_pilot.py` and `score_pilot.py` in `main/workspace` are the main experiment's runner and scorer, despite the name. `main/` and `pilot/` are independent, deliberately duplicated packages; `pilot/` is the historical nominal-128 protocol, with no retained-position tracing and no shared results.

**What Git holds.** The core run (`main/workspace/runs/<id>/`) omits every `traces/` directory. The full 1.18 GB run lives in seven private release archives on `Kawaislands/bdsa-project`. The two complete audits and `review/build_trace_failure_review.py` need the restored archives in an independent copy of `main/workspace` (`main/results/main_16mib_trace_20261103/README.md`); a core-only checkout cannot pass them.

**Inventories.** `ARTIFACT_MANIFEST.json`, `main/ARTIFACTS.json`, and `pilot/ARTIFACTS.json` hash the payload, and `verify_package.py` rejects any changed or unlisted file. Keep downloads, restored traces, and reproduction outputs outside this checkout.

## Rules

- **Immutable:** `main/workspace/runs/main_16mib_trace_20261103/`, `ice/REPRODUCE.txt`, frozen inputs, `vendor/`. Their stale pre-execution wording stays, because source hashes depend on it. Human annotations go under `review/`.
- **New run, new ID.** Changing maintained source, config, or runtime means a new experiment ID in a separate workspace. The same ID is only for resuming an interrupted run under identical settings. Pilot answers never merge into a main run.
- **Source alignment:** use the derived mapping in `review/trace_failure_candidates/ALIGNMENT_CORRECTION.md` and `review/trace_retention_metrics.py`. Saved `input_maps` have zero-width spans for 355,150 of 436,774 tokens, so their `text` and `source_spans` undercount evidence. Raw token IDs and retained indices are intact. Frozen `prepare_trace_inputs.py` still has this defect, so a future run must fix or validate it under a new ID.
- **Claims:** F1 here is lexical overlap, reported as a score rather than an accuracy. Keep observed failure, storage evidence, proposed mechanism, alternatives, and proposed test as separate fields; retention logs show what was stored, and causation needs the interventions in `docs/DIAGNOSTIC_PLAN.md`. Human correctness stays "unverified" until a reviewer records it.
- **Comparison scope:** the methods also differ in attention paths, so differences are not allocation-only effects, and these are pinned Factory implementations rather than paper reproductions. Do not give poor accuracy or GPU OOM as the reason StreamingLLM and H2O were replaced: the history does not establish either.
- **Withdrawn:** earlier main and pilot predictions, scores, logs, and case lists stay out of the repo, including to satisfy old tests.
