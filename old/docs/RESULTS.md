# Results and validation status

**Experiment:** `main_16mib_trace_20261103`. **ICE Slurm job:** `6788672`.

**Audited run accepted:** ICE job `6788672` completed with exit code `0:0`. All 15 inference subprocesses produced 525 successful answer records. Calibration passed, both mandated local audits passed, and the full local trace-audit report exactly matches the ICE report. Human correctness and causal explanations remain unverified.

Audit acceptance is complete. To retrieve the complete trace set and reproduce the verification, follow the [result package guide](../main/results/main_16mib_trace_20261103/README.md).

## Experiment 1: failure pre-labels and evidence check (no new inference)

All 173 compressed answers that differ from FullKV at 16 MiB now have AI pre-labels and an automatic evidence-retention check, in one review sheet with empty human fields. 51 cases are pre-labeled worse than FullKV (38 incorrect, 13 incomplete), including all 20 Phase candidates and 31 new ones. 98 have the same pre-label as FullKV, often differing only in wording. Retention alone does not separate failures from non-failures: almost every evidence token is kept by some head, and the mean head-level retention is 0.10 for worse cases and 0.12 for same cases. **No label here is human-verified.** Details: [Experiment 1 results](../experiments/exp1_failure_labels/RESULTS.md).

## Experiment 2: budget sweep (`exp2_budget_sweep_20261112T1710Z`)

Complete: 2,760 main answers and 90 repeats, with no answer missing. All 90 repeats were token-identical. From 50% down to 2.5% of each prompt, no compressed method's F1 is distinguishable from FullKV. At 1%, SnapKV (-9.1), PyramidKV (-11.1) and Ada-SnapKV (-8.4) lose clearly, while HeadKV-R2 (-2.0) does not, and HeadKV beats SnapKV and PyramidKV at that level. The run used A100 40GB and L40S GPUs instead of the A100 80GB, and a verified weight mirror (plan Amendment 1). Details, intervals and limits: [Experiment 2 results](../experiments/exp2_budget_sweep/RESULTS.md).

## Experiment 3: stress tests (`exp3_stress_20261112T2300Z`, `exp3_stress_v2_20261113T0105Z`)

The stress tests used 600 synthetic inputs of about 6,000 tokens, at 1%, 2.5% and 10% of the prompt. They produced 11,700 answers with no errors. With the question last, a single fact or a near-duplicate pair survives even at 1% for every method. Asking the question before the text hurts every method and FullKV itself. Multi-hop drops clearly at 1% for SnapKV, PyramidKV and Ada-SnapKV. With 16 or 32 facts, recall at 1% and 2.5% falls to 16% or less for those three methods, against 64% to 75% for FullKV. Even 10% does not close the gap at 32 facts. HeadKV-R2 is the most robust: it never differs measurably from FullKV in the single-fact, multi-hop and near-duplicate cells, and it keeps 46% to 52% recall at 10% with 32 facts, against 14% to 37% for the others. The first run's multi-fact cells were invalid (the answer limit was too small) and were run again as v2. Details: [Experiment 3 results](../experiments/exp3_stress/RESULTS.md).

## Experiment 4: evidence swap (`exp4_evidence_swap_20261112T2151Z`)

Oracle-guided test on the 20 AI-selected failure candidates at 16 MiB, on one A100 40GB. All 20 unchanged runs reproduced the stored answers. Putting the dropped target evidence back into the cache, at the same size, raised F1 above all 5 random swaps of equal size in 14 of 20 cases, and reached FullKV's F1 in 6 where no random swap did. On #1, #50 and #78 this holds for all four methods (for example, all four then list the two URPC2020 variants they had missed). Most repaired answers still differ from FullKV, and the cases are not human-confirmed except the four approved HeadKV cases. Details: [Experiment 4 results](../experiments/exp4_evidence_swap/RESULTS.md).

## Experiment 5: users per GPU (`exp5_serving_20261112T1724Z`)

Complete on one NVIDIA L40S (48 GB), after correctness checks passed for all five methods. At a 2.5% budget, one GPU holds 18 to 32 times more users than FullKV for 64-token answers and 7 to 12 times more for 512-token answers. At equal bytes the four compressed methods fit similar numbers of users. SnapKV and PyramidKV decode fastest. Ada-SnapKV and HeadKV are slower at large batches because the pinned Factory code copies their whole flat cache every step. With Experiment 2's quality ties from 50% down to 2.5%, the plan's decision rules favor SnapKV in that range. Static batches on a Hugging Face stack, not a production server. Details: [Experiment 5 results](../experiments/exp5_serving/RESULTS.md).

## Post-audit review finding

[Twenty failure candidates](../review/trace_failure_candidates/README.md) now compare FullKV with five cases per compressed method. Human correctness and causal attribution are still unverified.

The review found **355,150 zero-width character spans among 436,774 saved input tokens**. The historical trace audit checked bounds/slice consistency but missed incomplete character coverage. The raw token IDs, retained K/V indices, answers and scores are intact. Source correspondence was recovered from saved ByteLevel pieces and independently validated for all 92 prompts, including UTF-8 fragments. **Use this [derived alignment and validation](../review/trace_failure_candidates/ALIGNMENT_CORRECTION.md) for source-based analysis; the original character spans are insufficient.** The original run, audit reports and release files remain unchanged.

## New main-run measurements

Official LongBench QA F1 is the maximum token-overlap F1 across reference answers for each question, averaged over the 92 fixed main questions and multiplied by 100. It is not the percentage of answers judged correct by a person.

| Method | Main answers | Official QA F1 | Prefill K/V (MiB) | Length-limit endings |
|---|---:|---:|---:|---:|
| FullKV | 92 | 47.18 | 168.125–1009.875 | 2 |
| SnapKV | 92 | 46.21 | 16.0 | 1 |
| PyramidKV | 92 | 44.39 | 16.0 | 0 |
| Factory Ada-SnapKV | 92 | 46.39 | 15.995605–16.007813 | 2 |
| Factory HeadKV-R2 | 92 | 46.00 | 15.997070 | 1 |

Source: the new run's [main scoring report](../main/workspace/runs/main_16mib_trace_20261103/main/scoring/comparison.json). All methods use the same frozen inputs and generation rules. The compressed-method target is 16,777,216 prefill K/V bytes with a ±0.5% tolerance; FullKV is uncompressed. The calibration gate passed under this condition, and the observed main compressed-method K/V measurements fall within that tolerance. MiB means 1,048,576 bytes; displayed ranges are minimum–maximum across the 92 questions, rounded where necessary. Length-limit counts identify runs ending at the 64-token cap; they do not by themselves establish an incorrect or incomplete answer. The complete-file and experiment audits passed.

The aggregate ordering is descriptive. These scores alone do not establish human correctness, statistical significance, or the cause of a method's failures.

## Execution and verification

| Check | Current evidence/status |
|---|---|
| Calibration | 10 questions × 5 methods = 50 successful answers |
| Representative repeats | 3 questions × 5 methods = 15 successful answers |
| Main evaluation | 92 questions × 5 methods = 460 successful answers |
| Total answer records | 525 successful records across 15 inference subprocesses |
| Calibration and repeat gate | Passed; see [calibration gate](../main/workspace/runs/main_16mib_trace_20261103/calibration_gate.json) |
| Internal old/new record comparison | All 525 match in generated tokens, input identity, per-head lengths, K/V bytes, and termination |
| Slurm completion | `COMPLETED`, exit code `0:0`; [accounting record](../main/workspace/ice/deployments/main_16mib_trace_20261103_sacct.txt) |
| Local result audit | Passed: complete scope, official F1, measured K/V, provenance and file integrity; [report](../main/workspace/ice/deployments/main_16mib_trace_20261103_audit.json) |
| Local and ICE full trace audits | Passed: 525 valid traces, all 92 input maps, 525 baseline comparisons; complete report contents agree; [report](../main/workspace/ice/deployments/main_16mib_trace_20261103_trace_audit.json) |
| Calibration/main overlap | All 50 corresponding answers are identical; no overlap inconsistency flagged |
| Retrieval verification | All 780 remote/local files match, including 743 run files; 1,180,115,588 payload bytes verified; [receipt](../main/workspace/ice/deployments/main_16mib_trace_20261103_retrieval.json) |
| Archive coverage | Seven archives cover the 743 run files exactly once; total archive size 1,158,756,975 bytes; [asset manifest](../main/results/main_16mib_trace_20261103/RELEASE_ASSETS.json) |
| Source alignment after post-audit finding | Complete byte-verified recovery for all 92 inputs; original zero-width spans must not be used directly |
| Human answer correctness | Unverified; 20 AI-selected candidates prepared |
| Causal explanations | Unverified; no controlled intervention is included in this run |

The Slurm allocation started **2026-11-04 02:06:20 UTC** and ended **02:50:01 UTC**, with an elapsed time of **43 minutes 41 seconds**. This includes instrumentation, validation and audit work; it is not a model-inference speed benchmark.

The internal comparison used locally retained earlier records. It did not substitute those answers into the new run. Earlier retained-position sets do not exist, so this comparison cannot establish equality of old and new position selections. Earlier outputs and case reviews are not republished.

## Evidence and access

The [result package index](../main/results/main_16mib_trace_20261103/README.md) links the new answers, metadata, input maps, source snapshots, runtime, scoring, audit receipts, Slurm evidence, and complete trace archives. The Git repository contains the byte-identical core run, approximately 32 MB, with `traces/` directories omitted. The full run is approximately 1.18 GB and is packaged in seven private release archives; precise archive sizes and hashes belong to its asset manifest.

Download and reconstruct the complete run in an independent workspace before running both offline audit commands. Package integrity of the core Git files does not replace full experiment verification. The frozen execution note still contains pre-execution wording because it is part of the original source snapshot; this page and the audit receipts provide current status.

## Use in discussion

The technical acceptance checks are complete. Use the new answers and traces for source-based human review once the required evidence is available to each reviewer. The team should bring up to five defensible failure cases per compressed method, documenting the FullKV judgment, compressed-answer judgment, evidence positions, allocation observations, competing explanations, and a proposed causal test. See the [review procedure](FAILURE_REVIEW.md).

Timing and peak GPU-memory measurements include tracing overhead. Retained K/V bytes exclude that diagnostic overhead. A token being discarded is an observation; proving that its removal caused an answer error requires additional controlled evidence.
