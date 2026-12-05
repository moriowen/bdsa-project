# Lost in Compression

![Lost in Compression: an empirical analysis of KV-cache retention and failure modes. A grid of prompt positions, one row per attention head, with only a few positions kept in each row.](docs/assets/lost-in-compression.png)

An empirical analysis of KV-cache retention and failure modes (BDSA project, CS 6220).


A controlled comparison of **FullKV, SnapKV, PyramidKV, Factory Ada-SnapKV, and Factory HeadKV-R2** on Meta-Llama-3-8B-Instruct and LongBench `multifieldqa_en`.

**Current experiment: `main_16mib_trace_20261103`; ICE job `6788672`. All 525 answer records completed successfully. Calibration passed. Slurm completed successfully with exit code `0:0`. Both local experiment audits passed; the full local trace report matches the ICE report and covers 525 traces and 92 input maps.**

The batch generated 50 calibration answers, 15 representative repeats, and 460 main answers. It records original input positions retained by each layer/native KV head, source-text alignment, selection scores, and allocation information under the fixed input/generation settings and approximately 16 MiB compressed prefill K/V budget.

The new main-run official QA F1 scores are FullKV **47.18**, SnapKV **46.21**, PyramidKV **44.39**, Ada-SnapKV **46.39**, and HeadKV-R2 **46.00**. These are lexical-overlap scores on the same 92 questions, not human accuracy percentages. See [audited results and interpretation limits](docs/RESULTS.md). For the complete trace set, follow the [archive download and restoration instructions](main/results/main_16mib_trace_20261103/README.md).

**New analysis:** [five failure candidates per method](review/trace_failure_candidates/README.md), with exact FullKV comparisons, source evidence, retained-position measurements, and teammate checks. Human labels and causal claims remain pending. The review also found incomplete source offsets in the original maps; use the [verified derived alignment](review/trace_failure_candidates/ALIGNMENT_CORRECTION.md) for source-based analysis.

## Results at a glance

Llama-3-8B-Instruct, BF16, pinned KVCache-Factory code. Compressed methods are compared at equal prefill K/V bytes. F1 is LongBench word overlap, not accuracy. "Significant" means the 95% paired-bootstrap interval excludes zero. Full numbers are in the [experiment summary](docs/EXPERIMENT_SUMMARY.md).

| # | Experiment | Status | Main result |
|---|---|---|---|
| 0 | Main run, about 16 MiB of K/V, multifieldqa_en (92 questions) | Done | F1: FullKV 47.2, SnapKV 46.2, PyramidKV 44.4, Ada-SnapKV 46.4, HeadKV-R2 46.0. No gap to FullKV is significant. |
| 1 | AI pre-labels for the 173 answers that differ from FullKV | Done, not human-checked | 51 answers look worse than FullKV. Evidence retention alone does not tell failures apart from non-failures. |
| 2 | Budget sweep, 50% down to 1% of the prompt | Done | All methods match FullKV down to 2.5%. At 1%, SnapKV, PyramidKV and Ada lose 8 to 11 F1 points. HeadKV loses 2 (not significant). |
| 3 | Synthetic stress tests at 1%, 2.5% and 10% | Done | One fact survives 1%. Many facts (16 to 32) and question-first prompts break SnapKV, PyramidKV and Ada. HeadKV holds best. |
| 4 | Put the dropped evidence back into the cache (20 failures) | Done | Evidence beats 5 random swaps in 14 of 20 cases and restores FullKV's F1 in 6. Random swaps never do. |
| 5 | Users per GPU on one L40S | Done | At 2.5%, 18 to 32 times more users than FullKV for short answers, 7 to 12 times for long ones. SnapKV and PyramidKV decode fastest. |
| 6 | Simple baselines: StreamingLLM (4 sink tokens plus recent tokens) and H2O, at the Experiment 2 budgets | Done | StreamingLLM loses 12 to 23 F1 points even at 50%. H2O matches FullKV only at 50%. Question-driven selection is what makes the four methods work. |
| 7 | Four more LongBench tasks: hotpotqa, gov_report, passage_retrieval_en, lcc | Done | hotpotqa and passage retrieval hold like multifieldqa_en. Summaries (gov_report) lose 5 to 13 points at every budget, and H2O wins there. Code drops at 2.5% and below. |
| 8 | Question-first stress cells with the question repeated at the end | Done | With 1 to 4 facts, most question-first failures go away at 2.5% and 10%. With 16 to 32 facts they stay: the cache is too small. |
| 9 | Budget-split controls: Ada with equal head budgets, HeadKV with shuffled head budgets | Done | Ada's code with an equal split gives SnapKV's answers (551 of 552). Ada's adaptive split never helps. Shuffling HeadKV's heads costs up to 17 points. |

What we can say so far:

- Down to 2.5% of the prompt, all four methods keep FullKV quality on multifieldqa_en. In that range SnapKV is the practical choice: it serves the most users, decodes fastest and keeps equal rows per head, which suits paged-memory engines.
- At 1%, or when a question needs many facts, HeadKV-R2 keeps the most quality, on hotpotqa as well. Its choice of heads is the reason. It does not lead on code completion.
- All four methods aim their cache at the question. They beat StreamingLLM and H2O on question answering, but lose quality on long summaries at every budget.
- Many inspected failures happen because the method dropped the evidence. Putting the evidence back fixes them, and random rows do not.
- Open limits: one model and automatic scores only.

## Start here

| What you need | Read |
|---|---|
| New answers, core evidence, and complete trace downloads | [Result package](main/results/main_16mib_trace_20261103/README.md) |
| Measurements, completed checks, and outstanding validation | [Results](docs/RESULTS.md) |
| Experimental question, method rationale, settings, and trace semantics | [Protocol](docs/PROTOCOL.md) |
| Verify the evidence, repeat the ICE batch, or run one method | [Reproduction guide](main/REPRODUCE.md) |
| Five failure candidates per method and specific teammate checks | [Candidate review](review/trace_failure_candidates/README.md) |
| Labeling and causal-evidence rules | [Failure-review procedure](docs/FAILURE_REVIEW.md) |
| Assign reviews and record human judgments | [Team review](review/README.md) |
| Controlled tests required for causal explanations | [Diagnostic plan](docs/DIAGNOSTIC_PLAN.md) |
| One-page summary of all experiments and their numbers (for sharing) | [Experiment summary](docs/EXPERIMENT_SUMMARY.md) |
| Budget sweep and users-per-GPU experiments: plan and amendment | [Experiments 2 and 5](docs/EXPERIMENTS_2_AND_5.md) |
| Failure pre-labels and evidence check for all 173 differing answers (Experiment 1) | [Experiment 1 results](experiments/exp1_failure_labels/RESULTS.md) |
| Budget sweep results (Experiment 2) | [Experiment 2 results](experiments/exp2_budget_sweep/RESULTS.md) |
| Users per GPU and decode speed (Experiment 5) | [Experiment 5 results](experiments/exp5_serving/RESULTS.md) |
| Stress tests: needle count, question position, multi-hop, near-duplicates (Experiment 3) | [Experiment 3 results](experiments/exp3_stress/RESULTS.md) |
| Evidence swap on the 20 failure candidates (Experiment 4) | [Experiment 4 results](experiments/exp4_evidence_swap/RESULTS.md) |
| Baselines, more tasks, repeated question, budget-split controls (Experiments 6 to 9) | [Experiments 6 to 9 results](experiments/exp6_9_extensions/RESULTS.md) |
| Historical pilot procedures and source package | [Self-contained pilot folder](pilot/README.md) |
| File locations, manifests, and exclusions | [Artifact guide](ARTIFACTS.md) |

## Repository layout

```text
README.md                 Current experiment and navigation
docs/                     Protocol, results, and analysis procedures
main/
  results/                Result index and private release asset hashes
  REPRODUCE.md            Evidence verification and GPU reproduction
  workspace/              Code, inputs, vendor sources, and new core run
    runs/                 New run except the large traces/ directories
    ice/deployments/      Offline audits, retrieval and Slurm evidence
    ice/logs/             New Slurm output and error logs
  ARTIFACTS.json          Main workspace file inventory
pilot/                    Self-contained historical pilot source/input package
review/                   Twenty candidate reviews, derived alignment, and human-review forms
third_party/              Attribution and exact runtime-wheel instructions
tools/                    Standard-library package and wheel verification
ARTIFACT_MANIFEST.json    SHA-256 inventory of the Git repository payload
```

## Verify the shared files

```bash
python3 tools/verify_package.py
python3 pilot/verify_pilot.py
```

These commands check the Git payload without inference. The repository contains the new core run; large `traces/` directories are supplied separately through a private release. Restore all seven archives into an independent copy of `main/workspace` before running the two complete experiment audits. The [result package guide](main/results/main_16mib_trace_20261103/README.md) gives the exact steps. A core-only checkout is insufficient for those audits.

## Interpretation

All 525 new records matched the locally retained earlier records in generated tokens, input identity, per-head lengths, K/V bytes, and termination. This is an instrumentation-equivalence check. The earlier run did not record retained positions, so old and new position sets cannot be compared.

Retained-position logs identify what was stored. Human answer correctness and causes of individual errors remain unverified; source-grounded review and controlled interventions are separate next steps. Latency and peak GPU memory include tracing overhead.

Earlier main and pilot predictions, scores, and derived failure reviews remain withdrawn from GitHub. Only the new run supplies the team's result evidence. This study compares pinned Factory implementations under its stated conditions; it does not reproduce every setting from the original papers.

Model weights, credentials, caches, and virtual environments are excluded. Exact CUDA wheels remain in the private [runtime-wheels-v1 Release](https://github.com/Kawaislands/bdsa-project/releases/tag/runtime-wheels-v1); see [runtime assets](third_party/RUNTIME_WHEELS.md).

Built with Meta Llama 3. See [third-party notices](THIRD_PARTY_NOTICES.md).
