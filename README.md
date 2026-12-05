# Lost in Compression — Experiment A

An empirical comparison of FullKV, SnapKV, PyramidKV, Ada-SnapKV and HeadKV-R2 on **the same 50 inputs from five LongBench v1 tasks**, with a common compressed prefill KV budget of approximately **16 MiB (128 positions per native KV head on average)**.

**Current run:** `expA_128_20261125_v1`, ICE Slurm job `7325778`. Completed on **November 25, 2026 at 19:54 Eastern**, in **2 h 21 min 52 s**. This study uses newly generated results; previous experiment outputs are not pooled into it.

| Read | Contents |
|---|---|
| [Experimental design](experiment_a/DESIGN.md) | Questions, selection, methods, budget, timing and memory definitions |
| [Results and limitations](experiment_a/RESULTS.md) | Task-specific quality, generation time, output length and memory |
| [All 50 side-by-side cases](experiment_a/cases/README.md) | Source context and all five answers for each input |
| [Review guide](experiment_a/REVIEW_GUIDE.md) | What each person should check; facts versus possible explanations |
| [Reproduce and verify](experiment_a/REPRODUCE.md) | Full artifacts, checksums, CPU audit and ICE execution |
| [Frozen source workspace](workspace/) | Exact code, configuration, tokenizer metadata and dependency locks |
| [Archived previous repository](old/ARCHIVE_NOTICE.md) | All 897 previously tracked files, preserved without content changes |

## What is complete

- 250 reference answers and official task-specific scores.
- 250 retained-position traces, all matching the reference generated tokens.
- 1,250 timed generations: five repetitions for every input–method condition, all matching the reference tokens.
- 75 excluded probe generations, plus excluded warmups. The prospective probe rule selected five repetitions; this is **not** a verified professor requirement to run twenty times.
- ICE collection audit and an independent local CPU re-audit passed. All **2,664 original run files** matched their SHA-256 inventory; locally regenerated comparison tables were identical.

**Human correctness review is pending.** The automatic scores are not human judgments, FullKV is not ground truth, and retaining a token does not prove the model used it. No causal intervention experiment was performed in Experiment A.

## Reading the results

The task metrics are QA F1, ROUGE-L, and code edit similarity, displayed on a 0–100 scale. They are **not combined into one accuracy score**. Each task has only ten selected inputs; results describe this sample and implementation.

Reduced KV storage did not consistently reduce generation time. The [results](experiment_a/RESULTS.md) report quality, output length and timing together, using the planned mean of ten per-input timing medians as the primary task latency. Short/long groups contain different questions, so they do not isolate the causal effect of input length.

Full records, traces and source mappings are in the [private artifact release](https://github.com/Kawaislands/bdsa-project/releases/tag/experiment-a-128-20261125). The repository contains readable tables, case pages, audit evidence and exact source; model weights are obtained separately with authorized access.
