# Experiment 5 results: users per GPU and decode speed

| | |
|---|---|
| Run | `exp5_serving_20261112T1724Z` |
| Date | 2026-11-12, about 17:48 to 19:05 UTC (about 8 GPU-hours of valid runs) |
| Slurm | correctness checks `6988078` (FullKV, SnapKV, PyramidKV) and `6989532` (Ada-SnapKV, HeadKV); timing `6988343` tasks 0, 1, 2, 5, 6, 7 and `6989533` tasks 3, 4, 8, 9 |
| GPU | NVIDIA L40S (48 GB) for every timing row |
| Plan | [Experiments 2 and 5](../../docs/EXPERIMENTS_2_AND_5.md), including Amendment 1 |
| Data | [rows](results/exp5_serving_20261112T1724Z/rows/), [correctness checks](results/exp5_serving_20261112T1724Z/), [full table](results/exp5_serving_20261112T1724Z/analysis/summary.md) |

## Setup in one paragraph

Each prompt has exactly 4,096 or 7,680 tokens, cut from the frozen main inputs (16 and 7 distinct prompts). Each distinct prompt is prefilled alone with the method's own Factory code, then copied to fill a batch of B users. The whole batch decodes exactly N new tokens (64 or 512) with greedy decoding. Budgets are 2.5%, 10% and 25% of the prompt, byte-matched as in Experiment 2. "Most users" is the largest batch that finished N decode steps without running out of memory. The search starts at a memory-based prediction and steps down by 10%, so the true limit can be up to 10% higher. Step times are CUDA-event medians over 3 timed runs.

## Correctness before timing

The batched decode keeps each method's output:

| Check | FullKV | SnapKV | PyramidKV | Ada-SnapKV | HeadKV |
|---|---|---|---|---|---|
| Batch 1 equals the Factory `generate()` path (10 questions) | pass | pass | pass | pass | pass |
| Batch 8 cache slices byte-identical to batch 1 | pass | pass | pass | pass | pass |
| Batch 8 first token equal to batch 1 (max logit difference 0.27 or less) | pass | pass | pass | pass | pass |
| Batch 8 answers still identical after 64 tokens (reported, not gated) | 7 of 8 | 4 of 8 | 5 of 8 | 6 of 8 | 4 of 8 |

Later tokens can diverge at batch 8 because BF16 matrix products depend on batch shape. Ada-SnapKV and HeadKV decode through an overlay, because the pinned Factory code accepts batch size 1 only. The first version of that overlay kept a second copy of each user's prompt cache alive, and their first timing rows reported too few users. Those rows are kept on ICE as invalid, and the results below come from the fixed overlay.

## Users per GPU

Most users on one L40S, and the ratio to FullKV with the same prompt and output length:

| Prompt | Output | FullKV | SnapKV 2.5% | PyramidKV 2.5% | Ada-SnapKV 2.5% | HeadKV 2.5% | SnapKV 10% | SnapKV 25% |
|---:|---:|---:|---|---|---|---|---|---|
| 4,096 | 64 | 52 | 954 (18×) | 1,061 (20×) | 958 (18×) | 1,061 (20×) | 458 (8.8×) | 199 (3.8×) |
| 4,096 | 512 | 46 | 353 (7.7×) | 317 (6.9×) | 354 (7.7×) | 317 (6.9×) | 235 (5.1×) | 141 (3.1×) |
| 7,680 | 64 | 27 | 849 (31×) | 685 (25×) | 852 (32×) | 687 (25×) | 261 (9.7×) | 108 (4.0×) |
| 7,680 | 512 | 26 | 308 (12×) | 277 (11×) | 308 (12×) | 249 (9.6×) | 169 (6.5×) | 89 (3.4×) |

All 60 cells are in the [full table](results/exp5_serving_20261112T1724Z/analysis/summary.md).

- At a 2.5% budget, one GPU holds 18 to 32 times more users than FullKV when answers are short (64 tokens).
- Long answers shrink the gain. Every generated token adds 0.125 MiB per user for every method. With 512 new tokens that is 64 MiB per user, more than the 13 to 24 MiB the compressed prompt keeps at 2.5%. The gain drops to 7 to 12 times.
- Longer prompts gain more, because FullKV's cost grows with the prompt and the compressed cost grows only with the budget share.
- At the same bytes, the four methods fit similar numbers of users. Most differences are one or two 10% search steps. PyramidKV and HeadKV land one or two steps lower in several cells, for example HeadKV at 25% with 7,680 tokens and 512 new tokens: 64 users against SnapKV's 89. This run does not show why. Uneven per-layer or per-head buffers are a possible cause.
- In three HeadKV cells, the largest batch passed the search once but ran out of memory during its timed repeats (4,096 tokens: 2.5% with 512 new tokens, 10% with 64; 7,680 tokens: 25% with 64). Treat those limits as borderline.

## Speed

| 4,096-token prompt, 2.5% budget, 64 new tokens | FullKV | SnapKV | PyramidKV | Ada-SnapKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| Time to first token (ms) | 336 | 342 | 344 | 370 | 352 |
| Decode step at batch 1 (ms) | 29.1 | 24.8 | 24.7 | 25.1 | 25.1 |
| Decode step at batch 64 (ms) | (fits 52) | 33.9 | 33.7 | 49.6 | 49.6 |
| Tokens/s at the method's most users | 308 | 5,664 | 5,545 | 2,459 | 2,481 |

- Compression adds 2% to 16% to time to first token at 4,096 tokens and 1% to 10% at 7,680 tokens. Ada-SnapKV adds the most. This is the cost of scoring and selecting rows during prefill.
- At batch 1, a compressed decode step is about 15% faster than FullKV's (25 ms against 29 to 30 ms). The model weights dominate each step at batch 1.
- SnapKV and PyramidKV reach about 18 times FullKV's total throughput at 4,096 tokens (about 5,600 against 308 tokens/s).
- Ada-SnapKV and HeadKV decode more slowly than SnapKV at the same bytes once the batch grows: 49.6 against 33.9 ms per step at batch 64, and about 2,500 against 5,600 tokens/s at their limits. The pinned Factory code for these two methods writes a new copy of the whole flat cache at every decode step. This gap measures that implementation, not the idea of uneven per-head budgets. At a 25% budget, where attention over the stored rows takes most of the step, the four methods run at about the same speed.

## Together with Experiment 2

The plan's decision rules say: a method wins on quality only if its paired interval excludes zero. If methods tie, choose by serving gain, then by engine fit (whether the method needs different row counts per layer or per head).

- From 50% down to 2.5% of the prompt, Experiment 2 found no quality difference between any method and FullKV. In that range the methods tie on quality.
- At the same bytes, all four methods fit about the same number of users. SnapKV and PyramidKV have the highest throughput in these implementations. SnapKV also keeps the same row count in every head and layer, which fits paged-memory engines best.
- So, under the plan's rules, SnapKV is the choice for this task at budgets from 2.5% to 50%. At 2.5% it serves 8 to 31 times more users than FullKV with no measurable loss in F1.
- At 1%, only HeadKV kept its quality in Experiment 2. Experiment 5 did not measure a 1% budget, and HeadKV's Factory decode path is slower. A 1% serving run, and a faster batched decode for HeadKV, are the open questions for that budget.

## Limits

- One GPU model (L40S, 48 GB). An 80 GB GPU holds more users. The ratios to FullKV should be similar, because both sides scale with free memory.
- Static batches: all users start and stop together, and prefill runs one request at a time. Engines such as vLLM add and remove requests every step and store the cache in pages, so these numbers describe this Hugging Face and Factory stack, not a production server.
- Prompts are cut from real inputs to a fixed length and repeated within a batch. Answers are not scored. This is a speed workload only.
- Most users is found in 10% steps, and three HeadKV limits are borderline (see above).
- Timings use plain PyTorch, with no CUDA graphs and tracing off.

## Reproduce the tables

```bash
cd experiments/exp5_serving
python3 analyze_serving.py --results results/exp5_serving_20261112T1724Z --output /tmp/exp5-analysis
```
