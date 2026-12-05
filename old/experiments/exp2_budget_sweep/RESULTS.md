# Experiment 2 results: budget sweep

| | |
|---|---|
| Run | `exp2_budget_sweep_20261112T1710Z` |
| Date | 2026-11-12, 17:20 to 17:53 UTC (about 2.6 GPU-hours) |
| Slurm | array `6987931` (one task per level); Ada-SnapKV reruns `6988259`, `6988260` |
| GPUs | A100 40GB for levels 50% and 2.5%; L40S for 25%, 10%, 5% and 1%. All five methods of a level ran on one GPU. |
| Answers | 2,760 main answers (6 levels × 5 methods × 92 questions) and 90 repeats. None missing. |
| Plan | [Experiments 2 and 5](../../docs/EXPERIMENTS_2_AND_5.md), including Amendment 1 |
| Data | [answers.jsonl.gz](results/exp2_budget_sweep_20261112T1710Z/answers.jsonl.gz), [run record](results/exp2_budget_sweep_20261112T1710Z/run_record.json), [full tables](results/exp2_budget_sweep_20261112T1710Z/analysis/summary.md) |

F1 is LongBench word overlap, not correctness. "Delta" is the method's F1 minus FullKV's F1 from the same Slurm task, with a paired bootstrap 95% interval over the 92 questions.

## Quality against budget

| Budget (share of prompt) | Mean prefill K/V | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---|---|---|---|
| 50% | 297 MiB | +0.21 (-1.8 to +2.2) | -0.34 (-2.5 to +1.5) | +0.07 (-1.7 to +1.8) | -0.74 (-2.9 to +0.9)\* |
| 25% | 148 MiB | -1.11 (-3.6 to +1.4) | -0.89 (-3.5 to +1.3) | +0.17 (-2.0 to +2.4) | +1.44 (-0.7 to +3.5) |
| 10% | 59 MiB | +0.91 (-2.6 to +4.8) | +0.41 (-3.4 to +4.5) | +1.41 (-1.9 to +5.1) | +0.02 (-2.8 to +2.7) |
| 5% | 30 MiB | +0.29 (-3.4 to +4.3) | +0.72 (-3.3 to +4.9) | -0.46 (-4.2 to +3.6) | -0.00 (-3.5 to +3.4) |
| 2.5% | 15 MiB | -1.36 (-5.7 to +3.1) | -1.38 (-5.2 to +2.3) | -2.63 (-7.3 to +2.1) | -0.85 (-4.5 to +2.7) |
| 1% | 6 MiB | **-9.07 (-14.2 to -4.2)** | **-11.06 (-16.5 to -6.1)** | **-8.37 (-13.8 to -3.0)** | -1.95 (-6.4 to +2.5) |

FullKV stores 168 to 1,010 MiB per question. Bold intervals exclude zero. \*HeadKV at 50% stores about 9% fewer bytes than the others (269 MiB), because its per-head budgets clip at the prompt length (see Amendment 1).

What the table shows:

- From 50% down to 2.5% of the prompt, no compressed method's F1 is distinguishable from FullKV. Every interval includes zero.
- At 1%, SnapKV, PyramidKV and Ada-SnapKV each lose 8 to 11 points, and the loss is clear. HeadKV loses 1.95 points, and its interval still includes zero.
- Breaking point, as the plan defines it (F1 more than 2 points below FullKV): SnapKV and PyramidKV at 1%; Ada-SnapKV at 2.5% (-2.63, interval includes zero) and clearly at 1%; HeadKV not reached at any tested level.
- The completed 16 MiB run kept 1.6% to 9.5% of each prompt (2.7% for the median prompt). Its deltas (-0.8 to -2.8, all intervals including zero) agree with this sweep.

## Method against method

60 pairwise intervals were computed (10 pairs × 6 levels), so about 3 could exclude zero by chance. A comparison counts as settled only when the all-questions interval and the matched-bytes-only interval agree.

| Level | Comparison | Difference in F1 | Settled |
|---|---|---|---|
| 1% | HeadKV minus SnapKV | +7.1 (all questions, 2.8 to 11.8); +5.7 (86 matched, 1.3 to 10.5) | yes |
| 1% | HeadKV minus PyramidKV | +9.1 (all, 4.8 to 13.9); +8.1 (40 matched, 2.4 to 14.8) | yes |
| 1% | HeadKV minus Ada-SnapKV | +6.4 (all, 2.7 to 10.2); matched-only interval includes zero | no |
| 25% | HeadKV minus SnapKV | +2.6 (0.1 to 5.0) | yes, but near zero |
| 25% | HeadKV minus PyramidKV | +2.3 (0.1 to 4.9) | yes, but near zero |
| 5% | PyramidKV minus Ada-SnapKV | +1.2 (all, 0.1 to 2.5); matched-only interval includes zero | no |

Only the 1% result is strong: at that budget HeadKV keeps clearly more quality than SnapKV and PyramidKV. The two 25% results barely exclude zero and could be among the chance findings. All other pairs are ties at this sample size.

## How many answers change

| Level | Answers token-identical to FullKV (of 92) |
|---|---|
| 50% | SnapKV 69, PyramidKV 79, Ada-SnapKV 77, HeadKV 81 |
| 10% | 53, 53, 55, 57 |
| 1% | 32, 31, 32, 49 |

Even at 50% of the prompt, 11 to 23 answers change. Mean F1 still holds, so on average these changes do not lower word overlap. Whether they are correct needs human review.

Critical budget is the smallest level at which a question's answer is still token-identical to FullKV, at that level and every larger one. HeadKV keeps 45 of 92 questions identical all the way to 1%. The other methods keep 28 or 29. Using "F1 at least FullKV's" instead of identity, 54 to 67 questions survive to 1%. Four to seven questions per method are not monotone (identical at a smaller budget but not at a larger one).

## What the budget-hungry questions share

Spearman correlation between how far a question tolerates compression and three automatic features:

| Feature | SnapKV | PyramidKV | Ada-SnapKV | HeadKV |
|---|---:|---:|---:|---:|
| Prompt length | -0.21 | -0.22 | -0.17 | -0.30 |
| Position of the reference answer in the document | 0.18 | 0.15 | 0.06 | 0.00 |
| Number of times the reference answer appears | 0.23 | 0.23 | 0.23 | 0.11 |

Longer prompts need a larger share of their cache, even though the budget already grows with length. Answers that appear several times in the document survive compression a little more often. Answer position shows no clear pattern. These are weak correlations on 92 questions, and the answer position is a string match against the reference, not a human-marked evidence span.

## Checks

- Every compressed answer passed the frozen runner's shape, stop and trace checks. Its measured prefill bytes also matched the prediction for its capacity setting.
- All 90 repeats (3 questions × 5 methods × 6 levels) were token-identical to their main answers on the same GPU.
- FullKV on the A100 40GB matched the completed A100 80GB run on 92 of 92 answers. On the L40S it matched 90 of 92, and FullKV's F1 was 47.52 instead of 47.18. The GPU model alone moves F1 by about 0.3 points, which is why each level ran on one GPU.
- The first byte check rejected 12 Ada-SnapKV answers at 1%, 2.5% and 5%, because it assumed SnapKV's total. Those questions were rerun on the same GPU model after the fix (Amendment 1). The rejected rows are kept in the run record.

## Limits

- One model, one task (`multifieldqa_en`), 92 questions. F1 is not correctness, and no human has labeled these answers.
- Levels ran on two GPU models, so comparisons across levels mix GPU effects of about 0.3 F1 points. Comparisons within a level do not.
- Byte matching was not possible everywhere (PyramidKV at small budgets, HeadKV at 50% and in 6 questions at 1%). The matched-only intervals above handle this.
- These are the pinned Factory implementations. Methods differ in attention code paths as well as in allocation, so a gap is not only an allocation effect.
- Retained-position traces for all 2,850 answers (6.9 GB) are on ICE under `~/bdsa-runs/exp2_budget_sweep_20261112T1710Z/`, not in this repository.

## Reproduce the analysis

```bash
cd experiments/exp2_budget_sweep
python3 score_sweep.py --workspace ../../main/workspace \
  --results results/exp2_budget_sweep_20261112T1710Z --output /tmp/exp2-analysis
```
