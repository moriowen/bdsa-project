# Experiment 4 results: evidence swap

| | |
|---|---|
| Run | `exp4_evidence_swap_20261112T2151Z` |
| Date | 2026-11-12, 21:51 to 22:01 UTC, Slurm job `6993672` on one A100 40GB |
| Cases | The 20 AI-selected failure candidates in [review/trace_failure_candidates](../../review/trace_failure_candidates/README.md), 5 per compressed method, 8 distinct questions, at the completed 16 MiB settings |
| Runs | 140 answers: per case, 1 unchanged, 1 evidence swap, 5 random swaps |
| Data | [per-case table](results/exp4_evidence_swap_20261112T2151Z/analysis/summary.md), [rows](results/exp4_evidence_swap_20261112T2151Z/), [evidence positions](cases.json) |

## What was tested

The trace review found that compressed methods often dropped the source text an answer needs. That shows the drop and the wrong answer happen together. This experiment tests whether giving the evidence back changes the answer.

For each case, the method runs three ways on the same GPU in one job:

1. **Unchanged.** The method's normal prefill. It must reproduce the stored 16 MiB answer, and it did in all 20 cases.
2. **Evidence swap.** Inside the method's own row selection, every target-evidence position that a KV head did not keep replaces one of that head's lowest-scoring kept rows. The cache keeps its size, layout and computation path.
3. **Random swap, 5 seeds.** The same rows are evicted, but they are filled with random positions that the head did not keep and that are not evidence.

Target evidence is the union of the quotes marked "target" in each case file, mapped to exact input positions with the verified alignment (38 to 157 tokens per case). Input positions 0 to 3 (`<|begin_of_text|>` and the chat header) are never evicted. A first run without that rule broke generation in heads with small budgets, so it was discarded (see Checks).

This is an oracle-guided diagnostic. It uses the known answer evidence, so it is not a method anyone could deploy.

## Results

| Criterion | Cases (of 20) |
|---|---:|
| Evidence-swap F1 is higher than all 5 random swaps | 14 |
| Evidence-swap F1 reaches FullKV's F1, and no random swap does | 6 |
| Evidence-swap answer is token-identical to FullKV's | 1 (Ada-SnapKV #1) |
| Any random swap reaches FullKV's F1 or answer | 0 |

By question:

- **#78 (dataset list), all four methods.** Unchanged, each method invents later years (URPC2021 to URPC2025) or repeats URPC2020. With the evidence swap, all four list `URPC2020_ZJ` and `URPC2020_DL`, the two names they had missed. HeadKV also adds UDD, as FullKV does. No random swap produced either name. The answers still differ from FullKV in other ways: PyramidKV and Ada-SnapKV continue counting down to earlier years.
- **#1 (scaling formula), all four methods.** With the evidence swap, every method writes the source formula with both `(1+Δ)` factors. Ada-SnapKV's answer becomes identical to FullKV's. Random swaps keep the wrong formula. F1 is 62.5 for SnapKV, PyramidKV and HeadKV, below FullKV's 80, although the formula itself matches the source text.
- **#50 (publication title), all four methods.** The evidence swap gives a correct title in the requested journal (F1 54 to 73 against FullKV's 54). Random swaps stay at 18 to 28.
- **#30 (model list), SnapKV and Ada-SnapKV.** SnapKV names all five models (F1 100, against at most 37.5 for random swaps). Ada-SnapKV reaches 90.9, against at most 66.7.
- **#65 (rising then falling relationship).** F1 penalizes the full answer here, because FullKV's correct answer is longer than the reference. By text: with the evidence swap, PyramidKV and Ada-SnapKV add the omitted "after reaching a peak, it begins to decline" clause. No random swap does. HeadKV adds a decline, but it also brings in an unrelated "distance between the two environments" phrase. This is mixed.
- **#34 (derivative), HeadKV.** The evidence swap brings back the missing cosine term (`6x² cos(x²) + sin(x²)`), and random swaps do not. F1 barely moves. FullKV's own answer for this case is incomplete, so the Phase 1 review deferred it.
- **No evidence effect:** PyramidKV #63 (the evidence swap gives "The square root of the amplitude.", and so does a random swap, at the same F1 of 66.7) and SnapKV #56 (the evidence swap changes the sign order, but not to FullKV's answer).

## What this shows

In most of these candidate failures, the method's answer depends on access to the specific evidence positions it dropped. Giving those positions back repairs the missing detail, and giving back the same number of random positions does not. This holds for all four methods on #1, #50 and #78. It supports the "evidence lost" explanation in the Phase 1 HeadKV review and the candidate files, under this intervention.

What it does not show:

- That eviction is the only cause. In 13 of the 14 F1 improvements, the answer is still not identical to FullKV.
- That these are confirmed failures. The cases were selected by AI. Only the four HeadKV cases #1, #50, #65 and #78 carry a human-approved label (Phase 1 review).
- The size of the effect under a gentle intervention. The evidence swap replaces many rows: 4,297 to 25,650 rows per case, out of 8,960 to 40,192 evidence slots (evidence positions times 256 heads). Random swaps of the same size are the control for that.
- Anything about a failure to rescue. For #63 and #56, the evidence may be stored in other positions or layers, or the question may need more than the quoted text.

## Checks

- All 20 unchanged runs reproduced the stored 16 MiB answers token for token on the A100 40GB.
- Every answer passed the frozen runner's cache-shape, stop and byte checks. Swaps keep the cache size exactly.
- **First run discarded.** Run `exp4_evidence_swap_20261112T2130Z` (job `6993293`, L40S) evicted every non-evidence row in heads with small budgets, including the first prompt tokens. Generation broke in both the evidence and random conditions (for example `"O @} # # # …"`), so its numbers measure that damage. It stays on ICE and outside this repository. The rerun protects input positions 0 to 3. Each row records how many heads had all their evictable rows replaced.
- Slurm marks both jobs FAILED (exit 1) although the script printed `code=0` and all 140 rows are present. The exit code most likely comes from the job's cleanup step. The data was checked row by row.

## Limits

- 20 selected cases, 8 questions, one model, one task, at the 16 MiB budget.
- F1 is word overlap, so text checks are used where F1 misleads (#1, #34 and #65).
- Evidence quotes come from the candidate files. A different choice of evidence could change individual results.
- The step-4 reverse test (removing evidence from a correct FullKV cache) from [the diagnostic plan](../../docs/DIAGNOSTIC_PLAN.md) was not run.

## Reproduce the table

```bash
cd experiments/exp4_evidence_swap
python3 analyze_swap.py --results results/exp4_evidence_swap_20261112T2151Z --output /tmp/exp4-analysis
```
