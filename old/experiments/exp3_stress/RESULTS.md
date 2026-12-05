# Experiment 3 results: stress tests

| | |
|---|---|
| Runs | `exp3_stress_20261112T2300Z` (v1, Slurm job `6996668`, all 12 cells) and `exp3_stress_v2_20261113T0105Z` (v2, job `6998187`, needle cells with 4 to 32 needles only) |
| Date | 2026-11-12/13 |
| GPUs | v1: NVIDIA H200, L40S and A40. Each cell's methods ran in two groups (FullKV, SnapKV, PyramidKV / Ada-SnapKV, HeadKV), and each group ran on one GPU. v2: the same three types |
| Inputs | 600 synthetic inputs of 5,950 to 6,410 tokens ([generator](prepare_stress.py)), 50 per cell |
| Answers | v1: 7,800 (50 FullKV + 4 methods × 3 budgets × 50, per cell), 0 errors, 0 missing. v2: 3,900 (6 cells), 0 errors, 0 missing. All 36 Slurm tasks ended `COMPLETED 0:0` |
| Data | [v1 rows and analysis](results/exp3_stress_20261112T2300Z/), [v2 rows and analysis](results/exp3_stress_v2_20261113T0105Z/) |

## What was tested

The haystack is made of paragraphs from the 150 LongBench multifieldqa_en contexts, in a seeded random order. Facts with invented names are inserted between paragraphs at depths from 5% to 95%. The prompt is the official multifieldqa_en template, so the question comes last. A question-first variant puts the question before the text and ends with a generic instruction, so the last 8 tokens (the observation window of every method) do not contain the question.

| Cell | Inserted facts | Question | Exact match |
|---|---|---|---|
| needles_k (k = 1, 4, 16, 32) | k "The secret code for the *adjective noun* is *6 digits*." | k = 1: that code. k > 1: list every code | All k codes, and no other 6-digit number. Recall = share of codes found |
| multihop | 1 person → company → city chain, plus 3 distractor chains | City of the company the person works for | True city, and no distractor city |
| neardup | Two splits, `X_ZJ` and `X_DL`, of one dataset, with different image counts | Count for one split | Asked count, and not the other count |

Budgets are 1%, 2.5% and 10% of the prompt, in SnapKV rows per head, as in Experiment 2. PyramidKV and HeadKV get capacities with equal bytes, from the same solver. Experiment 2 found that quality starts to fall at 1% and holds at 2.5%. Intervals are 95% paired bootstraps over the 50 instances of a cell.

## Results

Exact match (%). \* means the interval of (method − FullKV) excludes zero.

| Cell | FullKV | SnapKV 1 / 2.5 / 10% | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---|---|---|---|
| needles_1, question last | 100 | 96 / 96 / 98 | 96 / 96 / 100 | 96 / 96 / 100 | 96 / 98 / 100 |
| needles_1, question first | 98 | 92 / 98 / 98 | **90\*** / 98 / 96 | **80\*** / 96 / 96 | 98 / 98 / 96 |
| multihop, question last | 40 | **30\*** / 36 / 40 | **26\*** / 38 / 40 | **26\*** / 34 / 40 | 38 / 38 / 40 |
| multihop, question first | 8 | **0\*** / 4 / 8 | **0\*** / 4 / 10 | **0\*** / 4 / 4 | 8 / 8 / 8 |
| neardup, question last | 98 | 94 / 98 / 98 | 94 / 98 / 98 | 92 / 98 / 98 | 98 / 98 / 98 |
| neardup, question first | 72 | 58 / 62 / 64 | **58\*** / 66 / 74 | **42\*** / 62 / 66 | 68 / 66 / 76 |

Many needles (v2). The main score is recall, the share of the k codes in the answer. \* means the recall interval excludes zero.

| Cell | FullKV | SnapKV 1 / 2.5 / 10% | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---|---|---|---|
| 4 needles, question last | 80 | 48\* / 82 / 92\* | 40\* / 88\* / 92\* | 46\* / 70\* / 88\* | 89\* / 92\* / 87\* |
| 4 needles, question first | 74 | 10\* / 42\* / 74 | 10\* / 47\* / 80 | 4\* / 31\* / 70 | 48\* / 67 / 82\* |
| 16 needles, question last | 71 | 6\* / 15\* / 58\* | 6\* / 16\* / 67 | 6\* / 12\* / 67 | 24\* / 59\* / 67 |
| 16 needles, question first | 75 | 1\* / 9\* / 30\* | 0\* / 10\* / 37\* | 0\* / 5\* / 29\* | 11\* / 28\* / 63\* |
| 32 needles, question last | 64 | 2\* / 5\* / 28\* | 2\* / 4\* / 37\* | 2\* / 5\* / 35\* | 8\* / 24\* / 52\* |
| 32 needles, question first | 70 | 1\* / 3\* / 14\* | 1\* / 3\* / 15\* | 0\* / 2\* / 14\* | 3\* / 9\* / 46\* |

Exact match (all k codes) is 0 to 2% for every method with 16 or 32 needles, FullKV included, so it does not separate methods there. With 4 needles it is FullKV 24% (question last) and 22% (question first). The per-cell exact-match table is in the [v2 summary](results/exp3_stress_v2_20261113T0105Z/analysis/summary.md).

### Findings

- **One fact survives very small caches.** With the question last, all four methods find a single code at 1% of the prompt (60 rows per head) in 48 of 50 cases.
- **Question position matters more than budget.** With the question first, FullKV itself falls from 40% to 8% on multi-hop, and from 98% to 72% on near-duplicates. With the question first, the observation window cannot see the question, so prompt-based selection must guess what to keep. At 1%, Ada-SnapKV loses the most (needle 80%, near-duplicate 42%).
- **Multi-hop breaks first.** At 1%, SnapKV, PyramidKV and Ada-SnapKV drop clearly below FullKV in both positions. With the question first, all three reach 0%. At 2.5%, all methods are within the noise of FullKV.
- **HeadKV-R2 never differs from FullKV** in these six cells, at any budget. This agrees with Experiment 2, where HeadKV was the only method that held at 1%. Its retrieval-head scores give some heads a large budget whatever the prompt says, and it is the least sensitive to question position.
- **Many facts need a large cache, and 10% is not enough.** With 16 or 32 needles, recall at 1% and 2.5% falls to 16% or less for SnapKV, PyramidKV and Ada-SnapKV, against 64% to 75% for FullKV. HeadKV keeps 24% or less at 1%, and 9% to 28% at 2.5%, except 59% in the 16-needle question-last cell. At 10%, only the 16-needle question-last cell comes close to FullKV (PyramidKV, Ada-SnapKV and HeadKV 67 against 71, not significant). With 32 needles, even 10% leaves SnapKV, PyramidKV and Ada-SnapKV at 14% to 37%. A single fact needs little cache, but many facts need many rows, because each code must be kept somewhere.
- **HeadKV-R2 holds best when there are many facts and the question comes first.** At 10% with 32 needles and the question first, HeadKV keeps 46% recall against 14% to 15% for the others. It is still below FullKV's 70%.
- **With 4 needles, a medium cache does better than FullKV.** At 10%, SnapKV and PyramidKV reach 92% recall against FullKV's 80%, and exact match rises from 24% to 66% to 70%. FullKV is not cut off (no answer hits the limit). It stops early: 37 of 50 FullKV answers have no extra number but miss at least one code. One possible reason is that a smaller cache removes much of the haystack, so the codes stand out more. This run does not test that explanation.
- **The model is the ceiling, not only the cache.** FullKV gets 40% on question-last multi-hop. It often answers with a distractor chain's city. Compression adds to an existing weakness.

## Problems and changes

- **v1 multi-needle cells are not valid for exact match.** The answer limit was 16 + 4 tokens per needle. FullKV often wrote each key name next to its code and reached that limit in 13 of 50 answers at k = 4 and 30 of 50 at k = 16. How often a method reached the limit depended on its output style (for example, HeadKV at 1% wrote shorter lists than FullKV and scored 46% against FullKV's 18% at k = 4). So v1's exact match for k ≥ 4 mostly measures output length. Those cells were run again as v2 under a new ID, with "Give only the codes, separated by commas." added to the question and a limit of 16 + 6 tokens per needle. The v1 rows stay in the repository, and the v1 summary still lists them.
- **Paired comparisons span two GPUs per cell** (see GPUs above). This lets tasks fit the 45-minute backfill windows when fairshare was 0. Experiment 2 found 90 of 92 FullKV answers identical between the L40S and the A100 40GB, so the effect should be small. Every row records its GPU.
- PyramidKV's byte match at 1% is −0.8% (granularity at 60 rows). Each answer passed the frozen byte check against its own predicted bytes.
- No traces were kept (home storage is 87% full), so this run does not report retained positions.

## Limits

- Synthetic facts with invented names, one model, prompts of about 6,000 tokens, 50 instances per cell (one instance is 2 points).
- Exact match is strict: "The X_ZJ split contains 4495 images." counts as correct when 4495 was asked, even though the split name is wrong.
- The cells test retrieval of inserted facts, not the multifieldqa_en task itself.

## Reproduce

```bash
# On ICE (tokenizer needs the pinned venv):
python stress/prepare_stress.py --workspace . --output-dir stress/inputs            # v1
python stress/prepare_stress.py --workspace . --output-dir stress/inputs_v2 --v2    # v2
sbatch --export=ALL,EXP_ID=<id> stress/stress.sbatch
sbatch -t 1:30:00 --array=0-11 --export=ALL,EXP_ID=<id>,STRESS_INPUTS=inputs_v2 stress/stress.sbatch
# Scoring (standard library):
python3 analyze_stress.py --results results/<run> --targets results/<run>/targets.jsonl.gz --output /tmp/exp3
```
