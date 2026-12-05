# Experiments 6 to 9 results: baselines, more tasks, repeated question, budget-split controls

| | |
|---|---|
| Runs | `exp6_9_mfqa_20261113T0520Z` (6 Slurm jobs `7003732` to `7003737`, one per budget), `exp7_tasks_20261113T0430Z` (job `7002448`, 16 tasks), `exp8_qboth_20261113T0430Z` (job `7002449`, 12 tasks) |
| Date | 2026-11-13 |
| GPUs | Exp 6/9: H200, except the 5% budget (A40). Exp 7: L40S, plus A40 for part of gov_report. Exp 8: H200, L40S and A40. Each task runs every method on the same questions on one GPU, so paired comparisons never cross GPUs (except "repeated vs question first" in Exp 8, which pairs with Experiment 3 rows) |
| Answers | 21,616: Exp 6/9 4,416, Exp 7 13,300, Exp 8 3,900. 0 errors, 0 missing. All 34 Slurm tasks ended `COMPLETED 0:0` |
| Code | [prepare_ext.py](prepare_ext.py), [ext_runner.py](ext_runner.py), [ext.sbatch](ext.sbatch), [analyze_ext.py](analyze_ext.py), [pack_results.py](pack_results.py) |
| Data | [results/](results/): packed rows, targets and `analysis/summary.md` per run |

A first Exp 6/9 job (`7002447`, run `exp6_9_mfqa_20261113T0430Z`) failed: its six budget tasks appended to the same output files at the same time. That run is discarded. The rerun used one job and one run folder per budget.

Bytes: every compressed answer stores the bytes its solver predicted. Ada-SnapKV differs from SnapKV by at most 0.1% (its own rounding). HeadKV stores about 9% less at 50% (budgets capped at the prompt length) and up to 30% more on 9 short prompts at 1% (its minimum per head), as in Experiment 2. StreamingLLM, H2O and Ada with equal budgets store exactly SnapKV's bytes.

Scores are the official LongBench metric for each task (F1, ROUGE-L, retrieval accuracy, code edit similarity), times 100. They are automatic scores, not accuracy. \* means the 95% paired-bootstrap interval excludes zero.

## Experiment 6: simple baselines on multifieldqa_en

Why: SnapKV, PyramidKV, Ada and HeadKV all pick tokens with the attention of the last 8 prompt tokens. Two simpler rules show whether that choice matters. StreamingLLM keeps the first 4 tokens plus the most recent ones and ignores content. H2O keeps the tokens with the most attention summed over every prompt position, so it does not focus on the question. Both get exactly SnapKV's bytes.

Mean F1 and the difference from SnapKV at the same budget:

| Budget | FullKV | SnapKV | StreamingLLM | H2O |
|---|---:|---:|---|---|
| 50% | 47.6 | 47.8 | 35.2 (−12.6\*) | 47.5 (−0.3) |
| 25% | 47.6 | 46.6 | 31.3 (−15.3\*) | 42.8 (−3.8\*) |
| 10% | 47.6 | 48.7 | 30.4 (−18.3\*) | 39.2 (−9.5\*) |
| 5% | 48.3 | 47.9 | 27.4 (−20.5\*) | 36.6 (−11.2\*) |
| 2.5% | 47.6 | 45.4 | 27.3 (−18.1\*) | 34.4 (−11.1\*) |
| 1% | 47.6 | 38.8 | 24.7 (−14.1\*) | 30.1 (−8.8\*) |

StreamingLLM loses 12 points even when it keeps half the prompt. H2O matches FullKV at 50% and falls behind from 25% down. SnapKV at 2.5% scores higher than H2O at 25%. Choosing tokens by what the question attends to is what lets the four methods compress so far on this task.

## Experiment 7: four more LongBench tasks

Why: Experiments 0 to 5 used one task. These four tasks need different things: hotpotqa needs facts from two documents, gov_report needs a 512-token summary of a whole report, passage_retrieval_en asks which of 30 paragraphs a summary came from, and lcc continues code (no chat template). Prompts above 7,968 tokens are cut in the middle, as in the official LongBench script. hotpotqa, passage_retrieval_en and lcc use 200 questions each, gov_report uses 100.

Difference from FullKV at 10% / 2.5% / 1%:

| Task (FullKV) | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 | StreamingLLM | H2O |
|---|---|---|---|---|---|---|
| hotpotqa (49.1) | −0.6 / −0.9 / −2.6\* | −0.5 / −0.9 / −3.1\* | −0.2 / −0.4 / −4.0\* | −1.0\* / −0.4 / −1.1 | −5.3\* / −6.6\* / −8.7\* | −4.0\* / −3.8\* / −5.9\* |
| gov_report (30.9) | −6.3\* / −10.0\* / −13.0\* | −6.8\* / −10.1\* / −13.0\* | −6.3\* / −9.8\* / −11.6\* | −4.9\* / −9.0\* / −11.1\* | −8.2\* / −13.1\* / −15.1\* | −3.6\* / −7.4\* / −9.0\* |
| passage_retrieval_en (73.5) | 0.0 / −1.0 / −1.5 | 0.0 / −1.0 / −1.0 | 0.0 / −0.5 / −1.5 | +0.5 / −0.5 / −0.5 | −1.5 / −0.5 / −1.5 | −4.5\* / −13.5\* / −6.0\* |
| lcc (60.6) | +0.3 / −3.9\* / −10.9\* | −3.0\* / −5.7\* / −12.9\* | +1.4 / −5.2\* / −10.3\* | +3.1\* / −2.9 / −10.8\* | −1.1 / −7.5\* / −13.8\* | −6.9\* / −14.6\* / −18.9\* |

- hotpotqa repeats the multifieldqa_en pattern: no real loss down to 2.5%, and at 1% SnapKV, PyramidKV and Ada lose 2.6 to 4.0 points while HeadKV's loss is not significant.
- gov_report is the hard case. The four methods lose 5 to 7 points already at 10%. A summary needs the whole report, and a question-driven window has no question to aim at. Here H2O beats SnapKV at every budget (+2.6 to +4.0, all significant), the only place a baseline wins.
- passage_retrieval_en barely changes for any attention-window method, even at 1%. H2O is the exception.
- lcc holds at 10% and drops at 2.5% and 1% for every method. HeadKV does not lead at 1% here.

## Experiment 8: question first, repeated at the end

Why: in Experiment 3, the methods failed when the question came before the text. The methods choose tokens with the last 8 prompt tokens, and in those prompts the last tokens held only a generic instruction. This test keeps the same inputs, seeds and facts as Experiment 3's question-first cells, and adds the question again at the end. If the failures came from the window not seeing the question, they should go away.

Exact match (cells with one answer) or code recall (4 to 32 facts), Experiment 3 question first → this run, at 1% / 2.5% / 10%. \* marks a significant change from Experiment 3.

| Cell | FullKV | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---|---|---|---|---|
| 1 fact | 98 → 100 | 92→98 / 98→98 / 98→98 | 90→98 / 98→98 / 96→98 | 80→98\* / 96→98 / 96→98 | 98→98 / 98→98 / 96→98 |
| Multi-hop | 8 → 48\* | 0→16\* / 4→40\* / 8→48\* | 0→18\* / 4→42\* / 10→50\* | 0→8\* / 4→32\* / 4→48\* | 8→48\* / 8→52\* / 8→52\* |
| Near-duplicates | 72 → 96\* | 58→94\* / 62→96\* / 64→96\* | 58→96\* / 66→96\* / 74→96\* | 42→96\* / 62→96\* / 66→96\* | 68→96\* / 66→96\* / 76→96\* |
| 4 facts (recall) | 74 → 82\* | 10→52\* / 42→84\* / 74→94\* | 10→47\* / 47→84\* / 80→94\* | 4→44\* / 31→68\* / 70→92\* | 48→75\* / 67→84\* / 82→87 |
| 16 facts (recall) | 75 → 74 | 1→8\* / 9→14\* / 30→36\* | 0→7\* / 10→14\* / 37→52\* | 0→8\* / 5→13\* / 29→40\* | 11→18\* / 28→36\* / 63→69\* |
| 32 facts (recall) | 70 → 72 | 1→2\* / 3→7\* / 14→16 | 1→3\* / 3→6\* / 15→25\* | 0→2\* / 2→5\* / 14→20\* | 3→7\* / 9→17\* / 46→51\* |

FullKV itself also improves on multi-hop and near-duplicates, so part of the gain comes from the prompt, not the cache. The right test is the gap to FullKV in the same prompt:

- With one to four facts, the gap closes at 2.5% and 10%. Multi-hop and near-duplicates are within 8 points of FullKV for every method at those budgets, and none of those gaps is significant except Ada multi-hop at 2.5% (−16\*). So the window not seeing the question explains most of the question-first failures in Experiment 3.
- At 1%, SnapKV, PyramidKV and Ada still lose 30 to 40 points on multi-hop, and HeadKV loses none. The budget is the limit there.
- With 16 or 32 facts, repeating the question helps by only 1 to 15 recall points, and every method stays far below FullKV's 72 to 74. Many facts fail because the cache is too small, not because of where the question is. HeadKV keeps about twice the recall of the others.

## Experiment 9: budget-split controls

Why: Ada-SnapKV and HeadKV split the budget unevenly across heads, and they also run on a different cache and attention code path from SnapKV and PyramidKV. Two controls separate these effects on multifieldqa_en at all six budgets.

- Ada with equal head budgets (`floor_ratio = 1.0`) runs Ada's code path with SnapKV's split.
- HeadKV with shuffled head budgets keeps HeadKV's code and the same set of per-head budgets, but gives them to random heads (seed 20261112, whole KV-head groups), so the bytes are equal.

| Budget | SnapKV | Ada, equal split | Ada-SnapKV (vs equal split) | HeadKV-R2 | HeadKV, shuffled (vs HeadKV) |
|---|---:|---:|---|---:|---|
| 50% | 47.8 | 47.8 | 47.5 (−0.3) | 46.7 | 45.5 (−1.3) |
| 25% | 46.6 | 46.6 | 47.5 (+0.8) | 48.7 | 46.6 (−2.1) |
| 10% | 48.7 | 48.7 | 48.0 (−0.7) | 47.2 | 42.6 (−4.5\*) |
| 5% | 47.9 | 47.9 | 48.3 (+0.5) | 48.6 | 43.0 (−5.6\*) |
| 2.5% | 45.4 | 45.4 | 44.4 (−1.0) | 46.7 | 35.5 (−11.2\*) |
| 1% | 38.8 | 38.8 | 38.8 (0.0) | 45.9 | 28.7 (−17.2\*) |

- Ada with equal head budgets gives SnapKV's answer token for token in 551 of 552 cases. The different code path does not change the answers, so any gap between Ada-SnapKV and SnapKV comes from the budget split alone.
- Ada's adaptive split is never significantly better or worse than an equal split on this task.
- Giving HeadKV's budgets to the wrong heads costs 4 to 17 points from 10% down, and at 1% the shuffled version is 10 points below SnapKV. HeadKV's advantage at small budgets comes from its head importance scores, which pick heads that matter for retrieval.

## What these add to the comparison

- The four methods share one strength that simple rules lack: they choose tokens with the question's attention. That is why they hold FullKV quality down to 2.5% on question-answering tasks.
- The same strength becomes a weakness when the window does not contain a question. Long summaries (gov_report) lose quality at every budget, and H2O does better there.
- HeadKV-R2's lead at 1% holds on hotpotqa, multi-hop and many-fact prompts, and the shuffle control shows it comes from which heads get the budget. It does not hold on code completion.
- Ada-SnapKV's adaptive split adds nothing measurable over SnapKV on multifieldqa_en.

## Limits

- One model. gov_report and lcc use seeded subsets (100 and 200).
- Exp 8 compares against Experiment 3 rows, which could have run on a different GPU. FullKV scores move by about 0.3 F1 across GPU types.
- H2O in the pinned Factory code computes the full attention matrix of the prompt, so its tasks avoided the A100 40GB.
