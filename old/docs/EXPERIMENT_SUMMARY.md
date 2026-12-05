# KV-cache compression study: summary of all experiments

Model: Meta-Llama-3-8B-Instruct (BF16). Task: LongBench `multifieldqa_en`, 92 questions, unless a row says otherwise. Methods: FullKV (no compression), SnapKV, PyramidKV, Factory Ada-SnapKV and Factory HeadKV-R2, all from the pinned KVCache-Factory code. Compressed methods are compared at equal prefill K/V bytes. Results as of 2026-11-13, branch `main`.

F1 is LongBench word overlap with the reference answer. It is a score, not a share of correct answers. "Significant" means a 95% paired-bootstrap interval of (method minus FullKV) that excludes zero.

## All experiments at a glance

| # | Experiment | Question | What ran | Size | Hardware | Main result |
|---|---|---|---|---|---|---|
| 0 | Main run (`main_16mib_trace_20261103`) | How do the methods compare at about 16 MiB of prefill K/V? | All 5 methods with retained-position traces | 525 answers | A100 80GB | F1: FullKV 47.18, SnapKV 46.21, PyramidKV 44.39, Ada-SnapKV 46.39, HeadKV 46.00. No difference from FullKV is significant. |
| 1 | Failure labels and evidence check | Which differing answers are real failures, and did the method keep the evidence? | AI pre-labels and trace-based evidence retention, no new inference | 173 differing answers | Laptop | 51 answers pre-labeled worse than FullKV (20 known candidates plus 31 new). Evidence retention does not separate failures from non-failures. Labels are not yet human-checked. |
| 2 | Budget sweep | How small can the cache get before quality drops? | 6 budgets, 50% down to 1% of each prompt | 2,760 answers + 90 repeats | A100 40GB, L40S | No method differs from FullKV from 50% down to 2.5%. At 1%, SnapKV, PyramidKV and Ada-SnapKV lose 8 to 11 F1 points; HeadKV loses 2 (not significant). |
| 3 | Stress tests | Which kinds of questions break compression first? | Synthetic inputs of about 6,000 tokens at 1%, 2.5% and 10% | 11,700 answers (600 inputs) | H200, L40S, A40 | Single facts survive 1%. Many facts (16 to 32) and question-first prompts break SnapKV, PyramidKV and Ada-SnapKV. HeadKV holds best. |
| 4 | Evidence swap | Does putting the dropped evidence back fix the answer? | Swap evidence into the cache at the same size, against 5 random swaps | 140 answers (20 cases) | A100 40GB | Evidence beats all 5 random swaps in 14 of 20 cases. It reaches FullKV's F1 in 6 cases, where no random swap does. |
| 5 | Users per GPU | How many users fit on one GPU, and how fast? | Batched decode, 4,096 and 7,680 token prompts, 64 and 512 output tokens | 60 serving cells | L40S 48GB | At 2.5%, 18 to 32 times more users than FullKV for short answers, 7 to 12 times for long answers. SnapKV and PyramidKV decode fastest. |
| 6 | Simple baselines | Does choosing tokens with the question's attention matter? | StreamingLLM (4 sinks plus recent tokens) and H2O at SnapKV's bytes, 6 budgets | 1,104 answers | H200, A40 | Yes. StreamingLLM loses 12 to 23 F1 points at every budget, even 50%. H2O matches FullKV at 50% and loses 5 to 18 points below. |
| 7 | More LongBench tasks | Do the results hold beyond multifieldqa_en? | hotpotqa, passage_retrieval_en, lcc (200 each), gov_report (100), at 1%, 2.5% and 10% | 13,300 answers | L40S, A40 | hotpotqa and passage retrieval behave like multifieldqa_en. gov_report summaries lose 5 to 13 points at every budget, and H2O beats SnapKV there. Code completion drops at 2.5% and below for every method. |
| 8 | Question first, repeated at the end | Do question-first failures come from the window not seeing the question? | Experiment 3 question-first inputs with the question added at the end | 3,900 answers | H200, L40S, A40 | Mostly yes for 1 to 4 facts at 2.5% and 10%. Not for 16 to 32 facts, which stay far below FullKV: the cache is too small. |
| 9 | Budget-split controls | Is a gap caused by the per-head split or by the code path? Do HeadKV's head choices matter? | Ada with equal head budgets, HeadKV with shuffled head budgets, 6 budgets | 1,104 answers | H200, A40 | Ada's code path with an equal split gives SnapKV's answers token for token (551 of 552). Ada's adaptive split never helps significantly. Shuffling HeadKV's head budgets costs 4 to 17 points from 10% down. |

## Experiment 1: failure pre-labels (AI-written, not yet human-checked)

| Method | Answers that differ from FullKV | Worse | Same | Better | Unclear |
|---|---:|---:|---:|---:|---:|
| SnapKV | 43 | 13 | 25 | 3 | 2 |
| PyramidKV | 43 | 12 | 22 | 4 | 5 |
| Ada-SnapKV | 46 | 16 | 25 | 3 | 2 |
| HeadKV-R2 | 41 | 10 | 26 | 2 | 3 |

FullKV itself is wrong or incomplete on 19 of the 51 questions involved. Almost every evidence token stays in at least one attention head, but each head keeps only about 10% of them, in both worse and same cases.

## Experiment 2: F1 change against FullKV, by budget

Budget is the share of each prompt kept, in rows per head. Values are F1 points. Bold values are significant.

Read the rows from 50% to 2.5% as "no measurable change", not as a ranking. Every interval in those rows includes zero, and each one is about 4 to 9 points wide (HeadKV: −2.9 to +0.9 at 50%, −0.7 to +3.5 at 25%). One question is worth up to about 1 point of the mean, and only 8 to 20 of the 92 HeadKV answers change score at 50% and 25%. Also, HeadKV at 50% stores about 9% fewer bytes than the others (269 MiB), because its large per-head budgets are capped at the prompt length.

| Budget | Mean K/V kept | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---:|---:|---:|---:|
| 50% | 297 MiB | +0.2 | -0.3 | +0.1 | -0.7 |
| 25% | 148 MiB | -1.1 | -0.9 | +0.2 | +1.4 |
| 10% | 59 MiB | +0.9 | +0.4 | +1.4 | +0.0 |
| 5% | 30 MiB | +0.3 | +0.7 | -0.5 | -0.0 |
| 2.5% | 15 MiB | -1.4 | -1.4 | -2.6 | -0.9 |
| 1% | 6 MiB | **-9.1** | **-11.1** | **-8.4** | -2.0 |

FullKV stores 168 to 1,010 MiB per question. At 1%, HeadKV beats SnapKV by 7.1 points and PyramidKV by 9.1 points (both significant). HeadKV keeps 45 of 92 answers word-for-word identical to FullKV at 1%, against 28 to 29 for the others.

## Experiment 3: stress tests

Exact match (%) at 1% / 2.5% / 10% of the prompt. Significant drops against FullKV are marked \*.

| Test | FullKV | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---|---|---|---|
| 1 fact, question last | 100 | 96 / 96 / 98 | 96 / 96 / 100 | 96 / 96 / 100 | 96 / 98 / 100 |
| 1 fact, question first | 98 | 92 / 98 / 98 | 90\* / 98 / 96 | 80\* / 96 / 96 | 98 / 98 / 96 |
| Multi-hop, question last | 40 | 30\* / 36 / 40 | 26\* / 38 / 40 | 26\* / 34 / 40 | 38 / 38 / 40 |
| Multi-hop, question first | 8 | 0\* / 4 / 8 | 0\* / 4 / 10 | 0\* / 4 / 4 | 8 / 8 / 8 |
| Near-duplicate names, question last | 98 | 94 / 98 / 98 | 94 / 98 / 98 | 92 / 98 / 98 | 98 / 98 / 98 |
| Near-duplicate names, question first | 72 | 58 / 62 / 64 | 58\* / 66 / 74 | 42\* / 62 / 66 | 68 / 66 / 76 |

Recall (%) of codes when many facts are inserted, at 1% / 2.5% / 10%. Every compressed value below FullKV here is significant, except where noted.

| Test | FullKV | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---:|---|---|---|---|
| 16 facts, question last | 71 | 6 / 15 / 58 | 6 / 16 / 67 (n.s.) | 6 / 12 / 67 (n.s.) | 24 / 59 / 67 (n.s.) |
| 16 facts, question first | 75 | 1 / 9 / 30 | 0 / 10 / 37 | 0 / 5 / 29 | 11 / 28 / 63 |
| 32 facts, question last | 64 | 2 / 5 / 28 | 2 / 4 / 37 | 2 / 5 / 35 | 8 / 24 / 52 |
| 32 facts, question first | 70 | 1 / 3 / 14 | 1 / 3 / 15 | 0 / 2 / 14 | 3 / 9 / 46 |

With 4 facts, a 10% cache scores higher than FullKV (SnapKV and PyramidKV 92% recall, FullKV 80%), because FullKV often stops before it lists every code. The first run's many-fact cells had too small an output limit, so they were run again (v2). The tables above use v2.

## Experiment 4: evidence swap

| Criterion | Cases (of 20) |
|---|---:|
| Evidence swap gives higher F1 than all 5 random swaps | 14 |
| Evidence swap reaches FullKV's F1, and no random swap does | 6 |
| Answer becomes identical to FullKV's | 1 |
| Any random swap reaches FullKV's F1 or answer | 0 |

On questions #1, #50 and #78, the evidence swap repairs the missing detail for all four methods. For example, on #78 all four then list the two dataset names they had missed. All 20 unchanged runs reproduced the stored answers exactly.

## Experiment 5: users per GPU (one L40S, 48 GB)

Most users that fit, and the ratio to FullKV:

| Prompt tokens | Output tokens | FullKV | SnapKV 2.5% | PyramidKV 2.5% | Ada-SnapKV 2.5% | HeadKV 2.5% | SnapKV 10% | SnapKV 25% |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 64 | 52 | 954 (18×) | 1,061 (20×) | 958 (18×) | 1,061 (20×) | 458 (8.8×) | 199 (3.8×) |
| 4,096 | 512 | 46 | 353 (7.7×) | 317 (6.9×) | 354 (7.7×) | 317 (6.9×) | 235 (5.1×) | 141 (3.1×) |
| 7,680 | 64 | 27 | 849 (31×) | 685 (25×) | 852 (32×) | 687 (25×) | 261 (9.7×) | 108 (4.0×) |
| 7,680 | 512 | 26 | 308 (12×) | 277 (11×) | 308 (12×) | 249 (9.6×) | 169 (6.5×) | 89 (3.4×) |

Speed at 4,096 tokens, 2.5%, 64 output tokens:

| | FullKV | SnapKV | PyramidKV | Ada-SnapKV | HeadKV |
|---|---:|---:|---:|---:|---:|
| Time to first token (ms) | 336 | 342 | 344 | 370 | 352 |
| Decode step, batch 1 (ms) | 29.1 | 24.8 | 24.7 | 25.1 | 25.1 |
| Tokens/s at most users | 308 | 5,664 | 5,545 | 2,459 | 2,481 |

Ada-SnapKV and HeadKV are slower at large batches because the pinned Factory code copies their whole cache at every decode step. That is a cost of this implementation, not of uneven per-head budgets in general.

## Experiments 6 to 9: why we ran them

Experiments 0 to 5 left four open questions about the comparison. Each new experiment answers one.

- Experiment 6 asks whether the four methods beat rules that are much simpler. All four pick tokens with the attention of the last 8 prompt tokens, where the question usually is. StreamingLLM ignores content, and H2O sums attention over the whole prompt. If they did as well, the choice between the four methods would matter little.
- Experiment 7 asks whether one task was enough. It adds multi-document QA, long summaries, exact passage lookup and code completion.
- Experiment 8 tests the explanation for the question-first failures in Experiment 3. It keeps the same inputs and repeats the question at the end, where the methods look.
- Experiment 9 splits apart two things that differ between the methods. Ada-SnapKV and HeadKV share out the budget unevenly across heads, and they also use different cache and attention code from SnapKV and PyramidKV. Ada with equal head budgets isolates the code path. HeadKV with its head budgets shuffled across heads tests whether its choice of heads matters.

## Experiment 6: simple baselines (multifieldqa_en)

Mean F1, with the difference from SnapKV at the same bytes.

| Budget | FullKV | SnapKV | StreamingLLM | H2O |
|---|---:|---:|---|---|
| 50% | 47.6 | 47.8 | 35.2 (**−12.6**) | 47.5 (−0.3) |
| 25% | 47.6 | 46.6 | 31.3 (**−15.3**) | 42.8 (**−3.8**) |
| 10% | 47.6 | 48.7 | 30.4 (**−18.3**) | 39.2 (**−9.5**) |
| 5% | 48.3 | 47.9 | 27.4 (**−20.5**) | 36.6 (**−11.2**) |
| 2.5% | 47.6 | 45.4 | 27.3 (**−18.1**) | 34.4 (**−11.1**) |
| 1% | 47.6 | 38.8 | 24.7 (**−14.1**) | 30.1 (**−8.8**) |

SnapKV at 2.5% scores higher than H2O at 25%. Choosing tokens with the question's attention is what lets all four methods compress this far.

## Experiment 7: four more LongBench tasks

Difference from FullKV at 10% / 2.5% / 1%. Scores are the official LongBench metric for each task.

| Task (FullKV) | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 | StreamingLLM | H2O |
|---|---|---|---|---|---|---|
| hotpotqa, F1 (49.1) | −0.6 / −0.9 / **−2.6** | −0.5 / −0.9 / **−3.1** | −0.2 / −0.4 / **−4.0** | **−1.0** / −0.4 / −1.1 | **−5.3 / −6.6 / −8.7** | **−4.0 / −3.8 / −5.9** |
| gov_report, ROUGE-L (30.9) | **−6.3 / −10.0 / −13.0** | **−6.8 / −10.1 / −13.0** | **−6.3 / −9.8 / −11.6** | **−4.9 / −9.0 / −11.1** | **−8.2 / −13.1 / −15.1** | **−3.6 / −7.4 / −9.0** |
| passage_retrieval_en (73.5) | 0.0 / −1.0 / −1.5 | 0.0 / −1.0 / −1.0 | 0.0 / −0.5 / −1.5 | +0.5 / −0.5 / −0.5 | −1.5 / −0.5 / −1.5 | **−4.5 / −13.5 / −6.0** |
| lcc, code similarity (60.6) | +0.3 / **−3.9 / −10.9** | **−3.0 / −5.7 / −12.9** | +1.4 / **−5.2 / −10.3** | **+3.1** / −2.9 / **−10.8** | −1.1 / **−7.5 / −13.8** | **−6.9 / −14.6 / −18.9** |

hotpotqa repeats the multifieldqa_en pattern: HeadKV is the only method without a significant loss at 1%. gov_report is the one task where the four methods lose quality even at 10%, and the only place a baseline wins: H2O beats SnapKV by 2.6 to 4.0 points at every budget. A summary has no question for the window to aim at. HeadKV does not lead at 1% on code completion.

## Experiment 8: question first, repeated at the end

Exact match (one answer) or code recall (4 or more facts), Experiment 3 question first → this run, at 1% / 2.5% / 10%. Bold marks a significant change.

| Cell | FullKV | SnapKV | PyramidKV | Ada-SnapKV | HeadKV-R2 |
|---|---|---|---|---|---|
| 1 fact | 98 → 100 | 92→98 / 98→98 / 98→98 | 90→98 / 98→98 / 96→98 | **80→98** / 96→98 / 96→98 | 98→98 / 98→98 / 96→98 |
| Multi-hop | **8 → 48** | **0→16 / 4→40 / 8→48** | **0→18 / 4→42 / 10→50** | **0→8 / 4→32 / 4→48** | **8→48 / 8→52 / 8→52** |
| Near-duplicates | **72 → 96** | **58→94 / 62→96 / 64→96** | **58→96 / 66→96 / 74→96** | **42→96 / 62→96 / 66→96** | **68→96 / 66→96 / 76→96** |
| 4 facts | **74 → 82** | **10→52 / 42→84 / 74→94** | **10→47 / 47→84 / 80→94** | **4→44 / 31→68 / 70→92** | **48→75 / 67→84** / 82→87 |
| 16 facts | 75 → 74 | **1→8 / 9→14 / 30→36** | **0→7 / 10→14 / 37→52** | **0→8 / 5→13 / 29→40** | **11→18 / 28→36 / 63→69** |
| 32 facts | 70 → 72 | **1→2 / 3→7** / 14→16 | **1→3 / 3→6 / 15→25** | **0→2 / 2→5 / 14→20** | **3→7 / 9→17 / 46→51** |

FullKV also gains on multi-hop and near-duplicates, so compare each method with FullKV in the same prompt. At 2.5% and 10%, multi-hop and near-duplicates come within 8 points of FullKV for every method (only Ada on multi-hop at 2.5%, −16, is significant). So the window not seeing the question explains most of Experiment 3's question-first failures. At 1%, SnapKV, PyramidKV and Ada still lose 30 to 40 points on multi-hop, and HeadKV loses none. With 16 or 32 facts every method stays far below FullKV's recall of 72 to 74: those failures come from the budget.

## Experiment 9: budget-split controls (multifieldqa_en)

Mean F1. Brackets: difference from the matching control.

| Budget | SnapKV | Ada, equal split | Ada-SnapKV (vs equal split) | HeadKV-R2 | HeadKV, shuffled heads (vs HeadKV) |
|---|---:|---:|---|---:|---|
| 50% | 47.8 | 47.8 | 47.5 (−0.3) | 46.7 | 45.5 (−1.3) |
| 25% | 46.6 | 46.6 | 47.5 (+0.8) | 48.7 | 46.6 (−2.1) |
| 10% | 48.7 | 48.7 | 48.0 (−0.7) | 47.2 | 42.6 (**−4.5**) |
| 5% | 47.9 | 47.9 | 48.3 (+0.5) | 48.6 | 43.0 (**−5.6**) |
| 2.5% | 45.4 | 45.4 | 44.4 (−1.0) | 46.7 | 35.5 (**−11.2**) |
| 1% | 38.8 | 38.8 | 38.8 (0.0) | 45.9 | 28.7 (**−17.2**) |

Ada's code path with an equal split reproduces SnapKV's answers token for token in 551 of 552 cases, so the code path does not change answers, and a gap between Ada-SnapKV and SnapKV comes from the split alone. That gap is never significant. Shuffled HeadKV falls 10 points below SnapKV at 1%, so HeadKV's lead comes from its head importance scores, not from uneven budgets as such.

## What the results mean together

- Down to 2.5% of the prompt, all four methods keep FullKV's quality on this task. In that range the plan's rules choose by serving gain and engine fit, and SnapKV wins: it serves 8 to 31 times more users than FullKV at 2.5%, decodes fastest, and keeps the same number of rows in every head, which suits paged-memory engines.
- At 1%, or when a question needs many facts or comes before the text, HeadKV-R2 keeps the most quality. Its decode in the Factory code is slower, and a serving test at 1% has not been run.
- The evidence swap shows that many of the inspected failures happen because the method dropped the evidence: putting it back fixes the answer, and random rows do not. Retention numbers alone cannot find these failures. The causal test was needed.
- All four methods depend on the question being in the last few prompt tokens. That is why they beat StreamingLLM and H2O on question answering, and why they lose quality on long summaries at every budget, where H2O does better. Question-first prompts with a few facts recover once the question is repeated at the end.
- HeadKV-R2's lead at 1% holds on hotpotqa and on multi-hop and many-fact prompts, and comes from which heads it funds. It does not hold for code completion. Ada-SnapKV's adaptive split adds nothing measurable over SnapKV.

## Limits

- One model. Experiments 0 to 6 and 9 use one task; Experiment 7 adds four, two of them as seeded subsets. F1, ROUGE-L and exact match are automatic scores. No human has confirmed the Experiment 1 labels yet. Only the four Phase 1 HeadKV cases have human labels.
- These are the pinned Factory implementations, not reproductions of each paper. SnapKV/PyramidKV and Ada/HeadKV use different cache code. Experiment 9 shows that for Ada this code path does not change the answers, but it did not test HeadKV with an equal split.
- Experiments ran on several GPU types. Within one experiment, compared answers ran on the same GPU, except in Experiment 3, where each test's methods ran in two groups that could land on different GPUs. Across GPU types, FullKV F1 differs by about 0.3 points.
- Experiment 5 uses static batches on a Hugging Face stack, not a production server such as vLLM.

## Details

| Experiment | Results page |
|---|---|
| Main run | [docs/RESULTS.md](RESULTS.md) |
| 1. Failure labels | [experiments/exp1_failure_labels/RESULTS.md](../experiments/exp1_failure_labels/RESULTS.md) |
| 2. Budget sweep | [experiments/exp2_budget_sweep/RESULTS.md](../experiments/exp2_budget_sweep/RESULTS.md) |
| 3. Stress tests | [experiments/exp3_stress/RESULTS.md](../experiments/exp3_stress/RESULTS.md) |
| 4. Evidence swap | [experiments/exp4_evidence_swap/RESULTS.md](../experiments/exp4_evidence_swap/RESULTS.md) |
| 5. Users per GPU | [experiments/exp5_serving/RESULTS.md](../experiments/exp5_serving/RESULTS.md) |
| 6 to 9. Baselines, more tasks, repeated question, budget-split controls | [experiments/exp6_9_extensions/RESULTS.md](../experiments/exp6_9_extensions/RESULTS.md) |
